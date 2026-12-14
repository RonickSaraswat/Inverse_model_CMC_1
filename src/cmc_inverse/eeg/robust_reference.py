"""PREP bad-channel detection and the matched per-recording sensor operator.

Why this exists
---------------
The certified loader (``hbn_loader.load_recording``) average-references over the full
128-channel pool with no bad-channel step. In the HBN mini release that spreads one bad
electrode into every channel: in sub-NDARAB678VYW, E32 carries 13 mV and E1 is flat, so
every referenced channel has an SD of about 121 uV and the median inter-channel coherence
is 0.945 (survey: ``outputs/hbn_channel_survey_20261126``). PREP names exactly
this failure: "ordinary average referencing improves the signal-to-noise ratio, but ...
noisy channels can contaminate the results" (Bigdely-Shamlo et al. 2015, Front.
Neuroinform. 9:16, doi:10.3389/fninf.2015.00016).

Method
------
1. Bad channels: PyPREP's ``Reference.perform_reference`` (the PREP robust reference,
   Python reference implementation of Bigdely-Shamlo et al. 2015), run on the 128
   pool channels with the GSN-HydroCel-129 positions, RANSAC on, fixed seed. Its criteria
   (from the paper): NaN/flat; deviation (robust z of the robust SD > 5); correlation
   (98th-percentile absolute correlation < 0.4 in > 1% of 1-s windows); RANSAC
   predictability (correlation with the spline prediction < 0.75 in > 40% of windows);
   HF noise (robust z > 5). The bad set B is everything PREP flags at any stage:
   ``unusable`` + ``interpolated`` + ``still noisy`` after interpolation. Including the
   last group is our choice, a conservative departure from PREP, which keeps them.
2. Operator: for a fixed B, PREP's output is linear in the pool data,
   ``R_B = S (I - 11'/n) T_B``, where T_B replaces each bad channel by its spherical-
   spline interpolation from the good ones (MNE ``interpolate_bads``, the call PyPREP
   makes when ``matlab_strict=False``) and S selects the 16 certified channels. The
   spline reproduces a constant field (rows of T_B sum to 1 to ~1e-12), so the
   reference estimate PREP subtracts before interpolating cancels exactly.
3. The model gets the same operator: its sensor matrix is ``C = L_ref D`` (D maps the
   state to source dipoles), so the matched per-recording matrix is
   ``C_B = R_B L_pool D``. Data and model therefore share one operator, as the channel
   certificate requires.

T_B is computed by passing the identity through ``interpolate_bads`` with the same info,
so it is the exact matrix MNE applies, not a re-derivation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

MONTAGE = "GSN-HydroCel-129"
PREP_SEED = 20261126
MAX_BAD_POOL = 25  # exclusion: more than ~20% of the 128 pool channels bad
MAX_BAD_SELECTED = 4  # exclusion: more than 4 of the 16 selected channels interpolated


def _pool_raw(path: Path | str, pool_names: list[str]) -> Any:
    """The recording's pool channels in pool order, with the standard positions."""
    import mne

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_bdf(str(path), preload=True, verbose="ERROR")
    raw.pick("eeg")
    missing = [n for n in pool_names if n not in raw.ch_names]
    if missing:
        raise ValueError(f"{path}: pool channels missing: {missing[:8]}")
    raw.pick(pool_names)
    raw.reorder_channels(pool_names)
    raw.set_montage(mne.channels.make_standard_montage(MONTAGE), on_missing="raise")
    return raw


def detect_bad_channels(
    path: Path | str, pool_names: list[str], seed: int = PREP_SEED
) -> dict[str, Any]:
    """Run the PREP robust reference on the pool channels; return every flagged channel."""
    import pyprep
    from pyprep.reference import Reference

    raw = _pool_raw(path, pool_names)
    ref = Reference(
        raw,
        {"ref_chs": pool_names, "reref_chs": pool_names},
        ransac=True,
        random_state=seed,
        matlab_strict=False,
    )
    ref.perform_reference()
    unusable = sorted(ref.unusable_channels)
    interpolated = sorted(ref.interpolated_channels)
    still = sorted(ref.still_noisy_channels)
    bads = sorted(set(unusable) | set(interpolated) | set(still), key=pool_names.index)
    by_type = {k: sorted(v) for k, v in ref.noisy_channels_original.items() if isinstance(v, list)}
    return {
        "path": str(path),
        "pyprep_version": pyprep.__version__,
        "seed": int(seed),
        "montage": MONTAGE,
        "sfreq": float(raw.info["sfreq"]),
        "n_pool": len(pool_names),
        "bads": bads,
        "unusable": unusable,
        "interpolated": interpolated,
        "still_noisy": still,
        "noisy_original_by_type": by_type,
        # not serialisable; callers that save the record pop these
        "_reference": ref,
        "_raw": raw,
    }


def interpolation_matrix(info: Any, bads: list[str]) -> NDArray[np.float64]:
    """T_B, [n, n]: identity with each bad row replaced by MNE's spline interpolation."""
    import mne

    n = len(info["ch_names"])
    if not bads:
        return np.eye(n)
    info = info.copy()
    info["bads"] = list(bads)
    eye = mne.io.RawArray(np.eye(n), info, verbose="ERROR")
    eye.interpolate_bads(reset_bads=True, verbose="ERROR")
    t = eye.get_data()
    good = [i for i, c in enumerate(info["ch_names"]) if c not in set(bads)]
    if np.abs(t[good] - np.eye(n)[good]).max() > 1e-12:
        raise RuntimeError("interpolate_bads changed a good channel")
    return np.asarray(t, dtype=np.float64)


def prep_operator(info: Any, bads: list[str], selected_idx: list[int]) -> NDArray[np.float64]:
    """R_B = S (I - 11'/n) T_B, [k, n]; applied to pool-ordered data or lead field."""
    n = len(info["ch_names"])
    t = interpolation_matrix(info, bads)
    row_sum_err = float(np.abs(t.sum(axis=1) - 1.0).max())
    if row_sum_err > 1e-9:
        raise RuntimeError(f"interpolation does not reproduce a constant ({row_sum_err:.1e})")
    centring = np.eye(n) - 1.0 / n
    sel = np.zeros((len(selected_idx), n))
    sel[np.arange(len(selected_idx)), selected_idx] = 1.0
    return np.asarray(sel @ centring @ t, dtype=np.float64)


def operator_path(prep_dir: Path, subject: str) -> Path:
    return Path(prep_dir) / f"{subject}.json"


def load_operator(prep_dir: Path, subject: str) -> dict[str, Any]:
    """The saved PREP record for one subject; raises if it was never computed."""
    f = operator_path(prep_dir, subject)
    if not f.exists():
        raise FileNotFoundError(
            f"no PREP record for {subject} in {prep_dir}; run "
            "python -m cmc_inverse.scripts.run_hbn_prep first"
        )
    rec: dict[str, Any] = json.loads(f.read_text())
    rec["R"] = np.asarray(rec["R"], dtype=np.float64)
    return rec


def excluded(rec: dict[str, Any]) -> str | None:
    """The data-quality exclusion reason, or None (rules fixed 2026-11-26, before any fit)."""
    if len(rec["bads"]) > MAX_BAD_POOL:
        return f"{len(rec['bads'])} of {rec['n_pool']} pool channels bad (> {MAX_BAD_POOL})"
    if len(rec["selected_bads"]) > MAX_BAD_SELECTED:
        return (
            f"{len(rec['selected_bads'])} of 16 selected channels interpolated "
            f"(> {MAX_BAD_SELECTED})"
        )
    return None


def included_operators(
    prep_dir: Path, drop: tuple[str, ...] = ()
) -> tuple[dict[str, NDArray[np.float64]], dict[str, str]]:
    """``({subject: R_B} for included recordings, {subject: reason} for the rest)``.

    ``drop`` removes further subjects by name (a sensitivity check, e.g. EV869CPW)."""
    ops: dict[str, NDArray[np.float64]] = {}
    out: dict[str, str] = {}
    for f in sorted(Path(prep_dir).glob("sub-*.json")):
        rec = json.loads(f.read_text())
        reason = excluded(rec)
        if reason is None and rec["subject"] in drop:
            reason = "dropped for a sensitivity check"
        if reason is None:
            ops[rec["subject"]] = np.asarray(rec["R"], dtype=np.float64)
        else:
            out[rec["subject"]] = reason
    if not ops:
        raise FileNotFoundError(f"no included PREP records in {prep_dir}")
    return ops, out
