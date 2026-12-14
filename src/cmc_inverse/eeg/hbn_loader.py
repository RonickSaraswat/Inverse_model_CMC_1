"""Channel- and reference-preserving HBN loader.

Replaces the index-based selection in ``run_hbn_noise_anchor.py``::

    idx = np.linspace(0, C - 1, n_ch).astype(int)   # names discarded

which picked 16 positions out of a 129-channel EGI HydroCel montage and paired
them with a simulated observable on an unrelated random lead field.

Here every recording is reordered into the certified pool order *by name*, and
the reference-and-subset step goes through ``ChannelSpace.apply`` -- the same
call the BEM lead field uses. There is no index path and no fallback: a
recording that cannot be placed in the certified sensor space raises.

Note on referencing. The old loader called ``raw.set_eeg_reference("average")``
and the certified operator ``R = S(I - 11'/n)`` performs the same centring, so
this loader must **not** do both. It takes the raw pool-ordered data and applies
``R`` exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.eeg.channel_certificate import ChannelSpace


@dataclass(frozen=True)
class LoadedRecording:
    """One recording placed in the certified sensor space."""

    subject: str
    path: str
    windows: NDArray[np.float64]  # [K, n_selected, win]
    sfreq: float
    n_windows: int
    dropped_samples: int


def load_recording(
    path: Path | str,
    space: ChannelSpace,
    *,
    win_samples: int,
    band: tuple[float, float],
    operator: NDArray[np.float64] | None = None,
) -> LoadedRecording:
    """Load one BDF into the certified sensor space.

    Raises rather than reconciling whenever the recording's channels do not
    match the certificate exactly. ``operator`` ([n_selected, n_pool]) replaces the
    certificate's full-pool average reference, e.g. the PREP operator R_B from
    ``eeg.robust_reference``; the model must then use the same operator.
    """

    import mne

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_bdf(str(path), preload=True, verbose="ERROR")
    raw.pick("eeg")

    present = list(raw.ch_names)
    missing = [n for n in space.pool_names if n not in present]
    if missing:
        raise ValueError(
            f"{path}: {len(missing)} certified channel(s) absent from the "
            f"recording: {missing[:8]}{' ...' if len(missing) > 8 else ''}. "
            "Index-based reconciliation is deliberately not offered."
        )

    raw.filter(band[0], band[1], verbose=False)
    sfreq = float(raw.info["sfreq"])

    # Reorder into the certified pool order BY NAME, then reference once.
    index = {name: i for i, name in enumerate(raw.ch_names)}
    pool_rows = np.asarray([index[n] for n in space.pool_names], dtype=np.int64)
    pool_data = raw.get_data()[pool_rows]  # [n_pool, T]
    if operator is None:
        selected = space.apply(pool_data)  # [n_selected, T]
    else:
        op = np.asarray(operator, dtype=np.float64)
        if op.shape != (space.n_selected, pool_data.shape[0]):
            raise ValueError(
                f"operator shape {op.shape} != ({space.n_selected}, {pool_data.shape[0]})"
            )
        selected = op @ pool_data

    n_total = selected.shape[1]
    n_windows = n_total // win_samples
    if n_windows < 2:
        raise ValueError(
            f"{path}: only {n_windows} windows of {win_samples} samples; "
            "at least 2 are needed for a variance"
        )
    used = n_windows * win_samples
    windows = selected[:, :used].reshape(space.n_selected, n_windows, win_samples)
    return LoadedRecording(
        subject=Path(path).parts[-3],
        path=str(path),
        windows=np.ascontiguousarray(windows.transpose(1, 0, 2)),
        sfreq=sfreq,
        n_windows=int(n_windows),
        dropped_samples=int(n_total - used),
    )


def csd_features(
    windows: NDArray[np.floating],
    *,
    sfreq: float,
    band: tuple[float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``([K, n_features] pair-major CSD features, retained frequencies)``.

    Matches the construction in ``run_hbn_noise_anchor._feature_vector_per_window``
    exactly -- Hanning taper, rFFT, Hermitian upper triangle including the
    diagonal, real block then imaginary block, pair-major nesting -- so the
    empirical layout is the transpose of the model's frequency-major one, which
    ``CsdFeatureLayout`` carries explicitly.
    """

    segs = np.asarray(windows, dtype=np.float64)
    if segs.ndim != 3:
        raise ValueError(f"windows must be [K, C, win], got {segs.shape}")
    n_win, n_ch, win = segs.shape
    freqs = np.fft.rfftfreq(win, 1.0 / sfreq)
    fmask = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(fmask):
        raise ValueError(f"band {band} retains no FFT bins at fs={sfreq}, win={win}")
    kept = freqs[fmask]

    taper = np.hanning(win)[None, :]
    iu = np.triu_indices(n_ch, 0)
    out = np.empty((n_win, 2 * iu[0].size * kept.size), dtype=np.float64)
    for k in range(n_win):
        spectrum = np.fft.rfft(segs[k] * taper, axis=1)[:, fmask]  # [C, F]
        csd = spectrum[:, None, :] * np.conj(spectrum[None, :, :])  # [C, C, F]
        pairs = csd[iu[0], iu[1], :]  # [pairs, F]
        out[k] = np.concatenate([pairs.real.ravel(), pairs.imag.ravel()])
    return out, kept.astype(np.float64)


def load_subject_features(
    data_root: Path,
    space: ChannelSpace,
    *,
    win_sec: float,
    band: tuple[float, float],
    pattern: str = "sub-*/eeg/*task-RestingState_eeg.bdf",
    max_subjects: int = 0,
    standardise: str = "demean",
    operators: dict[str, NDArray[np.float64]] | None = None,
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]]:
    """Return ``({subject: [K, n] features}, frequencies)``.

    ``standardise`` controls within-recording normalisation before pooling:

    * ``"demean"`` subtracts each recording's own feature mean, so between-
      recording offsets cannot appear as covariance. The per-feature variance
      profile survives, so both diagonal and correlation anisotropy are testable.
    * ``"correlation"`` additionally divides by the within-recording standard
      deviation. This isolates correlation structure but sets every pooled
      variance to one, discarding the diagonal anisotropy -- which is the
      better-measured part.
    * ``"none"`` leaves the features untouched.

    Subjects are kept separate rather than pooled, because the validation splits
    by subject: windows within one recording are not independent replicates.

    ``operators``: ``{subject: R}`` per-recording sensor operators (PREP ``R_B``,
    ``eeg.robust_reference.included_operators``). Only those subjects are loaded.
    """

    if standardise not in ("demean", "correlation", "none"):
        raise ValueError(f"unknown standardise mode {standardise!r}")

    files = sorted(Path(data_root).glob(pattern))
    if not files:
        raise ValueError(f"no recordings matching {pattern!r} under {data_root}")
    if operators is not None:
        files = [f for f in files if Path(f).parts[-3] in operators]
    if max_subjects > 0:
        files = files[:max_subjects]

    per_subject: dict[str, NDArray[np.float64]] = {}
    freqs_ref: NDArray[np.float64] | None = None
    for path in files:
        rec = load_recording(
            path,
            space,
            win_samples=int(round(win_sec * 100.0)),
            band=band,
            operator=None if operators is None else operators[Path(path).parts[-3]],
        )
        feats, freqs = csd_features(rec.windows, sfreq=rec.sfreq, band=band)
        if freqs_ref is None:
            freqs_ref = freqs
        elif freqs.shape != freqs_ref.shape or not np.allclose(freqs, freqs_ref):
            raise ValueError(
                f"{path}: frequency grid differs from the first recording; "
                "recordings must share one grid to be pooled or compared"
            )
        if standardise != "none":
            feats = feats - feats.mean(axis=0, keepdims=True)
        if standardise == "correlation":
            sd = feats.std(axis=0)
            sd[sd <= 0.0] = 1.0
            feats = feats / sd
        per_subject[rec.subject] = feats

    assert freqs_ref is not None
    return per_subject, freqs_ref
