"""Best cross-spectral R^2 any coherence-one model can reach on each HBN recording.

Why this exists
---------------
The paper's original observation, the Fourier transform of one noise-free model second,
has coherence exactly one between every channel pair (Supplementary, observable
section). Its cross-spectrum is therefore rank one at every frequency, whatever the
parameters. The paper reported that six fits of it to two recordings gave cross-spectral
R^2 from -0.143 to -0.028, but those recordings had not been cleaned of bad channels
(``eeg/robust_reference.py``). Refitting would only bound one model at a few starts.
This script bounds every coherence-one model at once: the R^2 of the best rank-one
approximation of the recording's own mean cross-spectrum.

Two rank-one references per frequency, both on the eyes-closed mean of untapered 1-s
windows, bins 1 <= f < 45 Hz (the original observation's layout):
* ``eckart_young``: the leading eigenpair, lambda v v^H (best in Frobenius norm);
* ``offdiag_opt``: rank one fitted to the off-diagonal entries only, with the diagonal
  left free (hard-impute iterations from Eckart-Young; a local optimum). This one is
  the relevant ceiling for cross-spectral R^2, since a model may give up the auto-spectra.
R^2 is taken as in ``run_hbn_fits._r2``: cross entries are the real and imaginary parts
of the upper-triangle off-diagonal pairs; the reference is their mean. Any fitted
coherence-one model, with its own per-frequency structure and one global gain, can do
no better than the global optimum, so a low ceiling closes the question for all
parameter values.

    python -m cmc_inverse.scripts.analyse_rank1_ceiling \\
        --out outputs/hbn_rank1_ceiling_20261126

Cost: one BDF read per recording, about 5 to 10 min for all 20.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

BAND = (1.0, 45.0)


def mean_csd(windows: np.ndarray) -> np.ndarray:
    """[F, C, C] mean cross-spectrum of untapered 1-s windows [K, C, 100], 1 <= f < 45."""
    x = np.fft.rfft(windows, axis=2)
    f = np.fft.rfftfreq(windows.shape[2], 0.01)
    x = x[:, :, (f >= BAND[0]) & (f < BAND[1])]
    return np.einsum("kaf,kbf->fab", x, x.conj()) / x.shape[0]


def rank1(s: np.ndarray, offdiag: bool, n_iter: int = 300) -> np.ndarray:
    """Per-frequency rank-one approximation; ``offdiag`` fits off-diagonal entries only."""
    out = np.empty_like(s)
    eye = np.eye(s.shape[1], dtype=bool)
    for k in range(s.shape[0]):
        m = s[k].copy()
        for _ in range(n_iter if offdiag else 1):
            w, v = np.linalg.eigh(m)
            r = max(w[-1], 0.0) * np.outer(v[:, -1], v[:, -1].conj())
            if not offdiag:
                break
            m = np.where(eye, r, s[k])  # keep the data off the diagonal
        out[k] = r
    return out


def r2_parts(s: np.ndarray, g: np.ndarray) -> dict[str, float]:
    c = s.shape[1]
    iu = np.triu_indices(c, 1)
    d = np.arange(c)

    def r2(y: np.ndarray, p: np.ndarray) -> float:
        return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

    ycr = np.concatenate([s[:, iu[0], iu[1]].real.ravel(), s[:, iu[0], iu[1]].imag.ravel()])
    gcr = np.concatenate([g[:, iu[0], iu[1]].real.ravel(), g[:, iu[0], iu[1]].imag.ravel()])
    ya, ga = s[:, d, d].real.ravel(), g[:, d, d].real.ravel()
    return {
        "r2_cross": r2(ycr, gcr),
        "r2_auto": r2(ya, ga),
        "r2_all": r2(np.concatenate([ya, ycr]), np.concatenate([ga, gcr])),
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--certificate",
        type=Path,
        default=Path("data/derived/channel_certificate_20260804/channel_certificate.json"),
    )
    p.add_argument("--data-root", type=Path, default=Path("data/hbn/R11_mini_L100_bdf"))
    p.add_argument("--prep-dir", type=Path, default=Path("outputs/hbn_prep_20261126"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if not args.data_root.is_dir():
        raise SystemExit(f"data root not found: {args.data_root.resolve()}")

    import mne

    from cmc_inverse.eeg.robust_reference import excluded
    from cmc_inverse.scripts import run_hbn_fits as old
    from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate

    mne.set_log_level("ERROR")
    space = channel_space_from_certificate(args.certificate)
    pool = list(space.pool_names)
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for path in sorted(args.data_root.glob("sub-*/eeg/*task-RestingState_eeg.bdf")):
        subj = path.parts[-3]
        prep = json.loads((args.prep_dir / f"{subj}.json").read_text())
        raw = mne.io.read_raw_bdf(str(path), preload=True, verbose="ERROR")
        raw.pick("eeg")
        raw.filter(BAND[0], BAND[1], verbose=False)  # as load_recording
        idx = {n: i for i, n in enumerate(raw.ch_names)}
        x = raw.get_data()[[idx[n] for n in pool]]
        n_win = x.shape[1] // 100
        keep = old.condition_window_mask(path, n_win, "eyes_closed", 2.0)
        row: dict[str, Any] = {
            "subject": subj,
            "prep_excluded": excluded(prep),
            "n_windows": int(keep.sum()),
        }
        for name, op in (
            ("certificate", space.reference_operator()),
            ("prep", np.asarray(prep["R"])),
        ):
            y = op @ x
            w = y[:, : n_win * 100].reshape(y.shape[0], n_win, 100).transpose(1, 0, 2)[keep]
            s = mean_csd(w)
            row[name] = {
                "eckart_young": r2_parts(s, rank1(s, False)),
                "offdiag_opt": r2_parts(s, rank1(s, True)),
            }
        rows.append(row)
        c, q = row["certificate"]["offdiag_opt"], row["prep"]["offdiag_opt"]
        print(
            f"{subj}: best rank-1 cross R2  certificate {c['r2_cross']:+.3f}  "
            f"prep {q['r2_cross']:+.3f}  "
            f"{'(PREP-excluded)' if row['prep_excluded'] else ''}",
            flush=True,
        )

    def med(key: str, sel: list[dict[str, Any]]) -> float:
        return float(np.median([r[key]["offdiag_opt"]["r2_cross"] for r in sel]))

    inc = [r for r in rows if not r["prep_excluded"]]
    summary = {
        "script": "analyse_rank1_ceiling.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "band_hz": list(BAND),
        "condition": "eyes_closed",
        "median_offdiag_r2_cross_certificate_all20": med("certificate", rows),
        "median_offdiag_r2_cross_prep_included": med("prep", inc),
        "max_offdiag_r2_cross_prep_included": float(
            max(r["prep"]["offdiag_opt"]["r2_cross"] for r in inc)
        ),
        "n_included": len(inc),
        "rows": rows,
    }
    (args.out / "rank1_ceiling.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
