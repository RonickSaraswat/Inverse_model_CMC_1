"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

BAND = (1.0, 45.0)
N_IMAG_DIAG_ZERO = 704  # 16 auto-spectra x 44 bins


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--certificate", type=Path, required=True)
    p.add_argument("--matched-leadfield", type=Path, required=True)
    p.add_argument("--jacobian-manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data/hbn/R11_mini_L100_bdf"))
    p.add_argument("--pattern", default="sub-*/eeg/*task-RestingState_eeg.bdf")
    p.add_argument(
        "--subjects", default="", help="comma-separated subject IDs to restrict to (default: all)"
    )
    p.add_argument("--n-starts", type=int, default=8)
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--kappa-star", type=float, default=0.05)
    p.add_argument("--max-new-fits", type=int, default=None)
    p.add_argument(
        "--condition", choices=("eyes_closed", "eyes_open", "all"), default="eyes_closed"
    )
    p.add_argument(
        "--transition-sec",
        type=float,
        default=2.0,
        help="seconds skipped after each open/close instruction",
    )
    p.add_argument("--eps-relative", type=float, default=7.70e-15)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


# --------------------------------------------------------------------- data ---
def condition_window_mask(
    path: Path, n_windows: int, condition: str, transition_sec: float
) -> np.ndarray:
    """Which 1-s windows lie wholly inside one condition of the resting protocol.

    Window k spans [k, k + 1) s from the start of the recording (the loader cuts
    from sample 0). A block runs from an instruction to the next instruction or
    the end of the recording; the first ``transition_sec`` of each is skipped.
    """

    if condition == "all":
        return np.ones(n_windows, dtype=bool)
    events = Path(str(path).replace("_eeg.bdf", "_events.tsv"))
    rows = [ln.split("\t") for ln in events.read_text().splitlines()[1:] if ln.strip()]
    marks = sorted(
        (float(r[0]), r[2])
        for r in rows
        if r[2] in ("instructed_toCloseEyes", "instructed_toOpenEyes")
    )
    want = "instructed_toCloseEyes" if condition == "eyes_closed" else "instructed_toOpenEyes"
    starts = np.arange(n_windows, dtype=np.float64)
    keep = np.zeros(n_windows, dtype=bool)
    for i, (onset, kind) in enumerate(marks):
        if kind != want:
            continue
        end = marks[i + 1][0] if i + 1 < len(marks) else float(n_windows)
        keep |= (starts >= onset + transition_sec) & (starts + 1.0 <= end)
    if not keep.any():
        raise ValueError(f"{path}: no {condition} windows found from {events.name}")
    return keep


def subject_cross_spectrum(
    path: Path,
    space: Any,
    condition: str = "all",
    transition_sec: float = 2.0,
    operator: Any = None,
) -> dict[str, Any]:
    """Mean cross-spectrum and its standard error, in the model's layout.

    ``operator``: the per-recording sensor operator (PREP R_B); None keeps the
    certificate's full-pool average reference."""

    from cmc_inverse.eeg.hbn_loader import load_recording

    rec = load_recording(path, space, win_samples=100, band=BAND, operator=operator)
    if abs(rec.sfreq - 100.0) > 1e-9:
        raise ValueError(f"{path}: expected 100 Hz, got {rec.sfreq}")
    keep = condition_window_mask(path, rec.n_windows, condition, transition_sec)
    segs = rec.windows[keep]  # [K, C, 100]
    n_win, n_ch, win = segs.shape
    freqs = np.fft.rfftfreq(win, 1.0 / rec.sfreq)
    fmask = (freqs >= BAND[0]) & (freqs < BAND[1])
    iu = np.triu_indices(n_ch, 0)
    feats = np.empty((n_win, 2 * int(fmask.sum()) * iu[0].size))
    for k in range(n_win):
        spec = np.fft.rfft(segs[k], axis=1)[:, fmask].T  # [F, C], no taper (as the model)
        csd = spec[:, :, None] * np.conj(spec[:, None, :])  # [F, C, C]
        pairs = csd[:, iu[0], iu[1]]  # [F, pairs], frequency-major
        feats[k] = np.concatenate([pairs.real.ravel(), pairs.imag.ravel()])
    # Imaginary parts of the auto-spectra are zero by construction (round-off in
    # floating point); identify them by position and set them to exactly zero.
    n_f = int(fmask.sum())
    diag = iu[0] == iu[1]
    imag_diag = np.zeros(feats.shape[1], dtype=bool)
    imag_diag[n_f * iu[0].size :] = np.tile(diag, n_f)
    if int(imag_diag.sum()) != N_IMAG_DIAG_ZERO:
        raise ValueError(f"layout error: {int(imag_diag.sum())} imaginary auto-spectrum entries")
    feats[:, imag_diag] = 0.0
    mean = feats.mean(axis=0)
    se = feats.std(axis=0, ddof=1) / np.sqrt(n_win)
    live = ~imag_diag
    sigma = float(np.sqrt(np.mean(se[live] ** 2)))
    real_diag = np.zeros(feats.shape[1], dtype=bool)
    real_diag[: n_f * iu[0].size] = np.tile(diag, n_f)
    return {
        "subject": rec.subject,
        "y": mean,
        "sigma": sigma,
        "n_windows": n_win,
        "se": se,
        "live": live,  # per-number standard error (A10: diagonal noise)
        "feats": feats,  # [K, n] per-window features (A10: frequency-block noise)
        "freqs": freqs[fmask],
        "snr_rms": float(np.sqrt(np.mean(mean[live] ** 2)) / sigma),
        "auto_mask": real_diag,
        "cross_mask": live & ~real_diag,
    }


def _r2(y: np.ndarray, g: np.ndarray, mask: np.ndarray) -> float:
    r = y[mask] - g[mask]
    return float(1.0 - np.sum(r**2) / np.sum((y[mask] - y[mask].mean()) ** 2))


# -------------------------------------------------------------------- model ---
def profiled(f: "torch.Tensor", y: "torch.Tensor") -> "torch.Tensor":  # noqa: F821
    """a(theta) f(theta) with the least-squares gain a = <f, y> / <f, f>."""
    return f * (f @ y) / (f @ f)


# --------------------------------------------------------------------- main ---


def summarise(args: argparse.Namespace) -> None:
    tests = [json.loads(p.read_text()) for p in sorted((args.out / "tests").glob("*.json"))]
    if not tests:
        return
    names = list(tests[0]["certificate"]["rows"])
    dec = [t for t in tests if t["certificate"]["eps_over_resolution_scale"] < 0.10]
    rows = {}
    for n in names:
        if not dec:
            rows[n] = {}
            continue
        r = [t["certificate"]["rows"][n] for t in dec]
        lo = np.array([x["target_only_lower_eta"] for x in r])
        fl = np.array([x["full_prior_lower_eta"] for x in r])
        fu = np.array([x["full_prior_upper_eta"] for x in r])
        rows[n] = {
            "data_only_lower_min": float(lo.min()),
            "data_only_lower_median": float(np.median(lo)),
            "full_prior_lower_median": float(np.median(fl)),
            "full_prior_lower_min": float(fl.min()),
            "n_identified_full_prior": int(np.sum(fu <= args.kappa_star)),
        }
    payload = {
        "meta": {
            "script": "run_hbn_fits.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_subjects_tested": len(tests),
            "n_decidable_at_10pct": len(dec),
            "amplitude": "least-squares gain profiled out; only shape fitted",
            "noise": "per subject, RMS standard error of the mean cross-spectrum",
            "condition": args.condition,
            "bound": "eta-form, two-sided",
            "eps_relative": float(args.eps_relative),
        },
        "fit_quality": {
            t["subject"]: {
                "chi2_per_live": t["chi2_per_live"],
                "r2_vs_mean": t["r2_vs_mean"],
                "snr_rms": t["snr_rms"],
                "r2_auto": t.get("r2_auto"),
                "r2_cross": t.get("r2_cross"),
                "n_converged_starts": t["n_converged_starts"],
            }
            for t in tests
        },
        "kappa_bounds_decidable": rows,
    }
    (args.out / "hbn_fits_summary.json").write_text(json.dumps(payload, indent=1))
    print(f"\nsummary: {len(tests)} subject(s) tested, {len(dec)} decidable", flush=True)
