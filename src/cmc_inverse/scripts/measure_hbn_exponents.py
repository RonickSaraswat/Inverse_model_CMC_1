"""Aperiodic exponent of each included HBN recording's eyes-closed spectrum.

Same convention as ``StationaryCSD.spectral_stats`` for the model: mean auto-power per
channel from 1-s untapered windows (PREP operator), a log-log line fitted over 2-40 Hz,
and the median over the 16 channels. A second fit leaves out 6-14 Hz (the alpha peak).

    python -m cmc_inverse.scripts.measure_hbn_exponents \\
        --out outputs/hbn_exponents_20261128.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _exponent(freqs: np.ndarray, power: np.ndarray, keep: np.ndarray) -> float:
    """Median over channels of minus the log-log slope; power is [C, F]."""
    return float(
        np.median(
            [
                -np.polyfit(np.log(freqs[keep]), np.log(power[c, keep]), 1)[0]
                for c in range(power.shape[0])
            ]
        )
    )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    from cmc_inverse.eeg.hbn_loader import load_recording
    from cmc_inverse.eeg.robust_reference import included_operators
    from cmc_inverse.scripts import run_hbn_fits as old
    from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--certificate",
        type=Path,
        default=Path("data/derived/channel_certificate_20260804/channel_certificate.json"),
    )
    ap.add_argument("--data-root", type=Path, default=Path("data/hbn/R11_mini_L100_bdf"))
    ap.add_argument("--prep-dir", type=Path, default=Path("outputs/hbn_prep_20261126"))
    ap.add_argument("--transition-sec", type=float, default=2.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    space = channel_space_from_certificate(args.certificate)
    ops, _ = included_operators(args.prep_dir)  # the 16 included recordings
    f = np.fft.rfftfreq(100, 0.01)
    band = (f >= 2.0) & (f <= 40.0)
    no_alpha = band & ~((f >= 6.0) & (f <= 14.0))
    out: dict = {
        "method": "eyes-closed 1-s untapered windows, PREP operator, mean "
        "auto-power per channel, log-log fit 2-40 Hz, median over 16 "
        "channels (as StationaryCSD.spectral_stats)",
        "exponent_2_40": {},
        "exponent_2_40_no_6_14": {},
    }
    for subj, op in sorted(ops.items()):
        path = next(args.data_root.glob(f"{subj}/eeg/*task-RestingState_eeg.bdf"))
        rec = load_recording(path, space, win_samples=100, band=(1.0, 45.0), operator=op)
        keep = old.condition_window_mask(path, rec.n_windows, "eyes_closed", args.transition_sec)
        power = np.mean(np.abs(np.fft.rfft(rec.windows[keep], axis=2)) ** 2, axis=0)
        out["exponent_2_40"][subj] = _exponent(f, power, band)
        out["exponent_2_40_no_6_14"][subj] = _exponent(f, power, no_alpha)
        print(subj, round(out["exponent_2_40"][subj], 4), flush=True)
    vals = list(out["exponent_2_40"].values())
    print(
        "median",
        round(float(np.median(vals)), 3),
        "range",
        round(min(vals), 3),
        round(max(vals), 3),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
