"""PREP bad channels and the matched sensor operator for every HBN recording (A10 data step).

Method and sources: ``cmc_inverse/eeg/robust_reference.py`` (PREP, Bigdely-Shamlo et al.
2015, through PyPREP). One JSON per subject in ``--out``; finished subjects are skipped.

Each record holds the bad set B, PREP's own classification, the operator R_B (16 x 128),
the selected channels in B, the exclusion verdict, and three checks:
* ``check_no_bads_equals_certificate``: with B empty, R_B is the certificate's operator;
* ``check_matches_pyprep_rel``: R_B (with PREP's interpolated set only) applied to the
  pool data reproduces PyPREP's own output on the 16 selected channels;
* ``check_positions_max_abs_m``: the montage positions the spline uses equal the
  certificate's pool positions (the lead field was built on those);
* ``coherence_median_before`` / ``_after``: median coherence between the 16 channels,
  eyes-closed 1-s windows, 1-39 Hz, under the certificate operator and under R_B.

    python -m cmc_inverse.scripts.run_hbn_prep --out outputs/hbn_prep_20261126

Cost: PREP with RANSAC on 128 channels, about 1 to 3 min per recording (not yet timed).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--certificate",
        type=Path,
        default=Path("data/derived/channel_certificate_20260804/channel_certificate.json"),
    )
    p.add_argument("--data-root", type=Path, default=Path("data/hbn/R11_mini_L100_bdf"))
    p.add_argument("--subjects", default="")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def median_coherence(windows: np.ndarray) -> float:
    """Median |S_ab|^2 / (S_aa S_bb) over channel pairs and 1-39 Hz, windows [K, C, 100]."""
    x = np.fft.rfft(windows, axis=2)[:, :, 1:40]
    s = np.einsum("kaf,kbf->fab", x, x.conj()) / x.shape[0]
    auto = np.real(np.einsum("faa->fa", s))
    coh = np.abs(s) ** 2 / (auto[:, :, None] * auto[:, None, :])
    iu = np.triu_indices(windows.shape[1], 1)
    return float(np.median(coh[:, iu[0], iu[1]]))


def one_subject(path: Path, space: Any, seed: int) -> dict[str, Any]:
    from cmc_inverse.eeg import robust_reference as rr
    from cmc_inverse.eeg.hbn_loader import load_recording
    from cmc_inverse.scripts import run_hbn_fits as old

    pool = list(space.pool_names)
    sel = list(space.selected_indices)
    t0 = time.time()
    det = rr.detect_bad_channels(path, pool, seed)
    ref, raw = det.pop("_reference"), det.pop("_raw")
    r_b = rr.prep_operator(raw.info, det["bads"], sel)

    # check 1: with no bads the operator is the certificate's
    r0 = rr.prep_operator(raw.info, [], sel)
    chk_cert = float(np.abs(r0 - space.reference_operator()).max())
    # check 2: against PyPREP's own output (its interpolated set only)
    r_i = rr.prep_operator(raw.info, det["interpolated"], sel)
    mine = r_i @ raw.get_data()
    theirs = ref.raw.get_data()[sel]
    chk_pyprep = float(np.abs(mine - theirs).max() / np.abs(theirs).max())
    # check 3: the certificate's positions are the montage positions the spline uses
    pos = np.array([raw.info["chs"][i]["loc"][:3] for i in range(len(pool))])
    chk_pos = float(np.abs(pos - np.asarray(space.pool_positions)).max())

    def coh(op: Any) -> float:
        rec = load_recording(path, space, win_samples=100, band=old.BAND, operator=op)
        keep = old.condition_window_mask(path, rec.n_windows, "eyes_closed", 2.0)
        return median_coherence(rec.windows[keep])

    out = {
        **det,
        "subject": path.parts[-3],
        "selected_names": list(space.selected_names),
        "selected_bads": [pool[i] for i in sel if pool[i] in set(det["bads"])],
        "R": r_b.tolist(),
        "check_no_bads_equals_certificate": chk_cert,
        "check_matches_pyprep_rel": chk_pyprep,
        "check_positions_max_abs_m": chk_pos,
        "coherence_median_before": coh(None),
        "coherence_median_after": coh(r_b),
        "seconds": time.time() - t0,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out["excluded"] = rr.excluded(out)
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    from cmc_inverse.eeg import robust_reference as rr
    from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate

    args = parse_args(argv)
    if not args.data_root.is_dir():
        raise SystemExit(
            f"data root not found: {args.data_root.resolve()} "
            "(run from the cmc_inverse project directory)"
        )
    args.out.mkdir(parents=True, exist_ok=True)
    seed = rr.PREP_SEED if args.seed is None else int(args.seed)
    space = channel_space_from_certificate(args.certificate)
    files = sorted(args.data_root.glob("sub-*/eeg/*task-RestingState_eeg.bdf"))
    wanted = {s.strip() for s in args.subjects.split(",") if s.strip()}
    for path in files:
        subj = path.parts[-3]
        if wanted and subj not in wanted:
            continue
        f = rr.operator_path(args.out, subj)
        if f.exists():
            print(f"{subj}: exists, skipped ({f})", flush=True)
            continue
        rec = one_subject(path, space, seed)
        f.write_text(json.dumps(rec))
        print(
            f"{subj}: bads {len(rec['bads']):2d} (selected {rec['selected_bads']})  "
            f"coherence {rec['coherence_median_before']:.3f} -> "
            f"{rec['coherence_median_after']:.3f}  "
            f"checks cert {rec['check_no_bads_equals_certificate']:.1e} "
            f"pyprep {rec['check_matches_pyprep_rel']:.1e} "
            f"pos {rec['check_positions_max_abs_m']:.1e}  "
            f"{'EXCLUDED: ' + rec['excluded'] if rec['excluded'] else 'included'}  "
            f"{rec['seconds']:.0f} s",
            flush=True,
        )
    (args.out / "manifest.json").write_text(
        json.dumps(
            {
                "script": "run_hbn_prep.py",
                "args": {k: str(v) for k, v in vars(args).items()},
                "seed": seed,
                "max_bad_pool": rr.MAX_BAD_POOL,
                "max_bad_selected": rr.MAX_BAD_SELECTED,
                "montage": rr.MONTAGE,
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
