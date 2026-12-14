"""Coherence and aperiodic exponent of the analysed stationary observation.

The test's observation is the linearised cross-spectrum with SPM's noise spectra at their prior
means and the neural part set to ten times the channel noise (``run_stationary_test.py``). An
earlier probe (``run_stationary_csd_probe.py``) used a pure 1/f input and a flat channel floor,
which gives a steeper exponent (median 2.23). This script measures the observation that the
paper actually analyses, at each seed's operating point, and saves the values.

    python -m cmc_inverse.scripts.measure_observation_stats --seeds 11-210 \\
        --out outputs/observation_stats_20261128.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    import torch

    from cmc_inverse.scripts.probe_drive_saturation import parse_seeds
    from cmc_inverse.scripts.run_posterior_validation import build_model, parse_args

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seeds", default="11-210")
    ap.add_argument("--self-gain", default="1.6875")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    out = {}
    for seed in parse_seeds(args.seeds):
        try:
            b = build_model(
                parse_args(
                    [
                        "--seed",
                        str(seed),
                        "--dataset",
                        "0",
                        "--self-gain",
                        args.self_gain,
                        "--out",
                        "unused",
                    ]
                )
            )
        except RuntimeError as exc:
            out[seed] = {"status": str(exc)[:80]}
            continue
        m, mu, p = b["model"], b["mu"], b["p_theta"]
        xt = torch.as_tensor(b["x_op"])
        th = torch.as_tensor(mu[:p])
        with torch.no_grad():
            a0 = torch.func.jacrev(m.f, argnums=0)(xt, torch.zeros(m.r, dtype=torch.float64), th)
            s = m._csd(xt, torch.linalg.inv(a0), th, torch.as_tensor(mu[p:])).numpy()
        st = m.spectral_stats(s)
        out[seed] = {"status": "ok", "abscissa": float(m.last_abscissa), **st}
    ok = [v for v in out.values() if v["status"] == "ok" and v["abscissa"] < 0]
    summary = {}
    for k in ("exponent_median", "coherence_median"):
        vals = [v[k] for v in ok]
        summary[k] = [
            float(np.median(vals)),
            float(np.percentile(vals, 5)),
            float(np.percentile(vals, 95)),
        ]
    args.out.write_text(
        json.dumps({"summary_median_p05_p95": summary, "n_ok": len(ok), "seeds": out}, indent=1)
    )
    print(len(ok), summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
