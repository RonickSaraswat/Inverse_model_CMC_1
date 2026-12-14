"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

_REFERENCE_SNR = 40.0
_FLOOR = 1e-14
_KAPPA_STAR = 0.05


def _parse_floats(value: str) -> list[float]:
    out = [float(p.strip()) for p in value.split(",") if p.strip()]
    if not out:
        raise argparse.ArgumentTypeError("expected comma-separated floats")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--matched-leadfield", type=Path, required=True)
    parser.add_argument("--jacobian-manifest", type=Path, required=True)
    parser.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--band", type=_parse_floats, default=[1.0, 45.0])
    parser.add_argument("--background-drive", type=float, default=0.5)
    parser.add_argument("--self-gain", type=float, default=1.6875)
    parser.add_argument("--snr", type=float, default=_REFERENCE_SNR)
    parser.add_argument("--n-starts", type=int, default=64)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument(
        "--objective-tol",
        type=float,
        default=1.0,
        help="objective difference (nats) below which two optima are the same basin",
    )
    parser.add_argument(
        "--distance-tol",
        type=float,
        default=0.5,
        help="prior-metric distance below which two optima are the same basin",
    )
    parser.add_argument("--kappa-star", type=float, default=_KAPPA_STAR)
    parser.add_argument("--floor-ratio", type=float, default=_FLOOR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-new-starts",
        type=int,
        default=None,
        help=(
            "fit at most this many starts not already checkpointed in OUT/starts/, "
            "then exit; rerun the same command to continue. The basin analysis "
            "runs only once all --n-starts are checkpointed."
        ),
    )
    return parser.parse_args(argv)


def _print_tables(
    modes: list[dict[str, Any]], truth: dict[str, Any], verdict: dict[str, Any]
) -> None:
    names = list(truth["estimands"])
    header = (
        f"{'estimand':<40}"
        + "".join(f"{'basin ' + str(m['basin']):>13}" for m in modes)
        + f"{'truth':>13}{'range':>12}"
    )
    for title, key, fmt in (
        ("kappa lower bound per basin — the verdict", "kappa_lower_bound", "{:>13.6f}"),
        ("rho (invariant) per basin", "rho_invariant", "{:>13.4f}"),
    ):
        print("\n" + "=" * len(header))
        print(title)
        print("=" * len(header))
        print(header)
        for nm in names:
            cells = "".join(fmt.format(float(m["estimands"][nm][key])) for m in modes)
            t = fmt.format(float(truth["estimands"][nm][key]))
            rng = verdict["per_estimand"][nm][
                "kappa_range" if key == "kappa_lower_bound" else "rho_range"
            ]
            print(f"{nm[:39]:<40}{cells}{t}{rng:>12.2e}")

    conv = verdict.get("max_kappa_range_ei_converged_basins_only")
    print("\n" + "=" * len(header))
    print(
        f"basins {verdict['n_basins']} "
        f"({verdict.get('n_converged_basins', 0)} containing a converged start)   "
        f"identified dimension {verdict['identified_dimension_range']}\n"
        f"max |Δκ|, E/I estimands:  converged basins only "
        + (f"{conv:.3e}" if conv is not None else "n/a")
        + f"   all candidate points {verdict['max_kappa_range_ei_estimands']:.3e}\n"
        f"max |Δκ|, all rows:       {verdict['max_kappa_range_all_rows']:.3e}\n"
        f"max |Δρ|, all rows:       {verdict['max_rho_range_all_rows']:.3e}"
    )
    if verdict["n_basins"] > verdict.get("n_converged_basins", 0):
        print(
            "NOTE: basins without a converged start are stalled optimisations, not\n"
            "posterior modes. Read the converged-only figure for the multimodality\n"
            "question; the all-points figure is a wider robustness sweep."
        )
    if verdict["kappa_basin_independent_at_1e-4"]:
        print(
            "\nGATE PASSED on the six E/I estimands: κ agrees to ≤ 1e-4 in every basin\n"
            "the optimiser found. Go to Tier 1 (the 1-D profile), not Tier 2."
        )
    else:
        print(
            "\nGATE FAILED on the E/I estimands: κ differs across basins. The Laplace\n"
            "verdict is basin-dependent and Tier 2 (tempered SMC) is required."
        )
    if verdict["max_kappa_range_all_rows"] > verdict["max_kappa_range_ei_estimands"]:
        print(
            "NOTE: the all-rows figure is larger, i.e. it is driven by the demoted τ\n"
            "diagnostics, which are not E/I estimands. Report both; do not let them\n"
            "set the verdict for a claim about the six that are."
        )
