"""Supplementary Table S5: four choices that change no physics (seed 11, original observation).

Reads the outputs of ``make supp-august`` and ``scripts/check_reparameterisation.py``:

* A, prior-SD floor: ``rho`` ratio (largest over smallest) of each target across the
  seven raw prior widths of the invariant prior-sensitivity sweep, the identified
  dimension at widths 0.05 and 50, and the smallest data-only lower bound on kappa
  over the six E/I targets at the plausible widths and at raw widths 5 and 50.
* B, self-connection box floor: ``rho`` ratio across the six arms of the box-floor
  probe, and the smallest kappa over the E/I targets in any arm.
* C, log instead of raw coordinates: ``rho`` ratio between raw and log width 0.05,
  with the kappa bounds of those two arms.
* D, an arbitrary invertible reparameterisation: the Euclidean statistic's range
  and the largest change in the invariant one.

The kappa bounds depend on the singular-value floor given to the sweep
(``--floor-ratio``); the script prints the floor it read from the sweep.

Usage::

    python scripts/make_table_s5.py \
        --sweep outputs/invariant_prior_sensitivity_20260815/invariant_prior_sensitivity.json \
        --box outputs/box_floor_probe_20260815/box_floor_probe.json \
        --reparam results/reparameterisation_check.json --out results/table_s5.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EI = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_coupling_ratio_effect_grouped",
    "log_coupling_ratio_pyramidal",
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
)
IMPLAUSIBLE = ("raw_std_5", "raw_std_50")


def ratio(values: list[float]) -> float:
    """Largest over smallest."""
    return max(values) / min(values)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--box", type=Path, required=True)
    parser.add_argument("--reparam", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/table_s5.json"))
    args = parser.parse_args(argv)

    sweep = json.loads(args.sweep.read_text())
    regimes = sweep["regimes"]
    raw = [r for r in regimes if r.startswith("raw_std_")]
    estimands = list(regimes[raw[0]]["estimands"])

    def kmin(regime: str) -> float:
        return min(regimes[regime]["estimands"][e]["kappa_lower_bound"] for e in EI)

    def rho(regime: str, e: str) -> float:
        return regimes[regime]["estimands"][e]["rho_invariant"]

    row_a = {
        "rho_ratio": {e: ratio([rho(r, e) for r in raw]) for e in estimands},
        "identified_dimension": {r: regimes[r]["identified_dimension"] for r in raw},
        "kappa_min_plausible": min(kmin(r) for r in regimes if r not in IMPLAUSIBLE),
        "kappa_min_raw_5": kmin("raw_std_5"),
        "kappa_min_raw_50": kmin("raw_std_50"),
    }

    points = json.loads(args.box.read_text())["points"]

    def box_rows(e: str) -> list[dict]:
        return [next(r for r in p["rows"] if r["estimand"] == e) for p in points]

    row_b = {
        "rho_ratio": {e: ratio([r["A_rho_log"] for r in box_rows(e)]) for e in estimands},
        "kappa_min_any_arm": min(r["kappa_target"] for e in EI for r in box_rows(e)),
        "arms": [p["box_floor"] for p in points],
    }

    row_c = {
        "rho_ratio": {
            e: ratio([rho("raw_std_0.05", e), rho("log_std_0.05", e)]) for e in estimands
        },
        "kappa_min_raw": kmin("raw_std_0.05"),
        "kappa_min_log": kmin("log_std_0.05"),
    }

    reparam = json.loads(args.reparam.read_text())
    row_d = {
        "euclidean_range": reparam["euclidean_range"],
        "invariant_max_abs_change": reparam["invariant_max_abs_change"],
    }

    out = {
        "floor_ratio": sweep["meta"].get("floor_ratio"),
        "A_prior_sd_floor": row_a,
        "B_box_floor": row_b,
        "C_log_vs_raw": row_c,
        "D_reparameterisation": row_d,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))

    si = "log_self_inhibition_ratio"
    others_b = max(
        v for e, v in row_b["rho_ratio"].items() if e in EI and "self_inhibition" not in e
    )
    print(f"floor ratio {out['floor_ratio']}")
    dims = row_a["identified_dimension"]
    print(
        f"A  rho {row_a['rho_ratio'][si]:.1f}x; |S| {dims['raw_std_0.05']} -> {dims['raw_std_50']}; "
        f"kappa >= {row_a['kappa_min_plausible']:.4f} (plausible), "
        f"{row_a['kappa_min_raw_5']:.4f} and {row_a['kappa_min_raw_50']:.4f} at raw 5 and 50"
    )
    print(
        f"B  rho {row_b['rho_ratio'][si]:.1f}x for the self-inhibition ratio, other E/I targets "
        f"up to {others_b:.3f}x; kappa >= {row_b['kappa_min_any_arm']:.4f}"
    )
    print(
        f"C  rho {row_c['rho_ratio'][si]:.1f}x; kappa >= {row_c['kappa_min_raw']:.4f} (raw), "
        f"{row_c['kappa_min_log']:.4f} (log)"
    )
    print(
        f"D  Euclidean {row_d['euclidean_range'][0]:.4f}-{row_d['euclidean_range'][1]:.4f}; "
        f"invariant changes by at most {row_d['invariant_max_abs_change']:.2g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
