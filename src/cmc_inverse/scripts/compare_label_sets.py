"""Compare the matched certificate across alternative CMC source-label mappings.

The eight aparc labels standing in for the CMC nodes are a declared scientific
choice, not a derivation: the model's structural connectivity is synthetic, so
there is no anatomy to defend. Treating the choice as a robustness axis rather
than a fixed assumption means running the whole pipeline on several mappings and
reporting what moves.

The three sets span a factor of three in forward-operator conditioning
(``perisylvian`` 10.3, ``primary_lobar`` 22.6, ``medial`` 30.7), so agreement
across them is a statement about more than relabelled anatomy.

What this script is looking for is disagreement, not agreement. In particular it
flags estimands whose verdict flips between label sets, and estimands whose
``rho`` sits close enough to the K1 threshold that the verdict is set by the
threshold rather than by the data.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

KAPPA_STAR: float = 0.05
RHO_MIN: float = 0.5
COLLAPSE_MAX: float = 0.9

#: |rho - RHO_MIN| below this is treated as unresolved by the criterion. Chosen
#: as the largest geometry-induced shift measured in the one-factor contrast
#: (max |delta rho| = 0.0243, decompose_geometry_operating_point.py): an estimand
#: sitting closer to the threshold than the pipeline's own geometry sensitivity
#: cannot have its verdict attributed to the data.
KNIFE_EDGE: float = 0.0243


def verdict(row: dict[str, Any]) -> tuple[str, dict[str, bool]]:
    rho = float(row["A_rho_log"])
    kappa = float(row["A_kappa_dstar"])
    cosine = float(row["A_dstar_identity"][0]["abs_cosine"]) if row["A_dstar_identity"] else 1.0
    checks = {"K1": rho >= RHO_MIN, "K2": kappa <= KAPPA_STAR, "K3": cosine <= COLLAPSE_MAX}
    if all(checks.values()):
        return "SURVIVE", checks
    return "kill_" + ",".join(k for k, ok in checks.items() if not ok), checks


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--certificates",
        nargs="+",
        required=True,
        help="label_set=path/to/matched_certificate.json pairs",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    runs: dict[str, Any] = {}
    missing: list[tuple[str, str]] = []
    for item in args.certificates:
        if "=" not in item:
            raise SystemExit(f"expected label_set=path, got {item!r}")
        name, path = item.split("=", 1)
        if not Path(path).exists():
            missing.append((name, path))
            continue
        runs[name] = json.loads(Path(path).read_text(encoding="utf-8"))

    if missing:
        lines = [f"  {name:16s} {path}" for name, path in missing]
        raise SystemExit(
            "missing certificate(s); the label set has not been run yet:\n"
            + "\n".join(lines)
            + "\n\nEach label set needs its own Jacobian (~80 min) and certificate:\n"
            + "\n".join(
                f"  python -m cmc_inverse.scripts.run_matched_jacobian "
                f"--certificate data/derived/channel_certificate_20260804/"
                f"channel_certificate.json --leadfield "
                f"outputs/matched_leadfield_{name}_20260804/ "
                f"--n-steps 1000 --out outputs/"
                f"matched_jacobian_{name}_20260804/"
                for name, _ in missing
            )
        )

    keys = [d["meta"]["jacobian_cache_key"] for d in runs.values()]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"duplicate Jacobian cache keys across label sets: {keys}")

    # Every run must share the operating point, or this is not a label-set contrast.
    ops = {n: d["meta"]["operating_point"] for n, d in runs.items()}
    first = next(iter(ops.values()))
    for name, op in ops.items():
        if op != first:
            raise SystemExit(
                f"label set {name!r} has a different operating point; the contrast "
                "would not isolate the source mapping"
            )

    estimands = [
        r["estimand"]
        for r in next(iter(runs.values()))["certificate"]["rows"]
        if r["is_ei_estimand"]
    ]

    rows: list[dict[str, Any]] = []
    for estimand in estimands:
        per_set: dict[str, Any] = {}
        for name, d in runs.items():
            row = next(r for r in d["certificate"]["rows"] if r["estimand"] == estimand)
            v, checks = verdict(row)
            per_set[name] = {
                "rho": float(row["A_rho_log"]),
                "kappa_dstar": float(row["A_kappa_dstar"]),
                "one_minus_kappa_target": float(row["one_minus_kappa_target"]),
                "top_axis": row["A_dstar_identity"][0]["axis"],
                "top_abs_cosine": float(row["A_dstar_identity"][0]["abs_cosine"]),
                "verdict": v,
                "checks": checks,
            }
        rhos = np.array([v["rho"] for v in per_set.values()])
        verdicts = {v["verdict"] for v in per_set.values()}
        margins = np.abs(rhos - RHO_MIN)
        rows.append(
            {
                "estimand": estimand,
                "per_label_set": per_set,
                "rho_min": float(rhos.min()),
                "rho_max": float(rhos.max()),
                "rho_range": float(rhos.max() - rhos.min()),
                "verdict_stable": len(verdicts) == 1,
                "verdicts_seen": sorted(verdicts),
                "min_distance_to_K1_threshold": float(margins.min()),
                "knife_edge": bool(margins.min() < KNIFE_EDGE),
            }
        )

    unstable = [r["estimand"] for r in rows if not r["verdict_stable"]]
    knife = [r["estimand"] for r in rows if r["knife_edge"]]

    payload = {
        "meta": {
            "script": "compare_label_sets.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "label_sets": {n: d["meta"]["label_set"] for n, d in runs.items()},
            "cache_keys": {n: d["meta"]["jacobian_cache_key"] for n, d in runs.items()},
            "shared_operating_point": first,
            "criteria": {
                "K1_rho_min": RHO_MIN,
                "K2_kappa_star": KAPPA_STAR,
                "K3_collapse_max": COLLAPSE_MAX,
                "knife_edge_band": KNIFE_EDGE,
                "knife_edge_rationale": (
                    "the largest geometry-induced shift measured in the one-factor "
                    "contrast (max |delta rho| = 0.0243). An estimand sitting "
                    "closer to the threshold than the pipeline's own geometry "
                    "sensitivity cannot have its verdict attributed to the data."
                ),
            },
        },
        "identified_directions": {
            n: {
                "A_log": d["certificate"]["n_identified_A_log"],
                "B_raw": d["certificate"]["n_identified_B_raw"],
            }
            for n, d in runs.items()
        },
        "tau_plane": {
            n: {
                "landmark": d["tau_plane"]["nearest_landmark"],
                "eigenvalue_ratio": d["tau_plane"]["eigenvalue_ratio"],
                "cos_tau_e": [
                    x["abs_cosine"]
                    for x in d["tau_plane"]["landmark_abs_cosines"]
                    if x["direction"] == "tau_e_only_(1,0)"
                ][0],
            }
            for n, d in runs.items()
        },
        "estimands": rows,
        "verdict_unstable_across_label_sets": unstable,
        "knife_edge_estimands": knife,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "label_set_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    names = list(runs)
    print(f"{'':<38s}" + "".join(f"{n:>16s}" for n in names))
    print(
        "identified A(log)"
        + " " * 21
        + "".join(f"{payload['identified_directions'][n]['A_log']:>16d}" for n in names)
    )
    print(
        "tau |cos| to tau_e"
        + " " * 20
        + "".join(f"{payload['tau_plane'][n]['cos_tau_e']:>16.5f}" for n in names)
    )
    width = 38 + 16 * len(names) + 26
    print("\n" + "=" * width)
    print(f"{'estimand':<38s}" + "".join(f"{n:>16s}" for n in names) + f"  {'stable?':<24s}")
    print("-" * width)
    for r in rows:
        cells = "".join(f"{r['per_label_set'][n]['rho']:>16.4f}" for n in names)
        tag = "yes" if r["verdict_stable"] else "NO - FLIPS"
        if r["knife_edge"]:
            tag += " (knife-edge)"
        print(f"{r['estimand']:<38s}{cells}  {tag:<24s}")
    print("=" * width)

    if unstable:
        print(f"\nverdict flips across label sets: {unstable}")
    if knife:
        print(
            f"within {KNIFE_EDGE} of the K1 threshold, so the criterion cannot "
            f"resolve them: {knife}"
        )
        print("  Report these as rho with its range, not as a binary verdict.")
    if not unstable and not knife:
        print("\nEvery verdict is stable and none sits near the threshold.")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
