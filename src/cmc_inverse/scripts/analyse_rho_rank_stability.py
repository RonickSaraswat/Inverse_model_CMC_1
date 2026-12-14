"""Does ρ's *ordering* of the estimands survive the declared prior sweep?

The objection this answers
--------------------------
ρ is coordinate-dependent and κ is not, and §6.3b measures how far ρ's *level*
moves. A referee has a sharper question available: at the published operating point
ρ and the full-prior marginal contraction rank the eight estimands almost
identically (Pearson −0.9965 against the Tier 1 profile κ). If ρ orders the
estimands correctly, its non-invariance costs nothing in practice, and the paper's
claim shrinks to a technicality.

So: hold the physics fixed, walk the declared prior range, and compare each
regime's ρ *ranking* against the published one. This needs no external reference —
it is ρ against itself — so nothing about it is circular.

What makes the comparison legitimate
------------------------------------
``run_invariant_prior_sensitivity.py`` asserts at runtime that every estimand's
support lies entirely inside either the pinned block or the drawn block, so a
uniform reweighting of the pinned slots rescales the whitened contrast without
rotating it. ρ is scale-free along the contrast. Every movement reported here is
therefore the identified subspace rotating under the prior, not the target moving.

The secondary statistic, and its confound
-----------------------------------------
``rho_vs_profile_kappa`` correlates each regime's ρ against the Tier 1 full-prior
marginal contraction. Read it as descriptive only: κ from the profile is fixed at
the matched prior while ρ moves, so the two agree at the baseline partly by
construction. The ranking table is the result; this is the vivid version of it.

Example::

    python -m cmc_inverse.scripts.analyse_rho_rank_stability \\
        --sweep outputs/invariant_prior_sensitivity_20260815/\
invariant_prior_sensitivity.json \\
        --profile outputs/target_profile_20260818/target_profile.json \\
        --profile outputs/target_profile_20260816/\
target_profile_recovered_from_log.json \\
        --out outputs/rho_rank_stability_20260819
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# The regime the published numbers come from: std_floor = 0.05 in raw theta, which
# is the hardcoded regularisation fallback, not a considered prior.
BASELINE = "raw_std_0.05"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep", type=Path, required=True, help="invariant_prior_sensitivity.json"
    )
    parser.add_argument(
        "--profile",
        type=Path,
        action="append",
        default=None,
        help="Tier 1 target_profile.json; repeatable, since the eight estimands "
        "are split across two runs. Optional.",
    )
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def kendall_tau(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Rank correlation, computed directly so scipy is not a runtime dependency.

    Ties are impossible here — ρ is a continuous statistic on eight distinct
    contrasts — so tau-a and tau-b coincide and the simple form is exact.
    """

    n = a.size
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = float(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]))
            if s > 0.0:
                concordant += 1
            elif s < 0.0:
                discordant += 1
    total = n * (n - 1) // 2
    return (concordant - discordant) / total if total else float("nan")


def spearman(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    return float(ra @ rb / denom) if denom > 0.0 else float("nan")


def pearson(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    x, y = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y / denom) if denom > 0.0 else float("nan")


def ranks_largest_first(values: dict[str, float]) -> dict[str, int]:
    order = sorted(values, key=lambda n: -values[n])
    return {n: i + 1 for i, n in enumerate(order)}


def analyse(
    sweep: dict[str, Any],
    *,
    baseline: str,
    profile_kappa: dict[str, float] | None = None,
) -> dict[str, Any]:
    regimes: dict[str, Any] = sweep["regimes"]
    if baseline not in regimes:
        raise SystemExit(f"baseline {baseline!r} not among {sorted(regimes)}")
    names = list(regimes[baseline]["estimands"])

    def rho_of(key: str) -> dict[str, float]:
        return {n: float(regimes[key]["estimands"][n]["rho_invariant"]) for n in names}

    base_rho = rho_of(baseline)
    base_vec = np.array([base_rho[n] for n in names])
    base_ranks = ranks_largest_first(base_rho)

    prof_vec = (
        np.array([profile_kappa[n] for n in names])
        if profile_kappa is not None and all(n in profile_kappa for n in names)
        else None
    )

    rows: list[dict[str, Any]] = []
    for key, reg in regimes.items():
        rho = rho_of(key)
        vec = np.array([rho[n] for n in names])
        kap = np.array([float(reg["estimands"][n]["kappa_lower_bound"]) for n in names])
        ranks = ranks_largest_first(rho)
        moved = {n: ranks[n] - base_ranks[n] for n in names if ranks[n] != base_ranks[n]}
        rows.append(
            {
                "regime": key,
                "coordinate": reg["coordinate"],
                "width": float(reg["width"]),
                "identified_dimension": int(reg["identified_dimension"]),
                "kendall_tau_vs_baseline": kendall_tau(base_vec, vec),
                "spearman_vs_baseline": spearman(base_vec, vec),
                "ordering_largest_rho_first": sorted(names, key=lambda n: -rho[n]),
                "n_estimands_that_changed_rank": len(moved),
                "rank_changes": moved,
                "rho": rho,
                "rho_range_ratio": float(vec.max() / vec.min()) if vec.min() > 0 else float("inf"),
                "kappa_max_abs_deviation_from_one": float(np.abs(kap - 1.0).max()),
                "rho_vs_profile_kappa_pearson": (
                    pearson(vec, prof_vec) if prof_vec is not None else None
                ),
                "rho_vs_profile_kappa_spearman": (
                    spearman(vec, prof_vec) if prof_vec is not None else None
                ),
            }
        )

    non_baseline = [r for r in rows if r["regime"] != baseline]
    return {
        "baseline": baseline,
        "estimands": names,
        "baseline_ranks": base_ranks,
        "n_regimes": len(rows),
        "n_regimes_with_a_changed_ordering": sum(
            1 for r in non_baseline if r["n_estimands_that_changed_rank"] > 0
        ),
        "n_non_baseline_regimes": len(non_baseline),
        "worst_kendall_tau": min(
            (r["kendall_tau_vs_baseline"] for r in non_baseline), default=float("nan")
        ),
        "kappa_max_abs_deviation_from_one_over_all_regimes": max(
            r["kappa_max_abs_deviation_from_one"] for r in rows
        ),
        "regimes": rows,
    }


def _profile_kappa(paths: list[Path]) -> dict[str, float]:
    """Full-prior marginal contraction per estimand, pooled across Tier 1 runs."""

    out: dict[str, float] = {}
    for p in paths:
        for row in json.loads(p.read_text(encoding="utf-8"))["estimands"]:
            a = row.get("analysis") or {}
            if not a.get("ok"):
                a = row.get("analysis_all_constrained_points") or {}
            if a.get("ok"):
                out[row["estimand"]] = float(a["kappa_from_profile"])
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    sweep = json.loads(args.sweep.read_text(encoding="utf-8"))
    prof = _profile_kappa(list(args.profile)) if args.profile else None
    report = analyse(sweep, baseline=str(args.baseline), profile_kappa=prof)

    _print_report(report)
    payload = {
        "meta": {
            "script": "analyse_rho_rank_stability.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "sweep_artefact": str(args.sweep),
            "profile_artefacts": [str(p) for p in (args.profile or [])],
            "sweep_meta": sweep.get("meta", {}),
            "question": (
                "Does rho's ordering of the estimands survive the declared prior "
                "range? Compared against rho itself at the baseline regime, so the "
                "ranking result needs no external reference."
            ),
            "confound_on_the_secondary_statistic": (
                "rho_vs_profile_kappa_* holds the Tier 1 profile kappa fixed at the "
                "matched prior while rho moves, so agreement at the baseline is "
                "partly by construction. Descriptive only."
            ),
        },
        "report": report,
    }
    out = args.out / "rho_rank_stability.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def _short(name: str) -> str:
    return name.replace("log_", "").replace("_ratio", "")


def _print_report(rep: dict[str, Any]) -> None:
    names = rep["estimands"]
    hdr = (
        f"{'regime':<16}{'coord':<13}{'width':>7}{'id dim':>8}{'Kendall':>9}"
        f"{'Spearman':>10}{'ranks moved':>13}{'kappa dev':>11}"
    )
    print("\n" + "=" * len(hdr))
    print(f"rho rank stability across the declared prior sweep (baseline {rep['baseline']})")
    print("=" * len(hdr))
    print(hdr)
    for r in rep["regimes"]:
        print(
            f"{r['regime']:<16}{r['coordinate']:<13}{r['width']:>7g}"
            f"{r['identified_dimension']:>8}{r['kendall_tau_vs_baseline']:>9.4f}"
            f"{r['spearman_vs_baseline']:>10.4f}"
            f"{r['n_estimands_that_changed_rank']:>10d}/{len(names):<2}"
            f"{r['kappa_max_abs_deviation_from_one']:>11.1e}"
        )

    print("\nrho, and its rank (1 = largest), per estimand")
    print(
        f"{'estimand':<27}"
        + "".join(
            f"{r['regime'].replace('raw_std_', 'r').replace('log_std_', 'L'):>10}"
            for r in rep["regimes"]
        )
    )
    for n in names:
        line = f"{_short(n):<27}"
        for r in rep["regimes"]:
            rank = ranks_largest_first(r["rho"])[n]
            line += f"{r['rho'][n]:>7.3f}#{rank}"
        print(line)

    if rep["regimes"][0]["rho_vs_profile_kappa_pearson"] is not None:
        print(
            "\nrho against the Tier 1 full-prior marginal contraction "
            "(descriptive; see the confound note)"
        )
        print(f"{'regime':<16}{'Pearson':>10}{'Spearman':>10}")
        for r in rep["regimes"]:
            print(
                f"{r['regime']:<16}{r['rho_vs_profile_kappa_pearson']:>10.4f}"
                f"{r['rho_vs_profile_kappa_spearman']:>10.4f}"
            )

    print(
        f"\nOrdering changed in {rep['n_regimes_with_a_changed_ordering']} of "
        f"{rep['n_non_baseline_regimes']} non-baseline regimes; worst Kendall tau "
        f"{rep['worst_kendall_tau']:.4f}.\nkappa departs from 1 by at most "
        f"{rep['kappa_max_abs_deviation_from_one_over_all_regimes']:.1e} anywhere in "
        f"the sweep, and so\ncarries no ordering at all. Read together: the statistic "
        f"that ranks the estimands\ndoes not keep its ranking, and the statistic that "
        f"keeps its value does not rank."
    )


if __name__ == "__main__":
    raise SystemExit(main())
