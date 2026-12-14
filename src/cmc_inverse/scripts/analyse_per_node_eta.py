"""Rigorous eta-form bounds for the per-node E/I ratios, from the saved factors.

Why this exists
---------------
``run_per_node_saturation.py`` reports, for each admissible draw, the contraction of
each E/I ratio taken at one node alone rather than averaged over nodes. Its bounds
use the earlier construction, which keeps the computed singular vectors and raises
the singular values to ``s + eps``. That is not a bound: Weyl's inequality
constrains singular values, not vectors, so the result is anti-conservative as a
lower bound and over-counts identifications. The two-condition rerun measured that
over-counting directly (counts fell when the form was corrected).

The saturation run saves the R factors of the QR decompositions of J64 and of
J32 - J64, so the singular values of the prior-whitened Jacobian and the Jacobian
error can both be recovered without resimulating anything. This script recovers
them, applies the matrix form

    F_true <= (1 + eta) F_comp + (1 + 1/eta) eps^2 I          (lower bound on kappa)
    F_true >= (1 - eta) F_comp - (1/eta - 1) eps^2 I          (upper bound on kappa)

minimised and maximised over eta on the grid ``analyse_eta_bounds`` uses, and
writes a two-sided interval for every draw, node and ratio. A positive verdict
needs the upper bound at or below kappa*; a lower bound at or below kappa* only
says identification is not excluded.

The error budget is the per-draw float64 forward-versus-reverse discrepancy from
``run_jacobian_precision_audit.py``, the same budget the manuscript's population
results use, not the single-precision budget the saturation run recorded.

A note on denominators
----------------------
``run_per_node_saturation.py`` aggregates its own summary over the draws it calls
decidable, which applies the single-precision cut to its own eps, so that summary
reports 141 even when the folder holds 169 draws. This script uses every draw that
has both a seed record and a factor file, and the manuscript takes its per-node
numbers from here for that reason.

Usage
-----
    python -m cmc_inverse.scripts.analyse_per_node_eta \
        --saturation outputs/per_node_saturation_20261118 \
        --precision outputs/jacobian_precision_rev_20261114 \
        --out outputs/per_node_eta_20261118

Runtime is a few seconds a draw, all of it in one SVD of a 152 x 152 matrix per
draw, so under a minute for the whole population.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

KAPPA_STAR = 0.05
# the fallback budget: the largest float64 relative discrepancy over all draws
EPS_RELATIVE_FALLBACK = 7.70e-15
# the superficial pair, by the population order in cmc/node.py
E_S, I_S = 0, 1
SATURATED_GAIN = 0.1


def responsive_share(draw: dict[str, Any]) -> float:
    """Share of nodes whose superficial pair is responsive, from the per-node rows.

    Every estimand carries the same per-node ``clean`` flags, so the first one is
    enough; taking it from the saved rows keeps this consistent with the counts.
    """
    rows = next(iter(draw["rows"].values()))
    return float(np.mean([bool(r["clean"]) for r in rows]))


def _spearman_local(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman's rho with average ranks, so this script needs no scipy."""

    def rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="stable")
        r = np.empty(v.size, dtype=np.float64)
        r[order] = np.arange(1, v.size + 1, dtype=np.float64)
        s = v[order]
        i = 0
        while i < s.size:
            j = i
            while j + 1 < s.size and s[j + 1] == s[i]:
                j += 1
            if j > i:
                r[order[i : j + 1]] = r[order[i : j + 1]].mean()
            i = j + 1
        return r

    a, b = rank(x), rank(y)
    a -= a.mean()
    b -= b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return 0.0 if den == 0.0 else float((a * b).sum() / den)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--saturation",
        type=Path,
        required=True,
        help="a run_per_node_saturation.py output folder, with factors/",
    )
    ap.add_argument(
        "--precision",
        type=Path,
        default=Path("outputs/jacobian_precision_rev_20261114"),
        help="run_jacobian_precision_audit.py output, for the per-draw eps",
    )
    ap.add_argument("--kappa-star", type=float, default=KAPPA_STAR)
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor
    from cmc_inverse.scripts.run_per_node_saturation import node_gradients

    set_self_connection_box_floor(0.1)
    sat, fac = args.saturation, args.saturation / "factors"
    for p in (sat / "seeds", fac):
        if not p.is_dir():
            raise SystemExit(f"{p} is missing; run run_per_node_saturation.py first")

    # the per-draw float64 budget, relative to the Frobenius norm
    rel: dict[int, float] = {}
    for p in sorted((args.precision / "seeds").glob("seed_*.json")):
        r = json.loads(p.read_text())
        if "eps_64_relative" in r:
            rel[int(r["seed"])] = float(r["eps_64_relative"])

    ks = float(args.kappa_star)
    per_draw: list[dict[str, Any]] = []
    for sp in sorted((sat / "seeds").glob("seed_*.json")):
        rec = json.loads(sp.read_text())
        seed = int(rec["seed"])
        fp = fac / f"seed_{seed:05d}.npz"
        if not fp.exists():
            continue
        z = np.load(fp)
        root, theta = z["root"], z["theta_raw"]
        jw = z["R64"] * root[None, :]
        _, sv, vt = np.linalg.svd(jw, full_matrices=False)
        fro = float(np.linalg.norm(jw, "fro"))
        eps = rel.get(seed, EPS_RELATIVE_FALLBACK) * fro
        sigma = float(rec["sigma"])
        gain = np.asarray(rec["population_gain"], dtype=float)

        # kappa is relative to each estimand's own prior, and a single node's
        # log-ratio carries a wider prior than the average of eight, so a smaller
        # kappa there need not mean a narrower interval. Record both scales.
        def sds(grad: np.ndarray) -> tuple[float, float, float]:
            cw = grad * root
            nu = float(cw @ cw)
            w = vt @ cw
            e = w**2 / nu
            k = float(np.sum(e / (1.0 + (sv / sigma) ** 2)))
            return float(np.sqrt(nu)), float(np.sqrt(k * nu)), k

        from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

        averaged: dict[str, dict[str, float]] = {}
        for name, func in EI_ESTIMANDS.items():
            if name.startswith("log_tau"):
                continue
            grad = func.raw_gradient(theta)
            pr, po, k = sds(grad)
            cw = grad * root
            ab = eta_bounds(vt @ cw, sv, sigma, eps, float(cw @ cw))
            averaged[name] = {
                "prior_sd": pr,
                "posterior_sd": po,
                "full_prior_as_computed": k,
                "full_prior_lower": ab["full_prior_lower"],
                "full_prior_upper": ab["full_prior_upper"],
                "target_only_upper": ab["target_only_upper"],
            }

        rows: dict[str, list[dict[str, float]]] = {}
        for key, grad in node_gradients(theta).items():
            name, node = key.split("@r")
            cw = grad * root
            nu = float(cw @ cw)
            b = eta_bounds(vt @ cw, sv, sigma, eps, nu)
            pr, po, _ = sds(grad)
            rows.setdefault(name, []).append(
                {
                    "node": int(node),
                    "prior_sd": pr,
                    "posterior_sd": po,
                    "full_prior_lower": b["full_prior_lower"],
                    "full_prior_upper": b["full_prior_upper"],
                    "full_prior_as_computed": b["full_prior_as_computed"],
                    "full_prior_raise": b["full_prior_raise"],
                    "target_only_upper": b["target_only_upper"],
                    "clean": bool(
                        gain[int(node), E_S] >= SATURATED_GAIN
                        and gain[int(node), I_S] >= SATURATED_GAIN
                    ),
                }
            )
        for name in rows:
            rows[name].sort(key=lambda r: int(r["node"]))
        per_draw.append(
            {
                "seed": seed,
                "sigma": sigma,
                "eps": eps,
                "eps_relative": eps / fro,
                "rows": rows,
                "node_averaged": averaged,
            }
        )
        print(
            f"seed {seed:>5}  eps {eps:.3e}  "
            + "  ".join(
                f"{n.replace('log_', '')[:12]} min upper "
                f"{min(r['full_prior_upper'] for r in rs):.4f}"
                for n, rs in list(rows.items())[:1]
            ),
            flush=True,
        )

    if not per_draw:
        raise SystemExit("no draw had both a seed record and a factor file")

    summary: dict[str, Any] = {}
    by_seed = {int(d["seed"]): d for d in per_draw}
    names = sorted(per_draw[0]["rows"])
    for name in names:
        cells = [(r, d["seed"]) for d in per_draw for r in d["rows"][name]]
        up = np.array([c["full_prior_upper"] for c, _ in cells])
        lo = np.array([c["full_prior_lower"] for c, _ in cells])
        raise_ = np.array([c["full_prior_raise"] for c, _ in cells])
        clean = np.array([c["clean"] for c, _ in cells])
        summary[name] = {
            "n_cells": int(up.size),
            "n_clean": int(clean.sum()),
            "clean_median_lower": float(np.median(lo[clean])) if clean.any() else None,
            "clean_min_upper": float(up[clean].min()) if clean.any() else None,
            "n_clean_upper_le_kstar": int(np.sum(up[clean] <= ks)),
            "n_clean_lower_le_kstar": int(np.sum(lo[clean] <= ks)),
            # what the superseded construction would have claimed, for comparison
            "n_clean_raise_le_kstar": int(np.sum(raise_[clean] <= ks)),
            "n_saturated_upper_le_kstar": int(np.sum(up[~clean] <= ks)),
            "seeds_clean_upper_le_kstar": sorted(
                {int(s) for (c, s) in cells if c["clean"] and c["full_prior_upper"] <= ks}
            ),
            "max_interval_width": float(np.max(up - lo)),
            # the absolute scale, over responsive nodes only: a single node's
            # interval against the node average's at the same draw
            "clean_posterior_sd_median": float(
                np.median([c["posterior_sd"] for c, _ in cells if c["clean"]])
            ),
            "clean_prior_sd_median": float(
                np.median([c["prior_sd"] for c, _ in cells if c["clean"]])
            ),
            "averaged_posterior_sd_median": float(
                np.median([d["node_averaged"][name]["posterior_sd"] for d in per_draw])
            ),
            "averaged_prior_sd_median": float(
                np.median([d["node_averaged"][name]["prior_sd"] for d in per_draw])
            ),
            "posterior_sd_ratio_median": float(
                np.median(
                    [
                        c["posterior_sd"] / by_seed[s]["node_averaged"][name]["posterior_sd"]
                        for c, s in cells
                        if c["clean"]
                    ]
                )
            ),
        }
        # the node-averaged bound split by how much of the node population is
        # responsive, which is the control the limitations section states: if the
        # resting result were an artefact of saturation it would weaken here
        resp = np.array([responsive_share(d) for d in per_draw])
        avu = np.array([d["node_averaged"][name]["full_prior_upper"] for d in per_draw])
        avl = np.array([d["node_averaged"][name]["full_prior_lower"] for d in per_draw])
        for label, keep in (("mostly_responsive", resp >= 0.5), ("rest", resp < 0.5)):
            if not keep.any():
                continue
            summary[name][label] = {
                "n_draws": int(keep.sum()),
                "median_lower": float(np.median(avl[keep])),
                "min_lower": float(avl[keep].min()),
                "min_upper": float(avu[keep].min()),
                "n_upper_le_kstar": int(np.sum(avu[keep] <= ks)),
            }
        summary[name]["spearman_responsive_vs_lower"] = _spearman_local(resp, avl)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_node_eta.json").write_text(
        json.dumps(
            {
                "meta": {
                    "script": "analyse_per_node_eta.py",
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "saturation_run": str(sat),
                    "precision_run": str(args.precision),
                    "n_draws": len(per_draw),
                    "kappa_star": ks,
                    "bound_form": "eta",
                    "eps": "per-draw float64 forward-versus-reverse relative "
                    "discrepancy times the prior-whitened Frobenius norm",
                    "clean": f"E_s and I_s both with relative sigmoid gain >= {SATURATED_GAIN}",
                    "note": "a positive verdict needs full_prior_upper <= kappa_star; "
                    "full_prior_lower <= kappa_star only says identification is "
                    "not excluded",
                },
                "summary": summary,
                "per_draw": per_draw,
            },
            indent=1,
        )
    )

    print(f"\n{len(per_draw)} draws -> {out / 'per_node_eta.json'}")
    for name in names:
        s = summary[name]
        print(
            f"  {name:38s} clean {s['n_clean']:>4}  "
            f"upper<=k* {s['n_clean_upper_le_kstar']:>3}  "
            f"(raise form would say {s['n_clean_raise_le_kstar']:>3})  "
            f"min upper {s['clean_min_upper']:.4f}  "
            f"posterior SD one node / average {s['posterior_sd_ratio_median']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
