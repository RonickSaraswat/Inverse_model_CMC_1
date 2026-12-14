"""Does the prior art's quantity determine this paper's verdict?

Why this exists
---------------
The paper concedes that the contraction is close to two established objects: the
goal-oriented comparison of posterior with prior covariance for a scalar quantity
\\citep{Spantini2017}, which is the contraction under the full declared prior, and
the prior-sensitivity derivative of \\citet{Millar2004}, which is a *local*
derivative of the posterior with respect to the prior. A reviewer is entitled to
ask whether the criterion used here is a re-derivation of either. Until now the
paper had no worked case where they disagree, which is the weakest point in its
novelty claim.

This script measures the disagreement in the paper's own system. In prior-whitened
coordinates the prior precision is ``P(lambda) = u u' + (1/lambda)(I - u u')``, as
in ``analyse_prior_trust.py``: the estimand keeps its declared prior and every
orthogonal direction has its prior variance multiplied by lambda. Three quantities
are computed for each of the 169 admissible draws and each of the six node-averaged
estimands:

* ``kappa_full``, the contraction at lambda = 1. This is the established quantity.
* ``slope``, ``d log kappa / d log lambda`` at lambda = 1, by a central difference on
  the exact curve. This is the local prior-sensitivity object.
* ``lambda_star``, the largest lambda at which the rigorous eta-form lower bound is
  still at or below kappa*: how far the other priors may be relaxed with the
  estimand still identified. This is what the paper's criterion turns on.

The question is whether either established quantity orders the estimands the way
``lambda_star`` does. Where the orderings differ, a study that reports the
established quantity and a study that reports this one reach different conclusions
about which quantity is worth interpreting, and the criterion is not a
re-derivation.

What this does not claim. The orderings could agree, in which case the paper should
say so and withdraw the independence claim. The script reports whichever way the
numbers fall, and the two Kendall coefficients are the answer either way.

Input: the per-draw R factors saved by ``run_per_node_saturation.py``, and the
per-draw float64 error budget from ``run_jacobian_precision_audit.py``. No new
Jacobians and no simulation.

    python -m cmc_inverse.scripts.analyse_criterion_divergence \
        --saturation outputs/per_node_saturation_20261118 \
        --precision outputs/jacobian_precision_rev_20261114 \
        --out outputs/criterion_divergence_20261119

Runtime: about one SVD a draw plus the lambda bisections, a few minutes in all.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

KAPPA_STAR = 0.05
EPS_RELATIVE_FALLBACK = 7.70e-15
# the finite difference for the log-log slope at lambda = 1, in dex
DLOG = 1e-4


def _rank(v: np.ndarray) -> np.ndarray:
    """Average ranks, so this script needs no scipy."""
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


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    a, b = _rank(np.asarray(x, float)), _rank(np.asarray(y, float))
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return 0.0 if den == 0.0 else float((a * b).sum() / den)


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Tie-aware Kendall tau-b, on the small vectors this script compares."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = x[i] - x[j], y[i] - y[j]
            if a == 0.0 and b == 0.0:
                tx += 1
                ty += 1
            elif a == 0.0:
                tx += 1
            elif b == 0.0:
                ty += 1
            elif a * b > 0:
                conc += 1
            else:
                disc += 1
    n0 = n * (n - 1) // 2
    den = float(np.sqrt((n0 - tx) * (n0 - ty)))
    return 0.0 if den == 0.0 else (conc - disc) / den


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--saturation", type=Path, required=True)
    ap.add_argument(
        "--precision", type=Path, default=Path("outputs/jacobian_precision_rev_20261114")
    )
    ap.add_argument("--kappa-star", type=float, default=KAPPA_STAR)
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.scripts.analyse_prior_trust import (
        kappa_curve,
        lambda_star,
        target_only_lower,
    )
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(0.1)
    sat, fac = args.saturation, args.saturation / "factors"
    for p in (sat / "seeds", fac):
        if not p.is_dir():
            raise SystemExit(f"{p} is missing; run run_per_node_saturation.py first")

    rel: dict[int, float] = {}
    for p in sorted((args.precision / "seeds").glob("seed_*.json")):
        r = json.loads(p.read_text())
        if "eps_64_relative" in r:
            rel[int(r["seed"])] = float(r["eps_64_relative"])

    ks = float(args.kappa_star)
    names = [n for n in EI_ESTIMANDS if not n.startswith("log_tau")]
    lam_lo = np.array([10.0**-DLOG])
    lam_hi = np.array([10.0**DLOG])
    one = np.array([1.0])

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
        eps = rel.get(seed, EPS_RELATIVE_FALLBACK) * float(np.linalg.norm(jw, "fro"))
        sigma = float(rec["sigma"])

        row: dict[str, dict[str, float]] = {}
        for name in names:
            grad = EI_ESTIMANDS[name].raw_gradient(theta)
            cw = grad * root
            w = (vt @ cw) / float(np.sqrt(cw @ cw))
            k1 = float(kappa_curve(w, sv, sigma, one)[0])
            klo = float(kappa_curve(w, sv, sigma, lam_lo)[0])
            khi = float(kappa_curve(w, sv, sigma, lam_hi)[0])
            slope = (np.log(khi) - np.log(klo)) / (2.0 * DLOG * np.log(10.0))
            row[name] = {
                "kappa_full": k1,
                "loglog_slope_at_declared": float(slope),
                "lambda_star": lambda_star(w, sv, sigma, ks, eps, True),
                "target_only_lower": target_only_lower(w, sv, sigma, eps, True),
            }
        per_draw.append({"seed": seed, "sigma": sigma, "eps": eps, "estimands": row})
        print(
            f"seed {seed:>5}  "
            + "  ".join(
                f"{n.replace('log_', '')[:10]} k1={row[n]['kappa_full']:.3f} "
                f"slope={row[n]['loglog_slope_at_declared']:+.3f} "
                f"l*={row[n]['lambda_star']:.2e}"
                for n in names[:2]
            )
        )

    if not per_draw:
        raise SystemExit("no draws with both a seed record and a factor file")

    # per-draw agreement between each established quantity and lambda_star
    tau_full, tau_slope = [], []
    for d in per_draw:
        r = d["estimands"]
        kf = np.array([r[n]["kappa_full"] for n in names])
        sl = np.array([r[n]["loglog_slope_at_declared"] for n in names])
        lst = np.array([r[n]["lambda_star"] for n in names])
        # a smaller kappa_full and a larger lambda_star both mean better determined,
        # so compare -kappa_full with lambda_star to put them on the same orientation
        t_f = kendall_tau_b(-kf, lst)
        t_s = kendall_tau_b(sl, lst)
        d["kendall_kappa_full_vs_lambda_star"] = t_f
        d["kendall_slope_vs_lambda_star"] = t_s
        tau_full.append(t_f)
        tau_slope.append(t_s)

    # pooled, over every draw-and-estimand pair with a finite positive lambda_star
    pool_kf, pool_sl, pool_l = [], [], []
    n_zero = n_inf = 0
    for d in per_draw:
        for n in names:
            r = d["estimands"][n]
            ls = r["lambda_star"]
            if ls == 0.0:
                n_zero += 1
                continue
            if not np.isfinite(ls):
                n_inf += 1
                continue
            pool_kf.append(r["kappa_full"])
            pool_sl.append(r["loglog_slope_at_declared"])
            pool_l.append(np.log10(ls))

    # the sharpest form: every within-draw pair of estimands, concordant or not
    import itertools

    n_pairs_total = n_pairs_zero = n_concordant = n_inverted = 0
    inversions: dict[str, int] = {}
    for d in per_draw:
        r = d["estimands"]
        for a, b in itertools.combinations(names, 2):
            n_pairs_total += 1
            la, lb = r[a]["lambda_star"], r[b]["lambda_star"]
            if la == 0.0 or lb == 0.0:
                n_pairs_zero += 1
                continue
            ka, kb = r[a]["kappa_full"], r[b]["kappa_full"]
            if (kb - ka) * (la - lb) < 0.0:
                n_inverted += 1
                key = f"{a} vs {b}"
                inversions[key] = inversions.get(key, 0) + 1
            else:
                n_concordant += 1

    summary: dict[str, Any] = {
        "n_draws": len(per_draw),
        "pair_ordering": {
            "n_pairs": n_pairs_total,
            "n_excluded_lambda_star_zero": n_pairs_zero,
            "n_comparable": n_pairs_total - n_pairs_zero,
            "n_concordant": n_concordant,
            "n_inverted": n_inverted,
            "inversions_by_pair": dict(sorted(inversions.items(), key=lambda kv: -kv[1])),
        },
        "n_estimands": len(names),
        "estimands": names,
        "per_draw_kendall": {
            "kappa_full_vs_lambda_star": {
                "median": float(np.median(tau_full)),
                "min": float(np.min(tau_full)),
                "max": float(np.max(tau_full)),
                "n_perfect": int(sum(1 for t in tau_full if t >= 1.0 - 1e-12)),
                "n_draws": len(tau_full),
            },
            "slope_vs_lambda_star": {
                "median": float(np.median(tau_slope)),
                "min": float(np.min(tau_slope)),
                "max": float(np.max(tau_slope)),
                "n_perfect": int(sum(1 for t in tau_slope if t >= 1.0 - 1e-12)),
                "n_draws": len(tau_slope),
            },
        },
        "pooled": {
            "n_pairs": len(pool_l),
            "n_lambda_star_zero": n_zero,
            "n_lambda_star_infinite": n_inf,
            "spearman_kappa_full_vs_log_lambda_star": spearman(np.array(pool_kf), np.array(pool_l))
            if pool_l
            else None,
            "spearman_slope_vs_log_lambda_star": spearman(np.array(pool_sl), np.array(pool_l))
            if pool_l
            else None,
        },
        "per_estimand_medians": {
            n: {
                "kappa_full": float(
                    np.median([d["estimands"][n]["kappa_full"] for d in per_draw])
                ),
                "loglog_slope_at_declared": float(
                    np.median([d["estimands"][n]["loglog_slope_at_declared"] for d in per_draw])
                ),
                "lambda_star": float(
                    np.median([d["estimands"][n]["lambda_star"] for d in per_draw])
                ),
            }
            for n in names
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    out = {
        "meta": {
            "script": Path(__file__).name,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "saturation_run": str(args.saturation),
            "precision_run": str(args.precision),
            "kappa_star": ks,
            "bound_form": "eta",
            "dlog": DLOG,
            "note": "kappa_full is the contraction at the declared prior, the "
            "established quantity; loglog_slope_at_declared is the local "
            "prior-sensitivity object; lambda_star is what this paper's "
            "criterion turns on. Orientation: -kappa_full and lambda_star "
            "both increase with how well determined the estimand is.",
        },
        "summary": summary,
        "per_draw": per_draw,
    }
    (args.out / "criterion_divergence.json").write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out / 'criterion_divergence.json'}")
    pd_k = summary["per_draw_kendall"]
    print(f"draws: {summary['n_draws']}")
    print("Kendall tau against lambda_star, over the six estimands within a draw:")
    for key in ("kappa_full_vs_lambda_star", "slope_vs_lambda_star"):
        s = pd_k[key]
        print(
            f"  {key:34s} median {s['median']:+.3f}  "
            f"range {s['min']:+.3f} to {s['max']:+.3f}  "
            f"perfect at {s['n_perfect']} of {s['n_draws']} draws"
        )
    p = summary["pooled"]
    print(
        f"pooled over {p['n_pairs']} pairs "
        f"({p['n_lambda_star_zero']} with lambda_star 0, "
        f"{p['n_lambda_star_infinite']} infinite):"
    )
    print(
        f"  Spearman kappa_full vs log lambda_star {p['spearman_kappa_full_vs_log_lambda_star']}"
    )
    print(f"  Spearman slope      vs log lambda_star {p['spearman_slope_vs_log_lambda_star']}")
    po = summary["pair_ordering"]
    print(
        f"within-draw pairs: {po['n_comparable']} comparable of {po['n_pairs']} "
        f"({po['n_excluded_lambda_star_zero']} excluded because one lambda_star is 0)"
    )
    print(f"  concordant {po['n_concordant']}, inverted {po['n_inverted']}")
    for k, v in po["inversions_by_pair"].items():
        print(f"    {v:4d}  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
