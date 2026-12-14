"""How much must the other priors be trusted for an E/I ratio to look identified?

The paper reports three points on one curve: the contraction with every other
parameter held fixed, under the full declared prior, and with no prior on any
other direction (the target-only kappa). This script computes the whole curve.

In prior-whitened coordinates let u be the unit vector along the estimand. The
prior precision is P(lambda) = u u' + (1/lambda)(I - u u'): the estimand keeps its
declared prior, and every direction orthogonal to it has its prior variance
multiplied by lambda. lambda = 1 is the full declared prior, lambda -> infinity is
the target-only kappa, lambda -> 0 holds every other direction fixed. With the
whitened Jacobian's singular values s_i and right singular vectors V,
w = V' u and x_i = lambda s_i^2 / sigma^2,

    kappa(lambda) = A / (A + B),  A = lambda sum_i w_i^2 / (1 + x_i),
                                  B = sum_i w_i^2 x_i / (1 + x_i),

which is Sherman-Morrison on a diagonal-plus-rank-one matrix, written without
subtraction.

The lower bound at every lambda uses the eta form of analyse_eta_bounds.py, not the
superseded s_i -> s_i + eps raise: Weyl's inequality controls singular values and
says nothing about singular vectors, so raising the computed values while keeping the
computed vectors is not a bound. By Young's inequality, for any eta > 0

    (J+D)'(J+D) <= (1+eta) J'J + (1+1/eta) eps^2 I

for every perturbation with ||D||_2 <= eps, which in the computed right-singular
basis is s_i^2 -> (1+eta) s_i^2 + (1+1/eta) eps^2. kappa(lambda) is antitone in the
Fisher matrix, so each eta gives a valid lower bound at every lambda and the maximum
over the eta grid is the tightest of them. Pass --eta-form to use it; without the
flag the script reproduces the published raise-form numbers.

lambda_star is the largest lambda at which the lower bound is still at most kappa*:
the most the other priors may be relaxed, as a multiple of their declared variance,
with the estimand still identified. lambda_star < 1 means identification needs the
other parameters known more tightly than even the declared prior says.

Input: the per-draw R factors saved by run_per_node_saturation.py (no new
Jacobians). Checks per draw: lambda = 1 must equal the stored full-prior bound and
lambda -> infinity the stored target-only bound.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

FWD_REV_REL = 2.26e-6  # as run_admissible_population
GRID = np.logspace(-6, 8, 57)
# exactly the grid of analyse_eta_bounds.py, so the two pipelines agree to the digit
ETA_GRID = np.logspace(-10.0, 4.0, 281)
# SPM's prior variance for CMC time constants and intrinsic connections
# (spm_cmc_priors.m: V.T = 1/32, V.G = 1/32), on the log scale. Applied here to every
# parameter as an SPM-width comparison prior; SPM has no direct counterpart of H_e,
# H_i, so giving them the same width is our choice, stated as such.
SPM_LOG_VAR = 1.0 / 32.0
PER_DRAW_KEYS = (
    "lambda_star",
    "lambda_star_lower",
    "lambda_star_upper",
    "at_declared_prior",
    "at_declared_prior_upper",
    "target_only_lower",
    "fixed_others_lower",
    "fixed_others_upper",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--factors", type=Path, default=Path("outputs/per_node_saturation_20261109"))
    p.add_argument(
        "--population", type=Path, default=Path("data/derived/admissible_population_20261026")
    )
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--kappa-star", type=float, default=0.05)
    p.add_argument(
        "--eps-relative",
        type=float,
        default=None,
        help="override the per-draw Jacobian error budget with this RELATIVE "
        "value, so eps = value * ||J W||_F. Pass 7.70e-15, the largest "
        "float64 forward-versus-reverse discrepancy over all 169 draws "
        "(run_jacobian_precision_audit), to replace the float32 budget "
        "the published table used. Omitted: the stored float32 budget.",
    )
    p.add_argument(
        "--factor-key",
        default="R64",
        help="name of the Jacobian R factor inside the npz: R64 for "
        "run_per_node_saturation output (141 draws), R_iso for "
        "run_heteroscedastic_population output (all 169).",
    )
    p.add_argument(
        "--diff-key", default="Rdiff", help="name of the J32-J64 R factor: Rdiff or Rdiff_iso."
    )
    p.add_argument(
        "--factors-prewhitened",
        action="store_true",
        help="the saved R factor is of the ALREADY prior-whitened Jacobian "
        "(run_heteroscedastic_population before 2026-11-14 saved these). "
        "The reader then divides the stored root out first, which is exact: "
        "if R_D factors D J'J D then D^-1 R_D factors J'J, so any other "
        "diagonal prior can still be applied. Without this flag the prior "
        "is applied twice and every number is wrong.",
    )
    p.add_argument(
        "--eta-form",
        action="store_true",
        help="compute the lower bound by the rigorous Young/eta substitution "
        "s^2 -> (1+eta) s^2 + (1+1/eta) eps^2, maximised over eta, as in "
        "analyse_eta_bounds.py. Without it the bound raises every computed "
        "singular value by eps while keeping the computed singular vectors, "
        "which is not a bound and is retained only to reproduce the "
        "published numbers.",
    )
    p.add_argument(
        "--skip-per-node",
        action="store_true",
        help="needed with --factor-key R_iso, whose run writes no per-node saturation records.",
    )
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def kappa_curve_s2(w: np.ndarray, s2: np.ndarray, sigma: float, lam: np.ndarray) -> np.ndarray:
    """kappa(lambda) for unit w from SQUARED singular values; s2 may contain zeros."""
    x = lam[:, None] * (s2[None, :] / sigma**2)
    a = lam * np.sum(w**2 / (1.0 + x), axis=1)
    b = np.sum(w**2 * x / (1.0 + x), axis=1)
    out: np.ndarray = a / (a + b)
    return out


def kappa_curve(w: np.ndarray, s: np.ndarray, sigma: float, lam: np.ndarray) -> np.ndarray:
    """kappa(lambda) for unit w; s may contain zeros (finite lambda stays finite)."""
    return kappa_curve_s2(w, s**2, sigma, lam)


def s2_eta_grid(s: np.ndarray, eps: float) -> np.ndarray:
    """Rows of (1+eta) s^2 + (1+1/eta) eps^2, one per eta on ETA_GRID."""
    out: np.ndarray = (1.0 + ETA_GRID)[:, None] * (s**2)[None, :] + (
        (1.0 + 1.0 / ETA_GRID) * eps**2
    )[:, None]
    return out


def kappa_lower_curve(
    w: np.ndarray, s: np.ndarray, sigma: float, lam: np.ndarray, eps: float, eta_form: bool
) -> np.ndarray:
    """Lower bound on kappa(lambda) at every lambda in lam.

    Every eta gives a valid lower bound because kappa is antitone in the Fisher
    matrix, so the elementwise maximum over the grid is also one, and is tighter.
    """
    if not eta_form:
        return kappa_curve(w, s + eps, sigma, lam)
    best = np.full(lam.shape, -np.inf)
    for row in s2_eta_grid(s, eps):
        np.maximum(best, kappa_curve_s2(w, row, sigma, lam), out=best)
    return best


def target_only(w: np.ndarray, s: np.ndarray, sigma: float) -> float:
    if np.any(s <= 0):
        return 1.0
    g = sigma**2 * float(np.sum(w**2 / s**2))
    return g / (1.0 + g)


def _target_only_s2(w: np.ndarray, s2: np.ndarray, sigma: float) -> float:
    if np.any((s2 <= 0.0) & (w != 0.0)):
        return 1.0
    keep = s2 > 0.0
    g = sigma**2 * float(np.sum(w[keep] ** 2 / s2[keep]))
    return g / (1.0 + g)


def target_only_lower(
    w: np.ndarray, s: np.ndarray, sigma: float, eps: float, eta_form: bool
) -> float:
    if not eta_form:
        return target_only(w, s + eps, sigma)
    return max(_target_only_s2(w, row, sigma) for row in s2_eta_grid(s, eps))


def lambda_star(
    w: np.ndarray, s: np.ndarray, sigma: float, ks: float, eps: float, eta_form: bool
) -> float:
    """Largest lambda with the lower bound <= ks (0 if never, inf if always).

    The bound is increasing in lambda for every eta, so the maximum over eta is too
    and the bisection is valid for both forms.
    """

    def bound(lam: float) -> float:
        return float(kappa_lower_curve(w, s, sigma, np.array([lam]), eps, eta_form)[0])

    if target_only_lower(w, s, sigma, eps, eta_form) <= ks:
        return float("inf")
    lo, hi = -12.0, 16.0
    if bound(10.0**lo) > ks:
        return 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bound(10.0**mid) <= ks:
            lo = mid
        else:
            hi = mid
    return float(10.0**lo)


def analyse_draw(
    npz: Path,
    stored: dict[str, Any],
    per_node: dict[str, Any] | None,
    ks: float,
    spm_width: bool = False,
    eps_relative: float | None = None,
    factor_key: str = "R64",
    diff_key: str = "Rdiff",
    prewhitened: bool = False,
    eta_form: bool = False,
) -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS, log_metric_jacobian_diag
    from cmc_inverse.scripts.run_per_node_saturation import node_gradients

    f = np.load(npz)
    root, theta = f["root"], f["theta_raw"]
    stored_root = np.array(root, copy=True)
    unscale = (1.0 / stored_root) if prewhitened else np.ones_like(stored_root)
    if spm_width:  # prior SD in raw theta that gives log-scale SD sqrt(SPM_LOG_VAR)
        root = np.sqrt(SPM_LOG_VAR) / np.abs(log_metric_jacobian_diag(theta))
        stored = {}
    sigma = float(f["signal_std"]) / float(f["snr"])
    jw = (f[factor_key] * unscale[None, :]) * root[None, :]
    _, s, vt = np.linalg.svd(jw, full_matrices=False)
    fro = float(np.linalg.norm(jw, "fro"))
    if eps_relative is None:
        eps = max(
            float(np.linalg.norm((f[diff_key] * unscale[None, :]) * root[None, :], 2)),
            FWD_REV_REL * fro,
        )
    else:
        eps = float(eps_relative) * fro
    grads = {
        n: fn.raw_gradient(theta) for n, fn in EI_ESTIMANDS.items() if not n.startswith("log_tau")
    }
    if per_node is not None:
        grads.update(
            {
                k: v
                for k, v in node_gradients(theta).items()
                if k.split("@")[0] in ("log_gain_ratio", "log_self_inhibition_ratio")
            }
        )
    out: dict[str, Any] = {"eps": eps, "eta_form": bool(eta_form), "rows": {}}
    for name, c in grads.items():
        cw = c * root
        w = vt @ (cw / np.linalg.norm(cw))
        lower = kappa_lower_curve(w, s, sigma, GRID, eps, eta_form)
        row = {
            "lower": lower.tolist(),
            "as_computed": kappa_curve(w, s, sigma, GRID).tolist(),
            "at_declared_prior": float(
                kappa_lower_curve(w, s, sigma, np.array([1.0]), eps, eta_form)[0]
            ),
            "target_only_lower": target_only_lower(w, s, sigma, eps, eta_form),
            "fixed_others_lower": float(
                kappa_lower_curve(w, s, sigma, np.array([1e-12]), eps, eta_form)[0]
            ),
            "lambda_star": lambda_star(w, s, sigma, ks, eps, eta_form),
        }
        if eta_form:  # A2: two-sided bracket; lambda_star_lower is the certified value
            from cmc_inverse.evaluation.prior_tolerance import gamma_star_interval

            gi = gamma_star_interval(w, s, sigma, eps, ks)
            row.update(
                {
                    "lambda_star_lower": gi["gamma_star_lower"],
                    "lambda_star_upper": gi["gamma_star_upper"],
                    "at_declared_prior_upper": gi["kappa_at_1_upper"],
                    "fixed_others_upper": gi["others_fixed_upper"],
                }
            )
        if name in stored:
            row["check_full_prior"] = abs(
                row["at_declared_prior"] - stored[name]["kappa_full_prior_bound"]
            )
            row["check_target_only"] = abs(
                row["target_only_lower"] - stored[name]["kappa_target_only_bound"]
            )
        out["rows"][name] = row
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))
    ks = float(args.kappa_star)
    draws = {}
    kw = {
        "eps_relative": args.eps_relative,
        "factor_key": args.factor_key,
        "diff_key": args.diff_key,
        "prewhitened": bool(args.factors_prewhitened),
        "eta_form": bool(args.eta_form),
    }
    for npz in sorted((args.factors / "factors").glob("seed_*.npz")):
        seed = int(npz.stem.split("_")[1])
        stored = json.loads((args.population / "seeds" / f"seed_{seed:05d}.json").read_text())[
            "certificate"
        ]["rows"]
        if args.eps_relative is not None:
            stored = {}  # the stored bounds used a different eps; the checks would fail
        pn = (
            None
            if args.skip_per_node
            else json.loads((args.factors / "seeds" / f"seed_{seed:05d}.json").read_text())
        )
        rec = analyse_draw(npz, stored, pn, ks, **kw)
        rec["population_gain"] = pn["population_gain"] if pn is not None else None
        rec["spm_width"] = analyse_draw(npz, stored, None, ks, spm_width=True, **kw)["rows"]
        draws[seed] = rec
    if not draws:
        raise SystemExit("no factors found")

    names = [n for n in next(iter(draws.values()))["rows"] if "@" not in n]
    summary: dict[str, Any] = {}
    for n in names:
        ls = np.array([d["rows"][n]["lambda_star"] for d in draws.values()])
        lower = np.array([d["rows"][n]["lower"] for d in draws.values()])
        summary[n] = {
            "lambda_star_median": float(np.median(ls)),
            "lambda_star_q05_q95": [float(np.quantile(ls, 0.05)), float(np.quantile(ls, 0.95))],
            "n_lambda_star_ge_1": int(np.sum(ls >= 1.0)),
            "n_never_even_fixed": int(np.sum(ls == 0.0)),
            "lower_median_curve": np.median(lower, axis=0).tolist(),
            "lower_q05_curve": np.quantile(lower, 0.05, axis=0).tolist(),
            "lower_q95_curve": np.quantile(lower, 0.95, axis=0).tolist(),
            "target_only_lower_median": float(
                np.median([d["rows"][n]["target_only_lower"] for d in draws.values()])
            ),
            "at_declared_prior_median": float(
                np.median([d["rows"][n]["at_declared_prior"] for d in draws.values()])
            ),
            "fixed_others_median": float(
                np.median([d["rows"][n]["fixed_others_lower"] for d in draws.values()])
            ),
            "max_check_full_prior": float(
                max(d["rows"][n].get("check_full_prior", 0.0) for d in draws.values())
            ),
            "max_check_target_only": float(
                max(d["rows"][n].get("check_target_only", 0.0) for d in draws.values())
            ),
        }
        if args.eta_form:
            rows_n = [d["rows"][n] for d in draws.values()]
            ll = np.array([r["lambda_star_lower"] for r in rows_n])
            lu = np.array([r["lambda_star_upper"] for r in rows_n])
            up = np.array([r["at_declared_prior_upper"] for r in rows_n])
            summary[n].update(
                {
                    "lambda_star_lower_median": float(np.median(ll)),
                    "lambda_star_lower_q05_q95": [
                        float(np.quantile(ll, 0.05)),
                        float(np.quantile(ll, 0.95)),
                    ],
                    "lambda_star_upper_median": float(np.median(lu)),
                    "max_log10_bracket_width": float(
                        np.max(
                            np.abs(
                                np.log10(np.where(lu > 0, lu, 1.0))
                                - np.log10(np.where(ll > 0, ll, 1.0))
                            )
                        )
                    ),
                    "n_lambda_star_lower_ge_1": int(np.sum(ll >= 1.0)),
                    "n_lambda_star_lower_zero": int(np.sum(ll == 0.0)),
                    "n_identified_upper": int(np.sum(up <= ks)),
                    "n_excluded_lower": int(
                        np.sum(np.array([r["at_declared_prior"] for r in rows_n]) > ks)
                    ),
                    "at_declared_prior_upper_median": float(np.median(up)),
                    "fixed_others_upper_median": float(
                        np.median([r["fixed_others_upper"] for r in rows_n])
                    ),
                }
            )
    # per-node, split by whether the node's superficial pair is responsive (gain >= 0.1)
    per_node: dict[str, Any] = {}
    for base in () if args.skip_per_node else ("log_gain_ratio", "log_self_inhibition_ratio"):
        clean: list[float] = []
        sat: list[float] = []
        for d in draws.values():
            g = np.array(d["population_gain"])
            for node in range(g.shape[0]):
                ls_ = d["rows"][f"{base}@r{node}"]["lambda_star"]
                (clean if g[node, 0] >= 0.1 and g[node, 1] >= 0.1 else sat).append(ls_)
        per_node[base] = {
            "clean_n": len(clean),
            "clean_lambda_star_median": float(np.median(clean)),
            "saturated_n": len(sat),
            "saturated_lambda_star_median": float(np.median(sat)),
            "clean_n_lambda_star_ge_1": int(np.sum(np.array(clean) >= 1.0)),
        }
    spm: dict[str, Any] = {}
    for n in names:
        rows = [d["spm_width"][n] for d in draws.values()]
        spm[n] = {
            k: float(np.median([r[k] for r in rows]))
            for k in (
                "at_declared_prior",
                "target_only_lower",
                "fixed_others_lower",
                "lambda_star",
            )
        }
        spm[n]["n_full_prior_le_kstar"] = int(sum(r["at_declared_prior"] <= ks for r in rows))
        if args.eta_form:  # the Box 1 rule: identified iff the UPPER end is <= kappa*
            spm[n]["n_identified_upper"] = int(
                sum(r["at_declared_prior_upper"] <= ks for r in rows)
            )
            spm[n]["at_declared_prior_upper_median"] = float(
                np.median([r["at_declared_prior_upper"] for r in rows])
            )
            spm[n]["lambda_star_lower_median"] = float(
                np.median([r["lambda_star_lower"] for r in rows])
            )
        spm[n]["at_declared_prior_q05_q95"] = [
            float(np.quantile([r["at_declared_prior"] for r in rows], q)) for q in (0.05, 0.95)
        ]
    payload = {
        "meta": {
            "script": "analyse_prior_trust.py",
            "bound_form": "eta" if args.eta_form else "raise",
            "eps_relative": args.eps_relative,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_draws": len(draws),
            "kappa_star": ks,
            "grid": GRID.tolist(),
            "eps_relative_override": args.eps_relative,
            "factor_key": args.factor_key,
            "factors_prewhitened": bool(args.factors_prewhitened),
            "definition": "nuisance prior variance multiplied by lambda in "
            "prior-whitened coordinates orthogonal to the target",
        },
        "node_averaged": summary,
        "per_node": per_node,
        "spm_width_prior": {"log_scale_variance": SPM_LOG_VAR, "medians": spm},
        "per_draw": {
            str(k): {
                n: {kk: v[kk] for kk in PER_DRAW_KEYS if kk in v} for n, v in d["rows"].items()
            }
            for k, d in draws.items()
        },
        # per-draw SPM-width values, not only their medians: a figure that
        # shows the distribution under the comparison prior needs these
        "per_draw_spm_width": {
            str(k): {
                n: {kk: v[kk] for kk in PER_DRAW_KEYS if kk in v}
                for n, v in d["spm_width"].items()
                if "@" not in n
            }
            for k, d in draws.items()
        },
    }
    (args.out / "prior_trust.json").write_text(json.dumps(payload, indent=1))
    print(f"{len(draws)} draws")
    for n, v in summary.items():
        print(
            f"  {n:38s} lambda* median {v['lambda_star_median']:.3g} "
            f"[5-95%: {v['lambda_star_q05_q95'][0]:.3g}, {v['lambda_star_q05_q95'][1]:.3g}]  "
            f">=1 at {v['n_lambda_star_ge_1']}  never {v['n_never_even_fixed']}  "
            f"| kappa: fixed {v['fixed_others_median']:.2e}, declared "
            f"{v['at_declared_prior_median']:.3f}  | checks "
            f"{v['max_check_full_prior']:.1e}/{v['max_check_target_only']:.1e}"
        )
    for n, v in spm.items():
        print(
            f"  SPM-width {n:38s} full prior {v['at_declared_prior']:.3f} (<=k* at "
            f"{v['n_full_prior_le_kstar']})  target-only {v['target_only_lower']:.4f}  "
            f"lambda* {v['lambda_star']:.3g}"
        )
    for n, v in per_node.items():
        print(
            f"  per-node {n}: lambda* median clean {v['clean_lambda_star_median']:.3g} "
            f"(n={v['clean_n']}, >=1 at {v['clean_n_lambda_star_ge_1']}), saturated "
            f"{v['saturated_lambda_star_median']:.3g} (n={v['saturated_n']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
