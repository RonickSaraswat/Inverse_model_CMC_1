"""A4: data-only profile likelihoods on the stationary cross-spectrum.

Why
---
Every verdict in the paper is local: it uses the sensitivity matrix at one operating point.
The SI's profile checks (``run_target_profile.py``) profiled the negative log POSTERIOR, so
they test the full-prior Laplace width, not the data-only claim. This script profiles the
data alone: no prior on any parameter, only a box, so that a flat profile is a global
(within the box) version of "the data leave the ratio where its prior placed it".

What is computed
----------------
For a target tau(theta) (an E/I log-ratio, exact, not linearised) and values t on a grid,

    chi2_prof(t) = min over (theta, z)  || (y0 - g(theta, z)) / sigma ||^2
                   subject to tau(theta) = t,  (theta, z) in the box,  stable fixed point,

with y0 the noise-free prediction at the operating point, so chi2_prof(t0) = 0 and the
profile is the expected one (Raue et al. 2009). A target is not identified by the data on
[a, b] if chi2_prof stays below 3.84 (the 95% likelihood-ratio threshold, 1 d.o.f.) there.

* grid: t0 + k * SD_prior(tau), k = -3 ... 3 in steps of 0.5, walked outward from t0 with
  warm starts;
* box: prior mean +- 3 prior SD for every one of the 188 parameters, widened to contain the
  operating point. Inside the box nothing is penalised;
* optimiser: Levenberg-Marquardt in prior-SD units with the linearised equality constraint
  solved exactly at each step (KKT), an exact Newton correction of tau afterwards, bounds by
  an active set, and every trial rejected if the fixed point is lost or unstable.

This is a local optimiser walked along the grid, so a flat profile means no parameter set
reachable along that path fits worse; it cannot rule out a better-fitting distant set, which
would only make the profile flatter. A rising profile would contradict the local verdict and
is the outcome to look for.

Cost: about 1 to 3 min per grid point (each iteration needs one Jacobian, about 3 s);
13 points x 3 targets is about 1 to 2 h per seed. One JSON per (seed, target); resumable.

    caffeinate -i python -m cmc_inverse.scripts.run_stationary_profile \
      --seeds 203,16,177,30 --out outputs/stationary_profile_a4_20261124
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

TARGETS = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_self_inhibition_ratio",
    "control_leading",
)
CHI2_95 = 3.841458820694124


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seeds", default="203,16,177,30")
    p.add_argument("--targets", default=",".join(TARGETS))
    p.add_argument("--neural-to-noise", type=float, default=10.0)
    p.add_argument("--snr", type=float, default=40.0)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--box-sd", type=float, default=3.0)
    p.add_argument("--k-max", type=float, default=3.0)
    p.add_argument("--k-step", type=float, default=0.5)
    p.add_argument("--max-iter", type=int, default=40)
    p.add_argument(
        "--repair",
        action="store_true",
        help="refit only the unresolved points (chi2 >= 3.84 and not converged) of "
        "existing E/I profiles, from the nearest resolved neighbours; the "
        "original results are kept under 'first_pass'",
    )
    p.add_argument("--repair-max-iter", type=int, default=150)
    p.add_argument("--repair-starts", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def setup(seed: int, args: argparse.Namespace) -> dict[str, Any]:
    """Operating point, model, noise-free data, sigma, prior SD: as run_stationary_test."""
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_stationary_csd_probe as probe

    pargs = probe.parse_args(
        [
            "--certificate",
            "data/derived/channel_certificate_20260804/channel_certificate.json",
            "--matched-leadfield",
            "data/derived/matched_leadfield_20260804",
            "--jacobian-manifest",
            "data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json",
            "--out",
            str(args.out),
        ]
    )
    op = probe._operating_point(pargs, seed)
    m = StationaryCSD(op, np.arange(1.0, 45.0))
    theta_rc = np.asarray(op["theta_raw"], dtype=np.float64)
    theta = theta_rc.reshape(-1)
    m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    z = np.zeros(m.noise.size)
    diag = m.iu[0] == m.iu[1]
    auto = np.zeros(2 * len(m.freqs) * len(m.iu[0]), dtype=bool)
    auto[: len(m.freqs) * len(m.iu[0])] = np.tile(diag, len(m.freqs))
    y0 = m.predict(theta, z)
    z2 = z.copy()
    z2[-1] = np.log(2.0)
    neural = m.predict(theta, z2) - y0
    noise = y0 - neural
    z[-1] = np.log(float(args.neural_to_noise) * noise[auto].mean() / neural[auto].mean())
    p0 = np.concatenate([theta, z])
    y = m.predict(theta, z)
    sigma = float(np.sqrt(np.mean((y - y.mean()) ** 2))) / float(args.snr)
    sd_theta = 1.0 / np.sqrt(local_theta_prior_precision_diag(m.r))
    nz_mu, sd_noise = m.noise.prior()
    from cmc_inverse.evaluation.laplace_map import PriorRegime, build_local_theta_prior

    prior = build_local_theta_prior(
        n_regions=int(op["n_regions"]), regime=PriorRegime.MATCHED_SIMULATOR, tight_scale=1.0
    )
    mu = np.concatenate([np.asarray(prior.mean, dtype=np.float64), nz_mu])
    mu[-1] = z[-1]  # the gain prior is centred where the operating point puts it
    sd = np.concatenate([sd_theta, sd_noise])
    lo = np.minimum(mu - args.box_sd * sd, p0)
    hi = np.maximum(mu + args.box_sd * sd, p0)
    return {
        "m": m,
        "theta_shape": theta_rc.shape,
        "p0": p0,
        "y": y,
        "sigma": sigma,
        "sd": sd,
        "lo": lo,
        "hi": hi,
        "x_warm": m._x_warm.copy(),
    }


def predict(st: dict[str, Any], p: np.ndarray, jac: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Prediction (and Jacobian) at p; raises RuntimeError off a stable fixed point."""
    m = st["m"]
    n_t = int(np.prod(st["theta_shape"]))
    if jac:
        g, j = m.predict_and_jacobian(p[:n_t], p[n_t:])
    else:
        g, j = m.predict(p[:n_t], p[n_t:]), None
    if m.last_abscissa >= 0.0:
        raise RuntimeError("unstable fixed point")
    return g, j


def profile_point(
    st: dict[str, Any], fn: Any, t: float, p_start: np.ndarray, max_iter: int
) -> dict[str, Any]:
    """min chi2 s.t. tau = t, in the box, by LM with a KKT-solved linear constraint."""
    m, sd, lo, hi = st["m"], st["sd"], st["lo"], st["hi"]
    n_t = int(np.prod(st["theta_shape"]))
    y, sigma = st["y"], st["sigma"]

    def tau(p: np.ndarray) -> float:
        return float(fn.evaluate(p[:n_t].reshape(st["theta_shape"])))

    def gtau(p: np.ndarray) -> np.ndarray:  # gradient in prior-SD units
        g = np.zeros(p.size)
        g[:n_t] = np.asarray(fn.raw_gradient(p[:n_t].reshape(st["theta_shape"]))).reshape(-1)
        return g * sd

    def correct(p: np.ndarray) -> np.ndarray:  # exact Newton correction onto tau = t
        for _ in range(4):
            gu = gtau(p)
            free = ~(((p <= lo) & (gu * (t - tau(p)) < 0)) | ((p >= hi) & (gu * (t - tau(p)) > 0)))
            gf = np.where(free, gu, 0.0)
            p = np.clip(p + sd * gf * (t - tau(p)) / float(gf @ gf), lo, hi)
            if abs(tau(p) - t) < 1e-10:
                break
        return p

    p = correct(p_start.copy())
    try:
        g, j = predict(st, p, jac=True)
    except RuntimeError:
        return {"t": t, "status": "start_infeasible"}
    chi2 = float(np.sum((y - g) ** 2) / sigma**2)
    lam, status, it = 1e-3, "max_iter", 0
    for it in range(1, max_iter + 1):
        assert j is not None
        jw = j * sd[None, :] / sigma
        r = (y - g) / sigma
        h = jw.T @ jw
        b = jw.T @ r
        gu = gtau(p)
        accepted = False
        while lam < 1e10:
            active = np.zeros(p.size, dtype=bool)
            for _ in range(3):  # active set: coordinates at a bound pushed outward
                free = ~active
                hf = h[np.ix_(free, free)] + lam * np.eye(int(free.sum()))
                kkt = np.block([[hf, gu[free][:, None]], [gu[free][None, :], np.zeros((1, 1))]])
                rhs = np.concatenate([b[free], [t - tau(p)]])
                sol = np.linalg.lstsq(kkt, rhs, rcond=None)[0]
                du = np.zeros(p.size)
                du[free] = sol[:-1]
                trial = p + sd * du
                out = ((trial < lo) & (du < 0)) | ((trial > hi) & (du > 0))
                if not (out & ~active).any():
                    break
                active |= out
            trial = correct(np.clip(trial, lo, hi))
            saved = m._x_warm.copy() if m._x_warm is not None else None
            try:
                g_t, _ = predict(st, trial, jac=False)
            except RuntimeError:
                m._x_warm = saved
                lam *= 10.0
                continue
            chi2_t = float(np.sum((y - g_t) ** 2) / sigma**2)
            if chi2_t < chi2:
                d_chi2 = chi2 - chi2_t
                p, chi2 = trial, chi2_t
                lam = max(lam / 3.0, 1e-9)
                accepted = True
                break
            m._x_warm = saved
            lam *= 10.0
        if not accepted:
            status = "no_descent_step"
            break
        g, j = predict(st, p, jac=True)
        if d_chi2 < 1e-4 or chi2 < 1e-8:
            status = "converged"
            break
    z = (p - st["p0"]) / sd
    order = np.argsort(-np.abs(z))[:8]
    return {
        "t": t,
        "status": status,
        "n_iter": it,
        "chi2": chi2,
        "tau_error": tau(p) - t,
        "n_at_bound": int(np.sum((p <= lo + 1e-12) | (p >= hi - 1e-12))),
        "max_abs_move_prior_sd": float(np.max(np.abs(z))),
        "top_moves": [[int(i), float(z[i])] for i in order],
        "abscissa": float(m.last_abscissa),
        "p": p.tolist(),
    }


class LinearTarget:
    """Positive control: tau = c'(theta - theta0) along the best-measured direction of the
    prior-rescaled CMC block, so the data determine it and its profile must rise steeply."""

    def __init__(self, st: dict[str, Any]) -> None:
        # The CMC-only direction best determined by the data with ALL 188 parameters free
        # and no prior: smallest eigenvector of the theta-block of the data-only covariance
        # F^-1 (prior-rescaled). Directions F cannot see get infinite variance, so the
        # eigenvector avoids them. (The leading singular direction of the CMC block alone is
        # not a control here: with no prior the free neural gain absorbs it.)
        n_t = int(np.prod(st["theta_shape"]))
        jw = st["jac0"] * st["sd"][None, :] / st["sigma"]
        f = jw.T @ jw
        ftt, ftz, fzz = f[:n_t, :n_t], f[:n_t, n_t:], f[n_t:, n_t:]
        schur = ftt - ftz @ np.linalg.pinv(fzz, rcond=1e-13, hermitian=True) @ ftz.T
        w, u = np.linalg.eigh(0.5 * (schur + schur.T))
        self.data_only_var = float(1.0 / w[-1])  # prior-SD^2; with the other theta also free
        # the variance is u'[(S_theta)^-1]u >= 1/lambda_max, attained along this u
        self.c = u[:, -1] / st["sd"][:n_t]  # raw-coordinate gradient
        self.theta0 = st["p0"][:n_t].copy()
        self.shape = st["theta_shape"]

    def evaluate(self, theta_rc: np.ndarray) -> float:
        return float(self.c @ (np.asarray(theta_rc).reshape(-1) - self.theta0))

    def raw_gradient(self, theta_rc: np.ndarray) -> np.ndarray:
        return self.c.reshape(self.shape)


def run_target(seed: int, name: str, args: argparse.Namespace) -> dict[str, Any]:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    st = setup(seed, args)
    if name == "control_leading":
        n_t = int(np.prod(st["theta_shape"]))
        _, st["jac0"] = predict(st, st["p0"], jac=True)
        fn: Any = LinearTarget(st)
        print(f"  control: data-only variance {fn.data_only_var:.3g} prior SD^2", flush=True)
    else:
        fn = EI_ESTIMANDS[name]
    n_t = int(np.prod(st["theta_shape"]))
    th0 = st["p0"][:n_t].reshape(st["theta_shape"])
    t0 = float(fn.evaluate(th0))
    grad = np.asarray(fn.raw_gradient(th0)).reshape(-1)
    sd_t = float(np.sqrt(np.sum((grad * st["sd"][:n_t]) ** 2)))  # prior SD of tau (linear)
    ks = np.arange(args.k_step, args.k_max + 1e-9, args.k_step)
    points: dict[float, dict[str, Any]] = {
        0.0: {"t": t0, "status": "operating_point", "chi2": 0.0, "n_iter": 0}
    }
    for sign in (+1.0, -1.0):
        p_prev = st["p0"].copy()
        st["m"]._x_warm = st["x_warm"].copy()
        for k in ks:
            t1 = time.time()
            rec = profile_point(st, fn, t0 + sign * k * sd_t, p_prev, args.max_iter)
            rec["k"] = float(sign * k)
            rec["seconds"] = time.time() - t1
            points[float(sign * k)] = rec
            print(
                f"  seed {seed} {name} k {sign * k:+.1f}: chi2 {rec.get('chi2', float('nan')):.4g}"
                f" {rec['status']} it {rec.get('n_iter', 0)}  {rec['seconds']:.0f} s",
                flush=True,
            )
            if "p" in rec:
                p_prev = np.asarray(rec["p"])
            else:
                break
    ordered = [points[k] for k in sorted(points)]
    chi2s = [(r["k"] if "k" in r else 0.0, r.get("chi2")) for r in ordered]
    inside = [abs(k) for k, c in chi2s if c is not None and c < CHI2_95]
    return {
        "seed": seed,
        "target": name,
        "t0": t0,
        "prior_sd": sd_t,
        "sigma": st["sigma"],
        "box_sd": args.box_sd,
        "neural_to_noise": args.neural_to_noise,
        "max_chi2": float(max(c for _, c in chi2s if c is not None)),
        "all_below_95": bool(all(c is not None and c < CHI2_95 for _, c in chi2s)),
        "max_k_below_95": float(max(inside)) if inside else 0.0,
        "points": [{k: v for k, v in r.items() if k != "p"} for r in ordered],
        "p_at_points": {str(r.get("k", 0.0)): r["p"] for r in ordered if "p" in r},
    }


def summarise_points(rec: dict[str, Any]) -> None:
    chi2s = [(p.get("k", 0.0), p.get("chi2")) for p in rec["points"]]
    ok = [c for _, c in chi2s if c is not None and c == c]
    rec["max_chi2"] = float(max(ok)) if ok else float("nan")
    rec["all_below_95"] = bool(all(c is not None and c == c and c < CHI2_95 for _, c in chi2s))
    inside = [abs(k) for k, c in chi2s if c is not None and c == c and c < CHI2_95]
    rec["max_k_below_95"] = float(max(inside)) if inside else 0.0
    rec["k_unresolved"] = [k for k, c in chi2s if c is None or c != c or c >= CHI2_95]


def repair(path: Path, args: argparse.Namespace) -> dict[str, Any] | None:
    """Refit unresolved points of an E/I profile from resolved neighbours' parameters.

    A point with chi2 < 3.84 is a witness and is never touched. An unresolved point keeps its
    best fit over the original attempt and up to --repair-starts restarts, each warm-started
    from the parameters of a resolved point of the same profile, nearest in k first."""
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    rec = json.loads(path.read_text())
    if rec["target"] == "control_leading":
        return None  # a control is expected to rise; a failure to fit only strengthens it
    bad = [
        p
        for p in rec["points"]
        if p.get("k", 0.0) != 0.0
        and not (p.get("chi2") is not None and p["chi2"] == p["chi2"] and p["chi2"] < CHI2_95)
    ]
    if not bad:
        return None
    st = setup(rec["seed"], args)
    fn = EI_ESTIMANDS[rec["target"]]
    good = {
        float(k): np.asarray(v)
        for k, v in rec["p_at_points"].items()
        if any(
            abs(q.get("k", 0.0) - float(k)) < 1e-9 and q.get("chi2", 1e9) < CHI2_95
            for q in rec["points"]
        )
    }
    good.setdefault(0.0, st["p0"].copy())
    rec.setdefault("first_pass", [dict(q) for q in rec["points"]])
    for q in bad:
        k = q["k"]
        attempts = []
        for k_src in sorted(good, key=lambda kk: abs(kk - k))[: args.repair_starts]:
            st["m"]._x_warm = st["x_warm"].copy()
            r = profile_point(st, fn, q["t"], good[k_src], args.repair_max_iter)
            attempts.append(
                {
                    "from_k": k_src,
                    "status": r["status"],
                    "chi2": r.get("chi2"),
                    "n_iter": r.get("n_iter"),
                }
            )
            print(
                f"  repair seed {rec['seed']} {rec['target']} k {k:+.1f} from {k_src:+.1f}: "
                f"chi2 {r.get('chi2', float('nan')):.4g} {r['status']}",
                flush=True,
            )
            if "chi2" in r and (
                q.get("chi2") is None or q["chi2"] != q["chi2"] or r["chi2"] < q["chi2"]
            ):
                p_best = r.pop("p")
                q.update({kk: v for kk, v in r.items()})
                rec["p_at_points"][str(k)] = p_best
            if q.get("chi2") is not None and q["chi2"] == q["chi2"] and q["chi2"] < CHI2_95:
                break
        q["repair_attempts"] = attempts
    summarise_points(rec)
    return rec


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    out = args.out / "profiles"
    out.mkdir(parents=True, exist_ok=True)
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    if not Path("data/derived/admissible_population_20261026").is_dir():
        raise SystemExit("run from the cmc_inverse project directory (outputs/)")
    set_self_connection_box_floor(float(args.box_floor))
    if args.repair:
        for seed in (int(s) for s in args.seeds.split(",")):
            for name in args.targets.split(","):
                path = out / f"seed_{seed:05d}_{name}.json"
                if not path.exists():
                    continue
                rec = repair(path, args)
                if rec is None:
                    continue
                path.write_text(json.dumps(rec, indent=1))
                print(
                    f"seed {seed} {name}: after repair max chi2 {rec['max_chi2']:.3g}, "
                    f"unresolved k {rec['k_unresolved']}",
                    flush=True,
                )
        return 0
    for seed in (int(s) for s in args.seeds.split(",")):
        for name in args.targets.split(","):
            path = out / f"seed_{seed:05d}_{name}.json"
            if path.exists():
                continue
            t0 = time.time()
            rec = run_target(seed, name, args)
            rec["seconds"] = time.time() - t0
            path.write_text(json.dumps(rec, indent=1))
            print(
                f"seed {seed} {name}: max chi2 {rec['max_chi2']:.3g} over +-{args.k_max} prior SD"
                f" (below 3.84 everywhere: {rec['all_below_95']})  {rec['seconds'] / 60:.0f} min",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
