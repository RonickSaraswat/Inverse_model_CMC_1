"""Is the data-only null a symmetry of the model? Three-seed probe behind Table S3.

For each seed, rebuild the prior-rescaled sensitivity matrix ``J W`` exactly as
``run_stationary_test.run_seed`` does (stationary observation, SNR 40, neural-to-noise
10, error budget 8.14e-13 x ||J W||_F, self-connection box floor 0.1), then:

1. count directions below the error budget eps, below the noise sigma, and well measured;
2. move the full nonlinear prediction (fixed point re-solved) half a prior SD along each
   of the flattest directions and compare the change with the linear prediction;
3. list the parameters that load on the sub-eps directions;
4. split each target's prior variance across singular-value bands and recompute the
   data-only variance ratio with the target restricted to the directions above eps.

Steps 1-4 run at self-connection strength 1.6875 and are written to ``nullspace.json``.
At both strengths (1.6875 and 33.75) the script also writes:

* ``nullspace_groups.json``: exact-null dimension (s <= 1e-14 s_max), parameters with no
  effect (column norm <= eps), the share of the sub-eps subspace by parameter type, and
  each target's share in the exact null space;
* ``nullspace_snr.json`` / ``nullspace_snr_eps.json``: with the exact null space (or every
  direction below eps) removed from each target, the factor by which the SNR would have
  to rise for the data-only kappa to reach 0.5 and 0.05.

Example::

    python -m cmc_inverse.scripts.run_null_space_probe --seeds 203,11,30 \\
        --out outputs/null_space_probe_20261128

The computation is deterministic; no random numbers are drawn.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

STRENGTHS = (1.6875, 33.75)


def build(seed: int):
    """Rebuild model, operating point, ``J W``, eps and sigma for one seed."""
    import torch

    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_stationary_csd_probe as probe
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(0.1)  # as run_stationary_test.main does
    pargs = probe.parse_args(
        [
            "--certificate",
            "data/derived/channel_certificate_20260804/channel_certificate.json",
            "--matched-leadfield",
            "data/derived/matched_leadfield_20260804",
            "--jacobian-manifest",
            "data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json",
            "--background-drive",
            "0.5",
            "--out",
            "unused",
        ]
    )
    op = probe._operating_point(pargs, seed)
    m = StationaryCSD(op, np.arange(1.0, 45.0))
    theta_rc = np.asarray(op["theta_raw"], dtype=np.float64)
    theta = theta_rc.reshape(-1)
    x = m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    z = np.zeros(m.noise.size)
    diag = m.iu[0] == m.iu[1]
    auto = np.zeros(2 * len(m.freqs) * len(m.iu[0]), dtype=bool)
    auto[: len(m.freqs) * len(m.iu[0])] = np.tile(diag, len(m.freqs))
    y0 = m.predict(theta, z)
    z2 = z.copy()
    z2[-1] = np.log(2.0)
    neural = m.predict(theta, z2) - y0
    noise = y0 - neural
    z[-1] = np.log(10.0 * noise[auto].mean() / neural[auto].mean())
    xt = torch.as_tensor(x)
    th0 = torch.as_tensor(theta, dtype=torch.float64)
    u0 = torch.zeros(m.r, dtype=torch.float64)
    a0_inv = torch.linalg.inv(torch.func.jacrev(m.f, argnums=0)(xt, u0, th0)).detach()
    p_theta = th0.numel()

    def fn(params):
        return m.vector(m._csd(xt, a0_inv, params[:p_theta], params[p_theta:]))

    params = torch.cat([th0, torch.as_tensor(z, dtype=torch.float64)])
    y = fn(params).detach().numpy()
    jac = torch.func.jacfwd(fn)(params).detach().numpy()
    sd_theta = 1.0 / np.sqrt(local_theta_prior_precision_diag(m.r))
    _, sd_noise = m.noise.prior()
    sd = np.concatenate([sd_theta, sd_noise])
    jw = jac * sd[None, :]
    eps = 8.14e-13 * float(np.linalg.norm(jw, "fro"))
    sigma = float(np.sqrt(np.mean((y - y.mean()) ** 2))) / 40.0
    return m, theta_rc, theta, z, y, jw, sd, eps, sigma, p_theta


def labels(r: int, n_noise: int) -> list[str]:
    """Parameter labels in the column order of ``J W``."""
    from cmc_inverse.evaluation.estimable_directions import PARAM_NAMES

    lab = [f"r{i}:{n}" for i in range(r) for n in PARAM_NAMES]
    return lab + [f"noise{k}" for k in range(n_noise)]


def _target_weights(func, theta_rc, n_noise, sd, vt):
    grad = np.asarray(func.raw_gradient(theta_rc), dtype=np.float64).reshape(-1)
    cw = np.concatenate([grad, np.zeros(n_noise)]) * sd
    return vt @ cw


def probe_seed(seed: int) -> dict:
    """Steps 1-4 of the module docstring at the current self-connection strength."""
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    m, theta_rc, theta, z, y, jw, sd, eps, sigma, p_theta = build(seed)
    _, s, vt = np.linalg.svd(jw, full_matrices=False)
    n = s.size
    lab = labels(m.r, z.size)
    res = {
        "n_params": n,
        "n_numbers": int(jw.shape[0]),
        "s_max": float(s[0]),
        "eps": eps,
        "sigma": sigma,
        "n_below_eps": int((s <= eps).sum()),
        "n_below_sigma": int((s <= sigma).sum()),
        "n_well_measured": int((1.0 / (1.0 + (s / sigma) ** 2) <= 0.05).sum()),
        "s_over_smax_smallest10": (s[-10:] / s[0]).tolist(),
    }
    moves = []
    idx = list(range(n - 1, n - 1 - min(12, n), -1)) + [
        res["n_well_measured"],
        n - res["n_below_eps"] - 1,
    ]
    for i in idx:
        t = 0.5
        d = t * vt[i] * sd
        try:
            yt = m.predict(theta + d[:p_theta], z + d[p_theta:])
        except RuntimeError as exc:
            moves.append({"i": int(i), "error": str(exc)[:80]})
            continue
        moves.append(
            {
                "i": int(i),
                "s_over_smax": float(s[i] / s[0]),
                "actual_change_over_sigma": float(np.linalg.norm(yt - y) / sigma),
                "linear_change_over_sigma": float(t * s[i] / sigma),
            }
        )
    res["moves_half_prior_sd"] = moves
    load = []
    for i in range(n - res["n_below_eps"], n):
        v = vt[i]
        top = np.argsort(-np.abs(v))[:6]
        load.append(
            {
                "i": int(i),
                "s_over_smax": float(s[i] / s[0]),
                "top": [(lab[k], round(float(v[k]), 3)) for k in top],
            }
        )
    res["subeps_loadings"] = load
    tg = {}
    above = s > eps
    for name, func in EI_ESTIMANDS.items():
        w = _target_weights(func, theta_rc, z.size, sd, vt)
        nu = float(w @ w)

        def band(mask, w=w, nu=nu):
            return float(np.sum(w[mask] ** 2) / nu)

        nu_a = float(np.sum(w[above] ** 2))
        g_a = (sigma**2 / nu_a) * float(np.sum(w[above] ** 2 / s[above] ** 2))
        tg[name] = {
            "frac_below_eps": band(s <= eps),
            "frac_eps_to_sigma": band((s > eps) & (s <= sigma)),
            "frac_above_sigma": band(s > sigma),
            "kappa_data_only_above_eps_only": g_a / (1.0 + g_a),
        }
    res["targets"] = tg
    return res


def groups_and_snr(seed: int) -> tuple[dict, dict, dict]:
    """Exact-null groups and the SNR factors, at the current self-connection strength."""
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    m, theta_rc, theta, z, y, jw, sd, eps, sigma, p_theta = build(seed)
    _, s, vt = np.linalg.svd(jw, full_matrices=False)
    lab = labels(m.r, z.size)
    col = np.linalg.norm(jw, axis=0)
    zero_cols = [lab[k] for k in np.where(col <= eps)[0]]
    n_exact = int((s <= 1e-14 * s[0]).sum())
    sub = vt[s <= eps]
    weight = np.sum(sub**2, axis=0)
    by: collections.Counter = collections.Counter()
    for k, wk in enumerate(weight):
        by[lab[k].split(":")[-1] if ":" in lab[k] else "noise"] += float(wk)
    rows, snr_exact, snr_eps = {}, {}, {}
    for name, func in EI_ESTIMANDS.items():
        w_all = _target_weights(func, theta_rc, z.size, sd, vt)
        nu = float(w_all @ w_all)
        rows[name] = {
            "frac_exact_null": float(np.sum(w_all[s <= 1e-14 * s[0]] ** 2) / nu),
            "frac_below_eps": float(np.sum(w_all[s <= eps] ** 2) / nu),
        }
        for keep, dest in ((s > 1e-14 * s[0], snr_exact), (s > eps, snr_eps)):
            w = w_all[keep]
            sk = s[keep]
            nu_k = float(w @ w)
            g = float(np.sum(w**2 / sk**2)) * sigma**2 / nu_k  # g at nominal SNR 40
            # g scales as 1/k^2 with SNR multiplier k: kappa = g/(1+g)
            dest[name] = {
                "kappa_nominal_without_exact_null": g / (1 + g),
                "snr_multiplier_for_kappa_0.5": np.sqrt(g),
                "snr_multiplier_for_kappa_0.05": np.sqrt(g / (1 / 0.05 - 1)),
            }
    groups = {
        "n_below_eps": int((s <= eps).sum()),
        "n_exact_null": n_exact,
        "n_zero_columns": len(zero_cols),
        "zero_columns": zero_cols,
        "subeps_weight_by_param": dict(by.most_common()),
        "targets": rows,
    }
    return groups, snr_exact, snr_eps


def main(argv: list[str] | None = None) -> int:
    """Run the probe and write the four JSON files."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--seeds", default="203,11,30")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    from cmc_inverse.scripts import run_admissible_population as pop

    seeds = [int(s) for s in args.seeds.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)

    pop.SELF_GAIN = STRENGTHS[0]
    probe = {}
    for seed in seeds:
        probe[seed] = probe_seed(seed)
        r = probe[seed]
        print(seed, r["n_params"], r["n_below_eps"], r["n_below_sigma"], r["n_well_measured"])
    (args.out / "nullspace.json").write_text(json.dumps(probe, indent=1))

    groups, snr, snr_eps = {}, {}, {}
    for gain in STRENGTHS:
        pop.SELF_GAIN = gain
        for seed in seeds:
            key = f"g{gain}_seed{seed}"
            groups[key], snr[key], snr_eps[key] = groups_and_snr(seed)
            print(
                key,
                "below eps",
                groups[key]["n_below_eps"],
                "exact null",
                groups[key]["n_exact_null"],
            )
    (args.out / "nullspace_groups.json").write_text(json.dumps(groups, indent=1))
    (args.out / "nullspace_snr.json").write_text(json.dumps(snr, indent=1))
    (args.out / "nullspace_snr_eps.json").write_text(json.dumps(snr_eps, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
