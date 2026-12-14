"""A7: the second-observation designs with the stationary cross-spectrum as the resting block.

The evoked and two-condition analyses (SI S4) stacked the ORIGINAL resting observation with a
standard evoked response and a deviant response. This script repeats them with the stationary
cross-spectrum as the resting block, reusing the evoked blocks exactly as computed. No new evoked
simulation is needed:

* evoked blocks: the noise-weighted float64 R factors saved by
  ``run_two_condition_evoked.py --save-factors`` (``two_condition_eta_20261116/factors``):
  ``R64__base_standard`` (152 theta columns) and
  ``R64__dev_q4_var0.125_scale1_standard+deviant`` (152 theta + 4 delta columns). For any block,
  R'R = (J/sigma)'(J/sigma), so stacking R factors is exact for the Fisher matrix;
* resting block: the stationary sensitivity matrix J/sigma (188 columns: 152 theta, 36 noise),
  recomputed exactly as in ``run_stationary_test.py`` at a neural-to-noise ratio of 10.

Column layout: [theta (152), stationary noise (36), delta (4)]. The ERP does not depend on the
spectral noise parameters, so the evoked blocks get zero columns there. Prior SDs: the model's
theta prior, SPM's noise priors, and delta variance 1/8 (SPM V.B), as in the original run.

Designs, where every one with "rest" now uses the stationary block:
  rest              stationary alone (reproduces run_stationary_test; a check)
  rest+standard     the evoked design
  joint             rest + standard + deviant, the two-condition design

Error budget: per block, 10 x the measured total (A3). Stationary: ``eps_total`` of that seed in
``error_budget_a3_r10_20261123``. Evoked: 10 x 3.62e-14 ||R W||_F, the largest relative total
measured on the original observation, where these blocks come from. The stacked budget is
sqrt(sum eps_b^2) plus the measured backward error of the stacked SVD.

Decision rules (SI S4, set before the original run, applied unchanged):
  H1  a baseline ratio is newly identified if its data-only lower bound is <= kappa* in the
      joint design at a point where rest+standard does not reach it;
  H2  a change is supported if, at >= half the plausible points, the data alone do not exclude
      it (data-only lower <= kappa*) and the full-prior upper end is <= kappa*.
Both are also reported with the Box 1 rule (full-prior upper end <= kappa*).

    python -m cmc_inverse.scripts.run_stationary_second_obs \
      --out outputs/stationary_second_obs_a7_20261126

About 5 s per point; resumable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

KS = 0.05
DELTA_VAR = 0.125
EVOKED_REL = 10.0 * 3.62e-14
FACT = Path("outputs/two_condition_eta_20261116")
AUDIT = Path("outputs/error_budget_a3_r10_20261123")
STD_KEY = "R64__base_standard"
SD_KEY = "R64__dev_q4_var0.125_scale1_standard+deviant"
JOINT_KEY = "R64__dev_q4_var0.125_scale1_joint"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seeds", default="")
    p.add_argument("--neural-to-noise", type=float, default=10.0)
    p.add_argument("--snr", type=float, default=40.0)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument(
        "--check-transient",
        action="store_true",
        help="also recompute the ORIGINAL joint design from its saved factor and "
        "compare with the stored verdicts (validates the factor reading)",
    )
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def stationary_block(seed: int, args: argparse.Namespace) -> dict[str, Any] | None:
    """J/sigma of the stationary observation, its prior SDs and its error budget."""
    import torch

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
    try:
        x = m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    except RuntimeError:
        return None
    if m.last_abscissa >= 0.0:
        return None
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
    xt = torch.as_tensor(x)
    th0 = torch.as_tensor(theta, dtype=torch.float64)
    u0 = torch.zeros(m.r, dtype=torch.float64)
    a0_inv = torch.linalg.inv(torch.func.jacrev(m.f, argnums=0)(xt, u0, th0)).detach()

    def fn(params: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = m.vector(m._csd(xt, a0_inv, params[:152], params[152:]))
        return out

    params = torch.cat([th0, torch.as_tensor(z, dtype=torch.float64)])
    y = fn(params).detach().numpy()
    j = torch.func.jacfwd(fn)(params).detach().numpy()
    sigma = float(np.sqrt(np.mean((y - y.mean()) ** 2))) / float(args.snr)
    sd_theta = 1.0 / np.sqrt(local_theta_prior_precision_diag(m.r))
    _, sd_noise = m.noise.prior()
    audit = json.loads((AUDIT / "seeds" / f"seed_{seed:05d}.json").read_text())
    return {
        "theta_rc": theta_rc,
        "a": j / sigma,
        "sd_theta": sd_theta,
        "sd_noise": sd_noise,
        "eps_w": 10.0 * float(audit["eps_total"]) / sigma,
    }  # in J W / sigma units


def interval_rows(
    m_w: np.ndarray, eps: float, grads: dict[str, np.ndarray], sd: np.ndarray
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    from cmc_inverse.scripts.run_error_budget_audit import fast_interval, svd_backward_error

    e_svd, s, vt, _ = svd_backward_error(m_w)
    eps_tot = eps + e_svd
    rows = {}
    for name, g in grads.items():
        cw = g * sd
        nu = float(cw @ cw)
        rows[name] = fast_interval(vt @ cw, s, 1.0, eps_tot, nu)
    return rows, s, vt


def run_seed(seed: int, args: argparse.Namespace) -> dict[str, Any]:
    from cmc_inverse.scripts.run_two_condition_evoked import (
        PRIMARY,
        SECONDARY,
        delta_design,
        estimand_gradients,
    )

    st = stationary_block(seed, args)
    if st is None:
        return {"seed": seed, "status": "no stable fixed point"}
    f = np.load(FACT / "factors" / f"seed_{seed:05d}.npz", allow_pickle=True)
    if not np.allclose(f["theta_raw"], st["theta_rc"], rtol=0, atol=1e-12):
        return {"seed": seed, "status": "theta mismatch between observations"}
    if not np.allclose(f["root152"], st["sd_theta"], rtol=1e-12):
        return {"seed": seed, "status": "theta prior mismatch"}
    n_th, n_nz, q = 152, st["sd_noise"].size, 4
    r_std, r_sd = f[STD_KEY], f[SD_KEY]
    sd188 = np.concatenate([st["sd_theta"], st["sd_noise"]])
    sd192 = np.concatenate([sd188, np.full(q, np.sqrt(DELTA_VAR))])

    def pad_std(cols: int) -> np.ndarray:
        out = np.zeros((r_std.shape[0], cols))
        out[:, :n_th] = r_std
        return out

    def pad_sd() -> np.ndarray:
        out = np.zeros((r_sd.shape[0], n_th + n_nz + q))
        out[:, :n_th] = r_sd[:, :n_th]
        out[:, n_th + n_nz :] = r_sd[:, n_th:]
        return out

    a192 = np.hstack([st["a"], np.zeros((st["a"].shape[0], q))])
    names = PRIMARY + SECONDARY
    d6, labels6 = delta_design(st["theta_rc"].shape[0], names)
    delta0 = np.zeros(len(labels6))
    delta0[:q] = np.log1p(0.2)
    g156, values = estimand_gradients(st["theta_rc"], delta0[:q], d6[:, :q], labels6[:q])

    def to192(g: np.ndarray) -> np.ndarray:
        return np.concatenate([g[:n_th], np.zeros(n_nz), g[n_th:]])

    base_grads = {
        k: np.concatenate([v[:n_th], np.zeros(n_nz)])
        for k, v in g156.items()
        if not k.startswith(("delta[", "change["))
    }
    joint_grads = {k: to192(v) for k, v in g156.items()}

    def eps_of(blocks_w: list[np.ndarray], eps_list: list[float]) -> float:
        return float(np.sqrt(np.sum(np.square(eps_list))))

    designs: dict[str, Any] = {}
    # rest alone (check against run_stationary_test) and rest + standard: 188 columns
    m_rest = st["a"] * sd188[None, :]
    std_w = pad_std(n_th + n_nz) * sd188[None, :]
    e_std = EVOKED_REL * float(np.linalg.norm(std_w, "fro"))
    for name, blocks, eps_l in (
        ("rest", [m_rest], [st["eps_w"]]),
        ("rest+standard", [m_rest, std_w], [st["eps_w"], e_std]),
    ):
        mw = np.vstack(blocks)
        rows, s, _ = interval_rows(mw, eps_of(blocks, eps_l), base_grads, sd188)
        designs[name] = {"rows": rows, "n_well": int(np.sum(1 / (1 + s**2) <= KS))}
    # joint: rest + standard + deviant, 192 columns
    m_rest192 = a192 * sd192[None, :]
    sd_w = pad_sd() * sd192[None, :]
    e_sd = EVOKED_REL * float(np.linalg.norm(sd_w, "fro"))
    mw = np.vstack([m_rest192, sd_w])
    rows, s, vt = interval_rows(mw, eps_of([], [st["eps_w"], e_sd]), joint_grads, sd192)
    n_well = int(np.sum(1 / (1 + s**2) <= KS))
    ctrl = {"posctrl[v1]": vt[0] / sd192}
    if n_well:
        ctrl["posctrl[v_last_resolved]"] = vt[n_well - 1] / sd192
    crow, _, _ = interval_rows(mw, eps_of([], [st["eps_w"], e_sd]), ctrl, sd192)
    rows.update(crow)
    designs["joint"] = {"rows": rows, "n_well": n_well}
    rec: dict[str, Any] = {
        "seed": seed,
        "status": "ok",
        "designs": designs,
        "estimand_values": values,
        "eps": {"stationary": st["eps_w"], "standard": e_std, "standard+deviant": e_sd},
    }
    if args.check_transient:
        root = np.concatenate([f["root152"], np.full(q, np.sqrt(DELTA_VAR))])
        rj = f[JOINT_KEY] * root[None, :]
        g_t = {k: v for k, v in g156.items()}
        tr, _, _ = interval_rows(rj, 7.70e-15 * float(np.linalg.norm(rj, "fro")), g_t, root)
        stored = json.loads((FACT / "seeds" / f"seed_{seed:05d}.json").read_text())
        srows = stored["arms"]["main"]["certificates"]["joint"]["rows"]
        rec["transient_check_max_abs_diff_full_upper"] = float(
            max(
                abs(tr[k]["full_prior_upper"] - srows[k]["full_prior_upper_eta"])
                for k in tr
                if k in srows
            )
        )
    return rec


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    if not Path("data/derived/admissible_population_20261026").is_dir():
        raise SystemExit("run from the cmc_inverse project directory (outputs/)")
    out = args.out / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))
    seeds = (
        [int(s) for s in args.seeds.split(",")]
        if args.seeds
        else sorted(int(p.stem.split("_")[1]) for p in (FACT / "factors").glob("seed_*.npz"))
    )
    for seed in seeds:
        path = out / f"seed_{seed:05d}.json"
        if path.exists():
            continue
        t0 = time.time()
        rec = run_seed(seed, args)
        rec["seconds"] = time.time() - t0
        path.write_text(json.dumps(rec, indent=1))
        if rec["status"] != "ok":
            print(f"seed {seed}: {rec['status']}", flush=True)
            continue
        j = rec["designs"]["joint"]["rows"]
        print(
            f"seed {seed}: joint gain [{j['log_gain_ratio']['full_prior_lower']:.4f}, "
            f"{j['log_gain_ratio']['full_prior_upper']:.4f}]"
            + (
                f"  transient check {rec['transient_check_max_abs_diff_full_upper']:.1e}"
                if "transient_check_max_abs_diff_full_upper" in rec
                else ""
            )
            + f"  {rec['seconds']:.0f} s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
