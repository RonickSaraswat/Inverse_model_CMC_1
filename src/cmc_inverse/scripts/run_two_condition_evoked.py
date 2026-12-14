"""Two-condition evoked design: are condition-specific changes identifiable?

DCM studies of evoked responses (the mismatch negativity is the standard case)
fit two conditions, standard and deviant, let selected connections differ between
them, and report those condition-specific changes. This script tests, before any
data and at the same operating points as the population analysis,

* H1 (baseline): does the two-condition design identify any of the six baseline
  E/I ratios that rest and the single-condition design could not?
* H2 (the change, primary): is the condition-specific change itself identified,
  when every other parameter, including the other changes, is free to compensate?

The design decisions, their reasons and citations, the decision rule, and every
post-hoc choice are recorded in DESIGN.md in the output folder, written before
the population run. In brief:

1. Which connections differ (delta). The superficial-pyramidal self-inhibition
   s0 (g_ee) and the superficial-interneuron self-inhibition s1 (g_ii) at the two
   stimulated nodes (regions 1 and 5): q = 4. In SPM's canonical microcircuit the
   diagonal of the condition-effect matrix B modulates exactly the superficial
   pyramidal self-connection (spm_gen_Q.m: G(:,1) += X diag(B); spm_fx_cmc.m:
   G(:,1) is sp -> sp), and the alternative intrinsic gain in the CMC MMN
   literature is the inhibitory-interneuron self-inhibition (Auksztulewicz and
   Friston 2015, Cereb Cortex 25:4273). Garrido et al. (2009, J Neurophysiol
   101:2620) let intrinsic connections in bilateral A1 and all extrinsic
   connections change between conditions. A secondary arm adds the granular to
   superficial connection g1 at the same nodes (q = 6, delta0 = 0 on g1).
   Extrinsic changes are not tested: between-node gains are not parameters here.
2. How delta enters: multiplicatively on the physical value, phi_dev = phi exp(delta),
   as in SPM (log-scale parameters, spm_gen_Q adds X*B before exponentiation).
   Delta method: d phi = phi * delta, so delta is the fractional change.
3. Prior on delta: N(0, 1/8) on the log scale, SPM's V.B = B/8 in spm_cmc_priors.m
   and spm_erp_priors.m (verified in the source; 1/16 is the extrinsic A prior).
   Sensitivity arm: variance 1/2.
4. True delta0: log(1.2) (+20% in physical units) on s0 and s1 at both nodes; a
   delta0 = 0 arm is a check (there the deviant theta-columns repeat the standard).
5. Observation blocks: rest cross-spectrum, standard ERP, deviant ERP, each with
   sigma = SD(block)/40 and treated as independent. No difference wave: it is a
   linear combination of the two ERPs.
6. New estimands: each delta, and the change between conditions in each E/I ratio
   that delta moves, at the node where delta acts (not the eight-node average),
   as a gradient over the extended vector.
7. Extended vector p = 152 + q. Target-only: no prior on any non-target direction,
   deltas included. Full prior: the theta prior and the delta prior. Both reported.

Numerics: every block has its own float32 and float64 Jacobian (forward mode) and
its own eps; the stacked eps is reported with its bound sqrt(sum eps_b^2), every
bound is reported with the eps-insensitive full-prior contraction, and the joint
certificate carries a same-sigma positive control (leading and last resolved
eigendirections of the prior-whitened joint Jacobian).

One file per draw; rerunning skips finished draws and ``--max-new`` stops a session
cleanly. A run refuses to continue into a folder whose manifest records different
code or settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cmc_inverse.scripts.run_evoked_design import (
    N_STEPS,
    SUPERIOR_TEMPORAL,
    certify,
    erp_function,
    model_at,
    observables_and_jacobians,
    operating_point,
    stimulus,
)

PRIMARY = ("s0", "s1")  # g_ee and g_ii, the superficial self-inhibitions
SECONDARY = ("g1",)  # E_g -> E_s, secondary arm only, at delta0 = 0
CHANGE_FUNCTIONALS = (
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
    "log_coupling_ratio_pyramidal",
    "log_coupling_ratio_effect_grouped",
)
# H2 is decided on these; the rest are reported as secondary.
H2_PRIMARY_PREFIXES = ("delta[s0@", "delta[s1@", "change[log_self_inhibition_ratio@")
DECIDABLE_FRACTION = 0.10  # the population run's cut-off, unchanged
SCRIPTS = ("run_two_condition_evoked.py", "run_evoked_design.py", "run_admissible_population.py")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--certificate", type=Path, required=True)
    p.add_argument("--matched-leadfield", type=Path, required=True)
    p.add_argument("--jacobian-manifest", type=Path, required=True)
    p.add_argument(
        "--population", type=Path, default=Path("data/derived/admissible_population_20261026")
    )
    p.add_argument(
        "--seeds",
        default="",
        help="comma-separated seeds (default: all "
        "admissible, decidable draws of the population run)",
    )
    # stimulus and window: identical to run_evoked_design, so the standard block is
    # exactly that script's single-condition ERP
    p.add_argument("--onset-ms", type=int, default=500)
    p.add_argument("--window-ms", type=int, default=400)
    p.add_argument("--downsample", type=int, default=4)
    p.add_argument("--amplitude", type=float, default=0.03, help="peak input, ms^-1")
    p.add_argument("--tau-ms", type=float, default=10.0)
    p.add_argument("--snr-rest", type=float, default=40.0)
    p.add_argument("--snr-erp", type=float, default=40.0, help="standard and deviant")
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--kappa-star", type=float, default=0.05)
    p.add_argument(
        "--eta-form",
        action="store_true",
        help="add the RIGOROUS two-sided eta-form bounds (keys ending "
        "_eta) alongside the eps-raised and eps-lowered forms. The "
        "raised form is not a bound: it keeps the computed singular "
        "vectors, which Weyl's inequality does not license, and it "
        "exceeded the rigorous bound in 846 of 846 cases on the main "
        "population. This design's positive verdicts are the paper's "
        "only passing test, so they need the rigorous form.",
    )
    p.add_argument(
        "--eps-relative",
        type=float,
        default=None,
        help="replace the float32-derived error budget with this RELATIVE "
        "value, so eps = value * ||J W||_F. Pass 7.70e-15, the largest "
        "float64 forward-versus-reverse discrepancy over all 169 "
        "admissible draws (run_jacobian_precision_audit). The default "
        "budget measures float32 round-off while every bound uses J64.",
    )
    p.add_argument(
        "--save-factors",
        action="store_true",
        help="write the R factor of each stacked noise-weighted Jacobian "
        "per draw, so the bounds can be recomputed at any prior or "
        "error budget without new Jacobians. Factors are of the "
        "UNWHITENED-in-the-prior Jacobian: apply the prior as R * root.",
    )
    p.add_argument(
        "--delta0-frac",
        type=float,
        default=0.2,
        help="true change on each primary connection, fractional (0.2 = +20%%)",
    )
    p.add_argument(
        "--delta-prior-var",
        type=float,
        default=1.0 / 8.0,
        help="log-scale prior variance on delta (SPM V.B = 1/8)",
    )
    p.add_argument("--delta-prior-var-wide", type=float, default=0.5)
    p.add_argument(
        "--p-deviant",
        type=float,
        default=0.2,
        help="deviant probability for the oddball-sigma arm (ERP CORE: 0.2)",
    )
    p.add_argument(
        "--skip-zero-check", action="store_true", help="do not compute the delta0 = 0 arm"
    )
    p.add_argument(
        "--pilot-checks",
        action="store_true",
        help="also run amplitude and delta linearity sweeps (pilot only)",
    )
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Condition-specific change
# --------------------------------------------------------------------------- #


def delta_design(n_regions: int, names: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    """0/1 map D [R*19, q] from delta to the raw-theta slots it multiplies."""
    from cmc_inverse.cmc.node_torch import N_PARAMS
    from cmc_inverse.evaluation.log_contrasts import PARAM_SLOT

    cols, labels = [], []
    for name in names:
        for r in SUPERIOR_TEMPORAL:
            col = np.zeros(n_regions * N_PARAMS)
            col[r * N_PARAMS + PARAM_SLOT[name]] = 1.0
            cols.append(col)
            labels.append(f"{name}@r{r}")
    return np.stack(cols, axis=1), labels


def apply_delta(theta: Any, delta: Any, d_map: Any) -> Any:
    """Deviant raw theta: phi_dev = phi * exp(delta) on the slots D selects.

    With phi = low + range * sigmoid(theta) and u = (phi e^d - low) / range,
    u = sigmoid(theta) (1 + A) with A = expm1(d) (1 + (low/range)(1 + e^-theta)), so
    logit(u) = theta + log1p(A) - log1p(-A e^theta). Written this way there is no
    logit round trip: wherever d = 0 (every unselected slot, and every slot at
    delta = 0) the result is theta exactly, in either precision.
    """
    import torch

    from cmc_inverse.cmc.node_torch import _PARAM_LOW, _PARAM_RANGE, N_PARAMS

    r = theta.numel() // N_PARAMS
    # cast before dividing: the box is stored in float32, and constrain_params casts it
    c = (_PARAM_LOW.to(theta.dtype) / _PARAM_RANGE.to(theta.dtype)).repeat(r)
    a = torch.expm1(d_map @ delta) * (1.0 + c * (1.0 + torch.exp(-theta)))
    return theta + torch.log1p(a) - torch.log1p(-a * torch.exp(theta))


def deviant_blocks(
    args: argparse.Namespace,
    op: dict[str, Any],
    names: tuple[str, ...],
    delta0: np.ndarray,
    zero_check: bool,
) -> dict[str, Any]:
    """Deviant ERP Jacobians over [theta, delta] in float32 and float64."""
    import torch

    theta = op["theta_raw"].reshape(-1)
    d_np, labels = delta_design(op["n_regions"], names)
    out: dict[str, Any] = {"labels": labels}
    for name, dt in (("32", torch.float32), ("64", torch.float64)):
        model = model_at(op, dt)
        erp = erp_function(args, model, op["sample"], stimulus(N_STEPS, op["n_regions"], args, dt))
        d_map = torch.as_tensor(d_np, dtype=dt)
        p = theta.size

        def dev(z: Any, erp: Any = erp, d_map: Any = d_map, p: int = p) -> Any:
            return erp(apply_delta(z[:p], z[p:], d_map))

        z0 = torch.as_tensor(np.concatenate([theta, delta0]), dtype=dt)
        zz = torch.as_tensor(np.concatenate([theta, np.zeros_like(delta0)]), dtype=dt)
        jac = torch.func.jacfwd  # type: ignore[attr-defined]
        out[f"dev{name}"] = jac(dev)(z0).detach().numpy().astype(np.float64)
        if zero_check:
            out[f"dev0_{name}"] = jac(dev)(zz).detach().numpy().astype(np.float64)
        if name == "64":
            with torch.no_grad():
                y_dev = dev(z0).numpy()
                y_std = dev(zz).numpy()
                raw_dev = apply_delta(z0[:p], z0[p:], d_map)
            out["sd_dev"] = float(np.std(y_dev))
            out["dev_peak"] = float(np.max(np.abs(y_dev)))
            out["y_dev"], out["y_std"] = y_dev, y_std
            jd = out["dev64"][:, p:]
            out["delta_linearity_rel_err"] = float(
                np.linalg.norm(y_dev - y_std - jd @ delta0) / np.linalg.norm(y_dev - y_std)
            )
            out["gate_standard_torch"] = gate_at(model, op, z0[:p])
            out["gate_deviant_torch"] = gate_at(model, op, raw_dev)
            if args.pilot_checks:
                out["pilot_checks"] = pilot_checks(args, op, model, dev, z0, zz, p, delta0, d_map)
    return out


def gate_at(model: Any, op: dict[str, Any], raw: Any) -> dict[str, Any]:
    """Gate quantities at an arbitrary raw theta, on the differentiable simulator.

    Same formulas as run_selfconn_admissibility._measure_operating_point (mean
    E_s voltage -> rate, aperiodic exponent of the channel-averaged periodogram over
    2-40 Hz after a 25% burn-in). The rate reproduces the stored gate; the exponent
    does not, because the stored gate reads the simulator sample's own EEG while
    this one reads the matched-BEM lead field (seed 11: 0.765 here, 1.113 stored).
    So the deviant gate is applied as a shift: see ``shifted_gate``.
    """
    import torch

    from cmc_inverse.cmc.node_torch import N_PARAMS, constrain_params
    from cmc_inverse.scripts.run_selfconn_admissibility import (
        ADMISSIBLE_EXPONENT,
        ADMISSIBLE_RATE_HZ,
        _sigmoid,
    )

    sample, r = op["sample"], op["n_regions"]
    dt = torch.float64
    model.simulator.stimulus = None
    with torch.no_grad():
        params = constrain_params(raw.to(dt).reshape(r, N_PARAMS))
        dist = sample.distances.to(dt) if model.use_delays else None
        traj = model.simulator(
            sample.trajectory[0].to(dt).unsqueeze(0),
            params.unsqueeze(0),
            sample.g_ff.to(dt).unsqueeze(0),
            sample.g_fb.to(dt).unsqueeze(0),
            n_steps=N_STEPS,
            distances=dist,
        )
        eeg = model.forward_model.observe(traj).squeeze(0).numpy()
    traj_np = traj[0].numpy()
    v_es = float(traj_np[:, :, 0].mean())
    x = eeg[int(0.25 * eeg.shape[0]) :]
    x = x - x.mean(axis=0, keepdims=True)
    freqs = np.fft.rfftfreq(x.shape[0], d=float(model.simulator.dt) / 1000.0)
    power = (np.abs(np.fft.rfft(x, axis=0)) ** 2).mean(axis=1)
    m = (freqs >= 2.0) & (freqs <= 40.0) & (power > 0.0)
    exponent = (
        -float(np.polyfit(np.log10(freqs[m]), np.log10(power[m]), 1)[0])
        if m.sum() >= 3
        else float("nan")
    )
    rate = _sigmoid(v_es) * 1000.0
    clamped = bool(np.abs(traj_np).max() >= 499.0)
    nan = bool(np.isnan(traj_np).any())
    rate_ok = ADMISSIBLE_RATE_HZ[0] <= rate <= ADMISSIBLE_RATE_HZ[1]
    exp_ok = bool(np.isfinite(exponent)) and (
        ADMISSIBLE_EXPONENT[0] <= exponent <= ADMISSIBLE_EXPONENT[1]
    )
    # Per-population rate at the stimulated nodes (rate of the mean voltage after
    # burn-in). A population at the sigmoid ceiling (5 Hz) or floor cannot pass a
    # change in its own self-inhibition on to the EEG, which is diagnostic for H2.
    v = traj_np[int(0.25 * traj_np.shape[0]) :, :, :6].mean(axis=0)
    rates = {f"r{q}": [_sigmoid(float(x)) * 1000.0 for x in v[q]] for q in SUPERIOR_TEMPORAL}
    return {
        "pyramidal_rate_hz": rate,
        "aperiodic_exponent": exponent,
        "rate_ok": bool(rate_ok),
        "exponent_ok": bool(exp_ok),
        "state_clamped": clamped,
        "any_nan": nan,
        "admissible": bool(rate_ok and exp_ok and not clamped and not nan),
        "population_rates_hz_stimulated": rates,
    }


def shifted_gate(
    stored: dict[str, Any], std: dict[str, Any], dev: dict[str, Any]
) -> dict[str, Any]:
    """The plausibility gate at the deviant parameters: stored values plus the change.

    rate and exponent are the population run's stored values at the standard
    parameters plus (deviant - standard) on the differentiable simulator, then
    judged against the fixed thresholds.
    """
    from cmc_inverse.scripts.run_selfconn_admissibility import (
        ADMISSIBLE_EXPONENT,
        ADMISSIBLE_RATE_HZ,
    )

    rate = stored["pyramidal_rate_hz"] + dev["pyramidal_rate_hz"] - std["pyramidal_rate_hz"]
    exp = stored["aperiodic_exponent"] + dev["aperiodic_exponent"] - std["aperiodic_exponent"]
    rate_ok = ADMISSIBLE_RATE_HZ[0] <= rate <= ADMISSIBLE_RATE_HZ[1]
    exp_ok = bool(np.isfinite(exp)) and ADMISSIBLE_EXPONENT[0] <= exp <= ADMISSIBLE_EXPONENT[1]
    bad = dev["state_clamped"] or dev["any_nan"]
    return {
        "pyramidal_rate_hz": float(rate),
        "aperiodic_exponent": float(exp),
        "rate_ok": bool(rate_ok),
        "exponent_ok": bool(exp_ok),
        "state_clamped": dev["state_clamped"],
        "any_nan": dev["any_nan"],
        "admissible": bool(rate_ok and exp_ok and not bad),
    }


def pilot_checks(
    args: argparse.Namespace,
    op: dict[str, Any],
    model: Any,
    dev: Any,
    z0: Any,
    zz: Any,
    p: int,
    delta0: np.ndarray,
    d_map: Any,
) -> dict[str, Any]:
    """Linearity in the input amplitude and in delta, and the gate at 2 delta0."""
    import torch

    out: dict[str, Any] = {"amplitude": {}, "delta_scale": {}}
    a0 = args.amplitude
    with torch.no_grad():
        for a in (0.01, 0.03, 0.05, 0.1):
            args.amplitude = a
            erp = erp_function(
                args, model, op["sample"], stimulus(N_STEPS, op["n_regions"], args, torch.float64)
            )
            ys = erp(zz[:p]).numpy()
            yd = erp(apply_delta(z0[:p], z0[p:], d_map)).numpy()
            out["amplitude"][str(a)] = {
                "peak_standard": float(np.abs(ys).max()),
                "peak_deviant": float(np.abs(yd).max()),
                "mmn_norm": float(np.linalg.norm(yd - ys)),
            }
        args.amplitude = a0
        y0 = dev(zz).numpy()
    jd = torch.func.jacfwd(dev)(zz).detach().numpy()[:, p:]  # type: ignore[attr-defined]
    for t in (-1.0, 0.5, 1.0, 2.0):
        z = zz.clone()
        z[p:] = torch.as_tensor(t * delta0, dtype=zz.dtype)
        with torch.no_grad():
            y = dev(z).numpy()
        lin = jd @ (t * delta0)
        out["delta_scale"][str(t)] = {
            "rel_err_first_order_at_0": float(
                np.linalg.norm(y - y0 - lin) / np.linalg.norm(y - y0)
            ),
            "mmn_norm": float(np.linalg.norm(y - y0)),
        }
    z2 = zz.clone()
    z2[p:] = torch.as_tensor(2.0 * delta0, dtype=zz.dtype)
    out["gate_at_2delta0"] = gate_at(model, op, apply_delta(z2[:p], z2[p:], d_map))
    return out


# --------------------------------------------------------------------------- #
# Estimands
# --------------------------------------------------------------------------- #


def node_functional(name: str, phys_row: Any) -> Any:
    """One node's value of a registered log-linear functional (no node average)."""
    import torch

    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    total = torch.zeros((), dtype=phys_row.dtype)
    for term in EI_ESTIMANDS[name].terms:
        total = total + float(term.weight) * torch.log(phys_row[list(term.slots)].sum())
    return total


def estimand_gradients(
    theta2d: np.ndarray, delta0: np.ndarray, d_np: np.ndarray, labels: list[str]
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Raw gradients over [theta, delta] for baseline ratios, deltas and changes."""
    import torch

    from cmc_inverse.cmc.node_torch import N_PARAMS, constrain_params
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    q = delta0.size
    grads = {
        n: np.concatenate([f.raw_gradient(theta2d), np.zeros(q)]) for n, f in EI_ESTIMANDS.items()
    }
    values: dict[str, float] = {}
    p = theta2d.size
    for k, lab in enumerate(labels):
        e = np.zeros(p + q)
        e[p + k] = 1.0
        grads[f"delta[{lab}]"] = e
        values[f"delta[{lab}]"] = float(delta0[k])
    d_map = torch.as_tensor(d_np, dtype=torch.float64)
    z0 = torch.as_tensor(np.concatenate([theta2d.reshape(-1), delta0]), dtype=torch.float64)
    r_all = theta2d.shape[0]
    for fname in CHANGE_FUNCTIONALS:
        for r in SUPERIOR_TEMPORAL:

            def change(z: Any, fname: str = fname, r: int = r) -> Any:
                std = constrain_params(z[:p].reshape(r_all, N_PARAMS))
                dev = constrain_params(apply_delta(z[:p], z[p:], d_map).reshape(r_all, N_PARAMS))
                return node_functional(fname, dev[r]) - node_functional(fname, std[r])

            g = torch.func.grad(change)(z0).numpy()  # type: ignore[attr-defined]
            if np.any(g[p:] != 0.0):  # only changes this delta set can move
                key = f"change[{fname}@r{r}]"
                grads[key] = g
                values[key] = float(change(z0))
    return grads, values


def positive_controls(
    blocks: list[tuple[np.ndarray, np.ndarray, float]], root: np.ndarray, kappa_star: float
) -> dict[str, np.ndarray]:
    """Leading and last resolved eigendirections of the whitened stacked Jacobian.

    Same sigma as the test (each block already divided by its own sigma). The raw
    gradient is v / root, so the whitened covector is exactly the eigenvector.
    """
    jw = np.vstack([b / s for _, b, s in blocks]) * root[None, :]
    _, sv, vt = np.linalg.svd(jw, full_matrices=False)
    n_id = int(np.sum(1.0 / (1.0 + sv**2) <= kappa_star))
    out = {"posctrl[v1]": vt[0] / root}
    if n_id >= 1:
        out["posctrl[v_last_resolved]"] = vt[n_id - 1] / root
    return out


# --------------------------------------------------------------------------- #
# One draw
# --------------------------------------------------------------------------- #


def pad(
    block: tuple[np.ndarray, np.ndarray, float], q: int
) -> tuple[np.ndarray, np.ndarray, float]:
    a, b, s = block
    z = np.zeros((a.shape[0], q))
    return np.hstack([a, z]), np.hstack([b, z]), s


def block_eps(block: tuple[np.ndarray, np.ndarray, float], root: np.ndarray) -> float:
    a, b, s = block
    return float(np.linalg.norm((a - b) / s * root[None, :], 2))


def run_draw(
    args: argparse.Namespace, seed: int, factor_dir: Path | None = None
) -> dict[str, Any]:
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag

    factors: dict[str, np.ndarray] = {}

    def keep(tag: str, blocks: list[tuple[np.ndarray, np.ndarray, float]]) -> None:
        """R of the stacked J64/sigma and of the stacked (J32-J64)/sigma."""
        if factor_dir is None:
            return
        j64 = np.vstack([b / s for _, b, s in blocks])
        jd32 = np.vstack([(a - b) / s for a, b, s in blocks])
        factors[f"R64__{tag}"] = np.asarray(np.linalg.qr(j64, mode="r"))
        factors[f"Rdiff__{tag}"] = np.asarray(np.linalg.qr(jd32, mode="r"))

    stored_gate = json.loads((args.population / "seeds" / f"seed_{seed:05d}.json").read_text())[
        "gate"
    ]
    o = observables_and_jacobians(args, seed)
    op = operating_point(args, seed)
    th, R = o["theta_raw"], o["n_regions"]
    if not np.array_equal(th, op["theta_raw"]):
        raise RuntimeError("operating point is not reproducible across calls")
    names = PRIMARY + SECONDARY
    q4, q6 = len(PRIMARY) * len(SUPERIOR_TEMPORAL), len(names) * len(SUPERIOR_TEMPORAL)
    delta0 = np.zeros(q6)
    delta0[:q4] = np.log1p(args.delta0_frac)
    dv = deviant_blocks(args, op, names, delta0, zero_check=not args.skip_zero_check)

    s_rest = o["sd_rest"] / args.snr_rest
    s_std = o["sd_erp"] / args.snr_erp
    s_dev = dv["sd_dev"] / args.snr_erp
    root152 = 1.0 / np.sqrt(local_theta_prior_precision_diag(R))
    rest = (o["rest32"], o["rest64"], s_rest)
    std = (o["erp32"], o["erp64"], s_std)

    def dev_block(key: str, q: int, scale: float) -> tuple[np.ndarray, np.ndarray, float]:
        return (
            dv[f"{key}32" if key == "dev" else f"{key}_32"][:, : 152 + q],
            dv[f"{key}64" if key == "dev" else f"{key}_64"][:, : 152 + q],
            s_dev * scale,
        )

    d6, labels6 = delta_design(R, names)

    def arm(
        q: int,
        var: float,
        d0: np.ndarray,
        key: str,
        which: tuple[str, ...],
        posctrl: bool,
        dev_sigma_scale: float = 1.0,
    ) -> dict[str, Any]:
        root = np.concatenate([root152, np.full(q, np.sqrt(var))])
        grads, values = estimand_gradients(th, d0[:q], d6[:, :q], labels6[:q])
        dev = dev_block(key, q, dev_sigma_scale)
        stacks = {
            "deviant": [dev],
            "standard+deviant": [pad(std, q), dev],
            "joint": [pad(rest, q), pad(std, q), dev],
        }
        out: dict[str, Any] = {
            "q": q,
            "delta_prior_var": var,
            "delta0": d0[:q].tolist(),
            "dev_sigma_scale": dev_sigma_scale,
            "estimand_values": values,
            "certificates": {},
        }
        for name in which:
            blocks = stacks[name]
            g = dict(grads)
            if posctrl and name == "joint":
                g.update(positive_controls(blocks, root, args.kappa_star))
            cert = certify(
                blocks,
                th,
                R,
                args.kappa_star,
                root=root,
                gradients=g,
                with_upper=True,
                eta_form=bool(args.eta_form),
                eps_relative=args.eps_relative,
            )
            keep(f"{key}_q{q}_var{var:g}_scale{dev_sigma_scale:g}_{name}", blocks)
            eb = [block_eps(b, root) for b in blocks]
            cert["eps_blocks"] = eb
            cert["eps_stacked_bound"] = float(np.sqrt(np.sum(np.square(eb))))
            out["certificates"][name] = cert
        return out

    def base(
        blocks: list[tuple[np.ndarray, np.ndarray, float]], tag: str = "base"
    ) -> dict[str, Any]:
        cert = certify(
            blocks,
            th,
            R,
            args.kappa_star,
            with_upper=True,
            eta_form=bool(args.eta_form),
            eps_relative=args.eps_relative,
        )
        keep(tag, blocks)
        eb = [block_eps(b, root152) for b in blocks]
        cert["eps_blocks"] = eb
        cert["eps_stacked_bound"] = float(np.sqrt(np.sum(np.square(eb))))
        return cert

    all3 = ("deviant", "standard+deviant", "joint")
    rec: dict[str, Any] = {
        "seed": seed,
        "delta_labels": labels6,
        "sigma": {"rest": s_rest, "standard": s_std, "deviant": s_dev},
        "sd": {"rest": o["sd_rest"], "standard": o["sd_erp"], "deviant": dv["sd_dev"]},
        "peak": {"standard": o["erp_peak"], "deviant": dv["dev_peak"]},
        "mmn_norm_over_sigma_dev": float(np.linalg.norm(dv["y_dev"] - dv["y_std"]) / s_dev),
        # the deviant map at delta = 0 must reproduce run_evoked_design's ERP
        "standard_sd_rel_diff_vs_run_evoked_design": float(
            abs(np.std(dv["y_std"]) - o["sd_erp"]) / o["sd_erp"]
        ),
        "delta_linearity_rel_err": dv["delta_linearity_rel_err"],
        "gate_standard_stored": stored_gate,
        "gate_standard_torch": dv["gate_standard_torch"],
        "gate_deviant_torch": dv["gate_deviant_torch"],
        "gate_deviant": shifted_gate(
            stored_gate, dv["gate_standard_torch"], dv["gate_deviant_torch"]
        ),
        "baseline": {
            "rest": base([rest], "base_rest"),
            "standard": base([std], "base_standard"),
            "rest+standard": base([rest, std], "base_rest+standard"),
            "rest+standard_x2": base([rest, std, std], "base_rest+standard_x2"),
        },
        "arms": {
            "main": arm(q4, args.delta_prior_var, delta0, "dev", all3, posctrl=True),
            "wide_prior": arm(q4, args.delta_prior_var_wide, delta0, "dev", all3, posctrl=False),
            "with_g1": arm(
                q6,
                args.delta_prior_var,
                delta0,
                "dev",
                ("standard+deviant", "joint"),
                posctrl=False,
            ),
            # oddball trial counts: deviants at probability p_dev have (1-p)/p times
            # fewer trials than standards, so at equal per-trial noise their sigma is
            # sqrt((1-p)/p) larger (2.0 at p = 0.2, the ERP CORE MMN design)
            "oddball_sigma": arm(
                q4,
                args.delta_prior_var,
                delta0,
                "dev",
                ("standard+deviant", "joint"),
                posctrl=False,
                dev_sigma_scale=float(np.sqrt((1 - args.p_deviant) / args.p_deviant)),
            ),
        },
    }
    if not args.skip_zero_check:
        rec["arms"]["delta0_zero"] = arm(
            q4, args.delta_prior_var, np.zeros(q6), "dev0", all3, posctrl=False
        )
    if "pilot_checks" in dv:
        rec["pilot_checks"] = dv["pilot_checks"]
    if factor_dir is not None and factors:
        payload: dict[str, Any] = {
            "root152": root152,
            "theta_raw": th,
            "delta_labels": np.array(labels6, dtype=object),
            "factor_convention": "unwhitened in the prior: apply as R * root",
        }
        payload.update(factors)
        np.savez_compressed(factor_dir / f"seed_{seed:05d}.npz", **payload)
        rec["n_factor_blocks"] = len(factors) // 2
    return rec


# --------------------------------------------------------------------------- #
# Driver, manifest, summary
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    from cmc_inverse.utils.config import resolve_config_path

    return hashlib.sha256(resolve_config_path(path).read_bytes()).hexdigest()


def manifest(args: argparse.Namespace) -> dict[str, Any]:
    here = Path(__file__).resolve().parent

    def git(*cmd: str) -> str:
        try:
            return subprocess.run(
                ["git", *cmd], capture_output=True, text=True, cwd=here, check=False
            ).stdout.strip()
        except OSError:
            return "unavailable"

    settings = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(args).items()
        if k not in ("max_new", "out", "seeds", "pilot_checks")
    }
    return {
        "script": "run_two_condition_evoked.py",
        "settings": settings,
        "script_sha256": {s: _sha256(here / s) for s in SCRIPTS},
        "git_head": git("rev-parse", "HEAD"),
        "git_status_scripts": git("status", "--short", *[str(here / s) for s in SCRIPTS]),
        "sigma": "each block: SD(block observable at the draw) / SNR; SNR 40 is a run label",
        "delta": {
            "primary": list(PRIMARY),
            "secondary": list(SECONDARY),
            "regions": list(SUPERIOR_TEMPORAL),
            "enters": "phi_dev = phi * exp(delta) on the physical value",
            "delta0": f"log(1 + {args.delta0_frac}) on primary, 0 on secondary",
            "prior": f"N(0, {args.delta_prior_var}) log scale; wide arm "
            f"N(0, {args.delta_prior_var_wide})",
        },
        "decidable_cutoff": f"eps < {DECIDABLE_FRACTION} x resolution scale (population run)",
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    seed_dir = args.out / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    factor_dir: Path | None = None
    if args.save_factors:
        factor_dir = args.out / "factors"
        factor_dir.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))

    man = manifest(args)
    mpath = args.out / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text())
        if old["settings"] != man["settings"] or old["script_sha256"] != man["script_sha256"]:
            raise SystemExit(
                f"{mpath} records different code or settings; refusing to mix "
                "versions in one folder. Use a new --out."
            )
    else:
        man["created_utc"] = datetime.now(timezone.utc).isoformat()
        mpath.write_text(json.dumps(man, indent=1))

    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = []
        for f in sorted((args.population / "seeds").glob("seed_*.json")):
            r = json.loads(f.read_text())
            if (
                r["gate"]["admissible"]
                and r["certificate"]["eps_over_resolution_scale"] < DECIDABLE_FRACTION
            ):
                seeds.append(int(r["seed"]))
    print(f"{len(seeds)} draw(s) selected", flush=True)

    n_new = 0
    for seed in seeds:
        path = seed_dir / f"seed_{seed:05d}.json"
        if path.exists():
            continue
        if args.max_new is not None and n_new >= int(args.max_new):
            done = len(list(seed_dir.glob("seed_*.json")))
            print(
                f"paused: {done}/{len(seeds)} draws done. Rerun the same command to continue.",
                flush=True,
            )
            summarise(args)
            return 0
        n_new += 1
        t0 = time.time()
        try:
            rec = run_draw(args, seed, factor_dir)
        except Exception as exc:  # recorded, never silently dropped
            rec = {"seed": seed, "error": f"{type(exc).__name__}: {exc}"}
        rec["seconds"] = time.time() - t0
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(path)
        if "error" in rec:
            print(f"seed {seed:>4}  ERROR {rec['error']}", flush=True)
            continue
        j = rec["arms"]["main"]["certificates"]["joint"]
        dmin = min(v["kappa_lower"] for n, v in j["rows"].items() if n.startswith("delta["))
        bmin = min(
            v["kappa_lower"]
            for n, v in j["rows"].items()
            if not n.startswith(("delta[", "change[", "posctrl[", "log_tau"))
        )
        pc = j["rows"]["posctrl[v1]"]["kappa_lower"]
        print(
            f"seed {seed:>4}  joint: min delta kappa>= {dmin:.4f}  min E/I kappa>= "
            f"{bmin:.4f}  posctrl {pc:.2e}  |S| {j['n_identified']}  eps/res "
            f"{j['eps_over_resolution_scale']:.2e}  dev gate "
            f"{rec['gate_deviant']['admissible']}  {rec['seconds']:.0f} s",
            flush=True,
        )

    summarise(args)
    return 0


def _stats(certs: list[dict[str, Any]], kappa_star: float) -> dict[str, Any]:
    names = list(certs[0]["rows"])
    rows: dict[str, Any] = {}
    for n in names:
        k = np.array([c["rows"][n]["kappa_lower"] for c in certs])
        kf = np.array([c["rows"][n]["kappa_full_prior_as_computed"] for c in certs])
        kt = np.array([c["rows"][n]["kappa_target_only_as_computed"] for c in certs])
        ku = np.array([c["rows"][n]["kappa_target_only_upper"] for c in certs])
        kfu = np.array([c["rows"][n]["kappa_full_prior_upper"] for c in certs])
        rows[n] = {
            "n": int(k.size),
            "kappa_lower_min": float(k.min()),
            "kappa_lower_q05": float(np.quantile(k, 0.05)),
            "kappa_lower_median": float(np.median(k)),
            "kappa_full_prior_as_computed_median": float(np.median(kf)),
            "kappa_full_prior_upper_median": float(np.median(kfu)),
            "kappa_target_only_as_computed_median": float(np.median(kt)),
            "kappa_target_only_upper_median": float(np.median(ku)),
            # pre-declared H2 rule: lower bound and eps-free full prior both <= k*
            "n_lower_le_kstar": int(np.sum(k <= kappa_star)),
            "n_lower_and_full_prior_le_kstar": int(np.sum((k <= kappa_star) & (kf <= kappa_star))),
            # strict: full prior certified (Weyl upper) and target-only as computed
            "n_full_prior_upper_le_kstar": int(np.sum(kfu <= kappa_star)),
            "n_strict_le_kstar": int(
                np.sum((kfu <= kappa_star) & (kt <= kappa_star) & (k <= kappa_star))
            ),
            "n_target_only_upper_le_kstar": int(np.sum(ku <= kappa_star)),
        }
    return rows


def _eps_summary(certs: list[dict[str, Any]]) -> dict[str, Any]:
    eb = np.array([c["eps_blocks"] for c in certs])
    em = np.array([c["eps_measured"] for c in certs])
    bd = np.array([c["eps_stacked_bound"] for c in certs])
    return {
        "eps_block_median": np.median(eb, axis=0).tolist(),
        "eps_stacked_measured_median": float(np.median(em)),
        "eps_stacked_bound_median": float(np.median(bd)),
        "max_measured_over_bound": float(np.max(em / bd)),
        "eps_over_resolution_median": float(
            np.median([c["eps_over_resolution_scale"] for c in certs])
        ),
        "n_identified_median": float(np.median([c["n_identified"] for c in certs])),
    }


def _spearman(certs: list[dict[str, Any]]) -> dict[str, float]:
    from scipy.stats import spearmanr

    x = np.array([c["eps_over_resolution_scale"] for c in certs])
    out: dict[str, float] = {}
    if x.size < 3:
        return out
    for n in certs[0]["rows"]:
        y = np.array([c["rows"][n]["kappa_lower"] for c in certs])
        out[n] = float(spearmanr(x, y).statistic) if np.ptp(y) > 0 else float("nan")
    return out


def summarise(args: argparse.Namespace) -> None:
    recs = [json.loads(p.read_text()) for p in sorted((args.out / "seeds").glob("seed_*.json"))]
    ok = [r for r in recs if "error" not in r]
    if not ok:
        return
    ks = float(args.kappa_star)

    def dec(c: dict[str, Any]) -> bool:
        return bool(c["eps_over_resolution_scale"] < DECIDABLE_FRACTION)

    dev_ok = [r for r in ok if r["gate_deviant"]["admissible"]]
    out: dict[str, Any] = {"baseline": {}, "arms": {}}
    for name in ok[0]["baseline"]:
        certs = [r["baseline"][name] for r in ok if dec(r["baseline"][name])]
        if certs:
            out["baseline"][name] = {
                "n_decidable": len(certs),
                "estimands": _stats(certs, ks),
                "eps": _eps_summary(certs),
                "spearman_bound_vs_eps_over_res": _spearman(certs),
            }
    for arm in ok[0]["arms"]:
        out["arms"][arm] = {}
        for name in ok[0]["arms"][arm]["certificates"]:
            certs = [
                r["arms"][arm]["certificates"][name]
                for r in dev_ok
                if dec(r["arms"][arm]["certificates"][name])
            ]
            if certs:
                out["arms"][arm][name] = {
                    "n_decidable": len(certs),
                    "estimands": _stats(certs, ks),
                    "eps": _eps_summary(certs),
                    "spearman_bound_vs_eps_over_res": _spearman(certs),
                }

    # Pre-declared decision rules (DESIGN.md). Evaluated mechanically here.
    decision: dict[str, Any] = {"H1": {}, "H2": {}}
    for n in ok[0]["baseline"]["rest"]["rows"]:
        if n.startswith("log_tau"):
            continue
        new = [
            r["seed"]
            for r in dev_ok
            if dec(r["arms"]["main"]["certificates"]["joint"])
            and dec(r["baseline"]["rest+standard"])
            and r["arms"]["main"]["certificates"]["joint"]["rows"][n]["kappa_lower"] <= ks
            and r["baseline"]["rest+standard"]["rows"][n]["kappa_lower"] > ks
        ]
        decision["H1"][n] = {"seeds_newly_le_kstar": new, "supported": bool(new)}
    joint = out["arms"].get("main", {}).get("joint")
    if joint:
        for n, s in joint["estimands"].items():
            if n.startswith(H2_PRIMARY_PREFIXES):
                frac = s["n_lower_and_full_prior_le_kstar"] / joint["n_decidable"]
                strict = s["n_strict_le_kstar"] / joint["n_decidable"]
                decision["H2"][n] = {
                    "fraction_of_decidable": frac,
                    "supported": frac >= 0.5,
                    "fraction_strict": strict,
                    "supported_strict": strict >= 0.5,
                    "n_decidable": joint["n_decidable"],
                }
    payload = {
        "meta": {
            "script": "run_two_condition_evoked.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_draws": len(recs),
            "n_errors": len(recs) - len(ok),
            "error_seeds": [r["seed"] for r in recs if "error" in r],
            "n_deviant_admissible": len(dev_ok),
            "deviant_inadmissible_seeds": [
                r["seed"] for r in ok if not r["gate_deviant"]["admissible"]
            ],
            "standard_gate_torch_admissible": sum(
                r["gate_standard_torch"]["admissible"] for r in ok
            ),
            "kappa_star": ks,
            "decidable_fraction": DECIDABLE_FRACTION,
            "note": (
                "kappa_lower <= kappa* means identification is not excluded, not "
                "proved. The Weyl upper bound on the target-only kappa is 1 whenever "
                "eps exceeds the smallest singular values (it is, for every target "
                "including the positive control), so a target-only identification "
                "cannot be certified here; kappa_full_prior_upper <= kappa* certifies "
                "it under the full prior"
            ),
        },
        "by_design": out,
        "decision": decision,
        "per_draw": {
            "delta_linearity_rel_err_median": float(
                np.median([r["delta_linearity_rel_err"] for r in ok])
            ),
            "mmn_norm_over_sigma_dev_median": float(
                np.median([r["mmn_norm_over_sigma_dev"] for r in ok])
            ),
        },
    }
    (args.out / "two_condition_evoked.json").write_text(json.dumps(payload, indent=1))
    print(f"\nsummary over {len(ok)} draw(s) ({len(dev_ok)} with admissible deviant):")
    if joint:
        print(f"  main joint, decidable {joint['n_decidable']}")
        for n, s in joint["estimands"].items():
            if not n.startswith("log_tau"):
                print(
                    f"     {n:52s} median {s['kappa_lower_median']:.4f}  "
                    f"min {s['kappa_lower_min']:.4f}  "
                    f"full {s['kappa_full_prior_as_computed_median']:.4f}"
                    f"  n<=k* {s['n_lower_le_kstar']}"
                )
    print(
        "  H2:",
        {
            k: (round(v["fraction_of_decidable"], 3), v["supported"])
            for k, v in decision["H2"].items()
        },
    )
    print(
        "  H2 strict:",
        {
            k: (round(v["fraction_strict"], 3), v["supported_strict"])
            for k, v in decision["H2"].items()
        },
    )
    print("  H1:", {k: v["supported"] for k, v in decision["H1"].items()})


if __name__ == "__main__":
    raise SystemExit(main())
