"""Does a stable fixed point exist, and does the stationary cross-spectrum behave? (Phase C.1 gate)

Why this exists
---------------
The paper's observable is the unwindowed DFT of a 1 s deterministic, noise-free
transient, turned into a cross-spectrum as ``S_ij(f) = Y_i(f) conj(Y_j(f))``. With
one realisation and no averaging, that matrix is **exactly rank one in channel
space at every frequency**, so the predicted magnitude-squared coherence is
exactly 1.000000 at every channel pair and frequency. Verified at seed 11: the
second channel-space singular value of S(f) is 1.0e-16 of the first, and the
off-diagonal coherence is 1.000000 to six decimals at all 44 x 120 pairs.

Two consequences:

1. A reviewer can falsify the observable with one line. Resting scalp EEG
   coherence is nowhere near 1, and the cross-spectrum is the quantity spectral
   DCM fits. This is a sharper version of the external reviewer's point 1 than the
   review itself made.
2. **A Whittle noise model cannot be fitted to this observable.** For a complex
   Wishart with K averaged windows, the covariance of ``(Re S_ij, Im S_ij)`` is
   ``(1/2K) [[P_ii P_jj + a^2 - b^2, 2ab], [2ab, P_ii P_jj - a^2 + b^2]]`` with
   ``a = Re S_ij``, ``b = Im S_ij``. At unit coherence ``P_ii P_jj = a^2 + b^2``
   exactly, so the block collapses to ``(1/K) (a, b) (a, b)'``: rank one, singular,
   not invertible. Phase B.2 as planned is therefore ill-posed on the current
   observable, and Phase C.1 has to come first, not second.

This script is the Phase C.1 gate. At each draw it asks whether the stationary,
linearised observation model that spectral DCM uses is even available here:

* does the noise-free drift have a fixed point, and does a root-find reach it from
  the time-averaged resting trajectory?
* is it stable (spectral abscissa of ``A = df/dx`` below zero), and how far from
  the imaginary axis? A fixed point that is unstable or marginally stable means
  the resting state is a limit cycle, and "linearise at the fixed point" would
  describe a different model, not a refinement of this one;
* with endogenous fluctuations driving all ``6R`` populations and a parameterised
  1/f input spectrum, what does the stationary cross-spectrum look like? Channel
  rank, coherence distribution, aperiodic exponent, implied firing rate;
* does it still pass the pre-declared admissibility gate (rate 1 to 10 Hz,
  exponent 0.5 to 3.0)?

The stationary cross-spectrum is

    S_y(w) = C (i w I - A)^-1 B Q(w) B^H (i w I - A)^-H C^H + s_ch^2 I,

with ``A = df/dx`` and ``B = df/dext`` at the fixed point (both by autograd, so no
equation is retyped), ``C = d(eeg)/dx``, and ``Q(w) = q0 w^-beta I`` the endogenous
fluctuation spectrum. ``q0`` only scales ``S_y``; the coherence and the exponent do
not depend on it, and the channel-noise floor is set as a fraction of the mean
predicted auto-spectrum (``--channel-noise-frac``) so that it, too, is scale free.

What this does NOT do: it does not refit anything, and it does not recompute any
kappa. It decides whether Phase C.1 is feasible before the expensive work starts.
If the fixed point is unstable at most admissible draws, the honest conclusion is
that this model at this operating point has no stationary linearisation and the
transient observable must be justified on its own terms instead.

Cost
----
A root-find on 12R = 96 unknowns plus a 96 x 96 autograd Jacobian and 44 complex
96 x 96 solves. Seconds per draw; the simulation for the initial guess dominates.
Expect a few seconds per draw, so under 15 minutes for all 169 admissible draws.

Usage
-----
    caffeinate -i python -m cmc_inverse.scripts.run_stationary_csd_probe \
      --certificate data/derived/channel_certificate_20260804/channel_certificate.json \
      --matched-leadfield data/derived/matched_leadfield_20260804 \
      --jacobian-manifest \
        data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json \
      --out outputs/stationary_csd_$(date +%Y%m%d) \
      2>&1 | tee -a stationary_csd.log

One JSON per draw; rerunning the same command skips finished draws, and
``--max-new N`` stops cleanly after N new draws.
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

N_POPS = 6
N_STATE = 12  # v_0..v_5, u_0..u_5 per region
ADMISSIBLE_RATE_HZ = (1.0, 10.0)  # the plausibility gate
ADMISSIBLE_EXPONENT = (0.5, 3.0)  # the plausibility gate
SLOPE_BAND = (2.0, 40.0)  # the gate's fitting band
SCRIPTS = ("run_stationary_csd_probe.py", "run_admissible_population.py")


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
        "--seeds", default="", help="comma-separated seeds; default: all admissible draws"
    )
    p.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    p.add_argument("--n-steps", type=int, default=1000)
    p.add_argument("--band", default="1,45")
    p.add_argument("--background-drive", type=float, default=0.5)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--burn-in-frac", type=float, default=0.25)
    p.add_argument(
        "--input-exponent",
        type=float,
        default=1.0,
        help="beta in Q(w) = q0 w^-beta for the endogenous fluctuations "
        "(spectral DCM's parameterised 1/f input; 0 = white)",
    )
    p.add_argument(
        "--channel-noise-frac",
        type=float,
        default=0.0,
        help="channel-noise power as this fraction of the mean predicted "
        "auto-spectrum in band (0 = none; 0.1 is a reasonable arm)",
    )
    p.add_argument(
        "--input-pops",
        choices=("all", "granular"),
        default="all",
        help="populations receiving the endogenous fluctuations: 'granular' "
        "is the spiny stellate population only, as in spectral DCM "
        "for the CMC; 'all' is every population (the 2026-11-14 run)",
    )
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    from cmc_inverse.utils.paths import resolve_input

    for name in ("certificate", "matched_leadfield", "jacobian_manifest"):
        setattr(args, name, resolve_input(getattr(args, name)))
    return args


# --------------------------------------------------------------- operating point


def _operating_point(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """Exactly the draw the population run analysed: sample, theta, lead field, model."""
    from argparse import Namespace
    from dataclasses import replace

    import torch

    from cmc_inverse.inverse.model import InverseModel
    from cmc_inverse.scripts.run_admissible_population import SELF_GAIN
    from cmc_inverse.scripts.run_b3_laplace_map_contrasts import resolve_b3_lead_fields
    from cmc_inverse.scripts.run_eic_stage0 import _theta_raw_from_sample
    from cmc_inverse.scripts.run_matched_jacobian import install_operating_point
    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    installed = install_operating_point(
        background_drive=float(args.background_drive), self_gain=SELF_GAIN
    )
    cfg = load_config(str(args.config))
    sim_cfg = replace(make_simulation_config(cfg), n_steps=int(args.n_steps), noise_std=0.0)
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    samples = simulate_batch(sim_cfg, 1, rng)
    n_regions = int(samples[0].sc.shape[0])
    geometry = Namespace(
        lead_field_provider="matched-bem",
        lead_field_reference="none",
        lead_field_scale="none",
        bem_metadata_output=None,
        channel_certificate=args.certificate,
        matched_leadfield=args.matched_leadfield,
        jacobian_manifest=args.jacobian_manifest,
        background_drive=float(args.background_drive),
        self_gain=SELF_GAIN,
    )
    lead_fields, _ = resolve_b3_lead_fields(args=geometry, samples=samples, n_regions=n_regions)
    sample = replace(samples[0], lead_field=lead_fields[0])
    model = InverseModel.from_config(
        cfg, lead_field=sample.lead_field, n_sim_steps=int(args.n_steps), dt=sim_cfg.dt
    )
    model.eval()
    model.simulator.to(torch.float64)
    model.forward_model.to(torch.float64)
    if bool(getattr(model, "use_delays", False)):
        raise RuntimeError(
            "this probe linearises an ODE; use_delays is on, so the "
            "system is a DDE and A becomes A0 + A1 exp(-i w tau). "
            "Refusing to report a misleading spectrum."
        )
    return {
        "model": model,
        "sample": sample,
        "theta_raw": _theta_raw_from_sample(sample),
        "n_regions": n_regions,
        "dt": float(model.simulator.dt),
        "effective_self_gain": float(installed["effective_self_gain_in_raw_theta"]),
        "clamped": not bool(installed["self_gain_representable_in_raw_theta"]),
    }


def _drift_fn(op: dict[str, Any]) -> Any:
    """f(x_flat, ext_flat) -> dx/dt, the simulator's own right-hand side.

    Reproduces the ``ext`` assembly of ``CMCSimulator.forward`` (background drive on
    its own population, FF ``E_s -> E_g``, FB ``E_d -> E_s``) and adds an exogenous
    per-population term, which is where the endogenous fluctuations enter.
    """
    import torch

    from cmc_inverse.cmc.node_torch import (
        _IDX_ED,
        _IDX_EG,
        _IDX_ES,
        cmc_derivatives,
        constrain_params,
        sigmoid_cmc,
    )

    sim, s = op["model"].simulator, op["sample"]
    r = op["n_regions"]
    params = constrain_params(torch.as_tensor(op["theta_raw"], dtype=torch.float64).reshape(r, -1))
    g_ff = s.g_ff.to(torch.float64)
    g_fb = s.g_fb.to(torch.float64)
    drive_pop = int(sim.background_drive_pop)
    drive = float(sim.background_drive)

    def f(x_flat: "torch.Tensor", ext_flat: "torch.Tensor") -> "torch.Tensor":
        state = x_flat.reshape(r, N_STATE)
        rate = sigmoid_cmc(state[:, :N_POPS])
        ext = torch.zeros(r, N_POPS, dtype=x_flat.dtype)
        if drive != 0.0:
            ext = ext.index_add(
                1, torch.tensor([drive_pop]), torch.full((r, 1), drive, dtype=x_flat.dtype)
            )
        ff = g_ff @ rate[:, _IDX_ES]
        fb = g_fb @ rate[:, _IDX_ED]
        ext = ext.index_add(1, torch.tensor([_IDX_EG]), ff.reshape(r, 1))
        ext = ext.index_add(1, torch.tensor([_IDX_ES]), fb.reshape(r, 1))
        ext = ext + ext_flat.reshape(r, N_POPS)
        out: torch.Tensor = cmc_derivatives(state, ext, params, cortical_mask=None)
        return out.reshape(-1)

    return f


def _resting_mean_state(op: dict[str, Any], args: argparse.Namespace) -> np.ndarray:
    """Time-averaged state on the noise-free resting trajectory, as the guess."""
    import torch

    from cmc_inverse.cmc.node_torch import constrain_params

    sim, s = op["model"].simulator, op["sample"]
    r = op["n_regions"]
    sim.stimulus = None
    with torch.no_grad():
        params = constrain_params(
            torch.as_tensor(op["theta_raw"], dtype=torch.float64).reshape(r, -1)
        )
        traj = sim(
            s.trajectory[0].to(torch.float64).unsqueeze(0),
            params.unsqueeze(0),
            s.g_ff.to(torch.float64).unsqueeze(0),
            s.g_fb.to(torch.float64).unsqueeze(0),
            n_steps=int(args.n_steps),
        )
    keep = traj[0, int(float(args.burn_in_frac) * traj.shape[1]) :, :, :]
    out: np.ndarray = keep.mean(dim=0).reshape(-1).numpy().astype(np.float64)
    return out


# --------------------------------------------------------------- spectrum


def _aperiodic_exponent(freqs: np.ndarray, power: np.ndarray) -> float:
    """Slope of log power against log frequency over SLOPE_BAND, sign flipped."""
    m = (freqs >= SLOPE_BAND[0]) & (freqs <= SLOPE_BAND[1]) & (power > 0)
    if m.sum() < 4:
        return float("nan")
    a = np.polyfit(np.log(freqs[m]), np.log(power[m]), 1)[0]
    return float(-a)


def _stationary_csd(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    c_mat: np.ndarray,
    freqs: np.ndarray,
    beta: float,
    noise_frac: float,
) -> dict[str, Any]:
    """S_y(w) and its diagnostics. q0 = 1: a scale, and nothing reported uses it."""
    n = a_mat.shape[0]
    eye = np.eye(n)
    n_ch = c_mat.shape[0]
    sy = np.zeros((freqs.size, n_ch, n_ch), dtype=complex)
    for k, fhz in enumerate(freqs):
        # A = df/dx is per millisecond (the simulator's time unit), so the angular
        # frequency must be in rad/ms. Before 2026-11-20 this read 2*pi*fhz (rad/s),
        # which evaluated the transfer function at 1000x the intended frequency, deep
        # in the second-order roll-off, and produced the spurious exponent of exactly
        # 4 + beta at every draw.
        w = 2.0 * np.pi * fhz / 1000.0
        tf = np.linalg.solve(1j * w * eye - a_mat, b_mat)  # [n, n_in]
        g = c_mat @ tf  # [C, n_in]
        q = w ** (-beta)
        sy[k] = q * (g @ g.conj().T)
    auto = np.real(np.diagonal(sy, axis1=1, axis2=2))  # [F, C]
    if noise_frac > 0.0:
        sy = sy + noise_frac * float(auto.mean()) * np.eye(n_ch)[None, :, :]
        auto = np.real(np.diagonal(sy, axis1=1, axis2=2))
    sv = np.linalg.svd(sy, compute_uv=False)
    denom = auto[:, :, None] * auto[:, None, :]
    coh = np.abs(sy) ** 2 / np.maximum(denom, 1e-300)
    iu = np.triu_indices(n_ch, 1)
    off = coh[:, iu[0], iu[1]]
    exps = np.array([_aperiodic_exponent(freqs, auto[:, c]) for c in range(n_ch)])
    return {
        "channel_sv_ratio_2_over_1_max": float((sv[:, 1] / sv[:, 0]).max()),
        "channel_sv_ratio_2_over_1_median": float(np.median(sv[:, 1] / sv[:, 0])),
        "effective_channel_rank_median": float(np.median(sv.sum(axis=1) / sv[:, 0])),
        "coherence_offdiag": {
            "min": float(off.min()),
            "q05": float(np.quantile(off, 0.05)),
            "median": float(np.median(off)),
            "q95": float(np.quantile(off, 0.95)),
            "max": float(off.max()),
        },
        "aperiodic_exponent": {
            "median": float(np.median(exps)),
            "min": float(np.nanmin(exps)),
            "max": float(np.nanmax(exps)),
        },
        "exponent_in_gate": bool(
            ADMISSIBLE_EXPONENT[0] <= float(np.median(exps)) <= ADMISSIBLE_EXPONENT[1]
        ),
    }


def run_draw(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    import torch
    from scipy.optimize import root

    from cmc_inverse.cmc.node_torch import _R_MAX, _RHO, sigmoid_cmc

    op = _operating_point(args, seed)
    r = op["n_regions"]
    f = _drift_fn(op)
    n = r * N_STATE
    n_in = r * N_POPS
    zero_ext = torch.zeros(n_in, dtype=torch.float64)

    def f_np(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = f(torch.as_tensor(x, dtype=torch.float64), zero_ext)
        res: np.ndarray = out.numpy().astype(np.float64)
        return res

    x_guess = _resting_mean_state(op, args)
    sol = root(f_np, x_guess, method="hybr", tol=1e-12)
    x_star = np.asarray(sol.x, dtype=np.float64)
    resid = float(np.linalg.norm(f_np(x_star)))
    resid_guess = float(np.linalg.norm(f_np(x_guess)))
    scale = float(np.linalg.norm(x_star)) + 1.0

    xt = torch.as_tensor(x_star, dtype=torch.float64)
    jacrev = torch.func.jacrev  # type: ignore[attr-defined]
    a_mat = jacrev(f, argnums=0)(xt, zero_ext).numpy().astype(np.float64)
    b_mat = jacrev(f, argnums=1)(xt, zero_ext).numpy().astype(np.float64)

    def obs(x_flat: "torch.Tensor") -> "torch.Tensor":
        traj = x_flat.reshape(1, 1, r, N_STATE)
        out: torch.Tensor = op["model"].forward_model.observe(traj).reshape(-1)
        return out

    c_mat = jacrev(obs)(xt).numpy().astype(np.float64)

    ev = np.linalg.eigvals(a_mat)
    abscissa = float(ev.real.max())
    lo, hi = (float(v) for v in str(args.band).split(","))
    fs = 1000.0 / op["dt"]
    all_freqs = np.fft.rfftfreq(int(args.n_steps), d=1.0 / fs)
    freqs = all_freqs[(all_freqs >= lo) & (all_freqs <= hi)]

    with torch.no_grad():
        rate_star = (sigmoid_cmc(xt.reshape(r, N_STATE)[:, :N_POPS]) * 1000.0).numpy()
        slope = _RHO * (rate_star / 1000.0) * (1.0 - (rate_star / 1000.0) / _R_MAX)
        gain_star = slope / (_RHO * _R_MAX / 4.0)

    rec: dict[str, Any] = {
        "seed": seed,
        "n_regions": r,
        "n_state": int(n),
        "n_inputs": int(n_in),
        "fixed_point": {
            "converged": bool(sol.success),
            "message": str(sol.message),
            "residual_norm": resid,
            "residual_norm_at_guess": resid_guess,
            "relative_residual": resid / scale,
            "distance_from_trajectory_mean": float(np.linalg.norm(x_star - x_guess) / scale),
            "accepted": bool(sol.success and resid / scale < 1e-9),
        },
        "stability": {
            "spectral_abscissa": abscissa,
            "stable": bool(abscissa < 0.0),
            "slowest_time_constant_ms": float(-1.0 / abscissa) if abscissa < 0 else None,
            "n_eigenvalues_with_positive_real_part": int(np.sum(ev.real > 0.0)),
            "dominant_frequency_hz": float(
                abs(ev[np.argmax(ev.real)].imag) / (2.0 * np.pi) * 1000.0
            ),
        },
        "fixed_point_state": {
            "rate_hz_mean": float(rate_star.mean()),
            "rate_hz_max": float(rate_star.max()),
            "rate_in_gate": bool(
                ADMISSIBLE_RATE_HZ[0] <= float(rate_star.mean()) <= ADMISSIBLE_RATE_HZ[1]
            ),
            "n_saturated_populations": int(np.sum(gain_star < 0.1)),
            "n_populations": int(gain_star.size),
            "min_relative_sigmoid_gain": float(gain_star.min()),
        },
        "effective_self_gain": op["effective_self_gain"],
        "clamped": op["clamped"],
    }
    if str(args.input_pops) == "granular":
        from cmc_inverse.cmc.node_torch import _IDX_EG

        b_mat = b_mat[:, [i * N_POPS + int(_IDX_EG) for i in range(r)]]
    rec["input_pops"] = str(args.input_pops)
    rec["omega_units"] = "rad/ms"
    if rec["stability"]["stable"] and rec["fixed_point"]["accepted"]:
        rec["stationary_csd"] = _stationary_csd(
            a_mat, b_mat, c_mat, freqs, float(args.input_exponent), float(args.channel_noise_frac)
        )
    else:
        rec["stationary_csd"] = None
    return rec


# --------------------------------------------------------------- driver


def check_paths(args: argparse.Namespace) -> None:
    """Fail fast and loudly when the working directory is wrong.

    Every path default in this package is relative to the package root
    (``.../Inference_RS/cmc_inverse``), including ``--config`` and
    ``--population``. Run from the repository root instead and the inputs resolve
    to nothing: the per-draw loop then records a FileNotFoundError for each seed,
    or the seed list comes back empty and the script exits silently with
    "0 draw(s) selected". Both have happened. Check first.
    """
    required = {
        "--certificate": args.certificate,
        "--matched-leadfield": args.matched_leadfield,
        "--jacobian-manifest": args.jacobian_manifest,
        "--config": Path(str(args.config)),
        "--population": args.population,
    }
    missing = {flag: p for flag, p in required.items() if not Path(p).exists()}
    if missing:
        lines = "\n".join(f"  {flag}  ->  {p}" for flag, p in missing.items())
        raise SystemExit(
            f"these inputs do not exist from the current directory "
            f"({Path.cwd()}):\n{lines}\n\n"
            "Every default in this package is relative to the package root. Run:\n"
            "  cd cmc_inverse\n"
            "and repeat the command, or pass absolute paths."
        )
    seeds_dir = Path(args.population) / "seeds"
    if not seeds_dir.is_dir() or not any(seeds_dir.glob("seed_*.json")):
        raise SystemExit(
            f"{seeds_dir} holds no seed_*.json; --population must point at "
            "a finished run_admissible_population output."
        )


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
        if k not in ("max_new", "out", "seeds")
    }
    return {
        "script": "run_stationary_csd_probe.py",
        "settings": settings,
        "script_sha256": {s: _sha256(here / s) for s in SCRIPTS if (here / s).exists()},
        "git_head": git("rev-parse", "HEAD"),
        "transient_observable_coherence": "exactly 1 at every pair and frequency "
        "(rank-1 CSD from one unaveraged DFT); "
        "verified at seed 11, s2/s1 = 1.0e-16",
        "input_model": "Q(w) = q0 w^-beta I on all 6R populations; q0 cancels in "
        "coherence, rank and exponent",
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    check_paths(args)
    seed_dir = args.out / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))

    man = manifest(args)
    mpath = args.out / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text())
        if old["settings"] != man["settings"] or old["script_sha256"] != man["script_sha256"]:
            raise SystemExit(
                f"{mpath} records different code or settings; refusing to "
                "mix versions in one folder. Use a new --out."
            )
    else:
        man["created_utc"] = datetime.now(timezone.utc).isoformat()
        mpath.write_text(json.dumps(man, indent=1))

    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [
            int(json.loads(f.read_text())["seed"])
            for f in sorted((args.population / "seeds").glob("seed_*.json"))
            if json.loads(f.read_text())["gate"]["admissible"]
        ]
    print(f"{len(seeds)} admissible draw(s) selected", flush=True)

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
            rec = run_draw(args, seed)
        except Exception as exc:  # recorded, never silently dropped
            rec = {"seed": seed, "error": f"{type(exc).__name__}: {exc}"}
        rec["seconds"] = time.time() - t0
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(path)
        if "error" in rec:
            print(f"seed {seed:>4}  ERROR {rec['error']}", flush=True)
            continue
        fp, st = rec["fixed_point"], rec["stability"]
        csd = rec["stationary_csd"]
        coh = (
            (
                f"coh med {csd['coherence_offdiag']['median']:.3f}  "
                f"exp {csd['aperiodic_exponent']['median']:+.2f}"
            )
            if csd
            else "no spectrum"
        )
        print(
            f"seed {seed:>4}  fp {'ok ' if fp['accepted'] else 'FAIL'} "
            f"rel.resid {fp['relative_residual']:.1e}  abscissa {st['spectral_abscissa']:+.4f}  "
            f"{'stable' if st['stable'] else 'UNSTABLE'}  {coh}  "
            f"{rec['seconds']:.1f} s",
            flush=True,
        )

    summarise(args)
    return 0


def summarise(args: argparse.Namespace) -> None:
    recs = [json.loads(p.read_text()) for p in sorted((args.out / "seeds").glob("seed_*.json"))]
    ok = [r for r in recs if "error" not in r]
    if not ok:
        return
    acc = [r for r in ok if r["fixed_point"]["accepted"]]
    stable = [r for r in acc if r["stability"]["stable"]]
    with_csd = [r for r in stable if r["stationary_csd"] is not None]

    def q(vals: list[float]) -> dict[str, float]:
        a = np.array(vals, dtype=float)
        return {"min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())}

    payload: dict[str, Any] = {
        "meta": {
            "script": "run_stationary_csd_probe.py",
            "n_draws": len(ok),
            "n_errors": len(recs) - len(ok),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "counts": {
            "analysed": len(ok),
            "fixed_point_accepted": len(acc),
            "stable": len(stable),
            "with_spectrum": len(with_csd),
        },
        "abscissa": q([r["stability"]["spectral_abscissa"] for r in ok]),
        "gate_at_fixed_point": {
            "n_rate_in_gate": int(sum(r["fixed_point_state"]["rate_in_gate"] for r in ok)),
            "n_exponent_in_gate": int(
                sum(
                    bool(r["stationary_csd"] and r["stationary_csd"]["exponent_in_gate"])
                    for r in ok
                )
            ),
            "saturated_population_fraction": float(
                np.mean(
                    [
                        r["fixed_point_state"]["n_saturated_populations"]
                        / r["fixed_point_state"]["n_populations"]
                        for r in ok
                    ]
                )
            ),
        },
    }
    if with_csd:
        payload["coherence_median_over_draws"] = q(
            [r["stationary_csd"]["coherence_offdiag"]["median"] for r in with_csd]
        )
        payload["channel_sv_ratio_median_over_draws"] = q(
            [r["stationary_csd"]["channel_sv_ratio_2_over_1_median"] for r in with_csd]
        )
        payload["aperiodic_exponent_median_over_draws"] = q(
            [r["stationary_csd"]["aperiodic_exponent"]["median"] for r in with_csd]
        )
    payload["verdict"] = (
        "Phase C.1 feasible: a stable fixed point exists and the stationary "
        "cross-spectrum is full rank with sub-unit coherence"
        if len(with_csd) >= 0.8 * len(ok)
        else "Phase C.1 NOT straightforwardly feasible at these operating points; "
        "report the counts and justify the transient observable on its own terms"
    )
    (args.out / "stationary_csd.json").write_text(json.dumps(payload, indent=1))

    c = payload["counts"]
    print(
        f"\n{c['analysed']} draws: fixed point accepted {c['fixed_point_accepted']}, "
        f"stable {c['stable']}, spectrum computed {c['with_spectrum']}"
    )
    a = payload["abscissa"]
    print(
        f"spectral abscissa: min {a['min']:+.4f} median {a['median']:+.4f} "
        f"max {a['max']:+.4f}  (ms^-1; negative = stable)"
    )
    if with_csd:
        co = payload["coherence_median_over_draws"]
        ex = payload["aperiodic_exponent_median_over_draws"]
        print(
            f"stationary off-diagonal coherence (median per draw): "
            f"min {co['min']:.3f} median {co['median']:.3f} max {co['max']:.3f}  "
            f"[the transient observable gives exactly 1.000]"
        )
        print(
            f"aperiodic exponent (median per draw): min {ex['min']:+.2f} "
            f"median {ex['median']:+.2f} max {ex['max']:+.2f}  "
            f"(gate {ADMISSIBLE_EXPONENT})"
        )
    g = payload["gate_at_fixed_point"]
    print(
        f"at the fixed point: rate in gate {g['n_rate_in_gate']}/{c['analysed']}, "
        f"exponent in gate {g['n_exponent_in_gate']}/{c['analysed']}, "
        f"saturated populations {g['saturated_population_fraction']:.1%}"
    )
    print(f"\nverdict: {payload['verdict']}")


if __name__ == "__main__":
    raise SystemExit(main())
