"""Does the linearised stationary cross-spectrum match the full nonlinear model?

Why this exists
---------------
``evaluation.stationary_csd`` predicts the cross-spectrum from the model linearised
at its fixed point, as spectral DCM does. A Consensus check (2026-11-20,
``consensus_checks/02_cmc_innovations_priors_delays.md``, section 5) found no
published direct comparison between such a linearised spectrum and a stochastic
simulation of the full nonlinear model with the same noise. This script makes that
comparison here, at several plausible operating points and noise amplitudes.

Method
------
At each operating point the full simulator's drift is integrated by Euler-Maruyama
with dt = 1 ms, starting at the fixed point, with independent white noise of
two-sided spectral density q entering the spiny stellate population of every
source (discrete increments N(0, q / dt) per step). The EEG is formed with the same
linear map C, the first ``--burn-ms`` are discarded, and the cross-spectrum is
estimated by Welch averaging over 1-s Hann windows with 50% overlap. The prediction
is H(w) q H(w)^H with H from the linearisation. Because only the shape matters for
the fits (amplitudes are free parameters), both spectra are compared after dividing
by their mean auto-spectral power, by:

* the median ratio of auto-spectra across channels and 1-39 Hz, and its spread;
* the median absolute difference in coherence between channel pairs;
* the aperiodic exponent of each.

Noise amplitudes are given as the standard deviation they produce in the granular
excitatory membrane potential under the linear model, so they can be compared with
the size of the sigmoid's working range.

    python -m cmc_inverse.scripts.validate_stationary_vs_simulation \
      --seeds 11,30,161 --duration-s 120 \
      --out outputs/stationary_vs_simulation_20261120
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seeds", default="11,30,161")
    p.add_argument("--duration-s", type=float, default=120.0)
    p.add_argument("--burn-ms", type=int, default=2000)
    p.add_argument(
        "--target-sd-mv",
        default="0.1,0.5,1,2,4",
        help="noise amplitudes, as the linear-model SD of the granular "
        "excitatory membrane potential (mV)",
    )
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument(
        "--self-gain",
        type=float,
        default=1.6875,
        help="self-connection strength (1.6875 = paper; 33.75 = canonical)",
    )
    p.add_argument(
        "--dt-ms",
        type=float,
        default=1.0,
        help="Euler-Maruyama step; must divide 1 ms (output is kept at 1 kHz)",
    )
    p.add_argument("--welch-ms", type=int, default=1000, help="Welch window length")
    p.add_argument(
        "--diagnostics",
        action="store_true",
        help="also simulate the LINEARISED system with the same noise and step "
        "(isolates nonlinearity from discretisation and estimation), run a "
        "zero-noise simulation to measure the deterministic floor, and "
        "record the fixed-point residual",
    )
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def welch_csd(eeg: np.ndarray, fs: float, win: int) -> tuple[np.ndarray, np.ndarray]:
    """Welch cross-spectrum [F, C, C] with Hann windows and 50% overlap."""
    t, c = eeg.shape
    step = win // 2
    taper = np.hanning(win)
    acc = np.zeros((win // 2 + 1, c, c), dtype=complex)
    n = 0
    for s in range(0, t - win + 1, step):
        seg = eeg[s : s + win] - eeg[s : s + win].mean(axis=0)
        spec = np.fft.rfft(seg * taper[:, None], axis=0)
        acc += spec[:, :, None] * np.conj(spec[:, None, :])
        n += 1
    return np.fft.rfftfreq(win, 1.0 / fs), acc / n


def shape_stats(s: np.ndarray, freqs: np.ndarray) -> dict[str, Any]:
    auto = np.real(np.diagonal(s, axis1=1, axis2=2))
    coh = np.abs(s) ** 2 / (auto[:, :, None] * auto[:, None, :])
    m = (freqs >= 2) & (freqs <= 39)
    ex = [-np.polyfit(np.log(freqs[m]), np.log(auto[m, k]), 1)[0] for k in range(auto.shape[1])]
    return {"auto_norm": auto / auto.mean(), "coh": coh, "exponent": float(np.median(ex))}


def run_seed(seed: int, args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from cmc_inverse.cmc.node_torch import _IDX_EG
    from cmc_inverse.evaluation.stationary_csd import N_STATE, StationaryCSD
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
    from cmc_inverse.scripts import run_admissible_population as pop

    pop.SELF_GAIN = float(args.self_gain)
    op = probe._operating_point(pargs, seed)
    freqs = np.arange(1.0, 40.0)
    model = StationaryCSD(op, freqs)
    theta = np.asarray(op["theta_raw"], dtype=np.float64).reshape(-1)
    x_star = model.fixed_point(theta, probe._resting_mean_state(op, pargs))
    r = model.r
    th = torch.as_tensor(theta)
    u0 = torch.zeros(r, dtype=torch.float64)
    xt = torch.as_tensor(x_star)
    a = torch.func.jacrev(model.f, argnums=0)(xt, u0, th).numpy()
    b = torch.func.jacrev(model.f, argnums=1)(xt, u0, th).numpy()
    c = model.C.real.numpy()

    # Linear-model stationary covariance for unit white input (two-sided density 1):
    # A P + P A' + B B' = 0. Used to express the noise amplitude as a membrane-potential SD.
    from scipy.linalg import solve_continuous_lyapunov

    p_cov = solve_continuous_lyapunov(a, -b @ b.T)
    v_eg = [i * N_STATE + int(_IDX_EG) for i in range(r)]
    sd_unit = float(np.sqrt(np.mean(np.diag(p_cov)[v_eg])))

    # prediction for white input (shape only)
    s_pred = []
    for fhz in freqs:
        w = 2 * np.pi * fhz / 1000.0
        h = c @ np.linalg.solve(1j * w * np.eye(model.n) - a, b)
        s_pred.append(h @ h.conj().T)
    pred = shape_stats(np.asarray(s_pred), freqs)

    sub = int(round(1.0 / float(args.dt_ms)))
    if sub < 1 or abs(sub * float(args.dt_ms) - 1.0) > 1e-9:
        raise ValueError("--dt-ms must divide 1 ms")
    dt = 1.0 / sub
    n_out = int(args.duration_s * 1000) + int(args.burn_ms)  # samples at 1 kHz
    burn = int(args.burn_ms)
    iu = np.triu_indices(model.n_ch, 1)
    fw = np.fft.rfftfreq(int(args.welch_ms), 1e-3)
    keep = (fw >= 1) & (fw < 40)
    # the prediction must sit on the Welch grid when --welch-ms != 1000
    if not np.allclose(fw[keep], freqs) or len(fw[keep]) != len(freqs):
        s_pred = []
        for fhz in fw[keep]:
            w = 2 * np.pi * fhz / 1000.0
            h = c @ np.linalg.solve(1j * w * np.eye(model.n) - a, b)
            s_pred.append(h @ h.conj().T)
        pred = shape_stats(np.asarray(s_pred), fw[keep])

    def simulate(q: float, rng: np.random.Generator, linear: bool) -> np.ndarray:
        """Euler-Maruyama at step dt, kept every 1 ms. Increment variance q*dt per input."""
        eeg = np.empty((n_out, model.n_ch))
        sd = np.sqrt(q / dt) if q > 0 else 0.0  # input samples N(0, q/dt)
        if linear:
            xl = np.zeros(model.n)
            for k in range(n_out):
                for _ in range(sub):
                    u = rng.normal(0.0, sd, size=r) if sd else np.zeros(r)
                    xl = xl + dt * (a @ xl + b @ u)
                eeg[k] = c @ xl
            return eeg
        x = xt.clone()
        zero = torch.zeros(r, dtype=torch.float64)
        with torch.no_grad():
            cm = torch.as_tensor(c)
            for k in range(n_out):
                for _ in range(sub):
                    u = torch.as_tensor(rng.normal(0.0, sd, size=r)) if sd else zero
                    x = x + dt * model.f(x, u, th)
                eeg[k] = (cm @ x).numpy()
        return eeg

    def compare(eeg: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        _, s_sim = welch_csd(eeg[burn:], 1000.0, int(args.welch_ms))
        sim = shape_stats(s_sim[keep], fw[keep])
        ratio = sim["auto_norm"] / pred["auto_norm"]
        dcoh = np.abs(sim["coh"][:, iu[0], iu[1]] - pred["coh"][:, iu[0], iu[1]])
        stats = {
            "auto_ratio_median": float(np.median(ratio)),
            "auto_ratio_q05": float(np.quantile(ratio, 0.05)),
            "auto_ratio_q95": float(np.quantile(ratio, 0.95)),
            "coherence_abs_diff_median": float(np.median(dcoh)),
            "coherence_abs_diff_q95": float(np.quantile(dcoh, 0.95)),
            "exponent_sim": sim["exponent"],
            "exponent_pred": pred["exponent"],
        }
        return stats, np.real(np.diagonal(s_sim[keep], axis1=1, axis2=2))

    out: dict[str, Any] = {
        "seed": seed,
        "sd_per_unit_density_mv": sd_unit,
        "dt_ms": dt,
        "welch_ms": int(args.welch_ms),
        "duration_s": args.duration_s,
    }
    floor_auto = None
    if args.diagnostics:
        with torch.no_grad():
            out["fixed_point_residual_inf"] = float(model.f(xt, u0, th).abs().max())
        out["eig_max_real_per_ms"] = float(np.max(np.linalg.eigvals(a).real))
        out["eig_max_abs_per_ms"] = float(np.max(np.abs(np.linalg.eigvals(a))))
        det = simulate(0.0, np.random.default_rng(0), linear=False)
        dev = det[burn:] - det[burn:].mean(axis=0)
        out["deterministic_eeg_sd"] = float(dev.std())
        _, s_det = welch_csd(det[burn:], 1000.0, int(args.welch_ms))
        floor_auto = np.real(np.diagonal(s_det[keep], axis1=1, axis2=2))
        print(
            f"seed {seed}  |f(x*)|max {out['fixed_point_residual_inf']:.2e}  "
            f"max Re(eig) {out['eig_max_real_per_ms']:.3e}/ms  max |eig| "
            f"{out['eig_max_abs_per_ms']:.3f}/ms  zero-noise EEG SD "
            f"{out['deterministic_eeg_sd']:.2e}",
            flush=True,
        )

    rows = []
    for target in [float(v) for v in str(args.target_sd_mv).split(",")]:
        q = (target / sd_unit) ** 2  # two-sided density of each input
        seed_rng = seed * 1000 + int(target * 100)
        eeg = simulate(q, np.random.default_rng(seed_rng), linear=False)
        if not np.all(np.isfinite(eeg)):
            rows.append({"target_sd_mv": target, "diverged": True})
            continue
        stats, sim_auto = compare(eeg)
        row: dict[str, Any] = {"target_sd_mv": target, "diverged": False, **stats}
        msg = ""
        if args.diagnostics:
            lin, _ = compare(simulate(q, np.random.default_rng(seed_rng), linear=True))
            row["linear_sim"] = lin
            fr = floor_auto / sim_auto
            row["floor_over_sim_median"] = float(np.median(fr))
            row["floor_over_sim_max"] = float(np.max(fr))
            msg = (
                f"\n    linear sim: auto ratio median {lin['auto_ratio_median']:.3f} "
                f"[{lin['auto_ratio_q05']:.3f}, {lin['auto_ratio_q95']:.3f}]  exponent "
                f"{lin['exponent_sim']:.2f}   zero-noise floor / sim power: median "
                f"{row['floor_over_sim_median']:.1e}, max {row['floor_over_sim_max']:.1e}"
            )
        rows.append(row)
        print(
            f"seed {seed}  sd {target:4.1f} mV  dt {dt:g} ms  T {args.duration_s:g} s  "
            f"auto ratio median {row['auto_ratio_median']:.3f} [{row['auto_ratio_q05']:.3f}, "
            f"{row['auto_ratio_q95']:.3f}]  |dcoh| median "
            f"{row['coherence_abs_diff_median']:.3f}  exponent sim "
            f"{row['exponent_sim']:.2f} pred {row['exponent_pred']:.2f}{msg}",
            flush=True,
        )
    out["rows"] = rows
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))
    for s in [int(v) for v in str(args.seeds).split(",")]:
        path = args.out / f"seed_{s:04d}.json"
        if path.exists():
            continue
        path.write_text(json.dumps(run_seed(s, args), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
