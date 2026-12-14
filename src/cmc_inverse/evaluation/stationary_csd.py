"""Stationary cross-spectrum of the linearised CMC model, as in spectral DCM.

The paper's original observable is the Fourier transform of one noise-free 1-s
trajectory, whose cross-spectrum has coherence exactly one. This module predicts
instead the long-run cross-spectrum of the model driven by noise, linearised at its
fixed point:

    S(f) = g * H(w) diag(Gu(f)) H(w)^H + Gn(f) 1 1' + diag(Gs(f)),
    H(w) = C (i w I - A)^-1 B,            w = 2 pi f / 1000   (rad/ms)

with A = df/dx at the fixed point, B = df/du for noise u entering the granular
excitatory (spiny stellate) population of each source, and C = d(EEG)/dx. The noise
spectra follow SPM (``spm_csd_mtf_gu.m``):

    Gu_i(f) = exp(a1_i) f^-exp(a2_i)                   per source
    Gn(f)   = exp(b1 - 2) f^-exp(b2)                    common, every entry
    Gs_c(f) = exp(c1_c - 2) f^-exp(c2)                  specific, diagonal, shared exponent

``g = exp(log_gain)`` is a single free scale on the neural part; it absorbs the
units of the lead field and the data, which the literature leaves unresolved. Every
choice and its source is in ``STATIONARY_CSD_DESIGN_20261120.md``.

The simulator's time unit is the millisecond, so A is per ms and w must be in
rad/ms. Using rad/s puts every frequency 1000x too high and gives a spurious
power-law exponent of exactly 4 + beta (the bug fixed in
``run_stationary_csd_probe.py`` on 2026-11-20).

Gradients with respect to the 152 CMC parameters pass through the fixed point by
the implicit function theorem: x* is found by a root-finder outside the graph, then
one Newton step ``x = x* - A0^-1 f(x*, theta)`` with A0 held constant attaches it to
the graph with the correct first derivative dx*/dtheta = -A^-1 df/dtheta.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

N_POPS = 6
N_STATE = 12  # v_0..v_5, u_0..u_5 per source


@dataclass(frozen=True)
class NoiseLayout:
    """Positions of the noise parameters in the extra parameter vector."""

    n_sources: int
    n_channels: int

    @property
    def size(self) -> int:
        # a: 2 per source, b: 2, c: one amplitude per channel + one shared exponent, gain: 1
        return 2 * self.n_sources + 2 + self.n_channels + 1 + 1

    def split(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        r, c = self.n_sources, self.n_channels
        return {
            "a1": z[0:r],
            "a2": z[r : 2 * r],
            "b1": z[2 * r],
            "b2": z[2 * r + 1],
            "c1": z[2 * r + 2 : 2 * r + 2 + c],
            "c2": z[2 * r + 2 + c],
            "log_gain": z[2 * r + 3 + c],
        }

    def prior(self, gain_var: float = 16.0) -> tuple[np.ndarray, np.ndarray]:
        """Prior mean and SD: SPM's N(0, 1/128) on a, b, c; a broad prior on the gain."""
        mean = np.zeros(self.size)
        sd = np.full(self.size, np.sqrt(1.0 / 128.0))
        sd[-1] = np.sqrt(gain_var)
        return mean, sd


def make_drift(op: dict[str, Any]) -> Callable[..., torch.Tensor]:
    """dx/dt = f(x, u, theta_raw) for the whole network, differentiable in all three.

    Mirrors ``CMCSimulator.forward``'s input assembly (background drive on its own
    population, feedforward E_s -> E_g, feedback E_d -> E_s between sources) exactly
    as ``run_stationary_csd_probe._drift_fn`` does, with theta as an argument.
    """

    from cmc_inverse.cmc.node_torch import (
        _IDX_ED,
        _IDX_EG,
        _IDX_ES,
        cmc_derivatives,
        constrain_params,
        sigmoid_cmc,
    )

    sim, s = op["model"].simulator, op["sample"]
    r = int(op["n_regions"])
    g_ff = s.g_ff.to(torch.float64)
    g_fb = s.g_fb.to(torch.float64)
    drive_pop = int(sim.background_drive_pop)
    drive = float(sim.background_drive)

    def f(x_flat: torch.Tensor, u_src: torch.Tensor, theta_flat: torch.Tensor) -> torch.Tensor:
        params = constrain_params(theta_flat.reshape(r, -1))
        state = x_flat.reshape(r, N_STATE)
        rate = sigmoid_cmc(state[:, :N_POPS])
        cols = []
        for p in range(N_POPS):
            col = torch.zeros(r, dtype=x_flat.dtype)
            if p == drive_pop and drive != 0.0:
                col = col + drive
            if p == _IDX_EG:
                col = col + g_ff @ rate[:, _IDX_ES] + u_src
            if p == _IDX_ES:
                col = col + g_fb @ rate[:, _IDX_ED]
            cols.append(col)
        ext = torch.stack(cols, dim=1)
        out: torch.Tensor = cmc_derivatives(state, ext, params, cortical_mask=None)
        return out.reshape(-1)

    return f


class StationaryCSD:
    """Predict the stationary cross-spectrum at given CMC and noise parameters."""

    def __init__(self, op: dict[str, Any], freqs_hz: np.ndarray) -> None:
        self.op = op
        self.r = int(op["n_regions"])
        self.n = self.r * N_STATE
        self.f = make_drift(op)
        self.freqs = np.asarray(freqs_hz, dtype=np.float64)
        self.w = torch.as_tensor(2.0 * np.pi * self.freqs / 1000.0, dtype=torch.float64)
        x0 = torch.zeros(self.n, dtype=torch.float64)
        obs = op["model"].forward_model

        def observe(x: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = obs.observe(x.reshape(1, 1, self.r, N_STATE)).reshape(-1)
            return out

        c0 = torch.func.jacrev(observe)(x0)
        c1 = torch.func.jacrev(observe)(x0 + 1.0)
        if not torch.allclose(c0, c1, rtol=1e-10, atol=1e-14):
            raise ValueError("the EEG map is not linear in the state; C would depend on x*")
        self.C = c0.to(torch.complex128)
        self.n_ch = int(self.C.shape[0])
        self.iu = np.triu_indices(self.n_ch, 0)
        self.noise = NoiseLayout(self.r, self.n_ch)
        self._x_warm: np.ndarray | None = None

    # ---------------------------------------------------------------- fixed point
    def fixed_point(self, theta_flat: np.ndarray, x_guess: np.ndarray | None = None) -> np.ndarray:
        from scipy.optimize import root

        th = torch.as_tensor(theta_flat, dtype=torch.float64)
        u0 = torch.zeros(self.r, dtype=torch.float64)

        def fn(x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return self.f(torch.as_tensor(x), u0, th).numpy()

        def jac(x: np.ndarray) -> np.ndarray:
            return torch.func.jacrev(self.f, argnums=0)(torch.as_tensor(x), u0, th).numpy()

        guess = (
            x_guess
            if x_guess is not None
            else (self._x_warm if self._x_warm is not None else np.zeros(self.n))
        )
        sol = root(fn, guess, jac=jac, method="hybr", tol=1e-13)
        x = np.asarray(sol.x, dtype=np.float64)
        resid = float(np.linalg.norm(fn(x))) / (float(np.linalg.norm(x)) + 1.0)
        # Judge by the residual, not by scipy's flag: hybr reports failure when it stops
        # improving, even at a residual of 1e-19 (seeds 160, 175, 200 on 2026-11-20).
        if resid > 1e-9:
            raise RuntimeError(
                f"fixed point not found: {sol.message} (relative residual {resid:.2e})"
            )
        self._x_warm = x
        # The linearisation describes the model only near a stable fixed point.
        self.last_abscissa = float(np.linalg.eigvals(jac(x)).real.max())
        return x

    # ---------------------------------------------------------------- prediction
    def _csd(
        self, x_star: torch.Tensor, a0_inv: torch.Tensor, theta: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        """Complex S(f) as [F, C, C], differentiable in theta and z."""
        u0 = torch.zeros(self.r, dtype=torch.float64)
        x = x_star - a0_inv @ self.f(x_star, u0, theta)  # one Newton step
        A = torch.func.jacrev(self.f, argnums=0)(x, u0, theta)  # [n, n]
        B = torch.func.jacrev(self.f, argnums=1)(x, u0, theta)  # [n, r]
        p = self.noise.split(z)
        fz = torch.as_tensor(self.freqs, dtype=torch.float64)
        gu = torch.exp(p["a1"])[None, :] * fz[:, None] ** (-torch.exp(p["a2"]))[None, :]
        gn = torch.exp(p["b1"] - 2.0) * fz ** (-torch.exp(p["b2"]))
        gs = torch.exp(p["c1"] - 2.0)[None, :] * fz[:, None] ** (-torch.exp(p["c2"]))
        eye = torch.eye(self.n, dtype=torch.complex128)
        Ac, Bc = A.to(torch.complex128), B.to(torch.complex128)
        out = []
        for k in range(self.freqs.size):
            tf = torch.linalg.solve(1j * self.w[k] * eye - Ac, Bc)  # [n, r]
            h = self.C @ tf  # [C, r]
            s_neural = (h * gu[k].to(torch.complex128)[None, :]) @ h.conj().T
            s = torch.exp(p["log_gain"]) * s_neural
            s = s + gn[k] + torch.diag(gs[k]).to(torch.complex128)
            out.append(s)
        return torch.stack(out)

    def vector(self, s: torch.Tensor) -> torch.Tensor:
        """Upper triangle incl. diagonal, frequency-major, real block then imaginary block,
        the layout of ``run_hbn_fits.subject_cross_spectrum``."""
        pairs = s[:, self.iu[0], self.iu[1]]  # [F, pairs]
        return torch.cat([pairs.real.reshape(-1), pairs.imag.reshape(-1)])

    def predict(self, theta_flat: np.ndarray, z: np.ndarray) -> np.ndarray:
        x = self.fixed_point(theta_flat)
        xt = torch.as_tensor(x)
        th = torch.as_tensor(theta_flat, dtype=torch.float64)
        with torch.no_grad():
            u0 = torch.zeros(self.r, dtype=torch.float64)
            a0 = torch.func.jacrev(self.f, argnums=0)(xt, u0, th)
            s = self._csd(xt, torch.linalg.inv(a0), th, torch.as_tensor(z, dtype=torch.float64))
        return self.vector(s).numpy()

    def predict_and_jacobian(
        self, theta_flat: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Prediction and its Jacobian with respect to [theta (152), z (noise)]."""
        x = self.fixed_point(theta_flat)
        xt = torch.as_tensor(x)
        th0 = torch.as_tensor(theta_flat, dtype=torch.float64)
        u0 = torch.zeros(self.r, dtype=torch.float64)
        a0 = torch.func.jacrev(self.f, argnums=0)(xt, u0, th0)
        a0_inv = torch.linalg.inv(a0).detach()
        p_theta = th0.numel()

        def fn(params: torch.Tensor) -> torch.Tensor:
            return self.vector(self._csd(xt, a0_inv, params[:p_theta], params[p_theta:]))

        params = torch.cat([th0, torch.as_tensor(z, dtype=torch.float64)])
        y = fn(params).detach().numpy()
        jac = torch.func.jacfwd(fn)(params).detach().numpy()
        return y, jac

    def spectral_stats(self, s: np.ndarray) -> dict[str, float]:
        """Coherence and aperiodic exponent of a complex [F, C, C] spectrum."""
        auto = np.real(np.diagonal(s, axis1=1, axis2=2))
        coh = np.abs(s) ** 2 / np.maximum(auto[:, :, None] * auto[:, None, :], 1e-300)
        iu = np.triu_indices(self.n_ch, 1)
        m = (self.freqs >= 2.0) & (self.freqs <= 40.0)
        ex = [
            -np.polyfit(np.log(self.freqs[m]), np.log(auto[m, c]), 1)[0] for c in range(self.n_ch)
        ]
        return {
            "coherence_median": float(np.median(coh[:, iu[0], iu[1]])),
            "exponent_median": float(np.median(ex)),
            "exponent_min": float(np.min(ex)),
            "exponent_max": float(np.max(ex)),
        }
