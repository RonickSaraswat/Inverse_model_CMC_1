"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from numpy.typing import NDArray

import cmc_inverse.cmc.node as node_mod
import cmc_inverse.training.simulate as simulate_mod

CANONICAL_SELF_GAIN: float = 33.75
DEFAULT_MULTIPLIERS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
SNR_LABEL: float = 40.0
DEFAULT_DRIVE: float = 0.5  # peak-sigmoid-gain admissible point from the drive sweep

# Sigmoid constants, mirrored from cmc.populations so the diagnostic is explicit.
_R_MAX, _RHO, _V0 = 5e-3, 0.56, 6.0

# --- Declared before running. Do not edit after inspecting certificate output. ---
ADMISSIBLE_RATE_HZ: tuple[float, float] = (1.0, 10.0)
ADMISSIBLE_EXPONENT: tuple[float, float] = (0.5, 3.0)

# The gain vector layout: 9 between-population terms then 6 self-connections.
_N_CROSS_GAINS: int = 9


def _sigmoid(v: float) -> float:
    return float(_R_MAX / (1.0 + np.exp(-_RHO * (v - _V0))))


def _sigmoid_slope(v: float) -> float:
    s = _sigmoid(v)
    return float(_RHO * s * (1.0 - s / _R_MAX))


def _install_self_gain(value: float, original: Callable[[], NDArray[np.float64]]) -> None:
    """Override the canonical self-connection gain on every binding that reads it.

    ``training.simulate`` imported ``_default_gains`` by name, so it holds a
    separate binding from ``cmc.node``; patching only one would leave the
    simulator's per-region parameter draw at the unpatched value while the node's
    weight matrix used the patched one. Both are set here.
    """

    def patched() -> NDArray[np.float64]:
        gains = original().copy()
        gains[_N_CROSS_GAINS:] = value
        return gains

    node_mod._default_gains = patched
    simulate_mod._default_gains = patched  # type: ignore[attr-defined]


def _measure_operating_point(
    config: Path,
    seed: int,
    n_steps: int,
    slope_band: tuple[float, float],
    burn_in_frac: float,
) -> dict[str, Any]:
    """Firing, spectrum and stability at the current gain/drive. No Fisher here."""

    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    cfg = load_config(config)
    sim_cfg = replace(make_simulation_config(cfg), n_steps=n_steps, noise_std=0.0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sample = simulate_batch(sim_cfg, 1, rng)[0]

    trajectory = sample.trajectory.numpy()
    v_es_mean = float(trajectory[:, :, 0].mean())

    # Channel-averaged periodogram, matching run_proxy_vs_mechanism's convention.
    x = sample.eeg.numpy()
    x = x[int(burn_in_frac * x.shape[0]) :]
    x = x - x.mean(axis=0, keepdims=True)
    fs = 1000.0 / float(sim_cfg.dt)
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / fs)
    power = (np.abs(np.fft.rfft(x, axis=0)) ** 2).mean(axis=1)

    mask = (freqs >= slope_band[0]) & (freqs <= slope_band[1]) & (power > 0.0)
    n_fit_bins = int(mask.sum())
    if n_fit_bins >= 3:
        slope = float(np.polyfit(np.log10(freqs[mask]), np.log10(power[mask]), 1)[0])
        exponent = -slope  # PSD ~ 1/f^exponent
    else:
        exponent = float("nan")

    return {
        "mean_v_Es_mV": v_es_mean,
        "pyramidal_rate_hz": _sigmoid(v_es_mean) * 1000.0,
        "pyramidal_relative_gain": _sigmoid_slope(v_es_mean) / _sigmoid_slope(_V0),
        "aperiodic_exponent": exponent,
        "n_slope_fit_bins": n_fit_bins,
        "frequency_resolution_hz": float(freqs[1] - freqs[0]) if freqs.size > 1 else float("nan"),
        "state_clamped": bool(np.abs(trajectory).max() >= 499.0),
        "any_nan": bool(np.isnan(trajectory).any()),
    }


def _parse_band(text: str) -> tuple[float, float]:
    lo_text, _, hi_text = text.partition(",")
    lo, hi = float(lo_text), float(hi_text)
    if not 0.0 <= lo < hi:
        raise ValueError(f"invalid band {text!r}: need 0 <= lo < hi")
    return lo, hi
