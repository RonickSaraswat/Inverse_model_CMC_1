"""Helper functions shared by the analysis scripts (no command-line entry point)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

import cmc_inverse.cmc.delays_torch as delays_mod
import cmc_inverse.cmc.node_torch as node_torch_mod
import cmc_inverse.wholebrain.simulator as wholebrain_mod

# Grid chosen from a prior rate-only scan (no Fisher) at these same settings, so
# that the sweep brackets the quiescent, physiological and saturating regimes:
#
#   p=0.00 -> E_s 0.22 Hz, gain 0.169   quiescent (the standing operating point)
#   p=0.38 -> E_s 1.57 Hz, gain 0.862   physiological
#   p=0.50 -> E_s 2.99 Hz, gain 0.961   physiological, near-peak gain
#   p=0.60 -> E_s 3.87 Hz, gain 0.701   physiological
#   p=0.80 -> E_s 4.60 Hz, gain 0.296   saturating toward r_max
#   p=1.00 -> E_s 4.77 Hz, gain 0.178   saturated, upper sigmoid tail
#
# The drive needed is higher than the naive v = H*tau*p estimate because the six
# self-inhibition terms oppose it; the E_g steady state is
# v = H_e*tau_e*(p - s2*S(v) - g4*S(v_Ig)).
DEFAULT_DRIVES: tuple[float, ...] = (0.0, 0.38, 0.50, 0.60, 0.70, 0.80, 1.00)
SNR_LABEL: float = 40.0
POP_NAMES: tuple[str, ...] = ("E_s", "I_s", "E_g", "I_g", "E_d", "I_d")

# Sigmoid constants, mirrored from cmc.populations so the diagnostic is explicit.
_R_MAX, _RHO, _V0 = 5e-3, 0.56, 6.0

# Declared before running: mean E_s rate must land here to count as admissible.
#
# Note the model caps this by construction: r_max = 5 Hz, so the reachable part of
# the band is [1, 5) Hz and no drive can produce more. r_max is itself a modelling
# choice inherited from the existing simulator, not something this sweep varies.
# The relative sigmoid gain is reported alongside the rate because a circuit
# saturated in the *upper* tail is as unresponsive as one in the lower tail --
# gain falls back to 0.18 at p = 1.0 even though the rate is nominally admissible.
ADMISSIBLE_RATE_HZ: tuple[float, float] = (1.0, 10.0)


def _sigmoid(v: np.ndarray | float) -> np.ndarray | float:
    return _R_MAX / (1.0 + np.exp(-_RHO * (np.asarray(v) - _V0)))


def _sigmoid_slope(v: np.ndarray | float) -> np.ndarray | float:
    s = _sigmoid(v)
    return _RHO * s * (1.0 - np.asarray(s) / _R_MAX)


def set_background_drive(value: float) -> None:
    """Set the drive on every module that captured the default at import time.

    ``delays_torch`` and ``wholebrain.simulator`` bind the constant by value, so
    rebinding only ``node_torch`` would silently leave two of the three forward
    paths at zero. All three are set here and the value is recorded in the
    artefact manifest.
    """

    node_torch_mod.DEFAULT_BACKGROUND_DRIVE = float(value)
    delays_mod.DEFAULT_BACKGROUND_DRIVE = float(value)
    wholebrain_mod.DEFAULT_BACKGROUND_DRIVE = float(value)


def _operating_point(config: Path, seed: int, n_steps: int) -> dict[str, Any]:
    """Measure where the circuit actually sits, at the current drive."""

    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    cfg = load_config(config)
    sim_cfg = replace(make_simulation_config(cfg), n_steps=n_steps, noise_std=0.0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    sample = simulate_batch(sim_cfg, 1, rng)[0]
    v = sample.trajectory.numpy()[:, :, :6]  # [T, R, 6] membrane potentials

    per_pop = {}
    for k, name in enumerate(POP_NAMES):
        mean_v = float(v[:, :, k].mean())
        per_pop[name] = {
            "mean_v_mV": mean_v,
            "mean_rate_hz": float(_sigmoid(mean_v)) * 1000.0,
            "relative_sigmoid_gain": float(_sigmoid_slope(mean_v) / _sigmoid_slope(_V0)),
        }
    return {
        "per_population": per_pop,
        "pyramidal_rate_hz": per_pop["E_s"]["mean_rate_hz"],
        "pyramidal_relative_gain": per_pop["E_s"]["relative_sigmoid_gain"],
        "v_Es_max_mV": float(v[:, :, 0].max()),
        "state_clamped": bool(np.abs(sample.trajectory.numpy()).max() >= 499.0),
        "any_nan": bool(np.isnan(v).any()),
    }
