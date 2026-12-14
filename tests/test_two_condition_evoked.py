"""Unit checks for the two-condition design helpers (no simulation)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cmc_inverse.cmc.node_torch import N_PARAMS, constrain_params
from cmc_inverse.evaluation.log_contrasts import PARAM_SLOT
from cmc_inverse.scripts import run_admissible_population as pop
from cmc_inverse.scripts.run_two_condition_evoked import (
    PRIMARY,
    apply_delta,
    delta_design,
    estimand_gradients,
)

R = 8


def _theta() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(0.0, 0.5, size=(R, N_PARAMS))


def test_apply_delta_zero_is_identity_and_multiplicative() -> None:
    th = _theta()
    d_np, labels = delta_design(R, PRIMARY)
    assert labels == ["s0@r1", "s0@r5", "s1@r1", "s1@r5"]
    d_map = torch.as_tensor(d_np, dtype=torch.float64)
    t = torch.as_tensor(th.reshape(-1), dtype=torch.float64)
    same = apply_delta(t, torch.zeros(4, dtype=torch.float64), d_map)
    assert torch.equal(same, t)  # exact, not a logit round trip
    delta = torch.tensor([0.1, -0.2, 0.05, 0.3], dtype=torch.float64)
    phys = constrain_params(t.reshape(R, N_PARAMS))
    dev = constrain_params(apply_delta(t, delta, d_map).reshape(R, N_PARAMS))
    ratio = (dev / phys).numpy()
    expect = np.ones((R, N_PARAMS))
    for k, (name, r) in enumerate([("s0", 1), ("s0", 5), ("s1", 1), ("s1", 5)]):
        expect[r, PARAM_SLOT[name]] = np.exp(float(delta[k]))
    np.testing.assert_allclose(ratio, expect, rtol=1e-12)


def test_self_inhibition_change_is_difference_of_deltas() -> None:
    th = _theta()
    d_np, labels = delta_design(R, PRIMARY)
    grads, values = estimand_gradients(th, np.full(4, 0.2), d_np, labels)
    g = grads["change[log_self_inhibition_ratio@r5]"]
    p = th.size
    # log(s1 e^d1 / (s0 e^d0)) - log(s1 / s0) = d1 - d0, exactly, at every theta
    np.testing.assert_allclose(g[p:], [0.0, -1.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(g[:p], 0.0, atol=1e-12)
    assert values["change[log_self_inhibition_ratio@r5]"] == pytest.approx(0.0, abs=1e-12)
    assert np.all(grads["log_gain_ratio"][p:] == 0.0)


def test_certificate_defaults_unchanged_by_extension() -> None:
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag

    rng = np.random.default_rng(1)
    th = _theta()
    j64 = rng.normal(size=(300, R * N_PARAMS)) * np.logspace(0, -8, R * N_PARAMS)
    jd = {
        "j64": j64,
        "j32": j64 * (1 + 1e-7 * rng.normal(size=j64.shape)),
        "theta_raw": th,
        "n_regions": R,
        "signal_std": 40.0,
        "effective_self_gain": 1.0,
        "clamped": False,
    }
    base = pop.certificate_from_jacobians(jd, 0.05)
    root = 1.0 / np.sqrt(local_theta_prior_precision_diag(R))
    grads = {n: f.raw_gradient(th) for n, f in EI_ESTIMANDS.items()}
    ext = pop.certificate_from_jacobians(jd, 0.05, root=root, gradients=grads, with_upper=True)
    for n, row in base["rows"].items():
        for k, v in row.items():
            assert ext["rows"][n][k] == v
        assert set(row) < set(ext["rows"][n])
        # ordering of the three target-only objects: lower <= as computed <= upper
        e = ext["rows"][n]
        assert e["kappa_target_only_bound"] <= e["kappa_target_only_as_computed"] + 1e-15
        assert e["kappa_target_only_as_computed"] <= e["kappa_target_only_upper"] + 1e-15
        assert e["kappa_full_prior_bound"] <= e["kappa_full_prior_upper"] + 1e-15
