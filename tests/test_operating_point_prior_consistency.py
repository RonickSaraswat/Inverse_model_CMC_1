"""The parameter draw and the raw prior must describe the same distribution.

They are declared in two independent places -- ``cmc.node._default_gains`` feeds
the draw, ``node_torch.PARAM_SAMPLING`` feeds the prior moments -- and nothing
kept them in agreement until 2026-08-10. Patching the self-connection gain to the
anchor's 1.6875 left the prior asserting the canonical 33.75 with a standard
deviation of 0.05, putting every drawn ``s0..s5`` 167.5 sigma from its own prior
mean. These tests pin the invariant rather than the symptom.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
import torch

import cmc_inverse.cmc.node as node_mod
import cmc_inverse.cmc.node_torch as node_torch
import cmc_inverse.training.simulate as simulate_mod
from cmc_inverse.evaluation.fisher_information import theta_raw_from_physical
from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
from cmc_inverse.scripts.run_matched_jacobian import install_operating_point
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

_SELF_SLOTS = slice(13, 19)


@pytest.fixture
def restore_operating_point() -> Iterator[None]:
    """Snapshot and restore every global ``install_operating_point`` touches.

    Without this the mutation leaks into whatever test runs next, which is the
    same class of hazard as the defect under test.
    """

    sampling = list(node_torch.PARAM_SAMPLING)
    mean = node_torch.THETA_PRIOR_MEAN.detach().clone()
    std = node_torch.THETA_PRIOR_STD.detach().clone()
    log_std = node_torch.THETA_PRIOR_LOG_STD.detach().clone()
    node_gains = node_mod._default_gains
    simulate_gains = simulate_mod._default_gains
    drive = node_torch.DEFAULT_BACKGROUND_DRIVE
    try:
        yield
    finally:
        node_torch.PARAM_SAMPLING[:] = sampling
        with torch.no_grad():
            node_torch.THETA_PRIOR_MEAN.copy_(mean)
            node_torch.THETA_PRIOR_STD.copy_(std)
            node_torch.THETA_PRIOR_LOG_STD.copy_(log_std)
        node_mod._default_gains = node_gains
        simulate_mod._default_gains = simulate_gains
        node_torch.DEFAULT_BACKGROUND_DRIVE = drive


def test_drawn_parameters_sit_inside_their_own_prior_at_the_anchor(
    restore_operating_point: None,
) -> None:
    """The invariant that actually matters: |z| of the truth under the prior.

    A matched prior over a matched simulator has to place the drawn parameters
    within a few standard deviations of its own mean. Before the fix the six
    self-connections came out at |z| = 167.5.
    """

    install_operating_point(background_drive=0.5, self_gain=1.6875)

    cfg = load_config("cmc_inverse/configs/small_synthetic.yaml")
    sim_cfg = make_simulation_config(cfg)
    sim_cfg.n_steps = min(int(sim_cfg.n_steps), 24)
    rng = np.random.default_rng(11)
    torch.manual_seed(11)
    sample = simulate_batch(sim_cfg, n_samples=1, rng=rng)[0]

    theta_true = theta_raw_from_physical(sample.params.float()).detach().cpu().numpy()
    prior_mean = node_torch.THETA_PRIOR_MEAN.detach().cpu().numpy()
    prior_std = node_torch.THETA_PRIOR_STD.detach().cpu().numpy()
    z = (theta_true - prior_mean) / prior_std

    assert np.abs(z).max() < 5.0, (
        "drawn parameters lie outside their own prior; the draw and the prior "
        f"disagree. Worst |z| = {np.abs(z).max():.2f} at parameter index "
        f"{int(np.unravel_index(np.abs(z).argmax(), z.shape)[-1])}"
    )
    # The self-connections specifically: pinned, so they must land on the mean.
    np.testing.assert_allclose(z[:, _SELF_SLOTS], 0.0, atol=1e-4)


def test_install_operating_point_moves_the_prior_mean_to_the_drawn_value(
    restore_operating_point: None,
) -> None:
    before = node_torch.THETA_PRIOR_MEAN.detach().clone()

    installed = install_operating_point(background_drive=0.5, self_gain=1.6875)

    after = node_torch.THETA_PRIOR_MEAN.detach()
    expected = node_torch.raw_value_of_physical(13, 1.6875)
    assert installed["raw_prior_moments_refreshed"] is True
    assert installed["raw_prior_mean_self_connections"] == pytest.approx(expected)
    np.testing.assert_allclose(after[_SELF_SLOTS].cpu().numpy(), expected, rtol=0.0, atol=1e-5)
    # Everything the patch does not concern is untouched.
    torch.testing.assert_close(after[:13], before[:13])


def test_the_certificate_prior_precision_is_untouched_by_the_patch(
    restore_operating_point: None,
) -> None:
    """Scope check: the certificate reads the SD only, so it never saw this bug.

    The pinned parameters take the ``std_floor`` whatever value they are pinned
    at, so the precision is identical before and after. This is what licenses
    leaving every published kappa in place.
    """

    before = local_theta_prior_precision_diag(2).copy()

    install_operating_point(background_drive=0.5, self_gain=1.6875)

    np.testing.assert_array_equal(before, local_theta_prior_precision_diag(2))


def test_refresh_is_in_place_so_module_scope_importers_are_not_left_stale(
    restore_operating_point: None,
) -> None:
    """Rebinding would have left ``prior_collapse``'s import stale.

    ``evaluation.prior_collapse`` does ``from ... import THETA_PRIOR_LOG_STD`` at
    module scope. If the refresh rebound the attribute instead of mutating the
    tensor, that copy would keep the pre-patch values and reintroduce the defect
    one layer down.
    """

    from cmc_inverse.evaluation import prior_collapse

    assert prior_collapse.THETA_PRIOR_LOG_STD is node_torch.THETA_PRIOR_LOG_STD

    node_torch.set_param_sampling_interval(13, 1.6875, 1.6875)
    node_torch.refresh_raw_prior_moments()

    assert prior_collapse.THETA_PRIOR_LOG_STD is node_torch.THETA_PRIOR_LOG_STD
    torch.testing.assert_close(
        prior_collapse.THETA_PRIOR_LOG_STD, node_torch.THETA_PRIOR_STD.log()
    )


def test_set_param_sampling_interval_rejects_nonsense(
    restore_operating_point: None,
) -> None:
    with pytest.raises(ValueError, match="index must be in"):
        node_torch.set_param_sampling_interval(node_torch.N_PARAMS, 1.0, 1.0)
    with pytest.raises(ValueError, match="invalid sampling interval"):
        node_torch.set_param_sampling_interval(0, 6.0, 3.0)
    with pytest.raises(ValueError, match="invalid sampling interval"):
        node_torch.set_param_sampling_interval(0, float("nan"), 3.0)


def test_refresh_recovers_the_import_time_moments_when_sampling_is_restored(
    restore_operating_point: None,
) -> None:
    original = node_torch.THETA_PRIOR_MEAN.detach().clone()

    node_torch.set_param_sampling_interval(13, 1.6875, 1.6875)
    node_torch.refresh_raw_prior_moments()
    assert not torch.allclose(node_torch.THETA_PRIOR_MEAN, original)

    node_torch.set_param_sampling_interval(13, 33.75, 33.75)
    node_torch.refresh_raw_prior_moments()
    torch.testing.assert_close(node_torch.THETA_PRIOR_MEAN, original)
