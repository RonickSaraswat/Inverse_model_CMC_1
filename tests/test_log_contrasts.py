"""Tests for the log-coordinate E/I estimands (revision phase B1-B4).

These are deliberately adversarial. The co-author review found that the previous
estimands were wrong because their grouping was asserted from population *labels*
rather than derived from the model's signed connectivity, and because nobody
checked that a "difference" was the right scale form. The tests below therefore:

* re-derive the coupling groups from ``node_torch._build_W`` itself, so that a
  change to the connectivity breaks the test rather than silently invalidating
  the paper;
* validate every analytic gradient against central finite differences of the
  actual scalar functional;
* verify numerically that the contraction ``kappa`` is invariant under the
  raw -> log change of variables, which is the claim the whole log re-run rests on.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cmc_inverse.cmc.node_torch import (
    N_PARAMS,
    PARAM_BOUNDS,
    _build_W,
    constrain_params,
)
from cmc_inverse.evaluation.log_contrasts import (
    EI_ESTIMANDS,
    IDENTITY_AXES,
    PARAM_SLOT,
    LogGroupTerm,
    LogLinearFunctional,
    Stage0Record,
    assert_log_sum_equals_mean_log_gradient,
    finite_difference_gradient,
    kappa_congruence_invariance_residual,
    log_metric_jacobian_diag,
    physical_metric_jacobian_diag,
    physical_values_flat,
    plane_stiff_direction,
    resolve_functional,
    restricted_fisher,
)
from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag

# Population indices in node_torch: 0 E_s, 1 I_s, 2 E_g, 3 I_g, 4 E_d, 5 I_d.
_EXCITATORY_POPS = {0, 2, 4}
_PYRAMIDAL_POPS = {0, 4}


def _theta_raw(n_regions: int = 4, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(scale=0.7, size=(n_regions, N_PARAMS))


_N_GAINS = 15  # 9 between-population projections + 6 self-connections


def _gain_name(gain_index: int) -> str:
    """Map a ``_build_W`` gain index onto its PARAM_SLOT alias."""

    return f"g{gain_index}" if gain_index < 9 else f"s{gain_index - 9}"


def _raw_for_physical(param_name: str, physical_value: float) -> float:
    """Invert the sigmoid-affine transform for one named parameter."""

    low, high = PARAM_BOUNDS[PARAM_SLOT[param_name]]
    if not low < physical_value < high:
        raise ValueError(f"{physical_value} outside {param_name} bounds [{low}, {high}]")
    u = (physical_value - low) / (high - low)
    return float(np.log(u / (1.0 - u)))


def _edge_of_gain(gain_index: int) -> tuple[int, int, float]:
    """Return ``(target_pop, source_pop, sign)`` for one gain, read from _build_W."""

    gains = torch.zeros(_N_GAINS, dtype=torch.float64)
    gains[gain_index] = 1.0
    w = _build_W(gains).numpy()
    nonzero = np.argwhere(np.abs(w) > 0.0)
    assert nonzero.shape[0] == 1, f"gain {gain_index} should set exactly one W entry"
    target, source = (int(x) for x in nonzero[0])
    return target, source, float(np.sign(w[target, source]))


def _ei_effect(gain_index: int) -> str:
    """Classify a gain's effect on E/I from the signed connectivity alone.

    The rule is the product of the edge's sign and its target's type:

        E->E  (+, excitatory target)  increase   two positives
        I->I  (-, inhibitory target)  increase   two negatives
        E->I  (+, inhibitory target)  decrease
        I->E  (-, excitatory target)  decrease

    An earlier version of this helper used the binary rule "increase iff the edge
    is excitatory and lands on an excitatory population", which silently
    classified I->I as E/I-decreasing. That is the same mistake the co-author
    identified in the pre-revision coupling contrast, so it is pinned here.
    """

    target, _source, sign = _edge_of_gain(gain_index)
    excitatory_target = target in _EXCITATORY_POPS
    return "increase" if (sign > 0.0) == excitatory_target else "decrease"


# --------------------------------------------------------------------------- #
# The construct check itself (C0.2): groups must follow the signed connectivity
# --------------------------------------------------------------------------- #


def test_gain_slot_map_matches_build_w_ordering() -> None:
    """PARAM_SLOT's g0..g8 / s0..s5 must line up with _build_W's gain indices."""

    for k in range(_N_GAINS):
        assert PARAM_SLOT[_gain_name(k)] == 4 + k


def test_self_connections_are_the_only_inhibitory_to_inhibitory_edges() -> None:
    """The I->I class exists only via the inhibitory populations' self-connections.

    This inverts the pre-extension test. The co-author's E/I sign taxonomy needs
    all four classes; before the self-connections were added, the model had no
    I->I edge at all and the taxonomy was incomplete.
    """

    inhibitory = {1, 3, 5}
    i_to_i = {
        _gain_name(k)
        for k in range(_N_GAINS)
        if _edge_of_gain(k)[0] in inhibitory and _edge_of_gain(k)[1] in inhibitory
    }
    assert i_to_i == {"s1", "s3", "s5"}
    # ... and every one of them is a self-connection, i.e. target == source.
    for name in i_to_i:
        target, source, sign = _edge_of_gain(PARAM_SLOT[name] - 4)
        assert target == source
        assert sign < 0.0, "self-connections must be inhibitory (SPM12 spm_fx_cmc.m)"


def test_every_self_connection_is_negative_and_on_the_diagonal() -> None:
    """All six self terms are universally inhibitory, per the CMC convention."""

    for pop in range(6):
        target, source, sign = _edge_of_gain(9 + pop)
        assert (target, source) == (pop, pop)
        assert sign < 0.0


def test_coupling_groups_are_derived_from_signed_connectivity() -> None:
    """The corrected coupling estimand must match a fresh derivation from W."""

    increasing = {_gain_name(k) for k in range(_N_GAINS) if _ei_effect(k) == "increase"}
    decreasing = {_gain_name(k) for k in range(_N_GAINS) if _ei_effect(k) == "decrease"}

    effect_grouped = EI_ESTIMANDS["log_coupling_ratio_effect_grouped"]
    numerator = set(effect_grouped.terms[0].params)
    denominator = set(effect_grouped.terms[1].params)

    # E->E recurrent excitation and I->I disinhibition both raise E/I.
    assert numerator == increasing == {"g1", "g2", "g6", "s1", "s3", "s5"}
    assert (
        denominator
        == decreasing
        == {
            "g0",
            "g3",
            "g4",
            "g5",
            "g7",
            "g8",
            "s0",
            "s2",
            "s4",
        }
    )
    assert numerator.isdisjoint(denominator)
    assert numerator | denominator == {_gain_name(k) for k in range(_N_GAINS)}


def test_pyramidal_coupling_group_keeps_only_pyramidal_targets() -> None:
    """C0.4: the pyramidal read must drop edges that do not land on E_s / E_d."""

    pyramidal_decreasing = {
        _gain_name(k)
        for k in range(_N_GAINS)
        if _ei_effect(k) == "decrease" and _edge_of_gain(k)[0] in _PYRAMIDAL_POPS
    }
    # s0 and s4 are the two pyramidal self-inhibition terms.
    assert pyramidal_decreasing == {"g0", "g7", "s0", "s4"}

    pyramidal = EI_ESTIMANDS["log_coupling_ratio_pyramidal"]
    assert set(pyramidal.terms[1].params) == pyramidal_decreasing
    # g4 and s2 land on the granular stellate population, so must NOT be here.
    assert "g4" not in pyramidal.terms[1].params
    assert "s2" not in pyramidal.terms[1].params


def test_self_inhibition_ratio_matches_the_dcm_literature_orientation() -> None:
    """log(g_ii/g_ee): E/I rises with interneuron self-inhibition, falls with pyramidal.

    Self-inhibition is inverse excitability, so the interneuron term (s1) carries
    the +1 weight and the pyramidal term (s0) the -1 weight.
    """

    ratio = EI_ESTIMANDS["log_self_inhibition_ratio"]
    positive = {p for t in ratio.terms if t.weight > 0 for p in t.params}
    negative = {p for t in ratio.terms if t.weight < 0 for p in t.params}
    assert positive == {"s1"}
    assert negative == {"s0"}
    assert _ei_effect(PARAM_SLOT["s1"] - 4) == "increase"
    assert _ei_effect(PARAM_SLOT["s0"] - 4) == "decrease"


def test_old_contrast_grouping_would_fail_the_construct_check() -> None:
    """The pre-revision grouping differenced two same-signed groups. Pin that."""

    e_to_i = ("g3", "g5", "g8")
    i_to_e = ("g0", "g4", "g7")
    for name in e_to_i + i_to_e:
        gain_index = PARAM_SLOT[name] - 4
        assert _ei_effect(gain_index) == "decrease", (
            f"{name} was expected to lower E/I; the old contrast opposed two "
            "groups that act in the same direction"
        )


def test_tau_ratio_is_flagged_as_not_an_ei_estimand() -> None:
    """tau_e/tau_i is demoted; nothing may treat it as an E/I quantity."""

    assert EI_ESTIMANDS["log_tau_ratio"].stage0.is_ei_estimand is False
    assert EI_ESTIMANDS["log_tau_common_mode"].stage0.is_ei_estimand is False
    for name in (
        "log_gain_ratio",
        "log_effective_drive_ratio",
        "log_coupling_ratio_effect_grouped",
        "log_coupling_ratio_pyramidal",
        "log_self_inhibition_ratio",
        "log_self_inhibition_ratio_all_layers",
    ):
        assert EI_ESTIMANDS[name].stage0.is_ei_estimand is True


def test_every_estimand_carries_a_complete_stage0_record() -> None:
    for name, func in {**EI_ESTIMANDS, **IDENTITY_AXES}.items():
        record = func.stage0
        assert isinstance(record, Stage0Record)
        for field_name in (
            "scale_form",
            "sign_derivation",
            "biophysical_referent",
            "reference_population",
        ):
            value = getattr(record, field_name)
            assert isinstance(value, str) and value.strip(), f"{name}.stage0.{field_name} is empty"


# --------------------------------------------------------------------------- #
# Gradient correctness
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted({**EI_ESTIMANDS, **IDENTITY_AXES}))
def test_raw_gradient_matches_central_finite_differences(name: str) -> None:
    theta = _theta_raw(n_regions=3, seed=11)
    func = resolve_functional(name)
    analytic = func.raw_gradient(theta)
    numeric = finite_difference_gradient(theta, func, step=1e-6)
    scale = max(float(np.max(np.abs(analytic))), 1e-12)
    assert np.max(np.abs(analytic - numeric)) / scale < 1e-5


def test_log_gradient_is_raw_gradient_over_the_log_jacobian() -> None:
    theta = _theta_raw(seed=5)
    jac = log_metric_jacobian_diag(theta)
    for func in EI_ESTIMANDS.values():
        np.testing.assert_allclose(
            func.log_gradient(theta), func.raw_gradient(theta) / jac, rtol=1e-12
        )


def test_log_metric_jacobian_is_physical_jacobian_over_phi() -> None:
    theta = _theta_raw(seed=7)
    np.testing.assert_allclose(
        log_metric_jacobian_diag(theta),
        physical_metric_jacobian_diag(theta) / physical_values_flat(theta),
        rtol=1e-12,
    )


def test_tangent_moves_every_region_log_by_the_same_amount() -> None:
    """The tangent is the contravariant partner used to build restricted Fishers."""

    theta = _theta_raw(n_regions=5, seed=13)
    func = resolve_functional("log_tau_e")
    tangent = func.tangent(theta).reshape(theta.shape)
    step = 1e-6
    phys_before = constrain_params(torch.as_tensor(theta, dtype=torch.float64)).numpy()
    phys_after = constrain_params(
        torch.as_tensor(theta + step * tangent, dtype=torch.float64)
    ).numpy()
    d_log = np.log(phys_after[:, 0]) - np.log(phys_before[:, 0])
    # every region's log tau_e advances by the same amount, to first order
    np.testing.assert_allclose(d_log, np.full_like(d_log, step), rtol=1e-4)
    # and no other parameter moves
    assert np.all(tangent[:, 1:] == 0.0)


def test_log_sum_equals_mean_log_gradient_only_when_group_values_agree() -> None:
    theta = _theta_raw(n_regions=2, seed=2)
    coupling = EI_ESTIMANDS["log_coupling_ratio_effect_grouped"]

    # Force each group to share one *physical* value, as it does at the anchor.
    # Setting equal raw values is not enough: the groups now mix parameters with
    # different bounds (g1/g2/g6 span [50,250], the self terms [5,100]), so equal
    # raw coordinates decode to unequal physical values.
    equal = theta.copy()
    for term, phys_value in zip(coupling.terms, (60.0, 40.0), strict=True):
        for name in term.params:
            equal[:, PARAM_SLOT[name]] = _raw_for_physical(name, phys_value)
    report = assert_log_sum_equals_mean_log_gradient(equal, coupling)
    assert report["agrees_within_atol"], report

    # With unequal members the two functionals genuinely differ.
    unequal = equal.copy()
    unequal[:, PARAM_SLOT["g1"]] += 1.5
    report_unequal = assert_log_sum_equals_mean_log_gradient(unequal, coupling)
    assert report_unequal["max_rel_gradient_difference"] > 1e-3


def test_overlapping_groups_are_rejected() -> None:
    with pytest.raises(ValueError, match="reuses parameter slot"):
        LogLinearFunctional(
            name="bad",
            terms=(LogGroupTerm(1.0, ("H_e",)), LogGroupTerm(-1.0, ("H_e",))),
            description="",
            stage0=Stage0Record("", "", "", "", False),
        )


def test_unknown_functional_name_lists_the_known_ones() -> None:
    with pytest.raises(ValueError, match="unknown log functional"):
        resolve_functional("log_definitely_not_a_real_estimand")


# --------------------------------------------------------------------------- #
# The invariance claim the whole log re-run rests on
# --------------------------------------------------------------------------- #


def test_kappa_is_invariant_under_the_raw_to_log_change_of_variables() -> None:
    """kappa cannot change between raw and log coordinates for a fixed functional.

    If this fails, the log re-run is not a reparameterisation and the paper's
    coordinate-trap argument would need rewriting.
    """

    n_regions = 3
    theta = _theta_raw(n_regions=n_regions, seed=17)
    p = n_regions * N_PARAMS
    rng = np.random.default_rng(0)
    # A deliberately rank-deficient Fisher matrix, as the real one is.
    jac = rng.normal(size=(p // 3, p))
    fim = jac.T @ jac
    prior = local_theta_prior_precision_diag(n_regions)
    jacobian = log_metric_jacobian_diag(theta)

    for func in EI_ESTIMANDS.values():
        report = kappa_congruence_invariance_residual(
            fim, prior, func.raw_gradient(theta), jacobian, rcond=1e-10
        )
        assert report["abs_difference"] < 1e-8, (func.name, report)


def test_kappa_is_scale_invariant_in_the_contrast() -> None:
    """kappa depends on the direction of c only, never its magnitude."""

    from cmc_inverse.evaluation.prior_collapse import (
        confounder_scaled_prior_precision,
        laplace_contrast_diagnostic,
    )

    n_regions = 2
    p = n_regions * N_PARAMS
    rng = np.random.default_rng(4)
    jac = rng.normal(size=(p // 2, p))
    fim = jac.T @ jac
    prior = local_theta_prior_precision_diag(n_regions)
    c = rng.normal(size=p)

    def kappa(vec: np.ndarray) -> float:
        return float(
            laplace_contrast_diagnostic(
                fim,
                confounder_scaled_prior_precision(prior, vec, scale=0.0),
                vec,
                rcond=1e-10,
            ).contraction_ratio
        )

    assert abs(kappa(c) - kappa(37.5 * c)) < 1e-10


# --------------------------------------------------------------------------- #
# B4: the restricted-plane diagnostic
# --------------------------------------------------------------------------- #


def test_tangents_are_dual_to_gradients_in_the_tau_plane() -> None:
    """``T' grad f`` must reproduce f's coefficient vector in plane coordinates.

    This is what makes the B4 diagnostic readable: with ``T = [t_e, t_i]`` built
    from tangents and the target entering as a gradient, the pairing is exact, so
    an eigenvector of ``T' F T`` really is a combination of the two log time
    constants and not an artefact of how the columns were normalised.
    """

    theta = _theta_raw(n_regions=4, seed=23)
    t_e = resolve_functional("log_tau_e").tangent(theta)
    t_i = resolve_functional("log_tau_i").tangent(theta)
    basis = np.stack([t_e, t_i], axis=1)

    expected = {
        "log_tau_e": (1.0, 0.0),
        "log_tau_i": (0.0, 1.0),
        "log_tau_ratio": (1.0, -1.0),
        "log_tau_common_mode": (1.0, 1.0),
    }
    for name, coefficients in expected.items():
        paired = basis.T @ resolve_functional(name).raw_gradient(theta)
        np.testing.assert_allclose(paired, np.asarray(coefficients), atol=1e-12)


@pytest.mark.parametrize(
    ("functional_name", "expected_landmark", "expected_angle_deg"),
    [
        ("log_tau_ratio", "ratio_(1,-1)", 135.0),
        ("log_tau_common_mode", "common_mode_(1,1)", 45.0),
        ("log_tau_i", "tau_i_only_(0,1)", 90.0),
        ("log_tau_e", "tau_e_only_(1,0)", 0.0),
    ],
)
def test_restricted_fisher_recovers_a_planted_stiff_direction(
    functional_name: str, expected_landmark: str, expected_angle_deg: float
) -> None:
    """Concentrating the full-space information along one functional's gradient
    must make that functional's direction the stiff eigenvector of the 2x2."""

    theta = _theta_raw(n_regions=4, seed=23)
    t_e = resolve_functional("log_tau_e").tangent(theta)
    t_i = resolve_functional("log_tau_i").tangent(theta)

    gradient = resolve_functional(functional_name).raw_gradient(theta)
    fim = np.outer(gradient, gradient) / float(gradient @ gradient)
    diag = plane_stiff_direction(restricted_fisher(fim, [t_e, t_i]))

    assert diag["nearest_landmark"] == expected_landmark
    assert diag["landmark_abs_cosines"][0]["abs_cosine"] > 1.0 - 1e-9
    assert abs(diag["stiff_angle_deg"] - expected_angle_deg) < 1e-6


def test_plane_stiff_direction_rejects_wrong_shapes() -> None:
    with pytest.raises(ValueError, match="expected a 2x2 matrix"):
        plane_stiff_direction(np.eye(3))


def test_restricted_fisher_requires_two_tangents() -> None:
    theta = _theta_raw(n_regions=2, seed=1)
    t_e = resolve_functional("log_tau_e").tangent(theta)
    with pytest.raises(ValueError, match="at least two tangent"):
        restricted_fisher(np.eye(theta.size), [t_e])


# --------------------------------------------------------------------------- #
# tau-plane on prior_normalised (invariant replacement for plane_stiff_direction)
# --------------------------------------------------------------------------- #


def test_plane_prior_normalised_direction_is_invariant_under_reparameterisation() -> None:
    """The property the F-only version does not have.

    Under theta = G phi the restricted pair (T'FT, T'PiT) is *identical*, so the
    generalized eigenvalues, the kappas and every landmark cosine must match to
    round-off for an arbitrary invertible G.
    """

    from cmc_inverse.evaluation.log_contrasts import plane_prior_normalised_direction

    rng = np.random.default_rng(20260815)
    fim = np.array([[4.0, 1.0], [1.0, 2.0]])
    prior = np.array([[3.0, 0.5], [0.5, 1.0]])

    base = plane_prior_normalised_direction(fim, prior)

    for _ in range(6):
        g = rng.standard_normal((2, 2))
        while abs(float(np.linalg.det(g))) < 1e-3:
            g = rng.standard_normal((2, 2))
        # Congruent transform of both, as a reparameterisation induces.
        moved = plane_prior_normalised_direction(g.T @ fim @ g, g.T @ prior @ g)
        np.testing.assert_allclose(
            moved["generalized_eigenvalues_descending"],
            base["generalized_eigenvalues_descending"],
            rtol=1e-10,
        )
        np.testing.assert_allclose(moved["kappa_descending"], base["kappa_descending"], rtol=1e-10)


def test_plane_stiff_direction_is_not_invariant() -> None:
    """The defect being repaired, pinned so it cannot be argued away."""

    from cmc_inverse.evaluation.log_contrasts import plane_stiff_direction

    fim = np.array([[4.0, 1.0], [1.0, 2.0]])
    g = np.array([[1.0, 0.0], [0.0, 10.0]])  # rescale one coordinate

    base = plane_stiff_direction(fim)
    moved = plane_stiff_direction(g.T @ fim @ g)

    assert base["nearest_landmark"] != moved["nearest_landmark"] or not np.isclose(
        float(base["eigenvalue_ratio"]), float(moved["eigenvalue_ratio"]), rtol=1e-6
    )


def test_plane_prior_normalised_kappa_matches_the_rayleigh_quotient() -> None:
    """kappa = 1/(1+lambda) with lambda the generalized Rayleigh quotient."""

    from cmc_inverse.evaluation.log_contrasts import plane_prior_normalised_direction

    fim = np.array([[9.0, 0.0], [0.0, 1.0]])
    prior = np.array([[1.0, 0.0], [0.0, 4.0]])

    out = plane_prior_normalised_direction(fim, prior)

    lam = out["generalized_eigenvalues_descending"]
    assert lam[0] == pytest.approx(9.0)  # 9/1
    assert lam[1] == pytest.approx(0.25)  # 1/4
    assert out["kappa_descending"][0] == pytest.approx(1.0 / 10.0)
    assert out["kappa_descending"][1] == pytest.approx(1.0 / 1.25)
    v = np.asarray(out["stiff_eigenvector"], dtype=float)
    quotient = float(v @ fim @ v) / float(v @ prior @ v)
    assert quotient == pytest.approx(lam[0])


def test_plane_prior_normalised_direction_rejects_a_singular_metric() -> None:
    from cmc_inverse.evaluation.log_contrasts import plane_prior_normalised_direction

    with pytest.raises(ValueError, match="positive definite"):
        plane_prior_normalised_direction(np.eye(2), np.array([[1.0, 0.0], [0.0, 0.0]]))


def test_plane_prior_normalised_landmark_cosines_use_the_prior_metric() -> None:
    """A Euclidean cosine would give a different answer under a skewed prior."""

    from cmc_inverse.evaluation.log_contrasts import plane_prior_normalised_direction

    fim = np.array([[5.0, 2.0], [2.0, 3.0]])
    prior = np.array([[1.0, 0.9], [0.9, 1.0]])  # strongly correlated metric

    out = plane_prior_normalised_direction(fim, prior)
    stiff = np.asarray(out["stiff_eigenvector"], dtype=float)
    cosines = {row["direction"]: row["abs_cosine"] for row in out["landmark_abs_cosines"]}

    for label, vec in (("tau_e_only_(1,0)", (1.0, 0.0)), ("ratio_(1,-1)", (1.0, -1.0))):
        v = np.asarray(vec)
        expected = abs(float(stiff @ prior @ v)) / float(
            np.sqrt((stiff @ prior @ stiff) * (v @ prior @ v))
        )
        assert cosines[label] == pytest.approx(expected)
        euclidean = abs(float(stiff @ v)) / float(np.linalg.norm(stiff) * np.linalg.norm(v))
        assert not np.isclose(cosines[label], euclidean, rtol=1e-6)
