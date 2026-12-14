"""kappa must be computed from the SVD of J, and truncation must not fabricate precision.

Two failures are being guarded against, both of which have already produced
wrong numbers in this project:

1. Forming ``J'J`` squares the condition number and destroys the small
   directions. The closed form must go through ``J``.
2. Discarding an unresolvable singular direction is *not* a neutral act. Setting
   its term to zero asserts infinite precision about a direction just declared
   unmeasurable, which drove a reported break-even SNR wrong by orders of
   magnitude. The three conventions must order correctly, and the reported one
   must be a genuine bound against a known ground truth.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.evaluation.spectral_kappa import (
    CONVENTIONS,
    JacobianSpectrum,
    floor_at_which_kappa_falls_below,
    identified_subspace,
    invariant_alignment,
    kappa_bracket,
    kappa_reference_dense,
    kappa_reference_pseudoinverse,
    kappa_under_truncation,
    project_contrast,
    spectral_contributions,
    spectrum_from_jacobian,
    sub_floor_share_of_g,
)


def _spectrum_from_parts(
    singular_values: np.ndarray, right_vectors_t: np.ndarray
) -> JacobianSpectrum:
    return JacobianSpectrum(
        singular_values=np.asarray(singular_values, dtype=np.float64),
        right_vectors_t=np.asarray(right_vectors_t, dtype=np.float64),
    )


def _orthonormal(n: int, seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))
    return np.asarray(q, dtype=np.float64)


def _jacobian_with_spectrum(singular_values: np.ndarray, seed: int) -> np.ndarray:
    """A real ``J`` whose singular values are exactly the ones requested."""

    sv = np.asarray(singular_values, dtype=np.float64)
    p = sv.size
    v = _orthonormal(p, seed)
    left = _orthonormal(2 * p, seed + 1)[:, :p]
    return np.asarray(left @ np.diag(sv) @ v.T, dtype=np.float64)


# --------------------------------------------------------------------------- #
# the closed form is the same object the production path computes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("sigma", [10.0, 1.0, 0.1, 0.01])
def test_closed_form_matches_a_dense_solve(sigma: float) -> None:
    """Sherman-Morrison against an explicit linear solve, no pseudo-inverse."""

    rng = np.random.default_rng(0)
    jac = rng.normal(size=(40, 12))
    prior = np.abs(rng.normal(size=12)) + 0.5
    c = rng.normal(size=12)

    spectrum = spectrum_from_jacobian(jac)
    got = kappa_under_truncation(
        spectrum,
        contrast=c,
        prior_precision_diag=prior,
        sigma=sigma,
        floor_ratio=0.0,
        convention="bounded",
    ).kappa
    want = kappa_reference_dense(jac.T @ jac / sigma**2, prior, c)
    assert got == pytest.approx(want, rel=1e-10)


@pytest.mark.parametrize("sigma", [10.0, 1.0, 0.1])
def test_closed_form_matches_the_production_contraction(sigma: float) -> None:
    """The module must reproduce the helper every published number was built on."""

    from cmc_inverse.scripts.run_eic_stage0 import contrast_scale0_contraction

    rng = np.random.default_rng(3)
    jac = rng.normal(size=(50, 9))
    prior = np.abs(rng.normal(size=9)) + 0.5
    c = rng.normal(size=9)

    got = kappa_under_truncation(
        spectrum_from_jacobian(jac),
        contrast=c,
        prior_precision_diag=prior,
        sigma=sigma,
        floor_ratio=0.0,
        convention="bounded",
    ).kappa
    want = contrast_scale0_contraction(jac.T @ jac / sigma**2, prior, c, rcond=1e-8)
    assert got == pytest.approx(want, rel=1e-8)


def test_kappa_is_scale_free_in_the_contrast() -> None:
    """kappa is a ratio of variances along c, so rescaling c must not move it."""

    rng = np.random.default_rng(11)
    jac = rng.normal(size=(30, 8))
    prior = np.abs(rng.normal(size=8)) + 0.5
    c = rng.normal(size=8)
    spectrum = spectrum_from_jacobian(jac)

    def kappa_of(vec: np.ndarray) -> float:
        return kappa_under_truncation(
            spectrum,
            contrast=vec,
            prior_precision_diag=prior,
            sigma=1.0,
            floor_ratio=0.0,
            convention="bounded",
        ).kappa

    assert kappa_of(c) == pytest.approx(kappa_of(37.0 * c), rel=1e-12)


# --------------------------------------------------------------------------- #
# the SVD route keeps what the Gram route destroys
# --------------------------------------------------------------------------- #


def test_gram_route_loses_small_directions_that_the_svd_keeps() -> None:
    """The reason this module exists, as an executable statement.

    A spectrum spanning 1e11. Squaring it spans 1e22, against a float64 eps of
    2.2e-16, so the Gram cannot represent the bottom of it at all. Measured
    here: the SVD recovers every singular value to better than 1e-6 relative,
    while the Gram returns exactly zero for the smallest and is 185 % wrong on
    the second smallest.
    """

    sv = np.array([1e6, 1e3, 1e0, 1e-3, 1e-5], dtype=np.float64)
    jac = _jacobian_with_spectrum(sv, seed=7)

    from_svd = spectrum_from_jacobian(jac).singular_values
    assert np.max(np.abs(from_svd - sv) / sv) < 1e-6

    from_gram = np.sqrt(np.clip(np.linalg.eigvalsh(jac.T @ jac), 0.0, None))[::-1]
    assert from_gram[-1] == 0.0
    assert abs(from_gram[-2] - sv[-2]) / sv[-2] > 1.0


# --------------------------------------------------------------------------- #
# a genuine null direction: kappa is exactly 1, and pinv says the opposite
# --------------------------------------------------------------------------- #


def test_a_null_target_has_kappa_exactly_one() -> None:
    """If c lies in the null space of F, the data says nothing and kappa = 1.

    Proof in the module docstring. Checked here against the dense solve, which
    is well posed because the rank-one target prior supplies the only curvature
    along c.
    """

    sv = np.array([5.0, 2.0, 1.0, 0.0], dtype=np.float64)
    v = _orthonormal(4, seed=5)
    spectrum = _spectrum_from_parts(sv, v.T)
    c = v[:, 3].copy()  # the null right-singular vector
    prior = np.array([2.0, 3.0, 1.5, 4.0])

    fisher = (v * sv**2) @ v.T
    assert kappa_reference_dense(fisher, prior, c) == pytest.approx(1.0, abs=1e-12)

    no_info = kappa_under_truncation(
        spectrum,
        contrast=c,
        prior_precision_diag=prior,
        sigma=1.0,
        floor_ratio=0.0,
        convention="no_information",
    )
    assert no_info.kappa == pytest.approx(1.0, abs=1e-12)


def test_the_pinv_convention_inverts_the_verdict_on_a_null_target() -> None:
    """Documents the trap: dropping the term claims perfect knowledge.

    The truth is kappa = 1 (the prior determines the estimand entirely). The
    pinv convention reports 0 (the data determines it entirely). This is not a
    small numerical difference; it is the opposite conclusion.
    """

    sv = np.array([5.0, 2.0, 1.0, 0.0], dtype=np.float64)
    v = _orthonormal(4, seed=5)
    spectrum = _spectrum_from_parts(sv, v.T)
    c = v[:, 3].copy()
    prior = np.array([2.0, 3.0, 1.5, 4.0])

    trap = kappa_under_truncation(
        spectrum,
        contrast=c,
        prior_precision_diag=prior,
        sigma=1.0,
        floor_ratio=0.0,
        convention="pinv",
    )
    assert trap.kappa == pytest.approx(0.0, abs=1e-12)
    assert kappa_reference_dense((v * sv**2) @ v.T, prior, c) == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------------------------------- #
# the property the eigen-direction positive control relies on
# --------------------------------------------------------------------------- #


def test_a_resolved_singular_direction_has_a_degenerate_bracket() -> None:
    """A leading singular direction is measured, not bounded.

    This is what makes the eigen-direction positive control meaningful. Taking
    ``c = v_i`` for a resolved ``i`` puts *all* of the contrast's energy on one
    retained direction, so nothing is dropped and the three conventions cannot
    disagree: the bracket collapses to a point. If a certificate reports an
    interval for such a direction, the machinery is broken.
    """

    sv = np.array([1e3, 1e2, 1e1, 1e-8], dtype=np.float64)
    jac = _jacobian_with_spectrum(sv, seed=41)
    spectrum = spectrum_from_jacobian(jac)
    prior = np.array([2.0, 0.5, 1.0, 3.0])
    floor_ratio = 1e-6

    leading = spectrum.right_vectors_t[0].copy()
    bracket = kappa_bracket(
        spectrum,
        contrast=leading,
        prior_precision_diag=prior,
        sigma=1.0,
        floor_ratio=floor_ratio,
    )
    assert bracket.dropped_prior_energy_fraction == pytest.approx(0.0, abs=1e-24)
    assert bracket.lower == pytest.approx(bracket.upper, rel=1e-12)
    assert bracket.lower == pytest.approx(bracket.pinv, rel=1e-12)
    # A well-determined direction is what a small kappa looks like.
    assert bracket.lower < 1e-3


def test_an_unresolved_singular_direction_opens_the_bracket_wide() -> None:
    """The same construction on a sub-floor direction spans the whole range."""

    sv = np.array([1e3, 1e2, 1e1, 1e-8], dtype=np.float64)
    jac = _jacobian_with_spectrum(sv, seed=41)
    spectrum = spectrum_from_jacobian(jac)
    prior = np.array([2.0, 0.5, 1.0, 3.0])

    trailing = spectrum.right_vectors_t[-1].copy()
    bracket = kappa_bracket(
        spectrum,
        contrast=trailing,
        prior_precision_diag=prior,
        sigma=1.0,
        floor_ratio=1e-6,
    )
    assert bracket.dropped_prior_energy_fraction == pytest.approx(1.0, rel=1e-12)
    assert bracket.pinv == pytest.approx(0.0, abs=1e-12)
    assert bracket.upper == pytest.approx(1.0, abs=1e-12)
    assert bracket.pinv < bracket.lower <= bracket.upper


# --------------------------------------------------------------------------- #
# the ordering, and the bound
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("floor_ratio", [1e-12, 1e-8, 1e-4, 1e-2, 0.5])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_conventions_order_pinv_below_bounded_below_no_information(
    floor_ratio: float, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    sv = np.sort(10.0 ** rng.uniform(-6.0, 6.0, size=10))[::-1]
    jac = _jacobian_with_spectrum(sv, seed=seed + 20)
    prior = np.abs(rng.normal(size=10)) + 0.5
    c = rng.normal(size=10)
    spectrum = spectrum_from_jacobian(jac)

    values = {
        name: kappa_under_truncation(
            spectrum,
            contrast=c,
            prior_precision_diag=prior,
            sigma=1.0,
            floor_ratio=floor_ratio,
            convention=name,
        ).kappa
        for name in CONVENTIONS
    }
    assert values["pinv"] <= values["bounded"] + 1e-12
    assert values["bounded"] <= values["no_information"] + 1e-12


def test_bounded_kappa_is_a_true_lower_bound_against_a_known_spectrum() -> None:
    """The claim that makes ``bounded`` the reportable number.

    Build a J whose small singular values are *known*, compute the exact kappa
    with all of them, then hide them behind a floor. The bounded convention must
    stay below the truth and the no-information convention above it, while the
    pinv convention is free to land anywhere -- and here lands far below.
    """

    sv = np.array([1e4, 1e2, 5.0, 1e-2, 3e-3], dtype=np.float64)
    jac = _jacobian_with_spectrum(sv, seed=13)
    rng = np.random.default_rng(4)
    prior = np.abs(rng.normal(size=5)) + 0.5
    c = rng.normal(size=5)
    spectrum = spectrum_from_jacobian(jac)

    truth = kappa_under_truncation(
        spectrum,
        contrast=c,
        prior_precision_diag=prior,
        sigma=1.0,
        floor_ratio=0.0,
        convention="bounded",
    ).kappa

    # A floor that hides the two smallest singular values.
    floor_ratio = 1e-2 / sv[0] * 1.5
    bracket = kappa_bracket(
        spectrum,
        contrast=c,
        prior_precision_diag=prior,
        sigma=1.0,
        floor_ratio=floor_ratio,
    )
    assert bracket.retained_rank == 3
    assert bracket.lower <= truth + 1e-12
    assert truth <= bracket.upper + 1e-12
    assert bracket.pinv <= bracket.lower + 1e-12


def test_all_conventions_agree_when_nothing_is_dropped() -> None:
    rng = np.random.default_rng(9)
    jac = rng.normal(size=(25, 6))
    prior = np.abs(rng.normal(size=6)) + 0.5
    c = rng.normal(size=6)
    spectrum = spectrum_from_jacobian(jac)

    values = [
        kappa_under_truncation(
            spectrum,
            contrast=c,
            prior_precision_diag=prior,
            sigma=1.0,
            floor_ratio=0.0,
            convention=name,
        ).kappa
        for name in CONVENTIONS
    ]
    assert values[0] == pytest.approx(values[1], rel=1e-12)
    assert values[1] == pytest.approx(values[2], rel=1e-12)


# --------------------------------------------------------------------------- #
# behaviour of the bound as the floor moves
# --------------------------------------------------------------------------- #


def test_bounded_kappa_is_monotone_non_increasing_in_the_floor() -> None:
    """Required for the bisection in ``floor_at_which_kappa_falls_below``."""

    sv = np.sort(10.0 ** np.linspace(-6.0, 6.0, 12))[::-1]
    jac = _jacobian_with_spectrum(sv, seed=31)
    rng = np.random.default_rng(2)
    prior = np.abs(rng.normal(size=12)) + 0.5
    c = rng.normal(size=12)
    spectrum = spectrum_from_jacobian(jac)

    floors = 10.0 ** np.linspace(-13.0, -0.5, 60)
    values = [
        kappa_under_truncation(
            spectrum,
            contrast=c,
            prior_precision_diag=prior,
            sigma=1.0,
            floor_ratio=float(f),
            convention="bounded",
        ).kappa
        for f in floors
    ]
    assert all(b <= a + 1e-12 for a, b in zip(values, values[1:]))


def test_bounded_kappa_is_continuous_across_a_singular_value() -> None:
    """At ``cut = s_i`` the retained and bounded forms of the term coincide."""

    sv = np.array([100.0, 10.0, 1.0, 0.1], dtype=np.float64)
    jac = _jacobian_with_spectrum(sv, seed=17)
    rng = np.random.default_rng(6)
    prior = np.abs(rng.normal(size=4)) + 0.5
    c = rng.normal(size=4)
    spectrum = spectrum_from_jacobian(jac)

    crossing = sv[2] / sv[0]

    def kappa_at(ratio: float) -> float:
        return kappa_under_truncation(
            spectrum,
            contrast=c,
            prior_precision_diag=prior,
            sigma=1.0,
            floor_ratio=ratio,
            convention="bounded",
        ).kappa

    below = kappa_at(crossing * (1.0 - 1e-9))
    at = kappa_at(crossing)
    above = kappa_at(crossing * (1.0 + 1e-9))
    assert at == pytest.approx(below, rel=1e-6)
    assert above == pytest.approx(at, rel=1e-6)


def test_floor_bisection_locates_the_crossing_and_reports_when_unreachable() -> None:
    sv = np.sort(10.0 ** np.linspace(-6.0, 6.0, 10))[::-1]
    jac = _jacobian_with_spectrum(sv, seed=23)
    rng = np.random.default_rng(8)
    prior = np.abs(rng.normal(size=10)) + 0.5
    c = rng.normal(size=10)
    spectrum = spectrum_from_jacobian(jac)

    kwargs = {
        "contrast": c,
        "prior_precision_diag": prior,
        "sigma": 1.0,
    }
    found = floor_at_which_kappa_falls_below(spectrum, target_kappa=0.5, **kwargs)
    assert found is not None
    at = kappa_under_truncation(spectrum, floor_ratio=found, convention="bounded", **kwargs).kappa
    assert at == pytest.approx(0.5, abs=5e-3)

    # A target the bound never reaches inside the bracket.
    assert (
        floor_at_which_kappa_falls_below(
            spectrum, target_kappa=1e-12, log10_floor_max=-8.0, **kwargs
        )
        is None
    )


# --------------------------------------------------------------------------- #
# the diagnostic that names the defect
# --------------------------------------------------------------------------- #


def test_contributions_identify_a_sub_floor_direction_as_dominating_g() -> None:
    """A tiny singular value with real overlap dominates g and flags itself."""

    sv = np.array([1e3, 1e2, 1e1, 1e-6], dtype=np.float64)
    jac = _jacobian_with_spectrum(sv, seed=29)
    spectrum = spectrum_from_jacobian(jac)
    prior = np.ones(4)
    c = spectrum.right_vectors_t.T @ np.array([1.0, 1.0, 1.0, 1.0])

    floor_ratio = 1e-6
    top = spectral_contributions(
        spectrum,
        contrast=c,
        prior_precision_diag=prior,
        sigma=1.0,
        floor_ratio=floor_ratio,
        top=1,
    )[0]
    assert top.singular_value == pytest.approx(sv[-1], rel=1e-6)
    assert top.below_floor is True
    assert top.share_of_g > 0.99

    share = sub_floor_share_of_g(
        spectrum,
        contrast=c,
        prior_precision_diag=prior,
        sigma=1.0,
        floor_ratio=floor_ratio,
    )
    assert share > 0.99


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #


def test_spectrum_rejects_malformed_input() -> None:
    with pytest.raises(ValueError, match="descending"):
        _spectrum_from_parts(np.array([1.0, 2.0]), np.eye(2))
    with pytest.raises(ValueError, match="non-negative"):
        _spectrum_from_parts(np.array([1.0, -1.0]), np.eye(2))
    with pytest.raises(ValueError, match=r"\[k, p\]"):
        _spectrum_from_parts(np.array([1.0, 0.5]), np.eye(3))
    with pytest.raises(ValueError, match="2-D"):
        spectrum_from_jacobian(np.ones(5))
    with pytest.raises(ValueError, match="non-finite"):
        spectrum_from_jacobian(np.array([[1.0, np.nan]]))


def test_target_validation_rejects_bad_arguments() -> None:
    spectrum = spectrum_from_jacobian(np.random.default_rng(1).normal(size=(10, 3)))
    good = {
        "contrast": np.array([1.0, 0.0, 0.0]),
        "prior_precision_diag": np.ones(3),
        "sigma": 1.0,
        "floor_ratio": 0.0,
        "convention": "bounded",
    }
    with pytest.raises(ValueError, match="sigma"):
        kappa_under_truncation(spectrum, **{**good, "sigma": 0.0})
    with pytest.raises(ValueError, match="floor_ratio"):
        kappa_under_truncation(spectrum, **{**good, "floor_ratio": -1.0})
    with pytest.raises(ValueError, match="contrast"):
        kappa_under_truncation(spectrum, **{**good, "contrast": np.zeros(3)})
    with pytest.raises(ValueError, match="prior precision"):
        kappa_under_truncation(spectrum, **{**good, "prior_precision_diag": np.zeros(3)})
    with pytest.raises(ValueError, match="convention"):
        kappa_under_truncation(spectrum, **{**good, "convention": "drop_it"})


# --------------------------------------------------------------------------- #
# the identified subspace and the certified projection
# --------------------------------------------------------------------------- #


def test_identified_subspace_selects_the_well_determined_directions() -> None:
    """Membership is by kappa lower bound, so it is the conservative choice."""

    sv = np.array([1e5, 1e4, 1e3, 1e0, 1e-4], dtype=np.float64)
    jac = _jacobian_with_spectrum(sv, seed=53)
    spectrum = spectrum_from_jacobian(jac)
    prior = np.ones(5)

    subspace = identified_subspace(
        spectrum,
        prior_precision_diag=prior,
        sigma=1.0,
        floor_ratio=1e-6,
        kappa_star=0.05,
    )
    assert subspace.dimension == int(np.count_nonzero(subspace.kappa_lower_bounds <= 0.05))
    assert subspace.dimension > 0
    # Admitted directions really are the ones with small kappa, and they are the
    # leading ones because kappa decreases with the singular value here.
    assert list(subspace.indices) == list(range(subspace.dimension))
    # Orthonormal columns.
    gram = subspace.basis.T @ subspace.basis
    assert np.allclose(gram, np.eye(subspace.dimension), atol=1e-12)


def test_a_stricter_kappa_star_gives_a_smaller_subspace() -> None:
    sv = 10.0 ** np.linspace(5.0, -3.0, 9)
    jac = _jacobian_with_spectrum(sv, seed=57)
    spectrum = spectrum_from_jacobian(jac)
    prior = np.ones(9)

    dims = [
        identified_subspace(
            spectrum,
            prior_precision_diag=prior,
            sigma=1.0,
            floor_ratio=1e-8,
            kappa_star=k,
        ).dimension
        for k in (0.5, 0.05, 0.005)
    ]
    assert dims[0] >= dims[1] >= dims[2]


def test_projection_splits_the_contrast_and_rho_is_the_cosine() -> None:
    """For an orthogonal projection ``cos(c, Pc) == rho`` exactly.

    This is why a low rho is damning rather than merely inconvenient: it *is*
    the angle between the named estimand and the certified projection that
    carries its label.
    """

    sv = 10.0 ** np.linspace(5.0, -3.0, 9)
    jac = _jacobian_with_spectrum(sv, seed=61)
    spectrum = spectrum_from_jacobian(jac)
    prior = np.ones(9)
    subspace = identified_subspace(
        spectrum, prior_precision_diag=prior, sigma=1.0, floor_ratio=1e-8, kappa_star=0.05
    )
    c = np.random.default_rng(12).normal(size=9)
    proj = project_contrast(subspace, c)

    assert np.allclose(proj.parallel + proj.orthogonal, c, atol=1e-12)
    assert abs(float(proj.parallel @ proj.orthogonal)) < 1e-10
    cosine = float(c @ proj.parallel) / (np.linalg.norm(c) * np.linalg.norm(proj.parallel))
    assert cosine == pytest.approx(proj.rho, rel=1e-10)
    assert 0.0 <= proj.rho <= 1.0


def test_a_contrast_inside_the_subspace_projects_to_itself() -> None:
    sv = 10.0 ** np.linspace(5.0, -3.0, 9)
    jac = _jacobian_with_spectrum(sv, seed=67)
    spectrum = spectrum_from_jacobian(jac)
    prior = np.ones(9)
    subspace = identified_subspace(
        spectrum, prior_precision_diag=prior, sigma=1.0, floor_ratio=1e-8, kappa_star=0.05
    )
    inside = subspace.basis @ np.array([1.0] + [0.0] * (subspace.dimension - 1))
    proj = project_contrast(subspace, inside)
    assert proj.rho == pytest.approx(1.0, rel=1e-12)
    assert np.linalg.norm(proj.orthogonal) < 1e-12


def test_projection_rejects_a_mismatched_contrast() -> None:
    spectrum = spectrum_from_jacobian(np.random.default_rng(1).normal(size=(20, 4)))
    subspace = identified_subspace(
        spectrum, prior_precision_diag=np.ones(4), sigma=1.0, floor_ratio=0.0, kappa_star=0.5
    )
    with pytest.raises(ValueError, match="contrast shape"):
        project_contrast(subspace, np.ones(3))
    with pytest.raises(ValueError, match="finite and non-zero"):
        project_contrast(subspace, np.zeros(4))


# --------------------------------------------------------------------------- #
# R2-R4: the theorem, verified at scale rather than on one hand-picked example
# --------------------------------------------------------------------------- #


def test_r2_null_case_holds_for_a_multidimensional_null_space() -> None:
    """R2 with ``dim null(F) >= 2``, where ``A`` is itself singular.

    The earlier proof assumed ``A = F + cc'/s`` invertible. It is not: any
    ``z`` in ``null(F)`` orthogonal to ``c`` satisfies ``A z = 0``. The claim
    survives under the pseudo-inverse, and ``c`` is always in ``range(A)``.

    The tolerance is conditioning-aware on purpose. No float64 solve can
    certify an equality more tightly than ``cond(A) * eps``, and asserting
    otherwise is the same mistake this module exists to document.
    """

    eps = float(np.finfo(np.float64).eps)
    for seed in range(60):
        rng = np.random.default_rng(5000 + seed)
        n = int(rng.integers(4, 12))
        lam = np.sort(10.0 ** rng.uniform(-2.0, 4.0, size=n))[::-1]
        n_null = int(rng.integers(1, 4))
        lam[-n_null:] = 0.0
        prior = np.abs(rng.normal(size=n)) + 0.5
        c = rng.normal(size=n)  # generic: has energy in the null block
        for sigma in (1e-3, 1.0, 1e3):
            fisher = np.diag(lam / sigma**2)
            kappa = kappa_reference_pseudoinverse(fisher, prior, c)
            cond = float(np.linalg.cond(fisher + np.outer(c, c) / float(c @ (c / prior))))
            assert abs(kappa - 1.0) <= 100.0 * cond * eps


def test_r2_is_exact_when_the_problem_is_well_conditioned() -> None:
    """Same claim where the arithmetic permits a tight assertion."""

    for seed in range(60):
        rng = np.random.default_rng(9000 + seed)
        n = int(rng.integers(4, 12))
        lam = np.sort(10.0 ** rng.uniform(-1.0, 1.0, size=n))[::-1]
        lam[-int(rng.integers(1, 4)) :] = 0.0
        prior = np.abs(rng.normal(size=n)) + 0.5
        c = rng.normal(size=n)
        kappa = kappa_reference_pseudoinverse(np.diag(lam), prior, c)
        assert kappa == pytest.approx(1.0, abs=1e-12)


def test_r2_does_not_overreach_when_the_target_avoids_the_null_space() -> None:
    """The boundary control: no null-space energy means kappa < 1 strictly."""

    rng = np.random.default_rng(11)
    n = 8
    lam = np.sort(10.0 ** rng.uniform(-1.0, 3.0, size=n))[::-1]
    lam[-2:] = 0.0
    prior = np.abs(rng.normal(size=n)) + 0.5
    c = rng.normal(size=n)
    c[-2:] = 0.0
    for sigma in (1e-2, 1.0, 1e2):
        kappa = kappa_reference_pseudoinverse(np.diag(lam / sigma**2), prior, c)
        g = sigma**2 * float(np.sum(c[:-2] ** 2 / lam[:-2])) / float(c @ (c / prior))
        assert kappa == pytest.approx(g / (1.0 + g), rel=1e-10)
        assert kappa < 1.0


def _random_spectrum_case(seed: int) -> tuple[JacobianSpectrum, np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 20))
    sv = np.sort(10.0 ** rng.uniform(-12.0, 4.0, size=n))[::-1]
    right, _ = np.linalg.qr(rng.normal(size=(n, n)))
    spectrum = JacobianSpectrum(singular_values=sv, right_vectors_t=right.T)
    prior = np.abs(rng.normal(size=n)) + 0.5
    c = rng.normal(size=n)
    return spectrum, prior, c, float(10.0 ** rng.uniform(-2.0, 2.0))


@pytest.mark.parametrize("seed", range(40))
def test_r3_ordering_and_r4_attainment_at_scale(seed: int) -> None:
    """R3 ordering, and R4's claim that the lower end is actually attained.

    R4 matters: a bound that cannot be reached is slack, and slack invites the
    reader to treat the interval as pessimism rather than as the feasible set.
    Here the lower end is reproduced exactly by substituting the cut for every
    hidden singular value.
    """

    spectrum, prior, c, sigma = _random_spectrum_case(3000 + seed)
    sv = spectrum.singular_values
    cut_index = int(np.random.default_rng(seed).integers(2, sv.size))
    floor_ratio = float(sv[cut_index - 1] * 0.5 / spectrum.largest)

    kw = {"contrast": c, "prior_precision_diag": prior, "sigma": sigma}
    bracket = kappa_bracket(spectrum, floor_ratio=floor_ratio, **kw)
    truth = kappa_under_truncation(spectrum, floor_ratio=0.0, convention="bounded", **kw).kappa

    assert bracket.pinv <= bracket.lower + 1e-12
    assert bracket.lower <= truth + 2e-12
    assert truth <= bracket.upper + 1e-12

    # R4: replace every hidden singular value BY the cut; kappa must equal the
    # bracket's lower end, i.e. the bound is attained and not merely valid.
    cut = floor_ratio * spectrum.largest
    at_cut = JacobianSpectrum(
        singular_values=np.where(sv > cut, sv, cut),
        right_vectors_t=spectrum.right_vectors_t,
    )
    attained = kappa_under_truncation(at_cut, floor_ratio=0.0, convention="bounded", **kw).kappa
    assert attained == pytest.approx(bracket.lower, rel=1e-9)


def test_certification_asymmetry() -> None:
    """Non-identifiability is certifiable; identifiability is not.

    Whenever the target has energy below the floor the upper end of the bracket
    is exactly 1, so no finite upper bound on kappa exists and the estimand
    cannot be certified as data-determined. When it has none, the bracket
    collapses and both directions are certifiable. This is the practical content
    of the whole module.
    """

    spectrum, prior, c, sigma = _random_spectrum_case(4242)
    kw = {"contrast": c, "prior_precision_diag": prior, "sigma": sigma}

    generic = kappa_bracket(spectrum, floor_ratio=1e-6, **kw)
    assert generic.dropped_prior_energy_fraction > 0.0
    assert generic.upper == pytest.approx(1.0, abs=1e-12)

    resolved = kappa_bracket(
        spectrum,
        contrast=spectrum.right_vectors_t[0].copy(),
        prior_precision_diag=prior,
        sigma=sigma,
        floor_ratio=1e-6,
    )
    assert resolved.dropped_prior_energy_fraction == pytest.approx(0.0, abs=1e-24)
    assert resolved.upper == pytest.approx(resolved.lower, rel=1e-12)


# --------------------------------------------------------------------------- #
# invariance: the property the published alignment statistic does not have
# --------------------------------------------------------------------------- #


def test_invariant_alignment_survives_arbitrary_reparameterisation() -> None:
    """rho and kappa must not move under ``theta = G phi`` for any invertible G.

    The statistic computed from the eigenvectors of F alone with a Euclidean
    projection does move -- measurably, by more than 50% on identical physics.
    Whitening by the prior removes the coordinate system before anything is
    computed, because the whitened objects are literally the same objects.
    """

    rng = np.random.default_rng(3)
    n, n_obs, sigma = 10, 40, 1.0
    sv = 10.0 ** np.linspace(3.0, -3.0, n)
    left, _ = np.linalg.qr(rng.normal(size=(n_obs, n_obs)))
    right, _ = np.linalg.qr(rng.normal(size=(n, n)))
    jac = left[:, :n] @ np.diag(sv) @ right.T
    prior = np.eye(n)
    c = rng.normal(size=n)

    base = invariant_alignment(jac, prior_precision=prior, contrast=c, sigma=sigma)
    assert 0 < base.identified_dimension < n  # a genuine strict subspace

    for _ in range(6):
        g_mat = rng.normal(size=(n, n))
        while abs(float(np.linalg.det(g_mat))) < 1e-2:
            g_mat = rng.normal(size=(n, n))
        moved = invariant_alignment(
            jac @ g_mat,
            prior_precision=g_mat.T @ prior @ g_mat,
            contrast=g_mat.T @ c,
            sigma=sigma,
        )
        assert moved.rho == pytest.approx(base.rho, abs=1e-12)
        assert moved.kappa == pytest.approx(base.kappa, abs=1e-12)
        assert moved.identified_dimension == base.identified_dimension


def test_alignment_and_identifiability_are_different_quantities() -> None:
    """A target can sit mostly inside the identified subspace and still be
    entirely prior-determined. rho averages over directions; kappa is set by the
    worst direction the target touches."""

    rng = np.random.default_rng(3)
    n, n_obs = 10, 40
    sv = 10.0 ** np.linspace(3.0, -3.0, n)
    left, _ = np.linalg.qr(rng.normal(size=(n_obs, n_obs)))
    right, _ = np.linalg.qr(rng.normal(size=(n, n)))
    jac = left[:, :n] @ np.diag(sv) @ right.T
    out = invariant_alignment(
        jac, prior_precision=np.eye(n), contrast=rng.normal(size=n), sigma=1.0
    )
    assert out.rho > 0.5  # majority of the prior variance is identified
    assert out.kappa > 0.99  # and yet the posterior is the prior
