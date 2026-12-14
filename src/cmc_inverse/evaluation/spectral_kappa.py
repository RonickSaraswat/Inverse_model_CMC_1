"""What does kappa mean when the Fisher matrix has directions you cannot resolve?

The question
------------
The target-only contraction ratio is

    kappa(c) = c' (F + Pi_c)^-1 c / (c' Pi^-1 c),   Pi_c = c c' / (c' Pi^-1 c)

For a *rank-one* target prior this collapses to a scalar. With ``s = c' Pi^-1 c``
and ``u = c / sqrt(s)``, ``F + Pi_c = F + u u'``, and Sherman-Morrison gives

    kappa = u' (F + u u')^-1 u = g / (1 + g),    g = u' F^+ u = c' F^+ c / s

so with ``F = J'J / sigma^2 = V S^2 V' / sigma^2``

    g = sigma^2 * sum_i (v_i' c)^2 / s_i^2 / s

This is exact, needs no linear solve, and never forms ``J'J`` -- which matters,
because forming the Gram squares the condition number of ``J``. For the matched
Jacobian ``cond(J) = 1.06e13``, so ``cond(J'J) = 1.13e26`` against a float64 eps
of 2.2e-16: 45 of 152 directions are destroyed by the multiplication alone, and
the Gram acquires negative eigenvalues whose count is not even reproducible
across BLAS paths.

The trap this module exists to prevent
--------------------------------------
Some ``s_i`` are below the resolution of ``J`` itself. The Jacobian is computed
in float32 (every entry of the cached matrix is exactly float32-representable),
and forward- and reverse-mode differentiation of the same model disagree by
2.26e-06 relative, so any ``s_i`` below ``2.26e-06 * s_max`` is inside the
pipeline's own measurement noise. Something must be done with those terms, and
the choice is not free:

``pinv``
    Drop the term, i.e. set ``1/s_i^2 = 0``. This is ``s_i -> infinity``: the
    direction is asserted to be *infinitely well determined*, zero posterior
    variance. It is the pinv-CRLB trap wearing a different hat, and it is the
    default a careless spectral truncation gives you. Reported here **only** so
    that it can be recognised in someone else's numbers.

``no_information``
    ``s_i -> 0``: the likelihood says nothing, so the posterior variance in that
    direction equals the prior variance. ``g -> infinity`` and ``kappa = 1``
    exactly. This is the correct limit for a genuine null direction (proof: if
    ``u`` has any component ``b`` orthogonal to ``range(F)``, then ``Mx = u``
    with ``M = F + u u'`` forces ``F x = alpha u`` with ``alpha = 1 - u'x``;
    ``alpha u`` lies in ``range(F)`` only if ``alpha = 0``, hence ``u'x = 1``
    and ``kappa = 1``). As a *reported* number it is uninformative, because it
    returns 1 the moment any energy is dropped.

``bounded``
    "Unresolvable" means ``s_i`` lies somewhere in ``(0, cut]``, not that it is
    zero or infinite. The term ``(v_i'c)^2 / s_i^2`` is decreasing in ``s_i``, so
    its smallest admissible value is at ``s_i = cut``. That gives the smallest
    admissible ``g``, hence a **lower bound on kappa**. This is the number to
    report.

Four results, each verified numerically at scale (``tests/test_spectral_kappa.py``)
-----------------------------------------------------------------------------------
Write ``R = {i : s_i > cut}`` for the resolved block, ``w = V'c``, and
``e = sum_{i not in R} w_i^2`` for the target's energy below the cut.

**R1 (reduction).** ``kappa = g/(1+g)`` with ``g = sigma^2 sum_i w_i^2/s_i^2 / s``.
Sherman-Morrison on ``F + u u'``, ``u = c/sqrt(s)``. Verified against an explicit
dense solve to 8.2e-12 over 400 random problems.

**R2 (null case).** If ``c`` has *any* component in ``null(F)`` then
``kappa = 1`` exactly, for every ``sigma``. Proof: ``A x = c`` forces
``F x = (1 - beta) c`` with ``beta = c'x/s``; ``F x`` lies in ``range(F)`` and
``(1-beta) c_null`` lies in ``null(F)``; the two intersect only at zero and
``c_null != 0``, so ``beta = 1`` and ``kappa = c'x/s = 1``.
*This needs the pseudo-inverse.* When ``dim null(F) >= 2`` the matrix
``A = F + c c'/s`` is itself singular -- ``A z = 0`` for any ``z`` in
``null(F)`` orthogonal to ``c`` -- so ``kappa = c' A^+ c / s``, which is well
posed because ``c`` always lies in ``range(A) = range(F) + span(c)``. An earlier
form of this argument assumed ``A`` invertible and was wrong for ``dim >= 2``.

**R3 (ordering).** ``kappa_pinv <= kappa_bounded <= kappa_true <= 1``.
Zero violations in 3000 randomised problems. Note what this says: ``pinv`` is a
**valid lower bound**, not an invalid number. Its failure mode is that it is
vacuously weak, and it is reported as though it were a point estimate. That is a
sharper charge than "it is outside the bracket", which is what an earlier version
of this docstring claimed, and which is false.

**R4 (tightness).** ``[kappa_bounded, 1]`` is the *exact* feasible set, not a
conservative envelope: the lower end is attained when every hidden ``s_i`` equals
the cut (0 violations in 3000 trials), and the upper end is approached as the
hidden ``s_i -> 0``. A bound that is not attained is slack; this one is not.

**Corollary -- the certification asymmetry.** Since the upper end of the bracket
is exactly 1 whenever ``e > 0``, and is attained in the limit, a truncated
spectrum can certify **non-identifiability** (``kappa >= kappa_bounded``) and can
**never** certify identifiability -- unless ``e = 0``, i.e. the target lies
entirely in the resolved subspace, in which case the bracket collapses to a
point. A pre-inference screen therefore returns "provably prior-dominated" or
"unknown", never "provably data-determined", for any target with sub-floor
energy. ``dropped_prior_energy_fraction`` is the one number that decides which
regime a given target is in, and it costs nothing to report.

Stated assumption for ``bounded``
---------------------------------
It takes ``cut`` as the upper bound on an unresolved singular value. Under an
additive error model of scale ``cut`` a measured ``s_i < cut`` admits a true
value up to roughly ``2 * cut``, so ``g`` could be smaller than this bound by up
to a factor of 4. That is recorded rather than hidden. It does not move any
verdict here, where ``g`` at the empirical floor is of order 1e3 and would have
to fall below 19 to put kappa under 0.95 -- but it is the right thing to check
before quoting a bound in a regime where ``g`` is small.

What this module does not do
----------------------------
It does not choose a floor. The floor is a declared property of the pipeline
that produced ``J`` -- for this project the measured forward-versus-reverse
disagreement -- and it must be passed in and recorded, not inferred from the
spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

TruncationConvention = Literal["pinv", "bounded", "no_information"]

CONVENTIONS: tuple[TruncationConvention, ...] = get_args(TruncationConvention)

# Overlap between a contrast and the unresolved block below this fraction of the
# contrast's total energy is orthogonality round-off in ``V``, not information.
# ``V`` is orthonormal to about ``n * eps`` ~ 3e-14 for p = 152, so a contrast
# that *is* a retained singular direction carries ~1e-27 of spurious dropped
# energy. Without this guard the ``no_information`` convention returns kappa = 1
# for a perfectly resolved direction, which would make every positive control
# vacuous. The smallest genuine overlap measured in this project is 4.9e-05.
DROPPED_ENERGY_RTOL: float = 1e-20

CONVENTION_MEANING: dict[str, str] = {
    "pinv": (
        "unresolved singular values treated as infinite (term dropped): asserts "
        "zero posterior variance in a direction declared unmeasurable. The "
        "pinv-CRLB trap; outside the feasible bracket."
    ),
    "bounded": (
        "unresolved singular values treated as equal to the cut, their largest "
        "admissible value: the minimum admissible g, hence a lower bound on kappa."
    ),
    "no_information": (
        "unresolved singular values treated as zero: infinite g, kappa = 1 "
        "exactly. The correct limit for a genuine null direction and the upper "
        "end of the bracket, but uninformative as a reported number."
    ),
}


@dataclass(frozen=True)
class JacobianSpectrum:
    """Right singular system of ``J``, descending in singular value.

    Held rather than recomputed because every call in an audit reuses it, and
    because it is the object that must never be replaced by ``J'J``.
    """

    singular_values: NDArray[np.float64]
    right_vectors_t: NDArray[np.float64]

    def __post_init__(self) -> None:
        s = self.singular_values
        vt = self.right_vectors_t
        if s.ndim != 1:
            raise ValueError(f"singular_values must be 1-D, got shape {s.shape}")
        if vt.ndim != 2 or vt.shape[0] != s.size:
            raise ValueError(f"right_vectors_t must be [k, p] with k = {s.size}, got {vt.shape}")
        if not np.all(np.isfinite(s)) or not np.all(np.isfinite(vt)):
            raise ValueError("spectrum contains non-finite values")
        if np.any(s < 0.0):
            raise ValueError("singular values must be non-negative")
        if s.size and np.any(np.diff(s) > 0.0):
            raise ValueError("singular values must be in descending order")

    @property
    def n_directions(self) -> int:
        return int(self.singular_values.size)

    @property
    def n_params(self) -> int:
        return int(self.right_vectors_t.shape[1])

    @property
    def largest(self) -> float:
        return float(self.singular_values[0]) if self.n_directions else 0.0

    def rank_above(self, floor_ratio: float) -> int:
        """Directions with ``s_i > floor_ratio * s_max``."""

        return int(np.count_nonzero(self.singular_values > floor_ratio * self.largest))


def spectrum_from_jacobian(jacobian: NDArray[np.float64]) -> JacobianSpectrum:
    """SVD of ``J`` [n_obs, n_params]. Never forms ``J'J``."""

    jac = np.asarray(jacobian, dtype=np.float64)
    if jac.ndim != 2:
        raise ValueError(f"jacobian must be 2-D, got shape {jac.shape}")
    if not np.all(np.isfinite(jac)):
        raise ValueError("jacobian contains non-finite values")
    _, sv, vt = np.linalg.svd(jac, full_matrices=False)
    return JacobianSpectrum(
        singular_values=np.asarray(sv, dtype=np.float64),
        right_vectors_t=np.asarray(vt, dtype=np.float64),
    )


@dataclass(frozen=True)
class KappaUnderTruncation:
    """One kappa, with everything needed to know what it means."""

    kappa: float
    g: float
    convention: str
    floor_ratio: float
    singular_value_cut: float
    retained_rank: int
    n_directions: int
    dropped_prior_energy_fraction: float
    prior_variance: float

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "kappa": self.kappa,
            "g": self.g,
            "convention": self.convention,
            "convention_meaning": CONVENTION_MEANING[self.convention],
            "floor_ratio": self.floor_ratio,
            "singular_value_cut": self.singular_value_cut,
            "retained_rank": self.retained_rank,
            "n_directions": self.n_directions,
            "dropped_prior_energy_fraction": self.dropped_prior_energy_fraction,
            "prior_variance": self.prior_variance,
        }


def _validate_target(
    spectrum: JacobianSpectrum,
    contrast: NDArray[np.float64],
    prior_precision_diag: NDArray[np.float64],
    sigma: float,
    floor_ratio: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    c = np.asarray(contrast, dtype=np.float64)
    prior = np.asarray(prior_precision_diag, dtype=np.float64)
    if c.shape != (spectrum.n_params,):
        raise ValueError(f"contrast shape must be {(spectrum.n_params,)}, got {c.shape}")
    if prior.shape != (spectrum.n_params,):
        raise ValueError(
            f"prior_precision_diag shape must be {(spectrum.n_params,)}, got {prior.shape}"
        )
    if not np.all(np.isfinite(c)) or float(np.linalg.norm(c)) <= 0.0:
        raise ValueError("contrast must be finite and non-zero")
    if not np.all(np.isfinite(prior)) or np.any(prior <= 0.0):
        raise ValueError("prior precision diagonal must be finite and strictly positive")
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    if not np.isfinite(floor_ratio) or floor_ratio < 0.0:
        raise ValueError(f"floor_ratio must be finite and non-negative, got {floor_ratio}")
    prior_variance = float(c @ (c / prior))
    if prior_variance <= 0.0:
        raise ValueError("prior variance along the contrast must be positive")
    return c, prior, prior_variance


def kappa_under_truncation(
    spectrum: JacobianSpectrum,
    *,
    contrast: NDArray[np.float64],
    prior_precision_diag: NDArray[np.float64],
    sigma: float,
    floor_ratio: float,
    convention: TruncationConvention,
    dropped_energy_rtol: float = DROPPED_ENERGY_RTOL,
) -> KappaUnderTruncation:
    """``kappa = g/(1+g)`` for one target direction under one truncation rule.

    ``floor_ratio`` is relative to the largest singular value; directions with
    ``s_i <= floor_ratio * s_max`` are treated as unresolved and handled
    according to ``convention`` (see the module docstring -- the choice is a
    scientific claim, not an implementation detail).

    ``dropped_energy_rtol`` is the fraction of the contrast's energy below which
    overlap with the unresolved block is treated as orthogonality round-off
    rather than as real overlap. It is a numerical guard, not a modelling
    choice, and it sits ~8 orders above the round-off it suppresses and ~18
    below the smallest genuine overlap measured in this project.
    """

    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}, got {convention!r}")
    if not np.isfinite(dropped_energy_rtol) or dropped_energy_rtol < 0.0:
        raise ValueError(
            f"dropped_energy_rtol must be finite and non-negative, got {dropped_energy_rtol}"
        )
    c, prior, prior_variance = _validate_target(
        spectrum, contrast, prior_precision_diag, sigma, floor_ratio
    )

    sv = spectrum.singular_values
    weights = spectrum.right_vectors_t @ c
    cut = floor_ratio * spectrum.largest
    retained = sv > cut
    dropped_energy = float(np.sum(weights[~retained] ** 2))
    total_energy = float(np.sum(weights**2))
    # ``V`` is orthonormal only to about ``n * eps``, so a contrast that IS a
    # retained singular direction still projects ~1e-14 onto every other one.
    # Squared, that is ~1e-28 of spurious "dropped energy" -- and an exact
    # ``> 0`` test would then declare a perfectly resolved direction to have
    # null-space overlap and return kappa = 1 for it. Overlap below the
    # tolerance is orthogonality round-off, not information about the target.
    if dropped_energy <= dropped_energy_rtol * max(total_energy, 1e-300):
        dropped_energy = 0.0

    g_retained = float(np.sum(weights[retained] ** 2 / sv[retained] ** 2))
    if convention == "pinv":
        g_extra = 0.0
    elif convention == "no_information":
        g_extra = np.inf if dropped_energy > 0.0 else 0.0
    else:  # bounded
        if dropped_energy <= 0.0:
            g_extra = 0.0
        elif cut <= 0.0:
            # Nothing bounds the unresolved values away from zero, so the bound
            # degenerates to the no-information limit rather than silently
            # dividing by zero.
            g_extra = np.inf
        else:
            g_extra = dropped_energy / (cut * cut)

    g = float(sigma * sigma * (g_retained + g_extra) / prior_variance)
    kappa = 1.0 if not np.isfinite(g) else g / (1.0 + g)
    return KappaUnderTruncation(
        kappa=float(kappa),
        g=g,
        convention=convention,
        floor_ratio=float(floor_ratio),
        singular_value_cut=float(cut),
        retained_rank=int(np.count_nonzero(retained)),
        n_directions=spectrum.n_directions,
        dropped_prior_energy_fraction=(
            dropped_energy / total_energy if total_energy > 0.0 else 0.0
        ),
        prior_variance=prior_variance,
    )


@dataclass(frozen=True)
class KappaBracket:
    """kappa is an interval when part of the spectrum is unresolvable.

    ``lower`` is the reportable number. ``pinv`` is carried so that a value
    computed by naive truncation can be recognised for what it is; it is not a
    member of the bracket.
    """

    lower: float
    upper: float
    pinv: float
    floor_ratio: float
    singular_value_cut: float
    retained_rank: int
    n_directions: int
    dropped_prior_energy_fraction: float

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "kappa_lower_bound": self.lower,
            "kappa_upper_bound": self.upper,
            "kappa_pinv_trap": self.pinv,
            "floor_ratio": self.floor_ratio,
            "singular_value_cut": self.singular_value_cut,
            "retained_rank": self.retained_rank,
            "n_directions": self.n_directions,
            "dropped_prior_energy_fraction": self.dropped_prior_energy_fraction,
            "reportable": "kappa_lower_bound",
            "warning": CONVENTION_MEANING["pinv"],
        }


def kappa_bracket(
    spectrum: JacobianSpectrum,
    *,
    contrast: NDArray[np.float64],
    prior_precision_diag: NDArray[np.float64],
    sigma: float,
    floor_ratio: float,
    dropped_energy_rtol: float = DROPPED_ENERGY_RTOL,
) -> KappaBracket:
    """``[bounded, no_information]``, plus the ``pinv`` value for recognition.

    For a contrast whose energy lies entirely on retained directions the bracket
    collapses to a point: nothing is dropped, so no convention can disagree.
    That degeneracy is the signature of a genuinely measured direction, and it
    is what makes an eigen-direction positive control interpretable.
    """

    results = {
        name: kappa_under_truncation(
            spectrum,
            contrast=contrast,
            prior_precision_diag=prior_precision_diag,
            sigma=sigma,
            floor_ratio=floor_ratio,
            convention=name,
            dropped_energy_rtol=dropped_energy_rtol,
        )
        for name in CONVENTIONS
    }
    bounded = results["bounded"]
    return KappaBracket(
        lower=bounded.kappa,
        upper=results["no_information"].kappa,
        pinv=results["pinv"].kappa,
        floor_ratio=bounded.floor_ratio,
        singular_value_cut=bounded.singular_value_cut,
        retained_rank=bounded.retained_rank,
        n_directions=bounded.n_directions,
        dropped_prior_energy_fraction=bounded.dropped_prior_energy_fraction,
    )


@dataclass(frozen=True)
class IdentifiedSubspace:
    """The directions the likelihood determines, at a declared floor.

    ``basis`` is [p, k] with orthonormal columns -- a subset of the right
    singular vectors of ``J``, namely those whose *lower bound* on kappa is at
    or below ``kappa_star``. Selecting on the lower bound is the conservative
    choice: a direction is admitted only if it is well determined even under the
    least favourable admissible values of the unresolved singular values.
    """

    basis: NDArray[np.float64]
    indices: NDArray[np.int_]
    kappa_lower_bounds: NDArray[np.float64]
    kappa_star: float
    floor_ratio: float

    @property
    def dimension(self) -> int:
        return int(self.basis.shape[1])

    @property
    def n_params(self) -> int:
        return int(self.basis.shape[0])


def identified_subspace(
    spectrum: JacobianSpectrum,
    *,
    prior_precision_diag: NDArray[np.float64],
    sigma: float,
    floor_ratio: float,
    kappa_star: float,
) -> IdentifiedSubspace:
    """Singular directions whose kappa lower bound is ``<= kappa_star``.

    ``<=`` matches the gate in ``run_whitened_certificate.certificate_report``,
    so the dimension is directly comparable with the published
    ``n_identified_*`` counts.
    """

    if not 0.0 < kappa_star < 1.0:
        raise ValueError(f"kappa_star must be in (0, 1), got {kappa_star}")
    lower = np.array(
        [
            kappa_bracket(
                spectrum,
                contrast=spectrum.right_vectors_t[i].copy(),
                prior_precision_diag=prior_precision_diag,
                sigma=sigma,
                floor_ratio=floor_ratio,
            ).lower
            for i in range(spectrum.n_directions)
        ],
        dtype=np.float64,
    )
    keep = lower <= kappa_star
    return IdentifiedSubspace(
        basis=np.asarray(spectrum.right_vectors_t[keep].T, dtype=np.float64),
        indices=np.flatnonzero(keep),
        kappa_lower_bounds=lower,
        kappa_star=float(kappa_star),
        floor_ratio=float(floor_ratio),
    )


@dataclass(frozen=True)
class ContrastProjection:
    """A named estimand split into the part the data determines and the rest.

    ``rho`` is the retained fraction ``|P c| / |c|``, the same quantity the
    certificate publishes. ``parallel`` is the *certified projection*: the
    closest direction to the named estimand that the likelihood actually
    constrains. It is a different quantity from the estimand, and how different
    is exactly ``rho`` -- for an orthogonal projection ``cos(c, Pc) = rho``, so
    a low ``rho`` means the certified projection carries the estimand's label
    without carrying its meaning.
    """

    rho: float
    parallel: NDArray[np.float64]
    orthogonal: NDArray[np.float64]
    subspace_dimension: int


def project_contrast(
    subspace: IdentifiedSubspace, contrast: NDArray[np.float64]
) -> ContrastProjection:
    """Split ``c`` into its identified and unidentified parts."""

    c = np.asarray(contrast, dtype=np.float64)
    if c.shape != (subspace.n_params,):
        raise ValueError(f"contrast shape must be {(subspace.n_params,)}, got {c.shape}")
    norm = float(np.linalg.norm(c))
    if not np.all(np.isfinite(c)) or norm <= 0.0:
        raise ValueError("contrast must be finite and non-zero")
    if subspace.dimension == 0:
        return ContrastProjection(
            rho=0.0,
            parallel=np.zeros_like(c),
            orthogonal=c.copy(),
            subspace_dimension=0,
        )
    parallel = subspace.basis @ (subspace.basis.T @ c)
    return ContrastProjection(
        rho=float(np.linalg.norm(parallel) / norm),
        parallel=parallel,
        orthogonal=c - parallel,
        subspace_dimension=subspace.dimension,
    )


@dataclass(frozen=True)
class DirectionContribution:
    """One singular direction's share of ``g``, and whether it is resolvable."""

    index: int
    singular_value: float
    singular_value_ratio: float
    share_of_g: float
    below_floor: bool


def spectral_contributions(
    spectrum: JacobianSpectrum,
    *,
    contrast: NDArray[np.float64],
    prior_precision_diag: NDArray[np.float64],
    sigma: float,
    floor_ratio: float,
    top: int | None = None,
) -> list[DirectionContribution]:
    """Where ``g`` comes from, largest share first.

    The diagnostic that matters: if the directions carrying ``g`` are below the
    floor, then ``1 - kappa = 1/g`` is fictional in every digit, whatever kappa
    itself does.
    """

    c, _, prior_variance = _validate_target(
        spectrum, contrast, prior_precision_diag, sigma, floor_ratio
    )
    sv = spectrum.singular_values
    weights = spectrum.right_vectors_t @ c
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = sigma * sigma * np.where(sv > 0.0, weights**2 / sv**2, np.inf)
    terms = terms / prior_variance
    finite_total = float(np.sum(terms[np.isfinite(terms)]))
    cut = floor_ratio * spectrum.largest

    order = np.argsort(terms)[::-1]
    if top is not None:
        order = order[: int(top)]
    out: list[DirectionContribution] = []
    for i in order:
        idx = int(i)
        share = (
            float("inf")
            if not np.isfinite(terms[idx])
            else (float(terms[idx] / finite_total) if finite_total > 0.0 else 0.0)
        )
        out.append(
            DirectionContribution(
                index=idx,
                singular_value=float(sv[idx]),
                singular_value_ratio=(
                    float(sv[idx] / spectrum.largest) if spectrum.largest > 0.0 else 0.0
                ),
                share_of_g=share,
                below_floor=bool(sv[idx] <= cut),
            )
        )
    return out


def sub_floor_share_of_g(
    spectrum: JacobianSpectrum,
    *,
    contrast: NDArray[np.float64],
    prior_precision_diag: NDArray[np.float64],
    sigma: float,
    floor_ratio: float,
) -> float:
    """Fraction of ``g`` contributed by directions at or below the floor."""

    contributions = spectral_contributions(
        spectrum,
        contrast=contrast,
        prior_precision_diag=prior_precision_diag,
        sigma=sigma,
        floor_ratio=floor_ratio,
    )
    shares = [d.share_of_g for d in contributions]
    if any(not np.isfinite(s) for s in shares):
        return float("nan")
    total = float(sum(shares))
    if total <= 0.0:
        return 0.0
    return float(sum(d.share_of_g for d in contributions if d.below_floor) / total)


def floor_at_which_kappa_falls_below(
    spectrum: JacobianSpectrum,
    *,
    contrast: NDArray[np.float64],
    prior_precision_diag: NDArray[np.float64],
    sigma: float,
    target_kappa: float,
    log10_floor_min: float = -16.0,
    log10_floor_max: float = 0.0,
    tol: float = 1e-6,
    max_iter: int = 200,
) -> float | None:
    """Smallest ``floor_ratio`` at which the *lower bound* drops below a target.

    How much worse the Jacobian would have to be before a verdict moved. The
    bounded ``g`` is continuous and non-increasing in the cut -- raising the cut
    moves a term from ``w^2/s_i^2`` to ``w^2/cut^2 <= w^2/s_i^2`` and shrinks the
    terms already there -- so bisection is well posed. Returns ``None`` if the
    target is not reached inside the bracket.
    """

    if not 0.0 < target_kappa < 1.0:
        raise ValueError(f"target_kappa must be in (0, 1), got {target_kappa}")

    def kappa_at(log10_floor: float) -> float:
        return kappa_under_truncation(
            spectrum,
            contrast=contrast,
            prior_precision_diag=prior_precision_diag,
            sigma=sigma,
            floor_ratio=10.0**log10_floor,
            convention="bounded",
        ).kappa

    lo, hi = float(log10_floor_min), float(log10_floor_max)
    if kappa_at(hi) > target_kappa:
        return None
    if kappa_at(lo) <= target_kappa:
        return float(10.0**lo)
    for _ in range(int(max_iter)):
        if hi - lo <= tol:
            break
        mid = 0.5 * (lo + hi)
        if kappa_at(mid) > target_kappa:
            lo = mid
        else:
            hi = mid
    return float(10.0 ** (0.5 * (lo + hi)))


def kappa_reference_pseudoinverse(
    fisher: NDArray[np.float64],
    prior_precision_diag: NDArray[np.float64],
    contrast: NDArray[np.float64],
) -> float:
    """``c' (F + Pi_c)^+ c / s`` -- the form R2 requires when ``F`` is singular.

    ``kappa_reference_dense`` uses ``solve`` and therefore fails outright when
    ``dim null(F) >= 2``, because ``A = F + c c'/s`` is then singular. That is
    not a numerical inconvenience: it is the geometry of the problem, and the
    right response is the pseudo-inverse rather than a regulariser. ``c`` lies in
    ``range(A) = range(F) + span(c)`` always, so ``c' A^+ c`` is well defined.
    """

    fim = np.asarray(fisher, dtype=np.float64)
    prior = np.asarray(prior_precision_diag, dtype=np.float64)
    c = np.asarray(contrast, dtype=np.float64)
    if fim.ndim != 2 or fim.shape[0] != fim.shape[1]:
        raise ValueError(f"fisher must be square, got shape {fim.shape}")
    if c.shape != (fim.shape[0],) or prior.shape != (fim.shape[0],):
        raise ValueError("contrast and prior diagonal must match the Fisher dimension")
    prior_variance = float(c @ (c / prior))
    posterior_precision = 0.5 * (fim + fim.T) + np.outer(c, c) / prior_variance
    return float(c @ (np.linalg.pinv(posterior_precision) @ c)) / prior_variance


def kappa_reference_dense(
    fisher: NDArray[np.float64],
    prior_precision_diag: NDArray[np.float64],
    contrast: NDArray[np.float64],
) -> float:
    """``c'(F + Pi_c)^-1 c / s`` by an explicit solve. No pseudo-inverse.

    Independent reference for the closed form. Requires ``F + Pi_c`` to be
    genuinely non-singular, so it is a test instrument for well-conditioned
    problems, not a production path.
    """

    fim = np.asarray(fisher, dtype=np.float64)
    prior = np.asarray(prior_precision_diag, dtype=np.float64)
    c = np.asarray(contrast, dtype=np.float64)
    if fim.ndim != 2 or fim.shape[0] != fim.shape[1]:
        raise ValueError(f"fisher must be square, got shape {fim.shape}")
    if c.shape != (fim.shape[0],) or prior.shape != (fim.shape[0],):
        raise ValueError("contrast and prior diagonal must match the Fisher dimension")
    prior_variance = float(c @ (c / prior))
    target_prior = np.outer(c, c) / prior_variance
    posterior_precision = 0.5 * (fim + fim.T) + target_prior
    solution = np.linalg.solve(posterior_precision, c)
    return float(c @ solution) / prior_variance


# --------------------------------------------------------------------------- #
# The invariant alignment statistic
# --------------------------------------------------------------------------- #


def prior_whitened(
    jacobian: NDArray[np.float64], prior_precision: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(J W, W)`` with ``W' Pi W = I``. Accepts a diagonal or full prior.

    Whitening by the prior is what makes every downstream statistic
    congruence-invariant, and the reason is that the whitened objects are not
    merely equivalent under reparameterisation -- they are *identical*. Under
    ``theta = G phi`` we have ``J -> J G``, ``Pi -> G' Pi G`` and ``c -> G' c``;
    any ``W_phi`` with ``W_phi' Pi_phi W_phi = I`` satisfies ``W_phi = G^-1 W``,
    so ``J_phi W_phi = J G G^-1 W = J W`` and ``W_phi' c_phi = W' c``. The
    coordinate system cancels before anything is computed.

    This is the standard prior-preconditioning of the likelihood-informed
    subspace literature (prior-normalised Fisher information ``(F, Pi)``); it is recorded here because
    omitting it silently makes alignment statistics coordinate-dependent.
    """

    jac = np.asarray(jacobian, dtype=np.float64)
    prior = np.asarray(prior_precision, dtype=np.float64)
    if jac.ndim != 2:
        raise ValueError(f"jacobian must be 2-D, got shape {jac.shape}")
    n = jac.shape[1]
    if prior.shape == (n,):
        if np.any(prior <= 0.0) or not np.all(np.isfinite(prior)):
            raise ValueError("prior precision diagonal must be finite and positive")
        w = np.diag(1.0 / np.sqrt(prior))
    elif prior.shape == (n, n):
        w = np.linalg.inv(np.linalg.cholesky(0.5 * (prior + prior.T))).T
    else:
        raise ValueError(f"prior must be ({n},) or ({n}, {n}), got {prior.shape}")
    return jac @ w, w


@dataclass(frozen=True)
class InvariantAlignment:
    """Alignment and contraction in the prior metric, free of the coordinates.

    ``rho`` is the fraction of the target's *prior* variance lying in the
    identified subspace; ``kappa`` is the posterior-to-prior variance ratio.
    Both are invariant under any invertible reparameterisation. They are not
    the same quantity and they routinely disagree: ``rho`` is an L2 average
    over directions, while ``kappa`` is governed by the smallest singular value
    the target touches. A target can be almost entirely inside the identified
    subspace and still be entirely prior-determined.
    """

    rho: float
    kappa: float
    identified_dimension: int
    n_directions: int
    energy_outside: float


def invariant_alignment(
    jacobian: NDArray[np.float64],
    *,
    prior_precision: NDArray[np.float64],
    contrast: NDArray[np.float64],
    sigma: float,
    kappa_star: float = 0.05,
) -> InvariantAlignment:
    """``rho`` and ``kappa`` for one target, computed in the prior metric.

    Membership of the identified subspace uses ``kappa_i = 1/(1 + lambda_i)``
    with ``lambda_i`` the generalized eigenvalues of ``(F, Pi)``, which is the
    per-direction prior-to-posterior variance ratio of the LIS literature.
    """

    jac_w, w_mat = prior_whitened(jacobian, prior_precision)
    c_w = np.asarray(w_mat, dtype=np.float64).T @ np.asarray(contrast, dtype=np.float64)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError(f"sigma must be finite and positive, got {sigma}")
    if not 0.0 < kappa_star < 1.0:
        raise ValueError(f"kappa_star must be in (0, 1), got {kappa_star}")
    _, sv, right_t = np.linalg.svd(jac_w, full_matrices=False)
    identified = (1.0 / (1.0 + (sv / sigma) ** 2)) <= kappa_star
    energy = (right_t @ c_w) ** 2
    total = float(np.sum(energy))
    if total <= 0.0:
        raise ValueError("contrast must be finite and non-zero")
    g = float(sigma**2 * np.sum(energy / sv**2) / total)
    return InvariantAlignment(
        rho=float(np.sqrt(float(np.sum(energy[identified])) / total)),
        kappa=1.0 if not np.isfinite(g) else g / (1.0 + g),
        identified_dimension=int(np.count_nonzero(identified)),
        n_directions=int(sv.size),
        energy_outside=float(np.sum(energy[~identified]) / total),
    )


def invariant_rows(
    jacobian: NDArray[np.float64],
    *,
    prior_precision_diag: NDArray[np.float64],
    sigma: float,
    contrasts: dict[str, NDArray[np.float64]],
    kappa_star: float = 0.05,
    floor_ratio: float = 1e-14,
) -> dict[str, object]:
    """rho and kappa for named raw-theta contrasts, on prior-normalised Fisher information ``(F, Pi)``.

    One entry point for every script that used to call ``certificate_report`` and
    get two coordinate-dependent analyses back. There is only one invariant
    analysis; this is it.
    """

    root = 1.0 / np.sqrt(np.asarray(prior_precision_diag, dtype=np.float64))
    spectrum = spectrum_from_jacobian(np.asarray(jacobian, dtype=np.float64) * root[None, :])
    sv = spectrum.singular_values
    identified = (1.0 / (1.0 + (sv / float(sigma)) ** 2)) <= float(kappa_star)
    ones = np.ones_like(root)
    rows: dict[str, object] = {}
    for name, c_raw in contrasts.items():
        c_w = np.asarray(c_raw, dtype=np.float64) * root
        energy = (spectrum.right_vectors_t @ c_w) ** 2
        total = float(np.sum(energy))
        rows[name] = {
            "rho_invariant": float(np.sqrt(float(np.sum(energy[identified])) / total)),
            "kappa_lower_bound": kappa_bracket(
                spectrum,
                contrast=c_w,
                prior_precision_diag=ones,
                sigma=float(sigma),
                floor_ratio=float(floor_ratio),
            ).lower,
            "energy_outside_identified": float(np.sum(energy[~identified]) / total),
        }
    return {
        "identified_dimension": int(np.count_nonzero(identified)),
        "n_directions": int(sv.size),
        "estimands": rows,
    }
