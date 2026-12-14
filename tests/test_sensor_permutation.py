"""The permutation null must be a genuine null.

Three instrument bugs in this project's covariance work shared one signature: a
statistic summed over the wrong support and produced a plausible wrong number.
This statistic has the same shape, so the invariants are asserted here rather
than assumed. A permutation that quietly changed the covariance's spectrum, or
that leaked dead features into live ones, would produce a null distribution that
differs from the observed value for reasons having nothing to do with sensor
correspondence.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.evaluation.noise_covariance import (
    CsdFeatureLayout,
    StructuredNoise,
    dead_feature_mask,
)
from cmc_inverse.evaluation.sensor_permutation import (
    build_pair_permutation,
    null_position,
    permute_structured_noise,
    random_channel_permutations,
)


def _layout(c: int = 5, f: int = 3) -> CsdFeatureLayout:
    return CsdFeatureLayout(n_channels=c, n_freqs=f, order="freq_major")


def _noise(layout: CsdFeatureLayout, r: int = 3, seed: int = 0) -> StructuredNoise:
    rng = np.random.default_rng(seed)
    n = layout.n_features
    return StructuredNoise(
        d=rng.uniform(0.3, 2.0, size=n),
        u=rng.normal(scale=0.4, size=(n, r)),
        scale=0.9,
    )


def _dense(noise: StructuredNoise) -> np.ndarray:
    return noise.scale**2 * (np.diag(noise.d) + noise.u @ noise.u.T)


# --------------------------------------------------------------------------- #
# the induced pair permutation
# --------------------------------------------------------------------------- #


def test_identity_channel_permutation_is_the_identity_on_pairs() -> None:
    perm = build_pair_permutation(6, np.arange(6))
    assert np.array_equal(perm.pair_map, np.arange(perm.pair_map.size))
    assert np.all(perm.imag_sign == 1.0)


def test_pair_map_is_a_bijection() -> None:
    for seed in range(5):
        channel_perm = np.random.default_rng(seed).permutation(7)
        perm = build_pair_permutation(7, channel_perm)
        assert np.array_equal(np.sort(perm.pair_map), np.arange(perm.pair_map.size))


def test_diagonal_pairs_map_to_diagonal_pairs() -> None:
    """Dead features must never mix with live ones."""

    c = 6
    rows, cols = np.triu_indices(c, 0)
    diagonal = np.flatnonzero(rows == cols)
    for seed in range(5):
        perm = build_pair_permutation(c, np.random.default_rng(seed).permutation(c))
        assert set(perm.pair_map[diagonal].tolist()) == set(diagonal.tolist())


def test_diagonal_pairs_are_never_conjugated() -> None:
    c = 6
    rows, cols = np.triu_indices(c, 0)
    diagonal = np.flatnonzero(rows == cols)
    for seed in range(5):
        perm = build_pair_permutation(c, np.random.default_rng(seed).permutation(c))
        assert np.all(perm.imag_sign[diagonal] == 1.0)


def test_rejects_a_non_permutation() -> None:
    with pytest.raises(ValueError, match="permutation"):
        build_pair_permutation(4, np.array([0, 1, 1, 3]))


def test_rejects_wrong_length() -> None:
    with pytest.raises(ValueError, match="shape"):
        build_pair_permutation(4, np.arange(5))


# --------------------------------------------------------------------------- #
# the permuted covariance is a genuine null
# --------------------------------------------------------------------------- #


def test_identity_permutation_leaves_the_covariance_unchanged() -> None:
    layout = _layout()
    noise = _noise(layout)
    perm = build_pair_permutation(layout.n_channels, np.arange(layout.n_channels))
    out = permute_structured_noise(noise, layout, perm)
    assert np.allclose(out.d, noise.d)
    assert np.allclose(out.u, noise.u)
    assert out.scale == noise.scale


@pytest.mark.parametrize("seed", range(6))
def test_permutation_preserves_the_eigenvalue_spectrum(seed: int) -> None:
    """The defining property. A null that changes the spectrum is not a null."""

    layout = _layout(c=5, f=2)
    noise = _noise(layout)
    channel_perm = np.random.default_rng(seed).permutation(layout.n_channels)
    perm = build_pair_permutation(layout.n_channels, channel_perm)
    out = permute_structured_noise(noise, layout, perm)

    before = np.linalg.eigvalsh(_dense(noise))
    after = np.linalg.eigvalsh(_dense(out))
    assert np.allclose(before, after, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_permutation_permutes_the_diagonal_rather_than_altering_it(seed: int) -> None:
    """Marginal structure preserved: the multiset of variances is unchanged."""

    layout = _layout(c=5, f=2)
    noise = _noise(layout)
    channel_perm = np.random.default_rng(seed).permutation(layout.n_channels)
    perm = build_pair_permutation(layout.n_channels, channel_perm)
    out = permute_structured_noise(noise, layout, perm)
    assert np.allclose(np.sort(out.diagonal()), np.sort(noise.diagonal()))


def test_permutation_keeps_the_covariance_positive_definite() -> None:
    layout = _layout(c=5, f=2)
    noise = _noise(layout)
    perm = build_pair_permutation(
        layout.n_channels, np.random.default_rng(3).permutation(layout.n_channels)
    )
    out = permute_structured_noise(noise, layout, perm)
    assert np.linalg.eigvalsh(_dense(out)).min() > 0.0
    assert np.all(out.d > 0.0)


@pytest.mark.parametrize("seed", range(4))
def test_permutation_maps_dead_features_onto_dead_features(seed: int) -> None:
    layout = CsdFeatureLayout(n_channels=5, n_freqs=3, order="freq_major")
    dead = dead_feature_mask(layout)
    marker = np.where(dead, 1.0, 0.0)
    blocks = layout.as_pair_freq(marker)
    perm = build_pair_permutation(
        layout.n_channels, np.random.default_rng(seed).permutation(layout.n_channels)
    )
    moved = layout.from_pair_freq(blocks[:, perm.pair_map, :])
    assert np.array_equal(moved > 0.5, dead)


def test_permutation_works_in_both_layout_orders() -> None:
    for order in ("freq_major", "pair_major"):
        layout = CsdFeatureLayout(n_channels=4, n_freqs=3, order=order)  # type: ignore[arg-type]
        noise = _noise(layout)
        perm = build_pair_permutation(4, np.random.default_rng(1).permutation(4))
        out = permute_structured_noise(noise, layout, perm)
        assert np.allclose(np.linalg.eigvalsh(_dense(out)), np.linalg.eigvalsh(_dense(noise)))


def test_a_nontrivial_permutation_actually_changes_the_covariance() -> None:
    """Guards the opposite failure: a null that does nothing detects nothing."""

    layout = _layout(c=5, f=2)
    noise = _noise(layout)
    perm = build_pair_permutation(5, np.array([1, 0, 3, 2, 4]))
    out = permute_structured_noise(noise, layout, perm)
    assert not np.allclose(out.d, noise.d)


def test_permutation_composes_back_to_the_identity() -> None:
    layout = _layout(c=5, f=2)
    noise = _noise(layout)
    channel_perm = np.random.default_rng(7).permutation(5)
    inverse = np.argsort(channel_perm)
    once = permute_structured_noise(noise, layout, build_pair_permutation(5, channel_perm))
    twice = permute_structured_noise(once, layout, build_pair_permutation(5, inverse))
    assert np.allclose(twice.d, noise.d)
    assert np.allclose(np.abs(twice.u), np.abs(noise.u))


# --------------------------------------------------------------------------- #
# drawing permutations and locating the observed value
# --------------------------------------------------------------------------- #


def test_draws_are_distinct_deterministic_and_exclude_identity() -> None:
    a = random_channel_permutations(8, 25, seed=0)
    b = random_channel_permutations(8, 25, seed=0)
    assert [x.tolist() for x in a] == [x.tolist() for x in b]
    assert len({x.tobytes() for x in a}) == 25
    identity = np.arange(8, dtype=np.int64).tobytes()
    assert all(x.tobytes() != identity for x in a)


def test_null_position_flags_an_extreme_observation() -> None:
    null = np.random.default_rng(0).normal(loc=1.0, scale=0.05, size=500)
    extreme = null_position(5.0, null)
    typical = null_position(1.0, null)
    assert extreme["p_two_sided"] < 0.01
    assert not extreme["inside_null_range"]
    assert typical["p_two_sided"] > 0.5
    assert typical["inside_null_range"]


def test_null_p_value_is_never_zero() -> None:
    null = np.random.default_rng(1).normal(size=99)
    assert null_position(1e9, null)["p_two_sided"] == pytest.approx(1.0 / 100.0)
