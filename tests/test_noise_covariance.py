"""Tests for the structured CSD noise covariance and the whitened Fisher matrix.

These are deliberately adversarial in the same spirit as the log-contrast tests.
The Woodbury identity and the layout bridge are both places where a silent error
would change every directional claim in the project without breaking anything
visible, so each is checked against an independent construction:

* the whitened Fisher is checked against a dense ``J' inv(Sigma) J``;
* the layout round-trip is checked against an explicit index computation, and the
  frequency/pair transpose between the model and empirical orderings is pinned;
* the dead-feature mask is checked against the actual Hermitian structure of a
  CSD built from random data, not against itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.evaluation.noise_covariance import (
    CsdFeatureLayout,
    StructuredNoise,
    dead_feature_mask,
    estimate_structured_noise,
    resample_over_frequency,
    whitened_fisher,
)

# --------------------------------------------------------------------------- #
# Woodbury: the whitened Fisher must equal the dense computation
# --------------------------------------------------------------------------- #


def test_whitened_fisher_matches_dense_inverse() -> None:
    rng = np.random.default_rng(0)
    n, p, r = 60, 7, 4
    jac = rng.normal(size=(n, p))
    d = rng.uniform(0.2, 3.0, size=n)
    u = rng.normal(size=(n, r)) * 0.7
    noise = StructuredNoise(d=d, u=u, scale=1.7)

    got = whitened_fisher(jac, noise)

    sigma = noise.scale**2 * (np.diag(d) + u @ u.T)
    expected = jac.T @ np.linalg.solve(sigma, jac)

    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-11)


def test_whitened_fisher_reduces_to_the_isotropic_case() -> None:
    """`sigma^2 I` must reproduce `J'J / sigma^2` exactly — the existing baseline."""

    rng = np.random.default_rng(1)
    jac = rng.normal(size=(40, 5))
    sigma = 0.37
    noise = StructuredNoise.isotropic(40, sigma)

    np.testing.assert_allclose(
        whitened_fisher(jac, noise), jac.T @ jac / sigma**2, rtol=1e-12, atol=1e-14
    )


def test_whitened_fisher_is_symmetric_psd() -> None:
    rng = np.random.default_rng(2)
    noise = StructuredNoise(
        d=rng.uniform(0.5, 2.0, size=50),
        u=rng.normal(size=(50, 3)),
        scale=1.0,
    )
    fisher = whitened_fisher(rng.normal(size=(50, 6)), noise)
    np.testing.assert_allclose(fisher, fisher.T, rtol=0, atol=1e-12)
    assert np.linalg.eigvalsh(fisher).min() > -1e-9


def test_whitening_downweights_the_common_mode() -> None:
    """A direction aligned with the dominant noise mode must lose information.

    This is the substantive reason the correction's direction is not predictable:
    whitening suppresses the common-mode amplitude fluctuation, so a target that
    lives along it is penalised while an orthogonal target is not.
    """

    rng = np.random.default_rng(3)
    n = 80
    common = rng.normal(size=(n, 1))
    common /= np.linalg.norm(common)
    orthogonal = rng.normal(size=n)
    orthogonal -= common[:, 0] * (orthogonal @ common[:, 0])
    orthogonal /= np.linalg.norm(orthogonal)

    jac = np.stack([common[:, 0], orthogonal], axis=1)  # [n, 2]
    strong_mode = common * np.sqrt(20.0)
    noise = StructuredNoise(d=np.ones(n), u=strong_mode, scale=1.0)

    iso = whitened_fisher(jac, StructuredNoise.isotropic(n, 1.0))
    whitened = whitened_fisher(jac, noise)

    # Parameter 0 lies along the noise mode; parameter 1 is orthogonal to it.
    assert whitened[0, 0] < 0.1 * iso[0, 0]
    np.testing.assert_allclose(whitened[1, 1], iso[1, 1], rtol=1e-8)


# --------------------------------------------------------------------------- #
# Layout: the model and empirical orderings are transposes of each other
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("order", ["freq_major", "pair_major"])
def test_layout_round_trip(order: str) -> None:
    layout = CsdFeatureLayout(n_channels=4, n_freqs=6, order=order)  # type: ignore[arg-type]
    values = np.arange(layout.n_features, dtype=np.float64)
    np.testing.assert_array_equal(layout.from_pair_freq(layout.as_pair_freq(values)), values)


def test_layout_orderings_are_transposes() -> None:
    """Pin the nesting: model is freq-major, empirical is pair-major."""

    n_ch, n_f = 3, 5
    model = CsdFeatureLayout(n_channels=n_ch, n_freqs=n_f, order="freq_major")
    empirical = CsdFeatureLayout(n_channels=n_ch, n_freqs=n_f, order="pair_major")
    n_pairs = model.n_pairs

    # A value that encodes (pair, freq) so scrambling is detectable.
    grid = np.zeros((2, n_pairs, n_f))
    for pair in range(n_pairs):
        for f in range(n_f):
            grid[0, pair, f] = 100 * pair + f

    model_flat = model.from_pair_freq(grid)
    emp_flat = empirical.from_pair_freq(grid)

    # Model: index = f * n_pairs + pair. Empirical: index = pair * n_f + f.
    assert model_flat[2 * n_pairs + 1] == 100 * 1 + 2
    assert emp_flat[1 * n_f + 2] == 100 * 1 + 2
    # They genuinely differ, so a bridge that ignores the order is wrong.
    assert not np.array_equal(model_flat, emp_flat)


def test_layout_matches_the_model_observable_construction() -> None:
    """Reproduce `_eeg_to_observable`'s csd branch and check the index algebra."""

    rng = np.random.default_rng(4)
    n_f, n_ch = 5, 4
    spectra = rng.normal(size=(n_f, n_ch)) + 1j * rng.normal(size=(n_f, n_ch))
    csd = spectra[:, :, None] * np.conj(spectra[:, None, :])  # [F, C, C]
    iu = np.triu_indices(n_ch, 0)
    csd_flat = csd[:, iu[0], iu[1]]  # [F, pairs]
    observable = np.concatenate([csd_flat.real.reshape(-1), csd_flat.imag.reshape(-1)])

    layout = CsdFeatureLayout(n_channels=n_ch, n_freqs=n_f, order="freq_major")
    assert observable.size == layout.n_features
    blocked = layout.as_pair_freq(observable)  # [2, pairs, freqs]
    np.testing.assert_allclose(blocked[0], csd_flat.real.T)
    np.testing.assert_allclose(blocked[1], csd_flat.imag.T)


def test_layout_matches_the_empirical_observable_construction() -> None:
    """Reproduce `run_hbn_noise_anchor._feature_vector_per_window`'s ordering."""

    rng = np.random.default_rng(5)
    n_f, n_ch = 5, 4
    spectra = rng.normal(size=(n_ch, n_f)) + 1j * rng.normal(size=(n_ch, n_f))
    csd = spectra[:, None, :] * np.conj(spectra[None, :, :])  # [C, C, F]
    iu = np.triu_indices(n_ch, 0)
    v = csd[iu[0], iu[1], :]  # [pairs, F]
    features = np.concatenate([v.real.ravel(), v.imag.ravel()])

    layout = CsdFeatureLayout(n_channels=n_ch, n_freqs=n_f, order="pair_major")
    assert features.size == layout.n_features
    blocked = layout.as_pair_freq(features)
    np.testing.assert_allclose(blocked[0], v.real)
    np.testing.assert_allclose(blocked[1], v.imag)


# --------------------------------------------------------------------------- #
# Dead features
# --------------------------------------------------------------------------- #


def test_dead_mask_matches_the_hermitian_structure_of_a_real_csd() -> None:
    """The mask must land exactly on the identically-zero imaginary features."""

    rng = np.random.default_rng(6)
    n_f, n_ch = 7, 5
    spectra = rng.normal(size=(n_f, n_ch)) + 1j * rng.normal(size=(n_f, n_ch))
    csd = spectra[:, :, None] * np.conj(spectra[:, None, :])
    iu = np.triu_indices(n_ch, 0)
    csd_flat = csd[:, iu[0], iu[1]]
    observable = np.concatenate([csd_flat.real.reshape(-1), csd_flat.imag.reshape(-1)])

    layout = CsdFeatureLayout(n_channels=n_ch, n_freqs=n_f, order="freq_major")
    mask = dead_feature_mask(layout)

    np.testing.assert_allclose(observable[mask], 0.0, atol=1e-12)
    assert np.all(np.abs(observable[~mask]) > 0.0)
    assert mask.sum() == n_ch * n_f


def test_dead_fraction_is_about_six_percent_at_sixteen_channels() -> None:
    layout = CsdFeatureLayout(n_channels=16, n_freqs=44, order="freq_major")
    mask = dead_feature_mask(layout)
    assert mask.sum() == 16 * 44
    assert 0.058 < mask.mean() < 0.060


# --------------------------------------------------------------------------- #
# Estimation
# --------------------------------------------------------------------------- #


def test_estimator_recovers_a_planted_common_mode() -> None:
    rng = np.random.default_rng(7)
    n, k = 120, 400
    loading = rng.uniform(0.5, 1.5, size=n)
    common = rng.normal(size=(k, 1))
    features = common @ loading[None, :] * 3.0 + rng.normal(size=(k, n)) * 0.4

    noise, diag = estimate_structured_noise(features, rank=1, scale=1.0)

    assert diag["leading_eigenvalue_share"] > 0.8
    # The recovered factor must be collinear with the planted loading.
    recovered = noise.u[:, 0]
    norms = np.linalg.norm(recovered) * np.linalg.norm(loading)
    cosine = abs(float(recovered @ loading) / norms)
    assert cosine > 0.99


def test_estimator_normalises_the_shape_to_unit_mean_diagonal() -> None:
    rng = np.random.default_rng(8)
    features = rng.normal(size=(200, 30)) * rng.uniform(1.0, 50.0, size=30)
    noise, _ = estimate_structured_noise(features, rank=3, scale=2.5)
    shape_diagonal = noise.d + np.einsum("ij,ij->i", noise.u, noise.u)
    assert abs(float(shape_diagonal.mean()) - 1.0) < 1e-10
    # All physical scale must live in `scale`.
    assert abs(float(noise.diagonal().mean()) - 2.5**2) < 1e-8


def test_estimator_keeps_dead_features_invertible() -> None:
    rng = np.random.default_rng(9)
    n = 40
    features = rng.normal(size=(150, n))
    alive = np.ones(n, dtype=bool)
    alive[[3, 11, 27]] = False
    features[:, ~alive] = 0.0

    noise, diag = estimate_structured_noise(features, rank=2, scale=1.0, alive=alive)

    assert diag["n_features_dropped"] >= 3
    assert np.all(noise.d > 0.0)  # D must stay invertible
    np.testing.assert_allclose(noise.u[~alive], 0.0, atol=0)


def test_estimator_rejects_rank_at_or_above_window_count() -> None:
    rng = np.random.default_rng(10)
    with pytest.raises(ValueError, match="must be <"):
        estimate_structured_noise(rng.normal(size=(8, 20)), rank=8, scale=1.0)


# --------------------------------------------------------------------------- #
# Grid bridge
# --------------------------------------------------------------------------- #


def test_resample_preserves_a_frequency_constant_shape() -> None:
    """A shape that does not vary with frequency must survive resampling intact."""

    n_ch, n_src, n_tgt = 4, 21, 11
    src = CsdFeatureLayout(n_channels=n_ch, n_freqs=n_src, order="pair_major")
    tgt = CsdFeatureLayout(n_channels=n_ch, n_freqs=n_tgt, order="freq_major")

    rng = np.random.default_rng(11)
    per_pair = rng.uniform(0.5, 2.0, size=(2, src.n_pairs, 1))
    d_block = np.repeat(per_pair, n_src, axis=2)
    noise = StructuredNoise(
        d=src.from_pair_freq(d_block),
        u=np.zeros((src.n_features, 0)),
        scale=1.0,
    )

    out = resample_over_frequency(
        noise,
        source_layout=src,
        source_freqs=np.linspace(1.0, 45.0, n_src),
        target_layout=tgt,
        target_freqs=np.linspace(1.0, 45.0, n_tgt),
    )

    got = tgt.as_pair_freq(out.d)
    dead = tgt.as_pair_freq(dead_feature_mask(tgt).astype(np.float64)) > 0.5
    # Up to the unit-mean-diagonal renormalisation, and ignoring dead features.
    ratio = got[~dead] / np.repeat(per_pair, n_tgt, axis=2)[~dead]
    assert float(ratio.std()) < 1e-9


def test_resample_requires_matching_channel_counts() -> None:
    src = CsdFeatureLayout(n_channels=4, n_freqs=5, order="pair_major")
    tgt = CsdFeatureLayout(n_channels=8, n_freqs=5, order="freq_major")
    noise = StructuredNoise.isotropic(src.n_features, 1.0)
    with pytest.raises(ValueError, match="channel counts must match"):
        resample_over_frequency(
            noise,
            source_layout=src,
            source_freqs=np.linspace(1, 45, 5),
            target_layout=tgt,
            target_freqs=np.linspace(1, 45, 5),
        )


def test_resample_zeroes_dead_features_in_the_target() -> None:
    n_ch = 5
    src = CsdFeatureLayout(n_channels=n_ch, n_freqs=9, order="pair_major")
    tgt = CsdFeatureLayout(n_channels=n_ch, n_freqs=13, order="freq_major")
    rng = np.random.default_rng(12)
    noise = StructuredNoise(
        d=rng.uniform(0.5, 2.0, size=src.n_features),
        u=rng.normal(size=(src.n_features, 2)) * 0.3,
        scale=1.0,
    )
    out = resample_over_frequency(
        noise,
        source_layout=src,
        source_freqs=np.linspace(1.0, 45.0, 9),
        target_layout=tgt,
        target_freqs=np.linspace(1.0, 45.0, 13),
    )
    dead = dead_feature_mask(tgt)
    np.testing.assert_allclose(out.u[dead], 0.0, atol=0)
    assert np.all(out.d[dead] > 0.0)
