"""Likelihood machinery for the covariance candidates, checked against dense algebra.

``solve``, ``log_det`` and ``mahalanobis`` exist so that a covariance model can be
scored out of sample. Every one of them is verified here against an explicitly
formed dense matrix, because a Woodbury or Cholesky slip would not announce
itself -- it would produce a finite, plausible, wrong held-out likelihood.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.evaluation.noise_covariance import (
    BlockDiagonalNoise,
    CsdFeatureLayout,
    StructuredNoise,
    dead_feature_mask,
    estimate_frequency_blocked_noise,
    frequency_block_indices,
    whitened_fisher,
)


def _noise(n: int = 40, r: int = 4, scale: float = 0.7, seed: int = 0) -> StructuredNoise:
    rng = np.random.default_rng(seed)
    return StructuredNoise(
        d=rng.uniform(0.2, 2.0, size=n),
        u=rng.normal(scale=0.4, size=(n, r)),
        scale=scale,
    )


def _dense(noise: StructuredNoise) -> np.ndarray:
    return noise.scale**2 * (np.diag(noise.d) + noise.u @ noise.u.T)


# --------------------------------------------------------------------------- #
# StructuredNoise
# --------------------------------------------------------------------------- #


def test_solve_matches_dense_inverse() -> None:
    noise = _noise()
    rng = np.random.default_rng(1)
    y = rng.normal(size=(noise.n_features, 3))
    assert np.allclose(noise.solve(y), np.linalg.solve(_dense(noise), y))


def test_solve_accepts_a_vector() -> None:
    noise = _noise()
    y = np.random.default_rng(2).normal(size=noise.n_features)
    got = noise.solve(y)
    assert got.shape == (noise.n_features,)
    assert np.allclose(got, np.linalg.solve(_dense(noise), y))


def test_log_det_matches_dense() -> None:
    noise = _noise()
    _, expected = np.linalg.slogdet(_dense(noise))
    assert noise.log_det() == pytest.approx(expected, rel=1e-10)


def test_log_det_of_isotropic_is_analytic() -> None:
    n, sigma = 17, 0.35
    noise = StructuredNoise.isotropic(n, sigma)
    assert noise.log_det() == pytest.approx(2.0 * n * np.log(sigma), rel=1e-12)


def test_mahalanobis_matches_dense() -> None:
    noise = _noise()
    y = np.random.default_rng(3).normal(size=(noise.n_features, 5))
    expected = np.einsum("ij,ij->j", y, np.linalg.solve(_dense(noise), y))
    assert np.allclose(noise.mahalanobis(y), expected)


def test_rescaled_changes_only_the_scale() -> None:
    noise = _noise()
    other = noise.rescaled(2.0 * noise.scale)
    assert np.allclose(other.d, noise.d) and np.allclose(other.u, noise.u)
    assert np.allclose(
        other.solve(np.ones(noise.n_features)), noise.solve(np.ones(noise.n_features)) / 4.0
    )


def test_solve_rejects_wrong_dimension() -> None:
    with pytest.raises(ValueError, match="rows"):
        _noise().solve(np.ones(7))


# --------------------------------------------------------------------------- #
# BlockDiagonalNoise
# --------------------------------------------------------------------------- #


def _block_noise(sizes=(5, 3, 4), scale: float = 1.3, seed: int = 0) -> BlockDiagonalNoise:
    rng = np.random.default_rng(seed)
    blocks, indices, offset = [], [], 0
    for size in sizes:
        a = rng.normal(size=(size, size))
        cov = a @ a.T + size * np.eye(size)
        blocks.append(np.linalg.cholesky(cov))
        indices.append(np.arange(offset, offset + size, dtype=np.int64))
        offset += size
    return BlockDiagonalNoise(blocks=tuple(blocks), indices=tuple(indices), scale=scale)


def _block_dense(noise: BlockDiagonalNoise) -> np.ndarray:
    n = noise.n_features
    out = np.zeros((n, n))
    for chol, idx in zip(noise.blocks, noise.indices, strict=True):
        out[np.ix_(idx, idx)] = chol @ chol.T
    return noise.scale**2 * out


def test_block_solve_matches_dense() -> None:
    noise = _block_noise()
    y = np.random.default_rng(4).normal(size=(noise.n_features, 3))
    assert np.allclose(noise.solve(y), np.linalg.solve(_block_dense(noise), y))


def test_block_log_det_matches_dense() -> None:
    noise = _block_noise()
    _, expected = np.linalg.slogdet(_block_dense(noise))
    assert noise.log_det() == pytest.approx(expected, rel=1e-10)


def test_block_whitened_fisher_matches_dense() -> None:
    noise = _block_noise()
    jac = np.random.default_rng(5).normal(size=(noise.n_features, 6))
    expected = jac.T @ np.linalg.solve(_block_dense(noise), jac)
    got = noise.whitened_fisher(jac)
    assert np.allclose(got, 0.5 * (expected + expected.T))


def test_block_whitened_fisher_is_symmetric_psd() -> None:
    noise = _block_noise()
    jac = np.random.default_rng(6).normal(size=(noise.n_features, 6))
    fisher = noise.whitened_fisher(jac)
    assert np.allclose(fisher, fisher.T)
    assert np.linalg.eigvalsh(fisher).min() > -1e-9


def test_block_rejects_overlapping_indices() -> None:
    chol = np.eye(2)
    with pytest.raises(ValueError, match="overlap"):
        BlockDiagonalNoise(
            blocks=(chol, chol),
            indices=(np.array([0, 1]), np.array([1, 2])),
            scale=1.0,
        )


def test_block_rejects_size_mismatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        BlockDiagonalNoise(blocks=(np.eye(3),), indices=(np.array([0, 1]),), scale=1.0)


# --------------------------------------------------------------------------- #
# a block-diagonal fit reduces to the isotropic baseline in the right limit
# --------------------------------------------------------------------------- #


def test_frequency_blocks_partition_the_features() -> None:
    layout = CsdFeatureLayout(n_channels=4, n_freqs=6, order="pair_major")
    blocks = frequency_block_indices(layout)
    assert len(blocks) == layout.n_freqs
    flat = np.concatenate(blocks)
    assert np.array_equal(np.sort(flat), np.arange(layout.n_features))
    assert all(b.size == 2 * layout.n_pairs for b in blocks)


def test_frequency_blocks_work_for_both_layout_orders() -> None:
    for order in ("pair_major", "freq_major"):
        layout = CsdFeatureLayout(n_channels=3, n_freqs=5, order=order)  # type: ignore[arg-type]
        flat = np.concatenate(frequency_block_indices(layout))
        assert np.array_equal(np.sort(flat), np.arange(layout.n_features))


def test_full_shrinkage_gives_a_diagonal_covariance() -> None:
    layout = CsdFeatureLayout(n_channels=3, n_freqs=4, order="pair_major")
    rng = np.random.default_rng(7)
    feats = rng.normal(size=(200, layout.n_features))
    noise, _ = estimate_frequency_blocked_noise(
        feats,
        layout=layout,
        scale=1.0,
        shrinkage=1.0,
        alive=~dead_feature_mask(layout),
    )
    dense = _block_dense(noise)
    off = dense - np.diag(np.diag(dense))
    assert np.abs(off).max() < 1e-12


def test_zero_shrinkage_recovers_the_sample_covariance_within_a_block() -> None:
    layout = CsdFeatureLayout(n_channels=3, n_freqs=2, order="pair_major")
    rng = np.random.default_rng(8)
    feats = rng.normal(size=(500, layout.n_features))
    noise, _ = estimate_frequency_blocked_noise(
        feats,
        layout=layout,
        scale=1.0,
        shrinkage=0.0,
        alive=np.ones(layout.n_features, bool),
    )
    idx = frequency_block_indices(layout)[0]
    centred = feats[:, idx] - feats[:, idx].mean(axis=0)
    expected = (centred.T @ centred) / (feats.shape[0] - 1)
    got = noise.blocks[0] @ noise.blocks[0].T
    # up to the unit-mean-diagonal normalisation and the jitter
    ratio = got / expected
    assert np.allclose(ratio, ratio[0, 0], rtol=1e-6)


def test_dead_features_do_not_destabilise_the_solve() -> None:
    layout = CsdFeatureLayout(n_channels=4, n_freqs=3, order="pair_major")
    dead = dead_feature_mask(layout)
    rng = np.random.default_rng(9)
    feats = rng.normal(size=(300, layout.n_features))
    feats[:, dead] = 0.0
    noise, diagnostics = estimate_frequency_blocked_noise(
        feats,
        layout=layout,
        scale=1.0,
        shrinkage=0.1,
        alive=~dead,
    )
    assert diagnostics["n_dead_features"] == float(dead.sum())
    y = rng.normal(size=noise.n_features)
    assert np.all(np.isfinite(noise.solve(y)))
    assert np.isfinite(noise.log_det())


def test_block_noise_reduces_to_isotropic_fisher_when_covariance_is_identity() -> None:
    """A block model that happens to be sigma^2 I must reproduce the baseline."""

    n, sigma = 12, 0.6
    blocks = (np.eye(6), np.eye(6))
    indices = (np.arange(6, dtype=np.int64), np.arange(6, 12, dtype=np.int64))
    block = BlockDiagonalNoise(blocks=blocks, indices=indices, scale=sigma)
    jac = np.random.default_rng(10).normal(size=(n, 5))
    expected = whitened_fisher(jac, StructuredNoise.isotropic(n, sigma))
    assert np.allclose(block.whitened_fisher(jac), expected)


# --------------------------------------------------------------------------- #
# marginal, not conditional
# --------------------------------------------------------------------------- #


def test_structured_marginal_matches_dense_submatrix() -> None:
    noise = _noise(n=30, r=3)
    idx = np.array([1, 4, 9, 20, 27])
    assert np.allclose(noise.marginal(idx), _dense(noise)[np.ix_(idx, idx)])


def test_block_marginal_matches_dense_submatrix() -> None:
    noise = _block_noise(sizes=(6, 5, 4))
    idx = np.array([0, 2, 7, 8, 12, 14])
    assert np.allclose(noise.marginal(idx), _block_dense(noise)[np.ix_(idx, idx)])


def test_marginal_is_not_the_conditional() -> None:
    """The bug this guards against erased exactly the structure being measured.

    ``inv((Sigma^-1)[A, A])`` is the covariance of A *given* the complement, not
    the marginal. For a subset that omits correlated neighbours the two differ
    sharply, and the conditional form reports near-zero correlation for a model
    that in fact predicts a great deal.
    """

    noise = _noise(n=30, r=3)
    idx = np.array([1, 4, 9, 20, 27])
    basis = np.zeros((noise.n_features, idx.size))
    basis[idx, np.arange(idx.size)] = 1.0
    conditional = np.linalg.inv(noise.solve(basis)[idx])
    assert not np.allclose(noise.marginal(idx), conditional, rtol=1e-3)


def test_block_marginal_preserves_within_block_correlation() -> None:
    """A subset inside one block must retain that block's off-diagonal structure."""

    noise = _block_noise(sizes=(8, 8))
    idx = np.array([0, 1, 2, 3])  # all inside the first block
    marginal = noise.marginal(idx)
    sd = np.sqrt(np.diag(marginal))
    corr = marginal / np.outer(sd, sd)
    off = corr[~np.eye(4, dtype=bool)]
    assert np.abs(off).mean() > 0.05


# --------------------------------------------------------------------------- #
# the Fisher is invariant to a global rescaling of the observable
# --------------------------------------------------------------------------- #


def test_isotropic_fisher_is_invariant_to_observable_rescaling() -> None:
    """Rescaling the observable cannot change the certificate.

    The project's convention sets ``sigma = std(g) / 40`` from the observable
    itself, so multiplying ``g`` by any constant multiplies both ``J`` and
    ``sigma`` by that constant and leaves ``F = J' J / sigma^2`` untouched. This
    is what licenses an arbitrary lead-field scaling convention.

    The invariance does not depend on how the observable scales with the lead
    field. A CSD observable is *quadratic* in the lead field, not linear --
    measured exponent 2.000000 comparing the frobenius-matched and raw-BEM runs --
    but the exponent never enters, because sigma is derived from g rather than
    from L.
    """

    rng = np.random.default_rng(11)
    jac = rng.normal(size=(200, 12))
    sigma = 0.37
    base = whitened_fisher(jac, StructuredNoise.isotropic(jac.shape[0], sigma))
    for factor in (1e-4, 3.0, 206.768804, 42753.33):
        scaled = whitened_fisher(
            factor * jac, StructuredNoise.isotropic(jac.shape[0], factor * sigma)
        )
        assert np.allclose(scaled, base, rtol=1e-10, atol=0.0), f"failed at {factor}"


def test_structured_fisher_is_invariant_to_observable_rescaling() -> None:
    """The same invariance must hold for a non-isotropic noise shape."""

    rng = np.random.default_rng(12)
    jac = rng.normal(size=(200, 12))
    shape_d = rng.uniform(0.3, 2.0, size=200)
    shape_u = rng.normal(scale=0.3, size=(200, 4))
    base = whitened_fisher(jac, StructuredNoise(d=shape_d, u=shape_u, scale=0.37))
    for factor in (1e-3, 5.0, 1234.5):
        scaled = whitened_fisher(
            factor * jac, StructuredNoise(d=shape_d, u=shape_u, scale=factor * 0.37)
        )
        assert np.allclose(scaled, base, rtol=1e-10, atol=0.0), f"failed at {factor}"
