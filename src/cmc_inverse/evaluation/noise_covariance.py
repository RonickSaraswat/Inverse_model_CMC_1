"""Structured CSD noise covariance and the whitened Fisher matrix.

Why this exists
---------------
Every certificate result so far assumed ``Sigma_y = sigma^2 I`` on the CSD feature
vector. Measured on the HBN resting recordings, that assumption is badly violated:
the sample correlation between features has mean absolute value ~0.48, the leading
eigenvalue of the correlation matrix carries ~47 % of its trace, and the top ten
carry ~99 %. The structure is a dominant common-mode amplitude fluctuation across
windows plus a handful of secondary modes.

(The Ledoit-Wolf estimate in ``run_hbn_noise_anchor`` reports a mean off-diagonal
correlation of 0.004 and must **not** be read as evidence of diagonality: it shrinks
toward an isotropic target ``mu I`` while the CSD feature variances span more than
forty orders of magnitude, which inflates the small-variance diagonals and crushes
the apparent correlations by a factor of ~100.)

Since ``F = J' Sigma_y^-1 J`` and a non-isotropic ``Sigma_y`` *rotates* the Fisher
eigenbasis rather than merely rescaling it, every directional claim in the project
is conditional on getting this right.

What is implemented
-------------------
``Sigma_y = scale^2 * (diag(d) + U U')`` with ``rank(U) = r`` small. This is
estimable (``r << K`` windows), needs no arbitrary structural assumption beyond the
rank, and inverts in closed form by Woodbury, so the whitened Fisher matrix costs
one ``[n, p]`` scaling plus an ``r x r`` solve.

The direction of the correction is **not** predictable in advance. The dominant
mode is a global amplitude fluctuation, which is largely a nuisance scale rather
than a parameter-discriminating direction; whitening downweights it, so proper
whitening may *increase* effective information rather than decrease it.

The two feature layouts are transposes of each other
----------------------------------------------------
This is the trap in bridging empirical to model grids, and it is silent if missed.

* the model observable (``fisher_information._eeg_to_observable``) builds
  ``csd[F, C, C] -> [F, pairs] -> reshape(-1)``, so features are **frequency-major**:
  ``index = f * n_pairs + pair``;
* the empirical vector (``run_hbn_noise_anchor._feature_vector_per_window``) builds
  ``csd[C, C, F] -> [pairs, F] -> ravel()``, so features are **pair-major**:
  ``index = pair * n_freqs + f``.

Both then concatenate ``[real..., imag...]`` and both use ``triu_indices(C, C, 0)``,
so the pair ordering agrees; only the nesting differs. :class:`CsdFeatureLayout`
carries the ordering explicitly so a bridge cannot scramble the two.

Structurally dead features
--------------------------
The CSD is Hermitian, so the imaginary parts of its diagonal entries are identically
zero. That is ``C`` of the ``C(C+1)`` real features in every frequency block -- about
6 % of the observable at ``C = 16``. They carry no information (their Jacobian rows
are zero), but they inflate the observable dimension, and in the empirical vector
they appear as near-zero-variance features that distort per-feature statistics.
:func:`dead_feature_mask` identifies them from the construction rather than by
thresholding a variance, so the answer is exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "BlockDiagonalNoise",
    "CsdFeatureLayout",
    "StructuredNoise",
    "dead_feature_mask",
    "estimate_structured_noise",
    "frequency_block_indices",
    "resample_over_frequency",
    "whitened_fisher",
]

FeatureOrder = Literal["freq_major", "pair_major"]

# Floor on the residual (uniqueness) variance in correlation space. Without it a
# feature whose variance is fully explained by the common modes would give a
# singular D and an unusable D^-1.
_RESIDUAL_FLOOR: float = 1e-3


@dataclass(frozen=True)
class CsdFeatureLayout:
    """Describes how a CSD feature vector is laid out.

    Attributes:
        n_channels: number of channels ``C``; pairs are ``triu_indices(C, C, 0)``.
        n_freqs: number of retained frequency bins ``F``.
        order: ``"freq_major"`` (model) or ``"pair_major"`` (empirical).
    """

    n_channels: int
    n_freqs: int
    order: FeatureOrder

    def __post_init__(self) -> None:
        if self.n_channels < 1:
            raise ValueError(f"n_channels must be >= 1, got {self.n_channels}")
        if self.n_freqs < 1:
            raise ValueError(f"n_freqs must be >= 1, got {self.n_freqs}")
        if self.order not in ("freq_major", "pair_major"):
            raise ValueError(f"unknown feature order {self.order!r}")

    @property
    def n_pairs(self) -> int:
        return self.n_channels * (self.n_channels + 1) // 2

    @property
    def n_features(self) -> int:
        return 2 * self.n_pairs * self.n_freqs

    @property
    def diagonal_pair_indices(self) -> NDArray[np.int64]:
        """Positions within the pair axis that are CSD auto-spectra (c, c)."""

        rows, cols = np.triu_indices(self.n_channels, 0)
        return np.flatnonzero(rows == cols).astype(np.int64)

    def block_shape(self) -> tuple[int, int]:
        """``(slow, fast)`` axis lengths of one real/imag block under this order."""

        if self.order == "freq_major":
            return self.n_freqs, self.n_pairs
        return self.n_pairs, self.n_freqs

    def as_pair_freq(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Reshape a feature vector to ``[2, n_pairs, n_freqs]`` (part, pair, freq).

        Accepts ``[n_features]`` or ``[n_features, k]``; a trailing axis is kept.
        """

        arr = np.asarray(values, dtype=np.float64)
        if arr.shape[0] != self.n_features:
            raise ValueError(f"expected leading axis {self.n_features}, got {arr.shape[0]}")
        trailing = arr.shape[1:]
        slow, fast = self.block_shape()
        out = arr.reshape(2, slow, fast, *trailing)
        if self.order == "freq_major":  # (part, freq, pair) -> (part, pair, freq)
            out = np.swapaxes(out, 1, 2)
        return np.ascontiguousarray(out)

    def from_pair_freq(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        """Inverse of :meth:`as_pair_freq`."""

        arr = np.asarray(values, dtype=np.float64)
        expected = (2, self.n_pairs, self.n_freqs)
        if arr.shape[:3] != expected:
            raise ValueError(f"expected leading axes {expected}, got {arr.shape[:3]}")
        trailing = arr.shape[3:]
        out = np.swapaxes(arr, 1, 2) if self.order == "freq_major" else arr
        return np.ascontiguousarray(out.reshape(self.n_features, *trailing))


def dead_feature_mask(layout: CsdFeatureLayout) -> NDArray[np.bool_]:
    """``True`` where a feature is identically zero by Hermitian symmetry.

    These are the imaginary parts of the CSD auto-spectra. Derived from the
    construction, not from a variance threshold.
    """

    mask = np.zeros((2, layout.n_pairs, layout.n_freqs), dtype=bool)
    mask[1, layout.diagonal_pair_indices, :] = True  # imaginary block only
    flat: NDArray[np.bool_] = layout.from_pair_freq(mask.astype(np.float64)) > 0.5
    return flat


@dataclass(frozen=True)
class StructuredNoise:
    """``Sigma_y = scale**2 * (diag(d) + U @ U.T)``.

    ``d`` and ``U`` carry the dimensionless *shape*, normalised so that the mean
    diagonal of ``diag(d) + U U'`` is one. All physical scale lives in ``scale``,
    which keeps the project's existing ``sigma = signal_std / snr`` convention
    intact: setting ``scale = sigma`` and ``U = 0``, ``d = 1`` reproduces
    ``sigma^2 I`` exactly.

    Attributes:
        d: ``[n]`` strictly positive diagonal of the shape.
        u: ``[n, r]`` low-rank factor of the shape (``r`` may be 0).
        scale: positive scalar with the units of the observable.
    """

    d: NDArray[np.float64]
    u: NDArray[np.float64]
    scale: float

    def __post_init__(self) -> None:
        if self.d.ndim != 1:
            raise ValueError(f"d must be 1-D, got shape {self.d.shape}")
        if self.u.ndim != 2 or self.u.shape[0] != self.d.shape[0]:
            raise ValueError(f"u must be [n, r] matching d; got {self.u.shape}")
        if not np.all(np.isfinite(self.d)) or np.any(self.d <= 0.0):
            raise ValueError("d must be finite and strictly positive")
        if not np.all(np.isfinite(self.u)):
            raise ValueError("u must be finite")
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"scale must be finite and positive, got {self.scale}")

    @property
    def n_features(self) -> int:
        return int(self.d.shape[0])

    @property
    def rank(self) -> int:
        return int(self.u.shape[1])

    @classmethod
    def isotropic(cls, n_features: int, sigma: float) -> "StructuredNoise":
        """The ``sigma^2 I`` baseline, for like-for-like comparison."""

        return cls(
            d=np.ones(int(n_features), dtype=np.float64),
            u=np.zeros((int(n_features), 0), dtype=np.float64),
            scale=float(sigma),
        )

    def diagonal(self) -> NDArray[np.float64]:
        """Full diagonal of ``Sigma_y`` including the low-rank contribution."""

        out: NDArray[np.float64] = self.scale**2 * (self.d + np.einsum("ij,ij->i", self.u, self.u))
        return out

    def solve(self, y: NDArray[np.floating]) -> NDArray[np.float64]:
        """Return ``Sigma_y^-1 @ y`` by Woodbury, for ``y`` of shape ``[n]`` or ``[n, k]``.

        Never forms an ``n x n`` matrix. Needed for held-out likelihoods, which
        are the only evidence that a covariance model is *correct* rather than
        merely non-degenerate.
        """

        arr = np.asarray(y, dtype=np.float64)
        vector = arr.ndim == 1
        mat = arr.reshape(-1, 1) if vector else arr
        if mat.shape[0] != self.n_features:
            raise ValueError(
                f"y has {mat.shape[0]} rows but noise covers {self.n_features} features"
            )
        dinv_y = mat / self.d[:, None]
        if self.rank > 0:
            b = self.u / self.d[:, None]  # D^-1 U
            middle = np.eye(self.rank) + self.u.T @ b  # I + U' D^-1 U
            dinv_y = dinv_y - b @ np.linalg.solve(middle, self.u.T @ dinv_y)
        out = dinv_y / (self.scale**2)
        return out.reshape(-1) if vector else out

    def log_det(self) -> float:
        """``log |Sigma_y|`` via the matrix determinant lemma."""

        total = float(np.sum(np.log(self.d)))
        if self.rank > 0:
            b = self.u / self.d[:, None]
            middle = np.eye(self.rank) + self.u.T @ b
            sign, logdet = np.linalg.slogdet(middle)
            if sign <= 0.0:
                raise ValueError("I + U' D^-1 U is not positive definite")
            total += float(logdet)
        return total + 2.0 * self.n_features * float(np.log(self.scale))

    def mahalanobis(self, y: NDArray[np.floating]) -> NDArray[np.float64]:
        """Per-column ``y' Sigma_y^-1 y`` for ``y`` of shape ``[n, k]``."""

        arr = np.asarray(y, dtype=np.float64)
        mat = arr.reshape(-1, 1) if arr.ndim == 1 else arr
        return np.einsum("ij,ij->j", mat, self.solve(mat))

    def rescaled(self, scale: float) -> "StructuredNoise":
        return StructuredNoise(d=self.d, u=self.u, scale=float(scale))

    def restricted(self, keep: NDArray[np.bool_]) -> "StructuredNoise":
        """Exact marginal model on the kept features.

        For a diagonal-plus-low-rank covariance the marginal is again diagonal
        plus low-rank with the rows simply selected, so this is exact rather than
        an approximation.
        """

        mask = np.asarray(keep, dtype=bool)
        if mask.shape != (self.n_features,):
            raise ValueError(f"keep must have shape ({self.n_features},), got {mask.shape}")
        return StructuredNoise(d=self.d[mask], u=self.u[mask], scale=self.scale)

    def marginal(self, subset: NDArray[np.integer]) -> NDArray[np.float64]:
        """Exact marginal covariance ``Sigma[A, A]`` on ``subset``.

        Note this is the *marginal*, not the conditional. Inverting the
        corresponding block of the precision matrix would give
        ``Sigma_AA - Sigma_AB Sigma_BB^-1 Sigma_BA`` instead -- the covariance of
        A *given* the rest -- which removes precisely the shared structure a
        shape diagnostic is trying to measure.
        """

        idx = np.asarray(subset, dtype=np.int64)
        u = self.u[idx]
        return self.scale**2 * (np.diag(self.d[idx]) + u @ u.T)


def whitened_fisher(
    jacobian: NDArray[np.float64],
    noise: StructuredNoise,
) -> NDArray[np.float64]:
    """Return ``F = J' Sigma_y^-1 J`` for a diagonal-plus-low-rank ``Sigma_y``.

    Uses the Woodbury identity

        ``(D + U U')^-1 = D^-1 - D^-1 U (I_r + U' D^-1 U)^-1 U' D^-1``

    so that, with ``A = D^-1/2 J`` and ``B = D^-1/2 U``,

        ``F = (A'A - (A'B)(I_r + B'B)^-1 (A'B)') / scale^2``.

    Nothing of size ``n x n`` is ever formed: the cost is one ``[n, p]`` scaling,
    one ``[p, p]`` Gram matrix and an ``r x r`` solve.

    Args:
        jacobian: ``[n, p]`` observable Jacobian, ``d g / d theta``.
        noise: the structured covariance, with ``n`` matching the Jacobian.

    Returns:
        ``[p, p]`` symmetric positive-semidefinite Fisher matrix.
    """

    jac = np.asarray(jacobian, dtype=np.float64)
    if jac.ndim != 2:
        raise ValueError(f"jacobian must be 2-D [n, p], got shape {jac.shape}")
    if jac.shape[0] != noise.n_features:
        raise ValueError(
            f"jacobian has {jac.shape[0]} rows but noise covers {noise.n_features} features"
        )

    inv_sqrt_d = 1.0 / np.sqrt(noise.d)
    a = jac * inv_sqrt_d[:, None]  # [n, p]
    fisher = a.T @ a  # J' D^-1 J

    if noise.rank > 0:
        b = noise.u * inv_sqrt_d[:, None]  # [n, r]
        atb = a.T @ b  # [p, r]
        middle = np.eye(noise.rank, dtype=np.float64) + b.T @ b  # [r, r]
        fisher = fisher - atb @ np.linalg.solve(middle, atb.T)

    fisher = fisher / (noise.scale**2)
    return np.asarray(0.5 * (fisher + fisher.T), dtype=np.float64)


def estimate_structured_noise(
    features: NDArray[np.float64],
    *,
    rank: int,
    scale: float,
    alive: NDArray[np.bool_] | None = None,
    variance_floor_ratio: float = 1e-12,
    residual_floor: float = _RESIDUAL_FLOOR,
) -> tuple[StructuredNoise, dict[str, float]]:
    """Fit ``diag(d) + U U'`` to per-window CSD features.

    The fit is done in **correlation space**, which is what makes it well posed
    here: the raw feature variances span more than forty orders of magnitude, so
    any isotropic-target shrinkage (Ledoit-Wolf included) is dominated by the
    scale disparity rather than by the correlation structure.

    The decomposition never forms an ``n x n`` matrix. With ``K`` windows and
    ``K << n`` the top ``r`` eigenvectors of the correlation matrix come from an
    economy SVD of the standardised window matrix.

    Args:
        features: ``[K, n]`` real feature vectors, one row per window. If several
            recordings are pooled, standardise each within-recording first so that
            between-recording scale differences do not masquerade as a common mode.
        rank: number of retained modes ``r``.
        scale: the physical noise scale to attach (``sigma``).
        residual_floor: lower bound on the residual (uniqueness) variance in
            correlation space. This matters when the retained modes explain almost
            all of a feature's variance: the floor then sets ``D``, and since the
            whitened Fisher uses ``D^-1`` it can amplify that feature by up to
            ``1 / residual_floor``. A run where many features sit at the floor is
            reporting the floor, not the data, so the count is returned.
        alive: optional ``[n]`` mask; ``False`` entries are structurally dead and
            receive ``d = 1``, ``U = 0`` (they contribute nothing, since their
            Jacobian rows vanish, but must not produce a singular ``D``).
        variance_floor_ratio: features whose variance falls below this fraction of
            the median alive variance are treated as dead.

    Returns:
        ``(noise, diagnostics)``.
    """

    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"features must be [K, n], got shape {x.shape}")
    n_windows, n_features = x.shape
    if n_windows < 3:
        raise ValueError(f"need at least 3 windows to estimate a covariance, got {n_windows}")
    if rank < 0:
        raise ValueError(f"rank must be >= 0, got {rank}")
    if rank >= n_windows:
        raise ValueError(
            f"rank {rank} must be < number of windows {n_windows}; "
            "the sample correlation has at most K-1 non-trivial modes"
        )

    variances = x.var(axis=0, ddof=1)
    keep = np.ones(n_features, dtype=bool) if alive is None else np.asarray(alive, dtype=bool)
    if keep.shape != (n_features,):
        raise ValueError(f"alive must have shape ({n_features},), got {keep.shape}")
    positive = variances > 0.0
    if not np.any(keep & positive):
        raise ValueError("no feature has positive variance among the alive set")
    median_var = float(np.median(variances[keep & positive]))
    keep = keep & (variances > variance_floor_ratio * median_var)

    d = np.ones(n_features, dtype=np.float64)
    u = np.zeros((n_features, rank), dtype=np.float64)

    sd = np.sqrt(variances[keep])
    z = (x[:, keep] - x[:, keep].mean(axis=0)) / sd
    n_keep = int(keep.sum())

    # z = W S V', so corr = V (S^2/(K-1)) V'. Only the top `rank` modes are needed,
    # and a full economy SVD would materialise V' at [min(K, n), n] -- gigabytes at
    # the sizes here. A randomized SVD returns exactly what is used.
    effective_rank = int(min(rank, n_windows - 1, n_keep))
    if effective_rank > 0:
        if effective_rank < min(n_windows, n_keep) // 4:
            from sklearn.utils.extmath import randomized_svd

            _, singular, vt = randomized_svd(
                z, n_components=effective_rank, n_oversamples=10, random_state=0
            )
        else:
            _, singular, vt = np.linalg.svd(z, full_matrices=False)
        top_eigenvalues = (singular[:effective_rank] ** 2) / (n_windows - 1)
        loadings = vt[:effective_rank].T * np.sqrt(top_eigenvalues)  # [n_keep, r]
    else:
        top_eigenvalues = np.zeros(0, dtype=np.float64)
        loadings = np.zeros((n_keep, 0), dtype=np.float64)

    # The correlation matrix has unit diagonal, so its trace is exactly n_keep.
    # No further eigenvalues are needed to express the retained variance share.
    trace = float(n_keep)

    communality = np.einsum("ij,ij->i", loadings, loadings)
    raw_residual = 1.0 - communality
    residual = np.clip(raw_residual, residual_floor, None)
    at_floor = int(np.sum(raw_residual <= residual_floor))

    d[keep] = residual * variances[keep]
    if effective_rank > 0:
        u[np.ix_(keep, np.arange(effective_rank))] = loadings * sd[:, None]

    # Normalise the shape to unit mean diagonal so that `scale` carries the units.
    total_diagonal = d + np.einsum("ij,ij->i", u, u)
    mean_diagonal = float(total_diagonal.mean())
    if not np.isfinite(mean_diagonal) or mean_diagonal <= 0.0:
        raise ValueError("estimated covariance has a non-positive mean diagonal")
    d = d / mean_diagonal
    u = u / np.sqrt(mean_diagonal)

    diagnostics = {
        "n_windows": float(n_windows),
        "n_features_total": float(n_features),
        "n_features_alive": float(keep.sum()),
        "n_features_dropped": float(n_features - int(keep.sum())),
        "rank": float(effective_rank),
        "leading_eigenvalue_share": (
            float(top_eigenvalues[0] / trace) if effective_rank > 0 else float("nan")
        ),
        "retained_eigenvalue_share": (
            float(top_eigenvalues.sum() / trace) if effective_rank > 0 else 0.0
        ),
        "median_communality": float(np.median(communality)) if communality.size else 0.0,
        "residual_floor": float(residual_floor),
        "residual_at_floor_count": float(at_floor),
        "residual_at_floor_fraction": (
            float(at_floor / raw_residual.size) if raw_residual.size else 0.0
        ),
        "residual_min": float(raw_residual.min()) if raw_residual.size else float("nan"),
        "residual_q01": (
            float(np.percentile(raw_residual, 1)) if raw_residual.size else float("nan")
        ),
        "residual_q05": (
            float(np.percentile(raw_residual, 5)) if raw_residual.size else float("nan")
        ),
        "residual_q50": (
            float(np.percentile(raw_residual, 50)) if raw_residual.size else float("nan")
        ),
        "variance_spread_max_over_min": (
            float(variances[keep].max() / variances[keep].min()) if np.any(keep) else float("nan")
        ),
    }
    return StructuredNoise(d=d, u=u, scale=float(scale)), diagnostics


def resample_over_frequency(
    noise: StructuredNoise,
    *,
    source_layout: CsdFeatureLayout,
    source_freqs: NDArray[np.float64],
    target_layout: CsdFeatureLayout,
    target_freqs: NDArray[np.float64],
    residual_floor: float = _RESIDUAL_FLOOR,
) -> StructuredNoise:
    """Carry a fitted noise shape onto a different frequency grid and ordering.

    The empirical covariance is estimated on the recordings' own frequency grid
    (set by the window length and sampling rate) and in pair-major order, while
    the model observable lives on its own grid in frequency-major order. Both
    describe the same underlying function of ``(part, channel pair, frequency)``,
    so the bridge is an interpolation along frequency plus a re-ordering -- not a
    structural assumption.

    Channel count must match: interpolating across channel pairs would be
    meaningless, since the pair index is categorical.

    Dead features in the target receive ``d = 1``, ``U = 0``.
    """

    if source_layout.n_channels != target_layout.n_channels:
        raise ValueError(
            "channel counts must match to bridge grids "
            f"({source_layout.n_channels} vs {target_layout.n_channels}); "
            "the pair index is categorical and cannot be interpolated"
        )
    src_f = np.asarray(source_freqs, dtype=np.float64)
    tgt_f = np.asarray(target_freqs, dtype=np.float64)
    if src_f.shape != (source_layout.n_freqs,):
        raise ValueError(
            f"source_freqs must have {source_layout.n_freqs} entries, got {src_f.shape}"
        )
    if tgt_f.shape != (target_layout.n_freqs,):
        raise ValueError(
            f"target_freqs must have {target_layout.n_freqs} entries, got {tgt_f.shape}"
        )
    if noise.n_features != source_layout.n_features:
        raise ValueError(
            f"noise covers {noise.n_features} features but source layout has "
            f"{source_layout.n_features}"
        )

    order = np.argsort(src_f)
    src_sorted = src_f[order]

    def _interp(block: NDArray[np.float64]) -> NDArray[np.float64]:
        # block: [2, n_pairs, n_freqs_src, ...] -> [2, n_pairs, n_freqs_tgt, ...]
        moved = np.moveaxis(block, 2, -1)  # frequency last
        flat = moved.reshape(-1, source_layout.n_freqs)
        out = np.empty((flat.shape[0], target_layout.n_freqs), dtype=np.float64)
        for row in range(flat.shape[0]):
            out[row] = np.interp(tgt_f, src_sorted, flat[row][order])
        restored = out.reshape(*moved.shape[:-1], target_layout.n_freqs)
        return np.moveaxis(restored, -1, 2)

    d_block = source_layout.as_pair_freq(noise.d)
    d_target = target_layout.from_pair_freq(_interp(d_block))

    if noise.rank > 0:
        u_block = source_layout.as_pair_freq(noise.u)  # [2, pairs, freqs, r]
        u_target = target_layout.from_pair_freq(_interp(u_block))
    else:
        u_target = np.zeros((target_layout.n_features, 0), dtype=np.float64)

    # Interpolation can undershoot; keep the diagonal strictly positive.
    d_target = np.clip(d_target, residual_floor * float(np.median(d_target)), None)

    dead = dead_feature_mask(target_layout)
    d_target[dead] = 1.0
    if u_target.shape[1] > 0:
        u_target[dead, :] = 0.0

    total = d_target + np.einsum("ij,ij->i", u_target, u_target)
    mean_diagonal = float(total.mean())
    return StructuredNoise(
        d=d_target / mean_diagonal,
        u=u_target / np.sqrt(mean_diagonal),
        scale=noise.scale,
    )


def frequency_block_indices(layout: CsdFeatureLayout) -> list[NDArray[np.int64]]:
    """Feature indices grouped by frequency bin.

    Each block holds the real *and* imaginary parts of every channel pair at one
    frequency: ``2 * n_pairs`` features. This is the grouping that makes the
    frequency-blocked candidate well posed -- with 16 channels a block has 272
    features against thousands of windows, so the within-block sample covariance
    is comfortably over-determined, unlike the 22,784-dimensional joint problem.
    """

    index = np.arange(layout.n_features, dtype=np.int64)
    grid = layout.as_pair_freq(index.astype(np.float64))  # [2, n_pairs, n_freqs]
    return [
        np.ascontiguousarray(grid[:, :, f].reshape(-1).astype(np.int64))
        for f in range(layout.n_freqs)
    ]


@dataclass(frozen=True)
class BlockDiagonalNoise:
    """``Sigma_y = scale**2 * blockdiag(B_1, ..., B_m)`` on a feature partition.

    The frequency-blocked candidate of the noise-model design note. A block
    structure is not expressible as ``diag + low-rank``, so it needs its own
    representation; the interface deliberately mirrors :class:`StructuredNoise`
    so the validation harness and the Fisher builder treat the two identically.

    Blocks are stored as dense Cholesky factors. With ``2 * n_pairs`` features per
    block this is a few hundred squared per frequency, which is negligible beside
    the ``[n, p]`` Jacobian.

    Attributes:
        blocks: lower Cholesky factors ``L`` with ``B = L L'``, one per group.
        indices: feature indices belonging to each group; must partition ``0..n``.
        scale: positive scalar with the units of the observable.
    """

    blocks: tuple[NDArray[np.float64], ...]
    indices: tuple[NDArray[np.int64], ...]
    scale: float

    def __post_init__(self) -> None:
        if len(self.blocks) != len(self.indices):
            raise ValueError("blocks and indices must have the same length")
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"scale must be finite and positive, got {self.scale}")
        for chol, idx in zip(self.blocks, self.indices, strict=True):
            if chol.ndim != 2 or chol.shape[0] != chol.shape[1]:
                raise ValueError(f"block must be square, got {chol.shape}")
            if chol.shape[0] != idx.size:
                raise ValueError(
                    f"block of size {chol.shape[0]} does not match {idx.size} indices"
                )
        flat = (
            np.concatenate([np.asarray(i) for i in self.indices]) if self.indices else np.zeros(0)
        )
        if flat.size and np.unique(flat).size != flat.size:
            raise ValueError("indices overlap; the blocks must partition the features")

    @property
    def n_features(self) -> int:
        return int(sum(int(i.size) for i in self.indices))

    def solve(self, y: NDArray[np.floating]) -> NDArray[np.float64]:
        from scipy.linalg import cho_solve

        arr = np.asarray(y, dtype=np.float64)
        vector = arr.ndim == 1
        mat = arr.reshape(-1, 1) if vector else arr
        out = np.empty_like(mat)
        for chol, idx in zip(self.blocks, self.indices, strict=True):
            out[idx] = cho_solve((chol, True), mat[idx])
        out = out / (self.scale**2)
        return out.reshape(-1) if vector else out

    def log_det(self) -> float:
        total = 0.0
        for chol in self.blocks:
            total += 2.0 * float(np.sum(np.log(np.diag(chol))))
        return total + 2.0 * self.n_features * float(np.log(self.scale))

    def mahalanobis(self, y: NDArray[np.floating]) -> NDArray[np.float64]:
        arr = np.asarray(y, dtype=np.float64)
        mat = arr.reshape(-1, 1) if arr.ndim == 1 else arr
        return np.einsum("ij,ij->j", mat, self.solve(mat))

    def diagonal(self) -> NDArray[np.float64]:
        from scipy.linalg import cho_solve

        out = np.empty(self.n_features, dtype=np.float64)
        for chol, idx in zip(self.blocks, self.indices, strict=True):
            eye = np.eye(idx.size, dtype=np.float64)
            block = cho_solve((chol, True), eye)
            out[idx] = 1.0 / np.diag(np.linalg.inv(block))
        return self.scale**2 * out

    def rescaled(self, scale: float) -> "BlockDiagonalNoise":
        return BlockDiagonalNoise(blocks=self.blocks, indices=self.indices, scale=float(scale))

    def restricted(self, keep: NDArray[np.bool_]) -> "BlockDiagonalNoise":
        """Exact marginal model on the kept features; still block diagonal.

        Blocks left with no kept feature are dropped. Indices are renumbered into
        the compacted feature space so the result can be applied directly to
        ``features[:, keep]``.
        """

        mask = np.asarray(keep, dtype=bool)
        if mask.shape != (self.n_features,):
            raise ValueError(f"keep must have shape ({self.n_features},), got {mask.shape}")
        renumber = np.full(mask.size, -1, dtype=np.int64)
        renumber[mask] = np.arange(int(mask.sum()), dtype=np.int64)

        blocks: list[NDArray[np.float64]] = []
        indices: list[NDArray[np.int64]] = []
        for chol, block_idx in zip(self.blocks, self.indices, strict=True):
            local = np.flatnonzero(mask[block_idx])
            if local.size == 0:
                continue
            dense = chol @ chol.T
            blocks.append(np.linalg.cholesky(dense[np.ix_(local, local)]))
            indices.append(renumber[block_idx[local]])
        return BlockDiagonalNoise(blocks=tuple(blocks), indices=tuple(indices), scale=self.scale)

    def marginal(self, subset: NDArray[np.integer]) -> NDArray[np.float64]:
        """Exact marginal covariance ``Sigma[A, A]`` on ``subset``."""

        idx = np.asarray(subset, dtype=np.int64)
        position = {int(f): i for i, f in enumerate(idx)}
        out = np.zeros((idx.size, idx.size), dtype=np.float64)
        for chol, block_idx in zip(self.blocks, self.indices, strict=True):
            local = [(position[int(f)], j) for j, f in enumerate(block_idx) if int(f) in position]
            if not local:
                continue
            rows = np.asarray([a for a, _ in local], dtype=np.int64)
            cols = np.asarray([b for _, b in local], dtype=np.int64)
            dense = chol @ chol.T
            out[np.ix_(rows, rows)] = dense[np.ix_(cols, cols)]
        return self.scale**2 * out

    def whitened_fisher(self, jacobian: NDArray[np.float64]) -> NDArray[np.float64]:
        """``F = J' Sigma_y^-1 J``, accumulated block by block."""

        jac = np.asarray(jacobian, dtype=np.float64)
        if jac.shape[0] != self.n_features:
            raise ValueError(
                f"jacobian has {jac.shape[0]} rows but noise covers {self.n_features} features"
            )
        fisher = jac.T @ self.solve(jac)
        return np.asarray(0.5 * (fisher + fisher.T), dtype=np.float64)


def estimate_frequency_blocked_noise(
    features: NDArray[np.float64],
    *,
    layout: CsdFeatureLayout,
    scale: float,
    shrinkage: float,
    alive: NDArray[np.bool_] | None = None,
    jitter: float = 1e-10,
) -> tuple[BlockDiagonalNoise, dict[str, float]]:
    """Fit a shrunk sample covariance within each frequency block.

    ``shrinkage`` interpolates towards the block's own diagonal:
    ``B = (1 - a) S + a diag(S)``. Shrinking towards the diagonal rather than
    towards an isotropic target is deliberate -- the feature variances span many
    orders of magnitude here, so an isotropic target would be dominated by the
    scale disparity rather than by the correlation structure, which is exactly
    how the Ledoit-Wolf estimate in ``run_hbn_noise_anchor`` produced a spurious
    off-diagonal correlation of 0.0042.

    Dead features receive unit variance and no covariance, so they neither
    contribute to nor destabilise the solve.
    """

    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"features must be [K, n], got {x.shape}")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError(f"shrinkage must lie in [0, 1], got {shrinkage}")
    n_windows, n_features = x.shape
    if n_features != layout.n_features:
        raise ValueError(
            f"features have {n_features} columns but layout implies {layout.n_features}"
        )
    keep = np.ones(n_features, dtype=bool) if alive is None else np.asarray(alive, dtype=bool)

    centred = x - x.mean(axis=0, keepdims=True)
    blocks: list[NDArray[np.float64]] = []
    indices: list[NDArray[np.int64]] = []
    conditions: list[float] = []
    n_dead_total = 0

    for idx in frequency_block_indices(layout):
        block_alive = keep[idx]
        n_dead_total += int((~block_alive).sum())
        z = centred[:, idx]
        cov = (z.T @ z) / max(n_windows - 1, 1)
        cov = 0.5 * (cov + cov.T)
        if shrinkage > 0.0:
            cov = (1.0 - shrinkage) * cov + shrinkage * np.diag(np.diag(cov))
        # Dead features: zero covariance, and a variance commensurate with the
        # block's live scale. A literal 1.0 here would be catastrophic -- raw CSD
        # feature variances are nowhere near unity, so it would set a condition
        # number of ~1e11 on every block and hand control of the solve to the
        # jitter rather than the data. The dead rows carry no information either
        # way (their Jacobian rows vanish identically); the only requirement is
        # that they not destroy the conditioning of the rows that do.
        dead_local = np.flatnonzero(~block_alive)
        if dead_local.size:
            live_var = np.diag(cov)[block_alive]
            live_var = live_var[live_var > 0.0]
            filler = float(np.median(live_var)) if live_var.size else 1.0
            cov[dead_local, :] = 0.0
            cov[:, dead_local] = 0.0
            cov[dead_local, dead_local] = filler
        floor = jitter * max(float(np.mean(np.diag(cov))), 1e-300)
        cov[np.diag_indices_from(cov)] += floor
        conditions.append(float(np.linalg.cond(cov)))
        blocks.append(np.linalg.cholesky(cov))
        indices.append(idx)

    # Normalise the shape to unit mean diagonal so `scale` carries the units,
    # matching the StructuredNoise convention exactly.
    mean_diag = float(np.mean(np.concatenate([np.diag(c @ c.T) for c in blocks])))
    if not np.isfinite(mean_diag) or mean_diag <= 0.0:
        raise ValueError("frequency-blocked covariance has a non-positive mean diagonal")
    blocks = [c / np.sqrt(mean_diag) for c in blocks]

    diagnostics = {
        "n_windows": float(n_windows),
        "n_blocks": float(len(blocks)),
        "block_size": float(blocks[0].shape[0]) if blocks else 0.0,
        "shrinkage": float(shrinkage),
        "features_per_window_ratio": float(blocks[0].shape[0] / n_windows) if blocks else 0.0,
        "condition_median": float(np.median(conditions)) if conditions else float("nan"),
        "condition_max": float(np.max(conditions)) if conditions else float("nan"),
        "n_dead_features": float(n_dead_total),
    }
    return BlockDiagonalNoise(
        blocks=tuple(blocks), indices=tuple(indices), scale=float(scale)
    ), diagnostics
