"""Sensor-mapping permutation null for the whitened Fisher geometry.

The question
------------
An empirical noise covariance is estimated on named scalp electrodes. The
Jacobian is computed on the same named electrodes through a matched lead field.
Pairing them is only meaningful if the *correspondence* carries information --
if it matters that this covariance feature belongs to this pair of scalp
locations rather than some other pair.

The null answers that. It relabels the covariance's channels by a permutation
``pi``, so the noise statistics of scalp pair ``(i, j)`` are attached to model
pair ``(pi(i), pi(j))``. Eigenvalues are preserved exactly, the diagonal is
permuted rather than altered, and the covariance stays symmetric
positive-definite. Only the geometric correspondence is destroyed. If the correct
mapping's diagnostics sit inside the null distribution, then pairing a real
covariance with a real lead field bought nothing that scrambling would not.

How the permutation acts on CSD features
----------------------------------------
Channel permutation ``pi`` sends the Hermitian pair ``(i, j)``, ``i <= j``, to
``(pi(i), pi(j))``. When ``pi(i) > pi(j)`` the canonical upper-triangle entry is
the conjugate, so the **imaginary** feature changes sign while the real one does
not. The induced feature operator is therefore a *signed* permutation ``S = P D``
with ``D`` diagonal ``+-1``. Signed permutations are orthogonal, which is exactly
why the spectrum survives: ``S Sigma S'`` has the eigenvalues of ``Sigma``.

Two invariants worth stating, because both were checked rather than assumed:

* diagonal pairs ``(i, i)`` map to diagonal pairs ``(pi(i), pi(i))``, so the
  structurally dead features -- imaginary parts of the auto-spectra -- map onto
  the dead set and never mix with live ones;
* the permutation acts on the pair axis only. Frequencies are untouched, so a
  frequency-blocked structure remains frequency-blocked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.evaluation.noise_covariance import CsdFeatureLayout, StructuredNoise


@dataclass(frozen=True)
class PairPermutation:
    """The feature-level signed permutation induced by a channel permutation.

    Attributes:
        channel_perm: ``[C]``; model channel ``i`` takes the statistics of
            empirical channel ``channel_perm[i]``.
        pair_map: ``[n_pairs]``; canonical index of the image pair.
        imag_sign: ``[n_pairs]``; ``-1`` where the image pair is conjugated.
    """

    channel_perm: NDArray[np.int64]
    pair_map: NDArray[np.int64]
    imag_sign: NDArray[np.float64]


def build_pair_permutation(n_channels: int, channel_perm: NDArray[np.integer]) -> PairPermutation:
    """Induce the pair-level signed permutation from a channel permutation."""

    perm = np.asarray(channel_perm, dtype=np.int64)
    if perm.shape != (n_channels,):
        raise ValueError(f"channel_perm must have shape ({n_channels},), got {perm.shape}")
    if np.unique(perm).size != n_channels or perm.min() < 0 or perm.max() >= n_channels:
        raise ValueError("channel_perm must be a permutation of 0..n_channels-1")

    rows, cols = np.triu_indices(n_channels, 0)
    lookup = np.full((n_channels, n_channels), -1, dtype=np.int64)
    lookup[rows, cols] = np.arange(rows.size, dtype=np.int64)

    a, b = perm[rows], perm[cols]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pair_map = lookup[lo, hi]
    if np.any(pair_map < 0):
        raise RuntimeError("induced pair map is incomplete; this is a bug")
    if np.unique(pair_map).size != pair_map.size:
        raise RuntimeError("induced pair map is not a bijection; this is a bug")

    imag_sign = np.where(a <= b, 1.0, -1.0).astype(np.float64)
    return PairPermutation(channel_perm=perm, pair_map=pair_map, imag_sign=imag_sign)


def permute_structured_noise(
    noise: StructuredNoise,
    layout: CsdFeatureLayout,
    permutation: PairPermutation,
) -> StructuredNoise:
    """Relabel a diagonal-plus-low-rank covariance by a channel permutation.

    Returns ``S Sigma S'`` with ``S`` the induced signed permutation, expressed
    again as diagonal-plus-low-rank so the Woodbury path is unchanged. The
    diagonal is permuted (signs cancel in a variance) and the low-rank factor
    carries the sign.
    """

    if noise.n_features != layout.n_features:
        raise ValueError(
            f"noise covers {noise.n_features} features but layout implies {layout.n_features}"
        )

    d_blocks = layout.as_pair_freq(noise.d)  # [2, pairs, freqs]
    u_blocks = layout.as_pair_freq(noise.u)  # [2, pairs, freqs, r]

    idx = permutation.pair_map
    d_new = d_blocks[:, idx, :]
    u_new = u_blocks[:, idx, :, :]

    # The sign lives on the imaginary block only, and only in the low-rank factor:
    # a variance is invariant to a sign flip, a covariance is not.
    sign = permutation.imag_sign[None, :, None]  # broadcast over freq
    u_new = u_new.copy()
    u_new[1] = u_new[1] * sign[0][..., None]

    return StructuredNoise(
        d=layout.from_pair_freq(d_new),
        u=layout.from_pair_freq(u_new),
        scale=noise.scale,
    )


def random_channel_permutations(
    n_channels: int, n_draws: int, *, seed: int, exclude_identity: bool = True
) -> list[NDArray[np.int64]]:
    """Draw distinct non-identity channel permutations, deterministically."""

    rng = np.random.default_rng(seed)
    identity = np.arange(n_channels, dtype=np.int64)
    seen: set[bytes] = {identity.tobytes()} if exclude_identity else set()
    draws: list[NDArray[np.int64]] = []
    attempts = 0
    while len(draws) < n_draws and attempts < 200 * n_draws:
        attempts += 1
        candidate = rng.permutation(n_channels).astype(np.int64)
        key = candidate.tobytes()
        if key in seen:
            continue
        seen.add(key)
        draws.append(candidate)
    if len(draws) < n_draws:
        raise RuntimeError(
            f"could only draw {len(draws)} distinct permutations of {n_draws} requested"
        )
    return draws


def null_position(observed: float, null_values: NDArray[np.floating]) -> dict[str, float]:
    """Where the observed statistic sits in the null distribution.

    Two-sided, because the correct mapping could in principle produce either an
    unusually large or an unusually small diagnostic, and we did not predeclare a
    direction. The p-value uses the ``(r + 1) / (n + 1)`` form, which is the
    correct finite-sample Monte-Carlo estimate and never returns exactly zero.
    """

    null = np.asarray(null_values, dtype=np.float64)
    null = null[np.isfinite(null)]
    if null.size == 0:
        return {"n_null": 0.0, "p_two_sided": float("nan"), "z_robust": float("nan")}

    median = float(np.median(null))
    n_extreme = int(np.sum(np.abs(null - median) >= abs(observed - median)))
    mad = float(np.median(np.abs(null - median)))
    scale = 1.4826 * mad
    return {
        "n_null": float(null.size),
        "observed": float(observed),
        "null_median": median,
        "null_q05": float(np.percentile(null, 5)),
        "null_q95": float(np.percentile(null, 95)),
        "null_min": float(null.min()),
        "null_max": float(null.max()),
        "p_two_sided": float((n_extreme + 1) / (null.size + 1)),
        "z_robust": float((observed - median) / scale) if scale > 0 else float("nan"),
        "inside_null_range": bool(null.min() <= observed <= null.max()),
    }
