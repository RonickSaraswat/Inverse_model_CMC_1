"""Tests for the revised HBN noise-anchor statistics (B5 / B6, comments C10, C16).

These cover the pure-numpy core only; loading BDF recordings needs the dataset and
is exercised by running the script itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.scripts.run_hbn_noise_anchor import (
    _feature_vector_per_window,
    _legacy_inverse_cv,
    _parse_band,
    _rms_pooled_nsr,
)


def test_parse_band_accepts_and_rejects() -> None:
    assert _parse_band("1,45") == (1.0, 45.0)
    assert _parse_band("1,40") == (1.0, 40.0)
    for bad in ("45,1", "0,45", "1", "a,b"):
        with pytest.raises(ValueError):
            _parse_band(bad)


def test_feature_vector_layout_and_band_selection() -> None:
    rng = np.random.default_rng(0)
    fs, win, n_ch, n_windows = 100.0, 200, 4, 6
    segs = rng.normal(size=(n_windows, n_ch, win))
    iu = np.triu_indices(n_ch, 0)

    feats_45, n_real_45 = _feature_vector_per_window(segs, fs, iu, (1.0, 45.0))
    feats_40, n_real_40 = _feature_vector_per_window(segs, fs, iu, (1.0, 40.0))

    n_pairs = len(iu[0])
    freqs = np.fft.rfftfreq(win, 1.0 / fs)
    n_freq_45 = int(np.count_nonzero((freqs >= 1.0) & (freqs <= 45.0)))
    n_freq_40 = int(np.count_nonzero((freqs >= 1.0) & (freqs <= 40.0)))

    assert n_real_45 == n_pairs * n_freq_45
    assert feats_45.shape == (n_windows, 2 * n_pairs * n_freq_45)
    assert n_real_40 == n_pairs * n_freq_40
    # a narrower band must retain strictly fewer features
    assert feats_40.shape[1] < feats_45.shape[1]


def test_imaginary_autospectra_are_zero_to_round_off_and_are_counted() -> None:
    """The diagonal of a Hermitian CSD is real, so those imaginary features are
    zero up to float round-off - not exactly zero. That distinction matters: the
    legacy |mean|/SD statistic forms a ratio of two round-off quantities for them,
    which is meaningless rather than merely small. The degeneracy counter must
    therefore use a relative threshold."""

    rng = np.random.default_rng(1)
    n_ch = 5
    segs = rng.normal(size=(8, n_ch, 200))
    iu = np.triu_indices(n_ch, 0)
    feats, n_real = _feature_vector_per_window(segs, 100.0, iu, (1.0, 45.0))

    imag_block = feats[:, n_real:]
    diagonal_pairs = np.flatnonzero(iu[0] == iu[1])
    n_freq = n_real // len(iu[0])
    real_scale = float(np.max(np.abs(feats[:, :n_real])))
    for pair in diagonal_pairs:
        block = imag_block[:, pair * n_freq : (pair + 1) * n_freq]
        assert np.max(np.abs(block)) < 1e-10 * real_scale

    imag_stats = _rms_pooled_nsr(imag_block)
    assert imag_stats["n_negligible_variance_features"] >= len(diagonal_pairs) * n_freq


def test_rms_pooled_nsr_recovers_a_known_ratio() -> None:
    rng = np.random.default_rng(2)
    n_windows, n_feat = 4000, 50
    true_mean = np.full(n_feat, 4.0)
    noise_sd = 2.0
    feats = true_mean[None, :] + rng.normal(scale=noise_sd, size=(n_windows, n_feat))

    out = _rms_pooled_nsr(feats)
    assert out["nsr_single_window"] == pytest.approx(noise_sd / 4.0, rel=0.05)
    assert out["snr_single_window"] == pytest.approx(2.0, rel=0.05)
    # the K-window average scales as 1/sqrt(K)
    assert out["nsr_full_recording"] == pytest.approx(
        out["nsr_single_window"] / np.sqrt(n_windows), rel=1e-12
    )


def test_rms_pooling_is_not_dragged_down_by_zero_mean_features() -> None:
    """The defect C16 identifies: a median over per-feature ratios collapses when
    most features have a true mean near zero, even though the informative ones are
    clean. The RMS-pooled statistic does not."""

    rng = np.random.default_rng(3)
    n_windows = 800
    informative = 10.0 + rng.normal(scale=1.0, size=(n_windows, 40))
    zero_mean = rng.normal(scale=1.0, size=(n_windows, 60))
    feats = np.hstack([informative, zero_mean])

    legacy = _legacy_inverse_cv(feats)
    legacy.pop("_per_feature")
    rms = _rms_pooled_nsr(feats)

    # the median of per-feature |mean|/SD sits inside the zero-mean block
    assert legacy["inverse_cv_median_single_window"] < 0.2
    # while the RMS-pooled SNR still reports the informative structure
    assert rms["snr_single_window"] > 5.0


def test_rms_pooled_nsr_requires_at_least_two_windows() -> None:
    with pytest.raises(ValueError, match=r"\[K>=2, n_feat\]"):
        _rms_pooled_nsr(np.ones((1, 10)))
