"""Empirical resting-EEG noise anchor from the Healthy Brain Network (HBN) dataset.

This prepares the real-data anchor referenced in the EIC certificate paper. It is
run locally because loading and filtering ~20 BDF recordings is heavier than the
deterministic certificate itself.

Revision note (B5 / B6, comments C10 and C16)
---------------------------------------------
The original version reported a single statistic: the **median across features of
``|mean| / SD`` across windows**. Review correctly identified that this is the
reciprocal of the coefficient of variation, not a signal-to-noise ratio, and that
it is a poor statistic *here* specifically. For a single-window CSD estimate of a
Gaussian process the periodogram is approximately ``PSD * chi^2_2 / 2``, whose CV
is about 1 regardless of signal strength; and a large block of the feature vector
(the imaginary parts on the diagonal, plus low-coherence pairs) has a true mean
at or near zero, for which a per-feature ratio is not a meaningful quantity at
all. Taking a median over such a mixture drags the number down for a reason that
has nothing to do with how noisy the recording is.

Three changes follow.

1. **Band is now a parameter** (``--band``, default ``1,45``). The 100 Hz Release-11
   recordings put Nyquist at 50 Hz, so a 45 Hz edge leaves only a 5 Hz transition
   band and the 40-45 Hz features may be attenuated and phase-distorted. Re-run at
   ``--band 1,40`` to confirm the anchor is materially unchanged.

2. **The primary statistic is RMS-pooled, not a median of per-feature ratios**::

       NSR_1 = sqrt( mean_j Var_k[y_jk] ) / sqrt( mean_j (Mean_k[y_jk])^2 )
       NSR_K = NSR_1 / sqrt(K)          (K-window average, as a DCM-style fit uses)
       SNR   = 1 / NSR_K

   ``Var_k[y_j]`` is exactly the diagonal of the empirical CSD-feature covariance
   ``Sigma_y``, so the noise is anchored structurally rather than through a ratio
   statistic. Pooling as an RMS over features rather than a median means a feature
   whose true mean is zero contributes nothing to either numerator or denominator,
   instead of contributing a spurious "SNR = 0".

3. **Real and imaginary features are reported separately**, since the two halves
   of the Hermitian-upper-triangle feature vector have very different mean
   structure. Every imaginary auto-spectrum entry is zero up to float round-off,
   so the legacy ``|mean|/SD`` forms a ratio of two round-off quantities there -
   meaningless rather than merely small. Those features are counted and reported
   (``n_negligible_variance_features``).

A note on why this stays a *ratio*. The literal alternative - setting
``sigma^2 = mean diag(Sigma_y)`` - is not available: the model observable and the
real recordings live on different montages and in different units, so an absolute
variance from the data is not commensurable with the simulator's ``sigma``. A
dimensionless noise-to-signal ratio is, and it is converted to the model's scale
through ``observable_signal_std``. This is stated in the paper rather than hidden.

The Jacobian-weighted variant of the statistic is deliberately *not* implemented
here: it needs the model observable built on the same 128-channel montage as the
recordings, which is the open ``F = J^T Sigma_y^-1 J`` integration task, not
something this script can honestly approximate.

Example::

    python -m cmc_inverse.scripts.run_hbn_noise_anchor \
        --data-root "data/hbn/R11_mini_L100_bdf" \
        --out outputs/hbn_noise_anchor_20260725/ \
        --band 1,45 --estimate-cov
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def _parse_band(text: str) -> tuple[float, float]:
    lo, hi = (float(x) for x in text.split(","))
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi):
        raise ValueError(f"--band must be 'lo,hi' with 0 < lo < hi, got {text!r}")
    return lo, hi


def _feature_vector_per_window(
    segs: np.ndarray,
    fs: float,
    iu: tuple[np.ndarray, np.ndarray],
    band: tuple[float, float],
) -> tuple[np.ndarray, int]:
    """Return ``([K, n_feat]`` real CSD features, ``n_real)`` for windows ``[K, C, WIN]``.

    Features are ordered ``[real parts..., imaginary parts...]``; ``n_real`` is the
    index at which the imaginary block starts, so the two halves can be reported
    separately.
    """

    win = segs.shape[-1]
    freqs = np.fft.rfftfreq(win, 1.0 / fs)
    fmask = (freqs >= band[0]) & (freqs <= band[1])
    if not np.any(fmask):
        raise ValueError(f"band {band} retains no FFT bins at fs={fs} with win={win}")
    feats = []
    taper = np.hanning(win)[None, :]
    n_real = -1
    for k in range(segs.shape[0]):
        Y = np.fft.rfft(segs[k] * taper, axis=1)[:, fmask]  # [C, F]
        csd = Y[:, None, :] * np.conj(Y[None, :, :])  # [C, C, F]
        v = csd[iu[0], iu[1], :]  # [pairs, F]
        real_part = v.real.ravel()
        n_real = int(real_part.size)
        feats.append(np.concatenate([real_part, v.imag.ravel()]))
    return np.asarray(feats), n_real


def _load_windows(
    fname: str, n_ch: int, win: int, band: tuple[float, float]
) -> tuple[np.ndarray, float]:
    import mne

    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_bdf(fname, preload=True)
    raw.pick("eeg")
    if "Cz" in raw.ch_names:
        raw.drop_channels(["Cz"])
    raw.filter(band[0], band[1], verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    fs = float(raw.info["sfreq"])
    X = raw.get_data()  # [C, T]
    C = X.shape[0]
    idx = np.linspace(0, C - 1, n_ch).astype(int)  # evenly spaced subset
    X = X[idx]
    K = X.shape[1] // win
    if K < 2:
        raise ValueError(f"{fname}: only {K} windows; need at least 2 for a variance")
    segs = X[:, : K * win].reshape(n_ch, K, win).transpose(1, 0, 2)
    return segs, fs


def _rms_pooled_nsr(feats: np.ndarray) -> dict[str, float]:
    """RMS-pooled noise-to-signal over a feature block ``[K, n_feat]``.

    ``noise_rms`` is the root-mean-square across features of the across-window SD,
    i.e. it is built from ``diag(Sigma_y)`` directly. ``signal_rms`` is the
    root-mean-square across features of the across-window mean. Features whose
    true mean is zero contribute to neither, which is the defect this replaces.
    """

    if feats.ndim != 2 or feats.shape[0] < 2:
        raise ValueError(f"feats must be [K>=2, n_feat], got {feats.shape}")
    n_windows = int(feats.shape[0])
    mean = feats.mean(axis=0)
    variance = feats.var(axis=0, ddof=1)  # == diag(Sigma_y), unbiased
    signal_rms = float(np.sqrt(np.mean(mean * mean)))
    noise_rms = float(np.sqrt(np.mean(variance)))
    nsr_single = noise_rms / max(signal_rms, 1e-300)
    nsr_full = nsr_single / np.sqrt(n_windows)
    # Degenerate features carry no information in either direction. The imaginary
    # auto-spectra are the main case: Im(Y conj(Y)) is zero up to float round-off,
    # so their variance is ~1e-28 rather than exactly 0, and the legacy
    # |mean|/SD statistic computes a ratio of two round-off quantities for them.
    # A relative threshold counts them; an exact `== 0` test would not.
    mean_variance = float(np.mean(variance))
    negligible = int(
        np.count_nonzero(variance <= 1e-12 * mean_variance) if mean_variance > 0.0 else 0
    )
    return {
        "n_features": int(feats.shape[1]),
        "n_negligible_variance_features": negligible,
        "signal_rms": signal_rms,
        "noise_rms_single_window": noise_rms,
        "nsr_single_window": float(nsr_single),
        "nsr_full_recording": float(nsr_full),
        "snr_single_window": float(1.0 / max(nsr_single, 1e-300)),
        "snr_full_recording": float(1.0 / max(nsr_full, 1e-300)),
    }


def _legacy_inverse_cv(feats: np.ndarray) -> dict[str, float]:
    """The pre-revision statistic, kept for continuity and named honestly.

    This is the median across features of ``|mean| / SD`` across windows: the
    reciprocal of the coefficient of variation, not a signal-to-noise ratio.
    """

    n_windows = int(feats.shape[0])
    mean = feats.mean(axis=0)
    std = feats.std(axis=0, ddof=1) + 1e-30
    per_feature = np.abs(mean) / std
    median = float(np.median(per_feature))
    return {
        "inverse_cv_median_single_window": median,
        "inverse_cv_median_full_recording": float(median * np.sqrt(n_windows)),
        "inverse_cv_q1": float(np.percentile(per_feature, 25)),
        "inverse_cv_q3": float(np.percentile(per_feature, 75)),
        "_per_feature": per_feature,  # popped before serialisation
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/hbn/R11_mini_L100_bdf"),
        help="HBN BIDS root containing sub-*/eeg/*task-RestingState_eeg.bdf",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--band",
        default="1,45",
        help="analysis band 'lo,hi' in Hz. Use 1,40 for the C10 "
        "transition-band check against the 50 Hz Nyquist.",
    )
    ap.add_argument("--n-channels", type=int, default=16)
    ap.add_argument("--win-sec", type=float, default=2.0)
    ap.add_argument(
        "--sfreq-nominal",
        type=float,
        default=100.0,
        help="expected sampling rate of the release used (HBN R11 = 100 Hz)",
    )
    ap.add_argument("--max-subjects", type=int, default=0, help="0 = all")
    ap.add_argument(
        "--observable-signal-std",
        type=float,
        default=30.3503,
        help="model observable_signal_std used to convert NSR -> sigma",
    )
    ap.add_argument(
        "--estimate-cov",
        action="store_true",
        help="also estimate a reduced Ledoit-Wolf Sigma_y and its off-diagonality",
    )
    ap.add_argument("--fig", type=Path, default=Path("paper/figures/fig5_hbn_snr.pdf"))
    ap.add_argument(
        "--sensor",
        choices=("legacy", "certificate", "prep"),
        default="legacy",
        help="legacy: MNE average reference over all channels, then 16 evenly "
        "spaced indices (the run behind the paper's 2.2); certificate: the "
        "16 certified channels, full-pool average reference; prep: the 16 "
        "certified channels through each recording's PREP operator R_B, "
        "included recordings only (2026-11-26)",
    )
    ap.add_argument(
        "--certificate",
        type=Path,
        default=Path("data/derived/channel_certificate_20260804/channel_certificate.json"),
    )
    ap.add_argument("--prep-dir", type=Path, default=Path("outputs/hbn_prep_20261126"))
    ap.add_argument(
        "--drop-subjects",
        default="",
        help="comma-separated subjects to leave out (with --sensor prep)",
    )
    args = ap.parse_args(argv)

    band = _parse_band(args.band)
    files = sorted(glob.glob(str(args.data_root / "*/eeg/*task-RestingState_eeg.bdf")))
    if args.max_subjects > 0:
        files = files[: args.max_subjects]
    if not files:
        raise SystemExit(f"no resting BDF files under {args.data_root}")
    print(f"found {len(files)} resting recordings   band={band[0]}-{band[1]} Hz")
    if args.max_subjects > 0:
        print(
            "NOTE: --max-subjects takes the FIRST N files found. This is a "
            "convenience subsample, not a random or matched draw; it must be "
            "disclosed as such in the manuscript."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    win = int(args.win_sec * args.sfreq_nominal)

    space, operators, not_used = None, None, {}
    if args.sensor != "legacy":
        from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate

        space = channel_space_from_certificate(args.certificate)
    if args.sensor == "prep":
        from cmc_inverse.eeg.robust_reference import included_operators

        drop = tuple(x.strip() for x in args.drop_subjects.split(",") if x.strip())
        operators, not_used = included_operators(args.prep_dir, drop)
        files = [f for f in files if Path(f).parts[-3] in operators]
        print(f"PREP: {len(files)} recordings used; not used: {not_used}")

    per_subject = []
    pooled_single = []
    for f in files:
        if space is None:
            segs, fs = _load_windows(f, args.n_channels, win, band)
        else:
            from cmc_inverse.eeg.hbn_loader import load_recording

            rec = load_recording(
                f,
                space,
                win_samples=win,
                band=band,
                operator=None if operators is None else operators[Path(f).parts[-3]],
            )
            segs, fs = rec.windows, rec.sfreq
        if abs(fs - args.sfreq_nominal) > 1e-6:
            raise SystemExit(
                f"{f}: sampling rate {fs} Hz differs from --sfreq-nominal "
                f"{args.sfreq_nominal} Hz; window length would be wrong"
            )
        n_ch = segs.shape[1]
        iu = np.triu_indices(n_ch, 0)
        feats, n_real = _feature_vector_per_window(segs, fs, iu, band)  # [K, n_feat]
        n_windows = int(feats.shape[0])

        overall = _rms_pooled_nsr(feats)
        real_block = _rms_pooled_nsr(feats[:, :n_real])
        imag_block = _rms_pooled_nsr(feats[:, n_real:])
        legacy = _legacy_inverse_cv(feats)
        pooled_single.append(legacy.pop("_per_feature"))

        sid = Path(f).parts[-3]
        per_subject.append(
            {
                "subject": sid,
                "K": n_windows,
                "n_features": int(feats.shape[1]),
                "rms_pooled": overall,
                "rms_pooled_real_features": real_block,
                "rms_pooled_imaginary_features": imag_block,
                "legacy_inverse_cv": legacy,
            }
        )
        print(
            f"  {sid:22s} K={n_windows:4d}  SNR_full(rms)={overall['snr_full_recording']:7.2f}"
            f"   real={real_block['snr_full_recording']:7.2f}"
            f"   imag={imag_block['snr_full_recording']:7.2f}"
            f"   [legacy invCV full={legacy['inverse_cv_median_full_recording']:6.2f}]"
        )

    pooled = np.concatenate(pooled_single)
    np.save(args.out / "pooled_single_window_snr.npy", pooled)

    def _median(path: list[str]) -> float:
        values = []
        for row in per_subject:
            node: object = row
            for key in path:
                node = node[key]  # type: ignore[index]
            values.append(float(node))  # type: ignore[arg-type]
        return float(np.median(values))

    snr_full_median = _median(["rms_pooled", "snr_full_recording"])
    snr_single_median = _median(["rms_pooled", "snr_single_window"])
    nsr_full_median = _median(["rms_pooled", "nsr_full_recording"])
    sigma_emp = float(args.observable_signal_std * nsr_full_median)

    legacy_single_median = _median(["legacy_inverse_cv", "inverse_cv_median_single_window"])
    legacy_full_median = _median(["legacy_inverse_cv", "inverse_cv_median_full_recording"])
    sigma_legacy = float(args.observable_signal_std / max(legacy_full_median, 1e-9))

    summary = {
        "band_hz": list(band),
        "n_subjects": len(files),
        "subject_selection": (
            "all resting recordings found under --data-root"
            if args.max_subjects == 0
            else f"FIRST {args.max_subjects} files found (convenience subsample)"
        ),
        "n_channels": args.n_channels,
        "win_sec": args.win_sec,
        "sensor": args.sensor,
        "subjects_not_used": not_used,
        "primary_statistic": {
            "definition": (
                "RMS-pooled noise-to-signal on the CSD feature vector: "
                "sqrt(mean_j Var_k[y_jk]) / sqrt(mean_j Mean_k[y_jk]^2), with the "
                "variance being diag(Sigma_y); divided by sqrt(K) for the "
                "K-window average."
            ),
            "single_window_median_snr": round(snr_single_median, 4),
            "full_recording_median_snr": round(snr_full_median, 3),
            "full_recording_median_nsr": round(nsr_full_median, 6),
            "empirical_sigma_for_certificate": round(sigma_emp, 4),
            "real_feature_median_snr_full": round(
                _median(["rms_pooled_real_features", "snr_full_recording"]), 3
            ),
            "imaginary_feature_median_snr_full": round(
                _median(["rms_pooled_imaginary_features", "snr_full_recording"]), 3
            ),
        },
        "legacy_statistic": {
            "definition": (
                "median across features of |mean|/SD across windows = the "
                "reciprocal of the coefficient of variation. Reported for "
                "continuity with the pre-revision analysis ONLY; it is not an SNR."
            ),
            "single_window_median_inverse_cv": round(legacy_single_median, 4),
            "full_recording_median_inverse_cv": round(legacy_full_median, 3),
            "implied_sigma": round(sigma_legacy, 4),
        },
        "tested_snr_range": [4, 400],
        "model_anchor_snr": 40,
        "per_subject": per_subject,
    }

    # ---- reduced structured Sigma_y (optional) --------------------------------
    if args.estimate_cov:
        from sklearn.covariance import LedoitWolf

        segs, fs = _load_windows(files[0], 8, win, band)
        iu = np.triu_indices(8, 0)
        feats, _ = _feature_vector_per_window(segs, fs, iu, band)
        step = max(feats.shape[1] // 400, 1)
        feats_r = feats[:, ::step]
        cov = LedoitWolf().fit(feats_r).covariance_
        d = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
        corr = cov / np.outer(d, d)
        off = corr[~np.eye(corr.shape[0], dtype=bool)]
        mean_abs = np.abs(feats_r.mean(axis=0))
        summary["sigma_y_reduced"] = {
            "subject": Path(files[0]).parts[-3],
            "dim": int(cov.shape[0]),
            "n_channels": 8,
            "feature_stride": int(step),
            "mean_abs_offdiagonal_correlation": round(float(np.mean(np.abs(off))), 4),
            "sqrt_mean_diagonal": float(np.sqrt(np.mean(np.diag(cov)))),
            "rms_feature_mean": float(np.sqrt(np.mean(mean_abs * mean_abs))),
            "nsr_from_lw_diagonal_single_window": float(
                np.sqrt(np.mean(np.diag(cov)))
                / max(float(np.sqrt(np.mean(mean_abs * mean_abs))), 1e-300)
            ),
            "note": (
                "clearly non-diagonal => i.i.d. sigma^2 I is an approximation. The "
                "absolute scale here is in recording units and is NOT commensurable "
                "with the model sigma; only the dimensionless ratio transfers."
            ),
        }
        np.save(args.out / "sigma_y_reduced.npy", cov)
        print(
            f"reduced Sigma_y dim={cov.shape[0]}  mean|off-diag corr|="
            f"{summary['sigma_y_reduced']['mean_abs_offdiagonal_correlation']}"
        )

    (args.out / "hbn_noise_anchor.json").write_text(json.dumps(summary, indent=2))

    # ---- figure ---------------------------------------------------------------
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.hist(np.log10(np.clip(pooled, 1e-4, None)), bins=60, color="#2c6fbb", alpha=0.85)
        ax.axvline(
            np.log10(max(snr_single_median, 1e-4)),
            color="k",
            ls="-",
            lw=1.2,
            label=f"single-window median SNR = {snr_single_median:.2f}",
        )
        ax.axvline(
            np.log10(max(snr_full_median, 1e-4)),
            color="#c0392b",
            ls="--",
            lw=1.4,
            label=f"full-recording median SNR = {snr_full_median:.1f}",
        )
        ax.axvspan(
            np.log10(4), np.log10(400), color="grey", alpha=0.15, label="tested sweep (SNR 4-400)"
        )
        ax.set_xlabel(r"$\log_{10}$ per-feature $|\mathrm{mean}|/\mathrm{SD}$ (inverse CV)")
        ax.set_ylabel("count")
        ax.set_title(
            f"Resting-CSD feature stability and the RMS-pooled SNR anchor "
            f"({band[0]:g}-{band[1]:g} Hz)"
        )
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        args.fig.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(args.fig, bbox_inches="tight")
        print(f"wrote figure {args.fig}")
    except Exception as exc:  # pragma: no cover
        print(f"(figure skipped: {exc})")

    prim = summary["primary_statistic"]
    print("\n" + "=" * 78)
    print(f"band                              : {band[0]:g}-{band[1]:g} Hz")
    print("PRIMARY (RMS-pooled, from diag Sigma_y)")
    print(f"  single-window median SNR        : {snr_single_median:.3f}")
    print(
        f"  full-recording median SNR       : {snr_full_median:.2f}"
        f"   (model anchor = 40; sweep = 4..400)"
    )
    print(f"  real-feature median SNR (full)  : {prim['real_feature_median_snr_full']:.2f}")
    print(f"  imag-feature median SNR (full)  : {prim['imaginary_feature_median_snr_full']:.2f}")
    print(f"  => empirical sigma              : {sigma_emp:.3f}")
    print("LEGACY (median |mean|/SD = inverse CV, NOT an SNR)")
    print(f"  single-window median            : {legacy_single_median:.3f}")
    print(f"  full-recording median           : {legacy_full_median:.2f}")
    print(f"  => implied sigma                : {sigma_legacy:.3f}")
    print("=" * 78)
    print("Re-run the certificate at the empirical noise level with:")
    print(
        f"  python3 -m cmc_inverse.scripts.run_eic_stage0_log --sigma {sigma_emp:.3f} "
        f"--out outputs/eic_log_empirical_sigma/"
    )
    print(f"wrote {args.out / 'hbn_noise_anchor.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
