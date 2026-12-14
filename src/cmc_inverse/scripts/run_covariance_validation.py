"""Cross-validate covariance candidates on certified HBN channels, split by subject.

This is the gate that decides whether *any* empirical noise model earns the right
to enter a Fisher certificate. It runs before the matched Fisher computation and
its verdict is binding: if no candidate passes, the reported result is that
empirical feature-space whitening is not supported by these data.

Candidates (declared before any was scored)
-------------------------------------------
* ``isotropic``  -- ``sigma^2 I`` baseline.
* ``diagonal``   -- per-feature variance, no off-diagonal structure. The baseline
  that matters: beating isotropic is easy, because feature variances span orders
  of magnitude. Beating *diagonal* requires genuine correlation structure.
* ``pooled_rank{r}``      -- the existing correlation-space factor model, the
  benchmark carried over from the stress test.
* ``freqblock_shrink{a}`` -- shrunk sample covariance within each frequency bin.
  With 16 channels a block holds 272 features against thousands of windows, so
  unlike the 22,784-dimensional joint problem this one is over-determined.
* ``*_floor10x`` twins    -- identical but for a 10x numerical floor, which is
  how gate 3 tests whether a candidate is measuring the data or the floor.

Example::

    python3 -m cmc_inverse.scripts.run_covariance_validation \\
        --certificate data/derived/channel_certificate_20260804/channel_certificate.json \\
        --data-root "data/hbn/R11_mini_L100_bdf" \\
        --n-folds 5 \\
        --out outputs/covariance_validation_20260804/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from cmc_inverse.evaluation.noise_covariance import (
    CsdFeatureLayout,
    StructuredNoise,
    dead_feature_mask,
    estimate_frequency_blocked_noise,
    estimate_structured_noise,
)
from cmc_inverse.evaluation.noise_validation import (
    ACCEPTANCE_GATES,
    CandidateSpec,
    apply_gates,
    cross_validate,
    grouped_folds,
    leave_one_subject_out,
)


def _parse_band(text: str) -> tuple[float, float]:
    lo_text, _, hi_text = text.partition(",")
    lo, hi = float(lo_text), float(hi_text)
    if not 0.0 <= lo < hi:
        raise ValueError(f"invalid band {text!r}")
    return lo, hi


def build_candidates(
    *,
    layout: CsdFeatureLayout,
    alive: np.ndarray,
    ranks: tuple[int, ...],
    shrinkages: tuple[float, ...],
    residual_floor: float,
    floor_multiplier: float,
) -> list[CandidateSpec]:
    """Declared candidate list. Built before any held-out score is computed."""

    n_features = layout.n_features

    def fit_isotropic(train: np.ndarray):
        return StructuredNoise.isotropic(n_features, 1.0), {"kind": "isotropic"}

    def fit_diagonal(train: np.ndarray):
        var = train.var(axis=0, ddof=1)
        positive = var[alive & (var > 0.0)]
        floor = 1e-12 * float(np.median(positive)) if positive.size else 1e-30
        var = np.clip(var, floor, None)
        var = var / float(np.mean(var))
        return StructuredNoise(d=var, u=np.zeros((n_features, 0), dtype=np.float64), scale=1.0), {
            "kind": "diagonal",
            "n_floored": float(np.sum(var <= floor)),
        }

    def make_pooled(rank: int, floor: float):
        def fit(train: np.ndarray):
            return estimate_structured_noise(
                train, rank=rank, scale=1.0, alive=alive, residual_floor=floor
            )

        return fit

    def make_freqblock(shrinkage: float, jitter: float):
        def fit(train: np.ndarray):
            return estimate_frequency_blocked_noise(
                train,
                layout=layout,
                scale=1.0,
                shrinkage=shrinkage,
                alive=alive,
                jitter=jitter,
            )

        return fit

    candidates: list[CandidateSpec] = [
        CandidateSpec(name="isotropic", fit=fit_isotropic, description="sigma^2 I baseline"),
        CandidateSpec(
            name="diagonal",
            fit=fit_diagonal,
            description="per-feature variance, no off-diagonal structure",
        ),
    ]
    for rank in ranks:
        candidates.append(
            CandidateSpec(
                name=f"pooled_rank{rank}",
                fit=make_pooled(rank, residual_floor),
                description=f"correlation-space factor model, rank {rank}",
                floor_parameter=residual_floor,
                metadata={"rank": rank},
            )
        )
        candidates.append(
            CandidateSpec(
                name=f"pooled_rank{rank}_floor10x",
                fit=make_pooled(rank, residual_floor * floor_multiplier),
                description=f"rank {rank} with a {floor_multiplier}x residual floor",
                floor_parameter=residual_floor * floor_multiplier,
                metadata={"rank": rank, "floor_twin_of": f"pooled_rank{rank}"},
            )
        )
    for shrink in shrinkages:
        tag = f"{shrink:g}".replace(".", "p")
        candidates.append(
            CandidateSpec(
                name=f"freqblock_shrink{tag}",
                fit=make_freqblock(shrink, 1e-10),
                description=f"per-frequency shrunk covariance, shrinkage {shrink:g}",
                floor_parameter=1e-10,
                metadata={"shrinkage": shrink},
            )
        )
        candidates.append(
            CandidateSpec(
                name=f"freqblock_shrink{tag}_floor10x",
                fit=make_freqblock(shrink, 1e-9),
                description=f"shrinkage {shrink:g} with a 10x jitter floor",
                floor_parameter=1e-9,
                metadata={"shrinkage": shrink, "floor_twin_of": f"freqblock_shrink{tag}"},
            )
        )
    return candidates


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--band", default="1,45")
    parser.add_argument("--win-sec", type=float, default=2.0)
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="grouped K-fold over subjects; 0 = leave-one-subject-out",
    )
    parser.add_argument("--ranks", type=int, nargs="+", default=[10, 30])
    parser.add_argument("--shrinkages", type=float, nargs="+", default=[0.01, 0.1, 0.5])
    parser.add_argument("--residual-floor", type=float, default=1e-3)
    parser.add_argument("--floor-multiplier", type=float, default=10.0)
    parser.add_argument(
        "--standardise", default="demean", choices=("demean", "correlation", "none")
    )
    parser.add_argument("--max-subjects", type=int, default=0)
    parser.add_argument("--shape-subset-size", type=int, default=300)
    parser.add_argument(
        "--reference",
        choices=("certificate", "prep"),
        default="certificate",
        help="certificate: full-pool average reference (the 2026-08-04 run); "
        "prep: each recording's PREP operator R_B, included recordings "
        "only (A10 amendment 2026-11-26)",
    )
    parser.add_argument("--prep-dir", type=Path, default=Path("outputs/hbn_prep_20261126"))
    parser.add_argument(
        "--drop-subjects",
        default="",
        help="comma-separated subjects to leave out (sensitivity check)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    band = _parse_band(args.band)
    args.out.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.eeg.hbn_loader import load_subject_features
    from cmc_inverse.scripts.build_matched_leadfield import channel_space_from_certificate

    space = channel_space_from_certificate(args.certificate)
    print(f"certificate verified: {space.n_selected} channels {list(space.selected_names)}")

    operators, not_used = None, {}
    drop = tuple(x.strip() for x in args.drop_subjects.split(",") if x.strip())
    if args.reference == "prep":
        from cmc_inverse.eeg.robust_reference import included_operators

        operators, not_used = included_operators(args.prep_dir, drop)
        print(f"PREP operators: {len(operators)} recordings; not used: {not_used}")
    elif drop:
        raise SystemExit("--drop-subjects needs --reference prep")
    print("loading recordings on the certified sensor space ...", flush=True)
    per_subject, freqs = load_subject_features(
        args.data_root,
        space,
        win_sec=args.win_sec,
        band=band,
        max_subjects=args.max_subjects,
        standardise=args.standardise,
        operators=operators,
    )
    n_windows = sum(v.shape[0] for v in per_subject.values())
    n_features = next(iter(per_subject.values())).shape[1]
    print(
        f"  {len(per_subject)} subjects, {n_windows} windows, "
        f"{n_features} features, {freqs.size} frequency bins"
    )

    layout = CsdFeatureLayout(
        n_channels=space.n_selected, n_freqs=int(freqs.size), order="pair_major"
    )
    if layout.n_features != n_features:
        raise SystemExit(
            f"layout implies {layout.n_features} features but the data have {n_features}"
        )
    dead = dead_feature_mask(layout)
    alive = ~dead
    print(f"  structurally dead features: {int(dead.sum())} ({dead.mean():.2%})")

    folds = (
        leave_one_subject_out(list(per_subject))
        if args.n_folds == 0
        else grouped_folds(list(per_subject), args.n_folds)
    )
    print(
        f"  {len(folds)} subject-grouped folds "
        f"({len(folds[0].train)} train / {len(folds[0].test)} test subjects)"
    )

    # The shape subset must contain pairs the candidates actually make a
    # prediction about. A uniform draw from 22,784 features spread over 89
    # frequency blocks almost never samples two features from the *same* block,
    # so a block-diagonal model would be scored almost entirely on cross-block
    # pairs, where it correctly predicts zero -- and would look uninformative for
    # a reason that has nothing to do with its fit. Whole frequency bins are used
    # instead, which is where within-block structure lives; a mixed subset is
    # scored alongside so cross-frequency structure is not simply assumed absent.
    from cmc_inverse.evaluation.noise_covariance import frequency_block_indices

    rng = np.random.default_rng(0)
    alive_idx = np.flatnonzero(alive)
    blocks = frequency_block_indices(layout)
    per_block = max(1, args.shape_subset_size // max(len(blocks), 1))
    chosen_bins = np.linspace(0, len(blocks) - 1, num=min(3, len(blocks))).astype(int)
    within = np.concatenate([blocks[b][alive[blocks[b]]] for b in chosen_bins])
    if within.size > args.shape_subset_size:
        within = np.sort(rng.choice(within, size=args.shape_subset_size, replace=False))
    shape_subset = np.sort(within)
    mixed_subset = np.sort(
        rng.choice(alive_idx, size=min(args.shape_subset_size, alive_idx.size), replace=False)
    )
    print(
        f"  shape subset: {shape_subset.size} alive features from frequency bins "
        f"{[float(freqs[b]) for b in chosen_bins]} (within-block); "
        f"{mixed_subset.size} uniformly drawn (mixed)"
    )
    del per_block

    candidates = build_candidates(
        layout=layout,
        alive=alive,
        ranks=tuple(args.ranks),
        shrinkages=tuple(args.shrinkages),
        residual_floor=args.residual_floor,
        floor_multiplier=args.floor_multiplier,
    )
    print(f"  {len(candidates)} candidates: {[c.name for c in candidates]}")

    print("\ncross-validating ...", flush=True)
    results = cross_validate(
        candidates,
        per_subject,
        folds,
        shape_subsets={"within_block": shape_subset, "mixed": mixed_subset},
        alive=alive,
    )

    floor_pairs = {
        spec.name: f"{spec.name}_floor10x"
        for spec in candidates
        if f"{spec.name}_floor10x" in results["candidates"]
    }
    verdicts = apply_gates(results, floor_pairs=floor_pairs)

    results["meta"] = {
        "script": "run_covariance_validation.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reference": args.reference,
        "prep_dir": str(args.prep_dir) if args.reference == "prep" else None,
        "subjects_used": sorted(per_subject),
        "subjects_not_used": not_used,
        "certificate": str(args.certificate),
        "channel_ordering_sha256": space.ordering_sha256(),
        "reference_operator_sha256": space.reference_operator_sha256(),
        "selected_channels": list(space.selected_names),
        "data_root": str(args.data_root),
        "band_hz": list(band),
        "win_sec": args.win_sec,
        "standardise": args.standardise,
        "n_subjects": len(per_subject),
        "n_windows_total": int(n_windows),
        "n_features": int(n_features),
        "n_dead_features": int(dead.sum()),
        "n_frequency_bins": int(freqs.size),
        "frequencies_hz": freqs.tolist(),
        "n_folds": len(folds),
        "split": "grouped by subject; windows within a recording are not "
        "independent replicates and are never split across folds",
        "shape_subset_within_block_size": int(shape_subset.size),
        "shape_subset_mixed_size": int(mixed_subset.size),
        "shape_subset_note": (
            "within_block draws whole frequency bins so that block-diagonal "
            "candidates are scored on pairs they actually model; mixed draws "
            "uniformly so cross-frequency structure is still tested"
        ),
        "n_features_scored": int(alive.sum()),
        "scoring_support": (
            "the 22,784 informative features; structurally dead features are "
            "excluded from the likelihood because a near-zero variance there is "
            "rewarded for predicting a constructional zero, which is worth -1.47 "
            "per-feature NLL to a floored diagonal model and does not compare "
            "covariance structure"
        ),
        "gates_declared_before_scoring": True,
        "acceptance_gates": ACCEPTANCE_GATES,
        "per_subject_windows": {k: int(v.shape[0]) for k, v in per_subject.items()},
    }

    out_path = args.out / "covariance_validation.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 92)
    header = "%-32s %16s %14s %7s %s"
    print(header % ("candidate", "shape NLL/feat", "scale ratio", "folds", "verdict"))
    print("-" * 92)
    rows = sorted(
        results["candidates"].items(),
        key=lambda kv: kv[1]["summary"].get("nll_per_feature_shape_mean", float("inf")),
    )
    for name, block in rows:
        summary = block["summary"]
        verdict = verdicts.get(name, {})
        if summary.get("n_folds_ok", 0) == 0:
            print(header % (name, "-", "-", "0", "FAIL (all folds failed)"))
            continue
        failed = verdict.get("failed_gates", [])
        label = verdict.get("verdict", "?")
        if failed:
            label = f"{label} ({', '.join(failed)})"
        print(
            header
            % (
                name,
                f"{summary['nll_per_feature_shape_mean']:.6f}",
                f"{summary['scale_transfer_ratio_median']:.3e}",
                str(summary["n_folds_ok"]),
                label,
            )
        )
    print("=" * 92)

    passing = [n for n, v in verdicts.items() if v.get("verdict") == "PASS"]
    if passing:
        print(f"\ncandidates passing every predeclared gate: {passing}")
    else:
        print(
            "\nNO candidate passed every predeclared gate. Under the declared "
            "criteria, empirical feature-space whitening is not supported by "
            "these data; that is the result to report."
        )
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
