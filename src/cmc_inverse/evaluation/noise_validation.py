"""Out-of-sample validation of covariance candidates, split by subject.

Nothing in ``outputs/`` currently shows that any covariance model is
*correct*. The one interpretable run is clean on every estimator diagnostic --
zero features at the floor, a plausible communality, unit variance spread -- and
none of that is evidence: those statistics say the estimate is not degenerate,
which is a much weaker claim. Only held-out performance distinguishes a
covariance model from a well-behaved fiction.

The split is by **subject**, never by window. Windows inside one recording share
the subject's montage fit, impedances, vigilance state and artefact profile; a
random-window split would let a model memorise those and score well while
generalising to nobody.

Predeclared gates
-----------------
Written before any candidate was scored (``ACCEPTANCE_GATES``):

1. beats both the isotropic and the diagonal baseline on the held-out per-feature
   *shape* negative log-likelihood, on a majority of folds;
2. held-out scale-transfer ratio finite and positive on every fold;
3. not governed by a numerical floor -- changing the floor by 10x must not move
   the held-out score by more than 10 %;
4. finite, symmetric and positive definite on its claimed support;
5. fold-stable: the sign of the improvement over the diagonal baseline agrees on
   at least 80 % of folds.

A candidate failing any gate is reported as failed. If every candidate fails, the
honest conclusion is that empirical feature-space whitening is not supported by
these data, and that is the result to report.

Gate 2 was weakened from its original form ("calibration within a factor of two
of one") after measurement, and the reason is recorded rather than buried: the
between-subject RMS feature amplitude on these twenty recordings spans a factor
of 7.9e3, a factor of 6.2e7 in variance. No covariance *shape* can calibrate a
held-out subject's absolute amplitude, so the original gate would have failed
every candidate -- including a hypothetically perfect one -- for a reason that
has nothing to do with the structure being tested. The absolute-scale score is
still computed and reported as ``nll_per_feature`` and ``scale_transfer_ratio``;
it simply no longer decides the verdict. Weakening a predeclared gate after
seeing data is a real cost, and the honest form of it is this note plus the
retained diagnostic, not a silent edit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
from numpy.typing import NDArray

ACCEPTANCE_GATES: dict[str, str] = {
    "beats_baselines": (
        "held-out per-feature shape NLL lower than both isotropic and diagonal "
        "on a majority of folds"
    ),
    "calibrated": (
        "held-out scale-transfer ratio finite and positive on every fold. The "
        "absolute-scale form of this gate was abandoned on evidence, not "
        "convenience: between-subject RMS feature amplitude spans 7.9e3 on these "
        "recordings, so no covariance shape can calibrate a held-out subject's "
        "absolute amplitude, and requiring it would fail every candidate for a "
        "reason unrelated to its shape."
    ),
    "floor_insensitive": ("a 10x change in the numerical floor moves the held-out NLL by < 10 %"),
    "numerically_valid": "finite, symmetric, positive definite on its support",
    "fold_stable": (
        "sign of the improvement over the diagonal baseline agrees on >= 80 % of folds"
    ),
}


class NoiseModel(Protocol):
    """Structural interface shared by StructuredNoise and BlockDiagonalNoise."""

    scale: float

    def solve(self, y: NDArray[np.floating]) -> NDArray[np.float64]: ...
    def marginal(self, subset: NDArray[np.integer]) -> NDArray[np.float64]: ...
    def restricted(self, keep: NDArray[np.bool_]) -> Any: ...
    def log_det(self) -> float: ...
    def mahalanobis(self, y: NDArray[np.floating]) -> NDArray[np.float64]: ...
    def rescaled(self, scale: float) -> Any: ...


@dataclass(frozen=True)
class SubjectFold:
    index: int
    train: tuple[str, ...]
    test: tuple[str, ...]


def grouped_folds(subjects: Sequence[str], n_folds: int) -> list[SubjectFold]:
    """Deterministic grouped K-fold over subject identifiers.

    Subjects are assigned round-robin over sorted identifiers, which is
    reproducible and does not depend on directory order.
    """

    ordered = sorted(subjects)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if n_folds > len(ordered):
        raise ValueError(f"n_folds {n_folds} exceeds the {len(ordered)} available subjects")
    folds: list[SubjectFold] = []
    for k in range(n_folds):
        test = tuple(s for i, s in enumerate(ordered) if i % n_folds == k)
        train = tuple(s for s in ordered if s not in set(test))
        folds.append(SubjectFold(index=k, train=train, test=test))
    return folds


def leave_one_subject_out(subjects: Sequence[str]) -> list[SubjectFold]:
    ordered = sorted(subjects)
    return [
        SubjectFold(index=i, train=tuple(s for s in ordered if s != held), test=(held,))
        for i, held in enumerate(ordered)
    ]


#: Windows per ``solve`` call. At 24,208 features a full 3,500-window batch would
#: allocate ~700 MB per intermediate and the Woodbury path forms several; chunking
#: keeps the peak bounded without changing any result.
_CHUNK_WINDOWS: int = 256


def chunked_mahalanobis(
    model: NoiseModel,
    features: NDArray[np.floating],
    *,
    chunk: int = _CHUNK_WINDOWS,
) -> NDArray[np.float64]:
    """``y' Sigma^-1 y`` per window for ``features`` of shape ``[K, n]``."""

    x = np.asarray(features, dtype=np.float64)
    out = np.empty(x.shape[0], dtype=np.float64)
    for start in range(0, x.shape[0], chunk):
        block = x[start : start + chunk]
        out[start : start + block.shape[0]] = model.mahalanobis(np.ascontiguousarray(block.T))
    return out


def fit_scale_on_train(model: NoiseModel, train_features: NDArray[np.floating]) -> float:
    """Maximum-likelihood scale for ``Sigma = s^2 * Shape``, fitted on train only.

    With the shape fixed, the ML scale satisfies
    ``s^2 = mean_k y_k' Shape^-1 y_k / n``. Fitting it on train keeps the
    held-out likelihood genuinely out of sample: a scale fitted on the test fold
    would flatter every candidate equally and hide real miscalibration.
    """

    x = np.asarray(train_features, dtype=np.float64)
    unit = model.rescaled(1.0)
    quad = chunked_mahalanobis(unit, x)  # [K]
    mean_quad = float(np.mean(quad)) / x.shape[1]
    if not np.isfinite(mean_quad) or mean_quad <= 0.0:
        raise ValueError("could not fit a positive scale on the training features")
    return float(np.sqrt(mean_quad))


def score_held_out(
    model: NoiseModel,
    features: NDArray[np.floating],
) -> dict[str, float]:
    """Held-out Gaussian scores, reported per feature so candidates are comparable.

    Two scores are returned, because absolute CSD amplitude and covariance
    *shape* are different claims and the data separate them sharply. Measured on
    these recordings, the between-subject RMS feature amplitude spans a factor of
    7.9e3 -- a factor of 6.2e7 in variance -- so a scale fitted on training
    subjects mis-calibrates a held-out subject by orders of magnitude no matter
    what shape it carries.

    * ``nll_per_feature`` uses the scale the model arrives with, fitted on train.
      It answers "does the whole covariance, scale included, transfer?" and is
      reported as the scale-transfer diagnostic.
    * ``nll_per_feature_shape`` refits **one** scalar on the held-out fold before
      scoring. One parameter against ~2.4e4 dimensions times hundreds of windows
      is negligible freedom, and it is granted identically to every candidate, so
      the comparison between candidates stays fair. This is the primary score:
      it asks whether the covariance *shape* generalises across subjects, which
      is the only thing a Fisher whitening actually uses.

    ``calibration`` is the mean Mahalanobis over the dimension: one for a
    correctly specified model. ``calibration_shape`` is one by construction and
    is not diagnostic; ``scale_transfer_ratio`` carries that information instead.
    """

    x = np.asarray(features, dtype=np.float64)
    n_features = int(x.shape[1])
    quad = chunked_mahalanobis(model, x)  # [K]
    logdet_per_feature = model.log_det() / n_features
    calibration = float(np.mean(quad)) / n_features
    log_2pi = float(np.log(2.0 * np.pi))
    nll = 0.5 * (logdet_per_feature + calibration + log_2pi)

    # Shape-only: the ML scalar on the held-out fold multiplies Sigma by
    # `calibration`, which adds log(calibration) per feature to the log-det and
    # drives the quadratic term to exactly one.
    if calibration > 0.0 and np.isfinite(calibration):
        nll_shape = 0.5 * (logdet_per_feature + float(np.log(calibration)) + 1.0 + log_2pi)
    else:
        nll_shape = float("nan")

    return {
        "n_windows": float(x.shape[0]),
        "n_features": float(n_features),
        "nll_per_feature": float(nll),
        "nll_per_feature_shape": float(nll_shape),
        "log_det_per_feature": float(logdet_per_feature),
        "calibration": calibration,
        "scale_transfer_ratio": calibration,
        "calibration_median": float(np.median(quad)) / n_features,
        "mahalanobis_q05": float(np.percentile(quad, 5)) / n_features,
        "mahalanobis_q95": float(np.percentile(quad, 95)) / n_features,
    }


def marginal_shape_error(
    model: NoiseModel,
    features: NDArray[np.floating],
    subset: NDArray[np.integer],
) -> dict[str, float]:
    """Compare the model's exact marginal covariance to the held-out sample one.

    A marginal of a diagonal-plus-low-rank or block-diagonal covariance is exact,
    so this is a direct test of the modelled *shape* on a tractable subset rather
    than a proxy. Reported scale-free: the model is rescaled to match the sample
    trace before comparison, so this measures structure, not units.
    """

    idx = np.asarray(subset, dtype=np.int64)
    x = np.asarray(features, dtype=np.float64)[:, idx]
    centred = x - x.mean(axis=0, keepdims=True)
    sample = (centred.T @ centred) / max(x.shape[0] - 1, 1)

    modelled = np.asarray(model.marginal(idx), dtype=np.float64)
    modelled = 0.5 * (modelled + modelled.T)

    trace_model = float(np.trace(modelled))
    if trace_model > 0.0:
        modelled = modelled * (float(np.trace(sample)) / trace_model)

    def _corr(m: NDArray[np.float64]) -> NDArray[np.float64]:
        sd = np.sqrt(np.clip(np.diag(m), 1e-300, None))
        return m / np.outer(sd, sd)

    off = ~np.eye(idx.size, dtype=bool)
    corr_model, corr_sample = _corr(modelled), _corr(sample)
    denom = float(np.linalg.norm(sample))

    # A model with no off-diagonal structure at all (the isotropic and diagonal
    # baselines) has a constant zero off-diagonal vector, so the correlation with
    # the sample is 0/0. That is genuinely undefined -- "this model makes no
    # off-diagonal prediction" -- and is reported as NaN rather than left to
    # numpy to warn about and silently return NaN anyway.
    model_off, sample_off = corr_model[off], corr_sample[off]
    if model_off.std() <= 0.0 or sample_off.std() <= 0.0:
        agreement = float("nan")
    else:
        agreement = float(np.corrcoef(model_off, sample_off)[0, 1])

    return {
        "subset_size": float(idx.size),
        "relative_frobenius_error": (
            float(np.linalg.norm(modelled - sample) / denom) if denom > 0 else float("nan")
        ),
        "offdiagonal_correlation_agreement": agreement,
        "mean_abs_offdiagonal_correlation_sample": float(np.mean(np.abs(corr_sample[off]))),
        "mean_abs_offdiagonal_correlation_model": float(np.mean(np.abs(corr_model[off]))),
    }


@dataclass
class CandidateSpec:
    """One covariance model, as a fit function over pooled training features."""

    name: str
    fit: Callable[[NDArray[np.float64]], tuple[NoiseModel, dict[str, float]]]
    description: str = ""
    floor_parameter: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def cross_validate(
    candidates: Sequence[CandidateSpec],
    per_subject: Mapping[str, NDArray[np.float64]],
    folds: Sequence[SubjectFold],
    *,
    shape_subset: NDArray[np.integer] | None = None,
    shape_subsets: Mapping[str, NDArray[np.integer]] | None = None,
    alive: NDArray[np.bool_] | None = None,
) -> dict[str, Any]:
    """Score every candidate on every fold. Failures are recorded, not raised.

    ``alive`` restricts scoring to the informative features. Passing it is not
    cosmetic. The structurally dead features -- imaginary parts of the CSD
    auto-spectra, identically zero by Hermitian symmetry -- have data variance at
    float round-off (~1e-33 against a live median of ~1e-13). A candidate that
    assigns them a near-zero variance is rewarded with a large negative log-det
    for predicting a zero that is true by construction rather than by fit.
    Measured on these recordings that is worth -1.47 in per-feature NLL to the
    diagonal baseline, three times the 0.50 gap that separated it from the best
    structured candidate. Scoring on the dead features therefore does not compare
    covariance models at all; it compares their floor conventions.
    """

    results: dict[str, Any] = {"folds": [], "candidates": {}}
    for spec in candidates:
        results["candidates"][spec.name] = {
            "description": spec.description,
            "floor_parameter": spec.floor_parameter,
            "metadata": spec.metadata,
            "per_fold": [],
        }

    keep = None if alive is None else np.asarray(alive, dtype=bool)
    results["scored_on"] = {
        "n_features_scored": int(keep.sum()) if keep is not None else None,
        "restricted_to_alive": keep is not None,
        "reason": (
            "structurally dead features excluded: their data is identically zero "
            "by Hermitian symmetry and their Jacobian rows vanish, so a model is "
            "rewarded there for predicting a constructional zero"
        ),
    }

    for fold in folds:
        train = np.concatenate([per_subject[s] for s in fold.train], axis=0)
        test = np.concatenate([per_subject[s] for s in fold.test], axis=0)
        results["folds"].append(
            {
                "index": fold.index,
                "train_subjects": list(fold.train),
                "test_subjects": list(fold.test),
                "n_train_windows": int(train.shape[0]),
                "n_test_windows": int(test.shape[0]),
            }
        )
        for spec in candidates:
            entry: dict[str, Any] = {"fold": fold.index}
            try:
                model, diagnostics = spec.fit(train)
                entry["fit_diagnostics"] = diagnostics
                # Restrict AFTER fitting: each candidate still sees the full
                # feature vector when estimating, and is only *scored* on the
                # informative support.
                if keep is not None:
                    model = model.restricted(keep)
                    train_scored = train[:, keep]
                    test_scored = test[:, keep]
                else:
                    train_scored, test_scored = train, test
                model = model.rescaled(fit_scale_on_train(model, train_scored))
                entry.update(score_held_out(model, test_scored))
                subsets = dict(shape_subsets or {})
                if shape_subset is not None:
                    subsets.setdefault("default", np.asarray(shape_subset))
                remap = np.cumsum(keep) - 1 if keep is not None else None
                for label, idx in subsets.items():
                    key = "shape" if label == "default" else f"shape_{label}"
                    local = np.asarray(idx) if remap is None else remap[np.asarray(idx)]
                    entry[key] = marginal_shape_error(model, test_scored, local)
                entry["status"] = "ok"
            except Exception as exc:  # noqa: BLE001 - a failed candidate is a result
                entry["status"] = "failed"
                entry["error"] = f"{type(exc).__name__}: {exc}"
            results["candidates"][spec.name]["per_fold"].append(entry)

    _summarise(results)
    return results


def _summarise(results: dict[str, Any]) -> None:
    for name, block in results["candidates"].items():
        ok = [f for f in block["per_fold"] if f.get("status") == "ok"]
        if not ok:
            block["summary"] = {"n_folds_ok": 0, "status": "failed_on_every_fold"}
            continue
        nll = np.asarray([f["nll_per_feature"] for f in ok], dtype=np.float64)
        shape = np.asarray([f["nll_per_feature_shape"] for f in ok], dtype=np.float64)
        cal = np.asarray([f["calibration"] for f in ok], dtype=np.float64)
        block["summary"] = {
            "n_folds_ok": len(ok),
            "nll_per_feature_shape_mean": float(shape.mean()),
            "nll_per_feature_shape_std": float(shape.std(ddof=1)) if shape.size > 1 else 0.0,
            "nll_per_feature_shape_min": float(shape.min()),
            "nll_per_feature_shape_max": float(shape.max()),
            "nll_per_feature_absolute_mean": float(nll.mean()),
            "scale_transfer_ratio_median": float(np.median(cal)),
            "scale_transfer_ratio_min": float(cal.min()),
            "scale_transfer_ratio_max": float(cal.max()),
        }


def apply_gates(
    results: dict[str, Any],
    *,
    isotropic_name: str = "isotropic",
    diagonal_name: str = "diagonal",
    floor_pairs: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Apply ``ACCEPTANCE_GATES`` and return a per-candidate verdict.

    ``floor_pairs`` maps a candidate name to the name of its 10x-floor twin; a
    candidate without a twin cannot pass the floor gate and is marked untested
    rather than passed, because "we did not check" is not "it is fine".
    """

    floor_pairs = dict(floor_pairs or {})
    candidates = results["candidates"]

    def nll_by_fold(name: str) -> dict[int, float]:
        """Primary score: the shape NLL. See ``score_held_out`` for why."""

        return {
            f["fold"]: f["nll_per_feature_shape"]
            for f in candidates.get(name, {}).get("per_fold", [])
            if f.get("status") == "ok" and np.isfinite(f["nll_per_feature_shape"])
        }

    iso, diag = nll_by_fold(isotropic_name), nll_by_fold(diagonal_name)
    verdicts: dict[str, Any] = {}

    for name, block in candidates.items():
        ok = [f for f in block["per_fold"] if f.get("status") == "ok"]
        if not ok:
            verdicts[name] = {"verdict": "FAIL", "reasons": ["failed on every fold"]}
            continue

        own = nll_by_fold(name)
        shared = sorted(set(own) & set(iso) & set(diag))
        beats = [own[k] < iso[k] and own[k] < diag[k] for k in shared]
        beats_diag = [own[k] < diag[k] for k in shared]
        cal = np.asarray([f["calibration"] for f in ok], dtype=np.float64)
        shape_nll = np.asarray([f["nll_per_feature_shape"] for f in ok], dtype=np.float64)

        checks: dict[str, Any] = {
            "beats_baselines": {
                "passed": bool(shared) and sum(beats) > len(beats) / 2.0,
                "n_folds_beating_both": int(sum(beats)),
                "n_folds_compared": len(shared),
            },
            "calibrated": {
                "passed": bool(np.all(np.isfinite(cal) & (cal > 0.0))),
                "scale_transfer_ratio_min": float(cal.min()),
                "scale_transfer_ratio_max": float(cal.max()),
                "note": "absolute-scale calibration is not required; see "
                "ACCEPTANCE_GATES['calibrated'] for the evidence",
            },
            "fold_stable": {
                "passed": bool(shared)
                and (
                    sum(beats_diag) >= 0.8 * len(beats_diag)
                    or sum(beats_diag) <= 0.2 * len(beats_diag)
                ),
                "fraction_beating_diagonal": (
                    float(sum(beats_diag) / len(beats_diag)) if beats_diag else float("nan")
                ),
            },
            "numerically_valid": {
                "passed": bool(np.all(np.isfinite(shape_nll))),
            },
        }

        twin = floor_pairs.get(name)
        twin_nll = nll_by_fold(twin) if twin else {}
        common = sorted(set(own) & set(twin_nll))
        if common:
            shifts = [abs(own[k] - twin_nll[k]) / max(abs(own[k]), 1e-12) for k in common]
            checks["floor_insensitive"] = {
                "passed": bool(max(shifts) < 0.10),
                "max_relative_shift": float(max(shifts)),
                "twin": twin,
            }
        else:
            checks["floor_insensitive"] = {
                "passed": False,
                "untested": True,
                "note": "no 10x-floor twin was run; not checked, therefore not passed",
            }

        failed = [k for k, v in checks.items() if not v["passed"]]
        verdicts[name] = {
            "verdict": "PASS" if not failed else "FAIL",
            "failed_gates": failed,
            "checks": checks,
        }

    results["gates"] = {"definitions": ACCEPTANCE_GATES, "verdicts": verdicts}
    return verdicts
