"""The validation harness must reward a correct covariance and punish a wrong one.

These tests use synthetic data with a *known* covariance, so "did the harness
identify the right model" has a ground truth. A harness that cannot separate the
true covariance from a misspecified one would certify anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmc_inverse.evaluation.noise_covariance import StructuredNoise
from cmc_inverse.evaluation.noise_validation import (
    ACCEPTANCE_GATES,
    CandidateSpec,
    apply_gates,
    cross_validate,
    fit_scale_on_train,
    grouped_folds,
    leave_one_subject_out,
    marginal_shape_error,
    score_held_out,
)

# --------------------------------------------------------------------------- #
# splitting
# --------------------------------------------------------------------------- #


def test_grouped_folds_partition_the_subjects() -> None:
    subjects = [f"sub-{i:02d}" for i in range(10)]
    folds = grouped_folds(subjects, 5)
    assert len(folds) == 5
    seen: list[str] = []
    for fold in folds:
        assert not set(fold.train) & set(fold.test)
        assert set(fold.train) | set(fold.test) == set(subjects)
        seen.extend(fold.test)
    assert sorted(seen) == sorted(subjects)


def test_grouped_folds_are_deterministic_and_order_independent() -> None:
    subjects = [f"sub-{i:02d}" for i in range(9)]
    a = grouped_folds(subjects, 3)
    b = grouped_folds(list(reversed(subjects)), 3)
    assert [f.test for f in a] == [f.test for f in b]


def test_leave_one_subject_out_holds_out_exactly_one() -> None:
    subjects = ["a", "b", "c"]
    folds = leave_one_subject_out(subjects)
    assert len(folds) == 3
    assert all(len(f.test) == 1 and len(f.train) == 2 for f in folds)


def test_grouped_folds_rejects_too_many_folds() -> None:
    with pytest.raises(ValueError, match="exceeds"):
        grouped_folds(["a", "b"], 5)


def test_no_window_from_a_test_subject_appears_in_training() -> None:
    """The property that makes this a subject split rather than a window split."""

    rng = np.random.default_rng(0)
    per_subject = {f"s{i}": rng.normal(size=(7, 4)) + i * 100.0 for i in range(6)}
    for fold in grouped_folds(list(per_subject), 3):
        train = np.concatenate([per_subject[s] for s in fold.train])
        test = np.concatenate([per_subject[s] for s in fold.test])
        for row in test:
            assert not np.any(np.all(np.isclose(train, row), axis=1))


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #


def _truth(n: int = 30, r: int = 3, scale: float = 1.0, seed: int = 0) -> StructuredNoise:
    rng = np.random.default_rng(seed)
    return StructuredNoise(
        d=rng.uniform(0.5, 1.5, size=n), u=rng.normal(scale=0.5, size=(n, r)), scale=scale
    )


def _sample(noise: StructuredNoise, n_draws: int, seed: int) -> np.ndarray:
    dense = noise.scale**2 * (np.diag(noise.d) + noise.u @ noise.u.T)
    chol = np.linalg.cholesky(dense)
    return np.random.default_rng(seed).normal(size=(n_draws, noise.n_features)) @ chol.T


def test_correct_model_beats_isotropic_on_held_out_nll() -> None:
    truth = _truth()
    data = _sample(truth, 4000, seed=1)
    correct = score_held_out(truth, data)
    isotropic = score_held_out(StructuredNoise.isotropic(truth.n_features, 1.0), data)
    assert correct["nll_per_feature"] < isotropic["nll_per_feature"]


def test_correct_model_is_calibrated_and_a_wrong_scale_is_not() -> None:
    truth = _truth()
    data = _sample(truth, 4000, seed=2)
    assert score_held_out(truth, data)["calibration"] == pytest.approx(1.0, abs=0.08)
    inflated = score_held_out(truth.rescaled(truth.scale * 3.0), data)["calibration"]
    assert inflated < 0.5


def test_scale_fitted_on_train_calibrates_the_held_out_score() -> None:
    truth = _truth(scale=2.5)
    train, test = _sample(truth, 3000, seed=3), _sample(truth, 3000, seed=4)
    shape_only = truth.rescaled(1.0)
    fitted = shape_only.rescaled(fit_scale_on_train(shape_only, train))
    assert fitted.scale == pytest.approx(truth.scale, rel=0.05)
    assert score_held_out(fitted, test)["calibration"] == pytest.approx(1.0, abs=0.1)


def test_marginal_shape_error_is_small_for_the_true_model() -> None:
    truth = _truth(n=40, r=3)
    data = _sample(truth, 6000, seed=5)
    subset = np.arange(0, 40, 2)
    correct = marginal_shape_error(truth, data, subset)
    wrong = marginal_shape_error(StructuredNoise.isotropic(truth.n_features, 1.0), data, subset)
    assert correct["relative_frobenius_error"] < wrong["relative_frobenius_error"]
    assert correct["offdiagonal_correlation_agreement"] > 0.8


# --------------------------------------------------------------------------- #
# the gates
# --------------------------------------------------------------------------- #


def _harness(seed: int = 6):
    truth = _truth(n=24, r=2)
    per_subject = {f"s{i}": _sample(truth, 500, seed=seed + i) for i in range(6)}

    def fit_true(train: np.ndarray):
        return truth.rescaled(1.0), {"kind": "oracle"}

    def fit_iso(train: np.ndarray):
        return StructuredNoise.isotropic(truth.n_features, 1.0), {"kind": "isotropic"}

    def fit_diag(train: np.ndarray):
        var = train.var(axis=0, ddof=1)
        var = var / float(np.mean(var))
        return StructuredNoise(d=var, u=np.zeros((truth.n_features, 0)), scale=1.0), {
            "kind": "diagonal"
        }

    return (
        truth,
        per_subject,
        [
            CandidateSpec(name="oracle", fit=fit_true, description="the true covariance"),
            CandidateSpec(name="isotropic", fit=fit_iso),
            CandidateSpec(name="diagonal", fit=fit_diag),
        ],
    )


def test_cross_validate_runs_every_candidate_on_every_fold() -> None:
    _, per_subject, candidates = _harness()
    folds = grouped_folds(list(per_subject), 3)
    results = cross_validate(candidates, per_subject, folds)
    for name in ("oracle", "isotropic", "diagonal"):
        entries = results["candidates"][name]["per_fold"]
        assert len(entries) == 3
        assert all(e["status"] == "ok" for e in entries)


def test_oracle_wins_and_isotropic_does_not_pass_its_own_gate() -> None:
    _, per_subject, candidates = _harness()
    folds = grouped_folds(list(per_subject), 3)
    results = cross_validate(candidates, per_subject, folds)
    verdicts = apply_gates(results, floor_pairs={})
    assert verdicts["oracle"]["checks"]["beats_baselines"]["passed"]
    assert not verdicts["isotropic"]["checks"]["beats_baselines"]["passed"]


def test_a_candidate_that_raises_is_recorded_not_propagated() -> None:
    _, per_subject, candidates = _harness()

    def explode(train: np.ndarray):
        raise RuntimeError("estimator blew up")

    candidates.append(CandidateSpec(name="broken", fit=explode))
    results = cross_validate(candidates, per_subject, grouped_folds(list(per_subject), 3))
    block = results["candidates"]["broken"]
    assert all(e["status"] == "failed" for e in block["per_fold"])
    assert "estimator blew up" in block["per_fold"][0]["error"]
    assert block["summary"]["status"] == "failed_on_every_fold"
    assert apply_gates(results)["broken"]["verdict"] == "FAIL"


def test_missing_floor_twin_is_untested_not_passed() -> None:
    """ "We did not check" must never be recorded as "it is fine"."""

    _, per_subject, candidates = _harness()
    results = cross_validate(candidates, per_subject, grouped_folds(list(per_subject), 3))
    verdicts = apply_gates(results, floor_pairs={})
    floor = verdicts["oracle"]["checks"]["floor_insensitive"]
    assert floor["untested"] is True
    assert floor["passed"] is False
    assert verdicts["oracle"]["verdict"] == "FAIL"


def test_floor_gate_passes_when_the_twin_agrees() -> None:
    _, per_subject, candidates = _harness()
    candidates.append(CandidateSpec(name="oracle_floor10x", fit=candidates[0].fit))
    results = cross_validate(candidates, per_subject, grouped_folds(list(per_subject), 3))
    verdicts = apply_gates(results, floor_pairs={"oracle": "oracle_floor10x"})
    assert verdicts["oracle"]["checks"]["floor_insensitive"]["passed"]
    assert verdicts["oracle"]["verdict"] == "PASS"


def test_gate_definitions_are_recorded_in_the_results() -> None:
    _, per_subject, candidates = _harness()
    results = cross_validate(candidates, per_subject, grouped_folds(list(per_subject), 3))
    apply_gates(results)
    assert results["gates"]["definitions"] == ACCEPTANCE_GATES
