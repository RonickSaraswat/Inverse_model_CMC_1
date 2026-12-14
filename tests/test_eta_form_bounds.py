"""The rigorous eta-form bounds, and the defect in the form they replace.

Three things are pinned here.

1. **Back-compatibility.** ``certificate_from_jacobians`` grew two keyword
   arguments (``eta_form``, ``eps_relative``). With both at their defaults it must
   reproduce the values stored in ``outputs/admissible_population_*``
   exactly, so every published artifact still reproduces.
2. **The replaced form is not a bound.** Raising every computed singular value by
   eps while keeping the computed singular *vectors* is not justified by Weyl's
   inequality, which controls values and not vectors. An adversarial search over
   perturbations of spectral norm eps finds a true kappa below it.
3. **The eta-form is a bound.** The same adversarial search never goes below the
   eta-form lower bound, nor above the eta-form upper bound.

Points 2 and 3 use the external reviewer's construction (``review_checks_20261109``):
a Jacobian with log-spaced singular values over four decades, sigma chosen so the
unperturbed kappa is mid-range, and both rank-one and full-rank perturbations.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds

ROOT = Path(__file__).resolve().parents[1]
POPULATION = ROOT / "outputs" / "admissible_population_20261026"
FACTORS = ROOT / "outputs" / "per_node_saturation_20261109" / "factors"


@pytest.fixture(autouse=True)
def _restore_param_bounds() -> object:
    """Undo the global box-floor change these tests need.

    ``set_self_connection_box_floor`` mutates the module-level ``PARAM_BOUNDS``
    and refreshes the raw prior moments, so a test that calls it and does not put
    them back silently changes the prior for every test that runs afterwards in
    the same process. That is what broke
    ``test_log_contrasts.py::test_log_sum_equals_mean_log_gradient_only_when_group_values_agree``
    when this file was added.
    """
    from cmc_inverse.cmc.node_torch import (
        PARAM_BOUNDS,
        refresh_raw_prior_moments,
        set_param_bounds_interval,
    )
    from cmc_inverse.scripts.run_box_floor_probe import _SELF_SLOTS

    saved = {slot: tuple(PARAM_BOUNDS[slot]) for slot in _SELF_SLOTS}
    try:
        yield
    finally:
        for slot, (low, high) in saved.items():
            set_param_bounds_interval(slot, float(low), float(high))
        refresh_raw_prior_moments()


# --------------------------------------------------------------------------- #
# 1. back-compatibility
# --------------------------------------------------------------------------- #


def _surrogate_jd(npz: Path) -> dict[str, object]:
    """A jd whose whitened spectrum and eps match the saved draw exactly.

    ``R64`` factors the unwhitened ``J64`` (``R'R = J'J``) and ``Rdiff`` factors
    ``J32 - J64``, so ``j64 = R64`` and ``j32 = R64 + Rdiff`` give the same
    singular values of ``J W`` and the same ``||(J32 - J64) W||_2``.
    """
    f = np.load(npz)
    return {
        "j64": f["R64"],
        "j32": f["R64"] + f["Rdiff"],
        "theta_raw": f["theta_raw"],
        "n_regions": f["theta_raw"].shape[0],
        "signal_std": float(f["signal_std"]),
        "effective_self_gain": float("nan"),
        "clamped": False,
    }


@pytest.mark.skipif(
    not FACTORS.is_dir() or not POPULATION.is_dir(), reason="population artifacts are gitignored"
)
def test_defaults_reproduce_stored_certificate() -> None:
    from cmc_inverse.scripts.run_admissible_population import certificate_from_jacobians
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(0.1)
    checked = 0
    for npz in sorted(FACTORS.glob("seed_*.npz"))[:5]:
        seed = int(npz.stem.split("_")[1])
        stored = json.loads((POPULATION / "seeds" / f"seed_{seed:05d}.json").read_text())[
            "certificate"
        ]["rows"]
        got = certificate_from_jacobians(_surrogate_jd(npz), 0.05)["rows"]
        for name, row in stored.items():
            for key in (
                "kappa_target_only_bound",
                "kappa_full_prior_bound",
                "kappa_full_prior_as_computed",
                "kappa_lower",
            ):
                assert got[name][key] == pytest.approx(row[key], rel=1e-9, abs=1e-12), (
                    f"seed {seed} {name} {key} changed"
                )
        checked += 1
    assert checked == 5


@pytest.mark.skipif(not FACTORS.is_dir(), reason="factors are gitignored")
def test_eta_form_brackets_the_as_computed_value() -> None:
    from cmc_inverse.scripts.run_admissible_population import certificate_from_jacobians
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(0.1)
    npz = sorted(FACTORS.glob("seed_*.npz"))[0]
    rows = certificate_from_jacobians(_surrogate_jd(npz), 0.05, with_upper=True, eta_form=True)[
        "rows"
    ]
    assert rows, "no estimands returned"
    for name, r in rows.items():
        lo, up = r["full_prior_lower_eta"], r["full_prior_upper_eta"]
        mid = r["kappa_full_prior_as_computed"]
        assert lo <= mid + 1e-12 <= up + 2e-12, f"{name}: {lo} !<= {mid} !<= {up}"
        assert r["target_only_lower_eta"] <= r["target_only_as_computed_eta"] + 1e-12
    # the replaced form is anti-conservative: it sits ABOVE the rigorous lower bound
    assert any(
        r["target_only_raise_eta"] > r["target_only_lower_eta"] + 1e-12 for r in rows.values()
    )


@pytest.mark.skipif(not FACTORS.is_dir(), reason="factors are gitignored")
def test_eps_relative_override_shrinks_the_interval() -> None:
    from cmc_inverse.scripts.run_admissible_population import certificate_from_jacobians
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(0.1)
    jd = _surrogate_jd(sorted(FACTORS.glob("seed_*.npz"))[0])
    wide = certificate_from_jacobians(jd, 0.05, eta_form=True)["rows"]
    tight = certificate_from_jacobians(jd, 0.05, eta_form=True, eps_relative=7.70e-15)["rows"]
    for name in wide:
        w = wide[name]["full_prior_upper_eta"] - wide[name]["full_prior_lower_eta"]
        n = tight[name]["full_prior_upper_eta"] - tight[name]["full_prior_lower_eta"]
        assert n <= w + 1e-15, f"{name}: float64 budget widened the interval"
    # at the float64 budget the target-only bound is pinned at 1 because every
    # estimand keeps prior variance in the unresolvable subspace (Proposition 1)
    assert all(tight[n]["target_only_lower_eta"] > 1.0 - 1e-6 for n in tight)


# --------------------------------------------------------------------------- #
# 2 and 3. the adversarial check
# --------------------------------------------------------------------------- #


def _sloppy(rng: np.random.Generator, m: int, p: int, decades: float) -> np.ndarray:
    u, _ = np.linalg.qr(rng.standard_normal((m, p)))
    v, _ = np.linalg.qr(rng.standard_normal((p, p)))
    return (u * np.logspace(0.0, -decades, p)) @ v.T


def _kappa_target_only(j: np.ndarray, c: np.ndarray, sigma: float) -> float:
    nu = float(c @ c)
    a = j.T @ j / sigma**2 + np.outer(c, c) / nu
    return float(c @ np.linalg.pinv(a, rcond=1e-14) @ c) / nu


def _raise_form(j: np.ndarray, c: np.ndarray, sigma: float, eps: float) -> float:
    _, s, vt = np.linalg.svd(j, full_matrices=False)
    nu = float(c @ c)
    g = sigma**2 / nu * float(np.sum((vt @ c) ** 2 / (s + eps) ** 2))
    return g / (1.0 + g)


def _adversarial_min(
    j: np.ndarray, c: np.ndarray, sigma: float, eps: float, seed: int, n_random: int = 200
) -> float:
    """Smallest true target-only kappa over perturbations of spectral norm eps."""
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    m, p = j.shape
    best = np.inf

    def f(z: np.ndarray) -> float:
        a = z[:m] / np.linalg.norm(z[:m])
        b = z[m:] / np.linalg.norm(z[m:])
        return _kappa_target_only(j + eps * np.outer(a, b), c, sigma)

    for _ in range(6):
        r = minimize(f, rng.standard_normal(m + p), method="L-BFGS-B", options={"maxiter": 300})
        best = min(best, float(r.fun))
    for _ in range(n_random):
        d = rng.standard_normal((m, p))
        d *= eps / np.linalg.norm(d, 2)
        best = min(best, _kappa_target_only(j + d, c, sigma))
    return float(best)


def test_raise_form_is_violated_and_eta_form_is_not() -> None:
    m, p = 30, 6
    violations = 0
    worst = np.inf
    n = 0
    for seed in range(12):
        rng = np.random.default_rng(500 + seed)
        j = _sloppy(rng, m, p, decades=4.0)
        c = rng.standard_normal(p)
        eps = 10.0 ** rng.uniform(-4.0, -2.0)
        sigma = next(
            (s for s in np.logspace(-6, 0, 200) if 0.2 < _kappa_target_only(j, c, sigma=s) < 0.6),
            1.0,
        )

        _, s, vt = np.linalg.svd(j, full_matrices=False)
        nu = float(c @ c)
        b = eta_bounds(vt @ c, s, sigma, eps, nu)
        true_min = _adversarial_min(j, c, sigma, eps, seed)

        # the eta-form is a bound: never violated
        assert true_min >= b["target_only_lower"] - 1e-9, (
            f"seed {seed}: rigorous lower bound violated, {true_min} < {b['target_only_lower']}"
        )
        assert true_min <= b["target_only_upper"] + 1e-9

        n += 1
        raise_b = _raise_form(j, c, sigma, eps)
        if true_min < raise_b - 1e-9:
            violations += 1
            worst = min(worst, true_min / raise_b)

    # the replaced form IS violated, which is why it was replaced
    assert violations > 0, (
        "the raise form was not violated in any of these problems; the reviewer's "
        "check found 48 of 60, so this test has lost its construction"
    )
    assert worst < 1.0
