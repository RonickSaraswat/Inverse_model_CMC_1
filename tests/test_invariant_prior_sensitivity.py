"""Tests for the invariant redo of the prior-sensitivity sweep.

The scientific question the script answers -- whether the estimand ordering is a
property of the likelihood geometry or of ``node_torch``'s ``std_floor`` -- is
settled by artefacts, not here. What is tested here is that the machinery cannot
quietly stop being correct: that the pinned/drawn split and the matched width are
read from the sampling declaration rather than written down, that the guard
against straddling contrasts actually fires, and that the attribution the script
claims for ``rho`` (subspace rotation, not target rotation) is a real property of
the construction rather than an assertion in a docstring.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cmc_inverse.cmc.node_torch import N_PARAMS, PARAM_SAMPLING, THETA_PRIOR_STD
from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
from cmc_inverse.evaluation.spectral_kappa import invariant_rows
from cmc_inverse.scripts.run_invariant_prior_sensitivity import (
    contrast_blocks_are_separable,
    main,
    matched_gain_std,
)
from cmc_inverse.scripts.run_prior_sensitivity_certificate import (
    pinned_parameter_slots,
    prior_precision_with_gain_std,
)

_STD_FLOOR = 0.05


def test_matched_gain_std_is_read_from_the_prior_not_written_down() -> None:
    """It must be the widest *drawn* parameter's raw SD, excluding pinned slots."""

    std = np.asarray(THETA_PRIOR_STD, dtype=np.float64)
    pinned = set(pinned_parameter_slots())
    drawn = [i for i in range(std.size) if i not in pinned]

    matched = matched_gain_std()

    assert matched == pytest.approx(float(np.max(std[drawn])), rel=1e-12)
    # Every pinned slot sits at the floor, so the matched width must exceed it.
    assert matched > _STD_FLOOR
    np.testing.assert_allclose(std[sorted(pinned)], _STD_FLOOR, rtol=1e-6)


def test_no_estimand_straddles_the_pinned_and_drawn_blocks() -> None:
    """The attribution of every rho change to the subspace depends on this.

    If an estimand ever gains support in both blocks, a uniform reweighting of
    the pinned slots rotates its whitened direction and the script must refuse to
    run rather than report an unattributable number.
    """

    n_regions = 3
    theta_raw = np.zeros((n_regions, N_PARAMS), dtype=np.float64)
    contrasts = {nm: f.raw_gradient(theta_raw) for nm, f in EI_ESTIMANDS.items()}

    blocks = contrast_blocks_are_separable(contrasts, n_regions=n_regions)

    assert set(blocks) == set(EI_ESTIMANDS)
    assert "straddles" not in blocks.values()
    assert blocks["log_gain_ratio"] == "drawn"
    assert blocks["log_self_inhibition_ratio"] == "pinned"
    assert blocks["log_coupling_ratio_effect_grouped"] == "pinned"


def test_straddling_contrast_is_detected() -> None:
    """The guard is real, not decorative."""

    n_regions = 2
    pinned = pinned_parameter_slots()
    drawn = [i for i in range(N_PARAMS) if i not in pinned]

    c = np.zeros(n_regions * N_PARAMS, dtype=np.float64)
    c[drawn[0]] = 1.0
    c[pinned[0]] = 1.0

    blocks = contrast_blocks_are_separable({"mixed": c}, n_regions=n_regions)

    assert blocks["mixed"] == "straddles"


def test_main_refuses_to_run_on_a_straddling_estimand(monkeypatch, tmp_path) -> None:
    """A straddling estimand must abort the sweep, not be silently reported."""

    n_regions = 2
    rng = np.random.default_rng(20260815)
    jac = rng.standard_normal((40, n_regions * N_PARAMS))
    theta_raw = np.zeros((n_regions, N_PARAMS), dtype=np.float64)

    monkeypatch.setattr(
        "cmc_inverse.evaluation.jacobian_cache.load_cached_jacobian",
        lambda *a, **k: (jac, 1.0, theta_raw, n_regions),
    )

    class _Stage0:
        is_ei_estimand = True

    class _Straddler:
        stage0 = _Stage0()

        def raw_gradient(self, _theta: np.ndarray) -> np.ndarray:
            c = np.zeros(n_regions * N_PARAMS, dtype=np.float64)
            c[0] = 1.0  # tau_e, drawn
            c[pinned_parameter_slots()[0]] = 1.0  # a pinned gain
            return c

    monkeypatch.setattr(
        "cmc_inverse.evaluation.log_contrasts.EI_ESTIMANDS",
        {"straddler": _Straddler()},
    )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"jacobian_cache_key": "unused"}), encoding="utf-8")

    with pytest.raises(SystemExit, match="straddle"):
        main(["--manifest", str(manifest), "--out", str(tmp_path / "out")])


def test_uniform_pinned_reweighting_does_not_rotate_a_pinned_contrast() -> None:
    """The claim that licenses the script's attribution of rho to the subspace.

    A contrast supported entirely on the pinned block has every entry of
    ``c~ = W' c`` scaled by the same factor when the pinned slots are reweighted
    uniformly, so its whitened *direction* is fixed and rho is scale-free along
    it. Any rho change is therefore the identified subspace moving.
    """

    n_regions = 2
    theta_raw = np.zeros((n_regions, N_PARAMS), dtype=np.float64)

    for name in ("log_self_inhibition_ratio", "log_coupling_ratio_pyramidal", "log_gain_ratio"):
        c = EI_ESTIMANDS[name].raw_gradient(theta_raw)
        directions = []
        for gain_std in (_STD_FLOOR, 0.5, 5.0):
            prior = prior_precision_with_gain_std(n_regions=n_regions, gain_std=gain_std)
            c_w = c / np.sqrt(prior)
            directions.append(c_w / np.linalg.norm(c_w))
        for other in directions[1:]:
            assert abs(abs(float(directions[0] @ other)) - 1.0) < 1e-14


def test_sweep_matches_invariant_rows_called_directly(monkeypatch, tmp_path) -> None:
    """End to end: the JSON the script writes is what ``invariant_rows`` returns.

    Guards against the sweep quietly diverging from the single invariant entry
    point the superseded script's banner points every new analysis at.
    """

    n_regions = 2
    rng = np.random.default_rng(11)
    jac = rng.standard_normal((60, n_regions * N_PARAMS))
    theta_raw = np.zeros((n_regions, N_PARAMS), dtype=np.float64)
    sigma = 1.0 / 40.0

    monkeypatch.setattr(
        "cmc_inverse.evaluation.jacobian_cache.load_cached_jacobian",
        lambda *a, **k: (jac, 1.0, theta_raw, n_regions),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"jacobian_cache_key": "unused"}), encoding="utf-8")
    out = tmp_path / "out"

    assert (
        main(
            [
                "--manifest",
                str(manifest),
                "--out",
                str(out),
                "--gain-std",
                "0.05,0.5",
                "--log-gain-std",
                "0.1",
            ]
        )
        == 0
    )

    payload = json.loads((out / "invariant_prior_sensitivity.json").read_text(encoding="utf-8"))
    assert set(payload["regimes"]) == {"raw_std_0.05", "raw_std_0.5", "log_std_0.1"}
    assert payload["meta"]["std_floor_under_test"] == _STD_FLOOR
    assert payload["meta"]["pinned_parameter_slots"] == pinned_parameter_slots()

    contrasts = {nm: f.raw_gradient(theta_raw) for nm, f in EI_ESTIMANDS.items()}
    for label, gain_std in (("raw_std_0.05", 0.05), ("raw_std_0.5", 0.5)):
        expected = invariant_rows(
            jac,
            prior_precision_diag=prior_precision_with_gain_std(
                n_regions=n_regions, gain_std=gain_std
            ),
            sigma=sigma,
            contrasts=contrasts,
        )
        got = payload["regimes"][label]
        assert got["identified_dimension"] == expected["identified_dimension"]
        for nm, row in expected["estimands"].items():  # type: ignore[union-attr]
            assert got["estimands"][nm]["rho_invariant"] == pytest.approx(
                row["rho_invariant"], rel=1e-12
            )
            assert got["estimands"][nm]["kappa_lower_bound"] == pytest.approx(
                row["kappa_lower_bound"], rel=1e-12
            )


def test_every_estimand_carries_its_ei_flag_and_support_block(monkeypatch, tmp_path) -> None:
    """The rho table must be readable without conflating E/I estimands with the
    demoted tau diagnostics -- the slip that put four estimands in a headline
    that only two of them belong to."""

    n_regions = 2
    rng = np.random.default_rng(7)
    jac = rng.standard_normal((60, n_regions * N_PARAMS))
    theta_raw = np.zeros((n_regions, N_PARAMS), dtype=np.float64)

    monkeypatch.setattr(
        "cmc_inverse.evaluation.jacobian_cache.load_cached_jacobian",
        lambda *a, **k: (jac, 1.0, theta_raw, n_regions),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"jacobian_cache_key": "unused"}), encoding="utf-8")
    out = tmp_path / "out"
    main(
        [
            "--manifest",
            str(manifest),
            "--out",
            str(out),
            "--gain-std",
            "0.05",
            "--log-gain-std",
            "0.1",
        ]
    )

    payload = json.loads((out / "invariant_prior_sensitivity.json").read_text(encoding="utf-8"))
    rows = payload["regimes"]["raw_std_0.05"]["estimands"]

    for nm, func in EI_ESTIMANDS.items():
        assert rows[nm]["is_ei_estimand"] is bool(func.stage0.is_ei_estimand)
        assert rows[nm]["support_block"] in {"pinned", "drawn"}
    assert rows["log_tau_ratio"]["is_ei_estimand"] is False
    assert rows["log_tau_common_mode"]["is_ei_estimand"] is False
    assert sum(1 for nm in rows if rows[nm]["is_ei_estimand"]) == 6


def test_pinned_declaration_drives_the_split(monkeypatch) -> None:
    """Widening PARAM_SAMPLING must change what the sweep treats as pinned."""

    original = list(PARAM_SAMPLING)
    try:
        PARAM_SAMPLING[4] = (30.0, 40.0)  # g0 now drawn
        assert 4 not in pinned_parameter_slots()

        n_regions = 1
        c = np.zeros(N_PARAMS, dtype=np.float64)
        c[4] = 1.0
        assert contrast_blocks_are_separable({"g0_only": c}, n_regions=n_regions) == {
            "g0_only": "drawn"
        }
    finally:
        PARAM_SAMPLING[:] = original
    assert 4 in pinned_parameter_slots()
