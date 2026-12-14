"""Tests for moving the parameter box floor.

``set_param_bounds_interval`` changes the raw-physical map itself, so the risk it
carries is not a wrong number but a *stale* one: several modules bind the derived
bound tensors by name at import, and a rebind instead of an in-place update would
leave them describing the old box while the node used the new one. That is the
defect class ``refresh_raw_prior_moments`` was written to fix, and it is what
these tests are mostly about.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import cmc_inverse.cmc.node_torch as node_torch
from cmc_inverse.cmc.node_torch import (
    N_PARAMS,
    PARAM_BOUNDS,
    constrain_params,
    raw_value_of_physical,
    refresh_raw_prior_moments,
    set_param_bounds_interval,
)
from cmc_inverse.evaluation import prior_collapse
from cmc_inverse.scripts.run_box_floor_probe import (
    _PUBLISHED_FLOOR,
    _SELF_SLOTS,
    main,
    set_self_connection_box_floor,
)

_SLOT = 13  # s0


@pytest.fixture
def restore_bounds():
    original = {slot: PARAM_BOUNDS[slot] for slot in _SELF_SLOTS}
    yield
    for slot, (low, high) in original.items():
        set_param_bounds_interval(slot, float(low), float(high))
    refresh_raw_prior_moments()


def test_setter_updates_the_derived_tensors_in_place(restore_bounds) -> None:
    """A rebind would leave module-scope importers holding the old box."""

    before = float(prior_collapse._PARAM_RANGE[_SLOT])

    set_param_bounds_interval(_SLOT, 0.5, 100.0)

    assert PARAM_BOUNDS[_SLOT] == (0.5, 100.0)
    assert float(node_torch._PARAM_LOW[_SLOT]) == 0.5
    assert float(node_torch._PARAM_HIGH[_SLOT]) == 100.0
    assert float(node_torch._PARAM_RANGE[_SLOT]) == pytest.approx(99.5)
    # The holder that imported the tensor at module scope must track the change.
    assert float(prior_collapse._PARAM_RANGE[_SLOT]) == pytest.approx(99.5)
    assert float(prior_collapse._PARAM_RANGE[_SLOT]) != before


def test_setter_leaves_every_other_slot_alone(restore_bounds) -> None:
    others = [i for i in range(N_PARAMS) if i != _SLOT]
    before = node_torch._PARAM_RANGE.clone()

    set_param_bounds_interval(_SLOT, 0.5, 100.0)

    np.testing.assert_allclose(
        node_torch._PARAM_RANGE[others].numpy(), before[others].numpy(), rtol=0.0
    )


@pytest.mark.parametrize(
    "index,low,high",
    [
        (-1, 1.0, 2.0),
        (N_PARAMS, 1.0, 2.0),
        (_SLOT, 5.0, 5.0),  # zero width
        (_SLOT, 5.0, 1.0),  # inverted
        (_SLOT, float("nan"), 100.0),
        (_SLOT, 1.0, float("inf")),
    ],
)
def test_setter_rejects_invalid_intervals(index, low, high) -> None:
    with pytest.raises(ValueError):
        set_param_bounds_interval(index, low, high)


def test_published_floor_clamps_the_anchor_and_a_lower_one_does_not(restore_bounds) -> None:
    """The whole premise of the probe, as a round trip."""

    anchor = 1.6875

    set_param_bounds_interval(_SLOT, _PUBLISHED_FLOOR, 100.0)
    raw_clamped = raw_value_of_physical(_SLOT, anchor)
    decoded_clamped = float(constrain_params(torch.full((1, N_PARAMS), raw_clamped))[0, _SLOT])
    assert decoded_clamped == pytest.approx(5.0095, abs=1e-3)
    assert decoded_clamped != pytest.approx(anchor, rel=1e-3)

    set_param_bounds_interval(_SLOT, 0.5, 100.0)
    raw_free = raw_value_of_physical(_SLOT, anchor)
    decoded_free = float(constrain_params(torch.full((1, N_PARAMS), raw_free))[0, _SLOT])
    assert decoded_free == pytest.approx(anchor, rel=1e-6)
    assert raw_free > raw_clamped  # off the clamp, back inside the sigmoid


def test_set_self_connection_box_floor_moves_all_six_and_keeps_the_ceiling(
    restore_bounds,
) -> None:
    ceilings = [PARAM_BOUNDS[slot][1] for slot in _SELF_SLOTS]

    set_self_connection_box_floor(0.25)

    for slot, ceiling in zip(_SELF_SLOTS, ceilings):
        assert PARAM_BOUNDS[slot] == (0.25, ceiling)
    # Cross gains share the (5.0, 100.0) box but must not move with the self ones.
    assert PARAM_BOUNDS[4] == (5.0, 100.0)


def test_set_self_connection_box_floor_refreshes_the_raw_prior(restore_bounds) -> None:
    """Moving the box moves the raw prior mean; a stale one is a 167-sigma bug."""

    before = node_torch.THETA_PRIOR_MEAN[_SLOT].clone()

    set_self_connection_box_floor(0.25)

    assert not torch.allclose(node_torch.THETA_PRIOR_MEAN[_SLOT], before)


def test_main_restores_the_box_even_when_a_probe_raises(monkeypatch, tmp_path) -> None:
    """The floor is global state. A failed run must not leave it moved."""

    original = {slot: PARAM_BOUNDS[slot] for slot in _SELF_SLOTS}

    def _boom(*_args, **_kwargs):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(
        "cmc_inverse.scripts.run_selfconn_interior_probe.probe_one_self_gain", _boom
    )

    with pytest.raises(RuntimeError, match="probe failed"):
        main(
            [
                "--certificate",
                str(tmp_path / "c.json"),
                "--matched-leadfield",
                str(tmp_path),
                "--jacobian-manifest",
                str(tmp_path / "m.json"),
                "--floors",
                "0.5",
                "--out",
                str(tmp_path / "out"),
            ]
        )

    for slot, bounds in original.items():
        assert PARAM_BOUNDS[slot] == bounds
    assert float(prior_collapse._PARAM_RANGE[_SLOT]) == pytest.approx(bounds[1] - bounds[0])


def test_probe_records_representability_per_floor(monkeypatch, tmp_path) -> None:
    """The artefact must say, per floor, whether the anchor actually fits."""

    def _fake_probe(*, args, self_gain):
        # Honest about the box: the baseline guard exists to catch a floor that
        # does not actually clamp, so the stub must not fake its way past it.
        floor = float(PARAM_BOUNDS[_SLOT][0])
        clamped = float(self_gain) < floor
        return {
            "requested_self_gain": float(self_gain),
            "effective_self_gain": max(float(self_gain), floor),
            "clamped": clamped,
            "observable_signal_std": 1.0,
            "log_metric_jacobian_self": 1.0,
            "n_identified_A_log": 3,
            "rows": [
                {
                    "estimand": "log_self_inhibition_ratio",
                    "is_ei_estimand": True,
                    "A_rho_log": 0.5,
                    "kappa_target": 1.0,
                },
            ],
        }

    monkeypatch.setattr(
        "cmc_inverse.scripts.run_selfconn_interior_probe.probe_one_self_gain", _fake_probe
    )
    out = tmp_path / "out"
    main(
        [
            "--certificate",
            str(tmp_path / "c.json"),
            "--matched-leadfield",
            str(tmp_path),
            "--jacobian-manifest",
            str(tmp_path / "m.json"),
            "--floors",
            "5.0,0.5",
            "--out",
            str(out),
        ]
    )

    payload = json.loads((out / "box_floor_probe.json").read_text(encoding="utf-8"))
    floors = {p["box_floor"]: p for p in payload["points"] if p.get("arm") == "sweep"}
    assert floors[5.0]["representable_at_this_floor"] is False
    assert floors[0.5]["representable_at_this_floor"] is True
    assert payload["meta"]["self_slots"] == list(_SELF_SLOTS)
    # The control arm exists and holds the physical gain, not the floor, fixed.
    control = [p for p in payload["points"] if p.get("arm") == "control_metric_only"]
    assert len(control) == 1
    assert control[0]["box_floor"] == 0.5
