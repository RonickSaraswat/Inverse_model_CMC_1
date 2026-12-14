"""The cache key must change when any geometry-defining input changes.

The failure this guards against is specific and silent: a matched-BEM Jacobian
and a random-lead-field Jacobian have identical shape, so reusing a stale cache
entry produces a plausible, wrong Fisher matrix with no error anywhere.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from cmc_inverse.evaluation.jacobian_cache import (
    build_cache_key,
    lead_field_hash,
    load_cached_jacobian,
    save_cached_jacobian,
)


def _geometry() -> dict[str, object]:
    lead = np.arange(48, dtype=np.float64).reshape(16, 3)
    return {
        "lead_field_sha256": lead_field_hash(lead),
        "lead_field_shape": [16, 3],
        "lead_field_scale_convention": "frobenius_matched_to_random_sample",
        "lead_field_scale_value": 1.234,
        "channel_ordering_sha256": "a" * 64,
        "reference_operator_sha256": "b" * 64,
        "reference_mode": "pool_average_then_subset",
        "label_set_name": "primary_lobar",
        "source_vertices": [{"label": "superiorfrontal-lh", "vertex": 11, "hemi": "lh"}],
        "geometry_provenance": "matched_bem",
    }


def _key(tmp_path: Path, **overrides) -> str:
    config = tmp_path / "config.yaml"
    if not config.exists():
        config.write_text("simulation:\n  n_regions: 8\n")
    kwargs: dict[str, object] = {
        "config": config,
        "seed": 11,
        "n_steps": 1000,
        "band": (1.0, 45.0),
        "observable": "csd",
        "n_params_per_node": 19,
        "param_bounds": [(0.0, 1.0), (2.0, 3.0)],
        "background_drive": 0.5,
        "background_drive_pop": 2,
        "default_gains": np.full(15, 33.75),
        "geometry": _geometry(),
    }
    kwargs.update(overrides)
    key, _ = build_cache_key(**kwargs)  # type: ignore[arg-type]
    return key


def test_key_is_deterministic(tmp_path: Path) -> None:
    assert _key(tmp_path) == _key(tmp_path)


def test_key_is_16_hex_chars(tmp_path: Path) -> None:
    key = _key(tmp_path)
    assert len(key) == 16
    assert all(c in "0123456789abcdef" for c in key)


@pytest.mark.parametrize(
    "field",
    [
        "lead_field_sha256",
        "lead_field_shape",
        "lead_field_scale_convention",
        "lead_field_scale_value",
        "channel_ordering_sha256",
        "reference_operator_sha256",
        "reference_mode",
        "label_set_name",
        "source_vertices",
        "geometry_provenance",
    ],
)
def test_key_changes_when_any_geometry_input_changes(tmp_path: Path, field: str) -> None:
    base = _key(tmp_path)
    geometry = copy.deepcopy(_geometry())
    value = geometry[field]
    if isinstance(value, str):
        geometry[field] = value + "_changed"
    elif isinstance(value, float):
        geometry[field] = value * 2.0
    elif isinstance(value, list):
        geometry[field] = value + [{"changed": True}]
    else:  # pragma: no cover - defensive
        raise AssertionError(f"unhandled type for {field}")
    assert _key(tmp_path, geometry=geometry) != base, f"{field} did not affect the key"


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 12),
        ("n_steps", 160),
        ("band", (1.0, 100.0)),
        ("observable", "psd"),
        ("n_params_per_node", 13),
        ("background_drive", 0.0),
        ("background_drive_pop", 0),
    ],
)
def test_key_changes_when_any_operating_point_input_changes(
    tmp_path: Path, field: str, value: object
) -> None:
    assert _key(tmp_path, **{field: value}) != _key(tmp_path)


def test_key_changes_when_self_gain_changes(tmp_path: Path) -> None:
    """The exact re-anchoring this project performs must invalidate the cache."""

    canonical = np.full(15, 33.75)
    reanchored = canonical.copy()
    reanchored[9:] = 1.6875
    assert _key(tmp_path, default_gains=reanchored) != _key(tmp_path, default_gains=canonical)


def test_key_changes_when_config_contents_change(tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("a: 1\n")
    first = _key(tmp_path, config=config)
    config.write_text("a: 2\n")
    assert _key(tmp_path, config=config) != first


def test_incomplete_geometry_is_rejected(tmp_path: Path) -> None:
    geometry = _geometry()
    del geometry["lead_field_sha256"]
    with pytest.raises(ValueError, match="incomplete"):
        _key(tmp_path, geometry=geometry)


def test_lead_field_hash_detects_a_small_perturbation() -> None:
    lead = np.arange(48, dtype=np.float64).reshape(16, 3)
    perturbed = lead.copy()
    perturbed[3, 1] += 1e-9
    assert lead_field_hash(lead) != lead_field_hash(perturbed)


def test_lead_field_hash_is_invariant_to_writeable_flags() -> None:
    lead = np.arange(48, dtype=np.float64).reshape(16, 3)
    view = lead[::1]
    assert lead_field_hash(lead) == lead_field_hash(view)


def test_roundtrip_save_and_load(tmp_path: Path) -> None:
    jac = np.random.default_rng(0).normal(size=(40, 12))
    theta = np.arange(12, dtype=np.float64)
    save_cached_jacobian(
        tmp_path,
        "abc123",
        {"note": "test"},
        jacobian=jac,
        signal_std=2.5,
        theta_raw=theta,
        n_regions=8,
    )
    loaded = load_cached_jacobian(tmp_path, "abc123")
    assert loaded is not None
    got_jac, got_std, got_theta, got_regions = loaded
    assert np.allclose(got_jac, jac)
    assert got_std == pytest.approx(2.5)
    assert np.allclose(got_theta, theta)
    assert got_regions == 8


def test_load_missing_key_returns_none(tmp_path: Path) -> None:
    assert load_cached_jacobian(tmp_path, "does_not_exist") is None


def test_legacy_random_lead_field_key_cannot_collide(tmp_path: Path) -> None:
    """The historical key 35176678edc0343e must not be reachable from this builder.

    That entry was built at background_drive 0.0 on a random lead field with no
    geometry description at all. It is preserved as historical context; a matched
    run must never load it.
    """

    assert _key(tmp_path) != "35176678edc0343e"
    assert _key(tmp_path, background_drive=0.0) != "35176678edc0343e"
