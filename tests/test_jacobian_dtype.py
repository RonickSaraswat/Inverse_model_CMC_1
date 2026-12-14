"""float64 must be genuinely float64, and must not collide with the float32 cache.

Two failure modes, both silent, both worse than not offering the option at all:

1. **False precision.** One surviving ``.float()`` anywhere inside the
   differentiated closure truncates the tangent to float32 while the returned
   tensor is still typed float64. Nothing raises; the numbers just carry seven
   digits and claim sixteen. The test for this is that the float64 Jacobian is
   *not* exactly representable in float32 -- if it were, the precision never
   arrived.
2. **Cache collision.** ``build_cache_key`` did not cover arithmetic precision,
   so a float64 run would land on the same key as the float32 entry and
   overwrite the Jacobian every published number rests on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from cmc_inverse.evaluation.fisher_information import compute_fim
from cmc_inverse.evaluation.jacobian_cache import build_cache_key
from cmc_inverse.inverse.model import InverseModel
from cmc_inverse.training.simulate import simulate_batch
from cmc_inverse.utils.config import load_config, make_simulation_config

_GEOMETRY = {
    "lead_field_sha256": "a" * 64,
    "lead_field_shape": [16, 8],
    "lead_field_scale_convention": "unit",
    "lead_field_scale_value": 1.0,
    "channel_ordering_sha256": "b" * 64,
    "reference_operator_sha256": "c" * 64,
    "reference_mode": "average",
    "label_set_name": "test",
    "source_vertices": [1, 2, 3],
    "geometry_provenance": "synthetic",
}


def _key(**overrides: object) -> str:
    kwargs: dict[str, object] = {
        "config": Path("cmc_inverse/configs/small_synthetic.yaml"),
        "seed": 11,
        "n_steps": 24,
        "band": (1.0, 45.0),
        "observable": "csd",
        "n_params_per_node": 19,
        "param_bounds": [(0.0, 1.0)],
        "background_drive": 0.5,
        "background_drive_pop": 0,
        "default_gains": np.ones(19),
        "geometry": _GEOMETRY,
    }
    kwargs.update(overrides)
    key, _ = build_cache_key(**kwargs)  # type: ignore[arg-type]
    return key


def test_float32_cache_key_is_unchanged_by_the_new_dtype_field() -> None:
    """Every existing artifact must keep its key, including f6ea7f2a9a63eb4c."""

    assert _key() == _key(compute_dtype="float32")


def test_float64_gets_a_different_cache_key() -> None:
    """Otherwise a float64 run silently overwrites the float32 Jacobian."""

    assert _key(compute_dtype="float64") != _key()


def test_float32_payload_omits_the_dtype_field() -> None:
    _, payload = build_cache_key(
        config=Path("cmc_inverse/configs/small_synthetic.yaml"),
        seed=11,
        n_steps=24,
        band=(1.0, 45.0),
        observable="csd",
        n_params_per_node=19,
        param_bounds=[(0.0, 1.0)],
        background_drive=0.5,
        background_drive_pop=0,
        default_gains=np.ones(19),
        geometry=_GEOMETRY,
    )
    assert "compute_dtype" not in payload


def _small_model() -> tuple[InverseModel, object]:
    cfg = load_config("cmc_inverse/configs/small_synthetic.yaml")
    sim_cfg = make_simulation_config(cfg)
    sim_cfg.n_steps = min(int(sim_cfg.n_steps), 24)
    rng = np.random.default_rng(123)
    torch.manual_seed(123)
    sample = simulate_batch(sim_cfg, n_samples=1, rng=rng)[0]
    model = InverseModel.from_config(
        cfg, lead_field=sample.lead_field, n_sim_steps=sim_cfg.n_steps, dt=sim_cfg.dt
    )
    return model, sample


def _theta_jacobian(dtype: torch.dtype) -> np.ndarray:
    model, sample = _small_model()
    model.eval()
    model.simulator.to(dtype)
    model.forward_model.to(dtype)
    fs = 1000.0 / float(model.simulator.dt)
    result = compute_fim(
        model,
        sample,
        wrt="theta",
        observable="csd",
        n_steps=24,
        band=(1.0, 45.0),
        fs=fs,
        return_jacobian=True,
        dtype=dtype,
    )
    assert isinstance(result, tuple)
    return np.asarray(result[1].detach().cpu().numpy(), dtype=np.float64)


def test_float64_jacobian_is_not_secretly_float32() -> None:
    """The anti-false-precision test.

    A float32 Jacobian is exactly representable in float32 by construction. A
    genuine float64 one is not. If this assertion ever flips, a ``.float()``
    has crept back onto the differentiated path and every digit past the
    seventh is fiction.
    """

    j32 = _theta_jacobian(torch.float32)
    j64 = _theta_jacobian(torch.float64)

    assert np.array_equal(j32, j32.astype(np.float32).astype(np.float64))
    assert not np.array_equal(j64, j64.astype(np.float32).astype(np.float64))


def test_the_two_precisions_agree_to_float32_roundoff() -> None:
    """Same object, different arithmetic: they must agree to ~1e-7 relative."""

    j32 = _theta_jacobian(torch.float32)
    j64 = _theta_jacobian(torch.float64)
    scale = max(float(np.max(np.abs(j64))), 1e-300)
    assert float(np.max(np.abs(j32 - j64))) / scale < 1e-5


def test_float64_is_refused_on_the_paths_that_still_hard_cast() -> None:
    """Explicit refusal beats a float64-typed tensor with float32 precision."""

    model, sample = _small_model()
    with pytest.raises(ValueError, match="only supported for wrt='theta'"):
        compute_fim(
            model,
            sample,
            wrt="g_ff_g_fb",
            observable="csd",
            n_steps=24,
            dtype=torch.float64,
        )
