"""Geometry-aware Jacobian cache keys.

The existing key in ``run_whitened_certificate.py`` covers the config hash, seed,
n_steps, band, observable, parameter bounds, background drive and the self-gain
vector -- verified by reading a saved payload. It does **not** cover the lead
field, because no lead field ever varied: every run used the same random operator
from ``simulate_batch``.

Matched-geometry work breaks that assumption. A Jacobian built on the fsaverage
BEM operator at 16 certified HBN electrodes must never collide with one built on
a random 16-channel operator, and the two are the same shape, so a shape check
cannot separate them. Every geometry-defining input therefore enters the key:

* the numeric hash of the referenced lead field actually handed to the model,
* the channel ordering hash and the reference-operator hash from the certificate,
* the source-label set name and the representative vertex/orientation mapping,
* the lead-field scaling convention and its numeric scalar.

``operating_point`` carries the drive and self-gain explicitly rather than
relying on the module-level globals being read at the right moment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.utils.config import resolve_config_path


def lead_field_hash(lead_field: NDArray[np.floating], *, decimals: int = 12) -> str:
    arr = np.ascontiguousarray(np.round(np.asarray(lead_field, dtype=np.float64), decimals))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def build_cache_key(
    *,
    config: Path,
    seed: int,
    n_steps: int,
    band: tuple[float, float],
    observable: str,
    n_params_per_node: int,
    param_bounds: Any,
    background_drive: float,
    background_drive_pop: int,
    default_gains: NDArray[np.floating],
    geometry: Mapping[str, Any],
    compute_dtype: str = "float32",
) -> tuple[str, dict[str, Any]]:
    """Return ``(key, payload)``; the key is the first 16 hex chars of the hash.

    ``geometry`` must describe the forward operator completely. A missing entry
    is a correctness bug, not a convenience, so the required keys are checked.

    ``compute_dtype`` is the arithmetic precision the Jacobian was computed in.
    It belongs in the key: the same geometry differentiated in float32 and in
    float64 gives materially different small singular values, and without it a
    float64 run would silently **overwrite** the float32 cache entry that every
    published number rests on. It is omitted from the payload when it is the
    historical default, so the existing float32 keys -- including the matched
    anchor ``f6ea7f2a9a63eb4c`` -- are unchanged. That asymmetry is deliberate
    and is the only way to add the field without invalidating every artefact.
    """

    required = {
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
    }
    missing = required - set(geometry)
    if missing:
        raise ValueError(
            f"geometry description is incomplete; missing {sorted(missing)}. "
            "Every geometry-defining input must enter the cache key or a matched "
            "Jacobian can silently collide with a random-lead-field one."
        )

    payload: dict[str, Any] = {
        "config_sha256": hashlib.sha256(resolve_config_path(config).read_bytes()).hexdigest(),
        "config_path": str(config),
        "seed": int(seed),
        "n_steps": int(n_steps),
        "band": [float(band[0]), float(band[1])],
        "observable": observable,
        "n_params_per_node": int(n_params_per_node),
        "param_bounds": [list(map(float, b)) for b in param_bounds],
        "operating_point": {
            "background_drive": float(background_drive),
            "background_drive_pop": int(background_drive_pop),
            "default_gains": np.asarray(default_gains, dtype=np.float64).tolist(),
        },
        "geometry": dict(geometry),
    }
    if compute_dtype != "float32":
        payload["compute_dtype"] = compute_dtype
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16], payload


def load_cached_jacobian(
    cache_dir: Path, key: str
) -> tuple[NDArray[np.float64], float, NDArray[np.float64], int] | None:
    path = Path(cache_dir) / f"jacobian_{key}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        return (
            data["jacobian"].astype(np.float64),
            float(data["signal_std"]),
            data["theta_raw"].astype(np.float64),
            int(data["n_regions"]),
        )


def save_cached_jacobian(
    cache_dir: Path,
    key: str,
    payload: Mapping[str, Any],
    *,
    jacobian: NDArray[np.float64],
    signal_std: float,
    theta_raw: NDArray[np.float64],
    n_regions: int,
) -> Path:
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"jacobian_{key}.npz"
    np.savez_compressed(
        path,
        jacobian=jacobian,
        signal_std=np.asarray(signal_std),
        theta_raw=theta_raw,
        n_regions=np.asarray(n_regions),
    )
    (directory / f"jacobian_{key}.json").write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path
