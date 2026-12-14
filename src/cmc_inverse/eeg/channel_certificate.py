"""Channel- and reference-preserving sensor space, with a machine-readable certificate.

Why this module exists
----------------------
``run_hbn_noise_anchor.py`` selected empirical channels with
``np.linspace(0, C - 1, n_ch).astype(int)`` -- integer indices into a 129-channel
EGI HydroCel montage -- while the simulated observable lived on an unrelated
16-channel random lead field. Nothing in the pipeline compared the two sensor
spaces, so every "whitened" Fisher matrix in ``outputs/`` combined a
noise covariance estimated at one set of scalp locations with a Jacobian computed
at another. The failure was silent because both sides were 16-dimensional.

The fix is not a better selection rule. It is making the sensor space an explicit,
hashed object that both sides must present before any computation runs, so a
mismatch is a loud failure rather than a plausible number.

The sensor space
----------------
``ChannelSpace`` records the full ordered pool, the selected subset *by name*, the
3-D positions and their coordinate frame, every exclusion with a reason, and the
reference convention. Two hashes make it checkable:

* ``ordering_sha256`` covers the pool names, the selected names, the selected
  positions and the coordinate frame -- everything that defines *which* scalp
  locations are measured and in what order;
* ``reference_operator_sha256`` covers the numeric reference matrix itself.

Reference convention
--------------------
The HBN recordings drop ``Cz`` and then apply a common average reference over the
remaining 128 channels. Matching that on the model side requires referencing over
the same full pool and only then subsetting -- option B of the design note. As a
matrix, with ``n`` the pool size and ``S`` the ``[k, n]`` selection,

    R = S (I_n - 1 1' / n)      shape [k, n]

Referencing *after* subsetting (option A) is a different operator: ``S`` and the
centring do not commute, and ``R 1 = 0`` is the property that would be lost. Both
are implemented as one function so the two sides cannot diverge; only option B is
used, and ``reference_mode`` records that choice in the certificate.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray


class CertificateMismatch(RuntimeError):
    """Raised when a sensor space does not match its certificate.

    This is a hard gate, never a warning. Downstream scripts must not proceed.
    """


# --------------------------------------------------------------------------- #
# deterministic electrode selection
# --------------------------------------------------------------------------- #


def farthest_point_indices(
    positions: NDArray[np.floating],
    n_select: int,
) -> list[int]:
    """Greedy farthest-point sampling over 3-D electrode positions.

    Deterministic and independent of the pool's storage order: the seed is the
    electrode nearest the pool centroid, which is a geometric property, not an
    index. That matters because the whole point of this module is that a result
    must not depend on where a channel happens to sit in a file.

    Ties are broken by the lowest index, which is only reachable for exactly
    co-located electrodes.
    """

    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must be [n, 3], got {pos.shape}")
    if not np.all(np.isfinite(pos)):
        raise ValueError("positions contain non-finite values")
    n_pool = pos.shape[0]
    if n_select < 1 or n_select > n_pool:
        raise ValueError(f"cannot select {n_select} of {n_pool} electrodes")

    centroid = pos.mean(axis=0)
    start = int(np.argmin(np.linalg.norm(pos - centroid, axis=1)))
    selected = [start]
    distance = np.linalg.norm(pos - pos[start], axis=1)
    while len(selected) < n_select:
        nxt = int(np.argmax(distance))
        selected.append(nxt)
        distance = np.minimum(distance, np.linalg.norm(pos - pos[nxt], axis=1))
    return selected


# --------------------------------------------------------------------------- #
# the reference operator
# --------------------------------------------------------------------------- #


def reference_operator(
    *,
    n_pool: int,
    selected_indices: Sequence[int],
) -> NDArray[np.float64]:
    """Return ``R = S (I - 1 1' / n_pool)``, shape ``[k, n_pool]``.

    Applied to pool-ordered data ``x`` of shape ``[n_pool, ...]``, ``R @ x`` is
    exactly "common-average-reference over the full pool, then take the selected
    channels in the given order". Applied to a pool-ordered lead field of shape
    ``[n_pool, n_sources]`` it produces the matched model-side lead field.

    ``R @ ones(n_pool) == 0`` is the defining property and is asserted by tests:
    a spatially constant field is invisible to an average-referenced montage.
    """

    if n_pool < 1:
        raise ValueError(f"n_pool must be >= 1, got {n_pool}")
    idx = list(int(i) for i in selected_indices)
    if len(set(idx)) != len(idx):
        raise ValueError(f"duplicate entries in selected_indices: {idx}")
    if any(i < 0 or i >= n_pool for i in idx):
        raise ValueError(f"selected_indices out of range for n_pool={n_pool}: {idx}")

    selection = np.zeros((len(idx), n_pool), dtype=np.float64)
    selection[np.arange(len(idx)), idx] = 1.0
    centring = np.eye(n_pool, dtype=np.float64) - 1.0 / float(n_pool)
    return selection @ centring


# --------------------------------------------------------------------------- #
# the sensor space
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ChannelSpace:
    """One ordered, referenced sensor space shared by the model and the data."""

    montage_name: str
    pool_names: tuple[str, ...]
    pool_positions: NDArray[np.float64]
    selected_indices: tuple[int, ...]
    coord_frame: str
    reference_mode: str
    excluded: tuple[tuple[str, str], ...] = ()
    source_files: tuple[str, ...] = ()
    sfreq: float | None = None
    _validated: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pos = np.asarray(self.pool_positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"pool_positions must be [n, 3], got {pos.shape}")
        if pos.shape[0] != len(self.pool_names):
            raise ValueError(
                f"pool_positions has {pos.shape[0]} rows but there are "
                f"{len(self.pool_names)} pool names"
            )
        if len(set(self.pool_names)) != len(self.pool_names):
            raise ValueError("duplicate names in pool_names")
        if len(set(self.selected_indices)) != len(self.selected_indices):
            raise ValueError("duplicate entries in selected_indices")
        if any(i < 0 or i >= len(self.pool_names) for i in self.selected_indices):
            raise ValueError("selected_indices out of range for pool_names")
        if self.reference_mode not in ("pool_average_then_subset", "subset_then_average"):
            raise ValueError(f"unknown reference_mode {self.reference_mode!r}")
        object.__setattr__(self, "pool_positions", pos)

    # -- derived views ------------------------------------------------------ #

    @property
    def n_pool(self) -> int:
        return len(self.pool_names)

    @property
    def n_selected(self) -> int:
        return len(self.selected_indices)

    @property
    def selected_names(self) -> tuple[str, ...]:
        return tuple(self.pool_names[i] for i in self.selected_indices)

    @property
    def selected_positions(self) -> NDArray[np.float64]:
        return self.pool_positions[list(self.selected_indices)]

    def reference_operator(self) -> NDArray[np.float64]:
        if self.reference_mode != "pool_average_then_subset":
            raise NotImplementedError(
                f"reference_mode {self.reference_mode!r} is recorded for provenance "
                "but is not the convention this project uses; only "
                "'pool_average_then_subset' (option B) is implemented"
            )
        return reference_operator(n_pool=self.n_pool, selected_indices=self.selected_indices)

    def apply(self, pool_ordered: NDArray[np.floating]) -> NDArray[np.float64]:
        """Reference and subset pool-ordered data or a pool-ordered lead field.

        This is the single shared code path referred to in the design note: the
        empirical recordings and the BEM lead field both pass through here, so
        the two cannot acquire different reference conventions.
        """

        x = np.asarray(pool_ordered, dtype=np.float64)
        if x.shape[0] != self.n_pool:
            raise ValueError(f"expected {self.n_pool} pool-ordered rows, got {x.shape[0]}")
        return self.reference_operator() @ x

    # -- hashes ------------------------------------------------------------- #

    def ordering_sha256(self) -> str:
        """Hash of everything defining which scalp locations are measured, in order."""

        payload = {
            "montage_name": self.montage_name,
            "coord_frame": self.coord_frame,
            "pool_names": list(self.pool_names),
            "selected_names": list(self.selected_names),
            "selected_positions": np.round(self.selected_positions, 12).tolist(),
        }
        return _sha256_json(payload)

    def reference_operator_sha256(self) -> str:
        op = np.ascontiguousarray(np.round(self.reference_operator(), 12))
        return hashlib.sha256(op.tobytes()).hexdigest()

    def as_kwargs(self) -> dict[str, Any]:
        """Constructor kwargs, for building a modified copy in tests."""

        return {
            "montage_name": self.montage_name,
            "pool_names": self.pool_names,
            "pool_positions": self.pool_positions,
            "selected_indices": self.selected_indices,
            "coord_frame": self.coord_frame,
            "reference_mode": self.reference_mode,
            "excluded": self.excluded,
            "source_files": self.source_files,
            "sfreq": self.sfreq,
        }

    def to_payload(self) -> dict[str, Any]:
        return {
            "montage_name": self.montage_name,
            "coord_frame": self.coord_frame,
            "n_pool": self.n_pool,
            "n_selected": self.n_selected,
            "pool_names": list(self.pool_names),
            "selected_names": list(self.selected_names),
            "selected_pool_indices": list(self.selected_indices),
            "selected_positions": np.round(self.selected_positions, 12).tolist(),
            "position_units": "metres (MNE head frame convention)",
            "excluded": [{"channel": n, "reason": r} for n, r in self.excluded],
            "reference_mode": self.reference_mode,
            "reference_definition": (
                "R = S (I - 1 1' / n_pool): common-average-reference over the full "
                "pool, then select. Applied from a single shared code path to both "
                "the empirical recordings and the BEM lead field."
            ),
            "reference_operator_sha256": self.reference_operator_sha256(),
            "ordering_sha256": self.ordering_sha256(),
            "source_files": list(self.source_files),
            "sfreq": self.sfreq,
        }


def _sha256_json(payload: Mapping[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------- #
# construction -- fails closed
# --------------------------------------------------------------------------- #


def build_channel_space(
    *,
    per_file_names: Mapping[str, Sequence[str]],
    montage_name: str,
    n_select: int,
    drop: Sequence[str] = (),
    sfreq: float | None = None,
    montage_positions: Mapping[str, NDArray[np.floating]] | None = None,
    coord_frame: str | None = None,
    reference_mode: str = "pool_average_then_subset",
) -> ChannelSpace:
    """Build the shared sensor space from per-recording channel lists.

    Every failure mode is an exception, never a fallback. In particular there is
    no path that selects channels by index when a name lookup fails: that
    fallback is the defect this module replaces.

    Args:
        per_file_names: ordered channel names as read from each recording.
        montage_name: an MNE standard montage; ``GSN-HydroCel-129`` for HBN.
        n_select: how many electrodes to keep.
        drop: channels excluded before selection, e.g. ``("Cz",)`` to mirror the
            HBN pipeline, which drops the reference channel before averaging.
        montage_positions: injectable positions, so tests need not hit MNE.
    """

    if not per_file_names:
        raise ValueError("per_file_names is empty; nothing to certify")

    items = list(per_file_names.items())
    reference_file, reference_names = items[0]
    reference_names = list(reference_names)
    if len(set(reference_names)) != len(reference_names):
        raise ValueError(f"{reference_file}: duplicate channel names in the recording")

    for path, names in items[1:]:
        if list(names) != reference_names:
            raise ValueError(
                f"{path}: channel list is not identical to {reference_file}. "
                "All analysed recordings must present the same ordered sensor "
                "space; index-based reconciliation is deliberately not offered."
            )

    if montage_positions is None:
        montage_positions, montage_frame = _mne_montage_positions(montage_name)
    else:
        montage_frame = coord_frame or "unknown"
    coord_frame = coord_frame or montage_frame

    missing = [n for n in reference_names if n not in montage_positions]
    if missing:
        raise ValueError(
            f"{len(missing)} channel(s) not in montage {montage_name!r}: "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}"
        )

    excluded: list[tuple[str, str]] = []
    pool_names: list[str] = []
    drop_set = set(drop)
    for name in reference_names:
        if name in drop_set:
            excluded.append((name, "explicitly dropped before referencing (--drop)"))
            continue
        pool_names.append(name)

    positions = np.asarray([montage_positions[n] for n in pool_names], dtype=np.float64)
    bad = [pool_names[i] for i in np.flatnonzero(~np.isfinite(positions).all(axis=1))]
    if bad:
        raise ValueError(f"channels with non-finite montage coordinates: {bad}")

    selected = farthest_point_indices(positions, n_select)
    return ChannelSpace(
        montage_name=montage_name,
        pool_names=tuple(pool_names),
        pool_positions=positions,
        selected_indices=tuple(selected),
        coord_frame=coord_frame,
        reference_mode=reference_mode,
        excluded=tuple(excluded),
        source_files=tuple(sorted(per_file_names)),
        sfreq=sfreq,
    )


def _mne_montage_positions(
    montage_name: str,
) -> tuple[dict[str, NDArray[np.float64]], str]:
    """Resolve electrode positions in the MNE **head** frame.

    ``montage.get_positions()`` returns the montage's native coordinates, whose
    ``coord_frame`` is ``FIFFV_COORD_UNKNOWN`` for the standard templates.
    ``set_montage`` is what fits the fiducials and produces the head-frame
    positions that ``make_forward_solution`` actually uses; for
    ``GSN-HydroCel-129`` the two differ by up to 45 mm in absolute position.

    Hashing the native coordinates while the lead field is built from the head
    ones would certify a geometry the forward model never sees, so this returns
    the head frame and nothing else. The map is rigid (pairwise distances agree
    to 3.5e-8 relative), so a distance-based selection is unaffected -- but the
    recorded coordinates must still be the ones in force.
    """

    try:
        import mne
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "MNE is required to resolve montage coordinates. Install with `pip install -e .[bem]`."
        ) from exc

    montage = mne.channels.make_standard_montage(montage_name)
    info = mne.create_info(list(montage.ch_names), sfreq=1000.0, ch_types="eeg")
    info.set_montage(montage, on_missing="raise")
    positions = {ch["ch_name"]: np.asarray(ch["loc"][:3], dtype=np.float64) for ch in info["chs"]}
    frames = {int(d["coord_frame"]) for d in info["dig"]}
    expected = int(mne.io.constants.FIFF.FIFFV_COORD_HEAD)
    if frames != {expected}:
        raise RuntimeError(
            f"montage {montage_name!r} did not resolve to a pure head frame: "
            f"got coord_frame values {sorted(frames)}, expected {{{expected}}}"
        )
    return positions, "head"


# --------------------------------------------------------------------------- #
# the gate
# --------------------------------------------------------------------------- #


def write_certificate(space: ChannelSpace, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(space.to_payload(), indent=2) + "\n", encoding="utf-8")
    return out


def load_certificate(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_channel_space(space: ChannelSpace, certificate: Path | str | Mapping[str, Any]) -> None:
    """Hard gate: raise ``CertificateMismatch`` unless ``space`` matches exactly.

    Downstream scripts call this before computing anything. Its absence is what
    allowed a noise covariance estimated at one set of scalp locations to be
    combined with a Jacobian computed at another.
    """

    payload = (
        dict(certificate) if isinstance(certificate, Mapping) else load_certificate(certificate)
    )

    if space.montage_name != payload.get("montage_name"):
        raise CertificateMismatch(
            f"montage mismatch: space has {space.montage_name!r}, "
            f"certificate has {payload.get('montage_name')!r}"
        )
    if space.reference_mode != payload.get("reference_mode"):
        raise CertificateMismatch(
            f"reference mode mismatch: space has {space.reference_mode!r}, "
            f"certificate has {payload.get('reference_mode')!r}"
        )
    if space.reference_operator_sha256() != payload.get("reference_operator_sha256"):
        raise CertificateMismatch(
            "reference operator hash mismatch: the referencing convention or the "
            "selected channels differ from the certificate"
        )
    if space.ordering_sha256() != payload.get("ordering_sha256"):
        raise CertificateMismatch(
            "channel ordering hash mismatch: names, order, coordinates or "
            "coordinate frame differ from the certificate"
        )
    if list(space.selected_names) != list(payload.get("selected_names", [])):
        raise CertificateMismatch(
            f"selected channel names/order differ: {list(space.selected_names)} "
            f"vs {payload.get('selected_names')}"
        )


def require_certificate(
    space: ChannelSpace,
    certificate: Path | str | None,
    *,
    what: str,
) -> None:
    """Fail closed when a certificate is absent as well as when it disagrees."""

    if certificate is None:
        raise CertificateMismatch(
            f"{what} requires a channel certificate and none was supplied. "
            "Generate one with scripts/build_channel_certificate.py; running "
            "without it is the failure mode this gate exists to prevent."
        )
    verify_channel_space(space, certificate)
