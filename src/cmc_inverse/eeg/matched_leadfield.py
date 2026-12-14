"""Matched fsaverage BEM lead field on a certified HBN sensor space.

This is the geometry half of the matched-whitening experiment. The existing
``bem_leadfield.py`` builds a lead field on 64 ``standard_1005`` names with no
reference operator; that montage shares exactly one channel name with the HBN
recordings, and the metadata records ``common_average_reference: False``. Neither
is usable for a covariance experiment that has to live on the same sensor space
as the data.

What "matched" means here, concretely
------------------------------------
1. The forward solution is computed on the **full 128-channel pool** of the
   channel certificate -- not on the 16 selected electrodes. This is required by
   the reference convention: HBN average-references over 128 channels, so the
   model must be projected by the same 128-channel centring before subsetting.
   Building on 16 and averaging those would be a different operator (see
   ``channel_certificate.reference_operator``).
2. The electrode coordinates are the head-frame positions carried by the
   certificate, which are the coordinates ``make_forward_solution`` consumes.
3. The reference-and-subset step goes through ``ChannelSpace.apply``, the same
   code path the empirical recordings use.

The eight CMC nodes
-------------------
``PRIMARY_APARC_LABELS`` ratifies the set already defaulted in
``bem_leadfield.py``: four aparc regions in each hemisphere, chosen for spatial
spread and lead-field conditioning. This is deliberately **not** an anatomical
claim that CMC node *k* is that cortical area -- the model's structural
connectivity is synthetic, so there is no anatomy to defend. The alternative sets
exist to make label choice a measurable robustness axis rather than a hidden
assumption; each costs its own Jacobian.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.eeg.bem_leadfield import representative_vertex_for_label
from cmc_inverse.eeg.channel_certificate import ChannelSpace

#: Ratified primary mapping -- eight well-separated lobar sites, four per
#: hemisphere. Spatial spread and forward-operator conditioning, not anatomical
#: correspondence to CMC node identity.
PRIMARY_APARC_LABELS: tuple[str, ...] = (
    "superiorfrontal-lh",
    "superiortemporal-lh",
    "inferiorparietal-lh",
    "lateraloccipital-lh",
    "superiorfrontal-rh",
    "superiortemporal-rh",
    "inferiorparietal-rh",
    "lateraloccipital-rh",
)

#: Robustness axis. Each entry is a complete alternative eight-node mapping.
ALTERNATIVE_APARC_LABEL_SETS: dict[str, tuple[str, ...]] = {
    "primary_lobar": PRIMARY_APARC_LABELS,
    # Deeper / more medial sites: tests whether the verdict depends on having
    # eight well-exposed gyral crowns with strong, well-conditioned columns.
    "medial": (
        "superiorfrontal-lh",
        "precuneus-lh",
        "posteriorcingulate-lh",
        "medialorbitofrontal-lh",
        "superiorfrontal-rh",
        "precuneus-rh",
        "posteriorcingulate-rh",
        "medialorbitofrontal-rh",
    ),
    # Perisylvian / lateral spread: a different spatial arrangement at comparable
    # depth to the primary set.
    "perisylvian": (
        "parsopercularis-lh",
        "supramarginal-lh",
        "superiortemporal-lh",
        "precentral-lh",
        "parsopercularis-rh",
        "supramarginal-rh",
        "superiortemporal-rh",
        "precentral-rh",
    ),
}


@dataclass(frozen=True)
class MatchedLeadFieldSpec:
    """Everything that determines the matched lead field."""

    label_names: tuple[str, ...] = PRIMARY_APARC_LABELS
    label_set_name: str = "primary_lobar"
    subject: str = "fsaverage"
    trans: str = "fsaverage"
    mindist_mm: float = 5.0
    parc: str = "aparc"


def geometry_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def array_hash(array: NDArray[np.floating], *, decimals: int = 12) -> str:
    arr = np.ascontiguousarray(np.round(np.asarray(array, dtype=np.float64), decimals))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def spectral_diagnostics(matrix: NDArray[np.floating]) -> dict[str, Any]:
    """Singular values, rank, condition number and participation ratio."""

    m = np.asarray(matrix, dtype=np.float64)
    singular = np.linalg.svd(m, compute_uv=False)
    positive = singular[singular > 0.0]
    tol = float(max(m.shape)) * float(np.finfo(np.float64).eps) * float(singular.max())
    rank = int(np.sum(singular > tol))
    energy = singular**2
    participation = float(energy.sum() ** 2 / np.sum(energy**2)) if energy.sum() > 0 else 0.0
    return {
        "singular_values": singular.tolist(),
        "numerical_rank": rank,
        "rank_tolerance": tol,
        "condition_number": (
            float(singular.max() / positive.min()) if positive.size else float("inf")
        ),
        "participation_ratio": participation,
        "frobenius_norm": float(np.linalg.norm(m)),
        "column_norms": np.linalg.norm(m, axis=0).tolist(),
    }


def build_matched_lead_field(
    space: ChannelSpace,
    spec: MatchedLeadFieldSpec,
    *,
    subjects_dir: Path | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    """Return ``(lead_field_pool, lead_field_referenced, metadata)``.

    ``lead_field_pool`` is ``[n_pool, n_labels]`` in raw forward-solution units
    (V/(A·m) for a unit dipole moment), before any referencing.
    ``lead_field_referenced`` is ``[n_selected, n_labels]``: the same operator
    after ``R = S(I - 11'/n_pool)``, which is what the simulator must use.
    """

    try:
        import mne
        import scipy
        from mne.datasets import fetch_fsaverage
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "MNE is required for BEM lead fields. Install with `pip install -e .[bem]`."
        ) from exc

    fs_dir = Path(fetch_fsaverage(verbose=False))
    if subjects_dir is None:
        subjects_dir = fs_dir.parent
    src_path = fs_dir / "bem" / "fsaverage-ico-5-src.fif"
    bem_path = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"

    # The forward solution is built on the FULL pool, because the reference is
    # defined over the pool. Subsetting first would change the operator.
    info = mne.create_info(list(space.pool_names), sfreq=1000.0, ch_types="eeg")
    montage = mne.channels.make_standard_montage(space.montage_name)
    info.set_montage(montage, on_missing="raise")

    resolved = np.asarray([ch["loc"][:3] for ch in info["chs"]], dtype=np.float64)
    if not np.allclose(resolved, space.pool_positions, atol=1e-9):
        raise RuntimeError(
            "electrode coordinates resolved by set_montage differ from the "
            "certified positions; the certificate and the forward model disagree "
            f"by up to {float(np.abs(resolved - space.pool_positions).max()):.3e} m"
        )

    fwd = mne.make_forward_solution(
        info,
        trans=spec.trans,
        src=src_path,
        bem=bem_path,
        eeg=True,
        meg=False,
        mindist=float(spec.mindist_mm),
        n_jobs=None,
        verbose=False,
    )
    fixed = mne.convert_forward_solution(
        fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False
    )
    gain = np.asarray(fixed["sol"]["data"], dtype=np.float64)
    src = fixed["src"]

    if list(fixed["info"]["ch_names"]) != list(space.pool_names):
        raise RuntimeError(
            "forward solution channel order does not match the certified pool order"
        )

    labels = {
        label.name: label
        for label in mne.read_labels_from_annot(
            spec.subject, parc=spec.parc, subjects_dir=str(subjects_dir), verbose=False
        )
    }
    missing = [n for n in spec.label_names if n not in labels]
    if missing:
        raise ValueError(f"labels not found in parc {spec.parc!r}: {missing}")

    offset_by_hemi = {"lh": 0, "rh": len(src[0]["vertno"])}
    src_by_hemi = {"lh": src[0], "rh": src[1]}
    selected_columns: list[int] = []
    selected_rows: list[dict[str, Any]] = []
    for label_name in spec.label_names:
        label = labels[label_name]
        hemi = str(label.hemi)
        source_vertices = np.asarray(src_by_hemi[hemi]["vertno"], dtype=np.int64)
        vertex = representative_vertex_for_label(
            label_vertices=np.asarray(label.vertices, dtype=np.int64),
            label_positions=np.asarray(label.pos, dtype=np.float64),
            source_vertices=source_vertices,
        )
        local_index = int(np.where(source_vertices == vertex)[0][0])
        column = offset_by_hemi[hemi] + local_index
        selected_columns.append(column)
        hemi_src = src_by_hemi[hemi]
        selected_rows.append(
            {
                "label": label_name,
                "hemi": hemi,
                "vertex": int(vertex),
                "gain_column": int(column),
                "position_m": np.asarray(hemi_src["rr"][vertex], dtype=np.float64).tolist(),
                "orientation": np.asarray(hemi_src["nn"][vertex], dtype=np.float64).tolist(),
            }
        )

    lead_pool = gain[:, selected_columns]
    lead_ref = space.apply(lead_pool)

    car_residual = float(np.abs(lead_ref.sum(axis=0)).max())
    metadata: dict[str, Any] = {
        "spec": {
            "label_set_name": spec.label_set_name,
            "label_names": list(spec.label_names),
            "subject": spec.subject,
            "trans": spec.trans,
            "parc": spec.parc,
            "mindist_mm": spec.mindist_mm,
        },
        "channel_space": {
            "montage_name": space.montage_name,
            "coord_frame": space.coord_frame,
            "n_pool": space.n_pool,
            "n_selected": space.n_selected,
            "pool_names": list(space.pool_names),
            "selected_names": list(space.selected_names),
            "selected_positions_m": np.round(space.selected_positions, 12).tolist(),
            "reference_mode": space.reference_mode,
            "ordering_sha256": space.ordering_sha256(),
            "reference_operator_sha256": space.reference_operator_sha256(),
        },
        "head_model": {
            "src": str(src_path),
            "bem": str(bem_path),
            "src_n_vertices": [int(len(s["vertno"])) for s in src],
            "source_orientation": "fixed, surface-normal (use_cps=True)",
        },
        "software": {
            "mne": mne.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "sources": selected_rows,
        "units": {
            "lead_field": "V per unit dipole moment (A*m), MNE forward convention",
            "positions": "metres, MNE head frame",
        },
        "scaling_convention": (
            "no rescaling applied at build time; the lead field is stored in raw "
            "MNE forward units. Any normalisation is applied downstream and "
            "recorded there."
        ),
        "raw_pool_lead_field": {
            "shape": list(lead_pool.shape),
            "sha256": array_hash(lead_pool),
            **spectral_diagnostics(lead_pool),
        },
        "referenced_lead_field": {
            "shape": list(lead_ref.shape),
            "sha256": array_hash(lead_ref),
            **spectral_diagnostics(lead_ref),
        },
        "common_average_reference": True,
        "common_average_reference_check": {
            "definition": "columns of the referenced lead field must sum to ~0 "
            "only if the selection is the whole pool; for a strict "
            "subset the residual is reported, not asserted",
            "selection_is_whole_pool": space.n_selected == space.n_pool,
            "max_abs_column_sum": car_residual,
            "operator_annihilates_constant": bool(
                np.allclose(space.reference_operator() @ np.ones(space.n_pool), 0.0, atol=1e-12)
            ),
        },
    }
    metadata["geometry_sha256"] = geometry_hash(
        {
            "spec": metadata["spec"],
            "channel_space": metadata["channel_space"],
            "head_model": metadata["head_model"],
            "sources": selected_rows,
            "referenced_lead_field_sha256": metadata["referenced_lead_field"]["sha256"],
        }
    )
    return lead_pool, lead_ref, metadata
