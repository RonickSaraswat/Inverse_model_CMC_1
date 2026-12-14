"""Build the matched fsaverage BEM lead field for a certified sensor space.

Gated on the channel certificate: without a match this refuses to run, because a
lead field on the wrong electrodes is precisely the defect that produced the
surrogate whitening family.

Example::

    python3 -m cmc_inverse.scripts.build_matched_leadfield \\
        --certificate data/derived/channel_certificate_20260804/channel_certificate.json \\
        --label-set primary_lobar \\
        --out data/derived/matched_leadfield_20260804/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from cmc_inverse.eeg.channel_certificate import (
    ChannelSpace,
    load_certificate,
    verify_channel_space,
)
from cmc_inverse.eeg.matched_leadfield import (
    ALTERNATIVE_APARC_LABEL_SETS,
    MatchedLeadFieldSpec,
    build_matched_lead_field,
)


def channel_space_from_certificate(path: Path) -> ChannelSpace:
    """Rebuild the certified sensor space, then verify it against its own file.

    Rebuilding rather than trusting the JSON means the montage lookup, the head
    -frame transform and the reference operator are all re-derived from MNE and
    re-checked; a change in MNE's montage definitions would surface here as a
    hash mismatch instead of silently altering the geometry.
    """

    from cmc_inverse.eeg.channel_certificate import _mne_montage_positions

    payload = load_certificate(path)
    positions, frame = _mne_montage_positions(payload["montage_name"])
    pool_names = tuple(payload["pool_names"])
    pool_positions = np.asarray([positions[n] for n in pool_names], dtype=np.float64)
    name_to_index = {n: i for i, n in enumerate(pool_names)}
    selected = tuple(name_to_index[n] for n in payload["selected_names"])

    space = ChannelSpace(
        montage_name=payload["montage_name"],
        pool_names=pool_names,
        pool_positions=pool_positions,
        selected_indices=selected,
        coord_frame=frame,
        reference_mode=payload["reference_mode"],
        excluded=tuple((e["channel"], e["reason"]) for e in payload.get("excluded", [])),
        source_files=tuple(payload.get("source_files", ())),
        sfreq=payload.get("sfreq"),
    )
    verify_channel_space(space, payload)
    return space


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument(
        "--label-set",
        default="primary_lobar",
        choices=sorted(ALTERNATIVE_APARC_LABEL_SETS),
        help="which eight-node aparc mapping to use; alternatives are the "
        "declared robustness axis, each needing its own Jacobian",
    )
    parser.add_argument("--mindist-mm", type=float, default=5.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    space = channel_space_from_certificate(args.certificate)
    print(
        f"certificate verified: {space.n_selected} of {space.n_pool} channels, "
        f"montage {space.montage_name}, frame {space.coord_frame}"
    )
    print(f"  selected: {list(space.selected_names)}")

    spec = MatchedLeadFieldSpec(
        label_names=ALTERNATIVE_APARC_LABEL_SETS[args.label_set],
        label_set_name=args.label_set,
        mindist_mm=args.mindist_mm,
    )
    print(
        f"building fsaverage BEM forward solution on {space.n_pool} channels "
        f"(label set {args.label_set}) ...",
        flush=True,
    )
    lead_pool, lead_ref, metadata = build_matched_lead_field(space, spec)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "lead_field_pool.npy", lead_pool)
    np.save(args.out / "lead_field_referenced.npy", lead_ref)
    metadata["provenance"] = {
        "script": "build_matched_leadfield.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "certificate": str(args.certificate),
        "label_set": args.label_set,
    }
    (args.out / "matched_leadfield_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    raw, ref = metadata["raw_pool_lead_field"], metadata["referenced_lead_field"]
    print(
        f"\npool lead field       {tuple(lead_pool.shape)}  rank {raw['numerical_rank']}  "
        f"cond {raw['condition_number']:.3e}  PR {raw['participation_ratio']:.3f}"
    )
    print(
        f"referenced lead field {tuple(lead_ref.shape)}  rank {ref['numerical_rank']}  "
        f"cond {ref['condition_number']:.3e}  PR {ref['participation_ratio']:.3f}"
    )
    print(
        f"column norms (referenced): "
        f"{np.array2string(np.asarray(ref['column_norms']), precision=3)}"
    )
    print(f"geometry sha256       {metadata['geometry_sha256']}")
    print(f"\nwrote {args.out / 'matched_leadfield_metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
