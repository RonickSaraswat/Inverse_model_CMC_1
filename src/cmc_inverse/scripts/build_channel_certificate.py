"""Build the channel/reference certificate that every matched-geometry run must pass.

This reads only BDF *headers* (no data is loaded), so it is fast and can be run
before any analysis. It records the ordered channel list of every recording, the
montage and coordinate frame, the selected electrodes by name, the reference
convention, and the two hashes that downstream scripts check.

The certificate is a gate, not documentation. ``run_matched_certificate.py`` and
the matched lead-field builder both call
``eeg.channel_certificate.require_certificate`` and refuse to compute without a
match.

Example::

    python3 -m cmc_inverse.scripts.build_channel_certificate \\
        --data-root "data/hbn/R11_mini_L100_bdf" \\
        --n-select 16 \\
        --out data/derived/channel_certificate_20260804/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from cmc_inverse.eeg.channel_certificate import (
    build_channel_space,
    verify_channel_space,
    write_certificate,
)


def read_bdf_channel_tables(
    data_root: Path, pattern: str
) -> tuple[dict[str, list[str]], dict[str, dict[str, object]]]:
    """Return ``(per_file_names, per_file_metadata)`` from BDF headers alone."""

    import mne

    mne.set_log_level("ERROR")
    files = sorted(data_root.glob(pattern))
    if not files:
        raise SystemExit(f"no recordings matching {pattern!r} under {data_root}")

    names: dict[str, list[str]] = {}
    meta: dict[str, dict[str, object]] = {}
    for path in files:
        raw = mne.io.read_raw_bdf(str(path), preload=False, verbose="ERROR")
        key = path.parts[-3]
        names[key] = list(raw.ch_names)
        types = sorted(set(raw.get_channel_types()))
        meta[key] = {
            "path": str(path),
            "n_channels": len(raw.ch_names),
            "channel_types": types,
            "sfreq_hz": float(raw.info["sfreq"]),
            "n_times": int(raw.n_times),
            "duration_s": round(float(raw.n_times) / float(raw.info["sfreq"]), 3),
            "bads": list(raw.info["bads"]),
        }
        if types != ["eeg"]:
            raise SystemExit(
                f"{path}: expected all-EEG channels, found types {types}. "
                "Mixed channel types would make the average reference ill-defined."
            )
    return names, meta


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--pattern",
        default="sub-*/eeg/*task-RestingState_eeg.bdf",
        help="glob for the recordings that define the sensor space",
    )
    parser.add_argument("--montage", default="GSN-HydroCel-129")
    parser.add_argument("--n-select", type=int, default=16)
    parser.add_argument(
        "--drop",
        default="Cz",
        help="comma-separated channels dropped before referencing. HBN drops the "
        "Cz reference channel before its common average reference.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    drop = tuple(s for s in (t.strip() for t in args.drop.split(",")) if s)
    per_file_names, per_file_meta = read_bdf_channel_tables(args.data_root, args.pattern)
    print(f"read headers from {len(per_file_names)} recordings")

    sfreqs = {float(m["sfreq_hz"]) for m in per_file_meta.values()}  # type: ignore[arg-type]
    if len(sfreqs) != 1:
        raise SystemExit(f"recordings disagree on sampling rate: {sorted(sfreqs)}")
    sfreq = sfreqs.pop()

    space = build_channel_space(
        per_file_names=per_file_names,
        montage_name=args.montage,
        n_select=args.n_select,
        drop=drop,
        sfreq=sfreq,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    cert_path = write_certificate(space, args.out / "channel_certificate.json")
    verify_channel_space(space, cert_path)  # the gate must accept what it just wrote

    positions = space.selected_positions
    pairwise = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    iu = np.triu_indices(space.n_selected, 1)
    operator = space.reference_operator()

    provenance = {
        "script": "build_channel_certificate.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(args.data_root),
        "pattern": args.pattern,
        "montage": args.montage,
        "n_select": args.n_select,
        "dropped": list(drop),
        "sfreq_hz": sfreq,
        "selection_rule": (
            "greedy farthest-point sampling over montage 3-D positions, seeded at "
            "the electrode nearest the pool centroid. Deterministic and independent "
            "of file channel order."
        ),
        "reference_convention": (
            "option B: common-average-reference over the full post-drop pool, then "
            "select. Matches the HBN pipeline (drop Cz, average-reference 128)."
        ),
        "geometry_checks": {
            "min_pairwise_separation_mm": round(float(pairwise[iu].min()) * 1000.0, 2),
            "median_pairwise_separation_mm": round(float(np.median(pairwise[iu])) * 1000.0, 2),
            "bounding_box_mm": {
                axis: [
                    round(float(positions[:, i].min()) * 1000.0, 2),
                    round(float(positions[:, i].max()) * 1000.0, 2),
                ]
                for i, axis in enumerate("xyz")
            },
            "reference_operator_shape": list(operator.shape),
            "reference_operator_annihilates_constant": bool(
                np.allclose(operator @ np.ones(space.n_pool), 0.0, atol=1e-12)
            ),
            "reference_operator_row_sums": [round(float(v), 15) for v in operator.sum(axis=1)],
        },
        "per_recording": per_file_meta,
        "all_recordings_share_identical_ordered_channel_list": True,
    }
    (args.out / "channel_certificate_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\nmontage            : {space.montage_name}  (frame {space.coord_frame})")
    print(f"pool               : {space.n_pool} channels after dropping {list(drop)}")
    print(f"selected           : {space.n_selected}")
    print(f"  {list(space.selected_names)}")
    print(f"min pairwise sep   : {provenance['geometry_checks']['min_pairwise_separation_mm']} mm")
    print(
        f"reference          : {space.reference_mode}  "
        f"R shape {operator.shape}  R@1 == 0: "
        f"{provenance['geometry_checks']['reference_operator_annihilates_constant']}"
    )
    print(f"ordering sha256    : {space.ordering_sha256()}")
    print(f"reference sha256   : {space.reference_operator_sha256()}")
    print(f"\nwrote {cert_path}")
    print(f"wrote {args.out / 'channel_certificate_provenance.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
