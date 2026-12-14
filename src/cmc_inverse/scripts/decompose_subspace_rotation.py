"""Split the Fisher subspace rotation into its geometry and operating-point parts.

``run_matched_certificate.py`` reports a large rotation between the legacy Fisher
and the matched one -- top-10 subspace overlap 0.4712 -- but that comparison moves
two knobs at once, the forward operator *and* the operating point, and can
attribute nothing. ``decompose_geometry_operating_point.py`` recovered a clean
one-factor contrast for the scalar summaries from artifacts that already existed,
and found geometry nearly inert (max |delta rho| = 0.0243). It could not do the
same for the rotation, because the self-gain sweep never persisted its Fisher
eigenvectors.

This closes that gap using three Jacobians that differ one factor at a time:

    A  legacy   random lead field, drive 0.0, self-gain 33.75   (inadmissible)
    B  control  random lead field, drive 0.5, self-gain 1.6875
    C  matched  fsaverage BEM,     drive 0.5, self-gain 1.6875

    A -> B  operating point alone (forward operator held fixed)
    B -> C  geometry alone (operating point held fixed)
    A -> C  both, the confounded comparison reported earlier

B is a control and its sensor space is deliberately uncertified; it exists only
to hold the operating point fixed while the forward operator changes, and must
never be quoted as a result in its own right.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cmc_inverse.evaluation.jacobian_cache import load_cached_jacobian
from cmc_inverse.evaluation.noise_covariance import StructuredNoise, whitened_fisher

LEGACY_KEY = "35176678edc0343e"
CONTROL_KEY = "6de9e67b21b21a28"
MATCHED_KEY = "f6ea7f2a9a63eb4c"


def fisher_from_cache(cache_dir: Path, key: str) -> NDArray[np.float64]:
    cached = load_cached_jacobian(cache_dir, key)
    if cached is None:
        raise SystemExit(f"no cached Jacobian for key {key}")
    jac, signal_std, _, _ = cached
    return whitened_fisher(jac, StructuredNoise.isotropic(jac.shape[0], signal_std / 40.0))


def subspace_comparison(
    a: NDArray[np.float64], b: NDArray[np.float64], tops: tuple[int, ...] = (10, 20, 40)
) -> dict[str, Any]:
    """Subspace overlaps and principal angles between leading eigenspaces."""

    _, va = np.linalg.eigh(0.5 * (a + a.T))
    _, vb = np.linalg.eigh(0.5 * (b + b.T))
    out: dict[str, Any] = {}
    for k in tops:
        qa, qb = va[:, -k:], vb[:, -k:]
        m = qa.T @ qb
        out[f"top{k}_subspace_overlap"] = float(np.linalg.norm(m, ord="fro") ** 2 / k)
        singular = np.clip(np.linalg.svd(m, compute_uv=False), -1.0, 1.0)
        angles = np.degrees(np.arccos(singular))
        out[f"top{k}_principal_angles_deg"] = {
            "min": float(angles.min()),
            "median": float(np.median(angles)),
            "max": float(angles.max()),
            "first_five": [float(x) for x in angles[:5]],
        }
    out["trace_ratio_b_over_a"] = float(np.trace(b) / np.trace(a))
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jacobian-cache", type=Path, default=Path("outputs/_jacobian_cache"))
    parser.add_argument("--legacy-key", default=LEGACY_KEY)
    parser.add_argument("--control-key", default=CONTROL_KEY)
    parser.add_argument("--matched-key", default=MATCHED_KEY)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    # Guard the premise: A and B must differ only in the operating point, and
    # B and C only in the forward operator. Read it from the saved payloads
    # rather than trusting the key names.
    payloads = {}
    for label, key in (
        ("legacy", args.legacy_key),
        ("control", args.control_key),
        ("matched", args.matched_key),
    ):
        path = args.jacobian_cache / f"jacobian_{key}.json"
        if not path.exists():
            raise SystemExit(f"missing cache payload for {label} key {key}")
        payloads[label] = json.loads(path.read_text(encoding="utf-8"))

    control_op = payloads["control"]["operating_point"]
    matched_op = payloads["matched"]["operating_point"]
    if control_op != matched_op:
        raise SystemExit(
            "control and matched do not share an operating point, so B -> C does "
            f"not isolate geometry: {control_op} vs {matched_op}"
        )
    control_geom = payloads["control"]["geometry"]["lead_field_sha256"]
    matched_geom = payloads["matched"]["geometry"]["lead_field_sha256"]
    if control_geom == matched_geom:
        raise SystemExit("control and matched share a lead field; nothing to isolate")

    fishers = {
        label: fisher_from_cache(args.jacobian_cache, key)
        for label, key in (
            ("legacy", args.legacy_key),
            ("control", args.control_key),
            ("matched", args.matched_key),
        )
    }

    comparisons = {
        "operating_point_alone__legacy_to_control": subspace_comparison(
            fishers["legacy"], fishers["control"]
        ),
        "geometry_alone__control_to_matched": subspace_comparison(
            fishers["control"], fishers["matched"]
        ),
        "confounded_both__legacy_to_matched": subspace_comparison(
            fishers["legacy"], fishers["matched"]
        ),
    }

    payload: dict[str, Any] = {
        "meta": {
            "script": "decompose_subspace_rotation.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "keys": {
                "legacy": args.legacy_key,
                "control": args.control_key,
                "matched": args.matched_key,
            },
            "design": (
                "A legacy = random lead field at drive 0.0 / self-gain 33.75 "
                "(inadmissible); B control = random lead field at drive 0.5 / "
                "self-gain 1.6875; C matched = fsaverage BEM at the same operating "
                "point as B. A->B isolates the operating point, B->C isolates "
                "geometry, A->C is the confounded pair."
            ),
            "control_is_uncertified": True,
            "premise_checks": {
                "control_and_matched_share_operating_point": True,
                "control_and_matched_differ_in_lead_field": True,
            },
        },
        "comparisons": comparisons,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "subspace_rotation_decomposition.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"{'contrast':<44s} {'top10':>8s} {'top20':>8s} {'top40':>8s} {'median angle':>13s}")
    print("-" * 88)
    for name, c in comparisons.items():
        print(
            f"{name:<44s} {c['top10_subspace_overlap']:8.4f} "
            f"{c['top20_subspace_overlap']:8.4f} {c['top40_subspace_overlap']:8.4f} "
            f"{c['top10_principal_angles_deg']['median']:12.2f}d"
        )
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
