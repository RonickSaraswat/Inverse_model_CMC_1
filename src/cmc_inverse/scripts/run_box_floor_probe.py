"""Box vs gate, the constructive half: lower the box floor and the clamp goes away.

The situation
-------------
``PARAM_BOUNDS`` for s0-s5 is ``(5.0, 100.0)``. The project's anchor self-gain is
1.6875, which is **below that floor**, so it clamps to raw ``logit(1e-4)`` and
every raw-theta computation -- Jacobian, Fisher, certificate, every MAP fit --
actually runs at physical 5.0095. The admissible set and the representable set
are disjoint, and that is recorded as the blocker on all biological claims.

The floor is not physiological. The block comment above ``PARAM_BOUNDS`` derives
it from encoder saturation and KL cost: "Bounds are chosen wider than the
simulator's sampling distribution so that the inverse model can represent values
slightly outside the training range without saturating." It is a convenience of
the amortised encoder, imposed on an analysis that does not use the encoder at
all. Nothing stops it being lowered.

The question
------------
If the floor is lowered so that the anchor is genuinely representable -- raw
-4.4163 instead of the clamp's -9.2102, decoding back to 1.6875 exactly -- does
the certificate change? Specifically:

* does ``rho`` for the self-inhibition estimands recover, given that section 6.3c
  measures the clamp depressing it by **575x**;
* does ``kappa`` move at all;
* does the identified dimension move.

This is the one experiment that separates "the self-connections carry no
information" from "the self-connections were pinned to the wall of a box for a
reason that has nothing to do with the physics".

What it costs, and what it does not touch
-----------------------------------------
One forward-mode Jacobian per floor, a few seconds each. The Jacobian is **not**
written to the shared cache: these are new parameterisations, and a downstream run
keyed on geometry alone must never pick one up.

Lowering the floor changes the raw-physical map, so it moves ``theta_raw``, the
log metric, and the raw prior moments together. All three are refreshed here and
the module state is restored afterwards, including on failure.

**This does not make the anchor admissible.** The gate is a statement about the
simulated dynamics and does not know the box exists;
A separate gate-boundary probe (not part of this release) measures where it actually sits. This script
answers the complementary question -- whether the *representability* half of the
disjointness is load-bearing for the certificate.

Example::

    python -m cmc_inverse.scripts.run_box_floor_probe \\
        --certificate data/derived/channel_certificate_20260804/channel_certificate.json \\
        --matched-leadfield data/derived/matched_leadfield_20260804 \\
        --jacobian-manifest \\
            data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json \\
        --out outputs/box_floor_probe_20260815/
"""

from __future__ import annotations

import argparse
import json
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_SELF_SLOTS = tuple(range(13, 19))  # s0..s5
_PUBLISHED_FLOOR = 5.0
_ANCHOR_SELF_GAIN = 1.6875


def _parse_floats(value: str) -> list[float]:
    out = [float(p.strip()) for p in value.split(",") if p.strip()]
    if not out or any(v <= 0.0 for v in out):
        raise argparse.ArgumentTypeError("expected comma-separated positive floats")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--matched-leadfield", type=Path, required=True)
    parser.add_argument("--jacobian-manifest", type=Path, required=True)
    parser.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--band", type=_parse_floats, default=[1.0, 45.0])
    parser.add_argument("--background-drive", type=float, default=0.5)
    parser.add_argument(
        "--self-gain",
        type=float,
        default=_ANCHOR_SELF_GAIN,
        help="physical self-connection gain held fixed while the box floor moves",
    )
    parser.add_argument(
        "--floors",
        type=_parse_floats,
        default=[5.0, 3.0, 1.0, 0.5, 0.1],
        help=(
            f"box floors for s0-s5. {_PUBLISHED_FLOOR:g} is the published value and "
            "reproduces the clamped certificate; the rest make the anchor "
            "representable."
        ),
    )
    parser.add_argument("--kappa-star", type=float, default=0.05)
    parser.add_argument("--rcond", type=float, default=1e-8)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def set_self_connection_box_floor(floor: float) -> None:
    """Move the floor of every self-connection slot, then refresh the raw prior.

    The ceiling is left where it is: the question is the floor, and moving both
    would change the width of the box as well as its position.
    """

    from cmc_inverse.cmc.node_torch import (
        PARAM_BOUNDS,
        refresh_raw_prior_moments,
        set_param_bounds_interval,
    )

    for slot in _SELF_SLOTS:
        _, high = PARAM_BOUNDS[slot]
        set_param_bounds_interval(slot, float(floor), float(high))
    refresh_raw_prior_moments()


def probe_one_floor(*, args: argparse.Namespace, floor: float) -> dict[str, Any]:
    """Certificate at one box floor, with the physical self-gain held fixed."""

    import torch

    from cmc_inverse.cmc.node_torch import constrain_params, raw_value_of_physical
    from cmc_inverse.scripts.run_selfconn_interior_probe import probe_one_self_gain

    set_self_connection_box_floor(floor)

    slot = _SELF_SLOTS[0]
    raw = raw_value_of_physical(slot, float(args.self_gain))
    decoded = float(constrain_params(torch.full((1, 19), float(raw)))[0, slot])
    representable = bool(
        abs(decoded - float(args.self_gain)) <= 1e-5 * max(abs(float(args.self_gain)), 1.0)
    )

    probe_args = Namespace(
        certificate=args.certificate,
        matched_leadfield=args.matched_leadfield,
        jacobian_manifest=args.jacobian_manifest,
        config=args.config,
        seed=int(args.seed),
        n_steps=int(args.n_steps),
        band=list(args.band),
        background_drive=float(args.background_drive),
        prior_whiten=True,  # prior-normalised Fisher information; anything else is coordinate-dependent
        kappa_star=float(args.kappa_star),
        rcond=float(args.rcond),
    )
    point = probe_one_self_gain(args=probe_args, self_gain=float(args.self_gain))

    point["box_floor"] = float(floor)
    point["raw_theta_of_requested_gain"] = float(raw)
    point["decoded_physical_gain"] = decoded
    point["representable_at_this_floor"] = representable
    return point


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.cmc.node_torch import PARAM_BOUNDS

    original_bounds = {slot: PARAM_BOUNDS[slot] for slot in _SELF_SLOTS}
    print(
        f"self-gain held at {args.self_gain:g}; sweeping the s0-s5 box floor over "
        f"{args.floors}\npublished floor {_PUBLISHED_FLOOR:g} clamps it; the rest "
        f"do not",
        flush=True,
    )

    points: list[dict[str, Any]] = []
    try:
        for floor in args.floors:
            print(f"\n[floor {floor:g}] ...", flush=True)
            point = probe_one_floor(args=args, floor=float(floor))
            point["arm"] = "sweep"
            points.append(point)
            print(
                f"[floor {floor:g}] raw={point['raw_theta_of_requested_gain']:.4f} "
                f"decoded={point['decoded_physical_gain']:.4f} "
                f"representable={point['representable_at_this_floor']} "
                f"clamped={point['clamped']} "
                f"dlogphi/dtheta={point['log_metric_jacobian_self']:.4e} "
                f"signal_std={point['observable_signal_std']:.2f} "
                f"n_identified={point['n_identified_A_log']}",
                flush=True,
            )

        # The control that makes the sweep a one-factor contrast.
        #
        # Removing the clamp changes two things at once: the raw-physical metric,
        # and the physical operating point the model actually runs at (the clamp
        # had been silently substituting 5.0095 for the requested 1.6875). This
        # arm runs the *clamped* physical gain at the lowest floor, so the physics
        # matches the baseline and only the parameterisation differs. The
        # difference between this arm and the baseline is the metric alone; the
        # difference between this arm and the lowest-floor sweep point is the
        # operating point alone.
        baseline = next((p for p in points if p["box_floor"] == _PUBLISHED_FLOOR), None)
        if baseline is not None and len(args.floors) > 1:
            control_gain = float(baseline["effective_self_gain"])
            control_floor = float(min(args.floors))
            print(
                f"\n[control] floor {control_floor:g} at the clamped physical gain "
                f"{control_gain:.4f} ...",
                flush=True,
            )
            control_args = Namespace(**vars(args))
            control_args.self_gain = control_gain
            control = probe_one_floor(args=control_args, floor=control_floor)
            control["arm"] = "control_metric_only"
            points.append(control)
            print(
                f"[control] representable={control['representable_at_this_floor']} "
                f"dlogphi/dtheta={control['log_metric_jacobian_self']:.4e} "
                f"signal_std={control['observable_signal_std']:.2f} "
                f"n_identified={control['n_identified_A_log']}",
                flush=True,
            )
    finally:
        for slot, (low, high) in original_bounds.items():
            from cmc_inverse.cmc.node_torch import set_param_bounds_interval

            set_param_bounds_interval(slot, float(low), float(high))
        from cmc_inverse.cmc.node_torch import refresh_raw_prior_moments

        refresh_raw_prior_moments()
        print("\nrestored PARAM_BOUNDS and the raw prior moments", flush=True)

    _assert_published_floor_clamps(points)
    _print_table(points)

    payload = {
        "meta": {
            "script": "run_box_floor_probe.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config": str(args.config),
            "seed": int(args.seed),
            "n_steps": int(args.n_steps),
            "band_hz": [float(v) for v in args.band],
            "background_drive": float(args.background_drive),
            "self_gain": float(args.self_gain),
            "self_slots": list(_SELF_SLOTS),
            "published_floor": _PUBLISHED_FLOOR,
            "kappa_star": float(args.kappa_star),
            "jacobian_mode": "forward",
            "shared_jacobian_cache_written": False,
            "statistics": "invariant: rho and kappa on prior-normalised Fisher information (F, Pi)",
            "what_this_does_not_show": (
                "Lowering the box floor makes the anchor representable. It does "
                "NOT make it admissible: the aperiodic-exponent gate is a "
                "statement about the simulated dynamics and does not know the box "
                "exists. See run_selfconn_gate_boundary.py."
            ),
            "provenance_of_the_floor": (
                "The 5.0 floor is an amortised-encoder convenience -- see the "
                "block comment above PARAM_BOUNDS, which derives the bounds from "
                "encoder saturation and KL cost -- imposed on an analysis that "
                "does not use the encoder."
            ),
        },
        "points": points,
    }
    out = args.out / "box_floor_probe.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def _assert_published_floor_clamps(points: list[dict[str, Any]]) -> None:
    """The published floor must reproduce the clamp, or the sweep is not a contrast."""

    published = [p for p in points if p["box_floor"] == _PUBLISHED_FLOOR]
    if not published:
        print(
            f"\nNOTE: {_PUBLISHED_FLOOR:g} not in --floors, so the clamped baseline "
            "was not recomputed and the contrast is uncalibrated.",
            flush=True,
        )
        return
    point = published[0]
    if not point["clamped"]:
        raise SystemExit(
            f"the published floor {_PUBLISHED_FLOOR:g} did not clamp the anchor "
            "self-gain, so this sweep is not measuring what it claims"
        )
    print(
        f"\nbaseline check: floor {_PUBLISHED_FLOOR:g} clamps "
        f"{point['requested_self_gain']:g} to {point['effective_self_gain']:.4f}, "
        "as published",
        flush=True,
    )


def _print_table(points: list[dict[str, Any]]) -> None:
    names = [str(r["estimand"]) for r in points[0]["rows"]]

    def _label(p: dict[str, Any]) -> str:
        if p.get("arm") == "control_metric_only":
            return f"ctl {p['box_floor']:g}/{p['requested_self_gain']:.2f}"
        return f"floor {p['box_floor']:g}"

    header = f"{'estimand':<40}" + "".join(f"{_label(p):>15}" for p in points)

    for title, key, fmt in (
        ("rho (invariant)", "A_rho_log", "{:>15.4f}"),
        ("kappa lower bound -- the verdict", "kappa_target", "{:>15.6f}"),
    ):
        print("\n" + "=" * len(header))
        print(title)
        print("=" * len(header))
        print(header)
        for name in names:
            cells = ""
            for p in points:
                row = next(r for r in p["rows"] if r["estimand"] == name)
                cells += fmt.format(float(row[key]))
            print(f"{name[:39]:<40}{cells}")

    print("\n" + "=" * len(header))
    print("the box")
    print("=" * len(header))
    for label, key, fmt in (
        ("representable", "representable_at_this_floor", "{!s:>15}"),
        ("clamped", "clamped", "{!s:>15}"),
        ("raw theta at s0", "raw_theta_of_requested_gain", "{:>15.4f}"),
        ("effective physical gain", "effective_self_gain", "{:>15.4f}"),
        ("d log(phi)/d theta at s0", "log_metric_jacobian_self", "{:>15.4e}"),
        ("observable signal std", "observable_signal_std", "{:>15.2f}"),
        ("identified dimension", "n_identified_A_log", "{:>15d}"),
    ):
        cells = "".join(fmt.format(p[key]) for p in points)
        print(f"{label:<40}{cells}")

    base = points[0]
    if base["box_floor"] == _PUBLISHED_FLOOR and len(points) > 1:
        print(
            "\nratio of rho to the clamped baseline (the 575x claim in 6.3c is the "
            "reciprocal\nof this for the self-inhibition rows):"
        )
        for name in names:
            b = float(next(r for r in base["rows"] if r["estimand"] == name)["A_rho_log"])
            cells = ""
            for p in points[1:]:
                v = float(next(r for r in p["rows"] if r["estimand"] == name)["A_rho_log"])
                cells += f"{(v / b if b > 0 else np.inf):>15.2f}"
            print(f"  {name[:37]:<38}{cells}")


if __name__ == "__main__":
    raise SystemExit(main())
