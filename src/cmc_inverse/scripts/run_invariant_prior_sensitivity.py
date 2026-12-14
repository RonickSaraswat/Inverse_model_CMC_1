"""Section 6.3b, redone on prior-normalised Fisher information: does the estimand ordering survive an
honest prior on the parameters the simulator never varies?

What this supersedes
--------------------
``run_prior_sensitivity_certificate.py`` asked exactly this question and its
docstring states the confound correctly. Its *answer* is void: it reported
``rho`` built from the eigenvectors of ``F``, and ``F`` does not depend on the
prior at all, so the only route by which the prior could move that statistic was
the ``kappa*`` gate. This script asks the same question on prior-normalised Fisher information
``(F, Pi)``, where the prior enters the geometry rather than only the threshold.

The question
------------
``node_torch.PARAM_SAMPLING`` pins g0-g8 and s0-s5 at constants, so
``_raw_prior_moments`` falls back to its ``std_floor`` of 0.05 for all fifteen --
roughly eleven times tighter than the four parameters the simulator does draw
(raw SD 0.45-0.63). Four of the six E/I estimands are built *entirely* from those
pinned slots. ``std_floor`` is a hardcoded regularisation constant with no data
behind it, so any result that moves with it is a property of that constant.

Two sweep coordinates, because one of them is ill-posed on its own
-----------------------------------------------------------------
Sweeping the raw-theta SD conflates two groups. g0-g8 sit mid-box, where
``d log(phi) / d theta`` is 0.37-0.59; s0-s5 sit on the self-gain clamp, where it
is ~0.0019. One raw SD therefore means fractional prior widths a factor of ~310
apart, and no verdict change could be attributed. ``--log-gain-std`` fixes the
*fractional* width instead, which is the coordinate the estimands are defined in.
Both are reported; read the log-physical rows for anything physical.

What is measured
----------------
Per regime: the identified dimension, and per estimand ``rho`` (alignment, an L2
average) and the ``kappa`` lower bound (contraction, an extremum). Plus the
Spearman rank correlation between each estimand's prior SD and its ``rho`` -- the
diagnostic the superseded script defined. Near 1.0 means ``rho`` is ranking the
estimands by prior width rather than by likelihood geometry.

Why every estimand's whitened direction is fixed across the sweep
-----------------------------------------------------------------
Each estimand's support lies entirely inside either the pinned block or the
drawn block -- none straddles them. A uniform reweighting of the pinned slots
therefore rescales ``c~ = W' c`` without rotating it, and ``rho`` is scale-free
along the contrast. So every reported change in ``rho`` is the *identified
subspace* rotating, not the target moving. This is asserted at runtime rather
than assumed, and re-checked in ``tests/test_invariant_prior_sensitivity.py``.

What this does not do
---------------------
It does not assert a correct prior width for the gains; inventing one is the
an unsupported assumption. The swept widths are
a declared sensitivity range. It also touches the prior only: the Jacobian is
still linearised at the one operating point where the pinned slots sit at their
constants, so this is the prior-side half of the objection. Whether the
linearisation itself moves when those parameters genuinely vary needs a
re-simulation and is not answered here.

Example::

    python -m cmc_inverse.scripts.run_invariant_prior_sensitivity \\
        --manifest data/derived/matched_jacobian_f64_20260813/\
            matched_jacobian_manifest.json \\
        --out outputs/invariant_prior_sensitivity_20260815/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

_REFERENCE_SNR = 40.0
_DEFAULT_FLOOR = 1e-14  # justified by the LAPACK driver-agreement boundary
_STD_FLOOR = 0.05  # node_torch._raw_prior_moments, the constant under test


def _parse_floats(value: str) -> list[float]:
    out = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not out or any(v <= 0.0 for v in out):
        raise argparse.ArgumentTypeError("expected comma-separated positive floats")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--jacobian-cache", type=Path, default=Path("outputs/_jacobian_cache"))
    parser.add_argument("--snr", type=float, default=_REFERENCE_SNR)
    parser.add_argument("--kappa-star", type=float, default=0.05)
    parser.add_argument("--floor-ratio", type=float, default=_DEFAULT_FLOOR)
    parser.add_argument(
        "--gain-std",
        type=_parse_floats,
        default=[0.05, 0.1, 0.25, 0.5, 0.635, 5.0, 50.0],
        help=(
            "Raw-theta prior SDs for the pinned slots. 0.05 is the std_floor and "
            "reproduces the published prior; 0.635 matches the widest drawn "
            "parameter. A declared sensitivity range, not a claim about the "
            "correct width."
        ),
    )
    parser.add_argument(
        "--log-gain-std",
        type=_parse_floats,
        default=[0.05, 0.1, 0.25, 0.5, 1.0],
        help=(
            "Fractional (log-physical) prior SDs for the pinned slots, swept "
            "alongside --gain-std. This is the form that separates the clamped "
            "self-connections from the mid-box cross-gains."
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def matched_gain_std() -> float:
    """Raw prior SD of the widest parameter the simulator actually draws.

    Reported so the sweep carries one regime that is not arbitrary: the width at
    which the pinned slots stop being held to a tighter standard than the drawn
    ones. Derived from ``THETA_PRIOR_STD`` rather than written down.
    """

    from cmc_inverse.cmc.node_torch import THETA_PRIOR_STD

    from .run_prior_sensitivity_certificate import pinned_parameter_slots

    std = np.asarray(THETA_PRIOR_STD, dtype=np.float64)
    pinned = set(pinned_parameter_slots())
    drawn = [i for i in range(std.size) if i not in pinned]
    return float(np.max(std[drawn]))


def contrast_blocks_are_separable(
    contrasts: dict[str, NDArray[np.float64]], *, n_regions: int
) -> dict[str, str]:
    """Classify each contrast as supported on the pinned block, the drawn block,
    or straddling both.

    A straddling contrast would have its whitened *direction* rotated by the
    sweep, and then a change in ``rho`` could no longer be attributed to the
    identified subspace alone. None straddle in the current declaration; this
    returns the classification so the caller can record it and fail loudly if
    that ever stops being true.
    """

    from cmc_inverse.cmc.node_torch import N_PARAMS

    from .run_prior_sensitivity_certificate import pinned_parameter_slots

    pinned = np.zeros(N_PARAMS, dtype=bool)
    pinned[pinned_parameter_slots()] = True
    pinned_full = np.tile(pinned, int(n_regions))

    out: dict[str, str] = {}
    for name, c in contrasts.items():
        c = np.asarray(c, dtype=np.float64)
        on_pinned = bool(np.any(c[pinned_full] != 0.0))
        on_drawn = bool(np.any(c[~pinned_full] != 0.0))
        if on_pinned and on_drawn:
            out[name] = "straddles"
        elif on_pinned:
            out[name] = "pinned"
        elif on_drawn:
            out[name] = "drawn"
        else:
            out[name] = "empty"
    return out


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.evaluation.jacobian_cache import load_cached_jacobian
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.evaluation.spectral_kappa import invariant_rows

    from .run_prior_sensitivity_certificate import (
        estimand_prior_sd,
        pinned_parameter_slots,
        prior_precision_with_gain_std,
        prior_precision_with_log_gain_std,
        spearman,
    )

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cached = load_cached_jacobian(args.jacobian_cache, manifest["jacobian_cache_key"])
    if cached is None:
        raise SystemExit(f"no cached Jacobian for key {manifest['jacobian_cache_key']}")
    jac, signal_std, theta_raw, n_regions = cached
    sigma = float(signal_std) / float(args.snr)

    contrasts = {nm: f.raw_gradient(theta_raw) for nm, f in EI_ESTIMANDS.items()}
    is_ei = {nm: bool(f.stage0.is_ei_estimand) for nm, f in EI_ESTIMANDS.items()}

    blocks = contrast_blocks_are_separable(contrasts, n_regions=n_regions)
    straddling = sorted(nm for nm, b in blocks.items() if b == "straddles")
    if straddling:
        raise SystemExit(
            "these estimands straddle the pinned and drawn parameter blocks, so a "
            "uniform reweighting of the pinned slots rotates their whitened "
            f"direction and rho is no longer attributable to the subspace: {straddling}"
        )

    from cmc_inverse.cmc.node_torch import N_PARAMS

    pinned = pinned_parameter_slots()
    matched = matched_gain_std()
    print(
        f"pinned slots (PARAM_SAMPLING lo == hi): {len(pinned)} of {N_PARAMS}; "
        f"std_floor {_STD_FLOOR}, widest drawn raw SD {matched:.4f} "
        f"(ratio {matched / _STD_FLOOR:.1f}x)",
        flush=True,
    )
    print(f"contrast support blocks: {blocks}", flush=True)

    regimes: dict[str, dict[str, Any]] = {}
    for gain_std in args.gain_std:
        prior = prior_precision_with_gain_std(n_regions=n_regions, gain_std=gain_std)
        regimes[f"raw_std_{gain_std:g}"] = {
            "coordinate": "raw_theta",
            "width": float(gain_std),
            "prior_precision": prior,
        }
    for log_std in args.log_gain_std:
        prior = prior_precision_with_log_gain_std(
            n_regions=n_regions, log_gain_std=log_std, theta_raw=theta_raw
        )
        regimes[f"log_std_{log_std:g}"] = {
            "coordinate": "log_physical",
            "width": float(log_std),
            "prior_precision": prior,
        }

    results: dict[str, Any] = {}
    for label, spec in regimes.items():
        prior = spec["prior_precision"]
        report = invariant_rows(
            jac,
            prior_precision_diag=prior,
            sigma=sigma,
            contrasts=contrasts,
            kappa_star=float(args.kappa_star),
            floor_ratio=float(args.floor_ratio),
        )
        prior_sd = estimand_prior_sd(theta_raw=theta_raw, prior_precision_diag=prior)
        estimands = report["estimands"]
        assert isinstance(estimands, dict)
        for nm, row in estimands.items():
            row["prior_sd"] = prior_sd[nm]
            row["is_ei_estimand"] = is_ei[nm]
            row["support_block"] = blocks[nm]
        ei = [nm for nm in contrasts if is_ei[nm]]
        results[label] = {
            "coordinate": spec["coordinate"],
            "width": spec["width"],
            "identified_dimension": report["identified_dimension"],
            "n_directions": report["n_directions"],
            "rho_prior_width_spearman_ei_only": spearman(
                [prior_sd[nm] for nm in ei],
                [float(estimands[nm]["rho_invariant"]) for nm in ei],
            ),
            "estimands": estimands,
        }
        print(
            f"  {label:<16} identified {report['identified_dimension']:3d}/"
            f"{report['n_directions']}  "
            f"spearman(prior_sd, rho | E/I only) "
            f"{results[label]['rho_prior_width_spearman_ei_only']:+.4f}",
            flush=True,
        )

    _assert_floor_regime_reproduces_the_certificate(
        results, cache_key=str(manifest["jacobian_cache_key"])
    )
    _print_tables(results, is_ei=is_ei)

    payload = {
        "meta": {
            "script": "run_invariant_prior_sensitivity.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "manifest": str(args.manifest),
            "jacobian_cache_key": manifest["jacobian_cache_key"],
            "snr": float(args.snr),
            "sigma": sigma,
            "kappa_star": float(args.kappa_star),
            "floor_ratio": float(args.floor_ratio),
            "std_floor_under_test": _STD_FLOOR,
            "matched_gain_std": matched,
            "pinned_parameter_slots": pinned,
            "contrast_support_blocks": blocks,
            "supersedes": (
                "run_prior_sensitivity_certificate.py's headline. That script "
                "reported rho from the eigenvectors of F, which do not depend on "
                "the prior, so its null was arithmetically forced. Recomputed "
                "here on prior-normalised Fisher information (F, Pi)."
            ),
            "scope": (
                "Prior-side only. The Jacobian is linearised at the operating "
                "point where the pinned slots sit at their constants; whether the "
                "linearisation moves when they genuinely vary is not answered."
            ),
            "not_a_claim": (
                "No prior width for the gains is asserted. The swept widths are a "
                "declared sensitivity range."
            ),
        },
        "regimes": results,
    }
    out = args.out / "invariant_prior_sensitivity.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def _assert_floor_regime_reproduces_the_certificate(
    results: dict[str, Any], *, cache_key: str
) -> None:
    """The std_floor regime must match the published invariant certificate.

    Correctness check for this script, not a result. Only meaningful for the
    Jacobian the certificate was computed from, so it is gated on the cache key;
    it is also skipped when the artefact is absent, since
    ``outputs/`` is gitignored.
    """

    published = Path("outputs/invariant_certificate_20260815/invariant_certificate.json")
    floor = results.get(f"raw_std_{_STD_FLOOR:g}")
    if floor is None:
        print("\nNOTE: std_floor not in --gain-std; reproduction check skipped.", flush=True)
        return
    if not published.is_file():
        print(f"\nNOTE: {published} absent; reproduction check skipped.", flush=True)
        return
    ref = json.loads(published.read_text(encoding="utf-8"))
    if str(ref["meta"]["jacobian_cache_key"]) != cache_key:
        print(
            f"\nNOTE: certificate was computed from cache key "
            f"{ref['meta']['jacobian_cache_key']}, this sweep from {cache_key}; "
            "reproduction check skipped.",
            flush=True,
        )
        return
    expected = {str(r["estimand"]): float(r["rho_invariant"]) for r in ref["rows"]}
    got = {nm: float(row["rho_invariant"]) for nm, row in floor["estimands"].items()}
    bad = {
        nm: (exp, got.get(nm))
        for nm, exp in expected.items()
        if got.get(nm) is None or abs(got[nm] - exp) > 1e-6
    }
    if bad:
        raise SystemExit(
            "the std_floor regime does not reproduce the published invariant "
            f"certificate rho, so this sweep cannot be trusted: {bad}"
        )
    if int(floor["identified_dimension"]) != int(ref["meta"]["identified_dimension"]):
        raise SystemExit(
            "identified dimension at the std_floor "
            f"({floor['identified_dimension']}) disagrees with the published "
            f"certificate ({ref['meta']['identified_dimension']})"
        )
    print(
        f"reproduction check: std_floor regime matches "
        f"{published.name} for all {len(expected)} estimands "
        f"(rho tol 1e-6, identified dimension exact)",
        flush=True,
    )


def _print_tables(results: dict[str, Any], *, is_ei: dict[str, bool]) -> None:
    labels = list(results)
    names = list(next(iter(results.values()))["estimands"])
    header = f"{'estimand':<40}{'E/I':>5}" + "".join(f"{lab[:12]:>13}" for lab in labels)

    for title, key, fmt in (
        ("rho (invariant) -- an L2 average over directions", "rho_invariant", "{:>13.4f}"),
        ("kappa lower bound -- an extremum. The verdict.", "kappa_lower_bound", "{:>13.6f}"),
    ):
        print("\n" + "=" * len(header))
        print(title)
        print("=" * len(header))
        print(header)
        for nm in names:
            cells = "".join(
                fmt.format(float(results[lab]["estimands"][nm][key])) for lab in labels
            )
            print(f"{nm[:39]:<40}{'yes' if is_ei[nm] else 'no':>5}{cells}")

    print("\n" + "=" * len(header))
    print("per-regime diagnostics")
    print("=" * len(header))
    print(f"{'quantity':<45}" + "".join(f"{lab[:12]:>13}" for lab in labels))
    for key, fmt in (
        ("identified_dimension", "{:>13d}"),
        ("rho_prior_width_spearman_ei_only", "{:>+13.4f}"),
    ):
        cells = "".join(fmt.format(results[lab][key]) for lab in labels)
        print(f"{key:<45}{cells}")


if __name__ == "__main__":
    raise SystemExit(main())
