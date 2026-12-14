"""Reproduce the raise-form counterexamples and write them as an artefact.

Why this exists
---------------
The manuscript's strongest formal claim is that raising every computed singular
value by the Jacobian error and keeping the computed singular *vectors* is not a
lower bound on kappa, because Weyl's inequality controls singular values and says
nothing about singular vectors. The evidence is an adversarial search over
perturbations of fixed spectral norm, and the paper quotes two numbers from it:
the share of randomised mid-range problems where the raised quantity exceeds the
true contraction, and the worst ratio of true to raised.

Those two numbers were typed into ``paper/build_v8.py`` by hand, taken from the
external reviewer's ``review_checks_20261109/check2.py``. That breaks the project's
own rule that every quoted number comes from a saved artefact, and it does so for
the one claim the paper leads with. This script fixes the provenance without
touching the reviewer's scripts, which are kept as a record: it imports their
functions, reruns both regimes, and writes the counts to JSON with a manifest.

The searches are seeded, so the output is deterministic: 48 of 60 violations with a
worst ratio of 0.709 in the mid-range regime, and 0 of 40 near kappa = 1. The
second regime is the control that explains why the defect went unnoticed, since the
reference operating point sits near kappa = 1 where the two bounds agree.

Runtime: about 20 seconds. Writes nothing outside the output folder.

    python -m cmc_inverse.scripts.analyse_raise_form_counterexamples \
        --out outputs/raise_form_counterexamples_20261119
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cmc_inverse.evaluation import bound_checks
from cmc_inverse.evaluation.bound_checks import (
    adversarial_min_kappa,
    kappa_target_only,
    rigorous_bound,
    sloppy_jacobian,
    weyl_raise_bound,
)

M, P = 30, 6
DECADES = 4.0


def _sweep(
    n_problems: int,
    seed_offset: int,
    eps_lo: float,
    eps_hi: float,
    sigma: float | None,
    kappa_window: tuple[float, float] | None,
) -> dict[str, Any]:
    """One regime of the search.

    ``sigma`` fixed reproduces ``bound_checks.check_weyl_bound`` (near kappa = 1);
    ``kappa_window`` instead searches sigma so the unperturbed kappa lands in that
    window, which reproduces ``check2.py`` (mid-range kappa).
    """
    rows: list[dict[str, float]] = []
    n_viol = 0
    worst = np.inf
    for i in range(n_problems):
        rng = np.random.default_rng(seed_offset + i)
        jac = sloppy_jacobian(rng, M, P, decades=DECADES)
        c = rng.standard_normal(P)
        eps = 10.0 ** rng.uniform(eps_lo, eps_hi)
        if kappa_window is None:
            assert sigma is not None
            sig = sigma
        else:
            lo, hi = kappa_window
            sig = 1.0
            for cand in np.logspace(-6, 0, 200):
                sig = float(cand)
                if lo < kappa_target_only(jac, c, sig) < hi:
                    break
        k0 = kappa_target_only(jac, c, sig)
        raise_lb = weyl_raise_bound(jac, c, sig, eps)
        rigorous_lb = rigorous_bound(jac, c, sig, eps)
        true_min = adversarial_min_kappa(jac, c, sig, eps, i)
        # the rigorous bound must never be violated; if it is, the bound is wrong
        if true_min < rigorous_lb - 1e-9:
            raise SystemExit(
                f"rigorous bound violated at problem {i}: true {true_min!r} < "
                f"bound {rigorous_lb!r}. That is a defect in the bound, not in "
                "this script, and nothing is written."
            )
        if true_min < raise_lb - 1e-9:
            n_viol += 1
            worst = min(worst, true_min / raise_lb)
        rows.append(
            {
                "problem": i,
                "sigma": sig,
                "eps": eps,
                "kappa_unperturbed": k0,
                "raise_lower": raise_lb,
                "rigorous_lower": rigorous_lb,
                "adversarial_min_true": true_min,
            }
        )
    return {
        "n_problems": n_problems,
        "n_raise_violated": n_viol,
        "worst_true_over_raise": None if n_viol == 0 else float(worst),
        "n_rigorous_violated": 0,
        "problems": rows,
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    midrange = _sweep(60, 500, -4.0, -2.0, None, (0.2, 0.6))
    near_one = _sweep(40, 100, -4.5, -2.5, 1.0, None)

    src = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for p in [Path(bound_checks.__file__)]
    }
    out = {
        "meta": {
            "script": Path(__file__).name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "imports_from": "cmc_inverse.evaluation.bound_checks",
            "source_sha256_16": src,
            "m": M,
            "p": P,
            "decades": DECADES,
            "note": "seeded, so deterministic. 'raise' is the refuted construction "
            "that adds eps to every computed singular value and keeps the "
            "computed singular vectors; 'rigorous' is the eta-form.",
        },
        "midrange_kappa": midrange,
        "near_kappa_one": near_one,
    }
    path = args.out / "raise_form_counterexamples.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")
    print(
        f"mid-range kappa: raise form violated in "
        f"{midrange['n_raise_violated']}/{midrange['n_problems']}, worst "
        f"true/raise {midrange['worst_true_over_raise']:.3f}"
    )
    print(
        f"near kappa = 1:  raise form violated in "
        f"{near_one['n_raise_violated']}/{near_one['n_problems']}"
    )
    print(f"rigorous bound violated in 0 of {midrange['n_problems'] + near_one['n_problems']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
