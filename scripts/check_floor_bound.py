"""Proposition 3 (floor bound): count violations over random problems.

Runs the check in ``tests/test_spectral_kappa.py::test_r3_ordering_and_r4_attainment_at_scale``
over ``--n`` seeded problems (problem seed 3000 + i, cut seed i) and writes the counts:

* R3 ordering: kappa_pinv <= kappa_lower <= kappa_true <= kappa_upper;
* R4 attainment: kappa with every hidden singular value set to the cut equals kappa_lower.

    python scripts/check_floor_bound.py --n 3000 --out results/floor_bound_check.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cmc_inverse.evaluation.spectral_kappa import (
    JacobianSpectrum,
    kappa_bracket,
    kappa_under_truncation,
)


def random_case(seed: int):
    """The random problem of the unit test (same generator and draws)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 20))
    sv = np.sort(10.0 ** rng.uniform(-12.0, 4.0, size=n))[::-1]
    right, _ = np.linalg.qr(rng.normal(size=(n, n)))
    spectrum = JacobianSpectrum(singular_values=sv, right_vectors_t=right.T)
    prior = np.abs(rng.normal(size=n)) + 0.5
    c = rng.normal(size=n)
    return spectrum, prior, c, float(10.0 ** rng.uniform(-2.0, 2.0))


def check(i: int) -> tuple[bool, bool]:
    """Return (R3 holds, R4 holds) for problem i."""
    spectrum, prior, c, sigma = random_case(3000 + i)
    sv = spectrum.singular_values
    cut_index = int(np.random.default_rng(i).integers(2, sv.size))
    floor_ratio = float(sv[cut_index - 1] * 0.5 / spectrum.largest)
    kw = {"contrast": c, "prior_precision_diag": prior, "sigma": sigma}
    b = kappa_bracket(spectrum, floor_ratio=floor_ratio, **kw)
    truth = kappa_under_truncation(spectrum, floor_ratio=0.0, convention="bounded", **kw).kappa
    r3 = b.pinv <= b.lower + 1e-12 and b.lower <= truth + 2e-12 and truth <= b.upper + 1e-12
    cut = floor_ratio * spectrum.largest
    at_cut = JacobianSpectrum(
        singular_values=np.where(sv > cut, sv, cut), right_vectors_t=spectrum.right_vectors_t
    )
    attained = kappa_under_truncation(at_cut, floor_ratio=0.0, convention="bounded", **kw).kappa
    r4 = abs(attained - b.lower) <= 1e-9 * abs(b.lower)
    return bool(r3), bool(r4)


def main(argv: list[str] | None = None) -> int:
    """Run the check and write the counts."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--out", type=Path, default=Path("results/floor_bound_check.json"))
    args = p.parse_args(argv)
    results = [check(i) for i in range(args.n)]
    out = {
        "n_problems": args.n,
        "r3_violations": sum(not r3 for r3, _ in results),
        "r4_violations": sum(not r4 for _, r4 in results),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
