"""Sections 3.8, 3.8b and 3.10, recomputed in the prior metric.

All three sections compare *subspaces* or *alignment statistics* across
conditions, and all three were computed from the eigenvectors of ``F`` alone with
Euclidean projections and Euclidean principal angles. None of those objects is
coordinate-free, so each table reported the parameterisation alongside the
physics. This script redoes them on prior-normalised Fisher information ``(F, Pi)``: whiten by the prior,
``J~ = J W`` with ``W' Pi W = I``, and every angle, overlap and alignment below is
then invariant under any invertible reparameterisation.

Why a common metric is legitimate here
--------------------------------------
Sections 3.8 and 3.8b compare across *operating points*, and the prior precision
is module state that the operating-point patch refreshes -- so a common metric
had to be earned rather than assumed. It was checked directly: the six
self-connection slots are delta-sampled at every operating point, so their raw
std hits the 0.05 floor in all cases, and the background drive never enters
``PARAM_SAMPLING``. ``local_theta_prior_precision_diag`` is therefore
bit-identical (max |delta| = 0.0) at self-gains 33.75, 1.6875 and 0.675. The
prior *mean* does move (-0.8348 -> -9.2102, the clamp), but the mean does not
enter any quantity computed here.

A confound in 3.8 that the invariance repair does not remove
------------------------------------------------------------
``sigma`` is defined per Jacobian as ``observable_signal_std / 40``, and
``observable_signal_std`` depends on the lead field. The "geometry" contrast
therefore changes the forward operator *and* the noise scale together. That was
true of the published analysis as well; it is recorded here rather than fixed,
because fixing it means choosing a convention for holding sigma fixed across
geometries and that is a scientific decision, not a computation.

Example::

    python -m cmc_inverse.scripts.run_invariant_decompositions \\
        --out outputs/invariant_decompositions_20260815/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import subspace_angles

_REFERENCE_SNR = 40.0
_FLOOR = 1e-14
_KAPPA_STAR = 0.05

# Cache keys, from PROJECT_STATUS_20260804.md 3.8b and 3.10.
KEYS: dict[str, str] = {
    "A_legacy_random_drive0_gain33.75": "35176678edc0343e",
    "B_control_random_drive0.5_gain1.6875": "6de9e67b21b21a28",
    "C_matched_bem_drive0.5_gain1.6875": "f6ea7f2a9a63eb4c",
    "label_perisylvian": "915d2fd33d8d0893",
    "label_primary_lobar": "f6ea7f2a9a63eb4c",
    "label_medial": "fbdfde19b21fa35d",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jacobian-cache", type=Path, default=Path("outputs/_jacobian_cache"))
    parser.add_argument("--snr", type=float, default=_REFERENCE_SNR)
    parser.add_argument("--kappa-star", type=float, default=_KAPPA_STAR)
    parser.add_argument("--floor-ratio", type=float, default=_FLOOR)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


class Whitened:
    """One cached Jacobian, whitened by the common prior."""

    def __init__(self, key: str, cache: Path, snr: float, kappa_star: float) -> None:
        from cmc_inverse.evaluation.jacobian_cache import load_cached_jacobian
        from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag

        cached = load_cached_jacobian(cache, key)
        if cached is None:
            raise SystemExit(f"missing cached Jacobian for key {key}")
        jac, signal_std, theta_raw, n_regions = cached
        self.key = key
        self.theta_raw = theta_raw
        self.n_regions = int(n_regions)
        self.signal_std = float(signal_std)
        self.sigma = float(signal_std) / float(snr)
        self.prior = local_theta_prior_precision_diag(int(n_regions))
        self.root = 1.0 / np.sqrt(self.prior)
        _, self.sv, self.right_t = np.linalg.svd(jac * self.root[None, :], full_matrices=False)
        self.kappa_dir = 1.0 / (1.0 + (self.sv / self.sigma) ** 2)
        self.identified = self.kappa_dir <= kappa_star

    @property
    def n_identified(self) -> int:
        return int(np.count_nonzero(self.identified))

    def rho(self, contrast_raw: NDArray[np.float64]) -> float:
        energy = (self.right_t @ (contrast_raw * self.root)) ** 2
        return float(np.sqrt(float(np.sum(energy[self.identified])) / float(np.sum(energy))))

    def leading(self, k: int) -> NDArray[np.float64]:
        """Top-k whitened right singular vectors as columns [p, k]."""

        return np.asarray(self.right_t[:k].T, dtype=np.float64)


def subspace_comparison(a: Whitened, b: Whitened, ks: tuple[int, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ks:
        ua, ub = a.leading(k), b.leading(k)
        m = ua.T @ ub
        out[f"top{k}_subspace_overlap"] = float(np.linalg.norm(m, ord="fro") ** 2 / k)
        ang = np.degrees(subspace_angles(ua, ub))
        out[f"top{k}_principal_angles_deg"] = {
            "median": float(np.median(ang)),
            "max": float(np.max(ang)),
            "min": float(np.min(ang)),
        }
    return out


def tau_plane(w: Whitened) -> dict[str, float]:
    """Stiff direction of the Fisher restricted to the whitened tau plane."""

    from cmc_inverse.evaluation.log_contrasts import resolve_functional

    basis = []
    for name in ("log_tau_e", "log_tau_i"):
        v = resolve_functional(name).raw_gradient(w.theta_raw) * w.root
        basis.append(v / max(float(np.linalg.norm(v)), 1e-300))
    b_mat = np.column_stack(basis)
    q, _ = np.linalg.qr(b_mat)
    proj = w.right_t @ q  # [p, 2] in the whitened singular basis
    fisher_2x2 = (proj * (w.sv[:, None] / w.sigma) ** 2).T @ proj
    evals, evecs = np.linalg.eigh(0.5 * (fisher_2x2 + fisher_2x2.T))
    stiff = q @ evecs[:, -1]
    return {
        "abs_cos_to_tau_e": abs(float(stiff @ basis[0])),
        "abs_cos_to_tau_i": abs(float(stiff @ basis[1])),
        "stiff_soft_eigenvalue_ratio": float(evals[-1] / max(evals[0], 1e-300)),
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS

    w: dict[str, Whitened] = {}
    for label, key in KEYS.items():
        w[label] = Whitened(key, args.jacobian_cache, float(args.snr), float(args.kappa_star))
        print(
            f"{label:<40} key {key}  sigma {w[label].sigma:10.4f}  "
            f"identified {w[label].n_identified:3d}/{w[label].sv.size}",
            flush=True,
        )

    priors = [x.prior for x in w.values()]
    if not all(np.array_equal(priors[0], p) for p in priors[1:]):
        raise SystemExit("prior precision differs across Jacobians; a common metric is invalid")
    print("\nprior precision identical across all six Jacobians: common metric is valid")

    a, b, c = (
        w["A_legacy_random_drive0_gain33.75"],
        w["B_control_random_drive0.5_gain1.6875"],
        w["C_matched_bem_drive0.5_gain1.6875"],
    )
    rho = {
        lbl: {n: x.rho(f.raw_gradient(x.theta_raw)) for n, f in EI_ESTIMANDS.items()}
        for lbl, x in w.items()
    }

    geom = {
        n: rho["C_matched_bem_drive0.5_gain1.6875"][n]
        - rho["B_control_random_drive0.5_gain1.6875"][n]
        for n in rho[list(rho)[0]]
    }
    op = {
        n: rho["B_control_random_drive0.5_gain1.6875"][n]
        - rho["A_legacy_random_drive0_gain33.75"][n]
        for n in geom
    }

    section_38 = {
        "geometry_random_to_matched": {
            "identified": [b.n_identified, c.n_identified],
            "max_abs_delta_rho": float(max(abs(v) for v in geom.values())),
            "delta_rho": geom,
            "sigma": [b.sigma, c.sigma],
        },
        "operating_point_legacy_to_control": {
            "identified": [a.n_identified, b.n_identified],
            "max_abs_delta_rho": float(max(abs(v) for v in op.values())),
            "delta_rho": op,
            "sigma": [a.sigma, b.sigma],
        },
    }
    ks = (10, 20, 40)
    section_38b = {
        "operating_point_alone_A_to_B": subspace_comparison(a, b, ks),
        "geometry_alone_B_to_C": subspace_comparison(b, c, ks),
        "confounded_A_to_C": subspace_comparison(a, c, ks),
    }
    labels = ["label_perisylvian", "label_primary_lobar", "label_medial"]
    section_310 = {
        "per_label_set": {
            lbl: {
                "cache_key": KEYS[lbl],
                "identified": w[lbl].n_identified,
                "sigma": w[lbl].sigma,
                "tau_plane": tau_plane(w[lbl]),
                "rho": rho[lbl],
            }
            for lbl in labels
        },
        "rho_range": {
            n: {
                "min": float(min(rho[lbl][n] for lbl in labels)),
                "max": float(max(rho[lbl][n] for lbl in labels)),
                "range": float(
                    max(rho[lbl][n] for lbl in labels) - min(rho[lbl][n] for lbl in labels)
                ),
            }
            for n in EI_ESTIMANDS
        },
    }

    _report(section_38, section_38b, section_310, labels)
    payload = {
        "meta": {
            "script": "run_invariant_decompositions.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "snr": float(args.snr),
            "kappa_star": float(args.kappa_star),
            "floor_ratio": float(args.floor_ratio),
            "cache_keys": KEYS,
            "construction": "prior-normalised Fisher information (F, Pi) via prior-whitened J; invariant by construction",
            "supersedes": "PROJECT_STATUS_20260804.md 3.8, 3.8b, 3.10",
            "caveat_sigma": (
                "sigma = observable_signal_std/40 per Jacobian, so the geometry "
                "contrast moves the noise scale together with the lead field. "
                "Inherited from the published analysis, not introduced here."
            ),
        },
        "section_3_8": section_38,
        "section_3_8b": section_38b,
        "section_3_10": section_310,
    }
    out = args.out / "invariant_decompositions.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def _report(
    s38: dict[str, Any], s38b: dict[str, Any], s310: dict[str, Any], labels: list[str]
) -> None:
    print("\n" + "=" * 96)
    print("3.8  geometry vs operating point (invariant)")
    print("=" * 96)
    for name, blk in s38.items():
        print(
            f"  {name:<36} identified {blk['identified'][0]:3d} -> {blk['identified'][1]:3d}"
            f"   max|d rho| = {blk['max_abs_delta_rho']:.4f}"
            f"   sigma {blk['sigma'][0]:.1f} -> {blk['sigma'][1]:.1f}"
        )

    print("\n" + "=" * 96)
    print("3.8b subspace rotation (invariant; angles in the prior metric)")
    print("=" * 96)
    print(f"{'contrast':<32}{'top10':>9}{'top20':>9}{'top40':>9}{'median angle':>15}")
    for name, blk in s38b.items():
        print(
            f"{name:<32}{blk['top10_subspace_overlap']:>9.4f}"
            f"{blk['top20_subspace_overlap']:>9.4f}{blk['top40_subspace_overlap']:>9.4f}"
            f"{blk['top10_principal_angles_deg']['median']:>14.2f}d"
        )

    print("\n" + "=" * 96)
    print("3.10 source-label robustness (invariant)")
    print("=" * 96)
    print(
        f"{'label set':<22}{'identified':>11}{'|cos| t_e':>12}{'|cos| t_i':>12}{'stiff/soft':>12}"
    )
    for lbl in labels:
        d = s310["per_label_set"][lbl]
        t = d["tau_plane"]
        print(
            f"{lbl:<22}{d['identified']:>11d}{t['abs_cos_to_tau_e']:>13.6f}"
            f"{t['abs_cos_to_tau_i']:>13.6f}{t['stiff_soft_eigenvalue_ratio']:>12.1f}"
        )
    print(f"\n{'estimand':<38}{'rho min':>10}{'rho max':>10}{'range':>10}")
    for n, d in s310["rho_range"].items():
        print(f"{n:<38}{d['min']:>10.4f}{d['max']:>10.4f}{d['range']:>10.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
