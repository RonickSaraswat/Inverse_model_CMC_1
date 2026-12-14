"""Pilot for the saturation experiment: which background drive keeps interneurons off the ceiling?

Why this exists
---------------
Across the 168 stationary points the full-prior variance ratio of the gain and drive
ratios falls with the number of responsive sources (Spearman -0.59 and -0.80;
`stationary_test_a2_r10_20261123`), and no point has all eight sources responsive. The
background drive of 0.5 ms^-1 was chosen in July on the pyramidal rate alone
(`run_operating_point_drive_sweep.py`); interneuron saturation was never checked.

This pilot measures, for disjoint pilot seeds and a grid of drives, only the operating
regime: stable fixed point, firing rate and relative sigmoid gain of all six populations
at every source, the superficial responsiveness used in the paper, pyramidal rate and the
aperiodic exponent of the stationary spectrum. **It computes no variance ratio**, so
choosing the drive cannot be steered by the identifiability result.

    python -m cmc_inverse.scripts.probe_drive_saturation \\
        --seeds 211-240 --drives 0.1,0.2,0.35,0.5,0.7,1.0,1.4 \\
        --out outputs/drive_saturation_pilot_20261127
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

POP = ("E_s", "I_s", "E_g", "I_g", "E_d", "I_d")
INTERNEURONS = (1, 3, 5)
RESPONSIVE_GAIN = 0.1  # the paper's threshold, set before the per-source analysis
CEILING_HZ = 4.9  # the paper's saturation threshold (5 Hz maximum)


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b) + 1) if b else [int(a)])
    return out


def one_point(seed: int, drive: float, out_dir: Path, self_gain: float) -> dict[str, Any]:
    import torch

    from cmc_inverse.cmc.node_torch import _R_MAX, _RHO, sigmoid_cmc
    from cmc_inverse.evaluation.stationary_csd import StationaryCSD
    from cmc_inverse.scripts import run_admissible_population as pop
    from cmc_inverse.scripts import run_stationary_csd_probe as probe

    pop.SELF_GAIN = float(self_gain)  # imported at call time inside _operating_point
    pargs = probe.parse_args(
        [
            "--certificate",
            "data/derived/channel_certificate_20260804/channel_certificate.json",
            "--matched-leadfield",
            "data/derived/matched_leadfield_20260804",
            "--jacobian-manifest",
            "data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json",
            "--background-drive",
            str(drive),
            "--out",
            str(out_dir),
        ]
    )
    op = probe._operating_point(pargs, seed)
    m = StationaryCSD(op, np.arange(1.0, 45.0))
    theta = np.asarray(op["theta_raw"], dtype=np.float64).reshape(-1)
    rec: dict[str, Any] = {"seed": seed, "drive": drive, "self_gain": float(self_gain)}
    try:
        x = m.fixed_point(theta, probe._resting_mean_state(op, pargs))
    except RuntimeError as exc:
        return {**rec, "status": f"no fixed point: {str(exc)[:80]}"}
    rec["abscissa"] = float(m.last_abscissa)
    if m.last_abscissa >= 0.0:
        return {**rec, "status": "unstable fixed point"}
    with torch.no_grad():
        rate = (sigmoid_cmc(torch.as_tensor(x).reshape(m.r, -1)[:, :6]) * 1000.0).numpy()
    gain_rel = (_RHO * (rate / 1000.0) * (1.0 - (rate / 1000.0) / _R_MAX)) / (_RHO * _R_MAX / 4.0)
    responsive = (gain_rel[:, 0] >= RESPONSIVE_GAIN) & (gain_rel[:, 1] >= RESPONSIVE_GAIN)
    inter = rate[:, list(INTERNEURONS)]
    # spectrum as the test builds it: noise at SPM prior means, neural part 10x channel noise
    z = np.zeros(m.noise.size)
    diag = m.iu[0] == m.iu[1]
    auto = np.zeros(2 * len(m.freqs) * len(m.iu[0]), dtype=bool)
    auto[: len(m.freqs) * len(m.iu[0])] = np.tile(diag, len(m.freqs))
    y0 = m.predict(theta, z)
    z2 = z.copy()
    z2[-1] = np.log(2.0)
    neural = m.predict(theta, z2) - y0
    z[-1] = np.log(10.0 * (y0 - neural)[auto].mean() / neural[auto].mean())
    xt = torch.as_tensor(m._x_warm)
    with torch.no_grad():
        u0 = torch.zeros(m.r, dtype=torch.float64)
        a0 = torch.func.jacrev(m.f, argnums=0)(xt, u0, torch.as_tensor(theta))
        s = m._csd(
            xt,
            torch.linalg.inv(a0),
            torch.as_tensor(theta),
            torch.as_tensor(z, dtype=torch.float64),
        ).numpy()
    st = m.spectral_stats(s)
    pyr = float(rate[:, [0, 4]].mean())
    return {
        **rec,
        "status": "ok",
        "rate_hz": rate.tolist(),
        "gain_rel": gain_rel.tolist(),
        "n_responsive": int(responsive.sum()),
        "frac_interneuron_at_ceiling": float(np.mean(inter >= CEILING_HZ)),
        "frac_at_ceiling_by_pop": {
            POP[j]: float(np.mean(rate[:, j] >= CEILING_HZ)) for j in range(6)
        },
        "min_interneuron_gain_rel": float(gain_rel[:, list(INTERNEURONS)].min()),
        "rate_pyramidal_hz": pyr,
        "exponent_median": float(st["exponent_median"]),
        "coherence_median": float(st["coherence_median"]),
        "plausible": bool(1.0 <= pyr <= 10.0 and 0.5 <= st["exponent_median"] <= 3.0),
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seeds", default="211-240")
    p.add_argument("--drives", default="0.1,0.2,0.35,0.5,0.7,1.0,1.4")
    p.add_argument(
        "--self-gains",
        default="1.6875",
        help="self-connection strengths crossed with the drives (1.6875 = paper)",
    )
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    set_self_connection_box_floor(float(args.box_floor))
    out = args.out / "points"
    out.mkdir(parents=True, exist_ok=True)
    seeds, drives = parse_seeds(args.seeds), [float(v) for v in args.drives.split(",")]
    gains = [float(v) for v in args.self_gains.split(",")]
    (args.out / "manifest.json").write_text(
        json.dumps(
            {
                "script": "probe_drive_saturation.py",
                "seeds": seeds,
                "drives": drives,
                "responsive_gain": RESPONSIVE_GAIN,
                "ceiling_hz": CEILING_HZ,
                "computes_kappa": False,
            },
            indent=1,
        )
    )
    for gain, drive in [(g, d) for g in gains for d in drives]:
        tag = f"d{drive:.3f}" if gain == 1.6875 else f"g{gain:.4f}_d{drive:.3f}"
        for seed in seeds:
            f = out / f"{tag}_s{seed:05d}.json"
            if f.exists():
                continue
            t0 = time.time()
            rec = one_point(seed, drive, args.out, gain)
            rec["seconds"] = time.time() - t0
            f.write_text(json.dumps(rec))
        recs = [json.loads(g.read_text()) for g in out.glob(f"{tag}_s*.json")]
        ok = [r for r in recs if r["status"] == "ok"]
        pl = [r for r in ok if r["plausible"]]

        def med(key: str, rs: list[dict[str, Any]]) -> float:
            return float(np.median([r[key] for r in rs])) if rs else float("nan")

        print(
            f"self-gain {gain:7.4f} drive {drive:5.2f}: "
            f"stable {len(ok):3d}/{len(recs)}  plausible {len(pl):3d}  "
            f"8/8 responsive among plausible {sum(r['n_responsive'] == 8 for r in pl):3d}  "
            f"median responsive {med('n_responsive', pl):4.1f}  "
            f"interneurons at ceiling {med('frac_interneuron_at_ceiling', pl):.2f}  "
            f"pyr rate {med('rate_pyramidal_hz', ok):5.2f} Hz  "
            f"exponent {med('exponent_median', ok):4.2f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
