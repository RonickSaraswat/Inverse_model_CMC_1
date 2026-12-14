"""Does the isotropic noise assumption rotate the resolved subspace? (replaces Phase B.2)

Why this is not the planned Whittle rerun
-----------------------------------------
Phase B.2 was to "rerun the population with a Whittle-type noise model: per-entry
sigma from the predicted auto-spectra and K windows matched to HBN recording
length". That is ill-posed on the present observable. The full Whittle covariance
of ``(Re S_ij, Im S_ij)`` for a complex Wishart with K averaged windows is

    (1/2K) [[ P_ii P_jj + a^2 - b^2 ,  2 a b              ],
            [ 2 a b                 ,  P_ii P_jj - a^2 + b^2 ]],   a = Re S_ij, b = Im S_ij.

The model's predicted cross-spectrum is the outer product of a single unaveraged
DFT, so it is exactly rank one in channel space and ``P_ii P_jj = a^2 + b^2``
identically (verified at seed 11: second channel-space singular value 1.0e-16 of
the first; off-diagonal magnitude-squared coherence 1.000000 everywhere). The block
then becomes ``(1/K) (a, b) (a, b)'``, which is singular. There is nothing to
invert, so the Whittle likelihood cannot be evaluated at this observable at all.
Fixing that needs the stationary observation model (see
``run_stationary_csd_probe``), not a new noise model.

What this script does instead
-----------------------------
It answers the part of the reviewer's objection that survives: isotropic noise on a
feature vector whose entries span tens of orders of magnitude does not merely
rescale the Fisher information, it reweights which features drive it, and a wrong
weighting **rotates** the resolved subspace. Conservatism in the overall scale does
not cover a rotation.

So it reruns the population with a strictly positive diagonal noise model,

    Var(Re S_ij) = Var(Im S_ij) = P_ii P_jj / (2K)   for i != j,
    Var(Re S_ii) = P_ii^2 / K,                        Im S_ii dropped (identically zero),

the diagonal of the Whittle covariance with the pseudo-covariance term dropped.
**Say plainly in the paper that the dropped term is not small here**: it is exactly
as large as the retained one, because the predicted coherence is 1. This arm is a
reweighting robustness check, not a likelihood. Its value is the comparison it
permits, not its own realism.

What it reports per draw, against the isotropic run:

* the eta-form two-sided kappa bounds for the six E/I ratios under the new weights;
* the principal angles between the top-k right singular subspaces of the isotropic
  and reweighted whitened Jacobians. If those angles are small, the paper's
  directional claims survive the weighting and the reviewer's point 2 is answered
  with a measurement; if they are large, the directional claims are conditional on
  a noise model the paper cannot defend, and that has to be said;
* the fraction of ``||J W||_F^2`` carried by the largest 1 % of feature rows under
  each weighting, which is the concrete form of "isotropic noise lets the few
  biggest features do all the work".

K is the HBN window count: median 182 across the 20 resting recordings at 2 s
windows (``outputs/hbn_noise_anchor_band1_45_20260725``), so that is
the default.

Measured 2026-11-14 over all 169 admissible draws, 0 errors
--------------------------------------------------------
* **The headline negative is invariant.** The as-computed target-only kappa is
  1.000000 in both arms, for all six ratios, at all 169 draws. The data alone
  determine nothing under either noise model.
* **The isotropic assumption is conservative for the full-prior metric**, not
  neutral: reweighting lowers kappa at 165 of 169 draws, by a median 9.7 % and up
  to 43.9 %. Gain-ratio medians 0.0923 -> 0.0806, coupling 0.872 -> 0.826 and
  0.816 -> 0.765, self-inhibition 0.979 -> 0.971 and 0.993 -> 0.989.
* The positive-verdict set **strictly grows and loses nothing**: the gain ratio
  reaches kappa* at 7 draws isotropic (30, 80, 161, 169, 177, 184, 201) and 14
  reweighted (adding 11, 20, 31, 37, 54, 101, 141).
* **Principal angles, top-20 right singular subspaces:** median per draw 1.7 deg
  (5th to 95th percentile 0.8 to 3.8), but the maximum per draw has median 80.5 deg
  and reaches 89.9. The leading directions are robust to within a couple of
  degrees; the weakest of the twenty rotates freely. So the kappa verdicts survive
  the weighting, while any claim that *names* a resolved direction does not.
* Feature-SD dynamic range: median 5.19 decades, max 9.13. Share of ||J W||_F^2 in
  the largest 1 % of rows: 0.388 isotropic, 0.354 reweighted, so the reweighting
  mildly de-concentrates rather than concentrating.

At the measured float64 error budget (relative 7.2e-16, see
``run_jacobian_precision_audit``) the rigorous two-sided interval is about 1e-10
wide, so **the as-computed columns above are the rigorous values to ten decimals**
and need no recomputation from the saved factors. The ``eps``-dependent fields in
the per-draw records were computed with the float32 budget and should be ignored.

K sets the noise scale outright, which is the one real gain here: the
``sigma = SD / 40`` convention disappears and is replaced by a number measured from
the recordings.

Cost
----
One float32 and one float64 Jacobian per draw, as the population run: measured at
about 7 s per draw, so about 20 minutes for 169 draws. Factors are saved per draw
(``R_iso``, ``R_het``, ``Rdiff_iso``, ``Rdiff_het``, 152 x 152 each), so later prior
sweeps need no new Jacobians.

Usage
-----
    caffeinate -i python -m cmc_inverse.scripts.run_heteroscedastic_population \
      --certificate data/derived/channel_certificate_20260804/channel_certificate.json \
      --matched-leadfield data/derived/matched_leadfield_20260804 \
      --jacobian-manifest \
        data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json \
      --out outputs/heteroscedastic_$(date +%Y%m%d) --max-new 60 \
      2>&1 | tee -a heteroscedastic.log

Progress in one line:
    ls outputs/heteroscedastic_*/seeds/*.json | wc -l
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

FWD_REV_REL = 2.26e-6
DECIDABLE_FRACTION = 0.10
HBN_K_MEDIAN = 182  # 2 s windows, 20 resting recordings, band 1-45 Hz
SUBSPACE_K = 20  # how many leading right singular vectors to compare
SCRIPTS = ("run_heteroscedastic_population.py", "run_admissible_population.py")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--certificate", type=Path, required=True)
    p.add_argument("--matched-leadfield", type=Path, required=True)
    p.add_argument("--jacobian-manifest", type=Path, required=True)
    p.add_argument(
        "--population", type=Path, default=Path("data/derived/admissible_population_20261026")
    )
    p.add_argument("--seeds", default="")
    p.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    p.add_argument("--n-steps", type=int, default=1000)
    p.add_argument("--band", default="1,45")
    p.add_argument("--background-drive", type=float, default=0.5)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--kappa-star", type=float, default=0.05)
    p.add_argument("--k-windows", type=int, default=HBN_K_MEDIAN)
    p.add_argument(
        "--snr",
        type=float,
        default=40.0,
        help="the isotropic run's nominal SNR, for the comparison arm only",
    )
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def feature_sd(clean: np.ndarray, n_channels: int, k_windows: int) -> np.ndarray:
    """Per-feature noise SD from the predicted auto-spectra; zero marks a dead feature.

    ``clean`` is the model's CSD feature vector: real parts first, then imaginary,
    each ``[F, n_pairs]`` frequency-major with pairs ``triu_indices(C, C, 0)``.
    """
    rows, cols = np.triu_indices(n_channels, 0)
    n_pairs = rows.size
    n_freq = clean.size // (2 * n_pairs)
    if n_freq * 2 * n_pairs != clean.size:
        raise ValueError(f"feature vector of length {clean.size} is not 2*F*{n_pairs}")
    re = clean[: n_freq * n_pairs].reshape(n_freq, n_pairs)
    diag_pos = np.flatnonzero(rows == cols)
    auto = np.zeros((n_freq, n_channels))
    auto[:, rows[diag_pos]] = re[:, diag_pos]  # P_cc(f), real by construction
    if np.any(auto <= 0.0):
        raise ValueError("a predicted auto-spectrum is non-positive; cannot weight by it")
    pp = auto[:, rows] * auto[:, cols]  # P_ii P_jj, [F, n_pairs]
    var_re = np.where(rows == cols, pp / k_windows, pp / (2.0 * k_windows))
    var_im = np.where(rows == cols, 0.0, pp / (2.0 * k_windows))
    return np.concatenate([np.sqrt(var_re).reshape(-1), np.sqrt(var_im).reshape(-1)])


def _principal_angles(v_a: np.ndarray, v_b: np.ndarray) -> dict[str, float]:
    """Angles in degrees between the subspaces spanned by the columns of v_a, v_b."""
    s = np.linalg.svd(v_a.T @ v_b, compute_uv=False)
    ang = np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))
    return {
        "max_deg": float(ang.max()),
        "median_deg": float(np.median(ang)),
        "mean_deg": float(ang.mean()),
    }


def _top_row_concentration(jw: np.ndarray) -> float:
    """Fraction of ||J W||_F^2 carried by the largest 1 % of rows."""
    e = np.sum(jw**2, axis=1)
    n_top = max(1, int(round(0.01 * e.size)))
    return float(np.sort(e)[-n_top:].sum() / e.sum())


def _bounds(
    jw: np.ndarray,
    jdiff_w: np.ndarray,
    theta: np.ndarray,
    root: np.ndarray,
    sigma: float,
    ks: float,
) -> dict[str, Any]:
    """eta-form two-sided bounds; sigma = 1 when the rows are already whitened."""
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds

    _, s, vt = np.linalg.svd(jw, full_matrices=False)
    eps = max(float(np.linalg.norm(jdiff_w, 2)), FWD_REV_REL * float(np.linalg.norm(jw, "fro")))
    resolution = sigma * np.sqrt(1.0 / ks - 1.0)
    rows: dict[str, Any] = {}
    for name, fn in EI_ESTIMANDS.items():
        if name.startswith("log_tau"):
            continue
        cw = fn.raw_gradient(theta) * root
        rows[name] = eta_bounds(vt @ cw, s, sigma, eps, float(cw @ cw))
    return {
        "eps": eps,
        "eps_over_resolution_scale": eps / resolution,
        "decidable": bool(eps / resolution < DECIDABLE_FRACTION),
        "s_max": float(s[0]),
        "top_row_concentration": _top_row_concentration(jw),
        "v_top": vt[:SUBSPACE_K, :].T,
        "rows": rows,
    }


def run_draw(args: argparse.Namespace, seed: int, factor_dir: Path) -> dict[str, Any]:
    import torch

    from cmc_inverse.evaluation.fisher_information import theta_observable_at_raw
    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag
    from cmc_inverse.scripts import run_admissible_population as pop
    from cmc_inverse.scripts.run_jacobian_precision_audit import _build_at_seed

    jd = pop.jacobians_at_seed(args, seed)
    theta, n_regions = jd["theta_raw"], jd["n_regions"]
    root = 1.0 / np.sqrt(local_theta_prior_precision_diag(n_regions))
    ks = float(args.kappa_star)

    op = _build_at_seed(args, seed)
    model = op["make_model"](torch.float64)
    fs = 1000.0 / float(model.simulator.dt)
    with torch.no_grad():
        clean_t = theta_observable_at_raw(
            model=model,
            sample=op["sample"],
            theta_raw=torch.as_tensor(theta.reshape(-1), dtype=torch.float64),
            observable="csd",
            n_steps=int(args.n_steps),
            band=op["band"],
            fs=fs,
        )
    clean = clean_t.detach().cpu().numpy().astype(np.float64)
    n_channels = int(op["sample"].lead_field.shape[0])
    sd = feature_sd(clean, n_channels, int(args.k_windows))
    live = sd > 0.0

    j64, j32 = jd["j64"], jd["j32"]
    max_dead_row = float(np.abs(j64[~live, :]).max()) if (~live).any() else 0.0

    # isotropic arm, exactly the population convention
    sigma_iso = jd["signal_std"] / float(args.snr)
    iso = _bounds(j64 * root[None, :], (j32 - j64) * root[None, :], theta, root, sigma_iso, ks)
    # heteroscedastic arm: rows divided by their own SD, so the noise is unit variance
    w = (1.0 / sd[live])[:, None]
    het = _bounds(
        (j64[live, :] * root[None, :]) * w,
        ((j32 - j64)[live, :] * root[None, :]) * w,
        theta,
        root,
        1.0,
        ks,
    )

    # House convention (run_per_node_saturation): save the R factor of the UNWHITENED
    # Jacobian, so any diagonal prior can be applied later as R * root. Saving the
    # already-whitened factor makes a reader apply the prior twice, silently. The
    # heteroscedastic rows carry the noise weighting, which is not a prior, so those
    # keep w but drop root.
    np.savez_compressed(
        factor_dir / f"seed_{seed:05d}.npz",
        R_iso=np.asarray(np.linalg.qr(j64, mode="r")),
        Rdiff_iso=np.asarray(np.linalg.qr(j32 - j64, mode="r")),
        R_het=np.asarray(np.linalg.qr(j64[live, :] * w, mode="r")),
        Rdiff_het=np.asarray(np.linalg.qr((j32 - j64)[live, :] * w, mode="r")),
        root=root,
        theta_raw=theta,
        signal_std=jd["signal_std"],
        snr=float(args.snr),
        k_windows=int(args.k_windows),
        factor_convention="unwhitened: apply the prior as R * root",
    )

    angles = _principal_angles(iso.pop("v_top"), het.pop("v_top"))
    return {
        "seed": seed,
        "n_features": int(clean.size),
        "n_live_features": int(live.sum()),
        "n_dead_features": int((~live).sum()),
        "max_abs_jacobian_on_dead_rows": max_dead_row,
        "k_windows": int(args.k_windows),
        "feature_sd_dynamic_range_decades": float(np.log10(sd[live].max() / sd[live].min())),
        "principal_angles_top20": angles,
        "isotropic": iso,
        "heteroscedastic": het,
    }


def check_paths(args: argparse.Namespace) -> None:
    """Fail fast and loudly when the working directory is wrong.

    Every path default in this package is relative to the package root
    (``.../Inference_RS/cmc_inverse``), including ``--config`` and
    ``--population``. Run from the repository root instead and the inputs resolve
    to nothing: the per-draw loop then records a FileNotFoundError for each seed,
    or the seed list comes back empty and the script exits silently with
    "0 draw(s) selected". Both have happened. Check first.
    """
    required = {
        "--certificate": args.certificate,
        "--matched-leadfield": args.matched_leadfield,
        "--jacobian-manifest": args.jacobian_manifest,
        "--config": Path(str(args.config)),
        "--population": args.population,
    }
    missing = {flag: p for flag, p in required.items() if not Path(p).exists()}
    if missing:
        lines = "\n".join(f"  {flag}  ->  {p}" for flag, p in missing.items())
        raise SystemExit(
            f"these inputs do not exist from the current directory "
            f"({Path.cwd()}):\n{lines}\n\n"
            "Every default in this package is relative to the package root. Run:\n"
            "  cd cmc_inverse\n"
            "and repeat the command, or pass absolute paths."
        )
    seeds_dir = Path(args.population) / "seeds"
    if not seeds_dir.is_dir() or not any(seeds_dir.glob("seed_*.json")):
        raise SystemExit(
            f"{seeds_dir} holds no seed_*.json; --population must point at "
            "a finished run_admissible_population output."
        )


def _sha256(path: Path) -> str:
    from cmc_inverse.utils.config import resolve_config_path

    return hashlib.sha256(resolve_config_path(path).read_bytes()).hexdigest()


def manifest(args: argparse.Namespace) -> dict[str, Any]:
    here = Path(__file__).resolve().parent

    def git(*cmd: str) -> str:
        try:
            return subprocess.run(
                ["git", *cmd], capture_output=True, text=True, cwd=here, check=False
            ).stdout.strip()
        except OSError:
            return "unavailable"

    settings = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in vars(args).items()
        if k not in ("max_new", "out", "seeds")
    }
    return {
        "script": "run_heteroscedastic_population.py",
        "settings": settings,
        "script_sha256": {s: _sha256(here / s) for s in SCRIPTS if (here / s).exists()},
        "git_head": git("rev-parse", "HEAD"),
        "noise_model": "diagonal of the complex-Wishart (Whittle) covariance with "
        "the pseudo-covariance term dropped; that term is NOT small "
        "here, because the predicted coherence is exactly 1",
        "k_windows_source": "median 182 over 20 HBN resting recordings, 2 s windows, "
        "band 1-45 Hz (hbn_noise_anchor_band1_45_20260725)",
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    check_paths(args)
    seed_dir, factor_dir = args.out / "seeds", args.out / "factors"
    seed_dir.mkdir(parents=True, exist_ok=True)
    factor_dir.mkdir(parents=True, exist_ok=True)

    from cmc_inverse.scripts.run_box_floor_probe import set_self_connection_box_floor

    set_self_connection_box_floor(float(args.box_floor))

    man = manifest(args)
    mpath = args.out / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text())
        if old["settings"] != man["settings"] or old["script_sha256"] != man["script_sha256"]:
            raise SystemExit(
                f"{mpath} records different code or settings; refusing to "
                "mix versions in one folder. Use a new --out."
            )
    else:
        man["created_utc"] = datetime.now(timezone.utc).isoformat()
        mpath.write_text(json.dumps(man, indent=1))

    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    else:
        seeds = [
            int(json.loads(f.read_text())["seed"])
            for f in sorted((args.population / "seeds").glob("seed_*.json"))
            if json.loads(f.read_text())["gate"]["admissible"]
        ]
    print(f"{len(seeds)} admissible draw(s) selected; K = {args.k_windows}", flush=True)

    n_new = 0
    for seed in seeds:
        path = seed_dir / f"seed_{seed:05d}.json"
        if path.exists():
            continue
        if args.max_new is not None and n_new >= int(args.max_new):
            done = len(list(seed_dir.glob("seed_*.json")))
            print(
                f"paused: {done}/{len(seeds)} draws done. Rerun the same command to continue.",
                flush=True,
            )
            summarise(args)
            return 0
        n_new += 1
        t0 = time.time()
        try:
            rec = run_draw(args, seed, factor_dir)
        except Exception as exc:  # recorded, never silently dropped
            rec = {"seed": seed, "error": f"{type(exc).__name__}: {exc}"}
        rec["seconds"] = time.time() - t0
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(path)
        if "error" in rec:
            print(f"seed {seed:>4}  ERROR {rec['error']}", flush=True)
            continue
        gi = rec["isotropic"]["rows"]["log_gain_ratio"]
        gh = rec["heteroscedastic"]["rows"]["log_gain_ratio"]
        dec = "dec" if rec["heteroscedastic"]["decidable"] else "UNDEC"
        print(
            f"seed {seed:>4}  angles(top20) max {rec['principal_angles_top20']['max_deg']:5.1f} "
            f"med {rec['principal_angles_top20']['median_deg']:5.1f} deg  "
            f"het {dec} eps/res {rec['heteroscedastic']['eps_over_resolution_scale']:.2e}  "
            f"gain t-only as-computed {gi['target_only_as_computed']:.4f} -> "
            f"{gh['target_only_as_computed']:.4f} (bound {gh['target_only_lower']:.4f})  "
            f"full-prior UP {gi['full_prior_upper']:.4f} -> {gh['full_prior_upper']:.4f}  "
            f"{rec['seconds']:.0f} s",
            flush=True,
        )

    summarise(args)
    return 0


def summarise(args: argparse.Namespace) -> None:
    recs = [json.loads(p.read_text()) for p in sorted((args.out / "seeds").glob("seed_*.json"))]
    ok = [r for r in recs if "error" not in r]
    if not ok:
        return
    ks = float(args.kappa_star)
    names = list(ok[0]["isotropic"]["rows"])

    def q(v: list[float]) -> dict[str, float]:
        a = np.array(v, dtype=float)
        return {"min": float(a.min()), "median": float(np.median(a)), "max": float(a.max())}

    payload: dict[str, Any] = {
        "meta": {
            "script": "run_heteroscedastic_population.py",
            "n_draws": len(ok),
            "n_errors": len(recs) - len(ok),
            "kappa_star": ks,
            "k_windows": int(args.k_windows),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "principal_angles_top20_max_deg": q([r["principal_angles_top20"]["max_deg"] for r in ok]),
        "principal_angles_top20_median_deg": q(
            [r["principal_angles_top20"]["median_deg"] for r in ok]
        ),
        "feature_sd_dynamic_range_decades": q([r["feature_sd_dynamic_range_decades"] for r in ok]),
        "top_row_concentration": {
            "isotropic": q([r["isotropic"]["top_row_concentration"] for r in ok]),
            "heteroscedastic": q([r["heteroscedastic"]["top_row_concentration"] for r in ok]),
        },
        "decidable": {
            "isotropic": int(sum(r["isotropic"]["decidable"] for r in ok)),
            "heteroscedastic": int(sum(r["heteroscedastic"]["decidable"] for r in ok)),
        },
        "estimands": {},
    }
    for n in names:
        row: dict[str, Any] = {}
        for arm in ("isotropic", "heteroscedastic"):
            tl = [r[arm]["rows"][n]["target_only_lower"] for r in ok]
            fu = [r[arm]["rows"][n]["full_prior_upper"] for r in ok]
            fl = [r[arm]["rows"][n]["full_prior_lower"] for r in ok]
            ac = [r[arm]["rows"][n]["target_only_as_computed"] for r in ok]
            row[arm] = {
                "target_only_lower": q(tl),
                "target_only_as_computed": q(ac),
                "n_target_only_le_kstar": int(np.sum(np.array(tl) <= ks)),
                "n_target_only_as_computed_le_kstar": int(np.sum(np.array(ac) <= ks)),
                "full_prior_upper": q(fu),
                "n_full_prior_upper_le_kstar": int(np.sum(np.array(fu) <= ks)),
                "max_interval_width": float(np.max(np.array(fu) - np.array(fl))),
            }
            dec_arm = [r for r in ok if r[arm]["decidable"]]
            row[arm]["decidable_only"] = {
                "n": len(dec_arm),
                "n_target_only_le_kstar": int(
                    sum(r[arm]["rows"][n]["target_only_lower"] <= ks for r in dec_arm)
                ),
                "n_full_prior_upper_le_kstar": int(
                    sum(r[arm]["rows"][n]["full_prior_upper"] <= ks for r in dec_arm)
                ),
            }
        payload["estimands"][n] = row
    (args.out / "heteroscedastic.json").write_text(json.dumps(payload, indent=1))

    a = payload["principal_angles_top20_max_deg"]
    print(f"\n{len(ok)} draws ({len(recs) - len(ok)} errors), K = {args.k_windows}")
    print(
        f"principal angles, top-{SUBSPACE_K} right singular subspaces, isotropic vs "
        f"heteroscedastic: max per draw min {a['min']:.1f} median {a['median']:.1f} "
        f"max {a['max']:.1f} deg"
    )
    c = payload["top_row_concentration"]
    print(
        f"share of ||JW||_F^2 in the largest 1 % of rows: isotropic median "
        f"{c['isotropic']['median']:.3f}, heteroscedastic median "
        f"{c['heteroscedastic']['median']:.3f}"
    )
    print(
        f"decidable: isotropic {payload['decidable']['isotropic']}/{len(ok)}, "
        f"heteroscedastic {payload['decidable']['heteroscedastic']}/{len(ok)}"
    )
    print(
        f"\n{'estimand':38s} {'t-only iso':>11s} {'t-only het':>11s} "
        f"{'fullUP iso':>11s} {'fullUP het':>11s} {'pos iso/het':>12s}"
    )
    for n in names:
        i, h = payload["estimands"][n]["isotropic"], payload["estimands"][n]["heteroscedastic"]
        print(
            f"{n:38s} {i['target_only_lower']['median']:11.4f} "
            f"{h['target_only_lower']['median']:11.4f} "
            f"{i['full_prior_upper']['median']:11.4f} "
            f"{h['full_prior_upper']['median']:11.4f} "
            f"{i['n_full_prior_upper_le_kstar']:5d}/{h['n_full_prior_upper_le_kstar']:<6d}"
        )
    print(
        "\nlarge angles => the paper's directional claims are conditional on a noise "
        "model it cannot defend; small angles => point 2 is answered by measurement."
    )
    print(
        "WARNING: reweighting the rows also reweights the Jacobian error, so a low "
        "target-only BOUND in the heteroscedastic arm may only mean the draw became "
        "undecidable. Read the as-computed column and the decidable counts, and run "
        "run_jacobian_precision_audit first so eps is not float32 round-off."
    )


if __name__ == "__main__":
    raise SystemExit(main())
