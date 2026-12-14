"""How accurate is the float64 Jacobian? (Phase B.1)

Why this exists
---------------
Every bound in the paper uses the float64 Jacobian J64, but the per-draw error
budget it is given is

    eps = max( ||(J32 - J64) W||_2 ,  2.26e-6 ||J64 W||_F ),

both of which measure *float32* round-off. The float64 Jacobian's own error has
never been measured. Consequences, all verified from the saved factors:

* the two-sided rigorous interval on the full-prior kappa is up to 0.21 wide, and
  its width correlates with eps/resolution at Spearman 0.71 to 0.94, so eps is
  what makes the interval uninformative;
* 28 of 169 admissible draws are called "undecidable" purely because eps exceeds
  0.1 of the resolution scale. Their eps/resolution runs from 0.12 to 571 on a
  smooth continuum, so the cut-off is a convention on a tail, not a gap;
* the sentence "the simulator's sensitivities are accurate to about six
  significant figures" describes float32, not what the bounds use.

If the float64 error is smaller by the ratio of machine epsilons (about 2e-9),
every eps/resolution above collapses below 1e-6, all 28 draws become decidable,
and every two-sided interval closes. That is the single cheapest way to make the
paper's positive verdicts rigorous.

What is measured, and what it is not
------------------------------------
There is no extended-precision route on this platform (torch has no float128;
numpy's longdouble is float64 on arm64), so this does not produce a *bound*. It
produces the same kind of object the float32 comparison produced: a measured
discrepancy between two routes that agree in exact arithmetic and differ only in
floating-point accumulation. Report it as an accumulation-order sensitivity, never
as a rigorous error bound.

Routes, all float64, all computing the same mathematical object:

* ``base``      the production route (``torch.func.jacfwd``, default threads);
* ``threads1``  jacfwd with ``torch.set_num_threads(1)``;
* ``permuted``  jacfwd on a permuted parameter order, unpermuted afterwards;
* ``rev_rows``  reverse-mode float64 on a random subset of output rows.

**Measured 2026-11-14: ``threads1`` and ``permuted`` are bit-identical to ``base``
at every draw tested, so they have no sensitivity and are kept only as evidence of
that.** Permuting the tangent batch does not change the scalar operation sequence
within each tangent, and the matmuls here (8x8 bmm, 16x8 lead field) are too small
for the thread count to change any reduction order, while the 1000-step loop is
sequential. Only ``rev_rows`` exercises genuinely different arithmetic: tangent
propagation against adjoint accumulation. It is therefore on by default.

Reverse mode over all 11968 rows did not finish in 10 minutes in testing, so the
full route is not offered. The subset cost is about 0.44 s per row. The stable
quantity it yields is the **relative** Frobenius error on those rows, which 32 rows
already pins; ``eps_64`` is that relative error times the full ``||J W||_F``, which
is conservative because the spectral norm never exceeds the Frobenius norm.

First measurement, seed 11, 32 rows: float32 relative error 2.33e-6, float64
relative error **4.06e-15**, a reduction of 5.7e8 against the machine-epsilon
prediction of 5.4e8. At that ratio every eps/resolution in the population falls
below 1e-6, all 28 "undecidable" draws become decidable with about six orders of
margin, and every two-sided interval closes.

What forward-versus-reverse does NOT measure: anything both schemes share. The
Euler discretisation's O(dt) truncation error is identical in both, and rightly
excluded, because the object the paper's bounds are about is the Jacobian of the
discretised model it defines, not of the underlying ODE.

For each draw the script reports every pairwise ``||(J_a - J_b) W||_2``, takes
eps_64 as the maximum, and recomputes under both eps_32 and eps_64: the
eps/resolution ratio, decidability, and the rigorous two-sided eta-form bounds of
``analyse_eta_bounds`` for the six E/I ratios.

Cost
----
One extra float64 Jacobian per enabled route, each about the cost of the
production one (measured: 7 s per draw for float32 + float64 together, so roughly
3 to 4 s per Jacobian). With the three cheap routes, under 15 s per draw. Run it
on a handful of draws first (``--seeds 11,161,177,201``), then on the full set.
``rev_rows`` is the expensive option: budget minutes per draw and keep the subset
small.

Usage
-----
    caffeinate -i python -m cmc_inverse.scripts.run_jacobian_precision_audit \
      --certificate data/derived/channel_certificate_20260804/channel_certificate.json \
      --matched-leadfield data/derived/matched_leadfield_20260804 \
      --jacobian-manifest \
        data/derived/matched_jacobian_20260804/matched_jacobian_manifest.json \
      --out outputs/jacobian_precision_$(date +%Y%m%d) \
      --seeds 11,161,177,201 2>&1 | tee -a jacobian_precision.log

Then the whole decidable set, resumable:

    caffeinate -i python -m cmc_inverse.scripts.run_jacobian_precision_audit \
      ... --out outputs/jacobian_precision_$(date +%Y%m%d) --max-new 40

One JSON per draw; rerunning the same command skips finished draws.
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

FWD_REV_REL = 2.26e-6  # the extrapolated float32 term, as in the population run
DECIDABLE_FRACTION = 0.10  # the population run's cut-off, unchanged
SCRIPTS = ("run_jacobian_precision_audit.py", "run_admissible_population.py")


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
    p.add_argument(
        "--seeds",
        default="",
        help="comma-separated seeds; default: all admissible draws, decidable or not",
    )
    p.add_argument(
        "--only-decidable",
        action="store_true",
        help="restrict to the 141 decidable draws (default: all 169 admissible, "
        "because the 28 undecidable ones are the point)",
    )
    # identical to run_admissible_population's defaults so the Jacobian matches
    p.add_argument("--config", default="cmc_inverse/configs/small_synthetic.yaml")
    p.add_argument("--n-steps", type=int, default=1000)
    p.add_argument("--band", default="1,45")
    p.add_argument("--background-drive", type=float, default=0.5)
    p.add_argument("--box-floor", type=float, default=0.1)
    p.add_argument("--kappa-star", type=float, default=0.05)
    p.add_argument(
        "--rev-rows",
        type=int,
        default=32,
        help="reverse-mode float64 on this many random output rows; the only "
        "route with any sensitivity, about 0.44 s per row. 0 disables it, "
        "which makes eps_64 identically zero and meaningless.",
    )
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


# --------------------------------------------------------------------------- routes


def _build_at_seed(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """Model, sample and theta at one draw: everything the routes share."""
    from argparse import Namespace
    from dataclasses import replace

    import torch

    from cmc_inverse.inverse.model import InverseModel
    from cmc_inverse.scripts.run_admissible_population import SELF_GAIN
    from cmc_inverse.scripts.run_b3_laplace_map_contrasts import resolve_b3_lead_fields
    from cmc_inverse.scripts.run_eic_stage0 import _theta_raw_from_sample
    from cmc_inverse.scripts.run_matched_jacobian import install_operating_point
    from cmc_inverse.training.simulate import simulate_batch
    from cmc_inverse.utils.config import load_config, make_simulation_config

    install_operating_point(background_drive=float(args.background_drive), self_gain=SELF_GAIN)
    cfg = load_config(str(args.config))
    sim_cfg = replace(make_simulation_config(cfg), n_steps=int(args.n_steps), noise_std=0.0)
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    samples = simulate_batch(sim_cfg, 1, rng)
    n_regions = int(samples[0].sc.shape[0])
    geometry = Namespace(
        lead_field_provider="matched-bem",
        lead_field_reference="none",
        lead_field_scale="none",
        bem_metadata_output=None,
        channel_certificate=args.certificate,
        matched_leadfield=args.matched_leadfield,
        jacobian_manifest=args.jacobian_manifest,
        background_drive=float(args.background_drive),
        self_gain=SELF_GAIN,
    )
    lead_fields, _ = resolve_b3_lead_fields(args=geometry, samples=samples, n_regions=n_regions)
    sample = replace(samples[0], lead_field=lead_fields[0])
    theta_raw = _theta_raw_from_sample(sample)
    lo, hi = (float(v) for v in str(args.band).split(","))

    def make_model(dtype: "torch.dtype") -> Any:
        m = InverseModel.from_config(
            cfg, lead_field=sample.lead_field, n_sim_steps=int(args.n_steps), dt=sim_cfg.dt
        )
        m.eval()
        m.simulator.to(dtype)
        m.forward_model.to(dtype)
        return m

    return {
        "cfg": cfg,
        "sample": sample,
        "theta_raw": theta_raw,
        "n_regions": n_regions,
        "band": (lo, hi),
        "make_model": make_model,
        "dt": sim_cfg.dt,
    }


def _jacobian(
    op: dict[str, Any],
    args: argparse.Namespace,
    *,
    dtype: Any,
    perm: np.ndarray | None = None,
    threads: int | None = None,
    rows: np.ndarray | None = None,
) -> np.ndarray:
    """One Jacobian, [m, p], float64 numpy, by one of the routes."""
    import torch

    from cmc_inverse.evaluation.fisher_information import (
        compute_theta_fim_at_raw,
        theta_observable_at_raw,
    )

    old_threads = torch.get_num_threads()
    if threads is not None:
        torch.set_num_threads(int(threads))
    try:
        model = op["make_model"](dtype)
        fs = 1000.0 / float(model.simulator.dt)
        theta_flat = op["theta_raw"].reshape(-1)
        p = theta_flat.size

        if rows is not None:  # reverse mode on a subset of output rows
            idx = torch.as_tensor(rows, dtype=torch.long)
            theta_t = torch.as_tensor(theta_flat, dtype=dtype).requires_grad_(True)

            def obs_subset(tv: "torch.Tensor") -> "torch.Tensor":
                full = theta_observable_at_raw(
                    model=model,
                    sample=op["sample"],
                    theta_raw=tv,
                    observable="csd",
                    n_steps=int(args.n_steps),
                    band=op["band"],
                    fs=fs,
                )
                return full[idx]

            jac = torch.autograd.functional.jacobian(  # type: ignore[no-untyped-call]
                obs_subset, theta_t, strict=False, vectorize=False
            )
            out_sub: np.ndarray = jac.detach().cpu().numpy().astype(np.float64)
            return out_sub.reshape(-1, p)

        if perm is not None:  # forward mode with a permuted parameter order
            inv = np.argsort(perm)
            theta_perm = torch.as_tensor(theta_flat[perm], dtype=dtype)
            ip = torch.as_tensor(inv, dtype=torch.long)

            def obs_perm(tv: "torch.Tensor") -> "torch.Tensor":
                return theta_observable_at_raw(
                    model=model,
                    sample=op["sample"],
                    theta_raw=tv[ip],
                    observable="csd",
                    n_steps=int(args.n_steps),
                    band=op["band"],
                    fs=fs,
                )

            jac = torch.func.jacfwd(obs_perm)(theta_perm)  # type: ignore[attr-defined]
            j: np.ndarray = jac.detach().cpu().numpy().astype(np.float64)
            return j.reshape(-1, p)[:, inv]  # undo the permutation of the columns

        _, jac = compute_theta_fim_at_raw(
            model=model,
            sample=op["sample"],
            theta_raw=torch.as_tensor(theta_flat, dtype=dtype),
            observable="csd",
            n_steps=int(args.n_steps),
            band=op["band"],
            fs=fs,
            jacobian_mode="forward",
            dtype=dtype,
            return_jacobian=True,
        )
        out: np.ndarray = jac.detach().cpu().numpy().astype(np.float64)
        return out.reshape(-1, p)
    finally:
        torch.set_num_threads(old_threads)


def _signal_std(op: dict[str, Any], args: argparse.Namespace) -> float:
    """The population convention: SD across features of the clean float64 CSD."""
    import torch

    from cmc_inverse.evaluation.fisher_information import theta_observable_at_raw

    model = op["make_model"](torch.float64)
    fs = 1000.0 / float(model.simulator.dt)
    with torch.no_grad():
        clean = theta_observable_at_raw(
            model=model,
            sample=op["sample"],
            theta_raw=torch.as_tensor(op["theta_raw"].reshape(-1), dtype=torch.float64),
            observable="csd",
            n_steps=int(args.n_steps),
            band=op["band"],
            fs=fs,
        )
    c = clean.detach().cpu().numpy().astype(np.float64)
    return float(np.sqrt(np.mean((c - c.mean()) ** 2)))


# --------------------------------------------------------------------------- bounds


def _bounds_at_eps(
    root: np.ndarray, j64: np.ndarray, theta: np.ndarray, sigma: float, eps: float, ks: float
) -> dict[str, Any]:
    """eta-form two-sided bounds for the six E/I ratios at one error budget."""
    from cmc_inverse.evaluation.log_contrasts import EI_ESTIMANDS
    from cmc_inverse.scripts.analyse_eta_bounds import eta_bounds

    jw = j64 * root[None, :]
    _, s, vt = np.linalg.svd(jw, full_matrices=False)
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
        "n_identified_full_prior_upper": int(
            sum(1 for r in rows.values() if r["full_prior_upper"] <= ks)
        ),
        "rows": rows,
    }


def run_draw(args: argparse.Namespace, seed: int) -> dict[str, Any]:
    import torch

    from cmc_inverse.evaluation.prior_collapse import local_theta_prior_precision_diag

    op = _build_at_seed(args, seed)
    theta, n_regions = op["theta_raw"], op["n_regions"]
    root = 1.0 / np.sqrt(local_theta_prior_precision_diag(n_regions))
    rng = np.random.default_rng(10_000 + seed)

    routes: dict[str, np.ndarray] = {}
    timing: dict[str, float] = {}
    for name, kw in (
        ("base", {}),
        ("threads1", {"threads": 1}),
        ("permuted", {"perm": rng.permutation(theta.size)}),
    ):
        t0 = time.time()
        routes[name] = _jacobian(op, args, dtype=torch.float64, **kw)
        timing[name] = time.time() - t0
    m, p = routes["base"].shape

    t0 = time.time()
    j32 = _jacobian(op, args, dtype=torch.float32)
    timing["float32"] = time.time() - t0

    rev_rows: np.ndarray | None = None
    if int(args.rev_rows) > 0:
        rev_rows = np.sort(rng.choice(m, size=min(int(args.rev_rows), m), replace=False))
        t0 = time.time()
        routes["rev_rows"] = _jacobian(op, args, dtype=torch.float64, rows=rev_rows)
        timing["rev_rows"] = time.time() - t0

    def spec(d: np.ndarray) -> float:
        return float(np.linalg.norm(d * root[None, :], 2))

    jw = routes["base"] * root[None, :]
    fro_jw = float(np.linalg.norm(jw, "fro"))

    pairs: dict[str, dict[str, float]] = {}
    full_names = [n for n in routes if n != "rev_rows"]
    for i, a in enumerate(full_names):
        for b in full_names[i + 1 :]:
            d = routes[a] - routes[b]
            pairs[f"{a}-{b}"] = {
                "spectral": spec(d),
                "rel_frobenius": float(np.linalg.norm(d * root[None, :]) / fro_jw),
            }
    if rev_rows is not None:
        d = routes["rev_rows"] - routes["base"][rev_rows, :]
        fro_sub = float(np.linalg.norm(d * root[None, :]))
        pairs["rev_rows-base"] = {
            "spectral_on_subset": spec(d),
            "rel_frobenius_on_subset": fro_sub / float(np.linalg.norm(jw[rev_rows, :], "fro")),
            "estimated_full_frobenius": fro_sub * float(np.sqrt(m / rev_rows.size)),
            "n_rows": int(rev_rows.size),
        }

    # the forward-mode variants are bit-identical in practice; keep their spectral
    # norms as evidence, but take eps_64 from the reverse-mode comparison, which is
    # the only route whose arithmetic actually differs.
    eps64_forward_only = max(v["spectral"] for k, v in pairs.items() if "spectral" in v)
    rel64 = pairs.get("rev_rows-base", {}).get("rel_frobenius_on_subset")
    eps64_from_reverse = float(rel64) * fro_jw if rel64 is not None else 0.0
    eps64_with_floor = max(eps64_forward_only, eps64_from_reverse)
    eps32_measured = spec(j32 - routes["base"])
    eps32_extrapolated = FWD_REV_REL * fro_jw
    eps32 = max(eps32_measured, eps32_extrapolated)

    sigma = _signal_std(op, args) / 40.0
    ks = float(args.kappa_star)
    stored = json.loads((args.population / "seeds" / f"seed_{seed:05d}.json").read_text())

    return {
        "seed": seed,
        "m": int(m),
        "p": int(p),
        "sigma": sigma,
        "s_max": float(np.linalg.norm(jw, 2)),
        "fro_jw": fro_jw,
        "route_seconds": timing,
        "pairwise": pairs,
        "eps_32_measured": eps32_measured,
        "eps_32_extrapolated": eps32_extrapolated,
        "eps_32": eps32,
        "eps_32_relative": eps32 / fro_jw,
        "eps_64": eps64_with_floor,
        "eps_64_relative": eps64_with_floor / fro_jw,
        "eps_64_from_forward_variants_only": eps64_forward_only,
        "eps_64_from_reverse_mode": eps64_from_reverse,
        "forward_variants_bit_identical": bool(eps64_forward_only == 0.0),
        "ratio_eps32_over_eps64": float(eps32 / eps64_with_floor)
        if eps64_with_floor > 0
        else float("inf"),
        "stored_eps": stored["certificate"]["eps"],
        "stored_eps_over_resolution_scale": stored["certificate"]["eps_over_resolution_scale"],
        "stored_decidable": bool(stored["certificate"]["numerically_decidable"]),
        "at_eps_32": _bounds_at_eps(root, routes["base"], theta, sigma, eps32, ks),
        "at_eps_64": _bounds_at_eps(root, routes["base"], theta, sigma, eps64_with_floor, ks),
    }


# --------------------------------------------------------------------------- driver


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
        "script": "run_jacobian_precision_audit.py",
        "settings": settings,
        "script_sha256": {s: _sha256(here / s) for s in SCRIPTS if (here / s).exists()},
        "git_head": git("rev-parse", "HEAD"),
        "epistemic_status": "eps_64 is an accumulation-order sensitivity measured "
        "between float64 routes that agree in exact arithmetic. "
        "It is NOT a rigorous error bound. No extended-precision "
        "route exists on this platform.",
    }


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    check_paths(args)
    seed_dir = args.out / "seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)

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
        seeds = []
        for f in sorted((args.population / "seeds").glob("seed_*.json")):
            r = json.loads(f.read_text())
            if not r["gate"]["admissible"]:
                continue
            dec = r["certificate"]["eps_over_resolution_scale"] < DECIDABLE_FRACTION
            if args.only_decidable and not dec:
                continue
            seeds.append(int(r["seed"]))
    print(f"{len(seeds)} draw(s) selected; rev_rows={args.rev_rows}", flush=True)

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
            rec = run_draw(args, seed)
        except Exception as exc:  # recorded, never silently dropped
            rec = {"seed": seed, "error": f"{type(exc).__name__}: {exc}"}
        rec["seconds"] = time.time() - t0
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(path)
        if "error" in rec:
            print(f"seed {seed:>4}  ERROR {rec['error']}", flush=True)
            continue
        print(
            f"seed {seed:>4}  eps32 {rec['eps_32']:.3e}  eps64 {rec['eps_64']:.3e}  "
            f"ratio {rec['ratio_eps32_over_eps64']:.2e}  "
            f"eps/res {rec['at_eps_32']['eps_over_resolution_scale']:.2e} -> "
            f"{rec['at_eps_64']['eps_over_resolution_scale']:.2e}  "
            f"decidable {rec['at_eps_32']['decidable']} -> "
            f"{rec['at_eps_64']['decidable']}  {rec['seconds']:.0f} s",
            flush=True,
        )

    summarise(args)
    return 0


def summarise(args: argparse.Namespace) -> None:
    recs = [json.loads(p.read_text()) for p in sorted((args.out / "seeds").glob("seed_*.json"))]
    ok = [r for r in recs if "error" not in r]
    if not ok:
        return
    ratio = np.array([r["ratio_eps32_over_eps64"] for r in ok])
    finite = ratio[np.isfinite(ratio)]
    rel32 = np.array([r.get("eps_32_relative", np.nan) for r in ok])
    rel64 = np.array([r.get("eps_64_relative", np.nan) for r in ok])
    r32 = np.array([r["at_eps_32"]["eps_over_resolution_scale"] for r in ok])
    r64 = np.array([r["at_eps_64"]["eps_over_resolution_scale"] for r in ok])
    names = list(ok[0]["at_eps_64"]["rows"])
    payload: dict[str, Any] = {
        "meta": {
            "script": "run_jacobian_precision_audit.py",
            "n_draws": len(ok),
            "n_errors": len(recs) - len(ok),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "relative_error": {
            "float32_median": float(np.nanmedian(rel32)),
            "float64_median": float(np.nanmedian(rel64)),
            "float64_max": float(np.nanmax(rel64)),
            "machine_epsilon_ratio_prediction": 2.0**-52 / 2.0**-23,
            "n_forward_variants_bit_identical": int(
                sum(bool(r.get("forward_variants_bit_identical")) for r in ok)
            ),
        },
        "eps_ratio": {
            "median": float(np.median(finite)) if finite.size else None,
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
            "n_eps64_exactly_zero": int(np.sum(~np.isfinite(ratio))),
        },
        "decidability": {
            "n_decidable_at_eps32": int(np.sum(r32 < DECIDABLE_FRACTION)),
            "n_decidable_at_eps64": int(np.sum(r64 < DECIDABLE_FRACTION)),
            "max_eps_over_resolution_at_eps64": float(r64.max()),
        },
        "interval_width": {},
        "positive_verdicts": {},
    }
    for n in names:
        w32 = np.array(
            [
                r["at_eps_32"]["rows"][n]["full_prior_upper"]
                - r["at_eps_32"]["rows"][n]["full_prior_lower"]
                for r in ok
            ]
        )
        w64 = np.array(
            [
                r["at_eps_64"]["rows"][n]["full_prior_upper"]
                - r["at_eps_64"]["rows"][n]["full_prior_lower"]
                for r in ok
            ]
        )
        payload["interval_width"][n] = {
            "median_at_eps32": float(np.median(w32)),
            "max_at_eps32": float(w32.max()),
            "median_at_eps64": float(np.median(w64)),
            "max_at_eps64": float(w64.max()),
        }
        ks = float(args.kappa_star)
        payload["positive_verdicts"][n] = {
            "n_full_prior_upper_le_kstar_at_eps32": int(
                np.sum([r["at_eps_32"]["rows"][n]["full_prior_upper"] <= ks for r in ok])
            ),
            "n_full_prior_upper_le_kstar_at_eps64": int(
                np.sum([r["at_eps_64"]["rows"][n]["full_prior_upper"] <= ks for r in ok])
            ),
            "n_target_only_lower_le_kstar_at_eps64": int(
                np.sum([r["at_eps_64"]["rows"][n]["target_only_lower"] <= ks for r in ok])
            ),
        }
    (args.out / "jacobian_precision.json").write_text(json.dumps(payload, indent=1))

    print(f"\n{len(ok)} draws ({len(recs) - len(ok)} errors)")
    rl = payload["relative_error"]
    print(
        f"relative Jacobian error: float32 median {rl['float32_median']:.2e}, "
        f"float64 median {rl['float64_median']:.2e} (max {rl['float64_max']:.2e}); "
        f"machine-epsilon ratio predicts {rl['machine_epsilon_ratio_prediction']:.2e}"
    )
    if rl["n_forward_variants_bit_identical"]:
        print(
            f"the forward-mode variants were bit-identical at "
            f"{rl['n_forward_variants_bit_identical']}/{len(ok)} draws: no sensitivity, "
            f"eps_64 comes from the reverse-mode comparison alone"
        )
    e = payload["eps_ratio"]
    if e["median"] is not None:
        print(
            f"eps_32 / eps_64: median {e['median']:.2e}  range "
            f"[{e['min']:.2e}, {e['max']:.2e}]  (eps_64 == 0 at "
            f"{e['n_eps64_exactly_zero']} draws)"
        )
    d = payload["decidability"]
    print(
        f"decidable: {d['n_decidable_at_eps32']}/{len(ok)} at eps_32  ->  "
        f"{d['n_decidable_at_eps64']}/{len(ok)} at eps_64  "
        f"(worst eps/res at eps_64: {d['max_eps_over_resolution_at_eps64']:.2e})"
    )
    print(f"\n{'estimand':38s} {'width@32':>10s} {'width@64':>10s} {'pos@32':>7s} {'pos@64':>7s}")
    for n in names:
        w = payload["interval_width"][n]
        v = payload["positive_verdicts"][n]
        print(
            f"{n:38s} {w['max_at_eps32']:10.2e} {w['max_at_eps64']:10.2e} "
            f"{v['n_full_prior_upper_le_kstar_at_eps32']:7d} "
            f"{v['n_full_prior_upper_le_kstar_at_eps64']:7d}"
        )
    print("\nreminder: eps_64 is an accumulation-order sensitivity, not a bound.")


if __name__ == "__main__":
    raise SystemExit(main())
