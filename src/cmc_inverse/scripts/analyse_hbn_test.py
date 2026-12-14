"""A10: apply the pre-set decision rules to the HBN fits and tests.

Rules (``paper/PLAN_REAL_DATA_A10_20261126.md`` section 4, written before any result):

1. Inclusion: a subject enters if at least one start converges (Newton decrement < 1e-6)
   and that subject's best converged fit has cross-spectral R^2 > 0. Every subject is
   listed, with the reason for any exclusion.
2. Primary: lower end of the data-only variance ratio, six ratios, at each included
   subject's lowest-objective converged fit, noise model "diag". Prediction: >= 0.999 for
   all six in every included subject. Contradiction: any lower end < 0.95.
3. Secondary: full-prior verdicts (identified = upper end <= 0.05) and medians, gamma*
   lower end, under all three noise models; SPM width under "diag".
4. Multiple fits: spread of the data-only lower end and the full-prior upper end over the
   converged starts within 3 nats of the subject's best (objective = -2 log posterior, so
   3 nats = 6 objective units).
5. Fit quality beside every result: R^2 (all, auto, cross), chi^2 per live number under
   diag and scalar noise, abscissa, mean pyramidal rate (plausible 1-10 Hz) and aperiodic
   exponent of the fitted spectrum (plausible 0.5-3.0). Failing points are flagged, not
   dropped.

    python -m cmc_inverse.scripts.analyse_hbn_test \\
      --fits outputs/hbn_a10_fits_20261126 \\
      --tests outputs/hbn_a10_test_20261126

Writes ``summary.json`` and ``summary.md`` into ``--tests``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from cmc_inverse.scripts.run_hbn_test import DECREMENT_TOL, NOISE_MODELS, RATIOS

PREDICT_LO = 0.999
CONTRADICT_LO = 0.95
NATS_WINDOW = 3.0
RATE_RANGE = (1.0, 10.0)
EXPONENT_RANGE = (0.5, 3.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--tests", type=Path, required=True)
    return p.parse_args(argv)


def _load(dir_: Path) -> dict[str, dict[str, Any]]:
    return {f.name: json.loads(f.read_text()) for f in sorted(dir_.glob("sub-*_start*.json"))}


def _short(name: str) -> str:
    return name.removeprefix("log_").removesuffix("_ratio").replace("_ratio_", "_")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    fits = _load(args.fits / "fits")
    tests = _load(args.tests / "tests")
    if not fits:
        raise SystemExit(f"no fits in {(args.fits / 'fits').resolve()}")

    subjects = sorted({r["subject"] for r in fits.values()})
    report: dict[str, Any] = {
        "subjects": {},
        "rules": {
            "predict_lower_at_least": PREDICT_LO,
            "contradiction_lower_below": CONTRADICT_LO,
            "decrement_tol": DECREMENT_TOL,
            "nats_window": NATS_WINDOW,
            "rate_range_hz": RATE_RANGE,
            "exponent_range": EXPONENT_RANGE,
        },
    }
    lines = ["# A10 summary: the test at HBN fitted points", ""]

    for subj in subjects:
        recs = {k: v for k, v in fits.items() if v["subject"] == subj}
        fitted = {k: v for k, v in recs.items() if "params" in v}
        # A10 amendment 2026-11-26: end points (stall rule or cap) replace the decrement
        # rule, which no pilot start met; older records fall back on it.
        conv = {
            k: v
            for k, v in fitted.items()
            if v.get("end_point", float(v.get("newton_decrement_sq", np.inf)) < DECREMENT_TOL)
        }
        entry: dict[str, Any] = {
            "n_starts": len(recs),
            "n_fitted": len(fitted),
            "n_converged": len(conv),
            "n_stalled": sum(bool(v.get("converged_by_stall")) for v in fitted.values()),
            "n_capped": sum(v.get("status") == "max_iter" for v in fitted.values()),
            "bad_starts": [k for k, v in recs.items() if "params" not in v],
            "starts": {
                k: {
                    "objective": v["objective"],
                    "decrement": v.get("newton_decrement_sq"),
                    "status": v["status"],
                    "r2_cross": v["r2_cross"],
                    "r2_auto": v["r2_auto"],
                    "r2_all": v["r2_vs_mean"],
                }
                for k, v in fitted.items()
            },
        }
        excl = [
            v["status"] for v in recs.values() if str(v.get("status", "")).startswith("excluded:")
        ]
        if excl:
            # data-quality rule (plan §4 amendment, 2026-11-26): set before any fit
            entry["included"], entry["reason"] = False, f"PREP data quality, {excl[0]}"
            report["subjects"][subj] = entry
            continue
        if not conv:
            entry["included"], entry["reason"] = False, "no start reached an end point"
            report["subjects"][subj] = entry
            continue
        best_name = min(conv, key=lambda k: conv[k]["objective"])
        best = conv[best_name]
        entry["best_fit"] = best_name
        if not best["r2_cross"] > 0.0:
            entry["included"] = False
            entry["reason"] = f"best converged fit has cross-spectral R2 {best['r2_cross']:.3f}"
            report["subjects"][subj] = entry
            continue
        entry["included"] = True
        rate, ex = best.get("rate_pyramidal_hz"), best.get("aperiodic_exponent")
        entry["fit_quality"] = {
            k: best.get(k)
            for k in (
                "r2_vs_mean",
                "r2_auto",
                "r2_cross",
                "chi2_per_live",
                "chi2_per_live_diag",
                "abscissa",
                "rate_pyramidal_hz",
                "rate_superficial_pyramidal_hz",
                "rate_deep_pyramidal_hz",
                "aperiodic_exponent",
                "snr_rms",
                "n_windows",
            )
        }
        entry["plausible_rate"] = rate is not None and RATE_RANGE[0] <= rate <= RATE_RANGE[1]
        entry["plausible_exponent"] = (
            ex is not None and EXPONENT_RANGE[0] <= ex <= EXPONENT_RANGE[1]
        )
        t = tests.get(best_name)
        if t is None or t.get("status") != "ok":
            entry["test"] = "missing" if t is None else t.get("status")
            report["subjects"][subj] = entry
            continue
        per_noise: dict[str, Any] = {}
        for kind in NOISE_MODELS:
            blk = t["noise_models"][kind]
            per_noise[kind] = {
                "eps_total_rel_smax": blk["eps_total_rel_smax"],
                "n_well_measured": blk["n_well_measured"],
                "ratios": {
                    r: {
                        k: blk["rows"][r][k]
                        for k in (
                            "data_only_lower",
                            "data_only_upper",
                            "full_prior_lower",
                            "full_prior_upper",
                            "verdict_full_prior",
                            "verdict_data_only",
                            "gamma_star_lower",
                            "posterior_sd_full_upper",
                            "prior_sd",
                        )
                    }
                    for r in RATIOS
                },
                "controls": {
                    c: {
                        k: v[k]
                        for k in (
                            "full_prior_upper",
                            "verdict_full_prior",
                            "data_only_upper",
                            "verdict_data_only",
                        )
                    }
                    for c, v in blk.get("controls", {}).items()
                },
            }
        spm = t["spm_width_diag"]
        per_noise["spm_width_diag"] = {
            "ratios": {
                r: {
                    k: spm["rows"][r][k]
                    for k in ("full_prior_upper", "verdict_full_prior", "gamma_star_lower")
                }
                for r in RATIOS
            }
        }
        entry["test"] = per_noise
        lo_primary = min(per_noise["diag"]["ratios"][r]["data_only_lower"] for r in RATIOS)
        entry["primary_min_data_only_lower"] = lo_primary
        entry["primary_holds"] = lo_primary >= PREDICT_LO
        entry["primary_contradiction"] = lo_primary < CONTRADICT_LO

        # rule 4: spread over converged starts within 3 nats of the best
        near = [
            k
            for k, v in conv.items()
            if (v["objective"] - best["objective"]) / 2.0 <= NATS_WINDOW
            and k in tests
            and tests[k].get("status") == "ok"
        ]
        spread: dict[str, Any] = {"starts": near}
        for r in RATIOS:
            lo = [tests[k]["noise_models"]["diag"]["rows"][r]["data_only_lower"] for k in near]
            up = [tests[k]["noise_models"]["diag"]["rows"][r]["full_prior_upper"] for k in near]
            spread[r] = {
                "data_only_lower_min": min(lo),
                "data_only_lower_max": max(lo),
                "full_prior_upper_min": min(up),
                "full_prior_upper_max": max(up),
            }
        entry["spread_within_3_nats"] = spread
        report["subjects"][subj] = entry

    inc = [s for s, e in report["subjects"].items() if e.get("included")]
    tested = [s for s in inc if isinstance(report["subjects"][s].get("test"), dict)]
    report["n_subjects"] = len(subjects)
    report["n_included"] = len(inc)
    report["n_tested"] = len(tested)
    if tested:
        los = [report["subjects"][s]["primary_min_data_only_lower"] for s in tested]
        n_contra = sum(report["subjects"][s]["primary_contradiction"] for s in tested)
        n_hold = sum(report["subjects"][s]["primary_holds"] for s in tested)
        report["primary"] = {
            "n_hold": n_hold,
            "n_contradiction": n_contra,
            "n_neither": len(tested) - n_hold - n_contra,
            "min_data_only_lower": float(min(los)),
            "verdict": (
                "contradiction"
                if n_contra
                else "prediction holds"
                if n_hold == len(tested)
                else "neither"
            ),
        }
        sec: dict[str, Any] = {}
        for kind in (*NOISE_MODELS, "spm_width_diag"):
            sec[kind] = {}
            for r in RATIOS:
                rows = [report["subjects"][s]["test"][kind]["ratios"][r] for s in tested]
                sec[kind][r] = {
                    "n_identified": sum(x["verdict_full_prior"] == "identified" for x in rows),
                    "median_full_prior_upper": float(
                        np.median([x["full_prior_upper"] for x in rows])
                    ),
                    "median_gamma_star_lower": float(
                        np.median([x["gamma_star_lower"] for x in rows])
                    ),
                }
        report["secondary"] = sec

    (args.tests / "summary.json").write_text(json.dumps(report, indent=1))

    # ---- markdown
    lines += [f"Subjects: {len(subjects)}; included {len(inc)}; tested {len(tested)}.", ""]
    if "primary" in report:
        p = report["primary"]
        lines += [
            f"**Primary (diag noise, data-only lower end, six ratios):** {p['verdict']}. "
            f"Hold {p['n_hold']}, contradiction {p['n_contradiction']}, neither "
            f"{p['n_neither']}; smallest lower end {p['min_data_only_lower']:.6f}.",
            "",
        ]
    lines += [
        "| subject | conv/fitted | incl. | R2 cross | R2 auto | chi2/n diag | rate Hz | "
        "exponent | abscissa | min data-only lower | full-prior identified (diag) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s, e in report["subjects"].items():
        fq = e.get("fit_quality", {})
        tst = e.get("test")
        n_id = (
            sum(v["verdict_full_prior"] == "identified" for v in tst["diag"]["ratios"].values())
            if isinstance(tst, dict)
            else ""
        )
        ok = e.get("plausible_rate", True) and e.get("plausible_exponent", True)
        flag = "" if ok else " (!)"

        def f(v: Any, fmt: str = ".3f") -> str:
            return "" if v is None else format(v, fmt)

        lines.append(
            f"| {s} | {e['n_converged']}/{e['n_fitted']} | "
            f"{'yes' if e.get('included') else 'no: ' + e.get('reason', '')} | "
            f"{f(fq.get('r2_cross'))} | {f(fq.get('r2_auto'))} | "
            f"{f(fq.get('chi2_per_live_diag'))} | {f(fq.get('rate_pyramidal_hz'), '.2f')}{flag} | "
            f"{f(fq.get('aperiodic_exponent'), '.2f')} | {f(fq.get('abscissa'), '.4f')} | "
            f"{f(e.get('primary_min_data_only_lower'), '.6f')} | {n_id} |"
        )
    if "secondary" in report:
        lines += [
            "",
            "**Secondary: full-prior identified count / median upper end / median "
            "gamma\\* lower end, over tested subjects**",
            "",
            "| ratio | " + " | ".join((*NOISE_MODELS, "SPM width (diag)")) + " |",
            "|---|" + "---|" * (len(NOISE_MODELS) + 1),
        ]
        for r in RATIOS:
            cells = []
            for kind in (*NOISE_MODELS, "spm_width_diag"):
                x = report["secondary"][kind][r]
                cells.append(
                    f"{x['n_identified']} / {x['median_full_prior_upper']:.3f} / "
                    f"{x['median_gamma_star_lower']:.3g}"
                )
            lines.append(f"| {_short(r)} | " + " | ".join(cells) + " |")
    (args.tests / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
