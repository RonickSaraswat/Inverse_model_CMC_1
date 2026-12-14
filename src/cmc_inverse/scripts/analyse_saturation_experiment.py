"""Saturation experiment: apply the frozen decision rules to the paired runs.

Protocol: ``paper/PROTOCOL_SATURATION_20261127.md``, including its pre-run Amendment 1
(2026-11-27). Rules and hashes: ``results_estimability/sat_protocol_hash_20261127.txt``.

Each level is a ``run_stationary_test.py`` output directory on the same seeds, compared
with the baseline (drive 0.5, self-gain 1.6875). Rows reported per level and target:
* ``plausible``: both sides pass the gate (stable, pyramidal rate >= 1 Hz, exponent
  0.5-3.0). This is the verdict row;
* ``stable``: both sides have a stable fixed point, unconditioned on plausibility,
  because plausibility is itself an outcome of the intervention;
* ``plausible_without_seed11``: the one confirmation seed seen before freezing removed;
* ``spm_width_plausible``: the SPM-width prior, whose relative physical width is the
  same at every operating value;
* ``realistic and unsaturated``: exponent inside the range of the 16 cleaned HBN
  recordings (1.66-2.26) and at most 10% of interneurons at the ceiling. Descriptive.
Verdicts, per primary target, on the ``plausible`` row:
* A: kfull <= 0.05 at half or more of the pairs;
* B: median relative change <= -0.19 (posterior SD down >= 10%) and Holm p < 0.05;
* C: otherwise. Fewer than 20 plausible pairs: descriptive only.
Holm is applied within each family, the level label's prefix (P1M, P1, S1, S2M, SENS).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

KAPPA_STAR = 0.05
PRIMARY = ("log_gain_ratio", "log_effective_drive_ratio")
TARGETS = ("log_gain_ratio", "log_effective_drive_ratio", "log_coupling_ratio_effect_grouped",
           "log_coupling_ratio_pyramidal", "log_self_inhibition_ratio",
           "log_self_inhibition_ratio_all_layers")
MIN_PLAUSIBLE = 20
MIN_REL_DROP = -0.19         # median relative change in kfull, = posterior SD -10%
HBN_EXPONENT = (1.66, 2.26)  # results_estimability/hbn_exponents_20261128.json
MAX_CEILING_UNSAT = 0.10
SEEN_SEED = 11
N_BOOT = 10_000


def plausible(r: dict[str, Any]) -> bool:
    return (r.get("status") == "ok" and r["rate_pyramidal_hz"] >= 1.0
            and 0.5 <= r["exponent_median"] <= 3.0)


def stable(r: dict[str, Any]) -> bool:
    return r.get("status") == "ok"


def realistic_unsaturated(r: dict[str, Any]) -> bool:
    return (plausible(r) and HBN_EXPONENT[0] <= r["exponent_median"] <= HBN_EXPONENT[1]
            and r["frac_interneuron_at_ceiling"] <= MAX_CEILING_UNSAT)


def load(d: Path) -> dict[int, dict[str, Any]]:
    out = {}
    for f in sorted((d / "seeds").glob("seed_*.json")):
        r = json.loads(f.read_text())
        out[int(r["seed"])] = r
    return out


def holm(p: dict[str, float]) -> dict[str, float]:
    keys = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * p[k]))
        out[k] = run
    return out


def paired(lev: dict[int, Any], base: dict[int, Any], seeds: list[int], t: str, rows: str,
           rng: np.random.Generator) -> dict[str, Any]:
    from scipy.stats import wilcoxon

    if not seeds:
        return {"n": 0}
    k1 = np.array([lev[s][rows][t]["full_prior_upper"] for s in seeds])
    k0 = np.array([base[s][rows][t]["full_prior_upper"] for s in seeds])
    rel = k1 / k0 - 1.0
    boot = [np.median(rng.choice(rel, rel.size)) for _ in range(N_BOOT)]
    out: dict[str, Any] = {
        "n": len(seeds), "kfull_median_level": float(np.median(k1)),
        "kfull_median_baseline": float(np.median(k0)),
        "rel_change_median": float(np.median(rel)),
        "rel_change_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "n_identified_level": int(np.sum(k1 <= KAPPA_STAR)),
        "n_identified_baseline": int(np.sum(k0 <= KAPPA_STAR))}
    if rows == "rows":
        out["posterior_sd_median_level"] = float(np.median(
            [lev[s][rows][t]["posterior_sd_full"] for s in seeds]))
        out["posterior_sd_median_baseline"] = float(np.median(
            [base[s][rows][t]["posterior_sd_full"] for s in seeds]))
        out["min_data_only_lower_level"] = float(min(
            lev[s][rows][t]["data_only_lower"] for s in seeds))
    if len(seeds) >= 5 and np.any(rel != 0):
        out["wilcoxon_p"] = float(wilcoxon(k1 - k0).pvalue)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", required=True, help="label=dir")
    ap.add_argument("--paper-baseline", type=Path, default=None,
                    help="the paper's saved run, to check the rerun baseline against")
    ap.add_argument("--levels", nargs="+", required=True, help="label=dir ...")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(20261127)
    b_label, b_dir = args.baseline.split("=", 1)
    base = load(Path(b_dir))
    report: dict[str, Any] = {"baseline": b_label, "levels": {}}
    lines = [f"# Saturation experiment (baseline {b_label})", ""]

    if args.paper_baseline is not None:
        paper = load(args.paper_baseline)
        common = [s for s in paper if s in base and stable(paper[s]) and stable(base[s])]
        diff = max((abs(paper[s]["rows"][t][k] - base[s]["rows"][t][k]) for s in common
                    for t in TARGETS for k in ("full_prior_upper", "data_only_lower")),
                   default=float("nan"))
        report["baseline_check"] = {"n_common": len(common), "max_abs_diff": diff}
        lines += [f"Baseline rerun vs the paper's saved run: {len(common)} seeds, "
                  f"max difference {diff:.3g}", ""]

    raw_p: dict[str, float] = {}
    for item in args.levels:
        label, d = item.split("=", 1)
        lev = load(Path(d))
        both_pl = sorted(s for s in lev if s in base and plausible(lev[s])
                         and plausible(base[s]))
        both_st = sorted(s for s in lev if s in base and stable(lev[s]) and stable(base[s]))
        real = [s for s in lev if realistic_unsaturated(lev[s])]
        entry: dict[str, Any] = {
            "n_seeds": len(lev), "n_stable": sum(stable(r) for r in lev.values()),
            "n_plausible": sum(plausible(r) for r in lev.values()),
            "n_plausible_baseline": sum(plausible(r) for r in base.values()),
            "n_paired_plausible": len(both_pl), "n_paired_stable": len(both_st),
            "n_realistic_unsaturated": len(real),
            "n_all8_responsive_plausible": sum(lev[s]["n_responsive_sources"] == 8
                                               for s in lev if plausible(lev[s])),
            "frac_interneuron_at_ceiling_median": float(np.median(
                [lev[s]["frac_interneuron_at_ceiling"] for s in both_pl])) if both_pl else None,
            "exponent_median": float(np.median(
                [lev[s]["exponent_median"] for s in both_pl])) if both_pl else None,
            "descriptive_only": len(both_pl) < MIN_PLAUSIBLE, "targets": {}}
        for t in TARGETS:
            rows = {"plausible": paired(lev, base, both_pl, t, "rows", rng),
                    "stable": paired(lev, base, both_st, t, "rows", rng),
                    "plausible_without_seed11": paired(
                        lev, base, [s for s in both_pl if s != SEEN_SEED], t, "rows", rng),
                    "spm_width_plausible": paired(lev, base, both_pl, t, "spm_width_rows", rng)}
            if real:
                k = np.array([lev[s]["rows"][t]["full_prior_upper"] for s in real])
                rows["realistic_unsaturated_level_only"] = {
                    "n": len(real), "kfull_median": float(np.median(k)),
                    "n_identified": int(np.sum(k <= KAPPA_STAR))}
            if t in PRIMARY and "wilcoxon_p" in rows["plausible"]:
                raw_p[f"{label}:{t}"] = rows["plausible"]["wilcoxon_p"]
            entry["targets"][t] = rows
        report["levels"][label] = entry

    adj: dict[str, float] = {}
    for fam in sorted({k.split("_", 1)[0] for k in raw_p}):
        adj.update(holm({k: v for k, v in raw_p.items() if k.split("_", 1)[0] == fam}))
    verdicts = {}
    for label, entry in report["levels"].items():
        for t in PRIMARY:
            r = entry["targets"][t]["plausible"]
            r["wilcoxon_p_holm"] = adj.get(f"{label}:{t}")
            if entry["descriptive_only"] or not r.get("n"):
                v = "descriptive only (fewer than 20 plausible pairs)"
            elif r["n_identified_level"] >= r["n"] / 2:
                v = "A: identified at half or more of the plausible pairs"
            elif (r["wilcoxon_p_holm"] is not None and r["wilcoxon_p_holm"] < 0.05
                  and r["rel_change_median"] <= MIN_REL_DROP):
                v = "B: kfull falls by at least the minimum effect, mostly above kappa*"
            else:
                v = "C: no reliable change of at least the minimum effect"
            r["verdict"] = v
            verdicts[f"{label}:{t}"] = v
    report["verdicts"] = verdicts
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "saturation_analysis.json").write_text(json.dumps(report, indent=1))

    for label, e in report["levels"].items():
        lines += [f"## {label}",
                  f"plausible {e['n_plausible']} / stable {e['n_stable']} / {e['n_seeds']} "
                  f"(baseline plausible {e['n_plausible_baseline']}); paired plausible "
                  f"{e['n_paired_plausible']}, paired stable {e['n_paired_stable']}; "
                  f"realistic and unsaturated {e['n_realistic_unsaturated']}; all 8 "
                  f"responsive {e['n_all8_responsive_plausible']}; interneurons at ceiling "
                  f"{e['frac_interneuron_at_ceiling_median']}; exponent {e['exponent_median']}",
                  "", "| target | row | n | kfull level / base | rel. change (95% CI) | "
                  "identified level / base | p Holm | verdict |",
                  "|---|---|---|---|---|---|---|---|"]
        for t in TARGETS:
            for name, r in e["targets"][t].items():
                if not r.get("n") or name == "realistic_unsaturated_level_only":
                    continue
                ph = r.get("wilcoxon_p_holm")
                lines.append(
                    f"| {t} | {name} | {r['n']} | {r['kfull_median_level']:.3f} / "
                    f"{r['kfull_median_baseline']:.3f} | {r['rel_change_median']:+.3f} "
                    f"({r['rel_change_ci95'][0]:+.3f}, {r['rel_change_ci95'][1]:+.3f}) | "
                    f"{r['n_identified_level']} / {r['n_identified_baseline']} | "
                    f"{'-' if ph is None else f'{ph:.2g}'} | {r.get('verdict', '')} |")
            ru = e["targets"][t].get("realistic_unsaturated_level_only")
            if ru:
                lines.append(f"| {t} | realistic+unsaturated (level only) | {ru['n']} | "
                             f"{ru['kfull_median']:.3f} | - | {ru['n_identified']} | - | - |")
        lines.append("")
    (args.out / "saturation_analysis.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
