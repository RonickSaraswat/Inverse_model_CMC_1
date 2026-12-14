"""Figures for the stationary cross-spectrum, built only from saved artefacts.

fig6_population_s     Fig. 1: full-prior variance ratio at 168 points, model prior and SPM width
fig8_prior_trust_s    Fig. 2: kappa(gamma) curves and the four treatments
fig2_spectrum_s       Fig. S2: worked example (seed 203), spectrum and per-direction ratio
fig5_noise_sweep_s    Fig. S3: data-only lower and full-prior upper bound against SNR
fig9_scale_s          Fig. S4: same-target widening and the single-source split
fig7_prior_shift_s    Fig. S6: prior-mean shifts of four blocks, seed 203
fig10_profiles_s      Fig. S7: data-only profile likelihoods at four points

python -m cmc_inverse.scripts.make_stationary_figures --out figures
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

from cmc_inverse.scripts.make_manuscript_figures import (
    GREY,
    INK,
    LABEL,
    PALE,
    RUST,
    SAND,
    TEAL,
    _panel,
    _save,
)
from cmc_inverse.scripts.make_manuscript_figures import _style as _base_style


def _style():  # type: ignore[no-untyped-def]
    """House style with labels about 1.5 pt larger, for legibility at print size."""
    plt = _base_style()
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
        }
    )
    return plt


R = Path("outputs")
TARGETS = (
    "log_gain_ratio",
    "log_effective_drive_ratio",
    "log_coupling_ratio_effect_grouped",
    "log_coupling_ratio_pyramidal",
    "log_self_inhibition_ratio",
    "log_self_inhibition_ratio_all_layers",
)
COLOURS = [RUST, SAND, TEAL, TEAL, INK, INK]
STYLES = ["-", "-", "-", "--", "-", "--"]
KS = 0.05
STAT = R / "stationary_test_a2_r10_20261123"
WE = R / "worked_example_a5_seed203_20261124"


def _stationary_recs() -> list[dict[str, Any]]:
    recs = [json.load(open(f)) for f in sorted(glob.glob(str(STAT / "seeds" / "*.json")))]
    return [r for r in recs if r["status"] == "ok"]


# ------------------------------------------------------------------ worked example
def fig2_spectrum(out: Path) -> None:
    """Fig. S2: worked example (seed 203), spectrum and per-direction variance ratio."""
    plt = _style()
    d = json.loads((WE / "local.json").read_text())
    s = np.array(d["singular_values"])
    k = np.array(d["kappa_per_direction"])
    sigma, eps = d["seed_sigma"], d["eps"]
    res = sigma * np.sqrt(1 / KS - 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.3), layout="constrained")
    i = np.arange(1, s.size + 1)
    a.semilogy(i, s, ".", color=TEAL, ms=3)
    a.axhline(res, color=INK, ls=(0, (1, 2)), lw=0.9)
    a.axhline(eps, color=RUST, ls="--", lw=0.9)
    a.text(s.size * 0.62, res * 2.2, "well measured above", fontsize=7)
    a.text(s.size * 0.02, eps * 3, r"error budget $\varepsilon$", fontsize=7, color=RUST)
    a.set_xlabel("direction (ordered)")
    a.set_ylabel("prior-rescaled singular value")
    _panel(a, "a", f"seed 203: {int(d['n_well_measured'])} of {s.size} directions well measured")
    b.plot(i, k, ".", color=TEAL, ms=3)
    b.axhline(KS, color=INK, ls=(0, (1, 2)), lw=0.9)
    b.set_xlabel("direction (ordered)")
    b.set_ylabel(r"variance ratio of that direction")
    _panel(b, "b", "0 = all removed, 1 = none removed")
    _save(fig, out, "fig2_spectrum_s")


def fig5_noise_sweep(out: Path) -> None:
    """Data-only lower bound and certified full-prior upper bound against the SNR multiple."""
    from cmc_inverse.scripts.run_error_budget_audit import fast_interval

    plt = _style()
    d = json.loads((WE / "local.json").read_text())
    s = np.array(d["singular_values"])
    sigma, eps = d["seed_sigma"], d["eps"]
    fdata = np.load(R / "stationary_figure_data_a8_20261126" / "seeds" / "seed_00203.npz")
    mult = np.logspace(0, 12, 121)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.4), layout="constrained", sharey=True)
    for n, col, ls in zip(TARGETS, COLOURS, STYLES):
        w, nu = fdata[f"w__{n}"], float(fdata[f"nu__{n}"])
        sf = np.array(fdata["s"])
        lo = [
            fast_interval(w, sf, 1.0 / m, float(fdata["eps"]), nu)["target_only_lower"]
            for m in mult
        ]
        up = [
            fast_interval(w, sf, 1.0 / m, float(fdata["eps"]), nu)["full_prior_upper"]
            for m in mult
        ]
        a.plot(mult, lo, color=col, ls=ls, lw=1.3, label=LABEL[n])
        b.plot(mult, up, color=col, ls=ls, lw=1.3)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(KS, color=INK, ls=(0, (1, 2)), lw=0.9)
        ax.set_xlabel("signal-to-noise ratio / reference")
    a.set_ylabel(r"$\kappa$")
    a.set_ylim(1e-3, 1.5)
    a.legend(fontsize=6.2, loc="lower left")
    _panel(a, "a", "data only, lower bound")
    _panel(b, "b", "model's prior, certified upper bound")
    del s, sigma, eps
    _save(fig, out, "fig5_noise_sweep_s")


# ------------------------------------------------------------------ population
def fig6_population(out: Path) -> None:
    """Fig. 1: full-prior variance ratio at the 168 points, model prior and SPM width."""
    plt = _style()
    recs = _stationary_recs()
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained", sharey=True)
    rng = np.random.default_rng(0)
    for ax, key, letter, title, col in (
        (a, "rows", "a", "the model's prior", RUST),
        (b, "spm_width_rows", "b", "SPM's prior width", TEAL),
    ):
        for i, n in enumerate(TARGETS):
            k = np.array([r[key][n]["full_prior_upper"] for r in recs])
            y = i + rng.uniform(-0.18, 0.18, size=k.size)
            ax.scatter(k, y, s=7, color=col, alpha=0.55, lw=0)
            ax.plot([np.median(k)] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.4)
        ax.axvline(KS, color=INK, ls=(0, (1, 2)), lw=0.9)
        ax.set_xscale("log")
        ax.set_xlim(3e-2, 1.5)
        ax.set_xlabel(r"$\kappa_{\mathrm{full}}$, upper bound  (1 = no reduction)")
        _panel(ax, letter, f"{title}: none at any of {len(recs)} points")
    a.set_yticks(range(len(TARGETS)))
    a.set_yticklabels([LABEL[n] for n in TARGETS], fontsize=7.5)
    a.invert_yaxis()
    _save(fig, out, "fig6_population_s")


def fig8_prior_trust(out: Path) -> None:
    """Fig. 2: kappa(gamma) curves and the four treatments of the other priors."""
    from cmc_inverse.evaluation.prior_tolerance import kappa_gamma_rows, s2_lower_loewner

    plt = _style()
    files = sorted(glob.glob(str(R / "stationary_figure_data_a8_20261126" / "seeds" / "*.npz")))
    grid = np.logspace(-8, 6, 57)
    curves: dict[str, list[np.ndarray]] = {n: [] for n in TARGETS}
    for f in files:
        z = np.load(f)
        dn = s2_lower_loewner(np.array(z["s"]), float(z["eps"]))
        for n in TARGETS:
            w_u = np.array(z[f"w__{n}"]) / np.sqrt(float(z[f"nu__{n}"]))
            c = []
            for g in grid:
                v = kappa_gamma_rows(w_u, dn, 1.0, g)
                v = v[np.isfinite(v)]
                c.append(min(1.0, float(v.min())) if v.size else 1.0)
            curves[n].append(np.array(c))
    recs = _stationary_recs()
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(9.0, 3.6), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    for n, col, ls in zip(TARGETS, COLOURS, STYLES):
        arr = np.array(curves[n])
        a.fill_between(
            grid, np.quantile(arr, 0.05, 0), np.quantile(arr, 0.95, 0), color=col, alpha=0.10, lw=0
        )
        a.plot(grid, np.median(arr, 0), color=col, ls=ls, lw=1.4, label=LABEL[n])
    a.set_xscale("log")
    a.set_yscale("log")
    a.axhline(KS, color=INK, ls=(0, (1, 2)), lw=0.9)
    a.axvline(1.0, color=INK, lw=0.7, alpha=0.6)
    a.set_ylim(1e-7, 1.5)
    a.set_xlabel(r"$\gamma$, prior variance on every other direction / model's prior")
    a.set_ylabel(r"$\kappa(\gamma)$, certified upper bound")
    a.legend(fontsize=6.4, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _panel(a, "a", "relaxing the other priors")
    for i, n in enumerate(TARGETS):
        fixed = np.median([r["rows"][n]["others_fixed_upper"] for r in recs])
        decl = np.median([r["rows"][n]["full_prior_upper"] for r in recs])
        spm = np.median([r["spm_width_rows"][n]["full_prior_upper"] for r in recs])
        alone = np.median([r["rows"][n]["data_only_lower"] for r in recs])
        b.plot([fixed, alone], [i, i], color=PALE, lw=2.2, zorder=0)
        for x, m, c, sz in (
            (fixed, "o", TEAL, 26),
            (decl, "s", SAND, 26),
            (spm, "^", GREY, 30),
            (alone, "D", RUST, 24),
        ):
            b.scatter(x, i, marker=m, s=sz, color=c, zorder=3)
    b.set_xscale("log")
    b.set_xlim(1e-7, 2.0)
    b.axvline(KS, color=INK, ls=(0, (1, 2)), lw=0.9)
    b.set_yticks(range(len(TARGETS)))
    b.set_yticklabels([LABEL[n] for n in TARGETS], fontsize=7.5)
    b.invert_yaxis()
    b.set_xlabel(rf"$\kappa$, median over {len(recs)} operating points")
    h = [
        plt.Line2D([], [], marker=m, ls="", ms=5, color=c, label=t)
        for m, c, t in (
            ("o", TEAL, "every other direction fixed"),
            ("s", SAND, "model's prior"),
            ("^", GREY, "SPM's prior width"),
            ("D", RUST, "data only"),
        )
    ]
    b.legend(handles=h, fontsize=6.4, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _panel(b, "b", "medians under four priors")
    _save(fig, out, "fig8_prior_trust_s")


def fig9_scale(out: Path) -> None:
    """Fig. S4: same-target widening and the single-source split."""
    from cmc_inverse.evaluation.target_widening import kappa_alpha, sd_ratio_alpha

    plt = _style()
    tw = json.loads((R / "target_widening_a6_20261123.json").read_text())
    recs = _stationary_recs()
    alpha = np.logspace(0, 2, 81)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    for n, col in (("log_gain_ratio", RUST), ("log_effective_drive_ratio", SAND)):
        aa = np.array([r["rows"][n]["full_prior_upper"] for r in recs])
        k = np.array([kappa_alpha(aa, al) for al in alpha])
        sdr = np.array([sd_ratio_alpha(aa, al) for al in alpha])
        a.plot(np.sqrt(alpha), np.median(k, 1), color=col, lw=1.5, label=LABEL[n] + r": $\kappa$")
        a.plot(
            np.sqrt(alpha),
            np.median(sdr, 1),
            color=col,
            lw=1.2,
            ls="--",
            label=LABEL[n] + ": posterior SD (x)",
        )
    a.axhline(KS, color=INK, ls=(0, (1, 2)), lw=0.9)
    a.axvline(np.sqrt(8.41), color=GREY, lw=0.7)
    a.text(np.sqrt(8.41) * 1.03, 0.6, "one-source\nwidth", fontsize=6.6, color=GREY)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("target's own prior SD / model's (nothing else changed)")
    a.legend(fontsize=6.4, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _panel(a, "a", "widening only the target's prior")
    labels, width, est = [], [], []
    for obs, tag in (("transient", "orig."), ("stationary_r10", "stat.")):
        for n in TARGETS[:2]:
            v = tw[obs]["single_source"][n]
            labels.append(f"{tag} {'gain' if 'gain' in n else 'drive'}")
            width.append(v["sd_ratio_width_part"]["median"])
            est.append(v["sd_ratio_estimand_part"]["median"])
    y = np.arange(len(labels))
    b.barh(y - 0.18, np.array(width) - 1.0, left=1.0, height=0.34, color=GREY, label="wider prior")
    b.barh(
        y + 0.18, np.array(est) - 1.0, left=1.0, height=0.34, color=RUST, label="change of target"
    )
    b.axvline(1.0, color=INK, lw=0.8)
    b.set_yticks(y)
    b.set_yticklabels(labels, fontsize=7.5)
    b.invert_yaxis()
    b.set_xscale("log")
    b.set_xlabel("factor on the posterior SD, one source vs the average")
    b.set_xlim(0.5, 2.5)
    b.legend(fontsize=6.4, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    _panel(b, "b", "the single-source comparison, split")
    _save(fig, out, "fig9_scale_s")


def fig7_prior_shift(out: Path) -> None:
    """Fig. S6: prior-mean shifts of four parameter blocks at seed 203."""
    plt = _style()
    d = json.loads((WE / "shift.json").read_text())
    pairs = [p for p in d["pairs"] if p["target"] == "log_gain_ratio"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    for blk, col, m, lab in (
        ("tau", RUST, "o", r"prior on $\tau_i$"),
        ("couplings", TEAL, "s", "prior on the connections"),
        ("self", SAND, "D", "prior on the self-connections"),
        ("noise", GREY, "^", "prior on the SPM noise"),
    ):
        rows = sorted(
            (p for p in pairs if p["arm"].startswith(blk)),
            key=lambda p: float(p["arm"].split("_")[-1].replace("sd", "")),
        )
        x = [0.0] + [float(p["arm"].split("_")[-1].replace("sd", "")) for p in rows]
        yv = [0.0] + [p["fitted_in_posterior_sd"] for p in rows]
        o = np.argsort(x)
        a.plot(np.array(x)[o], np.array(yv)[o], marker=m, color=col, lw=1.2, ms=4, label=lab)
        b.scatter(
            [p["delta_chi2"] for p in rows],
            [abs(p["fitted_in_posterior_sd"]) for p in rows],
            s=16,
            color=col,
            marker=m,
        )
    a.axhspan(-1, 1, color=PALE, zorder=0, lw=0)
    a.set_ylim(-1.3, 1.3)
    a.set_xlabel("shift of that prior mean (its own prior SDs)")
    a.set_ylabel(r"change in fitted $\log(H_e/H_i)$ (posterior SDs)")
    a.legend(fontsize=6.6, loc="lower left")
    _panel(a, "a", "seed 203: the estimate barely follows")
    b.axvline(3.84, color=INK, ls=(0, (1, 2)), lw=0.9)
    b.set_xlabel(r"change in fit to the data, $\Delta\chi^2$")
    b.set_ylabel("|change in estimate| (posterior SDs)")
    _panel(b, "b", "the shifts the data notice are the noise priors")
    _save(fig, out, "fig7_prior_shift_s")


def fig10_profiles(out: Path) -> None:
    """Fig. S7: data-only profile likelihoods at four points."""
    plt = _style()
    root = R / "stationary_profile_a4_20261124" / "profiles"
    seeds = (203, 16, 177, 30)
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0), layout="constrained", sharey=True)
    for ax, sd in zip(axes, seeds):
        for n, col in (
            ("log_gain_ratio", RUST),
            ("log_effective_drive_ratio", SAND),
            ("log_self_inhibition_ratio", INK),
            ("control_leading", TEAL),
        ):
            f = root / f"seed_{sd:05d}_{n}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            pts = [(p.get("k", 0.0), p.get("chi2")) for p in r["points"]]
            pts = [(k, c) for k, c in pts if c is not None and c == c]
            pts.sort()
            k = np.array([p[0] for p in pts])
            c = np.maximum(np.array([p[1] for p in pts]), 1e-7)
            ok = c < 3.84
            lab = "control" if n == "control_leading" else LABEL[n]
            ax.scatter(k[ok], c[ok], color=col, s=12, label=lab, zorder=3)
            ax.scatter(k[~ok], c[~ok], facecolors="none", edgecolors=col, s=14, zorder=3)
        ax.axhline(3.84, color=INK, ls=(0, (1, 2)), lw=0.9)
        ax.set_yscale("log")
        ax.set_ylim(1e-7, 1e7)
        _panel(ax, "abcd"[seeds.index(sd)], f"seed {sd}")
    fig.supxlabel("target minus its value at the point (prior SDs)", fontsize=10)
    axes[0].set_ylabel(r"profile $\chi^2$, data only (box $\pm3$ prior SD)")
    hs = [
        plt.Line2D([], [], marker="o", ls="", ms=5, color=c, label=lab)
        for c, lab in (
            (RUST, LABEL["log_gain_ratio"]),
            (SAND, LABEL["log_effective_drive_ratio"]),
            (INK, LABEL["log_self_inhibition_ratio"]),
            (TEAL, "data-determined control"),
        )
    ]
    hs.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=5,
            mfc="none",
            mec=GREY,
            label="open: no fit below 3.84 found (upper bound)",
        )
    )
    fig.legend(handles=hs, fontsize=6.6, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.1))
    _save(fig, out, "fig10_profiles_s")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--only", default="")
    args = p.parse_args(argv)
    figs = {
        "fig2": fig2_spectrum,
        "fig5": fig5_noise_sweep,
        "fig6": fig6_population,
        "fig7": fig7_prior_shift,
        "fig8": fig8_prior_trust,
        "fig9": fig9_scale,
        "fig10": fig10_profiles,
    }
    for k, f in figs.items():
        if args.only and k not in args.only.split(","):
            continue
        f(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
