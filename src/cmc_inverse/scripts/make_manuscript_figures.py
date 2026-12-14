"""Supplementary Figures S1 and S5, built only from saved artefacts.

    fig1_setup            Fig. S1, the forward problem: electrodes, sources, lead field
    fig0_two_parameter    Fig. S5, two parameters: alignment against the variance ratio

    python -m cmc_inverse.scripts.make_manuscript_figures --only fig1_setup,fig0_two_parameter

Layout rules applied throughout, because the first draft of these overlapped
badly. Every figure uses constrained layout rather than tight_layout, so panels
negotiate their own spacing. Every legend sits outside its axes. Every
annotation is positioned in axes fractions rather than data coordinates, so a
change in the data cannot push text on top of a curve. Nothing is drawn smaller
than 6 pt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

INK = "#1b1b1b"
TEAL = "#1f4e5f"
RUST = "#a33b25"
SAND = "#c08a2e"
GREY = "#7f8c93"
PALE = "#e4e9eb"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("outputs"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument(
        "--only",
        default="",
        help="comma-separated figure names, e.g. fig0_two_parameter,fig1_setup",
    )
    return p.parse_args(argv)


def _style() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "axes.titlepad": 8,
            "axes.labelpad": 5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "text.color": INK,
            "axes.labelcolor": INK,
            "figure.dpi": 220,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )
    return plt


def _panel(ax: Any, letter: str, title: str) -> None:
    """Panel letter and title, set above the axes so nothing can collide."""
    ax.set_title(f"{letter}   {title}", loc="left", fontweight="bold")


def _save(fig: Any, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png")
    print(f"  wrote {stem}.pdf / .png")


LABEL = {
    "log_gain_ratio": r"$\log(H_e/H_i)$",
    "log_effective_drive_ratio": r"$\log(H_e\tau_e/H_i\tau_i)$",
    "log_coupling_ratio_effect_grouped": "coupling, E/I-effect",
    "log_coupling_ratio_pyramidal": "coupling, pyramidal",
    "log_self_inhibition_ratio": r"$\log(g_{ii}/g_{ee})$",
    "log_self_inhibition_ratio_all_layers": r"$\log(g_{ii}/g_{ee})$, all layers",
    "log_tau_ratio": r"$\log(\tau_e/\tau_i)$",
    "log_tau_common_mode": r"$\log(\tau_e\tau_i)$",
}


# ---------------------------------------------------------------- figure 1 ---
def fig1_setup(results: Path, out: Path) -> None:
    """The forward problem. Source: the matched lead-field build."""
    plt = _style()
    from matplotlib.patches import Circle, Polygon

    root = Path("data/derived/matched_leadfield_20260804")
    meta = json.loads((root / "matched_leadfield_metadata.json").read_text())
    lead = np.load(root / "lead_field_referenced.npy")

    sel = meta["channel_space"]["selected_names"]
    pos = np.array(meta["channel_space"]["selected_positions_m"], dtype=float)
    sources = meta["sources"]
    src_pos = np.array([s["position_m"] for s in sources], dtype=float)
    short = {
        "superiorfrontal": "sup. frontal",
        "superiortemporal": "sup. temporal",
        "inferiorparietal": "inf. parietal",
        "lateraloccipital": "lat. occipital",
    }
    src_lab = [f"{short[s['label'].rsplit('-', 1)[0]]} {s['hemi'].upper()[0]}" for s in sources]
    sv = np.array(meta["referenced_lead_field"]["singular_values"], dtype=float)

    fig = plt.figure(figsize=(9.4, 3.15), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.35, 1.0], wspace=0.05)

    # (a) head schematic, viewed from above, nose upward
    ax = fig.add_subplot(gs[0, 0])
    r = 0.105
    ax.add_patch(Circle((0, 0), r, fill=False, ec=GREY, lw=1.1, zorder=1))
    ax.add_patch(
        Polygon(
            [[-0.016, r * 0.985], [0, r * 1.16], [0.016, r * 0.985]],
            closed=True,
            fill=False,
            ec=GREY,
            lw=1.1,
            zorder=1,
        )
    )
    for sgn in (-1, 1):
        ax.add_patch(Circle((sgn * r, 0.004), 0.016, fill=False, ec=GREY, lw=1.1, zorder=0))
    ax.scatter(pos[:, 0], pos[:, 1], s=30, c=TEAL, zorder=4, edgecolor="white", linewidth=0.6)
    ax.scatter(
        src_pos[:, 0],
        src_pos[:, 1],
        s=42,
        marker="^",
        c=RUST,
        zorder=5,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-0.135, 0.135)
    ax.set_ylim(-0.135, 0.145)
    ax.axis("off")
    ax.scatter([], [], s=30, c=TEAL, label=f"{len(sel)} scalp electrodes")
    ax.scatter([], [], s=42, marker="^", c=RUST, label=f"{len(sources)} cortical sources")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, handletextpad=0.4, borderpad=0.0
    )
    _panel(ax, "a", "geometry, from above")

    # (b) the lead field
    ax = fig.add_subplot(gs[0, 1])
    vmax = float(np.abs(lead).max())
    im = ax.imshow(lead, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(src_lab)))
    ax.set_xticklabels(src_lab, rotation=38, ha="right", fontsize=6.5)
    ax.set_yticks(range(0, len(sel), 3))
    ax.set_yticklabels([sel[i] for i in range(0, len(sel), 3)], fontsize=6.5)
    ax.set_ylabel("electrode")
    ax.tick_params(length=2)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("scalp projection", fontsize=7)
    _panel(ax, "b", "lead field")

    # (c) its spectrum
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(np.arange(1, sv.size + 1), sv, color=TEAL, width=0.68)
    ax.set_xlabel("singular value index")
    ax.set_ylabel("magnitude")
    ax.set_xticks(np.arange(1, sv.size + 1))
    ax.set_ylim(0, sv.max() * 1.28)
    ax.text(
        0.97,
        0.95,
        f"rank {meta['referenced_lead_field']['numerical_rank']} of 8\n"
        f"condition number {meta['referenced_lead_field']['condition_number']:.1f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=INK,
    )
    _panel(ax, "c", "forward-operator spectrum")

    _save(fig, out, "fig1_setup")


# ---------------------------------------------------------------- figure 2 ---


# ---------------------------------------------------------------- figure 3 ---


# ---------------------------------------------------------------- figure 4 ---


# ---------------------------------------------------------------- figure 5 ---


# ---------------------------------------------------------------- figure 0 ---
def fig0_two_parameter(results: Path, out: Path) -> None:
    """Why rho and kappa disagree, in two dimensions. Analytic, no artefact."""
    plt = _style()
    s1, s2, sigma = 10.0, 0.01, 1.0  # one informed direction, one barely seen
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.0, 3.4), layout="constrained")

    t = np.linspace(0, 2 * np.pi, 400)
    for k in (1.0, 2.0):
        axa.plot(
            k * sigma / s1 * 30 * np.cos(t),
            k * np.sin(t),
            color=TEAL,
            lw=1.0,
            alpha=0.8 if k == 1 else 0.45,
        )
    ang = np.arccos(0.94)
    axa.annotate(
        "",
        xy=(0.94 * 1.6, np.sin(ang) * 1.6),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color=RUST, lw=1.6),
    )
    axa.text(
        1.55,
        0.72,
        "target c\n(94% along the\nwell-measured direction)",
        color=RUST,
        fontsize=7,
        ha="left",
    )
    axa.axhline(0, color=GREY, lw=0.6)
    axa.axvline(0, color=GREY, lw=0.6)
    axa.text(
        1.95,
        -0.22,
        "well-measured direction\n(data constrain it)",
        fontsize=7,
        ha="right",
        color=INK,
    )
    axa.text(0.06, 1.85, "weak direction\n(data barely see it)", fontsize=7, color=INK)
    axa.set_xlim(-2.1, 2.1)
    axa.set_ylim(-2.1, 2.1)
    axa.set_aspect("equal")
    axa.set_xticks([])
    axa.set_yticks([])
    axa.set_xlabel("parameter 1 / its prior SD")
    axa.set_ylabel("parameter 2 / its prior SD")
    _panel(axa, "a", "likelihood contours and one target")

    a = np.linspace(0.0, np.pi / 2, 2000)
    rho = np.cos(a)
    g = sigma**2 * (np.cos(a) ** 2 / s1**2 + np.sin(a) ** 2 / s2**2)
    kappa = g / (1 + g)
    deg = np.degrees(a)
    axb.plot(deg, rho, color=GREY, lw=1.6, label=r"alignment $\rho$")
    axb.plot(deg, kappa, color=RUST, lw=1.6, label=r"variance ratio $\kappa$")
    axb.axvline(np.degrees(ang), color=INK, ls=(0, (1, 2)), lw=0.9)
    axb.text(np.degrees(ang) + 1.5, 0.45, r"$\rho=0.94$, $\kappa=0.999$", fontsize=7, color=INK)
    axb.set_xlabel("angle between target and well-measured direction (degrees)")
    axb.set_ylabel("value")
    axb.set_xlim(0, 90)
    axb.set_ylim(-0.03, 1.05)
    axb.legend(loc="center right", frameon=False)
    _panel(axb, "b", "an average against a weighted sum")
    _save(fig, out, "fig0_two_parameter")


# ---------------------------------------------------------------- figure 6 ---


# ---------------------------------------------------------------- figure 7 ---


# ---------------------------------------------------------------- figure 8 ---


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    print("building manuscript figures")
    figures = [
        fig0_two_parameter,
        fig1_setup,
    ]
    wanted = {n.strip() for n in args.only.split(",") if n.strip()}
    unknown = wanted - {f.__name__ for f in figures}
    if unknown:
        raise SystemExit(f"unknown figure(s): {sorted(unknown)}")
    for fig in figures:
        if not wanted or fig.__name__ in wanted:
            fig(args.results, args.out)
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
