"""
build_figures.py

Builds all nine publication-grade manuscript figures into outputs/lmss/figures/
directly from audited outputs in outputs/lmss/:
  1. fig1_exposure_and_postings.png
  2. fig2_transition_calibration.png
  3. fig3_shared_congestion.png
  4. fig4_us_cz_stress_map.png
  5. fig5_manning_divergence.png
  6. fig6_validation_out_of_sample.png
  7. fig7_wioa_training_lists.png
  8. fig8_cook_retraining_filter.png
  9. figA1_robustness_suite.png

Visual design system:
- DejaVu Sans, crisp white surface, YlOrRd sequential magnitude ramp,
  #3b7dc8 / #2171b5 / #1b4f80 blues for this stress test, #e6550d orange
  strictly for comparison/Manning-Aguirre/control series, #c8c8c8 neutral
  context, #f4f6f8 alternating row bands on horizontal exhibits.
- Flat borderless bars, white-ringed markers and diamonds, capless rounded
  forest intervals, bottom-only spines on horizontal charts, CZ-dissolved
  choropleth polygons with hairline state boundaries and flat-ended vertical
  colorbars.
- Standalone Title Case main titles with concise gray subtitles, sentence-case
  axis labels, proper math typography, and 300 dpi PNG output.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.map_geometry import COUNTY_SHAPE_PATH, load_county_shapes, load_county_to_cz
from src.common.weighting import percentile_rank, weighted_quantile
from src.lmss.paths import OUT_ROOT, is_public_smoke_mode
from src.lmss.stage4_validation_and_manning import load_manning_on_782_socs

OUT_DATA = OUT_ROOT
FIG_DIR = OUT_ROOT / "figures"

# Core palette and furniture tokens
SURFACE = "#ffffff"
INK = "#1a1a1a"
SECONDARY = "#3d3d3d"
FAINT = "#555555"
MUTED = "#666666"
SPINE = "#999999"
GRID = "#d7d7d7"

BLUE = "#3b7dc8"       # primary model fill/line
BLUE_DARK = "#2171b5"  # emphasis line / dark stack segment
BLUE_DEEP = "#1b4f80"  # headline diamonds, running example, dark blue text
BLUE_SOFT = "#a6c8e8"  # complementary light blue segment / secondary bar
BLUE_WASH = "#eef4fb"

ORANGE = "#e6550d"     # comparison / Manning-Aguirre / control series
ORANGE_DEEP = "#a63603"
NEUTRAL = "#c8c8c8"    # recessive context / contrast anchor
GREY_COMP = "#6e7781"  # legible dark-neutral comparator series (tightness / unemp.)
ROW_BAND = "#f4f6f8"   # alternating band behind categorical rows
EDGE_LIGHT = "#c2cbd6" # subtle divider hairline
MAP_MISSING = "#e8eaed"
STATE_LINE = "#8fa8c8"
HEAT = matplotlib.colormaps["YlOrRd"]

CALLOUT_BOX = dict(
    boxstyle="round,pad=0.28",
    facecolor=SURFACE,
    edgecolor="0.55",
    linewidth=0.7,
    alpha=0.95,
)
CALLOUT_ARROW = dict(
    arrowstyle="-",
    color="0.55",
    linewidth=0.7,
    shrinkA=0,
    shrinkB=2,
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 12.4,
        "axes.titleweight": "bold",
        "axes.titlelocation": "center",
        "figure.titlesize": 15.5,
        "figure.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.color": SPINE,
        "ytick.color": SPINE,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": 10.2,
        "ytick.labelsize": 10.2,
        "legend.frameon": False,
        "legend.fontsize": 9.8,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 300,
    }
)


def despine(ax, keep=("bottom", "left")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)
    ax.tick_params(length=4, width=0.8, color=SPINE)


def grid_dotted(ax, axis="both"):
    ax.grid(True, axis=axis, linestyle=":", color=GRID, linewidth=0.9, alpha=0.9)
    ax.set_axisbelow(True)


def halo(artist, width=2.2):
    artist.set_path_effects(
        [
            path_effects.Stroke(linewidth=width, foreground=SURFACE),
            path_effects.Normal(),
        ]
    )
    return artist


def callout(
    ax,
    text,
    xy,
    xytext,
    ha="left",
    va="center",
    fontsize=9.0,
    color=INK,
    textcoords="data",
):
    ann = ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords=textcoords,
        fontsize=fontsize,
        ha=ha,
        va=va,
        color=color,
        bbox=CALLOUT_BOX,
        arrowprops=CALLOUT_ARROW,
        zorder=9,
    )
    return halo(ann, width=1.8)


def stat_box(ax, text, x, y, ha="left", va="top", fontsize=9.5):
    return ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=INK,
        linespacing=1.38,
        bbox=dict(
            boxstyle="round,pad=0.42",
            facecolor=SURFACE,
            edgecolor=SPINE,
            linewidth=0.8,
            alpha=0.94,
        ),
        zorder=8,
    )


def title_block(fig, title, subtitle=None, y=0.985, gap=0.044, title_fs=15.5, sub_fs=10.8):
    st = fig.suptitle(title, fontsize=title_fs, fontweight="bold", y=y)
    if subtitle is None:
        return [st]
    sub = fig.text(
        0.5,
        y - gap,
        subtitle,
        ha="center",
        va="top",
        fontsize=sub_fs,
        color=FAINT,
        linespacing=1.35,
    )
    return [st, sub]


def style_colorbar(cb, label):
    cax = cb.ax
    cax.set_ylabel("")
    cax.set_xlabel(label, fontsize=10.5, color=INK, labelpad=10)
    cax.xaxis.set_label_position("bottom")
    cax.tick_params(length=3.5, width=0.7, color=SPINE, labelsize=10.2, labelcolor=INK)
    cb.outline.set_edgecolor(SPINE)
    cb.outline.set_linewidth(0.6)


def format_emp_compact(emp):
    if emp >= 1_000_000:
        return f"{emp / 1_000_000:.2f}M"
    return f"{int(round(emp / 1_000.0))}k"


def _wrap_occupation_title(title, width=30, lines=2):
    """Wrap an occupation title to at most `lines`, dropping trailing SOC
    qualifier clauses rather than slicing mid-phrase (exact NT convention)."""
    if len(textwrap.wrap(title, width)) <= lines:
        return "\n".join(textwrap.wrap(title, width))
    head = title.split(",")[0].strip()
    if " " in head and len(head) >= 12:
        wrapped = textwrap.wrap(head, width)
        if len(wrapped) <= lines:
            return "\n".join(wrapped[:-1] + [wrapped[-1] + "*"])
    kept = textwrap.wrap(title, width)[:lines]
    kept[-1] = kept[-1].rstrip(",;: ") + "...*"
    return "\n".join(kept)


def save_fig(fig, stem, extra_artists=None, tight=True):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{stem}.png"
    if tight:
        fig.savefig(
            path,
            bbox_inches="tight",
            pad_inches=0.24,
            bbox_extra_artists=extra_artists,
        )
    else:
        fig.savefig(path)
    plt.close(fig)
    print(f"saved: {path.relative_to(ROOT)}")


# Figure 1: Workplace AI Exposure & Recent Hiring Contractions
def build_fig1():
    soc = pd.read_csv(OUT_DATA / "stage1" / "soc_exposure_and_attrition.csv")
    curv = json.loads((OUT_DATA / "stage1" / "lightcast_posting_curvature.json").read_text())

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 6.4), gridspec_kw={"width_ratios": [1.28, 1.0]}
    )
    fig.subplots_adjust(top=0.81, bottom=0.19, left=0.205, right=0.975, wspace=0.28)

    # Panel A: 11 illustrative U.S. occupations sorted descending by exposure
    selected = [
        ("43-9021", "Data entry keyers"),
        ("11-2021", "Marketing managers"),
        ("15-1212", "Information security analysts"),
        ("15-1252", "Software developers"),
        ("11-3021", "Computer and IS managers"),
        ("41-3091", "Service sales representatives"),
        ("43-4171", "Receptionists and information clerks"),
        ("43-4051", "Customer service representatives"),
        ("43-3031", "Bookkeeping clerks"),
        ("43-9061", "General office clerks"),
        ("35-2014", "Restaurant cooks"),
    ]
    soc_idx = soc.set_index("soc_code")
    rows = []
    for code, label in selected:
        r = soc_idx.loc[code]
        rows.append(
            {
                "code": code,
                "label": label,
                "exp_pct": 100.0 * float(r["a_api_ee_clean"]),
                "emp": float(r["employment_grid"]),
            }
        )
    df_a = pd.DataFrame(rows).sort_values("exp_pct", ascending=True).reset_index(drop=True)

    y = np.arange(len(df_a))
    for yi in range(0, len(df_a), 2):
        ax1.axhspan(yi - 0.46, yi + 0.46, color=ROW_BAND, zorder=0)

    bar_colors = []
    for code in df_a["code"]:
        if code == "35-2014":
            bar_colors.append(NEUTRAL)
        elif code == "43-3031":
            bar_colors.append(BLUE_DEEP)
        else:
            bar_colors.append(BLUE)

    ax1.barh(y, df_a["exp_pct"], height=0.62, color=bar_colors, edgecolor="none", zorder=3)

    for yi, row in df_a.iterrows():
        emp_str = format_emp_compact(row["emp"])
        exp_str = f"{row['exp_pct']:.1f}%"
        is_example = row["code"] == "43-3031"
        is_contrast = row["code"] == "35-2014"
        val_col = BLUE_DEEP if is_example else (FAINT if is_contrast else INK)
        ax1.text(
            row["exp_pct"] + 0.65,
            yi,
            f"{exp_str} ({emp_str})",
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold" if is_example else "normal",
            color=val_col,
            zorder=5,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(df_a["label"].values, fontsize=9.6, color=INK)
    for tick, code in zip(ax1.get_yticklabels(), df_a["code"]):
        if code == "43-3031":
            tick.set_fontweight("bold")
            tick.set_color(BLUE_DEEP)
        elif code == "35-2014":
            tick.set_color(FAINT)

    ax1.set_ylim(-0.6, len(df_a) - 0.4)
    ax1.set_xlim(0, 46.5)
    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_xticklabels(["0%", "10%", "20%", "30%", "40%"])
    ax1.set_xlabel("Time-savings-adjusted workplace AI exposure (%; U.S. employment in parentheses)")
    ax1.set_title("Panel A. Workplace AI Exposure in Major Occupations", pad=12)
    grid_dotted(ax1, axis="x")
    despine(ax1, keep=("bottom",))
    ax1.tick_params(axis="y", length=0)

    leg_handles = [
        Patch(facecolor=BLUE, edgecolor="none", label="Exposed occupation"),
        Patch(facecolor=BLUE_DEEP, edgecolor="none", label="Running example (bookkeeping)"),
        Patch(facecolor=NEUTRAL, edgecolor="none", label="Low-exposure contrast"),
    ]
    leg1 = ax1.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.155),
        ncol=3,
        fontsize=8.9,
        columnspacing=1.1,
        handletextpad=0.45,
        frameon=False,
    )

    # Panel B: 2024-2025 Job-Posting Growth by Exposure Quartile
    bm = curv["a_api_ee_clean"]["bin_means"]
    order = [
        ("zero_exposure", "Zero\n($E = 0$)"),
        ("Q1_low", "Q1\n(Low)"),
        ("Q2", "Q2\n(Mod-low)"),
        ("Q3", "Q3\n(Mod-high)"),
        ("Q4_high", "Q4\n(High $E$)"),
    ]
    labels = [lbl for _, lbl in order]
    vals = [100.0 * bm[k]["mean_dlog_ads"] for k, _ in order]
    mean_e = [bm[k]["mean_a"] for k, _ in order]
    colors = [NEUTRAL, HEAT(0.24), HEAT(0.46), HEAT(0.66), HEAT(0.84)]

    x_pos = np.arange(len(order))
    bars = ax2.bar(x_pos, vals, width=0.56, color=colors, edgecolor="none", zorder=3)
    ax2.axhline(0, color=SECONDARY, linewidth=1.0, zorder=4)

    for i, (bar, v, e) in enumerate(zip(bars, vals, mean_e)):
        cx = bar.get_x() + bar.get_width() / 2.0
        val_col = HEAT(0.92) if i == len(order) - 1 else INK
        ax2.text(
            cx,
            v - 0.75,
            f"{v:.1f}%",
            ha="center",
            va="top",
            fontsize=9.9,
            fontweight="bold",
            color=val_col,
        )
        ax2.text(
            cx,
            0.55,
            f"$\\bar{{E}}={100.0 * e:.1f}\\%$",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=FAINT,
        )

    c_ee = curv["a_api_ee_clean"]
    n_socs = c_ee["n_socs"]
    lin_slope = c_ee["linear_slope"]
    lin_r2 = c_ee["linear_r2"]
    slope_1sd = 100.0 * c_ee["linear_slope_per_1sd"]
    stat_box(
        ax2,
        f"{n_socs} matched occupations\nWLS slope: {lin_slope:.2f} ($R^2 = {lin_r2:.3f}$)\n1-SD effect: {slope_1sd:.1f} pp",
        0.04,
        0.05,
        ha="left",
        va="bottom",
        fontsize=9.2,
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=9.8)
    ax2.set_ylim(-24.5, 3.2)
    ax2.set_ylabel("Mean 2024-2025 log posting growth (%)")
    ax2.set_title("Panel B. 2024-2025 Job-Posting Growth by Exposure", pad=12)
    grid_dotted(ax2, axis="y")
    despine(ax2, keep=("bottom", "left"))

    extras = title_block(
        fig,
        "Workplace AI Exposure and Recent Hiring Contractions",
        "Enterprise API workplace time-savings exposure across major occupations (left) and 2024-2025 job-posting growth by exposure quartile (right).",
        y=0.975,
        gap=0.050,
    )
    save_fig(fig, "fig1_exposure_and_postings", extra_artists=extras + [leg1])


# Figure 2: Career Transition Calibration Across Observed Moves
def build_fig2():
    val = pd.read_csv(OUT_DATA / "stage2" / "transition_validation_metrics.csv")
    s2_rec = json.loads((OUT_DATA / "stage2" / "stage2_receipt.json").read_text())
    z = np.load(OUT_DATA / "stage2" / "stage2_routes.npz", allow_pickle=True)
    soc_df = pd.read_csv(OUT_DATA / "stage1" / "soc_exposure_and_attrition.csv")
    titles = dict(zip(soc_df["soc_code"], soc_df["title"]))

    v25 = val[val["eval_split"].astype(str) == "2025"]
    eb_row = v25[v25["model"] == "eb_ppml_selected_k500"].iloc[0]
    pp_row = v25[v25["model"] == "economic_ppml_2010_2022"].iloc[0]
    total_moves_m = float(s2_rec["counts_totals"]["2010_2025"]) / 1_000_000.0

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 6.0), gridspec_kw={"width_ratios": [1.0, 1.32]}
    )
    fig.subplots_adjust(top=0.80, bottom=0.20, left=0.065, right=0.975, wspace=0.48)

    # Panel A: Held-out 2025 prediction accuracy
    metrics = ["Top-5\ncoverage", "Top-10\ncoverage", "Cross-occupation\ntop-5"]
    eb_vals = [
        100.0 * eb_row["top5_coverage"],
        100.0 * eb_row["top10_coverage"],
        100.0 * eb_row["cross_soc_top5_coverage"],
    ]
    pp_vals = [
        100.0 * pp_row["top5_coverage"],
        100.0 * pp_row["top10_coverage"],
        100.0 * pp_row["cross_soc_top5_coverage"],
    ]

    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax1.bar(x - w / 2 - 0.015, eb_vals, width=w, color=BLUE, edgecolor="none", zorder=3)
    b2 = ax1.bar(x + w / 2 + 0.015, pp_vals, width=w, color=ORANGE, edgecolor="none", zorder=3)

    for bar in b1:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.1,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color=BLUE_DEEP,
        )
    for bar in b2:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.1,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.4,
            fontweight="bold",
            color=ORANGE_DEEP,
        )

    n_moves_m = float(eb_row["n_eval_moves"]) / 1_000_000.0
    stat_box(
        ax1,
        f"{n_moves_m:.2f}M held-out 2025 moves\n"
        f"Log-loss: {eb_row['log_loss']:.2f} vs. {pp_row['log_loss']:.2f}",
        0.97,
        0.96,
        ha="right",
        va="top",
        fontsize=9.1,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9.8)
    ax1.set_ylim(0, 74)
    ax1.set_ylabel("Share of actual 2025 moves captured (%)")
    ax1.set_title("Panel A. Held-Out 2025 Prediction Accuracy", pad=12)
    grid_dotted(ax1, axis="y")
    despine(ax1, keep=("bottom", "left"))

    # Panel B: Bookkeeping clerks top 8 destination probabilities
    socs = [str(s) for s in z["soc_codes"]]
    idx = socs.index("43-3031")
    eb_p = z["P_eb_deploy_2010_2025"][idx]
    pp_p = z["P_ppml_deploy_2010_2025"][idx]
    top_idx = np.argsort(eb_p)[::-1][:8]

    short_names = {
        "43-3031": "Bookkeeping clerks (same role)",
        "13-2011": "Accountants and auditors",
        "43-6014": "Secretaries and admin assistants",
        "11-3031": "Financial managers",
        "43-3021": "Billing and posting clerks",
        "13-2051": "Financial analysts",
        "43-1011": "Office and admin supervisors",
        "11-1021": "General and operations managers",
    }
    ylabels = [short_names.get(socs[j], titles.get(socs[j], socs[j])[:30]) for j in top_idx][::-1]
    eb_top = [100.0 * eb_p[j] for j in top_idx][::-1]
    pp_top = [100.0 * pp_p[j] for j in top_idx][::-1]

    y = np.arange(len(ylabels))
    for yi in range(0, len(ylabels), 2):
        ax2.axhspan(yi - 0.48, yi + 0.48, color=ROW_BAND, zorder=0)

    h = 0.35
    ax2.barh(y + h / 2 + 0.015, eb_top, height=h, color=BLUE, edgecolor="none", zorder=3)
    ax2.barh(y - h / 2 - 0.015, pp_top, height=h, color=ORANGE, edgecolor="none", zorder=3)

    for yi, ev, pv in zip(y, eb_top, pp_top):
        ax2.text(
            ev + 0.45,
            yi + h / 2 + 0.015,
            f"{ev:.1f}%",
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold",
            color=BLUE_DEEP,
        )
        ax2.text(
            pv + 0.45,
            yi - h / 2 - 0.015,
            f"{pv:.1f}%",
            va="center",
            ha="left",
            fontsize=8.7,
            color=ORANGE_DEEP,
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(ylabels, fontsize=9.8, color=INK)
    ax2.set_ylim(-0.6, len(ylabels) - 0.4)
    ax2.set_xlim(0, 32.5)
    ax2.set_xlabel("Destination transition probability (%)")
    ax2.set_title("Panel B. Top Destination Occupations from Bookkeeping Clerks", pad=12)
    grid_dotted(ax2, axis="x")
    despine(ax2, keep=("bottom",))
    ax2.tick_params(axis="y", length=0)

    shared_handles = [
        Patch(facecolor=BLUE, edgecolor="none", label="Calibrated routing matrix (Lightcast + prior)"),
        Patch(facecolor=ORANGE, edgecolor="none", label="Structural economic prior only"),
    ]
    leg = fig.legend(
        handles=shared_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.025),
        ncol=2,
        fontsize=9.8,
        columnspacing=2.2,
        handletextpad=0.6,
        frameon=False,
    )

    extras = title_block(
        fig,
        f"Occupational Transition Calibration Across {total_moves_m:.1f} Million Observed Moves",
        "Held-out 2025 prediction accuracy (left) and calibrated destination occupations for bookkeeping clerks (right).",
        y=0.975,
        gap=0.055,
    )
    save_fig(fig, "fig2_transition_calibration", extra_artists=extras + [leg])


# Figure 3: Shared-Receiver Congestion & Cook County Local Crowding
def build_fig3():
    sc = pd.read_csv(OUT_DATA / "stage3" / "scenario_absorption_summary.csv")
    rec = json.loads((OUT_DATA / "stage3" / "stage3_receipt.json").read_text())
    cook = pd.read_csv(OUT_DATA / "stage3" / "cook_bookkeeping_deep_dive.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 6.0), gridspec_kw={"width_ratios": [1.08, 1.05]}
    )
    fig.subplots_adjust(top=0.80, bottom=0.22, left=0.06, right=0.975, wspace=0.40)

    # Panel A: Primary matrix across N_US in {300k, 1.5M, 3.0M} and beta in {0, 4, 8}
    primary_keys = [
        f"a_api_ee_clean__lam0__X{x_k}k__b{b}"
        for x_k in (300, 1500, 3000)
        for b in (0, 4, 8)
    ]
    prim = sc[sc["scenario_key"].isin(primary_keys)].copy()
    assert len(prim) == 9, f"Expected 9 primary scenarios for Fig 3, got {len(prim)}"
    prim["X_k"] = np.round(prim["target_X"] / 1000.0).astype(int)
    prim = prim.sort_values(["X_k", "beta"])

    x_positions = [0.0, 0.85, 1.70, 3.15, 4.00, 4.85, 6.30, 7.15, 8.00]
    own_drops = 100.0 * (prim["dmp_total_drop_6m"].values - prim["dmp_pure_cong_6m"].values)
    shared_drops = 100.0 * prim["dmp_pure_cong_6m"].values
    totals = own_drops + shared_drops
    betas = prim["beta"].values

    for sep_x in (2.425, 5.575):
        ax1.axvline(sep_x, color=GRID, linestyle="-", linewidth=0.9, zorder=1)

    ax1.bar(x_positions, shared_drops, width=0.62, color=BLUE_DARK, edgecolor="none", zorder=3)
    ax1.bar(
        x_positions,
        own_drops,
        bottom=shared_drops,
        width=0.62,
        color=BLUE_SOFT,
        edgecolor="none",
        zorder=3,
    )
    for xp, sh in zip(x_positions, shared_drops):
        ax1.plot([xp - 0.31, xp + 0.31], [sh, sh], color=SURFACE, linewidth=0.9, zorder=4)

    ctrl = rec["ai_composition_equal_cz_headcount_1500k"]
    emp_ctrl = 100.0 * ctrl["emp_ctrl_dmp_drop_6m"]

    for i, (xp, tot, sh) in enumerate(zip(x_positions, totals, shared_drops)):
        ax1.text(
            xp,
            tot + 0.08,
            f"{tot:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold",
            color=INK,
        )
        if tot >= 1.2:
            pct_sh = 100.0 * sh / tot
            # At 1.5M beta=4 (i == 4), sit cleanly below the orange control diamond at 1.08 pp
            y_txt = 0.44 if (i == 4) else (sh / 2.0)
            ax1.text(
                xp,
                y_txt,
                f"{pct_sh:.0f}%",
                ha="center",
                va="center",
                fontsize=8.5,
                color=SURFACE,
                fontweight="bold",
                zorder=5,
            )

    ax1.scatter(
        [4.00],
        [emp_ctrl],
        s=115,
        marker="D",
        color=ORANGE,
        edgecolors=SURFACE,
        linewidths=1.4,
        zorder=7,
    )

    ax1.set_xticks(x_positions)
    ax1.set_xticklabels([f"$\\beta={int(b)}$" for b in betas], fontsize=9.2)
    group_lbls = []
    for center, lbl in [
        (0.85, "300k/yr\n(Mild)"),
        (4.00, "1.5M/yr\n(Primary)"),
        (7.15, "3.0M/yr\n(Severe)"),
    ]:
        group_lbls.append(
            ax1.text(
                center,
                -0.44,
                lbl,
                ha="center",
                va="top",
                fontsize=9.6,
                fontweight="bold",
                color=INK,
            )
        )

    ax1.set_ylim(0, 3.85)
    ax1.set_xlim(-0.55, 8.55)
    ax1.set_ylabel("6-month job-finding drop (percentage points)")
    ax1.set_title("Panel A. National 6-Month Job-Finding Drop", pad=12)
    grid_dotted(ax1, axis="y")
    despine(ax1, keep=("bottom", "left"))

    # Panel B: Inside Cook County, IL (1.5M Shock) for 6 exposed occupations
    cook_specs = [
        ("15-1252", "Software developers"),
        ("43-3031", "Bookkeeping clerks"),
        ("13-2011", "Accountants and auditors"),
        ("43-4051", "Customer service reps."),
        ("43-6014", "Secretaries & admin assts."),
        ("43-9061", "General office clerks"),
    ]
    cook_idx = cook.set_index("soc_code")
    c_rows = []
    for code, lbl in cook_specs:
        r = cook_idx.loc[code]
        tot = 100.0 * float(r["total_drop_6m_1500k"])
        sh = 100.0 * float(r["pure_cong_drop_6m_1500k"])
        own = tot - sh
        c_rows.append({"code": code, "label": lbl, "tot": tot, "shared": sh, "own": own})
    df_b = pd.DataFrame(c_rows).sort_values("tot", ascending=True).reset_index(drop=True)

    y = np.arange(len(df_b))
    for yi in range(0, len(df_b), 2):
        ax2.axhspan(yi - 0.45, yi + 0.45, color=ROW_BAND, zorder=0)

    bh = 0.56
    ax2.barh(y, df_b["shared"], height=bh, color=BLUE_DARK, edgecolor="none", zorder=3)
    ax2.barh(
        y,
        df_b["own"],
        left=df_b["shared"],
        height=bh,
        color=BLUE_SOFT,
        edgecolor="none",
        zorder=3,
    )
    for yi, sh in enumerate(df_b["shared"]):
        ax2.plot([sh, sh], [yi - bh / 2.0, yi + bh / 2.0], color=SURFACE, linewidth=0.9, zorder=4)

    for yi, row in df_b.iterrows():
        pct_sh = 100.0 * row["shared"] / row["tot"]
        txt = ax2.text(
            row["tot"] + 0.09,
            yi,
            f"{row['tot']:.2f} pp ({pct_sh:.0f}% shared)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="normal",
            color=INK,
            zorder=6,
        )
        halo(txt, width=2.2)

    ax2.set_yticks(y)
    ax2.set_yticklabels(df_b["label"].values, fontsize=9.8, color=INK)

    ax2.set_ylim(-0.62, len(df_b) - 0.38)
    ax2.set_xlim(0, 4.85)
    ax2.set_xlabel("6-month job-finding drop (percentage points)")
    ax2.set_title("Panel B. Inside Cook County, IL (1.5M Shock)", pad=12)
    grid_dotted(ax2, axis="x")
    despine(ax2, keep=("bottom",))
    ax2.tick_params(axis="y", length=0)

    # Shared legend centered beneath both panels
    shared_leg = [
        Patch(facecolor=BLUE_DARK, edgecolor="none", label="Cross-occupation crowding"),
        Patch(facecolor=BLUE_SOFT, edgecolor="none", label="Own-occupation crowding"),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=ORANGE,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            markersize=8.5,
            label=f"Equal-CZ downturn control ({emp_ctrl:.2f} pp at 1.5M)",
        ),
    ]
    leg = fig.legend(
        handles=shared_leg,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.015),
        ncol=3,
        fontsize=9.5,
        columnspacing=1.8,
        handletextpad=0.55,
        frameon=False,
    )

    extras = title_block(
        fig,
        "Cross-Occupation Crowding and Multi-Occupation Displacement",
        "Cross-occupation crowding drives most of the national job-finding drop (left) and dominates inside local markets like Cook County (right).",
        y=0.975,
        gap=0.052,
    )
    save_fig(fig, "fig3_shared_congestion", extra_artists=extras + group_lbls + [leg])


# Figure 4: Full U.S. Commuting-Zone Choropleth of Six-Month Adjustment Difficulty
def build_fig4():
    if is_public_smoke_mode() and not COUNTY_SHAPE_PATH.exists():
        print("[SKIP] fig4_us_cz_stress_map skipped in public-smoke mode (Census county shapefile not present).")
        return
    cz = pd.read_csv(OUT_DATA / "stage3" / "cz_summary_primary.csv")
    n_cz = int(cz["cz_id"].nunique())
    counties = load_county_shapes(include_pr=False)
    c2cz = load_county_to_cz()

    gdf = counties.merge(c2cz, on="county_fips", how="left", validate="1:1").merge(
        cz[["cz_id", "cz_name", "q_joint_6m_n_weighted", "E_total"]],
        on="cz_id",
        how="left",
        validate="m:1",
    )
    gdf["q_pct"] = 100.0 * gdf["q_joint_6m_n_weighted"]

    states = counties.dissolve(by="statefp").boundary
    cz_gdf = (
        gdf[gdf["cz_id"].notna()]
        .dissolve(by="cz_id", aggfunc={"q_pct": "first", "cz_name": "first"})
        .reset_index()
    )

    vmin, vmax = 10.0, 30.0
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)

    fig, ax = plt.subplots(figsize=(16.0, 9.0))
    cz_gdf.plot(
        column="q_pct",
        ax=ax,
        cmap=HEAT,
        norm=norm,
        linewidth=0.15,
        edgecolor=SURFACE,
        legend=True,
        missing_kwds={"color": MAP_MISSING},
        legend_kwds={"shrink": 0.58, "aspect": 26, "pad": 0.01},
    )
    states.plot(ax=ax, color=STATE_LINE, linewidth=0.40)
    ax.set_axis_off()

    subtitle = (
        "Post-shock share of displaced workers unabsorbed at 6 months across "
        f"{n_cz} U.S. commuting zones (1.5M annual shock)."
    )
    ax.set_title(
        "Geographic Distribution of 6-Month Non-Reemployment Rates",
        fontsize=17,
        fontweight="bold",
        pad=32,
    )
    sub_artist = ax.text(
        0.5,
        1.008,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=11.2,
        color=FAINT,
    )

    cax = fig.axes[-1]
    cax.set_ylabel("")
    cax.set_xlabel("Post-Shock 6-Month\nNon-Reemployment Rate", fontsize=11, color=INK, labelpad=10)
    cax.xaxis.set_label_position("bottom")
    cax.tick_params(length=3, width=0.7, color=SPINE, labelsize=10.5, labelcolor=INK)
    for sp in cax.spines.values():
        sp.set_edgecolor(SPINE)
        sp.set_linewidth(0.6)
    cax.set_yticks([10, 15, 20, 25, 30])
    cax.set_yticklabels([r"$\leq$10%", "15%", "20%", "25%", "30%+"])

    save_fig(fig, "fig4_us_cz_stress_map", extra_artists=[sub_artist, cax.xaxis.label])


# Figure 5: At-Risk Occupation Comparison vs. Manning-Aguirre (NT beyond_manning)
def build_fig5():
    s3 = np.load(OUT_DATA / "stage3" / "stage3_cell_outputs.npz", allow_pickle=True)
    soc_df = pd.read_csv(OUT_DATA / "stage1" / "soc_exposure_and_attrition.csv")
    titles = dict(zip(soc_df["soc_code"], soc_df["title"]))

    cz_ids = [str(c) for c in s3["cz_ids"]]
    n_cz = len(cz_ids)
    soc_codes = [str(s) for s in s3["soc_codes"]]
    E = s3["E"].astype(np.float64)
    q_joint = 1.0 - s3["F_joint_6m_1500k"].astype(np.float64)
    manning_soc, _ = load_manning_on_782_socs(soc_codes)

    man_mat = np.broadcast_to(manning_soc[None, :], E.shape)
    cell_mask = (E > 0) & np.isfinite(man_mat)
    n_matched_cells = int(cell_mask.sum())

    cell_pct = np.full_like(E, np.nan)
    cell_pct[cell_mask] = 100.0 * percentile_rank(q_joint[cell_mask], E[cell_mask])

    valid_soc = np.isfinite(manning_soc) & (E.sum(axis=0) > 0)
    n_matched_socs = int(valid_soc.sum())
    soc_idx_v = np.where(valid_soc)[0]
    soc_E = E[:, valid_soc].sum(axis=0)
    soc_q = (E[:, valid_soc] * q_joint[:, valid_soc]).sum(axis=0) / soc_E
    soc_man = manning_soc[valid_soc]

    man_pct = 100.0 * percentile_rank(soc_man, soc_E)
    our_pct = 100.0 * percentile_rank(soc_q, soc_E)

    occ_all = pd.DataFrame(
        {
            "soc_idx": soc_idx_v,
            "soc_code": [soc_codes[i] for i in soc_idx_v],
            "occupation_title": [titles.get(soc_codes[i], soc_codes[i]) for i in soc_idx_v],
            "E": soc_E,
            "manning_score": soc_man,
            "manning_pct": man_pct,
            "q_joint_pct": 100.0 * soc_q,
            "our_pct": our_pct,
        }
    )

    top10_desc = occ_all.sort_values(["manning_score", "E"], ascending=[False, False]).head(10).reset_index(drop=True)

    print(f"\n=== Figure 5: Top 10 Manning-Aguirre Occupations ({n_matched_socs} matched SOCs, {n_matched_cells:,} matched cells) ===")
    for rank_i, r in top10_desc.iterrows():
        j = int(r["soc_idx"])
        m = E[:, j] > 0
        cp = cell_pct[m, j]
        ew = E[m, j]
        p5 = weighted_quantile(cp, ew, 0.05)
        p95 = weighted_quantile(cp, ew, 0.95)
        print(
            f"  {rank_i + 1:2d}. {r['soc_code']} | {r['occupation_title']:<78s} | "
            f"E={r['E']:9,.0f} | man_score={r['manning_score']:.4f} | man_pct={r['manning_pct']:5.1f} | "
            f"q_joint={r['q_joint_pct']:5.2f}% | our_pct={r['our_pct']:5.1f} | "
            f"n_cz={int(m.sum()):3d} | cells_p5_p95={p5:4.1f}-{p95:4.1f}"
        )

    # Row 0 draws at the bottom, so ascending puts Manning's #1 most vulnerable on top
    occ = top10_desc.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12.0, 7.8))
    fig.subplots_adjust(top=0.84, bottom=0.245, left=0.30, right=0.965)

    for y in range(0, len(occ), 2):
        ax.axhspan(y - 0.5, y + 0.5, color=ROW_BAND, zorder=0)

    rng = np.random.default_rng(7)
    for y, (_, r) in enumerate(occ.iterrows()):
        j = int(r["soc_idx"])
        m = E[:, j] > 0
        cells = cell_pct[m, j]
        weights = E[m, j]
        jitter = rng.uniform(-0.26, 0.26, len(cells))
        sizes = 2.0 + 58.0 * weights / weights.max()
        ax.scatter(
            cells,
            y + jitter,
            s=sizes,
            color=NEUTRAL,
            alpha=0.52,
            edgecolor="none",
            zorder=2,
            rasterized=True,
        )
        ax.scatter(
            [r["manning_pct"]],
            [y],
            s=108,
            marker="D",
            color=ORANGE,
            zorder=5,
            edgecolor=SURFACE,
            linewidth=1.35,
        )
        ax.scatter(
            [r["our_pct"]],
            [y],
            s=108,
            marker="D",
            color=BLUE_DEEP,
            zorder=6,
            edgecolor=SURFACE,
            linewidth=1.35,
        )

    row_labels = [_wrap_occupation_title(s, width=30, lines=2) for s in occ["occupation_title"]]
    tallest = max(s.count("\n") for s in row_labels) + 1
    ax.set_yticks(range(len(occ)))
    ax.set_yticklabels(row_labels, fontsize=10.0 if tallest < 3 else 8.8, color=INK)
    ax.set_ylim(-0.7, len(occ) - 0.3)
    ax.set_xlim(-2, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    despine(ax, keep=("bottom", "left"))
    grid_dotted(ax, axis="x")
    ax.set_xlabel("National percentile rank (higher = higher vulnerability or non-reemployment risk)", fontsize=11)

    header = (
        "Manning-Aguirre's 10 most vulnerable occupations vs. local post-shock 6-month\n"
        f"non-reemployment ranks across {n_cz} commuting zones (primary 1.5M-worker wave)."
    )
    fig.text(0.5, 0.864, header, ha="center", va="bottom", fontsize=10.4, color=SECONDARY, linespacing=1.35)
    fig.text(
        0.5,
        0.922,
        "Within-Occupation Variation Across Commuting Zones",
        ha="center",
        va="bottom",
        fontsize=14.5,
        fontweight="bold",
        color=INK,
    )

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=NEUTRAL,
            markeredgecolor="none",
            markersize=7.0,
            label="Commuting-zone rank under stress test (sized by local employment)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=BLUE_DEEP,
            markeredgecolor=SURFACE,
            markeredgewidth=0.8,
            markersize=9.0,
            label="Occupation national-mean risk under stress test (percentile rank of mean risk)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=ORANGE,
            markeredgecolor=SURFACE,
            markeredgewidth=0.8,
            markersize=9.0,
            label="Manning-Aguirre vulnerability index (national occupation rank)",
        ),
    ]
    leg = ax.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.175),
        bbox_transform=fig.transFigure,
        ncol=1,
        fontsize=9.2,
        columnspacing=1.6,
        handletextpad=0.9,
        labelspacing=1.15,
        borderpad=0.95,
        frameon=True,
    )
    leg.get_frame().set_facecolor(SURFACE)
    leg.get_frame().set_edgecolor(EDGE_LIGHT)
    leg.get_frame().set_linewidth(0.9)

    # Measure label width dynamically and symmetrize plot margins exactly like NT beyond_manning.png
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    edge = ax.get_position().x0 * fig.bbox.width
    lab_w = max(edge - t.get_window_extent(rend).x0 for t in ax.get_yticklabels()) / fig.bbox.width
    left = lab_w + 0.028
    fig.subplots_adjust(left=left, right=1.0 - left)
    save_fig(fig, "fig5_manning_divergence", tight=False)


# Figure 6: Horse Race Predicting Actual Worker Non-Reemployment (Single Panel)
def build_fig6():
    s4c_rec = json.loads((OUT_DATA / "stage4" / "lightcast_2023_2025_validation_receipt.json").read_text())
    reg4c = pd.read_csv(OUT_DATA / "stage4" / "lightcast_2023_2025_validation_regressions.csv")

    pg_all = reg4c[reg4c["sample"] == "posgap_2023_2025"].copy()
    pg_mat = reg4c[reg4c["sample"] == "posgap_2023_2025_mature"].copy()

    n_all_m = float(s4c_rec["posgap_2023_2025"]["n_workers"]) / 1_000_000.0
    n_mat_m = float(s4c_rec["posgap_2023_2025_mature"]["n_workers"]) / 1_000_000.0

    def pick(df, spec, pred):
        return df[(df["spec"] == spec) & (df["predictor"] == pred)].iloc[0]

    def t_half_width(se_pp, df_t):
        return float(stats.t.ppf(0.975, df=max(int(df_t), 1))) * float(se_pp)

    def fmt_p(p):
        if p < 1e-16:
            return "$p < 10^{-16}$"
        if p < 0.001:
            return "$p < 0.001$"
        return f"$p = {p:.3f}$"

    r_all_ja = pick(pg_all, "joint_q0_vs_manning", "q0")
    r_all_jm = pick(pg_all, "joint_q0_vs_manning", "manning")
    r_all_ta = pick(pg_all, "joint_q0_vs_neg_theta_own", "q0")
    r_all_tt = pick(pg_all, "joint_q0_vs_neg_theta_own", "neg_theta_own")
    r_all_ua = pick(pg_all, "joint_q0_vs_occ_u_cz_u", "q0")
    r_all_uo = pick(pg_all, "joint_q0_vs_occ_u_cz_u", "occ_u")

    r_mat_ja = pick(pg_mat, "joint_q0_vs_manning", "q0")
    r_mat_jm = pick(pg_mat, "joint_q0_vs_manning", "manning")
    r_mat_fe_a = pick(pg_mat, "within_occ_FE_q0_vs_cz_u", "q0_within_occ")
    r_mat_fe_c = pick(pg_mat, "within_occ_FE_q0_vs_cz_u", "cz_u_within_occ")

    df_all_m = max(min(int(r_all_ja["n_czs"]), int(r_all_ja["n_msipps"])) - 1, 1)
    df_mat_m = max(min(int(r_mat_ja["n_czs"]), int(r_mat_ja["n_msipps"])) - 1, 1)

    sections = [
        (
            f"2023-2025 LIGHTCAST POSITIVE-GAP ({n_all_m:.2f}M; Two-Way Clustered 95% CI)",
            [
                [
                    (
                        r"Joint vs. Manning-Aguirre: Stress-test baseline ($u(6)$)",
                        float(r_all_ja["beta_pp"]),
                        t_half_width(float(r_all_ja["se_twoway_cz_msipp_pp"]), df_all_m),
                        BLUE,
                        fmt_p(float(r_all_ja["p_twoway_cz_msipp"])),
                        True,
                    ),
                    (
                        "Joint vs. Manning-Aguirre: Manning-Aguirre",
                        float(r_all_jm["beta_pp"]),
                        t_half_width(float(r_all_jm["se_twoway_cz_msipp_pp"]), df_all_m),
                        ORANGE,
                        fmt_p(float(r_all_jm["p_twoway_cz_msipp"])),
                        False,
                    ),
                ],
                [
                    (
                        r"Joint vs. own-occ. tightness: Stress-test baseline ($u(6)$)",
                        float(r_all_ta["beta_pp"]),
                        t_half_width(float(r_all_ta["se_twoway_cz_soc_pp"]), int(r_all_ta["df_twoway_cz_soc"])),
                        BLUE,
                        fmt_p(float(r_all_ta["p_twoway_cz_soc"])),
                        True,
                    ),
                    (
                        "Joint vs. own-occ. tightness: Own-occ. tightness (no transitions)",
                        float(r_all_tt["beta_pp"]),
                        t_half_width(float(r_all_tt["se_twoway_cz_soc_pp"]), int(r_all_tt["df_twoway_cz_soc"])),
                        GREY_COMP,
                        fmt_p(float(r_all_tt["p_twoway_cz_soc"])),
                        False,
                    ),
                ],
                [
                    (
                        r"Joint vs. CPS + LAUS unemp.: Stress-test baseline ($u(6)$)",
                        float(r_all_ua["beta_pp"]),
                        t_half_width(float(r_all_ua["se_twoway_cz_soc_pp"]), int(r_all_ua["df_twoway_cz_soc"])),
                        BLUE,
                        fmt_p(float(r_all_ua["p_twoway_cz_soc"])),
                        True,
                    ),
                    (
                        "Joint vs. CPS + LAUS unemp.: National occ. unemp. (CPS)",
                        float(r_all_uo["beta_pp"]),
                        t_half_width(float(r_all_uo["se_twoway_cz_soc_pp"]), int(r_all_uo["df_twoway_cz_soc"])),
                        GREY_COMP,
                        fmt_p(float(r_all_uo["p_twoway_cz_soc"])),
                        False,
                    ),
                ],
            ],
        ),
        (
            f"2023-2025 MATURE POSITIVE-GAP ({n_mat_m:.2f}M; Uncensored 6+ Mo. Profiles)",
            [
                [
                    (
                        r"Joint vs. Manning-Aguirre: Stress-test baseline ($u(6)$)",
                        float(r_mat_ja["beta_pp"]),
                        t_half_width(float(r_mat_ja["se_twoway_cz_msipp_pp"]), df_mat_m),
                        BLUE,
                        fmt_p(float(r_mat_ja["p_twoway_cz_msipp"])),
                        True,
                    ),
                    (
                        "Joint vs. Manning-Aguirre: Manning-Aguirre",
                        float(r_mat_jm["beta_pp"]),
                        t_half_width(float(r_mat_jm["se_twoway_cz_msipp_pp"]), df_mat_m),
                        ORANGE,
                        fmt_p(float(r_mat_jm["p_twoway_cz_msipp"])),
                        False,
                    ),
                ],
                [
                    (
                        r"Within-occ. FE vs. LAUS: Stress-test baseline ($u(6)$)",
                        float(r_mat_fe_a["beta_pp"]),
                        t_half_width(float(r_mat_fe_a["se_twoway_cz_soc_pp"]), int(r_mat_fe_a["df_twoway_cz_soc"])),
                        BLUE_DEEP,
                        fmt_p(float(r_mat_fe_a["p_twoway_cz_soc"])),
                        True,
                    ),
                    (
                        "Within-occ. FE vs. LAUS: Commuting-zone unemp. (LAUS)",
                        float(r_mat_fe_c["beta_pp"]),
                        t_half_width(float(r_mat_fe_c["se_twoway_cz_soc_pp"]), int(r_mat_fe_c["df_twoway_cz_soc"])),
                        GREY_COMP,
                        fmt_p(float(r_mat_fe_c["p_twoway_cz_soc"])),
                        False,
                    ),
                ],
            ],
        ),
    ]

    placed = []
    headers = []
    pair_bands = []
    dividers = []
    y_cur = 0.0
    pair_idx = 0
    for si, (sec_hdr, pairs) in enumerate(sections):
        if si > 0:
            dividers.append(y_cur + 0.18)
            y_cur -= 0.72
        headers.append((y_cur + 0.62, sec_hdr))
        for pi, pair in enumerate(pairs):
            if pi > 0:
                y_cur -= 0.32
            y_top = y_cur
            for row in pair:
                placed.append((y_cur, row))
                y_cur -= 0.78
            y_bot = y_cur + 0.78
            if pair_idx % 2 == 0:
                pair_bands.append((y_bot - 0.36, y_top + 0.36))
            pair_idx += 1

    fig, ax = plt.subplots(1, 1, figsize=(12.6, 7.5))
    fig.subplots_adjust(top=0.84, bottom=0.165, left=0.415, right=0.965)

    for yb, yt in pair_bands:
        ax.axhspan(yb, yt, color=ROW_BAND, zorder=0)

    for dy in dividers:
        ax.axhline(dy, color=EDGE_LIGHT, linestyle="-", linewidth=1.0, zorder=1)

    ax.axvline(0.0, color=SECONDARY, linewidth=1.1, zorder=2)

    for yi, (lbl, est, ci, col, ptxt, is_ours) in placed:
        lo, hi = est - ci, est + ci
        ax.plot([lo, hi], [yi, yi], color=col, linewidth=2.5, solid_capstyle="round", zorder=4)
        ax.scatter(
            [est],
            [yi],
            s=96,
            facecolor=col,
            edgecolor=SURFACE,
            linewidth=1.45,
            zorder=5,
        )
        txt_col = BLUE_DEEP if is_ours else (ORANGE_DEEP if col == ORANGE else SECONDARY)
        val_txt = ax.text(
            max(hi, 0.0) + 0.32,
            yi,
            f"{est:+.2f} pp ({ptxt})",
            va="center",
            ha="left",
            fontsize=9.2,
            color=txt_col,
            fontweight="bold" if is_ours else "normal",
            zorder=6,
        )
        halo(val_txt, width=2.2)

    hdr_artists = []
    for hy, htxt in headers:
        hdr_artists.append(
            ax.annotate(
                htxt,
                xy=(-0.67, hy),
                xycoords=("axes fraction", "data"),
                ha="left",
                va="center",
                fontsize=8.8,
                color=FAINT,
                fontweight="bold",
            )
        )

    ax.set_yticks([yi for yi, _ in placed])
    ax.set_yticklabels([r[0] for _, r in placed], fontsize=9.6, color=INK)
    for tick, (_, row) in zip(ax.get_yticklabels(), placed):
        if row[5]:
            tick.set_fontweight("bold")
            tick.set_color(BLUE_DEEP if row[3] == BLUE_DEEP else INK)

    min_lo = min(r[1] - r[2] for _, r in placed)
    max_hi = max(r[1] + r[2] for _, r in placed)
    x_lo = min(-5.2, float(np.floor((min_lo - 0.8) / 2.0) * 2.0))
    x_hi = max(13.8, float(np.ceil((max_hi + 4.8) / 2.0) * 2.0))
    ax.set_ylim(y_cur + 0.25, 1.05)
    ax.set_xlim(x_lo, x_hi)
    tick_start = int(np.ceil(x_lo / 2.0) * 2)
    tick_end = int(np.floor((x_hi - 0.5) / 2.0) * 2)
    ax.set_xticks(list(range(tick_start, tick_end + 1, 2)))
    ax.set_xlabel("Non-reemployment effect per +1 SD of predictor (percentage points, 95% CI)", fontsize=10.8)
    grid_dotted(ax, axis="x")
    despine(ax, keep=("bottom",))
    ax.tick_params(axis="y", length=0)

    leg_handles = [
        Line2D(
            [0],
            [0],
            color=BLUE,
            lw=2.5,
            marker="o",
            markersize=8.0,
            markerfacecolor=BLUE,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            label=r"Stress-test baseline ($u(6)$)",
        ),
        Line2D(
            [0],
            [0],
            color=BLUE_DEEP,
            lw=2.5,
            marker="o",
            markersize=8.0,
            markerfacecolor=BLUE_DEEP,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            label=r"Within-occupation local $u(6)$",
        ),
        Line2D(
            [0],
            [0],
            color=ORANGE,
            lw=2.5,
            marker="o",
            markersize=8.0,
            markerfacecolor=ORANGE,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            label="Manning-Aguirre index",
        ),
        Line2D(
            [0],
            [0],
            color=GREY_COMP,
            lw=2.5,
            marker="o",
            markersize=8.0,
            markerfacecolor=GREY_COMP,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            label="Own-occ. tightness / Cell unemp.",
        ),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.025),
        ncol=4,
        fontsize=9.1,
        columnspacing=1.5,
        handletextpad=0.5,
        frameon=False,
    )

    extras = title_block(
        fig,
        "Horse Race Predicting Actual Worker Non-Reemployment",
        f"Head-to-head regression slopes (+1 SD, 95% CI) in 2023-2025 Lightcast positive-gap separations ({n_all_m:.2f}M all-band; {n_mat_m:.2f}M mature).",
        y=0.968,
        gap=0.048,
        title_fs=15.0,
        sub_fs=10.5,
    )
    save_fig(fig, "fig6_validation_out_of_sample", extra_artists=extras + hdr_artists + [leg])


# Appendix Figure A1: Structural Robustness & Demand-Contraction Suite
def build_figA1():
    sc = pd.read_csv(OUT_DATA / "stage3" / "scenario_absorption_summary.csv")
    rec = json.loads((OUT_DATA / "stage3" / "stage3_receipt.json").read_text())

    def get_row(key):
        return sc[sc["scenario_key"] == key].iloc[0]

    r_prim = get_row("a_api_ee_clean__lam0__X1500k__b4")
    urn = rec["urn_ball_12step_robustness"]
    remote_pct = 100.0 * float(rec["postings_meta"]["ads_weighted_remote_share"])

    specs = [
        (
            r"Primary matching model ($\eta = 0.5$, cap = 10)",
            100.0 * r_prim["dmp_total_drop_6m"],
            100.0 * r_prim["dmp_pure_cong_6m"],
            True,
        ),
        (
            "Unscaled workplace API (no time-savings scaling)",
            100.0 * get_row("a_api_work_clean__lam0__X1500k__b4")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_work_clean__lam0__X1500k__b4")["dmp_pure_cong_6m"],
            False,
        ),
        (
            "Tightness ceiling = 5",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__theta_cap_5")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__theta_cap_5")["dmp_pure_cong_6m"],
            False,
        ),
        (
            "Tightness ceiling = 20",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__theta_cap_20")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__theta_cap_20")["dmp_pure_cong_6m"],
            False,
        ),
        (
            f"Remote national vacancy pool ({remote_pct:.1f}% of ads)",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__remote_national_pool")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__remote_national_pool")["dmp_pure_cong_6m"],
            False,
        ),
        (
            "Gap-return Lightcast transition routes",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__route_gap_return_eb")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__route_gap_return_eb")["dmp_pure_cong_6m"],
            False,
        ),
        (
            "Structural economic prior routes only",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__route_pure_ppml")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__route_pure_ppml")["dmp_pure_cong_6m"],
            False,
        ),
        (
            r"12-step JOLTS urn-ball (fixed routing $P$)",
            100.0 * urn["fixed_P_1500k"]["urn_cong_drop_6m"],
            np.nan,
            False,
        ),
        (
            r"12-step JOLTS urn-ball (vacancy-weighted $Q$)",
            100.0 * urn["vacancy_weighted_Q_1500k"]["urn_cong_drop_6m"],
            np.nan,
            False,
        ),
        (
            r"Higher matching elasticity ($\eta = 0.7$)",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__alpha07_sensitivity")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__alpha07_sensitivity")["dmp_pure_cong_6m"],
            False,
        ),
        (
            "Vacancy freeze (proportional to local shock)",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__vac_freeze_prop_inc_loss")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__vac_freeze_prop_inc_loss")["dmp_pure_cong_6m"],
            False,
        ),
        (
            "Five-year attrition offset (net of normal exits)",
            100.0 * get_row("a_api_ee_clean__attr5yr__X1500k__b4")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__attr5yr__X1500k__b4")["dmp_pure_cong_6m"],
            False,
        ),
        (
            r"Burst arrival wave ($\tau = 0.50$)",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__burst_wave_tau050")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__burst_wave_tau050")["dmp_pure_cong_6m"],
            False,
        ),
        (
            r"Vacancy contraction ($25\% \times E_d$)",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__vac_contraction_25pct_exp")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__vac_contraction_25pct_exp")["dmp_pure_cong_6m"],
            False,
        ),
        (
            r"Vacancy contraction ($100\% \times E_d$)",
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__vac_contraction_100pct_ee")["dmp_total_drop_6m"],
            100.0 * get_row("a_api_ee_clean__lam0__X1500k__b4__vac_contraction_100pct_ee")["dmp_pure_cong_6m"],
            False,
        ),
    ][::-1]

    fig, ax = plt.subplots(1, 1, figsize=(11.6, 7.4))
    fig.subplots_adjust(top=0.84, bottom=0.16, left=0.38, right=0.955)

    y = np.arange(len(specs))
    for yi in range(0, len(specs), 2):
        ax.axhspan(yi - 0.46, yi + 0.46, color=ROW_BAND, zorder=0)

    prim_tot = 100.0 * r_prim["dmp_total_drop_6m"]
    ax.axvline(prim_tot, color=BLUE_DARK, linestyle=(0, (4, 3)), linewidth=1.1, alpha=0.75, zorder=1)

    for yi, (lbl, tot, sh, is_prim) in enumerate(specs):
        lw = 5.4 if is_prim else 3.8
        if not np.isnan(sh):
            ax.hlines(yi, 0, sh, color=BLUE_DARK, linewidth=lw, zorder=3)
            ax.hlines(yi, sh, tot, color=BLUE_SOFT, linewidth=lw, zorder=3)
            dot_col = BLUE_DEEP if is_prim else BLUE
        else:
            ax.hlines(yi, 0, tot, color=ORANGE, linewidth=lw, zorder=3)
            dot_col = ORANGE
        ax.scatter(
            [tot],
            [yi],
            color=dot_col,
            s=96 if is_prim else 70,
            edgecolors=SURFACE,
            linewidths=1.4,
            zorder=5,
        )
        t_val = ax.text(
            tot + 0.08,
            yi,
            f"{tot:.2f} pp",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if is_prim else "normal",
            color=BLUE_DEEP if is_prim else (ORANGE_DEEP if np.isnan(sh) else INK),
            zorder=6,
        )
        halo(t_val, width=2.4)

    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in specs], fontsize=10.0, color=INK)
    for tick, (_, _, _, is_prim) in zip(ax.get_yticklabels(), specs):
        if is_prim:
            tick.set_fontweight("bold")
            tick.set_color(BLUE_DEEP)

    max_tot = max(float(s[1]) for s in specs)
    ax.set_ylim(-0.65, len(specs) - 0.35)
    ax.set_xlim(0, max(4.10, max_tot + 0.60))
    ax.set_xlabel(r"Six-month job-finding drop at $\bar{D} = 1.5\mathrm{M}$, $\beta = 4$ (percentage points)")
    grid_dotted(ax, axis="x")
    despine(ax, keep=("bottom",))
    ax.tick_params(axis="y", length=0)

    leg_handles = [
        Line2D([0], [0], color=BLUE_DARK, linewidth=4.2, label="Cross-occupation crowding"),
        Line2D([0], [0], color=BLUE_SOFT, linewidth=4.2, label="Own-occupation crowding"),
        Line2D([0], [0], color=ORANGE, linewidth=4.2, label="12-step JOLTS urn-ball simulator"),
        Line2D([0], [0], color=BLUE_DARK, linestyle=(0, (4, 3)), linewidth=1.2, label=f"Primary benchmark ({prim_tot:.2f} pp)"),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.025),
        ncol=4,
        fontsize=9.2,
        columnspacing=1.5,
        handletextpad=0.5,
        frameon=False,
    )

    extras = title_block(
        fig,
        "Structural Robustness and Demand-Contraction Sensitivity Suite",
        f"Six-month job-finding drop at the primary 1.5M shock across {len(specs) - 1} alternative model specifications.",
        y=0.965,
        gap=0.048,
        title_fs=15.0,
        sub_fs=10.5,
    )
    save_fig(fig, "figA1_robustness_suite", extra_artists=extras + [leg])


def build_fig7_wioa_training_lists():
    """Build Figure 7: 2x2 WIOA approved training list coverage curves on switches.

    Inputs:
    outputs/lmss/stage4/wioa_shortlist_curve_2025.csv
    outputs/lmss/stage4/wioa_shortlist_low_exposure_2025.csv
    outputs/lmss/stage4/wioa_shortlist_benchmark_2025.csv

    Outputs:
    outputs/lmss/figures/fig7_wioa_training_lists.png
    """
    curve_all = pd.read_csv(OUT_DATA / "stage4" / "wioa_shortlist_curve_2025.csv")
    curve_low = pd.read_csv(OUT_DATA / "stage4" / "wioa_shortlist_low_exposure_2025.csv")
    bench = pd.read_csv(OUT_DATA / "stage4" / "wioa_shortlist_benchmark_2025.csv")

    def _n_str(df, panel_name):
        return format_emp_compact(float(df.loc[df["panel"] == panel_name, "n_eval"].iloc[0]))

    panel_specs = [
        (
            0,
            0,
            curve_all[curve_all["panel"] == "cz_gap1_cross_occ"],
            f"Panel A. Observed Cross-Occ. Switches ({_n_str(bench, 'cz_gap1_cross_occ')} switches)",
            (3.4, 62.0),
        ),
        (
            0,
            1,
            curve_all[curve_all["panel"] == "cz_gap1_ai_weighted_cross_occ"],
            f"Panel B. AI-Displaced Weighted ({_n_str(bench, 'cz_gap1_ai_weighted_cross_occ')} simulated)",
            (3.4, 64.0),
        ),
        (
            1,
            0,
            curve_low[curve_low["panel"] == "low_exposure_post_gap_2023_2025"],
            rf"Panel C. Lower-Exposure ($E_d \leq 0.10$; {_n_str(curve_low, 'low_exposure_post_gap_2023_2025')} switches)",
            (3.4, 65.0),
        ),
        (
            1,
            1,
            curve_low[curve_low["panel"] == "low_exposure_ai_exposed_2023_2025"],
            rf"Panel D. Lower-Exposure, AI-Displaced ($E_d \leq 0.10$; {_n_str(curve_low, 'low_exposure_ai_exposed_2023_2025')} simulated)",
            (3.4, 67.0),
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), sharex=True, sharey=True)
    fig.subplots_adjust(
        top=0.835,
        bottom=0.165,
        left=0.082,
        right=0.975,
        hspace=0.31,
        wspace=0.11,
    )

    tick_k = (1, 2, 5, 10, 20, 50, 100, 200, 500)
    band_color = tuple(1.0 - (1.0 - c) * 0.14 for c in mcolors.to_rgb(BLUE))

    for r, c, df_panel, title_text, ann_xytext in panel_specs:
        ax = axes[r, c]

        def series(method_name):
            s = df_panel[df_panel["method"] == method_name].sort_values("K")
            return s["K"].values.astype(float), 100.0 * s["coverage"].values.astype(float)

        ks, y_eb = series("origin_eb_2010_2022")
        _, y_vac = series("cz_board_vacancies_V")
        _, y_hist = series("cz_board_hist_hiring_2021_2022")

        ax.fill_between(ks, y_vac, y_eb, color=band_color, linewidth=0, zorder=2)
        ax.plot(
            ks,
            y_hist,
            color=SECONDARY,
            linestyle=(0, (4.5, 2.8)),
            linewidth=1.6,
            zorder=3,
        )
        ax.plot(ks, y_vac, color=ORANGE, linewidth=2.0, zorder=4)
        ax.plot(ks, y_eb, color=BLUE, linewidth=2.2, zorder=5)

        idx10 = int(np.where(ks == 10)[0][0])
        y_eb_10 = float(y_eb[idx10])
        y_vac_10 = float(y_vac[idx10])
        ratio_10 = y_eb_10 / y_vac_10

        ax.vlines(10.0, y_vac_10, y_eb_10, color=INK, linestyle=":", linewidth=1.0, zorder=6)
        ax.scatter(
            [10.0, 10.0],
            [y_eb_10, y_vac_10],
            color=[BLUE, ORANGE],
            edgecolors=SURFACE,
            linewidths=0.8,
            s=38,
            zorder=7,
        )
        ann = ax.annotate(
            f"{y_eb_10:.1f}% vs. {y_vac_10:.1f}%\n({ratio_10:.2f}x at 10 options)",
            xy=(10.0, y_eb_10 + 1.8),
            xytext=ann_xytext,
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=INK,
            linespacing=1.18,
            arrowprops=dict(arrowstyle="-", color=SECONDARY, lw=0.85, shrinkA=2, shrinkB=2),
            zorder=8,
        )
        halo(ann, width=2.0)

        ax.set_xscale("log")
        ax.set_xlim(1.0, float(ks.max()))
        ax.set_ylim(0.0, 100.0)
        ax.xaxis.set_major_locator(FixedLocator(tick_k))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.tick_params(axis="both", labelsize=9.0)
        despine(ax, keep=("bottom", "left"))
        grid_dotted(ax)
        ax.set_title(title_text, pad=7, fontsize=10.0, fontweight="bold", color=INK)
        if r < 1:
            ax.tick_params(axis="x", labelbottom=False)
        if c == 1:
            ax.tick_params(axis="y", labelleft=False)

    col_headers = [
        (0, "Broader Workforce"),
        (1, "AI-Displaced"),
    ]
    header_artists = []
    for c_idx, label in col_headers:
        pos = axes[0, c_idx].get_position()
        xc = 0.5 * (pos.x0 + pos.x1)
        t_hdr = fig.text(
            xc,
            0.892,
            label,
            ha="center",
            va="bottom",
            fontsize=11.0,
            fontweight="bold",
            color=INK,
        )
        line_hdr = Line2D(
            [pos.x0, pos.x1],
            [0.883, 0.883],
            transform=fig.transFigure,
            color=SECONDARY,
            linewidth=1.3,
            alpha=0.55,
        )
        fig.add_artist(line_hdr)
        header_artists.extend([t_hdr, line_hdr])

    ylab = fig.text(
        0.018,
        0.500,
        "Share of realized transitions covered",
        rotation=90,
        va="center",
        ha="center",
        fontsize=10.6,
        color=INK,
    )
    xlab = fig.text(
        0.528,
        0.100,
        "Number of approved occupations on training list (log scale)",
        va="center",
        ha="center",
        fontsize=10.6,
        color=INK,
    )

    leg_handles = [
        Line2D([0], [0], color=BLUE, lw=2.2, label="Origin-tailored list"),
        Line2D([0], [0], color=ORANGE, lw=2.0, label="Uniform commuting-zone list: local vacancies"),
        Line2D(
            [0],
            [0],
            color=SECONDARY,
            linestyle=(0, (4.5, 2.8)),
            lw=1.6,
            label="Uniform commuting-zone list: local hiring volume",
        ),
        Patch(
            facecolor=band_color,
            edgecolor="none",
            label="Coverage gain over uniform vacancy list",
        ),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.528, 0.014),
        ncol=2,
        fontsize=9.2,
        columnspacing=2.0,
        handletextpad=0.6,
        labelspacing=0.55,
        handlelength=2.4,
        frameon=False,
    )

    title_artist = fig.text(
        0.528,
        0.968,
        "2023-2025 Post-Gap Transitions Covered by Approved Training Lists",
        ha="center",
        va="top",
        fontsize=14.0,
        fontweight="bold",
        color=INK,
    )
    save_fig(
        fig,
        "fig7_wioa_training_lists",
        extra_artists=[title_artist] + header_artists + [ylab, xlab, leg],
    )


build_fig7 = build_fig7_wioa_training_lists


def build_fig8_cook_retraining_filter():
    """Build Figure 8: Cook County, IL bookkeeping retraining decision map.

    Inputs:
    outputs/lmss/stage1/soc_exposure_and_attrition.csv
    outputs/lmss/stage2/stage2_routes.npz
    outputs/lmss/stage3/stage3_cell_outputs.npz
    outputs/lmss/stage3/stage3_receipt.json

    Outputs:
    outputs/lmss/figures/fig8_cook_retraining_filter.png
    """
    soc_df = pd.read_csv(OUT_DATA / "stage1" / "soc_exposure_and_attrition.csv").set_index("soc_code")
    s2 = np.load(OUT_DATA / "stage2" / "stage2_routes.npz", allow_pickle=True)
    s3 = np.load(OUT_DATA / "stage3" / "stage3_cell_outputs.npz", allow_pickle=True)
    rec = json.loads((OUT_DATA / "stage3" / "stage3_receipt.json").read_text())

    cz_ids = [str(c) for c in s3["cz_ids"]]
    soc_codes = [str(s) for s in s3["soc_codes"]]
    s2_socs = [str(s) for s in s2["soc_codes"]]
    assert soc_codes == s2_socs, "SOC grid mismatch between Stage 2 and Stage 3"

    cz_idx = cz_ids.index("CZ152")
    o_idx = soc_codes.index("43-3031")

    P = s2["P_eb_deploy_2010_2025"].astype(np.float64)
    U = s3["U"][cz_idx].astype(np.float64)
    V = s3["V"][cz_idx].astype(np.float64)
    N = s3["N_primary_1500k"][cz_idx].astype(np.float64)
    a_ee = s3["a_api_ee_clean"].astype(np.float64)

    tau = float(rec["tau_steady_littles_law"])
    mu = float(rec["mu_calibrated"]["eb_deploy_alpha05"])
    cap = float(rec["theta_cap_primary"])

    # Exact Stage 3 hat-algebra destination post-shock 6-month local hiring rate
    th0 = np.where(V > 1e-12, cap, 0.0)
    np.divide(V, U, out=th0, where=(V > 1e-12) & (U > 1e-12))
    th0 = np.minimum(th0, cap)

    sup = (V > 1e-12).astype(np.float64)
    Z_sup = P @ sup
    U_eff = np.divide(U, Z_sup, out=np.zeros_like(U), where=Z_sup > 1e-12)
    N_eff = np.divide(N, Z_sup, out=np.zeros_like(N), where=Z_sup > 1e-12)
    UP = (U_eff @ P) * sup
    A = (N_eff @ P) * sup
    crowd1 = np.divide(UP, UP + tau * A, out=np.ones_like(UP), where=(UP + tau * A) > 1e-12)
    th1 = th0 * crowd1
    h1_dest = mu * np.sqrt(th1)
    F_dest_6m = 100.0 * (1.0 - np.exp(-6.0 * h1_dest))

    # Sanity-verify against stored Stage 3 joint 6-month reemployment probability
    H1_check = np.divide(P @ (h1_dest * sup), Z_sup, out=np.zeros_like(Z_sup), where=Z_sup > 1e-12)
    F_joint_check = 1.0 - np.exp(-6.0 * H1_check)
    max_diff = float(np.max(np.abs(F_joint_check - s3["F_joint_6m_1500k"][cz_idx])))
    assert max_diff < 1e-12, f"Stage 3 destination hiring rate mismatch: {max_diff}"

    origin_x = float(F_dest_6m[o_idx])
    origin_y = float(a_ee[o_idx])
    origin_p = float(100.0 * P[o_idx, o_idx])

    # Top 15 outside destinations by P_eb_deploy_2010_2025, retaining API-mapped occupations
    row_P = P[o_idx].copy()
    row_P[o_idx] = -1.0
    top10_idx = np.argsort(row_P)[::-1][:15]

    short_labels = {
        "13-2011": "Accountants &\nauditors",
        "43-6014": "Secretaries & admin.\nassistants",
        "11-3031": "Financial managers",
        "43-3021": "Billing & posting\nclerks",
        "13-2051": "Financial & investment\nanalysts",
        "43-1011": "Office & admin.\nsupervisors",
        "11-1021": "General & operations\nmanagers",
        "41-4012": "Wholesale & mfg.\nsales reps.",
        "43-4051": "Customer service\nrepresentatives",
        "43-3051": "Payroll & timekeeping\nclerks",
        "13-1161": "Market research\nanalysts",
        "13-1151": "Training & dev.\nspecialists",
        "13-1082": "Project management\nspecialists",
        "13-1020": "Buyers & purchasing\nagents",
        "13-1071": "Human resources\nspecialists",
    }

    rows = []
    excluded = []
    for d in top10_idx:
        sc = soc_codes[int(d)]
        n_api = soc_df.loc[sc, "n_api_reached"]
        if pd.isna(n_api) or float(n_api) <= 0.0:
            excluded.append((sc, str(soc_df.loc[sc, "title"]), float(100.0 * P[o_idx, d])))
            continue
        x_val = float(F_dest_6m[int(d)])
        y_val = float(a_ee[int(d)])
        p_val = float(100.0 * P[o_idx, d])
        if x_val >= 80.0 and y_val <= 0.10:
            zone = "priority"
            col = BLUE_DARK
        elif x_val < 80.0 and y_val > 0.10:
            zone = "trap"
            col = ORANGE
        else:
            zone = "single_screen"
            col = GREY_COMP
        title_str = str(soc_df.loc[sc, "title"])
        rows.append(
            {
                "soc_code": sc,
                "title": title_str,
                "label": short_labels.get(sc, _wrap_occupation_title(title_str, width=22, lines=2)),
                "x": x_val,
                "y": y_val,
                "p_pct": p_val,
                "zone": zone,
                "color": col,
            }
        )

    print("\n=== Figure 8: Cook County, IL (CZ152) Bookkeeping (43-3031) Retraining Decision Map ===")
    print(
        f"  Origin | 43-3031 | Stay in bookkeeping | x={origin_x:5.2f}% | "
        f"E_o={origin_y:.4f} | P_oo={origin_p:5.2f}%"
    )
    for i, r in enumerate(rows, 1):
        print(
            f"  {i:2d}. {r['soc_code']} | {r['title']:<55s} | "
            f"x={r['x']:5.2f}% | E_d={r['y']:.4f} | P={r['p_pct']:5.2f}% | zone={r['zone']}"
        )
    for sc, ttl, p_val in excluded:
        print(f"  Excluded (0 API tasks): {sc} | {ttl} | P={p_val:.2f}%")

    # Figure canvas with symmetric top/bottom breathing room
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    fig.subplots_adjust(top=0.83, bottom=0.195, left=0.095, right=0.965)

    x_min, x_max = 64.0, 98.0
    max_y_data = max([origin_y] + [r["y"] for r in rows])
    y_min = 0.0
    y_max = max(0.285, float(np.ceil((max_y_data + 0.032) * 20.0) / 20.0))
    x_split = 80.0
    y_split = 0.10

    orange_wash = "#fdf2ec"
    ax.fill_between([x_split, x_max], y_min, y_split, color=BLUE_WASH, zorder=0)
    ax.fill_between([x_min, x_split], y_split, y_max, color=orange_wash, zorder=0)

    # Clean decision-threshold hairlines
    ax.axvline(x_split, color=EDGE_LIGHT, linestyle="-", linewidth=1.1, zorder=1)
    ax.axhline(y_split, color=EDGE_LIGHT, linestyle="-", linewidth=1.1, zorder=1)

    # Symmetric 2x2 quadrant labels in all four corners (identical axes-fraction margins)
    quad_pad_x, quad_pad_y = 0.018, 0.032
    ax.text(
        quad_pad_x,
        1.0 - quad_pad_y,
        "LOW HIRING, HIGH EXPOSURE",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color=ORANGE_DEEP,
        alpha=0.90,
        zorder=4,
    )
    ax.text(
        1.0 - quad_pad_x,
        1.0 - quad_pad_y,
        "HIGH HIRING, HIGH EXPOSURE",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color=GREY_COMP,
        alpha=0.92,
        zorder=4,
    )
    ax.text(
        quad_pad_x,
        quad_pad_y,
        "LOW HIRING, LOW EXPOSURE",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=MUTED,
        alpha=0.88,
        zorder=4,
    )
    ax.text(
        1.0 - quad_pad_x,
        quad_pad_y,
        "HIGH HIRING, LOW EXPOSURE",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=BLUE_DEEP,
        alpha=0.95,
        zorder=4,
    )

    # Plot destination bubbles (area strictly proportional to Lightcast transition share)
    size_scale = 32.0
    for r in rows:
        ax.scatter(
            [r["x"]],
            [r["y"]],
            s=size_scale * r["p_pct"],
            facecolor=r["color"],
            edgecolor=SURFACE,
            linewidth=1.55,
            alpha=0.93,
            zorder=5,
        )

    # Plot origin anchor (hollow orange diamond with outer white halo)
    ax.scatter(
        [origin_x],
        [origin_y],
        s=155,
        marker="D",
        facecolor=SURFACE,
        edgecolor=SURFACE,
        linewidth=3.2,
        zorder=6,
    )
    ax.scatter(
        [origin_x],
        [origin_y],
        s=115,
        marker="D",
        facecolor=SURFACE,
        edgecolor=ORANGE,
        linewidth=2.3,
        zorder=7,
    )

    # Clean straight pointing lines with uniform edge gaps on both marker and text ends
    gap_pt = 4.0
    text_gap_pt = 4.0
    orig_edge_pt = float(np.sqrt(115.0 / 2.0)) + 1.15
    orig_lbl = ax.annotate(
        f"Bookkeeping clerks ({origin_p:.1f}%)",
        xy=(origin_x, origin_y),
        xytext=(69.4, 0.195),
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="normal",
        color=ORANGE_DEEP,
        linespacing=1.14,
        arrowprops=dict(
            arrowstyle="-",
            connectionstyle="arc3,rad=0",
            relpos=(0.5, 0.0),
            color=SPINE,
            linewidth=0.85,
            shrinkA=text_gap_pt,
            shrinkB=orig_edge_pt + gap_pt,
        ),
        zorder=8,
    )
    halo(orig_lbl, width=2.2)

    ortho_specs = {
        "13-2011": dict(xytext=(79.5, 0.038), ha="right", va="center", relpos=(1.0, 0.5)),
        "43-3051": dict(xytext=(86.1, 0.032), ha="left", va="center", relpos=(0.0, 0.5)),
        "43-1011": dict(xytext=(87.2, 0.0835), ha="left", va="center", relpos=(0.0, 0.5)),
        "41-4012": dict(xytext=(93.0, 0.052), ha="left", va="center", relpos=(0.0, 0.5)),
        "11-3031": dict(xytext=(88.53, 0.226), ha="center", va="top", relpos=(0.5, 1.0)),
        "13-2051": dict(xytext=(93.1, 0.158), ha="left", va="center", relpos=(0.0, 0.5)),
        "43-6014": dict(xytext=(77.2, 0.184), ha="center", va="bottom", relpos=(0.5, 0.0)),
        "43-3021": dict(xytext=(70.8, 0.112), ha="right", va="center", relpos=(1.0, 0.5)),
        "43-4051": dict(xytext=(72.4, 0.082), ha="right", va="center", relpos=(1.0, 0.5)),
        "11-1021": dict(xytext=(80.9, 0.160), ha="left", va="center", relpos=(0.0, 0.5)),
        "13-1151": dict(xytext=(68.5, 0.156), ha="right", va="center", relpos=(1.0, 0.5)),
        "13-1161": dict(xytext=(73.2, 0.044), ha="right", va="center", relpos=(1.0, 0.5)),
        "13-1071": dict(xytext=(77.5, 0.073), ha="center", va="top", relpos=(0.5, 1.0)),
        "13-1082": dict(xytext=(88.8, 0.182), ha="center", va="bottom", relpos=(0.5, 0.0)),
        "13-1020": dict(xytext=(87.1, 0.116), ha="left", va="center", relpos=(0.0, 0.5)),
    }

    for r in rows:
        spec = ortho_specs[r["soc_code"]]
        txt_col = BLUE_DEEP if r["zone"] == "priority" else (ORANGE_DEEP if r["zone"] == "trap" else SECONDARY)
        lbl_text = f"{r['label']} ({r['p_pct']:.1f}%)"
        r_edge_pt = float(np.sqrt(size_scale * r["p_pct"] / np.pi)) + 0.78
        ann = ax.annotate(
            lbl_text,
            xy=(r["x"], r["y"]),
            xytext=spec["xytext"],
            ha=spec["ha"],
            va=spec["va"],
            fontsize=8.8,
            fontweight="normal",
            color=txt_col,
            linespacing=1.14,
            arrowprops=dict(
                arrowstyle="-",
                connectionstyle="arc3,rad=0",
                relpos=spec["relpos"],
                color=SPINE,
                linewidth=0.85,
                shrinkA=text_gap_pt,
                shrinkB=r_edge_pt + gap_pt,
            ),
            zorder=8,
        )
        halo(ann, width=2.2)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([65, 70, 75, 80, 85, 90, 95])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_yticks([round(0.05 * k, 2) for k in range(int(np.floor(y_max / 0.05)) + 1)])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    despine(ax, keep=("bottom", "left"))
    grid_dotted(ax)
    ax.set_xlabel(
        "Post-shock 6-month local hiring rate in Cook County, IL (1.5M shock, %)",
        fontsize=10.5,
        labelpad=11,
    )
    ax.set_ylabel(
        r"Destination AI exposure ($E_d$)",
        fontsize=10.5,
        labelpad=7,
    )

    # Single-row category legend spaced symmetrically with title/subtitle gap
    cat_handles = [
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=SURFACE,
            markeredgecolor=ORANGE,
            markeredgewidth=2.0,
            markersize=7.5,
            label="Origin occupation",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=BLUE_DARK,
            markeredgecolor=SURFACE,
            markeredgewidth=1.1,
            markersize=8.5,
            label="High hiring, low exposure",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=GREY_COMP,
            markeredgecolor=SURFACE,
            markeredgewidth=1.1,
            markersize=8.5,
            label="Meets one threshold",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=ORANGE,
            markeredgecolor=SURFACE,
            markeredgewidth=1.1,
            markersize=8.5,
            label="Low hiring, high exposure",
        ),
    ]
    leg_cat = fig.legend(
        handles=cat_handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.025),
        ncol=4,
        fontsize=9.0,
        columnspacing=1.45,
        handletextpad=0.45,
        frameon=False,
    )

    extras = title_block(
        fig,
        "Retraining Filter for Bookkeeping Clerks in Cook County, IL",
        "Screening reachable destinations by post-shock local hiring rate and destination AI exposure under the 1.5M shock.",
        y=0.955,
        gap=0.056,
        title_fs=14.6,
        sub_fs=10.2,
    )
    save_fig(fig, "fig8_cook_retraining_filter", extra_artists=extras + [leg_cat])


def main():
    parser = argparse.ArgumentParser(description="Build publication manuscript figures.")
    parser.add_argument(
        "--all-figures",
        action="store_true",
        help="Also render the 5 supplementary figures not embedded in manuscript/main.tex.",
    )
    args = parser.parse_args()

    # Four active figures included in manuscript/main.tex
    build_fig4()
    build_fig5()
    build_fig7_wioa_training_lists()
    build_fig8_cook_retraining_filter()
    if args.all_figures:
        build_fig1()
        build_fig2()
        build_fig3()
        build_fig6()
        build_figA1()
        print("All 9 figures (4 manuscript + 5 supplementary) built successfully.")
    else:
        print("All 4 active manuscript figures built successfully (pass --all-figures for 5 supplementary PNGs).")


if __name__ == "__main__":
    main()
