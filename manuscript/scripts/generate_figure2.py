from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "source_data"
OUT = REPO_ROOT / "figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate manuscript Figure 2 from source-data CSV files.")
    parser.add_argument("--source-dir", type=Path, default=SOURCE, help="Input source-data directory.")
    parser.add_argument("--figures-dir", type=Path, default=OUT, help="Output figure directory.")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["legend.frameon"] = False
plt.rcParams["axes.linewidth"] = 0.75
plt.rcParams["font.size"] = 7
plt.rcParams["axes.labelpad"] = 2.5
plt.rcParams["axes.titlepad"] = 4
plt.rcParams["xtick.major.width"] = 0.7
plt.rcParams["ytick.major.width"] = 0.7
plt.rcParams["xtick.major.size"] = 2.2
plt.rcParams["ytick.major.size"] = 2.2
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 600


PALETTE = {
    "right_temporal": "#7C6CCF",
    "language": "#0F4D92",
    "md": "#767676",
    "boundary": "#B64342",
    "neutral_mid": "#8A8A8A",
    "neutral_dark": "#333333",
}

TARGET_LABELS = {
    "right_temporal_language": "Right temporal\nlanguage",
    "all_language": "All language\nROIs",
    "all_md": "All MD\nROIs",
}

TARGET_TICKS = {
    "right_temporal_language": "Right\ntemporal",
    "all_language": "Language",
    "all_md": "MD",
}

TARGET_COLORS = {
    "right_temporal_language": PALETTE["right_temporal"],
    "all_language": PALETTE["language"],
    "all_md": PALETTE["md"],
}

TARGET_ORDER = ["right_temporal_language", "all_language", "all_md"]
PANEL_LABEL_FONTSIZE = 10.5
_PANEL_LABELS = []


def mm_to_in(mm: float) -> float:
    return mm / 25.4


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(SOURCE / name)


def reset_panel_labels() -> None:
    _PANEL_LABELS.clear()


def add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.07) -> None:
    _PANEL_LABELS.append((ax, label, x))


def draw_aligned_panel_labels(fig, y_pad: float = 0.006, row_tol: float = 0.16) -> None:
    fig.canvas.draw()
    entries = []
    for ax, label, x in _PANEL_LABELS:
        pos = ax.get_position()
        entries.append({"ax": ax, "label": label, "x": x, "pos": pos, "center": (pos.y0 + pos.y1) / 2})

    rows = []
    for entry in sorted(entries, key=lambda item: item["center"], reverse=True):
        for row in rows:
            if abs(entry["center"] - row["center"]) <= row_tol:
                row["items"].append(entry)
                row["center"] = float(np.mean([item["center"] for item in row["items"]]))
                break
        else:
            rows.append({"center": entry["center"], "items": [entry]})

    for row in rows:
        y_fig = min(0.995, max(item["pos"].y1 for item in row["items"]) + y_pad)
        for item in row["items"]:
            pos = item["pos"]
            x_fig = max(0.006, pos.x0 + item["x"] * pos.width)
            fig.text(
                x_fig,
                y_fig,
                item["label"],
                transform=fig.transFigure,
                fontsize=PANEL_LABEL_FONTSIZE,
                fontweight="bold",
                ha="left",
                va="bottom",
                color="black",
            )


def zero_line(ax, axis: str = "x") -> None:
    if axis == "x":
        ax.axvline(0, color=PALETTE["neutral_mid"], lw=0.7, ls=(0, (2, 2)), zorder=0)
    else:
        ax.axhline(0, color=PALETTE["neutral_mid"], lw=0.7, ls=(0, (2, 2)), zorder=0)


def add_grid(ax, axis: str = "x") -> None:
    ax.grid(axis=axis, color="#E6E6E6", lw=0.45, alpha=0.65)
    ax.set_axisbelow(True)


def clean_axis(ax) -> None:
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.tick_params(labelsize=6.5)


def prepare_main_effects() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    main = read_csv("fig2_main_effects.csv")
    stability = read_csv("fig2_loso_subject_stability.csv")
    lso = read_csv("fig2_leave_sentence_out_boundary.csv")
    p1 = main[main["condition"].eq("P1_text_plus_population_sentence_eye")].copy()
    p1["order"] = p1["target_set"].map({k: i for i, k in enumerate(TARGET_ORDER)})
    p1 = p1.sort_values("order").reset_index(drop=True)
    p1["target_label"] = p1["target_set"].map(TARGET_LABELS)
    p1["target_tick"] = p1["target_set"].map(TARGET_TICKS)
    return p1, stability, lso


def draw_panel_a(ax, p1: pd.DataFrame) -> None:
    add_panel_label(ax, "a")
    y = np.arange(len(p1))
    for yi, (_, rec) in zip(y, p1.iterrows()):
        color = TARGET_COLORS[rec["target_set"]]
        ax.plot(
            [rec["ci_low_delta_mse"], rec["ci_high_delta_mse"]],
            [yi, yi],
            color=color,
            lw=1.35,
            solid_capstyle="round",
        )
        ax.plot(
            rec["mean_delta_mse_vs_text_only"],
            yi,
            "o",
            ms=4.5,
            color=color,
            mec="white",
            mew=0.45,
            zorder=3,
        )
    zero_line(ax, "x")
    add_grid(ax, "x")
    ax.set_yticks(y)
    ax.set_yticklabels(p1["target_label"], fontsize=6.5)
    ax.set_ylim(len(p1) - 0.45, -0.55)
    ax.set_xlim(-0.18, 0.025)
    ax.set_xlabel("\u0394MSE vs text-only", fontsize=7)
    clean_axis(ax)


def draw_panel_b(ax, p1: pd.DataFrame) -> None:
    add_panel_label(ax, "b")
    x = np.arange(len(p1))
    for xi, (_, rec) in zip(x, p1.iterrows()):
        color = TARGET_COLORS[rec["target_set"]]
        value = rec["mean_delta_pearson_vs_text_only"]
        lo = rec["ci_low_delta_pearson"]
        hi = rec["ci_high_delta_pearson"]
        ax.plot([xi, xi], [lo, hi], color=PALETTE["neutral_dark"], lw=1.1, solid_capstyle="round")
        ax.plot(xi, value, "o", ms=4.8, color=color, mec="white", mew=0.45, zorder=3)
    zero_line(ax, "y")
    add_grid(ax, "y")
    ax.set_xticks(x)
    ax.set_xticklabels(p1["target_tick"], fontsize=6.4)
    ax.set_ylim(-0.005, 0.145)
    ax.set_ylabel("\u0394Pearson vs text-only", fontsize=7)
    clean_axis(ax)


def draw_panel_c(ax, p1: pd.DataFrame) -> None:
    add_panel_label(ax, "c", x=-0.16, y=1.03)
    x = np.arange(len(p1))
    vals = p1["improved_unit_fraction_mse"].to_numpy() * 100
    colors = [TARGET_COLORS[t] for t in p1["target_set"]]
    ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.45, width=0.64)
    ax.axhline(50, color=PALETTE["neutral_mid"], lw=0.7, ls=(0, (2, 2)))
    ax.set_xticks(x)
    ax.set_xticklabels(p1["target_tick"], fontsize=6.4)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Subjects improved (%)", fontsize=7)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 2.5, f"{v:.0f}", ha="center", fontsize=6)
    clean_axis(ax)


def draw_panel_d(ax, stability: pd.DataFrame) -> None:
    add_panel_label(ax, "d", x=-0.045, y=1.04)
    rng = np.random.default_rng(7)
    for target_idx, target in enumerate(TARGET_ORDER):
        sub = stability[stability["target_set"].eq(target)].copy()
        vals = sub["mean_delta_mse_full_text_plus_pop_eye_vs_text"].to_numpy()
        jitter = rng.uniform(-0.13, 0.13, len(vals))
        xpos = np.full(len(vals), target_idx) + jitter
        color = TARGET_COLORS[target]
        ax.scatter(
            xpos,
            vals,
            s=11,
            alpha=0.62,
            color=color,
            edgecolor="white",
            linewidth=0.25,
            zorder=2,
        )
        med = np.median(vals)
        q1, q3 = np.percentile(vals, [25, 75])
        ax.add_patch(
            patches.Rectangle(
                (target_idx - 0.17, q1),
                0.34,
                q3 - q1,
                facecolor=color,
                edgecolor="black",
                alpha=0.18,
                linewidth=0.5,
                zorder=1,
            )
        )
        ax.plot([target_idx - 0.25, target_idx + 0.25], [med, med], color="black", lw=1.05, zorder=3)
    zero_line(ax, "y")
    add_grid(ax, "y")
    ax.set_xticks(np.arange(len(TARGET_ORDER)))
    ax.set_xticklabels([TARGET_TICKS[t] for t in TARGET_ORDER], fontsize=6.6)
    ax.set_ylabel("Subject-level \u0394MSE", fontsize=7)
    ax.set_ylim(-0.34, 0.15)
    clean_axis(ax)


def draw_panel_e(ax, p1: pd.DataFrame, lso: pd.DataFrame) -> None:
    add_panel_label(ax, "e", x=-0.14, y=1.04)
    lso = lso.copy()
    lso["order"] = lso["target_set"].map({k: i for i, k in enumerate(TARGET_ORDER)})
    lso = lso.sort_values("order")
    comp = pd.concat(
        [
            p1.assign(split="Held-out subjects"),
            lso.assign(split="Held-out sentences"),
        ],
        ignore_index=True,
    )
    split_style = {
        "Held-out subjects": {"offset": -0.12, "color": PALETTE["language"], "marker": "o"},
        "Held-out sentences": {"offset": 0.12, "color": PALETTE["boundary"], "marker": "s"},
    }
    for split, style in split_style.items():
        sub = comp[comp["split"].eq(split)].sort_values("order")
        xs = np.arange(len(TARGET_ORDER)) + style["offset"]
        vals = sub["mean_delta_mse_vs_text_only"].to_numpy()
        lows = sub["ci_low_delta_mse"].to_numpy()
        highs = sub["ci_high_delta_mse"].to_numpy()
        for xi, val, lo, hi in zip(xs, vals, lows, highs):
            ax.plot([xi, xi], [lo, hi], color=style["color"], lw=1.15, solid_capstyle="round", alpha=0.95)
            ax.plot(
                xi,
                val,
                style["marker"],
                ms=4.3,
                color=style["color"],
                mec="white",
                mew=0.45,
                zorder=3,
            )
    zero_line(ax, "y")
    add_grid(ax, "y")
    ax.set_xticks(np.arange(len(TARGET_ORDER)))
    ax.set_xticklabels([TARGET_TICKS[t] for t in TARGET_ORDER], fontsize=6.2)
    ax.set_ylabel("\u0394MSE vs text-only", fontsize=7)
    ax.set_ylim(-0.18, 0.14)
    handles = [
        plt.Line2D([0], [0], marker="o", color=PALETTE["language"], label="held-out subjects", lw=1.0, ms=4.3),
        plt.Line2D([0], [0], marker="s", color=PALETTE["boundary"], label="held-out sentences", lw=1.0, ms=4.3),
    ]
    ax.legend(handles=handles, fontsize=5.8, loc="lower right", handlelength=1.2)
    clean_axis(ax)


def save_figure(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / stem
    for suffix, kwargs in [
        ("svg", {}),
        ("pdf", {}),
        ("tiff", {"dpi": 900}),
        ("png", {"dpi": 300}),
    ]:
        fig.savefig(base.with_suffix(f".{suffix}"), facecolor="white", bbox_inches="tight", **kwargs)
    plt.close(fig)


def main() -> None:
    global SOURCE, OUT
    args = parse_args()
    SOURCE = resolve_path(args.source_dir)
    OUT = resolve_path(args.figures_dir)

    reset_panel_labels()
    p1, stability, lso = prepare_main_effects()
    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(130)))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.92, 1.08], wspace=0.42, hspace=0.42)

    draw_panel_a(fig.add_subplot(gs[0, 0]), p1)
    draw_panel_b(fig.add_subplot(gs[0, 1]), p1)
    draw_panel_c(fig.add_subplot(gs[0, 2]), p1)
    draw_panel_d(fig.add_subplot(gs[1, 0:2]), stability)
    draw_panel_e(fig.add_subplot(gs[1, 2]), p1, lso)

    draw_aligned_panel_labels(fig)
    save_figure(fig, "figure2_main_effects")


if __name__ == "__main__":
    main()
