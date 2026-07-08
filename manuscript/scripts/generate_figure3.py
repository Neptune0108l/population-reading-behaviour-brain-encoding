from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "source_data"
OUT = REPO_ROOT / "figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate manuscript Figure 3 from source-data CSV files.")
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
    "right_temporal_dark": "#5B4AB5",
    "right_temporal_soft": "#E9E5F7",
    "language": "#0F4D92",
    "md": "#767676",
    "neutral_mid": "#8A8A8A",
    "neutral_dark": "#333333",
    "neutral_light": "#E9E9E9",
    "control": "#A8A8A8",
}

TARGET_TICKS = {
    "right_temporal_language": "Right\ntemporal",
    "all_language": "Language",
    "all_md": "MD",
}

TARGET_LABELS = {
    "right_temporal_language": "Right temporal\nlanguage",
    "all_language": "All language\nROIs",
    "all_md": "All MD\nROIs",
}

TARGET_COLORS = {
    "right_temporal_language": PALETTE["right_temporal"],
    "all_language": PALETTE["language"],
    "all_md": PALETTE["md"],
}

BASELINE_LABELS = {
    "pop_eye_over_controls": "+ eye over\nlow-level text",
    "pop_eye_over_controls_surprisal": "+ eye over\nlow-level + surprisal",
    "pop_eye_over_hidden": "+ eye over\nhidden features",
    "pop_eye_over_full_text": "+ eye over\nfull text features",
}

BASELINE_SHORT_LABELS = {
    "pop_eye_over_controls": "Low-level\ntext",
    "pop_eye_over_controls_surprisal": "+ surprisal",
    "pop_eye_over_hidden": "Hidden\nfeatures",
    "pop_eye_over_full_text": "Full text\nfeatures",
}

BASELINE_ORDER = [
    "pop_eye_over_controls",
    "pop_eye_over_controls_surprisal",
    "pop_eye_over_hidden",
    "pop_eye_over_full_text",
]

TARGET_ORDER = ["right_temporal_language", "all_language", "all_md"]
PANEL_LABEL_FONTSIZE = 10.5
_PANEL_LABELS = []


def mm_to_in(mm: float) -> float:
    return mm / 25.4


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(SOURCE / name)


def reset_panel_labels() -> None:
    _PANEL_LABELS.clear()


def add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.09) -> None:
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


def set_compact_panel_height(ax, aspect: float = 0.86) -> None:
    """Keep forest panels close to the heatmap panel height."""
    try:
        ax.set_box_aspect(aspect)
        ax.set_anchor("C")
    except AttributeError:
        pass


def add_axis_note(ax, text: str, x: float = 0.0, y: float = -0.20) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.7,
        color=PALETTE["neutral_mid"],
    )


def draw_horizontal_ci(ax, y: float, value: float, low: float, high: float, color: str, marker: str = "o", size: float = 4.5) -> None:
    ax.plot([low, high], [y, y], color=color, lw=1.35, solid_capstyle="round", zorder=2)
    ax.plot(value, y, marker=marker, ms=size, color=color, mec="white", mew=0.5, zorder=3)


def save_figure(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / stem
    for suffix, kwargs in [
        ("svg", {}),
        ("pdf", {}),
        ("tiff", {"dpi": 900}),
        ("png", {"dpi": 300}),
    ]:
        fig.savefig(base.with_suffix(f".{suffix}"), facecolor="white", **kwargs)
    plt.close(fig)


def draw_panel_a(ax, inc: pd.DataFrame) -> None:
    add_panel_label(ax, "a", x=-0.09, y=1.08)
    rt = inc[
        inc["target_set"].eq("right_temporal_language")
        & inc["contrast"].isin(BASELINE_ORDER)
    ].copy()
    rt["order"] = rt["contrast"].map({c: i for i, c in enumerate(BASELINE_ORDER)})
    rt = rt.sort_values("order")

    y = np.arange(len(rt))
    for yi, (_, row) in zip(y, rt.iterrows()):
        draw_horizontal_ci(
            ax,
            yi,
            row["mean_delta_mse"],
            row["ci_low_delta_mse"],
            row["ci_high_delta_mse"],
            PALETTE["right_temporal"],
            size=5.0,
        )

    zero_line(ax, "x")
    ax.set_yticks(y)
    ax.set_yticklabels([BASELINE_LABELS[c] for c in rt["contrast"]], fontsize=6.5)
    ax.set_ylim(len(rt) - 0.45, -0.55)
    ax.set_xlim(-0.200, 0.025)
    ax.set_xlabel("\u0394MSE (eye-added - matched baseline)", fontsize=6.8)
    add_grid(ax, "x")
    clean_axis(ax)
    set_compact_panel_height(ax, 0.86)


def draw_panel_b(ax, inc: pd.DataFrame) -> None:
    add_panel_label(ax, "b", x=-0.10, y=1.08)
    rows = inc[inc["contrast"].isin(BASELINE_ORDER)].copy()
    matrix = np.full((len(TARGET_ORDER), len(BASELINE_ORDER)), np.nan)
    for i, target in enumerate(TARGET_ORDER):
        for j, contrast in enumerate(BASELINE_ORDER):
            val = rows[
                rows["target_set"].eq(target)
                & rows["contrast"].eq(contrast)
            ]["mean_delta_mse"]
            if not val.empty:
                matrix[i, j] = float(val.iloc[0])

    cmap = LinearSegmentedColormap.from_list(
        "eye_gain",
        [PALETTE["right_temporal_dark"], PALETTE["right_temporal_soft"], "#F7F7F7"],
    )
    im = ax.imshow(matrix, cmap=cmap, vmin=-0.150, vmax=0.0, aspect="auto")

    ax.set_xticks(np.arange(len(BASELINE_ORDER)))
    ax.set_xticklabels([BASELINE_SHORT_LABELS[c] for c in BASELINE_ORDER], fontsize=6.2)
    ax.set_yticks(np.arange(len(TARGET_ORDER)))
    ax.set_yticklabels([TARGET_LABELS[t] for t in TARGET_ORDER], fontsize=6.4)
    ax.set_xlabel("")
    ax.set_xticks(np.arange(-0.5, len(BASELINE_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TARGET_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text_color = "white" if val <= -0.085 else PALETTE["neutral_dark"]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=6.1, color=text_color)

    cax = ax.inset_axes([0.18, -0.25, 0.64, 0.055])
    cb = plt.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.5, length=1.8, width=0.6, pad=1)
    cb.set_ticks([-0.15, -0.075, 0.0])
    cb.set_ticklabels(["-0.15", "-0.075", "0"])
    cb.set_label("\u0394MSE (eye-added - baseline)", fontsize=5.8, labelpad=1.0)
    try:
        ax.set_box_aspect(0.82)
    except AttributeError:
        pass


def draw_panel_c(ax, pair_direct: pd.DataFrame) -> None:
    add_panel_label(ax, "c", x=-0.10, y=1.08)
    df = pair_direct.copy()
    df["order"] = df["target_set"].map({t: i for i, t in enumerate(TARGET_ORDER)})
    df = df.sort_values("order")
    y = np.arange(len(df))
    for yi, (_, row) in zip(y, df.iterrows()):
        draw_horizontal_ci(
            ax,
            yi,
            row["mean_delta_mse_true_minus_wrong"],
            row["ci_low_delta_mse"],
            row["ci_high_delta_mse"],
            TARGET_COLORS[row["target_set"]],
            size=4.8,
        )
        ax.text(
            0.030,
            yi,
            f"{row['improved_fraction_mse'] * 100:.0f}%",
            va="center",
            ha="right",
            fontsize=6.1,
            color=PALETTE["neutral_dark"],
        )

    zero_line(ax, "x")
    ax.set_yticks(y)
    ax.set_yticklabels([TARGET_LABELS[t] for t in df["target_set"]], fontsize=6.4)
    ax.set_ylim(len(df) - 0.45, -0.55)
    ax.set_xlim(-0.12, 0.034)
    ax.set_xlabel("Correct - wrong pairing \u0394MSE", fontsize=6.8)
    ax.text(
        0.030,
        -0.43,
        "% correct\nbetter",
        ha="right",
        va="bottom",
        fontsize=5.7,
        color=PALETTE["neutral_mid"],
    )
    add_grid(ax, "x")
    clean_axis(ax)
    set_compact_panel_height(ax, 0.86)


def main() -> None:
    global SOURCE, OUT
    args = parse_args()
    SOURCE = resolve_path(args.source_dir)
    OUT = resolve_path(args.figures_dir)

    reset_panel_labels()
    inc = read_csv("fig3_incremental_controls.csv")
    pair_direct = read_csv("fig3_pairing_direct_contrast.csv")

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(78)))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.20, 1.42, 1.08],
        left=0.145,
        right=0.975,
        top=0.79,
        bottom=0.285,
        wspace=0.54,
    )

    draw_panel_a(fig.add_subplot(gs[0, 0]), inc)
    draw_panel_b(fig.add_subplot(gs[0, 1]), inc)
    draw_panel_c(fig.add_subplot(gs[0, 2]), pair_direct)

    draw_aligned_panel_labels(fig)
    save_figure(fig, "figure3_controls_pairing")
    print(f"figure written to {OUT}")


if __name__ == "__main__":
    main()
