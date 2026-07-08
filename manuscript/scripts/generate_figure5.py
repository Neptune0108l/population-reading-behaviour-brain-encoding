from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "source_data"
OUT = REPO_ROOT / "figures"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate manuscript Figure 5 from source-data CSV files.")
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
    "eye_light": "#B4C0E4",
    "eye_mid": "#3775BA",
    "right_temporal": "#7C6CCF",
    "language": "#0F4D92",
    "md": "#767676",
    "control": "#A8A8A8",
    "neutral_mid": "#8A8A8A",
    "neutral_dark": "#333333",
}


FEATURE_LABELS = {
    "P1_text_plus_population_sentence_eye": "Full population\nsentence-eye",
    "P7_text_plus_pop_sentence_reading_load": "Reading-load\ncombination",
    "P8_text_plus_pop_sentence_duration": "Duration\ncombination",
    "P6_text_plus_pop_sentence_log_total_reading_time_sum": "Log total\nreading time",
    "P6_text_plus_pop_sentence_total_reading_time_sum": "Total\nreading time",
    "P6_text_plus_pop_sentence_mean_fix_duration_mean": "Mean fixation\nduration",
    "P6_text_plus_pop_sentence_fixation_count_sum": "Fixation\ncount",
    "P6_text_plus_pop_sentence_regression_rate": "Regression\nrate",
}


EYE_FEATURE_LABELS = {
    "log_total_reading_time": "Log total\nreading time",
    "reading_load": "Reading\nload",
    "duration": "Duration",
    "total_reading_time": "Total\nreading time",
    "mean_fix_duration": "Mean fixation\nduration",
    "fixation_count": "Fixation\ncount",
    "regression_rate": "Regression\nrate",
}


TARGET_SHORT = {
    "right_temporal_language": "Right temporal\nlanguage",
    "all_language": "All language\nROIs",
    "all_md": "All MD\nROIs",
}
PANEL_LABEL_FONTSIZE = 10.5
_PANEL_LABELS = []


def mm_to_in(mm: float) -> float:
    return mm / 25.4


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(SOURCE / name)


def reset_panel_labels() -> None:
    _PANEL_LABELS.clear()


def add_panel_label(ax, label: str, x: float = -0.10, y: float = 1.05) -> None:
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


def save_figure(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / stem
    for suffix, kwargs in [
        ("svg", {}),
        ("pdf", {}),
        ("tiff", {"dpi": 600}),
        ("png", {"dpi": 300}),
    ]:
        fig.savefig(base.with_suffix(f".{suffix}"), bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def feature_color(condition: str) -> str:
    if condition == "P1_text_plus_population_sentence_eye":
        return PALETTE["right_temporal"]
    if "reading_load" in condition or "duration" in condition:
        return PALETTE["eye_mid"]
    if "regression_rate" in condition:
        return PALETTE["control"]
    return PALETTE["eye_light"]


def draw_feature_decomposition(ax, decomp: pd.DataFrame) -> None:
    add_panel_label(ax, "a")
    data = decomp.copy()
    data["label"] = data["condition"].map(FEATURE_LABELS)
    data = data.sort_values("mean_delta_mse_vs_text_only")
    y = np.arange(len(data))

    for yi, (_, rec) in zip(y, data.iterrows()):
        color = feature_color(rec["condition"])
        ax.plot(
            [rec["ci_low_delta_mse"], rec["ci_high_delta_mse"]],
            [yi, yi],
            color=color,
            lw=1.45,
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
    ax.set_yticklabels(data["label"], fontsize=6.4)
    ax.set_xlabel("Right temporal $\\Delta$MSE vs text-only", fontsize=7)
    ax.set_xlim(-0.17, 0.015)
    ax.set_ylim(len(data) - 0.45, -0.55)
    clean_axis(ax)


def draw_reliability(ax, reliability: pd.DataFrame) -> None:
    add_panel_label(ax, "b", x=-0.15)
    keep = [
        "right_temporal_language",
        "all_language",
        "all_md",
        "log_total_reading_time",
        "reading_load",
        "duration",
        "regression_rate",
    ]
    labels = {
        "right_temporal_language": "Right temporal\nbrain",
        "all_language": "All language\nbrain",
        "all_md": "All MD\nbrain",
        "log_total_reading_time": "Log reading\ntime",
        "reading_load": "Reading\nload",
        "duration": "Duration",
        "regression_rate": "Regression\nrate",
    }
    data = reliability[reliability["item"].isin(keep)].copy()
    data["label"] = data["item"].map(labels)
    data = data.sort_values("mean_raw_r", ascending=True)
    y = np.arange(len(data))
    colors = [
        PALETTE["right_temporal"] if rec["modality"] == "brain" else PALETTE["eye_mid"]
        for _, rec in data.iterrows()
    ]

    ax.barh(y, data["mean_raw_r"], color=colors, edgecolor="black", linewidth=0.4, height=0.62)
    err = np.vstack(
        [
            data["mean_raw_r"].to_numpy() - data["ci_low_raw_r"].to_numpy(),
            data["ci_high_raw_r"].to_numpy() - data["mean_raw_r"].to_numpy(),
        ]
    )
    ax.errorbar(
        data["mean_raw_r"],
        y,
        xerr=err,
        fmt="none",
        ecolor=PALETTE["neutral_dark"],
        elinewidth=0.65,
        capsize=1.8,
        capthick=0.65,
        zorder=3,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(data["label"], fontsize=5.9)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Split-half raw r", fontsize=7)
    add_grid(ax, "x")
    clean_axis(ax)


def draw_coupling_heatmap(fig, ax, coupling: pd.DataFrame) -> None:
    add_panel_label(ax, "c", x=-0.12)
    selected = ["log_total_reading_time", "reading_load", "duration", "fixation_count", "regression_rate"]
    target_order = ["right_temporal_language", "all_language", "all_md"]
    mat = []
    for target in target_order:
        row = []
        for feat in selected:
            rec = coupling[(coupling["target_set"].eq(target)) & (coupling["eye_feature"].eq(feat))].iloc[0]
            row.append(rec["mean_partial_r"])
        mat.append(row)
    mat = np.array(mat)

    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
    ax.set_xticks(np.arange(len(selected)))
    ax.set_xticklabels([EYE_FEATURE_LABELS[f] for f in selected], fontsize=5.9, rotation=32, ha="right")
    ax.set_yticks(np.arange(len(target_order)))
    ax.set_yticklabels([TARGET_SHORT[t] for t in target_order], fontsize=6.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            color = "white" if abs(mat[i, j]) > 0.20 else "black"
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5.9, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Partial r", fontsize=6.5)
    cbar.ax.tick_params(labelsize=5.8)


def draw_right_temporal_profile(ax, coupling: pd.DataFrame) -> None:
    add_panel_label(ax, "d", x=-0.15)
    selected = [
        "log_total_reading_time",
        "duration",
        "mean_fix_duration",
        "reading_load",
        "total_reading_time",
        "fixation_count",
        "regression_rate",
    ]
    data = coupling[coupling["target_set"].eq("right_temporal_language")].copy()
    data = data[data["eye_feature"].isin(selected)].copy()
    data["label"] = data["eye_feature"].map(EYE_FEATURE_LABELS)
    data = data.sort_values("mean_partial_r")
    y = np.arange(len(data))

    for yi, (_, rec) in zip(y, data.iterrows()):
        color = PALETTE["right_temporal"] if rec["mean_partial_r"] < 0 else PALETTE["control"]
        ax.plot(
            [0, rec["mean_partial_r"]],
            [yi, yi],
            color=color,
            lw=1.15,
            alpha=0.34,
            solid_capstyle="round",
            zorder=1,
        )
        ax.plot(
            [rec["ci_low_partial_r"], rec["ci_high_partial_r"]],
            [yi, yi],
            color=color,
            lw=1.7,
            solid_capstyle="round",
            zorder=2,
        )
        ax.plot(
            rec["mean_partial_r"],
            yi,
            "o",
            ms=4.4,
            color=color,
            mec="white",
            mew=0.45,
            zorder=3,
        )

    zero_line(ax, "x")
    add_grid(ax, "x")
    ax.set_yticks(y)
    ax.set_yticklabels(data["label"], fontsize=6.2)
    ax.set_xlabel("Right temporal partial r", fontsize=7)
    ax.set_xlim(-0.26, 0.25)
    ax.set_ylim(len(data) - 0.45, -0.55)
    clean_axis(ax)


def main() -> None:
    global SOURCE, OUT
    args = parse_args()
    SOURCE = resolve_path(args.source_dir)
    OUT = resolve_path(args.figures_dir)

    reset_panel_labels()
    decomp = read_csv("fig5_feature_decomposition.csv")
    coupling = read_csv("fig5_sentence_level_coupling.csv")
    reliability = read_csv("fig5_split_half_reliability.csv")

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(126)))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.04, 1.0],
        width_ratios=[1.55, 1.0],
        hspace=0.48,
        wspace=0.38,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    draw_feature_decomposition(ax_a, decomp)
    draw_reliability(ax_b, reliability)
    draw_coupling_heatmap(fig, ax_c, coupling)
    draw_right_temporal_profile(ax_d, coupling)

    draw_aligned_panel_labels(fig)
    save_figure(fig, "figure5_feature_coupling")


if __name__ == "__main__":
    main()
