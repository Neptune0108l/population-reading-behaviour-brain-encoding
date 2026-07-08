from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import nibabel as nib
from nilearn import datasets, plotting, surface
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "source_data"
OUT = REPO_ROOT / "figures"
ROI_QC = REPO_ROOT / "data" / "processed" / "brain_roi_mask_qc_full.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate manuscript Figure 4 from source-data CSV files and ROI masks.")
    parser.add_argument("--source-dir", type=Path, default=SOURCE, help="Input source-data directory.")
    parser.add_argument("--figures-dir", type=Path, default=OUT, help="Output figure directory.")
    parser.add_argument("--roi-qc", type=Path, default=ROI_QC, help="ROI mask QC table with mask paths.")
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
    "language": "#0F4D92",
    "right_temporal": "#7C6CCF",
    "md": "#767676",
    "neutral_light": "#E9E9E9",
    "neutral_mid": "#8A8A8A",
    "neutral_dark": "#333333",
    "positive": "#B64342",
}
PANEL_LABEL_FONTSIZE = 10.5
_PANEL_LABELS = []


ROI_LABELS = {
    "lang_rh_anttemp": "RH anterior temporal",
    "lang_rh_posttemp": "RH posterior temporal",
    "lang_lh_anttemp": "LH anterior temporal",
    "lang_lh_ifg": "LH IFG",
    "lang_lh_posttemp": "LH posterior temporal",
    "lang_rh_ifgorb": "RH IFGorb",
    "lang_rh_mfg": "RH MFG",
    "lang_lh_ifgorb": "LH IFGorb",
    "lang_rh_ifg": "RH IFG",
    "lang_lh_mfg": "LH MFG",
    "md_lh_precentral_b_ifgop": "LH precentral B/IFGop",
    "md_lh_midfrontal": "LH mid frontal",
    "md_lh_antparietal": "LH anterior parietal",
    "md_lh_medialfrontal": "LH medial frontal",
    "md_rh_precentral_a_precg": "RH precentral A",
    "md_lh_precentral_a_precg": "LH precentral A",
    "md_rh_precentral_b_ifgop": "RH precentral B/IFGop",
    "md_lh_supfrontal": "LH superior frontal",
    "md_lh_midparietal": "LH mid parietal",
    "md_rh_medialfrontal": "RH medial frontal",
    "md_lh_insula": "LH insula",
    "md_rh_midfrontal": "RH mid frontal",
    "md_rh_midparietal": "RH mid parietal",
    "md_rh_insula": "RH insula",
    "md_lh_postparietal": "LH posterior parietal",
    "md_lh_midfrontalorb": "LH mid frontal orb",
    "md_rh_midfrontalorb": "RH mid frontal orb",
    "md_rh_supfrontal": "RH superior frontal",
    "md_rh_antparietal": "RH anterior parietal",
    "md_rh_postparietal": "RH posterior parietal",
}


def mm_to_in(mm: float) -> float:
    return mm / 25.4


def reset_panel_labels() -> None:
    _PANEL_LABELS.clear()


def add_panel_label(ax, label: str, x: float = -0.08, y: float = 1.04) -> None:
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


def clean_axis(ax) -> None:
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.tick_params(labelsize=6.5)


def zero_line(ax, axis: str = "x") -> None:
    if axis == "x":
        ax.axvline(0, color=PALETTE["neutral_mid"], lw=0.7, ls=(0, (2, 2)), zorder=0)
    else:
        ax.axhline(0, color=PALETTE["neutral_mid"], lw=0.7, ls=(0, (2, 2)), zorder=0)


def add_grid(ax, axis: str = "x") -> None:
    ax.grid(axis=axis, color="#E6E6E6", lw=0.45, alpha=0.65)
    ax.set_axisbelow(True)


def shift_axes_x(axes, dx: float) -> None:
    for ax in axes:
        pos = ax.get_position()
        ax.set_position([pos.x0 + dx, pos.y0, pos.width, pos.height])


def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(SOURCE / name)


def target_short_from_roi_column(roi_column: str) -> str:
    if roi_column.startswith("language_"):
        return "lang_" + roi_column.removeprefix("language_")
    if roi_column.startswith("md_"):
        return roi_column
    raise ValueError(f"Unknown ROI column prefix: {roi_column}")


def make_roi_effect_images(roi_stats: pd.DataFrame) -> dict[str, nib.Nifti1Image]:
    qc = pd.read_csv(ROI_QC)
    effects = roi_stats.set_index("target_short")["mean_delta_mse"].to_dict()
    images: dict[str, nib.Nifti1Image] = {}

    for network, group in qc.groupby("network", sort=False):
        mask_path = resolve_path(Path(group["mask_path"].iloc[0]))
        mask_img = nib.load(str(mask_path))
        mask_data = np.rint(mask_img.get_fdata()).astype(np.int16)
        effect_data = np.full(mask_data.shape, np.nan, dtype=np.float32)

        for _, row in group.iterrows():
            target_short = target_short_from_roi_column(row["roi_column"])
            if target_short not in effects:
                continue
            effect_data[mask_data == int(row["roi_value"])] = float(effects[target_short])

        images[network] = nib.Nifti1Image(effect_data, mask_img.affine, mask_img.header)

    return images


def plot_surface_panel(ax, surf_mesh, bg_map, texture, hemi: str, view: str, title: str, cmap, vmin: float, vmax: float) -> None:
    plotting.plot_surf_stat_map(
        surf_mesh=surf_mesh,
        stat_map=texture,
        bg_map=bg_map,
        hemi=hemi,
        view=view,
        axes=ax,
        figure=ax.figure,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        threshold=None,
        colorbar=False,
        bg_on_data=False,
        darkness=0.55,
        engine="matplotlib",
    )
    ax.set_title(title, fontsize=6.6, pad=-1.0, color=PALETTE["neutral_dark"])


def draw_brainmap_panel(fig, spec, roi: pd.DataFrame) -> None:
    ax_label = fig.add_subplot(spec)
    add_panel_label(ax_label, "a", x=-0.035, y=1.065)
    ax_label.axis("off")

    inner = gridspec.GridSpecFromSubplotSpec(
        2,
        4,
        subplot_spec=spec,
        height_ratios=[1.0, 1.0],
        width_ratios=[1.0, 1.0, 1.0, 1.0],
        wspace=0.0,
        hspace=0.02,
    )
    fs = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
    effect_images = make_roi_effect_images(roi)
    cmap = LinearSegmentedColormap.from_list("delta_mse_gain", ["#4A3C9F", "#7C6CCF", "#D8D3F0", "#F2F2F2"])
    vmin, vmax = -0.13, 0.0

    textures = {}
    for network, img in effect_images.items():
        for hemi, mesh in [("left", fs.pial_left), ("right", fs.pial_right)]:
            tex = surface.vol_to_surf(img, mesh, interpolation="nearest_most_frequent", radius=3.0)
            tex[np.isnan(tex)] = np.nan
            textures[(network, hemi)] = tex

    panels = [
        ("language", "left", "lateral", fs.pial_left, fs.sulc_left, "Language LH lateral"),
        ("language", "right", "lateral", fs.pial_right, fs.sulc_right, "Language RH lateral"),
        ("md", "left", "lateral", fs.pial_left, fs.sulc_left, "MD LH lateral"),
        ("md", "right", "lateral", fs.pial_right, fs.sulc_right, "MD RH lateral"),
        ("language", "left", "ventral", fs.pial_left, fs.sulc_left, "Language LH ventral"),
        ("language", "right", "ventral", fs.pial_right, fs.sulc_right, "Language RH ventral"),
        ("md", "left", "medial", fs.pial_left, fs.sulc_left, "MD LH medial"),
        ("md", "right", "medial", fs.pial_right, fs.sulc_right, "MD RH medial"),
    ]

    brain_axes = []
    for idx, (network, hemi, view, mesh, bg, title) in enumerate(panels):
        ax = fig.add_subplot(inner[idx // 4, idx % 4], projection="3d")
        plot_surface_panel(ax, mesh, bg, textures[(network, hemi)], hemi, view, title, cmap, vmin, vmax)
        brain_axes.append(ax)

    cax = ax_label.inset_axes([0.30, -0.045, 0.40, 0.034])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([-0.12, -0.06, 0.0])
    cb.set_ticklabels(["-0.12", "-0.06", "0"])
    cb.ax.tick_params(labelsize=5.7, length=1.8, width=0.6, pad=1)
    cb.set_label("Per-ROI \u0394MSE vs text-only", fontsize=6, labelpad=1)
    shift_axes_x([*brain_axes, cax], dx=-0.030)


def draw_specificity_panel(ax, spec: pd.DataFrame) -> None:
    add_panel_label(ax, "b", x=-0.12, y=1.05)
    mse = spec[spec["metric"].eq("mse")].copy()
    order = ["right_temporal_vs_all_md", "all_language_vs_all_md", "right_temporal_vs_all_language"]
    labels = {
        "right_temporal_vs_all_md": "Right temporal\nvs all MD",
        "all_language_vs_all_md": "All language\nvs all MD",
        "right_temporal_vs_all_language": "Right temporal\nvs all language",
    }
    mse["label"] = mse["contrast"].map(labels)
    mse["order"] = mse["contrast"].map({c: i for i, c in enumerate(order)})
    mse = mse.sort_values("order")

    y = np.arange(len(mse))
    for yi, (_, rec) in zip(y, mse.iterrows()):
        ax.plot(
            [rec["ci_low"], rec["ci_high"]],
            [yi, yi],
            color=PALETTE["right_temporal"],
            lw=1.35,
            solid_capstyle="round",
        )
        ax.plot(
            rec["mean_left_minus_right"],
            yi,
            "o",
            ms=4.6,
            color=PALETTE["right_temporal"],
            mec="white",
            mew=0.45,
            zorder=3,
        )

    zero_line(ax, "x")
    add_grid(ax, "x")
    ax.set_yticks(y)
    ax.set_yticklabels(mse["label"], fontsize=6.2)
    ax.set_ylim(len(mse) - 0.45, -0.55)
    ax.set_xlim(-0.17, 0.02)
    ax.set_xlabel("Difference in \u0394MSE", fontsize=7)
    clean_axis(ax)


def draw_top_roi_panel(ax, roi: pd.DataFrame) -> None:
    add_panel_label(ax, "c", x=-0.08, y=1.05)
    top = roi.sort_values("mean_delta_mse").head(10).copy()
    top["label"] = top["target_short"].map(lambda x: ROI_LABELS.get(x, x))
    colors = [PALETTE["language"] if n == "language" else PALETTE["md"] for n in top["network"]]
    y = np.arange(len(top))
    ax.barh(y, top["mean_delta_mse"], color=colors, edgecolor="black", linewidth=0.4, alpha=0.9)
    zero_line(ax, "x")
    add_grid(ax, "x")
    ax.set_yticks(y)
    ax.set_yticklabels(top["label"], fontsize=6.2)
    ax.set_xlabel("Per-ROI \u0394MSE vs text-only", fontsize=7)
    ax.set_xlim(-0.14, 0.02)
    ax.invert_yaxis()
    clean_axis(ax)


def draw_roi_forest_panel(ax, roi: pd.DataFrame) -> None:
    add_panel_label(ax, "d", x=-0.045, y=1.025)
    all_roi = roi.copy()
    all_roi["label"] = all_roi["target_short"].map(lambda x: ROI_LABELS.get(x, x))
    all_roi = all_roi.sort_values(["network", "mean_delta_mse"], ascending=[True, True])
    y = np.arange(len(all_roi))
    colors = [PALETTE["language"] if n == "language" else PALETTE["md"] for n in all_roi["network"]]

    for yi, (_, rec), color in zip(y, all_roi.iterrows(), colors):
        ax.plot([rec["ci_low_delta_mse"], rec["ci_high_delta_mse"]], [yi, yi], color=color, lw=1.0, alpha=0.95)
        face = color if rec["fdr_q_delta_mse"] <= 0.05 else "white"
        ax.plot(rec["mean_delta_mse"], yi, "o", ms=3.4, color=color, mfc=face, mec=color, mew=0.75)

    zero_line(ax, "x")
    add_grid(ax, "x")
    lang_count = int((all_roi["network"] == "language").sum())
    ax.axhspan(-0.5, lang_count - 0.5, color="#DDEAF8", alpha=0.25, zorder=-2)
    ax.axhspan(lang_count - 0.5, len(all_roi) - 0.5, color="#F1F3F5", alpha=0.70, zorder=-2)
    ax.text(-0.181, (lang_count - 1) / 2, "language", fontsize=6.3, va="center", ha="left", color=PALETTE["language"])
    ax.text(-0.181, lang_count + (len(all_roi) - lang_count - 1) / 2, "MD", fontsize=6.3, va="center", ha="left", color=PALETTE["md"])
    ax.set_yticks(y)
    ax.set_yticklabels(all_roi["label"], fontsize=5.2)
    ax.set_xlabel("Per-ROI \u0394MSE vs text-only", fontsize=7)
    ax.set_xlim(-0.19, 0.04)
    ax.invert_yaxis()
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
    global SOURCE, OUT, ROI_QC
    args = parse_args()
    SOURCE = resolve_path(args.source_dir)
    OUT = resolve_path(args.figures_dir)
    ROI_QC = resolve_path(args.roi_qc)

    reset_panel_labels()
    spec = read_csv("fig4_target_set_specificity.csv")
    roi = read_csv("fig4_all_roi_forest.csv")

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(136)))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.26, 0.82],
        width_ratios=[1.0, 1.46],
        wspace=0.42,
        hspace=0.34,
    )

    draw_brainmap_panel(fig, gs[0, :], roi)
    ax_b = fig.add_subplot(gs[1, 0])
    draw_specificity_panel(ax_b, spec)
    ax_c = fig.add_subplot(gs[1, 1])
    draw_top_roi_panel(ax_c, roi)

    draw_aligned_panel_labels(fig)
    save_figure(fig, "figure4_network_roi_specificity")


if __name__ == "__main__":
    main()
