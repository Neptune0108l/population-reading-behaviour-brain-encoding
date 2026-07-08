from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from _00_encoding_core import markdown_table


CONTRASTS = [
    (
        "right_temporal_vs_all_md",
        "right temporal language 增益是否强于 all-MD",
        "right_temporal_language",
        "all_md",
    ),
    (
        "all_language_vs_all_md",
        "all-language 增益是否强于 all-MD",
        "all_language",
        "all_md",
    ),
    (
        "right_temporal_vs_all_language",
        "right temporal language 增益是否强于 all-language 平均",
        "right_temporal_language",
        "all_language",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Network specificity tests for population sentence-eye gain.")
    parser.add_argument(
        "--subject-stability",
        default="results/tables/incremental_controls_subject_stability.csv",
    )
    parser.add_argument(
        "--per-roi",
        default="results/tables/population_sentence_eye_per_roi_stats.csv",
    )
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--random-seed", type=int, default=20260704)
    return parser.parse_args()


def bootstrap_ci(values: np.ndarray, n_samples: int, seed: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        means[idx] = np.nanmean(rng.choice(values, size=len(values), replace=True))
    return float(np.nanpercentile(means, 2.5)), float(np.nanpercentile(means, 97.5))


def safe_wilcoxon(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if len(values) == 0 or np.allclose(values, 0):
        return float("nan")
    try:
        return float(wilcoxon(values).pvalue)
    except ValueError:
        return float("nan")


def build_target_set_contrasts(stability: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    metric_map = {
        "mse": "mean_delta_mse_full_text_plus_pop_eye_vs_text",
        "pearson": "mean_delta_pearson_full_text_plus_pop_eye_vs_text",
    }
    for split_scheme in sorted(stability["split_scheme"].unique()):
        split = stability[stability["split_scheme"].eq(split_scheme)]
        wide = split.pivot(index="heldout", columns="target_set", values=list(metric_map.values()))
        for contrast_name, label_zh, left, right in CONTRASTS:
            for metric_name, metric_col in metric_map.items():
                if (metric_col, left) not in wide.columns or (metric_col, right) not in wide.columns:
                    continue
                diff = wide[(metric_col, left)] - wide[(metric_col, right)]
                values = diff.to_numpy(dtype=np.float64)
                ci_low, ci_high = bootstrap_ci(values, args.bootstrap_samples, args.random_seed + len(rows) * 17)
                rows.append(
                    {
                        "split_scheme": split_scheme,
                        "contrast": contrast_name,
                        "contrast_label_zh": label_zh,
                        "left_target_set": left,
                        "right_target_set": right,
                        "metric": metric_name,
                        "n_subjects": int(np.isfinite(values).sum()),
                        "mean_left_minus_right": float(np.nanmean(values)),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "wilcoxon_p": safe_wilcoxon(values),
                        "fraction_left_stronger": float(np.nanmean(values < 0 if metric_name == "mse" else values > 0)),
                        "interpretation": (
                            "负值表示 left target 的 MSE 增益强于 right target"
                            if metric_name == "mse"
                            else "正值表示 left target 的 Pearson 增益强于 right target"
                        ),
                    }
                )
    return pd.DataFrame(rows)


def build_top_roi(per_roi: pd.DataFrame) -> pd.DataFrame:
    sub = per_roi[per_roi["condition"].eq("P1_text_plus_population_sentence_eye")].copy()
    if sub.empty:
        return sub
    cols = [
        "target_short",
        "network",
        "mean_delta_mse",
        "ci_low_delta_mse",
        "ci_high_delta_mse",
        "fdr_q_delta_mse",
        "mean_delta_pearson",
        "ci_low_delta_pearson",
        "ci_high_delta_pearson",
    ]
    return sub[cols].sort_values("mean_delta_mse").reset_index(drop=True)


def write_plot(contrasts: pd.DataFrame, fig_path: Path) -> None:
    sub = contrasts[
        contrasts["split_scheme"].eq("leave_subject_out")
        & contrasts["metric"].eq("mse")
        & contrasts["contrast"].isin(["right_temporal_vs_all_md", "all_language_vs_all_md", "right_temporal_vs_all_language"])
    ].copy()
    if sub.empty:
        return
    order = ["right_temporal_vs_all_md", "all_language_vs_all_md", "right_temporal_vs_all_language"]
    sub["order"] = sub["contrast"].map({name: idx for idx, name in enumerate(order)})
    sub = sub.sort_values("order")
    labels = ["RT language\nvs MD", "All language\nvs MD", "RT language\nvs all language"]
    means = sub["mean_left_minus_right"].to_numpy(dtype=np.float64)
    low = sub["ci_low"].to_numpy(dtype=np.float64)
    high = sub["ci_high"].to_numpy(dtype=np.float64)
    yerr = np.vstack([means - low, high - means])
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=160)
    ax.bar(np.arange(len(sub)), means, color=["#4C78A8", "#59A14F", "#F28E2B"], width=0.68)
    ax.errorbar(np.arange(len(sub)), means, yerr=yerr, fmt="none", color="black", capsize=4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(sub)), labels)
    ax.set_ylabel("Delta MSE difference")
    ax.set_title("Population sentence-eye gain specificity")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def write_report(report_path: Path, contrasts: pd.DataFrame, top_roi: pd.DataFrame, output_paths: dict[str, Path]) -> None:
    main = contrasts[
        contrasts["split_scheme"].eq("leave_subject_out")
        & contrasts["metric"].isin(["mse", "pearson"])
    ][
        [
            "contrast",
            "contrast_label_zh",
            "metric",
            "n_subjects",
            "mean_left_minus_right",
            "ci_low",
            "ci_high",
            "fraction_left_stronger",
            "interpretation",
        ]
    ].sort_values(["contrast", "metric"])
    roi_display = top_roi.head(15)
    lines = [
        "# Population sentence-eye network specificity",
        "",
        "本分析用 held-out subject 内的配对差异比较不同 target set 的增益强弱。",
        "",
        "## 1. Target-set 配对比较",
        "",
        markdown_table(main),
        "",
        "## 2. 增益最大的 ROI",
        "",
        markdown_table(roi_display),
        "",
        "## 3. 解释",
        "",
        "- MSE 对比中，负的 `mean_left_minus_right` 表示左侧 target set 的误差下降更大。",
        "- 如果 `right_temporal_vs_all_md` 的 MSE CI 低于 0，说明 right temporal language ROI 的增益强于 all-MD 平均。",
        "- 如果 `right_temporal_vs_all_language` 的 MSE CI 低于 0，说明 right temporal 不只是 language network 平均效应，而是语言网络内部更集中的效应。",
        "",
        "## 4. 输出文件",
        "",
    ]
    for label, path in output_paths.items():
        lines.append(f"- {label}: `{path.as_posix()}`")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    reports_dir = output_dir / "reports"
    figures_dir = output_dir / "figures"
    for path in [tables_dir, reports_dir, figures_dir]:
        path.mkdir(parents=True, exist_ok=True)

    stability = pd.read_csv(args.subject_stability)
    per_roi = pd.read_csv(args.per_roi)
    contrasts = build_target_set_contrasts(stability, args)
    top_roi = build_top_roi(per_roi)

    contrast_path = tables_dir / "network_specificity_contrasts.csv"
    top_roi_path = tables_dir / "network_specificity_top_roi.csv"
    report_path = reports_dir / "network_specificity.md"
    fig_path = figures_dir / "network_specificity_mse.png"

    contrasts.to_csv(contrast_path, index=False, encoding="utf-8-sig")
    top_roi.to_csv(top_roi_path, index=False, encoding="utf-8-sig")
    write_plot(contrasts, fig_path)
    write_report(
        report_path,
        contrasts,
        top_roi,
        {
            "contrasts": contrast_path,
            "top_roi": top_roi_path,
            "figure": fig_path,
        },
    )
    print(f"contrast rows: {len(contrasts)}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
