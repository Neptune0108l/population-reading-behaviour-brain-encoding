from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


TARGET_SETS = {
    "right_temporal_language": [
        "roi_language_rh_anttemp_mean__subject_mad_z",
        "roi_language_rh_posttemp_mean__subject_mad_z",
    ],
    "primary_language": [
        "roi_language_rh_mfg_mean__subject_mad_z",
        "roi_language_rh_anttemp_mean__subject_mad_z",
        "roi_language_rh_posttemp_mean__subject_mad_z",
        "roi_language_lh_anttemp_mean__subject_mad_z",
        "roi_language_rh_ifg_mean__subject_mad_z",
    ],
}

CONTRASTS = [
    ("measured_vs_text", "C4_text_plus_measured_eye", "C2_text_only_llm", "真实眼动相对纯文本"),
    (
        "predicted_vs_text",
        "C5_text_plus_population_predicted_eye",
        "C2_text_only_llm",
        "预测眼动相对纯文本",
    ),
    ("shuffle_vs_text", "C6_text_plus_shuffled_eye", "C2_text_only_llm", "打乱眼动相对纯文本"),
    (
        "measured_vs_shuffle",
        "C4_text_plus_measured_eye",
        "C6_text_plus_shuffled_eye",
        "真实眼动相对打乱眼动",
    ),
    (
        "measured_vs_predicted",
        "C4_text_plus_measured_eye",
        "C5_text_plus_population_predicted_eye",
        "真实眼动相对预测眼动",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze direct condition contrasts for individual-eye controls.")
    parser.add_argument("--metrics", default="results/tables/text_eye_encoding_metrics.csv")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--random-seed", type=int, default=20260628)
    return parser.parse_args()


def target_network(target: str) -> str:
    if target.startswith("roi_language_"):
        return "language"
    if target.startswith("roi_md_"):
        return "md"
    return "other"


def available_target_sets(metrics: pd.DataFrame) -> dict[str, list[str]]:
    targets = sorted(metrics["target"].unique())
    out = {
        name: [target for target in members if target in targets]
        for name, members in TARGET_SETS.items()
    }
    out["all_language"] = [target for target in targets if target_network(target) == "language"]
    out["all_md"] = [target for target in targets if target_network(target) == "md"]
    return out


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


def condition_metric(metrics: pd.DataFrame, condition: str) -> pd.DataFrame:
    sub = metrics[metrics["condition"].eq(condition)].copy()
    group_cols = ["split_scheme", "heldout", "target"]
    # C6 contains multiple shuffled repeats; average them before condition-level contrasts.
    return (
        sub.groupby(group_cols, as_index=False)
        .agg(
            mse=("mse", "mean"),
            pearson=("pearson", "mean"),
            n_valid=("n_valid", "mean"),
        )
        .reset_index(drop=True)
    )


def build_contrasts(metrics: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    target_sets = available_target_sets(metrics)
    condition_tables = {condition: condition_metric(metrics, condition) for _, condition, _, _ in CONTRASTS}
    condition_tables.update({baseline: condition_metric(metrics, baseline) for _, _, baseline, _ in CONTRASTS})

    rows: list[dict[str, object]] = []
    for split_scheme in sorted(metrics["split_scheme"].unique()):
        for contrast_name, condition, baseline, label_zh in CONTRASTS:
            left = condition_tables[condition]
            right = condition_tables[baseline]
            merged = left.merge(
                right,
                on=["split_scheme", "heldout", "target"],
                suffixes=("_condition", "_baseline"),
            )
            merged = merged[merged["split_scheme"].eq(split_scheme)].copy()
            if merged.empty:
                continue
            merged["delta_mse"] = merged["mse_condition"] - merged["mse_baseline"]
            merged["delta_pearson"] = merged["pearson_condition"] - merged["pearson_baseline"]
            for target_set, members in target_sets.items():
                if not members:
                    continue
                sub = merged[merged["target"].isin(members)].copy()
                if sub.empty:
                    continue
                unit = (
                    sub.groupby("heldout", as_index=False)
                    .agg(
                        delta_mse=("delta_mse", "mean"),
                        delta_pearson=("delta_pearson", "mean"),
                        n_targets=("target", "nunique"),
                    )
                    .reset_index(drop=True)
                )
                mse_values = unit["delta_mse"].to_numpy(dtype=np.float64)
                pearson_values = unit["delta_pearson"].to_numpy(dtype=np.float64)
                ci_low, ci_high = bootstrap_ci(
                    mse_values,
                    args.bootstrap_samples,
                    args.random_seed + len(rows) * 31 + 1,
                )
                p_ci_low, p_ci_high = bootstrap_ci(
                    pearson_values,
                    args.bootstrap_samples,
                    args.random_seed + len(rows) * 31 + 11,
                )
                rows.append(
                    {
                        "split_scheme": split_scheme,
                        "contrast": contrast_name,
                        "contrast_label_zh": label_zh,
                        "condition": condition,
                        "baseline": baseline,
                        "target_set": target_set,
                        "n_units": int(len(unit)),
                        "mean_delta_mse": float(np.nanmean(mse_values)),
                        "ci_low_delta_mse": ci_low,
                        "ci_high_delta_mse": ci_high,
                        "wilcoxon_p_delta_mse": safe_wilcoxon(mse_values),
                        "improved_fraction_mse": float(np.nanmean(mse_values < 0)),
                        "mean_delta_pearson": float(np.nanmean(pearson_values)),
                        "ci_low_delta_pearson": p_ci_low,
                        "ci_high_delta_pearson": p_ci_high,
                        "improved_fraction_pearson": float(np.nanmean(pearson_values > 0)),
                    }
                )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, float_digits: int = 4) -> str:
    if df.empty:
        return "_无可用结果_"
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.{float_digits}f}")
    return out.to_markdown(index=False)


def write_report(report_path: Path, contrasts: pd.DataFrame, contrast_path: Path) -> None:
    primary = contrasts[
        contrasts["split_scheme"].eq("leave_subject_out")
        & contrasts["target_set"].isin(["right_temporal_language", "primary_language", "all_language", "all_md"])
        & contrasts["contrast"].isin(["measured_vs_text", "measured_vs_shuffle", "measured_vs_predicted"])
    ][
        [
            "contrast",
            "contrast_label_zh",
            "target_set",
            "n_units",
            "mean_delta_mse",
            "ci_low_delta_mse",
            "ci_high_delta_mse",
            "improved_fraction_mse",
            "mean_delta_pearson",
            "ci_low_delta_pearson",
            "ci_high_delta_pearson",
        ]
    ].sort_values(["target_set", "contrast"])

    lines = [
        "# Individual-eye condition contrasts",
        "",
        "本报告基于第一轮 ROI 编码结果，直接比较真实眼动、预测眼动、打乱眼动和纯文本条件。",
        "",
        "关键解释：",
        "",
        "- `measured_vs_text` 检验真实眼动是否优于纯文本。",
        "- `measured_vs_shuffle` 检验真实眼动是否优于打乱眼动；这是眼动-脑句子级耦合的关键诊断。",
        "- `measured_vs_predicted` 检验真实眼动是否优于模型预测眼动。",
        "",
        "## LOSO 主结果",
        "",
        markdown_table(primary),
        "",
        "## 输出文件",
        "",
        f"- 条件比较表：`{contrast_path.as_posix()}`",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    reports_dir = output_dir / "reports"
    tables_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(args.metrics)
    contrasts = build_contrasts(metrics, args)
    contrast_path = tables_dir / "individual_eye_direct_contrasts.csv"
    report_path = reports_dir / "individual_eye_direct_contrasts.md"
    contrasts.to_csv(contrast_path, index=False, encoding="utf-8-sig")
    write_report(report_path, contrasts, contrast_path)
    print(f"contrast rows: {len(contrasts)}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
