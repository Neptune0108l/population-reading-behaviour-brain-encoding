from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _00_encoding_core import (
    CONTROL_COLS,
    RAW_EYE_COLS,
    SURPRISAL_COLS,
    markdown_table,
    target_cols,
    target_set_members,
    validate_columns,
)


EYE_LABELS_ZH = {
    "fixation_count": "fixation count",
    "total_reading_time": "total reading time",
    "log_total_reading_time": "log total reading time",
    "mean_fix_duration": "mean fixation duration",
    "regression_rate": "regression rate",
    "reading_load": "阅读负荷组合",
    "duration": "阅读时间组合",
}


@dataclass(frozen=True)
class EyeFeature:
    name: str
    source_cols: list[str]
    label_zh: str
    kind: str = "single"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sentence-level eye-brain coupling with split-half subjects.")
    parser.add_argument("--data", default="data/processed/joint_supervision_sentence_subject_table.csv")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--random-seed", type=int, default=20260703)
    return parser.parse_args()


def eye_features() -> list[EyeFeature]:
    return [
        EyeFeature("fixation_count", ["eye_fixation_count_sum"], EYE_LABELS_ZH["fixation_count"]),
        EyeFeature("total_reading_time", ["eye_total_reading_time_sum"], EYE_LABELS_ZH["total_reading_time"]),
        EyeFeature("log_total_reading_time", ["eye_log_total_reading_time_sum"], EYE_LABELS_ZH["log_total_reading_time"]),
        EyeFeature("mean_fix_duration", ["eye_mean_fix_duration_mean"], EYE_LABELS_ZH["mean_fix_duration"]),
        EyeFeature("regression_rate", ["eye_regression_rate"], EYE_LABELS_ZH["regression_rate"]),
        EyeFeature(
            "reading_load",
            ["eye_fixation_count_sum", "eye_total_reading_time_sum", "eye_log_total_reading_time_sum"],
            EYE_LABELS_ZH["reading_load"],
            "composite",
        ),
        EyeFeature(
            "duration",
            ["eye_total_reading_time_sum", "eye_log_total_reading_time_sum", "eye_mean_fix_duration_mean"],
            EYE_LABELS_ZH["duration"],
            "composite",
        ),
    ]


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 4 or np.nanstd(x) <= 1e-12 or np.nanstd(y) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 4 or np.nanstd(x) <= 1e-12 or np.nanstd(y) <= 1e-12:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def zscore_columns(values: np.ndarray) -> np.ndarray:
    mean = np.nanmean(values, axis=0, keepdims=True)
    std = np.nanstd(values, axis=0, keepdims=True)
    std = np.where(std <= 1e-12, 1.0, std)
    return (values - mean) / std


def residualize(y: np.ndarray, controls: np.ndarray) -> np.ndarray:
    mask = np.isfinite(y) & np.isfinite(controls).all(axis=1)
    out = np.full_like(y, np.nan, dtype=np.float64)
    if mask.sum() < controls.shape[1] + 3:
        return out
    x = controls[mask]
    design = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(design, y[mask], rcond=None)
    out[mask] = y[mask] - design @ beta
    return out


def sentence_table(df: pd.DataFrame, subjects: np.ndarray, target_sets: dict[str, list[str]]) -> pd.DataFrame:
    sub = df[df["subject_id"].astype(str).isin(subjects)].copy()
    grouped = sub.groupby("sentence_id", sort=True)
    eye = grouped[RAW_EYE_COLS].mean(numeric_only=True)
    out = eye.copy()
    for target_set, members in target_sets.items():
        if not members:
            continue
        brain_by_roi = grouped[members].mean(numeric_only=True)
        out[f"brain_{target_set}"] = brain_by_roi.mean(axis=1)
    return out.reset_index()


def control_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [col for col in CONTROL_COLS + SURPRISAL_COLS if col in df.columns]
    controls = df.groupby("sentence_id", sort=True)[cols].mean(numeric_only=True).reset_index()
    return controls


def feature_vector(table: pd.DataFrame, feature: EyeFeature) -> np.ndarray:
    values = table[feature.source_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if feature.kind == "single":
        return values[:, 0]
    return np.nanmean(zscore_columns(values), axis=1)


def bootstrap_ci(values: np.ndarray, n_samples: int, seed: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        means[idx] = np.nanmean(rng.choice(values, size=len(values), replace=True))
    return float(np.nanpercentile(means, 2.5)), float(np.nanpercentile(means, 97.5))


def summarize(values: pd.DataFrame, group_cols: list[str], value_cols: list[str], args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for keys, group in values.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, object] = dict(zip(group_cols, keys))
        row["n_units"] = int(len(group))
        for value_col in value_cols:
            arr = group[value_col].to_numpy(dtype=np.float64)
            ci_low, ci_high = bootstrap_ci(arr, args.bootstrap_samples, args.random_seed + len(rows) * 37 + len(value_col))
            row[f"mean_{value_col}"] = float(np.nanmean(arr))
            row[f"ci_low_{value_col}"] = ci_low
            row[f"ci_high_{value_col}"] = ci_high
            if value_col.endswith("_r") or value_col.endswith("_rho"):
                row[f"positive_fraction_{value_col}"] = float(np.nanmean(arr > 0))
        rows.append(row)
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(args.data).reset_index(drop=True)
    validate_columns(df, ["subject_id", "sentence_id"] + RAW_EYE_COLS, "input data")
    targets = target_cols(df)
    target_sets = target_set_members(targets)
    target_sets = {key: value for key, value in target_sets.items() if key in ["right_temporal_language", "all_language", "all_md"] and value}
    features = eye_features()
    controls = control_table(df)
    control_cols = [col for col in controls.columns if col != "sentence_id"]
    control_values = controls[control_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)

    subjects = np.array(sorted(df["subject_id"].astype(str).unique()))
    rng = np.random.default_rng(args.random_seed)
    coupling_rows: list[dict[str, object]] = []
    reliability_rows: list[dict[str, object]] = []

    for repeat in range(args.repeats):
        shuffled = subjects[rng.permutation(len(subjects))]
        half = len(shuffled) // 2
        split_a = shuffled[:half]
        split_b = shuffled[half:]
        table_a = sentence_table(df, split_a, target_sets).merge(controls, on="sentence_id", how="inner")
        table_b = sentence_table(df, split_b, target_sets).merge(controls, on="sentence_id", how="inner")

        for feature in features:
            eye_a = feature_vector(table_a, feature)
            eye_b = feature_vector(table_b, feature)
            reliability_rows.append(
                {
                    "repeat": repeat,
                    "modality": "eye",
                    "item": feature.name,
                    "item_label_zh": feature.label_zh,
                    "raw_r": safe_pearson(eye_a, eye_b),
                    "raw_rho": safe_spearman(eye_a, eye_b),
                    "partial_r": safe_pearson(residualize(eye_a, control_values), residualize(eye_b, control_values)),
                }
            )

        for target_set in target_sets:
            brain_a = table_a[f"brain_{target_set}"].to_numpy(dtype=np.float64)
            brain_b = table_b[f"brain_{target_set}"].to_numpy(dtype=np.float64)
            reliability_rows.append(
                {
                    "repeat": repeat,
                    "modality": "brain",
                    "item": target_set,
                    "item_label_zh": target_set,
                    "raw_r": safe_pearson(brain_a, brain_b),
                    "raw_rho": safe_spearman(brain_a, brain_b),
                    "partial_r": safe_pearson(residualize(brain_a, control_values), residualize(brain_b, control_values)),
                }
            )
            for direction, eye_table, brain_vector in [
                ("A_eye_to_B_brain", table_a, brain_b),
                ("B_eye_to_A_brain", table_b, brain_a),
            ]:
                residual_brain = residualize(brain_vector, control_values)
                for feature in features:
                    eye_vector = feature_vector(eye_table, feature)
                    residual_eye = residualize(eye_vector, control_values)
                    coupling_rows.append(
                        {
                            "repeat": repeat,
                            "direction": direction,
                            "target_set": target_set,
                            "eye_feature": feature.name,
                            "eye_feature_label_zh": feature.label_zh,
                            "raw_r": safe_pearson(eye_vector, brain_vector),
                            "raw_rho": safe_spearman(eye_vector, brain_vector),
                            "partial_r": safe_pearson(residual_eye, residual_brain),
                            "partial_rho": safe_spearman(residual_eye, residual_brain),
                        }
                    )

    coupling = pd.DataFrame(coupling_rows)
    reliability = pd.DataFrame(reliability_rows)
    coupling_summary = summarize(
        coupling,
        ["target_set", "eye_feature", "eye_feature_label_zh"],
        ["raw_r", "raw_rho", "partial_r", "partial_rho"],
        args,
    ).sort_values(["target_set", "mean_partial_r"], ascending=[True, False])
    reliability_summary = summarize(
        reliability,
        ["modality", "item", "item_label_zh"],
        ["raw_r", "raw_rho", "partial_r"],
        args,
    ).sort_values(["modality", "mean_raw_r"], ascending=[True, False])
    config = {
        "data_path": args.data,
        "n_rows": int(len(df)),
        "n_subjects": int(len(subjects)),
        "n_sentences": int(df["sentence_id"].nunique()),
        "repeats": int(args.repeats),
        "bootstrap_samples": int(args.bootstrap_samples),
        "random_seed": int(args.random_seed),
        "control_residualization": ",".join(control_cols),
    }
    return coupling, reliability, pd.concat(
        [
            coupling_summary.assign(table_type="coupling_summary"),
            reliability_summary.assign(table_type="reliability_summary"),
        ],
        ignore_index=True,
        sort=False,
    ), config


def write_plot(summary: pd.DataFrame, fig_path: Path) -> None:
    coupling = summary[summary["table_type"].eq("coupling_summary")].copy()
    sub = coupling[
        coupling["target_set"].isin(["right_temporal_language", "all_language", "all_md"])
        & coupling["eye_feature"].isin(["log_total_reading_time", "reading_load", "duration", "regression_rate"])
    ].copy()
    if sub.empty:
        return
    target_order = ["right_temporal_language", "all_language", "all_md"]
    feature_order = ["reading_load", "duration", "log_total_reading_time", "regression_rate"]
    sub["target_order"] = sub["target_set"].map({name: idx for idx, name in enumerate(target_order)})
    sub["feature_order"] = sub["eye_feature"].map({name: idx for idx, name in enumerate(feature_order)})
    sub = sub.sort_values(["target_order", "feature_order"])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), dpi=160, sharey=True)
    colors = ["#4C78A8", "#59A14F", "#F28E2B", "#B07AA1"]
    for ax, target_set in zip(axes, target_order):
        part = sub[sub["target_set"].eq(target_set)]
        labels = [str(x).replace("_", "\n") for x in part["eye_feature"]]
        means = part["mean_partial_r"].to_numpy(dtype=np.float64)
        low = part["ci_low_partial_r"].to_numpy(dtype=np.float64)
        high = part["ci_high_partial_r"].to_numpy(dtype=np.float64)
        yerr = np.vstack([means - low, high - means])
        ax.bar(np.arange(len(part)), means, color=colors[: len(part)], width=0.68)
        ax.errorbar(np.arange(len(part)), means, yerr=yerr, fmt="none", color="black", capsize=3)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(np.arange(len(part)), labels, fontsize=8)
        ax.set_title(target_set.replace("_", "\n"), fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Split-half partial r")
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def write_report(
    report_path: Path,
    summary: pd.DataFrame,
    config: dict[str, object],
    output_paths: dict[str, Path],
) -> None:
    coupling = summary[summary["table_type"].eq("coupling_summary")].copy()
    reliability = summary[summary["table_type"].eq("reliability_summary")].copy()
    main_coupling = coupling[
        coupling["target_set"].isin(["right_temporal_language", "all_language", "all_md"])
        & coupling["eye_feature"].isin(
            ["reading_load", "duration", "log_total_reading_time", "total_reading_time", "mean_fix_duration", "regression_rate"]
        )
    ][
        [
            "target_set",
            "eye_feature",
            "eye_feature_label_zh",
            "n_units",
            "mean_raw_r",
            "ci_low_raw_r",
            "ci_high_raw_r",
            "mean_partial_r",
            "ci_low_partial_r",
            "ci_high_partial_r",
            "positive_fraction_partial_r",
        ]
    ].sort_values(["target_set", "mean_partial_r"], ascending=[True, False])
    main_reliability = reliability[
        reliability["modality"].isin(["eye", "brain"])
        & reliability["item"].isin(
            [
                "reading_load",
                "duration",
                "log_total_reading_time",
                "total_reading_time",
                "right_temporal_language",
                "all_language",
                "all_md",
            ]
        )
    ][
        [
            "modality",
            "item",
            "item_label_zh",
            "n_units",
            "mean_raw_r",
            "ci_low_raw_r",
            "ci_high_raw_r",
            "mean_partial_r",
            "ci_low_partial_r",
            "ci_high_partial_r",
        ]
    ].sort_values(["modality", "mean_raw_r"], ascending=[True, False])
    lines = [
        "# Sentence-level eye-brain coupling and split-half reliability",
        "",
        "本分析用跨被试分半方式检验句子级群体阅读行为是否与另一半被试的句子级脑反应相关。",
        "",
        "## 1. 配置",
        "",
        markdown_table(pd.DataFrame([config]).T.reset_index().rename(columns={"index": "item", 0: "value"})),
        "",
        "## 2. 分半可靠性",
        "",
        "同一模态在两半被试中的句子级相关。`partial_r` 为残差化低层文本和 surprisal 后的相关。",
        "",
        markdown_table(main_reliability),
        "",
        "## 3. 跨半 eye-brain coupling",
        "",
        "A 半被试的句子平均眼动预测 B 半被试的句子平均脑反应，并同时计算反方向；下表汇总所有重复和方向。",
        "",
        markdown_table(main_coupling),
        "",
        "## 4. 解释",
        "",
        "- 若 reading-load / reading-time 指标在 right temporal language ROI 上保持正的 partial r，说明句子级阅读负荷与语言颞叶脑反应存在跨被试耦合。",
        "- 如果 residualization 后相关减弱，说明低层文本和 surprisal 解释了部分 eye-brain 关系，但不必然否定编码模型中的增量效果。",
        "- 该分析是机制性补充，不替代 LOSO encoding 的主统计证据。",
        "",
        "## 5. 输出文件",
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

    coupling, reliability, summary, config = run(args)
    coupling_path = tables_dir / "sentence_level_coupling_metrics.csv"
    reliability_path = tables_dir / "sentence_level_reliability_metrics.csv"
    summary_path = tables_dir / "sentence_level_coupling_summary.csv"
    report_path = reports_dir / "sentence_level_coupling.md"
    fig_path = figures_dir / "sentence_level_coupling_partial_r.png"

    coupling.to_csv(coupling_path, index=False, encoding="utf-8-sig")
    reliability.to_csv(reliability_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    write_plot(summary, fig_path)
    write_report(
        report_path,
        summary,
        config,
        {
            "coupling_metrics": coupling_path,
            "reliability_metrics": reliability_path,
            "summary": summary_path,
            "figure": fig_path,
        },
    )
    print(f"coupling rows: {len(coupling)}")
    print(f"reliability rows: {len(reliability)}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
