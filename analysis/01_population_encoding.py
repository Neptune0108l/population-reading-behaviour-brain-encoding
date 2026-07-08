from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _00_encoding_core import (
    BASELINE_CONDITION,
    CONTROL_COLS,
    RAW_EYE_COLS,
    build_bootstrap,
    build_delta,
    build_roi_specificity,
    fit_predict_multi,
    markdown_table,
    metric_rows,
    split_specs,
    target_cols,
    text_cols,
    validate_columns,
)


@dataclass(frozen=True)
class PopEyeCondition:
    name: str
    label_zh: str
    feature_cols: list[str]
    feature_kind: str = "static"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fold-safe population sentence-mean eye encoding analysis.")
    parser.add_argument("--data", default="data/processed/joint_supervision_sentence_subject_table.csv")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--splits", nargs="+", default=["leave_subject_out", "leave_sentence_out"])
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--random-seed", type=int, default=20260630)
    parser.add_argument("--max-folds", type=int, default=0)
    return parser.parse_args()


def make_alphas() -> np.ndarray:
    return np.logspace(-2, 4, 13)


def pop_eye_cols(prefix: str) -> list[str]:
    return [f"{prefix}_{col}" for col in RAW_EYE_COLS]


def conditions(df: pd.DataFrame) -> list[PopEyeCondition]:
    txt = text_cols(df)
    pop_cols = pop_eye_cols("pop_sentence")
    centered_cols = pop_eye_cols("subject_centered")
    out = [
        PopEyeCondition(BASELINE_CONDITION, "纯文本 frozen LLM", txt),
        PopEyeCondition("P1_text_plus_population_sentence_eye", "文本 + 训练折句子平均眼动", txt + pop_cols, "pop_sentence"),
        PopEyeCondition("P2_population_sentence_eye_only", "仅训练折句子平均眼动", pop_cols, "pop_sentence"),
        PopEyeCondition("P3_controls_plus_population_sentence_eye", "低层文本 + 训练折句子平均眼动", CONTROL_COLS + pop_cols, "pop_sentence"),
        PopEyeCondition("P4_text_plus_subject_centered_eye", "文本 + subject-centered 眼动", txt + centered_cols, "subject_centered"),
        PopEyeCondition("P5_subject_centered_eye_only", "仅 subject-centered 眼动", centered_cols, "subject_centered"),
    ]
    label_map = {
        "eye_fixation_count_sum": "fixation count",
        "eye_total_reading_time_sum": "total reading time",
        "eye_log_total_reading_time_sum": "log total reading time",
        "eye_mean_fix_duration_mean": "mean fixation duration",
        "eye_regression_rate": "regression rate",
    }
    for col in RAW_EYE_COLS:
        out.append(
            PopEyeCondition(
                f"P6_text_plus_pop_sentence_{col.replace('eye_', '')}",
                f"文本 + 句子平均单眼动：{label_map[col]}",
                txt + [f"pop_sentence_{col}"],
                "pop_sentence",
            )
        )
    out.extend(
        [
            PopEyeCondition(
                "P7_text_plus_pop_sentence_reading_load",
                "文本 + 句子平均阅读负荷组合",
                txt
                + [
                    "pop_sentence_eye_fixation_count_sum",
                    "pop_sentence_eye_total_reading_time_sum",
                    "pop_sentence_eye_log_total_reading_time_sum",
                ],
                "pop_sentence",
            ),
            PopEyeCondition(
                "P8_text_plus_pop_sentence_duration",
                "文本 + 句子平均阅读时间组合",
                txt
                + [
                    "pop_sentence_eye_total_reading_time_sum",
                    "pop_sentence_eye_log_total_reading_time_sum",
                    "pop_sentence_eye_mean_fix_duration_mean",
                ],
                "pop_sentence",
            ),
        ]
    )
    return out


def as_numeric(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)


def add_population_sentence_eye(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_out = train_df.copy()
    test_out = test_df.copy()
    global_mean = train_df[RAW_EYE_COLS].apply(pd.to_numeric, errors="coerce").mean(axis=0)
    sentence_mean = (
        train_df.groupby("sentence_id", sort=False)[RAW_EYE_COLS]
        .mean(numeric_only=True)
        .reset_index()
        .rename(columns={col: f"pop_sentence_{col}" for col in RAW_EYE_COLS})
    )
    train_out = train_out.merge(sentence_mean, on="sentence_id", how="left")
    test_out = test_out.merge(sentence_mean, on="sentence_id", how="left")
    for col in RAW_EYE_COLS:
        pop_col = f"pop_sentence_{col}"
        train_out[pop_col] = train_out[pop_col].fillna(float(global_mean[col]))
        test_out[pop_col] = test_out[pop_col].fillna(float(global_mean[col]))
    return train_out, test_out


def add_subject_centered_eye(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_out = train_df.copy()
    test_out = test_df.copy()
    train_subject_mean = train_df.groupby("subject_id", sort=False)[RAW_EYE_COLS].transform("mean")
    test_subject_mean = test_df.groupby("subject_id", sort=False)[RAW_EYE_COLS].transform("mean")
    for col in RAW_EYE_COLS:
        centered_col = f"subject_centered_{col}"
        train_out[centered_col] = pd.to_numeric(train_df[col], errors="coerce") - pd.to_numeric(
            train_subject_mean[col], errors="coerce"
        )
        test_out[centered_col] = pd.to_numeric(test_df[col], errors="coerce") - pd.to_numeric(
            test_subject_mean[col], errors="coerce"
        )
    return train_out, test_out


def prepare_condition_data(
    condition: PopEyeCondition,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if condition.feature_kind == "pop_sentence":
        return add_population_sentence_eye(train_df, test_df)
    if condition.feature_kind == "subject_centered":
        return add_subject_centered_eye(train_df, test_df)
    return train_df.copy(), test_df.copy()


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(args.data).reset_index(drop=True)
    validate_columns(df, ["subject_id", "sentence_id"] + RAW_EYE_COLS, "input data")
    targets = target_cols(df)
    conds = conditions(df)
    alphas = make_alphas()
    rows: list[dict[str, object]] = []

    for split_scheme, group_col in split_specs(args.splits):
        groups = df[group_col].astype(str)
        heldouts = sorted(groups.unique())
        if args.max_folds > 0:
            heldouts = heldouts[: args.max_folds]
        for fold_id, heldout in enumerate(heldouts):
            train_idx = groups.ne(heldout).to_numpy()
            test_idx = groups.eq(heldout).to_numpy()
            train_df = df.loc[train_idx].copy().reset_index(drop=True)
            test_df = df.loc[test_idx].copy().reset_index(drop=True)
            for condition in conds:
                train_aug, test_aug = prepare_condition_data(condition, train_df, test_df)
                pred = fit_predict_multi(train_aug, test_aug, condition.feature_cols, targets, alphas)
                rows.extend(
                    metric_rows(
                        test_aug,
                        pred,
                        targets,
                        split_scheme,
                        fold_id,
                        heldout,
                        condition,  # type: ignore[arg-type]
                        shuffle_repeat=-1,
                    )
                )
    config = {
        "data_path": args.data,
        "n_rows": len(df),
        "n_targets": len(targets),
        "splits": ",".join(args.splits),
        "bootstrap_samples": args.bootstrap_samples,
    }
    return pd.DataFrame(rows), config


def write_report(report_path: Path, bootstrap: pd.DataFrame, config: dict[str, object], output_paths: dict[str, Path]) -> None:
    primary = bootstrap[
        bootstrap["split_scheme"].eq("leave_subject_out")
        & bootstrap["target_set"].isin(["right_temporal_language", "primary_language", "all_language", "all_md"])
    ][
        [
            "condition",
            "condition_label_zh",
            "target_set",
            "n_units",
            "mean_delta_mse_vs_text_only",
            "ci_low_delta_mse",
            "ci_high_delta_mse",
            "improved_unit_fraction_mse",
            "mean_delta_pearson_vs_text_only",
            "ci_low_delta_pearson",
            "ci_high_delta_pearson",
        ]
    ].sort_values(["target_set", "mean_delta_mse_vs_text_only"])
    lines = [
        "# Population sentence-eye brain encoding",
        "",
        "本实验检验：脑编码增益是否主要来自群体层面的句子阅读难度/阅读行为摘要，而不是同一被试的个体眼动。",
        "",
        "## 1. 配置",
        "",
        markdown_table(pd.DataFrame([config]).T.reset_index().rename(columns={"index": "item", 0: "value"})),
        "",
        "## 2. LOSO 主结果",
        "",
        markdown_table(primary),
        "",
        "## 3. 解释要点",
        "",
        "- `P1_text_plus_population_sentence_eye` 只使用训练折 subjects 计算每个 sentence 的平均眼动，因此在 leave-subject-out 中不使用 held-out subject 的眼动。",
        "- 如果 P1 稳定优于 text-only，而 `subject-centered eye` 较弱，说明主要信号来自句子级群体阅读行为，而不是个体偏差。",
        "- leave-sentence-out 中 held-out sentence 没有训练折句子均值，因此该条件会退化为全局均值；它不应被用来证明新句子泛化。",
        "",
        "## 4. 输出文件",
        "",
    ]
    for label, path in output_paths.items():
        lines.append(f"- {label}: `{path.as_posix()}`")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_plot(bootstrap: pd.DataFrame, fig_path: Path) -> None:
    sub = bootstrap[
        bootstrap["split_scheme"].eq("leave_subject_out")
        & bootstrap["target_set"].eq("all_language")
        & bootstrap["condition"].isin(
            [
                "P1_text_plus_population_sentence_eye",
                "P3_controls_plus_population_sentence_eye",
                "P4_text_plus_subject_centered_eye",
            ]
        )
    ].copy()
    if sub.empty:
        return
    sub = sub.sort_values("mean_delta_mse_vs_text_only")
    labels = ["text+pop-eye" if c == "P1_text_plus_population_sentence_eye" else "controls+pop-eye" if c == "P3_controls_plus_population_sentence_eye" else "text+centered-eye" for c in sub["condition"]]
    means = sub["mean_delta_mse_vs_text_only"].to_numpy(dtype=np.float64)
    low = sub["ci_low_delta_mse"].to_numpy(dtype=np.float64)
    high = sub["ci_high_delta_mse"].to_numpy(dtype=np.float64)
    yerr = np.vstack([means - low, high - means])
    fig, ax = plt.subplots(figsize=(5.8, 4.0), dpi=160)
    ax.bar(np.arange(len(sub)), means, color=["#4C78A8", "#59A14F", "#E15759"][: len(sub)], width=0.68)
    ax.errorbar(np.arange(len(sub)), means, yerr=yerr, fmt="none", color="black", capsize=4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(sub)), labels, rotation=20, ha="right")
    ax.set_ylabel("Delta MSE vs text-only")
    ax.set_title("All language ROI")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    reports_dir = output_dir / "reports"
    figures_dir = output_dir / "figures"
    for path in [tables_dir, reports_dir, figures_dir]:
        path.mkdir(parents=True, exist_ok=True)
    metrics, config = run(args)
    delta = build_delta(metrics)
    bootstrap = build_bootstrap(delta, args)
    roi = build_roi_specificity(delta)

    metrics_path = tables_dir / "population_sentence_eye_metrics.csv"
    delta_path = tables_dir / "population_sentence_eye_delta.csv"
    bootstrap_path = tables_dir / "population_sentence_eye_bootstrap_ci.csv"
    roi_path = tables_dir / "population_sentence_eye_roi_specificity.csv"
    report_path = reports_dir / "population_sentence_eye.md"
    fig_path = figures_dir / "population_sentence_eye_all_language.png"

    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    delta.to_csv(delta_path, index=False, encoding="utf-8-sig")
    bootstrap.to_csv(bootstrap_path, index=False, encoding="utf-8-sig")
    roi.to_csv(roi_path, index=False, encoding="utf-8-sig")
    write_plot(bootstrap, fig_path)
    write_report(
        report_path,
        bootstrap,
        config,
        {
            "metrics": metrics_path,
            "delta": delta_path,
            "bootstrap": bootstrap_path,
            "roi_specificity": roi_path,
            "figure": fig_path,
        },
    )
    print(f"metrics rows: {len(metrics)}")
    print(f"bootstrap rows: {len(bootstrap)}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
