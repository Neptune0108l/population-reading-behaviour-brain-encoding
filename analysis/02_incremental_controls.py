from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from _00_encoding_core import (
    BASELINE_CONDITION,
    CONTROL_COLS,
    RAW_EYE_COLS,
    SURPRISAL_COLS,
    build_bootstrap,
    build_delta,
    fit_predict_multi,
    hidden_cols,
    markdown_table,
    metric_rows,
    split_specs,
    target_cols,
    target_network,
    target_set_members,
    text_cols,
    validate_columns,
)


@dataclass(frozen=True)
class IncrementalCondition:
    name: str
    label_zh: str
    feature_cols: list[str]
    feature_kind: str = "static"


DIRECT_CONTRASTS = [
    ("pop_eye_over_controls", "I4_controls_plus_pop_eye", "I0_controls", "句子平均眼动相对低层文本控制"),
    (
        "pop_eye_over_controls_surprisal",
        "I5_controls_surprisal_plus_pop_eye",
        "I1_controls_surprisal",
        "句子平均眼动相对低层文本+surprisal",
    ),
    ("pop_eye_over_hidden", "I6_hidden_plus_pop_eye", "I2_hidden_only", "句子平均眼动相对 hidden PCA"),
    ("pop_eye_over_full_text", "I7_full_text_plus_pop_eye", BASELINE_CONDITION, "句子平均眼动相对完整文本表征"),
    (
        "full_text_plus_pop_eye_over_controls_surprisal_pop_eye",
        "I7_full_text_plus_pop_eye",
        "I5_controls_surprisal_plus_pop_eye",
        "完整文本+句子平均眼动相对低层文本+surprisal+句子平均眼动",
    ),
    ("full_text_over_controls_surprisal", BASELINE_CONDITION, "I1_controls_surprisal", "完整文本相对低层文本+surprisal"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Population sentence-eye incremental control analysis.")
    parser.add_argument("--data", default="data/processed/joint_supervision_sentence_subject_table.csv")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--splits", nargs="+", default=["leave_subject_out"])
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--random-seed", type=int, default=20260702)
    parser.add_argument("--max-folds", type=int, default=0)
    return parser.parse_args()


def make_alphas() -> np.ndarray:
    return np.logspace(-2, 4, 13)


def pop_eye_cols() -> list[str]:
    return [f"pop_sentence_{col}" for col in RAW_EYE_COLS]


def conditions(df: pd.DataFrame) -> list[IncrementalCondition]:
    hidden = ["glm_hidden_norm_mean"] + hidden_cols(df)
    hidden = [col for col in hidden if col in df.columns]
    controls_surprisal = [col for col in CONTROL_COLS + SURPRISAL_COLS if col in df.columns]
    pop = pop_eye_cols()
    full_text = text_cols(df)
    return [
        IncrementalCondition("I0_controls", "低层文本控制", [col for col in CONTROL_COLS if col in df.columns]),
        IncrementalCondition("I1_controls_surprisal", "低层文本 + surprisal", controls_surprisal),
        IncrementalCondition("I2_hidden_only", "仅 hidden PCA / norm", hidden),
        IncrementalCondition("I3_population_sentence_eye_only", "仅训练折句子平均眼动", pop, "pop_sentence"),
        IncrementalCondition(BASELINE_CONDITION, "完整 frozen LLM 文本表征", full_text),
        IncrementalCondition("I4_controls_plus_pop_eye", "低层文本 + 训练折句子平均眼动", [col for col in CONTROL_COLS if col in df.columns] + pop, "pop_sentence"),
        IncrementalCondition("I5_controls_surprisal_plus_pop_eye", "低层文本 + surprisal + 训练折句子平均眼动", controls_surprisal + pop, "pop_sentence"),
        IncrementalCondition("I6_hidden_plus_pop_eye", "hidden PCA / norm + 训练折句子平均眼动", hidden + pop, "pop_sentence"),
        IncrementalCondition("I7_full_text_plus_pop_eye", "完整 frozen LLM 文本表征 + 训练折句子平均眼动", full_text + pop, "pop_sentence"),
    ]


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
        out_col = f"pop_sentence_{col}"
        train_out[out_col] = train_out[out_col].fillna(float(global_mean[col]))
        test_out[out_col] = test_out[out_col].fillna(float(global_mean[col]))
    return train_out, test_out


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
            pop_train, pop_test = add_population_sentence_eye(train_df, test_df)
            for condition in conds:
                use_train = pop_train if condition.feature_kind == "pop_sentence" else train_df
                use_test = pop_test if condition.feature_kind == "pop_sentence" else test_df
                pred = fit_predict_multi(use_train, use_test, condition.feature_cols, targets, alphas)
                rows.extend(
                    metric_rows(
                        use_test,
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
        "n_rows": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "n_sentences": int(df["sentence_id"].nunique()),
        "n_targets": int(len(targets)),
        "splits": ",".join(args.splits),
        "bootstrap_samples": int(args.bootstrap_samples),
        "random_seed": int(args.random_seed),
    }
    return pd.DataFrame(rows), config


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
    if len(values) == 0 or np.allclose(values, 0.0):
        return float("nan")
    try:
        return float(wilcoxon(values).pvalue)
    except ValueError:
        return float("nan")


def condition_metric(metrics: pd.DataFrame, condition: str) -> pd.DataFrame:
    sub = metrics[metrics["condition"].eq(condition)].copy()
    return (
        sub.groupby(["split_scheme", "heldout", "target"], as_index=False)
        .agg(mse=("mse", "mean"), pearson=("pearson", "mean"), n_valid=("n_valid", "mean"))
        .reset_index(drop=True)
    )


def build_direct_contrasts(metrics: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    targets = sorted(metrics["target"].unique())
    sets = target_set_members(targets)
    condition_tables = {
        condition: condition_metric(metrics, condition)
        for contrast in DIRECT_CONTRASTS
        for condition in [contrast[1], contrast[2]]
    }
    rows: list[dict[str, object]] = []
    for split_scheme in sorted(metrics["split_scheme"].unique()):
        for contrast_name, condition, baseline, label_zh in DIRECT_CONTRASTS:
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
            for target_set, members in sets.items():
                if not members:
                    continue
                sub = merged[merged["target"].isin(members)]
                unit = (
                    sub.groupby("heldout", as_index=False)
                    .agg(delta_mse=("delta_mse", "mean"), delta_pearson=("delta_pearson", "mean"))
                    .reset_index(drop=True)
                )
                mse_values = unit["delta_mse"].to_numpy(dtype=np.float64)
                pearson_values = unit["delta_pearson"].to_numpy(dtype=np.float64)
                ci_low, ci_high = bootstrap_ci(mse_values, args.bootstrap_samples, args.random_seed + len(rows) * 23)
                p_low, p_high = bootstrap_ci(
                    pearson_values,
                    args.bootstrap_samples,
                    args.random_seed + len(rows) * 23 + 7,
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
                        "ci_low_delta_pearson": p_low,
                        "ci_high_delta_pearson": p_high,
                        "improved_fraction_pearson": float(np.nanmean(pearson_values > 0)),
                    }
                )
    return pd.DataFrame(rows)


def build_subject_stability(metrics: pd.DataFrame) -> pd.DataFrame:
    full_text = condition_metric(metrics, BASELINE_CONDITION)
    full_pop = condition_metric(metrics, "I7_full_text_plus_pop_eye")
    merged = full_pop.merge(
        full_text,
        on=["split_scheme", "heldout", "target"],
        suffixes=("_pop", "_text"),
    )
    merged["delta_mse"] = merged["mse_pop"] - merged["mse_text"]
    merged["delta_pearson"] = merged["pearson_pop"] - merged["pearson_text"]
    rows: list[dict[str, object]] = []
    for split_scheme in sorted(merged["split_scheme"].unique()):
        split = merged[merged["split_scheme"].eq(split_scheme)]
        for heldout in sorted(split["heldout"].unique()):
            sub = split[split["heldout"].eq(heldout)]
            language = sub[sub["target"].map(target_network).eq("language")]
            md = sub[sub["target"].map(target_network).eq("md")]
            right_temporal = sub[
                sub["target"].isin(
                    [
                        "roi_language_rh_anttemp_mean__subject_mad_z",
                        "roi_language_rh_posttemp_mean__subject_mad_z",
                    ]
                )
            ]
            for target_set, table in [
                ("right_temporal_language", right_temporal),
                ("all_language", language),
                ("all_md", md),
            ]:
                if table.empty:
                    continue
                rows.append(
                    {
                        "split_scheme": split_scheme,
                        "heldout": heldout,
                        "target_set": target_set,
                        "mean_delta_mse_full_text_plus_pop_eye_vs_text": float(table["delta_mse"].mean()),
                        "mean_delta_pearson_full_text_plus_pop_eye_vs_text": float(table["delta_pearson"].mean()),
                        "n_targets": int(table["target"].nunique()),
                    }
                )
    return pd.DataFrame(rows)


def write_report(
    report_path: Path,
    bootstrap: pd.DataFrame,
    contrasts: pd.DataFrame,
    stability: pd.DataFrame,
    config: dict[str, object],
    output_paths: dict[str, Path],
) -> None:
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
            "mean_delta_pearson_vs_text_only",
            "ci_low_delta_pearson",
            "ci_high_delta_pearson",
        ]
    ].sort_values(["target_set", "mean_delta_mse_vs_text_only"])
    direct = contrasts[
        contrasts["split_scheme"].eq("leave_subject_out")
        & contrasts["target_set"].isin(["right_temporal_language", "all_language", "all_md"])
    ][
        [
            "contrast",
            "contrast_label_zh",
            "target_set",
            "n_units",
            "mean_delta_mse",
            "ci_low_delta_mse",
            "ci_high_delta_mse",
            "mean_delta_pearson",
            "ci_low_delta_pearson",
            "ci_high_delta_pearson",
            "improved_fraction_mse",
        ]
    ].sort_values(["target_set", "contrast"])
    stab = stability[
        stability["split_scheme"].eq("leave_subject_out")
        & stability["target_set"].isin(["right_temporal_language", "all_language", "all_md"])
    ].copy()
    stab_summary = (
        stab.groupby("target_set", as_index=False)
        .agg(
            n_subjects=("heldout", "nunique"),
            mean_delta_mse=("mean_delta_mse_full_text_plus_pop_eye_vs_text", "mean"),
            median_delta_mse=("mean_delta_mse_full_text_plus_pop_eye_vs_text", "median"),
            improved_subject_fraction_mse=("mean_delta_mse_full_text_plus_pop_eye_vs_text", lambda x: float(np.mean(np.asarray(x) < 0))),
            mean_delta_pearson=("mean_delta_pearson_full_text_plus_pop_eye_vs_text", "mean"),
            improved_subject_fraction_pearson=("mean_delta_pearson_full_text_plus_pop_eye_vs_text", lambda x: float(np.mean(np.asarray(x) > 0))),
        )
        .reset_index(drop=True)
    )
    lines = [
        "# Population sentence-eye incremental controls",
        "",
        "本实验检验训练折句子平均眼动是否在不同文本基线之上提供增量脑编码信息。",
        "",
        "## 1. 配置",
        "",
        markdown_table(pd.DataFrame([config]).T.reset_index().rename(columns={"index": "item", 0: "value"})),
        "",
        "## 2. 相对完整文本表征的结果",
        "",
        "下表中的 `delta_mse_vs_text_only` 均相对完整 frozen LLM 文本表征；负值表示优于完整文本表征。",
        "",
        markdown_table(primary),
        "",
        "## 3. 直接增量比较",
        "",
        "负的 `mean_delta_mse` 表示加入句子平均眼动或加入更强文本表征后优于对应基线。",
        "",
        markdown_table(direct),
        "",
        "## 4. 被试层面稳定性",
        "",
        "这里汇总 `完整文本 + 句子平均眼动` 相对完整文本表征的 held-out subject 分布。",
        "",
        markdown_table(stab_summary),
        "",
        "## 5. 解释",
        "",
        "- 如果 `pop_eye_over_full_text` 在 language ROI 中为负且 CI 不跨 0，说明句子平均眼动在完整文本表征之上仍有增量。",
        "- 如果 `pop_eye_over_controls_surprisal` 也稳定为负，说明效果不是简单由长度或 surprisal 解释。",
        "- 如果 all-MD 弱于 language ROI，支持语言网络相对特异性。",
        "",
        "## 6. 输出文件",
        "",
    ]
    for label, path in output_paths.items():
        lines.append(f"- {label}: `{path.as_posix()}`")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_plot(contrasts: pd.DataFrame, fig_path: Path) -> None:
    sub = contrasts[
        contrasts["split_scheme"].eq("leave_subject_out")
        & contrasts["target_set"].eq("right_temporal_language")
        & contrasts["contrast"].isin(
            [
                "pop_eye_over_controls",
                "pop_eye_over_controls_surprisal",
                "pop_eye_over_hidden",
                "pop_eye_over_full_text",
            ]
        )
    ].copy()
    if sub.empty:
        return
    order = [
        "pop_eye_over_controls",
        "pop_eye_over_controls_surprisal",
        "pop_eye_over_hidden",
        "pop_eye_over_full_text",
    ]
    sub["order"] = sub["contrast"].map({name: idx for idx, name in enumerate(order)})
    sub = sub.sort_values("order")
    labels = ["+eye over\ncontrols", "+eye over\nctrl+surp", "+eye over\nhidden", "+eye over\nfull text"]
    means = sub["mean_delta_mse"].to_numpy(dtype=np.float64)
    low = sub["ci_low_delta_mse"].to_numpy(dtype=np.float64)
    high = sub["ci_high_delta_mse"].to_numpy(dtype=np.float64)
    yerr = np.vstack([means - low, high - means])
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=160)
    ax.bar(np.arange(len(sub)), means, color=["#4C78A8", "#59A14F", "#F28E2B", "#E15759"], width=0.68)
    ax.errorbar(np.arange(len(sub)), means, yerr=yerr, fmt="none", color="black", capsize=4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(sub)), labels)
    ax.set_ylabel("Delta MSE")
    ax.set_title("Right temporal language ROI")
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
    contrasts = build_direct_contrasts(metrics, args)
    stability = build_subject_stability(metrics)

    metrics_path = tables_dir / "incremental_controls_metrics.csv"
    delta_path = tables_dir / "incremental_controls_delta.csv"
    bootstrap_path = tables_dir / "incremental_controls_bootstrap_ci.csv"
    contrasts_path = tables_dir / "incremental_controls_direct_contrasts.csv"
    stability_path = tables_dir / "incremental_controls_subject_stability.csv"
    report_path = reports_dir / "incremental_controls.md"
    fig_path = figures_dir / "incremental_controls_right_temporal.png"

    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    delta.to_csv(delta_path, index=False, encoding="utf-8-sig")
    bootstrap.to_csv(bootstrap_path, index=False, encoding="utf-8-sig")
    contrasts.to_csv(contrasts_path, index=False, encoding="utf-8-sig")
    stability.to_csv(stability_path, index=False, encoding="utf-8-sig")
    write_plot(contrasts, fig_path)
    write_report(
        report_path,
        bootstrap,
        contrasts,
        stability,
        config,
        {
            "metrics": metrics_path,
            "delta": delta_path,
            "bootstrap": bootstrap_path,
            "direct_contrasts": contrasts_path,
            "subject_stability": stability_path,
            "figure": fig_path,
        },
    )
    print(f"metrics rows: {len(metrics)}")
    print(f"contrast rows: {len(contrasts)}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
