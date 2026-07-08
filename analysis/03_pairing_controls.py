from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _00_encoding_core import (
    BASELINE_CONDITION,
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
class PairingCondition:
    name: str
    label_zh: str
    feature_cols: list[str]
    feature_kind: str = "static"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Population sentence-eye pairing controls.")
    parser.add_argument("--data", default="data/processed/joint_supervision_sentence_subject_table.csv")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--splits", nargs="+", default=["leave_subject_out"])
    parser.add_argument("--shuffle-repeats", type=int, default=100)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--random-seed", type=int, default=20260701)
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--include-eye-only-controls", action="store_true")
    return parser.parse_args()


def make_alphas() -> np.ndarray:
    return np.logspace(-2, 4, 13)


def pop_cols(prefix: str) -> list[str]:
    return [f"{prefix}_{col}" for col in RAW_EYE_COLS]


def conditions(df: pd.DataFrame, include_eye_only_controls: bool) -> list[PairingCondition]:
    txt = text_cols(df)
    out = [
        PairingCondition(BASELINE_CONDITION, "纯文本 frozen LLM", txt),
        PairingCondition("Q1_text_plus_true_sentence_eye", "文本 + 正确句子平均眼动", txt + pop_cols("true_pop"), "true_pop"),
        PairingCondition("Q2_text_plus_wrong_sentence_eye", "文本 + 错误配对句子平均眼动", txt + pop_cols("wrong_pop"), "wrong_pop"),
    ]
    if include_eye_only_controls:
        out.extend(
            [
                PairingCondition("Q3_true_sentence_eye_only", "仅正确句子平均眼动", pop_cols("true_pop"), "true_pop"),
                PairingCondition("Q4_wrong_sentence_eye_only", "仅错误配对句子平均眼动", pop_cols("wrong_pop"), "wrong_pop"),
            ]
        )
    return out


def add_true_population_eye(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_out = train_df.copy()
    test_out = test_df.copy()
    global_mean = train_df[RAW_EYE_COLS].apply(pd.to_numeric, errors="coerce").mean(axis=0)
    sentence_mean = (
        train_df.groupby("sentence_id", sort=False)[RAW_EYE_COLS]
        .mean(numeric_only=True)
        .reset_index()
        .rename(columns={col: f"true_pop_{col}" for col in RAW_EYE_COLS})
    )
    train_out = train_out.merge(sentence_mean, on="sentence_id", how="left")
    test_out = test_out.merge(sentence_mean, on="sentence_id", how="left")
    for col in RAW_EYE_COLS:
        out_col = f"true_pop_{col}"
        train_out[out_col] = train_out[out_col].fillna(float(global_mean[col]))
        test_out[out_col] = test_out[out_col].fillna(float(global_mean[col]))
    return train_out, test_out, sentence_mean


def shuffled_sentence_mean(sentence_mean: pd.DataFrame, repeat_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(repeat_seed)
    out = sentence_mean.copy()
    values = out[[f"true_pop_{col}" for col in RAW_EYE_COLS]].to_numpy(dtype=np.float64)
    if len(out) > 1:
        perm = rng.permutation(len(out))
        # Avoid fixed points when possible so the control is genuinely wrong-paired.
        if len(out) > 2:
            attempts = 0
            while np.any(perm == np.arange(len(out))) and attempts < 100:
                perm = rng.permutation(len(out))
                attempts += 1
        values = values[perm]
    wrong_cols = [f"wrong_pop_{col}" for col in RAW_EYE_COLS]
    wrong = pd.DataFrame(values, columns=wrong_cols)
    wrong.insert(0, "sentence_id", out["sentence_id"].to_numpy())
    return wrong


def add_wrong_population_eye(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sentence_mean: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    wrong_map = shuffled_sentence_mean(sentence_mean, seed)
    train_out = train_df.copy().merge(wrong_map, on="sentence_id", how="left")
    test_out = test_df.copy().merge(wrong_map, on="sentence_id", how="left")
    global_wrong = wrong_map[[f"wrong_pop_{col}" for col in RAW_EYE_COLS]].mean(axis=0)
    for col in RAW_EYE_COLS:
        out_col = f"wrong_pop_{col}"
        train_out[out_col] = train_out[out_col].fillna(float(global_wrong[out_col]))
        test_out[out_col] = test_out[out_col].fillna(float(global_wrong[out_col]))
    return train_out, test_out


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(args.data).reset_index(drop=True)
    validate_columns(df, ["subject_id", "sentence_id"] + RAW_EYE_COLS, "input data")
    targets = target_cols(df)
    conds = conditions(df, args.include_eye_only_controls)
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
            true_train, true_test, sentence_mean = add_true_population_eye(train_df, test_df)
            for condition in conds:
                if condition.feature_kind == "static":
                    pred = fit_predict_multi(train_df, test_df, condition.feature_cols, targets, alphas)
                    rows.extend(
                        metric_rows(
                            test_df,
                            pred,
                            targets,
                            split_scheme,
                            fold_id,
                            heldout,
                            condition,  # type: ignore[arg-type]
                            shuffle_repeat=-1,
                        )
                    )
                    continue
                if condition.feature_kind == "true_pop":
                    pred = fit_predict_multi(true_train, true_test, condition.feature_cols, targets, alphas)
                    rows.extend(
                        metric_rows(
                            true_test,
                            pred,
                            targets,
                            split_scheme,
                            fold_id,
                            heldout,
                            condition,  # type: ignore[arg-type]
                            shuffle_repeat=-1,
                        )
                    )
                    continue
                if condition.feature_kind == "wrong_pop":
                    for repeat in range(args.shuffle_repeats):
                        seed = args.random_seed + fold_id * 10000 + repeat
                        wrong_train, wrong_test = add_wrong_population_eye(train_df, test_df, sentence_mean, seed)
                        pred = fit_predict_multi(wrong_train, wrong_test, condition.feature_cols, targets, alphas)
                        rows.extend(
                            metric_rows(
                                wrong_test,
                                pred,
                                targets,
                                split_scheme,
                                fold_id,
                                heldout,
                                condition,  # type: ignore[arg-type]
                                shuffle_repeat=repeat,
                            )
                        )
                    continue
                raise ValueError(f"unknown feature_kind: {condition.feature_kind}")
    config = {
        "data_path": args.data,
        "n_rows": len(df),
        "n_targets": len(targets),
        "splits": ",".join(args.splits),
        "shuffle_repeats": args.shuffle_repeats,
        "bootstrap_samples": args.bootstrap_samples,
        "include_eye_only_controls": args.include_eye_only_controls,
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


def target_sets(targets: list[str]) -> dict[str, list[str]]:
    language = [target for target in targets if target.startswith("roi_language_")]
    md = [target for target in targets if target.startswith("roi_md_")]
    return {
        "right_temporal_language": [
            target
            for target in [
                "roi_language_rh_anttemp_mean__subject_mad_z",
                "roi_language_rh_posttemp_mean__subject_mad_z",
            ]
            if target in targets
        ],
        "all_language": language,
        "all_md": md,
    }


def build_true_vs_wrong_contrast(metrics: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    true = metrics[metrics["condition"].eq("Q1_text_plus_true_sentence_eye")].copy()
    wrong = metrics[metrics["condition"].eq("Q2_text_plus_wrong_sentence_eye")].copy()
    wrong_avg = (
        wrong.groupby(["split_scheme", "heldout", "target"], as_index=False)
        .agg(
            wrong_mse=("mse", "mean"),
            wrong_pearson=("pearson", "mean"),
        )
        .reset_index(drop=True)
    )
    true_avg = (
        true.groupby(["split_scheme", "heldout", "target"], as_index=False)
        .agg(
            true_mse=("mse", "mean"),
            true_pearson=("pearson", "mean"),
        )
        .reset_index(drop=True)
    )
    merged = true_avg.merge(wrong_avg, on=["split_scheme", "heldout", "target"], how="inner")
    merged["delta_mse_true_minus_wrong"] = merged["true_mse"] - merged["wrong_mse"]
    merged["delta_pearson_true_minus_wrong"] = merged["true_pearson"] - merged["wrong_pearson"]

    sets = target_sets(sorted(metrics["target"].unique()))
    rows: list[dict[str, object]] = []
    for split_scheme in sorted(merged["split_scheme"].unique()):
        split = merged[merged["split_scheme"].eq(split_scheme)]
        for target_set, members in sets.items():
            if not members:
                continue
            sub = split[split["target"].isin(members)]
            unit = (
                sub.groupby("heldout", as_index=False)
                .agg(
                    delta_mse=("delta_mse_true_minus_wrong", "mean"),
                    delta_pearson=("delta_pearson_true_minus_wrong", "mean"),
                )
                .reset_index(drop=True)
            )
            mse_values = unit["delta_mse"].to_numpy(dtype=np.float64)
            pearson_values = unit["delta_pearson"].to_numpy(dtype=np.float64)
            ci_low, ci_high = bootstrap_ci(mse_values, args.bootstrap_samples, args.random_seed + len(rows) * 19)
            p_low, p_high = bootstrap_ci(
                pearson_values,
                args.bootstrap_samples,
                args.random_seed + len(rows) * 19 + 7,
            )
            rows.append(
                {
                    "split_scheme": split_scheme,
                    "contrast": "true_sentence_eye_vs_wrong_sentence_eye",
                    "target_set": target_set,
                    "n_units": int(len(unit)),
                    "mean_delta_mse_true_minus_wrong": float(np.nanmean(mse_values)),
                    "ci_low_delta_mse": ci_low,
                    "ci_high_delta_mse": ci_high,
                    "improved_fraction_mse": float(np.nanmean(mse_values < 0)),
                    "mean_delta_pearson_true_minus_wrong": float(np.nanmean(pearson_values)),
                    "ci_low_delta_pearson": p_low,
                    "ci_high_delta_pearson": p_high,
                    "improved_fraction_pearson": float(np.nanmean(pearson_values > 0)),
                }
            )
    return pd.DataFrame(rows)


def write_report(
    report_path: Path,
    bootstrap: pd.DataFrame,
    contrast: pd.DataFrame,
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
            "improved_unit_fraction_mse",
            "mean_delta_pearson_vs_text_only",
            "ci_low_delta_pearson",
            "ci_high_delta_pearson",
        ]
    ].sort_values(["target_set", "mean_delta_mse_vs_text_only"])
    lines = [
        "# Population sentence-eye pairing controls",
        "",
        "本实验检验训练折句子平均眼动的真实 sentence-eye 配对是否必要。",
        "",
        "## 1. 配置",
        "",
        markdown_table(pd.DataFrame([config]).T.reset_index().rename(columns={"index": "item", 0: "value"})),
        "",
        "## 2. LOSO 结果",
        "",
        markdown_table(primary),
        "",
        "## 3. 正确配对 vs 错误配对直接比较",
        "",
        "负的 `delta_mse_true_minus_wrong` 表示正确句子平均眼动优于错误配对眼动。",
        "",
        markdown_table(contrast),
        "",
        "## 4. 解释",
        "",
        "- `Q1_text_plus_true_sentence_eye` 是正确句子平均眼动配对。",
        "- `Q2_text_plus_wrong_sentence_eye` 将训练折句子平均眼动随机配给错误句子。",
        "- 如果 Q1 明显优于 Q2，说明不是任意句子级眼动统计都能产生脑编码增益，真实句子-眼动配对是必要的。",
        "",
        "## 5. 输出文件",
        "",
    ]
    for label, path in output_paths.items():
        lines.append(f"- {label}: `{path.as_posix()}`")
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_plot(bootstrap: pd.DataFrame, fig_path: Path) -> None:
    sub = bootstrap[
        bootstrap["split_scheme"].eq("leave_subject_out")
        & bootstrap["target_set"].eq("right_temporal_language")
        & bootstrap["condition"].isin(["Q1_text_plus_true_sentence_eye", "Q2_text_plus_wrong_sentence_eye"])
    ].copy()
    if sub.empty:
        return
    sub = sub.sort_values("condition")
    labels = ["true pairing" if c == "Q1_text_plus_true_sentence_eye" else "wrong pairing" for c in sub["condition"]]
    means = sub["mean_delta_mse_vs_text_only"].to_numpy(dtype=np.float64)
    low = sub["ci_low_delta_mse"].to_numpy(dtype=np.float64)
    high = sub["ci_high_delta_mse"].to_numpy(dtype=np.float64)
    yerr = np.vstack([means - low, high - means])
    fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=160)
    ax.bar(np.arange(len(sub)), means, color=["#4C78A8", "#E15759"], width=0.65)
    ax.errorbar(np.arange(len(sub)), means, yerr=yerr, fmt="none", color="black", capsize=4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(sub)), labels)
    ax.set_ylabel("Delta MSE vs text-only")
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
    roi = build_roi_specificity(delta)
    contrast = build_true_vs_wrong_contrast(metrics, args)

    metrics_path = tables_dir / "pairing_controls_metrics.csv"
    delta_path = tables_dir / "pairing_controls_delta.csv"
    bootstrap_path = tables_dir / "pairing_controls_bootstrap_ci.csv"
    contrast_path = tables_dir / "pairing_controls_true_vs_wrong.csv"
    roi_path = tables_dir / "pairing_controls_roi_specificity.csv"
    report_path = reports_dir / "pairing_controls.md"
    fig_path = figures_dir / "pairing_controls_right_temporal.png"

    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    delta.to_csv(delta_path, index=False, encoding="utf-8-sig")
    bootstrap.to_csv(bootstrap_path, index=False, encoding="utf-8-sig")
    contrast.to_csv(contrast_path, index=False, encoding="utf-8-sig")
    roi.to_csv(roi_path, index=False, encoding="utf-8-sig")
    write_plot(bootstrap, fig_path)
    write_report(
        report_path,
        bootstrap,
        contrast,
        config,
        {
            "metrics": metrics_path,
            "delta": delta_path,
            "bootstrap": bootstrap_path,
            "true_vs_wrong": contrast_path,
            "roi_specificity": roi_path,
            "figure": fig_path,
        },
    )
    print(f"metrics rows: {len(metrics)}")
    print(f"bootstrap rows: {len(bootstrap)}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
