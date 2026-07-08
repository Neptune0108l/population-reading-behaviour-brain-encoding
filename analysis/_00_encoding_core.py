from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RAW_EYE_COLS = [
    "eye_fixation_count_sum",
    "eye_total_reading_time_sum",
    "eye_log_total_reading_time_sum",
    "eye_mean_fix_duration_mean",
    "eye_regression_rate",
]

CONTROL_COLS = [
    "glm_n_observed_words",
    "glm_max_word_position",
    "glm_word_length_mean",
]

SURPRISAL_COLS = [
    "glm_surprisal_sum",
    "glm_surprisal_mean",
]

RIGHT_TEMPORAL_LANGUAGE_ROIS = [
    "roi_language_rh_anttemp_mean__subject_mad_z",
    "roi_language_rh_posttemp_mean__subject_mad_z",
]

PRIMARY_LANGUAGE_ROIS = [
    "roi_language_rh_mfg_mean__subject_mad_z",
    "roi_language_rh_anttemp_mean__subject_mad_z",
    "roi_language_rh_posttemp_mean__subject_mad_z",
    "roi_language_lh_anttemp_mean__subject_mad_z",
    "roi_language_rh_ifg_mean__subject_mad_z",
]

BASELINE_CONDITION = "C2_text_only_llm"


@dataclass(frozen=True)
class Condition:
    name: str
    label_zh: str
    feature_kind: str


CONDITIONS = [
    Condition("C0_controls", "低层文本控制", "static"),
    Condition("C1_text_surprisal", "文本 surprisal", "static"),
    Condition("C2_text_only_llm", "纯文本 frozen LLM", "static"),
    Condition("C3_measured_eye_only", "仅真实眼动", "static"),
    Condition("C3b_controls_plus_measured_eye", "低层文本 + 真实眼动", "static"),
    Condition("C4_text_plus_measured_eye", "文本 + 真实眼动", "static"),
    Condition("C5_text_plus_population_predicted_eye", "文本 + population-predicted eye", "predicted_eye"),
    Condition("C6_text_plus_shuffled_eye", "文本 + 打乱眼动", "shuffled_eye"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ROI-level text-eye brain encoding with measured, predicted and shuffled eye inputs."
    )
    parser.add_argument("--data", default="data/processed/joint_supervision_sentence_subject_table.csv")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--splits", nargs="+", default=["leave_subject_out", "leave_sentence_out"])
    parser.add_argument("--shuffle-repeats", type=int, default=20)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--random-seed", type=int, default=20260628)
    parser.add_argument("--max-folds", type=int, default=0, help="0 means all folds. Useful for smoke tests.")
    parser.add_argument("--ridge-alphas", nargs="+", type=float, default=[])
    return parser.parse_args()


def as_float_array(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)


def hidden_cols(df: pd.DataFrame) -> list[str]:
    return sorted([col for col in df.columns if col.startswith("glm_hidden_pca_")])


def text_cols(df: pd.DataFrame) -> list[str]:
    cols = CONTROL_COLS + SURPRISAL_COLS + ["glm_hidden_norm_mean"] + hidden_cols(df)
    return [col for col in cols if col in df.columns]


def validate_columns(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def target_cols(df: pd.DataFrame) -> list[str]:
    language = [col for col in df.columns if col.startswith("roi_language_") and col.endswith("__subject_mad_z")]
    md = [col for col in df.columns if col.startswith("roi_md_") and col.endswith("__subject_mad_z")]
    return sorted(language) + sorted(md)


def target_network(target: str) -> str:
    if target.startswith("roi_language_"):
        return "language"
    if target.startswith("roi_md_"):
        return "md"
    return "other"


def target_short(target: str) -> str:
    short = target
    short = short.replace("roi_language_", "lang_")
    short = short.replace("roi_md_", "md_")
    short = short.replace("_mean__subject_mad_z", "")
    return short


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    txt = text_cols(df)
    pred_cols = [f"pred_{col}" for col in RAW_EYE_COLS]
    shuf_cols = [f"shuf_{col}" for col in RAW_EYE_COLS]
    return {
        "C0_controls": CONTROL_COLS,
        "C1_text_surprisal": CONTROL_COLS + SURPRISAL_COLS,
        "C2_text_only_llm": txt,
        "C3_measured_eye_only": RAW_EYE_COLS,
        "C3b_controls_plus_measured_eye": CONTROL_COLS + RAW_EYE_COLS,
        "C4_text_plus_measured_eye": txt + RAW_EYE_COLS,
        "C5_text_plus_population_predicted_eye": txt + pred_cols,
        "C6_text_plus_shuffled_eye": txt + shuf_cols,
    }


def make_alphas(args: argparse.Namespace) -> np.ndarray:
    if args.ridge_alphas:
        return np.asarray(args.ridge_alphas, dtype=np.float64)
    return np.logspace(-2, 4, 13)


def finite_target_mask(y: np.ndarray) -> np.ndarray:
    return np.isfinite(y).all(axis=1)


def fit_predict_multi(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_columns: list[str],
    alphas: np.ndarray,
) -> np.ndarray:
    x_train = as_float_array(train_df, feature_cols)
    y_train = as_float_array(train_df, target_columns)
    x_test = as_float_array(test_df, feature_cols)
    train_mask = finite_target_mask(y_train)
    if train_mask.sum() < 2:
        fallback = np.nanmean(y_train, axis=0)
        fallback = np.where(np.isfinite(fallback), fallback, 0.0)
        return np.repeat(fallback.reshape(1, -1), len(test_df), axis=0)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RidgeCV(alphas=alphas),
    )
    model.fit(x_train[train_mask], y_train[train_mask])
    pred = model.predict(x_test)
    return np.asarray(pred, dtype=np.float64)


def safe_corr(y_true: np.ndarray, y_pred: np.ndarray, kind: str) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y = y_true[mask]
    pred = y_pred[mask]
    if len(y) < 3 or np.nanstd(y) <= 1e-12 or np.nanstd(pred) <= 1e-12:
        return float("nan")
    if kind == "pearson":
        return float(np.corrcoef(y, pred)[0, 1])
    return float(spearmanr(y, pred).statistic)


def evaluate_vector(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y = y_true[mask]
    pred = y_pred[mask]
    if len(y) == 0:
        return {
            "mse": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "pearson": float("nan"),
            "spearman": float("nan"),
            "r2": float("nan"),
            "n_valid": 0,
        }
    mse = float(mean_squared_error(y, pred))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y, pred)),
        "pearson": safe_corr(y, pred, "pearson"),
        "spearman": safe_corr(y, pred, "spearman"),
        "r2": float(r2_score(y, pred)) if len(y) >= 2 else float("nan"),
        "n_valid": int(len(y)),
    }


def metric_rows(
    test_df: pd.DataFrame,
    pred: np.ndarray,
    target_columns: list[str],
    split_scheme: str,
    fold_id: int,
    heldout: str,
    condition: Condition,
    shuffle_repeat: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    y = as_float_array(test_df, target_columns)
    for target_idx, target in enumerate(target_columns):
        metrics = evaluate_vector(y[:, target_idx], pred[:, target_idx])
        rows.append(
            {
                "split_scheme": split_scheme,
                "fold_id": fold_id,
                "heldout": heldout,
                "condition": condition.name,
                "condition_label_zh": condition.label_zh,
                "shuffle_repeat": shuffle_repeat,
                "target": target,
                "target_short": target_short(target),
                "network": target_network(target),
                **metrics,
            }
        )
    return rows


def make_subject_shuffle(df: pd.DataFrame, eye_cols: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shuffled = pd.DataFrame(index=df.index)
    for col in eye_cols:
        shuffled[f"shuf_{col}"] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    for _, group in df.groupby("subject_id", sort=False):
        idx = group.index.to_numpy()
        if len(idx) <= 1:
            continue
        permuted_idx = idx[rng.permutation(len(idx))]
        for col in eye_cols:
            shuffled.loc[idx, f"shuf_{col}"] = pd.to_numeric(df.loc[permuted_idx, col], errors="coerce").to_numpy(
                dtype=np.float64
            )
    return shuffled


def predict_eye_oof_for_outer_train(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_feature_cols: list[str],
    eye_cols: list[str],
    inner_group_col: str,
    alphas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pred_train = np.full((len(train_df), len(eye_cols)), np.nan, dtype=np.float64)
    groups = train_df[inner_group_col].astype(str).to_numpy()
    unique_groups = sorted(pd.unique(groups))
    for group in unique_groups:
        inner_train = train_df.loc[groups != group].copy()
        inner_test = train_df.loc[groups == group].copy()
        if inner_train.empty or inner_test.empty:
            continue
        pred = fit_predict_multi(inner_train, inner_test, text_feature_cols, eye_cols, alphas)
        pred_train[np.where(groups == group)[0], :] = pred
    missing_rows = ~np.isfinite(pred_train).all(axis=1)
    pred_test = fit_predict_multi(train_df, test_df, text_feature_cols, eye_cols, alphas)
    if missing_rows.any():
        pred_train_all = fit_predict_multi(train_df, train_df, text_feature_cols, eye_cols, alphas)
        pred_train[missing_rows, :] = pred_train_all[missing_rows, :]
    return pred_train, pred_test


def add_array_columns(df: pd.DataFrame, cols: list[str], values: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    for idx, col in enumerate(cols):
        out[col] = values[:, idx]
    return out


def split_specs(requested: list[str]) -> list[tuple[str, str]]:
    mapping = {
        "leave_subject_out": "subject_id",
        "leave_sentence_out": "sentence_id",
    }
    specs: list[tuple[str, str]] = []
    for split in requested:
        if split not in mapping:
            raise ValueError(f"Unsupported split: {split}")
        specs.append((split, mapping[split]))
    return specs


def run_encoding(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, object]]:
    data_path = Path(args.data)
    df = pd.read_csv(data_path)
    df = df.reset_index(drop=True)

    validate_columns(df, ["subject_id", "sentence_id"] + CONTROL_COLS + RAW_EYE_COLS, "input data")
    targets = target_cols(df)
    if not targets:
        raise ValueError("No ROI target columns found.")
    validate_columns(df, targets, "brain targets")

    fsets = feature_sets(df)
    txt_cols = fsets[BASELINE_CONDITION]
    alphas = make_alphas(args)
    shuffle_tables = [
        make_subject_shuffle(df, RAW_EYE_COLS, args.random_seed + 1000 + repeat)
        for repeat in range(max(args.shuffle_repeats, 1))
    ]

    pred_eye_cols = [f"pred_{col}" for col in RAW_EYE_COLS]
    shuffled_eye_cols = [f"shuf_{col}" for col in RAW_EYE_COLS]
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
            if train_df.empty or test_df.empty:
                continue

            for condition in CONDITIONS:
                if condition.feature_kind == "predicted_eye":
                    pred_train_eye, pred_test_eye = predict_eye_oof_for_outer_train(
                        train_df,
                        test_df,
                        txt_cols,
                        RAW_EYE_COLS,
                        group_col,
                        alphas,
                    )
                    train_aug = add_array_columns(train_df, pred_eye_cols, pred_train_eye)
                    test_aug = add_array_columns(test_df, pred_eye_cols, pred_test_eye)
                    pred = fit_predict_multi(train_aug, test_aug, fsets[condition.name], targets, alphas)
                    rows.extend(
                        metric_rows(
                            test_aug,
                            pred,
                            targets,
                            split_scheme,
                            fold_id,
                            heldout,
                            condition,
                            shuffle_repeat=-1,
                        )
                    )
                    continue

                if condition.feature_kind == "shuffled_eye":
                    for repeat, shuffled_all in enumerate(shuffle_tables):
                        train_aug = train_df.copy()
                        test_aug = test_df.copy()
                        shuffled_train = shuffled_all.loc[train_idx, shuffled_eye_cols].reset_index(drop=True)
                        shuffled_test = shuffled_all.loc[test_idx, shuffled_eye_cols].reset_index(drop=True)
                        for col in shuffled_eye_cols:
                            train_aug[col] = shuffled_train[col].to_numpy(dtype=np.float64)
                            test_aug[col] = shuffled_test[col].to_numpy(dtype=np.float64)
                        pred = fit_predict_multi(train_aug, test_aug, fsets[condition.name], targets, alphas)
                        rows.extend(
                            metric_rows(
                                test_aug,
                                pred,
                                targets,
                                split_scheme,
                                fold_id,
                                heldout,
                                condition,
                                shuffle_repeat=repeat,
                            )
                        )
                    continue

                pred = fit_predict_multi(train_df, test_df, fsets[condition.name], targets, alphas)
                rows.extend(
                    metric_rows(
                        test_df,
                        pred,
                        targets,
                        split_scheme,
                        fold_id,
                        heldout,
                        condition,
                        shuffle_repeat=-1,
                    )
                )

    config = {
        "data_path": str(data_path),
        "n_rows": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "n_sentences": int(df["sentence_id"].nunique()),
        "n_targets": int(len(targets)),
        "n_language_targets": int(sum(target_network(t) == "language" for t in targets)),
        "n_md_targets": int(sum(target_network(t) == "md" for t in targets)),
        "shuffle_repeats": int(args.shuffle_repeats),
        "bootstrap_samples": int(args.bootstrap_samples),
        "random_seed": int(args.random_seed),
        "splits": ",".join(args.splits),
        "ridge_alphas": ",".join(f"{a:g}" for a in alphas),
        "text_feature_count": int(len(txt_cols)),
    }
    return pd.DataFrame(rows), config


def build_delta(metrics: pd.DataFrame) -> pd.DataFrame:
    base = metrics[metrics["condition"].eq(BASELINE_CONDITION)].copy()
    base = base[
        [
            "split_scheme",
            "fold_id",
            "heldout",
            "target",
            "mse",
            "rmse",
            "mae",
            "pearson",
            "spearman",
            "r2",
        ]
    ].rename(
        columns={
            "mse": "baseline_mse",
            "rmse": "baseline_rmse",
            "mae": "baseline_mae",
            "pearson": "baseline_pearson",
            "spearman": "baseline_spearman",
            "r2": "baseline_r2",
        }
    )
    comp = metrics[~metrics["condition"].eq(BASELINE_CONDITION)].copy()
    delta = comp.merge(base, on=["split_scheme", "fold_id", "heldout", "target"], how="left")
    for metric in ["mse", "rmse", "mae", "pearson", "spearman", "r2"]:
        delta[f"delta_{metric}_vs_text_only"] = delta[metric] - delta[f"baseline_{metric}"]
    return delta


def target_set_members(targets: list[str]) -> dict[str, list[str]]:
    language = [t for t in targets if target_network(t) == "language"]
    md = [t for t in targets if target_network(t) == "md"]
    return {
        "right_temporal_language": [t for t in RIGHT_TEMPORAL_LANGUAGE_ROIS if t in targets],
        "primary_language": [t for t in PRIMARY_LANGUAGE_ROIS if t in targets],
        "all_language": language,
        "all_md": md,
    }


def bootstrap_ci(values: np.ndarray, n_samples: int, seed: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_samples, dtype=np.float64)
    for i in range(n_samples):
        sample = rng.choice(values, size=len(values), replace=True)
        means[i] = np.nanmean(sample)
    return float(np.nanpercentile(means, 2.5)), float(np.nanpercentile(means, 97.5))


def safe_wilcoxon(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if len(values) == 0 or np.allclose(values, 0.0):
        return float("nan")
    try:
        return float(wilcoxon(values).pvalue)
    except ValueError:
        return float("nan")


def build_bootstrap(delta: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    targets = sorted(delta["target"].unique())
    sets = target_set_members(targets)
    rows: list[dict[str, object]] = []
    for split_scheme in sorted(delta["split_scheme"].unique()):
        split_df = delta[delta["split_scheme"].eq(split_scheme)]
        for condition in sorted(split_df["condition"].unique()):
            cond_df = split_df[split_df["condition"].eq(condition)]
            label = str(cond_df["condition_label_zh"].dropna().iloc[0]) if not cond_df.empty else condition
            for target_set, members in sets.items():
                if not members:
                    continue
                sub = cond_df[cond_df["target"].isin(members)].copy()
                if sub.empty:
                    continue
                unit = (
                    sub.groupby("heldout", as_index=False)
                    .agg(
                        delta_mse=("delta_mse_vs_text_only", "mean"),
                        delta_pearson=("delta_pearson_vs_text_only", "mean"),
                        n_rows=("target", "size"),
                    )
                    .reset_index(drop=True)
                )
                values_mse = unit["delta_mse"].to_numpy(dtype=np.float64)
                values_pearson = unit["delta_pearson"].to_numpy(dtype=np.float64)
                ci_low, ci_high = bootstrap_ci(
                    values_mse,
                    args.bootstrap_samples,
                    args.random_seed + len(rows) * 13 + 1,
                )
                p_value = safe_wilcoxon(values_mse)
                pearson_ci_low, pearson_ci_high = bootstrap_ci(
                    values_pearson,
                    args.bootstrap_samples,
                    args.random_seed + len(rows) * 13 + 7,
                )
                rows.append(
                    {
                        "split_scheme": split_scheme,
                        "condition": condition,
                        "condition_label_zh": label,
                        "target_set": target_set,
                        "n_units": int(len(unit)),
                        "n_rows": int(len(sub)),
                        "mean_delta_mse_vs_text_only": float(np.nanmean(values_mse)),
                        "ci_low_delta_mse": ci_low,
                        "ci_high_delta_mse": ci_high,
                        "wilcoxon_p_delta_mse": p_value,
                        "improved_unit_fraction_mse": float(np.nanmean(values_mse < 0)),
                        "mean_delta_pearson_vs_text_only": float(np.nanmean(values_pearson)),
                        "ci_low_delta_pearson": pearson_ci_low,
                        "ci_high_delta_pearson": pearson_ci_high,
                        "improved_unit_fraction_pearson": float(np.nanmean(values_pearson > 0)),
                    }
                )
    return pd.DataFrame(rows)


def build_aggregate(metrics: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["split_scheme", "condition", "condition_label_zh", "network", "target"]
    return (
        metrics.groupby(group_cols, as_index=False)
        .agg(
            n_rows=("mse", "size"),
            mean_mse=("mse", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_mae=("mae", "mean"),
            mean_pearson=("pearson", "mean"),
            mean_spearman=("spearman", "mean"),
            mean_r2=("r2", "mean"),
        )
        .sort_values(["split_scheme", "condition", "network", "target"])
    )


def build_roi_specificity(delta: pd.DataFrame) -> pd.DataFrame:
    return (
        delta.groupby(["split_scheme", "condition", "condition_label_zh", "network", "target", "target_short"], as_index=False)
        .agg(
            n_rows=("delta_mse_vs_text_only", "size"),
            mean_delta_mse=("delta_mse_vs_text_only", "mean"),
            mean_delta_pearson=("delta_pearson_vs_text_only", "mean"),
            improved_fraction_mse=("delta_mse_vs_text_only", lambda s: float(np.nanmean(np.asarray(s) < 0))),
            improved_fraction_pearson=(
                "delta_pearson_vs_text_only",
                lambda s: float(np.nanmean(np.asarray(s) > 0)),
            ),
        )
        .sort_values(["split_scheme", "condition", "network", "mean_delta_mse"])
    )


def markdown_table(df: pd.DataFrame, float_digits: int = 4) -> str:
    if df.empty:
        return "_无可用结果_"
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.{float_digits}f}")
    return out.to_markdown(index=False)


def write_report(
    report_path: Path,
    config: dict[str, object],
    bootstrap: pd.DataFrame,
    output_paths: dict[str, Path],
) -> None:
    primary = bootstrap[
        bootstrap["split_scheme"].eq("leave_subject_out")
        & bootstrap["target_set"].isin(["right_temporal_language", "primary_language", "all_language", "all_md"])
        & bootstrap["condition"].isin(
            [
                "C4_text_plus_measured_eye",
                "C5_text_plus_population_predicted_eye",
                "C6_text_plus_shuffled_eye",
            ]
        )
    ].copy()
    primary = primary[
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
    ].sort_values(["target_set", "condition"])

    right_temporal = primary[primary["target_set"].eq("right_temporal_language")]
    interpretation = []
    c4 = right_temporal[right_temporal["condition"].eq("C4_text_plus_measured_eye")]
    c6 = right_temporal[right_temporal["condition"].eq("C6_text_plus_shuffled_eye")]
    if not c4.empty:
        c4_mean = float(c4["mean_delta_mse_vs_text_only"].iloc[0])
        c4_hi = float(c4["ci_high_delta_mse"].iloc[0])
        if c4_mean < 0 and c4_hi < 0:
            interpretation.append("主结果方向较强：`text + 真实眼动` 在 right temporal language ROI 上优于 `text-only`，且 bootstrap CI 不跨 0。")
        elif c4_mean < 0:
            interpretation.append("主结果方向为正：`text + 真实眼动` 的 MSE 低于 `text-only`，但 bootstrap CI 仍需谨慎解释。")
        else:
            interpretation.append("主结果不支持眼动增量：`text + 真实眼动` 未能降低 right temporal language ROI 的 MSE。")
    if not c6.empty and not c4.empty:
        c6_mean = float(c6["mean_delta_mse_vs_text_only"].iloc[0])
        c4_mean = float(c4["mean_delta_mse_vs_text_only"].iloc[0])
        if c4_mean < 0 and c6_mean >= c4_mean:
            interpretation.append("打乱眼动对照没有比真实眼动更强；这有利于排除部分伪相关，但仍需查看 CI 和 per-ROI 结果。")
        elif c6_mean < c4_mean:
            interpretation.append("警惕：打乱眼动对照的改善不弱于真实眼动，说明可能存在非特异或统计噪声。")

    lines = [
        "# Text-eye ROI brain encoding diagnostic",
        "",
        "## 1. 实验配置",
        "",
        markdown_table(pd.DataFrame([config]).T.reset_index().rename(columns={"index": "item", 0: "value"})),
        "",
        "## 2. 主结果表",
        "",
        "下表报告相对 `C2_text_only_llm` 的增量。`delta_mse < 0` 表示优于纯文本 frozen LLM 基线，`delta_pearson > 0` 表示相关性提升。",
        "",
        markdown_table(primary),
        "",
        "## 3. 初步解释",
        "",
    ]
    if interpretation:
        lines.extend([f"- {item}" for item in interpretation])
    else:
        lines.append("- 暂无可解释的主结果，请检查输出表。")
    lines.extend(
        [
            "",
            "## 4. 输出文件",
            "",
        ]
    )
    for label, path in output_paths.items():
        lines.append(f"- {label}: `{path.as_posix()}`")
    lines.extend(
        [
            "",
            "## 5. 下一步",
            "",
            "1. 若 `C4_text_plus_measured_eye` 在 right temporal language ROI 上稳定优于 `C2_text_only_llm`，下一步加入 LoRA 表征消融。",
            "2. 若 `C5_text_plus_population_predicted_eye` 也有提升，进一步分析 text-to-eye-to-brain 路径。",
            "3. 若 `C6_text_plus_shuffled_eye` 接近或超过真实眼动，需要加强负对照和 per-subject/per-ROI 诊断。",
            "4. 若第一轮整体为负，保留为边界结果，并检查 ROI reliability、outlier subjects 和单眼动指标贡献。",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_primary_plot(bootstrap: pd.DataFrame, fig_path: Path) -> None:
    sub = bootstrap[
        bootstrap["split_scheme"].eq("leave_subject_out")
        & bootstrap["target_set"].eq("right_temporal_language")
        & bootstrap["condition"].isin(
            [
                "C4_text_plus_measured_eye",
                "C5_text_plus_population_predicted_eye",
                "C6_text_plus_shuffled_eye",
            ]
        )
    ].copy()
    if sub.empty:
        return
    order = [
        "C4_text_plus_measured_eye",
        "C5_text_plus_population_predicted_eye",
        "C6_text_plus_shuffled_eye",
    ]
    sub["order"] = sub["condition"].map({name: idx for idx, name in enumerate(order)})
    sub = sub.sort_values("order")
    means = sub["mean_delta_mse_vs_text_only"].to_numpy(dtype=np.float64)
    low = sub["ci_low_delta_mse"].to_numpy(dtype=np.float64)
    high = sub["ci_high_delta_mse"].to_numpy(dtype=np.float64)
    yerr = np.vstack([means - low, high - means])
    labels = ["measured eye", "predicted eye", "shuffled eye"]
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=160)
    ax.bar(np.arange(len(sub)), means, color=["#4C78A8", "#59A14F", "#E15759"], width=0.68)
    ax.errorbar(np.arange(len(sub)), means, yerr=yerr, fmt="none", color="black", capsize=4, linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(sub)), labels, rotation=20, ha="right")
    ax.set_ylabel("Delta MSE vs text-only")
    ax.set_title("Right temporal language ROI")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)


def append_plan_log(plan_path: Path, bootstrap: pd.DataFrame, report_path: Path) -> None:
    sub = bootstrap[
        bootstrap["split_scheme"].eq("leave_subject_out")
        & bootstrap["target_set"].eq("right_temporal_language")
        & bootstrap["condition"].isin(
            [
                "C4_text_plus_measured_eye",
                "C5_text_plus_population_predicted_eye",
                "C6_text_plus_shuffled_eye",
            ]
        )
    ][
        [
            "condition",
            "condition_label_zh",
            "mean_delta_mse_vs_text_only",
            "ci_low_delta_mse",
            "ci_high_delta_mse",
            "mean_delta_pearson_vs_text_only",
        ]
    ].copy()
    log = [
        "",
        "## 20. 2026-06-28 第一轮 ROI 编码实验记录",
        "",
        "已运行 frozen 文本表征下的 ROI 均值脑编码第一轮实验，包含真实眼动、population-predicted eye 和打乱眼动对照。",
        "",
        "主结果文件：",
        "",
        f"```text\n{report_path.as_posix()}\n```",
        "",
        "LOSO right temporal language ROI 主结果摘要：",
        "",
        markdown_table(sub),
        "",
    ]
    with plan_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(log))


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / "tables"
    reports_dir = output_dir / "reports"
    figures_dir = output_dir / "figures"
    for directory in [tables_dir, reports_dir, figures_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    metrics, config = run_encoding(args)
    delta = build_delta(metrics)
    aggregate = build_aggregate(metrics)
    bootstrap = build_bootstrap(delta, args)
    roi_specificity = build_roi_specificity(delta)

    metrics_path = tables_dir / "text_eye_encoding_metrics.csv"
    delta_path = tables_dir / "text_eye_encoding_delta.csv"
    aggregate_path = tables_dir / "text_eye_encoding_aggregate.csv"
    bootstrap_path = tables_dir / "text_eye_encoding_bootstrap_ci.csv"
    roi_path = tables_dir / "text_eye_encoding_roi_specificity.csv"
    report_path = reports_dir / "text_eye_encoding.md"
    fig_path = figures_dir / "text_eye_encoding_right_temporal_delta.png"

    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    delta.to_csv(delta_path, index=False, encoding="utf-8-sig")
    aggregate.to_csv(aggregate_path, index=False, encoding="utf-8-sig")
    bootstrap.to_csv(bootstrap_path, index=False, encoding="utf-8-sig")
    roi_specificity.to_csv(roi_path, index=False, encoding="utf-8-sig")
    write_primary_plot(bootstrap, fig_path)

    output_paths = {
        "metrics": metrics_path,
        "delta": delta_path,
        "aggregate": aggregate_path,
        "bootstrap": bootstrap_path,
        "roi_specificity": roi_path,
        "figure": fig_path,
    }
    write_report(report_path, config, bootstrap, output_paths)
    print(f"metrics rows: {len(metrics)}")
    print(f"delta rows: {len(delta)}")
    print(f"bootstrap rows: {len(bootstrap)}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
