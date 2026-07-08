from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, wilcoxon


ROOT = Path("results")
TABLES = ROOT / "tables"
REPORTS = ROOT / "reports"


POP_CONDITION = "P1_text_plus_population_sentence_eye"
CENTERED_CONDITION = "P4_text_plus_subject_centered_eye"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build population sentence-eye per-ROI and key-number tables.")
    parser.add_argument("--result-dir", default="results", help="Directory containing the tables/ subfolder.")
    return parser.parse_args()


def bootstrap_ci(values: np.ndarray, n_samples: int = 5000, seed: int = 20260630) -> tuple[float, float]:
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


def target_network(target: str) -> str:
    if target.startswith("roi_language_"):
        return "language"
    if target.startswith("roi_md_"):
        return "md"
    return "other"


def target_short(target: str) -> str:
    return (
        target.replace("roi_language_", "lang_")
        .replace("roi_md_", "md_")
        .replace("_mean__subject_mad_z", "")
    )


def build_per_roi_stats(delta: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    sub = delta[
        delta["split_scheme"].eq("leave_subject_out")
        & delta["condition"].isin([POP_CONDITION, CENTERED_CONDITION])
    ].copy()
    for condition in [POP_CONDITION, CENTERED_CONDITION]:
        cond = sub[sub["condition"].eq(condition)]
        for target in sorted(cond["target"].unique()):
            roi = cond[cond["target"].eq(target)]
            unit = roi.groupby("heldout", as_index=False).agg(
                delta_mse=("delta_mse_vs_text_only", "mean"),
                delta_pearson=("delta_pearson_vs_text_only", "mean"),
            )
            values = unit["delta_mse"].to_numpy(dtype=np.float64)
            pearson_values = unit["delta_pearson"].to_numpy(dtype=np.float64)
            ci_low, ci_high = bootstrap_ci(values, seed=20260630 + len(rows) * 17)
            p_ci_low, p_ci_high = bootstrap_ci(pearson_values, seed=20260630 + len(rows) * 17 + 9)
            rows.append(
                {
                    "condition": condition,
                    "condition_label_zh": str(cond["condition_label_zh"].iloc[0]),
                    "target": target,
                    "target_short": target_short(target),
                    "network": target_network(target),
                    "n_subjects": int(len(unit)),
                    "mean_delta_mse": float(np.nanmean(values)),
                    "ci_low_delta_mse": ci_low,
                    "ci_high_delta_mse": ci_high,
                    "wilcoxon_p_delta_mse": safe_wilcoxon(values),
                    "improved_subject_fraction_mse": float(np.nanmean(values < 0)),
                    "mean_delta_pearson": float(np.nanmean(pearson_values)),
                    "ci_low_delta_pearson": p_ci_low,
                    "ci_high_delta_pearson": p_ci_high,
                    "improved_subject_fraction_pearson": float(np.nanmean(pearson_values > 0)),
                }
            )
    out = pd.DataFrame(rows)
    for condition in out["condition"].unique():
        mask = out["condition"].eq(condition)
        pvals = out.loc[mask, "wilcoxon_p_delta_mse"].to_numpy(dtype=np.float64)
        finite = np.isfinite(pvals)
        qvals = np.full_like(pvals, np.nan, dtype=np.float64)
        if finite.any():
            qvals[finite] = false_discovery_control(pvals[finite], method="bh")
        out.loc[mask, "fdr_q_delta_mse"] = qvals
    return out.sort_values(["condition", "network", "mean_delta_mse"])


def build_key_numbers(bootstrap: pd.DataFrame, per_roi: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for condition in [POP_CONDITION, CENTERED_CONDITION]:
        for target_set in ["all_language", "primary_language", "right_temporal_language", "all_md"]:
            sub = bootstrap[
                bootstrap["split_scheme"].eq("leave_subject_out")
                & bootstrap["condition"].eq(condition)
                & bootstrap["target_set"].eq(target_set)
            ]
            if sub.empty:
                continue
            row = sub.iloc[0]
            rows.append(
                {
                    "claim_area": "target_set",
                    "condition": condition,
                    "item": target_set,
                    "mean_delta_mse": row["mean_delta_mse_vs_text_only"],
                    "ci_low_delta_mse": row["ci_low_delta_mse"],
                    "ci_high_delta_mse": row["ci_high_delta_mse"],
                    "mean_delta_pearson": row["mean_delta_pearson_vs_text_only"],
                    "ci_low_delta_pearson": row["ci_low_delta_pearson"],
                    "ci_high_delta_pearson": row["ci_high_delta_pearson"],
                    "support": "LOSO subject-level bootstrap",
                }
            )
    top = per_roi[
        per_roi["condition"].eq(POP_CONDITION) & per_roi["network"].eq("language")
    ].sort_values("mean_delta_mse").head(10)
    for _, row in top.iterrows():
        rows.append(
            {
                "claim_area": "per_roi_language",
                "condition": POP_CONDITION,
                "item": row["target_short"],
                "mean_delta_mse": row["mean_delta_mse"],
                "ci_low_delta_mse": row["ci_low_delta_mse"],
                "ci_high_delta_mse": row["ci_high_delta_mse"],
                "mean_delta_pearson": row["mean_delta_pearson"],
                "ci_low_delta_pearson": row["ci_low_delta_pearson"],
                "ci_high_delta_pearson": row["ci_high_delta_pearson"],
                "support": f"per-ROI LOSO, FDR q={row['fdr_q_delta_mse']:.4g}",
            }
        )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, digits: int = 4) -> str:
    if df.empty:
        return "_无可用结果_"
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    return out.to_markdown(index=False)


def write_report(report_path: Path, key: pd.DataFrame, per_roi: pd.DataFrame) -> None:
    key_display = key[
        key["claim_area"].eq("target_set")
    ][
        [
            "condition",
            "item",
            "mean_delta_mse",
            "ci_low_delta_mse",
            "ci_high_delta_mse",
            "mean_delta_pearson",
            "ci_low_delta_pearson",
            "ci_high_delta_pearson",
        ]
    ]
    roi_display = per_roi[
        per_roi["condition"].eq(POP_CONDITION) & per_roi["network"].eq("language")
    ][
        [
            "target_short",
            "mean_delta_mse",
            "ci_low_delta_mse",
            "ci_high_delta_mse",
            "fdr_q_delta_mse",
            "mean_delta_pearson",
            "ci_low_delta_pearson",
            "ci_high_delta_pearson",
        ]
    ].sort_values("mean_delta_mse")
    lines = [
        "# Population sentence-eye source tables",
        "",
        "## 1. 目标空间关键数值",
        "",
        markdown_table(key_display),
        "",
        "## 2. Language ROI 分解",
        "",
        markdown_table(roi_display),
        "",
        "## 3. 解释",
        "",
        "- population sentence-eye 的最强增益集中在 temporal language ROI。",
        "- 本表中的 FDR 只用于 per-ROI exploratory 层面；主 claim 仍应以预定义 target-space 平均为准。",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    global ROOT, TABLES, REPORTS
    args = parse_args()
    ROOT = Path(args.result_dir)
    TABLES = ROOT / "tables"
    REPORTS = ROOT / "reports"

    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    delta = pd.read_csv(TABLES / "population_sentence_eye_delta.csv")
    bootstrap = pd.read_csv(TABLES / "population_sentence_eye_bootstrap_ci.csv")
    per_roi = build_per_roi_stats(delta)
    key = build_key_numbers(bootstrap, per_roi)

    per_roi_path = TABLES / "population_sentence_eye_per_roi_stats.csv"
    key_path = TABLES / "population_sentence_eye_key_numbers.csv"
    report_path = REPORTS / "population_sentence_eye_source_tables.md"
    per_roi.to_csv(per_roi_path, index=False, encoding="utf-8-sig")
    key.to_csv(key_path, index=False, encoding="utf-8-sig")
    write_report(report_path, key, per_roi)
    print(f"per ROI rows: {len(per_roi)}")
    print(f"key rows: {len(key)}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
