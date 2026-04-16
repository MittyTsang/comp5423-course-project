import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_latest_summary(summary_dir: Path) -> Path:
    files = sorted(summary_dir.glob("summary_*.json"))
    if not files:
        raise FileNotFoundError(f"No summary files found in: {summary_dir}")
    return files[-1]


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def cases_to_df(data: Dict, cohort: str) -> pd.DataFrame:
    rows = []
    for c in data.get("cases", []):
        ct_used = bool(c.get("ct_used", False))
        xray_used = bool(c.get("xray_used", False))
        rows.append(
            {
                "cohort": cohort,
                "case_id": c["case_id"],
                "accuracy": float(c.get("accuracy_score", 0)),
                "tokens": float(c.get("tokens_used", 0)),
                "ct_used": ct_used,
                "xray_used": xray_used,
                "both_used": ct_used and xray_used,
                "none_used": (not ct_used) and (not xray_used),
            }
        )
    return pd.DataFrame(rows)


def build_paired_df(baseline_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    merged = baseline_df.merge(
        new_df,
        on="case_id",
        suffixes=("_baseline", "_new"),
        how="inner",
    )
    merged["delta_accuracy"] = merged["accuracy_new"] - merged["accuracy_baseline"]
    merged["delta_tokens"] = merged["tokens_new"] - merged["tokens_baseline"]
    return merged


def plot_overall_stats(
    baseline_df: pd.DataFrame,
    new_df: pd.DataFrame,
    output_path: Path,
) -> Dict[str, Dict[str, float]]:
    def stats(arr: pd.Series) -> Dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
        }

    s_baseline = stats(baseline_df["accuracy"])
    s_new = stats(new_df["accuracy"])
    labels = ["Mean", "Median", "P25", "P75"]
    baseline_vals = [s_baseline["mean"], s_baseline["median"], s_baseline["p25"], s_baseline["p75"]]
    new_vals = [s_new["mean"], s_new["median"], s_new["p25"], s_new["p75"]]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, baseline_vals, width, label="Baseline", alpha=0.9)
    ax.bar(x + width / 2, new_vals, width, label="New", alpha=0.9)
    ax.set_title("Overall Accuracy Comparison")
    ax.set_ylabel("Accuracy Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(baseline_vals + new_vals) + 0.6)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    return {"baseline": s_baseline, "new": s_new}


def plot_paired_deltas(paired_df: pd.DataFrame, output_path: Path) -> None:
    sorted_df = paired_df.sort_values("delta_accuracy").reset_index(drop=True)
    deltas = sorted_df["delta_accuracy"].to_numpy()
    colors = np.where(deltas >= 0, "#2ca02c", "#d62728")

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), height_ratios=[2, 1])
    axes[0].bar(np.arange(len(deltas)), deltas, color=colors, width=0.9)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_title("Paired Accuracy Delta by Case (New - Baseline)")
    axes[0].set_xlabel("Cases (sorted by delta)")
    axes[0].set_ylabel("Delta Accuracy")
    axes[0].grid(axis="y", alpha=0.25)

    bins = np.arange(deltas.min() - 0.5, deltas.max() + 1.5, 1.0)
    axes[1].hist(deltas, bins=bins, edgecolor="black", alpha=0.85)
    axes[1].axvline(deltas.mean(), color="#1f77b4", linestyle="--", label=f"mean={deltas.mean():.3f}")
    axes[1].set_title("Distribution of Accuracy Delta")
    axes[1].set_xlabel("Delta Accuracy")
    axes[1].set_ylabel("Case Count")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_stratified_boxplot(
    baseline_df: pd.DataFrame,
    new_df: pd.DataFrame,
    output_path: Path,
) -> None:
    strata = [
        ("CT used", lambda df: df["ct_used"]),
        ("X-ray used", lambda df: df["xray_used"]),
        ("Both/None", lambda df: df["both_used"] | df["none_used"]),
    ]

    fig, ax = plt.subplots(figsize=(12, 6))
    positions = []
    data = []
    labels = []

    start = 1
    for label, selector in strata:
        bvals = baseline_df.loc[selector(baseline_df), "accuracy"].to_list()
        nvals = new_df.loc[selector(new_df), "accuracy"].to_list()
        positions.extend([start, start + 1])
        data.extend([bvals, nvals])
        labels.extend([f"{label}\nBaseline", f"{label}\nNew"])
        start += 3

    bp = ax.boxplot(data, positions=positions, widths=0.7, patch_artist=True, showfliers=False)
    for i, box in enumerate(bp["boxes"]):
        box.set_facecolor("#8db5e8" if i % 2 == 0 else "#f4a261")
        box.set_alpha(0.85)

    ax.set_title("Stratified Accuracy by Imaging Usage")
    ax.set_ylabel("Accuracy Score")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_modality_usage_ratio(
    baseline_summary: Dict,
    new_summary: Dict,
    output_path: Path,
) -> Dict[str, Dict[str, float]]:
    total_baseline = float(baseline_summary.get("total_cases", 1))
    total_new = float(new_summary.get("total_cases", 1))

    b = baseline_summary.get("modality_usage", {})
    n = new_summary.get("modality_usage", {})

    keys = ["ct_used_cases", "xray_used_cases", "both_used_cases"]
    labels = ["CT used", "X-ray used", "Both used"]
    b_ratios = [100.0 * float(b.get(k, 0)) / total_baseline for k in keys]
    n_ratios = [100.0 * float(n.get(k, 0)) / total_new for k in keys]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, b_ratios, width, label="Baseline")
    ax.bar(x + width / 2, n_ratios, width, label="New")
    ax.set_title("Modality Utilization Ratio")
    ax.set_ylabel("Percent of Cases (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)

    return {
        "baseline_pct": dict(zip(keys, b_ratios)),
        "new_pct": dict(zip(keys, n_ratios)),
    }


def plot_cost_effect_scatter(
    baseline_df: pd.DataFrame,
    new_df: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(baseline_df["tokens"], baseline_df["accuracy"], alpha=0.55, label="Baseline")
    ax.scatter(new_df["tokens"], new_df["accuracy"], alpha=0.55, label="New")
    ax.set_title("Cost-Effect Scatter (Tokens vs Accuracy)")
    ax.set_xlabel("Total Tokens")
    ax.set_ylabel("Accuracy Score")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def load_latest_detailed_map(detailed_dir: Path) -> Dict[str, Dict]:
    latest_by_case: Dict[str, Tuple[Path, str]] = {}
    for fp in detailed_dir.glob("*.json"):
        name = fp.stem
        case_id = "_".join(name.split("_")[:3])
        suffix = "_".join(name.split("_")[3:])
        prev = latest_by_case.get(case_id)
        if prev is None or suffix > prev[1]:
            latest_by_case[case_id] = (fp, suffix)

    detailed_map: Dict[str, Dict] = {}
    for case_id, (fp, _) in latest_by_case.items():
        detailed_map[case_id] = load_json(fp)
    return detailed_map


def extract_evidence_snippet(detail: Dict) -> str:
    img = detail.get("imaging_usage", {})
    snippets: List[str] = []
    for modality in ["ct", "xray"]:
        evidence = img.get(modality, {}).get("evidence", {})
        for key in [
            "final_diagnosis_snippets",
            "test_chooser_snippets",
            "hypothesis_snippets",
            "case_snippets",
        ]:
            vals = evidence.get(key, [])
            if vals:
                snippets.append(str(vals[0]).replace("\n", " ").strip())
    deduped = []
    seen = set()
    for s in snippets:
        if s and s not in seen:
            seen.add(s)
            deduped.append(s)
    if not deduped:
        return ""
    text = " | ".join(deduped[:2])
    return text[:300]


def build_topn_table(
    paired_df: pd.DataFrame,
    baseline_details: Dict[str, Dict],
    new_details: Dict[str, Dict],
    output_csv: Path,
    output_png: Path,
    n: int,
) -> pd.DataFrame:
    improved = paired_df.sort_values("delta_accuracy", ascending=False).head(n)
    degraded = paired_df.sort_values("delta_accuracy", ascending=True).head(n)
    selected = pd.concat([improved, degraded], ignore_index=True)

    rows = []
    for _, row in selected.iterrows():
        case_id = row["case_id"]
        b_detail = baseline_details.get(case_id, {})
        n_detail = new_details.get(case_id, {})
        b_ct = bool(row["ct_used_baseline"])
        b_xr = bool(row["xray_used_baseline"])
        n_ct = bool(row["ct_used_new"])
        n_xr = bool(row["xray_used_new"])
        evidence = extract_evidence_snippet(n_detail) or extract_evidence_snippet(b_detail)
        rows.append(
            {
                "case_id": case_id,
                "baseline_accuracy": float(row["accuracy_baseline"]),
                "new_accuracy": float(row["accuracy_new"]),
                "delta_accuracy": float(row["delta_accuracy"]),
                "baseline_ct_xray": f"ct={int(b_ct)},xray={int(b_xr)}",
                "new_ct_xray": f"ct={int(n_ct)},xray={int(n_xr)}",
                "evidence_snippet": evidence,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    view_cols = ["case_id", "baseline_accuracy", "new_accuracy", "delta_accuracy", "new_ct_xray", "evidence_snippet"]
    show_df = out_df[view_cols].copy()
    show_df["evidence_snippet"] = show_df["evidence_snippet"].str.slice(0, 80) + "..."

    fig, ax = plt.subplots(figsize=(20, max(4, len(show_df) * 0.6)))
    ax.axis("off")
    table = ax.table(
        cellText=show_df.values,
        colLabels=show_df.columns,
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)
    plt.tight_layout()
    fig.savefig(output_png, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate baseline vs new comparison plots.")
    parser.add_argument("--baseline-summary", type=str, default="")
    parser.add_argument("--new-summary", type=str, default="")
    parser.add_argument("--baseline-detailed-dir", type=str, default="results\\original_cases\\detailed")
    parser.add_argument("--new-detailed-dir", type=str, default="results\\replaced_cases\\detailed")
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--top-n", type=int, default=5)
    args = parser.parse_args()

    if args.baseline_summary:
        baseline_summary_path = Path(args.baseline_summary)
    else:
        baseline_summary_path = find_latest_summary(Path("results\\original_cases\\summary"))

    if args.new_summary:
        new_summary_path = Path(args.new_summary)
    else:
        new_summary_path = find_latest_summary(Path("results\\replaced_cases\\summary"))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else Path(f"results\\comparison_analysis\\{ts}")
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_summary = load_json(baseline_summary_path)
    new_summary = load_json(new_summary_path)
    baseline_df = cases_to_df(baseline_summary, "baseline")
    new_df = cases_to_df(new_summary, "new")
    paired_df = build_paired_df(baseline_df, new_df)

    baseline_df.to_csv(output_dir / "baseline_cases.csv", index=False, encoding="utf-8-sig")
    new_df.to_csv(output_dir / "new_cases.csv", index=False, encoding="utf-8-sig")
    paired_df.to_csv(output_dir / "paired_case_metrics.csv", index=False, encoding="utf-8-sig")

    overall_stats = plot_overall_stats(baseline_df, new_df, output_dir / "01_overall_accuracy_stats.png")
    plot_paired_deltas(paired_df, output_dir / "02_paired_delta_accuracy.png")
    plot_stratified_boxplot(baseline_df, new_df, output_dir / "03_stratified_imaging_boxplot.png")
    modality_ratio = plot_modality_usage_ratio(
        baseline_summary,
        new_summary,
        output_dir / "04_modality_utilization_ratio.png",
    )
    plot_cost_effect_scatter(baseline_df, new_df, output_dir / "05_cost_effect_scatter.png")

    baseline_details = load_latest_detailed_map(Path(args.baseline_detailed_dir))
    new_details = load_latest_detailed_map(Path(args.new_detailed_dir))
    top_table = build_topn_table(
        paired_df=paired_df,
        baseline_details=baseline_details,
        new_details=new_details,
        output_csv=output_dir / "06_topn_case_evidence.csv",
        output_png=output_dir / "06_topn_case_evidence_table.png",
        n=args.top_n,
    )

    result_summary = {
        "baseline_summary_file": str(baseline_summary_path),
        "new_summary_file": str(new_summary_path),
        "paired_cases": int(len(paired_df)),
        "overall_accuracy_stats": overall_stats,
        "mean_delta_accuracy": float(paired_df["delta_accuracy"].mean()),
        "median_delta_accuracy": float(paired_df["delta_accuracy"].median()),
        "improved_cases": int((paired_df["delta_accuracy"] > 0).sum()),
        "degraded_cases": int((paired_df["delta_accuracy"] < 0).sum()),
        "unchanged_cases": int((paired_df["delta_accuracy"] == 0).sum()),
        "modality_usage_pct": modality_ratio,
        "topn_rows": top_table.to_dict(orient="records"),
    }

    with (output_dir / "analysis_summary.json").open("w", encoding="utf-8") as f:
        json.dump(result_summary, f, ensure_ascii=False, indent=2)

    print(f"Done. Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
