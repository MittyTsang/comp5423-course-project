import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


RESULTS_DIR = Path("results")
BASELINE_SUMMARY_DIR = RESULTS_DIR / "original_cases" / "summary"
MODEL_PREFIX = "replaced_cases_"
MODEL_BASELINE_PREFIX = "original_cases_"
OUT_DIR = RESULTS_DIR / "handoff_report"
FIDELITY_DIR = RESULTS_DIR / "fidelity_eval"


def latest_summary(summary_dir: Path) -> Path:
    files = sorted(summary_dir.glob("summary_*.json"))
    if not files:
        raise FileNotFoundError(f"No summary files found in: {summary_dir}")
    return files[-1]


def load_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def cases_df(summary: Dict, run_name: str) -> pd.DataFrame:
    rows = []
    for c in summary.get("cases", []):
        ct = bool(c.get("ct_used", False))
        xr = bool(c.get("xray_used", False))
        rows.append(
            {
                "run_name": run_name,
                "case_id": c["case_id"],
                "accuracy": float(c.get("accuracy_score", 0)),
                "tokens": float(c.get("tokens_used", 0)),
                "ct_used": ct,
                "xray_used": xr,
                "both_used": ct and xr,
                "none_used": (not ct) and (not xr),
            }
        )
    return pd.DataFrame(rows)


def scalar_stats(s: pd.Series) -> Dict[str, float]:
    return {
        "mean": float(np.mean(s)),
        "median": float(np.median(s)),
        "p25": float(np.percentile(s, 25)),
        "p75": float(np.percentile(s, 75)),
    }


def pct(n: float, d: float) -> float:
    return 0.0 if d == 0 else float(100.0 * n / d)


def model_report(
    baseline_df: pd.DataFrame,
    baseline_summary: Dict,
    baseline_name: str,
    model_name: str,
    model_df: pd.DataFrame,
    model_summary: Dict,
) -> Dict:
    paired = baseline_df.merge(
        model_df,
        on="case_id",
        suffixes=("_baseline", "_model"),
        how="inner",
    )
    paired["delta_accuracy"] = paired["accuracy_model"] - paired["accuracy_baseline"]
    paired["delta_tokens"] = paired["tokens_model"] - paired["tokens_baseline"]

    b_stats = scalar_stats(baseline_df["accuracy"])
    m_stats = scalar_stats(model_df["accuracy"])

    b_total_tokens = float(baseline_df["tokens"].sum())
    m_total_tokens = float(model_df["tokens"].sum())

    b_mod = baseline_summary.get("modality_usage", {})
    m_mod = model_summary.get("modality_usage", {})

    def strat(mask_name: str) -> Dict:
        if mask_name == "ct_used":
            bvals = baseline_df.loc[baseline_df["ct_used"], "accuracy"]
            mvals = model_df.loc[model_df["ct_used"], "accuracy"]
        elif mask_name == "xray_used":
            bvals = baseline_df.loc[baseline_df["xray_used"], "accuracy"]
            mvals = model_df.loc[model_df["xray_used"], "accuracy"]
        else:
            bvals = baseline_df.loc[baseline_df["both_used"] | baseline_df["none_used"], "accuracy"]
            mvals = model_df.loc[model_df["both_used"] | model_df["none_used"], "accuracy"]

        return {
            "baseline_n": int(len(bvals)),
            "model_n": int(len(mvals)),
            "baseline_mean": float(bvals.mean()) if len(bvals) else 0.0,
            "model_mean": float(mvals.mean()) if len(mvals) else 0.0,
            "delta_mean": float(mvals.mean() - bvals.mean()) if len(bvals) and len(mvals) else 0.0,
        }

    improved = int((paired["delta_accuracy"] > 0).sum())
    degraded = int((paired["delta_accuracy"] < 0).sum())
    unchanged = int((paired["delta_accuracy"] == 0).sum())

    top_up = paired.sort_values("delta_accuracy", ascending=False).head(5)
    top_down = paired.sort_values("delta_accuracy", ascending=True).head(5)

    top_cols = [
        "case_id",
        "accuracy_baseline",
        "accuracy_model",
        "delta_accuracy",
        "ct_used_model",
        "xray_used_model",
    ]
    top_up_rows = top_up[top_cols].to_dict(orient="records")
    top_down_rows = top_down[top_cols].to_dict(orient="records")

    return {
        "model": model_name,
        "baseline_source": baseline_name,
        "cases_paired": int(len(paired)),
        "overall_accuracy": {
            "baseline": b_stats,
            "model": m_stats,
            "delta_mean": float(m_stats["mean"] - b_stats["mean"]),
            "delta_median": float(m_stats["median"] - b_stats["median"]),
        },
        "paired_delta": {
            "min": float(paired["delta_accuracy"].min()),
            "max": float(paired["delta_accuracy"].max()),
            "mean": float(paired["delta_accuracy"].mean()),
            "median": float(paired["delta_accuracy"].median()),
            "improved_cases": improved,
            "degraded_cases": degraded,
            "unchanged_cases": unchanged,
            "improved_ratio_pct": pct(improved, len(paired)),
            "degraded_ratio_pct": pct(degraded, len(paired)),
        },
        "modality_usage_pct": {
            "baseline_ct_pct": pct(float(b_mod.get("ct_used_cases", 0)), float(baseline_summary.get("total_cases", 0))),
            "model_ct_pct": pct(float(m_mod.get("ct_used_cases", 0)), float(model_summary.get("total_cases", 0))),
            "baseline_xray_pct": pct(float(b_mod.get("xray_used_cases", 0)), float(baseline_summary.get("total_cases", 0))),
            "model_xray_pct": pct(float(m_mod.get("xray_used_cases", 0)), float(model_summary.get("total_cases", 0))),
            "baseline_both_pct": pct(float(b_mod.get("both_used_cases", 0)), float(baseline_summary.get("total_cases", 0))),
            "model_both_pct": pct(float(m_mod.get("both_used_cases", 0)), float(model_summary.get("total_cases", 0))),
        },
        "stratified_delta_mean": {
            "ct_used": strat("ct_used"),
            "xray_used": strat("xray_used"),
            "both_or_none": strat("both_or_none"),
        },
        "cost_effect": {
            "baseline_total_tokens": b_total_tokens,
            "model_total_tokens": m_total_tokens,
            "delta_total_tokens": m_total_tokens - b_total_tokens,
            "baseline_tokens_per_case": float(baseline_df["tokens"].mean()),
            "model_tokens_per_case": float(model_df["tokens"].mean()),
            "delta_tokens_per_case": float(model_df["tokens"].mean() - baseline_df["tokens"].mean()),
            "baseline_acc_per_1k_tokens": float((baseline_df["accuracy"].sum() / b_total_tokens) * 1000.0),
            "model_acc_per_1k_tokens": float((model_df["accuracy"].sum() / m_total_tokens) * 1000.0),
        },
        "top5_improved": top_up_rows,
        "top5_degraded": top_down_rows,
    }


def write_markdown(
    output_md: Path,
    fallback_baseline_path: Path,
    model_baseline_paths: Dict[str, Path],
    model_paths: Dict[str, Path],
    report: Dict,
) -> None:
    lines: List[str] = []
    lines.append("# Multi-Model Comparison Report for Assessment Review")
    lines.append("")
    lines.append(f"- Generated at: {report['generated_at']}")
    lines.append("- Paired summary files (model-specific baseline when available; otherwise fallback baseline):")
    for model in sorted(model_paths.keys()):
        b_path = model_baseline_paths.get(model, fallback_baseline_path)
        m_path = model_paths[model]
        lines.append(f"  - `{model}`: baseline=`{b_path}` ; compared=`{m_path}`")
    lines.append(f"- Default fallback baseline: `{fallback_baseline_path}`")
    lines.append("")
    lines.append("## 1. Purpose")
    lines.append("")
    lines.append("This report is prepared for assignment assessment and is intended to be readable without code inspection.")
    lines.append("It documents:")
    lines.append("1. The experimental comparison setup (baseline vs. vision-integrated pipeline).")
    lines.append("2. Model-wise effectiveness, token cost, and imaging-evidence usage.")
    lines.append("3. Case-level best improvements and worst degradations for transparent discussion.")
    lines.append("")
    lines.append("## 2. Metric Definitions")
    lines.append("")
    lines.append("- **accuracy_score**: per-case score assigned by Judge, in the range 1-5 (higher is better).")
    lines.append("- **delta_accuracy**: `model - baseline`; positive means improvement and negative means degradation.")
    lines.append("- **ct_used/xray_used/both_used**: whether CT/X-ray evidence is used during reasoning for a case.")
    lines.append("- **acc_per_1k_tokens**: total accuracy gained per 1000 tokens, as a cost-effectiveness indicator.")
    lines.append("")
    lines.append("## 3. Executive Overview")
    lines.append("")
    lines.append("| Model | Baseline Source | Avg Acc (Baseline) | Avg Acc (Model) | Delta Avg Acc | Improved/Degraded/Unchanged | Delta Tokens (total) | acc/1k tokens (Baseline -> Model) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in report["models"]:
        lines.append(
            f"| {r['model']} | "
            f"{r['baseline_source']} | "
            f"{r['overall_accuracy']['baseline']['mean']:.3f} | "
            f"{r['overall_accuracy']['model']['mean']:.3f} | "
            f"{r['overall_accuracy']['delta_mean']:+.3f} | "
            f"{r['paired_delta']['improved_cases']}/{r['paired_delta']['degraded_cases']}/{r['paired_delta']['unchanged_cases']} | "
            f"{r['cost_effect']['delta_total_tokens']:+,.0f} | "
            f"{r['cost_effect']['baseline_acc_per_1k_tokens']:.3f} -> {r['cost_effect']['model_acc_per_1k_tokens']:.3f} |"
        )
    lines.append("")
    lines.append("## 4. Model-by-Model Findings")
    lines.append("")
    for r in report["models"]:
        lines.append(f"### 4.{report['models'].index(r)+1} `{r['model']}`")
        lines.append("")
        lines.append("**A) Effectiveness**")
        lines.append(
            f"- Mean accuracy: {r['overall_accuracy']['baseline']['mean']:.3f} -> {r['overall_accuracy']['model']['mean']:.3f} (delta {r['overall_accuracy']['delta_mean']:+.3f})"
        )
        lines.append(
            f"- Paired outcomes: improved {r['paired_delta']['improved_cases']}, degraded {r['paired_delta']['degraded_cases']}, unchanged {r['paired_delta']['unchanged_cases']}"
        )
        lines.append(
            f"- Delta-accuracy range: [{r['paired_delta']['min']:.0f}, {r['paired_delta']['max']:.0f}], mean {r['paired_delta']['mean']:+.3f}"
        )
        lines.append("")
        lines.append("**B) Imaging-Evidence Usage**")
        lines.append(
            f"- CT usage rate: {r['modality_usage_pct']['baseline_ct_pct']:.2f}% -> {r['modality_usage_pct']['model_ct_pct']:.2f}%"
        )
        lines.append(
            f"- X-ray usage rate: {r['modality_usage_pct']['baseline_xray_pct']:.2f}% -> {r['modality_usage_pct']['model_xray_pct']:.2f}%"
        )
        lines.append(
            f"- Both-used rate: {r['modality_usage_pct']['baseline_both_pct']:.2f}% -> {r['modality_usage_pct']['model_both_pct']:.2f}%"
        )
        lines.append(
            f"- Stratified mean deltas (ct/xray/both_or_none): "
            f"{r['stratified_delta_mean']['ct_used']['delta_mean']:+.3f} / "
            f"{r['stratified_delta_mean']['xray_used']['delta_mean']:+.3f} / "
            f"{r['stratified_delta_mean']['both_or_none']['delta_mean']:+.3f}"
        )
        lines.append("")
        lines.append("**C) Cost-Effectiveness**")
        lines.append(
            f"- Total tokens: {r['cost_effect']['baseline_total_tokens']:,.0f} -> {r['cost_effect']['model_total_tokens']:,.0f} (delta {r['cost_effect']['delta_total_tokens']:+,.0f})"
        )
        lines.append(
            f"- Tokens per case: {r['cost_effect']['baseline_tokens_per_case']:.2f} -> {r['cost_effect']['model_tokens_per_case']:.2f} (delta {r['cost_effect']['delta_tokens_per_case']:+.2f})"
        )
        lines.append(
            f"- Efficiency (acc/1k tokens): {r['cost_effect']['baseline_acc_per_1k_tokens']:.3f} -> {r['cost_effect']['model_acc_per_1k_tokens']:.3f}"
        )
        lines.append("")
        lines.append("**D) Case-Level Evidence (Top 5 each)**")
        lines.append("- Top 5 improved cases (case_id, baseline, model, delta, ct_used, xray_used)")
        for row in r["top5_improved"]:
            lines.append(
                f"  - {row['case_id']}: {row['accuracy_baseline']:.0f} -> {row['accuracy_model']:.0f} (Δ {row['delta_accuracy']:+.0f}), "
                f"ct={int(row['ct_used_model'])}, xray={int(row['xray_used_model'])}"
            )
        lines.append("- Top 5 degraded cases (case_id, baseline, model, delta, ct_used, xray_used)")
        for row in r["top5_degraded"]:
            lines.append(
                f"  - {row['case_id']}: {row['accuracy_baseline']:.0f} -> {row['accuracy_model']:.0f} (Δ {row['delta_accuracy']:+.0f}), "
                f"ct={int(row['ct_used_model'])}, xray={int(row['xray_used_model'])}"
            )
        lines.append("")
    lines.append("## 5. Suggested Reviewer-Facing Narrative")
    lines.append("")
    lines.append("1. State the question: does the vision-integrated pipeline improve diagnostic quality at acceptable cost?")
    lines.append("2. Use the overview table to show that gains vary by model and should be judged per model.")
    lines.append("3. Use stratified imaging usage to discuss whether gains are concentrated in imaging-relevant cases.")
    lines.append("4. Use top degraded and top improved cases to explain failure modes and strengths.")
    lines.append("5. Conclude with model selection guidance under accuracy-first vs cost-first priorities.")
    lines.append("")
    lines.append("## 6. Complete Project Runbook (End-to-End)")
    lines.append("")
    lines.append("### 6.1 Environment and Dependencies")
    lines.append("")
    lines.append("1. Create and activate a Python 3.10+ environment.")
    lines.append("2. Install dependencies from the project root.")
    lines.append("3. Configure API credentials in `.env`.")
    lines.append("")
    lines.append("```bash")
    lines.append("# from repository root")
    lines.append("python -m venv .venv")
    lines.append("# Linux/macOS:")
    lines.append("source .venv/bin/activate")
    lines.append("# Windows PowerShell:")
    lines.append("# .venv\\\\Scripts\\\\Activate.ps1")
    lines.append("")
    lines.append("pip install -r requirements.txt")
    lines.append("```")
    lines.append("")
    lines.append("`.env` (required for diagnosis/fidelity; image generation can also use BLTCY_* keys):")
    lines.append("")
    lines.append("```env")
    lines.append("OPENAI_API_BASE=https://your-openai-compatible-endpoint")
    lines.append("OPENAI_API_KEY=your_primary_key")
    lines.append("# Optional:")
    lines.append("# OPENAI_API_KEYS=key1,key2,key3")
    lines.append("# OPENAI_MODEL=gpt-4o-mini")
    lines.append("# BLTCY_API_KEY=...                # optional for image generation relay")
    lines.append("# BLTCY_API_KEYS=key1,key2,key3   # optional for image generation relay")
    lines.append("```")
    lines.append("")
    lines.append("### 6.2 Required Input Data Layout")
    lines.append("")
    lines.append("- Raw MedQA rebuild input (if rebuilding cases):")
    lines.append("  - `MedQA\\\\data_clean\\\\questions\\\\US\\\\train.jsonl`")
    lines.append("  - `MedQA\\\\data_clean\\\\questions\\\\Taiwan\\\\train.jsonl`")
    lines.append("  - `MedQA\\\\data_clean\\\\questions\\\\Mainland\\\\train.jsonl`")
    lines.append("- Main pipeline case sets:")
    lines.append("  - `cases\\\\original_cases\\\\*.json`")
    lines.append("  - `cases\\\\replaced_cases\\\\*.json`")
    lines.append("- Fidelity text dictionaries (GT vs inferred):")
    lines.append("  - `cases\\\\ct_images_dict.json` / `cases\\\\ct_images_dict_inferenced.json`")
    lines.append("  - `cases\\\\xray_images_dict.json` / `cases\\\\xray_images_dict_inferenced.json`")
    lines.append("")
    lines.append("### 6.3 Optional: Rebuild Cases and Imaging Dictionaries from Raw MedQA")
    lines.append("")
    lines.append("```bash")
    lines.append("python process_medqa_v3.py")
    lines.append("```")
    lines.append("")
    lines.append("Outputs are refreshed in `cases\\\\`, including:")
    lines.append("- `medqa_case_*.json`")
    lines.append("- `ct_images_dict.json`")
    lines.append("- `xray_images_dict.json`")
    lines.append("")
    lines.append("### 6.4 Optional: Generate Synthetic CT/X-ray Images")
    lines.append("")
    lines.append("```bash")
    lines.append("python generate_medical_images.py --model nano-banana-2 --workers 8")
    lines.append("```")
    lines.append("")
    lines.append("Main outputs:")
    lines.append("- `cases\\\\ct_images\\\\*`")
    lines.append("- `cases\\\\x_ray_images\\\\*`")
    lines.append("")
    lines.append("### 6.5 Run Batch Diagnosis (Baseline and Vision-Replaced Cohorts)")
    lines.append("")
    lines.append("Single-model example:")
    lines.append("")
    lines.append("```bash")
    lines.append("# Baseline cohort")
    lines.append("python batch_diagnosis.py --all --cases-dir cases\\\\original_cases --results-subdir original_cases_gpt-4o --model gpt-4o --workers 8")
    lines.append("")
    lines.append("# Vision-replaced cohort")
    lines.append("python batch_diagnosis.py --all --cases-dir cases\\\\replaced_cases --results-subdir replaced_cases_gpt-4o --model gpt-4o --workers 8")
    lines.append("```")
    lines.append("")
    lines.append("Multi-model matrix example:")
    lines.append("")
    lines.append("```bash")
    lines.append("for model in gpt-4o gpt-4.1 gpt-4.1-mini gpt-4o-mini; do")
    lines.append("  python batch_diagnosis.py --all --cases-dir cases\\\\original_cases --results-subdir original_cases_${model} --model ${model} --workers 8")
    lines.append("  python batch_diagnosis.py --all --cases-dir cases\\\\replaced_cases --results-subdir replaced_cases_${model} --model ${model} --workers 8")
    lines.append("done")
    lines.append("```")
    lines.append("")
    lines.append("Per run outputs:")
    lines.append("- Detailed case files: `results\\\\<results_subdir>\\\\detailed\\\\*.json`")
    lines.append("- Summary file: `results\\\\<results_subdir>\\\\summary\\\\summary_*.json`")
    lines.append("")
    lines.append("### 6.6 Analyze Baseline-vs-New Comparison")
    lines.append("")
    lines.append("Default analysis pair:")
    lines.append("")
    lines.append("```bash")
    lines.append("python analyze_results.py")
    lines.append("```")
    lines.append("")
    lines.append("Custom pair example:")
    lines.append("")
    lines.append("```bash")
    lines.append("python analyze_results.py \\")
    lines.append("  --baseline-summary results\\\\original_cases_gpt-4o\\\\summary\\\\summary_YYYYMMDD_HHMMSS.json \\")
    lines.append("  --new-summary results\\\\replaced_cases_gpt-4o\\\\summary\\\\summary_YYYYMMDD_HHMMSS.json \\")
    lines.append("  --baseline-detailed-dir results\\\\original_cases_gpt-4o\\\\detailed \\")
    lines.append("  --new-detailed-dir results\\\\replaced_cases_gpt-4o\\\\detailed \\")
    lines.append("  --top-n 5")
    lines.append("```")
    lines.append("")
    lines.append("Outputs are written to `results\\\\comparison_analysis\\\\<timestamp>\\\\`.")
    lines.append("")
    lines.append("### 6.7 Optional: Run Fidelity Evaluation (GT Text vs Inferred Text)")
    lines.append("")
    lines.append("```bash")
    lines.append("python run_fidelity_inference.py --model gpt-4.1-mini --workers 12")
    lines.append("```")
    lines.append("")
    lines.append("Outputs:")
    lines.append("- `results\\\\fidelity_eval\\\\fidelity_summary_*.json`")
    lines.append("- `results\\\\fidelity_eval\\\\fidelity_rows_*.json`")
    lines.append("- `results\\\\fidelity_eval\\\\fidelity_rows_*.csv`")
    lines.append("")
    lines.append("### 6.8 Generate the Final Reviewer Report")
    lines.append("")
    lines.append("```bash")
    lines.append("python regenerate_handoff_report.py")
    lines.append("# or")
    lines.append("bash generate_report.sh")
    lines.append("```")
    lines.append("")
    lines.append("Final outputs:")
    lines.append("- `results\\\\handoff_report\\\\handoff_report_<timestamp>.md`")
    lines.append("- `results\\\\handoff_report\\\\handoff_report_<timestamp>.json`")
    lines.append("- `results\\\\handoff_report\\\\handoff_overview_<timestamp>.csv`")
    lines.append("")
    lines.append("### 6.9 Vision Module Component Validation (Standalone)")
    lines.append("")
    lines.append("Before running these scripts, update hard-coded paths at the top of each file:")
    lines.append("- `vision_module\\\\inference.py` (e.g., `image_dir`, `output_json_path`)")
    lines.append("- `vision_module\\\\benchmark.py` (dataset JSON/CSV paths in `DATASET_CONFIG`)")
    lines.append("- `vision_module\\\\evaluate.py` (e.g., `csv_path`, `base_volume_path`, `output_json_path`)")
    lines.append("")
    lines.append("```bash")
    lines.append("# image-to-text inference")
    lines.append("python vision_module/inference.py")
    lines.append("")
    lines.append("# benchmark generated reports against references")
    lines.append("python vision_module/benchmark.py xray")
    lines.append("python vision_module/benchmark.py ct")
    lines.append("")
    lines.append("# batch evaluation on CT volumes")
    lines.append("python vision_module/evaluate.py")
    lines.append("```")
    lines.append("")
    lines.append("Use this track for component-level VLM validation; use Sections 6.5-6.8 for the end-to-end assignment pipeline.")
    lines.append("")

    if report.get("fidelity_eval"):
        f = report["fidelity_eval"]
        lines.append("## 7. Synthetic Image Fidelity (Text_GT vs. Text_generated)")
        lines.append("")
        lines.append(f"- Scoring model: `{f.get('model','')}`")
        lines.append(f"- Sample size: total {f.get('total_items', 0)} (CT {f.get('ct_items', 0)}, X-ray {f.get('xray_items', 0)})")
        lines.append("- Note: scoring emphasizes clinical semantic consistency over stylistic wording differences.")
        lines.append("")
        overall = f.get("overall", {})
        lines.append(
            f"- Overall LLM score (0-100): {overall.get('llm_score_100_mean', 0):.2f}; "
            f"score (1-5): {overall.get('llm_score_5_mean', 0):.2f}"
        )
        lines.append(
            f"- High-fidelity rate (>=80): {overall.get('high_fidelity_rate_pct', 0):.2f}%; "
            f"excellent rate (score>=4): {overall.get('excellent_rate_pct', 0):.2f}%"
        )
        if "critical_finding_coverage_pct" in overall:
            lines.append(
                f"- Critical-finding coverage: {overall.get('critical_finding_coverage_pct', 0):.2f}%; "
                f"mean contradictions per item: {overall.get('contradiction_per_item_mean', 0):.3f}; "
                f"mean major unsupported additions per item: {overall.get('major_unsupported_per_item_mean', 0):.3f}"
            )
        bym = f.get("by_modality", {})
        if bym:
            lines.append("")
            lines.append("| Modality | n | Mean LLM-100 | Mean LLM-5 | High-fidelity rate (>=80) | Critical-finding coverage |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for m in ["ct", "xray"]:
                if m in bym:
                    d = bym[m]
                    lines.append(
                        f"| {m} | {d.get('n',0)} | {d.get('llm_score_100_mean',0):.2f} | "
                        f"{d.get('llm_score_5_mean',0):.2f} | {d.get('high_fidelity_rate_pct',0):.2f}% | "
                        f"{d.get('critical_finding_coverage_pct',0):.2f}% |"
                    )
        lines.append("")

    output_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fallback_baseline_summary_path = latest_summary(BASELINE_SUMMARY_DIR)
    fallback_baseline_summary = load_json(fallback_baseline_summary_path)
    fallback_baseline_df = cases_df(fallback_baseline_summary, "baseline_default")

    model_baseline_paths: Dict[str, Path] = {}
    model_baseline_summaries: Dict[str, Dict] = {}
    model_baseline_dfs: Dict[str, pd.DataFrame] = {}

    for d in sorted(RESULTS_DIR.iterdir()):
        if not d.is_dir() or not d.name.startswith(MODEL_BASELINE_PREFIX):
            continue
        model_name = d.name.replace(MODEL_BASELINE_PREFIX, "", 1)
        summary_dir = d / "summary"
        if not summary_dir.exists():
            continue
        summary_path = latest_summary(summary_dir)
        summary_obj = load_json(summary_path)
        model_baseline_paths[model_name] = summary_path
        model_baseline_summaries[model_name] = summary_obj
        model_baseline_dfs[model_name] = cases_df(summary_obj, f"baseline_{model_name}")

    model_summary_paths: Dict[str, Path] = {}
    model_reports: List[Dict] = []

    for d in sorted(RESULTS_DIR.iterdir()):
        if not d.is_dir() or not d.name.startswith(MODEL_PREFIX):
            continue
        model_name = d.name.replace(MODEL_PREFIX, "", 1)
        summary_dir = d / "summary"
        if not summary_dir.exists():
            continue
        summary_path = latest_summary(summary_dir)
        summary = load_json(summary_path)
        df = cases_df(summary, model_name)
        model_summary_paths[model_name] = summary_path

        baseline_df = model_baseline_dfs.get(model_name, fallback_baseline_df)
        baseline_summary = model_baseline_summaries.get(model_name, fallback_baseline_summary)
        baseline_name = f"original_cases_{model_name}" if model_name in model_baseline_dfs else "original_cases(default)"

        model_reports.append(
            model_report(
                baseline_df=baseline_df,
                baseline_summary=baseline_summary,
                baseline_name=baseline_name,
                model_name=model_name,
                model_df=df,
                model_summary=summary,
            )
        )

    # Stable order for readability
    model_reports = sorted(model_reports, key=lambda x: x["model"])

    fidelity_eval = None
    if FIDELITY_DIR.exists():
        fidelity_files = sorted(FIDELITY_DIR.glob("fidelity_summary_*.json"))
        if fidelity_files:
            fidelity_eval = load_json(fidelity_files[-1])

    report = {
        "generated_at": datetime.now().isoformat(),
        "baseline_summary_default": str(fallback_baseline_summary_path).replace("/", "\\"),
        "baseline_summary_by_model": {
            m: str(p).replace("/", "\\") for m, p in model_baseline_paths.items()
        },
        "models": model_reports,
        "fidelity_eval": fidelity_eval,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = OUT_DIR / f"handoff_report_{ts}.json"
    out_md = OUT_DIR / f"handoff_report_{ts}.md"
    out_csv = OUT_DIR / f"handoff_overview_{ts}.csv"

    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(out_md, fallback_baseline_summary_path, model_baseline_paths, model_summary_paths, report)

    overview_rows = []
    for r in model_reports:
        overview_rows.append(
            {
                "model": r["model"],
                "baseline_avg_acc": r["overall_accuracy"]["baseline"]["mean"],
                "model_avg_acc": r["overall_accuracy"]["model"]["mean"],
                "delta_avg_acc": r["overall_accuracy"]["delta_mean"],
                "improved_cases": r["paired_delta"]["improved_cases"],
                "degraded_cases": r["paired_delta"]["degraded_cases"],
                "unchanged_cases": r["paired_delta"]["unchanged_cases"],
                "delta_total_tokens": r["cost_effect"]["delta_total_tokens"],
                "baseline_acc_per_1k_tokens": r["cost_effect"]["baseline_acc_per_1k_tokens"],
                "model_acc_per_1k_tokens": r["cost_effect"]["model_acc_per_1k_tokens"],
            }
        )
    pd.DataFrame(overview_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"Saved: {out_json}")
    print(f"Saved: {out_md}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
