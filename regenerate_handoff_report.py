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
    lines.append("# 多模型对比自解释报告（可直接交接）")
    lines.append("")
    lines.append(f"- 生成时间：{report['generated_at']}")
    lines.append("- 配对文件（每个模型使用同模型 baseline；若缺失则回退到默认 baseline）：")
    for model in sorted(model_paths.keys()):
        b_path = model_baseline_paths.get(model, fallback_baseline_path)
        m_path = model_paths[model]
        lines.append(f"  - `{model}`: baseline=`{b_path}` ; compared=`{m_path}`")
    lines.append(f"- 默认回退 baseline：`{fallback_baseline_path}`")
    lines.append("")
    lines.append("## 1. 报告目的（给接手同学先看）")
    lines.append("")
    lines.append("这份报告用于支持后续写报告/PPT/presentation，目标是让阅读者不看代码也能理解：")
    lines.append("1. 本次实验比较了什么（baseline vs 集成视觉模块后）。")
    lines.append("2. 每个模型的效果、成本、影像证据使用情况。")
    lines.append("3. 哪些病例提升最大、哪些退化最大，便于讲案例。")
    lines.append("")
    lines.append("## 2. 关键指标定义（避免歧义）")
    lines.append("")
    lines.append("- **accuracy_score**：每例诊断由 Judge 打分，范围 1-5，越高越好。")
    lines.append("- **Δaccuracy**：`model - baseline`。大于0是提升，小于0是退化。")
    lines.append("- **ct_used/xray_used/both_used**：该例推理中是否使用了 CT/X-ray 证据。")
    lines.append("- **acc_per_1k_tokens**：每消耗 1000 tokens 换来的 accuracy，总体性价比指标。")
    lines.append("")
    lines.append("## 3. 总览结论（一页就能讲清）")
    lines.append("")
    lines.append("| 模型 | Baseline Source | Avg Acc (Baseline) | Avg Acc (Model) | ΔAvg Acc | Improved/Degraded/Unchanged | ΔTokens(total) | acc/1k tokens (Baseline -> Model) |")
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
    lines.append("## 4. 分模型详细解读（可直接转成每模型 1-2 页）")
    lines.append("")
    for r in report["models"]:
        lines.append(f"### 4.{report['models'].index(r)+1} `{r['model']}`")
        lines.append("")
        lines.append("**A) 效果层面**")
        lines.append(
            f"- 平均准确度：{r['overall_accuracy']['baseline']['mean']:.3f} -> {r['overall_accuracy']['model']['mean']:.3f}（Δ {r['overall_accuracy']['delta_mean']:+.3f}）"
        )
        lines.append(
            f"- 配对结果：提升 {r['paired_delta']['improved_cases']} 例，退化 {r['paired_delta']['degraded_cases']} 例，不变 {r['paired_delta']['unchanged_cases']} 例"
        )
        lines.append(
            f"- Δaccuracy 分布区间：[{r['paired_delta']['min']:.0f}, {r['paired_delta']['max']:.0f}]，均值 {r['paired_delta']['mean']:+.3f}"
        )
        lines.append("")
        lines.append("**B) 影像证据使用层面**")
        lines.append(
            f"- CT 使用率：{r['modality_usage_pct']['baseline_ct_pct']:.2f}% -> {r['modality_usage_pct']['model_ct_pct']:.2f}%"
        )
        lines.append(
            f"- X-ray 使用率：{r['modality_usage_pct']['baseline_xray_pct']:.2f}% -> {r['modality_usage_pct']['model_xray_pct']:.2f}%"
        )
        lines.append(
            f"- Both 使用率：{r['modality_usage_pct']['baseline_both_pct']:.2f}% -> {r['modality_usage_pct']['model_both_pct']:.2f}%"
        )
        lines.append(
            f"- 分层Δ均值（ct/xray/both_or_none）："
            f"{r['stratified_delta_mean']['ct_used']['delta_mean']:+.3f} / "
            f"{r['stratified_delta_mean']['xray_used']['delta_mean']:+.3f} / "
            f"{r['stratified_delta_mean']['both_or_none']['delta_mean']:+.3f}"
        )
        lines.append("")
        lines.append("**C) 成本-效果层面**")
        lines.append(
            f"- 总 tokens：{r['cost_effect']['baseline_total_tokens']:,.0f} -> {r['cost_effect']['model_total_tokens']:,.0f}（Δ {r['cost_effect']['delta_total_tokens']:+,.0f}）"
        )
        lines.append(
            f"- 每例 tokens：{r['cost_effect']['baseline_tokens_per_case']:.2f} -> {r['cost_effect']['model_tokens_per_case']:.2f}（Δ {r['cost_effect']['delta_tokens_per_case']:+.2f}）"
        )
        lines.append(
            f"- 性价比 acc/1k tokens：{r['cost_effect']['baseline_acc_per_1k_tokens']:.3f} -> {r['cost_effect']['model_acc_per_1k_tokens']:.3f}"
        )
        lines.append("")
        lines.append("**D) 案例级证据（各取 Top5）**")
        lines.append("- 提升 Top5（case_id, baseline, model, Δ, ct_used, xray_used）")
        for row in r["top5_improved"]:
            lines.append(
                f"  - {row['case_id']}: {row['accuracy_baseline']:.0f} -> {row['accuracy_model']:.0f} (Δ {row['delta_accuracy']:+.0f}), "
                f"ct={int(row['ct_used_model'])}, xray={int(row['xray_used_model'])}"
            )
        lines.append("- 退化 Top5（case_id, baseline, model, Δ, ct_used, xray_used）")
        for row in r["top5_degraded"]:
            lines.append(
                f"  - {row['case_id']}: {row['accuracy_baseline']:.0f} -> {row['accuracy_model']:.0f} (Δ {row['delta_accuracy']:+.0f}), "
                f"ct={int(row['ct_used_model'])}, xray={int(row['xray_used_model'])}"
            )
        lines.append("")
    lines.append("## 5. 给汇报同学的建议讲法（可直接当提纲）")
    lines.append("")
    lines.append("1. 先讲实验问题：视觉模块是否稳定提升诊断，并且值不值得成本。")
    lines.append("2. 用总览表给结论：不同模型增益差异明显，不能只看单模型。")
    lines.append("3. 展示影像使用分层：回答“影像相关病例上是否真正有效”。")
    lines.append("4. 用 Top 退化病例解释失败模式，用 Top 提升病例解释优势场景。")
    lines.append("5. 最后给部署建议：按目标（准确率优先/成本优先）选模型。")
    lines.append("")
    lines.append("## 6. 复现实验最小命令")
    lines.append("")
    lines.append("```bash")
    lines.append("python batch_diagnosis.py --all --cases-dir cases\\\\replaced_cases --results-subdir replaced_cases_<model> --model <model> --workers <N>")
    lines.append("python analyze_results.py")
    lines.append("python regenerate_handoff_report.py")
    lines.append("```")
    lines.append("")

    if report.get("fidelity_eval"):
        f = report["fidelity_eval"]
        lines.append("## 7. 合成影像保真度评估（Text_GT vs Text_生成）")
        lines.append("")
        lines.append(f"- 评分模型：`{f.get('model','')}`")
        lines.append(f"- 样本规模：总计 {f.get('total_items', 0)}（CT {f.get('ct_items', 0)}，X-ray {f.get('xray_items', 0)}）")
        lines.append("- 说明：该评分强调临床语义是否一致，弱化表述风格差异。")
        lines.append("")
        overall = f.get("overall", {})
        lines.append(
            f"- Overall LLM score(0-100): {overall.get('llm_score_100_mean', 0):.2f}；"
            f"score(1-5): {overall.get('llm_score_5_mean', 0):.2f}"
        )
        lines.append(
            f"- 高保真率(>=80): {overall.get('high_fidelity_rate_pct', 0):.2f}%；"
            f"优秀率(score>=4): {overall.get('excellent_rate_pct', 0):.2f}%"
        )
        if "critical_finding_coverage_pct" in overall:
            lines.append(
                f"- 关键发现覆盖率：{overall.get('critical_finding_coverage_pct', 0):.2f}%；"
                f"平均矛盾数/例：{overall.get('contradiction_per_item_mean', 0):.3f}；"
                f"平均重大无依据新增/例：{overall.get('major_unsupported_per_item_mean', 0):.3f}"
            )
        bym = f.get("by_modality", {})
        if bym:
            lines.append("")
            lines.append("| 模态 | n | LLM-100均值 | LLM-5均值 | 高保真率(>=80) | 关键发现覆盖率 |")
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
