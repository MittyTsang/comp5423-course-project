import argparse
import concurrent.futures
import json
import os
import re
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


STOPWORDS = {
    "the", "and", "with", "without", "from", "that", "this", "there", "are", "was", "were", "for",
    "into", "over", "under", "show", "shows", "showing", "scan", "image", "xray", "x-ray", "ct",
}


def parse_api_keys(args_api_key: Optional[str], args_api_keys: Optional[str]) -> List[str]:
    keys: List[str] = []
    if args_api_keys:
        keys.extend([k.strip() for k in args_api_keys.split(",") if k.strip()])
    if args_api_key:
        keys.insert(0, args_api_key.strip())
    deduped = []
    seen = set()
    for k in keys:
        if k not in seen:
            seen.add(k)
            deduped.append(k)
    return deduped


def normalize_base_url(raw_base: str) -> str:
    base = raw_base.strip().rstrip("/")
    return base if base.endswith("/v1") else (base + "/v1")


def simple_tokens(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9\-]+", (text or "").lower())


def token_f1(gt: str, pred: str) -> float:
    gt_tokens = set(simple_tokens(gt))
    pr_tokens = set(simple_tokens(pred))
    if not gt_tokens and not pr_tokens:
        return 1.0
    if not gt_tokens or not pr_tokens:
        return 0.0
    inter = len(gt_tokens & pr_tokens)
    p = inter / len(pr_tokens)
    r = inter / len(gt_tokens)
    return 0.0 if (p + r) == 0 else (2 * p * r / (p + r))


def keyword_recall(gt: str, pred: str) -> float:
    gt_tokens = [t for t in simple_tokens(gt) if len(t) >= 4 and t not in STOPWORDS]
    if not gt_tokens:
        return 1.0
    pred_set = set(simple_tokens(pred))
    uniq = set(gt_tokens)
    hit = sum(1 for t in uniq if t in pred_set)
    return hit / len(uniq)


def auto_score(gt: str, pred: str) -> Dict[str, float]:
    f1 = token_f1(gt, pred)
    char_sim = SequenceMatcher(None, (gt or "").lower(), (pred or "").lower()).ratio()
    krec = keyword_recall(gt, pred)
    score = 100.0 * (0.40 * f1 + 0.30 * char_sim + 0.30 * krec)
    return {
        "token_f1": float(f1),
        "char_similarity": float(char_sim),
        "keyword_recall": float(krec),
        "auto_score_100": float(score),
    }


def llm_score(client: OpenAI, model: str, modality: str, key: str, gt: str, pred: str) -> Dict:
    def as_int(v, default=0):
        try:
            return int(v)
        except Exception:
            return default

    prompt = f"""You are a senior radiology QA evaluator.
Task: Evaluate whether GENERATED_REPORT preserves clinically relevant meaning from GROUND_TRUTH_REPORT.

Important context:
- GROUND_TRUTH_REPORT is often short and compressed.
- GENERATED_REPORT is often longer, with normal anatomy details.
- Length mismatch is expected and should NOT be penalized by itself.

Rules (length-robust):
1) Score by clinical semantic equivalence, not lexical overlap.
2) First extract GT critical findings (up to 5 concise bullets).
3) Check whether GENERATED_REPORT covers each GT critical finding.
4) Do NOT penalize extra neutral details in GENERATED_REPORT.
5) Penalize only:
   - real contradictions against GT findings
   - missing critical GT findings
   - added major pathology not supported by GT

Return strict JSON with fields:
- score_100 (0-100 integer)
- score_5 (1-5 integer)
- verdict (one of: excellent, good, partial, poor)
- gt_critical_count (integer)
- covered_critical_count (integer)
- contradiction_count (integer)
- major_unsupported_count (integer)
- key_match (short sentence)
- key_mismatch (short sentence; empty string if none)

MODALITY: {modality}
CASE_KEY: {key}
GROUND_TRUTH_REPORT:
{gt}

GENERATED_REPORT:
{pred}
"""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You evaluate radiology report fidelity."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=420,
        response_format={"type": "json_object"},
    )
    text = (resp.choices[0].message.content or "").strip()
    obj = json.loads(text)
    score100 = as_int(obj.get("score_100", 0), 0)
    score5 = as_int(obj.get("score_5", 1), 1)
    return {
        "llm_score_100": score100,
        "llm_score_5": score5,
        "llm_verdict": str(obj.get("verdict", "")),
        "gt_critical_count": as_int(obj.get("gt_critical_count", 0), 0),
        "covered_critical_count": as_int(obj.get("covered_critical_count", 0), 0),
        "contradiction_count": as_int(obj.get("contradiction_count", 0), 0),
        "major_unsupported_count": as_int(obj.get("major_unsupported_count", 0), 0),
        "llm_key_match": str(obj.get("key_match", "")),
        "llm_key_mismatch": str(obj.get("key_mismatch", "")),
    }


def modality_eval(
    modality: str,
    gt_dict: Dict[str, str],
    pred_dict: Dict[str, str],
    clients: List[OpenAI],
    model: str,
    workers: int,
) -> List[Dict]:
    keys = sorted(set(gt_dict) & set(pred_dict))

    def run_one(i: int, k: str) -> Dict:
        gt = gt_dict[k]
        pr = pred_dict[k]
        auto = auto_score(gt, pr)
        llm = llm_score(clients[i % len(clients)], model, modality, k, gt, pr)
        return {
            "modality": modality,
            "key": k,
            "ground_truth": gt,
            "generated_text": pr,
            **auto,
            **llm,
        }

    out: List[Dict] = []
    max_workers = max(1, min(workers, len(keys), len(clients) * 4))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(run_one, i, k) for i, k in enumerate(keys)]
        for fut in concurrent.futures.as_completed(futures):
            out.append(fut.result())
    return out


def summarize(rows: List[Dict]) -> Dict:
    df = pd_from_rows(rows)
    by_modality = {}
    for m in sorted(df["modality"].unique()):
        d = df[df["modality"] == m]
        coverage = (d["covered_critical_count"].sum() / d["gt_critical_count"].sum()) if d["gt_critical_count"].sum() > 0 else 0.0
        by_modality[m] = {
            "n": int(len(d)),
            "auto_score_100_mean": float(d["auto_score_100"].mean()),
            "llm_score_100_mean": float(d["llm_score_100"].mean()),
            "llm_score_5_mean": float(d["llm_score_5"].mean()),
            "high_fidelity_rate_pct": float(100.0 * (d["llm_score_100"] >= 80).sum() / len(d)),
            "excellent_rate_pct": float(100.0 * (d["llm_score_5"] >= 4).sum() / len(d)),
            "critical_finding_coverage_pct": float(100.0 * coverage),
            "contradiction_per_item_mean": float(d["contradiction_count"].mean()),
            "major_unsupported_per_item_mean": float(d["major_unsupported_count"].mean()),
        }
    overall_cov = (df["covered_critical_count"].sum() / df["gt_critical_count"].sum()) if df["gt_critical_count"].sum() > 0 else 0.0
    return {
        "overall": {
            "n": int(len(df)),
            "auto_score_100_mean": float(df["auto_score_100"].mean()),
            "llm_score_100_mean": float(df["llm_score_100"].mean()),
            "llm_score_5_mean": float(df["llm_score_5"].mean()),
            "high_fidelity_rate_pct": float(100.0 * (df["llm_score_100"] >= 80).sum() / len(df)),
            "excellent_rate_pct": float(100.0 * (df["llm_score_5"] >= 4).sum() / len(df)),
            "critical_finding_coverage_pct": float(100.0 * overall_cov),
            "contradiction_per_item_mean": float(df["contradiction_count"].mean()),
            "major_unsupported_per_item_mean": float(df["major_unsupported_count"].mean()),
        },
        "by_modality": by_modality,
    }


def pd_from_rows(rows: List[Dict]):
    import pandas as pd

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fidelity between GT and VLM-generated report text.")
    parser.add_argument("--ct-gt", default="cases\\ct_images_dict.json")
    parser.add_argument("--ct-pred", default="cases\\ct_images_dict_inferenced.json")
    parser.add_argument("--xray-gt", default="cases\\xray_images_dict.json")
    parser.add_argument("--xray-pred", default="cases\\xray_images_dict_inferenced.json")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_API_BASE", ""))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--api-keys", default=os.getenv("OPENAI_API_KEYS", ""))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output-dir", default="results\\fidelity_eval")
    args = parser.parse_args()

    keys = parse_api_keys(args.api_key, args.api_keys)
    if not keys:
        raise RuntimeError("Missing API key(s). Set --api-key/--api-keys or OPENAI_API_KEY/OPENAI_API_KEYS.")
    if not args.base_url:
        raise RuntimeError("Missing API base URL. Set --base-url or OPENAI_API_BASE.")
    base_url = normalize_base_url(args.base_url)
    clients = [OpenAI(api_key=k, base_url=base_url) for k in keys]

    ct_gt = json.loads(Path(args.ct_gt).read_text(encoding="utf-8"))
    ct_pr = json.loads(Path(args.ct_pred).read_text(encoding="utf-8"))
    xr_gt = json.loads(Path(args.xray_gt).read_text(encoding="utf-8"))
    xr_pr = json.loads(Path(args.xray_pred).read_text(encoding="utf-8"))

    ct_rows = modality_eval("ct", ct_gt, ct_pr, clients, args.model, args.workers)
    xr_rows = modality_eval("xray", xr_gt, xr_pr, clients, args.model, args.workers)
    rows = ct_rows + xr_rows
    summary = summarize(rows)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_json = out_dir / f"fidelity_rows_{ts}.json"
    rows_csv = out_dir / f"fidelity_rows_{ts}.csv"
    summary_json = out_dir / f"fidelity_summary_{ts}.json"

    rows_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    pd_from_rows(rows).to_csv(rows_csv, index=False, encoding="utf-8-sig")

    out_summary = {
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "total_items": len(rows),
        "ct_items": len(ct_rows),
        "xray_items": len(xr_rows),
        **summary,
        "rows_json": str(rows_json).replace("/", "\\"),
        "rows_csv": str(rows_csv).replace("/", "\\"),
    }
    summary_json.write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved: {summary_json}")
    print(f"Saved: {rows_csv}")


if __name__ == "__main__":
    main()
