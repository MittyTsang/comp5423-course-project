"""
MAI-DxO Batch Diagnosis System
Professional medical diagnosis processing with file-based case management
"""
import os
import json
import argparse
import concurrent.futures
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Configuration
CASES_DIR = Path("cases")
RESULTS_DIR = Path("results")
DETAILED_DIR = RESULTS_DIR / "detailed"
SUMMARY_DIR = RESULTS_DIR / "summary"

# Ensure directories exist
for directory in [CASES_DIR, RESULTS_DIR, DETAILED_DIR, SUMMARY_DIR]:
    directory.mkdir(exist_ok=True)

def normalize_base_url(raw_base: str) -> str:
    base = raw_base.strip().rstrip("/")
    if base.endswith("/v1"):
        return base
    return base + "/v1"


def parse_api_keys(args_api_key: Optional[str], args_api_keys: Optional[str]) -> List[str]:
    keys: List[str] = []
    if args_api_keys:
        keys.extend([k.strip() for k in args_api_keys.split(",") if k.strip()])
    if args_api_key:
        keys.insert(0, args_api_key.strip())
    deduped: List[str] = []
    seen = set()
    for key in keys:
        if key not in seen:
            seen.add(key)
            deduped.append(key)
    return deduped


def extract_keyword_sentences(text: str, keywords: List[str], limit: int = 3) -> List[str]:
    """Extract up to `limit` sentences containing any keyword."""
    if not text:
        return []
    lowered = text.lower()
    has_keyword = any(k.lower() in lowered for k in keywords)
    if not has_keyword:
        return []
    # Simple sentence split robust enough for this use case.
    sentences = re.split(r'(?<=[\.\!\?\n])\s+', text)
    hits: List[str] = []
    for s in sentences:
        s_lower = s.lower()
        if any(k.lower() in s_lower for k in keywords):
            hits.append(s.strip())
            if len(hits) >= limit:
                break
    if not hits:
        return [text[:220].strip()]
    return hits


def analyze_modality_usage(case_data: Dict, result: "DiagnosisResult") -> Dict:
    """Heuristic modality usage tracing for CT and X-ray signals."""
    ct_keywords = ["ct", "computed tomography", "tomography"]
    xray_keywords = ["x-ray", "xray", "radiograph", "chest film", "plain film"]

    full_text = f"{case_data.get('initial_info', '')}\n{case_data.get('full_case_details', '')}"

    hypothesis = result.hypothesis_result or ""
    test_chooser = result.test_chooser_result or ""
    final_diag = result.final_diagnosis or ""
    judge = result.judge_evaluation or ""

    def modality_block(name: str, keywords: List[str]) -> Dict:
        in_case = any(k in full_text.lower() for k in [kw.lower() for kw in keywords])
        in_hypothesis = any(k in hypothesis.lower() for k in [kw.lower() for kw in keywords])
        in_test_chooser = any(k in test_chooser.lower() for k in [kw.lower() for kw in keywords])
        in_final = any(k in final_diag.lower() for k in [kw.lower() for kw in keywords])
        in_judge = any(k in judge.lower() for k in [kw.lower() for kw in keywords])

        used_in_reasoning = in_hypothesis or in_test_chooser or in_final or in_judge

        return {
            "modality": name,
            "mentioned_in_case": in_case,
            "mentioned_in_hypothesis": in_hypothesis,
            "mentioned_in_test_chooser": in_test_chooser,
            "mentioned_in_final_diagnosis": in_final,
            "mentioned_in_judge": in_judge,
            "likely_used_in_reasoning": used_in_reasoning,
            "evidence": {
                "case_snippets": extract_keyword_sentences(full_text, keywords, limit=3),
                "hypothesis_snippets": extract_keyword_sentences(hypothesis, keywords, limit=2),
                "test_chooser_snippets": extract_keyword_sentences(test_chooser, keywords, limit=2),
                "final_diagnosis_snippets": extract_keyword_sentences(final_diag, keywords, limit=2),
            },
        }

    ct_block = modality_block("ct", ct_keywords)
    xray_block = modality_block("xray", xray_keywords)

    return {
        "ct": ct_block,
        "xray": xray_block,
        "summary": {
            "ct_used": ct_block["likely_used_in_reasoning"],
            "xray_used": xray_block["likely_used_in_reasoning"],
            "both_used": ct_block["likely_used_in_reasoning"] and xray_block["likely_used_in_reasoning"],
        },
    }


def get_output_dirs(results_root: Path, results_subdir: str = "") -> tuple[Path, Path, Path]:
    base = results_root / results_subdir if results_subdir else results_root
    detailed = base / "detailed"
    summary = base / "summary"
    for directory in [results_root, base, detailed, summary]:
        directory.mkdir(parents=True, exist_ok=True)
    return base, detailed, summary


class DiagnosisResult:
    """Structured container for diagnosis results"""
    
    def __init__(self, case_id: str, source_case_file: Optional[str] = None, model: str = "gpt-4o-mini"):
        self.case_id = case_id
        self.timestamp = datetime.now().isoformat()
        self.source_case_file = source_case_file
        self.model = model
        self.hypothesis_result = ""
        self.test_chooser_result = ""
        self.final_diagnosis = ""
        self.judge_evaluation = ""
        self.token_usage = {
            "hypothesis": 0,
            "test_chooser": 0,
            "final_diagnosis": 0,
            "judge": 0,
            "total": 0
        }
        self.ground_truth = ""
        self.accuracy_score = 0
        self.imaging_usage = {}
        self.case_snapshot = {}
        
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        return {
            "case_id": self.case_id,
            "timestamp": self.timestamp,
            "source_case_file": self.source_case_file,
            "model": self.model,
            "ground_truth": self.ground_truth,
            "hypothesis_result": self.hypothesis_result,
            "test_chooser_result": self.test_chooser_result,
            "final_diagnosis": self.final_diagnosis,
            "judge_evaluation": self.judge_evaluation,
            "token_usage": self.token_usage,
            "accuracy_score": self.accuracy_score,
            "imaging_usage": self.imaging_usage,
            "case_snapshot": self.case_snapshot,
        }


def load_case(case_file: Path) -> Dict:
    """Load a single case from JSON file"""
    with open(case_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def list_cases(cases_dir: Path = CASES_DIR) -> List[Path]:
    """List all available case files"""
    return sorted(cases_dir.glob("*.json"))


def run_hypothesis_agent(client: OpenAI, case_data: Dict, result: DiagnosisResult, model: str) -> str:
    """Execute Dr. Hypothesis agent"""
    prompt = f"""You are Dr. Hypothesis, responsible for maintaining the differential diagnosis list.

Case Information:
{case_data['initial_info']}

Provide:
1. Top 3 differential diagnoses with:
   - Diagnosis name
   - Probability estimate (%)
   - Supporting evidence
2. Key information needed for further evaluation

Be professional and concise."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are an experienced clinical physician."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=600,
        temperature=0.7
    )
    
    result.hypothesis_result = response.choices[0].message.content
    result.token_usage["hypothesis"] = response.usage.total_tokens
    
    return result.hypothesis_result


def run_test_chooser_agent(client: OpenAI, case_data: Dict, hypothesis_result: str, result: DiagnosisResult, model: str) -> str:
    """Execute Dr. Test-Chooser agent"""
    prompt = f"""You are Dr. Test-Chooser, responsible for selecting the most valuable diagnostic tests.

Case Information:
{case_data['initial_info']}

Initial Differential Diagnosis:
{hypothesis_result}

Recommend:
1. 2-3 most valuable diagnostic tests
2. Rationale for each test
3. Priority ranking

Consider cost-effectiveness."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a clinical diagnostics expert."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=500,
        temperature=0.7
    )
    
    result.test_chooser_result = response.choices[0].message.content
    result.token_usage["test_chooser"] = response.usage.total_tokens
    
    return result.test_chooser_result


def run_final_diagnosis(client: OpenAI, case_data: Dict, result: DiagnosisResult, model: str) -> str:
    """Generate final diagnosis based on complete case information"""
    prompt = f"""You are the attending physician with complete examination results.

Initial Information:
{case_data['initial_info']}

Complete Case Details:
{case_data['full_case_details']}

Provide:
1. Final diagnosis
2. Diagnostic basis (history + physical exam + investigations)
3. Disease staging/severity (if applicable)
4. Treatment recommendations (brief)
5. Prognosis assessment

Be professional and systematic."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a senior attending physician."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=800,
        temperature=0.6
    )
    
    result.final_diagnosis = response.choices[0].message.content
    result.token_usage["final_diagnosis"] = response.usage.total_tokens
    
    return result.final_diagnosis


def run_judge_evaluation(client: OpenAI, case_data: Dict, final_diagnosis: str, result: DiagnosisResult, model: str) -> str:
    """Evaluate diagnostic accuracy"""
    prompt = f"""You are a medical review expert.

Ground Truth Diagnosis: {case_data['ground_truth']}

AI-Generated Diagnosis:
{final_diagnosis}

Evaluate using a 5-point scale:
5 - Completely correct, precise diagnosis
4 - Mostly correct, minor details differ
3 - Partially correct
2 - Wrong diagnostic direction
1 - Completely incorrect

Provide:
1. Score (1-5)
2. Justification
3. Strengths of AI diagnosis
4. Weaknesses (if any)

Be objective and professional."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a rigorous medical evaluation expert."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=500,
        temperature=0.5
    )
    
    result.judge_evaluation = response.choices[0].message.content
    result.token_usage["judge"] = response.usage.total_tokens
    result.ground_truth = case_data['ground_truth']
    
    # Extract score from evaluation
    score_text = result.judge_evaluation.lower()
    parsed_score = None
    patterns = [
        r"score\W*([1-5])\b",
        r"\b([1-5])\s*/\s*5\b",
        r"\b([1-5])\s*points?\b",
    ]
    for p in patterns:
        m = re.search(p, score_text)
        if m:
            parsed_score = int(m.group(1))
            break
    result.accuracy_score = parsed_score if parsed_score is not None else 0
    
    return result.judge_evaluation


def process_case(client: OpenAI, case_file: Path, model: str, verbose: bool = True) -> DiagnosisResult:
    """Process a single case through the complete diagnosis pipeline"""
    case_id = case_file.stem
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"Processing Case: {case_id}")
        print(f"{'='*80}")
    
    # Load case
    case_data = load_case(case_file)
    result = DiagnosisResult(case_id, source_case_file=str(case_file), model=model)
    result.case_snapshot = {
        "initial_info": case_data.get("initial_info", ""),
        "full_case_details": case_data.get("full_case_details", ""),
        "ground_truth": case_data.get("ground_truth", ""),
    }
    
    # Step 1: Hypothesis
    if verbose:
        print(f"\nStep 1: Dr. Hypothesis - Differential Diagnosis")
        print(f"{'-'*80}")
    
    hypothesis_result = run_hypothesis_agent(client, case_data, result, model)
    if verbose:
        print(hypothesis_result)
        print(f"\nTokens consumed: {result.token_usage['hypothesis']}")
    
    # Step 2: Test Chooser
    if verbose:
        print(f"\n{'='*80}")
        print(f"Step 2: Dr. Test-Chooser - Recommend Investigations")
        print(f"{'-'*80}")
    
    test_result = run_test_chooser_agent(client, case_data, hypothesis_result, result, model)
    if verbose:
        print(test_result)
        print(f"\nTokens consumed: {result.token_usage['test_chooser']}")
    
    # Step 3: Final Diagnosis
    if verbose:
        print(f"\n{'='*80}")
        print(f"Step 3: Final Diagnosis Based on Complete Information")
        print(f"{'-'*80}")
    
    final_diagnosis = run_final_diagnosis(client, case_data, result, model)
    if verbose:
        print(final_diagnosis)
        print(f"\nTokens consumed: {result.token_usage['final_diagnosis']}")
    
    # Step 4: Judge Evaluation
    if verbose:
        print(f"\n{'='*80}")
        print(f"Step 4: Judge - Accuracy Evaluation")
        print(f"{'-'*80}")
    
    judge_result = run_judge_evaluation(client, case_data, final_diagnosis, result, model)
    if verbose:
        print(judge_result)
        print(f"\nTokens consumed: {result.token_usage['judge']}")
    
    # Calculate total tokens
    result.token_usage["total"] = sum([
        result.token_usage["hypothesis"],
        result.token_usage["test_chooser"],
        result.token_usage["final_diagnosis"],
        result.token_usage["judge"]
    ])
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"Case Processing Complete")
        print(f"{'='*80}")
        print(f"Ground Truth: {result.ground_truth}")
        print(f"Accuracy Score: {result.accuracy_score}/5")
        print(f"Total Tokens: {result.token_usage['total']}")

    # Modality usage tracing for downstream comparison
    result.imaging_usage = analyze_modality_usage(case_data, result)
    
    return result


def save_detailed_result(result: DiagnosisResult, detailed_dir: Path):
    """Save detailed results to individual JSON file"""
    output_file = detailed_dir / f"{result.case_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
    return output_file


def save_summary_report(results: List[DiagnosisResult], summary_dir: Path):
    """Generate and save summary report for batch processing"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    summary_file = summary_dir / f"summary_{timestamp}.json"
    
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_cases": len(results),
        "model": results[0].model if results else "",
        "average_accuracy": sum(r.accuracy_score for r in results) / len(results) if results else 0,
        "total_tokens": sum(r.token_usage["total"] for r in results),
        "modality_usage": {
            "ct_used_cases": sum(1 for r in results if r.imaging_usage.get("summary", {}).get("ct_used")),
            "xray_used_cases": sum(1 for r in results if r.imaging_usage.get("summary", {}).get("xray_used")),
            "both_used_cases": sum(1 for r in results if r.imaging_usage.get("summary", {}).get("both_used")),
        },
        "cases": [
            {
                "case_id": r.case_id,
                "ground_truth": r.ground_truth,
                "model": r.model,
                "accuracy_score": r.accuracy_score,
                "tokens_used": r.token_usage["total"],
                "ct_used": r.imaging_usage.get("summary", {}).get("ct_used", False),
                "xray_used": r.imaging_usage.get("summary", {}).get("xray_used", False),
            }
            for r in results
        ]
    }
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    return summary_file


def main():
    """Main entry point with command-line interface"""
    parser = argparse.ArgumentParser(
        description="MAI-DxO Batch Diagnosis System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all cases
  python batch_diagnosis.py --all
  
  # Process all original cases and save to results/original_cases
  python batch_diagnosis.py --all --cases-dir cases/original_cases --results-subdir original_cases
  
  # Process specific case
  python batch_diagnosis.py --case case1_lung_cancer.json
  
  # Process multiple specific cases
  python batch_diagnosis.py --case case1.json case2.json
  
  # Quiet mode (no terminal output)
  python batch_diagnosis.py --all --quiet
        """
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Process all cases in the selected cases directory'
    )
    
    parser.add_argument(
        '--case',
        nargs='+',
        help='Process specific case file(s) by name'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress terminal output, only save to files'
    )
    parser.add_argument(
        '--cases-dir',
        default=str(CASES_DIR),
        help='Directory containing case JSON files (default: cases)'
    )
    parser.add_argument(
        '--results-dir',
        default=str(RESULTS_DIR),
        help='Root directory for outputs (default: results)'
    )
    parser.add_argument(
        '--results-subdir',
        default='',
        help='Optional output subdirectory under results-dir (e.g., original_cases)'
    )
    parser.add_argument(
        '--base-url',
        default=os.getenv("OPENAI_API_BASE", ""),
        help='OpenAI-compatible API base URL (e.g., https://api.xxx.com).'
    )
    parser.add_argument(
        '--api-key',
        default=os.getenv("OPENAI_API_KEY", ""),
        help='Single API key.'
    )
    parser.add_argument(
        '--api-keys',
        default=os.getenv("OPENAI_API_KEYS", ""),
        help='Comma-separated API keys for parallel case processing.'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=1,
        help='Parallel workers for case-level batching (default: 1).'
    )
    parser.add_argument(
        '--model',
        default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        help='Model name for all agent steps (default: gpt-4o-mini or OPENAI_MODEL).'
    )
    
    args = parser.parse_args()
    
    # Determine which cases to process
    selected_cases_dir = Path(args.cases_dir)
    results_root = Path(args.results_dir)
    output_base, detailed_dir, summary_dir = get_output_dirs(results_root, args.results_subdir)
    api_keys = parse_api_keys(args.api_key, args.api_keys)
    if not api_keys:
        print("Error: Missing API key. Set --api-key or --api-keys (or OPENAI_API_KEY/OPENAI_API_KEYS).")
        return
    if not args.base_url:
        print("Error: Missing API base URL. Set --base-url or OPENAI_API_BASE.")
        return
    normalized_base_url = normalize_base_url(args.base_url)
    clients = [OpenAI(api_key=k, base_url=normalized_base_url) for k in api_keys]

    if args.all:
        case_files = list_cases(selected_cases_dir)
        if not case_files:
            print(f"Error: No case files found in {selected_cases_dir} directory")
            print("Please create case files in JSON format")
            return
    elif args.case:
        case_files = [selected_cases_dir / case for case in args.case]
        # Validate files exist
        missing = [f for f in case_files if not f.exists()]
        if missing:
            print(f"Error: Case files not found: {[str(f) for f in missing]}")
            return
    else:
        parser.print_help()
        return
    
    # Process cases
    verbose = not args.quiet
    results = []
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"MAI-DxO Batch Diagnosis System")
        print(f"{'='*80}")
        print(f"Cases to process: {len(case_files)}")
        print(f"Cases directory: {selected_cases_dir}")
        print(f"Output directory: {output_base}")
        print(f"API keys: {len(api_keys)}")
        print(f"Workers: {args.workers}")
        print(f"Model: {args.model}")
    
    workers = max(1, args.workers)
    max_workers = min(workers, len(case_files), max(1, len(clients) * 4))
    case_verbose = verbose and max_workers == 1

    def run_case_job(index: int, case_file: Path):
        client = clients[index % len(clients)]
        result = process_case(client, case_file, model=args.model, verbose=case_verbose)
        return case_file, result

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(run_case_job, idx, case_file)
            for idx, case_file in enumerate(case_files)
        ]
        for future in concurrent.futures.as_completed(futures):
            try:
                case_file, result = future.result()
                results.append(result)
                output_file = save_detailed_result(result, detailed_dir)
                if verbose:
                    print(f"[done] {case_file.name} -> {output_file.name}")
            except Exception as e:
                print(f"\nError processing case: {str(e)}")
                continue
    
    # Save summary report
    if results:
        summary_file = save_summary_report(results, summary_dir)
        
        if verbose:
            print(f"\n{'='*80}")
            print(f"Batch Processing Complete")
            print(f"{'='*80}")
            print(f"Total cases processed: {len(results)}")
            print(f"Average accuracy: {sum(r.accuracy_score for r in results) / len(results):.2f}/5.0")
            print(f"Total tokens consumed: {sum(r.token_usage['total'] for r in results)}")
            print(f"Summary report saved to: {summary_file}")
    else:
        print("\nNo cases were successfully processed")


if __name__ == "__main__":
    main()
