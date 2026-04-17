import json
import pandas as pd
import numpy as np
import sys
import os
from rouge_score import rouge_scorer
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

# Dataset configuration
DATASET_CONFIG = {
    "ct": {
        "json_path": "/localdata/szhoubx/med_video/Hulu-Med/inference_results.json",
        "csv_path": "/localdata/szhoubx/urop/data/subset_train_reports.csv",
        "volume_key": "volume_name",
        "findings_col": "Findings_EN",
        "impression_col": "Impressions_EN",
    },
    "xray": {
        "json_path": "/localdata/szhoubx/med_video/Hulu-Med/images/x-ray_images_inference_results_14B.json",
        "csv_path": "/localdata/szhoubx/urop/data/mimic_cxr/metadata_train.csv",
        "volume_key": None,  # Will extract from image_path
        "findings_col": "findings",
        "impression_col": "impression",
        "image_path_col": "local_image_path",
    }
}

# Default dataset
DATASET_TYPE = "xray"  # Can be "ct" or "xray"

def extract_sections(text):
    """
    seperate the generated text into Findings and Impression sections based on common report structure.
    """
    text = text.strip()
    findings = ""
    impression = ""
    
    if "IMPRESSION:" in text:
        parts = text.split("IMPRESSION:")
        finding_part = parts[0]
        impression_part = parts[1]
        
        if "FINDINGS:" in finding_part:
            findings = finding_part.replace("FINDINGS:", "").strip()
        else:
            findings = finding_part.strip()
            
        impression = impression_part.strip()
    else:
        # Fallback
        if "FINDINGS:" in text:
            findings = text.replace("FINDINGS:", "").strip()
        else:
            findings = text
            
    return findings, impression

def evaluate_metrics(refs, preds, section_name):
    # 1. Calculate ROUGE (Rouge-1, Rouge-2, Rouge-L)
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    r1, r2, rl = [], [], []
    for ref, pred in zip(refs, preds):
        scores = scorer.score(str(ref), str(pred))
        r1.append(scores['rouge1'].fmeasure)
        r2.append(scores['rouge2'].fmeasure)
        rl.append(scores['rougeL'].fmeasure)
    print(f"ROUGE-1 F1:  {np.mean(r1):.4f}")
    print(f"ROUGE-2 F1:  {np.mean(r2):.4f}")
    print(f"ROUGE-L F1:  {np.mean(rl):.4f}")

    # 2. Calculate BLEU-4 (using nltk)
    smoothie = SmoothingFunction().method4
    bleu_scores = []
    for ref, pred in zip(refs, preds):
        ref_tokens = nltk.word_tokenize(str(ref).lower())
        pred_tokens = nltk.word_tokenize(str(pred).lower())
        if len(pred_tokens) > 0:
            score = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothie)
        else:
            score = 0.0
        bleu_scores.append(score)
    print(f"BLEU-4:      {np.mean(bleu_scores):.4f}")

    # 3. Calculate BERTScore (using medical bio-model for enhanced semantic comparison)
    print(f"Calculating BERTScore (this may take time as it could download models)...")
    # To prevent some long reports from exceeding BERT's maximum length (512), we employ forced truncation or model replacement
    try:
        # ClinicalBERT based on base, with 12 layers
        P, R, F1 = bert_score(preds, refs, lang="en", 
                              model_type="emilyalsentzer/Bio_ClinicalBERT", 
                              num_layers=12,
                              verbose=False,
                              rescale_with_baseline=False) 
        print(f"BERTScore F1: {F1.mean().item():.4f}")
    except Exception as e:
        print(f"Error when loading Bio_ClinicalBERT: ({str(e)}), fall back to roberta-base...")
        P, R, F1 = bert_score(preds, refs, lang="en", 
                              model_type="roberta-base", 
                              verbose=False)
        print(f"BERTScore F1: {F1.mean().item():.4f}")


def main():
    # Parse command line arguments
    if len(sys.argv) > 1:
        dataset_type = sys.argv[1].lower()
        if dataset_type not in DATASET_CONFIG:
            print(f"Error: Unknown dataset type '{dataset_type}'")
            print(f"Available options: {', '.join(DATASET_CONFIG.keys())}")
            sys.exit(1)
    else:
        dataset_type = DATASET_TYPE
    
    print(f"Using dataset: {dataset_type.upper()}")
    config = DATASET_CONFIG[dataset_type]
    
    json_path = config["json_path"]
    csv_path = config["csv_path"]
    findings_col = config["findings_col"]
    impression_col = config["impression_col"]
    
    # Check if files exist
    if not os.path.exists(json_path):
        print(f"Error: JSON file not found at {json_path}")
        sys.exit(1)
    if not os.path.exists(csv_path):
        print(f"Error: CSV file not found at {csv_path}")
        sys.exit(1)
    
    with open(json_path, "r", encoding='utf-8') as f:
        inference_data = json.load(f)
    
    df = pd.read_csv(csv_path)
    
    if dataset_type == "ct":
        # CT dataset: match by volume_name
        gt_dict = df.set_index('VolumeName').to_dict('index')
        ref_findings, pred_findings = [], []
        ref_impressions, pred_impressions = [], []
        
        matched_count = 0
        for item in inference_data:
            vol_name = item.get("volume_name")
            output_text = item.get("output", "")
            
            if vol_name in gt_dict:
                gen_find, gen_imp = extract_sections(output_text)
                
                # Get ground truth
                gt_find = str(gt_dict[vol_name].get(findings_col, ""))
                gt_imp = str(gt_dict[vol_name].get(impression_col, ""))
                
                ref_findings.append(gt_find)
                pred_findings.append(gen_find)
                
                ref_impressions.append(gt_imp)
                pred_impressions.append(gen_imp)
                
                matched_count += 1
        
        print(f"Matched {matched_count} CT samples\n")
        
    elif dataset_type == "xray":
        # X-ray dataset: match by image name extracted from path
        # Create a lookup dict from image name to ground truth
        gt_dict = {}
        for _, row in df.iterrows():
            image_path = row.get("local_image_path", "")
            # Extract image name (e.g., "img_0" from "extracted_mimic_cxr/images/img_0.png")
            if image_path:
                image_name = os.path.splitext(os.path.basename(image_path))[0]
                gt_dict[image_name] = row
        
        ref_findings, pred_findings = [], []
        ref_impressions, pred_impressions = [], []
        
        matched_count = 0
        for img_name, output_text in inference_data.items():
            # The JSON keys are image names like "img_0", "img_1", etc.
            if img_name in gt_dict:
                gen_find, gen_imp = extract_sections(output_text)
                
                # Get ground truth
                gt_row = gt_dict[img_name]
                gt_find = str(gt_row.get(findings_col, ""))
                gt_imp = str(gt_row.get(impression_col, ""))
                
                ref_findings.append(gt_find)
                pred_findings.append(gen_find)
                
                ref_impressions.append(gt_imp)
                pred_impressions.append(gen_imp)
                
                matched_count += 1
        
        print(f"Matched {matched_count} X-ray samples\n")
    
    if len(ref_findings) == 0:
        print("Error: No matching data found. Please check the data files and configuration.")
        sys.exit(1)
    
    print("=" * 50)
    print("FINDINGS SECTION EVALUATION")
    print("=" * 50)
    evaluate_metrics(ref_findings, pred_findings, "FINDINGS")
    
    print("\n" + "=" * 50)
    print("IMPRESSIONS SECTION EVALUATION")
    print("=" * 50)
    evaluate_metrics(ref_impressions, pred_impressions, "IMPRESSIONS")

if __name__ == "__main__":
    main()
