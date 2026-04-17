# Vision Module Report

## Overview

The vision module serves as the bridge between medical imaging and the multi-agent diagnostic reasoning framework. It automatically converts medical images (CT scans, chest X-rays) into structured clinical text descriptions, enabling the MAI-DxO system to process multimodal inputs.

## Core Implementation

**Multimodal Vision-Language Model**: [Hulu-Med](https://github.com/ZJUI-AI4H/Hulu-Med)

**Input**: Medical images (CT-RATE, MIMIC-CXR datasets) + clinical prompts  
**Output**: Findings descriptions in clinical text format

**Key Capability**: The vision module generates natural language descriptions of radiological findings from medical images, capturing anatomical structures and pathological observations.

---

## Task 1: Model Selection & Evaluation

The Hulu-Med paper (Jiang et al., 2025) already demonstrates the base model's strong capability in medical text understanding, achieving state-of-the-art results across multiple medical benchmarks:

**Original Paper Results (Medical Text Benchmarks)**:
- **Hulu-Med-14B**: MedQA 78.1%, MMLU-Med 83.3%, MedMCQA 70.4%
- **Hulu-Med-7B**: MedQA 73.5%, MMLU-Med 79.5%, MedMCQA 67.6%

Building on this foundation, we conducted a specialized study to evaluate both models' (7B, 14B) performance on the specific task of **medical report findings generation**. This analysis determines which model variant provides optimal performance-to-resource efficiency for integration into the MAI-DxO framework.

### Evaluation Metrics

**Three complementary metrics were used to assess description quality:**

#### 1. ROUGE (Recall-Oriented Understudy for Gisting Evaluation)
Measures how well the model captures medical vocabulary and phrase structures from reference reports.
- **ROUGE-1**: Single word recall (e.g., "nodule", "effusion")
- **ROUGE-2**: Two-word phrase recall (e.g., "ground glass")
- **ROUGE-L**: Sentence structure and word order consistency

#### 2. BLEU-4 (Bilingual Evaluation Understudy)
Measures precision of 4-gram phrase matching. Evaluates whether the model's phrasing aligns with expert medical writing patterns.
- Highly stringent metric; typical values 0.01-0.20 for free-text generation
- Expects exact 4-word sequence matches with reference text

#### 3. BERTScore (Semantic Similarity)
Measures semantic equivalence using Bio_ClinicalBERT embeddings. Captures clinical meaning beyond literal word matching.
- Example: "Heart size is normal" vs "No cardiomegaly" → BERTScore recognizes equivalence despite zero word overlap
- **Most reliable for medical text**; typical excellent performance > 0.75

### Benchmarking Results

| Metric | Hulu-Med-7B | Hulu-Med-14B | Improvement |
|--------|-------------|--------------|-------------|
| **ROUGE-1 F1** | 0.2297 | 0.3084 | +34.2% |
| **ROUGE-2 F1** | 0.0444 | 0.0784 | +76.6% |
| **ROUGE-L F1** | 0.1347 | 0.1999 | +48.5% |
| **BLEU-4** | 0.0221 | 0.0545 | +146.6% |
| **BERTScore F1** | 0.7393 | 0.7613 | +2.98% |


**Key Findings:**
1. **Hulu-Med-14B demonstrates strong semantic understanding** with BERTScore of 0.7613, confirming the base model's medical concept understanding capability extends to report generation
2. **ROUGE-1 improvement to 0.3084** (34.2% over 7B) validates 14B's superiority in lexical recall for medical terminology
3. **ROUGE-2 improvement to 0.0784** shows nearly doubled phrase-level accuracy, exceeding the "good" threshold
4. **ROUGE-L improvement to 0.1999** demonstrates superior sentence structure consistency
5. **14B model achieves 2.4x improvement in BLEU-4** (0.0545 vs 0.0221), indicating substantially better compliance with expert medical phrasing patterns

**Conclusion**: For the specific task of medical report generation, **Hulu-Med-14B provides optimal performance within practical computational constraints**, offering significantly better findings descriptions compared to the 7B variant while maintaining reasonable inference efficiency. This validates 14B as the appropriate choice for the vision module.

---

## Task 2: Image-to-Text Generation Pipeline

After model selection, the second task involved implementing the actual vision module pipeline that processes medical images into clinical descriptions.

### Pipeline Architecture

**Input**: Medical images (CT scans or chest X-rays) received from the MAI-DxO agent

**Processing**: 
- Images are fed into Hulu-Med-14B with clinical reasoning prompts
- Model generates detailed Findings descriptions
- Output is structured as professional clinical text

**Output**: Text-based findings descriptions that integrate seamlessly with the multi-agent diagnostic framework

### Integration Points

The vision module accepts image inputs from two sources:
1. **CT images**: CT-RATE dataset for automated finding generation
2. **Chest X-rays**: MIMIC-CXR dataset for automated finding generation

Generated descriptions become inputs to the MAI-DxO multi-agent orchestrator for downstream diagnostic reasoning.

---

## Summary

The vision module successfully demonstrates:
- ✅ **Strong descriptive capability**: Hulu-Med-14B achieves excellent semantic alignment (BERTScore 0.7613)
- ✅ **Efficient model selection**: 14B provides optimal performance-to-resource ratio vs 7B  
- ✅ **Functional pipeline**: Successfully generates clinical findings from medical images for integration with MAI-DxO framework
