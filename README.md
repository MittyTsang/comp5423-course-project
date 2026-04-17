# Medical AI Diagnostic Orchestrator with Vision Module (MAI-DxO-Vision)

## 1. Project Background

Microsoft introduced the **MAI-DxO (Medical AI Diagnostic Orchestrator)** framework in 2025, which leverages multiple Large Language Models (LLMs) acting as different clinical roles (e.g., hypothesis-driving physician, challenging specialist) forming a "virtual expert panel". This architecture demonstrates superior performance compared to single human physicians in text-only sequential diagnostic tasks.

**Key Challenge & Limitation:** The current open-source MAI-DxO implementation (`Open-MAI-Dx-Orchestrator`) is purely text-driven and lacks the ability to directly process critical visual information in real-world medical scenarios, such as chest X-rays and other medical imaging.

---

## 2. Project Core Objective

This project aims to **bridge this architectural gap by integrating a Vision Module into the existing open-source MAI-DxO text-based multi-agent framework**, upgrading it to support **multimodal inputs (clinical text records + medical images)** for comprehensive medical diagnostic intelligence.

Recognizing the absence of a perfect open-source dataset combining high-quality real medical images with complex interactive diagnostic scenarios, we innovatively propose and implement a **"Decoupled Evaluation Strategy"** that rigorously validates system **component usability** and **end-to-end connectivity** without compromising academic rigor.

---

## 3. Core Implementation Methodology

The project validation logic is strictly divided into two decoupled phases:

### Phase 1: Vision Component Development & Real-World Validation (Component-level Validation)

- **Objective:** Demonstrate that the vision module can accurately extract pathological features from real clinical medical images.
- **Datasets Used:** `MIMIC-CXR` and `CT-RATE` datasets (real chest X-rays / real chest CT scans + authentic radiologist reports)
- **Approach:** 
  - Feed real medical images into the vision module (e.g., Vision Language Models)
  - Generate text-based image analysis reports
  - Evaluate similarity against ground truth radiologist reports using NLP metrics (BLEU, ROUGE, etc.)

### Phase 2: Agent Integration & Robustness Validation (System-level Integration Testing)

- **Objective:** Validate the end-to-end pipeline: "visual input → text translation → multi-agent sequential reasoning → final diagnosis", and verify MAI-DxO's robustness to modality translation noise.
- **Datasets Used:** `MedQA` dataset (text-only clinical cases) + text-to-image generation models
- **Approach (Closed-loop Mock Testing):**
  1. Use a generative model to create synthetic medical images from MedQA clinical case descriptions
  2. Feed these synthetic images through the validated vision module to extract re-translated radiology reports
  3. Input the re-extracted reports along with clinical case information to the MAI-DxO agent group
  4. Evaluate whether MAI-DxO can reach correct diagnoses despite the visual-to-text translation noise
  5. Verify fidelity of synthetic images using: `Text_GT → (image generation model) → synthetic image → (vision module) → Text_generated → (similarity comparison)` → verify `Text_generated ≈ Text_GT`

---

## 4. Vision Module Overview

The **Vision Module** serves as the bridge between medical imaging and diagnostic reasoning:

- **Purpose:** Automatically converts medical images (chest X-rays, CTs, etc.) into detailed clinical text descriptions
- **Function:** Extracts and describes pathological findings, anatomical structures, and diagnostic observations from medical images
- **Integration:** Seamlessly feeds structured image analysis into the MAI-DxO framework alongside traditional clinical text records
- **Technology:** Leverages state-of-the-art Vision Language Models to ensure accurate and clinically relevant image interpretation

---

## 5. Installation & Setup

### System Requirements

- **Python:** 3.10 or higher
- **CUDA:** 11.8 or higher (for GPU support)
- **Memory:** 16GB GPU VRAM minimum (varies by model size)

### Vision Module Installation (Hulu-Med)

The vision module is built upon **Hulu-Med**, a transparent generalist medical vision-language model. Follow these steps to install:

#### Step 1: Clone Repository

```bash
# Clone the vision module repository
git clone https://github.com/ZJUI-AI4H/Hulu-Med.git
cd Hulu-Med
```

#### Step 2: Create Conda Environment

```bash
# Create a new conda environment with Python 3.10
conda create -n hulumed python=3.10
conda activate hulumed
```

#### Step 3: Install PyTorch and Dependencies

```bash
# PyTorch and torchvision for CUDA 11.8
pip install torch==2.4.0 torchvision==0.19.0 --extra-index-url https://download.pytorch.org/whl/cu118

# Flash-attn for optimized attention
pip install flash-attn==2.7.3 --no-build-isolation --upgrade

# Transformers and accelerate
pip install transformers==4.51.2 accelerate==1.7.0

# Video processing and image handling
pip install decord ffmpeg-python imageio opencv-python

# 3D medical image support (NIfTI format)
pip install nibabel
```

#### Step 4: Install Additional Dependencies

```bash
# Install remaining requirements
pip install -r requirements.txt
```

#### Optional: vLLM Installation (For Faster Inference)

For serving and high-throughput inference scenarios:

```bash
# Install from patched vLLM fork with vision support
VLLM_USE_PRECOMPILED=1 pip install git+https://github.com/jiangsongtao/vllm.git
pip install decord ffmpeg imageio
```

---

## 6. Quick Start Guide

### Using HuggingFace Transformers (Recommended)

#### Text-Only Example

```python
from transformers import AutoModelForCausalLM, AutoProcessor
import torch

model_path = "ZJU-AI4H/Hulu-Med-7B"

# Load model and processor
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype="bfloat16",
    device_map="auto",
    attn_implementation="flash_attention_2",
)

processor = AutoProcessor.from_pretrained(
    model_path,
    trust_remote_code=True
)

tokenizer = processor.tokenizer

# Create conversation
conversation = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Hello, I have a headache, what should I eat?"},
        ]
    }
]

# Process and generate
inputs = processor(
    conversation=conversation,
    return_tensors="pt",
    add_generation_prompt=True
)

inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v 
          for k, v in inputs.items()}

with torch.inference_mode():
    output_ids = model.generate(
        **inputs,
        do_sample=True,
        modals=['text'],
        temperature=0.6,
        max_new_tokens=4096,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )

outputs = processor.batch_decode(
    output_ids,
    skip_special_tokens=True,
    use_think=False
)[0].strip()
print(outputs)
```

#### 2D Medical Image Example

```python
from transformers import AutoModelForCausalLM, AutoProcessor
import torch

model_path = "ZJU-AI4H/Hulu-Med-7B"

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype="bfloat16",
    device_map="auto",
    attn_implementation="flash_attention_2",
)

processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

# Example: Analyze a chest X-ray
conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": {
                    "image_path": "./path/to/chest_xray.jpg",
                }
            },
            {
                "type": "text",
                "text": "Generate a detailed medical report for this chest X-ray image, including findings and impressions."
            },
        ]
    }
]

inputs = processor(
    conversation=conversation,
    add_system_prompt=True,
    add_generation_prompt=True,
    return_tensors="pt"
)

inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v 
          for k, v in inputs.items()}

if "pixel_values" in inputs:
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

output_ids = model.generate(**inputs, max_new_tokens=1024)
outputs = processor.batch_decode(
    output_ids,
    skip_special_tokens=True,
    use_think=False
)[0].strip()
print(outputs)
```

#### 3D Medical Image Example (CT/MRI)

```python
# Example: Analyze a 3D CT scan with NIfTI format
conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "3d",
                "3d": {
                    "image_path": "./path/to/ct_scan.nii",
                    "nii_num_slices": 180,
                    "nii_axis": 2,  # 0=sagittal, 1=coronal, 2=axial
                }
            },
            {
                "type": "text",
                "text": "Generate a medical report for this 3D CT scan."
            },
        ]
    }
]

inputs = processor(
    conversation=conversation,
    add_system_prompt=True,
    add_generation_prompt=True,
    return_tensors="pt"
)

inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v 
          for k, v in inputs.items()}

if "pixel_values" in inputs:
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

output_ids = model.generate(**inputs, max_new_tokens=1024)
outputs = processor.batch_decode(
    output_ids,
    skip_special_tokens=True,
    use_think=False
)[0].strip()
print(outputs)
```

---

## 7. Available Models

Hulu-Med provides multiple model variants:

| Model | Parameters | Base | HuggingFace |
|-------|-----------|------|------------|
| Hulu-Med-4B | 4B | Qwen3-VL-4B | [🤗 Link](https://huggingface.co/ZJU-AI4H/Hulu-Med-4B) |
| **Hulu-Med-7B** | 7B | Qwen2.5-7B | [🤗 Link](https://huggingface.co/ZJU-AI4H/Hulu-Med-7B) |
| Hulu-Med-14B | 14B | Qwen3-14B | [🤗 Link](https://huggingface.co/ZJU-AI4H/Hulu-Med-14B) |
| Hulu-Med-32B | 32B | Qwen2.5-32B | [🤗 Link](https://huggingface.co/ZJU-AI4H/Hulu-Med-32B) |

*Recommended: Start with Hulu-Med-7B for a good balance between performance and resource requirements*

---

## 8. Project Structure

```
comp5423-course-project/
├── README.md              # Chinese version
├── README_EN.md          # English version (this file)
├── vision_module/        # Vision Module Integration
│   ├── Hulu-Med/        # Hulu-Med model and inference code
│   └── inference.py     # Custom inference wrapper
├── mai_dx/              # MAI-DxO Framework
├── cases/               # Test cases and examples
├── results/             # Evaluation results
└── MedQA/              # MedQA dataset files
```

---

## 9. Citation

If you use this multimodal diagnostic system in your research, please cite:

```bibtex
@misc{jiang2025hulumedtransparentgeneralistmodel,
      title={Hulu-Med: A Transparent Generalist Model towards Holistic Medical Vision-Language Understanding}, 
      author={Jiang, Songtao and Wang, Yuan and Song, Sibo and others},
      year={2025},
      eprint={2510.08668},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```

---

## 10. License

This project is released under the Apache 2.0 License. See [LICENSE](LICENSE) for details.

---

## 11. Contact & Support

For issues, questions, or contributions related to the vision module integration, please refer to the main project repository or create an issue in the GitHub repository.
