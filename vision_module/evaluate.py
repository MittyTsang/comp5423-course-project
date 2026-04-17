from transformers import AutoModelForCausalLM, AutoProcessor
import torch
import os
from pathlib import Path
import pandas as pd
import re
import json

model_path = "ZJU-AI4H/Hulu-Med-14B"

# --- Paths ---
csv_path = "/localdata/szhoubx/urop/data/subset_train_reports.csv"
base_volume_path = "/localdata/szhoubx/urop/data/ct-rate/data_volumes/dataset"
output_json_path = "/localdata/szhoubx/med_video/Hulu-Med/comp5423-course-project/vision_module/evaluate_results.json"

# Load CSV data
df = pd.read_csv(csv_path)
results = []

# Load model and processor (once, before processing all volumes)
print("Loading the model...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

# Enable gradient checkpointing to save memory
model.gradient_checkpointing_enable()
model.eval()

# --- MONKEY PATCH: Chunked Image Encoding to avoid OOM ---
original_encode_images = model.encode_images

# Create a wrapper for encode_images using types.MethodType
def chunked_encode_images(self, pixel_values, grid_sizes, merge_sizes=None, **kwargs):
    patches_per_image = grid_sizes.prod(dim=1).tolist()
    
    # Split the inputs per image
    pixel_value_chunks = pixel_values.split(patches_per_image, dim=0)
    grid_size_chunks = grid_sizes.split(1, dim=0)
    
    if merge_sizes is not None:
        merge_size_chunks = merge_sizes.split(1, dim=0)
    else:
        merge_size_chunks = [None] * len(grid_size_chunks)
        
    outputs = []
        
    for i, (pv, gs, ms) in enumerate(zip(pixel_value_chunks, grid_size_chunks, merge_size_chunks)):
        # Provide device of the vision encoder
        device = next(self.get_model().get_vision_encoder().parameters()).device
        
        pv = pv.to(device)
        gs = gs.to(device)
        if ms is not None:
            ms = ms.to(device)
            
        with torch.no_grad():
            # Process one image through original encode_images
            out = original_encode_images(pixel_values=pv, grid_sizes=gs, merge_sizes=ms, **kwargs)
            
            # Keep on CPU to save GPU memory until LLM needs it
            outputs.append(out.to("cpu"))
            
        del pv, gs, ms, out
        torch.cuda.empty_cache()
        
    # Bring back to vision device or let LLM hooks move it
    device = next(self.get_model().get_vision_encoder().parameters()).device
    return torch.cat(outputs, dim=0).to(device)

import types
model.encode_images = types.MethodType(chunked_encode_images, model)
# ---------------------------------------------------------

processor = AutoProcessor.from_pretrained(
    model_path,
    trust_remote_code=True
)

print(f"Loaded {len(df)} volumes from CSV, starting batch processing...\n")

# Process each volume in CSV
for idx, row in df.iterrows():
    volume_name = row['VolumeName']
    clinical_info = row['ClinicalInformation_EN']
    technique = row['Technique_EN']
    
    # Extract base name from volume name (e.g., train_1_a_1.nii.gz -> train_1_a)
    match = re.match(r'(.*?)_\d+\.nii\.gz$', volume_name)
    volume_base_name = match.group(1) if match else volume_name.replace('.nii.gz', '')
    
    # Parse the volume path structure
    parts = volume_base_name.split('_')
    if len(parts) < 2 or parts[0] not in ['train', 'test', 'val']:
        print(f"Warning: Cannot parse volume format {volume_base_name}, skipping.")
        continue
    
    split_type = parts[0]
    group_num = parts[1]
    sub_group = '_'.join(parts[2:])
    
    # Construct image directory path
    image_dir = os.path.join(
        base_volume_path,
        split_type,
        f"{split_type}_{group_num}",
        f"{split_type}_{group_num}_{sub_group}"
    )
    
    print(f"\n{'='*60}")
    print(f"Processing [{idx+1}/{len(df)}]: {volume_name}")
    print(f"Image Directory: {image_dir}")
    
    # Clear GPU memory before processing
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()
            
    if not os.path.exists(image_dir):
        print(f"Error: Image directory does not exist, skipping.")
        continue

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
    image_files = sorted([
        os.path.join(image_dir, f) 
        for f in os.listdir(image_dir) 
        if os.path.isfile(os.path.join(image_dir, f)) and 
        Path(f).suffix.lower() in image_extensions
    ])
    
    if not image_files:
        print(f"Warning: No images found in {image_dir}, skipping.")
        continue
        
    print(f"Found {len(image_files)} images, preparing batch input...")
    
    # --- MULTI-IMAGE BATCH INPUT ---
    content = []
    for img_path in image_files:
        content.append({
            "type": "image",
            "image": {
                "image_path": img_path,
            }
        })

    prompt_template = (
        "You are an expert thoracic radiologist. Write a comprehensive radiology report (Findings and Impression) for the provided chest CT scan." 
        "Instructions:" 
        "Strictly follow the systematic reporting style shown in the example below (evaluate trachea, mediastinum, lungs, upper abdomen, and bones sequentially)." 
        "Pay attention to the clinical information and the CT technique provided." 
        "=== EXAMPLE 1===" 
        "Clinical Information: Dry cough."
        "Technique: Before IVKM could be given, sections were taken in the axial plan and reconstruction was performed at the workstation."
        "FINDINGS:"
        "Trachea and both main bronchi are open. No occlusive pathology was detected in the trachea and both main bronchi. There is minimal bronchiectasis in the central parts of both lungs. No mass or infiltrative lesion was detected in both lungs. There are minimal pleuroparenchymal sequelae changes at the apex of both lungs. Mediastinal structures cannot be evaluated optimally because contrast material is not given. As far as can be observed: Heart contour and size are normal. No pleural or pericardial effusion was detected. Mediastinal main vascular structures are normal. There is a millimetric atheroma plaque in the aortic arch. There are no pathologically enlarged lymph nodes in the mediastinum and hilar regions. No pathological wall thickness increase was observed in the esophagus within the sections. No upper abdominal free fluid-collection was detected in the sections. No enlarged lymph nodes in pathological dimensions were observed. There is a stone with a diameter of 3 mm in the upper pole of the left kidney. Rotascoliosis is observed in the thoracic vertebrae with the opening facing left, and there is an appearance of posterior fixation material in the thoracic vertebrae."
        "IMPRESSION:"
        "Minimal bronchiectasis in the central segments of both lungs. Minimal pleuroparenchymal sequelae changes in the apex of both lungs.  Left nephrolithiasis."
        "================"
        "Now, generate the report for the current patient, you don't have to follow the exact wording of the examples, but you should follow the same systematic style and structure. Pay attention to the clinical information and technique provided below."
        "Clinical Information: {clinical_info}"
        "Technique: {technique}"
        "Your output should begin with:"
        "FINDINGS: ... "
        "IMPRESSION: .. "
    )

    # Add text prompt at the end
    content.append({
        "type": "text",
        "text": prompt_template.format(clinical_info=clinical_info, technique=technique)  
    })

    conversation = [
        {
            "role": "user",
            "content": content
        }
    ]

    inputs = processor(
        conversation=conversation,
        add_system_prompt=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    # Smart device placement - let sequential handle GPU distribution
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    
    inputs = {k: v.cuda(0) if isinstance(v, torch.Tensor) else v 
              for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=1024, use_cache=False, do_sample=False)
        
    outputs_no_think = processor.batch_decode(
        output_ids, 
        skip_special_tokens=True,
        use_think=False  
    )[0].strip()
    
    print("\nGenerated Report:")
    print(outputs_no_think)
    print(f"{'='*60}\n")
    
    results.append({
        "path": image_dir,
        "volume_name": volume_name,
        "output": outputs_no_think,
        "num_images": len(image_files)
    })
    
    # Save incrementally or at the end
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        
    del inputs, output_ids
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()

print(f"\nAll results saved to: {output_json_path}")
print(f"Total volumes processed: {len(results)}")