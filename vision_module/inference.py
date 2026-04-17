from transformers import AutoModelForCausalLM, AutoProcessor
import torch
import os
from pathlib import Path
import pandas as pd
import re
import json
from PIL import Image
import numpy as np

model_path = "ZJU-AI4H/Hulu-Med-14B"

# Directory paths
image_dir = "/localdata/szhoubx/med_video/Hulu-Med/images/ct_images"
output_json_path = "/localdata/szhoubx/med_video/Hulu-Med/images/ct_images_inference_results.json"

# Initialize results dict
results = {}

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
model.eval()  # Set to eval mode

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

# Get all image files from the directory
image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff'}
if not os.path.exists(image_dir):
    print(f"Error: Image directory does not exist: {image_dir}")
    exit(1)

image_files = sorted([
    f for f in os.listdir(image_dir) 
    if os.path.isfile(os.path.join(image_dir, f)) and 
    Path(f).suffix.lower() in image_extensions
])

print(f"Found {len(image_files)} images in {image_dir}, starting processing...\n")

for idx, img_filename in enumerate(image_files):
    img_path = os.path.join(image_dir, img_filename)
    # Extract file name without extension to use as dict key
    file_key = Path(img_filename).stem
    
    print(f"\n{'='*60}")
    print(f"Processing [{idx+1}/{len(image_files)}]: {img_filename}")
    
    # Clear GPU memory before processing
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()

    content = [
        {
            "type": "image",
            "image": {
                "image_path": img_path,
            }
        }
    ]

    prompt_text = (
        "You are an expert AI assistant. Please describe the provided medical image in detail. "
        "Focus purely on observable physical features, structures, anatomy, or densities, but DO NOT "
        "provide any medical diagnosis, interpretation, or clinical judgment."
    )

    # Add text prompt at the end
    content.append({
        "type": "text",
        "text": prompt_text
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
    
    # Move inputs to GPU 0, sequential device_map will distribute processing
    inputs = {k: v.cuda(0) if isinstance(v, torch.Tensor) else v 
              for k, v in inputs.items()}

    # Generate with no_grad context for inference
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=1024, use_cache=False, do_sample=False)
    outputs_no_think = processor.batch_decode(
        output_ids, 
        skip_special_tokens=True,
        use_think=False  
    )[0].strip()
    
    print("\nGenerated description:")
    print(outputs_no_think)
    print(f"{'='*60}\n")
    
    # Save result to dict using file name as key
    results[file_key] = outputs_no_think
    
    # Clear GPU memory after each sample on all devices
    del inputs, output_ids
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()

# Save all results to JSON file
with open(output_json_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\nAll results saved to: {output_json_path}")
print(f"Total images processed: {len(results)}")