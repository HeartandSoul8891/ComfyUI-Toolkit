import os
import json
import torch
import numpy as np
from PIL import Image
import folder_paths
import comfy.sd
import comfy.utils

# Get the root loras directory from ComfyUI's folder paths
LORA_DIR = folder_paths.get_folder_paths("loras")[0]

def get_lora_structure():
    """Scans the loras folder and returns a list of 'Category/Character'."""
    if not os.path.exists(LORA_DIR):
        return ["None"]
    
    loras = []
    for category in os.listdir(LORA_DIR):
        cat_path = os.path.join(LORA_DIR, category)
        if os.path.isdir(cat_path):
            # Check if the category folder contains subdirectories (Structured)
            subdirs = [d for d in os.listdir(cat_path) if os.path.isdir(os.path.join(cat_path, d))]
            
            if subdirs:
                # Structured: Category/Character
                for character in subdirs:
                    char_path = os.path.join(cat_path, character)
                    has_model = any(f.endswith(".safetensors") for f in os.listdir(char_path))
                    if has_model:
                        loras.append(f"{category}/{character}")
            else:
                # Flat: Category contains .safetensors files directly
                for f in os.listdir(cat_path):
                    if f.endswith(".safetensors"):
                        name_without_ext = os.path.splitext(f)[0]
                        loras.append(f"{category}/{name_without_ext}")
                        
    return ["None"] + sorted(loras)

def load_metadata(lora_path):
    """Reads the lightweight metadata.json we created in AI-Lab."""
    json_path = os.path.join(lora_path, "metadata.json")
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def pil_to_tensor(img):
    """Converts a PIL Image to a ComfyUI IMAGE tensor."""
    img = img.convert("RGB")
    img_np = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np)[None,]

class ToolkitLoraLoader:
    """
    Loads a LoRA from structured Category/Character folders OR flat files.
    Automatically outputs the profile picture and its associated prompt.
    """
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "lora_selection": (get_lora_structure(),),
                "lora_strength": ("FLOAT", {"default": 0.8, "min": -10.0, "max": 10.0, "step": 0.01}),
                "clip_strength": ("FLOAT", {"default": 0.8, "min": -10.0, "max": 10.0, "step": 0.01}),
            },
            "optional": {
                "override_preview": ("STRING", {"default": "", "placeholder": "filename.webp (optional)"}),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP", "IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "preview_image", "prompt", "negative_prompt")
    FUNCTION = "load_lora"
    CATEGORY = "Toolkit"

    def load_lora(self, model, clip, lora_selection, lora_strength, clip_strength, override_preview=""):
        if lora_selection == "None":
            dummy_img = torch.zeros(1, 512, 512, 3)
            return (model, clip, dummy_img, "", "")

        category, lora_name = lora_selection.split("/", 1)
        
        # Check if it's a directory (Structured) or a file (Flat)
        dir_path = os.path.join(LORA_DIR, category, lora_name)
        file_path = os.path.join(LORA_DIR, category, lora_name + ".safetensors")
        
        prompt = ""
        neg_prompt = ""
        img_tensor = torch.zeros(1, 512, 512, 3) # Default black image
        lora_full_path = None
        
        if os.path.isdir(dir_path):
            # --- STRUCTURED LoRA (with metadata, gallery, etc.) ---
            lora_path = dir_path
            safetensors_files = [f for f in os.listdir(lora_path) if f.endswith(".safetensors")]
            if not safetensors_files:
                raise FileNotFoundError(f"No .safetensors file found in {lora_path}")
            lora_full_path = os.path.join(lora_path, safetensors_files[0])

            # Load Metadata and Preview Image
            metadata = load_metadata(lora_path)
            profile_image_name = metadata.get("profile_image", "")
            gallery = metadata.get("gallery", [])

            target_image_name = override_preview.strip() if override_preview.strip() else profile_image_name
            
            if target_image_name:
                img_path = os.path.join(lora_path, target_image_name)
                if os.path.exists(img_path):
                    try:
                        pil_img = Image.open(img_path)
                        img_tensor = pil_to_tensor(pil_img)
                        for item in gallery:
                            if item.get("filename") == target_image_name:
                                prompt = item.get("prompt", "")
                                neg_prompt = item.get("negative_prompt", "")
                                break
                    except Exception as e:
                        print(f"[Toolkit LoRA Loader] Error loading image {img_path}: {e}")
            else:
                if gallery:
                    first_img = gallery[0].get("filename")
                    if first_img:
                        img_path = os.path.join(lora_path, first_img)
                        if os.path.exists(img_path):
                            pil_img = Image.open(img_path)
                            img_tensor = pil_to_tensor(pil_img)
                            prompt = gallery[0].get("prompt", "")
                            neg_prompt = gallery[0].get("negative_prompt", "")
                            
        elif os.path.isfile(file_path):
            # --- FLAT LoRA (Standard ComfyUI LoRA) ---
            lora_full_path = file_path
        else:
            raise FileNotFoundError(f"Could not find LoRA directory or file for: {lora_selection}")

        # 1. Load the LoRA weights into memory as a dictionary
        lora = comfy.utils.load_torch_file(lora_full_path, safe_load=True)

        # 2. Apply the LoRA dictionary to the model and clip
        model_lora, clip_lora = comfy.sd.load_lora_for_models(
            model, clip, lora, lora_strength, clip_strength
        )

        return (model_lora, clip_lora, img_tensor, prompt, neg_prompt)