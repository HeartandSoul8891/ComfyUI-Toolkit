import os
import json
import torch
import numpy as np
from PIL import Image
import folder_paths
import comfy.sd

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
            for character in os.listdir(cat_path):
                char_path = os.path.join(cat_path, character)
                if os.path.isdir(char_path):
                    # Only show folders that actually contain a safetensors file
                    has_model = any(f.endswith(".safetensors") for f in os.listdir(char_path))
                    if has_model:
                        loras.append(f"{category}/{character}")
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
    Loads a LoRA from the structured Category/Character folders.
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
                # Optional override if you want to preview a different image from the gallery
                "override_preview": ("STRING", {"default": "", "placeholder": "filename.webp (optional)"}),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP", "IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "preview_image", "prompt", "negative_prompt")
    FUNCTION = "load_lora"
    CATEGORY = "Toolkit"

    def load_lora(self, model, clip, lora_selection, lora_strength, clip_strength, override_preview=""):
        if lora_selection == "None":
            # Return dummy data if nothing is selected
            dummy_img = torch.zeros(1, 512, 512, 3)
            return (model, clip, dummy_img, "", "")

        # 1. Parse the selection and find the files
        category, lora_name = lora_selection.split("/", 1)
        lora_path = os.path.join(LORA_DIR, category, lora_name)
        
        safetensors_files = [f for f in os.listdir(lora_path) if f.endswith(".safetensors")]
        if not safetensors_files:
            raise FileNotFoundError(f"No .safetensors file found in {lora_path}")
        
        lora_full_path = os.path.join(lora_path, safetensors_files[0])
        
        # Load LoRA into model and clip
        model_lora, clip_lora = comfy.sd.load_lora_for_models(
            model, clip, lora_full_path, lora_strength, clip_strength
        )

        # 2. Load Metadata and Preview Image
        metadata = load_metadata(lora_path)
        profile_image_name = metadata.get("profile_image", "")
        gallery = metadata.get("gallery", [])
        
        # Determine which image to load (override or default profile)
        target_image_name = override_preview.strip() if override_preview.strip() else profile_image_name
        
        prompt = ""
        neg_prompt = ""
        img_tensor = torch.zeros(1, 512, 512, 3) # Default black image
        
        if target_image_name:
            img_path = os.path.join(lora_path, target_image_name)
            if os.path.exists(img_path):
                try:
                    pil_img = Image.open(img_path)
                    img_tensor = pil_to_tensor(pil_img)
                    
                    # Find the prompt in the gallery metadata
                    for item in gallery:
                        if item.get("filename") == target_image_name:
                            prompt = item.get("prompt", "")
                            neg_prompt = item.get("negative_prompt", "")
                            break
                except Exception as e:
                    print(f"[Toolkit LoRA Loader] Error loading image {img_path}: {e}")
        else:
            # Fallback: If no profile image is set, load the first image in the gallery
            if gallery:
                first_img = gallery[0].get("filename")
                if first_img:
                    img_path = os.path.join(lora_path, first_img)
                    if os.path.exists(img_path):
                        pil_img = Image.open(img_path)
                        img_tensor = pil_to_tensor(pil_img)
                        prompt = gallery[0].get("prompt", "")
                        neg_prompt = gallery[0].get("negative_prompt", "")

        return (model_lora, clip_lora, img_tensor, prompt, neg_prompt)

# Node mapping for ComfyUI
NODE_CLASS_MAPPINGS = {
    "ToolkitLoraLoader": ToolkitLoraLoader
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ToolkitLoraLoader": "Toolkit LoRA Loader (Structured)"
}