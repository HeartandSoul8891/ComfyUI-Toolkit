import os
import json
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
import folder_paths


class ToolkitSaveImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "Toolkit"}),
            },
            "optional": {
                "positive": ("STRING", {"forceInput": True}),
                "negative": ("STRING", {"forceInput": True}),
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO",
                       "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "Toolkit"

    def _upstream_class(self, prompt, unique_id, input_name):
        """One hop: class_type of whatever is wired into my input."""
        try:
            ref = prompt[unique_id]["inputs"][input_name]
            return prompt[str(ref[0])].get("class_type", "")
        except Exception:
            return ""

    def save(self, images, filename_prefix, positive="", negative="",
             noise=None, guider=None, sampler=None, sigmas=None,
             prompt=None, extra_pnginfo=None, unique_id=None):

        meta = {
            "positive": positive,
            "negative": negative,
            "seed": getattr(noise, "seed", ""),          # Noise_RandomNoise stores it
            "cfg": getattr(guider, "cfg", ""),           # CFGGuider stores it
            "steps": int(sigmas.shape[0]) - 1 if sigmas is not None else "",
            "sampler": self._upstream_class(prompt, unique_id, "sampler"),
            "scheduler": self._upstream_class(prompt, unique_id, "sigmas"),
        }

        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(),
            images[0].shape[1], images[0].shape[0])

        results = []
        for image in images:
            arr = 255.0 * image.cpu().numpy()
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
            pnginfo = PngInfo()
            pnginfo.add_text("toolkit", json.dumps(meta, ensure_ascii=False))
            if prompt is not None:
                pnginfo.add_text("prompt", json.dumps(prompt))
            if extra_pnginfo is not None:
                for k, v in extra_pnginfo.items():
                    pnginfo.add_text(k, json.dumps(v))
            fname = f"{filename}_{counter:05}_.png"
            img.save(os.path.join(folder, fname), pnginfo=pnginfo, compress_level=4)
            results.append({"filename": fname, "subfolder": subfolder, "type": "output"})
            counter += 1
        return {"ui": {"images": results}}