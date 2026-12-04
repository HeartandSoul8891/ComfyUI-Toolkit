import re
import torch

try:
    import comfy.model_management as model_management
except ImportError:
    model_management = None  # allows testing outside ComfyUI


class CustomEmptyLatentImage:
    """
    A smart Empty Latent Image node with exact resolution presets per diffusion
    family. Automatically handles latent channels, spatial compression and
    pixel alignment for SD1.5 / SDXL / SD3 / Flux / Z-Image / Qwen-Image / MOSS-Image.
    """

    # channels   : latent channels ComfyUI expects for this family
    # compression: spatial downscale of ComfyUI's latent format
    # align      : pixel multiple the model wants (VAE factor x DiT patch size)
    MODEL_CONFIGS = {
        "SD 1.5 (4ch)":       {"channels": 4,   "compression": 8,  "align": 8},
        "SDXL (4ch)":         {"channels": 4,   "compression": 8,  "align": 8},
        "Z-Image (16ch)":     {"channels": 16,  "compression": 8,  "align": 16},   # Flux.1 VAE (ae.safetensors)
        "Qwen-Image (16ch)":  {"channels": 16,  "compression": 8,  "align": 16},   # SD3-style latent
        "MOSS-Image (128ch)": {"channels": 128, "compression": 16, "align": 16},   # Flux2 latent (32ch VAE, 2x2 patchified)
        "SD 3 (16ch)":        {"channels": 16,  "compression": 8,  "align": 16},
        "Flux (16ch)":        {"channels": 16,  "compression": 8,  "align": 16},
    }

    RESOLUTIONS = [
        # --- SD 1.5 (base 512) ---
        "SD1.5 | Square | 512x512",
        "SD1.5 | Square | 768x768",
        "SD1.5 | Landscape | 768x512",
        "SD1.5 | Landscape | 1024x512",
        "SD1.5 | Landscape | 1024x768",
        "SD1.5 | Portrait | 512x768",
        "SD1.5 | Portrait | 512x1024",
        "SD1.5 | Portrait | 768x1024",
        # --- SDXL / SD3 / Flux (base 1024) ---
        "SDXL/Flux | Square | 1024x1024",
        "SDXL/Flux | Square | 1536x1536",
        "SDXL/Flux | Square | 2048x2048",
        "SDXL/Flux | Landscape | 1536x1024",
        "SDXL/Flux | Landscape | 2048x1024",
        "SDXL/Flux | Landscape | 2048x1536",
        "SDXL/Flux | Portrait | 1024x1536",
        "SDXL/Flux | Portrait | 1024x2048",
        "SDXL/Flux | Portrait | 1536x2048",
        # --- Z-Image (sweet spot ~1MP, 16px aligned) ---
        "Z-Image | Square | 1024x1024",
        "Z-Image | Square | 1280x1280",
        "Z-Image | Square | 1536x1536",
        "Z-Image | Landscape | 1152x896",
        "Z-Image | Landscape | 1216x832",
        "Z-Image | Landscape | 1344x768",
        "Z-Image | Landscape | 1536x1024",
        "Z-Image | Portrait | 896x1152",
        "Z-Image | Portrait | 832x1216",
        "Z-Image | Portrait | 768x1344",
        "Z-Image | Portrait | 1024x1536",
        # --- Qwen-Image (official aspect-ratio presets) ---
        "Qwen | Square 1:1 | 1328x1328",
        "Qwen | Landscape 16:9 | 1664x928",
        "Qwen | Portrait 9:16 | 928x1664",
        "Qwen | Landscape 4:3 | 1472x1140",   # 1140 auto-aligns to 1136
        "Qwen | Portrait 3:4 | 1140x1472",
        "Qwen | Landscape 3:2 | 1584x1056",
        "Qwen | Portrait 2:3 | 1056x1584",
        # --- Qwen 2K (~4MP, for Qwen-Image-2512 / 2.x) ---
        "Qwen 2K | Square 1:1 | 2048x2048",
        "Qwen 2K | Landscape 16:9 | 2560x1440",
        "Qwen 2K | Portrait 9:16 | 1440x2560",
        "Qwen 2K | Landscape 4:3 | 2304x1728",
        "Qwen 2K | Portrait 3:4 | 1728x2304",
        "Qwen 2K | Landscape 3:2 | 2496x1664",
        "Qwen 2K | Portrait 2:3 | 1664x2496",
        # --- MOSS-Image (1-2MP recommended, multiples of 16) ---
        "MOSS | Square | 1024x1024",
        "MOSS | Square | 1408x1408",
        "MOSS | Square | 1536x1536",   # ~2.4MP, above sweet spot but valid (96x96 latent)
        "MOSS | Landscape 3:2 | 1248x832",
        "MOSS | Landscape 3:2 | 1536x1024",
        "MOSS | Portrait 2:3 | 832x1248",
        "MOSS | Portrait 2:3 | 1024x1536",
        "MOSS | Landscape 16:9 | 1280x720",
        "MOSS | Landscape 16:9 | 1792x1008",
        "MOSS | Portrait 9:16 | 720x1280",
        "MOSS | Portrait 9:16 | 1008x1792",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "diffusion_version": (list(cls.MODEL_CONFIGS.keys()), {
                    "default": "SDXL (4ch)",
                    "tooltip": "Latent format: SD1.5/SDXL 4ch | SD3/Flux/Z-Image/Qwen 16ch | "
                               "MOSS-Image 128ch (Flux2 latent). Must match the model you run."
                }),
                "resolution": (cls.RESOLUTIONS, {
                    "default": "SDXL/Flux | Square | 1024x1024",
                    "tooltip": "Pixel-size presets only (grouped per family). "
                               "The latent format comes from diffusion_version, not this preset."
                }),
                "batch_size": ("INT", {
                    "default": 1, "min": 1, "max": 64, "step": 1,
                    "tooltip": "Number of images to generate in the batch"
                }),
            },
            "optional": {
                "custom_width": ("INT", {
                    "default": 0, "min": 0, "max": 16384, "step": 8,
                    "tooltip": "Override preset width (0 = use preset). Auto-aligned to the model's pixel multiple."
                }),
                "custom_height": ("INT", {
                    "default": 0, "min": 0, "max": 16384, "step": 8,
                    "tooltip": "Override preset height (0 = use preset). Auto-aligned to the model's pixel multiple."
                }),
            },
        }

    RETURN_TYPES = ("LATENT", "INT", "INT")
    RETURN_NAMES = ("latent", "width", "height")
    FUNCTION = "generate_latent"
    CATEGORY = "Toolkit"

    @staticmethod
    def _align(value, multiple):
        """Round to the nearest valid pixel multiple (never below one block)."""
        return max(multiple, int(round(value / multiple)) * multiple)

    def generate_latent(self, diffusion_version, resolution, batch_size,
                        custom_width=0, custom_height=0):
        cfg = self.MODEL_CONFIGS.get(diffusion_version, self.MODEL_CONFIGS["SDXL (4ch)"])

        # 1. Parse width/height from the tail of the preset string
        match = re.search(r"(\d+)\s*[x×]\s*(\d+)\s*$", resolution)
        if match is None:
            raise ValueError(f"Cannot parse resolution preset: {resolution!r}")
        width, height = int(match.group(1)), int(match.group(2))

        # 2. Optional manual overrides
        if custom_width > 0:
            width = custom_width
        if custom_height > 0:
            height = custom_height

        # 3. Align to the model's required pixel multiple (8 or 16)
        width = self._align(width, cfg["align"])
        height = self._align(height, cfg["align"])

        # 4. Create the latent on ComfyUI's intermediate device
        device = model_management.intermediate_device() if model_management is not None else "cpu"
        latent = torch.zeros(
            [batch_size, cfg["channels"],
             height // cfg["compression"], width // cfg["compression"]],
            device=device,
        )

        print(f"[EmptyLatentPresets] {diffusion_version} | {width}x{height}px "
              f"-> latent {tuple(latent.shape)} (B,C,H,W)")

        return ({"samples": latent}, width, height)


NODE_CLASS_MAPPINGS = {"CustomEmptyLatentImage": CustomEmptyLatentImage}
NODE_DISPLAY_NAME_MAPPINGS = {"CustomEmptyLatentImage": "Empty Latent (Model Presets)"}