import re
from pathlib import Path

try:
    from dynamicprompts.generators import RandomPromptGenerator, CombinatorialPromptGenerator
    from dynamicprompts.wildcards.wildcard_manager import WildcardManager
    HAVE_DYNAMICPROMPTS = True
except ImportError:
    HAVE_DYNAMICPROMPTS = False

_HERE = Path(__file__).resolve().parent          # note: __file__, not file

SENTINEL = "⤵ insert wildcard…"                  # <-- add here, module level


def _default_wildcard_dir():
    return _HERE / "wildcards"


def _get_wildcard_list():
    wc_dir = _default_wildcard_dir()
    print(f"[ComfyUI-toolkit-Prompt+] Scanning for wildcards in: {wc_dir}")

    if not wc_dir.exists():
        wc_dir.mkdir(parents=True, exist_ok=True)
        return [SENTINEL, "(No wildcards folder found - created empty folder)"]   # <-- 1

    all_files = list(wc_dir.rglob("*.txt"))
    print(f"[ComfyUI-toolkit-Prompt+] Found {len(all_files)} wildcard .txt files.")

    if not all_files:
        return [SENTINEL, "(No .txt files found in folder)"]                      # <-- 2

    categories = {}
    for f in all_files:
        rel_path = f.relative_to(wc_dir).with_suffix('')
        category = f.parent.name
        categories.setdefault(category, []).append((str(rel_path), f.stem))

    dropdown = []
    for cat in sorted(categories.keys()):
        dropdown.append(f"--- {cat} ---")
        items = categories[cat]

        def sort_key(item):
            name = item[1].upper()
            if name.startswith("SDXL"): return (0, item[0])
            if name.startswith("SD1.5") or name.startswith("SD.15"): return (1, item[0])
            if name.startswith("MOSS"): return (2, item[0])
            return (3, item[0])

        items.sort(key=sort_key)
        for rel_path, stem in items:
            upper_stem = stem.upper()
            if upper_stem.startswith("SDXL"): tag = "[SDXL] "
            elif upper_stem.startswith("SD1.5") or upper_stem.startswith("SD.15"): tag = "[SD1.5] "
            elif upper_stem.startswith("MOSS"): tag = "[MOSS] "
            else: tag = ""
            dropdown.append(f"{tag}{rel_path}")

    return [SENTINEL] + dropdown                                                # <-- 3


WILDCARD_OPTIONS = _get_wildcard_list()

def resolve_prompt(text, mode, seed, wildcards_path=""):
    if mode == "off" or not text.strip():
        return text
    if not HAVE_DYNAMICPROMPTS:
        return text

    path = _default_wildcard_dir()
    if wildcards_path and wildcards_path.strip():
        custom_path = Path(wildcards_path).expanduser()
        if custom_path.is_dir():
            path = custom_path
            
    path.mkdir(parents=True, exist_ok=True)
    wm = WildcardManager(path)
    
    if mode == "combinatorial":
        gen = CombinatorialPromptGenerator(wildcard_manager=wm)
        prompts = gen.generate(text, max_prompts=1)
    else:
        gen = RandomPromptGenerator(wildcard_manager=wm, seed=seed)
        prompts = gen.generate(text, num_prompts=1)
        
    return prompts[0] if prompts else text


class CLIPTextEncodePrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "text": ("STRING", {
                    "multiline": True, "default": "",
                    "tooltip": "Supports (word:weight), {a|b} variants, __wildcards__."
                }),
                "mode": (["random", "combinatorial", "off"], {"default": "random"}),
                "seed": ("INT", {
                    "default": 0, "min": 0, "max": 0xffffffffffffffff,
                    "control_after_generate": True,
                }),
                "insert_wildcard": (WILDCARD_OPTIONS, {
                    "default": WILDCARD_OPTIONS[0],         # always the sentinel
                    "tooltip": "Select to visually append to the text box above."
                }),
            },
            "optional": {
                "wildcards_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "resolved_text")
    FUNCTION = "encode"
    CATEGORY = "Toolkit"

    def encode(self, clip, text, mode, seed, insert_wildcard, wildcards_path=""):
        if clip is None:
            raise RuntimeError("ERROR: clip input is invalid.")
        
        # Note: We no longer auto-append here. The JavaScript file handles the visual insertion!
        final_text = text

        resolved = resolve_prompt(final_text, mode, seed, wildcards_path)
        print(f"[ComfyUI-toolkit-Prompt+] Resolved: {resolved[:100]}...")

        tokens = clip.tokenize(resolved)
        cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
        conditioning = [[cond, {"pooled_output": pooled}]]
        
        return {
            "result": (conditioning, resolved),
            "ui": {"text": [resolved]} 
        }

NODE_CLASS_MAPPINGS = {"CLIPTextEncodePrompt": CLIPTextEncodePrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"CLIPTextEncodePrompt": "ComfyUI-toolkit-Prompt+"}