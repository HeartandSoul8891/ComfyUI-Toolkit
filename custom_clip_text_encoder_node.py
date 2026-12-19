from pathlib import Path

try:
    from dynamicprompts.generators import RandomPromptGenerator, CombinatorialPromptGenerator
    from dynamicprompts.wildcards.wildcard_manager import WildcardManager
    HAVE_DYNAMICPROMPTS = True
except ImportError:
    HAVE_DYNAMICPROMPTS = False

_HERE = Path(__file__).resolve().parent
SENTINEL = "⤵ insert wildcard…"
LOG = "[ComfyUI-toolkit-Prompt+]"


# --------------------------------------------------------------------------- #
# Paths - wildcards live in ComfyUI/models/wildcards, never in the node pack
# --------------------------------------------------------------------------- #
def _comfyui_root() -> Path:
    """Walk up from this file until we hit the ComfyUI root (models/ + custom_nodes/)."""
    for parent in _HERE.parents:
        if (parent / "models").is_dir() and (parent / "custom_nodes").is_dir():
            return parent
    # .../ComfyUI/custom_nodes/<this pack>/file.py  ->  .../ComfyUI
    return _HERE.parents[1] if len(_HERE.parents) > 1 else _HERE


def _models_dir() -> Path:
    try:
        import folder_paths                      # provided by ComfyUI at runtime
        return Path(folder_paths.models_dir)
    except Exception:                            # linting / running outside ComfyUI
        return _comfyui_root() / "models"


def _default_wildcard_dir() -> Path:
    """ComfyUI/models/wildcards (same folder Impact Pack & other wildcard nodes use)."""
    return _models_dir() / "wildcards"


def _register_wildcard_folder(path: Path):
    """Optional: make 'wildcards' a known model folder so other nodes can find it too."""
    try:
        import folder_paths
        known = folder_paths.folder_names_and_paths.get("wildcards", ([], set()))[0]
        if str(path) not in known:
            folder_paths.add_model_folder_path("wildcards", str(path))
    except Exception:
        pass


def _warn_about_legacy_folder(wc_dir: Path):
    legacy = _HERE / "wildcards"
    try:
        if legacy.resolve() == wc_dir.resolve() or not legacy.is_dir():
            return
        old_files = list(legacy.rglob("*.txt"))
        if old_files:
            print(f"{LOG} NOTE: {len(old_files)} .txt file(s) still in the OLD folder: {legacy}")
            print(f"{LOG}       Move them to: {wc_dir}  (the old folder is no longer read)")
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Dropdown
# --------------------------------------------------------------------------- #
def _get_wildcard_list():
    wc_dir = _default_wildcard_dir()
    print(f"{LOG} Scanning for wildcards in: {wc_dir}")

    if not wc_dir.exists():
        wc_dir.mkdir(parents=True, exist_ok=True)
        _register_wildcard_folder(wc_dir)
        return [SENTINEL, "(No wildcards folder found - created empty folder)"]

    _register_wildcard_folder(wc_dir)
    all_files = list(wc_dir.rglob("*.txt"))
    print(f"{LOG} Found {len(all_files)} wildcard .txt files.")
    if not all_files:
        return [SENTINEL, "(No .txt files found in folder)"]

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

    return [SENTINEL] + dropdown


# --------------------------------------------------------------------------- #
# Prompt resolution
# --------------------------------------------------------------------------- #
def resolve_prompt(text, mode, seed, wildcards_path=""):
    if mode == "off" or not text.strip():
        return text
    if not HAVE_DYNAMICPROMPTS:
        print(f"{LOG} dynamicprompts not installed - text passed through unchanged.")
        return text

    path = _default_wildcard_dir()

    # optional per-node override; relative paths are relative to the ComfyUI root
    if wildcards_path and wildcards_path.strip():
        custom = Path(wildcards_path.strip()).expanduser()
        if not custom.is_absolute():
            custom = _comfyui_root() / custom
        if custom.is_dir():
            path = custom
        else:
            print(f"{LOG} wildcards_path not found ({custom}) - using {path}")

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
        options = _get_wildcard_list()          # fresh scan -> new files appear on F5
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
                "insert_wildcard": (options, {
                    "default": options[0],      # always the sentinel
                    "tooltip": "Select to visually append to the text box above."
                }),
            },
            "optional": {
                "wildcards_path": ("STRING", {
                    "default": "",
                    "tooltip": "Leave empty for ComfyUI/models/wildcards. Relative paths are relative to the ComfyUI folder."
                }),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "resolved_text")
    FUNCTION = "encode"
    CATEGORY = "Toolkit"

    def encode(self, clip, text, mode, seed, insert_wildcard, wildcards_path=""):
        if clip is None:
            raise RuntimeError("ERROR: clip input is invalid.")

        # The JavaScript file handles the visual insertion, so no auto-append here.
        final_text = text
        resolved = resolve_prompt(final_text, mode, seed, wildcards_path)
        print(f"{LOG} Resolved: {resolved[:100]}...")

        tokens = clip.tokenize(resolved)
        cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
        conditioning = [[cond, {"pooled_output": pooled}]]

        return {
            "result": (conditioning, resolved),
            "ui": {"text": [resolved]}
        }


_warn_about_legacy_folder(_default_wildcard_dir())

NODE_CLASS_MAPPINGS = {"CLIPTextEncodePrompt": CLIPTextEncodePrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"CLIPTextEncodePrompt": "ComfyUI-toolkit-Prompt+"}