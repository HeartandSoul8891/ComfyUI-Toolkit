class TextPreviewToolkit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Toolkit"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # NaN != NaN -> always re-run, so the preview refreshes even if
        # the upstream node was served from cache.
        return float("NaN")

    def run(self, text):
        if isinstance(text, (list, tuple)):
            text = "\n".join("" if t is None else str(t) for t in text)
        text = "" if text is None else str(text)
        return {"ui": {"text": [text]}, "result": (text,)}