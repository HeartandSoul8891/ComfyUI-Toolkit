class TextPreviewToolkit:
    """End node: displays whatever string arrives on its input."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()          # no output socket
    RETURN_NAMES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Toolkit"
    DESCRIPTION = "Preview the text fed into it. Terminal node."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")    # always refresh, never cached

    def run(self, text):
        if isinstance(text, (list, tuple)):
            text = "\n".join("" if t is None else str(t) for t in text)
        text = "" if text is None else str(text)
        return {"ui": {"text": [text]}}