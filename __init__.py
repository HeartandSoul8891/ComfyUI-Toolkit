from .llama_prompt_enricher import LlamaPromptEnricher
from .custom_latent_node import CustomEmptyLatentImage
from .custom_clip_text_encoder_node import CLIPTextEncodePrompt
from .res_multistep_node import SamplerRES_Multistep
from .text_preview import TextPreviewToolkit
from .janus_pro_loader import (
    JanusProLoaderRevived,
    JanusProUnderstandRevived,
    JanusProGenerateRevived,
)
from .lora_loader import ToolkitLoraLoader
from .custom_save_image import ToolkitSaveImage

NODE_CLASS_MAPPINGS = {
    "LlamaPromptEnricher": LlamaPromptEnricher,
    "CustomEmptyLatentImage": CustomEmptyLatentImage,
    "CLIPTextEncodePrompt": CLIPTextEncodePrompt,
    "RES_multistep": SamplerRES_Multistep,
    "TextPreviewToolkit": TextPreviewToolkit,
    "JanusProLoaderRevived": JanusProLoaderRevived,
    "JanusProUnderstandRevived": JanusProUnderstandRevived,
    "JanusProGenerateRevived": JanusProGenerateRevived,
    "ToolkitLoraLoader": ToolkitLoraLoader,
    "ToolkitSaveImage": ToolkitSaveImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LlamaPromptEnricher": "Llama Prompt Enricher (Toolkit)",
    "CustomEmptyLatentImage": "Smart Empty Latent (Toolkit)",
    "CLIPTextEncodePrompt": "CLIP Text Encode (Toolkit)",
    "RES_multistep": "RES_multistep node (Toolkit)",
    "TextPreviewToolkit": "Text Preview (Toolkit)",
    "JanusProLoaderRevived": "Janus Pro Loader (Toolkit)",
    "JanusProUnderstandRevived": "Janus Pro Understand (Toolkit)",
    "JanusProGenerateRevived": "Janus Pro Generate (Toolkit)",
    "ToolkitLoraLoader": "LoRA Loader (Toolkit)",
    "ToolkitSaveImage": "Save Image (Toolkit)",
}

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]