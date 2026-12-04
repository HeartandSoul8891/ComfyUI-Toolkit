import requests
import re

class LlamaPromptEnricher:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "populated_text": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Connect populated_text from ImpactWildcardEncode"
                }),
                "llama_url": ("STRING", {
                    "default": "http://127.0.0.1:8000",
                    "multiline": False,
                }),
                "model": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                # NOTE: Wrapped in triple quotes """ so you can safely use line breaks!
                "system_instruction": ("STRING", {
                    "default": """You are an expert image generation prompt engineer. Transform the user's input into a rich, vivid, and cohesive single-paragraph image description written in natural language.
Rules:
- Preserve the user's exact core subject, intent, and any specific character or object details.
- Fix grammatical errors and resolve logical, historical, or stylistic contradictions unless explicitly requested as a deliberate mashup.
- Enrich the scene with concrete visual details: specify lighting direction and quality, camera angle or framing, lens characteristics, surface textures, color palette, environment, and atmosphere.
- Use descriptive, sensory language rather than generic buzzwords (avoid empty filler like "photorealistic", "8k", "masterpiece", or "best quality").
- Output ONLY the final rewritten prompt as a single continuous paragraph. Do not include introductions, explanations, quotes, markdown formatting, or commentary.""",
                    "multiline": True,
                }),
                "temperature": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.1,
                }),
                "max_tokens": ("INT", {
                    "default": 300,
                    "min": 50,
                    "max": 4000,
                    "step": 50,
                    "tooltip": "Max tokens. SD1.5: 75, SDXL: 150-300"
                }),
                "enabled": ("BOOLEAN", {
                    "default": True,
                }),
            },
            "optional": {
                "conditioning": ("CONDITIONING",),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "enriched_prompt")
    FUNCTION = "enrich_and_encode"
    CATEGORY = "Toolkit"
    OUTPUT_NODE = False

    def enrich_and_encode(self, clip, populated_text, llama_url, model, system_instruction, temperature, max_tokens, enabled, conditioning=None):
        enriched_text = populated_text
        
        if enabled and populated_text.strip():
            try:
                print(f"[LlamaPromptEnricher] Sending: {populated_text[:100]}...")
                raw_response = self._call_llama(llama_url, model, system_instruction, populated_text, temperature, max_tokens)
                
                if self._is_refusal(raw_response):
                    print(f"[LlamaPromptEnricher] ⚠️ LLM REFUSED prompt (Safety Filter). Using original text.")
                    enriched_text = populated_text
                else:
                    print(f"[LlamaPromptEnricher] Raw response: {raw_response[:150]}...")
                    enriched_text = self._extract_prompt(raw_response)
                    print(f"[LlamaPromptEnricher] ✓ Final prompt: {enriched_text[:150]}...")
            except Exception as e:
                print(f"[LlamaPromptEnricher] ✗ ERROR: {e}")
                print(f"[LlamaPromptEnricher] Using original text")
        else:
            print(f"[LlamaPromptEnricher] Disabled or empty. Using original.")

        # Encode the final text
        tokens = clip.tokenize(enriched_text)
        cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
        enriched_conditioning = [[cond, {"pooled_output": pooled}]]
        
        # Append to existing conditioning if provided
        if conditioning is not None:
            enriched_conditioning = enriched_conditioning + conditioning
            
        return (enriched_conditioning, enriched_text)

    def _is_refusal(self, text):
        """Detect if the LLM returned a safety refusal message."""
        refusal_phrases = [
            "i cannot", "i'm sorry", "i must refuse", "i am unable",
            "as an ai", "unsafe", "inappropriate", "i will not",
            "i can't", "i do not feel comfortable", "my task is to return only"
        ]
        text_lower = text.lower()
        return any(phrase in text_lower for phrase in refusal_phrases)

    def _extract_prompt(self, raw_response):
        """Extract the final prompt from LLM response, removing reasoning/thinking."""
        lines = raw_response.strip().split('\n')
        prompt_candidates = []
        current_block = []
        
        # Moved outside the loop for better performance
        prompt_keywords = [
            'shot', 'photo', 'girl', 'boy', 'man', 'woman', 'scene', 
            'masterpiece', 'detailed', 'lighting', 'wearing', 'posing',
            'room', 'street', 'background'
        ]

        for line in lines:
            line = line.strip()
            if not line:
                if current_block:
                    block_text = ' '.join(current_block)
                    if len(block_text) > 30 and any(word in block_text.lower() for word in prompt_keywords):
                        prompt_candidates.append(block_text)
                    current_block = []
            else:
                current_block.append(line)
        
        if current_block:
            block_text = ' '.join(current_block)
            if len(block_text) > 30 and any(word in block_text.lower() for word in prompt_keywords):
                prompt_candidates.append(block_text)

        if prompt_candidates:
            final_prompt = prompt_candidates[-1]
            # Clean up trailing ellipses (catches both standard ... and unicode …)
            if final_prompt.endswith(('...', '…')):
                sentences = re.split(r'(?<=[.,;])\s+', final_prompt)
                if len(sentences) > 1:
                    final_prompt = ' '.join(sentences[:-1]) if len(sentences[-1]) < 20 else final_prompt
            return final_prompt.strip()
            
        return raw_response.strip()

    def _call_llama(self, url, model, system_instruction, user_prompt, temperature, max_tokens):
        # Clean up URL
        clean_url = url.rstrip('/')
        api_url = f"{clean_url}/v1/chat/completions"
        
        payload = {
            "model": model if model.strip() else "default",
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        
        response = requests.post(
            api_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=120
        )
        response.raise_for_status()
        
        result = response.json()
        enriched = result["choices"][0]["message"]["content"].strip()
        
        if not enriched:
            raise ValueError("Empty response from LLM")
            
        return enriched

# ==========================================
# ComfyUI Registration (REQUIRED)
# ==========================================
NODE_CLASS_MAPPINGS = {
    "LlamaPromptEnricher": LlamaPromptEnricher
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LlamaPromptEnricher": "Llama Prompt Enricher"
}