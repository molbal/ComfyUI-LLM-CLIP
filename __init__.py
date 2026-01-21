from .llm_clip_nodes import LLMClipLoader, LLMClipTextEncode

NODE_CLASS_MAPPINGS = {
    "LLMClipLoader": LLMClipLoader,
    "LLMClipTextEncode": LLMClipTextEncode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LLMClipLoader": "LLM CLIP Loader (Qwen)",
    "LLMClipTextEncode": "LLM CLIP Text Encode"
}