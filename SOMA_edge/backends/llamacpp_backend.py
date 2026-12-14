"""llama.cpp GGUF backend for Raspberry Pi / CPU edge and lightweight laptops."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from llama_cpp import Llama  # type: ignore

from ..config import EdgeConfig
from .base import GenerationParams, InferenceBackend


class LlamaCppBackend(InferenceBackend):
    """GGUF inference backend optimized for ARM NEON / CPU and partial GPU offload."""

    name = "llamacpp"
    supports_soft_prompts = False

    def __init__(self, config: EdgeConfig):
        if not config.gguf_path or not os.path.exists(config.gguf_path):
            raise FileNotFoundError(
                f"GGUF model file not found at '{config.gguf_path}'. "
                "Set SOMA_GGUF_PATH or place the Q4_K_M .gguf model in the models directory."
            )

        self.config = config
        self.llm = Llama(
            model_path=config.gguf_path,
            n_ctx=config.max_seq_length,
            n_threads=config.n_threads,
            n_gpu_layers=config.n_gpu_layers,
            verbose=False,
        )

    def generate(
        self,
        messages: List[Dict[str, str]],
        params: GenerationParams,
        soft_prompt_embeds: Optional[Any] = None,
    ) -> str:
        resp = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=params.max_tokens,
            temperature=max(0.05, params.temperature),
            top_p=params.top_p,
            repeat_penalty=params.repetition_penalty,
        )
        return resp["choices"][0]["message"]["content"].strip()
