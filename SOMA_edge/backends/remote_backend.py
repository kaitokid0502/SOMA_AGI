"""OpenAI-compatible remote/LAN API backend (DeepSeek, Qwen, Ollama, LM Studio)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

from ..config import EdgeConfig
from .base import GenerationParams, InferenceBackend


class RemoteBackend(InferenceBackend):
    """HTTP client for OpenAI-compatible chat completions."""

    name = "remote"
    supports_soft_prompts = False

    def __init__(self, config: EdgeConfig):
        if not config.teacher_api_key:
            raise ValueError("Missing teacher_api_key (set SOMA_TEACHER_KEY or DASHSCOPE_API_KEY).")
        self.config = config
        self.endpoint = f"{config.teacher_base_url.rstrip('/')}/chat/completions"

    def generate(
        self,
        messages: List[Dict[str, str]],
        params: GenerationParams,
        soft_prompt_embeds: Optional[Any] = None,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.config.teacher_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.teacher_model,
            "messages": messages,
            "temperature": max(0.05, params.temperature),
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
        }
        response = requests.post(self.endpoint, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
