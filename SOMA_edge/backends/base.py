"""Abstract inference backend interface and factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..config import EdgeConfig


@dataclass
class GenerationParams:
    """Endocrine-modulated generation parameters."""

    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    max_tokens: int = 256


class InferenceBackend(ABC):
    """Uniform interface across PyTorch, llama.cpp, and remote API backends."""

    supports_soft_prompts: bool = False
    name: str = "base"

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        params: GenerationParams,
        soft_prompt_embeds: Optional[Any] = None,
    ) -> str:
        """Generate a response given chat messages and modulation parameters."""

    def close(self) -> None:
        """Release model resources if needed."""


class EchoFallbackBackend(InferenceBackend):
    """Lightweight offline fallback backend for dry-run and study without model weights."""

    name = "echo_fallback"
    supports_soft_prompts = False

    def __init__(self, reason: str = "no weights/API configured"):
        self.reason = reason

    def generate(
        self,
        messages: List[Dict[str, str]],
        params: GenerationParams,
        soft_prompt_embeds: Optional[Any] = None,
    ) -> str:
        last_user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        return (
            f"[Offline Study Mode ({self.reason}) | temp={params.temperature:.2f}, "
            f"top_p={params.top_p:.2f}] Processed input: {last_user[:160]}"
        )


class BackendFactory:
    """Creates the appropriate InferenceBackend for the given EdgeConfig."""

    @staticmethod
    def create(config: EdgeConfig, allow_fallback: bool = True) -> InferenceBackend:
        backend_name = config.backend.lower()

        if backend_name == "transformers":
            try:
                from .transformers_backend import TransformersBackend

                return TransformersBackend(config)
            except Exception as exc:
                if not allow_fallback:
                    raise
                return EchoFallbackBackend(f"transformers unavailable: {exc}")

        if backend_name == "llamacpp":
            try:
                from .llamacpp_backend import LlamaCppBackend

                return LlamaCppBackend(config)
            except Exception as exc:
                if not allow_fallback:
                    raise
                return EchoFallbackBackend(f"llamacpp unavailable: {exc}")

        if backend_name == "remote":
            try:
                from .remote_backend import RemoteBackend

                return RemoteBackend(config)
            except Exception as exc:
                if not allow_fallback:
                    raise
                return EchoFallbackBackend(f"remote unavailable: {exc}")

        return EchoFallbackBackend(f"unknown backend '{config.backend}'")
