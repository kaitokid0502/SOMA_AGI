"""Tier-adaptive configuration for Edge-Adaptive SOMA AGI."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .hardware import HardwareProfile, HardwareProfiler, HardwareTier

ACTION_SPACE: List[str] = ["SELF", "WEB", "TEACHER", "CODE"]


@dataclass
class EdgeConfig:
    """Configuration automatically scaled to the detected HardwareTier."""

    tier: HardwareTier
    backend: str
    model_id: str
    gguf_path: Optional[str]
    embedding_model: str
    embedding_dim: int
    snn_dim: int
    snn_time_steps: int
    max_seq_length: int
    n_threads: int
    n_gpu_layers: int
    enable_lora: bool
    enable_grpo: bool
    max_memory_items: int
    work_dir: str = "./SOMA_edge_data"
    require_patch_confirmation: bool = True
    sandbox_timeout_sec: float = 5.0
    max_atp: float = 100.0
    teacher_api_key: str = ""
    teacher_base_url: str = "https://api.deepseek.com"
    teacher_model: str = "deepseek-chat"
    default_genome: Dict[str, float] = field(
        default_factory=lambda: {
            "metabolism_rate": 1.0,
            "reward_sensitivity": 5.0,
            "anxiety_base_rate": 0.02,
            "panic_threshold": 0.8,
            "stress_resilience": 0.3,
            "cortisol_level": 2.0,
            "curiosity_threshold": 3.5,
            "risk_taking": 0.3,
            "stdp_trace_decay": 0.8,
            "stdp_lr_pos": 0.005,
            "stdp_lr_neg": 0.004,
        }
    )

    @classmethod
    def from_hardware(
        cls,
        profile: Optional[HardwareProfile] = None,
        work_dir: str = "./SOMA_edge_data",
        config_file: Optional[str] = None,
    ) -> "EdgeConfig":
        """Build an EdgeConfig tailored to the host hardware and optional overrides."""
        override_tier = os.getenv("SOMA_TIER")
        hw = profile or HardwareProfiler.profile(override_tier=override_tier)
        n_threads = max(1, hw.cpu_cores - 2) if hw.cpu_cores > 4 else max(1, hw.cpu_cores)

        tier_defaults: Dict[HardwareTier, Dict[str, Any]] = {
            HardwareTier.TIER_A_WORKSTATION: {
                "backend": "transformers",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "gguf_path": None,
                "embedding_model": "BAAI/bge-m3",
                "embedding_dim": 1024,
                "snn_dim": 16384,
                "snn_time_steps": 8,
                "max_seq_length": 8192,
                "n_gpu_layers": -1,
                "enable_lora": True,
                "enable_grpo": True,
                "max_memory_items": 5000,
            },
            HardwareTier.TIER_B_LAPTOP: {
                "backend": "transformers",
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "gguf_path": None,
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "embedding_dim": 384,
                "snn_dim": 4096,
                "snn_time_steps": 6,
                "max_seq_length": 4096,
                "n_gpu_layers": 20,
                "enable_lora": True,
                "enable_grpo": False,
                "max_memory_items": 2000,
            },
            HardwareTier.TIER_C_EDGE: {
                "backend": "llamacpp",
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
                "gguf_path": os.path.join(work_dir, "models", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "embedding_dim": 384,
                "snn_dim": 1024,
                "snn_time_steps": 4,
                "max_seq_length": 2048,
                "n_gpu_layers": 0,
                "enable_lora": False,
                "enable_grpo": False,
                "max_memory_items": 800,
            },
            HardwareTier.TIER_D_MICRO: {
                "backend": "remote",
                "model_id": "deepseek-chat",
                "gguf_path": None,
                "embedding_model": "hashing",
                "embedding_dim": 256,
                "snn_dim": 512,
                "snn_time_steps": 4,
                "max_seq_length": 2048,
                "n_gpu_layers": 0,
                "enable_lora": False,
                "enable_grpo": False,
                "max_memory_items": 300,
            },
        }

        params = dict(tier_defaults[hw.tier])

        if config_file and os.path.exists(config_file):
            with open(config_file, "r", encoding="utf-8") as f:
                overrides = json.load(f)
            params.update({k: v for k, v in overrides.items() if k in params or k in {"work_dir", "require_patch_confirmation"}})

        if os.getenv("SOMA_BACKEND"):
            params["backend"] = os.getenv("SOMA_BACKEND", params["backend"])
        if os.getenv("SOMA_MODEL"):
            params["model_id"] = os.getenv("SOMA_MODEL", params["model_id"])
        if os.getenv("SOMA_GGUF_PATH"):
            params["gguf_path"] = os.getenv("SOMA_GGUF_PATH")

        cfg = cls(
            tier=hw.tier,
            n_threads=n_threads,
            work_dir=work_dir,
            teacher_api_key=os.getenv("SOMA_TEACHER_KEY") or os.getenv("DASHSCOPE_API_KEY") or "",
            teacher_base_url=os.getenv("SOMA_TEACHER_URL") or "https://api.deepseek.com",
            teacher_model=os.getenv("SOMA_TEACHER_MODEL") or "deepseek-chat",
            **params,
        )
        os.makedirs(cfg.work_dir, exist_ok=True)
        os.makedirs(os.path.join(cfg.work_dir, "models"), exist_ok=True)
        os.makedirs(os.path.join(cfg.work_dir, "skills"), exist_ok=True)
        return cfg
