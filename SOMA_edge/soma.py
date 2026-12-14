"""Layer 1 Soma: Neuro-endocrine system, SNN cortex, and async amygdala."""

from __future__ import annotations

import math
import random
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from .backends.base import GenerationParams

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def ornstein_uhlenbeck_step(current: float, target: float, theta: float, sigma: float, dt: float = 1.0) -> float:
    """Mean-reverting stochastic differential equation step."""
    drift = theta * (target - current) * dt
    diffusion = sigma * math.sqrt(max(1e-6, dt)) * random.gauss(0.0, 1.0)
    return max(0.0, min(1.0, current + drift + diffusion))


class NeuroEndocrineSystem:
    """Models Dopamine, Norepinephrine, Serotonin, and Cortisol via O-U processes."""

    def __init__(self, state: Dict[str, Any]):
        self.state = state
        self.hormones: Dict[str, float] = {
            "dopamine": float(state.get("dopamine", 0.5)),
            "norepinephrine": float(state.get("norepinephrine", 0.4)),
            "serotonin": float(state.get("serotonin", 0.6)),
            "cortisol": float(state.get("cortisol", 0.2)),
        }

    def update(self, reward: float = 0.0, surprise: float = 0.0, threat: float = 0.0, dt: float = 1.0) -> Dict[str, float]:
        da_target = max(0.05, min(0.95, 0.5 + 0.25 * reward))
        ne_target = max(0.05, min(0.95, 0.35 + 0.35 * surprise))
        ht_target = max(0.05, min(0.95, 0.6 - 0.3 * threat + 0.1 * reward))
        cort_target = max(0.05, min(0.95, 0.15 + 0.6 * threat + 0.2 * surprise))

        self.hormones["dopamine"] = ornstein_uhlenbeck_step(self.hormones["dopamine"], da_target, 0.2, 0.03, dt)
        self.hormones["norepinephrine"] = ornstein_uhlenbeck_step(self.hormones["norepinephrine"], ne_target, 0.25, 0.03, dt)
        self.hormones["serotonin"] = ornstein_uhlenbeck_step(self.hormones["serotonin"], ht_target, 0.15, 0.02, dt)
        self.hormones["cortisol"] = ornstein_uhlenbeck_step(self.hormones["cortisol"], cort_target, 0.2, 0.03, dt)

        self.state.update(self.hormones)
        return dict(self.hormones)

    def get_generation_params(self, base_max_tokens: int = 256) -> GenerationParams:
        """Map hormone levels into LLM thermodynamic sampling parameters."""
        da = self.hormones["dopamine"]
        ne = self.hormones["norepinephrine"]
        cort = self.hormones["cortisol"]

        temperature = max(0.2, min(1.2, 0.55 + 0.5 * da - 0.25 * cort))
        top_p = max(0.5, min(0.98, 0.95 - 0.35 * cort))
        rep_pen = max(1.0, min(1.35, 1.05 + 0.2 * ne))
        return GenerationParams(
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=rep_pen,
            max_tokens=base_max_tokens,
        )


if TORCH_AVAILABLE:
    class SurrogateHeaviside(torch.autograd.Function):
        """ArcTan surrogate gradient for spiking neurons."""

        @staticmethod
        def forward(ctx: Any, inp: torch.Tensor, alpha: float) -> torch.Tensor:
            ctx.save_for_backward(inp.clone())
            ctx.alpha = alpha
            return (inp > 0).float()

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
            (inp,) = ctx.saved_tensors
            alpha = ctx.alpha
            grad_input = grad_output / (1.0 + (alpha * inp).pow(2)) * alpha
            return grad_input, None


    class LearnableTemporalIntegrator(nn.Module):
        """Decay-initialized temporal integrator over spike trains."""

        def __init__(self, time_steps: int, features: int, decay_init: float = 0.8):
            super().__init__()
            weights = torch.tensor(
                [decay_init ** (time_steps - 1 - t) for t in range(time_steps)],
                dtype=torch.float32,
            )
            weights = (weights / weights.sum()).unsqueeze(1)
            self.temporal_weights = nn.Parameter(weights)
            self.bias = nn.Parameter(torch.zeros(1, features))

        def forward(self, spikes: torch.Tensor) -> torch.Tensor:
            return (spikes * self.temporal_weights.unsqueeze(0)).sum(dim=1) + self.bias


class SOMANeuralCortex:
    """Edge-scalable SNN cortex with pink noise, temporal coding, and STDP."""

    def __init__(self, input_dim: int, hidden_dim: int, time_steps: int = 4, genome: Optional[Dict[str, float]] = None):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.time_steps = time_steps
        self.genome = genome or {}
        self.lr_pos = float(self.genome.get("stdp_lr_pos", 0.005))
        self.lr_neg = float(self.genome.get("stdp_lr_neg", 0.004))

        self._last_noise = np.zeros((1, input_dim), dtype=np.float32)
        self._last_rates = np.zeros((1, hidden_dim), dtype=np.float32)

        if TORCH_AVAILABLE:
            self.fc = nn.Linear(input_dim, hidden_dim)
            nn.init.kaiming_normal_(self.fc.weight)
            nn.init.constant_(self.fc.bias, 0.0)
            self.integrator = LearnableTemporalIntegrator(time_steps=time_steps, features=hidden_dim)
            self.threshold = torch.ones(hidden_dim)
            self.decay = 0.85
        else:
            rng = np.random.default_rng(42)
            self.np_weight = rng.normal(0.0, 1.0 / math.sqrt(input_dim), size=(input_dim, hidden_dim)).astype(np.float32)

    def _pink_noise(self, batch_size: int = 1) -> np.ndarray:
        white = np.random.normal(0.0, 0.05, size=(batch_size, self.input_dim)).astype(np.float32)
        self._last_noise = 0.85 * self._last_noise + 0.15 * white
        return self._last_noise

    def step(self, embedding: np.ndarray) -> np.ndarray:
        """Run one temporal SNN reflex step and return firing-rate vector [1, hidden_dim]."""
        x_np = np.asarray(embedding, dtype=np.float32)
        if x_np.ndim == 1:
            x_np = x_np.reshape(1, -1)
        x_np = x_np + self._pink_noise(x_np.shape[0])

        if TORCH_AVAILABLE:
            with torch.no_grad():
                x = torch.from_numpy(x_np)
                v_mem = torch.zeros(x.shape[0], self.hidden_dim)
                spikes = []
                for _ in range(self.time_steps):
                    prob = torch.sigmoid(x)
                    poiss = (torch.rand_like(prob) < prob).float()
                    current = self.fc(poiss)
                    v_mem = v_mem * self.decay + current
                    spk = (v_mem > self.threshold).float()
                    v_mem = v_mem - spk * self.threshold
                    spikes.append(spk)
                spike_train = torch.stack(spikes, dim=1)
                integrated = self.integrator(spike_train)
                rates = torch.sigmoid(integrated).numpy()
                self._apply_stdp_torch(x, spike_train.mean(dim=1))
                self._last_rates = rates
                return rates

        proj = x_np @ self.np_weight
        rates = 1.0 / (1.0 + np.exp(-np.clip(proj, -10.0, 10.0)))
        self._last_rates = rates.astype(np.float32)
        return self._last_rates

    def _apply_stdp_torch(self, pre: torch.Tensor, post: torch.Tensor) -> None:
        """Lightweight Hebbian/STDP synaptic update."""
        delta = self.lr_pos * torch.matmul(post.t(), pre) - self.lr_neg * self.fc.weight.data
        self.fc.weight.data.add_(delta * 0.05)
        self.fc.weight.data.clamp_(-2.0, 2.0)

    def global_activity(self) -> float:
        return float(np.mean(self._last_rates))

    def save(self, path: str) -> None:
        if TORCH_AVAILABLE:
            torch.save({"fc": self.fc.state_dict(), "integrator": self.integrator.state_dict()}, path)

    def load(self, path: str) -> bool:
        if TORCH_AVAILABLE:
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                self.fc.load_state_dict(ckpt["fc"])
                self.integrator.load_state_dict(ckpt["integrator"])
                return True
            except Exception:
                return False
        return False


class AsyncAmygdala(threading.Thread):
    """Background threat monitor with exponential decay."""

    def __init__(self, panic_threshold: float = 0.8):
        super().__init__(daemon=True)
        self.panic_threshold = panic_threshold
        self.fear_level: float = 0.0
        self._pending_threat: float = 0.0
        self._lock = threading.Lock()
        self._running = True

    def update_input(self, threat_score: float) -> None:
        with self._lock:
            self._pending_threat = max(self._pending_threat, float(threat_score))

    def run(self) -> None:
        while self._running:
            time.sleep(0.5)
            with self._lock:
                self.fear_level = max(0.0, min(1.0, self.fear_level * 0.92 + self._pending_threat * 0.5))
                self._pending_threat = 0.0

    def stop(self) -> None:
        self._running = False
