"""Layer 2/3 Cognition: GlobalWorkspace, ACC, Probabilistic WorldModel, and ActiveInferenceEngine."""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Tuple

import numpy as np


class GlobalWorkspace:
    """Thread-safe Global Workspace Theory (GWT) salience competition buffer."""

    def __init__(self, capacity: int = 4):
        self.capacity = capacity
        self._lock = threading.Lock()
        self._buffer: List[Tuple[float, str, str]] = []

    def register(self, source: str, content: str, salience: float) -> None:
        with self._lock:
            self._buffer.append((float(salience), source, content))

    def step(self) -> Tuple[str, str]:
        """Select top-salience signals and return (dominant_source, broadcast_context)."""
        with self._lock:
            if not self._buffer:
                return "DEFAULT", ""
            self._buffer.sort(key=lambda x: x[0], reverse=True)
            winners = self._buffer[: self.capacity]
            self._buffer.clear()

        dominant = winners[0][1]
        context = "\n".join(f"[{src} ({sal:.2f})]: {txt}" for sal, src, txt in winners)
        return dominant, context


class AnteriorCingulateCortex:
    """Monitors cognitive surprise / prediction error across turns."""

    def __init__(self) -> None:
        self._prev_vec: np.ndarray | None = None

    def compute_surprise(self, embedding: np.ndarray) -> float:
        if self._prev_vec is None or self._prev_vec.shape != embedding.shape:
            self._prev_vec = embedding.copy()
            return 0.2
        denom = float(np.linalg.norm(self._prev_vec) * np.linalg.norm(embedding))
        cos = float(np.dot(self._prev_vec, embedding) / denom) if denom > 1e-8 else 0.0
        surprise = max(0.0, min(1.0, (1.0 - cos) * 0.5))
        self._prev_vec = 0.7 * self._prev_vec + 0.3 * embedding
        return surprise


class NeuralWorldModel:
    """Lightweight heteroscedastic world model predicting (atp, entropy, uncertainty) per action."""

    def __init__(self, actions: List[str], lr: float = 0.05):
        self.actions = list(actions)
        self.lr = lr
        self.action_stats: Dict[str, Dict[str, float]] = {
            "SELF": {"atp_delta": -0.5, "entropy_delta": -0.05, "var": 0.15},
            "WEB": {"atp_delta": -4.0, "entropy_delta": -0.25, "var": 0.45},
            "TEACHER": {"atp_delta": -6.0, "entropy_delta": -0.35, "var": 0.25},
            "CODE": {"atp_delta": -3.0, "entropy_delta": -0.15, "var": 0.35},
        }
        self.experiences: List[Tuple[str, float, float]] = []

    def predict(self, state: Dict[str, Any], action: str) -> Dict[str, float]:
        stats = self.action_stats.get(action, {"atp_delta": -1.0, "entropy_delta": 0.0, "var": 0.5})
        cur_atp = float(state.get("atp", 100.0))
        cur_ent = float(state.get("entropy", 0.2))
        return {
            "atp": max(0.0, cur_atp + stats["atp_delta"]),
            "entropy": max(0.0, min(1.0, cur_ent + stats["entropy_delta"])),
            "uncertainty": stats["var"],
        }

    def record(self, action: str, actual_atp_delta: float, actual_entropy_delta: float) -> None:
        self.experiences.append((action, actual_atp_delta, actual_entropy_delta))

    def train_batch(self) -> float:
        if not self.experiences:
            return 0.0
        total_err = 0.0
        for action, d_atp, d_ent in self.experiences:
            stats = self.action_stats.setdefault(action, {"atp_delta": -1.0, "entropy_delta": 0.0, "var": 0.3})
            err_atp = d_atp - stats["atp_delta"]
            err_ent = d_ent - stats["entropy_delta"]
            stats["atp_delta"] += self.lr * err_atp
            stats["entropy_delta"] += self.lr * err_ent
            sq_err = 0.5 * (err_atp ** 2 * 0.01 + err_ent ** 2)
            stats["var"] = max(0.05, min(1.5, 0.9 * stats["var"] + 0.1 * sq_err))
            total_err += sq_err
        avg_loss = total_err / len(self.experiences)
        self.experiences.clear()
        return avg_loss


class ActiveInferenceEngine:
    """Selects actions by minimizing Expected Free Energy (Risk - Beta * InformationGain)."""

    def __init__(self, world_model: NeuralWorldModel):
        self.world_model = world_model

    def decide(
        self,
        state: Dict[str, Any],
        allowed_actions: List[str],
        user_input: str,
    ) -> Tuple[str, float]:
        cur_atp = float(state.get("atp", 100.0))
        curiosity_beta = (cur_atp - 50.0) / 50.0
        u_lower = user_input.lower()

        best_action = "SELF"
        min_efe = float("inf")

        for action in allowed_actions:
            pred = self.world_model.predict(state, action)
            atp_risk = max(0.0, (20.0 - pred["atp"]) * 0.08)
            entropy_risk = pred["entropy"]
            epistemic_term = curiosity_beta * pred["uncertainty"]

            intent_bonus = 0.0
            if action == "WEB" and any(k in u_lower for k in ("search", "weather", "news", "lookup", "搜索", "查")):
                intent_bonus = 0.6
            elif action == "CODE" and any(k in u_lower for k in ("python", "code", "calculate", "script", "代码", "计算")):
                intent_bonus = 0.6
            elif action == "TEACHER" and any(k in u_lower for k in ("explain", "why", "help", "teach", "不懂")):
                intent_bonus = 0.4

            efe = atp_risk + entropy_risk - epistemic_term - intent_bonus
            if efe < min_efe:
                min_efe = efe
                best_action = action

        return best_action, min_efe
