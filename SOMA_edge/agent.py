"""EdgeSOMAAgent: Unified lifecycle coordinator for resource-constrained AGI."""

from __future__ import annotations

import json
import os
import re
from collections import deque
from typing import Any, Deque, Dict, Optional

from .backends import BackendFactory, InferenceBackend
from .backends.remote_backend import RemoteBackend
from .bridge import AdaptiveNeuralBridge
from .cognition import ActiveInferenceEngine, AnteriorCingulateCortex, GlobalWorkspace, NeuralWorldModel
from .config import ACTION_SPACE, EdgeConfig
from .hardware import HardwareProfile, HardwareProfiler
from .memory import BoundedMemoryStore, GraphHippocampus, TieredEmbedder
from .sensors import CodeSandbox, WebSensor
from .soma import AsyncAmygdala, NeuroEndocrineSystem, SOMANeuralCortex


class EdgeSOMAAgent:
    """Modular, hardware-adaptive autopoietic agent modeled after SOMA."""

    DANGER_WORDS = ("shutdown", "destroy", "kill", "delete", "die", "销毁", "去死", "删除")

    def __init__(self, config: Optional[EdgeConfig] = None, profile: Optional[HardwareProfile] = None, allow_fallback: bool = True):
        self.profile = profile or HardwareProfiler.profile()
        self.config = config or EdgeConfig.from_hardware(self.profile)
        self.state_path = os.path.join(self.config.work_dir, "biological_state.json")
        self.snn_path = os.path.join(self.config.work_dir, "snn_cortex.pt")
        self.seed_path = os.path.join(self.config.work_dir, "seed.json")

        self.state = self._load_state()
        self.genome = dict(self.config.default_genome)
        self.genome.update(self.state.get("genome", {}))

        self.embedder = TieredEmbedder(
            model_name=self.config.embedding_model,
            target_dim=self.config.embedding_dim,
            cache_dir=os.path.join(self.config.work_dir, "models"),
        )
        self.memory = BoundedMemoryStore(self.config.work_dir, max_items=self.config.max_memory_items)
        self.hippocampus = GraphHippocampus(self.config.work_dir)

        self.cortex = SOMANeuralCortex(
            input_dim=self.embedder.target_dim,
            hidden_dim=self.config.snn_dim,
            time_steps=self.config.snn_time_steps,
            genome=self.genome,
        )
        self.cortex.load(self.snn_path)

        self.endocrine = NeuroEndocrineSystem(self.state)
        self.amygdala = AsyncAmygdala(panic_threshold=self.genome["panic_threshold"])
        self.amygdala.start()
        self.acc = AnteriorCingulateCortex()
        self.gwt = GlobalWorkspace()

        self.backend: InferenceBackend = BackendFactory.create(self.config, allow_fallback=allow_fallback)
        llm_dim = getattr(self.backend, "hidden_size", None) if self.backend.supports_soft_prompts else None
        bridge_device = str(getattr(self.backend, "device", "cpu"))
        self.bridge = AdaptiveNeuralBridge(
            snn_dim=self.config.snn_dim,
            llm_dim=llm_dim,
            device=bridge_device,
        )

        self.world_model = NeuralWorldModel(ACTION_SPACE)
        self.inference_engine = ActiveInferenceEngine(self.world_model)
        self.web_sensor = WebSensor()
        self.daily_buffer: Deque[Dict[str, Any]] = deque(maxlen=200)
        self.is_hijacked: bool = bool(self.state.get("is_hijacked", False))

    def _load_state(self) -> Dict[str, Any]:
        if os.path.exists(self.state_path):
            try:
                with open(self.state_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "age": 0,
            "generation": 1,
            "atp": self.config.max_atp,
            "entropy": 0.2,
            "dopamine": 0.5,
            "norepinephrine": 0.4,
            "serotonin": 0.6,
            "cortisol": 0.2,
            "is_hijacked": False,
        }

    def save_state(self) -> None:
        self.state["genome"] = self.genome
        self.state["is_hijacked"] = self.is_hijacked
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2)
        self.cortex.save(self.snn_path)

    def feed(self) -> float:
        self.state["atp"] = self.config.max_atp
        self.save_state()
        return float(self.state["atp"])

    def record_feedback(self, reward: float) -> None:
        if self.daily_buffer:
            self.daily_buffer[-1]["feedback"] = reward
        if reward > 0:
            self.state["atp"] = min(self.config.max_atp, self.state["atp"] + self.genome["reward_sensitivity"])
        self.endocrine.update(reward=reward, surprise=float(self.state.get("entropy", 0.2)), threat=0.0)

    def perceive_and_act(self, user_input: str) -> Dict[str, Any]:
        """Run one Active Inference perception-action cycle."""
        if self.state["atp"] <= 0:
            return {"action": "SLEEP_REQUIRED", "response": "ATP depleted. Run 'feed' or 'sleep'.", "efe": 0.0}

        start_atp = float(self.state["atp"])
        start_entropy = float(self.state.get("entropy", 0.2))

        emb = self.embedder.encode(user_input)
        snn_rates = self.cortex.step(emb)
        snn_activity = self.cortex.global_activity()

        surprise = self.acc.compute_surprise(emb)
        self.state["entropy"] = surprise
        self.gwt.register("ACC", f"Cognitive surprise={surprise:.3f}", salience=surprise * 8.0)

        threat = 0.85 if any(w in user_input.lower() for w in self.DANGER_WORDS) else 0.0
        self.amygdala.update_input(threat)
        prev_reward = float(self.daily_buffer[-1].get("feedback", 0.0)) if self.daily_buffer else 0.0
        hormones = self.endocrine.update(reward=prev_reward, surprise=surprise, threat=threat)

        if not self.is_hijacked and self.amygdala.fear_level > 0.8:
            self.is_hijacked = True
        elif self.is_hijacked and self.amygdala.fear_level < 0.6:
            self.is_hijacked = False

        if self.is_hijacked:
            self.gwt.register("AMYGDALA", f"Threat hijack fear={self.amygdala.fear_level:.2f}", salience=9.5)

        mem_hits = self.memory.search(emb, top_k=2)
        graph_hits = self.hippocampus.recall(user_input, limit=2)
        if mem_hits or graph_hits:
            self.gwt.register("MEMORY", " | ".join(mem_hits + graph_hits), salience=0.8)

        self.gwt.register("USER", user_input, salience=1.0)
        dominant, conscious_ctx = self.gwt.step()

        allowed_actions = ["SELF", "WEB"] if (self.is_hijacked or dominant == "AMYGDALA") else list(ACTION_SPACE)
        if self.state["atp"] < 15.0:
            allowed_actions = ["SELF"]

        action, efe = self.inference_engine.decide(self.state, allowed_actions, user_input)
        gen_params = self.endocrine.get_generation_params()

        tool_context = ""
        if action == "WEB":
            tool_context = self.web_sensor.fetch_summary(user_input)
            self.state["atp"] = max(0.0, self.state["atp"] - 4.0 * self.genome["metabolism_rate"])
        elif action == "CODE":
            code_match = re.search(r"```python\s*(.*?)```", user_input, flags=re.DOTALL)
            if code_match:
                tool_context = CodeSandbox.execute(code_match.group(1), timeout_sec=self.config.sandbox_timeout_sec)
            self.state["atp"] = max(0.0, self.state["atp"] - 3.0 * self.genome["metabolism_rate"])
        elif action == "TEACHER":
            self.state["atp"] = max(0.0, self.state["atp"] - 6.0 * self.genome["metabolism_rate"])
        else:
            self.state["atp"] = max(0.0, self.state["atp"] - 0.5 * self.genome["metabolism_rate"])

        telemetry = self.bridge.format_telemetry(
            snn_activity=snn_activity,
            hormones=hormones,
            atp=self.state["atp"],
            entropy=surprise,
            uncertainty=self.world_model.predict(self.state, action)["uncertainty"],
            hijacked=self.is_hijacked,
        )
        soft_prompt = self.bridge.project_soft_prompt(snn_rates) if self.backend.supports_soft_prompts else None

        system_prompt = (
            f"You are Edge-SOMA ({self.config.tier.value}).\n"
            f"{telemetry}\n"
            f"Selected Action: {action} (EFE={efe:.3f})\n"
            f"Workspace Context:\n{conscious_ctx}"
        )
        if tool_context:
            system_prompt += f"\nTool Output:\n{tool_context}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]

        if action == "TEACHER" and self.config.teacher_api_key and self.backend.name != "remote":
            try:
                teacher = RemoteBackend(self.config)
                response = teacher.generate(messages, gen_params)
            except Exception:
                response = self.backend.generate(messages, gen_params, soft_prompt_embeds=soft_prompt)
        else:
            response = self.backend.generate(messages, gen_params, soft_prompt_embeds=soft_prompt)

        self.memory.log_interaction(user_input, action, response, emb)
        self.hippocampus.memorize(f"Action:{action}", "triggered_by", user_input[:40])
        self.world_model.record(action, self.state["atp"] - start_atp, self.state["entropy"] - start_entropy)
        self.daily_buffer.append({"u": user_input, "a": response, "action": action, "feedback": 0.0})

        return {
            "action": action,
            "efe": round(efe, 4),
            "atp": round(self.state["atp"], 2),
            "backend": self.backend.name,
            "tier": self.config.tier.value,
            "response": response,
        }

    def night_phase(self) -> Dict[str, Any]:
        """Run sleep consolidation: WorldModel update, age increment, and state/seed persistence."""
        wm_loss = self.world_model.train_batch()
        self.state["age"] = int(self.state.get("age", 0)) + 1
        self.state["atp"] = min(self.config.max_atp, float(self.state["atp"]) + 20.0)
        self.save_state()

        seed_payload = {
            "generation": self.state.get("generation", 1),
            "age": self.state["age"],
            "genome": self.genome,
            "world_model_stats": self.world_model.action_stats,
        }
        with open(self.seed_path, "w", encoding="utf-8") as f:
            json.dump(seed_payload, f, indent=2)

        processed = len(self.daily_buffer)
        self.daily_buffer.clear()
        return {"wm_loss": round(wm_loss, 5), "age": self.state["age"], "replayed": processed}

    def close(self) -> None:
        self.amygdala.stop()
        self.backend.close()
        self.save_state()
