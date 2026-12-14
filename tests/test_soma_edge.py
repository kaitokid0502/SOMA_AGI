"""Unit and integration tests for the Edge-Adaptive SOMA AGI package."""

from __future__ import annotations

import os
import tempfile
import unittest

from SOMA_edge.agent import EdgeSOMAAgent
from SOMA_edge.config import EdgeConfig
from SOMA_edge.hardware import HardwareProfile, HardwareProfiler, HardwareTier, classify_tier
from SOMA_edge.sensors import CodeSandbox


class TestHardwareAndConfig(unittest.TestCase):
    def test_classify_tiers(self) -> None:
        self.assertEqual(classify_tier(24.0, 64.0, True), HardwareTier.TIER_A_WORKSTATION)
        self.assertEqual(classify_tier(6.0, 16.0, True), HardwareTier.TIER_B_LAPTOP)
        self.assertEqual(classify_tier(0.0, 8.0, False), HardwareTier.TIER_C_EDGE)
        self.assertEqual(classify_tier(0.0, 2.0, False), HardwareTier.TIER_D_MICRO)

    def test_host_profiler_runs(self) -> None:
        hw = HardwareProfiler.profile()
        self.assertGreater(hw.cpu_cores, 0)
        self.assertGreater(hw.ram_gb, 0.0)
        self.assertIsInstance(hw.tier, HardwareTier)

    def test_config_scales_for_raspberry_pi(self) -> None:
        pi_profile = HardwareProfile(
            os_name="Linux",
            arch="aarch64",
            cpu_cores=4,
            ram_gb=8.0,
            has_cuda=False,
            gpu_name=None,
            vram_gb=0.0,
            is_arm_edge=True,
            tier=HardwareTier.TIER_C_EDGE,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EdgeConfig.from_hardware(pi_profile, work_dir=tmp)
            self.assertEqual(cfg.backend, "llamacpp")
            self.assertEqual(cfg.snn_dim, 1024)
            self.assertEqual(cfg.n_gpu_layers, 0)
            self.assertFalse(cfg.enable_lora)
            self.assertFalse(cfg.enable_grpo)


class TestSandbox(unittest.TestCase):
    def test_blocks_dangerous_imports(self) -> None:
        res = CodeSandbox.execute("import subprocess\nprint('hi')")
        self.assertIn("Sandbox Rejected", res)

    def test_runs_safe_python(self) -> None:
        res = CodeSandbox.execute("print(2 + 40)")
        self.assertEqual(res, "42")


class TestEdgeAgentLifecycle(unittest.TestCase):
    def test_end_to_end_cycle_on_simulated_edge(self) -> None:
        edge_profile = HardwareProfile(
            os_name="Linux",
            arch="aarch64",
            cpu_cores=4,
            ram_gb=4.0,
            has_cuda=False,
            gpu_name=None,
            vram_gb=0.0,
            is_arm_edge=True,
            tier=HardwareTier.TIER_C_EDGE,
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = EdgeConfig.from_hardware(edge_profile, work_dir=tmp)
            cfg.embedding_model = "hashing"
            agent = EdgeSOMAAgent(config=cfg, profile=edge_profile, allow_fallback=True)
            try:
                res1 = agent.perceive_and_act("Hello SOMA, explain your state")
                self.assertIn(res1["action"], {"SELF", "WEB", "TEACHER", "CODE"})
                self.assertGreater(res1["atp"], 0.0)

                res2 = agent.perceive_and_act("Run python code ```python\nprint(6 * 7)\n```")
                self.assertIn("action", res2)

                agent.record_feedback(1.0)
                sleep_res = agent.night_phase()
                self.assertEqual(sleep_res["age"], 1)
                self.assertEqual(sleep_res["replayed"], 2)
                self.assertTrue(os.path.exists(agent.state_path))
                self.assertTrue(os.path.exists(agent.seed_path))
            finally:
                agent.close()


if __name__ == "__main__":
    unittest.main()
