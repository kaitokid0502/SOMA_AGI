# SOMA Edge: Hardware-Adaptive Autopoietic AGI

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE.txt)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**SOMA Edge** (`SOMA_edge/`) is a modular, resource-adaptive AGI prototype modeled after the bio-inspired architecture of [Nezha-AGI](Nezha.py). It preserves Active Inference, a Spiking Neural Network (SNN) subconscious, neuro-endocrine modulation, Global Workspace arbitration, hybrid episodic/graph memory, and sleep consolidation—while automatically scaling across **workstations, 4–8 GB VRAM laptops, and CPU-only edge devices like the Raspberry Pi 5**.

---

## Key Features

- **Boot-Time Hardware Tiering (`HardwareProfiler`)**: Automatically detects CPU architecture (`amd64` / `aarch64`), cores, RAM, and CUDA VRAM to select one of four tiers (`tier_a_workstation`, `tier_b_laptop`, `tier_c_edge`, `tier_d_micro`).
- **Pluggable Inference Backends**:
  - `TransformersBackend`: 4-bit NF4 quantized PyTorch + optional PEFT LoRA for CUDA GPUs (Tiers A & B).
  - `LlamaCppBackend`: GGUF `Q4_K_M` inference for Raspberry Pi / ARM NEON and CPU-only hosts (Tiers B & C).
  - `RemoteBackend`: OpenAI-compatible HTTP client for Ollama, LM Studio, DeepSeek, or Qwen (Tier D & Cloud Teacher).
  - `EchoFallbackBackend`: Zero-dependency offline fallback for studying the cognitive loop without weights.
- **Dual-Mode `AdaptiveNeuralBridge`**: Injects `BridgeVAE` soft-prompt embeddings on PyTorch backends or serializes `[PHYSIOLOGICAL_TELEMETRY]` into the prompt for GGUF and API backends.
- **Soma & Affective Regulation**: CPU-native `SOMANeuralCortex` (LIF + 1/f pink noise + `LearnableTemporalIntegrator` + STDP), Ornstein-Uhlenbeck `NeuroEndocrineSystem` (`DA`, `NE`, `5-HT`, `Cortisol`), and background `AsyncAmygdala` threat monitoring.
- **Active Inference & Hybrid Memory**: `ActiveInferenceEngine` minimizes Expected Free Energy using `NeuralWorldModel`, backed by `BoundedMemoryStore` (SQLite + time-decayed vectors) and `GraphHippocampus` (KùzuDB with SQLite fallback).
- **Edge-Safe Tools**: Lightweight `WebSensor` (HTTP + text extraction) and subprocess-isolated `CodeSandbox` with AST import validation and timeouts.

---

## Project Structure

```text
├── run_edge.py                 # Interactive CLI entrypoint
├── pyproject.toml              # Package metadata & optional dependency groups
├── EDGE_SOMA_GUIDE.md          # Detailed architecture & troubleshooting guide
├── SOMA_edge/
│   ├── hardware.py             # HardwareProfiler & HardwareTier classification
│   ├── config.py               # Adaptive EdgeConfig & env/file overrides
│   ├── bridge.py               # Dual-mode AdaptiveNeuralBridge
│   ├── soma.py                 # NeuroEndocrineSystem, SOMANeuralCortex, AsyncAmygdala
│   ├── cognition.py            # GlobalWorkspace, ACC, NeuralWorldModel, ActiveInferenceEngine
│   ├── memory.py               # TieredEmbedder, BoundedMemoryStore, GraphHippocampus
│   ├── sensors.py              # WebSensor & CodeSandbox
│   ├── agent.py                # EdgeSOMAAgent lifecycle coordinator
│   └── backends/               # TransformersBackend, LlamaCppBackend, RemoteBackend, EchoFallback
├── tests/
│   └── test_soma_edge.py       # Unit & integration tests

```

---

## Quick Start

### 1. Create a Virtual Environment & Install
```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate
```

Choose the dependency profile for your hardware:
- **NVIDIA GPU Laptop / Workstation (CUDA)**:
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu128
  pip install -e ".[gpu]"
  ```
- **Raspberry Pi 5 / Edge CPU (GGUF)**:
  ```bash
  CMAKE_ARGS="-DGGML_NATIVE=ON" pip install llama-cpp-python --no-cache-dir
  pip install -e ".[edge]"
  ```
- **Minimal / Remote API (Ollama, LM Studio, Cloud)**:
  ```bash
  pip install -e .
  ```

### 2. Run SOMA Edge
```bash
python run_edge.py
```

Interactive commands: `status`, `good`, `bad`, `feed`, `sleep`, `quit`.

For backend environment overrides (`SOMA_BACKEND`, `SOMA_TIER`, `SOMA_GGUF_PATH`, Ollama setup, and resolved issues), see [EDGE_SOMA_GUIDE.md](EDGE_SOMA_GUIDE.md).

### 3. Run Tests
```bash
python -m unittest discover -s tests -v
```

---

## License & Attribution

Licensed under the **Apache License 2.0** — see [LICENSE.txt](LICENSE.txt).  
Modeled after [Nezha-AGI](Nezha.py) (`Copyright 2025 Yanwei Liu`).
