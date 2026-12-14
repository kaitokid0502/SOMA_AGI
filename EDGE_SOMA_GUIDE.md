# Edge-SOMA AGI: Architecture & User Guide

**Edge-SOMA** (`SOMA_edge/`) is a modular, hardware-adaptive reimplementation of the autopoietic AGI architecture in `SOMA.py`. It preserves the core bio-inspired mechanisms—Active Inference, a Spiking Neural Network (SNN) subconscious, neuro-endocrine modulation, Global Workspace arbitration, hybrid episodic/graph memory, and sleep consolidation—while scaling automatically from workstations down to laptops and Raspberry Pi edge devices.

---

## 1. Project Structure

```text
SOMA-AGI-main/
├── SOMA.py                          # Original V14.0 monolithic reference implementation
├── run_edge.py                       # CLI entrypoint for Edge-SOMA
├── EDGE_SOMA_GUIDE.md               # This guide
├── SOMA_edge/
│   ├── __init__.py                   # Package metadata
│   ├── hardware.py                   # HardwareProfiler & HardwareTier classification
│   ├── config.py                     # Tier-adaptive EdgeConfig & env/file overrides
│   ├── bridge.py                     # Dual-mode AdaptiveNeuralBridge (Soft-Prompt VAE + Telemetry)
│   ├── soma.py                       # NeuroEndocrineSystem, SOMANeuralCortex (SNN), AsyncAmygdala
│   ├── cognition.py                  # GlobalWorkspace, ACC, NeuralWorldModel, ActiveInferenceEngine
│   ├── memory.py                     # TieredEmbedder, BoundedMemoryStore (SQLite), GraphHippocampus (KuzuDB)
│   ├── sensors.py                    # Lightweight WebSensor & subprocess-isolated CodeSandbox
│   ├── agent.py                      # EdgeSOMAAgent lifecycle coordinator
│   └── backends/
│       ├── __init__.py
│       ├── base.py                   # InferenceBackend ABC, GenerationParams, EchoFallbackBackend, BackendFactory
│       ├── transformers_backend.py   # 4-bit NF4 PyTorch + optional LoRA backend (Tier A / B)
│       ├── llamacpp_backend.py       # GGUF llama-cpp-python backend (Tier B / C, ARM NEON)
│       └── remote_backend.py         # OpenAI-compatible HTTP backend (Tier D / Ollama / CloudTeacher)
└── tests/
    └── test_SOMA_edge.py            # Unit & integration tests
```

---

## 2. How Edge-SOMA Works

### 2.1 Boot-Time Hardware Profiling (`hardware.py` & `config.py`)
When `EdgeSOMAAgent` starts, `HardwareProfiler.profile()` inspects OS, CPU architecture (`amd64` / `aarch64`), logical cores, physical RAM, and NVIDIA CUDA VRAM, then maps the host to one of four tiers:

| Tier | Detection Rule | Default Backend & Model | `SNN_DIM` | Embedder |
| :--- | :--- | :--- | :--- | :--- |
| **`tier_a_workstation`** | CUDA VRAM ≥ 14 GB | `transformers` (`Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4 + LoRA) | `16384` | `BAAI/bge-m3` (1024d) |
| **`tier_b_laptop`** | CUDA VRAM ≥ 3.5 GB | `transformers` (`Qwen/Qwen2.5-1.5B-Instruct`, 4-bit NF4 + LoRA) | `4096` | `all-MiniLM-L6-v2` (384d) |
| **`tier_c_edge`** | No/small GPU, RAM ≥ 3.5 GB | `llamacpp` (GGUF `Q4_K_M`, CPU/ARM NEON) | `1024` | `all-MiniLM-L6-v2` (384d) |
| **`tier_d_micro`** | RAM < 3.5 GB | `remote` (OpenAI-compatible API) | `512` | `hashing` (256d) |

If the selected backend's dependencies or model weights are unavailable, `BackendFactory.create(..., allow_fallback=True)` automatically falls back to `EchoFallbackBackend` so the cognitive loop can still be studied offline without crashing.

### 2.2 Perception–Action Cycle (`EdgeSOMAAgent.perceive_and_act`)
Each user turn executes the following loop in `SOMA_edge/agent.py`:

1. **Encoding & SNN Reflex**: `TieredEmbedder` encodes the input text into a dense vector (using `sentence-transformers` or a zero-dependency hashing fallback). `SOMANeuralCortex.step()` adds 1/f pink noise, runs a leaky integrate-and-fire (LIF) spike pass with `LearnableTemporalIntegrator`, and applies a lightweight Hebbian/STDP update.
2. **Surprise & Threat Monitoring**:
   - `AnteriorCingulateCortex` computes cosine-based cognitive surprise relative to recent context.
   - `AsyncAmygdala` runs in a background daemon thread, decaying fear over time and spiking if threat keywords are detected. If fear crosses `0.8`, lateral inhibition (`is_hijacked = True`) restricts actions to `["SELF", "WEB"]` until fear drops below `0.6`.
3. **Neuro-Endocrine Modulation**: `NeuroEndocrineSystem` updates `dopamine`, `norepinephrine`, `serotonin`, and `cortisol` via Ornstein-Uhlenbeck steps and translates them into `GenerationParams` (`temperature`, `top_p`, `repetition_penalty`).
4. **Global Workspace Arbitration**: `GlobalWorkspace` collects salience-weighted signals from `ACC`, `AMYGDALA`, `MEMORY` (both `BoundedMemoryStore` and `GraphHippocampus`), and `USER`, broadcasting the top-salience context.
5. **Active Inference Action Selection**: `ActiveInferenceEngine` queries `NeuralWorldModel` for each allowed action in `["SELF", "WEB", "TEACHER", "CODE"]` and picks the one minimizing Expected Free Energy:
   $$\text{EFE} = \text{ATP Risk} + \text{Predicted Entropy} - \beta \cdot \text{Uncertainty} - \text{Intent Bonus}$$
   where $\beta = (\text{ATP} - 50) / 50$. When ATP is high, $\beta > 0$ encourages exploration (`WEB` / `CODE`); when ATP is low, $\beta < 0$ enforces conservatism (`SELF`).
6. **Tool Execution & Dual-Mode Bridge**:
   - `WEB`: Fetches a lightweight text summary via `WebSensor` (`requests` + HTML stripping, no Chrome required).
   - `CODE`: Extracts ` ```python ... ``` ` blocks and executes them in `CodeSandbox` (isolated `python -I` subprocess with AST import blocking and a 5s timeout).
   - `AdaptiveNeuralBridge`: Injects `BridgeVAE` soft-prompt embeddings if the backend supports `inputs_embeds`, or serializes `[PHYSIOLOGICAL_TELEMETRY]` into the system prompt for GGUF / remote backends.
7. **Memory & World Model Logging**: Logs the interaction to SQLite (`edge_memory.db`), adds a knowledge triple to `GraphHippocampus` (KùzuDB or SQLite fallback), and records `(atp_delta, entropy_delta)` for `NeuralWorldModel`.

### 2.3 Sleep Consolidation (`night_phase`)
Running `sleep` triggers `EdgeSOMAAgent.night_phase()`, which updates `NeuralWorldModel` action statistics from buffered experiences, increments `age`, restores `+20.0` ATP, saves `biological_state.json` and `snn_cortex.pt`, and exports a generational `seed.json` snapshot.

---

## 3. How to Use Edge-SOMA

### 3.1 Basic Launch (Interactive CLI)
Run the CLI from the project root:
```powershell
python run_edge.py
```

On startup, it prints the detected hardware profile, tier, active backend, `SNN_DIM`, and embedder.

#### Interactive Commands
| Command | Effect |
| :--- | :--- |
| `<any text>` | Runs one `perceive_and_act()` cycle |
| `status` | Prints current `ATP`, `Entropy`, `Fear`, and `SNN_Act` |
| `good` | Records positive reward (`+1.0`), boosts dopamine, and restores ATP |
| `bad` | Records negative reward (`-1.0`) and updates endocrine state |
| `feed` | Restores `ATP` to `100.0` and saves state |
| `sleep` | Runs `night_phase()` consolidation and saves `seed.json` |
| `quit` | Stops background threads, closes backend, and saves state |

### 3.2 Selecting a Backend via Environment Variables

#### Option A: Local Ollama / LM Studio or Cloud API (`remote` backend)
Works on any OS (Windows, Linux, macOS, Raspberry Pi) without `torch` or `bitsandbytes`:
```powershell
$env:SOMA_BACKEND="remote"
$env:SOMA_TEACHER_URL="http://localhost:11434/v1"
$env:SOMA_TEACHER_MODEL="qwen2.5:1.5b"
$env:SOMA_TEACHER_KEY="ollama"
python run_edge.py
```

#### Option B: Raspberry Pi 5 / Edge CPU with GGUF (`llamacpp` backend)
1. Install `llama-cpp-python` (on Pi 5, compile with ARM NEON: `CMAKE_ARGS="-DGGML_NATIVE=ON" pip install llama-cpp-python --no-cache-dir`).
2. Download a `Q4_K_M` GGUF model (e.g., Qwen2.5-1.5B-Instruct) and point to it:
```bash
export SOMA_BACKEND=llamacpp
export SOMA_GGUF_PATH=./SOMA_edge_data/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
python3 run_edge.py
```

#### Option C: NVIDIA GPU Laptop / Workstation (`transformers` backend)
Requires Python 3.10–3.12 with CUDA PyTorch, `transformers`, `bitsandbytes`, `accelerate`, and `peft` (plus `triton-windows` on Windows if required by your `bitsandbytes`/`transformers` version):
```powershell
$env:SOMA_BACKEND="transformers"
$env:SOMA_MODEL="Qwen/Qwen2.5-1.5B-Instruct"
python run_edge.py
```

#### Option D: Override Hardware Tier Manually
Force any tier (`tier_a_workstation`, `tier_b_laptop`, `tier_c_edge`, `tier_d_micro`) for testing:
```powershell
$env:SOMA_TIER="tier_c_edge"
python run_edge.py
```

### 3.3 Running the Test Suite
Verify all modules (tier classification, Raspberry Pi config scaling, sandbox security, and end-to-end agent lifecycle) with:
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 4. Troubleshooting & Resolved Issues Log

| Error Encountered | Root Cause | Solution Applied |
| :--- | :--- | :--- |
| `transformers unavailable: No module named 'triton'` (when running global `python`) | Global `C:\Python314\python.exe` only had CPU `torch` and lacked `transformers` / `bitsandbytes` / `peft`. | Installed `torch-2.11.0+cu128`, `transformers`, `bitsandbytes`, `accelerate`, `peft`, `sentence-transformers` into `venv/`, and launched with `.\venv\Scripts\python.exe run_edge.py`. |
| `Kernel repository 'kernels-community/rotary' could not verify publisher trust status` | `transformers` 5.x attempts to fetch/verify remote Hugging Face kernels by default when loading `Qwen2.5`. | Updated `TransformersBackend.__init__` in [transformers_backend.py](file:///e:/Download/SOMA-AGI-main/SOMA-AGI-main/SOMA_edge/backends/transformers_backend.py) to pass `attn_implementation="sdpa"` and `use_kernels=False`. |
| `TypeError: embedding(): argument 'indices' (position 2) must be Tensor, not BatchEncoding` | `tokenizer.apply_chat_template(..., return_tensors="pt")` returns a `BatchEncoding` dict-like object in `transformers` 5.x instead of a raw `Tensor`. | Updated `TransformersBackend.generate()` in [transformers_backend.py](file:///e:/Download/SOMA-AGI-main/SOMA-AGI-main/SOMA_edge/backends/transformers_backend.py) to extract `encoded["input_ids"]` when `hasattr(encoded, "keys")`. |
| `FutureWarning: get_sentence_embedding_dimension has been renamed to get_embedding_dimension` | `sentence-transformers` 6.x renamed `get_sentence_embedding_dimension()` to `get_embedding_dimension()`. | Updated `TieredEmbedder.__init__` in [memory.py](file:///e:/Download/SOMA-AGI-main/SOMA-AGI-main/SOMA_edge/memory.py) to prefer `get_embedding_dimension()` with fallback. |
| `WinError 32` on Windows temp directory cleanup in tests | `with sqlite3.connect(...)` commits transactions on exit but does not close the file handle on Windows. | Wrapped SQLite connections with `contextlib.closing(...)` in [memory.py](file:///e:/Download/SOMA-AGI-main/SOMA-AGI-main/SOMA_edge/memory.py). |

