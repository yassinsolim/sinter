# Sinter — Native Apple Silicon Metal 4 LLM Inference Engine

**Sinter** is a native Apple Silicon (**Metal 4 / Apple M5 Neural Accelerators**) port of [Basalt](https://github.com/jesdga95/basalt), built for running ultra-compressed **STQ-Trellis** Mixture-of-Experts models like **Qwen4-35B-A3B** locally on unified-memory Macs with minimal RAM footprint and automatic idle deallocation.

> For the original NVIDIA Blackwell CUDA / ROCm documentation, see [docs/about.md](docs/about.md) and [docs/index.md](docs/models/index.md).

---

## Highlights (Apple Silicon Metal 4)

- **Native Metal 4 + M5 Neural Accelerator (NAX) kernels**:
  - `mpp::tensor_ops::matmul2d` hardware INT8 (`gemm_nax_i8_nt`) and FP8/BF16 tiled GEMM kernels for batched prefill (`66.3 tok/s` at 347 tokens on M5).
  - Custom **STQ-Trellis** (`2.75 bpw`) fused dequantize + FWHT + matvec/batched-matmul kernels for Qwen4-35B-A3B's 512 routed experts (`top_k = 8`).
  - Native **Gated DeltaNet (GDN)** causal conv1d + register-resident recurrence, **QSA** (Sparse Indexer + GQA), **Hyper-Connection** residual routing, and **Direct-SSD PLE** (`F_NOCACHE` async `pread` streaming from NVMe so the 13+ GiB PLE lookup table never consumes unified RAM).
  - Optional **DFlash2** 5-layer speculative drafter (`SINTER_SPECULATIVE=1`, block-8 verification, 2.7–3.6 avg accepted tokens/round).
- **Zero-dependency OpenAI-compatible HTTP server (`sinter-serve`)**:
  - Auto-loads the model on the first inference request (~4.5 s) and automatically frees all ~13 GiB of Metal unified memory back to **~16 MiB idle RSS** after `--sleep-idle-seconds` (default 300 s) or via `POST /models/unload`.
  - Live token-by-token **SSE streaming** (`stream: true`) with `<thought>…</thought>` → `reasoning_content` splitting.
  - Full **sampling** (`temperature`, `top_k`, `top_p`, `min_p`, `seed`, `stop`) and **Qwen tool-calling** (`tools`, `tool_choice`, `<tool_call>` parsing into OpenAI `tool_calls`).
  - Drop-in discovery for **OMP** (`llama.cpp/qwen4-local` at `127.0.0.1:8080`, `131,072` context).

---

## Measured Benchmarks (MacBook Pro M5, 24 GB Unified Memory, macOS 26.6.2)

Hardware: Apple M5 (10-core GPU, Metal 4 / NAX, 24 GB UMA)  
Model: `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` (12.84 GiB base / 13.37 GiB with DFlash2 weights, PLE streamed directly from NVMe SSD)

| Metric | Measured Result | Notes |
|---|---|---|
| **Cold model load** | **2.67 – 4.57 s** | Reads pack into Metal shared unified buffers (`F_NOCACHE`) |
| **Idle daemon RSS** | **~16 MiB** | After `--sleep-idle-seconds` or `POST /models/unload` |
| **Active Metal GPU alloc** | **12.88 GiB** (default) / **13.37 GiB** (`SINTER_SPECULATIVE=1`) | DFlash2 weights (524 MiB) only loaded when opt-in; safe on 24 GB MacBook Pro |
| **Batched Prefill (M5 NAX + Grouped STQ)** | **108.4 tok/s** | 1,953-token prompt, `kMaxPrefillChunk = 128`, 4-slot expert-grouped STQ GEMM |
| **Warm Multi-Turn Prefix Cache** | **~1.9 s / turn** (`>7,000 tok/s` effective) | Checkpoints GDN + QSA + PLE recurrent state across turns (512-token stride + prompt end) |
| **Autoregressive Decode** | **19.6 – 24.1 tok/s** | Default 1-token path, exact greedy & sampled output |
| **DFlash2 Speculative Decode** | **15.3 tok/s** (short) / up to **5.50 avg accept** (long ctx) | Opt-in (`SINTER_SPECULATIVE=1`), exact float-activation verification matching `step()` bit-for-bit |
| **Direct-SSD PLE Latency** | **~0.25 ms / token** | Overlapped with embedding + Layer 0 on NVMe |

### Comparison vs `llama.cpp` on the same 24 GB M5 Mac (1,953-token prompt)

| Engine | Model Quant | Active Memory | Cold Prefill | Warm Turn (Prefix Cache) | Decode Speed |
|---|---|---|---|---|---|
| **Sinter (Metal 4)** | `STQ-2.750bpw-12GB.basalt` | **12.88 GiB** | **108.4 tok/s** (18.0 s) | **1.92 s** (32 tok reply) | **19.6 – 24.1 tok/s** |
| `llama.cpp` (`UD-IQ3_XXS`) | `IQ3_XXS` GGUF (~26.7 GB) | ~16.0 GiB + swap | 46.8 tok/s (45.3 s) | 2.50 s (16 tok reply) | 4.9 – 7.4 tok/s |
> **Why DFlash2 is opt-in (`SINTER_SPECULATIVE=1`):** DFlash2 verification uses the exact FP32-activation INT8 batch GEMM (`gemm_i8_batch_f32`) and per-query sparse QSA selection beyond 2051 tokens so speculative greedy output matches standard `step()` token-for-token (verified by `qwen4_parity` CTest). On Apple M5's 10-core GPU, block-8 MoE verification + partial-accept prefix replay is slower than 1-token decode (`15.3` vs `24.1 tok/s`) on short general prompts, so DFlash2 is disabled by default and opt-in via `SINTER_SPECULATIVE=1`.

---

## Requirements (macOS / Apple Silicon)

- **Apple Silicon Mac** (M5 recommended for Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerators; M3/M4 supported via Metal 3.2+ fallback paths).
- **macOS 26+** with **Xcode 26/27+** and the **Metal Toolchain** (`xcodebuild -downloadComponent MetalToolchain`).
- **CMake 3.30+**, **Ninja**, and Apple Clang.

---

## Quick Start (macOS)

### 1. Build Sinter

```sh
git clone https://github.com/yassinsolim/sinter
cd sinter
cmake --preset metal-tests
cmake --build --preset metal-tests
```
- `build-metal/sinter.metallib` — compiled Metal 4 shader library
- `build-metal/sinter-run` — standalone CLI inference & benchmark runner
- `build-metal/sinter-serve` — OpenAI-compatible HTTP server with auto-load / idle-unload
- Unit & parity tests (`metal_kernels`, `tokenizer_test`, `direct_file_async`, `ple_hash_parity`, `ple_reader_concurrency_test`, `qwen4_parity`)

```sh
ctest --test-dir build-metal --output-on-failure
```

### 2. Download a Qwen4-35B-A3B STQ Pack

```sh
uv tool run --from huggingface-hub hf download \
  jesdga/Qwen4-35B-A3B-Basalt \
  Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt \
  --local-dir ~/Models/Qwen4-35B-A3B-Basalt
```

### 3. Run Standalone CLI (`sinter-run`)

```sh
./build-metal/sinter-run \
  ~/Models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt \
  ./build-metal/sinter.metallib \
  "The capital of France is" 64 4096
```

To test opt-in DFlash2 speculative decoding:

```sh
SINTER_SPECULATIVE=1 ./build-metal/sinter-run \
  ~/Models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt \
  ./build-metal/sinter.metallib \
  "The capital of France is" 64 4096
```

### 4. Run the Auto-Loading Server (`sinter-serve`)

```sh
./build-metal/sinter-serve \
  --model ~/Models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt \
  --metallib ./build-metal/sinter.metallib \
  --alias qwen4-local \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 131072 \
  --sleep-idle-seconds 300
```

#### Server Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | `GET` | Returns `{"status":"ok","loaded":true\|false}` |
| `/v1/models` | `GET` | OpenAI + OMP model discovery (`context_length`, `status.value`) |
| `/v1/chat/completions` | `POST` | Chat completions (`stream: true\|false`, `temperature`, `top_k`, `top_p`, `min_p`, `seed`, `stop`, `tools`, `tool_choice`) |
| `/models/unload` | `POST` | Immediately unloads Metal buffers back to ~16 MiB RSS |

#### Example Request

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-local",
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 128,
    "stream": true,
    "messages": [{"role": "user", "content": "Explain Apple Silicon unified memory in two sentences."}]
  }'
```

### 5. macOS LaunchAgent (Always-Ready, Auto-Unloading)

To keep `sinter-serve` running at login (~16 MiB idle, auto-loads on first OMP chat, auto-unloads after 5 minutes of inactivity), install `~/Library/LaunchAgents/com.yassin.sinter-serve.plist` and load it with:

```sh
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.yassin.sinter-serve.plist
```

---

## Architecture Overview

| Component | Path | Responsibility |
|---|---|---|
| **Metal 4 Device & Stream** | `src/gpu/metal/metal_runtime.{hpp,mm}` | `MTLDevice`, `MTL4CommandQueue`/`MTLCommandBuffer`, unified shared buffers, pipeline cache |
| **Qwen4 Metal Engine** | `src/gpu/metal/qwen4_metal_engine.{hpp,cpp}` | Full 40-layer Qwen4-35B-A3B forward pass (decode, NAX batched prefill, streaming callback, sampling, DFlash2) |
| **NAX Prefill Shaders** | `src/gpu/metal/kernels/prefill_batch.metal` | M5 `mpp::tensor_ops::matmul2d` INT8/FP8/BF16 GEMM, batched GDN, QSA, MoE router/combine, PLE |
| **STQ-Trellis Shaders** | `src/gpu/metal/kernels/stq_pair.metal` | Fused 2.75 bpw trellis dequant + FWHT + SwiGLU for routed MoE experts |
| **Qwen4 Decode Shaders** | `src/gpu/metal/kernels/qwen4_ops.metal` | Single-token GDN, QSA sparse indexer + GQA, Hyper-Connection, PLE, INT8/FP8/BF16 GEMV |
| **DFlash2 Drafter Shaders** | `src/gpu/metal/kernels/dflash2.metal` | 5-layer Q8_0 drafter, dynamic conv, sliding-window GQA, GPU tap scatter |
| **Direct-SSD PLE Reader** | `src/core/direct_file_posix.cpp` | `F_NOCACHE` async pread worker pool for zero-RAM PLE table streaming |
| **HTTP Server** | `tools/sinter_serve.cpp` | Zero-dependency POSIX socket HTTP/1.1 + SSE server, Qwen chat/tool formatter, idle reaper |

---

## Credits & License

- Ported from [Basalt](https://github.com/jesdga95/basalt) (MIT).
- See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and [LICENSE](LICENSE) (MIT).
