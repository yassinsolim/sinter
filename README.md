# Sinter — Native Apple Silicon Metal 4 LLM Inference Engine

**Sinter** is a native Apple Silicon (**Metal 4 / Apple M5 Neural Accelerators**) port of [Basalt](https://github.com/jesdga95/basalt), built for running ultra-compressed **STQ-Trellis** Mixture-of-Experts models like **Qwen4-35B-A3B** locally on unified-memory Macs with minimal RAM footprint and automatic idle deallocation.

> For the original NVIDIA Blackwell CUDA / ROCm documentation, see [docs/about.md](docs/about.md) and [docs/index.md](docs/models/index.md).

---

## Quick start for a 24 GB Mac

```sh
git clone https://github.com/yassinsolim/sinter
cd sinter
./sinter up
```

`sinter up` checks the Mac, picks a model and a memory budget that fit it, and serves a chat page and an OpenAI-compatible API at <http://127.0.0.1:8000>. It asks before it installs or downloads anything. `./sinter doctor` checks the Mac without starting anything, and `./sinter up --dry-run` shows the command it would run.

Chats resume fast after a restart: the engine keeps what it has read of them, encrypted, in `~/Library/Caches/Splash`, in up to a quarter of the free disk space and at most 32 GiB. `--no-saved-chats` saves nothing after the server stops; chats saved earlier go after 14 days unused, or when you delete the folder.

Qwen4 sometimes ends a turn while still thinking, which a coding agent takes for a finished one. The launcher turns on the engine's guard against that (`--strict-thinking auto`).

It needs an M3 or newer and macOS 26.4 or later. No build is needed: it runs the [Splash](https://github.com/incoai/splash) engine (Apache-2.0) from Homebrew, which is faster than Sinter's own Metal engine.

| Mode | Model | Download | Use it for |
|---|---|---|---|
| `balanced` (default) | Qwen4-35B-A3B `UD-IQ3_XXS`, 3-bit | 28.8 GB | Everything, above all long prompts and coding agents |
| `--mode quality` | [Muse Glimmer 1.5](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF) `3.1bpw` | 12.5 GB | Hard questions and code with short prompts |
| `--mode fast` | Qwen4-35B-A3B `UD-IQ2_XXS`, 2-bit | 23.9 GB | Chat |

Avoid `fast` for long coding tasks. In [one tester's 40-minute coding task](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/65), a larger 2-bit version than this one scored 6.6 where the original model scored 43.1, over six runs each with a wide spread.

### Why it fits

- **Experts stream from the SSD.** Qwen4 uses 8 of 256 experts per layer for each token. The engine keeps the busiest ones in memory (59% of them in `balanced`) and reads the rest when needed. 96% of lookups while writing were found in memory.
- **The 11.5 GB n-gram table stays on the SSD.**
- **A small draft model** guesses several tokens ahead, which makes up for the SSD reads.
- **A 14 GiB budget** leaves about 9 GB for macOS and other apps. Raising the GPU limit (`iogpu.wired_limit_mb`) is not needed.
- **8.5 GB of that budget is set aside for experts** (`--expert-memory 8500M`). Left on automatic, the engine kept 48% of the experts with other apps open, not 59%, and wrote code and edits 16–18% slower.

### Measured on a 24 GB M5

MacBook Pro with a 10-core GPU, macOS 26.6.2, on battery, other apps open. Medians of three runs, except where one is noted:

| Setup | Prose | Code | Editing a file | After an 8K prompt | Reading that prompt | Memory free |
|---|---|---|---|---|---|---|
| **`balanced`** | 57 tok/s | 79 | 85 | 50 | 1,512 tok/s | 18% |
| `quality`, one run | 32 | 52 | 88 | 23 | 298 | 18% |
| `fast`, one run | 75 | 102 | 82 | 70 | 1,701 | 20% |
| `balanced` before: Splash 1.8.2, automatic | 49 | 57 | 57 | 41 | 1,083 | 24% |

Plugged in, with Homebrew's 1.9.3, `balanced` wrote prose at 69 tok/s, code at 90 and edits at 98, and read the 8K prompt at 1,734 tok/s (two runs).

`balanced` read a 63K prompt in 41 s and answered the next message in 0.2 s.

Time to the first token of a 24K-token prompt the server had read before it was restarted, one or two runs each:

| Mode | Saved chats | `--no-saved-chats` |
|---|---|---|
| `balanced` | 0.5–0.6 s | 15.4 s |
| `quality` | 0.3 s | 84 s (its first read) |

**What did not help.** Against `balanced`, averaged over the four writing tests, with the range that noise allows:

| Change | Writing speed | Rounds |
|---|---|---|
| 15 GiB, 9500M for experts | +4% ± 8 | 6 |
| 16 GiB, 10500M for experts | +3% ± 7, with 12% of memory left free | 3 |
| 14 GiB, 9000M for experts | +4% ± 5 | 3 |
| [RadixArk's draft model](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | +1% ± 4 | 3 |
| 256 MB for the n-gram table (`--ple-memory 256M`) | −3% ± 1 | 3 |

An earlier test with other prompts, one run each, compared engines on the same Qwen4 files:

| Engine | Writing, 3-bit | Writing, 2-bit | Reading a 6K prompt |
|---|---|---|---|
| Splash 1.8.2 | 49–61 tok/s | 57–79 tok/s | 1,194–1,213 tok/s |
| llama.cpp 1.1.1 | 32–34 | 37–39 | 502–542 |
| Sinter's own engine, STQ 2.75 bpw | 18–24 | | 86 |

**Answers.** On 12 small coding, math and lookup tasks that grade themselves, run twice at low reasoning effort, `quality` passed 23 and `balanced` 20 of 24. `quality` wrote about a third as many tokens, so it finished in 100 s a run where `balanced` took 167 s. That is too few tasks to rank the models in general.

These figures are from Splash 1.9.3, built from its source. 16 GB and 32 GB or larger Macs get the file Splash's documentation recommends and its automatic memory sizing, which are not tested here.

---

# Sinter's own Metal engine

The rest of this page covers the native engine in this repository, which runs `.basalt` packs.

## Highlights (Apple Silicon Metal 4)

- **Native Metal 4 + M5 Neural Accelerator (NAX) kernels**:
  - `mpp::tensor_ops::matmul2d` **FP16-activation × INT8-weight NAX GEMM** (`gemm_nax_f16_i8w_nt`) for batched prefill — eliminates INT8 activation quantization error while running on M5 Neural Accelerators (`100 tok/s` at 1.9K tokens, `89.5 tok/s` past 2,051 tokens).
  - **Expert-grouped 4-slot STQ-Trellis** (`2.75 bpw`) GEMM (`stq_group_slots_f32` + `stq_grouped_{gu,down}_gemm_f32`) for Qwen4-35B-A3B's 512 routed experts (`top_k = 8`, `kMaxPrefillChunk = 128`).
  - **Fused decode epilogue** (`stq_down_post_combine_hc_f32`): combines STQ down post-Hadamard + MoE combine + 4-stream HC residual write into one dispatch per layer (**80 fewer dispatches & barriers/token**, **25.3 tok/s** decode).
  - **Batched Query-Sparse Attention (>2,051 tokens)** (`qsa_block_scores_batch_f32` → `qsa_block_topk_batch_f32` → `qsa_prefill_attn_fp4kv_sel`): exact top-2051 radix selection across all `T` queries in 3 parallel GPU dispatches.
  - **NVMe Disk-Backed Prefix Cache (`~/.cache/sinter/`)**: persists recurrent GDN/PLE state + QSA NVFP4 KV cache + QSA indexer pooled blocks at `4,096`-token milestones and the `<|im_end|>` system-prompt boundary (with strict header/file-size validation). Identical prompts restore cleanly across full `unload()`/`load()` cycles (`max_logit_diff = 0.000000` on `1,685 / 1,707` tokens in CTest); across fresh live OMP sessions after unload, the shared static prefix (`4,096 / 17,509` tokens) is restored from disk before OMP's dynamic per-session context diverges.
  - **Optional Lossless BF16 PLE Override (`--ple-override`, `--ple-dtype bf16|q8_0|iq4_nl`)**: streams the full 38.1 GiB (`160,003,584 × 128` BF16) official Qwen4-35B-A3B n-gram lookup table directly from NVMe with **0 extra RAM** (`98.0 tok/s` prefill, `18.4 tok/s` decode at `262,144` context).
  - Optional **DFlash2** 5-layer speculative drafter (`SINTER_SPECULATIVE=1`, FP32-activation verification matching `step()` greedy tokens identically; `worst_abs_logit_diff = 0.000007` short, `0.000010` >2,051 sparse QSA).
- **Zero-dependency OpenAI-compatible HTTP server (`sinter-serve`)**:
  - Auto-loads on first request (~2.6 s) and frees all ~12.9 GiB Metal UMA back to **~16 MiB idle RSS** after `--sleep-idle-seconds` (default 300 s) or `POST /models/unload`.
  - Live token-by-token **SSE streaming** (`stream: true`) with `<think>…</think>` → `reasoning_content` splitting, partial-tag-safe `<tool_call>` streaming, and client-disconnect cancellation during prefill.
  - Full **sampling** (`temperature`, `top_k`, `top_p`, `min_p`, `seed`, `stop`) and **Qwen XML tool-calling** (`tools`, `tool_choice`, `tool_calls`).

---

## Measured Benchmarks (MacBook Pro M5, 24 GB Unified Memory, macOS 26.6.2)

Hardware: Apple M5 (10-core GPU, Metal 4 / NAX, 24 GB UMA, `recommendedMaxWorkingSetSize = 17.76 GiB`)  
Model: `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` (`12.88 GiB` default, PLE streamed directly from NVMe SSD via `F_NOCACHE`)

| Metric | Measured Result | Notes |
|---|---|---|
| **Cold model load** | **2.59 – 4.57 s** | Reads pack into Metal shared unified buffers (`F_NOCACHE`) |
| **Idle daemon RSS** | **~16 MiB** | After `--sleep-idle-seconds` or `POST /models/unload` |
| **Active Metal GPU alloc** | **12.88 GiB** (default) / **13.42 GiB** (`SINTER_SPECULATIVE=1`) | DFlash2 weights (524 MiB) only loaded when opt-in; safe on 24 GB MacBook Pro |
| **Batched Prefill (<=2K, FP16 NAX + Grouped STQ)** | **100.0 tok/s** | 1,953-token prompt, `kMaxPrefillChunk = 128`, zero INT8 activation quant error |
| **Long-Context Prefill (>2,051 Sparse QSA)** | **89.5 tok/s** (4K) / **82.6 tok/s** (17.5K) | Batched parallel sparse indexer + top-2051 attention (`212.12 s` cold for 17,521-token OMP prompt) |
| **RAM-Warm Multi-Turn Prefix Cache (same session)** | **0.57 – 1.17 s server prefill** | Live OMP `--continue`: `17,509 / 17,542–17,603` tokens cached (`17.34 s` full tool-calling round trip) |
| **NVMe Disk Prefix Cache (after full `unload()`)** | **4,096 / 17,509 tok** restored (live OMP) | `163.09 s` server prefill / `174.64 s` wall on a fresh OMP session (dynamic context diverges after ~4.1K); `1,685 / 1,707` tok restored with `max_logit_diff = 0.000000` on identical system prompt |
| **Autoregressive Decode (Fused Epilogue)** | **25.3 tok/s** (short) / **17.3 – 17.5 tok/s** (17.5K ctx) | Default 1-token path, greedy & sampled output |
| **DFlash2 Speculative Decode** | **15.3 tok/s** (short) / up to **5.50 avg accept** (long ctx) | Opt-in (`SINTER_SPECULATIVE=1`), greedy token match (`worst_abs_logit_diff <= 1e-5` vs `step()`) |
| **Direct-SSD PLE Latency** | **~0.25 ms / token** | Overlapped with embedding + Layer 0 on NVMe |

For this engine beside Splash and `llama.cpp`, see [Measured on a 24 GB M5](#measured-on-a-24-gb-m5).

> **Why DFlash2 is opt-in (`SINTER_SPECULATIVE=1`):** DFlash2 verification uses the FP32-activation INT8 batch GEMM (`gemm_i8_batch_f32`) and batched sparse QSA selection beyond 2,051 tokens so speculative greedy output matches standard `step()` token-for-token (`worst_abs_logit_diff = 0.000007` short, `0.000010` >2,051, verified by `qwen4_parity` CTest). On Apple M5's 10-core GPU, block-8 MoE verification + partial-accept prefix replay is slower than fused 1-token decode (`15.3` vs `25.3 tok/s`) on short prompts, so DFlash2 is disabled by default and opt-in via `SINTER_SPECULATIVE=1`.
## Requirements (macOS / Apple Silicon)

- **Apple Silicon Mac** (M5 recommended for Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerators; M3/M4 supported via Metal 3.2+ fallback paths).
- **macOS 26+** with **Xcode 26/27+** and the **Metal Toolchain** (`xcodebuild -downloadComponent MetalToolchain`).
- **CMake 3.30+**, **Ninja**, and Apple Clang.

---

## Build and run the native engine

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
