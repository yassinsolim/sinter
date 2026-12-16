# Sinter — Native Apple Silicon Metal 4 Port Plan

Sinter is a native Apple Silicon (Metal 4 / M5 Neural Accelerators) port of [jesdga95/basalt](https://github.com/jesdga95/basalt), built as the macOS/Metal sibling to [yassinsolim/caldera](https://github.com/yassinsolim/caldera) (AMD HIP/ROCm).

## 1. Target Hardware Profile (Measured)

| Property | Value (This Machine) | Implication |
|---|---|---|
| SoC | Apple M5 (4P + 6E CPU, 10-core GPU) | `MTLGPUFamilyMetal4` + `MTLGPUFamilyApple10` (NAX matrix units) |
| Unified Memory | 24 GiB (`17.76 GiB` `recommendedMaxWorkingSetSize`, `13.32 GiB` `maxBufferLength`) | Single physical memory budget; large tensors (>13.3 GiB) must be split across buffers or streamed |
| Memory Bandwidth | ~153 GB/s | Decode is bandwidth-bound; prefill is compute-bound (NAX gives ~3.5–4× TTFT speedup over M4) |
| Threadgroup Memory | 32 KiB (`maxThreadgroupMemoryLength`) | Tile sizes for GEMM/attention/MoE must fit in ≤32 KiB |
| Toolchain | macOS 26.6.2, Xcode 27.3, Metal 4 SDK, `MetalPerformancePrimitives.framework`, `metalfe-32023.928` | Supports `metal::tensor` + `mpp::tensor_ops::matmul2d` (NAX) natively in `.metal` shaders |

## 2. Why Native Metal 4 Beats Generic Backends on M5 24 GB

1. **Direct M5 NAX Prefill (`mpp::tensor_ops::matmul2d`)**:
   - Standard `simdgroup_matrix` leaves M5 Neural Accelerators idle.
   - Using Metal 4 `tensor_ops::matmul2d` for FP16/BF16/INT8 prefill + NAX Flash Attention + split-K for long K + SwiGLU epilogue fusion delivers ~65–70% prefill speedup over non-NAX Metal kernels (and ~3.5–4× over M4).
2. **Compressed Native `.basalt` Storage (Zero Whole-Weight Expansion)**:
   - Retain `.basalt` v2/v3 container compatibility (`NVFP4`, `MXFP4`, `IQ4_NL`, `Q4_K`, `Q6_K`, `Q8_0`, `INT8`, `FP8`, `EXL3`/`STQ-Trellis`).
   - Decode GEMV reads packed 3–4 bit weights directly with `ushort4`/`uint4` coalesced loads, register-resident E2M1/IQ4_NL LUTs, and `simd_sum` reductions — approaching the 153 GB/s bandwidth roofline (~45–60 tok/s theoretical for Qwen4-35B-A3B 3-bit active weights).
   - Prefill expands compressed weights tile-locally into threadgroup/register FP16/INT8 fragments fed directly into M5 NAX `matmul2d`.
3. **24 GB UMA + Direct SSD PLE + Bounded Expert Working Set**:
   - Qwen4-35B-A3B (`qwen4exp`, `kA3b` shape: 40 layers = 30 GDN + 10 QSA, 256 routed experts top-8 + 1 shared, 4 HC streams, layer-1 PLE):
     - Full NVFP4 experts alone ≈ 16.88 GiB; resident PLE table ≈ 10.73 GiB → cannot both stay resident in 24 GiB.
     - With STQ 2.75–3.0 bpw packs (~10.5–11.4 GiB experts) or bounded UMA expert cache + direct `pread` SSD PLE (`--ple-io direct`, ~0 RAM for PLE) + 4-bit KV cache (`nvfp4`/`q4_0`), the entire working set stays under `recommendedMaxWorkingSetSize` (17.76 GiB) with zero macOS swap thrashing.
   - Zero-copy `MTLResourceStorageModeShared` eliminates PCIe H2D/D2H staging for metadata, router outputs, PLE rows, and CPU↔GPU handoffs.
4. **Low-Overhead Command Batching (CUDA Graph Replacement)**:
   - Replace CUDA graph capture/replay with single-command-buffer / single-compute-encoder multi-dispatch batching (and `MTL4CommandBuffer` / `MTL4ArgumentTable` where beneficial), cutting per-token CPU dispatch overhead to microseconds.
5. **On-Demand Lifecycle & Idle Deallocation**:
   - Built-in idle sleep/unload in `serve/` (`service_sleep.py`) releases Metal buffers back to macOS when idle so OMP chats automatically wake and sleep the engine cleanly.

## 3. Architecture Boundary (Unlike Caldera's HIP Shim)

Caldera could alias CUDA to HIP because HIP compiles single-source `.cu` files. Metal separates host (Objective-C++ `.mm`) from device (MSL `.metal` → `.air` → `.metallib`). Therefore Sinter introduces a clean `BASALT_BACKEND=METAL` build mode alongside `CUDA`:

```
include/basalt/gpu/
  metal_runtime.hpp       # Pure C++20 header (no Obj-C types) for device, buffers, streams/queues, events, pipelines
src/gpu/metal/
  metal_runtime.mm        # Objective-C++ ARC implementation wrapping MTLDevice, MTLCommandQueue, MTLBuffer, .metallib
  kernels/
    common.metal          # E2M1/IQ4_NL/UE4M3/UE8M0 decode helpers, simd reductions, fast math
    gemv_quant.metal      # NVFP4, MXFP4, IQ4_NL, Q8_0, INT8, FP8 decode GEMV
    gemm_nax.metal        # Metal 4 mpp::tensor_ops::matmul2d (FP16/INT8 + tile-local FP4 expansion)
    norm_rope.metal       # RMSNorm, weighted RMSNorm, partial M-RoPE, SwiGLU/SiLU, hyper-connections
    gdn.metal             # Gated Delta-Net causal conv4 + recurrent state update + speculative rollback
    qsa.metal             # QSA indexer, top-k block select, NAX Flash Attention, paged 4-bit KV cache
    moe_qwen4.metal       # Router top-8, grouped expert GEMV/GEMM, shared expert, HC write
```

## 4. Phased Implementation Plan
### Phase 0 — Bootstrap & Darwin Platform (Current)
- [x] Verify M5 hardware (`Metal4` + `Apple10`, `17.76 GiB` working set) and install `MetalToolchain`.
- [x] Fork `jesdga95/basalt` → `yassinsolim/sinter` (`upstream` tracks `jesdga95/basalt`).
- [ ] Port `src/platform/*` to macOS/Darwin (`sysctl`, `vm_statistics64`, `F_NOCACHE` for direct I/O, `mach_vm`/`mmap`, `_NSGetExecutablePath`, `pthread` QoS instead of Linux `/proc` & `memfd_create`).
- [ ] Add `BASALT_BACKEND=METAL` to CMake with native `.metal` → `.air` → `sinter.metallib` compilation rules (`-std=metal4.0`).
- [ ] Verify `platform`, `model_file`, `artifact`, and `kernels_cpu` (Arm64 NEON) compile and pass CPU unit tests on macOS.

### Phase 1 — Metal 4 Runtime Core & Microbenchmark Harness
- [ ] Implement `src/gpu/metal/metal_runtime.mm` (UMA buffer pool with `StorageModeShared`, command buffer/encoder batching, pipeline cache, `MTLEvent` sync, memory pressure queries).
- [ ] Implement and benchmark first Metal 4 kernels:
  1. `gemv_nvfp4` / `gemv_iq4_nl` / `gemv_i8` (measure effective GB/s vs 153 GB/s M5 roofline).
  2. `gemm_nax_f16` / `gemm_nax_i8` using `mpp::tensor_ops::matmul2d` (measure TFLOPS vs `simdgroup_matrix`).
- [ ] Verify numerical parity against Basalt's CPU reference dequantizer (`src/artifact/dequant.cpp`).

### Phase 2 — `qwen4exp` (Qwen4-35B-A3B) End-to-End Bring-Up
- [ ] Port core ops: RMSNorm, partial M-RoPE, 4-stream hyper-connections (`hc_fp8` / `hc_fused`), SwiGLU, sampling.
- [ ] Port GDN (30 layers: 4-tap conv + SiLU + L2 norm + alpha/beta delta-rule recurrence + commit/rollback).
- [ ] Port QSA (10 layers: indexer + top-k block selection + paged 4-bit KV cache + NAX attention + sigmoid gate).
- [ ] Port MoE (router top-8 + grouped NVFP4/STQ/IQ4_NL experts + shared expert + bounded UMA expert cache).
- [ ] Wire Darwin direct-I/O PLE reader (`--ple-io direct`) and `serve/` OpenAI/Anthropic HTTP server with auto-sleep.

### Phase 3 — Optimization, Speculative Drafting & OMP Integration
- [ ] Add MTP / DFlash 2 speculative decoding on Metal (few-row NAX MMA verification + GDN/QSA commit).
- [ ] Tune threadgroup occupancy, split-K prefill, and SwiGLU/HC kernel fusion.
- [ ] Benchmark Sinter vs `llama.cpp` on M5 24 GB (TTFT at 4K/16K/32K/100K, decode tok/s, peak RSS, swap = 0).
- [ ] Wire Sinter into OMP as a local provider with automatic on-demand wake and idle deallocation.
