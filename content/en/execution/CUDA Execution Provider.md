---
title: CUDA Execution Provider
aliases:
  - CUDA EP
tags:
  - execution
  - cuda
  - ep
  - performance
status: maintained
lang: en
created: 2026-08-17
updated: 2026-12-18
translated_from: 47ef18b49b1f0d850c18ccd86e489cc9e1340370
translated_at: 2026-12-18
---

# CUDA Execution Provider

> [!summary] Question answered
> What does the native CUDA EP own, and how do kernels, streams, graph capture, VMM and weight residency fit together?

The CUDA EP implements the native EP contract on CUDA driver APIs, cuBLASLt,
cuDNN where applicable, and runtime-compiled kernels.

## Main components

```mermaid
flowchart TD
    EP[CudaExecutionProvider]
    REG[OpRegistry]
    RT[CudaRuntime<br/>context + streams]
    K[cuBLASLt / cuDNN / NVRTC kernels]
    CAP[CUDA graph capture]
    MEM[allocator / VMM]
    WEIGHT[weight paging + residency]
    TRACE[trace + metrics]

    EP --> REG
    EP --> RT
    REG --> K
    RT --> CAP
    RT --> MEM
    EP --> WEIGHT
    EP --> TRACE
```

## Kernel strategy

The EP prefers proven libraries where they fit and writes custom kernels for
measured gaps or fusion opportunities:

- GEMM family through cuBLASLt, including supported epilogues;
- selected cuDNN operations;
- NVRTC kernels for elementwise operations, attention, O(update) in-place
  `TensorScatter` (`past_ptr == output_ptr && update_ptr != output_ptr`), and
  window generation (`HannWindow`, `BlackmanWindow` and `HammingWindow`).
  `HammingWindow` uses fixed `25/46` and `21/46` coefficients and rejects
  `alpha`/`beta` in opsets 17–28; in opset 29+ it supports default `0.54`/`0.46`
  and custom `alpha`/`beta`. All three return `1.0` for symmetric `size=1`.
  NVRTC also provides full `RNN`/`GRU`/`LSTM` kernels (opsets 14/22, with
  `f16`/`bf16`/`f32`/`f64`, bidirectional execution and
  `sequence_lens`/`clip`/`linear_before_reset`/`peepholes`), and `TopK` for all
  12 ONNX numeric types, matching CPU NaN handling and the lower-index
  tie-breaking rule for `-0.0 == +0.0`. Floating-point `Resize` covers
  opsets 10–29 (`f16`/`bf16`/`f32`/`f64`, excluding integer types and the
  deprecated `tf_half_pixel_for_nn`). Common modes retain a fast N-D kernel;
  other combinations of `nearest`/`linear`/`cubic`/`tf_crop_and_resize`/
  `axes`/`exclude_outside`/`antialias` use a separable per-axis `f64` planner
  and a minimized workspace of `0`/`1`/`2` scratch buffers. All eight
  `pkg.torch.aten` opset 1 linear algebra kernels (`linalg_ops.cu` /
  `linalg_ops.rs`) cover real `f16`/`bf16`/`f32`/`f64` and packed `[..., 2]`
  `complex64`/`complex128` with `complex=1`. Variants that do not read status
  back to the host support CUDA graph capture;
- custom quantized, indexing, reduction and fused decode paths:
  - The standard prefill attention path (`standard_attention.rs`) uses tiled
    FlashAttention-2 kernels with no `SCORES` workspace for eligible shapes:
    `q_seq >= 2`, no QK output, `batch * q_heads <= 65535`, and Q/K and V head
    dimensions both `<= 256`. If both are `<= 128`, it uses `d128`. The
    `attention_flash_prefill_d128` / `attention_flash_prefill_d256` kernels
    use explicit `row_has_nan` tracking for exact NaN propagation and
    half-scaled running normalized outputs for numerical stability at
    `FLT_MAX` across multiple tiles. On `Qwen3-1.7B`, this reduces peak
    prefill VRAM by another `110 MiB` or so, putting it within about `58 MiB`
    of `llama.cpp`.
  - For `BlockQuantizedMatMul`, `BlockMatmulArchConfig` in `arch.rs` uses
    `CudaDeviceCapabilities` (SM count, L2 capacity and architecture
    generation) to automatically configure cooperative multi-warp
    parallelism for single-row decode (1/2/4 warps per column when `M == 1`)
    and L2-resident tiling, without changing the frozen Hopper `sm_90`
    profile. `block_quantized_matmul_fast.cu` provides coalesced, vectorized
    small-batch decode (zero workspace for `M <= 8`, with CUDA graph capture
    after module warm-up) and warp-per-block dequantization for 14 fast
    format kernel variants. They cover `gguf:q4_k`/`gguf:q4_0`/`gguf:q4_1`/
    `gguf:q5_0`/`gguf:q5_1`/`gguf:mxfp4` as well as `q6_k`/`q5_k`/`q3_k`/
    `q2_k`/`iq4_xs`/`q8_0`/`iq4_nl`/`mxfp4` and their aliases.
    The `mxfp4`/`iq4_nl`/`iq4_xs` 4-bit look-up tables move from
    `__constant__` to register-packed LUTs to avoid warp serialization in
    the constant cache. When `M >= 9`, there is no active capture and enough
    `StepScoped` workspace is available, both generic and fast formats
    (including generic formats such as `iq2_xxs`) use L2-tiled
    dequantization + `cuBLASLt` `GemmEx` for prefill. When the tiled FP32
    GEMM path applies, it reuses the `blas::GemmExPlan` cached by
    `BlockQuantizedMatMulKernel`; a descriptor or workspace mismatch falls
    back to uncached `blas::gemm_ex`. Cases that don't meet the prefill
    conditions fall back to the direct kernel. On an RTX 4060 Laptop GPU
    locked to `210 MHz` / `~8.5 W`, paired medians from three runs of
    `Qwen3-1.7B Q4_K_M` showed `pp512` improving 10.0× to `80.63 tok/s`
    and `tg128` improving 4.15× to `6.73 tok/s`, or `86.7%` of
    `llama.cpp` `tg128`. `Q8_0` `tg128` reached `96.1%` of `llama.cpp`.
  - Direct GGUF import (`PreparedImport` + `nxrt-mobius`) now supports native
    CUDA **single-graph decode capture** (`captures=1, fallbacks=0`). It
    adds zero-copy `view_outputs()` for CUDA `Squeeze`/`Identity`/`Flatten`/
    `Unsqueeze`, eliminates redundant per-operator host synchronizations in
    `movement.rs`/`standard_attention.rs` and supports mask-optional
    single-step decode when `attention_mask` is absent, ragged per-batch
    device-side attention lengths via `derive_len`/`dev_len`, coordination
    of symbolic KV dimensions for mixed global/sliding-window attention,
    and deferred validation receipts and error-boundary recovery for reads
    derived from device-side argmax. If the device is unavailable, the path
    fails closed rather than silently falling back to CPU. See
    [[architecture/GGUF and Mobius Graph Construction]].
  - In the `nxrt-session` executor, the EP-independent `streaming_free_pool`
    reuses transient device buffers during streaming prefill. The executor
    proactively retires installed device graphs during streaming execution,
    when segmented replay fails or when the capture plan is missing, and
    uses `capture_deferred_frees` to clean up deallocations deferred during
    capture. Running `Qwen3-1.7B-Q4_K_M` with
    `profile_native --ep cuda --steady` on a Windows RTX 4060 Laptop GPU
    brought peak committed VMM VRAM for the entire run to `1194 MiB`, down
    substantially from the previous `4530 MiB` prefill peak. Externally
    bound outputs automatically bypass zero-copy view forwarding so the
    caller's buffers always receive materialized bytes.

There is no build-time `nvcc` requirement for the core EP path: CUDA libraries
are dynamically loaded and NVRTC compiles relevant source at runtime.

Kernels remain model-agnostic. Head counts, dimensions, causal behavior and
scales come from graph structure/attributes/runtime data.

## Streams and fences

CUDA operations are asynchronous. The EP manages:

- compute stream ordering;
- copy-stream overlap;
- host-to-device/device-to-host/device-to-device transfer;
- compute/copy fences;
- synchronization before unsafe reuse or unmapping.

This is why raw allocator access cannot replace the EP execution context. A
pointer may be valid while the GPU still has pending users.

## CUDA graph capture and replay

Decode submits a set of GPU operations for every token it generates. CUDA Graph
can record eligible operations, then replay the same work with updated inputs.
This reduces the overhead of repeated submissions from the host. Native CUDA
decode tries capture by default where possible. Operations that cannot be
recorded can stay outside the graph and run as usual.

For example, a KV buffer can reserve fixed capacity while attention reads only
the valid history delimited by the mask. For kernels that support this binding,
the valid length can increase without changing the buffer's address or physical
shape, so attention can stay in the replay graph. Paths that rely on a cache
shape that changes at each step may need to run separately.

When diagnosing a run, check `captures`, `replays` and `fallbacks` together:
attempting capture is not the same as actually replaying a graph. The
[CUDA graph capture guide](../../docs/execution/CUDA_GRAPH_CAPTURE.md#fixed-capacity-attention)
describes the conditions for the fixed-capacity path and how to read the
segment logs.

## Memory and VMM

The EP can use ordinary CUDA allocation or an installed VMM arena. VMM separates
stable virtual address capacity from mapped physical bytes and enables
incremental KV growth and shared backing.

The mechanism is separated into `nxrt-cuda-memory` and re-exported for
compatibility. Governance, mapping and EP stream ordering remain distinct
responsibilities. See [[memory/Memory Management for Beginners]].

## Weight residency

Large models may keep, stream or map weights according to a residency policy.
The EP exposes:

- lazy/resident weight capability negotiation;
- paging and prefetch;
- pinned staging reuse;
- byte-aware residency metrics;
- explicit policy and fallback reporting.

The Governor approves capacity; the residency holder chooses victims. The
allocator does not decide which tensor is hot.

## Error and portability discipline

- Unsupported op/dtype/rank/device conditions return actionable errors.
- NVRTC failures preserve compiler logs.
- Exactly one supported CUDA binding version is selected at build time.
- Runtime kernels target the actual device rather than one datacenter GPU.
- Consumer WDDM behavior must not be inferred from Linux/TCC measurements.

## Formal sources

- [`nxrt-ep-cuda`](../../crates/nxrt-ep-cuda/src/lib.rs)
- [`CUDA_COVERAGE.md`](../../docs/execution/CUDA_COVERAGE.md)
- [`CUDA_EP_STATUS.md`](../../docs/execution/CUDA_EP_STATUS.md)
- [`CUDA_GRAPH_CAPTURE.md`](../../docs/execution/CUDA_GRAPH_CAPTURE.md)
- [`CUDA_STRATEGY.md`](../../docs/execution/CUDA_STRATEGY.md)
- [Build options for native CUDA and ORT CUDA](../../docs/build-features.md)

## Related notes

- [[execution/Execution Provider Contract]]
- [[performance/Performance Engineering Playbook]]
- [[observability/Tracing and Profiling]]
- [[memory/Memory Management for Beginners]]
