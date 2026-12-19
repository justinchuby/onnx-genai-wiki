---
title: CPU Execution Provider
aliases:
  - CPU EP
tags:
  - execution
  - cpu
  - ep
  - performance
status: maintained
lang: en
created: 2026-08-17
updated: 2026-12-17
translated_from: 06dbfe3531a21f347c03b5d436c853a150aec915
translated_at: 2026-12-18
---

# CPU Execution Provider

> [!summary] Question answered
> How does the native CPU EP balance portability, correctness, SIMD performance, threading and memory?

The CPU EP is both a portable execution backend and the native runtime's most
accessible correctness baseline. It implements the shared
[[execution/Execution Provider Contract]] and registers kernels by ONNX
domain/op type.

## Backend strategy

```text
ONNX node
  ↓ registry + shape/dtype checks
CPU kernel
  ├── portable Generic/reference path
  ├── built-in SIMD paths (x86 AVX2/AVX-512 & AArch64 NEON/dot/i8mm)
  └── Apple Accelerate GEMM/GEMV path on macOS when available
```

`nxrt-ep-cpu` no longer depends on `mlas-sys` or vendored MLAS, and a crate unit
test prevents those dependencies from being reintroduced. Numeric and matrix
computation uses the repository's own Rust/SIMD microkernels and native platform
math libraries. A few non-numeric operators, such as `RegexFullMatch`, use
the bundled C++ RE2 library, statically linked through `build.rs`.

The portable path matters even when an optimized path exists:

- it runs without a vendor toolkit;
- it provides a correctness comparison;
- it prevents a missing ISA from becoming a runtime failure;
- it gives tests a simple mechanism to isolate optimized-path bugs.

## Runtime capability, not build-machine identity

Fast paths should be selected from runtime CPU capabilities and tensor
requirements. AVX-512/AVX2/NEON/SVE availability changes speed, not semantics.
Unsupported instructions must degrade to a correct path.

Kernels are shape- and dtype-driven. Model names and fixed hidden dimensions do
not belong in the EP.

## Hot-path architecture

The CPU EP includes:

- blocked/register-tiled GEMM and SIMD backends;
- quantized matmul and MoE kernels;
- attention, normalization, indexing and data-movement kernels;
- a full set of SIMD microkernels for transcendental activations, reductions and
  normalization, with fast paths selected by operator and layout:
  - `simd_activations` / `simd_activations_neon` and `activations.rs` cover `erf`,
    `erf_gelu`, `erf_gelu_bias`, `tanh`, `tanh_gelu`, `tanh_gelu_bias`
    (`FastGelu`), `sigmoid`, `exp`, `quick_gelu`, `log`, `mish`, `selu`, `elu`,
    `celu`, `softplus` (cancellation-free Sterbenz/Kahan `log1p`), `sin`, `cos`
    (4-part Cody–Waite `pi/2` reduction) and `silu` on both x86_64 AVX2+FMA and
    AArch64 NEON. On x86_64, `silu` dispatches in order from AVX-512F+FMA to
    AVX2+FMA to scalar. Unary operators using `prepare_mapped_reading` support
    fused L1-tiled narrowing for contiguous 16-bit outputs (x86 `Float16` also
    requires F16C). `BiasGelu` and biased `FastGelu` broadcast biases by row and
    use per-row staging for `Float32` outputs eligible for direct writes; 16-bit
    outputs go through a dense `f32` buffer before narrowing. The remaining
    trigonometric and hyperbolic unary operators (`Tan`/`Sinh`/`Cosh`/`Asin`/
    `Acos`/`Atan`/`Asinh`/`Acosh`/`Atanh`) use `run_chunked_fn` for
    `task_runtime` parallelism;
  - `where_op.rs`, `logical.rs`, `dense_elementwise.rs`, `elementwise.rs`,
    `unary_math.rs` and `cast.rs`:
    - `where_op.rs` and `logical.rs` support trailing-axis broadcast collapsing,
      zero-copy `Cow` borrowing, direct `MaybeUninit<u8>` writes, NEON/AVX2
      vectorization (`1/2/4`-byte `Where`, `Not`, `And`/`Or`/`Xor`/`Eq`, and
      `f32`/`i32` comparisons) and parallelism with
      `task_runtime::chunk_runs_mut`;
    - `strided.rs` provides shared helpers for matching strides on non-unit axes
      (`strides_match_nonunit`), decomposing 2D row strides
      (`row_strided_layout`) and preserving strict pointer provenance
      (`SyncConstPtr<T>` / `SyncMutPtr<T>`). For dense views with noncanonical
      strides on unit axes, `activations.rs`, `elementwise.rs`, `unary_math.rs`
      and `dense_elementwise.rs` (`Relu`/`Clip`) can pass the view through
      without copying. For 2D row-strided Float32 `Slice` views with gaps
      between rows, `activations.rs`, `elementwise.rs`
      (`Add`/`Sub`/`Mul`/`Div`) and `unary_math.rs` use a row-by-row zero-copy
      fast path. `dense_elementwise.rs` falls back to ordinary materialization
      for non-dense views;
    - `dense_elementwise.rs` (`Relu`/`Clip`) has 32-lane unrolled AVX2
      microkernels on x86_64 and NEON microkernels with matching NaN edge
      semantics on AArch64. Built-in operators use a controlled `DirectUninitOp`
      to write directly into `&mut [MaybeUninit<f32>]`, avoiding stack copies.
      Both `f16` and `bf16` reuse L1-tiled encoding and decoding in `dtype.rs`.
      Large tensors (`>= 64 Ki` elements) run in parallel via
      `task_runtime::chunk_runs_mut` with boundaries aligned to 1024 elements;
    - `cast.rs` provides L1-tiled SIMD `Float16 <-> BFloat16` conversion
      (x86_64 F16C+AVX2 and little-endian AArch64 NEON), parallel `Cast` and
      direct `copy_to_uninit` writes for same-type fixed-width integers.
      Parallel operators sensitive to floating-point rounding, subnormals or
      exception trapping are gated by `task_runtime::caller_has_standard_fp_mode()`.
      It checks the AArch64 `FPCR`, including the `AH` and exception trap bits,
      and the x86_64 `MXCSR` mode and exception mask bits. Recently updated
      parallel operators also use the RAII `StandardFpModeGuard::enter()` in
      worker callbacks to temporarily normalize the FP control registers of
      external host-pool threads and restore them on exit. Threads already in
      standard mode incur no register writes. `cast.rs` only checks the caller,
      while row-strided Float32 `Add`/`Sub`/`Mul`/`Div` still chunk directly
      without checking FP mode. Some paths without an explicit Rayon pool use
      `task_runtime::can_parallelize()` as a quick precheck, accounting for the
      ORT host pool and current native affinity. `task_runtime` still makes
      the final fan-out decision using the selected pool width and minimum
      grain size; explicit Rayon pool paths schedule by Rayon thread count;
  - `softmax` / `softmax_neon` and `log_softmax` share `exp4`/`exp8`
    polynomials. On contiguous AVX2/NEON rows, `LogSoftmax` accumulates in
    `f32` within each 256-element block and folds the block sums into `f64`
    (scalar rows and `inner != 1` remain `f32`), avoiding an intermediate
    write to `dst`. For non-last axes (`inner > 1`), `Softmax` and `LogSoftmax`
    use sequential scans with `STRIDED_COL_TILE = 128` stack tiles and
    multithreaded dispatch with `StandardFpModeGuard`;
  - `i128` / `checked_add` overflow checks for axes and indices and
    multithreaded dispatch via `task_runtime` + `StandardFpModeGuard` are
    widely used for normalization, selection, scans and spatial vision
    operators. This covers `layernorm`, `norm_ops`
    (`GroupNormalization`/`InstanceNormalization`/`PRelu`), `LpNormalization`
    (writeback through a workspace snapshot), `MeanVarianceNormalization`,
    `Hardmax`, all 10 floating-point reductions (`ReduceMean` and 9 other
    `Reduce*` operators, with native `f64` and overflow recovery),
    `ArgMax`/`ArgMin` (4× unrolled AVX2/NEON SIMD filtering), `TopK` (four-tier
    selection and exact strided-output overlap detection bounded to 65,536
    elements, with conservative rejection beyond the limit),
    `CumSum`/`CumProd`/`LogCumSumExp` (`SCAN_COL_TILE = 128` tiling and
    `can_run_in_place`), `GatherElements`/`GatherND`/`Scatter*`/`OneHot`,
    `Resize` (no longer uses `rayon`; covers `nearest`/`linear`/`cubic`/
    `antialias`), six pooling operators and
    `Col2Im`/`GridSample`/`RoiAlign`/`MaxRoiPool` (native `f64` throughout,
    with no silent `f64 -> f32` truncation), and the generic
    `execute_generic_native_typed` path for `Einsum`. Paths that do not use a
    workspace favor zero-copy `to_dense_borrowed<T>` borrowing and safe direct
    writes into uninitialized `MaybeUninit<T>` storage;
  - `linalg_ops/` implements eight `pkg.torch.aten` opset 1 linear algebra
    operators (`linalg_inv`, `linalg_cholesky_ex`, `linalg_solve_triangular`,
    `linalg_lu_factor_ex`, `linalg_lu_solve`, `linalg_qr`, `linalg_svd`,
    `linalg_eigh`, covering `f16`/`bf16`/`f32`/`f64`). They share blocked
    BLAS-3 primitives: on x86_64, `f32` reuses `x86_sgemm` `6×16` SGEMM and
    `f64` uses `4×8` AVX2+FMA DGEMM; on AArch64 both use `4×8` NEON+FMA GEMM.
    These are supplemented by blocked `SYRK` and eight-mode blocked `TRSM`.
    The EP claims the operators directly rather than inlining the model's
    fallback `FunctionProto` body;
  - quantized projection, attention and runtime scheduling:
    - `block_quantized_matmul` provides `fused_fp32.rs` (bit-exact AVX2+FMA
      microkernels at `0 ULP`, covering `rows == 1/2/>=3` and all block
      widths `qk = 1/32/64/128/256`, with direct writes to uninitialized
      destinations and preservation of the no-bias `-0.0` sign bit). It also
      provides matching 4-bit nibble LUT decoders for x86_64 AVX2 and AArch64
      NEON (`Mxfp4`, `Iq4Nl`, `Iq4Xs`) that preserve the exact
      `0.0 * NaN -> 0.0` behavior when `block[0] == 0xff`;
    - `packed_bank/{avx2,neon}.rs` provides direct projection microkernels for
      `Format::Mxfp4` on AVX-512F+BW+FMA, AVX2+FMA and AArch64 NEON
      (`vqtbl1q_s8` + `vfmaq_f32`, with 8-/4-row tiles). They share the
      conservative single-row no-overflow bound `mxfp4_safe_max_exp`, a
      whole-row `fallback_mask` and a final per-row finiteness check.
      `packed_projection/{q8_0_rows8,q5_k_rows8,q6_k_rows8}.rs` provides
      8-row repacked layouts governed by `DerivedWeightMemory`, parallel
      repacking through `task_runtime::chunk_runs_mut` with no `unsafe`,
      AVX-512BW+VNNI `rows16`/`rows8`/GEMM and non-saturating AVX2 `Q8_0`
      dot products (plus fused M=1 `SwiGLU` striping for `Q8_0`).
      `simd_quant.rs` provides bit-exact NEON (`FRINTA`) and AVX2
      `MatMulNBits` activation quantizers. `attention/storage.rs` and
      `sdpa/storage.rs` support in-place KV cache binding for standard
      Float32 `ai.onnx::Attention`, single-pass GQA F16 decode partitioned
      by `kv_head` (`d=64`/`d=128`), AVX-512 decode softmax and direct
      AVX-512+AVX2+FMA Float32 GQA decode. The latter requires `q_seq == 1`,
      equal K/V head dimensions that are a multiple of 16 and `<= 256`,
      `group 1..=8`, and the SDPA core configured with `NoBias`,
      `!cfg.causal`, no softcap, no QK capture and `SplitSqrt` scaling.
      ONNX `is_causal` can also qualify when it is fully expressible as key
      bounds + `NoBias`. On `q_seq == 1` requests, rank-3 input
      `[B, 1, H*D]` (logical layout `[B, 1, H, D]`) and rank-4 BHSD
      `[B, H, 1, D]` have equivalent memory layouts, so no transpose is
      needed on any platform. Direct zero-copy Q reads and Y writes still
      require contiguous, aligned, non-aliasing host Float32 tensors.
      `f16`/`bf16` outputs instead go through staging before narrowing;
    - packed `pkg.gguf` projections and MoE use separate paths. For
      Float32 `pkg.gguf::MulMat` with a supported format and bound constant
      weights, `AffineMatMulFusion` lowers it to `BlockQuantizedMatMul`,
      enabling dense packed fusions. The GGUF LoRA streaming proof in
      `parameter_overlay` independently admits validated `Q8_0`/`Q4_K`
      `pkg.gguf::MulMat`. Both the half-precision `HalfWeightMatMul`
      (`packed_matmul.rs`) and `half_gemv.rs` now use
      `task_runtime::chunk_runs_mut`; AArch64 BF16 fixes alignment at 8 rows
      for all widths to preserve bit identity across serial, Rayon and
      `task_runtime` execution. For grouped MoE, `SpecializeGgufFunctions`
      specializes directly to `PackedGroupedSwiGLU` / `PackedExpertMlp`,
      using zero-copy borrowing of contiguous `f32`, per-worker scratch
      reuse, SIMD SiLU and `task_runtime` (with support for throttling by an
      explicit Rayon pool);
    - `task_runtime` unifies CPU parallel scheduling for `BlockQuantized*`,
      `CausalConvWithState`, `LinearAttention`, `StorageAttention`,
      `elementwise`, `half_gemv`, `HalfWeightMatMul`, `Q8_0` NEON and
      `Gemm` decode GEMV, avoiding core contention from two spinning pools.
      Its `SeqCst` sleeping-worker count avoids unnecessary wake-up system
      calls during spinning. In `dispatch.rs`, the `nxrt-session` executor
      rounds internal host-accessible outputs in the `64 KiB–16 MiB` range
      up into buckets at `64 KiB` / `256 KiB` / `1 MiB` granularity, excluding
      graph outputs and private host arenas. It tracks exact logical lengths
      separately via `buffer_logical_lens` when capacity exceeds logical
      size. In `materialize_initializers`, it also directly borrows nonempty,
      producerless, non-overridable read-only inline or external initializers
      on host-accessible EPs subject to `host_dtype_alignment`, avoiding
      unnecessary alignment copies.
- EP-specific fusion/optimization passes;
- host parallelism, decode affinity and NUMA-aware support;
- weight-offload placement and host-cache mechanisms.

The session should observe a `Kernel`, not which internal GEMM implementation ran.

## Threading lessons

Thread count is part of the algorithm:

- per-thread scratch multiplied by worker count can become a process-scale memory
  claim;
- nested parallelism can oversubscribe cores;
- decode often benefits from a bounded worker pool rather than all available
  hardware threads;
- NUMA placement can dominate arithmetic improvements for large weights;
- process affinity and runtime thread budgets are different controls.

Any resident per-thread or per-kernel buffer that scales with model weight or
thread count must be planned in actual bytes and be declinable.

## Persistent caches

CPU performance may use:

- transposed weight caches;
- dense/widened weight caches;
- quantized packed-B buffers;
- resident dequantized weights;
- reusable large host allocations;
- accumulator scratch pools.

> [!warning] A cache is a memory policy
> If it outlives one kernel call and scales with weights or threads, it must be
> declared before allocation, charged by actual footprint and have a correct
> fallback when declined.

## Soundness contract for uninitialized outputs and direct writes

Output buffers allocated by `HostAllocator` or ORT are **uninitialized** by
default. Every CPU EP fast path that writes directly to an output tensor
(elementwise, activations, normalization, RoPE, softmax, reduction, pooling,
GEMM, MatMul, MatMulNBits, QLinearMatMul, Attention, LinearAttention,
CausalConv and PackedGroupedMatMul) shares one invariant: **never construct
`&mut [T]` over uninitialized memory**. The paths enforce it in three ways:

1. **Typed writes into uninitialized memory.** Elementwise, activations,
   normalization, RoPE, softmax, reduction, GEMM, QLinearMatMul, CausalConv,
   LinearAttention and similar paths either write to `&mut [MaybeUninit<T>]`
   directly or use `copy_nonoverlapping` with raw pointers.
2. **Deferred-initialization output slot (`OutputSlot`).** `MatMul`,
   `FusedMatMulBias`, `FusedGemm` and `MatMulNBits` use
   `matmul::operation::OutputSlot` to delay zero-initializing `DirectUninit`
   until every fallible check succeeds (operand validation, host memory
   admission and `g_idx` bounds checks). Errors leave caller outputs
   untouched. `PackedGroupedMatMul` similarly zero-initializes the direct
   destination via a raw pointer only after all routing validation succeeds.
3. **Up-front checks, conservative aliasing checks and multi-output isolation.**
   Before writing directly, paths complete `validate()`, nonempty/alignment
   checks and overflow-safe byte-range checks. For inputs that might have
   negative or padded strides, they use the conservative bounding-range
   check `view_may_overlap_output` to decide whether to fall back to staging.
   Multi-output operators also check that outputs do not overlap, such as
   `output` and `present_state` for `CausalConvWithState`.

Focused Miri regressions for these direct-write paths pass locally under
Stacked Borrows and Tree Borrows. The `miri.yml` CI workflow runs the workspace
Miri suite and explicitly enables `-Zmiri-tree-borrows` for nested
`task_runtime` tests. Platform-specific SIMD, inline assembly and platform
acceleration libraries (Accelerate/BNNS) are gated with `not(miri)`, so the
same memory contract can be verified directly in Miri.

## Correctness and performance gates

An optimization should preserve:

- output values within the justified tolerance;
- byte-identical token IDs where deterministic generation is expected;
- supported shapes/dtypes/opsets;
- explicit fallback behavior;
- bounded persistent memory;
- portability to machines without the fast ISA.

Kernel-vs-old-kernel speedup is insufficient evidence. Compare production shapes
against the relevant ORT CPU EP or another strong baseline.

## Formal sources

- [`nxrt-ep-cpu`](../../crates/nxrt-ep-cpu/src/lib.rs)
- [`docs/performance/KERNEL_PERF.md`](../../docs/performance/KERNEL_PERF.md)
- [`docs/performance/CPU_MATMUL_ASSIGNMENT.md`](../../docs/performance/CPU_MATMUL_ASSIGNMENT.md)
- [`CPU EP vs ORT benchmark`](../../docs/benchmarks/2026-08-15-cpu-ep-vs-ort-attention-moe.md)
- [`docs/architecture/CROSS_PLATFORM.md`](../../docs/architecture/CROSS_PLATFORM.md)

## Related notes

- [[execution/Execution Provider Contract]]
- [[architecture/Quantization and Packed Formats]]
- [[performance/Performance Engineering Playbook]]
- [[memory/Memory Management for Beginners]]
