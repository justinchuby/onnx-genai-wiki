---
title: Quantization and Packed Formats
aliases:
  - 量化与打包格式
  - DequantizePacked
  - MatMulNBits
  - Packed Quantization
tags:
  - architecture
  - quantization
  - formats
  - performance
status: maintained
lang: en
created: 2026-12-16
updated: 2026-12-16
translated_from: 7d22acd7865ab0017e9d9f2f38e78e039f146e7c
translated_at: 2026-12-18
---

# Quantization and Packed Formats

> [!summary] Question answered
> How does `nxrt` represent, validate, and efficiently execute GGUF packed block quantization,
> `MatMulNBits`, and `QLinearMatMul` across ONNX IR, a shared decoding library, and the execution providers (EPs)?

Inference for large language and multimodal models is almost always limited by the device memory
available for weights and by memory bandwidth. `nxrt` splits quantization into three independent
layers: **the packed storage format contract** (`nxrt-ir`), **reference decoders and codebooks
shared across backends** (`nxrt-quantization`), and **fused EP operators and derived caches
subject to memory governance** (`nxrt-ep-cpu` / `nxrt-ep-cuda` / Drift).

```mermaid
flowchart LR
    IR["nxrt-ir<br/>dequantize_packed::Format (28 profiles)<br/>packed_arithmetic::ActivationArithmetic"]
    Q["nxrt-quantization<br/>IQ codebooks + GGUF block decoders<br/>(gguf_blocks / q8_0)"]
    OPT["nxrt-optimizer / EP Passes<br/>AffineMatMulFusion → BlockQuantizedMatMul<br/>PackedMatMulFusion → TransposedHalfMatMul<br/>Grouped projection → PackedGroupedMatMul"]
    CPU["CPU EP<br/>MatMulNBits / QLinearMatMul / BlockQuantizedMatMul<br/>HalfWeightMatMul / PackedGroupedMatMul"]
    GPU["CUDA & Drift EP<br/>Fused kernels read packed weights directly"]

    IR --> OPT
    IR --> Q
    Q --> CPU
    Q --> GPU
    OPT --> CPU
    OPT --> GPU
```

## 1. `DequantizePacked-29`: Contracts for 28 packed formats

In `crates/nxrt-ir/src/dequantize_packed.rs`, the `Format` enum uses GGML tensor IDs as its
underlying discriminants (`#[repr(u8)]`). It describes 28 fixed-block packed layouts, each
with a fixed number of decoded elements (`width`) and compressed bytes (`bytes`) per block.
Every profile string starts with `gguf:`.

| Format family | Profile strings | Block width (elements) | Bytes per block | Typical use |
|---|---|---|---|---|
| Classical fixed-block | `gguf:q4_0`, `gguf:q4_1`, `gguf:q5_0`, `gguf:q5_1`, `gguf:q8_0`, `gguf:q8_1` | 32 | 18–36 | General-purpose 4/5/8-bit linear weights and calibration baselines |
| K-quant superblocks | `gguf:q2_k`, `gguf:q3_k`, `gguf:q4_k`, `gguf:q5_k`, `gguf:q6_k`, `gguf:q8_k` | 256 | 84–292 | Two-level scale compression for mainstream LLM decode weights |
| IQ codebook quantization | `gguf:iq1_s`, `gguf:iq1_m`, `gguf:iq2_xxs`, `gguf:iq2_xs`, `gguf:iq2_s`, `gguf:iq3_xxs`, `gguf:iq3_s`, `gguf:iq4_nl`, `gguf:iq4_xs` | 32 or 256 | 18–136 | Nonlinear codebooks at very low bit rates (1.5625–4.5 bpw) |
| Ternary / 1–2 bit | `gguf:tq1_0`, `gguf:tq2_0`, `gguf:q1_0`, `gguf:q2_0` | 64–256 | 18–66 | BitNet / very-low-bit compressed weights |
| Microscaled floating point and FP8 | `gguf:mxfp4`, `gguf:nvfp4`, `gguf:f8_e4m3` | 1 / 32 / 64 | 1 / 17 / 36 | OCP MXFP4, NVFP4, and FP8 weights |

The contract is validated in three stages:

- **Attribute parsing (`Metadata::from_node`)**: Validates the case-sensitive `format` profile,
  target `shape`, and floating-point output `dtype` (`Float32`/`Float16`/`BFloat16`/`Float64`),
  and computes the expected packed byte count and logical element count.
- **Placement-time static validation (`validate_claim`)**: When the shape and type are known
  statically, checks up front that the input is 1-D `Uint8` with the exact expected byte count,
  and rejects unfused declarations of non-`float32` activation arithmetic.
- **Execution-time tensor validation (for example, `crates/nxrt-ep-cpu/src/kernels/dequantize_packed.rs`)**:
  Performs final storage, alignment, and host accessibility checks on the actual bound input
  and output tensors.

## 2. Activation arithmetic is independent of storage format (`ActivationArithmetic`)

The packed weight **storage format** (for example, `gguf:q4_k`) and the **arithmetic used
on activations** are independent. `ActivationArithmetic` in
`crates/nxrt-ir/src/packed_arithmetic.rs` makes the latter explicit:

- `float32` (`block_layout_version = 1`, the default): Dequantize to floating point, then perform floating-point multiply-add.
- `q8_0` (`block_layout_version = 2`): Quantize activations in blocks of 32 elements (`amax/127`, f16 scale), then compute integer dot products with the weights.
- `q8_k` (`block_layout_version = 3`): Quantize activations in blocks of 256 elements using ggml `Q8_K` (f32 scale, ties-to-even rounding, sums for each group of 16 codes), then compute exact `i32` dot products with superblock weights.

> [!important] Explicit ABI version tags prevent silent fallback
> `ActivationArithmetic` is a semantic contract, not a performance hint:
> 1. Any non-`float32` `activation_arithmetic` must carry the matching `block_layout_version`
>    (`2` or `3`), so older operator factories cannot ignore an unknown attribute and silently
>    fall back to floating-point arithmetic.
> 2. A standalone `DequantizePacked` node has no activation operand. If it declares
>    non-`float32` arithmetic but is not fused into a packed projection operator that supports
>    the mode, `validate_claim` rejects it with an error.

## 3. Shared decoders and codebooks (`nxrt-quantization`)

`crates/nxrt-quantization` maintains the quantization primitives shared by the EPs:

- **Audited IQ codebooks**: Tables such as `IQ1S_GRID` and `IQ4_NL_CODEBOOK` match the
  upstream `llama.cpp` definitions byte for byte and retain `GGML_LICENSE`. CPU and GPU
  decoders share them.
- **Block-level reference decoders**: `gguf_blocks.rs` and `q8_0.rs` implement comprehensive
  bounds checks and block decoding, providing the numerical conformance reference for fused
  kernels. Under `cfg!(miri)`, the classical `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1` decoders in
  `gguf_blocks.rs` use `half::f16::to_f32_const()` via `f16_le_to_f32` to avoid AArch64
  `fcvt` inline assembly, allowing Miri to check the corresponding packed paths directly.

## 4. Four quantized matrix multiplication paths in the CPU EP

The CPU EP provides four zero-copy or memory-governed execution paths, depending on operator
semantics and the form of the inputs:

1. **`MatMulNBits`** (`crates/nxrt-ep-cpu/src/kernels/matmul_nbits.rs`):
   - `accuracy_level = 0` (exact f32 activations): With no `g_idx` and operands contiguous
     enough to borrow (`BorrowedInt4::new`), both symmetric and asymmetric 4-bit weights use
     the zero-copy `borrowed_affine_int4_matmul` path to decode on the fly, **without** a
     resident cache of expanded f32 weights. With enough rows, `x86_64` switches to GEBP
     prefill with fused dequantization.
   - `accuracy_level = 4` (CompInt8 / reduced-precision activations): Dispatch depends on
     the host ISA. ARM64 supports `kai_sdot` / `n16_sdot`. x86 with VNNI uses the direct
     `int4_matmul_m1` path. AVX2 without VNNI uses `int4_nibble` for few-row decode.
     The remaining cases use `int8_matmul` (AMX/VNNI).
   - **Governed derived caches and denial semantics**: Resident derived weights request
     their actual allocation size in bytes from the governor through `DerivedWeightMemory`.
     Denial of a native integer repack (`load_native_weight`) returns `EpError::Memory`
     immediately. If the dense f32 fallback (`load_dense_weight`) is denied, execution can
     fall back to blockwise decoding in `decoder_workspace`. `OutputSlot` ensures that
     `g_idx` validation or memory admission failures never modify the caller's output buffer.
2. **`QLinearMatMul`** (`crates/nxrt-ep-cpu/src/kernels/qlinear_matmul.rs`):
   - The `qgemm_native` integer microkernel accumulates into `i32`. `requantize_typed_rows`
     then preserves the exact evaluation order of `a_scale * b_scale / y_scale` and uses
     ties-to-even rounding.
   - Output is written directly into `&mut [MaybeUninit<u8>]`, enabling zero-copy writes to
     contiguous outputs and avoiding redundant zero-filling of staging workspaces for
     noncontiguous outputs.
3. **Fused packed and half-precision projections** (`BlockQuantizedMatMul` / `TransposedHalfMatMul` / `PackedMatMul`):
   - `AffineMatMulFusion` (`crates/nxrt-optimizer/src/quantized_matmul.rs`) fuses eligible
     GGUF dequantization and projection patterns into `BlockQuantizedMatMul`.
   - The CPU EP's `PackedMatMulFusion` recognizes F16/BF16 weights widened to F32 for a
     transposed RHS or `Gemm(transB=1)`. It emits the `TransposedHalfMatMul` graph operator,
     which the `HalfWeightMatMul` kernel in `packed_matmul.rs` executes without materializing
     the entire f32 weight tensor.
4. **`PackedGroupedMatMul`** (`crates/nxrt-ep-cpu/src/kernels/grouped_matmul/packed.rs`):
   - Replaces grouped expert projection subgraphs in routed MoE. It supports strided or
     reversed activation and routing-index inputs, uses the conservative bounding-range check
     `view_may_overlap_output` to decide whether staging is necessary, and groups work by
     expert when multiple tokens route to the same experts to improve L1/L2 weight reuse.

## 5. Relationship to memory governance

> [!warning] Derived weights must be accounted for and may be denied
> A cache that expands compressed weights to f32 or repacks them into a native layout is
> not free. See [[memory/Memory Management for Beginners]] and [[execution/CPU Execution Provider]].
> `planned_nbits_retained_bytes` is only a planning estimate: actual allocations must be
> approved by `MemoryGovernor`, support trimming while idle, and allow fallback after denial.

## Formal sources

- [`crates/nxrt-ir/src/dequantize_packed.rs`](../../crates/nxrt-ir/src/dequantize_packed.rs)
- [`crates/nxrt-ir/src/packed_arithmetic.rs`](../../crates/nxrt-ir/src/packed_arithmetic.rs)
- [`crates/nxrt-quantization/src/gguf_blocks.rs`](../../crates/nxrt-quantization/src/gguf_blocks.rs)
- [`crates/nxrt-ep-cpu/src/kernels/matmul_nbits.rs`](../../crates/nxrt-ep-cpu/src/kernels/matmul_nbits.rs)
- [`crates/nxrt-ep-cpu/src/kernels/qlinear_matmul.rs`](../../crates/nxrt-ep-cpu/src/kernels/qlinear_matmul.rs)
- [`crates/nxrt-ep-cpu/src/kernels/grouped_matmul/packed.rs`](../../crates/nxrt-ep-cpu/src/kernels/grouped_matmul/packed.rs)

## Related notes

- [[architecture/Crate Architecture]]
- [[architecture/Graph IR and Pattern Rewriter]]
- [[execution/CPU Execution Provider]]
- [[execution/Drift Execution Provider]]
- [[memory/Memory Management for Beginners]]
- [[memory/MoE Router Skew and Always-On Experts]]
