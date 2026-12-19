---
title: PyTorch PT2 Pure-Rust Importer
aliases:
  - PT2 Importer
  - onnx-torch-importer
  - PyTorch Export Importer
tags:
  - architecture
  - importer
  - pytorch
  - onnx
  - ir
status: maintained
lang: en
created: 2026-12-16
updated: 2026-12-18
translated_from: 218d426956ee19148be53e0c1163ab6a81011c64
translated_at: 2026-12-18
---

# PyTorch PT2 Pure-Rust Importer

> [!summary] Question answered
> How does `onnx-torch-importer` import a PyTorch 2.15 `.pt2` archive directly into a native ONNX IR 14 / opset 29 graph with overridable state initializers and conformant `InferenceMetadata`, using only Rust (`#![forbid(unsafe_code)]`) and no Python or `libtorch`?

## 1. Design boundaries: One target (IR 14 / opset 29), pure Rust, and no external runtime

The traditional path from a PyTorch model to an ONNX runtime requires a Python process and the large PyTorch runtime on the export side, as well as logic in the exporter for multiple historical opsets. `crates/onnx-torch-importer` takes a narrower approach:

- **Pure Rust, zero `unsafe`, no Python or `libtorch`**: The library returns a `Graph`, a `WeightStore`, and optional `InferenceMetadata`. It does not depend on `nxrt-session` or `clap` in production. The standalone CLI (`inspect` / `convert` / `run`) is built with the `pt2` feature in `nxrt-cli` and uses the import result to create a session at runtime. See [build and usage](../../docs/architecture/TORCH_IMPORTER.md#6-usage).
- **Single target: ONNX IR 14 / opset 29**: Every imported graph is marked `ir_version = 14` and `ai.onnx` opset 29. It shares the opset 29 target with `nxrt-mobius`, which currently marks its graphs as IR 11. The importer maintains no compatibility branches for multiple opsets, and the repository provides no downgrade path to earlier opsets (`onnx-std::version::VersionConverter` returns `DowngradeUnsupported` for a lower target opset).
- **Deterministic and fail-closed**: The importer rejects unsafe payloads containing pickle (`use_pickle: true`), `custom_obj_*`, or `opaque_obj_*`, and in-place mutation operators (`aten.*_`) that have not been functionalized. A single import aggregates all unsupported operators in the top-level graph by `(target, input summary)` and reports them together. Higher-order subgraphs return a single `UnsupportedOps` error immediately on encountering the first unsupported operator.

## 2. Six-stage import pipeline

```mermaid
flowchart TB
    PT2[".pt2 ZIP32/ZIP64 archive"]
    S1["Stage 1: archive.rs<br/>Pure-Rust ZIP32/ZIP64 parsing · full CRC32 verification · weight decoding for big-endian data, strides, and offsets · optional zero_copy_mmap"]
    S2["Stage 2: schema.rs<br/>Typed deserialization of torch/_export/serde/schema.py (v8.x)"]
    S3["Stage 3: signature.rs<br/>Input, constant, and state signature analysis · SymInt constraints · complex values split into [..., 2]"]
    S4["Stage 4: builder.rs · promotion.rs · ops/<br/>PyTorch dtype promotion · ATen/Prims/HOP/Complex/FFT/Special/Linalg → Opset 29 + pkg.torch.aten"]
    S5["Stage 5: lib.rs<br/>Optional shape inference · optional optimization + StandardOpFusion · Graph::validate"]
    S6["Stage 6: metadata.rs<br/>State ports → unified v1 InferenceMetadata synthesis and validation"]

    PT2 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

### Why a custom ZIP32/ZIP64 reader is needed (`archive.rs`)

Archives written by PyTorch's `PyTorchFileWriter` (based on `miniz`) often have `version_needed = 0` in the Central Directory, set the data-descriptor flag (`0x0808`) on `STORED` entries, and insert a padding field (`'FB'`) for 64-byte alignment in the Local File Header. The general-purpose Rust `zip` crate rejects `version_needed == 0` outright.

`archive.rs` implements a pure-Rust reader for the ZIP32/ZIP64 Central Directory and Local File Header. It supports `STORED` (0) and bounded `DEFLATE` (8, via `flate2`) decompression, overflow-checked byte-range calculations, and full CRC32 verification for every entry the importer reads. Even entries that declare a CRC of `0` are checked against that value; tampered or corrupt entries are rejected immediately. The reader works with `torch.export.save()`, `package_pt2()`, standard `zip` tools, and ZIP64 archives for large models exceeding 4 GiB. For immutable weight and constant entries that are uncompressed (`STORED`) on disk, little-endian, contiguous, and at zero offset, callers can explicitly opt in with `ImportOptions::zero_copy_mmap = true` (the default is `false`, keeping weights self-contained and inline). This uses `WeightStore::map_external` to parse and verify CRC32 against the same read-only memory mapping and bind the data as `WeightRef::External`, avoiding the path TOCTOU race that would arise from opening the file twice. Initial values for mutable state affected by `BufferMutation`/`ParameterMutation` remain `WeightRef::Inline`. The mapping is not a file snapshot: when this mode is enabled, the caller must keep the on-disk `.pt2` file unchanged and in place for the lifetime of the imported `WeightStore` and all sessions built from it.

## 3. Stateful models: IR >= 4 overridable initializers and `InferenceMetadata` synthesis

A PyTorch `ExportedProgram` uses `OutputSpec::BufferMutation` and `OutputSpec::ParameterMutation` to express state that changes across steps, such as a sliding-window buffer, recurrent hidden state, or an updatable counter. The importer maps this to two layers of native contracts:

1. **Graph layer (ONNX IR >= 4 overridable initializers)**:
   - After sanitizing and deduplicating names, the importer creates a unique pair of state ports for every mutated buffer or parameter. The names are recorded in `StatePortPair` as `input_name` / `output_name` and normally take the form `state_in_*` / `state_out_*`. Callers should use the actual names exposed by `StatePortPair`. The importer registers the input as a graph input (`graph.add_input`) and attaches its initial weight (`graph.set_initializer`).
   - Since `ir_version = 14 >= 4`, `Graph::is_constant_initializer` returns `false` for this value, ensuring that `ConstantFolding` never inlines or removes the state input.
   - On the first step, the caller can omit the state input and let the runtime use the initial tensor in the graph. On each subsequent step, passing the previous state output back in continues execution.
2. **Metadata layer (`metadata.rs` → unified `v1` `InferenceMetadata`)**:
   - When the graph has stateful I/O (or `MetadataPolicy::Always` is enabled), the importer synthesizes a single-component `WorkflowSpec`, `WorkflowStateCell` entries (`Semantic` / `Session` / `Runtime` / `Exclusive` lease), and `serving.state_service.groups` for state cells of rank `>= 1`.
   - A uniform initial state is compressed to `LiteralValue::Scalar`. A nonuniform initial state is inlined as `LiteralValue::Elements` only if it has no more than 65,536 elements and its data type and values can be represented losslessly as metadata literals. Otherwise synthesis is rejected. To keep the IR >= 4 initializers in the graph without synthesizing metadata, set `ImportOptions::metadata_policy = MetadataPolicy::Never`.
   - The synthesized document uses `nxrt_metadata::SCHEMA_VERSION` (`"v1"`, normalized to `v1.0` by readers) and is immediately validated by `parse_metadata_json`, the same parser used by the runtime consumer.

> [!important] Exact type promotion and preservation of numerical semantics
> `promotion.rs` reproduces PyTorch's three-tier promotion precedence (higher-dimensional tensors > 0-D scalar tensors > Python scalars, as well as `float16 + bfloat16 -> float32`). When lowering `int64` scalars and signed or unsigned floor division, it avoids round-tripping through floating point so large integers retain their precision.

## 4. Supported operator lowerings and automatic standard operator fusion

`crates/onnx-torch-importer/src/ops/` is organized by operator family. All built-in lowerings target `ai.onnx` opset 29, plus 8 `pkg.torch.aten` opset 1 linear algebra operators. They **never emit `com.microsoft` operators on their own**, as checked by the source-literal guard test `importer_source_emits_zero_com_microsoft_ops`. The exception is external custom-domain nodes explicitly passed through by callers via `onnx_symbolic._symbolic*`.

| Module | Supported operations | Typical target operators |
|---|---|---|
| `symops` / `prims` / `factories` | Symbolic arithmetic, `prims.*` broadcasting and reductions, tensor construction | `Shape`, `Range`, `ConstantOfShape`, `EyeLike` |
| `core` / `embedding` / `nn` / `normalization` | Arithmetic, bitwise operations, comparisons, indexing and scatter, linear layers, convolution, normalization, pooling, 4-D MHA/GQA SDPA | `Attention` (4-D), `RMSNormalization`, `Swish`, `Celu`, `Mish`, `Trilu`, `Einsum`, `ScatterElements(mean)` |
| `hop` | `cond`, `while_loop`, `scan` (forward/reverse), `invoke_subgraph`, `auto_functionalized(_v2)` | `If`, `Loop`, `Scan` (using `Graph::set_subgraph` and lexical capture) |
| `sequences` | List and sequence splitting and concatenation, fast path for statically known arity | `SequenceConstruct`/`At`/`Insert`/`Erase`/`Length`, `SplitToSequence`, `ConcatFromSequence`, `Split` |
| `quantized` | `quantized_decomposed`, fake quantization, `torchao` affine/FP8/int4 weight-only quantization (including single-group packed zero points and slicing when `K` is not evenly divisible) | Pure opset 29 nibble unpacking + blockwise `QuantizeLinear`/`DequantizeLinear` (`axis` + `block_size` + `output_dtype`) + `MatMul` (zero `com.microsoft::MatMulNBits`) |
| `vision` | Sampling grids, `im2col`/`col2im` unfold and fold, deformable convolution, upsampling (antialiasing with `exclude_outside=1`/`cubic_coeff_a=-0.5`; antialiasing with `align_corners=true` is rejected), ROI, NMS, pixel shuffle/unshuffle | `GridSample`, `AffineGrid`, `Col2Im`, `Resize` (`axes`/`antialias`/`exclude_outside`/`cubic_coeff_a`), `DeformConv`, `RoiAlign`, `MaxRoiPool`, `NonMaxSuppression`, `DepthToSpace`/`SpaceToDepth(CRD)` |
| `recurrent` | Multilayer and bidirectional `lstm`/`gru`/`rnn_tanh`/`rnn_relu` (including gate reordering; fully executable by the native CPU EP) | `LSTM`, `GRU` (`linear_before_reset=1`), `RNN` |
| `residual` | Bitwise type reinterpretation, log-cumulative-sum-exp, distance matrices (all `p` values and a Gram `MatMul` path, zero `com.microsoft::CDist`), exact integer/float `TopK`, deduplication, bucketing, statistics, and determinants | `BitCast`, `LogCumSumExp`, `TopK`, `Unique`, `Compress`, `CenterCropPad`, `Det` |
| `complex` / `fft` | Packed `[..., 2]` complex arithmetic, views, matrix multiplication and reductions (including complex scalar literals), 1-D/2-D/N-D FFT, STFT, and window functions | `DFT`, `STFT`, `HannWindow`, `BlackmanWindow`, native opset 29 `HammingWindow` (default `0.54/0.46` and custom `alpha`/`beta`) |
| `special` / `symbolic` / `linalg_std` | Special functions (Bessel, `lgamma`/`digamma`/`polygamma`/`zeta`/`igamma`, `ndtr`/`ndtri`, and others), `onnx_symbolic._symbolic*` passthrough, standard norms/`multi_dot`/`tensordot`/`kron`/`gradient`/`trapezoid` | Compositions of standard `ai.onnx` opset 29 operators, plus `Einsum` and `BitCast` |
| `linalg` & `linalg_functions` | Matrix inversion, Cholesky, triangular/LU solves, QR, SVD, Eigh, and derived operators (`slogdet`, spectral and nuclear norms, `pinv`, `matrix_rank`, `cond`, and `lstsq` with the default/`gelsy`/`gelsd`/`gelss` drivers; `gels` is rejected) | 8 **`pkg.torch.aten` opset 1** operators directly supported by both the native CPU EP (blocked BLAS-3) and CUDA EP (NVRTC). For 5 of them (`linalg_inv`, `linalg_solve_triangular`, `linalg_cholesky_ex`, `linalg_lu_factor_ex`, `linalg_lu_solve`), the importer automatically adds capture-free, polymorphic standard opset 29 fallback bodies in `graph.model_functions`. |

- **Direct support on both native backends and portable fallbacks for 5 operators**: Both the native CPU EP (blocked BLAS-3 SIMD/FMA) and CUDA EP (runtime NVRTC kernels) claim all 8 `pkg.torch.aten` linear algebra nodes directly, without inlining. General-purpose ONNX runtimes that support model-local `FunctionProto` and the corresponding opset 29 operators can inline the 5 operators with a `FunctionProto` (`linalg_inv`, `linalg_solve_triangular`, `linalg_cholesky_ex`, `linalg_lu_factor_ex`, `linalg_lu_solve`). `linalg_qr`, `linalg_svd`, and `linalg_eigh` have no fallback body and require an EP that supports the custom operator.
- **Automatic standard operator fusion at import time (`ImportOptions::optimize` + `fuse_standard_ops` + `run_shape_inference`, all `true` by default)**: When both `optimize` and `fuse_standard_ops` are enabled, Stage 5 runs `nxrt_optimizer::standard_fusion_passes()` (`GroupedMatMulTransposeFusion -> ConstantFolding -> DeadNodeElimination -> StandardOpFusion -> ConstantFolding -> DeadNodeElimination`) and reruns shape inference if `run_shape_inference` is `true`. Eligible decomposed patterns fuse into standard `ai.onnx` operators (`RotaryEmbedding`, `LinearAttention`, `RMSNormalization`, `LayerNormalization`, `Attention`, `Gelu`, `Swish`). The entire imported graph and the `.onnx` file produced by `convert` still declare `ai.onnx` opset 29; see [[architecture/Graph IR and Pattern Rewriter]].
- **Errors for unsupported operators**: If the top-level graph still contains unimplemented ATen operators, `ImportError::UnsupportedOps` aggregates them by unique `(target, input summary)` and reports them together. Higher-order subgraphs return immediately on encountering the first unsupported operator.

## Formal sources

- [`docs/architecture/TORCH_IMPORTER.md`](../../docs/architecture/TORCH_IMPORTER.md)
- [`crates/onnx-torch-importer/src/lib.rs`](../../crates/onnx-torch-importer/src/lib.rs)
- [`crates/onnx-torch-importer/src/archive.rs`](../../crates/onnx-torch-importer/src/archive.rs)
- [`crates/onnx-torch-importer/src/signature.rs`](../../crates/onnx-torch-importer/src/signature.rs)
- [`crates/onnx-torch-importer/src/metadata.rs`](../../crates/onnx-torch-importer/src/metadata.rs)

## Related notes

- [[architecture/Crate Architecture]]
- [[architecture/Graph IR and Pattern Rewriter]]
- [[metadata/Metadata Driven Runtime]]
- [[architecture/Workflow Orchestration and Zero-Copy Loops]]
