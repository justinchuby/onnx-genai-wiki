---
title: QNN Execution Provider and Heterogeneous NPU Placement
aliases:
  - QNN Execution Provider
  - QAIRT EP
  - Heterogeneous NPU Placement
  - QNN 执行提供者与异构 NPU 调度
tags:
  - execution
  - qnn
  - npu
  - placement
  - epcontext
  - architecture
status: maintained
lang: en
created: 2026-12-17
updated: 2026-12-17
translated_from: 384bfa9f7b496f8a2340e0b8dafcb98e89239b56
translated_at: 2026-12-18
---

# QNN Execution Provider and Heterogeneous NPU Placement

> [!summary] Question answered
> How does the native, pure-Rust Qualcomm QAIRT/QNN EP for Hexagon HTP NPUs and Adreno GPUs work with `PlacementPlanner`, `SharedWeightGroup`, group-level `EPContext` disk caching and fixed-shape dual-graph decode (`AR-N` / `AR-1`)?

Inference on NPUs and heterogeneous mobile or edge devices has three
engineering constraints that differ from traditional desktop CPU/CUDA execution:

1. **Fixed-shape compilation is expensive.** Accelerators like Hexagon HTP
   require static tensor shapes at graph compile time. Initial graph
   optimization (such as `opt_mode=3`) and weight repacking can take seconds
   to minutes.
2. **Multiple graphs or sessions need to share large model weights.** Balancing
   prefill throughput with decode latency often means compiling one model into
   several shape-specialized graphs, such as `AR-64` prefill and `AR-1` decode,
   or `AR-32`/`AR-64`/`AR-128` buckets. Giving each graph its own resident copy
   of the weights multiplies DDR and on-chip memory usage.
3. **Heterogeneous placement and quantization across devices.** A model often
   needs to be split across NPU, GPU and CPU based on hardware capabilities,
   measured rates and current memory budgets, without introducing proprietary
   operators such as `com.microsoft::MatMulNBits` or
   `com.microsoft::GroupQueryAttention`.

`nxrt` addresses these constraints with four composable, vendor-neutral layers
rather than hard-coding NPU logic into the generation engine.

## 1. Component boundaries and execution paths

These features are deliberately separated into independent paths that can be
combined as needed rather than tied to one fixed pipeline:

```mermaid
flowchart TB
    G[Standard ONNX opset 21–29 graph<br/>with standard QDQ / Attention / RMSNorm]
    QDQ[Optional StandardBlockQuantizedQdqLowering<br/>q4_0/q8_0 → DequantizeLinear + MatMul]

    subgraph NativeQNN[Path A: Native QNN EP compilation]
        QNN_PART[QnnExecutionProvider compile-time partitioning<br/>partition_graph + backendValidateOpConfig]
        QNN_CTX[QnnSharedContext<br/>Host-side WeightId deduplication + single .bin save/restore]
    end

    subgraph GenericPlacement[Path B: Opt-in generic heterogeneous placement]
        COST[nxrt-cost-model<br/>structure / rate = Option Cost]
        PLAN[PlacementPlanner<br/>supports_op + optional budgets/controls + node spill → hetero convex partitions]
        SWG[SharedWeightGroup<br/>Register resident weights by EpArtifactNamespace]
    end

    subgraph PluginDual[Path C: Plugin EPContext cache and static KV dual graphs]
        CACHE[EpContextDiskCache<br/>Only for eligible primary PluginExecutionProvider]
        DUAL[StaticKvDualGraph<br/>Build AR-N + AR-1 sessions with the caller-supplied provider]
    end

    G --> QDQ
    QDQ --> QNN_PART --> QNN_CTX
    G --> PLAN
    COST --> PLAN
    SWG --> PLAN
    G --> DUAL --> CACHE
```

Each layer has a distinct responsibility:

| Layer | Crate / module | Core responsibility |
|---|---|---|
| Optional standard QDQ lowering | `nxrt-optimizer::qdq_lowering` | Losslessly repack uniform block-quantized weights (`q4_0`/`q8_0`) as standard ONNX opset 21 `DequantizeLinear(block_size=32) -> MatMul` on request. Optional full QDQ for activations introduces quantization rounding error. |
| Explicit cost model | `nxrt-cost-model` | Compute cost or a bandwidth-based lower bound with `structure / rate`. Return `Option<Cost>::None` when a required rate is missing. |
| Opt-in heterogeneous placement planning | `nxrt-session::placement` | Use node-level `supports_op`, hardware profiles, optional `MemoryGovernor` budgets and caller constraints to spill individual nodes before reusing `hetero` to generate convex partitions. |
| Cross-session weights and plugin context cache | `nxrt-ep-api::shared_weights`, `nxrt-session::epcontext_cache` | Manage cross-session shared artifacts by content-addressed SHA-256 `WeightId` and provide group-level `EPContext` disk caching for an eligible primary `PluginExecutionProvider`. |
| Native QAIRT/QNN EP | `nxrt-ep-qnn`, `nxrt-qnn-sys` | Dynamically load `QnnHtp`/`QnnGpu`/`QnnSystem` from pure Rust with no build-time SDK dependency. Perform subgraph discovery, QDQ fusion, staging buffer registration and binary context serialization in its own compilation path. |
| Static KV dual-graph decode | `nxrt-engine::native_decode::static_kv_dual` | Specialize `AR-N` prefill and `AR-1` decode sessions with shared fixed KV state on a single caller-supplied provider, without driving `PlacementPlanner`. |

## 2. Native pure-Rust QAIRT/QNN EP (`nxrt-ep-qnn`)

`nxrt-ep-qnn`, with low-level bindings in `nxrt-qnn-sys`, implements two native
`ExecutionProvider` variants:

- **`QnnBackendKind::Htp`** (registration name `qnn_htp_ep`, `EPContext`
  source key `QnnHtp`) targets Qualcomm Hexagon NPUs. At runtime, it
  dynamically loads `libQnnHtp.so` / `QnnHtp.dll` through `libloading`.
- **`QnnBackendKind::Gpu`** (registration name `qnn_gpu_ep`, `EPContext`
  source key `QnnGpu`) targets Qualcomm Adreno GPUs (OpenCL). It dynamically
  loads `libQnnGpu.so` / `QnnGpu.dll`.

The build host does not need C++/CMake or the Qualcomm QAIRT SDK. If the
runtime host lacks the corresponding dynamic library, the EP handles it
gracefully and returns an actionable error in accordance with `RULES.md`
Rule 9.

### 1. Standard ONNX lowering and fusion within the EP

`crates/nxrt-ep-qnn/src/lowering/` explicitly avoids depending on
`com.microsoft::MatMulNBits` or `com.microsoft::GroupQueryAttention`. Its
input contract is entirely standard ONNX opset 21–29 operators, which the EP
lowers to its `qti.aisw` operator package:

- **QDQ and LPBQ fusion (`lowering/qdq_fusion.rs`).** Recognizes standard
  `DequantizeLinear(INT4/UINT4/INT8, block_size=32) -> MatMul` and the
  corresponding full QDQ `uint16` residual path. Eligible HTP configurations
  attempt to map it to QNN low-precision block quantization (LPBQ,
  `QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`) and check it with
  `backendValidateOpConfig`. If the backend or configuration does not support
  LPBQ, the EP falls back to another supported encoding or explicit
  dequantization.
- **Runtime A16/W8 weights.** For full per-tensor QDQ, the EP can use one
  backend-validated `qti.aisw::MatMul(transpose_in1=true)` when the `[N,K]`
  signed INT8 weight is a graph input with no initializer and neither the
  transposed result nor the floating-point product in
  `DQ -> Transpose(perm=[1,0]) -> MatMul -> Q` is externally visible. The
  weight stays an `APP_WRITE` input without host transposition or static
  caching. This path does not enable runtime INT4.
- **Signed block weights and FP16 arithmetic on HTP.** Only when
  `HtpPrecision::Float16` is selected explicitly does the EP try
  `BW_FLOAT_BLOCK` for a static MatMul already declared as FP16 in the graph.
  Input and output must already have per-tensor INT16/UINT16 QDQ, FP16 scales
  and finite FP16 dequantization ranges. Weights must be quantized in full
  blocks along the contraction axis K, preserving every INT8 or INT4
  coefficient, block scale and `offset = -zero_point`. INT4 prefers a
  validated, exact LPBQ encoding. Otherwise it unpacks to signed bytes in
  ONNX low-nibble-first order without requantization. HTP dequantizes the
  activations, runs FP16 MatMul and quantizes the output with the original
  graph encoding; this is not W4A16 or W8A16 integer arithmetic. The path is
  used only if QAIRT validation succeeds. Default precision, Adreno and the
  fallback when validation fails are unchanged.
- **Attention and multimodal lowering (`lowering/attention.rs`,
  `lowering/multimodal.rs`).** Decomposes standard opset 23–29 `Attention`
  and multimodal vision/audio subgraphs into micro-plans of native QNN
  HTP/GPU operators (`LoweredTensor::OnnxValue` / `Internal` /
  `StaticConstant`).
- **Scalar broadcasting.** For elementwise operations with non-scalar
  outputs, QNN can bind a non-overridable scalar constant as a one-element
  vector. Its original shape in the ONNX graph and other consumers are
  unchanged.
- **Subgraph discovery and convex partitioning (`partition.rs`,
  `provider.rs`).** In its own graph compilation pass, the native QNN EP
  validates candidates with `backendValidateOpConfig` and partitions the
  graph into acyclic convex subgraphs, each collapsed into `QNN_FUSED_OP`.
  A single-node `supports_op` query recognizes only already-collapsed QNN
  fused nodes. Other nodes either fall back to CPU or are declined.
- **Mixed placement.** `with_host_fallback` can chain HTP, Adreno and CPU in
  caller-specified priority order. Only the EP that created a compiled
  partition executes it; later EPs claim only remaining operators. An
  explicitly selected backend that fails to initialize is not counted as a
  CPU success. `native_checkpoint_probe --qnn htp|gpu|htp-gpu QAIRT_LIBRARY_DIRECTORY`
  validates this path with a full admitted GGUF model and the native decoder,
  reporting the number of partitions actually compiled by each backend.

### 2. HTP hardware tuning and staging buffers registered with `rpcmem`

`HtpConfig` (`config.rs`) exposes the key Hexagon NPU performance and memory
settings as explicit fields:

- **DCVS v3 power votes (`HtpPerformanceMode`).** Supports `Burst` (the
  default, with aggressive RPC polling `rpc_polling_time_us = 9999` and
  low control latency `rpc_control_latency_us = 100`),
  `SustainedHighPerformance`, `Balanced`, `PowerSaver` and `Disabled`
  (offline preparation). `native_checkpoint_probe` first checks whether the
  chosen backend can initialize. It applies the requested power vote only
  after host-side model admission.
- **Graph optimization and on-chip resources.** Supports `optimization_level`
  (default `opt_mode=3`), `vtcm_size_mb`, `num_hvx_threads`, `enable_dlbc` /
  `enable_dlbc_weights` (DDR bandwidth compression), `weights_packing`,
  `advanced_activation_fusion`, `enable_slc_allocator`,
  `enable_vtcm_retention`, `enable_cached_weights` and `hmx_timeout_interval_us`.
- **Precision control.** `HtpPrecision::Default` does not guarantee FP32
  arithmetic; some QAIRT versions use FP16 on HTP. `HtpPrecision::PreserveFloat32`
  prevents HTP from claiming operators with FP32 tensors. Explicitly FP16,
  quantized and non-floating-point operators remain eligible. When host
  fallback is configured, this policy also skips extra whole-graph weight
  precomputation so fallback weight representations and kernel selection
  stay unchanged. `enable_high_precision_sigmoid` optionally requests
  higher-precision sigmoid from the driver, not whole-graph FP32.
- **Registered HTP shared staging buffers (`rpcmem.rs`, `kernel.rs`).**
  When `enable_rpcmem_zero_copy` is enabled, `RpcMemLoader` allocates shared
  ION/DMA-BUF staging buffers and registers them with HTP using `QnnMem_register`,
  reducing extra data movement in the HTP driver. Each graph execution still
  copies caller inputs into staging and outputs back to caller buffers.
  On Windows, loading prefers `libcdsprpc.dll` from the current MCDM driver
  package without requiring `PATH` changes. Nonempty unquantized or
  per-tensor affine-quantized (`ScaleOffset`) graph inputs and outputs can
  use `QNN_TENSORMEMTYPE_MEMHANDLE`; descriptors retain their original
  scale and offset. If any graph input or output uses another quantization
  encoding, is empty or cannot be registered, or if `rpcmem` is unavailable,
  the entire graph falls back to `QNN_TENSORMEMTYPE_RAW`.

### 3. `QnnSharedContext` cross-session weight deduplication and binary save/restore

In `shared_context.rs`, each constant weight tensor gets a 256-bit SHA-256
`WeightId` computed from `(Qnn_DataType_t, dims, QuantEncoding, raw_bytes)`
with the domain tag `nxrt-qnn-weight-v1`. There are three distinct cases:

1. **Host-side deduplication and reuse of backend context tensors.** One
   `QnnSharedContext` records weight descriptors by `WeightId` without storing
   an extra copy of the weight data. With `weight_sharing_enabled`, it attempts
   to register shared context tensors via `QnnTensor_createContextTensor`.
   If the backend does not support this, it creates per-graph static tensors
   from compilation inputs and retains the host staging buffers until graph
   finalization. `QnnExecutionProvider::with_shared_context(context, Some("ar1"))`
   inherits the backend and tuning configuration from the context, overriding
   only the graph name prefix for the caller.
2. **Serialization and restore via a single `.bin`.** A `QnnSharedContext`
   can serialize all compiled graphs and shared weights to one `.bin` file
   using the native binary save/load APIs. On restore, a single
   `QnnSharedContext` loads that `.bin`, applies the `share_resources`
   settings, and looks up each session's subgraph handle by graph name.
   Two independent contexts loading the same `.bin` do not share a live
   context in memory.
3. **Test isolation.** Unit tests use the pure-Rust mock QNN C API in `mock.rs`
   to verify FFI layout, pointer lifetimes and shared context contracts in
   Miri and on CI hosts without Qualcomm hardware.

On Windows ARM64, callers can explicitly invoke
`QnnSharedContext::from_mapped_binary_file(runtime, path)`. It requires HTP,
FastRPC with read-only DMA import, a QNN 2.40 or later callback table, the
QnnSystem read-only metadata API and an HTP context file at version 3.3.3 or
later. This path imports weights from file pages instead of first copying
the whole binary onto the heap; it does not cap total device memory. The
context holds a read-only file lease, and the file cannot be overwritten
while loaded graphs remain live. Unsupported configurations return an error
instead of silently falling back. The normal `from_binary_file` behavior is
unchanged.

## 3. Cost model and heterogeneous placement with `PlacementPlanner`

### 1. A cost model that does not invent rates (`nxrt-cost-model`)

The core invariants of `nxrt-cost-model` are **`cost = structure / rate`**
and **never invent unmeasured rates**:

- **Structure (portable).** Graph analysis (`analyze_graph` / `analyze_node`)
  and EP kernel matching supply `bytes_moved`, `estimated_flops`, launch
  counts and workload classifications (`WorkloadClass`, `RooflineRegime`).
- **Rates (machine-specific; measured or supplied explicitly).** `DeviceProfile`
  stores a `MemoryBandwidth` curve indexed by thread count, not one scalar,
  plus compute throughput. `TransferCostMatrix` stores fixed latency and
  bandwidth for host/device transfers.
- **Unavailable versus lower bound.** With measured bandwidth but missing
  compute rates or launch latency, a roofline estimate returns a
  **lower bound** based on measured bandwidth. If a rate required for the
  estimate is missing, it explicitly returns `Option<Cost>::None`.
- **Offline planning.** `PlacementCostModel::save` / `load` let you use a JSON
  profile calibrated on the target device to estimate costs and plan placement
  on an offline machine.

### 2. A resource-, capability- and control-aware `PlacementPlanner`

`crates/nxrt-session/src/placement.rs` is an **opt-in** generic heterogeneous
planner. It uses four inputs to assign each node to an EP (subject to
node-level `supports_op` eligibility), then reuses `crate::hetero::plan_assigned`
to produce convex partitions and a deduplicated cross-device transfer plan:

1. **Hardware capability profile (`EpHardwareProfile`).** Includes
   static/dynamic shape support (`DynamicShapeSupport`), quantization format
   preferences (`QuantizationFormat`), memory topology
   (`MemoryTopology::UnifiedHost` vs `DiscreteDevice`) and device capacity.
2. **Optional memory budgets and node-level spill (`MemoryGovernor`).** The
   caller can actively sample available bytes for `Tier::Host` or
   `Tier::Device` with `EpCandidate::with_memory_governor`; `SessionBuilder`
   does not attach a governor by default. The planner uses the minimum of
   this value and `remaining_device_bytes`, `hardware_profile.memory_capacity_bytes`
   and `PlacementControl::max_device_bytes`. If the budget is exceeded, it
   spills lower-benefit nodes to eligible fallback EPs by value density
   **before partitioning** and records the reasons for diagnostics.
3. **Weight residency credit (`SharedWeightGroup`).** The planner counts
   a `WeightId` as zero incremental bytes only if there is a registered
   shared artifact or explicit owned-weight list entry under the target EP's
   `EpArtifactNamespace`. `QnnExecutionProvider` currently attaches to
   `SharedWeightGroup` with an empty owned-weight list, so joining the same
   group alone does not make QNN nodes cost zero incremental bytes in the
   planner.
4. **Dynamic caller control (`PlacementControl`).** Structural selectors
   (`RegionSelector`), not hard-coded model names or vendor strings, express
   hard constraints (`pin_region`, `exclude_ep`, `require_exclusive`), soft
   preferences (`latency_vs_memory_bias`) and phase differences (asymmetric
   Prefill vs Decode costs). During scoring, `kv_placement` influences
   `Attention` assignment by adjusting `HostDynamic`/`DeviceStatic` biases
   and is recorded in plan metadata. It does not move KV buffers itself.

> [!important] One partitioning mechanism
> `PlacementPlanner` does not maintain a second graph partitioner. After node
> assignment and budget spill, all legalization and acyclic convex partitioning
> go through `nxrt_session::hetero`, so planner and executor boundaries stay aligned.

## 4. `SharedWeightGroup`, plugin `EPContext` caching and standard QDQ

### 1. Content-addressed `SharedWeightGroup` (`nxrt-ep-api::shared_weights`)

`SharedWeightGroup` provides an EP-independent contract for sharing weights
across sessions:

- Weights are addressed by `WeightId = SHA-256("nxrt-weight-v1" || dtype_onnx || rank || dims || len || bytes)`,
  independent of graph-local `ValueId` or tensor names.
- Each EP attaches its compiled weights or shared binary context under a
  separate `EpArtifactNamespace`.
- Each session that joins a group holds an RAII `SharedWeightSessionGuard`.
  The associated shared artifacts are released automatically when the last
  session referencing them is destroyed, avoiding process-wide leaks.

### 2. Plugin-only `EpContextDiskCache` (`nxrt-session::epcontext_cache`)

`SessionBuilder`'s host-side `EpContextDiskCache` **only applies to an eligible
primary `PluginExecutionProvider`**. Native `nxrt-ep-qnn` uses the
`QnnSharedContext` binary save/load APIs described above, not the plugin cache:

- `EpContextCacheKey` is a 64-character hexadecimal SHA-256 fingerprint of
  `(graph topology + resolved static shapes + initializer digests + plugin identity and options)`,
  with version tag `nxrt-epcontext-cache-v4`. Both construction and
  deserialization enforce the 64-character hexadecimal format, rejecting
  any path traversal characters.
- `EpContextGroupManifest` (version 1) can **append new shape profiles
  incrementally** to the same group of model weights. For example, adding
  `ar128` to existing `ar64` and `ar1` entries does not invalidate their
  caches. The manifest records `*_ctx.onnx` and an optional `.compat`
  compatibility sidecar path.
- The plugin EP performs compatibility checks
  (`GetCompiledModelCompatibilityInfo` / `ValidateCompiledModelCompatibilityInfo`)
  depending on the sidecar's presence. If the `.compat` sidecar is missing or
  unreadable, the cache can still hit directly.

### 3. Optional standard QDQ lowering and the ORT 1.32 plugin host ABI

In addition to native `nxrt-ep-qnn`, the runtime provides two interoperability
features:

- **`StandardBlockQuantizedQdqLowering` (`nxrt-optimizer::qdq_lowering`).**
  This opt-in optimization pass **losslessly** rewrites eligible uniform
  block-quantized projections (`q4_0`/`q8_0`) into standard ONNX opset 21
  `DequantizeLinear(axis=0, block_size=32) -> MatMul`. By default, it
  pretransposes weights to `[K, N]` to avoid runtime `Transpose`. If an
  `ActivationQdqConfig` such as `symmetric_uint16` also inserts
  `QuantizeLinear -> DequantizeLinear` on both sides of `MatMul`, activations
  and outputs undergo **lossy** quantization rounding and truncation.
  Standard QDQ improves portability across EPs, but consuming or fusing the
  graph still depends on each target backend's support and validation of opset
  21 block-quantized QDQ.
- **ORT 1.32 plugin host ABI (`nxrt-ep-api::abi::host`,
  `nxrt-session::plugin_provider`).** The inbound ORT C ABI host layer adds
  versioned `SessionOptions` key-value configuration, device capabilities
  and `EPContext` compiled-model compatibility queries. External ORT-style
  NPU plugins can therefore join native sessions without maintaining a private
  parallel ABI.

### 4. QNN plugin configuration for the ORT reference backend

When using the ORT backend, use the generic plugin syntax to set the QNN
plugin library path, device and provider options instead of setting separate
QNN environment variables. For example, in PowerShell:

```powershell
$env:ONNX_GENAI_EP = 'plugin:C:\qnn\onnxruntime_providers_qnn.dll|device=NPU|opt.backend_path=C:\qnn\QnnHtp.dll|opt.htp_performance_mode=burst'
$env:ONNX_GENAI_ORT_SESSION_OPTIONS = 'session.disable_cpu_ep_fallback=1,ep.context_enable=1,ep.context_file_path=C:\qnn\model_ctx.onnx,ep.context_embed_mode=1'
```

Pass QNN provider options using `opt.<key>`, for example `backend_type`,
`vtcm_mb`, `htp_arch`, `soc_model` and `device_id`. Choose either
`backend_path` or `backend_type`, not both. The second line is only needed to
configure ORT node fallback or EPContext export. Disabling node fallback
does not disable a whole-session CPU alternative that was explicitly added.
Rust callers can set `SessionOptions.session_config_entries` directly. The
`qnn` shorthand still attempts to load the platform-default plugin from the
current directory and selects NPU/HTP; use `plugin:` for custom paths. This
does not affect `QnnConfig` in the native `nxrt-ep-qnn` EP.

## 5. Static KV dual-graph decode (`StaticKvDualGraph`)

For accelerators that need compile-time fixed input shapes,
`crates/nxrt-engine/src/native_decode/static_kv_dual.rs` specializes the same
static KV model graph into two paired sessions on **one caller-supplied provider**.
It does not automatically invoke `PlacementPlanner` or create a `SharedWeightGroup`:

1. **`prefill_session` (`AR-N`).** Processes complete prompt chunks with fixed
   `prefill_chunk = N`, taking advantage of NPU or matrix-unit throughput.
   If `prefill_chunk = 1`, only one session is used.
2. **`decode_session` (`AR-1`).** Handles prompt tails shorter than `N` so
   padding does not pollute the fixed-capacity KV cache, then drives token-by-token
   autoregressive generation.

Through `StaticKvDualGraphConfig`, the two sessions share fixed-capacity
`max_kv_len` KV tensors `(past_*, present*)`. When the underlying provider is a
plugin EP with `EPContext` support, both sessions can use the same
`ep_context_cache_dir` to cache the separately compiled `AR-N` and `AR-1` graphs.
The additive causal attention mask defaults to the finite value `-1e4`, which
does not overflow in either `Float16` or `Float32` paths.

## Related notes

- [[execution/Execution Backends]]
- [[execution/Execution Provider Contract]]
- [[execution/Plugin Execution Providers]]
- [[architecture/Crate Architecture]]
- [[architecture/Quantization and Packed Formats]]
- [[memory/Memory Management for Beginners]]
