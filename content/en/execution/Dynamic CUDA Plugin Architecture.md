---
title: Dynamic CUDA Plugin Architecture
aliases:
  - Dynamic CUDA EP
  - CUDA Plugin ABI
  - CUDA 动态插件架构
tags:
  - execution
  - cuda
  - plugin
  - abi
  - memory
status: maintained
lang: en
created: 2026-12-15
updated: 2026-12-15
translated_from: f2b929db38de9bfc7612ade8e674353d8c504968
translated_at: 2026-12-18
---

# Dynamic CUDA Plugin Architecture

> [!summary] Question answered
> Why package `nxrt-ep-cuda` as the on-demand dynamic plugin `nxrt-ep-cuda-plugin`, and how do the host and plugin isolate configuration and keep device memory lifetimes and CUDA Graph replay safe without linking CUDA statically?

## 1. Why move away from statically linking `nxrt-ep-cuda`?

Statically linking the CUDA execution provider (EP) into higher-level hosts
such as `nxrt-python`, `nxrt-session` or `nxrt-engine` creates three kinds of
coupling:

1. **Build and distribution coupling.** CUDA toolchain versions (`cuda-12060`,
   `cuda-12080`, etc.), wheel search roots for NVRTC/cuBLAS/cuDNN and target GPU
   architectures become dependencies of otherwise portable host binaries and
   Python wheels.
2. **ABI and host binding conflicts.** A standard ONNX Runtime host and a native
   `nxrt` session can coexist in one process. Static linkage makes it difficult
   for the runtime to swap out or isolate EP implementations on demand.
3. **Build bloat.** Even an unrelated change in the product layer incurs linking
   and feature forwarding costs for dozens of CUDA kernel targets.

The solution is to leave **data-only policies and contracts** in the lightweight
shared `nxrt-ep-api::offload` layer, with no CUDA dependency, and package the CUDA
implementation for the dynamic path in one library, `nxrt-ep-cuda-plugin`
(`cdylib`). The host discovers it with `dlopen` on demand and negotiates
capabilities. `nxrt-python` has removed its static `nxrt-ep-cuda` dependency
entirely. When explicitly enabled, `nxrt-session/cuda` and
`nxrt-engine/native-cuda` still link `nxrt-ep-cuda` statically until the
single-factory device-resident plugin path is validated on real hardware.

```mermaid
flowchart TB
    HOST[Host crates<br/>nxrt-python · nxrt-session · nxrt-engine]
    API[nxrt-ep-api<br/>offload data-only types + abi::extensions + abi::cuda_plugin]
    PLUGIN[nxrt-ep-cuda-plugin cdylib<br/>CreateEpFactories · ReleaseEpFactory · nxrt_ep_query_extensions_v1]
    ADAPTER[nxrt-ep-plugin<br/>ORT C ABI exports and ExportedFactory lifecycle]
    CUDA[nxrt-ep-cuda<br/>CudaRuntime · kernels · weight_paging · CudaGraphLifecycle]

    HOST --> API
    API -. dlopen / C ABI .-> PLUGIN
    PLUGIN --> ADAPTER
    PLUGIN --> CUDA
```

## 2. Discovery policy and fail-closed behavior

The host locates the plugin through
`nxrt_ep_api::abi::cuda_plugin::discover_cuda_plugin_library` in the following
strict order:

1. **Explicit absolute path override (`ONNX_GENAI_CUDA_EP_LIB`).** When set,
   this is the only path considered. On explicit loading paths such as
   `CudaPluginFactoryHandle::open` and `load_cuda_plugin_provider`, a missing or
   unloadable file fails closed immediately with a clear diagnostic. It never
   falls back silently to another directory and risks testing or running a
   stale `.so`/`.dll`. By contrast, the process-cached availability probes
   `load_cuda_plugin_extensions` / `probe_cuda_available` return `None`/`false`
   if the first load attempt is unsuccessful, and reuse the cached instance
   after a successful load.
2. **Registered search roots.** Before loading, the host uses
   `set_cuda_plugin_search_paths` to replace the process-wide search-root
   list. For each `<root>`, it checks `<root>`, `<root>/nxrt_plugins`,
   `<root>/nxrt` and `<root>/nxrt_ep_cuda`, in that order.
3. **The current executable's directory and its parent.** It checks the
   directory containing the executable and then its parent, for local
   development and packaged deployments.

## 3. Versioned V1 extensions on top of the ORT plugin ABI

`nxrt-ep-cuda-plugin` keeps the standard ORT entry points (`CreateEpFactories` /
`ReleaseEpFactory`) rather than defining a parallel base plugin protocol.
`nxrt_ep_query_extensions_v1` is the authoritative extension discovery entry
point and returns the `NxrtEpExtensionsV1` capability table. Some legacy or
direct-call symbols, including `nxrt_ep_configure_v1` and
`nxrt_ep_create_configured_factory_v1`, are also exported separately.

### Slot-aligned prefix negotiation

`NxrtEpExtensionsV1` can append callback slots while retaining
`version == EP_EXTENSIONS_VERSION` and a fixed prefix layout. The base prefix,
`EP_EXTENSIONS_V1_BASE_SIZE`, ends before `probe_device_available`.

- On the plugin side, `respond_extensions_v1` receives the caller's `struct_size`.
  It uses `negotiated_v1_size` to round down to the end of the last callback slot
  that **fits entirely in the buffer**. It then uses
  `allowed_v1_capabilities_for_size` to mask off capability bits outside the
  negotiated size before copying. It never writes a partial function pointer.
- On the host side, `validate_extensions_table` checks each bit. A declared
  capability with a null callback or any unknown capability bit is an ABI
  violation and is rejected. For undeclared capabilities, the host resolves
  the callback to `None`.

### Extension capabilities by CUDA plugin build feature

- **Without the `cuda` feature (stub build):** Declares only `CAP_CONFIGURE_V1`,
  `CAP_GOVERNED_FACTORY_V1`, `CAP_DEVICE_PROBE_V1` and
  `CAP_CREATE_CONFIGURED_FACTORY_V1`.
- **With `--features cuda` (full CUDA plugin):** Declares every capability bit
  in the table, including the four above.

| Capability bit | Callback / subtable | Purpose |
|---|---|---|
| `CAP_CONFIGURE_V1` | `configure` | Legacy process-wide preconfiguration for compatibility with older hosts |
| `CAP_GOVERNED_FACTORY_V1` | `create_governed_factory` | Creates a governed factory bound to an external `ForeignDeviceGovernor` |
| `CAP_CREATE_CONFIGURED_FACTORY_V1` | `create_configured_factory` | **Preferred:** Passes configuration keys atomically in one call. `cuda.device_ordinal` and `cuda.offload.*` go into an immutable, per-factory `PluginPreFactoryConfig`; `cuda.wheel_search_paths` is installed in image-wide `WHEEL_SEARCH` once. Conflicting installations or attempts to install after probing are rejected. |
| `CAP_DEVICE_PROBE_V1` | `probe_device_available` | Probes whether a GPU ordinal is available without creating a full factory |
| `CAP_OFFLOAD_TELEMETRY_V1` | `query_offload_telemetry` | Reads or resets global `GlobalOffloadStats`, weight-residency hot-set statistics and `WeightKeyTrace` (paging/offload/residency telemetry) |
| `CAP_DEVICE_ARGMAX_V1` | `device_argmax` | Runs logits argmax on the device so the whole vocabulary row need not be copied back to the host |
| `CAP_DEVICE_GRAPH_V1` | `query_device_graph_api` | Managed CUDA Graph capture, segment or whole-graph replay, reset and owner retirement |
| `CAP_DEVICE_RUNTIME_V1` | `query_device_runtime_api` | Device memory allocation and release, H2D/D2H/D2D copies, stream synchronization and weight residency budget control |
| `CAP_CUDA_LEGACY_STREAM_FENCE_V1` | `cuda_legacy_stream_fence` | Standalone legacy-stream fence transfer helper that does not construct a factory |
| `CAP_VALIDATE_EXTERNAL_DEVICE_RANGE_V1` | `validate_external_device_range` | Validates metadata for external device address ranges from the same plugin image |

When a plugin declares `CAP_CREATE_CONFIGURED_FACTORY_V1`,
`PluginRuntime::create_factory` prefers the single atomic construction path.
That path isolates the ordinal and offload policy in `PluginPreFactoryConfig`
and rejects unknown `cuda.offload.*` keys.

## 4. Five safety invariants across the dynamic library boundary

The hardest bugs to spot at a dynamic library FFI boundary often come from a
mismatch between concurrent state machines and ownership of releases, not simply
from passing the wrong pointer. `ep-api`, `ep-plugin` and `ep-cuda-plugin`
enforce five invariants together.

### 1. One host owns `OrtApi` and `OrtStatus`

Different hosts can call the same plugin image in succession, for example an
actual ORT host and a native `nxrt` host.

- Before invoking CUDA construction, `create_factories` atomically reserves the
  active host's `OrtApi` using `HOST_BINDING` and the RAII
  `HostBindingReservation`. While any factory from the previous host still
  lives, a concurrent attempt to create a factory from a different host is
  rejected immediately, eliminating the TOCTOU race.
- Every factory records the creating host's `*const OrtApi` in
  `RegisteredFactory.api`. Extension callbacks and construction failure paths
  use that host to allocate `OrtStatus*` (`factory_fail_status` /
  `create_status_for_api_base`, falling back from `ORT_API_VERSION` to
  `GetApi(1)` if necessary). A status allocated by host A is never handed to
  host B to release.
- When attaching a custom operator domain, `ExportedFactory` uses
  `attach_custom_op_domain_with_releaser` to save the creating host's
  `ReleaseCustomOpDomain` with the domain. Destruction therefore cannot call
  the wrong host's release function.

### 2. Allocation lifetimes are tied to the owning factory

`DeviceBuffer` records its pointer, device, length, alignment and
ownership/retirement metadata, but it does not hold a strong reference to
the plugin factory that created it. The type system alone cannot prevent
using a buffer after destroying its factory or passing factory A's device
memory to a stream owned by factory B.

The host wrapper `CudaPluginFactoryHandle` holds an `Arc<CudaPluginFactoryInner>`
and returns the RAII handle `CudaPluginBuffer` from `allocate`:

- Each `CudaPluginBuffer` holds a strong reference to
  `Arc<CudaPluginFactoryInner>`, keeping the factory alive and the
  `LoadedCudaPlugin` library loaded until all buffers have been freed.
- Before crossing the FFI boundary, the host checks both `Arc::ptr_eq`
  (same factory ownership) and offset/length bounds for H2D/D2H/D2D copies.
  `device_argmax` checks factory ownership and forwards the buffer length;
  the plugin checks the actual element capacity.
- On the plugin side, `RegisteredFactory.live_buffers` records the true
  `DeviceBuffer` for every `rt_allocate` allocation, including its length,
  alignment and VMM generation. Copy callbacks (`rt_copy_from_host*`,
  `rt_copy_to_host`, `rt_copy_device_to_device`) check the ranges again
  against the true length in `live_buffers`. `device_argmax` likewise checks
  lengths for pointers found in `live_buffers`. This prevents external C
  callers from supplying incorrect lengths that could cause out-of-bounds
  reads or writes. Callbacks without a buffer argument, such as `rt_sync`,
  need no lookup.

### 3. Graph capture and generation-specific deferred frees (`GraphBufferPins`)

CUDA Graph capture records device pointer addresses. Freeing a participating
buffer while the graph is still replayable would cause a GPU use-after-free
on the next `replay`. Simply rejecting the free and dropping the error would
instead leak device memory when a long-lived factory repeatedly rebuilds graphs.

`RegisteredFactory.graph_pins` resolves both problems with three records:

- `active_capture: Option<(DeviceGraphToken, HashSet<usize>)>` tracks only
  temporary endpoints referenced by the segment currently being captured.
  Starting capture of another segment **does not clear** the pins of
  previously installed segments.
- `installed: HashMap<(owner, slot, generation), HashSet<usize>>` merges the
  temporary set into the exact generation only after `end_capture` succeeds.
  It removes entries for that exact generation or for the owner only when
  the backend confirms `reset` (`had == true`) or successful `retire_owner`.
- `deferred_buffers: HashMap<usize, DeviceBuffer>` receives any buffer passed
  to `rt_deallocate` while pinned by a graph. The plugin removes it from
  `live_buffers`, so it immediately rejects later caller copies and prevents
  logical use-after-free. It moves the physical `DeviceBuffer` into
  `deferred_buffers` to keep the device memory valid. Once the last graph
  referencing the address is reset, aborted or retired,
  `drain_unpinned_deferred` submits unpinned buffers to `ep.deallocate`.
  The CUDA EP reclaims the physical device memory asynchronously after
  compute/copy completion events.

During `ReleaseEpFactory` teardown, the plugin performs best-effort cleanup
in order: **abort any remaining active capture** (so the process-wide CUDA
capture exclusion gate cannot stay locked indefinitely), **reset all
installed generations one by one and retire owners**, call **`ep.sync()`**,
and **submit `deferred_buffers` and `live_buffers` to `ep.deallocate`**.

### 4. Prevent deadlocks before entering capture-sensitive operations

In `ep-cuda`, synchronous H2D operations, allocations and synchronization
wait for the process-wide capture gate to clear. If a thread waits on that
gate while holding the `RegisteredFactory.ep` mutex and the capture thread
needs the same `ep` mutex for `end_capture` or `abort_capture`, the two deadlock.

Before taking the `reg.ep` lock, `rt_allocate`, `rt_deallocate`,
nonempty `rt_copy_from_host` / `rt_copy_from_host_at` / `rt_copy_to_host`,
`rt_sync`, `rt_wait_for_deferred_releases` and `rt_set_weight_residency_budget`
all check the factory's atomic `owned_capture_active` flag without locking,
and check again after taking the lock. If a managed capture is active on the
same factory, they fail closed immediately with an actionable error instead
of blocking while holding the lock.

### 5. Safe copy-back into uninitialized C output buffers

A C caller can pass memory from `malloc` that has not been initialized to
`rt_copy_to_host`. Calling `std::slice::from_raw_parts_mut` directly on
uninitialized memory in Rust is undefined behavior (UB). When `len > 0`,
`rt_copy_to_host` first copies into an initialized staging `Vec<u8>`, then
writes to the caller's pointer with `ptr::copy_nonoverlapping`.

## 5. What's implemented and what still needs hardware validation

> [!note] Distinguish shipped capabilities from follow-up implementation and hardware validation
> The table distinguishes code already merged into `main` from implementation and physical CUDA validation still pending (tracked in issue #3505).

| Module / path | Current status |
|---|---|
| `nxrt-ep-api::offload` data-only policy and environment variable parsing | Implemented |
| `nxrt-ep-api::abi::cuda_plugin` dynamic discovery, telemetry and `CudaPluginFactoryHandle` / `CudaPluginBuffer` | Implemented |
| `nxrt-ep-cuda-plugin` full V1 extensions (see above) | Implemented |
| Removal of static `nxrt-ep-cuda` linkage from `nxrt-python` (including `--features cuda`) | Implemented |
| `nxrt-session::load_cuda_plugin_provider` (host-staged adapter path) | Implemented |
| Single-factory `PluginRuntime` `Compute` mode that passes `DeviceId::cuda(ordinal)` device pointers directly, plus decode/graph/residency parity validation on real CUDA hardware | **Not implemented / pending hardware validation (see issue #3505)**. Until then, `nxrt-session/cuda` and `nxrt-engine/native-cuda` retain the explicit opt-in static `nxrt-ep-cuda` dependency, rather than substituting a “two factories + host staging” wrapper that only appears device-resident. |

Why not join `CudaPluginFactoryHandle` and `PluginExecutionProvider` with a
temporary `ExecutionProvider` wrapper before hardware validation? They each own
a separate `OrtEpFactory`, `CudaRuntime` stream and `CudaWeightResidency`, and
the current `staged_device` executor rejects non-CPU `TensorView` inputs.
Passing device pointers directly through one factory is the only final design
that preserves those ownership and execution boundaries.

## Formal sources

- [`EP_PLUGIN_ABI.md`](../../docs/architecture/EP_PLUGIN_ABI.md)
- [`nxrt_ep_extensions.h`](../../crates/nxrt-ep-api/include/nxrt_ep_extensions.h)
- [`nxrt-ep-api::abi::extensions`](../../crates/nxrt-ep-api/src/abi/extensions.rs)
- [`nxrt-ep-api::abi::cuda_plugin`](../../crates/nxrt-ep-api/src/abi/cuda_plugin.rs)
- [`nxrt-ep-cuda-plugin`](../../crates/nxrt-ep-cuda-plugin/src/lib.rs)

## Related notes

- [[execution/Plugin Execution Providers]]
- [[execution/CUDA Execution Provider]]
- [[architecture/Crate Architecture]]
- [[memory/Memory Management for Beginners]]
