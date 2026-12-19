---
title: Execution Backends
aliases:
  - ORT and Native Backends
  - Backend Selection
tags:
  - execution
  - onnx-runtime
  - nxrt
  - architecture
status: maintained
lang: en
created: 2026-08-17
updated: 2026-12-18
translated_from: 7a1a9d879389c4081db70f626b46e0bcffea1fba
translated_at: 2026-12-18
---

# Execution Backends

> [!summary] Question answered
> What is the difference between native nxrt and ONNX Runtime? Once you choose a backend, how do you choose a device?

## Three concepts that are easy to mix up

| Concept | Meaning |
|---|---|
| Generation engine | Handles prompts, scheduling, sampling and conversation state |
| Execution backend | Determines whether native nxrt or ONNX Runtime executes the model |
| Execution provider (EP) | Supplies executable kernels for a CPU, GPU or other device and declares which graph nodes or partitions it can execute |

Native CUDA and ORT CUDA can both use NVIDIA GPUs, but nxrt executes the graph
in the former case and ONNX Runtime executes it in the latter. Name both the
backend and the EP when comparing these paths.

## ORT backend

With `--backend ort`, `nxrt-ort` delegates graph execution to ONNX Runtime. The
generation engine still owns the token loop and sampling. Use this backend to run
with existing ORT providers or to compare results with native execution. Install
the runtime and the relevant provider separately; see the
[CLI usage guide](../../crates/nxrt-cli/README.md).

## Native nxrt backend

The CLI uses the native backend by default. A typical local setup starts with CPU:

```text
Model → Loading, shape inference and graph optimization
      → Session selects EPs and arranges partitions and transfers
      → Executor compiles and runs the selected graph
      → EP supplies device kernels
```

The native path gives direct control over graph optimization, device placement,
buffers and CUDA graph replay. Performance depends on model shapes, kernel
coverage, hardware and memory policy. Using the same GPU does not mean the two
paths have the same execution plan.

## Execution providers

The workspace includes native CPU, CUDA and QNN EPs. Drift and Linux AMD GPU
also have dynamic plugins the native Session can load. Plugins can also
integrate through the ORT plugin interface. Available features depend on each
entry point's ABI and the device's capabilities.

An EP determines what it can run, compiles kernels and submits device work. The
native Session can select providers in a specified order or assign different
partitions to different EPs when heterogeneous placement is configured. The
caller can supply placement constraints and a calibrated cost model when building
the session. For instance, an accelerator might support matrix multiplication
but not a shape operator. If mixed placement is allowed, the Session can assign
the remaining work to CPU and arrange transfers across partitions.

## Backend/device selection

Choose the graph execution backend first, then select an available device and
provider for it. Native CUDA needs the corresponding build feature, compatible
hardware and runtime libraries. Dynamic plugins need a matching plugin library.
The session is bound to an execution strategy at load time, so changing the
backend or EP requires reloading the session. To confirm the model is running on
the target device, check the actual partition and fallback reports rather than
relying on startup arguments alone.

## Comparing performance correctly

When comparing native execution with ORT, hold the model artifact, precision,
device, batch size and context length fixed, then report graph replay, threading
and memory policy. That gives readers enough information to interpret differences.

Start with:

- [`docs/benchmarks/README.md`](../../docs/benchmarks/README.md)
- [Build options for native CUDA and ORT CUDA](../../docs/build-features.md)
- [`docs/execution/CUDA_EP_STATUS.md`](../../docs/execution/CUDA_EP_STATUS.md)
- [`docs/execution/EP_CONFORMANCE.md`](../../docs/execution/EP_CONFORMANCE.md)

## Related notes

- [[execution/Drift Execution Provider]]
- [[execution/QNN Execution Provider and Heterogeneous NPU Placement]]
- [[execution/Plugin Execution Providers]]
- [[architecture/Crate Architecture]]
- [[architecture/Inference Request Lifecycle]]
- [[memory/Memory Management for Beginners]]
