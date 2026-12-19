---
title: Drift Execution Provider
aliases:
  - ML Drift EP
  - Drift EP
  - Drift 执行提供者
tags:
  - execution
  - drift
  - metal
  - webgpu
  - plugin
  - gpu
status: maintained
lang: en
created: 2026-12-15
updated: 2026-12-18
translated_from: f87e858788949f7c954f52917cb1e76de8335736
translated_at: 2026-12-18
---

# Drift Execution Provider

Drift compiles supported ONNX graphs for the GPU. This note explains how it
integrates with nxrt, when it can reduce data movement and how to verify which
path a model actually used.

## What the two plugin layers do

```mermaid
flowchart LR
    HOST[Host session]
    PLUGIN[Drift EP · graph compilation]
    DEVICE[ML Drift device backend]

    HOST -->|hands off executable graph partitions| PLUGIN
    PLUGIN -->|creates buffers and submits GPU programs| DEVICE
```

`nxrt-ep-drift-plugin` is the execution plugin the host loads. It decides which
graphs it can claim, compiles suitable operator combinations and generates device
programs. Below it, the ML Drift device backend creates buffers, compiles
programs and submits them. Platforms use different backends, such as Metal on
Apple platforms or WebGPU in browsers. The project also builds OpenCL and OpenGL
ES backends. Device capabilities and supported graphs vary by platform.

On macOS, the runtime needs two libraries from the same nxrt revision: the Drift
EP plugin and the Metal backend. Set `NXRT_ML_DRIFT_BACKEND_LIBRARY` to the
backend library and use `ml_drift:metal` when registering the plugin to identify
the expected backend. This name verifies the selection; it does not replace the
library path. See the [Drift installation and usage guide](../../crates/nxrt-ep-drift-plugin/README.md)
for the full commands.

## Why graph shape affects GPU execution

Drift can prepare a kernel for one operator or compile a suitable whole
partition into a device graph. Compiling a partition can combine connected
computations so intermediate results don't have to be written back to memory.
For example, consecutive packed-weight projections can read weight blocks
directly on the GPU rather than expanding all weights into floating-point
values first.

Whether an operator can run this way depends on input type, shape, layout and
device capability. By default, Drift tries to compile an eligible whole
partition. If the partition is ineligible or preparing the device graph fails,
Drift continues with its own ordinary kernels. This is separate from the host's
placement decision for unclaimed regions.

When diagnosing a run, distinguish these two questions:

| What to verify | What to check |
|---|---|
| Was the graph placed on Drift? | Check the host's placement report. To verify coverage, use exclusive placement to expose unclaimed regions. |
| Did Drift compile the whole partition as a single device graph? | Check Drift's compilation and runtime logs. `NXRT_DRIFT_COMPILE_PARTITION=0` disables whole-partition compilation. With `=1`, preparation errors for an eligible partition are reported instead of falling back to ordinary kernels. |

Exclusive placement means Drift claims the partition. `Shape` and `Size` can
still run on the plugin's host path because they only need tensor metadata, not
the tensor data copied back to CPU. Drift can reuse the native Executor for host
subgraphs with dependencies. See [[execution/Plugin Execution Providers]].

## How shared memory reduces copying

The Metal backend provides shared tensors where supported. The caller and
device can bind the same memory, for example to keep a fixed-capacity KV buffer
across generation steps. Direct binding depends on the actual layout, alignment
and write permissions. Incompatible ports use suitable packing buffers.
Read-only model weights can also be borrowed directly from a file mapping when
their layout permits it.

To diagnose Metal data movement, warm up first, then run a separate diagnostic
pass with `NXRT_DRIFT_METAL_TIMING=1`. `mapped_fallback_bytes` counts bytes from
mapped inputs that fell back to a host copy. Shared tensor accesses include
direct bindings, so their count is not a copy count. Use the same model,
precision and device when comparing performance, and keep diagnostic overhead
out of the measured runs.

## Further reading

- [Drift build, registration and strict placement examples](../../crates/nxrt-ep-drift-plugin/README.md)
- [[execution/Execution Backends]]
- [[performance/Performance Engineering Playbook]]
- [[memory/Virtual Memory for KV Cache]]
