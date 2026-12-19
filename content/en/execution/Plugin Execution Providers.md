---
title: Plugin Execution Providers
aliases:
  - Plugin EPs
  - EP ABI
tags:
  - execution
  - ep
  - plugin
  - abi
  - ffi
status: maintained
lang: en
created: 2026-08-17
updated: 2026-12-18
translated_from: 1bca96ef47560dc4ac0d444a14f5a1b23db97078
translated_at: 2026-12-18
---

# Plugin Execution Providers

> [!summary] Question answered
> How do nxrt and ONNX Runtime load execution plugins? How does a plugin run a part of the graph once it claims it?

Native nxrt calls execution providers in-process through the Rust EP interface.
Plugins are separate dynamic libraries. The host uses a stable C ABI to query
devices, hand off graph partitions and invoke compiled kernels.

| Surface | Purpose |
|---|---|
| Rust `ExecutionProvider` trait | In-process native nxrt EP contract |
| ORT plugin-EP C ABI + versioned `nxrt_ep_query_extensions_v1` extension | Export or load out-of-tree and first-party EPs as dynamic libraries, with support for both the standard ORT plugin protocol and native nxrt extensions |

## The host places the graph; the plugin runs what it claims

Take ONNX Runtime handing a `Loop` to the nxrt CPU plugin. The host first asks
whether the plugin can run the loop, then decides whether to place the loop
there. Once the CPU plugin claims it, the plugin runs the loop body with
`nxrt-executor` and the same CPU execution provider. It can reuse tensor binding
and control-flow logic without creating an inner nxrt Session to select a device.

When a native nxrt Session loads a plugin, the outer Session also owns placement.
If the plugin declines a region during claiming, the outer Session can assign it
to another EP as configured or report that the region cannot be placed.
Compilation or execution errors in control flow the plugin has already claimed,
such as `Loop`, are returned directly. Drift also reuses the same executor for
subgraphs that need to run on the host.

**Placement and compilation are separate decisions.** Drift can run a partition
already placed on it as one device graph or with its own ordinary kernels. If
optional whole-partition compilation cannot complete, Drift uses its ordinary
kernels by default. The host does not reassign the partition to another EP.
For strict compilation settings, see [[execution/Drift Execution Provider]].

## How dynamic libraries negotiate capabilities

The standard ORT entry points create and release plugin factories. On top of
that, `nxrt_ep_query_extensions_v1` lets the host discover optional capabilities
the plugin supports, such as configuring factories per device, sharing tensors,
querying device memory state or capturing device graphs. The host and plugin
negotiate a table prefix both understand, then use the callbacks the plugin
declares and implements. Even when a plugin can execute an operator in the
native environment, it still needs enough shape, type and weight information
through the current ABI entry point to claim it.

Tensors and handles follow their respective ownership rules. Borrowed callback
pointers are valid only during the callback; persistent objects are destroyed
through their supplied release interfaces. The plugin library stays loaded until
the kernels, resources and callbacks that still use it are done.

## Choosing a plugin for deployment

The workspace includes dynamic plugins for CPU, CUDA and Linux AMD GPUs, as well
as the Drift plugin with multiple device backends. QNN has a native EP in the
workspace; the ONNX Runtime QNN provider is a separate integration path. Check
what your specific host, plugin version and device support before deploying.

## Formal sources

- [`EP_PLUGIN_ABI.md`](../../docs/architecture/EP_PLUGIN_ABI.md)
- [`EP_PLUGIN_EXPORT_ABI_TRUTH.md`](../../docs/ep-plugin/EP_PLUGIN_EXPORT_ABI_TRUTH.md)
- [How EPs execute control-flow subgraphs](../../docs/architecture/EP_CONTROL_FLOW.md)

## Related notes

- [[execution/Dynamic CUDA Plugin Architecture]]
- [[execution/Execution Provider Contract]]
- [[contracts/Runtime Contracts]]
- [[api/API Design Principles]]
