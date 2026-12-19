---
title: Crate Architecture
aliases:
  - Workspace Crates
  - Crate Layers
tags:
  - architecture
  - rust
  - crates
status: maintained
lang: en
created: 2026-08-17
updated: 2026-12-18
translated_from: 9ae93796a95e7720020ab07c2d2e5abd9db215ac
translated_at: 2026-12-18
---

# Crate Architecture

> [!summary] Question answered
> How does the workspace divide responsibilities? Which layer handles models, generation policy, and device execution?

nxrt covers everything from model import to deployment. For single-graph
inference, you can use the native Session directly. When you need preprocessing,
orchestration across multiple components, or generation policy, use the
higher-level engine. The layers below show how both paths share the same graph,
tensor, and device execution infrastructure.

## Layer map

```mermaid
flowchart TB
    SURFACE[Product surfaces<br/>CLI · server · Python · C]
    FACADE[Rust generation facade]
    DIRECT[Direct graph APIs]
    ENGINE[Generation engine]
    POLICY[Metadata · scheduler · KV · preprocess]
    INGRESS[Model I/O · loader · importers]
    ADAPTER[nxrt-ort adapter]
    SESSION[Session · placement and composition]
    EXEC[Executor · compile and run]
    TENSOR[Tensor storage and bindings]
    GRAPH[Graph IR · shape · optimizer]
    EPS[Execution providers]

    SURFACE --> ENGINE
    FACADE --> ENGINE
    DIRECT --> SESSION
    ENGINE --> POLICY
    ENGINE --> INGRESS
    ENGINE --> ADAPTER
    ENGINE --> SESSION
    SESSION --> EXEC
    EXEC --> GRAPH
    EXEC --> TENSOR
    EXEC --> EPS
```

## GenAI layer

### Facade and public surfaces

| Crate | Role |
|---|---|
| `nxrt` | Entry point for the Rust generation interface; re-exports public APIs including the engine and model metadata |
| `nxrt-cli` | Unified CLI and interactive REPL |
| `nxrt-server` | Provides an OpenAI-style HTTP/SSE interface; manages server-side sessions, access permissions, and cache publication |
| `nxrt-python` | Python interface, with generation exposed through `nxrt.genai` |
| `nxrt-genai-capi` | C-facing GenAI API |
| `nxrt-router` | Routing/model-selection support |

### Generation policy and state

| Crate | Role |
|---|---|
| `nxrt-engine` | Main orchestrator: loading, generation, unified turn transactions, the decode loop, sampling, speculative decoding, pipelines, and backend selection |
| `nxrt-scheduler` | Admission, priorities, batching, byte budgets, pressure and preemption decisions |
| `nxrt-kv` | KV pages, page tables, prefix cache, fork/rewind, tiered backing storage (RAM and SSD), and telemetry |
| `nxrt-metadata` | Inference metadata standard structures and validation |
| `nxrt-model-io` | Discovers model assets, interprets model configuration, tokenizers, and GGUF/PEFT weights, and verifies model-package file manifests |
| `nxrt-runtime-config` | Reads and validates the process's runtime configuration |
| `nxrt-preprocess` | Shared media codecs and model-declared image and audio preprocessing |
| `nxrt-ort` | Adapts ONNX Runtime sessions, tensors, and device interfaces |

For example, the HTTP server receives an image, the preprocessing library
converts it into the tensor the model expects, and the engine invokes the vision
component and decoder according to the workflow. The CLI and Python can reuse
the same preprocessing and generation logic.

## Native runtime layer

### Graph and model representation

| Crate | Role |
|---|---|
| `nxrt-ir` | Typed graph, nodes, values, shapes, layouts and device annotations |
| `nxrt-loader` | Reads model containers, tensors, and external weight data |
| `onnx-model-package` | Model-package format and package operations |
| `onnx-torch-importer` | Converts PyTorch `.pt2` archives into graphs, weights, and optional inference metadata; the caller creates the session |
| `nxrt-mobius` | Builds ONNX graphs from model architectures, including the model recipes used for GGUF import |
| `nxrt-shape-inference` | Shape inference |
| `nxrt-optimizer` | Graph optimization passes |
| `nxrt-quantization` | Runtime quantization contracts and support |
| `nxrt-cost-model` | Estimates placement costs from graph structure and measured rates; may return no estimate if required data is missing |
| `nxrt-operator-selection` | Operator/kernel selection support |

### Execution

| Crate | Role |
|---|---|
| `nxrt-session` | Constructs native sessions, selects EPs, plans heterogeneous partitioning, and coordinates transfers and execution across partitions |
| `nxrt-executor` | Prepares graphs and kernels for the selected EPs, binds buffers, and executes graphs, including control flow through subgraphs |
| `nxrt-tensor` | Manages tensor storage, device bindings, aliasing, and buffer lifetimes |
| `nxrt-eager` | Eager execution surface |
| `nxrt-ep-api` | Defines shared contracts for EPs, kernels, and weight sharing |
| `nxrt-ep-ops` | Portable operator implementations shared by EPs, such as a host kernel that reads a tensor's shape |
| `nxrt-ep-cpu` | CPU EP and kernels (also wrapped by the `nxrt-ep-cpu-plugin` dynamic plugin) |
| `nxrt-ep-cuda` | CUDA EP, kernels, graph capture and device execution (also wrapped by the `nxrt-ep-cuda-plugin` dynamic plugin) |
| `nxrt-ep-amdgpu` | AMD GPU execution on Linux, dynamically loaded through `nxrt-ep-amdgpu-plugin` |
| `nxrt-ep-qnn` | Qualcomm QAIRT/QNN execution on the HTP NPU and Adreno GPU |
| `nxrt-ep-drift-plugin` | Compiles supported graphs for ML Drift backends, including Metal, OpenCL, OpenGL ES, and WebGPU |
| `nxrt-ep-plugin` | ORT C ABI export adapter shared by multiple dynamic plugins |

The CPU and Drift plugins can also reuse the Executor to run subgraphs the
plugins have claimed. The plugin has already supplied the execution provider
for that part of the graph, so it can compile and run it directly. In an ordinary
native session, Session still handles device selection and heterogeneous
placement. See [[execution/Plugin Execution Providers|Plugin execution providers]].

### Foundations and interoperability

| Crate family | Role |
|---|---|
| `nxrt-memory*` | Memory planning, virtual memory, CUDA memory (including GPU capability discovery), and memory governance |
| `nxrt-ort-sys` | Low-level bindings to ORT C headers (`bindgen`/`libclang`) and dynamic library loading (sole owner of `OrtSearchEnv`) |
| `nxrt-qnn-sys` | Low-level bindings to the Qualcomm QAIRT/QNN C API v2.x, used by `nxrt-ep-qnn` for dynamic loading without a build-time SDK dependency |
| `nxrt-mldrift-sys` | Low-level bindings to the MLDrift C/C++ compiler and runtime, used by `nxrt-ep-drift-plugin` |
| `nxrt-cuda-version-guard` | Guard for CUDA binding version selection and shared library discovery table |
| `nxrt-tracer` | Runtime tracing and Perfetto-compatible events |
| `nxrt-comm` | Distributed communication and buffer ownership |
| `nxrt-capi` / `python` / `dlpack` | Native runtime language and tensor interoperability |
| `nxrt-protocol-trace` | Protocol conformance traces |
| `nxrt-cpuinfo` | CPU capability discovery |

## Where shared logic belongs

The interface layer uses the engine, the engine uses the runtime and generation
policy, and the runtime uses graph, tensor, and device contracts. For example,
if CPU and Drift both need to compute a tensor's shape, put the common
implementation in the shared operator library rather than having one EP import
another. Model container handling stays in the import layer; the executor
receives graphs and weights that have already been parsed.

For more detail on ownership and boundaries, see
[crate responsibilities and boundaries](../../docs/architecture/CRATE_BOUNDARIES.md).

## Related notes

- [[start/Repository Map]]
- [[architecture/Inference Request Lifecycle]]
- [[execution/Execution Backends]]
- [[memory/Memory Management for Beginners]]
