---
title: Repository Map
aliases:
  - Start Here
  - Codebase Map
tags:
  - wiki
  - architecture
  - onboarding
status: maintained
lang: en
created: 2026-08-17
updated: 2026-12-18
translated_from: 213ed074cfb2b3022824466e64a2c36ca4cc83f8
translated_at: 2026-12-18
---

# Repository Map

> [!summary] Question answered
> How do the main parts of nxrt work together, and where should a change start?

## What problem does nxrt solve?

nxrt is building an **end-to-end inference stack**: from model import and
preparation through graph optimization, device placement and execution, to
workflows, application integration and deployment. Generative AI is one kind
of workload; the same foundation also supports embedding extraction, speech
recognition and other ONNX inference tasks.

## Two common entry points

- **Run a graph.** An application uses `InferenceSession` to load ONNX, pass
  tensors and read the results. The session picks execution providers (EPs)
  and graph placement. The executor compiles and runs the graph.
- **Run a task or workflow.** A caller requests a result through the CLI,
  HTTP or language bindings. The engine uses model declarations to arrange
  preprocessing, component calls and state. For text generation, it also
  manages sampling and the generation loop.

```mermaid
flowchart TD
    USER[Application]
    DIRECT[Direct ONNX graph API]
    ENGINE[nxrt-engine · task and workflow orchestration]
    POLICY[Metadata · preprocessing · scheduling]
    ORT[ONNX Runtime backend]
    SESSION[Native session · placement]
    EXEC[nxrt-executor]
    EP[CPU / CUDA / plugin EPs]

    USER --> DIRECT
    USER --> ENGINE
    DIRECT --> SESSION
    ENGINE --> POLICY
    ENGINE --> ORT
    ENGINE --> SESSION --> EXEC --> EP
```

## Top-level areas

| Path | What belongs here |
|---|---|
| `crates/nxrt-*` | Generation engine and product interfaces, plus the native ONNX runtime, EPs and memory mechanisms. See [[architecture/Crate Architecture]]. |
| `crates/onnx-torch-importer` | Pure-Rust importer from PyTorch 2.15 `.pt2` archives to ONNX IR 14 / opset 29. The standalone CLI is built with the `nxrt-cli` `pt2` feature. |
| `crates/onnx-std*` | ONNX standard-library work |
| `docs/` | Formal design, measured status, investigations and benchmark evidence |
| `wiki/` | Learning paths and concept explanations |
| `scripts/` | Model build, benchmark and operational helpers |
| `models/` | Local/generated model artifacts when present; not the source of runtime contracts |
| `xtask/` | Repository maintenance and developer tasks |

## Find code by task

| You want to change | Start with |
|---|---|
| Public Rust generation API | `crates/nxrt` and `crates/nxrt-engine` |
| Prompt-to-token generation behavior | `crates/nxrt-engine/src/engine` and `decode_loop` |
| Sampling or constraints | `crates/nxrt-engine/src/sampling.rs`, `logits/`, `processors/` |
| Speculative decoding | `crates/nxrt-engine/src/speculative/` |
| KV pages, prefix reuse, fork or rewind | `crates/nxrt-kv` |
| Admission, batching or preemption | `crates/nxrt-scheduler` and engine `batched` integration |
| Inference metadata and model I/O (tokenizer, chat templates) | `crates/nxrt-metadata`, `crates/nxrt-model-io` |
| Runtime environment variable configuration | `crates/nxrt-runtime-config` |
| Image/audio preprocessing | `crates/nxrt-preprocess` |
| OpenAI-compatible HTTP serving and cluster routing | `crates/nxrt-server`, `crates/nxrt-router` |
| CLI and REPL | `crates/nxrt-cli` |
| ONNX graph representation | `crates/nxrt-ir` |
| PyTorch `.pt2` archive import (opset 29) | `crates/onnx-torch-importer`, then [[architecture/PyTorch PT2 Pure-Rust Importer]] |
| Declarative GGUF / Mobius graph construction | `crates/nxrt-mobius`, then [[architecture/GGUF and Mobius Graph Construction]] |
| Model loading and external weights | `crates/nxrt-loader`, `crates/onnx-model-package` |
| Graph optimization, shape inference and operator pruning | `crates/nxrt-optimizer`, `crates/nxrt-shape-inference`, `crates/nxrt-operator-selection` |
| EP selection, partitioning and cross-device execution | `crates/nxrt-session`; explicit cost estimation tools are in `crates/nxrt-cost-model`. |
| Compiling and running a graph after placement | `crates/nxrt-executor` |
| Lifetime of tensors, device bindings and buffers | `crates/nxrt-tensor` |
| Execution-provider contract | `crates/nxrt-ep-api` |
| Device kernels and plugins | Look by device: `nxrt-ep-cpu`, `nxrt-ep-cuda`, `nxrt-ep-amdgpu`, `nxrt-ep-qnn` or `nxrt-ep-drift-plugin`. See [[execution/Execution Backends]]. |
| Plugin EP export and interoperability | `crates/nxrt-ep-plugin`, `nxrt-ep-api::abi::extensions` |
| Memory governance or virtual memory | `crates/nxrt-memory-governor`, `crates/nxrt-virtual-memory`. See [[memory/Memory Management for Beginners]]. |
| Tracing and profiling | `crates/nxrt-tracer` and engine `runtime_trace` |
| Distributed collectives | `crates/nxrt-comm` |
| Python/C/DLPack bindings | `nxrt-python` (including `nxrt.genai`), `*-capi`, `nxrt-dlpack` |

## Find documentation by question

| Question | Start with |
|---|---|
| What does the nxrt inference stack cover? | [Inference architecture overview](../../docs/architecture/DESIGN.md) |
| How are responsibilities split between layers today? | [Crate boundaries](../../docs/architecture/CRATE_BOUNDARIES.md) |
| How is memory actually behaving? | [`docs/memory/MEMORY_ARCHITECTURE.md`](../../docs/memory/MEMORY_ARCHITECTURE.md) |
| What is the proposed memory contract? | [`docs/memory/MEMORY_MANAGEMENT_MODEL_DESIGN.md`](../../docs/memory/MEMORY_MANAGEMENT_MODEL_DESIGN.md) |
| How does the native CUDA execution path work? | [[execution/CUDA Execution Provider]] |
| How should models declare behavior? | [`docs/genai/MODEL_METADATA.md`](../../docs/genai/MODEL_METADATA.md) |
| Where are benchmark results? | [`docs/benchmarks/README.md`](../../docs/benchmarks/README.md) |

For the full source-precedence-aware index, see [[start/Documentation Guide]].

## Suggested first hour

1. Read the root [`README.md`](../../README.md) for product capability and CLI shape.
2. Read [[architecture/Crate Architecture]].
3. To see how model files enter the runtime, start with [[architecture/PyTorch PT2 Pure-Rust Importer|PT2 import]]. For generation, see the [[architecture/Inference Request Lifecycle|generation request lifecycle]].
4. Compare the two paths in [[execution/Execution Backends]].
5. Use the [[start/Documentation Guide|documentation guide]] to find the relevant contracts and measurements.
