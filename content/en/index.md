---
title: nxrt Knowledge Base
aliases:
  - Home
  - Wiki Home
tags:
  - wiki
  - home
status: maintained
lang: en
created: 2026-08-18
updated: 2026-12-18
translated_from: 2799e685afdc7cf07d923cd5b598d7b42f1f9b97
translated_at: 2026-12-18
---

# nxrt Knowledge Base

nxrt is building an end-to-end inference stack: prepare a model, run it on the
selected device, and deliver the results through an application or service.
You can run a single ONNX graph directly or orchestrate a workflow across
multiple models. Embedding extraction, speech recognition and generative AI
all use the same execution foundation.

This wiki is written for people first. Each path starts with an explanatory
note; links to source and formal documents provide evidence without becoming
prerequisite homework.

## Choose a learning path

### Understand the repository

Start with [[start/Repository Map]], then follow:

1. [[architecture/Crate Architecture]]
2. [[architecture/Graph IR and Pattern Rewriter]]
3. [[architecture/GGUF and Mobius Graph Construction]]
4. [[architecture/PyTorch PT2 Pure-Rust Importer]]
5. [[architecture/Quantization and Packed Formats]]
6. [[architecture/Inference Request Lifecycle]]
7. [[architecture/Workflow Orchestration and Zero-Copy Loops]]
8. [[architecture/Turn Transaction Lifecycle]]
9. [[architecture/Constrained Decoding and Sampling]]
10. [[architecture/Multi-Model Serving and Admission]]
11. [[execution/Execution Backends]]
12. [[execution/Execution Provider Contract]]

### Understand execution providers

- [[execution/CPU Execution Provider]]
- [[execution/CUDA Execution Provider]]
- [[execution/Drift Execution Provider]]
- [[execution/QNN Execution Provider and Heterogeneous NPU Placement]]
- [[execution/Plugin Execution Providers]]
- [[execution/Dynamic CUDA Plugin Architecture]]

### Understand memory

[[memory/Memory Management for Beginners]] explains allocation, virtual
backing, shared mappings, governors, holders and the provider's stream/context
responsibilities from first principles.

[[memory/MoE Router Skew and Always-On Experts]] explains how expert-selection
skew was measured for a trained-router MoE model, and why it decides whether a
residency policy has anything to exploit.

[[memory/Virtual Memory for KV Cache]] walks through what the virtual
memory manager actually does when a KV cache grows, when a prefix is shared,
when one physical handle is mapped at several virtual addresses, and when a
release or a teardown synchronization fails.

[[memory/Tiered KV Prefix Cache]] explains the content-addressed RAM and SSD
cache built from chains of chunks, how recurrent sidecars for hybrid
architectures are matched on read, and how the on-disk format prevents path
escapes, checks frame integrity and bounds reads.

### Understand model prompt formats

[[prompting/Chat Templates]] explains how a message array becomes the token
sequence a model sees: template structure and conventions, why generation
starts at the position right after the rendered assistant prefix, multimodal
placeholder variants, recipient-scoped channels (`to=self` / `to=user` /
`to=<tool>`), and how tool calls are rendered and fed back.

[[prompting/Tool-Call Protocols and Dialects]] covers 13 versioned
`ToolProtocol` wire extensions, how GGUF template detection resolves ambiguity,
bounded streaming parsing, how forced `tool_choice` works with constrained
decoding grammars, and the contract for feeding back multi-turn history.

[[performance/Chunked Prefill]] explains how long prompts enter the model in
chunks and how native CUDA can reuse query widths to reduce recompilation.

### Change or measure the runtime

- [[development/Testing and Verification]]
- [[performance/Performance Engineering Playbook]]
- [[performance/Chunked Prefill]]
- [[performance/Continuous Batching]]
- [[performance/Speculative Decoding and MTP]]
- [[observability/Tracing and Profiling]]
- [[api/API Design Principles]]

### Understand contracts and models

- [[contracts/Runtime Contracts]]
- [[contracts/Formal Verification with TLA+]]
- [[metadata/Metadata Driven Runtime]]
- [[metadata/Model Packages and Variants]]

## Source of truth

> [!important] Explanations are not specifications
> Current code and reproducible measurements take precedence, followed by
> authoritative documents under `docs/`, accepted design decisions, and then
> these explanatory notes.

The wiki distinguishes shipped behavior from proposed design. If a note and
the implementation disagree, treat that as a documentation bug and verify the
current source.

## Reading in Obsidian

The complete `wiki/` directory is an Obsidian-compatible vault. Notes use
stable English paths, YAML properties, wikilinks and callouts while remaining
ordinary Markdown in GitHub and the published site.

See [[README|Wiki index and conventions]] for every note and
[[meta/Using this Wiki]] for authoring details.
