---
title: GGUF and Mobius Graph Construction
aliases:
  - GGUF Importer
  - Mobius Graph Construction
  - GGUF 与 Mobius 图构建
tags:
  - architecture
  - gguf
  - mobius
  - importer
  - tokenizer
status: maintained
lang: en
created: 2026-12-16
updated: 2026-12-18
translated_from: 08e7f332b014eb921c3ee338283f6f7a92931ed8
translated_at: 2026-12-18
---

# GGUF and Mobius Graph Construction

GGUF is a model distribution format. Mobius builds an ONNX graph from the
architecture and weight information in the files. The engine then uses the
graph, weights, and inference metadata to run the model. This note explains how
all three come from the same model.

## From files to a runnable model

```mermaid
flowchart LR
    GGUF[GGUF shards and companion files]
    IO[Model I/O · assets and tokenizer]
    BUILDER[Mobius · build the ONNX graph]
    RUNTIME[Runtime · graph, weights, and inference metadata]

    GGUF --> IO --> BUILDER --> RUNTIME
    IO -->|Tokenizer and asset descriptions| RUNTIME
```

1. **Find the right files.** Model I/O identifies the main model, its shards, and
   any companion files. The low-level loader reads the headers, validates
   tensor ranges, and retains the weight data for execution.
2. **Build the graph from the model's declarations.** Mobius selects a builder
   based on `general.architecture`, layer configurations, and tensor layouts.
   Dense decoders, hybrid recurrent models, and encoders can share components
   with the same structure. For unsupported architectures, the import reports
   why it cannot proceed.
3. **Hand off to the runtime.** Direct loading passes the prepared graph and
   existing weight mappings to the native runtime without first writing an
   intermediate `.onnx` file. Model I/O reconstructs the vocabulary,
   tokenization rules, and special tokens from the GGUF declarations. Inference
   metadata describes the inputs, outputs, state ports, and how the components
   call one another.

For example, an image-and-text model might have a text decoder and a vision
companion file. Preprocessing and the vision component turn image inputs into
features for the decoder; text requests can use the same main model. Use the
model-package declarations to determine which modalities are available, not
just whether a filename contains `mmproj`.

## How packed weights are used during execution

Direct import can retain packed weights in a file mapping, so an execution
provider (EP) that supports the format can decode the weights block by block
and perform the computation. For example, an ONNX projection can express
unpacking and matrix multiplication as separate operators. An EP can recognize
that subgraph and perform both steps in a single kernel. Mapping the file does
not dictate how the device prepares the weights: execution may still require
uploading, rearranging, or unpacking them for the device.

Mobius primarily targets ONNX opset 29. The `pkg.gguf` domain uses model-local
functions to give common packed-weight projections, row lookups, and expert
paths recognizable boundaries. EPs that recognize them can fuse their
execution; runtimes that support the underlying ONNX operators can also inline
the function bodies. The `ai.ggml` domain expresses the semantics of certain
ggml operations themselves, such as recurrent updates or sparse indexing.
Neither domain represents private nodes that an EP generates during compilation.

## Choosing between direct loading and export

Use direct loading to run existing GGUF weights through nxrt's native runtime.
The selected device must have a native execution path that supports the
operators and quantization layouts the model actually uses. Export to ONNX to
inspect or run the graph with other tools. When using an exported graph, confirm
that the target runtime supports its opset, the operators it uses, and the
model-local functions exported with it.

Generation state is tied to the prepared model artifacts. If you change the
weights, tokenization rules, or execution graph, use state that matches the
new artifacts. Changes to documentation alone do not change the model's identity.

## Further reading

- [CLI and model-loading usage](../../crates/nxrt-cli/README.md)
- [Mobius architecture coverage and verification records](../../docs/genai/MOBIUS_ARCHITECTURE_COVERAGE.md)
- [Native CPU examples for loading GGUF and companion models](../../docs/BARE_GGUF_IMPORT.md)
- [Packed functions and the `ai.ggml` operator contract](../../docs/architecture/AI_GGML_OPSET.md)
- [[architecture/Quantization and Packed Formats]]
- [[metadata/Model Packages and Variants]]
