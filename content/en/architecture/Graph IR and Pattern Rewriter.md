---
title: Graph IR and Pattern Rewriter
aliases:
  - Graph IR
  - ONNX Runtime IR
  - IR Pattern Rewriter
  - 图 IR 与声明式模式重写器
tags:
  - architecture
  - ir
  - optimizer
  - pattern-matching
  - invariants
status: maintained
lang: en
created: 2026-12-15
updated: 2026-12-16
translated_from: c1602145a12983888e070b5bbf771a63f1285175
translated_at: 2026-12-18
---

# Graph IR and Pattern Rewriter

> [!summary] Question answered
> How does `nxrt-ir` preserve SSA graph invariants during optimization through read-only views and controlled mutation primitives? How do execution providers (EPs) use the same declarative `Pattern` engine to recognize operations, isolate subgraphs, and safely rewrite them?

## 1. Why the IR enforces graph invariants through the type system

In the native `nxrt` runtime, `crates/nxrt-ir` provides a stable contract
implemented entirely in safe Rust (`#![forbid(unsafe_code)]`). The loader, shape
inference, optimizer, session, and all EPs (CPU, CUDA, Drift, and plugin EPs)
depend on it. See [[architecture/Crate Architecture]].

The graph IR serves two phases:

1. **Optimization and partitioning (mutable):** the loader builds the graph, shape inference propagates type and shape facts, and optimization passes and EP fusion rules rewrite local topology and isolate regions for compilation.
2. **Execution (frozen):** `Arc<Graph>` gives the executor and compiled kernels shared, read-only access to the graph.

If `Graph`, `Node`, or `Value` exposed its internal collections as mutable
`pub` fields, a rewrite could change `node.inputs` without updating
`value.consumers`, or overwrite `value.dtype` without updating the knownness
flags for inferred shape and type. This could leave dangling edges, duplicate
SSA outputs, orphaned subgraphs, or contradictory inference facts. The rewrite
often would not fail immediately; the error could surface later during
partitioning or kernel dispatch, where it is harder to diagnose.

`nxrt-ir` therefore combines **restricted handles at compile time with graph
validation at run time**. All topology changes that affect multiple objects go
through controlled `Graph` methods. Live nodes and values expose only restricted
handles without `DerefMut`, so callers cannot bypass `Graph` to change those
fields. `Graph::validate()` checks consistency across nodes at run time; for
example, it detects `DuplicateOutput` if `insert_node` is used with an output
`ValueId` already owned by another node.

## 2. Core objects and encapsulation boundaries

```mermaid
flowchart TB
    G["Graph (sole authority for structural changes)<br/>private: nodes / values / inputs / outputs<br/>initializers / sparse_initializers / opset_imports / subgraphs"]
    NM["NodeMut&lt;'a&gt; (Deref only, no DerefMut)<br/>Can change metadata such as name, op_type, normalized domain, attributes, and device"]
    VM["ValueMut&lt;'a&gt; (Deref only, no DerefMut)<br/>Can change name, layout, and device, or update dtype/shape and their inference flags"]
    EDGE["Graph's controlled topology primitives<br/>insert_node / remove_node / replace_node<br/>replace_input / push_input / set_node_inputs / set_node_outputs<br/>set_inputs / set_outputs / set_initializer / set_opset_import / set_subgraph"]
    VAL["Graph::validate()<br/>Checks bidirectional SSA edges, DuplicateOutput, and dangling subgraph owners at run time"]

    G -->|"node_mut()"| NM
    G -->|"value_mut()"| VM
    G --> EDGE
    EDGE --> VAL
```

### 1. `Graph`: read-only access and centralized topology maintenance

`Graph` (`crates/nxrt-ir/src/graph.rs`) provides read-only accessors for all
structural fields:

| Category | Read-only methods | Controlled mutation methods |
|---|---|---|
| Node and value storage | `nodes()`, `values()`, `node(id)`, `try_node(id)`, `value(id)`, `try_value(id)` | `create_value`, `insert_node`, `remove_node`, `replace_node`, `node_mut`, `value_mut` |
| Graph boundary | `inputs()`, `outputs()` | `set_inputs`, `set_outputs`, `add_input`, `add_output` (automatically maintain the `Value::is_graph_input()` / `is_graph_output()` flags) |
| Weights and sparse weights | `initializers()`, `sparse_initializers()`, `initializer(id)` | `set_initializer`, `remove_initializer`, `set_sparse_initializer`, `remove_sparse_initializer` |
| Opsets and domains | `opset_imports()`, `opset_import(domain)` | `set_opset_import`, `remove_opset_import`, `set_opset_imports` (automatically normalize `"ai.onnx"` to `""`) |
| Control-flow subgraphs | `subgraphs()`, `subgraph(owner, attr)` | `set_subgraph` (asserts that the owning `NodeId` is live to prevent dangling subgraphs), `remove_subgraph` |

> [!important] Key invariant: mutable handles without `DerefMut`
> `Graph::node_mut` returns `NodeMut<'_>` (`crates/nxrt-ir/src/node.rs`), and `Graph::value_mut` returns `ValueMut<'_>` (`crates/nxrt-ir/src/value.rs`). Both implement `Deref` but not `DerefMut`:
> - You cannot overwrite an entire live node or value with `std::mem::swap` or `*handle = ...`.
> - You cannot bypass `Graph` to change `Node::{id, inputs, outputs}` or `Value::{id, producer, consumers, is_graph_input, is_graph_output}`.
> - `Value::new` is limited to `pub(crate)`; all graph values must be allocated through `Graph::create_value*`.

### 2. `Node` and `Value`: controlled edge edits and consistent inference facts

- **Edge edits:** use `Graph::{replace_input, push_input, truncate_inputs, resize_inputs, set_node_inputs, push_output, set_node_outputs}` to change one or more input or output slots. `set_node_inputs` does not report an error if an earlier step has already cleared the old slots. `set_node_outputs` explicitly rejects duplicate SSA outputs on one node, preserving single-producer semantics.
- **Domain normalization:** `Node::set_domain`, `NodeMut::set_domain`, and `Graph::set_opset_import` all normalize `"ai.onnx"` to `""`, so representing the standard domain in two ways cannot lead to different matching or version lookups.
- **Source declarations and inferred facts are separate:** read a `Value`'s inferred `dtype` and `shape` through `dtype()`, `shape() -> &[Dim]`, and `tensor_shape()`; use `Graph::value_shape_is_known(id)` to check whether rank and shape are known. Writes must use `set_dtype`, `set_shape`, `set_dim`, `clear_dtype`, `clear_shape`, `set_tensor_facts`, or the in-place, allocation-free `map_shape_dims` so the internal knownness flags stay in sync. These methods update only the inferred facts. The model's source declaration, `declared_type`, is deliberately maintained separately through `declared_type_mut` / `set_declared_type`.
- **Explicit validation:** `Graph::validate()` checks bidirectional producer/consumer edges, single-producer outputs with no duplicates (`DuplicateOutput`), graph input and output flags, live initializers, and live owner nodes for all `subgraphs`. Optimization passes, unit tests, and loaders can call it at their boundaries.

## 3. Isolating a closed subgraph: `Graph::isolate_region`

When a compiler or EP needs to extract a region for graph-backed compilation or
to validate an operator fusion, it cannot simply recurse through producers and
guess the dependencies. That can silently pull external weights, values reused
across regions, or control-flow lexical captures into the region.

`Graph::isolate_region(nodes, boundary, outputs)`
(`crates/nxrt-ir/src/graph_extraction.rs`) keeps the source graph read-only and
requires the caller to declare an explicit boundary:

1. **The boundary must be complete.** Every dependency outside the region, including immutable initializers and lexical captures referenced by nested control-flow subgraphs, must be listed in `boundary`. A missing dependency or a value produced inside the region incorrectly listed in `boundary` results in `IrError::GraphExtraction`.
2. **Port order and copying costs are explicit.** The extracted, standalone `Graph` exposes ports in the order of the caller's `boundary` and `outputs` and preserves the original node attributes, symbols, and weight-reference handles without changing the source graph. For dense weights, extraction copies only the underlying `WeightRef` handle, **not** the large tensor payload. The implementation clones the entire graph's metadata before trimming unselected entries, however, so sparse protobuf weights (`SparseTensorData`) that own their `Vec` payload are cloned once before trimming, even if they lie outside the region.
3. **Extraction is separate from deletion.** `isolate_region` only builds the closed copy. To decide whether the original nodes can be safely deleted or replaced with a fused node, callers must separately check whether any intermediate values have consumers outside the region.

## 4. Declarative pattern matching and fusion rewrites

In `nxrt-ir`, graph pattern recognition (`crates/nxrt-ir/src/pattern/`) is
strictly read-only. It does not perform constant folding, mutate the graph, or
decide partitioning, and it has no C++ or Python dependencies. Rewrite logic
belongs in `crates/nxrt-optimizer` and the EPs.

### 1. Two frontends, one immutable plan and executor

The conventions in `docs/architecture/IR_PATTERNS.md` are:

- **Use the textual DSL for fixed declarative patterns** (`Pattern::parse_ort` / `Pattern::parse_native`). Write one named SSA assignment per meaningful intermediate step so topology and candidate branch order are clear. A `std::sync::LazyLock<Pattern>` compiles it once per process, not once per match or graph.
- **Use the typed Rust builder for programmatically generated or composed patterns** (`Pattern::builder()`). Compose the same immutable `Pattern` plan from control flow or parameters without concatenating or interpolating untrusted text.

Both frontends apply the same SSA, connectivity, arity, annotation, and nested
subgraph validation and produce the same `Pattern` object.

### 2. `MatchSession`, boundary policies, and budgets

For an unchanged `Graph`, build an index once with `MatchSession::new(&graph)`,
then call `session.match_at(&pattern, root, options)` or `find_matches` repeatedly:

- **Boundary policy (`BoundaryPolicy`):** `BoundaryPolicy::OrtBoundary` rejects non-returned intermediate values that escape as graph outputs, reach consumers outside the region, or are captured lexically by nested subgraphs. This keeps rewrites from breaking external reads. `BoundaryPolicy::Structural` matches structure alone without restricting escapes.
- **Match budgets (`MatchBudget` / `MatchBudgetScope`):** `MatchBudgetScope::Search` applies to one query, not to the full lifetime of the `MatchSession`. `MatchBudgetScope::Root` resets the budget for every candidate root visited by `find_matches`. The budgets keep deep, symmetric fan-in graphs from degenerating into exponential backtracking.
- **Borrow lifetimes:** matches and `MatchSession` borrow `&Graph`, so release both before applying a rewrite. Make the replacement through `Graph`'s controlled topology primitives and rebuild the session index before matching again.

### 3. Responsibilities from recognition to safe rewriting

| Layer | Crate | Responsibility |
|---|---|---|
| Declarative recognition | `nxrt-ir::pattern` | Compiles an immutable `Pattern`; uses `MatchSession` to check topology, declared dtype/shape/literal constraints, and the selected `BoundaryPolicy`; returns named captures for values, attributes, and subgraphs |
| Rule binding and traversal anchors | `nxrt-optimizer::recognition` | `RecognitionRule::parse` / `from_pattern` bind the target pattern and traversal anchor for reuse in shared and private optimization passes |
| Portable input lowering and standard fusion (device-independent) | `nxrt-optimizer::{microsoft_lowering,standard_fusion}` | `MicrosoftDomainLowering` lowers 16 input `com.microsoft` opset-1 operators to equivalent standard `ai.onnx` (opsets 13–29) or `pkg.torch.aten` (opset 1, `Inverse -> linalg_inv`). `StandardOpFusion` then rewrites decomposed standard subgraphs into standard fused `ai.onnx` operators from opsets 17–29. Both passes are enabled by `OptimizationLevel::All` (the session default) and by default in `onnx-torch-importer` |
| Rewrite eligibility and private fusion | EPs such as `nxrt-ep-cpu`, `nxrt-ep-cuda`, and `nxrt-ep-drift-plugin` | Check numerical semantics, broadcasting/alignment, device placement, and kernel capability that the pattern does not express; then use `Graph`'s controlled primitives to replace the region with a private fused operator (for example, in `pkg.nxrt._private` / `pkg.nxrt._private.drift`) |

### 4. Standard ONNX opset 17–29 fusion (`StandardOpFusion`)

Unlike the older `OpFusion` that emits private `com.microsoft::*` contrib
operators, `StandardOpFusion` (`crates/nxrt-optimizer/src/standard_fusion.rs`)
emits only standard `ai.onnx` operators natively supported by both the CPU and CUDA EPs:

| Target standard operator (`ai.onnx`) | Required opset | Recognized pattern and boundary guarantees |
|---|---:|---|
| `LinearAttention` | 29 | `linear`/`gated`/`delta`/`gated_delta` state updates in single steps and forward recurrent `Scan` along axis 1; no reverse scans |
| `Attention` | 24 | 4-D MHA/MQA SDPA (`Softmax(MatMul(Q, Transpose(K)) * scale [+ const_mask]) @ V`); requires a finite positive `scale` and a provably safe constant mask, rejecting dynamic runtime masks and general GQA broadcasting |
| `RotaryEmbedding` | 23 | Full and partial GPT-NeoX (`interleaved=0`) and GPT-J (`interleaved=1`) rotation; supports shared `cos`/`sin` and `position_ids` |
| `RMSNormalization` | 23 | `x / sqrt(mean(x^2) + eps) * weight` and `rsqrt` forms; preserves exact mixed-precision `Cast` rounding boundaries |
| `LayerNormalization` | 17 | LayerNorm with shared or separate `Sub` nodes, with or without bias; the variant that promotes the stash to FP32 requires a bias |
| `Gelu` | 20 | Exact `Erf` (`approximate="none"`) and `Tanh` (`approximate="tanh"`) approximation |
| `Swish` | 24 | `x * Sigmoid(x)` and `x * Sigmoid(alpha * x)` |

`standard_fusion_passes()` runs in a fixed order:
`GroupedMatMulTransposeFusion -> ConstantFolding -> DeadNodeElimination -> MicrosoftDomainLowering -> StandardOpFusion -> ConstantFolding -> DeadNodeElimination`.
`MicrosoftDomainLowering` (`crates/nxrt-optimizer/src/microsoft_lowering.rs`; see
`docs/architecture/MICROSOFT_DOMAIN_LOWERING.md`) treats `com.microsoft` as an
input compatibility domain only: passes do not add or emit its operators except
for `EPContext`. Before EPs claim nodes, the pass lowers equivalent
`Gelu`/`FastGelu`/`BiasGelu`/`Silu`/`ScaledSiLU`/`BiasAdd`/`LayerNormalization`/`SimplifiedLayerNormalization`/`SkipLayerNormalization`/`SkipSimplifiedLayerNormalization`/`RotaryEmbedding`/`LinearAttention`/`FusedMatMul`/`FusedMatMulBias`/`FusedGemm`/`Inverse`
operators to standard `ai.onnx` (opsets 13–29) or `pkg.torch.aten` (opset 1).
Strict precision, layout, and escaping-output checks cause the pass to skip
non-equivalent cases. For example, it leaves `QuickGelu` with differing
`-inf -> 0` semantics and narrow-precision FP16/BF16 fused skip-connection or
bias GELU variants in place.

Both passes share `apply_default_opset_bump`. With
`StandardOpFusionConfig::allow_opset_bump` set to `true` (the default, capped by
`max_opset = Some(29)`), a pass upgrades `graph.opset_imports[""]` when the
original default-domain opset is too low for the new operator. It uses
`Node.version` to pin existing default-domain nodes, including subgraph nodes
that inherit an outer opset, to the original opset so their revision semantics
do not change. To disallow upgrades when exporting an artifact with a single
opset, such as EPContext, set `allow_opset_bump: false`.

> [!tip] Distinguish matcher guarantees from rewrite-specific eligibility checks
> `MatchSession::match_at` validates the declared topology, dtype/shape/literal predicates, and under `OrtBoundary` the absence of escapes from non-returned intermediates. It does **not** establish rewrite correctness for the caller. The rewrite pass still needs its own eligibility predicates for numerical approximation error (such as epsilon and NaN semantics), hardware layout and alignment, and EP capability checks. See [[execution/Execution Provider Contract]].

## 5. Related notes and source references

- [[architecture/Crate Architecture]] — where `nxrt-ir` sits in the workspace dependency layers
- [[architecture/PyTorch PT2 Pure-Rust Importer]] — import runs `standard_fusion_passes()` by default to fuse standard opset 17–29 operators
- [[execution/Execution Provider Contract]] — how EPs declare graph IR capabilities and consume optimized subgraphs
- [[development/Testing and Verification]] — how graph validation and rewrite regression tests are organized
- `crates/nxrt-ir/src/{graph.rs,node.rs,value.rs,graph_extraction.rs}` — `Graph`, `NodeMut`/`ValueMut`, and `isolate_region` implementations
- `crates/nxrt-optimizer/src/{microsoft_lowering.rs,standard_fusion.rs}` — `MicrosoftDomainLowering`, `StandardOpFusion`, and `standard_fusion_passes()` implementations
- `docs/architecture/MICROSOFT_DOMAIN_LOWERING.md` — the `com.microsoft` input compatibility contract and pre-EP lowering table
- `docs/architecture/IR_PATTERNS.md` — full `nxrt_ir::pattern` grammar, builder API, and runnable `rustdoc` examples
