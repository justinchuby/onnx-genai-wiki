---
title: Workflow Orchestration and Zero-Copy Loops
aliases:
  - Workflow Interpreter
  - Zero-Copy Loop Carries
  - 多组件工作流编排与零拷贝循环
tags:
  - architecture
  - workflow
  - pipeline
  - kv-cache
  - performance
status: maintained
lang: en
created: 2026-12-15
updated: 2026-12-17
translated_from: 476875466ca8824c47f7ed5e815bf6b482621795
translated_at: 2026-12-18
---

# Workflow Orchestration and Zero-Copy Loops

> [!summary] Question answered
> How does the generic typed workflow interpreter in `nxrt-engine` orchestrate multi-component generation
> (autoregressive decoding, diffusion denoising, multimodal conditional branches, and postprocessing)
> without hard-coding model topology? How does it preserve unique ownership of large state tensors
> carried across loop iterations, such as a fixed-capacity KV cache, so they can be updated in place
> without copying?

## 1. Why a unified declarative workflow interpreter is needed

Modern generative models have moved beyond a single decoder ONNX file. A multimodal or world
model package may include text and vision encoders, an autoregressive reasoner, a diffusion
denoiser, a spatiotemporal VAE, an audio decoder, and conditional routing subgraphs. Writing
dedicated control flow for each model family would mean changing engine code every time a new
architecture is added, contrary to the central principle of [[metadata/Metadata Driven Runtime]].

`nxrt-engine/src/pipeline/workflow/` implements a generic typed workflow interpreter
(`WorkflowRuntime` and `WorkflowExecutionPlan`). It only consumes the `WorkflowSpec` declared
and validated by `nxrt-metadata` and the compiled `WorkflowNode` graph:

```mermaid
flowchart TB
    META[nxrt-metadata<br/>WorkflowSpec · TensorContract · WorkflowStateCell]
    PLAN[WorkflowExecutionPlan<br/>Request and literal bindings · symbol resolution · component validation]
    EXEC[WorkflowRuntime interpreter<br/>Sequence · Invoke · Loop · Branch · Emit + internal Transfer · ExecutionIsland]
    BRIDGE[Device Bridge & StableComponentBinding<br/>ORT CUDA IoBinding · GraphCaptureId · reuse device buffers]
    LOOP[Zero-Copy Loop Carry<br/>Avoid extra aliases · pin with try_alias_clone · keep unique ownership for in-place KV updates]

    META --> PLAN --> EXEC
    EXEC --> BRIDGE
    EXEC --> LOOP
```

The compiled execution nodes (`WorkflowNode`) fall into two groups: the first five correspond
to `WorkflowStep`s that can be declared in metadata, and the last two are planned or generated
only by the runtime.

- **`Sequence`**: Executes a list of child nodes in order.
- **`Invoke`**: Invokes a declared `WorkflowComponent`, binds named inputs, and produces named SSA outputs.
- **`Loop`**: Contains `setup`, `body`, the continuation predicate `continue_when`, the iteration
  cap `max_iterations`, the termination policy `termination`, an optional `iteration` counter,
  and the `carried` state table.
- **`Branch`**: Selects a `cases` or `default` subgraph according to a runtime scalar condition.
  Before cloning the scope for a branch, it materializes all device-resident values in that scope
  on the host.
- **`Emit`**: Publishes incremental results for a declared output **name** whose declaration
  carries a `WorkflowOutputRole`, such as `Tokens`, media frames, or an audio stream. It also
  supports payload-free retract and finalize operations and connects to the
  `OutputPublicationJournal` described in [[architecture/Turn Transaction Lifecycle]].
- **`Transfer`** (internal; cannot be written directly as a metadata `WorkflowStep`): The
  current handler accepts only a CPU target and calls `clone_value`. It rejects non-CPU
  targets and does not perform layout conversion or explicit device materialization.
- **`ExecutionIsland`** (internal; cannot be written directly as a metadata `WorkflowStep`):
  A fused execution unit generated only by the ORT backend planner. The native backend
  deliberately does not plan execution islands. An island can be captured as a graph on CUDA
  as needed, but a component override still makes it fall back to ordinary step-by-step
  execution.

## 2. Compilation and hot-path reuse: `WorkflowExecutionPlan` and `StableComponentBinding`

To avoid parsing metadata, validating shape symbols, or rebuilding device bindings on every
request, the workflow runtime separates one-time preparation from repeated execution (see
`crates/nxrt-engine/src/pipeline/workflow/device_bridge.rs`):

1. **Separate the shared load-time index (`WorkflowFastIndex`, `fast_index.rs`) from the
   request-time plan (`WorkflowExecutionPlan`)**:
   - When model loading freezes the shared `Arc<WorkflowPlan>`, it builds a read-only
     `WorkflowFastIndex` once. For every `WorkflowNode::Loop` it precomputes a
     `CompiledLoopAnalysis`: `emits_generation_tokens` and the `CompiledCarryFlags` for each
     carry cell (`unique_next_when_all_active`, `input_shared_in_body`,
     `drop_stale_body_output_when_all_active`, `can_move_output_when_all_active`,
     `drop_body_input_before_move`, `has_service_group`). This eliminates full-graph AST
     traversals at every token step. It also precomputes `CompiledComponentMeta` for each
     component (`stage_key`, `shared_aliased_ports`, `shared_aliased_inputs`,
     `output_ownership_companions`) and the global `final_state_writer_bindings` /
     `indexed_scatter_components`. `upsert_tensor_value` reuses existing `String` key
     allocations to avoid reformatting strings or scanning `state_plan` linearly on every
     `Invoke`.
   - On each request, `WorkflowExecutionPlan::new_hosted` validates component overrides, binds
     request and literal inputs, validates input contracts, resolves dynamic symbols, and
     initializes input slots using that request's data. Each subsequent `execute()` retains
     only persistent inputs, clearing transient SSA and emit values when execution ends.
2. **Input role binding, model-specific prompt templates, and sampling projection
   (`values.rs` & server routes)**: `bind_workflow_inputs` prefers tensors explicitly
   supplied by the caller, including media, dimensions, frame rate, action inputs, and
   sampling tensor overrides. Only when a tensor is not explicitly provided does it use
   `workflow_request_value` to project control-related `RuntimeInputRole`s from
   `GenerateRequest`, such as `PromptTokens`, `EosTokenIds`, `EosTokenLengths`,
   `MaxIterations`, `Seed`, and sampling parameters. For roles such as `VideoMedia`,
   `Width`, `Height`, `Fps`, and `ActionInput`, `workflow_request_value` returns `None`.
   For multimodal diffusion and world model workflows (`generate_image`, `generate_video`,
   `generate_video_audio`, `generate_action`), metadata can declare a nonempty,
   model-specific Jinja `prompt_template` on the `WorkflowInput` for the `prompt_tokens` /
   `negative_prompt_tokens` role. Before tokenization, `nxrt-server` injects the route's
   request context through `ChatTemplate::render_with_limited_kwargs`, avoiding hard-coded
   model family logic on the server:
   - Dedicated image pipelines (`/v1/images/generations` for image-only models, and
     `/sdapi/v1/txt2img` and `/sdapi/v1/img2img`) provide `prompt`, `negative_prompt`,
     `steps`, `guidance_scale`, and optionally resolved `width`/`height`.
   - World model pipelines (`/v1/videos`, `/v1/videos/sync`, `/v1/actions/generations`,
     `/v1/infer`, and `/v1/images/generations` when a world model is loaded) provide
     `prompt`, `negative_prompt`, `steps`, and the conditional keys `width`/`height`,
     `num_frames`, `fps`, `seconds` (injected only when the resolved values satisfy
     `num_frames > 0 && fps > 0`), `enable_audio`, and `guidance_scale`.
   - When sampling inputs come from request projection and `GenerateOptions::greedy`
     is true, the sampler inside the graph cannot see that Boolean flag directly.
     `effective_sampling()` therefore projects it as `temperature = 0.0`, `top_k = 1`,
     `top_p = 1.0`, and `min_p = 0.0`, so a conforming sampling graph performs a strict
     argmax.
3. **Device bridging and stable bindings (`compile_device_bridge_components` / `StableComponentBinding`)**:
   - `compile_device_bridge_components` uses a two-hop upstream heuristic to find
     components before an `ExecutionIsland` that are reused inside a loop. If an input
     producer cannot be resolved, it can fall back to selecting the preceding invocation.
     This keeps tensors on the device between components where possible.
   - `StableComponentBinding` is enabled only for eligible ORT CUDA sessions when the
     `(component, input_shapes)` binding key matches. It uses `Arc<Session>` and
     `Arc<Allocator>` to keep the component session and persistent `IoBinding` alive,
     and records `service_generation` (`PassId`) and `graph_id` (`GraphCaptureId`)
     for reuse of stable device output buffers. If the output shape cannot be resolved
     ahead of time, execution falls back to regular `session.run`. Even on a binding
     cache hit, input copies can still be necessary, and graph replay additionally
     depends on `session.graph_capture()`.
   - The interpreter has two device → host copy paths: `materialize_workflow_value_copy`
     copies the value back and increments `host_staging_count` before the copy starts.
     `materialize_workflow_value` replaces the entry in `values` with a host tensor in
     place and does **not** increment `host_staging_count`. This second path covers
     materializing the whole table before expanding a branch and reading loop boundaries
     such as `max_iterations`, predicates, and `ShapeRecurrence`. Thus
     `Engine::host_staging_count()` is a separate, local counter, not a measure of all
     device → host transfers.

## 3. The two-stage loop execution model and zero-copy state carries

A workflow loop is represented by `WorkflowLoopPlan`
(`crates/nxrt-engine/src/pipeline/workflow/native_publication.rs`). It is split into
`begin_workflow_loop`, `advance_workflow_loop`, and `end_workflow_loop` so the general
interpreter and the scheduler's token-driven stepping loop share the same semantics:

- **`begin_workflow_loop`**: Executes the `setup` subgraph, materializes `max_iterations`
  as a host scalar, then assembles initial state for each `carry` cell according to
  `WorkflowLoopCarrySource` (`PriorState` / `Initializer` / `Explicit`) and writes it
  to `carry.next`. If a state cell's reader is declared as a service component port
  (`StateReader::ComponentPort`) and has no materialized source yet, the interpreter
  skips the materializing clone and lets the underlying service supply the state at
  the port directly.
- **`advance_workflow_loop`**:
  1. Checks the host controller and the continuation predicate `continue_when`. If and
     only if `telemetry.max_iterations_only && host.is_none() && termination == GenerationEos`,
     it skips copying `continue_when` from the device and reading its bytes. Instead,
     it validates only the dtype and shape and synthesizes a mask with all rows active.
     If a host object such as `GenerationControl` is attached at the outer layer,
     `host` is `Some` even when that host does not take over nodes inside the loop body.
     In addition, `loop_ended_by_predicate` is recorded only for generation loops
     that publish `WorkflowOutputRole::Tokens`, so auxiliary loops such as diffusion
     denoising cannot set it early and misreport why text generation ended.
  2. Prepares the `carry.body_input` for `carried` state entering `body`. After `body`
     executes, it validates output shapes according to `ShapeRecurrence`
     (`Invariant` / `Growing` / `Bounded`) and updates `carry.next`.

### Why naive loop carries break in-place KV reuse

> [!warning] Extra `Value` aliases break unique ownership for in-place KV updates
> Fixed-capacity in-place KV updates in the native backend (for example, `ScatterElements`
> writing back into the KV cache, where a single fixed-capacity KV cache for a 7.5B BF16
> model can reach about 604 MB) require suitable backend support, buffer geometry, and
> external backing storage. The incoming tensor must also have **unique external
> ownership** (`is_exclusively_owned_external()`, always false for nonexternal backing
> storage). The native host KV path separately checks allocation identity and internal
> ownership; it may reuse a cache allocation but still copy the seed bytes. If the
> interpreter keeps both `carry.next` and a `carry.body_output` left from the previous
> iteration in `values`, or adds a handle alias via `clone_value` / `share_workflow_value`,
> the external reference count exceeds 1. The previously uniquely owned external
> buffer is then no longer eligible for in-place reuse.

Before entering `body`, `advance_workflow_loop` uses static read/write analysis of the graph
and **moves ownership rather than creating an extra alias** whenever every safety guard holds:

1. **Three pieces of static read/write analysis**:
   - `body_uses`: The read count for each SSA name within `body`.
   - `body_defines`: The set of output names **guaranteed to be redefined** in `body`
     (`collect_workflow_always_defined`).
   - `outside_uses`: The set of names referenced by the rest of the workflow outside this
     `body`, including declared outputs and subsequent nodes (`collect_workflow_uses_outside_body`).
   - If the interpreter encounters an `ExecutionIsland` whose internal reads and writes
     are opaque, it sets `has_opaque_island = true` and conservatively falls back to
     the safe path.
2. **Zero-copy transfer of input ownership (`unique_next`)**:
   When `carry.body_input != carry.next`, all batch rows are active (`all_active`),
   `!has_opaque_island` holds, and `carry.next` is referenced by only one `carry` and appears
   in neither `body_uses` nor `outside_uses`, `values.remove(&carry.next)` moves the value
   directly into `carry.body_input` without creating an extra alias or clone. Otherwise
   `clone_value` preserves `carry.next`.
3. **Remove stale `body_output` from the previous iteration**:
   Remove the previous iteration's `body_output` early only when
   `all_active && !has_opaque_island && body_defines.contains(carry.body_output)` holds,
   `carry.body_output` differs in name from both `body_input` and `next`, it is produced
   by only one `carry` (`output_counts == 1`), and it appears in neither `body_uses` nor
   `outside_uses`. This prevents an old handle from continuing to pin the underlying
   buffer.
4. **Protect shared reads and partially active batches (`pinned_inputs` + `try_alias_clone()`)**:
   The interpreter tries `val.try_alias_clone()` in either of two cases:
   - The batch has multiple rows with some inactive, and the state does not belong to a
     service group (`!all_active && active_rows.len() > 1 && state.service_group.is_none()`),
     so `merge_inactive_rows` must run after `body`.
   - `carry.body_input` may be read by multiple readers in `body`: `has_opaque_island`,
     `input_reads > 1`, multiple `carry` cells share the same `body_input`, or `body`
     still reads `carry.next` when `body_input != next`.

   If the value supplies a zero-copy alias, the interpreter stores it in `pinned_inputs`
   and calls `drop(pinned_inputs)` after executing `body`. In-place operators see the
   additional alias and automatically use copy-on-write, protecting bytes from before
   the iteration for other readers and `merge_inactive_rows`.
5. **Write output back to `carry.next` (three branches)**:
   - **Uniquely movable output (`can_move_output`)**: When
     `all_active && !has_opaque_island && body_defines.contains(carry.body_output)` holds,
     `output_counts == 1`, and the output has no `outside_uses`, move the value directly
     back into `carry.next` with `values.remove(&carry.body_output)`. Remove the
     `carry.body_input` slot at the same time only if `body_input` differs in name from
     both `next` and `body_output`, belongs to only one `carry` (`input_counts == 1`),
     and has no `outside_uses`.
   - **Shared or service-managed path**: In all other cases where
     `all_active || state.service_group.is_some()`, use `share_workflow_value` to retain
     the device handle. If service-managed state produces no new `body_output` in
     `values`, keep the existing `carry.next`.
   - **Merge for partially active batches**: When `!all_active && state.service_group.is_none()`,
     materialize the values and call `merge_inactive_rows(current, next, &active_rows, state)`
     to merge the active rows with the preserved rows.

```mermaid
flowchart LR
    NEXT["carry.next"]
    IN["carry.body_input<br/>(move on unique_next without adding aliases)"]
    PIN["pinned_inputs<br/>try_alias_clone()<br/>Pin only for multiple readers or a multi-row inactive merge"]
    BODY["Loop Body<br/>Check backend eligibility + unique ownership of external storage"]
    INPLACE["Eligible and exclusive<br/>Update fixed-capacity KV in place"]
    COW["Pinned alias or ineligible backend<br/>Copy-on-write / regular path"]
    OUT["carry.body_output<br/>→ can_move_output moves back to carry.next<br/>or share / merge_inactive_rows"]

    NEXT -- "unique_next (body_input != next)" --> IN
    IN --> BODY
    IN -. "shared / needs_inactive_merge" .-> PIN
    PIN -. "Adds an external alias" .-> BODY
    BODY -- "eligible & exclusive" --> INPLACE --> OUT
    BODY -- "aliased / non-exclusive" --> COW --> OUT
```

## 4. Observability and diagnostic metrics

- **`WorkflowRuntime::workflow_performance_diagnostic()`**: Exposes the
  `WorkflowPerformanceDiagnostic` snapshot for the most recent **committed** run, including
  `last_elapsed_ns`, `last_ttft_ns`, `last_emit_timestamps_ns`, `last_loop_iterations`,
  `last_component_invocations`, `last_stage_runs`, `last_stage_elapsed_ns`,
  `last_emit_events`, `last_emitted_elements`, `last_steps_per_second`,
  `last_elements_per_second`, and `islands` (per-island diagnostics).
- **`Engine::host_staging_count()`**: A local counter independent of
  `WorkflowPerformanceDiagnostic`. It counts only requests that copy through
  `materialize_workflow_value_copy`, not the in-place materialization triggered by
  `materialize_workflow_value`. It is useful as an additional signal when investigating
  regressions, not as a complete record of transfers.

## Formal sources

- [`crates/nxrt-engine/src/pipeline/workflow/mod.rs`](../../crates/nxrt-engine/src/pipeline/workflow/mod.rs)
- [`crates/nxrt-engine/src/pipeline/workflow/fast_index.rs`](../../crates/nxrt-engine/src/pipeline/workflow/fast_index.rs)
- [`crates/nxrt-engine/src/pipeline/workflow/native_publication.rs`](../../crates/nxrt-engine/src/pipeline/workflow/native_publication.rs)
- [`crates/nxrt-engine/src/pipeline/workflow/device_bridge.rs`](../../crates/nxrt-engine/src/pipeline/workflow/device_bridge.rs)
- [`crates/nxrt-engine/src/pipeline/workflow/values.rs`](../../crates/nxrt-engine/src/pipeline/workflow/values.rs)
- [`crates/nxrt-metadata/src/validation/workflow.rs`](../../crates/nxrt-metadata/src/validation/workflow.rs)

## Related notes

- [[metadata/Metadata Driven Runtime]]
- [[architecture/Inference Request Lifecycle]]
- [[architecture/Turn Transaction Lifecycle]]
- [[execution/Drift Execution Provider]]
- [[memory/Virtual Memory for KV Cache]]
