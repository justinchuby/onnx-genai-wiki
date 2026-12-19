---
title: Turn Transaction Lifecycle
aliases:
  - Turn Lifecycle
  - Atomic Turn Resolution
  - 单轮生成事务生命周期
tags:
  - architecture
  - generation
  - transaction
  - lifecycle
  - contracts
status: maintained
lang: en
created: 2026-12-15
updated: 2026-12-15
translated_from: ae07cf92f3d8093cd2be1e233583916014ebb7bf
translated_at: 2026-12-18
---

# Turn Transaction Lifecycle

> [!summary] Question answered
> When multi-turn sessions, streaming output, cancellation, and speculative decoding coexist,
> how does the engine preserve the atomicity of KV and state commits, rollbacks, and output
> publication for each generation turn without having each backend maintain its own divergent
> coordination logic?

## 1. Why a generation turn must be a transaction

A seemingly simple generation call touches several kinds of persistent or externally visible state:

- **Physical execution state**: The paged KV cache, recurrent/conv state, runner bindings, and
  optional speculative draft or proposer state.
- **Semantic and workflow state**: Session state cells in a multi-component workflow, effect
  versions, and output stream cursors.
- **Scheduling and ownership state**: Exclusive session ownership, active scheduler entries,
  and CUDA physical owner changes.
- **Externally visible output**: Token fragments or SSE streaming callbacks delivered to the caller.

If these states can only be partially restored after a failure, cancellation due to a client
disconnect, or a speculative verification rollback, the next request may see a mismatched KV
length, ghost tokens, or contaminated recurrent state. Conversely, if a callback delivery failure
**after commit** erroneously rolls back a committed state, the caller and the server are left
permanently out of sync.

## 2. Shared lifecycle contract and three execution paths

Each backend retains its own physical KV and graph state representation and its own baseline
participant. They share the same contract: capture the admission snapshot, execute, commit or
abort, then settle and publish. Three kinds of entry point drive this contract:

1. **Outer decode and prefill resolver (`resolve_turn` / `resolve_turn_without_publication`)**:
   Defined in `crates/nxrt-engine/src/engine/turn_lifecycle/mod.rs`, it covers 5 production
   paths: ORT generation, Native cold-start generation (including the outer decode of paired
   Native workflow dispatch), Native named or warmed session generation, ORT prompt-only
   prefill, and Native prompt-only prefill. The last two use the nonpublishing
   `resolve_turn_without_publication` wrapper. Some pre-admission setup failures during a
   Native cold start are handled separately, before entering the helper.
2. **Workflow interpreter**: `crates/nxrt-engine/src/pipeline/workflow/mod.rs` directly
   drives `TurnTransaction::commit` and `abort_workflow_turn`.
3. **Explicit Native streaming quantum loop**:
   `crates/nxrt-engine/src/engine/runtime/native_stream.rs` uses `StreamingGenerationControl`
   to commit or abort each quantum separately.

```mermaid
flowchart TB
    ADMIT[Admit turn & capture baseline<br/>TurnTransaction + backend participant]
    WORK[Execute work<br/>prefill / decode / speculative / workflow]
    COMMIT[commit participant<br/>consume turn by value]
    FC[GenerationControl::finish_commit]
    AC[after_commit]
    ABORT_C1[GenerationControl::abort_commit]
    ABORT_C2[GenerationControl::abort_commit]
    ABORT[abort participant<br/>attempt baseline restoration]
    SETTLE[settle closure]
    PUBLISH[publish<br/>buffered token delivery after settle]

    ADMIT --> WORK
    WORK -- Ok --> COMMIT
    COMMIT -- Ok --> FC --> AC
    AC -- Ok --> SETTLE -- Ok --> PUBLISH
    AC -- Err --> SETTLE
    COMMIT -- Err --> ABORT_C1 --> SETTLE
    WORK -- Err --> ABORT_C2 --> ABORT --> SETTLE
```

In `resolve_turn`, consuming `turn` by value prevents the same participant from being passed
to both `commit` and `abort`. The resolver distinguishes three error paths. Note that `settle`
is an ordinary closure, not an unwind guard: for example, `prefill_native` passes a no-op
and handles scheduler settlement at the outer layer.

1. **`work_result` returns `Err`**: Call `control.abort_commit()` if a control is present,
   execute `abort` to attempt to restore the admission baseline, then run `settle` and skip
   `publish`. If `abort` also fails, rollback details are attached to the original execution
   error as `{rollback:#}` text context, preserving both the original cause and the rollback
   diagnostics.
2. **`commit` returns `Err`**: `commit` has already consumed `turn`. The resolver calls
   `control.abort_commit()` and `settle`, skips `publish`, and does not call `abort`.
3. **`after_commit` returns `Err`**: The committed participant is not rolled back. The
   resolver runs `settle` directly and skips `publish`.
4. **Successful commit and delivery boundary**: `publish` runs only after `commit` and
   `after_commit` both succeed and `settle` completes. For buffered token callbacks in
   `resolve_turn`, delivery is outside the transaction; a callback error never rolls back
   committed state. Per-token delivery itself is not atomic: for example,
   `publish_committed_tokens` stops at the first callback error, so the receiver may see
   only a prefix of the committed turn.

> [!note] Durable commits versus progress notifications
> The `publish` constraint in `resolve_turn` applies to buffered token callbacks. Three
> kinds of notification are deliberately sent before the entire turn settles and do not
> indicate a durable commit of the turn: provisional workflow output in
> `ProvisionalRevisions` mode, `PromptProgress` callbacks during prompt evaluation, and
> Native streaming fragments delivered one committed quantum at a time.

## 3. Atomic linearization of cancellation and commit (`GenerationControl`)

Cancellation can come from an asynchronous HTTP disconnect or an external cancellation probe
and can race with commit at any time. Whole-turn and streaming modes use separate commit gates:

- **Whole-turn mode (`GenerationControl`, `crates/nxrt-engine/src/pipeline/mod.rs`)**:
  One atomic state machine transitions among `GENERATION_ACTIVE`, `GENERATION_CANCELLED`,
  `GENERATION_COMMITTING`, and `GENERATION_COMMITTED`, with `GenerationBoundary` checkpoints
  such as `BeforeWorkflowNode`, `AfterDecoderForward`, `BeforeProposer`, `AfterVerifier`,
  `BeforeSemanticCommit`, and `BeforeOutputPublication`.
  - If cancellation wins first, the checkpoint returns `GenerationCancelled { boundary }`,
    which `TurnAbortReason::from_error` classifies as `TurnAbortReason::Cancellation`.
    Other execution errors are classified as `ExecutionFailure`. Non-cancellation errors
    during workflow commit preparation are classified as `CommitFailure` by
    `TurnAbortReason::from_commit_error`.
  - Once commit takes the gate and enters `GENERATION_COMMITTING`, a direct `cancel()`
    call is rejected. But if commit itself fails, `abort_commit()` can still move the state
    from `GENERATION_COMMITTING` to `GENERATION_CANCELLED`.
  - Once commit enters `GENERATION_COMMITTED`, later cancellation does not affect that turn.
- **Streaming quantum mode (`StreamingGenerationControl`, `crates/nxrt-engine/src/pipeline/stream_control.rs`)**:
  `GenerationControl::into_streaming` requires an exclusive, non-streaming control handle in
  the `Active` or `Cancelled` state. After conversion, a whole turn can no longer be committed.
  Instead, `StreamingQuantum::begin_commit` consumes a single quantum and arbitrates with
  cancellation under a mutex. Cancellation can be latched while a quantum is committing:
  it does not undo the current quantum that already won the race, but it blocks later
  quanta from committing.

## 4. How the three participants maintain their baselines

### 1. Workflow transaction: `TurnTransaction`

In `crates/nxrt-engine/src/pipeline/turn_transaction.rs`, the workflow interpreter keeps
mutable values in a private SSA map for each execution. It never directly rewrites the
persistent session table.

- **Admission snapshot (`TurnCommittedBaseline`)**: The turn gets a `TurnTransactionId`
  and a `TurnBaselineId`. If the turn is bound to a session, `TurnTransaction::admit`
  snapshots every required session cell's state (`TurnStateBaseline::Absent | Present`),
  effect versions, and the cursors of output streams known at admission
  (`OutputPublicationBaseline` / `OutputStreamBaseline`). The workflow stages advisory
  cells separately and incorporates them at commit. The rollback target is determined
  by immutable stream identifiers and cursors, never by payload bytes or map iteration order.
- **Dynamic streams and two publication modes (`TurnPublicationMode`)**:
  - `CommitOnly` (default): Output stays in the transaction's working set. It becomes visible
    only after `TurnTransaction::commit` completes fallible write-set preparation and
    atomically replaces the committed map.
  - `ProvisionalRevisions`: The workflow can send provisional revisions to the host using
    a typed revision protocol. On abort, the publication journal passes every stream
    actually touched by the turn to `abort_for_streams`, including streams named dynamically
    at runtime with an empty baseline. It emits `TurnTransactionOutcome::AbortToBaseline`
    with the complete stream list so the receiver can reconcile it deterministically.
    Failure to deliver the final outcome is logged and does not override the transaction's
    terminal state.
- **Terminal-state guard**: Once `TurnTransactionResolution::Committed | Aborted` is
  reached, further operations are rejected, either by returning
  `TurnTransactionResolutionError` directly or by wrapping it as
  `TurnTransactionCommitError::Resolved` in `stage_state` / `commit`.

### 2. ORT decode participant: `DecoderTurnParticipant`

In `crates/nxrt-engine/src/engine/turn_lifecycle/ort_participant.rs`, the ORT decoder session's
KV pages and runner state cannot be represented as workflow `Value`s. `DecoderTurnParticipant`
works with `TurnTransaction` to maintain two layers of protection:

- **Ordinary rollback baseline (`admit`)**: Records the target decoder's token history,
  `kv_token_count`, and `DecodeTurnBaseline`, as well as the optional draft's. The outer
  layer saves speculative and connector statistics and `sampled_fastpath_failed`.
- **Conditional full-prompt COW protection (`protect_full_prompt`)**: If the reusable
  materialized prefix `keep` is shorter than the current materialized length (including
  rollback triggered by the `prompt.len() - 1` cap), or the draft needs to roll back,
  `clone_for_session_fork` clones the candidate decoder before mutation, and `kv_cache.fork`
  retains COW references to the original KV pages (`FullPromptUndo`). Commit releases
  the backup sequences. On abort, `restore_full_prompt_pages` transfers the retained page
  references back, reconstructs the sequence metadata, and uses `max` to restore each
  page's `filled` length, restoring the target first and then attempting the draft.
  This avoids reallocating page lists on the error path.
- **Post-commit publication**: `publish_committed_tokens` runs during the `publish` phase
  of `resolve_turn`. Callback errors do not propagate back into committed KV state.

### 3. Native decode participant: `NativeDecoderTurnParticipant`

In `crates/nxrt-engine/src/engine/turn_lifecycle/native_participant.rs`, the native `nxrt`
decoder has to handle CPU sequence state, restricted CUDA decoder replacement, proposer
state, and output authority together:

- **Physical baselines by session state (`NativeTurnBaseline`)**: Records a minimal but
  complete recovery point appropriate to the session's state: `Empty`, `Resident`,
  `ExactCpu(SequenceState)`, `CudaPrefix` (recurrent + conditioning checkpoint),
  `PreservedPrefix` (host past + recurrent + conditioning), or `Complete(NativePastSnapshot)`
  with a governor `MemoryLease`.
- **Output authority and commit receipt (`NativeTurnOutputAuthority` / `NativeCommittedTurn`)**:
  The authority binds a specific physical decoder (`physical_origin: Arc<()>`), logical
  identity (`NativeLogicalStateIdentity`), and phase (`Open` → optional `Staged` →
  `Committed | Aborted`). `NativeDecoderTurnParticipant::commit` accepts `Open` or `Staged`
  and creates a `NativeCommittedTurn` receipt. `PreparedNativeBufferedExecution::complete`
  receives the receipt on both branches and checks that it matches the staged authority
  on the speculative branch.
- **Rollback of a restricted CUDA owner swap (`CudaOwnerSwapUndo`)**: In the restricted
  case with no auxiliary workflow participant or shared proposer, switching to a new
  session installs an independent candidate CUDA decoder and puts the displaced
  `NativeDecodeSession` in the original logical session's `parked_cuda_owner` (at most
  one parked owner is allowed). If recursive admission fails or the turn aborts,
  `CudaOwnerSwapUndo::rollback` switches back to the original logical session and physical
  decoder.
- **Panic isolation and failure fallback (poison + best-effort reset)**:
  `native_state_boundary` uses `catch_unwind` to convert unwinding panics from the
  wrapped physical-state operations into ordinary errors. On the normal recovery path,
  `abort` handles `Resident` and owner swaps separately when attempting to restore the
  physical baseline. If restoration fails, the caller first clears
  `engine.native_active_session = None`. Only if the admission baseline has a
  materialized length (`materialized_len.is_some()`; an `Empty` baseline does not
  qualify) does the caller invoke `poison_native_generation` to mark the matching
  generation as poisoned. Later requests that try to reuse that poisoned owner are
  explicitly rejected. The caller then makes a best-effort attempt to `reset()` the
  shared physical decoder; if `reset()` also fails, the errors are combined.

## 5. Invariants at a glance

> [!important] Five rules for maintaining turn transactions
> 1. All fallible preparation must finish before **irreversible writes**, including write-set preparation inside `TurnTransaction::commit`.
> 2. On the buffered generation path through `resolve_turn`, token callbacks may fire only during `publish`, after `commit` and `settle`. Progress notifications (`ProvisionalRevisions`, `PromptProgress`, streaming quanta) must stay distinct from a durable whole-turn commit.
> 3. Rollback failure must not overwrite the original execution error. Preserve both the original cause and rollback diagnostics.
> 4. If normal Native physical baseline restoration fails and the baseline is materialized, detach the active slot, mark the damaged logical generation as poisoned, and make a best-effort reset of the shared physical decoder to protect sibling sessions.
> 5. New backends or generation modes should reuse `resolve_turn` or follow the same state machine's participant and transaction contracts, rather than copying private `try/catch/rollback` glue.

## Formal sources

- [`engine::turn_lifecycle`](../../crates/nxrt-engine/src/engine/turn_lifecycle/mod.rs)
- [`NativeDecoderTurnParticipant`](../../crates/nxrt-engine/src/engine/turn_lifecycle/native_participant.rs)
- [`DecoderTurnParticipant`](../../crates/nxrt-engine/src/engine/turn_lifecycle/ort_participant.rs)
- [`pipeline::turn_transaction`](../../crates/nxrt-engine/src/pipeline/turn_transaction.rs)
- [`GenerationControl` & `GenerationBoundary`](../../crates/nxrt-engine/src/pipeline/mod.rs)

## Related notes

- [[architecture/Inference Request Lifecycle]]
- [[contracts/Runtime Contracts]]
- [[execution/Execution Backends]]
- [[memory/Virtual Memory for KV Cache]]
