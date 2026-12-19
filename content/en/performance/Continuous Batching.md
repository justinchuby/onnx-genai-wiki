---
title: Continuous Batching
aliases:
  - Continuous Batching and Multi-Slot Interleaving
  - 连续批处理与多槽位调度
tags:
  - performance
  - batching
  - scheduler
  - prefill
  - decode
status: maintained
lang: en
created: 2026-12-15
updated: 2026-12-18
translated_from: 36c220b9bf10ba95185911f313767bc44f0ffefe
translated_at: 2026-12-18
---

# Continuous Batching

> [!summary] Questions answered
> When generation requests arrive concurrently, how does the runtime tell whether a decode backend
> supports continuous batching? How does it admit and reclaim sequences in fixed physical rows,
> interleave chunked prefill across multiple slots with `O(1)` pointer swaps on CPU, Metal, and
> hybrid architectures, and protect active decode latency with a decode-repay pacer? How does the
> standalone `nxrt-scheduler` provide fair sharing and symbolic batch admission?

## 1. Declaring capabilities and measuring actual occupancy (`BatchingCapability` and `BatchOccupancy`)

In `crates/nxrt-engine/src/batched.rs`, the engine does not guess whether it can batch requests.
Two explicit types distinguish what a backend can batch from how many rows it advanced in each step:

- **`BatchingCapability`**: `max_concurrent_sequences: Option<usize>` gives the structural limit
  of the decode path. `None` means no structural limit beyond memory and `--max-batch`; `Some(1)`
  means the path can advance only one sequence. The accompanying `reason` string is for operators
  and can be used in logs and `/v1/resources`. `effective_max_batch(requested)` clamps the requested
  width to the valid range. Individual adapters may enforce stricter contracts at construction:
  Native CUDA's `NativeBatchedDecodeSession` requires `max_batch` to equal the pinned CUDA batch
  width exactly, not just be less than or equal to it.
- **`BatchOccupancy`**: records how many rows each batch executor invocation advances. On ORT and
  Native CUDA paths that genuinely share one model forward pass, it directly counts the sequences
  decoded together in that pass. On the non-CUDA interleaved path
  (`NativeSlotBatchedDecodeSession`), it counts the slots scheduled by that round of `step_select`,
  not the rows combined in one model call.

## 2. `ContinuousBatchManager` and the declarative loop

`ContinuousBatchManager` manages a FIFO wait queue (`queue`), a fixed-width array of physical rows
(`rows`), admission notifications (`admissions`), and output events (`events`). A declarative
workflow drives each step:

```mermaid
flowchart LR
    Q[FIFO Queue<br/>submit] --> ADMIT[admit_available_rows<br/>FIFO into fixed physical slots]
    ADMIT --> CURSOR[WorkflowGenerationCursor::advance<br/>onnx-genai.continuous-batch]
    CURSOR --> STEP[Optional prefix restore + 1 prefill_row_chunk<br/>+ decode step_select]
    STEP --> ROUTE[Per-row logits extraction<br/>HostRows / Ort / conditional DeviceToken]
    ROUTE --> CHECK[finish_pass<br/>pass-end emit vs committed+staged diagnostic]
```

Key boundaries:

- **Fixed physical rows and a declarative cursor**: `ContinuousBatchManager` uses
  `WorkflowGenerationCursor` to drive the loop defined by the `onnx-genai.continuous-batch`
  contract. One placeholder prompt token per row fixes the width of the row axis: when a row
  finishes, it leaves an empty slot instead of shifting its neighbors. Admission from the wait
  queue into physical rows is strictly FIFO (`queue.pop_front()`). `step()` runs
  `admit_available_rows()`, advances `cursor.advance(...)` once, and replays the
  `pending_output_rollbacks` registered during that step. At the end of the pass, `finish_pass`
  runs a **post-pass diagnostic** that compares each row's declarative emit stream against its
  committed tokens plus the staged tokens of any row still running. This catches stream
  discrepancies caused by row reuse. Row events themselves are published at row commit, not held
  until the end of the pass.
- **Multiple-EOS stopping policy**: construction resolves the complete `EndTokenPolicy` once.
  This prevents the batching path from generating past a stop token on multi-EOS models by using
  only the tokenizer's first EOS.
- **Per-row device/host logits routing (`RowPending` and `LogitsD2hStats`)**: the extraction layer
  routes conditionally. If the backend returns device-resident logits (`BatchStepLogits::Device`),
  only rows that need a host processor chain or logprobs transfer all `[vocab]` logits
  (`RowPending::HostLogits`). Rows that can sample on the device return only a 4-byte token ID
  (`RowPending::DeviceToken`). `routed_stats` accounts for actual D2H bytes. Of the current
  built-in adapters, Native CUDA and Native multi-slot return `HostRows`; both ORT adapters return
  `Ort`. The 4-byte path is active only if the backend implementation returns `Device`.

## 3. Backend adapters and `O(1)` non-CUDA slot swaps (`slot_batch.rs`)

Every continuous batching backend implements the `BatchedDecodeSession` trait. There are two
physical execution models:

- **One shared forward pass**: ORT's static and shared-buffer paths
  (`BatchedStaticCacheDecodeSession` and `BatchedSharedBufferDecodeSession`) and the Native
  CUDA path (`NativeBatchedDecodeSession`) advance multiple sequences in one model call.
- **Sequential forward passes interleaved across slots**: non-CUDA Native paths (CPU, Drift Metal,
  and hybrid GDN/Conv/PLE/QSA) use `NativeSlotBatchedDecodeSession` to drive concurrent sequences.
  In `step_select`, it switches state slot by slot and calls `decode_next_logits(&[token], ...)`
  separately for each. Chunked prefill and slot interleaving let short requests advance alongside
  active decode sequences.

`crates/nxrt-engine/src/native_decode/slot_batch.rs` defines the zero-copy core of multi-slot switching:

- **Separate physical state per slot (`NativeSlotState`)**: each concurrent slot owns a separate
  `NativePastMap` (covering the KV cache and recurrent or compressed GDN/Conv/PLE/QSA state),
  `current_len`, and `kv_dirty_rows`.
- **`O(1)` pointer swaps and an unwind-safe guard (`with_slot_state`)**: to switch the active slot,
  `std::mem::swap` exchanges `past`, `current_len`, and `kv_dirty_rows` without copying tensors
  or reimporting Metal UMA shared buffers. The embedded `SlotSwapGuard` unconditionally swaps the
  state back in `Drop`. If a forward pass panics and unwinds, the guard immediately deactivates the
  damaged slot and resets the shared decoder so it does not leave partially updated state behind.
- **When multiple slots are allowed**: if a request asks for multiple CPU slots and every model
  state port supports independent updates, the runtime gives each slot its own state instead of
  using the optional session-level in-place KV buffers. It still exposes only one slot if it needs
  session-level in-place state, device-resident state, request-specific conditioning inputs, or
  cannot verify that node state can be isolated.
- **Tiered prefix cache integration**: `assign_row` only initializes an empty slot. On a subsequent
  chunked prefill step, before the `DecodeRepayPacer` debt check, the manager tries to restore a
  prefix from `TieredPrefixStore` for eligible zero-length rows that are not marked `cold_start`.
  This requires a configured store, a prompt longer than one block, and decoder support. Restore
  I/O does not count toward the prefill debt budget. If importing a block fails, the manager logs a
  warning and falls back to ordinary chunked prefill (see [[memory/Tiered KV Prefix Cache]]).

## 4. Adaptive chunked prefill and the decode-repay pacer (`DecodeRepayPacer`)

When a long prompt arrives mid-batch, running its entire prefill at once can cause a large
inter-token latency (ITL) spike for other sequences that are already decoding. On batch sessions
that support `prefill_row_chunk`, `ContinuousBatchManager` and `DecodeRepayPacer` schedule prefill
and decode together for admitted rows:

1. **Shortest remaining prefill first (SJF) among admitted rows**: row admission is FIFO, but once
   requests occupy physical slots, each step selects the prefill row with the smallest
   `context_len - row_len` among those with more than one prompt token left. Short prompts can
   reach active decode quickly without being stuck behind long-context prompts.
2. **Smaller chunks when more rows can advance in this `step_select`**: `decode_rows.len()`
   counts rows already generating and rows with just one prompt token left. The cap on chunk width
   steps down with the count; the actual chunk length is bounded by `context_len`:
   - `0` decode-ready rows: cap `512` (`CHUNK_NO_DECODERS`);
   - `1..=2` decode-ready rows: cap `256` (`CHUNK_LIGHT_DECODE`);
   - `3+` decode-ready rows: cap `128` (`CHUNK_HEAVY_DECODE`).
   When `end == context_len` (the last chunk), the manager sets `want_logits = true` to produce the
   row's first logits for sampling directly.
3. **Accounting for debt and repaying it through decode**:
   - Each prefill chunk adds its measured duration multiplied by `DEBT_RATIO = 0.25` to
     `prefill_debt_ms`, capped at `MAX_PREFILL_DEBT_MS = 80.0 ms` so a single large chunk cannot
     starve later prefill indefinitely.
   - Each round of `step_select` subtracts its elapsed time directly from `prefill_debt_ms`,
     down to a minimum of `0.0`.
   - `can_prefill` allows the next prefill chunk only when `decode_rows.len() == 0` or
     `prefill_debt_ms <= 0.0`.

For single-sequence chunked prefill and query-axis padding, see [[performance/Chunked Prefill]].

## 5. Standalone scheduling and symbolic admission in component pipelines (`nxrt-scheduler`)

`ContinuousBatchManager` itself admits requests into physical rows in FIFO order.
`crates/nxrt-scheduler` provides two general primitives for the standalone scheduler and
multi-component pipelines that are independent of specific tensor axis numbers:

- **Fair sharing across priorities (`policy.rs::FairSharePolicy`)**: selected by the standalone
  `Scheduler` in fair-share mode, this uses deficit-weighted round-robin across three priority
  classes, `(Low, Normal, High)`. All weights must be nonzero to guarantee that no class
  starves. An idle class neither accumulates nor retains deficit credits, so it cannot hoard
  credit for a burst after becoming active again.
- **Materialized batch admission by shape symbol (`batch_admission.rs`)**: the component pipeline
  batching path (`pipeline/batching.rs`) calls this primitive. Instead of hardcoding axis numbers,
  `BatchPolicy` declares the aggregation for each shape symbol (`BatchDimensionAggregation::Sum`
  for packed or request-count axes, `Maximum` for padded or invariant axes), the dimensions that must
  match (`uniform_dimensions`), and a limit on the product of the materialized dimensions
  (`MaterializedBudget`, which thus counts padding). `group_batch_contributions` greedily splits
  requests into the largest valid contiguous groups **without reordering them**. If one request
  exceeds the budget on its own, it returns `BatchAdmissionError::BudgetExceeded` immediately.

## 6. Per-row transaction baselines and fault isolation

In continuous batching, each sequence has its own transaction baseline (see
[[architecture/Turn Transaction Lifecycle]]):

- Before a turn, `ContinuousBatchRowBaseline::capture` captures the row's context, generated
  tokens and text, step count, prefix-cache hit length, logprobs, and `SamplingRng`. It rejects
  custom samplers that lack a snapshot/restore contract. It also saves the backend row snapshot
  `BatchedRowSnapshot` and the workflow's emit baseline `output_baseline`.
- **Single-row isolation**: if a row is canceled or a row-local token-processing error occurs
  and state restoration and slot release succeed, only that row's state, backend snapshot, and
  declarative emit cursor are rolled back. The manager emits `ContinuousBatchEvent::Aborted`
  without affecting the other healthy rows in the batch.
- **Step or cleanup failures**: if `decode_next_pending_rows` (which includes a decode forward pass
  or a single row's `prefill_row_chunk`) returns a backend error, `run_batch_node` aborts all
  `advancing_rows` captured for that step, even if the backend has not touched some of them yet.
  If snapshot restoration or release itself fails during `abort_detached_row`, or if the workflow
  publish phase fails, the error propagates directly to the caller.

## Formal sources

- [`batched.rs`](../../crates/nxrt-engine/src/batched.rs)
- [`native_decode/slot_batch.rs`](../../crates/nxrt-engine/src/native_decode/slot_batch.rs)
- [`nxrt-scheduler/src/lib.rs`](../../crates/nxrt-scheduler/src/lib.rs)
- [`nxrt-scheduler/src/policy.rs`](../../crates/nxrt-scheduler/src/policy.rs)
- [`nxrt-scheduler/src/batch_admission.rs`](../../crates/nxrt-scheduler/src/batch_admission.rs)

## Related notes

- [[performance/Chunked Prefill]]
- [[performance/Performance Engineering Playbook]]
- [[performance/Speculative Decoding and MTP]]
- [[architecture/Turn Transaction Lifecycle]]
- [[memory/Tiered KV Prefix Cache]]
