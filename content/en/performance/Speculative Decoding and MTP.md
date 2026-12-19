---
title: Speculative Decoding and MTP
aliases:
  - Speculative Decoding
  - Multi-Token Prediction
  - 推测解码与多 Token 预测
tags:
  - performance
  - speculative
  - mtp
  - dflash2
  - eagle3
  - generation
status: maintained
lang: en
created: 2026-12-15
updated: 2026-12-18
translated_from: 234411bc19254a93ffcb57315766361d0e5e3877
translated_at: 2026-12-18
---

# Speculative Decoding and MTP

> [!summary] Question answered
> When autoregressive decoding is limited by memory bandwidth, how does the engine speed up
> generation with draft proposals (draft model, n-gram, MTP, DFlash2, or EAGLE-3), batched target
> verification, adaptive draft widths, and a hot-swappable `ProposerPool` that requires no weight
> reload, while strictly preserving the target distribution?

## 1. How speculative decoding gets around the single-step bandwidth bottleneck

Single-step autoregressive decoding (`S = 1`) has to read the entire set of model weights
from device or host memory for every token it generates. This means very low arithmetic
intensity. Speculative decoding splits generation into two stages:

1. **Propose**: a cheap proposer, such as a model-independent n-gram lookup, a small sidecar, or an
   MTP head, proposes up to `k` candidate tokens at once.
2. **Verify**: the main (target) model verifies the candidates to find the longest accepted prefix.
   If generation has not reached a stopping condition, it advances one more token to correct or
   continue the sequence, then rolls back excess KV or other state precisely to the accepted
   boundary. The verification path depends on the mode:
   - **Batched verification in a single forward pass (`S = 1 + k`)**: the Native fast path, when
     eligible, verifies all candidates in one batched forward pass. It requires prefix equivalence
     and state projection.
   - **Sequential verification, one token at a time**: for standalone proposers that do not
     qualify for the single-pass fast path, the target verifies candidates one by one and never
     writes rejected hypotheses into its KV or recurrent state.

The central invariant: speculation may change throughput, but it **never writes rejected
hypotheses into persistent state or deviates from target-model semantics**. The reference
speculative path (`speculative/mod.rs`) is limited to greedy-equivalent semantics. Stochastic
verification that preserves the target distribution is enabled only for eligible Native modes
and sampling configurations. Other sampling requests do not use speculation. When a request
explicitly disables speculation (`SpeculativeMode::None`), it uses the usual single-step decode
loop without extra overhead.

## 2. Built-in speculative strategies (`SpeculativeMode`)

`SpeculativeMode` in `crates/nxrt-engine/src/config/speculative.rs` represents model-independent
strategies, external or declarative strategies, and GGUF sidecar strategies that do not require
reloading the target:

| Strategy family | `SpeculativeMode` variant | Proposal source |
|---|---|---|
| Off / resolve the default | `None` | An explicit `None` on a request disables speculation. At startup, `None` can still resolve to a configured `DraftModel` or automatically enable a declared MTP head under the package contract. |
| Standalone draft model | `DraftModel` | A separately configured smaller draft model. |
| Model-independent context lookup | `PromptLookup { ngram, max_tokens }`, `NgramSimple`, `NgramMap`, `NgramMod` | Matches recent continuations in the current context or a stateful n-gram table. The last two variants are for stateful self-speculation on the Native path. |
| External or declarative hidden-state heads | `Mtp(MtpConfig)`, `Eagle3(Eagle3Config)` | Runs an external MTP or EAGLE-3 proposer from hidden-state outputs declared by the target model. |
| Hot-swappable sidecar pool with no reload | `GgufMtp { draft_max }`, `DFlash2 { draft_max }`, `Dmtp { draft_max }`, `GgufEagle3 { draft_max }` | GGUF sidecars attached to `ProposerPool` (Qwen4 Native MTP, DFlash2 parallel block diffusion, cooperative DMTP, and GGUF EAGLE-3). |

For general branching candidates, the engine also provides tree speculation data structures and
verification primitives in `crates/nxrt-engine/src/speculative/tree.rs`: `SpecTree`,
`ancestor_attention_mask`, `relative_position_ids`, `verify_tree`, and `verify_tree_sampling`.

## 3. Hot-swapping strategies without a reload (`ProposerPool` and the HTTP control plane)

Reloading a large target model (for example, one with around 22 GB of weights) every time the
strategy changes can interrupt service for seconds or tens of seconds. `ProposerPool` in
`crates/nxrt-engine/src/speculative/pool.rs` lives alongside a single resident target engine.
The pool holds three kinds of optional sidecars (`SpeculativeSidecarKind::{Mtp, Dflash2, Eagle3}`)
and tracks acceptance in real time per strategy (`SpeculativeStrategyStats`: request count,
verification steps, proposed and accepted token counts, and `mean_accept_length`).

```mermaid
flowchart LR
    REQ[Request / POST /v1/speculative<br/>qwen4@mtp · qwen4@dflash2 · qwen4@plain] --> POOL[ProposerPool<br/>MTP · DFlash2 · EAGLE-3 sidecars]
    TRUNK[Single Resident Trunk Engine<br/>exported hidden taps: mtp_hidden_state / hidden_tap_features] --> POOL
    POOL --> VERIFY[Target Verify: S = 1 + k fast path or sequential<br/>DynamicDraftWidth rungs]
    VERIFY --> REWIND[Longest-prefix accept + KV/sidecar sync]
```

Hot attachment without a reload has two constraints:

- **The target's hidden-state taps must already be exported at startup and be compatible.**
  Where the target's capabilities allow it, `SpeculativePoolConfig::enable_hot_switch_taps` exports
  the union of hidden-state taps up front (`mtp_hidden_state`, `hidden_tap_features`, and bounded
  `verify_*` traces). If disabled, the startup export set depends on target capabilities, the
  startup sidecar, the active mode, and the verify-trace configuration. A runtime `attach`
  cannot add missing outputs to the target. For example, DFlash2 needs an exact match for the
  target layer list, EAGLE-3 requires its layers to have been exported, and DMTP requires both
  kinds of sidecar to be attached and both families of taps to be present.
- **No reload means no weight reload, not prompt KV reuse.** In Native streaming, these sidecar
  modes force a fresh prefill so that their hidden-state history stays precisely aligned with the
  target's.

`nxrt-server` provides the following HTTP controls and per-request settings
(`crates/nxrt-server/src/routes/speculative.rs`):

- **`GET /v1/speculative[?model=<id>]`** (registered by default): query the active strategy,
  loaded sidecars, modes available for hot switching, and live acceptance telemetry
  (`SpeculativePoolStatus`).
- **`POST /v1/speculative`** (requires an enabled admin or model-management endpoint): query
  status (`action="status"`), switch the default strategy (`action="switch"`), hot-attach a GGUF
  sidecar (`action="attach"`), or unload a sidecar (`action="detach"`), all without reloading the
  target weights.
- **Per-request overrides and `@<alias>` model suffixes**: the request body can include
  `"speculative": {"type": "...", "draft_max": N}`. With `--speculative-aliases` enabled on the
  server, the `model` field can also use suffix aliases such as `qwen4@plain`, `qwen4@mtp`,
  `qwen4@dflash2`, `qwen4@dmtp`, `qwen4@eagle3`, `qwen4@ngram`, and `qwen4@lookup`. The parser
  constrains `draft_max` to `1..=11` for `mtp`, `dflash2`, and `eagle3`, and `2..=11` for
  cooperative `dmtp`.

## 4. How two representative Native GGUF sidecars work

### 1. Native GGUF MTP sidecar

GGUF MTP loads the companion sidecar on the same execution device as the target. The sidecar
proposes candidates from the target's hidden states, and the target verifies them. For the Qwen4
sidecar, the key is to draft with the correct hidden states for committed positions:

- **Prefill**: feed positions `0..n-1` as `(prompt, [0, H_0, ..., H_{n-2}])` and retain
  `pending_h = H_{n-1}`.
- **Draft (merge the refresh into step 0, then `k - 1` single-step continuations)**: in draft
  **step 0**, merge the exact target hidden-state refresh rows queued by the previous `accept()`
  (`pending_refresh_tokens` and `pending_refresh_hidden`) with the current `anchor` in one
  `(m + 1)`-token forward pass. Compute logits only for the last row to produce the first
  candidate, `draft[0]`. Then run `k - 1` single-step forward passes to extend the candidate chain.
  If there is non-KV recurrent state (such as `pooled` and `tail` in sparse QSA with `ctx > 8192`),
  capture a `RecurrentStateSnapshot` after exact step 0 and before the speculative continuation.
- **Accept and roll back**: after accepting, update `pending_h` and queue the accepted candidates'
  exact target hidden states for the next step-0 refresh. Dense fixed QSA rolls MTP KV back in
  place to `base_pos + 1`. The sparse recurrent-state path restores the `RecurrentStateSnapshot`
  instead of just truncating KV in place.

### 2. DFlash2 parallel block diffusion and cooperative DMTP

`DFlash2Runner` compiles two stateless `InferenceSession` instances from a GGUF sidecar. When
the sidecar does not supply the corresponding weights, it can share the target's
`token_embd.weight` and `output.weight` without copying. It can also use the sidecar's own weights:

- **`inject_session`**: projects the target's committed `hidden_tap_features` and injects them into
  a fixed-capacity SWA ring KV buffer preallocated for the number of layers in the sidecar metadata
  (typically 5). The hard limit `MAX_DFLASH2_KV_RING_BYTES = 512 MiB` prevents malformed GGUF
  `sliding_window` metadata from triggering OOM.
- **`draft_session`**: the sidecar fixes the block width `B`, and the valid context length is
  bucketed within the `swa` limit. The session produces a full block of candidates in parallel and
  filters them on-device using the `TopK` width from sidecar metadata (typically `TopK(16)`). It
  sends a small tensor back to the CPU, which uses a zero-copy, mmap-backed `SelectorTable`
  to perform a greedy bilinear lattice walk.
- **Cooperative DMTP (`SpeculativeMode::Dmtp`)**: MTP produces the first draft token. Its residual
  is discarded, and the token becomes the predecessor seed for the DFlash2 CPU selector
  (token-seeded selection). The DFlash2 graph's own noise input stays `[anchor, MASK, ...]`, and
  committed target features are still written into ring KV through `inject_session`.

## 5. Adaptive draft width and discrete rungs (`DynamicDraftWidth`)

A large fixed `k` has a low acceptance rate in high-entropy open-ended chat and increases expert
scatter overhead in the `S = 1 + k` verification batch on MoE models. A small fixed `k` leaves
performance on the table during highly predictable passages such as code completion or mathematical
derivations.

`DynamicDraftWidth` in `crates/nxrt-engine/src/native_speculative/dynamic_k.rs` limits verification
widths to a finite set of **discrete rungs**, reducing cold-shape recompilation on Metal and plugin
backends:

- **Discrete rungs and snapping**: for any `max_k`, sort and deduplicate
  `[1, min(3, max_k), max_k]`. For example, `max_k = 7` gives `[1, 3, 7]`, starting at
  `min(3, max_k)`. Startup warmup via `warmup_verify_widths` uses the same rung definition as
  runtime selection (a failed warmup probe logs a warning). At runtime, shrinking near the
  `max_new_tokens` budget limit also snaps down to a configured rung. A request specifying a
  `draft_max` different from the startup configuration can still encounter an unwarmed rung.
- **Promotion, demotion, and cooldown (EMA + streak)**: an exponential moving average starting
  at `0.65` tracks acceptance (`ema = 0.7 * ema + 0.3 * rate`):
  - All accepted (`accepted == proposed`): clear the zero-acceptance streak and cooldown,
    and immediately move up one rung.
  - None accepted (`accepted == 0`): `zero_streak` accumulates across rungs. Move down one rung
    if above the lowest. If already at `k = 1`, cooldown is allowed (`allow_cooldown`), and
    `zero_streak >= 3`, enter a two-step `k = 0` cooldown. This runs ordinary `S = 1` decoding
    and keeps the sidecar synchronized before probing again from `k = 1`.
  - Partial acceptance: reset `zero_streak`, move down one rung when `ema < 0.35`, and move up
    one rung when `ema > 0.75`.
- **Deterministic ablation and phase profiling**: set `ONNX_GENAI_SPEC_DYNAMIC_K=0` (or `false`)
  to fix the draft width at `max_k` for a fixed-width benchmark comparison. With no remaining
  budget (`hard_cap == 0`), it returns `0` and skips drafting; for `0 < hard_cap < max_k` it
  falls back to `1`. Setting `ONNX_GENAI_PROFILE_SPEC_PHASES` (its presence is enough) prints
  timings for the `base / propose / verify / commit` phases to stderr at the end of the Native
  full-generation driver, not on the streaming cursor path.

## 6. State rollback and transaction commit boundaries

- **Rejections do not contaminate the target**: the default token-by-token path never writes
  rejected hypotheses into the target's KV, recurrent, or semantic state. Batched verification
  requires an explicit declaration of prefix equivalence and participants that can project the
  accepted prefix.
- **Transaction sealing for stateful self-speculation**: in Native buffered generation,
  `PendingNativeBufferedGeneration::prepare_history` performs the fallible `seal_ngram` step for
  the stateful n-gram table update before physical commit. The update takes effect only after
  `PreparedNativeBufferedGeneration::complete` verifies that `NativeCommittedTurn` matches the
  physical authority for that turn (see [[architecture/Turn Transaction Lifecycle]]).

## Formal sources

- [Speculative decoding configuration for model packages](../../docs/genai/AUTHORING_GUIDE.md#5-speculative-decoding)
- [Direct bare GGUF loading and an MTP example](../../docs/BARE_GGUF_IMPORT.md)
- [Native session state management](../../docs/NATIVE_SESSION_STATE.md)

## Related notes

- [[performance/Performance Engineering Playbook]]
- [[performance/Chunked Prefill]]
- [[architecture/Turn Transaction Lifecycle]]
- [[architecture/Inference Request Lifecycle]]
