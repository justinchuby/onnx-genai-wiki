---
title: Inference Request Lifecycle
aliases:
  - Generation Request Flow
  - Prompt to Token Flow
tags:
  - architecture
  - generation
  - lifecycle
status: maintained
lang: en
created: 2026-08-17
updated: 2026-12-18
translated_from: 5bad590ae7e80b4a1f63f73e3189e4f7f5042f24
translated_at: 2026-12-18
---

# Inference Request Lifecycle

> [!summary] Question answered
> What happens between receiving a prompt and returning generated tokens?

This is a conceptual trace. Exact functions differ by CLI/server mode, model
pipeline and selected backend.

## End-to-end flow

```mermaid
sequenceDiagram
    participant U as User / Client
    participant S as CLI / Server / Rust API
    participant E as Engine
    participant M as Metadata / Preprocess
    participant Q as Scheduler
    participant K as KV / State
    participant B as Decode Backend
    participant P as Processor / Sampler

    U->>S: prompt + options + optional media
    S->>M: validate model capabilities and preprocess
    S->>E: GenerateRequest
    E->>Q: admission request and token/byte ceiling
    Q-->>E: admitted, capped, queued, or rejected
    E->>K: create/reuse/fork sequence state
    E->>B: prefill prompt
    B-->>E: logits + updated state
    loop decode until stop
        E->>Q: choose active batch / handle pressure
        E->>B: decode next step
        B-->>E: logits + updated KV/recurrent state
        E->>P: processors, constraints, sampler
        P-->>E: next token
        E-->>S: stream token / stats
    end
    E->>K: commit, retain, rewind, or release session state
    E-->>S: result + finish reason
    S-->>U: response / SSE stream
```

## 1. Request construction

Entry points include:

- `nxrt-cli` commands and REPL;
- `nxrt-server` OpenAI-compatible routes;
- the `nxrt` Rust facade;
- Python and C bindings.

These entry points convert user input into a common engine request. The HTTP
server handles protocol fields, response formats, and session identifiers.
Model assets supply the chat template and tokenizer; the engine applies the
template and sets up tool constraints according to the model's declarations
before proceeding with generation. HTTP and local callers can therefore use the
same model configuration.

## 2. Metadata and preprocessing

The model package and inference metadata determine:

- model components and pipeline stages;
- supported modalities;
- tokenization/chat-template behavior;
- KV shape and cache declarations;
- runtime capabilities and defaults;
- structured-output and generation options.

Image/audio inputs are transformed by `nxrt-preprocess` according to the
declared contract rather than model-name conditionals.

## 3. Admission and scheduling

The engine asks the scheduler whether a request can safely run. Admission considers:

- maximum active batch size;
- prompt length and requested generation ceiling;
- KV bytes per token and available byte budget;
- request priority;
- whether a smaller generation cap still guarantees progress.

A request may be admitted, capped, queued, or rejected with an actionable capacity
error. During execution, the scheduler decides which sequences prefill, decode,
preempt, or swap back in.

> [!important] Admission is about completion feasibility
> Accepting work that cannot reach its next release/completion point can deadlock
> capacity. Waiting work should not retain scarce partial state.

## 4. Session and KV state

The engine creates, restores, forks or reuses sequence state. Depending on the
model/backend this may include:

- KV tensors or pages;
- recurrent/conv state;
- sampler/search state;
- request progress and checkpoint information;
- prefix-cache references.

`nxrt-kv` provides page/prefix/tiering mechanisms, while the engine bridges
those semantics to the concrete ORT or native decode representation.

## 5. Prefill

Prefill processes the prompt and produces the first next-token logits while
constructing persistent model state.

The execution backend may be:

- an ONNX Runtime session;
- a native nxrt session using CPU/CUDA/plugin EPs;
- a multi-component pipeline in which different models/stages run in order.

See [[execution/Execution Backends]].

## 6. Decode loop

For every generated step:

1. Build the next backend inputs: token, position, masks and state views.
2. Execute one or more graph components.
3. Update KV/recurrent state transactionally.
4. Apply logit processors such as repetition/frequency/presence penalties.
5. Apply structured constraints if configured.
6. Sample or choose the next token.
7. Check EOS, stop sequences, cancellation and context limits.
8. Stream the token and update telemetry.

Speculative decoding inserts a proposer and target verification step. Rejected
tokens require state rewind; accepted runs advance by more than one token.

## 7. Completion, transaction decisions, and retention

A generation turn can advance model state or be canceled partway through.
Before commit, work that has not been accepted can be aborted; committed state
can carry over to the next call. For example, if the client disconnects after
some output has been committed, failure to deliver the response does not roll
back the committed KV state. See [[architecture/Turn Transaction Lifecycle]] for
when commits occur during streaming and when returning a complete turn.

The finish reason may be EOS, stop sequence, length/context limit, cancellation
or error. After completion, state may be:

- retained for a persistent conversation;
- inserted into/referenced by a prefix cache;
- checkpointed or forked;
- rewound after speculation;
- released or moved to a colder tier.

## Where to debug

| Symptom | Start with |
|---|---|
| Request rejected before running | scheduler admission and memory-plan diagnostics |
| Wrong prompt/tool formatting | server routes, chat templates, metadata |
| Wrong token choices | processors, constraints, sampler and tokenizer |
| State diverges after several tokens | decode backend, KV bridge, recurrent state |
| Poor throughput | batching decisions, backend profiler, kernel/profile docs |
| Memory growth | [[memory/Memory Management for Beginners]] and memory telemetry |
| Native differs from ORT | [[execution/Execution Backends]] and parity tests |

## Related notes

- [[architecture/Multi-Model Serving and Admission]]
- [[architecture/Turn Transaction Lifecycle]]
- [[memory/Memory Management for Beginners]]

## Formal sources

- [`README.md`](../../README.md)
- [`nxrt-engine`](../../crates/nxrt-engine/src/lib.rs)
- [`nxrt-scheduler`](../../crates/nxrt-scheduler/src/lib.rs)
- [`nxrt-kv`](../../crates/nxrt-kv/src/lib.rs)
- [`docs/genai/SCHEDULING.md`](../../docs/genai/SCHEDULING.md)
- [`docs/genai/PIPELINE.md`](../../docs/genai/PIPELINE.md)
