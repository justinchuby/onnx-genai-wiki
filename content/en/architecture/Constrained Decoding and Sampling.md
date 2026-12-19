---
title: Constrained Decoding and Sampling
aliases:
  - 约束解码与采样管线
  - Structured Output and Sampling
tags:
  - architecture
  - sampling
  - constrained-decoding
  - gbnf
  - llguidance
status: maintained
lang: en
created: 2026-12-16
updated: 2026-12-16
translated_from: 163b45bc86cbacc73aa69a5b3779500e540f94a7
translated_at: 2026-12-18
---

# Constrained Decoding and Sampling

> [!summary] Question answered
> How does a generation request turn raw logits into the next token through mandatory safety and grammar constraints, reorderable sampling stages, and a device-side fast path, while preserving determinism, channel projection, and bounded resource use?

In `nxrt-engine`, the path from the model's vocabulary-sized logits to the
committed `TokenId` is a layered pipeline: a **mandatory contract**, a
**configurable sampling pipeline**, and a **bounded grammar state machine**.

## 1. The two-part processor chain and its execution order

`processors.rs::build_processor_chain` divides the logit processors into a
mandatory section that cannot be bypassed and a reorderable sampling section,
with `ProcessorChain::begin_optional_stages()` marking the boundary. The order
in which processors are registered is not quite the order in which a decode step
runs. If equivalent behavior can be established, the device sampling fast path
branches off before the host logit processors. On the host path, the sparse
vocabulary mask runs on both sides of the processor chain, and the stopping,
time, and indentation observers check the output after the token is committed
and decoded:

```mermaid
flowchart LR
  L[Raw Logits] --> D{Device SampleLogits<br/>route & params admitted?}
  D -->|Yes| DS[Plugin EP SampleLogits]
  D -->|No: Host path| VM1[Defined-Token<br/>Vocab Mask]
  VM1 --> B[LogitBiasProcessor]
  B --> C[ConstraintProcessor<br/>Grammar / Channel XML]
  C --> R[Reasoning Budget<br/>Forced Closer]
  R --> SEP{begin_optional_stages}
  SEP -->|Mirostat| M[Temperature -> Mirostat]
  SEP -->|Ordered Pipeline| S[SamplerSequence<br/>Penalties / Dry / Warpers]
  S --> AP[AdaptiveP terminal?]
  M --> VM2[Post-Chain<br/>Vocab Mask]
  AP --> VM2
  VM2 --> T[Greedy / Categorical Sampler]
  DS --> COM[Commit & Decode Token]
  T --> COM
  COM --> OBS[Post-Commit Observers<br/>Time / Indent / StopSequence]
```

1. **Mandatory contract (a custom `sampler_order` cannot omit or reorder it):**
   - Sparse vocabulary mask (`logits.rs`): if the model's output vocabulary is sparse, mask undefined token IDs both before and after the processor chain.
   - `LogitBiasProcessor`: applies explicit token biases or hard bans (`LogitBias::Ban`). With `reasoning_budget` enabled, up-front validation rejects bans on any token needed for forced closure.
   - `ConstraintProcessor`: applies the grammar mask and enforces the channel protocol. If `channel_xml` response projection is enabled without an external constraint, it automatically adds a `(?s:.*)` channel state machine constraint to keep tool and channel framing valid. A raw byte-stream grammar is enforced alongside a separate protocol-framing constraint.
   - `reasoning_budget` processor: forces a closing sequence when the reasoning budget runs out.
   - Post-commit output observers (`append_output_observers`): registered when the chain is built, but checked in `decode_loop.rs` only after a token is committed and decoded. The loop checks `PredictionTimeLimit`, `IndentationLimit`, and `StopSequenceProcessor` in a fixed priority order and signals a stop through `ProcessorSignal`. Stop sequences and length limits can therefore legitimately truncate unclosed JSON; only grammar EOS requires a complete value.
2. **Optional sampling (after `begin_optional_stages()`):**
   - **Mirostat mode** (non-greedy or with a custom sampler): as in llama.cpp, it replaces the ordered list of warpers and always runs `Temperature` (when `temperature != 1.0`) before `MirostatProcessor`.
   - **Ordered pipeline (`SamplerSequence`):** supports up to 64 stages. `SamplerSequence::DEFAULT` has 10 stages, in this order:
     `Penalties` → `Dry` → `TopNSigma` → `TopK` → `TypicalP` → `TopP` → `MinP` → `TopA` → `Xtc` → `Temperature`.
   - **Greedy exception:** if a request explicitly sets `greedy = true` and has no custom sampler, the engine skips stochastic warpers such as `TopK`, `TopP`, `MinP`, and `Xtc`, but keeps `Penalties` and `Dry`, since they can change which token has the highest score. In a non-greedy pipeline, if `SamplerStage::Temperature` computes an **effective temperature** of `0` with dynamic temperature, it collapses the distribution to a point mass at its declared position.
   - If a non-greedy pipeline declares `AdaptiveP` with `target >= 0.0`, it runs as the final selector regardless of where it appears in the list.

> [!important] Hard constraints and soft sampling are separate
> A custom `samplers` order can only reorder the optional sampling stages. It **cannot** bypass the defined-token vocabulary mask, `logit_bias`, grammar constraints, the channel framing state machine, budget-forced reasoning closure, or post-commit stop sequence checks.

## 2. Two constraint paths: projected content and raw byte streams

`config/request_response.rs::GenerateConstraint` exposes eight constraint
variants. They fall into two groups based on whether response channel projection
(`response_projection`) is applied and which component owns the prefix:

- **Prefix ownership:** with `response_projection` disabled, each content constraint consumes its own `prefix`. With `response_projection` enabled, `processors.rs` explicitly rejects a nonempty constraint `prefix`: response projection itself owns and consumes the existing assistant prefill. Raw-stream constraints (`Gbnf`, `RawLark`, and `LazyJsonSchema`) do not consume assistant prefill.

| Variant | Scope and prefix semantics | Compilation and matching path | Typical use |
|---|---|---|---|
| `Json` | Projected content (text without projection); prefix rules above apply | `byte_grammar` + `response_constraint` (`llguidance`) | General JSON output |
| `JsonSchema` | Projected content; prefix rules above apply | `byte_grammar` + `response_constraint` (`llguidance`) | Structured responses (`response_format`) |
| `Regex` | Projected content; prefix rules above apply | `byte_grammar` + `response_constraint` (`llguidance`) | Regex-formatted output or a channel framing guard |
| `Lark` | Projected content (raw text without projection); prefix rules above apply | `byte_grammar` by default. With no projection and model token directives (`ModelTokenDirectives`), falls back to `LlguidanceConstraint` if the tokenizer meets the byte contract | Custom Lark grammars |
| `LarkCatalog` | Projected content; references independent `@parameter_N` JSON roots | `byte_grammar::LinkedGrammarCatalog` | Tool catalogs and enforced validation of tool arguments |
| `Gbnf` | Raw, newly generated byte stream (including channel markers and model token references); consumes no prefill | Immediate (`activation: None`): `gbnf.rs` translates to Lark → `LlguidanceConstraint`. Lazy (`activation: Some(..)`): `LazyGrammarConstraint` + `GbnfReplay` | llama.cpp-compatible GBNF |
| `RawLark` | Raw, newly generated byte stream (preserves the `%llguidance` header); consumes no prefill | Direct, token-aware `LlguidanceConstraint` | Advanced native Lark constraints |
| `LazyJsonSchema` | Raw, newly generated byte stream; unconstrained until triggered, consumes no prefill | `gbnf/lazy.rs::LazyGrammarConstraint` + `EcmaBytePattern` | Activate a JSON Schema after a tool call trigger |

### 1. Response projection and byte grammars (`byte_grammar.rs` and `response_constraint.rs`)

When a model's chat template uses reasoning or channel tags, the requested
JSON Schema applies to the **final projected content**, not to the raw token
stream with its reasoning tags and escaping wrappers:

- `GrammarByteCursor` (`byte_grammar.rs`) creates a reversible byte-level recognizer independent of model token IDs. It explicitly rejects grammars containing model token directives (`ModelTokenDirectives`) and returns `GrammarCandidate::Viable { complete }` or `Rejected { byte_offset }` with the exact offset.
- `LinkedGrammarCatalog` can check the independent root status (`GrammarRootStatus`) of each tool argument document before initializing the byte parser. `json_schema_is_satisfiable` distinguishes **semantic unsatisfiability** (`UnsatisfiableSchemaError` produces `Ok(false)`) from **syntax, capability, or resource errors** (which remain `Err` rather than silently dropping a branch).
- `response_constraint.rs` maps candidate model tokens to projected bytes through a `Codec` (`Bytes` / `Canonical` / `Contextual`):
  - For continuation searches after byte-stream `Replace` and trailing `Strip`, `FrontierLimits` imposes four explicit resource limits. The defaults are `states = 4096`, `transitions = 262,144`, `retained_bytes = clamp(output_bytes * 4, 4 KiB, 16 MiB)`, and `byte_work = 256 MiB`. Setting `GenerateOptions::admission.max_decoder_workspace_bytes` overrides `retained_bytes` and scales the other three limits by `retained_bytes.div_ceil(default_bytes).max(1)`. Exceeding a limit returns `FrontierResourceExceeded`, distinguishing resource exhaustion from grammar rejection rather than fabricating an all-`false` mask.
  - The `Contextual` path controls memory use with a separately accounted `ProcessorExternalAdmission` arena and a matcher budget.

### 2. GBNF translation and lazy triggers (`gbnf.rs`, `gbnf/lazy.rs`, `gbnf/trigger.rs`)

- `gbnf.rs` translates llama.cpp GBNF to model-token-aware `llguidance` Lark and resolves `<[token]>` and negated token references to actual vocabulary IDs. It enforces strict grammar complexity limits: nesting depth `MAX_DEPTH = 256`, repetition lower bounds and expansion complexity `MAX_REPETITION = 2000`, rules `MAX_RULES = 4096`, and items `MAX_ITEMS = 65536`. An explicit repetition upper bound greater than `2000` is treated as unbounded rather than truncating output length.
- `gbnf/lazy.rs::LazyGrammarConstraint` supports three kinds of lazy triggers:
  1. `Token(id)`: matches a token ID directly without requiring it to be in `preserved_tokens`. On a match, it replays from the triggering token and activates the constraint.
  2. `Word(word)`: if the model tokenizer encodes it as one token, that token must belong to `preserved_tokens` and acts as a single-token trigger. If the word encodes to multiple tokens, it is automatically escaped as a byte-pattern trigger.
  3. `Pattern` / `PatternFull`: `gbnf/trigger.rs::EcmaBytePattern` compiles the pattern and matches it against the byte stream. On a match it replays past bytes starting at the **first nonempty capture group** (or at the start of the full match if there are no capture groups) and enters `GbnfReplay` or `ContentConstraint`.
- `EcmaBytePattern` and `trigger_vm.rs` implement a bounded, byte-native subset of ECMAScript semantics: maximum depth 128, maximum program size 1 MiB, C-locale named collating elements, captures reset on each repetition, and backreferences to unset captures fail. Explicit budgets bound backtracking steps and state; exceeding them returns an error instead of backtracking indefinitely.

## 3. The transactional `Constraint` contract

`logits.rs::Constraint` keeps preparing a state replacement separate from
committing the selected token, in line with the
[[architecture/Turn Transaction Lifecycle]]:

1. `prepare` / `prepare_advance`: preallocate workspace or buffers for the next advance (`PreparedConstraint`) within `ProcessorAllocationScope` without modifying the current semantic state or existing capacity.
2. `allowed_next_tokens` / `apply_to_logits`: if the constraint supports direct in-place masking (`supports_direct_logit_mask() == true`), `ConstraintProcessor` sets invalid vocabulary entries to `-inf` directly, avoiding allocation of a vocabulary-sized `bool` mask each step. Parser and history synchronization failures return `Err` rather than being hidden behind a mask that blocks every token.
3. `on_selected`: for constraints with `needs_selection_feedback() == true` (such as lazy grammar activation), validate and advance state before committing the token. An error aborts the commit.

## 4. CPU sampling, the device fast path, and determinism

- **CPU sampling and determinism (`sampling.rs`):**
  - `sample_greedy` makes two branch-free passes (a horizontal maximum, then the position of its first occurrence). The compiler can auto-vectorize these scans for a vocabulary of ~150K. Ties deterministically keep the smallest `TokenId`; all-`NaN` or all-`-inf` inputs fall back to token `0`.
  - `SamplingRng::for_row` initializes `StdRng` independently from each request's seed. It deliberately ignores the physical continuous-batching slot (`_row_index`), so the same request and seed produce exactly the same random stream regardless of which slot the scheduler assigns.
- **Plugin EP device-side sampling (`native_decode/device_sampler.rs`):**
  - Device sampling is a separate path that bypasses the host processor chain. The engine's routing gate (`processors.rs`) excludes custom samplers and `top_logprobs` and verifies that the current processor chain preserves argmax or maps exactly to a sequence of device-side transformations. Then `DeviceLogitsSampler::params_admitted` checks plugin capabilities: a single `Float32` row, and either greedy sampling or `1 <= top_k <= 64 && (temperature_last || temperature == 1.0)`. This ensures TopK ordering on the original unscaled logits and tie-breaking agree with the CPU.
  - Once admitted, the engine lazily compiles a single-node `pkg.nxrt._private::SampleLogits` session for the single-row logits shape and consumes the shared logits buffer directly on the accelerator. If the contract is not met or the plugin EP does not claim the operator, it falls back to host sampling. Contiguous, aligned `Float32` is borrowed without copying; `Float16`/`BFloat16` or unaligned `Float32` is widened into an owned row buffer before categorical sampling. Non-finite logits return an error.

## Formal sources

- [`logits.rs`](../../crates/nxrt-engine/src/logits.rs)
- [`processors.rs`](../../crates/nxrt-engine/src/processors.rs)
- [`decode_loop.rs`](../../crates/nxrt-engine/src/decode_loop.rs)
- [`sampling.rs`](../../crates/nxrt-engine/src/sampling.rs)
- [`byte_grammar.rs`](../../crates/nxrt-engine/src/byte_grammar.rs)
- [`response_constraint.rs`](../../crates/nxrt-engine/src/response_constraint.rs)
- [`gbnf.rs`](../../crates/nxrt-engine/src/gbnf.rs)
- [`gbnf/lazy.rs`](../../crates/nxrt-engine/src/gbnf/lazy.rs)
- [`gbnf/trigger.rs`](../../crates/nxrt-engine/src/gbnf/trigger.rs)
- [`gbnf/trigger_vm.rs`](../../crates/nxrt-engine/src/gbnf/trigger_vm.rs)
- [`native_decode/device_sampler.rs`](../../crates/nxrt-engine/src/native_decode/device_sampler.rs)
- [`native_decode/tensor.rs`](../../crates/nxrt-engine/src/native_decode/tensor.rs)
- [`config/request_response.rs`](../../crates/nxrt-engine/src/config/request_response.rs)

## Related notes

- [[architecture/Inference Request Lifecycle]]
- [[architecture/Turn Transaction Lifecycle]]
- [[prompting/Chat Templates]]
- [[performance/Continuous Batching]]
- [[performance/Speculative Decoding and MTP]]
