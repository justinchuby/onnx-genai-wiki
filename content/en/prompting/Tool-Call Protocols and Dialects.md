---
title: Tool-Call Protocols and Dialects
aliases:
  - Tool Calling
  - Tool Protocols
  - 工具调用协议与方言
tags:
  - prompting
  - tool-calling
  - metadata
  - server
  - gguf
status: maintained
lang: en
created: 2026-12-16
updated: 2026-12-16
translated_from: 949d042ca0612179109a83e2f43b3cb7c72f5baf
translated_at: 2026-12-18
---

# Tool-Call Protocols and Dialects

> [!summary] Question answered
> How does `nxrt` use versioned metadata extensions to support 13 tool-call wire protocols and keep
> streaming output, constrained decoding, and multi-turn history consistent, without guessing from
> model family names or trying multiple parsers as fallbacks?

## 1. Select the exact protocol without trial and error

Open models are trained with very different text envelopes for tool calls: JSON in tags, XML
argument tags, channel frames, Python expressions, and more. If a server tries multiple regexes
or parsers after decoding, ordinary answer text that happens to contain an example can be
misclassified as a tool call. A genuinely malformed envelope can also be swallowed by the next
parser, leading to silent data loss or making the problem hard to diagnose.

`nxrt` models tool-call protocols as a **versioned, transport-independent metadata contract**
(`crates/nxrt-metadata/src/tool_protocol.rs` and `extensions.rs`):

```mermaid
flowchart LR
    PKG["Model package package.tool_protocol<br/>or GGUF chat_template detection"]
    PKG -->|"Exact identity@version"| PROTO["ToolProtocol enum (13 variants)<br/>One parser, no fallback"]
    PROTO --> REQ["Server request rendering and grammar selection<br/>nxrt-server/src/tool_protocol.rs"]
    PROTO --> STREAM["Incremental stream classification in the engine<br/>ToolParseOutcome + content_prefix_before_envelope"]
    PROTO --> HIST["Multi-turn history: replay tool_calls<br/>Object view vs JSON string"]
```

- **Explicit declarations take precedence**: a standard model package declares a single
  `(identity, version)` in `package.tool_protocol` in `metadata.json`. All versions are registered
  under `ExtensionSurface::ToolProtocol` and belong to `FallbackClass::SemanticRequired`. The
  runtime selects exactly one parser before reading any generated text.
- **Infer the protocol from a self-contained GGUF template**: for a bare `.gguf` model with no
  external `metadata.json`, `prepared_import.rs` reads both `tokenizer.chat_template` and
  `tokenizer.chat_template.tool_use`, attaching the tool-specific template with
  `ChatTemplate::with_tool_source`. When `tokenizer.chat_template.tool_use` is present,
  `ToolProtocol::from_chat_template_source()` examines **only that tool template** and does not
  fall back to the base template if nothing matches. It checks the base `tokenizer.chat_template`
  only if there is no `tool_use` template.

## 2. The 13 registered `ToolProtocol` variants and their wire formats

| Enum variant | Extension declaration (`identity@version`) | Typical wire envelope | Allows surrounding text (`surrounding_content_parts`) |
|---|---|---|---|
| `TaggedJsonV1` | `tagged-json@v1` | `<tool_call>{"name":...,"arguments":{...}}</tool_call>` | No (tool-only envelope) |
| `TaggedFunctionXmlV1` | `tagged-function-xml@v1` | `<tool_call><function=fn><parameter=k>v</parameter></function></tool_call>` | Yes |
| `SeedFunctionXmlV1` | `seed-function-xml@v1` | `<seed:tool_call><function=fn>...</function></seed:tool_call>` | Yes |
| `GlmArgXmlV1` | `glm-arg-xml@v1` | `<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` | Yes |
| `Gemma4CallV1` | `gemma4-call@v1` | `<\|tool_call>call:fn{k:<\|"\|>v<\|"\|>}<tool_call\|>` | Yes |
| `HarmonyCallV1` | `harmony-call@v1` | `<\|channel\|>commentary to=functions.fn ... <\|message\|>{...}<\|call\|>` | Yes |
| `MistralToolCallsV1` | `mistral-tool-calls@v1` | `[TOOL_CALLS][{...}]` or, for Mistral 3/4, `[TOOL_CALLS]fn[ARGS]{...}` | Yes |
| `DeepSeekToolCallsV1` | `deepseek-tool-calls@v1` | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>...<｜tool▁call▁end｜><｜tool▁calls▁end｜>` (also supports the single-call form) | Yes |
| `GraniteToolCallV1` | `granite-tool-call@v1` | `<\|tool_call\|>[{...}]` or `<\|tool_call\|>{...}` | Yes |
| `PythonicCallV1` | `pythonic-call@v1` | `<\|tool_call_start\|>[fn(k="v")]<\|tool_call_end\|>`, `<\|python_tag\|>...`, or `[fn(...)]` | Yes |
| `AtemXmlV1` | `atem-xml@v1` | `<atem:invoke ...><atem:parameter ...>...</atem:parameter></atem:invoke>` | No |
| `FunctionKeyJsonV1` | `function-key-json@v1` | `<\|tools_prefix\|>[{"fn":{...}}]` (optional `<\|tools_suffix\|>`; rejects bare JSON and non-array roots) | Yes |
| `ChannelXmlV1` | `channel-xml@v1` | `<\|channel_start\|>tools<\|content\|><toolcalls>...</toolcalls>` (requires an explicit `ChannelXmlCursor`) | Consumed by channel through `ChannelXmlCursor` |

> [!important] Contract for preserving special tokens (`syntax_markers`)
> Each protocol lists the delimiters that must survive tokenizer decoding in
> `ToolProtocol::syntax_markers()`, such as `<|tool_call>`, `<|call|>`, `[TOOL_CALLS]`, and
> `<｜tool▁call▁begin｜>`. If `skip_special_tokens` strips these markers during `decode`, the parser
> will never recognize the envelope.

## 3. Template detection order and disambiguation

Several model families share the `<tool_call>...</tool_call>` outer tag.
`ToolProtocol::from_chat_template_source()` therefore checks **more specific structures before
generic prefixes** and requires paired or accompanying markers. `AtemXmlV1` and
`FunctionKeyJsonV1` are only enabled through an explicit `package.tool_protocol` declaration and
are not autodetected from templates:

1. Match the named, specialized protocols first, in order: `ChannelXmlV1`
   (`<|channel_start|>tools<|content|>` and `<toolcalls>`), `Gemma4CallV1` (`<|tool_call>call:`
   and `<tool_call|>`), `HarmonyCallV1` (`<|call|>` and either `to=functions.` or both
   `<|channel|>` and `<|message|>`), then `SeedFunctionXmlV1` (all of `<seed:tool_call>`,
   `</seed:tool_call>`, `<function=`, and `</function>`).
2. Then distinguish the three formats sharing `<tool_call>` and `</tool_call>`. If `<function=`,
   `</function>`, `<parameter=`, and `</parameter>` all appear, select `TaggedFunctionXmlV1`.
   If `<arg_key>`, `</arg_key>`, `<arg_value>`, and `</arg_value>` all appear, select `GlmArgXmlV1`
   (so GLM-4.5/4.6/4.7 is not mistaken for JSON). Only the remaining templates with both
   `<tool_call>` and `</tool_call>` are classified as `TaggedJsonV1`.
3. Finally, check the remaining independent triggers in order: `DeepSeekToolCallsV1` (both
   `<｜tool▁call▁begin｜>` and `<｜tool▁call▁end｜>`), `MistralToolCallsV1` (`[TOOL_CALLS]`),
   `GraniteToolCallV1` (`<|tool_call|>`), then `PythonicCallV1` (both `<|tool_call_start|>`
   and `<|tool_call_end|>`, both `<|tool_list_start|>` and `<|tool_response_start|>`,
   `<|python_tag|>`, or template concatenation using `tool_call.name + '('` or
   `tool_call.name + "("`).

## 4. Streaming parsing, safety bounds, and malformed envelopes

### 1. Five-state incremental parsing and transport-specific delivery

`ToolProtocol::parse_with_schemas()` returns the five-state enum `ToolParseOutcome`: `NoCall`,
`Incomplete`, `CompleteSoFar(Vec<ToolCall>)`, `TerminalComplete(Vec<ToolCall>)`, and
`Malformed(String)`. Each transport publishes the incremental results at a different point:

- **Chat Completions SSE (except `ChannelXmlV1`)**: when a turn has a tool protocol enabled,
  the server buffers ordinary content within the turn and publishes it together once terminal
  parsing finishes (`completions.rs`). This preserves the order of tool calls and surrounding
  text without leaking a partial envelope.
- **Chat Completions SSE (`ChannelXmlV1`)**: a seeded `ChannelXmlCursor` passes through incremental
  output by typed channel.
- **Realtime WebSocket**: `content_prefix_before_envelope()` streams safe text that is known to
  precede the envelope, using `trailing_prefix_len` internally to hold back a trailing prefix that
  could become a trigger. For `HarmonyCallV1`, trigger scanning is strictly `header-only` and
  ignores incidental `to=functions.` in free-form `final` or `analysis` prose.

When generation ends, `parse_terminal_with_schemas()` and `output_error()` report actionable
errors for unterminated `Incomplete` or `Malformed` envelopes, including the protocol identity
and the name of the boundary involved.

### 2. Hard protocol limits

To prevent malicious or runaway output from overflowing the recursion stack or consuming
excessive memory, the standard `ToolCallStream` and protocol parsers enforce shared constant
limits at the input boundary and in nested structures. `MAX_TOOL_PAYLOAD_BYTES` counts
**all output bytes passed to the parser for the turn**, including surrounding text. The
`ChannelXmlCursor` used by Chat Completions is instead bounded by the server's configured
response buffer limit:

| Constant | Default limit | What it bounds |
|---|---:|---|
| `MAX_TOOL_PAYLOAD_BYTES` | `64 KiB` (`65,536`) | Cumulative parser input bytes in one turn for ordinary tool protocols, including surrounding text |
| `MAX_TOOL_CALLS` | `32` | Number of tool calls in a single turn |
| `MAX_TOOL_NAME_BYTES` | `256` | UTF-8 bytes in a tool name |
| `MAX_TOOL_CALL_ID_BYTES` | `256` | UTF-8 bytes in a call ID |
| `MAX_NESTING_DEPTH` | `64` | Maximum depth when parsing containers for `Gemma4CallV1` and `PythonicCallV1` |

`MistralToolCallsV1` can synthesize batch IDs so multiple calls have unique IDs.
`DeepSeekToolCallsV1` requires the outer batch closing marker (`<｜tool▁calls▁end｜>`).
`PythonicCallV1` detects streaming boundaries with awareness of quoted strings, so brackets
inside a string literal cannot close the envelope early.

## 5. Constrained decoding and replaying multi-turn history

### 1. Coordinating forced `tool_choice` with `response_format`

In `crates/nxrt-server/src/tool_protocol.rs` and `routes/completions.rs`, coordinating tool calls
with a structured-output grammar means distinguishing **what the sampler is constrained to
produce** from **whether the parser allows tool calls** (see
[[architecture/Constrained Decoding and Sampling]]):

- **`TaggedJsonV1` and `AtemXmlV1`**: when `tool_choice` requires a tool call, synthesize a
  protocol-specific Lark/JSON grammar constraint (for example, `<tool_call>\n{...}\n</tool_call>`)
  and hand it to the engine sampler to enforce.
- **`FunctionKeyJsonV1`**: if the request also has a structured `response_format` schema,
  preserve the response constraint and **disable tool calls**. It does not switch to a tool
  grammar even when `tool_choice = "required"`. It only imposes its own tool grammar when there
  is no conflicting response schema.
- **`ChannelXmlV1`**: if `tool_choice` requires a tool call, it can return
  `ToolOutputConstraint::Set(None)` to clear a conflicting sampler grammar. If the request also
  enters structured `final` channel mode, its `ChannelXmlCursor` still explicitly forbids tool
  calls at the parser layer.
- **Other protocols with non-JSON root envelopes** (`TaggedFunctionXmlV1`, `SeedFunctionXmlV1`,
  `GlmArgXmlV1`, `Gemma4CallV1`, `HarmonyCallV1`, `MistralToolCallsV1`, `DeepSeekToolCallsV1`,
  `GraniteToolCallV1`, `PythonicCallV1`): when `tool_choice` requires a tool call,
  `ToolOutputConstraint::Set(None)` clears any conflicting JSON `response_format` grammar at the
  sampler. This prevents incompatible root grammars from stalling the sampler while preserving
  staged engine parsing and argument schema validation.

### 2. Representing `function.arguments` in multi-turn history

OpenAI-compatible requests represent historical `assistant.tool_calls[].function.arguments`
as JSON strings, but Jinja templates for different models expect different `arguments` types
(`crates/nxrt-server/src/routes/completions.rs`):

- **`FunctionKeyJsonV1` and `DeepSeekToolCallsV1`**: pass the serialized JSON string directly to
  the template, matching what their native templates expect when concatenating stringified arguments.
- **All other protocols**: `template_tool_calls()` parses the arguments into a JSON object view
  that conventional Hugging Face and GGUF Jinja templates can iterate over as a dictionary.

## Formal sources

- `crates/nxrt-metadata/src/tool_protocol.rs` — `ToolProtocol` enum, limit constants, template detection, and entry points for incremental and terminal parsing
- `crates/nxrt-metadata/src/tool_protocol/{gguf_dialects,tagged_function_xml,channel_xml,function_key}.rs` — wire protocol parsers and safe-prefix handling
- `crates/nxrt-metadata/src/extensions.rs` and `docs/genai/METADATA_EXTENSION_REGISTRY.md` — the registry of 13 `ToolProtocol` extensions
- `crates/nxrt-server/src/{tool_protocol.rs,routes/completions.rs}` — request rendering, `ToolOutputConstraint` coordination, and replaying multi-turn history
- Related notes: [[prompting/Chat Templates]] · [[architecture/Constrained Decoding and Sampling]] · [[architecture/GGUF and Mobius Graph Construction]] · [[architecture/Turn Transaction Lifecycle]]
