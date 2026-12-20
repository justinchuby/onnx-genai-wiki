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
lang: zh-CN
created: 2026-12-16
updated: 2026-12-19
---

# Tool-Call Protocols and Dialects

> [!summary] 回答的问题
> 模型用什么格式发出工具调用？nxrt 如何选定协议、验证输出，并在下一轮把调用和结果交还给模型？

## 一、生成前选定工具协议

有的模型用 JSON 表达工具名和参数，有的用 XML 标签、通道标记或类似 Python 的语法。
同样一段文本在一种协议里可能是调用，在另一种协议里只是普通回答。nxrt 在生成前选定
一个版本化协议；出现不完整或不合法的调用时，由该协议报告问题。

HTTP 层读写 API 消息，`nxrt-serving` 根据已选协议准备模板、历史和输出约束。
引擎在一轮生成中使用协议解析器验证输出，然后将正文和工具调用交给接口层发布。

```mermaid
flowchart LR
    PKG["模型包声明或裸 GGUF 模板"]
    PKG -->|"identity@version"| PROTO["选定工具协议"]
    REQ["API 请求和对话历史"] --> PREP["Serving 准备模板、历史与约束"]
    PROTO --> PREP
    PROTO --> TURN["Engine 验证生成输出"]
    PREP --> TURN --> OUT["接口层发布正文和工具调用"]
```

- **模型包**：在 `package.tool_protocol` 中声明准确的 `identity` 和 `version`。
  使用运行时不支持的协议时，工具调用不能按另一种格式继续。
- **裸 GGUF**：有 `tokenizer.chat_template.tool_use` 时，只从工具专用模板识别协议，
  即使没有匹配也不改查基础模板。没有工具专用模板时，才检查 `tokenizer.chat_template`。

## 二、13 种已注册 `ToolProtocol` 与线格式总览

| 枚举变体 | 扩展声明 (`identity@version`) | 典型线格式信封 | 是否允许伴随正文 (`surrounding_content_parts`) |
|---|---|---|---|
| `TaggedJsonV1` | `tagged-json@v1` | `<tool_call>{"name":...,"arguments":{...}}</tool_call>` | 否（工具专属信封） |
| `TaggedFunctionXmlV1` | `tagged-function-xml@v1` | `<tool_call><function=fn><parameter=k>v</parameter></function></tool_call>` | 是 |
| `SeedFunctionXmlV1` | `seed-function-xml@v1` | `<seed:tool_call><function=fn>...</function></seed:tool_call>` | 是 |
| `GlmArgXmlV1` | `glm-arg-xml@v1` | `<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` | 是 |
| `Gemma4CallV1` | `gemma4-call@v1` | `<\|tool_call>call:fn{k:<\|"\|>v<\|"\|>}<tool_call\|>` | 是 |
| `HarmonyCallV1` | `harmony-call@v1` | `<\|channel\|>commentary to=functions.fn ... <\|message\|>{...}<\|call\|>` | 是 |
| `MistralToolCallsV1` | `mistral-tool-calls@v1` | `[TOOL_CALLS][{...}]` 或 Mistral 3/4 `[TOOL_CALLS]fn[ARGS]{...}` | 是 |
| `DeepSeekToolCallsV1` | `deepseek-tool-calls@v1` | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>...<｜tool▁call▁end｜><｜tool▁calls▁end｜>`（亦支持单调用形式） | 是 |
| `GraniteToolCallV1` | `granite-tool-call@v1` | `<\|tool_call\|>[{...}]` 或 `<\|tool_call\|>{...}` | 是 |
| `PythonicCallV1` | `pythonic-call@v1` | `<\|tool_call_start\|>[fn(k="v")]<\|tool_call_end\|>`、`<\|python_tag\|>...` 或 `[fn(...)]` | 是 |
| `AtemXmlV1` | `atem-xml@v1` | `<atem:invoke ...><atem:parameter ...>...</atem:parameter></atem:invoke>` | 否 |
| `FunctionKeyJsonV1` | `function-key-json@v1` | `<\|tools_prefix\|>[{"fn":{...}}]`（可选尾标 `<\|tools_suffix\|>`，裸 JSON 与非数组顶层对象均拒绝） | 是 |
| `ChannelXmlV1` | `channel-xml@v1` | `<\|channel_start\|>tools<\|content\|><toolcalls>...</toolcalls>`（需显式 `ChannelXmlCursor`） | 经 `ChannelXmlCursor` 分通道消费 |

> [!important] 特殊 token 保留契约 (`syntax_markers`)
> 每种协议都通过 `ToolProtocol::syntax_markers()` 显式列出必须穿透分词器解码的分隔符（如 `<|tool_call>`、`<|call|>`、`[TOOL_CALLS]`、`<｜tool▁call▁begin｜>`）。这些标记若在 `decode` 阶段被 `skip_special_tokens` 剥离，解析器将永远无法识别信封。

## 三、模板自动探测顺序与消歧逻辑

多个模型家族共用 `<tool_call>...</tool_call>` 外层标签，因此 `ToolProtocol::from_chat_template_source()` 的判定顺序是**结构特化优先于通用前缀**，并要求成对或伴随标记同时出现（其中 `AtemXmlV1` 与 `FunctionKeyJsonV1` 仅通过显式 `package.tool_protocol` 声明启用，不参与模板自动探测）：

1. 先匹配具名专用协议：`ChannelXmlV1`（`<|channel_start|>tools<|content|>` 且 `<toolcalls>`）→ `Gemma4CallV1`（`<|tool_call>call:` 且 `<tool_call|>`）→ `HarmonyCallV1`（`<|call|>` 且（`to=functions.` 或 `<|channel|>`+`<|message|>`））→ `SeedFunctionXmlV1`（`<seed:tool_call>`、`</seed:tool_call>`、`<function=` 与 `</function>` 齐备）。
2. 再细分共用 `<tool_call>`/`</tool_call>` 标签的三类格式：同时含 `<function=`、`</function>`、`<parameter=` 与 `</parameter>` 时判定为 `TaggedFunctionXmlV1`；同时含 `<arg_key>`、`</arg_key>`、`<arg_value>` 与 `</arg_value>` 时判定为 `GlmArgXmlV1`（避免把 GLM-4.5/4.6/4.7 误判为 JSON）；其余同时含 `<tool_call>` 与 `</tool_call>` 的才落入 `TaggedJsonV1`。
3. 最后匹配其余独立触发标记：`DeepSeekToolCallsV1`（同时含 `<｜tool▁call▁begin｜>` 与 `<｜tool▁call▁end｜>`）→ `MistralToolCallsV1`（`[TOOL_CALLS]`）→ `GraniteToolCallV1`（`<|tool_call|>`）→ `PythonicCallV1`（`<|tool_call_start|>`+`<|tool_call_end|>`、`<|tool_list_start|>`+`<|tool_response_start|>`、`<|python_tag|>`，或 `tool_call.name + '('` / `tool_call.name + "("` 拼接模板特征）。

## 四、流式解析、安全有界限与畸形隔离

### 1. 五态增量机与分传输层发布策略

`ToolProtocol::parse_with_schemas()` 返回五态枚举 `ToolParseOutcome`：`NoCall`、`Incomplete`、`CompleteSoFar(Vec<ToolCall>)`、`TerminalComplete(Vec<ToolCall>)` 与 `Malformed(String)`。增量分类结果在不同传输层有不同的发布时机：

- **Chat Completions SSE（非 `ChannelXmlV1`）**：在启用工具协议的轮次中，服务端于回合内缓冲普通正文并在终态解析完成后统一发布（`completions.rs`），确保工具调用与伴随正文顺序一致且不泄露半截信封。
- **Chat Completions SSE（`ChannelXmlV1`）**：通过带种子的 `ChannelXmlCursor` 按类型化通道增量透传。
- **Realtime WebSocket**：通过 `content_prefix_before_envelope()`（内部借助 `trailing_prefix_len` 扣留可能构成触发器的尾部前缀）增量透传确定位于信封之前的安全正文；对于 `HarmonyCallV1`，触发器扫描严格限定在消息头（`header-only`），忽略 `final`/`analysis` 自由散文中偶然出现的 `to=functions.` 文本。

生成结束时，再经 `parse_terminal_with_schemas()` 与 `output_error()` 对未闭合的 `Incomplete` 或 `Malformed` 信封给出带协议身份和边界名的可操作错误。

### 2. 协议级硬性边界

为防止恶意或失控输出造成递归栈溢出或内存膨胀，常规 `ToolCallStream` 与协议解析器在入口和嵌套结构处强制执行统一常数上限（注意 `MAX_TOOL_PAYLOAD_BYTES` 统计的是传入解析器的**整轮累计输出字节数**，包含伴随正文；而 Chat Completions 使用的 `ChannelXmlCursor` 则受服务端配置的响应缓冲上限约束）：

| 常数 | 默认上限 | 保护目标 |
|---|---:|---|
| `MAX_TOOL_PAYLOAD_BYTES` | `64 KiB` (`65,536`) | 常规工具协议单轮累计解析输入字节长度（含伴随正文） |
| `MAX_TOOL_CALLS` | `32` | 单轮工具调用序列的调用条数 |
| `MAX_TOOL_NAME_BYTES` | `256` | 工具名 UTF-8 字节数 |
| `MAX_TOOL_CALL_ID_BYTES` | `256` | 调用 ID UTF-8 字节数 |
| `MAX_NESTING_DEPTH` | `64` | `Gemma4CallV1` 与 `PythonicCallV1` 容器解析最大嵌套深度 |

此外，`MistralToolCallsV1` 支持批量 ID 合成以保证多调用唯一性；`DeepSeekToolCallsV1` 强制校验外层 batch 闭合标记（`<｜tool▁calls▁end｜>`）；`PythonicCallV1` 采用引号感知的流式边界识别，避免字符串字面量内的括号提前闭合。

## 五、约束解码交互与多轮历史回喂

### 1. 强制 `tool_choice` 与 `response_format` 的协调

`nxrt-serving` 根据 `tool_choice`、`response_format` 和协议准备请求。
采样器约束决定生成时能选哪些 token；引擎里的解析器仍要判断产生的工具调用是否合法。
参见 [[architecture/Constrained Decoding and Sampling]]：

- **`TaggedJsonV1` 与 `AtemXmlV1`**：当 `tool_choice` 强制指定工具调用时，动态合成协议对应的 Lark/JSON 语法约束（如 `<tool_call>\n{...}\n</tool_call>`）交由引擎采样器强制执行。
- **`FunctionKeyJsonV1`**：当请求同时携带结构化 `response_format` schema 时，优先保留该响应约束并**禁用工具调用**（即使 `tool_choice = "required"` 也不切换为工具语法）；未带冲突响应 schema 时才施加自身的工具语法约束。
- **`ChannelXmlV1`**：当 `tool_choice` 强制工具调用时可返回 `ToolOutputConstraint::Set(None)` 清除采样器侧冲突语法，但若请求同时进入结构化 `final` 通道模式，其 `ChannelXmlCursor` 在解析器层仍显式禁止工具调用。
- **其余非 JSON 根信封协议**（`TaggedFunctionXmlV1`、`SeedFunctionXmlV1`、`GlmArgXmlV1`、`Gemma4CallV1`、`HarmonyCallV1`、`MistralToolCallsV1`、`DeepSeekToolCallsV1`、`GraniteToolCallV1`、`PythonicCallV1`）：当 `tool_choice` 强制要求工具调用时，返回 `ToolOutputConstraint::Set(None)` 清除可能冲突的 JSON `response_format` 采样器语法，防止采样器被互不相容的根语法锁死，同时保留引擎阶段化解析与参数 Schema 校验。

### 2. 多轮对话历史中的 `function.arguments` 表示

OpenAI 兼容请求把历史 `assistant.tool_calls[].function.arguments` 作为 JSON 字符串传入。
共用的提示准备逻辑会按协议把它交给模板：

- **`FunctionKeyJsonV1` 与 `DeepSeekToolCallsV1`**：直接保留序列化后的 JSON 字符串形式传入模板，匹配其原生模板对字符串化参数的拼接假设；
- **其余协议**：能解码为 JSON 对象的参数转成对象，便于模板按键遍历；其他值不强行转换。

## 形式化来源

- [元数据扩展注册表](../../docs/genai/METADATA_EXTENSION_REGISTRY.md) — 协议名和版本
- [版本化工具调用协议](../../docs/genai/INFERENCE_METADATA_DECISIONS.md#151-versioned-tool-call-protocol) — 模型如何声明协议以及运行时如何使用它
- [Rust 服务 API](../../docs/RUST_SERVING.md) — 请求准备、引擎执行与传输层的分工
- 相关笔记：[[prompting/Chat Templates]] · [[architecture/Constrained Decoding and Sampling]] · [[architecture/GGUF and Mobius Graph Construction]] · [[architecture/Turn Transaction Lifecycle]]
