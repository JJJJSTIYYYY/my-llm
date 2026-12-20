# 语义损失处理

`MyCodec.encode()` 返回 SDK 无关的 `ProtocolMiddleWare`。通过 `.messages`、`.tools`、
`.stream`、`.usage` 访问具体模型；`.stream` 是完整流累积后的 `MessageEvent` 列表。
公开事件的 `to_wire()` 投影可经 JSON 保存后交给 `MyCodec.decode(chunks=...)` 独立翻译；
生成接口的应用会话历史仍传具体 `.messages` 模型列表。
完整字段、方向与缓存边界见[协议定义](../design/protocol-middleware.md)。
也可显式设置 `stdio_protocol="middleware"`，直接使用 `.messages` / `.tools` 中的具体模型
作为应用历史，详见[直接输入输出指南](middleware-io.md)。

中间层仅支持文本、用户图片、工具结果图片、思维链、工具调用、函数定义和 usage。
audio、file、用户 metadata、refusal、citations、cache_control 等在源编码时静默丢弃。
`strict` 在 Chat / Responses / Anthropic 均保留。
JSON Schema 内应用属性不按这些名称删除。

如果目标无法表达已支持的值，默认抛出公开的 `SemanticLossError`。例如，Chat 无法表达
工具结果图片；Anthropic 无法把外来无有效签名的历史思维直接回放。思维不会拼入
最终回答，图片不会自动变成工具文本。错误提供 `.draft`、`.losses.items` 和 `.context`，
单项的 `.origin_value` 引用原始来源对象，不复制或遍历其中未支持的字段，并提供`$.messages[...].content[...]` 形式的 `.origin_path` 与原因。
decoder 完整翻译后统一报出本批损失，请求在发送前处理，响应在交付前处理。

配置声明不支持的字段与生成控制也由 decoder 记录损失，原因标记为不支持，沿用相同策略。
`supports_stream` 声明项目调用能力，禁用时仍抛出 `UnsupportedProviderError`；非法输入结构使用
`MessageValidationError`，无效配置或参数值使用 `ConfigurationError`。

`reasoning_enable.supports=False` 时，所有思考内容都记录为不支持的损失。
`ReasoningContent.feedback_item` 保存原生回传值，跨协议由 decoder 丢弃并记录语义损失。
`feedback_reasoning_item` 是输出 Parameter，选择回传值提取路径；`omit` 的当前限制见
[输出路径已知问题](../reviews/2026-11-29-stream-result-semantics.md#输出路径的-omit-行为保留为已知问题)。
`should_feedback_reasoning_item` 只决定回传全部历史的回传值、工具调用消息的回传值或不回传，
因回传策略排除的内容不记录损失；例如 `when_tool_calls` 会静默跳过没有工具调用的历史思考。
Chat 在回传策略启用且 assistant 含工具调用时，如果缺少思考正文，补
`reasoning_content=""`，不依赖本次生成是否开启 reasoning。
`none`、`omit` 或模型声明不支持 reasoning 时不补。Anthropic 仍要求真实原生签名，不伪造空签名。

## 选择策略

| 策略 | 行为 |
| --- | --- |
| `raise`（默认） | 抛出包含完整 draft 和本批损失的 `SemanticLossError` |
| `ignore` | 接受已完成的目标转换，放弃目标无法表达的值 |
| `hook` | 调用处理器，由应用决定如何修改或拒绝目标结果 |

创建 `MyLLM` 或 `MyCodec` 时传入 `semantic_loss_protocol`。生成实例也可二次设置：

```python
llm.set_semantic_loss_policy(semantic_loss_protocol="ignore")
llm.set_semantic_loss_policy(
    semantic_loss_protocol="hook",
    input_semantic_loss_hook=repair_input,
    output_semantic_loss_hook=repair_output,
)
```

`ignore` 不保留损失历史或输出日志；`hook` 未提供函数时使用空函数。

## 自定义 hook

hook 接收 `(draft, losses, context)`，返回值忽略。请求 hook 可以是同步或异步函数，
`MyLLM.generate()` 会直接等待它完成；离线转换及输出 hook 使用同步函数。
hook 可以原地修改、抛错、
重排内容或不做修改。生成请求的 hook 收到完整 SDK 请求；离线 convert 的消息 / 工具 hook 收到相应目标集合。
启用消息缓存时，消息翻译结果在调用 adaptor 前已经保存。hook 对请求的修改不会自动回写缓存，
即使 hook 抛错也不撤销这份翻译结果；使用者自行负责 hook 行为及所需的缓存维护。
响应 `context.stage == "result"`
时收到完整原生消息 / 列表，实时流的其他阶段收到本批原生事件列表。
中间 stdio 的结果 draft 为 `AssistantMessage`，事件 draft 为 `MessageEvent` 列表。
实时流只能基于已经收到的块作决定，不能预读未来内容。

应用 hook 调用或等待时抛出的所有异常统一包装为 `SemanticLossHookException`，
通过 `__cause__` 保留原异常，并保留本次 `.draft`、`.losses`、`.context`。
这也包括异步 hook 收到的取消；它不会作为 JSON 输出校验失败进入重试。
默认 `raise` 策略不经过应用 hook 包装，仍使用 `SemanticLossError`。
同步转换接口收到异步 hook 返回的 awaitable 时，仍抛出 `ConfigurationError`。

## Chat 预设 hook

`my_llm.prebuilt` 提供 Chat Completions 的统一入口 `chat_semantic_loss_hook`，依次调用
`reasoning_content_feedback` 与 `move_tool_images_to_user_message`；两者也可以单独导入。
实现统一位于 `my_llm.prebuilt.hooks.openai_chat`；可从该协议包导入，
也可继续使用 `my_llm.prebuilt` 的公开导出。

`reasoning_content_feedback` 在原生 `feedback_item` 无法回放时，将对应 assistant 消息的
可见 `ReasoningContent.reasoning` 按顺序拼接到 Chat `reasoning_content`。它依据 decoder
记录的目标消息位置处理，不使用源消息下标猜测位置；Responses 的拆分消息合并、工具结果
重排和缓存前缀不会把推理补到其他消息上。它不提取签名、加密内容或 redacted 数据，
没有可见文本时不制造思维链。回传策略 `none`、`when_tool_calls` 及模型能力仍由 Profile 控制。

`move_tool_images_to_user_message` 为工具结果图片计算稳定的 `image_<sha256>`，在原图片
位置写入 `[Image: image_<sha256>]`，保留前后文字和调用关联。SHA-256 的输入是图片来源
非 None 字段 `type`、`url`、`data`、`media_type` 的紧凑、键排序 JSON 的 UTF-8 编码。
URL 图片按地址计算，Base64 图片按编码数据及媒体类型计算，不下载图片或解码图片字节。
每个连续 tool 消息块的图片按消息顺序及结果内的内容顺序汇总为一条新 user 消息，
紧随整个 tool 块、位于原有下一条非 tool 消息之前。每张图片前用相同引用标注，
从而关联图片与原工具结果。多个工具回合分别插入图片消息，不拆开并行工具结果块。
相同来源的图片复用哈希引用，每次出现的图片仍保留。

| 上游目标 | 导入位置 | 图片支持 |
| --- | --- | --- |
| Chat Completions | `my_llm.prebuilt.hooks.openai_chat`（也从 `my_llm.prebuilt` 导出） | URL、Base64 |

选择与上游目标匹配的 hook，最外层仍可使用 Anthropic 或 Responses 等协议：

```python
from my_llm import MyLLM
from my_llm.prebuilt import chat_semantic_loss_hook

llm = MyLLM(
    provider=provider,  # 已配置为 openai_chat 上游。
    model=model,
    stdio_protocol="openai_responses",
    semantic_loss_protocol="hook",
    input_semantic_loss_hook=chat_semantic_loss_hook,
    enable_message_cache=True,
)
```

外部使用者必须显式导入处理器，在构造 `MyLLM` 时传给 `input_semantic_loss_hook`，
并显式选择 `semantic_loss_protocol="hook"`。预设不会自动注册或被请求链路直接调用，
默认 `raise` 策略不变。请求阶段通过 `SemanticLossContext.profile` 提供解析后的 Profile，
启用缓存时还提供 `SemanticLossContext.message_cache`；处理器不需要绑定 `MyLLM` 实例。

供应商目录的 `BaseProvider.create_llm()` 会为 Chat 实例显式设置这个组合 hook；
该工厂的固定设置见[供应商与模型预设](../reference/prebuilt.md#创建-myllm-并调用)。

处理器依据解析后的 `supports_vision` 决定是否发送图片，包含模型声明、协议默认值与
`omit` 的结果。支持时搬移可表示的图片；模型不支持图片或协议无法表示该图片时，
逐张插入 `[Unsupported Image]`。工具调用仍需启用 `supports_function_calling`。
其余语义损失视为已处理，不再抛错。
图片来源支持 Anthropic、Responses 原生字典 / SDK 对象和直接中间模型。
普通用户图片等没有工具结果目标的图片损失仍在历史末尾追加单独的图片或占位消息，
不关联到工具块。

启用 `enable_message_cache=True` 时，预设会显式同步修复后的推理、工具结果引用和新增
user 消息，并保留此前缓存的系统指令、历史及当前输入 fingerprint。下一轮增量请求
继续携带这些内容；连续重发相同批次（包括尚未消费的流）保持相同 ID，不会重复修复；
不同工具回合、不同输入协议和关闭缓存后的重复请求，对相同图片来源使用相同哈希引用。
关闭缓存时，工具图片消息也固定在所属 tool 块之后；重新提交完整历史并追加后续对话时，
已有工具图片消息的位置和内容保持一致。前缀验证见[测试方法](../testing/history-prefix.md)。

占位消息也遵循相同的缓存与重试规则。预设通过上下文中缓存批次的
`message_cache.replace(messages)` 同步完整的修复后历史；
自定义 hook 仍可用 `message_cache.extend(messages)` 仅追加消息。
`message_cache.identity` 是连续重试共享的弱引用标识，新输入批次使用新标识；
自定义 hook 须自行判断何时补写缓存，避免连续重试重复追加。
预设只用于请求阶段，不补偿离线 `convert()` 或输出阶段的损失。
普通 hook 修改仍不会自动回写缓存，必须显式调用上述缓存接口。

Chat 的相关损失项通过 `loss.target` 提供 `SemanticLossTarget`：`message_index` 为完整
目标消息列表的下标，`field` 为原生字段，`source_value` 为该字段对应的中间层消息或内容块。
这些信息仅用于关联损失和修复目标，不作为 SDK 请求字段发送；`origin_value` 和
`origin_path` 仍指向原始输入。

这些预设是显式启用的补偿行为，不会再次翻译 hook 已修改的原生 draft。
交给 transport 和输出转换的值包含这些修改；SDK 消息输入选择 SDK 返回表示时，
会在 hook 后构造 SDK 对象，因此结果与 hook 的字典 draft 不保证是同一对象。
`MessageStream.result` 重复读取返回本次同一结果对象。修改结果不影响其他调用或输入历史。

## 工具与用量

工具参数仍可从上游逐片到达，但仅在成功读取完整响应后以完整调用输出。
Chat 的并行工具调用出现在一个最终 `tool_calls` 列表；Anthropic / Responses
使用原生工具生命周期事件，每个调用携带完整参数，不发送工具参数 delta。

工具结果对象 / 数组在中间层序列化为文本。即使文本外观是 JSON，也按文本传递，避免再次猜测应用数据类型。

middleware 最终回复通过 `reply.usage`（流式为 `stream.result.usage`）提供请求独立的
`Usage`，包含 `input`、`output`、`total`、`cached`、`cache_write`、`reasoning`；未返回的字段为 `None`，
不推导未报告的 total。发布时机与失败处理见 [API 用量契约](../reference/api.md#语义损失与-usage)，
关闭的完整契约见 [`MessageStream`](../reference/api.md#messagestream)。
流事件和原生消息的用量返回行为保持现状。`get_last_usage()` 在并发下不可靠，不用于归属某条请求。
无法解析的 usage 样本返回空；非法计数、嵌套计数结构和辅助元数据不会中断有效回复。
未知计数保持未知，不补造 token 数。元数据更新失败时整次更新丢弃，不保留部分写入。

自定义协议的注册和损失报告责任见[接入协议指南](adding-protocol.md)，
请求状态、SDK 客户端和缓存的设计取舍见[架构文档](../design/architecture.md)。
