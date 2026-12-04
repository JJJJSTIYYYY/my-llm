# 直接使用中间协议

应用可以直接使用从 `my_llm` 导出的具体模型收发消息。构造实例时必须显式设置
`stdio_protocol="middleware"`；中间模型不参与协议推断，也不能混入原生协议的消息和工具列表。
`model.protocol` 优先于 `provider.protocol` 选择真实上游，例如 `openai_chat`、`openai_responses` 或 `anthropic`；
Model 未设置协议时继承 Provider。

```python
from my_llm import (
    Attribute,
    Config,
    ModelProfile,
    MyLLM,
    MyCodec,
    ProviderProfile,
    TextContent,
    UserMessage,
)


async def ask():
    # 连接和认证仍按通常方式配置；例如 OpenAI SDK 使用 OPENAI_API_KEY。
    provider = ProviderProfile(protocol=Config(default_value="openai_chat"))
    model = ModelProfile(model=Attribute(default_value="your-model"))
    history = [UserMessage(role="user", content=[TextContent("你好")])]
    llm = MyLLM(provider=provider, model=model, stdio_protocol="middleware")
    reply = await llm.generate(messages=history)
    # reply 是 AssistantMessage，仍使用有序的具体内容块。
    for part in reply.content:
        if isinstance(part, TextContent):
            print(part.text)
    history.append(reply)
    return history
```

`MyLLM.generate()` 的 `messages` 接受非空的模型列表或元组，`tools` 接受 `FunctionTool` 列表或元组。
`tools=None` / `omit` 不发送工具，`tools=[]` 发送空工具列表。原生字典不能用于此入口；
来自 `MyCodec.encode()` 的值可以直接传入：

```python
middle = MyCodec().encode(
    messages=[{"role": "user", "content": "你好"}],
    input_format="openai_chat",
)
reply = await llm.generate(messages=middle.messages, tools=middle.tools)
```

传入 `ProtocolMiddleWare.messages` 和 `.tools` 属性，保留具体模型；字典索引提供的是供底层转换查看的投影。
`ProtocolMiddleWare` 容器本身不是 `messages` 参数。
返回流由调用方负责消费或关闭。

## 模型与工具回合

所有具体模型及其字段类型均从包根导出，完整字段见[API 模型参考](../reference/api.md#中间协议模型)。

| 用途 | 公开类型 |
| --- | --- |
| 历史 | `Message`、`UserMessage`、`AssistantMessage`、`InstructionMessage`、`ToolMessage` |
| 内容 | `TextContent`、`ImageContent`、`ImageSource`、`ReasoningContent`、`ToolCall` |
| 工具与类型别名 | `FunctionTool`、`MessageContent`、`ToolResult`、`JsonObject`、`JsonValue` |
| 公开生成结果 | `AssistantMessage`、`MessageEvent` |
| 转换容器与终态块 | `ProtocolMiddleWare`、`StreamBlock` |
| 源项身份 | `ItemIdentity` |
| 用量和来源 | `Usage`、`Origin` |

历史角色为 `user`、`assistant`、`system`、`developer`、`tool`。每个工具调用的结果使用一条
`ToolMessage(role="tool", ...)`，由消息的 `call_id` 关联调用，`content` 直接保存有序文本和图片列表。
`tool` 角色只用于 `ToolMessage`，不接受使用 `user` 角色的工具结果。转换到 Anthropic 时，
decoder 将工具结果映射为其原生 `user` 消息中的 `tool_result` 块。

```python
from my_llm import AssistantMessage, FunctionTool, TextContent, ToolCall, ToolMessage, UserMessage

tools = [
    FunctionTool(
        name="lookup",
        description="查询名称",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    )
]
history = [
    AssistantMessage("assistant", [ToolCall("call_1", "lookup", {"name": "示例"})]),
    ToolMessage("tool", [TextContent("查询结果")], call_id="call_1"),
    UserMessage("user", [TextContent("请继续")]),
]
```

发送非空工具声明时仍须在 Profile 中启用 `supports_function_calling`。
生成前统一修复工具关联，工具仍由应用执行：

- 调用缺少结果时补空结果；相同 ID 的调用保留首次调用，同名重复调用可补齐首次为空的参数。
- 相同 ID 的结果合并为一条结果，内容块按出现顺序追加，保留重复内容。
- 找不到此前调用的工具结果会导致所在消息整条丢弃，包括同条消息中的普通文本和其他结果。
  本条消息对工具关联的修改也会撤销。Responses 指定 `previous_response_id` 时允许引用服务端调用。
- 缺少调用 ID 时仅为已有调用分配技术标识；无 ID 的结果一律整条丢弃，不按名称或顺序推断关联。
  先丢弃无效结果，再为仍无有效结果的已有调用补空。源 Encoder 不推断结果 ID。
- 全部消息被丢弃且没有可用缓存时抛出 `MessageValidationError`，不补造 user 消息；已有缓存时复用历史。

修复不修改传入模型。启用消息缓存时仅修复当前增量批次，完整工具回合应放在同一批，
不会重新解析缓存前缀。
工具结果必须携带明确 ID。使用 middleware stdio 时保存 `ToolCall.call_id`，
再原样填入 `ToolMessage.call_id`；不会仅凭名称关联。
`ToolCall.arguments` 是完整 JSON 对象，工具结果对象/数组应先序列化为 `TextContent`，图片使用 `ImageContent`。
`generate_json` 的结构化回答使用 JSON `TextContent`，业务工具调用仍使用 `ToolCall`，
两者均放在返回的助手消息中，JSON 为最后一个内容块；成功轮原有文本和思维等内容保留，
仅移除合成输出工具调用，详见 [API 指南](../reference/api.md)。
Chat stdio 有 JSON 时，其 `content` 仅包含 JSON 字符串；Anthropic 保留块列表，JSON 位于末尾。
图片支持用户消息及工具结果；指令为文本，思维和工具调用属于 assistant。
思维的 `feedback_item` 保存原生回传值，归属由消息的 `protocol` 或流批次协议确定；跨协议时丢弃并记录语义损失。

`Message` 和所有内容块都可携带 `item=ItemIdentity(id=..., status=...)`，用于保留源输出项身份，
当前主要用于 Responses 回放。应用通常直接保存 encoder 或生成接口返回的模型，无须手动设置。
`ToolCall.call_id` / `ToolMessage.call_id` 关联工具调用与结果，和源输出项 id 的用途不同。
流事件的 `source_ref` 是源块地址，`index` 是本次返回内容的顺序。

思维模型始终使用 `ReasoningContent`：`reasoning` 为可见文本，`feedback_item` 为原生回传值，
两者都可为 `None`。Responses 保存完整 reasoning item，Anthropic 保存完整
`thinking` / `redacted_thinking` 块，应用无需自行拆分摘要、签名或密文。
`should_feedback_reasoning_item` 决定历史回传时机，输出 Parameter `feedback_reasoning_item`
决定提取路径。可见正文通过 `field="reasoning"` 实时累积；回传值在完整块或终态保留，不产生公开增量。

## 流式输出

```python
from my_llm import ToolCall

stream = await llm.generate(messages=history, stream=True)
async with stream:
    async for event in stream:
        if event.type == "delta":
            # field 为 text 或 reasoning；不会出现工具参数碎片。
            print(event.field, event.value)
        elif event.type == "tool":
            call = event.block
            assert isinstance(call, ToolCall)
            print(call.name, call.arguments)

reply = stream.result  # 完整消费后为 AssistantMessage；提前关闭时的部分结果见下方链接。
usage = reply.usage
```

提前关闭、未完成工具调用与输出语义损失处理遵循 [`MessageStream` 契约](../reference/api.md#messagestream)。

`MessageEvent` 是累积和校验后的公开事件。`MyCodec.encode(chunks=完整原生事件列表)`
和 `convert(..., target_format="middleware")` 返回同一公开事件结构。
内部 `StreamBatch` 仅连接 encoder 与状态机，不作为公开转换结果或输入。
应用消费生成流时使用下表事件。

| `type` | 有效内容 |
| --- | --- |
| `start` | 响应开始 |
| `block_start` | `index`、`source_ref`、初始 `block` |
| `delta` | `index`、`source_ref`、`field=text / reasoning`、`value` |
| `block_stop` | `index`、`source_ref`、完整文本/思维 `block` |
| `block` | `index`、`source_ref`、完整非文本块 |
| `tool` | `index`、`tool_index`、`source_ref`、完整 `ToolCall` |
| `finish` | `reason`、完整 `messages`、`output_blocks: list[StreamBlock]`、已提取上下文 `metadata` |

各事件携带来源 `protocol`，`finish.metadata` 保存 encoder 已提取的上下文，以保持原生推理反馈与项身份。
这些字段只包含中间层已支持的信息，不透传未识别原生字段。
`output_blocks` 中的 `StreamBlock` 保存终态块及源引用；应用通常只需处理增量和工具事件。
工具调用及其后续块等到上游成功 EOF 后才集中交付；失败或截断不会泄露未完成调用。
最终回复的 `usage: Usage | None` 保存本次用量，非流式从 `reply.usage` 读取，流式从
`stream.result.usage` 读取；`generate_json` 保存本次重试累计值。流事件不发布用量。
`get_last_usage()` 不论缓存是否开启都属于并发不可靠接口，详见 [API 用量契约](../reference/api.md#语义损失与-usage)。事件、结果和不同调用之间
不共享可变应用内容；`stream.result` 重复读取返回同一结果对象。

## 错误、所有权与转换边界

错误类型、配置覆盖、开放的 `extra_body`、自定义 `Parameter`、服务端历史与资源生命周期均沿用原有契约。
无效模型或工具关联抛出 `MessageValidationError`。支持内容无法被目标表达时仍按
raise / ignore / hook 处理；请求 hook 收到完整原生 SDK 请求，返回 hook 收到中间模型结果或事件列表，
原位修改生效。请求来源位置引用实际传入的中间内容模型，不修改调用者的 `Origin`。

输入在 `await llm.generate()` 的准备阶段隔离；调用者可在流消费前修改自己的历史。
应用仍负责追加完成回复。必须关闭未耗尽的流；MyLLM 实例无需关闭。
`enable_message_cache=True` 对模型列表使用相同的增量与重试规则：连续相同消息批次不重复追加，
同一实例不支持并发生成，先完成或关闭前一条流再调用下一次生成。
不同实例可以并发；详细约定见[增量消息缓存](../reference/api.md#增量消息缓存)。

`to_wire()` 和字典索引提供转换投影，会借用嵌套应用值及内部操作；它们不是深拷贝接口。
需要直接调用生成方法时传 `.messages` / `.tools` 模型属性。
`Origin` 只记录错误定位来源，不作为 payload 字段输出。
未知原生字段由 encoder 过滤。公共中间输入入口遇到未知内容类型、操作或增量字段，
以及缺少必需字段时，抛出带路径的 `MessageValidationError`；`ignore` / `hook` 不会跳过格式校验。
`encode(chunks=...)` 接受完整原生响应流，`decode(chunks=...)` 接受完整公开中间事件。
公开转换方法不会跨调用记住流片段；实时消费通过 `MyLLM.generate(stream=True)` 完成。

每次生成独立管理 SDK 客户端，响应成功结束、关闭或失败时释放；MyLLM 实例无需关闭。
中间 stdio 的内部路径及缓存取舍见[中间协议设计](../design/protocol-middleware.md)。

离线 `MyCodec.convert(..., input_format=<原生协议>, target_format="middleware")`
也可得到具体消息、工具和完整公开事件。直接调用 `decode()` 输出中间模型时，消息或工具转换须额外传入
`input_format=<原生来源>`；完整事件已经携带来源，无须重复指定。

应用展示可见思维时读取 `ReasoningContent.reasoning`；下一轮回传应保存完整模型，
保留 `feedback_item`，不要用展示文字重新组装原生推理项。
