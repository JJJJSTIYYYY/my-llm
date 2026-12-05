# 流状态与块身份

协议来源快照复核于 2026-10-17，公开流契约于 2026-11-22 更新。下述设计对应当前实现，维护
[`StreamState`](../../src/my_llm/runtime/state.py) 的块身份、累积和发布规则。
生成接口按 stdio 返回原生标准字典或公开 `MessageEvent`；下述累积操作仅属于内部 Codec 边界。
`StreamState` 和内部批次不提供独立业务调用契约。

## 官方依据

| 协议 | 官方文档与本次使用的语义 |
| --- | --- |
| OpenAI Chat | [流事件](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events)：工具片段按调用 index 累积；choice 的 finish_reason 与最终独立 usage 块分开处理。 |
| OpenAI Responses | [流事件](https://developers.openai.com/api/reference/resources/responses/streaming-events)：output_index 标识输出项，content_index / summary_index 标识文本或思考摘要部分；完成响应提供最终 output。 |
| Anthropic | [Streaming messages](https://platform.claude.com/docs/en/build-with-claude/streaming)：内容块按 index 开启、增量更新和关闭；签名在块关闭前到达；display=omitted 时 thinking 文本可以为空。 |

## 公开流转换边界

`MyCodec.encode(chunks=完整原生事件列表, input_format=来源协议)` 在内部完成累积和成功 EOF 校验，
返回的 `ProtocolMiddleWare.stream` 是 `list[MessageEvent]`；字典投影键 `chunks` 也只包含公开事件。
`MyCodec.decode(chunks=完整公开事件列表, target_format=目标协议)` 独立完成目标翻译，
不要求调用方接触 `StreamBatch`、`StreamState` 或组件方法。
`MyCodec.convert(chunks=完整原生事件列表, ...)` 在同一次调用中连接这两步。
转换器不记住上一轮的流片段；实时响应通过 `MyLLM.generate(stream=True)` 消费。

每个公开事件携带来源 `protocol`；`finish` 另外保存 encoder 已提取的 `metadata` 上下文，
以及 `messages` 和 `output_blocks: list[StreamBlock]` 终态快照。
`StreamBlock` 的 `index`、`source_ref` 和具体 `block` 明确保留终态块身份。
这些内容均参与 wire 投影，因此公开事件经 JSON 保存后仍可完整交给 `decode()`。
上下文只包含中间层已识别的字段，不保存未知原生字段或原始事件。

实时生成内部可逐片编码、累积和渲染；这些步骤复用同一次请求的状态，
不属于公开翻译方法对完整流的保证范围。

## 操作边界

内置 Encoder 只翻译本次传入事件中已识别的字段，累积状态由 `StreamState` 持有。内部 `StreamBatch` 批次结构为
`{"type": "batch", "protocol": "来源协议", "events": [...]}`，只包含已识别的操作，
不保存原始事件或未识别的扩展。
上述字典是保存格式；实时 Encoder 直接返回 `StreamBatch(protocol, events)`，
校验操作后原样交给状态机，不先创建字典再读取为模型。

| 操作 | 含义 |
| --- | --- |
| block_set | 按源引用创建或以完整内容替换一个块，例如 Anthropic 的开始块、Responses 的完成块。 |
| block_update | 按源引用更新块元数据，例如工具名称与 ID。 |
| block_delta | 向已引用的块追加 text、reasoning、feedback_item 内部字段或 arguments 片段；是否发布文本由块的文本字段决定。 |
| start | 源协议显式开始响应；在增量前生成目标开始帧。 |
| block_append | 追加独立完整块，不携带源引用。 |
| block_stop | 源协议关闭指定块。 |
| snapshot | 保存已识别的终态块，并使用与实时操作一致的源引用协调每个块；不附加原始消息。 |
| metadata / usage / reason / finish | 更新已识别的响应级信息并标记协议终态；reason / finish 可携带协议实现声明的 incomplete_details；未知原生事件不透传。 |

上表就是状态机接受的全部操作：三种协议的 Encoder 只产出这些类型，其他操作（例如引用注释）
既不产生也不处理，收到未知类型会直接报错。因此增加响应语义时需要同时修改 Encoder 与状态机。

metadata 操作统一使用 `{"type": "metadata", "values": {...}, "path": (...)}`。
原生 Encoder 只将显式提取的已识别值放入 values，并完成 ID、模型名和停止原因等字段的归一化。
共享状态机沿 path 找到目标字典，浅合并本次 values；空 path 更新响应根部。
例如 Responses Encoder 使用 `("response_items", "0")` 更新一个输出项的头字段，
使用 `("response_parameters",)` 更新已识别响应设置；完整终态可在根部替换 response_items。
字段名、投影规则和合并位置均由协议实现声明，共享状态机不识别这些原生字段。
values 在状态入口捕获独立副本，只复制 path 经过的已有容器，未修改子树继续在请求内部共享。
这不允许保留未知原生字段：未知字段在 Encoder 构造操作前即被跳过。
例如 Responses 项头中的 `empty` 由 Encoder 在原生 message 完成时计算，用于区分原本为空的消息
与经过字段投影后没有可表达内容的消息。它让 Decoder 在终态保留真实空消息，不承担内容块创建或目标索引排序。

`BlockRef(scope, index, part)` 使用固定结构表示源地址；所有累积器映射键都归一为此类型。
NamedTuple 在中间字典中可直接 JSON 序列化，反序列化后的列表在累积器入口还原。
输出块位置来自请求内块列表，与源引用分离。公开事件与终态块均保留 source_ref；
Responses Decoder 使用源引用与已识别的项头上下文保持原生父 item 分组，并为保留的目标项
及其 part 建立连续地址映射。能力过滤不改变源引用，目标索引由映射确定，不直接复用源块位置。
映射属于本次渲染状态，增量事件和最终 output 使用同一份映射。没有 `index=None` 约定，
也没有 `part_n`、`complete_n` 或 `final_n` 合成键。

`BlockState` 收拢内容、片段列表、工具参数列表和发布/关闭状态。
控制字段存放在原生内容字典之外；参数片段不会被同名扩展覆盖。
文本、签名和 JSON 参数使用列表累积，在需要快照或关闭时拼接。

每个块缓存当前内容版本的物化结果。替换、元数据更新和增量会使缓存失效；
嵌套修改按需重建容器，已发布的旧版本保持稳定。物化结果在请求内部只读共享，
公开协议输出则在 Decoder 边界隔离其可变内容。

## 快照与生命周期

`StreamState.usage` 为 `Usage | None`。源 Encoder 已完成原生字段解析与输入计数合并，
状态只更新非 None 的累计计数，不把各 SSE 用量快照相加，也不重新解析原生或规范字典。
状态隔离编码批次的计数；公开结果和实例记录再建立独立对象。

最终块按源引用匹配，而非按类型加文本内容搜索。相同文本的两个块可以保有不同引用信息。
Responses 每个 reasoning item 对应一个可见思维块，多个 summary 部分按顺序以换行连接，
中间事件使用同一个块，Responses 目标的摘要增量投影使用 `summary_index=0`；
原生多段摘要、密文和项身份完整保存在 feedback_item，同协议终态与下一轮回传使用该原生 item。
展示用增量与原生摘要数组不保证结构相同；回传依赖原生 item，不从增量文本重新切分。

快照可以补齐尚未流出的块或文本后缀。若它否定已经发布的文本前缀，或遗漏已累积的块，抛出
`IncompleteStreamError`，避免对无法撤回的流事件报告成功。

文本块的开启不依赖非空增量；空 thinking 仍能收到签名并正常关闭。
redacted_thinking 等已识别完整块按发现顺序发布。工具调用在收到协议终态且上游迭代结束、所有参数验证通过后
统一发布；其后出现的块一并暂存，以保留工具与后续内容的顺序。这是库的发布策略，
并非上游协议要求；代价是这些后续块不会即时输出。

EOF 本身不代表成功，必须收到源协议的终止操作。重复原生终态或终态后继续输入内容都会报错。
源 Encoder 可声明终态后允许的操作类型，保留 Chat 的用量尾块；
这项选择不在共享状态机中按厂商名判断。
`finished` 仅在验证及完成事件生成成功后设置。失败的部分消息不会解析未完成工具 JSON，
也不会把它当作可执行调用返回。原生 failed/incomplete 事件仍由 Encoder 抛出既有异常。

Responses 的工具 item.done 只登记项头及工具引用，保留它与后续内容的顺序；
完整参数在 response.completed 的最终快照中解析一次，工具仍等待成功 EOF 后发布。
incomplete / failed 事件继续保留原生终止原因；若上游直接 EOF，仍报告缺少协议终态。
Chat / Anthropic 的截断或过滤终止没有独立 incomplete 事件；各 Encoder 负责分类原生停止原因，
在 reason / finish 操作上携带 `incomplete_details`，状态机保留该原生详情，不识别协议字段。
EOF 时若存在工具调用及该详情，状态机在物化参数前抛出 `ResponseIncompleteError`，
即使工具 JSON 恰好完整也不发布调用。纯文本终止仍按原有停止原因转换；后续原生或 SDK 错误继续优先传播。

成功终态先物化并验证全部块，再发布工具与完成事件。同一版本的工具 JSON 只解析一次；
完成事件、最终消息转换和状态读取复用这份结果。`messages()` 返回独立副本，
`MyLLM` 内部直接使用完成事件已有的消息，避免再次复制中间终态。

公开完整流校验要求唯一的末尾完成事件及必需终态字段，不校验应用主动编辑两份快照后的一致性，
也不重建被外部删除的生命周期事件。相关不修复范围见[审查记录](../reviews/README.md)。

## 验证

[`test_stream_state.py`](../../tests/contract/test_stream_state.py) 使用独立编写的原生事件覆盖：

- 三协议公开中间事件经 JSON 往返后，完整流独立翻译的结果一致；内部累积另验证不同分片边界。
- 改变同一文本和工具参数的分片方式，Unicode、嵌套 JSON 和结果保持一致。
- 重复文本的引用信息按输出项及内容部分隔离。
- 最终快照补齐多个缺失块和后缀；相互矛盾的已发布文本、遗漏已有块的快照报错。
- 空 thinking 签名、redacted_thinking、独立空签名 Part 保留。
- 工具先于文本时，延迟发布、原始顺序和目标原生结构同时成立。
- 多个 reasoning summary 部分合并为一个可见块，原生多段摘要仍由 feedback_item 完整保留；工具验证失败不会设置完成状态。

既有三协议 Schema、协议组合转换、字段边界、官方 SDK 本地 transport、并发隔离和资源关闭
测试继续覆盖完整路径。测试不调用远端模型服务。

[`test_stream_materialization.py`](../../tests/contract/test_stream_materialization.py) 还验证
物化版本失效、工具参数单次解析，以及各来源／目标组合的公开输出不会反向修改缓存。
metadata 契约测试覆盖嵌套路径更新、完整子树替换、显式 None、JSON 往返和调用方数据隔离；
独立扩展协议在自己的 Encoder 中声明 trace 字段并交给自己的 Decoder 输出，
无需改共享状态机即可增加已识别的响应元数据，同时跳过未配置的相邻字段。

原生结构及验证来源见[协议模板](../reference/schema/README.md)，
当前支持集合与损失约定见[中间协议契约](protocol-middleware.md)。
