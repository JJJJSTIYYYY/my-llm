# SDK 客户端生命周期

每次 `generate` 独立拥有 SDK 客户端、响应流和累积状态。MyLLM 实例保存配置及可选的消息翻译缓存，不缓存客户端。
流式与收集式调用使用同一条执行路径；同实例的不同请求也分别创建客户端。

## 创建与关闭

构造 MyLLM 时解析、校验并复制 provider / model 配置，准备连接参数，不创建客户端。
调用级 api_key 由 Decoder 应用到本次调用的连接参数，不修改实例配置。
流式调用在真正开始消费响应时创建客户端；未消费就关闭的流不创建客户端。
收集式调用在返回完整结果前消费并关闭同一条上游流。

每次执行使用独立的 AsyncExitStack，创建客户端后立即登记 Transport.close_client，
再进入上游响应上下文。完整消费、提前关闭、异常和取消时，先关闭响应，再关闭客户端。
客户端构造失败时没有已创建的客户端需要关闭；后续调用仍可创建新客户端。
请求失败只影响本次响应和客户端。

`MessageStream` 在消费任务中直接推进底层异步生成器，不创建逐事件 Future 或读取任务。
构造流时创建一个关闭完成 Future；底层生成器退出 AsyncExitStack、完成结果转换后发布完成状态。
Future 用结果值携带失败，迭代和关闭等待方按原类型传播，避免未调用 `aclose()` 时出现未取出的 Future 异常。
`aclose(time_out=None)` 先设置标记再受 shield 保护地等待完成信号；超时及等待方取消不取消共享信号。
空闲生成器由一个按需创建的清理任务关闭，支持循环体内等待，也避免超时或取消打断清理。
同步 `close()` 只设置关闭标记；迭代在读取前后检查标记，保证设置后不再向外返回事件。
MyLLM 在上游读取返回后、编码和累积之前检查关闭标记，丢弃关闭后返回的数据，再执行部分结果清理。
上游 EOF 同样检查标记，关闭期间耗尽也按部分结果处理，不发布成功用量。
底层生成器空闲时，退出异步上下文也会直接清理；若另有任务正在读取，上下文退出只设置标记，
由该次读取结束后清理，避免并发关闭正在运行的异步生成器。
关闭标记和清理是否已发起分别记录，重复调用不会重复清理或转换结果。
这一设计保留热路径的直接迭代，接受网络等待期间不能立即退出、同步关闭返回不代表资源已释放的约定。
公开关闭语义及异常边界见 [API 契约](../reference/api.md#messagestream)。

提前关闭或取消已开始的生成器时，MyLLM 在响应及客户端清理成功后转换并保存部分结果。
StreamState 的部分消息快照排除全部工具调用，包括完整生成的调用，避免未执行调用进入下一轮历史。
完整结果与部分结果共用内部 `stream_snapshot`：同次物化生成规范消息和带 `source_ref` 的索引块，
借用本次请求持有的内容，由结果转换建立公开值的所有权；部分结果不伪造完成事件。
Responses decoder 使用已有的 item metadata 和索引块保留原生 ID、状态、消息项及内容分组，
其他协议继续按各自的消息表达转换，协议差异留在对应 decoder。
最终事件消费后才转换正常结果；最终事件期间提前关闭仍只转换部分消息，最终结果 hook 只执行一次。
每轮业务生成在入口清空实例用量，执行期间的失败不再写入；只在流成功耗尽或 JSON 最终成功时发布。
根据异常类型保存关闭或取消的部分结果，
或给 `StreamError` 附加使用相同 Profile 过滤的部分消息。取消的部分结果转换成功后继续抛出取消异常；
转换失败可能覆盖原取消或消费循环体异常，这一行为按用户决定保留，详见 [API 契约](../reference/api.md#messagestream)。
公开取值及异常契约见 [`MessageStream`](../reference/api.md#messagestream)。

同实例并发调用拥有独立客户端和流状态。关闭消息缓存时支持同实例并发；
启用 `enable_message_cache=True` 后，应先等待前一条流结束并完成清理，再调用下一次生成。
实例复用和跨会话缓存隔离由应用层负责；开始新会话前可调用 `clear_cache()`。

MyLLM 实例没有关闭状态，也不需要上下文管理器。消息缓存通过 `clear_cache()` 主动清理，或随实例释放。
`MyLLM.generate(stream=True)` 返回的流通过 `async with` 管理资源，通过同步 `close()` 请求停止，
或通过 `await stream.aclose(time_out=...)` 等待资源清理与结果保存；
包根不提供独立 `generate` 函数。

逐请求客户端让调用级密钥、响应状态和关闭顺序具有明确所有者，避免共享连接身份与实例关闭状态互相约束。
其成本是每次创建客户端；应用复用的是 MyLLM 配置和可选历史，而不是底层 SDK 客户端。

## 协议边界

Encoder 验证输入，Decoder 准备 client / request / local 字典并负责请求参数、过滤和验证。
MyLLM 调用 Transport.create_client(client) 创建本次 SDK 客户端，
Transport.upstream(client, request) 提供响应上下文，Transport.close_client(client) 关闭客户端。
Transport 不接收 Profile 或原始生成控制项，不自行维护客户端池。

| 协议 | SDK 客户端 | 客户端关闭 | 响应关闭 |
| --- | --- | --- | --- |
| OpenAI Chat / Responses | AsyncOpenAI | await client.close() | SDK stream.close() |
| Anthropic | AsyncAnthropic | await client.close() | SDK stream.close() |

[生命周期测试](../../tests/unit/test_client_lifecycle.py)覆盖逐请求创建、正常关闭、未消费流、提前退出、失败和取消。
[真实 SDK 并发测试](../../tests/integration/test_concurrency.py)验证不同响应和客户端的隔离。
[依赖边界测试](../../tests/contract/test_codec_boundaries.py)验证 SDK 执行仍由 Transport 拥有。
