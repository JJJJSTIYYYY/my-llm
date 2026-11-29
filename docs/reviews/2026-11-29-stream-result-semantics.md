# 流结果与语义损失处理记录

日期：2026-11-29。流关闭、部分结果和用量改动的基线为 `9d81380`，修复提交为 `871649f`；
Responses 部分结果的后续修复以 `871649f` 为基线。
本页记录用户确认的修复方案与明确保留的行为；验证使用 SDK 替身及本地 HTTP transport，不代表真实供应商调用结果。

## 修复范围

| 项目 | 根因 | 最终行为 |
| --- | --- | --- |
| 用量发布 | JSON 重试的无条件 finally 会重新发布执行中断前的计数 | 每轮 `generate` / `generate_json` 入口先清空用量，只有最终成功才发布；重试在调用内累计，任何失败均不写入 |
| hook 异常与重试 | 输出 hook 的 ValueError 落入 JSON 解析的异常捕获范围 | 应用 hook 的全部异常统一包装为公开 `SemanticLossHookException`，保留原因为 `__cause__`，不触发 JSON 重试；最终转换也移出解析异常捕获 |
| 取消与部分结果 | 只有主动关闭才保存部分消息 | 上游读取期间取消与主动关闭均保存已有文本和思考，丢弃全部工具调用；转换成功后仍传播取消 |
| 异常部分消息 | StreamError.partial_message 转换缺少 Profile 和流元数据 | 使用与关闭结果相同的输出过滤、stdio 表示、语义损失策略及已识别的流上下文 |
| 对象身份文档 | 将重复读取结果身份与 hook 草稿身份混为一谈 | 重复读取 result 返回同一对象；SDK 对象在 hook 后构造，不保证与字典草稿身份相同 |
| 流结果发布 | 内部状态机完成标记早于公开迭代完成 | 不暴露内部完成标记；完整迭代结束并成功清理资源后读取 result 和用量 |
| Responses 部分结果合并 | 关闭结果仅传规范消息，缺少已有的内容来源索引，decoder 无法沿用原生 item 分组 | 完整与部分结果共用内部消息/索引快照，Responses decoder 使用来源引用及已有 item metadata 保留原生 ID、状态与边界 |

初始输入及 Schema 准备失败也在本轮开始清空用量之后发生，因此不会保留上一轮用量。
JSON 校验耗尽重试不再发布累计用量；最近一次已完成准备的 JSON 诊断记录仍由独立接口管理。
完整公开契约见 [API 指南](../reference/api.md#messagestream) 和[语义损失指南](../guides/semantic-loss.md#自定义-hook)。

## Responses 部分结果的修复边界

在 `871649f` 基线上，通过公开 `MyLLM.generate`、官方 SDK 和本地 HTTP/SSE，
可在单条文本响应提前关闭或取消后复现原生 ID 被备用 ID 替换；多条文本 message item 还会合并。
`response.incomplete` 异常附带的 `partial_message` 使用同一结果路径，也可触发；
正常完整消费的对照保留原生身份，缓存开关不影响问题可达性。

修复把状态中已有的 `source_ref` 与内容一同送到部分结果出口，不在业务编排层重建原生消息，
不增加公开中间层字段，也不解析被排除的工具调用。部分快照的原生状态保留已收到的值，
不会将仍在进行中的 item 猜测为 completed；已收到的完整工具调用也仍按中断契约丢弃。
外来协议到 Responses 的部分结果继续使用原有消息转换，完整结果的渲染算法保持不变。
原生空 item 的既定排序问题仍按 [A01 的决定](2026-11-22-codec-audit.md#a01空-item-的终态补回改变原生顺序)保留。

## 取消异常覆盖的处理决定

**决定维持现状，不修复。** 取消或消费循环体抛错后，上下文关闭仍可能执行部分结果转换。
如果转换或其输出 hook 抛错，该错误会覆盖原来的 `CancelledError` 或消费循环体异常，
`result` 保持 None；异常链可用于追踪原始原因。没有转换错误时，取消保存部分结果后继续传播。

应用 hook 自身抛出的所有异常，包括等待异步输入 hook 时收到的取消，按统一 hook 契约包装为
`SemanticLossHookException`。默认 raise 策略和同步接口误用异步 hook 的配置错误不属于应用 hook 异常。

## 输出路径的 omit 行为保留为已知问题

**已知问题，决定暂不修改实现。** `content`、`reasoning_content`、`feedback_reasoning_item`
都是输出路径声明。Profile 字段 `None` 继承下层声明；整个字段为 `omit` 时移除声明。
当前 Encoder 仍会回退到协议原生路径及事件分类提取已识别内容，输出过滤再将缺少绑定解释为禁用，
记录 `profile disables supported ...` 的语义损失。默认 raise 策略因此可能抛错。
这与输入路径 `omit` 只关闭自动路由、`supports=False` 才声明能力不支持的处理存在差异。

复现条件：Chat 上游返回普通思考内容，stdio 为 middleware，Profile 配置
`feedback_reasoning_item=omit`，语义损失策略保持默认 raise。
实际输出为 `SemanticLossError`，而不是单纯停止提取该值。
`content` 和 `reasoning_content` 的 omit 也有相同的提取与过滤组合。

涉及实现：[默认路径提取](../../src/my_llm/codec/base/encoder.py)、
[输出过滤](../../src/my_llm/codec/shared/output.py)。问题影响多个原生事件、完整块和终态快照入口，
本轮不把它改写成能力开关，也不新增兼容分支。后续只有用户重新要求处理或出现新的业务证据时才重新评估。

`OutputParameter(path=..., default_value=omit)` 不等于整个 Profile 字段为 omit：
前者仍有有效路径，仅没有默认值。本问题也不改变 `should_feedback_reasoning_item` 的历史回传职责。

## 验证

针对 hook 包装、JSON 重试与用量、真实 asyncio 任务取消、部分消息过滤及 SDK 返回身份执行离线回归。
`871649f` 对应工作区在 2026-11-29 的全量检查结果：

- `.venv/bin/pytest -q --tb=short`：4737 passed，37.85 秒。
- `.venv/bin/ruff check src tests examples`：通过。
- `.venv/bin/ruff format --check src tests examples`：216 个文件格式检查通过。
- `git diff --check`：通过。

Responses 部分结果后续修复的验证：

- `.venv/bin/pytest -q tests/integration/test_responses_partial_results.py --tb=short`：20 passed。
  同一组测试在 `871649f` 的源码副本上为 16 failed / 4 passed，4 个完整消费对照保持通过。
- 覆盖单/多 message item、同一 item 的多个 content part、缓存开关、主动关闭、真实任务取消、
  `response.incomplete`、SDK 对象表示，以及下一轮官方 SDK 实际发出的 HTTP 请求。
  同时验证工具项被排除后仍保留后续文本，输出过滤移除的 reasoning 不会由 metadata 补回。
- `.venv/bin/pytest -q --tb=short`：4757 passed，38.36 秒。
- Ruff lint、217 个文件的格式检查与 `git diff --check`：通过。

测试环境为 Python 3.12.12、Darwin arm64 的本地项目虚拟环境；覆盖完整离线测试集，
包含官方 SDK 与本地 HTTP transport 的集成验证。
上述正确性检查未执行真实供应商调用，不能据此推断线上模型表现或性能收益。
后续以 11 月 6 日性能测试候选 `e0523c4` 为基线执行的完整调用、缓存、并发与内存对照，
见 [2026-11-29～30 性能复测](../testing/performance/2026-11-30.md)。
该结果反映两个版本之间的累计变化，不是本修复的独立性能对照。
