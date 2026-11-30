# 非流式 generate 用量发布

日期：2026-11-30。受影响基线：`my-llm-py 2.2.2`（`9660400`）。

## 根因与影响

`generate(stream=False)` 会完整消费上游 SDK 流，状态中已有解析后的用量，
但 `_stream` 仅为公开流式调用发布用量，`generate` 返回前也没有发布。
三种上游协议的原生消息与 middleware 返回均不包含 usage，因此成功调用后无法查询用量。

这一限制在 `871649f` 之前已存在，并已写入接口文档；本次按用户确认调整业务契约。
它不是该提交新增的回归，也不限于 middleware 输出。

## 修复决定

由 `generate` 持有本次 `StreamState`，非流式执行、结果转换及资源清理全部成功后，
在返回前发布本次用量。流式仍由 `_stream` 在成功耗尽后发布。
`generate_json` 保留本次调用内累计、最终成功后发布的独立职责。

不能直接去掉 `_stream` 发布处的流式条件：JSON 重试复用该路径，
会在解析、重试准备或最终转换失败前提前发布单次尝试用量。
评估时仅在内存中应用该建议，已有 11 个 JSON 失败语义回归用例全部失败。

当前发布时机、空值及并发范围见 [API 用量契约](../reference/api.md#语义损失与-usage)。
缓存验证脚本同步核对两种返回模式的公开缓存计数，历史供应商结果保留原验证范围。

## 验证范围

回归覆盖三种上游、原生与 middleware 输出、字典与 SDK 对象、缓存开关，
并检查用量副本隔离、缺失字段、后续调用替换、失败、取消、资源清理及 JSON 重试语义。
验证使用本地 SDK 模拟与本地 HTTP transport，未执行真实供应商调用。

本地项目虚拟环境（Python 3.12.12，Darwin arm64）的检查结果：

- `.venv/bin/pytest -q --tb=short`：4760 passed，38.94 秒。
- `.venv/bin/ruff check src tests examples`：通过。
- `.venv/bin/ruff format --check src tests examples`：217 个文件通过。
- `git diff --check`：通过。
