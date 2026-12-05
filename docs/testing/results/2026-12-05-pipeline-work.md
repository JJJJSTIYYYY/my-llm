# 翻译调用链回归

日期：2026-12-05。源码为 `1ecffaf` 加此前 2.3.2 修复和本轮工作区改动。
环境：macOS arm64、Python 3.12.12、OpenAI SDK 2.54.0、Anthropic SDK 0.125.0、httpx 0.28.1。
根因与设计见[修复记录](../../reviews/2026-12-05-pipeline-work.md)。

## 复现与验收

```sh
.venv/bin/pytest -q tests/integration/test_pipeline_work.py
.venv/bin/pytest -q --tb=short
.venv/bin/ruff check src tests examples
.venv/bin/ruff format --check src tests examples
git diff --check
```

新增回归通过公开业务入口，使用官方 SDK 与本地 MockTransport；工具源事件独立于转换器构造。

- Responses 完整增量及仅 item.done 两种序列：工具 JSON 解析一次，工具在文本之前时保持顺序，后续文本不提前发布。
- 三协议 × 缓存开关：首次 Schema 失败、第二次成功，固定输入编码与目标翻译各一次；结果、输入隔离及客户端关闭正确。
- 消息工具参数与工具 Schema 的可变叶：最终输出捕获一次，修改结果不改变原输入。
- Anthropic × 缓存开关：ignore 与无操作外部 hook 的实际 HTTP 请求相同；固定输入损失在两轮保持相同原因和来源。

上述为操作次数与行为断言，没有做耗时或吞吐基准，不能据此声称端到端提速百分比。

## 本轮结果

新增调用链用例、准备流程和文档专项共 45 项通过；最终全量 **5021 passed**。
Ruff、全项目格式和 `git diff --check` 通过；固定 Schema 校验及两个离线示例通过。
首轮全量有 5006 项通过、3 项失败；失败来自旧测试探针仍将内部准备函数的返回值当作字典，
已调整为观察实际组装结果，保留原来的请求生命周期与字段隔离断言。

没有真实供应商调用；历史原始 SSE、性能数据和此前测试结论保持各自的证据范围。
