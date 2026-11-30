# 2026-12-01 中间表示测量

本次对照 `cbccf99` 与直接构造 `StreamBatch` 的工作区实现；修改及模型直通评估见
[审查记录](../../reviews/2026-12-01-intermediate-representations.md)。
模型直通评估后按用户决定不推进，本页组件测量不表示存在待实施的重构。

## 方法与复现

环境：macOS arm64，Python 3.12.12，同一虚拟环境。复用
`tests.performance.workloads.Size()` 的三协议固定原生样本：12 轮历史、12 个工具、
4 个并行调用、8192 字符输出、96 字符分片，包含思维、图片和嵌套参数。
样本在计时前构造；不调用 SDK 或提供商。默认 GC 开启，不同时运行测试或分配追踪。

驱动为 `tests/performance/representations.py`。每项先预热 3 次，再做 9 轮、每轮 80 次调用，
取每轮的单次平均耗时，再取 9 轮中位数。四个独立进程按基线 A、修改 B、修改 C、基线 D
交替运行。表中值是同版本两个进程中位数的中位数；完整各轮数据见
[原始 JSON](data/2026-12-01-representations.json)。

从仓库根目录复现，每条命令单独运行；先建立只读代码基线：

```sh
mkdir -p /private/tmp/my-llm-batch-baseline
git archive cbccf99 src/my_llm | tar -x -C /private/tmp/my-llm-batch-baseline
PYTHONPATH=/private/tmp/my-llm-batch-baseline/src .venv/bin/python -m tests.performance.representations --iterations 80 --rounds 9 --json /private/tmp/baseline-a.json
.venv/bin/python -m tests.performance.representations --iterations 80 --rounds 9 --json /private/tmp/current-b.json
.venv/bin/python -m tests.performance.representations --iterations 80 --rounds 9 --json /private/tmp/current-c.json
PYTHONPATH=/private/tmp/my-llm-batch-baseline/src .venv/bin/python -m tests.performance.representations --iterations 80 --rounds 9 --json /private/tmp/baseline-d.json
```

## 批次优化结果

单位 ms；负数表示耗时下降。

| 上游 | 原生事件数 | 编码：基线 → 修改 | 变化 | 编码加累积：基线 → 修改 | 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat | 116 | 0.8740 → 0.8152 | -6.73% | 1.2143 → 1.1629 | -4.23% |
| Responses | 244 | 1.3400 → 1.2130 | -9.47% | 2.0122 → 1.9008 | -5.54% |
| Anthropic | 236 | 0.5379 → 0.4573 | -15.00% | 0.7623 → 0.6865 | -9.95% |

编码指 `_encode_chunks` 的完整原生事件批次；编码加累积另外包含新建 `StreamState`、
feed 和 finish。实时 generate 逐个原生事件调用编码，本表没有测完整 SDK generate，
不能将这些百分比解释为完整请求提速。

消息加工具的离线同协议 `convert` 用作相邻路径观察：Chat 4.7530 → 4.6741 ms，
Responses 5.1322 → 5.1455 ms，Anthropic 4.3736 → 4.4628 ms。
该路径未修改；观察到 -1.66%～+2.04% 的波动，不能据此宣称相邻路径提速或回退。

## 当前模型投影组件成本

这些项目在修改版本上独立计时，预先准备输入；不是模型直通原型对照。

| 当前组件 | Chat | Responses | Anthropic |
| --- | ---: | ---: | ---: |
| 消息和工具字典构造成模型，包含校验与所有权复制 | 1.5776 | 1.7146 | 1.7053 |
| 消息和工具模型投影为字典 | 0.0862 | 0.1304 | 0.0935 |
| 公开事件字典构造成模型 | 0.2863 | 0.3088 | 0.3034 |
| 公开事件模型投影为字典 | 0.0368 | 0.0482 | 0.0464 |

消息数分别为 75、135、73，工具均为 12 个，公开事件数分别为 94、118、118。
组件包含未来仍需保留的校验与独立复制，不能全部算作可删除成本，不能将各项相加预测提速。
原生 generate 当前部分路径直接使用字典，统一模型可能新增分配；本次没有测量模型直通后的
完整请求时间、峰值内存、RSS 或并发吞吐，因此没有这方面的性能结论。

## 范围与限制

这是同机热缓存离线测量，不含网络、服务端生成、SDK 解析和客户端清理。批次与逐事件调用
的成本占比不同，未提供置信区间，不保证其他负载或解释器有相同变化。
初步较短测量出现更明显的相邻路径波动，因此最终采用上述较长 ABBA 测量；仅报告实测范围。
本轮没有修改 `functions` 分组或消息模型 / 字典管线。
