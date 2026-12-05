# generate 性能测试

[性能测试记录](../testing/performance/README.md)保存截至 2026-11-30 的对照与原始样本。
本页按当前三协议实现描述复测方法；历史结果不能作为当前版本性能保证。
准备阶段基准会直接调用内部 `MyCodec._prepare`，用于定位成本，不构成额外的公开业务接口。

## 编译规则缓存与每次重新编译

```sh
.venv/bin/python -m tests.performance.compiled_cache --iterations 15 --warmup 2 --json /tmp/compiled-cache.json
```

三种协议使用默认复杂原生负载，测量实际 `MyCodec._prepare()`：一组复用编译规则，另一组
绕过五类规则 LRU，调用相同编译器。两组均关闭消息缓存，逐对核对完整请求一致与输入不变。
按缓存/重编译、重编译/缓存交替采样；编译器切换、夹具、实例构造和断言不计时。
保留正常 GC，记录逐样本墙钟、CPU、GC 次数、源码指纹及 SDK 版本。

计时包含输入校验、翻译和最终 SDK 请求过滤校验，不创建 SDK 客户端，不含网络或模型推理。
测量 `await MyCodec._prepare(...)()` 完成固定输入翻译和一次请求组装，事件循环建立在计时之外；负载不注册语义损失 hook。
该对照确认当前缓存省下的编译成本，不依赖历史性能报告，也不代表前后版本的性能差异。
暖请求的规则 miss 与条目数必须保持不变。实现见
[compiled_cache.py](../../tests/performance/compiled_cache.py)。

## 消息缓存与完整历史翻译

Chat Completions → Chat Completions 的增量消息缓存对照：

```sh
.venv/bin/python -m tests.performance.message_cache --json /tmp/my-llm-message-cache.json
```

固定每轮新增两条消息，扫描已有历史条数和单条文本长度，比较实际 `MyCodec._prepare()` 的耗时。
缓存组包含 fingerprint、新增批次捕获与提交，两组仍进行完整原生请求组装、过滤及校验，
逐次核对生成请求一致。计时不含历史缓存建立、SDK 请求执行、网络或模型推理。
`--delta-chars 256` 可以固定新增消息长度，单独放大历史文本。

历史通过正常 prepare 流程在计时外建立；每对采样前重建相同历史，避免测成重复批次去重或
逐轮增长的历史。直接/缓存、缓存/直接交替采样，逐样本记录墙钟、CPU、GC 次数及环境指纹。
实现见 [message_cache.py](../../tests/performance/message_cache.py)。交叉点附近可增加采样密度：

```sh
.venv/bin/python -m tests.performance.message_cache --history 0 1 2 3 4 5 6 8 16 32 64 128 --iterations 201 --warmup 10 --json /tmp/message-cache-crossover.json

# 新增消息固定很短，单独扫描历史文本的长度。
.venv/bin/python -m tests.performance.message_cache --history 1 2 4 8 16 --chars 256 2048 16384 --delta-chars 256 --iterations 101 --warmup 10 --json /tmp/message-cache-fixed-delta.json
```

字符数指文本 content 的 Python 字符数，非 token 或字节数。交叉点取决于历史条数、单条结构和
本轮增量长度，不能用统一字符阈值判断。缓存省去旧消息的解析、翻译和工具关联校验，
但仍在最终过滤中构造独立的全量请求数据并执行校验，所以请求准备耗时仍随历史规模增长。
此对照衡量已有历史后单次请求的成本，不包含建立历史缓存的累计成本，
也不代表完整 generate 或远程调用能获得相同比例的收益。

[缓存执行测试](../../tests/unit/test_cache_execution.py)覆盖三种上游与四种输入格式：
预热后禁止重建 SDK 类型注解和验证器，检查缓存 miss 与条目数不变；调用计数确认增量及重试
只编码、翻译和校验当前批次，完整历史仍经过最终原生过滤。重试去重发生在翻译之后，
不会跳过当前批次校验，也不会复用整份请求或响应。

跨版本比较全量输入、增量缓存和连续重试，可以运行：

```sh
.venv/bin/python -m tests.performance.preparation --iterations 41 --warmup 7 --json /tmp/preparation.json
```

覆盖三种上游、三种原生输入及 middleware 输入、2／24 轮历史。增量历史在计时外预填，
重试场景只预填一次；对照时通过 `PYTHONPATH` 指向旧版 `src`，按旧／新／新／旧交替运行。

## 中间协议直接输入输出

```sh
uv run --no-sync python -m tests.performance.middleware --iterations 15 --warmup 2 --concurrency 4 --json /tmp/middleware-io.json
```

同一源码中比较原生 stdio 与 `stdio_protocol="middleware"`：三种上游分别覆盖聚合和流式，
共六组成对场景，按 N/M、M/N 交替顺序采样。输入包含相同历史、图片、工具 Schema、调用、
结果和原生思维；中间夹具在计时外生成并移除 encoder 来源引用，模拟直接构造模型的调用者。
两种输入使用相同响应字节和 HTTP 分块，基准核对两者最终采样的 SDK 请求字节摘要一致。
结果分别按公开格式提取文本、思维和工具参数验证；事件数量因输出格式不同而分别记录。

计时包括公开 generate 调用、输入检查与隔离、真实 SDK 解析、完整消费、响应关闭和结果读取。
夹具构造、断言与 MyLLM 实例构造不计时；每次 SDK 客户端创建和关闭包含在 generate 计时内。
内存和缓存探测单独执行，四路响应屏障证明真实请求重叠。预热后的 tracemalloc 数值包含
当次 SDK 客户端创建与关闭、结果和 HTTP 观测，排除预制夹具，不是进程 RSS。
此对照衡量直接中间输入输出的调用成本，不包含应用先从原生协议转成中间模型的成本，
也不表示网络请求或模型推理会获得相同比例的提速。

实现见 [middleware.py](../../tests/performance/middleware.py)。比较时保留相同负载、解释器和依赖，
重点核对请求字节、P50/P95、GC 和内存指标，尾延迟差异应增加样本复测。

## 完整 generate 调用

从项目根目录运行：

```sh
uv run --no-sync python -m tests.performance --json /tmp/my-llm-performance.json
```

测试真实 `MyLLM.generate()` 调用及官方 SDK。HTTPX MockTransport 立即返回预先构建的内存字节流，
没有 socket 连接、网络等待、模型推理或模拟 sleep。保留 SDK 请求序列化、SSE 解析、
协议转换、流状态累积、工具 JSON 拼接、响应关闭和结果交付的实际执行成本。

## 计时边界

| 指标 | 边界 |
| --- | --- |
| total_ms | 调用 generate 前，到完整结果返回；stream=True 时包含所有事件消费、响应清理与读取 stream.result。 |
| cpu_ms | 同一范围的进程 CPU 时间。 |
| prepare_ms | 仅流式：调用 generate 前，到 await generate 返回 MessageStream。此时 SDK 请求尚未执行。 |
| first_event_ms | 仅流式：调用 generate 前，到收到第一个公开输出事件，包含准备阶段；不表示网络侧首 token。 |
| cold | 在新 MyLLM 实例上的首次调用，包含 generate 内部的 SDK 客户端延迟创建。 |
| warm | 完成 cold 和额外预热后，在同一实例上复用类型规则缓存的测量样本；仍包含每次客户端创建和关闭。 |

MyLLM 构造、负载 / 响应字节准备及验证断言位于计时之外；MyLLM 实例无需关闭。
每次 generate 独立创建并关闭 SDK 客户端，cold 与 warm 都包含这项成本。
计时前先完成一轮独立实例的协议预检，所以 cold 表示首次 SDK 客户端调用，
不表示全新 Python 进程、首次模块导入或首次 Schema 缓存初始化。
保留 Python 默认 GC 行为；进程 CPU 时间与墙钟时间同时输出。

控制台给出 cold、warm 中位数、P95、CPU 中位数与串行 requests/s。
JSON 同时保存每个样本、流句柄 / 首事件时间、实际请求 / 响应字节数、事件 / HTTP 分块数、
负载规模、Git 版本和工作区状态、Python / 平台及各 SDK 版本。
`MessageStream.result` 重复读取不复制结果；SDK 返回表示包含在 hook 后构造对象的成本。
计时包含各版实际结果交付成本，
跨版本比较时需要核对返回对象的所有权及复制行为，避免将其变化归因于缓存加速。
P95 使用 nearest-rank；requests/s 是样本数除以样本总耗时，不是并发吞吐。

## 复杂负载与覆盖

默认运行 24 个场景：

- native：三协议分别使用自己的复杂原生请求，覆盖流式与聚合，共 6 个场景。
- cross：三种上游 × 三种输入输出协议，覆盖流式与聚合，共 18 个场景；请求和响应采用各协议都能表达的文本、图片与工具特性，不含跨协议思维链。

请求和响应由测试独立编写，不使用 MyCodec 生成原生预期。每种输入按其 stdio 协议构建，
响应按上游协议构建。先使用固定协议 Schema 和官方 SDK 类型验证，再检查实际 SDK 发出的请求，
核对图片解码后的字节、完整工具 Schema、历史调用参数和结果数量。每轮测量后验证完成结果的文本、
思考内容、工具名称 / 参数及响应体关闭，避免错误返回或被简化的负载产生虚假的低耗时。

默认规模是 12 轮历史、12 个工具定义、每轮 4 个并行调用、2048 字符用户消息、
8192 字符输出文本、3 层嵌套工具 Schema、8 条嵌套参数记录、96 字符应用增量与 1024 字节 HTTP 分块。
请求包含系统指令、Unicode / 转义字符、图片和多轮工具结果；原生场景还覆盖：

| 协议 | 额外复杂路径 |
| --- | --- |
| Chat | developer、交错上游工具参数增量、独立 usage 尾块。 |
| Responses | developer、reasoning summary / encrypted_content、多项生命周期、交错上游工具增量与终态快照。 |
| Anthropic | thinking / signature / redacted_thinking 历史、上游工具参数增量。 |

签名与加密字段使用离线测试值，只验证结构和回放路径。没有统一的“最复杂合法请求”上限：
长度及可组合能力受具体模型限制；这里提供覆盖复杂路径、可以继续放大的压力负载。
负载不包含 audio、file、文档、消息 metadata、引用与 cache_control；它们已不属于固定支持集合。
工具调用参数仍在上游分片传输，公开流的完整工具调用只在结束时输出，usage 只记录。
语义损失及 hook 行为由契约测试覆盖，避免把有损与无损调用混为同一项性能比较。

两个 suite 的同协议组合使用不同负载：native 含原生思维与签名，cross 只用各协议都能表达的内容。
Middleware stdio 不包含在这 24 项中，由上面的成对基准单独覆盖。

## 调整规模

每个场景默认额外预热 2 次、测量 10 次。单测环境与专门的性能测量分开运行，避免其他测试争用 CPU。

```sh
# 单协议的复杂原生请求；增加采样数，观察稳定分布。
uv run --no-sync python -m tests.performance --suite native --upstream anthropic --iterations 30 --json /tmp/anthropic-performance.json

# 指定一条跨协议路径，只测完整流式消费。
uv run --no-sync python -m tests.performance --suite cross --upstream openai_responses --stdio anthropic --mode stream --json /tmp/responses-anthropic-performance.json

# 放大请求历史、工具和响应；parallel-calls 必须不超过 tools。
uv run --no-sync python -m tests.performance --suite native --rounds 32 --tools 32 --parallel-calls 8 --text-chars 4096 --output-chars 16384 --argument-items 16 --schema-depth 4 --fragment-chars 32 --wire-chunk-bytes 256 --json /tmp/stress-performance.json
```

普通 pytest 使用小规模负载检查全部 24 条路径、无网络保证、计时边界和数据完整性，
不设置依赖机器速度的绝对耗时门槛：

```sh
uv run --no-sync pytest -q tests/performance
```

实现位于 [workloads.py](../../tests/performance/workloads.py)、
[transport.py](../../tests/performance/transport.py)、[runner.py](../../tests/performance/runner.py)
和[测试](../../tests/performance/test_generate.py)。

测量输出保存到 `/tmp` 等本机目录；需要逐样本比较时，同时保存源码快照、环境信息与两版结果文件。
当前调用链与组件契约见[架构说明](../design/architecture.md)。

## 请求链路的时间、内存、缓存与并发对照

```sh
python -m tests.performance.request_chain --iterations 9 --concurrency 4 --json /tmp/request-chain.json
```

该入口沿用上述 24 个场景、默认复杂负载、1024 字节 HTTP 分块和 benchmark/measure 的计时边界。
每个场景包含串行 cold、2 次预热和 9 次采样，以及四路并发的 2 批预热和 9 批采样。
每份响应体在首个字节前经过 asyncio.Barrier，断言 peak_active=4，证明请求实际重叠。
四路请求携带不同 x-request 头，并验证无串扰、结果完整及每个响应体关闭。
每次请求独立创建并关闭客户端，逐请求 headers 通过请求参数传递。

tracemalloc 只在独立的串行与并发内存探针启用，启用前 gc.collect，不与计时采样混合。
内存指标包含每次 SDK 客户端构造和关闭、生成结果及测试收集的 HTTP 观察值，排除预制负载；它是 Python 分配峰值，
不是进程 RSS 或连接池大小。两版使用完全相同的探针。
缓存快照记录五类 LRU 的 hits、misses、maxsize、currsize，可检查暖请求是否只命中规则而不随请求增长。
与串行 cold 一样，内存和并发测量前已预热；不把它们解释为冷进程启动或网络吞吐。

要比较两个版本，在修改运行时源码前保存 src 快照，再用同一环境和相同测试脚本依次运行：

```sh
PYTHONPATH=/tmp/before/src python -m tests.performance.request_chain --iterations 9 --json /tmp/before.json
python -m tests.performance.request_chain --iterations 9 --json /tmp/after.json
```

脚本记录运行时源码和基准脚本 SHA256、Git revision、Python / 平台 / SDK 版本及原始样本。
运行两版时保持负载、解释器和依赖相同，避免并行运行测试或其他 CPU 密集任务。
比较工具强制核对负载、响应字节和 HTTP 分块的 SHA256，以及解释器、SDK、规模、采样数和完整基准代码指纹。
请求规范化可能改变发送字节；工具调用集中输出和 usage 过滤会改变公开事件数，这两项单独报告。
随后检查 P50/P95、准备耗时、并发批次耗时、内存及缓存；少量噪声场景需要交替复测确认。

```sh
python -m tests.performance.compare /tmp/before.json /tmp/after.json --json /tmp/comparison.json
```
可运行的无网络翻译示例见 [translation.py](../../examples/translation.py)。

实例构造可单独用 `python -m tests.performance.construction --json /tmp/construction.json` 测量；
收集尾部定位可用下面的入口，原生与 middleware stdio 成对交替，排除预热后记录 GC 停顿、CPU 时间与暖缓存快照：

```sh
python -m tests.performance.gc_diagnostic /tmp/chat-gc.json --protocol openai_chat --stdio middleware --iterations 100 --warmup 10
```

`--protocol` 支持三种协议，默认 `openai_responses`；`--stdio` 选择报告关注的 `native` 或 `middleware`，
两者仍同时测量。GC 保持原有开关与阈值；回调有额外开销，诊断数据不替换无回调计时。
比较版本时使用相同解释器与脚本、独立进程交替运行，避免把九样本的最大值当成稳定 P95。
