# 供应商与模型预设

`my_llm.prebuilt` 提供供应商与模型目录，以及可选的 Chat 语义损失 hooks。
供应商目录用于选择现成的 ProviderProfile / ModelProfile；业务请求仍调用 `MyLLM.generate()`。
Chat hooks 的使用规则统一见[语义损失指南](../guides/semantic-loss.md#chat-预设-hook)。

## 可用目录与导入

以下目录从 Alira 的 `src/alira/modules/agent/src/core/bot/provider/` 迁入，
来源基线为 `b601470`。供应商标识、模型 ID、能力声明、参数路径和推理映射保持来源配置。
目录是静态预设，不自动查询服务端模型列表；模型可用性仍取决于实际服务和账号。

| 注册名称 | 类名 | 目录中模型选择的上游协议 |
| --- | --- | --- |
| `openai` | `OpenAIPorvider` | OpenAI Responses |
| `deepseek` | `DeepseekProvider` | OpenAI Responses |
| `moonshot` | `MoonShotProvider` | 按模型使用 Responses 或 Chat Completions |
| `mimo` | `XiaomiMiMOProvider` | OpenAI Responses |
| `anthropic` | `AnthropicProvider` | Anthropic |
| `custom` | `CustomProvider` | 由调用方提供 Profile，初始目录为空 |

类名 `OpenAIPorvider` 沿用来源的拼写。可以按名称选择，避免记忆具体类名：

```python
from my_llm.prebuilt import BaseProvider

print(BaseProvider.list_providers())
catalogue = BaseProvider.get("deepseek")
model_ids = [model.model.default_value for model in catalogue.list_models()]
print(model_ids)

profile = catalogue.get_profile()
model = catalogue.get_model("deepseek-flash")
assert model.protocol.default_value == "openai_responses"
```

这些类也可从 `my_llm.prebuilt.provider` 导入。
直接调用 `DeepseekProvider()` 等构造函数可以取得独立目录，不需要先查询注册表。
`BaseProvider.get()` 接受大小写和首尾空格不同的供应商名称；模型 ID 则按原文精确匹配。
模型自己的 protocol 用于选择上游；Provider 可以保持 protocol=None。

## 创建 MyLLM 并调用

`catalogue.create_llm(model_id)` 取得选定模型和供应商配置，创建一个 MyLLM 快照。
下面的完整例子从环境变量读取密钥，只将它传给本次 generate，不写入预设：

```python
import asyncio
import os

from my_llm import TextContent, UserMessage
from my_llm.prebuilt import BaseProvider


async def main():
    catalogue = BaseProvider.get("deepseek")
    llm = catalogue.create_llm("deepseek-flash")
    reply = await llm.generate(
        messages=[UserMessage("user", [TextContent("你好")])],
        api_key=os.environ["DEEPSEEK_API_KEY"],
        max_tokens=4096,
    )
    print("".join(block.text for block in reply.content if isinstance(block, TextContent)))


if __name__ == "__main__":
    asyncio.run(main())
```

create_llm 沿用来源实现的运行配置：

| 设置 | 行为 |
| --- | --- |
| `stdio_protocol="middleware"` | 输入具体中间消息模型，返回 AssistantMessage；不能在该实例中直接传原生协议消息字典 |
| `enable_message_cache=False` | 不启用翻译消息缓存，调用方每次传入所需历史 |
| Chat 上游 | 使用 `semantic_loss_protocol="hook"` 和 `chat_semantic_loss_hook` |
| Responses / Anthropic 上游 | 使用 `semantic_loss_protocol="ignore"` |

Chat hook 只补偿其识别的损失；这些工厂设置与 MyLLM 自身的默认 `raise` 策略不同。
创建目录和 MyLLM 不发送网络请求；generate 创建并清理本次 SDK 客户端与响应流。
需要安装选中协议对应的 `my-llm-py[openai]` 或 `my-llm-py[anthropic]`。
目录的导入、查看和修改不要求安装这些可选 SDK。

如果需要原生字典输入输出、其他损失策略或消息缓存，直接将选中的 Profile 传给 MyLLM：

```python
from my_llm import MyLLM
from my_llm.prebuilt import BaseProvider

catalogue = BaseProvider.get("moonshot")
llm = MyLLM(
    provider=catalogue.get_profile(),
    model=catalogue.get_model("kimi-k2.6"),
    stdio_protocol="openai_chat",
    semantic_loss_protocol="raise",
    enable_message_cache=True,
)
assert llm.resolved_profile.protocol == "openai_chat"
```

这样创建的实例只使用上面显式选择的设置，不自动注册预设 hook。
配置完整参数、认证和请求级覆盖见[配置指南](configuration.md)与[生成接口](api.md#await-myllmgenerate)。

## 修改目录、注册和自定义供应商

BaseProvider 的注册表属于当前进程，与 Codec 协议注册表独立。
供应商注册只管理命名的配置目录，不新增协议实现。

| 方法 | 返回值与作用 |
| --- | --- |
| `BaseProvider.list_providers()` | 按注册顺序返回名称列表副本 |
| `BaseProvider.get(name)` | 返回指定目录的独立副本，包括 ProviderProfile 与模型 |
| `BaseProvider.register(provider, replace_existing=False)` | 复制并登记一个 BaseProvider；重复名称默认报错 |
| `BaseProvider.unregister(name)` | 删除精确名称，名称不存在时抛出 KeyError；不影响已取得的目录或 MyLLM |
| `catalogue.get_profile()` | 返回当前目录持有的可变 ProviderProfile，不再复制 |
| `catalogue.list_models()` | 返回模型列表副本，其中的 ModelProfile 对象仍属于当前目录 |
| `catalogue.get_model(model_id)` | 返回精确匹配的 ModelProfile，同样不再复制 |
| `catalogue.create_llm(model_id)` | 创建选中配置的独立 MyLLM 实例 |

下面添加一个自定义的 Chat 服务。地址与模型 ID 是占位值，需换成实际服务配置：

```python
from my_llm import ProviderProfile
from my_llm.prebuilt import BaseProvider, CustomProvider

custom = CustomProvider(
    name="local",
    profile=ProviderProfile.from_dict({
        "provider": "local",
        "protocol": "openai_chat",
        "base_url": "https://example.invalid/v1",
        "models": [{"model": "local-model", "max_tokens": 2048}],
    }),
)
BaseProvider.register(custom)
try:
    catalogue = BaseProvider.get("local")
    llm = catalogue.create_llm("local-model")
    assert llm.resolved_profile.model == "local-model"
finally:
    BaseProvider.unregister("local")
```

构造目录和 register 都复制传入配置；get 再返回独立副本。
因此修改一份目录不会修改注册表中的预设，也不会影响已经创建的 MyLLM。
在自己的目录副本上使用 `get_profile().add_models(...)` 或 `delete_model(...)` 后，
如需更新注册表，显式调用 `BaseProvider.register(catalogue, replace_existing=True)`。

`get_profile().to_dict()` 可导出包含全部模型的配置，之后通过
`ProviderProfile.from_dict()` 恢复，再交给 CustomProvider；字典格式见
[程序化重建与导出](configuration.md#从字典程序化重建)。

name 或 model_id 类型无效时，公共方法按各自约定抛出 TypeError / ValueError；
未知供应商、未知模型和重复注册抛出 ValueError。
create_llm 还可能传播 Profile 校验错误或缺少可选 SDK 的 ModuleNotFoundError。

## Chat hook 导入路径迁移

原 `my_llm.codec.openai.chat.prebuilt` 已迁至 `my_llm.prebuilt`，使用者需更新导入。
hook 实现按目标协议集中在 `my_llm.prebuilt.hooks.<protocol>`。
当前 Chat 的三个处理器位于 `my_llm.prebuilt.hooks.openai_chat`，名称和调用契约保持原样：

```python
from my_llm.prebuilt.hooks.openai_chat import (
    chat_semantic_loss_hook,
    move_tool_images_to_user_message,
    reasoning_content_feedback,
)
```

也可继续从 `my_llm.prebuilt` 导入同名处理器；两种导入方式返回相同函数。
直接导入处理器不会将其注册到现有实例。显式配置方法、修复范围、缓存和重试规则统一见
[Chat 预设 hook](../guides/semantic-loss.md#chat-预设-hook)。
