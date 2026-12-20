# 配置指南

`ProviderProfile` 描述连接和上游 API，`ModelProfile` 描述模型及覆盖项。
MyLLM 构造时按“协议默认值 → provider → model”解析为独立的 `ResolvedProfile`。
先按 `Model.protocol > Provider.protocol` 选择上游协议，再使用该协议的 Codec 默认值。
Model 的 `protocol=None` 继承 Provider；Model 明确配置协议时，Provider 可以不设置 `protocol`。
使用自定义协议时，先注册，再创建 MyLLM。协议实现见[开发指南](../guides/adding-protocol.md)。
generate 可通过 api_key 覆盖本次调用的密钥，不接受动态 provider/model 或其他连接参数。

```python
from my_llm import Attribute, Config, ModelProfile, MyLLM, InputParameter, ProviderProfile

llm = MyLLM(
    provider=ProviderProfile(
        protocol=Config(default_value="openai_responses"),
        timeout=Config(default_value=30),
        max_retries=Config(default_value=2),
        usage_mode=Config(default_value="native"),
    ),
    model=ModelProfile(
        model=Attribute(default_value="your-model"),
        max_tokens=InputParameter(
            path="$.max_output_tokens",
            default_value=2048,
        ),
    ),
    stdio_protocol="openai_chat",
)
```

同一 Provider 下的模型可以使用不同协议，并分别继承对应协议的参数路径：

```python
from my_llm import Attribute, Config, ModelProfile, ProviderProfile, resolve_profiles

provider = ProviderProfile(protocol=Config(default_value="openai_chat"))
chat_model = ModelProfile(model=Attribute(default_value="chat-model"))
responses_model = ModelProfile(
    model=Attribute(default_value="responses-model"),
    protocol=Config(default_value="openai_responses"),
)
chat = resolve_profiles(provider, chat_model)
responses = resolve_profiles(provider, responses_model)
assert chat.protocol == "openai_chat"
assert chat.parameter("max_tokens").path == "$.max_completion_tokens"
assert responses.protocol == "openai_responses"
assert responses.parameter("max_tokens").path == "$.max_output_tokens"
```

## 从字典程序化重建

已有普通配置字典时，可以用 `from_dict()` 创建 Provider 和 Model，省去手工构造
`Attribute`、`Config`、`InputParameter` 等包装对象。已有 Profile 时，可以用
`to_dict()` 输出完整字典，修改后再重建，也可以保存为 JSON 后恢复。
`from_dict()` 仍接受标准 `dataclasses.asdict()` 产生的 Python 字典。

两个入口的调用形式相同，都返回新实例：

```text
ProviderProfile.from_dict(data, *, protocol=None)
ModelProfile.from_dict(data, *, protocol=None)
provider.to_dict()
model.to_dict()
```

`data` 的键是 Profile 字段名，例如 `model`、`timeout`、`max_tokens`。
关键字参数 `protocol=` 提供补齐参数声明时使用的协议上下文，
与字典中的 `"protocol"` 字段有不同作用，见[独立重建 Model 时如何传协议](#独立重建-model-时如何传协议)。

### 先创建 Provider 和 Model，再交给 MyLLM

下面的例子创建使用 OpenAI Responses 协议的配置。`demo` 是模型 ID 占位值，
实际调用时替换为服务支持的模型 ID，并按[字段说明中的认证示例](#provider-与-model-字段)提供认证。
示例只创建配置和 MyLLM，不发送网络请求；需要已安装 `my-llm-py[openai]`。

```python
from my_llm import ModelProfile, MyLLM, ProviderProfile

provider_data = {
    "protocol": "openai_responses",
    "timeout": 30,
    "max_retries": 2,
}
model_data = {
    "model": "demo",
    "max_tokens": 2048,
    "supports_function_calling": True,
}

provider = ProviderProfile.from_dict(provider_data)
model = ModelProfile.from_dict(model_data, protocol=provider.protocol.default_value)
llm = MyLLM(provider=provider, model=model, stdio_protocol="openai_chat")

assert provider.timeout.default_value == 30
assert model.model.default_value == "demo"
assert model.max_tokens.default_value == 2048
assert model.max_tokens.path == "$.max_output_tokens"
assert model.protocol is None
```

这里自动完成了以下转换：

| 字典中的配置 | 得到的 Profile 字段 |
| --- | --- |
| `"protocol": "openai_responses"` | `Config(default_value="openai_responses")` |
| `"timeout": 30` | `Config(default_value=30)` |
| `"model": "demo"` | `Attribute(default_value="demo")` |
| `"max_tokens": 2048` | `InputParameter(path="$.max_output_tokens", default_value=2048)` |
| `"supports_function_calling": True` | `Config(default_value=True)` |

包装类型由 Profile 的字段声明决定，无需在字典中指定类型名。
参数的 `name` 和 `source` 也会自动绑定，例如 `max_tokens.name == "max_tokens"`、
`max_tokens.source == "input"`。读取配置值仍使用 `.default_value`。
Provider 与 Model 的全部可用字段见[字段说明](#provider-与-model-字段)。
创建后的 `llm` 按普通方式调用 [`generate`](api.md#await-myllmgenerate)；
`from_dict()` 本身只负责创建配置。

### 需要 comment、支持状态或自定义路径时，写声明字典

普通值简写适合只设置值的情况。如果还需要说明文字、参数路径等选项，
将该字段的值改成一个描述包装对象的字典：

```python
from my_llm import ModelProfile

model = ModelProfile.from_dict(
    {
        "model": {"default_value": "demo", "comment": "应用中使用的模型"},
        "max_tokens": {"default_value": 2048, "comment": "默认输出上限"},
        "supports_vision": {"default_value": True},
    },
    protocol="openai_responses",
)

assert model.model.comment == "应用中使用的模型"
assert model.max_tokens.path == "$.max_output_tokens"
assert model.max_tokens.comment == "默认输出上限"
```

`default_value` 表示包装对象保存的值。例如，`"max_tokens": 2048` 与
`"max_tokens": {"default_value": 2048}` 得到相同的参数声明。
声明字典本身不会作为一个整体发送给供应商。

| 字段所属类型 | 声明字典可写的选项 |
| --- | --- |
| Attribute，例如 model、max_context_window | default_value（必填）、comment |
| Config，例如 timeout、supports_vision | default_value（必填）、comment |
| InputParameter，例如 api_key、max_tokens | path、default_value、supports、comment |
| OutputParameter，例如 content、reasoning_content | path、default_value、supports、comment、event_type |

Parameter 的 `path` 可以从默认声明中补齐。补齐顺序是：先使用当前 Profile 类对此字段声明的默认参数，
没有时再查询所选协议的 Codec 默认参数，然后应用字典中给出的选项。
这会同时保留默认声明中的 supports、event_type 等信息。
例如默认 `supports=False` 的参数，仅提供 default_value 不会自动将其启用；
应在确认服务支持后显式设置 `supports=True`。

兼容服务需要不同字段位置时，可以直接给出完整参数声明：

```python
from my_llm import ProviderProfile

provider = ProviderProfile.from_dict({
    "protocol": "openai_chat",
    "max_tokens": {
        "path": "$.max_tokens",
        "default_value": 4096,
        "supports": True,
        "comment": "此服务使用旧式输出上限字段",
    },
})

assert provider.max_tokens.path == "$.max_tokens"
assert provider.max_tokens.default_value == 4096
```

**显式给出 path 后，该参数采用完整声明模式，其余选项使用包装类型自己的默认值。**
其中 default_value 默认 omit、supports 默认 True、输出 event_type 默认空字符串；
不会再从 Codec 中拼接这些选项。已有的包装对象也直接按构造函数规则使用，不再补齐。
参数路径及输出 event_type 的含义见[参数与行为配置](#参数与行为配置)。

### extra_body 等业务字典要放在 default_value 里面

字段值本身是字典时，`from_dict()` 会将它理解为上一节的“声明字典”。
所以 extra_body、extra_headers、reasoning_effort_mapping，以及参数的字典类型默认值，
都要用 `default_value` 再包一层：

```python
from my_llm import ProviderProfile

provider = ProviderProfile.from_dict({
    "protocol": "openai_responses",
    "extra_body": {"default_value": {"temperature": 0.5}},
    "extra_headers": {"default_value": {"X-App-Name": "example"}},
    "reasoning_enable": {
        "default_value": {"effort": "medium", "summary": "detailed"},
    },
})

assert provider.extra_body.default_value == {"temperature": 0.5}
assert provider.reasoning_enable.path == "$.reasoning"
```

例如 `"extra_body": {"temperature": 0.5}` 会报错，因为 temperature
不是 Config 的构造选项。应写成示例中的
`"extra_body": {"default_value": {"temperature": 0.5}}`。

### 独立重建 Model 时如何传协议

只设置模型 ID 时，不需要知道 Provider 的协议：
`ModelProfile.from_dict({"model": "demo"})` 即可。
如果还要把 `"max_tokens": 2048` 这样的简写变成参数声明，就需要知道对应的参数路径。
可以通过以下两种方式提供协议：

```python
from my_llm import ModelProfile

# 用法一：模型将继承 Provider 的协议；这里只传入重建时所需的上下文。
inherited = ModelProfile.from_dict(
    {"model": "demo", "max_tokens": 2048}, protocol="openai_responses"
)
assert inherited.protocol is None
assert inherited.max_tokens.path == "$.max_output_tokens"

# 用法二：模型自己指定协议，之后也会覆盖 Provider 的协议。
explicit = ModelProfile.from_dict({
    "model": "demo",
    "protocol": "openai_responses",
    "max_tokens": 2048,
})
assert explicit.protocol.default_value == "openai_responses"
```

关键字参数 `protocol=` 只参与重建，不会写进返回模型的 `protocol` 字段。
字典里的 `"protocol"` 则是模型自身的配置。模型自己的协议优先于传入的上下文；
扩展子类声明的默认协议也算自身配置。字典显式给出 `"protocol": None` 时继承上下文。

如果既没有可用的默认参数，也没有协议上下文，就要自行给出 path，例如
`ModelProfile.from_dict({"model": "demo", "max_tokens": {"path": "$.max_output_tokens", "default_value": 2048}})`。
仅写 `ModelProfile.from_dict({"model": "demo", "max_tokens": 2048})` 会因无法补齐 path 而报错。

上下文在重建时就会确定参数路径。后续若把模型交给另一种协议的 Provider，
已有路径不会自动更换；应按目标协议重新重建模型，或在模型中明确配置协议。

### 把多个模型一起放进 Provider.models

Provider 可以包含模型目录。目录中的字典会自动恢复为 ModelProfile，
并取得 Provider 的协议上下文，因此无需逐个传入 `protocol=`：

```python
from my_llm import MyLLM, ProviderProfile

provider = ProviderProfile.from_dict({
    "protocol": "openai_chat",
    "models": [
        {"model": "chat-model", "max_tokens": 1024},
        {
            "model": "responses-model",
            "protocol": "openai_responses",
            "max_tokens": 2048,
        },
    ],
})

chat, responses = provider.list_models()
assert chat.model.default_value == "chat-model"
assert chat.protocol is None
assert chat.max_tokens.path == "$.max_completion_tokens"
assert responses.protocol.default_value == "openai_responses"
assert responses.max_tokens.path == "$.max_output_tokens"

# 目录不自动选模型，创建 MyLLM 时仍须显式传入所选 ModelProfile。
llm = MyLLM(provider=provider, model=responses, stdio_protocol="openai_chat")
assert llm.resolved_profile.protocol == "openai_responses"
```

若目录本身需要说明文字，可以将上面的列表放入
`"models": {"default_value": [...], "comment": "可选模型"}`。
目录也可以混用已有 ModelProfile 实例和模型字典；已有实例会复用。
from_dict 不会根据模型 ID 查询或推断视觉、工具调用、上下文窗口等模型能力，
这些值仍由配置显式给出或采用字段默认值。

### None、omit 和 default_value 里的空值如何选择

下面以基础 ModelProfile 的 max_tokens 为例。字段层面的继承或禁用，
与参数默认值本身为空，是不同配置：

| 字典里的写法 | 得到的 model.max_tokens | 含义 |
| --- | --- | --- |
| 不写 max_tokens，或 `"max_tokens": None` | None | 继承 Provider / 协议默认参数声明 |
| `"max_tokens": omit` | omit | 禁用此参数声明的自动应用 |
| `"max_tokens": "omit"` | omit | 与上面相同，适合 JSON 等文本配置 |
| `"max_tokens": {"default_value": None}` | InputParameter，default_value 为 None | 保留参数声明，缺值时使用实际空值 |
| `"max_tokens": {"default_value": omit}` | InputParameter，default_value 为 omit | 保留参数声明，不补默认 token 值 |

后两种写法仍需通过协议上下文补齐 path，或自行提供 path。具体写法如下：

```python
from my_llm import ModelProfile, omit

disabled = ModelProfile.from_dict({"model": "demo", "max_tokens": omit})
explicit_null = ModelProfile.from_dict(
    {"model": "demo", "max_tokens": {"default_value": None}},
    protocol="openai_responses",
)
assert disabled.max_tokens is omit
assert explicit_null.max_tokens.default_value is None
assert explicit_null.max_tokens.path == "$.max_output_tokens"
```

Config 的 `{"default_value": None}` 同样表示实际空值。
Attribute 则须满足对应字段的值类型要求，例如模型 ID 必须是非空字符串。
字段禁用与单次请求省略的完整规则见[继承、默认值和省略](#继承默认值和省略)。

### 在 JSON 配置里用字符串 "omit" 表示省略

`from_dict()` 会将精确的小写字符串 `"omit"` 转为公共 `omit` 对象。
支持字段值本身、包装字典中的 default_value，以及 default_value 内嵌套的字典、列表、元组。
因此不需要为 JSON 配置编写自定义的省略标记解析：

```python
import json

from my_llm import ModelProfile, omit

config_json = '''{
    "model": "demo",
    "max_tokens": "omit",
    "reasoning_enable": {"default_value": "omit"},
    "extra_body": {"default_value": {"remove_this_option": "omit"}}
}'''
model = ModelProfile.from_dict(json.loads(config_json), protocol="openai_responses")

assert model.max_tokens is omit
assert model.reasoning_enable.default_value is omit
assert model.extra_body.default_value["remove_this_option"] is omit
```

字段值 `"omit"` 禁用整个声明；`{"default_value": "omit"}` 保留包装对象，
只把其中的默认值设为 omit。两者的区别与上一节的 Python omit 写法相同。
`"Omit"`、`" omit"`、`"omit "` 都是普通字符串，不会转为省略标记。

转换仅针对配置值。字典键，以及声明中的 comment、path、event_type 等信息保留原样，
例如 `{"default_value": "omit", "comment": "omit"}` 中，默认值变为 omit，说明文字仍是字符串。
模型目录中的每个模型也按这些规则解析，目录 comment 不受影响。
已经构建好的包装对象和模型实例按原构造规则使用，不重新解析其内部字符串。

`"omit"` 是字段值和 default_value 业务值中的保留字符串，不能同时表示这些位置的普通文本。
直接使用 Python `omit` 对象仍然有效。

### 用 to_dict 输出完整配置

`ProviderProfile.to_dict()` 和 `ModelProfile.to_dict()` 不需要参数，返回独立的完整配置快照。
结果包含当前实例的全部 dataclass 字段，包括未设置的 None、字段默认值、扩展子类字段、
模型目录，以及包装对象中的 comment、path、supports、event_type、name、source 等信息。
ClassVar（例如 ModelProfile.supported_roles）不输出。

下面创建一个只有模型 ID 和禁用思考路由设置的 Model，并输出完整结果：

```python
import json

from my_llm import ModelProfile

model = ModelProfile.from_dict({"model": "demo", "reasoning_enable": "omit"})
data = model.to_dict()
assert data["reasoning_enable"] == "omit"
print(json.dumps(data, ensure_ascii=False, indent=2))
```

ModelProfile 的完整输出如下；None 输出为 JSON null，omit 对象输出为 JSON 字符串 `"omit"`：

```json
{
  "protocol": null,
  "extra_headers": null,
  "extra_body": null,
  "reasoning_effort_mapping": null,
  "max_tokens": null,
  "content": null,
  "reasoning_content": null,
  "feedback_reasoning_item": null,
  "reasoning_enable": "omit",
  "reasoning_effort": null,
  "should_feedback_reasoning_item": null,
  "model": {
    "default_value": "demo",
    "comment": null
  },
  "max_context_window": {
    "default_value": 256000,
    "comment": null
  },
  "supports_function_calling": null,
  "supports_vision": null,
  "supports_message_name": null
}
```

ProviderProfile 可以用相同方式导出。下面设置应用层 Provider 标识、上游协议和连接选项：

```python
import json

from my_llm import ProviderProfile

provider = ProviderProfile.from_dict({
    "provider": "example-provider",
    "protocol": "openai_responses",
    "timeout": 30,
    "max_retries": 2,
})
print(json.dumps(provider.to_dict(), ensure_ascii=False, indent=2))
```

ProviderProfile 的完整输出如下：

```json
{
  "protocol": {
    "default_value": "openai_responses",
    "comment": null,
    "name": "protocol"
  },
  "extra_headers": null,
  "extra_body": null,
  "reasoning_effort_mapping": null,
  "max_tokens": null,
  "content": null,
  "reasoning_content": null,
  "feedback_reasoning_item": null,
  "reasoning_enable": null,
  "reasoning_effort": null,
  "should_feedback_reasoning_item": null,
  "provider": {
    "default_value": "example-provider",
    "comment": null
  },
  "base_url": null,
  "api_key": null,
  "timeout": {
    "default_value": 30,
    "comment": null,
    "name": "timeout"
  },
  "max_retries": {
    "default_value": 2,
    "comment": null,
    "name": "max_retries"
  },
  "supports_stream": null,
  "usage_mode": null,
  "models": null
}
```

provider 是 `Attribute[str]`，因此与 model 一样输出 default_value 和 comment；
protocol、timeout、max_retries 是 Config，还会输出绑定的 name。
如果输入省略 provider，默认采用协议名。
本例未设置模型目录，所以 models 为 null；设置后，该字段会输出
`{"default_value": [完整的 ModelProfile 字典, ...], "comment": null}`。

“完整”指当前 Profile 本身的所有字段，不是 Provider、Model 与 Codec 合并后的配置。
例如上面的 max_tokens 仍是 None，不会被替换成协议默认参数；导出过程也不查询 Codec。
已配置的 api_key 也会输出，即使该字段在 repr 中被隐藏。

### 已有 Profile 转成字典，修改后再重建

`to_dict()` 会将每个 omit 对象转为字符串 `"omit"`，包括嵌套模型和业务字典中的标记。
对于业务值本身可由 JSON 表示的配置，可以直接执行“导出 → 修改 → JSON 编码 → 解码 → 重建”：

```python
import json

from my_llm import ProviderProfile

original = ProviderProfile.from_dict({
    "protocol": "openai_responses",
    "models": [{"model": "demo", "max_tokens": 2048}],
})
snapshot = original.to_dict()

# to_dict 产生的是完整包装结构，所以这里修改的是 default_value。
snapshot["models"]["default_value"][0]["max_tokens"]["default_value"] = 4096
config_json = json.dumps(snapshot, ensure_ascii=False)
rebuilt = ProviderProfile.from_dict(json.loads(config_json))

assert original.list_models()[0].max_tokens.default_value == 2048
assert rebuilt.list_models()[0].max_tokens.default_value == 4096
assert rebuilt is not original
```

to_dict 返回的嵌套字典、列表等可变数据与原 Profile 隔离，可以直接修改快照。
自定义 dataclass 值也会展开为字典，其他自定义对象按 deepcopy 规则复制；
如果业务值包含 JSON 不支持的对象，仍需应用自行提供对应编码方式。
恢复快照时，name / source 会按当前字段声明重新绑定，不必手动删除。

from_dict 不修改输入字典。需要将字符串标记转换成 omit 时，会创建包含改动的容器；
没有发生转换的嵌套业务值仍按普通构造函数规则共享。
标准 asdict 的结果也可以传给 from_dict，但其中的 omit 仍是 Python 对象；
需要包含字符串省略标记的导出配置时，使用 to_dict。

### 扩展 Profile 使用自己的 from_dict

扩展类也继承此方法。通过子类调用会返回子类实例，并识别子类新增字段；
参数缺少 path 时，还会优先使用子类为该字段声明的默认参数：

```python
from dataclasses import dataclass, field

from my_llm import Attribute, InputParameter, ModelProfile


@dataclass(kw_only=True)
class AppModel(ModelProfile):
    label: Attribute[str] | None = None
    vendor_budget: InputParameter[int] = field(
        default_factory=lambda: InputParameter(
            path="$.extra_body.vendor_budget", default_value=256
        )
    )


model = AppModel.from_dict({"model": "demo", "label": "展示名称", "vendor_budget": 512})
assert isinstance(model, AppModel)
assert model.label.default_value == "展示名称"
assert model.vendor_budget.path == "$.extra_body.vendor_budget"
assert model.vendor_budget.default_value == 512
assert AppModel.from_dict(model.to_dict()) == model
```

调用 `ModelProfile.from_dict()` 只识别基础 ModelProfile 的字段，
不能根据字典内容自动选择 AppModel。扩展类的字段声明规则见[继承扩展 Profile](#继承扩展-profile)。

### 出错时检查什么

| 情况 | 处理方式 |
| --- | --- |
| 字段名拼错、缺少必填 model，或声明字典含未知选项 | 抛出 ConfigurationError；核对字段名和本节的声明选项表 |
| 参数没有 path，也无法从类或协议默认声明中补齐 | 抛出 ConfigurationError；传入正确协议上下文，或显式配置 path |
| 查询默认参数时使用了未注册或不可用协议 | 抛出 UnsupportedProviderError；核对协议名，自定义协议先注册 |
| 补齐参数所需的可选 SDK 未安装 | 抛出 ModuleNotFoundError；安装对应的 openai / anthropic 扩展依赖 |

from_dict 负责恢复配置结构，完整字段类型、连接值和协议约束由 MyLLM / MyCodec 业务入口校验。
因此，成功重建并不代表目标服务接受这些参数值。

## 参数与行为配置

以下类型均可从 `my_llm` 导入，`Attribute`、`Parameter` 与 `Config` 都是可变的 kw_only dataclass：

| 类型 | 字段 | 职责 |
| --- | --- | --- |
| `Attribute[T]` | default_value、comment=None | 保存 Profile 自身的数据；校验类型，但不进入配置快照、参数绑定或 SDK 请求 |
| `Parameter[T]` | path、default_value=omit、supports=True、comment=None | 参数公共基类；Profile 字段使用下面的具体方向类型 |
| `InputParameter[T]` | 继承 Parameter；source 固定为 input | 路由请求或连接参数 |
| `OutputParameter[T]` | 继承 Parameter；source 固定为 output；event_type="" | 从指定输出事件及路径读取值 |
| `Config[T]` | default_value、comment=None；name 由 Profile 固定 | 控制 Encoder / Decoder / Transport 的代码行为或 SDK 连接 |
| `Omit` / `omit` | 显式省略标记 | 不依赖任何 SDK 的 Omit，复制保持标记身份 |

`Parameter.name`、`Parameter.source` 和 `Config.name` 不接受构造参数。
Profile 初始化时绑定字段名；source 由 InputParameter / OutputParameter 类型固定。
同名参数在各层须保持相同方向和作用范围，不能把已绑定的包装对象移用到另一个字段。
`comment` 可用于展示说明。Parameter 与 Config 的 default_value 都支持 None 和 omit。
Attribute 的 default_value 按声明的类型校验，不参与各层配置合并；通过 `.default_value` 读取其数据。
`Parameter(supports=False, ...)` 会将 default_value 强制设为 omit，并停止自动读取或写入（包括块起始和最终快照中的可见字段）。
请求使用配置声明不支持的字段时，由 Decoder 记录语义损失并交给 raise / ignore / hook 策略处理；
原生请求中显式提供的对应字段同样受支持状态约束。

ProviderProfile、ModelProfile、ProtocolDefaults 共享 `Profile` 基类的三个成员获取方法：

| 方法 | 返回内容 |
| --- | --- |
| `get_attributes()` | 所有声明为 Attribute 的字段 |
| `get_configs()` | 所有声明为 Config 的字段 |
| `get_parameters()` | 所有声明为 Parameter 的字段，包括 supports=False 的参数 |

每次返回按声明顺序排列的新字典，键为字段名，值为原始 wrapper、None 或 omit，不展开 default_value。
分类依据字段声明，包含继承字段，排除 ClassVar；这些方法只枚举当前实例，不解析其他 Profile 层。
返回字典的增删不影响 Profile，其 wrapper 和嵌套数据仍由原实例持有。

```python
from my_llm import Attribute, Config, ModelProfile, ProviderProfile

provider = ProviderProfile(protocol=Config(default_value="openai_chat"))
model = ModelProfile(model=Attribute(default_value="demo"))
assert provider.get_configs()["protocol"] is provider.protocol
assert provider.get_parameters()["max_tokens"] is None
assert model.get_attributes()["model"].default_value == "demo"
```

`extra_body` / `extra_headers` 保留 Config，控制请求字段组的组装与合并：extra_body 在 Anthropic 对应根字段组，Chat / Responses 对应 SDK overlay 组。
单个需要指定 path 路由的业务参数使用 Parameter。

| source | 参数来源 | 例子 |
| --- | --- | --- |
| `output` | 从接口返回的指定位置读取值，编码到中间态 | content、reasoning_content、feedback_reasoning_item |
| `input` | 将中间态或生成选项翻译为接口请求，在指定位置应用参数 | max_tokens、reasoning_enable、reasoning_effort |

output 参数不会注入请求；input 参数不会被用来读取响应。
`Parameter` 声明字段位置，不会自动实现新的消息语义；新增消息语义需要开发对应协议实现。

## 继承、默认值和省略

Profile 的参数字段使用 `InputParameter[T] | Omit | None` 或 `OutputParameter[T] | Omit | None`，行为字段使用 `Config[T] | Omit | None`。
`protocol` 使用 `Config[Protocol] | None`，不接受 `omit`，最终必须是已注册协议名。

| 配置 | 含义 |
| --- | --- |
| 字段未传或为 None | 继承上一层完整声明 |
| 字段为 omit | 禁用该声明；参数不再自动读取或写入，手动提供的原生请求字段保留 |
| Parameter(default_value=None, ...) | 仅在目标字段缺失时使用实际值 None |
| Parameter(default_value=omit, ...) | 字段缺失时不补值；已经存在的值仍保留 |
| Config(default_value=None, ...) | 将行为配置值设为实际的 None |

**普通字段的 default_value 仅补缺，目标字段存在时（包括 None）保留原值。**
显式 token 控制、reasoning_enable 的配置生成值、reasoning_effort 的映射结果覆盖同路径的原生字段，生成控制值保持最高优先级。
显式 generate 控制参数和由行为配置生成的控制值优先于参数默认值。
`generate(max_tokens=omit)` 删除该请求的 token 目标键；这与禁用 Profile 的参数声明不同。

Parameter 整体覆盖，路径、支持状态、默认值及输出 event_type 作为一份声明更新，不与上一层分别拼接。
Config 字典按键合并，嵌套值整体替换，字典中的 omit 删除该键。
Profiles 是可变 dataclass，可直接重新赋值字段，也可使用 `dataclasses.replace()` 创建新配置。
`from my_llm import merge_profiles` 可合并两个具体类型相同的 Profile：
`merge_profiles(older, newer)` 返回独立副本，`None` 继承旧值，`omit` 禁用字段，
其他新值整体替换旧字段（包括 Config 字典），旧字段为 `None` 或 `omit` 也不阻止覆盖。
返回结果与两个输入的嵌套可变数据隔离。
重新赋值 Config 或 Parameter 后，调用 `__post_init__()` 绑定声明身份，再创建 MyLLM。
MyLLM 构造时隔离配置的嵌套可变数据；请求只在需要独立所有权的边界复制数据。

`resolve_profiles(provider, model)` 返回可传入构造函数的独立配置快照；初始化不计算配置哈希。
Provider 的 `provider: Attribute[str]` 默认采用协议名，可显式指定应用层标识。
实例复用和不同会话的缓存隔离由应用层负责；`llm.clear_cache()` 清空当前实例的消息翻译历史和批次去重状态。
接口细节见 [MyLLM API](api.md)。

```python
from my_llm import (
    Attribute,
    Config,
    ModelProfile,
    InputParameter,
    ProviderProfile,
    omit,
    resolve_profiles,
)

provider = ProviderProfile(
    protocol=Config(default_value="openai_chat"),
    extra_body=Config(default_value={"a": 1, "b": 2}),
    max_tokens=InputParameter(
        path="$.max_completion_tokens",
        default_value=4096,
    ),
)
model = ModelProfile(
    model=Attribute(default_value="demo"),
    extra_body=Config(default_value={"a": 3, "b": omit}),
    max_tokens=None,  # 继承 provider 的整份 InputParameter
)
resolved = resolve_profiles(provider, model)
assert resolved.get("extra_body") == {"a": 3}
assert resolved.get("max_tokens") == 4096
assert resolved.parameter("max_tokens").path == "$.max_completion_tokens"
```

`ResolvedProfile.get(field)` 返回声明的 default_value，保留实际 None；缺失或 omit 使用调用时的默认值。
`parameter(field, source=...)` 返回对应 Parameter，字段被禁用、supports=False 或来源不符时返回 None。

## 统一参数路径

路径维持 `$.` 前缀、点分键和非负数值索引的语义。
生成参数的 `$` 表示 SDK 方法的 `**parameters` 解包字典根目录；例如 `$.reasoning.effort` 指根参数 reasoning 内的 effort，
`$.extra_body.vendor_options.enabled` 指 SDK 正式 extra_body 入口内的扩展字段。
output 参数从接口返回对象的根部按同样的路径语法读取。
键名支持连字符，例如 `$.extra_headers.x-api-key`。路径不接受省略 `$.` 的写法，也不使用事件类型字符串充当路径。
`OutputParameter.event_type` 为非空字符串时，Encoder 按输出对象的 `type` 精确匹配事件；Chat 对象没有 `type` 时使用 `object`。
空字符串沿用协议原生事件分类，包括 Responses 的 summary / raw reasoning 两类 delta。
只有匹配事件才会读取路径或应用缺失默认值；历史消息和协议原生最终快照仍按原生结构解析，不按 event_type 过滤。
该字段配置 SDK 解析后的事件类型；不会修改 HTTP SSE 的传输或请求参数。

例如通过 Responses 协议读取兼容服务的原始思考事件：

```python
from my_llm import OutputParameter, ProviderProfile

provider = ProviderProfile(
    reasoning_content=OutputParameter(
        event_type="response.reasoning_text.delta",
        path="$.delta",
    ),
)
```

| 协议 | max_tokens（input） | content（output） | reasoning_content（output） |
| --- | --- | --- | --- |
| openai_chat | `$.max_completion_tokens` | `$.choices[0].delta.content` | `$.choices[0].delta.reasoning_content` |
| openai_responses | `$.max_output_tokens` | `$.delta` | `$.delta` |
| anthropic | `$.max_tokens` | `$.delta.text` | `$.delta.thinking` |

`feedback_reasoning_item` 独立选择原生回传项，流式完整项和聚合结果由对应 codec 读取：

| 协议 | feedback_reasoning_item（output 默认路径） | 保存内容 |
| --- | --- | --- |
| openai_chat | `$.choices[0].delta.reasoning_content` | 原始思维文本 |
| openai_responses | `$.item` | 完整原生 reasoning item |
| anthropic | `$.content_block` | 完整 thinking / redacted_thinking block |

Responses 的提取上下文统一为 `{"item": native_reasoning_item}`，适用于历史、流式 item.done 和最终快照。
自定义路径可用 `$.item.encrypted_content` 等 item 内路径；事件的同级字段不在该上下文内。
默认提取完整 item 才能原样回传，改为局部值时应由调用方确认接口是否接受。

`None` 继承提取声明；该字段不产生公开流式 delta。`omit` 当前仍可能触发原生提取及输出语义损失，
按用户决定保留实现，详见[已知问题](../reviews/2026-11-29-stream-result-semantics.md#输出路径的-omit-行为保留为已知问题)。
`should_feedback_reasoning_item` 决定下一轮是否回传及回传范围，可见 `reasoning_content` 独立控制。

Chat 的 reasoning_content 是兼容服务扩展；Responses 仍按标准事件类型区分文本和思考。
修改路径不会改变协议事件类型的含义，也不会更改 Decoder 输出的标准字段位置。

## Provider 与 Model 字段

| 字段 | 归属 / 说明 |
| --- | --- |
| `provider` | Provider Attribute[str]；应用层标识，默认采用协议名；不进入 SDK 请求 |
| `protocol` | Provider / Model Config[Protocol]；默认 None，Model 优先；最终协议决定选用哪一份 Codec 默认值 |
| `base_url` | Provider Config；默认继承 SDK 配置 |
| `api_key` | InputParameter；配置连接密钥的传递位置，default_value 默认为 omit，不出现在 repr |
| `timeout` / `max_retries` | Provider Config；正秒数 / 非负整数，默认使用 SDK 配置 |
| `supports_stream` | Provider Config；默认 True，False/omit 不支持，因为两种返回模式均使用上游流 |
| `usage_mode` | Provider Config；默认 none；可选值由协议 Decoder.usage_modes 声明，不兼容的非空模式在 Decoder 记录语义损失 |
| `models` | Provider Attribute[list[ModelProfile]]；可选模型目录，生成仍须显式选择模型 |
| `model` | Model Attribute[str]；必填非空模型 ID；解析后作为请求模型名使用 |
| `max_context_window` | Model Attribute[int]；默认 256000，仅描述性整数元数据，不截断输入或限制输出 |
| `reasoning_enable.supports` | Parameter；默认 True；False 时请求开启思考及所有思考内容均记录为不支持的语义损失 |
| `supports_function_calling` | Model Config；默认 False；不支持时工具定义、调用和结果记录语义损失 |
| `supports_vision` | Model Config；默认 False，不支持时翻译会移除图片并标记语义损失，默认抛出 SemanticLossError；包括工具结果中的图片 |
| `supports_message_name` | Model Config；默认 True，False/omit 时移除消息 name 并记录语义损失 |

`ModelProfile.supported_roles` 是固定类属性。
Provider 的 `add_models(ModelProfile | list[ModelProfile])` 按 ID 更新并保留顺序；
`list_models()` 返回列表副本，`delete_model(list[str])` 忽略不存在的 ID。
模型字符串不会触发 catalogue 查找。

`stdio_protocol` 属于 MyLLM，决定输入输出协议。SDK 客户端和响应流均按请求创建、关闭。

`api_key` 在创建 SDK 客户端时应用，其路径指向连接参数组：`$.api_key` 使用 SDK 密钥参数，
`$.extra_headers.<头名>` 使用指定认证头。Decoder 将请求头映射到 SDK 的 default_headers；
密钥不会作为生成参数写入请求体。
`generate(api_key="call-key")` 使用同一声明的路径覆盖本次调用的认证值；未传或 `None` 继承 Profile，
`omit` 删除本次连接参数中的对应值，不修改 Profile。声明被禁用或不支持时，不能传入显式密钥。
SDK 仍可从环境变量读取密钥。每次 generate 独立创建客户端，响应正常结束、提前关闭、异常或取消时均释放客户端。
流式调用在开始消费时创建，尚未消费就关闭的流不会创建客户端。
配置值是完整字符串，Authorization 的 Bearer 前缀也由配置显式提供：

```python
from my_llm import Config, InputParameter, ProviderProfile

sdk_key = ProviderProfile(
    protocol=Config(default_value="anthropic"),
    api_key=InputParameter(
        path="$.api_key",
        default_value="your-api-key",
    ),
)
header_key = ProviderProfile(
    protocol=Config(default_value="anthropic"),
    api_key=InputParameter(
        path="$.extra_headers.Authorization",
        default_value="Bearer your-api-key",
    ),
)
```

标准声明的 default_value 为 omit；Provider 的 None 继承协议声明，omit 禁用声明。
默认路径为 `$.api_key`。显式 extra_headers 中的同名头优先，
generate 的 extra_headers 继续按现有规则覆盖。
省略密钥不会改变 SDK 自身的环境变量读取与认证要求。
例如 Anthropic SDK 的 header 认证检查使用 `Authorization` 或 `X-Api-Key`，应按该大小写配置。

## Provider / Model 共享覆盖项

两者继承公开的 `OverridableProfile`，共享如下声明：

| 字段 | 类型 / 说明 |
| --- | --- |
| `protocol` | Config[Protocol]；Model 覆盖 Provider，None 继承；最终必须明确指定已注册协议名，不接受 omit |
| `extra_headers` / `extra_body` | Config；请求头及协议原生生成参数，按键合并 |
| `max_tokens` | InputParameter；正整数输出上限，标准缺失默认值 omit |
| `content` | OutputParameter；文本位置及缺失时默认值，标准缺失默认值 omit |
| `reasoning_content` | OutputParameter；思考内容位置及缺失时默认值，标准缺失默认值 omit |
| `reasoning_enable` | InputParameter；开启思考的参数位置及缺失时默认值 |
| `reasoning_effort` | InputParameter；强度位置及缺失时默认值 |
| `reasoning_effort.supports` | Parameter；Responses 默认 True，其他默认 False |
| `reasoning_effort_mapping` | Config；none/low/medium/high/xhigh/max 的映射，映射项 None/omit 禁用对应级别 |
| `feedback_reasoning_item` | OutputParameter[Any]；各协议自主定义默认提取路径，保存原始回传项；None 继承，omit 禁用 |
| `should_feedback_reasoning_item` | Config[Literal["when_tool_calls", "always", "none"]]；所有内置协议默认 always；回传工具调用消息中的思考、全部历史思考或不回传；omit 等同 none |

回传策略只决定哪些历史思考进入请求，被策略排除的思考不记录语义损失。
`reasoning_enable.supports=False` 表示模型不支持思考，所有思考内容均记录为不支持的语义损失，
与回传策略无关。模型本次生成思考的开关和响应输出分别由对应 Parameter 控制。
`when_tool_calls` 按完整 assistant 消息判断，包括 Responses 拆开的 reasoning / message / function_call 项；
保留下来的原生签名和加密内容仍须满足目标协议的表达约束。

generate 的显式 max_tokens 覆盖 Profile 默认，omit 删除该请求目标键。
max_tokens 声明的 default_value=omit 时不制造 token 参数；Anthropic 仍要求提供有效 max_tokens。
路径不能覆盖 model、messages、tools 等库管理结构。

reasoning_enable=omit 只关闭该自动路由，仍可独立使用 reasoning_effort；
reasoning_enable.supports=False 才表示模型不支持 reasoning，请求开启思考时同样记录语义损失。
开启 reasoning 时才应用 reasoning_enable；支持强度时，映射结果写入 reasoning_effort 的路径，覆盖该参数的默认值。
未传入 reasoning（None）且 reasoning_effort="none" 时，保留 extra_body 中的原生默认推理配置。
显式 reasoning=False 则清除已声明路径上的开启配置；若支持 reasoning_effort 路由，
把 reasoning_effort_mapping["none"] 写入该路径，覆盖 Profile 和调用的原生值。
Chat 的 reasoning_enable 使用原生 reasoning_effort 路径时，即使未启用强度路由，
关闭也明确发送 reasoning_effort="none"；自定义开启路径只按其声明清除，不猜测原生禁用值。
关闭映射与开启配置共用同一对象时保留其余字段，例如 Responses 的 reasoning.summary。
不可用的 none 映射按语义损失策略处理；reasoning=False 与非 none 的强度冲突。
各协议默认值由 Codec 声明：Chat 使用 medium，Responses 使用 effort=medium、summary=detailed；
Anthropic 使用 enabled 与 budget_tokens=1024。
Anthropic 的预算必须小于 max_tokens。模型支持的强度由具体协议和配置决定。

## 兼容服务配置

下面的兼容 Chat 服务将启用思考的参数发往 extra_body.thinking，
从响应 delta.vendor_reasoning 读取思考内容，并将输出上限发往旧式 max_tokens：

```python
from my_llm import Config, InputParameter, OutputParameter, ProviderProfile, omit

compatible = ProviderProfile(
    protocol=Config(default_value="openai_chat"),
    should_feedback_reasoning_item=Config(default_value="always"),
    reasoning_enable=InputParameter(
        path="$.extra_body.thinking",
        default_value={"type": "enabled"},
    ),
    reasoning_content=OutputParameter(
        path="$.choices[0].delta.vendor_reasoning",
        default_value=omit,
    ),
    max_tokens=InputParameter(
        path="$.max_tokens",
        default_value=4096,
    ),
)
```

name/source 固定，展示说明通过 comment 提供。reasoning_enable 与 reasoning_effort 的支持状态分别在对应 Parameter.supports 中声明。
覆盖路径时显式提供该参数的 default_value 和 supports，避免位置与默认值从不同层隐式拼接。

## 继承扩展 Profile

ProviderProfile、ModelProfile、ProtocolDefaults 均支持 dataclass 继承扩展。
新增参数字段通过 InputParameter / OutputParameter 固定 source；若重写 __post_init__，须调用 super().__post_init__() 完成身份绑定。
新业务参数声明 `InputParameter[T] | Omit | None` 或 `OutputParameter[T] | Omit | None`，新分支控制声明 `Config[T] | Omit | None`。
只供应用或 Profile 使用的数据声明为 `Attribute[T]`，例如展示名称或标签；
扩展字段按声明类型参与解析，解析时检查类型、路径和 source。

```python
from dataclasses import dataclass, field

from my_llm import Config, Omit, InputParameter, ProviderProfile


@dataclass(kw_only=True)
class CompatibleProvider(ProviderProfile):
    vendor_budget: InputParameter[int] | Omit | None = field(
        default_factory=lambda: InputParameter(
            path="$.extra_body.vendor_budget",
            default_value=256,
            comment="仅在请求未提供该字段时使用",
        ),
    )
    vendor_mode: Config[bool] | Omit | None = field(
        default_factory=lambda: Config(default_value=True)
    )


provider = CompatibleProvider()  # 使用扩展类声明的预算配置
```

以上 `vendor_budget` 按路径进入请求，不需要另外编写默认值注入逻辑。
新增 output 参数或 Config 只声明取值或行为选项，其业务含义仍须由协议实现支持。
Model 不必重复声明 Provider 的扩展字段即可继承其解析结果；ProtocolDefaults 子类的新字段也自动加入解析。

连接 Parameter 通过 dataclass 字段 metadata 声明 scope="client"；内置 `api_key` 已设置。
其余 input Parameter 默认属于 request，解析器一次完成分类，不根据字段名称在过滤器中排除认证参数。
例如给认证字段使用不同名称：

```python
from dataclasses import dataclass, field

from my_llm import InputParameter, ProviderProfile


@dataclass(kw_only=True)
class HeaderProvider(ProviderProfile):
    authentication: InputParameter[str] = field(
        default_factory=lambda: InputParameter(
            path="$.extra_headers.x-auth", default_value="offline-token"
        ),
        metadata={"scope": "client"},
    )
```

该声明进入客户端认证参数，不进入 SDK 请求参数；连接路径沿用 `$.api_key` 或 `$.extra_headers.<头名>`。
连接配置及 SDK 映射在 MyLLM 构造时准备，请求 body、headers、生成控制在每次调用时准备。
`ResolvedProfile.request_parameters` 保存请求声明，`connection` 保存已验证连接快照；均按实例只读使用。

独立自定义协议沿用同一流程，见[接入指南](../guides/adding-protocol.md)。

## SDK 参数与协议字段

翻译后的请求按协议字段规则过滤，再传给官方 SDK。
`$` 根参数必须符合 SDK 方法签名；兼容字段使用 SDK 已提供的 extra_body 等正式扩展入口，
声明一个路径不会为 SDK 增加新的调用参数。
路径声明也不会新增原生 Codec / Decoder 的结构变体。例如将 Anthropic 的 thinking.type 改为 vendor，
仍会受到本项目原生 Decoder 的标准结构校验；需要扩展对应 Codec / Decoder 实现该变体。
这属于本项目的协议语义约束，SDK 的类型注解本身不代表运行时必然拒绝该值。
SDK 正式 extra_body 等开放字典可以承载自定义数据。
Profile.extra_body 在 Chat / Responses 中对应 SDK extra_body；Anthropic 使用原生请求参数。
SDK 不提供的扩展入口不能通过虚构根参数补出。

各协议的消息和工具对应以下请求字段：

| 协议 | 消息路径 | 工具路径 |
| --- | --- | --- |
| Chat | messages | tools |
| Responses | input | tools |
| Anthropic | messages | tools |

结构化协议字段按 SDK 类型过滤；已识别的 dict / Any 开放字段保留内部应用键值，
例如工具参数、结果对象、JSON Schema 及 extra_body。
SDK 的 extra="allow" 不会自动赋予翻译层未知字段保留能力。
Schema 缓存保存类型规则，不保存 Profile、请求值或输入字段样本，详见[缓存设计](../design/schema-filter-cache.md)。

## 跨协议请求的处理边界

Encoder / Decoder 只读取并构造标准协议及 Profile 明确声明的已支持字段。
标准协议不存在、配置未声明的字段直接跳过，不读取、不校验，也不逐项遍历检测未知字段。
开放字典内部应用数据随其已识别的外层字段保留，不保存原始对象或跨协议恢复记录。
跨协议来回翻译不保证无损，详见[翻译字段边界](../design/translation-boundaries.md)。

原生思维项统一保存在 `ReasoningContent.feedback_item`；跨协议由 Decoder 丢弃并记录语义损失。
该值不转换成其他协议的签名或密文，也不通过隐藏记录保存供后续恢复。不能表达的媒体或会改变工具约束的已知 SDK 限制会在 Decoder 记录语义损失。
audio / file / 文档与用户 metadata 不在支持集合，编码时静默丢弃。图片不能变为文本引用；
目标无法表达支持值时进入默认 raise、ignore 或双向 hook，见[语义损失指南](../guides/semantic-loss.md)。

支持状态与值一起覆盖，例如禁用 reasoning：

```python
from my_llm import Attribute, ModelProfile, InputParameter

model = ModelProfile(
    model=Attribute(default_value="demo"),
    reasoning_enable=InputParameter(path="$.reasoning_effort", supports=False),
)
assert model.reasoning_enable.name == "reasoning_enable"
assert model.reasoning_enable.source == "input"
```

`supports_stream`、`supports_function_calling`、`supports_message_name` 控制流协议、工具能力和消息处理分支，
当前没有对应的可路由 Parameter，继续使用独立 Config。`should_feedback_reasoning_item`、
`reasoning_effort_mapping` 等行为配置也保持 Config。
