"""Initial catalogue; public access is through BaseProvider."""

from my_llm.prebuilt.provider.anthropic import AnthropicProvider
from my_llm.prebuilt.provider.custom import CustomProvider
from my_llm.prebuilt.provider.deepseek import DeepseekProvider
from my_llm.prebuilt.provider.moonshot import MoonShotProvider
from my_llm.prebuilt.provider.openai import OpenAIPorvider
from my_llm.prebuilt.provider.xiaomi_mimo import XiaomiMiMOProvider

PROVIDERS = {
    provider.name: provider
    for provider in (
        OpenAIPorvider(),
        DeepseekProvider(),
        MoonShotProvider(),
        XiaomiMiMOProvider(),
        AnthropicProvider(),
        CustomProvider(),
    )
}
