"""Named provider and model preset catalogues."""

from my_llm.prebuilt.provider.anthropic import AnthropicProvider
from my_llm.prebuilt.provider.base import BaseProvider
from my_llm.prebuilt.provider.custom import CustomProvider
from my_llm.prebuilt.provider.deepseek import DeepseekProvider
from my_llm.prebuilt.provider.moonshot import MoonShotProvider
from my_llm.prebuilt.provider.openai import OpenAIPorvider
from my_llm.prebuilt.provider.xiaomi_mimo import XiaomiMiMOProvider

__all__ = [
    "BaseProvider",
    "OpenAIPorvider",
    "DeepseekProvider",
    "MoonShotProvider",
    "XiaomiMiMOProvider",
    "AnthropicProvider",
    "CustomProvider",
]
