"""Provider/model catalogues and optional semantic-loss hooks."""

from my_llm.prebuilt.hooks.openai_chat.hook import chat_semantic_loss_hook
from my_llm.prebuilt.hooks.openai_chat.reasoning import reasoning_content_feedback
from my_llm.prebuilt.hooks.openai_chat.tool_images import move_tool_images_to_user_message
from my_llm.prebuilt.provider import (
    AnthropicProvider,
    BaseProvider,
    CustomProvider,
    DeepseekProvider,
    MoonShotProvider,
    OpenAIPorvider,
    XiaomiMiMOProvider,
)

__all__ = [
    "AnthropicProvider",
    "BaseProvider",
    "CustomProvider",
    "DeepseekProvider",
    "MoonShotProvider",
    "OpenAIPorvider",
    "XiaomiMiMOProvider",
    "chat_semantic_loss_hook",
    "move_tool_images_to_user_message",
    "reasoning_content_feedback",
]
