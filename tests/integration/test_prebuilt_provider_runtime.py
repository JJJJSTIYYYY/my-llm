"""Preset-generated requests reach the real SDK through local HTTP transports."""

import json

import pytest

from my_llm import AssistantMessage, ReasoningContent, TextContent, UserMessage
from my_llm.prebuilt import BaseProvider, MoonShotProvider
from tests.helpers.protocols import stream_events
from tests.performance.transport import LocalSDK, wire_frames


@pytest.mark.parametrize(
    "provider_name,model_id,protocol,token_field",
    [
        ("openai", "gpt-5.4", "openai_responses", "max_output_tokens"),
        ("deepseek", "deepseek-flash", "openai_responses", "max_output_tokens"),
        ("moonshot", "kimi-k3", "openai_responses", "max_output_tokens"),
        ("moonshot", "kimi-k2.6", "openai_chat", "max_tokens"),
        ("mimo", "mimo-v2.6-pro", "openai_responses", "max_output_tokens"),
        ("anthropic", "claude-fable-5-1", "anthropic", "max_tokens"),
    ],
)
async def test_provider_presets_route_models_tokens_and_per_call_credentials(
    provider_name, model_id, protocol, token_field
):
    llm = BaseProvider.get(provider_name).create_llm(model_id)
    with LocalSDK(protocol, wire_frames(protocol, stream_events(protocol), 37)) as sdk:
        result = await llm.generate(
            messages=[UserMessage("user", [TextContent("hello")])],
            api_key="local-example-key",
            max_tokens=4096,
        )
        assert isinstance(result, AssistantMessage)
        assert [block.text for block in result.content if isinstance(block, TextContent)] == [
            "Hello"
        ]
        request = sdk.requests[0]
        body = json.loads(request.content)
        assert body["model"] == model_id
        assert body[token_field] == 4096
        if protocol == "anthropic":
            assert request.headers["x-api-key"] == "local-example-key"
        else:
            assert request.headers["authorization"] == "Bearer local-example-key"
        assert all(client.is_closed for client in sdk.http_clients)


async def test_chat_provider_factory_enables_the_migrated_reasoning_hook():
    llm = MoonShotProvider().create_llm("kimi-k2.6")
    messages = [
        AssistantMessage(
            "assistant",
            [
                ReasoningContent("visible history", {"type": "thinking", "signature": "opaque"}),
                TextContent("previous answer"),
            ],
            protocol="anthropic",
        ),
        UserMessage("user", [TextContent("next")]),
    ]
    with LocalSDK(
        "openai_chat", wire_frames("openai_chat", stream_events("openai_chat"), 37)
    ) as sdk:
        await llm.generate(messages=messages, api_key="local-example-key")
        body = json.loads(sdk.requests[0].content)
    assert body["messages"][0]["reasoning_content"] == "visible history"
    assert "signature" not in body["messages"][0]
