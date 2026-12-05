"""Native Chat disabling remains explicit without an enabled effort route."""

import json

import pytest

from my_llm import (
    Attribute,
    InputParameter,
    ModelProfile,
    MyLLM,
    ProviderProfile,
    TextContent,
    UserMessage,
    omit,
)
from tests.helpers.json_output import structured_object
from tests.helpers.profiles import config, parameter
from tests.helpers.protocols import chat_event
from tests.performance.transport import LocalSDK, wire_frames


@pytest.mark.parametrize("enable_path", ["$.reasoning_effort", "$.extra_body.reasoning_effort"])
@pytest.mark.parametrize("effort_route", ["unsupported", "omitted"])
@pytest.mark.parametrize("body_source", ["none", "profile", "call"])
@pytest.mark.parametrize("structured", [False, True])
async def test_native_reasoning_false_sends_none_without_effort_route(
    enable_path, effort_route, body_source, structured
):
    default_effort = "medium" if effort_route == "unsupported" else "high"
    body = {"reasoning_effort": default_effort, "temperature": 0.25}
    provider = ProviderProfile(
        protocol=config("openai_chat"),
        api_key=parameter("api_key", "offline-fixture"),
        extra_body=config(body) if body_source == "profile" else None,
        reasoning_enable=InputParameter(path=enable_path, default_value="medium"),
        reasoning_effort=omit if effort_route == "omitted" else None,
    )
    llm = MyLLM(
        provider=provider,
        model=ModelProfile(model=Attribute(default_value="fixture-model")),
        stdio_protocol="middleware",
    )
    events = [chat_event(content='{"city":"Shanghai"}'), chat_event(finish="stop")]
    with LocalSDK("openai_chat", wire_frames("openai_chat", events, 37)) as sdk:
        for reasoning in (None, False, True):
            options = {"extra_body": body} if body_source == "call" else {}
            inputs = {
                "messages": [UserMessage("user", [TextContent("Which city?")])],
                "reasoning": reasoning,
                **options,
            }
            if structured:
                result = await llm.generate_json(
                    **inputs, schema={"type": "object", "properties": {"city": {"type": "string"}}}
                )
                assert structured_object(result, "middleware") == {"city": "Shanghai"}
            else:
                await llm.generate(**inputs)
        default, disabled, enabled = [json.loads(request.content) for request in sdk.requests]
        if body_source == "none":
            assert "reasoning_effort" not in default
        else:
            assert default["reasoning_effort"] == default_effort
            assert all(
                json.loads(request.content)["temperature"] == 0.25 for request in sdk.requests
            )
        assert disabled["reasoning_effort"] == "none"
        assert enabled["reasoning_effort"] == "medium"
        assert all(body.closed for body in sdk.bodies)
        assert all(client.is_closed for client in sdk.http_clients)
    assert body == {"reasoning_effort": default_effort, "temperature": 0.25}


@pytest.mark.parametrize("effort_route", ["unsupported", "omitted"])
async def test_custom_reasoning_enable_does_not_guess_a_native_disable(effort_route):
    provider = ProviderProfile(
        protocol=config("openai_chat"),
        api_key=parameter("api_key", "offline-fixture"),
        extra_body=config({"vendor_reasoning": "on"}),
        reasoning_enable=InputParameter(path="$.extra_body.vendor_reasoning", default_value="on"),
        reasoning_effort=omit if effort_route == "omitted" else None,
    )
    llm = MyLLM(
        provider=provider,
        model=ModelProfile(model=Attribute(default_value="fixture-model")),
        stdio_protocol="middleware",
    )
    events = [chat_event(content="answer"), chat_event(finish="stop")]
    with LocalSDK("openai_chat", wire_frames("openai_chat", events, 37)) as sdk:
        await llm.generate(
            messages=[UserMessage("user", [TextContent("Question")])], reasoning=False
        )
        body = json.loads(sdk.requests[0].content)
        assert "vendor_reasoning" not in body
        assert "reasoning_effort" not in body


@pytest.mark.parametrize("policy", ["ignore", "hook"])
async def test_disabled_none_mapping_is_not_replaced_by_native_fallback(policy):
    observed_losses = []

    def hook(draft, losses, context):
        observed_losses.extend(losses.items)
        assert "reasoning_effort" not in draft
        assert "reasoning_effort" not in draft.get("extra_body", {})

    llm = MyLLM(
        provider=ProviderProfile(
            protocol=config("openai_chat"),
            api_key=parameter("api_key", "offline-fixture"),
            extra_body=config({"reasoning_effort": "high", "temperature": 0.25}),
            reasoning_effort=parameter("reasoning_effort", supports=True),
            reasoning_effort_mapping=config({"none": None}),
        ),
        model=ModelProfile(model=Attribute(default_value="fixture-model")),
        stdio_protocol="middleware",
        semantic_loss_protocol=policy,
        input_semantic_loss_hook=hook,
    )
    events = [chat_event(content="answer"), chat_event(finish="stop")]
    with LocalSDK("openai_chat", wire_frames("openai_chat", events, 37)) as sdk:
        await llm.generate(
            messages=[UserMessage("user", [TextContent("Question")])], reasoning=False
        )
        body = json.loads(sdk.requests[0].content)
        assert "reasoning_effort" not in body
        assert body["temperature"] == 0.25
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed
    if policy == "hook":
        assert len(observed_losses) == 1
        assert observed_losses[0].origin_path == "$.reasoning"
        assert observed_losses[0].origin_value is False
        assert observed_losses[0].reason == "model does not support disabling reasoning"
    else:
        assert not observed_losses
