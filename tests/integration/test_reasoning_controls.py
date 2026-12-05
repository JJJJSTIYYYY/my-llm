"""Explicit reasoning controls survive native SDK body serialization."""

import json
from copy import deepcopy

import httpx
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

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
from tests.helpers.json_output import response_events, structured_object
from tests.helpers.profiles import config, parameter
from tests.helpers.protocols import PROTOCOLS
from tests.helpers.transport import sse


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("body_source", ["profile", "call"])
@pytest.mark.parametrize("custom_paths", [False, True])
async def test_reasoning_switch_overrides_native_defaults_on_the_wire(
    monkeypatch, protocol, structured, body_source, custom_paths
):
    requests = []
    events = response_events(protocol, tools=False, text='{"city":"Shanghai"}')

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            text=sse(events, anthropic=protocol == "anthropic", done=protocol == "openai_chat"),
            headers={"Content-Type": "text/event-stream"},
        )

    def factory(**kwargs):
        sdk = AsyncAnthropic if protocol == "anthropic" else AsyncOpenAI
        return sdk(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    module = {
        "openai_chat": "openai.chat.transport.AsyncOpenAI",
        "openai_responses": "openai.responses.transport.AsyncOpenAI",
        "anthropic": "anthropic.transport.AsyncAnthropic",
    }[protocol]
    monkeypatch.setattr(f"my_llm.codec.{module}", factory)
    body = {
        "openai_chat": {"reasoning_effort": "high"},
        "openai_responses": {"reasoning": {"effort": "high", "summary": "auto"}},
        "anthropic": {
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "output_config": {"effort": "high"},
        },
    }[protocol]
    bindings = (
        {"reasoning_effort": omit}
        if protocol == "anthropic"
        else {"reasoning_effort": parameter("reasoning_effort", protocol=protocol, supports=True)}
    )
    if custom_paths:
        body = {"vendor_enabled": True, "vendor_effort": "large"}
        bindings = {
            "reasoning_enable": InputParameter(
                path="$.extra_body.vendor_enabled", default_value=True
            ),
            "reasoning_effort": InputParameter(
                path="$.extra_body.vendor_effort", default_value=omit
            ),
            "reasoning_effort_mapping": config(
                {"none": "disabled", "medium": "normal", "high": "large"}
            ),
        }
        if protocol == "anthropic":
            body = {"extra_body": body}
    body["temperature"] = 0.25
    before = deepcopy(body)
    llm = MyLLM(
        provider=ProviderProfile(
            protocol=config(protocol),
            api_key=parameter("api_key", "local-test"),
            extra_body=config(body) if body_source == "profile" else None,
            **bindings,
        ),
        model=ModelProfile(
            model=Attribute(default_value="demo"),
            max_tokens=parameter("max_tokens", 4096, protocol=protocol),
        ),
        stdio_protocol="middleware",
    )
    options = {"extra_body": body} if body_source == "call" else {}
    for reasoning in (None, False, True):
        inputs = {
            "messages": [UserMessage("user", [TextContent("Which city?")])],
            "reasoning": reasoning,
            **options,
        }
        if structured:
            result = await llm.generate_json(
                **inputs,
                schema={"type": "object", "properties": {"city": {"type": "string"}}},
                max_retries=0,
            )
            assert structured_object(result, "middleware") == {"city": "Shanghai"}
        else:
            await llm.generate(**inputs)
    default, disabled, enabled = requests
    assert all(request["temperature"] == 0.25 for request in requests)
    assert body == before
    if custom_paths:
        assert (default["vendor_enabled"], default["vendor_effort"]) == (True, "large")
        assert "vendor_enabled" not in disabled
        assert disabled["vendor_effort"] == "disabled"
        assert (enabled["vendor_enabled"], enabled["vendor_effort"]) == (True, "normal")
    elif protocol == "openai_chat":
        assert default["reasoning_effort"] == "high"
        assert disabled["reasoning_effort"] == "none"
        assert enabled["reasoning_effort"] == "medium"
    elif protocol == "openai_responses":
        assert default["reasoning"] == {"effort": "high", "summary": "auto"}
        assert disabled["reasoning"] == {"effort": "none", "summary": "auto"}
        assert enabled["reasoning"] == {"effort": "medium", "summary": "detailed"}
    else:
        assert default["thinking"] == {"type": "enabled", "budget_tokens": 2048}
        assert "thinking" not in disabled
        assert enabled["thinking"] == {"type": "enabled", "budget_tokens": 1024}
        assert all(request["output_config"] == {"effort": "high"} for request in requests)


@pytest.mark.parametrize("native_field", ["thinking", "output_config"])
@pytest.mark.parametrize("body_source", ["profile", "call"])
@pytest.mark.parametrize("with_overlay", [False, True])
async def test_overlay_reasoning_paths_update_root_native_values_on_the_wire(
    monkeypatch, native_field, body_source, with_overlay
):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            text=sse(response_events("anthropic", tools=False), anthropic=True),
            headers={"Content-Type": "text/event-stream"},
        )

    def factory(**kwargs):
        return AsyncAnthropic(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )

    monkeypatch.setattr("my_llm.codec.anthropic.transport.AsyncAnthropic", factory)
    if native_field == "thinking":
        native = {"type": "enabled", "budget_tokens": 2048}
        overlay = {"type": "enabled", "budget_tokens": 3072}
        bindings = {
            "reasoning_enable": InputParameter(
                path="$.extra_body.thinking",
                default_value={"type": "enabled", "budget_tokens": 1024},
            ),
            "reasoning_effort": omit,
        }
    else:
        native = {
            "effort": "high",
            "format": {"type": "json_schema", "schema": {"type": "object"}},
        }
        overlay = {
            "effort": "high",
            "format": {"type": "json_schema", "schema": {"type": "object", "title": "overlay"}},
        }
        bindings = {
            "reasoning_effort": InputParameter(
                path="$.extra_body.output_config.effort", default_value=omit
            ),
            "reasoning_effort_mapping": config({"none": "low"}),
        }
    body = {native_field: native, "temperature": 0.25}
    if with_overlay:
        body["extra_body"] = {native_field: overlay}
    before = deepcopy(body)
    llm = MyLLM(
        provider=ProviderProfile(
            protocol=config("anthropic"),
            api_key=parameter("api_key", "local-test"),
            extra_body=config(body) if body_source == "profile" else None,
            **bindings,
        ),
        model=ModelProfile(
            model=Attribute(default_value="demo"),
            max_tokens=parameter("max_tokens", 4096, protocol="anthropic"),
        ),
        stdio_protocol="middleware",
    )
    for reasoning in (None, False, True):
        await llm.generate(
            messages=[UserMessage("user", [TextContent("Hello")])],
            reasoning=reasoning,
            **({"extra_body": body} if body_source == "call" else {}),
        )
    default, disabled, enabled = requests
    expected = overlay if with_overlay else native
    assert body == before
    assert default[native_field] == expected
    assert all(request["temperature"] == 0.25 for request in requests)
    if native_field == "thinking":
        assert "thinking" not in disabled
        assert enabled["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    else:
        assert disabled["output_config"] == {**expected, "effort": "low"}
        assert enabled["output_config"] == {**expected, "effort": "medium"}
