"""Count translation work through public calls while checking results and isolation."""

import json
from copy import deepcopy
from unittest.mock import patch

import pytest

from my_llm import MyCodec, MyLLM, TextContent, ToolCall, UserMessage
from my_llm.codec.openai.responses.encoding import encoder as responses_encoder
from tests.helpers.json_output import response_events
from tests.helpers.profiles import config
from tests.helpers.protocols import PROTOCOLS
from tests.performance.transport import LocalSDK, wire_frames
from tests.performance.workloads import profiles

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


@pytest.mark.parametrize("fragments", [False, True])
async def test_responses_tool_is_parsed_once_and_keeps_following_text_deferred(fragments):
    events = response_events("openai_responses", tools=True)
    terminal = events[-1]
    tool_events, text_events = [], []
    for event in events[:-1]:
        if "output_index" not in event:
            continue
        tool = event["output_index"] == 1
        event["output_index"] = 0 if tool else 1
        if tool and not fragments and event["type"] != "response.output_item.done":
            continue
        (tool_events if tool else text_events).append(event)
    terminal["response"]["output"].reverse()
    events = [events[0], *tool_events, *text_events, terminal]
    for index, event in enumerate(events):
        event["sequence_number"] = index
    provider, model = profiles("openai_responses")
    with LocalSDK("openai_responses", wire_frames("openai_responses", events, 37)):
        with patch.object(
            responses_encoder, "arguments", wraps=responses_encoder.arguments
        ) as parse:
            llm = MyLLM(provider=provider, model=model, stdio_protocol="middleware")
            stream = await llm.generate(
                messages=[UserMessage("user", [TextContent("Which city?")])], stream=True
            )
            async with stream:
                emitted = [event async for event in stream]
        assert parse.call_count == 1
        assert isinstance(stream.result.content[0], ToolCall)
        assert stream.result.content[0].arguments == {"city": "上海"}
        assert isinstance(stream.result.content[1], TextContent)
        tool_index = next(i for i, event in enumerate(emitted) if event.type == "tool")
        assert not any(event.type == "delta" for event in emitted[:tool_index])


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("cache", [False, True])
async def test_json_retries_translate_fixed_input_once(protocol, cache, monkeypatch):
    invalid = response_events(protocol, tools=True)
    # A valid tool object with the wrong field exercises Schema retries rather
    # than malformed stream handling. The next response supplies a valid city.
    for event in invalid:
        if protocol == "openai_chat":
            for choice in event.get("choices", []):
                for call in choice.get("delta", {}).get("tool_calls", []):
                    call["function"]["arguments"] = '{"city":7}' if call.get("id") else ""
        elif protocol == "openai_responses":
            if event["type"] == "response.function_call_arguments.delta":
                event["delta"] = '{"city":7}' if event["delta"].startswith("{") else ""
            if (
                event["type"] == "response.output_item.done"
                and event["item"]["type"] == "function_call"
            ):
                event["item"]["arguments"] = '{"city":7}'
            if event["type"] == "response.completed":
                event["response"]["output"][-1]["arguments"] = '{"city":7}'
        elif (
            event["type"] == "content_block_delta" and event["delta"]["type"] == "input_json_delta"
        ):
            event["delta"]["partial_json"] = '{"city":7}'
    valid = response_events(protocol, tools=True)
    provider, model = profiles(protocol)
    with LocalSDK(protocol, wire_frames(protocol, invalid, 37)) as sdk:
        respond = sdk.respond

        def next_response(request):
            sdk.frames = wire_frames(protocol, invalid if not sdk.requests else valid, 37)
            return respond(request)

        sdk.respond = next_response
        llm = MyLLM(
            provider=provider, model=model, stdio_protocol="openai_chat", enable_message_cache=cache
        )
        source = llm._codec._codec("openai_chat").encoder
        target = llm._codec._decoder(protocol)
        source_calls, target_calls = [], []
        encode = type(source).request
        translate = type(target)._messages

        def encode_input(self, inputs, profile):
            source_calls.append(len(inputs["messages"]))
            return encode(self, inputs, profile)

        def translate_input(self, messages, *args, **kwargs):
            roles = tuple(message["role"] for message in messages)
            if roles == ("user",):
                target_calls.append(roles)
            return translate(self, messages, *args, **kwargs)

        monkeypatch.setattr(type(source), "request", encode_input)
        monkeypatch.setattr(type(target), "_messages", translate_input)
        messages = [{"role": "user", "content": "Which city?"}]
        before = deepcopy(messages)
        result = await llm.generate_json(messages=messages, schema=SCHEMA, max_retries=1)
        assert json.loads(result["content"]) == {"city": "上海"}
        assert messages == before
        assert len(sdk.requests) == 2
        assert source_calls == [1]
        assert target_calls == [("user",)]
        assert all(body.closed for body in sdk.bodies)
        assert all(client.is_closed for client in sdk.http_clients)


@pytest.mark.parametrize("collection", ["messages", "tools"])
def test_convert_owns_mutable_leaves_only_at_the_output(collection):
    copies = []

    class Payload(dict):
        def __deepcopy__(self, memo):
            copies.append(1)
            result = type(self)()
            memo[id(self)] = result
            result.update(deepcopy(dict(self), memo))
            return result

    payload = Payload(type="string", enum=["original"])
    values = (
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call", "name": "f", "input": {"value": payload}}
                ],
            }
        ]
        if collection == "messages"
        else [{"name": "f", "input_schema": {"type": "object", "properties": {"value": payload}}}]
    )
    result = MyCodec().convert(
        **{collection: values}, input_format="anthropic", target_format="anthropic"
    )[collection]
    assert len(copies) == 1
    output = (
        result[0]["content"][0]["input"]["value"]
        if collection == "messages"
        else result[0]["input_schema"]["properties"]["value"]
    )
    output["enum"].append("edited")
    assert payload == {"type": "string", "enum": ["original"]}


@pytest.mark.parametrize("cache", [False, True])
async def test_loss_policy_observes_the_same_main_pipeline_on_each_retry(cache):
    invalid = response_events("anthropic", tools=False, text="not JSON")
    valid = response_events("anthropic", tools=False, text='{"city":"Shanghai"}')
    provider, model = profiles("anthropic")
    model.supports_function_calling = config(False)
    model.__post_init__()
    observed = []

    def hook(draft, losses, context):
        observed.append((deepcopy(draft), [(loss.origin_path, loss.reason) for loss in losses]))

    with LocalSDK("anthropic", wire_frames("anthropic", invalid, 37)) as sdk:
        respond = sdk.respond

        def next_response(request):
            sdk.frames = wire_frames(
                "anthropic", invalid if len(sdk.requests) % 2 == 0 else valid, 37
            )
            return respond(request)

        sdk.respond = next_response
        for policy in ("ignore", "hook"):
            llm = MyLLM(
                provider=provider,
                model=model,
                stdio_protocol="openai_chat",
                enable_message_cache=cache,
                semantic_loss_protocol=policy,
                input_semantic_loss_hook=hook,
            )
            result = await llm.generate_json(
                messages=[{"role": "user", "content": "Which city?", "name": "named-user"}],
                schema=SCHEMA,
                max_retries=1,
            )
            assert json.loads(result["content"]) == {"city": "Shanghai"}
        bodies = [json.loads(request.content) for request in sdk.requests]
        assert bodies[:2] == bodies[2:]
        assert len(observed) == 2
        assert observed[0][1] == observed[1][1]
        assert observed[0][1][0][0] == "$.messages[0].name"
        assert "name" not in observed[0][0]["messages"][0]
