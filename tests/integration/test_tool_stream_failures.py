"""Tool fragments stay deferred until a Chat or Anthropic stream completes."""

import json

import anthropic
import openai
import pytest

from my_llm import (
    IncompleteStreamError,
    JSONGenerationError,
    MyCodec,
    MyLLM,
    ResponseFailedError,
    ResponseIncompleteError,
    TextContent,
    UserMessage,
)
from tests.helpers.protocols import chat_event
from tests.performance.transport import LocalSDK, wire_frames
from tests.performance.workloads import profiles

PROTOCOLS = ("openai_chat", "anthropic")
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def tool_events(protocol, arguments, *, terminal=True):
    """Write native tool fragments independently of the codec under test."""
    if protocol == "openai_chat":
        events = [
            chat_event(content="partial"),
            chat_event(
                calls=[
                    {
                        "index": 0,
                        "id": "call_fixture",
                        "type": "function",
                        "function": {"name": "structured_output", "arguments": arguments},
                    }
                ]
            ),
        ]
        if terminal:
            events.append(chat_event(finish="tool_calls"))
        return events
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_fixture",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "fixture-model",
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": "partial"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "call_fixture",
                "name": "structured_output",
                "input": {},
            },
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": arguments},
        },
        {"type": "content_block_stop", "index": 1},
    ]
    if terminal:
        events.extend(
            [
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                    "usage": {"output_tokens": 5},
                },
                {"type": "message_stop"},
            ]
        )
    return events


def llm_for(protocol):
    provider, model = profiles(protocol)
    return MyLLM(provider=provider, model=model, stdio_protocol="middleware")


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("terminal", [False, True])
async def test_truncated_tool_does_not_mask_later_sdk_error_or_retry(protocol, terminal):
    events = tool_events(protocol, '{"city":"truncated', terminal=terminal)
    if terminal:
        set_termination(events, protocol, "length" if protocol == "openai_chat" else "max_tokens")
    events.append(
        {
            "type": "error",
            "error": {"type": "overloaded_error", "message": "offline fixture failure"},
        }
    )
    error_type = openai.APIError if protocol == "openai_chat" else anthropic.APIError
    with LocalSDK(protocol, wire_frames(protocol, events, 37)) as sdk:
        llm = llm_for(protocol)
        with pytest.raises(error_type, match="offline fixture failure"):
            await llm.generate_json(
                messages=[UserMessage("user", [TextContent("Which city?")])],
                schema=SCHEMA,
                max_retries=2,
            )
        assert len(sdk.requests) == 1
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed
        assert llm.get_last_usage() is None


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_truncated_tool_without_terminal_remains_incomplete(protocol):
    events = tool_events(protocol, '{"city":"truncated', terminal=False)
    with LocalSDK(protocol, wire_frames(protocol, events, 37)) as sdk:
        llm = llm_for(protocol)
        with pytest.raises(IncompleteStreamError, match="terminal event") as caught:
            await llm.generate_json(
                messages=[UserMessage("user", [TextContent("Which city?")])],
                schema=SCHEMA,
                max_retries=2,
            )
        assert [part.to_wire() for part in caught.value.partial_message.content] == [
            {"type": "text", "text": "partial"}
        ]
        assert len(sdk.requests) == 1
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed
        assert llm.get_last_usage() is None


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_completed_invalid_tool_arguments_follow_json_validation(protocol):
    events = tool_events(protocol, '{"city":"truncated')
    with LocalSDK(protocol, wire_frames(protocol, events, 37)) as sdk:
        llm = llm_for(protocol)
        with pytest.raises(JSONGenerationError) as caught:
            await llm.generate_json(
                messages=[UserMessage("user", [TextContent("Which city?")])],
                schema=SCHEMA,
            )
        assert caught.value.failures[0]["stage"] == "tool_arguments"
        assert len(sdk.requests) == 1
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed
        assert llm.get_last_usage() is None


TERMINATIONS = (
    ("openai_chat", "length"),
    ("openai_chat", "content_filter"),
    ("anthropic", "max_tokens"),
    ("anthropic", "model_context_window_exceeded"),
    ("anthropic", "refusal"),
)


def set_termination(events, protocol, reason):
    if protocol == "openai_chat":
        events[-1]["choices"][0]["finish_reason"] = reason
        return {"finish_reason": reason}
    events[-2]["delta"]["stop_reason"] = reason
    events[-2]["delta"]["native_unknown"] = "discarded"
    return {"stop_reason": reason, "stop_sequence": None}


@pytest.mark.parametrize(("protocol", "reason"), TERMINATIONS)
@pytest.mark.parametrize("arguments", ['{"city":"truncated', '{"city":"Shanghai"}'])
@pytest.mark.parametrize("mode", ["json", "collected", "stream"])
async def test_incomplete_terminal_preserves_reason_and_never_publishes_tools(
    protocol, reason, arguments, mode
):
    events = tool_events(protocol, arguments)
    details = set_termination(events, protocol, reason)
    with LocalSDK(protocol, wire_frames(protocol, events, 37)) as sdk:
        llm = llm_for(protocol)
        messages = [UserMessage("user", [TextContent("Which city?")])]
        emitted = []
        with pytest.raises(ResponseIncompleteError) as caught:
            if mode == "json":
                await llm.generate_json(messages=messages, schema=SCHEMA, max_retries=2)
            else:
                stream = await llm.generate(messages=messages, stream=mode == "stream")
                if mode == "stream":
                    async with stream:
                        async for event in stream:
                            emitted.append(event)
        assert caught.value.details == details
        assert json.loads(json.dumps(caught.value.details)) == details
        assert [part.to_wire() for part in caught.value.partial_message.content] == [
            {"type": "text", "text": "partial"}
        ]
        assert not any(event.type == "tool" for event in emitted)
        if mode == "stream":
            assert stream.result is None
        assert len(sdk.requests) == 1
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed
        assert llm.get_last_usage() is None


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_native_sdk_error_details_are_owned_serializable_values(protocol):
    if protocol == "openai_chat":
        from openai.types import ErrorObject
        from openai.types.chat import ChatCompletionChunk

        details = {
            "message": "offline fixture failure",
            "type": "server_error",
            "code": "overloaded",
            "param": None,
        }
        event = ChatCompletionChunk.model_construct(
            id="chat_fixture",
            created=0,
            model="fixture",
            object="chat.completion.chunk",
            choices=[],
            error=ErrorObject(**details),
        )
    else:
        from anthropic.types import ErrorResponse, OverloadedError

        details = {"type": "overloaded_error", "message": "offline fixture failure"}
        event = ErrorResponse(
            type="error", error=OverloadedError(**details), request_id="request_fixture"
        )
    with pytest.raises(ResponseFailedError) as caught:
        MyCodec().encode(chunks=[event], input_format=protocol)
    assert caught.value.details == details
    assert json.loads(json.dumps(caught.value.details)) == details


@pytest.mark.parametrize(("protocol", "reason"), TERMINATIONS)
async def test_text_only_limited_or_refused_result_remains_available(protocol, reason):
    if protocol == "openai_chat":
        events = [chat_event(content="partial"), chat_event(finish=reason)]
    else:
        events = tool_events(protocol, "{}")
        events = [
            event
            for event in events
            if event.get("index") != 1 and event.get("type") != "content_block_delta"
        ]
        set_termination(events, protocol, reason)
    with LocalSDK(protocol, wire_frames(protocol, events, 37)) as sdk:
        llm = llm_for(protocol)
        result = await llm.generate(messages=[UserMessage("user", [TextContent("Which city?")])])
        assert [part.to_wire() for part in result.content] == [{"type": "text", "text": "partial"}]
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed


def test_anthropic_context_window_limit_projects_to_responses_incomplete():
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": "partial"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "model_context_window_exceeded", "stop_sequence": None},
        },
        {"type": "message_stop"},
    ]
    converted = MyCodec().convert(
        chunks=events, input_format="anthropic", target_format="openai_responses"
    )["chunks"]
    assert converted[-1]["type"] == "response.incomplete"
    response = converted[-1]["response"]
    assert response["status"] == "incomplete"
    assert response["incomplete_details"] == {"reason": "max_output_tokens"}
    assert response["output"][0]["content"][0]["text"] == "partial"
