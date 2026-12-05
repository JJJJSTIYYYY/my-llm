"""Native incomplete tool items preserve the response's terminal error over HTTP/SSE."""

import json

import pytest

from my_llm import (
    IncompleteStreamError,
    JSONGenerationError,
    MessageValidationError,
    MyLLM,
    ResponseFailedError,
    ResponseIncompleteError,
    TextContent,
    ToolCall,
    UserMessage,
)
from tests.helpers.json_output import response_events
from tests.helpers.schema import validate_event
from tests.performance.transport import LocalSDK, wire_frames
from tests.performance.workloads import profiles

PROTOCOL = "openai_responses"
SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def tool_events(*, terminal, valid_arguments=False, deltas=True):
    events = response_events(PROTOCOL, tools=True, text="partial answer")
    arguments = '{"city":"上海"}' if valid_arguments else '{"city":"truncated'
    status = "completed" if terminal == "completed" else "incomplete"
    for event in events:
        kind = event["type"]
        if kind == "response.function_call_arguments.delta":
            event["delta"] = arguments if event["delta"].startswith("{") else ""
        elif kind == "response.function_call_arguments.done":
            event["arguments"] = arguments
        elif kind == "response.output_item.done" and event["item"]["type"] == "function_call":
            event["item"].update(status=status, arguments=arguments)
    if not deltas:
        events = [
            event
            for event in events
            if not event["type"].startswith("response.function_call_arguments.")
            and not (
                event["type"] == "response.output_item.added"
                and event["item"]["type"] == "function_call"
            )
        ]
    response = events[-1]["response"]
    response["output"][-1].update(status=status, arguments=arguments)
    if terminal == "eof":
        events.pop()
    elif terminal != "completed":
        events[-1]["type"] = f"response.{terminal}"
        response["status"] = terminal
        if terminal == "incomplete":
            response["incomplete_details"] = {"reason": "max_output_tokens"}
        else:
            response["error"] = {"code": "server_error", "message": "fixture failure"}
    for index, event in enumerate(events):
        event["sequence_number"] = index
        validate_event(PROTOCOL, event)
    return events


async def invoke(llm, mode):
    messages = [UserMessage("user", [TextContent("Which city?")])]
    if mode == "json":
        return await llm.generate_json(messages=messages, schema=SCHEMA, max_retries=2)
    return await llm.generate(messages=messages, stream=mode == "stream")


@pytest.mark.parametrize("mode", ["json", "collected", "stream"])
@pytest.mark.parametrize("deltas", [False, True], ids=["done-only", "fragmented"])
@pytest.mark.parametrize("valid_arguments", [False, True], ids=["truncated-json", "valid-json"])
@pytest.mark.parametrize(
    ("terminal", "error_type"),
    [
        ("incomplete", ResponseIncompleteError),
        ("failed", ResponseFailedError),
        ("eof", IncompleteStreamError),
    ],
)
async def test_incomplete_tool_does_not_hide_terminal_error(
    mode, deltas, valid_arguments, terminal, error_type
):
    events = tool_events(terminal=terminal, valid_arguments=valid_arguments, deltas=deltas)
    provider, model = profiles(PROTOCOL)
    with LocalSDK(PROTOCOL, wire_frames(PROTOCOL, events, 37)) as sdk:
        llm = MyLLM(provider=provider, model=model, stdio_protocol="middleware")
        stream = None
        emitted = []
        with pytest.raises(error_type) as caught:
            result = await invoke(llm, mode)
            if mode == "stream":
                stream = result
                async with stream:
                    async for event in stream:
                        emitted.append(event)
        if terminal == "incomplete":
            assert caught.value.details == {"reason": "max_output_tokens"}
        elif terminal == "failed":
            assert caught.value.details == {"code": "server_error", "message": "fixture failure"}
        assert json.loads(json.dumps(caught.value.details)) == caught.value.details
        partial = caught.value.partial_message
        assert [part.text for part in partial.content if isinstance(part, TextContent)] == [
            "partial answer"
        ]
        assert not any(isinstance(part, ToolCall) for part in partial.content)
        assert not any(event.type == "tool" for event in emitted)
        if stream is not None:
            assert stream.result is None
        assert len(sdk.requests) == 1
        assert llm.get_last_usage() is None
        assert not llm.get_last_json_failures()
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed


@pytest.mark.parametrize("mode", ["json", "collected", "stream"])
async def test_completed_tool_still_validates_arguments(mode):
    events = tool_events(terminal="completed")
    provider, model = profiles(PROTOCOL)
    with LocalSDK(PROTOCOL, wire_frames(PROTOCOL, events, 37)) as sdk:
        llm = MyLLM(provider=provider, model=model, stdio_protocol="middleware")
        error_type = JSONGenerationError if mode == "json" else MessageValidationError
        with pytest.raises(error_type) as caught:
            result = await invoke(llm, mode)
            if mode == "stream":
                async with result:
                    async for _ in result:
                        pass
        if mode == "json":
            assert len(sdk.requests) == 3
            assert all(failure["stage"] == "tool_arguments" for failure in caught.value.failures)
            assert isinstance(caught.value.__cause__, MessageValidationError)
        assert all(body.closed for body in sdk.bodies)
        assert all(client.is_closed for client in sdk.http_clients)
        assert llm.get_last_usage() is None


async def test_completed_structured_output_keeps_validated_json_as_final_text():
    events = tool_events(terminal="completed", valid_arguments=True)
    provider, model = profiles(PROTOCOL)
    with LocalSDK(PROTOCOL, wire_frames(PROTOCOL, events, 37)):
        llm = MyLLM(provider=provider, model=model, stdio_protocol="middleware")
        result = await invoke(llm, "json")
        assert isinstance(result.content[-1], TextContent)
        assert result.content[-1].text == '{"city": "上海"}'
        assert not any(isinstance(part, ToolCall) for part in result.content)
        assert result.usage.total == 3
