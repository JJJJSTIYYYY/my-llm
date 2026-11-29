"""Interrupted Responses preserve native item identity through real SDK history replay."""

import asyncio
import json
from copy import deepcopy

import pytest
from openai.types.responses import ResponseOutputMessage, ResponseOutputText

from my_llm import MyLLM, ResponseIncompleteError
from tests.helpers.profiles import parameter
from tests.helpers.schema import validate_event, validate_request
from tests.performance.transport import LocalSDK, wire_frames
from tests.performance.workloads import profiles

PROTOCOL = "openai_responses"


def message(identity, *texts):
    return {
        "id": identity,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [
            {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
            for text in texts
        ],
    }


def response(output, *, incomplete=False):
    return {
        "id": "resp_partial_fixture",
        "object": "response",
        "created_at": 1,
        "access_programs": None,
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if incomplete else None,
        "instructions": None,
        "metadata": {},
        "temperature": None,
        "top_p": None,
        "model": "fixture-model",
        "status": "incomplete" if incomplete else "completed",
        "output": output,
        "usage": {
            "input_tokens": 1,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 2,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 3,
        },
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def message_events(item, index):
    """Construct each native item/part lifecycle independently of the converter."""
    events = [
        {
            "type": "response.output_item.added",
            "output_index": index,
            "item": {**item, "status": "in_progress", "content": []},
        }
    ]
    for part_index, part in enumerate(item["content"]):
        address = {
            "output_index": index,
            "item_id": item["id"],
            "content_index": part_index,
        }
        events.extend(
            [
                {
                    "type": "response.content_part.added",
                    **address,
                    "part": {**part, "text": ""},
                },
                {
                    "type": "response.output_text.delta",
                    **address,
                    "delta": part["text"],
                    "logprobs": [],
                },
                {
                    "type": "response.output_text.done",
                    **address,
                    "text": part["text"],
                    "logprobs": [],
                },
                {"type": "response.content_part.done", **address, "part": part},
            ]
        )
    events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    return events


def checked_events(items, *, incomplete=False, extra_events=()):
    envelope = response([], incomplete=False)
    events = [
        {
            "type": "response.created",
            "response": {**envelope, "status": "in_progress", "usage": None},
        }
    ]
    for index, item in enumerate(items):
        events.extend(message_events(item, index))
    events.extend(extra_events)
    events.append(
        {
            "type": "response.incomplete" if incomplete else "response.completed",
            "response": response(items, incomplete=incomplete),
        }
    )
    for index, event in enumerate(events):
        event["sequence_number"] = index
        validate_event(PROTOCOL, event)
    return events


async def consume(stream, *, mode, last_text):
    """Interrupt at an ordinary consumer checkpoint, without modifying upstream events."""
    reached = asyncio.Event()

    async def iterate():
        async with stream:
            async for event in stream:
                if event["type"] != "response.output_text.delta" or event["delta"] != last_text:
                    continue
                if mode == "break":
                    break
                if mode == "cancel":
                    reached.set()
                    await asyncio.Future()

    if mode == "cancel":
        task = asyncio.create_task(iterate())
        async with asyncio.timeout(5):
            await reached.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert task.cancelled()
    elif mode == "incomplete":
        with pytest.raises(ResponseIncompleteError) as caught:
            await iterate()
        assert caught.value.details.get("reason") == "max_output_tokens"
        assert stream.result is None
        return caught.value.partial_message
    else:
        await iterate()
    return stream.result


@pytest.mark.parametrize("multiple", [False, True], ids=["single-item", "multiple-items-and-parts"])
@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("mode", ["break", "cancel", "incomplete", "complete"])
async def test_native_items_survive_interruption_and_actual_http_replay(multiple, cache, mode):
    items = (
        [message("msg_source_first", "first"), message("msg_source_last", "second", "第三")]
        if multiple
        else [message("msg_source_only", "partial answer")]
    )
    if mode == "incomplete":
        items[-1]["status"] = "incomplete"
    events = checked_events(items, incomplete=mode == "incomplete")
    provider, model = profiles(PROTOCOL)
    with LocalSDK(PROTOCOL, wire_frames(PROTOCOL, events, 37)) as sdk:
        llm = MyLLM(
            provider=provider,
            model=model,
            stdio_protocol=PROTOCOL,
            enable_message_cache=cache,
        )
        history = [{"role": "user", "content": "hello"}]
        stream = await llm.generate(messages=history, stream=True)
        result = await consume(stream, mode=mode, last_text=items[-1]["content"][-1]["text"])
        expected = deepcopy(items)
        if mode in ("break", "cancel"):
            expected[-1]["status"] = "in_progress"
        assert result == expected
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed
        assert (llm.get_last_usage() is not None) == (mode == "complete")
        saved = result
        await stream.aclose()
        if mode != "incomplete":
            assert stream.result is saved

        followup = [*saved, {"role": "user", "content": "continue"}]
        sdk.frames = wire_frames(PROTOCOL, checked_events([message("msg_next", "next")]), 37)
        await llm.generate(messages=followup if cache else [*history, *followup])
        requests = [json.loads(request.content) for request in sdk.requests]
        for request in requests:
            validate_request(PROTOCOL, request)
        replay = [item for item in requests[-1]["input"] if item.get("role") == "assistant"]
        assert replay == expected


async def test_partial_native_items_keep_the_sdk_message_representation():
    items = [message("msg_first", "one"), message("msg_last", "two", "three")]
    provider, model = profiles(PROTOCOL)
    with LocalSDK(PROTOCOL, wire_frames(PROTOCOL, checked_events(items), 37)) as sdk:
        llm = MyLLM(provider=provider, model=model, stdio_protocol=PROTOCOL)
        previous = ResponseOutputMessage(
            id="msg_previous",
            type="message",
            role="assistant",
            status="completed",
            content=[ResponseOutputText(type="output_text", text="history", annotations=[])],
        )
        stream = await llm.generate(messages=[previous], stream=True)
        result = await consume(stream, mode="break", last_text="three")
        assert all(isinstance(item, ResponseOutputMessage) for item in result)
        expected = deepcopy(items)
        expected[-1]["status"] = "in_progress"
        assert [item.model_dump(exclude_unset=True) for item in result] == expected
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed


async def test_incomplete_partial_message_discards_complete_and_unfinished_tool_calls():
    first = message("msg_text", "retained")
    after = message("msg_after_tools", "also retained")
    complete_call = {
        "type": "function_call",
        "id": "fc_complete",
        "call_id": "call_complete",
        "name": "weather",
        "arguments": '{"city":"上海"}',
        "status": "completed",
    }
    pending_call = {
        **complete_call,
        "id": "fc_pending",
        "call_id": "call_pending",
        "arguments": "",
        "status": "in_progress",
    }
    extra = [
        {
            "type": "response.output_item.added",
            "output_index": 1,
            "item": {**complete_call, "arguments": "", "status": "in_progress"},
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 1,
            "item_id": complete_call["id"],
            "delta": complete_call["arguments"],
        },
        {
            "type": "response.function_call_arguments.done",
            "output_index": 1,
            "item_id": complete_call["id"],
            "name": "weather",
            "arguments": complete_call["arguments"],
        },
        {"type": "response.output_item.done", "output_index": 1, "item": complete_call},
        {"type": "response.output_item.added", "output_index": 2, "item": pending_call},
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 2,
            "item_id": pending_call["id"],
            "delta": '{"city":',
        },
        *message_events(after, 3),
    ]
    events = checked_events([first], incomplete=True, extra_events=extra)
    events[-1]["response"]["output"] = [
        first,
        complete_call,
        {**pending_call, "arguments": '{"city":', "status": "incomplete"},
        after,
    ]
    validate_event(PROTOCOL, events[-1])
    provider, model = profiles(PROTOCOL)
    with LocalSDK(PROTOCOL, wire_frames(PROTOCOL, events, 37)) as sdk:
        llm = MyLLM(provider=provider, model=model, stdio_protocol=PROTOCOL)
        stream = await llm.generate(messages=[{"role": "user", "content": "hello"}], stream=True)
        result = await consume(stream, mode="incomplete", last_text="retained")
        assert result == [first, after]
        assert llm.get_last_usage() is None
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed


@pytest.mark.parametrize("policy", ["ignore", "hook"])
async def test_filtered_reasoning_does_not_reappear_from_native_item_metadata(policy):
    reasoning = {
        "type": "reasoning",
        "id": "rs_filtered",
        "summary": [{"type": "summary_text", "text": "fixture reasoning"}],
        "encrypted_content": "fixture-opaque",
    }
    text = message("msg_visible", "visible")
    events = checked_events([text])
    for event in events[1:-1]:
        event["output_index"] = 1
    events[1:1] = [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**reasoning, "summary": []},
        },
        {"type": "response.output_item.done", "output_index": 0, "item": reasoning},
    ]
    events[-1]["response"]["output"] = [reasoning, text]
    for index, event in enumerate(events):
        event["sequence_number"] = index
        validate_event(PROTOCOL, event)
    provider, model = profiles(PROTOCOL)
    model.reasoning_enable = parameter("reasoning_enable", protocol=PROTOCOL, supports=False)
    model.__post_init__()
    losses = []

    def hook(draft, group, context):
        losses.extend(group)

    with LocalSDK(PROTOCOL, wire_frames(PROTOCOL, events, 37)) as sdk:
        llm = MyLLM(
            provider=provider,
            model=model,
            stdio_protocol=PROTOCOL,
            semantic_loss_protocol=policy,
            output_semantic_loss_hook=hook,
        )
        stream = await llm.generate(messages=[{"role": "user", "content": "hello"}], stream=True)
        result = await consume(stream, mode="break", last_text="visible")
        assert result == [{**text, "status": "in_progress"}]
        if policy == "hook":
            assert losses
        assert sdk.bodies[0].closed and sdk.http_clients[0].is_closed
