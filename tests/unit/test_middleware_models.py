"""Every middleware field survives its neutral projection, without native syntax."""

from copy import deepcopy
from dataclasses import fields, is_dataclass

import pytest

import my_llm
from my_llm import (
    AssistantMessage,
    FunctionTool,
    ImageContent,
    ImageSource,
    InstructionMessage,
    ItemIdentity,
    Message,
    MessageEvent,
    MessageValidationError,
    Origin,
    ProtocolMiddleWare,
    ReasoningContent,
    TextContent,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
)
from my_llm.middleware.models import content_from_wire, messages_from_wire, tools_from_wire
from my_llm.middleware.protocol import generation_input
from my_llm.middleware.stream import StreamBatch, StreamBlock, stream_from_wire


def assert_fields_exercised(model, supplied, *, implicit=()):
    """New fields must be added to populated roundtrip fixtures deliberately."""
    assert set(supplied) | set(implicit) == {field.name for field in fields(model)}


def assert_model_equal(actual, expected):
    assert type(actual) is type(expected)
    assert model_value(actual) == model_value(expected)


def model_value(value):
    if is_dataclass(value):
        return {
            field.name: model_value(getattr(value, field.name))
            for field in fields(value)
            if field.name != "origin"
        }
    if isinstance(value, (list, tuple)):
        return type(value)(model_value(child) for child in value)
    if isinstance(value, dict):
        return {key: model_value(child) for key, child in value.items()}
    return value


def identity():
    return ItemIdentity(id="item-7", status="completed")


CONTENT_CASES = [
    (TextContent, {"text": "answer", "item": identity()}),
    (
        ImageContent,
        {
            "source": ImageSource(
                type="url",
                url="https://example.com/image.png",
                data="aW1hZ2U=",
                media_type="image/png",
            ),
            "item": identity(),
        },
    ),
    *[
        (
            ReasoningContent,
            {"reasoning": reasoning, "feedback_item": feedback_item, "item": identity()},
        )
        for reasoning, feedback_item in (
            ("reason", "raw reasoning"),
            (
                "summary",
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "summary"}]},
            ),
            (None, {"type": "redacted_thinking", "data": "opaque"}),
            ("reason", {"type": "thinking", "thinking": "reason", "signature": "signed"}),
        )
    ],
    (
        ToolCall,
        {
            "call_id": "call-3",
            "name": "add",
            "arguments": {"a": 19, "b": 23, "nested": [None, True, {"key": 0.5}]},
            "item": identity(),
        },
    ),
]


@pytest.mark.parametrize("model,supplied", CONTENT_CASES)
def test_all_populated_content_fields_survive_roundtrip(model, supplied):
    assert_fields_exercised(model, supplied, implicit=("origin", "type"))
    original = model(**supplied, origin=Origin("$.original.content", object()))
    wire = original.to_wire()
    restored = content_from_wire(wire)
    assert_model_equal(restored, original)
    assert restored.origin.path == original.origin.path
    assert restored.origin.value is original.origin.value
    assert restored.to_wire() == wire
    assert wire["item"] == {"id": "item-7", "status": "completed"}
    assert not {"status", "item_id", "item_status"}.intersection(wire)
    if isinstance(original, ToolCall):
        assert wire["id"] == original.call_id
    else:
        assert "id" not in wire


@pytest.mark.parametrize(
    "model,supplied",
    [
        (TextContent, {"text": ""}),
        (ImageContent, {"source": ImageSource(type="url", url="https://example.com/image.png")}),
        (ReasoningContent, {}),
        (ToolCall, {"call_id": None, "name": "add"}),
    ],
)
def test_minimal_content_defaults_survive_roundtrip(model, supplied):
    original = model(**supplied)
    assert_model_equal(content_from_wire(original.to_wire()), original)


def test_item_identity_has_only_independent_item_id_and_status():
    supplied = {"id": "item-7", "status": "completed"}
    assert_fields_exercised(ItemIdentity, supplied)
    original = TextContent("answer", item=identity())
    assert content_from_wire(original.to_wire()).item == identity()
    assert (
        content_from_wire(TextContent("answer", item=ItemIdentity()).to_wire()).item
        == ItemIdentity()
    )


@pytest.mark.parametrize("kind", ["url", "base64"])
def test_all_image_source_fields_survive_roundtrip(kind):
    supplied = {
        "type": kind,
        "url": "https://example.com/image.png",
        "data": "aW1hZ2U=",
        "media_type": "image/png",
    }
    assert_fields_exercised(ImageSource, supplied, implicit=("metadata",))
    original = ImageContent(ImageSource(**supplied))
    assert content_from_wire(original.to_wire()).source == original.source


@pytest.mark.parametrize(
    "model,role,content",
    [
        (Message, "user", [TextContent("question")]),
        (UserMessage, "user", [TextContent("question")]),
        (AssistantMessage, "assistant", [TextContent("answer", item=identity())]),
        (InstructionMessage, "system", [TextContent("instruction")]),
        (InstructionMessage, "developer", [TextContent("instruction")]),
        (
            ToolMessage,
            "tool",
            [
                TextContent("42"),
                ImageContent(ImageSource("url", url="https://example.com/result.png")),
            ],
        ),
    ],
)
def test_all_message_fields_survive_roundtrip(model, role, content):
    supplied = {
        "role": role,
        "content": content,
        "name": "named-message",
        "protocol": "example",
        "item": identity(),
        "usage": Usage(input=4, output=2, total=6, cached=0, reasoning=1),
    }
    if model is ToolMessage:
        supplied["call_id"] = "call-3"
    assert_fields_exercised(model, supplied, implicit=("origin",))
    original = model(**supplied, origin=Origin("$.original.message", object()))
    restored = messages_from_wire([original.to_wire()])[0]
    # Wire roles select their public specialization, including base Message input.
    assert model_value(restored) == model_value(original)
    assert restored.origin.path == original.origin.path
    assert restored.origin.value is original.origin.value
    assert restored.to_wire() == original.to_wire()


def test_message_usage_roundtrip_owns_counters_and_does_not_add_unreported_usage():
    original = AssistantMessage("assistant", [TextContent("answer")], usage=Usage(total=7))
    wire = original.to_wire()
    restored = messages_from_wire([wire])[0]
    assert restored.usage == Usage(total=7)
    assert restored.usage is not original.usage
    restored.usage.total = 9
    assert original.usage.total == wire["usage"]["total"] == 7
    assert AssistantMessage("assistant").usage is None
    assert "usage" not in AssistantMessage("assistant").to_wire()


@pytest.mark.parametrize("content", [[], [TextContent("first"), TextContent("second")]])
def test_tool_message_owns_mutable_call_id_with_flat_result_content(content):
    message = ToolMessage("tool", content, call_id="original")
    message.call_id = "updated"
    restored = messages_from_wire([message.to_wire()])[0]
    assert isinstance(restored, ToolMessage)
    assert message.role == restored.role == "tool"
    assert restored.to_wire()["role"] == "tool"
    assert restored.call_id == "updated"
    assert [part.text for part in restored.content] == [part.text for part in content]
    assert restored.to_wire()["content"][0]["tool_use_id"] == "updated"


def test_mixed_wire_message_splits_results_without_losing_order_identity_or_origins():
    raw = {
        "role": "user",
        "protocol": "example",
        "content": [
            {"type": "text", "text": "before"},
            {
                "type": "tool_result",
                "tool_use_id": "a",
                "name": "lookup",
                "item": {"id": "result-a", "status": "completed"},
                "content": [
                    {"type": "text", "text": "answer"},
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/a.png"},
                    },
                ],
            },
            {"type": "text", "text": "between"},
            {"type": "tool_result", "tool_use_id": "b", "content": []},
            {"type": "text", "text": "after"},
        ],
    }
    before = deepcopy(raw)
    messages = messages_from_wire([raw])
    assert [type(message) for message in messages] == [
        UserMessage,
        ToolMessage,
        UserMessage,
        ToolMessage,
        UserMessage,
    ]
    assert [message.role for message in messages] == ["user", "tool", "user", "tool", "user"]
    assert [messages[index].content[0].text for index in (0, 2, 4)] == [
        "before",
        "between",
        "after",
    ]
    first, second = messages[1], messages[3]
    assert (first.call_id, first.name, first.item.id, first.item.status) == (
        "a",
        "lookup",
        "result-a",
        "completed",
    )
    assert [type(part) for part in first.content] == [TextContent, ImageContent]
    assert first.origin.path == "$.messages[0].content[1]"
    assert first.content[1].origin.path == "$.messages[0].content[1].content[1]"
    assert second.call_id == "b" and second.content == []
    assert all(message.protocol == "example" for message in messages)
    assert raw == before


@pytest.mark.parametrize("strict", [False, True, None])
def test_all_function_tool_fields_survive_roundtrip(strict):
    supplied = {
        "name": "add",
        "description": "Add numbers",
        "parameters": {"type": "object", "properties": {"a": {"type": "number"}}},
        "strict": strict,
    }
    assert_fields_exercised(FunctionTool, supplied, implicit=("origin",))
    original = FunctionTool(**supplied, origin=Origin("$.original.tool", object()))
    restored = tools_from_wire([original.to_wire()])[0]
    assert_model_equal(restored, original)
    assert restored.origin.path == original.origin.path
    assert restored.origin.value is original.origin.value
    assert restored.to_wire() == original.to_wire()


def test_all_usage_fields_survive_roundtrip():
    supplied = {
        "input": 10,
        "output": 20,
        "total": 30,
        "cached": 4,
        "reasoning": 5,
        "cache_write": 6,
    }
    assert_fields_exercised(Usage, supplied)
    original = Usage(**supplied)
    assert Usage.from_record(original.to_record()) == original
    assert Usage.from_record(Usage().to_record()) == Usage()


def test_stream_usage_roundtrip_preserves_flat_counters_and_ownership():
    import json

    original = Usage(input=10, output=7, cached=3, cache_write=5)
    batch = StreamBatch("anthropic", [{"type": "usage", "usage": original}])
    wire = json.loads(json.dumps(batch.to_wire()))
    assert wire["events"][0]["usage"] == {"input": 10, "output": 7, "cached": 3, "cache_write": 5}
    restored = stream_from_wire([wire])[0].events[0]["usage"]
    assert restored == original and restored is not original
    restored.input = 12
    assert original.input == wire["events"][0]["usage"]["input"] == 10


OPERATIONS = [
    {"type": "start"},
    {
        "type": "metadata",
        "path": ("extension", "session"),
        "values": {"provider_field": {"nested": [False, None]}, "created_at": 123},
    },
    {"type": "usage", "usage": {"input": 4, "output": 2}},
    {
        "type": "snapshot",
        "blocks": [{"ref": ("text", 0, 0), "block": {"type": "text", "text": "done"}}],
    },
    {"type": "reason", "reason": "stop"},
    {"type": "finish", "reason": "tool_calls", "allow_tail": ["usage"]},
    {"type": "block_set", "ref": ("text", 0, 0), "block": {"type": "text", "text": ""}},
    {"type": "block_append", "block": {"type": "text", "text": "extra"}},
    {
        "type": "block_update",
        "ref": ("tool_use", 1, 0),
        "block": {"type": "tool_use", "id": "call-3"},
    },
    {
        "type": "block_delta",
        "ref": ("thinking", 2, 0),
        "field": "feedback_item",
        "path": ("signature",),
        "kind": "thinking",
        "value": "signature-fragment",
    },
    {"type": "block_delta", "ref": ("text", 0, 0), "kind": "text", "field": "text", "value": None},
    {"type": "block_stop", "ref": ("text", 0, 0)},
    {"type": "reason", "reason": "length", "incomplete_details": {"stop_reason": "max_tokens"}},
    {"type": "finish", "reason": "length", "incomplete_details": {"finish_reason": "length"}},
]


@pytest.mark.parametrize("operation", OPERATIONS)
def test_internal_stream_operations_are_preserved_without_dto_reconstruction(operation):
    wire = {"type": "batch", "protocol": "example", "events": [operation]}
    restored = stream_from_wire([wire])[0]
    assert restored.protocol == "example"
    if operation["type"] == "usage":
        assert restored.events == [{"type": "usage", "usage": Usage(input=4, output=2)}]
    else:
        assert restored.events == [operation]
    assert restored.to_wire() == wire


def test_partial_tool_updates_do_not_gain_content_defaults():
    operation = OPERATIONS[8]
    restored = stream_from_wire([{"protocol": "example", "events": [operation]}])[0]
    assert restored.to_wire()["events"][0]["block"] == {"type": "tool_use", "id": "call-3"}


def test_unknown_internal_operations_fail_instead_of_disappearing():
    with pytest.raises(MessageValidationError, match="operation"):
        stream_from_wire([{"protocol": "example", "events": [{"type": "unrecognized"}]}])


def test_unknown_internal_delta_fields_fail_instead_of_disappearing():
    with pytest.raises(MessageValidationError):
        stream_from_wire(
            [
                {
                    "protocol": "example",
                    "events": [
                        {
                            "type": "block_delta",
                            "ref": ("text", 0, 0),
                            "field": "unrecognized",
                            "kind": "text",
                            "value": "value",
                        }
                    ],
                }
            ]
        )


def test_unknown_canonical_content_fails_instead_of_disappearing():
    with pytest.raises(MessageValidationError):
        content_from_wire({"type": "unrecognized"})


@pytest.mark.parametrize("child", [ReasoningContent("private"), ToolCall("a", "f")])
def test_tool_result_rejects_non_result_content_instead_of_dropping_it(child):
    with pytest.raises(MessageValidationError, match="text or image"):
        content_from_wire({"type": "tool_result", "tool_use_id": "a", "content": [child.to_wire()]})


def test_generation_rejects_non_string_visible_reasoning():
    with pytest.raises(MessageValidationError, match="content"):
        generation_input([AssistantMessage("assistant", [ReasoningContent(reasoning=123)])], None)


EVENTS = [
    {"type": "start", "protocol": "openai_chat"},
    {
        "type": "block_start",
        "index": 0,
        "source_ref": ("text", 0, 0),
        "block": TextContent("", item=identity()),
    },
    {
        "type": "delta",
        "index": 0,
        "source_ref": ("thinking", 0, 0),
        "field": "reasoning",
        "value": "reason",
    },
    {"type": "block_stop", "index": 0, "block": TextContent("answer")},
    {
        "type": "block",
        "index": 1,
        "block": ReasoningContent(feedback_item={"type": "redacted_thinking", "data": "opaque"}),
    },
    {
        "type": "tool",
        "index": 2,
        "source_ref": ("tool_use", 1, 0),
        "tool_index": 0,
        "block": ToolCall("call-3", "add", {"a": 19, "b": 23}, item=identity()),
    },
    {
        "type": "finish",
        "reason": "tool_calls",
        "messages": [AssistantMessage("assistant", [TextContent("answer")], item=identity())],
        "metadata": {"response_id": "response-1"},
        "output_blocks": [StreamBlock(0, TextContent("answer"), ("text", 0, 0))],
    },
]


@pytest.mark.parametrize("supplied", EVENTS)
def test_public_message_events_survive_roundtrip(supplied):
    original = MessageEvent(**supplied)
    assert_model_equal(MessageEvent.from_wire(original.to_wire()), original)


def test_public_event_fixtures_exercise_every_field():
    assert_fields_exercised(MessageEvent, {key for supplied in EVENTS for key in supplied})


def test_complete_middleware_envelope_survives_roundtrip():
    supplied = {
        "messages": [UserMessage("user", [TextContent("question")], item=identity())],
        "tools": [FunctionTool("add", parameters={"type": "object"}, strict=False)],
        "stream": [MessageEvent(**event) for event in EVENTS],
        "usage": Usage(input=4, output=2, total=6, cached=0, reasoning=1),
    }
    assert_fields_exercised(ProtocolMiddleWare, supplied)
    original = ProtocolMiddleWare(**supplied)
    wire = original.to_wire()
    restored = ProtocolMiddleWare(
        messages=messages_from_wire(wire["messages"]),
        tools=tools_from_wire(wire["tools"]),
        stream=[MessageEvent.from_wire(event) for event in wire["chunks"]],
        usage=Usage.from_record(wire["usage"]),
    )
    assert restored.to_wire() == wire
    assert dict(restored) == wire


def test_internal_stream_dto_is_not_a_public_model():
    assert "AssistantMessageChunk" not in my_llm.__all__
    assert not hasattr(my_llm, "AssistantMessageChunk")


@pytest.mark.parametrize(
    "wire,field",
    [
        ({}, "type"),
        ({"type": "text"}, "text"),
        ({"type": "thinking"}, "reasoning"),
        ({"type": "image"}, "source"),
        ({"type": "image", "source": {}}, "source.type"),
        ({"type": "tool_use"}, "id"),
        ({"type": "tool_use", "id": "call"}, "name"),
        ({"type": "tool_use", "id": "call", "name": "f"}, "input"),
        ({"type": "tool_result"}, "tool_use_id"),
        ({"type": "tool_result", "tool_use_id": "call"}, "content"),
    ],
)
def test_content_reader_reports_missing_canonical_fields(wire, field):
    with pytest.raises(MessageValidationError) as captured:
        content_from_wire(wire, "$.block")
    assert f"$.block.{field}:" in str(captured.value)


@pytest.mark.parametrize(
    "reader,wire,path",
    [
        (content_from_wire, None, "$"),
        (content_from_wire, {"type": "text", "text": "", "item": []}, "$.item"),
        (messages_from_wire, [{}], "$.messages[0].role"),
        (messages_from_wire, [{"role": "user"}], "$.messages[0].content"),
        (messages_from_wire, [{"role": "user", "content": None}], "$.messages[0].content"),
        (tools_from_wire, [{}], "$.tools[0].functions"),
        (tools_from_wire, [{"functions": [{}]}], "$.tools[0].functions[0].name"),
        (stream_from_wire, [{"protocol": "example"}], "$.chunks[0].events"),
        (stream_from_wire, [{"protocol": "example", "events": [None]}], "$.chunks[0].events[0]"),
        (MessageEvent.from_wire, {"type": "delta"}, "$.chunks[0].field"),
        (
            MessageEvent.from_wire,
            {"type": "block", "block": {"type": "thinking", "reasoning": 123}},
            "$.chunks[0].block.reasoning",
        ),
    ],
)
def test_public_wire_readers_report_structural_errors(reader, wire, path):
    with pytest.raises(MessageValidationError) as captured:
        reader(wire)
    assert path in str(captured.value)


@pytest.mark.parametrize("target", [*my_llm.MyCodec()._codecs, "middleware"])
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("policy", ["raise", "ignore", "hook"])
@pytest.mark.parametrize(
    "event",
    [
        {"type": "unknown"},
        {"type": "delta", "field": "unknown", "value": "x"},
        {"type": "block", "block": {"type": "thinking", "reasoning": 123}},
    ],
)
def test_decode_validates_raw_and_typed_public_events_before_rendering(
    target, typed, policy, event
):
    value = dict(event)
    if typed:
        if "block" in value:
            value["block"] = ReasoningContent(reasoning=123)
        value = MessageEvent(**value)

    def hook(*args):
        pytest.fail("malformed middleware must not invoke semantic-loss hooks")

    codec = my_llm.MyCodec(policy, input_semantic_loss_hook=hook, output_semantic_loss_hook=hook)
    with pytest.raises(MessageValidationError):
        codec.decode(
            chunks=[value, MessageEvent("finish", reason="stop")],
            target_format=target,
            input_format="openai_chat",
        )


def test_decode_revalidates_public_events_mutated_after_encoding():
    from tests.helpers.protocols import stream_events

    codec = my_llm.MyCodec()
    encoded = codec.encode(chunks=stream_events("openai_chat"), input_format="openai_chat")
    next(event for event in encoded.stream if event.type == "delta").field = "unknown"
    with pytest.raises(MessageValidationError, match="delta field"):
        codec.decode(chunks=encoded.stream, target_format="openai_chat")


@pytest.mark.parametrize("typed", [False, True])
def test_decode_rejects_internal_operation_batches(typed):
    batch = StreamBatch("openai_chat", [])
    with pytest.raises(MessageValidationError, match="event"):
        my_llm.MyCodec().decode(
            chunks=[batch if typed else batch.to_wire()],
            target_format="openai_chat",
        )


@pytest.mark.parametrize("target", ["openai_chat", "middleware"])
def test_decode_checks_required_content_before_rendering(target):
    with pytest.raises(MessageValidationError, match="reasoning"):
        my_llm.MyCodec().decode(
            messages=[{"role": "assistant", "content": [{"type": "thinking", "reasoning": 123}]}],
            target_format=target,
            input_format="openai_chat",
        )


def test_wire_validation_does_not_wrap_application_copy_errors():
    class ApplicationValue:
        def __deepcopy__(self, memo):
            raise KeyError("application failure")

    with pytest.raises(KeyError, match="application failure"):
        content_from_wire(
            {"type": "tool_use", "id": "call", "name": "f", "input": {"x": ApplicationValue()}}
        )


@pytest.mark.parametrize(
    "operation",
    [
        {"type": "block_update", "ref": ("text", 0, 0), "block": {"type": "unknown"}},
        {
            "type": "block_delta",
            "ref": ("text", 0, 0),
            "kind": "unknown",
            "field": "text",
            "value": "x",
        },
    ],
)
def test_partial_operations_still_require_a_known_content_kind(operation):
    wire = StreamBatch("openai_chat", [operation]).to_wire()
    with pytest.raises(MessageValidationError, match="content type"):
        stream_from_wire([wire])


@pytest.mark.parametrize(
    "name,value",
    [
        ("validate_content", {"type": "thinking", "reasoning": "reason"}),
        (
            "validate_messages",
            [{"role": "user", "content": [{"type": "text", "text": "question"}]}],
        ),
        ("validate_tools", [{"functions": [{"name": "f"}]}]),
        ("validate_operations", [{"protocol": "openai_chat", "events": OPERATIONS}]),
        (
            "validate_events",
            [{"type": "finish", "reason": "stop", "messages": [], "output_blocks": []}],
        ),
    ],
)
def test_internal_validators_do_not_format_success_paths(name, value):
    import my_llm.middleware.validation as middleware

    class FailureOnlyPath(str):
        def __format__(self, spec):
            pytest.fail("valid wire data must not format an error path")

    assert getattr(middleware, name)(value, path=FailureOnlyPath("$.custom")) is None


@pytest.mark.parametrize(
    "name,value,path",
    [
        (
            "validate_content",
            {
                "type": "tool_result",
                "tool_use_id": "call",
                "content": [{"type": "image", "source": {}}],
            },
            "$.custom.content[0].source.type",
        ),
        (
            "validate_messages",
            [{"role": "assistant", "content": [{"type": "thinking", "reasoning": 123}]}],
            "$.custom[0].content[0].reasoning",
        ),
        ("validate_tools", [{"functions": [{"name": "f"}, {}]}], "$.custom[0].functions[1].name"),
        (
            "validate_operations",
            [{"protocol": "example", "events": [{"type": "metadata", "path": None, "values": {}}]}],
            "$.custom[0].events[0].path",
        ),
        (
            "validate_operations",
            [
                {
                    "protocol": "example",
                    "events": [
                        {
                            "type": "snapshot",
                            "blocks": [{"ref": ("text", 0, 0), "block": {"type": "text"}}],
                        }
                    ],
                }
            ],
            "$.custom[0].events[0].blocks[0].block.text",
        ),
        (
            "validate_events",
            [{"type": "finish", "messages": [{"role": "user", "content": [{"type": "text"}]}]}],
            "$.custom[0].messages[0].content[0].text",
        ),
        (
            "validate_events",
            [
                {
                    "type": "finish",
                    "output_blocks": [
                        {"index": 0, "block": {"type": "thinking", "reasoning": 123}}
                    ],
                }
            ],
            "$.custom[0].output_blocks[0].block.reasoning",
        ),
    ],
)
def test_internal_validators_preserve_nested_error_paths(name, value, path):
    import my_llm.middleware.validation as middleware

    with pytest.raises(MessageValidationError) as captured:
        getattr(middleware, name)(value, path="$.custom")
    assert str(captured.value).startswith(f"{path}:")


@pytest.mark.parametrize(
    "finish",
    [
        {"type": "finish"},
        {"type": "finish", "reason": "stop"},
        {"type": "finish", "messages": []},
        {"type": "finish", "output_blocks": []},
    ],
)
def test_finish_structures_are_optional(finish):
    from my_llm.middleware.validation import validate_events

    validate_events([finish])


def test_event_structured_fields_must_match_the_event_kind():
    from my_llm.middleware.validation import validate_events

    with pytest.raises(MessageValidationError, match=r"chunks\[0\].messages"):
        validate_events([{"type": "delta", "field": "text", "value": "x", "messages": []}])
