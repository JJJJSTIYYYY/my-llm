"""Explicit usage expectations from the native counter definitions."""

import pytest

from my_llm import MyCodec, Usage
from my_llm.runtime.state import StreamState
from tests.helpers.protocols import PROTOCOLS, stream_events


def convert_usage(value, source, target):
    codec = MyCodec()
    usage = codec._codecs[source].encoder.usage(value)
    assert usage is None or isinstance(usage, Usage)
    return codec._codecs[target].decoder.usage(usage)


@pytest.mark.parametrize("source", PROTOCOLS)
@pytest.mark.parametrize("target", PROTOCOLS)
def test_plain_accounting_translates_through_usage_between_all_protocols(source, target):
    native = {
        "openai_chat": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17},
        "openai_responses": {"input_tokens": 10, "output_tokens": 7, "total_tokens": 17},
        "anthropic": {"input_tokens": 10, "output_tokens": 7},
    }
    codec = MyCodec()
    usage = codec._codecs[source].encoder.usage(native[source])
    assert usage.input == 10 and usage.output == 7
    assert usage.total == (None if source == "anthropic" else 17)
    converted = codec._codecs[target].decoder.usage(usage)
    restored = codec._codecs[target].encoder.usage(converted)
    assert restored.input == usage.input and restored.output == usage.output
    assert restored.total == (None if target == "anthropic" else 17)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_encoded_operations_and_stream_state_keep_usage_models_without_serializing(
    monkeypatch, protocol
):
    def unexpected_serialization(self):
        pytest.fail("live usage accounting was serialized to a dictionary")

    monkeypatch.setattr(Usage, "to_record", unexpected_serialization)
    encoded = MyCodec()._encode_chunks(chunks=stream_events(protocol), input_format=protocol)
    updates = [
        event["usage"] for batch in encoded for event in batch.events if event["type"] == "usage"
    ]
    assert updates and all(isinstance(usage, Usage) for usage in updates)
    state = StreamState("demo")
    state.feed(encoded)
    state.finish()
    assert isinstance(state.usage, Usage)
    assert state.usage.input == 1 and state.usage.output == 2
    assert state.usage is not updates[0]


@pytest.mark.parametrize(
    "source,value,target,expected",
    [
        (
            "anthropic",
            {
                "input_tokens": 2,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 5,
                "output_tokens": 7,
            },
            "openai_responses",
            {
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 5},
                "output_tokens": 7,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 17,
            },
        ),
        (
            "openai_responses",
            {
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 5},
                "output_tokens": 7,
                "output_tokens_details": {"reasoning_tokens": 2},
                "total_tokens": 17,
            },
            "anthropic",
            {
                "input_tokens": 2,
                "cache_read_input_tokens": 3,
                "cache_creation_input_tokens": 5,
                "output_tokens": 7,
            },
        ),
    ],
)
def test_counters_follow_native_accounting(source, value, target, expected):
    assert convert_usage(value, source, target) == expected


@pytest.mark.parametrize("target", ["openai_chat", "openai_responses"])
def test_a_total_does_not_invent_missing_input_output_counts(target):
    assert convert_usage({"total_tokens": 3}, "openai_chat", target) is None
