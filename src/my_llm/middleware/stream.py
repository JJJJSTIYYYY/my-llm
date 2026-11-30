"""Typed stream operations, public events, item identities and usage counters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from my_llm.middleware.models import (
    Message,
    MessageContent,
    ProtocolValue,
    content_from_validated_wire,
    messages_from_validated_wire,
)
from my_llm.middleware.usage import Usage
from my_llm.middleware.validation import validate_events, validate_operations
from my_llm.utils.data import capture


@dataclass(slots=True)
class StreamBatch(ProtocolValue):
    """Encoder operations for the state machine, separate from public MessageEvent.

    Operations are owned by the encoder, with Usage values retained as models.
    Incomplete block patches remain dictionaries. Wire projections serialize token
    accounting only at the boundary; encoders construct batches directly and live
    conversion borrows events without a wire round trip.
    """

    protocol: str
    events: list[dict]

    def to_wire(self) -> dict:
        """Project accounting models to flat records; borrow other operation payloads."""
        return {
            "type": "batch",
            "protocol": self.protocol,
            "events": [
                {**event, "usage": event["usage"].to_record()}
                if event.get("type") == "usage" and isinstance(event.get("usage"), Usage)
                else event
                for event in self.events
            ],
        }


@dataclass(slots=True)
class StreamBlock(ProtocolValue):
    """A completed block in a finish event's indexed output snapshot.

    ``index`` identifies its middleware stream position; ``block`` contains the
    finalized typed content. ``source_ref`` retains its source item/part address,
    independently of target-protocol filtering and output positions.
    """

    index: int
    block: MessageContent
    source_ref: tuple[str, int, int] | None = None

    def to_wire(self) -> dict:
        """Project the indexed terminal block using canonical content fields."""
        return {
            "index": self.index,
            "source_ref": self.source_ref,
            "block": self.block.to_wire(),
        }


@dataclass(slots=True)
class MessageEvent(ProtocolValue):
    """Public middleware stream event after tool assembly and EOF validation.

    Text/reasoning deltas use ``field`` and ``value``. A ``tool`` event holds a
    complete ToolCall in ``block`` and arrives only after source EOF. ``finish``
    contains the completed assistant history in ``messages``. Request usage is
    available on the final middleware stream.result, after successful exhaustion;
    events do not publish it. Each event owns its mutable values.

    ``protocol`` identifies the source protocol. On ``finish``, ``output_blocks``
    retains finalized indexed content and ``metadata`` carries only the source
    context explicitly extracted by its encoder. Preserve these fields when
    saving events with ``to_wire()``. A complete saved sequence can be supplied
    to a new MyCodec instance without any private state from the original call.
    """

    type: Literal["start", "block_start", "delta", "block_stop", "block", "tool", "finish"]
    index: int | None = None
    source_ref: tuple[str, int, int] | None = None
    block: MessageContent | None = None
    tool_index: int | None = None
    field: Literal["text", "reasoning"] | None = None
    value: str | None = None
    reason: str | None = None
    messages: list[Message] | None = None
    protocol: str | None = None
    metadata: dict | None = None
    output_blocks: list[StreamBlock] | None = None

    @classmethod
    def from_wire(cls, event: dict) -> MessageEvent:
        """Read a public event, raising MessageValidationError for malformed wire data."""
        validate_events((event,))
        return cls.from_validated_wire(event)

    @classmethod
    def from_validated_wire(cls, event: dict) -> MessageEvent:
        """Project an event already checked by validate_events without revalidating it."""
        return cls(
            type=event["type"],
            index=event.get("index"),
            source_ref=tuple(event["source_ref"]) if event.get("source_ref") is not None else None,
            block=content_from_validated_wire(event["block"]) if "block" in event else None,
            tool_index=event.get("tool_index"),
            field=event.get("field"),
            value=event.get("value"),
            reason=event.get("reason"),
            messages=messages_from_validated_wire(event["messages"])
            if "messages" in event
            else None,
            protocol=event.get("protocol"),
            metadata=capture(event["metadata"]) if "metadata" in event else None,
            output_blocks=[
                StreamBlock(
                    entry["index"],
                    content_from_validated_wire(entry["block"]),
                    tuple(entry["source_ref"]) if entry.get("source_ref") is not None else None,
                )
                for entry in event["output_blocks"]
            ]
            if "output_blocks" in event
            else None,
        )

    def to_wire(self) -> dict:
        """Project present public event fields and nested typed content/messages."""
        result = {"type": self.type}
        for name in ("index", "source_ref", "tool_index", "field", "value", "reason", "protocol"):
            if (value := getattr(self, name)) is not None:
                result[name] = value
        if self.block is not None:
            result["block"] = self.block.to_wire()
        if self.messages is not None:
            result["messages"] = [message.to_wire() for message in self.messages]
        if self.metadata is not None:
            result["metadata"] = self.metadata
        if self.output_blocks is not None:
            result["output_blocks"] = [entry.to_wire() for entry in self.output_blocks]
        return result


def stream_from_wire(values: list) -> list[StreamBatch]:
    """Read saved batches and restore usage; live encoders construct batches directly."""
    validate_operations(values, tolerate_auxiliary=True)
    return [
        StreamBatch(
            value["protocol"],
            [
                {**event, "usage": Usage.from_record(event.get("usage"))}
                if event.get("type") == "usage" and not isinstance(event.get("usage"), Usage)
                else event
                for event in value["events"]
            ],
        )
        for value in values
    ]
