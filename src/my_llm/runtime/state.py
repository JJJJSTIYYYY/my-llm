"""Request-owned accumulation of explicit, provider-independent stream operations."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any
from uuid import uuid4

from my_llm.basic.exceptions import IncompleteStreamError, ResponseIncompleteError
from my_llm.basic.semantic_loss import Originated
from my_llm.codec.shared.conversion import arguments, source_protocol
from my_llm.codec.shared.stream import operations
from my_llm.middleware.stream import StreamBatch
from my_llm.middleware.usage import Usage
from my_llm.utils.data import capture


def _located(value: dict, source: dict) -> dict:
    """Carry source provenance into a newly assembled event or content dictionary."""
    if isinstance(source, Originated):
        return Originated(value, source.origin_path, source.origin_value)
    return value


@dataclass(slots=True)
class BlockState:
    """Recognized content and lifecycle for one block."""

    index: int
    content: dict
    source_ref: tuple[str, int, int] | None = None
    fragments: dict[str, list[str]] = field(default_factory=dict)
    feedback_fragments: dict[tuple[str, ...], list[str]] | None = None
    feedback_text_field: str | None = None
    argument_parts: list[str] | None = None
    emitted: bool = False
    closed: bool = False
    source_closed: bool = False
    text_sent: int = 0
    _materialized: dict | None = field(default=None, init=False, repr=False)

    @property
    def text_field(self) -> str | None:
        """Return the user-visible text field; opaque feedback has no delta output."""
        kind = self.content.get("type")
        if kind == "text":
            return "text"
        return (
            "reasoning"
            if kind == "thinking" and self.content.get("reasoning") is not None
            else None
        )

    def materialize(self) -> dict:
        """Borrow this version's materialized content within the request.

        Nested content is already owned by this state. Mutations replace nested
        containers and invalidate the cache, so earlier materialized versions
        remain stable without copying their entire trees.
        """
        if self._materialized is None:
            block = _located(self.content.copy(), self.content)
            for name, parts in self.fragments.items():
                block[name] = (block.get(name) or "") + "".join(parts)
            if self.feedback_fragments or self.feedback_text_field is not None:
                feedback = block.get("feedback_item")
                if isinstance(feedback, dict):
                    feedback = feedback.copy()
                for path, parts in (self.feedback_fragments or {}).items():
                    if path:
                        target = feedback
                        for key in path[:-1]:
                            child = target.get(key, {}).copy()
                            target[key] = child
                            target = child
                        target[path[-1]] = (target.get(path[-1]) or "") + "".join(parts)
                    else:
                        feedback = (feedback or "") + "".join(parts)
                if self.feedback_text_field is not None:
                    feedback[self.feedback_text_field] = block.get("reasoning") or ""
                block["feedback_item"] = feedback
            if block.get("type") == "tool_use":
                if self.argument_parts is not None:
                    block["input"] = arguments("".join(self.argument_parts) or "{}")
                block.setdefault("input", {})
            self._materialized = block
        return self._materialized

    def invalidate(self) -> None:
        """Discard the materialized snapshot after a block changes."""
        self._materialized = None

    def replace(self, content: dict) -> None:
        """Replace a block snapshot, rejecting contradictions with text already emitted."""
        name = self.text_field
        if name and self.text_sent:
            previous = ((self.content.get(name) or "") + "".join(self.fragments.get(name, ())))[
                : self.text_sent
            ]
            if not (content.get(name) or "").startswith(previous):
                raise IncompleteStreamError("final block contradicts already emitted text")
        self.content = capture(content)
        self.fragments.clear()
        self.feedback_fragments = None
        self.feedback_text_field = None
        self.argument_parts = None
        self.invalidate()


class StreamState:
    """Accumulate one response; tools and following blocks wait for successful EOF.

    Source references address updates, while list position fixes output order.
    Independent blocks are appended explicitly, without synthetic source keys.
    """

    def __init__(self, model: str) -> None:
        """Initialize isolated response metadata, block state and completion markers."""
        self.metadata: dict[str, Any] = {"response_id": f"generated_{uuid4().hex}", "model": model}
        self._blocks: list[BlockState] = []
        self._references: dict[tuple[str, int, int], BlockState] = {}
        self._deferred_from: int | None = None
        self.reason: str | None = None
        self.incomplete_details: dict | None = None
        self.usage: Usage | None = None
        self.source_protocol: str | None = None
        self.terminal = False
        self._terminal_tail: set[str] = set()
        self.started = False
        self.finished = False
        self.sequence_number = 0
        self.stream_indices: dict[tuple, int] = {}
        self.result: Any = None
        self.close_requested = False
        self._final_messages: list[dict] | None = None

    def _new_block(self, content: dict) -> BlockState:
        """Append an owned block and defer output from the first tool call onward."""
        block = BlockState(len(self._blocks), capture(content))
        self._blocks.append(block)
        if content.get("type") == "tool_use" and self._deferred_from is None:
            self._deferred_from = block.index
        return block

    def _block(self, ref: tuple[str, int, int] | list, kind: str) -> BlockState:
        """Resolve a source reference, allocating an empty block on its first update."""
        # JSON round trips turn the named tuple into a list.
        ref = tuple(ref)
        if ref not in self._references:
            content = {"type": kind}
            if kind in ("text", "thinking"):
                content["text" if kind == "text" else "reasoning"] = "" if kind == "text" else None
            self._references[ref] = self._new_block(content)
            self._references[ref].source_ref = ref
        return self._references[ref]

    def _capture_origin(self, block: BlockState, event: dict) -> None:
        """Attach source provenance when a referenced block first acquires it."""
        if isinstance(event, Originated) and not isinstance(block.content, Originated):
            block.content = Originated(block.content, event.origin_path, event.origin_value)
            block.invalidate()

    def _start(self) -> list[dict]:
        """Emit the public start event at most once."""
        if self.started:
            return []
        self.started = True
        return [{"type": "start"}]

    def _deferred(self, block: BlockState) -> bool:
        """Whether this block must wait until successful stream finalization."""
        return self._deferred_from is not None and block.index >= self._deferred_from

    def feed(self, chunks: list[dict | StreamBatch]) -> list[dict]:
        """Apply encoded operations and return public events ready for delivery.

        chunks contains middleware batches already checked by the encoder boundary.
        Keep one source protocol per response and dispatch operations to block,
        metadata, usage and completion handlers. Emit eligible text incrementally;
        tool calls and all following blocks remain deferred until finish succeeds.

        Raise IncompleteStreamError for mixed source protocols, updates after an
        incompatible terminal event, contradictory snapshots or a finalized state.
        A protocol terminal operation records completion but does not finalize the
        response; the caller must invoke finish after upstream exhaustion.
        """
        if self.finished:
            raise IncompleteStreamError("stream has already been finalized")
        result = []
        for chunk in chunks:
            if isinstance(chunk, StreamBatch):
                origin, batch = chunk.protocol, chunk.events
            else:
                origin, batch = source_protocol(chunk), operations(chunk)
            if origin is not None:
                if self.source_protocol not in (None, origin):
                    raise IncompleteStreamError("stream mixes source protocols")
                self.source_protocol = origin
                self.metadata["source_protocol"] = origin
            for event in batch:
                if self.terminal and event["type"] not in self._terminal_tail:
                    if event["type"] in ("metadata", "usage"):
                        continue  # Optional tails cannot invalidate a completed response.
                    raise IncompleteStreamError("event received after protocol terminal event")
                result.extend(_HANDLERS[event["type"]](self, event))
        return result

    def _metadata(self, event: dict) -> list[dict]:
        """Merge valid auxiliary updates atomically; ignore unparseable metadata."""
        path, values = event.get("path"), event.get("values")
        if (
            not isinstance(path, (list, tuple))
            or not isinstance(values, dict)
            or not all(isinstance(key, str) for key in path)
        ):
            return []
        try:
            update = capture(values)
            root = dict(self.metadata)
            target = root
            for key in path:
                previous = target.get(key, {})
                if not isinstance(previous, dict):
                    return []
                child = dict(previous)
                target[key] = child
                target = child
            target.update(update)
        except Exception:
            return []
        self.metadata = root
        return []

    def _usage(self, event: dict) -> list[dict]:
        """Merge reported usage counters without clearing previously reported fields."""
        update = event.get("usage")
        if not isinstance(update, Usage):
            return []
        if self.usage is None:
            self.usage = replace(update)
        else:
            for counter in fields(Usage):
                value = getattr(update, counter.name)
                if value is not None:
                    setattr(self.usage, counter.name, value)
        return []

    def _begin(self, event: dict) -> list[dict]:
        """Handle an upstream start operation through the shared one-time start event."""
        return self._start()

    def _reason(self, event: dict) -> list[dict]:
        """Record the finish reason and, for finish operations, allowed trailing updates."""
        self.reason = event.get("reason") or self.reason
        if "incomplete_details" in event:
            self.incomplete_details = capture(event["incomplete_details"])
        if event["type"] == "finish":
            self.terminal = True
            self._terminal_tail = set(event.get("allow_tail", ()))
        return []

    def _snapshot(self, event: dict) -> list[dict]:
        """Replace final source-addressed blocks, rejecting omitted streamed references."""
        references = {tuple(entry["ref"]) for entry in event["blocks"]}
        if self._references.keys() - references:
            raise IncompleteStreamError("final snapshot omits streamed blocks")
        # Equal text can belong to distinct blocks. Identity comes from encoders.
        for entry in event["blocks"]:
            block = self._block(entry["ref"], entry["block"]["type"])
            block.replace(entry["block"])
        return []

    def _set_block(self, event: dict) -> list[dict]:
        """Replace a referenced block, supply a missing tool ID and publish eligible output."""
        content = event["block"]
        block = self._block(event["ref"], content["type"])
        block.replace(content)
        block.feedback_text_field = event.get("feedback_text_field")
        if content.get("type") == "tool_use" and not block.content.get("id"):
            block.content["id"] = f"call_{uuid4().hex}"
        return self._publish(block)

    def _append_block(self, event: dict) -> list[dict]:
        """Append a complete independent block and publish it when ordering permits."""
        block = self._new_block(event["block"])
        if block.content.get("type") == "tool_use" and not block.content.get("id"):
            block.content["id"] = f"call_{uuid4().hex}"
        block.source_closed = True
        return self._publish(block)

    def _update_block(self, event: dict) -> list[dict]:
        """Merge recognized identity or feedback fields without emitting a delta."""
        patch = {
            key: capture(event["block"][key])
            for key in ("type", "id", "name", "feedback_item")
            if key in event["block"]
        }
        block = self._block(event["ref"], patch["type"])
        self._capture_origin(block, event)
        block.content = _located({**block.content, **patch}, block.content)
        if "feedback_item" in patch:
            block.feedback_fragments = None
            block.feedback_text_field = None
        block.invalidate()
        return []

    def _delta(self, event: dict) -> list[dict]:
        """Accumulate native feedback privately and emit eligible visible text deltas."""
        name, value = event["field"], event["value"]
        block = self._block(event["ref"], event["kind"])
        self._capture_origin(block, event)
        if name == "reasoning" and block.content.get("reasoning") is None:
            block.content["reasoning"] = ""
        block.invalidate()
        if name == "feedback_item":
            path = tuple(event.get("path", ()))
            if block.feedback_fragments is None:
                block.feedback_fragments = {}
            parts = block.feedback_fragments.get(path)
            if parts is None:
                parts = []
                block.feedback_fragments[path] = parts
            parts.append(value)
            return []
        if name == "arguments":
            if block.argument_parts is None:
                block.argument_parts = []
            block.argument_parts.append(value)
            return []
        parts = block.fragments.get(name)
        if parts is None:
            parts = []
            block.fragments[name] = parts
        parts.append(value)
        if name != block.text_field or self._deferred(block):
            return []
        return self._emit_text(block, value)

    def _stop_block(self, event: dict) -> list[dict]:
        """Record source closure and close a visible text block unless output is deferred."""
        block = self._references.get(tuple(event["ref"]))
        if block is None:
            return []
        block.source_closed = True
        return [] if self._deferred(block) else self._close(block)

    def _emit_text(self, block: BlockState, value: str) -> list[dict]:
        """Emit start/block-start as needed, then the next visible text fragment."""
        result = self._start()
        if not block.emitted:
            block.emitted = True
            result.append(
                _located(
                    {
                        "type": "block_start",
                        "index": block.index,
                        "source_ref": block.source_ref,
                        "block": block.content,
                    },
                    block.content,
                )
            )
        if value:
            block.text_sent += len(value)
            result.append(
                _located(
                    {
                        "type": "delta",
                        "index": block.index,
                        "source_ref": block.source_ref,
                        "field": block.text_field,
                        "value": value,
                    },
                    block.content,
                )
            )
        return result

    def _close(self, block: BlockState) -> list[dict]:
        """Emit block-stop once for a previously emitted text or reasoning block."""
        if not block.emitted or block.closed or block.text_field is None:
            return []
        block.closed = True
        return [
            _located(
                {
                    "type": "block_stop",
                    "index": block.index,
                    "source_ref": block.source_ref,
                    "block": block.materialize(),
                },
                block.content,
            )
        ]

    def _publish(
        self, block: BlockState, *, final: bool = False, tool_index: int = 0
    ) -> list[dict]:
        """Render unsent block content while preserving deferred tool-call output order."""
        if not final and self._deferred(block):
            return []
        if block.text_field is not None:
            content = block.materialize()
            result = self._emit_text(
                block, (content.get(block.text_field) or "")[block.text_sent :]
            )
            if final or block.source_closed:
                result.extend(self._close(block))
            return result
        if block.emitted:
            return []
        block.emitted = True
        # These events stay inside the pipeline; public decoder outputs own
        # their values. Reuse the already validated nested content here.
        content = block.materialize()
        event = {
            "type": "block",
            "index": block.index,
            "source_ref": block.source_ref,
            "block": content,
        }
        if content.get("type") == "tool_use":
            event.update(type="tool", tool_index=tool_index)
        return [*self._start(), _located(event, block.content)]

    def messages(self, *, partial: bool = False) -> list[dict]:
        """Return an independent canonical assistant-message snapshot.

        Completed snapshots reuse finalized content before copying it for the
        caller. partial=True excludes all tool calls when closing early or
        reporting a stream failure, without parsing unfinished argument JSON.
        """
        if self._final_messages is not None and not partial:
            return capture(self._final_messages)
        content = [
            block.materialize()
            for block in self._blocks
            if not partial or block.content.get("type") != "tool_use"
        ]
        return capture(
            [{"role": "assistant", "content": content, "protocol": self.source_protocol}]
        )

    def result_snapshot(self, *, partial: bool = False) -> dict:
        """Borrow canonical messages and indexed blocks for result conversion.

        Both views share the same materialized content and retain source references
        so codecs can preserve native item boundaries. Partial snapshots exclude
        tool calls before materialization, without parsing unfinished arguments.
        This internal snapshot borrows request-owned leaves; result conversion owns
        the values delivered to the caller. Use messages() for an independent copy.
        """
        content = []
        output_blocks = []
        for block in self._blocks:
            if partial and block.content.get("type") == "tool_use":
                continue
            materialized = block.materialize()
            content.append(materialized)
            output_blocks.append(
                {"index": block.index, "source_ref": block.source_ref, "block": materialized}
            )
        return {
            "messages": [
                {"role": "assistant", "content": content, "protocol": self.source_protocol}
            ],
            "output_blocks": output_blocks,
        }

    def finish(self) -> list[dict]:
        """Finalize a successfully exhausted upstream stream and release deferred events.

        Require a protocol terminal operation and a state that has not already
        finished. Materialize every block, parsing tool arguments as JSON objects,
        before publishing any deferred calls. Then flush remaining blocks in output
        order and append a finish event with canonical messages and indexed blocks.
        A tool-bearing response defaults to the tool_calls reason when needed.

        Cache the canonical final messages and mark the state finished. The caller
        still owns result rendering and publication of the public result/usage.
        Missing completion raises IncompleteStreamError. A native incomplete
        termination with tool calls raises ResponseIncompleteError before parsing
        or publishing their arguments. Otherwise malformed tool arguments raise
        MessageValidationError before tool events are returned.
        """
        if self.finished:
            raise IncompleteStreamError("stream has already been finalized")
        if not self.terminal:
            raise IncompleteStreamError("stream ended without its protocol's terminal event")
        if self._deferred_from is not None and self.incomplete_details is not None:
            raise ResponseIncompleteError(
                "provider generation ended before tool calls completed",
                details=self.incomplete_details,
            )
        # Validate every call before publishing any of them or marking success.
        snapshot = self.result_snapshot()
        result = self._start()
        tool_index = 0
        for block in self._blocks:
            result.extend(self._publish(block, final=True, tool_index=tool_index))
            tool_index += block.content.get("type") == "tool_use"
        reason = self.reason or "stop"
        if tool_index and reason == "stop":
            reason = "tool_calls"
        result.append(
            {
                "type": "finish",
                "reason": reason,
                **snapshot,
            }
        )
        self._final_messages = snapshot["messages"]
        self.finished = True
        return result


_HANDLERS = {
    "start": StreamState._begin,
    "metadata": StreamState._metadata,
    "usage": StreamState._usage,
    "snapshot": StreamState._snapshot,
    "reason": StreamState._reason,
    "finish": StreamState._reason,
    "block_set": StreamState._set_block,
    "block_append": StreamState._append_block,
    "block_update": StreamState._update_block,
    "block_delta": StreamState._delta,
    "block_stop": StreamState._stop_block,
}
