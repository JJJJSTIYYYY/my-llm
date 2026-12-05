"""SDK-independent message, content and function-tool models with wire projections."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from os import stat_result
from typing import Any, Literal

from jsonschema.protocols import Validator
from jsonschema.validators import validator_for

from my_llm.basic.exceptions import ConfigurationError, MessageValidationError
from my_llm.basic.semantic_loss import originated
from my_llm.middleware.usage import Usage
from my_llm.middleware.validation import validate_content, validate_messages, validate_tools
from my_llm.utils.data import capture
from my_llm.utils.json_schema import json_schema_errors, object_json_schema

type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]


@dataclass(slots=True)
class Origin:
    path: str
    value: object = dataclass_field(compare=False)

    @classmethod
    def from_value(cls, value: object, path: str) -> Origin:
        """Preserve existing provenance or locate an unannotated canonical value."""
        return cls(
            getattr(value, "origin_path", path),
            getattr(value, "origin_value", value),
        )


class ProtocolValue(Mapping[str, object]):
    """Read-only mapping projection; model attributes remain directly editable."""

    __slots__ = ()

    def to_wire(self) -> dict:
        """Return the canonical dictionary projection implemented by each model."""
        raise NotImplementedError

    def __getitem__(self, key: str):
        """Read a field from this model's canonical mapping projection."""
        return self.to_wire()[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate field names in this model's canonical mapping projection."""
        return iter(self.to_wire())

    def __len__(self) -> int:
        """Count fields in this model's canonical mapping projection."""
        return len(self.to_wire())


def _located(value: dict, origin: Origin | None) -> dict:
    """Attach optional source provenance outside the wire payload keys."""
    return originated(value, origin.path, origin.value) if origin is not None else value


@dataclass(slots=True)
class ItemIdentity:
    """Identity of a source output item, distinct from a tool call's call_id."""

    id: str | None = None
    status: str | None = None

    def to_wire(self) -> dict:
        """Project present item identity fields, omitting None values."""
        return {key: value for key in ("id", "status") if (value := getattr(self, key)) is not None}


def _item(value: dict) -> ItemIdentity | None:
    """Read optional native item identity from a canonical dictionary."""
    item = value.get("item")
    return ItemIdentity(item.get("id"), item.get("status")) if item is not None else None


def _with_item(value: dict, item: ItemIdentity | None) -> dict:
    """Attach an item identity projection to a newly built wire envelope."""
    if item is not None:
        value["item"] = item.to_wire()
    return value


@dataclass(slots=True)
class ImageSource:
    """Image payload with optional upstream file metadata, excluded from wire output."""

    type: Literal["url", "base64"]
    url: str | None = None
    data: str | None = None
    media_type: str | None = None
    metadata: stat_result | None = None

    def to_wire(self) -> dict:
        """Project the source tag and present URL/base64 metadata."""
        return {
            "type": self.type,
            **{
                key: value
                for key, value in (
                    ("url", self.url),
                    ("data", self.data),
                    ("media_type", self.media_type),
                )
                if value is not None
            },
        }


@dataclass(slots=True)
class TextContent(ProtocolValue):
    text: str
    origin: Origin | None = dataclass_field(default=None, repr=False)
    type: Literal["text"] = dataclass_field(default="text", init=False)
    item: ItemIdentity | None = None

    def to_wire(self) -> dict:
        """Project text with optional item identity and source provenance."""
        return _located(_with_item({"type": "text", "text": self.text}, self.item), self.origin)


@dataclass(slots=True)
class ImageContent(ProtocolValue):
    source: ImageSource
    origin: Origin | None = dataclass_field(default=None, repr=False)
    type: Literal["image"] = dataclass_field(default="image", init=False)
    item: ItemIdentity | None = None

    def to_wire(self) -> dict:
        """Project image source with optional item identity and provenance."""
        value = {"type": "image", "source": self.source.to_wire()}
        return _located(_with_item(value, self.item), self.origin)


@dataclass(slots=True)
class ReasoningContent(ProtocolValue):
    """Visible reasoning and the opaque native item retained for later feedback."""

    reasoning: str | None = None
    feedback_item: Any | None = None
    item: ItemIdentity | None = None
    origin: Origin | None = dataclass_field(default=None, repr=False)
    type: Literal["thinking"] = dataclass_field(default="thinking", init=False)

    def to_wire(self) -> dict:
        """Project visible text and borrow the native feedback item within the pipeline."""
        value = {"type": "thinking", "reasoning": self.reasoning}
        if self.feedback_item is not None:
            value["feedback_item"] = self.feedback_item
        return _located(_with_item(value, self.item), self.origin)


@dataclass(slots=True)
class ToolCall(ProtocolValue):
    call_id: str | None
    name: str
    arguments: JsonObject = dataclass_field(default_factory=dict)
    origin: Origin | None = dataclass_field(default=None, repr=False)
    type: Literal["tool_use"] = dataclass_field(default="tool_use", init=False)
    item: ItemIdentity | None = None

    def to_wire(self) -> dict:
        """Project tool identity/name while borrowing the argument object inside the pipeline."""
        value = {"type": "tool_use", "id": self.call_id, "name": self.name, "input": self.arguments}
        return _located(_with_item(value, self.item), self.origin)


type ToolResult = TextContent | ImageContent


type MessageContent = TextContent | ImageContent | ReasoningContent | ToolCall | ToolResult


def _result_content(value: object, path: str) -> list[ToolResult]:
    """Normalize tool results to typed parts, JSON-serializing untagged application data."""
    if value is None:
        return []
    if isinstance(value, str):
        return [TextContent(value, Origin(path, value))]
    if isinstance(value, list) and all(isinstance(v, dict) and "type" in v for v in value):
        return [
            content_from_validated_wire(raw, f"{path}[{index}]") for index, raw in enumerate(value)
        ]
    # Objects and arrays of application values are supported text results.
    return [TextContent(json.dumps(value, ensure_ascii=False), Origin(path, value))]


def content_from_wire(value: dict, path: str = "$") -> MessageContent:
    """Read canonical content; invalid structure raises MessageValidationError."""
    validate_content(value, path)
    return content_from_validated_wire(value, path)


def content_from_validated_wire(
    value: dict, path: str = "$", *, borrow: bool = False
) -> MessageContent:
    """Project checked content, borrowing mutable leaves only for internal drafts."""
    kind = value["type"]
    origin = Origin.from_value(value, path)
    if kind == "text":
        return TextContent(value["text"], origin, _item(value))
    if kind == "image":
        source = value["source"]
        return ImageContent(
            ImageSource(
                source["type"], source.get("url"), source.get("data"), source.get("media_type")
            ),
            origin,
            _item(value),
        )
    if kind == "thinking":
        return ReasoningContent(
            reasoning=value["reasoning"],
            feedback_item=value.get("feedback_item")
            if borrow
            else capture(value.get("feedback_item")),
            item=_item(value),
            origin=origin,
        )
    if kind == "tool_use":
        return ToolCall(
            value["id"],
            value["name"],
            value["input"] if borrow else capture(value["input"]),
            origin,
            _item(value),
        )
    raise MessageValidationError(f"{path}: tool results must be read as ToolMessage")


@dataclass(slots=True)
class Message(ProtocolValue):
    """Typed conversation message with optional request-owned token counters.

    usage is output accounting metadata, preserved by the wire projection but
    excluded from upstream conversation content. It is None when unreported or
    when generation did not complete successfully. Completed middleware JSON
    results include reported counters accumulated across all attempts.
    """

    role: str
    content: list[MessageContent] = dataclass_field(default_factory=list)
    name: str | None = None
    protocol: str | None = None
    item: ItemIdentity | None = None
    origin: Origin | None = dataclass_field(default=None, repr=False)
    usage: Usage | None = dataclass_field(default=None, kw_only=True)

    def to_wire(self) -> dict:
        """Project the message envelope and typed content while retaining source metadata."""
        result = {"role": self.role, "content": [part.to_wire() for part in self.content]}
        for key in ("name", "protocol"):
            if (value := getattr(self, key)) is not None:
                result[key] = value
        if self.usage is not None:
            result["usage"] = self.usage.to_record()
        return _located(_with_item(result, self.item), self.origin)


class UserMessage(Message):
    """User text and image content."""

    __slots__ = ()


class AssistantMessage(Message):
    """Assistant text, separate reasoning, and complete tool calls."""

    __slots__ = ()


class InstructionMessage(Message):
    """System or developer instructions."""

    __slots__ = ()


@dataclass(slots=True)
class ToolMessage(Message):
    """One call's ordered text/image results, with identity owned by the message."""

    role: Literal["tool"]
    call_id: str = dataclass_field(kw_only=True)

    def to_wire(self) -> dict:
        """Wrap flat public result parts in the internal tool-result envelope."""
        block = {
            "type": "tool_result",
            "tool_use_id": self.call_id,
            "content": [part.to_wire() for part in self.content],
        }
        if self.name is not None:
            block["name"] = self.name
        result = {
            "role": self.role,
            "content": [_located(_with_item(block, self.item), self.origin)],
        }
        if self.protocol is not None:
            result["protocol"] = self.protocol
        if self.usage is not None:
            result["usage"] = self.usage.to_record()
        return _located(result, self.origin)


def messages_from_wire(values: list, *, borrow: bool = False) -> list[Message]:
    """Validate canonical message structure and build typed middleware models.

    Preserve source paths and protocol/item identity. Model readers capture
    mutable argument/schema data where required; untagged tool-result values
    become text parts. This boundary checks wire structure, while generation
    history association checks remain in BaseDecoder.request.
    borrow=True is reserved for an internal conversion whose final output owns
    its mutable leaves; ordinary readers capture those leaves here.
    """
    validate_messages(values)
    return messages_from_validated_wire(values, borrow=borrow)


def messages_from_validated_wire(values: list, *, borrow: bool = False) -> list[Message]:
    """Project checked history, owning leaves unless an internal draft borrows them."""
    result = []
    for index, raw in enumerate(values):
        role = raw["role"]
        protocol = raw.get("protocol")
        origin = Origin.from_value(raw, f"$.messages[{index}]")
        model = (
            AssistantMessage
            if role == "assistant"
            else InstructionMessage
            if role in ("system", "developer")
            else UserMessage
        )
        content = []

        def append_message() -> None:
            result.append(
                model(
                    role,
                    content,
                    raw.get("name"),
                    protocol,
                    _item(raw),
                    origin,
                    usage=Usage.from_record(raw.get("usage")),
                )
            )

        for offset, block in enumerate(raw["content"]):
            path = f"{origin.path}.content[{offset}]"
            if block["type"] != "tool_result":
                content.append(content_from_validated_wire(block, path, borrow=borrow))
                continue
            if content:
                append_message()
                content = []
            block_origin = Origin.from_value(block, path)
            result.append(
                ToolMessage(
                    "tool",
                    _result_content(block["content"], f"{block_origin.path}.content"),
                    block.get("name"),
                    protocol,
                    _item(block),
                    block_origin,
                    call_id=block["tool_use_id"],
                    usage=Usage.from_record(raw.get("usage")),
                )
            )
        if content or not raw["content"]:
            append_message()
    return result


@dataclass(slots=True)
class FunctionTool(ProtocolValue):
    name: str
    description: str | None = None
    parameters: JsonObject | None = None
    strict: bool | None = None
    origin: Origin | None = dataclass_field(default=None, repr=False)

    def to_wire(self) -> dict:
        """Project a function as a canonical function group with its source provenance."""
        function = {"name": self.name}
        for key in ("description", "parameters", "strict"):
            if (value := getattr(self, key)) is not None:
                function[key] = value
        return _located({"functions": [_located(function, self.origin)]}, self.origin)


def tools_from_wire(values: list, *, borrow: bool = False) -> list[FunctionTool]:
    """Read canonical function declarations without swallowing application errors."""
    validate_tools(values)
    return tools_from_validated_wire(values, borrow=borrow)


def tools_from_validated_wire(values: list, *, borrow: bool = False) -> list[FunctionTool]:
    """Build checked tool models, borrowing leaves only for an internal conversion."""
    result = []
    for index, tool in enumerate(values):
        for fn in tool["functions"]:
            result.append(
                FunctionTool(
                    fn["name"],
                    fn.get("description"),
                    fn.get("parameters") if borrow else capture(fn.get("parameters")),
                    fn.get("strict"),
                    Origin.from_value(fn, f"$.tools[{index}]"),
                )
            )
    return result


def prepare_json_tool(
    schema: type | dict[str, Any], name: str, *, description: str | None = None
) -> tuple[FunctionTool, Validator]:
    """Build a middleware function tool and its JSON Schema validator.

    Args:
        schema: Object JSON Schema or a Pydantic-supported Python type. Document-local
            references are expanded using object_json_schema.
        name: Name of the generated function tool.
        description: Optional tool description, omitted when None.

    Returns:
        The function tool and a validator for its parameter schema. Validation does
        not coerce values or fill defaults; format remains an annotation.

    Raises:
        TypeError: schema is not a dictionary or supported Python type.
        ValueError: The root is not an object or references cannot be expanded.
        ConfigurationError: The expanded JSON Schema is invalid.
    """
    tool = FunctionTool(
        name=name,
        description=description,
        parameters=object_json_schema(schema),
    )
    validator_class = validator_for(tool.parameters)
    meta_validator = validator_for(validator_class.META_SCHEMA)(
        validator_class.META_SCHEMA, format_checker=validator_class.FORMAT_CHECKER
    )
    issues = json_schema_errors(meta_validator, tool.parameters)
    if issues:
        raise ConfigurationError("invalid JSON Schema: " + json.dumps(issues, ensure_ascii=False))
    return tool, validator_class(tool.parameters)
