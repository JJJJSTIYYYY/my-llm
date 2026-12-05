"""Native parsing into the fixed, SDK-independent middleware field set."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, final

from my_llm.basic.exceptions import MessageValidationError
from my_llm.cache.compiled_cache import validate_values
from my_llm.codec.shared.conversion import match_all
from my_llm.middleware.models import FunctionTool, Message, messages_from_wire, tools_from_wire
from my_llm.middleware.stream import StreamBatch
from my_llm.middleware.usage import Usage
from my_llm.middleware.validation import validate_stream_batches
from my_llm.profile.resolution import ResolvedProfile
from my_llm.profile.types import Omit, OutputParameter
from my_llm.utils.data import dictionaries, dictionary_views, read
from my_llm.utils.paths import path_value


@dataclass(slots=True)
class _RequestValues:
    """Canonical request values retain each source message's repair boundary."""

    messages: list[dict]
    tools: list[dict] | list[FunctionTool] | None


class BaseEncoder(ABC):
    """Abstract converter from native protocol values to typed middleware models.

    Implement protocol, message_type, tool_type, match_item, usage and the protected
    conversion hooks. Each codec factory owns a separate encoder instance.
    Public messages/tools/chunks methods accept lists, an optional ResolvedProfile
    and protocol-specific keyword options. None selects standard field behavior.
    """

    __slots__ = ()

    @property
    @abstractmethod
    def protocol(self) -> str:
        """Registered name of the native source protocol."""
        ...

    @property
    @abstractmethod
    def message_type(self) -> Any:
        """Schema type accepted for native message validation."""
        ...

    @property
    @abstractmethod
    def tool_type(self) -> Any:
        """Schema type accepted for native tool declaration validation."""
        ...

    def validate_values(self, values: list, schema: Any, *, filtered: bool = False) -> None:
        """Validate each item against schema, raising MessageValidationError on failure.

        Set filtered=True only when values have already been filtered to the schema.
        """
        validate_values(values, schema, filtered=filtered)

    @final
    def request(self, inputs: dict, profile: ResolvedProfile) -> dict:
        """Validate native input and build the middleware request envelope.

        inputs must contain messages and tools. Normalize dictionaries or supported
        SDK models into readable views, validate recognized input against this
        protocol's schemas, and project supported fields into canonical middleware
        messages/tools. Preserve source-message boundaries for association repair;
        the public messages() method separately projects flat typed models.
        Unknown source fields do not enter the middleware.

        The returned dictionary preserves generation options and adds profile and
        middleware for BaseDecoder.prepare. Input projection uses standard source
        fields; profile supplies upstream settings to the target decoder instead.
        Tool-call/result associations are checked later by BaseDecoder.request,
        after all source protocols share the same canonical representation.

        Raises MessageValidationError for invalid native or middleware structure.
        This method creates no SDK client and performs no network I/O.
        """
        history = list(dictionary_views(inputs["messages"]))
        tools = inputs["tools"]
        tools = None if tools is None or isinstance(tools, Omit) else list(dictionary_views(tools))
        self._validate_input(history, tools)
        return {
            **{key: value for key, value in inputs.items() if key not in ("messages", "tools")},
            "profile": profile,
            "middleware": _RequestValues(
                messages=self._messages(
                    history,
                    None,
                    enable_message_cache=inputs.get("enable_message_cache", False),
                ),
                tools=self._tools(tools, None) if tools is not None else None,
            ),
        }

    @final
    def validate_input(self, messages: list, tools: list | None = None) -> None:
        """Validate native input; customize projection and validate_values hooks."""
        self._validate_input(
            dictionaries(messages), dictionaries(tools) if tools is not None else None
        )

    def _validate_input(self, messages: list, tools: list | None) -> None:
        """Validate views already normalized at the public input boundary."""
        try:
            self.validate_values(self._validation_messages(messages), self.message_type)
            if tools is not None:
                self.validate_values(self._validation_tools(tools), self.tool_type)
        except MessageValidationError as exc:
            raise MessageValidationError(
                "message or tool does not use the bound input protocol"
            ) from exc

    def _validation_messages(self, messages: list) -> list:
        """Select native message fields to check against the source SDK schema."""
        return messages

    def _validation_tools(self, tools: list) -> list:
        """Select native tool declarations to check against the source SDK schema."""
        return tools

    @final
    def matches(self, values: list) -> bool:
        """Return whether the nonempty list conforms to this protocol as a whole."""
        return match_all(values, self.match_item)

    @final
    def messages(
        self,
        values: list,
        profile: ResolvedProfile | None = None,
        *,
        borrow: bool = False,
        **parameters: Any,
    ) -> list[Message]:
        """Project supported messages, borrowing leaves only for an internal conversion."""
        return messages_from_wire(
            self._messages(dictionaries(values), profile, **parameters), borrow=borrow
        )

    @final
    def tools(
        self,
        values: list,
        profile: ResolvedProfile | None = None,
        *,
        borrow: bool = False,
        **parameters: Any,
    ) -> list[FunctionTool]:
        """Project functions, owning leaves unless an internal conversion borrows them."""
        return tools_from_wire(
            self._tools(dictionaries(values), profile, **parameters), borrow=borrow
        )

    @final
    def chunks(
        self, values: list, profile: ResolvedProfile | None = None, **parameters: Any
    ) -> list[StreamBatch]:
        """Return middleware operation batches from the supplied native events."""
        batches = self._chunks(dictionaries(values), profile, **parameters)
        validate_stream_batches(batches)
        return batches

    @final
    def parameter_value(
        self,
        value: Any,
        profile: ResolvedProfile | None,
        name: str,
        default_path: str,
        default: Any = None,
        *,
        use_default: bool = True,
        event: bool = False,
    ) -> Any:
        """Read a semantic response field using an optional output Parameter.

        Args:
            value: Native response dictionary or supported SDK model.
            profile: Resolved settings, or None for the default path.
            name: Output Parameter field name.
            default_path: Rooted native path used without an output override.
            default: Value returned when the addressed source path is absent.
            use_default: Whether a declaration's non-omit default replaces default.
            event: Apply event_type selection when reading a streaming event.

        An explicit None at the addressed path is preserved. Input declarations do
        not change response lookup. Disabled target bindings do not erase supported
        source content; the decoder reports any resulting semantic loss.
        """
        if event and not self.parameter_matches_event(value, profile, name):
            return default
        if profile is not None:
            declaration = profile.parameters.get(name)
            if (
                declaration is not None
                and not isinstance(declaration, Omit)
                and declaration.source == "output"
            ):
                default_path = declaration.path
                if use_default and not isinstance(declaration.default_value, Omit):
                    default = declaration.default_value
        return path_value(value, default_path, default)

    @final
    def parameter_matches_event(
        self,
        event: Any,
        profile: ResolvedProfile | None,
        name: str,
        *,
        native: bool = True,
    ) -> bool:
        """Match an explicit output event type, otherwise use native classification."""
        declaration = profile.parameters.get(name) if profile is not None else None
        if isinstance(declaration, OutputParameter) and declaration.event_type:
            return read(event, "type", read(event, "object", "")) == declaration.event_type
        return native

    @abstractmethod
    def match_item(self, item: dict) -> bool:
        """Return whether one native message or tool dictionary matches this protocol."""
        ...

    @abstractmethod
    def _messages(
        self, values: list, profile: ResolvedProfile | None = None, **parameters: Any
    ) -> list[dict]:
        """Project recognized native messages before constructing middleware models."""
        ...

    @abstractmethod
    def _tools(
        self, values: list, profile: ResolvedProfile | None = None, **parameters: Any
    ) -> list[dict]:
        """Project native function declarations before constructing middleware models."""
        ...

    @abstractmethod
    def _chunks(
        self, values: list, profile: ResolvedProfile | None = None, **parameters: Any
    ) -> list[StreamBatch]:
        """Build typed batches, capturing borrowed mutable leaves after projection."""
        ...

    @abstractmethod
    def usage(self, value: dict | None) -> Usage | None:
        """Parse native accounting into Usage, or None if absent or malformed."""
        ...
