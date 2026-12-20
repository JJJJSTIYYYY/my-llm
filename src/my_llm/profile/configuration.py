"""Typed declarations for protocol defaults and provider/model overrides."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Self

from my_llm.basic.exceptions import ConfigurationError
from my_llm.profile.base import Profile
from my_llm.profile.types import (
    Config,
    InputParameter,
    Omit,
    OutputParameter,
    omit,
    set_attr,
)

type Protocol = str
type ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh", "max"]

EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")


@dataclass(kw_only=True)
class ProtocolDefaults(Profile):
    """Declare default settings for a registered protocol.

    Required keyword argument should_feedback_reasoning_item is a Config
    or omit. Other fields provide default parameter routes, extra_headers,
    extra_body, reasoning_effort_mapping, capability flags and usage_mode.
    See OverridableProfile for the shared setting meanings.

    InputParameter and OutputParameter fix source; metadata scope="client"
    marks connection parameters such as api_key. Config and Parameter names are
    assigned from field names. Extend this keyword-only dataclass for
    custom protocol settings; applications normally use ProviderProfile and
    ModelProfile to override protocol defaults.
    """

    should_feedback_reasoning_item: Config[Literal["when_tool_calls", "always", "none"]] | Omit
    api_key: InputParameter[str] | Omit = field(
        default_factory=lambda: InputParameter(path="$.api_key", default_value=omit),
        repr=False,
        metadata={"scope": "client"},
    )
    max_tokens: InputParameter[int] | Omit = omit
    content: OutputParameter[Any] | Omit = omit
    reasoning_content: OutputParameter[Any] | Omit = omit
    feedback_reasoning_item: OutputParameter[Any] | Omit = omit
    reasoning_enable: InputParameter[Any] | Omit = omit
    reasoning_effort: InputParameter[Any] | Omit = omit
    extra_headers: Config[dict[str, Any]] | Omit = field(
        default_factory=lambda: Config(default_value={})
    )
    extra_body: Config[dict[str, Any]] | Omit = field(
        default_factory=lambda: Config(default_value={})
    )
    reasoning_effort_mapping: Config[dict[str, Any]] | Omit = field(
        default_factory=lambda: Config(
            default_value={effort: effort for effort in EFFORTS},
        )
    )
    supports_stream: Config[bool] | Omit = field(default_factory=lambda: Config(default_value=True))
    supports_function_calling: Config[bool] | Omit = field(
        default_factory=lambda: Config(default_value=False)
    )
    supports_vision: Config[bool] | Omit = field(
        default_factory=lambda: Config(default_value=False)
    )
    supports_message_name: Config[bool] | Omit = field(
        default_factory=lambda: Config(default_value=True)
    )
    usage_mode: Config[str] | Omit = field(default_factory=lambda: Config(default_value="none"))

    @set_attr
    def __post_init__(self) -> None:
        pass


@dataclass(kw_only=True)
class OverridableProfile(Profile):
    """Shared provider/model overrides, all keyword-only and defaulting to None.

    Args:
        protocol: Config containing a registered upstream protocol name. Model
            overrides provider; None inherits. A protocol is required to resolve.
        extra_headers: Config of default request headers.
        extra_body: Config of native generation options.
        reasoning_effort_mapping: Config mapping public effort levels to native values.
        max_tokens: Input Parameter for the output token limit.
        content: Output Parameter selecting visible text.
        reasoning_content: Output Parameter selecting visible reasoning.
        feedback_reasoning_item: Output Parameter selecting the native reasoning item.
        reasoning_enable: Input Parameter enabling reasoning.
        reasoning_effort: Input Parameter selecting native reasoning effort.
        should_feedback_reasoning_item: Config selecting feedback of reasoning from
            tool-call messages ("when_tool_calls"), all history ("always") or
            no history ("none"). Omit disables feedback.

    None inherits a declaration; omit disables it. Parameter overrides replace
    path, support and default together. Config dictionaries merge by key, with
    omit deleting a key. A wrapper's default_value=None remains explicit.
    Extend profiles with typed Parameter, Config or Attribute fields.
    """

    protocol: Config[Protocol] | None = None
    extra_headers: Config[dict[str, Any]] | Omit | None = None
    extra_body: Config[dict[str, Any]] | Omit | None = None
    reasoning_effort_mapping: Config[dict[str, Any]] | Omit | None = None
    max_tokens: InputParameter[int] | Omit | None = None
    content: OutputParameter[Any] | Omit | None = None
    reasoning_content: OutputParameter[Any] | Omit | None = None
    feedback_reasoning_item: OutputParameter[Any] | Omit | None = None
    reasoning_enable: InputParameter[Any] | Omit | None = None
    reasoning_effort: InputParameter[Any] | Omit | None = None
    should_feedback_reasoning_item: (
        Config[Literal["when_tool_calls", "always", "none"]] | Omit | None
    ) = None

    @set_attr
    def __post_init__(self) -> None:
        pass

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, protocol: Protocol | None = None) -> Self:
        """Rebuild a provider/model profile from configuration or dataclasses.asdict.

        Args:
            data: Field names mapped to declarations, declaration dictionaries,
                raw scalar values, None (inherit), or omit / "omit" (disable). Attribute
                and Config dictionaries use ``default_value`` and optional
                ``comment``; dictionary payloads must be inside default_value.
                Parameter dictionaries accept path, default_value, supports,
                comment and, for outputs, event_type. A raw parameter value
                supplies default_value. Provider models may contain model dicts.
            protocol: Inherited protocol used only to fill parameter declaration
                details. The profile's protocol (including subclass defaults)
                takes precedence. This context is passed to nested models,
                not stored as an override.

        Returns:
            A new instance of cls. Wrapper types, names and parameter directions
            are inferred from field declarations. When path is absent, missing
            parameter options use the class's parameter default, or the selected
            codec's defaults, including support and event selection.
            An explicit path starts a complete declaration
            using the wrapper's own defaults for unspecified options.
            Without a protocol default, a parameter dictionary must supply path.
            Exact "omit" strings at field-value positions and recursively inside
            default_value payloads become the public omit singleton. Dictionary
            keys and declaration metadata (comment, path, event_type) stay literal.
            Containers requiring marker conversion are copied; other nested
            mutable payloads are borrowed, as in the normal constructor.

        Raises:
            ConfigurationError: Unknown fields, missing required values or invalid
                declarations, including a missing path without a protocol default.
            UnsupportedProviderError: Parameter completion needs an unavailable
                protocol. Its optional SDK may also raise ModuleNotFoundError.

        This restores declarations; full configuration and protocol validation
        still occurs at MyLLM / MyCodec business entry points. Serialized name
        and source values are ignored and rebuilt from the declared field.
        Existing declaration objects are reused without parsing their payloads.
        Use to_dict for complete export with string omission markers.

        Example::

            model = ModelProfile.from_dict(
                {"model": "demo", "max_tokens": 2048}, protocol="openai_responses"
            )
        """
        from my_llm.profile.reconstruction import rebuild_profile

        return rebuild_profile(cls, data, protocol=protocol)

    def to_dict(self) -> dict[str, Any]:
        """Export the complete configuration as an independent dictionary snapshot.

        Returns:
            Every dataclass field in declaration order, including inherited and
            subclass fields, unset None values, provider models, and wrapper
            defaults and metadata. Wrappers expand into dictionaries containing
            default_value, comment and applicable path, supports, event_type,
            name and source fields. ClassVar attributes are excluded.
            Every omit object becomes the exact string "omit", including inside
            nested payloads. Mutable data is copied so edits do not affect self.

        This exports the current profile, without resolving inherited settings
        or consulting codecs. Fields set to None remain None. The dictionary can
        be passed back to type(self).from_dict, which reconstructs identities.
        For JSON-compatible payloads it can also be saved with json.dumps.
        Arbitrary custom payload objects retain deepcopy semantics and may need
        an application-specific JSON encoder. Configured api_key values are
        included, even though they are hidden from the profile's repr.
        The string "omit" is reserved in field and payload value positions;
        comments and other declaration metadata may contain it literally.

        Example::

            data = model.to_dict()
            data["max_tokens"]["default_value"] = 4096
            updated = type(model).from_dict(data)
        """
        from my_llm.profile.reconstruction import dump_configuration

        return dump_configuration(self)


def merge_dicts(
    *layers: dict[str, Any] | Omit | None, preserve_omit: bool = False
) -> dict[str, Any]:
    """Merge configuration keys, optionally retaining explicit deletion markers.

    Layers are not mutated; nested values are borrowed read-only.
    """
    result: dict[str, Any] = {}
    for layer in layers:
        if isinstance(layer, Omit):
            result.clear()
        elif layer is not None:
            if not isinstance(layer, dict):
                raise ConfigurationError("dictionary configuration must be a dict or omit")
            for key, value in layer.items():
                if not isinstance(key, str):
                    raise ConfigurationError("configuration keys must be strings")
                if isinstance(value, Omit) and not preserve_omit:
                    result.pop(key, None)
                else:
                    result[key] = value
    return result
