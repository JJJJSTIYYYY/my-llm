"""Export and restore complete profile configuration dictionaries."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import MISSING, Field, fields, is_dataclass, replace
from types import UnionType
from typing import Any, TypeAliasType, TypeVar, Union, get_args, get_origin

from my_llm.basic.exceptions import ConfigurationError
from my_llm.basic.protocols import codec_for
from my_llm.profile.base import Profile, _declarations
from my_llm.profile.types import (
    Attribute,
    Config,
    InputParameter,
    Omit,
    OutputParameter,
    Parameter,
    omit,
)

_ProfileT = TypeVar("_ProfileT", bound=Profile)


def rebuild_profile(
    profile_type: type[_ProfileT], data: Mapping[str, Any], *, protocol: str | None = None
) -> _ProfileT:
    """Infer wrapper identities and restore nested profiles without resolving layers."""
    if not isinstance(data, Mapping):
        raise ConfigurationError("profile data must be a mapping")
    declarations = {item[0]: item for item in _declarations(profile_type)}
    unknown = data.keys() - declarations.keys()
    if unknown:
        raise ConfigurationError(f"unknown profile fields: {', '.join(map(repr, unknown))}")

    declared_fields = {item.name: item for item in fields(profile_type)}
    restored = {}
    if "protocol" in data:
        selected = data["protocol"]
    elif "protocol" in declared_fields:
        selected = _field_default(declared_fields["protocol"])
        if selected is not MISSING:
            restored["protocol"] = selected
        else:
            selected = None
    else:
        selected = None
    if isinstance(selected, Config):
        selected = selected.default_value
    elif isinstance(selected, Mapping):
        selected = selected.get("default_value")
    if selected is not None:
        protocol = selected

    defaults = None
    for name, value in data.items():
        if isinstance(value, str) and value == "omit":
            value = omit
        if value is None or isinstance(value, (Omit, Attribute, Config, Parameter)):
            restored[name] = value
            continue
        _, kind, annotation, _, _ = declarations[name]
        marker_annotation = _marker_annotation(annotation)
        marker = get_origin(marker_annotation) or marker_annotation
        options = dict(value) if isinstance(value, Mapping) else {"default_value": value}
        # Identity is owned by the field, never by serialized caller data.
        if kind != "attribute":
            options.pop("name", None)
        if kind == "parameter":
            options.pop("source", None)
        if kind == "attribute" and "default_value" in options:
            payload_type = get_args(marker_annotation)[0]
            options["default_value"] = _restore_attribute(
                options["default_value"], payload_type, protocol
            )
        elif "default_value" in options:
            options["default_value"] = _restore_omits(options["default_value"])
        template = None
        if kind == "parameter" and "path" not in options:
            template = _field_default(declared_fields[name])
            if not isinstance(template, marker) and protocol is not None:
                if defaults is None:
                    defaults = codec_for(protocol).defaults
                template = getattr(defaults, name, None)
        try:
            if isinstance(template, marker):
                restored[name] = replace(template, **options)
                continue
            restored[name] = marker(**options)
        except TypeError as exc:
            raise ConfigurationError(f"invalid declaration for {name}: {exc}") from exc
    try:
        return profile_type(**restored)
    except TypeError as exc:
        raise ConfigurationError(f"invalid {profile_type.__name__}: {exc}") from exc


def dump_configuration(value: Any) -> Any:
    """Copy dataclass configuration into dictionaries, exporting omit as a string."""
    if isinstance(value, Omit):
        return "omit"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: dump_configuration(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {key: dump_configuration(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(dump_configuration(item) for item in value)
    return deepcopy(value)


def _restore_omits(value: Any) -> Any:
    """Decode payload markers, copying only containers containing changed values."""
    if isinstance(value, str):
        return omit if value == "omit" else value
    if isinstance(value, dict):
        result = value
        for key, item in value.items():
            restored = _restore_omits(item)
            if restored is not item:
                if result is value:
                    result = value.copy()
                result[key] = restored
        return result
    if isinstance(value, (list, tuple)):
        result = None
        for index, item in enumerate(value):
            restored = _restore_omits(item)
            if restored is not item:
                if result is None:
                    result = list(value)
                result[index] = restored
        if result is not None:
            return tuple(result) if isinstance(value, tuple) else result
    return value


def _field_default(item: Field[Any]) -> Any:
    """Read one declaration default without constructing an entire profile."""
    if item.default_factory is not MISSING:
        return item.default_factory()
    return item.default


def _marker_annotation(annotation: Any) -> Any:
    if isinstance(annotation, TypeAliasType):
        return _marker_annotation(annotation.__value__)
    if get_origin(annotation) in (Union, UnionType):
        for member in get_args(annotation):
            marker = _marker_annotation(member)
            if marker is not None:
                return marker
        return None
    if (get_origin(annotation) or annotation) in (
        Attribute,
        Config,
        InputParameter,
        OutputParameter,
    ):
        return annotation
    return None


def _restore_attribute(value: Any, annotation: Any, protocol: str | None) -> Any:
    if isinstance(annotation, TypeAliasType):
        return _restore_attribute(value, annotation.__value__, protocol)
    if get_origin(annotation) is list:
        item_type = get_args(annotation)[0]
        if isinstance(item_type, type) and issubclass(item_type, Profile):
            if not isinstance(value, list):
                raise ConfigurationError("profile catalogue must be a list")
            return [
                rebuild_profile(item_type, item, protocol=protocol)
                if isinstance(item, Mapping)
                else item
                for item in value
            ]
    return _restore_omits(value)
