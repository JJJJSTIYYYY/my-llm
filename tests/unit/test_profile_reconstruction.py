"""Public dictionary reconstruction preserves declarations and inheritance."""

import json
from dataclasses import asdict, dataclass, field

import pytest

from my_llm import (
    Attribute,
    Config,
    ConfigurationError,
    InputParameter,
    ModelProfile,
    Omit,
    OutputParameter,
    ProviderProfile,
    omit,
    resolve_profiles,
)
from tests.helpers.protocols import PROTOCOLS


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_rebuilt_profiles_use_the_selected_codec_for_parameter_details(protocol):
    provider = ProviderProfile.from_dict(
        {
            "protocol": protocol,
            "api_key": "local-key",
            "models": [{"model": "demo", "max_tokens": 2048, "supports_function_calling": True}],
        }
    )
    model = provider.list_models()[0]
    assert isinstance(model, ModelProfile)
    assert model.protocol is None
    assert provider.provider.default_value == protocol
    assert model.max_context_window.default_value == 256000
    resolved = resolve_profiles(provider, model)
    assert resolved.connection["api_key"] == "local-key"
    assert resolved.get("max_tokens") == 2048
    assert resolved.get("supports_function_calling") is True
    expected_paths = {
        "openai_chat": "$.max_completion_tokens",
        "openai_responses": "$.max_output_tokens",
        "anthropic": "$.max_tokens",
    }
    assert model.max_tokens.path == expected_paths[protocol]
    assert model.max_tokens.name == "max_tokens"
    assert model.max_tokens.source == "input"


def test_asdict_roundtrip_restores_nested_profiles_and_distinct_omission_values():
    original = ProviderProfile(
        protocol=Config(default_value="openai_responses", comment="upstream"),
        extra_body=Config(default_value={"metadata": {"tag": "demo"}, "remove": omit}),
        models=Attribute(
            default_value=[
                ModelProfile(
                    model=Attribute(default_value="demo", comment="identity"),
                    max_tokens=InputParameter(path="$.max_output_tokens", default_value=None),
                    reasoning_enable=omit,
                    content=OutputParameter(
                        path="$.delta", event_type="response.output_text.delta", comment="text"
                    ),
                )
            ],
            comment="catalogue",
        ),
    )
    data = asdict(original)
    restored = ProviderProfile.from_dict(data)
    assert restored == original
    assert restored is not original
    model = restored.list_models()[0]
    assert model is not original.list_models()[0]
    assert model.max_tokens.default_value is None
    assert model.content.default_value is omit
    assert model.reasoning_enable is omit
    assert model.protocol is None
    assert restored.extra_body.default_value["remove"] is omit
    assert data == asdict(original)


def test_output_event_and_support_defaults_are_rebuilt_with_overrides():
    model = ModelProfile.from_dict(
        {
            "model": "demo",
            "protocol": "openai_responses",
            "content": {"comment": "custom text"},
            "reasoning_effort": {"default_value": "high", "supports": True},
        }
    )
    assert model.content.event_type == ""
    assert model.content.comment == "custom text"
    assert model.content.source == "output"
    assert model.reasoning_effort.supports is True
    assert model.reasoning_effort.default_value == "high"


def test_model_protocol_overrides_inherited_context_without_materializing_it():
    provider = ProviderProfile.from_dict(
        {
            "protocol": "openai_chat",
            "models": [
                {"model": "chat", "max_tokens": 512},
                {"model": "responses", "protocol": "openai_responses", "max_tokens": 1024},
            ],
        }
    )
    chat, responses = provider.list_models()
    assert chat.max_tokens.path == "$.max_completion_tokens"
    assert chat.protocol is None
    assert responses.max_tokens.path == "$.max_output_tokens"
    assert responses.protocol.default_value == "openai_responses"
    standalone = ModelProfile.from_dict({"model": "demo", "max_tokens": 256}, protocol="anthropic")
    assert standalone.protocol is None
    assert standalone.max_tokens.path == "$.max_tokens"


def test_serialized_identity_is_rebuilt_and_explicit_paths_need_no_codec():
    model = ModelProfile.from_dict(
        {
            "model": {"default_value": "demo"},
            "protocol": {"default_value": "unregistered"},
            "content": {"path": "$.text", "name": "wrong", "source": "input"},
            "extra_body": {"default_value": {"default_value": "native payload"}, "name": "old"},
        }
    )
    assert model.content.name == "content"
    assert model.content.source == "output"
    assert model.extra_body.name == "extra_body"
    assert model.extra_body.default_value == {"default_value": "native payload"}


def test_declaration_instances_and_nested_payloads_follow_constructor_ownership():
    payload = {"nested": [1]}
    binding = InputParameter(path="$.max_tokens", default_value=128)
    original_model = ModelProfile(model=Attribute(default_value="existing"))
    provider = ProviderProfile.from_dict(
        {
            "max_tokens": binding,
            "extra_body": {"default_value": payload},
            "models": [original_model, {"model": "new"}],
        }
    )
    assert binding.name is None
    assert provider.max_tokens.name == "max_tokens"
    assert provider.extra_body.default_value is payload
    assert provider.list_models()[0] is original_model


type Label = Attribute[str] | None


@dataclass(kw_only=True)
class CustomModel(ModelProfile):
    label: Label = None
    temperature: InputParameter[float] | Omit | None = None
    enabled: Config[bool] = field(default_factory=lambda: Config(default_value=True))


def test_subclasses_restore_their_own_fields_and_constructor_defaults():
    model = CustomModel.from_dict(
        {
            "model": "demo",
            "label": "display name",
            "temperature": {"path": "$.temperature", "default_value": 0.5},
        }
    )
    assert isinstance(model, CustomModel)
    assert model.label.default_value == "display name"
    assert model.temperature.name == "temperature"
    assert model.enabled.default_value is True
    assert CustomModel.from_dict(asdict(model)) == model


@dataclass(kw_only=True)
class RoutedProvider(ProviderProfile):
    protocol: Config[str] | None = field(
        default_factory=lambda: Config(default_value="openai_responses")
    )
    content: OutputParameter[str] | Omit | None = field(
        default_factory=lambda: OutputParameter(path="$.text", event_type="vendor.text")
    )


def test_subclass_protocol_and_parameter_defaults_supply_missing_details():
    provider = RoutedProvider.from_dict({"content": {"comment": "text"}, "max_tokens": 1024})
    assert provider.protocol.default_value == "openai_responses"
    assert provider.max_tokens.path == "$.max_output_tokens"
    assert provider.content.path == "$.text"
    assert provider.content.event_type == "vendor.text"
    assert provider.content.comment == "text"
    assert provider.content.name == "content"


def test_string_omit_restores_field_markers_and_nested_payloads_without_mutating_input():
    payload = {
        "omit": "literal key",
        "remove": "omit",
        "nested": ["omit", {"remove": "omit", "keep": None}],
        "tuple": ("omit", "kept"),
        "literal": ["Omit", " omit", "omit ", "omitted"],
    }
    model = ModelProfile.from_dict(
        {
            "model": "demo",
            "max_tokens": "omit",
            "reasoning_enable": {"default_value": "omit"},
            "extra_body": {"default_value": payload},
            "extra_headers": "omit",
        },
        protocol="openai_responses",
    )
    assert model.max_tokens is omit
    assert model.extra_headers is omit
    assert model.reasoning_enable.default_value is omit
    assert model.extra_body.default_value == {
        "omit": "literal key",
        "remove": omit,
        "nested": [omit, {"remove": omit, "keep": None}],
        "tuple": (omit, "kept"),
        "literal": ["Omit", " omit", "omit ", "omitted"],
    }
    assert payload["remove"] == "omit"
    assert payload["nested"][1]["remove"] == "omit"


def test_nested_models_preserve_literal_metadata_while_decoding_markers():
    provider = ProviderProfile.from_dict(
        {
            "protocol": "openai_responses",
            "models": {
                "comment": "omit",
                "default_value": [
                    {
                        "model": {"default_value": "demo", "comment": "omit"},
                        "max_tokens": "omit",
                        "content": {
                            "path": "$.omit",
                            "event_type": "omit",
                            "comment": "omit",
                            "default_value": "omit",
                        },
                    }
                ],
            },
        }
    )
    model = provider.list_models()[0]
    assert provider.models.comment == "omit"
    assert model.model.comment == "omit"
    assert model.max_tokens is omit
    assert model.content.default_value is omit
    assert model.content.path == "$.omit"
    assert model.content.comment == model.content.event_type == "omit"


def test_to_dict_exports_every_model_field_including_unset_values_and_defaults():
    model = ModelProfile(model=Attribute(default_value="demo"))
    assert model.to_dict() == {
        "protocol": None,
        "extra_headers": None,
        "extra_body": None,
        "reasoning_effort_mapping": None,
        "max_tokens": None,
        "content": None,
        "reasoning_content": None,
        "feedback_reasoning_item": None,
        "reasoning_enable": None,
        "reasoning_effort": None,
        "should_feedback_reasoning_item": None,
        "model": {"default_value": "demo", "comment": None},
        "max_context_window": {"default_value": 256000, "comment": None},
        "supports_function_calling": None,
        "supports_vision": None,
        "supports_message_name": None,
    }


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_complete_provider_configuration_roundtrips_through_json(protocol):
    original = ProviderProfile.from_dict(
        {
            "protocol": protocol,
            "api_key": "local-example-key",
            "extra_body": {"default_value": {"remove": "omit", "nested": [None, "omit"]}},
            "models": [
                {
                    "model": "demo",
                    "max_tokens": {"default_value": None},
                    "content": {
                        "path": "$.delta",
                        "event_type": "vendor.text",
                        "comment": "omit",
                    },
                    "reasoning_enable": "omit",
                    "reasoning_effort": {"supports": False},
                }
            ],
        }
    )
    snapshot = original.to_dict()
    assert snapshot["api_key"]["default_value"] == "local-example-key"
    assert snapshot["models"]["default_value"][0]["content"] == {
        "path": "$.delta",
        "default_value": "omit",
        "supports": True,
        "comment": "omit",
        "name": "content",
        "source": "output",
        "event_type": "vendor.text",
    }
    restored = ProviderProfile.from_dict(json.loads(json.dumps(snapshot)))
    assert restored == original
    assert restored.to_dict() == snapshot
    assert restored.extra_body.default_value["remove"] is omit
    assert restored.list_models()[0].reasoning_enable is omit
    assert restored.list_models()[0].reasoning_effort.default_value is omit


def test_to_dict_snapshot_can_be_edited_without_changing_the_original_profile():
    original = ProviderProfile.from_dict(
        {
            "protocol": "openai_responses",
            "extra_body": {"default_value": {"metadata": {"tags": ["original"]}}},
            "models": [{"model": "demo", "max_tokens": 2048}],
        }
    )
    snapshot = original.to_dict()
    snapshot["extra_body"]["default_value"]["metadata"]["tags"].append("edited")
    snapshot["models"]["default_value"][0]["max_tokens"]["default_value"] = 4096
    assert original.extra_body.default_value["metadata"]["tags"] == ["original"]
    assert original.list_models()[0].max_tokens.default_value == 2048
    updated = ProviderProfile.from_dict(snapshot)
    assert updated.list_models()[0].max_tokens.default_value == 4096


def test_to_dict_includes_subclass_fields_and_requires_no_codec():
    model = CustomModel.from_dict(
        {
            "model": "demo",
            "protocol": "unregistered",
            "label": "display name",
            "temperature": {"path": "$.temperature", "default_value": "omit"},
        }
    )
    snapshot = model.to_dict()
    assert snapshot["label"] == {"default_value": "display name", "comment": None}
    assert snapshot["enabled"]["default_value"] is True
    assert snapshot["temperature"]["default_value"] == "omit"
    assert CustomModel.from_dict(snapshot) == model


@pytest.mark.parametrize(
    "profile_type,data,error",
    [
        (ModelProfile, [], "mapping"),
        (ModelProfile, {}, "model"),
        (ModelProfile, {"model": "demo", "supported_roles": []}, "supported_roles"),
        (ProviderProfile, {"typo": True}, "typo"),
        (ModelProfile, {"model": "demo", "max_tokens": 512}, "max_tokens.*path"),
        (ModelProfile, {"model": "demo", "content": {"path": "bad"}}, "path"),
        (ModelProfile, {"model": "demo", "content": {"path": "$.text", "typo": 1}}, "typo"),
        (ProviderProfile, {"models": {"default_value": "demo"}}, "catalogue"),
        (ProviderProfile, {"models": [{"max_tokens": {"path": "$.limit"}}]}, "model"),
    ],
)
def test_invalid_reconstruction_reports_configuration_errors(profile_type, data, error):
    with pytest.raises(ConfigurationError, match=error):
        profile_type.from_dict(data)
