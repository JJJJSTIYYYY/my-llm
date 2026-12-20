"""Imported provider catalogues resolve through the public profile contracts."""

import pytest

from my_llm import ModelProfile, ProviderProfile
from my_llm.prebuilt import (
    AnthropicProvider,
    BaseProvider,
    CustomProvider,
    DeepseekProvider,
    MoonShotProvider,
    OpenAIPorvider,
    XiaomiMiMOProvider,
)

CATALOGUES = (
    ("openai", OpenAIPorvider),
    ("deepseek", DeepseekProvider),
    ("moonshot", MoonShotProvider),
    ("mimo", XiaomiMiMOProvider),
    ("anthropic", AnthropicProvider),
    ("custom", CustomProvider),
)
MODEL_CASES = [
    (name, model.model.default_value)
    for name, factory in CATALOGUES
    for model in factory().list_models()
]


def test_provider_catalogues_are_available_from_both_public_packages():
    from my_llm.prebuilt.provider import BaseProvider as ProviderExport

    assert ProviderExport is BaseProvider
    assert BaseProvider.list_providers() == [name for name, _ in CATALOGUES]
    for name, factory in CATALOGUES:
        provider = BaseProvider.get(f" {name.upper()} ")
        assert isinstance(provider, factory)
        assert provider.name == name
        profile = provider.get_profile()
        assert ProviderProfile.from_dict(profile.to_dict()) == profile


@pytest.mark.parametrize("provider_name,model_id", MODEL_CASES)
def test_every_preset_model_builds_an_independent_middleware_runtime(provider_name, model_id):
    provider = BaseProvider.get(provider_name)
    model = provider.get_model(model_id)
    llm = provider.create_llm(model_id)
    assert llm.resolved_profile.model == model_id
    assert llm.resolved_profile.protocol == model.protocol.default_value
    assert llm.stdio_protocol == "middleware"
    assert llm.enable_message_cache is False
    assert llm.model is not model
    assert llm.provider is not provider.get_profile()


def test_moonshot_models_keep_their_own_protocol_paths_and_reasoning_settings():
    provider = MoonShotProvider()
    responses = provider.create_llm("kimi-k3")
    chat = provider.create_llm("kimi-k2.6")
    assert provider.get_profile().protocol is None
    assert responses.resolved_profile.protocol == "openai_responses"
    assert responses.resolved_profile.parameter("max_tokens").path == "$.max_output_tokens"
    assert chat.resolved_profile.protocol == "openai_chat"
    assert chat.resolved_profile.parameter("max_tokens").path == "$.max_tokens"
    assert chat.resolved_profile.parameter("reasoning_enable").path == "$.extra_body.thinking"
    assert chat.resolved_profile.get("extra_body")["thinking"] == {"type": "enabled", "keep": "all"}
    assert chat.resolved_profile.parameter("reasoning_effort") is None


def test_catalogue_copies_isolate_constructor_inputs_registry_reads_and_runtimes():
    profile = ProviderProfile.from_dict(
        {"protocol": "openai_chat", "models": [{"model": "local-model", "max_tokens": 512}]}
    )
    provider = CustomProvider(name=" Local ", profile=profile)
    profile.list_models()[0].max_tokens.default_value = 1024
    assert provider.get_model("local-model").max_tokens.default_value == 512

    BaseProvider.register(provider)
    try:
        provider.get_model("local-model").max_tokens.default_value = 2048
        registered = BaseProvider.get("local")
        assert registered.get_model("local-model").max_tokens.default_value == 512
        llm = registered.create_llm("local-model")
        registered.get_model("local-model").max_tokens.default_value = 4096
        assert llm.resolved_profile.get("max_tokens") == 512
        assert BaseProvider.get("local").get_model("local-model").max_tokens.default_value == 512

        with pytest.raises(ValueError, match="already registered"):
            BaseProvider.register(registered)
        BaseProvider.register(registered, replace_existing=True)
        assert BaseProvider.get("local").get_model("local-model").max_tokens.default_value == 4096
    finally:
        BaseProvider.unregister("local")
    assert "local" not in BaseProvider.list_providers()


def test_catalogue_accessors_borrow_owned_models_and_return_a_new_list():
    provider = DeepseekProvider()
    entries = provider.list_models()
    model = provider.get_model("deepseek-flash")
    assert model is entries[0]
    assert model is provider.get_profile().list_models()[0]
    entries.clear()
    assert provider.get_model("deepseek-flash") is model
    provider.get_profile().delete_model(["deepseek-v4-pro"])
    assert [item.model.default_value for item in provider.list_models()] == ["deepseek-flash"]
    assert len(BaseProvider.get("deepseek").list_models()) == 2


def test_custom_provider_accepts_application_defined_models():
    provider = CustomProvider(
        profile=ProviderProfile.from_dict(
            {"protocol": "openai_chat", "models": [{"model": "application-model"}]}
        )
    )
    provider.get_profile().add_models(ModelProfile.from_dict({"model": "another-model"}))
    assert provider.get_model("another-model").model.default_value == "another-model"
    assert provider.create_llm("application-model").resolved_profile.protocol == "openai_chat"


@pytest.mark.parametrize("name", [None, "", " ", "unknown-provider"])
def test_unknown_or_invalid_registry_names_raise_public_errors(name):
    error = TypeError if name is None else ValueError
    with pytest.raises(error):
        BaseProvider.get(name)


def test_unknown_model_errors_do_not_modify_the_catalogue():
    provider = DeepseekProvider()
    before = provider.get_profile().to_dict()
    with pytest.raises(TypeError, match="string"):
        provider.get_model(None)
    with pytest.raises(ValueError, match="unknown model"):
        provider.create_llm("unknown-model")
    assert provider.get_profile().to_dict() == before
