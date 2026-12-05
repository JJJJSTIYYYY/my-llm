"""Shared request preparation runs once and preserves validation and ownership."""

from copy import deepcopy
from unittest.mock import patch

import pytest

from my_llm import ConfigurationError, MyCodec, SemanticLossError, omit
from my_llm.codec.shared.options import resolve_options
from my_llm.utils.paths import path_value
from tests.helpers.profiles import config, parameter
from tests.helpers.protocols import PROTOCOLS
from tests.helpers.requests import encode_request


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_request_resolves_shared_options_once(profile_factory, protocol):
    profile = profile_factory(protocol, max_tokens=parameter("max_tokens", 4096, protocol=protocol))
    with patch("my_llm.codec.base.decoder.resolve_options", wraps=resolve_options) as resolve:
        request = encode_request(profile, reasoning=True)
    assert request["model"] == profile.model
    resolve.assert_called_once_with(profile, reasoning=True)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize(
    "parameters,match",
    [
        ({"reasoning": "enabled"}, "reasoning must be a bool"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"extra_body": {"model": "override"}}, "cannot override protocol parameters"),
    ],
)
def test_invalid_options_fail_before_translation(
    monkeypatch, profile_factory, protocol, parameters, match
):
    codec = MyCodec()
    intermediate = codec.encode([{"role": "user", "content": "hello"}], input_format="openai_chat")

    def must_not_translate(*args, **kwargs):
        pytest.fail("invalid generation options reached the Decoder")

    monkeypatch.setattr(type(codec._decoder(protocol)), "_messages", must_not_translate)
    with pytest.raises(ConfigurationError, match=match):
        codec._request(
            intermediate,
            profile_factory(protocol, max_tokens=parameter("max_tokens", 4096, protocol=protocol)),
            **parameters,
        )


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_protected_binding_fails_before_translation(monkeypatch, profile_factory, protocol):
    codec = MyCodec()
    intermediate = codec.encode([{"role": "user", "content": "hello"}], input_format="openai_chat")
    profile = profile_factory(
        protocol,
        max_tokens=parameter("max_tokens", 4096, protocol=protocol),
        reasoning_enable=parameter(
            "reasoning_enable", "override", protocol=protocol, path="$.model"
        ),
    )

    def must_not_translate(*args, **kwargs):
        pytest.fail("a protected reasoning binding reached the Decoder")

    monkeypatch.setattr(type(codec._decoder(protocol)), "_messages", must_not_translate)
    with pytest.raises(ConfigurationError, match="cannot override protocol parameters"):
        codec._request(intermediate, profile, reasoning=True)


def test_responses_omitted_path_disables_generated_effort(profile_factory):
    profile = profile_factory(
        "openai_responses",
        reasoning_enable=parameter(
            "reasoning_enable", {"summary": "detailed"}, protocol="openai_responses"
        ),
        reasoning_effort=omit,
    )
    request = encode_request(profile, reasoning_effort="high")
    assert request["reasoning"] == {"summary": "detailed"}


@pytest.mark.parametrize(
    "protocol,body,body_path,request_path",
    [
        ("openai_chat", {"stop": ["value"]}, "stop", "extra_body.stop"),
        ("openai_responses", {"stop": ["value"]}, "stop", "extra_body.stop"),
        ("anthropic", {"stop_sequences": ["value"]}, "stop_sequences", "stop_sequences"),
    ],
)
def test_prepared_options_and_requests_own_their_nested_values(
    profile_factory, protocol, body, body_path, request_path
):
    codec = MyCodec()
    profile_body = deepcopy(body)
    caller_body = deepcopy(body)
    path_value(profile_body, "$." + body_path)[:] = ["profile"]
    path_value(caller_body, "$." + body_path)[:] = ["caller"]
    caller_headers = {"x-source": "caller"}
    profile = profile_factory(
        protocol,
        max_tokens=parameter("max_tokens", 4096, protocol=protocol),
        extra_body=config(profile_body),
        extra_headers=config({"x-source": "profile"}),
        reasoning_enable=parameter(
            "reasoning_enable", ["default"], protocol=protocol, path="$." + request_path
        ),
    )
    profile_before = deepcopy(profile.values)
    options = codec._decoder(protocol).validate_parameters(
        profile, reasoning=True, extra_body=caller_body, extra_headers=caller_headers
    )
    options_before = deepcopy(options)
    request = codec._decoder(protocol).request_parameters(profile, options)
    assert path_value(request, "$." + request_path) == ["default"]

    path_value(caller_body, "$." + body_path).append("caller edit")
    caller_headers["x-source"] = "caller edit"
    assert path_value(request, "$." + request_path) == ["default"]
    assert options == options_before

    path_value(request, "$." + request_path).append("request edit")
    if "extra_headers" in request:
        request["extra_headers"]["x-source"] = "request edit"
    assert options == options_before
    assert profile.values == profile_before
    assert path_value(profile_body, "$." + body_path) == ["profile"]
    assert path_value(
        codec._decoder(protocol).request_parameters(profile, options), "$." + request_path
    ) == ["default"]


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_none_effort_mapping_preserves_configuration_and_reports_requested_effort(
    profile_factory, protocol
):
    profile = profile_factory(
        protocol,
        max_tokens=parameter("max_tokens", 4096, protocol=protocol),
        reasoning_effort=parameter("reasoning_effort", supports=True, protocol=protocol),
        reasoning_effort_mapping=config(None),
    )
    assert profile.get("reasoning_effort_mapping", "missing") is None
    with pytest.raises(SemanticLossError, match="effort") as caught:
        encode_request(profile, reasoning_effort="high")
    assert caught.value.draft["model"] == profile.model
    assert "x" in str(caught.value.draft)


def test_explicit_reasoning_false_uses_none_mapping_with_shared_enable_path(profile_factory):
    profile = profile_factory(
        "openai_responses",
        reasoning_enable=parameter(
            "reasoning_enable", "high", protocol="openai_responses", path="$.reasoning.effort"
        ),
        reasoning_effort_mapping=config({"none": "none", "medium": "high", "high": "max"}),
        extra_body=config({"reasoning": {"effort": "high", "summary": "auto"}}),
    )
    assert encode_request(profile)["extra_body"]["reasoning"]["effort"] == "high"
    assert encode_request(profile, reasoning=False)["reasoning"] == {
        "effort": "none",
        "summary": "auto",
    }
    assert encode_request(profile, reasoning=True)["reasoning"]["effort"] == "high"
    assert encode_request(profile, reasoning_effort="high")["reasoning"]["effort"] == "max"


@pytest.mark.parametrize(
    "enable_path,effort_path",
    [
        ("$.reasoning", "$.extra_body.reasoning.effort"),
        ("$.extra_body.reasoning", "$.reasoning.effort"),
    ],
)
def test_reasoning_false_preserves_siblings_across_sdk_overlay_paths(
    profile_factory, enable_path, effort_path
):
    profile = profile_factory(
        "openai_responses",
        reasoning_enable=parameter(
            "reasoning_enable", protocol="openai_responses", path=enable_path
        ),
        reasoning_effort=parameter(
            "reasoning_effort", protocol="openai_responses", path=effort_path
        ),
        extra_body=config({"reasoning": {"effort": "high", "summary": "auto"}}),
    )
    request = encode_request(profile, reasoning=False)
    assert request["extra_body"]["reasoning"] == {"effort": "none", "summary": "auto"}


@pytest.mark.parametrize("overlay_tokens", [None, 3072])
def test_overlay_parameter_defaults_preserve_native_values_and_generated_precedence(
    profile_factory, overlay_tokens
):
    body = {"max_tokens": 4096}
    if overlay_tokens is not None:
        body["extra_body"] = {"max_tokens": overlay_tokens}
    profile = profile_factory(
        "anthropic",
        max_tokens=parameter(
            "max_tokens", 2048, protocol="anthropic", path="$.extra_body.max_tokens"
        ),
        extra_body=config(body),
    )
    request = encode_request(profile)
    expected = overlay_tokens if overlay_tokens is not None else 4096
    assert request["max_tokens"] == request["extra_body"]["max_tokens"] == expected
    request = encode_request(profile, max_tokens=512)
    assert request["max_tokens"] == request["extra_body"]["max_tokens"] == 512


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("mapping", [None, {"none": None}, {"none": omit}])
def test_explicit_reasoning_false_reports_unavailable_none_mapping(
    profile_factory, protocol, mapping
):
    profile = profile_factory(
        protocol,
        max_tokens=parameter("max_tokens", 4096, protocol=protocol),
        reasoning_enable=parameter(
            "reasoning_enable", True, protocol=protocol, path="$.extra_body.vendor_enabled"
        ),
        reasoning_effort=parameter(
            "reasoning_effort", protocol=protocol, supports=True, path="$.extra_body.vendor_effort"
        ),
        reasoning_effort_mapping=config(mapping),
    )
    with pytest.raises(SemanticLossError, match="disabling reasoning") as caught:
        encode_request(
            profile,
            reasoning=False,
            extra_body={"extra_body": {"vendor_enabled": True, "vendor_effort": "high"}}
            if protocol == "anthropic"
            else {"vendor_enabled": True, "vendor_effort": "high"},
        )
    assert caught.value.losses.items[0].origin_path == "$.reasoning"
    assert caught.value.losses.items[0].origin_value is False
    assert "vendor_enabled" not in caught.value.draft["extra_body"]
    assert "vendor_effort" not in caught.value.draft["extra_body"]


def test_chat_reasoning_false_disables_native_enable_with_unsupported_effort_route(profile_factory):
    profile = profile_factory(extra_body=config({"reasoning_effort": "high", "temperature": 0.25}))
    request = encode_request(profile, reasoning=False)
    assert request["extra_body"] == {"temperature": 0.25}
    assert request["reasoning_effort"] == "none"
