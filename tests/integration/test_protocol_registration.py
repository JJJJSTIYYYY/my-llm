"""A protocol implemented from the abstract contracts joins every request path."""

from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Annotated

import pytest
from pydantic import BaseModel
from typing_extensions import TypedDict

from my_llm import (
    Attribute,
    Config,
    ConfigurationError,
    InputParameter,
    ModelProfile,
    MyCodec,
    MyLLM,
    OutputParameter,
    ProtocolDefaults,
    ProviderProfile,
    SemanticLossError,
    UnsupportedProviderError,
    Usage,
    omit,
    resolve_profiles,
)
from my_llm.basic import protocols
from my_llm.codec.base import BaseCodec, BaseDecoder, BaseEncoder, BaseTransport
from my_llm.codec.shared.conversion import (
    decode_functions,
    encode_functions,
    select,
    text,
)
from my_llm.codec.shared.stream import BlockRef, events, metadata
from my_llm.middleware.stream import StreamBatch
from my_llm.runtime.state import StreamState
from tests.helpers.profiles import config
from tests.helpers.protocols import PROTOCOLS, stream_events

PROTOCOL = "independent_test_protocol"


class NativeMessage(TypedDict):
    speaker: str
    body: str


class NativeMessageObject(BaseModel):
    speaker: str
    body: str


class NativeTool(TypedDict):
    fn: str
    schema: dict


class Encoder(BaseEncoder):
    __slots__ = ()
    message_type = NativeMessage
    tool_type = NativeTool
    protocol = PROTOCOL

    def match_item(self, item):
        return ("speaker" in item and "body" in item) or "fn" in item

    def _messages(self, values, profile=None, **parameters):
        return [
            {
                "role": value["speaker"],
                "content": [
                    {
                        "type": "text",
                        "text": self.parameter_value(value, profile, "content", "$.body"),
                    }
                ],
                "protocol": self.protocol,
            }
            for value in values
        ]

    def _tools(self, values, profile=None, **parameters):
        return encode_functions(
            values,
            lambda value: [{"name": value["fn"], "parameters": value["schema"]}],
        )

    def _chunks(self, values, profile=None, **parameters):
        result = []
        for value in values:
            operations = (
                [{"type": "finish", "reason": "stop"}]
                if value["done"]
                else [
                    {
                        "type": "block_delta",
                        "ref": BlockRef("body"),
                        "kind": "text",
                        "field": "text",
                        "value": deepcopy(
                            self.parameter_value(value, profile, "content", "$.body")
                        ),
                    }
                ]
            )
            if "trace" in value:
                operations.insert(
                    0,
                    metadata(select(value["trace"], "token", "phase"), path=("trace",)),
                )
            result.append(StreamBatch(self.protocol, operations))
        return result

    def usage(self, value):
        return Usage.from_record(value)


class Decoder(BaseDecoder):
    __slots__ = ()
    message_path = ("dialog",)

    tool_path = ("functions",)

    message_type = NativeMessage

    tool_type = NativeTool

    usage_modes = ("independent_counter_mode",)

    request_schema = {
        "model": str,
        "dialog": list[NativeMessage],
        "functions": list[NativeTool],
        "hint": dict,
        "limit": int,
    }

    protocol = PROTOCOL

    def _messages(self, values, profile=None, **parameters):
        return [{"speaker": value["role"], "body": text(value["content"])} for value in values]

    def _tools(self, values, profile=None, **parameters):
        return decode_functions(
            values,
            lambda functions: [
                {"fn": value["name"], "schema": value["parameters"]} for value in functions
            ],
        )

    def _chunks(self, values, profile=None, **parameters):
        result = []
        for event in events(values):
            if event["type"] == "delta":
                result.append({"body": deepcopy(event["value"]), "done": False})
            elif event["type"] == "finish":
                result.append(
                    {
                        "body": "",
                        "done": True,
                        **(
                            {"trace": deepcopy(select(parameters["trace"], "token", "phase"))}
                            if "trace" in parameters
                            else {}
                        ),
                    }
                )
        return result

    def usage(self, value):
        return value.to_record() if value is not None else None

    def assemble_request(self, messages, tools, profile, *, request, **parameters):
        return {
            **request,
            "model": profile.model,
            "dialog": messages,
            "functions": tools,
        }


class Client:
    created = []

    def __init__(self):
        self.created.append(self)
        self.requests = []
        self.streams_closed = 0
        self.closed = False

    async def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def reset_created_clients():
    Client.created = []


class Transport(BaseTransport):
    __slots__ = ()

    def validate_request(self, request, profile, **parameters):
        return request

    def create_client(self, profile, **parameters):
        return Client()

    @asynccontextmanager
    async def upstream(self, client, request):
        client.requests.append(request)

        async def stream():
            yield {"body": "hello ", "done": False}
            yield {"body": "extension", "done": False}
            yield {"body": "", "done": True}

        try:
            yield stream()
        finally:
            client.streams_closed += 1


class Codec(BaseCodec):
    __slots__ = ("encoder", "decoder", "transport", "_defaults")
    protocol_or_api_style = PROTOCOL
    _DEFAULTS = ProtocolDefaults(
        should_feedback_reasoning_item=config("none"),
        max_tokens=InputParameter(path="$.limit", default_value=omit),
        content=OutputParameter(path="$.body", default_value=omit),
        reasoning_content=OutputParameter(path="$.thinking", default_value=omit),
        reasoning_enable=InputParameter(path="$.hint", default_value={"level": 1}),
        reasoning_effort=InputParameter(path="$.hint.level", default_value=omit, supports=False),
    )
    encoder_type = Encoder
    decoder_type = Decoder
    transport_type = Transport

    def __init__(self):
        super().__init__()
        self._defaults = deepcopy(self._DEFAULTS)
        self.encoder = self.encoder_type()
        self.decoder = self.decoder_type()
        self.transport = self.transport_type()

    @property
    def defaults(self):
        return self._defaults

    def to_dict(self, message):
        return message.model_dump(exclude_unset=True)

    def to_object(self, message):
        return NativeMessageObject.model_construct(**message)


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(protocols, "_CODECS", protocols.registered_codec_factories())
    MyCodec.register(Codec)


def profiles():
    return (
        ProviderProfile(
            protocol=Config(default_value=PROTOCOL), usage_mode=config("independent_counter_mode")
        ),
        ModelProfile(
            model=Attribute(default_value="independent"), supports_function_calling=config(True)
        ),
    )


async def test_new_protocol_reuses_caches_with_unhashable_annotations(registered, monkeypatch):
    class Hint(TypedDict):
        level: int

    class AnnotatedDecoder(Decoder):
        __slots__ = ()
        message_type = Annotated[NativeMessage, {"vendor": "independent"}]
        request_schema = {
            **Decoder.request_schema,
            "dialog": Annotated[list[NativeMessage], {"collection": "dialog"}],
            "hint": Annotated[Hint, {"vendor": "hint"}],
        }

    @dataclass(kw_only=True)
    class ExtendedModel(ModelProfile):
        vendor: InputParameter[str] = field(
            default_factory=lambda: InputParameter(path="$.hint.vendor", default_value="extra"),
        )

    monkeypatch.setattr(Codec, "decoder_type", AnnotatedDecoder)
    provider, _ = profiles()
    llm = MyLLM(
        provider=provider,
        model=ExtendedModel(model=Attribute(default_value="independent")),
        stdio_protocol=PROTOCOL,
    )
    for body in ("first request", "second request"):
        result = await llm.generate(messages=[{"speaker": "user", "body": body}], reasoning=True)
        assert result == {"speaker": "assistant", "body": "hello extension"}
    client = Client.created[-1]
    assert [
        request["dialog"][0]["body"] for instance in Client.created for request in instance.requests
    ] == [
        "first request",
        "second request",
    ]
    assert all(
        request["hint"] == {"level": 1, "vendor": "extra"}
        for instance in Client.created
        for request in instance.requests
    )
    assert sum(instance.streams_closed for instance in Client.created) == 2
    assert client.closed


@pytest.mark.parametrize("streaming", [False, True])
async def test_registered_codec_owns_sdk_message_representations(registered, streaming):
    provider, model = profiles()
    llm = MyLLM(provider=provider, model=model, stdio_protocol=PROTOCOL)
    result = await llm.generate(
        messages=[NativeMessageObject(speaker="user", body="hello")], stream=streaming
    )
    if streaming:
        async with result:
            async for event in result:
                assert isinstance(event, dict)
        result = result.result
    assert isinstance(result, NativeMessageObject)
    assert result.speaker == "assistant" and result.body == "hello extension"
    assert Client.created[-1].closed and Client.created[-1].streams_closed == 1


def test_new_protocol_queries_filter_plans_once_per_batch(registered, monkeypatch):
    from my_llm.cache.compiled_cache import SchemaKey

    calls = []
    original = SchemaKey.__init__

    def counted(self, schema):
        calls.append(schema)
        original(self, schema)

    monkeypatch.setattr(SchemaKey, "__init__", counted)
    provider, model = profiles()
    profile = resolve_profiles(provider, model)
    messages = [{"speaker": "user", "body": str(index), "vendor": True} for index in range(100)]
    tools = [{"fn": "fn", "schema": {"properties": {}}, "vendor": True} for _ in range(100)]
    native = Decoder()
    assert native.filter_messages(messages, profile) == [
        {"speaker": "user", "body": str(index)} for index in range(100)
    ]
    filtered_tools = native.filter_tools(tools, profile)
    assert len(calls) == 2
    assert len(filtered_tools) == 100
    filtered_tools[0]["schema"]["changed"] = True
    assert "changed" not in tools[0]["schema"]


def test_builtin_fixture_protocols_cover_all_registered_protocols():
    assert set(PROTOCOLS) == set(MyCodec()._codecs)


def test_registration_adds_defaults_and_preserves_existing_converter_snapshot(monkeypatch):
    monkeypatch.setattr(protocols, "_CODECS", protocols.registered_codec_factories())
    existing = MyCodec()
    MyCodec.register(Codec)
    assert PROTOCOL not in existing._codecs
    assert isinstance(MyCodec()._codecs[PROTOCOL], Codec)
    provider, model = profiles()
    resolved = resolve_profiles(provider, model)
    assert resolved.parameter("max_tokens", "input").path == "$.limit"
    assert resolved.parameter("content", "output").path == "$.body"
    assert resolved.get("usage_mode") == "independent_counter_mode"
    with pytest.raises(ConfigurationError, match="registered|duplicate|already"):
        MyCodec.register(Codec)
    with pytest.raises(UnsupportedProviderError):
        existing._transport(PROTOCOL)


@pytest.mark.parametrize(
    "bindings,match",
    [
        ({"protocol_or_api_style": " "}, "non-empty"),
        ({"defaults": {}}, "ProtocolDefaults"),
        ({"encoder": object()}, "BaseEncoder"),
        ({"decoder": object()}, "BaseDecoder"),
        ({"transport": object()}, "BaseTransport"),
        ({"protocol_or_api_style": "different_name"}, "same protocol"),
    ],
)
def test_registration_rejects_invalid_external_components(bindings, match):
    class InvalidCodec(Codec):
        pass

    def invalid():
        codec = InvalidCodec()
        for name, value in bindings.items():
            setattr(codec, "_defaults" if name == "defaults" else name, value)
        return codec

    with pytest.raises(ConfigurationError, match=match):
        MyCodec.register(invalid)


def test_registration_requires_a_factory_returning_codecs():
    with pytest.raises(ConfigurationError, match="factory|callable"):
        MyCodec.register(Codec())
    with pytest.raises(ConfigurationError, match="BaseCodec"):
        MyCodec.register(object)


def test_registration_allows_instance_state_and_keeps_components_independent(monkeypatch):
    monkeypatch.setattr(protocols, "_CODECS", protocols.registered_codec_factories())

    class StatefulEncoder(Encoder):
        def __init__(self):
            self.pending = []

    class StatefulCodec(Codec):
        encoder_type = StatefulEncoder

        def __init__(self):
            super().__init__()
            self.pending = []

    MyCodec.register(StatefulCodec)
    first, second = MyCodec()._codecs[PROTOCOL], MyCodec()._codecs[PROTOCOL]
    assert first is not second
    for name in ("encoder", "decoder", "transport", "semantic_loss_adaptor"):
        assert getattr(first, name) is not getattr(second, name)
    first.pending.append("owned")
    first.encoder.pending.append("owned")
    assert second.pending == []
    assert second.encoder.pending == []


@pytest.mark.parametrize("component", ["codec", "encoder", "decoder", "transport"])
def test_registration_rejects_factories_sharing_components(monkeypatch, component):
    monkeypatch.setattr(protocols, "_CODECS", protocols.registered_codec_factories())
    shared = Codec()

    def factory():
        if component == "codec":
            return shared
        codec = Codec()
        setattr(codec, component, getattr(shared, component))
        return codec

    with pytest.raises(ConfigurationError, match="independent|shared|new instance"):
        MyCodec.register(factory)


def collected_text(protocol, result):
    if protocol is None:
        assert result["speaker"] == "assistant"
        return result["body"]
    if protocol == "openai_responses":
        assert isinstance(result, list)
        assert result[0]["type"] == "message"
        assert result[0]["role"] == "assistant"
        assert all(block["type"] == "output_text" for block in result[0]["content"])
        return "".join(block["text"] for block in result[0]["content"])
    assert result["role"] == "assistant"
    if protocol == "anthropic":
        assert all(block["type"] == "text" for block in result["content"])
        return "".join(block["text"] for block in result["content"])
    return result["content"]


def streamed_text(protocol, chunks):
    if protocol is None:
        assert chunks[-1] == {"body": "", "done": True}
        return "".join(chunk["body"] for chunk in chunks)
    if protocol == "openai_chat":
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        return "".join(
            chunk["choices"][0]["delta"].get("content", "")
            for chunk in chunks
            if chunk.get("choices")
        )
    if protocol == "openai_responses":
        assert chunks[-1]["type"] == "response.completed"
        return "".join(
            chunk["delta"] for chunk in chunks if chunk["type"] == "response.output_text.delta"
        )
    if protocol == "anthropic":
        assert chunks[-1]["type"] == "message_stop"
        return "".join(
            chunk["delta"]["text"]
            for chunk in chunks
            if chunk["type"] == "content_block_delta" and chunk["delta"]["type"] == "text_delta"
        )
    assert chunks[-1]["done"] is True
    return "".join(chunk["message"]["content"] for chunk in chunks)


@pytest.mark.parametrize("stdio", [None, *PROTOCOLS])
@pytest.mark.parametrize("streaming", [False, True])
async def test_independent_protocol_joins_conversion_and_request_lifecycle(
    registered, stdio, streaming
):
    provider, model = profiles()
    messages = [{"speaker": "user", "body": "hi"}]
    tools = [{"fn": "weather", "schema": {"type": "object"}}]
    if stdio is not None:
        converted = MyCodec().convert(
            messages=messages, tools=tools, input_format=PROTOCOL, target_format=stdio
        )
        messages, tools = converted["messages"], converted["tools"]
    llm = MyLLM(provider=provider, model=model, stdio_protocol=stdio)
    result = await llm.generate(messages=messages, tools=tools, stream=streaming, max_tokens=23)
    if streaming:
        chunks = [chunk async for chunk in result]
        assert streamed_text(stdio, chunks) == "hello extension"
        result = result.result
    assert llm.stdio_protocol == (stdio or PROTOCOL)
    assert collected_text(stdio, result) == "hello extension"
    client = Client.created[-1]
    assert client.requests == [
        {
            "model": "independent",
            "limit": 23,
            "dialog": [{"speaker": "user", "body": "hi"}],
            "functions": [{"fn": "weather", "schema": {"type": "object"}}],
        }
    ]
    assert client.streams_closed == 1
    assert client.closed
    assert client.closed


@pytest.mark.parametrize("upstream", PROTOCOLS)
@pytest.mark.parametrize("streaming", [False, True])
async def test_builtin_upstreams_render_registered_protocol_without_shared_changes(
    registered, monkeypatch, upstream, streaming
):
    transport = MyCodec()._transport(upstream)

    @asynccontextmanager
    async def upstream_events(self, client, request):
        client.requests.append(request)

        async def stream():
            for event in stream_events(upstream, tool=False):
                yield event

        try:
            yield stream()
        finally:
            client.streams_closed += 1

    async def close_client(self, client):
        await client.close()

    monkeypatch.setattr(
        type(transport), "create_client", lambda self, profile, **parameters: Client()
    )
    monkeypatch.setattr(type(transport), "upstream", upstream_events)
    monkeypatch.setattr(type(transport), "close_client", close_client)
    provider = ProviderProfile(protocol=Config(default_value=upstream))
    model = ModelProfile(model=Attribute(default_value="builtin"))
    llm = MyLLM(provider=provider, model=model, stdio_protocol=PROTOCOL)
    result = await llm.generate(
        messages=[{"speaker": "user", "body": "hi"}], stream=streaming, max_tokens=23
    )
    if streaming:
        chunks = [chunk async for chunk in result]
        assert streamed_text(None, chunks) == "Hello"
        result = result.result
    assert collected_text(None, result) == "Hello"
    client = Client.created[-1]
    assert client.streams_closed == 1
    assert client.closed
    request = client.requests[0]
    if upstream == "openai_responses":
        assert request["input"] == [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}],
            }
        ]
    elif upstream == "anthropic":
        assert request["messages"] == [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        ]
    else:
        assert request["messages"] == [{"role": "user", "content": "hi"}]
    assert client.closed


async def test_protocol_default_bindings_are_isolated_between_profiles_and_requests(registered):
    provider, model = profiles()
    resolved = resolve_profiles(provider, model)
    resolved.get("reasoning_enable")["level"] = 99
    assert resolve_profiles(provider, model).get("reasoning_enable") == {"level": 1}
    llm = MyLLM(provider=provider, model=model, stdio_protocol=PROTOCOL)
    messages = [{"speaker": "user", "body": "hi"}]
    await llm.generate(messages=messages, reasoning=True)
    client = Client.created[-1]
    assert client.requests[0]["hint"] == {"level": 1}
    client.requests[0]["hint"]["level"] = 99
    await llm.generate(messages=messages, reasoning=True)
    assert Client.created[-1].requests[0]["hint"] == {"level": 1}
    assert llm.resolved_profile.get("reasoning_enable") == {"level": 1}
    assert Codec._DEFAULTS.reasoning_enable.default_value == {"level": 1}
    assert sum(instance.streams_closed for instance in Client.created) == 2
    assert client.closed


def test_custom_usage_mode_is_owned_by_decoder(registered):
    provider, model = profiles()
    instance = MyLLM(provider=replace(provider, usage_mode=config("native")), model=model)
    inputs = instance._codec.encode(
        [{"speaker": "user", "body": "complete tail"}], input_format=PROTOCOL
    )
    with pytest.raises(SemanticLossError, match="usage_mode") as caught:
        instance._codec._request(inputs, instance.resolved_profile)
    assert "complete tail" in str(caught.value.draft)
    assert [(loss.origin_path, loss.origin_value) for loss in caught.value.losses] == [
        ("$.usage_mode", "native")
    ]


def test_registered_protocol_owns_its_metadata_projection_and_merge_paths(registered):
    class UnreadableExtension:
        def __deepcopy__(self, memo):
            raise AssertionError("copied an unconfigured native metadata field")

    codec, state = MyCodec(), StreamState("independent")
    incoming = [
        {
            "body": "hello",
            "done": False,
            "trace": {"token": "trace-1", "vendor_unconfigured": UnreadableExtension()},
        },
        {"body": "", "done": True, "trace": {"phase": "complete"}},
    ]
    encoded = codec._encode_chunks(chunks=incoming, input_format=PROTOCOL)
    assert "vendor_unconfigured" not in str(encoded)
    operations = state.feed(encoded)
    operations.extend(state.finish())
    assert state.metadata["trace"] == {"token": "trace-1", "phase": "complete"}
    output = codec._decode(
        chunks=operations, target_format=PROTOCOL, stream_metadata=state.metadata, **state.metadata
    )["chunks"]
    assert output[-1] == {
        "body": "",
        "done": True,
        "trace": {"token": "trace-1", "phase": "complete"},
    }


def test_independent_stream_hooks_capture_their_mutable_metadata(registered):
    codec = MyCodec()._codecs[PROTOCOL]
    trace = {"token": {"parts": ["original"]}}
    incoming = [{"body": "hello", "done": False, "trace": trace}]
    encoded = codec.encoder.chunks(incoming)
    expected = deepcopy(encoded)

    trace["token"]["parts"].append("caller edit")
    assert encoded == expected
    assert encoded[0].events[0] == {
        "type": "metadata",
        "path": ("trace",),
        "values": {"token": {"parts": ["original"]}},
    }
    assert trace["token"]["parts"] == ["original", "caller edit"]

    output = codec.decoder.chunks([{"type": "finish", "reason": "stop"}], trace=trace)
    expected_output = deepcopy(output)
    trace["token"]["parts"].append("later edit")
    assert output == expected_output
    output[0]["trace"]["token"]["parts"].append("output edit")
    assert trace["token"]["parts"] == ["original", "caller edit", "later edit"]


@pytest.mark.parametrize(
    "payload,expected", [({}, "fallback"), ({"body": None}, None), ({"body": "actual"}, "actual")]
)
def test_external_encoder_inherits_output_routes_and_missing_value_semantics(
    registered, payload, expected
):
    provider, model = profiles()
    declaration = OutputParameter(
        comment="Presentation only",
        path="$.vendor.body",
        default_value="fallback",
    )
    profile = resolve_profiles(provider, replace(model, content=declaration))
    codec = MyCodec()
    intermediate = codec._codecs[PROTOCOL].encoder.chunks(
        [{"body": "native", "done": False, "vendor": payload}], profile
    )
    assert intermediate[0]["events"][0]["value"] == expected
    request = codec._request(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]}, profile
    )
    assert "vendor" not in request
    assert request["dialog"] == [{"speaker": "user", "body": "hello"}]


def test_external_protocol_inherits_generic_input_parameters_and_source_isolation(registered):
    @dataclass(kw_only=True)
    class ExtensionModel(ModelProfile):
        vendor_limit: InputParameter[int] = field(
            default_factory=lambda: InputParameter(path="$.hint.vendor", default_value=7),
        )
        encoder_only: OutputParameter[str] = field(
            default_factory=lambda: OutputParameter(
                path="$.hint.leak",
                default_value="must not leak",
            ),
        )

    provider, _ = profiles()
    model = ExtensionModel(
        model=Attribute(default_value="independent"),
        content=OutputParameter(path="$.hint.body", default_value="fallback"),
    )
    profile = resolve_profiles(provider, model)
    codec = MyCodec()
    intermediate = codec._codecs[PROTOCOL].encoder.messages(
        [{"speaker": "user", "body": "native"}], profile
    )
    assert intermediate[0]["content"][0]["text"] == "fallback"
    request = codec._request({"messages": intermediate}, profile)
    assert request["hint"] == {"vendor": 7}
    assert "encoder_only" not in request
    assert "body" not in request
    assert "request_parameters" not in Decoder.__dict__
