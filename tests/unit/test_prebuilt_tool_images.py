"""Preset image relocation preserves native data and explicit cache repairs."""

from copy import deepcopy
from inspect import isawaitable

import pytest

from my_llm import (
    Config,
    MyCodec,
    MyLLM,
    SemanticLossContext,
    SemanticLossError,
    SemanticLossGroup,
    SemanticLossHookException,
    SemanticLossItem,
    TextContent,
    UserMessage,
    omit,
)
from my_llm.cache.message_cache import MessageCacheBatch
from tests.helpers.chat_history import assert_chat_tool_sequence
from tests.helpers.profiles import parameter
from tests.helpers.sdk import MESSAGE_TYPES, assert_input_native
from tests.helpers.tool_images import (
    DATA,
    HOOKS,
    REFERENCES,
    URL,
    configured_llm,
    expected_image_message,
    history,
    image_messages,
    image_references,
    picture_history,
    prepare,
)
from tests.performance.workloads import PNG, profiles


@pytest.mark.parametrize("target", HOOKS)
@pytest.mark.parametrize("source", ["anthropic", "openai_responses", "middleware"])
@pytest.mark.parametrize("cached", [False, True])
async def test_presets_move_images_without_mutating_inputs_and_preserve_retries(
    target, source, cached
):
    messages = history(source)
    before = deepcopy(messages)
    llm = configured_llm(target, source, cached)
    first = await prepare(llm, messages)
    retry = await prepare(llm, messages)
    key = "messages"
    references = image_references(image_messages(first[key])[0])
    assert references == REFERENCES
    expected = expected_image_message(target, references)
    assert image_messages(first[key])[0] == expected
    assert first[key] == retry[key]
    tool_index = next(i for i, m in enumerate(first[key]) if m["role"] == "tool")
    assert first[key][tool_index + 1] == expected
    assert first[key][tool_index + 2]["content"] in ("tail", "complete tail")
    if target == "openai_chat":
        assert_chat_tool_sequence(first[key])
        assert_chat_tool_sequence(retry[key])
    tool = next(message for message in first[key] if message["role"] == "tool")
    assert tool["content"] == f"before{references[0]}{references[1]}after"
    assert_input_native(image_messages(first[key])[0], MESSAGE_TYPES[target])
    assert messages == before
    if cached:
        # Request edits and unrelated generation options cannot replace history.
        image_messages(first[key])[0].clear()
        next_input = (
            [UserMessage("user", [TextContent("next")])]
            if source == "middleware"
            else [{"role": "user", "content": "next"}]
        )
        following = await prepare(llm, next_input)
        assert image_messages(following[key]) == [expected]
        assert following[key][:-1] == retry[key]
        if target == "openai_chat":
            assert_chat_tool_sequence(following[key])


@pytest.mark.parametrize("target", HOOKS)
async def test_presets_retry_after_cache_extension_failure(monkeypatch, target):
    replace = MessageCacheBatch.replace
    attempts = 0

    def fail_once(batch, messages):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("cache write failed")
        replace(batch, messages)

    monkeypatch.setattr(MessageCacheBatch, "replace", fail_once)
    llm = configured_llm(target, cached=True)
    with pytest.raises(SemanticLossHookException) as caught:
        await prepare(llm, picture_history())
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert str(caught.value.__cause__) == "cache write failed"
    request = await prepare(llm, picture_history())
    retry = await prepare(llm, picture_history())
    key = "messages"
    assert image_messages(request[key])[0] == expected_image_message(target, REFERENCES)
    assert retry[key] == request[key]
    assert attempts == 2


@pytest.mark.parametrize("target", HOOKS)
async def test_expiring_cache_allows_same_input_to_be_handled_again(target):
    llm = configured_llm(target, cached=True)
    first = await prepare(llm, picture_history())
    llm._codec._expire_message_cache(llm._message_cache_key)
    following = await prepare(llm, picture_history())
    key = "messages"
    assert first[key] == following[key]
    assert image_messages(following[key])[0] == expected_image_message(target, REFERENCES)


@pytest.mark.parametrize("target", HOOKS)
async def test_presets_accept_unrelated_losses_while_still_moving_images(target):
    llm = configured_llm(
        target, max_tokens=parameter("max_tokens", protocol=target, supports=False)
    )
    request = await prepare(llm, picture_history(), max_tokens=128)
    key = "messages"
    assert image_messages(request[key])[0] == expected_image_message(target, REFERENCES)


@pytest.mark.parametrize("target", HOOKS)
@pytest.mark.parametrize("vision", [Config(default_value=False), None, omit])
async def test_presets_insert_placeholders_for_models_without_vision(target, vision):
    llm = configured_llm(target, cached=True, supports_vision=vision)
    request = await prepare(llm, picture_history())
    assert URL not in str(request) and DATA not in str(request)
    tool = next(message for message in request["messages"] if message["role"] == "tool")
    references = image_references(tool)
    assert tool["content"] == f"before{references[0]}{references[1]}after"
    assert str(request).count("[Unsupported Image]") == 2
    key = "messages"
    retry = await prepare(llm, picture_history())
    assert retry[key] == request[key]
    following = await prepare(llm, [{"role": "user", "content": "next"}])
    assert following[key][:-1] == request[key]


@pytest.mark.parametrize("target", HOOKS)
def test_default_loss_policy_does_not_call_presets(target):
    with pytest.raises(SemanticLossError):
        MyCodec().convert(picture_history(), input_format="anthropic", target_format=target)


@pytest.mark.parametrize("target", HOOKS)
async def test_presets_use_the_resolved_profile_snapshot(target):
    provider, model = profiles(target)
    llm = MyLLM(
        provider=provider,
        model=model,
        stdio_protocol="anthropic",
        semantic_loss_protocol="hook",
        input_semantic_loss_hook=HOOKS[target],
    )
    model.supports_vision = Config(default_value=False)
    request = await prepare(llm, picture_history())
    key = "messages"
    assert image_messages(request[key])[0] == expected_image_message(target, REFERENCES)


@pytest.mark.parametrize("target", HOOKS)
@pytest.mark.parametrize("source", ["openai_chat"])
async def test_model_image_losses_also_receive_markers_for_native_user_images(target, source):
    message = {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}],
    }
    request = await prepare(
        configured_llm(target, source, supports_vision=Config(default_value=False)), [message]
    )
    assert PNG not in str(request)
    assert str(request).count("[Unsupported Image]") == 1


@pytest.mark.parametrize("target", HOOKS)
async def test_presets_treat_output_or_other_losses_as_handled(target):
    handler = HOOKS[target]
    draft = {"messages": []}
    losses = SemanticLossGroup([SemanticLossItem(object(), "$", "unrelated")])
    for context in (
        SemanticLossContext("anthropic", target, "input", "request"),
        SemanticLossContext("anthropic", target, "output", "result"),
    ):
        result = handler(draft, losses, context)
        if isawaitable(result):
            await result
    assert draft == {"messages": []}


async def test_repeated_image_values_are_not_deduplicated_inside_one_tool_result():
    messages = picture_history()
    messages[1]["content"][0]["content"].insert(
        2, deepcopy(messages[1]["content"][0]["content"][1])
    )
    request = await prepare(configured_llm("openai_chat"), messages)
    assert [
        part["image_url"]["url"]
        for part in image_messages(request["messages"])[0]["content"]
        if part["type"] == "image_url"
    ] == [
        URL,
        URL,
        f"data:image/png;base64,{DATA}",
    ]
    references = image_references(image_messages(request["messages"])[0])
    assert references == [REFERENCES[0], REFERENCES[0], REFERENCES[1]]
    tool = next(message for message in request["messages"] if message["role"] == "tool")
    assert tool["content"] == "before" + "".join(references) + "after"


@pytest.mark.parametrize("source", ["anthropic", "openai_responses", "middleware"])
@pytest.mark.parametrize("vision", [False, True])
async def test_image_hashes_match_across_instances_and_vision_capabilities(source, vision):
    requests = []
    for _ in range(2):
        llm = configured_llm("openai_chat", source, supports_vision=Config(default_value=vision))
        request = await prepare(llm, history(source))
        assert image_references(image_messages(request["messages"])[0]) == REFERENCES
        assert str(request).count("[Unsupported Image]") == (0 if vision else 2)
        requests.append(request)
    assert requests[0] == requests[1]


@pytest.mark.parametrize(
    "image_index,field,value",
    [
        (1, "url", "https://example.com/b.png"),
        (2, "data", "b3RoZXI="),
        (2, "media_type", "image/jpeg"),
    ],
)
async def test_changing_image_source_changes_only_its_hash(image_index, field, value):
    llm = configured_llm("openai_chat", "middleware")
    messages = history("middleware")
    first = await prepare(llm, messages)
    setattr(messages[1].content[image_index].source, field, value)
    second = await prepare(llm, messages)
    first_refs = image_references(image_messages(first["messages"])[0])
    second_refs = image_references(image_messages(second["messages"])[0])
    changed = image_index - 1
    assert first_refs == REFERENCES
    assert first_refs[changed] != second_refs[changed]
    assert first_refs[1 - changed] == second_refs[1 - changed]
