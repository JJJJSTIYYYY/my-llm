"""Generation failures retain their meaning across rendering and SDK validation."""

import asyncio

import pytest

from my_llm import (
    IncompleteStreamError,
    MessageValidationError,
    MyLLM,
    ResponseFailedError,
    SemanticLossError,
    SemanticLossHookException,
    TextContent,
    UserMessage,
)
from my_llm.middleware.stream import Usage
from tests.helpers.json_output import make_llm
from tests.helpers.profiles import parameter
from tests.helpers.protocols import chat_event
from tests.helpers.transport import FakeClient
from tests.performance.workloads import profiles


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("render_failure", [None, "signature", "hook"])
async def test_partial_rendering_preserves_the_original_stream_error(
    monkeypatch, streaming, render_failure
):
    error = ResponseFailedError("original provider failure", details={"code": "offline"})
    events = [
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": "partial answer"},
        },
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "call", "name": "f", "input": {}},
        },
    ]
    if render_failure is not None:
        # The pending tool defers this block until EOF, so both return modes
        # first attempt to render its signature while handling the source error.
        events.append(
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {
                    "type": "thinking",
                    "thinking": "working",
                    "signature": "offline-signature",
                },
            }
        )
    client = FakeClient(events, failure=error)
    monkeypatch.setattr("my_llm.codec.anthropic.transport.AsyncAnthropic", lambda **kw: client)

    def fail_hook(draft, losses, context):
        raise LookupError("partial hook failed")

    provider, model = profiles("anthropic")
    llm = MyLLM(
        provider=provider,
        model=model,
        stdio_protocol="openai_chat",
        semantic_loss_protocol="hook" if render_failure == "hook" else "raise",
        output_semantic_loss_hook=fail_hook if render_failure == "hook" else None,
    )
    with pytest.raises(ResponseFailedError) as caught:
        result = await llm.generate(
            messages=[{"role": "user", "content": "hello"}], stream=streaming
        )
        if streaming:
            async with result:
                async for _ in result:
                    pass
    assert caught.value is error
    assert error.details == {"code": "offline"}
    if render_failure is None:
        assert error.partial_message == {"role": "assistant", "content": "partial answer"}
    else:
        assert error.partial_message is None
        expected = (
            "SemanticLossHookException('semantic-loss hook failed')"
            if render_failure == "hook"
            else "SemanticLossError("
        )
        assert any(expected in note for note in error.__notes__)
        if render_failure == "hook":
            assert any("LookupError('partial hook failed')" in note for note in error.__notes__)
    assert client.upstream.closed and client.closed
    assert llm.get_last_usage() is None
    if streaming:
        assert result.result is None
    assert client.closed


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "failure",
    [
        "incomplete",
        "provider",
        "transport",
        "cancel",
        "semantic",
        "hook",
        "arguments",
        "client",
        "request",
        "cleanup",
    ],
)
async def test_execution_failures_do_not_publish_usage(monkeypatch, streaming, failure):
    good = FakeClient(
        [chat_event(content="previous"), chat_event(finish="stop", usage={"total_tokens": 7})]
    )
    events = [chat_event(content="partial"), chat_event(finish="stop", usage={"total_tokens": 99})]
    expected = RuntimeError
    if failure == "incomplete":
        events.pop()
        expected = IncompleteStreamError
    elif failure == "provider":
        events[-1] = {"error": {"message": "provider failed"}}
        expected = ResponseFailedError
    elif failure in ("semantic", "hook"):
        events.insert(0, chat_event(reasoning="fixture reasoning"))
        expected = SemanticLossError if failure == "semantic" else SemanticLossHookException
    elif failure == "arguments":
        events = [
            chat_event(
                calls=[
                    {
                        "index": 0,
                        "id": "pending",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":'},
                    }
                ]
            ),
            chat_event(finish="tool_calls"),
        ]
        expected = MessageValidationError
    elif failure == "cancel":
        expected = asyncio.CancelledError
    bad = FakeClient(
        events,
        failure=expected("execution failed") if failure in ("transport", "cancel") else None,
    )
    pending = iter([good, bad])

    def factory(**kwargs):
        client = next(pending)
        if client is bad and failure == "client":
            raise RuntimeError("client creation failed")
        return client

    async def fail_request(**kwargs):
        raise RuntimeError("request creation failed")

    close_client = bad.close

    async def fail_cleanup():
        await close_client()
        raise RuntimeError("client cleanup failed")

    def fail_hook(*args):
        raise LookupError("output hook failed")

    if failure == "request":
        monkeypatch.setattr(bad.chat.completions, "create", fail_request)
    elif failure == "cleanup":
        monkeypatch.setattr(bad, "close", fail_cleanup)
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", factory)
    llm = make_llm("openai_chat", "anthropic")
    if failure == "hook":
        llm.set_semantic_loss_policy(
            semantic_loss_protocol="hook", output_semantic_loss_hook=fail_hook
        )
    first = await llm.generate(messages=[{"role": "user", "content": "first"}], stream=True)
    async with first:
        async for _ in first:
            pass
    assert llm.get_last_usage() == Usage(total=7)

    with pytest.raises(expected):
        result = await llm.generate(
            messages=[{"role": "user", "content": "second"}], stream=streaming
        )
        if streaming:
            async with result:
                async for _ in result:
                    pass
    assert llm.get_last_usage() is None
    if streaming:
        if failure == "cancel":
            assert result.result == {
                "role": "assistant",
                "content": [{"type": "text", "text": "partial"}],
            }
        else:
            assert result.result is None


@pytest.mark.parametrize("policy", ["raise", "ignore", "hook"])
async def test_stream_error_partial_message_uses_output_profile(monkeypatch, policy):
    error = ResponseFailedError("provider failed")
    client = FakeClient(
        [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "pending", "name": "f", "input": {}},
            },
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "thinking",
                    "thinking": "unsupported reasoning",
                    "signature": "offline",
                },
            },
        ],
        failure=error,
    )
    monkeypatch.setattr("my_llm.codec.anthropic.transport.AsyncAnthropic", lambda **_: client)
    provider, model = profiles("anthropic")
    model.reasoning_enable = parameter("reasoning_enable", protocol="anthropic", supports=False)
    model.__post_init__()
    observed = []

    def hook(draft, losses, context):
        assert context.stage == "result"
        assert not draft.content
        assert list(losses)
        draft.content.append(TextContent("repaired"))
        observed.append(draft)

    llm = MyLLM(
        provider=provider,
        model=model,
        stdio_protocol="middleware",
        semantic_loss_protocol=policy,
        output_semantic_loss_hook=hook,
    )
    stream = await llm.generate(messages=[UserMessage("user", [TextContent("hi")])], stream=True)
    with pytest.raises(ResponseFailedError) as caught:
        async with stream:
            async for _ in stream:
                pass
    assert caught.value is error
    if policy == "raise":
        assert error.partial_message is None
        assert any("SemanticLossError" in note for note in error.__notes__)
    elif policy == "ignore":
        assert not error.partial_message.content
    else:
        assert error.partial_message is observed[0]
        assert error.partial_message.content == [TextContent("repaired")]
    assert stream.result is None
    assert llm.get_last_usage() is None
    assert client.closed and client.upstream.closed
