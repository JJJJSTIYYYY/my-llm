"""Explicit close publishes owned partial results after cleanup and output policy."""

import asyncio

import pytest
from anthropic.types import Message, TextBlock

from my_llm import (
    Attribute,
    Config,
    ModelProfile,
    MyLLM,
    ProviderProfile,
    SemanticLossError,
    SemanticLossHookException,
    TextContent,
    ToolCall,
    UserMessage,
)
from my_llm.middleware.stream import Usage
from tests.helpers.json_output import assistant_content, make_llm
from tests.helpers.profiles import parameter
from tests.helpers.protocols import PROTOCOLS, chat_event, stream_events
from tests.helpers.transport import FakeClient, FakeStream


@pytest.fixture
def paused_upstream(monkeypatch):
    waiting = asyncio.Event()

    class PausedStream(FakeStream):
        delivered = False

        def __init__(self, events, *, failure=None):
            super().__init__(events, failure=failure)
            self.resume = asyncio.Event()

        async def __anext__(self):
            if self.delivered:
                waiting.set()
                await self.resume.wait()
            self.delivered = True
            return await super().__anext__()

    monkeypatch.setattr("tests.helpers.transport.FakeStream", PausedStream)
    return waiting


@pytest.mark.parametrize("arguments", ['{"city":', '{"city":"上海"}'])
async def test_early_close_discards_unconfirmed_calls_without_parsing_them(monkeypatch, arguments):
    event = chat_event(
        content="partial",
        calls=[
            {
                "index": 0,
                "id": "pending",
                "type": "function",
                "function": {"name": "weather", "arguments": arguments},
            }
        ],
    )
    client = FakeClient([event, chat_event(content="unread"), chat_event(finish="tool_calls")])
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", lambda **_: client)
    llm = MyLLM(
        provider=ProviderProfile(protocol=Config(default_value="openai_chat")),
        model=ModelProfile(
            model=Attribute(default_value="demo"),
            supports_function_calling=Config(default_value=True),
        ),
        stdio_protocol="openai_chat",
    )
    stream = await llm.generate(messages=[{"role": "user", "content": "hi"}], stream=True)
    async with stream:
        async for event in stream:
            if event["choices"][0]["delta"].get("content"):
                break
    assert stream.result == {"role": "assistant", "content": "partial"}
    stream.result["content"] = "edited"
    stream.close()
    assert stream.result["content"] == "edited"
    assert client.close_count == 1 and client.upstream.closed


@pytest.mark.parametrize("policy", ["raise", "ignore", "hook", "hook_error"])
@pytest.mark.parametrize("objects", [False, True])
async def test_partial_result_applies_output_policy_after_cleanup(monkeypatch, policy, objects):
    event = chat_event(content="partial")
    # Opaque feedback accumulates privately without producing a visible reasoning event.
    event["choices"][0]["delta"]["feedback"] = "fixture-feedback"
    client = FakeClient([event, chat_event(content="unread"), chat_event(finish="stop")])
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", lambda **_: client)
    observed = []

    def hook(draft, losses, context):
        assert client.closed and client.upstream.closed
        assert context.stage == "result"
        assert context.origin_source == losses.origin_source == "output"
        observed.append(draft)
        if policy == "hook_error":
            raise LookupError("output hook failed")
        draft["content"].append({"type": "text", "text": "repaired"})

    llm = MyLLM(
        provider=ProviderProfile(
            protocol=Config(default_value="openai_chat"),
            feedback_reasoning_item=parameter(
                "feedback_reasoning_item", path="$.choices[0].delta.feedback"
            ),
        ),
        model=ModelProfile(model=Attribute(default_value="demo")),
        stdio_protocol="anthropic",
        semantic_loss_protocol="hook" if policy == "hook_error" else policy,
        output_semantic_loss_hook=hook,
    )
    history = (
        [Message.model_construct(role="assistant", content=[TextBlock(type="text", text="hi")])]
        if objects
        else [{"role": "user", "content": "hi"}]
    )
    stream = await llm.generate(messages=history, stream=True)
    async for event in stream:
        if event.get("delta", {}).get("text"):
            break
    assert stream.result is None
    stream.close()
    assert stream.result is None and not client.closed
    if policy in ("raise", "hook_error"):
        error = SemanticLossError if policy == "raise" else SemanticLossHookException
        with pytest.raises(error) as caught:
            async with stream:
                pass
        if policy == "hook_error":
            assert isinstance(caught.value.__cause__, LookupError)
        assert stream.result is None
    else:
        async with stream:
            pass
        if objects:
            assert isinstance(stream.result, Message)
            text = [block.text for block in stream.result.content]
        else:
            text = [block["text"] for block in stream.result["content"]]
        assert text == (["partial", "repaired"] if policy == "hook" else ["partial"])
        if policy == "hook" and not objects:
            assert stream.result is observed[0]
    stream.close()
    assert len(observed) == int(policy in ("hook", "hook_error"))
    assert client.close_count == 1 and client.upstream.closed
    assert llm.get_last_usage() is None


async def test_close_during_final_tool_events_calls_result_hook_once(monkeypatch):
    client = FakeClient(
        [chat_event(reasoning="fixture reasoning"), *stream_events("openai_chat", tool=True)]
    )
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", lambda **_: client)
    observed = []

    def hook(draft, losses, context):
        if context.stage != "result":
            return
        assert client.closed and client.upstream.closed
        assert not any(block["type"] == "tool_use" for block in draft["content"])
        draft["content"].append({"type": "text", "text": "repaired"})
        observed.append(draft)

    llm = make_llm("openai_chat", "anthropic")
    llm.set_semantic_loss_policy(semantic_loss_protocol="hook", output_semantic_loss_hook=hook)
    stream = await llm.generate(messages=[{"role": "user", "content": "hi"}], stream=True)
    async with stream:
        async for event in stream:
            if event.get("content_block", {}).get("type") == "tool_use":
                break
        else:
            pytest.fail("stream did not produce a tool event")
    assert len(observed) == 1
    assert stream.result is observed[0]
    assert stream.result["content"][-1] == {"type": "text", "text": "repaired"}
    stream.close()
    assert len(observed) == 1


@pytest.mark.parametrize("stdio", [*PROTOCOLS, "middleware"])
@pytest.mark.parametrize("where", ["upstream", "consumer"])
async def test_cancellation_saves_partial_result_and_discards_tools(
    monkeypatch, paused_upstream, stdio, where
):
    client = FakeClient(
        [
            chat_event(
                content="partial",
                calls=[
                    {
                        "index": 0,
                        "id": "pending",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":'},
                    }
                ],
            )
        ]
    )
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", lambda **_: client)
    llm = make_llm("openai_chat", stdio)
    history = (
        [UserMessage("user", [TextContent("hi")])]
        if stdio == "middleware"
        else [{"role": "user", "content": "hi"}]
    )
    stream = await llm.generate(messages=history, stream=True)

    async def consume():
        async with stream:
            async for event in stream:
                if stdio == "middleware":
                    text = event.type == "delta" and event.field == "text"
                elif stdio == "openai_chat":
                    text = bool(event["choices"][0]["delta"].get("content"))
                elif stdio == "openai_responses":
                    text = event["type"] == "response.output_text.delta"
                else:
                    text = bool(event.get("delta", {}).get("text"))
                if where == "consumer" and text:
                    paused_upstream.set()
                    await asyncio.Future()

    task = asyncio.create_task(consume())
    async with asyncio.timeout(5):
        await paused_upstream.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert task.cancelled()
    content = assistant_content(stream.result, stdio)
    assert "".join(part.text for part in content if isinstance(part, TextContent)) == "partial"
    assert not any(isinstance(part, ToolCall) for part in content)
    saved = stream.result
    stream.close()
    assert stream.result is saved
    assert llm.get_last_usage() is None
    assert client.close_count == 1 and client.upstream.closed


@pytest.mark.parametrize("stdio", [*PROTOCOLS, "middleware"])
@pytest.mark.parametrize("ending", ["data", "eof"])
async def test_external_close_suppresses_in_flight_events_without_cancelling_consumer(
    monkeypatch, paused_upstream, stdio, ending
):
    client = FakeClient(
        [
            chat_event(
                content="partial",
                calls=[
                    {
                        "index": 0,
                        "id": "pending",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":'},
                    }
                ],
            ),
            chat_event(content="after close"),
        ]
    )
    if ending == "eof":
        client.events.pop()
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", lambda **_: client)
    llm = make_llm("openai_chat", stdio)
    history = (
        [UserMessage("user", [TextContent("hi")])]
        if stdio == "middleware"
        else [{"role": "user", "content": "hi"}]
    )
    stream = await llm.generate(messages=history, stream=True)
    received = []

    async def consume():
        async with stream:
            async for event in stream:
                received.append(event)
        assert client.closed and client.upstream.closed
        return "consumer continued"

    task = asyncio.create_task(consume())
    async with asyncio.timeout(5):
        await paused_upstream.wait()
        count = len(received)
        with pytest.raises(TimeoutError):
            await stream.aclose(time_out=0)
        assert not task.done() and not client.closed and stream.result is None
        client.upstream.resume.set()
        await stream.aclose(time_out=5)
        assert client.closed and stream.result is not None
        assert await task == "consumer continued"
    assert len(received) == count
    content = assistant_content(stream.result, stdio)
    assert "".join(part.text for part in content if isinstance(part, TextContent)) == "partial"
    assert not any(isinstance(part, ToolCall) for part in content)
    assert not task.cancelled()
    stream.close()
    assert client.close_count == 1


async def test_repeated_close_during_cleanup_does_not_restart_it(monkeypatch, paused_upstream):
    cleanup_started = asyncio.Event()
    cleanup_release = asyncio.Event()
    original_close = FakeStream.close

    async def close(self):
        cleanup_started.set()
        await cleanup_release.wait()
        await original_close(self)

    monkeypatch.setattr(FakeStream, "close", close)
    client = FakeClient([chat_event(content="partial"), chat_event(content="after close")])
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", lambda **_: client)
    stream = await make_llm("openai_chat", "openai_chat").generate(
        messages=[{"role": "user", "content": "hi"}], stream=True
    )

    async def consume():
        async with stream:
            async for _ in stream:
                pass

    consumer = asyncio.create_task(consume())
    async with asyncio.timeout(5):
        await paused_upstream.wait()
        stream.close()
        client.upstream.resume.set()
        await cleanup_started.wait()
        stream.close()
        assert not client.closed and not consumer.done()
        waiting = asyncio.Event()

        async def wait_closed():
            waiting.set()
            await stream.aclose()

        cancelled_waiter = asyncio.create_task(wait_closed())
        await waiting.wait()
        cancelled_waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_waiter
        cleanup_release.set()
        await asyncio.gather(stream.aclose(5), stream.aclose(5))
        await consumer
    assert client.closed and client.upstream.closed and client.close_count == 1
    assert stream.result == {"role": "assistant", "content": "partial"}


async def test_context_exit_defers_cleanup_until_active_read_returns(monkeypatch, paused_upstream):
    client = FakeClient([chat_event(content="partial"), chat_event(content="after close")])
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", lambda **_: client)
    stream = await make_llm("openai_chat", "openai_chat").generate(
        messages=[{"role": "user", "content": "hi"}], stream=True
    )
    received = []

    async def consume():
        async for event in stream:
            received.append(event)

    async with asyncio.timeout(5):
        async with stream:
            consumer = asyncio.create_task(consume())
            await paused_upstream.wait()
        count = len(received)
        assert not consumer.done() and not client.closed
        client.upstream.resume.set()
        await consumer
    assert len(received) == count
    assert client.closed and client.upstream.closed and client.close_count == 1


@pytest.mark.parametrize("policy", ["raise", "hook"])
@pytest.mark.parametrize("where", ["upstream", "consumer", "consumer_error", "external_close"])
async def test_partial_result_error_replaces_consumer_exception(
    monkeypatch, paused_upstream, policy, where
):
    event = chat_event(content="partial")
    event["choices"][0]["delta"]["feedback"] = "offline-feedback"
    client = FakeClient([event, chat_event(content="after close")])
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", lambda **_: client)

    def fail_hook(*args):
        raise LookupError("partial hook failed")

    llm = MyLLM(
        provider=ProviderProfile(
            protocol=Config(default_value="openai_chat"),
            feedback_reasoning_item=parameter(
                "feedback_reasoning_item", path="$.choices[0].delta.feedback"
            ),
        ),
        model=ModelProfile(model=Attribute(default_value="demo")),
        stdio_protocol="anthropic",
        semantic_loss_protocol=policy,
        output_semantic_loss_hook=fail_hook,
    )
    stream = await llm.generate(messages=[{"role": "user", "content": "hi"}], stream=True)

    async def consume():
        async with stream:
            async for output in stream:
                if where in ("consumer", "consumer_error") and output.get("delta", {}).get("text"):
                    paused_upstream.set()
                    if where == "consumer_error":
                        raise RuntimeError("consumer processing failed")
                    await asyncio.Future()

    task = asyncio.create_task(consume())
    expected = SemanticLossError if policy == "raise" else SemanticLossHookException
    async with asyncio.timeout(5):
        await paused_upstream.wait()
        if where == "external_close":
            with pytest.raises(TimeoutError):
                await stream.aclose(0)
            assert not client.closed and stream.result is None
            client.upstream.resume.set()
            with pytest.raises(expected):
                await stream.aclose(5)
        elif where != "consumer_error":
            task.cancel()
        with pytest.raises(expected) as caught:
            await task
    if policy == "hook":
        assert isinstance(caught.value.__cause__, LookupError)
    assert not task.cancelled()
    assert stream.result is None
    assert llm.get_last_usage() is None
    assert client.close_count == 1 and client.upstream.closed


@pytest.mark.parametrize("exit_mode", ["early", "failure", "cancel"])
async def test_interrupted_stream_does_not_clear_other_successful_usage(monkeypatch, exit_mode):
    pending_client = FakeClient(
        [
            chat_event(content="partial"),
            chat_event(finish="stop", usage={"total_tokens": 99}),
        ]
    )
    completed_client = FakeClient(
        [
            chat_event(content="completed"),
            chat_event(finish="stop", usage={"total_tokens": 7}),
        ]
    )
    clients = iter([pending_client, completed_client])
    monkeypatch.setattr("my_llm.codec.openai.chat.transport.AsyncOpenAI", lambda **_: next(clients))
    llm = make_llm("openai_chat", "openai_chat")
    pending = await llm.generate(messages=[{"role": "user", "content": "first"}], stream=True)
    await anext(pending)
    completed = await llm.generate(messages=[{"role": "user", "content": "second"}], stream=True)
    async with completed:
        async for _ in completed:
            pass
    assert llm.get_last_usage() == Usage(total=7)

    if exit_mode == "early":
        pending.close()
        with pytest.raises(StopAsyncIteration):
            await anext(pending)
    else:
        error = RuntimeError if exit_mode == "failure" else asyncio.CancelledError
        pending_client.upstream.failure = error("interrupted")
        with pytest.raises(error):
            async with pending:
                async for _ in pending:
                    pass
    assert llm.get_last_usage() == Usage(total=7)
    if exit_mode == "failure":
        assert pending.result is None
    else:
        assert pending.result == {"role": "assistant", "content": "partial"}
    assert pending_client.close_count == completed_client.close_count == 1
