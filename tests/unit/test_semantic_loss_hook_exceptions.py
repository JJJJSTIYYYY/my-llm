"""Application hook failures have one public type and retain their original cause."""

import asyncio

import pytest

from my_llm import (
    ConfigurationError,
    MyCodec,
    SemanticLossError,
    SemanticLossGroup,
    SemanticLossHookException,
)
from tests.helpers.json_output import make_llm


def named_history():
    return [{"role": "user", "name": "alice", "content": "question"}]


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize(
    "failure_type",
    [
        ValueError,
        LookupError,
        ConfigurationError,
        asyncio.CancelledError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_sync_hook_failures_retain_cause_and_mutated_draft(direction, failure_type):
    failure = failure_type("application hook failed")
    observed = []

    def hook(draft, losses, context):
        draft["messages"][0]["content"].append({"type": "text", "text": "hook edit"})
        observed.append((draft, losses, context))
        raise failure

    codec = MyCodec("hook", **{f"{direction}_semantic_loss_hook": hook})
    with pytest.raises(SemanticLossHookException) as caught:
        codec.convert(
            named_history(),
            input_format="openai_chat",
            target_format="anthropic",
            origin_source=direction,
        )
    wrapped = caught.value
    assert wrapped.__cause__ is failure
    assert not isinstance(wrapped, ValueError)
    assert wrapped.draft is observed[0][0]
    assert wrapped.losses is observed[0][1]
    assert wrapped.context is observed[0][2]
    assert wrapped.context.origin_source == direction
    assert wrapped.draft["messages"][0]["content"][-1]["text"] == "hook edit"


@pytest.mark.parametrize(
    "failure_type",
    [
        ValueError,
        LookupError,
        ConfigurationError,
        asyncio.CancelledError,
        KeyboardInterrupt,
        SystemExit,
    ],
)
async def test_awaited_input_hook_failures_retain_original_cause(failure_type):
    failure = failure_type("awaited hook failed")
    observed = []

    async def hook(draft, losses, context):
        await asyncio.sleep(0)
        observed.append((draft, losses, context))
        raise failure

    llm = make_llm("anthropic", "openai_chat")
    llm.set_semantic_loss_policy(semantic_loss_protocol="hook", input_semantic_loss_hook=hook)
    with pytest.raises(SemanticLossHookException) as caught:
        await llm.generate(messages=named_history(), max_tokens=128)
    assert caught.value.__cause__ is failure
    assert caught.value.draft is observed[0][0]
    assert caught.value.losses is observed[0][1]
    assert caught.value.context is observed[0][2]
    assert caught.value.context.stage == "request"


async def test_task_cancellation_while_awaiting_input_hook_is_wrapped():
    started = asyncio.Event()

    async def hook(draft, losses, context):
        started.set()
        await asyncio.Future()

    llm = make_llm("anthropic", "openai_chat")
    llm.set_semantic_loss_policy(semantic_loss_protocol="hook", input_semantic_loss_hook=hook)
    task = asyncio.create_task(llm.generate(messages=named_history(), max_tokens=128))
    async with asyncio.timeout(5):
        await started.wait()
    task.cancel()
    with pytest.raises(SemanticLossHookException) as caught:
        await task
    assert isinstance(caught.value.__cause__, asyncio.CancelledError)


def test_semantic_loss_raised_by_an_application_hook_is_wrapped():
    failure = SemanticLossError({}, SemanticLossGroup())

    def hook(*args):
        raise failure

    with pytest.raises(SemanticLossHookException) as caught:
        MyCodec("hook", input_semantic_loss_hook=hook).convert(
            named_history(), input_format="openai_chat", target_format="anthropic"
        )
    assert caught.value.__cause__ is failure


@pytest.mark.parametrize("policy", ["raise", "ignore"])
def test_builtin_policy_does_not_call_or_wrap_application_hooks(policy):
    def hook(*args):
        pytest.fail("application hook ran under a built-in policy")

    codec = MyCodec(policy, input_semantic_loss_hook=hook)
    if policy == "raise":
        with pytest.raises(SemanticLossError) as caught:
            codec.convert(named_history(), input_format="openai_chat", target_format="anthropic")
        assert type(caught.value) is SemanticLossError
    else:
        codec.convert(named_history(), input_format="openai_chat", target_format="anthropic")


def test_async_hook_on_sync_conversion_remains_a_configuration_error():
    async def hook(*args):
        return None

    with pytest.raises(ConfigurationError, match="asynchronous request prepare"):
        MyCodec("hook", input_semantic_loss_hook=hook).convert(
            named_history(), input_format="openai_chat", target_format="anthropic"
        )
