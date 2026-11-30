"""Lifecycle wrapper for standard-protocol asynchronous response events."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from my_llm.middleware.stream import MessageEvent
from my_llm.runtime.state import StreamState


class MessageStream(AsyncIterator[dict[str, Any] | MessageEvent]):
    """A closable iterator of native event dictionaries or middleware MessageEvents.

    Obtain streams from ``await llm.generate(..., stream=True)``. Text and visible
    reasoning arrive incrementally; tool calls are exposed with complete arguments.
    Use ``async with stream`` so early exit, errors and cancellation release the
    response. Iteration is single-use; do not consume the same stream concurrently.

    Attributes:
        result: The completed or partial native message, or Responses output items.
            SDK message input selects SDK objects; dictionary-only input selects dictionaries.
            Middleware I/O returns AssistantMessage. Stream events keep their format.
            None until successful exhaustion, early close or cancellation after
            iteration starts. Early close and cancellation preserve accumulated
            content and omit all tool calls.
            Save this result as conversation history.
            A successfully completed middleware result carries request-owned usage;
            early-close/cancellation results have usage=None. Native results keep
            their protocol-specific representation.
    """

    def __init__(
        self, iterator: AsyncGenerator[dict[str, Any] | MessageEvent, None], state: StreamState
    ) -> None:
        """Bind a response generator and its state without starting network I/O."""
        self._iterator = iterator
        self._state = state
        self._closed = False

    @property
    def result(self) -> Any:
        """Return the final result after applying the output semantic-loss policy.

        Successful exhaustion publishes the complete result after resource cleanup.
        The result includes any changes made by the output semantic-loss hook and
        uses the selected output protocol and representation. After early close or
        cancellation, it contains accumulated content with all tool calls omitted,
        including calls already emitted as events. It is None during iteration,
        after closing an unstarted stream, or after other iteration failures.
        Cancellation propagates after saving the partial result. Output conversion
        or hook errors replace cancellation or the consumer's active exception and
        leave the result None.

        Repeated reads return the same request-owned object, preserving caller edits.
        """
        return self._state.result

    def __aiter__(self) -> MessageStream:
        """Return this single-use asynchronous iterator."""
        return self

    async def __anext__(self) -> dict[str, Any] | MessageEvent:
        """Yield the next event; close on exhaustion, errors or cancellation.

        Cancellation saves the same partial result as early close before propagating.
        A partial-result conversion or hook error replaces the cancellation.
        """
        if self._closed:
            raise StopAsyncIteration
        try:
            return await anext(self._iterator)
        # Exhaustion and cancellation must release resources as well as errors.
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        """Close the response and its SDK client once.

        Safe before iteration and on repeated calls. After iteration starts, closing
        early saves accumulated content in result and drops all tool calls, including
        calls already emitted as events. Closing after successful exhaustion keeps
        the completed result, its tool calls and usage.

        Partial-result conversion and semantic-loss handling run after resource cleanup;
        their errors propagate and leave result None, replacing any active consumer
        exception. Closing an unstarted stream leaves result None. A reusable MyLLM
        instance remains available for other calls.
        """
        if not self._closed:
            self._closed = True
            await self._iterator.aclose()

    async def __aenter__(self) -> MessageStream:
        """Return this stream for managed asynchronous consumption."""
        return self

    async def __aexit__(self, *exc: Any) -> None:
        """Close the stream when leaving its asynchronous context.

        Exit follows the early-close path even if the consumer body raises or is
        cancelled. A partial-result conversion or hook error replaces that active
        consumer exception; otherwise the original exception continues propagating.
        """
        await self.aclose()
