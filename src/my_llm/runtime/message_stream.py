"""Lifecycle wrapper for standard-protocol asynchronous response events."""

from __future__ import annotations

import asyncio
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
            None until successful exhaustion or cleanup after early close or cancellation.
            Calling close alone does not publish a result. Early close and cancellation
            preserve accumulated content and omit all tool calls.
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
        self._iterating = False
        self._cleanup_started = False
        self._close_future: asyncio.Future[BaseException | None] = (
            asyncio.get_running_loop().create_future()
        )
        self._cleanup_task: asyncio.Task[None] | None = None

    @property
    def result(self) -> Any:
        """Return the final result after applying the output semantic-loss policy.

        Successful exhaustion publishes the complete result after resource cleanup.
        The result includes any changes made by the output semantic-loss hook and
        uses the selected output protocol and representation. After early close or
        cancellation cleanup, it contains accumulated content with all tool calls
        omitted, including calls already emitted as events. It is None during iteration,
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
        A partial-result conversion or hook error replaces the cancellation. Check
        the close flag before and after reading so no event is returned after close.
        A pending read may finish before cleanup runs; close does not interrupt it.
        """
        if self._iterating:
            raise RuntimeError("MessageStream is already being consumed")
        self._iterating = True
        try:
            if not self._state.close_requested:
                event = await anext(self._iterator)
                if not self._state.close_requested:
                    return event
            raise StopAsyncIteration
        # Exhaustion and cancellation must release resources as well as errors.
        except BaseException as exc:
            self.close()
            await self._finish(
                None if isinstance(exc, (StopAsyncIteration, asyncio.CancelledError)) else exc
            )
            error = await asyncio.shield(self._close_future)
            if error is not None:
                raise error
            raise
        finally:
            self._iterating = False

    def close(self) -> None:
        """Request that iteration stop, without waiting for resource cleanup.

        Set a flag synchronously and return None. Safe before iteration, on repeated
        calls, in the consumer body and from another task on the same event loop.
        No subsequent iteration returns an event, including a read already in flight.
        Events already returned remain with the consumer; its body keeps running.

        This method does not interrupt network I/O, close the response or SDK client,
        or publish result. Cleanup runs when iteration next checks the flag or the
        asynchronous context exits. Use async with when stopping consumption early.
        Pending I/O can delay cleanup. Cleanup and result-conversion errors propagate
        from iteration or context exit, rather than from this method.

        After cleanup, early-close results contain accumulated content and omit all
        tool calls. Closing after successful exhaustion preserves the completed
        result, tool calls and usage. An unstarted stream creates no SDK client and
        keeps result None. The MyLLM instance remains available for other calls.
        """
        self._state.close_requested = True

    async def aclose(self, time_out: float | None = None) -> None:
        """Request close and wait for resources and result processing to finish.

        Args:
            time_out: Maximum seconds to wait, or None to wait without a deadline.

        Return None after the response and SDK client have closed and result is
        available. An unstarted stream keeps result None. An idle generator is
        closed here; an active read finishes cooperatively without being cancelled.
        Safe in the consumer body, from another task, and on repeated calls.

        Raises:
            TimeoutError: Cleanup did not complete within time_out. The close flag
                remains set; cleanup and other waiters are not cancelled.
            CancelledError: The caller was cancelled; cleanup and other waiters
                are not cancelled.

        Generation, cleanup and result-conversion errors propagate with their
        original types; result may be None.
        """
        self.close()
        if not self._iterating and not self._cleanup_started and self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._finish())
        error = await asyncio.wait_for(asyncio.shield(self._close_future), timeout=time_out)
        if error is not None:
            raise error

    async def _finish(self, error: BaseException | None = None) -> None:
        """Close the idle generator once and publish its partial result if started."""
        if not self._cleanup_started:
            self._cleanup_started = True
            try:
                await self._iterator.aclose()
            except BaseException as exc:
                error = exc
            self._close_future.set_result(error)

    async def __aenter__(self) -> MessageStream:
        """Return this stream for managed asynchronous consumption."""
        return self

    async def __aexit__(self, *exc: Any) -> None:
        """Close the stream when leaving its asynchronous context.

        Exit follows the early-close path even if the consumer body raises or is
        cancelled. A partial-result conversion or hook error replaces that active
        consumer exception; otherwise the original exception continues propagating.
        If another task is reading, it performs cleanup when the pending read ends.
        """
        self.close()
        if not self._iterating:
            await self._finish()
            error = await asyncio.shield(self._close_future)
            if error is not None:
                raise error
