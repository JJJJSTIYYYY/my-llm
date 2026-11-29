"""Request-local loss collection and instance-owned, directional policies."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from inspect import isawaitable, iscoroutine
from typing import TYPE_CHECKING, Literal

from my_llm.basic.exceptions import (
    ConfigurationError,
    SemanticLossError,
    SemanticLossHookException,
)

if TYPE_CHECKING:
    from my_llm.cache.message_cache import MessageCacheBatch
    from my_llm.profile.resolution import ResolvedProfile

type LossDirection = Literal["input", "output"]
type LossPolicy = Literal["raise", "ignore", "hook"]


@dataclass(slots=True)
class SemanticLossTarget:
    """A native message field and its canonical source, available to request hooks."""

    field: str
    source_value: object
    message_index: int | None = None


@dataclass(slots=True)
class SemanticLossItem:
    origin_value: object
    origin_path: str
    reason: str = "target cannot express a supported value"
    target: SemanticLossTarget | None = field(default=None, repr=False, compare=False)


@dataclass(slots=True)
class SemanticLossGroup:
    items: list[SemanticLossItem] = field(default_factory=list)
    origin_source: LossDirection = "input"

    def __iter__(self):
        """Iterate collected losses in their reporting order."""
        return iter(self.items)

    def __len__(self):
        """Count collected semantic losses."""
        return len(self.items)


@dataclass(frozen=True, slots=True)
class SemanticLossContext:
    """Conversion identity with optional request profile and explicit cache repair."""

    source_protocol: str | None
    target_protocol: str
    origin_source: LossDirection = "input"
    stage: str = "decoder"
    profile: ResolvedProfile | None = field(default=None, repr=False, compare=False)
    message_cache: MessageCacheBatch | None = field(default=None, repr=False, compare=False)


type SemanticLossHook = Callable[[object, SemanticLossGroup, SemanticLossContext], object]


class Originated(dict):
    """Private parsing projection with provenance outside its payload keys."""

    __slots__ = ("origin_path", "origin_value")

    def __init__(self, value: dict, path: str, origin_value: object):
        """Attach a source path and original value outside the projected dictionary keys."""
        super().__init__(value)
        self.origin_path = path
        self.origin_value = getattr(origin_value, "origin_value", origin_value)

    def __deepcopy__(self, memo):
        """Capture projected payloads while retaining original provenance references."""
        from my_llm.utils.data import capture

        result = Originated({}, self.origin_path, self.origin_value)
        memo[id(self)] = result
        for key, value in self.items():
            result[key] = capture(value, memo)
        return result


def originated(value: dict, path: str, origin_value: object = None) -> dict:
    """Wrap a projection with source provenance, using the projection itself when unspecified."""
    return Originated(value, path, value if origin_value is None else origin_value)


@dataclass(slots=True)
class _LossCollection:
    context: SemanticLossContext
    items: dict[tuple[str, str], SemanticLossItem] = field(default_factory=dict)

    def complete(self, draft: object) -> object:
        """Return the finished draft or raise all deduplicated losses with that draft."""
        if self.items:
            raise SemanticLossError(
                draft,
                SemanticLossGroup(list(self.items.values()), self.context.origin_source),
                self.context,
            )
        return draft


_collection: ContextVar[_LossCollection | None] = ContextVar("my_llm_semantic_loss", default=None)
_target: ContextVar[SemanticLossTarget | None] = ContextVar(
    "my_llm_semantic_loss_target", default=None
)


@contextmanager
def loss_target(target: SemanticLossTarget):
    """Associate losses in one content conversion with its eventual native field."""
    token = _target.set(target)
    try:
        yield
    finally:
        _target.reset(token)


def offset_loss_targets(offset: int) -> None:
    """Account for cached native history prepended to the translated input batch."""
    collection = _collection.get()
    if collection is None or not offset:
        return
    seen = set()
    for item in collection.items.values():
        target = item.target
        if target is not None and target.message_index is not None and id(target) not in seen:
            target.message_index += offset
            seen.add(id(target))


@contextmanager
def collect_losses(context: SemanticLossContext):
    """Nested decoder calls join the same collection; tasks remain independent."""
    existing = _collection.get()
    if existing is not None:
        yield existing, False
        return
    collection = _LossCollection(context)
    token = _collection.set(collection)
    try:
        yield collection, True
    finally:
        _collection.reset(token)


def report_loss(value: object, reason: str, *, path: str | None = None) -> None:
    """Record one loss and let native decoding continue to its complete draft."""
    item = SemanticLossItem(
        getattr(value, "origin_value", value),
        path or getattr(value, "origin_path", "$"),
        reason,
        _target.get(),
    )
    collection = _collection.get()
    collection.items.setdefault((item.origin_path, item.reason), item)


def _raise(draft, losses, context):
    """Implement the raising policy with the complete draft and loss context."""
    raise SemanticLossError(draft, losses, context)


def _ignore(draft, losses, context):
    """Leave the translated draft unchanged when semantic losses are ignored."""
    return None


class BaseSemanticLossAdaptor:
    """Instance-owned policies with synchronous hooks or awaited request hooks."""

    def __init__(
        self,
        semantic_loss_protocol: LossPolicy = "raise",
        input_semantic_loss_hook: SemanticLossHook | None = None,
        output_semantic_loss_hook: SemanticLossHook | None = None,
    ):
        """Validate the policy and select separate synchronous input/output handlers."""
        if semantic_loss_protocol not in ("raise", "ignore", "hook"):
            raise ConfigurationError("semantic_loss_protocol must be raise, ignore or hook")
        for hook in (input_semantic_loss_hook, output_semantic_loss_hook):
            if hook is not None and not callable(hook):
                raise ConfigurationError("semantic loss hooks must be callable")
        self.semantic_loss_protocol = semantic_loss_protocol
        if semantic_loss_protocol == "hook":
            self.input_semantic_loss_hook = (
                _ignore if input_semantic_loss_hook is None else input_semantic_loss_hook
            )
            self.output_semantic_loss_hook = (
                _ignore if output_semantic_loss_hook is None else output_semantic_loss_hook
            )
        else:
            self.input_semantic_loss_hook = self.output_semantic_loss_hook = (
                _raise if semantic_loss_protocol == "raise" else _ignore
            )

    def handle(self, error: SemanticLossError) -> object:
        """Apply the directional loss policy and return the same translated draft.

        Select the input or output hook from the loss group, passing the complete
        draft, collected losses and translation context. Hooks may mutate the draft
        in place; their return values are ignored. Application hook failures,
        including BaseException subclasses, become SemanticLossHookException with
        their original cause. The raising policy propagates SemanticLossError.
        An awaitable returned here is rejected with ConfigurationError rather than
        wrapped, because asynchronous hooks require the request preparation path.
        """
        result = self._invoke(error)
        if isawaitable(result):
            if iscoroutine(result):
                result.close()
            raise ConfigurationError("async hooks require the asynchronous request prepare path")
        return error.draft

    async def handle_async(self, error: SemanticLossError) -> object:
        """Apply a request policy and await an application hook when necessary.

        The hook receives the complete mutable draft, losses and context. Its
        return value is ignored. Invocation and awaited execution failures become
        SemanticLossHookException, retaining the original failure in __cause__.
        This includes cancellation while waiting for an asynchronous input hook.
        The built-in raising policy remains an unwrapped SemanticLossError.
        """
        result = self._invoke(error)
        if isawaitable(result):
            try:
                await result
            except BaseException as exc:
                raise SemanticLossHookException(error.draft, error.losses, error.context) from exc
        return error.draft

    def _invoke(self, error: SemanticLossError) -> object:
        """Select the directional policy and invoke it once."""
        hook = (
            self.input_semantic_loss_hook
            if error.losses.origin_source == "input"
            else self.output_semantic_loss_hook
        )
        if self.semantic_loss_protocol != "hook":
            return hook(error.draft, error.losses, error.context)
        try:
            return hook(error.draft, error.losses, error.context)
        except BaseException as exc:
            raise SemanticLossHookException(error.draft, error.losses, error.context) from exc
