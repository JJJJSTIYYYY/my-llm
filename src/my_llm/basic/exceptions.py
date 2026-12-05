"""Errors from configuration, protocol conversion and streamed responses.

Official SDK transport and HTTP errors retain their original types.
"""

from copy import deepcopy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from my_llm.basic.semantic_loss import SemanticLossContext, SemanticLossGroup


class MyLLMError(Exception):
    """Base error raised by my-llm."""


class ConfigurationError(MyLLMError, ValueError):
    """A profile or request parameter is invalid."""


class UnsupportedProviderError(ConfigurationError):
    """The selected protocol or provider cannot be invoked."""


class MessageValidationError(ConfigurationError):
    """A message/tool is invalid or cannot be converted to the selected API."""


class SemanticLossError(MyLLMError):
    """Supported values cannot be expressed; draft is complete and mutable."""

    def __init__(
        self,
        draft: object,
        losses: "SemanticLossGroup",
        context: "SemanticLossContext | None" = None,
    ) -> None:
        super().__init__("; ".join(f"{item.origin_path}: {item.reason}" for item in losses.items))
        self.draft = draft
        self.losses = losses
        self.context = context


class SemanticLossHookException(MyLLMError):
    """An application semantic-loss hook failed during invocation or execution.

    The adaptor wraps every exception from an application hook, including
    cancellation while awaiting an input hook, and preserves the original as
    ``__cause__``. This separates application failures from protocol conversion
    errors and prevents hook-raised ValueError from triggering JSON retries.
    The built-in ``raise`` policy still raises SemanticLossError directly.

    Attributes:
        draft: The same mutable translated draft supplied to the failed hook.
            Changes made before failure remain visible; no rollback or copy occurs.
        losses: The semantic losses supplied to the hook.
        context: The conversion context supplied to the hook, or None.
        __cause__: The original hook exception when raised by the adaptor. This
            may be a BaseException such as asyncio.CancelledError, not only Exception.
    """

    def __init__(
        self,
        draft: object,
        losses: "SemanticLossGroup",
        context: "SemanticLossContext | None" = None,
    ) -> None:
        """Retain a failed hook's inputs without copying or revalidating them.

        Args:
            draft: The complete translated draft passed to the application hook.
            losses: The collected semantic losses that triggered the hook.
            context: Source/target protocol, direction and conversion stage when known.

        The adaptor chains the original failure with ``raise ... from error``.
        Constructing this exception directly does not populate ``__cause__``.
        """
        super().__init__("semantic-loss hook failed")
        self.draft = draft
        self.losses = losses
        self.context = context


class StreamError(MyLLMError):
    """A response failed in streaming or collected-message mode.

    Attributes:
        details: Native error/status payload when available, otherwise None.
        partial_message: Standard message/items containing output received before the
            failure, when available. It is not a completed successful result.
    """

    def __init__(self, message: str, *, details: Any = None, partial_message: Any = None) -> None:
        """Create a response error with optional native details and partial output.

        Args:
            message: Human-readable description.
            details: Native error/status payload, or None.
            partial_message: Incomplete output in the input/output protocol, or None.
                It must not be treated as a successful result.
        """
        super().__init__(message)
        self.details = details
        self.partial_message = partial_message


class IncompleteStreamError(StreamError):
    """The stream ended without a complete, valid result."""


class ResponseFailedError(StreamError):
    """A provider failure/error event was received."""


class ResponseIncompleteError(IncompleteStreamError):
    """The provider reported an incomplete response or unfinished tool calls.

    Responses incomplete events raise immediately. Chat and Anthropic retain
    native truncation/filtering details and raise at EOF when tool calls are
    present, before parsing or publishing their arguments. Text-only termination
    retains its finish reason and can still be converted as partial content.
    details contains the native incomplete/finish/stop payload when available.
    """


class JSONGenerationError(MyLLMError, ValueError):
    """JSON generation exhausted its budget; failures contains every failed attempt.

    Each record contains a one-based attempt, stage and errors list. Schema errors
    include instance/schema JSON Pointers, validator and message. Combined-schema
    branch errors are included individually. Records contain diagnostic messages,
    which may include model-generated values; callers own logging and redaction.
    """

    def __init__(self, failures: list[dict[str, Any]]) -> None:
        self.failures = deepcopy(failures)
        super().__init__(
            f"JSON generation failed after {len(failures)} attempt(s): "
            + "; ".join(
                f"attempt {failure['attempt']} [{failure['stage']}] "
                f"{issue.get('instance_path') or '<root>'}: {issue['message']}"
                for failure in failures
                for issue in failure["errors"]
            )
        )
