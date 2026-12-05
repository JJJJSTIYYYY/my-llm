"""openai/chat: intermediate to native output."""

from collections.abc import Callable, Iterable
from dataclasses import replace
from itertools import chain
from typing import Any

from openai.resources.chat.completions import AsyncCompletions
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

import my_llm.codec.openai.chat.constants as constants
from my_llm.basic.exceptions import (
    ConfigurationError,
    MessageValidationError,
    ResponseFailedError,
)
from my_llm.basic.semantic_loss import SemanticLossTarget, loss_target, report_loss
from my_llm.cache.compiled_cache import _MISSING, _plan, parameter_types
from my_llm.codec.base.decoder import BaseDecoder
from my_llm.codec.openai.chat.decoding.content import (
    chat_call,
    foreign_block,
    pad_reasoning,
    render_content,
    tool_text,
)
from my_llm.codec.shared.capabilities import content_capability
from my_llm.codec.shared.conversion import (
    decode_functions,
    scalar_reasoning,
    select,
    select_present,
    source_protocol,
)
from my_llm.codec.shared.input import (
    InputPolicy,
    input_content,
    message_feedback,
)
from my_llm.codec.shared.options import PreparedOptions
from my_llm.codec.shared.stream import events
from my_llm.middleware.models import AssistantMessage, TextContent
from my_llm.middleware.usage import Usage
from my_llm.profile.resolution import ResolvedProfile, validate_max_tokens


class ChatCompletionsDecoder(BaseDecoder):
    """Translate recognized intermediate values into protocol dictionaries."""

    __slots__ = ()
    protocol = constants.PROTOCOL

    usage_modes = constants.USAGE_MODES

    tool_type = ChatCompletionToolParam
    message_type = ChatCompletionMessageParam
    message_path = constants.MESSAGE_PATH
    tool_path = constants.TOOL_PATH

    request_schema = parameter_types(AsyncCompletions.create)
    protected_request_fields = constants.REQUEST_ENVELOPE_FIELDS
    request_body_containers = constants.BODY_CONTAINERS

    def json_message(self, messages: list[AssistantMessage], **parameters: Any) -> dict:
        """Keep only final JSON text while retaining reasoning and business calls.

        Each borrowed message ends with validated JSON TextContent. Discard preceding
        text so Chat's scalar content contains only JSON. Shallow replacements preserve
        the source models; result() owns native rendering and final output data.
        """
        return self.result(
            [
                replace(
                    message,
                    content=[part for part in message.content if not isinstance(part, TextContent)]
                    + [message.content[-1]],
                )
                for message in messages
            ],
            **parameters,
        )

    def _filter_message(
        self,
        original: dict,
        policy: InputPolicy,
        *,
        path: str,
        decode: Callable,
        feedback: bool,
        **parameters: Any,
    ) -> dict | None:
        """Apply Chat capabilities and preserve its supported reasoning extension."""
        if original.get("role") in constants.TOOL_RESULT_ROLES and not policy.allows(
            original, "tool_result", path=path
        ):
            return None
        projected = original
        if isinstance(content := original.get("content"), list) and not policy.supported["image"]:
            retained = [
                block
                for offset, block in enumerate(content)
                if not isinstance(block, dict)
                or block.get("type") != "image_url"
                or policy.allows(block, "image", path=f"{path}.content[{offset}]")
            ]
            if len(retained) != len(content):
                projected = _plan(
                    self.message_type,
                    delegated_paths=constants.MESSAGE_DELEGATED_PATHS,
                ).decode(original, path)
                if projected is _MISSING:
                    return None
                projected["content"] = retained
        if not policy.supported["tool_use"]:
            for offset, call in enumerate(original.get("tool_calls") or []):
                policy.allows(call, "tool_use", path=f"{path}.tool_calls[{offset}]")
            if original.get("function_call") is not None:
                policy.allows(original["function_call"], "tool_use", path=f"{path}.function_call")
            if "tool_calls" in original or "function_call" in original:
                if projected is original:
                    projected = _plan(
                        self.message_type,
                        delegated_paths=constants.MESSAGE_DELEGATED_PATHS,
                    ).decode(original, path)
                    if projected is _MISSING:
                        return None
                projected.pop("tool_calls", None)
                projected.pop("function_call", None)
        value = decode(projected, path)
        if value is _MISSING:
            return None
        if original.get("name") is not None and not policy.allows(
            original["name"], "message_name", path=f"{path}.name"
        ):
            value.pop("name", None)
        if (
            value.get("role") == "assistant"
            and (reasoning := original.get("reasoning_content")) is not None
        ):
            if not isinstance(reasoning, str):
                raise MessageValidationError("reasoning_content must be a string")
            if policy.allows(
                reasoning,
                "thinking",
                feedback=policy.reasoning_feedback(
                    has_tool_calls=bool(value.get("tool_calls") or value.get("function_call"))
                ),
                path=f"{path}.reasoning_content",
            ):
                value["reasoning_content"] = reasoning
            else:
                value.pop("reasoning_content", None)
        pad_reasoning(
            value,
            feedback=policy.reasoning_feedback(has_tool_calls=True),
            has_tool_calls=bool(value.get("tool_calls") or value.get("function_call")),
        )
        return value

    def filter_tools(self, tools: list, profile: ResolvedProfile) -> list:
        """Filter native function tools and remove absent optional function fields."""
        result = super().filter_tools(tools, profile)
        for tool in result:
            function = tool.get("function", {})
            for field in constants.FUNCTION_DESCRIPTION_PARAMETERS_FIELDS:
                if field in function and function[field] is None:
                    function.pop(field)
        return result

    def validate_request(self, request: dict, profile: ResolvedProfile, **parameters: Any) -> dict:
        """Validate token/reasoning controls and record unsupported multiple-candidate requests."""
        for field in constants.TOKEN_LIMIT_FIELDS:
            if field in request:
                validate_max_tokens(request[field])
        effort = request.get("reasoning_effort")
        if effort is not None and not isinstance(effort, str):
            raise ConfigurationError("reasoning_effort must be a string")
        body = request.get("extra_body")
        if body is not None and body.get("n") not in (None, 1):
            report_loss(
                body["n"],
                "multiple generated candidates are not supported",
                path=constants.BODY_CANDIDATE_COUNT_PATH,
            )
            body["n"] = 1
        if request.get("n") not in (None, 1):
            report_loss(
                request["n"],
                "multiple generated candidates are not supported",
                path=constants.CANDIDATE_COUNT_PATH,
            )
            request["n"] = 1
        return request

    body_container = constants.BODY_CONTAINER
    body_overlay = constants.BODY_CONTAINER
    omit_empty_body = True

    def _unsupported_parameters(self, request: dict, profile: ResolvedProfile):
        """Keep native boolean enablement values sharing Chat's effort field.

        The configured enable default and native none value implement the
        supported switch even when independent effort selection is unsupported.
        """
        enable = profile.parameter("reasoning_enable", "input")
        for name, path, value in super()._unsupported_parameters(request, profile):
            if (
                name == "reasoning_effort"
                and enable is not None
                and enable.path in constants.REASONING_EFFORT_PATHS
                and path in constants.REASONING_EFFORT_PATHS
                and value in ("none", enable.default_value)
            ):
                continue
            yield name, path, value

    def _request_parameters(
        self, request: dict, profile: ResolvedProfile, options: PreparedOptions
    ) -> dict:
        """Apply native reasoning disabling and requested Chat streaming-usage options."""
        enable = profile.parameter("reasoning_enable", "input")
        if (
            options.reasoning is False
            and options.effort is None
            and profile.parameter("reasoning_effort", "input") is None
            and enable is not None
            and enable.path in constants.REASONING_EFFORT_PATHS
        ):
            request["reasoning_effort"] = "none"
            body = request.get(constants.BODY_CONTAINER, {})
            if "reasoning_effort" in body:
                body["reasoning_effort"] = "none"
        if profile.get("usage_mode", "none") == "stream_options":
            request["stream_options"] = {"include_usage": True}
            body = request.get("extra_body", {})
            if "stream_options" in body:
                # The SDK overlays extra_body after serializing root parameters.
                stream_options = body["stream_options"]
                body["stream_options"] = {
                    **(stream_options if isinstance(stream_options, dict) else {}),
                    "include_usage": True,
                }
        return request

    def assemble_request(
        self,
        messages: list,
        tools: list | None,
        profile: ResolvedProfile,
        *,
        request: dict,
        **parameters: Any,
    ) -> dict:
        """Insert model, native messages and optional tools into a streaming Chat request."""
        result = request
        result.update(model=profile.model, stream=True, messages=messages)
        if tools is not None:
            result["tools"] = tools

        return result

    def _messages(
        self, messages: Iterable[dict], profile: ResolvedProfile | None = None, **parameters: Any
    ) -> list[dict]:
        """Render middleware history as Chat messages with separate tool results.

        Group and merge consecutive assistant items sourced from Responses into
        one Chat message, sharing the group's reasoning-feedback decision.
        Apply capability and reasoning-feedback policies, collect assistant calls
        under tool_calls and group their role=tool results directly after them,
        preserving result arrival order and ordinary-message order. Convert
        foreign reasoning/media through Chat content helpers and record supported
        values that Chat cannot preserve as semantic losses.
        """
        result = []
        tool_groups = {}
        targets = {}
        for index, message, feedback in message_feedback(messages, profile):
            name_supported = message.get("name") is None or content_capability(
                message["name"],
                "message_name",
                profile,
                path=f"{getattr(message, 'origin_path', f'$.messages[{index}]')}.name",
            )
            context_owner = source_protocol(message) or parameters.get("source_protocol")
            content = []
            tool_results = []
            calls = []
            reasoning = []
            reasoning_target = SemanticLossTarget("reasoning_content", message)
            for block in message["content"]:
                if not input_content(block, profile, feedback=feedback):
                    continue
                kind = block["type"]
                if kind == "tool_result":
                    target = SemanticLossTarget("content", block)
                    with loss_target(target):
                        value = {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": tool_text(block, profile),
                        }
                    targets[id(value)] = target
                    tool_results.append(value)
                    continue
                with loss_target(reasoning_target):
                    if context_owner != constants.PROTOCOL:
                        block = foreign_block(block)
                    if block is None:
                        continue
                    content.append(block)
                    if kind == "tool_use":
                        calls.append(chat_call(block))
                    elif kind == "thinking":
                        value = scalar_reasoning(block, feedback=profile is not None)
                        if value is not None:
                            reasoning.append(value)
            if (content or not tool_results) and message["role"] != "tool":
                value = {
                    **select(message, *constants.MESSAGE_IDENTITY_FIELDS),
                    "content": render_content(content, role=message["role"]),
                }
                if not name_supported:
                    value.pop("name", None)
                if calls:
                    value["tool_calls"] = calls
                reasoning_text = "".join(reasoning)
                if reasoning_text:
                    value["reasoning_content"] = reasoning_text
                pad_reasoning(
                    value,
                    feedback=profile is not None and feedback,
                    has_tool_calls=bool(calls),
                )
                group = [value]
                targets[id(value)] = reasoning_target
                result.append(group)
                for call in calls:
                    tool_groups[call["id"]] = group
            for tool_result in tool_results:
                group = tool_groups.get(tool_result["tool_call_id"])
                if group is None:
                    # Offline message conversion can contain standalone results;
                    # request preparation owns orphan handling and empty padding.
                    result.append([tool_result])
                else:
                    group.append(tool_result)
        native = list(chain.from_iterable(result))
        for index, message in enumerate(native):
            if (target := targets.get(id(message))) is not None:
                target.message_index = index
        return native

    def _tools(
        self, tools: list, profile: ResolvedProfile | None = None, **parameters: Any
    ) -> list[dict]:
        """Render canonical function declarations as Chat Completions tools and report unsupported fields."""
        return decode_functions(
            tools,
            lambda functions: [
                {
                    "type": "function",
                    "function": select_present(f, *constants.FUNCTION_DECLARATION_FIELDS),
                }
                for f in functions
            ],
        )

    def _chunks(
        self, chunks: list, profile: ResolvedProfile | None = None, **parameters: Any
    ) -> list[dict]:
        """Render public middleware events as native Chat Completions stream events.

        Text/reasoning deltas are already assembled into ordered public events;
        tool events contain complete calls validated at successful source EOF.
        Use source metadata for native identity where available and report
        content that the target protocol cannot express as semantic losses.
        """
        result = []
        tool_chunk = None
        for event in events(chunks):
            kind = event.get("type")
            if kind in ("block_start", "block_stop", "tool", "block"):
                owner = event["block"].get("protocol")
                native_owner = (
                    parameters.get("source_protocol") if owner is None else owner
                ) == constants.PROTOCOL
            delta = {}
            finish = None
            if kind == "start":
                delta = {"role": "assistant"}
            elif kind == "delta" and event["field"] in ("text", "reasoning"):
                field = constants.MIDDLEWARE_FIELD_TO_DELTA_FIELD[event["field"]]
                if (
                    event["field"] == "reasoning"
                    and profile is not None
                    and profile.parameter("reasoning_content", "output") is None
                ):
                    report_loss(event, "Chat profile cannot express reasoning_content")
                    continue
                delta = {field: event["value"]}
            elif kind == "block_stop":
                block = event["block"]
                if not native_owner:
                    foreign_block(block)
                elif block["type"] == "thinking":
                    scalar_reasoning(block)
                continue
            elif kind == "block" and event["block"]["type"] == "thinking":
                if not native_owner:
                    foreign_block(event["block"])
                else:
                    scalar_reasoning(event["block"])
                continue
            elif kind == "tool":
                block = event["block"]
                if not native_owner:
                    block = foreign_block(block)
                call = {**chat_call(block), "index": event.get("tool_index", 0)}
                if tool_chunk is not None:
                    tool_chunk["choices"][0]["delta"]["tool_calls"].append(call)
                    continue
                delta = {"tool_calls": [call]}
            elif kind == "finish":
                finish = event["reason"]
                if finish not in constants.FINISH_REASONS:
                    raise ResponseFailedError(
                        "Chat cannot represent the source finish reason", details={"reason": finish}
                    )
            if not delta and kind != "finish":
                continue
            value = {
                **self._envelope(**parameters),
                "object": constants.CHUNK_OBJECT,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            result.append(value)
            if kind == "tool":
                tool_chunk = value
        return result

    def usage(self, value: Usage | None) -> dict | None:
        """Render Usage fields in the Chat Completions accounting format."""
        if value is None:
            return None
        if value.input is None or value.output is None:
            return None
        total = value.total if value.total is not None else value.input + value.output
        result = {
            "prompt_tokens": value.input,
            "completion_tokens": value.output,
            "total_tokens": total,
        }
        if value.cached is not None:
            result["prompt_tokens_details"] = {"cached_tokens": value.cached}
        if value.reasoning is not None:
            result["completion_tokens_details"] = {"reasoning_tokens": value.reasoning}
        return result

    def _envelope(self, **parameters: Any) -> dict:
        """Build one Chat completion chunk with response identity and optional usage."""
        return {
            "id": parameters.get("response_id", "generated"),
            "model": parameters.get("model", ""),
            "created": parameters.get("created_at", 0),
        }
