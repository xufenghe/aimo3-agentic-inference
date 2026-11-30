"""Minimal OpenAI-compatible HTTP client with no runtime dependencies."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from http.client import HTTPException
from typing import Any

from ..models import ChatCompletion, ToolCall


class BackendError(RuntimeError):
    """Raised when a model endpoint fails or returns an invalid response."""


_USAGE_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def _finite_logprob(value: object, *, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackendError(f"{path} must be a number")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise BackendError(f"{path} must be finite") from exc
    if not math.isfinite(parsed):
        raise BackendError(f"{path} must be finite")
    return parsed


def _parse_usage(value: object) -> dict[str, int]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise BackendError("backend usage must be an object or null")

    parsed: dict[str, int] = {}
    for field in _USAGE_TOKEN_FIELDS:
        if field not in value:
            continue
        count = value[field]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise BackendError(f"usage.{field} must be a non-negative integer")
        parsed[field] = count
    return parsed


def _parse_logprob_rows(value: object) -> tuple[dict[str, float], ...]:
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise BackendError("choice.logprobs must be an object or null")

    content = value.get("content")
    if content is None:
        return ()
    if not isinstance(content, list):
        raise BackendError("choice.logprobs.content must be an array or null")

    parsed_rows: list[dict[str, float]] = []
    for row_index, row in enumerate(content):
        path = f"choice.logprobs.content[{row_index}]"
        if not isinstance(row, dict):
            raise BackendError(f"{path} must be an object")

        values: dict[str, float] = {}
        top = row.get("top_logprobs")
        if top is not None:
            if not isinstance(top, list):
                raise BackendError(f"{path}.top_logprobs must be an array or null")
            for item_index, item in enumerate(top):
                item_path = f"{path}.top_logprobs[{item_index}]"
                if not isinstance(item, dict):
                    raise BackendError(f"{item_path} must be an object")
                token = item.get("token")
                if not isinstance(token, str):
                    raise BackendError(f"{item_path}.token must be a string")
                values[token] = _finite_logprob(
                    item.get("logprob"), path=f"{item_path}.logprob"
                )

        if not values:
            token = row.get("token")
            if not isinstance(token, str):
                raise BackendError(f"{path}.token must be a string")
            values[token] = _finite_logprob(row.get("logprob"), path=f"{path}.logprob")
        parsed_rows.append(values)
    return tuple(parsed_rows)


class OpenAICompatibleBackend:
    """Call a vLLM or other OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        *,
        api_key: str | None = None,
        user_agent: str = "aimo3-agentic-inference/0.2",
        max_response_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        clean = base_url.rstrip("/")
        if not clean.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes < 1
        ):
            raise ValueError("max_response_bytes must be a positive integer")
        self.base_url = clean
        self.api_key = api_key
        self.user_agent = user_agent
        self.max_response_bytes = max_response_bytes

    @property
    def chat_completions_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    @property
    def models_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/models"
        return f"{self.base_url}/v1/models"

    def complete(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 16_384,
        seed: int = 42,
        timeout: float = 300.0,
        top_logprobs: int = 5,
        reasoning_effort: str | None = "high",
    ) -> ChatCompletion:
        payload: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if top_logprobs > 0:
            payload.update({"logprobs": True, "top_logprobs": top_logprobs})
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        if tools:
            payload.update(
                {
                    "tools": list(tools),
                    "tool_choice": "auto",
                    "parallel_tool_calls": False,
                }
            )

        data = self._request_json(
            self.chat_completions_url,
            method="POST",
            payload=payload,
            timeout=timeout,
        )
        return self._parse_completion(data)

    def list_models(self, *, timeout: float = 10.0) -> tuple[str, ...]:
        data = self._request_json(self.models_url, method="GET", timeout=timeout)
        rows = data.get("data")
        if not isinstance(rows, list):
            raise BackendError("model endpoint returned no data array")
        model_ids: list[str] = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise BackendError(f"model endpoint data[{index}] must be an object")
            model_id = row.get("id")
            if not isinstance(model_id, str) or not model_id.strip():
                raise BackendError(
                    f"model endpoint data[{index}].id must be a non-empty string"
                )
            model_ids.append(model_id)
        return tuple(model_ids)

    def _request_json(
        self,
        url: str,
        *,
        method: str,
        payload: Mapping[str, Any] | None = None,
        timeout: float,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": self.user_agent,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read(self.max_response_bytes + 1)
                if len(raw) > self.max_response_bytes:
                    raise BackendError(
                        f"backend response exceeded {self.max_response_bytes} bytes"
                    )
                parsed = json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            with exc:
                try:
                    detail = exc.read(1_000).decode("utf-8", errors="replace")
                except (OSError, HTTPException) as read_error:
                    raise BackendError(
                        f"backend HTTP {exc.code}: failed to read error response"
                    ) from read_error
            raise BackendError(f"backend HTTP {exc.code}: {detail}") from exc
        except (OSError, HTTPException) as exc:
            raise BackendError(f"backend request failed: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise BackendError("backend returned non-UTF-8 content") from exc
        except json.JSONDecodeError as exc:
            raise BackendError("backend returned invalid JSON") from exc
        if not isinstance(parsed, dict):
            raise BackendError("backend returned a non-object JSON response")
        return parsed

    @staticmethod
    def _parse_completion(data: Mapping[str, Any]) -> ChatCompletion:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise BackendError("backend response contained no completion choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise BackendError("backend response contained no assistant message")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise BackendError("assistant message content must be a string or null")

        calls: list[ToolCall] = []
        raw_calls = message.get("tool_calls")
        if raw_calls is None:
            raw_calls = []
        elif not isinstance(raw_calls, list):
            raise BackendError("assistant tool_calls must be an array")
        for index, raw in enumerate(raw_calls):
            if not isinstance(raw, dict):
                raise BackendError(f"assistant tool_calls[{index}] must be an object")
            function = raw.get("function")
            if not isinstance(function, dict):
                raise BackendError(f"assistant tool_calls[{index}].function must be an object")
            call_id = raw.get("id")
            name = function.get("name")
            arguments = function.get("arguments")
            if not isinstance(call_id, str) or not call_id:
                raise BackendError(f"assistant tool_calls[{index}].id must be a non-empty string")
            if not isinstance(name, str) or not name:
                raise BackendError(
                    f"assistant tool_calls[{index}].function.name must be a non-empty string"
                )
            if not isinstance(arguments, str):
                raise BackendError(
                    f"assistant tool_calls[{index}].function.arguments must be a string"
                )
            calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments=arguments,
                )
            )

        finish_reason = choice.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise BackendError("choice finish_reason must be a string or null")

        return ChatCompletion(
            text=content or "",
            tool_calls=tuple(calls),
            token_logprobs=_parse_logprob_rows(choice.get("logprobs")),
            finish_reason=finish_reason,
            usage=_parse_usage(data.get("usage")),
            raw_message=dict(message),
        )
