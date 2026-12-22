"""Rate-limited async LLM client built on LiteLLM."""

from __future__ import annotations

import asyncio
import copy
import json
import random
import re
import time
from typing import Any, Literal, TypeVar

import litellm
from litellm import exceptions as litellm_exceptions
from pydantic import BaseModel, ConfigDict, ValidationError

from evidencelens.config import Settings

T = TypeVar("T", bound=BaseModel)
Role = Literal["advocate", "skeptic", "framer", "judge"]

NIM_PREFIX = "nvidia_nim/"
OPENROUTER_PREFIX = "openrouter/"
DEFAULT_MAX_TOKENS = 4096

# Per-model extra_body defaults so reasoning tokens never starve JSON output.
_MODEL_EXTRA_BODY: dict[str, dict[str, Any]] = {
    "nemotron-3.5-lightning": {"chat_template_kwargs": {"enable_thinking": False}},
    "nemotron-3.5-super-vl": {"reasoning_effort": "low"},
}

_FENCE_RE = re.compile(
    r"^```[a-zA-Z0-9_-]*\s*\n?(?P<body>.*?)\n?```$", re.DOTALL
)
_ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n?(?P<body>.*?)```", re.DOTALL)
_STATUS_429_RE = re.compile(r"\b429\b")
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class LLMResponseValidationError(ValueError):
    """Raised when the model output fails schema validation after one repair."""

    def __init__(self, message: str, *, raw_content: str | None = None) -> None:
        super().__init__(message)
        self.raw_content = raw_content


class LLMTruncationError(RuntimeError):
    """Raised when the response hits finish_reason='length' with no content."""


_RETRYABLE_TYPES: tuple[type[BaseException], ...] = tuple(
    t
    for t in (
        LLMTruncationError,
        TimeoutError,
        ConnectionError,
        asyncio.TimeoutError,
        *(
            getattr(litellm_exceptions, name, None)
            for name in (
                "RateLimitError",
                "APIConnectionError",
                "Timeout",
                "ServiceUnavailableError",
                "InternalServerError",
            )
        ),
    )
    if isinstance(t, type) and issubclass(t, BaseException)
)


class LLMUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class ToolCallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    arguments_json: str


class ToolTurnResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str | None
    tool_calls: list[ToolCallRequest]
    usage: LLMUsage
    finish_reason: str | None


class AsyncTokenBucket:
    """Space out calls to at least 60 / rpm seconds using a monotonic clock.

    Slots are reserved under a lock, then each caller sleeps outside the lock.
    This keeps parallel tasks in order without starving any of them.
    """

    def __init__(self, rpm: int) -> None:
        if rpm <= 0:
            raise ValueError("rpm must be positive")
        self.rpm = rpm
        self.interval = 60.0 / rpm
        self._next_allowed = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> float:
        async with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed)
            self._next_allowed = scheduled + self.interval
            wait = scheduled - now
        if wait > 0:
            await asyncio.sleep(wait)
        return wait


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, _RETRYABLE_TYPES):
        return True
    status_code = _get_field(exc, "status_code")
    if status_code is not None:
        return status_code in _RETRYABLE_STATUS_CODES
    msg = str(exc)
    return bool(_STATUS_429_RE.search(msg)) or "rate limit" in msg.lower()


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group("body").strip()
    match = _ANY_FENCE_RE.search(stripped)
    if match:
        return match.group("body").strip()
    return stripped


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class HybridLLMClient:
    """Route roles to their models with NIM rate limiting and retry logic."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        token_bucket: AsyncTokenBucket | None = None,
        retry_base_delay: float = 0.5,
        retry_max_delay: float = 8.0,
    ) -> None:
        self.settings = settings or Settings()
        self._nim_bucket = token_bucket or AsyncTokenBucket(
            self.settings.nim_rpm_limit
        )
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay

    # -- routing ---------------------------------------------------------
    def model_for_role(self, role: str) -> str:
        key = role.strip().lower()
        mapping = {
            "advocate": self.settings.advocate_model,
            "skeptic": self.settings.skeptic_model,
            "framer": self.settings.framer_model,
            "judge": self.settings.judge_model,
        }
        if key not in mapping:
            raise ValueError(
                f"Unknown role: {role!r}. Expected one of: advocate, skeptic, "
                "framer, judge"
            )
        return mapping[key]

    def _sampling_params(
        self, model: str, overrides: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        sampling: dict[str, Any] = {"max_tokens": DEFAULT_MAX_TOKENS}
        lowered = model.lower()
        for fragment, extra_body in _MODEL_EXTRA_BODY.items():
            if fragment in lowered:
                sampling["extra_body"] = copy.deepcopy(extra_body)
                break
        if overrides:
            for key, value in overrides.items():
                if key == "extra_body" and isinstance(value, dict) and isinstance(
                    sampling.get("extra_body"), dict
                ):
                    sampling["extra_body"] = _deep_merge(sampling["extra_body"], value)
                else:
                    sampling[key] = value
        return sampling

    def _provider_kwargs(self, model: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if model.startswith(NIM_PREFIX):
            key = self.settings.nvidia_nim_api_key
            base = self.settings.nvidia_nim_api_base
        elif model.startswith(OPENROUTER_PREFIX):
            key = self.settings.openrouter_api_key
            base = self.settings.openrouter_api_base
        else:
            return kwargs
        if key is not None:
            secret = key.get_secret_value()
            if secret:
                kwargs["api_key"] = secret
        if base:
            kwargs["api_base"] = base
        return kwargs

    # -- low-level call --------------------------------------------------
    async def _call_with_retries(
        self,
        model: str,
        messages: list[dict[str, Any]],
        sampling: dict[str, Any],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "timeout": self.settings.request_timeout_seconds,
        }
        if tools is not None:
            kwargs["tools"] = tools
        kwargs.update(sampling)
        kwargs.update(self._provider_kwargs(model))

        attempt = 0
        while True:
            if model.startswith(NIM_PREFIX):
                await self._nim_bucket.acquire()
            try:
                response = await litellm.acompletion(**kwargs)
                if self._is_truncated(response):
                    raise LLMTruncationError(
                        f"Model {model!r} truncated output with "
                        "finish_reason='length' and empty content"
                    )
                return response
            except Exception as exc:  # noqa: BLE001 - filtered below
                if not _is_retryable(exc) or attempt >= self.settings.max_retries:
                    raise
                delay = min(
                    self.retry_max_delay,
                    self.retry_base_delay * (2**attempt),
                )
                await asyncio.sleep(delay * random.uniform(0.5, 1.5))
                attempt += 1

    # -- structured completion -------------------------------------------
    async def complete_structured(
        self,
        role: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        *,
        sampling_overrides: dict[str, Any] | None = None,
    ) -> tuple[T, LLMUsage]:
        model = self.model_for_role(role)
        sampling = self._sampling_params(model, sampling_overrides)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        usage = LLMUsage(model=model)

        response = await self._timed_call(model, messages, sampling, usage)
        content = self._extract_content(response)
        try:
            return self._parse(content, response_model), usage
        except ValidationError as first_error:
            repair_messages = [
                *messages,
                {"role": "assistant", "content": content or ""},
                {
                    "role": "user",
                    "content": self._repair_prompt(first_error, response_model),
                },
            ]
            repaired = await self._timed_call(
                model, repair_messages, sampling, usage
            )
            repaired_content = self._extract_content(repaired)
            try:
                return self._parse(repaired_content, response_model), usage
            except ValidationError as second_error:
                label = response_model.model_config.get("title") or response_model.__name__
                raise LLMResponseValidationError(
                    f"Model output for {label} failed "
                    f"validation after 1 repair call: {second_error}",
                    raw_content=repaired_content,
                ) from second_error

    async def _timed_call(
        self,
        model: str,
        messages: list[dict[str, Any]],
        sampling: dict[str, Any],
        usage: LLMUsage,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        started = time.perf_counter()
        response = await self._call_with_retries(
            model, messages, sampling, tools=tools
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        usage.latency_ms += elapsed_ms
        token_usage = _get_field(response, "usage")
        usage.prompt_tokens += int(_get_field(token_usage, "prompt_tokens", 0) or 0)
        usage.completion_tokens += int(
            _get_field(token_usage, "completion_tokens", 0) or 0
        )
        return response

    async def complete_with_tools(
        self,
        role: Role,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        sampling_overrides: dict[str, Any] | None = None,
    ) -> ToolTurnResponse:
        model = self.model_for_role(role)
        sampling = self._sampling_params(model, sampling_overrides)
        usage = LLMUsage(model=model)
        response = await self._timed_call(
            model, messages, sampling, usage, tools=tools
        )
        choice = self._first_choice(response)
        finish_reason_raw = (
            _get_field(choice, "finish_reason") if choice is not None else None
        )
        finish_reason = (
            str(finish_reason_raw) if finish_reason_raw is not None else None
        )
        content = self._extract_content(response)
        tool_calls = self._extract_tool_calls(response)
        if finish_reason == "length" and not content and not tool_calls:
            raise LLMTruncationError(
                f"Model {model!r} truncated output with "
                "finish_reason='length' and neither content nor tool_calls"
            )
        return ToolTurnResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
        )

    @staticmethod
    def _first_choice(response: Any) -> Any:
        choices = _get_field(response, "choices")
        if not choices:
            return None
        try:
            return choices[0]
        except (IndexError, KeyError, TypeError):
            return None

    @classmethod
    def _raw_tool_calls(cls, response: Any) -> list[Any]:
        choice = cls._first_choice(response)
        if choice is None:
            return []
        message = _get_field(choice, "message")
        raw = _get_field(message, "tool_calls")
        if not raw:
            return []
        return list(raw) if isinstance(raw, (list, tuple)) else [raw]

    @classmethod
    def _is_truncated(cls, response: Any) -> bool:
        choice = cls._first_choice(response)
        if choice is None:
            return False
        finish_reason = _get_field(choice, "finish_reason")
        if finish_reason != "length":
            return False
        return not cls._extract_content(response) and not cls._raw_tool_calls(
            response
        )

    @staticmethod
    def _extract_content(response: Any) -> str | None:
        choice = HybridLLMClient._first_choice(response)
        if choice is None:
            return None
        message = _get_field(choice, "message")
        content = _get_field(message, "content")
        if content is not None and not isinstance(content, str):
            content = str(content)
        return content

    @classmethod
    def _extract_tool_calls(cls, response: Any) -> list[ToolCallRequest]:
        parsed: list[ToolCallRequest] = []
        for idx, raw_call in enumerate(cls._raw_tool_calls(response)):
            call_id_raw = _get_field(raw_call, "id")
            call_id = str(call_id_raw) if call_id_raw else f"call_{idx}"
            function = _get_field(raw_call, "function")
            if function is None:
                function = raw_call
            name = _get_field(function, "name")
            arguments = _get_field(function, "arguments")
            if isinstance(arguments, str):
                arguments_json = arguments
            elif arguments is None:
                arguments_json = "{}"
            else:
                arguments_json = json.dumps(arguments)
            parsed.append(
                ToolCallRequest(
                    id=call_id,
                    name=str(name or ""),
                    arguments_json=arguments_json,
                )
            )
        return parsed

    @staticmethod
    def _parse(content: str | None, response_model: type[T]) -> T:
        cleaned = _strip_code_fences(content or "")
        try:
            return response_model.model_validate_json(cleaned)
        except ValidationError as exc:
            if not any(err.get("type") == "json_invalid" for err in exc.errors()):
                raise
            start = cleaned.find("{")
            if start == -1:
                raise
            try:
                obj, _ = json.JSONDecoder().raw_decode(cleaned, start)
            except json.JSONDecodeError:
                raise exc from None
            if not isinstance(obj, dict):
                raise
            return response_model.model_validate(obj)

    @staticmethod
    def _repair_prompt(
        error: BaseException, response_model: type[BaseModel]
    ) -> str:
        schema = json.dumps(response_model.model_json_schema())
        return (
            "Your previous response could not be parsed into the required "
            f"JSON schema.\nError:\n{error}\n\n"
            f"JSON schema:\n{schema}\n\n"
            "Return ONLY one valid JSON object that matches the schema. "
            "Do not include markdown fences or extra text."
        )
