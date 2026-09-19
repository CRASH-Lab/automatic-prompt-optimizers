"""Minimal, auditable OpenRouter chat-completions client."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import json
import os
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .budget import BudgetExceeded, StageLedger, estimated_input_token_bound
from .config import ModelConfig


class OpenRouterError(RuntimeError):
    """Base class for sanitized OpenRouter errors."""


class OpenRouterTransportError(OpenRouterError):
    """The HTTP request failed before a valid response could be parsed."""


class OpenRouterResponseError(OpenRouterError):
    """The service returned a response that cannot be safely accounted."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost: Decimal
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cost_is_estimated: bool = False

    @property
    def cost_usd(self) -> Decimal:
        return self.cost


@dataclass(frozen=True, slots=True)
class ChatResponse:
    content: str
    tool_calls: tuple[ToolCall, ...]
    usage: Usage
    model: str
    provider: str | None
    response_id: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)


Transport = Callable[[str, Mapping[str, str], bytes, float], Mapping[str, Any]]
MetadataTransport = Callable[[str, float], Mapping[str, Any]]


class OpenRouterClient:
    """Non-streaming OpenRouter client with mandatory budget accounting."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        api_key: str | None = None,
        transport: Transport | None = None,
        metadata_transport: MetadataTransport | None = None,
        app_title: str = "Radiology Omni",
        app_url: str | None = None,
    ) -> None:
        self.config = config or ModelConfig()
        self._api_key = api_key
        self._transport = transport or self._default_transport
        self._metadata_transport = metadata_transport or self._default_metadata_transport
        self._app_title = app_title
        self._app_url = app_url

    def __repr__(self) -> str:
        return f"OpenRouterClient(model={self.config.model!r}, provider={self.config.provider!r})"

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int,
        ledger: StageLedger,
        call_type: str,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_choice: str | Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ChatResponse:
        """Send one accounted request and return normalized content/tool calls."""

        if not messages:
            raise ValueError("messages must not be empty")
        if max_tokens <= 0 or max_tokens > self.config.proposer_max_tokens:
            raise ValueError(
                f"max_tokens must be between 1 and {self.config.proposer_max_tokens}"
            )
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [dict(message) for message in messages],
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": int(max_tokens),
            "stream": False,
            "usage": {"include": True},
            "reasoning": {"effort": self.config.reasoning_effort},
            "provider": {
                "only": [self.config.provider],
                "allow_fallbacks": self.config.allow_fallbacks,
                "require_parameters": self.config.require_parameters,
            },
        }
        if tools is not None:
            payload["tools"] = list(tools)
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        # Near the end of a stage, consume only what can still fit.  Rebuild the
        # payload because changing max_tokens also changes its estimated token bound.
        body = b""
        for _ in range(10):
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            input_bound = estimated_input_token_bound(body)
            affordable = ledger.affordable_output_tokens(input_bound, int(payload["max_tokens"]))
            if affordable <= 0:
                raise BudgetExceeded(f"{ledger.name}: no budget remains for another completion")
            if affordable == payload["max_tokens"]:
                break
            payload["max_tokens"] = affordable
        else:  # pragma: no cover - integer digit-width convergence is immediate in practice
            raise BudgetExceeded(f"{ledger.name}: could not derive a stable output reservation")
        # ``body`` and the reserved output limit now describe the same payload.
        input_bound = estimated_input_token_bound(body)
        # Resolve credentials before reserving: a missing local credential is
        # a certain pre-dispatch failure and must not consume experiment budget.
        headers = self._headers()
        reservation = ledger.reserve(
            input_token_upper_bound=input_bound,
            max_output_tokens=int(payload["max_tokens"]),
            call_type=call_type,
            metadata=metadata,
        )
        try:
            raw = self._transport(
                f"{self.config.base_url.rstrip('/')}/chat/completions",
                headers,
                body,
                self.config.request_timeout_seconds,
            )
            response = self._parse_response(raw)
        except Exception as exc:
            # The request was dispatched and may have been billed even when its
            # response was lost or malformed. Fail closed by charging the full
            # reservation; otherwise a retry could exceed the current stage
            # and, consequently, the enclosing per-selection budget.
            ledger.forfeit(reservation, reason=type(exc).__name__)
            raise

        ledger.commit(
            reservation,
            response.usage,
            model=response.model,
            provider=response.provider,
            response_id=response.response_id,
        )
        return response

    def preflight(self) -> dict[str, Any]:
        """Validate the exact provider route, parameters, context and prices.

        OpenRouter's public endpoint-metadata API performs no generation, so
        this consumes neither paid tokens nor evaluation budget.
        """

        model_path = quote(self.config.model, safe="/")
        raw = self._metadata_transport(
            f"{self.config.base_url.rstrip('/')}/models/{model_path}/endpoints",
            min(self.config.request_timeout_seconds, 60.0),
        )
        data = raw.get("data") if isinstance(raw, Mapping) else None
        endpoints = data.get("endpoints") if isinstance(data, Mapping) else None
        if not isinstance(data, Mapping) or data.get("id") != self.config.model:
            raise OpenRouterResponseError("OpenRouter model-endpoint preflight returned invalid data")
        if not isinstance(endpoints, list):
            raise OpenRouterResponseError("OpenRouter model-endpoint preflight has no endpoint list")
        matches = [
            row
            for row in endpoints
            if isinstance(row, Mapping) and row.get("provider_name") == self.config.provider
        ]
        if len(matches) != 1:
            raise OpenRouterResponseError(
                f"Expected exactly one {self.config.provider!r} endpoint for {self.config.model!r}; "
                f"found {len(matches)}"
            )
        endpoint = matches[0]
        if int(endpoint.get("status", -1)) != 0:
            raise OpenRouterResponseError(
                f"The pinned {self.config.provider} endpoint is not currently active"
            )
        supported = set(endpoint.get("supported_parameters") or [])
        required = {
            "max_tokens",
            "temperature",
            "top_p",
            "tools",
            "tool_choice",
            "reasoning_effort",
        }
        missing = sorted(required - supported)
        if missing:
            raise OpenRouterResponseError(f"The pinned endpoint lacks required parameters: {missing}")
        context_length = int(endpoint.get("context_length") or 0)
        max_completion_raw = endpoint.get("max_completion_tokens")
        max_completion = (
            int(max_completion_raw) if max_completion_raw is not None else None
        )
        if context_length < self.config.context_window:
            raise OpenRouterResponseError(
                f"Endpoint context {context_length} is below required {self.config.context_window}"
            )
        # OpenRouter uses null when a provider does not publish a separate
        # completion ceiling. In that case the advertised context window and
        # a live route smoke test are authoritative; null must not be treated
        # as a literal zero-token limit.
        if (
            max_completion is not None
            and max_completion < self.config.proposer_max_tokens
        ):
            raise OpenRouterResponseError(
                f"Endpoint output cap {max_completion} is below required {self.config.proposer_max_tokens}"
            )
        pricing = endpoint.get("pricing")
        if not isinstance(pricing, Mapping):
            raise OpenRouterResponseError("The pinned endpoint is missing pricing metadata")
        try:
            prompt_per_token = Decimal(str(pricing["prompt"]))
            completion_per_token = Decimal(str(pricing["completion"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise OpenRouterResponseError("The pinned endpoint has invalid pricing metadata") from exc
        configured_prompt = Decimal(str(self.config.input_usd_per_million)) / Decimal(1_000_000)
        configured_completion = Decimal(str(self.config.output_usd_per_million)) / Decimal(1_000_000)
        if prompt_per_token != configured_prompt or completion_per_token != configured_completion:
            raise OpenRouterResponseError(
                f"Live {self.config.provider} pricing differs from the preregistered assumptions: "
                f"input={prompt_per_token}, output={completion_per_token} per token"
            )
        return {
            "model": self.config.model,
            "provider": self.config.provider,
            "context_length": context_length,
            "max_completion_tokens": max_completion,
            "input_usd_per_million": str(prompt_per_token * Decimal(1_000_000)),
            "output_usd_per_million": str(completion_per_token * Decimal(1_000_000)),
            "required_parameters": sorted(required),
            "status": int(endpoint["status"]),
        }

    def _headers(self) -> dict[str, str]:
        api_key = self._api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise OpenRouterTransportError("OPENROUTER_API_KEY is not set")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": self._app_title,
        }
        if self._app_url:
            headers["HTTP-Referer"] = self._app_url
        return headers

    def _parse_response(self, raw: Mapping[str, Any]) -> ChatResponse:
        if not isinstance(raw, Mapping):
            raise OpenRouterResponseError("OpenRouter response is not an object")
        if raw.get("error"):
            error = raw["error"]
            message = error.get("message") if isinstance(error, Mapping) else str(error)
            raise OpenRouterResponseError(f"OpenRouter returned an error: {message}")
        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise OpenRouterResponseError("OpenRouter response has no valid choices")
        choice = choices[0]
        if choice.get("error") or choice.get("finish_reason") == "error":
            raise OpenRouterResponseError("OpenRouter choice reports a provider error")
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise OpenRouterResponseError("OpenRouter choice has no valid message")
        usage_payload = raw.get("usage")
        if not isinstance(usage_payload, Mapping) or "total_tokens" not in usage_payload:
            raise OpenRouterResponseError("OpenRouter response is missing exact usage.total_tokens")

        prompt_tokens = self._nonnegative_int(usage_payload.get("prompt_tokens", 0), "prompt_tokens")
        completion_tokens = self._nonnegative_int(
            usage_payload.get("completion_tokens", 0), "completion_tokens"
        )
        total_tokens = self._nonnegative_int(usage_payload["total_tokens"], "total_tokens")
        completion_details = usage_payload.get("completion_tokens_details") or {}
        prompt_details = usage_payload.get("prompt_tokens_details") or {}
        reasoning_tokens = self._nonnegative_int(
            completion_details.get("reasoning_tokens", usage_payload.get("reasoning_tokens", 0))
            if isinstance(completion_details, Mapping)
            else usage_payload.get("reasoning_tokens", 0),
            "reasoning_tokens",
        )
        cached_tokens = self._nonnegative_int(
            prompt_details.get("cached_tokens", 0) if isinstance(prompt_details, Mapping) else 0,
            "cached_tokens",
        )
        cost_value = usage_payload.get("cost")
        if cost_value is None:
            raise OpenRouterResponseError("OpenRouter response is missing exact usage.cost")
        try:
            cost = Decimal(str(cost_value))
        except Exception as exc:
            raise OpenRouterResponseError("OpenRouter usage.cost is invalid") from exc
        if cost < 0:
            raise OpenRouterResponseError("OpenRouter usage.cost cannot be negative")

        normalized_tool_calls: list[ToolCall] = []
        raw_tool_calls = message.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raise OpenRouterResponseError("message.tool_calls is not a list")
        for item in raw_tool_calls:
            if not isinstance(item, Mapping) or not isinstance(item.get("function"), Mapping):
                raise OpenRouterResponseError("invalid tool call in OpenRouter response")
            function = item["function"]
            arguments = function.get("arguments", "{}")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
            normalized_tool_calls.append(
                ToolCall(
                    id=str(item.get("id") or ""),
                    name=str(function.get("name") or ""),
                    arguments=arguments,
                )
            )

        content = message.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise OpenRouterResponseError("message.content is not text")
        provider = raw.get("provider")
        if provider != self.config.provider:
            raise OpenRouterResponseError(
                f"OpenRouter routed to unexpected provider {provider!r}; expected {self.config.provider!r}"
            )
        return ChatResponse(
            content=content,
            tool_calls=tuple(normalized_tool_calls),
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost=cost,
                reasoning_tokens=reasoning_tokens,
                cached_tokens=cached_tokens,
                cost_is_estimated=False,
            ),
            model=str(raw.get("model") or self.config.model),
            provider=str(provider) if provider is not None else None,
            response_id=str(raw["id"]) if raw.get("id") is not None else None,
            raw=dict(raw),
        )

    @staticmethod
    def _nonnegative_int(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise OpenRouterResponseError(f"usage.{name} is invalid")
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise OpenRouterResponseError(f"usage.{name} is invalid") from exc
        if parsed < 0:
            raise OpenRouterResponseError(f"usage.{name} cannot be negative")
        return parsed

    @staticmethod
    def _default_transport(
        url: str,
        headers: Mapping[str, str],
        body: bytes,
        timeout: float,
    ) -> Mapping[str, Any]:
        request = Request(url, data=body, headers=dict(headers), method="POST")
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = response.read()
        except HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:1000]
            except Exception:
                detail = ""
            raise OpenRouterTransportError(
                f"OpenRouter HTTP {exc.code}" + (f": {detail}" if detail else "")
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise OpenRouterTransportError(f"OpenRouter request failed: {type(exc).__name__}") from exc
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OpenRouterTransportError("OpenRouter returned invalid JSON") from exc
        if not isinstance(decoded, Mapping):
            raise OpenRouterTransportError("OpenRouter returned a non-object JSON response")
        return decoded

    @staticmethod
    def _default_metadata_transport(url: str, timeout: float) -> Mapping[str, Any]:
        request = Request(url, headers={"Accept": "application/json"}, method="GET")
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = response.read()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            raise OpenRouterTransportError(
                f"OpenRouter endpoint preflight failed: {type(exc).__name__}"
            ) from exc
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OpenRouterTransportError("OpenRouter endpoint preflight returned invalid JSON") from exc
        if not isinstance(decoded, Mapping):
            raise OpenRouterTransportError("OpenRouter endpoint preflight returned a non-object")
        return decoded


__all__ = [
    "ChatResponse",
    "OpenRouterClient",
    "OpenRouterError",
    "OpenRouterResponseError",
    "OpenRouterTransportError",
    "ToolCall",
    "Usage",
]
