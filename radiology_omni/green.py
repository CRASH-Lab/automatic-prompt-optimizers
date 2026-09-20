"""Local GREEN scoring service and its small HTTP client.

The module is safe to import on non-GPU machines: FastAPI, PyTorch, and GREEN
are imported only when the corresponding server functions are called.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
import gc
import hashlib
import hmac
import ipaddress
import json
import math
from numbers import Real
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


GREEN_MODEL_NAME = "StanfordAIMI/GREEN-radllama2-7b"
GREEN_SOURCE_COMMIT = "d72c1951e69683b93405968901fd4f14cc6c27b0"
GREEN_SERVICE_CONTRACT = "radiology-omni-green-v1"
GREEN_BATCH_CONTRACT = "green-batch-arrays-v1"
DEFAULT_GREEN_BASE_URL = "http://127.0.0.1:8765"
GREEN_API_TOKEN_ENV = "GREEN_API_TOKEN"
GREEN_API_HEADER_ENV = "GREEN_API_HEADER"
DEFAULT_GREEN_API_HEADER = "X-API-Key"
GREEN_URL_ENV = "GREEN_URL"


class GreenError(RuntimeError):
    """Base class for GREEN client and service errors."""


class GreenValidationError(GreenError, ValueError):
    """Raised for invalid inputs or responses."""


class GreenUnavailableError(GreenError):
    """Raised after the GREEN HTTP service cannot be reached or validated."""


class GreenDependencyError(GreenError):
    """Raised when optional service dependencies are unavailable."""


class GreenCache(Protocol):
    """Minimal cache interface; keys are stable SHA-256 content hashes."""

    def get(self, key: str) -> float | None: ...

    def set(self, key: str, value: float) -> None: ...


class JsonTransport(Protocol):
    def __call__(
        self,
        method: str,
        url: str,
        payload: Mapping[str, Any] | None,
        timeout: float,
        headers: Mapping[str, str],
    ) -> Mapping[str, Any]: ...


class InMemoryGreenCache:
    """Thread-safe process-local implementation of :class:`GreenCache`."""

    def __init__(self) -> None:
        self._values: dict[str, float] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> float | None:
        with self._lock:
            return self._values.get(key)

    def set(self, key: str, value: float) -> None:
        with self._lock:
            self._values[key] = value


@dataclass(frozen=True, slots=True)
class GreenHealth:
    status: str
    ready: bool
    model: str
    source_commit: str | None
    contract: str
    api_style: str = "official"
    identity_verified: bool = True


def _unit_score(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise GreenValidationError("GREEN score must be a real number")
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise GreenValidationError(f"GREEN score must be finite and in [0, 1], got {score!r}")
    return score


def _nonempty_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GreenValidationError(f"{field} must be a non-empty string")
    return value.strip()


def _environment_api_token() -> str | None:
    """Read the optional bridge token without printing or serializing it."""

    token = os.environ.get(GREEN_API_TOKEN_ENV)
    if token is None:
        return None
    if not token or token != token.strip() or any(character.isspace() for character in token):
        raise GreenValidationError(
            f"{GREEN_API_TOKEN_ENV} must be a non-empty token without whitespace"
        )
    return token


def _environment_api_header_name() -> str:
    """Read the optional custom auth header name for a batch-style GREEN service."""

    header = os.environ.get(GREEN_API_HEADER_ENV)
    if header is None:
        return DEFAULT_GREEN_API_HEADER
    if not header.strip():
        raise GreenValidationError(f"{GREEN_API_HEADER_ENV} must not be blank when set")
    return header.strip()


def _bearer_authorized(authorization: str | None, expected_token: str | None) -> bool:
    """Validate a bearer header in constant time when authentication is enabled."""

    if expected_token is None:
        return True
    supplied = authorization if isinstance(authorization, str) else ""
    expected = f"Bearer {expected_token}"
    return hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))


def _is_loopback_host(hostname: str) -> bool:
    if hostname.casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def green_cache_key(
    reference: str,
    hypothesis: str,
    *,
    model_name: str = GREEN_MODEL_NAME,
) -> str:
    """Return an unambiguous content hash for one GREEN evaluation."""

    reference_value = _nonempty_text(reference, "reference")
    hypothesis_value = _nonempty_text(hypothesis, "hypothesis")
    model_value = _nonempty_text(model_name, "model_name")
    document = json.dumps(
        {
            "contract": "green-score-v1",
            "model": model_value,
            "reference": reference_value,
            "hypothesis": hypothesis_value,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(document).hexdigest()


def _urllib_json_transport(
    method: str,
    url: str,
    payload: Mapping[str, Any] | None,
    timeout: float,
    headers: Mapping[str, str],
) -> Mapping[str, Any]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=body,
        method=method,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            **headers,
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - URL is validated
            status = getattr(response, "status", 200)
            raw = response.read().decode("utf-8")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise GreenUnavailableError(f"GREEN request failed: {type(exc).__name__}") from exc
    if not 200 <= status < 300:
        raise GreenUnavailableError(f"GREEN service returned HTTP {status}")
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GreenValidationError("GREEN service returned invalid JSON") from exc
    if not isinstance(decoded, Mapping):
        raise GreenValidationError("GREEN service response must be a JSON object")
    return decoded


_GREEN_SCORE_SEMAPHORE = threading.BoundedSemaphore(value=1)
_GLOBAL_GREEN_CACHE = InMemoryGreenCache()


def resolve_green_url(
    cli_value: str | None,
    *,
    env_var: str = GREEN_URL_ENV,
    default: str = DEFAULT_GREEN_BASE_URL,
    prompt: Callable[[str], str] = input,
) -> str:
    """Resolve the GREEN scoring endpoint: CLI flag, then env var, then an
    interactive prompt (never silently falls back to `default` without
    telling the caller where it came from)."""

    if cli_value:
        return cli_value
    env_value = os.environ.get(env_var)
    if env_value:
        return env_value
    entered = prompt(f"No {env_var} set. Enter GREEN scorer URL [{default}]: ").strip()
    return entered or default


class GreenClient:
    """Validated, retrying client for a local GREEN scoring service."""

    def __init__(
        self,
        base_url: str = DEFAULT_GREEN_BASE_URL,
        *,
        timeout: float = 120.0,
        retries: int = 2,
        backoff_seconds: float = 0.5,
        cache: GreenCache | None = None,
        transport: JsonTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        model_name: str = GREEN_MODEL_NAME,
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise GreenValidationError(f"Invalid GREEN service URL: {base_url!r}")
        if isinstance(timeout, bool) or timeout <= 0:
            raise GreenValidationError("timeout must be positive")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise GreenValidationError("retries must be a non-negative integer")
        if isinstance(backoff_seconds, bool) or backoff_seconds < 0:
            raise GreenValidationError("backoff_seconds must be non-negative")
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.retries = retries
        self.backoff_seconds = float(backoff_seconds)
        self.cache = cache if cache is not None else _GLOBAL_GREEN_CACHE
        self.transport = transport or _urllib_json_transport
        self.sleep = sleep
        self.model_name = _nonempty_text(model_name, "model_name")
        api_token = _environment_api_token()
        if (
            api_token is not None
            and parsed.scheme != "https"
            and not _is_loopback_host(parsed.hostname)
        ):
            raise GreenValidationError(
                "GREEN_API_TOKEN may be sent only over HTTPS or to a loopback address"
            )
        self._request_headers: Mapping[str, str] = (
            {"Authorization": f"Bearer {api_token}"} if api_token is not None else {}
        )

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self.transport(
                    method,
                    f"{self.base_url}{path}",
                    payload,
                    self.timeout,
                    self._request_headers,
                )
                if not isinstance(response, Mapping):
                    raise GreenValidationError("GREEN transport must return a mapping")
                return response
            except Exception as exc:  # transport adapters may use different error types
                last_error = exc
                if attempt < self.retries:
                    self.sleep(self.backoff_seconds * (2**attempt))
        assert last_error is not None
        raise GreenUnavailableError(
            f"GREEN {method} {path} failed after {self.retries + 1} attempt(s): "
            f"{type(last_error).__name__}"
        ) from last_error

    def health(self) -> GreenHealth:
        response = self._request("GET", "/health")
        status = response.get("status")
        ready = response.get("ready")
        model = response.get("model")
        source_commit = response.get("source_commit")
        contract = response.get("contract")
        if status != "ok" or ready is not True or not isinstance(model, str):
            raise GreenUnavailableError("GREEN service is not ready")
        if model != self.model_name:
            raise GreenValidationError(
                f"GREEN service model mismatch: expected {self.model_name!r}, got {model!r}"
            )
        if source_commit != GREEN_SOURCE_COMMIT or contract != GREEN_SERVICE_CONTRACT:
            raise GreenValidationError(
                "GREEN service identity mismatch; restart the Colab runtime and launch the pinned service"
            )
        return GreenHealth(
            status=status,
            ready=ready,
            model=model,
            source_commit=source_commit,
            contract=contract,
        )

    def score(self, reference: str, hypothesis: str) -> float:
        reference_value = _nonempty_text(reference, "reference")
        hypothesis_value = _nonempty_text(hypothesis, "hypothesis")
        key = green_cache_key(
            reference_value,
            hypothesis_value,
            model_name=self.model_name,
        )
        cached = self.cache.get(key)
        if cached is not None:
            return _unit_score(cached)

        # A process-global gate serializes GPU requests and the second lookup
        # prevents duplicate work when concurrent callers ask for the same pair.
        with _GREEN_SCORE_SEMAPHORE:
            cached = self.cache.get(key)
            if cached is not None:
                return _unit_score(cached)
            response = self._request(
                "POST",
                "/score",
                {"reference": reference_value, "hypothesis": hypothesis_value},
            )
            if "score" not in response:
                raise GreenValidationError("GREEN response is missing 'score'")
            response_model = response.get("model")
            if response_model is not None and response_model != self.model_name:
                raise GreenValidationError("GREEN score response came from an unexpected model")
            score = _unit_score(response["score"])
            self.cache.set(key, score)
            return score


class BatchGreenClient:
    """Client for a pre-existing GREEN service that speaks the older batch-array
    protocol (``X-API-Key`` auth, ``{references, hypotheses}`` request/``scores``
    response), as opposed to the pinned single-pair ``GreenClient`` contract.

    This service cannot prove it is running the exact pinned GREEN source
    commit, so every health check this client reports is explicitly recorded
    with ``identity_verified=False`` rather than silently treated as
    equivalent to the verified official contract.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_GREEN_BASE_URL,
        *,
        timeout: float = 120.0,
        retries: int = 2,
        backoff_seconds: float = 0.5,
        cache: GreenCache | None = None,
        transport: JsonTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        model_name: str = GREEN_MODEL_NAME,
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise GreenValidationError(f"Invalid GREEN service URL: {base_url!r}")
        if isinstance(timeout, bool) or timeout <= 0:
            raise GreenValidationError("timeout must be positive")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise GreenValidationError("retries must be a non-negative integer")
        if isinstance(backoff_seconds, bool) or backoff_seconds < 0:
            raise GreenValidationError("backoff_seconds must be non-negative")
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.retries = retries
        self.backoff_seconds = float(backoff_seconds)
        self.cache = cache if cache is not None else _GLOBAL_GREEN_CACHE
        self.transport = transport or _urllib_json_transport
        self.sleep = sleep
        self.model_name = _nonempty_text(model_name, "model_name")
        api_token = _environment_api_token()
        if (
            api_token is not None
            and parsed.scheme != "https"
            and not _is_loopback_host(parsed.hostname)
        ):
            raise GreenValidationError(
                "GREEN_API_TOKEN may be sent only over HTTPS or to a loopback address"
            )
        header_name = _environment_api_header_name()
        self._request_headers: Mapping[str, str] = (
            {header_name: api_token} if api_token is not None else {}
        )

    def _request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self.transport(
                    method,
                    f"{self.base_url}{path}",
                    payload,
                    self.timeout,
                    self._request_headers,
                )
                if not isinstance(response, Mapping):
                    raise GreenValidationError("GREEN transport must return a mapping")
                return response
            except Exception as exc:  # transport adapters may use different error types
                last_error = exc
                if attempt < self.retries:
                    self.sleep(self.backoff_seconds * (2**attempt))
        assert last_error is not None
        raise GreenUnavailableError(
            f"GREEN {method} {path} failed after {self.retries + 1} attempt(s): "
            f"{type(last_error).__name__}"
        ) from last_error

    def health(self) -> GreenHealth:
        response = self._request("GET", "/health")
        status = response.get("status")
        model = response.get("model")
        ready = status in {"ready", "ok"}
        if not ready or not isinstance(model, str):
            raise GreenUnavailableError("GREEN service is not ready")
        if model != self.model_name:
            raise GreenValidationError(
                f"GREEN service model mismatch: expected {self.model_name!r}, got {model!r}"
            )
        return GreenHealth(
            status=str(status),
            ready=True,
            model=model,
            source_commit=None,
            contract=GREEN_BATCH_CONTRACT,
            api_style="batch",
            identity_verified=False,
        )

    def score(self, reference: str, hypothesis: str) -> float:
        reference_value = _nonempty_text(reference, "reference")
        hypothesis_value = _nonempty_text(hypothesis, "hypothesis")
        key = green_cache_key(
            reference_value,
            hypothesis_value,
            model_name=self.model_name,
        )
        cached = self.cache.get(key)
        if cached is not None:
            return _unit_score(cached)

        # A process-global gate serializes GPU requests and the second lookup
        # prevents duplicate work when concurrent callers ask for the same pair.
        with _GREEN_SCORE_SEMAPHORE:
            cached = self.cache.get(key)
            if cached is not None:
                return _unit_score(cached)
            response = self._request(
                "POST",
                "/score",
                {"references": [reference_value], "hypotheses": [hypothesis_value]},
            )
            scores = response.get("scores")
            if scores is None:
                scores = response.get("green_scores")
            if not isinstance(scores, list) or len(scores) != 1:
                raise GreenValidationError(
                    "GREEN batch response must contain exactly one score"
                )
            score = _unit_score(scores[0])
            self.cache.set(key, score)
            return score


def flush_vram(torch_module: Any) -> None:
    """Release Python objects and the unused CUDA allocator cache."""

    gc.collect()
    cuda = getattr(torch_module, "cuda", None)
    if cuda is not None and cuda.is_available():
        cuda.empty_cache()


class GreenModelRuntime:
    """Serialized wrapper around the exact model contract in ``greenmetrics.py``."""

    def __init__(
        self,
        *,
        model_name: str = GREEN_MODEL_NAME,
        output_dir: str | Path = ".",
        model_factory: Callable[[str, str], Any] | None = None,
        torch_module: Any | None = None,
    ) -> None:
        self.model_name = _nonempty_text(model_name, "model_name")
        self.output_dir = str(output_dir)
        self._model_factory = model_factory
        self._torch = torch_module
        self._model: Any | None = None
        self._load_error: str | None = None
        self._load_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _default_model_factory(self, model_name: str, output_dir: str) -> Any:
        try:
            from green_score import GREEN
        except ImportError as exc:  # pragma: no cover - GPU environment-specific
            raise GreenDependencyError(
                "GREEN service requires Stanford-AIMI/GREEN (the green_score package)"
            ) from exc
        return GREEN(model_name, output_dir=output_dir)

    def load(self) -> None:
        if self.ready:
            return
        with self._load_lock:
            if self.ready:
                return
            try:
                if self._torch is None:
                    try:
                        import torch
                    except ImportError as exc:  # pragma: no cover - environment-specific
                        raise GreenDependencyError("GREEN service requires PyTorch") from exc
                    self._torch = torch
                cuda = getattr(self._torch, "cuda", None)
                cuda_available = getattr(cuda, "is_available", None)
                if not callable(cuda_available) or not cuda_available():
                    raise GreenDependencyError(
                        "GREEN model loading requires a CUDA GPU; refusing CPU loading"
                    )
                flush_vram(self._torch)
                factory = self._model_factory or self._default_model_factory
                model = factory(self.model_name, self.output_dir)
                model.batch_size = 1
                self._model = model
                self._load_error = None
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, GreenError):
                    raise
                raise GreenError(f"Unable to load GREEN model: {type(exc).__name__}") from exc

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.ready else "loading",
            "ready": self.ready,
            "model": self.model_name,
            "source_commit": GREEN_SOURCE_COMMIT,
            "contract": GREEN_SERVICE_CONTRACT,
            "error": self._load_error,
        }

    def score(self, reference: str, hypothesis: str) -> float:
        reference_value = _nonempty_text(reference, "reference")
        hypothesis_value = _nonempty_text(hypothesis, "hypothesis")
        self.load()
        assert self._model is not None and self._torch is not None
        with self._inference_lock:
            flush_vram(self._torch)
            try:
                # This intentionally mirrors greenmetrics.py exactly:
                # singleton lists, inference mode, and float(scores[0]).
                with self._torch.inference_mode():
                    result = self._model([reference_value], [hypothesis_value])
                if not isinstance(result, tuple) or len(result) < 3:
                    raise GreenValidationError("GREEN model returned an invalid result tuple")
                scores = result[2]
                try:
                    score = float(scores[0])
                except (IndexError, KeyError, TypeError, ValueError) as exc:
                    raise GreenValidationError("GREEN result has no valid scores[0]") from exc
                return _unit_score(score)
            finally:
                flush_vram(self._torch)


def create_green_app(
    *,
    runtime: GreenModelRuntime | None = None,
    model_name: str = GREEN_MODEL_NAME,
    output_dir: str | Path = ".",
) -> Any:
    """Create a FastAPI app, loading GREEN during ASGI startup."""

    try:
        from fastapi import Depends, FastAPI, Header, HTTPException
        from fastapi.concurrency import run_in_threadpool
    except ImportError as exc:  # pragma: no cover - optional server dependency
        raise GreenDependencyError("GREEN HTTP service requires fastapi") from exc

    service = runtime or GreenModelRuntime(model_name=model_name, output_dir=output_dir)
    expected_api_token = _environment_api_token()

    async def require_bearer_token(
        authorization: str | None = Header(default=None),
    ) -> None:
        if not _bearer_authorized(authorization, expected_api_token):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @asynccontextmanager
    async def lifespan(_: Any):
        await run_in_threadpool(service.load)
        yield

    app = FastAPI(title="Radiology Omni GREEN Service", lifespan=lifespan)
    app.state.green_runtime = service

    @app.get("/health", dependencies=[Depends(require_bearer_token)])
    async def health() -> dict[str, Any]:
        return service.health()

    @app.post("/score", dependencies=[Depends(require_bearer_token)])
    async def score(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            reference = _nonempty_text(payload.get("reference"), "reference")
            hypothesis = _nonempty_text(payload.get("hypothesis"), "hypothesis")
            value = await run_in_threadpool(service.score, reference, hypothesis)
        except GreenValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except GreenError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"score": value, "model": service.model_name}

    return app


def run_green_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    model_name: str = GREEN_MODEL_NAME,
    output_dir: str | Path = ".",
    log_level: str = "info",
) -> None:
    """Run the local service in the current process (suitable for Colab/A100)."""

    if not isinstance(host, str) or not host.strip():
        raise GreenValidationError("host must be a non-empty string")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise GreenValidationError("port must be an integer in [1, 65535]")
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - optional server dependency
        raise GreenDependencyError("GREEN HTTP service requires uvicorn") from exc
    app = create_green_app(model_name=model_name, output_dir=output_dir)
    uvicorn.run(app, host=host, port=port, log_level=log_level)
