"""Thread-safe, persistent token and cost accounting.

The ledger reserves a bound before a paid request: an estimated input-token
count for the request payload plus the requested output-token ceiling.  On
success, the reservation is replaced by OpenRouter's exact
``usage.total_tokens`` and native cost.  Reasoning tokens are recorded for
auditability but are never added a second time.

The input-token estimate comes from ``tiktoken``, not raw UTF-8 byte length.
A byte-count bound is mathematically safe (a BPE token can never span fewer
than one byte, so ``tokens <= bytes`` always holds) but is roughly 3-4x too
pessimistic for English/markdown text, which was observed to block native
engines (AutoResearch, Meta-Harness) from affording even one optimizer
iteration after the mandatory baseline pass, well before the stage's real
token budget was actually spent. tiktoken's ``cl100k_base`` encoding is not
DeepSeek's own tokenizer, so its count is an approximation rather than a
guaranteed bound; ``_TOKEN_ESTIMATE_SAFETY_MARGIN`` inflates it to keep a
real cushion against tokenizer mismatch while staying far tighter than raw
bytes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Mapping
from uuid import uuid4

import tiktoken


_MILLION = Decimal(1_000_000)
_JSONL_LOCK = threading.Lock()
# Not DeepSeek's own tokenizer -- see module docstring. A widely-used,
# generally available BPE encoding used as a stand-in estimate.
_TOKEN_ESTIMATE_ENCODING_NAME = "cl100k_base"
_TOKEN_ESTIMATE_SAFETY_MARGIN = 1.25
_token_estimate_encoding = tiktoken.get_encoding(_TOKEN_ESTIMATE_ENCODING_NAME)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _decimal(value: Decimal | float | int | str) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _redact(value: Any, key: str = "") -> Any:
    """Remove credentials from user-provided log metadata."""

    normalized = key.lower().replace("-", "_")
    if normalized in {"authorization", "api_key", "openrouter_api_key"} or normalized.endswith("_api_key"):
        return "[REDACTED]"
    if isinstance(value, Mapping):
        return {str(k): _redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    if isinstance(value, str) and value.startswith("sk-or-"):
        return "[REDACTED]"
    return value


def estimated_input_token_bound(value: Any) -> int:
    """Return an estimated input-token bound for a request payload.

    Uses a tiktoken encoding (see module docstring for why it is not an
    exact match for the billed model's own tokenizer) with a safety margin,
    rather than raw UTF-8 byte length, which overestimates real cost by
    roughly 3-4x for English/markdown text.
    """

    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    elif isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    token_count = len(_token_estimate_encoding.encode(text, disallowed_special=()))
    return math.ceil(token_count * _TOKEN_ESTIMATE_SAFETY_MARGIN)


class BudgetError(RuntimeError):
    """Base class for budget accounting errors."""


class BudgetExceeded(BudgetError):
    """Raised before dispatch when a request cannot fit the remaining budget."""


class BudgetAccountingError(BudgetError):
    """Raised when provider usage unexpectedly exceeds its reservation or limit."""


@dataclass(frozen=True, slots=True)
class Reservation:
    id: str
    call_type: str
    input_token_upper_bound: int
    max_output_tokens: int
    reserved_tokens: int
    reserved_cost_usd: Decimal
    metadata: Mapping[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["reserved_cost_usd"] = str(self.reserved_cost_usd)
        result["metadata"] = _redact(result["metadata"])
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Reservation":
        return cls(
            id=str(data["id"]),
            call_type=str(data["call_type"]),
            input_token_upper_bound=int(data["input_token_upper_bound"]),
            max_output_tokens=int(data["max_output_tokens"]),
            reserved_tokens=int(data["reserved_tokens"]),
            reserved_cost_usd=_decimal(data["reserved_cost_usd"]),
            metadata=dict(data.get("metadata") or {}),
            created_at=str(data.get("created_at") or _now()),
        )


class StageLedger:
    """Atomic token/USD ledger for one selection-stage or a global aggregate."""

    def __init__(
        self,
        token_limit: int,
        cost_limit_usd: Decimal | float | str,
        *,
        name: str = "stage",
        input_usd_per_million: Decimal | float | str = "0.435",
        output_usd_per_million: Decimal | float | str = "0.87",
        jsonl_path: str | Path | None = None,
    ) -> None:
        if token_limit <= 0:
            raise ValueError("token_limit must be positive")
        if _decimal(cost_limit_usd) <= 0:
            raise ValueError("cost_limit_usd must be positive")
        if _decimal(input_usd_per_million) < 0 or _decimal(output_usd_per_million) < 0:
            raise ValueError("prices cannot be negative")
        self.name = name
        self.token_limit = int(token_limit)
        self.cost_limit_usd = _decimal(cost_limit_usd)
        self.input_usd_per_million = _decimal(input_usd_per_million)
        self.output_usd_per_million = _decimal(output_usd_per_million)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._used_tokens = 0
        self._used_cost_usd = Decimal(0)
        self._completed_calls = 0
        self._rolled_back_calls = 0
        self._forfeited_calls = 0
        self._reservations: dict[str, Reservation] = {}
        self._lock = threading.RLock()

    @property
    def used_tokens(self) -> int:
        with self._lock:
            return self._used_tokens

    @property
    def used_cost_usd(self) -> Decimal:
        with self._lock:
            return self._used_cost_usd

    @property
    def reserved_tokens(self) -> int:
        with self._lock:
            return sum(item.reserved_tokens for item in self._reservations.values())

    @property
    def reserved_cost_usd(self) -> Decimal:
        with self._lock:
            return sum((item.reserved_cost_usd for item in self._reservations.values()), Decimal(0))

    @property
    def remaining_tokens(self) -> int:
        with self._lock:
            return self.token_limit - self._used_tokens - self.reserved_tokens

    @property
    def remaining_cost_usd(self) -> Decimal:
        with self._lock:
            return self.cost_limit_usd - self._used_cost_usd - self.reserved_cost_usd

    @property
    def remaining_usd(self) -> Decimal:
        """Compatibility alias used by provider-independent engine helpers."""

        return self.remaining_cost_usd

    @property
    def exhausted(self) -> bool:
        return self.remaining_tokens <= 0 or self.remaining_cost_usd <= 0

    @property
    def completed_calls(self) -> int:
        with self._lock:
            return self._completed_calls

    def estimate_cost(self, input_token_upper_bound: int, max_output_tokens: int) -> Decimal:
        if input_token_upper_bound < 0 or max_output_tokens < 0:
            raise ValueError("token values cannot be negative")
        return (
            _decimal(input_token_upper_bound) * self.input_usd_per_million
            + _decimal(max_output_tokens) * self.output_usd_per_million
        ) / _MILLION

    def affordable_output_tokens(self, input_token_upper_bound: int, requested: int) -> int:
        """Clamp an output allowance so a request can fit both remaining caps."""

        if input_token_upper_bound < 0 or requested <= 0:
            raise ValueError("input bound must be non-negative and requested output positive")
        with self._lock:
            by_tokens = self.remaining_tokens - input_token_upper_bound
            input_cost = (
                Decimal(input_token_upper_bound) * self.input_usd_per_million / _MILLION
            )
            spendable_for_output = self.remaining_cost_usd - input_cost
            if self.output_usd_per_million == 0:
                by_cost = requested if spendable_for_output >= 0 else 0
            else:
                by_cost = int(
                    max(Decimal(0), spendable_for_output)
                    * _MILLION
                    / self.output_usd_per_million
                )
            return max(0, min(int(requested), by_tokens, by_cost))

    def reserve(
        self,
        *,
        input_token_upper_bound: int,
        max_output_tokens: int,
        call_type: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> Reservation:
        if input_token_upper_bound < 0 or max_output_tokens <= 0:
            raise ValueError("input bound must be non-negative and output limit positive")
        if not call_type.strip():
            raise ValueError("call_type must not be empty")
        requested_tokens = input_token_upper_bound + max_output_tokens
        requested_cost = self.estimate_cost(input_token_upper_bound, max_output_tokens)
        with self._lock:
            if requested_tokens > self.remaining_tokens:
                raise BudgetExceeded(
                    f"{self.name}: request needs {requested_tokens:,} tokens; "
                    f"{self.remaining_tokens:,} remain"
                )
            if requested_cost > self.remaining_cost_usd:
                raise BudgetExceeded(
                    f"{self.name}: request reserves ${requested_cost}; "
                    f"${self.remaining_cost_usd} remains"
                )
            reservation = Reservation(
                id=uuid4().hex,
                call_type=call_type,
                input_token_upper_bound=input_token_upper_bound,
                max_output_tokens=max_output_tokens,
                reserved_tokens=requested_tokens,
                reserved_cost_usd=requested_cost,
                metadata=_redact(dict(metadata or {})),
            )
            self._reservations[reservation.id] = reservation
            self._append_event("reserved", reservation=reservation.to_dict())
            return reservation

    def commit(
        self,
        reservation: Reservation | str,
        usage: Any | None = None,
        *,
        total_tokens: int | None = None,
        cost_usd: Decimal | float | str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        cached_tokens: int | None = None,
        model: str | None = None,
        provider: str | None = None,
        response_id: str | None = None,
    ) -> dict[str, Any]:
        """Commit exact native usage, without adding reasoning tokens again."""

        if usage is not None:
            getter = usage.get if isinstance(usage, Mapping) else lambda key, default=None: getattr(usage, key, default)
            total_tokens = getter("total_tokens", total_tokens)
            cost_usd = getter("cost", getter("cost_usd", cost_usd))
            prompt_tokens = getter("prompt_tokens", prompt_tokens)
            completion_tokens = getter("completion_tokens", completion_tokens)
            reasoning_tokens = getter("reasoning_tokens", reasoning_tokens)
            cached_tokens = getter("cached_tokens", cached_tokens)
        if total_tokens is None or cost_usd is None:
            raise ValueError("exact total_tokens and cost_usd are required")
        actual_tokens = int(total_tokens)
        actual_cost = _decimal(cost_usd)
        if actual_tokens < 0 or actual_cost < 0:
            raise ValueError("actual usage cannot be negative")

        reservation_id = reservation.id if isinstance(reservation, Reservation) else str(reservation)
        with self._lock:
            active = self._reservations.pop(reservation_id, None)
            if active is None:
                raise KeyError(f"unknown or finalized reservation: {reservation_id}")

            self._used_tokens += actual_tokens
            self._used_cost_usd += actual_cost
            self._completed_calls += 1
            over_reservation = actual_tokens > active.reserved_tokens or actual_cost > active.reserved_cost_usd
            over_limit = self._used_tokens > self.token_limit or self._used_cost_usd > self.cost_limit_usd
            record = {
                "reservation_id": active.id,
                "call_type": active.call_type,
                "metadata": _redact(dict(active.metadata)),
                "prompt_tokens": int(prompt_tokens or 0),
                "completion_tokens": int(completion_tokens or 0),
                "reasoning_tokens": int(reasoning_tokens or 0),
                "cached_tokens": int(cached_tokens or 0),
                # This is the provider's total.  Reasoning is already represented
                # inside it and therefore is not added to this value.
                "total_tokens": actual_tokens,
                "cost_usd": str(actual_cost),
                "model": model,
                "provider": provider,
                "response_id": response_id,
                "over_reservation": over_reservation,
                "over_limit": over_limit,
            }
            self._append_event("committed", **record)
            if over_reservation or over_limit:
                raise BudgetAccountingError(
                    f"{self.name}: provider usage exceeded "
                    f"{'the reservation' if over_reservation else 'the stage limit'}; usage was recorded"
                )
            return record

    def rollback(self, reservation: Reservation | str, *, reason: str = "request_failed") -> None:
        """Release a reservation only when the request was certainly not billed."""

        reservation_id = reservation.id if isinstance(reservation, Reservation) else str(reservation)
        with self._lock:
            active = self._reservations.pop(reservation_id, None)
            if active is None:
                raise KeyError(f"unknown or finalized reservation: {reservation_id}")
            self._rolled_back_calls += 1
            self._append_event(
                "rolled_back",
                reservation_id=active.id,
                call_type=active.call_type,
                metadata=_redact(dict(active.metadata)),
                reason=reason,
            )

    def forfeit(
        self,
        reservation: Reservation | str,
        *,
        reason: str = "response_usage_unknown",
    ) -> None:
        """Conservatively charge a dispatched request whose usage is unknown.

        A timeout, broken connection, or malformed response can occur after the
        provider has generated and billed tokens. Charging the full reservation
        makes retries and runtime resumes unable to exceed the declared caps.
        """

        reservation_id = reservation.id if isinstance(reservation, Reservation) else str(reservation)
        with self._lock:
            active = self._reservations.pop(reservation_id, None)
            if active is None:
                raise KeyError(f"unknown or finalized reservation: {reservation_id}")
            self._used_tokens += active.reserved_tokens
            self._used_cost_usd += active.reserved_cost_usd
            self._forfeited_calls += 1
            self._append_event(
                "forfeited",
                reservation_id=active.id,
                call_type=active.call_type,
                metadata=_redact(dict(active.metadata)),
                total_tokens=active.reserved_tokens,
                cost_usd=str(active.reserved_cost_usd),
                reason=reason,
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": 1,
                "name": self.name,
                "token_limit": self.token_limit,
                "cost_limit_usd": str(self.cost_limit_usd),
                "input_usd_per_million": str(self.input_usd_per_million),
                "output_usd_per_million": str(self.output_usd_per_million),
                "used_tokens": self._used_tokens,
                "used_cost_usd": str(self._used_cost_usd),
                "completed_calls": self._completed_calls,
                "rolled_back_calls": self._rolled_back_calls,
                "forfeited_calls": self._forfeited_calls,
                "reservations": [item.to_dict() for item in self._reservations.values()],
                "created_at": _now(),
            }

    def restore(self, snapshot: Mapping[str, Any], *, release_inflight: bool = True) -> None:
        """Restore counters; stale in-flight reservations are released by default."""

        if int(snapshot.get("version", 0)) != 1:
            raise ValueError("unsupported ledger snapshot version")
        if int(snapshot["token_limit"]) != self.token_limit:
            raise ValueError("snapshot token limit does not match ledger")
        if _decimal(snapshot["cost_limit_usd"]) != self.cost_limit_usd:
            raise ValueError("snapshot cost limit does not match ledger")
        with self._lock:
            self._used_tokens = int(snapshot.get("used_tokens", 0))
            self._used_cost_usd = _decimal(snapshot.get("used_cost_usd", 0))
            self._completed_calls = int(snapshot.get("completed_calls", 0))
            self._rolled_back_calls = int(snapshot.get("rolled_back_calls", 0))
            self._forfeited_calls = int(snapshot.get("forfeited_calls", 0))
            restored = {
                item.id: item
                for item in (Reservation.from_dict(raw) for raw in snapshot.get("reservations", []))
            }
            if release_inflight:
                self._rolled_back_calls += len(restored)
                self._reservations = {}
            else:
                self._reservations = restored
            if self._used_tokens > self.token_limit or self._used_cost_usd > self.cost_limit_usd:
                raise BudgetAccountingError("snapshot already exceeds its budget")

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Mapping[str, Any],
        *,
        jsonl_path: str | Path | None = None,
        release_inflight: bool = True,
    ) -> "StageLedger":
        ledger = cls(
            token_limit=int(snapshot["token_limit"]),
            cost_limit_usd=snapshot["cost_limit_usd"],
            name=str(snapshot.get("name") or "stage"),
            input_usd_per_million=snapshot.get("input_usd_per_million", "0.435"),
            output_usd_per_million=snapshot.get("output_usd_per_million", "0.87"),
            jsonl_path=jsonl_path,
        )
        ledger.restore(snapshot, release_inflight=release_inflight)
        return ledger

    def _append_event(self, status: str, **fields: Any) -> None:
        if self.jsonl_path is None:
            return
        event = {
            "timestamp": _now(),
            "ledger": self.name,
            "status": status,
            **_redact(fields),
        }
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(event, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
        # Different stage ledgers intentionally share one run-level JSONL.  A
        # module-wide lock keeps their records from interleaving in parallel
        # Phase-1 threads.
        with _JSONL_LOCK:
            with self.jsonl_path.open("a", encoding="utf-8", newline="") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())


TokenBudgetLedger = StageLedger


__all__ = [
    "BudgetAccountingError",
    "BudgetError",
    "BudgetExceeded",
    "Reservation",
    "StageLedger",
    "TokenBudgetLedger",
    "estimated_input_token_bound",
]
