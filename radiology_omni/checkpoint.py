"""Small atomic JSON/checkpoint primitives used by every engine."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePath
import tempfile
from typing import Any, Mapping


_MISSING = object()


def _redact(value: Any, key: str = "") -> Any:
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


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Durably replace a JSON file without exposing a partial checkpoint."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _redact(payload)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(destination.parent), prefix=f".{destination.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(sanitized, handle, ensure_ascii=False, indent=2, sort_keys=True, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        try:
            temporary.unlink(missing_ok=True)
        finally:
            raise
    return destination


def read_json(path: str | Path, default: Any = _MISSING) -> Any:
    source = Path(path)
    if not source.exists():
        if default is _MISSING:
            raise FileNotFoundError(source)
        return default
    with source.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _safe_relative(value: str | Path) -> Path:
    pure = PurePath(value)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise ValueError(f"checkpoint name must be a safe relative path: {value!s}")
    if not pure.parts:
        raise ValueError("checkpoint name must not be empty")
    return Path(*pure.parts)


class CheckpointStore:
    """Namespaced JSON checkpoints and idempotent completion markers."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, name: str | Path) -> Path:
        return self.root / _safe_relative(name)

    def save(self, name: str | Path, payload: Any) -> Path:
        relative = _safe_relative(name)
        if relative.suffix.lower() != ".json":
            relative = relative.with_suffix(".json")
        return atomic_write_json(self.root / relative, payload)

    def load(self, name: str | Path, default: Any = _MISSING) -> Any:
        relative = _safe_relative(name)
        if relative.suffix.lower() != ".json":
            relative = relative.with_suffix(".json")
        return read_json(self.root / relative, default)

    def marker_path(self, stage: str | Path) -> Path:
        relative = _safe_relative(stage)
        return (self.root / ".complete" / relative).with_suffix(".json")

    def mark_complete(
        self,
        stage: str | Path,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        marker = {
            "stage": str(_safe_relative(stage)).replace("\\", "/"),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "metadata": dict(metadata or {}),
        }
        return atomic_write_json(self.marker_path(stage), marker)

    def is_complete(self, stage: str | Path) -> bool:
        return self.marker_path(stage).is_file()

    def completion(self, stage: str | Path, default: Any = None) -> Any:
        return read_json(self.marker_path(stage), default)


__all__ = ["CheckpointStore", "atomic_write_json", "read_json"]
