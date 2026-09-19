"""Strict, side-effect-free loading of the radiology optimization data.

Only the eight checked-in training selections are accepted here.  Test data is
deliberately outside this module's API so an optimizer cannot accidentally
include sealed examples by passing a different path.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


EXPECTED_SELECTIONS: tuple[str, ...] = (
    "CTH_R1",
    "CTH_R2",
    "CTH_R3",
    "CTH_R4",
    "CXR_R1",
    "CXR_R2",
    "CXR_R3",
    "CXR_R4",
)
EXPECTED_EXAMPLES_PER_SELECTION = 20
_REQUIRED_FIELDS = ("record_id", "modality", "radiologist", "keywords", "report")


class DatasetError(ValueError):
    """Raised when the optimization dataset violates its declared contract."""


class TestDataAccessError(DatasetError):
    """Raised when code attempts to load a sealed test-data path."""

    __test__ = False


@dataclass(frozen=True, slots=True)
class Example:
    """One input/reference pair, independent of any optimizer framework."""

    record_id: str
    modality: str
    radiologist: str
    keywords: str
    report: str

    @property
    def reference_report(self) -> str:
        """An explicit alias useful at metric boundaries."""

        return self.report


@dataclass(frozen=True, slots=True)
class Selection:
    """A named collection of examples optimized as one prompt."""

    name: str
    modality: str
    radiologist: str
    examples: tuple[Example, ...]

    def __len__(self) -> int:
        return len(self.examples)


def _reject_test_path(path: Path) -> None:
    if any(part.casefold() == "test" for part in path.parts):
        raise TestDataAccessError(f"Refusing to load sealed test data: {path}")


def _required_text(record: Mapping[str, Any], field: str, *, path: Path, line: int) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{path}:{line}: {field!r} must be a non-empty string")
    return value.strip()


def load_jsonl(path: str | Path) -> tuple[Example, ...]:
    """Load one training JSONL file after enforcing the sealed-test boundary."""

    source = Path(path)
    _reject_test_path(source)
    if not source.name.casefold().endswith("_train.jsonl"):
        raise DatasetError(f"Expected a *_train.jsonl file, got: {source}")
    if not source.is_file():
        raise DatasetError(f"Training JSONL file does not exist: {source}")

    examples: list[Example] = []
    seen_ids: set[str] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                raise DatasetError(f"{source}:{line_number}: blank JSONL records are not allowed")
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{source}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, Mapping):
                raise DatasetError(f"{source}:{line_number}: each record must be a JSON object")
            missing = [field for field in _REQUIRED_FIELDS if field not in record]
            if missing:
                raise DatasetError(f"{source}:{line_number}: missing fields: {', '.join(missing)}")

            example = Example(
                record_id=_required_text(record, "record_id", path=source, line=line_number),
                modality=_required_text(record, "modality", path=source, line=line_number),
                radiologist=_required_text(record, "radiologist", path=source, line=line_number),
                keywords=_required_text(record, "keywords", path=source, line=line_number),
                report=_required_text(record, "report", path=source, line=line_number),
            )
            if "_test_" in example.record_id.casefold():
                raise TestDataAccessError(
                    f"{source}:{line_number}: record_id identifies sealed test data"
                )
            if example.record_id in seen_ids:
                raise DatasetError(
                    f"{source}:{line_number}: duplicate record_id {example.record_id!r}"
                )
            seen_ids.add(example.record_id)
            examples.append(example)

    if not examples:
        raise DatasetError(f"Training JSONL file is empty: {source}")
    return tuple(examples)


def _selection_path(dataset_root: Path, selection_name: str) -> Path:
    modality, radiologist = selection_name.split("_", maxsplit=1)
    return dataset_root / modality / "train" / radiologist / f"{radiologist}_train.jsonl"


def load_training_selections(
    dataset_root: str | Path,
    *,
    expected_examples_per_selection: int | None = EXPECTED_EXAMPLES_PER_SELECTION,
) -> dict[str, Selection]:
    """Load the exact eight CTH/CXR training selections in stable order.

    The returned dictionary preserves :data:`EXPECTED_SELECTIONS` order.  An
    unexpected ninth training file is treated as a configuration error instead
    of being silently folded into the experiment.
    """

    root = Path(dataset_root)
    _reject_test_path(root)
    if not root.is_dir():
        raise DatasetError(f"Dataset root does not exist: {root}")

    expected_paths = {_selection_path(root, name).resolve() for name in EXPECTED_SELECTIONS}
    discovered_paths = {path.resolve() for path in root.rglob("*_train.jsonl") if path.is_file()}
    if discovered_paths != expected_paths:
        missing = sorted(str(path) for path in expected_paths - discovered_paths)
        extra = sorted(str(path) for path in discovered_paths - expected_paths)
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"unexpected={extra}")
        raise DatasetError("Expected exactly eight training selections; " + "; ".join(details))

    selections: dict[str, Selection] = {}
    all_record_ids: set[str] = set()
    for selection_name in EXPECTED_SELECTIONS:
        modality, radiologist = selection_name.split("_", maxsplit=1)
        examples = load_jsonl(_selection_path(root, selection_name))
        if expected_examples_per_selection is not None and len(examples) != expected_examples_per_selection:
            raise DatasetError(
                f"{selection_name} contains {len(examples)} examples; "
                f"expected {expected_examples_per_selection}"
            )
        for example in examples:
            if example.modality != modality or example.radiologist != radiologist:
                raise DatasetError(
                    f"{selection_name}: record {example.record_id!r} has "
                    f"modality/radiologist {example.modality!r}/{example.radiologist!r}"
                )
            if example.record_id in all_record_ids:
                raise DatasetError(f"Duplicate record_id across selections: {example.record_id!r}")
            all_record_ids.add(example.record_id)
        selections[selection_name] = Selection(
            name=selection_name,
            modality=modality,
            radiologist=radiologist,
            examples=examples,
        )

    return selections


def load_default_training_selections(
    workspace_root: str | Path,
) -> dict[str, Selection]:
    """Load ``<workspace_root>/dataset_jsonl`` using the strict contract."""

    return load_training_selections(Path(workspace_root) / "dataset_jsonl")
