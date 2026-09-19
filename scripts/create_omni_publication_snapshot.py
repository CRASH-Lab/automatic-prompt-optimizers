"""Write a SHA-256 manifest for the publishable branch working tree."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


def repository_paths(repo: Path, exclusions: set[str]) -> list[str]:
    process = subprocess.run(
        ["git", "ls-files", "--cached"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    paths: list[str] = []
    for raw in process.stdout.splitlines():
        relative = raw.strip().replace("\\", "/")
        if not relative or relative in exclusions:
            continue
        paths.append(relative)
    return sorted(paths)


def index_payload(repo: Path, relative: str) -> bytes:
    """Return the exact normalized bytes staged for the next commit."""

    process = subprocess.run(
        ["git", "show", f":{relative}"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    return process.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/omni_4m_20260805/OMNI_PUBLICATION_SNAPSHOT.json"),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output if args.output.is_absolute() else repo / args.output
    output = output.resolve()
    relative_output = output.relative_to(repo).as_posix()
    files = repository_paths(repo, {relative_output})
    entries = []
    total_bytes = 0
    for relative in files:
        payload = index_payload(repo, relative)
        total_bytes += len(payload)
        entries.append(
            {
                "path": relative,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    stats_path = repo / "results/omni_4m_20260805/stats/omni_campaign_stats.json"
    campaign = json.loads(stats_path.read_text(encoding="utf-8"))
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "All tracked or publishable unignored files on the omni-prompts branch, excluding this manifest itself.",
        "branch": "omni-prompts",
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "campaign_source_identity_sha256": campaign["source_identity_sha256"],
        "optimizer_tokens": campaign["optimizer_budget_accounting"]["charged_tokens"],
        "optimizer_usd": campaign["optimizer_budget_accounting"]["charged_usd"],
        "conservative_all_in_openrouter_tokens": campaign["all_openrouter_accounting"][
            "conservative_tokens_including_unknown_rerank_dispatches"
        ],
        "conservative_all_in_openrouter_usd": campaign["all_openrouter_accounting"][
            "conservative_usd_including_unknown_rerank_dispatches"
        ],
        "files": entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    temporary.replace(output)
    print(
        f"OMNI_PUBLICATION_SNAPSHOT_OK files={len(entries)} bytes={total_bytes} "
        f"output={output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
