"""Record a validated implementation-only migration for resumable Omni runs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from radiology_omni.checkpoint import atomic_write_json, read_json
from radiology_omni.config import PipelineConfig
from radiology_omni.runner import _identity_digest, _identity_payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-base", type=Path, required=True)
    parser.add_argument("--expected-old-digest", required=True)
    parser.add_argument("--changed-file", action="append", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()

    workspace = args.workspace_root.resolve()
    dataset_root = args.dataset_root.resolve()
    config_payload = json.loads(args.config.resolve().read_text(encoding="utf-8"))
    config = PipelineConfig.from_dict(config_payload)
    new_identity = _identity_payload(workspace, dataset_root, config)
    new_digest = _identity_digest(new_identity)
    changed_files = sorted(set(args.changed_file))

    manifests = sorted(args.output_base.resolve().glob("*/run_manifest.json"))
    if not manifests:
        raise RuntimeError("No run manifests found to migrate")

    migrated = 0
    for manifest_path in manifests:
        manifest = read_json(manifest_path)
        old_digest = str(manifest.get("identity_sha256") or "")
        if old_digest == new_digest:
            print(f"IDENTITY_ALREADY_CURRENT {manifest_path.parent.name} {new_digest}")
            continue
        if old_digest != args.expected_old_digest:
            raise RuntimeError(
                f"Unexpected identity for {manifest_path}: {old_digest}; "
                f"expected {args.expected_old_digest}"
            )

        old_identity = dict(manifest.get("identity") or {})
        old_impl = dict(old_identity.get("implementation_files") or {})
        new_impl = dict(new_identity.get("implementation_files") or {})
        actual_changes = sorted(
            key for key in set(old_impl) | set(new_impl) if old_impl.get(key) != new_impl.get(key)
        )
        if actual_changes != changed_files:
            raise RuntimeError(
                f"Implementation delta is {actual_changes}, not declared {changed_files}"
            )
        for field in ("method", "config", "gepa_commit", "legacy_metric_provenance", "dataset_files"):
            if old_identity.get(field) != new_identity.get(field):
                raise RuntimeError(f"Migration changed immutable non-implementation field: {field}")

        migration = {
            "migrated_at": datetime.now(timezone.utc).isoformat(),
            "old_identity_sha256": old_digest,
            "new_identity_sha256": new_digest,
            "changed_files": changed_files,
            "old_file_sha256": {key: old_impl.get(key) for key in changed_files},
            "new_file_sha256": {key: new_impl.get(key) for key in changed_files},
            "reason": args.reason,
            "validation": args.validation,
        }
        history = list(manifest.get("implementation_migrations") or [])
        history.append(migration)
        manifest["implementation_migrations"] = history
        manifest["identity"] = new_identity
        manifest["identity_sha256"] = new_digest
        atomic_write_json(manifest_path, manifest)
        migrated += 1
        print(f"IDENTITY_MIGRATED {manifest_path.parent.name} {old_digest} -> {new_digest}")

    print(f"IDENTITY_MIGRATION_COMPLETE migrated={migrated} total={len(manifests)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
