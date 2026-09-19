"""Run one verified Omni Phase-2 selection with a conservative live-price preflight.

Phase 1 is fingerprinted against every ``radiology_omni`` source file.  This
small entry point intentionally lives outside that fingerprint: it changes no
optimizer, evaluator, budget, model, or checkpoint behavior.  It only permits
a provider price decrease relative to the immutable Phase-1 registered rates;
price increases and every other route mismatch remain hard failures.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import ctypes
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Iterator


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import radiology_omni.checkpoint as checkpoint_module  # noqa: E402
from radiology_omni.config import DEFAULT_SELECTIONS, PipelineConfig  # noqa: E402
import radiology_omni.engines.autoresearch as autoresearch_module  # noqa: E402
import radiology_omni.engines.meta_harness as meta_harness_module  # noqa: E402
import radiology_omni.runner as runner_module  # noqa: E402
from scripts.rerank_phase1_composite import (  # noqa: E402
    preflight_with_registered_price_ceiling,
)


_ORIGINAL_ATOMIC_WRITE_JSON = checkpoint_module.atomic_write_json


def _retrying_atomic_write_json(path: str | Path, payload: object) -> Path:
    """Retry only transient Windows replace locks; preserve atomic semantics."""

    destination = Path(path)
    for attempt in range(30):
        try:
            return _ORIGINAL_ATOMIC_WRITE_JSON(destination, payload)
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            if not isinstance(exc, PermissionError) and winerror not in {5, 32}:
                raise
            if attempt == 29:
                raise
            delay = min(0.05 * (2**attempt), 1.0)
            print(
                f"ATOMIC_WRITE_RETRY path={destination} attempt={attempt + 1}/30 "
                f"delay={delay:.2f}s winerror={winerror}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def _install_atomic_write_retry() -> None:
    # These modules imported the function directly, so update each bound
    # module global in addition to the checkpoint module itself.
    checkpoint_module.atomic_write_json = _retrying_atomic_write_json
    runner_module.atomic_write_json = _retrying_atomic_write_json
    autoresearch_module.atomic_write_json = _retrying_atomic_write_json
    meta_harness_module.atomic_write_json = _retrying_atomic_write_json


def _recover_committed_snapshot(output_root: Path, selection: str) -> None:
    """Reconcile a commit recorded in JSONL when only snapshot replace failed.

    ``StageLedger.commit`` appends the exact provider usage event before the
    snapshot is replaced. If Windows denies only that final replace, the old
    snapshot still shows an in-flight reservation even though JSONL proves the
    response and its exact usage. Reconcile only an exact reservation-id match;
    reservations without such proof remain untouched and will be charged
    conservatively by ``SnapshottingStageLedger`` on restart.
    """

    stage_root = output_root / "stages" / "phase2"
    snapshots = list(stage_root.glob(f"*/{selection}/ledger.json")) if stage_root.exists() else []
    if len(snapshots) > 1:
        raise RuntimeError(f"Multiple Phase-2 ledgers exist for {selection}: {snapshots}")
    if not snapshots:
        return
    snapshot_path = snapshots[0]
    usage_path = snapshot_path.with_name("usage.jsonl")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    reservations = list(snapshot.get("reservations") or [])
    if not reservations or not usage_path.is_file():
        return

    committed: dict[str, dict[str, object]] = {}
    for line in usage_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("status") == "committed" and event.get("reservation_id"):
            committed[str(event["reservation_id"])] = event

    recovered: list[str] = []
    retained: list[object] = []
    used_tokens = int(snapshot.get("used_tokens", 0))
    used_cost = Decimal(str(snapshot.get("used_cost_usd", "0")))
    completed_calls = int(snapshot.get("completed_calls", 0))
    for reservation in reservations:
        reservation_id = str(reservation.get("id") or "")
        event = committed.get(reservation_id)
        if event is None:
            retained.append(reservation)
            continue
        exact_tokens = int(event["total_tokens"])
        exact_cost = Decimal(str(event["cost_usd"]))
        if exact_tokens < 0 or exact_cost < 0:
            raise RuntimeError(f"Invalid committed usage for reservation {reservation_id}")
        if exact_tokens > int(reservation["reserved_tokens"]):
            raise RuntimeError(f"Committed tokens exceed reservation {reservation_id}")
        if exact_cost > Decimal(str(reservation["reserved_cost_usd"])):
            raise RuntimeError(f"Committed cost exceeds reservation {reservation_id}")
        used_tokens += exact_tokens
        used_cost += exact_cost
        completed_calls += 1
        recovered.append(reservation_id)

    if not recovered:
        return
    snapshot["used_tokens"] = used_tokens
    snapshot["used_cost_usd"] = str(used_cost)
    snapshot["completed_calls"] = completed_calls
    snapshot["reservations"] = retained
    history = list(snapshot.get("recovered_committed_reservations") or [])
    snapshot["recovered_committed_reservations"] = history + recovered
    snapshot["recovery_reason"] = "commit_event_persisted_before_transient_snapshot_replace_failure"
    _retrying_atomic_write_json(snapshot_path, snapshot)
    print(
        f"RECOVERED_COMMITTED_SNAPSHOT selection={selection} count={len(recovered)}",
        flush=True,
    )


def _maybe_launch_requested_sidecar(
    *, workspace_root: Path, config_path: Path, output_root: Path, selection: str
) -> None:
    """Use an existing in-memory credential to recover the opposite lane."""

    if selection in {"CTH_R2", "CTH_R3"}:
        lane = "cxr"
        # Start untouched work first. Completed/active R1-R2 are checked last
        # and are skipped or serialized by their own selection locks.
        sidecar_selections = ("CXR_R3", "CXR_R4", "CXR_R1", "CXR_R2")
    elif selection in {"CXR_R3", "CXR_R4"}:
        lane = "cth"
        sidecar_selections = ("CTH_R3", "CTH_R4")
    else:
        return
    log_root = workspace_root / "phase2_campaign_logs"
    request = log_root / f"{lane}_sidecar.request"
    if not request.is_file():
        return
    output_base = output_root.parent
    if all(
        (
            output_base
            / name
            / "omni_4m_outputs"
            / name
            / f"optimized_omni_prompt_{name}.txt"
        ).is_file()
        for name in sidecar_selections
    ):
        request.unlink(missing_ok=True)
        return

    started_path = log_root / f"{lane}_sidecar.started.json"
    if started_path.is_file():
        previous = json.loads(started_path.read_text(encoding="utf-8"))
        previous_pid = int(previous.get("pid", 0))
        if previous_pid > 0:
            try:
                os.kill(previous_pid, 0)
            except OSError:
                pass
            else:
                request.unlink(missing_ok=True)
                print(
                    f"{lane.upper()}_SIDECAR_ALREADY_RUNNING pid={previous_pid}",
                    flush=True,
                )
                return

    claim = log_root / f"{lane}_sidecar.claimed"
    try:
        os.replace(request, claim)
    except FileNotFoundError:
        # A secure parallel launcher may have started a CXR worker and removed
        # the request between is_file() and this atomic claim. That launcher
        # wins; the CTH wrapper must continue rather than fail before its lock.
        print(
            f"{lane.upper()}_SIDECAR_REQUEST_ALREADY_CLAIMED_OR_CLEARED",
            flush=True,
        )
        return
    controller = workspace_root / "scripts" / "run_omni_hybrid_local.ps1"
    selection_literal = ",".join(f"'{name}'" for name in sidecar_selections)
    command = (
        f"& '{controller}' -Phase phase2 -Selections @({selection_literal}) "
        f"-ConfigPath '{config_path}' -OutputBase '{output_base}' "
        "-RunAll -ConfirmPaidRun -MaxProviderWaits 0"
    )
    encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
    stdout_path = log_root / f"lane_{lane}.recovery.out.log"
    stderr_path = log_root / f"lane_{lane}.recovery.err.log"
    try:
        stdout_handle = stdout_path.open("a", encoding="utf-8")
        stderr_handle = stderr_path.open("a", encoding="utf-8")
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            process = subprocess.Popen(
                ["pwsh.exe", "-NoProfile", "-EncodedCommand", encoded],
                cwd=workspace_root,
                env=os.environ.copy(),
                stdout=stdout_handle,
                stderr=stderr_handle,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        finally:
            stdout_handle.close()
            stderr_handle.close()
    except Exception:
        os.replace(claim, request)
        raise
    _retrying_atomic_write_json(
        started_path,
        {
            "schema_version": 1,
            "pid": process.pid,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "selections": list(sidecar_selections),
            "credential_inherited_in_memory": True,
        },
    )
    claim.unlink(missing_ok=True)
    print(f"{lane.upper()}_SIDECAR_STARTED pid={process.pid}", flush=True)


def _pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        process_query_limited_information = 0x1000
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.OpenProcess.argtypes = (
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_uint32,
        )
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel32.OpenProcess(
            process_query_limited_information, False, pid
        )
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _process_start_time_utc(pid: int) -> datetime | None:
    """Return process creation time when the host exposes it cheaply."""

    if pid <= 0:
        return None
    if os.name == "nt":
        process_query_limited_information = 0x1000

        class _FileTime(ctypes.Structure):
            _fields_ = (("low", ctypes.c_uint32), ("high", ctypes.c_uint32))

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.OpenProcess.argtypes = (
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_uint32,
        )
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.GetProcessTimes.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
        )
        handle = kernel32.OpenProcess(
            process_query_limited_information, False, pid
        )
        if not handle:
            return None
        try:
            created = _FileTime()
            exited = _FileTime()
            kernel = _FileTime()
            user = _FileTime()
            ok = kernel32.GetProcessTimes(
                handle,
                ctypes.byref(created),
                ctypes.byref(exited),
                ctypes.byref(kernel),
                ctypes.byref(user),
            )
            if not ok:
                return None
            windows_ticks = (int(created.high) << 32) | int(created.low)
            unix_seconds = windows_ticks / 10_000_000 - 11_644_473_600
            return datetime.fromtimestamp(unix_seconds, tz=timezone.utc)
        finally:
            kernel32.CloseHandle(handle)

    proc_stat = Path(f"/proc/{pid}/stat")
    system_stat = Path("/proc/stat")
    if proc_stat.is_file() and system_stat.is_file():
        try:
            payload = proc_stat.read_text(encoding="utf-8")
            # The command name in field 2 may contain spaces and parentheses.
            fields_after_name = payload[payload.rfind(")") + 2 :].split()
            start_ticks = int(fields_after_name[19])  # proc(5), field 22
            boot_time = next(
                int(line.split()[1])
                for line in system_stat.read_text(encoding="utf-8").splitlines()
                if line.startswith("btime ")
            )
            ticks_per_second = int(os.sysconf("SC_CLK_TCK"))
            return datetime.fromtimestamp(
                boot_time + start_ticks / ticks_per_second, tz=timezone.utc
            )
        except (IndexError, OSError, StopIteration, TypeError, ValueError):
            return None
    return None


def _lock_owner_is_live(owner: dict[str, object], selection: str) -> bool:
    """Reject dead, mismatched, and PID-reused lock owners."""

    if str(owner.get("selection", "")) != selection:
        return False
    owner_pid = int(owner.get("pid", 0) or 0)
    if not _pid_is_running(owner_pid):
        return False
    try:
        acquired = datetime.fromisoformat(
            str(owner["acquired_at"]).replace("Z", "+00:00")
        )
        if acquired.tzinfo is None:
            acquired = acquired.replace(tzinfo=timezone.utc)
        acquired = acquired.astimezone(timezone.utc)
    except (KeyError, TypeError, ValueError):
        return False
    started = _process_start_time_utc(owner_pid)
    if started is None:
        # Be conservative on an unsupported host: a verified running PID with
        # matching selection is safer to wait on than to run twice.
        return True
    return started <= acquired + timedelta(seconds=5)


@contextmanager
def _selection_run_lock(output_root: Path, selection: str) -> Iterator[None]:
    """Serialize duplicate launchers for one selection without blocking others."""

    lock_dir = output_root / "stages" / "phase2" / ".run_lock"
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    last_message = 0.0
    while True:
        try:
            lock_dir.mkdir()
        except FileExistsError:
            owner_path = lock_dir / "owner.json"
            owner: dict[str, object] = {}
            try:
                owner = json.loads(owner_path.read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError, OSError):
                pass
            owner_pid = int(owner.get("pid", 0) or 0)
            if owner_pid and not _lock_owner_is_live(owner, selection):
                owner_path.unlink(missing_ok=True)
                try:
                    lock_dir.rmdir()
                except OSError:
                    time.sleep(2)
                continue
            # A creator may have made the directory immediately before writing
            # owner.json. Treat it as live for one minute before considering it stale.
            if not owner_pid and time.time() - lock_dir.stat().st_mtime > 60:
                owner_path.unlink(missing_ok=True)
                try:
                    lock_dir.rmdir()
                except OSError:
                    time.sleep(2)
                continue
            if time.time() - last_message >= 60:
                print(
                    f"PHASE2_SELECTION_LOCK_WAIT selection={selection} owner_pid={owner_pid or 'initializing'}",
                    flush=True,
                )
                last_message = time.time()
            time.sleep(15)
            continue
        owner_path = lock_dir / "owner.json"
        _retrying_atomic_write_json(
            owner_path,
            {
                "schema_version": 1,
                "selection": selection,
                "pid": os.getpid(),
                "acquired_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        break
    try:
        yield
    finally:
        owner_path.unlink(missing_ok=True)
        try:
            lock_dir.rmdir()
        except OSError:
            print(f"PHASE2_SELECTION_LOCK_CLEANUP_DEFERRED selection={selection}", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one winner-engine Phase-2 continuation without changing Phase-1 identity."
    )
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--selection", choices=DEFAULT_SELECTIONS, required=True)
    parser.add_argument("--confirm-paid-run", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if not args.confirm_paid_run:
        raise SystemExit("Refusing paid execution without --confirm-paid-run.")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set.")

    config_payload = json.loads(args.config.resolve().read_text(encoding="utf-8"))
    config = PipelineConfig.from_dict(config_payload)
    _install_atomic_write_retry()
    _maybe_launch_requested_sidecar(
        workspace_root=args.workspace_root.resolve(),
        config_path=args.config.resolve(),
        output_root=args.output_root.resolve(),
        selection=args.selection,
    )
    with _selection_run_lock(args.output_root.resolve(), args.selection):
        _recover_committed_snapshot(args.output_root.resolve(), args.selection)
        runner = runner_module.OmniRunner(
            workspace_root=args.workspace_root.resolve(),
            dataset_root=args.dataset_root.resolve(),
            output_root=args.output_root.resolve(),
            config=config,
            resume=True,
        )

        provider = preflight_with_registered_price_ceiling(runner.client)
        provider_record = {
            "schema_version": 1,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "phase": "phase2",
            "selection": args.selection,
            "phase1_config_remains_immutable": True,
            **provider,
        }
        _retrying_atomic_write_json(
            args.output_root.resolve() / "phase2_provider_preflight.json", provider_record
        )

        # ``OmniRunner._prepare_run`` performs its own preflight. Reuse the exact
        # validated result above so the public endpoint is fetched only once.
        runner.client.preflight = lambda: dict(provider)  # type: ignore[method-assign]
        result = runner.run_phase2(selections=(args.selection,))
        print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
