#!/usr/bin/env python3
"""Explicitly amend a paused pilot's runtime identity after a recorded T4 move.

This is a narrowly scoped metadata migration, not a training command. The pilot
must have exactly its first three train jobs complete, its remaining three train
jobs pending, and all seven evaluations pending. All absolute paths must already
exist at the destination; this program never copies or rewrites model artifacts.

Generate --new-plan with the unchanged pilot runner's --dry-run on the new
runtime, using the original arguments and absolute paths. By default this script
only validates and prints the proposed amendment. --apply is required to write.
By default only runtime.git_commit, hardware.platform and GPU UUID may differ.
GPU model, driver, VRAM, CPU count, machine architecture and every other plan
field must match exactly. --acknowledge-cpu-8-to-2 permits one explicit CPU
allocation exception: exactly 8 source CPUs to 2 destination CPUs. It does not
claim identical hardware or bitwise GPU PPO reproduction. Other differences are
rejected for explicit review.

Example:
    python scripts/migrate_failure_replay_pilot.py --pilot-root /original/pilot \
        --new-plan /tmp/new-plan.json --reason 'Original GPU is occupied' \
        --source-runtime original-id --destination-runtime replacement-id

After reviewing the proposal, repeat with --apply. The unchanged runner can then
be invoked separately with --resume-work. This script never invokes it.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

from run_failure_replay_pilot import (
    PilotError,
    atomic_json,
    canonical_sha,
    file_sha,
    plan_sha,
    verify_artifacts,
    verify_inputs,
)


class MigrationError(RuntimeError):
    """The proposed move exceeds the narrowly authorized amendment."""


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_stable(path: Path) -> tuple[dict, bytes]:
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size, after.st_mtime_ns, after.st_ino
    ):
        raise MigrationError(f"Input changed while being read: {path}")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise MigrationError(f"Expected a JSON object: {path}")
    return data, raw


def differences(before, after, path=()) -> list[dict]:
    """Type-sensitive JSON differences; do not equate True with 1."""
    if type(before) is not type(after):
        return [{"path": list(path), "before": before, "after": after}]
    if isinstance(before, dict):
        result = []
        for key in sorted(set(before) | set(after)):
            if key not in before or key not in after:
                result.append({"path": list(path + (key,)), "before": before.get(key),
                               "after": after.get(key), "missing_before": key not in before,
                               "missing_after": key not in after})
            else:
                result.extend(differences(before[key], after[key], path + (key,)))
        return result
    if isinstance(before, list):
        if len(before) != len(after):
            return [{"path": list(path), "before": before, "after": after}]
        return [change for idx, (old, new) in enumerate(zip(before, after))
                for change in differences(old, new, path + (idx,))]
    if before != after:
        return [{"path": list(path), "before": before, "after": after}]
    return []


def allowed_change(change: dict, acknowledge_cpu_8_to_2: bool = False) -> bool:
    if change.get("missing_before") or change.get("missing_after"):
        return False
    path = tuple(change["path"])
    if path == ("runtime", "hardware", "cpu_count"):
        return (acknowledge_cpu_8_to_2 and type(change["before"]) is int
                and type(change["after"]) is int and change["before"] == 8 and change["after"] == 2)
    return (path in {("runtime", "git_commit"), ("runtime", "hardware", "platform")}
            or (len(path) == 5 and path[:3] == ("runtime", "hardware", "gpus")
                and type(path[3]) is int and path[4] == "uuid"))


def validate_hardware(old: dict, new: dict, acknowledge_cpu_8_to_2: bool = False) -> dict:
    required = {"platform", "machine", "cpu_count", "gpus"}
    gpu_required = {"index", "name", "uuid", "memory_total_mib", "driver_version"}
    for label, hardware in (("source", old), ("destination", new)):
        if set(hardware) != required:
            raise MigrationError(f"{label} hardware has missing or unexpected fields")
        if (not isinstance(hardware["gpus"], list) or len(hardware["gpus"]) != 1
                or set(hardware["gpus"][0]) != gpu_required):
            raise MigrationError(f"{label} runtime must record exactly one GPU with full inventory")
        if (type(hardware["cpu_count"]) is not int or hardware["cpu_count"] <= 0
                or not isinstance(hardware["platform"], str) or not hardware["platform"]
                or not isinstance(hardware["machine"], str) or not hardware["machine"]):
            raise MigrationError(f"{label} runtime has invalid CPU/platform metadata")
        gpu = hardware["gpus"][0]
        if any(not isinstance(gpu[key], str) or not gpu[key] for key in gpu_required):
            raise MigrationError(f"{label} GPU metadata must contain nonempty strings")
        if "t4" not in gpu["name"].lower():
            raise MigrationError("This amendment is restricted to the recorded T4 pilot")
    fields = {
        "gpu_count": (len(old["gpus"]), len(new["gpus"])),
        "machine": (old["machine"], new["machine"]),
        "cpu_count": (old["cpu_count"], new["cpu_count"]),
        **{f"gpu_{key}": (old["gpus"][0][key], new["gpus"][0][key])
           for key in ("index", "name", "memory_total_mib", "driver_version")},
    }
    cpu_exception = (acknowledge_cpu_8_to_2 and old["cpu_count"] == 8 and new["cpu_count"] == 2)
    if acknowledge_cpu_8_to_2 and not cpu_exception:
        raise MigrationError("--acknowledge-cpu-8-to-2 is valid only for exactly 8 source CPUs to 2 destination CPUs")
    if cpu_exception:
        fields.pop("cpu_count")
    failed = {key: {"before": pair[0], "after": pair[1]}
              for key, pair in fields.items() if type(pair[0]) is not type(pair[1]) or pair[0] != pair[1]}
    if failed:
        raise MigrationError(f"Hardware is not the same recorded specification: {json.dumps(failed)}")
    return {
        "unchanged_hardware_checks": {key: pair[0] for key, pair in fields.items()},
        "cpu_allocation_exception": {
            "acknowledged": cpu_exception, "source_cpu_count": old["cpu_count"],
            "destination_cpu_count": new["cpu_count"],
            "scope": "CPU allocation only; GPU model/driver/VRAM, software, seeds, batches and budget remain unchanged.",
            "bitwise_gpu_ppo_reproduction_guaranteed": False,
        },
    }


def require_contained(path: Path, root: Path, label: str) -> None:
    if not path.is_absolute() or path.resolve() != path:
        raise MigrationError(f"{label} must retain its exact absolute, non-symlink path: {path}")
    if not path.is_relative_to(root):
        raise MigrationError(f"{label} escapes the original pilot root: {path}")


def verify_jobs(ledger: dict, root: Path) -> dict:
    jobs = ledger["plan"]["jobs"]
    states = ledger["jobs"]
    ids = [j["id"] for j in jobs]
    if len(set(ids)) != len(ids) or set(ids) != set(states):
        raise MigrationError("Ledger job IDs do not exactly match the plan")
    train = [j for j in jobs if j["kind"] == "train"]
    evaluate = [j for j in jobs if j["kind"] == "eval"]
    if len(train) != 6 or len(evaluate) != 7 or len(jobs) != 13:
        raise MigrationError("Expected this pilot's six training and seven evaluation jobs")
    if [states[j["id"]].get("status") for j in train] != ["complete"] * 3 + ["pending"] * 3:
        raise MigrationError("Only the first three completed and final three untouched pending train jobs are supported")
    if any(states[j["id"]].get("status") != "pending" for j in evaluate):
        raise MigrationError("Every holdout evaluation must still be pending")
    completed = []
    for job in jobs:
        state = states[job["id"]]
        output = Path(job["out"])
        require_contained(output, root, "job output")
        if state["status"] == "pending":
            if state != {"status": "pending"}:
                raise MigrationError(f"Pending job has attempt/history metadata: {job['id']}")
            if output.exists() and (not output.is_dir() or any(output.iterdir())):
                raise MigrationError(f"Pending job has output files; refusing possible partial work: {job['id']}")
            continue
        if (state.get("command") != job["command"] or state.get("returncode") != 0
                or not state.get("started_at") or not state.get("ended_at")):
            raise MigrationError(f"Completed job lacks matching command, successful return code, or timestamps: {job['id']}")
        if state.get("hardware", {}).get("gpus") != ledger["plan"]["runtime"]["hardware"]["gpus"]:
            raise MigrationError(f"Completed job did not use the recorded source GPU: {job['id']}")
        artifacts = state.get("artifacts", [])
        expected_paths = {str(Path(job["checkpoint"])), str(output / "endpoint_metadata.json"),
                          str(output / "train.log"), str(output / "stderr.log")}
        if {item.get("path") for item in artifacts} != expected_paths or len(artifacts) != 4:
            raise MigrationError(f"Completed job artifact list differs from the expected endpoint and logs: {job['id']}")
        for item in artifacts:
            require_contained(Path(item["path"]), root, "completed artifact")
        verify_artifacts(artifacts)
        completed.append({"id": job["id"], "state_sha256": canonical_sha(state),
                          "command": state["command"], "hardware": state["hardware"],
                          "artifacts": artifacts})
    return {"complete_train_jobs": completed, "pending_train_jobs": [j["id"] for j in train[3:]],
            "pending_eval_jobs": [j["id"] for j in evaluate], "job_states_sha256": canonical_sha(states)}


def validate(root: Path, new_plan_file: Path, acknowledge_cpu_8_to_2: bool = False) -> tuple[dict, bytes, dict, bytes, dict]:
    ledger_file = root / "ledger.json"
    ledger, ledger_raw = read_stable(ledger_file)
    wrapped, new_raw = read_stable(new_plan_file)
    if (wrapped.get("dry_run") is not True or wrapped.get("launches_jobs") is not False
            or not isinstance(wrapped.get("plan"), dict)):
        raise MigrationError("--new-plan must be the unchanged runner's full --dry-run JSON output")
    new = wrapped["plan"]
    old = ledger["plan"]
    if ledger.get("schema_version") != 1 or old.get("schema_version") != 1 or new.get("schema_version") != 1:
        raise MigrationError("Unsupported ledger/plan schema")
    if ledger.get("migrations"):
        raise MigrationError("This ledger already contains a migration; another move requires separate review")
    if old.get("out") != str(root) or new.get("out") != str(root):
        raise MigrationError("Pilot must be restored to its original absolute root; path rewriting is forbidden")
    if ledger.get("plan_sha256") != plan_sha(old):
        raise MigrationError("Original plan hash is invalid")
    changes = differences(old, new)
    disallowed = [change for change in changes if not allowed_change(change, acknowledge_cpu_8_to_2)]
    if disallowed:
        raise MigrationError("Plan differences exceed runtime platform/GPU UUID/git commit and any explicitly acknowledged CPU 8-to-2 exception:\n"
                             + json.dumps(disallowed, indent=2, ensure_ascii=False))
    hardware_check = validate_hardware(old["runtime"]["hardware"], new["runtime"]["hardware"], acknowledge_cpu_8_to_2)
    if (old["runtime"].get("cuda_available") is not True
            or new["runtime"].get("cuda_available") is not True):
        raise MigrationError("Both plans must record CUDA availability")
    if (old["runtime"].get("failure_replay_api", {}).get("available") is not True
            or new["runtime"].get("failure_replay_api", {}).get("available") is not True):
        raise MigrationError("Both plans must record the failure-replay native API")
    # Validate the actual restored base, pool, reward, source tree and native
    # binaries, not merely their descriptions in two JSON files.
    verify_inputs(new)
    job_check = verify_jobs(ledger, root)
    if ledger_file.read_bytes() != ledger_raw or new_plan_file.read_bytes() != new_raw:
        raise MigrationError("Input changed during validation; rerun against quiescent files")
    proposal = {
        "operation": ("explicit_same_gpu_cpu_allocation_runtime_amendment" if acknowledge_cpu_8_to_2
                      else "explicit_same_spec_runtime_amendment"), "launches_training": False,
        "old_plan_sha256": plan_sha(old), "new_plan_sha256": plan_sha(new),
        "original_ledger_sha256": sha_bytes(ledger_raw), "new_dry_run_sha256": sha_bytes(new_raw),
        **hardware_check, "allowed_differences": changes,
        "source_runtime_metadata": old["runtime"], "destination_runtime_metadata": new["runtime"],
        "preserved_work": job_check,
    }
    return ledger, ledger_raw, new, new_raw, proposal


def exclusive_bytes(path: Path, content: bytes) -> None:
    """Never overwrite an audit artifact; make accidental later edits harder."""
    with path.open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o444)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def apply_migration(root: Path, new_plan_file: Path, reason: str, source: str, destination: str,
                    acknowledge_cpu_8_to_2: bool = False) -> dict:
    # Use the runner's own lock so metadata cannot change beneath a live runner.
    with (root / ".pilot.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise MigrationError("The pilot runner still holds its lock; no amendment was made") from exc
        ledger, raw, new_plan, new_raw, proposal = validate(root, new_plan_file, acknowledge_cpu_8_to_2)
        timestamp = dt.datetime.now(dt.timezone.utc)
        stem = "migration_" + timestamp.strftime("%Y%m%dT%H%M%S%fZ")
        audit = root / "migrations"
        if audit.exists() and any(audit.iterdir()):
            raise MigrationError("Existing migration audit files require review; refusing to create a second history")
        audit.mkdir(exist_ok=True)
        snapshot_path = audit / f"{stem}.original-ledger.json"
        snapshot_sha_path = audit / f"{stem}.original-ledger.sha256"
        plan_path = audit / f"{stem}.destination-dry-run.json"
        record_path = audit / f"{stem}.amendment.json"
        # The immutable original ledger and its checksum are durable BEFORE
        # writing the amendment or changing the working ledger.
        exclusive_bytes(snapshot_path, raw)
        exclusive_bytes(snapshot_sha_path, (sha_bytes(raw) + "  " + snapshot_path.name + "\n").encode())
        exclusive_bytes(plan_path, new_raw)
        record = {
            "schema_version": 1, "created_utc": timestamp.isoformat(), "reason": reason,
            "source_runtime": source, "destination_runtime": destination,
            "migration_script_sha256": file_sha(Path(__file__)),
            "original_ledger_snapshot": {"path": str(snapshot_path), "sha256": sha_bytes(raw)},
            "destination_plan_snapshot": {"path": str(plan_path), "sha256": sha_bytes(new_raw)},
            **proposal,
            "interpretation": "The first three training endpoints retain their original device provenance. "
                              "Only future pending jobs use the destination runtime. An acknowledged CPU allocation exception is recorded explicitly, "
                              "not described as identical hardware. Bitwise GPU PPO reproduction is not guaranteed. "
                              "No training or holdout evaluation was run by this amendment.",
            "transaction_note": "The amendment is applied only if ledger.json references this record and has new_plan_sha256. "
                                "A record without that ledger reference is a prepared but unapplied amendment.",
        }
        record_raw = json_bytes(record)
        exclusive_bytes(record_path, record_raw)
        amended = copy.deepcopy(ledger)
        amended["plan"]["runtime"] = copy.deepcopy(new_plan["runtime"])
        amended["plan_sha256"] = plan_sha(amended["plan"])
        if amended["plan_sha256"] != plan_sha(new_plan) or differences(amended["plan"], new_plan):
            raise MigrationError("Internal error: amended plan does not exactly match the destination plan")
        if amended["jobs"] != ledger["jobs"]:
            raise MigrationError("Internal error: migration changed job history")
        amended["status"] = "stopped"
        amended["migrations"] = [{
            "record": str(record_path), "record_sha256": sha_bytes(record_raw),
            "created_utc": timestamp.isoformat(), "source_runtime": source,
            "destination_runtime": destination, "reason": reason,
            "old_plan_sha256": proposal["old_plan_sha256"], "new_plan_sha256": proposal["new_plan_sha256"],
            "cpu_allocation_exception": proposal["cpu_allocation_exception"],
            "preserved_job_states_sha256": proposal["preserved_work"]["job_states_sha256"],
        }]
        if (root / "ledger.json").read_bytes() != raw:
            raise MigrationError("Working ledger changed before amendment; original audit snapshot was retained")
        # Recheck the complete artifacts after writing audit records, immediately
        # before the only mutable write in this operation.
        for completed in proposal["preserved_work"]["complete_train_jobs"]:
            verify_artifacts(completed["artifacts"])
        atomic_json(root / "ledger.json", amended)
        saved, _ = read_stable(root / "ledger.json")
        if (saved != amended or canonical_sha(saved["jobs"]) != proposal["preserved_work"]["job_states_sha256"]):
            raise MigrationError("Ledger readback verification failed; inspect the immutable original snapshot")
        return {"applied": True, "launches_training": False, "ledger": str(root / "ledger.json"),
                "amendment": str(record_path), "original_snapshot": str(snapshot_path),
                "new_plan_sha256": amended["plan_sha256"],
                "complete_train_jobs_preserved": 3, "pending_train_jobs": 3, "pending_eval_jobs": 7,
                "next_step": "Run the unchanged pilot runner separately with its original arguments and --resume-work."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot-root", type=Path, required=True)
    parser.add_argument("--new-plan", type=Path, required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--source-runtime", required=True)
    parser.add_argument("--destination-runtime", required=True)
    parser.add_argument("--apply", action="store_true", help="write the explicit amendment; default is read-only validation")
    parser.add_argument("--acknowledge-cpu-8-to-2", action="store_true",
                        help="explicitly acknowledge exactly 8 source CPUs to 2 destination CPUs; no other CPU/spec changes allowed")
    a = parser.parse_args()
    if not all(value.strip() for value in (a.reason, a.source_runtime, a.destination_runtime)):
        parser.error("reason and runtime IDs must be nonempty")
    if a.source_runtime == a.destination_runtime:
        parser.error("source and destination runtime IDs must differ")
    root, new_plan = a.pilot_root.resolve(), a.new_plan.resolve()
    if a.apply:
        result = apply_migration(root, new_plan, a.reason, a.source_runtime, a.destination_runtime, a.acknowledge_cpu_8_to_2)
    else:
        _, _, _, _, proposal = validate(root, new_plan, a.acknowledge_cpu_8_to_2)
        result = {"applied": False, "dry_run": True, "reason": a.reason,
                  "source_runtime": a.source_runtime, "destination_runtime": a.destination_runtime,
                  "proposal": proposal}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (MigrationError, PilotError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Migration refused: {exc}", file=sys.stderr)
        raise SystemExit(1)
