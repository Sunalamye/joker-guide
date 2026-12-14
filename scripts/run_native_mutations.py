"""Run the 0.11 native fault catalogue against isolated production sources.

Compilation errors, zero selected tests and timeouts are never counted as kills.
The original working tree and installed extension are not modified.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, cwd, env, log, timeout):
    started = time.perf_counter()
    try:
        done = subprocess.run(
            command, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout
        )
        output = done.stdout + done.stderr
        code = done.returncode
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"") + (exc.stderr or b"")
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        code = None
    log.write_text(output)
    counts = [int(n) for n in re.findall(r"running (\d+) tests?", output)]
    if code is None:
        status = "timeout"
    elif "could not compile" in output or re.search(r"error\[E\d+\]", output):
        status = "build_error"
    elif not counts or sum(counts) == 0:
        status = "no_tests"
    elif code == 0:
        status = "passed"
    elif "test result: FAILED" in output and "FAILED" in output:
        status = "test_failed"
    else:
        status = "execution_error"
    return {
        "status": status,
        "returncode": code,
        "selected_tests": sum(counts),
        "seconds": time.perf_counter() - started,
        "log": log.name,
        "command": command,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", default="results/2026-12-14_v011/native_mutation_cases.json"
    )
    parser.add_argument(
        "--output", default="results/2026-12-14_v011/native_mutation_report.json"
    )
    parser.add_argument("--work-dir")
    parser.add_argument(
        "--source-name",
        default="source",
        help="Fresh source directory name inside work-dir; never reuse a modified tree",
    )
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    catalog_path = (root / args.catalog).resolve()
    catalog = json.loads(catalog_path.read_text())
    output = (root / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    logs = output.parent / "native_mutations"
    logs.mkdir(exist_ok=True)
    paths = sorted({case["path"] for case in catalog["cases"]})
    before = {name: sha(root / name) for name in paths}
    work = (
        Path(args.work_dir).resolve()
        if args.work_dir
        else Path(tempfile.mkdtemp(prefix="jg-v011-native-mutants-"))
    )
    if work == root or root in work.parents:
        raise ValueError(
            "Mutation work directory must be outside the source repository"
        )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.source_name):
        raise ValueError(
            "source-name must be a simple directory name without path components"
        )
    tree = work / args.source_name
    if tree.exists() or tree.is_symlink():
        raise FileExistsError(
            f"Refusing to reuse a potentially modified mutation tree: {tree}"
        )
    target = work / "target"
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ValueError(
            "The reusable target cache must be a real directory inside work-dir"
        )
    previous_attempt = None
    if output.exists():
        archive = (
            output.parent
            / "native_mutation_history"
            / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        )
        archive.mkdir(parents=True)
        shutil.copy2(output, archive / output.name)
        if logs.exists():
            shutil.copytree(logs, archive / logs.name)
        previous_attempt = str(archive.relative_to(output.parent))
    tree.mkdir(parents=True)
    for folder in ("rust-engine", "proto", "configs"):
        shutil.copytree(
            root / folder,
            tree / folder,
            ignore=shutil.ignore_patterns("target", "__pycache__"),
            dirs_exist_ok=True,
            copy_function=shutil.copy,
        )
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target)
    env["CARGO_BUILD_JOBS"] = "2"
    env["PYO3_PYTHON"] = sys.executable
    libdirs = [
        Path(sys.base_prefix) / "lib",
        Path(sys.executable).resolve().parents[1] / "lib",
        Path(sysconfig.get_config_var("LIBDIR") or "/nonexistent"),
    ]
    libdirs = sorted(
        {str(p) for p in libdirs if p.is_dir() and list(p.glob("libpython*.so*"))}
    )
    for name in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        env[name] = os.pathsep.join(libdirs + ([env[name]] if env.get(name) else []))
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
    commands = {
        name: [cargo, *command[1:]]
        for name, command in catalog["suites"].items()
        if name in ("engine", "native")
    }
    report = {
        "schema_version": 1,
        "catalog_sha256": sha(catalog_path),
        "source_hashes": before,
        "baseline": {},
        "mutants": [],
        "work_directory": str(work),
        "source_directory": str(tree),
        "target_cache": str(target),
        "cache_invalidation": [],
        "previous_attempt_archived": previous_attempt,
        "previous_attempts_counted_as_kills": False,
    }

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    # Cargo can reuse test executables containing a previous source directory's
    # env!("CARGO_MANIFEST_DIR") when only the checkout path changed. Keep the
    # dependency cache, but rebuild our two packages from this fresh source tree.
    for package, manifest in (
        ("joker_env", "rust-engine/Cargo.toml"),
        ("joker_core", "rust-engine/py/Cargo.toml"),
    ):
        command = [
            cargo,
            "clean",
            "--offline",
            "--manifest-path",
            manifest,
            "-p",
            package,
        ]
        cleaned = subprocess.run(
            command, cwd=tree, env=env, text=True, capture_output=True, timeout=120
        )
        log = logs / f"clean_{package}.txt"
        log.write_text(cleaned.stdout + cleaned.stderr)
        report["cache_invalidation"].append(
            {"command": command, "returncode": cleaned.returncode, "log": log.name}
        )
        save()
        if cleaned.returncode != 0:
            raise SystemExit("Package cache invalidation failed; no mutant is counted")

    for suite in sorted({case["suite"] for case in catalog["cases"]}):
        if suite not in commands:
            raise ValueError(
                f"Unsupported suite {suite}; never test an unrebuilt installed wheel"
            )
        result = run(
            commands[suite],
            tree,
            env,
            logs / f"baseline_{suite}.txt",
            max(args.timeout, 600),
        )
        report["baseline"][suite] = result
        save()
        print(
            f"baseline {suite}: {result['status']} ({result['selected_tests']} tests)",
            flush=True,
        )
        if result["status"] != "passed":
            raise SystemExit("Pristine baseline failed; no mutant is counted")
    for case in catalog["cases"]:
        path = tree / case["path"]
        original = path.read_text()
        if original.count(case["before"]) != case.get("expected_matches", 1):
            result = {"id": case["id"], "status": "patch_mismatch"}
        else:
            try:
                path.write_text(original.replace(case["before"], case["after"], 1))
                result = run(
                    [*commands[case["suite"]], case["test_filter"]],
                    tree,
                    env,
                    logs / (case["id"] + ".txt"),
                    args.timeout,
                )
                result["id"] = case["id"]
                result["status"] = {"test_failed": "killed", "passed": "survived"}.get(
                    result["status"], result["status"]
                )
            finally:
                path.write_text(original)
        report["mutants"].append(result)
        save()
        print(f"{case['id']}: {result['status']}", flush=True)
    report["original_sources_unchanged"] = before == {
        name: sha(root / name) for name in paths
    }
    report["isolated_sources_restored"] = before == {
        name: sha(tree / name) for name in paths
    }
    report["summary"] = {
        status: sum(r["status"] == status for r in report["mutants"])
        for status in sorted({r["status"] for r in report["mutants"]})
    }
    save()
    if (
        not report["original_sources_unchanged"]
        or not report["isolated_sources_restored"]
        or any(r["status"] != "killed" for r in report["mutants"])
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
