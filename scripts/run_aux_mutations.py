#!/usr/bin/env python3
"""Run the auxiliary production-code mutants in fresh isolated package copies.

Compile/import/collection errors and timeouts are not kills.  Each subprocess
asserts the imported production file's location and SHA before executing pytest.
No live working-tree source file is edited.  Exit 0 requires a passing pristine
baseline and every declared mutant killed by a test failure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = """
import hashlib, importlib, pathlib, sys
expected_path, expected_sha, module_name, junit, *tests = sys.argv[1:]
module = importlib.import_module(module_name)
actual = pathlib.Path(module.__file__).resolve()
assert actual == pathlib.Path(expected_path).resolve(), (actual, expected_path)
assert hashlib.sha256(actual.read_bytes()).hexdigest() == expected_sha
print('Verified isolated production source:', actual, expected_sha, flush=True)
import pytest
raise SystemExit(pytest.main(['-q', '--junitxml=' + junit, *tests]))
"""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_case(
    source: str, relative: Path, tests: list[str], log: Path, timeout: int
) -> dict:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="jg-aux-mutant-") as directory:
        work = Path(directory)
        package = work / "src"
        shutil.copytree(
            ROOT / "python-env/src",
            package,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        isolated = package / relative.relative_to("python-env/src")
        isolated.write_text(source, encoding="utf-8")
        digest = sha(isolated.read_bytes())
        try:
            py_compile.compile(str(isolated), doraise=True)
        except py_compile.PyCompileError as error:
            log.write_text(str(error), encoding="utf-8")
            return {"status": "compile_error", "source_sha256": digest}
        resolved_tests = []
        for name in tests:
            filename, *selectors = name.split("::")
            resolved_tests.append("::".join([str(ROOT / filename), *selectors]))
        junit = work / "junit.xml"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(package)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        command = [
            sys.executable,
            "-c",
            CHILD,
            str(isolated),
            digest,
            ".".join(relative.relative_to("python-env/src").with_suffix("").parts),
            str(junit),
            *resolved_tests,
        ]
        try:
            process = subprocess.run(
                command,
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            output = (error.stdout or b"") + (error.stderr or b"")
            log.write_bytes(output if isinstance(output, bytes) else output.encode())
            return {
                "status": "timeout",
                "source_sha256": digest,
                "seconds": time.perf_counter() - started,
            }
        log.write_text(process.stdout + process.stderr, encoding="utf-8")
        counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        if junit.is_file():
            document = ET.parse(junit).getroot()
            suites = (
                [document]
                if document.tag == "testsuite"
                else list(document.iter("testsuite"))
            )
            for suite in suites:
                for field in counts:
                    counts[field] += int(suite.get(field, 0))
        if not counts["tests"] or counts["errors"] or process.returncode not in (0, 1):
            status = "execution_or_collection_error"
        elif process.returncode == 0 and counts["failures"] == 0:
            status = "passed"
        elif process.returncode == 1 and counts["failures"] > 0:
            status = "test_failure"
        else:
            status = "inconsistent_test_result"
        return {
            "status": status,
            "source_sha256": digest,
            "exit_code": process.returncode,
            "seconds": time.perf_counter() - started,
            **counts,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "python-env/tests/mutations/aux_targets.json",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/2026-12-14_v011/aux_mutation_report.json"
    )
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    relative = Path(manifest["source"])
    source_path = ROOT / relative
    original = source_path.read_bytes()
    source = original.decode("utf-8")
    source_sha = sha(original)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logs = args.output.parent / ("aux_mutations" if args.manifest.stem == "aux_targets" else args.manifest.stem + "_mutations")
    logs.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            test.split("::")[0]
            for mutant in manifest["mutants"]
            for test in mutant["tests"]
        }
    )
    baseline = run_case(source, relative, tests, logs / "baseline.txt", args.timeout)
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(relative),
        "source_sha256": source_sha,
        "manifest_sha256": sha(args.manifest.read_bytes()),
        "python": sys.version,
        "baseline": baseline,
        "isolation": "fresh full Python package copy per case; imported source path and hash asserted",
        "kill_rule": "pristine baseline passes; mutant compiles/imports; pytest reports >=1 failure and zero errors",
        "mutants": [],
    }
    if baseline["status"] == "passed":
        for mutant in manifest["mutants"]:
            if source.count(mutant["find"]) != 1:
                result = {
                    "status": "invalid_replacement",
                    "matches": source.count(mutant["find"]),
                }
            else:
                mutated = source.replace(mutant["find"], mutant["replace"], 1)
                result = run_case(
                    mutated,
                    relative,
                    mutant["tests"],
                    logs / f'{mutant["id"]}.txt',
                    args.timeout,
                )
            verdict = (
                "killed"
                if result["status"] == "test_failure"
                else "survived" if result["status"] == "passed" else result["status"]
            )
            report["mutants"].append(
                {
                    "id": mutant["id"],
                    "description": mutant["description"],
                    "tests": mutant["tests"],
                    "verdict": verdict,
                    **result,
                }
            )
            print(f'{mutant["id"]}: {verdict}', flush=True)
    report["production_source_unchanged"] = sha(source_path.read_bytes()) == source_sha
    report["killed"] = sum(m["verdict"] == "killed" for m in report["mutants"])
    report["declared"] = len(manifest["mutants"])
    report["passed"] = bool(
        baseline["status"] == "passed"
        and report["production_source_unchanged"]
        and report["killed"] == report["declared"]
    )
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "passed": report["passed"],
                "killed": report["killed"],
                "declared": report["declared"],
            }
        )
    )
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
