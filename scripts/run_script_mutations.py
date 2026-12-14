#!/usr/bin/env python3
"""Reproduce script mutations with isolated sources, tests and JUnit evidence.

    python scripts/run_script_mutations.py \
        --manifest python-env/tests/mutations/export_policy.json \
        --output results/export_script_mutations.json

Supports catalogs whose source is under scripts/ and whose script_env tells the
tests which copy to import. Copies the complete Python package, scripts, tests,
configs and related production sources. CLI calls made by copied tests therefore
also stay in the isolated tree. No original production source is modified.

A kill requires a passing pristine baseline, verified isolated source before and
after pytest, exit code 1, at least one JUnit failure, and zero JUnit errors.
Compilation/import/collection errors, skipped-only selections and timeouts are
reported separately. Existing report/log paths are never silently overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
COPY_PATHS = (
    ".gitignore",
    "python-env/src",
    "python-env/tests",
    "python-env/pyproject.toml",
    "python-env/uv.lock",
    "scripts",
    "configs",
    "proto",
    "rust-engine/src",
    "rust-engine/py/src",
    "rust-engine/Cargo.toml",
    "rust-engine/Cargo.lock",
    "rust-engine/py/Cargo.toml",
    "rust-engine/py/Cargo.lock",
)

CHILD = r"""
import hashlib, importlib.util, json, pathlib, sys
source, expected_sha, root, receipt_path, junit, *tests = sys.argv[1:]
source = pathlib.Path(source).resolve()
root = pathlib.Path(root).resolve()
receipt_path = pathlib.Path(receipt_path)
sys.path.insert(0, str(root / 'python-env/src'))
sys.path.insert(0, str(root / 'scripts'))
assert hashlib.sha256(source.read_bytes()).hexdigest() == expected_sha
spec = importlib.util.spec_from_file_location('_script_mutation_preflight', source)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
actual = pathlib.Path(module.__file__).resolve()
assert actual == source, (actual, source)
before = hashlib.sha256(actual.read_bytes()).hexdigest()
assert before == expected_sha, (before, expected_sha)
def package_files():
    files = {}
    package_root = (root / 'python-env/src').resolve()
    for name, item in list(sys.modules.items()):
        if name == 'joker_env' or name.startswith('joker_env.'):
            path = getattr(item, '__file__', None)
            if path:
                path = pathlib.Path(path).resolve()
                assert path.is_relative_to(package_root), (name, path, package_root)
                files[name] = str(path)
    return files
receipt = dict(source_path=str(actual), before_pytest_sha256=before,
               package_files=package_files())
receipt_path.write_text(json.dumps(receipt, indent=2))
print('Verified isolated script:', actual, expected_sha, flush=True)
import pytest
code = pytest.main(['-q', '--tb=short', '--junitxml=' + junit, *tests])
receipt['after_pytest_sha256'] = hashlib.sha256(actual.read_bytes()).hexdigest()
receipt['package_files'] = package_files()
receipt_path.write_text(json.dumps(receipt, indent=2))
assert receipt['after_pytest_sha256'] == expected_sha
raise SystemExit(code)
"""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def relative_file(value: str, root: Path) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("catalog paths must be relative files inside the source tree")
    if not (root / path).resolve().is_relative_to(root.resolve()):
        raise ValueError("catalog path resolves outside the source tree")
    if not (root / path).is_file():
        raise ValueError(f"catalog file does not exist: {value}")
    return path


def validate_catalog(catalog: dict, root: Path) -> Path:
    if catalog.get("schema_version") != 1:
        raise ValueError("unsupported mutation catalog schema")
    relative = relative_file(catalog["source"], root)
    if relative.parts[0] != "scripts" or relative.suffix != ".py":
        raise ValueError("script mutation source must be a Python file under scripts/")
    env_name = catalog.get("script_env", "")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env_name) or env_name in {
        "HOME",
        "home",
        "CODEX_HOME",
        "PATH",
        "PYTHONPATH",
        "VIRTUAL_ENV",
    }:
        raise ValueError("catalog script_env must be a dedicated environment variable")
    mutants = catalog.get("mutants")
    if not isinstance(mutants, list) or not mutants:
        raise ValueError("catalog must declare at least one mutant")
    seen = set()
    for mutant in mutants:
        ident = mutant.get("id", "")
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", ident)
            or ident in seen
            or ident == "baseline"
        ):
            raise ValueError("mutant IDs must be unique, simple names")
        seen.add(ident)
        if (
            not isinstance(mutant.get("find"), str)
            or not mutant["find"]
            or not isinstance(mutant.get("replace"), str)
        ):
            raise ValueError("mutants require nonempty find and string replace fields")
        if not isinstance(mutant.get("tests"), list) or not mutant["tests"]:
            raise ValueError("each mutant requires test selectors")
        for selector in mutant["tests"]:
            filename = selector.split("::")[0]
            test = relative_file(filename, root)
            if test.suffix != ".py" or test.parts[:2] != ("python-env", "tests"):
                raise ValueError(
                    "test selectors must refer to python-env/tests Python files"
                )
    return relative


def copy_workspace(source: Path, destination: Path) -> dict[str, str]:
    destination.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache")
    for name in COPY_PATHS:
        src, dst = source / name, destination / name
        if src.is_dir():
            shutil.copytree(src, dst, ignore=ignore)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return {
        path.relative_to(destination).as_posix(): digest(path.read_bytes())
        for path in sorted(destination.rglob("*"))
        if path.is_file()
    }


def junit_result(path: Path, returncode: int) -> dict:
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    try:
        cases = list(ET.parse(path).getroot().iter("testcase"))
    except (OSError, ET.ParseError):
        return {"status": "missing_or_invalid_junit", **counts}
    # Count actual testcases once; nested suite totals can count a failure twice.
    counts["tests"] = len(cases)
    for case in cases:
        for tag, field in (
            ("failure", "failures"),
            ("error", "errors"),
            ("skipped", "skipped"),
        ):
            counts[field] += int(case.find(tag) is not None)
    if counts["errors"] or returncode not in (0, 1):
        status = "execution_or_collection_error"
    elif counts["tests"] - counts["skipped"] <= 0:
        status = "no_executed_tests"
    elif returncode == 0 and counts["failures"] == 0:
        status = "passed"
    elif returncode == 1 and counts["failures"] > 0:
        status = "test_failure"
    else:
        status = "inconsistent_test_result"
    return {"status": status, **counts}


def text_output(value) -> str:
    return (
        value.decode("utf-8", errors="replace")
        if isinstance(value, bytes)
        else value or ""
    )


def run_case(
    source: str,
    catalog: dict,
    tests: list[str],
    log: Path,
    timeout: float,
    *,
    root: Path = ROOT,
) -> dict:
    validate_catalog(catalog, root)
    started = time.perf_counter()
    log.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jg-script-mutant-") as temp:
        work = Path(temp)
        copy_workspace(root, work)
        isolated = work / catalog["source"]
        isolated.write_text(source, encoding="utf-8")
        source_hash = digest(isolated.read_bytes())
        common = {
            "source_sha256": source_hash,
            "log": str(log),
            "tests_selected": tests,
        }
        try:
            compile(source, str(isolated), "exec")
        except SyntaxError as error:
            log.write_text(str(error))
            return {
                **common,
                "status": "compile_error",
                "seconds": time.perf_counter() - started,
            }
        # runtime_manifest uses git ls-files. This is a fresh, uncommitted local
        # repository, never the live repository's git metadata or worktree.
        git = subprocess.run(
            ["git", "-C", str(work), "init", "--quiet"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if git.returncode:
            log.write_text(git.stdout + git.stderr)
            return {
                **common,
                "status": "snapshot_setup_error",
                "seconds": time.perf_counter() - started,
            }
        selectors = []
        for name in tests:
            filename, *parts = name.split("::")
            selectors.append("::".join([str(work / filename), *parts]))
        junit, receipt = work / "junit.xml", work / "isolation.json"
        env = {
            **os.environ,
            "PYTHONPATH": str(work / "python-env/src"),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "CUDA_VISIBLE_DEVICES": "",
            catalog["script_env"]: str(isolated),
        }
        command = [
            sys.executable,
            "-c",
            CHILD,
            str(isolated),
            source_hash,
            str(work),
            str(receipt),
            str(junit),
            *selectors,
        ]
        process = subprocess.Popen(
            command,
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=os.name == "posix",
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            stdout, stderr = process.communicate()
            log.write_text(text_output(stdout) + text_output(stderr))
            return {
                **common,
                "status": "timeout",
                "seconds": time.perf_counter() - started,
            }
        log.write_text(stdout + stderr)
        result = junit_result(junit, process.returncode)
        verification = {}
        if receipt.is_file():
            try:
                verification = json.loads(receipt.read_text())
            except (ValueError, OSError):
                verification = {}
            shutil.copy2(receipt, log.with_suffix(".isolation.json"))
        if junit.is_file():
            shutil.copy2(junit, log.with_suffix(".junit.xml"))
        verified = (
            verification.get("source_path") == str(isolated.resolve())
            and verification.get("before_pytest_sha256") == source_hash
            and verification.get("after_pytest_sha256") == source_hash
            and digest(isolated.read_bytes()) == source_hash
        )
        if not verified:
            result["status"] = "isolation_or_import_error"
        return {
            **common,
            **result,
            "exit_code": process.returncode,
            "isolated_source_verified": verified,
            "isolation": verification,
            "seconds": time.perf_counter() - started,
        }


def run_catalog(
    manifest: Path, output: Path, *, root: Path = ROOT, timeout: float = 120
) -> dict:
    root, output = root.resolve(), output.resolve()
    logs = output.parent / f"{output.stem}_logs"
    if output.exists() or (logs.exists() and any(logs.iterdir())):
        raise FileExistsError(
            "report/logs already exist; archive them or use a new output path"
        )
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    manifest_bytes = manifest.read_bytes()
    catalog = json.loads(manifest_bytes)
    relative = validate_catalog(catalog, root)
    original = (root / relative).read_bytes()
    source = original.decode("utf-8")
    logs.mkdir(parents=True, exist_ok=True)
    baseline_tests = sorted(
        {
            name.split("::")[0]
            for mutant in catalog["mutants"]
            for name in mutant["tests"]
        }
    )
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(relative),
        "source_sha256": digest(original),
        "manifest_sha256": digest(manifest_bytes),
        "harness_sha256": digest(Path(__file__).read_bytes()),
        "python": sys.version,
        "isolation": "immutable workspace snapshot; fresh complete package/scripts/tests/config copies per case; source and imported package paths verified before and after pytest",
        "kill_rule": "passing pristine baseline, verified isolated source, pytest exit 1, >=1 JUnit failure and zero JUnit errors",
        "mutants": [],
    }
    with tempfile.TemporaryDirectory(prefix="jg-script-snapshot-") as folder:
        snapshot = Path(folder)
        report["snapshot_hashes"] = copy_workspace(root, snapshot)
        report["baseline"] = run_case(
            source,
            catalog,
            baseline_tests,
            logs / "baseline.txt",
            timeout,
            root=snapshot,
        )
        if report["baseline"]["status"] == "passed":
            for mutant in catalog["mutants"]:
                matches = source.count(mutant["find"])
                if matches != 1:
                    result = {"status": "invalid_replacement", "matches": matches}
                else:
                    result = run_case(
                        source.replace(mutant["find"], mutant["replace"], 1),
                        catalog,
                        mutant["tests"],
                        logs / f"{mutant['id']}.txt",
                        timeout,
                        root=snapshot,
                    )
                verdict = (
                    "killed"
                    if result["status"] == "test_failure"
                    else (
                        "survived" if result["status"] == "passed" else result["status"]
                    )
                )
                report["mutants"].append(
                    {
                        "id": mutant["id"],
                        "description": mutant.get("description", ""),
                        "tests": mutant["tests"],
                        "verdict": verdict,
                        **result,
                    }
                )
                print(f"{mutant['id']}: {verdict}", flush=True)
    report["production_source_unchanged"] = digest(
        (root / relative).read_bytes()
    ) == digest(original)
    report["killed"] = sum(item["verdict"] == "killed" for item in report["mutants"])
    report["declared"] = len(catalog["mutants"])
    report["passed"] = (
        report["baseline"]["status"] == "passed"
        and report["production_source_unchanged"]
        and report["killed"] == report["declared"]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    report = run_catalog(
        args.manifest, args.output, root=args.root, timeout=args.timeout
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
