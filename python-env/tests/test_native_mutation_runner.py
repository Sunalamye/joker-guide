"""The mutation score must exclude harness failures and empty test selections."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def runner():
    path = Path(__file__).resolve().parents[2] / "scripts" / "run_native_mutations.py"
    spec = importlib.util.spec_from_file_location("native_mutation_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "code,output,status,count",
    [
        (0, "running 1 test\ntest result: ok. 1 passed", "passed", 1),
        (
            101,
            "running 1 test\ntest assertion ... FAILED\ntest result: FAILED. 0 passed",
            "test_failed",
            1,
        ),
        (
            101,
            "error[E0308]: mismatched types\nerror: could not compile",
            "build_error",
            0,
        ),
        (0, "running 0 tests\ntest result: ok. 0 passed", "no_tests", 0),
        (101, "running 1 test\nprocess exited with a signal", "execution_error", 1),
    ],
)
def test_only_assertion_failure_counts_as_kill(
    runner, monkeypatch, tmp_path, code, output, status, count
):
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=code, stdout=output, stderr=""
        ),
    )
    log = tmp_path / "run.txt"
    result = runner.run(["cargo", "test"], tmp_path, {}, log, 1)
    assert result["status"] == status
    assert result["selected_tests"] == count
    assert log.read_text() == output


def test_timeout_is_not_a_kill(runner, monkeypatch, tmp_path):
    def expired(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            ["cargo", "test"], 1, output=b"running 1 test\n", stderr=b"timeout"
        )

    monkeypatch.setattr(runner.subprocess, "run", expired)
    result = runner.run(["cargo", "test"], tmp_path, {}, tmp_path / "timeout.txt", 1)
    assert result["status"] == "timeout"
    assert result["returncode"] is None


def test_existing_source_tree_is_never_reused(runner, monkeypatch, tmp_path):
    work = tmp_path / "work"
    source = work / "source"
    source.mkdir(parents=True)
    sentinel = source / "unknown-modification.txt"
    sentinel.write_text("must not be overwritten")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_native_mutations.py",
            "--work-dir",
            str(work),
            "--output",
            str(tmp_path / "report.json"),
        ],
    )
    with pytest.raises(FileExistsError, match="potentially modified"):
        runner.main()
    assert sentinel.read_text() == "must not be overwritten"


def test_source_name_cannot_escape_work_directory(runner, monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_native_mutations.py",
            "--work-dir",
            str(tmp_path / "work"),
            "--source-name",
            "../existing",
            "--output",
            str(tmp_path / "report.json"),
        ],
    )
    with pytest.raises(ValueError, match="simple directory name"):
        runner.main()
