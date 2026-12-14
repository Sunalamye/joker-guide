"""Script mutation verdicts must be supported by isolated executed tests."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def harness():
    path = Path(__file__).resolve().parents[2] / "scripts/run_script_mutations.py"
    spec = importlib.util.spec_from_file_location("script_mutation_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def project(tmp_path):
    root = tmp_path / "project"
    for name in ("scripts", "python-env/src/joker_env", "python-env/tests", "configs"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "python-env/src/joker_env/__init__.py").write_text("")
    (root / "python-env/src/joker_env/nested.py").write_text("HELPER = 1\n")
    (root / "configs/required.json").write_text('{"required": true}')
    source = root / "scripts/policy.py"
    source.write_text(
        "from joker_env.nested import HELPER\nBIAS = 41\ndef answer():\n    return BIAS + HELPER\n"
    )
    tests = root / "python-env/tests/test_policy.py"
    tests.write_text(
        "import importlib.util, json, os\nfrom pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[2]\n"
        "path = Path(os.environ['JOKER_TEST_SCRIPT'])\n"
        "assert path == ROOT / 'scripts/policy.py'\n"
        "spec = importlib.util.spec_from_file_location('test_policy_target', path)\n"
        "policy = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(policy)\n"
        "def test_answer():\n    assert policy.answer() == 42\n"
        "def test_required_sources_copied():\n"
        "    assert json.loads((ROOT / 'configs/required.json').read_text())['required']\n"
    )
    catalog = {
        "schema_version": 1,
        "source": "scripts/policy.py",
        "script_env": "JOKER_TEST_SCRIPT",
        "mutants": [
            {
                "id": "M01",
                "description": "Wrong result",
                "find": "BIAS = 41",
                "replace": "BIAS = 40",
                "tests": ["python-env/tests/test_policy.py::test_answer"],
            }
        ],
    }
    manifest = root / "catalog.json"
    manifest.write_text(json.dumps(catalog))
    return root, source, tests, catalog, manifest


def test_real_pristine_and_mutant_use_copied_sources_tests_and_package(
    tmp_path, harness
):
    root, source, _, catalog, manifest = project(tmp_path)
    original = source.read_bytes()
    output = tmp_path / "evidence/report.json"
    report = harness.run_catalog(manifest, output, root=root, timeout=30)
    assert report["passed"] and report["killed"] == report["declared"] == 1
    assert report["baseline"]["status"] == "passed"
    assert report["baseline"]["tests"] == 2
    assert report["baseline"]["isolated_source_verified"]
    mutant = report["mutants"][0]
    assert mutant["verdict"] == "killed"
    assert mutant["failures"] == 1 and mutant["errors"] == 0
    assert mutant["isolated_source_verified"]
    assert (
        mutant["isolation"]["before_pytest_sha256"]
        == mutant["isolation"]["after_pytest_sha256"]
    )
    expected = (
        original.decode()
        .replace(catalog["mutants"][0]["find"], catalog["mutants"][0]["replace"])
        .encode()
    )
    assert mutant["source_sha256"] == hashlib.sha256(expected).hexdigest()
    assert mutant["source_sha256"] != report["source_sha256"]
    assert not Path(mutant["isolation"]["source_path"]).is_relative_to(root)
    assert "joker_env.nested" in mutant["isolation"]["package_files"]
    assert "python-env/src/joker_env/nested.py" in report["snapshot_hashes"]
    assert "python-env/tests/test_policy.py" in report["snapshot_hashes"]
    assert source.read_bytes() == original and report["production_source_unchanged"]
    assert output.with_name("report_logs").joinpath("M01.junit.xml").is_file()


@pytest.mark.parametrize(
    "code,cases,status",
    [
        (0, "<testcase/>", "passed"),
        (1, "<testcase><failure/></testcase>", "test_failure"),
        (1, "<testcase><error/></testcase>", "execution_or_collection_error"),
        (
            1,
            "<testcase><failure/></testcase><testcase><error/></testcase>",
            "execution_or_collection_error",
        ),
        (0, "", "no_executed_tests"),
        (0, "<testcase><skipped/></testcase>", "no_executed_tests"),
        (-9, "<testcase><failure/></testcase>", "execution_or_collection_error"),
        (0, "<testcase><failure/></testcase>", "inconsistent_test_result"),
        (1, "<testcase/>", "inconsistent_test_result"),
    ],
)
def test_junit_failure_only_kill_contract(tmp_path, harness, code, cases, status):
    path = tmp_path / "result.xml"
    path.write_text(f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
    assert harness.junit_result(path, code)["status"] == status


def test_nested_suites_are_not_double_counted_and_missing_xml_is_not_a_kill(
    tmp_path, harness
):
    path = tmp_path / "result.xml"
    assert harness.junit_result(path, 1)["status"] == "missing_or_invalid_junit"
    path.write_text(
        "<testsuites><testsuite tests='2'><testsuite tests='2'><testcase/><testcase><failure/></testcase></testsuite></testsuite></testsuites>"
    )
    result = harness.junit_result(path, 1)
    assert result["tests"] == 2 and result["failures"] == 1
    assert result["status"] == "test_failure"


@pytest.mark.parametrize(
    "source,status",
    [
        ("def invalid(\n", "compile_error"),
        (
            "import nonexistent_script_mutation_dependency\n",
            "isolation_or_import_error",
        ),
    ],
)
def test_compile_and_import_errors_are_not_kills(tmp_path, harness, source, status):
    root, path, _, catalog, _ = project(tmp_path)
    original = path.read_bytes()
    result = harness.run_case(
        source,
        catalog,
        catalog["mutants"][0]["tests"],
        tmp_path / "case.txt",
        30,
        root=root,
    )
    assert result["status"] == status
    assert path.read_bytes() == original


def test_collection_error_and_timeout_are_not_kills(tmp_path, harness):
    root, source, tests, catalog, _ = project(tmp_path)
    tests.write_text("import nonexistent_collection_dependency\n")
    result = harness.run_case(
        source.read_text(),
        catalog,
        catalog["mutants"][0]["tests"],
        tmp_path / "collection.txt",
        30,
        root=root,
    )
    assert result["status"] == "execution_or_collection_error"
    assert result["errors"] > 0
    result = harness.run_case(
        "import time\ntime.sleep(5)\n",
        catalog,
        catalog["mutants"][0]["tests"],
        tmp_path / "timeout.txt",
        0.1,
        root=root,
    )
    assert result["status"] == "timeout"


def test_post_pytest_source_change_is_not_counted_as_failure_kill(tmp_path, harness):
    root, source, tests, catalog, _ = project(tmp_path)
    original = source.read_bytes()
    tests.write_text(
        "import os\nfrom pathlib import Path\ndef test_answer():\n    Path(os.environ['JOKER_TEST_SCRIPT']).write_text('changed')\n    assert False\n"
    )
    result = harness.run_case(
        source.read_text(),
        catalog,
        catalog["mutants"][0]["tests"],
        tmp_path / "tamper.txt",
        30,
        root=root,
    )
    assert result["failures"] == 1
    assert result["status"] == "isolation_or_import_error"
    assert not result["isolated_source_verified"]
    assert source.read_bytes() == original


def test_failing_pristine_baseline_prevents_all_mutant_execution(tmp_path, harness):
    root, _, tests, _, manifest = project(tmp_path)
    tests.write_text("def test_answer():\n    assert False\n")
    output = tmp_path / "baseline_failure.json"
    report = harness.run_catalog(manifest, output, root=root, timeout=30)
    assert not report["passed"] and report["baseline"]["status"] == "test_failure"
    assert report["mutants"] == [] and report["killed"] == 0
    assert report["production_source_unchanged"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("source", "../outside.py"),
        ("source", "/tmp/outside.py"),
        ("script_env", "HOME"),
        ("script_env", "has space"),
    ],
)
def test_catalog_cannot_target_external_paths_or_system_variables(
    tmp_path, harness, field, value
):
    root, _, _, catalog, _ = project(tmp_path)
    catalog[field] = value
    with pytest.raises(ValueError):
        harness.validate_catalog(catalog, root)


def test_existing_report_is_never_overwritten(tmp_path, harness):
    root, _, _, _, manifest = project(tmp_path)
    output = tmp_path / "report.json"
    output.write_text("prior evidence")
    with pytest.raises(FileExistsError, match="already exist"):
        harness.run_catalog(manifest, output, root=root, timeout=30)
    assert output.read_text() == "prior evidence"
