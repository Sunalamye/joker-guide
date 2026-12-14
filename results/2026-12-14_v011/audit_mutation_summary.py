"""Read existing mutation evidence only; never execute or modify production code."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/2026-12-14_v011"
CATALOGS = {
    "aux": "python-env/tests/mutations/aux_targets.json",
    "cuda": "python-env/tests/mutations/cuda_training.json",
    "encoder": "python-env/tests/mutations/entity_encoder.json",
    "export": "python-env/tests/mutations/export_policy.json",
    "fast_ppo": "python-env/tests/mutations/fast_ppo.json",
    "gradient": "python-env/tests/mutations/gradient_diagnostics.json",
    "native": "results/2026-12-14_v011/native_mutation_cases.json",
    "pointer": "python-env/tests/mutations/pointer_heads.json",
    "runner": "python-env/tests/mutations/experiment_runner.json",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def resolve_log(record: dict, directory: Path, case_id: str) -> Path:
    if "log" not in record:
        return directory / (case_id + ".txt")
    path = Path(record["log"])
    if path.is_absolute():
        return path
    return ROOT / path if (ROOT / path).is_file() else directory / path


def log_counts(path: Path, native: bool) -> tuple[dict, str]:
    text = path.read_text()
    if native:
        match = re.findall(
            r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; "
            r"(\d+) ignored; (\d+) measured; (\d+) filtered out;",
            text,
        )
        if len(match) != 1:
            raise ValueError(f"Expected one Rust result in {path}, found {len(match)}")
        state, passed, failed, ignored, measured, filtered = match[0]
        counts = dict(
            passed=int(passed),
            failed=int(failed),
            errors=0,
            skipped=0,
            ignored=int(ignored),
            measured=int(measured),
            filtered_out=int(filtered),
        )
        counts["status"] = state
        counts["successful_compile_and_launch"] = (
            "Finished `test` profile" in text and "Running unittests" in text
        )
    else:
        summaries = [
            line
            for line in text.splitlines()
            if re.search(r"\b\d+ (?:passed|failed|skipped|errors?)\b", line)
            and re.search(r"\bin [\d.]+s\b", line)
        ]
        if len(summaries) != 1:
            raise ValueError(f"Expected one pytest summary in {path}: {summaries}")
        counts = dict(passed=0, failed=0, errors=0, skipped=0, ignored=0)
        for value, field in re.findall(
            r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected|warnings?)",
            summaries[0],
        ):
            field = {"error": "errors", "warning": "warnings"}.get(field, field)
            counts[field] = int(value)
    counts["executed"] = counts["passed"] + counts["failed"]
    counts["selected_including_skips"] = (
        counts["executed"] + counts["errors"] + counts["skipped"] + counts["ignored"]
    )
    return counts, text


def record_counts_match(record: dict, counts: dict) -> bool:
    for field, normalized in (
        ("failures", "failed"),
        ("errors", "errors"),
        ("skipped", "skipped"),
    ):
        if field in record and record[field] != counts[normalized]:
            return False
    if isinstance(record.get("tests"), int):
        if record["tests"] != counts["selected_including_skips"]:
            return False
    if "selected_tests" in record:
        if record["selected_tests"] != counts["selected_including_skips"]:
            return False
    return True


def audit_group(name: str, manifest: str) -> dict:
    report_path = BASE / f"{name}_mutation_report.json"
    report = json.loads(report_path.read_text())
    catalog_path = ROOT / manifest
    catalog = json.loads(catalog_path.read_text())
    native = name == "native"
    legacy = name == "encoder" and "manifest_sha256" not in report
    entries = catalog["cases" if native else "mutants"]
    cases = {item["id"]: item for item in entries}
    report_ids = [item["id"] for item in report["mutants"]]
    source_hashes = report.get(
        "source_hashes", {report.get("source"): report.get("source_sha256")}
    )
    sources = []
    for path, recorded in source_hashes.items():
        actual = digest((ROOT / path).read_bytes())
        sources.append(
            dict(
                path=path,
                recorded_sha256=recorded,
                current_sha256=actual,
                matches=actual == recorded,
            )
        )
    changed_flag = report.get(
        "original_sources_unchanged" if native else "production_source_unchanged"
    )
    catalog_digest = digest(catalog_path.read_bytes())
    recorded_catalog = report.get("catalog_sha256" if native else "manifest_sha256")
    directory = (
        BASE / "native_mutations"
        if native
        else (
            BASE / "encoder_mutations"
            if legacy
            else (
                BASE / "aux_mutations"
                if name == "aux"
                else BASE / (catalog_path.stem + "_mutations")
            )
        )
    )
    if name in ("export", "runner"):
        directory = Path(report["baseline"]["log"]).parent
    baseline_records = report["baseline"] if native else {"pytest": report["baseline"]}
    baselines = []
    for key, record in baseline_records.items():
        path = resolve_log(record, directory, "baseline")
        counts, text = log_counts(path, native)
        code = record.get("returncode", record.get("exit_code"))
        valid = (
            record["status"] == "passed"
            and code == 0
            and counts["passed"] > 0
            and counts["failed"] == counts["errors"] == 0
            and record_counts_match(record, counts)
        )
        if native:
            valid &= counts["successful_compile_and_launch"]
        recorded_sha = record.get("source_sha256", record.get("mutant_sha256"))
        if not native:
            valid &= recorded_sha == report["source_sha256"]
        source_receipt = (
            report["source_directory"] in text
            if native
            else bool(
                re.search(
                    r"^Verified isolated (?:production source|script): .+ "
                    + report["source_sha256"]
                    + r"$",
                    text,
                    re.MULTILINE,
                )
            )
        )
        if not legacy:
            valid &= source_receipt
        baselines.append(
            dict(
                name=key,
                valid=bool(valid),
                exit_code=code,
                counts=counts,
                runtime_source_receipt_verified=bool(source_receipt),
                log=relative(path),
                log_sha256=digest(path.read_bytes()),
            )
        )
    rows = []
    for record in report["mutants"]:
        case_id = record["id"]
        case = cases[case_id]
        source_path = case["path"] if native else report["source"]
        source = (ROOT / source_path).read_text()
        before, after = (
            (case["before"], case["after"])
            if native
            else (case["find"], case["replace"])
        )
        matches = source.count(before)
        reconstructed = digest(source.replace(before, after, 1).encode())
        recorded_mutant = record.get("source_sha256", record.get("mutant_sha256"))
        path = resolve_log(record, directory, case_id)
        counts, text = log_counts(path, native)
        code = record.get("returncode", record.get("exit_code"))
        actual_failure = (
            code == (101 if native else 1)
            and counts["failed"] > 0
            and counts["errors"] == counts["skipped"] == counts["ignored"] == 0
            and record_counts_match(record, counts)
        )
        if native:
            actual_failure &= (
                counts["successful_compile_and_launch"] and counts["status"] == "FAILED"
            )
            command_matches = record["command"][-1] == case["test_filter"]
            source_receipt = report["source_directory"] in text
        else:
            actual_failure &= record["status"] in ("test_failure", "failed")
            command_matches = (
                record.get("tests_selected", record.get("tests")) == case["tests"]
                if isinstance(record.get("tests_selected", record.get("tests")), list)
                else True
            )
            source_receipt = bool(
                re.search(
                    r"^Verified isolated (?:production source|script): .+ "
                    + reconstructed
                    + r"$",
                    text,
                    re.MULTILINE,
                )
            )
            if name in ("export", "runner"):
                source_receipt &= record.get("isolated_source_verified") is True
        reported_kill = record.get("verdict", record.get("status")) == "killed"
        hash_bound = (
            matches == case.get("expected_matches", 1)
            and (native or recorded_mutant == reconstructed)
            and command_matches
            and (native or record.get("description") == case.get("description"))
        )
        rows.append(
            dict(
                id=case_id,
                reported_killed=reported_kill,
                actual_test_failure=bool(actual_failure),
                reported_status=record.get("status"),
                hash_bound_to_catalog=bool(hash_bound),
                explicit_runtime_source_receipt=bool(source_receipt),
                fully_verified_kill=bool(
                    actual_failure and hash_bound and source_receipt and reported_kill
                ),
                source=source_path,
                reconstructed_mutant_sha256=reconstructed,
                recorded_mutant_sha256=recorded_mutant,
                replacement_matches=matches,
                exit_code=code,
                counts=counts,
                log=relative(path),
                log_sha256=digest(path.read_bytes()),
                tests_selected=case.get("tests", [case.get("test_filter")]),
            )
        )
    source_ok = all(item["matches"] for item in sources) and changed_flag is True
    ids_ok = set(report_ids) == set(cases) and len(report_ids) == len(
        set(report_ids)
    ) == len(entries)
    reconstruction_ok = all(item["hash_bound_to_catalog"] for item in rows)
    catalog_ok = (
        recorded_catalog == catalog_digest
        if recorded_catalog
        else legacy and reconstruction_ok and ids_ok
    )
    declared_matches = report.get("declared", len(entries)) == len(entries)
    claimed_kills = report.get("killed", report.get("summary", {}).get("killed"))
    kill_count_matches = claimed_kills == sum(item["reported_killed"] for item in rows)
    group_ok = (
        source_ok
        and ids_ok
        and catalog_ok
        and all(b["valid"] for b in baselines)
        and declared_matches
        and kill_count_matches
        and report.get("passed", True) is True
    )
    snapshots = []
    for path, recorded in report.get("snapshot_hashes", {}).items():
        snapshots.append(
            (ROOT / path).is_file() and digest((ROOT / path).read_bytes()) == recorded
        )
    restored = None
    if native:
        restored = report.get("isolated_sources_restored") is True and all(
            digest((Path(report["source_directory"]) / path).read_bytes()) == recorded
            for path, recorded in source_hashes.items()
        )
    harness_check = None
    if "harness_sha256" in report:
        harness_check = (
            digest((ROOT / "scripts/run_script_mutations.py").read_bytes())
            == report["harness_sha256"]
        )
    group_ok &= all(snapshots) and restored is not False and harness_check is not False
    if not group_ok:
        for row in rows:
            row["fully_verified_kill"] = False
    notes = []
    if legacy:
        notes.append(
            "Legacy text-log evidence: no final-run import-path/hash receipt, dedicated harness, or JUnit XML was preserved. Do not apply guarantees from the later runners to this report."
        )
        notes.append(
            "Original report omitted a catalog digest. Current catalog bytes are hashed here; all 15 recorded mutant hashes, IDs, descriptions and selected tests match reconstruction from the verified production source."
        )
    if native:
        notes.append(
            "Rust report selected_tests includes ignored tests; parsed counts explicitly separate 440 passes from 6 ignored. Per-mutant hashes were not recorded; catalog/source hashes, build paths, test commands, actual failures and restored tree are checked instead."
        )
    if name == "gradient":
        notes.append(
            "CPU baseline has 16 passed and 1 skipped CUDA-only RNG test. The skipped test is not a pass or a kill; all five selected mutant tests execute without skips."
        )
    return dict(
        group=name,
        format=(
            "native_rust_text"
            if native
            else "legacy_encoder_text" if legacy else "junit_counts_and_text"
        ),
        report=relative(report_path),
        report_sha256=digest(report_path.read_bytes()),
        manifest=manifest,
        manifest_sha256=catalog_digest,
        reported_manifest_sha256=recorded_catalog,
        catalog_verification=(
            "recorded_digest_matches"
            if recorded_catalog
            else "all_recorded_mutant_sources_reconstructed"
        ),
        catalog_verified=bool(catalog_ok),
        sources=sources,
        source_hashes_verified=source_ok,
        report_says_source_unchanged=changed_flag,
        isolated_native_tree_restored=restored,
        snapshot_files_checked=len(snapshots),
        snapshot_files_matching=sum(snapshots),
        recorded_harness_sha256_matches=harness_check,
        log_directory=relative(directory),
        baseline=baselines,
        report_and_catalog_ids_match=ids_ok,
        report_declared_count_matches=declared_matches,
        report_killed_count_matches=kill_count_matches,
        counts=dict(
            declared=len(entries),
            reported=len(rows),
            reported_killed=sum(x["reported_killed"] for x in rows),
            actual_hash_bound_test_failures=sum(
                x["actual_test_failure"] and x["hash_bound_to_catalog"] for x in rows
            ),
            fully_verified_kills=sum(x["fully_verified_kill"] for x in rows),
            legacy_missing_runtime_receipt=sum(
                x["actual_test_failure"] and not x["explicit_runtime_source_receipt"]
                for x in rows
            ),
        ),
        mutant_ids=report_ids,
        evidence_hashes_and_results_valid=bool(group_ok),
        format_notes=notes,
        mutants=rows,
    )


def main() -> None:
    actual = {
        p.stem.removesuffix("_mutation_report")
        for p in BASE.glob("*_mutation_report.json")
    }
    if actual != set(CATALOGS):
        raise ValueError(f"Unexpected current reports: {actual ^ set(CATALOGS)}")
    groups = [audit_group(name, path) for name, path in CATALOGS.items()]
    memberships = defaultdict(list)
    for group in groups:
        for case_id in group["mutant_ids"]:
            memberships[case_id].append(group["group"])
    duplicate_ids = {key: value for key, value in memberships.items() if len(value) > 1}
    historical = [
        relative(p)
        for p in sorted(BASE.rglob("*_mutation_report.json"))
        if p.parent != BASE
    ]
    all_rows = [item for group in groups for item in group["mutants"]]
    mutation_memberships = defaultdict(list)
    for group in groups:
        for row in group["mutants"]:
            mutation_memberships[
                (row["source"], row["reconstructed_mutant_sha256"])
            ].append(dict(group=group["group"], id=row["id"]))
    duplicate_mutations = [
        dict(source=key[0], mutated_source_sha256=key[1], cases=items)
        for key, items in mutation_memberships.items()
        if len(items) > 1
    ]
    audit_source_unchanged = all(
        digest((ROOT / item["path"]).read_bytes()) == item["current_sha256"]
        for group in groups
        for item in group["sources"]
    )
    summary = dict(
        schema_version=1,
        audited_utc=datetime.now(timezone.utc).isoformat(),
        audit_mode="Read-only evidence audit; no test or mutation re-executed; production code unchanged",
        auditor=relative(Path(__file__)),
        auditor_sha256=digest(Path(__file__).read_bytes()),
        counting_rule="Only nine current direct-child reports; one count per globally unique ID. Compile/import/collection errors, timeouts, skipped tests and zero tests never count as kills. Missing runtime source attestation is reported separately.",
        report_groups=len(groups),
        declared_mutants=sum(g["counts"]["declared"] for g in groups),
        execution_cases=len(all_rows),
        unique_source_mutations=len(mutation_memberships),
        source_mutation_uniqueness_rule="Canonical production path plus full reconstructed mutated-source SHA-256; this does not claim semantic non-equivalence of distinct byte edits.",
        duplicate_source_mutations=duplicate_mutations,
        unique_mutant_ids=len(memberships),
        duplicate_ids=duplicate_ids,
        reported_killed=sum(r["reported_killed"] for r in all_rows),
        actual_hash_bound_test_failures=sum(
            r["actual_test_failure"] and r["hash_bound_to_catalog"] for r in all_rows
        ),
        fully_verified_kills=sum(r["fully_verified_kill"] for r in all_rows),
        mutant_outcomes_not_counted_as_kills=dict(
            skipped_tests=sum(r["counts"]["skipped"] for r in all_rows),
            ignored_tests=sum(r["counts"]["ignored"] for r in all_rows),
            collection_or_fixture_errors=sum(r["counts"]["errors"] for r in all_rows),
            timeouts=sum(r["reported_status"] == "timeout" for r in all_rows),
            compile_or_import_or_execution_errors=sum(
                r["reported_status"]
                in (
                    "compile_error",
                    "execution_or_collection_error",
                    "execution_error",
                    "build_error",
                )
                for r in all_rows
            ),
            missing_runtime_source_receipt=sum(
                not r["explicit_runtime_source_receipt"] for r in all_rows
            ),
        ),
        legacy_missing_final_runtime_source_receipt=[
            r["id"] for r in all_rows if not r["explicit_runtime_source_receipt"]
        ],
        all_current_source_hashes_verified=all(
            g["source_hashes_verified"] for g in groups
        ),
        source_files_unchanged_during_audit=audit_source_unchanged,
        all_catalog_bindings_verified=all(g["catalog_verified"] for g in groups),
        catalogs_with_original_recorded_digest=sum(
            g["reported_manifest_sha256"] is not None for g in groups
        ),
        all_pristine_baselines_passed=all(
            b["valid"] for g in groups for b in g["baseline"]
        ),
        strict_runtime_provenance_gate_passed=all(
            r["fully_verified_kill"] for r in all_rows
        )
        and not duplicate_ids,
        excluded_historical_reports=historical,
        historical_reports_counted=0,
        notes=[
            "Mutant count is not test coverage or proof of complete correctness.",
            "Baseline cases overlap between groups; per-group test counts must not be presented as a unique-test total.",
            "Generic/script runner counts come from JUnit XML parsed during each run and saved in the reports. Temporary JUnit files are not retained; this audit independently reconciles the saved counts with complete text logs and source-hash receipts.",
            "Historical encoder evidence with missing runtime import receipts is excluded; the current report is independently audited by the same rules as other current reports.",
        ],
        groups=groups,
    )
    summary["audit_passed"] = bool(
        len(groups) == 9
        and len(all_rows) == len(memberships) == 110
        and summary["strict_runtime_provenance_gate_passed"]
        and all(g["evidence_hashes_and_results_valid"] for g in groups)
        and audit_source_unchanged
    )
    receipt = BASE / "encoder_mutation_receipt.json"
    if receipt.is_file():
        data = json.loads(receipt.read_text())
        group = next(item for item in groups if item["group"] == "encoder")
        expected = {item["id"]: item for item in group["mutants"]}
        expected["baseline"] = {
            **group["baseline"][0],
            "reconstructed_mutant_sha256": group["sources"][0]["current_sha256"],
        }
        receipt_checks = []
        for item in data["cases"]:
            recorded = expected[item["id"]]
            text = (ROOT / item["log"]).read_text()
            receipt_checks.append(
                item["log"] == recorded["log"]
                and item["log_sha256"] == recorded["log_sha256"]
                and item["source_sha256"] == recorded["reconstructed_mutant_sha256"]
                and item["import_path_and_sha_assertion_passed"] is True
                and item["exit_code"] == recorded["exit_code"]
                and record_counts_match(item["junit_counts"], recorded["counts"])
                and (
                    "Verified isolated production source: "
                    + item["isolated_source_path"]
                    + " "
                    + item["source_sha256"]
                )
                in text.splitlines()
            )
        receipt_valid = (
            len(data["cases"]) == len(expected)
            and {item["id"] for item in data["cases"]} == set(expected)
            and all(receipt_checks)
            and data["report_sha256"] == group["report_sha256"]
            and data["manifest_sha256"] == group["manifest_sha256"]
            and data["source_sha256"] == group["sources"][0]["current_sha256"]
            and data["harness_sha256"] == digest((ROOT / data["harness"]).read_bytes())
            and data["production_source_unchanged"] is True
        )
        summary["additional_encoder_receipt"] = dict(
            path=relative(receipt),
            sha256=digest(receipt.read_bytes()),
            verified=bool(receipt_valid),
            cases_checked=len(receipt_checks),
            cases_matching=sum(receipt_checks),
            harness_sha256=data["harness_sha256"],
        )
        summary["audit_passed"] &= receipt_valid
    path = BASE / "mutation_summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "audit_passed",
                    "report_groups",
                    "execution_cases",
                    "unique_source_mutations",
                    "duplicate_source_mutations",
                    "declared_mutants",
                    "unique_mutant_ids",
                    "duplicate_ids",
                    "reported_killed",
                    "actual_hash_bound_test_failures",
                    "fully_verified_kills",
                    "all_current_source_hashes_verified",
                    "all_catalog_bindings_verified",
                    "all_pristine_baselines_passed",
                    "strict_runtime_provenance_gate_passed",
                )
            },
            indent=2,
        )
    )
    raise SystemExit(0 if summary["audit_passed"] else 1)


if __name__ == "__main__":
    main()
