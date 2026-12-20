from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from threading import Event

import pytest

from tests.e2e.agent_loop_characterization.support import assistant_text_chunks
from tests.e2e.common import read_export, run_rust_vibe, write_e2e_config
from tests.e2e.mock_server import ChatCompletionsRequestPayload, StreamingMockServer

pytestmark = [pytest.mark.usefixtures("rust_cli", "setup_e2e_env")]


def _answer(
    _index: int, _request: ChatCompletionsRequestPayload
) -> list[dict[str, object]]:
    return assistant_text_chunks('{"status":"ready"}')


@pytest.mark.parametrize(
    "conflict", [False, True], ids=["retry", "publication-conflict"]
)
def test_claim_survives_concurrent_launch(
    e2e_workdir: Path, tmp_path: Path, conflict: bool
) -> None:
    entered = Event()
    release = Event()

    def blocked_answer(
        index: int, request: ChatCompletionsRequestPayload
    ) -> list[dict[str, object]]:
        entered.set()
        assert release.wait(35), "test did not release the model"
        return _answer(index, request)

    output_dir = tmp_path / "worker"
    common = [
        "-p",
        "Run this worker once",
        "--output",
        "events",
        "--output-dir",
        str(output_dir),
    ]
    args = [*common, "--run-id", "worker-7"]
    status_args = ["--run-status", str(output_dir)]
    model = StreamingMockServer(chunk_factory=blocked_answer)
    model.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            write_e2e_config(Path(os.environ["VIBE_HOME"]), model.api_base)
            first = executor.submit(run_rust_vibe, e2e_workdir, args)
            try:
                assert entered.wait(35), "first worker never reached its model"
                pending = run_rust_vibe(e2e_workdir, status_args)
                assert pending.returncode == 0, pending.stderr
                assert json.loads(pending.stdout) == {
                    "schema_version": 1,
                    "state": "unsettled",
                    "run_id": "worker-7",
                }
                claim = json.loads(
                    (output_dir / "run-claim.json").read_text(encoding="utf-8")
                )
                assert claim["run_id"] == "worker-7"
                assert claim["pid"] > 0
                assert isinstance(claim["process_start_time"], int)
                for retry_args in (args, common, [*common, "--run-id", "other-worker"]):
                    retry = run_rust_vibe(e2e_workdir, retry_args, timeout=10)
                    assert retry.returncode == 1, retry.stderr
                    assert "already exists" in retry.stderr
                    assert len(model.requests) == 1
                if conflict:
                    (output_dir / "export.json").write_text(
                        "occupied", encoding="utf-8"
                    )
            finally:
                release.set()
            original = first.result(timeout=45)
            assert len(model.requests) == 1
    finally:
        model.stop()

    terminal = json.loads(original.stdout.splitlines()[-1])
    status = run_rust_vibe(e2e_workdir, status_args)
    if conflict:
        assert original.returncode == terminal["exit_code"] == 2
        assert terminal["outcome"] == "infrastructure_failure"
        assert (output_dir / "export.json").read_text(encoding="utf-8") == "occupied"
        assert status.returncode == 1
        assert not status.stdout
        return
    assert original.returncode == terminal["exit_code"] == 0, original.stderr
    assert status.returncode == 0, status.stderr
    export = read_export(output_dir)
    assert export.run_id == "worker-7"
    assert json.loads(status.stdout) == {
        "schema_version": 1,
        "state": "settled",
        "run_id": export.run_id,
        "outcome": export.outcome,
        "exit_code": export.exit_code,
        "session_id": export.session_id,
    }


@pytest.mark.parametrize("streaming_mock_server", [_answer], indirect=True)
@pytest.mark.parametrize(
    "case",
    [
        "passed",
        "stale",
        "definition_mismatch",
        "duplicate",
        "missing",
        "unsuccessful",
        "receipts_unavailable",
        "unknown_tree",
    ],
)
def test_required_verification_controls_exit_and_export(
    e2e_workdir: Path,
    tmp_path: Path,
    streaming_mock_server: StreamingMockServer,
    case: str,
) -> None:
    checked = e2e_workdir
    if case == "unknown_tree":
        checked = tmp_path / "checked"
        checked.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=checked, check=True)
    source = checked / "checked.txt"
    source.write_text("original", encoding="utf-8")
    fingerprint = run_rust_vibe(checked, ["--verification-fingerprint"])
    assert fingerprint.returncode == 0, fingerprint.stderr
    digest = "a" * 64
    receipt = {
        "gate_id": "typecheck",
        "command_definition_digest": "b" * 64
        if case == "definition_mismatch"
        else digest,
        "checked_tree_fingerprint": fingerprint.stdout.strip(),
        "exit_status": 1 if case == "unsuccessful" else 0,
        "checked_at": "2026-12-03T00:00:00Z",
    }
    receipts = tmp_path / "receipts.json"
    if case != "receipts_unavailable":
        claims = {"missing": [], "duplicate": [receipt, receipt]}.get(case, [receipt])
        receipts.write_text(json.dumps(claims), encoding="utf-8")
    if case == "stale":
        source.write_text("edited after check", encoding="utf-8")

    out = tmp_path / "result"
    contract_args: list[str] = []
    if case == "passed":
        schema_path = tmp_path / "schema.json"
        schema_path.write_text('{"const":{"status":"ready"}}', encoding="utf-8")
        contract_args = [
            "--output-schema",
            str(schema_path),
            "--run-id",
            "verified-worker",
        ]
    result = run_rust_vibe(
        e2e_workdir,
        [
            "-p",
            "Return a status",
            "--output-dir",
            str(out),
            "--output",
            "events",
            "--verification-receipts",
            str(receipts),
            "--require-verification",
            f"typecheck@{digest}",
            *contract_args,
        ],
    )
    export = read_export(out)
    assert export.verification is not None
    assert [(check.gate_id, check.status) for check in export.verification] == [
        ("typecheck", case)
    ]
    expected_outcome, expected_code = (
        ("finished", 0) if case == "passed" else ("verification_failed", 3)
    )
    assert result.returncode == export.exit_code == expected_code, result.stderr
    event = json.loads(result.stdout.splitlines()[-1])
    assert event["outcome"] == export.outcome == expected_outcome
    assert event["exit_code"] == result.returncode
    assert len(streaming_mock_server.requests) == 1
    if case == "unknown_tree":
        assert (
            "Warning: verification worktree fingerprint could not be read:"
            in result.stderr
        )
    if case == "passed":
        assert export.run_id == "verified-worker"
        assert export.structured_result is not None
        assert export.structured_result.value == {"status": "ready"}


def _null_answer(
    _index: int, _request: ChatCompletionsRequestPayload
) -> list[dict[str, object]]:
    return assistant_text_chunks("null")


def _invalid_answer(
    _index: int, _request: ChatCompletionsRequestPayload
) -> list[dict[str, object]]:
    return assistant_text_chunks('Report: {"status":"ready"}')


@pytest.mark.parametrize(
    ("streaming_mock_server", "format_name", "schema", "expected_error"),
    [
        (_answer, "events", {"type": "object", "required": ["status"]}, None),
        (_answer, "streaming", {"type": "object"}, None),
        (_answer, "text", {"type": "object"}, None),
        (_answer, "json", {"type": "object"}, None),
        (_null_answer, "text", {"type": "null"}, None),
        (_answer, "events", {"type": "integer"}, "schema_mismatch"),
        (_invalid_answer, "events", {"type": "object"}, "invalid_json"),
        (_answer, "events", {"$ref": "https://example.invalid/schema"}, "preflight"),
    ],
    indirect=["streaming_mock_server"],
)
def test_output_schema_checks_the_committed_model_answer(
    e2e_workdir: Path,
    tmp_path: Path,
    streaming_mock_server: StreamingMockServer,
    format_name: str,
    schema: dict[str, object],
    expected_error: str | None,
) -> None:
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    out = tmp_path / "result"
    result = run_rust_vibe(
        e2e_workdir,
        [
            "-p",
            "Return a status",
            "--output-dir",
            str(out),
            "--run-id",
            "schema-job",
            "--output",
            format_name,
            "--output-schema",
            str(schema_path),
        ],
    )
    export = read_export(out)
    if expected_error == "preflight":
        assert result.returncode == export.exit_code == 1, result.stderr
        assert export.outcome == "usage_error"
        assert not streaming_mock_server.requests
    elif expected_error is not None:
        assert result.returncode == export.exit_code == 3, result.stderr
        assert export.outcome == "invalid_result"
        assert export.error is not None and export.error.code == expected_error
        assert export.structured_result is None
    else:
        assert result.returncode == export.exit_code == 0, result.stderr
        assert export.structured_result is not None
        expected_value = None if schema.get("type") == "null" else {"status": "ready"}
        assert export.structured_result.value == expected_value
        assert "Return the final answer as a single JSON value" in json.dumps(
            streaming_mock_server.requests[0]
        )
    if format_name == "events":
        final_event = json.loads(result.stdout.splitlines()[-1])
        assert final_event["outcome"] == export.outcome
        assert final_event["exit_code"] == result.returncode
