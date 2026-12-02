from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import cast

import pytest

from tests.e2e.agent_loop_characterization.support import (
    assistant_text_chunks,
    single_tool_call_chunks,
)
from tests.e2e.common import read_export, run_rust_vibe
from tests.e2e.mock_server import ChatCompletionsRequestPayload, StreamingMockServer

pytestmark = [pytest.mark.usefixtures("rust_cli", "setup_e2e_env")]


def _attempt_write_then_finish(
    request_index: int, payload: ChatCompletionsRequestPayload
) -> list[dict[str, object]]:
    if request_index:
        return assistant_text_chunks("Planning complete.")
    request = cast(dict[str, object], payload)
    tools = cast(list[dict[str, dict[str, str]]], request["tools"])
    write = next(
        tool["function"]["name"]
        for tool in tools
        if tool["function"]["name"].endswith("write_file")
    )
    return single_tool_call_chunks(
        call_id="read_only_check",
        tool_name=write,
        arguments={"path": "blocked.txt", "content": "This write must be refused."},
    )


@pytest.mark.parametrize(
    "streaming_mock_server", [_attempt_write_then_finish], indirect=True
)
def test_planning_worker_emits_events_and_exports_matching_receipt(
    e2e_workdir: Path, tmp_path: Path, streaming_mock_server: StreamingMockServer
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=e2e_workdir, check=True)
    (e2e_workdir / "fixture.txt").write_text("fixture\n", encoding="utf-8")
    fingerprint = run_rust_vibe(e2e_workdir, ["--verification-fingerprint"])
    assert fingerprint.returncode == 0, fingerprint.stderr
    digest = fingerprint.stdout.strip()
    assert len(digest) == 64

    receipts = tmp_path / "receipts.json"
    receipts.write_text(
        json.dumps([
            {
                "gate_id": "G1",
                "command_definition_digest": "a" * 64,
                "checked_tree_fingerprint": digest,
                "exit_status": 0,
                "checked_at": "2026-12-03T00:00:00Z",
            }
        ]),
        encoding="utf-8",
    )
    output_dir = tmp_path / "export"
    run = run_rust_vibe(
        e2e_workdir,
        [
            "-p",
            "Prepare a read-only plan",
            "--enabled-tools",
            "read_file",
            "--enabled-tools",
            "grep",
            "--auto-approve",
            "--output",
            "events",
            "--output-dir",
            str(output_dir),
            "--verification-receipts",
            str(receipts),
        ],
    )
    assert run.returncode == 0, run.stderr
    events = [json.loads(line) for line in run.stdout.splitlines()]
    assert [event["event"] for event in events] == [
        "run.started",
        "session.ready",
        "turn.started",
        "run.finished",
    ]
    assert events[-1]["outcome"] == "finished"

    export = read_export(output_dir)
    assert export.verification_receipts is not None
    assert export.verification_receipts[0].freshness == "matches"
    assert export.approval_provenance is not None
    assert export.approval_provenance.policy_at_snapshot == "bypass"
    assert export.approval_provenance.filesystem_enforcement is False
    assert export.approval_provenance.network_enforcement is False
    request = cast(dict[str, object], streaming_mock_server.requests[0])
    tools = cast(list[dict[str, dict[str, str]]], request["tools"])
    names = {tool["function"]["name"].rsplit(".", 1)[-1] for tool in tools}
    assert "read_file" in names
    assert not (e2e_workdir / "blocked.txt").exists()
    tool_results = [
        str(message.get("content", ""))
        for message in streaming_mock_server.requests[1].get("messages", [])
        if message.get("role") == "tool"
    ]
    assert any("denied" in result.lower() for result in tool_results), tool_results
