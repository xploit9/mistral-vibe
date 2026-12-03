from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Event

import pytest

from tests.e2e.agent_loop_characterization.support import (
    assistant_text_chunks,
    single_tool_call_chunks,
    tool_result_content,
)
from tests.e2e.common import read_export, run_rust_vibe, write_e2e_config
from tests.e2e.mock_server import ChatCompletionsRequestPayload, StreamingMockServer

_MODEL_ID = "mistral-large-4-0"
_ADVICE = "Measure the failure before changing the cache."
_TASK = "Ask the configured advisor about the cache decision."
_BRIEF = "Could a stale-read test settle the cache decision?"
_OTHER_BRIEF = "Review the spelling of the table headings."
_OTHER_REPLY = "The headings should use sentence case."
_AUTOMATIC_REPLY = "Check how the cache handles writes."
_UNFORWARDED = "Unrelated detail retained by the main agent."
_SPAWN_CALL = "consult_cache_advisor"
_WAIT_CALL = "wait_for_cache_advisor"
_NEXT_WAIT_CALL = "wait_after_unrelated_reply"
_parent_waiting = Event()
_parent_saw_other_reply = Event()
_CONSULT = """
async function main() {
  await tools.agents.spawn({
    config_name: "vibe-advisor",
    name: "cache-opinion",
    message: "Could a stale-read test settle the cache decision?"
  });
  return await tools.agents.spawn({
    config_name: "vibe-advisor",
    name: "headings-opinion",
    message: "Review the spelling of the table headings."
  });
}
"""


def _main_answer(
    _index: int, request: ChatCompletionsRequestPayload
) -> list[dict[str, object]]:
    messages = request.get("messages", [])
    received = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    if _SPAWN_CALL not in received:
        _parent_waiting.clear()
        _parent_saw_other_reply.clear()
        return single_tool_call_chunks(
            call_id=_SPAWN_CALL,
            tool_name="run_typescript",
            arguments={"code": _CONSULT},
        )
    if _ADVICE in json.dumps(messages):
        return assistant_text_chunks("The advisor recommended a stale-read test.")
    if _WAIT_CALL not in received:
        _parent_waiting.set()
        return single_tool_call_chunks(
            call_id=_WAIT_CALL, tool_name="wait", arguments={"timeout_ms": 10_000}
        )
    if _NEXT_WAIT_CALL not in received and _OTHER_REPLY in json.dumps(messages):
        _parent_saw_other_reply.set()
        return single_tool_call_chunks(
            call_id=_NEXT_WAIT_CALL, tool_name="wait", arguments={"timeout_ms": 10_000}
        )
    return assistant_text_chunks("The advisor's advice was unavailable.")


def _advisor_answer(
    _index: int, request: ChatCompletionsRequestPayload
) -> list[dict[str, object]]:
    messages = request.get("messages", [])
    if _TASK in json.dumps(messages):
        return assistant_text_chunks(_AUTOMATIC_REPLY)
    if _OTHER_BRIEF in json.dumps(messages):
        assert _parent_waiting.wait(timeout=8)
        return assistant_text_chunks(_OTHER_REPLY)
    if not any(message.get("role") == "tool" for message in messages):
        return single_tool_call_chunks(
            call_id="advisor_write_attempt",
            tool_name="write_file",
            arguments={
                "path": "advisor-must-not-edit.txt",
                "content": "Unexpected advisory write.",
            },
        )
    assert _parent_saw_other_reply.wait(timeout=8)
    return assistant_text_chunks(_ADVICE)


@pytest.mark.usefixtures("rust_cli", "setup_e2e_env")
@pytest.mark.parametrize("streaming_mock_server", [_main_answer], indirect=True)
def test_advisor_is_ready_on_session_start_and_returns_to_the_main_model(
    e2e_workdir: Path, tmp_path: Path, streaming_mock_server: StreamingMockServer
) -> None:
    advisor = StreamingMockServer(chunk_factory=_advisor_answer)
    advisor.start()
    try:
        home = Path(os.environ["VIBE_HOME"])
        write_e2e_config(
            home,
            streaming_mock_server.api_base,
            settings=[f'advisor_model = "{_MODEL_ID}"', "enable_model_catalog = false"],
        )
        with (home / "config.toml").open("a", encoding="utf-8") as config:
            config.write(
                f"""

[[providers]]
name = "mock-advisor"
api_base = "{advisor.api_base}"
api_key_env_var = "MISTRAL_API_KEY"
backend = "generic"

[[models]]
name = "{_MODEL_ID}"
alias = "{_MODEL_ID}"
display_name = "Mistral Large 4"
provider = "mock-advisor"
"""
            )
        output_dir = tmp_path / "out"
        result = run_rust_vibe(
            e2e_workdir,
            [
                "-p",
                f"{_TASK} {_UNFORWARDED}",
                "--auto-approve",
                "--time-limit",
                "30",
                "--output-dir",
                str(output_dir),
            ],
        )
    finally:
        advisor.stop()

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "The advisor recommended a stale-read test."
    assert len(streaming_mock_server.requests) == 4
    first, waiting, unrelated, final = streaming_mock_server.requests
    assert all(
        request.get("model") == "mock-model"
        for request in streaming_mock_server.requests
    )
    system = json.dumps(first.get("messages", []))
    assert "vibe-advisor" in system
    assert _AUTOMATIC_REPLY in system
    assert "standalone `wait`" in system
    assert "timeout_ms: 10000" in system
    assert "`source.agent_name` matches the consultation name" in system
    assert _ADVICE not in json.dumps(waiting.get("messages", []))
    assert json.loads(tool_result_content(unrelated, call_id=_WAIT_CALL)) == {
        "reason": "input_available"
    }
    unrelated_messages = json.dumps(unrelated.get("messages", []))
    assert "headings-opinion:" in unrelated_messages
    assert _OTHER_REPLY in unrelated_messages
    assert _ADVICE not in unrelated_messages
    assert json.loads(tool_result_content(final, call_id=_NEXT_WAIT_CALL)) == {
        "reason": "input_available"
    }
    assert "cache-opinion:" in json.dumps(final.get("messages", []))
    assert _ADVICE in json.dumps(final.get("messages", []))
    advisor_request, advisor_after_denial = [
        request
        for request in advisor.requests
        if _BRIEF in json.dumps(request.get("messages", []))
    ]
    assert advisor_request.get("model") == _MODEL_ID
    advisor_messages = json.dumps(advisor_request.get("messages", []))
    assert _BRIEF in advisor_messages
    assert _UNFORWARDED not in advisor_messages
    assert not (e2e_workdir / "advisor-must-not-edit.txt").exists()
    refusal = " ".join(
        str(message.get("content", ""))
        for message in advisor_after_denial.get("messages", [])
        if message.get("role") == "tool"
    )
    assert "denied" in refusal.lower()
    export = read_export(output_dir)
    assert export.subagents is not None
    assert {child.agent_name for child in export.subagents} == {
        "cache-opinion",
        "headings-opinion",
    }
    assert all(
        child.agent_type == "vibe-advisor"
        and child.model == _MODEL_ID
        and child.status == "idle"
        for child in export.subagents
    )
