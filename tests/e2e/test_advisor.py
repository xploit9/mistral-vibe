from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.e2e.agent_loop_characterization.support import (
    assistant_text_chunks,
    single_tool_call_chunks,
)
from tests.e2e.common import read_export, run_rust_vibe, write_e2e_config
from tests.e2e.mock_server import ChatCompletionsRequestPayload, StreamingMockServer

_MODEL_ID = "mistral-large-4-0"
_ADVICE = "Measure the failure before changing the cache."
_TASK = "Ask the configured advisor about the cache decision."
_BRIEF = "Could a stale-read test settle the cache decision?"
_UNFORWARDED = "Unrelated detail retained by the main agent."
_CONSULT = """
async function main() {
  await tools.agents.spawn({
    config_name: "vibe-advisor",
    name: "cache-opinion",
    message: "Could a stale-read test settle the cache decision?"
  });
  for (let attempt = 0; attempt < 60; attempt++) {
    const { agents } = await tools.agents.list({});
    const advisor = agents.find((agent) => agent.name === "cache-opinion");
    if (advisor && advisor.status !== "running") return advisor;
    await tools.self.sleep({ seconds: 0.2 });
  }
  return "Advisor did not finish";
}
"""


def _main_answer(
    _index: int, request: ChatCompletionsRequestPayload
) -> list[dict[str, object]]:
    messages = request.get("messages", [])
    results = [m.get("content", "") for m in messages if m.get("role") == "tool"]
    if not results:
        return single_tool_call_chunks(
            call_id="consult_cache_advisor",
            tool_name="run_typescript",
            arguments={"code": _CONSULT},
        )
    if _ADVICE in json.dumps(messages):
        return assistant_text_chunks("The advisor recommended a stale-read test.")
    return assistant_text_chunks(f"Advice unavailable: {results}")


def _advisor_answer(
    index: int, _request: ChatCompletionsRequestPayload
) -> list[dict[str, object]]:
    if index == 0:
        return single_tool_call_chunks(
            call_id="advisor_write_attempt",
            tool_name="write_file",
            arguments={
                "path": "advisor-must-not-edit.txt",
                "content": "Unexpected advisory write.",
            },
        )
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
    assert all(
        request.get("model") == "mock-model"
        for request in streaming_mock_server.requests
    )
    assert "vibe-advisor" in json.dumps(
        streaming_mock_server.requests[0].get("messages", [])
    )
    advisor_request, advisor_after_denial = advisor.requests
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
    [child] = export.subagents
    assert child.agent_type == "vibe-advisor"
    assert child.model == _MODEL_ID
