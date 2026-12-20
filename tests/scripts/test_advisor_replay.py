from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import advisor_replay


def test_score_skips_result_files_without_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "results-empty.json"
    results.write_text(
        json.dumps({"summary": {"label": "empty"}, "rows": []}), encoding="utf-8"
    )

    advisor_replay.score([str(results)])

    assert capsys.readouterr().out == ""


def test_score_skips_first_attempt_stats_when_no_case_reached_the_provider(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "results-off.json"
    results.write_text(
        json.dumps({
            "summary": {"label": "off"},
            "rows": [
                {
                    "outcome": "failure",
                    "text": "Advisor unavailable. disabled",
                    "attempts": [],
                    "seconds": 0.1,
                }
            ],
        }),
        encoding="utf-8",
    )

    advisor_replay.score([str(results)])

    output = capsys.readouterr().out
    assert "off: 1 cases | useful 0 (0%) | stub 0 | failed 1" in output
    assert "first-attempt" not in output


def _write_session(root: Path, items: list[dict[str, object]]) -> None:
    session = root / "session-a"
    generation = session / "generations" / "g1"
    chunks = session / "chunks"
    generation.mkdir(parents=True)
    chunks.mkdir()
    (session / "CURRENT").write_text(json.dumps({"generation": "g1"}), encoding="utf-8")
    (generation / "manifest.json").write_text(
        json.dumps({"checkpoint": {"chunks": ["c1"]}}), encoding="utf-8"
    )
    (chunks / "c1.json").write_text(json.dumps(items), encoding="utf-8")


@pytest.mark.asyncio
async def test_run_caps_advisor_history_at_the_latest_500_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from vibe.app_server import _advisor
    from vibe.app_server._advisor import AdvisorHistory

    out = tmp_path / "out"
    out.mkdir()
    case = {
        "session": "session-a",
        "call_id": "consult-1",
        "question": "Which test?",
        "evidence": "",
        "original_outcome": "success",
        "entries": [{"kind": "user", "text": f"entry {i}"} for i in range(501)],
    }
    (out / "cases.json").write_text(json.dumps([case]), encoding="utf-8")
    captured: list[AdvisorHistory] = []

    async def consult_mid_turn(
        _args: object, *, history: Any, **_: object
    ) -> _advisor.AdvisorConsultResult:
        loaded: AdvisorHistory = await history()
        captured.append(loaded)
        return _advisor.AdvisorConsultResult(model="model", advice="ok")

    async def owner_config() -> SimpleNamespace:
        return SimpleNamespace(advisor_model="")

    monkeypatch.setattr(advisor_replay, "_owner_config", owner_config)
    monkeypatch.setattr(_advisor, "consult_mid_turn", consult_mid_turn)
    monkeypatch.setattr(_advisor, "complete_once", None)

    await advisor_replay.run(out, "capped", False, None, 1)

    [history] = captured
    assert len(history.entries) == 500
    assert history.has_older_entries is True
    assert history.entries[0].id == "1"
    assert history.entries[-1].id == "500"


def test_build_clips_stored_conversation_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs = tmp_path / "logs"
    _write_session(
        logs,
        [
            {
                "source": "history",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"USER-START {'u' * 9_000} USER-END"}
                    ],
                },
            },
            {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_call",
                            "id": "bash-1",
                            "name": "bash",
                            "arguments": {"value": {"command": "pytest"}},
                        }
                    ],
                }
            },
            {
                "message": {
                    "role": "tool",
                    "tool_call_id": "bash-1",
                    "outcome": "success",
                    "content": [
                        {"type": "text", "text": f"TOOL-START {'o' * 9_000} TOOL-END"}
                    ],
                }
            },
            {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_call",
                            "id": "advice-1",
                            "name": "consult_advisor",
                            "arguments": {"value": {"question": "Which test?"}},
                        }
                    ],
                }
            },
            {
                "message": {
                    "role": "tool",
                    "tool_call_id": "advice-1",
                    "outcome": "success",
                    "content": [{"type": "text", "text": "Advice"}],
                }
            },
        ],
    )
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(advisor_replay, "ROOT", logs)

    advisor_replay.build(out)

    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    assert len(cases) == 1
    user_text = cases[0]["entries"][0]["text"]
    output_text = cases[0]["entries"][1]["output"]
    for text, start, end in (
        (user_text, "USER-START", "USER-END"),
        (output_text, "TOOL-START", "TOOL-END"),
    ):
        assert len(text) < 8_100
        assert text.startswith(start)
        assert text.endswith(end)
        assert "characters cut" in text
