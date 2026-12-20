from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, create_autospec

import pytest

from vibe.app_server._session_api_path import SessionApiPath
from vibe.app_server.approvals._provenance import ApprovalProvenance
from vibe.app_server.approvals.gate import (
    ApprovalGate,
    ApprovalPrompts,
    ApprovalRules,
    ApprovalTransport,
    OpenApproval,
    RuleAnswer,
    RuleDecision,
    SessionMode,
    UserAnswer,
    UserChoice,
)
from vibe.app_server.approvals.policy import ConversationFacts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bypass", "can_prompt", "rule", "choice", "bucket", "source"),
    [
        (False, True, "ask", "approve", "execute", "user"),
        (False, True, "ask", "deny", "skip", "user"),
        (False, False, "ask", "approve", "skip", "headless"),
        (False, False, "allow", "deny", "execute", "config"),
        (True, False, "ask", "deny", "execute", "bypass"),
        (True, False, "deny", "approve", "skip", "never"),
    ],
)
async def test_approval_provenance_counts_only_sanitized_settled_decisions(
    bypass: bool,
    can_prompt: bool,
    rule: RuleDecision,
    choice: UserChoice,
    bucket: str,
    source: str,
) -> None:
    transport = create_autospec(ApprovalTransport, instance=True)
    rules = create_autospec(ApprovalRules, instance=True)
    rules.builtin_mode.return_value = "ask"
    rules.decide.return_value = RuleAnswer(rule)
    prompts = create_autospec(ApprovalPrompts, instance=True)
    prompts.ask.return_value = UserAnswer(choice)
    gate = ApprovalGate(
        root_session_id="session",
        transport=transport,
        rules=rules,
        prompts=prompts,
        mode=SessionMode(lambda: bypass, lambda: False, lambda: can_prompt),
        record=AsyncMock(),
        facts=lambda _: ConversationFacts(None, ()),
    )
    approval = OpenApproval(
        "callback",
        "session",
        "turn",
        "call",
        "file_system.bash",
        {"command": "sensitive_command_argument"},
        builtin=True,
    )

    gate.opened(approval)
    await gate.wait_idle()

    snapshot = gate.approval_provenance("ask").model_dump(mode="json")
    assert snapshot[bucket] == {source: 1}
    assert snapshot["skip" if bucket == "execute" else "execute"] == {}
    assert snapshot["filesystem_enforcement"] is None
    assert snapshot["network_enforcement"] is None
    assert "sensitive_command_argument" not in str(snapshot)

    transport.answer.side_effect = RuntimeError("settlement failed")
    gate.opened(approval)
    await gate.wait_idle()

    assert gate.approval_provenance("ask").model_dump(mode="json") == snapshot


@pytest.mark.parametrize(
    ("gate_bypass", "expected"), [(False, "accept_edits"), (True, "bypass")]
)
def test_session_api_provenance_reports_gate_bypass_over_runtime_policy(
    gate_bypass: bool, expected: str
) -> None:
    gate = create_autospec(ApprovalGate, instance=True)
    gate.approval_provenance.side_effect = lambda policy: ApprovalProvenance(
        policy_at_snapshot=policy
    )
    gate.mode = SessionMode(lambda: gate_bypass, lambda: False, lambda: False)
    path = cast(Any, SessionApiPath.__new__(SessionApiPath))
    path._gate = gate
    path._adapter = SimpleNamespace(
        _context=SimpleNamespace(sandbox_skills=None),
        _runtime=SimpleNamespace(
            active_approval_policy=SimpleNamespace(name="accept-edits")
        ),
    )

    snapshot = path.approval_provenance()

    assert snapshot is not None
    assert snapshot["policy_at_snapshot"] == expected
    assert snapshot["filesystem_enforcement"] is False
    assert snapshot["network_enforcement"] is False
    gate.approval_provenance.assert_called_once_with(expected)
