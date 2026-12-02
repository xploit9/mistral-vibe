from __future__ import annotations

from unittest.mock import AsyncMock, create_autospec

import pytest

from vibe.app_server.approvals.gate import (
    ApprovalGate,
    ApprovalPrompts,
    ApprovalRules,
    ApprovalTransport,
    OpenApproval,
    RuleAnswer,
    SessionMode,
    UserAnswer,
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
    bypass: bool, can_prompt: bool, rule: str, choice: str, bucket: str, source: str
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

    snapshot = gate.approval_provenance().model_dump(mode="json")
    assert snapshot[bucket] == {source: 1}
    assert snapshot["skip" if bucket == "execute" else "execute"] == {}
    assert snapshot["filesystem_enforcement"] is None
    assert snapshot["network_enforcement"] is None
    assert "sensitive_command_argument" not in str(snapshot)

    transport.answer.side_effect = RuntimeError("settlement failed")
    gate.opened(approval)
    await gate.wait_idle()

    assert gate.approval_provenance().model_dump(mode="json") == snapshot
