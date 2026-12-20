"""Task and interruption context reconstructed from saved session history."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json

from pydantic import ValidationError

from vibe.app_server.models import (
    CompletedEffectState,
    FailedEffectState,
    PublicCheckpointEntry,
    PublicEffectEntry,
    PublicGoal,
    PublicMessageEntry,
    PublicSessionState,
    PublicTurnStatus,
    ShellEffectDetail,
    TodoEffectDetail,
    TodoEffectOutput,
    TodoEffectStatus,
)

__all__ = [
    "InterruptionReceipt",
    "continuity_marker",
    "interrupted_turn_id",
    "interruption_receipt",
    "task_checkpoint",
]

_MAX_CONTEXT_BYTES = 2048
_MAX_RECEIPT_CALLS = 12
_CHECKPOINT_HEADER = (
    "Previous task context reconstructed from history. Prefer the current user message "
    "when it changes the task. "
    "Check the recorded evidence before claiming success or retrying an uncertain action."
)


@dataclass(frozen=True, slots=True)
class InterruptionReceipt:
    turn_id: str
    tool_calls: dict[str, str]
    tool_history_partial: bool
    queued_item_ids: list[str]
    queue_paused: bool
    previous_process_queue_unavailable: bool

    def details(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def continuity_marker(state: PublicSessionState) -> str | None:
    """The first new user input after a compaction or interruption needs context."""
    turn = state.latest_turn
    if turn is not None and turn.status is PublicTurnStatus.INTERRUPTED:
        return turn.id
    for entry in reversed(state.history or []):
        if isinstance(entry, PublicCheckpointEntry) and entry.kind == "compaction":
            return entry.id
        if isinstance(entry, PublicMessageEntry) and entry.role == "user":
            break
    return None


def _recovery_failed(entry: PublicEffectEntry) -> bool:
    return isinstance(entry.state, FailedEffectState) and entry.state.error.code in {
        "effect_recovery_failed",
        "interrupted",
    }


def interrupted_turn_id(
    state: PublicSessionState, *, previous_process: bool
) -> str | None:
    turn = state.latest_turn
    if turn is None:
        return None
    if turn.status is PublicTurnStatus.INTERRUPTED:
        return turn.id
    # The runtime may settle a stranded call and finish the earlier Turn before
    # the adapter opens. Its recorded recovery result still leaves effects unknown.
    if previous_process and any(
        isinstance(entry, PublicEffectEntry)
        and entry.turn_id == turn.id
        and _recovery_failed(entry)
        for entry in state.history or []
    ):
        return turn.id
    return None


def interruption_receipt(
    state: PublicSessionState, turn_id: str, *, previous_process: bool
) -> InterruptionReceipt:
    """Report recorded tool outcomes and leave unknown external effects uncertain."""
    history = state.history or []
    effects = [
        entry
        for entry in history
        if isinstance(entry, PublicEffectEntry)
        and entry.turn_id == turn_id
        and entry.tool_call_id is not None
    ]
    calls = {
        entry.tool_call_id: (
            entry.state.status
            if entry.state.status in {"completed", "failed", "skipped"}
            and not _recovery_failed(entry)
            else "uncertain"
        )
        for entry in effects[-_MAX_RECEIPT_CALLS:]
        if entry.tool_call_id is not None
    }
    queue = state.turn_queue
    first = history[0] if history else None
    starts_at_turn_start = (
        first is not None
        and first.turn_id == turn_id
        and isinstance(first, PublicMessageEntry)
        and first.source == "turn_start"
    )
    return InterruptionReceipt(
        turn_id=turn_id,
        tool_calls=calls,
        tool_history_partial=(
            (
                state.history_before_cursor is not None
                and first is not None
                and first.turn_id == turn_id
                and not starts_at_turn_start
            )
            or len(effects) > _MAX_RECEIPT_CALLS
        ),
        queued_item_ids=[item.id for item in queue.items],
        queue_paused=queue.paused,
        previous_process_queue_unavailable=previous_process,
    )


def task_checkpoint(
    state: PublicSessionState,
    goal: PublicGoal | None,
    *,
    receipt: InterruptionReceipt | None = None,
) -> str | None:
    """Keep recent explicit user intent and recorded progress within a byte cap."""
    messages = [
        entry
        for entry in reversed(state.history or [])
        if isinstance(entry, PublicMessageEntry) and entry.text.strip()
    ]
    users = [
        entry
        for entry in messages
        if entry.role == "user" and entry.source in {"turn_start", "turn_steer"}
    ]
    progress = next(
        (
            entry.text
            for entry in messages
            if entry.role == "assistant"
            and entry.generation_status == "completed"
            and (entry.outcome is None or entry.outcome.type == "committed")
        ),
        "",
    )
    sections: dict[str, str] = {}
    if receipt is not None:
        sections["interrupted_turn"] = receipt.turn_id
        uncertain = [
            call_id
            for call_id, status in receipt.tool_calls.items()
            if status == "uncertain"
        ]
        if uncertain:
            sections["uncertain_tool_call_ids"] = ", ".join(uncertain)
        if receipt.tool_history_partial:
            sections["tool_history"] = "partial"
        if receipt.previous_process_queue_unavailable:
            sections["previous_process_queue"] = "unavailable"
    if users:
        sections["latest_user_request_or_steering"] = users[0].text
    if goal is not None:
        sections["saved_goal"] = goal.objective
        sections["saved_goal_status"] = goal.status.value
    if len(users) > 1 and users[0].source == "turn_steer":
        opener = next(
            (
                entry
                for entry in users[1:]
                if entry.source == "turn_start" and entry.turn_id == users[0].turn_id
            ),
            None,
        )
        if opener is not None:
            sections["earlier_user_request"] = opener.text
    _recorded_progress(state, sections)
    if progress:
        sections["previous_assistant_report_unverified"] = progress
    if not sections:
        return None

    # Trim field values while keeping the labels and valid JSON.
    while True:
        checkpoint = f"{_CHECKPOINT_HEADER}\n{json.dumps(sections, ensure_ascii=True)}"
        if len(checkpoint) <= _MAX_CONTEXT_BYTES:
            return checkpoint
        key = max(sections, key=lambda field: len(sections[field]))
        value = sections[key]
        sections[key] = value[: len(value) * 3 // 4]


def _recorded_progress(state: PublicSessionState, sections: dict[str, str]) -> None:
    for entry in reversed(state.history or []):
        if not isinstance(entry, PublicEffectEntry):
            continue
        if (
            "last_shell_result" not in sections
            and isinstance(entry.detail, ShellEffectDetail)
            and isinstance(entry.state, CompletedEffectState | FailedEffectState)
            and not _recovery_failed(entry)
        ):
            # The command and raw output may contain credentials. A result ID
            # lets the model refer to the original evidence when it is available.
            status = (
                "passed"
                if isinstance(entry.state, CompletedEffectState)
                and entry.state.display.success
                else "failed"
            )
            sections["last_shell_result"] = (
                f"{entry.tool_call_id or entry.id}: {status}"
            )
        if (
            "pending_todos" not in sections
            and isinstance(entry.detail, TodoEffectDetail)
            and isinstance(entry.state, CompletedEffectState)
            and entry.state.display.success
        ):
            try:
                todos = TodoEffectOutput.model_validate(entry.state.output)
            except ValidationError:
                continue
            remaining = [
                item.content
                for item in todos.todos
                if item.status
                in {TodoEffectStatus.IN_PROGRESS, TodoEffectStatus.PENDING}
            ]
            sections["pending_todos"] = " | ".join(remaining[:4])
            if remaining:
                sections["next_action_from_todos"] = remaining[0]
        if "last_shell_result" in sections and "pending_todos" in sections:
            break
