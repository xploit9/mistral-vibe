"""Replay real consult_advisor calls against the real advisor model (a dev tool).

uv run python scripts/advisor_replay.py build DIR
    Scan $VIBE_HOME/logs/session/unified (sessions changed in the last DAYS days),
    rebuild each consult_advisor call's conversation, question and notes, and write
    DIR/cases.json.
uv run python scripts/advisor_replay.py run DIR LABEL [--only-failed] [--limit N] [--jobs N]
    Send every case through the `vibe` on sys.path (set PYTHONPATH to the tree under
    test), with your config and keyring key, and write DIR/results-LABEL.json. These are
    real, billed provider calls.
uv run python scripts/advisor_replay.py score DIR/results-LABEL.json ...
    Useful = advice returned and the last attempt did not end in a tool call; a returned
    answer whose last attempt was a tool call is a stub ("Let me check...").

DIR holds copies of your conversations: keep it outside the repository.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, cast
import uuid

from vibe.app_server._advisor import _OPENING_ENTRY_CHARS, AdvisorHistory, _clip
from vibe.app_server._session_projection import HISTORY_PAGE_WINDOW

VIBE_HOME = Path(os.environ.get("VIBE_HOME") or Path.home() / ".vibe")
ROOT = VIBE_HOME / "logs/session/unified"
DAYS = 7


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n\n".join(
        block["text"]
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )


def _session_items(session: Path) -> list[dict]:
    generation = json.loads((session / "CURRENT").read_text(encoding="utf-8"))[
        "generation"
    ]
    manifest = json.loads(
        (session / "generations" / generation / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    items: list[dict] = []
    for chunk in manifest["checkpoint"]["chunks"]:
        data = json.loads(
            (session / "chunks" / f"{chunk}.json").read_text(encoding="utf-8")
        )
        if isinstance(data, list):
            items += [
                item for item in data if isinstance(item, dict) and "message" in item
            ]
    return items


def _walk_blocks(
    blocks: list, results: dict, entries: list[dict], session: Path, current: Path
) -> list[dict]:
    """Record the tool calls of one assistant message; return its consult_advisor cases."""
    cases: list[dict] = []
    for block in blocks:
        if not (isinstance(block, dict) and block.get("type") == "tool_call"):
            continue
        arguments = (block.get("arguments") or {}).get("value") or {}
        result = results.get(block.get("id"))
        if block.get("name") == "consult_advisor":
            if result is None:
                continue
            cases.append({
                "session": session.name,
                "call_id": block.get("id"),
                "day": time.strftime("%m-%d", time.localtime(current.stat().st_mtime)),
                "question": str(arguments.get("question", ""))[:2000],
                "evidence": str(arguments.get("evidence", ""))[:5300],
                "original_outcome": result.get("outcome"),
                "original_text": _text(result.get("content"))[:3000],
                "entries": list(entries),
            })
            continue
        if result is None:
            continue
        entries.append({
            "kind": "effect",
            "tool": block.get("name") or "tool",
            "input": arguments if isinstance(arguments, dict) else {"value": arguments},
            "output": _clip(_text(result.get("content")), _OPENING_ENTRY_CHARS),
            "failed": result.get("outcome") == "failure",
        })
    return cases


def build(out: Path) -> None:
    since = time.time() - DAYS * 86400
    cases = []
    for session in sorted(ROOT.iterdir()):
        current = session / "CURRENT"
        if not current.is_file() or current.stat().st_mtime < since:
            continue
        try:
            items = _session_items(session)
        except (OSError, KeyError, ValueError):
            continue
        results = {
            item["message"].get("tool_call_id"): item["message"]
            for item in items
            if item["message"].get("role") == "tool"
        }
        entries: list[dict] = []
        for item in items:
            message = item["message"]
            role = message.get("role")
            if role == "user" and item.get("source") == "history":
                if text := _text(message.get("content")).strip():
                    entries.append({
                        "kind": "user",
                        "text": _clip(text, _OPENING_ENTRY_CHARS),
                    })
            elif role == "assistant":
                blocks = message.get("content") or []
                if text := _text(blocks).strip():
                    entries.append({
                        "kind": "assistant",
                        "text": _clip(text, _OPENING_ENTRY_CHARS),
                    })
                cases += _walk_blocks(
                    blocks if isinstance(blocks, list) else [],
                    results,
                    entries,
                    session,
                    current,
                )
    (out / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    ok = sum(case["original_outcome"] == "success" for case in cases)
    print(
        f"{len(cases)} cases, original success {ok} ({ok * 100 // max(1, len(cases))}%)"
    )


def _entries(raw: list[dict]) -> list[Any]:
    from vibe.app_server.models import (
        CompletedEffectState,
        FailedEffectState,
        GenericEffectDetail,
        PublicEffectEntry,
        PublicEntryGenerationStatus,
        PublicError,
        PublicMessageEntry,
        TextContentBlock,
    )
    from vibe.utils.tool_presentation import EffectCallDisplay, EffectResultDisplay

    common = {
        "session_id": "s",
        "created_at": 0,
        "updated_at": 0,
        "generation_status": PublicEntryGenerationStatus.COMPLETED,
    }
    out = []
    for index, entry in enumerate(raw):
        if entry["kind"] in {"user", "assistant"}:
            out.append(
                PublicMessageEntry(
                    id=str(index),
                    role=entry["kind"],
                    content=[TextContentBlock(text=entry["text"])],
                    **common,
                )
            )
            continue
        display = EffectResultDisplay(success=not entry["failed"], message="")
        state = (
            FailedEffectState(
                error=PublicError(code="tool_failed", message="failed"),
                output_text=entry["output"],
                display=display,
            )
            if entry["failed"]
            else CompletedEffectState(output_text=entry["output"], display=display)
        )
        out.append(
            PublicEffectEntry(
                id=str(index),
                title=entry["tool"],
                detail=GenericEffectDetail(
                    tool_name=entry["tool"],
                    display=EffectCallDisplay(summary=entry["tool"], status_text=""),
                    input=entry["input"],
                ),
                state=state,
                **common,
            )
        )
    return out


async def _owner_config() -> Any:
    from vibe.core.config.default_orchestrator import build_default_orchestrator
    from vibe.core.config.harness_files import (
        HarnessFilesManager,
        init_harness_files_manager,
    )
    from vibe.core.config.layers.model_catalog import (
        _catalog_layer,
        set_catalog_and_reload,
    )
    from vibe.core.model_catalog.cache import load_cached_model_catalog

    init_harness_files_manager("user")
    orchestrator = await build_default_orchestrator(
        harness_files=HarnessFilesManager(sources=("user",))
    )
    key = next(
        iter(
            json.loads(
                (VIBE_HOME / "model_catalog_cache.json").read_text(encoding="utf-8")
            )
        )
    )
    cached = load_cached_model_catalog(key)
    if cached is not None:
        await set_catalog_and_reload(
            orchestrator, _catalog_layer(orchestrator), cached[0], full=True
        )
    return orchestrator.config


async def run(
    out: Path, label: str, only_failed: bool, limit: int | None, jobs: int
) -> None:
    from vibe.app_server import _advisor

    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    if only_failed:
        cases = [case for case in cases if case["original_outcome"] != "success"]
    cases = cases[:limit] if limit else cases
    config = await _owner_config()
    print("advisor", _advisor.__file__, config.advisor_model, flush=True)

    attempts: dict[str, list[dict]] = {}
    current: dict[asyncio.Task[Any] | None, str] = {}
    real_complete_once = _advisor.complete_once

    async def recording_complete_once(**kwargs: Any) -> Any:
        reply = await real_complete_once(**kwargs)
        key = current.get(asyncio.current_task(), "?")
        attempts.setdefault(key, []).append({
            "finish": str(reply.finish_reason),
            "output_tokens": reply.usage.output_tokens,
            "text_chars": len(reply.text),
            "max_tokens": kwargs.get("max_tokens"),
            "thinking": kwargs.get("thinking"),
            "messages": len(kwargs.get("messages") or ()),
        })
        return reply

    _advisor.complete_once = recording_complete_once
    gate = asyncio.Semaphore(jobs)
    session_id = str(uuid.uuid4())

    async def one(case: dict) -> dict:
        async with gate:
            key = case["call_id"]
            current[asyncio.current_task()] = key
            entries = _entries(case["entries"])

            async def history() -> AdvisorHistory:
                return AdvisorHistory(
                    entries[-HISTORY_PAGE_WINDOW:],
                    has_older_entries=len(entries) > HISTORY_PAGE_WINDOW,
                )

            started = time.perf_counter()
            try:
                result = await _advisor.consult_mid_turn(
                    _advisor.AdvisorConsultArgs(
                        question=case["question"], evidence=case["evidence"]
                    ),
                    session_id=session_id,
                    history=history,
                    config=config,
                    # None: the provider's API key, as a headless run without a sign-in sends.
                    credentials_for=cast(Any, lambda _name: None),
                    budget=None,
                )
                outcome, text = "success", result.advice
            except Exception as exc:
                outcome, text = "failure", f"{type(exc).__name__}: {exc}"
            elapsed = time.perf_counter() - started
            row = {
                "call_id": key,
                "session": case["session"],
                "original_outcome": case["original_outcome"],
                "outcome": outcome,
                "seconds": round(elapsed, 1),
                "chars": len(text),
                "text": text,
                "attempts": attempts.get(key, []),
            }
            print(
                f"{outcome:8} {elapsed:6.1f}s {len(text):6} chars  was {case['original_outcome']:8} {[a['finish'] for a in row['attempts']]}",
                flush=True,
            )
            return row

    rows = await asyncio.gather(*(one(case) for case in cases))
    ok = sum(row["outcome"] == "success" for row in rows)
    summary = {
        "label": label,
        "cases": len(rows),
        "success": ok,
        "rate": round(ok / max(1, len(rows)), 3),
    }
    (out / f"results-{label}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary))


def score(paths: list[str]) -> None:
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = data["rows"]
        if not rows:
            continue
        useful = stub = failed = cut = 0
        kinds: dict[str, int] = {}
        for row in rows:
            last = row["attempts"][-1]["finish"] if row["attempts"] else "none"
            if row["outcome"] == "success" and last != "tool_call":
                useful += 1
                cut += last == "length"
            elif row["outcome"] == "success":
                stub += 1
            else:
                failed += 1
                reason = row["text"].split("Advisor unavailable. ")[-1][:70]
                kinds[reason] = kinds.get(reason, 0) + 1
        seconds = [row["seconds"] for row in rows]
        n = len(rows)
        print(
            f"{data['summary']['label']}: {n} cases | useful {useful} ({useful * 100 / n:.0f}%) | "
            f"stub {stub} | failed {failed} | cut-off-with-text {cut} | "
            f"median {statistics.median(seconds):.0f}s max {max(seconds):.0f}s"
        )
        for reason, count in sorted(kinds.items(), key=lambda kv: -kv[1]):
            print(f"    {count} x {reason}")
        first = [row["attempts"][0] for row in rows if row["attempts"]]
        if first:
            print(
                "    first-attempt finishes:",
                {
                    f: sum(a["finish"] == f for a in first)
                    for f in {a["finish"] for a in first}
                },
            )
            print(
                "    first-attempt output tokens median/max:",
                statistics.median(a["output_tokens"] for a in first),
                max(a["output_tokens"] for a in first),
            )


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["build", out]:
            build(Path(out))
        case ["run", out, label, *flags]:
            limit = (
                int(flags[flags.index("--limit") + 1]) if "--limit" in flags else None
            )
            jobs = int(flags[flags.index("--jobs") + 1]) if "--jobs" in flags else 6
            asyncio.run(run(Path(out), label, "--only-failed" in flags, limit, jobs))
        case ["score", *paths] if paths:
            score(paths)
        case _:
            sys.exit(__doc__)
