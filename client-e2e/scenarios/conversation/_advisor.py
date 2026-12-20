"""The consult_advisor call as the app server projects it (`_project_advisor`)."""

from __future__ import annotations

PROMPT = "Find a way to reproduce the stale read."
DETAIL = {
    "kind": "tool",
    "toolName": "vibe.consult_advisor",
    "input": {"question": "Is a held writer the right repro?"},
    "display": {
        "summary": "Seeking wisdom",
        "suffix": "",
        "verb": "Seeking",
        "message": "wisdom",
        "settledVerb": "Sought",
        "statusText": "Seeking wisdom",
    },
}
