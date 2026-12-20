from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import tomllib
from typing import Any

import httpx
import pytest
import respx
import tomli_w

from vibe.app_server._advisor import ADVISOR_GUIDANCE
from vibe.app_server.host import AppServerHost
from vibe.app_server.models import CompletedEffectState, PublicEffectEntry
from vibe.app_server.protocol import ConfigWriteOpWire
from vibe.app_server.session import AppServerSession

_MODEL = "mistral-large-4-0"
_BRIEF = "Review my cache strategy independently."
_CONSULT = """
async function main() {
  await tools.agents.spawn({
    config_name: "vibe-advisor", name: "live-advisor", message: "Review my cache strategy independently."
  });
  for (let attempt = 0; attempt < 50; attempt++) {
    const { agents } = await tools.agents.list({});
    const child = agents.find((agent) => agent.name === "live-advisor");
    if (child && child.status !== "running") return child;
    await tools.self.sleep({ seconds: 0.2 });
  }
  return "Advisor did not settle";
}
"""


@pytest.mark.both_paths
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["on", "disabled", "denied"])
async def test_the_advisor_guidance_and_agent_type_follow_the_tool(
    mode: str,
    config_dir: Path,
    backend_contract_host: AppServerHost,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    config_file = config_dir / "config.toml"
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    config["advisor_model"] = _MODEL
    if mode == "disabled":
        config["disabled_tools"] = ["consult_advisor"]
    elif mode == "denied":
        config["tools"] = {"consult_advisor": {"permission": "never"}}
    config_file.write_text(tomli_w.dumps(config), encoding="utf-8")

    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return backend_contract_mistral_response("Done.")

    backend_contract_mistral_api.mock(side_effect=respond)
    session = await backend_contract_host.open_session()
    try:
        _ = [event async for event in session.act("Say done.")]
    finally:
        await session.close()

    [body] = bodies
    system = "\n".join(
        message["content"]
        for message in body["messages"]
        if message["role"] == "system"
    )
    tools = [tool["function"]["name"] for tool in body.get("tools", [])]
    if mode == "on":
        assert "## Advisor" in system
        assert "`vibe-advisor`" in system
        assert "consult_advisor" in tools
    else:
        assert "## Advisor" not in system
        assert "vibe-advisor" not in system
        assert "consult_advisor" not in tools


@pytest.mark.one_path
@pytest.mark.asyncio
@pytest.mark.parametrize("promote_first", [False, True])
async def test_advisor_choice_reaches_the_current_session(
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    promote_first: bool,
) -> None:
    session = backend_contract_session
    config = session.resources.config
    backend_contract_mistral_api.mock(
        return_value=backend_contract_mistral_response("Ordinary turn.")
    )
    if promote_first:
        _ = [event async for event in session.act("Begin the session.")]

    invalid = await config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value="missing")],
        reason="advisor choice",
    )
    assert invalid.rejected
    assert invalid.runtime.config.advisor_model == ""

    changed = await config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL)],
        reason="advisor choice",
    )
    assert not changed.rejected
    assert not changed.failures
    assert changed.runtime.config.advisor_model == _MODEL
    assert changed.runtime.config.active_model == invalid.runtime.config.active_model

    root_requests: list[str] = []
    consulted: list[str] = []
    call_id = "live_consultation"
    code = _CONSULT

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        messages = json.dumps(payload["messages"])
        if payload["model"] == _MODEL:
            if _BRIEF in messages:
                consulted.append(messages)
                return backend_contract_mistral_response(
                    "Test stale reads before shipping."
                )
            return backend_contract_mistral_response("Identify the cache invariant.")
        root_requests.append(messages)
        if call_id in messages:
            return backend_contract_mistral_response("Reviewed.")
        return backend_contract_mistral_response(
            "",
            tool_calls=[
                {
                    "id": call_id,
                    "index": 0,
                    "function": {
                        "name": "run_typescript",
                        "arguments": json.dumps({"code": code}),
                    },
                }
            ],
        )

    backend_contract_mistral_api.mock(side_effect=respond)
    _ = [event async for event in session.act("Consult the configured advisor.")]
    assert len(consulted) == 1
    assert 'config_name: \\"vibe-advisor\\"' in root_requests[0]
    assert "Test stale reads before shipping." in root_requests[-1]

    override = await config.write(
        [
            ConfigWriteOpWire(
                op="set", path="/advisor_model", value=_MODEL, target_layer="overrides"
            )
        ],
        reason="session advisor",
    )
    assert not override.rejected and not override.failures
    shadowed_invalid = await config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value="missing")],
        reason="invalid saved advisor",
    )
    assert shadowed_invalid.rejected
    assert shadowed_invalid.runtime.config.advisor_model == _MODEL

    disabled = await config.write(
        [
            ConfigWriteOpWire(op="set", path="/advisor_model", value=""),
            ConfigWriteOpWire(
                op="set", path="/advisor_model", value="", target_layer="overrides"
            ),
        ],
        reason="advisor off",
    )
    assert not disabled.rejected
    assert not disabled.failures
    assert disabled.runtime.config.advisor_model == ""
    assert disabled.runtime.config.active_model == invalid.runtime.config.active_model
    call_id = "disabled_consultation"
    code = _CONSULT.replace("live-advisor", "disabled-advisor")
    _ = [event async for event in session.act("Verify the advisor is off.")]
    assert len(consulted) == 1
    assert "unknown subagent type" in root_requests[-1].lower()


@pytest.mark.both_paths
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("disable", "enable"),
    [
        (
            ConfigWriteOpWire(
                op="set", path="/disabled_tools", value=["consult_advisor"]
            ),
            ConfigWriteOpWire(op="set", path="/disabled_tools", value=[]),
        ),
        (
            ConfigWriteOpWire(
                op="set", path="/tools/consult_advisor/permission", value="never"
            ),
            ConfigWriteOpWire(
                op="set", path="/tools/consult_advisor/permission", value="ask"
            ),
        ),
    ],
    ids=["disabled-tools", "never-permission"],
)
async def test_advisor_tool_availability_change_updates_the_current_session(
    disable: ConfigWriteOpWire,
    enable: ConfigWriteOpWire,
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    configured = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL)],
        reason="advisor on",
    )
    assert not configured.rejected and not configured.failures
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return backend_contract_mistral_response("Done.")

    backend_contract_mistral_api.mock(side_effect=respond)
    _ = [event async for event in session.act("Begin with the advisor.")]
    changed = await session.resources.config.write([disable], reason="advisor off")
    assert not changed.rejected and not changed.failures
    _ = [event async for event in session.act("Continue without the advisor.")]
    changed = await session.resources.config.write([enable], reason="advisor on")
    assert not changed.rejected and not changed.failures
    _ = [event async for event in session.act("Continue with the advisor.")]

    assert len(bodies) == 3

    def non_system(body: dict[str, Any]) -> str:
        return json.dumps([m for m in body["messages"] if m.get("role") != "system"])

    off_note = "The advisor is off. Continue without consulting it."
    on_note = next(
        line for line in ADVISOR_GUIDANCE.splitlines() if line.startswith("Continue")
    )
    assert off_note not in non_system(bodies[0])
    assert off_note in non_system(bodies[1])
    assert on_note not in non_system(bodies[1])
    assert on_note in non_system(bodies[2])


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_permission_change_binds_the_advisor_for_an_unused_session(
    config_dir: Path,
    backend_contract_host: AppServerHost,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    config_file = config_dir / "config.toml"
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    config["advisor_model"] = _MODEL
    config.setdefault("tools", {})["consult_advisor"] = {"permission": "never"}
    config_file.write_text(tomli_w.dumps(config), encoding="utf-8")
    session = await backend_contract_host.open_session()
    try:
        changed = await session.resources.config.write(
            [
                ConfigWriteOpWire(
                    op="set", path="/tools/consult_advisor/permission", value="ask"
                )
            ],
            reason="allow the advisor",
        )
        assert not changed.rejected and not changed.failures

        requests: list[list[dict[str, Any]]] = []
        call_id = "list-advisor-configs"

        def respond(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            messages = payload["messages"]
            requests.append(messages)
            if call_id in json.dumps(messages):
                return backend_contract_mistral_response("Done.")
            return backend_contract_mistral_response(
                "",
                tool_calls=[
                    {
                        "id": call_id,
                        "index": 0,
                        "function": {
                            "name": "run_typescript",
                            "arguments": json.dumps({
                                "code": "return await tools.agents.list_configs({});"
                            }),
                        },
                    }
                ],
            )

        backend_contract_mistral_api.mock(side_effect=respond)
        _ = [event async for event in session.act("List the configured agents.")]
    finally:
        await session.close()

    assert len(requests) >= 2
    tool_results = [message for message in requests[1] if message.get("role") == "tool"]
    assert tool_results
    assert "vibe-advisor" in json.dumps(tool_results[-1])


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_disabling_then_clearing_the_advisor_sends_one_off_note(
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    configured = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL)],
        reason="advisor on",
    )
    assert not configured.rejected and not configured.failures
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return backend_contract_mistral_response("Done.")

    backend_contract_mistral_api.mock(side_effect=respond)
    _ = [event async for event in session.act("Begin with the advisor.")]
    disabled = await session.resources.config.write(
        [
            ConfigWriteOpWire(
                op="set", path="/disabled_tools", value=["consult_advisor"]
            )
        ],
        reason="advisor off",
    )
    assert not disabled.rejected and not disabled.failures
    _ = [event async for event in session.act("Continue without the advisor.")]
    cleared = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value="")],
        reason="advisor off",
    )
    assert not cleared.rejected and not cleared.failures
    _ = [event async for event in session.act("Continue after clearing the advisor.")]

    assert len(bodies) == 3

    def non_system(body: dict[str, Any]) -> str:
        return json.dumps([m for m in body["messages"] if m.get("role") != "system"])

    off_note = "The advisor is off. Continue without consulting it."
    assert off_note not in non_system(bodies[0])
    assert non_system(bodies[1]).count(off_note) == 1
    assert non_system(bodies[2]).count(off_note) == 1


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_config_reload_disables_the_advisor_and_tells_a_used_session(
    config_dir: Path,
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
) -> None:
    session = backend_contract_session
    configured = await session.resources.config.write(
        [ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL)],
        reason="advisor on",
    )
    assert not configured.rejected and not configured.failures
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return backend_contract_mistral_response("Done.")

    backend_contract_mistral_api.mock(side_effect=respond)
    _ = [event async for event in session.act("Begin with the advisor.")]

    config_file = config_dir / "config.toml"
    config = tomllib.loads(config_file.read_text(encoding="utf-8"))
    disabled = list(config.get("disabled_tools", []))
    disabled.append("consult_advisor")
    config["disabled_tools"] = disabled
    config_file.write_text(tomli_w.dumps(config), encoding="utf-8")
    await session.resources.config.reload()
    assert not session.resources.runtime.has_tool("consult_advisor")
    _ = [event async for event in session.act("Continue without the advisor.")]

    assert len(bodies) == 2

    def non_system(body: dict[str, Any]) -> str:
        return json.dumps([m for m in body["messages"] if m.get("role") != "system"])

    off_note = "The advisor is off. Continue without consulting it."
    assert off_note not in non_system(bodies[0])
    assert off_note in non_system(bodies[1])


@pytest.mark.both_paths
@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
async def test_advisor_spawn_reports_eviction_at_child_limit(
    backend_contract_session: AppServerSession,
    backend_contract_mistral_api: respx.Route,
    backend_contract_mistral_response: Callable[..., httpx.Response],
    limit: int,
) -> None:
    session = backend_contract_session
    changed = await session.resources.config.write(
        [
            ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL),
            ConfigWriteOpWire(op="set", path="/max_subagents", value=limit),
        ],
        reason="advisor child limit",
    )
    assert not changed.rejected and not changed.failures

    name = "live-advisor"

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        messages = json.dumps(payload["messages"])
        if payload["model"] == _MODEL:
            return backend_contract_mistral_response(f"Advice from {name}.")
        call_id = f"consult-{name}"
        if call_id in messages:
            return backend_contract_mistral_response("Reviewed.")
        return backend_contract_mistral_response(
            "",
            tool_calls=[
                {
                    "id": call_id,
                    "index": 0,
                    "function": {
                        "name": "run_typescript",
                        "arguments": json.dumps({
                            "code": _CONSULT.replace("live-advisor", name)
                        }),
                    },
                }
            ],
        )

    backend_contract_mistral_api.mock(side_effect=respond)
    _ = [event async for event in session.act("Ask the first advisor.")]
    name = "next-advisor"
    _ = [event async for event in session.act("Ask a fresh advisor.")]

    first, second = [
        entry.state
        for entry in session.history
        if isinstance(entry, PublicEffectEntry) and entry.title == "agents.spawn"
    ]
    assert isinstance(first, CompletedEffectState)
    assert isinstance(second, CompletedEffectState)
    assert first.display.warnings == []
    assert second.display.warnings == (
        ["Closed live-advisor to make room."] if limit == 1 else []
    )


@pytest.mark.both_paths
@pytest.mark.asyncio
async def test_advisor_cannot_report_an_unrelated_profile_as_bound(
    backend_contract_host: AppServerHost, config_dir: Path
) -> None:
    agents = config_dir / "agents"
    agents.mkdir(exist_ok=True)
    (agents / "vibe-advisor.toml").write_text(
        'description = "Local reviewer"\nagent_type = "subagent"\n', encoding="utf-8"
    )
    session = await backend_contract_host.open_session()
    try:
        changed = await session.resources.config.write(
            [ConfigWriteOpWire(op="set", path="/advisor_model", value=_MODEL)],
            reason="advisor choice",
        )
        assert not changed.rejected
        assert changed.runtime.config.advisor_model == ""
        assert any(
            "vibe-advisor" in issue.message and "could not be bound" in issue.message
            for issue in changed.runtime.issues
        )
    finally:
        await session.close()
