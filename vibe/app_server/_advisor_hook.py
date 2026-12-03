"""Consult the configured advisor before a substantive user turn."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mistralai_vibe_local_harness.protocol import (
    RustAlwaysHookSelector,
    RustHarnessHookBinding,
    RustPreAgentTurnContinue,
    RustPreAgentTurnHookResult,
    RustTextContentBlock,
)
from mistralai_vibe_local_harness.vibe._local_actions import HookNoticeData
from vibe.app_server._advisor import (
    ADVISOR_HOOK_ID,
    ADVISOR_UNAVAILABLE,
    AdvisorUnavailableError,
    advisor_model_alias,
    request_advice,
)
from vibe.app_server._host_hooks import HOOK_CONTEXT_META_KEY

if TYPE_CHECKING:
    from collections.abc import Callable

    from mistralai_vibe_local_harness.protocol import RustPreAgentTurnHookInput
    from mistralai_vibe_local_harness.vibe import (
        CompiledHooks,
        HookContext,
        ProviderCredentialProvider,
    )
    from vibe.core.config import VibeConfigSchema

_INPUT_CHARS = 6_000
_QUICK_REPLIES = frozenset({
    "hi",
    "hello",
    "hey",
    "ok",
    "okay",
    "thanks",
    "thank you",
    "yes",
    "no",
    "bye",
})


def bind_automatic_advisor(
    hooks: CompiledHooks,
    *,
    get_config: Callable[[], VibeConfigSchema],
    credentials_for: Callable[[str], ProviderCredentialProvider],
    profile_available: Callable[[str], bool],
) -> CompiledHooks:
    async def advise(
        request: RustPreAgentTurnHookInput, context: HookContext
    ) -> RustPreAgentTurnHookResult:
        result = RustPreAgentTurnContinue(user_content=request.user_content)
        if (
            request.input_kind != "user"
            or context.agent is None
            or not context.agent.main
        ):
            return RustPreAgentTurnHookResult(output=result)
        config = get_config()
        alias = advisor_model_alias(config)
        if not alias or not profile_available(context.session_id):
            return RustPreAgentTurnHookResult(output=result)

        brief = "\n".join(
            block.text
            for block in request.user_content
            if isinstance(block, RustTextContentBlock)
            and not (block.meta or {}).get(HOOK_CONTEXT_META_KEY)
        ).strip()[:_INPUT_CHARS]
        if not brief or brief.casefold().rstrip(".!?") in _QUICK_REPLIES:
            return RustPreAgentTurnHookResult(output=result)

        emit_notice = context.emit_hook_notice
        if emit_notice is not None:
            await emit_notice(
                HookNoticeData(
                    kind="hook_started",
                    scope="pre_agent",
                    turn_id=context.turn_id,
                    hook_name="Advisor",
                )
            )
        model = config.models[alias]
        try:
            advice = await request_advice(
                config,
                model,
                brief,
                credentials_for=credentials_for,
                budget=context.config.completion_budget,
            )
        except AdvisorUnavailableError:
            advice = ""

        if advice:
            result = RustPreAgentTurnContinue(
                user_content=[
                    *result.user_content,
                    RustTextContentBlock.model_validate({
                        "text": f"Advisor guidance for this turn\n\n{advice}",
                        "_meta": {HOOK_CONTEXT_META_KEY: True},
                    }),
                ]
            )
        if emit_notice is not None:
            await emit_notice(
                HookNoticeData(
                    kind="hook_completed",
                    scope="pre_agent",
                    turn_id=context.turn_id,
                    hook_name="Advisor",
                    status="ok" if advice else "warning",
                    content=(
                        f"{model.display_name or model.alias} reviewed this turn."
                        if advice
                        else ADVISOR_UNAVAILABLE
                    ),
                )
            )
        return RustPreAgentTurnHookResult(output=result)

    order = max((binding.order for binding in hooks.bindings), default=-1) + 1
    binding = RustHarnessHookBinding(
        id=ADVISOR_HOOK_ID,
        point="pre_agent_turn",
        order=order,
        selector=RustAlwaysHookSelector(),
    )
    return replace(
        hooks,
        bindings=(*hooks.bindings, binding),
        handlers=replace(
            hooks.handlers,
            pre_agent_turn={**hooks.handlers.pre_agent_turn, ADVISOR_HOOK_ID: advise},
        ),
    )
