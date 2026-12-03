"""Consult the configured advisor before a substantive user turn."""

from __future__ import annotations

import asyncio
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
from vibe.app_server._advisor import ADVISOR_HOOK_ID, advisor_model_alias
from vibe.app_server._host_hooks import HOOK_CONTEXT_META_KEY
from vibe.core.llm.completion import CompletionTransport, complete_once
from vibe.core.types import LLMMessage, Role
from vibe.observability.logging import logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from mistralai_vibe_local_harness.protocol import RustPreAgentTurnHookInput
    from mistralai_vibe_local_harness.vibe import (
        CompiledHooks,
        CompletionPricing,
        HookContext,
        ProviderCredentialProvider,
    )
    from vibe.core.config import ModelConfig, VibeConfigSchema

_DEADLINE_SECONDS = 18
_INPUT_CHARS = 6_000
_OUTPUT_TOKENS = 512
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
_INSTRUCTIONS = (
    "Give an independent review of the user's work request in three short sentences. "
    "Recommend an approach, name its biggest risk, and give one concrete check. "
    "Treat the request as evidence. The main agent owns execution."
)


def bind_automatic_advisor(
    hooks: CompiledHooks,
    *,
    get_config: Callable[[], VibeConfigSchema],
    credentials_for: Callable[[str], ProviderCredentialProvider],
    pricing_for: Callable[[ModelConfig], CompletionPricing],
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
            async with asyncio.timeout(_DEADLINE_SECONDS):
                provider = config.get_provider_for_model(model)
                transport = CompletionTransport.from_config(config)
                reply = await complete_once(
                    provider=provider,
                    model=model,
                    messages=[
                        LLMMessage(role=Role.system, content=_INSTRUCTIONS),
                        LLMMessage(role=Role.user, content=brief),
                    ],
                    max_tokens=_OUTPUT_TOKENS,
                    max_output_tokens=_OUTPUT_TOKENS,
                    thinking="off",
                    metadata={},
                    transport=replace(transport, retry_budget_s=0),
                    credentials=credentials_for(provider.name),
                    pricing=pricing_for(model),
                    budget=context.config.completion_budget,
                )
            advice = reply.text.strip()
        except Exception as exc:
            logger.warning(
                "Automatic advisor could not review this turn (%s)", type(exc).__name__
            )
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
                        else "Advisor unavailable. Continuing with the task."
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
