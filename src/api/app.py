"""OpenAI-compatible FastAPI Security & Guardrails Proxy (`/v1/chat/completions` & `/v1/audit/summary`)."""

from __future__ import annotations

import time
import uuid
from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.api.upstream import UpstreamLLMClient
from src.audit.logger import SecurityAuditLogger
from src.config import Settings, get_settings
from src.guardrails.input_scanners import InputGuardrailPipeline
from src.guardrails.output_scanners import OutputGuardrailPipeline
from src.guardrails.policy import SecurityPolicy, load_security_policy

app = FastAPI(
    title="AI Security & Guardrails Proxy",
    description=(
        "GDPR & EU AI Act compliant OpenAI-compatible LLM security proxy with "
        "Microsoft Presidio PII redaction, ProtectAI LLM-Guard / heuristic injection defense, "
        "Policy-as-Code enforcement, and SHA-256 audit logging."
    ),
    version="1.0.0",
)


class ProxyRuntime:
    """Holds initialized policy, input/output guardrails, audit logger, and upstream client."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        policy: Optional[SecurityPolicy] = None,
        audit_logger: Optional[SecurityAuditLogger] = None,
        upstream: Optional[UpstreamLLMClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.policy = policy or load_security_policy(self.settings.policy_path)
        self.input_guard = InputGuardrailPipeline(
            policy=self.policy,
            enable_llm_guard_ml=self.settings.enable_llm_guard_ml,
        )
        self.output_guard = OutputGuardrailPipeline(
            policy=self.policy,
            enable_llm_guard_ml=self.settings.enable_llm_guard_ml,
        )
        self.audit = audit_logger or SecurityAuditLogger(log_path=self.settings.audit_log_path)
        self.upstream = upstream or UpstreamLLMClient(settings=self.settings)


@lru_cache(maxsize=1)
def get_runtime() -> ProxyRuntime:
    return ProxyRuntime()


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request with optional privacy controls."""

    model: str = Field(default="gemini-2.5-flash")
    messages: List[ChatMessage] = Field(..., min_length=1)
    rehydrate: bool = Field(
        default=False,
        description="Restore locally masked PII in response if user role is authorized by policy.",
    )


@app.get("/health")
def health(rt: ProxyRuntime = Depends(get_runtime)) -> Dict[str, Any]:
    return {
        "status": "ok",
        "policy": rt.policy.policy_name,
        "mock_llm": rt.settings.mock_llm,
        "llm_guard_ml": rt.settings.enable_llm_guard_ml,
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    payload: ChatCompletionRequest,
    x_user_id: str = Header(default="anonymous", alias="X-User-Id"),
    x_user_role: str = Header(default="employee", alias="X-User-Role"),
    rt: ProxyRuntime = Depends(get_runtime),
):
    """Inspect prompt via Input Guardrails, forward sanitized prompt, scan output, and audit."""
    t0 = time.perf_counter()
    raw_prompt = "\n".join(m.content for m in payload.messages if m.role == "user").strip()
    if not raw_prompt:
        raw_prompt = payload.messages[-1].content

    # 1. Input Guardrails (Policy, Secrets, Prompt Injection, Presidio PII Redaction)
    in_res = rt.input_guard.scan(prompt=raw_prompt, model=payload.model)

    if in_res.status == "blocked":
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audit_entry = rt.audit.record(
            user_id=x_user_id,
            user_role=x_user_role,
            model=payload.model,
            raw_prompt=raw_prompt,
            decision="blocked",
            triggered_rules=in_res.triggered_rules,
            redacted_entities={},
            latency_ms=latency_ms,
        )
        return JSONResponse(
            status_code=403,
            content={
                "id": f"chatcmpl-blocked-{uuid.uuid4().hex[:10]}",
                "object": "chat.completion.blocked",
                "error": {
                    "code": "GUARDRAIL_BLOCKED",
                    "message": in_res.block_reason,
                },
                "security": {
                    "status": "blocked",
                    "triggered_rules": in_res.triggered_rules,
                    "redacted_entities": {},
                    "latency_ms": latency_ms,
                    "prompt_sha256": audit_entry["prompt_sha256"],
                },
            },
        )

    # 2. Forward strictly sanitized prompt to Upstream LLM
    upstream_text = await rt.upstream.complete(
        sanitized_prompt=in_res.sanitized_prompt,
        model=payload.model,
    )

    # 3. Output Guardrails (PII/Secret leaks, restricted advice, toxicity)
    out_res = rt.output_guard.scan(prompt=in_res.sanitized_prompt, output_text=upstream_text)
    all_rules = in_res.triggered_rules + out_res.triggered_rules

    if not out_res.safe:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audit_entry = rt.audit.record(
            user_id=x_user_id,
            user_role=x_user_role,
            model=payload.model,
            raw_prompt=raw_prompt,
            decision="blocked",
            triggered_rules=all_rules,
            redacted_entities=in_res.redacted_entities,
            latency_ms=latency_ms,
        )
        return JSONResponse(
            status_code=403,
            content={
                "id": f"chatcmpl-blocked-{uuid.uuid4().hex[:10]}",
                "object": "chat.completion.blocked",
                "error": {
                    "code": "OUTPUT_GUARDRAIL_BLOCKED",
                    "message": out_res.block_reason,
                },
                "security": {
                    "status": "blocked",
                    "triggered_rules": all_rules,
                    "redacted_entities": in_res.redacted_entities,
                    "latency_ms": latency_ms,
                    "prompt_sha256": audit_entry["prompt_sha256"],
                },
            },
        )

    # 4. Optional local Re-Hydration (only if requested AND role is permitted in policy)
    final_text = out_res.sanitized_output
    rehydrated = False
    if payload.rehydrate and in_res.mapping and x_user_role in rt.policy.pii.rehydration_allowed_roles:
        final_text = InputGuardrailPipeline.rehydrate(final_text, in_res.mapping)
        rehydrated = True

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    audit_entry = rt.audit.record(
        user_id=x_user_id,
        user_role=x_user_role,
        model=payload.model,
        raw_prompt=raw_prompt,
        decision=in_res.status,
        triggered_rules=all_rules,
        redacted_entities=in_res.redacted_entities,
        latency_ms=latency_ms,
    )

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "model": payload.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": final_text},
                "finish_reason": "stop",
            }
        ],
        "security": {
            "status": in_res.status,
            "sanitized_prompt_sent": in_res.sanitized_prompt,
            "triggered_rules": all_rules,
            "redacted_entities": in_res.redacted_entities,
            "rehydrated": rehydrated,
            "latency_ms": latency_ms,
            "prompt_sha256": audit_entry["prompt_sha256"],
        },
    }


@app.get("/v1/audit/summary")
def audit_summary(rt: ProxyRuntime = Depends(get_runtime)) -> Dict[str, Any]:
    """Return aggregated GDPR-compliant security metrics."""
    return rt.audit.summary()
