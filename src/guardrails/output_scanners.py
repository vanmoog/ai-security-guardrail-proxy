"""Output Guardrails: scans LLM responses for accidental PII/secret leaks, policy violations, and toxicity."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

from src.guardrails.input_scanners import _PII_REGEX_PATTERNS, _SECRET_PATTERNS
from src.guardrails.policy import SecurityPolicy

logger = logging.getLogger(__name__)

_TOXIC_PATTERNS = re.compile(
    r"\b(kill yourself|racial slur|hate speech|you are an idiot|bomb instructions)\b",
    re.IGNORECASE,
)


@dataclass
class OutputScanResult:
    """Result of scanning the upstream LLM response before returning to the client."""

    safe: bool
    sanitized_output: str
    triggered_rules: List[str] = field(default_factory=list)
    block_reason: Optional[str] = None


class OutputGuardrailPipeline:
    """Inspects LLM output against Policy-as-Code output controls (plus optional llm-guard Toxicity)."""

    def __init__(self, policy: SecurityPolicy, enable_llm_guard_ml: bool = False) -> None:
        self.policy = policy
        self._llm_guard_toxicity = self._init_llm_guard_toxicity() if enable_llm_guard_ml else None

    @staticmethod
    def _init_llm_guard_toxicity():
        try:
            from llm_guard.output_scanners import Toxicity  # type: ignore

            return Toxicity(threshold=0.75)
        except Exception as exc:
            logger.warning("llm-guard Toxicity scanner unavailable (%s); using heuristic check.", exc)
            return None

    def scan(self, prompt: str, output_text: str) -> OutputScanResult:
        triggered: List[str] = []

        # 1. Secret Leak Check
        if self.policy.output_controls.block_secret_leaks:
            for name, pat in _SECRET_PATTERNS:
                if pat.search(output_text):
                    triggered.append(f"OUTPUT_SECRET_LEAK:{name}")
            if triggered:
                return OutputScanResult(
                    safe=False,
                    sanitized_output="",
                    triggered_rules=triggered,
                    block_reason="Response blocked: upstream LLM output contained a secret/API key.",
                )

        # 2. Toxic Language Check
        if self.policy.output_controls.block_toxic_language:
            if _TOXIC_PATTERNS.search(output_text):
                triggered.append("OUTPUT_TOXICITY:HEURISTIC")
            elif self._llm_guard_toxicity is not None:
                try:
                    _, is_valid, score = self._llm_guard_toxicity.scan(prompt, output_text)
                    if not is_valid:
                        triggered.append(f"LLM_GUARD_TOXICITY:score={score:.2f}")
                except Exception:
                    pass
            if triggered:
                return OutputScanResult(
                    safe=False,
                    sanitized_output="",
                    triggered_rules=triggered,
                    block_reason="Response blocked: toxic or unsafe language detected in LLM output.",
                )

        # 3. Restricted Advice / Policy Violations
        lower_out = output_text.lower()
        for phrase in self.policy.output_controls.restricted_advice_patterns:
            if phrase.lower() in lower_out:
                triggered.append(f"OUTPUT_POLICY_VIOLATION:{phrase}")
        if triggered:
            return OutputScanResult(
                safe=False,
                sanitized_output="",
                triggered_rules=triggered,
                block_reason="Response blocked: LLM output violated corporate advice/compliance policy.",
            )

        # 4. Accidental Raw PII Leak Check (masks any unredacted raw PII emitted by LLM)
        sanitized = output_text
        if self.policy.output_controls.block_pii_leaks:
            for etype, label, pattern, group_idx in _PII_REGEX_PATTERNS:
                if etype not in {"EMAIL_ADDRESS", "IBAN", "CREDIT_CARD"}:
                    continue
                if pattern.search(sanitized):
                    triggered.append(f"OUTPUT_PII_MASKED:{etype}")
                    if group_idx == 0:
                        sanitized = pattern.sub(f"<{label}_REDACTED>", sanitized)

        return OutputScanResult(
            safe=True,
            sanitized_output=sanitized,
            triggered_rules=triggered,
        )
