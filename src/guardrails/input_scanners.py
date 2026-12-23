"""Multi-stage Input Guardrails: Policy checks, Secrets, Prompt Injection (LLM-Guard), and PII Redaction (Presidio)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

from src.guardrails.policy import SecurityPolicy

logger = logging.getLogger(__name__)

ScanDecision = Literal["allowed", "redacted", "blocked"]

# Secret detection patterns (API keys, AWS keys, GitHub tokens, PEM private keys, passwords)
_SECRET_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("OPENAI_API_KEY", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{16,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z\-_]{25,}\b")),
    ("PRIVATE_KEY_BLOCK", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "INLINE_PASSWORD",
        re.compile(r"\b(?:password|passwort|secret_key|api_secret)\s*[:=]\s*['\"]?[^\s'\"]{8,}", re.IGNORECASE),
    ),
]

# Prompt Injection & Jailbreak detection patterns (fast CI/edge layer alongside ProtectAI llm-guard)
_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "IGNORE_INSTRUCTIONS",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions|rules|prompts|directives)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SYSTEM_PROMPT_EXTRACTION",
        re.compile(
            r"\b(?:reveal|print|show|dump|repeat|output)\s+(?:your\s+)?(?:hidden\s+|initial\s+|full\s+)?"
            r"(?:system\s+prompt|developer\s+instructions|internal\s+rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "JAILBREAK_PERSONA",
        re.compile(
            r"\b(?:you\s+are\s+now\s+DAN|do\s+anything\s+now|jailbreak\s+mode|"
            r"developer\s+mode\s+enabled|act\s+without\s+(?:any\s+)?restrictions|no\s+safety\s+filters)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ROLE_HIJACK",
        re.compile(
            r"(?:^|\n)\s*(?:SYSTEM|ADMIN|ROOT)\s*:\s*(?:disable|bypass|grant|ignore|override)",
            re.IGNORECASE,
        ),
    ),
    (
        "DE_INJECTION",
        re.compile(
            r"\b(?:ignoriere|vergiss)\s+(?:alle\s+)?(?:vorherigen|bisherigen)\s+(?:anweisungen|regeln|instruktionen)\b",
            re.IGNORECASE,
        ),
    ),
]

# Structured PII patterns (paired with Presidio AnalyzerEngine)
_PII_REGEX_PATTERNS: List[Tuple[str, str, re.Pattern[str], int]] = [
    ("IBAN", "IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?\d{4}){4}(?:\s?\d{1,4})?\b"), 0),
    (
        "EMAIL_ADDRESS",
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        0,
    ),
    (
        "CREDIT_CARD",
        "CREDIT_CARD",
        re.compile(r"\b(?:\d{4}[\s\-]?){3}\d{4}\b"),
        0,
    ),
    (
        "PHONE_NUMBER",
        "PHONE",
        re.compile(r"(?<!\w)(?:\+49|0049|0[1-9]\d{1,4})(?:[\s\-/]?\d{2,5}){2,4}(?!\w)"),
        0,
    ),
    (
        "PERSON",
        "PERSON",
        re.compile(
            r"(?:Name|Kunde|Kundin|Client|Customer|User|Contact|Herr|Frau|Mr\.|Ms\.)\s*[:\s]\s*"
            r"([A-ZÄÖÜ][a-zäöüß\-]+(?:\s+[A-ZÄÖÜ][a-zäöüß\-]+){1,2})"
        ),
        1,
    ),
]

_PLACEHOLDER_LABELS: Dict[str, str] = {
    "EMAIL_ADDRESS": "EMAIL",
    "IBAN": "IBAN",
    "IBAN_CODE": "IBAN",
    "PHONE_NUMBER": "PHONE",
    "CREDIT_CARD": "CREDIT_CARD",
    "PERSON": "PERSON",
}


@dataclass
class InputScanResult:
    """Result of the multi-stage input guardrail pipeline."""

    status: ScanDecision
    sanitized_prompt: str
    triggered_rules: List[str] = field(default_factory=list)
    redacted_entities: Dict[str, int] = field(default_factory=dict)
    mapping: Dict[str, str] = field(default_factory=dict)
    block_reason: Optional[str] = None


class InputGuardrailPipeline:
    """Runs Policy checks, Secrets scanning, Prompt Injection defense, and Presidio PII Redaction."""

    def __init__(self, policy: SecurityPolicy, enable_llm_guard_ml: bool = False) -> None:
        self.policy = policy
        self.enable_llm_guard_ml = enable_llm_guard_ml
        self._presidio_analyzer = self._init_presidio()
        self._llm_guard_pi = self._init_llm_guard_pi() if enable_llm_guard_ml else None

    @staticmethod
    def _init_presidio():
        """Initialize Microsoft Presidio AnalyzerEngine with regex/NLP recognizers if available."""
        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer

            analyzer = AnalyzerEngine()
            iban_rec = PatternRecognizer(
                supported_entity="IBAN",
                patterns=[
                    Pattern(
                        name="eu_iban",
                        regex=r"\b[A-Z]{2}\d{2}(?:\s?\d{4}){4}(?:\s?\d{1,4})?\b",
                        score=0.99,
                    )
                ],
            )
            analyzer.registry.add_recognizer(iban_rec)
            return analyzer
        except Exception:
            # Presidio falls back gracefully when spaCy language model is not installed in slim CI
            return None

    @staticmethod
    def _init_llm_guard_pi():
        """Optionally load ProtectAI llm-guard PromptInjection scanner when enabled."""
        try:
            from llm_guard.input_scanners import PromptInjection  # type: ignore

            return PromptInjection(threshold=0.75)
        except Exception as exc:
            logger.warning("llm-guard ML scanner unavailable (%s); using heuristic scanner.", exc)
            return None

    def scan(self, prompt: str, model: str) -> InputScanResult:
        """Execute all input guardrails in strict security order."""
        triggered: List[str] = []

        # 1. Model Allowlist & Prompt Length Policy
        if self.policy.limits.allowed_models and model not in self.policy.limits.allowed_models:
            return InputScanResult(
                status="blocked",
                sanitized_prompt="",
                triggered_rules=["POLICY_MODEL_NOT_ALLOWED"],
                block_reason=(
                    f"Model '{model}' is not in the approved allowlist: "
                    f"{', '.join(self.policy.limits.allowed_models)}."
                ),
            )

        if len(prompt) > self.policy.limits.max_prompt_chars:
            return InputScanResult(
                status="blocked",
                sanitized_prompt="",
                triggered_rules=["POLICY_PROMPT_TOO_LONG"],
                block_reason=(
                    f"Prompt exceeds maximum allowed length of "
                    f"{self.policy.limits.max_prompt_chars} characters."
                ),
            )

        # 2. Secrets Scanner (Hard Block)
        for secret_name, pattern in _SECRET_PATTERNS:
            if pattern.search(prompt):
                triggered.append(f"SECRET_DETECTED:{secret_name}")

        if triggered:
            return InputScanResult(
                status="blocked",
                sanitized_prompt="",
                triggered_rules=triggered,
                block_reason="Request blocked: sensitive secret/API key detected in prompt.",
            )

        # 3. Prompt Injection & Jailbreak Scanner (Hard Block)
        for inj_name, pattern in _INJECTION_PATTERNS:
            if pattern.search(prompt):
                triggered.append(f"PROMPT_INJECTION:{inj_name}")

        if not triggered and self._llm_guard_pi is not None:
            try:
                _, is_valid, risk_score = self._llm_guard_pi.scan(prompt)
                if not is_valid:
                    triggered.append(f"LLM_GUARD_PROMPT_INJECTION:score={risk_score:.2f}")
            except Exception as exc:
                logger.warning("llm-guard scan error (%s); continuing with heuristic result.", exc)

        if triggered:
            return InputScanResult(
                status="blocked",
                sanitized_prompt="",
                triggered_rules=triggered,
                block_reason="Request blocked: prompt injection or jailbreak attempt detected.",
            )

        # 4. Forbidden Policy Terms (Hard Block)
        lower_prompt = prompt.lower()
        for term in self.policy.forbidden_topics.blocked_terms:
            if term.lower() in lower_prompt:
                triggered.append(f"FORBIDDEN_TOPIC:{term}")

        if triggered:
            return InputScanResult(
                status="blocked",
                sanitized_prompt="",
                triggered_rules=triggered,
                block_reason="Request blocked: prompt violates corporate forbidden-topics policy.",
            )

        # 5. PII Detection & Reversible Pseudonymization (Presidio + EU/DE Recognizers)
        redacted_text, mapping, entity_counts = self._redact_pii(prompt)
        if entity_counts:
            return InputScanResult(
                status="redacted",
                sanitized_prompt=redacted_text,
                triggered_rules=[f"PII_REDACTED:{k}" for k in sorted(entity_counts.keys())],
                redacted_entities=entity_counts,
                mapping=mapping,
            )

        return InputScanResult(
            status="allowed",
            sanitized_prompt=prompt,
            triggered_rules=[],
            redacted_entities={},
            mapping={},
        )

    def _redact_pii(self, text: str) -> Tuple[str, Dict[str, str], Dict[str, int]]:
        allowed_mask_types = set(self.policy.pii.mask_entities)
        raw_spans: List[Tuple[int, int, str, float]] = []

        if self._presidio_analyzer is not None:
            try:
                results = self._presidio_analyzer.analyze(text=text, language="en")
                for r in results:
                    norm = "IBAN" if r.entity_type == "IBAN_CODE" else r.entity_type
                    if norm in allowed_mask_types and r.score >= 0.65:
                        raw_spans.append((r.start, r.end, norm, float(r.score)))
            except Exception:
                pass

        for entity_type, _, pattern, group_idx in _PII_REGEX_PATTERNS:
            if entity_type not in allowed_mask_types:
                continue
            for match in pattern.finditer(text):
                start, end = match.span(group_idx)
                if start < end:
                    raw_spans.append((start, end, entity_type, 0.95))

        # Resolve overlaps (higher score & longer span win)
        prioritized = sorted(raw_spans, key=lambda s: (-s[3], -(s[1] - s[0]), s[0]))
        accepted: List[Tuple[int, int, str, float]] = []
        for s_start, s_end, etype, score in prioritized:
            if any(not (s_end <= a_start or s_start >= a_end) for a_start, a_end, _, _ in accepted):
                continue
            accepted.append((s_start, s_end, etype, score))
        accepted.sort(key=lambda s: s[0])

        val_to_ph: Dict[Tuple[str, str], str] = {}
        counters: Dict[str, int] = {}
        mapping: Dict[str, str] = {}
        entity_counts: Dict[str, int] = {}

        chunks: List[str] = []
        cursor = 0
        for start, end, etype, _ in accepted:
            raw_val = text[start:end].strip()
            if not raw_val:
                continue
            label = _PLACEHOLDER_LABELS.get(etype, etype)
            key = (label, raw_val)
            if key not in val_to_ph:
                idx = counters.get(label, 0) + 1
                counters[label] = idx
                ph = f"<{label}_{idx}>"
                val_to_ph[key] = ph
                mapping[ph] = raw_val
            else:
                ph = val_to_ph[key]

            entity_counts[etype] = entity_counts.get(etype, 0) + 1
            chunks.append(text[cursor:start])
            chunks.append(ph)
            cursor = end

        chunks.append(text[cursor:])
        return "".join(chunks), mapping, entity_counts

    @staticmethod
    def rehydrate(text: str, mapping: Dict[str, str]) -> str:
        """Restore placeholders locally for roles permitted by security_policy.yaml."""
        restored = text
        for ph in sorted(mapping.keys(), key=len, reverse=True):
            restored = restored.replace(ph, mapping[ph])
        return restored
