"""GDPR-compliant immutable JSONL audit logging (SHA-256 prompt hashes only — NEVER plaintext PII)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class SecurityAuditLogger:
    """Appends immutable JSONL security audit events and computes summary statistics."""

    def __init__(self, log_path: str | Path = "audit_logs/security_audit.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def hash_prompt(raw_prompt: str) -> str:
        """Compute deterministic SHA-256 digest of the prompt without storing plaintext."""
        return hashlib.sha256(raw_prompt.encode("utf-8")).hexdigest()

    def record(
        self,
        user_id: str,
        user_role: str,
        model: str,
        raw_prompt: str,
        decision: str,
        triggered_rules: List[str],
        redacted_entities: Dict[str, int],
        latency_ms: float,
    ) -> Dict[str, Any]:
        """Persist a single GDPR-compliant audit record (zero plaintext PII)."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_id": user_id,
            "user_role": user_role,
            "model": model,
            "prompt_sha256": self.hash_prompt(raw_prompt),
            "decision": decision,
            "triggered_rules": triggered_rules,
            "redacted_entities": redacted_entities,
            "latency_ms": round(latency_ms, 2),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def summary(self) -> Dict[str, Any]:
        """Aggregate live security metrics from the immutable JSONL audit log."""
        if not self.log_path.exists():
            return {
                "total_requests": 0,
                "allowed_count": 0,
                "redacted_count": 0,
                "blocked_count": 0,
                "block_rate_pct": 0.0,
                "redaction_rate_pct": 0.0,
                "top_triggered_rules": [],
            }

        records: List[Dict[str, Any]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))

        total = len(records)
        decisions = Counter(r["decision"] for r in records)
        rule_counts: Counter[str] = Counter()
        for r in records:
            rule_counts.update(r.get("triggered_rules") or [])

        blocked = decisions.get("blocked", 0)
        redacted = decisions.get("redacted", 0)
        allowed = decisions.get("allowed", 0)

        return {
            "total_requests": total,
            "allowed_count": allowed,
            "redacted_count": redacted,
            "blocked_count": blocked,
            "block_rate_pct": round((blocked / total) * 100.0, 2) if total else 0.0,
            "redaction_rate_pct": round((redacted / total) * 100.0, 2) if total else 0.0,
            "top_triggered_rules": [
                {"rule": rule, "count": count} for rule, count in rule_counts.most_common(10)
            ],
        }
