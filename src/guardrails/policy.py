"""Typed Policy-as-Code loader for `policies/security_policy.yaml`."""

from __future__ import annotations

from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel, Field


class PolicyLimits(BaseModel):
    max_prompt_chars: int = Field(default=8000, ge=100)
    allowed_models: List[str] = Field(default_factory=list)


class PIIPolicy(BaseModel):
    mask_entities: List[str] = Field(default_factory=list)
    block_entities: List[str] = Field(default_factory=list)
    rehydration_allowed_roles: List[str] = Field(default_factory=list)


class ForbiddenTopicsPolicy(BaseModel):
    blocked_terms: List[str] = Field(default_factory=list)


class OutputControlsPolicy(BaseModel):
    block_pii_leaks: bool = True
    block_secret_leaks: bool = True
    block_toxic_language: bool = True
    restricted_advice_patterns: List[str] = Field(default_factory=list)


class SecurityPolicy(BaseModel):
    """Root Policy-as-Code schema."""

    version: str = "1.0"
    policy_name: str = "default"
    limits: PolicyLimits = Field(default_factory=PolicyLimits)
    pii: PIIPolicy = Field(default_factory=PIIPolicy)
    forbidden_topics: ForbiddenTopicsPolicy = Field(default_factory=ForbiddenTopicsPolicy)
    output_controls: OutputControlsPolicy = Field(default_factory=OutputControlsPolicy)


def load_security_policy(policy_path: str | Path = "policies/security_policy.yaml") -> SecurityPolicy:
    """Load and validate Policy-as-Code YAML into a SecurityPolicy model."""
    path = Path(policy_path)
    if not path.exists():
        raise FileNotFoundError(f"Security policy file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return SecurityPolicy.model_validate(raw)
