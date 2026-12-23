"""Application configuration loaded from environment variables."""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the AI Security & Guardrails Proxy."""

    mock_llm: bool = True
    upstream_provider: Literal["gemini", "openai"] = "gemini"
    upstream_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    policy_path: str = "policies/security_policy.yaml"
    audit_log_path: str = "audit_logs/security_audit.jsonl"
    enable_llm_guard_ml: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


def get_settings() -> Settings:
    """Return runtime settings."""
    return Settings()
