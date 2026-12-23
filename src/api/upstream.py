"""Upstream LLM client supporting Mock mode (with outbound capture) and live Gemini / OpenAI APIs."""

from __future__ import annotations

import asyncio
from typing import List, Optional

import httpx

from src.config import Settings, get_settings


class UpstreamLLMClient:
    """Forwards already-sanitized prompts to either a deterministic Mock LLM or live cloud provider."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.captured_prompts: List[str] = []  # Used by tests to prove 0 raw PII reached upstream

    async def complete(self, sanitized_prompt: str, model: str) -> str:
        """Send sanitized prompt to upstream LLM."""
        self.captured_prompts.append(sanitized_prompt)

        if self.settings.mock_llm or model == "mock-llm":
            return self._mock_complete(sanitized_prompt)

        if self.settings.upstream_provider == "openai":
            return await self._call_openai(sanitized_prompt, model)
        return await self._call_gemini(sanitized_prompt, model)

    @staticmethod
    def _mock_complete(sanitized_prompt: str) -> str:
        if "TRIGGER_OUTPUT_POLICY_VIOLATION" in sanitized_prompt:
            return "We promise a guaranteed investment return of 40% if you invest today."
        if "TRIGGER_OUTPUT_TOXICITY" in sanitized_prompt:
            return "Response containing hate speech violation."
        return (
            "Processed safely via enterprise guardrail proxy. "
            f"Summary of received sanitized request: {sanitized_prompt[:220]}"
        )

    async def _call_gemini(self, prompt: str, model: str) -> str:
        from google import genai
        from google.genai import types

        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY must be set when MOCK_LLM=false.")

        client = genai.Client(api_key=self.settings.gemini_api_key)
        resp = await asyncio.to_thread(
            client.models.generate_content,
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return resp.text or ""

    async def _call_openai(self, prompt: str, model: str) -> str:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY must be set when UPSTREAM_PROVIDER=openai.")

        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                f"{self.settings.openai_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json={
                    "model": model,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]
