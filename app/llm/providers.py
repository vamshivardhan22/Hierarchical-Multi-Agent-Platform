"""Multi-provider LLM router (OpenAI, Anthropic, Gemini, Local) with fallback & cost tracking."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Standardized response envelope returned by all LLM providers."""

    content: str
    provider: str
    model: str
    tokens_estimated: int
    latency_ms: float


class LLMRouter:
    """Routes structured and free-form completions across configured LLM providers."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def available_providers(self) -> list[str]:
        """Return ordered list of currently configured providers."""
        providers: list[str] = []
        if self.settings.gemini_api_key:
            providers.append("gemini")
        if self.settings.openai_api_key:
            providers.append("openai")
        if self.settings.anthropic_api_key:
            providers.append("anthropic")
        providers.append("local")
        return providers

    def resolve_chain(self, requested: str | None = None) -> list[str]:
        """Determine provider priority chain honoring override or auto-routing."""
        mode = (requested or self.settings.default_provider or "auto").lower()
        configured = self.available_providers()
        if mode == "local":
            return ["local"]
        if mode in ("openai", "anthropic", "gemini"):
            ordered = [mode] + [p for p in configured if p != mode]
            return [p for p in ordered if p in configured]
        return configured

    async def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        provider: str | None = None,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse | None:
        """Invoke the first healthy external LLM provider, returning None if running in local mode."""
        chain = self.resolve_chain(provider)
        external_chain = [p for p in chain if p != "local"]
        if not external_chain:
            return None

        last_error: Exception | None = None
        for prov in external_chain:
            started = time.perf_counter()
            try:
                if prov == "openai":
                    text, model = await self._call_openai(
                        system_prompt, user_prompt, json_mode=json_mode, temperature=temperature
                    )
                elif prov == "anthropic":
                    text, model = await self._call_anthropic(
                        system_prompt, user_prompt, temperature=temperature
                    )
                elif prov == "gemini":
                    text, model = await self._call_gemini(
                        system_prompt, user_prompt, json_mode=json_mode, temperature=temperature
                    )
                else:
                    continue

                elapsed = round((time.perf_counter() - started) * 1000, 2)
                tokens = max(1, (len(system_prompt) + len(user_prompt) + len(text)) // 4)
                return LLMResponse(
                    content=text,
                    provider=prov,
                    model=model,
                    tokens_estimated=tokens,
                    latency_ms=elapsed,
                )
            except Exception as exc:
                last_error = exc
                logger.warning("Provider %s failed (%s); trying fallback.", prov, exc)

        if last_error:
            logger.warning("All external LLM providers failed (%s); using local engine.", last_error)
        return None

    async def _call_openai(
        self, system_prompt: str, user_prompt: str, *, json_mode: bool, temperature: float
    ) -> tuple[str, str]:
        model = self.settings.openai_model
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": self.settings.max_output_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions", json=payload, headers=headers
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"], model

    async def _call_anthropic(
        self, system_prompt: str, user_prompt: str, *, temperature: float
    ) -> tuple[str, str]:
        model = self.settings.anthropic_model
        payload = {
            "model": model,
            "max_tokens": self.settings.max_output_tokens,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "x-api-key": self.settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages", json=payload, headers=headers
            )
            resp.raise_for_status()
            data = resp.json()
            blocks = data.get("content", [])
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            return text, model

    async def _call_gemini(
        self, system_prompt: str, user_prompt: str, *, json_mode: bool, temperature: float
    ) -> tuple[str, str]:
        model = self.settings.gemini_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        gen_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": self.settings.max_output_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            resp = await client.post(
                url,
                params={"key": self.settings.gemini_api_key},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return text, model


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON safely from LLM text that may include markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise
