"""Unified LLM client with optional Ollama fallback."""

import json
import time
from urllib import request as urlrequest, error as urlerror

from config import (
    LLM_API_KEY,
    LLM_PROVIDER,
    OLLAMA_MODEL,
    OLLAMA_URL,
    USE_OLLAMA,
    COMPOSITION_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    get_model,
)


class LLMClient:
    """Small provider wrapper used by Composer."""

    primary_disabled_until = 0.0

    def __init__(self):
        self.provider = LLM_PROVIDER
        self.model = get_model()

    def generate_response(self, prompt: str, system: str) -> str:
        """Try the configured provider, then local Ollama if enabled."""
        primary_error = None
        if self.provider != "ollama":
            try:
                if time.time() < LLMClient.primary_disabled_until:
                    raise RuntimeError("Primary LLM temporarily disabled after recent failure")
                return self._call_primary(prompt, system)
            except Exception as exc:
                primary_error = exc
                LLMClient.primary_disabled_until = time.time() + 60

        if USE_OLLAMA or self.provider == "ollama":
            try:
                return self._call_ollama(prompt, system)
            except Exception as ollama_error:
                if primary_error:
                    raise RuntimeError(f"Primary LLM failed: {primary_error}; Ollama failed: {ollama_error}")
                raise

        raise primary_error or RuntimeError("No LLM provider available")

    def _call_primary(self, prompt: str, system: str) -> str:
        max_retries = 1
        for attempt in range(max_retries):
            try:
                if self.provider == "gemini":
                    return self._call_gemini(prompt, system)
                if self.provider == "openai":
                    return self._call_chat_api(
                        "https://api.openai.com/v1/chat/completions",
                        {"Authorization": f"Bearer {LLM_API_KEY}"},
                        prompt,
                        system,
                    )
                if self.provider == "deepseek":
                    return self._call_chat_api(
                        "https://api.deepseek.com/v1/chat/completions",
                        {"Authorization": f"Bearer {LLM_API_KEY}"},
                        prompt,
                        system,
                    )
                if self.provider == "groq":
                    return self._call_chat_api(
                        "https://api.groq.com/openai/v1/chat/completions",
                        {"Authorization": f"Bearer {LLM_API_KEY}"},
                        prompt,
                        system,
                    )
                if self.provider == "anthropic":
                    return self._call_anthropic(prompt, system)
                raise ValueError(f"Unknown LLM provider: {self.provider}")
            except urlerror.HTTPError as exc:
                if exc.code in (429, 500, 502, 503) and attempt < max_retries - 1:
                    time.sleep((attempt + 1) * 2)
                    continue
                raise
            except urlerror.URLError:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                raise

    def _call_gemini(self, prompt: str, system: str) -> str:
        body = json.dumps({
            "contents": [{"parts": [{"text": f"{system}\n\n{prompt}"}]}],
            "generationConfig": {
                "temperature": COMPOSITION_TEMPERATURE,
                "maxOutputTokens": 1500,
            },
        }).encode("utf-8")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={LLM_API_KEY}"
        req = urlrequest.Request(url, data=body, headers={"Content-Type": "application/json"})
        resp = urlrequest.urlopen(req, timeout=LLM_TIMEOUT_SECONDS)
        data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def _call_chat_api(self, url: str, extra_headers: dict, prompt: str, system: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": COMPOSITION_TEMPERATURE,
            "max_tokens": 1500,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json", **extra_headers}
        req = urlrequest.Request(url, data=body, headers=headers)
        resp = urlrequest.urlopen(req, timeout=LLM_TIMEOUT_SECONDS)
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    def _call_anthropic(self, prompt: str, system: str) -> str:
        body = json.dumps({
            "model": self.model,
            "max_tokens": 1500,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urlrequest.Request(
            "https://api.anthropic.com/v1/messages",
            data=body,
            headers={
                "x-api-key": LLM_API_KEY,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
        )
        resp = urlrequest.urlopen(req, timeout=LLM_TIMEOUT_SECONDS)
        data = json.loads(resp.read().decode("utf-8"))
        return data["content"][0]["text"]

    def _call_ollama(self, prompt: str, system: str) -> str:
        body = json.dumps({
            "model": OLLAMA_MODEL,
            "prompt": f"{system}\n\n{prompt}",
            "stream": False,
            "options": {"temperature": COMPOSITION_TEMPERATURE},
        }).encode("utf-8")
        req = urlrequest.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
        resp = urlrequest.urlopen(req, timeout=LLM_TIMEOUT_SECONDS)
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "")
