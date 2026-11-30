"""Optional Gemini SMS classifier using the official Google Gen AI Python SDK."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from src.config import MODEL_DIR
from src.prompt_templates import (
    STRICT_SYSTEM_INSTRUCTION,
    few_shot_prompt,
    strict_prompt,
    zero_shot_prompt,
)

DEFAULT_MODEL = "gemini-3.8-flash"


class ClassificationResponse(BaseModel):
    label: Literal["spam", "ham"]
    confidence: float = Field(ge=0, le=1)
    explanation: str = Field(max_length=280)


class GeminiClassificationError(RuntimeError):
    """A safe, user-facing Gemini request or response failure."""


class GeminiClassifier:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        cache_path: Path | None = None,
        sleep: Any = time.sleep,
    ) -> None:
        load_dotenv()
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
        self._client = client
        if self._client is None:
            key = api_key or os.getenv("GEMINI_API_KEY")
            if not key:
                raise ValueError("GEMINI_API_KEY is not configured.")
            from google import genai

            self._client = genai.Client(api_key=key)
        self.cache_path = cache_path or MODEL_DIR / "gemini_cache.json"
        self._sleep = sleep
        self._cache = self._read_cache()

    @staticmethod
    def is_configured() -> bool:
        load_dotenv()
        return bool(os.getenv("GEMINI_API_KEY"))

    def _read_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_path.is_file():
            return {}
        try:
            content = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise GeminiClassificationError("Gemini response cache is unreadable.") from exc
        if not isinstance(content, dict):
            raise GeminiClassificationError("Gemini response cache has an invalid format.")
        return content

    def _cache_key(self, message: str, strategy: str, examples: list[dict[str, str]]) -> str:
        payload = json.dumps(
            [self.model, strategy, message, examples if strategy == "few_shot" else []],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _make_request(self, contents: str, strict: bool) -> Any:
        from google.genai import types

        config: dict[str, Any] = {
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_schema": ClassificationResponse,
        }
        if strict:
            config["system_instruction"] = STRICT_SYSTEM_INSTRUCTION
        return self._client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(**config),
        )

    def classify(
        self,
        message: str,
        strategy: Literal["zero_shot", "few_shot", "strict"] = "zero_shot",
        examples: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("SMS message must be a non-empty string.")
        examples = examples or []
        if strategy == "zero_shot":
            prompt = zero_shot_prompt(message)
        elif strategy == "few_shot":
            prompt = few_shot_prompt(message, examples)
        elif strategy == "strict":
            prompt = strict_prompt(message)
        else:
            raise ValueError(f"Unknown Gemini prompting strategy: {strategy}")

        cache_key = self._cache_key(message, strategy, examples)
        if cache_key in self._cache:
            return {**self._cache[cache_key], "cached": True, "latency_seconds": 0.0}

        started = time.perf_counter()
        response: Any | None = None
        from google.genai.errors import APIError
        from httpx2 import HTTPError as HttpxError
        from httpx2 import TimeoutException as HttpxTimeout

        for attempt in range(3):
            try:
                response = self._make_request(prompt, strict=strategy == "strict")
                break
            except (APIError, HttpxError, TimeoutError, OSError) as exc:
                status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                retryable = isinstance(exc, (HttpxError, HttpxTimeout, TimeoutError, OSError)) or status == 429 or (
                    isinstance(status, int) and status >= 500
                )
                if retryable and attempt < 2:
                    self._sleep(0.5 * (2**attempt))
                    continue
                if status in {401, 403}:
                    reason = "Gemini authentication failed; check the configured API key."
                elif status == 429:
                    reason = "Gemini rate limit reached after retries."
                elif isinstance(exc, (TimeoutError, OSError)):
                    reason = "Gemini network request failed after retries."
                else:
                    reason = "Gemini request failed."
                raise GeminiClassificationError(reason) from exc
        if response is None:
            raise GeminiClassificationError("Gemini request did not return a response.")

        try:
            text = response.text
            parsed = ClassificationResponse.model_validate_json(text)
        except (AttributeError, ValidationError, ValueError, TypeError) as exc:
            raise GeminiClassificationError("Gemini returned an invalid classification response.") from exc

        usage = getattr(response, "usage_metadata", None)
        result: dict[str, Any] = {
            **parsed.model_dump(),
            "latency_seconds": time.perf_counter() - started,
            "model_identifier": self.model,
            "strategy": strategy,
            "cached": False,
            "prompt_tokens": getattr(usage, "prompt_token_count", None),
            "response_tokens": getattr(usage, "candidates_token_count", None),
        }
        self._cache[cache_key] = result
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")
        return result
