"""Decision model providers.

Abstracts the decision model call behind a provider interface so the router
uses the same Decisions API contract ({model, state, questions} -> answers)
regardless of whether the backend is hosted or running locally.

Supported providers:
  - openrouter    : hosted via OpenRouter Decisions API (default)
  - ollama        : local Ollama instance (/api/chat)
  - vllm          : local vLLM server (/v1/chat/completions)
  - omlx          : local oMLX server (/v1/chat/completions)
  - openai_compat : any OpenAI-compatible local/custom server (/v1/chat/completions)
  - systemone     : local /v1/systemone server (typed calibrated decisions)
"""

import abc
import json
import logging
import re
from typing import Any

import httpx

from src.config import settings

logger = logging.getLogger(__name__)

# Path of the hosted Decisions API, relative to the OpenRouter host root.
DECISIONS_PATH = "/api/alpha/decisions"

# Default confidence returned by chat-based local providers that do not emit
# calibrated probability distributions. Above default ROUTER_MIN_CONFIDENCE (0.30).
LOCAL_DEFAULT_CONFIDENCE = 0.5


class ProviderError(Exception):
    """Base error raised by decision model providers."""


class ProviderAuthError(ProviderError):
    """Raised when required provider credentials are missing."""


class ProviderHTTPError(ProviderError):
    """Raised when the provider returns a non-200 HTTP response."""


class ProviderParseError(ProviderError):
    """Raised when the provider response cannot be parsed into a valid decision."""


def _normalize_openai_base(base: str) -> str:
    """Strip trailing slashes and optional /v1 suffix from an OpenAI-style base URL."""
    return base.rstrip("/").removesuffix("/v1")


def _build_chat_messages(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Translate a Decisions API payload into system/user messages for chat LLMs."""
    target = payload.get("questions", {}).get("target", {})
    instructions = target.get("instructions", "Choose the best model.")
    criteria = target.get("criteria", {})

    system_msg = (
        f"{instructions}\n\n"
        'Respond ONLY with a JSON object of the form {"choice": "<exact model id>"} '
        "using one of the exact candidate IDs listed below. Do not include any "
        "explanation or extra text."
    )

    lines = ["Available candidate models:"]
    for model_id, desc in criteria.items():
        lines.append(f"- {model_id}: {desc}")

    state = payload.get("state", {})
    preference = state.get("preference", "") if isinstance(state, dict) else ""
    if preference and preference != "none":
        lines.append(f"\nTie-breaker preference: {preference}")

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n".join(lines)},
    ]


def _extract_choice(content: str, criteria: dict[str, str]) -> str | None:
    """Extract a valid candidate model ID from a chat LLM response.

    Extraction order:
    1. Structured JSON object containing ``choice``, ``model``, or ``model_id``.
    2. Exact match (case-insensitive) on trimmed content.
    3. Boundary-aware substring match sorted longest-key-first to avoid prefix
       collisions (e.g. ``openai/gpt-4o-mini`` vs ``openai/gpt-4o``).
    """
    if not content or not criteria:
        return None

    lower_map = {k.lower(): k for k in criteria}
    text = content.strip()

    # 1. Strip optional markdown code fences and try JSON parsing.
    unfenced = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL
    ).strip()

    json_candidates = [unfenced]
    json_candidates.extend(re.findall(r"\{[^{}]*\}", unfenced))

    for candidate_str in json_candidates:
        try:
            parsed = json.loads(candidate_str)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            for field in ("choice", "model", "model_id"):
                val = parsed.get(field)
                if isinstance(val, str):
                    matched = lower_map.get(val.strip().lower())
                    if matched is not None:
                        return matched

    # 2. Exact match on trimmed text (stripping surrounding quotes/backticks).
    cleaned = unfenced.strip(" \t\r\n\"'`")
    if cleaned.lower() in lower_map:
        return lower_map[cleaned.lower()]

    # 3. Longest-key-first boundary-aware fallback scan.
    for key in sorted(criteria.keys(), key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9_./:-]){re.escape(key)}(?![A-Za-z0-9_./:-])"
        if re.search(pattern, text, flags=re.IGNORECASE):
            return key

    return None


class DecisionModelProvider(abc.ABC):
    """Interface for decision model backends."""

    @abc.abstractmethod
    async def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call the decision model and return a Decisions API-shaped dict.

        ``payload`` uses the Decisions API format: ``{model, state, questions}``.
        Returns a dict containing ``answers.target`` (``choice``, ``confidence``,
        and optional ``probabilities``) and ``model``.
        """
        ...

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""
        ...


class OpenRouterProvider(DecisionModelProvider):
    """Hosted decision model via OpenRouter Decisions API."""

    @property
    def name(self) -> str:
        return "openrouter"

    async def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        api_key = settings.api_key
        if not api_key:
            raise ProviderAuthError("No router API key configured")

        # The Decisions API lives on the OpenRouter host root, but ROUTER_API_BASE
        # conventionally includes the OpenAI-style /api/v1 suffix. Strip it so
        # the path does not become /api/v1/api/alpha/decisions (404).
        api_base = settings.api_base.rstrip("/").removesuffix("/api/v1")
        endpoint = f"{api_base}{DECISIONS_PATH}"

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        if resp.status_code != 200:
            raise ProviderHTTPError(
                f"Decision model HTTP {resp.status_code}: {resp.text}"
            )

        try:
            return resp.json()
        except ValueError as e:
            raise ProviderParseError(
                f"Decision model returned invalid JSON: {e}"
            ) from e


class OllamaProvider(DecisionModelProvider):
    """Local decision model via Ollama (/api/chat)."""

    @property
    def name(self) -> str:
        return "ollama"

    async def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        base = settings.ollama_base.rstrip("/")
        model = settings.ollama_model or settings.model
        criteria = payload.get("questions", {}).get("target", {}).get("criteria", {})
        messages = _build_chat_messages(payload)

        endpoint = f"{base}/api/chat"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                endpoint,
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.0},
                },
            )

        if resp.status_code != 200:
            raise ProviderHTTPError(f"Ollama HTTP {resp.status_code}: {resp.text}")

        try:
            data = resp.json()
        except ValueError as e:
            raise ProviderParseError(f"Ollama returned invalid JSON: {e}") from e

        content = data.get("message", {}).get("content", "")
        choice = _extract_choice(content, criteria)
        if not choice:
            raise ProviderParseError(
                f"Could not parse choice from Ollama response: {content[:200]}"
            )

        return {
            "answers": {
                "target": {
                    "choice": choice,
                    "confidence": LOCAL_DEFAULT_CONFIDENCE,
                }
            },
            "model": model,
        }


class OpenAICompatProvider(DecisionModelProvider):
    """Local or custom OpenAI-compatible chat server (/v1/chat/completions)."""

    @property
    def name(self) -> str:
        return "openai_compat"

    def _get_base(self) -> str:
        return settings.api_base

    def _get_model(self) -> str:
        return settings.model

    def _get_api_key(self) -> str:
        return settings.api_key

    async def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        base = _normalize_openai_base(self._get_base())
        model = self._get_model()
        api_key = self._get_api_key()
        criteria = payload.get("questions", {}).get("target", {}).get("criteria", {})
        messages = _build_chat_messages(payload)

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        endpoint = f"{base}/v1/chat/completions"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                endpoint,
                headers=headers,
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": 128,
                    "temperature": 0.0,
                },
            )

        if resp.status_code != 200:
            raise ProviderHTTPError(f"{self.name} HTTP {resp.status_code}: {resp.text}")

        try:
            data = resp.json()
        except ValueError as e:
            raise ProviderParseError(f"{self.name} returned invalid JSON: {e}") from e

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderParseError(
                f"{self.name} returned no choices: {str(data)[:200]}"
            )

        content = choices[0].get("message", {}).get("content", "")
        choice = _extract_choice(content, criteria)
        if not choice:
            raise ProviderParseError(
                f"Could not parse choice from {self.name} response: {content[:200]}"
            )

        return {
            "answers": {
                "target": {
                    "choice": choice,
                    "confidence": LOCAL_DEFAULT_CONFIDENCE,
                }
            },
            "model": data.get("model") or model,
        }


class VLLMProvider(OpenAICompatProvider):
    """Local decision model via vLLM (/v1/chat/completions)."""

    @property
    def name(self) -> str:
        return "vllm"

    def _get_base(self) -> str:
        return settings.vllm_base

    def _get_model(self) -> str:
        return settings.vllm_model or settings.model


class OMLXProvider(OpenAICompatProvider):
    """Local decision model via oMLX (/v1/chat/completions)."""

    @property
    def name(self) -> str:
        return "omlx"

    def _get_base(self) -> str:
        return settings.omlx_base

    def _get_model(self) -> str:
        return settings.omlx_model or settings.model


class SystemOneProvider(DecisionModelProvider):
    """Local decision model via the /v1/systemone wire protocol.

    Compatible with any local server implementing the TypeSafe System One
    protocol. Returns typed, calibrated decisions.
    """

    @property
    def name(self) -> str:
        return "systemone"

    async def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        base = settings.systemone_base.rstrip("/")
        model = settings.systemone_model or settings.model

        target = payload.get("questions", {}).get("target", {})
        instructions = target.get("instructions", "Choose the best model.")
        criteria = target.get("criteria", {})

        state = payload.get("state", {})
        questions = {
            "target": {
                "type": "choice",
                "instructions": instructions,
                "criteria": dict(criteria),
            }
        }

        endpoint = f"{base}/v1/systemone"
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                endpoint,
                json={
                    "model": model,
                    "state": state,
                    "questions": questions,
                },
            )

        if resp.status_code != 200:
            raise ProviderHTTPError(f"SystemOne HTTP {resp.status_code}: {resp.text}")

        try:
            data = resp.json()
        except ValueError as e:
            raise ProviderParseError(f"SystemOne returned invalid JSON: {e}") from e

        target_answer = data.get("answers", {}).get("target", {})
        if not isinstance(target_answer, dict):
            raise ProviderParseError(
                f"SystemOne response missing target answer: {str(data)[:200]}"
            )

        choice = target_answer.get("choice")
        if not isinstance(choice, str) or not choice:
            raise ProviderParseError(
                f"Could not extract choice from SystemOne response: {str(data)[:200]}"
            )

        confidence = target_answer.get("confidence", LOCAL_DEFAULT_CONFIDENCE)
        answer: dict[str, Any] = {
            "choice": choice,
            "confidence": confidence,
        }
        probabilities = target_answer.get("probabilities")
        if probabilities:
            answer["probabilities"] = probabilities

        return {
            "answers": {"target": answer},
            "model": data.get("model") or model,
        }


PROVIDERS: dict[str, type[DecisionModelProvider]] = {
    "openrouter": OpenRouterProvider,
    "ollama": OllamaProvider,
    "vllm": VLLMProvider,
    "omlx": OMLXProvider,
    "openai_compat": OpenAICompatProvider,
    "systemone": SystemOneProvider,
}


def get_provider() -> DecisionModelProvider:
    """Return the configured decision model provider.

    Preserves backwards compatibility with legacy ``ROUTER_MODE=local`` when
    ``ROUTER_DECISION_MODEL_PROVIDER`` is left at its default (``openrouter``).
    """
    provider_name = settings.decision_model_provider.lower()
    if provider_name == "openrouter" and settings.mode.lower() == "local":
        provider_name = "omlx"

    cls = PROVIDERS.get(provider_name)
    if cls is None:
        raise ValueError(
            f"Unknown decision model provider: {provider_name}. "
            f"Supported: {list(PROVIDERS.keys())}"
        )

    return cls()
