"""Live probe of the configured decision model provider.

Sends one real request matching the router's current payload structure
(filtered candidates, user weights, serving facts, no transcript bias)
through whichever provider is selected by ROUTER_DECISION_MODEL_PROVIDER
and prints the exact request and response.

    uv run python scripts/probe_decisions.py
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.decision_providers import get_provider  # noqa: E402
from src.inventory import load_cache  # noqa: E402
from src.models import ChatMessage  # noqa: E402
from src.router import build_decision_payload  # noqa: E402


async def main() -> None:
    sample_messages = [
        ChatMessage(
            role="user",
            content="Write a Python function that reverses a linked list. Use recursion.",
        )
    ]
    models = load_cache()
    payload = build_decision_payload(sample_messages, models)
    if payload is None:
        raise RuntimeError(
            "No cached models available in inventory; run the router once to populate data/models.json"
        )

    provider = get_provider()
    candidate_count = len(payload["questions"]["target"]["criteria"])
    print(f"=== REQUEST (provider={provider.name}, {candidate_count} candidates) ===")
    print(f"Model: {payload['model']}")
    print(f"State: {json.dumps(payload['state'])}")
    print(f"Instructions: {payload['questions']['target']['instructions']}")
    print()

    data = await provider.call(payload)

    print("=== RESPONSE ===")
    print(json.dumps(data, indent=2))
    ans = data.get("answers", {}).get("target", {})
    print("\n=== SUMMARY ===")
    print(f"Provider:     {provider.name}")
    print(f"Chosen model: {ans.get('choice')}")
    print(f"Confidence:   {ans.get('confidence')}")
    probs = ans.get("probabilities") or {}
    if probs:
        top3 = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
        print(f"Top 3 probs:  {top3}")


if __name__ == "__main__":
    asyncio.run(main())
