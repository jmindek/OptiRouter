# Roadmap

## Support Requesty

Add Requesty as a supported provider alongside OpenRouter, Fireworks, and others.

### Treat multiple providers as one

Treat multiple providers (Requesty, Fireworks, OpenRouter, ...) as one unified pool and choose models from any that the user has a valid key and credits for.

- The inventory sweep should check each provider's endpoint for discounts and serving health independently.
- The router should select from the combined pool, not restrict to a single provider.
- A model available on both Requesty and OpenRouter should be eligible from either, whichever offers the better discount or latency.
- Provider-specific API keys and base URLs should be configured per-provider, not hardcoded to OpenRouter.

### Scope
- `src/inventory.py` — sweep multiple providers
- `src/config.py` — provider config (keys, base URLs, enabled providers)
- `src/router.py` — candidate filter spans all providers
- `.env.example` — provider config template
- `README.md` — multi-provider setup docs

### Rationale
OpenRouter is the default today, but Requesty and Fireworks offer competitive pricing and models not available on OpenRouter. Treating them as one pool lets the decision model pick the best model regardless of provider, as long as the user has valid credentials and credits.
