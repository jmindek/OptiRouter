import subprocess
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import ValidationError

from src.config import Settings
from src.decision_providers import (
    LOCAL_DEFAULT_CONFIDENCE,
    OMLXProvider,
    OllamaProvider,
    OpenAICompatProvider,
    OpenRouterProvider,
    ProviderAuthError,
    ProviderHTTPError,
    ProviderParseError,
    SystemOneProvider,
    VLLMProvider,
    _extract_choice,
    get_provider,
)
from src.main import _start_local_inference_server, _stop_local_inference_server

SAMPLE_PAYLOAD = {
    "model": "typesafe/jev-1.13",
    "state": {
        "preference": "prefer the cheaper one",
        "weights": {"discount": 0.5, "cost": 0.5},
    },
    "questions": {
        "target": {
            "type": "choice",
            "instructions": "Choose the best candidate model.",
            "criteria": {
                "openai/gpt-4o": "OpenAI flagship — 30% off",
                "openai/gpt-4o-mini": "OpenAI compact — 70% off",
                "google/gemini-2.0-flash": "Google fast — 75% off",
            },
        }
    },
}


def _response(body: dict | None = None, status: int = 200, json_error: bool = False):
    resp = MagicMock()
    resp.status_code = status
    if json_error:
        resp.json.side_effect = ValueError("invalid json")
        resp.text = "not json"
    else:
        resp.json.return_value = body if body is not None else {}
        resp.text = str(body)
    return resp


def _patch_provider_client(resp):
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    return (
        patch("src.decision_providers.httpx.AsyncClient", return_value=mock_client),
        mock_client,
    )


def _provider_settings(**overrides):
    defaults = {
        "model": "typesafe/jev-1.13",
        "api_base": "https://openrouter.ai/api/v1",
        "api_key": "sk-test",
        "mode": "auto",
        "decision_model_provider": "openrouter",
        "ollama_base": "http://127.0.0.1:11434",
        "ollama_model": "",
        "vllm_base": "http://127.0.0.1:8000",
        "vllm_model": "",
        "vllm_autostart": False,
        "omlx_base": "http://127.0.0.1:8000",
        "omlx_model": "",
        "systemone_base": "http://127.0.0.1:8000",
        "systemone_model": "",
    }
    defaults.update(overrides)
    m = MagicMock()
    for k, v in defaults.items():
        setattr(m, k, v)
    return m


class TestExtractChoice(unittest.TestCase):
    def setUp(self):
        self.criteria = SAMPLE_PAYLOAD["questions"]["target"]["criteria"]

    def test_parses_clean_json(self):
        self.assertEqual(
            _extract_choice('{"choice": "google/gemini-2.0-flash"}', self.criteria),
            "google/gemini-2.0-flash",
        )

    def test_parses_fenced_json(self):
        content = '```json\n{"choice": "openai/gpt-4o-mini"}\n```'
        self.assertEqual(_extract_choice(content, self.criteria), "openai/gpt-4o-mini")

    def test_parses_json_embedded_in_prose(self):
        content = 'After comparing weights, my pick is {"model": "openai/gpt-4o-mini"}.'
        self.assertEqual(_extract_choice(content, self.criteria), "openai/gpt-4o-mini")

    def test_parses_exact_trimmed_id(self):
        self.assertEqual(
            _extract_choice('  "google/gemini-2.0-flash"  ', self.criteria),
            "google/gemini-2.0-flash",
        )

    def test_avoids_prefix_collision_with_longer_model_id(self):
        # Must match openai/gpt-4o-mini rather than its prefix openai/gpt-4o.
        content = "I recommend openai/gpt-4o-mini because it has 70% off."
        self.assertEqual(_extract_choice(content, self.criteria), "openai/gpt-4o-mini")

    def test_case_insensitive_returns_canonical_key(self):
        self.assertEqual(
            _extract_choice('{"choice": "GOOGLE/GEMINI-2.0-FLASH"}', self.criteria),
            "google/gemini-2.0-flash",
        )

    def test_returns_none_when_unmatched(self):
        self.assertIsNone(_extract_choice("unknown/model", self.criteria))
        self.assertIsNone(_extract_choice("", self.criteria))


class TestGetProvider(unittest.TestCase):
    def test_resolves_all_supported_providers(self):
        expected = {
            "openrouter": OpenRouterProvider,
            "ollama": OllamaProvider,
            "vllm": VLLMProvider,
            "omlx": OMLXProvider,
            "openai_compat": OpenAICompatProvider,
            "systemone": SystemOneProvider,
        }
        for name, cls in expected.items():
            with patch(
                "src.decision_providers.settings",
                _provider_settings(decision_model_provider=name),
            ):
                provider = get_provider()
                self.assertIsInstance(provider, cls)
                self.assertEqual(provider.name, name)

    def test_legacy_mode_local_falls_back_to_omlx(self):
        with patch(
            "src.decision_providers.settings",
            _provider_settings(decision_model_provider="openrouter", mode="local"),
        ):
            provider = get_provider()
            self.assertIsInstance(provider, OMLXProvider)

    def test_explicit_provider_overrides_legacy_mode_local(self):
        with patch(
            "src.decision_providers.settings",
            _provider_settings(decision_model_provider="ollama", mode="local"),
        ):
            provider = get_provider()
            self.assertIsInstance(provider, OllamaProvider)

    def test_unknown_provider_raises_value_error(self):
        with patch(
            "src.decision_providers.settings",
            _provider_settings(decision_model_provider="unknown_backend"),
        ):
            with self.assertRaises(ValueError):
                get_provider()

    def test_settings_normalizes_and_validates_provider(self):
        s = Settings(ROUTER_DECISION_MODEL_PROVIDER="  Ollama  ")  # type: ignore[call-arg]
        self.assertEqual(s.decision_model_provider, "ollama")
        with self.assertRaises(ValidationError):
            Settings(ROUTER_DECISION_MODEL_PROVIDER="invalid")  # type: ignore[call-arg]


class TestOpenRouterProvider(unittest.IsolatedAsyncioTestCase):
    async def test_strips_api_v1_suffix_and_posts_decisions_path(self):
        body = {
            "model": "typesafe/jev-1.13-20260917",
            "answers": {
                "target": {"choice": "google/gemini-2.0-flash", "confidence": 0.8}
            },
        }
        ctx, mock_client = _patch_provider_client(_response(body))
        with ctx, patch("src.decision_providers.settings", _provider_settings()):
            result = await OpenRouterProvider().call(SAMPLE_PAYLOAD)

        self.assertEqual(result, body)
        url = mock_client.post.call_args[0][0]
        self.assertEqual(url, "https://openrouter.ai/api/alpha/decisions")
        self.assertNotIn("/api/v1/api/alpha", url)

    async def test_missing_api_key_raises_auth_error_without_http_call(self):
        ctx, mock_client = _patch_provider_client(_response({}))
        with (
            ctx,
            patch("src.decision_providers.settings", _provider_settings(api_key="")),
        ):
            with self.assertRaises(ProviderAuthError):
                await OpenRouterProvider().call(SAMPLE_PAYLOAD)
        mock_client.post.assert_not_called()

    async def test_non_200_raises_http_error(self):
        ctx, _ = _patch_provider_client(_response({"error": "bad"}, status=500))
        with ctx, patch("src.decision_providers.settings", _provider_settings()):
            with self.assertRaises(ProviderHTTPError):
                await OpenRouterProvider().call(SAMPLE_PAYLOAD)

    async def test_invalid_json_raises_parse_error(self):
        ctx, _ = _patch_provider_client(_response(json_error=True))
        with ctx, patch("src.decision_providers.settings", _provider_settings()):
            with self.assertRaises(ProviderParseError):
                await OpenRouterProvider().call(SAMPLE_PAYLOAD)


class TestOllamaProvider(unittest.IsolatedAsyncioTestCase):
    async def test_posts_json_chat_request_and_returns_decision(self):
        ollama_resp = {
            "message": {
                "role": "assistant",
                "content": '{"choice": "openai/gpt-4o-mini"}',
            }
        }
        ctx, mock_client = _patch_provider_client(_response(ollama_resp))
        s = _provider_settings(
            decision_model_provider="ollama",
            ollama_base="http://127.0.0.1:11434/",
            ollama_model="qwen3:8b",
        )
        with ctx, patch("src.decision_providers.settings", s):
            result = await OllamaProvider().call(SAMPLE_PAYLOAD)

        url = mock_client.post.call_args[0][0]
        body = mock_client.post.call_args[1]["json"]
        self.assertEqual(url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(body["model"], "qwen3:8b")
        self.assertEqual(body["format"], "json")
        self.assertFalse(body["stream"])
        self.assertEqual(result["answers"]["target"]["choice"], "openai/gpt-4o-mini")
        self.assertEqual(
            result["answers"]["target"]["confidence"], LOCAL_DEFAULT_CONFIDENCE
        )
        self.assertEqual(result["model"], "qwen3:8b")

    async def test_unparseable_choice_raises_parse_error(self):
        ollama_resp = {"message": {"role": "assistant", "content": "I cannot decide."}}
        ctx, _ = _patch_provider_client(_response(ollama_resp))
        with ctx, patch("src.decision_providers.settings", _provider_settings()):
            with self.assertRaises(ProviderParseError):
                await OllamaProvider().call(SAMPLE_PAYLOAD)

    async def test_http_error(self):
        ctx, _ = _patch_provider_client(_response({"error": "down"}, status=503))
        with ctx, patch("src.decision_providers.settings", _provider_settings()):
            with self.assertRaises(ProviderHTTPError):
                await OllamaProvider().call(SAMPLE_PAYLOAD)


class TestOpenAICompatProviders(unittest.IsolatedAsyncioTestCase):
    async def test_vllm_normalizes_v1_base_and_extracts_choice(self):
        resp_body = {
            "model": "Qwen/Qwen3-8B",
            "choices": [
                {"message": {"content": '{"choice": "google/gemini-2.0-flash"}'}}
            ],
        }
        ctx, mock_client = _patch_provider_client(_response(resp_body))
        s = _provider_settings(
            decision_model_provider="vllm",
            vllm_base="http://127.0.0.1:8000/v1/",
            vllm_model="Qwen/Qwen3-8B",
            api_key="",
        )
        with ctx, patch("src.decision_providers.settings", s):
            result = await VLLMProvider().call(SAMPLE_PAYLOAD)

        url = mock_client.post.call_args[0][0]
        headers = mock_client.post.call_args[1]["headers"]
        self.assertEqual(url, "http://127.0.0.1:8000/v1/chat/completions")
        self.assertNotIn("Authorization", headers)
        self.assertEqual(
            result["answers"]["target"]["choice"], "google/gemini-2.0-flash"
        )
        self.assertEqual(result["model"], "Qwen/Qwen3-8B")

    async def test_omlx_uses_omlx_base_and_model(self):
        resp_body = {
            "choices": [{"message": {"content": '{"choice": "openai/gpt-4o"}'}}]
        }
        ctx, mock_client = _patch_provider_client(_response(resp_body))
        s = _provider_settings(
            decision_model_provider="omlx",
            omlx_base="http://127.0.0.1:9000",
            omlx_model="mlx-community/Qwen3-4B",
            api_key="",
        )
        with ctx, patch("src.decision_providers.settings", s):
            result = await OMLXProvider().call(SAMPLE_PAYLOAD)

        url = mock_client.post.call_args[0][0]
        body = mock_client.post.call_args[1]["json"]
        self.assertEqual(url, "http://127.0.0.1:9000/v1/chat/completions")
        self.assertEqual(body["model"], "mlx-community/Qwen3-4B")
        self.assertEqual(result["answers"]["target"]["choice"], "openai/gpt-4o")

    async def test_openai_compat_sends_auth_header_when_key_present(self):
        resp_body = {
            "choices": [{"message": {"content": '{"choice": "openai/gpt-4o-mini"}'}}]
        }
        ctx, mock_client = _patch_provider_client(_response(resp_body))
        s = _provider_settings(
            decision_model_provider="openai_compat",
            api_base="http://localhost:1234/v1",
            api_key="lm-studio-key",
            model="local-model",
        )
        with ctx, patch("src.decision_providers.settings", s):
            result = await OpenAICompatProvider().call(SAMPLE_PAYLOAD)

        url = mock_client.post.call_args[0][0]
        headers = mock_client.post.call_args[1]["headers"]
        self.assertEqual(url, "http://localhost:1234/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer lm-studio-key")
        self.assertEqual(result["answers"]["target"]["choice"], "openai/gpt-4o-mini")

    async def test_empty_choices_raises_parse_error(self):
        ctx, _ = _patch_provider_client(_response({"choices": []}))
        with ctx, patch("src.decision_providers.settings", _provider_settings()):
            with self.assertRaises(ProviderParseError):
                await VLLMProvider().call(SAMPLE_PAYLOAD)


class TestSystemOneProvider(unittest.IsolatedAsyncioTestCase):
    async def test_sends_criteria_and_preserves_state_and_probabilities(self):
        s1_resp = {
            "model": "typesafe/jev-local-1.0",
            "answers": {
                "target": {
                    "choice": "google/gemini-2.0-flash",
                    "confidence": 0.72,
                    "probabilities": {
                        "google/gemini-2.0-flash": 0.78,
                        "openai/gpt-4o-mini": 0.22,
                    },
                }
            },
        }
        ctx, mock_client = _patch_provider_client(_response(s1_resp))
        s = _provider_settings(
            decision_model_provider="systemone",
            systemone_base="http://127.0.0.1:8088",
            systemone_model="laya-local",
        )
        with ctx, patch("src.decision_providers.settings", s):
            result = await SystemOneProvider().call(SAMPLE_PAYLOAD)

        url = mock_client.post.call_args[0][0]
        sent = mock_client.post.call_args[1]["json"]
        self.assertEqual(url, "http://127.0.0.1:8088/v1/systemone")
        self.assertEqual(sent["model"], "laya-local")
        # State (including preference and weights) must be forwarded intact.
        self.assertEqual(sent["state"], SAMPLE_PAYLOAD["state"])
        # Wire protocol uses 'criteria', not 'options'.
        self.assertIn("criteria", sent["questions"]["target"])
        self.assertNotIn("options", sent["questions"]["target"])
        # Response preserves calibrated confidence and full probabilities map.
        target = result["answers"]["target"]
        self.assertEqual(target["choice"], "google/gemini-2.0-flash")
        self.assertAlmostEqual(target["confidence"], 0.72)
        self.assertEqual(target["probabilities"]["google/gemini-2.0-flash"], 0.78)
        self.assertEqual(result["model"], "typesafe/jev-local-1.0")

    async def test_missing_choice_raises_parse_error(self):
        ctx, _ = _patch_provider_client(_response({"answers": {"target": {}}}))
        with ctx, patch("src.decision_providers.settings", _provider_settings()):
            with self.assertRaises(ProviderParseError):
                await SystemOneProvider().call(SAMPLE_PAYLOAD)

    async def test_http_error(self):
        ctx, _ = _patch_provider_client(_response({"detail": "err"}, status=422))
        with ctx, patch("src.decision_providers.settings", _provider_settings()):
            with self.assertRaises(ProviderHTTPError):
                await SystemOneProvider().call(SAMPLE_PAYLOAD)


class TestLocalServerLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_openrouter_does_not_start_or_probe_local_server(self):
        s = _provider_settings(decision_model_provider="openrouter")
        with (
            patch("src.decision_providers.settings", s),
            patch("src.main.settings", s),
            patch("src.main._check_local_server", new_callable=AsyncMock) as check,
        ):
            proc = await _start_local_inference_server()
        self.assertIsNone(proc)
        check.assert_not_called()

    async def test_systemone_accepts_non_5xx_health_probe(self):
        s = _provider_settings(
            decision_model_provider="systemone",
            systemone_base="http://127.0.0.1:8088",
        )
        with (
            patch("src.decision_providers.settings", s),
            patch("src.main.settings", s),
            patch("src.main._check_local_server", new_callable=AsyncMock) as check,
        ):
            check.return_value = True
            proc = await _start_local_inference_server()
        self.assertIsNone(proc)
        check.assert_awaited_once_with(
            "http://127.0.0.1:8088/v1/systemone", accept_any_non_5xx=True
        )

    async def test_vllm_does_not_spawn_when_autostart_false(self):
        s = _provider_settings(
            decision_model_provider="vllm",
            vllm_base="http://127.0.0.1:8000",
            vllm_autostart=False,
        )
        with (
            patch("src.decision_providers.settings", s),
            patch("src.main.settings", s),
            patch(
                "src.main._check_local_server",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("src.main.subprocess.Popen") as popen,
        ):
            proc = await _start_local_inference_server()
        self.assertIsNone(proc)
        popen.assert_not_called()

    async def test_vllm_does_not_spawn_when_already_reachable(self):
        s = _provider_settings(
            decision_model_provider="vllm",
            vllm_base="http://127.0.0.1:8000",
            vllm_autostart=True,
        )
        with (
            patch("src.decision_providers.settings", s),
            patch("src.main.settings", s),
            patch(
                "src.main._check_local_server",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("src.main.subprocess.Popen") as popen,
        ):
            proc = await _start_local_inference_server()
        self.assertIsNone(proc)
        popen.assert_not_called()

    async def test_vllm_spawns_and_waits_when_autostart_true(self):
        s = _provider_settings(
            decision_model_provider="vllm",
            vllm_base="http://127.0.0.1:8090",
            vllm_model="Qwen/Qwen3-8B",
            vllm_autostart=True,
        )
        fake_proc = MagicMock()
        with (
            patch("src.decision_providers.settings", s),
            patch("src.main.settings", s),
            patch(
                "src.main._check_local_server",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("src.main._wait_for_server", new_callable=AsyncMock) as wait_fn,
            patch("src.main.subprocess.Popen", return_value=fake_proc) as popen,
        ):
            proc = await _start_local_inference_server()

        self.assertIs(proc, fake_proc)
        cmd = popen.call_args[0][0]
        self.assertIn("vllm.entrypoints.openai.api_server", cmd)
        self.assertIn("8090", cmd)
        self.assertIn("Qwen/Qwen3-8B", cmd)
        wait_fn.assert_awaited_once_with(
            "http://127.0.0.1:8090/v1/models", timeout=60.0
        )

    def test_stop_local_server_kills_on_timeout(self):
        fake_proc = MagicMock()
        fake_proc.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="vllm", timeout=10),
            0,
        ]
        _stop_local_inference_server(fake_proc)
        fake_proc.terminate.assert_called_once()
        fake_proc.kill.assert_called_once()


if __name__ == "__main__":
    unittest.main()
