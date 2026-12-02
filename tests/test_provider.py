import json
import io
import unittest
from urllib import error
from unittest.mock import patch

from repopilot.providers import OpenAICompatibleProvider, ProviderConfigurationError


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class OpenAICompatibleProviderTests(unittest.TestCase):
    def test_rejects_markdown_link_as_base_url(self):
        with self.assertRaisesRegex(
            ProviderConfigurationError,
            "plain http\\(s\\) URL without Markdown link syntax",
        ):
            OpenAICompatibleProvider(
                "[https://open.bigmodel.cn/api/paas/v4/]"
                "(https://open.bigmodel.cn/api/paas/v4/)",
                "secret",
                "glm-4.7-flash",
            )

    def test_accepts_zhipu_plain_base_url(self):
        provider = OpenAICompatibleProvider(
            " https://open.bigmodel.cn/api/paas/v4/ ",
            "secret",
            "glm-4.7-flash",
        )

        self.assertEqual(
            provider.endpoint,
            "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        )

    def test_rejects_non_ascii_api_key_before_request(self):
        with self.assertRaisesRegex(
            ProviderConfigurationError,
            "api_key must contain only printable ASCII characters",
        ):
            OpenAICompatibleProvider(
                "https://open.bigmodel.cn/api/paas/v4",
                "这里放你的KEY",
                "glm-4.7-flash",
            )

    def test_strips_surrounding_api_key_whitespace(self):
        provider = OpenAICompatibleProvider(
            "https://open.bigmodel.cn/api/paas/v4",
            "  valid-key_123\r\n",
            "glm-4.7-flash",
        )

        self.assertEqual(provider.api_key, "valid-key_123")

    @patch("repopilot.providers.request.urlopen")
    def test_parses_chat_completion_tool_call(self, urlopen):
        urlopen.return_value = _FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_123",
                                    "type": "function",
                                    "function": {
                                        "name": "search_code",
                                        "arguments": '{"query":"session_id","max_results":10}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "prompt_tokens_details": {"cached_tokens": 2},
                },
            }
        )
        callback_events = []
        provider = OpenAICompatibleProvider(
            "https://example.test/v1",
            "secret",
            "tool-model",
            on_request=callback_events.append,
        )

        decision = provider.next_decision(
            [{"role": "user", "content": "investigate"}],
            [],
        )

        self.assertEqual(decision.tool_calls[0].name, "search_code")
        self.assertEqual(decision.tool_calls[0].arguments["query"], "session_id")
        outbound_request = urlopen.call_args.args[0]
        self.assertEqual(outbound_request.full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(outbound_request.headers["Authorization"], "Bearer secret")
        payload = json.loads(outbound_request.data.decode("utf-8"))
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)
        event = provider.request_events[0]
        self.assertEqual(event.status, "success")
        self.assertEqual(event.prompt_tokens, 10)
        self.assertEqual(event.completion_tokens, 5)
        self.assertEqual(event.cached_prompt_tokens, 2)
        self.assertEqual(callback_events, [event])

    @patch("repopilot.providers.request.urlopen")
    def test_sends_reasoning_enabled_when_requested(self, urlopen):
        urlopen.return_value = _FakeResponse(
            {"choices": [{"message": {"content": "done", "reasoning": "thought"}}]}
        )
        provider = OpenAICompatibleProvider(
            "https://openrouter.ai/api/v1",
            "secret",
            "reasoning-model",
            reasoning_enabled=True,
        )

        provider.next_decision([{"role": "user", "content": "go"}], [])

        outbound_request = urlopen.call_args.args[0]
        payload = json.loads(outbound_request.data.decode("utf-8"))
        self.assertEqual(payload["reasoning"], {"enabled": True})

    @patch("repopilot.providers.time.sleep")
    @patch("repopilot.providers.request.urlopen")
    def test_retries_a_timeout_once(self, urlopen, sleep):
        urlopen.side_effect = [
            TimeoutError("cold start"),
            _FakeResponse({"choices": [{"message": {"content": "done"}}]}),
        ]
        provider = OpenAICompatibleProvider(
            "https://example.test/v1",
            "secret",
            "tool-model",
            max_retries=1,
        )

        decision = provider.next_decision([{"role": "user", "content": "go"}], [])

        self.assertEqual(decision.final_text, "done")
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(1.0)
        self.assertEqual(provider.request_events[0].attempts, 2)
        self.assertEqual(provider.request_events[0].retries, 1)

    @patch("repopilot.providers.time.sleep")
    @patch("repopilot.providers.request.urlopen")
    def test_honors_retry_after_for_rate_limit(self, urlopen, sleep):
        rate_limit = error.HTTPError(
            "https://example.test/v1/chat/completions",
            429,
            "rate limited",
            {"Retry-After": "5"},
            io.BytesIO(b'{"error":"busy"}'),
        )
        urlopen.side_effect = [
            rate_limit,
            _FakeResponse({"choices": [{"message": {"content": "done"}}]}),
        ]
        provider = OpenAICompatibleProvider(
            "https://example.test/v1",
            "secret",
            "tool-model",
            max_retries=1,
        )

        decision = provider.next_decision([{"role": "user", "content": "go"}], [])

        self.assertEqual(decision.final_text, "done")
        sleep.assert_called_once_with(5.0)
        self.assertEqual(provider.request_events[0].retries, 1)

    @patch("repopilot.providers.request.urlopen")
    def test_does_not_retry_invalid_json(self, urlopen):
        class _InvalidResponse(_FakeResponse):
            def read(self):
                return b"not-json"

        urlopen.return_value = _InvalidResponse({})
        provider = OpenAICompatibleProvider(
            "https://example.test/v1",
            "secret",
            "tool-model",
            max_retries=1,
        )

        with self.assertRaisesRegex(RuntimeError, "invalid JSON"):
            provider.next_decision([{"role": "user", "content": "go"}], [])

        self.assertEqual(urlopen.call_count, 1)
        self.assertEqual(provider.request_events[0].status, "error")
        self.assertIn("invalid JSON", provider.request_events[0].error)


if __name__ == "__main__":
    unittest.main()
