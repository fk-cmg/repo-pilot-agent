import unittest

from repopilot.models import ModelRequestEvent, summarize_model_usage


class ModelUsageTests(unittest.TestCase):
    def test_summarizes_retries_tokens_and_configured_cost(self):
        events = [
            ModelRequestEvent(
                model="tool-model",
                status="success",
                duration_ms=120,
                attempts=2,
                retries=1,
                prompt_tokens=1_000_000,
                completion_tokens=100_000,
                total_tokens=1_100_000,
                cached_prompt_tokens=200_000,
            ),
            ModelRequestEvent(
                model="tool-model",
                status="error",
                duration_ms=50,
                attempts=1,
                retries=0,
                error="timeout",
            ),
        ]

        summary = summarize_model_usage(
            events,
            input_price_per_million=2.0,
            output_price_per_million=8.0,
            cached_input_price_per_million=0.5,
            currency="CNY",
        )

        self.assertEqual(summary.request_count, 2)
        self.assertEqual(summary.successful_requests, 1)
        self.assertEqual(summary.failed_requests, 1)
        self.assertEqual(summary.retry_count, 1)
        self.assertEqual(summary.usage_reported_requests, 1)
        self.assertEqual(summary.total_tokens, 1_100_000)
        self.assertEqual(summary.estimated_cost, 2.5)
        self.assertEqual(summary.currency, "CNY")

    def test_does_not_invent_cost_without_both_rates(self):
        summary = summarize_model_usage(
            [
                ModelRequestEvent(
                    model="tool-model",
                    status="success",
                    duration_ms=1,
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                )
            ],
            input_price_per_million=1.0,
        )

        self.assertIsNone(summary.estimated_cost)
        self.assertIsNone(summary.currency)
