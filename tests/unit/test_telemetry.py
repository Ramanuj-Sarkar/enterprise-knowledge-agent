import os
import unittest
from unittest import mock

import telemetry
from tests.fakes import llm_response


class TelemetryTest(unittest.TestCase):
    def test_tracing_is_off_without_configuration(self):
        with mock.patch.object(telemetry, "_configured", False), mock.patch.dict(os.environ, clear=True):
            self.assertFalse(telemetry.setup_tracing())

    def test_text_stays_off_spans_by_default(self):
        span = mock.Mock()
        with mock.patch.dict(os.environ, clear=True):
            telemetry.capture_content(span, "agent.question", "private")
        span.set_attribute.assert_not_called()

    def test_text_is_captured_when_opted_in(self):
        span = mock.Mock()
        with mock.patch.dict(os.environ, {"OTEL_CAPTURE_CONTENT": "true"}):
            telemetry.capture_content(span, "agent.question", "q")
        span.set_attribute.assert_called_once_with("agent.question", "q")

    def test_token_usage_is_recorded(self):
        span = mock.Mock()
        telemetry.record_llm_call(span, "model-x", llm_response("ok"))
        span.set_attribute.assert_any_call("gen_ai.usage.input_tokens", 11)
        span.set_attribute.assert_any_call("gen_ai.usage.output_tokens", 3)


if __name__ == "__main__":
    unittest.main()
