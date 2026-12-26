"""OpenAI's newer chat models refuse request fields that local servers need."""
import importlib.util
import io
import json
from pathlib import Path
import unittest
import urllib.error
from unittest.mock import patch

from cpu_xray import llm_optimizer as cpu_optimizer
from metal_xray import llm_optimizer as metal_optimizer

_DRIVER = Path(__file__).resolve().parents[1] / "benchmarks" / "run_llm_optimize.py"
_spec = importlib.util.spec_from_file_location("run_llm_optimize_fields", _DRIVER)
driver = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(driver)

CLIENTS = (
    ("cpu", cpu_optimizer, cpu_optimizer.query_chat_completion),
    ("metal", metal_optimizer, metal_optimizer.query_chat_completion),
    ("benchmark", driver, driver.call_chat_completions),
)
OPENAI = "https://api.openai.com/v1"
LOCAL = "http://127.0.0.1:8080/v1"


def refusal(field, code="unsupported_value"):
    body = {"error": {"message": f"'{field}' is not supported", "param": field, "code": code}}
    return urllib.error.HTTPError("https://example.invalid", 400, "Bad Request", None, io.BytesIO(json.dumps(body).encode()))


class ChatRequestFieldTests(unittest.TestCase):
    def setUp(self):
        for module in (cpu_optimizer, metal_optimizer):
            cache = patch.dict(getattr(module, "_REFUSED_FIELDS", {}), clear=True)
            cache.start()
            self.addCleanup(cache.stop)

    def exchange(self, module, call, api_base, refuse=(), **options):
        """Send one prompt to a stand-in endpoint; return the request bodies it saw."""
        sent = []

        def endpoint(request, **kwargs):
            sent.append(json.loads(request.data))
            for field, code in refuse:
                if field in sent[-1]:
                    raise refusal(field, code)
            return io.BytesIO(b'{"choices": [{"message": {"content": "reply"}}]}')

        with patch.object(module.urllib.request, "urlopen", side_effect=endpoint):
            self.assertEqual(call([], model="m", api_base=api_base, api_key="k", **options), "reply")
        return sent

    def test_openai_gets_the_current_token_limit_field(self):
        for name, module, call in CLIENTS:
            with self.subTest(client=name):
                (body,) = self.exchange(module, call, OPENAI, max_tokens=99)
                self.assertEqual(body["max_completion_tokens"], 99)
                self.assertNotIn("max_tokens", body)
                (body,) = self.exchange(module, call, LOCAL, max_tokens=99)
                self.assertEqual((body["max_tokens"], body["temperature"]), (99, 0.0))
                self.assertNotIn("max_completion_tokens", body)

    def test_refused_fields_are_left_out_and_remembered(self):
        refuse = (("max_tokens", "unsupported_parameter"), ("temperature", "unsupported_value"))
        for name, module, call in CLIENTS:
            with self.subTest(client=name):
                bodies = self.exchange(module, call, LOCAL + "/" + name, refuse, max_tokens=99)
                self.assertEqual(len(bodies), 3)
                self.assertEqual(bodies[-1], {"model": "m", "messages": [], "max_completion_tokens": 99})
                (again,) = self.exchange(module, call, LOCAL + "/" + name, refuse, max_tokens=99)
                self.assertEqual(again, bodies[-1])

    def test_other_bad_requests_still_fail_at_once(self):
        for name, module, call in CLIENTS:
            for failure in (refusal("messages"), refusal("max_tokens", "invalid_value"), refusal(["temperature"])):
                with self.subTest(client=name), patch.object(module.urllib.request, "urlopen", side_effect=failure) as request:
                    with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                        call([], model="m", api_base=LOCAL, api_key="k")
                    self.assertEqual(request.call_count, 1)

    def test_a_temperature_that_was_not_used_is_not_recorded(self):
        for module in (cpu_optimizer, metal_optimizer):
            self.assertEqual(module._sent_temperature(0.35, "m", OPENAI), 0.35)
            self.exchange(module, module.query_chat_completion, OPENAI, (("temperature", "unsupported_value"),))
            self.assertIsNone(module._sent_temperature(0.35, "m", OPENAI))


if __name__ == "__main__":
    unittest.main()
