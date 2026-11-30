import json
import math
import threading
import unittest
from http.client import IncompleteRead, RemoteDisconnected
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from aimo3_inference.backends import BackendError, OpenAICompatibleBackend

_VLLM_FIXTURES = Path(__file__).parent / "fixtures" / "vllm"


class _Handler(BaseHTTPRequestHandler):
    request_payload = None
    authorization = None

    def do_GET(self):
        body = json.dumps({"data": [{"id": "openai/gpt-oss-20b"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        type(self).request_payload = json.loads(self.rfile.read(size))
        type(self).authorization = self.headers.get("Authorization")
        body = json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "execute_python",
                                        "arguments": '{"code":"print(6*7)"}',
                                    },
                                }
                            ],
                        },
                        "logprobs": {
                            "content": [
                                {
                                    "token": "x",
                                    "logprob": -0.2,
                                    "top_logprobs": [
                                        {"token": "x", "logprob": -0.2},
                                        {"token": "y", "logprob": -1.8},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "usage": {"completion_tokens": 12},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


class OpenAICompatibleBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address
        cls.backend = OpenAICompatibleBackend(f"http://{host}:{port}/v1", api_key="local")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_lists_models(self) -> None:
        self.assertEqual(self.backend.list_models(), ("openai/gpt-oss-20b",))

    def test_rejects_malformed_model_entries(self) -> None:
        invalid_rows = (
            (None, r"data\[0\] must be an object"),
            ({}, r"data\[0\]\.id must be a non-empty string"),
            ({"id": 42}, r"data\[0\]\.id must be a non-empty string"),
            ({"id": "  "}, r"data\[0\]\.id must be a non-empty string"),
        )

        for row, error in invalid_rows:
            with self.subTest(row=row), patch.object(
                self.backend, "_request_json", return_value={"data": [row]}
            ):
                with self.assertRaisesRegex(BackendError, error):
                    self.backend.list_models()

    def test_rejects_oversized_responses_before_parsing(self) -> None:
        backend = OpenAICompatibleBackend("http://example.test/v1", max_response_bytes=4)
        with patch("urllib.request.urlopen", return_value=BytesIO(b'{"data":[]}')):
            with self.assertRaisesRegex(BackendError, "response exceeded 4 bytes"):
                backend.list_models()

    def test_rejects_non_utf8_responses(self) -> None:
        with patch("urllib.request.urlopen", return_value=BytesIO(b"\xff")):
            with self.assertRaisesRegex(BackendError, "non-UTF-8"):
                self.backend.list_models()

    def test_wraps_connection_failures_as_backend_errors(self) -> None:
        for error in (
            ConnectionResetError("synthetic connection reset"),
            RemoteDisconnected("synthetic remote disconnect"),
        ):
            with self.subTest(error=type(error).__name__), patch(
                "urllib.request.urlopen", side_effect=error
            ):
                with self.assertRaisesRegex(BackendError, "backend request failed") as caught:
                    self.backend.list_models()

                self.assertIs(caught.exception.__cause__, error)

    def test_wraps_incomplete_response_and_closes_it(self) -> None:
        response = BytesIO()
        error = IncompleteRead(b'{"data":', 10)
        with patch.object(response, "read", side_effect=error), patch(
            "urllib.request.urlopen", return_value=response
        ):
            with self.assertRaisesRegex(BackendError, "backend request failed") as caught:
                self.backend.complete(model="test-model", messages=[])

        self.assertIs(caught.exception.__cause__, error)
        self.assertTrue(response.closed)

    def test_closes_http_error_response_after_reading_bounded_detail(self) -> None:
        response = BytesIO(b"temporary overload")
        error = HTTPError(self.backend.models_url, 429, "Too Many Requests", None, response)
        with patch.object(response, "read", wraps=response.read) as read, patch(
            "urllib.request.urlopen", side_effect=error
        ):
            with self.assertRaisesRegex(
                BackendError, "backend HTTP 429: temporary overload"
            ) as caught:
                self.backend.list_models()

            read.assert_called_once_with(1_000)

        self.assertIs(caught.exception.__cause__, error)
        self.assertTrue(response.closed)

    def test_wraps_http_error_body_read_failures_and_closes_response(self) -> None:
        for read_error in (
            IncompleteRead(b"partial diagnostic", 10),
            ConnectionResetError("synthetic connection reset"),
            TimeoutError("synthetic read timeout"),
        ):
            with self.subTest(error=type(read_error).__name__):
                response = BytesIO()
                http_error = HTTPError(
                    self.backend.models_url, 503, "Service Unavailable", None, response
                )
                with patch.object(response, "read", side_effect=read_error) as read, patch(
                    "urllib.request.urlopen", side_effect=http_error
                ):
                    with self.assertRaisesRegex(
                        BackendError, "backend HTTP 503: failed to read error response"
                    ) as caught:
                        self.backend.list_models()

                    read.assert_called_once_with(1_000)

                self.assertIs(caught.exception.__cause__, read_error)
                self.assertTrue(response.closed)

    def test_validates_response_size_limit(self) -> None:
        for value in (True, 0, -1, 1.5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    OpenAICompatibleBackend(max_response_bytes=value)

    def test_parses_tool_call_and_logprobs(self) -> None:
        completion = self.backend.complete(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": "6*7?"}],
            tools=[{"type": "function", "function": {"name": "execute_python"}}],
            temperature=1.0,
            top_p=1.0,
            max_tokens=100,
            seed=42,
            timeout=2,
            top_logprobs=2,
            reasoning_effort="high",
        )
        self.assertEqual(completion.tool_calls[0].name, "execute_python")
        self.assertEqual(completion.token_logprobs[0]["x"], -0.2)
        self.assertEqual(completion.usage["completion_tokens"], 12)
        self.assertEqual(_Handler.authorization, "Bearer local")
        self.assertFalse(_Handler.request_payload["parallel_tool_calls"])
        self.assertEqual(_Handler.request_payload["reasoning_effort"], "high")

    def test_parses_sanitized_vllm_final_response(self) -> None:
        response = json.loads((_VLLM_FIXTURES / "chat_final.json").read_text())

        completion = OpenAICompatibleBackend._parse_completion(response)

        self.assertEqual(completion.text, r"The verified answer is \boxed{42}.")
        self.assertEqual(completion.finish_reason, "stop")
        self.assertEqual(completion.token_logprobs, ({"42": -0.1, "41": -2.4},))
        self.assertEqual(
            completion.usage,
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    def test_parses_sanitized_vllm_tool_response(self) -> None:
        response = json.loads((_VLLM_FIXTURES / "chat_tool_call.json").read_text())

        completion = OpenAICompatibleBackend._parse_completion(response)

        self.assertEqual(completion.text, "")
        self.assertEqual(completion.finish_reason, "tool_calls")
        self.assertEqual(len(completion.tool_calls), 1)
        self.assertEqual(completion.tool_calls[0].name, "execute_python")
        self.assertEqual(completion.tool_calls[0].arguments, '{"code":"print(6 * 7)"}')

    def test_rejects_malformed_tool_calls_instead_of_silently_dropping_them(self) -> None:
        base_response = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {"role": "assistant", "content": ""},
                }
            ]
        }
        invalid_calls = (
            ("not-an-object", r"tool_calls\[0\] must be an object"),
            ({"id": "call-1"}, r"tool_calls\[0\]\.function must be an object"),
            (
                {"function": {"name": "execute_python", "arguments": "{}"}},
                r"tool_calls\[0\]\.id must be a non-empty string",
            ),
            (
                {"id": "call-1", "function": {"arguments": "{}"}},
                r"tool_calls\[0\]\.function\.name must be a non-empty string",
            ),
            (
                {
                    "id": "call-1",
                    "function": {"name": "execute_python", "arguments": {}},
                },
                r"tool_calls\[0\]\.function\.arguments must be a string",
            ),
        )

        for raw_call, error in invalid_calls:
            with self.subTest(raw_call=raw_call):
                response = json.loads(json.dumps(base_response))
                response["choices"][0]["message"]["tool_calls"] = [raw_call]
                with self.assertRaisesRegex(BackendError, error):
                    OpenAICompatibleBackend._parse_completion(response)

    def test_rejects_falsy_non_array_tool_calls(self) -> None:
        for tool_calls in ({}, "", 0, False):
            with self.subTest(tool_calls=tool_calls):
                response = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": tool_calls,
                            }
                        }
                    ]
                }
                with self.assertRaisesRegex(BackendError, "tool_calls must be an array"):
                    OpenAICompatibleBackend._parse_completion(response)

    def test_rejects_non_text_finish_reason(self) -> None:
        for finish_reason in (0, False, [], {}):
            with self.subTest(finish_reason=finish_reason):
                response = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "answer"},
                            "finish_reason": finish_reason,
                        }
                    ]
                }
                with self.assertRaisesRegex(BackendError, "finish_reason must be a string or null"):
                    OpenAICompatibleBackend._parse_completion(response)

    def test_rejects_non_numeric_and_non_finite_logprobs(self) -> None:
        invalid_values = (
            (None, "must be a number"),
            (True, "must be a number"),
            ("-0.2", "must be a number"),
            (math.nan, "must be finite"),
            (math.inf, "must be finite"),
            (-(10**400), "must be finite"),
        )

        for value, error in invalid_values:
            for location in ("row", "top_logprobs"):
                with self.subTest(value=value, location=location):
                    row = {"token": "x", "logprob": value, "top_logprobs": []}
                    if location == "top_logprobs":
                        row = {
                            "token": "x",
                            "logprob": -0.2,
                            "top_logprobs": [{"token": "x", "logprob": value}],
                        }
                    field = r"choice\.logprobs\.content\[0\]"
                    if location == "top_logprobs":
                        field += r"\.top_logprobs\[0\]"
                    response = {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "answer"},
                                "logprobs": {"content": [row]},
                            }
                        ]
                    }
                    with self.assertRaisesRegex(BackendError, rf"{field}\.logprob {error}"):
                        OpenAICompatibleBackend._parse_completion(response)

    def test_rejects_malformed_logprob_structure(self) -> None:
        invalid_logprobs = (
            ([], "choice.logprobs must be an object or null"),
            ({"content": {}}, "choice.logprobs.content must be an array or null"),
            ({"content": ["bad-row"]}, r"content\[0\] must be an object"),
            (
                {"content": [{"token": "x", "logprob": -0.2, "top_logprobs": {}}]},
                r"content\[0\]\.top_logprobs must be an array or null",
            ),
            (
                {"content": [{"top_logprobs": ["bad-item"]}]},
                r"top_logprobs\[0\] must be an object",
            ),
            (
                {"content": [{"top_logprobs": [{"token": 42, "logprob": -0.2}]}]},
                r"top_logprobs\[0\]\.token must be a string",
            ),
            (
                {"content": [{"token": 42, "logprob": -0.2}]},
                r"content\[0\]\.token must be a string",
            ),
        )

        for logprobs, error in invalid_logprobs:
            with self.subTest(logprobs=logprobs):
                response = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "answer"},
                            "logprobs": logprobs,
                        }
                    ]
                }
                with self.assertRaisesRegex(BackendError, error):
                    OpenAICompatibleBackend._parse_completion(response)

    def test_rejects_non_text_message_content(self) -> None:
        for content in (42, True, ["answer"], {"text": "answer"}):
            with self.subTest(content=content):
                response = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content},
                        }
                    ]
                }
                with self.assertRaisesRegex(
                    BackendError, "assistant message content must be a string or null"
                ):
                    OpenAICompatibleBackend._parse_completion(response)

    def test_rejects_malformed_usage_counters(self) -> None:
        invalid_usage = (
            ([], "backend usage must be an object or null"),
            ({"completion_tokens": True}, "usage.completion_tokens"),
            ({"completion_tokens": -1}, "usage.completion_tokens"),
            ({"completion_tokens": 1.5}, "usage.completion_tokens"),
        )

        for usage, error in invalid_usage:
            with self.subTest(usage=usage):
                response = {
                    "choices": [{"message": {"role": "assistant", "content": "answer"}}],
                    "usage": usage,
                }
                with self.assertRaisesRegex(BackendError, error):
                    OpenAICompatibleBackend._parse_completion(response)

    def test_ignores_nested_usage_details(self) -> None:
        response = {
            "choices": [{"message": {"role": "assistant", "content": "answer"}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "total_tokens": 13,
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
        }

        completion = OpenAICompatibleBackend._parse_completion(response)

        self.assertEqual(
            completion.usage,
            {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        )

    def test_accepts_null_message_content_for_tool_calls(self) -> None:
        response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "execute_python",
                                    "arguments": "{}",
                                },
                            }
                        ],
                    }
                }
            ]
        }

        completion = OpenAICompatibleBackend._parse_completion(response)

        self.assertEqual(completion.text, "")
        self.assertEqual(completion.tool_calls[0].name, "execute_python")


if __name__ == "__main__":
    unittest.main()
