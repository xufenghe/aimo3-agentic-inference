# vLLM setup

This project speaks the OpenAI Chat Completions protocol. vLLM is one compatible server, but exact flags depend on the installed vLLM release and the model's chat/tool format.

## Example server

In an environment where vLLM and a supported GPU runtime are already installed:

```bash
vllm serve openai/gpt-oss-20b \
  --host 127.0.0.1 \
  --port 8000 \
  --enable-auto-tool-choice \
  --tool-call-parser openai \
  --api-key local-token
```

Keeping the server on `127.0.0.1` avoids unintentionally exposing it to the network. For remote or multi-user service, place authentication, TLS, rate limits, and request-size limits in a reverse proxy; do not treat a development server as an internet-facing security boundary.

## Client check

```bash
export AIMO_API_KEY=local-token
aimo3 doctor --base-url http://127.0.0.1:8000/v1 --model openai/gpt-oss-20b
```

The command fails if the endpoint is reachable but does not list the requested model, which catches
model-name and routing mistakes before a longer solve run.

Then start with one reasoning attempt. The default early-stop threshold is four votes,
so lower it to one when running a single attempt:

```bash
aimo3 solve \
  --base-url http://127.0.0.1:8000/v1 \
  --model openai/gpt-oss-20b \
  --attempts 1 \
  --early-stop 1 \
  --workers 1 \
  --max-tokens 2048 \
  --timeout 120 \
  "Compute 19 + 23."
```

Check the output: an `answer` of `42` confirms the solve returned the expected result.
If `python_calls` is zero, the model answered without using Python; that run did not test
tool calling. One attempt can make more than one model request if it uses the tool.
The relevant upstream references are the [vLLM OpenAI-compatible server guide](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/) and [tool-calling guide](https://docs.vllm.ai/en/latest/features/tool_calling/).

## Compatibility switches

- `--no-python-tool` omits the tool schema and removes the Python suggestion from the default system prompt.
- `--reasoning-effort none` removes `reasoning_effort` from requests.
- `--max-tool-rounds 0` permits only the initial model response and uses the same tool-free request.
  With a positive limit, once the last tool round is used, the final request keeps the tool
  results in the conversation but omits the tool schema and the default Python suggestion.
- `--temperature 0` is useful for a deterministic transport smoke test, though it defeats reasoning-path diversity.

The default model name is only a convenience. Any compatible served model may be selected with `--model`.

## Offline response compatibility

The backend parser is covered by synthetic, sanitized vLLM response fixtures for both a
completed text answer and a structured Python tool call. The fixtures exercise finish reasons,
usage counters, and the Chat Completions log-probability shape without storing private prompts,
credentials, or model reasoning. They live under `tests/fixtures/vllm/` and are tested entirely
offline; passing them does not claim that a live model or GPU deployment was tested.
