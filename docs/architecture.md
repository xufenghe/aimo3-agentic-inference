# Architecture

There are two layers. The runner talks to the model and handles tool calls. The orchestrator only knows about attempts, deadlines, and answers. Keeping those apart lets the control logic run in tests without a GPU.

## Request lifecycle

1. `InferenceOrchestrator` creates a shared cancellation event and one `AttemptContext` per attempt.
2. `ToolAugmentedMathRunner` assigns each attempt a reasoning family and constructs its message history.
3. `ChatBackend.complete` sends a Chat Completions request with an attempt-specific deterministic seed.
4. If the model requests `execute_python`, the runner executes it, returns a structured tool result, and continues the same conversation.
5. The final assistant text passes through the strict boxed-integer parser.
6. Completed answers are ranked by raw votes, inverse-entropy confidence, median entropy, and numeric value.
7. The orchestrator returns on consensus, exhaustion, or the absolute deadline and signals unfinished attempts to stop.

## Stable interfaces

### `ChatBackend`

A backend takes messages and generation settings and returns a `ChatCompletion`. A new transport only needs to implement this protocol; the rest of the loop stays unchanged.

`OpenAICompatibleBackend` reads at most 16 MiB from a successful response before rejecting it. Set `max_response_bytes` explicitly when a trusted endpoint needs a different bound, such as a run that returns dense token logprobs.

### `AttemptRunner`

An attempt runner is a callable from `AttemptContext` to `AttemptResult`. It can wrap a live model call, a cached response, or a test fixture.

### `SolveOutcome`

An outcome holds the selected answer, ranked candidates, completed attempts, elapsed time, and stop reason. The evaluator reads this object directly instead of scraping terminal output.

`SolverConfig` validates attempt counts, worker counts, consensus thresholds, and answer bounds.
`MathRunnerConfig` validates generation limits. Both check numeric settings at construction:
`entropy_floor`, `temperature`, `top_p`, and `request_timeout` accept finite floats or integers
within their allowed ranges, not booleans or numeric strings. For example, use `temperature=0`,
not `temperature=False`.

## Invariants

- Deadlines use `time.monotonic()` and are finite, absolute values. Non-finite or expired
  deadlines raise `ValueError` before worker threads start.
- Only integer answers inside the configured `SolverConfig` bounds may enter consensus, including
  when an application supplies a custom attempt runner instead of the boxed-integer parser.
- Attempts with an error detail or an `error` finish reason count as completed but cast no
  vote toward early stopping or final selection, even if a custom runner supplies an answer.
  Both replay policies ignore these votes too. A recovered Python tool error is not an
  attempt failure.
- Responses that request a tool cannot contribute an answer until a later tool-free response.
- Tool calls are executed only when the finish reason is `tool_calls`, `stop`, or omitted.
  Interrupted, filtered, and unrecognized finish reasons stop the attempt without running tools.
- Raw vote count outranks entropy-derived confidence.
- Ties are deterministic; confidence weights use accurate summation so rounding does not
  break equal-evidence ties when attempt completion order changes.
- Tool failures remain local to an attempt.
- An exception in one attempt does not terminate the solve.
- Run telemetry excludes problem text and generated reasoning by default.

## Cancellation model

Python threads cannot forcibly stop an in-flight HTTP call. The backend request timeout is clipped
to the solve's remaining budget, and the orchestrator returns once its absolute deadline is reached.
A backend response received at or after that deadline cannot contribute an answer. The runner counts
its usage in its own attempt result, but the orchestrator does not wait for unfinished attempts or
revise an already returned `SolveOutcome`. Late usage can therefore be absent from the JSONL log and
evaluation summary. The shared event asks unfinished runners not to start further model/tool rounds
after consensus. For expensive production deployments, pair this with server-side request
cancellation or a request proxy that enforces deadlines.

## Extending the system

To add a backend, implement `ChatBackend.complete` and normalize text, tool calls, logprobs, usage, and finish reason. A second tool needs its own narrow schema and executor plus a dispatch branch in the runner. For voting experiments, replay the same `AttemptResult` records through another selector so model sampling does not change between runs.
