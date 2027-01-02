# Benchmarking

The evaluator writes plain JSONL on purpose. That makes it easy to inspect a run and hard to hide a changed setting behind a dashboard.

## Dataset format

Use one JSON object per line:

```json
{"id":"unique-id","problem":"Problem text","answer":42}
```

`id` must be unique within the file and be an integer or a nonblank string. `problem`
must be a nonblank string. Both fields must be encodable as UTF-8 after JSON decoding.
The evaluator rejects unpaired surrogate escapes in either field before inference;
valid pairs such as `\ud835\udc65` (𝑥) are accepted. Omit `answer` for blind inference.
Keep private or licensed datasets outside the repository; `data/` is ignored by Git.

`aimo3 evaluate` validates the entire JSONL file before the first model request. A duplicate
ID or invalid answer even on the last line fails the run without spending inference time or
replacing existing results. The evaluator rereads the file rather than caching all prompts.

Pass a filename to `--output` (e.g. `outputs/results.jsonl`), not a directory. The evaluator
creates missing parent directories but rejects directory targets before inference, even with
`--overwrite`. Without `--overwrite`, an existing output path stops evaluation before
inference, even if it is a symbolic link whose target is missing.

An empty or blank-line-only dataset is valid: it produces an empty results file and reports
zero records, with `null` accuracy and coverage. Runtime settings are still checked. Invalid
settings leave existing results untouched, even with `--overwrite`.

## Comparison protocol

For every compared configuration, hold constant:

- the exact dataset file and order;
- model identifier, weights, tokenizer, and chat template;
- vLLM version and launch flags;
- hardware allocation and concurrency;
- total timeout, max tokens, and tool policy;
- seed base and number of attempts.

Change one setting at a time. Good first comparisons are tool on/off, one versus four reasoning families, fixed attempts versus early stopping, and vote-only versus entropy tie-breaking.

## Metrics

Track exact-match accuracy, its 95% Wilson confidence interval, coverage, median time, attempts completed, generated tokens, Python calls, Python errors, and stop reasons. Accuracy by itself can hide both sampling uncertainty and a configuration that times out or uses much more compute.

The evaluator prints a final JSON summary with these aggregate metrics and a privacy-conscious
snapshot of the runtime configuration. Use `--seed-base` to select the deterministic seed sequence;
the summary records it alongside the model, attempt budget, timeout, sampling temperature, and tool
settings. It also records `dataset_sha256`, a SHA-256 fingerprint of the exact JSONL bytes, so two
runs can confirm that they used the same input without publishing the dataset. If the dataset changes
during evaluation, the command aborts without publishing the result file. The summary deliberately
omits API keys and endpoint URLs. `accuracy_95_ci` is `null` when no records have gold answers;
otherwise it is a two-element `[lower, upper]` interval. The built-in writer keeps per-record outcomes
and leaves out prompts and chain-of-thought. Public result files should do the same when the problems
are private or licensed.

`configuration.python_tool_enabled` reports whether Python was available to the model.
Both `--no-python-tool` and `--max-tool-rounds 0` set it to `false`. An enabled tool can
still have zero `python_calls` if the model answers directly.

Candidate `confidence_weight` is written as `null` when its internal value is non-finite,
for example after inverse-entropy weights overflow. Ranking still uses the original score;
the JSONL field does not emit the non-standard `Infinity` token.

### Usage and timing boundaries

`early_stop_records` counts problems where the solver reached consensus before collecting
all configured attempts. It equals the number of JSONL rows with `stopped_early: true`.
The CLI prints the same flag for each problem. Agreement on the last attempt counts
toward `stop_reasons.consensus` but not `early_stop_records`. Deadlines do not count as
early stops either. An early return does not prove that the server stopped computing.

`attempt_errors` counts collected attempts with an error detail or an explicit `error`
finish reason. The `solve` output, evaluation JSONL rows, and evaluation summary report
the count without logging exception text. A missing boxed answer alone does not count.
For example, if one request fails and a second returns the correct answer, the record
is correct with one attempt error. `python_errors` counts failed tool calls separately;
an attempt can recover from a tool failure.

`generated_tokens`, `python_calls`, and `python_errors` sum only the attempt results collected in
`SolveOutcome.attempts`. When consensus or a deadline ends the solve, in-flight work may finish
later; its usage is not backfilled into the returned outcome or published summary. These are
observed client-side totals, not complete billing or GPU-compute measurements.

Likewise, `elapsed_seconds` measures how long the solver took to return, not when the model server
stopped all work. For cost comparisons, record server/provider usage and cancellation behavior
separately rather than treating early return or a smaller token total as proof of compute savings.

## Evidence labels

These labels keep results unambiguous:

- **unit-tested** means local control logic passed its deterministic tests;
- **endpoint smoke-tested** means one real server request completed;
- **evaluated** means a named dataset and fixed configuration produced results;
- **competition result** requires an official submission record.

A passing unit test is not a model evaluation, and a local evaluation is not a competition result.
