# Replay consensus policies

`aimo3 replay` compares consensus policies without calling a model. Use it to test whether entropy changes selections on saved attempt metadata.

## Fixture schema

Each JSONL row represents one problem but deliberately excludes the problem text and model reasoning:

```json
{"id":"case-1","expected":42,"attempts":[{"answer":42,"mean_entropy":0.2},{"answer":7,"mean_entropy":0.9}]}
```

- `id` uniquely identifies the case within the file. As in evaluation datasets, use an
  integer or a nonblank string encodable as UTF-8.
- `expected` is an optional integer gold answer.
- `attempts` is a list of attempt summaries.
- `answer` is an integer or `null` when parsing failed.
- `mean_entropy` is a finite non-negative number representable as a Python float. Use `null`
  when entropy is unavailable or infinite.
- `has_error` is an optional boolean (default `false`). Copy `AttemptResult.has_error`
  rather than the error message. Both policies ignore a failed attempt even if it returned
  an integer, so a case with only failed attempts counts as unanswered. A Python tool
  error that the attempt recovered from does not by itself set this flag.

The parser accepts only these documented fields. Any additional field at either the record or attempt level is rejected, so replay fixtures do not accidentally retain private problem text, prompts, or model reasoning. In both evaluation datasets and replay fixtures, each field name must be unique within its JSON object: a second `answer` in the same object is an error, not an override.

## Run a replay

```bash
aimo3 replay examples/replay_attempts.jsonl
```

The CLI summarizes the file in one pass. In Python, pass the reader directly without
building a list of all attempts:

```python
from aimo3_inference import read_replay_jsonl, summarize_replay

summary = summarize_replay(read_replay_jsonl("examples/replay_attempts.jsonl"))
print(summary["comparison"])
```

The reader still tracks record IDs and line numbers to detect duplicates.

The deterministic JSON summary reports record and scored-record counts, answered-record count,
coverage rate, correct-selection count, and accuracy for vote-only and inverse-entropy policies. It
includes a 95% Wilson confidence interval for each policy's accuracy and reports how often their
selected answers disagree. The paired comparison separates scored
cases where both policies are correct or incorrect from cases fixed or harmed by inverse entropy;
`accuracy_delta` is inverse-entropy accuracy minus vote-only accuracy. Rates and deltas are `null`
when their denominator is zero. Vote-only ties fall back to the smaller integer; inverse-entropy
ties use the package's existing confidence ranking.
