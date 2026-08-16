# llm-eval-harness

A golden-dataset and LLM-as-judge evaluation harness for engineers who need to answer one
question before shipping a prompt change: **did this make anything worse?**

It runs YAML-defined eval suites against any OpenAI-compatible endpoint, scores the output
with deterministic checks and structured LLM judges, and diffs two runs to report per-case
regressions. It ships with a deterministic mock provider, so the whole repository — tests,
demo, HTML reports — runs offline with **zero API keys**.

[![CI](https://github.com/ridwanspace/llm-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/ridwanspace/llm-eval-harness/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Quickstart (60 seconds, no API keys)

```bash
git clone https://github.com/ridwanspace/llm-eval-harness
cd llm-eval-harness
make install
make demo
```

`make demo` runs a 6-case support-QA suite against prompt v1, then against prompt v2, then
diffs them. Everything below is real output from that command on the deterministic mock
provider — no key, no network.

### Step 1 — baseline (prompt v1)

```console
$ llm-eval run examples/suites/support_qa_v1.yaml --out runs/v1.json
                                support-qa — support-bot@v1
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━┳━━━━┓
┃                     ┃       ┃      ┃ faithf ┃         ┃           ┃           ┃     ┃    ┃
┃ case                ┃ score ┃ cost ┃ ulness ┃ latency ┃ non_empty ┃ relevance ┃  ms ┃    ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━╇━━━━┩
│ refund-window       │  1.00 │ 1.00 │   1.00 │    1.00 │      1.00 │      1.00 │ 199 │ ✓  │
│ business-hours      │  1.00 │ 1.00 │   1.00 │    1.00 │      1.00 │      1.00 │ 132 │ ✓  │
│ password-reset      │  1.00 │ 1.00 │   1.00 │    1.00 │      1.00 │      1.00 │ 231 │ ✓  │
│ intl-shipping       │  1.00 │ 1.00 │   1.00 │    1.00 │      1.00 │      1.00 │ 135 │ ✓  │
│ cancel-subscription │  1.00 │ 1.00 │   1.00 │    1.00 │      1.00 │      1.00 │ 226 │ ✓  │
│ student-discount    │  0.50 │ 1.00 │   0.00 │    1.00 │      1.00 │      0.00 │  79 │ ✗  │
└─────────────────────┴───────┴──────┴────────┴─────────┴───────────┴───────────┴─────┴────┘
╭────────── summary ──────────╮
│ mean score  0.917           │
│ pass rate   83% (5/6 cases) │
│ mean latency  167 ms        │
│ total cost  $0.000147       │
╰─────────────────────────────╯
```

One case fails. `student-discount` asks a question the supplied context does not answer,
and the v1 prompt invents a discount rather than declining. The faithfulness judge scores
it `0.00`.

### Step 2 — candidate (prompt v2)

Prompt v2 adds an explicit grounding instruction ("answer only from the context; say so
when it does not cover the question") and asks for terser answers.

```console
$ llm-eval run examples/suites/support_qa_v2.yaml --out runs/v2.json
                                support-qa — support-bot@v2
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━┳━━━━┓
┃                     ┃       ┃      ┃ faithf ┃         ┃           ┃           ┃     ┃    ┃
┃ case                ┃ score ┃ cost ┃ ulness ┃ latency ┃ non_empty ┃ relevance ┃  ms ┃    ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━╇━━━━┩
│ refund-window       │  0.65 │ 1.00 │   0.30 │    1.00 │      1.00 │      0.30 │  71 │ ✗  │
│ business-hours      │  0.58 │ 1.00 │   0.17 │    1.00 │      1.00 │      0.17 │  61 │ ✗  │
│ password-reset      │  1.00 │ 1.00 │   1.00 │    1.00 │      1.00 │      1.00 │ 184 │ ✓  │
│ intl-shipping       │  1.00 │ 1.00 │   1.00 │    1.00 │      1.00 │      1.00 │  82 │ ✓  │
│ cancel-subscription │  0.98 │ 1.00 │   0.96 │    1.00 │      1.00 │      0.96 │  53 │ ✓  │
│ student-discount    │  0.95 │ 1.00 │   0.90 │    1.00 │      1.00 │      0.90 │ 203 │ ✓  │
└─────────────────────┴───────┴──────┴────────┴─────────┴───────────┴───────────┴─────┴────┘
╭────────── summary ──────────╮
│ mean score  0.860           │
│ pass rate   67% (4/6 cases) │
│ mean latency  109 ms        │
│ total cost  $0.000158       │
╰─────────────────────────────╯
```

The hallucination is fixed — but the mean score went **down**, from 0.917 to 0.860.

### Step 3 — the diff (this is the point)

```console
$ llm-eval diff runs/v1.json runs/v2.json --html runs/diff.html
╭──────────── prompt regression diff ─────────────╮
│ baseline   support-bot@v1  mean 0.917  pass 83% │
│ candidate  support-bot@v2  mean 0.860  pass 67% │
│ delta      -0.056 mean   -0.167 pass rate       │
╰─────────────────────────────────────────────────╯
  per-scorer aggregate
          delta
┏━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ scorer       ┃  delta ┃
┡━━━━━━━━━━━━━━╇━━━━━━━━┩
│ faithfulness │ -0.113 │
│ relevance    │ -0.113 │
│ cost         │ +0.000 │
│ latency      │ +0.000 │
│ non_empty    │ +0.000 │
└──────────────┴────────┘
                  changed cases (tolerance ±0.02)
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┓
┃ case                ┃ status    ┃ baseline ┃ candidate ┃  delta ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━┩
│ business-hours      │ regressed │     1.00 │      0.58 │ -0.416 │
│ refund-window       │ regressed │     1.00 │      0.65 │ -0.350 │
│ cancel-subscription │ regressed │     1.00 │      0.98 │ -0.022 │
│ student-discount    │ improved  │     0.50 │      0.95 │ +0.450 │
└─────────────────────┴───────────┴──────────┴───────────┴────────┘

3 regressed  1 improved  2 unchanged
html report   → runs/diff.html

gate failed
  · mean score dropped 0.056 (0.917 -> 0.860), allowed drop is 0.000
```

Exit code is `1`, so CI blocks the merge.

This is the output an aggregate score cannot give you. "Mean 0.917 → 0.860" alone would
suggest v2 is simply worse and should be reverted. The per-case breakdown shows what
actually happened: v2 **fixed the hallucination** (`student-discount`, +0.450) and
**broke two previously-correct answers** by making them too terse to still be judged
grounded. That is a specific, actionable finding — tune the terseness instruction, keep
the grounding instruction — and it is invisible in the aggregate.

> The mock judge scores grounding by content-word overlap with the context, so terser
> answers score lower even when correct. That is a property of this offline fixture, not
> a claim about real judges. It is deliberately kept because it produces an honest mixed
> result rather than a demo where the new prompt wins everything.

---

## Why this exists

Most eval tooling reports a single number per run. A single number tells you the
direction of a change but never its shape, and prompt edits are rarely uniformly good:

- A change that lifts the mean can still break the three cases your largest customer
  cares about.
- A change that lowers the mean can be the right call if it eliminates hallucinations
  and only costs you verbosity.
- Judges are stochastic, so a small movement is often noise rather than signal.

Regression diffing addresses all three. `llm-eval diff` matches two runs case by case,
classifies each as regressed / improved / unchanged against a **tolerance band**, and
fails the build on policy you choose. Movement smaller than the tolerance is reported as
unchanged, because a tool that cries "regression" over judge jitter is a tool people
learn to ignore.

---

## Architecture

```
                    suite.yaml ──┐
                    dataset.jsonl│
                    prompt.txt ──┘
                          │
                          ▼
                  ┌───────────────┐
                  │    loader     │  validates YAML/JSONL into Pydantic models
                  └───────┬───────┘
                          ▼
                  ┌───────────────┐        ┌──────────────────────────────┐
                  │    runner     │───────▶│ Provider                     │
                  │  (thread pool)│        │  mock │ openai │ anthropic … │
                  └───────┬───────┘        └──────────────────────────────┘
                          │ output, latency, usage
                          ▼
                  ┌───────────────┐        ┌──────────────────────────────┐
                  │    scorers    │───────▶│ judge Provider               │
                  │               │        │  structured JSON verdict     │
                  │ deterministic │        └──────────────────────────────┘
                  │ + LLM judges  │
                  └───────┬───────┘
                          ▼
                     RunResult ──── save ───▶ runs/v1.json
                          │                        │
                          ▼                        ▼
                  ┌───────────────┐        ┌───────────────┐
                  │   reporters   │        │  diff engine  │◀── runs/v2.json
                  │ terminal│html │        │  + CI gate    │
                  └───────────────┘        └───────┬───────┘
                                                   ▼
                                            exit 0 / 1 → CI
```

Four plug points, each a small interface:

| Extension point | Contract | Add one by |
|---|---|---|
| **Provider** | `complete()` and `complete_json()` | Subclass `Provider`, add to `_BUILDERS` |
| **Scorer** | `score(ctx) -> (float, reason)` | Subclass `Scorer`, decorate `@register("name")` |
| **Reporter** | `RunResult`/`DiffResult` → output | Add a function in `reporters/` |
| **Tracing** | OpenTelemetry spans per case/scorer | `--trace console` or plug an exporter |

Run artifacts are plain JSON with a `schema_version`, so diffing is decoupled from
running: archive a baseline in CI and compare against it weeks later.

---

## Scorers

Deterministic scorers cost nothing and never vary. Reach for them first — a judge that
could have been a regex is wasted money and added variance.

| Scorer | Purpose |
|---|---|
| `exact_match` | Output equals `expected_output` (case/whitespace options) |
| `regex_match` | Pattern present (or absent, with `negate: true`) |
| `contains_all` | Fraction of required substrings present (partial credit) |
| `json_schema_valid` | Output parses as JSON and validates against a JSON Schema |
| `latency_budget` | Within `max_ms`; `graded: true` decays instead of gating |
| `cost_budget` | Within `max_usd`; `graded: true` decays instead of gating |
| `faithfulness` | **Judge** — is every claim grounded in the context? |
| `relevance` | **Judge** — does the answer address the question asked? |
| `rubric_judge` | **Judge** — grade against your own written rubric |

Judges always request **structured output** (`complete_json`) against a fixed schema —
`{"score": 0..1, "reasoning": "..."}` — and the response is validated before use. Nothing
regex-scrapes "Score: 4/5" out of prose. A judge that returns malformed JSON or a
score of `5` on a 0–1 scale raises an error instead of silently poisoning the run.

Example suite:

```yaml
name: support-qa
dataset:
  path: ../datasets/support_qa.jsonl
target:
  name: support-bot
  version: v1
  prompt_file: ../prompts/support_v1.txt
  provider: { kind: mock, model: mock-1 }
judge:
  kind: mock          # swap to a stronger model for real judging
  model: mock-judge-1
scorers:
  - { type: regex_match, name: non_empty, pattern: "\\S" }
  - { type: latency_budget, name: latency, max_ms: 500 }
  - type: faithfulness
    name: faithfulness
    threshold: 0.7
    weight: 2.0       # grounding matters more than the cheap gates
```

---

## Judge variance, honestly

LLM judges are stochastic. `--judge-repeat N` samples each judge N times and aggregates
(`mean` by default, or `median` / `min`), keeping every individual sample on the result so
spread is inspectable rather than hidden.

**Measured on the mock provider** — variance is exactly zero, by construction:

```console
$ python examples/judge_variance.py examples/suites/support_qa_v1.yaml 1 3 5
  --judge-repeat 1: mean=0.9167  max_spread=0.0000  scorers_sampled=0
  --judge-repeat 3: mean=0.9167  max_spread=0.0000  scorers_sampled=12
  --judge-repeat 5: mean=0.9167  max_spread=0.0000  scorers_sampled=12
```

(`scorers_sampled=0` at `--judge-repeat 1` is expected: samples are only recorded when a
judge is sampled more than once.)

**Read that number correctly.** `max_spread=0.0000` says the mock judge is deterministic —
which is exactly what makes the offline demo reproducible. It says **nothing** about how
much a real judge varies. I have not measured judge variance against a live model in this
repo (see [Untested](#what-is-untested)), so no such figure is quoted here. When you point
the harness at a real judge, run `--judge-repeat 5` on your own suite and read the
per-scorer `spread` in the HTML report before choosing a diff tolerance. Set the tolerance
above your observed noise floor, or the gate will fire on jitter.

The default tolerance is `0.02`, chosen as a conservative starting point, not derived from
a measurement. For suites made purely of deterministic scorers, `--tolerance 0` is safe.

---

## CI integration

`.github/workflows/eval-gate.yml` is a reusable workflow that runs a baseline and a
candidate suite, diffs them, writes the table into the job summary, uploads the HTML
report, and fails the job on regression:

```yaml
jobs:
  eval:
    uses: ridwanspace/llm-eval-harness/.github/workflows/eval-gate.yml@main
    with:
      baseline-suite: examples/suites/support_qa_v1.yaml
      candidate-suite: examples/suites/support_qa_v2.yaml
      max-mean-drop: "0.02"
    secrets:
      api-key: ${{ secrets.OPENAI_API_KEY }}   # omit to run on the mock provider
```

Gate policy:

| Flag | Effect |
|---|---|
| `--max-mean-drop 0.02` | Fail if the mean score falls more than 0.02 |
| `--max-regressions 2` | Fail if more than 2 cases regress |
| `--fail-on-any-regression` | Fail if *any* case regresses, even if the mean improves |
| `--tolerance 0.05` | Movement under 0.05 counts as unchanged |

Exit codes are distinct so CI can tell a real regression from a broken config:
`0` pass · `1` gate failed · `2` config/provider error.

This repo runs the gate on itself (`.github/workflows/self-eval.yml`) in two jobs: one
proves a no-op change passes cleanly, and one asserts the v1→v2 comparison **fails with
exit 1**. A gate that cannot fail is decoration, so the failing case is tested too.

---

## Providers

| Kind | Status |
|---|---|
| `mock` | **Verified.** Deterministic, offline; powers the tests and demo |
| `openai` | **Verified live** against DeepSeek's OpenAI-compatible endpoint, 2026-08-16 (see below). Also covered by stubbed-transport unit tests |
| `anthropic` | **Verified** against an Anthropic-*compatible* endpoint (DeepSeek's `/anthropic` surface), 2026-08-16 — **not** against api.anthropic.com itself |
| `gemini` | **Verified live** against `gemini-2.5-flash-lite`, 2026-08-16 — both plain completion and schema-validated judging |

`openai` targets any OpenAI-compatible `/v1/chat/completions` endpoint — Azure, Together,
Groq, Fireworks, OpenRouter, vLLM, Ollama, LM Studio — via `base_url`:

```yaml
provider:
  kind: openai
  model: gpt-4o-mini
  base_url: https://api.openai.com/v1
  api_key_env: OPENAI_API_KEY     # the key itself never goes in the suite file
```

Cost reporting is opt-in: providers that have not been given a price table report
`cost_usd: 0.0` rather than guessing a vendor price, so the cost column is never a
fabricated number. Supply `prices_per_mtok` to make `cost_budget` meaningful:

```yaml
provider:
  kind: openai
  model: deepseek-v4-flash
  base_url: https://api.deepseek.com
  api_key_env: DEEPSEEK_API_KEY
  max_tokens: 4096
  prices_per_mtok:
    deepseek-v4-flash: [0.14, 0.28]   # input, output USD per 1M tokens
```

### What the first live run found

Two bugs that the mock provider could not have surfaced, both now regression-tested:

**1. The JSON-mode fallback was dead on every vendor but one.** `complete_json` requests
`response_format: json_schema` and falls back to `json_object` when the endpoint rejects
it. The fallback triggered on `"json_schema" in str(error)` — but DeepSeek answers
*"This response_format type is unavailable now"*, never naming the field. The retry never
fired, every judge call raised, and the run reported `mean 0.500, pass 0%`: not an error,
just uniformly halved scores. Matching one vendor's prose turned a capability probe into
a silent scoring bug. It now matches the *shape* of the rejection — a 4xx naming either
the parameter or its value — and deliberately does not match 5xx, so an outage cannot be
mistaken for a missing feature.

**2. Reasoning models exhaust `max_tokens` before answering.** With `max_tokens: 1024`,
judge responses were truncated mid-string — `{"score": 1.0, "reasoning": "The ans` — and
the resulting parse failures scored 0. Because truncation depends on how verbose the
model's reasoning happens to be, this produced *apparent judge variance*: three identical
runs scored 0.931 / 1.000 / 0.986, and `--judge-repeat 3` looked **worse** (0.801–0.995)
because it made three times as many calls, each able to truncate. Raising `max_tokens` to
4096 fixed it: three consecutive runs then scored 1.000 / 1.000 / 1.000 with zero errored
scorers. A single probe showed 58 of 106 completion tokens spent on reasoning before any
answer text. Truncation is now diagnosed explicitly rather than reported as invalid JSON:

```
Judge response was truncated before valid JSON. The response hit max_tokens (64),
spending 64 of them on reasoning and was cut off. Raise max_tokens for this provider.
```

The near-miss worth noting: had this been read as real judge noise, the honest-looking
conclusion would have been "LLM judges are noisy, use `--judge-repeat`" — with a
plausible variance figure attached. It was a token-budget bug, and repeat sampling made
it worse, not better.

### The same lesson, a third time

Verifying the `anthropic` adapter turned up the same class of bug once more. Structured
output there is obtained by declaring one tool and forcing it with
`tool_choice: {type: "tool", name: ...}` — the documented Anthropic approach. A reasoning
model rejects that outright:

```
400 {"error":{"message":"Thinking mode does not support this tool_choice"}}
```

`{"type": "auto"}` is accepted and still emits a `tool_use` block alongside the thinking
blocks, so the adapter now falls back to it. That is three separate providers where the
*documented* structured-output mechanism was refused for a vendor-specific reason, and in
each case matching the **shape** of the rejection (a 4xx naming the parameter) rather than
the vendor's prose is what keeps the fallback working on the next endpoint.

One deliberate asymmetry: under `tool_choice: auto` the model may legitimately answer in
prose instead of calling the tool. That failure now says so explicitly, because "model did
not call record_verdict" reads like a transport fault when it is really a prompt problem.

### Two judges, two verdicts

The same six-case suite, same prompt, judged by two different models:

```bash
llm-eval run examples/suites/live_deepseek_v1.yaml   # mean 1.000, 6/6 pass, $0.000220
llm-eval run examples/suites/live_gemini_v1.yaml     # mean 0.944, 5/6 pass, $0.000107
```

`gemini-2.5-flash-lite` failed `student-discount` on faithfulness (0.00) where
`deepseek-v4-flash` passed it. Neither is obviously right — the answer generalises
slightly beyond the supplied context, and the two judges drew the line differently.

The practical consequence is that a judge model is part of your eval's definition, not
an interchangeable detail: swapping it moves scores for reasons that have nothing to do
with the system under test. That is precisely what `llm-eval diff` is for, and it is
also why the harness records the judge's model in every run artifact.

---

## What is untested

Stated plainly, because an eval tool that overstates its own verification is
self-defeating:

- **No adapter has been run against api.anthropic.com itself.** `openai` (DeepSeek),
  `gemini` (`gemini-2.5-flash-lite`) and `anthropic` (DeepSeek's Anthropic-compatible
  `/anthropic` surface) have all been exercised live, but no Anthropic API key was
  available, so first-party Claude support is documented-but-unverified. An
  Anthropic-compatible endpoint exercises the same request builder, response parser and
  tool-use path — it does not prove first-party quirks like beta headers or long-context
  behaviour.
- **The Langfuse exporter is untested.** `--trace langfuse` builds an OTLP/HTTP exporter
  aimed at Langfuse's OpenTelemetry endpoint. It has never been run against a Langfuse
  instance. The verified tracing path is `--trace console`, which emits real
  OpenTelemetry spans per case and per scorer.
- **No judge-variance figure for a real model.** The variance originally observed turned
  out to be a truncation bug (above); once fixed, three consecutive runs scored
  identically, which measures this six-case fixture rather than judge stability in
  general. A real variance estimate needs a harder dataset where the judge is genuinely
  uncertain — this one is not that.
- **The demo numbers are mock numbers.** `mean 0.917` describes a fixture, not any real
  system's accuracy. The live run scored 1.000 on the same suite: `deepseek-v4-flash`
  handles both prompt versions cleanly, so the live diff correctly reports no regression.
  The mock's deliberately-flawed v2 remains the better *illustration* of the feature,
  while the live run is what proves the machinery works against a real provider.

---

## Development

```bash
make install    # venv + editable install with dev extras
make test       # pytest, offline, no keys
make lint       # ruff check + ruff format --check + mypy
make demo       # the A/B regression demo above
```

Current state on Python 3.11.15:

```console
$ make test
179 passed in 1.29s

$ ruff check .
All checks passed!

$ mypy
Success: no issues found in 32 source files
```

The suite covers scorers (deterministic and judge), the diff engine and gate policy, the
YAML/JSONL loader, providers (including stubbed HTTP transports), the runner, both
reporters, and the CLI's exit codes. It requires no API keys and no network.

**Timing.** The three demo commands together take **roughly 1.6–1.9 s** wall-clock (two
sets of 5 consecutive runs measured: 1606–1728 ms and 1698–1858 ms), and a single 6-case
suite run takes ~550 ms. That is dominated by Python interpreter startup, not evaluation —
the mock provider does no I/O. Measured with `date +%s%N` around the commands, warm cache,
on one developer laptop; treat it as an order of magnitude, not a benchmark.

**Report self-containment** is enforced by a test and verified on the generated file: the
8 KB `runs/diff.html` contains no `<link>`, no CDN URL, no external font or script. CSS is
inlined and the only JavaScript is a few lines of vanilla filtering, so the report opens
from `file://` and survives as a CI artifact.

---

## Project layout

```
src/llm_eval/
  models.py         Pydantic v2 config + result models (the run-artifact schema)
  loader.py         suite YAML / JSONL dataset / prompt loading
  runner.py         execution loop, prompt templating, concurrency
  diff.py           regression classification + CI gate policy
  cli.py            typer CLI (run / diff / list / version)
  tracing.py        OpenTelemetry spans; optional Langfuse exporter
  providers/        mock (deterministic) + OpenAI-compatible / Anthropic / Gemini
  scorers/          deterministic scorers + structured LLM judges
  reporters/        rich terminal tables + self-contained HTML
examples/           runnable suites, golden datasets, prompt versions
tests/              179 tests, offline
```

## License

MIT — see [LICENSE](LICENSE).
