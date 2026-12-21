# Testing

How to benchmark and sanity-check the served model. Commands run locally against
`127.0.0.1:8080` (the port comes from the registry entry — nothing here hardcodes it), and every
run writes a record under `test-results/` (gitignored). Historical, aggregated numbers live in
`docs/RESULTS.md`; this file documents how to reproduce a run, not what a previous run found.

Prerequisites: `bun install` once, and the model installed (`bun run model:download [id]`).
`bun run typecheck` (`tsc --noEmit`) must pass before committing script changes.

## Speed test

```bash
bun run test:model:speed                              # whatever model is currently serving
bun run test:model:speed qwen4-iq3xxs                 # a specific registry id (must already be serving)
bun run test:model:speed qwen4-iq3xxs 64k             # model + context (positional, either order)
bun run test:model:speed qwen4-iq3xxs --context 64k   # same, flag form (--context=64k too)
bun run test:model:speed qwen4-iq3xxs --contexts 32k,64k
bun run test:model:speed --all-contexts qwen4-iq3xxs  # every registry context
bun run test:model:speed:contexts qwen4-iq3xxs        # shortcut for --all-contexts
```

### Selecting a model and context

Without a selection, the test benchmarks the model already serving and does not touch the server.
With a context, the command instead starts/restarts the given model at that size (rewriting the
run config's tuning, including its KV flags — see `bun run context`), benchmarks it, and then
**restores the original tuning** in a `finally`, even if a context fails. So a speed test never
leaves the server on a different context than it found it. Selecting a context also syncs
opencode/pi, exactly like `bun run context` does.

The install is checked (`assertInstalled`) before anything is stopped, so a broken install never
takes down a healthy server. Sizes are validated against the registry entry, and invalid forms
fail fast with a hint before any restart:

| Model | Allowed contexts |
|---|---|
| `qwen4-iq3xxs` | `32k` (fp16 KV), `64k` (`--kv q8_0`), `128k` (`--kv nvfp4` + tuned staging/draft/PLE/conversation-cache flags) |
| `qwen4-chiseled-4.0bpw` | `128k` only |

`--context` and `--contexts` are mutually exclusive, as are `--all-contexts` with either, and a
context given both positionally and via `--context`. With no model id, a context selection errors
when more than one registry model exists — pass the id.

### What is measured

Per measured run (after one warm-up by default; skip with `--no-warmup`):

- **TTFT** — time to the first reasoning *or* content token.
- **Generation / overall tok/s** — completion tokens (reasoning tokens count: this is a reasoning
  model) over time after TTFT / total time.
- **Prefill probe** — a UUID-prefixed prompt defeats the engine's prompt cache, so it measures raw
  prompt processing. Without a context selection it is a short (~2,400-token) probe; with a
  context selection it fills `SPEED_TEST_PREFILL_FRACTION` (default `0.25`) of that context, so the
  probe actually grows the KV cache under test. A `*` in `test-results.md` means the prefill number
  is a TTFT estimate instead of server-reported `prompt_ms`.

Defaults: 3 measured runs, `max_tokens` 256, temperature 0.7, prompt
`Write a concise JavaScript function that sorts unique numbers.` Tune with environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `SPEED_TEST_ITERATIONS` | `3` | Measured runs (warm-up is extra). |
| `SPEED_TEST_MAX_TOKENS` | `256` | Generation cap per run. |
| `SPEED_TEST_TEMPERATURE` | `0.7` | Sampling temperature. |
| `SPEED_TEST_PROMPT` | see above | Prompt for the measured runs. |
| `SPEED_TEST_PREFILL_FRACTION` | `0.25` | Fraction of the selected context the prefill probe fills (context selections only; must be in `(0, 1]`). |

A single selected context saves one JSON file; a sweep additionally prints a comparison table and
writes one combined `*-all-contexts.json`. Per-context JSON files land in
`test-results/<model>/`, each run adds a row to `test-results/test-results.md` and a line to
`test-results/runs.jsonl`. Exit code is 1 if every run/context failed.

## Quality suite

```bash
bun run test:model:quality                              # whole suite, default effort low
bun run test:model:quality qwen4-iq3xxs                 # specific registry id
bun run test:model:quality --effort=medium --max-tokens=2048
```

Unlike the context sweep, the quality suite does **not** start or switch models — the selected
model must already be serving (`bun run switch <id>` first). Defaults: `effort` `low`,
`--max-tokens` 1536, temperature 0. `effort` accepts `off|low|medium|high`; the server may reject
`reasoning_effort`, in which case retry with `--effort=off`.

Six deterministic tasks (`scripts/model--quality/model--quality.tasks.ts`, verdicts in
`model--quality.judge.ts` — no LLM judge): `multiply`, `apples`, `primes` (exact numbers),
`invoice-json` (exact JSON), and `sort-unique`, `fib` (code). Code tasks execute the model's reply
in a throwaway local `bun` subprocess with a 15 s timeout — a convenience, not a security
sandbox. Output is one `PASS`/`FAIL`/`ERROR` line per task plus a JSON record in
`test-results/quality/`. Exit code is 1 on any fail or error, so it works as a gate.

## Interpreting results

- Compare like with like: same model, context, iteration count, and probe size. A short prefill
  probe does not predict long-prompt prefill, and differences under ~5 tok/s are within run-to-run
  noise on this card.
- A context sweep restarts the server once per size (1–3 min each), so a 32k/64k/128k sweep takes
  several minutes plus the long prefill probes.
- If the server exits during a context restart, the CLI prints the last log lines and, for a
  selection, attempts the restore — check `.run/server-<id>.log` and re-run `bun run context`
  to re-apply the wanted tuning manually.
- Re-run after any PolyStrata or model update: a reinstall rewrites the run config and resets the
  context tuning, so `bun run context <size>` may be needed before testing.
