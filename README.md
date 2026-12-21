# nvidia-rtx-4060-8gb-local-llm-cookbook

Local LLM serving on this PC (CachyOS Linux, RTX 4060 Ti 8 GB, 32 GB RAM): one command to switch,
download, start, stop or restart the model, and the [opencode](https://opencode.ai) and
[pi](https://pi.dev) (pi-bolt) configs are rewritten automatically when the served model changes. Built on
[PolyStrata](https://github.com/simplexai-labs/PolyStrata) (strata-poly CUDA engine).

Everything runs **locally** — no SSH, no remote server. The PolyStrata install lives in
`~/PolyStrata` (checked out at a release tag) and the model files in `~/PolyStrata-data`
(see `docs/USAGE_POLYSTRATA.md` for the full picture).

## Requirements

- [Bun](https://bun.sh) ≥ 1.4 (`bun install` once to fetch dev dependencies)
- The PolyStrata install at `~/PolyStrata` (on a release tag — `main` can be ahead of the latest
  release and then setup wants to compile locally) and models at `~/PolyStrata-data/models`

## Commands

| Command | What it does |
|---|---|
| `bun run switch` | Make the registry model the served one **and sync opencode** (idempotent: re-syncs if already serving) |
| `bun run switch:list` | Show every registry model with its live status (stopped / loading / ready) |
| `bun run switch <id>` | Switch to a specific registry id |
| `bun run model:download [id]` | (Re)install a model through PolyStrata `setup.py` — catalog sizes verify in place (checksums, resumable) |
| `bun run update:model:qwen4-iq3xxs` | Shortcut for the model installed on this PC |
| `bun run server:start [id]` | Start the server headless (log: `.run/server-<id>.log`), wait until the API answers |
| `bun run server:stop` | Stop every server this registry knows about |
| `bun run server:restart [id]` | Stop all, start the model, wait until ready (opencode untouched) |
| `bun run opencode [id]` | Re-point opencode at the served model without touching the server |
| `bun run pi [id]` | Re-point pi / pi-bolt (`~/.pi/agent`) at the served model without touching the server |
| `bun run context [size] [id]` | Show or change the context size (32k / 64k / 128k, default 128k): rewrites the run config (incl. KV flags), restarts, syncs opencode |
| `bun run test:model:speed [<id>] [<context>]` | Speed benchmark: TTFT, tok/s, prefill probe. With a context (e.g. `64k` / `--context 64k`) the model is started at that size, benchmarked, and the original tuning restored; `--contexts 32k,64k` / `--all-contexts` sweeps sizes |
| `bun run test:model:speed:contexts [id]` | Shortcut for `test:model:speed --all-contexts [id]`: every registry context, comparison table |
| `bun run test:model:quality [id]` | 6-task pass/fail suite (~15 s), exit 1 on any failure |
| `bun run typecheck` | `tsc --noEmit` |

## How a switch works

1. **Files first** — the model shards the run config points at must exist (a broken install never
   takes down a healthy server).
2. **Stop everything** — one server owns the 8 GiB GPU; `SIGTERM` to the port listener's process
   tree (python wrapper + engine), `SIGKILL` for stragglers.
3. **Start detached** — the server runs in its own session (`detached` + `unref`) so it outlives the
   CLI and a terminal hangup; stdout/stderr land in `.run/server-<id>.log`.
4. **Wait for ready** — poll `/v1/models` (1–3 min on a cold boot), fail fast with a log tail if the
   process dies.
5. **Sync the agent configs** — rewrite `~/.config/opencode/opencode.json` (provider baseURL, models
   map, `model`/`small_model`) and `~/.pi/agent/models.json` + `settings.json` (provider, default
   model), keeping the previous files as `*.bak-<timestamp>`.

## Adding a model

Edit `scripts/model--switch/model--switch.registry.ts` — the one typed source of truth. Each entry
carries the PolyStrata install paths, the `setup.py` arguments and the opencode/pi model specs; every
command derives from it. See `AGENTS.md` for the full rules.

## Testing the model

Both test commands take endpoint and model from the registry (server must be up) and write records
to `test-results/` (gitignored). Full guide, including model/context selection and what each
number means: [`docs/TESTING.md`](./docs/TESTING.md).

```bash
bun run test:model:speed            # TTFT, generation/overall tok/s, UUID-prefixed prefill probe (serving model)
bun run test:model:speed qwen4-iq3xxs 64k   # model + context: start at 64k, benchmark, restore original tuning
bun run test:model:speed qwen4-iq3xxs --context 128k   # same, flag form
bun run test:model:speed:contexts qwen4-iq3xxs   # same at 32k, 64k and 128k (restarts per size; original tuning restored)
SPEED_TEST_PREFILL_FRACTION=0.5 bun run test:model:speed --all-contexts  # long probe = 50% of each context
bun run test:model:quality          # pass/fail: arithmetic, formats, JSON, two code tasks
bun run test:model:quality --effort=medium --max-tokens=2048
SPEED_TEST_ITERATIONS=5 bun run test:model:speed   # also _MAX_TOKENS, _TEMPERATURE, _PROMPT
```

Quality tasks live in `scripts/model--quality/model--quality.tasks.ts` and all have deterministic
verdicts (no LLM judge). Code tasks execute the model's reply in a throwaway local `bun` subprocess
with a 15 s timeout — a convenience, not a security sandbox.

## Context size

The engine allocates its KV cache from `--max-context` in the run config at start and grows it on
demand. `bun run context` shows the current tuning and switches between the allowed ones — each
size carries the engine flags it needs on an 8 GiB card (registry: `contexts`, default 128k):

| Size | Engine flags | Why |
|---|---|---|
| `32k` | (defaults, fp16 KV) | fits in VRAM, fastest |
| `64k` | `--kv q8_0` | KV rows halved; "slightly different answers" |
| `128k` | `--kv q8_0 --kv-block-cache --kv-block-stage-above 0` | attention cache parked in pinned RAM, block cache used from the start |

```bash
bun run context          # current tuning + allowed sizes
bun run context 64k      # rewrite config, restart, sync opencode
```

Why the flags: measured on this card class, fp16 attention rows (~32 KiB each) **fail to grow past
~48k tokens** (`not enough VRAM to grow the attention cache`). q8_0 halves the rows;
`--kv-block-cache` is PolyStrata's documented exact-attention pattern for RTX 4060 8 GB (their
benchmarks run 252K on this card class). `--kv-block-stage-above 0` matters for agent sessions: in
staged mode (default) the engine still tries to grow the VRAM cache once a reused-prefix conversation
crosses the 64k cut and errors out; with `0` the block cache is used from the start and that growth
path never runs. Verified: an 86k-token conversation with prefix reuse answered in 14 s with zero
VRAM errors. The measurements carry over from the same GPU model on the previous Windows host; the
128k start + speed benchmark were re-verified on this Linux host (2026-12-20).

A reinstall (`bun run update:model`, PolyStrata updates) rewrites the run config and resets the
tuning — re-run `bun run context 128k` afterwards. Longer context still means slower prefill on
very long prompts; after a huge prompt, decode is briefly slow while the expert cache re-warms.

## Docs

- `docs/USAGE_POLYSTRATA.md` — install layout, manual start/stop, API usage, troubleshooting, SHA-256s