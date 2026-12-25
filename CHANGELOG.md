# Changelog

All notable changes to this project's tooling are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Fixed

- Long pi/agent sessions dying with `no VRAM for a prompt's buffers (1066 MiB more)` once the prefix
  grew past ~116k tokens: the shared 128k tuning's `--prompt-batch 2048` makes the re-taken prompt
  buffer want ~1580 MiB, but the expert cache only leaves ~514 MiB free. `tuned128kFlags` now uses
  `--prompt-batch 1024` (buffer ~800 MiB) and `--vram-reserve-mib 1024` (was 384), so
  `want + reserve/4` fits the steady-state free VRAM. Both models' 128k entries get it; re-run
  `bun run context 128k <id>` after a `setup.py` reinstall resets the tuning.

### Added

- **pi / pi-bolt config sync** (`bun run pi [id]`, new `scripts/pi--setup/`): rewrites
  `~/.pi/agent/models.json` (the `strata` provider: baseUrl, `openai-completions` api, model entry
  with the live context window as `contextWindow`) and `settings.json` (`defaultProvider`/
  `defaultModel`), keeping timestamped `.bak-` copies of both. The packaged pi-bolt build shares
  that agent dir, so one write covers both. `switch` and `context` now sync pi alongside opencode;
  the old `arc-b60` provider and other user keys (pi-bolt packages, thinking levels) stay untouched.
- **Chiseled 4.0bpw as a second registry entry** (`qwen4-chiseled-4.0bpw`):
  `WarCollarIndustries/Qwen4-35B-A3B-Chiseled-RCO-Imatrix-GGUF`, single-file 40.5 GB,
  SHA-256 `0a3c4e78...dde0148c81`. Installed via `setup.py --custom-gguf` (no catalog
  family / prebuilt for it in `v0.2.20-poly.16`). The raw file pads every GGUF tensor to
  4 dims, which `strata-poly`'s loader rejects (`bad block_count or embedding_length`);
  `.run/trim-gguf-dims.py` rewrites only the header (drops trailing `1` dims, data bytes
  untouched) and the trimmed copy in `qwen4-chiseled-rco-imatrix-4.0bpw-trimmed/` is what
  is served. Measured 2026-12-21 at 128k/nvfp4 with the poster's tuning: load 12.1 s,
  1,931/10,496 experts resident (2.6 GiB), 73.1 tok/s avg generation, TTFT 72–87 ms,
  6/6 quality tasks pass.
- Shared `tuned128kFlags` (r/LowEndLocalAI u/mdscc 2026-12): `--kv nvfp4` plus the
  staging/draft/PLE/conversation-cache flags, used by both models' 128k entries
  (host adaptations: `--threads 8`, `--pin-workers auto`, disk-cache dir under
  `PolyStrata-data`). `context--state` now carries arbitrary engine flags through
  `EngineTuning.extras` (not just `--kv`/`--kv-block-cache`).

### Changed

- **Ported from Windows to this Linux box** (CachyOS, `~/PolyStrata` at release tag
  `v0.2.20-poly.16`): registry entry replaced with the catalog-installed `qwen4-iq3xxs`
  (`~/PolyStrata-data/models/qwen4-gsq-IQ3_XXS`, config/run-script paths, `installArgs` =
  `setup.py --family qwen4-gsq --model IQ3_XXS --yes --no-start`, opencode model id
  `qwen4-35b-a3b-gsq-rco-iq3_xxs`); `runBat` → `runScript`. Process layer rewritten for Linux:
  `ss -tlnp` instead of `netstat -ano`, /proc tree-walk + SIGTERM/SIGKILL instead of
  `taskkill /F /T` (the engine sets its own process group), `/proc` liveness instead of `tasklist`,
  `.venv/bin/python` instead of `.venv\Scripts\python.exe`, no `windowsHide` (no console window on
  Linux; `detached` + `unref` = own session, survives hangups). Docs (README, AGENTS.md,
  `docs/USAGE_POLYSTRATA.md`) rewritten for Linux paths/commands and this machine's facts
  (driver 620.85.02, prebuilt CUDA 13.0 engine, swap-not-pagefile, hardlinked n-gram table,
  IQ3_XXS SHA-256s). `update:model:qwen4-q3k` → `update:model:qwen4-iq3xxs`.

- `scripts/` refactor, no command surface change: endpoint URLs are built in one place
  (`server--run` exports `apiBase`/`readyEndpoint`, replacing the duplicated `apiFor` in both test
  scripts), the quality suite's verdict logic moved to `model--quality.judge.ts`, the "which model?"
  hint is shared by registry and switch, and `describeTuning` now prints the documented one-line
  form `128k (kv q8_0 + block-cache)` (was comma-separated). `SPEED_TEST_*` numeric knobs fail fast
  with a clear error when set to a non-number (previously a silent NaN run).

### Added

- `--kv-block-stage-above 0` joins the 128k tuning. Measured dead end in staged block-cache mode:
  after a conversation crossed the 64k cut, a follow-up with prefix reuse tried to grow the VRAM
  cache again and died (`not enough VRAM ... to 69632 rows`, session stuck). With `0` the block
  cache is used from the start; an 86k-token conversation with 86k reused tokens then answered in
  14 s with zero VRAM errors. The server wrapper also spawns Python unbuffered (`PYTHONUNBUFFERED=1`)
  so a crash mid-boot leaves its reason in the log instead of an empty file.
- `bun run context <size>` now carries the engine flags each size needs on 8 GiB: `32k` = fp16
  defaults, `64k` = `--kv q8_0`, `128k` = `--kv q8_0 --kv-block-cache` (attention cache in pinned
  RAM behind a VRAM ring). Fixes the measured failure `not enough VRAM to grow the attention cache`
  past ~48k fp16 rows; verified with a 99,249-token prompt (answered correctly, ~497 tok/s prefill,
  engine cuts to its ring at 64k tokens instead of erroring). 128k stays the default.
- `bun run context [size]` — show or change the served context size (`32k`/`64k`/`128k`, default
  `128k`): rewrites `--max-context` in the PolyStrata run config, restarts the server and syncs the
  opencode `limit.context`. The engine log confirms e.g. `context 131072 tokens` on an 8 GiB card.
  Reinstall/update resets it (setup.py owns the config) — re-run the command afterwards.
- `bun run test:model:speed` — speed benchmark against the running server: TTFT, generation and
  overall tok/s from streamed `usage`, UUID-prefixed prefill probe (server `timings.prompt_ms`).
  Tunable via `SPEED_TEST_ITERATIONS|_MAX_TOKENS|_TEMPERATURE|_PROMPT`; `--no-warmup`.
- `bun run test:model:quality` — 6-task pass/fail suite (arithmetic, number list, JSON subset,
  two code tasks executed in a local `bun` subprocess with a 15 s timeout). Deterministic verdicts
  only, no LLM judge; exit 1 on any failure so it works as a gate. `--effort=`, `--max-tokens=`.
- Test records land in `test-results/` (gitignored): per-run JSON, a markdown table and `runs.jsonl`.
- Bun + TypeScript tooling for the local PolyStrata install, mirroring the
  `intel-arc-b60-local-llm-cookbook` conventions (`cli--run` fail-fast wrapper, `area--action`
  script directories, registry as single source of truth, strict TS):
  - `bun run switch [id]` / `switch:list` — stop all, start the chosen model, wait until the API
    answers, then rewrite `~/.config/opencode/opencode.json` (timestamped `.bak-` kept).
  - `bun run model:download [id]` / `update:model:qwen4-q3k` — idempotent (re)install through
    PolyStrata `setup.py` with visible progress.
  - `bun run server:start|stop|restart` — headless start (detached; logs in `.run/`), tree-kill stop,
    restart with pre-flight file check.
  - `bun run opencode [id]` — re-point opencode at the served model without touching the server.
  - `scripts/model--switch/model--switch.registry.ts` — typed registry (install paths, setup args,
    opencode spec) documenting measured facts: tok/s, VRAM/RAM footprint, hardlink and junction caveats.
- `README.md`, `AGENTS.md` (conventions + machine facts), this changelog.