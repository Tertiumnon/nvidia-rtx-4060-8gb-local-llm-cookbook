# Changelog

All notable changes to this project's tooling are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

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