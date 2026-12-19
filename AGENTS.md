# AGENTS.md

Conventions for agents working in this repo. Read before changing anything under `scripts/`.

## What this is

Local Windows tooling (Bun + TypeScript) for one PC: an RTX 4060 Ti 8 GB running local LLMs via
PolyStrata. Unlike the Arc B60 cookbook (which drives a remote server over SSH), **everything here
runs locally** — there is no `server/` mirror and no SSH layer. Processes, ports and readiness are
managed through `scripts/server--run/` only.

## Layout

```
scripts/
  cli--run/cli--run.ts                  the one way a command ends (stderr one-liner, exit 1)
  server--run/server--run.ts            the one way a command touches a server process; also the one
                                        place endpoint URLs are built (apiBase, readyEndpoint)
  model--switch/model--switch.registry.ts   the one typed source of truth for models/engines
  model--switch/model--switch.ts        switch (+ switch:list)
  model--download/model--download.ts    (re)install via PolyStrata setup.py
  context--set/context--set.ts          change the served context (+ context--state.ts: run-config tuning)
  model--test/model--test.ts            speed benchmark (TTFT, tok/s, prefill probe)
  model--quality/model--quality.ts      pass/fail suite (+ model--quality.tasks.ts, model--quality.judge.ts)
  opencode--setup/opencode--setup.ts    rewrite ~/.config/opencode/opencode.json (exports setupOpencode)
  server--start|stop|restart/           thin wrappers over server--run
```

One directory per command, named `area--action/area--action.ts`. Shared modules are not commands.

## Rules

1. **The registry is the single source of truth.** New model ⇒ new entry in
   `model--switch.registry.ts` with install paths, `installArgs` and the opencode spec. Commands
   must not hardcode paths, ports or model ids — derive from the entry.
2. **`cli--run` ends every command.** Wrap the body in `cli(async () => ...)`; throw `Error` with a
   fix hint (`- run: bun run update:model:<id>`). No stack traces, no debug logging.
3. **`server--run` is the only process layer.** Nothing else may `taskkill`, `Bun.spawn` a server or
   poll the API. Liveness during startup is checked against the spawned process, never the port —
   the engine loads for ~a minute before anything binds :8080.
4. **Spawn detached + hidden.** Bun puts children in a job object that kills the tree when the CLI
   exits; `detached: true` (+ `unref()`) makes the server survive. But Bun's detached child then gets
   its **own console**, which shows a terminal window - and PolyStrata stops the model when a console
   closes, so that window is a loaded gun. `windowsHide: true` hides it. Both flags are required;
   verified empirically 2026-12-19 (Bun 1.4.4, Windows 11). Stopping is `server:stop`, never a window.
5. **Fail before destroying.** `assertInstalled` runs before any stop in switch/restart: a broken
   install must never take down a healthy server.
6. **opencode config is user state.** `setupOpencode` keeps a timestamped `.bak-` before every write,
   preserves unknown keys and any existing `apiKey`, and replaces only the served provider's models
   map plus the top-level `model`/`small_model`.
7. **Strict TS, no `any`.** `tsc --noEmit` (via `bun run typecheck`) must pass. Explicit return types
   on exported functions. Discriminated unions over optional fields.
8. **Logs go to `.run/`** (gitignored). Never write scratch files into the repo root.
9. **Tests derive the endpoint from the registry** and check readiness via `serverStatus()`; they
   never hardcode ports. Quality verdicts must stay deterministic (no LLM judge); code tasks run
   the model's reply in a local `bun` subprocess with a timeout — convenience, not a security
   sandbox. Test output goes to `test-results/` (gitignored).
10. **The context tuning lives in the run config's `args`** (`--max-context`, `--kv`,
    `--kv-block-cache`; never `args_written` — PolyStrata honours the hand-set difference). The
    registry maps each size to the flags it needs on 8 GiB (`contexts`, default 128k = q8_0 +
    block-cache + `--kv-block-stage-above 0`: staged mode dies on prefix reuse past the 64k cut,
    measured): fp16 attention rows fail to grow past ~48k tokens on this card (measured), q8_0
    halves them, `--kv-block-cache` parks the cache in pinned RAM behind a VRAM ring (PolyStrata's
    documented 4060-8GB pattern). setup.py rewrites the config on reinstall/update and resets the
    tuning — re-run `bun run context` afterwards. opencode's `limit.context` follows the live config.

## Machine facts (measured, do not guess)

- RTX 4060 Ti **8188 MiB** (not 12+); docs recommending ≥12 GB models need the engine's RAM offload.
- Qwen4-35B-A3B-GSQ-RCO-Q3_K: 25–37 tok/s generation, ~76% MTP draft acceptance, VRAM ~5.6/8.2 GiB.
- Model shards live in `D:\Portable\AI_models`; `PolyStrata-data\models` is a **junction** to it.
- Shard 2 and mmproj are **hardlinks** — copy tools that replace links with copies double disk use.
- Do not disable the Windows pagefile: commit charge (~33 GiB) exceeds physical RAM (32 GB).
- The model is a reasoning model: `reasoning_content` (thoughts) vs `content` (answer).

## Commit style

Conventional commits (`feat:`, `fix:`, `docs:`, `chore:`), imperative mood, one logical change.