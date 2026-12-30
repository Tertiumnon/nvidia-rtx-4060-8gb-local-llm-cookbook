# AGENTS.md

Conventions for agents working in this repo. Read before changing anything under `scripts/`.

## What this is

Local Linux tooling (Bun + TypeScript, CachyOS) for one PC: an RTX 4060 Ti 8 GB running local LLMs
via Basalt Ada (the default, `qwen4-basalt` in `~/AI/Engines/basalt-ada`) or PolyStrata (legacy
entries). Unlike the Arc B60 cookbook (which drives a remote server over SSH), **everything
here runs locally** — there is no `server/` mirror and no SSH layer. Processes, ports and readiness
are managed through `scripts/server--run/` only.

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
  pi--setup/pi--setup.ts                rewrite ~/.pi/agent/models.json + settings.json (exports setupPi)
  server--start|stop|restart/           thin wrappers over server--run
```

One directory per command, named `area--action/area--action.ts`. Shared modules are not commands.

## Rules

1. **The registry is the single source of truth.** New model ⇒ new entry in
   `model--switch.registry.ts` with install paths, `installArgs` and the opencode spec. Commands
   must not hardcode paths, ports or model ids — derive from the entry.
2. **`cli--run` ends every command.** Wrap the body in `cli(async () => ...)`; throw `Error` with a
   fix hint (`- run: bun run update:model:<id>`). No stack traces, no debug logging.
3. **`server--run` is the only process layer.** Nothing else may kill processes, `Bun.spawn` a
   server or poll the API. Liveness during startup is checked against the spawned process, never the
   port — the engine loads for ~a minute before anything binds :8080. Port ownership is read from
   `/proc/net/tcp{,6}` + fd inodes (this kernel's `ss` prints only a header — no sock_diag — so
   `ss` sees nothing), and a pre-bind wrapper is found by its `--config` in `/proc/<pid>/cmdline`.
   A `.run/server.lock` serialises the check-stop-spawn decision of start/stop/restart/switch/context.
4. **Spawn detached.** On Linux `detached: true` (+ `unref()`) puts the server in its own session so
   it survives the CLI exiting and terminal hangups (SIGHUP); there is no job object and no console
   window to hide. Stopping is `server:stop` — `SIGTERM` to the port listener's process tree
   (python wrapper + engine, via /proc), `SIGKILL` for stragglers. Never kill a window or a bare pid.
5. **Fail before destroying.** `assertInstalled` runs before any stop in switch/restart: a broken
   install must never take down a healthy server.
6. **Agent configs are user state.** `setupOpencode`/`setupPi` keep timestamped `.bak-` copies before
   every write, preserve unknown keys and any existing API key, and replace only the served
   provider's entry plus the selection keys (`model`/`small_model` for opencode, `defaultProvider`/
   `defaultModel` for pi). pi and its packaged pi-bolt build share `~/.pi/agent`, so one write covers
   both.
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
    Basalt Ada has no `args`: its tuning is `models[0].max-context` / `kv` in
    `~/AI/Engines/basalt-ada/basalt_config.json` (32k, kv int8 only — the measured 8 GB tier),
    edited by the same `bun run context` via `context--state`; readiness gates on
    `/v1/models` `status.value === "loaded"`, not on the port answering.

## Machine facts (measured, do not guess)

- RTX 4060 Ti **8188 MiB** (not 12+); docs recommending ≥12 GB models need the engine's RAM offload.
- CachyOS Linux; driver 620.85.02, CUDA UMD 13.5. strata-poly is a **prebuilt** CUDA 13.0 binary
  (sm_75–sm_120) downloaded by setup — the checkout must sit on a release tag
  (`v0.2.20-poly.16`); `main` can be ahead of the latest release and then setup stops and wants to
  compile locally (needs the CUDA Toolkit + sudo, which this box cannot do).
- Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS: 63–76 tok/s generation (avg ~70), TTFT ~70 ms warm, prefill
  ~410 tok/s — measured 2026-12-20 on this host at 128k context (`test-results/`).
- Model shards live in `~/PolyStrata-data/models/qwen4-gsq-IQ3_XXS`; shard 2 (the Q8_0 n-gram table,
  21.76 GB) is **hardlinked** across the family's size folders — copy tools that replace links with
  copies double disk use.
- Do not disable swap: the engine's working set plus mmap'd GGUF file cache exceeds the 31 GiB of
  physical RAM.
- The model is a reasoning model: `reasoning_content` (thoughts) vs `content` (answer).

## Commit style

Conventional commits (`feat:`, `fix:`, `docs:`, `chore:`), imperative mood, one logical change.