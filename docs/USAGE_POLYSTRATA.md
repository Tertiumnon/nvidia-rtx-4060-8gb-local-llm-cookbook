# PolyStrata — Start / Stop / Restart Guide

Local install of **PolyStrata** (simplexai-labs) serving **Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS** on this
machine (CachyOS Linux, RTX 4060 Ti 8 GB, 32 GB RAM). The model runs on the `strata-poly` CUDA
engine (prebuilt binary, CUDA 13.0, sm_75–sm_120) with CPU-expert offload and MTP speculative
decoding. The checkout sits on release tag `v0.2.20-poly.16` — `main` can be ahead of the latest
release and then `setup.sh` stops and wants to compile locally (needs the CUDA Toolkit + sudo).

## Layout

| Path | What it is |
|---|---|
| `~/PolyStrata` | Code, engine (`terminal/engine-poly/strata-poly`), Python venv (`terminal/.venv`), bootstrap `setup.sh` |
| `~/PolyStrata/terminal` | Run from here: `run-qwen4-*.sh`, model config JSON, `setup.py` |
| `~/PolyStrata-data/models/qwen4-gsq-IQ3_XXS` | The model: shard 1 (15.5 GB) + shard 2 / n-gram table (21.8 GB) |
| `~/PolyStrata-data/packs/qwen4-gsq-iq3_xxs` | Tokenizer + expert profile |
| `terminal/strata-qwen4-gsq-iq3_xxs.json` | Run config: 32K context, engine args, log path |

## Start

**Option A — the generated script (foreground terminal):**

```bash
~/PolyStrata/terminal/run-qwen4-gsq-iq3_xxs.sh
```

Leave the terminal open — closing it (or Ctrl-C) stops the model. To run it headless instead, use
the cookbook: `bun run server:start` (detached, logs to `.run/server-qwen4-iq3xxs.log`).

**Option B — command line:**

```bash
cd ~/PolyStrata/terminal
.venv/bin/python serve/server.py --engine strata --config strata-qwen4-gsq-iq3_xxs.json --port 8080
```

Wait for this line (typically 30–60 s; **1–3 min after a cold boot** while weights load and
the engine fills its GPU expert cache — the PC may feel slow during that window, this is normal):

```
ready: http://127.0.0.1:8080/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, context 32768 tokens)
```

## Use

- Browser chat / monitor: <http://127.0.0.1:8080/>
- OpenAI-compatible API: `http://127.0.0.1:8080/v1/chat/completions` (any API key, any model name)

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],\"max_tokens\":512}"
```

- Anthropic-compatible API: `http://127.0.0.1:8080/v1/messages`

**It is a reasoning model:** the chain of thought arrives in `reasoning_content`, the answer in
`content`. If `content` looks empty, check `reasoning_content` — or cap thinking with
`"reasoning_effort": "low"` / a `reasoning_budget_tokens` value.

Expected performance on this machine (measured 2026-12-20, 128k context): **63–76 tok/s**
generation (avg ~70), TTFT ~70 ms warm, ~410 tok/s prefill. Records in `test-results/`.

## Stop

**Option A:** close the terminal the model was started from (or Ctrl-C in it).

**Option B — command line:**

```bash
pkill -f 'engine-poly/strata-poly'   # the engine
pkill -f 'serve/server.py'           # the python wrapper
```

Or kill just the port listener:

```bash
ss -tlnp 'sport = :8080'   # shows pid=NNN
kill <pid>
```

Note: the engine is a child of the python wrapper but sets its own process group, so killing by
process group is not enough — kill both, or let the cookbook do it: `bun run server:stop` walks the
tree via `/proc` (SIGTERM first, SIGKILL for stragglers).

## Restart

Stop (above), then Start (above). A restart right after a stop is usually **faster** than a cold
start, because the GGUF weights are still in the OS file cache.

Sanity check after restart:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: OK\"}],\"max_tokens\":2000,\"reasoning_effort\":\"low\"}"
```

Expect `"content": "OK"` at the tok/s recorded in `test-results/`.

## Notes & troubleshooting

- **Port 8080 already in use:** another instance is running, or something else took the port.
  `ss -tlnp | grep 8080` shows who; kill it (see Stop) or start with `--port 8081`.
- **Memory / swap:** normal. The 37 GB of GGUF is mmap'd file cache (re-read from the SSD, never
  written to swap). Keep swap enabled — the engine's working set plus file cache exceeds the 31 GiB
  of physical RAM, so disabling it would cause OOM crashes. Watch `free -h`: fine as long as
  `available` stays ≳ 2–3 GB and tok/s stays in the expected range.
- **Disk space:** `/home` has ~448 GB free. Shard 2 (the n-gram table) is hardlinked across the
  family's size folders — deleting a *directory entry* in another folder is safe, but never run
  "deduplicate" or copy-on-write tools that break hardlinks without noticing.
- **Vision is off** (no mmproj in the model folder). To enable, re-run setup with `--vision yes`
  (`~/PolyStrata/setup.sh --family qwen4-gsq --model IQ3_XXS --vision yes --yes`; check
  `setup.py --help` for the exact flag on this tag) then restart.
- **Updating PolyStrata:** `cd ~/PolyStrata && git pull && ./setup.sh`. Stay on a release tag (see
  above). The model files are verified in place (checksums + sizes), so updates never re-download
  the 37 GB.
- **Re-install / another machine:** IQ3_XXS is a catalog size — `./setup.sh --family qwen4-gsq
  --model IQ3_XXS --yes` (or `bun run update:model:qwen4-iq3xxs`), resumable and checksum-verified.
  Pinned SHA-256s: shard 1 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033`,
  shard 2 / n-gram table `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` (the
  table is the same `Qwen4-35B-A3B-ngram-Q8_0.gguf` pinned across the whole family).
