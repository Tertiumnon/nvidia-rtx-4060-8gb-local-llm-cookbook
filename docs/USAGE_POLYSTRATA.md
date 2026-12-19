# PolyStrata — Start / Stop / Restart Guide

Local install of **PolyStrata** (simplexai-labs) serving **Qwen4-35B-A3B-GSQ-RCO-Q3_K** on this machine
(RTX 4060 Ti 8 GB, 32 GB RAM, Windows). The model runs on the `strata-poly` CUDA engine with
CPU-expert offload and MTP speculative decoding.

## Layout

| Path | What it is |
|---|---|
| `D:\Portable\PolyStrata` | Code, engine (`terminal\engine-poly\strata-poly.exe`), Python venv (`terminal\.venv`) |
| `D:\Portable\PolyStrata\terminal` | Run from here: `START-HERE.bat`, `run-qwen4-*.bat`, model config JSON |
| `D:\Portable\AI_models\qwen4-gsq-q3_k` | The model: shard 1 (16.6 GB) + shard 2 / n-gram table (21.8 GB) + `mmproj-BF16.gguf` |
| `D:\Portable\PolyStrata-data\models` | **Junction → `D:\Portable\AI_models`** (future downloads land in AI_models automatically) |
| `D:\Portable\PolyStrata-data\packs\qwen4-qwen4-35b-a3b-gsq-rco-q3_k` | Tokenizer + expert profile |
| `terminal\strata-qwen4-qwen4-35b-a3b-gsq-rco-q3_k.json` | Run config: 32K context, engine args, log path |

## Start

**Option A — double-click (easiest):**

```
D:\Portable\PolyStrata\START-HERE.bat
```

It finds Python, reuses the existing venv, and starts the model directly (no menu if a config exists).
Or use the model-specific script, which skips all menus:

```
D:\Portable\PolyStrata\terminal\run-qwen4-qwen4-35b-a3b-gsq-rco-q3_k.bat
```

**Option B — command line:**

```bat
cd /d D:\Portable\PolyStrata\terminal
.venv\Scripts\python.exe serve\server.py --engine strata --config strata-qwen4-qwen4-35b-a3b-gsq-rco-q3_k.json --port 8080
```

Wait for this line (typically 30–60 s; **1–3 min after a cold boot** while weights load and
the engine fills its GPU expert cache — the PC may feel slow during that window, this is normal):

```
ready: http://127.0.0.1:8080/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, context 32768 tokens)
```

Leave the console window open — closing it stops the model.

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

Expected performance on this machine: **~25–37 tok/s** generation, ~19 tok/s prompt processing
(speculative decoding on, ~76% draft acceptance).

## Stop

**Option A:** close the console window the model was started from.

**Option B — command line / script:**

```bat
taskkill /F /IM strata-poly.exe
```

If the Python wrapper (`serve\server.py`) is still around, kill it too — find it by listening port:

```bat
for /f "tokens=5" %p in ('netstat -ano ^| findstr :8080 ^| findstr LISTENING') do taskkill /F /PID %p
```

PowerShell one-liner for both:

```powershell
taskkill /F /IM strata-poly.exe; Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
```

## Restart

Stop (above), then Start (above). A restart right after a stop is usually **faster** than a cold
start, because the GGUF weights are still in the OS file cache.

Sanity check after restart:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: OK\"}],\"max_tokens\":2000,\"reasoning_effort\":\"low\"}"
```

Expect `"content": "OK"` at ~30+ tok/s.

## Notes & troubleshooting

- **Port 8080 already in use:** another instance is running, or something else took the port.
  Kill the listener (see Stop) or start with `--port 8081`.
- **Memory / pagefile:** normal. The 38 GB of GGUF is mmap'd file cache (re-read from the D: SSD,
  never written to the pagefile). Keep the system pagefile enabled — commit charge (~33 GiB)
  already exceeds physical RAM, so disabling it would cause OOM crashes. Watch Task Manager →
  Performance → Memory: fine as long as "Committed" stays ≲ 34–35 GB and tok/s stays in the 30s.
- **Disk space:** D: has ~46 GB free. Shard 2 and the mmproj are hardlinks — deleting either
  *directory entry* in another folder is safe, but never "deduplicate" or copy-on-write tools
  that break hardlinks without noticing.
- **Vision is off** (saved disk during install). The `mmproj-BF16.gguf` is already in the model
  folder; to enable: `terminal\.venv\Scripts\python.exe setup.py --custom-gguf
  D:\Portable\AI_models\qwen4-gsq-q3_k --vision yes --yes` then restart.
- **Updating PolyStrata:** `D:\Portable\PolyStrata\UPDATE.bat` (git pull + re-setup). The model
  files are used in place (`--custom-gguf`), so updates never re-download the 38 GB.
- **Re-install / another machine:** the shard-2 n-gram table is the pinned
  `Qwen4-35B-A3B-ngram-Q8_0.gguf` (HF, SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`),
  hardlinkable across sizes; shard 1 SHA-256 `9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5`.
  Q3_K is not a catalog size — it installs via `--custom-gguf <folder>` (family/model self-resolve).