# Troubleshooting: PolyStrata `no VRAM for a prompt's buffers` on an 8 GB RTX 4060

Status: **fixed 2026-12-23** (see §6.2/§6.3 below, applied as `tuned128kFlags` in the registry:
`--prompt-batch 1024` + `--vram-reserve-mib 1024`). The analysis below was made on the earlier
q8_0 + block-cache tuning (`--prompt-batch` 1024 → 586 MiB buffer); with the later nvfp4 tuning
(`--prompt-batch` 2048) the same failure recurred at ~116k tokens with `(1066 MiB more)`. The
engine process is up and answering with the new flags; a session still needs to cross 116k tokens
in real use to prove the recurrence is gone.

---

## 1. Symptom

The server log (`terminal/strata-qwen4-gsq-iq3_xxs.log`) shows, mid-conversation:

```
strata serve: prompt 72300 tokens = 72284 reused + 16 read in 328 ms (48.8 tok/s), 143 generated in 2737 ms (52.3 tok/s), drafts accepted 106 of 114
[strata] 2026-12-20 10:55:52 native ERR no VRAM for a prompt's buffers (586 MiB more)
[strata] 2026-12-20 10:55:55 native ERR no VRAM for a prompt's buffers (586 MiB more)
strata serve: prompt 72503 tokens = 0 reused + 65536 read in 477881 ms (137.1 tok/s), 0 generated in 0 ms (0.0 tok/s)
```

Three things are wrong at once:

1. Two consecutive requests die with `native ERR no VRAM for a prompt's buffers (586 MiB more)`.
2. The *next* request reports **`0 reused`** — the whole prefix cache was wiped between turns.
3. That request then cold-reads **65536 tokens in 477 s** and yields with **`0 generated`**, leaving the
   conversation stalled mid-prefill and the engine holding a partial prefill (high CPU, VRAM pinned).

The `native ERR` prefix is added by the Python server: `terminal/serve/server.py` `_pump()` (~lines
2184–2206) prefixes protocol lines starting with `ERR ` with `[strata] <timestamp> native `. The line is
**not** one of `FATAL_PREFIXES` (`server.py:202`), so the engine process stays alive and only the request
fails — but the failure handler still resets the engine (see §5).

---

## 2. Environment (the failing run)

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Ti (AD104), **8188 MiB total** |
| Driver / CUDA | 620.85.02 / CUDA UMD 13.5, Linux |
| Repo | `/home/vb/PolyStrata` (shallow, single commit, HEAD `bb3381b`; AGENTS.md: version 0.2.20, engine 0.1.66) |
| Engine binary | `/home/vb/PolyStrata/terminal/engine-poly/strata-poly` |
| Server | `terminal/serve/server.py`, pid 119657; engine pid 119698 |
| Config | `/home/vb/PolyStrata/terminal/strata-qwen4-gsq-iq3_xxs.json` |
| Model | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (arch `qwen4exp`), 2 GGUF shards |
| Live args | `--serve --model … --expert-profile … --max-context 131072 --kv q8_0 --kv-block-cache --kv-block-stage-above 0` |

Model dimensions (read from the GGUF with an ad-hoc `struct` parser; array element counts are **u64**):

- `n_layer 41`, `n_embd 2048`, `n_expert 256`, `n_used 8` (`expert_used_count`),
  `n_ff_exp 512`, `n_ff_shexp 512`, `context_length 1048576` (run capped to 131072), vocab 248320.
- `hyper_connection.count = 4` → `streams() = 4` (`qwen4.hpp:202` returns `hc_`).
- `full_attention_interval = 4` (every 4th layer non-recurrent), `head_count 16`, `head_count_kv 2`,
  `key_length = value_length = 256`, plus an indexer (`head_count 4`, `key_length 128`, `top_k 2048`).

VRAM consumers at the time of the failure (`nvidia-smi`):

```
119698 (strata-poly engine)  5484 MiB
126410 (desktop client)       210 MiB
166578 (desktop client)       164 MiB
```

Steady state logged by the engine before the failures:

```
strata-poly: the expert cache 2449 -> 2540 experts (2.65 GiB) for the VRAM free now, 686 MiB left
```

---

## 3. Where the error comes from (code path)

- Throw site: `engine/src/poly/engine.cpp:2434` / `:2437` (`vmm_map`), message built as
  `"no VRAM for " + what + " (" + MiB + " MiB more)"`; underlying alloc is `dmalloc` (`engine.cpp:1678`).
- The `what` string `"a prompt's buffers"` is passed by **`Engine::take_prompt()`**
  (`engine.cpp:7026`), specifically `vmm_map(prompt_map_, want_bytes, SIZE_MAX, "a prompt's buffers")`
  at `engine.cpp:7076`.
- `586 MiB` = `want_bytes − prompt_map_.mapped`. Because the buffer had been *lent* between prompts
  (`prompt_lent_ = true`, `mapped = 0`), **586 MiB is the entire prompt buffer** for this read — i.e.
  `layout_prompt_buffers(want_rows)` with `want_rows = rows_ = 1024`.

Relevant sizing facts for this run:

- `rows_ = min(opt_.prompt_batch, opt_.max_context) = 1024` (`engine.cpp:10105`). The auto-bump to 2048
  (`engine.cpp:9259–9262`) requires `total_b >= 20 GiB`; this card reports 8188 MiB, so **it does not fire**.
- `prompt_lends_ = vmm_ && !split_ && max(window, most_step) < kStageRows` — **true on NVIDIA**, so the
  prompt/work/stage/carry buffers are lent to the expert cache between prompts and re-mapped by
  `take_prompt()`.
- `pool_on_ = opt_.vram_pool && vmm_ && opt_.kv_grow` — **false** (no `--vram-pool`), so the failing path is
  the direct `cudaMemGetInfo` + `reserve_mib_/4` "quarter" branch.
- `quarter = reserve_mib_/4 = 592/4 = 148 MiB` (the startup audit logged `effective reserve 592 MiB`).
- `read_rows_ = 65536` (`most = kReadBytes/(streams()*n_embd_*4) = 2048 MiB / (4·2048·4) = 65536`, capped by
  `max_context`), `kReadBytes = 2048 MiB` (`runtime.hpp:40`).

---

## 4. Root cause

`take_prompt()` reclaims the prompt buffer like this (`engine.cpp:7049–7077`):

```cpp
free_b = cudaMemGetInfo(...);                       // measured ONCE
quarter = reserve_mib_/4;                            // 148 MiB
if (exp_ && free_b < want + quarter) {
    need = want + quarter - free_b;
    shrink_cache(need);                              // give VRAM back from the expert cache
    prompt_cut_ += had - arena_.mapped;
}
vmm_map(prompt_map_, want_bytes, ...);               // cuMemCreate(586 MiB) — throws if it still can't
```

It fails when `cuMemCreate(586 MiB)` cannot be satisfied. Three factors combine on an 8 GB card:

1. **The prompt buffer is a large single allocation (586 MiB).** At `prompt_batch = 1024` it is
   `rr = rows_·n_used_ = 8192` rows of gate/up/down matrices plus the batch scratch. (A naive static
   estimate of the `sizes[10]` layout comes out lower — ~280–350 MiB — so runtime dimensions such as
   `d_inner_`, `bf16_max_`/`wf_`, or `card_rows()` are inflating it; the error text is ground truth.)

2. **The steady-state margin is already negative.** The engine settles at **~686 MiB free** (log above),
   but `take_prompt` needs `586 + 148 = 734 MiB` *before* any shrink — already ~48 MiB over the line on
   every prompt. It only survives because `shrink_cache()` makes up the difference.

3. **`free_b` is measured once and never re-checked after `shrink_cache()`.** The code trusts the shrink
   freed `need`. If the expert cache cannot actually give back `need` — because it had already been drawn
   down, or the released VMM pieces are not immediately reusable — `cuMemCreate` throws with **no retry and
   no rollback**. The shrink that *did* happen stays applied (`prompt_cut_` bumped, cache smaller) with the
   buffer still unmapped, leaving the engine in a half-reclaimed state.

Why the cache couldn't always cover `need` on *this* request:

- **Desktop clients hold ~374 MiB** (pids 126410 + 166578), shrinking real headroom below the logged
  686 MiB.
- **The expert cache had stopped regrowing.** There are **no `expert cache X -> Y` log lines after the
  `30440` request** — through ~20 more requests, including the long reads `66140 = … + 21084 read` and
  `44561 = … + 13841 read`. Long reads draw the cache down (staging buffers, KV growth), and
  `lend_prompt()`'s regrow is capped by `reclaimable_cache_headroom()`, which is ~0 when VRAM is full. By
  the `72503` request the cache could not always cover the `need` the shrink asked for.

`STRATA_FREEZE_EXPERTS` / `--gpu-experts` are **not** set (verified via `/proc/119698/environ` and
cmdline), so `shrink_cache()` was active — the failure is the cache being unable to give back *enough*,
not being frozen. (`shrink_cache()` early-returns only on `freeze_experts_`, `engine.cpp:4449+`.)

The two ERRs 3 s apart, then success, is consistent with **transient VRAM contention** (desktop clients
spiking) crossing the 734 MiB line twice, then clearing on the third try.

---

## 5. Why one failed request costs a 477-second re-read

Each `ERR` makes the server treat the request as failed and **reset the engine, wiping the
prefix/block cache**. Evidence: the third attempt reports `0 reused` for a prompt whose previous turn
reused 72284 tokens. The conversation then cold-reads 65536 tokens (477 s) and yields at the prefill-slice
limit (`most = 65536`) with `0 generated`, stalling mid-prefill.

Relevant server plumbing:

- `_pump()` prefixes `ERR ` lines (`server.py` ~2184–2206); `FATAL_PREFIXES` (`server.py:202`) would instead
  set `silent_note` and end the pump — this error is *not* fatal, the engine lives.
- `_swallow_trailing_done()` (`server.py:5456`): "A request that ends on `ERR ...` is over."
- VRAM-aware restart exists for *engine death* (`retry_vram_args`, `server.py:1855`, `2008–2018`: "a card ran
  out of memory … one more start with no drafter"), but **not** for a live engine that only prints a native
  `ERR` — that path just fails the request and resets.

---

## 6. Workarounds (no code change)

Ordered by leverage:

1. **Free the desktop VRAM.** Close/park the other GPU clients (210 MiB + 164 MiB here). ~374 MiB more
   headroom is most of the 48 MiB over-line plus margin — this alone likely stops recurrence.
2. **Shrink the prompt buffer: `--prompt-batch 512`.** Halves `rows_`, dropping the buffer from 586 MiB to
   ~293 MiB and the `take_prompt` requirement to ~441 MiB — comfortably under the ~686 MiB steady state.
   Cost: somewhat slower prefill (smaller MMQ tiles).
3. **Give the cache a floor / keep headroom:**
   - `--gpu-experts N` (freezes the cache via `expert_cap_ >= 0` and maps prompt buffers up front — trades
     some decode speed for stability), or
   - raise `--vram-reserve-mib` so the engine keeps more idle headroom.
4. **Reduce `--max-context`.** 131072 is far beyond what an 8 GB card needs here; dropping toward 32768
   reduces KV/staging pressure (it does not directly shrink the prompt buffer, but eases overall VRAM).
5. **Restart the engine** to clear a stalled partial prefill and rebuild the prefix cache.

Optional, for stability over speed on a shared card: `--vram-pool` claims VRAM once at load
(`vpool_claim()`, `engine.cpp:1915`) so nothing is released to the card between prompts — but on an 8 GB
card already shared with desktop apps the pool must be sized carefully (see `docs/AMD_HIP.md`'s RTX 4070
Laptop note about the pool over-claiming).

---

## 7. Code-level fix (proposed, not applied)

`take_prompt()` should not leave the engine half-reclaimed on failure. Concretely, in
`engine/src/poly/engine.cpp` around lines 7049–7077:

1. **Re-measure `cudaMemGetInfo` after `shrink_cache()`** and, if still short, retry the shrink or throw a
   clearer error that names the cache state (experts held, `arena_.mapped`, `prompt_cut_`).
2. **Roll the cache shrink back if `vmm_map` throws** — `grow_cache()` by the amount that was cut — so a
   single failed prompt does not cascade into a wiped prefix cache and a 477 s cold re-read.
3. Optionally surface the shortfall in the message (e.g. how many MiB the expert cache could actually give
   back vs. `need`), since the current `(586 MiB more)` only reports the unmapped remainder.

---

## 8. Quick reference: key symbols and locations

| What | Where |
| --- | --- |
| Error string construction | `engine/src/poly/engine.cpp:2434/2437` (`vmm_map`), `dmalloc` `:1678` |
| `"a prompt's buffers"` call site | `engine/src/poly/engine.cpp:7076` in `take_prompt()` (`:7026`) |
| Prompt-buffer layout / sizing | `layout_prompt_buffers()` `engine.cpp:~6940–7026`; `sizes[10]` `:10370–10430` |
| Cache shrink (no-op if frozen) | `shrink_cache()` `engine.cpp:4449+`; `freeze_experts_` guard |
| Cache regrow between prompts | `lend_prompt()` `engine.cpp:7095`; `reclaimable_cache_headroom()` `:7006` |
| `prompt_batch` default / bump | `engine.hpp:134` (1024); bump `engine.cpp:9259–9262` (needs ≥20 GiB) |
| `rows_`, `read_rows_`, `most` | `engine.cpp:10105–10107`; `kReadBytes` `runtime.hpp:40` |
| VMM map/unmap + pool | `vmm_map` `:2380`, `vmm_unmap` `:2655`, `vpool_claim` `:1915`, `pool_on_` `:9305` |
| Server ERR prefixing / fatal set | `terminal/serve/server.py` `_pump()` ~2184–2206; `FATAL_PREFIXES` `:202` |
| VRAM-aware restart (engine death only) | `server.py:1855`, `2008–2018` (`retry_vram_args`) |
| Known sibling failures (8 GB cards) | `docs/AMD_HIP.md:517` ("no VRAM for the attention cache"), `:558` ("no VRAM for the prompt products' work memory") |