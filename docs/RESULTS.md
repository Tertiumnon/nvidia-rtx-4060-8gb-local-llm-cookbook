# Results

Measured on this host (CachyOS, RTX 4060 Ti 8188 MiB, Ryzen 7 5700X3D, 31 GiB RAM + 31 GiB swap,
PolyStrata `v0.2.20-poly.16`, strata-poly CUDA engine), from `test-results/` (speed runs:
`test-results/<model>/*.json`, quality runs: `test-results/quality/*.json`, index: `test-results/runs.jsonl`).

Method: `bun run test:model:speed` — 3 measured runs of 256 tokens (temp 0.7) plus a warm-up;
TTFT is first reasoning/content token, decode = completion tokens after TTFT, prefill is a
~1,000-token UUID-prefixed probe (defeats the prompt cache). `bun run test:model:quality` —
6 deterministic tasks (arithmetic, JSON, code executed locally in `bun`), effort low, temp 0.

## Speed (mean of runs)

| Model | Runs | TTFT ms | Decode tok/s | Overall tok/s | Prefill tok/s |
|---|---:|---:|---:|---:|---:|
| `qwen4-35b-a3b-gsq-rco-iq3_xxs` (128k, nvfp4 tuning) | 2 | 74 | 74.8 | 73.2 | 417.5 |
| `qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed` (128k, nvfp4 tuning) | 3 | 76 | 73.6 | 72.0 | 119.4 |
| `qwen4-35b-a3b-gsq-rco-q3_k` (pre-tuning baseline) | 5 | 294 | 51.0 | 48.2 | 174.8 |

Decode range: IQ3_XXS 70.5–79.0, Chiseled 69.8–78.0, Q3_K 44.6–55.1 tok/s.

## Quality

| Model | Runs | Pass / fail / error |
|---|---:|---:|
| `qwen4-35b-a3b-gsq-rco-q3_k` | 4 | 22 / 2 / 0 |
| `qwen4-35b-a3b-gsq-rco-iq3_xxs` | 2 | 12 / 0 / 0 |
| `qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed` | 1 | 6 / 0 / 0 |

Per task (7 runs total): `multiply`, `apples`, `primes`, `invoice-json` 7/7; `sort-unique`, `fib` 6/7
(the two Q3_K failures were a cold-start run — one task took 42.7 s; all later runs pass).

## Takeaways

- IQ3_XXS and Chiseled 4.0bpw are statistically indistinguishable on decode/TTFT at 128k
  (~74 vs ~74 tok/s, TTFT ~75 ms warm). Chiseled's advantage is disk/RAM footprint and its
  ablated behaviour, not raw speed on this card.
- The ~1k-token prefill probe reads 3.5× higher on IQ3_XXS (417) than Chiseled (119). The probe
  is short and warm-up-sensitive; long-prompt prefill (48k+ tokens) is unmeasured here — do not
  extrapolate the poster's 851 tok/s claim from it.
- Q3_K (2026-12-19, before the 128k nvfp4/staging tuning) is ~30% slower to generate and
  ~4× slower to first token. Retest after re-tuning before drawing conclusions about the quant.

## Caveats

- One Q3_K speed run (2026-12-19T10:49) recorded decode 256,000 tok/s with TTFT 12,215 ms —
  a first-token measurement artifact, excluded from the table above.
- Sample sizes are small (2–5 clean speed runs per model); treat differences under ~5 tok/s as noise.
- Q3_K runs predate the current tuning, so that row is a baseline, not an apples-to-apples comparison.
- Results are local only (`127.0.0.1:8080`); re-run after any PolyStrata/model update.
