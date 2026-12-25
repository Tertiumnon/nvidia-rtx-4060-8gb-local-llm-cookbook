// The one typed source of truth for what this PC can serve: which models exist, where their files live,
// how to start/stop/install them, and what the opencode config must say while one of them is up.
// Every command (switch, download, start/stop/restart, opencode sync) derives from this table.
//
// Measured facts on this machine (CachyOS Linux, RTX 4060 Ti 8188 MiB, 31 GiB RAM + 31 GiB swap,
// driver 620.85.02 / CUDA UMD 13.5):
// - Engine: ready-made strata-poly (CUDA 13.0, sm_75-sm_120) downloaded by setup - the checkout must
//   sit on a release tag (v0.2.20-poly.16); `main` can be ahead of the latest release and then setup
//   stops and wants to compile locally (needs the CUDA Toolkit, sudo).
// - Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS on strata-poly: 63-76 tok/s generation (avg ~70), TTFT ~70 ms
//   warm, prefill ~410 tok/s - measured 2026-12-20 on this host at 128k context (test-results/).
// - Catalog install: setup.py --family qwen4-gsq --model IQ3_XXS (files pinned by size + SHA-256,
//   resumable; a re-run verifies in place and never re-downloads).
// - Shard 2 is the pinned Q8_0 n-gram table (21.76 GB, SHA-256 537fac73...ba0e), shared by every
//   GSQ-RCO size of this model; shard 1 SHA-256 6c9edd5e...e033.
// - The GGUF is mmap'd: its pages are file cache, re-read from the SSD, never written to swap.
//   Do not disable swap: the engine's working set plus file cache exceeds physical RAM.

import { homedir } from "node:os";
import path from "node:path";

export type OpencodeModelSpec = {
  /** The provider key inside opencode.json. Kept as "strata" so existing session history keeps resolving. */
  providerKey: string;
  /** Model id as served by the OpenAI-compatible API (the engine's `model_name` from its config JSON). */
  modelId: string;
  modelName: string;
  toolCall: boolean;
  reasoning: boolean;
  outputTokens: number;
};

/** The pi coding agent's view of a model (~/.pi/agent/models.json + settings.json; the packaged
 *  pi-bolt build shares that agent dir). Provider key stays "strata" like opencode's. */
export type PiModelSpec = {
  providerKey: string;
  modelId: string;
  modelName: string;
  reasoning: boolean;
  outputTokens: number;
};

/** One extra engine flag beyond --max-context/--kv/--kv-block-cache: `value: null` = bare flag. */
export type EngineFlag = { flag: string; value: string | null };

export type ContextChoice = {
  /** Context size in tokens. */
  tokens: number;
  /** `--kv` format for this size; absent = engine default fp16. q8_0 halves the KV VRAM ("slightly different answers"). */
  kv?: string;
  /** `--kv-block-cache`: the attention cache lives in pinned RAM behind a small VRAM ring (Qwen4 on CUDA).
   *  Needed when the rows cannot fit in VRAM: measured on this card class, fp16 growth dies past ~48k rows. */
  blockCache?: boolean;
  /** `--kv-block-stage-above`: 0 = the block cache is used from the start, so the cache never tries to
   *  grow in VRAM - required for agent sessions that reuse prefixes past the 64k cut (measured). */
  stageAbove?: number;
  /** Further engine flags this size needs (staging, draft head, PLE, conversation cache, worker pinning).
   *  `bun run context` sets/removes exactly these in the run config; order is preserved on write. */
  flags?: readonly EngineFlag[];
};

export type LlmServer = {
  /** Short CLI id: `bun run switch <id>`, `bun run update:model:<id>`. */
  id: string;
  label: string;
  port: number;
  /** PolyStrata install root and its `terminal` directory (venv, setup.py, engine, config, run script). */
  polyStrataRoot: string;
  terminalDir: string;
  /** Run config written by PolyStrata setup (engine args, log path, port). */
  configJson: string;
  /** The generated per-model start script (foreground terminal; the tooling starts headless instead). */
  runScript: string;
  /** Arguments for `setup.py` that (re)install this model: idempotent, `--no-start`, catalog size. */
  installArgs: readonly string[];
  /** Context sizes `bun run context` accepts for this model, each with the engine flags it needs. */
  contexts: readonly ContextChoice[];
  /** Context size a fresh install should use; the live value lives in the run config's --max-context. */
  defaultContext: number;
  opencode: OpencodeModelSpec;
  pi: PiModelSpec;
  note?: string;
};

const HOME = homedir();

/** The r/LowEndLocalAI 128k tuning (u/mdscc, 2026-12): staging + draft/PLE + conversation cache.
 *  Two host adaptations from the poster's Ryzen 5 5600 / 40 GiB setup: --threads 8 on this
 *  Ryzen 7 5700X3D (16 logical) and --pin-workers auto instead of the poster's CPU list
 *  1,2,3,4,5,7,8,9. --conversation-cache-disk-dir is required by this engine (it refuses
 *  --conversation-cache-disk-mib without one - measured 2026-12-21). MTP window 8 is the
 *  Qwen4 default, so no --mtp-window flag. */
export const tuned128kFlags: readonly EngineFlag[] = [
  { flag: "--tail-skip", value: "0" },
  // --vram-reserve-mib 1024 + --prompt-batch 1024 (was 384 / 2048): the prompt buffer is a large single
  // VMM map re-taken on every prompt (take_prompt); at 2048 rows it wants ~1580 MiB but the expert cache
  // only leaves ~514 MiB free, so long agent sessions died with "no VRAM for a prompt's buffers (1066 MiB
  // more)" once the prefix grew past ~116k tokens (2026-12-23). 1024 rows halves the buffer (~800 MiB)
  // and a 1024 MiB reserve keeps want + reserve/4 within the steady-state free VRAM.
  { flag: "--vram-reserve-mib", value: "1024" },
  { flag: "--stage-ring", value: "1" },
  { flag: "--stage-next", value: "1" },
  { flag: "--defer-rank", value: "-1" },
  { flag: "--ram-experts-mib", value: "-1" },
  { flag: "--draft-head-q4", value: null },
  { flag: "--ple-direct", value: null },
  { flag: "--stage-ahead", value: "512" },
  { flag: "--stage-mib", value: "256" },
  { flag: "--prompt-batch", value: "1024" },
  { flag: "--conversation-cache-mib", value: "4096" },
  { flag: "--conversation-cache-disk-dir", value: path.join(HOME, "PolyStrata-data", "conversation-cache") },
  { flag: "--conversation-cache-disk-mib", value: "16384" },
  { flag: "--conversation-cache-disk-queue-mib", value: "2048" },
  { flag: "--conversation-cache-slots", value: "8" },
  { flag: "--conversation-cache-min-tokens", value: "1024" },
  { flag: "--threads", value: "8" },
  { flag: "--pin-workers", value: "auto" },
  { flag: "--expert-swaps", value: "17" },
  { flag: "--draft-cache-boost", value: "8" },
];

export const servers: readonly LlmServer[] = [
  {
    id: "qwen4-iq3xxs",
    label: "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (PolyStrata, strata-poly CUDA engine)",
    port: 8080,
    polyStrataRoot: path.join(HOME, "PolyStrata"),
    terminalDir: path.join(HOME, "PolyStrata", "terminal"),
    configJson: path.join(HOME, "PolyStrata", "terminal", "strata-qwen4-gsq-iq3_xxs.json"),
    runScript: path.join(HOME, "PolyStrata", "terminal", "run-qwen4-gsq-iq3_xxs.sh"),
    installArgs: [
      "setup.py",
      "--family",
      "qwen4-gsq",
      "--model",
      "IQ3_XXS",
      "--yes",
      "--no-start",
    ],
    opencode: {
      providerKey: "strata",
      modelId: "qwen4-35b-a3b-gsq-rco-iq3_xxs",
      modelName: "Qwen4-35B-A3B GSQ-RCO IQ3_XXS (PolyStrata, local)",
      toolCall: true,
      reasoning: true,
      outputTokens: 8192,
    },
    pi: {
      providerKey: "strata",
      modelId: "qwen4-35b-a3b-gsq-rco-iq3_xxs",
      modelName: "Qwen4-35B-A3B GSQ-RCO IQ3_XXS (PolyStrata, local)",
      reasoning: true,
      outputTokens: 8192,
    },
    // The GGUF is trained at 262144 context. The KV flags were measured on this GPU class (RTX 4060 Ti
    // 8 GiB): fp16 attention rows (~32.25 KiB each) fail to grow past ~48k tokens; q8_0 halves the rows;
    // --kv-block-cache moves the whole cache to pinned RAM (PolyStrata's documented 4060-8GB pattern) -
    // but in staged mode (default) a follow-up request still tries to grow the VRAM cache past the 64k
    // cut and dies. stage-above 0 = "the block cache is used from the start": the cache never grows in
    // VRAM, so the error cannot recur (docs/models/qwen4.md).
    // 128k is retuned after r/LowEndLocalAI (u/mdscc, 2026-12): a 4060 8 GiB daily driver on the
    // Chiseled-RCO 4.0bpw build (85.86 tok/s avg over 281 requests, 851 tok/s prefill, 97% prompt-cache
    // reuse) with --kv nvfp4 (5.8 KB/token, half of q8_0) and the staging/draft/PLE/conversation-cache
    // flags in tuned128kFlags. No --kv-block-cache: nvfp4 rows fit plain at 128k.
    contexts: [
      { tokens: 32768 },
      { tokens: 65536, kv: "q8_0" },
      { tokens: 131072, kv: "nvfp4", flags: tuned128kFlags },
    ],
    defaultContext: 131072,
    note: "reasoning model: thoughts arrive in reasoning_content, the answer in content; shard 1 15.54 GB SHA-256 6c9edd5e...e033, n-gram table 21.76 GB SHA-256 537fac73...ba0e",
  },
  {
    // WarCollarIndustries/Qwen4-35B-A3B-Chiseled-RCO-Imatrix-GGUF, single-file 4.0bpw
    // (40,533,209,280 bytes, SHA-256 0a3c4e78...dde0148c81 - the Hub LFS oid): Q8_0 n-gram table,
    // embedded MTP head, 3.69 bpw routed experts. Not a PolyStrata catalog family (no
    // strata-poly-chiseled prebuilt in v0.2.20-poly.16), so installArgs goes through
    // setup.py --custom-gguf, which matches the qwen4exp header to --family qwen4 and
    // writes strata-qwen4-qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed.json + the
    // qwen4-qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed pack (tokenizer + expert profile).
    // The served file is the downloaded one with its GGUF header trimmed
    // (.run/trim-gguf-dims.py): the converter pads every tensor to 4 dims and strata-poly's
    // loader requires exact shape.size(), so the raw file dies with "bad block_count or
    // embedding_length". The trimmed copy lives in qwen4-chiseled-rco-imatrix-4.0bpw-trimmed/;
    // the pristine download stays in qwen4-chiseled-rco-imatrix-4.0bpw/.
    // Re-running installArgs verifies the trimmed file in place and rewrites the run config,
    // resetting the tuned128kFlags - re-run `bun run context 128k qwen4-chiseled-4.0bpw` after.
    id: "qwen4-chiseled-4.0bpw",
    label: "Qwen4-35B-A3B-Chiseled-RCO-Imatrix-4.0bpw (PolyStrata --custom-gguf, strata-poly CUDA engine)",
    port: 8080,
    polyStrataRoot: path.join(HOME, "PolyStrata"),
    terminalDir: path.join(HOME, "PolyStrata", "terminal"),
    configJson: path.join(HOME, "PolyStrata", "terminal", "strata-qwen4-qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed.json"),
    runScript: path.join(HOME, "PolyStrata", "terminal", "run-qwen4-qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed.sh"),
    installArgs: [
      "setup.py",
      "--custom-gguf",
      path.join(HOME, "PolyStrata-data", "models", "qwen4-chiseled-rco-imatrix-4.0bpw-trimmed", "Qwen4-35B-A3B-Chiseled-RCO-Imatrix-4.0bpw-trimmed.gguf"),
      "--yes",
      "--no-start",
      "--context",
      "131072",
      "--kv",
      "nvfp4",
      "--vision",
      "no",
    ],
    opencode: {
      providerKey: "strata",
      modelId: "qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed",
      modelName: "Qwen4-35B-A3B Chiseled RCO Imatrix 4.0bpw (PolyStrata, local)",
      toolCall: true,
      reasoning: true,
      outputTokens: 8192,
    },
    pi: {
      providerKey: "strata",
      modelId: "qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed",
      modelName: "Qwen4-35B-A3B Chiseled RCO Imatrix 4.0bpw (PolyStrata, local)",
      reasoning: true,
      outputTokens: 8192,
    },
    // Only 128k is offered: that is the size the poster's tuning was measured at, and
    // smaller contexts for this quant are unverified on this card.
    contexts: [{ tokens: 131072, kv: "nvfp4", flags: tuned128kFlags }],
    defaultContext: 131072,
    note: "reasoning model: thoughts arrive in reasoning_content, the answer in content; single-file GGUF includes the Q8_0 n-gram table and MTP head (no shard 2); Chiseled is an ablated/efficiency fine-tune - its refusal behaviour differs from the GSQ-RCO builds",
  },
];

const knownIds = (): string => servers.map((server) => server.id).join(", ");

/** The canonical "no id given" error - shared by resolveServer and the commands that list first. */
export const whichModelHint = (): string => `which model? pass one of: ${knownIds()}`;

/** Resolve a registry entry by id, or the only entry when there is exactly one and no id was given. */
export const resolveServer = (id: string | undefined): LlmServer => {
  if (id !== undefined) {
    const found = servers.find((server) => server.id === id);
    if (found === undefined) {
      throw new Error(`unknown model "${id}" - known ids: ${knownIds()}`);
    }
    return found;
  }
  if (servers.length === 1) return servers[0];
  throw new Error(whichModelHint());
};
