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
  note?: string;
};

const HOME = homedir();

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
    // The GGUF is trained at 262144 context. The KV flags were measured on this GPU class (RTX 4060 Ti
    // 8 GiB): fp16 attention rows (~32.25 KiB each) fail to grow past ~48k tokens; q8_0 halves the rows;
    // --kv-block-cache moves the whole cache to pinned RAM (PolyStrata's documented 4060-8GB pattern) -
    // but in staged mode (default) a follow-up request still tries to grow the VRAM cache past the 64k
    // cut and dies. stage-above 0 = "the block cache is used from the start": the cache never grows in
    // VRAM, so the error cannot recur (docs/models/qwen4.md).
    contexts: [
      { tokens: 32768 },
      { tokens: 65536, kv: "q8_0" },
      { tokens: 131072, kv: "q8_0", blockCache: true, stageAbove: 0 },
    ],
    defaultContext: 131072,
    note: "reasoning model: thoughts arrive in reasoning_content, the answer in content; shard 1 15.54 GB SHA-256 6c9edd5e...e033, n-gram table 21.76 GB SHA-256 537fac73...ba0e",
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
