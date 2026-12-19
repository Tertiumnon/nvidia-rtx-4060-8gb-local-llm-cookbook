// The one typed source of truth for what this PC can serve: which models exist, where their files live,
// how to start/stop/install them, and what the opencode config must say while one of them is up.
// Every command (switch, download, start/stop/restart, opencode sync) derives from this table.
//
// Measured facts on this machine (RTX 4060 Ti 8188 MiB, 32 GB RAM, driver 610.88 / CUDA 13):
// - Qwen4-35B-A3B-GSQ-RCO-Q3_K on strata-poly: 25-37 tok/s generation, ~19 tok/s prompt processing,
//   MTP speculative decoding ~76% acceptance; VRAM ~5.6/8.2 GiB, engine RAM ~7.5 GiB working set.
// - The install is a `--custom-gguf` one: Q3_K is not a PolyStrata catalog size (catalog pins IQ2_S,
//   Q2_K_XL, IQ3_XXS, IQ3_S), so setup.py verifies the files in place and never re-downloads them.
// - Shard 2 (the 21.76 GiB PLE/n-gram table) and mmproj-BF16.gguf are HARDLINKS: deleting a directory
//   entry elsewhere is safe, but never run dedup/move tools that silently replace links with copies.
// - `D:\Portable\PolyStrata-data\models` is a junction to `D:\Portable\AI_models`: models added later
//   through PolyStrata setup land in AI_models automatically.
// - The engine keeps 7 GiB of RAM free for the system (STRATA_RAM_KEEP_GIB) and 640 MiB of VRAM
//   (--vram-reserve-mib) so WDDM does not page GPU memory to RAM. Do not disable the Windows pagefile:
//   commit charge (~33 GiB) already exceeds physical RAM.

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
   *  Needed when the rows cannot fit in VRAM: measured on this card, fp16 growth dies past ~48k rows. */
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
  /** The generated per-model start script (visible console window; the tooling starts headless instead). */
  runBat: string;
  /** Arguments for `setup.py` that (re)install this model: idempotent, `--no-start`, catalog or --custom-gguf. */
  installArgs: readonly string[];
  /** Context sizes `bun run context` accepts for this model, each with the engine flags it needs. */
  contexts: readonly ContextChoice[];
  /** Context size a fresh install should use; the live value lives in the run config's --max-context. */
  defaultContext: number;
  opencode: OpencodeModelSpec;
  note?: string;
};

export const servers: readonly LlmServer[] = [
  {
    id: "qwen4-q3k",
    label: "Qwen4-35B-A3B-GSQ-RCO-Q3_K (PolyStrata, strata-poly CUDA engine)",
    port: 8080,
    polyStrataRoot: "D:\\Portable\\PolyStrata",
    terminalDir: "D:\\Portable\\PolyStrata\\terminal",
    configJson: "D:\\Portable\\PolyStrata\\terminal\\strata-qwen4-qwen4-35b-a3b-gsq-rco-q3_k.json",
    runBat: "D:\\Portable\\PolyStrata\\terminal\\run-qwen4-qwen4-35b-a3b-gsq-rco-q3_k.bat",
    installArgs: [
      "setup.py",
      "--custom-gguf",
      "D:\\Portable\\AI_models\\qwen4-gsq-q3_k",
      "--vision",
      "no",
      "--yes",
      "--no-start",
    ],
    opencode: {
      providerKey: "strata",
      modelId: "qwen4-35b-a3b-gsq-rco-q3_k",
      modelName: "Qwen4-35B-A3B GSQ-RCO Q3_K (PolyStrata, local)",
      toolCall: true,
      reasoning: true,
      outputTokens: 8192,
    },
    // The GGUF is trained at 262144 context. Measured on this 8 GiB card (2026-12-19): fp16 attention rows
    // (~32.25 KiB each) fail to grow past ~48k tokens; q8_0 halves the rows; --kv-block-cache moves the whole
    // cache to pinned RAM (PolyStrata's documented 4060-8GB pattern) - but in staged mode (default) a follow-up
    // request still tries to grow the VRAM cache past the 64k cut and dies. stage-above 0 = "the block cache is
    // used from the start": the cache never grows in VRAM, so the error cannot recur (docs/models/qwen4.md).
    contexts: [
      { tokens: 32768 },
      { tokens: 65536, kv: "q8_0" },
      { tokens: 131072, kv: "q8_0", blockCache: true, stageAbove: 0 },
    ],
    defaultContext: 131072,
    note: "reasoning model: thoughts arrive in reasoning_content, the answer in content; 3.70 bpw, shard 1 SHA-256 9dfb9b46...54f5, n-gram table 537fac73...ba0e",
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