// The one typed source of truth for what this PC can serve: which models exist, where their files live,
// how to start/stop/install them, and what the opencode config must say while one of them is up.
// Every command (switch, download, start/stop/restart, opencode sync) derives from this table.
//
// Measured facts on this machine (CachyOS Linux, RTX 4060 Ti 8188 MiB, 31 GiB RAM + 31 GiB swap,
// driver 620.85.02 / CUDA UMD 13.5):
// - Default engine: Basalt Ada v0.12.0-ada.2 (KurrynDev13/Basalt-Ada, prebuilt Linux x64 archive)
//   in ~/AI/Engines/basalt-ada - Qwen4-35B-A3B STQ 2.500bpw "8GB" pack, served as alias `qwen4`
//   at 32k context (kv int8, MTP drafter): 54.1 tok/s generation, ~86 tok/s prompt, TTFT ~0.5s,
//   MTP draft acceptance 77%, placement cuda0 5.0 GiB / RAM 10.0 GiB - measured 2026-12-30.
//   The engine needs the user-space cuBLAS 13.0.2 redist in ~/AI/Engines (LD_LIBRARY_PATH) -
//   no CUDA toolkit is installed on this box.
// - Legacy engine: ready-made strata-poly (CUDA 13.0, sm_75-sm_120) downloaded by setup - the checkout must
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
  /** The provider key inside opencode.json. Kept as "strata" for PolyStrata so existing session history keeps resolving. */
  providerKey: string;
  /** Display name written next to the provider key ("PolyStrata Local" / "Basalt Local"). */
  providerName: string;
  /** Model id as served by the OpenAI-compatible API (the engine's `model_name` from its config JSON). */
  modelId: string;
  modelName: string;
  toolCall: boolean;
  reasoning: boolean;
  outputTokens: number;
};

/** The pi coding agent's view of a model (~/.pi/agent/models.json + settings.json; the packaged
 *  pi-bolt build shares that agent dir). Provider key is per engine: "strata" for PolyStrata,
 *  "basalt" for Basalt Ada - switching engines writes its own provider and selects it. */
export type PiModelSpec = {
  providerKey: string;
  /** Display name written next to the provider key ("PolyStrata Local" / "Basalt Local"). */
  providerName: string;
  modelId: string;
  modelName: string;
  reasoning: boolean;
  /** Modalities the model accepts, e.g. ["text"] or ["text", "image"] (Basalt serves vision). */
  input: readonly string[];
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
  /** Which engine serves this entry: "polystrata" (serve/server.py + run config `args`) or
   *  "basalt" (python -m serve.server + Basalt `models[]` config). server--run branches on it. */
  engine: "polystrata" | "basalt";
  /** Install root: ~/PolyStrata for PolyStrata, ~/AI/Engines/basalt-ada for Basalt. */
  polyStrataRoot: string;
  /** Venv + working directory: PolyStrata's `terminal`, or the Basalt install root itself. */
  terminalDir: string;
  /** Run config: PolyStrata's per-model JSON (`args`), or Basalt's basalt_config.json. */
  configJson: string;
  /** The generated per-model start script (foreground terminal; the tooling starts headless instead).
   *  For Basalt this is the engine binary itself - the headless spawn goes through serve.server. */
  runScript: string;
  /** Basalt only: the prebuilt engine binary passed as --engine-bin. */
  engineBin?: string;
  /** Basalt only: user-space cuBLAS lib dir prepended to LD_LIBRARY_PATH on spawn (no system install). */
  cublasLibDir?: string;
  /** Arguments for `setup.py` that (re)install this model: idempotent, `--no-start`, catalog size.
   *  Empty for Basalt: its pack is a single .basalt file fetched with the Hugging Face hub, not setup.py. */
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
    // The current default: Basalt Ada v0.12.0-ada.2 (prebuilt archive, ~/AI/Engines/basalt-ada) with
    // florian862-art/Qwen4-35B-A3B-STQ-Basalt 2.500bpw "8GB" (KLD 0.1656 vs BF16, 90.15% top-1;
    // the 2.000bpw tier is KLD 0.2624 and the official NVFP4 pack spills ~12 GiB of experts to RAM).
    // Served as alias `qwen4` - that alias is the /v1/models id opencode/pi must use. Single
    // .basalt file under models/; the config carries kv int8 / max-context 32768 / drafter mtp /
    // ple-io direct / vision dynamic (the upstream 8 GB STQ recipe). No `bun run context` sizes
    // beyond 32k are offered: larger contexts were not measured on this card with this pack.
    id: "qwen4-basalt",
    label: "Qwen4-35B-A3B STQ 2.500bpw 8GB (Basalt Ada v0.12.0-ada.2)",
    port: 8080,
    engine: "basalt",
    polyStrataRoot: path.join(HOME, "AI", "Engines", "basalt-ada"),
    terminalDir: path.join(HOME, "AI", "Engines", "basalt-ada"),
    configJson: path.join(HOME, "AI", "Engines", "basalt-ada", "basalt_config.json"),
    runScript: path.join(HOME, "AI", "Engines", "basalt-ada", "bin", "basalt"),
    engineBin: path.join(HOME, "AI", "Engines", "basalt-ada", "bin", "basalt"),
    cublasLibDir: path.join(HOME, "AI", "Engines", "libcublas-linux-x86_64-13.0.2.14-archive", "lib"),
    installArgs: [],
    opencode: {
      providerKey: "basalt",
      providerName: "Basalt Local",
      modelId: "qwen4",
      modelName: "Qwen4-35B-A3B STQ 2.500bpw 8GB (Basalt Ada, local)",
      toolCall: true,
      reasoning: true,
      outputTokens: 8192,
    },
    pi: {
      providerKey: "basalt",
      providerName: "Basalt Local",
      modelId: "qwen4",
      modelName: "Qwen4-35B-A3B STQ 2.500bpw 8GB (Basalt Ada, local)",
      reasoning: true,
      input: ["text", "image"],
      outputTokens: 8192,
    },
    contexts: [{ tokens: 32768, kv: "int8" }],
    defaultContext: 32768,
    note: "reasoning model: thoughts arrive in reasoning_content, the answer in content; measured 2026-12-30 on this host: 54.1 tok/s generation, ~86 tok/s prompt, TTFT ~0.5s, MTP draft acceptance 77%, placement cuda0 5.0 GiB / RAM 10.0 GiB (loaded 15.0 GiB in 6.5s); single-file .basalt pack (25 GB)",
  },
  {
    id: "qwen4-iq3xxs",
    label: "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS (PolyStrata, strata-poly CUDA engine)",
    port: 8080,
    engine: "polystrata",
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
      providerName: "PolyStrata Local",
      modelId: "qwen4-35b-a3b-gsq-rco-iq3_xxs",
      modelName: "Qwen4-35B-A3B GSQ-RCO IQ3_XXS (PolyStrata, local)",
      toolCall: true,
      reasoning: true,
      outputTokens: 8192,
    },
    pi: {
      providerKey: "strata",
      providerName: "PolyStrata Local",
      modelId: "qwen4-35b-a3b-gsq-rco-iq3_xxs",
      modelName: "Qwen4-35B-A3B GSQ-RCO IQ3_XXS (PolyStrata, local)",
      reasoning: true,
      input: ["text"],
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
    engine: "polystrata",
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
      providerName: "PolyStrata Local",
      modelId: "qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed",
      modelName: "Qwen4-35B-A3B Chiseled RCO Imatrix 4.0bpw (PolyStrata, local)",
      toolCall: true,
      reasoning: true,
      outputTokens: 8192,
    },
    pi: {
      providerKey: "strata",
      providerName: "PolyStrata Local",
      modelId: "qwen4-35b-a3b-chiseled-rco-imatrix-4.0bpw-trimmed",
      modelName: "Qwen4-35B-A3B Chiseled RCO Imatrix 4.0bpw (PolyStrata, local)",
      reasoning: true,
      input: ["text"],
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

/** Resolve a registry entry by id. With no id, the FIRST entry is the default - Basalt
 *  (qwen4-basalt) since the switch to Basalt Ada; pass an explicit id for a PolyStrata model. */
export const resolveServer = (id: string | undefined): LlmServer => {
  if (id === undefined) return servers[0];
  const found = servers.find((server) => server.id === id);
  if (found === undefined) {
    throw new Error(`unknown model "${id}" - known ids: ${knownIds()}`);
  }
  return found;
};
