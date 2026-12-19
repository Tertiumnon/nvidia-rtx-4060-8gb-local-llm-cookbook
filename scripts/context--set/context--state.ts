// The engine's context size lives in ONE place: the `--max-context N` argument inside the PolyStrata
// run config JSON (serve/server.py + serve/models.py read it at start; the engine allocates its KV
// cache from it). `args_written` is left untouched on purpose: PolyStrata treats a difference between
// `args` and `args_written` as a hand-set override and honours it (serve/server.py #6203).
// Caveat: re-running setup.py (bun run model:download / PolyStrata updates) rewrites the config and
// resets the context to whatever setup chose - re-run `bun run context <size>` after that.

import { readFile, writeFile } from "node:fs/promises";

type RunConfig = { args: string[]; [key: string]: unknown };

/** "32k" / "64K" / "131072" -> tokens. */
export const parseContext = (value: string): number => {
  const kilo = /^(\d+)k$/i.exec(value.trim());
  const tokens = kilo !== null ? Number(kilo[1]) * 1024 : Number(value.trim());
  if (!Number.isInteger(tokens) || tokens <= 0) {
    throw new Error(`cannot read "${value}" as a context size - use e.g. 32k, 64k, 128k or 131072`);
  }
  return tokens;
};

export const formatContext = (tokens: number): string => `${Math.round((tokens / 1024) * 10) / 10}k`;

const readConfig = async (configJson: string): Promise<RunConfig> => {
  let parsed: unknown;
  try {
    parsed = JSON.parse(await readFile(configJson, "utf8"));
  } catch (error) {
    throw new Error(`cannot read run config ${configJson} (${error instanceof Error ? error.message : String(error)}) - run: bun run update:model`);
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error(`${configJson} must contain a JSON object - run: bun run update:model`);
  }
  const config = parsed as RunConfig;
  if (!Array.isArray(config.args)) {
    throw new Error(`${configJson} has no args array - run: bun run update:model`);
  }
  return config;
};

/** The context the engine would start with right now, or null when the config carries no --max-context. */
export const readMaxContext = async (configJson: string): Promise<number | null> => {
  const config = await readConfig(configJson);
  const index = config.args.indexOf("--max-context");
  if (index < 0 || index + 1 >= config.args.length) return null;
  const tokens = Number(config.args[index + 1]);
  return Number.isInteger(tokens) && tokens > 0 ? tokens : null;
};

/** Rewrite --max-context in the run config (args only, args_written stays as setup left it). Returns the previous value. */
export const writeMaxContext = async (configJson: string, tokens: number): Promise<number> => {
  const config = await readConfig(configJson);
  const index = config.args.indexOf("--max-context");
  if (index < 0 || index + 1 >= config.args.length) {
    throw new Error(`${configJson} has no --max-context argument - run: bun run update:model (setup.py writes it)`);
  }
  const previous = Number(config.args[index + 1]);
  config.args[index + 1] = String(tokens);
  await writeFile(configJson, `${JSON.stringify(config, null, 1)}\n`);
  return Number.isInteger(previous) && previous > 0 ? previous : 0;
};