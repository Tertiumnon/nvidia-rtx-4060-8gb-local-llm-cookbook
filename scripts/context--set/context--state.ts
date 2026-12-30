// The engine's context tuning lives in ONE place: the PolyStrata run config JSON's `args`
// (serve/server.py passes them straight to the engine; the engine allocates its KV cache from
// --max-context and honours --kv / --kv-block-cache) - or, for Basalt Ada, the
// basalt_config.json `models[0]` entry's `max-context` / `kv` fields (only the 32k tier is
// offered; `bun run context` edits those two fields and nothing else).
// `args_written` is left untouched on purpose: PolyStrata treats a difference between `args`
// and `args_written` as a hand-set override and honours it (serve/server.py #6203).
// Caveat: re-running setup.py (bun run model:download / PolyStrata updates) rewrites the config and
// resets the tuning - re-run `bun run context <size>` after that. Basalt's config is hand-written
// (its release does not rewrite it), so only `bun run context` moves its size.
//
// Why the sizes carry KV flags on this 8 GiB card (measured 2026-12-19): fp16 attention rows cost
// ~32.25 KiB each and the engine FAILED growing the cache past ~48k rows ("88 MiB more; the pool
// holds 0 MiB"). q8_0 halves the rows; --kv-block-cache moves the whole cache to pinned RAM behind a
// small VRAM ring - the exact-attention pattern PolyStrata documents for RTX 4060 8 GB at 252K.
// In staged mode (the default) a FOLLOW-UP request past the 64k cut still tries to grow the VRAM
// cache and dies - measured 2026-12-19. --kv-block-stage-above 0 ("the block cache is used from the
// start") removes that growth path entirely: the ring never grows, so the error cannot recur.

import { readFile, writeFile } from "node:fs/promises";
import type { EngineFlag } from "../model--switch/model--switch.registry";

export type EngineTuning = {
  maxContext: number;
  kv: string | null;
  blockCache: boolean;
  stageAbove: number | null;
  /** Registry `flags` present in the config, in registry order (bare flags carry `value: null`). */
  extras: readonly EngineFlag[];
};

type BasaltModelEntry = { "max-context"?: number; kv?: string; [key: string]: unknown };
type RunConfig = { args?: string[]; models?: BasaltModelEntry[]; [key: string]: unknown };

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

/** "128k (kv nvfp4 + --stage-ring 1 + ...)" - what a tuning looks like in one line. */
export const describeTuning = (tuning: EngineTuning): string => {
  const flags: string[] = [];
  if (tuning.kv !== null) flags.push(`kv ${tuning.kv}`);
  if (tuning.blockCache) flags.push("block-cache");
  if (tuning.stageAbove !== null) flags.push(`stage-above ${tuning.stageAbove}`);
  for (const extra of tuning.extras) flags.push(extra.value === null ? extra.flag : `${extra.flag} ${extra.value}`);
  return flags.length === 0 ? formatContext(tuning.maxContext) : `${formatContext(tuning.maxContext)} (${flags.join(" + ")})`;
};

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
  return parsed as RunConfig;
};

/** The value that follows `flag` in args, or null. */
const valueAfter = (args: readonly string[], flag: string): string | null => {
  const index = args.indexOf(flag);
  return index >= 0 && index + 1 < args.length ? args[index + 1] : null;
};

/** Rewrite engine flags in the args list: setFlag adds/replaces `flag value` (value null = flag alone),
 *  removeFlag drops the flag and its value. Both edit args in place and return the new list. */
const setFlag = (args: string[], flag: string, value: string | null): string[] => {
  const index = args.indexOf(flag);
  const pair = value === null ? [flag] : [flag, value];
  if (index >= 0) {
    const hadValue = index + 1 < args.length && !args[index + 1].startsWith("--");
    args.splice(index, hadValue ? 2 : 1, ...pair);
  } else {
    args.push(...pair);
  }
  return args;
};

const removeFlag = (args: string[], flag: string): string[] => {
  const index = args.indexOf(flag);
  if (index < 0) return args;
  const hadValue = index + 1 < args.length && !args[index + 1].startsWith("--");
  args.splice(index, hadValue ? 2 : 1);
  return args;
};

/** The tuning the engine would start with right now. Throws only when the config is unusable.
 *  `knownFlags` (the union of every registry choice's `flags`) limits which extra flags are reported,
 *  so a stale flag from another choice is never mistaken for part of the current tuning. */
export const readTuning = async (configJson: string, knownFlags: readonly string[] = []): Promise<EngineTuning> => {
  const config = await readConfig(configJson);
  if (Array.isArray(config.models)) {
    // Basalt: tuning is models[0].max-context / kv only - no block-cache/staging extras.
    const entry = config.models[0];
    const maxContext = entry?.["max-context"];
    if (!Number.isInteger(maxContext) || (maxContext as number) <= 0) {
      throw new Error(`${configJson} has no usable models[0].max-context`);
    }
    return { maxContext: maxContext as number, kv: entry?.kv ?? null, blockCache: false, stageAbove: null, extras: [] };
  }
  if (!Array.isArray(config.args)) {
    throw new Error(`${configJson} has no args array - run: bun run update:model`);
  }
  const raw = valueAfter(config.args, "--max-context");
  const maxContext = raw !== null ? Number(raw) : Number.NaN;
  if (!Number.isInteger(maxContext) || maxContext <= 0) {
    throw new Error(`${configJson} has no usable --max-context - run: bun run update:model (setup.py writes it)`);
  }
  const kv = valueAfter(config.args, "--kv");
  const stageRaw = valueAfter(config.args, "--kv-block-stage-above");
  const stage = stageRaw !== null && !stageRaw.startsWith("--") && Number(stageRaw) >= 0 ? Number(stageRaw) : null;
  const extras: EngineFlag[] = [];
  for (const flag of knownFlags) {
    if (!config.args.includes(flag)) continue;
    const value = valueAfter(config.args, flag);
    extras.push({ flag, value: value !== null && !value.startsWith("--") ? value : null });
  }
  return { maxContext, kv: kv !== null && !kv.startsWith("--") ? kv : null, blockCache: config.args.includes("--kv-block-cache"), stageAbove: stage, extras };
};

/** The context size only - the fallback opencode uses when a config carries no --max-context. */
export const readMaxContext = async (configJson: string): Promise<number | null> => {
  try {
    return (await readTuning(configJson)).maxContext;
  } catch {
    return null;
  }
};

/** Apply a tuning to the run config (args only, args_written stays as setup left it). Returns the previous tuning.
 *  `knownFlags` is the union of the old and new choices' flags: flags in the union but absent from `next`
 *  are removed, so switching away from a tuned size drops its staging/cache flags too. */
export const writeTuning = async (configJson: string, next: EngineTuning, knownFlags: readonly string[] = []): Promise<EngineTuning> => {
  const config = await readConfig(configJson);
  const previous = await readTuning(configJson, knownFlags);
  if (Array.isArray(config.models)) {
    // Basalt: only max-context / kv are engine tuning; preserve every other field verbatim.
    const entry = config.models[0];
    if (entry === undefined) throw new Error(`${configJson} has no models[0] entry`);
    entry["max-context"] = next.maxContext;
    if (next.kv !== null) entry.kv = next.kv;
    else delete entry.kv;
    await writeFile(configJson, `${JSON.stringify(config, null, 2)}\n`);
    return previous;
  }
  if (!Array.isArray(config.args)) {
    throw new Error(`${configJson} has no args array - run: bun run update:model`);
  }
  const index = config.args.indexOf("--max-context");
  if (index < 0 || index + 1 >= config.args.length) {
    throw new Error(`${configJson} has no --max-context argument - run: bun run update:model (setup.py writes it)`);
  }
  config.args[index + 1] = String(next.maxContext);
  if (next.kv !== null) setFlag(config.args, "--kv", next.kv);
  else removeFlag(config.args, "--kv");
  if (next.blockCache) setFlag(config.args, "--kv-block-cache", null);
  else removeFlag(config.args, "--kv-block-cache");
  if (next.stageAbove !== null) setFlag(config.args, "--kv-block-stage-above", String(next.stageAbove));
  else removeFlag(config.args, "--kv-block-stage-above");
  for (const flag of knownFlags) {
    const wanted = next.extras.find((extra) => extra.flag === flag);
    if (wanted !== undefined) setFlag(config.args, flag, wanted.value);
    else removeFlag(config.args, flag);
  }
  await writeFile(configJson, `${JSON.stringify(config, null, 1)}\n`);
  return previous;
};

export const sameTuning = (a: EngineTuning, b: EngineTuning): boolean => {
  const key = (extras: readonly EngineFlag[]): string =>
    [...extras].sort((x, y) => x.flag.localeCompare(y.flag)).map((extra) => `${extra.flag}=${extra.value ?? ""}`).join(" ");
  return a.maxContext === b.maxContext && a.kv === b.kv && a.blockCache === b.blockCache && a.stageAbove === b.stageAbove && key(a.extras) === key(b.extras);
};