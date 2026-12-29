#!/usr/bin/env bun
// context--set.ts
// Change the served model's context size (and the engine flags each size needs on this 8 GiB card):
//   bun run context              show the current tuning, the allowed sizes and the default
//   bun run context 128k         set 128k: rewrite the run config, restart, sync opencode + pi
//   bun run context 64k <id>     set it for a specific registry id
// Sizes and their engine flags live in the registry entry (contexts / defaultContext): bigger
// contexts need quantized KV (fp16 attention rows cannot grow past ~48k tokens on this card);
// 128k carries the r/LowEndLocalAI ported tuning (--kv nvfp4 + staging/draft/PLE/cache flags).
// Files are checked BEFORE the running server is stopped (fail before destroy), same as switch.
// Caveat: `bun run update:model` (setup.py) rewrites the run config and resets the tuning -
// re-run this command after a reinstall or a PolyStrata update.

import { cli } from "../cli--run/cli--run";
import { describeTuning, formatContext, parseContext, readTuning, sameTuning, writeTuning, type EngineTuning } from "./context--state";
import { resolveServer, servers, type ContextChoice } from "../model--switch/model--switch.registry";
import { setupOpencode } from "../opencode--setup/opencode--setup";
import { setupPi } from "../pi--setup/pi--setup";
import { acquireServerLock, apiBase, assertInstalled, serverStatus, startServer, stopAll, waitReady } from "../server--run/server--run";

const tuningOf = (choice: ContextChoice): EngineTuning => ({ maxContext: choice.tokens, kv: choice.kv ?? null, blockCache: choice.blockCache ?? false, stageAbove: choice.stageAbove ?? null, extras: choice.flags ?? [] });

await cli(async (): Promise<void> => {
  const positionals = Bun.argv.slice(2).filter((arg) => !arg.startsWith("--"));
  const sizeArg = positionals[0];
  const server = resolveServer(positionals[1]);
  // Union of every choice's extra flags, so reading the live config reports the current tuning
  // and switching away from a tuned size removes its flags instead of leaving them behind.
  const knownFlags: string[] = [];
  for (const choice of server.contexts) for (const flag of choice.flags ?? []) if (!knownFlags.includes(flag.flag)) knownFlags.push(flag.flag);
  const choices = server.contexts.map((choice) => describeTuning(tuningOf(choice))).join(", ");

  if (sizeArg === undefined) {
    const current = await readTuning(server.configJson, knownFlags);
    const status = await serverStatus(server);
    console.log(`${server.id}: ${describeTuning(current)}, server ${status.state}`);
    console.log(`allowed: ${choices}`);
    console.log(`default: ${formatContext(server.defaultContext)}   set one:  bun run context ${formatContext(server.defaultContext)}`);
    return;
  }

  const tokens = parseContext(sizeArg);
  const choice = server.contexts.find((entry) => entry.tokens === tokens);
  if (choice === undefined) {
    throw new Error(`${formatContext(tokens)} is not an allowed context for ${server.id} - allowed: ${choices}`);
  }
  assertInstalled(server); // before stopping anything: a broken install must not take down a healthy server

  const previous = await readTuning(server.configJson, knownFlags);
  const next = tuningOf(choice);
  if (sameTuning(previous, next)) {
    console.log(`${server.id} is already at ${describeTuning(next)} - re-syncing the configs only`);
    const { file } = await setupOpencode(server, tokens);
    const pi = await setupPi(server, tokens);
    console.log(`opencode synced: ${file}`);
    console.log(`pi synced: ${pi.modelsFile}`);
    return;
  }

  const old = await writeTuning(server.configJson, next, knownFlags);
  console.log(`tuning: ${describeTuning(old)} -> ${describeTuning(next)} (run config rewritten)`);
  // Lock only the stop-spawn decision; waitReady runs unlocked so a `stop` can interrupt.
  let spawned: { pid: number; proc: import("bun").Subprocess; logFile: string } | null = null;
  const release = acquireServerLock(`context ${formatContext(tokens)} ${server.id}`);
  try {
    const stopped = await stopAll(servers);
    if (stopped.length > 0) console.log(`stopped: port(s) ${stopped.join(", ")}`);
    spawned = startServer(server);
    console.log(`restarting ${server.id} at ${describeTuning(next)} - 1-3 min ...`);
    console.log(`log: ${spawned.logFile}`);
  } finally {
    release();
  }
  if (spawned === null) throw new Error(`${server.id}: internal error - no spawn after stop`);
  const modelId = await waitReady(server, spawned.proc, spawned.logFile);
  const { file } = await setupOpencode(server, tokens);
  const pi = await setupPi(server, tokens);
  console.log(`ready: ${apiBase(server)}  (model ${modelId}, context ${formatContext(tokens)})`);
  console.log(`opencode synced: ${file}`);
  console.log(`pi synced: ${pi.modelsFile}`);
});