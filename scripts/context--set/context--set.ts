#!/usr/bin/env bun
// context--set.ts
// Change the served model's context size (the engine's KV cache is allocated from it at start):
//   bun run context              show the current context, the allowed sizes and the default
//   bun run context 128k         set 128k: rewrite the run config, restart, sync opencode
//   bun run context 64k <id>     set it for a specific registry id
// The allowed sizes and the default live in the registry entry (contexts / defaultContext).
// Files are checked BEFORE the running server is stopped (fail before destroy), same as switch.
// Caveat: `bun run update:model` (setup.py) rewrites the run config and resets the context -
// re-run this command after a reinstall or a PolyStrata update.

import { cli } from "../cli--run/cli--run";
import { formatContext, parseContext, readMaxContext, writeMaxContext } from "./context--state";
import { resolveServer, servers } from "../model--switch/model--switch.registry";
import { setupOpencode } from "../opencode--setup/opencode--setup";
import { assertInstalled, serverStatus, startServer, stopAll, waitReady } from "../server--run/server--run";

await cli(async (): Promise<void> => {
  const positionals = Bun.argv.slice(2).filter((arg) => !arg.startsWith("--"));
  const sizeArg = positionals[0];
  const server = resolveServer(positionals[1]);
  const choices = server.contexts.map(formatContext).join(", ");

  if (sizeArg === undefined) {
    const current = await readMaxContext(server.configJson);
    const status = await serverStatus(server);
    console.log(`${server.id}: context ${current !== null ? `${formatContext(current)} (${current})` : "unknown - run config has no --max-context"}, server ${status.state}`);
    console.log(`allowed: ${choices}   default: ${formatContext(server.defaultContext)}`);
    console.log(`set one:  bun run context ${formatContext(server.defaultContext)}   (sizes: ${choices})`);
    return;
  }

  const tokens = parseContext(sizeArg);
  if (!server.contexts.includes(tokens)) {
    throw new Error(`${formatContext(tokens)} is not an allowed context for ${server.id} - allowed: ${choices}`);
  }
  assertInstalled(server); // before stopping anything: a broken install must not take down a healthy server

  const previous = await readMaxContext(server.configJson);
  if (previous === tokens) {
    console.log(`${server.id} is already at ${formatContext(tokens)} context - re-syncing opencode only`);
    const { file } = await setupOpencode(server, tokens);
    console.log(`opencode synced: ${file}`);
    return;
  }

  const old = await writeMaxContext(server.configJson, tokens);
  console.log(`context: ${old !== 0 ? formatContext(old) : "?"} -> ${formatContext(tokens)} (run config rewritten)`);
  const stopped = await stopAll(servers);
  if (stopped.length > 0) console.log(`stopped: port(s) ${stopped.join(", ")}`);
  const { pid, proc, logFile } = startServer(server);
  console.log(`restarting ${server.id} (pid ${pid}) at ${formatContext(tokens)} context - 1-3 min ...`);
  console.log(`log: ${logFile}`);
  const modelId = await waitReady(server, proc, logFile);
  const { file } = await setupOpencode(server, tokens);
  console.log(`ready: http://127.0.0.1:${server.port}/v1  (model ${modelId}, context ${formatContext(tokens)})`);
  console.log(`opencode synced: ${file}`);
});