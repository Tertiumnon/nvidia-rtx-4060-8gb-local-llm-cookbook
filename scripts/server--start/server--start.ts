#!/usr/bin/env bun
// server--start.ts
// Start the registry model's server headless and wait until the API answers:
//   bun run server:start           start the (only) registry model
//   bun run server:start <id>      start a specific registry id
// Idempotent: an already ready/loading server is left alone. Logs land in .run/server-<id>.log.
// Does NOT touch the opencode config - that is `bun run switch` / `bun run opencode`'s job.

import { cli } from "../cli--run/cli--run";
import { resolveServer } from "../model--switch/model--switch.registry";
import { assertInstalled, serverStatus, startServer, stopPort, waitReady } from "../server--run/server--run";

await cli(async (): Promise<void> => {
  const server = resolveServer(Bun.argv.slice(2).find((arg) => !arg.startsWith("--")));
  assertInstalled(server);
  const status = await serverStatus(server);
  if (status.state !== "stopped") {
    console.log(`${server.id} is already ${status.state} on port ${server.port} - nothing to do`);
    return;
  }
  await stopPort(server.port); // clear a stale listener left by a crashed run, if any
  const { pid, proc, logFile } = startServer(server);
  console.log(`started ${server.id} (pid ${pid}) - waiting for the API, 1-3 min on a cold boot ...`);
  console.log(`log: ${logFile}`);
  const modelId = await waitReady(server, proc, logFile);
  console.log(`ready: http://127.0.0.1:${server.port}/v1  (model ${modelId})`);
});