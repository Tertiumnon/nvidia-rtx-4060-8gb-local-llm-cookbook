#!/usr/bin/env bun
// server--restart.ts
// Stop all servers, start the registry model, wait until the API answers:
//   bun run server:restart           restart the (only) registry model
//   bun run server:restart <id>      restart into a specific registry id
// The opencode config is NOT rewritten here - `bun run switch <id>` does stop+start+opencode sync.
// Use this when the same model just needs a fresh process (e.g. after editing its run config).
// A server still loading is stopped via its wrapper, not missed because nothing is bound yet.

import { cli } from "../cli--run/cli--run";
import { resolveServer, servers } from "../model--switch/model--switch.registry";
import { acquireServerLock, apiBase, assertInstalled, serverStatus, startServer, stopAll, waitReady } from "../server--run/server--run";

await cli(async (): Promise<void> => {
  const id = Bun.argv.slice(2).find((arg) => !arg.startsWith("--"));
  const server = resolveServer(id);
  let spawned: { pid: number; proc: import("bun").Subprocess; logFile: string } | null = null;
  const release = acquireServerLock(`server:restart ${server.id}`);
  try {
    assertInstalled(server); // check files BEFORE killing a healthy server
    const stopped = await stopAll(servers);
    if (stopped.length > 0) console.log(`stopped: port(s) ${stopped.join(", ")}`);
    spawned = startServer(server);
    console.log(`restarting ${server.id} (pid ${spawned.pid}) - waiting for the API, 1-3 min on a cold boot ...`);
    console.log(`log: ${spawned.logFile}`);
  } finally {
    release();
  }
  if (spawned === null) throw new Error(`${server.id}: internal error - no spawn after stop`);
  const modelId = await waitReady(server, spawned.proc, spawned.logFile);
  console.log(`ready: ${apiBase(server)}  (model ${modelId})`);
  const current = await serverStatus(server);
  if (current.state === "ready" && current.modelId !== server.opencode.modelId) {
    console.log(`hint: opencode still points at ${server.opencode.modelId} - run: bun run switch ${server.id}`);
  }
});