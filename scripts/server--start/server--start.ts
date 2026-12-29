#!/usr/bin/env bun
// server--start.ts
// Start the registry model's server headless and wait until the API answers:
//   bun run server:start           start the (only) registry model
//   bun run server:start <id>      start a specific registry id
// Idempotent: an already ready server of the right model is left alone; a server still
// loading (spawned, not yet bound) is waited for instead of duplicated. Logs in .run/.
// Does NOT touch the opencode config - that is `bun run switch` / `bun run opencode`'s job.

import { cli } from "../cli--run/cli--run";
import { resolveServer, servers } from "../model--switch/model--switch.registry";
import { acquireServerLock, apiBase, assertInstalled, serverStatus, startServer, stopAll, waitReady, waitUntilReady, wrapperPids } from "../server--run/server--run";

await cli(async (): Promise<void> => {
  const server = resolveServer(Bun.argv.slice(2).find((arg) => !arg.startsWith("--")));
  // Lock only the check-stop-spawn decision: waitReady runs unlocked so a `stop` can
  // interrupt a loading server, and a second start waits instead of spawning a duplicate.
  let spawned: { proc: import("bun").Subprocess; logFile: string } | null = null;
  let waitingForExisting = false;
  const release = acquireServerLock(`server:start ${server.id}`);
  try {
    assertInstalled(server);
    const status = await serverStatus(server);
    if (status.state === "ready" && status.modelId === server.opencode.modelId) {
      console.log(`${server.id} is already ready on port ${server.port} - nothing to do`);
      return;
    }
    if (status.state === "loading" && wrapperPids(server).length > 0) {
      waitingForExisting = true; // this model is loading; wait below instead of spawning a second one
    } else {
      // Ready-but-wrong-model, another model loading, or a stale listener: stop everything first.
      await stopAll(servers);
      const started = startServer(server);
      spawned = { proc: started.proc, logFile: started.logFile };
      console.log(`started ${server.id} (pid ${started.pid}) - waiting for the API, 1-3 min on a cold boot ...`);
      console.log(`log: ${started.logFile}`);
    }
  } finally {
    release();
  }
  if (waitingForExisting) {
    const modelId = await waitUntilReady(server);
    console.log(`ready: ${apiBase(server)}  (model ${modelId}) - was already loading`);
    return;
  }
  if (spawned === null) throw new Error(`${server.id}: internal error - no spawn and no loading server`);
  const modelId = await waitReady(server, spawned.proc, spawned.logFile);
  console.log(`ready: ${apiBase(server)}  (model ${modelId})`);
});