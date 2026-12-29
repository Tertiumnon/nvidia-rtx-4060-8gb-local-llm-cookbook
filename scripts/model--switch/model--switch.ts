#!/usr/bin/env bun
// model--switch.ts
// Make one registry model the served one and sync the opencode + pi configs to it:
//   bun run switch            switch to the only/active model (idempotent: re-syncs the configs)
//   bun run switch <id>       switch to a specific registry id
//   bun run switch:list       show every registry model with its live status
// Order matters: files are checked BEFORE anything is stopped, so a broken install never takes
// down a healthy server. Starting one model stops the others - one server owns the 8 GiB GPU.

import { cli } from "../cli--run/cli--run";
import { setupOpencode } from "../opencode--setup/opencode--setup";
import { setupPi } from "../pi--setup/pi--setup";
import { acquireServerLock, apiBase, assertInstalled, serverStatus, startServer, stopAll, waitReady, waitUntilReady, wrapperPids, type ServerStatus } from "../server--run/server--run";
import { resolveServer, servers, whichModelHint, type LlmServer } from "./model--switch.registry";

const statusText = (status: ServerStatus): string => {
  switch (status.state) {
    case "stopped": return "stopped";
    case "loading": return "loading";
    case "ready": return `ready (${status.modelId})`;
  }
};

const list = async (): Promise<void> => {
  for (const server of servers) {
    const status = await serverStatus(server);
    console.log(`${server.id.padEnd(12)} port ${String(server.port).padEnd(5)} ${statusText(status).padEnd(45)} ${server.label}`);
  }
};

const syncAndReport = async (server: LlmServer, modelId: string): Promise<void> => {
  const { file, backup } = await setupOpencode(server);
  const pi = await setupPi(server);
  console.log(`ready: ${apiBase(server)}  (model ${modelId})`);
  console.log(`opencode synced: ${file}${backup !== null ? ` (backup ${backup})` : ""}`);
  console.log(`pi synced: ${pi.modelsFile}${pi.backups.length > 0 ? ` (backups ${pi.backups.length})` : ""}`);
  console.log("note: reasoning model - thoughts arrive in reasoning_content, the answer in content");
};

const switchTo = async (id: string | undefined): Promise<void> => {
  const server = resolveServer(id);
  // Lock only the check-stop-spawn decision (same as server:start): waitReady runs unlocked,
  // and a target already loading is waited for instead of restarted.
  let spawned: { proc: import("bun").Subprocess; logFile: string } | null = null;
  let waitingForExisting = false;
  const release = acquireServerLock(`switch ${server.id}`);
  try {
    assertInstalled(server);
    const status = await serverStatus(server);
    if (status.state === "ready" && status.modelId === server.opencode.modelId) {
      console.log(`${server.id} is already serving on port ${server.port} - re-syncing the configs only`);
      await syncAndReport(server, status.modelId);
      return;
    }
    if (status.state === "loading" && wrapperPids(server).length > 0) {
      waitingForExisting = true;
    } else {
      const stopped = await stopAll(servers);
      if (stopped.length > 0) console.log(`stopped: port(s) ${stopped.join(", ")}`);
      const started = startServer(server);
      spawned = { proc: started.proc, logFile: started.logFile };
      console.log(`starting ${server.id} ... (1-3 min on a cold boot) log: ${started.logFile}`);
    }
  } finally {
    release();
  }
  if (waitingForExisting) {
    const modelId = await waitUntilReady(server);
    await syncAndReport(server, modelId);
    return;
  }
  if (spawned === null) throw new Error(`${server.id}: internal error - no spawn and no loading server`);
  const modelId = await waitReady(server, spawned.proc, spawned.logFile);
  await syncAndReport(server, modelId);
};

await cli(async (): Promise<void> => {
  const args = Bun.argv.slice(2);
  if (args.includes("--list")) {
    await list();
    return;
  }
  const id = args.find((arg) => !arg.startsWith("--"));
  if (id === undefined && servers.length > 1) {
    await list();
    throw new Error(whichModelHint());
  }
  await switchTo(id);
});