#!/usr/bin/env bun
// server--stop.ts
// Stop every LLM server this registry knows about (SIGTERM the process tree: python wrapper +
// strata-poly engine; SIGKILL for stragglers). Idempotent: nothing running is not an error.
// A server still loading (not yet bound to the port) is stopped too, via its wrapper --config.
//   bun run server:stop

import { cli } from "../cli--run/cli--run";
import { servers } from "../model--switch/model--switch.registry";
import { acquireServerLock, stopAll } from "../server--run/server--run";

await cli(async (): Promise<void> => {
  const release = acquireServerLock("server:stop");
  try {
    const stopped = await stopAll(servers);
    if (stopped.length === 0) {
      console.log("nothing running");
      return;
    }
    console.log(`stopped: port(s) ${stopped.join(", ")} (python wrapper and engine killed)`);
  } finally {
    release();
  }
});