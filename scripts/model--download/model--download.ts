#!/usr/bin/env bun
// model--download.ts
// (Re)install a registry model through PolyStrata's own setup.py, with stdio attached so the
// download progress, checksum verification and engine build stay visible:
//   bun run model:download              install/verify the only registry model
//   bun run model:download <id>         install/verify a specific registry id
//   bun run update:model:<id>           shortcut defined in package.json
//
// Idempotent by design: for catalog sizes setup.py verifies the files in place (checksums + sizes,
// resumable) and rewrites the run config; it never re-downloads what is already on disk. It never
// starts the server (--no-start) - use `bun run server:start` or `bun run switch <id>` afterwards.

import { existsSync } from "node:fs";
import path from "node:path";
import { cli } from "../cli--run/cli--run";
import { resolveServer } from "../model--switch/model--switch.registry";

const download = async (id: string | undefined): Promise<void> => {
  const server = resolveServer(id);
  if (server.engine === "basalt") {
    throw new Error(`${server.id}: Basalt packs are a single .basalt file, not a setup.py install - fetch it with: uv tool run --from huggingface-hub hf download florian862-art/Qwen4-35B-A3B-STQ-Basalt Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt --local-dir ${path.join(server.terminalDir, "models")}, then: bun run switch ${server.id}`);
  }
  const python = path.join(server.terminalDir, ".venv", "bin", "python");
  const setupPy = path.join(server.terminalDir, "setup.py");
  if (!existsSync(python) || !existsSync(setupPy)) {
    throw new Error(`PolyStrata install missing at ${server.terminalDir} - re-clone https://github.com/simplexai-labs/PolyStrata, check out a release tag and run ./setup.sh --check once`);
  }
  console.log(`installing/verifying ${server.id} (${server.label}) - this can download tens of GB on first run`);
  const result = Bun.spawnSync([python, ...server.installArgs], {
    cwd: server.terminalDir,
    stdin: "ignore",
    stdout: "inherit",
    stderr: "inherit",
  });
  if (!result.success) {
    throw new Error(`setup.py exited with code ${result.exitCode ?? "unknown"} - the failing step is above; re-run after fixing it`);
  }
  console.log(`\n${server.id} installed and verified.`);
  console.log(`start it:      bun run switch ${server.id}   (starts the server AND syncs opencode)`);
  console.log(`or start only: bun run server:start`);
};

await cli(() => download(Bun.argv.slice(2).find((arg) => !arg.startsWith("--"))));