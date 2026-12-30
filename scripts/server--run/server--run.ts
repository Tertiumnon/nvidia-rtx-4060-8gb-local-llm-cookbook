// The only way a command touches an LLM server process on this PC: start it headless (log to .run/),
// stop it (SIGTERM the listener's process tree, SIGKILL stragglers), and ask whether it is ready.
// Commands stay thin; everything about processes, ports and readiness lives here so the behaviour
// cannot drift between them.
//
// One server owns the GPU at a time on this 8 GiB card: `stopAll` before every start keeps that true.

import { closeSync, existsSync, mkdirSync, openSync, readFileSync, readlinkSync, readdirSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { Subprocess } from "bun";
import type { LlmServer } from "../model--switch/model--switch.registry";

const REPO_ROOT = path.resolve(import.meta.dir, "..", "..");
const RUN_DIR = path.join(REPO_ROOT, ".run");

/** OpenAI-compatible base URL of a registry server - the one place the scheme/port is written. */
export const apiBase = (server: LlmServer): string => `http://127.0.0.1:${server.port}/v1`;

export type ServerStatus =
  | { state: "stopped" }
  | { state: "loading" }
  | { state: "ready"; modelId: string };

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/** Numeric /proc entries (processes and their threads). */
const procPids = (): number[] => {
  try {
    return readdirSync("/proc").filter((entry) => /^\d+$/.test(entry)).map(Number);
  } catch {
    return [];
  }
};

/** Parent pid of `pid`, or null when the process is gone. ppid is field 4 of /proc/<pid>/stat,
 *  but comm (field 2) can contain spaces and parentheses: split after the LAST ')'. */
const ppidOf = (pid: number): number | null => {
  try {
    const stat = readFileSync(`/proc/${pid}/stat`, "utf8");
    const value = Number(stat.slice(stat.lastIndexOf(")") + 2).split(" ")[1]);
    return Number.isInteger(value) ? value : null;
  } catch {
    return null;
  }
};

/** Keep only the outermost pids: /proc lists threads alongside processes, and a thread shares
 *  its main process's cmdline and fd table, so every scan below would otherwise report it too. */
const rootsOnly = (pids: readonly number[]): number[] => {
  const set = new Set(pids);
  return pids.filter((pid) => {
    const ppid = ppidOf(pid);
    return ppid === null || !set.has(ppid);
  });
};

/** NUL-separated argv of `pid`, or null when the process is gone. */
const cmdlineOf = (pid: number): string[] | null => {
  try {
    return readFileSync(`/proc/${pid}/cmdline`, "utf8").split("\0").filter(Boolean);
  } catch {
    return null;
  }
};

/** Pids LISTENING on the port, from /proc/net/tcp{,6} (state 0A) mapped to owners via
 *  /proc/<pid>/fd socket inodes. Deliberately NOT `ss`: on this CachyOS kernel `ss -tlnp`
 *  prints only a header ("kernel lacks sock_diag support"), so the old ss-based check saw
 *  NO listener at all - every command thought the server was stopped, `stop` killed nothing
 *  and `start` spawned a duplicate. */
export const listeningPids = (port: number): number[] => {
  const inodes = new Set<string>();
  for (const file of ["/proc/net/tcp", "/proc/net/tcp6"]) {
    let text: string;
    try {
      text = readFileSync(file, "utf8");
    } catch {
      continue;
    }
    for (const line of text.split("\n").slice(1)) {
      const columns = line.trim().split(/\s+/);
      // sl local_address rem_address st ... inode (field 9)
      if (columns.length < 10 || columns[3] !== "0A") continue;
      if (Number.parseInt(columns[1].split(":")[1] ?? "", 16) !== port) continue;
      inodes.add(columns[9]);
    }
  }
  if (inodes.size === 0) return [];
  const pids: number[] = [];
  for (const pid of procPids()) {
    let entries: string[];
    try {
      entries = readdirSync(`/proc/${pid}/fd`);
    } catch {
      continue; // another user's process or exited between readdir and read
    }
    for (const entry of entries) {
      try {
        if (inodes.has(readlinkSync(`/proc/${pid}/fd/${entry}`).replace(/^socket:\[(\d+)\]$/, "$1"))) {
          pids.push(pid);
          break;
        }
      } catch {
        // fd closed between readdir and readlink
      }
    }
  }
  return rootsOnly(pids);
};

/** The python wrapper of THIS registry entry, found by its --config path in the cmdline.
 *  This is the only way to see a server still loading: the engine loads for ~a minute
 *  before anything binds the port, so a port-only check calls it "stopped" and a `stop`
 *  during load reports "nothing running" while the wrapper goes on to bind anyway.
 *  PolyStrata runs `serve/server.py`; Basalt runs `python -m serve.server` - both carry --config. */
export const wrapperPids = (server: LlmServer): number[] => {
  const found: number[] = [];
  for (const pid of procPids()) {
    const argv = cmdlineOf(pid);
    if (argv === null) continue;
    const isWrapper = argv.includes("serve/server.py") || (argv.includes("-m") && argv.includes("serve.server"));
    if (!isWrapper) continue;
    const index = argv.indexOf("--config");
    if (index >= 0 && argv[index + 1] === server.configJson) found.push(pid);
  }
  return rootsOnly(found);
};

/** True while any process in the tree (root or descendant) is alive. Descendants are re-read
 *  on every poll: children forked after the first SIGTERM must not be missed. */
const treeAlive = (roots: readonly number[]): boolean =>
  roots.some((root) => pidAlive(root) || descendants(root).some(pidAlive));

/** All descendant pids of `pid`, read from /proc - the strata-poly engine is a child of the python
 *  wrapper and sets its own process group, so killing by process group is not enough. */
const descendants = (pid: number): number[] => {
  const found: number[] = [];
  for (const child of procPids()) {
    if (ppidOf(child) === pid) found.push(child, ...descendants(child));
  }
  return found;
};

/** True while `pid` exists and is not a zombie (zombies keep a /proc entry until reaped). */
const pidAlive = (pid: number): boolean => {
  try {
    const stat = readFileSync(`/proc/${pid}/stat`, "utf8");
    return stat.slice(stat.lastIndexOf(")") + 2).split(" ")[0] !== "Z";
  } catch {
    return false;
  }
};

const signalTree = (root: number, signal: NodeJS.Signals): void => {
  for (const pid of [root, ...descendants(root)]) {
    try {
      process.kill(pid, signal);
    } catch {
      // already gone - that is success, not failure
    }
  }
};

/** Kill the process trees of `pids` (python wrapper + strata-poly engine): SIGTERM first so
 *  the engine can release VRAM and flush its log, SIGKILL for whatever ignores it. Liveness
 *  watches the WHOLE tree, not just the roots: a wrapper that exits while its engine child
 *  survives must still earn the SIGKILL, or the port/GPU stays held by an orphan engine. */
const killPids = async (pids: readonly number[]): Promise<void> => {
  if (pids.length === 0) return;
  for (const pid of pids) signalTree(pid, "SIGTERM");
  for (let attempt = 0; attempt < 30; attempt += 1) {
    if (!treeAlive(pids)) return;
    await sleep(1000);
  }
  for (const pid of pids) signalTree(pid, "SIGKILL");
  for (let attempt = 0; attempt < 10; attempt += 1) {
    if (!treeAlive(pids)) return;
    await sleep(1000);
  }
  throw new Error("server process tree survived SIGKILL - check: ps aux | grep -E 'strata-poly|bin/basalt'");
};

/** Stop one registry server: the union of its port listener and its (possibly still
 *  pre-bind, loading) wrapper. Returns the root pids killed; [] when nothing was running. */
export const stopServer = async (server: LlmServer): Promise<number[]> => {
  const roots = [...new Set([...listeningPids(server.port), ...wrapperPids(server)])];
  if (roots.length === 0) return [];
  await killPids(roots);
  for (let attempt = 0; attempt < 30; attempt += 1) {
    if (listeningPids(server.port).length === 0 && wrapperPids(server).length === 0) {
      try { unlinkSync(pidFile(server)); } catch { /* no pidfile (started by hand) */ }
      return roots;
    }
    await sleep(1000);
  }
  throw new Error(`${server.id} is still running after SIGKILL (port ${server.port}) - check: ps aux | grep -E 'strata-poly|bin/basalt'`);
};

/** Stop every server this registry knows about. Returns the ports that were actually running
 *  (deduplicated: registry entries sharing a port are checked one by one, each by its own
 *  wrapper --config, so a loading second model on the same port is killed too). */
export const stopAll = async (servers: readonly LlmServer[]): Promise<number[]> => {
  const stopped: number[] = [];
  for (const server of servers) {
    if ((await stopServer(server)).length > 0 && !stopped.includes(server.port)) stopped.push(server.port);
  }
  return stopped;
};

const pidFile = (server: LlmServer): string => path.join(RUN_DIR, `server-${server.id}.pid`);

export const startServer = (server: LlmServer): { pid: number; proc: Subprocess; logFile: string } => {
  const python = path.join(server.terminalDir, ".venv", "bin", "python");
  if (!existsSync(python)) {
    throw new Error(server.engine === "basalt"
      ? `missing venv at ${python} - run: cd ${server.terminalDir} && uv sync`
      : `missing venv at ${python} - run ${server.polyStrataRoot}/setup.sh once (it is idempotent and resumes)`);
  }
  if (!existsSync(server.configJson)) {
    throw new Error(server.engine === "basalt"
      ? `${server.id}: missing config ${server.configJson} - check the Basalt install at ${server.terminalDir}`
      : `${server.id}: missing run config ${server.configJson} - run: bun run update:model:${server.id}`);
  }
  if (server.engine === "basalt" && (server.engineBin === undefined || !existsSync(server.engineBin))) {
    throw new Error(`${server.id}: missing engine binary ${server.engineBin ?? "<unset>"} - re-extract the Basalt release into ${server.terminalDir}`);
  }
  if (server.engine === "basalt" && server.cublasLibDir !== undefined && !existsSync(server.cublasLibDir)) {
    throw new Error(`${server.id}: cuBLAS lib dir missing at ${server.cublasLibDir} - re-extract libcublas-linux-x86_64-13.0.2.14-archive into ~/AI/Engines`);
  }
  // Last line of defence against a duplicate (callers stop first, but a check-then-spawn race
  // or a hand-started wrapper must not load the weights a second time into 8 GiB).
  const wrappers = wrapperPids(server);
  if (wrappers.length > 0) {
    throw new Error(`${server.id} is already loading/running (pid ${wrappers[0]}) - run: bun run server:stop, then start again`);
  }
  const listeners = listeningPids(server.port);
  if (listeners.length > 0) {
    throw new Error(`port ${server.port} is already held by pid ${listeners[0]} - run: bun run server:stop, then start again`);
  }
  mkdirSync(RUN_DIR, { recursive: true });
  const logFile = path.join(RUN_DIR, `server-${server.id}.log`);
  const logFd = openSync(logFile, "a");
  // detached:true puts the server in its own session so it outlives this CLI and survives a terminal
  // hangup (SIGHUP) - on Linux that is all the detachment is for; there is no job object and no
  // console window to hide. Stopping is `bun run server:stop` (SIGTERM tree), not closing a window.
  const argv = server.engine === "basalt"
    ? [python, "-m", "serve.server", "--engine-bin", server.engineBin as string, "--config", server.configJson]
    : [python, "serve/server.py", "--engine", "strata", "--config", server.configJson, "--port", String(server.port)];
  // Basalt reads the port from its config's server.port (8080), so no --port is passed; the
  // registry port is still the one every check polls. cuBLAS comes from the user-space redist
  // (no system CUDA install on this box) via LD_LIBRARY_PATH.
  const proc = Bun.spawn(argv, { cwd: server.terminalDir, stdin: "ignore", stdout: logFd, stderr: logFd, detached: true,
    // Python block-buffers stdout to a file; a server killed mid-boot then leaves the log empty and
    // the failure undiagnosable. Unbuffered = every crash reason reaches the log.
    env: { ...process.env, PYTHONUNBUFFERED: "1", ...(server.cublasLibDir !== undefined ? { LD_LIBRARY_PATH: [server.cublasLibDir, process.env.LD_LIBRARY_PATH].filter(Boolean).join(path.delimiter) } : {}) } });
  proc.unref();
  try {
    writeFileSync(pidFile(server), `${proc.pid}\n`);
  } catch {
    // pidfile is a hint for humans; the /proc cmdline scan is the source of truth
  }
  return { pid: proc.pid, proc, logFile };
};

/** Poll the OpenAI-compatible endpoint until it answers. Fail fast with the log tail if the process died.
 *  Liveness is checked against the spawned process, NOT the port: the engine loads for ~a minute and
 *  only then does anything bind :8080, so an unbound port says nothing about the child's health. */
/** Whether a /v1/models payload says the model is actually loaded. Basalt answers 200 while
 *  still loading (data[0].status.value "loading" -> "loaded"); PolyStrata only answers once
 *  up, so an absent status field means ready. Gating on this stops waitReady/serverStatus
 *  reporting a still-loading Basalt as ready (and `switch` skipping a needed spawn). */
const modelsLoaded = (body: { data?: { status?: { value?: string } }[] }): boolean => {
  const value = body.data?.[0]?.status?.value;
  return value === undefined || value === "loaded" || value === "ready";
};

export const waitReady = async (server: LlmServer, proc: Subprocess, logFile: string, timeoutMs = 10 * 60 * 1000): Promise<string> => {
  const deadline = Date.now() + timeoutMs;
  let lastError = "connection refused";
  while (Date.now() < deadline) {
    // Check our own process FIRST: a dead wrapper with another server answering on the
    // shared port must not be reported as ready (it is a bind conflict, not success).
    if (!processAlive(proc)) {
      throw new Error(`server exited during startup (${lastError}) - last log lines:\n${logTail(logFile)}`);
    }
    try {
      const response = await fetch(`${apiBase(server)}/models`, { signal: AbortSignal.timeout(3000) });
      if (response.ok) {
        const body = (await response.json()) as { data?: { id: string; status?: { value?: string } }[] };
        if (!modelsLoaded(body)) {
          lastError = "model loading";
        } else {
          return body.data?.[0]?.id ?? "<unknown>";
        }
      } else {
        lastError = `HTTP ${response.status}`;
      }
    } catch {
      lastError = "connection refused";
    }
    await sleep(2000);
  }
  throw new Error(`server not ready after ${Math.round(timeoutMs / 60000)} min (${lastError}) - last log lines:\n${logTail(logFile)}`);
};

/** exitCode covers a tracked child; the /proc check covers a detached one Bun stopped tracking after unref(). */
const processAlive = (proc: Subprocess): boolean => {
  if (proc.exitCode !== null) return false;
  return pidAlive(proc.pid);
};

const logTail = (logFile: string, lines = 15): string => {
  try {
    const all = readFileSync(logFile, "utf8").trim().split("\n");
    return all.slice(-lines).map((line) => `  | ${line}`).join("\n");
  } catch {
    return `  (no log at ${logFile})`;
  }
};

export const serverStatus = async (server: LlmServer): Promise<ServerStatus> => {
  if (listeningPids(server.port).length === 0) {
    // Nothing bound yet - but a wrapper still loading (pre-bind) is not "stopped".
    return wrapperPids(server).length > 0 ? { state: "loading" } : { state: "stopped" };
  }
  try {
    const response = await fetch(`${apiBase(server)}/models`, { signal: AbortSignal.timeout(3000) });
    if (!response.ok) return { state: "loading" };
    const body = (await response.json()) as { data?: { id: string; status?: { value?: string } }[] };
    if (!modelsLoaded(body)) return { state: "loading" };
    return { state: "ready", modelId: body.data?.[0]?.id ?? "<unknown>" };
  } catch {
    return { state: "loading" };
  }
};

/** Wait for an already-spawned server (one this command did not start, e.g. a second
 *  `server:start` issued while the first is still loading) to become ready. */
export const waitUntilReady = async (server: LlmServer, timeoutMs = 10 * 60 * 1000): Promise<string> => {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const status = await serverStatus(server);
    if (status.state === "ready") return status.modelId;
    if (status.state === "stopped") {
      throw new Error(`${server.id} stopped while waiting for it - last log lines:\n${logTail(path.join(RUN_DIR, `server-${server.id}.log`))}`);
    }
    await sleep(2000);
  }
  throw new Error(`${server.id} not ready after ${Math.round(timeoutMs / 60000)} min - last log lines:\n${logTail(path.join(RUN_DIR, `server-${server.id}.log`))}`);
};

/** Serialize the check-stop-spawn decision of start/stop/restart/switch/context so two
 *  commands cannot both see "stopped" and spawn two servers. The lock is held only for
 *  that decision; waitReady runs unlocked so a `stop` can interrupt a loading server.
 *  A lock left by a killed CLI is reclaimed by pid liveness (pid reuse is ruled out by
 *  requiring the holder's cmdline to look like one of these scripts). */
export const acquireServerLock = (command: string): () => void => {
  mkdirSync(RUN_DIR, { recursive: true });
  const lockFile = path.join(RUN_DIR, "server.lock");
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const fd = openSync(lockFile, "wx");
      writeFileSync(fd, `${process.pid}\n${command}\n`);
      closeSync(fd);
      return () => {
        try { unlinkSync(lockFile); } catch { /* already gone */ }
      };
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
      let holderPid: number | null = null;
      let holderCommand = "";
      try {
        const lines = readFileSync(lockFile, "utf8").split("\n");
        holderPid = Number(lines[0]);
        holderCommand = lines.slice(1).join(" ").trim();
      } catch { /* lock vanished - retry */ }
      const argv = holderPid !== null && Number.isInteger(holderPid) && pidAlive(holderPid) ? cmdlineOf(holderPid) : null;
      if (argv !== null && argv.some((arg) => arg.includes("scripts/"))) {
        throw new Error(`another server command is running (pid ${holderPid}${holderCommand ? `: ${holderCommand}` : ""}) - wait for it to finish, or run: bun run server:stop`);
      }
      try { unlinkSync(lockFile); } catch { /* retry will recreate it */ }
    }
  }
  throw new Error(`could not acquire ${lockFile} - a stale lock may be left by a killed command; remove it and retry`);
};

/** The candidate actually serving right now: ready and answering with its own `opencode.modelId`.
 *  Entries sharing a port are told apart by the served model id, not by the port. Throws with a
 *  fix hint when nothing ready matches a candidate. */
export const currentServer = async (candidates: readonly LlmServer[]): Promise<LlmServer> => {
  let serving: { port: number; modelId: string } | null = null;
  for (const server of candidates) {
    const status = await serverStatus(server);
    if (status.state !== "ready") continue;
    if (status.modelId === server.opencode.modelId) return server;
    serving ??= { port: server.port, modelId: status.modelId };
  }
  if (serving !== null) {
    throw new Error(`port ${serving.port} is serving "${serving.modelId}", which matches no registry model - run: bun run switch <id>`);
  }
  throw new Error("no registry model is serving - run: bun run switch <id>");
};

/** The endpoint of the model being served right now; throws with a fix hint when it is not ready. */
export const readyEndpoint = async (server: LlmServer): Promise<{ base: string; model: string }> => {
  const status = await serverStatus(server);
  if (status.state !== "ready") {
    throw new Error(`${server.id} is ${status.state} on port ${server.port} - run: bun run switch ${server.id}`);
  }
  return { base: apiBase(server), model: status.modelId };
};

/** Fail BEFORE stopping a running server when the model files are not installed.
 *  PolyStrata: read the run config's --model path and require shard 1 and its -00002-of-00002
 *  sibling (the n-gram table is hardlinked into each size folder and a copy tool can break
 *  the link). Basalt: the config's models[].model is a single .basalt file under the install
 *  root - require the file, the engine binary and the venv python. */
export const assertInstalled = (server: LlmServer): void => {
  if (server.engine === "basalt") {
    let config: { models?: { model?: string }[] };
    try {
      config = JSON.parse(readFileSync(server.configJson, "utf8")) as { models?: { model?: string }[] };
    } catch {
      throw new Error(`${server.id}: cannot read config ${server.configJson} - check the Basalt install at ${server.terminalDir}`);
    }
    const relative = config.models?.[0]?.model;
    const modelFile = relative !== undefined ? path.resolve(path.dirname(server.configJson), relative) : undefined;
    if (modelFile === undefined || !existsSync(modelFile)) {
      throw new Error(`${server.id}: model file not found (${relative ?? "config has no models[].model"}) - download Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt into ${path.dirname(server.configJson)}/models/`);
    }
    if (server.engineBin === undefined || !existsSync(server.engineBin)) {
      throw new Error(`${server.id}: engine binary not found (${server.engineBin ?? "<unset>"}) - re-extract the Basalt release into ${server.terminalDir}`);
    }
    const python = path.join(server.terminalDir, ".venv", "bin", "python");
    if (!existsSync(python)) {
      throw new Error(`${server.id}: venv python not found at ${python} - run: cd ${server.terminalDir} && uv sync`);
    }
    return;
  }
  let config: { args?: string[] };
  try {
    config = JSON.parse(readFileSync(server.configJson, "utf8")) as { args?: string[] };
  } catch {
    throw new Error(`${server.id}: cannot read run config ${server.configJson} - run: bun run update:model:${server.id}`);
  }
  const index = config.args?.indexOf("--model") ?? -1;
  const modelFile = index >= 0 ? config.args?.[index + 1] : undefined;
  if (modelFile === undefined || !existsSync(modelFile)) {
    throw new Error(`${server.id}: model file not found (${modelFile ?? "config has no --model"}) - run: bun run update:model:${server.id}`);
  }
  const shardTwo = modelFile.replace(/-\d{5}-of-\d{5}\.gguf$/, "-00002-of-00002.gguf");
  if (!existsSync(shardTwo)) {
    throw new Error(`${server.id}: shard 2 missing (${shardTwo}) - the n-gram table was removed or its hardlink broken; re-run: bun run update:model:${server.id}`);
  }
  try {
    statSync(modelFile);
    statSync(shardTwo);
  } catch (error) {
    throw new Error(`${server.id}: model files unreadable - ${error instanceof Error ? error.message : String(error)}`);
  }
};