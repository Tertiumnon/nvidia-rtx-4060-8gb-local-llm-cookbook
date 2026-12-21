// The only way a command touches an LLM server process on this PC: start it headless (log to .run/),
// stop it (SIGTERM the listener's process tree, SIGKILL stragglers), and ask whether it is ready.
// Commands stay thin; everything about processes, ports and readiness lives here so the behaviour
// cannot drift between them.
//
// One server owns the GPU at a time on this 8 GiB card: `stopAll` before every start keeps that true.

import { existsSync, mkdirSync, openSync, readFileSync, readdirSync, statSync } from "node:fs";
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

/** Pids of processes LISTENING on the port, parsed from `ss -tlnp` (Linux, IPv4+IPv6, deduplicated). */
export const listeningPids = (port: number): number[] => {
  const result = Bun.spawnSync(["ss", "-tlnp"]);
  if (!result.success) throw new Error("ss failed - cannot inspect listening ports");
  const pids = new Set<number>();
  for (const line of result.stdout.toString().split("\n")) {
    const columns = line.trim().split(/\s+/);
    // State Recv-Q Send-Q Local-addr Peer-addr users:(("python",pid=NNN,fd=N))
    if (columns.length < 5 || columns[0] !== "LISTEN") continue;
    if (!columns[3].endsWith(`:${port}`)) continue;
    for (const match of line.matchAll(/pid=(\d+)/g)) {
      const pid = Number(match[1]);
      if (Number.isInteger(pid) && pid > 0) pids.add(pid);
    }
  }
  return [...pids];
};

/** All descendant pids of `pid`, read from /proc - the strata-poly engine is a child of the python
 *  wrapper and sets its own process group, so killing by process group is not enough. */
const descendants = (pid: number): number[] => {
  const found: number[] = [];
  for (const entry of readdirSync("/proc")) {
    if (!/^\d+$/.test(entry)) continue;
    const child = Number(entry);
    try {
      // ppid is field 4 of /proc/<pid>/stat, but comm (field 2) can contain spaces and parentheses:
      // split after the LAST ')' instead of by whitespace.
      const stat = readFileSync(`/proc/${child}/stat`, "utf8");
      const ppid = Number(stat.slice(stat.lastIndexOf(")") + 2).split(" ")[1]);
      if (ppid === pid) found.push(child, ...descendants(child));
    } catch {
      // process exited between readdir and read - it is gone, which is fine
    }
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

/** Kill the process tree owning the port (the python wrapper AND its strata-poly engine): SIGTERM
 *  first so the engine can release VRAM and flush its log, SIGKILL for whatever ignores it. */
const killPids = async (pids: readonly number[]): Promise<void> => {
  for (const pid of pids) signalTree(pid, "SIGTERM");
  for (let attempt = 0; attempt < 30; attempt += 1) {
    if (pids.every((pid) => !pidAlive(pid))) return;
    await sleep(1000);
  }
  for (const pid of pids) signalTree(pid, "SIGKILL");
  for (let attempt = 0; attempt < 10; attempt += 1) {
    if (pids.every((pid) => !pidAlive(pid))) return;
    await sleep(1000);
  }
  throw new Error("port processes survived SIGKILL - check: ps aux | grep strata-poly");
};

export const stopPort = async (port: number): Promise<number[]> => {
  const pids = listeningPids(port);
  if (pids.length === 0) return [];
  await killPids(pids);
  for (let attempt = 0; attempt < 30; attempt += 1) {
    if (listeningPids(port).length === 0) return pids;
    await sleep(1000);
  }
  throw new Error(`port ${port} is still held after SIGKILL - a process ignored the kill; check: ps aux | grep strata`);
};

/** Stop every server this registry knows about. Returns the ports that were actually running. */
export const stopAll = async (servers: readonly LlmServer[]): Promise<number[]> => {
  const stopped: number[] = [];
  for (const server of servers) {
    if ((await stopPort(server.port)).length > 0) stopped.push(server.port);
  }
  return stopped;
};

export const startServer = (server: LlmServer): { pid: number; proc: Subprocess; logFile: string } => {
  const python = path.join(server.terminalDir, ".venv", "bin", "python");
  if (!existsSync(python)) {
    throw new Error(`missing venv at ${python} - run ${server.polyStrataRoot}/setup.sh once (it is idempotent and resumes)`);
  }
  if (!existsSync(server.configJson)) {
    throw new Error(`${server.id}: missing run config ${server.configJson} - run: bun run update:model:${server.id}`);
  }
  mkdirSync(RUN_DIR, { recursive: true });
  const logFile = path.join(RUN_DIR, `server-${server.id}.log`);
  const logFd = openSync(logFile, "a");
  // detached:true puts the server in its own session so it outlives this CLI and survives a terminal
  // hangup (SIGHUP) - on Linux that is all the detachment is for; there is no job object and no
  // console window to hide. Stopping is `bun run server:stop` (SIGTERM tree), not closing a window.
  const proc = Bun.spawn([
    python,
    "serve/server.py",
    "--engine",
    "strata",
    "--config",
    server.configJson,
    "--port",
    String(server.port),
  ], { cwd: server.terminalDir, stdin: "ignore", stdout: logFd, stderr: logFd, detached: true,
    // Python block-buffers stdout to a file; a server killed mid-boot then leaves the log empty and
    // the failure undiagnosable. Unbuffered = every crash reason reaches the log.
    env: { ...process.env, PYTHONUNBUFFERED: "1" } });
  proc.unref();
  return { pid: proc.pid, proc, logFile };
};

/** Poll the OpenAI-compatible endpoint until it answers. Fail fast with the log tail if the process died.
 *  Liveness is checked against the spawned process, NOT the port: the engine loads for ~a minute and
 *  only then does anything bind :8080, so an unbound port says nothing about the child's health. */
export const waitReady = async (server: LlmServer, proc: Subprocess, logFile: string, timeoutMs = 10 * 60 * 1000): Promise<string> => {
  const deadline = Date.now() + timeoutMs;
  let lastError = "connection refused";
  while (Date.now() < deadline) {
    try {
      const response = await fetch(`${apiBase(server)}/models`, { signal: AbortSignal.timeout(3000) });
      if (response.ok) {
        const body = (await response.json()) as { data?: { id: string }[] };
        return body.data?.[0]?.id ?? "<unknown>";
      }
      lastError = `HTTP ${response.status}`;
    } catch {
      lastError = "connection refused";
    }
    if (!processAlive(proc)) {
      throw new Error(`server exited during startup (${lastError}) - last log lines:\n${logTail(logFile)}`);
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
  if (listeningPids(server.port).length === 0) return { state: "stopped" };
  try {
    const response = await fetch(`${apiBase(server)}/models`, { signal: AbortSignal.timeout(3000) });
    if (!response.ok) return { state: "loading" };
    const body = (await response.json()) as { data?: { id: string }[] };
    return { state: "ready", modelId: body.data?.[0]?.id ?? "<unknown>" };
  } catch {
    return { state: "loading" };
  }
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

/** Fail BEFORE stopping a running server when the model files are not installed: read the config's
 *  --model path and require shard 1 and its -00002-of-00002 sibling (the n-gram table is hardlinked
 *  into each size folder and a copy tool can break the link). */
export const assertInstalled = (server: LlmServer): void => {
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