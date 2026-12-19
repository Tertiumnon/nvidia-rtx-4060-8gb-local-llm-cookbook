// The only way a command touches an LLM server process on this PC: start it headless (log to .run/),
// stop it (taskkill the listener tree), and ask whether it is ready. Commands stay thin; everything
// about processes, ports and readiness lives here so the behaviour cannot drift between them.
//
// One server owns the GPU at a time on this 8 GiB card: `stopAll` before every start keeps that true.

import { existsSync, mkdirSync, openSync, readFileSync, statSync } from "node:fs";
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

/** Pids of processes LISTENING on the port, parsed from `netstat -ano` (Windows, IPv4+IPv6, deduplicated). */
export const listeningPids = (port: number): number[] => {
  const result = Bun.spawnSync(["netstat", "-ano", "-p", "tcp"]);
  if (!result.success) throw new Error("netstat failed - cannot inspect listening ports");
  const pids = new Set<number>();
  for (const line of result.stdout.toString().split("\n")) {
    const columns = line.trim().split(/\s+/);
    if (columns.length >= 5 && columns[0] === "TCP" && columns[3] === "LISTENING") {
      const address = columns[1];
      if (address.endsWith(`:${port}`) || address.includes(`]:${port}`)) {
        const pid = Number(columns[columns.length - 1]);
        if (Number.isInteger(pid) && pid > 0) pids.add(pid);
      }
    }
  }
  return [...pids];
};

/** Kill the process tree owning the port (the python wrapper AND its strata-poly.exe engine). */
const killPids = async (pids: readonly number[]): Promise<void> => {
  for (const pid of pids) {
    const result = Bun.spawnSync(["taskkill", "/F", "/T", "/PID", String(pid)]);
    const text = result.stdout.toString() + result.stderr.toString();
    // "process not found" means it exited between netstat and taskkill - that is success, not failure.
    if (!result.success && !/not found/i.test(text)) {
      throw new Error(`taskkill /F /T /PID ${pid} failed: ${text.trim()} - try an elevated terminal`);
    }
  }
};

export const stopPort = async (port: number): Promise<number[]> => {
  const pids = listeningPids(port);
  if (pids.length === 0) return [];
  await killPids(pids);
  for (let attempt = 0; attempt < 30; attempt += 1) {
    if (listeningPids(port).length === 0) return pids;
    await sleep(1000);
  }
  throw new Error(`port ${port} is still held after taskkill - a process ignored the kill; check Task Manager`);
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
  const python = path.join(server.terminalDir, ".venv", "Scripts", "python.exe");
  if (!existsSync(python)) {
    throw new Error(`missing venv at ${python} - run D:\\Portable\\PolyStrata\\START-HERE.bat once, or re-run this command after a reboot of the install`);
  }
  if (!existsSync(server.configJson)) {
    throw new Error(`${server.id}: missing run config ${server.configJson} - run: bun run update:model:${server.id}`);
  }
  mkdirSync(RUN_DIR, { recursive: true });
  const logFile = path.join(RUN_DIR, `server-${server.id}.log`);
  const logFd = openSync(logFile, "a");
  // detached:true is what lets the server outlive this CLI: Bun otherwise puts every child in a
  // job object that kills the whole tree when the parent exits (verified empirically - unref() alone
  // is NOT enough on Windows).
  // windowsHide:true tames the side effect: on Windows Bun's detached child gets its OWN console,
  // which pops a visible terminal window on the desktop - and PolyStrata treats a console close as
  // "stop the model" (CTRL_CLOSE_EVENT), so closing that window silently killed the server (seen
  // 2026-12-19). Hidden console: server survives, nothing to close by accident, logs still go to
  // the file descriptor below. Stopping is `bun run server:stop` (taskkill), not closing a window.
  const proc = Bun.spawn([
    python,
    "serve/server.py",
    "--engine",
    "strata",
    "--config",
    server.configJson,
    "--port",
    String(server.port),
  ], { cwd: server.terminalDir, stdin: "ignore", stdout: logFd, stderr: logFd, detached: true, windowsHide: true,
    // Python block-buffers stdout to a file; a server killed mid-boot then leaves the log empty and
    // the failure undiagnosable (seen 2026-12-19). Unbuffered = every crash reason reaches the log.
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

/** exitCode covers a tracked child; tasklist covers a detached one Bun stopped tracking after unref(). */
const processAlive = (proc: Subprocess): boolean => {
  if (proc.exitCode !== null) return false;
  const result = Bun.spawnSync(["tasklist", "/FI", `PID eq ${proc.pid}`]);
  return result.stdout.toString().includes(String(proc.pid));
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

/** The endpoint of the model being served right now; throws with a fix hint when it is not ready. */
export const readyEndpoint = async (server: LlmServer): Promise<{ base: string; model: string }> => {
  const status = await serverStatus(server);
  if (status.state !== "ready") {
    throw new Error(`${server.id} is ${status.state} on port ${server.port} - run: bun run switch ${server.id}`);
  }
  return { base: apiBase(server), model: status.modelId };
};

/** Fail BEFORE stopping a running server when the model files are not installed: read the config's
 *  --model path and require shard 1 and its -00002-of-00002 sibling (hardlinks can be broken by copy tools). */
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
    throw new Error(`${server.id}: shard 2 missing (${shardTwo}) - the n-gram table hardlink was broken; re-run: bun run update:model:${server.id}`);
  }
  try {
    statSync(modelFile);
    statSync(shardTwo);
  } catch (error) {
    throw new Error(`${server.id}: model files unreadable - ${error instanceof Error ? error.message : String(error)}`);
  }
};