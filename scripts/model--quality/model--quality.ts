#!/usr/bin/env bun
// model--quality.ts
// Small pass/fail suite for the served model - the local analogue of the B60 cookbook's quality
// harness, minus SSH and Docker: endpoint from the registry, verdicts computed here, code tasks
// executed in a throwaway local `bun` subprocess with a timeout (convenience, not a sandbox).
//   bun run test:model:quality                 run the whole task list
//   bun run test:model:quality <id>            run it against a specific registry id
//   --max-tokens=2048   --effort=low|medium|high|off   (effort defaults to low: keeps runs quick)
//
// Output: one PASS/FAIL line per task, a summary count, and a JSON record in test-results/quality/.
// Exit code: 0 when every task passed, 1 on any fail or error - so it works as a gate.

import { mkdtemp, mkdir, writeFile, appendFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { cli } from "../cli--run/cli--run";
import { resolveServer, type LlmServer } from "../model--switch/model--switch.registry";
import { serverStatus } from "../server--run/server--run";
import { tasks, type QualityTask } from "./model--quality.tasks";

const ROOT = path.resolve(import.meta.dir, "../..");
const CODE_TIMEOUT_MS = 15000;

type Verdict = { pass: boolean; note: string };
type QualityResult = { task: string; kind: string; status: "pass" | "fail" | "error"; note: string; seconds: number; completionTokens: number | null; promptTokens: number | null };

// --- API -------------------------------------------------------------------

const apiFor = async (server: LlmServer): Promise<{ base: string; model: string }> => {
  const status = await serverStatus(server);
  if (status.state !== "ready") {
    throw new Error(`${server.id} is ${status.state} on port ${server.port} - run: bun run switch ${server.id}`);
  }
  return { base: `http://127.0.0.1:${server.port}/v1`, model: status.modelId };
};

const ask = async (base: string, model: string, prompt: string, maxTokens: number, effort: string): Promise<{ content: string; promptTokens: number | null; completionTokens: number | null; seconds: number }> => {
  const started = performance.now();
  const body: Record<string, unknown> = { model, messages: [{ role: "user", content: prompt }], max_tokens: maxTokens, temperature: 0 };
  if (effort !== "off") body.reasoning_effort = effort;
  const response = await fetch(`${base}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: "Bearer local" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(300000),
  });
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(`HTTP ${response.status}${response.status === 400 && effort !== "off" ? ` - the server may reject reasoning_effort="${effort}"; retry with --effort=off` : ""} - ${text.slice(0, 200)}`);
  }
  const data = (await response.json()) as {
    choices: { message: { content?: string }; finish_reason?: string }[];
    usage?: { prompt_tokens?: number; completion_tokens?: number };
  };
  const choice = data.choices[0];
  if (choice?.finish_reason === "length") {
    throw new Error("response ended at the token cap - raise --max-tokens");
  }
  return {
    content: choice?.message?.content ?? "",
    promptTokens: data.usage?.prompt_tokens ?? null,
    completionTokens: data.usage?.completion_tokens ?? null,
    seconds: Math.round((performance.now() - started) / 100) / 10,
  };
};

// --- extraction helpers ----------------------------------------------------

/** First balanced {...} or [...] in the text, ignoring brackets inside strings. */
const extractJson = (text: string): string | null => {
  const start = text.search(/[[{]/);
  if (start < 0) return null;
  const open = text[start];
  const close = open === "{" ? "}" : "]";
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < text.length; i += 1) {
    const ch = text[i];
    if (escaped) { escaped = false; continue; }
    if (ch === "\\") { escaped = true; continue; }
    if (ch === '"') { inString = !inString; continue; }
    if (inString) continue;
    if (ch === open) depth += 1;
    else if (ch === close) {
      depth -= 1;
      if (depth === 0) return text.slice(start, i + 1);
    }
  }
  return null;
};

const extractCode = (text: string): string | null => {
  const fenced = /```(?:javascript|js|ts|typescript)?\n([\s\S]*?)```/.exec(text);
  return (fenced?.[1] ?? (/(?:function|const|=>)/.test(text) ? text : null))?.trim() ?? null;
};

const numbersIn = (text: string): number[] => [...text.matchAll(/-?\d+(?:\.\d+)?/g)].map((match) => Number(match[0]));

/** Deep subset match: every key/value in `expected` must appear in `actual` (arrays compared element-wise, extra actual keys allowed). */
const matchesSubset = (actual: unknown, expected: unknown): boolean => {
  if (Array.isArray(expected)) {
    return Array.isArray(actual) && expected.length === actual.length && expected.every((item, i) => matchesSubset(actual[i], item));
  }
  if (expected !== null && typeof expected === "object") {
    if (actual === null || typeof actual !== "object" || Array.isArray(actual)) return false;
    const record = actual as Record<string, unknown>;
    return Object.entries(expected as Record<string, unknown>).every(([key, value]) => key in record && matchesSubset(record[key], value));
  }
  return actual === expected || (typeof actual === "number" && typeof expected === "number" && Math.abs(actual - expected) < 1e-9);
};

// --- verdicts ---------------------------------------------------------------

const runCode = async (task: Extract<QualityTask, { kind: "code" }>, code: string): Promise<Verdict> => {
  const dir = await mkdtemp(path.join(tmpdir(), "quality-"));
  const file = path.join(dir, "check.ts");
  const harness = `${code}\nconst calls = ${JSON.stringify(task.calls)};\nconst expected = ${JSON.stringify(task.expected)};\nconst actual = calls.map((args) => ${task.entry}(...args));\nconsole.log(JSON.stringify({ actual }));\n`;
  await writeFile(file, harness);
  const result = Bun.spawnSync(["bun", "run", file], { cwd: dir, stdin: "ignore", stdout: "pipe", stderr: "pipe", timeout: CODE_TIMEOUT_MS });
  const out = result.stdout.toString().trim();
  if (!result.success) {
    const detail = result.exitCode === null ? `timed out after ${CODE_TIMEOUT_MS / 1000}s` : result.stderr.toString().trim().split("\n").slice(0, 2).join(" | ").slice(0, 200);
    return { pass: false, note: `code did not run cleanly: ${detail}` };
  }
  try {
    const { actual } = JSON.parse(out) as { actual: unknown[] };
    const pass = JSON.stringify(actual) === JSON.stringify(task.expected);
    return pass
      ? { pass: true, note: `all ${task.calls.length} cases matched` }
      : { pass: false, note: `got ${JSON.stringify(actual).slice(0, 160)}, expected ${JSON.stringify(task.expected)}` };
  } catch {
    return { pass: false, note: `code printed no JSON result: ${out.slice(0, 160) || "(nothing)"}` };
  }
};

const judge = async (task: QualityTask, content: string): Promise<Verdict> => {
  switch (task.kind) {
    case "number": {
      const numbers = numbersIn(content);
      const last = numbers.at(-1);
      return last === task.expect
        ? { pass: true, note: `answer ${last}` }
        : { pass: false, note: `last number ${last ?? "none"} in "${content.slice(0, 120)}", expected ${task.expect}` };
    }
    case "numbers": {
      const got = numbersIn(content);
      return matchesSubset(got, task.expect)
        ? { pass: true, note: `list ${JSON.stringify(got)}` }
        : { pass: false, note: `got ${JSON.stringify(got)}, expected ${JSON.stringify(task.expect)}` };
    }
    case "json": {
      const raw = extractJson(content);
      if (raw === null) return { pass: false, note: `no JSON found in "${content.slice(0, 120)}"` };
      try {
        const parsed = JSON.parse(raw) as unknown;
        return matchesSubset(parsed, task.expect)
          ? { pass: true, note: "JSON matched" }
          : { pass: false, note: `JSON did not match: ${raw.slice(0, 200)}` };
      } catch (error) {
        return { pass: false, note: `JSON invalid: ${error instanceof Error ? error.message : String(error)}` };
      }
    }
    case "code": {
      const code = extractCode(content);
      if (code === null) return { pass: false, note: `no code found in "${content.slice(0, 120)}"` };
      return runCode(task, code);
    }
  }
};

// --- main -------------------------------------------------------------------

await cli(async (): Promise<void> => {
  const args = Bun.argv.slice(2);
  const server = resolveServer(args.find((arg) => !arg.startsWith("--")));
  const { base, model } = await apiFor(server);
  const maxTokens = Number(args.find((arg) => arg.startsWith("--max-tokens="))?.slice("--max-tokens=".length) ?? 1536);
  const effort = args.find((arg) => arg.startsWith("--effort="))?.slice("--effort=".length) ?? "low";
  if (!Number.isFinite(maxTokens) || maxTokens < 1) throw new Error("--max-tokens must be a positive number");
  if (!["off", "low", "medium", "high"].includes(effort)) throw new Error(`--effort must be off|low|medium|high, got "${effort}"`);

  console.log(`=== Quality suite: ${model} (effort ${effort}, max-tokens ${maxTokens}, temp 0) ===\n`);
  const results: QualityResult[] = [];
  for (const task of tasks) {
    const result: QualityResult = { task: task.id, kind: task.kind, status: "error", note: "", seconds: 0, completionTokens: null, promptTokens: null };
    try {
      const reply = await ask(base, model, task.prompt, maxTokens, effort);
      result.promptTokens = reply.promptTokens;
      result.completionTokens = reply.completionTokens;
      result.seconds = reply.seconds;
      const verdict = await judge(task, reply.content);
      result.status = verdict.pass ? "pass" : "fail";
      result.note = verdict.note;
    } catch (error) {
      result.note = error instanceof Error ? error.message : String(error);
    }
    results.push(result);
    console.log(`${result.status.toUpperCase().padEnd(4)} ${task.id.padEnd(14)} ${result.kind.padEnd(8)} ${String(result.seconds).padStart(5)}s tok=${result.completionTokens ?? "?"}  ${result.note}`);
  }

  const passed = results.filter((r) => r.status === "pass").length;
  const failed = results.filter((r) => r.status === "fail").length;
  const errored = results.filter((r) => r.status === "error").length;
  console.log(`\n${passed} pass, ${failed} fail, ${errored} error`);

  const timestamp = new Date().toISOString();
  const dir = path.join(ROOT, "test-results", "quality");
  await mkdir(dir, { recursive: true });
  const file = path.join(dir, `${timestamp.replace(/[:.]/g, "-")}.json`);
  await writeFile(file, `${JSON.stringify({ timestamp, endpoint: base, model, effort, maxTokens, temperature: 0, results }, null, 2)}\n`);
  await appendFile(path.join(ROOT, "test-results", "runs.jsonl"), `${JSON.stringify({ time: timestamp, test: "quality", endpoint: base, model, effort, maxTokens, passed, failed, errored })}\n`);
  console.log(`Saved: ${file}`);
  if (failed + errored > 0) process.exitCode = 1;
});