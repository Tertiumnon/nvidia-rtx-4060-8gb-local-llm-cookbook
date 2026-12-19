#!/usr/bin/env bun
// model--quality.ts
// Small pass/fail suite for the served model - the local analogue of the B60 cookbook's quality
// harness, minus SSH and Docker: endpoint from the registry, verdicts computed in model--quality.judge,
// one record per run saved in test-results/quality/.
//   bun run test:model:quality                 run the whole task list
//   bun run test:model:quality <id>            run it against a specific registry id
//   --max-tokens=2048   --effort=low|medium|high|off   (effort defaults to low: keeps runs quick)
//
// Output: one PASS/FAIL line per task, a summary count, and a JSON record in test-results/quality/.
// Exit code: 0 when every task passed, 1 on any fail or error - so it works as a gate.

import { appendFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { cli } from "../cli--run/cli--run";
import { resolveServer } from "../model--switch/model--switch.registry";
import { readyEndpoint } from "../server--run/server--run";
import { judge } from "./model--quality.judge";
import { tasks } from "./model--quality.tasks";

const ROOT = path.resolve(import.meta.dir, "../..");

type QualityResult = { task: string; kind: string; status: "pass" | "fail" | "error"; note: string; seconds: number; completionTokens: number | null; promptTokens: number | null };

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

await cli(async (): Promise<void> => {
  const args = Bun.argv.slice(2);
  const server = resolveServer(args.find((arg) => !arg.startsWith("--")));
  const { base, model } = await readyEndpoint(server);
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