#!/usr/bin/env bun
// model--test.ts
// Speed & latency benchmark against the model serving right now - no .env, no SSH:
// the endpoint and model come from the registry entry and /v1/models.
//   bun run test:model:speed            benchmark the currently selected (serving) model
//   bun run test:model:speed <id>       benchmark a specific registry id (must be serving)
//   SPEED_TEST_ITERATIONS=5 bun run test:model:speed   (also _MAX_TOKENS, _TEMPERATURE, _PROMPT)
//
// Per measured run: time to first token (TTFT, first reasoning OR content token), generation
// throughput (server-reported usage tokens / time after TTFT), overall throughput, and a prefill
// probe (long UUID-prefixed prompt so the engine's prompt cache cannot cheat the number).
// Reasoning tokens count toward throughput - this model thinks before answering.
// Results: JSON per run + test-results/test-results.md table + test-results/runs.jsonl.

import { appendFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { cli } from "../cli--run/cli--run";
import { resolveServer, servers } from "../model--switch/model--switch.registry";
import { currentServer, readyEndpoint } from "../server--run/server--run";

const ROOT = path.resolve(import.meta.dir, "../..");

type RunResult = {
  model: string;
  promptTokens: number | null;
  completionTokens: number | null;
  estTokens: number;
  ttftMs: number;
  totalMs: number;
  genTokensPerSec: number;
  overallTokensPerSec: number;
  promptMs: number | null;
  outputPreview: string;
};

const fmt = (n: number, digits = 2): string => n.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });

const stats = (values: readonly number[]): { min: number; avg: number; max: number } => {
  if (values.length === 0) return { min: 0, avg: 0, max: 0 };
  return { min: Math.min(...values), avg: values.reduce((a, b) => a + b, 0) / values.length, max: Math.max(...values) };
};

/** An optional numeric test knob: missing = fallback, present but not a number = fail fast. */
const envNumber = (name: string, fallback: number): number => {
  const raw = Bun.env[name];
  if (raw === undefined) return fallback;
  const value = Number(raw);
  if (!Number.isFinite(value)) throw new Error(`${name} must be a number, got "${raw}"`);
  return value;
};

/** One streamed chat completion: TTFT on the first reasoning/content delta, usage from the final chunk. */
const runCompletion = async (base: string, model: string, prompt: string, maxTokens: number, temperature: number, timeoutMs: number): Promise<RunResult> => {
  const started = performance.now();
  let firstTokenAt: number | null = null;
  let content = "";
  let reasoning = "";
  let promptTokens: number | null = null;
  let completionTokens: number | null = null;
  let promptMs: number | null = null;

  const response = await fetch(`${base}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: "Bearer local" },
    body: JSON.stringify({ model, messages: [{ role: "user", content: prompt }], max_tokens: maxTokens, temperature, stream: true, stream_options: { include_usage: true } }),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok || response.body === null) {
    const body = await response.text().catch(() => "");
    throw new Error(`POST /chat/completions failed: HTTP ${response.status} - ${body.slice(0, 300)}`);
  }

  const decoder = new TextDecoder();
  let buffer = "";
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline: number;
    while ((newline = buffer.indexOf("\n")) !== -1) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") continue;
      try {
        const chunk = JSON.parse(payload) as {
          choices?: { delta?: { content?: string; reasoning_content?: string } }[];
          usage?: { prompt_tokens?: number; completion_tokens?: number };
          timings?: { prompt_ms?: number };
        };
        const delta = chunk.choices?.[0]?.delta;
        if (delta?.content || delta?.reasoning_content) {
          firstTokenAt ??= performance.now();
          content += delta.content ?? "";
          reasoning += delta.reasoning_content ?? "";
        }
        if (chunk.usage) {
          promptTokens = chunk.usage.prompt_tokens ?? promptTokens;
          completionTokens = chunk.usage.completion_tokens ?? completionTokens;
        }
        if (typeof chunk.timings?.prompt_ms === "number" && chunk.timings.prompt_ms > 0) promptMs = chunk.timings.prompt_ms;
      } catch {
        // keep-alive or partial line - ignore
      }
    }
  }

  const totalMs = performance.now() - started;
  // firstTokenAt is a raw performance.now() stamp - TTFT is the delay, not the stamp.
  const ttftMs = firstTokenAt === null ? totalMs : firstTokenAt - started;
  const estTokens = content.trim().split(/\s+/).filter(Boolean).length + reasoning.trim().split(/\s+/).filter(Boolean).length;
  const tokens = completionTokens ?? estTokens;
  return {
    model, promptTokens, completionTokens, estTokens: tokens, ttftMs, totalMs, promptMs,
    genTokensPerSec: tokens / (Math.max(totalMs - ttftMs, 1) / 1000),
    overallTokensPerSec: tokens / (totalMs / 1000),
    outputPreview: content.slice(0, 120).replace(/\s+/g, " ").trim(),
  };
};

const printRun = (label: string, i: number, r: RunResult): void => {
  const tokens = r.completionTokens !== null ? `${r.completionTokens} tok` : `${r.estTokens} tok (est)`;
  console.log(`  [${label}] run ${i}: TTFT ${fmt(r.ttftMs, 0)}ms | ${fmt(r.genTokensPerSec)} tok/s (gen) | ${fmt(r.overallTokensPerSec)} tok/s (total) | ${tokens} | ${fmt(r.totalMs, 0)}ms`);
};

await cli(async (): Promise<void> => {
  const args = Bun.argv.slice(2);
  const requestedId = args.find((arg) => !arg.startsWith("--"));
  const server = requestedId === undefined ? await currentServer(servers) : resolveServer(requestedId);
  const { base, model } = await readyEndpoint(server);
  if (model !== server.opencode.modelId) {
    throw new Error(`${server.id} is not the model serving on port ${server.port} ("${model}" is) - run: bun run switch ${server.id}`);
  }
  const iterations = Math.max(1, envNumber("SPEED_TEST_ITERATIONS", 3));
  const maxTokens = Math.max(1, envNumber("SPEED_TEST_MAX_TOKENS", 256));
  const temperature = envNumber("SPEED_TEST_TEMPERATURE", 0.7);
  const prompt = Bun.env.SPEED_TEST_PROMPT || "Write a concise JavaScript function that sorts unique numbers.";

  console.log(`\n=== Speed test: ${server.label} ===`);
  console.log(`Endpoint: ${base}  Model: ${model}`);
  console.log(`Iterations: ${iterations}${args.includes("--no-warmup") ? "" : " (+1 warm-up)"}  Max tokens: ${maxTokens}  Temp: ${temperature}\n`);

  const runs: RunResult[] = [];
  if (!args.includes("--no-warmup")) {
    try {
      printRun("warm-up", 0, await runCompletion(base, model, prompt, maxTokens, temperature, 120000));
    } catch (error) {
      console.log(`  [warm-up] failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  for (let i = 1; i <= iterations; i += 1) {
    try {
      const result = await runCompletion(base, model, prompt, maxTokens, temperature, 120000);
      runs.push(result);
      printRun("measured", i, result);
    } catch (error) {
      console.log(`  [measured] run ${i} failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  if (runs.length === 0) throw new Error("all runs failed - is the server healthy? try: bun run switch:list");

  const ttft = stats(runs.map((r) => r.ttftMs));
  const gen = stats(runs.map((r) => r.genTokensPerSec));
  const total = stats(runs.map((r) => r.overallTokensPerSec));
  console.log("\nSummary (measured runs):");
  console.log(`  TTFT           : min ${fmt(ttft.min, 0)} | avg ${fmt(ttft.avg, 0)} | max ${fmt(ttft.max, 0)} ms`);
  console.log(`  Gen throughput : min ${fmt(gen.min)} | avg ${fmt(gen.avg)} | max ${fmt(gen.max)} tok/s`);
  console.log(`  Overall        : min ${fmt(total.min)} | avg ${fmt(total.avg)} | max ${fmt(total.max)} tok/s`);

  // Prefill probe: a UUID prefix defeats the engine's prompt cache, so this measures raw prompt processing.
  const prefillPrompt = `${crypto.randomUUID()} Read this text, then reply READY.\n${"The quick brown fox jumps over the lazy dog. The model should read this entire sentence carefully.\n".repeat(48)}`;
  const prefill = await runCompletion(base, model, prefillPrompt, 16, 0, 120000);
  const prefillTokens = prefill.promptTokens ?? Math.round(prefillPrompt.length / 4);
  const prefillMs = prefill.promptMs ?? prefill.ttftMs;
  const prefillTokS = prefillTokens / (prefillMs / 1000);
  console.log(`  Prefill        : ${fmt(prefillTokS)} tok/s (${prefill.promptMs === null ? "TTFT estimate*" : "server timing"}, ${prefillTokens} tokens)`);

  const timestamp = new Date().toISOString();
  const summary = { ttftMs: ttft.avg, decodeTokensPerSec: gen.avg, totalTokensPerSec: total.avg, prefillTokensPerSec: prefillTokS };
  const folder = path.join(ROOT, "test-results", model.replace(/[^A-Za-z0-9._-]+/g, "_"));
  const file = path.join(folder, `${timestamp.replace(/[:.]/g, "-")}.json`);
  await mkdir(folder, { recursive: true });
  await writeFile(file, `${JSON.stringify({ timestamp, endpoint: base, model, settings: { prompt, iterations, maxTokens, temperature }, summary, runs }, null, 2)}\n`);
  const table = path.join(ROOT, "test-results", "test-results.md");
  try {
    await appendFile(table, "");
  } catch {
    await writeFile(table, "# Model test results\n\nPrefill marked with * uses a TTFT estimate instead of server timing. Decode and TTFT are averages of measured runs.\n\n| Timestamp (UTC) | Model | Endpoint | Prefill tok/s | TTFT ms | Decode tok/s | Overall tok/s | Details |\n|---|---|---|---:|---:|---:|---:|---|\n");
  }
  await appendFile(table, `| ${timestamp} | ${model} | ${base} | ${fmt(prefillTokS)}${prefill.promptMs === null ? "*" : ""} | ${fmt(ttft.avg, 0)} | ${fmt(gen.avg)} | ${fmt(total.avg)} | [JSON](./${model}/${path.basename(file)}) |\n`);
  await appendFile(path.join(ROOT, "test-results", "runs.jsonl"), `${JSON.stringify({ time: timestamp, test: "speed", endpoint: base, model, settings: { iterations, maxTokens, temperature }, summary })}\n`);
  console.log(`\nSaved: ${file}`);
});