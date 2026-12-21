#!/usr/bin/env bun
// model--test.ts
// Speed & latency benchmark against the model serving right now - no .env, no SSH:
// the endpoint and model come from the registry entry and /v1/models.
//   bun run test:model:speed            benchmark the currently selected (serving) model
//   bun run test:model:speed <id>       benchmark a specific registry id (must be serving)
//   bun run test:model:speed <id> 64k   start <id> at 64k, benchmark it, restore the original tuning
//   bun run test:model:speed <id> --context 64k   (same, flag form; also --context=64k)
//   bun run test:model:speed --all-contexts <id>
//                                      restart at each registry context (32k, 64k, 128k for
//                                      qwen4-iq3xxs) and benchmark each, then restore the
//                                      original tuning - one row per context in test-results.md
//   bun run test:model:speed --contexts 32k,64k,128k   (subset of --all-contexts)
//   SPEED_TEST_ITERATIONS=5 bun run test:model:speed   (also _MAX_TOKENS, _TEMPERATURE, _PROMPT,
//                                                       _PREFILL_FRACTION for the long probe)
//
// Per measured run: time to first token (TTFT, first reasoning OR content token), generation
// throughput (server-reported usage tokens / time after TTFT), overall throughput, and a prefill
// probe (long UUID-prefixed prompt so the engine's prompt cache cannot cheat the number). In sweep
// mode the probe fills SPEED_TEST_PREFILL_FRACTION (default 1/4) of the context under test, so the
// three contexts pay for a prompt that actually grows their KV cache; single mode keeps the short
// probe. Reasoning tokens count toward throughput - this model thinks before answering.
// Results: JSON per run + test-results/test-results.md table + test-results/runs.jsonl. Sweep mode
// also writes one combined JSON with every context's summary.

import { appendFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { cli } from "../cli--run/cli--run";
import { resolveServer, servers, type ContextChoice, type LlmServer } from "../model--switch/model--switch.registry";
import { describeTuning, formatContext, parseContext, readTuning, sameTuning, writeTuning, type EngineTuning } from "../context--set/context--state";
import { setupOpencode } from "../opencode--setup/opencode--setup";
import { setupPi } from "../pi--setup/pi--setup";
import { apiBase, assertInstalled, currentServer, readyEndpoint, serverStatus, startServer, stopAll, waitReady } from "../server--run/server--run";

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

type PrefillResult = { tokens: number; tokensPerSec: number; serverTimed: boolean };

type BenchmarkSummary = { ttftMs: number; decodeTokensPerSec: number; totalTokensPerSec: number; prefillTokensPerSec: number };

type BenchmarkOutcome = { runs: RunResult[]; summary: BenchmarkSummary; prefill: PrefillResult };

type BenchmarkOptions = { iterations: number; maxTokens: number; temperature: number; prompt: string; warmup: boolean };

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

/** A UUID prefix defeats the engine's prompt cache, so this measures raw prompt processing.
 *  `targetTokens` scales the filler: the short probe for single mode, a fraction of the context
 *  under test for the sweep (a 32k probe would never stress a 128k cache). */
const prefillProbe = async (base: string, model: string, targetTokens: number): Promise<PrefillResult> => {
  const unit = "The quick brown fox jumps over the lazy dog. The model should read this entire sentence carefully.\n";
  const prompt = `${crypto.randomUUID()} Read this text, then reply READY.\n${unit.repeat(Math.max(1, Math.ceil((targetTokens * 4) / unit.length)))}`;
  const result = await runCompletion(base, model, prompt, 16, 0, 600000);
  const tokens = result.promptTokens ?? Math.round(prompt.length / 4);
  const ms = result.promptMs ?? result.ttftMs;
  return { tokens, tokensPerSec: tokens / (ms / 1000), serverTimed: result.promptMs !== null };
};

const benchmark = async (base: string, model: string, label: string, opts: BenchmarkOptions, prefillTargetTokens: number): Promise<BenchmarkOutcome> => {
  console.log(`\n=== Speed test: ${label} ===`);
  console.log(`Endpoint: ${base}  Model: ${model}`);
  console.log(`Iterations: ${opts.iterations}${opts.warmup ? " (+1 warm-up)" : ""}  Max tokens: ${opts.maxTokens}  Temp: ${opts.temperature}\n`);

  const runs: RunResult[] = [];
  if (opts.warmup) {
    try {
      printRun("warm-up", 0, await runCompletion(base, model, opts.prompt, opts.maxTokens, opts.temperature, 120000));
    } catch (error) {
      console.log(`  [warm-up] failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  for (let i = 1; i <= opts.iterations; i += 1) {
    try {
      const result = await runCompletion(base, model, opts.prompt, opts.maxTokens, opts.temperature, 120000);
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

  const prefill = await prefillProbe(base, model, prefillTargetTokens);
  console.log(`  Prefill        : ${fmt(prefill.tokensPerSec)} tok/s (${prefill.serverTimed ? "server timing" : "TTFT estimate*"}, ${prefill.tokens} tokens)`);
  return { runs, summary: { ttftMs: ttft.avg, decodeTokensPerSec: gen.avg, totalTokensPerSec: total.avg, prefillTokensPerSec: prefill.tokensPerSec }, prefill };
};

const appendMarkdownRow = async (timestamp: string, base: string, model: string, outcome: BenchmarkOutcome, contextLabel: string, file: string): Promise<void> => {
  const table = path.join(ROOT, "test-results", "test-results.md");
  try {
    await appendFile(table, "");
  } catch {
    await writeFile(table, "# Model test results\n\nPrefill marked with * uses a TTFT estimate instead of server timing. Decode and TTFT are averages of measured runs.\n\n| Timestamp (UTC) | Model | Endpoint | Prefill tok/s | TTFT ms | Decode tok/s | Overall tok/s | Details |\n|---|---|---|---:|---:|---:|---:|---|\n");
  }
  await appendFile(table, `| ${timestamp} | ${model}${contextLabel} | ${base} | ${fmt(outcome.prefill.tokensPerSec)}${outcome.prefill.serverTimed ? "" : "*"} | ${fmt(outcome.summary.ttftMs, 0)} | ${fmt(outcome.summary.decodeTokensPerSec)} | ${fmt(outcome.summary.totalTokensPerSec)} | [JSON](./${model}/${path.basename(file)}) |\n`);
};

const saveOutcome = async (
  model: string, base: string, outcome: BenchmarkOutcome, settings: Record<string, unknown>, fileSuffix: string,
): Promise<string> => {
  const timestamp = new Date().toISOString();
  const folder = path.join(ROOT, "test-results", model.replace(/[^A-Za-z0-9._-]+/g, "_"));
  const file = path.join(folder, `${timestamp.replace(/[:.]/g, "-")}${fileSuffix}.json`);
  await mkdir(folder, { recursive: true });
  await writeFile(file, `${JSON.stringify({ timestamp, endpoint: base, model, settings, summary: outcome.summary, prefill: outcome.prefill, runs: outcome.runs }, null, 2)}\n`);
  await appendMarkdownRow(timestamp, base, model, outcome, typeof settings.context === "string" ? ` (${settings.context})` : "", file);
  await appendFile(path.join(ROOT, "test-results", "runs.jsonl"), `${JSON.stringify({ time: timestamp, test: "speed", endpoint: base, model, settings, summary: outcome.summary })}\n`);
  console.log(`\nSaved: ${file}`);
  return file;
};

/** Union of every registry choice's extra flags, so writing one tuning removes another's flags. */
const knownFlagsOf = (server: LlmServer): string[] => {
  const flags: string[] = [];
  for (const choice of server.contexts) for (const flag of choice.flags ?? []) if (!flags.includes(flag.flag)) flags.push(flag.flag);
  return flags;
};

const tuningOf = (choice: ContextChoice): EngineTuning => ({
  maxContext: choice.tokens, kv: choice.kv ?? null, blockCache: choice.blockCache ?? false, stageAbove: choice.stageAbove ?? null, extras: choice.flags ?? [],
});

/** Make `tuning` the live one: no-op when the config already says so and the right model is ready;
 *  otherwise rewrite the run config (args only), restart, and sync opencode + pi - same order as
 *  `bun run context`, but importable so the sweep can loop it without shelling out. */
const applyTuning = async (server: LlmServer, tuning: EngineTuning, knownFlags: readonly string[]): Promise<void> => {
  const status = await serverStatus(server);
  const current = await readTuning(server.configJson, knownFlags);
  if (sameTuning(current, tuning) && status.state === "ready" && status.modelId === server.opencode.modelId) return;
  if (!sameTuning(current, tuning)) {
    await writeTuning(server.configJson, tuning, knownFlags);
    console.log(`tuning: ${describeTuning(current)} -> ${describeTuning(tuning)} (run config rewritten)`);
  }
  const stopped = await stopAll(servers);
  if (stopped.length > 0) console.log(`stopped: port(s) ${stopped.join(", ")}`);
  const { proc, logFile } = startServer(server);
  console.log(`starting ${server.id} at ${describeTuning(tuning)} - 1-3 min ...`);
  console.log(`log: ${logFile}`);
  const modelId = await waitReady(server, proc, logFile);
  const { file } = await setupOpencode(server, tuning.maxContext);
  const pi = await setupPi(server, tuning.maxContext);
  console.log(`ready: ${apiBase(server)}  (model ${modelId}, context ${formatContext(tuning.maxContext)})`);
  console.log(`opencode synced: ${file}`);
  console.log(`pi synced: ${pi.modelsFile}`);
};

const parseContextsArg = (raw: string, server: LlmServer): ContextChoice[] => {
  const tokens = raw.split(",").map((part) => parseContext(part));
  const choices: ContextChoice[] = [];
  for (const token of tokens) {
    const choice = server.contexts.find((entry) => entry.tokens === token);
    if (choice === undefined) {
      throw new Error(`${formatContext(token)} is not an allowed context for ${server.id} - allowed: ${server.contexts.map((entry) => describeTuning(tuningOf(entry))).join(", ")}`);
    }
    choices.push(choice);
  }
  return [...new Set(choices)].sort((a, b) => a.tokens - b.tokens);
};

/** `--flag value` / `--flag=value` value, or undefined when the flag is absent. Missing value = fail fast. */
const flagValue = (args: readonly string[], name: string): string | undefined => {
  const index = args.findIndex((arg) => arg === name || arg.startsWith(`${name}=`));
  if (index < 0) return undefined;
  if (args[index].includes("=")) return args[index].slice(args[index].indexOf("=") + 1);
  const value = args[index + 1];
  if (value === undefined || value.startsWith("--")) throw new Error(`${name} needs a value, e.g. ${name} 64k`);
  return value;
};

/** Positionals with flag values removed: `test:model:speed <id> [--context] 64k`. */
const positionals = (args: readonly string[]): string[] => {
  const consumed = new Set<number>();
  for (const name of ["--context", "--contexts"]) {
    const index = args.findIndex((arg) => arg === name || arg.startsWith(`${name}=`));
    if (index >= 0) { consumed.add(index); if (!args[index].includes("=")) consumed.add(index + 1); }
  }
  return args.filter((arg, index) => !arg.startsWith("--") && !consumed.has(index));
};

/** A positional is a context size when it parses as one and is not a registry id (ids win). */
const asContext = (value: string): number | null => {
  if (servers.some((server) => server.id === value)) return null;
  try { return parseContext(value); } catch { return null; }
};

await cli(async (): Promise<void> => {
  const args = Bun.argv.slice(2);
  const allContexts = args.includes("--all-contexts");
  const contextsRaw = flagValue(args, "--contexts");
  const contextRaw = flagValue(args, "--context");
  if (allContexts && (contextsRaw !== undefined || contextRaw !== undefined)) {
    throw new Error("--all-contexts takes no --context/--contexts - pick one form");
  }
  if (contextsRaw !== undefined && contextRaw !== undefined) {
    throw new Error("--context and --contexts are mutually exclusive");
  }
  const positionalsList = positionals(args);
  if (positionalsList.length > 2) {
    throw new Error(`too many arguments (${positionalsList.join(" ")}) - usage: test:model:speed [<id>] [<context>] [--context <size> | --contexts <a,b> | --all-contexts]`);
  }
  // Positionals are order-independent: the registry id and a context size, in either order.
  const positionalId = positionalsList.find((value) => servers.some((server) => server.id === value));
  const positionalContext = positionalsList.find((value) => asContext(value) !== null);
  if (positionalContext !== undefined && contextRaw !== undefined) {
    throw new Error("context given twice - use one positional context or --context, not both");
  }
  for (const value of positionalsList) {
    if (!servers.some((server) => server.id === value) && asContext(value) === null) {
      throw new Error(`"${value}" is neither a model id (${servers.map((server) => server.id).join(", ")}) nor a context size (e.g. 32k, 64k, 128k)`);
    }
  }
  // Selecting a model + context starts/restarts that model itself, so it only needs a registry
  // entry (id required when more than one exists); no selection benchmarks whatever is serving.
  const selecting = allContexts || contextsRaw !== undefined || contextRaw !== undefined || positionalContext !== undefined;
  const server = positionalId !== undefined ? resolveServer(positionalId) : selecting ? resolveServer(undefined) : await currentServer(servers);
  const iterations = Math.max(1, Math.round(envNumber("SPEED_TEST_ITERATIONS", 3)));
  const maxTokens = Math.max(1, envNumber("SPEED_TEST_MAX_TOKENS", 256));
  const temperature = envNumber("SPEED_TEST_TEMPERATURE", 0.7);
  const prompt = Bun.env.SPEED_TEST_PROMPT || "Write a concise JavaScript function that sorts unique numbers.";
  const warmup = !args.includes("--no-warmup");
  const opts: BenchmarkOptions = { iterations, maxTokens, temperature, prompt, warmup };

  if (!selecting) {
    const { base, model } = await readyEndpoint(server);
    if (model !== server.opencode.modelId) {
      throw new Error(`${server.id} is not the model serving on port ${server.port} ("${model}" is) - run: bun run switch ${server.id}`);
    }
    const current = await readTuning(server.configJson, knownFlagsOf(server));
    const outcome = await benchmark(base, model, server.label, opts, 2400);
    await saveOutcome(model, base, outcome, { prompt, iterations, maxTokens, temperature, context: describeTuning(current) }, "");
    return;
  }

  // One selected context or a sweep: same loop (a single choice just has no comparison table).
  const singleContext = contextRaw ?? positionalContext;

  assertInstalled(server); // before any stop: a broken install must never take down a healthy server
  const choices = singleContext !== undefined ? parseContextsArg(singleContext, server) : contextsRaw !== undefined ? parseContextsArg(contextsRaw, server) : [...server.contexts].sort((a, b) => a.tokens - b.tokens);
  if (choices.length === 0) throw new Error(`${server.id} has no contexts in the registry`);
  const prefillFraction = envNumber("SPEED_TEST_PREFILL_FRACTION", 0.25);
  if (prefillFraction <= 0 || prefillFraction > 1) throw new Error(`SPEED_TEST_PREFILL_FRACTION must be in (0, 1], got ${prefillFraction}`);
  const knownFlags = knownFlagsOf(server);
  const original = await readTuning(server.configJson, knownFlags);
  console.log(`\n=== Speed test at ${choices.length === 1 ? formatContext(choices[0].tokens) : "all contexts"}: ${server.label} ===`);
  console.log(`Contexts: ${choices.map((choice) => describeTuning(tuningOf(choice))).join(", ")}`);
  console.log(`Prefill probe: ${prefillFraction * 100}% of each context (UUID-prefixed, cache-defeating)`);
  console.log(`Original tuning (${describeTuning(original)}) will be restored at the end.\n`);

  type ContextOutcome = { choice: ContextChoice; tuning: string; outcome: BenchmarkOutcome; file: string };
  const results: ContextOutcome[] = [];
  try {
    for (const choice of choices) {
      try {
        await applyTuning(server, tuningOf(choice), knownFlags);
        const { base, model } = await readyEndpoint(server);
        if (model !== server.opencode.modelId) throw new Error(`${server.id} is not the model serving on port ${server.port} ("${model}" is)`);
        const outcome = await benchmark(base, model, `${server.label} - ${describeTuning(tuningOf(choice))}`, opts, Math.round(choice.tokens * prefillFraction));
        const file = await saveOutcome(model, base, outcome, { prompt, iterations, maxTokens, temperature, context: describeTuning(tuningOf(choice)) }, `-${formatContext(choice.tokens).replace(".", "_")}`);
        results.push({ choice, tuning: describeTuning(tuningOf(choice)), outcome, file });
      } catch (error) {
        console.error(`  [${formatContext(choice.tokens)}] FAILED: ${error instanceof Error ? error.message : String(error)}`);
      }
    }
  } finally {
    const now = await readTuning(server.configJson, knownFlags).catch(() => null);
    if (now !== null && !sameTuning(now, original)) {
      try {
        await applyTuning(server, original, knownFlags);
      } catch (error) {
        console.error(`restore of original tuning (${describeTuning(original)}) failed: ${error instanceof Error ? error.message : String(error)}`);
      }
    }
  }
  if (results.length === 0) throw new Error("all contexts failed - is the model installed? try: bun run switch:list");
  if (results.length === 1) return; // a single selected context: saveOutcome already recorded it

  console.log("\n=== Comparison (measured averages) ===");
  for (const result of results) {
    console.log(`${result.tuning.padEnd(90)} TTFT ${fmt(result.outcome.summary.ttftMs, 0)} ms | decode ${fmt(result.outcome.summary.decodeTokensPerSec)} tok/s | overall ${fmt(result.outcome.summary.totalTokensPerSec)} tok/s | prefill ${fmt(result.outcome.summary.prefillTokensPerSec)} tok/s (${result.outcome.prefill.tokens} tokens)`);
  }
  const timestamp = new Date().toISOString();
  const folder = path.join(ROOT, "test-results", server.opencode.modelId.replace(/[^A-Za-z0-9._-]+/g, "_"));
  const combined = path.join(folder, `${timestamp.replace(/[:.]/g, "-")}-all-contexts.json`);
  await mkdir(folder, { recursive: true });
  await writeFile(combined, `${JSON.stringify({ timestamp, model: server.opencode.modelId, settings: { iterations, maxTokens, temperature, prefillFraction, contexts: choices.map((choice) => choice.tokens) }, contexts: results.map(({ choice, tuning, outcome, file }) => ({ tokens: choice.tokens, tuning, summary: outcome.summary, prefill: outcome.prefill, file })) }, null, 2)}\n`);
  console.log(`\nSaved: ${combined}`);
});
