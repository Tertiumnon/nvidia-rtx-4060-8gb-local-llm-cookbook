// Verdicts for `bun run test:model:quality`: how each task kind is checked - extraction helpers
// (JSON / code / numbers), the deep-subset matcher, and the per-kind judge. Every verdict is
// deterministic - no LLM judge, no fuzzy grading. Code tasks run the model's reply in a throwaway
// local `bun` subprocess with a timeout - convenience, not a security sandbox.

import { mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import type { QualityTask } from "./model--quality.tasks";

const CODE_TIMEOUT_MS = 15000;

type Verdict = { pass: boolean; note: string };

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

export const judge = async (task: QualityTask, content: string): Promise<Verdict> => {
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