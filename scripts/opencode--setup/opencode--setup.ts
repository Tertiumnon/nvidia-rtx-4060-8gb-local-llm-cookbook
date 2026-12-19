#!/usr/bin/env bun
// Point the opencode coding agent at the model this PC serves now: rewrite the provider's baseURL,
// models map and the top-level model/small_model selection in ~/.config/opencode/opencode.json.
// The old file is kept as opencode.json.bak-<timestamp> before every write (the user's own pattern).
// `bun run switch` calls setupOpencode() after starting a server; `bun run opencode` re-syncs by hand.

import { existsSync } from "node:fs";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { cli } from "../cli--run/cli--run";
import { formatContext, readMaxContext } from "../context--set/context--state";
import { resolveServer, type LlmServer } from "../model--switch/model--switch.registry";
import { apiBase } from "../server--run/server--run";

type OpencodeModelEntry = {
  name: string;
  tool_call?: boolean;
  reasoning?: boolean;
  limit?: { context?: number; output?: number };
};

type OpencodeProvider = {
  npm?: string;
  name?: string;
  options?: Record<string, unknown>;
  models?: Record<string, OpencodeModelEntry>;
};

type OpencodeConfig = {
  $schema?: string;
  provider?: Record<string, OpencodeProvider>;
  model?: string;
  small_model?: string;
  [key: string]: unknown;
};

export const opencodeConfigPath = (): string => path.join(homedir(), ".config", "opencode", "opencode.json");

const stamp = (): string => {
  const now = new Date();
  const pad = (value: number): string => String(value).padStart(2, "0");
  return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
};

/** Rewrite opencode.json for `server`. Keeps any other providers/keys in the file untouched.
 *  The context limit follows the engine: the argument wins, else the run config's --max-context,
 *  else the registry default. `bun run context <size>` passes the new size explicitly. */
export const setupOpencode = async (server: LlmServer, contextTokens?: number): Promise<{ file: string; backup: string | null }> => {
  const file = opencodeConfigPath();
  let config: OpencodeConfig = {};
  if (existsSync(file)) {
    try {
      config = JSON.parse(await readFile(file, "utf8")) as OpencodeConfig;
    } catch (error) {
      throw new Error(`${file} is not valid JSON (${error instanceof Error ? error.message : String(error)}) - fix it, or delete it to start fresh`);
    }
    if (config === null || typeof config !== "object" || Array.isArray(config)) {
      throw new Error(`${file} must contain a JSON object - fix it before running opencode setup`);
    }
  }
  const backup = existsSync(file) ? `${file}.bak-${stamp()}` : null;
  if (backup !== null) await copyFile(file, backup);

  const context = contextTokens ?? (await readMaxContext(server.configJson)) ?? server.defaultContext;
  const spec = server.opencode;
  const providers: Record<string, OpencodeProvider> = config.provider ?? {};
  const existing = providers[spec.providerKey];
  // The local engine accepts any API key; keep one already in the file rather than inventing a new value.
  const apiKey = typeof existing?.options?.["apiKey"] === "string" ? existing.options["apiKey"] : "local";
  providers[spec.providerKey] = {
    ...existing,
    npm: "@ai-sdk/openai-compatible",
    name: "PolyStrata Local",
    options: { ...(existing?.options ?? {}), baseURL: apiBase(server), apiKey },
    models: {
      [spec.modelId]: {
        name: spec.modelName,
        tool_call: spec.toolCall,
        reasoning: spec.reasoning,
        limit: { context, output: spec.outputTokens },
      },
    },
  };
  const selected = `${spec.providerKey}/${spec.modelId}`;
  const next: OpencodeConfig = {
    ...config,
    $schema: config.$schema ?? "https://opencode.ai/config.json",
    provider: providers,
    model: selected,
    small_model: selected,
  };
  await mkdir(path.dirname(file), { recursive: true });
  await writeFile(file, `${JSON.stringify(next, null, 2)}\n`);
  return { file, backup };
};

if (import.meta.main) {
  await cli(async (): Promise<void> => {
    const server = resolveServer(Bun.argv.slice(2).find((arg) => !arg.startsWith("--")));
    const { file, backup } = await setupOpencode(server);
    const context = (await readMaxContext(server.configJson)) ?? server.defaultContext;
    console.log(`opencode config: ${file}`);
    if (backup !== null) console.log(`backup: ${backup}`);
    console.log(`model: ${server.opencode.providerKey}/${server.opencode.modelId} at ${apiBase(server)} (context ${formatContext(context)})`);
  });
}