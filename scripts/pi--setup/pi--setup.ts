#!/usr/bin/env bun
// Point the pi coding agent at the model this PC serves now: rewrite the provider's baseUrl/api and
// models list in ~/.pi/agent/models.json and the defaultProvider/defaultModel selection in
// ~/.pi/agent/settings.json. The packaged pi-bolt build (~/.pi-bolt) is the same agent sharing that
// agent dir (its packages live in settings.json), so one write covers both.
// Each existing file is kept as <file>.bak-<timestamp> before every write (the opencode pattern).
// `bun run switch` calls setupPi() after starting a server; `bun run pi` re-syncs by hand.

import { existsSync } from "node:fs";
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { cli } from "../cli--run/cli--run";
import { formatContext, readMaxContext } from "../context--set/context--state";
import { resolveServer, type LlmServer } from "../model--switch/model--switch.registry";
import { apiBase } from "../server--run/server--run";

type PiModelEntry = {
  id: string;
  name: string;
  reasoning?: boolean;
  input?: string[];
  contextWindow?: number;
  maxTokens?: number;
};

type PiProvider = {
  name?: string;
  baseUrl?: string;
  api?: string;
  apiKey?: string;
  models?: PiModelEntry[];
  [key: string]: unknown;
};

type PiModelsConfig = {
  $schema?: string;
  providers?: Record<string, PiProvider>;
  [key: string]: unknown;
};

type PiSettings = {
  defaultProvider?: string;
  defaultModel?: string;
  [key: string]: unknown;
};

export const piAgentDir = (): string => path.join(homedir(), ".pi", "agent");
export const piModelsPath = (): string => path.join(piAgentDir(), "models.json");
export const piSettingsPath = (): string => path.join(piAgentDir(), "settings.json");

const stamp = (): string => {
  const now = new Date();
  const pad = (value: number): string => String(value).padStart(2, "0");
  return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
};

/** Read a JSON config file that must hold an object; a missing file starts fresh as `{}`. */
const readObject = async (file: string): Promise<Record<string, unknown>> => {
  if (!existsSync(file)) return {};
  try {
    const parsed: unknown = JSON.parse(await readFile(file, "utf8"));
    if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error(`${file} must contain a JSON object - fix it before running pi setup`);
    }
    return parsed as Record<string, unknown>;
  } catch (error) {
    if (error instanceof SyntaxError) {
      throw new Error(`${file} is not valid JSON (${error.message}) - fix it, or delete it to start fresh`);
    }
    throw error;
  }
};

/** Rewrite the pi agent config for `server`. Keeps any other providers/settings keys untouched
 *  (the old arc-b60 provider, pi-bolt packages, thinking levels, ...). The context window follows
 *  the engine: the argument wins, else the run config's --max-context, else the registry default. */
export const setupPi = async (server: LlmServer, contextTokens?: number): Promise<{ modelsFile: string; settingsFile: string; backups: string[] }> => {
  const modelsFile = piModelsPath();
  const settingsFile = piSettingsPath();
  const models = await readObject(modelsFile);
  const settings = await readObject(settingsFile);
  const backups: string[] = [];
  for (const file of [modelsFile, settingsFile]) {
    if (!existsSync(file)) continue;
    const backup = `${file}.bak-${stamp()}`;
    await copyFile(file, backup);
    backups.push(backup);
  }

  const context = contextTokens ?? (await readMaxContext(server.configJson)) ?? server.defaultContext;
  const spec = server.pi;
  const providers: Record<string, PiProvider> = (models.providers ?? {}) as Record<string, PiProvider>;
  const existing = providers[spec.providerKey];
  // The local engine accepts any API key; keep one already in the file rather than inventing a new value.
  const apiKey = typeof existing?.apiKey === "string" ? existing.apiKey : "local";
  providers[spec.providerKey] = {
    ...existing,
    name: spec.providerName,
    baseUrl: apiBase(server),
    api: "openai-completions",
    apiKey,
    models: [{
      id: spec.modelId,
      name: spec.modelName,
      reasoning: spec.reasoning,
      input: [...spec.input],
      contextWindow: context,
      maxTokens: spec.outputTokens,
    }],
  };
  // One local model only: the :8080 server is a single engine, so a stale provider from the
  // previous engine (e.g. `strata` after switching to Basalt) must not linger beside it.
  // Remote providers (the B60 at 192.168.0.29) are not this PC's server and stay untouched.
  for (const key of Object.keys(providers)) {
    if (key === spec.providerKey) continue;
    const baseUrl = providers[key].baseUrl;
    if (typeof baseUrl === "string" && (baseUrl.startsWith("http://127.0.0.1:8080") || baseUrl.startsWith("http://localhost:8080"))) {
      delete providers[key];
    }
  }
  const nextModels: PiModelsConfig = { ...models, $schema: typeof models.$schema === "string" ? models.$schema : "https://pi.dev/schemas/models.schema.json", providers };
  const nextSettings: PiSettings = { ...settings, defaultProvider: spec.providerKey, defaultModel: spec.modelId };
  await mkdir(piAgentDir(), { recursive: true });
  await writeFile(modelsFile, `${JSON.stringify(nextModels, null, 2)}\n`);
  await writeFile(settingsFile, `${JSON.stringify(nextSettings, null, 2)}\n`);
  return { modelsFile, settingsFile, backups };
};

if (import.meta.main) {
  await cli(async (): Promise<void> => {
    const server = resolveServer(Bun.argv.slice(2).find((arg) => !arg.startsWith("--")));
    const { modelsFile, settingsFile, backups } = await setupPi(server);
    const context = (await readMaxContext(server.configJson)) ?? server.defaultContext;
    console.log(`pi config: ${modelsFile}`);
    console.log(`pi settings: ${settingsFile}`);
    for (const backup of backups) console.log(`backup: ${backup}`);
    console.log(`model: ${server.pi.providerKey}/${server.pi.modelId} at ${apiBase(server)} (context ${formatContext(context)})`);
  });
}