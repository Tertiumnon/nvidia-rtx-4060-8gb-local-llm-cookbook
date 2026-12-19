#!/usr/bin/env bun
/**
 * cli--run.ts
 * The one way a command ends: a failure prints its own message on one line instead of a stack
 * trace, and the process exits 1 so a wrapper (`bun run`, a suite) sees the failure.
 */
export const cli = async (main: () => Promise<void>): Promise<void> => {
  try {
    await main();
  } catch (error) {
    process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
    process.exitCode = 1;
  }
};