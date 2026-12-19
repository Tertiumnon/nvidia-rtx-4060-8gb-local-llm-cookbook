// The small pass/fail task set for `bun run test:model:quality`. Keep it small on purpose:
// a smoke suite that finishes in a couple of minutes, not the B60 cookbook's deep benchmark.
// Every task must have a deterministic verdict - no LLM-judge, no fuzzy grading.
//
// Kinds:
//   number - the answer is one number; the last number in the reply is compared
//   numbers- the answer is a comma/space separated list of numbers, compared as an array
//   json   - the reply must contain a JSON object; checked as a subset of `expect` (extra keys ok)
//   code   - the reply must contain code defining `entry`; it is executed in a local `bun`
//            subprocess (timeout) against `calls` (one entry per call, args spread into the
//            function), and the per-call results must deep-equal `expected` (flat, one per call)
//
// NOTE: `code` tasks run model-written code on this PC. That is a convenience, not a security
// sandbox - the suite only ever runs tasks from this file.

export type QualityTask =
  | { id: string; group: string; kind: "number"; prompt: string; expect: number }
  | { id: string; group: string; kind: "numbers"; prompt: string; expect: number[] }
  | { id: string; group: string; kind: "json"; prompt: string; expect: Record<string, unknown> }
  | { id: string; group: string; kind: "code"; prompt: string; entry: string; calls: unknown[][]; expected: unknown[] };

export const tasks: readonly QualityTask[] = [
  {
    id: "multiply",
    group: "reasoning",
    kind: "number",
    prompt: "What is 37 * 48 - 250? Reply with only the number, nothing else.",
    expect: 1526,
  },
  {
    id: "apples",
    group: "reasoning",
    kind: "number",
    prompt: "Alice has 3 boxes with 12 apples each. She gives away 7 apples and buys 2 bags with 5 apples each. How many apples does she have now? Reply with only the number.",
    expect: 39,
  },
  {
    id: "primes",
    group: "format",
    kind: "numbers",
    prompt: "List the first 5 prime numbers in ascending order, separated by commas. Reply with only the numbers.",
    expect: [2, 3, 5, 7, 11],
  },
  {
    id: "invoice-json",
    group: "format",
    kind: "json",
    prompt: "An invoice has: widget A-17, quantity 3, unit price 12.50; gadget B-42, quantity 2, unit price 7.25. Reply with ONLY a JSON object with key \"items\" (array of {\"sku\", \"qty\", \"price\"}) and key \"total\" (the invoice total as a number). No prose.",
    expect: { items: [{ sku: "A-17", qty: 3, price: 12.5 }, { sku: "B-42", qty: 2, price: 7.25 }], total: 52 },
  },
  {
    id: "sort-unique",
    group: "code",
    kind: "code",
    prompt: "Write a JavaScript function named sortUnique that takes an array of numbers and returns a new array with duplicates removed, sorted ascending. Reply with only the function in a code block, no tests, no prose.",
    entry: "sortUnique",
    calls: [[[3, 1, 2, 1]], [[5, 5, 5]], [[]], [[-2, -2, 0]]],
    expected: [[1, 2, 3], [5], [], [-2, 0]],
  },
  {
    id: "fib",
    group: "code",
    kind: "code",
    prompt: "Write a JavaScript function named fib where fib(0)=0, fib(1)=1 and fib(n)=fib(n-1)+fib(n-2). Reply with only the function in a code block, no tests, no prose.",
    entry: "fib",
    calls: [[0], [1], [10], [20]],
    expected: [0, 1, 55, 6765],
  },
];