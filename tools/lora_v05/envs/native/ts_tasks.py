"""TypeScript tight-turn-debug tasks: a failing `npm test`-style check with a small turn budget (10 variants).

The workspace has `src/<mod>.ts` and `test/smoke.ts`; the smoke test currently fails. The agent must find and fix
the bug quickly. Compiled with the system `tsc` (strict) and run with `node`.
"""

from __future__ import annotations

TASKS: list[dict] = [
    {
        "slug": "debounce-queue",
        "mod": "queue",
        "symptom": "`dequeue` returns items in the wrong order (LIFO instead of FIFO).",
        "buggy": "export class Queue<T> {\n  private items: T[] = [];\n  enqueue(x: T): void { this.items.push(x); }\n"
                 "  dequeue(): T | undefined { return this.items.pop(); }\n  get size(): number { return this.items.length; }\n}\n",
        "fixed": "export class Queue<T> {\n  private items: T[] = [];\n  enqueue(x: T): void { this.items.push(x); }\n"
                 "  dequeue(): T | undefined { return this.items.shift(); }\n  get size(): number { return this.items.length; }\n}\n",
        "smoke": "import { Queue } from '../src/queue';\nconst q = new Queue<number>(); q.enqueue(1); q.enqueue(2);\neq(q.dequeue(), 1);\n",
        "hidden": "import { Queue } from '../src/queue';\nconst q = new Queue<string>();\neq(q.dequeue(), undefined);\n"
                  "q.enqueue('a'); q.enqueue('b'); q.enqueue('c');\neq(q.dequeue(), 'a'); eq(q.size, 2); eq(q.dequeue(), 'b');\n",
    },
    {
        "slug": "sum-strings",
        "mod": "cart",
        "symptom": "`total` returns \"0102\" for prices [\"10\", \"2\"]: prices arrive as strings from JSON.",
        "buggy": "export interface Line { price: string; qty: number; }\n"
                 "export function total(lines: Line[]): number {\n  let t: any = 0;\n  for (const l of lines) t += l.price;\n  return t;\n}\n",
        "fixed": "export interface Line { price: string; qty: number; }\n"
                 "export function total(lines: Line[]): number {\n  let t = 0;\n  for (const l of lines) t += Number(l.price) * l.qty;\n  return t;\n}\n",
        "smoke": "import { total } from '../src/cart';\neq(total([{ price: '10', qty: 1 }, { price: '2', qty: 1 }]), 12);\n",
        "hidden": "import { total } from '../src/cart';\neq(total([]), 0);\neq(total([{ price: '2.5', qty: 4 }, { price: '1', qty: 3 }]), 13);\n",
    },
    {
        "slug": "chunk",
        "mod": "chunk",
        "symptom": "`chunk([1,2,3,4,5], 2)` drops the trailing `[5]`.",
        "buggy": "export function chunk<T>(xs: T[], n: number): T[][] {\n  const out: T[][] = [];\n"
                 "  for (let i = 0; i + n <= xs.length; i += n) out.push(xs.slice(i, i + n));\n  return out;\n}\n",
        "fixed": "export function chunk<T>(xs: T[], n: number): T[][] {\n  const out: T[][] = [];\n"
                 "  for (let i = 0; i < xs.length; i += n) out.push(xs.slice(i, i + n));\n  return out;\n}\n",
        "smoke": "import { chunk } from '../src/chunk';\neqj(chunk([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]]);\n",
        "hidden": "import { chunk } from '../src/chunk';\neqj(chunk([], 3), []);\neqj(chunk(['a'], 3), [['a']]);\neqj(chunk([1, 2, 3], 3), [[1, 2, 3]]);\n",
    },
    {
        "slug": "deep-equal",
        "mod": "equal",
        "symptom": "`deepEqual({a: 1}, {a: 1, b: 2})` returns true; extra keys on the right are ignored.",
        "buggy": "export function deepEqual(a: unknown, b: unknown): boolean {\n  if (a === b) return true;\n"
                 "  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;\n"
                 "  const ka = Object.keys(a as object);\n"
                 "  return ka.every(k => deepEqual((a as any)[k], (b as any)[k]));\n}\n",
        "fixed": "export function deepEqual(a: unknown, b: unknown): boolean {\n  if (a === b) return true;\n"
                 "  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;\n"
                 "  if (Array.isArray(a) !== Array.isArray(b)) return false;\n"
                 "  const ka = Object.keys(a as object), kb = Object.keys(b as object);\n  if (ka.length !== kb.length) return false;\n"
                 "  return ka.every(k => Object.prototype.hasOwnProperty.call(b, k) && deepEqual((a as any)[k], (b as any)[k]));\n}\n",
        "smoke": "import { deepEqual } from '../src/equal';\neq(deepEqual({ a: 1 }, { a: 1, b: 2 }), false);\n",
        "hidden": "import { deepEqual } from '../src/equal';\neq(deepEqual({ a: [1, { b: 2 }] }, { a: [1, { b: 2 }] }), true);\n"
                  "eq(deepEqual({ a: undefined }, { b: undefined }), false);\neq(deepEqual([1], { 0: 1 }), false);\neq(deepEqual(null, {}), false);\n",
    },
    {
        "slug": "range",
        "mod": "range",
        "symptom": "`range(5, 0, -2)` returns an empty array; negative steps must count down (exclusive end).",
        "buggy": "export function range(start: number, end: number, step = 1): number[] {\n  const out: number[] = [];\n"
                 "  for (let i = start; i < end; i += step) out.push(i);\n  return out;\n}\n",
        "fixed": "export function range(start: number, end: number, step = 1): number[] {\n  if (step === 0) throw new Error('step 0');\n  const out: number[] = [];\n"
                 "  for (let i = start; step > 0 ? i < end : i > end; i += step) out.push(i);\n  return out;\n}\n",
        "smoke": "import { range } from '../src/range';\neqj(range(5, 0, -2), [5, 3, 1]);\n",
        "hidden": "import { range } from '../src/range';\neqj(range(0, 3), [0, 1, 2]);\neqj(range(3, 3), []);\neqj(range(0, -3, -1), [0, -1, -2]);\n"
                  "let threw = false; try { range(0, 1, 0); } catch { threw = true; }\neq(threw, true);\n",
    },
    {
        "slug": "parse-duration",
        "mod": "duration",
        "symptom": "`parseDuration('1h30m')` returns 30 minutes worth of ms; only the last unit is counted.",
        "buggy": "const UNIT: Record<string, number> = { h: 3600000, m: 60000, s: 1000 };\n"
                 "export function parseDuration(s: string): number {\n  let ms = 0;\n"
                 "  for (const m of s.matchAll(/(\\d+)([hms])/g)) ms = Number(m[1]) * UNIT[m[2]];\n  return ms;\n}\n",
        "fixed": "const UNIT: Record<string, number> = { h: 3600000, m: 60000, s: 1000 };\n"
                 "export function parseDuration(s: string): number {\n  let ms = 0;\n"
                 "  for (const m of s.matchAll(/(\\d+)([hms])/g)) ms += Number(m[1]) * UNIT[m[2]];\n  return ms;\n}\n",
        "smoke": "import { parseDuration } from '../src/duration';\neq(parseDuration('1h30m'), 5400000);\n",
        "hidden": "import { parseDuration } from '../src/duration';\neq(parseDuration(''), 0);\neq(parseDuration('2m5s'), 125000);\neq(parseDuration('10s'), 10000);\n",
    },
    {
        "slug": "group-by",
        "mod": "group",
        "symptom": "`groupBy` returns groups with only the last element of each key.",
        "buggy": "export function groupBy<T>(xs: T[], key: (x: T) => string): Record<string, T[]> {\n  const out: Record<string, T[]> = {};\n"
                 "  for (const x of xs) out[key(x)] = [x];\n  return out;\n}\n",
        "fixed": "export function groupBy<T>(xs: T[], key: (x: T) => string): Record<string, T[]> {\n  const out: Record<string, T[]> = {};\n"
                 "  for (const x of xs) (out[key(x)] ??= []).push(x);\n  return out;\n}\n",
        "smoke": "import { groupBy } from '../src/group';\neqj(groupBy([1, 2, 3], x => (x % 2 ? 'odd' : 'even')), { odd: [1, 3], even: [2] });\n",
        "hidden": "import { groupBy } from '../src/group';\neqj(groupBy([], (x: number) => String(x)), {});\n"
                  "eqj(groupBy(['ab', 'ac', 'b'], s => s[0]), { a: ['ab', 'ac'], b: ['b'] });\n",
    },
    {
        "slug": "clamp-percent",
        "mod": "percent",
        "symptom": "`formatPercent(0.1234)` prints `0.12%`; it should be `12.3%` (one decimal), clamped to 0%..100%.",
        "buggy": "export function formatPercent(x: number): string {\n  return `${x.toFixed(2)}%`;\n}\n",
        "fixed": "export function formatPercent(x: number): string {\n  const p = Math.min(100, Math.max(0, x * 100));\n  return `${p.toFixed(1)}%`;\n}\n",
        "smoke": "import { formatPercent } from '../src/percent';\neq(formatPercent(0.1234), '12.3%');\n",
        "hidden": "import { formatPercent } from '../src/percent';\neq(formatPercent(2), '100.0%');\neq(formatPercent(-1), '0.0%');\neq(formatPercent(0.5), '50.0%');\n",
    },
    {
        "slug": "memoize",
        "mod": "memo",
        "symptom": "`memoize` recomputes when the cached result is `0` or `''` (falsy values are treated as misses).",
        "buggy": "export function memoize<A extends string | number, R>(f: (a: A) => R): (a: A) => R {\n  const cache = new Map<A, R>();\n"
                 "  return (a: A) => {\n    const hit = cache.get(a);\n    if (hit) return hit;\n    const r = f(a);\n    cache.set(a, r);\n    return r;\n  };\n}\n",
        "fixed": "export function memoize<A extends string | number, R>(f: (a: A) => R): (a: A) => R {\n  const cache = new Map<A, R>();\n"
                 "  return (a: A) => {\n    if (cache.has(a)) return cache.get(a) as R;\n    const r = f(a);\n    cache.set(a, r);\n    return r;\n  };\n}\n",
        "smoke": "import { memoize } from '../src/memo';\nlet n = 0; const f = memoize((x: number) => { n++; return x * 0; });\nf(3); f(3);\neq(n, 1);\n",
        "hidden": "import { memoize } from '../src/memo';\nlet n = 0; const g = memoize((s: string) => { n++; return s.length ? s : ''; });\n"
                  "eq(g(''), ''); eq(g(''), ''); eq(g('a'), 'a'); eq(g('a'), 'a'); eq(n, 2);\n",
    },
    {
        "slug": "csv-line",
        "mod": "csv",
        "symptom": "`parseLine('a,\"b,c\",d')` returns 4 fields; commas inside double quotes must not split, and `\"\"` inside quotes is a literal quote.",
        "buggy": "export function parseLine(line: string): string[] {\n  return line.split(',').map(f => f.replace(/^\"|\"$/g, ''));\n}\n",
        "fixed": "export function parseLine(line: string): string[] {\n  const out: string[] = [];\n  let cur = '', q = false;\n"
                 "  for (let i = 0; i < line.length; i++) {\n    const ch = line[i];\n    if (q) {\n      if (ch === '\"' && line[i + 1] === '\"') { cur += '\"'; i++; }\n"
                 "      else if (ch === '\"') q = false;\n      else cur += ch;\n    } else if (ch === '\"') q = true;\n    else if (ch === ',') { out.push(cur); cur = ''; }\n"
                 "    else cur += ch;\n  }\n  out.push(cur);\n  return out;\n}\n",
        "smoke": "import { parseLine } from '../src/csv';\neqj(parseLine('a,\"b,c\",d'), ['a', 'b,c', 'd']);\n",
        "hidden": "import { parseLine } from '../src/csv';\neqj(parseLine(''), ['']);\neqj(parseLine('x,,y'), ['x', '', 'y']);\n"
                  "eqj(parseLine('\"say \"\"hi\"\"\",2'), ['say \"hi\"', '2']);\neqj(parseLine('\"a,b\"'), ['a,b']);\n",
    },
]

_ASSERT = ("export function eq(a: unknown, b: unknown): void {\n  if (a !== b) { console.error(`expected ${String(b)}, got ${String(a)}`); process.exit(1); }\n}\n"
           "export function eqj(a: unknown, b: unknown): void {\n  const x = JSON.stringify(a), y = JSON.stringify(b);\n"
           "  if (x !== y) { console.error(`expected ${y}, got ${x}`); process.exit(1); }\n}\n")
_DECL = "declare const process: { exit(code: number): never; argv: string[] };\ndeclare const console: { log(...a: unknown[]): void; error(...a: unknown[]): void };\n"
_TSC = "tsc --strict --target es2022 --module commonjs --lib es2022 --skipLibCheck"


def _test(body: str, marker: str = "OK") -> str:
    return "import { eq, eqj } from './assert';\n" + body + f"console.log('{marker}');\n"


def build(task: dict) -> dict:
    spec = (f"# Failing check\n\n{task['symptom']}\n\nRun the smoke test: `{_TSC} --outDir /tmp/out src/*.ts test/*.ts && "
            "node /tmp/out/test/smoke.js` (prints OK when fixed). You have a small turn budget: reproduce, fix "
            f"`src/{task['mod']}.ts`, re-run, and stop. Do not edit the tests.\n")
    ws = {"SPEC.md": spec, f"src/{task['mod']}.ts": task["buggy"], "src/env.d.ts": _DECL,
          "test/assert.ts": _ASSERT, "test/smoke.ts": _test(task["smoke"])}
    return {
        "workspace": ws,
        "hidden": {"hidden.ts": _test(task["hidden"], "HIDDEN OK"), "assert.ts": _ASSERT, "env.d.ts": _DECL},
        "reference": {f"src/{task['mod']}.ts": task["fixed"]},
        # Hidden tests and helpers come only from the verifier dir; the agent's test/ is ignored.
        "verify": f"cd /workspace && T=$(mktemp -d) && mkdir -p \"$T/test\" \"$T/src\" && "
                  f"cp \"$VDIR/hidden.ts\" \"$VDIR/assert.ts\" \"$T/test/\" && cp src/{task['mod']}.ts \"$T/src/\" && "
                  f"cp \"$VDIR/env.d.ts\" \"$T/src/env.d.ts\" && cd \"$T\" && {_TSC} --outDir \"$T/out\" src/*.ts test/*.ts && "
                  f"timeout 10 node out/test/hidden.js",
    }
