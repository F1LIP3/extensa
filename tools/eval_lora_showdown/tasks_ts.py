"""TypeScript showdown tasks (10): strict tsc + node, hidden tests import the agent's src/ modules."""

from __future__ import annotations

from common import TS_ENV, d, ts_task


# Same compiler settings as the hidden grader (common.TSC), as a project file.
TSCONFIG = d('''
    {
      "compilerOptions": {
        "module": "commonjs",
        "lib": ["es2022"],
        "target": "es2022",
        "strict": true,
        "noEmitOnError": true,
        "skipLibCheck": true,
        "rootDir": ".",
        "outDir": "build"
      },
      "include": ["src/**/*.ts", "test/**/*.ts"]
    }
''')


def _t(family: str, category: str, spec: str, sources: dict, reference: dict, smoke: str, hidden: str) -> dict:
    names = sorted(sources)
    h, v = ts_task(names, hidden)
    spec = d(spec).rstrip() + ("\n\nTypeScript with no npm packages; the runtime globals you may use are declared in "
                               "`src/env.d.ts`. Self-test: `tsc -p tsconfig.json && node build/test/smoke.js` should print "
                               "OK. Hidden tests import your modules from `src/` and compile with the same strict settings.\n")
    ws = {**sources, "src/env.d.ts": TS_ENV, "test/smoke.ts": d(smoke), "tsconfig.json": TSCONFIG}
    return {"family": family, "category": category, "spec": spec, "workspace": ws, "reference": reference,
            "hidden": h, "verify": v}


TASKS: list[dict] = []

# ---------------------------------------------------------------------------------------------- 0 promise pool
_POOL_BUG = d('''
    export type Settled<R> = { status: 'fulfilled'; value: R } | { status: 'rejected'; reason: unknown };

    export interface PoolOptions {
      stopOnError?: boolean;
    }

    /** Run fn over items with at most `limit` calls in flight; results keep the input order. */
    export async function mapPool<T, R>(items: T[], limit: number, fn: (item: T, index: number) => Promise<R>,
                                        opts: PoolOptions = {}): Promise<R[]> {
      const out: R[] = [];
      for (let i = 0; i < items.length; i += limit) {
        const batch = items.slice(i, i + limit).map((x, k) => fn(x, i + k));
        out.push(...(await Promise.all(batch)));
      }
      return out;
    }
''')
_POOL_FIX = d('''
    export type Settled<R> = { status: 'fulfilled'; value: R } | { status: 'rejected'; reason: unknown };

    export interface PoolOptions {
      stopOnError?: boolean;
    }

    function run<T, R>(items: T[], limit: number, fn: (item: T, index: number) => Promise<R>, stop: boolean): Promise<Settled<R>[]> {
      return new Promise((resolve, reject) => {
        const out: Settled<R>[] = new Array(items.length);
        let next = 0, active = 0, finished = 0, failed = false;
        if (items.length === 0) { resolve(out); return; }
        const launch = (): void => {
          while (!failed && active < limit && next < items.length) {
            const i = next++;
            active++;
            let p: Promise<R>;
            try { p = Promise.resolve(fn(items[i], i)); } catch (e) { p = Promise.reject(e); }
            p.then((value) => { out[i] = { status: 'fulfilled', value }; },
                   (reason) => {
                     out[i] = { status: 'rejected', reason };
                     if (stop && !failed) { failed = true; reject(reason); }
                   })
             .then(() => {
               active--;
               finished++;
               if (failed) return;
               if (finished === items.length) resolve(out);
               else launch();
             });
          }
        };
        launch();
      });
    }

    function check(limit: number): void {
      if (!Number.isInteger(limit) || limit < 1) throw new RangeError('limit must be a positive integer');
    }

    /** Run fn over items with at most `limit` calls in flight; results keep the input order. */
    export async function mapPool<T, R>(items: T[], limit: number, fn: (item: T, index: number) => Promise<R>,
                                        opts: PoolOptions = {}): Promise<R[]> {
      check(limit);
      const res = await run(items, limit, fn, opts.stopOnError !== false);
      return res.map((r) => (r.status === 'fulfilled' ? r.value : (undefined as unknown as R)));
    }

    /** Like mapPool but never rejects: every item gets a Settled record. */
    export async function settlePool<T, R>(items: T[], limit: number, fn: (item: T, index: number) => Promise<R>): Promise<Settled<R>[]> {
      check(limit);
      return run(items, limit, fn, false);
    }
''')
TASKS.append(_t("promise-pool", "multi-bug-extend", '''
    # pool: a real bounded-concurrency map

    `src/pool.ts` exports `mapPool(items, limit, fn)`. It runs in fixed batches, so one slow item stalls the
    whole batch. Required:

    - At most `limit` calls of `fn` are in flight; as soon as one settles the next item starts (so with `limit` 2
      and durations `[150, 20, 20, 20, 20, 20, 20, 20]` the total time is about 150ms, not 210). Items start in index order and
      `fn(item, index)` receives the index. The result array keeps input order. Empty input resolves to `[]`.
    - `limit` must be a positive integer; otherwise the returned promise rejects with a `RangeError` and `fn` is
      never called.
    - If a call rejects (or `fn` throws synchronously), `mapPool` rejects with that first error and starts no new
      calls (calls already in flight may finish).
    - New: `settlePool(items, limit, fn)` never rejects (except for a bad `limit`) and resolves to one
      `Settled<R>` record per item, in input order (`{status: 'fulfilled', value}` or
      `{status: 'rejected', reason}`), running every item.
''', {"src/pool.ts": _POOL_BUG}, {"src/pool.ts": _POOL_FIX}, '''
    import { mapPool } from '../src/pool';
    mapPool([1, 2, 3], 2, async (x) => x * 2).then((r) => {
      if (JSON.stringify(r) !== '[2,4,6]') { console.error(r); process.exit(1); }
      console.log('OK');
    });
''', '''
    import { mapPool, settlePool } from '../src/pool';
    const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
    async function main(): Promise<void> {
      eq(await mapPool([], 3, async (x: number) => x), []);
      let active = 0, peak = 0;
      const order: number[] = [];
      const t0 = Date.now();
      const res = await mapPool([150, 20, 20, 20, 20, 20, 20, 20], 2, async (ms, i) => {
        active++; peak = Math.max(peak, active); order.push(i);
        await sleep(ms);
        active--;
        return ms * 10 + i;
      });
      const took = Date.now() - t0;
      eq(res, [1500, 201, 202, 203, 204, 205, 206, 207]); eq(peak, 2); eq(order, [0, 1, 2, 3, 4, 5, 6, 7]);
      ok(took < 190, `pool took ${took}ms (a batched pool takes over 210ms)`);
      for (const bad of [0, -1, 1.5, NaN, Infinity]) {
        let called = false;
        let err: unknown = null;
        try { await mapPool([1], bad, async (x) => { called = true; return x; }); } catch (e) { err = e; }
        ok(err instanceof RangeError, `limit ${bad}`); eq(called, false);
      }
      const started: number[] = [];
      let caught: unknown = null;
      try {
        await mapPool([0, 1, 2, 3, 4, 5, 6], 2, async (x) => {
          started.push(x);
          await sleep(x === 1 ? 5 : 30);
          if (x === 1) throw new Error('boom');
          return x;
        });
      } catch (e) { caught = e; }
      ok(caught instanceof Error && (caught as Error).message === 'boom');
      await sleep(80);
      eq(started, [0, 1]);
      let sync: unknown = null;
      try { await mapPool([1, 2], 1, (x) => { if (x === 1) throw new TypeError('sync'); return Promise.resolve(x); }); } catch (e) { sync = e; }
      ok(sync instanceof TypeError);
      const s = await settlePool([3, 1, 2], 2, async (x) => { await sleep(x * 5); if (x === 1) throw 'no'; return x; });
      eq(s, [{ status: 'fulfilled', value: 3 }, { status: 'rejected', reason: 'no' }, { status: 'fulfilled', value: 2 }]);
      let bad2: unknown = null;
      try { await settlePool([1], 0, async (x) => x); } catch (e) { bad2 = e; }
      ok(bad2 instanceof RangeError);
      const big = await mapPool(Array.from({ length: 2000 }, (_, i) => i), 7, async (x) => x + 1);
      eq(big.length, 2000); eq(big[1999], 2000);
    }
'''))

# ---------------------------------------------------------------------------------------------- 1 json schema lite
_JS_STUB = d('''
    export type Schema = {
      type?: string | string[];
      enum?: unknown[];
      minimum?: number;
      maximum?: number;
      minLength?: number;
      maxLength?: number;
      pattern?: string;
      properties?: Record<string, Schema>;
      required?: string[];
      additionalProperties?: boolean;
      items?: Schema;
      minItems?: number;
      maxItems?: number;
      uniqueItems?: boolean;
    };

    /** Validate `value` against `schema`; returns the sorted list of errors as "<path> <keyword>". */
    export function validate(schema: Schema, value: unknown): string[] {
      return [];
    }
''')
_JS_FIX = d('''
    export type Schema = {
      type?: string | string[];
      enum?: unknown[];
      minimum?: number;
      maximum?: number;
      minLength?: number;
      maxLength?: number;
      pattern?: string;
      properties?: Record<string, Schema>;
      required?: string[];
      additionalProperties?: boolean;
      items?: Schema;
      minItems?: number;
      maxItems?: number;
      uniqueItems?: boolean;
    };

    function typeOf(v: unknown): string {
      if (v === null) return 'null';
      if (Array.isArray(v)) return 'array';
      if (typeof v === 'number') return Number.isInteger(v) ? 'integer' : 'number';
      return typeof v;
    }

    function hasType(v: unknown, t: string): boolean {
      const k = typeOf(v);
      if (t === 'number') return k === 'number' || k === 'integer';
      return k === t;
    }

    function canon(v: unknown): string {
      if (Array.isArray(v)) return '[' + v.map(canon).join(',') + ']';
      if (v !== null && typeof v === 'object') {
        const o = v as Record<string, unknown>;
        return '{' + Object.keys(o).sort().map((k) => JSON.stringify(k) + ':' + canon(o[k])).join(',') + '}';
      }
      return JSON.stringify(v);
    }

    function esc(seg: string): string {
      return seg.replace(/~/g, '~0').replace(/\\//g, '~1');
    }

    function walk(s: Schema, v: unknown, path: string, out: string[]): void {
      const at = path === '' ? '/' : path;
      if (s.type !== undefined) {
        const ts = Array.isArray(s.type) ? s.type : [s.type];
        if (!ts.some((t) => hasType(v, t))) { out.push(`${at} type`); return; }
      }
      if (s.enum !== undefined && !s.enum.some((e) => canon(e) === canon(v))) out.push(`${at} enum`);
      if (typeof v === 'number') {
        if (s.minimum !== undefined && v < s.minimum) out.push(`${at} minimum`);
        if (s.maximum !== undefined && v > s.maximum) out.push(`${at} maximum`);
      }
      if (typeof v === 'string') {
        const n = Array.from(v).length;
        if (s.minLength !== undefined && n < s.minLength) out.push(`${at} minLength`);
        if (s.maxLength !== undefined && n > s.maxLength) out.push(`${at} maxLength`);
        if (s.pattern !== undefined && !new RegExp(s.pattern, 'u').test(v)) out.push(`${at} pattern`);
      }
      if (Array.isArray(v)) {
        if (s.minItems !== undefined && v.length < s.minItems) out.push(`${at} minItems`);
        if (s.maxItems !== undefined && v.length > s.maxItems) out.push(`${at} maxItems`);
        if (s.uniqueItems && new Set(v.map(canon)).size !== v.length) out.push(`${at} uniqueItems`);
        if (s.items) v.forEach((x, i) => walk(s.items as Schema, x, `${path}/${i}`, out));
      } else if (v !== null && typeof v === 'object') {
        const o = v as Record<string, unknown>;
        for (const r of s.required ?? []) if (!Object.prototype.hasOwnProperty.call(o, r)) out.push(`${path}/${esc(r)} required`);
        const props = s.properties ?? {};
        for (const k of Object.keys(o)) {
          if (Object.prototype.hasOwnProperty.call(props, k)) walk(props[k], o[k], `${path}/${esc(k)}`, out);
          else if (s.additionalProperties === false) out.push(`${path}/${esc(k)} additionalProperties`);
        }
      }
    }

    /** Validate `value` against `schema`; returns the sorted list of errors as "<path> <keyword>". */
    export function validate(schema: Schema, value: unknown): string[] {
      const out: string[] = [];
      walk(schema, value, '', out);
      return Array.from(new Set(out)).sort();
    }
''')
TASKS.append(_t("schema-validate", "implement", '''
    # schema: implement a JSON Schema subset validator

    Implement `validate(schema, value)` in `src/schema.ts`. It returns every error as the string
    `"<path> <keyword>"`, de-duplicated and sorted with the default `Array.prototype.sort`. `<path>` is a JSON
    Pointer to the offending value (`/` for the root, `/a/0/b` for nested values; `~` and `/` in keys are escaped as
    `~0` and `~1`). Supported keywords:

    - `type`: a name or list of names among `null boolean object array number integer string`. `integer` means a
      number with no fractional part; `number` also accepts integers. If the type check fails, report only `type`
      for that value and skip its other keywords.
    - `enum`: deep equality with any listed value (object key order does not matter).
    - Numbers: `minimum`, `maximum` (inclusive). Strings: `minLength`, `maxLength` (counted in Unicode code points),
      `pattern` (a JavaScript regular expression with the `u` flag, unanchored).
    - Arrays: `minItems`, `maxItems`, `uniqueItems` (deep equality), `items` (schema for every element).
    - Objects: `properties` (validate present keys), `required` (a missing key `k` is reported at the path of the
      missing member, e.g. `/k required`), `additionalProperties: false` (each extra key reported at its own path).
    - Keywords that do not apply to the value's type are ignored. Keys are only own properties.
''', {"src/schema.ts": _JS_STUB}, {"src/schema.ts": _JS_FIX}, '''
    import { validate } from '../src/schema';
    const errs = validate({ type: 'object', required: ['id'] }, {});
    if (JSON.stringify(errs) !== '["/id required"]') { console.error(errs); process.exit(1); }
    console.log('OK');
''', '''
    import { validate, Schema } from '../src/schema';
    async function main(): Promise<void> {
      eq(validate({}, 5), []);
      eq(validate({ type: 'integer' }, 2.5), ['/ type']); eq(validate({ type: 'integer' }, 2.0), []);
      eq(validate({ type: 'number' }, 3), []); eq(validate({ type: ['string', 'null'] }, null), []);
      eq(validate({ type: 'object' }, []), ['/ type']); eq(validate({ type: 'array' }, {}), ['/ type']);
      eq(validate({ type: 'null' }, undefined as unknown), ['/ type']);
      eq(validate({ type: 'string', minLength: 3 }, 7), ['/ type']);
      eq(validate({ minLength: 2, maxLength: 3, pattern: '^a' }, '🦀🦀'), ['/ pattern']);
      eq(validate({ maxLength: 1 }, '🦀'), []); eq(validate({ minimum: 1, maximum: 1 }, 1), []);
      eq(validate({ minimum: 2, maxLength: 0 }, 1), ['/ minimum']);
      eq(validate({ pattern: 'b+' }, 'abbc'), []);
      eq(validate({ enum: [{ a: 1, b: [1, 2] }, 'x'] }, { b: [1, 2], a: 1 }), []);
      eq(validate({ enum: [{ a: 1 }] }, { a: 1, b: 2 }), ['/ enum']); eq(validate({ enum: [1] }, '1'), ['/ enum']);
      eq(validate({ uniqueItems: true }, [{ a: 1, b: 2 }, { b: 2, a: 1 }]), ['/ uniqueItems']);
      eq(validate({ uniqueItems: true }, [1, '1', [1]]), []);
      const s: Schema = {
        type: 'object', required: ['id', 'tags', 'a/b'], additionalProperties: false,
        properties: {
          id: { type: 'integer', minimum: 1 },
          tags: { type: 'array', items: { type: 'string', minLength: 1 }, maxItems: 2 },
          meta: { type: 'object', properties: { 'x~y': { type: 'boolean' } } },
          'a/b': { type: 'string' },
        },
      };
      eq(validate(s, { id: 0, tags: ['', 'ok', 3], meta: { 'x~y': 1, z: 2 }, extra: true, 'q/r': 1 }), [
        '/a~1b required', '/extra additionalProperties', '/id minimum', '/meta/x~0y type', '/q~1r additionalProperties',
        '/tags maxItems', '/tags/0 minLength', '/tags/2 type']);
      eq(validate(s, { id: 3, tags: [], 'a/b': 'k' }), []);
      const nested: Schema = { items: { items: { type: 'integer' }, minItems: 1 } };
      eq(validate(nested, [[1], [], [1, 'x', 2.5]]), ['/1 minItems', '/2/1 type', '/2/2 type']);
      const proto = Object.create({ inherited: 1 });
      eq(validate({ required: ['inherited'] }, proto), ['/inherited required']);
      eq(validate({ properties: { a: { type: 'string' } }, required: ['a'] }, { a: 'x' }), []);
      eq(validate({ type: 'object', properties: { a: { type: 'string' } } }, { a: 1, b: 2 }), ['/a type']);
    }
'''))

# ---------------------------------------------------------------------------------------------- 2 uri template
_UT_STUB = d('''
    export type Vars = Record<string, string | number | undefined>;

    /** Expand an RFC 6570 URI Template (levels 1-3 plus the `:n` prefix modifier). */
    export function expand(template: string, vars: Vars): string {
      return template.replace(/\\{([^}]+)\\}/g, (_, name: string) => String(vars[name] ?? ''));
    }
''')
_UT_FIX = d('''
    export type Vars = Record<string, string | number | undefined>;

    const OPS: Record<string, { first: string; sep: string; named: boolean; ifemp: string; reserved: boolean }> = {
      '': { first: '', sep: ',', named: false, ifemp: '', reserved: false },
      '+': { first: '', sep: ',', named: false, ifemp: '', reserved: true },
      '#': { first: '#', sep: ',', named: false, ifemp: '', reserved: true },
      '.': { first: '.', sep: '.', named: false, ifemp: '', reserved: false },
      '/': { first: '/', sep: '/', named: false, ifemp: '', reserved: false },
      ';': { first: ';', sep: ';', named: true, ifemp: '', reserved: false },
      '?': { first: '?', sep: '&', named: true, ifemp: '=', reserved: false },
      '&': { first: '&', sep: '&', named: true, ifemp: '=', reserved: false },
    };

    const UNRESERVED = /[A-Za-z0-9\\-._~]/;
    const RESERVED = /[:\\/?#\\[\\]@!$&'()*+,;=]/;

    function utf8(cp: number): number[] {
      if (cp < 0x80) return [cp];
      if (cp < 0x800) return [0xc0 | (cp >> 6), 0x80 | (cp & 63)];
      if (cp < 0x10000) return [0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 63), 0x80 | (cp & 63)];
      return [0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 63), 0x80 | ((cp >> 6) & 63), 0x80 | (cp & 63)];
    }

    function encode(s: string, reserved: boolean): string {
      let out = '';
      const cps = Array.from(s);
      for (let i = 0; i < cps.length; i++) {
        const ch = cps[i];
        if (UNRESERVED.test(ch) || (reserved && RESERVED.test(ch))) { out += ch; continue; }
        if (reserved && ch === '%' && /^[0-9A-Fa-f]{2}$/.test((cps[i + 1] ?? '') + (cps[i + 2] ?? ''))) { out += ch; continue; }
        for (const b of utf8(ch.codePointAt(0) as number)) out += '%' + b.toString(16).toUpperCase().padStart(2, '0');
      }
      return out;
    }

    function expression(body: string, vars: Vars): string {
      let op = '';
      if (body.length > 0 && '+#./;?&'.includes(body[0])) { op = body[0]; body = body.slice(1); }
      if (body.length > 0 && '=,!@|'.includes(body[0])) throw new SyntaxError(`reserved operator in {${body}}`);
      const spec = OPS[op];
      const parts: string[] = [];
      for (const varspec of body.split(',')) {
        const m = /^([A-Za-z0-9_]|%[0-9A-Fa-f]{2})(?:\\.?(?:[A-Za-z0-9_]|%[0-9A-Fa-f]{2}))*(?::([1-9][0-9]{0,3}))?$/.exec(varspec);
        if (!m) throw new SyntaxError(`bad variable ${JSON.stringify(varspec)}`);
        const name = varspec.split(':')[0];
        const raw = vars[name];
        if (raw === undefined) continue;
        let val = String(raw);
        if (m[2] !== undefined) val = Array.from(val).slice(0, Number(m[2])).join('');
        const enc = encode(val, spec.reserved);
        if (spec.named) parts.push(val === '' ? name + spec.ifemp : name + '=' + enc);
        else parts.push(enc);
      }
      return parts.length ? spec.first + parts.join(spec.sep) : '';
    }

    /** Expand an RFC 6570 URI Template (levels 1-3 plus the `:n` prefix modifier). */
    export function expand(template: string, vars: Vars): string {
      let out = '';
      let i = 0;
      while (i < template.length) {
        const ch = template[i];
        if (ch === '{') {
          const j = template.indexOf('}', i);
          if (j < 0) throw new SyntaxError('unclosed {');
          const body = template.slice(i + 1, j);
          if (body.includes('{')) throw new SyntaxError('nested {');
          out += expression(body, vars);
          i = j + 1;
        } else if (ch === '}') {
          throw new SyntaxError('unmatched }');
        } else if (ch === '%' && /^%[0-9A-Fa-f]{2}/.test(template.slice(i, i + 3))) {
          out += template.slice(i, i + 3);
          i += 3;
        } else {
          const cp = template.codePointAt(i) as number;
          const s = String.fromCodePoint(cp);
          out += encode(s, true);
          i += s.length;
        }
      }
      return out;
    }
''')
TASKS.append(_t("uri-template", "implement", '''
    # uritemplate: implement RFC 6570 expansion

    Implement `expand(template, vars)` in `src/uritemplate.ts` following RFC 6570 for string (and number) values:
    expression operators `{var}`, `{+var}`, `{#var}`, `{.var}`, `{/var}`, `{;var}`, `{?var}`, `{&var}`, several
    comma-separated variables per expression, and the prefix modifier `{var:3}` (counted in code points).

    - Undefined variables are skipped entirely; if all are undefined the expression expands to `""` (no `?`, `#`,
      etc.). Empty strings are defined: `{;x}` gives `;x`, `{?x}` gives `?x=`.
    - Simple/`.`/`/`/`;`/`?`/`&` expansions percent-encode everything except unreserved characters
      (`A-Z a-z 0-9 - . _ ~`); `+` and `#` also keep reserved characters (`:/?#[]@!$&'()*+,;=`) and already
      percent-encoded triplets (`%2F`). Encoding is UTF-8 with upper-case hex.
    - Literal text outside expressions is copied, except characters that are neither unreserved nor reserved,
      which are percent-encoded (a `%` followed by two hex digits is kept).
    - Throw `SyntaxError` for an unclosed `{`, a stray `}`, a nested `{`, an empty variable name, a variable name
      with characters other than `A-Za-z0-9_`, `.` (not first or last, not doubled) and `%XX`, a prefix that is
      not `1..9999`, or the reserved operators `= , ! @ |`.
''', {"src/uritemplate.ts": _UT_STUB}, {"src/uritemplate.ts": _UT_FIX}, '''
    import { expand } from '../src/uritemplate';
    const got = expand('/users/{id}{?q}', { id: 7, q: 'a b' });
    if (got !== '/users/7?q=a%20b') { console.error(got); process.exit(1); }
    console.log('OK');
''', '''
    import { expand } from '../src/uritemplate';
    async function main(): Promise<void> {
      const v = { var: 'value', hello: 'Hello World!', path: '/foo/bar', empty: '', x: '1024', y: '768',
                  semi: ';', dub: 'me/too', base: 'http://example.com/home/', who: 'fred', num: 42, uni: 'ü€😀' };
      const cases: [string, string][] = [
        ['{var}', 'value'], ['{hello}', 'Hello%20World%21'], ['{+hello}', 'Hello%20World!'], ['{+path}/here', '/foo/bar/here'],
        ['here?ref={+path}', 'here?ref=/foo/bar'], ['X{#var}', 'X#value'], ['X{#hello}', 'X#Hello%20World!'],
        ['map?{x,y}', 'map?1024,768'], ['{x,hello,y}', '1024,Hello%20World%21,768'], ['{+x,hello,y}', '1024,Hello%20World!,768'],
        ['{+path,x}/here', '/foo/bar,1024/here'], ['{#x,hello,y}', '#1024,Hello%20World!,768'], ['{#path,x}/here', '#/foo/bar,1024/here'],
        ['X{.var}', 'X.value'], ['X{.x,y}', 'X.1024.768'], ['{/var}', '/value'], ['{/var,x}/here', '/value/1024/here'],
        ['{;x,y}', ';x=1024;y=768'], ['{;x,y,empty}', ';x=1024;y=768;empty'], ['{?x,y}', '?x=1024&y=768'],
        ['{?x,y,empty}', '?x=1024&y=768&empty='], ['?fixed=yes{&x}', '?fixed=yes&x=1024'], ['{&x,y,empty}', '&x=1024&y=768&empty='],
        ['{var:3}', 'val'], ['{var:30}', 'value'], ['{+path:6}/here', '/foo/b/here'], ['{#path:2}', '#/f'],
        ['{.var:3}', '.val'], ['{/var:1,var}', '/v/value'], ['{;hello:5}', ';hello=Hello'], ['{?var:3}', '?var=val'],
        ['{undef}', ''], ['{?undef}', ''], ['{?undef,x}', '?x=1024'], ['{/undef,undef2}', ''], ['{#undef}', ''], ['x{;undef}y', 'xy'],
        ['{empty}', ''], ['{.empty}', '.'], ['{semi}', '%3B'], ['{+semi}', ';'], ['{dub}', 'me%2Ftoo'], ['{+dub}', 'me/too'],
        ['{+base}index', 'http://example.com/home/index'], ['{num}', '42'], ['{uni}', '%C3%BC%E2%82%AC%F0%9F%98%80'],
        ['{uni:1}', '%C3%BC'], ['{+uni}', '%C3%BC%E2%82%AC%F0%9F%98%80'], ['a b{var}', 'a%20b' + 'value'], ['%2F{var}', '%2Fvalue'],
        ['100%{var}', '100%25value'], ['{who}{who}', 'fredfred'], ['', ''], ['é', '%C3%A9'],
      ];
      for (const [t, want] of cases) eq(expand(t, v), want, t);
      eq(expand('{+p}', { p: '%2F%zz' }), '%2F%25zz');
      eq(expand('{p}', { p: '%2F' }), '%252F');
      eq(expand('{a.b,c%20d}', { 'a.b': 'x', 'c%20d': 'y' }), 'x,y');
      for (const bad of ['{', 'a{b', '}', 'a}b', '{a{b}}', '{}', '{=a}', '{,a}', '{!a}', '{@a}', '{|a}', '{a b}', '{a:0}',
                         '{a:10000}', '{a:x}', '{.a.}', '{a..b}', '{.}', '{a,}', '{a-b}', '{%zz}']) {
        throws(() => expand(bad, { a: '1' }), bad);
      }
    }
'''))

# ---------------------------------------------------------------------------------------------- 3 cookie jar
_CJ_BUG = d('''
    export interface Cookie {
      name: string;
      value: string;
      domain: string;
      path: string;
      hostOnly: boolean;
      secure: boolean;
      expires: number | null; // epoch ms, null = session
      created: number;
    }

    export class CookieJar {
      private cookies: Cookie[] = [];

      /** Store a Set-Cookie header received from `url` at time `now` (epoch ms). Returns false if ignored. */
      setCookie(header: string, url: string, now: number): boolean {
        const u = new URL(url);
        const [pair, ...attrs] = header.split(';');
        const [name, value] = pair.split('=');
        const c: Cookie = { name: name.trim(), value: (value ?? '').trim(), domain: u.hostname, path: '/', hostOnly: true,
                            secure: false, expires: null, created: now };
        for (const a of attrs) {
          const [k, v] = a.trim().split('=');
          if (k.toLowerCase() === 'domain') { c.domain = v; c.hostOnly = false; }
          if (k.toLowerCase() === 'path') c.path = v;
          if (k.toLowerCase() === 'secure') c.secure = true;
          if (k.toLowerCase() === 'max-age') c.expires = now + Number(v) * 1000;
        }
        this.cookies.push(c);
        return true;
      }

      /** The Cookie request header for `url` at time `now`, or '' if none apply. */
      getCookieHeader(url: string, now: number): string {
        const u = new URL(url);
        return this.cookies
          .filter((c) => u.hostname.endsWith(c.domain) && u.pathname.startsWith(c.path))
          .map((c) => `${c.name}=${c.value}`)
          .join('; ');
      }
    }
''')
_CJ_FIX = d('''
    export interface Cookie {
      name: string;
      value: string;
      domain: string;
      path: string;
      hostOnly: boolean;
      secure: boolean;
      expires: number | null; // epoch ms, null = session
      created: number;
    }

    function domainMatch(host: string, domain: string): boolean {
      if (host === domain) return true;
      if (/^[0-9.]+$/.test(host) || host.includes(':')) return false;
      return host.endsWith('.' + domain);
    }

    function defaultPath(pathname: string): string {
      if (!pathname.startsWith('/')) return '/';
      const i = pathname.lastIndexOf('/');
      return i <= 0 ? '/' : pathname.slice(0, i);
    }

    function pathMatch(reqPath: string, cookiePath: string): boolean {
      if (reqPath === cookiePath) return true;
      if (!reqPath.startsWith(cookiePath)) return false;
      return cookiePath.endsWith('/') || reqPath[cookiePath.length] === '/';
    }

    export class CookieJar {
      private cookies: Cookie[] = [];
      private counter = 0;
      private order = new Map<Cookie, number>();

      /** Store a Set-Cookie header received from `url` at time `now` (epoch ms). Returns false if ignored. */
      setCookie(header: string, url: string, now: number): boolean {
        const u = new URL(url);
        const host = u.hostname.toLowerCase();
        const parts = header.split(';');
        const pair = parts[0];
        const eqi = pair.indexOf('=');
        if (eqi < 0) return false;
        const name = pair.slice(0, eqi).trim();
        const value = pair.slice(eqi + 1).trim();
        if (name === '') return false;
        let domainAttr: string | null = null;
        let pathAttr: string | null = null;
        let maxAge: number | null = null;
        let expiresAttr: number | null = null;
        let secure = false;
        for (const raw of parts.slice(1)) {
          const i = raw.indexOf('=');
          const k = (i < 0 ? raw : raw.slice(0, i)).trim().toLowerCase();
          const v = i < 0 ? '' : raw.slice(i + 1).trim();
          if (k === 'domain') {
            let dv = v.toLowerCase();
            if (dv.startsWith('.')) dv = dv.slice(1);
            if (dv !== '') domainAttr = dv;
          } else if (k === 'path') {
            pathAttr = v.startsWith('/') ? v : null;
          } else if (k === 'max-age') {
            if (/^-?[0-9]+$/.test(v)) maxAge = Number(v);
          } else if (k === 'expires') {
            const t = Date.parse(v);
            if (!Number.isNaN(t)) expiresAttr = t;
          } else if (k === 'secure') {
            secure = true;
          }
        }
        let domain = host;
        let hostOnly = true;
        if (domainAttr !== null) {
          if (!domainMatch(host, domainAttr)) return false;
          domain = domainAttr;
          hostOnly = false;
        }
        if (secure && u.protocol !== 'https:') return false;
        const path = pathAttr ?? defaultPath(u.pathname);
        let expires: number | null = null;
        if (maxAge !== null) expires = maxAge <= 0 ? -Infinity : now + maxAge * 1000;
        else if (expiresAttr !== null) expires = expiresAttr;
        const idx = this.cookies.findIndex((c) => c.name === name && c.domain === domain && c.path === path);
        let created = now;
        if (idx >= 0) {
          created = this.cookies[idx].created;
          const old = this.cookies[idx];
          this.cookies.splice(idx, 1);
          const ord = this.order.get(old) as number;
          this.order.delete(old);
          if (expires !== null && expires <= now) return true;
          const c: Cookie = { name, value, domain, path, hostOnly, secure, expires, created };
          this.cookies.push(c);
          this.order.set(c, ord);
          return true;
        }
        if (expires !== null && expires <= now) return true;
        const c: Cookie = { name, value, domain, path, hostOnly, secure, expires, created };
        this.cookies.push(c);
        this.order.set(c, this.counter++);
        return true;
      }

      /** The Cookie request header for `url` at time `now`, or '' if none apply. */
      getCookieHeader(url: string, now: number): string {
        const u = new URL(url);
        const host = u.hostname.toLowerCase();
        this.cookies = this.cookies.filter((c) => c.expires === null || c.expires > now);
        return this.cookies
          .filter((c) => (c.hostOnly ? host === c.domain : domainMatch(host, c.domain)))
          .filter((c) => pathMatch(u.pathname || '/', c.path))
          .filter((c) => !c.secure || u.protocol === 'https:')
          .sort((a, b) => b.path.length - a.path.length || a.created - b.created
                          || (this.order.get(a) as number) - (this.order.get(b) as number))
          .map((c) => `${c.name}=${c.value}`)
          .join('; ');
      }
    }
''')
TASKS.append(_t("cookie-jar", "multi-bug", '''
    # cookies: make the cookie jar follow RFC 6265

    `src/cookies.ts` stores `Set-Cookie` headers and builds `Cookie` request headers, but it leaks cookies across
    sites. Implement RFC 6265 storage and retrieval for these attributes (`now` is epoch milliseconds):

    - The name/value pair is split at the FIRST `=` (values may contain `=`); both are trimmed. A header with no
      `=` or an empty name is ignored (`setCookie` returns `false`). Attribute names are case-insensitive;
      unknown attributes are ignored.
    - `Domain`: leading `.` dropped, lower-cased; an empty value is ignored. It must domain-match the request
      host (the host equals it, or ends with `.` + it, and the host is not an IP address), else the cookie is
      rejected (`false`). Without `Domain` the cookie is host-only: sent only to that exact host.
    - `Path`: used if it starts with `/`; otherwise the default path (the request path up to, not including, its
      last `/`; `/` if that leaves nothing). Path matching follows RFC 6265 5.1.4 (`/docs` matches `/docs`,
      `/docs/` and `/docs/x`, not `/docsx`).
    - `Max-Age` (integer seconds; `<= 0` means expire immediately) wins over `Expires` (any date `Date.parse`
      understands); an unparsable value is ignored. A cookie without either is a session cookie. A cookie whose
      expiry is `<= now` is not sent (and, if it replaces an existing one, deletes it).
    - `Secure` cookies are only accepted from and sent to `https:` URLs.
    - A cookie with the same name, domain and path replaces the old one but keeps the old creation time.
    - `getCookieHeader(url, now)` returns `name=value` pairs joined by `"; "`, ordered by longer path first, then
      earlier creation time, then earlier insertion.
''', {"src/cookies.ts": _CJ_BUG}, {"src/cookies.ts": _CJ_FIX}, '''
    import { CookieJar } from '../src/cookies';
    const jar = new CookieJar();
    jar.setCookie('sid=abc; Path=/', 'https://shop.example/cart', 0);
    if (jar.getCookieHeader('https://shop.example/', 1) !== 'sid=abc') process.exit(1);
    console.log('OK');
''', '''
    import { CookieJar } from '../src/cookies';
    async function main(): Promise<void> {
      const j = new CookieJar();
      eq(j.setCookie('a=1', 'https://www.example.com/docs/page', 1000), true);
      eq(j.getCookieHeader('https://www.example.com/docs/other', 2000), 'a=1');
      eq(j.getCookieHeader('https://www.example.com/', 2000), '');
      eq(j.getCookieHeader('https://sub.www.example.com/docs/x', 2000), '');
      eq(j.setCookie('b=x=y==; Domain=.Example.COM; Path=/', 'https://www.example.com/', 1000), true);
      eq(j.getCookieHeader('https://api.example.com/', 2000), 'b=x=y==');
      eq(j.getCookieHeader('https://notexample.com/', 2000), '');
      eq(j.getCookieHeader('https://example.com/', 2000), 'b=x=y==');
      eq(j.setCookie('c=1; Domain=evil.com', 'https://www.example.com/', 1000), false);
      eq(j.setCookie('c=1; Domain=ample.com', 'https://www.example.com/', 1000), false);
      eq(j.setCookie('c=1; Domain=', 'https://h.test/', 1000), true);
      eq(j.getCookieHeader('https://sub.h.test/', 2000), '');
      eq(j.setCookie('ip=1; Domain=0.1', 'http://10.0.0.1/', 1000), false);
      eq(j.setCookie('noequals', 'https://h.test/', 1000), false); eq(j.setCookie('=v', 'https://h.test/', 1000), false);
      const p = new CookieJar();
      p.setCookie('root=r; Path=/', 'https://p.test/', 10);
      p.setCookie('docs=d; Path=/docs', 'https://p.test/', 20);
      p.setCookie('deep=x; path=/docs/api/', 'https://p.test/', 5);
      p.setCookie('rel=1; Path=relative', 'https://p.test/a/b/c', 30);
      p.setCookie('early=e; Path=/', 'https://p.test/', 1);
      eq(p.getCookieHeader('https://p.test/docs', 100), 'docs=d; early=e; root=r');
      eq(p.getCookieHeader('https://p.test/docs/', 100), 'docs=d; early=e; root=r');
      eq(p.getCookieHeader('https://p.test/docsx', 100), 'early=e; root=r');
      eq(p.getCookieHeader('https://p.test/docs/api/v1', 100), 'deep=x; docs=d; early=e; root=r');
      eq(p.getCookieHeader('https://p.test/docs/api', 100), 'docs=d; early=e; root=r');
      eq(p.getCookieHeader('https://p.test/a/b/zz', 100), 'rel=1; early=e; root=r');
      eq(p.getCookieHeader('https://p.test/a/bc', 100), 'early=e; root=r');
      const t = new CookieJar();
      t.setCookie('s=1; Max-Age=10; Expires=Wed, 01 Jan 2003 00:00:00 GMT', 'https://t.test/', 0);
      t.setCookie('e=2; Expires=Thu, 01 Jan 1970 00:00:05 GMT', 'https://t.test/', 0);
      t.setCookie('bad=3; Max-Age=abc', 'https://t.test/', 0);
      t.setCookie('sess=4; Expires=notadate', 'https://t.test/', 0);
      eq(t.getCookieHeader('https://t.test/', 4999), 's=1; e=2; bad=3; sess=4');
      eq(t.getCookieHeader('https://t.test/', 5000), 's=1; bad=3; sess=4');
      eq(t.getCookieHeader('https://t.test/', 10000), 'bad=3; sess=4');
      eq(t.setCookie('bad=gone; Max-Age=0', 'https://t.test/', 20000), true);
      eq(t.getCookieHeader('https://t.test/', 20001), 'sess=4');
      t.setCookie('sess=new; Max-Age=-5', 'https://t.test/', 20002);
      eq(t.getCookieHeader('https://t.test/', 20003), '');
      const s = new CookieJar();
      eq(s.setCookie('tok=1; Secure', 'http://s.test/', 0), false);
      eq(s.setCookie('tok=1; secure; HttpOnly', 'https://s.test/', 0), true);
      eq(s.getCookieHeader('http://s.test/', 1), ''); eq(s.getCookieHeader('https://s.test/', 1), 'tok=1');
      const r = new CookieJar();
      r.setCookie('a=1', 'https://r.test/', 100);
      r.setCookie('b=2', 'https://r.test/', 200);
      r.setCookie('a=3', 'https://r.test/', 300);
      r.setCookie('c=4', 'https://r.test/', 100);
      eq(r.getCookieHeader('https://r.test/', 400), 'a=3; c=4; b=2');
      r.setCookie('a=5; Path=/x', 'https://r.test/', 500);
      eq(r.getCookieHeader('https://r.test/x', 600), 'a=5; a=3; c=4; b=2');
      r.setCookie('A=6', 'https://R.TEST/', 700);
      eq(r.getCookieHeader('https://r.test/', 800), 'a=3; c=4; b=2; A=6');
    }
'''))

# ---------------------------------------------------------------------------------------------- 4 text index
_IX_BUG = d('''
    /** A tiny full-text index: documents are bags of lower-case alphanumeric terms. */
    export class TextIndex {
      private postings = new Map<string, Map<string, number>>(); // term -> doc -> count

      private terms(text: string): string[] {
        return text.toLowerCase().split(' ');
      }

      add(doc: string, text: string): void {
        for (const t of this.terms(text)) {
          const m = this.postings.get(t) ?? new Map<string, number>();
          m.set(doc, (m.get(doc) ?? 0) + 1);
          this.postings.set(t, m);
        }
      }

      remove(doc: string): void {
        for (const m of this.postings.values()) m.delete(doc);
      }

      /** Space-separated terms, all required; returns doc ids ranked by total term count. */
      search(query: string): string[] {
        const qs = this.terms(query);
        const scores = new Map<string, number>();
        for (const q of qs) {
          for (const [doc, n] of this.postings.get(q) ?? []) scores.set(doc, (scores.get(doc) ?? 0) + n);
        }
        return [...scores.entries()].sort((a, b) => b[1] - a[1]).map((e) => e[0]);
      }
    }
''')
_IX_FIX = d('''
    /** A tiny full-text index: documents are bags of lower-case alphanumeric terms. */
    export class TextIndex {
      private postings = new Map<string, Map<string, number>>(); // term -> doc -> count
      private docs = new Map<string, string[]>(); // doc -> distinct terms

      private terms(text: string): string[] {
        return text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
      }

      get size(): number {
        return this.docs.size;
      }

      add(doc: string, text: string): void {
        this.remove(doc);
        const ts = this.terms(text);
        for (const t of ts) {
          const m = this.postings.get(t) ?? new Map<string, number>();
          m.set(doc, (m.get(doc) ?? 0) + 1);
          this.postings.set(t, m);
        }
        this.docs.set(doc, [...new Set(ts)]);
      }

      remove(doc: string): boolean {
        const ts = this.docs.get(doc);
        if (!ts) return false;
        for (const t of ts) {
          const m = this.postings.get(t);
          if (!m) continue;
          m.delete(doc);
          if (m.size === 0) this.postings.delete(t);
        }
        this.docs.delete(doc);
        return true;
      }

      termCount(): number {
        return this.postings.size;
      }

      /** Query syntax in SPEC.md; returns doc ids ranked by score, then id. */
      search(query: string): string[] {
        const groups: { any: string[]; }[] = [];
        const excluded: string[] = [];
        const tokens = query.split(/\\s+/).filter((t) => t !== '');
        let pendingOr = false;
        for (const tok of tokens) {
          if (tok === 'OR') { if (groups.length) pendingOr = true; continue; }
          const neg = tok.startsWith('-');
          const ts = this.terms(neg ? tok.slice(1) : tok);
          if (ts.length === 0) { pendingOr = false; continue; }
          if (neg) { excluded.push(...ts); pendingOr = false; continue; }
          if (pendingOr && groups.length) {
            groups[groups.length - 1].any.push(ts[0]);
            for (const extra of ts.slice(1)) groups.push({ any: [extra] });
          } else {
            for (const t of ts) groups.push({ any: [t] });
          }
          pendingOr = false;
        }
        if (groups.length === 0) return [];
        let cand = null as Set<string> | null;
        for (const g of groups) {
          const hit = new Set<string>();
          for (const t of g.any) for (const d of (this.postings.get(t)?.keys() ?? [])) hit.add(d);
          cand = cand === null ? hit : new Set([...cand].filter((d) => hit.has(d)));
        }
        const result = [...(cand ?? [])].filter((d) => !excluded.some((t) => this.postings.get(t)?.has(d)));
        const score = (d: string): number => {
          let s = 0;
          const seen = new Set<string>();
          for (const g of groups) for (const t of g.any) {
            if (seen.has(t)) continue;
            seen.add(t);
            s += this.postings.get(t)?.get(d) ?? 0;
          }
          return s;
        };
        return result.sort((a, b) => score(b) - score(a) || (a < b ? -1 : a > b ? 1 : 0));
      }
    }
''')
TASKS.append(_t("text-index", "multi-bug-extend", '''
    # textindex: fix tokenizing, removal and the query language

    `src/textindex.ts` is the search index of a notes app. Required behaviour:

    - Terms are maximal runs of `[a-z0-9]` after lower-casing (`"Hello, WORLD-42!"` -> `hello`, `world`, `42`).
    - `add(doc, text)` indexes a document; adding an existing id replaces its previous text entirely.
      `remove(doc)` returns whether it existed and must drop terms that no longer occur anywhere:
      `termCount()` is the number of distinct indexed terms, `size` the number of documents.
    - `search(query)`: whitespace-separated tokens. Every plain token's terms are required (AND). `a OR b` makes a
      group where either term suffices; `OR` chains (`a OR b OR c`) and binds tighter than the implicit AND.
      A token starting with `-` excludes documents containing its terms. A token that yields several terms
      (`foo-bar`) counts as several required terms (when it follows `OR`, only its first term joins the group).
      `OR` at the start, at the end, or next to an exclusion is ignored. A query with no positive term returns `[]`.
    - Results are ranked by score descending, then by id ascending (plain string order). The score is the total
      number of occurrences in the document of the distinct positive query terms.
''', {"src/textindex.ts": _IX_BUG}, {"src/textindex.ts": _IX_FIX}, '''
    import { TextIndex } from '../src/textindex';
    const ix = new TextIndex();
    ix.add('a', 'red fish blue fish');
    ix.add('b', 'red car');
    if (JSON.stringify(ix.search('red fish')) !== '["a"]') { console.error(ix.search('red fish')); process.exit(1); }
    console.log('OK');
''', '''
    import { TextIndex } from '../src/textindex';
    async function main(): Promise<void> {
      const ix = new TextIndex();
      ix.add('n1', 'Hello, WORLD-42! hello again');
      ix.add('n2', 'world peace; world cup 2026');
      ix.add('n3', 'cup of tea, hello');
      ix.add('n0', 'tea tea tea and world');
      eq(ix.size, 4);
      eq(ix.search('hello'), ['n1', 'n3']);
      eq(ix.search('HELLO world'), ['n1']);
      eq(ix.search('world'), ['n2', 'n0', 'n1']);
      eq(ix.search('tea OR peace'), ['n0', 'n2', 'n3']);
      eq(ix.search('tea OR peace world'), ['n0', 'n2']);
      eq(ix.search('cup OR tea OR hello'), ['n0', 'n3', 'n1', 'n2']);
      eq(ix.search('world -tea'), ['n2', 'n1']);
      eq(ix.search('world -cup -hello'), ['n0']);
      eq(ix.search('-world'), []); eq(ix.search(''), []); eq(ix.search('   '), []); eq(ix.search('!!!'), []);
      eq(ix.search('OR hello'), ['n1', 'n3']); eq(ix.search('hello OR'), ['n1', 'n3']); eq(ix.search('hello OR -tea'), ['n1']);
      eq(ix.search('world-42'), ['n1']); eq(ix.search('peace OR world-42'), ['n1']);
      eq(ix.search('nothing'), []); eq(ix.search('tea OR nothing'), ['n0', 'n3']);
      eq(ix.search('hello hello'), ['n1', 'n3']);
      const before = ix.termCount();
      ix.add('n1', 'brand new text');
      eq(ix.search('hello'), ['n3']); eq(ix.search('brand'), ['n1']); eq(ix.size, 4);
      eq(ix.termCount(), before - 2 + 3);
      eq(ix.remove('n1'), true); eq(ix.remove('n1'), false); eq(ix.termCount(), before - 2);
      for (const d of ['n0', 'n2', 'n3']) ix.remove(d);
      eq(ix.termCount(), 0); eq(ix.size, 0); eq(ix.search('tea'), []);
      const big = new TextIndex();
      for (let i = 0; i < 3000; i++) big.add('d' + String(i).padStart(4, '0'), `w${i % 7} w${i % 11} common`);
      const r = big.search('w3 OR w5 common -w0');
      ok(r.length > 0);
      eq(r[0], 'd0003');
    }
'''))

# ---------------------------------------------------------------------------------------------- 5 cidr
_CIDR_STUB = d('''
    export interface Cidr {
      base: number; // network address as an unsigned 32-bit integer
      prefix: number;
    }

    export function parseIp(s: string): number {
      throw new Error('not implemented');
    }

    export function formatIp(n: number): string {
      throw new Error('not implemented');
    }

    export function parseCidr(s: string): Cidr {
      throw new Error('not implemented');
    }

    export function contains(c: Cidr, ip: number): boolean {
      throw new Error('not implemented');
    }

    /** Minimal list of CIDRs covering exactly the inclusive range [first, last]. */
    export function rangeToCidrs(first: number, last: number): Cidr[] {
      throw new Error('not implemented');
    }

    /** Minimal sorted list of CIDRs covering exactly the union of the inputs. */
    export function aggregate(list: Cidr[]): Cidr[] {
      throw new Error('not implemented');
    }
''')
_CIDR_FIX = d('''
    export interface Cidr {
      base: number; // network address as an unsigned 32-bit integer
      prefix: number;
    }

    export function parseIp(s: string): number {
      const parts = s.split('.');
      if (parts.length !== 4) throw new Error(`bad IPv4 address ${s}`);
      let n = 0;
      for (const p of parts) {
        if (!/^(0|[1-9][0-9]{0,2})$/.test(p) || Number(p) > 255) throw new Error(`bad IPv4 address ${s}`);
        n = n * 256 + Number(p);
      }
      return n;
    }

    export function formatIp(n: number): string {
      if (!Number.isInteger(n) || n < 0 || n > 0xffffffff) throw new RangeError('not an IPv4 address');
      return [24, 16, 8, 0].map((s) => Math.floor(n / 2 ** s) % 256).join('.');
    }

    function size(prefix: number): number {
      return 2 ** (32 - prefix);
    }

    export function parseCidr(s: string): Cidr {
      const m = /^([^/]+)\\/(0|[1-9][0-9]?)$/.exec(s);
      if (!m) throw new Error(`bad CIDR ${s}`);
      const prefix = Number(m[2]);
      if (prefix > 32) throw new Error(`bad prefix in ${s}`);
      const ip = parseIp(m[1]);
      if (ip % size(prefix) !== 0) throw new Error(`host bits set in ${s}`);
      return { base: ip, prefix };
    }

    export function contains(c: Cidr, ip: number): boolean {
      return ip >= c.base && ip < c.base + size(c.prefix);
    }

    /** Minimal list of CIDRs covering exactly the inclusive range [first, last]. */
    export function rangeToCidrs(first: number, last: number): Cidr[] {
      if (first > last) throw new RangeError('first > last');
      formatIp(first); formatIp(last);
      const out: Cidr[] = [];
      let cur = first;
      while (cur <= last) {
        let prefix = 32;
        while (prefix > 0) {
          const bigger = size(prefix - 1);
          if (cur % bigger !== 0 || cur + bigger - 1 > last) break;
          prefix--;
        }
        out.push({ base: cur, prefix });
        cur += size(prefix);
      }
      return out;
    }

    /** Minimal sorted list of CIDRs covering exactly the union of the inputs. */
    export function aggregate(list: Cidr[]): Cidr[] {
      const ranges = list.map((c) => [c.base, c.base + size(c.prefix) - 1] as [number, number]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      const merged: [number, number][] = [];
      for (const r of ranges) {
        const last = merged[merged.length - 1];
        if (last && r[0] <= last[1] + 1) last[1] = Math.max(last[1], r[1]);
        else merged.push([r[0], r[1]]);
      }
      return merged.flatMap(([a, b]) => rangeToCidrs(a, b));
    }
''')
TASKS.append(_t("ipv4-cidr", "implement", '''
    # cidr: implement IPv4 CIDR arithmetic

    Implement the functions in `src/cidr.ts`. Addresses are unsigned 32-bit integers held in `number`
    (`0..4294967295`); never let them go negative.

    - `parseIp(s)`: dotted quad of four decimal octets `0..255` without leading zeros (`01` is invalid), nothing
      else (no spaces, no empty parts). `formatIp(n)` is the inverse (`RangeError` outside the range or for
      non-integers). Invalid input to the parsers throws `Error`.
    - `parseCidr("a.b.c.d/p")`: `p` is `0..32` without leading zeros; host bits must be zero (`10.0.0.1/8` throws).
    - `contains(cidr, ip)`.
    - `rangeToCidrs(first, last)`: the minimal list of CIDR blocks that covers exactly the inclusive range, in
      ascending order (`RangeError` if `first > last` or either is not an address). Must handle the full range
      `0.0.0.0 - 255.255.255.255` (one `/0`).
    - `aggregate(list)`: the minimal ascending list of blocks covering exactly the union of the inputs
      (overlapping, duplicate, nested and adjacent blocks merge; `[]` gives `[]`).
''', {"src/cidr.ts": _CIDR_STUB}, {"src/cidr.ts": _CIDR_FIX}, '''
    import { formatIp, parseIp } from '../src/cidr';
    if (formatIp(parseIp('192.168.1.10')) !== '192.168.1.10') process.exit(1);
    console.log('OK');
''', '''
    import { aggregate, contains, Cidr, formatIp, parseCidr, parseIp, rangeToCidrs } from '../src/cidr';
    const show = (cs: Cidr[]) => cs.map((c) => `${formatIp(c.base)}/${c.prefix}`);
    async function main(): Promise<void> {
      eq(parseIp('255.255.255.255'), 4294967295); eq(parseIp('0.0.0.0'), 0); eq(parseIp('10.1.2.3'), 167838211);
      eq(formatIp(4294967295), '255.255.255.255'); eq(formatIp(167838211), '10.1.2.3');
      for (const bad of ['1.2.3', '1.2.3.4.5', '256.1.1.1', '01.2.3.4', '1.2.3.-4', '1..3.4', ' 1.2.3.4', '1.2.3.4 ', 'a.b.c.d', '1.2.3.4/8', '']) {
        throws(() => parseIp(bad), bad);
      }
      throws(() => formatIp(-1)); throws(() => formatIp(2 ** 32)); throws(() => formatIp(1.5));
      eq(parseCidr('10.0.0.0/8'), { base: 167772160, prefix: 8 }); eq(parseCidr('0.0.0.0/0'), { base: 0, prefix: 0 });
      eq(parseCidr('255.255.255.255/32'), { base: 4294967295, prefix: 32 }); eq(parseCidr('128.0.0.0/1'), { base: 2147483648, prefix: 1 });
      for (const bad of ['10.0.0.1/8', '10.0.0.0/33', '10.0.0.0/08', '10.0.0.0', '10.0.0.0/', '10.0.0.0/-1', '10.0.0.0/8/1', '/8']) {
        throws(() => parseCidr(bad), bad);
      }
      const c = parseCidr('192.168.0.0/16');
      eq(contains(c, parseIp('192.168.255.255')), true); eq(contains(c, parseIp('192.169.0.0')), false);
      eq(contains(parseCidr('0.0.0.0/0'), 4294967295), true); eq(contains(parseCidr('128.0.0.0/1'), 2147483647), false);
      eq(show(rangeToCidrs(parseIp('10.0.0.0'), parseIp('10.0.0.255'))), ['10.0.0.0/24']);
      eq(show(rangeToCidrs(parseIp('10.0.0.1'), parseIp('10.0.0.6'))), ['10.0.0.1/32', '10.0.0.2/31', '10.0.0.4/31', '10.0.0.6/32']);
      eq(show(rangeToCidrs(0, 4294967295)), ['0.0.0.0/0']);
      eq(show(rangeToCidrs(1, 4294967295)).length, 32);
      eq(show(rangeToCidrs(4294967295, 4294967295)), ['255.255.255.255/32']);
      eq(show(rangeToCidrs(parseIp('192.168.1.100'), parseIp('192.168.3.7'))),
         ['192.168.1.100/30', '192.168.1.104/29', '192.168.1.112/28', '192.168.1.128/25', '192.168.2.0/24', '192.168.3.0/29']);
      throws(() => rangeToCidrs(5, 4)); throws(() => rangeToCidrs(0, 2 ** 32));
      eq(aggregate([]), []);
      eq(show(aggregate(['10.0.1.0/24', '10.0.0.0/24', '10.0.0.128/25', '10.0.2.0/23', '10.0.0.0/24'].map(parseCidr))), ['10.0.0.0/22']);
      eq(show(aggregate(['0.0.0.0/1', '128.0.0.0/1'].map(parseCidr))), ['0.0.0.0/0']);
      eq(show(aggregate(['10.0.0.0/32', '10.0.0.2/32', '10.0.0.3/32'].map(parseCidr))), ['10.0.0.0/32', '10.0.0.2/31']);
      eq(show(aggregate(['10.0.0.1/32', '10.0.0.2/32'].map(parseCidr))), ['10.0.0.1/32', '10.0.0.2/32']);
      eq(show(aggregate(['255.255.255.254/31', '255.255.255.255/32', '0.0.0.0/32'].map(parseCidr))), ['0.0.0.0/32', '255.255.255.254/31']);
    }
'''))

# ---------------------------------------------------------------------------------------------- 6 DI container
_DI_BUG = d('''
    export type Scope = 'singleton' | 'transient';
    export type Factory<T> = (c: Container) => T;

    export class Container {
      private regs = new Map<string, { factory: Factory<unknown>; scope: Scope }>();
      private cache = new Map<string, unknown>();

      constructor(private parent?: Container) {}

      register<T>(token: string, factory: Factory<T>, scope: Scope = 'transient'): void {
        this.regs.set(token, { factory, scope });
      }

      resolve<T>(token: string): T {
        const r = this.regs.get(token);
        if (!r) return this.parent!.resolve<T>(token);
        if (r.scope === 'singleton') {
          if (!this.cache.has(token)) this.cache.set(token, r.factory(this));
          return this.cache.get(token) as T;
        }
        return r.factory(this) as T;
      }

      child(): Container {
        return new Container(this);
      }
    }
''')
_DI_FIX = d('''
    export type Scope = 'singleton' | 'transient' | 'scoped';
    export type Factory<T> = (c: Container) => T;

    export class ResolutionError extends Error {}

    export class Container {
      private regs = new Map<string, { factory: Factory<unknown>; scope: Scope }>();
      private cache = new Map<string, unknown>();
      private stack: string[];

      constructor(private parent?: Container, stack?: string[]) {
        this.stack = stack ?? (parent ? parent.stack : []);
      }

      register<T>(token: string, factory: Factory<T>, scope: Scope = 'transient'): void {
        if (this.regs.has(token)) throw new ResolutionError(`duplicate registration: ${token}`);
        this.regs.set(token, { factory, scope });
      }

      has(token: string): boolean {
        return this.regs.has(token) || (this.parent?.has(token) ?? false);
      }

      private owner(token: string): Container | undefined {
        if (this.regs.has(token)) return this;
        return this.parent?.owner(token);
      }

      resolve<T>(token: string): T {
        return this.resolveFrom<T>(token, this);
      }

      private resolveFrom<T>(token: string, requester: Container): T {
        const owner = requester.owner(token);
        if (!owner) throw new ResolutionError(`no provider for ${token}` + (this.stack.length ? ` (needed by ${this.stack[this.stack.length - 1]})` : ''));
        const reg = owner.regs.get(token)!;
        const holder = reg.scope === 'singleton' ? owner : reg.scope === 'scoped' ? requester : null;
        if (holder && holder.cache.has(token)) return holder.cache.get(token) as T;
        const i = this.stack.indexOf(token);
        if (i >= 0) throw new ResolutionError(`cycle: ${[...this.stack.slice(i), token].join(' -> ')}`);
        this.stack.push(token);
        let value: unknown;
        try {
          // Singletons only see the container they were registered in; other scopes see the requester.
          value = reg.factory(holder === owner ? owner : requester);
        } finally {
          this.stack.pop();
        }
        if (holder) holder.cache.set(token, value);
        return value as T;
      }

      child(): Container {
        return new Container(this);
      }
    }
''')
TASKS.append(_t("di-container", "multi-bug-extend", '''
    # di: fix the dependency-injection container

    `src/di.ts` is a small DI container with child containers. Problems: an unknown token crashes with a
    `TypeError`, a dependency cycle overflows the stack, a singleton registered in a parent is re-created when a
    child resolves it (and may capture the child's overrides), and duplicate registrations silently overwrite.
    Required:

    - `register(token, factory, scope)` throws `ResolutionError` (exported, extends `Error`) if the token is already
      registered in THIS container (a child may override a parent's token). `has(token)` checks this container
      and its ancestors.
    - `resolve(token)` finds the nearest registration walking up from the container it is called on. Unknown tokens
      throw `ResolutionError` whose message starts with `no provider for <token>`.
    - Scopes: `transient` creates a new value on every resolve; `singleton` creates one value per registering
      container, cached there and shared by all descendants, and its factory receives the REGISTERING container
      (so it never sees child overrides); `scoped` (new) caches one value per container that resolves it, and
      its factory receives that container.
    - Cycles throw `ResolutionError` with the message `cycle: A -> B -> A` (the tokens from the first repeated
      token to the repeat). After any error the container must remain usable (no leftover state).
''', {"src/di.ts": _DI_BUG}, {"src/di.ts": _DI_FIX}, '''
    import { Container } from '../src/di';
    const c = new Container();
    c.register('n', () => 42);
    if (c.resolve<number>('n') !== 42) process.exit(1);
    console.log('OK');
''', '''
    import { Container, ResolutionError } from '../src/di';
    function errOf(fn: () => unknown): string {
      try { fn(); } catch (e) { ok(e instanceof ResolutionError, 'ResolutionError'); return (e as Error).message; }
      return 'no error';
    }
    async function main(): Promise<void> {
      const root = new Container();
      let made = 0;
      root.register('config', () => ({ env: 'prod' }), 'singleton');
      root.register('db', (c) => ({ id: ++made, cfg: c.resolve<{ env: string }>('config') }), 'singleton');
      root.register('req', () => ({ t: Math.random() }), 'transient');
      root.register('session', (c) => ({ cfg: c.resolve<{ env: string }>('config'), n: ++made }), 'scoped');
      const child = root.child();
      child.register('config', () => ({ env: 'test' }), 'singleton');
      const d1 = child.resolve<{ id: number; cfg: { env: string } }>('db');
      const d2 = root.resolve<{ id: number }>('db');
      ok(d1 === d2, 'singleton shared with descendants'); eq(d1.cfg.env, 'prod');
      ok(root.resolve('req') !== root.resolve('req'));
      const s1 = child.resolve<{ cfg: { env: string }; n: number }>('session');
      ok(s1 === child.resolve('session')); eq(s1.cfg.env, 'test');
      const s2 = root.resolve<{ cfg: { env: string } }>('session');
      ok(s1 !== s2); eq(s2.cfg.env, 'prod');
      const g = child.child();
      ok(g.resolve('session') !== s1); eq(g.resolve<{ cfg: { env: string } }>('session').cfg.env, 'test');
      ok(errOf(() => root.register('db', () => 1)) !== 'no error');
      child.register('db', () => 'override');
      eq(child.resolve('db'), 'override'); eq(root.has('db'), true); eq(g.has('db'), true); eq(root.has('nope'), false);
      ok(errOf(() => g.resolve('nope')).startsWith('no provider for nope'));
      const cy = new Container();
      cy.register('A', (c) => c.resolve('B'));
      cy.register('B', (c) => c.resolve('C'));
      cy.register('C', (c) => c.resolve('A'), 'singleton');
      cy.register('D', (c) => c.resolve('D'));
      cy.register('E', () => 'e');
      eq(errOf(() => cy.resolve('A')), 'cycle: A -> B -> C -> A');
      eq(errOf(() => cy.resolve('C')), 'cycle: C -> A -> B -> C');
      eq(errOf(() => cy.resolve('D')), 'cycle: D -> D');
      eq(cy.resolve('E'), 'e');
      cy.register('F', (c) => c.resolve('missing'));
      ok(errOf(() => cy.resolve('F')).startsWith('no provider for missing'));
      eq(cy.resolve('E'), 'e');
      const k = cy.child();
      k.register('X', (c) => [c.resolve('E'), c.resolve('E')]);
      eq(k.resolve('X'), ['e', 'e']);
      eq(errOf(() => k.resolve('B')), 'cycle: B -> C -> A -> B');
    }
'''))

# ---------------------------------------------------------------------------------------------- 7 query builder
_QB_BUG = d('''
    export interface Query {
      text: string;
      values: unknown[];
    }

    export class Select {
      private cols: string[] = ['*'];
      private table = '';
      private wheres: { sql: string; params: unknown[] }[] = [];
      private order: string[] = [];
      private lim: number | null = null;

      static from(table: string): Select {
        const s = new Select();
        s.table = table;
        return s;
      }

      columns(...cols: string[]): this {
        this.cols = cols;
        return this;
      }

      where(sql: string, ...params: unknown[]): this {
        this.wheres.push({ sql, params });
        return this;
      }

      orderBy(col: string, dir: 'asc' | 'desc' = 'asc'): this {
        this.order.push(`${col} ${dir}`);
        return this;
      }

      limit(n: number): this {
        this.lim = n;
        return this;
      }

      build(): Query {
        const values: unknown[] = [];
        let text = `SELECT ${this.cols.join(', ')} FROM ${this.table}`;
        if (this.wheres.length) {
          text += ' WHERE ' + this.wheres.map((w) => {
            values.push(...w.params);
            let i = 0;
            return w.sql.replace(/\\?/g, () => `$${++i}`);
          }).join(' AND ');
        }
        if (this.order.length) text += ' ORDER BY ' + this.order.join(', ');
        if (this.lim !== null) text += ` LIMIT ${this.lim}`;
        return { text, values };
      }
    }
''')
_QB_FIX = d('''
    export interface Query {
      text: string;
      values: unknown[];
    }

    export function ident(name: string): string {
      if (name === '') throw new Error('empty identifier');
      return name.split('.').map((part) => {
        if (part === '') throw new Error(`bad identifier ${name}`);
        return '"' + part.replace(/"/g, '""') + '"';
      }).join('.');
    }

    type Clause = { sql: string; params: unknown[] } | { inCol: string; list: unknown[]; negate: boolean };

    export class Select {
      private cols: string[] = ['*'];
      private table = '';
      private wheres: Clause[] = [];
      private order: string[] = [];
      private lim: number | null = null;
      private off: number | null = null;

      static from(table: string): Select {
        const s = new Select();
        s.table = ident(table);
        return s;
      }

      columns(...cols: string[]): this {
        if (cols.length === 0) throw new Error('columns() needs at least one column');
        this.cols = cols.map(ident);
        return this;
      }

      where(sql: string, ...params: unknown[]): this {
        const n = (sql.match(/\\?/g) ?? []).length;
        if (n !== params.length) throw new Error(`placeholder count ${n} != parameter count ${params.length}`);
        this.wheres.push({ sql, params });
        return this;
      }

      whereIn(col: string, list: unknown[]): this {
        this.wheres.push({ inCol: ident(col), list: [...list], negate: false });
        return this;
      }

      whereNotIn(col: string, list: unknown[]): this {
        this.wheres.push({ inCol: ident(col), list: [...list], negate: true });
        return this;
      }

      orderBy(col: string, dir: 'asc' | 'desc' = 'asc'): this {
        if (dir !== 'asc' && dir !== 'desc') throw new Error('bad direction');
        this.order.push(`${ident(col)} ${dir.toUpperCase()}`);
        return this;
      }

      limit(n: number): this {
        if (!Number.isSafeInteger(n) || n < 0) throw new Error('limit must be a non-negative integer');
        this.lim = n;
        return this;
      }

      offset(n: number): this {
        if (!Number.isSafeInteger(n) || n < 0) throw new Error('offset must be a non-negative integer');
        this.off = n;
        return this;
      }

      build(): Query {
        const values: unknown[] = [];
        let text = `SELECT ${this.cols.join(', ')} FROM ${this.table}`;
        if (this.wheres.length) {
          text += ' WHERE ' + this.wheres.map((w) => {
            if ('inCol' in w) {
              if (w.list.length === 0) return w.negate ? 'TRUE' : 'FALSE';
              const ph = w.list.map((v) => { values.push(v); return `$${values.length}`; });
              return `${w.inCol} ${w.negate ? 'NOT IN' : 'IN'} (${ph.join(', ')})`;
            }
            let k = 0;
            const sql = w.sql.replace(/\\?/g, () => { values.push(w.params[k++]); return `$${values.length}`; });
            return this.wheres.length > 1 ? `(${sql})` : sql;
          }).join(' AND ');
        }
        if (this.order.length) text += ' ORDER BY ' + this.order.join(', ');
        if (this.lim !== null) text += ` LIMIT ${this.lim}`;
        if (this.off !== null) text += ` OFFSET ${this.off}`;
        return { text, values };
      }
    }
''')
TASKS.append(_t("sql-builder", "multi-bug-extend", '''
    # sql: fix the SELECT builder

    `src/sql.ts` builds parameterized PostgreSQL queries. Placeholders restart at `$1` in every `where`, identifiers
    are pasted unquoted (SQL injection through column names), and `limit` accepts anything. Required output:

    - Identifiers (table, columns, `orderBy`, `whereIn`) are double-quoted with embedded `"` doubled; a dotted name
      quotes each part (`u.name` -> `"u"."name"`). An empty name or empty part throws `Error`. Export the helper as
      `ident(name)`. `columns()` with no arguments throws; the default is `*` (unquoted).
    - `where(sql, ...params)`: the number of `?` in `sql` must equal `params.length` (else throw). Each `?` becomes
      `$n`, numbered across the WHOLE query in clause order. With more than one condition, each condition is
      wrapped in parentheses and they are joined with ` AND `; a single condition is not wrapped.
    - New: `whereIn(col, list)` -> `"col" IN ($3, $4)`; an empty list is the condition `FALSE`.
      `whereNotIn(col, list)` -> `"col" NOT IN (...)`; empty is `TRUE`. These conditions are never wrapped in
      parentheses. Later mutation of the passed array must not change the query.
    - `orderBy(col, dir)` renders `"col" ASC` / `"col" DESC`.
    - `limit(n)` / new `offset(n)` take non-negative safe integers (else throw) and render `LIMIT n` then
      `OFFSET n`.
    - `build()` returns `{ text, values }` and may be called repeatedly with the same result.
''', {"src/sql.ts": _QB_BUG}, {"src/sql.ts": _QB_FIX}, '''
    import { Select } from '../src/sql';
    const q = Select.from('users').where('age > ?', 30).build();
    if (q.values.length !== 1) process.exit(1);
    console.log('OK');
''', '''
    import { ident, Select } from '../src/sql';
    async function main(): Promise<void> {
      eq(ident('users'), '"users"'); eq(ident('u.name'), '"u"."name"'); eq(ident('we"ird'), '"we""ird"');
      throws(() => ident('')); throws(() => ident('a..b')); throws(() => ident('.a'));
      eq(Select.from('t').build(), { text: 'SELECT * FROM "t"', values: [] });
      const list = [1, 2];
      const s = Select.from('public.users').columns('id', 'u.email', 'x"y')
        .where('age > ? AND age < ?', 18, 65).whereIn('status', list).where('name ILIKE ?', 'a%')
        .whereNotIn('role', []).whereIn('kind', []).orderBy('created_at', 'desc').orderBy('id').limit(10).offset(20);
      list.push(3);
      const want = {
        text: 'SELECT "id", "u"."email", "x""y" FROM "public"."users" WHERE (age > $1 AND age < $2) AND "status" IN ($3, $4) '
          + 'AND (name ILIKE $5) AND TRUE AND FALSE ORDER BY "created_at" DESC, "id" ASC LIMIT 10 OFFSET 20',
        values: [18, 65, 1, 2, 'a%'],
      };
      eq(s.build(), want); eq(s.build(), want);
      eq(Select.from('t').where('a = ?', null).build(), { text: 'SELECT * FROM "t" WHERE a = $1', values: [null] });
      eq(Select.from('t').whereIn('id', [5]).build(), { text: 'SELECT * FROM "t" WHERE "id" IN ($1)', values: [5] });
      eq(Select.from('t').whereNotIn('id', [5, 6]).where('b').build(),
         { text: 'SELECT * FROM "t" WHERE "id" NOT IN ($1, $2) AND (b)', values: [5, 6] });
      eq(Select.from('t').limit(0).build().text, 'SELECT * FROM "t" LIMIT 0');
      eq(Select.from('t').offset(5).build().text, 'SELECT * FROM "t" OFFSET 5');
      throws(() => Select.from('t').where('a = ? AND b = ?', 1)); throws(() => Select.from('t').where('a = 1', 1));
      throws(() => Select.from('t').columns()); throws(() => Select.from(''));
      for (const bad of [-1, 1.5, NaN, Infinity, 2 ** 60]) { throws(() => Select.from('t').limit(bad)); throws(() => Select.from('t').offset(bad)); }
      throws(() => Select.from('t').orderBy('a', 'sideways' as 'asc'));
      eq(Select.from('t; DROP TABLE x').columns('a" FROM y; --').build().text, 'SELECT "a"" FROM y; --" FROM "t; DROP TABLE x"');
    }
'''))

# ---------------------------------------------------------------------------------------------- 8 retry
_RT_BUG = d('''
    export interface RetryOptions {
      retries: number; // retries after the first attempt
      baseMs: number;
      factor?: number;
      maxMs?: number;
      jitter?: (delayMs: number, attempt: number) => number;
      sleep?: (ms: number) => Promise<void>;
      isRetryable?: (err: unknown) => boolean;
      signal?: { aborted: boolean };
    }

    export async function retry<T>(fn: (attempt: number) => Promise<T>, o: RetryOptions): Promise<T> {
      const sleep = o.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));
      let delay = o.baseMs;
      for (let attempt = 1; ; attempt++) {
        try {
          return await fn(attempt);
        } catch (e) {
          if (attempt > o.retries) throw new Error('retries exhausted');
          await sleep(delay);
          delay *= o.factor ?? 2;
        }
      }
    }
''')
_RT_FIX = d('''
    export interface RetryOptions {
      retries: number; // retries after the first attempt
      baseMs: number;
      factor?: number;
      maxMs?: number;
      jitter?: (delayMs: number, attempt: number) => number;
      sleep?: (ms: number) => Promise<void>;
      isRetryable?: (err: unknown) => boolean;
      signal?: { aborted: boolean };
      onRetry?: (err: unknown, attempt: number, delayMs: number) => void;
    }

    export class AbortError extends Error {}

    export async function retry<T>(fn: (attempt: number) => Promise<T>, o: RetryOptions): Promise<T> {
      if (!Number.isInteger(o.retries) || o.retries < 0) throw new RangeError('retries must be a non-negative integer');
      if (!(o.baseMs >= 0) || !Number.isFinite(o.baseMs)) throw new RangeError('baseMs must be >= 0');
      const factor = o.factor ?? 2;
      const maxMs = o.maxMs ?? Infinity;
      if (!(factor >= 1)) throw new RangeError('factor must be >= 1');
      if (!(maxMs >= 0)) throw new RangeError('maxMs must be >= 0');
      const sleep = o.sleep ?? ((ms: number) => new Promise<void>((r) => setTimeout(r, ms)));
      for (let attempt = 1; ; attempt++) {
        if (o.signal?.aborted) throw new AbortError('aborted');
        try {
          return await fn(attempt);
        } catch (e) {
          if (attempt > o.retries) throw e;
          if (o.isRetryable && !o.isRetryable(e)) throw e;
          let delay = Math.min(o.baseMs * factor ** (attempt - 1), maxMs);
          if (o.jitter) delay = o.jitter(delay, attempt);
          delay = Math.min(Math.max(0, delay), maxMs);
          o.onRetry?.(e, attempt, delay);
          if (o.signal?.aborted) throw new AbortError('aborted');
          await sleep(delay);
        }
      }
    }
''')
TASKS.append(_t("retry-backoff", "multi-bug-extend", '''
    # retry: fix exponential backoff

    `src/retry.ts` retries an async operation. It hides the real error, retries errors that cannot succeed, never
    caps the delay and ignores jitter and cancellation. Required:

    - `fn(attempt)` is called with attempt numbers `1, 2, ...`; at most `retries + 1` attempts. When the last attempt
      fails, or `isRetryable(err)` returns `false`, `retry` rejects with THAT error object (not a wrapper).
    - The delay after failed attempt `k` is `min(baseMs * factor^(k-1), maxMs)` (`factor` defaults to 2, `maxMs` to
      infinity). If `jitter` is given, the delay becomes `jitter(delay, k)`, then clamped to `[0, maxMs]`. Delays use
      `sleep(ms)` (default: `setTimeout`).
    - New: `onRetry(err, k, delayMs)` is called right before each sleep.
    - New: export `AbortError` (extends `Error`). If `signal.aborted` is true before an attempt or before a sleep,
      reject with an `AbortError` without calling `fn` or `sleep` again.
    - Validate options up front (reject with `RangeError`): `retries` a non-negative integer, `baseMs >= 0` and
      finite, `factor >= 1`, `maxMs >= 0`.
''', {"src/retry.ts": _RT_BUG}, {"src/retry.ts": _RT_FIX}, '''
    import { retry } from '../src/retry';
    let n = 0;
    retry(async () => { if (++n < 2) throw new Error('flaky'); return 'ok'; }, { retries: 3, baseMs: 1 }).then((v) => {
      if (v !== 'ok') process.exit(1);
      console.log('OK');
    });
''', '''
    import { AbortError, retry } from '../src/retry';
    async function main(): Promise<void> {
      const slept: number[] = [];
      const sleep = async (ms: number) => { slept.push(ms); };
      const boom = new Error('final');
      let calls: number[] = [];
      let got: unknown = null;
      try {
        await retry(async (a) => { calls.push(a); throw a === 4 ? boom : new Error('e' + a); }, { retries: 3, baseMs: 100, sleep });
      } catch (e) { got = e; }
      ok(got === boom, 'last error is rethrown as is'); eq(calls, [1, 2, 3, 4]); eq(slept, [100, 200, 400]);
      slept.length = 0; calls = [];
      eq(await retry(async (a) => { calls.push(a); if (a < 3) throw 1; return 'v'; }, { retries: 5, baseMs: 10, factor: 3, sleep }), 'v');
      eq(slept, [10, 30]);
      slept.length = 0;
      try { await retry(async (a) => { throw 'x' + a; }, { retries: 6, baseMs: 50, maxMs: 300, sleep }); } catch (e) { eq(e, 'x7'); }
      eq(slept, [50, 100, 200, 300, 300, 300]);
      slept.length = 0;
      const seen: [number, number][] = [];
      try {
        await retry(async () => { throw new Error('j'); }, { retries: 3, baseMs: 100, maxMs: 250, sleep,
          jitter: (d, k) => { seen.push([d, k]); return k === 2 ? -5 : d * 2; } });
      } catch { /* expected */ }
      eq(seen, [[100, 1], [200, 2], [250, 3]]); eq(slept, [200, 0, 250]);
      slept.length = 0; calls = [];
      const fatal = new TypeError('fatal');
      try {
        await retry(async (a) => { calls.push(a); throw a === 2 ? fatal : new Error('soft'); },
          { retries: 9, baseMs: 1, sleep, isRetryable: (e) => !(e instanceof TypeError) });
      } catch (e) { ok(e === fatal); }
      eq(calls, [1, 2]); eq(slept, [1]);
      const log: string[] = [];
      try {
        await retry(async (a) => { throw new Error('r' + a); }, { retries: 2, baseMs: 5, sleep: async (ms) => { log.push('sleep ' + ms); },
          onRetry: (e, k, d) => log.push(`retry ${(e as Error).message} ${k} ${d}`) });
      } catch { /* expected */ }
      eq(log, ['retry r1 1 5', 'sleep 5', 'retry r2 2 10', 'sleep 10']);
      const signal = { aborted: false };
      calls = []; slept.length = 0;
      let ab: unknown = null;
      try {
        await retry(async (a) => { calls.push(a); if (a === 2) signal.aborted = true; throw new Error('x'); },
          { retries: 10, baseMs: 1, sleep, signal });
      } catch (e) { ab = e; }
      ok(ab instanceof AbortError && ab instanceof Error); eq(calls, [1, 2]); eq(slept, [1]);
      let pre: unknown = null; let ran = false;
      try { await retry(async () => { ran = true; return 1; }, { retries: 1, baseMs: 1, signal: { aborted: true } }); } catch (e) { pre = e; }
      ok(pre instanceof AbortError); eq(ran, false);
      for (const bad of [{ retries: -1, baseMs: 1 }, { retries: 1.5, baseMs: 1 }, { retries: 1, baseMs: -1 }, { retries: 1, baseMs: NaN },
                         { retries: 1, baseMs: 1, factor: 0.5 }, { retries: 1, baseMs: 1, maxMs: -1 }, { retries: 1, baseMs: Infinity }]) {
        let e: unknown = null; let called = false;
        try { await retry(async () => { called = true; return 1; }, bad); } catch (x) { e = x; }
        ok(e instanceof RangeError, JSON.stringify(bad)); eq(called, false);
      }
      eq(await retry(async () => 'first', { retries: 0, baseMs: 0 }), 'first');
    }
'''))

# ---------------------------------------------------------------------------------------------- 9 deep merge
_DM_BUG = d('''
    export type Json = null | boolean | number | string | Json[] | { [k: string]: Json };
    export interface MergeOptions {
      arrays?: 'replace' | 'concat';
    }

    function isObj(v: unknown): v is Record<string, Json> {
      return typeof v === 'object' && v !== null;
    }

    /** Deep-merge sources into target (left to right). */
    export function merge(target: Json, sources: Json[], opts: MergeOptions = {}): Json {
      for (const src of sources) {
        if (isObj(target) && isObj(src)) {
          for (const k in src) {
            (target as Record<string, Json>)[k] = merge((target as Record<string, Json>)[k], [src[k]], opts);
          }
        } else {
          target = src;
        }
      }
      return target;
    }
''')
_DM_FIX = d('''
    export type Json = null | boolean | number | string | Json[] | { [k: string]: Json };
    export interface MergeOptions {
      arrays?: 'replace' | 'concat';
    }

    const FORBIDDEN = new Set(['__proto__', 'constructor', 'prototype']);

    function isPlain(v: unknown): v is Record<string, Json> {
      if (typeof v !== 'object' || v === null || Array.isArray(v)) return false;
      const p = Object.getPrototypeOf(v);
      return p === Object.prototype || p === null;
    }

    function clone(v: Json): Json {
      if (Array.isArray(v)) return v.map(clone);
      if (isPlain(v)) {
        const out: Record<string, Json> = {};
        for (const k of Object.keys(v)) if (!FORBIDDEN.has(k) && v[k] !== undefined) out[k] = clone(v[k]);
        return out;
      }
      return v;
    }

    function two(a: Json | undefined, b: Json, opts: MergeOptions): Json {
      if (b === undefined) return a === undefined ? (undefined as unknown as Json) : clone(a);
      if (isPlain(a) && isPlain(b)) {
        const out = clone(a) as Record<string, Json>;
        for (const k of Object.keys(b)) {
          if (FORBIDDEN.has(k) || b[k] === undefined) continue;
          out[k] = Object.prototype.hasOwnProperty.call(out, k) ? two(out[k], b[k], opts) : clone(b[k]);
        }
        return out;
      }
      if (Array.isArray(a) && Array.isArray(b) && opts.arrays === 'concat') return [...a.map(clone), ...b.map(clone)];
      return clone(b);
    }

    /** Deep-merge sources into target (left to right). */
    export function merge(target: Json, sources: Json[], opts: MergeOptions = {}): Json {
      if (opts.arrays !== undefined && opts.arrays !== 'replace' && opts.arrays !== 'concat') {
        throw new TypeError(`unknown arrays strategy ${String(opts.arrays)}`);
      }
      let acc: Json = clone(target);
      for (const s of sources) acc = two(acc, s, opts);
      return acc;
    }
''')
TASKS.append(_t("safe-deep-merge", "multi-bug", '''
    # merge: make deep merge immutable and pollution-safe

    `merge(target, sources, opts)` in `src/merge.ts` merges configuration objects. A security report shows that
    `merge({}, [JSON.parse('{"__proto__": {"admin": true}}')])` makes every object in the process an admin, and
    callers complain that their inputs get mutated. Required:

    - Never mutate `target` or any source; the result shares no objects or arrays with the inputs.
    - Plain objects (prototype `Object.prototype` or `null`) merge recursively, key by key, left to right; for
      every other combination the later value replaces the earlier one (a deep copy of it). Arrays replace by
      default; with `opts.arrays === 'concat'` two arrays are concatenated (earlier first). Any other `arrays`
      value throws `TypeError`.
    - Keys `__proto__`, `constructor` and `prototype` are skipped at every depth, in the target and in the
      sources. Only own enumerable keys are copied. A key whose value is `undefined` is skipped (it never
      overwrites and never appears in the result).
    - Primitives replace objects and vice versa; `null` is a value that replaces. Values that are neither plain
      objects nor arrays (class instances, objects with another prototype) are used as they are.
''', {"src/merge.ts": _DM_BUG}, {"src/merge.ts": _DM_FIX}, '''
    import { merge } from '../src/merge';
    const out = merge({ a: { b: 1 } }, [{ a: { c: 2 } }]);
    if (JSON.stringify(out) !== '{"a":{"b":1,"c":2}}') process.exit(1);
    console.log('OK');
''', '''
    import { Json, merge } from '../src/merge';
    async function main(): Promise<void> {
      const t: Json = { a: { b: [1, 2], c: 'x' }, keep: true };
      const s1: Json = { a: { b: [3], d: null }, n: 5 };
      const snapT = JSON.stringify(t), snapS = JSON.stringify(s1);
      const out = merge(t, [s1]) as Record<string, Json>;
      eq(out, { a: { b: [3], c: 'x', d: null }, keep: true, n: 5 });
      eq(JSON.stringify(t), snapT); eq(JSON.stringify(s1), snapS);
      ((out.a as Record<string, Json>).b as Json[]).push(99);
      eq(JSON.stringify(s1), snapS);
      const o2 = merge({ k: { deep: { x: 1 } } }, []) as Record<string, Record<string, Json>>;
      const src = { k: { deep: { x: 1 } } };
      const o3 = merge({}, [src]) as Record<string, Record<string, Record<string, number>>>;
      o3.k.deep.x = 2; eq(src.k.deep.x, 1); eq(o2, { k: { deep: { x: 1 } } });
      eq(merge({ a: [1, { z: 1 }] }, [{ a: [2] }, { a: [3] }], { arrays: 'concat' }), { a: [1, { z: 1 }, 2, 3] });
      eq(merge([1], [[2]], { arrays: 'concat' }), [1, 2]); eq(merge([1], [[2]]), [2]);
      throws(() => merge({}, [{}], { arrays: 'zip' as 'concat' }));
      const evil = JSON.parse('{"__proto__": {"admin": true}, "x": {"__proto__": {"polluted": 1}, "constructor": {"prototype": {"bad": 1}}, "ok": 1}}');
      const m = merge({}, [evil]) as Record<string, Json>;
      eq(({} as Record<string, unknown>).admin, undefined); eq(({} as Record<string, unknown>).polluted, undefined);
      eq((Object.prototype as Record<string, unknown>).bad, undefined);
      eq(m, { x: { ok: 1 } }); eq(Object.getPrototypeOf(m), Object.prototype);
      eq(Object.keys(m.x as object), ['ok']);
      const t2 = JSON.parse('{"__proto__": {"t": 1}, "prototype": 2, "a": 1}');
      eq(merge(t2, []), { a: 1 });
      eq(merge({ a: 1, b: { c: 1 } }, [{ a: undefined, b: undefined } as unknown as Json]), { a: 1, b: { c: 1 } });
      eq(merge({ a: { b: 1 } }, [{ a: 7 }, { a: { c: 2 } }]), { a: { c: 2 } });
      eq(merge({ a: 1 }, [{ a: null }]), { a: null }); eq(merge({ a: null }, [{ a: { b: 1 } }]), { a: { b: 1 } });
      eq(merge(5, [{ a: 1 }]), { a: 1 }); eq(merge({ a: 1 }, ['s']), 's');
      const nullProto = Object.create(null); nullProto.q = { r: 1 };
      eq(merge({ q: { s: 2 } }, [nullProto]), { q: { s: 2, r: 1 } });
      class Box { v = 1; }
      const boxed = merge({ b: { v: 9, w: 1 } }, [{ b: new Box() as unknown as Json }]) as Record<string, Json>;
      ok((boxed.b as unknown) instanceof Box);
      const inherited = Object.create({ hidden: 1 }); inherited.own = 2;
      eq(merge({}, [{ x: inherited }]), { x: inherited });
      eq(merge({ list: [{ a: 1 }] }, [{ list: [{ b: 2 }] }]), { list: [{ b: 2 }] });
    }
'''))
