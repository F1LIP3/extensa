"""Python showdown tasks (10): multi-file packages with several bugs or missing features each."""

from __future__ import annotations

from common import d, python_task


def _t(family: str, category: str, spec: str, workspace: dict, reference: dict, files: list[str], hidden: str) -> dict:
    h, v = python_task(files, hidden)
    return {"family": family, "category": category, "spec": d(spec), "workspace": workspace, "reference": reference,
            "hidden": h, "verify": v}


TASKS: list[dict] = []

# ------------------------------------------------------------------------------------------------ 0 json patch
_JP_ERR = "class PatchError(ValueError):\n    pass\n\n\nclass PointerError(PatchError):\n    pass\n"
_JP_PTR_BUG = d('''
    from .errors import PointerError


    def parse(ptr):
        """'' -> [], '/a/b' -> ['a', 'b'] (RFC 6901 escapes ~0 and ~1)."""
        if ptr == "":
            return []
        if not ptr.startswith("/"):
            raise PointerError(ptr)
        return [t.replace("~0", "~").replace("~1", "/") for t in ptr[1:].split("/")]


    def index(container, token, allow_end=False):
        """Resolve an array index token."""
        if allow_end and token == "-":
            return len(container)
        try:
            i = int(token)
        except ValueError:
            raise PointerError(token)
        if i > len(container):
            raise PointerError(token)
        return i


    def get(doc, ptr):
        cur = doc
        for tok in parse(ptr):
            if isinstance(cur, dict):
                if tok not in cur:
                    raise PointerError(ptr)
                cur = cur[tok]
            elif isinstance(cur, list):
                cur = cur[index(cur, tok)]
            else:
                raise PointerError(ptr)
        return cur
''')
_JP_PTR_FIX = d('''
    from .errors import PointerError


    def parse(ptr):
        """'' -> [], '/a/b' -> ['a', 'b'] (RFC 6901 escapes ~0 and ~1)."""
        if ptr == "":
            return []
        if not ptr.startswith("/"):
            raise PointerError(ptr)
        return [t.replace("~1", "/").replace("~0", "~") for t in ptr[1:].split("/")]


    def index(container, token, allow_end=False):
        """Resolve an array index token."""
        if allow_end and token == "-":
            return len(container)
        if not token.isdigit() or (len(token) > 1 and token[0] == "0") or not token.isascii():
            raise PointerError(token)
        i = int(token)
        if i > len(container) or (i == len(container) and not allow_end):
            raise PointerError(token)
        return i


    def get(doc, ptr):
        cur = doc
        for tok in parse(ptr):
            if isinstance(cur, dict):
                if tok not in cur:
                    raise PointerError(ptr)
                cur = cur[tok]
            elif isinstance(cur, list):
                cur = cur[index(cur, tok)]
            else:
                raise PointerError(ptr)
        return cur
''')
_JP_PATCH_BUG = d('''
    from .errors import PatchError, PointerError
    from .pointer import get, index, parse


    def _parent(doc, path):
        toks = parse(path)
        if not toks:
            raise PatchError("no parent for the root")
        return get(doc, "".join("/" + t.replace("~", "~0").replace("/", "~1") for t in toks[:-1])), toks[-1]


    def _add(doc, path, value):
        if path == "":
            return value
        parent, last = _parent(doc, path)
        if isinstance(parent, dict):
            parent[last] = value
        elif isinstance(parent, list):
            parent.insert(index(parent, last, allow_end=True), value)
        else:
            raise PatchError(path)
        return doc


    def _remove(doc, path):
        parent, last = _parent(doc, path)
        if isinstance(parent, dict):
            del parent[last]
        else:
            del parent[index(parent, last)]
        return doc


    def apply(doc, ops):
        """Apply an RFC 6902 patch and return the new document."""
        for op in ops:
            kind = op["op"]
            if kind == "add":
                doc = _add(doc, op["path"], op["value"])
            elif kind == "remove":
                doc = _remove(doc, op["path"])
            elif kind == "replace":
                doc = _remove(doc, op["path"])
                doc = _add(doc, op["path"], op["value"])
            else:
                raise NotImplementedError(kind)
        return doc
''')
_JP_PATCH_FIX = d('''
    import copy

    from .errors import PatchError, PointerError
    from .pointer import get, index, parse


    def _parent(doc, path):
        toks = parse(path)
        if not toks:
            raise PatchError("no parent for the root")
        return get(doc, "".join("/" + t.replace("~", "~0").replace("/", "~1") for t in toks[:-1])), toks[-1]


    def _add(doc, path, value):
        if path == "":
            return value
        parent, last = _parent(doc, path)
        if isinstance(parent, dict):
            parent[last] = value
        elif isinstance(parent, list):
            parent.insert(index(parent, last, allow_end=True), value)
        else:
            raise PatchError(path)
        return doc


    def _remove(doc, path):
        if path == "":
            raise PatchError("cannot remove the root")
        parent, last = _parent(doc, path)
        if isinstance(parent, dict):
            if last not in parent:
                raise PointerError(path)
            del parent[last]
        elif isinstance(parent, list):
            del parent[index(parent, last)]
        else:
            raise PatchError(path)
        return doc


    def _json_equal(a, b):
        if isinstance(a, bool) or isinstance(b, bool):
            return type(a) is type(b) and a == b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a == b
        if type(a) is not type(b):
            return False
        if isinstance(a, list):
            return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
        return a == b


    def _need(op, key):
        if key not in op:
            raise PatchError(f"missing {key!r} in {op!r}")
        return op[key]


    def apply(doc, ops):
        """Apply an RFC 6902 patch and return the new document."""
        doc = copy.deepcopy(doc)
        for op in ops:
            kind = _need(op, "op")
            path = _need(op, "path")
            if kind == "add":
                doc = _add(doc, path, copy.deepcopy(_need(op, "value")))
            elif kind == "remove":
                doc = _remove(doc, path)
            elif kind == "replace":
                get(doc, path)
                if path == "":
                    doc = copy.deepcopy(_need(op, "value"))
                else:
                    doc = _remove(doc, path)
                    doc = _add(doc, path, copy.deepcopy(_need(op, "value")))
            elif kind == "move":
                src = _need(op, "from")
                if path != src and path.startswith(src + "/"):
                    raise PatchError("cannot move a value into its own child")
                value = get(doc, src)
                if path == src:
                    continue
                doc = _remove(doc, src)
                doc = _add(doc, path, value)
            elif kind == "copy":
                doc = _add(doc, path, copy.deepcopy(get(doc, _need(op, "from"))))
            elif kind == "test":
                if not _json_equal(get(doc, path), _need(op, "value")):
                    raise PatchError(f"test failed at {path!r}")
            else:
                raise PatchError(f"unknown op {kind!r}")
        return doc
''')
TASKS.append(_t("json-patch", "multi-bug-extend", '''
    # jpatch: finish the JSON Patch implementation

    `jpatch/` implements RFC 6901 JSON Pointer (`jpatch/pointer.py`) and RFC 6902 JSON Patch (`jpatch/patch.py`).
    Users report three classes of problems:

    1. Pointers decode escapes wrongly: `/a~01b` must address the key `a~1b`, and `/m~1n` the key `m/n`.
       Array index tokens must be decimal digits without leading zeros (`0`, `7`, `12`); `01`, `-1`, `+1` and
       ` 1` are errors, and `-` is only accepted by `add` (meaning "append").
    2. `apply(doc, ops)` mutates the caller's document and leaves it half-patched when an operation fails. It must
       be atomic: on any failure raise `PatchError` (or its subclass `PointerError`) and leave `doc` untouched.
       On success it returns a new document and never shares mutable values with `doc` or with the ops.
    3. `move`, `copy` and `test` are missing. Follow RFC 6902: `move` removes `from` then adds at `path` (moving a
       value into one of its own children is an error; moving to the same path is a no-op), `copy` adds a deep copy
       of the value at `from`, and `test` fails unless the value at `path` equals `value` using JSON semantics
       (`1 == 1.0`, but `true` is not `1`). `remove`/`replace` of a missing location, an unknown `op` or a missing
       member (`path`, `value`, `from`) are all `PatchError`s. `replace` at the root replaces the whole document.

    Only the Python standard library is available. Self-test: `python3 tests/smoke.py` should end with the line OK. Hidden tests cover the whole RFC
    behaviour described above.
''', {"jpatch/__init__.py": "from .errors import PatchError, PointerError\nfrom .patch import apply\nfrom .pointer import get\n",
     "jpatch/errors.py": _JP_ERR, "jpatch/pointer.py": _JP_PTR_BUG, "jpatch/patch.py": _JP_PATCH_BUG,
     "tests/smoke.py": d('''
         import sys
         sys.path.insert(0, ".")
         from jpatch import apply, get
         assert get({"a": [1, 2]}, "/a/1") == 2
         assert apply({"a": 1}, [{"op": "add", "path": "/b", "value": 2}]) == {"a": 1, "b": 2}
         print("OK")
     ''')},
    {"jpatch/pointer.py": _JP_PTR_FIX, "jpatch/patch.py": _JP_PATCH_FIX},
    ["jpatch/__init__.py", "jpatch/errors.py", "jpatch/pointer.py", "jpatch/patch.py"], '''
    import copy
    from jpatch import apply, get, PatchError, PointerError
    doc = {"a~1b": 1, "m/n": 2, "a~b": 3, "": 4, "arr": [10, 20, 30]}
    eq(get(doc, "/a~01b"), 1); eq(get(doc, "/m~1n"), 2); eq(get(doc, "/a~0b"), 3); eq(get(doc, "/"), 4)
    eq(get(doc, ""), doc); eq(get(doc, "/arr/0"), 10); eq(get(doc, "/arr/2"), 30)
    for bad in ["/arr/01", "/arr/-1", "/arr/+1", "/arr/ 1", "/arr/3", "/arr/-", "/nope", "arr", "/arr/0/x"]:
        raises(PointerError, get, doc, bad)
    ok = issubclass(PointerError, PatchError) and issubclass(PatchError, ValueError)
    eq(ok, True)
    src = {"foo": [1, {"x": [1]}], "bar": {"baz": 1}}
    keep = copy.deepcopy(src)
    out = apply(src, [{"op": "add", "path": "/foo/1", "value": 9}, {"op": "add", "path": "/foo/-", "value": 7}])
    eq(out, {"foo": [1, 9, {"x": [1]}, 7], "bar": {"baz": 1}}); eq(src, keep)
    out["foo"][2]["x"].append(5); eq(src, keep)
    v = {"deep": [1]}
    out = apply({}, [{"op": "add", "path": "/k", "value": v}]); out["k"]["deep"].append(2); eq(v, {"deep": [1]})
    eq(apply({"a": 1}, []), {"a": 1})
    eq(apply([1, 2], [{"op": "add", "path": "/2", "value": 3}]), [1, 2, 3])
    raises(PatchError, apply, [1, 2], [{"op": "add", "path": "/3", "value": 3}])
    eq(apply({"a": 1}, [{"op": "replace", "path": "", "value": [1]}]), [1])
    eq(apply({"a": 1}, [{"op": "add", "path": "", "value": {"b": 2}}]), {"b": 2})
    raises(PatchError, apply, {"a": 1}, [{"op": "remove", "path": "/b"}])
    raises(PatchError, apply, {"a": 1}, [{"op": "replace", "path": "/b", "value": 1}])
    raises(PatchError, apply, {"a": 1}, [{"op": "frobnicate", "path": "/a"}])
    raises(PatchError, apply, {"a": 1}, [{"op": "add", "path": "/b"}])
    raises(PatchError, apply, {"a": 1}, [{"op": "move", "path": "/b"}])
    raises(PatchError, apply, {"a": 1}, [{"path": "/b", "value": 1}])
    # atomic
    s = {"a": [1, 2], "b": 1}; keep = copy.deepcopy(s)
    raises(PatchError, apply, s, [{"op": "remove", "path": "/a/0"}, {"op": "add", "path": "/b/c", "value": 1}])
    eq(s, keep)
    raises(PatchError, apply, s, [{"op": "replace", "path": "/b", "value": 2}, {"op": "test", "path": "/b", "value": 1}])
    eq(s, keep)
    # move / copy / test
    eq(apply({"a": {"b": 1}, "c": []}, [{"op": "move", "from": "/a/b", "path": "/c/-"}]), {"a": {}, "c": [1]})
    eq(apply([1, 2, 3, 4], [{"op": "move", "from": "/0", "path": "/3"}]), [2, 3, 4, 1])
    eq(apply({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}]), {"a": 1})
    raises(PatchError, apply, {"a": {"b": {}}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}])
    eq(apply({"ab": 1, "a": {}}, [{"op": "move", "from": "/a", "path": "/ab"}]), {"ab": {}})
    raises(PatchError, apply, {"a": 1}, [{"op": "move", "from": "/x", "path": "/y"}])
    out = apply({"a": {"l": [1]}}, [{"op": "copy", "from": "/a", "path": "/b"}])
    out["b"]["l"].append(2); eq(out["a"], {"l": [1]})
    eq(apply({"n": 1}, [{"op": "test", "path": "/n", "value": 1.0}]), {"n": 1})
    raises(PatchError, apply, {"n": 1}, [{"op": "test", "path": "/n", "value": True}])
    raises(PatchError, apply, {"n": True}, [{"op": "test", "path": "/n", "value": 1}])
    raises(PatchError, apply, {"n": [1, {"x": "y"}]}, [{"op": "test", "path": "/n", "value": [1, {"x": "z"}]}])
    eq(apply({"n": [1, {"x": "y"}]}, [{"op": "test", "path": "/n", "value": [1.0, {"x": "y"}]}]), {"n": [1, {"x": "y"}]})
    raises(PatchError, apply, {"n": "1"}, [{"op": "test", "path": "/n", "value": 1}])
    raises(PatchError, apply, {"n": None}, [{"op": "test", "path": "/n", "value": False}])
    raises(PatchError, apply, {}, [{"op": "test", "path": "/missing", "value": None}])
    eq(apply({"k": [{"a": 1}]}, [{"op": "remove", "path": "/k/0/a"}, {"op": "add", "path": "/k/0/b", "value": [True]}]),
       {"k": [{"b": [True]}]})
'''))

# ------------------------------------------------------------------------------------------------ 1 cron
_CRON_STUB = d('''
    """Five-field cron expressions: minute hour day-of-month month day-of-week."""
    import datetime as _dt


    def parse(expr):
        """Return (minutes, hours, days, months, weekdays) as sets of ints. Not implemented yet."""
        raise NotImplementedError


    def next_fire(expr, after):
        """First datetime strictly after `after` (seconds ignored) that matches `expr`. Not implemented yet."""
        raise NotImplementedError
''')
_CRON_FIX = d('''
    """Five-field cron expressions: minute hour day-of-month month day-of-week."""
    import datetime as _dt

    _MONTHS = {m: i + 1 for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
    _DAYS = {d: i for i, d in enumerate("SUN MON TUE WED THU FRI SAT".split())}
    _FIELDS = ((0, 59, {}), (0, 23, {}), (1, 31, {}), (1, 12, _MONTHS), (0, 7, _DAYS))


    def _num(tok, lo, hi, names):
        t = tok.upper()
        if t in names:
            return names[t]
        if not tok.isdigit() or not tok.isascii():
            raise ValueError(f"bad value {tok!r}")
        v = int(tok)
        if not lo <= v <= hi:
            raise ValueError(f"{v} out of range {lo}-{hi}")
        return v


    def _field(text, lo, hi, names):
        out = set()
        if text == "":
            raise ValueError("empty field")
        for part in text.split(","):
            rng, slash, step_s = part.partition("/")
            if slash:
                if not step_s.isdigit() or not step_s.isascii() or int(step_s) == 0:
                    raise ValueError(f"bad step {step_s!r}")
                step = int(step_s)
            else:
                step = 1
            if rng == "*":
                a, b = lo, hi
            elif "-" in rng:
                x, _, y = rng.partition("-")
                a, b = _num(x, lo, hi, names), _num(y, lo, hi, names)
                if a > b:
                    raise ValueError(f"reversed range {rng!r}")
            else:
                a = _num(rng, lo, hi, names)
                b = hi if slash else a
            out.update(range(a, b + 1, step))
        return out


    def parse(expr):
        """Return (minutes, hours, days, months, weekdays) as sets of ints."""
        parts = expr.split()
        if len(parts) != 5:
            raise ValueError("expected 5 fields")
        sets = [_field(p, lo, hi, names) for p, (lo, hi, names) in zip(parts, _FIELDS)]
        if 7 in sets[4]:
            sets[4].discard(7)
            sets[4].add(0)
        return tuple(sets)


    def next_fire(expr, after):
        """First datetime strictly after `after` (seconds ignored) that matches `expr`."""
        mins, hours, days, months, wdays = parse(expr)
        f = expr.split()
        dom_star, dow_star = f[2] == "*", f[4] == "*"
        start = after.replace(second=0, microsecond=0) + _dt.timedelta(minutes=1)
        day = start.date()
        for _ in range(366 * 5 + 2):
            if day.month in months:
                dom_ok = day.day in days
                dow_ok = (day.isoweekday() % 7) in wdays
                if dom_star or dow_star:
                    hit = dom_ok and dow_ok
                else:
                    hit = dom_ok or dow_ok
                if hit:
                    for h in sorted(hours):
                        for m in sorted(mins):
                            cand = _dt.datetime(day.year, day.month, day.day, h, m, tzinfo=after.tzinfo)
                            if cand >= start:
                                return cand
            day += _dt.timedelta(days=1)
        raise ValueError("no matching time within five years")
''')
TASKS.append(_t("cron-next", "implement", '''
    # cron: compute the next fire time

    Implement `parse` and `next_fire` in `cron.py` for standard five-field cron expressions
    (`minute hour day-of-month month day-of-week`, separated by whitespace).

    Each field is a comma-separated list of items. An item is `*`, a value `N`, a range `A-B`, or any of these
    followed by `/S` (step `S >= 1`). `N/S` means `N-max/S`. Ranges: minute 0-59, hour 0-23, day 1-31, month 1-12,
    weekday 0-7 where both 0 and 7 mean Sunday. Months may be written `JAN`..`DEC` and weekdays `SUN`..`SAT`, in
    any case, anywhere a number is allowed. Anything else (wrong field count, out-of-range value, `B < A`, step 0,
    empty item, unknown name) raises `ValueError`.

    `parse(expr)` returns a tuple of five sets of ints; the weekday set uses 0 for Sunday (never 7).

    `next_fire(expr, after)` returns the first `datetime` strictly later than `after`, at whole minutes (seconds
    and microseconds of `after` are ignored; keep `after.tzinfo`). Day matching follows classic cron: if both the
    day-of-month and day-of-week fields are restricted (neither is exactly `*`), a day matches when EITHER
    matches; otherwise both must match. If nothing matches within five years (for example `0 0 30 2 *`), raise
    `ValueError`.

    Only the Python standard library is available. Self-test: `python3 smoke.py` should end with the line OK. Hidden tests exercise every rule above,
    leap years, month ends and year rollover.
''', {"cron.py": _CRON_STUB, "smoke.py": d('''
         import datetime as dt
         from cron import next_fire, parse
         assert parse("0 12 * * *")[1] == {12}
         assert next_fire("30 9 * * *", dt.datetime(2026, 3, 1, 9, 0)) == dt.datetime(2026, 3, 1, 9, 30)
         print("OK")
     ''')}, {"cron.py": _CRON_FIX}, ["cron.py"], '''
    import datetime as dt
    from cron import next_fire, parse
    D = dt.datetime
    eq(parse("*/15 0-4/2 1,15 JAN-mar sun,7"), ({0, 15, 30, 45}, {0, 2, 4}, {1, 15}, {1, 2, 3}, {0}))
    eq(parse("5/20 * * * 1-5")[0], {5, 25, 45}); eq(parse("* * * * 1-5")[4], {1, 2, 3, 4, 5})
    eq(parse("0 0 * * 0-7")[4], {0, 1, 2, 3, 4, 5, 6})
    for bad in ["* * * *", "* * * * * *", "60 * * * *", "* 24 * * *", "* * 0 * *", "* * * 13 *", "* * * * 8",
                "5-1 * * * *", "*/0 * * * *", "1,,2 * * * *", "* * * FOO *", "a * * * *", "-1 * * * *", "1-2-3 * * * *",
                "*/x * * * *", "\\u0661 * * * *"]:
        raises(ValueError, parse, bad)
    eq(next_fire("0 0 * * *", D(2026, 12, 31, 23, 59, 59)), D(2027, 1, 1, 0, 0))
    eq(next_fire("* * * * *", D(2026, 5, 5, 10, 0, 30)), D(2026, 5, 5, 10, 1))
    eq(next_fire("0 0 29 2 *", D(2026, 3, 1)), D(2028, 2, 29, 0, 0))
    eq(next_fire("0 12 31 * *", D(2026, 4, 1)), D(2026, 5, 31, 12, 0))
    eq(next_fire("15 10 * * MON", D(2026, 12, 25, 11, 0)), D(2026, 12, 28, 10, 15))
    # Both restricted: either matches (the 13th or any Friday).
    eq(next_fire("0 0 13 * FRI", D(2026, 1, 1)), D(2026, 1, 2, 0, 0))
    eq(next_fire("0 0 13 * 5", D(2026, 1, 3)), D(2026, 1, 9, 0, 0))
    eq(next_fire("0 0 13 * 5", D(2026, 1, 10)), D(2026, 1, 13, 0, 0))
    # Only one restricted: both must match (Friday the 13th needs dom restricted AND dow restricted -> OR rule).
    eq(next_fire("0 0 * * 5", D(2026, 1, 1)), D(2026, 1, 2, 0, 0))
    eq(next_fire("0 0 */10 * *", D(2026, 1, 1)), D(2026, 1, 11, 0, 0))
    eq(next_fire("0 0 */10 * *", D(2026, 1, 31, 0, 0)), D(2026, 2, 1, 0, 0))
    eq(next_fire("0 0 1 1 7", D(2026, 1, 1, 0, 0)), D(2026, 1, 4, 0, 0))
    eq(next_fire("59 23 * DEC *", D(2026, 1, 1)), D(2026, 12, 1, 23, 59))
    eq(next_fire("0 9-17/4 * * *", D(2026, 6, 1, 13, 0)), D(2026, 6, 1, 17, 0))
    eq(next_fire("0 9-17/4 * * *", D(2026, 6, 1, 17, 0)), D(2026, 6, 2, 9, 0))
    tz = dt.timezone(dt.timedelta(hours=2))
    got = next_fire("0 6 * * *", D(2026, 6, 1, 7, 0, tzinfo=tz)); eq(got, D(2026, 6, 2, 6, 0, tzinfo=tz))
    eq(got.tzinfo is tz, True)
    raises(ValueError, next_fire, "0 0 30 2 *", D(2026, 1, 1))
    raises(ValueError, next_fire, "0 0 31 4,6,9,11 *", D(2026, 1, 1))
    eq(next_fire("0 0 30 2 MON", D(2026, 1, 1)), D(2026, 2, 2, 0, 0))
    # brute-force oracle on random expressions
    import random
    rng = random.Random(7)
    def brute(sets, f, t):
        mins, hours, days, months, wd = sets
        t = t.replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
        for _ in range(60 * 24 * 400):
            dom_ok, dow_ok = t.day in days, (t.isoweekday() % 7) in wd
            day_ok = (dom_ok and dow_ok) if (f[2] == "*" or f[4] == "*") else (dom_ok or dow_ok)
            if t.minute in mins and t.hour in hours and t.month in months and day_ok:
                return t
            t += dt.timedelta(minutes=1)
        return None
    for _ in range(25):
        f = [rng.choice(["*", "*/7", "3,40", "10-20/5"]), rng.choice(["*", "5", "22-23", "*/9"]),
             rng.choice(["*", "1", "28-31", "*/12"]), rng.choice(["*", "2", "FEB-apr", "11,12"]),
             rng.choice(["*", "0", "SAT", "2-4"])]
        e = " ".join(f)
        t = D(2026, rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59))
        want = brute(parse(e), f, t)
        if want is not None:
            eq(next_fire(e, t), want, e)
'''))

# ------------------------------------------------------------------------------------------------ 2 glob
_GLOB_STUB = d('''
    """Path glob matching (see SPEC.md)."""


    def match(pattern, path):
        """Return True if `path` matches `pattern`."""
        # TODO: this only handles patterns without wildcards.
        return pattern == path
''')
_GLOB_FIX = d('''
    """Path glob matching (see SPEC.md)."""
    from functools import lru_cache


    def _segment_tokens(seg):
        """Tokens: ('lit', ch) | ('any',) | ('one',) | ('cls', negate, [(lo, hi)])."""
        toks, i = [], 0
        while i < len(seg):
            ch = seg[i]
            if ch == "\\\\":
                if i + 1 >= len(seg):
                    raise ValueError("dangling escape")
                toks.append(("lit", seg[i + 1]))
                i += 2
            elif ch == "*":
                toks.append(("any",))
                i += 1
            elif ch == "?":
                toks.append(("one",))
                i += 1
            elif ch == "[":
                j = i + 1
                neg = j < len(seg) and seg[j] == "!"
                if neg:
                    j += 1
                ranges, first = [], True
                while j < len(seg) and (seg[j] != "]" or first):
                    c = seg[j]
                    if c == "\\\\":
                        if j + 1 >= len(seg):
                            raise ValueError("dangling escape")
                        c = seg[j + 1]
                        j += 1
                    if j + 2 < len(seg) and seg[j + 1] == "-" and seg[j + 2] != "]":
                        hi = seg[j + 2]
                        if hi == "\\\\":
                            if j + 3 >= len(seg):
                                raise ValueError("dangling escape")
                            hi = seg[j + 3]
                            j += 1
                        if hi < c:
                            raise ValueError("reversed range")
                        ranges.append((c, hi))
                        j += 3
                    else:
                        ranges.append((c, c))
                        j += 1
                    first = False
                if j >= len(seg):
                    raise ValueError("unclosed [")
                toks.append(("cls", neg, ranges))
                i = j + 1
            else:
                toks.append(("lit", ch))
                i += 1
        return toks


    def _seg_match(toks, s):
        @lru_cache(maxsize=None)
        def go(ti, si):
            if ti == len(toks):
                return si == len(s)
            t = toks[ti]
            lead = si == 0 and s.startswith(".")
            if t[0] == "any":
                if lead:
                    return False
                return any(go(ti + 1, k) for k in range(si, len(s) + 1))
            if si >= len(s):
                return False
            ch = s[si]
            if t[0] == "lit":
                return ch == t[1] and go(ti + 1, si + 1)
            if lead:
                return False
            if t[0] == "one":
                return go(ti + 1, si + 1)
            hit = any(lo <= ch <= hi for lo, hi in t[2])
            return hit != t[1] and go(ti + 1, si + 1)
        return go(0, 0)


    def match(pattern, path):
        """Return True if `path` matches `pattern`."""
        psegs = pattern.split("/")
        segs = path.split("/")
        compiled = [None if p == "**" else _segment_tokens(p) for p in psegs]

        @lru_cache(maxsize=None)
        def go(pi, si):
            if pi == len(psegs):
                return si == len(segs)
            if compiled[pi] is None:
                if go(pi + 1, si):
                    return True
                return si < len(segs) and not segs[si].startswith(".") and go(pi, si + 1)
            return si < len(segs) and _seg_match(compiled[pi], segs[si]) and go(pi + 1, si + 1)
        return go(0, 0)
''')
TASKS.append(_t("glob-paths", "implement", '''
    # globmatch: implement path globbing

    `globmatch.match(pattern, path)` must decide whether a `/`-separated path matches a glob pattern. The current
    version only compares strings. Rules (they apply per `/`-separated segment; no wildcard ever matches `/`):

    - `*` matches any run of characters (including none) within one segment.
    - `?` matches exactly one character.
    - `[...]` matches one character from a set: single characters and ranges `a-z`; `[!...]` negates the set.
      A `]` right after `[` or `[!` is a literal member, and a `-` first or last in the set is literal.
    - A segment that is exactly `**` matches zero or more whole segments. `**` inside a longer segment (`a**b`)
      behaves like `*`.
    - `\\` escapes the next character, inside or outside a set, making it literal.
    - Hidden files: `*`, `?` and sets never match a `.` that is the first character of a segment, and `**`
      never consumes a segment starting with `.`. A literal `.` in the pattern does match it.
    - Matching is case-sensitive. A malformed pattern (unclosed `[`, trailing `\\`, reversed range such as `[z-a]`)
      raises `ValueError`.

    Patterns can be long (`a/**/**/**/b/*x*y*z*`); exponential backtracking is not acceptable.

    Only the Python standard library is available. Self-test: `python3 smoke.py` should end with the line OK.
''', {"globmatch.py": _GLOB_STUB, "smoke.py": d('''
         from globmatch import match
         assert match("src/*.py", "src/app.py")
         assert not match("src/*.py", "src/pkg/app.py")
         assert match("src/**/*.py", "src/pkg/app.py")
         print("OK")
     ''')}, {"globmatch.py": _GLOB_FIX}, ["globmatch.py"], r'''
    import time
    from globmatch import match
    T = [("*.txt", "a.txt", True), ("*.txt", "dir/a.txt", False), ("?", "", False), ("?", "a", True),
         ("a?c", "abc", True), ("a?c", "a/c", False), ("[abc]x", "bx", True), ("[!abc]x", "bx", False),
         ("[!abc]x", "dx", True), ("[a-cx-z]", "y", True), ("[a-c]", "d", False), ("[]]", "]", True),
         ("[!]]", "]", False), ("[!]]", "a", True), ("[-a]", "-", True), ("[a-]", "-", True), ("[a-]", "b", False),
         ("**", "", True), ("**", "a/b/c", True), ("**/x", "x", True), ("**/x", "a/b/x", True), ("a/**", "a", True),
         ("a/**", "a/b", True), ("a/**/b", "a/b", True), ("a/**/b", "a/x/y/b", True), ("a/**/b", "a/x/y/c", False),
         ("a**b", "axxb", True), ("a**b", "ax/xb", False), ("*", ".hidden", False), (".*", ".hidden", True),
         ("?hidden", ".hidden", False), ("[.]hidden", ".hidden", False), ("**/*.c", "src/.git/x.c", False),
         ("src/.git/*.c", "src/.git/x.c", True), ("a/*/c", "a/.b/c", False), ("a.*", "a.b", True),
         (r"\*", "*", True), (r"\*", "x", False), (r"[\]]", "]", True), (r"a\?", "a?", True), (r"a\?", "ab", False),
         ("A*", "abc", False), ("*", "", True), ("a/*", "a/", True), ("*/", "a/", True), ("x*y*z", "xyz", True),
         ("x*y*z", "xzyz", True), ("x*y*z", "xzy", False), ("**/**", "a", True), ("a/**/**/b", "a/b", True),
         ("[a-c][!0-9]?", "b.x", True), ("*[!.]", "a.", False), ("*.[ch]", "main.h", True), ("", "", True),
         ("", "a", False), ("a//b", "a//b", True), ("a/**/b", "a//b", True), ("*x", ".x", False)]
    for p, s, want in T:
        eq(match(p, s), want, f"match({p!r}, {s!r})")
    for bad in ["[abc", "abc\\", "[z-a]", "[!", "a/[b/c]"]:
        raises(ValueError, match, bad, "abc")
    t0 = time.time()
    eq(match("a/**/**/**/**/**/**/b/*x*y*z*q*w*e*", "a/" + "c/" * 40 + "b/" + "xyzqw" * 6), False)
    eq(match("*a*a*a*a*a*a*a*a*a*a*b", "a" * 60), False)
    eq(match("**/" * 12 + "z", "/".join("y" * 30)), False)
    eq(time.time() - t0 < 5.0, True)
'''))

# ------------------------------------------------------------------------------------------------ 3 resolver
_RES_STUB = d('''
    """Dependency resolution over an in-memory package index (see SPEC.md)."""


    class ResolutionError(Exception):
        pass


    def parse_constraint(text):
        """Return a predicate int -> bool for a constraint string. Not implemented yet."""
        raise NotImplementedError


    def resolve(index, requirements):
        """Return {name: version} for the best valid resolution. Not implemented yet."""
        raise NotImplementedError
''')
_RES_FIX = d('''
    """Dependency resolution over an in-memory package index (see SPEC.md)."""
    import re


    class ResolutionError(Exception):
        pass


    _CLAUSE = re.compile(r"(==|!=|>=|<=|>|<)([0-9]+)")
    _OPS = {"==": lambda v, n: v == n, "!=": lambda v, n: v != n, ">=": lambda v, n: v >= n,
            "<=": lambda v, n: v <= n, ">": lambda v, n: v > n, "<": lambda v, n: v < n}


    def parse_constraint(text):
        """Return a predicate int -> bool for a constraint string."""
        t = text.replace(" ", "")
        if t == "*":
            return lambda v: True
        clauses = []
        for part in t.split(","):
            m = _CLAUSE.fullmatch(part)
            if not m:
                raise ValueError(f"bad constraint {text!r}")
            clauses.append((_OPS[m.group(1)], int(m.group(2))))
        return lambda v: all(op(v, n) for op, n in clauses)


    def resolve(index, requirements):
        """Return {name: version} for the best valid resolution."""
        for deps in [requirements] + [d for vs in index.values() for d in vs.values()]:
            for c in deps.values():
                parse_constraint(c)
        names = sorted(set(index) | set(requirements) | {n for vs in index.values() for d in vs.values() for n in d})
        options = {n: sorted(index.get(n, {}), reverse=True) + [None] for n in names}

        def consistent(assign, final):
            # Constraints from the roots and from every chosen version, restricted to assigned packages.
            reqs = [requirements] + [index[n][v] for n, v in assign.items() if v is not None]
            for r in reqs:
                for dep, c in r.items():
                    if dep in assign:
                        v = assign[dep]
                        if v is None or not parse_constraint(c)(v):
                            return False
            if final:
                needed = set(requirements)
                for r in reqs[1:]:
                    needed |= set(r)
                if any(assign[n] is not None and n not in needed for n in names):
                    return False
            return True

        def search(i, assign):
            if i == len(names):
                return dict(assign) if consistent(assign, True) else None
            n = names[i]
            for v in options[n]:
                assign[n] = v
                if consistent(assign, False):
                    got = search(i + 1, assign)
                    if got is not None:
                        return got
                del assign[n]
            return None

        got = search(0, {})
        if got is None:
            raise ResolutionError("no valid resolution")
        return {n: v for n, v in sorted(got.items()) if v is not None}
''')
TASKS.append(_t("dep-resolver", "implement", '''
    # pkgres: resolve package versions

    Implement `parse_constraint` and `resolve` in `pkgres.py`.

    An index maps package name -> {version (int) -> {dependency name -> constraint string}}. A constraint is `*`
    or a comma-separated list of clauses `OPn` with `OP` one of `== != >= <= > <` and `n` a non-negative
    integer; all clauses must hold. Spaces are ignored. Anything else raises `ValueError` (`resolve` must check
    every constraint in the requirements and in the whole index up front, before searching).

    `resolve(index, requirements)` picks a version for some set S of packages such that:
    - every package named in `requirements` is in S and satisfies its constraint;
    - for every chosen version, each of its dependencies is in S and satisfies the constraint;
    - S contains nothing else (no package that nobody requires).

    Several resolutions may be valid. Return the best one: compare candidates package by package in alphabetical
    order of name (over all names that appear anywhere in the index or requirements); at the first package where
    they differ, a higher version beats a lower one, and any version beats leaving the package out. Return a
    dict `{name: version}` with keys in alphabetical order. If there is no valid resolution raise
    `pkgres.ResolutionError` (a required package missing from the index also makes resolution impossible).

    Indexes in tests have up to ~10 packages with up to ~6 versions each; keep it fast (prune early).

    Only the Python standard library is available. Self-test: `python3 smoke.py` should end with the line OK.
''', {"pkgres.py": _RES_STUB, "smoke.py": d('''
         from pkgres import resolve
         idx = {"app": {1: {"lib": ">=2"}}, "lib": {1: {}, 2: {}, 3: {}}}
         assert resolve(idx, {"app": "*"}) == {"app": 1, "lib": 3}
         print("OK")
     ''')}, {"pkgres.py": _RES_FIX}, ["pkgres.py"], '''
    import itertools, random, time
    from pkgres import parse_constraint, resolve, ResolutionError
    p = parse_constraint(">=2, <5,!=3")
    eq([v for v in range(7) if p(v)], [2, 4]); eq(parse_constraint("*")(10 ** 9), True)
    eq([v for v in range(5) if parse_constraint("==3")(v)], [3]); eq([v for v in range(5) if parse_constraint(">3")(v)], [4])
    for bad in ["", ">=", "=>2", "2", ">=2,", "~=2", ">=-1", "* ,>1", ">=1.5"]:
        raises(ValueError, parse_constraint, bad)
    raises(ValueError, resolve, {"a": {1: {"b": "bogus"}}, "b": {1: {}}}, {"x": "*"})
    idx = {"web": {1: {"db": "<3"}, 2: {"db": ">=3", "cache": "*"}}, "db": {1: {}, 2: {}, 3: {"log": "==1"}},
           "cache": {1: {"log": ">=2"}}, "log": {1: {}, 2: {}}}
    # web 2 needs db>=3 (needs log==1) and cache (needs log>=2): conflict, so fall back to web 1.
    eq(resolve(idx, {"web": "*"}), {"db": 2, "web": 1})
    r = resolve(idx, {"web": "*", "log": "*"}); eq(r, {"db": 2, "log": 2, "web": 1}); eq(list(r), sorted(r))
    eq(resolve({"a": {1: {}, 2: {}}}, {"a": "<2"}), {"a": 1})
    raises(ResolutionError, resolve, {"a": {1: {}}}, {"a": ">1"})
    raises(ResolutionError, resolve, {"a": {1: {"zz": "*"}}}, {"a": "*"})
    raises(ResolutionError, resolve, {}, {"ghost": "*"})
    eq(resolve({"a": {1: {}}}, {}), {})
    # alphabetical priority: 'a' high beats 'b' high
    idx = {"r": {1: {"a": "*", "b": "*"}}, "a": {1: {"b": "<=2"}, 2: {"b": "==1"}}, "b": {1: {}, 2: {}, 3: {}}}
    eq(resolve(idx, {"r": "*"}), {"a": 2, "b": 1, "r": 1})
    # leaving a package out loses to including it, if both are valid
    idx = {"m": {1: {}, 2: {"opt": "*"}}, "opt": {1: {}}}
    eq(resolve(idx, {"m": "*"}), {"m": 2, "opt": 1})
    idx = {"x": {1: {"y": "*"}, 2: {}}, "y": {1: {}}}
    eq(resolve(idx, {"x": "*"}), {"x": 2})
    def brute(index, reqs):
        names = sorted(set(index) | set(reqs) | {n for vs in index.values() for d in vs.values() for n in d})
        opts = [sorted(index.get(n, {}), reverse=True) + [None] for n in names]
        for combo in itertools.product(*opts):
            a = dict(zip(names, combo))
            need = dict(reqs)
            ok = True
            allreq = [reqs] + [index[n][v] for n, v in a.items() if v is not None]
            needed = set()
            for r in allreq:
                for dn, c in r.items():
                    needed.add(dn)
                    if a[dn] is None or not parse_constraint(c)(a[dn]):
                        ok = False
            if ok and all(v is None or n in needed for n, v in a.items()):
                return {n: v for n, v in a.items() if v is not None}
        return None
    rng = random.Random(11)
    t0 = time.time()
    for trial in range(120):
        names = ["p%d" % i for i in range(rng.randint(2, 5))]
        cons = ["*", ">=2", "<3", "==1", "!=2", ">1,<4", "<=1"]
        index = {}
        for n in names:
            index[n] = {}
            for v in rng.sample(range(1, 5), rng.randint(1, 3)):
                deps = {}
                for o in names:
                    if o > n and rng.random() < 0.4:
                        deps[o] = rng.choice(cons)
                index[n][v] = deps
        reqs = {names[0]: rng.choice(cons)}
        if rng.random() < 0.5:
            reqs[rng.choice(names)] = rng.choice(cons)
        want = brute(index, reqs)
        if want is None:
            raises(ResolutionError, resolve, index, reqs)
        else:
            eq(resolve(index, reqs), want, f"trial {trial}")
    big = {f"q{i}": {v: ({f"q{i + 1}": f">={v - 1}"} if i < 9 else {}) for v in range(1, 7)} for i in range(10)}
    big["q9"] = {1: {}}
    eq(resolve(big, {"q0": "*"}), {"q0": 6, "q1": 6, "q2": 6, "q3": 6, "q4": 6, "q5": 5, "q6": 4, "q7": 3, "q8": 2, "q9": 1})
    eq(time.time() - t0 < 15, True)
'''))

# ------------------------------------------------------------------------------------------------ 4 huffman
_HUF_BUG = d('''
    """Canonical Huffman coding over string symbols (see SPEC.md)."""
    import heapq


    def code_lengths(freqs):
        """Return {symbol: code length} built from symbol frequencies."""
        if len(freqs) == 1:
            return {next(iter(freqs)): 0}
        heap = [(w, [s]) for s, w in freqs.items()]
        heapq.heapify(heap)
        depth = {s: 0 for s in freqs}
        while len(heap) > 1:
            w1, s1 = heapq.heappop(heap)
            w2, s2 = heapq.heappop(heap)
            for s in s1 + s2:
                depth[s] += 1
            heapq.heappush(heap, (w1 + w2, s1 + s2))
        return depth


    def canonical_codes(lengths):
        """Return {symbol: bit string} for the canonical code with these lengths."""
        order = sorted(lengths, key=lambda s: (lengths[s], s))
        codes, code, prev = {}, 0, lengths[order[0]]
        for s in order:
            code <<= lengths[s] - prev
            codes[s] = format(code, f"0{lengths[s]}b")
            code += 1
            prev = lengths[s]
        return codes
''')
_HUF_FIX = d('''
    """Canonical Huffman coding over string symbols (see SPEC.md)."""
    import heapq


    def code_lengths(freqs):
        """Return {symbol: code length} built from symbol frequencies."""
        if not freqs:
            return {}
        if any(w <= 0 for w in freqs.values()):
            raise ValueError("frequencies must be positive")
        if len(freqs) == 1:
            return {next(iter(freqs)): 1}
        heap = [(w, s, [s]) for s, w in freqs.items()]
        heapq.heapify(heap)
        depth = {s: 0 for s in freqs}
        while len(heap) > 1:
            w1, m1, s1 = heapq.heappop(heap)
            w2, m2, s2 = heapq.heappop(heap)
            for s in s1 + s2:
                depth[s] += 1
            heapq.heappush(heap, (w1 + w2, min(m1, m2), s1 + s2))
        return depth


    def canonical_codes(lengths):
        """Return {symbol: bit string} for the canonical code with these lengths."""
        if not lengths:
            return {}
        order = sorted(lengths, key=lambda s: (lengths[s], s))
        codes, code, prev = {}, 0, lengths[order[0]]
        for s in order:
            code <<= lengths[s] - prev
            codes[s] = format(code, f"0{lengths[s]}b")
            code += 1
            prev = lengths[s]
        return codes


    def encode(text, codes):
        try:
            return "".join(codes[ch] for ch in text)
        except KeyError as e:
            raise ValueError(f"symbol {e.args[0]!r} has no code") from None


    def decode(bits, codes):
        rev = {c: s for s, c in codes.items()}
        out, cur = [], ""
        for b in bits:
            if b not in "01":
                raise ValueError("not a bit string")
            cur += b
            if cur in rev:
                out.append(rev[cur])
                cur = ""
        if cur:
            raise ValueError("trailing bits do not form a code")
        return "".join(out)
''')
TASKS.append(_t("canonical-huffman", "multi-bug-extend", '''
    # huff: make canonical Huffman coding correct and complete

    `huff.py` builds canonical Huffman codes, but codes differ between machines and some inputs break it. Fix it
    so that it follows this exact definition, and add `encode`/`decode`:

    - `code_lengths(freqs)`: `freqs` maps single-character symbols to positive int weights (any weight `<= 0`
      raises `ValueError`; `{}` gives `{}`). Repeatedly remove the two lowest nodes and merge them, where nodes are
      ordered by `(weight, smallest symbol in the node)`; a symbol's length is its depth. A single symbol gets
      length 1.
    - `canonical_codes(lengths)`: sort symbols by `(length, symbol)` and assign consecutive codes, shifting left when
      the length grows (the standard canonical construction). Returns `{symbol: '0101...'}`.
    - `encode(text, codes)` returns the concatenated bit string; a symbol without a code raises `ValueError`.
    - `decode(bits, codes)` reverses it; characters other than `0`/`1`, or trailing bits that do not complete a
      code, raise `ValueError`.

    Only the Python standard library is available. Self-test: `python3 smoke.py` should end with the line OK.
''', {"huff.py": _HUF_BUG, "smoke.py": d('''
         from huff import canonical_codes, code_lengths
         lens = code_lengths({"a": 5, "b": 2, "c": 1})
         assert lens == {"a": 1, "b": 2, "c": 2}
         assert canonical_codes(lens) == {"a": "0", "b": "10", "c": "11"}
         print("OK")
     ''')}, {"huff.py": _HUF_FIX}, ["huff.py"], '''
    import heapq, random
    from collections import Counter
    from huff import canonical_codes, code_lengths, decode, encode
    eq(code_lengths({}), {}); eq(canonical_codes({}), {}); eq(code_lengths({"z": 9}), {"z": 1})
    eq(canonical_codes({"z": 1}), {"z": "0"})
    raises(ValueError, code_lengths, {"a": 1, "b": 0}); raises(ValueError, code_lengths, {"a": -2})
    # ties resolved by smallest symbol, regardless of dict insertion order
    f1 = {"d": 1, "c": 1, "b": 1, "a": 1, "e": 2}
    f2 = dict(reversed(list(f1.items())))
    eq(code_lengths(f1), code_lengths(f2))
    def ref_lengths(freqs):
        heap = [(w, s, [s]) for s, w in freqs.items()]
        heapq.heapify(heap); depth = {s: 0 for s in freqs}
        while len(heap) > 1:
            a = heapq.heappop(heap); b = heapq.heappop(heap)
            for s in a[2] + b[2]:
                depth[s] += 1
            heapq.heappush(heap, (a[0] + b[0], min(a[1], b[1]), a[2] + b[2]))
        return depth
    rng = random.Random(5)
    for _ in range(60):
        syms = rng.sample("abcdefghijklmnopqrstuvwxyz0123", rng.randint(2, 20))
        f = {s: rng.choice([1, 1, 2, 3, 5, 8, 100]) for s in syms}
        items = list(f.items()); rng.shuffle(items); f = dict(items)
        lens = code_lengths(f); eq(lens, ref_lengths(f))
        codes = canonical_codes(lens)
        eq(sorted(codes), sorted(f))
        eq(sum(2.0 ** -len(c) for c in codes.values()), 1.0)
        cs = sorted(codes.values())
        eq(all(not cs[i + 1].startswith(cs[i]) for i in range(len(cs) - 1)), True)
        text = "".join(rng.choice(syms) for _ in range(50))
        eq(decode(encode(text, codes), codes), text)
    lens = {"a": 2, "b": 1, "c": 3, "d": 3}
    eq(canonical_codes(lens), {"b": "0", "a": "10", "c": "110", "d": "111"})
    eq(canonical_codes({"x": 3, "y": 3, "z": 2, "w": 2, "v": 2}), {"v": "00", "w": "01", "z": "10", "x": "110", "y": "111"})
    codes = canonical_codes(code_lengths(dict(Counter("mississippi river"))))
    eq(decode(encode("mississippi river", codes), codes), "mississippi river")
    raises(ValueError, encode, "abc", {"a": "0", "b": "1"})
    raises(ValueError, decode, "0102", {"a": "0", "b": "1"})
    raises(ValueError, decode, "1", {"a": "0", "b": "10", "c": "11"})
    eq(decode("", {"a": "0"}), "")
'''))

# ------------------------------------------------------------------------------------------------ 5 stack vm
_VM_BUG = d('''
    """A tiny stack machine (see SPEC.md)."""


    class VMError(Exception):
        pass


    def assemble(source):
        prog, labels = [], {}
        for line in source.splitlines():
            line = line.split(";")[0].strip()
            if not line:
                continue
            if line.endswith(":"):
                labels[line[:-1]] = len(prog)
                continue
            parts = line.split()
            prog.append((parts[0].upper(), parts[1] if len(parts) > 1 else None))
        return prog, labels


    def run(source, max_steps=10_000):
        prog, labels = assemble(source)
        stack, out, pc = [], [], 0
        while pc < len(prog):
            op, arg = prog[pc]
            pc += 1
            if op == "PUSH":
                stack.append(int(arg))
            elif op == "POP":
                stack.pop()
            elif op == "DUP":
                stack.append(stack[-1])
            elif op == "SWAP":
                stack[-1], stack[-2] = stack[-2], stack[-1]
            elif op in ("ADD", "SUB", "MUL", "DIV"):
                b, a = stack.pop(), stack.pop()
                stack.append({"ADD": a + b, "SUB": b - a, "MUL": a * b, "DIV": a // b}[op])
            elif op == "JMP":
                pc = labels[arg]
            elif op == "JZ":
                if stack[-1] == 0:
                    pc = labels[arg]
            elif op == "PRINT":
                out.append(stack.pop())
            elif op == "HALT":
                break
            else:
                raise VMError(f"unknown instruction {op}")
        return out
''')
_VM_FIX = d('''
    """A tiny stack machine (see SPEC.md)."""


    class VMError(Exception):
        pass


    _ARGS = {"PUSH": "int", "JMP": "label", "JZ": "label", "CALL": "label"}
    _NOARG = {"POP", "DUP", "SWAP", "ADD", "SUB", "MUL", "DIV", "MOD", "PRINT", "RET", "HALT"}


    def assemble(source):
        prog, labels = [], {}
        for n, line in enumerate(source.splitlines(), 1):
            line = line.split(";")[0].strip()
            if not line:
                continue
            while ":" in line:
                name, _, line = line.partition(":")
                name, line = name.strip(), line.strip()
                if not name.isidentifier() or name in labels:
                    raise VMError(f"line {n}: bad or duplicate label {name!r}")
                labels[name] = len(prog)
            if not line:
                continue
            parts = line.split()
            op = parts[0].upper()
            if op in _ARGS:
                if len(parts) != 2:
                    raise VMError(f"line {n}: {op} takes one operand")
                arg = parts[1]
                if _ARGS[op] == "int":
                    try:
                        arg = int(arg)
                    except ValueError:
                        raise VMError(f"line {n}: bad integer {arg!r}") from None
            elif op in _NOARG:
                if len(parts) != 1:
                    raise VMError(f"line {n}: {op} takes no operand")
                arg = None
            else:
                raise VMError(f"line {n}: unknown instruction {op}")
            prog.append((op, arg))
        for op, arg in prog:
            if op in ("JMP", "JZ", "CALL") and arg not in labels:
                raise VMError(f"unknown label {arg!r}")
        return prog, labels


    def run(source, max_steps=10_000):
        prog, labels = assemble(source)
        stack, calls, out, pc, steps = [], [], [], 0, 0

        def pop():
            if not stack:
                raise VMError("stack underflow")
            return stack.pop()

        while pc < len(prog):
            steps += 1
            if steps > max_steps:
                raise VMError("step limit exceeded")
            op, arg = prog[pc]
            pc += 1
            if op == "PUSH":
                stack.append(arg)
            elif op == "POP":
                pop()
            elif op == "DUP":
                v = pop()
                stack += [v, v]
            elif op == "SWAP":
                b, a = pop(), pop()
                stack += [b, a]
            elif op in ("ADD", "SUB", "MUL", "DIV", "MOD"):
                b, a = pop(), pop()
                if op in ("DIV", "MOD") and b == 0:
                    raise VMError("division by zero")
                if op == "ADD":
                    r = a + b
                elif op == "SUB":
                    r = a - b
                elif op == "MUL":
                    r = a * b
                else:
                    q = abs(a) // abs(b)
                    q = q if (a >= 0) == (b >= 0) else -q
                    r = q if op == "DIV" else a - q * b
                stack.append(r)
            elif op == "JMP":
                pc = labels[arg]
            elif op == "JZ":
                if pop() == 0:
                    pc = labels[arg]
            elif op == "CALL":
                if len(calls) >= 256:
                    raise VMError("call stack overflow")
                calls.append(pc)
                pc = labels[arg]
            elif op == "RET":
                if not calls:
                    raise VMError("RET with empty call stack")
                pc = calls.pop()
            elif op == "PRINT":
                out.append(pop())
            elif op == "HALT":
                break
        return out
''')
TASKS.append(_t("stack-vm", "multi-bug-extend", '''
    # stackvm: fix the interpreter and add subroutines

    `stackvm.py` assembles and runs a small stack-machine language. Programs are lines of `INSTR [operand]`;
    `;` starts a comment; `name:` defines a label (a label may share a line with an instruction: `loop: DUP`).
    Instructions are case-insensitive, labels are case-sensitive identifiers.

    | Instr | Effect |
    |---|---|
    | `PUSH n` | push integer `n` (may be negative) |
    | `POP`, `DUP`, `SWAP` | drop / duplicate / swap the top value(s) |
    | `ADD SUB MUL DIV MOD` | pop `b`, pop `a`, push `a op b`; `DIV` truncates toward zero, `MOD` has the sign of `a` (`a == (a DIV b) * b + a MOD b`) |
    | `JMP L` | jump to label `L` |
    | `JZ L` | pop a value; jump to `L` if it is 0 |
    | `CALL L` / `RET` | push the return address on a separate call stack and jump / return (call depth limit 256) |
    | `PRINT` | pop a value and append it to the output list |
    | `HALT` | stop (running off the end also stops) |

    `run(source, max_steps=10000)` returns the list of printed values. Every error raises `stackvm.VMError`, never
    a bare Python exception: unknown instruction, wrong operand count or bad integer, duplicate or invalid label,
    jump/call to an undefined label (detected when assembling, before anything runs), stack underflow, division
    or modulo by zero, `RET` with an empty call stack, call depth over 256, or more than `max_steps` executed
    instructions.

    Users report wrong `SUB`/`DIV` results, `JZ` leaving its value on the stack, and crashes with raw
    `IndexError`/`KeyError`.

    Only the Python standard library is available. Self-test: `python3 smoke.py` should end with the line OK.
''', {"stackvm.py": _VM_BUG, "smoke.py": d('''
         from stackvm import run
         assert run("PUSH 2\\nPUSH 3\\nADD\\nPRINT") == [5]
         print("OK")
     ''')}, {"stackvm.py": _VM_FIX}, ["stackvm.py"], '''
    from stackvm import run, VMError
    eq(run("PUSH 7\\nPUSH 2\\nSUB\\nPRINT"), [5])
    eq(run("PUSH -7\\nPUSH 2\\nDIV\\nPRINT\\nPUSH -7\\nPUSH 2\\nMOD\\nPRINT\\nPUSH 7\\nPUSH -2\\nMOD\\nPRINT"), [-3, -1, 1])
    eq(run("push 1\\nJz skip\\npush 5\\nprint\\nskip: push 0\\njz end\\npush 9\\nprint\\nend:\\nhalt\\npush 3\\nprint"), [5])
    prog = """
    ; countdown from 3 using a subroutine that prints and decrements
        PUSH 3
    loop: DUP
        JZ done
        CALL show
        JMP loop
    done: POP
        HALT
    show: DUP
        PRINT
        PUSH 1
        SUB
        RET
    """
    eq(run(prog), [3, 2, 1])
    fact = """
        PUSH 6
        CALL fact
        PRINT
        HALT
    fact:           ; n -> n!
        DUP
        JZ base
        DUP
        PUSH 1
        SUB
        CALL fact
        MUL
        RET
    base: POP
        PUSH 1
        RET
    """
    eq(run(fact), [720])
    eq(run("PUSH 1\\nPUSH 2\\nSWAP\\nPRINT\\nPRINT"), [1, 2])
    eq(run(""), [])
    eq(run("a: b: PUSH 4 ; two labels\\nPRINT"), [4])
    for bad in ["PUSH", "PUSH x", "PUSH 1 2", "POP 1", "FOO", "JMP nowhere", "x: PUSH 1\\nx: PUSH 2", "1abc: PUSH 1",
                "ADD", "PUSH 1\\nADD", "PUSH 1\\nPUSH 0\\nDIV", "PUSH 1\\nPUSH 0\\nMOD", "RET", "POP", "DUP", "SWAP",
                "PUSH 1\\nSWAP", "PRINT", "JZ L\\nL:", "f: CALL f", "l: JMP l"]:
        raises(VMError, run, bad)
    eq(run("PUSH 5\\nJMP x\\nPUSH 1\\nPRINT\\nx: PRINT"), [5])
    raises(VMError, run, "PUSH 1\\nl: PUSH 1\\nJMP l", 50)
    eq(len(run("PUSH 0\\n" + "PUSH 1\\nPRINT\\n" * 30, 61)), 30)
    raises(VMError, run, "PUSH 0\\n" + "PUSH 1\\nPRINT\\n" * 30, 60)
    big = run("PUSH 99999999999\\nDUP\\nMUL\\nPRINT"); eq(big, [99999999999 ** 2])
'''))

# ------------------------------------------------------------------------------------------------ 6 offside lexer
_LEX_STUB = d('''
    """Lexer for an indentation-sensitive mini language (see SPEC.md)."""


    class LexError(Exception):
        def __init__(self, line, msg):
            super().__init__(f"line {line}: {msg}")
            self.line = line


    def lex(src):
        """Return a list of (kind, text) tokens. Not implemented yet."""
        raise NotImplementedError
''')
_LEX_FIX = d('''
    """Lexer for an indentation-sensitive mini language (see SPEC.md)."""


    class LexError(Exception):
        def __init__(self, line, msg):
            super().__init__(f"line {line}: {msg}")
            self.line = line


    _OPS = set("+-*/=():,<>")


    def lex(src):
        """Return a list of (kind, text) tokens."""
        toks, levels, depth, open_line, pending = [], [0], 0, 0, False
        lines = src.split("\\n")
        for n, raw in enumerate(lines, 1):
            line = raw.rstrip("\\r")
            i = 0
            if depth == 0:
                while i < len(line) and line[i] == " ":
                    i += 1
                if i < len(line) and line[i] == "\\t":
                    raise LexError(n, "tab in indentation")
                rest = line[i:]
                if rest.strip() == "" or rest.lstrip().startswith("#"):
                    continue
                if i > levels[-1]:
                    levels.append(i)
                    toks.append(("INDENT", ""))
                else:
                    while i < levels[-1]:
                        levels.pop()
                        toks.append(("DEDENT", ""))
                    if i != levels[-1]:
                        raise LexError(n, "inconsistent dedent")
            while i < len(line):
                ch = line[i]
                if ch in " \\t":
                    i += 1
                elif ch == "#":
                    break
                elif ch.isascii() and (ch.isalpha() or ch == "_"):
                    j = i
                    while j < len(line) and line[j].isascii() and (line[j].isalnum() or line[j] == "_"):
                        j += 1
                    toks.append(("NAME", line[i:j]))
                    i, pending = j, True
                elif ch.isascii() and ch.isdigit():
                    j = i
                    while j < len(line) and line[j].isascii() and line[j].isdigit():
                        j += 1
                    if j < len(line) and line[j].isascii() and (line[j].isalpha() or line[j] == "_"):
                        raise LexError(n, "bad number")
                    toks.append(("NUMBER", line[i:j]))
                    i, pending = j, True
                elif ch in _OPS:
                    if ch == "(":
                        if depth == 0:
                            open_line = n
                        depth += 1
                    elif ch == ")":
                        if depth == 0:
                            raise LexError(n, "unmatched )")
                        depth -= 1
                    toks.append(("OP", ch))
                    i, pending = i + 1, True
                else:
                    raise LexError(n, f"unexpected character {ch!r}")
            if depth == 0 and pending:
                toks.append(("NEWLINE", ""))
                pending = False
        if depth:
            raise LexError(open_line, "unclosed (")
        while len(levels) > 1:
            levels.pop()
            toks.append(("DEDENT", ""))
        toks.append(("EOF", ""))
        return toks
''')
TASKS.append(_t("offside-lexer", "implement", '''
    # offside: write the lexer

    Implement `lex(src)` in `offside.py` for an indentation-sensitive language. It produces a list of
    `(kind, text)` tuples; `text` is `""` for `NEWLINE`, `INDENT`, `DEDENT` and `EOF`.

    - `NAME`: ASCII letter or `_`, then ASCII letters, digits or `_`. `NUMBER`: ASCII digits; a number directly
      followed by a letter or `_` (`12ab`) is an error. `OP`: one of `+ - * / = ( ) : , < >`.
    - Spaces and tabs between tokens are ignored. `#` starts a comment that runs to the end of the line.
    - Each logical line ends with one `NEWLINE`. Blank lines and comment-only lines produce nothing at all and
      never affect indentation.
    - Indentation is counted in spaces at the start of a logical line. A deeper line emits `INDENT` before its
      first token; a shallower line emits one `DEDENT` per closed level, and must return exactly to an enclosing
      level. A tab inside the indentation is an error.
    - Inside parentheses, line breaks and indentation are ignored (implicit line joining): no `NEWLINE`, `INDENT`
      or `DEDENT` is emitted until the matching `)`. A `)` without a matching `(` is an error, and so is a `(`
      still open at the end (reported at the line of the outermost unclosed `(`).
    - At the end of input: close the last line with `NEWLINE` if needed, emit a `DEDENT` for every open level,
      then `EOF`. Input may use `\\n` or `\\r\\n` line endings.
    - Any other character (for example `$`, `"` or a non-ASCII letter) is an error.

    Errors raise `offside.LexError`, whose `.line` attribute is the line number (counting from 1).

    Only the Python standard library is available. Self-test: `python3 smoke.py` should end with the line OK.
''', {"offside.py": _LEX_STUB, "smoke.py": d('''
         from offside import lex
         toks = lex("if x:\\n  y = 1\\n")
         assert [k for k, _ in toks] == ["NAME", "NAME", "OP", "NEWLINE", "INDENT", "NAME", "OP", "NUMBER", "NEWLINE",
                                         "DEDENT", "EOF"], toks
         print("OK")
     ''')}, {"offside.py": _LEX_FIX}, ["offside.py"], '''
    from offside import lex, LexError
    def kinds(s):
        return " ".join(k if k not in ("NAME", "NUMBER", "OP") else t for k, t in lex(s))
    eq(kinds(""), "EOF"); eq(kinds("\\n\\n  # c\\n"), "EOF"); eq(kinds("x"), "x NEWLINE EOF")
    eq(lex("a1 = _b+42"), [("NAME", "a1"), ("OP", "="), ("NAME", "_b"), ("OP", "+"), ("NUMBER", "42"), ("NEWLINE", ""), ("EOF", "")])
    src = "def f(a,\\n      b):\\n    if a:\\n\\n        # deep comment\\n            \\n        return b\\n    return a\\nz = 1\\n"
    eq(kinds(src), "def f ( a , b ) : NEWLINE INDENT if a : NEWLINE INDENT return b NEWLINE DEDENT return a NEWLINE DEDENT z = 1 NEWLINE EOF")
    eq(kinds("a:\\n  b:\\n    c\\nd"), "a : NEWLINE INDENT b : NEWLINE INDENT c NEWLINE DEDENT DEDENT d NEWLINE EOF")
    eq(kinds("a:\\n  b:\\n    c"), "a : NEWLINE INDENT b : NEWLINE INDENT c NEWLINE DEDENT DEDENT EOF")
    eq(kinds("a\\r\\n  b\\r\\n"), "a NEWLINE INDENT b NEWLINE DEDENT EOF")
    eq(kinds("x = (1 +\\n2\\n   + 3)  # sum\\ny"), "x = ( 1 + 2 + 3 ) NEWLINE y NEWLINE EOF")
    eq(kinds("f((a),\\n\\n  (b))\\n"), "f ( ( a ) , ( b ) ) NEWLINE EOF")
    eq(kinds("a\\t= 1"), "a = 1 NEWLINE EOF")
    eq(kinds("  a\\n  b"), "INDENT a NEWLINE b NEWLINE DEDENT EOF")
    eq(kinds("a # x\\n# y\\n    # z\\nb"), "a NEWLINE b NEWLINE EOF")
    eq(kinds("x<y>z"), "x < y > z NEWLINE EOF")
    def err(s, line):
        try:
            lex(s)
        except LexError as e:
            eq(e.line, line, repr(s)); return
        raise AssertionError(f"no LexError for {s!r}")
    err("a:\\n    b\\n  c", 3); err("a\\n\\tb", 2); err("a\\n \\tb", 2); err("x = 12ab", 1); err("x = $", 1)
    err("s = \\"q\\"", 1); err("caf\\u00e9 = 1", 1); err("a)\\n", 1); err("a\\nb = (1,\\n2\\n", 2)
    err("(\\n(\\n)", 1); err("a\\n\\n\\nb = 1)", 4); err("x = \\u0661", 1)
    eq(kinds("if a:\\n    b\\n    \\n    c\\n"), "if a : NEWLINE INDENT b NEWLINE c NEWLINE DEDENT EOF")
'''))

# ------------------------------------------------------------------------------------------------ 7 undo buffer
_UNDO_BUG = d('''
    """A text buffer with undo/redo (see SPEC.md)."""


    class Buffer:
        def __init__(self, text=""):
            self.text = text
            self._undo = []
            self._redo = []

        def insert(self, pos, s):
            self.text = self.text[:pos] + s + self.text[pos:]
            last = self._undo[-1] if self._undo else None
            if last and last[0] == "ins" and len(s) == 1 and last[1] + len(last[2]) == pos:
                self._undo[-1] = ("ins", last[1], last[2] + s)
            else:
                self._undo.append(("ins", pos, s))

        def delete(self, pos, n):
            removed = self.text[pos:pos + n]
            self.text = self.text[:pos] + self.text[pos + n:]
            self._undo.append(("del", pos, removed))

        def undo(self):
            kind, pos, s = self._undo.pop()
            if kind == "ins":
                self.text = self.text[:pos] + self.text[pos + len(s):]
            else:
                self.text = self.text[:pos] + s + self.text[pos:]
            self._redo.append((kind, pos, s))

        def redo(self):
            kind, pos, s = self._redo.pop()
            if kind == "ins":
                self.insert(pos, s)
            else:
                self.delete(pos, len(s))
''')
_UNDO_FIX = d('''
    """A text buffer with undo/redo (see SPEC.md)."""


    class Buffer:
        def __init__(self, text=""):
            self.text = text
            self._undo = []
            self._redo = []
            self._typing = False

        def _check(self, pos):
            if not isinstance(pos, int) or isinstance(pos, bool) or not 0 <= pos <= len(self.text):
                raise IndexError(pos)

        def insert(self, pos, s):
            self._check(pos)
            if s == "":
                return
            self.text = self.text[:pos] + s + self.text[pos:]
            last = self._undo[-1] if self._undo else None
            single = len(s) == 1 and s != "\\n"
            if (self._typing and single and last and last[0] == "ins" and last[1] + len(last[2]) == pos
                    and not (s == " " and not last[2].endswith(" "))):
                self._undo[-1] = ("ins", last[1], last[2] + s)
            else:
                self._undo.append(("ins", pos, s))
            self._typing = single
            self._redo.clear()

        def delete(self, pos, n):
            self._check(pos)
            if n < 0 or pos + n > len(self.text):
                raise IndexError(n)
            if n == 0:
                return
            removed = self.text[pos:pos + n]
            self.text = self.text[:pos] + self.text[pos + n:]
            self._undo.append(("del", pos, removed))
            self._typing = False
            self._redo.clear()

        def _apply(self, kind, pos, s, inverse):
            if (kind == "ins") != inverse:
                self.text = self.text[:pos] + s + self.text[pos:]
            else:
                self.text = self.text[:pos] + self.text[pos + len(s):]

        def undo(self):
            if not self._undo:
                return False
            kind, pos, s = self._undo.pop()
            self._apply(kind, pos, s, inverse=True)
            self._redo.append((kind, pos, s))
            self._typing = False
            return True

        def redo(self):
            if not self._redo:
                return False
            kind, pos, s = self._redo.pop()
            self._apply(kind, pos, s, inverse=False)
            self._undo.append((kind, pos, s))
            self._typing = False
            return True
''')
TASKS.append(_t("undo-buffer", "multi-bug", '''
    # editbuf: fix undo/redo

    `editbuf.Buffer` is the text model of an editor. Users hit several bugs: redo replays edits after new typing,
    redo merges into the previous undo step, undo/redo on an empty history crash with `IndexError`, and typing
    a word then a space then another word undoes everything at once. Required behaviour:

    - `insert(pos, s)` and `delete(pos, n)` edit `text`. `pos` must be an int with `0 <= pos <= len(text)` and a
      delete must stay inside the text (`n >= 0`); otherwise raise `IndexError` and change nothing. Empty edits
      (`s == ""`, `n == 0`) are no-ops and do not touch the history.
    - Each edit is one undo step, except typing: an `insert` of exactly one character (other than `"\\n"`) at the
      position right after the previous single-character insert extends that step, as long as nothing else
      happened in between (no delete, undo, redo, or multi-character insert). A space that follows a non-space
      starts a new step (so `"hi there"` typed char by char undoes as `"hi there"` -> `"hi"` -> `""`).
    - Any new edit clears the redo history.
    - `undo()` / `redo()` return `True` if they did something and `False` when there is nothing to undo/redo.
      Redo re-applies exactly the undone step (one step, as it was) and makes it undoable again; after an undo or
      redo, the next typed character starts a new step.

    Only the Python standard library is available. Self-test: `python3 smoke.py` should end with the line OK.
''', {"editbuf.py": _UNDO_BUG, "smoke.py": d('''
         from editbuf import Buffer
         b = Buffer("ac")
         b.insert(1, "b")
         assert b.text == "abc"
         b.undo()
         assert b.text == "ac"
         print("OK")
     ''')}, {"editbuf.py": _UNDO_FIX}, ["editbuf.py"], '''
    from editbuf import Buffer
    b = Buffer()
    for i, ch in enumerate("hi there"):
        b.insert(i, ch)
    eq(b.text, "hi there"); eq(b.undo(), True); eq(b.text, "hi"); eq(b.undo(), True); eq(b.text, ""); eq(b.undo(), False)
    eq(b.redo(), True); eq(b.text, "hi"); eq(b.redo(), True); eq(b.text, "hi there"); eq(b.redo(), False)
    b = Buffer("x")
    b.insert(1, "a"); b.insert(2, "b"); b.insert(0, "c")
    eq(b.text, "cxab"); b.undo(); eq(b.text, "xab"); b.undo(); eq(b.text, "x")
    b = Buffer()
    b.insert(0, "a"); b.insert(1, "b"); b.undo(); b.insert(0, "z")
    eq(b.redo(), False); eq(b.text, "z")
    b = Buffer()
    b.insert(0, "a"); b.undo(); b.redo(); b.insert(1, "b")
    eq(b.text, "ab"); b.undo(); eq(b.text, "a"); b.undo(); eq(b.text, "")
    b = Buffer("hello world")
    b.delete(5, 6); eq(b.text, "hello"); b.insert(5, "!"); b.undo(); b.undo(); eq(b.text, "hello world")
    b.redo(); eq(b.text, "hello"); b.redo(); eq(b.text, "hello!")
    b = Buffer("ab")
    b.insert(1, "\\n"); b.insert(2, "c"); b.insert(3, "d"); eq(b.text, "a\\ncdb"); b.undo(); eq(b.text, "a\\nb"); b.undo(); eq(b.text, "ab")
    b = Buffer()
    b.insert(0, "xy"); b.insert(2, "z"); b.undo(); eq(b.text, "xy")
    b = Buffer()
    b.insert(0, "a"); b.insert(1, "  "); b.insert(3, "b"); b.undo(); eq(b.text, "a  "); b.undo(); eq(b.text, "a")
    b = Buffer()
    b.insert(0, "a"); b.insert(1, " "); b.insert(2, " "); b.insert(3, "b"); b.undo(); eq(b.text, "a"); b.undo(); eq(b.text, "")
    b = Buffer("abc")
    for bad in [(-1, "x"), (4, "x"), (True, "x"), (1.0, "x")]:
        raises(IndexError, b.insert, *bad)
    for bad in [(0, 4), (3, 1), (-1, 1), (0, -1)]:
        raises(IndexError, b.delete, *bad)
    eq(b.text, "abc"); eq(b.undo(), False)
    b.insert(1, ""); b.delete(2, 0); eq(b.undo(), False)
    b = Buffer("q")
    b.insert(1, "w"); b.delete(0, 1); b.insert(1, "e"); eq(b.text, "we"); b.undo(); eq(b.text, "w"); b.undo(); eq(b.text, "qw")
'''))

# ------------------------------------------------------------------------------------------------ 8 autocomplete trie
_TRIE_BUG = d('''
    """Weighted autocomplete over a trie (see SPEC.md)."""


    class _Node:
        __slots__ = ("kids", "weight")

        def __init__(self):
            self.kids = {}
            self.weight = None


    class Autocomplete:
        def __init__(self):
            self._root = _Node()

        def insert(self, word, weight):
            node = self._root
            for ch in word:
                node = node.kids.setdefault(ch, _Node())
            node.weight = (node.weight or 0) + weight

        def remove(self, word):
            node = self._root
            for ch in word:
                if ch not in node.kids:
                    return False
                node = node.kids[ch]
            node.weight = None
            return True

        def node_count(self):
            def count(n):
                return 1 + sum(count(k) for k in n.kids.values())
            return count(self._root)

        def complete(self, prefix, k):
            node = self._root
            for ch in prefix:
                node = node.kids.get(ch)
                if node is None:
                    return []
            out = []

            def walk(n, acc):
                if n.weight is not None:
                    out.append((acc, n.weight))
                for ch, kid in n.kids.items():
                    walk(kid, acc + ch)
            walk(node, prefix)
            out.sort(key=lambda p: -p[1])
            return [w for w, _ in out[:k]]
''')
_TRIE_FIX = d('''
    """Weighted autocomplete over a trie (see SPEC.md)."""
    import heapq


    class _Node:
        __slots__ = ("kids", "weight")

        def __init__(self):
            self.kids = {}
            self.weight = None


    class Autocomplete:
        def __init__(self):
            self._root = _Node()
            self._size = 0

        def __len__(self):
            return self._size

        def insert(self, word, weight):
            if not isinstance(word, str) or word == "":
                raise ValueError("word must be a non-empty string")
            if not isinstance(weight, int) or isinstance(weight, bool):
                raise TypeError("weight must be an int")
            node = self._root
            for ch in word:
                node = node.kids.setdefault(ch, _Node())
            if node.weight is None:
                self._size += 1
            node.weight = weight

        def remove(self, word):
            path = [self._root]
            for ch in word:
                nxt = path[-1].kids.get(ch)
                if nxt is None:
                    return False
                path.append(nxt)
            if path[-1].weight is None or word == "":
                return False
            path[-1].weight = None
            self._size -= 1
            for i in range(len(word), 0, -1):
                node = path[i]
                if node.weight is None and not node.kids:
                    del path[i - 1].kids[word[i - 1]]
                else:
                    break
            return True

        def node_count(self):
            def count(n):
                return 1 + sum(count(k) for k in n.kids.values())
            return count(self._root) - 1

        def complete(self, prefix, k):
            if k <= 0:
                return []
            node = self._root
            for ch in prefix:
                node = node.kids.get(ch)
                if node is None:
                    return []
            out = []
            stack = [(node, prefix)]
            while stack:
                n, acc = stack.pop()
                if n.weight is not None:
                    out.append((-n.weight, acc))
                for ch, kid in n.kids.items():
                    stack.append((kid, acc + ch))
            return [w for _, w in heapq.nsmallest(k, out)]
''')
TASKS.append(_t("weighted-trie", "multi-bug", '''
    # complete: fix the autocomplete trie

    `complete.Autocomplete` stores words with integer weights. Required behaviour:

    - `insert(word, weight)`: `word` is a non-empty `str` (else `ValueError`), `weight` an `int` but not a `bool`
      (else `TypeError`). Inserting an existing word REPLACES its weight (it currently adds to it).
    - `remove(word) -> bool`: removes a stored word and returns `True`; returns `False` if it was not stored (a
      prefix of a stored word is not stored). Removal must prune nodes that no longer lead to any word.
    - `len(ac)` is the number of stored words. `node_count()` is the number of trie nodes excluding the root (so
      an empty trie has 0, and after removing every word it is back to 0).
    - `complete(prefix, k)` returns up to `k` stored words starting with `prefix` (including `prefix` itself if
      stored), ordered by weight descending, then by the word ascending (plain `str` order). `k <= 0` gives `[]`.
      Weights may be negative. It must be fast on large tries: tests insert 200k words and call it many times.

    Only the Python standard library is available. Self-test: `python3 smoke.py` should end with the line OK.
''', {"complete.py": _TRIE_BUG, "smoke.py": d('''
         from complete import Autocomplete
         ac = Autocomplete()
         ac.insert("car", 5)
         ac.insert("cart", 9)
         assert ac.complete("ca", 5) == ["cart", "car"]
         print("OK")
     ''')}, {"complete.py": _TRIE_FIX}, ["complete.py"], '''
    import random, time
    from complete import Autocomplete
    ac = Autocomplete()
    eq(ac.node_count(), 0); eq(len(ac), 0); eq(ac.complete("", 3), [])
    for w, x in [("tea", 3), ("ten", 3), ("to", 7), ("inn", 9), ("in", 1), ("tea", 5), ("te", -2), ("A", 3)]:
        ac.insert(w, x)
    eq(len(ac), 7)
    eq(ac.complete("t", 10), ["to", "tea", "ten", "te"]); eq(ac.complete("te", 2), ["tea", "ten"])
    eq(ac.complete("", 3), ["inn", "to", "tea"]); eq(ac.complete("x", 3), []); eq(ac.complete("t", 0), [])
    eq(ac.complete("t", -1), []); eq(ac.complete("in", 5), ["inn", "in"]); eq(ac.complete("a", 5), [])
    eq(ac.complete("", 10), ["inn", "to", "tea", "A", "ten", "in", "te"])
    eq(ac.remove("t"), False); eq(ac.remove("tex"), False); eq(ac.remove(""), False)
    n0 = ac.node_count()
    eq(ac.remove("ten"), True); eq(ac.remove("ten"), False); eq(ac.node_count(), n0 - 1); eq(len(ac), 6)
    eq(ac.remove("tea"), True); eq(ac.node_count(), n0 - 2)
    eq(ac.remove("te"), True); eq(ac.node_count(), n0 - 3)
    eq(ac.remove("in"), True); eq(ac.node_count(), n0 - 3); eq(ac.complete("i", 3), ["inn"])
    for w in ["inn", "to", "A"]:
        ac.remove(w)
    eq(ac.node_count(), 0); eq(len(ac), 0)
    raises(ValueError, ac.insert, "", 1); raises(TypeError, ac.insert, "a", True); raises(TypeError, ac.insert, "a", 1.5)
    raises(ValueError, ac.insert, None, 1)
    rng = random.Random(3)
    words = {}
    for _ in range(200000):
        w = "".join(rng.choice("abcdefgh") for _ in range(rng.randint(3, 9)))
        words[w] = rng.randint(-50, 1000)
    big = Autocomplete()
    for w, x in words.items():
        big.insert(w, x)
    eq(len(big), len(words))
    t0 = time.time()
    for p in ["", "a", "ab", "hg", "abc", "dddd", "h"] * 3:
        want = [w for w, _ in sorted(((w, x) for w, x in words.items() if w.startswith(p)), key=lambda q: (-q[1], q[0]))[:10]]
        eq(big.complete(p, 10), want, p)
    eq(time.time() - t0 < 25, True)
'''))

# ------------------------------------------------------------------------------------------------ 9 bitfields
_BF_STUB = d('''
    """Pack and unpack bit fields (see SPEC.md)."""


    class Layout:
        def __init__(self, fields):
            """fields: list of (name, width) with width 'u<N>' or 's<N>'. Not implemented yet."""
            raise NotImplementedError

        def pack(self, values):
            raise NotImplementedError

        def unpack(self, data):
            raise NotImplementedError
''')
_BF_FIX = d('''
    """Pack and unpack bit fields (see SPEC.md)."""
    import re


    class Layout:
        def __init__(self, fields):
            """fields: list of (name, width) with width 'u<N>' or 's<N>'."""
            self.fields = []
            seen = set()
            for name, spec in fields:
                m = re.fullmatch(r"([us])([1-9][0-9]*)", spec)
                if not m or not name.isidentifier() or name in seen or int(m.group(2)) > 64:
                    raise ValueError(f"bad field {name!r}: {spec!r}")
                seen.add(name)
                self.fields.append((name, m.group(1) == "s", int(m.group(2))))
            self.bits = sum(w for _, _, w in self.fields)
            if self.bits == 0:
                raise ValueError("empty layout")
            self.size = (self.bits + 7) // 8

        def pack(self, values):
            if set(values) != {n for n, _, _ in self.fields}:
                raise KeyError("values must name exactly the layout's fields")
            acc = 0
            for name, signed, w in self.fields:
                v = values[name]
                if not isinstance(v, int) or isinstance(v, bool):
                    raise TypeError(name)
                lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if signed else (0, (1 << w) - 1)
                if not lo <= v <= hi:
                    raise OverflowError(f"{name}={v} does not fit {w} bits")
                acc = (acc << w) | (v & ((1 << w) - 1))
            acc <<= self.size * 8 - self.bits
            return acc.to_bytes(self.size, "big")

        def unpack(self, data):
            if not isinstance(data, (bytes, bytearray)) or len(data) != self.size:
                raise ValueError("wrong length")
            acc = int.from_bytes(data, "big")
            pad = self.size * 8 - self.bits
            if acc & ((1 << pad) - 1):
                raise ValueError("padding bits must be zero")
            acc >>= pad
            out = {}
            for name, signed, w in reversed(self.fields):
                v = acc & ((1 << w) - 1)
                acc >>= w
                if signed and v >> (w - 1):
                    v -= 1 << w
                out[name] = v
            return {n: out[n] for n, _, _ in self.fields}
''')
TASKS.append(_t("bitfield-layout", "implement", '''
    # bitpack: implement bit-field layouts

    Implement `bitpack.Layout` for packing named integer fields into bytes, as used by a binary wire protocol.

    - `Layout(fields)`: `fields` is a list of `(name, spec)` where `name` is a Python identifier (unique) and
      `spec` is `u<N>` (unsigned) or `s<N>` (two's-complement signed) with `1 <= N <= 64` and no leading zeros.
      Anything else raises `ValueError`, as does an empty layout. Attributes: `bits` (total width) and `size`
      (bytes: `bits` rounded up to a whole byte).
    - `pack(values) -> bytes`: `values` must name exactly the layout's fields (else `KeyError`), each an `int`
      and not a `bool` (else `TypeError`) that fits its field (else `OverflowError`). The first field occupies the
      most significant bits of the first byte (MSB-first, big-endian), fields are contiguous with no alignment,
      and the unused low bits of the last byte are zero.
    - `unpack(data) -> dict`: inverse of `pack`, keys in layout order. `data` must be `bytes`/`bytearray` of exactly
      `size` bytes and its padding bits must be zero; otherwise `ValueError`.

    Only the Python standard library is available. Self-test: `python3 smoke.py` should end with the line OK.
''', {"bitpack.py": _BF_STUB, "smoke.py": d('''
         from bitpack import Layout
         lay = Layout([("version", "u4"), ("flags", "u4"), ("length", "u16")])
         assert lay.pack({"version": 1, "flags": 2, "length": 513}) == bytes([0x12, 0x02, 0x01])
         print("OK")
     ''')}, {"bitpack.py": _BF_FIX}, ["bitpack.py"], '''
    import random
    from bitpack import Layout
    lay = Layout([("a", "u3"), ("b", "s5"), ("c", "u1")])
    eq((lay.bits, lay.size), (9, 2))
    eq(lay.pack({"a": 5, "b": -1, "c": 1}), bytes([0b10111111, 0b10000000]))
    eq(lay.pack({"c": 0, "b": -16, "a": 0}), bytes([0b00010000, 0]))
    eq(lay.unpack(bytes([0b10111111, 0b10000000])), {"a": 5, "b": -1, "c": 1})
    eq(list(lay.unpack(bytes([0, 0]))), ["a", "b", "c"])
    raises(ValueError, lay.unpack, bytes([0, 1])); raises(ValueError, lay.unpack, bytes([0])); raises(ValueError, lay.unpack, "ab")
    raises(OverflowError, lay.pack, {"a": 8, "b": 0, "c": 0}); raises(OverflowError, lay.pack, {"a": 0, "b": 16, "c": 0})
    raises(OverflowError, lay.pack, {"a": 0, "b": -17, "c": 0}); raises(OverflowError, lay.pack, {"a": -1, "b": 0, "c": 0})
    raises(TypeError, lay.pack, {"a": True, "b": 0, "c": 0}); raises(TypeError, lay.pack, {"a": 1.0, "b": 0, "c": 0})
    raises(KeyError, lay.pack, {"a": 1, "b": 0}); raises(KeyError, lay.pack, {"a": 1, "b": 0, "c": 0, "d": 1})
    for bad in [[], [("a", "u0")], [("a", "u65")], [("a", "x3")], [("a", "u03")], [("a", "u3"), ("a", "u1")],
                [("1a", "u3")], [("a", "s")], [("a", "u 3")]]:
        raises(ValueError, Layout, bad)
    w64 = Layout([("x", "u64"), ("y", "s64")])
    eq(w64.unpack(w64.pack({"x": 2 ** 64 - 1, "y": -2 ** 63})), {"x": 2 ** 64 - 1, "y": -2 ** 63})
    eq(Layout([("o", "s1")]).pack({"o": -1}), bytes([0x80])); raises(OverflowError, Layout([("o", "s1")]).pack, {"o": 1})
    rng = random.Random(9)
    for _ in range(300):
        fields = [(f"f{i}", rng.choice("us") + str(rng.randint(1, 64))) for i in range(rng.randint(1, 8))]
        lay = Layout(fields)
        vals = {}
        for n, s in fields:
            w = int(s[1:])
            vals[n] = rng.randint(-(1 << (w - 1)), (1 << (w - 1)) - 1) if s[0] == "s" else rng.randint(0, (1 << w) - 1)
        data = lay.pack(vals)
        eq(len(data), (sum(int(s[1:]) for _, s in fields) + 7) // 8)
        bits = "".join(format(v & ((1 << int(s[1:])) - 1), "0" + s[1:] + "b") for (n, s), v in zip(fields, vals.values()))
        eq(int.from_bytes(data, "big") >> (len(data) * 8 - len(bits)), int(bits, 2))
        eq(lay.unpack(bytearray(data)), vals)
'''))
