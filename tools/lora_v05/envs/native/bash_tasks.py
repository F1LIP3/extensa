"""Bash cli-parser-bug tasks: a small CLI script with an argument-parsing bug (10 variants).

Hidden tests run the script with argument vectors and compare stdout and exit status.
Each case is (argv list, expected stdout, expected exit code).
"""

from __future__ import annotations

import shlex

_HDR = "#!/usr/bin/env bash\nset -euo pipefail\n"

TASKS: list[dict] = [
    {
        "slug": "greet-flag-value",
        "report": "`./greet.sh --name Ada` prints `Hello, --name!`; `--name VALUE` and `--name=VALUE` must both work. Default name is `world`.",
        "script": "greet.sh",
        "buggy": _HDR + "name=world\nfor arg in \"$@\"; do\n  case $arg in\n    --name=*) name=${arg#*=} ;;\n    --name) name=$arg ;;\n  esac\ndone\necho \"Hello, $name!\"\n",
        "fixed": _HDR + "name=world\nwhile (( $# )); do\n  case $1 in\n    --name=*) name=${1#*=} ;;\n    --name) shift; name=${1:?--name needs a value} ;;\n  esac\n  shift\ndone\necho \"Hello, $name!\"\n",
        "cases": [([], "Hello, world!", 0), (["--name", "Ada"], "Hello, Ada!", 0), (["--name=Bo"], "Hello, Bo!", 0),
                  (["--name", "Two Words"], "Hello, Two Words!", 0)],
    },
    {
        "slug": "count-quoted",
        "report": "`./count.sh \"a b\" c` prints `3`; it must count arguments, not words (expected `2`).",
        "script": "count.sh",
        "buggy": _HDR + "n=0\nfor a in $*; do\n  n=$((n + 1))\ndone\necho $n\n",
        "fixed": _HDR + "echo $#\n",
        "cases": [(["a b", "c"], "2", 0), ([], "0", 0), (["", "x"], "2", 0), (["*"], "1", 0)],
    },
    {
        "slug": "verbose-short-flags",
        "report": "`./run.sh -vv job` should print `level=2 job=job`; combined short flags (`-vv`, `-v -v`) each raise the level, "
                  "and `-q` sets it to 0. Unknown flags print `unknown option: -x` to stderr and exit 2.",
        "script": "run.sh",
        "buggy": _HDR + "level=1\nwhile getopts \"vq\" opt; do\n  case $opt in\n    v) level=2 ;;\n    q) level=0 ;;\n  esac\ndone\n"
                 "shift $((OPTIND - 1))\necho \"level=$level job=${1:-none}\"\n",
        "fixed": _HDR + "level=1\nwhile getopts \":vq\" opt; do\n  case $opt in\n    v) level=$((level + 1)) ;;\n    q) level=0 ;;\n"
                 "    \\?) echo \"unknown option: -$OPTARG\" >&2; exit 2 ;;\n  esac\ndone\nshift $((OPTIND - 1))\necho \"level=$level job=${1:-none}\"\n",
        "cases": [(["-v", "job"], "level=2 job=job", 0), (["-vv", "job"], "level=3 job=job", 0), (["-q", "-v"], "level=1 job=none", 0),
                  (["-x"], "", 2)],
    },
    {
        "slug": "double-dash",
        "report": "`./echoargs.sh -- -n` prints nothing; everything after `--` is a positional argument (print each on its own line). "
                  "Before `--`, `-n` means \"no trailing summary\"; otherwise a final line `count=N` is printed.",
        "script": "echoargs.sh",
        "buggy": _HDR + "summary=1\nargs=()\nfor a in \"$@\"; do\n  case $a in\n    -n) summary=0 ;;\n    --) ;;\n    *) args+=(\"$a\") ;;\n  esac\ndone\n"
                 "for a in \"${args[@]}\"; do printf '%s\\n' \"$a\"; done\nif (( summary )); then echo \"count=${#args[@]}\"; fi\n",
        "fixed": _HDR + "summary=1\nargs=()\nwhile (( $# )); do\n  case $1 in\n    -n) summary=0 ;;\n    --) shift; args+=(\"$@\"); break ;;\n    *) args+=(\"$1\") ;;\n  esac\n  shift\ndone\n"
                 "for a in \"${args[@]}\"; do printf '%s\\n' \"$a\"; done\nif (( summary )); then echo \"count=${#args[@]}\"; fi\n",
        "cases": [(["--", "-n"], "-n\ncount=1", 0), (["-n", "a"], "a", 0), (["a", "--", "--"], "a\n--\ncount=2", 0), ([], "count=0", 0)],
    },
    {
        "slug": "required-arg",
        "report": "`./backup.sh` with no `--dest` silently copies to `/`. `--dest DIR` is required: without it print "
                  "`error: --dest is required` to stderr and exit 1. On success print `backup to DIR (N files)` where N is the number of remaining args.",
        "script": "backup.sh",
        "buggy": _HDR + "dest=${DEST:-/}\nfiles=()\nwhile (( $# )); do\n  case $1 in\n    --dest) dest=$2; shift ;;\n    *) files+=(\"$1\") ;;\n  esac\n  shift\ndone\n"
                 "echo \"backup to $dest (${#files[@]} files)\"\n",
        "fixed": _HDR + "dest=\nfiles=()\nwhile (( $# )); do\n  case $1 in\n    --dest) dest=${2:-}; shift ;;\n    *) files+=(\"$1\") ;;\n  esac\n  shift || true\ndone\n"
                 "if [[ -z $dest ]]; then echo \"error: --dest is required\" >&2; exit 1; fi\necho \"backup to $dest (${#files[@]} files)\"\n",
        "cases": [([], "", 1), (["a", "--dest", "/b"], "backup to /b (1 files)", 0), (["--dest"], "", 1), (["--dest", "x", "1", "2"], "backup to x (2 files)", 0)],
    },
    {
        "slug": "numeric-validate",
        "report": "`./repeat.sh -n abc hi` crashes with a bash arithmetic error. `-n COUNT` must be a non-negative integer; otherwise print "
                  "`error: COUNT must be a non-negative integer` to stderr and exit 2. Default COUNT is 1; prints the word COUNT times.",
        "script": "repeat.sh",
        "buggy": _HDR + "count=1\nwhile getopts \"n:\" opt; do\n  case $opt in\n    n) count=$OPTARG ;;\n  esac\ndone\nshift $((OPTIND - 1))\n"
                 "for ((i = 0; i < count; i++)); do echo \"$1\"; done\n",
        "fixed": _HDR + "count=1\nwhile getopts \"n:\" opt; do\n  case $opt in\n    n) count=$OPTARG ;;\n    *) exit 2 ;;\n  esac\ndone\nshift $((OPTIND - 1))\n"
                 "if ! [[ $count =~ ^[0-9]+$ ]]; then echo \"error: COUNT must be a non-negative integer\" >&2; exit 2; fi\n"
                 "for ((i = 0; i < 10#$count; i++)); do echo \"$1\"; done\n",
        "cases": [(["-n", "abc", "hi"], "", 2), (["-n", "2", "hi"], "hi\nhi", 0), (["hi"], "hi", 0), (["-n", "0", "hi"], "", 0),
                  (["-n", "-1", "x"], "", 2), (["-n", "08", "x"], "x\nx\nx\nx\nx\nx\nx\nx", 0)],
    },
    {
        "slug": "env-override",
        "report": "`PORT=9000 ./serve.sh` should print `port=9000`, and `--port N` should win over the environment. "
                  "Currently the env var is ignored and `--port` only works as the first argument.",
        "script": "serve.sh",
        "buggy": _HDR + "port=8080\nif [[ ${1:-} == --port ]]; then port=$2; fi\necho \"port=$port\"\n",
        "fixed": _HDR + "port=${PORT:-8080}\nwhile (( $# )); do\n  case $1 in\n    --port) port=$2; shift ;;\n    --port=*) port=${1#*=} ;;\n  esac\n  shift\ndone\necho \"port=$port\"\n",
        "cases": [([], "port=8080", 0), (["-x", "--port", "1"], "port=1", 0), (["--port=7"], "port=7", 0)],
        "env_cases": [({"PORT": "9000"}, [], "port=9000", 0), ({"PORT": "9000"}, ["--port", "5"], "port=5", 0)],
    },
    {
        "slug": "list-option",
        "report": "`./tags.sh --tag a --tag b` prints `tags: b`; `--tag` may repeat and all values must be kept in order, "
                  "comma-joined (`tags: a,b`). With no tags print `tags: (none)`.",
        "script": "tags.sh",
        "buggy": _HDR + "tag=\nwhile (( $# )); do\n  case $1 in\n    --tag) tag=$2; shift ;;\n  esac\n  shift\ndone\necho \"tags: ${tag:-(none)}\"\n",
        "fixed": _HDR + "tags=()\nwhile (( $# )); do\n  case $1 in\n    --tag) tags+=(\"$2\"); shift ;;\n  esac\n  shift\ndone\n"
                 "if (( ${#tags[@]} )); then (IFS=,; echo \"tags: ${tags[*]}\"); else echo \"tags: (none)\"; fi\n",
        "cases": [(["--tag", "a", "--tag", "b"], "tags: a,b", 0), ([], "tags: (none)", 0), (["--tag", "x y"], "tags: x y", 0)],
    },
    {
        "slug": "help-exit",
        "report": "`./tool.sh --help` prints usage but then keeps going and fails. `-h`/`--help` must print exactly "
                  "`usage: tool.sh [-o FILE] INPUT` and exit 0 wherever it appears. Missing INPUT: print the usage to stderr and exit 64.",
        "script": "tool.sh",
        "buggy": _HDR + "out=-\nusage() { echo \"usage: tool.sh [-o FILE] INPUT\"; }\nwhile (( $# )); do\n  case $1 in\n    -h|--help) usage ;;\n"
                 "    -o) out=$2; shift ;;\n    *) input=$1 ;;\n  esac\n  shift\ndone\necho \"in=$input out=$out\"\n",
        "fixed": _HDR + "out=-\ninput=\nusage() { echo \"usage: tool.sh [-o FILE] INPUT\"; }\nwhile (( $# )); do\n  case $1 in\n    -h|--help) usage; exit 0 ;;\n"
                 "    -o) out=$2; shift ;;\n    *) input=$1 ;;\n  esac\n  shift\ndone\nif [[ -z $input ]]; then usage >&2; exit 64; fi\necho \"in=$input out=$out\"\n",
        "cases": [(["--help"], "usage: tool.sh [-o FILE] INPUT", 0), (["a", "-h"], "usage: tool.sh [-o FILE] INPUT", 0), ([], "", 64),
                  (["-o", "f", "x"], "in=x out=f", 0)],
    },
    {
        "slug": "csv-field",
        "report": "`./field.sh -f 2 -d ';'` reads lines from stdin and should print field 2 split on `;`. It ignores `-d` "
                  "(always splits on `,`) and `-f` defaults must be 1.",
        "script": "field.sh",
        "buggy": _HDR + "f=1\nd=,\nwhile getopts \"f:d:\" opt; do\n  case $opt in\n    f) f=$OPTARG ;;\n    d) ;;\n  esac\ndone\ncut -d, -f\"$f\"\n",
        "fixed": _HDR + "f=1\nd=,\nwhile getopts \"f:d:\" opt; do\n  case $opt in\n    f) f=$OPTARG ;;\n    d) d=$OPTARG ;;\n    *) exit 2 ;;\n  esac\ndone\ncut -d\"$d\" -f\"$f\"\n",
        "cases": [(["-f", "2", "-d", ";"], "b\ny", 0), ([], "a;b;c\nx;y", 0), (["-d", ";"], "a\nx", 0)],
        "stdin": "a;b;c\nx;y\n",
    },
]


def _test_script(task: dict) -> str:
    lines = ["#!/usr/bin/env bash", "set -u", "fail=0", f"S=$PWD/{task['script']}",
             "check() { local want_out=$1 want_rc=$2; shift 2; local out rc; "
             "out=$(printf %s \"$STDIN\" | env \"${ENVV[@]}\" bash \"$S\" \"$@\" 2>/dev/null); rc=$?; "
             "if [[ $out != \"$want_out\" || $rc != \"$want_rc\" ]]; then "
             "echo \"FAIL args=($*) rc=$rc want=$want_rc out=[$out] want=[$want_out]\"; fail=1; fi; }",
             f"STDIN={shlex.quote(task.get('stdin', ''))}"]
    for argv, out, rc in task["cases"]:
        lines.append("ENVV=(PATH=/usr/bin:/bin)")
        lines.append(f"check {shlex.quote(out)} {rc} " + " ".join(shlex.quote(a) for a in argv))
    for env, argv, out, rc in task.get("env_cases", []):
        ev = " ".join(shlex.quote(f"{k}={v}") for k, v in env.items())
        lines.append(f"ENVV=(PATH=/usr/bin:/bin {ev})")
        lines.append(f"check {shlex.quote(out)} {rc} " + " ".join(shlex.quote(a) for a in argv))
    lines.append("if (( fail == 0 )); then echo 'HIDDEN OK'; fi")
    lines.append("exit $fail")
    return "\n".join(lines) + "\n"


def build(task: dict) -> dict:
    first = task["cases"][1] if len(task["cases"]) > 1 else task["cases"][0]
    example = " ".join(shlex.quote(a) for a in first[0])
    spec = (f"# Bug report\n\n{task['report']}\n\nFix `{task['script']}` (bash, no external dependencies beyond coreutils). "
            f"Try it with `bash {task['script']} {example}`. Hidden tests run many argument vectors and compare stdout and exit status.\n")
    return {
        "workspace": {"SPEC.md": spec, task["script"]: task["buggy"]},
        "hidden": {"cli_test.sh": _test_script(task)},
        "reference": {task["script"]: task["fixed"]},
        # Grade a copy of the script in a fresh directory.
        "verify": f"F=$(mktemp -d) && cp /workspace/{task['script']} \"$F/\" && cd \"$F\" && timeout 20 bash \"$VDIR/cli_test.sh\"",
    }
