"""Bash / systems showdown tasks (10): shell scripts and a Makefile graded by hidden bash tests."""

from __future__ import annotations

from common import bash_task, d

_NOTE = ("\n\nBash 5 with coreutils, findutils, GNU awk, sed, grep, gzip, flock, make and a C compiler; no network. "
         "Hidden tests run the script as `bash {script} ...` from fresh scratch directories (the executable bit does "
         "not matter). Self-test: `bash tests/smoke.sh`.\n")


def _t(family: str, category: str, script: str, spec: str, buggy: str, fixed: str, smoke: str, hidden: str,
       extra: dict | None = None, graded: list[str] | None = None) -> dict:
    files = graded or [script]
    h, v = bash_task(files, hidden)
    ws = {script: d(buggy), "tests/smoke.sh": d(smoke), **(extra or {})}
    return {"family": family, "category": category, "spec": d(spec).rstrip() + _NOTE.format(script=script),
            "workspace": ws, "reference": {script: d(fixed)}, "hidden": h, "verify": v}


TASKS: list[dict] = []

# --------------------------------------------------------------------------------------------- 0 log rotation
TASKS.append(_t("log-rotate", "multi-bug", "rotate.sh", r'''
    # rotate.sh: rotate log files safely

    `rotate.sh` is run from cron to rotate logs, but it breaks on file names with spaces or glob characters, keeps
    too many files, loses the file mode and rotates empty logs. Required behaviour of
    `rotate.sh [-n KEEP] [-z] [--] FILE...`:

    - `KEEP` (default 5) is a positive integer; a bad `-n`, an unknown option or no FILE is a usage error: exit
      status 2, with a usage line on stderr.
    - For each FILE in order: a missing FILE prints `rotate.sh: FILE: missing` to stderr and the script continues
      with the others but exits 1 at the end. An empty FILE (size 0) is left alone.
    - Otherwise: delete every rotation numbered `>= KEEP` (`FILE.N` and `FILE.N.gz`, any N, including stray ones
      such as `FILE.9` when KEEP is 3), then shift `FILE.i[.gz]` to `FILE.(i+1)[.gz]` from the highest down,
      move FILE to `FILE.1`, and recreate FILE empty with the same permission bits as before. Other files with the
      same prefix (`FILE.old`, `FILE.1.bak`) are never touched.
    - With `-z`, the new `FILE.1` is compressed with gzip to `FILE.1.gz` (older rotations keep their form).
    - File names may contain spaces, glob characters and leading dashes (after `--`).
''', r'''
    #!/bin/bash
    # rotate.sh: rotate log files (see SPEC.md)
    keep=5
    if [ "$1" = "-n" ]; then keep=$2; shift 2; fi
    for f in $*; do
      i=$keep
      while [ $i -gt 1 ]; do
        prev=$((i - 1))
        [ -f $f.$prev ] && mv $f.$prev $f.$i
        i=$prev
      done
      mv $f $f.1
      touch $f
    done
''', r'''
    #!/usr/bin/env bash
    # rotate.sh: rotate log files (see SPEC.md)
    set -u
    keep=5 zip=0
    usage() { echo "usage: rotate.sh [-n KEEP] [-z] [--] FILE..." >&2; exit 2; }
    while getopts ':n:z' o; do
      case $o in
        n) keep=$OPTARG ;;
        z) zip=1 ;;
        *) usage ;;
      esac
    done
    shift $((OPTIND - 1))
    [[ $keep =~ ^[1-9][0-9]*$ ]] || usage
    (( $# > 0 )) || usage
    rc=0
    for f in "$@"; do
      if [[ ! -f $f ]]; then
        echo "rotate.sh: $f: missing" >&2
        rc=1
        continue
      fi
      [[ -s $f ]] || continue
      for old in "$f".*; do
        [[ -e $old ]] || continue
        suf=${old#"$f".}
        n=${suf%.gz}
        if [[ $n =~ ^[0-9]+$ ]] && (( 10#$n >= keep )); then
          rm -f -- "$old"
        fi
      done
      for (( i = keep - 1; i >= 1; i-- )); do
        for ext in "" .gz; do
          if [[ -e $f.$i$ext ]]; then mv -f -- "$f.$i$ext" "$f.$((i + 1))$ext"; fi
        done
      done
      mode=$(stat -c %a -- "$f")
      mv -- "$f" "$f.1"
      : > "$f"
      chmod "$mode" -- "$f"
      if (( zip )); then gzip -n -f -- "$f.1"; fi
    done
    exit $rc
''', r'''
    #!/usr/bin/env bash
    set -eu
    d=$(mktemp -d); cd "$d"
    echo hello > app.log
    bash "$OLDPWD/rotate.sh" app.log
    [ "$(cat app.log.1)" = hello ] && [ ! -s app.log ] && echo OK
''', r'''
    R="$S/rotate.sh"
    ls_all() { LC_ALL=C ls -A | LC_ALL=C sort | tr '\n' '|'; }
    newdir; cd "$T"
    printf 'one\n' > 'my app.log'; chmod 640 'my app.log'
    run bash "$R" 'my app.log'
    expect_eq "$rc" 0 "rc"
    expect_eq "$(ls_all)" "my app.log|my app.log.1|" "first rotation"
    expect_eq "$(cat 'my app.log.1')" one "content moved"
    expect_eq "$(stat -c %s 'my app.log')" 0 "new file is empty"
    expect_eq "$(stat -c %a 'my app.log')" 640 "mode kept"
    for k in 2 3 4 5 6 7; do printf 'gen%s\n' $k > 'my app.log'; bash "$R" -n 3 'my app.log'; done
    expect_eq "$(ls_all)" "my app.log|my app.log.1|my app.log.2|my app.log.3|" "keep 3"
    expect_eq "$(cat 'my app.log.1' 'my app.log.2' 'my app.log.3' | tr '\n' ' ')" "gen7 gen6 gen5 " "shift order"
    run bash "$R" 'my app.log'
    expect_eq "$rc" 0 "empty file rc"
    expect_eq "$(cat 'my app.log.1')" gen7 "empty file not rotated"

    newdir; cd "$T"
    printf 'zz\n' > z.log; chmod 600 z.log; printf 'old1\n' > z.log.1; printf 'old2\n' | gzip > z.log.2.gz
    echo stray > z.log.7; echo stray | gzip > z.log.12.gz; echo keep > z.log.notes; echo keep > z.log.1.bak
    run bash "$R" -z -n 4 z.log
    expect_eq "$rc" 0 "-z rc"
    expect_eq "$(ls_all)" "z.log|z.log.1.bak|z.log.1.gz|z.log.2|z.log.3.gz|z.log.notes|" "-z listing"
    expect_eq "$(gzip -dc z.log.1.gz)" zz "-z content"
    expect_eq "$(cat z.log.2)" old1 "older plain rotation"
    expect_eq "$(gzip -dc z.log.3.gz)" old2 "older gz rotation"
    expect_eq "$(stat -c %a z.log)" 600 "-z mode"
    expect_eq "$(cat z.log.1.bak)" keep "unrelated file untouched"

    newdir; cd "$T"
    echo g > '[ab].log'; echo a > a.log; echo b > b.log.1; echo dash > -x.log; echo s > 'two  spaces.log'
    run bash "$R" -n 2 -- '[ab].log' -x.log nope.log 'two  spaces.log'
    expect_eq "$rc" 1 "missing file makes rc 1"
    expect_eq "$err" "rotate.sh: nope.log: missing" "missing message"
    expect_eq "$(ls_all)" "-x.log|-x.log.1|[ab].log|[ab].log.1|a.log|b.log.1|two  spaces.log|two  spaces.log.1|" "glob and dash names"
    expect_eq "$(cat a.log b.log.1)" "a
    b" "glob did not match other files"
    expect_eq "$(cat 'two  spaces.log.1')" s "double space name"

    newdir; cd "$T"; echo x > l.log
    for args in "-n 0 l.log" "-n abc l.log" "-n -1 l.log" "-q l.log" "" "-n"; do
      run bash "$R" $args
      expect_eq "$rc" 2 "usage error for [$args]"
    done
    expect_eq "$(ls_all)" "l.log|" "usage errors change nothing"
    echo y > l.log.1; echo z > l.log.2
    run bash "$R" -n 1 l.log
    expect_eq "$(ls_all)" "l.log|l.log.1|" "keep 1"
    expect_eq "$(cat l.log.1)" x "keep 1 content"
''', ))

# --------------------------------------------------------------------------------------------- 1 GFS backup prune
TASKS.append(_t("backup-prune", "implement", "prune.sh", r'''
    # prune.sh: grandfather-father-son backup retention

    Implement `prune.sh [--dry-run] [--daily N] [--weekly N] [--monthly N] DIR` (defaults 7, 4, 12).

    - Backups are the regular files (not symlinks, not directories) directly inside DIR named
      `backup-YYYYMMDD-HHMMSS.tar.gz` that encode a real date and time (no 31 February, no hour 24). Everything
      else is ignored and never deleted.
    - Kept: the newest backup overall; for each of the N most recent calendar days that have backups, the newest
      backup of that day (`--daily`); likewise for the N most recent ISO 8601 weeks (ISO week-numbering year and
      week, Monday start) and the N most recent calendar months. A backup kept by any rule is kept. All dates are
      the ones in the names (ignore file times; no time zones).
    - Every other backup is deleted. For each deleted backup print `delete NAME` (base name), in ascending name
      order. With `--dry-run` print the same lines but delete nothing.
    - N may be 0. A non-integer N, an unknown option, a missing or extra argument, or a DIR that is not a directory
      exits 2 with a message on stderr.
''', r'''
    #!/bin/bash
    # prune.sh: delete old backups (see SPEC.md)
    cd "$1"
    ls -t backup-*.tar.gz | tail -n +8 | while read f; do
      echo "delete $f"
      rm "$f"
    done
''', r'''
    #!/usr/bin/env bash
    # prune.sh: grandfather-father-son backup retention (see SPEC.md)
    set -euo pipefail
    export LC_ALL=C
    daily=7 weekly=4 monthly=12 dry=0
    usage() { echo "usage: prune.sh [--dry-run] [--daily N] [--weekly N] [--monthly N] DIR" >&2; exit 2; }
    num() { [[ ${1-} =~ ^[0-9]+$ ]] || usage; }
    while (( $# )); do
      case $1 in
        --dry-run) dry=1 ;;
        --daily) num "${2-}"; daily=$2; shift ;;
        --weekly) num "${2-}"; weekly=$2; shift ;;
        --monthly) num "${2-}"; monthly=$2; shift ;;
        --) shift; break ;;
        -*) usage ;;
        *) break ;;
      esac
      shift
    done
    (( $# == 1 )) || usage
    dir=$1
    [[ -d $dir ]] || { echo "prune.sh: $dir: not a directory" >&2; exit 2; }
    re='^backup-([0-9]{4})([0-9]{2})([0-9]{2})-([0-9]{2})([0-9]{2})([0-9]{2})\.tar\.gz$'
    declare -A dayk weekk monthk
    names=()
    while IFS= read -r -d '' p; do
      n=${p##*/}
      [[ $n =~ $re ]] || continue
      [[ -f $p && ! -L $p ]] || continue
      m=("${BASH_REMATCH[@]}")
      stamp="${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]}:${m[6]}"
      info=$(date -u -d "$stamp" '+%Y%m%d-%H%M%S %G-%V' 2>/dev/null) || continue
      [[ ${info% *} == "${m[1]}${m[2]}${m[3]}-${m[4]}${m[5]}${m[6]}" ]] || continue
      names+=("$n")
      dayk[$n]=${m[1]}${m[2]}${m[3]}
      weekk[$n]=${info#* }
      monthk[$n]=${m[1]}${m[2]}
    done < <(find "$dir" -mindepth 1 -maxdepth 1 -print0)
    (( ${#names[@]} )) || exit 0
    mapfile -t newest < <(printf '%s\n' "${names[@]}" | sort -r)
    declare -A keep
    keep[${newest[0]}]=1
    pick() { # pick LIMIT ARRAYNAME
      local limit=$1 n k count=0
      local -n key=$2
      local -A seen=()
      for n in "${newest[@]}"; do
        k=${key[$n]}
        [[ -n ${seen[$k]+x} ]] && continue
        (( count < limit )) || break
        seen[$k]=1; count=$((count + 1)); keep[$n]=1
      done
    }
    pick "$daily" dayk
    pick "$weekly" weekk
    pick "$monthly" monthk
    for n in $(printf '%s\n' "${names[@]}" | sort); do
      [[ -n ${keep[$n]+x} ]] && continue
      echo "delete $n"
      (( dry )) || rm -f -- "$dir/$n"
    done
''', r'''
    #!/usr/bin/env bash
    set -eu
    d=$(mktemp -d)
    for day in 01 02 03 04 05 06 07 08 09; do : > "$d/backup-202601${day}-020000.tar.gz"; done
    bash "$(dirname "$0")/../prune.sh" "$d"
    [ "$(ls "$d" | wc -l)" = 7 ] && echo OK
''', r'''
    P="$S/prune.sh"
    model() { python3 -I - "$@" <<'PY'
    import datetime, os, re, sys
    d = sys.argv[1]; limits = list(map(int, sys.argv[2:5]))
    rx = re.compile(r'^backup-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})\.tar\.gz$')
    bs = []
    for n in os.listdir(d):
        m = rx.match(n); p = os.path.join(d, n)
        if not m or os.path.islink(p) or not os.path.isfile(p):
            continue
        try:
            t = datetime.datetime(*map(int, m.groups()))
        except ValueError:
            continue
        bs.append((n, t))
    bs.sort(reverse=True)
    keep = {bs[0][0]} if bs else set()
    for limit, kf in zip(limits, (lambda t: t.date(), lambda t: t.isocalendar()[:2], lambda t: (t.year, t.month))):
        seen = []
        for n, t in bs:
            k = kf(t)
            if k in seen:
                continue
            if len(seen) >= limit:
                break
            seen.append(k); keep.add(n)
    for n, _ in sorted(bs):
        if n not in keep:
            print('delete ' + n)
    PY
    }
    newdir; B="$T/b"; mkdir "$B"
    python3 -I - "$B" <<'PY'
    import datetime, os, sys
    d = sys.argv[1]; t = datetime.datetime(2025, 9, 20, 2, 0, 0)
    while t <= datetime.datetime(2026, 3, 31, 2, 0, 0):
        open(os.path.join(d, t.strftime('backup-%Y%m%d-%H%M%S.tar.gz')), 'w').close(); t += datetime.timedelta(days=1)
    for n in ['backup-20260331-140000.tar.gz', 'backup-20260330-235959.tar.gz', 'backup-20251231-235959.tar.gz',
              'backup-20260231-020000.tar.gz', 'backup-20260101-250000.tar.gz', 'backup-20260101-020000.tar.gz.part',
              'backup-2026010-020000.tar.gz', 'notes.txt', 'Backup-20200101-000000.tar.gz', 'backup-20200101-000000.tar.gz']:
        open(os.path.join(d, n), 'w').close()
    os.symlink('notes.txt', os.path.join(d, 'backup-20260401-000000.tar.gz'))
    os.mkdir(os.path.join(d, 'backup-20260402-000000.tar.gz'))
    PY
    total=$(ls -A "$B" | wc -l)
    want=$(model "$B" 7 4 12)
    run bash "$P" --dry-run "$B"
    expect_eq "$rc" 0 "dry-run rc"
    expect_eq "$out" "$want" "dry-run deletions"
    expect_eq "$(ls -A "$B" | wc -l)" "$total" "dry-run deletes nothing"
    has() { grep -qxF -- "delete $1" <<<"$out" && echo deleted || echo kept; }
    expect_eq "$(has backup-20260331-020000.tar.gz)" deleted "older backup of the newest day"
    expect_eq "$(has backup-20260331-140000.tar.gz)" kept "newest overall"
    expect_eq "$(has backup-20260330-020000.tar.gz)" deleted "older same-day"
    expect_eq "$(has backup-20260330-235959.tar.gz)" kept "newest of day"
    expect_eq "$(has backup-20251231-235959.tar.gz)" kept "monthly December"
    expect_eq "$(has backup-20251231-020000.tar.gz)" deleted "older December"
    expect_eq "$(has backup-20250930-020000.tar.gz)" kept "monthly September"
    expect_eq "$(has backup-20250920-020000.tar.gz)" deleted "old September"
    expect_eq "$(has backup-20200101-000000.tar.gz)" kept "monthly 2020 (within the 12 most recent months that have backups)"
    expect_eq "$(grep -c . <<<"$out")" "$(grep -c . <<<"$want")" "deletion count"
    expect_eq "$(grep -cE 'part|notes|Backup|20260231|250000|2026010-|20260401|20260402' <<<"$out")" 0 "non-backups never deleted"
    run bash "$P" "$B"
    expect_eq "$out" "$want" "real run output"
    expect_eq "$(ls -A "$B" | wc -l)" "$(( total - $(grep -c . <<<"$want") ))" "real run deleted"
    expect_eq "$(ls -A "$B" | grep -c -e notes -e part -e 20260231 -e 20260401 -e 20260402)" 5 "ignored files remain"
    run bash "$P" "$B"
    expect_eq "$out" "" "idempotent"
    want=$(model "$B" 2 0 1)
    run bash "$P" --daily 2 --weekly 0 --monthly 1 "$B"
    expect_eq "$out" "$want" "custom limits"
    expect_eq "$(model "$B" 0 0 0)" "delete backup-20260330-235959.tar.gz" "custom limits left the newest two days"
    newdir; B="$T/w"; mkdir "$B"
    for s in 20201228-000000 20210103-235959 20210104-000000 20201227-120000 20191230-010000 20191229-010000; do : > "$B/backup-$s.tar.gz"; done
    run bash "$P" --dry-run --daily 0 --weekly 3 --monthly 0 "$B"
    expect_eq "$out" "$(model "$B" 0 3 0)" "ISO weeks across year ends"
    expect_eq "$out" "delete backup-20191229-010000.tar.gz
    delete backup-20191230-010000.tar.gz
    delete backup-20201228-000000.tar.gz" "ISO week 2020-W53 and 2020-W01 boundaries"
    for args in "" "--daily x $B" "--weekly $B" "--frobnicate $B" "$B $B" "$T/nope"; do
      run bash "$P" $args
      expect_eq "$rc" 2 "usage error [$args]"
    done
'''))

# --------------------------------------------------------------------------------------------- 2 dedupe
TASKS.append(_t("dedupe-hardlink", "implement", "dedupe.sh", r'''
    # dedupe.sh: find and hard-link duplicate files

    Implement `dedupe.sh [--link] DIR...`.

    - Consider the regular files (not symlinks) of size > 0 under the DIRs, recursively. Paths are printed as
      `find DIR...` would print them (so `tree/a`, not `./tree/a`).
    - Paths that are already hard links to the same file (same device and inode) count as one file, represented by
      the smallest of its paths (byte order, `LC_ALL=C`).
    - Two files are duplicates when their contents are identical (compare a cryptographic hash, but only for files of
      equal size). Print every group of at least two duplicate files: its paths in ascending byte order, one per
      line; groups are separated by one empty line and ordered by their first path. No duplicates: no output.
    - `--link`: replace every path of every file in a group, except the group's first file, with a hard link to the
      first file. Replacement must be atomic per path (link to a temporary name in the same directory, then rename);
      leave no temporary files behind. Afterwards a second run prints nothing.
    - Names may contain spaces, glob characters and leading dashes (newlines need not be supported). No DIR: usage
      on stderr, exit 2.
''', r'''
    #!/bin/bash
    # dedupe.sh: report duplicate files (see SPEC.md)
    for f in $(find $1 -type f); do md5sum $f; done | sort | uniq -w32 -D
''', r'''
    #!/usr/bin/env bash
    # dedupe.sh: find and hard-link duplicate files (see SPEC.md)
    set -euo pipefail
    export LC_ALL=C
    link=0
    if [[ ${1-} == --link ]]; then link=1; shift; fi
    (( $# )) || { echo "usage: dedupe.sh [--link] DIR..." >&2; exit 2; }
    declare -A rep paths size
    # one record per path: inode key, size, path (sorted by path so the first path of an inode is its smallest)
    while IFS=$'\t' read -r ino sz p; do
      if [[ -z ${rep[$ino]+x} ]]; then
        rep[$ino]=$p; size[$ino]=$sz; paths[$ino]=$p
      else
        paths[$ino]+=$'\n'$p
      fi
    done < <(find "$@" -type f -size +0c -printf '%D:%i\t%s\t%p\n' | sort -t$'\t' -k3)
    declare -A bysize
    for ino in "${!rep[@]}"; do bysize[${size[$ino]}]=$(( ${bysize[${size[$ino]}]:-0} + 1 )); done
    declare -A members inode_of
    keys=()
    while IFS=$'\t' read -r p ino; do
      h=$(sha256sum < "$p"); h=${size[$ino]}:${h%% *}
      inode_of[$p]=$ino
      if [[ -z ${members[$h]+x} ]]; then keys+=("$h"); members[$h]=$p; else members[$h]+=$'\n'$p; fi
    done < <(for ino in "${!rep[@]}"; do
               (( ${bysize[${size[$ino]}]} > 1 )) && printf '%s\t%s\n' "${rep[$ino]}" "$ino"
             done | sort -t$'\t' -k1,1)
    first=1
    for h in "${keys[@]}"; do
      [[ ${members[$h]} == *$'\n'* ]] || continue
      (( first )) || echo
      first=0
      printf '%s\n' "${members[$h]}"
      if (( link )); then
        mapfile -t group <<<"${members[$h]}"
        target=${group[0]}
        for p in "${group[@]:1}"; do
          mapfile -t all <<<"${paths[${inode_of[$p]}]}"
          for q in "${all[@]}"; do
            tmp="$(dirname -- "$q")/.dedupe.$$.$RANDOM"
            ln -- "$target" "$tmp"
            mv -f -- "$tmp" "$q"
          done
        done
      fi
    done
''', r'''
    #!/usr/bin/env bash
    set -eu
    d=$(mktemp -d); cd "$d"; mkdir t
    echo same > t/a; echo same > t/b; echo other > t/c
    out=$(bash "$OLDPWD/dedupe.sh" t)
    [ "$out" = "t/a
    t/b" ] && echo OK
''', r'''
    D="$S/dedupe.sh"
    newdir; cd "$T"; mkdir -p tree/sub 'tree/with space' 'tree/[g]'
    printf 'alpha\n' > tree/a; printf 'alpha\n' > 'tree/with space/a copy'; printf 'alpha\n' > 'tree/-dash'
    printf 'beta\n' > tree/sub/b; ln tree/sub/b tree/sub/b-hard
    printf 'betb\n' > tree/sub/c
    : > tree/empty1; : > tree/empty2
    ln -s a tree/link-to-a; ln -s sub/b tree/link-to-b
    printf 'gamma\n' > 'tree/[g]/*'; printf 'gamma\n' > tree/zz; ln tree/zz tree/zz-hard
    head -c 100000 /dev/zero > tree/big1; head -c 100000 /dev/zero > tree/big2; { head -c 99999 /dev/zero; printf x; } > tree/big3
    run bash "$D" tree
    expect_eq "$rc" 0 "rc"
    expect_eq "$out" "tree/-dash
    tree/a
    tree/with space/a copy

    tree/[g]/*
    tree/zz

    tree/big1
    tree/big2" "groups"
    run bash "$D" --link tree
    expect_eq "$rc" 0 "--link rc"
    ino() { stat -c %i -- "$1"; }
    expect_eq "$(ino tree/a)" "$(ino tree/-dash)" "a linked"
    expect_eq "$(ino 'tree/with space/a copy')" "$(ino tree/-dash)" "a copy linked"
    expect_eq "$(ino tree/zz)" "$(ino 'tree/[g]/*')" "zz linked"
    expect_eq "$(ino tree/zz-hard)" "$(ino 'tree/[g]/*')" "every path of a duplicate inode is linked"
    expect_eq "$(ino tree/big2)" "$(ino tree/big1)" "big linked"
    expect_eq "$(stat -c %h tree/-dash)" 3 "link count"
    [[ $(ino tree/big3) != $(ino tree/big1) ]] && expect_eq ok ok "same size, other content not linked" || fail "big3 linked"
    [[ $(ino tree/sub/c) != $(ino tree/sub/b) ]] && expect_eq ok ok "c not linked" || fail "c linked"
    expect_eq "$(cat 'tree/with space/a copy')" alpha "content kept"
    expect_eq "$(find tree -name '.dedupe*' -o -name '*.tmp' | wc -l)" 0 "no temp files"
    expect_eq "$(find tree -type l | wc -l)" 2 "symlinks untouched"
    expect_eq "$(readlink tree/link-to-a)" a "symlink target kept"
    run bash "$D" tree
    expect_eq "$out" "" "second run is clean"
    newdir; cd "$T"; mkdir one two
    echo x > one/f; echo x > two/f; echo y > two/g; echo y > 'one/g g'
    run bash "$D" two one
    expect_eq "$out" "one/f
    two/f

    one/g g
    two/g" "several DIRs, groups ordered by first path"
    run bash "$D" ./one
    expect_eq "$out" "" "no duplicates"
    run bash "$D"
    expect_eq "$rc" 2 "usage"
'''))

# --------------------------------------------------------------------------------------------- 3 process tree
TASKS.append(_t("process-tree", "implement", "pstree.sh", r'''
    # pstree.sh: print a process tree from a ps snapshot

    Implement `pstree.sh FILE [PID]`. FILE is a snapshot with one process per line: `PID PPID COMMAND...`, fields
    separated by runs of spaces or tabs, COMMAND being the rest of the line after the whitespace that follows PPID
    (it may be empty and keeps its internal spacing). Lines may end in CRLF. Blank lines are ignored. The first non-blank line is a header and is skipped if
    its first two fields are not both numeric.

    - Output one line per process: `INDENT PID` then, if COMMAND is non-empty, a space and COMMAND; INDENT is two
      spaces per depth. PIDs are printed as numbers (`007` -> `7`). Children are printed after their parent, depth
      first, in ascending numeric PID order.
    - Roots: processes whose PPID is 0, equal to their own PID, or not present in the file; printed in ascending
      PID order at depth 0.
    - Processes not reachable from any root (parent cycles) follow after one line `cycle:`: repeatedly take the
      smallest unprinted PID and print its tree at depth 1, never printing a process twice.
    - With PID: print only the tree rooted at that process (depth 0, no `cycle:` section, still never printing a
      process twice); a PID not in the file is reported as `pstree.sh: no such pid PID` on stderr (exit status 1).
    - A later malformed line (non-numeric PID or PPID) prints `pstree.sh: line N: malformed` (N is the physical
      line number) and a repeated PID prints `pstree.sh: duplicate pid PID`, both to stderr with exit 1 and no
      output. Usage errors exit 2. Snapshots may have 5,000 processes in one chain.
''', r'''
    #!/bin/bash
    # pstree.sh: print a process tree (see SPEC.md)
    show() {
      grep " $1 " "$FILE" | while read pid ppid cmd; do
        [ "$ppid" = "$1" ] || continue
        echo "$2$pid $cmd"
        show $pid "$2  "
      done
    }
    FILE=$1
    show 0 ""
''', r'''
    #!/usr/bin/env bash
    # pstree.sh: print a process tree from a ps snapshot (see SPEC.md)
    set -u
    usage() { echo "usage: pstree.sh FILE [PID]" >&2; exit 2; }
    (( $# == 1 || $# == 2 )) || usage
    [[ -f $1 && -r $1 ]] || { echo "pstree.sh: cannot read $1" >&2; exit 2; }
    if (( $# == 2 )) && ! [[ $2 =~ ^[0-9]+$ ]]; then usage; fi
    exec awk -v root="${2-}" '
    function walk(start, d0,   sp, p, d, j) {
      sp = 1; st[1] = start; sd[1] = d0
      while (sp > 0) {
        p = st[sp]; d = sd[sp]; sp--
        if (p in vis) continue
        vis[p] = 1
        printf "%*s%s\n", 2 * d, "", p (cmd[p] == "" ? "" : " " cmd[p])
        for (j = nk[p]; j >= 1; j--) if (!(kid[p, j] in vis)) { st[++sp] = kid[p, j]; sd[sp] = d + 1 }
      }
    }
    function sortkids(q,   i, j, v) {
      for (i = 2; i <= nk[q]; i++) {
        v = kid[q, i]
        for (j = i - 1; j >= 1 && kid[q, j] > v; j--) kid[q, j + 1] = kid[q, j]
        kid[q, j + 1] = v
      }
    }
    {
      sub(/\r$/, "")
      if ($0 ~ /^[ \t]*$/) next
      first = !started; started = 1
      if ($1 !~ /^[0-9]+$/ || $2 !~ /^[0-9]+$/) {
        if (first) next
        printf "pstree.sh: line %d: malformed\n", NR > "/dev/stderr"; bad = 1; exit 1
      }
      pid = $1 + 0; ppid = $2 + 0
      if (pid in cmd) { printf "pstree.sh: duplicate pid %d\n", pid > "/dev/stderr"; bad = 1; exit 1 }
      c = $0; sub(/^[ \t]*[0-9]+[ \t]+[0-9]+[ \t]*/, "", c)
      cmd[pid] = c; parent[pid] = ppid; order[++np] = pid
    }
    END {
      if (bad) exit 1
      for (i = 1; i <= np; i++) {
        p = order[i]; q = parent[p]
        if (q != p && (q in cmd)) { nk[q]++; kid[q, nk[q]] = p; multi[q] = 1 }
      }
      for (q in multi) if (nk[q] > 1) sortkids(q)
      n = asort(order, sorted)
      if (root != "") {
        r = root + 0
        if (!(r in cmd)) { printf "pstree.sh: no such pid %s\n", root > "/dev/stderr"; exit 1 }
        walk(r, 0); exit 0
      }
      for (i = 1; i <= n; i++) { p = sorted[i]; q = parent[p]; if (q == 0 || q == p || !(q in cmd)) walk(p, 0) }
      for (i = 1; i <= n; i++) if (!(sorted[i] in vis)) { if (!hdr) { print "cycle:"; hdr = 1 } walk(sorted[i], 1) }
    }' "$1"
''', r'''
    #!/usr/bin/env bash
    set -eu
    f=$(mktemp)
    printf 'PID PPID CMD\n1 0 init\n2 1 sh\n' > "$f"
    out=$(bash "$(dirname "$0")/../pstree.sh" "$f")
    [ "$out" = "1 init
      2 sh" ] && echo OK
''', r'''
    P="$S/pstree.sh"
    newdir; cd "$T"
    cat > ps.txt <<'EOF'
      PID  PPID CMD
        1     0 /sbin/init splash
      120     1 /usr/sbin/sshd -D
     4021   120 sshd: robin [priv]

     4030  4021 -bash
     4100  4030 vim  notes.txt
       88     1 /lib/systemd/systemd-journald
      777   999 orphan-worker --x
       50    51 loop-a
       51    50 loop-b
       52    51 loop-child
        2     2 kthreadd
       10	1
    EOF
    want='1 /sbin/init splash
      10
      88 /lib/systemd/systemd-journald
      120 /usr/sbin/sshd -D
        4021 sshd: robin [priv]
          4030 -bash
            4100 vim  notes.txt
    2 kthreadd
    777 orphan-worker --x
    cycle:
      50 loop-a
        51 loop-b
          52 loop-child'
    run bash "$P" ps.txt
    expect_eq "$rc" 0 "rc"
    expect_eq "$out" "$want" "full tree"
    sed 's/$/\r/' ps.txt > crlf.txt
    run bash "$P" crlf.txt
    expect_eq "$out" "$want" "CRLF input"
    run bash "$P" ps.txt 4021
    expect_eq "$out" "4021 sshd: robin [priv]
      4030 -bash
        4100 vim  notes.txt" "subtree"
    run bash "$P" ps.txt 51
    expect_eq "$out" "51 loop-b
      50 loop-a
      52 loop-child" "subtree in a cycle"
    run bash "$P" ps.txt 9999
    expect_eq "$rc" 1 "no such pid rc"; expect_eq "$err" "pstree.sh: no such pid 9999" "no such pid msg"; expect_eq "$out" "" "no such pid out"
    printf '5 0 root\n100 5 c\n9 5 a\n10 5 b\n0010 5 dup\n' > dup.txt
    run bash "$P" dup.txt
    expect_eq "$rc" 1 "dup rc"; expect_eq "$err" "pstree.sh: duplicate pid 10" "dup msg"; expect_eq "$out" "" "dup out"
    printf '5 0 root\n100 5 c\n9 5 a\n010 5 b\n' > num.txt
    run bash "$P" num.txt
    expect_eq "$out" "5 root
      9 a
      10 b
      100 c" "numeric child order and no header"
    printf 'PID PPID CMD\n1 0 x\n\nabc 1 y\n' > bad.txt
    run bash "$P" bad.txt
    expect_eq "$rc" 1 "malformed rc"; expect_eq "$err" "pstree.sh: line 4: malformed" "malformed msg"
    python3 -I -c 'import sys; print("PID PPID CMD"); [print(i, i - 1, "w%d" % i) for i in range(1, 5001)]' > deep.txt
    run bash "$P" deep.txt
    expect_eq "$(wc -l <<<"$out")" 5000 "deep chain lines"
    expect_eq "$(tail -n 1 <<<"$out")" "$(printf '%*s5000 w5000' 9998 '')" "deep chain indent"
    run bash "$P"
    expect_eq "$rc" 2 "usage"
    run bash "$P" ps.txt abc
    expect_eq "$rc" 2 "bad pid usage"
'''))

# --------------------------------------------------------------------------------------------- 4 Makefile
_SRC = {
    "src/main.c": d(r'''
        #include <stdio.h>
        #include <string.h>
        #include "fmt.h"
        #include "util.h"

        int main(int argc, char **argv) {
            if (argc > 1 && strcmp(argv[1], "--selftest") == 0) {
                char buf[32];
                fmt_number(buf, sizeof buf, 1234567);
                return clamp_int(5, 0, 3) == 3 && fmt_width(12345) == 5 && strcmp(buf, "1,234,567") == 0 ? 0 : 1;
            }
            char buf[32];
            fmt_number(buf, sizeof buf, clamp_int(argc * 1000, 0, 4000));
            printf("%s\n", buf);
            return 0;
        }
    '''),
    "src/util.h": d(r'''
        #ifndef UTIL_H
        #define UTIL_H
        int clamp_int(int v, int lo, int hi);
        #endif
    '''),
    "src/util.c": d(r'''
        #include "util.h"

        int clamp_int(int v, int lo, int hi) {
            return v < lo ? lo : v > hi ? hi : v;
        }
    '''),
    "src/fmt.h": d(r'''
        #ifndef FMT_H
        #define FMT_H
        #include <stddef.h>
        void fmt_number(char *out, size_t cap, int v);
        int fmt_width(int v);
        #endif
    '''),
    "src/fmt.c": d(r'''
        #include <stdio.h>
        #include <string.h>
        #include "fmt.h"

        int fmt_width(int v) {
            int w = 1;
            while (v >= 10) { v /= 10; w++; }
            return w;
        }

        void fmt_number(char *out, size_t cap, int v) {
            char digits[16];
            snprintf(digits, sizeof digits, "%d", v);
            size_t n = strlen(digits), o = 0;
            for (size_t i = 0; i < n && o + 1 < cap; i++) {
                if (i > 0 && (n - i) % 3 == 0 && o + 2 < cap) out[o++] = ',';
                out[o++] = digits[i];
            }
            out[o] = '\0';
        }
    '''),
}
TASKS.append(_t("makefile-deps", "multi-bug", "Makefile", r'''
    # Makefile: correct incremental builds

    The `Makefile` of this small C program rebuilds the wrong things: editing a header does not recompile anything,
    objects land in the top directory, `make clean` fails on a clean tree, `-j` builds race and `install` ignores
    staging. Rewrite it (do not change `src/`) so that:

    - `make` (default target `all`) builds `build/app` from every `src/*.c` (a new `.c` file is picked up without
      editing the Makefile); objects go to `build/obj/NAME.o`. A second `make` does nothing (`make -q` exits 0).
    - Header dependencies are generated automatically: changing a header recompiles exactly the objects whose
      sources include it, then relinks. Deleting a header that is no longer included must not break the build.
    - `make -j8` works from a clean tree. `-Wall -Wextra` are always used; `CFLAGS`/`CC` given on the command line
      (e.g. `make CFLAGS=-O0`) replace the default optimisation flags without losing dependency tracking.
    - `make test` builds and runs `build/app --selftest`. `make install` installs the binary to
      `$(DESTDIR)$(PREFIX)/bin/app` with mode 755 (`PREFIX` defaults to `/usr/local`), creating directories.
    - `make clean` removes `build/` and nothing else, and succeeds when nothing was built. `all`, `clean`, `test`
      and `install` work even if files with those names exist.
''', r'''
    CC = gcc
    CFLAGS = -O2 -Wall
    OBJS = main.o util.o fmt.o

    app: $(OBJS)
    	$(CC) -o app $(OBJS)

    %.o: src/%.c
    	$(CC) $(CFLAGS) -c $<

    clean:
    	rm *.o app

    install:
    	cp app /usr/local/bin
''', r'''
    CFLAGS ?= -O2 -g
    WARN := -Wall -Wextra
    DEPFLAGS = -MMD -MP
    PREFIX ?= /usr/local
    DESTDIR ?=

    BUILD := build
    SRCS := $(wildcard src/*.c)
    OBJS := $(patsubst src/%.c,$(BUILD)/obj/%.o,$(SRCS))
    DEPS := $(OBJS:.o=.d)

    .PHONY: all clean test install
    all: $(BUILD)/app

    $(BUILD)/app: $(OBJS)
    	$(CC) $(LDFLAGS) -o $@ $^ $(LDLIBS)

    $(BUILD)/obj/%.o: src/%.c | $(BUILD)/obj
    	$(CC) $(CPPFLAGS) $(WARN) $(CFLAGS) $(DEPFLAGS) -c -o $@ $<

    $(BUILD)/obj:
    	mkdir -p $@

    test: $(BUILD)/app
    	./$(BUILD)/app --selftest

    install: $(BUILD)/app
    	install -d $(DESTDIR)$(PREFIX)/bin
    	install -m 755 $(BUILD)/app $(DESTDIR)$(PREFIX)/bin/app

    clean:
    	rm -rf $(BUILD)

    -include $(DEPS)
''', r'''
    #!/usr/bin/env bash
    set -eu
    d=$(mktemp -d); cp -r "$(dirname "$0")/../Makefile" "$(dirname "$0")/../src" "$d"; cd "$d"
    make -s && ./build/app && make -s test && echo OK
''', r'''
    newdir; cp -r "$S/Makefile" "$S/src" "$T"; cd "$T"
    touch clean all test install
    run make -s clean
    expect_eq "$rc" 0 "clean on a clean tree"
    run make -j8
    expect_eq "$rc" 0 "parallel build: $err"
    expect_eq "$(./build/app 2>&1)" "1,000" "binary runs"
    expect_eq "$(ls build/obj/*.o 2>/dev/null | sort | tr '\n' ' ')" "build/obj/fmt.o build/obj/main.o build/obj/util.o " "objects in build/obj"
    expect_eq "$(ls *.o app 2>/dev/null | wc -l)" 0 "nothing built in the top directory"
    run make -q
    expect_eq "$rc" 0 "up to date after build"
    compiled() { make -n 2>/dev/null | grep -oE 'src/[a-z]+\.c' | sort -u | tr '\n' ' '; }
    sleep 1; touch src/util.h
    expect_eq "$(compiled)" "src/main.c src/util.c " "util.h rebuilds its includers"
    expect_eq "$(make -n 2>/dev/null | grep -c -- '-o build/app')" 1 "relinks"
    make -s >/dev/null 2>&1
    sleep 1; touch src/fmt.h
    expect_eq "$(compiled)" "src/fmt.c src/main.c " "fmt.h rebuilds its includers"
    make -s >/dev/null 2>&1
    sleep 1; touch src/fmt.c
    expect_eq "$(compiled)" "src/fmt.c " "source change rebuilds one object"
    make -s >/dev/null 2>&1
    printf '#define EXTRA 7\n' > src/extra.h
    printf '#include "extra.h"\nint extra(void) { return EXTRA; }\n' > src/extra.c
    run make -s
    expect_eq "$rc" 0 "new source picked up"
    [[ -f build/obj/extra.o ]] && expect_eq ok ok "extra.o built" || fail "extra.o missing"
    sleep 1; printf 'int extra(void) { return 7; }\n' > src/extra.c; rm src/extra.h
    run make -s
    expect_eq "$rc" 0 "deleted header does not break the build: $err"
    run make -s clean
    expect_eq "$rc" 0 "clean"
    [[ ! -e build && -f clean && -f all && -f src/main.c ]] && expect_eq ok ok "clean removes only build/" || fail "clean removed the wrong things"
    run make -s CFLAGS=-O0 -j4
    expect_eq "$rc" 0 "CFLAGS override"
    run make -q CFLAGS=-O0
    expect_eq "$rc" 0 "CFLAGS override up to date"
    sleep 1; touch src/util.h
    expect_eq "$(make -n CFLAGS=-O0 2>/dev/null | grep -oE 'src/[a-z]+\.c' | sort -u | tr '\n' ' ')" "src/main.c src/util.c " "deps kept with CFLAGS override"
    expect_eq "$(make -n CFLAGS=-O0 2>/dev/null | grep -c -e '-Wall' )" 2 "-Wall kept with CFLAGS override"
    run make -s test
    expect_eq "$rc" 0 "make test"
    run make -s install DESTDIR="$T/stage" PREFIX=/opt/x
    expect_eq "$rc" 0 "install"
    expect_eq "$(stat -c %a "$T/stage/opt/x/bin/app" 2>/dev/null)" 755 "installed mode"
    expect_eq "$("$T/stage/opt/x/bin/app" a b)" "3,000" "installed binary"
    sed -i 's/clamp_int(5, 0, 3) == 3/clamp_int(5, 0, 3) == 4/' src/main.c
    run make -s test
    [[ $rc != 0 ]] && expect_eq ok ok "make test fails on a failing selftest" || fail "make test ignored the selftest result"
''', extra=_SRC, graded=["Makefile", *_SRC]))

# --------------------------------------------------------------------------------------------- 5 TSV join
TASKS.append(_t("tsv-join", "implement", "tsvjoin.sh", r'''
    # tsvjoin.sh: left outer join of two TSV files

    Implement `tsvjoin.sh LEFT RIGHT KEY`. Both files are tab-separated with a header line; lines may end in CRLF
    (strip the `\r`); a missing final newline is fine; empty lines in the data are skipped.

    - KEY must name a column in both headers (if it occurs more than once, the first occurrence is used); otherwise
      report `tsvjoin.sh: no column KEY in FILE` on stderr with exit status 2. Unreadable files or a wrong argument count
      also exit 2.
    - Output header: all LEFT columns, then all RIGHT columns except its key column; a right column whose name
      already appears in the left header is renamed `right.NAME`.
    - For each LEFT data row, in input order: one output row per RIGHT row with the same key (exact string
      comparison), in RIGHT order. Without a match, or when the left key is empty, output the left row once with
      empty right fields. Rows shorter than their header are padded with empty fields; longer rows are truncated
      to the header width. Output uses LF line endings and tabs.
    - Must stay fast (well under a second) for 50,000-row inputs.
''', r'''
    #!/bin/bash
    # tsvjoin.sh: join two TSV files on a column (see SPEC.md)
    join -t "$(printf '\t')" --header "$1" "$2"
''', r'''
    #!/usr/bin/env bash
    # tsvjoin.sh: left outer join of two TSV files (see SPEC.md)
    set -u
    (( $# == 3 )) || { echo "usage: tsvjoin.sh LEFT RIGHT KEY" >&2; exit 2; }
    for f in "$1" "$2"; do
      [[ -f $f && -r $f ]] || { echo "tsvjoin.sh: cannot read $f" >&2; exit 2; }
      [[ -s $f ]] || { echo "tsvjoin.sh: no column $3 in $f" >&2; exit 2; }
    done
    exec awk -F'\t' -v OFS='\t' -v key="$3" -v lname="$1" -v rname="$2" '
    FNR == 1 { phase++ }
    { sub(/\r$/, "") }
    phase == 1 && FNR == 1 {
      rw = NF; rk = 0
      for (i = 1; i <= NF; i++) { rh[i] = $i; if (!rk && $i == key) rk = i }
      if (!rk) { printf "tsvjoin.sh: no column %s in %s\n", key, rname > "/dev/stderr"; failed = 1; exit 2 }
      next
    }
    phase == 1 {
      if ($0 == "") next
      k = $rk; row = ""; sep = ""
      for (i = 1; i <= rw; i++) if (i != rk) { row = row sep $i; sep = OFS }
      cnt[k]++; match_[k, cnt[k]] = row
      next
    }
    phase == 2 && FNR == 1 {
      lw = NF; lk = 0
      for (i = 1; i <= NF; i++) { lh[$i] = 1; if (!lk && $i == key) lk = i }
      if (!lk) { printf "tsvjoin.sh: no column %s in %s\n", key, lname > "/dev/stderr"; failed = 1; exit 2 }
      hdr = $1; for (i = 2; i <= lw; i++) hdr = hdr OFS $i
      empty = ""
      for (i = 1; i <= rw; i++) if (i != rk) { hdr = hdr OFS ((rh[i] in lh) ? "right." rh[i] : rh[i]); empty = empty OFS }
      print hdr
      next
    }
    phase == 2 {
      if ($0 == "") next
      left = $1; for (i = 2; i <= lw; i++) left = left OFS $i
      k = $lk
      if (k != "" && (k in cnt)) {
        for (j = 1; j <= cnt[k]; j++) print left (rw > 1 ? OFS match_[k, j] : "")
      } else {
        print left empty
      }
    }
    END { if (failed) exit 2 }' "$2" "$1"
''', r'''
    #!/usr/bin/env bash
    set -eu
    d=$(mktemp -d); cd "$d"
    printf 'id\tname\n1\tada\n2\tbob\n' > l.tsv
    printf 'id\tcity\n2\tOslo\n' > r.tsv
    out=$(bash "$OLDPWD/tsvjoin.sh" l.tsv r.tsv id)
    [ "$out" = "$(printf 'id\tname\tcity\n1\tada\t\n2\tbob\tOslo')" ] && echo OK
''', r'''
    J="$S/tsvjoin.sh"
    newdir; cd "$T"
    printf 'uid\tname\tcity\n3\tcy\tRome\n1\tada\tLondon\r\n2\tbob\n\n4\tdee\tParis\textra\n\tnokey\tNowhere\n1\tada2\tLeeds' > users.tsv
    printf 'city\tuid\torder\tuid\n100\t1\tA1\tz\nOslo\t2\tB1\r\n200\t1\tA2\tz\n\n300\t9\tX\n400\t\tEMPTY\n' > orders.tsv
    run bash "$J" users.tsv orders.tsv uid
    expect_eq "$rc" 0 "rc"
    want=$(printf '%s\n' 'uid	name	city	right.city	order	right.uid' \
      '3	cy	Rome			' \
      '1	ada	London	100	A1	z' \
      '1	ada	London	200	A2	z' \
      '2	bob		Oslo	B1	' \
      '4	dee	Paris			' \
      '	nokey	Nowhere			' \
      '1	ada2	Leeds	100	A1	z' \
      '1	ada2	Leeds	200	A2	z')
    expect_eq "$out" "$want" "join"
    expect_eq "$(printf '%s\n' "$out" | grep -c $'\r')" 0 "no CR in output"
    printf 'k\tv\n' > rk.tsv; printf 'k\na\n' > lk.tsv
    run bash "$J" lk.tsv rk.tsv k
    expect_eq "$out" "$(printf 'k\tv\na\t')" "no right rows"
    printf 'k\nx\n' > only.tsv; printf 'k\nx\ny\n' > lonly.tsv
    run bash "$J" lonly.tsv only.tsv k
    expect_eq "$out" "$(printf 'k\nx\ny')" "right file with only the key column"
    run bash "$J" users.tsv orders.tsv order
    expect_eq "$rc" 2 "missing key rc"; expect_eq "$err" "tsvjoin.sh: no column order in users.tsv" "missing key msg"
    run bash "$J" users.tsv orders.tsv name
    expect_eq "$err" "tsvjoin.sh: no column name in orders.tsv" "missing right key msg"
    run bash "$J" users.tsv nope.tsv uid
    expect_eq "$rc" 2 "unreadable"
    run bash "$J" users.tsv orders.tsv
    expect_eq "$rc" 2 "argc"
    python3 -I -c '
    import random
    r = random.Random(5)
    with open("bl.tsv", "w") as f:
        f.write("id\tv\n")
        for i in range(50000): f.write("%d\tl%d\n" % (r.randrange(60000), i))
    with open("br.tsv", "w") as f:
        f.write("id\tw\n")
        for i in range(50000): f.write("%d\tr%d\n" % (i, i))
    '
    start=$(date +%s%N)
    run bash "$J" bl.tsv br.tsv id
    ms=$(( ($(date +%s%N) - start) / 1000000 ))
    expect_eq "$(wc -l <<<"$out")" 50001 "big join rows"
    expect_eq "$(awk -F'\t' 'NR > 1 && $1 < 50000 && $3 != "r" $1 {bad++} END {print bad + 0}' <<<"$out")" 0 "big join matches"
    (( ms < 3000 )) && expect_eq ok ok "fast" || fail "big join took ${ms}ms"
'''))

# --------------------------------------------------------------------------------------------- 6 flock runner
TASKS.append(_t("flock-runner", "multi-bug", "runlocked.sh", r'''
    # runlocked.sh: run a command under an exclusive lock

    `runlocked.sh` guards cron jobs against overlapping runs, but it uses a racy "lock file exists" check, leaves the
    lock behind when the job crashes, and loses the job's exit status. Required behaviour of
    `runlocked.sh [-w SECONDS] LOCKFILE CMD [ARG...]`:

    - Take an exclusive `flock(2)` lock on LOCKFILE (created if missing, never deleted) and run CMD with its
      arguments passed through exactly (spaces, globs, empty strings). stdin, stdout and stderr are the script's.
      Exit with CMD's exit status.
    - If the lock is held, wait up to SECONDS (a non-negative integer, default 0 = do not wait); if it is still
      held, report `runlocked: LOCKFILE is busy` on stderr and return status 75 without running CMD.
    - The lock is released as soon as CMD exits, even if CMD left background processes running (CMD and its
      children must not inherit the lock).
    - On SIGTERM or SIGINT, forward SIGTERM to CMD, wait for it, and exit 143.
    - Usage errors (bad `-w`, missing LOCKFILE or CMD) exit 2.
''', r'''
    #!/bin/bash
    # runlocked.sh: run a command unless another copy is running (see SPEC.md)
    LOCK=$1; shift
    if [ -f "$LOCK" ]; then
      echo "runlocked: $LOCK is busy"
      exit 1
    fi
    touch "$LOCK"
    $@
    rm -f "$LOCK"
''', r'''
    #!/usr/bin/env bash
    # runlocked.sh: run a command under an exclusive lock (see SPEC.md)
    set -u
    wait_s=0
    usage() { echo "usage: runlocked.sh [-w SECONDS] LOCKFILE CMD [ARG...]" >&2; exit 2; }
    while getopts ':w:' o; do
      case $o in
        w) wait_s=$OPTARG ;;
        *) usage ;;
      esac
    done
    shift $((OPTIND - 1))
    [[ $wait_s =~ ^[0-9]+$ ]] || usage
    (( $# >= 2 )) || usage
    lock=$1; shift
    exec 9>>"$lock" || exit 2
    if ! flock -x -w "$wait_s" 9; then
      echo "runlocked: $lock is busy" >&2
      exit 75
    fi
    child=
    on_signal() {
      [[ -n $child ]] && kill -TERM "$child" 2>/dev/null
      [[ -n $child ]] && wait "$child" 2>/dev/null
      exit 143
    }
    trap on_signal TERM INT
    "$@" 9>&- <&0 &
    child=$!
    wait "$child"
    rc=$?
    exit $rc
''', r'''
    #!/usr/bin/env bash
    set -eu
    d=$(mktemp -d)
    out=$(bash "$(dirname "$0")/../runlocked.sh" "$d/lock" echo hi)
    [ "$out" = hi ] && echo OK
''', r'''
    L="$S/runlocked.sh"
    newdir; cd "$T"
    run bash "$L" 'my lock' printf '[%s]' 'a b' '' '*'
    expect_eq "$rc" 0 "rc"; expect_eq "$out" "[a b][][*]" "args passed exactly"
    [[ -f 'my lock' ]] && expect_eq ok ok "lock file kept" || fail "lock file missing"
    run bash "$L" lk bash -c 'exit 42'
    expect_eq "$rc" 42 "exit status propagated"
    expect_eq "$(printf 'piped\n' | bash "$L" lk cat)" piped "stdin passed through"
    run bash "$L" lk bash -c 'echo to-err >&2'
    expect_eq "$err" "to-err" "stderr passed through"
    bash "$L" lk sleep 1.5 & holder=$!
    sleep 0.3
    t0=$(date +%s%N)
    run bash "$L" lk echo nope
    expect_eq "$rc" 75 "busy rc"; expect_eq "$err" "runlocked: lk is busy" "busy msg"; expect_eq "$out" "" "busy does not run CMD"
    expect_eq "$(( ($(date +%s%N) - t0) / 1000000 < 700 ))" 1 "no wait by default"
    run bash "$L" -w 5 lk echo waited
    expect_eq "$rc" 0 "-w rc"; expect_eq "$out" waited "-w waits for the lock"
    wait $holder
    bash "$L" lk sleep 2 & holder=$!
    sleep 0.3
    run bash "$L" -w 1 lk echo nope
    expect_eq "$rc" 75 "-w timeout"
    wait $holder
    run timeout 5 bash "$L" lk bash -c 'sleep 3 >/dev/null 2>&1 </dev/null & echo started'
    expect_eq "$out" started "background child"
    t0=$(date +%s%N)
    run bash "$L" lk echo free
    expect_eq "$out" free "lock released although CMD left a background process"
    expect_eq "$(( ($(date +%s%N) - t0) / 1000000 < 1500 ))" 1 "released promptly"
    bash "$L" lk bash -c 'trap "echo got-term > term.txt; exit 7" TERM; sleep 10 & wait' & r=$!
    sleep 0.5
    kill -TERM $r
    wait $r; rc=$?
    expect_eq "$rc" 143 "SIGTERM exit status"
    sleep 0.2
    expect_eq "$(cat term.txt 2>/dev/null)" got-term "SIGTERM forwarded to CMD"
    run bash "$L" lk echo after-term
    expect_eq "$out" after-term "lock free after SIGTERM"
    bash "$L" lk bash -c 'kill -9 $$' ; run bash "$L" lk echo after-crash
    expect_eq "$out" after-crash "lock free after CMD crash"
    for args in "" "lk" "-w x lk true" "-w -1 lk true" "-z lk true"; do
      run bash "$L" $args
      expect_eq "$rc" 2 "usage [$args]"
    done
    pids=()
    for i in $(seq 8); do bash "$L" -w 20 counter.lock bash -c 'n=$(cat c 2>/dev/null || echo 0); sleep 0.05; echo $((n + 1)) > c' & pids+=($!); done
    wait "${pids[@]}"
    expect_eq "$(cat c)" 8 "serialized increments"
'''))

# --------------------------------------------------------------------------------------------- 7 disk usage summary
TASKS.append(_t("du-summary", "implement", "dusum.sh", r'''
    # dusum.sh: apparent-size directory report

    Implement `dusum.sh [-d DEPTH] [-n TOP] DIR`.

    - A directory's size adds up the apparent sizes (`st_size`, so sparse files count in full) of all
      regular files anywhere below it. Symlinks are not followed and count 0. A file with several hard links below
      the same directory is counted once for that directory.
    - Report DIR (shown as `.`) and every directory up to DEPTH levels below it (default 1; 0 = only DIR), including
      empty ones, as lines `SIZE<TAB>PATH` with PATH relative to DIR (`sub/deep`).
    - Sort by size descending, then path ascending in byte order (`LC_ALL=C`). With `-n TOP` (TOP > 0) print only
      the first TOP lines; `-n 0` means all.
    - Names may contain spaces. Bad options or arguments, or a DIR that is not a directory, exit 2.
''', r'''
    #!/bin/bash
    # dusum.sh: report directory sizes (see SPEC.md)
    cd "$1"
    du -b --max-depth=1 . | sort -rn
''', r'''
    #!/usr/bin/env bash
    # dusum.sh: apparent-size directory report (see SPEC.md)
    set -u
    export LC_ALL=C
    depth=1 top=0
    usage() { echo "usage: dusum.sh [-d DEPTH] [-n TOP] DIR" >&2; exit 2; }
    while getopts ':d:n:' o; do
      case $o in
        d) depth=$OPTARG ;;
        n) top=$OPTARG ;;
        *) usage ;;
      esac
    done
    shift $((OPTIND - 1))
    [[ $depth =~ ^[0-9]+$ && $top =~ ^[0-9]+$ ]] || usage
    (( $# == 1 )) || usage
    [[ -d $1 ]] || { echo "dusum.sh: $1: not a directory" >&2; exit 2; }
    cd -- "$1" || exit 2
    find . -mindepth 1 \( -type d -printf 'd\t0\t-\t%P\n' \) -o \( -type f -printf 'f\t%s\t%D:%i\t%P\n' \) |
    awk -F'\t' -v OFS='\t' -v depth="$depth" '
    BEGIN { size["."] = 0 }
    {
      path = $4; n = split(path, part, "/")
      if ($1 == "d") { if (n <= depth) size[path] += 0; next }
      anc = "."
      for (i = 0; i < n && i <= depth; i++) {
        if (i > 0) anc = (i == 1 ? part[1] : anc "/" part[i])
        if (!((anc, $3) in seen)) { seen[anc, $3] = 1; size[anc] += $2 }
      }
    }
    END { for (p in size) print size[p], p }' |
    sort -t$'\t' -k1,1nr -k2,2 |
    if (( top > 0 )); then head -n "$top"; else cat; fi
''', r'''
    #!/usr/bin/env bash
    set -eu
    d=$(mktemp -d); mkdir "$d/a"; head -c 10 /dev/zero > "$d/a/f"
    out=$(bash "$(dirname "$0")/../dusum.sh" "$d")
    [ "$out" = "$(printf '10\t.\n10\ta')" ] && echo OK
''', r'''
    U="$S/dusum.sh"
    newdir; cd "$T"; mkdir -p d/sub1/deep 'd/sub 2' d/empty d/w d/x
    head -c 1000 /dev/urandom > d/a.bin
    head -c 300 /dev/zero > d/sub1/b
    head -c 50 /dev/zero > d/sub1/deep/c
    head -c 200 /dev/zero > 'd/sub 2/e'
    ln d/sub1/b 'd/sub 2/hard'; ln d/sub1/b d/sub1/b2
    ln -s a.bin d/link; ln -s /etc 'd/sub 2/etc-link'
    truncate -s 5000 d/sparse
    head -c 10 /dev/zero > d/w/f; head -c 10 /dev/zero > d/x/f
    run bash "$U" d
    expect_eq "$rc" 0 "rc"
    expect_eq "$out" "$(printf '%s\n' '6570	.' '500	sub 2' '350	sub1' '10	w' '10	x' '0	empty')" "depth 1"
    run bash "$U" -d 2 d
    expect_eq "$out" "$(printf '%s\n' '6570	.' '500	sub 2' '350	sub1' '50	sub1/deep' '10	w' '10	x' '0	empty')" "depth 2"
    run bash "$U" -d 0 d
    expect_eq "$out" "$(printf '6570\t.')" "depth 0"
    run bash "$U" -n 2 -d 5 d
    expect_eq "$out" "$(printf '%s\n' '6570	.' '500	sub 2')" "top 2"
    run bash "$U" -n 0 d/sub1
    expect_eq "$out" "$(printf '%s\n' '350	.' '50	deep')" "hard links counted once per directory"
    for args in "" "-d x d" "-n -1 d" "-q d" "d d" "nope" "d/a.bin"; do
      run bash "$U" $args
      expect_eq "$rc" 2 "usage [$args]"
    done
'''))

# --------------------------------------------------------------------------------------------- 8 template render
TASKS.append(_t("template-render", "multi-bug", "render.sh", r'''
    # render.sh: safe placeholder substitution

    `render.sh` fills configuration templates, but values containing `/`, `&` or `\` corrupt the output and a value
    such as `$(reboot)` would be executed. Required behaviour of `render.sh [-e ENVFILE] TEMPLATE` (`-` = stdin):

    - `{{NAME}}` (optional spaces inside the braces: `{{ NAME }}`) is replaced by the value of variable NAME;
      `{{NAME:-default}}` uses `default` when NAME is unset or empty (everything after `:-` up to the closing `}}`,
      after trimming the spaces next to the braces). NAME matches `[A-Za-z_][A-Za-z0-9_]*`.
    - Values come from the environment, overridden by ENVFILE: lines `KEY=VALUE` (value = everything after the first
      `=`, verbatim); blank lines, lines starting with `#` and lines without `=` are ignored.
    - Values are inserted literally: no shell evaluation, no further placeholder expansion inside values, any
      characters (including `&`, `\`, `/` and newlines) allowed.
    - `\{{` produces a literal `{{` (the text after it is not a placeholder). A `{{` with no closing `}}` on the same
      line, or with an invalid name inside, is copied literally.
    - If any placeholder refers to an unset variable without a default, print nothing on stdout, print
      `render.sh: undefined: A B` (the names, sorted, unique) on stderr, with exit status 1. Unreadable files or bad
      arguments exit 2. Output lines always end with a newline.
''', r'''
    #!/bin/bash
    # render.sh: fill {{NAME}} placeholders from the environment (see SPEC.md)
    tpl=$(cat "$1")
    for name in $(grep -o '{{[A-Za-z_]*}}' "$1" | tr -d '{}' | sort -u); do
      tpl=$(echo "$tpl" | sed "s/{{$name}}/${!name}/g")
    done
    eval "echo \"$tpl\""
''', r'''
    #!/usr/bin/env bash
    # render.sh: safe placeholder substitution (see SPEC.md)
    set -u
    envfile=
    usage() { echo "usage: render.sh [-e ENVFILE] TEMPLATE" >&2; exit 2; }
    while getopts ':e:' o; do
      case $o in
        e) envfile=$OPTARG ;;
        *) usage ;;
      esac
    done
    shift $((OPTIND - 1))
    (( $# == 1 )) || usage
    tpl=$1
    if [[ -n $envfile && ! -r $envfile ]]; then echo "render.sh: cannot read $envfile" >&2; exit 2; fi
    if [[ $tpl != - && ! -r $tpl ]]; then echo "render.sh: cannot read $tpl" >&2; exit 2; fi
    [[ $tpl == - ]] && tpl=/dev/stdin
    exec awk '
    BEGIN {
      for (k in ENVIRON) { val[k] = ENVIRON[k]; isset[k] = 1 }
      if (ARGV[1] != "") {
        while ((getline line < ARGV[1]) > 0) {
          if (line ~ /^#/ || index(line, "=") == 0) continue
          k = substr(line, 1, index(line, "=") - 1)
          val[k] = substr(line, index(line, "=") + 1); isset[k] = 1
        }
      }
      ARGV[1] = ""
    }
    {
      s = $0; o = ""
      while ((i = index(s, "{{")) > 0) {
        if (i > 1 && substr(s, i - 1, 1) == "\\") { o = o substr(s, 1, i - 2) "{{"; s = substr(s, i + 2); continue }
        rest = substr(s, i + 2); j = index(rest, "}}")
        if (j == 0) break
        inner = substr(rest, 1, j - 1)
        gsub(/^ +| +$/, "", inner)
        if (match(inner, /^[A-Za-z_][A-Za-z0-9_]*/)) {
          name = substr(inner, 1, RLENGTH); tail = substr(inner, RLENGTH + 1)
          if (tail == "" || substr(tail, 1, 2) == ":-") {
            if (tail == "") {
              if (name in isset) v = val[name]; else { missing[name] = 1; v = "" }
            } else {
              v = ((name in isset) && val[name] != "") ? val[name] : substr(tail, 3)
            }
            o = o substr(s, 1, i - 1) v; s = substr(rest, j + 2); continue
          }
        }
        o = o substr(s, 1, i + 1); s = rest
      }
      buf[++nl] = o s
    }
    END {
      for (m in missing) names[++nm] = m
      if (nm) {
        asort(names)
        msg = "render.sh: undefined:"
        for (i = 1; i <= nm; i++) msg = msg " " names[i]
        print msg > "/dev/stderr"; exit 1
      }
      for (i = 1; i <= nl; i++) print buf[i]
    }' "$envfile" "$tpl"
''', r'''
    #!/usr/bin/env bash
    set -eu
    f=$(mktemp); printf 'Hello {{WHO}}!\n' > "$f"
    out=$(WHO=world bash "$(dirname "$0")/../render.sh" "$f")
    [ "$out" = "Hello world!" ] && echo OK
''', r'''
    R="$S/render.sh"
    newdir; cd "$T"
    cat > t.conf <<'EOF'
    user={{USER_NAME}} spaced={{ USER_NAME }}
    weird={{WEIRD}}|
    dflt={{MISSING:-fallback value}} empty={{EMPTY:-dflt}} raw-empty=[{{EMPTY}}] set={{USER_NAME:-unused}}
    nested={{NESTED}} esc=\{{USER_NAME}} open={{oops and {{bad-name}} {{}} {{ 9x }}
    two={{A}}{{B}}{{A}}
    EOF
    export USER_NAME='Ada & Bob/\1' WEIRD='$(touch pwned) `touch pwned2` & \n \\ /x/' EMPTY='' NESTED='{{USER_NAME}}' A=1 B=2
    run bash "$R" t.conf
    expect_eq "$rc" 0 "rc: $err"
    expect_eq "$out" 'user=Ada & Bob/\1 spaced=Ada & Bob/\1
    weird=$(touch pwned) `touch pwned2` & \n \\ /x/|
    dflt=fallback value empty=dflt raw-empty=[] set=Ada & Bob/\1
    nested={{USER_NAME}} esc={{USER_NAME}} open={{oops and {{bad-name}} {{}} {{ 9x }}
    two=121' "render"
    [[ ! -e pwned && ! -e pwned2 ]] && expect_eq ok ok "no evaluation" || fail "template value was executed"
    printf '# comment\nUSER_NAME=from file\nEQ=a=b==\nnoequals\n\nMULTI=x\n' > vals.env
    printf '{{USER_NAME}} {{EQ}} {{MULTI}} {{A}}' > t2
    run bash "$R" -e vals.env t2
    expect_eq "$out" "from file a=b== x 1" "env file overrides, no trailing newline in template"
    expect_eq "$(bash "$R" -e vals.env t2 | tail -c 1 | od -An -c | tr -d ' ')" '\n' "output ends with newline"
    export LINES2=$'line1\nline2'
    expect_eq "$(printf 'a {{LINES2}} b\n' | bash "$R" -)" "a line1
    line2 b" "multi-line value via stdin"
    unset U1 U2 || true
    printf '{{U2}} {{U1}}\n{{U1}} {{U3:-ok}} {{USER_NAME}}\n' > t3
    run bash "$R" t3
    expect_eq "$rc" 1 "undefined rc"; expect_eq "$out" "" "undefined prints nothing"; expect_eq "$err" "render.sh: undefined: U1 U2" "undefined names"
    run bash "$R" nope.tpl
    expect_eq "$rc" 2 "unreadable"
    run bash "$R"
    expect_eq "$rc" 2 "usage"
    run bash "$R" -e nope.env t2
    expect_eq "$rc" 2 "unreadable env file"
    python3 -I -c 'print("\n".join("row %d {{USER_NAME}} {{A}} \\{{x}} {{MISSING:-m}}" % i for i in range(20000)))' > big.tpl
    run bash "$R" big.tpl
    expect_eq "$(wc -l <<<"$out")" 20000 "big template"
    expect_eq "$(tail -n 1 <<<"$out")" 'row 19999 Ada & Bob/\1 1 {{x}} m' "big template content"
'''))

# --------------------------------------------------------------------------------------------- 9 release switch
TASKS.append(_t("release-switch", "multi-bug", "release.sh", r"""
    # release.sh: atomic releases with a `current` symlink

    `release.sh` deploys a static site the Capistrano way, but deploys are not atomic, `current` sometimes becomes a
    link INSIDE the previous release, rollback picks the wrong release and prune can delete the live site. Layout:
    `DIR/releases/ID/` holds one release and `DIR/current` is a symlink whose target is exactly `releases/ID`
    (relative). Required commands:

    - `release.sh deploy DIR SRC`: ID is the UTC time `YYYYmmddTHHMMSSZ` (from `$RELEASE_NOW` if set, which must have
      that form, else the clock); if that ID exists, use `ID-02`, `ID-03`, ... Copy the contents of directory SRC
      (all files, permissions kept, names with spaces) into a hidden temporary directory under `DIR/releases/`, rename
      it to `releases/ID` only when complete, then switch `current` atomically (create a new symlink under a temporary
      name and rename it over `current`; `current` must never be missing or be a directory). Print ID.
    - `release.sh rollback DIR`: point `current` at the newest release older than the current one (IDs compare as
      strings) and print its ID; if there is none, report `release.sh: nothing to roll back to` on stderr and return
      status 1.
    - `release.sh list DIR`: every release ID in ascending order, the current one prefixed by `* `, the others by two
      spaces. Hidden directories (interrupted deploys) are not releases.
    - `release.sh prune DIR KEEP`: delete the oldest releases until at most KEEP (a positive integer) remain, but
      never the current release or any newer one; print `removed ID` for each. Also delete interrupted temporary
      directories.
    - A missing or invalid argument, a SRC that is not a directory, or a malformed `$RELEASE_NOW` is a usage error:
      exit status 2.
""", r"""
    #!/bin/bash
    # release.sh: deploy releases (see SPEC.md)
    cmd=$1; dir=$2
    case $cmd in
      deploy) id=$(date +%Y%m%d%H%M%S); mkdir -p $dir/releases/$id; cp -r $3/* $dir/releases/$id
              ln -sf $dir/releases/$id $dir/current; echo $id ;;
      rollback) prev=$(ls $dir/releases | tail -2 | head -1); ln -sf $dir/releases/$prev $dir/current; echo $prev ;;
      list) ls $dir/releases ;;
      prune) ls $dir/releases | head -n -$3 | while read r; do rm -rf $dir/releases/$r; echo "removed $r"; done ;;
    esac
""", r"""
    #!/usr/bin/env bash
    # release.sh: atomic releases with a `current` symlink (see SPEC.md)
    set -euo pipefail
    export LC_ALL=C
    usage() { echo "usage: release.sh deploy DIR SRC | rollback DIR | list DIR | prune DIR KEEP" >&2; exit 2; }
    ids() {
      [[ -d $1/releases ]] || return 0
      find "$1/releases" -mindepth 1 -maxdepth 1 -type d ! -name '.*' -printf '%f\n' | sort
    }
    cur() {
      local t
      t=$(readlink -- "$1/current" 2>/dev/null) || return 0
      printf '%s\n' "${t#releases/}"
    }
    switch() {
      local tmp="$1/.current.$$"
      rm -f -- "$tmp"
      ln -s -- "releases/$2" "$tmp"
      mv -T -- "$tmp" "$1/current"
    }
    (( $# >= 2 )) || usage
    cmd=$1 dir=$2
    case $cmd in
      deploy)
        (( $# == 3 )) || usage
        src=$3
        [[ -d $src ]] || { echo "release.sh: $src: not a directory" >&2; exit 2; }
        base=${RELEASE_NOW:-$(date -u +%Y%m%dT%H%M%SZ)}
        [[ $base =~ ^[0-9]{8}T[0-9]{6}Z$ ]] || usage
        mkdir -p -- "$dir/releases"
        id=$base n=1
        while [[ -e $dir/releases/$id ]]; do n=$((n + 1)); printf -v id '%s-%02d' "$base" "$n"; done
        tmp="$dir/releases/.tmp-$id"
        rm -rf -- "$tmp"
        cp -a -- "$src/." "$tmp"
        mv -T -- "$tmp" "$dir/releases/$id"
        switch "$dir" "$id"
        echo "$id"
        ;;
      rollback)
        (( $# == 2 )) || usage
        c=$(cur "$dir")
        prev=
        if [[ -n $c ]]; then prev=$(ids "$dir" | awk -v c="$c" '$0 < c' | tail -n 1); fi
        [[ -n $prev ]] || { echo "release.sh: nothing to roll back to" >&2; exit 1; }
        switch "$dir" "$prev"
        echo "$prev"
        ;;
      list)
        (( $# == 2 )) || usage
        c=$(cur "$dir")
        ids "$dir" | while IFS= read -r id; do
          if [[ $id == "$c" ]]; then echo "* $id"; else echo "  $id"; fi
        done
        ;;
      prune)
        (( $# == 3 )) || usage
        [[ $3 =~ ^[1-9][0-9]*$ ]] || usage
        keep=$3 c=$(cur "$dir")
        if [[ -d $dir/releases ]]; then
          find "$dir/releases" -mindepth 1 -maxdepth 1 -name '.tmp-*' -exec rm -rf -- {} +
        fi
        mapfile -t all < <(ids "$dir")
        excess=$(( ${#all[@]} - keep ))
        for id in "${all[@]}"; do
          (( excess > 0 )) || break
          [[ -z $c || $id < $c ]] || break
          rm -rf -- "$dir/releases/$id"
          echo "removed $id"
          excess=$((excess - 1))
        done
        ;;
      *) usage ;;
    esac
""", r"""
    #!/usr/bin/env bash
    set -eu
    d=$(mktemp -d); mkdir "$d/src"; echo hi > "$d/src/index.html"
    id=$(RELEASE_NOW=20260101T000000Z bash "$(dirname "$0")/../release.sh" deploy "$d/app" "$d/src")
    [ "$(cat "$d/app/current/index.html")" = hi ] && [ "$id" = 20260101T000000Z ] && echo OK
""", r"""
    R="$S/release.sh"
    newdir; cd "$T"; D="$T/my app"
    mkdir -p src/sub; echo v1 > 'src/index page.html'; chmod 640 'src/index page.html'; echo s > src/sub/x; echo h > src/.hidden
    run env RELEASE_NOW=20260101T000000Z bash "$R" deploy "$D" src
    expect_eq "$rc:$out" "0:20260101T000000Z" "first deploy"
    expect_eq "$(readlink "$D/current")" "releases/20260101T000000Z" "relative target"
    expect_eq "$(cat "$D/current/index page.html")" v1 "content"
    expect_eq "$(stat -c %a "$D/current/index page.html")" 640 "mode kept"
    expect_eq "$(cat "$D/current/sub/x" "$D/current/.hidden" | tr '\n' ' ')" "s h " "subdirs and dotfiles copied"
    echo v2 > 'src/index page.html'
    run env RELEASE_NOW=20260101T000000Z bash "$R" deploy "$D" src
    expect_eq "$out" "20260101T000000Z-02" "same-second deploy gets a suffix"
    run env RELEASE_NOW=20260101T000000Z bash "$R" deploy "$D" src
    expect_eq "$out" "20260101T000000Z-03" "third same-second deploy"
    echo v4 > 'src/index page.html'
    run env RELEASE_NOW=20260102T120000Z bash "$R" deploy "$D" src
    expect_eq "$(cat "$D/current/index page.html")" v4 "switched"
    expect_eq "$(find "$D" -type l | wc -l)" 1 "exactly one symlink (no link inside a release)"
    [[ -L $D/current ]] && expect_eq ok ok "current is a symlink" || fail "current is not a symlink"
    expect_eq "$(ls -A "$D" | tr '\n' ' ')" "current releases " "no temporary names left"
    run bash "$R" list "$D"
    expect_eq "$out" "  20260101T000000Z
      20260101T000000Z-02
      20260101T000000Z-03
    * 20260102T120000Z" "list"
    run bash "$R" rollback "$D"
    expect_eq "$rc:$out" "0:20260101T000000Z-03" "rollback 1"
    run bash "$R" rollback "$D"; run bash "$R" rollback "$D"
    expect_eq "$out" "20260101T000000Z" "rollback 3"
    expect_eq "$(cat "$D/current/index page.html")" v1 "rolled back content"
    run bash "$R" rollback "$D"
    expect_eq "$rc" 1 "nothing older"; expect_eq "$err" "release.sh: nothing to roll back to" "nothing older msg"
    expect_eq "$(readlink "$D/current")" "releases/20260101T000000Z" "failed rollback keeps current"
    run bash "$R" prune "$D" 1
    expect_eq "$rc:$out" "0:" "prune never removes current or newer"
    expect_eq "$(ls "$D/releases" | wc -l)" 4 "all kept"
    run env RELEASE_NOW=20260103T000000Z bash "$R" deploy "$D" src
    mkdir "$D/releases/.tmp-20260104T000000Z"; echo junk > "$D/releases/.tmp-20260104T000000Z/f"
    run bash "$R" list "$D"
    expect_eq "$(grep -c tmp <<<"$out")" 0 "interrupted deploy is not a release"
    run bash "$R" prune "$D" 2
    expect_eq "$out" "removed 20260101T000000Z
    removed 20260101T000000Z-02
    removed 20260101T000000Z-03" "prune oldest"
    expect_eq "$(ls -A "$D/releases" | tr '\n' ' ')" "20260102T120000Z 20260103T000000Z " "prune result and temp cleanup"
    expect_eq "$(cat "$D/current/index page.html")" v4 "live site intact"
    run bash "$R" deploy "$D" src
    [[ $out =~ ^[0-9]{8}T[0-9]{6}Z$ ]] && expect_eq ok ok "clock id format" || fail "bad clock id [$out]"
    ( for i in $(seq 3000); do [[ -L $D/current && -d $D/current/ ]] || echo miss; done ) > miss.txt &
    watcher=$!
    for i in $(seq 10 29); do RELEASE_NOW=20270101T0000${i}Z bash "$R" deploy "$D" src >/dev/null; done
    wait $watcher
    expect_eq "$(wc -l < miss.txt)" 0 "current never missing during deploys"
    for args in "" "deploy" "deploy $D" "deploy $D nope" "prune $D 0" "prune $D x" "frob $D"; do
      run bash "$R" $args
      expect_eq "$rc" 2 "usage [$args]"
    done
    run env RELEASE_NOW=2026-01-01 bash "$R" deploy "$D" src
    expect_eq "$rc" 2 "bad RELEASE_NOW"
"""))
