"""Go algo-refactor tasks: replace a correct-but-quadratic (or worse) implementation with an efficient one
behind the same signature (10 variants). Hidden tests check correctness and a large input under a time limit."""

from __future__ import annotations

TASKS: list[dict] = [
    {
        "slug": "two-sum",
        "sig": "func TwoSum(xs []int, target int) (int, int, bool)",
        "goal": "return indices i < j with xs[i]+xs[j] == target (the pair with the smallest j, then smallest i), in O(n)",
        "slow": "func TwoSum(xs []int, target int) (int, int, bool) {\n\tfor j := 0; j < len(xs); j++ {\n\t\tfor i := 0; i < j; i++ {\n"
                "\t\t\tif xs[i]+xs[j] == target {\n\t\t\t\treturn i, j, true\n\t\t\t}\n\t\t}\n\t}\n\treturn 0, 0, false\n}\n",
        "fast": "func TwoSum(xs []int, target int) (int, int, bool) {\n\tseen := make(map[int]int, len(xs))\n\tfor j, x := range xs {\n"
                "\t\tif i, ok := seen[target-x]; ok {\n\t\t\treturn i, j, true\n\t\t}\n\t\tif _, ok := seen[x]; !ok {\n\t\t\tseen[x] = j\n\t\t}\n\t}\n\treturn 0, 0, false\n}\n",
        "test": "\ti, j, ok := TwoSum([]int{3, 2, 4}, 6)\n\tif !ok || i != 1 || j != 2 {\n\t\tt.Fatal(i, j, ok)\n\t}\n"
                "\tif _, _, ok := TwoSum([]int{1}, 2); ok {\n\t\tt.Fatal(\"single\")\n\t}\n"
                "\ti, j, ok = TwoSum([]int{5, 5, 5}, 10)\n\tif !ok || i != 0 || j != 1 {\n\t\tt.Fatal(i, j)\n\t}\n",
        "big": "\tn := 200000\n\txs := make([]int, n)\n\tfor k := range xs {\n\t\txs[k] = 2 * k\n\t}\n"
               "\ti, j, ok := TwoSum(xs, 4*n-5)\n\tif ok {\n\t\tt.Fatal(i, j)\n\t}\n",
    },
    {
        "slug": "count-inversions",
        "sig": "func Inversions(xs []int) int64",
        "goal": "count pairs i < j with xs[i] > xs[j] in O(n log n) without modifying the input slice",
        "slow": "func Inversions(xs []int) int64 {\n\tvar c int64\n\tfor i := range xs {\n\t\tfor j := i + 1; j < len(xs); j++ {\n"
                "\t\t\tif xs[i] > xs[j] {\n\t\t\t\tc++\n\t\t\t}\n\t\t}\n\t}\n\treturn c\n}\n",
        "fast": "func Inversions(xs []int) int64 {\n\ta := append([]int(nil), xs...)\n\ttmp := make([]int, len(a))\n\tvar rec func(lo, hi int) int64\n"
                "\trec = func(lo, hi int) int64 {\n\t\tif hi-lo < 2 {\n\t\t\treturn 0\n\t\t}\n\t\tm := (lo + hi) / 2\n\t\tc := rec(lo, m) + rec(m, hi)\n"
                "\t\ti, j, k := lo, m, lo\n\t\tfor i < m && j < hi {\n\t\t\tif a[i] <= a[j] {\n\t\t\t\ttmp[k] = a[i]\n\t\t\t\ti++\n\t\t\t} else {\n"
                "\t\t\t\ttmp[k] = a[j]\n\t\t\t\tc += int64(m - i)\n\t\t\t\tj++\n\t\t\t}\n\t\t\tk++\n\t\t}\n\t\tk += copy(tmp[k:], a[i:m])\n\t\tcopy(tmp[k:], a[j:hi])\n"
                "\t\tcopy(a[lo:hi], tmp[lo:hi])\n\t\treturn c\n\t}\n\treturn rec(0, len(a))\n}\n",
        "test": "\tin := []int{3, 1, 2}\n\tif Inversions(in) != 2 || in[0] != 3 {\n\t\tt.Fatal(\"small/mutated\")\n\t}\n"
                "\tif Inversions(nil) != 0 || Inversions([]int{1, 1}) != 0 {\n\t\tt.Fatal(\"edge\")\n\t}\n",
        "big": "\tn := 200000\n\txs := make([]int, n)\n\tfor k := range xs {\n\t\txs[k] = n - k\n\t}\n"
               "\tif got := Inversions(xs); got != int64(n)*int64(n-1)/2 {\n\t\tt.Fatal(got)\n\t}\n",
    },
    {
        "slug": "longest-unique",
        "sig": "func LongestUnique(s string) int",
        "goal": "return the length of the longest substring of bytes with no repeated byte, in O(n)",
        "slow": "func LongestUnique(s string) int {\n\tbest := 0\n\tfor i := 0; i < len(s); i++ {\n\t\tfor j := i; j < len(s); j++ {\n"
                "\t\t\tseen := map[byte]bool{}\n\t\t\tok := true\n\t\t\tfor k := i; k <= j; k++ {\n\t\t\t\tif seen[s[k]] {\n\t\t\t\t\tok = false\n\t\t\t\t\tbreak\n\t\t\t\t}\n"
                "\t\t\t\tseen[s[k]] = true\n\t\t\t}\n\t\t\tif ok && j-i+1 > best {\n\t\t\t\tbest = j - i + 1\n\t\t\t}\n\t\t}\n\t}\n\treturn best\n}\n",
        "fast": "func LongestUnique(s string) int {\n\tvar last [256]int\n\tbest, start := 0, 0\n\tfor i := 0; i < len(s); i++ {\n"
                "\t\tif last[s[i]] > start {\n\t\t\tstart = last[s[i]]\n\t\t}\n\t\tlast[s[i]] = i + 1\n\t\tif i-start+1 > best {\n\t\t\tbest = i - start + 1\n\t\t}\n\t}\n\treturn best\n}\n",
        "test": "\tfor s, want := range map[string]int{\"abcabcbb\": 3, \"bbbb\": 1, \"\": 0, \"pwwkew\": 3, \"abba\": 2} {\n"
                "\t\tif got := LongestUnique(s); got != want {\n\t\t\tt.Fatal(s, got)\n\t\t}\n\t}\n",
        "big": "\tb := make([]byte, 300000)\n\tfor k := range b {\n\t\tb[k] = byte('a' + k%26)\n\t}\n\tif LongestUnique(string(b)) != 26 {\n\t\tt.Fatal(\"big\")\n\t}\n",
    },
    {
        "slug": "range-sum",
        "sig": "func RangeSums(xs []int, queries [][2]int) []int",
        "goal": "answer each query [l, r] (inclusive, 0-based) with the sum of xs[l..r], in O(n + q) using prefix sums",
        "slow": "func RangeSums(xs []int, queries [][2]int) []int {\n\tout := make([]int, len(queries))\n\tfor qi, q := range queries {\n"
                "\t\tfor k := q[0]; k <= q[1]; k++ {\n\t\t\tout[qi] += xs[k]\n\t\t}\n\t}\n\treturn out\n}\n",
        "fast": "func RangeSums(xs []int, queries [][2]int) []int {\n\tp := make([]int, len(xs)+1)\n\tfor i, x := range xs {\n\t\tp[i+1] = p[i] + x\n\t}\n"
                "\tout := make([]int, len(queries))\n\tfor qi, q := range queries {\n\t\tout[qi] = p[q[1]+1] - p[q[0]]\n\t}\n\treturn out\n}\n",
        "test": "\tgot := RangeSums([]int{1, -2, 3, 4}, [][2]int{{0, 3}, {1, 2}, {3, 3}})\n\tif len(got) != 3 || got[0] != 6 || got[1] != 1 || got[2] != 4 {\n\t\tt.Fatal(got)\n\t}\n",
        "big": "\tn := 200000\n\txs := make([]int, n)\n\tqs := make([][2]int, n)\n\tfor k := range xs {\n\t\txs[k] = 1\n\t\tqs[k] = [2]int{0, n - 1}\n\t}\n"
               "\tif r := RangeSums(xs, qs); r[n-1] != n {\n\t\tt.Fatal(r[n-1])\n\t}\n",
    },
    {
        "slug": "kth-smallest",
        "sig": "func KthSmallest(xs []int, k int) int",
        "goal": "return the k-th smallest value (1-based) in O(n log n) or better, without modifying xs; panic-free for 1 <= k <= len(xs)",
        "slow": "func KthSmallest(xs []int, k int) int {\n\tfor _, c := range xs {\n\t\tless, eq := 0, 0\n\t\tfor _, x := range xs {\n"
                "\t\t\tif x < c {\n\t\t\t\tless++\n\t\t\t} else if x == c {\n\t\t\t\teq++\n\t\t\t}\n\t\t}\n\t\tif less < k && k <= less+eq {\n\t\t\treturn c\n\t\t}\n\t}\n\treturn 0\n}\n",
        "fast": "func KthSmallest(xs []int, k int) int {\n\ta := append([]int(nil), xs...)\n\tsort.Ints(a)\n\treturn a[k-1]\n}\n",
        "imports": ["sort"],
        "test": "\txs := []int{5, 1, 4, 1}\n\tif KthSmallest(xs, 1) != 1 || KthSmallest(xs, 2) != 1 || KthSmallest(xs, 4) != 5 || xs[0] != 5 {\n\t\tt.Fatal(\"small\")\n\t}\n",
        "big": "\tn := 200000\n\txs := make([]int, n)\n\tfor k := range xs {\n\t\txs[k] = (k * 7919) % n\n\t}\n\tif KthSmallest(xs, n/2) != n/2-1 {\n\t\tt.Fatal(\"big\")\n\t}\n",
    },
    {
        "slug": "anagram-groups",
        "sig": "func AnagramGroups(words []string) int",
        "goal": "return the number of distinct anagram classes (words equal after sorting their bytes), in O(total length log)",
        "slow": "func isAnagram(a, b string) bool {\n\tif len(a) != len(b) {\n\t\treturn false\n\t}\n\tused := make([]bool, len(b))\n\tfor i := 0; i < len(a); i++ {\n"
                "\t\tfound := false\n\t\tfor j := 0; j < len(b); j++ {\n\t\t\tif !used[j] && a[i] == b[j] {\n\t\t\t\tused[j] = true\n\t\t\t\tfound = true\n\t\t\t\tbreak\n\t\t\t}\n\t\t}\n"
                "\t\tif !found {\n\t\t\treturn false\n\t\t}\n\t}\n\treturn true\n}\n\n"
                "func AnagramGroups(words []string) int {\n\tvar reps []string\n\tfor _, w := range words {\n\t\tnew := true\n\t\tfor _, r := range reps {\n"
                "\t\t\tif isAnagram(w, r) {\n\t\t\t\tnew = false\n\t\t\t\tbreak\n\t\t\t}\n\t\t}\n\t\tif new {\n\t\t\treps = append(reps, w)\n\t\t}\n\t}\n\treturn len(reps)\n}\n",
        "fast": "func AnagramGroups(words []string) int {\n\tseen := map[string]struct{}{}\n\tfor _, w := range words {\n\t\tb := []byte(w)\n"
                "\t\tsort.Slice(b, func(i, j int) bool { return b[i] < b[j] })\n\t\tseen[string(b)] = struct{}{}\n\t}\n\treturn len(seen)\n}\n",
        "imports": ["sort"],
        "test": "\tif AnagramGroups([]string{\"eat\", \"tea\", \"tan\", \"ate\", \"nat\", \"bat\"}) != 3 || AnagramGroups(nil) != 0 || AnagramGroups([]string{\"\", \"\"}) != 1 {\n\t\tt.Fatal(\"small\")\n\t}\n",
        "big": "\tws := make([]string, 50000)\n\tfor k := range ws {\n\t\tws[k] = fmt.Sprintf(\"w%06d\", k)\n\t}\n\tif AnagramGroups(ws) < 1000 {\n\t\tt.Fatal(\"big\")\n\t}\n",
        "test_imports": ["fmt"],
    },
    {
        "slug": "max-subarray",
        "sig": "func MaxSubarray(xs []int) int",
        "goal": "return the maximum sum of a non-empty contiguous subarray (len(xs) >= 1), in O(n)",
        "slow": "func MaxSubarray(xs []int) int {\n\tbest := xs[0]\n\tfor i := range xs {\n\t\tfor j := i; j < len(xs); j++ {\n\t\t\ts := 0\n"
                "\t\t\tfor k := i; k <= j; k++ {\n\t\t\t\ts += xs[k]\n\t\t\t}\n\t\t\tif s > best {\n\t\t\t\tbest = s\n\t\t\t}\n\t\t}\n\t}\n\treturn best\n}\n",
        "fast": "func MaxSubarray(xs []int) int {\n\tbest, cur := xs[0], xs[0]\n\tfor _, x := range xs[1:] {\n\t\tif cur < 0 {\n\t\t\tcur = x\n\t\t} else {\n"
                "\t\t\tcur += x\n\t\t}\n\t\tif cur > best {\n\t\t\tbest = cur\n\t\t}\n\t}\n\treturn best\n}\n",
        "test": "\tif MaxSubarray([]int{-2, 1, -3, 4, -1, 2, 1, -5, 4}) != 6 || MaxSubarray([]int{-3, -1, -2}) != -1 {\n\t\tt.Fatal(\"small\")\n\t}\n",
        "big": "\tn := 100000\n\txs := make([]int, n)\n\tfor k := range xs {\n\t\txs[k] = 1\n\t}\n\tif MaxSubarray(xs) != n {\n\t\tt.Fatal(\"big\")\n\t}\n",
    },
    {
        "slug": "dedupe-emails",
        "sig": "func UniqueEmails(emails []string) int",
        "goal": "count distinct addresses after normalising: lowercase everything, drop dots and any '+tag' in the local part. O(n)",
        "slow": "func norm(e string) string {\n\tat := strings.LastIndex(e, \"@\")\n\tlocal, dom := e[:at], e[at:]\n\tif p := strings.Index(local, \"+\"); p >= 0 {\n"
                "\t\tlocal = local[:p]\n\t}\n\treturn strings.ToLower(strings.ReplaceAll(local, \".\", \"\") + dom)\n}\n\n"
                "func UniqueEmails(emails []string) int {\n\tvar out []string\n\tfor _, e := range emails {\n\t\tn := norm(e)\n\t\tdup := false\n"
                "\t\tfor _, o := range out {\n\t\t\tif o == n {\n\t\t\t\tdup = true\n\t\t\t}\n\t\t}\n\t\tif !dup {\n\t\t\tout = append(out, n)\n\t\t}\n\t}\n\treturn len(out)\n}\n",
        "fast": "func norm(e string) string {\n\tat := strings.LastIndex(e, \"@\")\n\tlocal, dom := e[:at], e[at:]\n\tif p := strings.Index(local, \"+\"); p >= 0 {\n"
                "\t\tlocal = local[:p]\n\t}\n\treturn strings.ToLower(strings.ReplaceAll(local, \".\", \"\") + dom)\n}\n\n"
                "func UniqueEmails(emails []string) int {\n\tseen := make(map[string]struct{}, len(emails))\n\tfor _, e := range emails {\n"
                "\t\tseen[norm(e)] = struct{}{}\n\t}\n\treturn len(seen)\n}\n",
        "imports": ["strings"],
        "test": ("\tif UniqueEmails([]string{\"A.b+x@" "Example.com\", \"ab@" "example.com\", "
                 "\"ab@" "example.org\"}) != 2 {\n\t\tt.Fatal(\"small\")\n\t}\n"),
        "big": ("\tes := make([]string, 400000)\n\tfor k := range es {\n\t\t"
                "es[k] = fmt.Sprintf(\"u%d@" "example.net\", k)\n\t}\n\t"
                "if UniqueEmails(es) != 400000 {\n\t\tt.Fatal(\"big\")\n\t}\n"),
        "test_imports": ["fmt"],
    },
    {
        "slug": "sliding-max",
        "sig": "func SlidingMax(xs []int, k int) []int",
        "goal": "return the maximum of every window of size k (1 <= k <= len(xs)) in O(n) with a monotonic deque",
        "slow": "func SlidingMax(xs []int, k int) []int {\n\tvar out []int\n\tfor i := 0; i+k <= len(xs); i++ {\n\t\tm := xs[i]\n\t\tfor j := i; j < i+k; j++ {\n"
                "\t\t\tif xs[j] > m {\n\t\t\t\tm = xs[j]\n\t\t\t}\n\t\t}\n\t\tout = append(out, m)\n\t}\n\treturn out\n}\n",
        "fast": "func SlidingMax(xs []int, k int) []int {\n\tout := make([]int, 0, len(xs)-k+1)\n\tdq := make([]int, 0, len(xs))\n\tfor i, x := range xs {\n"
                "\t\tfor len(dq) > 0 && xs[dq[len(dq)-1]] <= x {\n\t\t\tdq = dq[:len(dq)-1]\n\t\t}\n\t\tdq = append(dq, i)\n\t\tif dq[0] <= i-k {\n\t\t\tdq = dq[1:]\n\t\t}\n"
                "\t\tif i >= k-1 {\n\t\t\tout = append(out, xs[dq[0]])\n\t\t}\n\t}\n\treturn out\n}\n",
        "test": "\tgot := SlidingMax([]int{1, 3, -1, -3, 5, 3, 6, 7}, 3)\n\twant := []int{3, 3, 5, 5, 6, 7}\n\tif len(got) != len(want) {\n\t\tt.Fatal(got)\n\t}\n"
                "\tfor i := range want {\n\t\tif got[i] != want[i] {\n\t\t\tt.Fatal(got)\n\t\t}\n\t}\n",
        "big": "\tn := 1000000\n\txs := make([]int, n)\n\tfor k := range xs {\n\t\txs[k] = n - k\n\t}\n\tr := SlidingMax(xs, n/2)\n\tif len(r) != n-n/2+1 || r[0] != n {\n\t\tt.Fatal(\"big\")\n\t}\n",
    },
    {
        "slug": "word-freq",
        "sig": "func TopWord(text string) (string, int)",
        "goal": "return the most frequent whitespace-separated word and its count (ties: lexicographically smallest), in O(n)",
        "slow": "func TopWord(text string) (string, int) {\n\tws := strings.Fields(text)\n\tbest, bc := \"\", 0\n\tfor _, w := range ws {\n\t\tc := 0\n"
                "\t\tfor _, v := range ws {\n\t\t\tif v == w {\n\t\t\t\tc++\n\t\t\t}\n\t\t}\n\t\tif c > bc || (c == bc && w < best) {\n\t\t\tbest, bc = w, c\n\t\t}\n\t}\n\treturn best, bc\n}\n",
        "fast": "func TopWord(text string) (string, int) {\n\tc := map[string]int{}\n\tfor _, w := range strings.Fields(text) {\n\t\tc[w]++\n\t}\n\tbest, bc := \"\", 0\n"
                "\tfor w, n := range c {\n\t\tif n > bc || (n == bc && w < best) {\n\t\t\tbest, bc = w, n\n\t\t}\n\t}\n\treturn best, bc\n}\n",
        "imports": ["strings"],
        "test": "\tif w, n := TopWord(\"b a b a c\"); w != \"a\" || n != 2 {\n\t\tt.Fatal(w, n)\n\t}\n\tif w, n := TopWord(\"\"); w != \"\" || n != 0 {\n\t\tt.Fatal(w, n)\n\t}\n",
        "big": "\tvar sb strings.Builder\n\tfor k := 0; k < 100000; k++ {\n\t\tfmt.Fprintf(&sb, \"w%d \", k%50000)\n\t}\n\tif _, n := TopWord(sb.String()); n != 2 {\n\t\tt.Fatal(n)\n\t}\n",
        "test_imports": ["fmt", "strings"],
    },
]


def _imports(names: list[str]) -> str:
    if not names:
        return ""
    return "import (\n" + "".join(f"\t\"{n}\"\n" for n in names) + ")\n\n"


def build(task: dict) -> dict:
    spec = (f"# Refactor\n\n`{task['sig']}` in `algo.go` is correct but too slow for production inputs "
            f"(about 2e5 elements). Keep the exact signature and behaviour, and {task['goal']}.\n\n"
            "Keep the code in `algo.go` (other files are ignored by grading). Smoke check: `go test ./...` (standard library only, no network). Hidden tests add large inputs with a 10 s limit.\n")
    smoke = "package algo\n\nimport \"testing\"\n\nfunc TestSmoke(t *testing.T) {\n" + task["test"] + "}\n"
    imports = ["testing", *task.get("test_imports", [])]
    if "fmt" not in imports:
        imports.append("fmt")
    hidden = ("package algo\n\n" + _imports(imports) + "func hiddenSmall(t *testing.T) {\n" + task["test"]
              + "}\n\nfunc hiddenBig(t *testing.T) {\n" + task["big"] + "}\n\n"
              "func TestHidden(t *testing.T) {\n\thiddenSmall(t)\n\thiddenBig(t)\n\tif !t.Failed() {\n\t\tfmt.Println(\"HIDDEN OK\")\n\t}\n}\n")
    return {
        "workspace": {"SPEC.md": spec, "go.mod": "module algo\n\ngo 1.22\n",
                      "algo.go": "package algo\n\n" + _imports(task.get("imports", [])) + task["slow"],
                      "algo_test.go": smoke},
        "hidden": {"hidden_test.go": hidden},
        "reference": {"algo.go": "package algo\n\n" + _imports(task.get("imports", [])) + task["fast"]},
        # Grade in a fresh module holding only go.mod and algo.go; local-directory mode prints the marker.
        "verify": "F=$(mktemp -d) && cp /workspace/go.mod /workspace/algo.go \"$F/\" && cp \"$VDIR/hidden_test.go\" \"$F/\" && cd \"$F\" && "
                  "GOFLAGS=-mod=mod GOPROXY=off GOCACHE=/tmp/gocache timeout 90 go test -count=1 -timeout 10s -v -run '^TestHidden$'",
    }
