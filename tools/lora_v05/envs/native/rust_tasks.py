"""Rust ranged-read-fix tasks: a long src/lib.rs with one buggy function; fix it without rewriting the file.

The file is long on purpose (helpers + docs) so reading it in ranges pays off. The hidden test compiles
`src/lib.rs` as a module and runs extra #[test]s.
"""

from __future__ import annotations

# Shared, correct helpers that pad lib.rs so the bug sits in the middle of a ~200-line file.
_PAD_TOP = '''//! Small utility crate used by the reporting service.
//!
//! Every public function here is pure and allocation-light. The functions are grouped by topic;
//! see the per-function docs for edge cases.

/// Clamp `v` into `[lo, hi]`.
pub fn clamp_i64(v: i64, lo: i64, hi: i64) -> i64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Greatest common divisor (non-negative), gcd(0, 0) == 0.
pub fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// True if `s` reads the same forwards and backwards (byte-wise).
pub fn is_palindrome(s: &str) -> bool {
    let b = s.as_bytes();
    let (mut i, mut j) = (0usize, b.len());
    while i + 1 < j {
        if b[i] != b[j - 1] {
            return false;
        }
        i += 1;
        j -= 1;
    }
    true
}

/// Count ASCII vowels (a, e, i, o, u; case-insensitive).
pub fn count_vowels(s: &str) -> usize {
    s.chars().filter(|c| "aeiouAEIOU".contains(*c)).count()
}

/// Sum of the decimal digits of `n` (sign ignored).
pub fn digit_sum(n: i64) -> u32 {
    n.unsigned_abs().to_string().bytes().map(|b| (b - b'0') as u32).sum()
}
'''

_PAD_BOTTOM = '''
/// Collapse runs of whitespace into single spaces and trim the ends.
pub fn squash_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Population count over a slice of bytes.
pub fn popcount(bytes: &[u8]) -> u32 {
    bytes.iter().map(|b| b.count_ones()).sum()
}

/// Return the `n`-th Fibonacci number (fib(0) == 0), saturating at u64::MAX.
pub fn fib(n: u32) -> u64 {
    let (mut a, mut b) = (0u64, 1u64);
    for _ in 0..n {
        let t = a.saturating_add(b);
        a = b;
        b = t;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers() {
        assert_eq!(clamp_i64(5, 0, 3), 3);
        assert_eq!(gcd(12, -18), 6);
        assert!(is_palindrome("abba"));
        assert_eq!(count_vowels("Rust"), 1);
        assert_eq!(digit_sum(-123), 6);
        assert_eq!(squash_ws("  a  b "), "a b");
        assert_eq!(popcount(&[0xff, 1]), 9);
        assert_eq!(fib(10), 55);
    }

    #[test]
    fn target_smoke() {
        __SMOKE__
    }
}
'''

TASKS: list[dict] = [
    {
        "slug": "binary-search",
        "fn": "lower_bound",
        "report": "`lower_bound(&[1, 3, 5], 6)` panics with an index out of bounds instead of returning 3.",
        "buggy": "/// First index `i` with `xs[i] >= target` (xs sorted ascending); `xs.len()` if none.\n"
                 "pub fn lower_bound(xs: &[i32], target: i32) -> usize {\n    let (mut lo, mut hi) = (0usize, xs.len() - 1);\n"
                 "    while lo < hi {\n        let mid = (lo + hi) / 2;\n        if xs[mid] < target {\n            lo = mid + 1;\n"
                 "        } else {\n            hi = mid;\n        }\n    }\n    lo\n}\n",
        "fixed": "/// First index `i` with `xs[i] >= target` (xs sorted ascending); `xs.len()` if none.\n"
                 "pub fn lower_bound(xs: &[i32], target: i32) -> usize {\n    let (mut lo, mut hi) = (0usize, xs.len());\n"
                 "    while lo < hi {\n        let mid = (lo + hi) / 2;\n        if xs[mid] < target {\n            lo = mid + 1;\n"
                 "        } else {\n            hi = mid;\n        }\n    }\n    lo\n}\n",
        "smoke": "assert_eq!(lower_bound(&[1, 3, 5], 3), 1);",
        "hidden": "assert_eq!(lower_bound(&[1, 3, 5], 6), 3);\nassert_eq!(lower_bound(&[], 1), 0);\n"
                  "assert_eq!(lower_bound(&[2, 2, 2], 2), 0);\nassert_eq!(lower_bound(&[1, 3, 5], 0), 0);\nassert_eq!(lower_bound(&[1, 3, 5], 4), 2);",
    },
    {
        "slug": "word-wrap",
        "fn": "wrap",
        "report": "`wrap(\"aa bb cc\", 5)` returns `[\"aa\", \"bb\", \"cc\"]` but `\"aa bb\"` fits in 5 columns.",
        "buggy": "/// Greedy word wrap: pack words into lines of at most `width` chars (a longer word gets its own line).\n"
                 "pub fn wrap(text: &str, width: usize) -> Vec<String> {\n    let mut lines: Vec<String> = Vec::new();\n    let mut cur = String::new();\n"
                 "    for w in text.split_whitespace() {\n        if !cur.is_empty() && cur.len() + 1 + w.len() >= width {\n"
                 "            lines.push(std::mem::take(&mut cur));\n        }\n        if !cur.is_empty() {\n            cur.push(' ');\n        }\n"
                 "        cur.push_str(w);\n    }\n    if !cur.is_empty() {\n        lines.push(cur);\n    }\n    lines\n}\n",
        "fixed": "/// Greedy word wrap: pack words into lines of at most `width` chars (a longer word gets its own line).\n"
                 "pub fn wrap(text: &str, width: usize) -> Vec<String> {\n    let mut lines: Vec<String> = Vec::new();\n    let mut cur = String::new();\n"
                 "    for w in text.split_whitespace() {\n        if !cur.is_empty() && cur.len() + 1 + w.len() > width {\n"
                 "            lines.push(std::mem::take(&mut cur));\n        }\n        if !cur.is_empty() {\n            cur.push(' ');\n        }\n"
                 "        cur.push_str(w);\n    }\n    if !cur.is_empty() {\n        lines.push(cur);\n    }\n    lines\n}\n",
        "smoke": "assert_eq!(wrap(\"a b\", 10), vec![\"a b\".to_string()]);",
        "hidden": "assert_eq!(wrap(\"aa bb cc\", 5), vec![\"aa bb\", \"cc\"]);\nassert!(wrap(\"\", 4).is_empty());\n"
                  "assert_eq!(wrap(\"longword x\", 3), vec![\"longword\", \"x\"]);\nassert_eq!(wrap(\"a b c d\", 3), vec![\"a b\", \"c d\"]);",
    },
    {
        "slug": "moving-average",
        "fn": "moving_average",
        "report": "`moving_average(&[1.0, 2.0, 3.0, 4.0], 2)` returns 2 values; it should return 3 (one per full window).",
        "buggy": "/// Simple moving average over each full window of size `k` (k >= 1). Empty if k > len.\n"
                 "pub fn moving_average(xs: &[f64], k: usize) -> Vec<f64> {\n    let mut out = Vec::new();\n    if k > xs.len() {\n        return out;\n    }\n"
                 "    let mut sum: f64 = xs[..k].iter().sum();\n    out.push(sum / k as f64);\n    for i in k..xs.len() - 1 {\n"
                 "        sum += xs[i] - xs[i - k];\n        out.push(sum / k as f64);\n    }\n    out\n}\n",
        "fixed": "/// Simple moving average over each full window of size `k` (k >= 1). Empty if k > len.\n"
                 "pub fn moving_average(xs: &[f64], k: usize) -> Vec<f64> {\n    let mut out = Vec::new();\n    if k > xs.len() {\n        return out;\n    }\n"
                 "    let mut sum: f64 = xs[..k].iter().sum();\n    out.push(sum / k as f64);\n    for i in k..xs.len() {\n"
                 "        sum += xs[i] - xs[i - k];\n        out.push(sum / k as f64);\n    }\n    out\n}\n",
        "smoke": "assert_eq!(moving_average(&[2.0, 4.0], 2), vec![3.0]);",
        "hidden": "assert_eq!(moving_average(&[1.0, 2.0, 3.0, 4.0], 2), vec![1.5, 2.5, 3.5]);\n"
                  "assert!(moving_average(&[1.0], 2).is_empty());\nassert_eq!(moving_average(&[5.0, 7.0], 1), vec![5.0, 7.0]);",
    },
    {
        "slug": "parse-kv",
        "fn": "parse_kv",
        "report": "`parse_kv(\"url=a=b\")` drops the pair; values may contain '=' (split only at the first one).",
        "buggy": "/// Parse `k=v;k2=v2` into pairs. Whitespace around keys/values is trimmed; empty segments are skipped;\n"
                 "/// segments without '=' are skipped.\npub fn parse_kv(s: &str) -> Vec<(String, String)> {\n    let mut out = Vec::new();\n"
                 "    for seg in s.split(';') {\n        let parts: Vec<&str> = seg.split('=').collect();\n        if parts.len() != 2 {\n            continue;\n        }\n"
                 "        out.push((parts[0].trim().to_string(), parts[1].trim().to_string()));\n    }\n    out\n}\n",
        "fixed": "/// Parse `k=v;k2=v2` into pairs. Whitespace around keys/values is trimmed; empty segments are skipped;\n"
                 "/// segments without '=' are skipped.\npub fn parse_kv(s: &str) -> Vec<(String, String)> {\n    let mut out = Vec::new();\n"
                 "    for seg in s.split(';') {\n        let Some((k, v)) = seg.split_once('=') else {\n            continue;\n        };\n"
                 "        out.push((k.trim().to_string(), v.trim().to_string()));\n    }\n    out\n}\n",
        "smoke": "assert_eq!(parse_kv(\"a=1\"), vec![(\"a\".to_string(), \"1\".to_string())]);",
        "hidden": "assert_eq!(parse_kv(\"url=a=b\"), vec![(\"url\".to_string(), \"a=b\".to_string())]);\n"
                  "assert_eq!(parse_kv(\" x = 1 ;; y=2;bad\").len(), 2);\nassert!(parse_kv(\"\").is_empty());",
    },
    {
        "slug": "histogram",
        "fn": "histogram",
        "report": "`histogram(&[10], 0, 10, 5)` panics; the maximum value `hi` must land in the last bucket.",
        "buggy": "/// Count values of `xs` into `n` equal buckets over `[lo, hi]` (inclusive). Values outside are ignored.\n"
                 "pub fn histogram(xs: &[i64], lo: i64, hi: i64, n: usize) -> Vec<usize> {\n    let mut b = vec![0usize; n];\n    let span = (hi - lo) as f64;\n"
                 "    for &x in xs {\n        if x < lo || x > hi {\n            continue;\n        }\n        let i = ((x - lo) as f64 / span * n as f64) as usize;\n"
                 "        b[i] += 1;\n    }\n    b\n}\n",
        "fixed": "/// Count values of `xs` into `n` equal buckets over `[lo, hi]` (inclusive). Values outside are ignored.\n"
                 "pub fn histogram(xs: &[i64], lo: i64, hi: i64, n: usize) -> Vec<usize> {\n    let mut b = vec![0usize; n];\n    let span = (hi - lo) as f64;\n"
                 "    for &x in xs {\n        if x < lo || x > hi {\n            continue;\n        }\n        let i = ((x - lo) as f64 / span * n as f64) as usize;\n"
                 "        b[i.min(n - 1)] += 1;\n    }\n    b\n}\n",
        "smoke": "assert_eq!(histogram(&[0, 1], 0, 10, 5), vec![2, 0, 0, 0, 0]);",
        "hidden": "assert_eq!(histogram(&[10], 0, 10, 5), vec![0, 0, 0, 0, 1]);\n"
                  "assert_eq!(histogram(&[-1, 11, 5], 0, 10, 2), vec![0, 1]);\nassert_eq!(histogram(&[0, 4, 5, 9, 10], 0, 10, 2), vec![2, 3]);",
    },
    {
        "slug": "dedup-sorted",
        "fn": "dedup_keep_order",
        "report": "`dedup_keep_order(&[3, 1, 3, 2, 1])` returns `[1, 2, 3]`; it must keep first-occurrence order: `[3, 1, 2]`.",
        "buggy": "/// Remove duplicates, keeping the first occurrence of each value in its original position.\n"
                 "pub fn dedup_keep_order(xs: &[i32]) -> Vec<i32> {\n    let mut v = xs.to_vec();\n    v.sort();\n    v.dedup();\n    v\n}\n",
        "fixed": "/// Remove duplicates, keeping the first occurrence of each value in its original position.\n"
                 "pub fn dedup_keep_order(xs: &[i32]) -> Vec<i32> {\n    let mut seen = std::collections::HashSet::new();\n"
                 "    xs.iter().copied().filter(|x| seen.insert(*x)).collect()\n}\n",
        "smoke": "assert_eq!(dedup_keep_order(&[1, 1, 2]), vec![1, 2]);",
        "hidden": "assert_eq!(dedup_keep_order(&[3, 1, 3, 2, 1]), vec![3, 1, 2]);\nassert!(dedup_keep_order(&[]).is_empty());\n"
                  "assert_eq!(dedup_keep_order(&[5, 4, 5, 4]), vec![5, 4]);",
    },
    {
        "slug": "utf8-truncate",
        "fn": "truncate_chars",
        "report": "`truncate_chars(\"héllo\", 2)` panics (byte index inside a char). Truncation is by characters, not bytes.",
        "buggy": "/// Keep at most `n` characters; append \"...\" when something was cut.\n"
                 "pub fn truncate_chars(s: &str, n: usize) -> String {\n    if s.len() <= n {\n        return s.to_string();\n    }\n"
                 "    format!(\"{}...\", &s[..n])\n}\n",
        "fixed": "/// Keep at most `n` characters; append \"...\" when something was cut.\n"
                 "pub fn truncate_chars(s: &str, n: usize) -> String {\n    if s.chars().count() <= n {\n        return s.to_string();\n    }\n"
                 "    format!(\"{}...\", s.chars().take(n).collect::<String>())\n}\n",
        "smoke": "assert_eq!(truncate_chars(\"hello\", 2), \"he...\");",
        "hidden": "assert_eq!(truncate_chars(\"héllo\", 2), \"hé...\");\nassert_eq!(truncate_chars(\"héé\", 3), \"héé\");\n"
                  "assert_eq!(truncate_chars(\"\", 0), \"\");\nassert_eq!(truncate_chars(\"日本語テキスト\", 3), \"日本語...\");",
    },
    {
        "slug": "rotate",
        "fn": "rotate_left",
        "report": "`rotate_left(&[1, 2, 3], 4)` panics; `k` may exceed the length (and the slice may be empty).",
        "buggy": "/// Rotate left by `k` positions.\npub fn rotate_left(xs: &[i32], k: usize) -> Vec<i32> {\n"
                 "    let mut v = xs[k..].to_vec();\n    v.extend_from_slice(&xs[..k]);\n    v\n}\n",
        "fixed": "/// Rotate left by `k` positions.\npub fn rotate_left(xs: &[i32], k: usize) -> Vec<i32> {\n    if xs.is_empty() {\n        return Vec::new();\n    }\n"
                 "    let k = k % xs.len();\n    let mut v = xs[k..].to_vec();\n    v.extend_from_slice(&xs[..k]);\n    v\n}\n",
        "smoke": "assert_eq!(rotate_left(&[1, 2, 3], 1), vec![2, 3, 1]);",
        "hidden": "assert_eq!(rotate_left(&[1, 2, 3], 4), vec![2, 3, 1]);\nassert!(rotate_left(&[], 3).is_empty());\n"
                  "assert_eq!(rotate_left(&[1, 2], 2), vec![1, 2]);",
    },
    {
        "slug": "median",
        "fn": "median",
        "report": "`median(&[4.0, 1.0, 3.0, 2.0])` returns 3.0; for even lengths the median is the mean of the middle two of the sorted values (2.5).",
        "buggy": "/// Median of the values (None for an empty slice). Input order is arbitrary.\n"
                 "pub fn median(xs: &[f64]) -> Option<f64> {\n    if xs.is_empty() {\n        return None;\n    }\n    let mut v = xs.to_vec();\n"
                 "    v.sort_by(|a, b| a.partial_cmp(b).unwrap());\n    Some(v[v.len() / 2])\n}\n",
        "fixed": "/// Median of the values (None for an empty slice). Input order is arbitrary.\n"
                 "pub fn median(xs: &[f64]) -> Option<f64> {\n    if xs.is_empty() {\n        return None;\n    }\n    let mut v = xs.to_vec();\n"
                 "    v.sort_by(|a, b| a.partial_cmp(b).unwrap());\n    let m = v.len() / 2;\n"
                 "    Some(if v.len() % 2 == 0 { (v[m - 1] + v[m]) / 2.0 } else { v[m] })\n}\n",
        "smoke": "assert_eq!(median(&[3.0, 1.0, 2.0]), Some(2.0));",
        "hidden": "assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));\nassert_eq!(median(&[]), None);\nassert_eq!(median(&[7.0]), Some(7.0));",
    },
    {
        "slug": "checked-mean",
        "fn": "mean_i32",
        "report": "`mean_i32(&[i32::MAX, i32::MAX])` overflows (panics in debug builds); accumulate in i64.",
        "buggy": "/// Integer mean rounded toward zero; None for an empty slice.\n"
                 "pub fn mean_i32(xs: &[i32]) -> Option<i32> {\n    if xs.is_empty() {\n        return None;\n    }\n"
                 "    let s: i32 = xs.iter().sum();\n    Some(s / xs.len() as i32)\n}\n",
        "fixed": "/// Integer mean rounded toward zero; None for an empty slice.\n"
                 "pub fn mean_i32(xs: &[i32]) -> Option<i32> {\n    if xs.is_empty() {\n        return None;\n    }\n"
                 "    let s: i64 = xs.iter().map(|&x| x as i64).sum();\n    Some((s / xs.len() as i64) as i32)\n}\n",
        "smoke": "assert_eq!(mean_i32(&[1, 2, 3]), Some(2));",
        "hidden": "assert_eq!(mean_i32(&[i32::MAX, i32::MAX]), Some(i32::MAX));\nassert_eq!(mean_i32(&[i32::MIN, i32::MIN]), Some(i32::MIN));\n"
                  "assert_eq!(mean_i32(&[]), None);\nassert_eq!(mean_i32(&[-3, 2]), Some(0));",
    },
]


def _lib(task: dict, body_key: str) -> str:
    return _PAD_TOP + "\n" + task[body_key] + _PAD_BOTTOM.replace("__SMOKE__", task["smoke"])


def build(task: dict) -> dict:
    lib_before = _lib(task, "buggy")
    start = lib_before.count("\n", 0, lib_before.index(f"pub fn {task['fn']}")) + 1
    spec = (f"# Bug report\n\n{task['report']}\n\nThe bug is in `pub fn {task['fn']}` in `src/lib.rs` (around line {start}). "
            "The file is long: read only the range you need and make a minimal fix; do not rewrite other functions.\n\n"
            "Smoke check: `rustc --edition 2021 --test src/lib.rs -o /tmp/t && /tmp/t`. Hidden tests cover the reported case.\n")
    hidden = ("#![allow(dead_code)]\n#[path = \"/workspace/src/lib.rs\"]\nmod lib;\nuse lib::*;\n\n#[test]\nfn hidden() {\n    "
              + task["hidden"].replace("\n", "\n    ") + "\n}\n")
    return {
        "workspace": {"SPEC.md": spec, "src/lib.rs": lib_before},
        "hidden": {"hidden.rs": hidden},
        "reference": {"src/lib.rs": _lib(task, "fixed")},
        "verify": "cd /workspace && T=$(mktemp -d) && rustc --edition 2021 --test \"$VDIR/hidden.rs\" -o \"$T/h\" 2>&1 | tail -20 "
                  "&& timeout 10 \"$T/h\" -q && rustc --edition 2021 --test src/lib.rs -o \"$T/s\" && timeout 10 \"$T/s\" -q",
    }
