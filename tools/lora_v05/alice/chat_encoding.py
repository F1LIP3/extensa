"""One chat encoding for v05 rollouts, trainers and Gate 0 (dev-only).

The trainers must see exactly the token sequence `extensa serve` saw while sampling:
  - the tokenizer and chat template come from `<model>/tokenizer-compat/` (standard tokenizer.json plus the
    shipped chat_template.jinja, loaded explicitly; the root tokenizer needs remote code and is not used),
  - assistant thinking lives only in `reasoning_content` (a `<think>` copy inside `content` would be
    rendered twice),
  - every encode passes the rollout's `tools` and `reasoning_effort` with `preserve_thinking=True`,
  - loss labels come from the template's `{% generation %}` mask, not from diffs between prefixes.

`gate0_token_check` re-renders the prompt of every assistant turn in real rollouts and compares its length
with the `prompt_tokens` the server reported for that request (recorded per turn as `turn_usage`).

    python3 alice/chat_encoding.py --model-dir /path/to/Qwen4-35B-A3B-NVFP4 --trajectories trajectories.jsonl -n 4
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.S)


def load_tokenizer(model_dir: str | Path) -> Any:
    from transformers import AutoTokenizer

    compat = Path(model_dir) / "tokenizer-compat"
    tmpl = compat / "chat_template.jinja"
    if not (compat / "tokenizer.json").is_file() or not tmpl.is_file():
        raise FileNotFoundError(f"{compat}: need tokenizer.json and chat_template.jinja (refusing to fall back to "
                                "a template that ignores tools/reasoning_effort)")
    tok = AutoTokenizer.from_pretrained(str(compat), trust_remote_code=False)
    tok.chat_template = tmpl.read_text(encoding="utf-8")
    if "{%- generation -%}" not in tok.chat_template and "{% generation %}" not in tok.chat_template:
        raise ValueError(f"{tmpl}: template has no generation block, so assistant masks would be empty")
    return tok


def clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep assistant thinking only in reasoning_content (moving a leading <think> block out of content)."""
    out = []
    for m in messages:
        m = copy.deepcopy(m)
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            hit = _THINK_RE.match(m["content"])
            if hit:
                m["content"] = m["content"][hit.end():]
                if not m.get("reasoning_content"):
                    m["reasoning_content"] = hit.group(1)
        # extensa serve accepts tool-call arguments only as JSON-object strings and renders them as a mapping;
        # the template needs the mapping too.
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if isinstance(args, str):
                parsed = json.loads(args) if args.strip() else {}
                if not isinstance(parsed, dict):
                    raise ValueError(f"tool call arguments are not a JSON object: {args[:80]!r}")
                fn["arguments"] = parsed
        out.append(m)
    return out


def _render(tok: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, effort: str,
            add_generation_prompt: bool, assistant_mask: bool) -> dict[str, Any]:
    return tok.apply_chat_template(
        messages, tools=tools or None, reasoning_effort=effort, preserve_thinking=True, tokenize=True,
        return_dict=True, add_generation_prompt=add_generation_prompt, return_assistant_tokens_mask=assistant_mask)


def encode_trajectory(tok: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, effort: str,
                      max_len: int = 0) -> tuple[list[int], list[int]]:
    """Return (input_ids, labels) with labels = -100 outside the template's assistant generation spans."""
    enc = _render(tok, clean_messages(messages), tools, effort, add_generation_prompt=False, assistant_mask=True)
    ids = list(enc["input_ids"])
    mask = list(enc["assistant_masks"])
    if len(mask) != len(ids) or not any(mask):
        raise ValueError("empty assistant mask: nothing to train on (template or messages are wrong)")
    labels = [t if m else -100 for t, m in zip(ids, mask)]
    if max_len and len(ids) > max_len:
        ids, labels = ids[-max_len:], labels[-max_len:]
    return ids, labels


def merge_teacher_context(messages: list[dict[str, Any]], reference_fix: str) -> list[dict[str, Any]]:
    """Merge verified reference material into the first user turn (never creates consecutive user turns)."""
    out = copy.deepcopy(messages)
    header = "\n\nVerified reference fix for teacher context:\n" + reference_fix
    for message in out:
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, list):
                message["content"] = list(content) + [{"type": "text", "text": header.lstrip("\n")}]
            else:
                base_text = "" if content is None else str(content)
                message["content"] = (base_text + header) if base_text else header.lstrip("\n")
            return out
    raise ValueError("OPSD task messages must contain a user turn")


def right_align_masked_positions(
    student_labels: list[int],
    teacher_labels: list[int],
) -> tuple[list[int], list[int]]:
    """Right-align supervised next-token positions so student_pos and teacher_pos match 1:1."""
    s_pos = [i for i, label in enumerate(student_labels[1:]) if label != -100]
    t_pos = [i for i, label in enumerate(teacher_labels[1:]) if label != -100]
    common = min(len(s_pos), len(t_pos))
    if common <= 0:
        return [], []
    s_aligned = s_pos[-common:]
    t_aligned = t_pos[-common:]
    if [student_labels[i + 1] for i in s_aligned] != [teacher_labels[i + 1] for i in t_aligned]:
        return [], []
    return s_aligned, t_aligned


def encode_aligned_opsd_pair(
    tok: Any,
    student_messages: list[dict[str, Any]],
    teacher_messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    effort: str,
    max_len: int = 16384,
) -> tuple[list[int], list[int], list[int], list[int]] | None:
    """Encode a student/teacher OPSD pair with aligned supervised positions, or return None to pre-filter."""
    s_ids, s_labels = encode_trajectory(tok, student_messages, tools, effort, max_len=0)
    t_ids, t_labels = encode_trajectory(tok, teacher_messages, tools, effort, max_len=0)

    s_full, t_full = right_align_masked_positions(s_labels, t_labels)
    if not s_full or len(s_full) != len(t_full):
        return None

    if max_len > 0 and (len(s_ids) > max_len or len(t_ids) > max_len):
        s_first = next((i for i, label in enumerate(s_labels) if label != -100), -1)
        t_first = next((i for i, label in enumerate(t_labels) if label != -100), -1)
        if s_first < 0 or t_first < 0:
            return None
        # Keep the entire teacher prompt + reference fix intact; pre-filter if it alone exceeds max_len.
        keep_suffix = min(len(s_ids) - s_first, len(t_ids) - t_first, max_len - s_first, max_len - t_first)
        if keep_suffix <= 1:
            return None
        s_ids, s_labels = s_ids[: s_first + keep_suffix], s_labels[: s_first + keep_suffix]
        t_ids, t_labels = t_ids[: t_first + keep_suffix], t_labels[: t_first + keep_suffix]

    s_pos, t_pos = right_align_masked_positions(s_labels, t_labels)
    if not s_pos or len(s_pos) != len(t_pos):
        return None
    return s_ids, t_ids, s_pos, t_pos


def prompt_lengths(tok: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, effort: str) -> list[int]:
    """Token count of the request prompt before each assistant turn (what the server tokenized)."""
    msgs = clean_messages(messages)
    lens = []
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            lens.append(len(_render(tok, msgs[:i], tools, effort, add_generation_prompt=True, assistant_mask=False)["input_ids"]))
    return lens


def gate0_token_check(tok: Any, trajectories: list[dict[str, Any]], n: int = 4) -> tuple[int, list[str]]:
    """Compare re-rendered prompt lengths with the server's per-turn prompt_tokens on n real rollouts."""
    checked, problems = 0, []
    for t in trajectories:
        usage = t.get("turn_usage") or []
        if t.get("error") or not usage or "tools" not in t or "effort" not in t:
            continue
        ours = prompt_lengths(tok, t["messages"], t["tools"], t["effort"])
        server = [int(u["prompt_tokens"]) for u in usage]
        if ours != server:
            problems.append(f"{t['task_id']}#{t.get('sample_idx')}: rendered {ours} vs server {server}")
        checked += 1
        if checked >= n:
            break
    if checked < n:
        problems.append(f"only {checked}/{n} usable rollouts (need turn_usage, tools and effort)")
    return checked, problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--trajectories", type=Path, required=True)
    ap.add_argument("-n", type=int, default=4)
    args = ap.parse_args()
    tok = load_tokenizer(args.model_dir)
    trajs = [json.loads(line) for line in args.trajectories.read_text(encoding="utf-8").splitlines() if line.strip()]
    checked, problems = gate0_token_check(tok, trajs, args.n)
    for p in problems:
        print("MISMATCH", p)
    print(f"gate0 encoding: {checked} rollouts checked, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
