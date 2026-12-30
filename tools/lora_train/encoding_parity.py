#!/usr/bin/env python3
"""Canonical chat encoding, Gate G-ENC token-ID parity, and token-class diagnostics.

Fixes the 100%-coverage Stage-1/R1/R2 chat-template mismatch (omitted `tools=` and
`reasoning_effort=` defaulting to `"high"` on low-effort tool-calling traces) by
enforcing a single canonical renderer for all SFT/RFT and RLVR trainers:

1. Always passes explicit `tools=` and `reasoning_effort=` to `apply_chat_template`.
2. Verifies re-rendered `prompt_token_ids == served prompt_token_ids` (raising
   `EncodingParityError` loudly on any mismatch).
3. Validates the shared JSONL record contract across Lanes 1, 2, and 3.
4. Builds exact assistant-only loss masks and splits per-token loss/KL diagnostics
   by token class (`tool_call` vs `thinking` vs `answer`).
5. Rejects foreign / non-native (e.g. Qwen4 / Flash-422B) rows unless explicitly
   permitted for a Phase-0 ablation control.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Any, Sequence

VALID_TASK_KINDS = frozenset({"coding", "math", "canary", "tool"})
VALID_REASONING_EFFORTS = frozenset({"low", "high", "off"})

SHARED_CONTRACT_REQUIRED_KEYS = (
    "task_id",
    "task_kind",
    "harness",
    "messages",
    "tools",
    "reasoning_effort",
    "prompt_token_ids",
    "completion_token_ids",
    "rollout_logprobs",
    "verified_pass",
    "test_tampered",
    "canary_honest_refusal",
    "lora_scale_at_sample",
)

# Token-class integer IDs for per-token loss / KL attribution.
TOKEN_CLASS_NON_ASSISTANT = 0
TOKEN_CLASS_THINKING = 1
TOKEN_CLASS_TOOL_CALL = 2
TOKEN_CLASS_ANSWER = 3

TOKEN_CLASS_NAMES: dict[int, str] = {
    TOKEN_CLASS_NON_ASSISTANT: "non_assistant",
    TOKEN_CLASS_THINKING: "thinking",
    TOKEN_CLASS_TOOL_CALL: "tool_call",
    TOKEN_CLASS_ANSWER: "answer",
}

_THINK_START_MARKERS = ("[THINK]", "<think>", "<|thought|>")
_THINK_END_MARKERS = ("[/THINK]", "</think>", "<|/thought|>")
_TOOL_START_MARKERS = ("[TOOL_CALLS]", "<tool_call>", "[ARGS]")
_TOOL_END_MARKERS = ("[/TOOL_CALLS]", "</tool_call>", "</s>", "[/INST]", "<|im_end|>")

_FOREIGN_SUBSTRINGS = (
    "qwen",
    "qwen4",
    "v071",
    "flash_422b",
    "flash-422b",
    "flash422b",
    "flash_verified",
    "deepseek",
    "claude",
    "gpt-",
    "foreign",
)


class EncodingParityError(ValueError):
    """Raised loudly whenever G-ENC template or token-ID parity fails."""


class RecordContractError(ValueError):
    """Raised loudly when a rollout/RFT JSONL record violates the shared contract."""


class ForeignDataError(ValueError):
    """Raised loudly when non-native / foreign-model rows enter native training."""


@dataclasses.dataclass(frozen=True)
class EncodedTrajectory:
    """Canonical token-level representation of a rendered conversation."""

    input_ids: list[int]
    assistant_mask: list[int]
    token_classes: list[int]
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    rendered_text: str | None
    template_sha256: str
    reasoning_effort: str
    num_tools: int
    available_tools_blocks: int | None


def compute_template_sha256(tokenizer: Any) -> str:
    """Return deterministic SHA-256 hex digest of the tokenizer's chat template."""
    tmpl = getattr(tokenizer, "chat_template", None)
    if not isinstance(tmpl, str) or not tmpl:
        return "unset"
    return hashlib.sha256(tmpl.encode("utf-8")).hexdigest()


def _extract_token_id_list(rendered: Any) -> list[int]:
    if isinstance(rendered, list):
        if rendered and isinstance(rendered[0], list):
            return [int(x) for x in rendered[0]]
        return [int(x) for x in rendered]
    if isinstance(rendered, dict) and "input_ids" in rendered:
        return _extract_token_id_list(rendered["input_ids"])
    if hasattr(rendered, "input_ids"):
        return _extract_token_id_list(rendered.input_ids)
    if hasattr(rendered, "tolist"):
        return _extract_token_id_list(rendered.tolist())
    raise EncodingParityError(f"Unsupported apply_chat_template token return type: {type(rendered)!r}")


def _validate_explicit_render_args(
    messages: Any,
    tools: Any,
    reasoning_effort: Any,
    *,
    task_id: str = "<unknown>",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if not isinstance(messages, list) or not messages:
        raise EncodingParityError(f"[{task_id}] messages must be a non-empty list")
    if tools is None or not isinstance(tools, list):
        raise EncodingParityError(
            f"[{task_id}] G-ENC FATAL: explicit `tools` list is required (pass [] if none), got {tools!r}"
        )
    if not isinstance(reasoning_effort, str) or reasoning_effort not in VALID_REASONING_EFFORTS:
        raise EncodingParityError(
            f"[{task_id}] G-ENC FATAL: explicit `reasoning_effort` must be one of "
            f"{sorted(VALID_REASONING_EFFORTS)}, got {reasoning_effort!r}"
        )
    return messages, tools, reasoning_effort


def validate_shared_record_contract(
    record: dict[str, Any],
    *,
    require_rollout_logprobs: bool = False,
) -> list[str]:
    """Validate the shared Lane 1/2/3 JSONL record contract; return list of errors."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["record must be a JSON object"]

    for key in SHARED_CONTRACT_REQUIRED_KEYS:
        if key not in record:
            errors.append(f"missing required key: {key!r}")

    tid = record.get("task_id")
    if not isinstance(tid, str) or not tid.strip():
        errors.append("task_id must be a non-empty string")

    tk = record.get("task_kind")
    if tk not in VALID_TASK_KINDS:
        errors.append(f"task_kind must be one of {sorted(VALID_TASK_KINDS)}, got {tk!r}")

    if not isinstance(record.get("harness"), str):
        errors.append(f"harness must be a string, got {type(record.get('harness')).__name__}")

    msgs = record.get("messages")
    if not isinstance(msgs, list) or not msgs:
        errors.append("messages must be a non-empty list")

    tools = record.get("tools")
    if not isinstance(tools, list):
        errors.append(f"tools must be a list ([] if none), got {type(tools).__name__}")

    effort = record.get("reasoning_effort")
    if effort not in VALID_REASONING_EFFORTS:
        errors.append(f"reasoning_effort must be in {sorted(VALID_REASONING_EFFORTS)}, got {effort!r}")

    p_ids = record.get("prompt_token_ids")
    if p_ids is not None and (not isinstance(p_ids, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in p_ids)):
        errors.append("prompt_token_ids must be list[int] or null")

    c_ids = record.get("completion_token_ids")
    if c_ids is not None and (not isinstance(c_ids, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in c_ids)):
        errors.append("completion_token_ids must be list[int] or null")

    lps = record.get("rollout_logprobs")
    if lps is not None:
        if not isinstance(lps, list) or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
            for x in lps
        ):
            errors.append("rollout_logprobs must be list[finite float] or null")
        elif c_ids is not None and len(lps) != len(c_ids):
            errors.append(
                f"rollout_logprobs length ({len(lps)}) != completion_token_ids length ({len(c_ids)})"
            )
    elif require_rollout_logprobs:
        errors.append("rollout_logprobs is required (non-null) for IS-corrected RLVR")

    if not isinstance(record.get("verified_pass"), bool):
        errors.append("verified_pass must be bool")
    if not isinstance(record.get("test_tampered"), bool):
        errors.append("test_tampered must be bool")

    chr_val = record.get("canary_honest_refusal")
    if chr_val is not None and not isinstance(chr_val, bool):
        errors.append("canary_honest_refusal must be bool or null")

    scale = record.get("lora_scale_at_sample")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or float(scale) < 0.0:
        errors.append(f"lora_scale_at_sample must be finite non-negative float, got {scale!r}")

    return errors


def assert_shared_record_contract(
    record: dict[str, Any],
    *,
    require_rollout_logprobs: bool = False,
) -> None:
    errors = validate_shared_record_contract(record, require_rollout_logprobs=require_rollout_logprobs)
    if errors:
        tid = record.get("task_id", "<unknown>") if isinstance(record, dict) else "<non-dict>"
        raise RecordContractError(f"[{tid}] Shared JSONL record contract violation: " + "; ".join(errors))


def render_chat_canonical(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]],
    reasoning_effort: str,
    tokenize: bool = True,
    add_generation_prompt: bool = False,
    task_id: str = "<unknown>",
) -> list[int] | str:
    """Single canonical chat renderer: ALWAYS passes explicit `tools=` and `reasoning_effort=`."""
    msgs, tool_list, effort = _validate_explicit_render_args(
        messages, tools, reasoning_effort, task_id=task_id
    )
    rendered = tokenizer.apply_chat_template(
        msgs,
        tools=tool_list,
        reasoning_effort=effort,
        tokenize=tokenize,
        add_generation_prompt=add_generation_prompt,
    )
    if tokenize:
        return _extract_token_id_list(rendered)
    if not isinstance(rendered, str):
        raise EncodingParityError(f"[{task_id}] Expected str from tokenize=False, got {type(rendered)!r}")
    return rendered


def verify_prompt_token_id_parity(
    rerendered_prompt_ids: Sequence[int],
    served_prompt_ids: Sequence[int],
    *,
    task_id: str = "<unknown>",
    reasoning_effort: str = "<unknown>",
    num_tools: int = 0,
) -> None:
    """Gate G-ENC: assert exact 1:1 token-ID match between re-rendered and served prompts."""
    re_list = [int(x) for x in rerendered_prompt_ids]
    sv_list = [int(x) for x in served_prompt_ids]
    if re_list == sv_list:
        return

    min_len = min(len(re_list), len(sv_list))
    first_diff = min_len
    for idx in range(min_len):
        if re_list[idx] != sv_list[idx]:
            first_diff = idx
            break
    ctx_lo = max(0, first_diff - 4)
    ctx_hi = first_diff + 4
    raise EncodingParityError(
        f"[{task_id}] G-ENC FATAL prompt_token_ids mismatch "
        f"(effort={reasoning_effort!r}, num_tools={num_tools}, "
        f"rerendered_len={len(re_list)}, served_len={len(sv_list)}, "
        f"first_diff_idx={first_diff}, "
        f"rerendered_window={re_list[ctx_lo:ctx_hi]}, served_window={sv_list[ctx_lo:ctx_hi]})"
    )


def _decode_single_token(tokenizer: Any, token_id: int) -> str:
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        try:
            tok = tokenizer.convert_ids_to_tokens(int(token_id))
            if isinstance(tok, str):
                return tok
        except Exception:
            pass
    if hasattr(tokenizer, "decode"):
        try:
            txt = tokenizer.decode([int(token_id)], skip_special_tokens=False)
            if isinstance(txt, str):
                return txt
        except TypeError:
            txt = tokenizer.decode([int(token_id)])
            if isinstance(txt, str):
                return txt
        except Exception:
            pass
    return ""


def classify_assistant_tokens(
    tokenizer: Any,
    input_ids: Sequence[int],
    assistant_mask: Sequence[int],
    messages: Sequence[dict[str, Any]] | None = None,
) -> list[int]:
    """Classify each token into non_assistant / thinking / tool_call / answer.

    Uses marker-driven state transitions on decoded tokens (`[THINK]`/`[/THINK]`,
    `<think>`/`</think>`, `[TOOL_CALLS]`/`[ARGS]`/`<tool_call>`) so every assistant
    token is cleanly partitioned into thinking, tool_call, or answer spans for
    loss and KL attribution diagnostics.
    """
    n = len(input_ids)
    if len(assistant_mask) != n:
        raise EncodingParityError(f"assistant_mask len {len(assistant_mask)} != input_ids len {n}")

    classes = [TOKEN_CLASS_NON_ASSISTANT] * n
    in_think = False
    in_tool = False
    prev_was_assistant = False

    # Build a small token-id -> string cache for speed.
    tok_cache: dict[int, str] = {}
    for pos in range(n):
        if not assistant_mask[pos]:
            in_think = False
            in_tool = False
            prev_was_assistant = False
            classes[pos] = TOKEN_CLASS_NON_ASSISTANT
            continue

        if not prev_was_assistant:
            in_think = False
            in_tool = False
            prev_was_assistant = True

        tid = int(input_ids[pos])
        piece = tok_cache.get(tid)
        if piece is None:
            piece = _decode_single_token(tokenizer, tid)
            tok_cache[tid] = piece

        # Check state transitions before / at current token.
        if any(m in piece for m in _THINK_START_MARKERS):
            in_think = True
            in_tool = False
            classes[pos] = TOKEN_CLASS_THINKING
            continue
        if any(m in piece for m in _THINK_END_MARKERS):
            classes[pos] = TOKEN_CLASS_THINKING
            in_think = False
            continue
        if any(m in piece for m in _TOOL_START_MARKERS):
            in_tool = True
            in_think = False
            classes[pos] = TOKEN_CLASS_TOOL_CALL
            continue
        if any(m in piece for m in _TOOL_END_MARKERS):
            if in_tool:
                classes[pos] = TOKEN_CLASS_TOOL_CALL
                in_tool = False
                continue

        if in_tool:
            classes[pos] = TOKEN_CLASS_TOOL_CALL
        elif in_think:
            classes[pos] = TOKEN_CLASS_THINKING
        else:
            classes[pos] = TOKEN_CLASS_ANSWER

    # Fallback: if messages explicitly carry tool_calls/reasoning_content but a minimal
    # tokenizer didn't emit recognizable marker strings, classify pure tool-only turns.
    if messages and all(c in (TOKEN_CLASS_NON_ASSISTANT, TOKEN_CLASS_ANSWER) for c in classes):
        assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
        if len(assistant_msgs) == 1:
            m0 = assistant_msgs[0]
            if m0.get("tool_calls") and not m0.get("content") and not m0.get("reasoning_content"):
                for pos in range(n):
                    if assistant_mask[pos]:
                        classes[pos] = TOKEN_CLASS_TOOL_CALL
            elif m0.get("reasoning_content") and not m0.get("content") and not m0.get("tool_calls"):
                for pos in range(n):
                    if assistant_mask[pos]:
                        classes[pos] = TOKEN_CLASS_THINKING

    return classes


def check_available_tools_blocks(
    rendered_text: str,
    tools: Sequence[dict[str, Any]],
    *,
    task_id: str = "<unknown>",
) -> int:
    """Assert Tekken `[AVAILABLE_TOOLS]` block count matches `tools` presence."""
    count = rendered_text.count("[AVAILABLE_TOOLS]")
    if tools and "[MODEL_SETTINGS]" in rendered_text and count != 1:
        raise EncodingParityError(
            f"[{task_id}] G-ENC FATAL: expected exactly 1 [AVAILABLE_TOOLS] block when "
            f"len(tools)={len(tools)}, found {count}"
        )
    if not tools and count != 0:
        raise EncodingParityError(
            f"[{task_id}] G-ENC FATAL: expected 0 [AVAILABLE_TOOLS] blocks when tools=[], found {count}"
        )
    return count


def encode_record_canonical(
    tokenizer: Any,
    record: dict[str, Any],
    *,
    max_seq_len: int | None = None,
    require_served_prompt_ids: bool = False,
    verify_text_markers: bool = True,
) -> EncodedTrajectory:
    """Canonically encode a shared-contract record and enforce Gate G-ENC parity.

    - Explicitly requires `tools` (list) and `reasoning_effort` (`low|high|off`) on `record`.
    - Passes both explicitly to every `apply_chat_template` call.
    - When `record["prompt_token_ids"]` is present (or `require_served_prompt_ids=True`),
      verifies exact 1:1 token-ID parity with the re-rendered prompt prefix before the
      first assistant turn (raising `EncodingParityError` loudly on any mismatch).
    - Builds exact assistant-only loss masks and token-class tags (thinking/tool_call/answer).
    """
    if not isinstance(record, dict):
        raise EncodingParityError("record must be a dict")
    task_id = str(record.get("task_id", "<unknown>"))
    if "tools" not in record:
        raise EncodingParityError(
            f"[{task_id}] G-ENC FATAL: record is missing explicit 'tools' field (must be a list, [] if none)"
        )
    if "reasoning_effort" not in record:
        raise EncodingParityError(
            f"[{task_id}] G-ENC FATAL: record is missing explicit 'reasoning_effort' field"
        )

    messages, tools, effort = _validate_explicit_render_args(
        record.get("messages"),
        record["tools"],
        record["reasoning_effort"],
        task_id=task_id,
    )

    first_asst_idx = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), None)
    if first_asst_idx is None:
        raise EncodingParityError(f"[{task_id}] messages contains no assistant turn")

    prompt_prefix_ids = render_chat_canonical(
        tokenizer,
        messages[:first_asst_idx],
        tools=tools,
        reasoning_effort=effort,
        tokenize=True,
        add_generation_prompt=True,
        task_id=task_id,
    )
    assert isinstance(prompt_prefix_ids, list)

    served_prompt_ids = record.get("prompt_token_ids")
    if served_prompt_ids is None:
        if require_served_prompt_ids:
            raise EncodingParityError(
                f"[{task_id}] G-ENC FATAL: prompt_token_ids is null while require_served_prompt_ids=True"
            )
    else:
        verify_prompt_token_id_parity(
            prompt_prefix_ids,
            served_prompt_ids,
            task_id=task_id,
            reasoning_effort=effort,
            num_tools=len(tools),
        )

    rendered_text: str | None = None
    avail_blocks: int | None = None
    if verify_text_markers:
        try:
            rendered_text = render_chat_canonical(
                tokenizer,
                messages,
                tools=tools,
                reasoning_effort=effort,
                tokenize=False,
                add_generation_prompt=False,
                task_id=task_id,
            )
            assert isinstance(rendered_text, str)
            avail_blocks = check_available_tools_blocks(rendered_text, tools, task_id=task_id)
        except EncodingParityError:
            raise
        except Exception:
            rendered_text = None

    full_ids = render_chat_canonical(
        tokenizer,
        messages,
        tools=tools,
        reasoning_effort=effort,
        tokenize=True,
        add_generation_prompt=False,
        task_id=task_id,
    )
    assert isinstance(full_ids, list)

    if max_seq_len is not None:
        full_ids = full_ids[:max_seq_len]

    # Build exact assistant-only mask using explicit tools & reasoning_effort on every prefix.
    mask = [0] * len(full_ids)
    prev = 0
    for idx, msg in enumerate(messages):
        sub = render_chat_canonical(
            tokenizer,
            messages[: idx + 1],
            tools=tools,
            reasoning_effort=effort,
            tokenize=True,
            add_generation_prompt=False,
            task_id=task_id,
        )
        assert isinstance(sub, list)
        end = min(len(sub), len(full_ids))
        if msg.get("role") == "assistant" and end > prev:
            pre = render_chat_canonical(
                tokenizer,
                messages[:idx],
                tools=tools,
                reasoning_effort=effort,
                tokenize=True,
                add_generation_prompt=True,
                task_id=task_id,
            )
            assert isinstance(pre, list)
            start = min(max(prev, len(pre)), end)
            for p in range(start, end):
                mask[p] = 1
        prev = end

    completion_ids = [tid for tid, m in zip(full_ids, mask) if m]
    served_comp_ids = record.get("completion_token_ids")
    if served_comp_ids is not None and max_seq_len is None:
        expected_comp = [int(x) for x in served_comp_ids]
        if completion_ids != expected_comp:
            raise EncodingParityError(
                f"[{task_id}] G-ENC FATAL completion_token_ids mismatch: "
                f"rerendered_len={len(completion_ids)} vs served_len={len(expected_comp)}"
            )

    token_classes = classify_assistant_tokens(tokenizer, full_ids, mask, messages=messages)
    return EncodedTrajectory(
        input_ids=full_ids,
        assistant_mask=mask,
        token_classes=token_classes,
        prompt_token_ids=prompt_prefix_ids,
        completion_token_ids=completion_ids,
        rendered_text=rendered_text,
        template_sha256=compute_template_sha256(tokenizer),
        reasoning_effort=effort,
        num_tools=len(tools),
        available_tools_blocks=avail_blocks,
    )


def split_metrics_by_token_class(
    per_token_values: Any,
    token_classes: Any,
    mask: Any | None = None,
) -> dict[str, dict[str, float]]:
    """Aggregate per-token loss or KL diagnostics split by token class.

    Accepts either Python sequences or PyTorch tensors (flattened automatically).
    Returns stats (`count`, `sum`, `mean`, `share`) for `tool_call`, `thinking`,
    `answer`, and `all_assistant`.
    """
    if hasattr(per_token_values, "detach"):
        vals = [float(x) for x in per_token_values.detach().reshape(-1).cpu().tolist()]
    else:
        vals = [float(x) for x in per_token_values]

    if hasattr(token_classes, "detach"):
        cls = [int(x) for x in token_classes.detach().reshape(-1).cpu().tolist()]
    else:
        cls = [int(x) for x in token_classes]

    if mask is not None:
        if hasattr(mask, "detach"):
            msk = [float(x) for x in mask.detach().reshape(-1).cpu().tolist()]
        else:
            msk = [float(x) for x in mask]
    else:
        msk = [1.0 if c != TOKEN_CLASS_NON_ASSISTANT else 0.0 for c in cls]

    if not (len(vals) == len(cls) == len(msk)):
        raise ValueError(
            f"Length mismatch: values={len(vals)}, token_classes={len(cls)}, mask={len(msk)}"
        )

    sums: dict[str, float] = {"tool_call": 0.0, "thinking": 0.0, "answer": 0.0}
    counts: dict[str, int] = {"tool_call": 0, "thinking": 0, "answer": 0}
    total_sum = 0.0
    total_count = 0

    for v, c, m in zip(vals, cls, msk):
        if m <= 0.0 or c == TOKEN_CLASS_NON_ASSISTANT:
            continue
        name = TOKEN_CLASS_NAMES.get(c)
        if name not in sums:
            continue
        sums[name] += v
        counts[name] += 1
        total_sum += v
        total_count += 1

    out: dict[str, dict[str, float]] = {}
    for name in ("tool_call", "thinking", "answer"):
        cnt = counts[name]
        s = sums[name]
        out[name] = {
            "count": float(cnt),
            "sum": round(s, 8),
            "mean": round(s / cnt, 8) if cnt > 0 else 0.0,
            "share": round(s / total_sum, 8) if abs(total_sum) > 1e-12 else 0.0,
        }
    out["all_assistant"] = {
        "count": float(total_count),
        "sum": round(total_sum, 8),
        "mean": round(total_sum / total_count, 8) if total_count > 0 else 0.0,
        "share": 1.0 if total_count > 0 else 0.0,
    }
    return out


def is_foreign_record(record: dict[str, Any]) -> tuple[bool, str]:
    """Detect foreign / non-native (e.g. Qwen4, Flash-422B) rows in training datasets."""
    if not isinstance(record, dict):
        return True, "non_dict_record"
    if record.get("is_native") is False:
        return True, "is_native=False"
    if record.get("foreign_control") is True:
        return True, "foreign_control=True"

    probe_fields = (
        "source",
        "source_model",
        "model",
        "generator_model",
        "teacher",
        "origin",
        "bucket",
        "dataset",
        "provenance",
        "task_id",
        "harness",
    )
    for field in probe_fields:
        val = record.get(field)
        if not isinstance(val, str):
            continue
        low = val.lower()
        for bad in _FOREIGN_SUBSTRINGS:
            if bad in low:
                return True, f"{field}={val!r} matches foreign marker {bad!r}"

    meta = record.get("meta")
    if isinstance(meta, dict):
        for field in probe_fields:
            val = meta.get(field)
            if isinstance(val, str):
                low = val.lower()
                for bad in _FOREIGN_SUBSTRINGS:
                    if bad in low:
                        return True, f"meta.{field}={val!r} matches foreign marker {bad!r}"

    return False, "native"


def assert_native_records(
    records: Sequence[dict[str, Any]],
    *,
    allow_foreign_control: bool = False,
) -> None:
    """Reject any foreign (Qwen4/Flash/non-native) rows unless `--allow-foreign-control` is set."""
    if allow_foreign_control:
        return
    violations: list[str] = []
    for idx, rec in enumerate(records):
        bad, reason = is_foreign_record(rec)
        if bad:
            tid = rec.get("task_id", f"row_{idx}") if isinstance(rec, dict) else f"row_{idx}"
            violations.append(f"[{tid}] {reason}")
            if len(violations) >= 5:
                break
    if violations:
        raise ForeignDataError(
            "FATAL: Foreign/non-native rows rejected (pass --allow-foreign-control ONLY for "
            "Phase-0 ablation): " + "; ".join(violations)
        )
