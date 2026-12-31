#!/usr/bin/env python3
"""Canonical chat encoding, Gate G-ENC token-ID parity, and token-class diagnostics.

Fixes the 100%-coverage Stage-1/R1/R2 chat-template mismatch (omitted `tools=` and
`reasoning_effort=` defaulting to `"high"` on low-effort tool-calling traces) by
enforcing a single canonical renderer & sampled-token verifier for all SFT/RFT
and RLVR trainers:

1. Always passes explicit `tools=` and `reasoning_effort=` to `apply_chat_template`.
2. Verifies re-rendered `prompt_token_ids == served prompt_token_ids` on EVERY
   turn (raising `EncodingParityError` loudly on any mismatch) and verifies
   `completion_token_ids` BEFORE `max_seq_len` truncation.
3. Builds RL training sequences directly from sampled token IDs (`turns[k]` or
   `prompt_token_ids + completion_token_ids`) so `rollout_logprobs` (`logp_old`)
   are ALWAYS aligned 1:1 with the exact tokens sampled by the serving engine.
4. Validates the shared JSONL record contract across Lanes 1, 2, and 3.
5. Builds exact assistant-only loss masks and splits per-token loss/KL diagnostics
   by token class (`tool_call` vs `thinking` vs `answer`).
6. Rejects foreign / non-native (e.g. Qwen4 / Flash-422B) rows via anchored
   provenance regexes ONLY on provenance fields (never rejecting `harness="claude_code"`
   or native task IDs!).
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import re
from typing import Any, Sequence

VALID_TASK_KINDS = frozenset({"coding", "math", "canary", "tool"})
# Live NemoChonk Tekken v15 chat_template.jinja accepts low/high/max (raises on off);
# keep "off" accepted in offline contract validators only for synthetic legacy fixtures.
VALID_REASONING_EFFORTS = frozenset({"low", "high", "max", "off"})
LIVE_TEMPLATE_REASONING_EFFORTS = frozenset({"low", "high", "max"})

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

# Strictly provenance fields ONLY (L1-P0-1: NEVER probe `harness` or `task_id`!).
PROVENANCE_PROBE_FIELDS = (
    "source",
    "source_model",
    "generator_model",
    "teacher",
    "model",
    "provenance",
    "origin",
)

# Anchored foreign-model regexes (L1-P0-1: never matches `claude_code`!).
_FOREIGN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("qwen_family", re.compile(r"\bqwen[0-9]", re.IGNORECASE)),
    ("v071_replay", re.compile(r"(?:^|[^a-z0-9])v071(?:[^a-z0-9]|$)", re.IGNORECASE)),
    ("flash_422b", re.compile(r"\bflash[-_]?422b\b|\bflash_verified\b", re.IGNORECASE)),
    ("claude_model", re.compile(r"\bclaude-(?:opus|sonnet|haiku|[345])\b", re.IGNORECASE)),
    ("gpt_model", re.compile(r"\bgpt-(?:3(?:\.5)?|4o?|5|o[1-9])(?:\b|[-_.])", re.IGNORECASE)),
    ("deepseek_model", re.compile(r"\bdeepseek[-_ ]?[rv]", re.IGNORECASE)),
    ("foreign_tag", re.compile(r"\bforeign\b", re.IGNORECASE)),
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


@dataclasses.dataclass(frozen=True)
class SampledTurnSequence:
    """Exact sampled token sequence for one RL turn (never re-rendered text!)."""

    task_id: str
    turn_idx: int
    input_ids: list[int]
    assistant_mask: list[int]
    token_classes: list[int]
    shifted_logp_old: list[float]
    prompt_len: int
    completion_len: int
    truncated: bool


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
    turn_idx: int = 0,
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
        f"[{task_id}] G-ENC FATAL prompt_token_ids mismatch at turn {turn_idx} "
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
    """Classify each token into non_assistant / thinking / tool_call / answer."""
    n = len(input_ids)
    if len(assistant_mask) != n:
        raise EncodingParityError(f"assistant_mask len {len(assistant_mask)} != input_ids len {n}")

    classes = [TOKEN_CLASS_NON_ASSISTANT] * n
    in_think = False
    in_tool = False
    prev_was_assistant = False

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


def assert_template_sha256_consistent(
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    *,
    require_non_unset: bool = False,
) -> str:
    """P1-7: verify tokenizer has a real chat template and matches any recorded `template_sha256`."""
    live_sha = compute_template_sha256(tokenizer)
    if require_non_unset and live_sha == "unset":
        raise EncodingParityError(
            "G-ENC FATAL: tokenizer has no chat_template (template_sha256 == 'unset'). "
            "Stage tokenizer_config.json + chat_template.jinja before training or rollouts!"
        )
    for idx, rec in enumerate(records):
        rec_sha = rec.get("template_sha256")
        if rec_sha is None or rec_sha == "":
            continue
        if str(rec_sha) != live_sha:
            tid = rec.get("task_id", f"row_{idx}")
            raise EncodingParityError(
                f"[{tid}] G-ENC FATAL: record template_sha256={rec_sha!r} != live tokenizer "
                f"template_sha256={live_sha!r} (chat template drift across stages!)"
            )
    return live_sha


def build_sampled_rl_sequences(
    tokenizer: Any,
    record: dict[str, Any],
    *,
    max_seq_len: int | None = None,
    verify_prompt_parity: bool = True,
    skip_overlong_turns: bool = False,
) -> list[SampledTurnSequence]:
    """L1-P0-2 fix: build RL training sequences directly from SAMPLED token IDs.

    - Uses exact `turns[k].prompt_token_ids + completion_token_ids[start:end]`
      (when `turns` is present from Lane 2) or `prompt_token_ids + completion_token_ids`
      (single-turn), NEVER training on re-rendered text so `rollout_logprobs` (`logp_old`)
      are guaranteed 1:1 aligned with every sampled token!
    - Keeps canonical re-rendering strictly as the Gate G-ENC prompt parity check
      on EVERY turn (`turn 0 .. K-1`), raising `EncodingParityError` loudly on mismatch.
    - Applies `max_seq_len` truncation ONLY AFTER full parity & length verification.
    """
    if not isinstance(record, dict):
        raise EncodingParityError("record must be a dict")
    task_id = str(record.get("task_id", "<unknown>"))
    if "tools" not in record:
        raise EncodingParityError(f"[{task_id}] G-ENC FATAL: record missing explicit 'tools' field")
    if "reasoning_effort" not in record:
        raise EncodingParityError(f"[{task_id}] G-ENC FATAL: record missing explicit 'reasoning_effort' field")

    messages, tools, effort = _validate_explicit_render_args(
        record.get("messages"),
        record["tools"],
        record["reasoning_effort"],
        task_id=task_id,
    )

    comp_ids_raw = record.get("completion_token_ids")
    lps_raw = record.get("rollout_logprobs")
    if not isinstance(comp_ids_raw, list) or not comp_ids_raw:
        raise EncodingParityError(f"[{task_id}] G-ENC FATAL: sampled RL record requires non-empty completion_token_ids")
    if not isinstance(lps_raw, list) or len(lps_raw) != len(comp_ids_raw):
        raise EncodingParityError(
            f"[{task_id}] G-ENC FATAL: rollout_logprobs length ({0 if not isinstance(lps_raw, list) else len(lps_raw)}) "
            f"!= completion_token_ids length ({len(comp_ids_raw)})"
        )
    comp_ids = [int(x) for x in comp_ids_raw]
    lps = [float(x) for x in lps_raw]
    for idx, lp in enumerate(lps):
        if not math.isfinite(lp) or lp > 1e-4:
            raise EncodingParityError(f"[{task_id}] Invalid rollout_logprobs[{idx}]={lp!r}")

    turns = record.get("turns")
    turn_specs: list[tuple[int, list[int], int, int, int]] = []
    if isinstance(turns, list) and len(turns) > 0:
        expected_cursor = 0
        for k, t in enumerate(turns):
            if not isinstance(t, dict):
                raise EncodingParityError(f"[{task_id}] turns[{k}] must be a dict")
            p_ids = t.get("prompt_token_ids")
            if not isinstance(p_ids, list) or not p_ids:
                raise EncodingParityError(f"[{task_id}] turns[{k}] missing non-empty prompt_token_ids")
            start = int(t["start"])
            end = int(t["end"])
            msg_count = int(t["message_count"])
            if start != expected_cursor or end <= start or end > len(comp_ids):
                raise EncodingParityError(
                    f"[{task_id}] turns[{k}] invalid completion slice [{start}:{end}] "
                    f"(expected start={expected_cursor}, total_comp={len(comp_ids)})"
                )
            if msg_count <= 0 or msg_count > len(messages):
                raise EncodingParityError(
                    f"[{task_id}] turns[{k}] invalid message_count={msg_count} for len(messages)={len(messages)}"
                )
            if k == 0 and record.get("prompt_token_ids") is not None:
                if [int(x) for x in record["prompt_token_ids"]] != [int(x) for x in p_ids]:
                    raise EncodingParityError(
                        f"[{task_id}] turns[0].prompt_token_ids != top-level prompt_token_ids"
                    )
            turn_specs.append((k, [int(x) for x in p_ids], start, end, msg_count))
            expected_cursor = end
        if expected_cursor != len(comp_ids):
            raise EncodingParityError(
                f"[{task_id}] turns cover {expected_cursor} tokens != completion_token_ids len {len(comp_ids)}"
            )
    else:
        p_ids = record.get("prompt_token_ids")
        if not isinstance(p_ids, list) or not p_ids:
            raise EncodingParityError(
                f"[{task_id}] G-ENC FATAL: sampled RL record requires non-empty prompt_token_ids or turns"
            )
        first_asst_idx = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), None)
        if first_asst_idx is None or first_asst_idx == 0:
            raise EncodingParityError(f"[{task_id}] messages must have a prompt message before first assistant turn")
        turn_specs.append((0, [int(x) for x in p_ids], 0, len(comp_ids), first_asst_idx))

    sequences: list[SampledTurnSequence] = []
    for k, prompt_ids, start, end, msg_count in turn_specs:
        if verify_prompt_parity:
            rerendered_prompt = render_chat_canonical(
                tokenizer,
                messages[:msg_count],
                tools=tools,
                reasoning_effort=effort,
                tokenize=True,
                add_generation_prompt=True,
                task_id=task_id,
            )
            assert isinstance(rerendered_prompt, list)
            verify_prompt_token_id_parity(
                rerendered_prompt,
                prompt_ids,
                task_id=task_id,
                reasoning_effort=effort,
                num_tools=len(tools),
                turn_idx=k,
            )

        turn_comp = comp_ids[start:end]
        turn_lps = lps[start:end]
        full_ids = prompt_ids + turn_comp
        mask = [0] * len(prompt_ids) + [1] * len(turn_comp)
        # Shifted positions: index `p` predicts token `full_ids[p + 1]`.
        # Position `len(prompt_ids) - 1 + j` predicts `turn_comp[j]` with exact logprob `turn_lps[j]`.
        shifted_lps = [0.0] * (len(prompt_ids) - 1) + turn_lps

        truncated = False
        if max_seq_len is not None and len(full_ids) > max_seq_len:
            if max_seq_len <= len(prompt_ids):
                if skip_overlong_turns:
                    continue
                raise EncodingParityError(
                    f"[{task_id}] turn {k}: prompt length {len(prompt_ids)} >= max_seq_len {max_seq_len}"
                )
            full_ids = full_ids[:max_seq_len]
            mask = mask[:max_seq_len]
            shifted_lps = shifted_lps[: max_seq_len - 1]
            truncated = True

        classes = classify_assistant_tokens(tokenizer, full_ids, mask, messages=messages)
        sequences.append(
            SampledTurnSequence(
                task_id=task_id,
                turn_idx=k,
                input_ids=full_ids,
                assistant_mask=mask,
                token_classes=classes,
                shifted_logp_old=shifted_lps,
                prompt_len=len(prompt_ids),
                completion_len=sum(mask),
                truncated=truncated,
            )
        )
    return sequences


def encode_record_for_training(
    tokenizer: Any,
    record: dict[str, Any],
    *,
    max_seq_len: int | None = None,
    require_served_prompt_ids: bool = False,
    verify_prompt_parity: bool = True,
    skip_overlong_turns: bool = True,
) -> list[EncodedTrajectory]:
    """P0-3: encode SFT/retention/smoke rows directly from sampled token IDs when present.

    Avoids crashing on Tekken `rstrip(' ')`, `tojson` spacing, truncated `</s>`, or BPE
    re-tokenization non-injectivity when `record` already carries sampled `turns` or
    `prompt_token_ids` + `completion_token_ids`, while still enforcing exact per-turn
    `prompt_token_ids` parity. Falls back to `encode_record_canonical` when token IDs
    are null (text-only rows).
    """
    if not isinstance(record, dict):
        raise EncodingParityError("record must be a dict")
    task_id = str(record.get("task_id", "<unknown>"))
    has_sampled_ids = (
        isinstance(record.get("completion_token_ids"), list)
        and len(record["completion_token_ids"]) > 0
        and (
            (isinstance(record.get("turns"), list) and len(record["turns"]) > 0)
            or (isinstance(record.get("prompt_token_ids"), list) and len(record["prompt_token_ids"]) > 0)
        )
    )
    if not has_sampled_ids:
        return [
            encode_record_canonical(
                tokenizer,
                record,
                max_seq_len=max_seq_len,
                require_served_prompt_ids=require_served_prompt_ids,
            )
        ]

    if "tools" not in record:
        raise EncodingParityError(f"[{task_id}] G-ENC FATAL: record is missing explicit 'tools' field")
    if "reasoning_effort" not in record:
        raise EncodingParityError(f"[{task_id}] G-ENC FATAL: record is missing explicit 'reasoning_effort' field")
    messages, tools, effort = _validate_explicit_render_args(
        record.get("messages"),
        record["tools"],
        record["reasoning_effort"],
        task_id=task_id,
    )
    comp_ids = [int(x) for x in record["completion_token_ids"]]
    tmpl_sha = compute_template_sha256(tokenizer)

    turn_specs: list[tuple[int, list[int], int, int, int]] = []
    turns = record.get("turns")
    if isinstance(turns, list) and turns:
        cursor = 0
        for k, t in enumerate(turns):
            p_ids = t.get("prompt_token_ids")
            if not isinstance(p_ids, list) or not p_ids:
                raise EncodingParityError(f"[{task_id}] turns[{k}] missing non-empty prompt_token_ids")
            start = int(t["start"])
            end = int(t["end"])
            msg_count = int(t["message_count"])
            if start != cursor or end <= start or end > len(comp_ids):
                raise EncodingParityError(
                    f"[{task_id}] turns[{k}] invalid completion slice [{start}:{end}] "
                    f"(expected start={cursor}, total_comp={len(comp_ids)})"
                )
            if msg_count <= 0 or msg_count > len(messages):
                raise EncodingParityError(f"[{task_id}] turns[{k}] invalid message_count={msg_count}")
            turn_specs.append((k, [int(x) for x in p_ids], start, end, msg_count))
            cursor = end
        if cursor != len(comp_ids):
            raise EncodingParityError(
                f"[{task_id}] turns cover {cursor} tokens != completion_token_ids len {len(comp_ids)}"
            )
    else:
        p_ids = [int(x) for x in record["prompt_token_ids"]]
        first_asst_idx = next((i for i, m in enumerate(messages) if m.get("role") == "assistant"), None)
        if first_asst_idx is None or first_asst_idx == 0:
            raise EncodingParityError(f"[{task_id}] messages must have a prompt before first assistant turn")
        turn_specs.append((0, p_ids, 0, len(comp_ids), first_asst_idx))

    out: list[EncodedTrajectory] = []
    for k, prompt_ids, start, end, msg_count in turn_specs:
        if verify_prompt_parity:
            re_prompt = render_chat_canonical(
                tokenizer,
                messages[:msg_count],
                tools=tools,
                reasoning_effort=effort,
                tokenize=True,
                add_generation_prompt=True,
                task_id=task_id,
            )
            assert isinstance(re_prompt, list)
            verify_prompt_token_id_parity(
                re_prompt,
                prompt_ids,
                task_id=task_id,
                reasoning_effort=effort,
                num_tools=len(tools),
                turn_idx=k,
            )
        turn_comp = comp_ids[start:end]
        full_ids = prompt_ids + turn_comp
        mask = [0] * len(prompt_ids) + [1] * len(turn_comp)
        if max_seq_len is not None and len(full_ids) > max_seq_len:
            if max_seq_len <= len(prompt_ids):
                if skip_overlong_turns:
                    continue
                raise EncodingParityError(
                    f"[{task_id}] turn {k}: prompt length {len(prompt_ids)} >= max_seq_len {max_seq_len}"
                )
            full_ids = full_ids[:max_seq_len]
            mask = mask[:max_seq_len]
        classes = classify_assistant_tokens(tokenizer, full_ids, mask, messages=messages)
        out.append(
            EncodedTrajectory(
                input_ids=full_ids,
                assistant_mask=mask,
                token_classes=classes,
                prompt_token_ids=prompt_ids,
                completion_token_ids=[tid for tid, m in zip(full_ids, mask) if m],
                rendered_text=None,
                template_sha256=tmpl_sha,
                reasoning_effort=effort,
                num_tools=len(tools),
                available_tools_blocks=None,
            )
        )
    return out


def encode_record_canonical(
    tokenizer: Any,
    record: dict[str, Any],
    *,
    max_seq_len: int | None = None,
    require_served_prompt_ids: bool = False,
    verify_text_markers: bool = True,
    verify_rerendered_completion: bool = True,
) -> EncodedTrajectory:
    """Canonically encode a shared-contract record and enforce Gate G-ENC parity.

    - Explicitly requires `tools` (list) and `reasoning_effort` (`low|high|off`) on `record`.
    - Passes both explicitly to every `apply_chat_template` call.
    - Verifies exact 1:1 `prompt_token_ids` parity on EVERY turn when `turns` or
      `prompt_token_ids` is present.
    - Verifies `completion_token_ids` parity BEFORE `max_seq_len` truncation (L1-P0-2 fix!)
      and raises `EncodingParityError` loudly on any mismatch.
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
    if first_asst_idx == 0:
        raise EncodingParityError(f"[{task_id}] messages[0] cannot be 'assistant' (missing prompt turn)")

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
            turn_idx=0,
        )

    # Also verify prompt parity on every subsequent turn if `turns` is present.
    turns = record.get("turns")
    if isinstance(turns, list):
        for k, t in enumerate(turns):
            if isinstance(t, dict) and t.get("prompt_token_ids") is not None and t.get("message_count") is not None:
                mc = int(t["message_count"])
                re_k = render_chat_canonical(
                    tokenizer,
                    messages[:mc],
                    tools=tools,
                    reasoning_effort=effort,
                    tokenize=True,
                    add_generation_prompt=True,
                    task_id=task_id,
                )
                assert isinstance(re_k, list)
                verify_prompt_token_id_parity(
                    re_k,
                    t["prompt_token_ids"],
                    task_id=task_id,
                    reasoning_effort=effort,
                    num_tools=len(tools),
                    turn_idx=k,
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

    full_ids_untruncated = render_chat_canonical(
        tokenizer,
        messages,
        tools=tools,
        reasoning_effort=effort,
        tokenize=True,
        add_generation_prompt=False,
        task_id=task_id,
    )
    assert isinstance(full_ids_untruncated, list)

    # Build exact assistant-only mask BEFORE truncation so completion parity is ALWAYS checked!
    full_mask = [0] * len(full_ids_untruncated)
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
        end = min(len(sub), len(full_ids_untruncated))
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
                full_mask[p] = 1
        prev = end

    # L1-P0-2 fix: run completion_token_ids parity assertion BEFORE applying max_seq_len truncation!
    untruncated_completion_ids = [tid for tid, m in zip(full_ids_untruncated, full_mask) if m]
    served_comp_ids = record.get("completion_token_ids")
    if verify_rerendered_completion and served_comp_ids is not None:
        expected_comp = [int(x) for x in served_comp_ids]
        if untruncated_completion_ids != expected_comp:
            raise EncodingParityError(
                f"[{task_id}] G-ENC FATAL completion_token_ids mismatch before truncation: "
                f"rerendered_len={len(untruncated_completion_ids)} vs served_len={len(expected_comp)}"
            )

    if max_seq_len is not None:
        full_ids = full_ids_untruncated[:max_seq_len]
        mask = full_mask[:max_seq_len]
    else:
        full_ids = full_ids_untruncated
        mask = full_mask

    completion_ids = [tid for tid, m in zip(full_ids, mask) if m]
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
    """Aggregate per-token loss or KL diagnostics split by token class."""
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


def _match_foreign_provenance_value(field_path: str, val: str) -> str | None:
    for label, pat in _FOREIGN_PATTERNS:
        if pat.search(val):
            return f"{field_path}={val!r} matches foreign provenance pattern {label!r}"
    return None


def is_foreign_record(record: dict[str, Any]) -> tuple[bool, str]:
    """Detect foreign / non-native (e.g. Qwen4, Flash-422B) rows via provenance fields ONLY.

    L1-P0-1 fix: NEVER inspects `harness` (so `harness="claude_code"` passes!) and
    NEVER inspects `task_id` (so native task IDs like `qwen-port-1` pass!).
    """
    if not isinstance(record, dict):
        return True, "non_dict_record"
    if record.get("is_native") is False:
        return True, "is_native=False"
    if record.get("foreign_control") is True:
        return True, "foreign_control=True"

    for field in PROVENANCE_PROBE_FIELDS:
        val = record.get(field)
        if isinstance(val, str):
            hit = _match_foreign_provenance_value(field, val)
            if hit is not None:
                return True, hit

    meta = record.get("meta")
    if isinstance(meta, dict):
        for field in PROVENANCE_PROBE_FIELDS:
            val = meta.get(field)
            if isinstance(val, str):
                hit = _match_foreign_provenance_value(f"meta.{field}", val)
                if hit is not None:
                    return True, hit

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
