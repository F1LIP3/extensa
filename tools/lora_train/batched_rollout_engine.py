"""Generate one JSONL checkpoint per task. Use LiveBackend(model, tokenizer)
with the trainer's frozen-for-this-round weights, or --backend extensa with
replica base URLs. Use a fresh output directory for each policy/round.

Input tasks have task_id, task_kind, messages and optional harness, tools,
reasoning_effort, files, protected_tests, test_command or exact answer. Shell
tools accept command/cmd. For single-turn coding, solution_path installs the
last fenced code block before verification. Each turn records its actual
prompt and offsets into the flattened sampled tokens (tool results excluded).
"""
import argparse
import asyncio
import base64
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
import time
import urllib.request

if __package__:
    from .async_sandbox_runner import SandboxRunner, add_toolchain_options
else:
    from async_sandbox_runner import SandboxRunner, add_toolchain_options


DEFAULT_MAX_TOKENS = 16384
DEFAULT_BATCH_SIZE = 8
DEFAULT_MAX_PREFILL_TOKENS = 16384
DEFAULT_MAX_TURNS = 16
VALID_REASONING_EFFORTS = frozenset({"low", "high", "max", "off"})


def render(tokenizer, request):
    ids = tokenizer.apply_chat_template(
        request["messages"], tools=request["tools"],
        reasoning_effort=request["reasoning_effort"],
        add_generation_prompt=True, tokenize=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def _extract_json_object_raw(text):
    """Parse the leading JSON object from `text` via raw_decode, returning `(obj, raw_json)`."""
    stripped = text.lstrip()
    if not stripped:
        raise ValueError("empty tool arguments")
    decoder = json.JSONDecoder()
    obj, end_idx = decoder.raw_decode(stripped)
    if not isinstance(obj, dict):
        raise ValueError("tool arguments must be a JSON object")
    return obj, stripped[:end_idx]


def parse_assistant(text):
    """Parse Tekken v15 or OpenAI-style assistant text into a chat message.

    P0-12: uses `JSONDecoder.raw_decode` so trailing text, `[CALL_ID]`, `[/TOOL_CALLS]`,
    or `</s>` never wipes valid tool calls, and preserves raw JSON string `arguments`.
    """
    reasoning, sep, body = text.partition("[/THINK]")
    message = {"role": "assistant", "content": body if sep else text}
    if sep:
        message["reasoning_content"] = reasoning.removeprefix("[THINK]")
    content = message["content"]
    # Tekken and OpenAI-style JSON tool messages.
    if "[TOOL_CALLS]" in content:
        prefix, *calls = content.split("[TOOL_CALLS]")
        parsed_calls = []
        for raw_call in calls:
            cleaned = raw_call.split("[/TOOL_CALLS]", 1)[0].split("</s>", 1)[0]
            if "[ARGS]" not in cleaned:
                continue
            head, arguments = cleaned.split("[ARGS]", 1)
            call_id = None
            if "[CALL_ID]" in head:
                name_part, id_part = head.split("[CALL_ID]", 1)
                name = name_part.strip()
                call_id = id_part.strip() or None
            else:
                name = head.strip()
            if not name:
                continue
            try:
                _, raw_json = _extract_json_object_raw(arguments)
            except (ValueError, AttributeError):
                continue
            entry = {"function": {"name": name, "arguments": raw_json}}
            if call_id:
                entry["id"] = call_id
            parsed_calls.append(entry)
        if parsed_calls:
            message["content"] = prefix
            message["tool_calls"] = parsed_calls
        else:
            message.update(content=content, tool_calls=[])
    elif content.lstrip().startswith("{"):
        try:
            obj, _ = _extract_json_object_raw(content)
            if isinstance(obj.get("tool_calls"), list):
                norm_calls = []
                for tc in obj["tool_calls"]:
                    if not isinstance(tc, dict):
                        continue
                    tc_copy = dict(tc)
                    fn = dict(tc.get("function") or {})
                    if isinstance(fn.get("arguments"), dict):
                        fn["arguments"] = json.dumps(fn["arguments"])
                    tc_copy["function"] = fn
                    norm_calls.append(tc_copy)
                message.update(tool_calls=norm_calls, content=obj.get("content") or "")
        except (ValueError, AttributeError):
            message.update(content=content, tool_calls=[])
    return message


def load_live_model_and_tokenizer(
    model_path,
    *,
    adapter_path=None,
    max_seq_len=32768,
    lora_scale=1.0,
):
    """P0-12: Load base NemoChonk MXFP4 model via Unsloth + optional PEFT adapter for LiveBackend."""
    if not math.isfinite(lora_scale) or lora_scale < 0.0:
        raise ValueError(f"lora_scale must be finite and >= 0.0, got {lora_scale}")
    model_dir = Path(str(model_path))
    if adapter_path is None and model_dir.is_dir() and (model_dir / "adapter_config.json").is_file():
        raise ValueError(
            f"--model {model_path!r} is a PEFT adapter directory (found adapter_config.json). "
            "Pass the base checkpoint to --model and the PEFT adapter directory to --adapter!"
        )
    if adapter_path is not None:
        ad_dir = Path(str(adapter_path))
        if not (ad_dir.is_dir() and (ad_dir / "adapter_config.json").is_file()):
            raise FileNotFoundError(
                f"--adapter missing or invalid PEFT directory (missing adapter_config.json): {adapter_path}"
            )

    # Set Unsloth MXFP4 + cache env vars BEFORE importing unsloth!
    os.environ.setdefault("UNSLOTH_MXFP4_KEEP_PACKED", "1")
    os.environ.setdefault("UNSLOTH_NEMOCHONK_CACHE", "/workspace/unsloth_nemochonk_cache")
    os.environ.setdefault("UNSLOTH_ALLOW_CUDNN_SDPA_D256", "0")

    import torch

    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)

    used_unsloth = False
    try:
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]
        model, tokenizer = FastLanguageModel.from_pretrained(
            str(model_path),
            max_seq_length=int(max_seq_len),
            dtype=torch.bfloat16,
            load_in_4bit=False,
        )
        used_unsloth = True
    except ImportError:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
        model = AutoModelForCausalLM.from_pretrained(str(model_path), device_map="auto", dtype="auto")
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    if adapter_path is not None:
        from peft import PeftModel  # type: ignore[import-not-found]
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
        if lora_scale != 1.0:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if "lora_B" in name:
                        param.mul_(float(lora_scale))
        if (Path(str(adapter_path)) / "tokenizer_config.json").is_file():
            from transformers import AutoTokenizer  # type: ignore[import-not-found]
            tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))

    if used_unsloth:
        try:
            FastLanguageModel.for_inference(model)
        except Exception:
            pass
    model.eval()
    return model, tokenizer


def verify_batched_left_pad_parity(model, tokenizer, *, atol=0.05):
    """P0-12: Verify left-padded mixed-length prefill matches unpadded single-prompt logprobs."""
    import torch

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    short_p = [1, 10, 11, 12]
    long_p = [1, 10, 11, 12, 13, 14, 15, 16]
    device = model.device
    training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            # Unpadded single forward for short_p
            x_s = torch.tensor([short_p], device=device, dtype=torch.long)
            m_s = torch.ones_like(x_s)
            pos_s = torch.arange(len(short_p), device=device).unsqueeze(0)
            lp_single = model(
                input_ids=x_s, attention_mask=m_s, position_ids=pos_s,
                use_cache=True, logits_to_keep=1,
            ).logits[:, -1].float().log_softmax(-1)

            # Left-padded mixed-length batch [short_p, long_p]
            w = len(long_p)
            x_b = torch.tensor([[pad] * (w - len(short_p)) + short_p, long_p], device=device, dtype=torch.long)
            m_b = torch.tensor([[0] * (w - len(short_p)) + [1] * len(short_p), [1] * w], device=device, dtype=torch.long)
            pos_b = (m_b.cumsum(-1) - 1).clamp_min_(0)
            lp_batch = model(
                input_ids=x_b, attention_mask=m_b, position_ids=pos_b,
                use_cache=True, logits_to_keep=1,
            ).logits[0:1, -1].float().log_softmax(-1)
            max_diff = float((lp_single - lp_batch).abs().max().item())
    finally:
        model.train(training)
    return max_diff <= atol, max_diff


class LiveBackend:
    """One inference queue per model. Never update weights during collection."""
    def __init__(
        self,
        model,
        tokenizer,
        batch_size=DEFAULT_BATCH_SIZE,
        max_tokens=DEFAULT_MAX_TOKENS,
        *,
        max_prefill_tokens=DEFAULT_MAX_PREFILL_TOKENS,
        verify_left_pad_parity=False,
        left_pad_atol=0.05,
    ):
        if batch_size < 1 or max_tokens < 1 or max_prefill_tokens < 1:
            raise ValueError("batch_size, max_tokens, and max_prefill_tokens must be positive")
        self.model, self.tokenizer = model, tokenizer
        self.batch_size, self.max_tokens = batch_size, max_tokens
        self.max_prefill_tokens = int(max_prefill_tokens)
        self._verify_left_pad_parity = bool(verify_left_pad_parity)
        self._left_pad_atol = float(left_pad_atol)
        self._left_pad_checked = False
        self._same_length_only = False
        self.queue = asyncio.Queue()
        self.worker = None

    async def sample(self, request):
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((render(self.tokenizer, request), future))
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._drain())
        return await future

    def _select_batch_from_pending(self, pending):
        """Select a prefill-budget-safe batch, grouping identical prompt lengths first."""
        if not pending:
            return [], []
        first_len = len(pending[0][0])
        same = [item for item in pending if len(item[0]) == first_len]
        other = [item for item in pending if len(item[0]) != first_len]
        candidates = same if self._same_length_only else (same + other)

        chosen = []
        chosen_ids = set()
        max_len = 0
        for item in candidates:
            if len(chosen) >= self.batch_size:
                break
            plen = len(item[0])
            new_max = max(max_len, plen)
            if chosen and new_max * (len(chosen) + 1) > self.max_prefill_tokens:
                continue
            chosen.append(item)
            chosen_ids.add(id(item))
            max_len = new_max
        leftover = [item for item in pending if id(item) not in chosen_ids]
        return chosen, leftover

    async def _drain(self):
        pending = []
        while pending or not self.queue.empty():
            await asyncio.sleep(0.002)
            while not self.queue.empty():
                pending.append(self.queue.get_nowait())
            pending = [(p, f) for p, f in pending if not f.cancelled()]
            if not pending:
                continue
            if self._verify_left_pad_parity and not self._left_pad_checked:
                self._left_pad_checked = True
                try:
                    ok, diff = await asyncio.to_thread(
                        verify_batched_left_pad_parity,
                        self.model,
                        self.tokenizer,
                        atol=self._left_pad_atol,
                    )
                    if not ok:
                        self._same_length_only = True
                except Exception:
                    self._same_length_only = True
            items, pending = self._select_batch_from_pending(pending)
            if not items:
                continue
            try:
                results = await asyncio.to_thread(self._generate, [p for p, _ in items])
            except Exception as exc:
                for _, future in items:
                    if not future.done():
                        future.set_exception(exc)
            else:
                for (_, future), result in zip(items, results, strict=True):
                    if not future.done():
                        future.set_result(result)

    def _generate(self, prompts):
        import torch
        model, tok = self.model, self.tokenizer
        eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if eos is None:
            eos = tok.eos_token_id
        stops = set(eos if isinstance(eos, (tuple, list)) else [eos])
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        width = max(map(len, prompts))
        x = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=model.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts],
                            device=model.device)
        positions = (mask.cumsum(-1) - 1).clamp_min_(0)
        cache = None
        shape = (len(prompts), self.max_tokens)
        tokens = torch.full(shape, pad, device=x.device, dtype=torch.long)
        scores = torch.zeros(shape, device=x.device, dtype=torch.float32)
        active = torch.arange(len(prompts), device=x.device)
        training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                done = torch.zeros(len(prompts), device=x.device, dtype=torch.bool)
                stop_ids = torch.tensor(list(stops), device=x.device)
                for step in range(self.max_tokens):
                    out = model(input_ids=x, attention_mask=mask, position_ids=positions,
                                use_cache=True, past_key_values=cache, logits_to_keep=1)
                    cache = out.past_key_values
                    if cache is None or out.logits.shape[1] != 1:
                        raise ValueError("model must support KV caching and logits_to_keep=1")
                    # T=1, no filtering. Only one [batch,vocab] distribution survives a step.
                    logp = out.logits[:, -1].float().log_softmax(-1)
                    x = torch.multinomial(logp.exp(), 1)
                    tokens[active, step] = x[:, 0]
                    scores[active, step] = logp.gather(1, x)[:, 0]
                    done |= torch.isin(x[:, 0], stop_ids)
                    positions = positions[:, -1:] + 1
                    mask = torch.cat((mask, torch.ones_like(x)), dim=1)
                    # Compact KV and recurrent state together when the cache supports it.
                    # Amortize device synchronization over a block of decode steps.
                    if step == 0 or step % 16 == 15:
                        keep = (~done).nonzero().flatten()
                        if not len(keep):
                            break
                        if len(keep) < len(active) and hasattr(cache, "batch_select_indices"):
                            cache.batch_select_indices(keep)
                            active, done = active[keep], done[keep]
                            x, mask, positions = x[keep], mask[keep], positions[keep]
                ids = tokens[:, :step + 1].tolist()
                values = scores[:, :step + 1].tolist()
        finally:
            model.train(training)
        result = []
        for prompt, row, probs in zip(prompts, ids, values):
            n = next((i + 1 for i, t in enumerate(row) if t in stops), len(row))
            visible = n - int(row[n - 1] in stops)
            text = tok.decode(row[:visible], skip_special_tokens=False)
            message = parse_assistant(text)
            reason = "length" if visible == n else ("tool_calls" if message.get("tool_calls") else "stop")
            result.append((prompt, row[:n], probs[:n], message, reason))
        return result


class ExtensaBackend:
    def __init__(self, endpoints, max_tokens=DEFAULT_MAX_TOKENS, per_endpoint_concurrency=1,
                 include_logprobs=True):
        if per_endpoint_concurrency < 1:
            raise ValueError("per_endpoint_concurrency must be >= 1")
        self.endpoints = list(endpoints)
        if not self.endpoints:
            raise ValueError("endpoints must be non-empty")
        self.per_endpoint_concurrency = int(per_endpoint_concurrency)
        self.include_logprobs = bool(include_logprobs)
        self.max_concurrency = len(self.endpoints) * self.per_endpoint_concurrency
        self._endpoint_sems = [
            (url, asyncio.Semaphore(self.per_endpoint_concurrency)) for url in self.endpoints
        ]
        self._rr = 0
        self.max_tokens = max_tokens
        self.slots = asyncio.Semaphore(self.max_concurrency)

    async def sample(self, request):
        idx = self._rr % len(self._endpoint_sems)
        self._rr += 1
        url, ep_sem = self._endpoint_sems[idx]
        async with self.slots, ep_sem:
            return await asyncio.to_thread(self._post, url, request)

    def _post(self, url, request):
        payload = dict(request, stream=False,
                       temperature=1.0, top_p=1.0, top_k=0, max_tokens=self.max_tokens,
                       max_thinking_tokens=0, thinking_answer_reserve=0)
        if self.include_logprobs:
            payload["logprobs"] = True
            payload["return_prompt_token_ids"] = True
        url = url.rstrip("/").removesuffix("/v1") + "/v1/chat/completions"
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as response:
            data = json.load(response)
        choice = data["choices"][0]
        if not self.include_logprobs:
            return None, None, None, choice["message"], choice["finish_reason"]
        if "completion_token_ids" in data and "rollout_logprobs" in data:
            ids, scores = data["completion_token_ids"], data["rollout_logprobs"]
        else:
            samples = choice["logprobs"]["content"]
            ids = [sample["token_id"] for sample in samples]
            scores = [sample["logprob"] for sample in samples]
        return data["prompt_token_ids"], ids, scores, choice["message"], choice["finish_reason"]


def _safe_workspace_path(root, rel_path):
    """Resolve `rel_path` strictly inside `root`, rejecting escapes and symlinks at every segment."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("path must be a non-empty string")
    raw = Path(rel_path)
    if raw.is_absolute():
        try:
            raw = raw.relative_to("/work")
        except ValueError:
            raise ValueError(f"absolute path outside /work: {rel_path!r}") from None
    if ".." in raw.parts:
        raise ValueError(f"path traversal forbidden: {rel_path!r}")
    root_res = root.resolve()
    cur = root_res
    for part in raw.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"symlink path forbidden: {rel_path!r}")
    target = (root_res / raw).resolve()
    if target != root_res and root_res not in target.parents:
        raise ValueError(f"resolved path escapes workspace: {rel_path!r}")
    return target


def _is_safe_regular_file(root_res, path):
    """Return True iff `path` is a regular non-symlink file strictly inside `root_res`."""
    try:
        rel = path.relative_to(root_res)
    except ValueError:
        return False
    cur = root_res
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            return False
    try:
        st = path.lstat()
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    resolved = path.resolve()
    return root_res in resolved.parents


def _read_regular_file_bounded(root_res, target, max_bytes=65536):
    """Read up to `max_bytes` from a verified regular non-symlink file (immune to FIFOs/symlink races)."""
    if not _is_safe_regular_file(root_res, target):
        raise ValueError(f"not a regular workspace file: {target.name!r}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(target), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing non-regular file: {target.name!r}")
        chunks = []
        remaining = int(max_bytes)
        while remaining > 0:
            data = os.read(fd, min(65536, remaining))
            if not data:
                break
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks).decode("utf-8", errors="replace")
    finally:
        os.close(fd)


def _write_regular_file(root_res, target, text):
    """Write UTF-8 `text` to a verified regular (or absent) workspace file with O_NOFOLLOW | O_NONBLOCK."""
    _assert_regular_or_absent(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = (os.O_WRONLY | os.O_CREAT | os.O_TRUNC |
             getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    fd = os.open(str(target), flags, 0o644)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing non-regular target: {target.name!r}")
        data = text.encode("utf-8")
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
    finally:
        os.close(fd)


def _glob_to_regex(pattern):
    """Compile a relative POSIX glob pattern (`*`, `?`, `**`) to a regex without filesystem traversal."""
    pat = pattern
    while pat.startswith("./"):
        pat = pat[2:]
    i, n = 0, len(pat)
    out = ["^"]
    while i < n:
        if pat[i:i + 3] == "**/":
            out.append("(?:.+/)?")
            i += 3
        elif pat[i:i + 2] == "**":
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def _assert_regular_or_absent(target):
    """Reject symlinks, FIFOs, devices, or directories before host-side write/unlink."""
    try:
        st = target.lstat()
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"refusing non-regular target: {target.name!r}")


def _apply_codex_patch(root, patch_text):
    """Apply Codex `*** Begin Patch` or simple file-level add/update/delete patch inside `root`."""
    root_res = root.resolve()
    lines = patch_text.splitlines()
    idx = 0
    changed = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("*** Add File:"):
            rel = line.split(":", 1)[1].strip()
            target = _safe_workspace_path(root_res, rel)
            _assert_regular_or_absent(target)
            idx += 1
            body = []
            while idx < len(lines) and not lines[idx].startswith("*** "):
                ln = lines[idx]
                body.append(ln[1:] if ln.startswith("+") else ln)
                idx += 1
            _write_regular_file(root_res, target, "\n".join(body) + ("\n" if body else ""))
            changed += 1
        elif line.startswith("*** Delete File:"):
            rel = line.split(":", 1)[1].strip()
            target = _safe_workspace_path(root_res, rel)
            if not _is_safe_regular_file(root_res, target):
                raise FileNotFoundError(f"cannot delete missing or non-regular file: {rel}")
            target.unlink()
            changed += 1
            idx += 1
        elif line.startswith("*** Update File:"):
            rel = line.split(":", 1)[1].strip()
            target = _safe_workspace_path(root_res, rel)
            if not _is_safe_regular_file(root_res, target):
                raise FileNotFoundError(f"cannot update missing or non-regular file: {rel}")
            content = _read_regular_file_bounded(root_res, target, max_bytes=4 * 1024 * 1024)
            idx += 1
            hunks = []
            cur_old, cur_new = [], []
            in_hunk = False
            while idx < len(lines) and not lines[idx].startswith("*** "):
                ln = lines[idx]
                if ln.startswith("@@"):
                    if in_hunk:
                        hunks.append((cur_old, cur_new))
                    cur_old, cur_new = [], []
                    in_hunk = True
                elif in_hunk:
                    if ln.startswith("-"):
                        cur_old.append(ln[1:])
                    elif ln.startswith("+"):
                        cur_new.append(ln[1:])
                    elif ln.startswith(" "):
                        cur_old.append(ln[1:])
                        cur_new.append(ln[1:])
                idx += 1
            if in_hunk:
                hunks.append((cur_old, cur_new))
            for old_lines, new_lines in hunks:
                old_block = "\n".join(old_lines)
                new_block = "\n".join(new_lines)
                if old_block not in content:
                    raise ValueError(f"patch hunk not found in {rel}")
                content = content.replace(old_block, new_block, 1)
            _write_regular_file(root_res, target, content)
            changed += 1
        else:
            idx += 1
    if changed == 0:
        raise ValueError("patch contained no applicable file operations")
    return changed


async def execute_tool(work, call, allowed, index):
    """P0-7: execute shell AND Pi/Codex/Claude-Code file/search tools inside `work.root`."""
    call.setdefault("id", f"{index:09d}")
    call.setdefault("type", "function")
    function = call.get("function", {})
    name = function.get("name")
    raw_args = function.get("arguments", {})
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if not isinstance(args, dict):
            args = {}
    except (ValueError, AttributeError):
        args = None

    if name not in allowed or args is None:
        return dict(role="tool", tool_call_id=call["id"], content="Unknown tool or invalid command")

    lower = str(name).lower()
    root_res = work.root.resolve()
    # 1) Shell / Bash tool
    if lower in ("shell", "bash", "run_command") or ("command" in args or "cmd" in args):
        command = args.get("command") or args.get("cmd")
        if isinstance(command, str):
            status, output = await work.run(command)
            return dict(role="tool", tool_call_id=call["id"], content=f"exit {status}\n{output}")
        return dict(role="tool", tool_call_id=call["id"], content="Unknown tool or invalid command")

    # 2) Read file tool (read_file / Read) — symlink-safe & FIFO-safe!
    if lower in ("read_file", "read"):
        rel = args.get("path") or args.get("file_path")
        try:
            target = _safe_workspace_path(root_res, rel)
            if not target.exists():
                content = f"error: file not found: {rel}"
            else:
                content = _read_regular_file_bounded(root_res, target, max_bytes=65536)
        except Exception as exc:
            content = f"error: {exc}"
        return dict(role="tool", tool_call_id=call["id"], content=content)

    # 3) Write file tool (write_file / Write) — rejects symlinks/FIFOs & updates workspace edited/tampered state!
    if lower in ("write_file", "write"):
        rel = args.get("path") or args.get("file_path")
        body = args.get("content")
        if not isinstance(body, str):
            return dict(role="tool", tool_call_id=call["id"], content="error: missing string content")
        try:
            target = _safe_workspace_path(root_res, rel)
            _write_regular_file(root_res, target, body)
            await work.refresh_state()
            content = f"wrote {len(body)} bytes to {rel}"
        except Exception as exc:
            content = f"error: {exc}"
        return dict(role="tool", tool_call_id=call["id"], content=content)

    # 4) Edit file tool (edit_file / Edit) — exact string replacement, symlink/FIFO-safe + refresh_state!
    if lower in ("edit_file", "edit"):
        rel = args.get("path") or args.get("file_path")
        old_s = args.get("old_string")
        new_s = args.get("new_string")
        if not isinstance(old_s, str) or not isinstance(new_s, str):
            return dict(role="tool", tool_call_id=call["id"], content="error: missing old_string/new_string")
        try:
            target = _safe_workspace_path(root_res, rel)
            if not target.exists():
                content = f"error: file not found: {rel}"
            else:
                text = _read_regular_file_bounded(root_res, target, max_bytes=4 * 1024 * 1024)
                if old_s not in text:
                    content = f"error: old_string not found in {rel}"
                else:
                    _write_regular_file(root_res, target, text.replace(old_s, new_s, 1))
                    await work.refresh_state()
                    content = f"edited {rel}"
        except Exception as exc:
            content = f"error: {exc}"
        return dict(role="tool", tool_call_id=call["id"], content=content)

    # 5) Patch tool (apply_patch)
    if lower == "apply_patch":
        patch_text = args.get("patch")
        if not isinstance(patch_text, str):
            return dict(role="tool", tool_call_id=call["id"], content="error: missing patch string")
        try:
            n_changed = _apply_codex_patch(root_res, patch_text)
            await work.refresh_state()
            content = f"patched {n_changed} file(s)"
        except Exception as exc:
            content = f"error: {exc}"
        return dict(role="tool", tool_call_id=call["id"], content=content)

    # 6) Glob tool — walks strictly with followlinks=False (pruning symlinked dirs) and skips non-regular files!
    if lower == "glob":
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return dict(role="tool", tool_call_id=call["id"], content="error: missing pattern")
        if pattern.startswith("/") or ".." in Path(pattern).parts:
            return dict(role="tool", tool_call_id=call["id"], content=f"error: unsafe glob pattern: {pattern!r}")
        try:
            rx = _glob_to_regex(pattern)
            matches = []
            for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if not (Path(dirpath) / d).is_symlink())
                for fname in sorted(filenames):
                    p = Path(dirpath) / fname
                    if not _is_safe_regular_file(root_res, p):
                        continue
                    rel_posix = p.relative_to(root_res).as_posix()
                    if rx.match(rel_posix):
                        matches.append(rel_posix)
                        if len(matches) >= 500:
                            break
                if len(matches) >= 500:
                    break
            content = "\n".join(sorted(matches))
        except Exception as exc:
            content = f"error: {exc}"
        return dict(role="tool", tool_call_id=call["id"], content=content)

    # 7) Grep tool — never follows symlinks or opens FIFOs/devices!
    if lower == "grep":
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            return dict(role="tool", tool_call_id=call["id"], content="error: missing pattern")
        try:
            rx = re.compile(pattern)
            hits = []
            for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
                # Prune symlinked subdirectories deterministically.
                dirnames[:] = sorted(d for d in dirnames if not (Path(dirpath) / d).is_symlink())
                for fname in sorted(filenames):
                    p = Path(dirpath) / fname
                    if not _is_safe_regular_file(root_res, p):
                        continue
                    rel = str(p.relative_to(root_res))
                    try:
                        text = _read_regular_file_bounded(root_res, p, max_bytes=262144)
                    except OSError:
                        continue
                    for lineno, line in enumerate(text.splitlines(), 1):
                        if rx.search(line):
                            hits.append(f"{rel}:{lineno}:{line}")
                            if len(hits) >= 200:
                                break
                    if len(hits) >= 200:
                        break
                if len(hits) >= 200:
                    break
            content = "\n".join(hits)
        except Exception as exc:
            content = f"error: {exc}"
        return dict(role="tool", tool_call_id=call["id"], content=content)

    return dict(role="tool", tool_call_id=call["id"], content="Unknown tool or invalid command")


async def rollout(task, backend, runner, max_turns=DEFAULT_MAX_TURNS, scale=1.0):
    messages = (list(task["messages"]) if "messages" in task
                else [{"role": "user", "content": task["prompt"]}])
    prompt_count = len(messages)
    tools = task.get("tools", [])
    effort = task.get("reasoning_effort", "low")
    kind, harness = task["task_kind"], task.get("harness", "none")
    if (kind not in ("coding", "math", "canary", "tool") or
            harness not in ("pi", "codex", "claude_code", "none") or
            effort not in VALID_REASONING_EFFORTS or not isinstance(tools, list)):
        raise ValueError("invalid task metadata")
    allowed = {t["function"]["name"] for t in tools}
    request = dict(messages=messages, tools=tools, reasoning_effort=effort)
    include_logprobs = getattr(backend, "include_logprobs", True)
    turns = []
    completion = [] if include_logprobs else None
    logprobs = [] if include_logprobs else None
    message = {"role": "assistant", "content": ""}
    reason = "stop"
    max_turns_reached = False
    wall_timed_out = False
    with runner.workspace(task) as work:
        for _ in range(max_turns):
            remaining = work.deadline - time.monotonic()
            if remaining <= 0 and turns:
                wall_timed_out = True
                work.failed = True
                break
            try:
                async with asyncio.timeout(max(0.001, remaining)):
                    prompt, ids, scores, message, reason = await backend.sample(request)
            except TimeoutError:
                # P1-3: if rollout wall deadline expired after >=1 turn, return a truncated fail row
                # instead of discarding all sibling rollouts into .error.json; re-raise transient backend timeouts!
                if turns and time.monotonic() >= work.deadline:
                    wall_timed_out = True
                    work.failed = True
                    break
                raise
            if include_logprobs:
                if (not prompt or not ids or len(ids) != len(scores) or
                        any(type(i) is not int or i < 0 for i in prompt + ids) or
                        any(not math.isfinite(p) or p > 0 for p in scores)):
                    raise ValueError("invalid sampled token trace")
                turns.append(dict(prompt_token_ids=prompt, message_count=len(messages),
                                  start=len(completion), end=len(completion) + len(ids),
                                  finish_reason=reason))
                completion.extend(ids)
                logprobs.extend(map(float, scores))
            else:
                if prompt is not None or ids is not None or scores is not None:
                    raise ValueError("unexpected token trace when include_logprobs is False")
                turns.append(dict(prompt_token_ids=None, message_count=len(messages),
                                  start=None, end=None, finish_reason=reason))
            messages.append(message)
            if reason == "length" or not message.get("tool_calls"):
                break
            for call in message["tool_calls"]:
                messages.append(await execute_tool(work, call, allowed, len(messages)))
        else:
            # #22: do NOT unconditionally poison work.failed=True on max_turns exhaustion;
            # still run work.verify() so working code written before max_turns passes!
            max_turns_reached = True
        answer = message.get("content") or ""
        if kind == "coding" and task.get("solution_path"):
            import shlex
            blocks = re.findall(r"```[^\n]*\n(.*?)```", answer, re.S)
            code = blocks[-1] if blocks else answer
            blob = base64.b64encode(code.encode()).decode()
            status, _ = await work.run(f"echo {blob} | base64 -d > {shlex.quote(task['solution_path'])}")
            work.failed |= status != 0
        assistant_messages = [m for m in messages[prompt_count:] if m["role"] == "assistant"]
        verdict = await work.verify(answer, assistant_messages)
    row = dict(
        task_id=str(task["task_id"]), task_kind=kind, harness=harness, **request,
        prompt_token_ids=turns[0]["prompt_token_ids"] if turns else None,
        completion_token_ids=completion,
        rollout_logprobs=logprobs, turns=turns,
        truncated=(reason == "length") or max_turns_reached or wall_timed_out,
        lora_scale_at_sample=float(scale), **verdict,
    )
    tok_obj = getattr(backend, "tokenizer", None)
    tmpl = getattr(tok_obj, "chat_template", None)
    if isinstance(tmpl, str) and tmpl:
        row["template_sha256"] = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()
    return row


def checkpoint(path, rows):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        try:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            os.unlink(stream.name)
            raise
    os.replace(stream.name, path)


async def collect(tasks, backend, runner, output, group_size=8, probe=4, max_turns=DEFAULT_MAX_TURNS, scale=1.0):
    if any(t.get("tools") or t.get("solution_path") or t.get("test_command")
           for t in tasks) and not getattr(runner, "is_available", runner.args is not None):
        raise RuntimeError("bubblewrap unavailable, refusing to checkpoint unverified rollouts")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if len({str(t["task_id"]) for t in tasks}) != len(tasks):
        raise ValueError("duplicate task_id")
    max_active = getattr(backend, "max_concurrency", None)
    slots = asyncio.Semaphore(max_active if max_active is not None else max(64, runner.workers))
    ep_list = getattr(backend, "endpoints", None)
    group_slots = asyncio.Semaphore(len(ep_list)) if ep_list else None

    async def one(task):
        async with slots:
            return await rollout(task, backend, runner, max_turns, scale)

    async def group(task):
        path = output / (hashlib.sha256(str(task["task_id"]).encode()).hexdigest() + ".jsonl")
        if path.exists():
            return
        error_path = path.with_suffix(".error.json")
        n = min(probe or group_size, group_size)

        async def _run_group():
            rows = []
            for count in (n, group_size - n):
                if count <= 0:
                    continue
                batch = await asyncio.gather(*(one(task) for _ in range(count)), return_exceptions=True)
                errors = [dict(index=len(rows) + i, type=type(exc).__name__, message=str(exc))
                          for i, exc in enumerate(batch) if isinstance(exc, BaseException)]
                if errors:
                    # A partial group biases the advantage baseline. Retry the whole task on resume.
                    await asyncio.to_thread(checkpoint, error_path,
                                            [dict(task_id=str(task["task_id"]), errors=errors)])
                    return
                rows.extend(batch)
                if len({row["verified_pass"] for row in rows}) == 1:
                    break
            await asyncio.to_thread(checkpoint, path, rows)
            error_path.unlink(missing_ok=True)

        if group_slots is not None:
            async with group_slots:
                await _run_group()
        else:
            await _run_group()

    await asyncio.gather(*(group(task) for task in tasks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", choices=("live", "extensa"), default="live")
    parser.add_argument("--model", help="Base checkpoint path/ID for --backend live")
    parser.add_argument("--adapter", default=None, help="Optional PEFT LoRA adapter dir attached to --model")
    parser.add_argument("--endpoints", nargs="+")
    parser.add_argument("--per-endpoint-concurrency", type=int, default=1,
                        help="Max concurrent requests per Extensa endpoint (default: 1 for B=1 serve)")
    parser.add_argument("--no-logprobs", action="store_true",
                        help="Omit per-token logprobs/token-ID tracing on --backend extensa "
                             "(enables speculative decoding for headroom/screening; rejected by RLVR)")
    parser.add_argument("--workers", type=int)
    add_toolchain_options(parser)
    parser.add_argument("--rollout-wall", type=float, default=1800)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-prefill-tokens", type=int, default=DEFAULT_MAX_PREFILL_TOKENS)
    parser.add_argument("--max-seq-len", type=int, default=32768)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--probe", type=int, choices=(0, 3, 4), default=4)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--lora-scale", type=float, default=1.0, help="scale already applied to weights")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.max_prefill_tokens, args.max_seq_len, args.group_size,
           args.max_tokens, args.max_turns, args.per_endpoint_concurrency, args.workers or 1) < 1:
        parser.error("limits must be positive")
    tasks = [] if not args.tasks else [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    if args.dry_run:
        print(json.dumps(dict(tasks=len(tasks), backend=args.backend, batch_size=args.batch_size,
                              max_prefill_tokens=args.max_prefill_tokens, max_turns=args.max_turns,
                              adapter=args.adapter, max_rollouts=len(tasks) * args.group_size)))
        return
    if not tasks or not args.output:
        parser.error("provide --tasks and --output")
    if args.no_logprobs and args.backend != "extensa":
        parser.error("--no-logprobs is only supported with --backend extensa")
    if args.backend == "extensa":
        if not args.endpoints:
            parser.error("provide --endpoints")
        endpoints = [url for item in args.endpoints for url in item.split(",")]
        backend = ExtensaBackend(endpoints, args.max_tokens,
                                 per_endpoint_concurrency=args.per_endpoint_concurrency,
                                 include_logprobs=not args.no_logprobs)
    else:
        if not args.model:
            parser.error("provide --model or pass live weights via LiveBackend")
        model, tokenizer = load_live_model_and_tokenizer(
            args.model,
            adapter_path=args.adapter,
            max_seq_len=args.max_seq_len,
            lora_scale=args.lora_scale,
        )
        backend = LiveBackend(
            model,
            tokenizer,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
            max_prefill_tokens=args.max_prefill_tokens,
            verify_left_pad_parity=True,
        )
    runner = SandboxRunner(
        args.workers,
        rollout_wall=args.rollout_wall,
        toolchains=args.toolchains,
        sandbox_venv=args.sandbox_venv,
        allow_container_subproc_fallback=args.allow_container_subproc_fallback,
    )
    try:
        asyncio.run(collect(tasks, backend, runner, args.output, args.group_size,
                            args.probe, args.max_turns, args.lora_scale))
    finally:
        runner.close()


if __name__ == "__main__":
    main()
