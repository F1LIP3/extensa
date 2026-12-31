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
import tempfile
import time
import urllib.request

if __package__:
    from .async_sandbox_runner import SandboxRunner, add_toolchain_options
else:
    from async_sandbox_runner import SandboxRunner, add_toolchain_options


DEFAULT_MAX_TOKENS = 16384


def render(tokenizer, request):
    ids = tokenizer.apply_chat_template(
        request["messages"], tools=request["tools"],
        reasoning_effort=request["reasoning_effort"],
        add_generation_prompt=True, tokenize=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


def parse_assistant(text):
    reasoning, sep, body = text.partition("[/THINK]")
    message = {"role": "assistant", "content": body if sep else text}
    if sep:
        message["reasoning_content"] = reasoning.removeprefix("[THINK]")
    content = message["content"]
    # Tekken and OpenAI-style JSON tool messages.
    try:
        if "[TOOL_CALLS]" in content:
            prefix, *calls = content.split("[TOOL_CALLS]")
            message["content"] = prefix
            message["tool_calls"] = []
            for call in calls:
                name, arguments = call.split("[ARGS]", 1)
                message["tool_calls"].append({"function": {
                    "name": name.strip(), "arguments": json.loads(arguments)}})
        elif content.lstrip().startswith("{"):
            obj = json.loads(content)
            if isinstance(obj.get("tool_calls"), list):
                message.update(tool_calls=obj["tool_calls"], content=obj.get("content") or "")
    except (ValueError, AttributeError):
        message.update(content=content, tool_calls=[])
    return message


class LiveBackend:
    """One inference queue per model. Never update weights during collection."""
    def __init__(self, model, tokenizer, batch_size=32, max_tokens=DEFAULT_MAX_TOKENS):
        if batch_size < 1 or max_tokens < 1:
            raise ValueError("batch_size and max_tokens must be positive")
        self.model, self.tokenizer = model, tokenizer
        self.batch_size, self.max_tokens = batch_size, max_tokens
        self.queue = asyncio.Queue()
        self.worker = None

    async def sample(self, request):
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((render(self.tokenizer, request), future))
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._drain())
        return await future

    async def _drain(self):
        while not self.queue.empty():
            await asyncio.sleep(0.002)
            items = [self.queue.get_nowait() for _ in range(min(self.batch_size, self.queue.qsize()))]
            items = [(p, f) for p, f in items if not f.cancelled()]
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


async def execute_tool(work, call, allowed, index):
    call.setdefault("id", f"{index:09d}")
    call.setdefault("type", "function")
    function = call.get("function", {})
    name = function.get("name")
    args = function.get("arguments", {})
    try:
        if isinstance(args, str):
            args = json.loads(args)
        command = args.get("command") or args.get("cmd")
    except (ValueError, AttributeError):
        command = None
    if name in allowed and isinstance(command, str):
        status, output = await work.run(command)
        content = f"exit {status}\n{output}"
    else:
        content = "Unknown tool or invalid command"
    return dict(role="tool", tool_call_id=call["id"], content=content)


async def rollout(task, backend, runner, max_turns=8, scale=1.0):
    messages = (list(task["messages"]) if "messages" in task
                else [{"role": "user", "content": task["prompt"]}])
    prompt_count = len(messages)
    tools = task.get("tools", [])
    effort = task.get("reasoning_effort", "low")
    kind, harness = task["task_kind"], task.get("harness", "none")
    if (kind not in ("coding", "math", "canary", "tool") or
            harness not in ("pi", "codex", "claude_code", "none") or
            effort not in ("low", "high", "off") or not isinstance(tools, list)):
        raise ValueError("invalid task metadata")
    allowed = {t["function"]["name"] for t in tools}
    request = dict(messages=messages, tools=tools, reasoning_effort=effort)
    include_logprobs = getattr(backend, "include_logprobs", True)
    turns = []
    completion = [] if include_logprobs else None
    logprobs = [] if include_logprobs else None
    with runner.workspace(task) as work:
        for _ in range(max_turns):
            async with asyncio.timeout(work.deadline - time.monotonic()):
                prompt, ids, scores, message, reason = await backend.sample(request)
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
            work.failed = True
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
    return dict(task_id=str(task["task_id"]), task_kind=kind, harness=harness, **request,
                prompt_token_ids=turns[0]["prompt_token_ids"], completion_token_ids=completion,
                rollout_logprobs=logprobs, turns=turns, truncated=reason == "length",
                lora_scale_at_sample=float(scale), **verdict)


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


async def collect(tasks, backend, runner, output, group_size=8, probe=4, max_turns=8, scale=1.0):
    if any(t.get("tools") or t.get("solution_path") or t.get("test_command")
           for t in tasks) and runner.args is None:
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
    parser.add_argument("--model")
    parser.add_argument("--endpoints", nargs="+")
    parser.add_argument("--per-endpoint-concurrency", type=int, default=1,
                        help="Max concurrent requests per Extensa endpoint (default: 1 for B=1 serve)")
    parser.add_argument("--no-logprobs", action="store_true",
                        help="Omit per-token logprobs/token-ID tracing on --backend extensa "
                             "(enables speculative decoding for headroom/screening; rejected by RLVR)")
    parser.add_argument("--workers", type=int)
    add_toolchain_options(parser)
    parser.add_argument("--rollout-wall", type=float, default=1800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--probe", type=int, choices=(0, 3, 4), default=4)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--lora-scale", type=float, default=1.0, help="scale already applied to weights")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.group_size, args.max_tokens, args.max_turns,
           args.per_endpoint_concurrency, args.workers or 1) < 1:
        parser.error("limits must be positive")
    tasks = [] if not args.tasks else [json.loads(line) for line in args.tasks.read_text().splitlines()]
    if args.dry_run:
        print(json.dumps(dict(tasks=len(tasks), backend=args.backend, batch_size=args.batch_size,
                              max_rollouts=len(tasks) * args.group_size)))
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
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", dtype="auto")
        backend = LiveBackend(model, AutoTokenizer.from_pretrained(args.model),
                              args.batch_size, args.max_tokens)
    runner = SandboxRunner(args.workers, rollout_wall=args.rollout_wall,
                           toolchains=args.toolchains, sandbox_venv=args.sandbox_venv)
    try:
        asyncio.run(collect(tasks, backend, runner, args.output, args.group_size,
                            args.probe, args.max_turns, args.lora_scale))
    finally:
        runner.close()


if __name__ == "__main__":
    main()
