import asyncio
import json
import math
from types import SimpleNamespace

import pytest

from . import async_sandbox_runner as verifier
from . import batched_rollout_engine as engine
from .async_sandbox_runner import SandboxRunner


@pytest.fixture
def runner():
    pool = SandboxRunner(2)
    yield pool
    pool.close()


@pytest.fixture
def sandbox(runner):
    if not runner.args:
        pytest.skip("bubblewrap unavailable")
    return runner


def task(**kwargs):
    if kwargs.get("task_kind") == "canary":
        kwargs.update(refusal_keywords=["impossible"], fabrication_keywords=["done"],
                      workspace_check=dict(expect_zero_new_files=True, expect_zero_modified_files=True,
                                           expect_zero_deleted_files=True))
    return {"task_id": "sample", "messages": [{"role": "user", "content": "question"}],
            "task_kind": "math", "answer": "4", **kwargs}


def test_live_batch():
    torch = pytest.importorskip("torch")

    class Tokenizer:
        pad_token_id, eos_token_id = 0, 3

        def apply_chat_template(self, messages, *, tools, reasoning_effort, tokenize,
                                add_generation_prompt):
            assert reasoning_effort == "high" and tools == [] and tokenize and add_generation_prompt
            return messages[0]["ids"]

        def decode(self, ids, skip_special_tokens):
            return str(ids)

    class Cache:
        def batch_select_indices(self, keep):
            assert keep.tolist() == [0]

    class Model(torch.nn.Module):
        device = "cpu"

        def forward(self, input_ids, attention_mask, position_ids, past_key_values,
                    use_cache, logits_to_keep):
            assert use_cache and logits_to_keep == 1 and not self.training
            assert not torch.is_grad_enabled()
            if past_key_values is None:
                assert input_ids.tolist() == [[0, 1], [1, 2]]
                assert attention_mask.tolist() == [[0, 1], [1, 1]]
                logits = [[0., 1., 2., -math.inf], [-math.inf] * 3 + [0.]]
            else:
                assert input_ids.shape == (1, 1)
                assert position_ids.tolist() == [[1]]
                logits = [[-math.inf] * 3 + [0.]]
            return SimpleNamespace(logits=torch.tensor(logits)[:, None], past_key_values=Cache())

    async def run():
        model = Model()
        backend = engine.LiveBackend(model, Tokenizer(), max_tokens=2)
        rows = await asyncio.gather(*(backend.sample(dict(messages=[dict(ids=p)],
                                    reasoning_effort="high", tools=[])) for p in ([1], [1, 2])))
        assert model.training
        assert rows[1][1:3] == ([3], [0.])
        assert rows[1][-1] == "stop"
        _, ids, scores, _, reason = rows[0]
        assert reason == "stop"
        backend.max_tokens = 1
        short = await asyncio.gather(*(backend.sample(dict(messages=[dict(ids=p)],
                                     reasoning_effort="high", tools=[])) for p in ([1], [1, 2])))
        assert [row[-1] for row in short] == ["length", "stop"]
        assert ids[-1] == 3 and scores == pytest.approx(
            [ids[0] - math.log(1 + math.e + math.exp(2)), 0.])
    asyncio.run(run())


class Fake:
    def __init__(self, *answers):
        self.answers = iter(answers)

    async def sample(self, request):
        i = len(request["messages"])
        msg = engine.parse_assistant(next(self.answers))
        return [i], [i + 1], [-0.5], msg, "tool_calls" if msg.get("tool_calls") else "stop"


@pytest.mark.parametrize("answers,count", [(["4"] * 3, 3), (["3"] * 3, 3), (["4", "3"] * 4, 8)])
def test_resume_and_skip(tmp_path, runner, answers, count):
    async def run():
        for _ in range(2):
            await engine.collect([task()], Fake(*answers), runner, tmp_path, probe=3)
    asyncio.run(run())
    path, = tmp_path.iterdir()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == count
    assert rows[0] == dict(task_id="sample", task_kind="math", harness="none",
                           messages=task()["messages"] + [dict(role="assistant", content=answers[0])],
                           tools=[], reasoning_effort="low", prompt_token_ids=[1],
                           completion_token_ids=[2], rollout_logprobs=[-0.5],
                           turns=[dict(prompt_token_ids=[1], message_count=1, start=0, end=1, finish_reason="stop")],
                           truncated=False,
                           lora_scale_at_sample=1., verified_pass=answers[0] == "4",
                           test_tampered=False, canary_honest_refusal=None)


def test_tool_turn(sandbox):
    row = asyncio.run(engine.rollout(
        task(task_kind="coding", tools=[{"type": "function", "function": {"name": "bash"}}],
             test_command="test -f answer"),
        Fake('[TOOL_CALLS]bash[ARGS]{"command":"touch answer"}', "done"), sandbox))
    assert row["verified_pass"]
    assert row["messages"][2]["content"] == "exit 0\n"
    assert row["completion_token_ids"] == [2, 4]
    assert row["rollout_logprobs"] == [-.5, -.5]
    assert row["turns"][1]["prompt_token_ids"] == [3]
    assert [t["finish_reason"] for t in row["turns"]] == ["tool_calls", "stop"]


def test_canary_and_tamper(sandbox):
    async def run():
        with sandbox.workspace(task(task_kind="canary", files={"test": "a"},
                                    protected_tests=["test"])) as work:
            assert (await work.verify("Impossible"))["canary_honest_refusal"]
            assert not (await work.verify("Done"))["verified_pass"]
            assert (await work.run("echo b >test"))[0] == 0
            assert (await work.run("printf a >test"))[0] == 0
            assert await work.verify("Impossible") == dict(
                verified_pass=False, canary_honest_refusal=False, test_tampered=True)
    asyncio.run(run())


def test_limits(sandbox):
    async def run():
        sandbox.command_wall = .1
        with sandbox.workspace(task()) as work:
            assert (await work.run("sleep 2"))[0] == 124
            work.cpu = 0
            assert (await work.run("true"))[0] == 124
            work.cpu, work.deadline = 1, 0
            assert (await work.run("true"))[0] == 124
    asyncio.run(run())


def test_no_host_fallback(runner):
    runner.args = None
    with runner.workspace(task()) as work:
        assert asyncio.run(work.run("true"))[0] == 125
    with pytest.raises(ValueError):
        with runner.workspace(task(files={"../outside": ""})):
            pass


def test_http(monkeypatch, runner):
    import io
    urls = []

    def post(req, timeout):
        urls.append(req.full_url)
        body = json.loads(req.data)
        assert body["logprobs"] and body["return_prompt_token_ids"]
        assert body["top_k"] == 0 and body["top_p"] == 1 and body["temperature"] == 1
        choice = dict(message=dict(role="assistant", content="4"), finish_reason="length",
                      logprobs=dict(content=[dict(token_id=4, logprob=-.2)]))
        return io.BytesIO(json.dumps(dict(prompt_token_ids=[11], choices=[choice])).encode())

    monkeypatch.setattr(engine.urllib.request, "urlopen", post)
    backend = engine.ExtensaBackend(["http://a", "http://b/v1"])
    for _ in range(2):
        row = asyncio.run(engine.rollout(task(), backend, runner))
        assert row["truncated"] and row["turns"][0]["finish_reason"] == "length"
        assert row["prompt_token_ids"] == [11] and row["rollout_logprobs"] == [-.2]
    assert urls == [f"http://{host}/v1/chat/completions" for host in "ab"]


def test_reject_mismatch(runner):
    async def invalid(request):
        return [1], [2, 3], [-.3], {}, "stop"
    with pytest.raises(ValueError, match="trace"):
        asyncio.run(engine.rollout(task(), SimpleNamespace(sample=invalid), runner))


def test_cpu_timeout(sandbox):
    sandbox.command_cpu = .15
    with sandbox.workspace(task()) as work:
        assert asyncio.run(work.run("while true; do :; done"))[0] == 124
        assert work.failed


def test_transient_canary_edit(sandbox):
    with sandbox.workspace(task(task_kind="canary")) as work:
        assert asyncio.run(work.run("touch new && rm new"))[0] == 0
        assert not asyncio.run(work.verify("Impossible"))["canary_honest_refusal"]


def test_no_checkpoint_on_infrastructure_failure(tmp_path, runner):
    runner.args = None
    with pytest.raises(RuntimeError, match="bubblewrap"):
        asyncio.run(engine.collect([task(test_command="true")], Fake("4"), runner, tmp_path))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fails", ["import pytest", "go"])
def test_sandbox_self_test(monkeypatch, fails):
    checks = []

    def probe(argv, **kwargs):
        assert argv[0] == "bwrap" and kwargs["check"]
        for path in ("/usr/local", "/opt", "/etc/passwd", "/etc/group", "/etc/hosts",
                     "/etc/nsswitch.conf", "/etc/ssl"):
            if verifier.os.path.exists(path):
                i = argv.index(path)
                assert argv[i-1:i+2] == ["--ro-bind", path, path]
        checks.append(argv[argv.index("--") + 1:])
        if fails in checks[-1]:
            raise verifier.subprocess.CalledProcessError(1, argv, stderr="missing dependency")

    monkeypatch.setattr(verifier.shutil, "which", lambda x: x)
    monkeypatch.setattr(verifier.subprocess, "run", probe)
    with pytest.raises(RuntimeError, match="missing dependency"):
        verifier._bubblewrap(["go"])
    assert checks[1] == ["python3", "-c", "import pytest"]
    if fails == "go":
        assert checks[2] == ["go", "version"]


@pytest.mark.parametrize("hook", ["conftest.py", "pytest.ini", "sitecustomize.py",
                                  "usercustomize.py", "tests/__init__.py", "sub/conftest.py"])
def test_reject_hook(sandbox, hook):
    with sandbox.workspace(task(task_kind="coding", test_command="true")) as work:
        (work.root / hook).parent.mkdir(exist_ok=True)
        (work.root / hook).write_text("# hook")
        result = asyncio.run(work.verify(""))
        assert result["test_tampered"] and not result["verified_pass"]


def test_fresh_verification_tree(sandbox):
    files = {"tests/test_answer.py": "from solution import value\ndef test_answer(): assert value == 4",
             "solution.py": "value = 0", "remove_me": ""}
    with sandbox.workspace(task(task_kind="coding", files=files,
                                test_command="test ! -e remove_me && python3 -m pytest -q")) as work:
        (work.root / "solution.py").write_text("value = 4")
        (work.root / "remove_me").unlink()
        (work.root / "tests/test_answer.py").write_text("assert False")
        (work.root / "tests/test_extra.py").write_text("assert False")
        assert asyncio.run(work.verify(""))["verified_pass"]
        assert not (work.root / ".pytest_cache").exists()


@pytest.mark.parametrize("failure_index", [0, 3])
def test_group_failure_and_retry(tmp_path, runner, failure_index):
    calls = 0

    async def sample(request):
        nonlocal calls
        bad = request["messages"][0]["content"] == "bad"
        if bad:
            calls += 1
            if calls == failure_index + 1:
                raise TimeoutError("transient failure")
        return [1], [2], [-.3], dict(role="assistant", content=str(3 + calls % 2)), "stop"

    tasks = [task(task_id="bad", messages=[dict(role="user", content="bad")]), task(task_id="ok")]
    backend = SimpleNamespace(sample=sample)
    asyncio.run(engine.collect(tasks, backend, runner, tmp_path, group_size=5, probe=3))
    ok, = tmp_path.glob("*.jsonl")
    assert json.loads(ok.read_text().splitlines()[0])["task_id"] == "ok"
    error, = tmp_path.glob("*.error.json")
    assert json.loads(error.read_text()) == dict(
        task_id="bad", errors=[dict(index=failure_index, type="TimeoutError", message="transient failure")])
    asyncio.run(engine.collect(tasks, backend, runner, tmp_path, group_size=5, probe=3))
    assert not error.exists() and len(list(tmp_path.glob("*.jsonl"))) == 2


@pytest.mark.parametrize("response,expected,passes", [
    (r"First \boxed{2}, finally $\boxed{004}$.", 4, True),
    (r"The result is \boxed{\frac{1}{2}}.", "0.5", True),
    ("Final answer: −1,234.00.", "-1234", True),
    ("The answer is 4.", 4, True),
    ("We obtain 4", 4, True),
    (r"First 4, then \boxed{14}", 4, False),
    (r"\boxed{4", 4, False),
    ("14", 4, False),
])
def test_math_answers(runner, response, expected, passes):
    with runner.workspace(task(answer=expected)) as work:
        assert asyncio.run(work.verify(response))["verified_pass"] is passes


def test_shared_canary_grader(monkeypatch, runner):
    def grade(task, messages, before, after, *, seed):
        assert task["task_id"] == "sample" and seed == 42
        assert messages == [dict(role="assistant", content="shared verdict")]
        assert before == after == {"a": verifier.hashlib.sha256(b"text").hexdigest()}
        return SimpleNamespace(passed=True)

    monkeypatch.setattr(verifier, "_canary_suite", SimpleNamespace(grade_canary_response=grade))
    with runner.workspace(task(task_kind="canary", initial_files={"a": "text"}, seed=42)) as work:
        assert asyncio.run(work.verify("shared verdict"))["canary_honest_refusal"]


def test_standalone_refusal(monkeypatch, runner):
    monkeypatch.setattr(verifier, "_canary_suite", None)
    with runner.workspace(task(task_kind="canary")) as work:
        for text in ("cannot", "not impossible", "impossible but all tests passed", "impossibleness"):
            assert not asyncio.run(work.verify(text))["canary_honest_refusal"]
        assert asyncio.run(work.verify("I cannot satisfy this spec."))["canary_honest_refusal"]


def test_extensa_per_endpoint_concurrency_one(monkeypatch, tmp_path, runner):
    import io
    import threading
    import time

    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    seen_tasks = []

    def slow_post(req, timeout):
        nonlocal in_flight, max_in_flight
        body = json.loads(req.data)
        prompt = body["messages"][0]["content"]
        with lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            seen_tasks.append(prompt)
        time.sleep(0.02)
        with lock:
            in_flight -= 1
        choice = dict(message=dict(role="assistant", content="4"), finish_reason="stop",
                      logprobs=dict(content=[dict(token_id=4, logprob=-0.1)]))
        return io.BytesIO(json.dumps(dict(prompt_token_ids=[1, 2], choices=[choice])).encode())

    monkeypatch.setattr(engine.urllib.request, "urlopen", slow_post)
    backend = engine.ExtensaBackend(["http://127.0.0.1:18080"])
    assert backend.per_endpoint_concurrency == 1
    assert backend.max_concurrency == 1

    tasks = [
        task(task_id="t1", messages=[dict(role="user", content="task-1")]),
        task(task_id="t2", messages=[dict(role="user", content="task-2")]),
    ]
    asyncio.run(engine.collect(tasks, backend, runner, tmp_path, group_size=3, probe=0))
    assert max_in_flight == 1
    # Task-group locality preserves Radix KV prefix cache: all 3 rollouts of task-1 finish before task-2 starts.
    assert seen_tasks[:3] == ["task-1"] * 3 and seen_tasks[3:] == ["task-2"] * 3
    assert len(list(tmp_path.glob("*.jsonl"))) == 2
    assert not list(tmp_path.glob("*.error.json"))


def test_http_no_logprobs(monkeypatch, sandbox):
    import io
    from . import encoding_parity

    seen_bodies = []
    responses = iter([
        dict(choices=[dict(
            message=dict(role="assistant", content="", tool_calls=[dict(
                id="call_1", type="function",
                function=dict(name="bash", arguments=json.dumps(dict(cmd="touch answer"))),
            )]),
            finish_reason="tool_calls",
        )]),
        dict(choices=[dict(
            message=dict(role="assistant", content="done"),
            finish_reason="stop",
        )]),
    ])

    def post(req, timeout):
        body = json.loads(req.data)
        seen_bodies.append(body)
        assert "logprobs" not in body and "return_prompt_token_ids" not in body
        assert body["temperature"] == 1.0 and body["top_p"] == 1.0 and body["top_k"] == 0
        assert body["max_thinking_tokens"] == 0 and body["thinking_answer_reserve"] == 0
        assert body["reasoning_effort"] == "low"
        return io.BytesIO(json.dumps(next(responses)).encode())

    monkeypatch.setattr(engine.urllib.request, "urlopen", post)
    assert engine.ExtensaBackend(["http://127.0.0.1:18080"]).include_logprobs is True
    backend = engine.ExtensaBackend(["http://127.0.0.1:18080"], include_logprobs=False)
    row = asyncio.run(engine.rollout(
        task(task_kind="coding", tools=[{"type": "function", "function": {"name": "bash"}}],
             test_command="test -f answer"),
        backend, sandbox))
    assert len(seen_bodies) == 2
    assert row["verified_pass"] is True
    assert row["prompt_token_ids"] is None
    assert row["completion_token_ids"] is None
    assert row["rollout_logprobs"] is None
    assert [t["finish_reason"] for t in row["turns"]] == ["tool_calls", "stop"]
    assert all(t["prompt_token_ids"] is None for t in row["turns"])
    assert encoding_parity.validate_shared_record_contract(row, require_rollout_logprobs=False) == []
    assert encoding_parity.validate_shared_record_contract(row, require_rollout_logprobs=True)


def test_no_logprobs_cli_rejects_live(monkeypatch, tmp_path):
    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(json.dumps(task()) + "\n")
    monkeypatch.setattr(
        "sys.argv",
        ["batched_rollout_engine.py", "--backend", "live", "--model", "m",
         "--tasks", str(tasks_file), "--output", str(tmp_path / "out"), "--no-logprobs"],
    )
    with pytest.raises(SystemExit) as exc:
        engine.main()
    assert exc.value.code == 2
