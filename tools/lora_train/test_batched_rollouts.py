import asyncio
import json
import math
from types import SimpleNamespace

import pytest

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
    return dict(task_id="sample", messages=[{"role": "user", "content": "question"}],
                **{"task_kind": "math", "answer": "4", **kwargs})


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
        _, ids, scores, _ = rows[0]
        assert ids[-1] == 3 and scores == pytest.approx(
            [ids[0] - math.log(1 + math.e + math.exp(2)), 0.])
    asyncio.run(run())


class Fake:
    def __init__(self, *answers):
        self.answers = iter(answers)

    async def sample(self, request):
        i = len(request["messages"])
        return [i], [i + 1], [-0.5], engine.parse_assistant(next(self.answers))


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
                           turns=[dict(prompt_token_ids=[1], message_count=1, start=0, end=1)],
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
        choice = dict(message=dict(role="assistant", content="4"),
                      logprobs=dict(content=[dict(token_id=4, logprob=-.2)]))
        return io.BytesIO(json.dumps(dict(prompt_token_ids=[11], choices=[choice])).encode())

    monkeypatch.setattr(engine.urllib.request, "urlopen", post)
    backend = engine.ExtensaBackend(["http://a", "http://b/v1"])
    for _ in range(2):
        row = asyncio.run(engine.rollout(task(), backend, runner))
        assert row["prompt_token_ids"] == [11] and row["rollout_logprobs"] == [-.2]
    assert urls == [f"http://{host}/v1/chat/completions" for host in "ab"]


def test_reject_mismatch(runner):
    async def invalid(request):
        return [1], [2, 3], [-.3], {}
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
