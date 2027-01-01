"""Continuous-batching identity: C=1 sequential vs ragged C=8 concurrent must agree.

Requests are dicts {"tokens": [...], "logprobs": [...], "top_logprobs": [{token: lp}, ...]}.
`extensa serve` returns each sampled token's logprob with empty `top_logprobs`, so KLD is
measured on an exact coarsening of both distributions: the tokens whose logprobs both sides
report, plus one "rest" bucket. Coarsening never increases KL, so the result is a lower
bound on the true KLD. Raw dump-logits rows give the exact full-vocabulary KLD.
Every malformed input fails closed: empty dumps, missing tokens or logprobs, NaN/Inf.
"""

from __future__ import annotations

import array
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence

KLD_MAX = 1e-3
TOKEN_PARITY_MIN = 99.5
LOGPROB_MAX = 1e-6  # log p <= 0; allow float noise only


class IdentityError(ValueError):
    """Input cannot prove identity; callers must treat it as a failure."""


def _finite(values: Sequence[float], what: str) -> None:
    if not values:
        raise IdentityError(f"{what}: empty")
    if not all(math.isfinite(v) for v in values):
        raise IdentityError(f"{what}: NaN/Inf")


def kl_logits(p_logits: Sequence[float], q_logits: Sequence[float]) -> float:
    _finite(p_logits, "reference logits")
    _finite(q_logits, "candidate logits")
    if len(p_logits) != len(q_logits):
        raise IdentityError(f"logit width mismatch {len(p_logits)} vs {len(q_logits)}")
    mp, mq = max(p_logits), max(q_logits)
    ep = [math.exp(x - mp) for x in p_logits]
    eq = [math.exp(x - mq) for x in q_logits]
    zp, zq = sum(ep), sum(eq)
    return max(0.0, sum((e / zp) * ((a - mp - math.log(zp)) - (b - mq - math.log(zq)))
                        for e, a, b in zip(ep, p_logits, q_logits)))


def check_logprobs(step: Dict[str, float], what: str) -> None:
    """Fail closed on impossible log-probabilities: non-finite, positive, or mass > 1."""
    values = list(step.values())
    _finite(values, what)
    if any(v > LOGPROB_MAX for v in values):
        raise IdentityError(f"{what}: positive logprob {max(values)}")
    if sum(math.exp(v) for v in values) > 1.0 + 1e-4:
        raise IdentityError(f"{what}: probabilities sum above 1")


def kl_coarse(p: Dict[str, float], q: Dict[str, float]) -> float:
    """KL over {shared reported tokens} + {rest}, from logprobs only (a lower bound)."""
    check_logprobs(p, "reference logprobs")
    check_logprobs(q, "candidate logprobs")
    keys = sorted(set(p) & set(q))
    if not keys:
        raise IdentityError("no shared logprob support")
    pp = [math.exp(p[k]) for k in keys]
    qq = [math.exp(q[k]) for k in keys]
    p_rest, q_rest = max(0.0, 1.0 - sum(pp)), max(0.0, 1.0 - sum(qq))
    kl = sum(a * math.log(a / b) for a, b in zip(pp, qq) if a > 0)
    if p_rest > 1e-12:
        kl += p_rest * math.log(p_rest / max(q_rest, 1e-300))
    return max(0.0, kl)


def read_f32_rows(path: str, vocab: int) -> List[List[float]]:
    if vocab <= 0:
        raise IdentityError("vocab must be positive")
    data = array.array("f")
    with open(path, "rb") as fh:
        data.frombytes(fh.read())
    if not data:
        raise IdentityError(f"{path}: empty dump")
    if len(data) % vocab:
        raise IdentityError(f"{path}: not a whole number of {vocab}-wide rows")
    return [list(data[i:i + vocab]) for i in range(0, len(data), vocab)]


def compare_logit_rows(ref: List[List[float]], cand: List[List[float]]) -> Dict[str, object]:
    if not ref or not cand:
        raise IdentityError("empty logits dump")
    if len(ref) != len(cand):
        raise IdentityError(f"row count mismatch {len(ref)} vs {len(cand)}")
    kls = [kl_logits(a, b) for a, b in zip(ref, cand)]
    same = sum(a.index(max(a)) == b.index(max(b)) for a, b in zip(ref, cand))
    return _verdict(kls, same, len(ref), "full_vocab")


def _steps(req: Dict, idx: int) -> List[Dict[str, float]]:
    """Per-step logprob dicts: top_logprobs when present, else {token: sampled logprob}."""
    tokens = req.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        raise IdentityError(f"request {idx}: no tokens")
    if any(t is None or t == "" for t in tokens):
        raise IdentityError(f"request {idx}: missing token id")
    tops = req.get("top_logprobs") or []
    lps = req.get("logprobs") or []
    steps = []
    for i, tok in enumerate(tokens):
        step = dict(tops[i]) if i < len(tops) and tops[i] else {}
        if i < len(lps) and lps[i] is not None:
            sampled = float(lps[i])  # validated on its own: setdefault must not hide a bad value
            check_logprobs({str(tok): sampled}, f"request {idx} step {i} sampled logprob")
            step.setdefault(str(tok), sampled)
        if not step:
            raise IdentityError(f"request {idx}: step {i} has no logprobs")
        check_logprobs(step, f"request {idx} step {i}")
        steps.append(step)
    return steps


def compare_requests(ref: List[Dict], cand: List[Dict]) -> Dict[str, object]:
    if not ref or len(ref) != len(cand):
        raise IdentityError(f"request count mismatch {len(ref)} vs {len(cand)}")
    kls: List[float] = []
    same = total = 0
    for idx, (r, c) in enumerate(zip(ref, cand)):
        rs, cs = _steps(r, idx), _steps(c, idx)
        total += max(len(r["tokens"]), len(c["tokens"]))
        for a, b, ps, qs in zip(r["tokens"], c["tokens"], rs, cs):
            if a != b:
                break  # after a greedy divergence the contexts differ; parity carries it
            same += 1
            kls.append(kl_coarse(ps, qs))
    return _verdict(kls, same, total, "coarse_logprob_lower_bound")


def _verdict(kls: List[float], same: int, total: int, method: str) -> Dict[str, object]:
    if not kls or total == 0:
        return {"mean_kld": None, "max_kld": None, "token_parity_pct": 0.0, "kld_method": method,
                "pass": False, "reason": "no comparable tokens"}
    mean_kld = sum(kls) / len(kls)
    parity = 100.0 * same / total
    return {"mean_kld": mean_kld, "max_kld": max(kls), "token_parity_pct": round(parity, 3),
            "kld_method": method, "pass": mean_kld <= KLD_MAX and parity >= TOKEN_PARITY_MIN}


def parse_chat_logprobs(payload: Dict) -> Dict:
    """OpenAI chat response -> request dict; token ids when the server provides them."""
    try:
        content = payload["choices"][0]["logprobs"]["content"]
    except (KeyError, IndexError, TypeError) as err:
        raise IdentityError("response has no logprobs.content") from err
    if not content:
        raise IdentityError("response has empty logprobs.content")
    for i, t in enumerate(content):
        if not isinstance(t, dict) or t.get("token_id", t.get("token")) in (None, ""):
            raise IdentityError(f"logprobs.content[{i}] has no token_id or token")
        if t.get("logprob") is None:
            raise IdentityError(f"logprobs.content[{i}] has no logprob")
    try:
        return {"tokens": [t.get("token_id", t.get("token")) for t in content],
                "logprobs": [float(t["logprob"]) for t in content],
                "top_logprobs": [{str(x.get("token_id", x["token"])): float(x["logprob"])
                                  for x in t.get("top_logprobs") or []} for t in content]}
    except (KeyError, TypeError, ValueError, AttributeError) as err:
        raise IdentityError(f"malformed top_logprobs entry: {err}") from err


def openai_fetch(base_url: str, model: str = "extensa", top_logprobs: int = 5) -> Callable:
    def fetch(prompt: str, max_tokens: int) -> Dict:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_tokens": max_tokens, "logprobs": True, "top_logprobs": top_logprobs}
        req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return parse_chat_logprobs(json.load(resp))
    return fetch


def run_server_identity(prompts: List[str], fetch: Callable, concurrency: int = 8,
                        max_tokens: Optional[List[int]] = None) -> Dict[str, object]:
    """C=1 sequential reference, then the same requests concurrently with ragged lengths."""
    if not prompts:
        raise IdentityError("no prompts")
    lengths = max_tokens or [32 + 17 * (i % 5) for i in range(len(prompts))]
    ref = [fetch(p, n) for p, n in zip(prompts, lengths)]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        cand = list(pool.map(fetch, prompts, lengths))
    return {"concurrency": concurrency, "requests": len(prompts), **compare_requests(ref, cand)}
