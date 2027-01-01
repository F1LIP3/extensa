"""Continuous-batching identity: C=1 sequential vs ragged C=8 concurrent must agree.

Rows are dicts {"tokens": [...], "top_logprobs": [{token: logprob, ...}, ...]} per request,
or raw dump-logits rows. KLD over top-k logprobs renormalises both sides on the union
support, with a floor for tokens missing from one side.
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


def kl_logits(p_logits: Sequence[float], q_logits: Sequence[float]) -> float:
    mp, mq = max(p_logits), max(q_logits)
    ep = [math.exp(x - mp) for x in p_logits]
    eq = [math.exp(x - mq) for x in q_logits]
    zp, zq = sum(ep), sum(eq)
    return max(0.0, sum((e / zp) * ((a - mp - math.log(zp)) - (b - mq - math.log(zq)))
                        for e, a, b in zip(ep, p_logits, q_logits)))


def kl_top(p: Dict[str, float], q: Dict[str, float], floor: float = -30.0) -> float:
    keys = sorted(set(p) | set(q))
    return kl_logits([p.get(k, floor) for k in keys], [q.get(k, floor) for k in keys])


def read_f32_rows(path: str, vocab: int) -> List[List[float]]:
    data = array.array("f")
    with open(path, "rb") as fh:
        data.frombytes(fh.read())
    if len(data) % vocab:
        raise ValueError(f"{path}: not a whole number of {vocab}-wide rows")
    return [list(data[i:i + vocab]) for i in range(0, len(data), vocab)]


def compare_logit_rows(ref: List[List[float]], cand: List[List[float]]) -> Dict[str, object]:
    if len(ref) != len(cand):
        raise ValueError(f"row count mismatch {len(ref)} vs {len(cand)}")
    kls = [kl_logits(a, b) for a, b in zip(ref, cand)]
    same = sum(a.index(max(a)) == b.index(max(b)) for a, b in zip(ref, cand))
    return _verdict(kls, same, len(ref))


def compare_requests(ref: List[Dict], cand: List[Dict]) -> Dict[str, object]:
    kls: List[float] = []
    same = total = 0
    for r, c in zip(ref, cand, strict=True):
        n = max(len(r["tokens"]), len(c["tokens"]))
        total += n
        same += sum(1 for a, b in zip(r["tokens"], c["tokens"]) if a == b)
        kls += [kl_top(p, q) for p, q in zip(r.get("top_logprobs", []), c.get("top_logprobs", []))]
    return _verdict(kls, same, total)


def _verdict(kls: List[float], same: int, total: int) -> Dict[str, object]:
    mean_kld = sum(kls) / len(kls) if kls else 0.0
    parity = 100.0 * same / total if total else 100.0
    return {"mean_kld": mean_kld, "max_kld": max(kls, default=0.0), "token_parity_pct": round(parity, 3),
            "pass": mean_kld <= KLD_MAX and parity >= TOKEN_PARITY_MIN}


def openai_fetch(base_url: str, model: str = "extensa", top_logprobs: int = 5) -> Callable:
    def fetch(prompt: str, max_tokens: int) -> Dict:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_tokens": max_tokens, "logprobs": True, "top_logprobs": top_logprobs}
        req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            content = json.load(resp)["choices"][0]["logprobs"]["content"]
        return {"tokens": [t["token"] for t in content],
                "top_logprobs": [{x["token"]: x["logprob"] for x in t["top_logprobs"]} for t in content]}
    return fetch


def run_server_identity(prompts: List[str], fetch: Callable, concurrency: int = 8,
                        max_tokens: Optional[List[int]] = None) -> Dict[str, object]:
    """C=1 sequential reference, then the same requests concurrently with ragged lengths."""
    lengths = max_tokens or [32 + 17 * (i % 5) for i in range(len(prompts))]
    ref = [fetch(p, n) for p, n in zip(prompts, lengths)]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        cand = list(pool.map(fetch, prompts, lengths))
    return {"concurrency": concurrency, "requests": len(prompts), **compare_requests(ref, cand)}
