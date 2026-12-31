"""Warm-volume GDP and one-step smoke driver. Training runs via the lane CLIs.

The default forward probe compares the live HF projections with a PyTorch
reference of the Extensa BF16 merge and row layout, not a native engine run.
"""
import json
import os
from pathlib import Path


def load(path):
    # P0-5: keep ~63 GB Unsloth NemoChonk cache on /workspace (never 80 GB container disk!).
    os.environ.setdefault("UNSLOTH_MXFP4_KEEP_PACKED", "1")
    os.environ.setdefault("UNSLOTH_NEMOCHONK_CACHE", "/workspace/unsloth_nemochonk_cache")
    os.environ.setdefault("UNSLOTH_GC_KEEP_MAX_GB", "8")
    import torch
    from safetensors import safe_open
    from unsloth import FastLanguageModel

    root = Path(path)
    shards = {}
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for name in source.keys():  # noqa: SIM118 - safe_open handles are not iterable
                if ".attention." in name:
                    if name in shards:
                        raise ValueError(f"duplicate checkpoint weight {name}")
                    shards[name] = shard
    if not shards:
        raise FileNotFoundError("missing canonical Nano checkpoint shards")

    def read(name):
        with safe_open(shards[name], framework="pt", device="cpu") as source:
            return source.get_tensor(name)

    model, tokenizer = FastLanguageModel.from_pretrained(
        str(root), max_seq_length=2048, dtype=torch.bfloat16, load_in_4bit=False)
    model._extensa_tokenizer = tokenizer
    model._extensa_read = read
    return model, read


def forward_pair(model, layout, live_pairs, exported_pairs, scale):
    """Compare every adapted projection on identical deterministic inputs."""
    import torch
    from torch.nn import functional as F

    from tools.lora_train.gdp_parity_gate import SECTIONS

    left, right = [], []
    rng = torch.Generator().manual_seed(7)
    for name, (a, b) in live_pairs.items():
        leaf = name.rsplit(".", 1)[1]
        x = torch.randn(4, a.shape[1], generator=rng).to(a.device, torch.bfloat16)
        actual = model.get_submodule(name)(x).float() + scale * F.linear(F.linear(x.float(), a), b)
        ea, eb = exported_pairs[layout.checkpoint + "." + leaf]
        fused = leaf == "in_proj"
        sections = SECTIONS[:4] if fused else (leaf,)
        chunks = eb.split(layout.geometry.rows[:4]) if fused else (eb,)
        for key, part, value in zip(sections, chunks, actual[:, :layout.cutoff].split(layout.geometry.rows[:4], dim=1)
                                    if fused else (actual,), strict=True):
            base = model._extensa_read(f"{layout.checkpoint}.{key}.weight").to(a.device)
            merged = base.float() + scale * (part @ ea)
            if key in ("wk", "wv"):
                merged = layout.geometry.reorder(merged)
                if layout.branch != "C":
                    value = layout.geometry.reorder(value.T).T
            left.append(value.cpu())
            right.append(F.linear(x, merged.bfloat16()).float().cpu())
    return torch.cat(left, 1), torch.cat(right, 1)


def smoke(model, plan, path):
    import torch
    from peft import LoraConfig, get_peft_model
    from tools.lora_train.encoding_parity import encode_record_for_training
    from tools.lora_train.run_rlvr_round import (
        enable_gradient_checkpointing_on_model,
        _extract_backbone_hidden,
        _get_lm_head_weight,
    )
    from tools.lora_train.run_unsloth_sft import chunked_weighted_sft_ce_loss

    with path.open() as records:
        row = json.loads(next(records))
    encoded = encode_record_for_training(
        model._extensa_tokenizer,
        row,
        max_seq_len=2048,
        require_served_prompt_ids=True,
        skip_overlong_turns=False,
    )
    if not encoded:
        raise ValueError("G-ENC smoke record produced 0 sequences")
    tokens = encoded[0]
    torch.backends.cuda.enable_cudnn_sdp(False)
    model = get_peft_model(model, LoraConfig(**plan.config, task_type="CAUSAL_LM"))
    enable_gradient_checkpointing_on_model(model)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=0)
    plan.install(model, optimizer)
    ids = torch.tensor([tokens.input_ids], device=model.device)
    mask = torch.tensor([tokens.assistant_mask], device=model.device, dtype=torch.bool)
    labels = ids.masked_fill(~mask, -100)
    # P1-11: chunked FP32 lm_head avoids [1, 2048, 262144] full-vocab spike during smoke!
    hidden = _extract_backbone_hidden(model, ids)[:, :-1, :]
    lm_head_w = _get_lm_head_weight(model).detach()
    loss = chunked_weighted_sft_ce_loss(
        hidden,
        lm_head_w,
        labels[:, 1:],
        torch.ones((1,), dtype=torch.float32, device=model.device),
    )
    if not torch.isfinite(loss):
        raise ValueError("G-NAN loss")
    loss.backward()
    if not any(p.grad is not None for p in params):
        raise ValueError("G-NAN missing gradients")
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
