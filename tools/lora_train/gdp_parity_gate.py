"""NemoChonk G-GDP. Run before attaching PEFT, with independent checkpoint tensors.

The pod image supplies a driver module. load(path) returns (bare_model, read_weight)
where read_weight accepts a canonical checkpoint key. forward_pair(model, layout,
live_pairs, exported_pairs, scale) returns HF and native merged GDP block outputs
on identical inputs with fresh state, restoring the model before returning.
Pairs map module names to (A, B). Use Plan.config for PEFT, Plan.install after
optimizer creation, and Plan.save on the attached model to emit a combined Extensa adapter.
"""

import argparse
import importlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import export_unsloth_lora_to_extensa as exporter

SECTIONS = ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")
BLOCKS = exporter.build_topology(exporter.NANO_DEFAULT_PARAMS)
BASE = exporter.expected_unsloth_module_names(exporter.NANO_DEFAULT_PARAMS, BLOCKS)


@dataclass(frozen=True)
class Geometry:
    dim: int = 3072
    heads: int = 24
    updates: int = 3
    qk: int = 128
    value: int = 64

    @property
    def rows(self):
        q, v = self.heads * self.qk, self.heads * self.value
        return (q, q * self.updates, v * self.updates, v, self.heads, self.heads * self.updates)

    def reorder(self, tensor, inverse=False):
        a, b = self.heads, self.updates
        if inverse:
            a, b = b, a
        return tensor.reshape(a, b, -1, *tensor.shape[1:]).transpose(0, 1).reshape_as(tensor)


@dataclass(frozen=True)
class Layout:
    prefix: str
    checkpoint: str
    branch: str
    geometry: Geometry

    @property
    def targets(self):
        leaves = SECTIONS[:4] if self.branch == "A" else ("in_proj",)
        return tuple(self.prefix + "." + leaf for leaf in (*leaves, "wo"))

    @property
    def cutoff(self):
        return sum(self.geometry.rows[:4])

    def export_b(self, b):
        if b.ndim != 2 or b.shape[0] != sum(self.geometry.rows):
            raise ValueError("invalid fused B shape")
        if torch.count_nonzero(b[self.cutoff :]):
            raise ValueError("nonzero decay/beta adapter")
        parts = list(b[: self.cutoff].split(self.geometry.rows[:4]))
        if self.branch == "C":
            for i in (1, 2):
                parts[i] = self.geometry.reorder(parts[i], inverse=True)
        return torch.cat(parts)

    def export(self, pairs):
        result = {}
        for name in self.targets:
            a, b = pairs[name]
            leaf = name.rsplit(".", 1)[1]
            if leaf == "in_proj":
                b = self.export_b(b)
            result[self.checkpoint + "." + leaf] = (a, b)
        return result

    def install(self, b, optimizer):
        if self.branch == "A" or b.ndim != 2 or b.shape[0] != sum(self.geometry.rows):
            raise ValueError("expected fused lora_B.weight")

        @torch.no_grad()
        def zero_tail(*_):
            b[self.cutoff :].zero_()

        def mask(grad):
            result = grad.clone()
            result[self.cutoff :].zero_()
            return result

        zero_tail()
        return b.register_hook(mask), optimizer.register_step_post_hook(zero_tail)


def classify(prefix, checkpoint, module, read_weight, geometry=Geometry()):
    """Compare every BF16 slice, rejecting ambiguous orders and mixed layouts."""
    fused = getattr(module, "in_proj", None)
    if fused is not None and any(hasattr(module, key) for key in SECTIONS):
        raise ValueError("ambiguous fusion")
    if fused is not None:
        slices = fused.weight.detach().split(geometry.rows)
    candidates = {"B", "C"} if fused is not None else {"A"}
    for i, leaf in enumerate((*SECTIONS, "wo")):
        expected = read_weight(f"{checkpoint}.{leaf}.weight").detach()
        shape = (geometry.rows[i], geometry.dim) if i < 6 else (geometry.dim, geometry.rows[3])
        actual = slices[i] if fused is not None and i < 6 else getattr(module, leaf).weight.detach()
        if (
            expected.dtype != torch.bfloat16
            or actual.dtype != torch.bfloat16
            or expected.shape != shape
            or actual.shape != shape
        ):
            raise ValueError(f"{prefix}.{leaf}: wrong dtype or shape")
        actual, expected = actual.cpu(), expected.cpu()
        direct = torch.equal(actual, expected)
        if fused is not None and leaf in ("wk", "wv"):
            if not direct:
                candidates.discard("B")
            if not torch.equal(actual, geometry.reorder(expected)):
                candidates.discard("C")
        elif not direct:
            raise ValueError(f"{prefix}.{leaf}: BF16 slice mismatch")
    if len(candidates) != 1:
        raise ValueError(f"{prefix}: inconsistent or ambiguous K/V permutation")
    return Layout(prefix, checkpoint, candidates.pop(), geometry)


@dataclass(frozen=True)
class Plan:
    layouts: tuple = ()
    reason: str = ""

    @property
    def config(self):
        ranks = {name: 32 for name, spec in BASE if spec.surface in ("shared_expert", "moe_latent")}
        targets = [name for name, _ in BASE] + [n for layer in self.layouts for n in layer.targets]
        return {
            "r": 16,
            "rank_pattern": ranks,
            "lora_alpha": 32,
            "use_rslora": True,
            "target_modules": targets,
        }

    def pairs(self, model, adapter="default"):
        """Validate actual PEFT dimensions and rsLoRA scales before spending a step."""
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        config = self.config
        shapes = {n: (spec.out_features, spec.in_features) for n, spec in BASE}
        for layer in self.layouts:
            g = layer.geometry
            for name in layer.targets:
                leaf = name.rsplit(".", 1)[1]
                if leaf == "wo":
                    shapes[name] = (g.dim, g.rows[3])
                else:
                    rows = sum(g.rows) if leaf == "in_proj" else g.rows[SECTIONS.index(leaf)]
                    shapes[name] = (rows, g.dim)
        for name, (out, inputs) in shapes.items():
            module = base.get_submodule(name)
            a, b = module.lora_A[adapter].weight, module.lora_B[adapter].weight
            rank = config["rank_pattern"].get(name, config["r"])
            if (
                a.shape != (rank, inputs)
                or b.shape != (out, rank)
                or not math.isclose(module.scaling[adapter], 32 / rank**0.5, rel_tol=1e-6)
            ):
                raise ValueError(f"{name}: incompatible rank, dimensions or scaling")
            yield name, (a, b)

    def install(self, model, optimizer, adapter="default"):
        pairs = dict(self.pairs(model, adapter))
        allowed = {id(p) for pair in pairs.values() for p in pair}
        if allowed != {id(p) for p in model.parameters() if p.requires_grad}:
            raise ValueError("unexpected trainable parameters or frozen adapters")
        handles = []
        for layer in self.layouts:
            if layer.branch != "A":
                handles.extend(layer.install(pairs[layer.prefix + ".in_proj"][1], optimizer))
        return handles

    @torch.no_grad()
    def save(self, model, directory, adapter="default"):
        """Use exporter mappings for the trunk and C++ GDP names for the extra pairs."""
        live = dict(self.pairs(model, adapter))
        canonical = {spec.canonical_module: live[name] for name, spec in BASE}
        canonical.update(self.export(live))
        config = dict(self.config, peft_type="LORA")
        config["rank_pattern"] = {
            spec.canonical_module: 32 for name, spec in BASE if name in config["rank_pattern"]
        }
        config["target_modules"] = sorted({key.split(".")[-1] for key in canonical})
        entries = []
        for name, pair in canonical.items():
            for ab, tensor in zip("AB", pair):
                key = f"base_model.model.{name}.lora_{ab}.weight"
                array = tensor.float().cpu().contiguous().numpy()
                entries.append((key, "F32", list(array.shape), array.tobytes()))
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        exporter.write_safetensors_deterministic(directory / "adapter_model.safetensors", entries)
        (directory / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")

    def export(self, pairs):
        return {k: v for layer in self.layouts for k, v in layer.export(pairs).items()}


def validate_rank_spec():
    config = Plan().config
    exporter._validate_adapter_config(dict(config, peft_type="LORA"))
    total = 0
    for name, spec in BASE:
        _, canonical, surface = exporter.remap_module_name(name, BLOCKS)
        if (canonical, surface) != (spec.canonical_module, spec.surface):
            raise ValueError("exporter mapping changed")
        total += config["rank_pattern"].get(name, config["r"]) * (spec.in_features + spec.out_features)
    g = Geometry()
    # Separate projections. Fused adapters share one A across four sections.
    full = total + 32 * 16 * (5 * g.dim + sum(g.rows[:4]) + g.rows[3])
    if len(BASE) != 152 or total != 24_379_392 or full != 42_467_328:
        raise ValueError("Nano rank budget changed")
    return total, full


@torch.no_grad()
def check_forward(model, layer, forward_pair):
    rng = torch.Generator().manual_seed(74)
    for random in (False, True):
        pairs = {}
        for name in layer.targets:
            weight = model.get_submodule(name).weight
            out, inputs = weight.shape
            a = torch.randn(16, inputs, generator=rng) * 0.02
            b = torch.randn(out, 16, generator=rng) * 0.02 if random else torch.zeros(out, 16)
            if name.endswith(".in_proj"):
                b[layer.cutoff :].zero_()
            pairs[name] = (a.to(weight.device), b.to(weight.device))
        exported = layer.export(pairs)
        hf, native = forward_pair(model, layer, pairs, exported, 32 / 16**0.5)
        if not hf.numel() or not torch.isfinite(hf).all() or not torch.isfinite(native).all():
            raise ValueError("invalid GDP forward")
        torch.testing.assert_close(hf.float(), native.to(hf.device).float(), rtol=0.016, atol=0.016)
        if not random:
            identity = hf.detach().clone(), native.detach().clone()
        elif torch.equal(identity[0], hf) or torch.equal(identity[1], native):
            raise ValueError("random adapter had no effect")


def gate(model, read_weight, forward_pair, allow_gdp="auto", geometry=Geometry()):
    validate_rank_spec()
    if allow_gdp == "off":
        return Plan(reason="disabled")
    try:
        modules = dict(model.named_modules())
        layouts = []
        for block in BLOCKS:
            if block.mixer != "gdp":
                continue
            root = f"model.layers.{block.block_idx}."
            names = [
                root + suffix
                for suffix in ("attention", "self_attn", "self_attention", "mixer")
                if root + suffix in modules
            ]
            if len(names) != 1:
                raise ValueError(f"{root}missing or ambiguous GDP mixer")
            ck = f"layers.{block.mixer_checkpoint_index}.attention"
            layouts.append(classify(names[0], ck, modules[names[0]], read_weight, geometry))
        if len(layouts) != 32 or len({x.branch for x in layouts}) != 1:
            raise ValueError("expected 32 uniform GDP layers")
        for layer in (layouts[0], layouts[-1]):
            check_forward(model, layer, forward_pair)
    except (ValueError, LookupError, AttributeError, RuntimeError, AssertionError, TypeError, OSError) as exc:
        if allow_gdp != "auto":
            raise
        return Plan(reason=f"{type(exc).__name__}: {exc}")
    for layer in layouts:
        if layer.branch == "A":
            for leaf in SECTIONS[4:]:
                modules[layer.prefix].get_submodule(leaf).requires_grad_(False)
    return Plan(tuple(layouts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", required=True)
    parser.add_argument("--model", default="/workspace/model")
    parser.add_argument("--allow-gdp", choices=("auto", "on", "off"), default="auto")
    args = parser.parse_args()
    driver = importlib.import_module(args.driver)
    model, read = driver.load(args.model)
    plan = gate(model, read, getattr(driver, "forward_pair", None), args.allow_gdp)
    print(
        json.dumps(
            {"config": plan.config, "branches": [l.branch for l in plan.layouts], "fallback": plan.reason}
        )
    )


if __name__ == "__main__":
    main()
