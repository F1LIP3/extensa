"""Extensa v05 lean coding-agent LoRA prep, rollout, ALICE training, and Day 6 gate kit.

Target geometry: strictly 40-pair attention-only LoRA on Qwen/Qwen4-35B-A3B
(self_attn.{q,k,v,o}_proj on full-attention layers {3,7,11,15,19,23,27,31,35,39},
r=32, alpha=64, ~6.88M params, ~13.1 MiB BF16). ZERO GDN/shared-expert modules.
"""

__all__ = [
    "BASE_MODEL_ID",
    "FULL_ATTN_LAYERS",
    "ATTN_PROJ_MODULES",
    "LORA_R",
    "LORA_ALPHA",
    "LORA_DROPOUT",
    "TARGET_KL",
    "KL_CEILING",
]

BASE_MODEL_ID = "Qwen/Qwen4-35B-A3B"
FULL_ATTN_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
ATTN_PROJ_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.0
TARGET_KL = 0.006
KL_CEILING = 0.010
