// Mistral 5 config, checkpoint key map, CPU weight transforms and memory plan. CPU-only and offline.
//
// Standalone:
//   g++ -std=c++20 -Iinclude tests/test_mistral5_config_weights.cpp src/models/mistral5/{config,weights}.cpp
//       src/core/{json,safetensors,expert_store}.cpp -pthread -o /tmp/m5_test && /tmp/m5_test
// Pass model directories (real checkpoints, or sparse files holding only the real headers) to validate them too:
//   /tmp/m5_test <model_dir>...
//
// The params.json texts and key manifests below were copied from the Hugging Face repositories
// mistralai/NemoChonk-Nano-95B-A7B-Preview and mistralai/NemoChonk-Flash-422B-A24B-Preview. The manifests group the
// real shard headers; each hash covers every "name|dtype|shape" line of those headers, so a wrong group is caught.

#include "extensa/core/assert.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/models/mistral5/config.hpp"
#include "extensa/models/mistral5/weights.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace m5 = extensa::models::mistral5;
using extensa::DType;
using extensa::TensorInfo;

constexpr const char* kNanoParams = R"json(
{
  "dim": 3072,
  "n_layers": 72,
  "head_dim": 256,
  "hidden_dim": 12288,
  "n_heads": 16,
  "n_kv_heads": 1,
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": 262144,
  "tied_embeddings": false,
  "max_position_embeddings": 1048576,
  "ragged_attention": null,
  "nope": "nope",
  "softmax_tanh_gating": null,
  "llama_4_scaling": null,
  "q_lora_rank": null,
  "qk_rope_head_dim": null,
  "qk_nope_head_dim": null,
  "kv_lora_rank": null,
  "v_head_dim": null,
  "ssmax_scaling": false,
  "lerope": false,
  "dsa": {
    "topk": 2048,
    "n_heads": 4,
    "head_dim": 128,
    "rope_head_dim": 0,
    "match_nope": true,
    "ssmax_scaling": false,
    "norm_eps": 1e-06,
    "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
    "fp8_indexer": true,
    "fp8_kv_cache": true
  },
  "yarn": null,
  "kv_sharing": null,
  "moe": {
    "expert_parallel": 1,
    "expert_model_parallel": 1,
    "route_every_n": 1,
    "first_k_dense_replace": 0,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "routed_scale": 3.16,
    "expert_hidden_dim": 4096,
    "num_shared_experts": 1,
    "expert_latent_dim": 768,
    "expert_latent_rms_norm": true,
    "shortcut_moe_pos1": true,
    "experts_fake_quant": "mxfp4",
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": true,
    "router_bias_space": "score"
  },
  "vision_encoder": {
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "intermediate_size": 6144,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 2048,
    "num_channels": 3,
    "image_size": 1540,
    "max_image_size": 1540,
    "patch_size": 14,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": true,
    "adapter_bias": false,
    "projector_gelu_tanh_approximate": true
  },
  "mtp": {
    "n_layers": 1,
    "depth": 3,
    "ragged_attention": null,
    "target_activation_layers": "-1",
    "norm_strategy": "megatron",
    "dspark": null,
    "is_moe": true,
    "nope": "nope",
    "shortcut_moe": true,
    "dsa": {
      "topk": 2048,
      "n_heads": 4,
      "head_dim": 128,
      "rope_head_dim": 0,
      "match_nope": true,
      "ssmax_scaling": false,
      "norm_eps": 1e-06,
      "sharing": null,
      "fp8_indexer": true,
      "fp8_kv_cache": false
    }
  },
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
  "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {
    "n_qk_heads": 24,
    "n_v_heads": 24,
    "qk_head_dim": 128,
    "v_head_dim": 64,
    "conv_kernel_size": 4,
    "output_gate": "mamba2",
    "decay": {
      "activation": "softplus",
      "lower_bound": null
    },
    "num_householder": 3
  },
  "residual": {
    "residual_discount": null,
    "wide_residual": {
      "num_residuals": 3,
      "wide_embedding": false,
      "write_init_scale": 0.01,
      "retention": {
        "init": 0.999,
        "max_forget": 0.1
      }
    }
  },
  "quantization": {
    "qscheme_act": "BLOCK",
    "qformat_weight": "fp8_e4m3",
    "qdynamic_act": true,
    "qscheme_weight": "BLOCK",
    "use_ue8m0_for_qscales": true,
    "block_size_out": 1,
    "block_size_in": 32,
    "quantize_kv_a": false,
    "qformat_act": "fp8_e4m3",
    "quantize_attn_projections": true,
    "quantize_indexer_q_projection": true
  },
  "converted": {
    "PackMxfp4RoutedExperts": true
  }
})json";

constexpr const char* kFlashParams = R"json(
{
  "dim": 5632,
  "n_layers": 92,
  "head_dim": 256,
  "hidden_dim": 22528,
  "n_heads": 32,
  "n_kv_heads": 1,
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": 262144,
  "tied_embeddings": false,
  "max_position_embeddings": 1048576,
  "ragged_attention": null,
  "nope": "nope",
  "softmax_tanh_gating": null,
  "llama_4_scaling": null,
  "q_lora_rank": null,
  "qk_rope_head_dim": null,
  "qk_nope_head_dim": null,
  "kv_lora_rank": null,
  "v_head_dim": null,
  "ssmax_scaling": false,
  "lerope": false,
  "dsa": {
    "topk": 2048,
    "n_heads": 8,
    "head_dim": 128,
    "rope_head_dim": 0,
    "match_nope": true,
    "ssmax_scaling": false,
    "norm_eps": 1e-06,
    "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
    "fp8_indexer": true,
    "fp8_kv_cache": true
  },
  "yarn": null,
  "kv_sharing": null,
  "moe": {
    "expert_parallel": 1,
    "expert_model_parallel": 1,
    "route_every_n": 1,
    "first_k_dense_replace": 0,
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "routed_scale": 3.16,
    "expert_hidden_dim": 7168,
    "num_shared_experts": 1,
    "expert_latent_dim": 1536,
    "expert_latent_rms_norm": true,
    "shortcut_moe_pos1": true,
    "experts_fake_quant": "mxfp4",
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": true,
    "router_bias_space": "logit"
  },
  "vision_encoder": {
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "intermediate_size": 6144,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 2048,
    "num_channels": 3,
    "image_size": 1540,
    "max_image_size": 1540,
    "patch_size": 14,
    "rope_theta": 10000.0,
    "add_pre_mm_projector_layer_norm": true,
    "adapter_bias": false,
    "projector_gelu_tanh_approximate": true
  },
  "mtp": {
    "n_layers": 1,
    "depth": 3,
    "ragged_attention": null,
    "target_activation_layers": "-1",
    "norm_strategy": "megatron",
    "dspark": null,
    "is_moe": true,
    "nope": "nope",
    "dsa": {
      "topk": 2048,
      "n_heads": 8,
      "head_dim": 128,
      "rope_head_dim": 0,
      "match_nope": true,
      "ssmax_scaling": false,
      "norm_eps": 1e-06,
      "sharing": null,
      "fp8_indexer": true,
      "fp8_kv_cache": false
    }
  },
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
  "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {
    "n_qk_heads": 40,
    "n_v_heads": 40,
    "qk_head_dim": 128,
    "v_head_dim": 64,
    "conv_kernel_size": 4,
    "output_gate": "mamba2",
    "decay": {
      "activation": "softplus",
      "lower_bound": -20.0
    },
    "num_householder": 3
  },
  "residual": {
    "residual_discount": null,
    "wide_residual": {
      "num_residuals": 3,
      "wide_embedding": false,
      "write_init_scale": 0.01,
      "retention": {
        "init": 0.999,
        "max_forget": 0.1
      }
    }
  },
  "converted": {
    "PackMxfp4RoutedExperts": true
  }
})json";

struct ManifestRow {
    const char* pattern;  // {L} = layer index, {E} = 0..511
    const char* dtype;
    const char* shape;
    const char* layers;   // "a,b,c", "a-b" or "" when the name has no layer index
};

constexpr ManifestRow kNanoManifest[] = {
    {"layers.{L}.attention.decay.A_log", "BF16", "24", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.decay.dt_bias", "BF16", "24", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.indexer.k_norm.bias", "BF16", "128", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.indexer.k_norm.weight", "BF16", "128", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.indexer.q_input_norm.bias", "BF16", "3072", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.indexer.q_input_norm.weight", "BF16", "3072", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.indexer.weights_proj.weight", "BF16", "4,3072", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.indexer.wk.weight", "BF16", "128,3072", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.indexer.wq_b.qscale_weight", "F32", "512,96", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.indexer.wq_b.weight", "BF16", "512,3072", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.k_conv1d.weight", "BF16", "9216,4", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.o_norm.weight", "BF16", "1536", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.q_conv1d.weight", "BF16", "3072,4", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.v_conv1d.weight", "BF16", "4608,4", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.w_beta.weight", "BF16", "72,3072", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.w_decay.weight", "BF16", "24,3072", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.wk.qscale_weight", "F32", "256,96", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.wk.weight", "BF16", "256,3072", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.wk.weight", "BF16", "9216,3072", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.wo.qscale_weight", "F32", "3072,128", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.wo.weight", "BF16", "3072,1536", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.wo.weight", "BF16", "3072,4096", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.wo_gate.weight", "BF16", "1536,3072", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.wq.qscale_weight", "F32", "4096,96", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.wq.weight", "BF16", "3072,3072", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention.wq.weight", "BF16", "4096,3072", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.wv.qscale_weight", "F32", "256,96", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.wv.weight", "BF16", "256,3072", "5,12,21,30,39,48,57,64"},
    {"layers.{L}.attention.wv.weight", "BF16", "4608,3072", "0,2,4,7,9,11,14,16,18,20,23,25,27,29,32,34,36,38,41,43,45,47,50,52,54,56,59,61,63,66,68,70"},
    {"layers.{L}.attention_connection.reader.read_logit", "BF16", "3", "0,2,4,5,7,9,11,12,14,16,18,20,21,23,25,27,29,30,32,34,36,38,39,41,43,45,47,48,50,52,54,56,57,59,61,63,64,66,68,70"},
    {"layers.{L}.attention_connection.writer.discount.retention_logit", "BF16", "3", "0,2,4,5,7,9,11,12,14,16,18,20,21,23,25,27,29,30,32,34,36,38,39,41,43,45,47,48,50,52,54,56,57,59,61,63,64,66,68,70"},
    {"layers.{L}.attention_connection.writer.write_logit", "BF16", "3", "0,2,4,5,7,9,11,12,14,16,18,20,21,23,25,27,29,30,32,34,36,38,39,41,43,45,47,48,50,52,54,56,57,59,61,63,64,66,68,70"},
    {"layers.{L}.attention_norm.weight", "BF16", "3072", "0,2,4,5,7,9,11,12,14,16,18,20,21,23,25,27,29,30,32,34,36,38,39,41,43,45,47,48,50,52,54,56,57,59,61,63,64,66,68,70"},
    {"layers.{L}.experts.{E}.w1.weight", "U8", "4096,384", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.experts.{E}.w1.weight_scale", "U8", "4096,24", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.experts.{E}.w2.weight", "U8", "768,2048", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.experts.{E}.w2.weight_scale", "U8", "768,128", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.ffn.ffn.w1.qscale_weight", "F32", "12288,96", "1,3,69,71"},
    {"layers.{L}.ffn.ffn.w1.weight", "BF16", "12288,3072", "1,3,69,71"},
    {"layers.{L}.ffn.ffn.w2.qscale_weight", "F32", "3072,384", "1,3,69,71"},
    {"layers.{L}.ffn.ffn.w2.weight", "BF16", "3072,12288", "1,3,69,71"},
    {"layers.{L}.ffn_connection.reader.read_logit", "BF16", "3", "1,3,5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66,69,71"},
    {"layers.{L}.ffn_connection.writer.discount.retention_logit", "BF16", "3", "1,3,5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66,69,71"},
    {"layers.{L}.ffn_connection.writer.write_logit", "BF16", "3", "1,3,5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66,69,71"},
    {"layers.{L}.ffn_norm.weight", "BF16", "3072", "1,3,5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66,69,71"},
    {"layers.{L}.gate.weight", "BF16", "512,3072", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.routed_expert_down_proj.weight", "BF16", "768,3072", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.routed_expert_norm.weight", "BF16", "768", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.routed_expert_up_proj.weight", "BF16", "3072,768", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.router_biases", "F32", "512", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.shared_experts.w1.qscale_weight", "F32", "4096,96", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.shared_experts.w1.weight", "BF16", "4096,3072", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.shared_experts.w2.qscale_weight", "F32", "3072,128", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.shared_experts.w2.weight", "BF16", "3072,4096", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.shortcut_moe_pre_norm.weight", "BF16", "3072", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"layers.{L}.shortcut_moe_reader.read_logit", "BF16", "3", "5,7,9,12,14,16,18,21,23,25,27,30,32,34,36,39,41,43,45,48,50,52,54,57,59,61,64,66"},
    {"mtp_layers.{L}.attention.indexer.k_norm.bias", "BF16", "128", "0"},
    {"mtp_layers.{L}.attention.indexer.k_norm.weight", "BF16", "128", "0"},
    {"mtp_layers.{L}.attention.indexer.q_input_norm.bias", "BF16", "3072", "0"},
    {"mtp_layers.{L}.attention.indexer.q_input_norm.weight", "BF16", "3072", "0"},
    {"mtp_layers.{L}.attention.indexer.weights_proj.weight", "BF16", "4,3072", "0"},
    {"mtp_layers.{L}.attention.indexer.wk.weight", "BF16", "128,3072", "0"},
    {"mtp_layers.{L}.attention.indexer.wq_b.qscale_weight", "F32", "512,96", "0"},
    {"mtp_layers.{L}.attention.indexer.wq_b.weight", "BF16", "512,3072", "0"},
    {"mtp_layers.{L}.attention.wk.qscale_weight", "F32", "256,96", "0"},
    {"mtp_layers.{L}.attention.wk.weight", "BF16", "256,3072", "0"},
    {"mtp_layers.{L}.attention.wo.qscale_weight", "F32", "3072,128", "0"},
    {"mtp_layers.{L}.attention.wo.weight", "BF16", "3072,4096", "0"},
    {"mtp_layers.{L}.attention.wq.qscale_weight", "F32", "4096,96", "0"},
    {"mtp_layers.{L}.attention.wq.weight", "BF16", "4096,3072", "0"},
    {"mtp_layers.{L}.attention.wv.qscale_weight", "F32", "256,96", "0"},
    {"mtp_layers.{L}.attention.wv.weight", "BF16", "256,3072", "0"},
    {"mtp_layers.{L}.attention_norm.weight", "BF16", "3072", "0"},
    {"mtp_layers.{L}.experts.{E}.w1.weight", "U8", "4096,384", "0"},
    {"mtp_layers.{L}.experts.{E}.w1.weight_scale", "U8", "4096,24", "0"},
    {"mtp_layers.{L}.experts.{E}.w2.weight", "U8", "768,2048", "0"},
    {"mtp_layers.{L}.experts.{E}.w2.weight_scale", "U8", "768,128", "0"},
    {"mtp_layers.{L}.ffn_norm.weight", "BF16", "3072", "0"},
    {"mtp_layers.{L}.gate.weight", "BF16", "512,3072", "0"},
    {"mtp_layers.{L}.routed_expert_down_proj.weight", "BF16", "768,3072", "0"},
    {"mtp_layers.{L}.routed_expert_norm.weight", "BF16", "768", "0"},
    {"mtp_layers.{L}.routed_expert_up_proj.weight", "BF16", "3072,768", "0"},
    {"mtp_layers.{L}.router_biases", "F32", "512", "0"},
    {"mtp_layers.{L}.shared_experts.w1.qscale_weight", "F32", "4096,96", "0"},
    {"mtp_layers.{L}.shared_experts.w1.weight", "BF16", "4096,3072", "0"},
    {"mtp_layers.{L}.shared_experts.w2.qscale_weight", "F32", "3072,128", "0"},
    {"mtp_layers.{L}.shared_experts.w2.weight", "BF16", "3072,4096", "0"},
    {"mtp_layers.{L}.shortcut_moe_pre_norm.weight", "BF16", "3072", "0"},
    {"mtp_linear.qscale_weight", "F32", "3072,192", ""},
    {"mtp_linear.weight", "BF16", "3072,6144", ""},
    {"mtp_norm.weight", "BF16", "3072", ""},
    {"mtp_norm_e.weight", "BF16", "3072", ""},
    {"mtp_norm_h.weight", "BF16", "3072", ""},
    {"norm.weight", "BF16", "3072", ""},
    {"output.weight", "BF16", "262144,3072", ""},
    {"patch_merger.merging_layer.weight", "BF16", "2048,8192", ""},
    {"pre_mm_projector_norm.weight", "BF16", "2048", ""},
    {"tok_embeddings.weight", "BF16", "262144,3072", ""},
    {"vision_encoder.ln_pre.weight", "BF16", "2048", ""},
    {"vision_encoder.patch_conv.weight", "BF16", "2048,3,14,14", ""},
    {"vision_encoder.transformer.layers.{L}.attention.wk.weight", "BF16", "2048,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.attention.wo.weight", "BF16", "2048,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.attention.wq.weight", "BF16", "2048,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.attention.wv.weight", "BF16", "2048,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.attention_norm.weight", "BF16", "2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.feed_forward.w1.weight", "BF16", "6144,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.feed_forward.w2.weight", "BF16", "2048,6144", "0-29"},
    {"vision_encoder.transformer.layers.{L}.feed_forward.w3.weight", "BF16", "6144,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.ffn_norm.weight", "BF16", "2048", "0-29"},
    {"vision_language_adapter.w_in.weight", "BF16", "3072,2048", ""},
    {"vision_language_adapter.w_out.weight", "BF16", "3072,3072", ""},
    {"wide_residual_readout.read_logit", "BF16", "3", ""},
};
constexpr uint64_t kNanoManifestHash = 0x6ee246678d92292eull;  // 60861 keys

constexpr ManifestRow kFlashManifest[] = {
    {"layers.{L}.attention.decay.A_log", "BF16", "40", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.decay.dt_bias", "BF16", "40", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.indexer.k_norm.bias", "BF16", "128", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.indexer.k_norm.weight", "BF16", "128", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.indexer.q_input_norm.bias", "BF16", "5632", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.indexer.q_input_norm.weight", "BF16", "5632", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.indexer.weights_proj.weight", "BF16", "8,5632", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.indexer.wk.weight", "BF16", "128,5632", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.indexer.wq_b.weight", "BF16", "1024,5632", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.k_conv1d.weight", "BF16", "15360,4", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.o_norm.weight", "BF16", "2560", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.q_conv1d.weight", "BF16", "5120,4", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.v_conv1d.weight", "BF16", "7680,4", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.w_beta.weight", "BF16", "120,5632", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.w_decay.weight", "BF16", "40,5632", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.wk.weight", "BF16", "256,5632", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.wk.weight", "BF16", "15360,5632", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.wo.weight", "BF16", "5632,2560", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.wo.weight", "BF16", "5632,8192", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.wo_gate.weight", "BF16", "2560,5632", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.wq.weight", "BF16", "5120,5632", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention.wq.weight", "BF16", "8192,5632", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.wv.weight", "BF16", "256,5632", "5,12,19,26,33,40,47,56,63,70,77,84"},
    {"layers.{L}.attention.wv.weight", "BF16", "7680,5632", "0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,42,44,46,49,51,53,55,58,60,62,65,67,69,72,74,76,79,81,83,86,88,90"},
    {"layers.{L}.attention_connection.reader.read_logit", "BF16", "3", "0,2,4,5,7,9,11,12,14,16,18,19,21,23,25,26,28,30,32,33,35,37,39,40,42,44,46,47,49,51,53,55,56,58,60,62,63,65,67,69,70,72,74,76,77,79,81,83,84,86,88,90"},
    {"layers.{L}.attention_connection.writer.discount.retention_logit", "BF16", "3", "0,2,4,5,7,9,11,12,14,16,18,19,21,23,25,26,28,30,32,33,35,37,39,40,42,44,46,47,49,51,53,55,56,58,60,62,63,65,67,69,70,72,74,76,77,79,81,83,84,86,88,90"},
    {"layers.{L}.attention_connection.writer.write_logit", "BF16", "3", "0,2,4,5,7,9,11,12,14,16,18,19,21,23,25,26,28,30,32,33,35,37,39,40,42,44,46,47,49,51,53,55,56,58,60,62,63,65,67,69,70,72,74,76,77,79,81,83,84,86,88,90"},
    {"layers.{L}.attention_norm.weight", "BF16", "5632", "0,2,4,5,7,9,11,12,14,16,18,19,21,23,25,26,28,30,32,33,35,37,39,40,42,44,46,47,49,51,53,55,56,58,60,62,63,65,67,69,70,72,74,76,77,79,81,83,84,86,88,90"},
    {"layers.{L}.experts.{E}.w1.weight", "U8", "7168,768", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.experts.{E}.w1.weight_scale", "U8", "7168,48", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.experts.{E}.w2.weight", "U8", "1536,3584", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.experts.{E}.w2.weight_scale", "U8", "1536,224", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.ffn.ffn.w1.weight", "BF16", "22528,5632", "1,3,89,91"},
    {"layers.{L}.ffn.ffn.w2.weight", "BF16", "5632,22528", "1,3,89,91"},
    {"layers.{L}.ffn_connection.reader.read_logit", "BF16", "3", "1,3,5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86,89,91"},
    {"layers.{L}.ffn_connection.writer.discount.retention_logit", "BF16", "3", "1,3,5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86,89,91"},
    {"layers.{L}.ffn_connection.writer.write_logit", "BF16", "3", "1,3,5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86,89,91"},
    {"layers.{L}.ffn_norm.weight", "BF16", "5632", "1,3,5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86,89,91"},
    {"layers.{L}.gate.weight", "BF16", "512,5632", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.routed_expert_down_proj.weight", "BF16", "1536,5632", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.routed_expert_norm.weight", "BF16", "1536", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.routed_expert_up_proj.weight", "BF16", "5632,1536", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.router_biases", "F32", "512", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.shared_experts.w1.weight", "BF16", "7168,5632", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.shared_experts.w2.weight", "BF16", "5632,7168", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.shortcut_moe_pre_norm.weight", "BF16", "5632", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"layers.{L}.shortcut_moe_reader.read_logit", "BF16", "3", "5,7,9,12,14,16,19,21,23,26,28,30,33,35,37,40,42,44,47,49,51,53,56,58,60,63,65,67,70,72,74,77,79,81,84,86"},
    {"mtp_layers.{L}.attention.indexer.k_norm.bias", "BF16", "128", "0"},
    {"mtp_layers.{L}.attention.indexer.k_norm.weight", "BF16", "128", "0"},
    {"mtp_layers.{L}.attention.indexer.q_input_norm.bias", "BF16", "5632", "0"},
    {"mtp_layers.{L}.attention.indexer.q_input_norm.weight", "BF16", "5632", "0"},
    {"mtp_layers.{L}.attention.indexer.weights_proj.weight", "BF16", "8,5632", "0"},
    {"mtp_layers.{L}.attention.indexer.wk.weight", "BF16", "128,5632", "0"},
    {"mtp_layers.{L}.attention.indexer.wq_b.weight", "BF16", "1024,5632", "0"},
    {"mtp_layers.{L}.attention.wk.weight", "BF16", "256,5632", "0"},
    {"mtp_layers.{L}.attention.wo.weight", "BF16", "5632,8192", "0"},
    {"mtp_layers.{L}.attention.wq.weight", "BF16", "8192,5632", "0"},
    {"mtp_layers.{L}.attention.wv.weight", "BF16", "256,5632", "0"},
    {"mtp_layers.{L}.attention_norm.weight", "BF16", "5632", "0"},
    {"mtp_layers.{L}.experts.{E}.w1.weight", "U8", "7168,768", "0"},
    {"mtp_layers.{L}.experts.{E}.w1.weight_scale", "U8", "7168,48", "0"},
    {"mtp_layers.{L}.experts.{E}.w2.weight", "U8", "1536,3584", "0"},
    {"mtp_layers.{L}.experts.{E}.w2.weight_scale", "U8", "1536,224", "0"},
    {"mtp_layers.{L}.ffn_norm.weight", "BF16", "5632", "0"},
    {"mtp_layers.{L}.gate.weight", "BF16", "512,5632", "0"},
    {"mtp_layers.{L}.routed_expert_down_proj.weight", "BF16", "1536,5632", "0"},
    {"mtp_layers.{L}.routed_expert_norm.weight", "BF16", "1536", "0"},
    {"mtp_layers.{L}.routed_expert_up_proj.weight", "BF16", "5632,1536", "0"},
    {"mtp_layers.{L}.router_biases", "F32", "512", "0"},
    {"mtp_layers.{L}.shared_experts.w1.weight", "BF16", "7168,5632", "0"},
    {"mtp_layers.{L}.shared_experts.w2.weight", "BF16", "5632,7168", "0"},
    {"mtp_linear.weight", "BF16", "5632,11264", ""},
    {"mtp_norm.weight", "BF16", "5632", ""},
    {"mtp_norm_e.weight", "BF16", "5632", ""},
    {"mtp_norm_h.weight", "BF16", "5632", ""},
    {"norm.weight", "BF16", "5632", ""},
    {"output.weight", "BF16", "262144,5632", ""},
    {"patch_merger.merging_layer.weight", "BF16", "2048,8192", ""},
    {"pre_mm_projector_norm.weight", "BF16", "2048", ""},
    {"tok_embeddings.weight", "BF16", "262144,5632", ""},
    {"vision_encoder.ln_pre.weight", "BF16", "2048", ""},
    {"vision_encoder.patch_conv.weight", "BF16", "2048,3,14,14", ""},
    {"vision_encoder.transformer.layers.{L}.attention.wk.weight", "BF16", "2048,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.attention.wo.weight", "BF16", "2048,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.attention.wq.weight", "BF16", "2048,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.attention.wv.weight", "BF16", "2048,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.attention_norm.weight", "BF16", "2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.feed_forward.w1.weight", "BF16", "6144,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.feed_forward.w2.weight", "BF16", "2048,6144", "0-29"},
    {"vision_encoder.transformer.layers.{L}.feed_forward.w3.weight", "BF16", "6144,2048", "0-29"},
    {"vision_encoder.transformer.layers.{L}.ffn_norm.weight", "BF16", "2048", "0-29"},
    {"vision_language_adapter.w_in.weight", "BF16", "5632,2048", ""},
    {"vision_language_adapter.w_out.weight", "BF16", "5632,5632", ""},
    {"wide_residual_readout.read_logit", "BF16", "3", ""},
};
constexpr uint64_t kFlashManifestHash = 0x5745bdc863deef4dull;  // 77432 keys

std::vector<int64_t> parse_ints(std::string_view s) {
    std::vector<int64_t> out;
    int64_t v = 0;
    for (char ch : s) {
        if (ch == ',') {
            out.push_back(v);
            v = 0;
        } else {
            v = v * 10 + (ch - '0');
        }
    }
    if (!s.empty()) out.push_back(v);
    return out;
}

std::string replace_one(std::string s, std::string_view what, const std::string& with) {
    const size_t pos = s.find(what);
    EXTENSA_ASSERT(pos != std::string::npos);
    return s.replace(pos, what.size(), with);
}

template <size_t N>
std::vector<TensorInfo> expand_manifest(const ManifestRow (&rows)[N], uint64_t expected_hash) {
    std::vector<TensorInfo> out;
    for (const auto& r : rows) {
        TensorInfo t;
        t.dtype = extensa::parse_dtype(r.dtype);
        t.shape = parse_ints(r.shape);
        t.nbytes = static_cast<uint64_t>(t.numel()) * extensa::dtype_bytes(t.dtype);
        std::vector<std::string> names;
        const std::string pattern = r.pattern;
        if (pattern.find("{L}") == std::string::npos) {
            names.push_back(pattern);
        } else if (std::string_view(r.layers) == "0-29") {
            for (int l = 0; l < 30; ++l) names.push_back(replace_one(pattern, "{L}", std::to_string(l)));
        } else {
            for (int64_t l : parse_ints(r.layers)) names.push_back(replace_one(pattern, "{L}", std::to_string(l)));
        }
        for (const auto& n : names) {
            const bool expert = n.find("{E}") != std::string::npos;
            for (int e = 0; e < (expert ? 512 : 1); ++e) {
                t.name = expert ? replace_one(n, "{E}", std::to_string(e)) : n;
                out.push_back(t);
            }
        }
    }
    std::vector<std::string> lines;
    for (const auto& t : out) {
        std::string line = t.name + "|" + extensa::dtype_name(t.dtype) + "|";
        for (size_t i = 0; i < t.shape.size(); ++i) line += (i ? "," : "") + std::to_string(t.shape[i]);
        lines.push_back(line + "\n");
    }
    std::sort(lines.begin(), lines.end());
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto& l : lines) {
        for (unsigned char ch : l) h = (h ^ ch) * 0x100000001b3ull;
    }
    EXTENSA_ASSERT_MSG(h == expected_hash, "manifest does not reproduce the real shard headers");
    return out;
}

m5::Mistral5Config parse_ok(const std::string& text) {
    m5::Mistral5Config c;
    std::string err;
    const bool ok = m5::parse_config(text, c, err);
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    EXTENSA_ASSERT(ok);
    return c;
}

void expect_reject(const std::string& from, std::string_view what, const std::string& with, std::string_view in_error) {
    m5::Mistral5Config c;
    std::string err;
    EXTENSA_ASSERT(!m5::parse_config(replace_one(from, what, with), c, err));
    if (err.find(in_error) == std::string::npos) std::fprintf(stderr, "unexpected error text: %s\n", err.c_str());
    EXTENSA_ASSERT(err.find(in_error) != std::string::npos);
    EXTENSA_ASSERT(c.blocks.empty());
}

void test_config_nano() {
    const auto c = parse_ok(kNanoParams);
    EXTENSA_ASSERT(c.dim == 3072 && c.hidden_dim == 12288 && c.n_layers == 72 && c.vocab_size == 262144);
    EXTENSA_ASSERT(c.max_position_embeddings == 1048576 && c.norm_eps == 1e-5f && c.nope == "nope" && c.unemb_logits_in_fp32);
    EXTENSA_ASSERT(c.ffn_type == "squared_relu" && c.squared_relu_tanh_clamp_scale == 16.0f);
    EXTENSA_ASSERT(c.has_vision && c.has_checkpoint_qscales);
    EXTENSA_ASSERT(c.gdp.n_qk_heads == 24 && c.gdp.n_v_heads == 24 && c.gdp.qk_head_dim == 128 && c.gdp.v_head_dim == 64);
    EXTENSA_ASSERT(c.gdp.num_householder == 3 && c.gdp.conv_kernel == 4 && c.gdp.output_gate == "mamba2");
    EXTENSA_ASSERT(!c.gdp.decay_lower_bound.has_value());
    EXTENSA_ASSERT(c.dsa.n_heads == 16 && c.dsa.n_kv_heads == 1 && c.dsa.head_dim == 256 && c.dsa.topk == 2048);
    EXTENSA_ASSERT(c.dsa.indexer_heads == 4 && c.dsa.indexer_dim == 128 && c.dsa.indexer_eps == 1e-6f);
    EXTENSA_ASSERT(c.dsa.fp8_indexer && c.dsa.fp8_kv_cache && c.dsa.sharing.size() == 72);
    EXTENSA_ASSERT(c.moe.num_experts == 512 && c.moe.top_k == 10 && c.moe.expert_latent_dim == 768);
    EXTENSA_ASSERT(c.moe.expert_hidden_dim == 4096 && c.moe.num_shared_experts == 1 && c.moe.routed_scale == 3.16f);
    EXTENSA_ASSERT(c.moe.router_bias_space == m5::RouterBiasSpace::Score && c.moe.shortcut_moe_pos1);
    EXTENSA_ASSERT(c.wide_residual.num_residuals == 3 && !c.wide_residual.wide_embedding && !c.wide_residual.residual_in_fp32);
    EXTENSA_ASSERT(c.wide_residual.write_init_scale == 0.01f && c.wide_residual.retention_init == 0.999f);
    EXTENSA_ASSERT(c.wide_residual.retention_max_forget == 0.1f);
    EXTENSA_ASSERT(c.mtp.n_layers == 1 && c.mtp.depth == 3 && c.mtp.is_moe && c.mtp.shortcut_moe && !c.mtp.fp8_kv_cache);

    // Topology
    EXTENSA_ASSERT(c.num_gdp_layers == 32 && c.num_dsa_layers == 8 && c.num_dense_ffn_layers == 4 && c.num_moe_layers == 28);
    EXTENSA_ASSERT(c.num_blocks() == 40 && c.num_checkpoint_layers() == 44 && c.sublayers.size() == 72);
    const uint32_t dsa_at[] = {5, 12, 21, 30, 39, 48, 57, 64};
    for (uint32_t i = 0; i < 8; ++i) {
        const auto& b = c.blocks[c.block_for_kind_index(m5::SublayerKind::Dsa, i)];
        EXTENSA_ASSERT(b.mixer_checkpoint_index == dsa_at[i] && b.dsa_index == i && b.ffn == m5::FfnKind::Moe);
        EXTENSA_ASSERT(c.dsa.sharing[dsa_at[i]] == m5::DsaSharing::Full);
    }
    const uint32_t dense_at[] = {1, 3, 69, 71};
    for (uint32_t i = 0; i < 4; ++i) {
        const auto& b = c.blocks[c.block_for_kind_index(m5::SublayerKind::DenseFfn, i)];
        EXTENSA_ASSERT(b.ffn_checkpoint_index == dense_at[i] && b.mixer_checkpoint_index == dense_at[i] - 1);
        EXTENSA_ASSERT(c.sublayers[dense_at[i]].checkpoint_index == dense_at[i] && b.moe_index == m5::kNoIndex);
    }
    uint32_t stored = 0;
    for (const auto& s : c.sublayers) {
        const bool moe = s.kind == m5::SublayerKind::Moe;
        EXTENSA_ASSERT(s.checkpoint_index == (moe ? s.sublayer - 1 : s.sublayer));
        EXTENSA_ASSERT(c.block_for_checkpoint_index(s.sublayer) == (moe ? m5::kNoIndex : s.block));
        EXTENSA_ASSERT(c.block_for_kind_index(s.kind, s.kind_index) == s.block);
        stored += !moe;
    }
    EXTENSA_ASSERT(stored == 44 && c.block_for_checkpoint_index(72) == m5::kNoIndex);
    // Sublayer 4 is GDP-only; sublayer 5 holds DSA plus the MoE of sublayer 6.
    const auto& b4 = c.blocks[c.block_for_checkpoint_index(4)];
    EXTENSA_ASSERT(b4.mixer == m5::SublayerKind::Gdp && b4.ffn == m5::FfnKind::None && b4.gdp_index == 2);
    const auto& b5 = c.blocks[c.block_for_checkpoint_index(5)];
    EXTENSA_ASSERT(b5.mixer == m5::SublayerKind::Dsa && b5.moe_index == 0 && b5.ffn_checkpoint_index == 5);
    EXTENSA_ASSERT(c.sublayers[6].kind == m5::SublayerKind::Moe && c.sublayers[6].checkpoint_index == 5);

    // Geometry
    const auto l = c.expert_slot_layout();
    EXTENSA_ASSERT(l.w1_data_off == 0 && l.w1_data_bytes == 4096u * 384u);
    EXTENSA_ASSERT(l.w1_scale_off == 1572864 && l.w1_scale_bytes == 4096u * 24u);
    EXTENSA_ASSERT(l.w2_data_off == 1671168 && l.w2_data_bytes == 768u * 2048u);
    EXTENSA_ASSERT(l.w2_scale_off == 3244032 && l.w2_scale_bytes == 768u * 128u);
    EXTENSA_ASSERT(c.expert_slot_bytes() == 3342336 && c.expert_slot_bytes() == 816u * 4096u);
    EXTENSA_ASSERT(c.main_routed_slots() == 14336 && c.mtp_routed_slots() == 512 && c.total_routed_slots(true) == 14848);
    EXTENSA_ASSERT(c.dsa_fp8_kv_bytes_per_tok() == 528 && c.dsa_idx_k_bytes_per_tok() == 132);
    EXTENSA_ASSERT(c.mtp_bf16_kv_bytes_per_tok() == 1024);
    EXTENSA_ASSERT(c.gdp.conv_channels() == 16896);
}

void test_config_flash() {
    const auto c = parse_ok(kFlashParams);
    EXTENSA_ASSERT(c.dim == 5632 && c.hidden_dim == 22528 && c.n_layers == 92 && !c.has_checkpoint_qscales);
    EXTENSA_ASSERT(c.gdp.n_qk_heads == 40 && c.gdp.n_v_heads == 40 && c.gdp.decay_lower_bound == -20.0f);
    EXTENSA_ASSERT(c.dsa.n_heads == 32 && c.dsa.indexer_heads == 8);
    EXTENSA_ASSERT(c.moe.router_bias_space == m5::RouterBiasSpace::Logit);
    EXTENSA_ASSERT(c.moe.expert_latent_dim == 1536 && c.moe.expert_hidden_dim == 7168);
    EXTENSA_ASSERT(!c.mtp.shortcut_moe && c.mtp.depth == 3);
    EXTENSA_ASSERT(c.num_gdp_layers == 40 && c.num_dsa_layers == 12 && c.num_dense_ffn_layers == 4 && c.num_moe_layers == 36);
    EXTENSA_ASSERT(c.num_blocks() == 52 && c.num_checkpoint_layers() == 56);
    EXTENSA_ASSERT(c.expert_slot_bytes() == 11698176 && c.expert_slot_bytes() % 4096 == 0);
}

void test_config_rejects() {
    const std::string nano = kNanoParams;
    expect_reject(nano, "\"M-M-M*", "\"M-M-ME", "disagrees with dsa.sharing");
    expect_reject(nano, "EMEM-M-\"", "EMEM-M\"", "71 sublayers");
    expect_reject(nano, "\"M-M-M*", "\"-MM-M*", "no preceding mixer");
    expect_reject(nano, "\"score\"", "\"other\"", "router_bias_space");
    expect_reject(nano, "\"dim\": 3072", "\"dim\": \"3072\"", "dim");
    expect_reject(nano, "\"num_experts\": 512,", "", "moe.num_experts");
    expect_reject(nano, "\"shortcut_moe_pos1\": true", "\"shortcut_moe_pos1\": false", "shortcut_moe_pos1");
    expect_reject(nano, "\"yarn\": null", "\"yarn\": {}", "yarn");
    expect_reject(nano, "\"block_size_in\": 32", "\"block_size_in\": 64", "block_size_in");
    expect_reject(nano, "off,off,off,off,off,full", "off,off,off,off,full", "one entry per sublayer");
}

void test_key_map() {
    const auto nano = parse_ok(kNanoParams);
    auto tensors = expand_manifest(kNanoManifest, kNanoManifestHash);
    EXTENSA_ASSERT(tensors.size() == 60861);
    auto inv = m5::validate_checkpoint_tensors(tensors, nano);
    for (const auto& p : inv.problems) std::fprintf(stderr, "%s\n", p.c_str());
    EXTENSA_ASSERT(inv.ok() && inv.unmapped == 0 && inv.missing == 0);
    std::printf("  Nano: %llu keys = %llu dense + %llu qscale + %llu MXFP4 expert + %llu MTP + %llu vision, %llu unmapped\n",
                (unsigned long long)inv.total, (unsigned long long)inv.dense, (unsigned long long)inv.qscale,
                (unsigned long long)inv.mxfp4_expert, (unsigned long long)inv.mtp, (unsigned long long)inv.vision,
                (unsigned long long)inv.unmapped);
    EXTENSA_ASSERT(inv.mxfp4_expert == 28u * 512u * 4u && inv.mtp_expert == 512u * 4u);
    EXTENSA_ASSERT(inv.qscale == 104 && inv.mtp_qscale == 8 && inv.vision == 276);
    EXTENSA_ASSERT(inv.mapped_text() + inv.vision == 60861 && inv.mapped_text() == 60585);

    const m5::CheckpointKeyMap map(nano);
    using TC = m5::TensorClass;
    EXTENSA_ASSERT(map.classify("layers.5.experts.511.w2.weight_scale") == TC::MxFp4Expert);
    EXTENSA_ASSERT(map.classify("layers.6.experts.0.w1.weight") == TC::Unmapped);   // 'E' index holds nothing
    EXTENSA_ASSERT(map.classify("layers.4.ffn_norm.weight") == TC::Unmapped);       // GDP-only
    EXTENSA_ASSERT(map.classify("layers.5.experts.512.w1.weight") == TC::Unmapped);
    EXTENSA_ASSERT(map.classify("layers.5.attention.wq.qscale_weight") == TC::QScale);
    EXTENSA_ASSERT(map.classify("layers.4.attention.wq.qscale_weight") == TC::Unmapped);  // GDP is BF16-only
    EXTENSA_ASSERT(map.classify("mtp_linear.qscale_weight") == TC::Mtp);
    EXTENSA_ASSERT(map.classify("pre_mm_projector_norm.weight") == TC::Vision);

    // Damage is reported, never ignored.
    const TensorInfo saved = tensors.back();
    tensors.pop_back();
    EXTENSA_ASSERT(m5::validate_checkpoint_tensors(tensors, nano).missing == 1);
    TensorInfo bad = saved;
    bad.shape[0] += 1;
    tensors.push_back(bad);
    inv = m5::validate_checkpoint_tensors(tensors, nano);
    EXTENSA_ASSERT(inv.unmapped == 1 && !inv.ok());
    tensors.back() = saved;
    tensors.push_back(saved);
    EXTENSA_ASSERT(m5::validate_checkpoint_tensors(tensors, nano).unmapped == 1);
    tensors.back().name = "layers.0.surprise.weight";
    inv = m5::validate_checkpoint_tensors(tensors, nano);
    EXTENSA_ASSERT(inv.unmapped == 1 && inv.missing == 0 && inv.problems.size() == 1);

    const auto flash_tensors = expand_manifest(kFlashManifest, kFlashManifestHash);
    const auto flash = m5::validate_checkpoint_tensors(flash_tensors, parse_ok(kFlashParams));
    EXTENSA_ASSERT(flash.total == 77432 && flash.ok() && flash.qscale == 0 && flash.mtp_qscale == 0 && flash.vision == 276);
}

void test_transpose() {
    const auto check = [](uint32_t heads, uint32_t updates, uint32_t d, uint32_t cols) {
        std::vector<uint16_t> src(static_cast<size_t>(heads) * updates * d * cols), dst(src.size(), 0xFFFF);
        for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint16_t>(i * 40503u + (i >> 16));
        m5::head_to_update_major(src.data(), dst.data(), heads, updates, d, cols);
        for (size_t h = 0; h < heads; ++h)
            for (size_t j = 0; j < updates; ++j)
                for (size_t r = 0; r < d; ++r)
                    for (size_t c = 0; c < cols; ++c)
                        EXTENSA_ASSERT(dst[((j * heads + h) * d + r) * cols + c] == src[((h * updates + j) * d + r) * cols + c]);
    };
    check(24, 3, 128, 3072);  // wk
    check(24, 3, 64, 3072);   // wv
    check(24, 3, 1, 3072);    // w_beta
    check(24, 3, 128, 4);     // k_conv1d
    check(24, 3, 64, 4);      // v_conv1d
    check(40, 3, 128, 4);     // Flash k_conv1d

    const auto l = m5::gdp_packed_layout(parse_ok(kNanoParams).gdp);
    EXTENSA_ASSERT(l.q_row == 0 && l.k_row == 3072 && l.v_row == 12288 && l.gate_row == 16896 && l.wqkv_gate_rows == 18432);
    EXTENSA_ASSERT(l.decay_row == 0 && l.beta_row == 24 && l.decay_beta_rows == 96);
    EXTENSA_ASSERT(l.conv_q_row == 0 && l.conv_k_row == 3072 && l.conv_v_row == 12288 && l.conv_rows == 16896);
}

uint16_t to_bf16(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return static_cast<uint16_t>(b >> 16);
}

// Slow reference encoder: nearest of all 256 codes, ties to the even mantissa.
uint8_t e4m3_reference(float v) {
    const float a = std::min(std::fabs(v), 448.0f);
    uint8_t best = 0;
    double best_d = 1e300;
    for (int code = 0; code < 0x7F; ++code) {
        const double d = std::fabs(static_cast<double>(a) - m5::e4m3_to_f32(static_cast<uint8_t>(code)));
        if (d < best_d || (d == best_d && (code & 1) == 0)) {
            best_d = d;
            best = static_cast<uint8_t>(code);
        }
    }
    return std::signbit(v) ? best | 0x80u : best;
}

void test_mxfp8() {
    EXTENSA_ASSERT(m5::e4m3_to_f32(0x7E) == 448.0f && m5::e4m3_to_f32(0x08) == 0.015625f && m5::e4m3_to_f32(0x01) == 1.0f / 512.0f);
    for (int code = 0; code < 256; ++code) {
        if ((code & 0x7F) != 0x7F) EXTENSA_ASSERT(m5::f32_to_e4m3(m5::e4m3_to_f32(static_cast<uint8_t>(code))) == code);
    }
    EXTENSA_ASSERT(m5::f32_to_e4m3(1e9f) == 0x7E && m5::f32_to_e4m3(-1e9f) == 0xFE);
    for (uint32_t b = 0; b < 0x7F80u; ++b) {  // every finite non-negative BF16, and its negative
        const float v = m5::bf16_to_f32(static_cast<uint16_t>(b));
        EXTENSA_ASSERT(m5::f32_to_e4m3(v) == e4m3_reference(v) && m5::f32_to_e4m3(-v) == e4m3_reference(-v));
    }

    // Checkpoint scales
    constexpr uint32_t kRows = 8, kCols = 96;
    std::vector<uint16_t> w(kRows * kCols);
    std::vector<float> scale(kRows * kCols / 32);
    for (size_t b = 0; b < scale.size(); ++b) scale[b] = std::ldexp(1.0f, static_cast<int>(b % 21) - 17);
    for (size_t i = 0; i < w.size(); ++i) {
        const float x = (static_cast<float>((i * 7919) % 2001) - 1000.0f) * 0.6f;  // [-600, 600]: some values clamp
        w[i] = to_bf16(x * scale[i / 32]);
    }
    std::vector<uint8_t> q(w.size()), e(scale.size());
    std::string err;
    EXTENSA_ASSERT(m5::convert_checkpoint_mxfp8(w, scale, kRows, kCols, q.data(), e.data(), err));
    for (size_t b = 0; b < e.size(); ++b) {
        uint32_t bits = 0;
        std::memcpy(&bits, &scale[b], 4);
        EXTENSA_ASSERT(e[b] == ((bits >> 23) & 0xFFu) && m5::ue8m0_to_f32(e[b]) == scale[b]);
    }
    bool clamped = false;
    for (size_t i = 0; i < w.size(); ++i) {
        const float r = m5::bf16_to_f32(w[i]) / scale[i / 32];
        clamped = clamped || std::fabs(r) > 448.0f;
        EXTENSA_ASSERT(q[i] == e4m3_reference(std::clamp(r, -448.0f, 448.0f)));
    }
    EXTENSA_ASSERT(clamped);
    for (float bad : {0.0f, -1.0f, 1.5f, INFINITY, 1e-40f}) {
        auto s2 = scale;
        s2[5] = bad;
        EXTENSA_ASSERT(!m5::convert_checkpoint_mxfp8(w, s2, kRows, kCols, q.data(), e.data(), err));
    }

    // Dynamic scales: smallest power of two that keeps the block within 448, 1.0 for an all-zero block.
    std::fill(w.begin(), w.begin() + 32, uint16_t{0});
    EXTENSA_ASSERT(m5::quantize_bf16_to_mxfp8_block32_host(w, kRows, kCols, q.data(), e.data(), err));
    EXTENSA_ASSERT(e[0] == 127 && q[0] == 0);
    for (size_t b = 1; b < e.size(); ++b) {
        float amax = 0.0f;
        for (size_t i = b * 32; i < b * 32 + 32; ++i) amax = std::max(amax, std::fabs(m5::bf16_to_f32(w[i])));
        const float s = m5::ue8m0_to_f32(e[b]);
        EXTENSA_ASSERT(amax <= 448.0f * s && amax > 224.0f * s);
        for (size_t i = b * 32; i < b * 32 + 32; ++i) EXTENSA_ASSERT(q[i] == e4m3_reference(m5::bf16_to_f32(w[i]) / s));
    }
    EXTENSA_ASSERT(!m5::quantize_bf16_to_mxfp8_block32_host(w, kRows, 95, q.data(), e.data(), err));
}

void test_dense_policy() {
    using M = m5::DenseQuantMode;
    using R = m5::DenseRole;
    using F = m5::DenseFormat;
    std::map<std::string, m5::DenseTensorSpec> nano;
    for (const auto& s : m5::dense_tensor_specs(parse_ok(kNanoParams))) nano.emplace(s.name, s);
    const auto fmt = [&](M mode, const char* name) {
        const auto& s = nano.at(name);
        return m5::select_dense_format(mode, s.role, s.cols, s.has_qscale);
    };
    for (const char* n : {"output.weight", "layers.0.attention.wq.weight", "layers.0.attention.wk.weight",
                          "layers.0.attention.wv.weight", "layers.0.attention.wo_gate.weight", "layers.1.ffn.ffn.w1.weight",
                          "layers.1.ffn.ffn.w2.weight", "layers.5.attention.wo.weight", "layers.5.shared_experts.w1.weight",
                          "layers.5.shared_experts.w2.weight", "layers.5.routed_expert_down_proj.weight", "mtp_linear.weight"}) {
        EXTENSA_ASSERT(fmt(M::HybridQ6MxFp8, n) == F::Q6Block1024);
        EXTENSA_ASSERT(fmt(M::AllMxFp8, n) == F::MxFp8);
    }
    EXTENSA_ASSERT(fmt(M::HybridQ6MxFp8, "layers.0.attention.wo.weight") == F::MxFp8);                 // cols 1536
    EXTENSA_ASSERT(fmt(M::HybridQ6MxFp8, "layers.5.routed_expert_up_proj.weight") == F::MxFp8);        // cols 768
    EXTENSA_ASSERT(fmt(M::HybridQ6MxFp8, "layers.5.gate.weight") == F::Bf16);
    EXTENSA_ASSERT(fmt(M::CheckpointNative, "layers.0.attention.wq.weight") == F::Bf16);
    EXTENSA_ASSERT(fmt(M::CheckpointNative, "layers.5.attention.wq.weight") == F::MxFp8);
    for (M mode : {M::CheckpointNative, M::AllMxFp8, M::HybridQ6MxFp8}) {
        EXTENSA_ASSERT(fmt(mode, "layers.0.attention.w_beta.weight") == F::Bf16);
        EXTENSA_ASSERT(fmt(mode, "layers.0.attention.decay.A_log") == F::F32 && fmt(mode, "layers.5.router_biases") == F::F32);
        EXTENSA_ASSERT(fmt(mode, "layers.5.shortcut_moe_reader.read_logit") == F::F32);
    }
    // Flash's dim is not a multiple of 1024.
    EXTENSA_ASSERT(m5::select_dense_format(M::HybridQ6MxFp8, R::Projection, 5632, false) == F::MxFp8);
}

void test_memory_plan() {
    const auto nano = parse_ok(kNanoParams);
    const auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    const auto near = [](double a, double b, double tol) { return std::fabs(a - b) <= tol; };
    using M = m5::DenseQuantMode;
    EXTENSA_ASSERT(near(gib(m5::dense_vram_bytes(nano, M::CheckpointNative, false)), 6.71, 0.02));
    EXTENSA_ASSERT(near(gib(m5::dense_vram_bytes(nano, M::AllMxFp8, false)), 4.04, 0.01));
    EXTENSA_ASSERT(near(gib(m5::dense_vram_bytes(nano, M::HybridQ6MxFp8, false)), 3.17, 0.01));

    extensa::DeviceInfo desktop_5090;
    desktop_5090.name = "RTX 5090";
    desktop_5090.vram_total_bytes = 32ull << 30;
    m5::MemoryPlanOptions eo;
    eo.host_ram_bytes = 64ull << 30;
    const auto e = m5::compute_memory_plan(nano, desktop_5090, eo);
    m5::print_memory_plan(e, desktop_5090);
    EXTENSA_ASSERT(e.fits && e.dense_mode == M::HybridQ6MxFp8 && !e.gdp_state_fp16);
    EXTENSA_ASSERT(e.host_tier == m5::HostExpertTier::TwoTierRamPinned);
    EXTENSA_ASSERT(e.expert_cache_slots > 8550 && e.expert_cache_slots < 8900);
    EXTENSA_ASSERT(e.kv_pages == 32 && e.kv_vram_bytes == 165ull << 20);
    EXTENSA_ASSERT(e.fixed_vram_bytes() + e.expert_cache_vram_bytes <= desktop_5090.vram_total_bytes);
    EXTENSA_ASSERT(near(gib(e.host_experts_bytes), 44.625, 1e-9) && near(gib(e.host_embed_bytes), 1.5, 1e-9));
    eo.dense_mode = M::AllMxFp8;
    EXTENSA_ASSERT(m5::compute_memory_plan(nano, desktop_5090, eo).expert_cache_slots < e.expert_cache_slots - 250);
    eo.dense_mode = M::CheckpointNative;
    EXTENSA_ASSERT(m5::compute_memory_plan(nano, desktop_5090, eo).expert_cache_slots > 7000);
    eo.dense_mode.reset();
    eo.enable_mtp = true;
    const auto em = m5::compute_memory_plan(nano, desktop_5090, eo);
    EXTENSA_ASSERT(em.total_expert_slots == 14848 && em.expert_cache_slots < e.expert_cache_slots);
    EXTENSA_ASSERT(em.kv_page_bytes == (8u * 660u + 1156u) * 1024u && em.host_tier == m5::HostExpertTier::TwoTierRamPinned);

    extensa::DeviceInfo laptop_5060;
    laptop_5060.name = "RTX 5060 Laptop";
    laptop_5060.vram_total_bytes = 8ull << 30;
    m5::MemoryPlanOptions yo;
    yo.ctx_tokens = 16384;
    yo.host_ram_bytes = 30ull << 30;
    const auto y = m5::compute_memory_plan(nano, laptop_5060, yo);
    m5::print_memory_plan(y, laptop_5060);
    EXTENSA_ASSERT(y.fits && y.dense_mode == M::HybridQ6MxFp8 && y.gdp_state_fp16);
    EXTENSA_ASSERT(y.host_tier == m5::HostExpertTier::ThreeTierMmapNvme);
    EXTENSA_ASSERT(y.expert_cache_slots >= 1200 && y.expert_cache_slots <= 1300);
    yo.dense_mode = M::AllMxFp8;
    EXTENSA_ASSERT(m5::compute_memory_plan(nano, laptop_5060, yo).expert_cache_slots < y.expert_cache_slots - 250);
    // Measured free VRAM replaces the context estimate.
    laptop_5060.vram_free_bytes = 7ull << 30;
    yo.dense_mode.reset();
    const auto yf = m5::compute_memory_plan(nano, laptop_5060, yo);
    EXTENSA_ASSERT(yf.context_vram_bytes == 0 && yf.expert_cache_slots < y.expert_cache_slots);
    // Flash's dense weights alone exceed 8 GiB.
    const auto f = m5::compute_memory_plan(parse_ok(kFlashParams), laptop_5060, yo);
    EXTENSA_ASSERT(!f.fits && f.expert_cache_slots == 0);
}

// A 6-sublayer model small enough to write to disk in full: exercises the archive, weight map, loaders and packers.
constexpr const char* kTinyParams = R"json({
  "dim": 64, "hidden_dim": 128, "n_layers": 6, "n_heads": 2, "n_kv_heads": 1, "head_dim": 128, "vocab_size": 50,
  "max_position_embeddings": 4096, "norm_eps": 1e-5, "nope": "nope", "tied_embeddings": false, "unemb_logits_in_fp32": true,
  "hybrid_layer_pattern": "M-*EME", "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 16, "conv_kernel_size": 4,
          "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": 3},
  "dsa": {"topk": 8, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6, "sharing": ["off","off","full","off","off","off"],
          "fp8_indexer": true, "fp8_kv_cache": true},
  "moe": {"num_experts": 3, "num_experts_per_tok": 2, "expert_latent_dim": 256, "expert_hidden_dim": 256,
          "num_shared_experts": 1, "routed_scale": 3.16, "shortcut_moe_pos1": true, "renorm_strategy": "NORMALIZED_SIGMOID",
          "experts_fake_quant": "mxfp4", "use_load_balancing_bias": true, "expert_latent_rms_norm": true,
          "router_bias_space": "score"},
  "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.01,
               "retention": {"init": 0.999, "max_forget": 0.1}}},
  "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true,
          "dsa": {"topk": 8, "n_heads": 2, "head_dim": 32, "fp8_indexer": true, "fp8_kv_cache": false}},
  "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK", "block_size_in": 32, "block_size_out": 1,
                   "use_ue8m0_for_qscales": true, "quantize_attn_projections": true, "quantize_indexer_q_projection": true}
})json";

std::vector<uint8_t> tiny_payload(const std::string& name, DType dtype, uint64_t nbytes) {
    uint32_t seed = 2166136261u;
    for (unsigned char ch : name) seed = (seed ^ ch) * 16777619u;
    std::vector<uint8_t> out(nbytes);
    const uint64_t n = nbytes / extensa::dtype_bytes(dtype);
    for (uint64_t i = 0; i < n; ++i) {
        const uint32_t r = (seed + static_cast<uint32_t>(i)) * 2654435761u;
        if (dtype == DType::U8) {
            out[i] = static_cast<uint8_t>(r >> 24);
        } else if (dtype == DType::BF16) {
            const uint16_t v = to_bf16((static_cast<float>(r >> 16) - 32768.0f) / 65536.0f);
            std::memcpy(&out[i * 2], &v, 2);
        } else {
            const float v = std::ldexp(1.0f, -static_cast<int>(r >> 30) - 9);  // valid as qscale_weight
            std::memcpy(&out[i * 4], &v, 4);
        }
    }
    return out;
}

void write_tiny_checkpoint(const std::filesystem::path& dir, const m5::Mistral5Config& cfg) {
    const m5::CheckpointKeyMap map(cfg);
    const std::map<std::string, m5::CheckpointKeyMap::Entry> sorted(map.entries().begin(), map.entries().end());
    for (int shard = 0; shard < 2; ++shard) {
        std::string header = "{", body;
        int i = 0;
        for (const auto& [name, e] : sorted) {
            if (i++ % 2 != shard) continue;
            const uint64_t nbytes = static_cast<uint64_t>(e.rows) * std::max(1u, e.cols) * extensa::dtype_bytes(e.dtype);
            const auto data = tiny_payload(name, e.dtype, nbytes);
            header += (header.size() > 1 ? ",\"" : "\"") + name + "\":{\"dtype\":\"" + extensa::dtype_name(e.dtype) +
                      "\",\"shape\":[" + std::to_string(e.rows) + (e.cols ? "," + std::to_string(e.cols) : "") +
                      "],\"data_offsets\":[" + std::to_string(body.size()) + "," + std::to_string(body.size() + nbytes) + "]}";
            body.append(reinterpret_cast<const char*>(data.data()), data.size());
        }
        header += "}";
        const uint64_t hl = header.size();
        std::FILE* f = std::fopen((dir / ("consolidated-0000" + std::to_string(shard + 1) + ".safetensors")).string().c_str(), "wb");
        EXTENSA_ASSERT(f != nullptr);
        EXTENSA_ASSERT(std::fwrite(&hl, 8, 1, f) == 1 && std::fwrite(header.data(), 1, hl, f) == hl);
        EXTENSA_ASSERT(std::fwrite(body.data(), 1, body.size(), f) == body.size() && std::fclose(f) == 0);
    }
    std::FILE* f = std::fopen((dir / "params.json").string().c_str(), "wb");
    EXTENSA_ASSERT(f != nullptr && std::fputs(kTinyParams, f) >= 0 && std::fclose(f) == 0);
}

void test_tiny_checkpoint(const std::filesystem::path& dir) {
    std::string err;
    write_tiny_checkpoint(dir, parse_ok(kTinyParams));
    m5::Mistral5Config cfg;
    EXTENSA_ASSERT(m5::load_config(dir.string(), cfg, err));
    extensa::SafeTensorsArchive ar;
    EXTENSA_ASSERT(ar.open(dir.string(), err));
    const auto inv = m5::validate_checkpoint_tensors(ar, cfg);
    EXTENSA_ASSERT(inv.ok() && inv.mxfp4_expert == 2 * 3 * 4 && inv.mtp_expert == 3 * 4);

    m5::WeightMap map;
    EXTENSA_ASSERT(m5::build_weight_map(ar, cfg, map, err));
    EXTENSA_ASSERT(map.blocks.size() == 3 && map.mtp_layers.size() == 1);
    EXTENSA_ASSERT(map.num_tensors == inv.dense + inv.qscale + inv.mtp - inv.mtp_expert);
    EXTENSA_ASSERT(map.blocks[0].dense_w1.weight->name == "layers.1.ffn.ffn.w1.weight");
    EXTENSA_ASSERT(map.blocks[1].moe.shared_w1.qscale->name == "layers.2.shared_experts.w1.qscale_weight");

    // GDP: every packed row against independent indexing of the raw tensors.
    m5::GdpHostWeights g;
    const auto& refs = map.blocks[0].gdp;
    EXTENSA_ASSERT(m5::load_gdp_host(ar, cfg, refs, m5::DenseQuantMode::CheckpointNative, m5::DynamicQuantSite::Gpu, g, err));
    const auto raw = [&](const char* suffix) {
        std::vector<uint16_t> v;
        const TensorInfo* t = ar.find(std::string("layers.0.attention.") + suffix);
        EXTENSA_ASSERT(t != nullptr && m5::load_bf16_tensor(ar, *t, v, err));
        return v;
    };
    const auto check_rows = [&](const std::vector<uint16_t>& packed, uint32_t row0, const std::vector<uint16_t>& src,
                                uint32_t heads, uint32_t updates, uint32_t d, uint32_t cols) {
        EXTENSA_ASSERT(src.size() == static_cast<size_t>(heads) * updates * d * cols);
        for (uint32_t i = 0; i < heads * updates * d; ++i) {
            const uint32_t h = i / (updates * d), j = i / d % updates, r = i % d;
            const uint32_t to = row0 + j * heads * d + h * d + r;
            EXTENSA_ASSERT(std::memcmp(&packed[static_cast<size_t>(to) * cols], &src[static_cast<size_t>(i) * cols], cols * 2) == 0);
        }
    };
    EXTENSA_ASSERT(g.wqkv_gate.format == m5::DenseFormat::Bf16 && !g.wqkv_gate.needs_gpu_quant);
    check_rows(g.wqkv_gate.bf16, g.layout.q_row, raw("wq.weight"), 2, 1, 8, 64);
    check_rows(g.wqkv_gate.bf16, g.layout.k_row, raw("wk.weight"), 2, 3, 8, 64);
    check_rows(g.wqkv_gate.bf16, g.layout.v_row, raw("wv.weight"), 2, 3, 16, 64);
    check_rows(g.wqkv_gate.bf16, g.layout.gate_row, raw("wo_gate.weight"), 2, 1, 16, 64);
    check_rows(g.w_decay_beta, g.layout.decay_row, raw("w_decay.weight"), 2, 1, 1, 64);
    check_rows(g.w_decay_beta, g.layout.beta_row, raw("w_beta.weight"), 2, 3, 1, 64);
    check_rows(g.conv1d, g.layout.conv_q_row, raw("q_conv1d.weight"), 2, 1, 8, 4);
    check_rows(g.conv1d, g.layout.conv_k_row, raw("k_conv1d.weight"), 2, 3, 8, 4);
    check_rows(g.conv1d, g.layout.conv_v_row, raw("v_conv1d.weight"), 2, 3, 16, 4);
    const auto a_log = raw("decay.A_log");
    EXTENSA_ASSERT(g.a_log.size() == 2 && g.a_log[0] == m5::bf16_to_f32(a_log[0]) && g.a_log[1] == m5::bf16_to_f32(a_log[1]));

    // Dense: checkpoint scales are converted on the host, BF16-only layers follow the requested site.
    m5::HostDenseMatrix d;
    const auto& w1 = map.blocks[0].dense_w1;
    EXTENSA_ASSERT(m5::load_dense_matrix(ar, w1, m5::DenseRole::Projection, m5::DenseQuantMode::AllMxFp8, m5::DynamicQuantSite::Gpu, d, err));
    EXTENSA_ASSERT(d.format == m5::DenseFormat::MxFp8 && !d.needs_gpu_quant && d.bf16.empty() && d.e4m3.size() == 128u * 64u);
    std::vector<float> scales;
    EXTENSA_ASSERT(m5::load_f32_tensor(ar, *w1.qscale, scales, err) && m5::ue8m0_to_f32(d.ue8m0[3]) == scales[3]);
    EXTENSA_ASSERT(m5::load_dense_matrix(ar, map.lm_head, m5::DenseRole::Projection, m5::DenseQuantMode::AllMxFp8, m5::DynamicQuantSite::Gpu, d, err));
    EXTENSA_ASSERT(d.needs_gpu_quant && d.bf16.size() == 50u * 64u);
    EXTENSA_ASSERT(m5::load_dense_matrix(ar, map.lm_head, m5::DenseRole::Projection, m5::DenseQuantMode::AllMxFp8, m5::DynamicQuantSite::Host, d, err));
    EXTENSA_ASSERT(!d.needs_gpu_quant && d.ue8m0.size() == 100);

    // Experts: slot bytes against the source tensors, and the file-backed store against the RAM packer.
    extensa::ExpertStoreSpec spec;
    EXTENSA_ASSERT(m5::build_expert_store_spec(ar, cfg, /*include_mtp=*/true, spec, err));
    EXTENSA_ASSERT(spec.num_slots == 9 && spec.slot_bytes == 69632 && spec.ops.size() == 36);
    std::vector<uint8_t> arena(spec.payload_bytes(), 0xCD);
    EXTENSA_ASSERT(m5::pack_expert_slots(ar, spec, arena.data(), arena.size(), 4, err));
    const auto l = cfg.expert_slot_layout();
    const char* prefixes[] = {"layers.2.experts.", "layers.4.experts.", "mtp_layers.0.experts."};
    for (uint32_t s = 0; s < 9; ++s) {
        const std::string base = prefixes[s / 3] + std::to_string(s % 3);
        const uint8_t* slot = arena.data() + s * spec.slot_bytes;
        const auto same = [&](const char* suffix, uint64_t off, uint64_t n) {
            return std::memcmp(slot + off, tiny_payload(base + suffix, DType::U8, n).data(), n) == 0;
        };
        EXTENSA_ASSERT(same(".w1.weight", l.w1_data_off, l.w1_data_bytes) && same(".w1.weight_scale", l.w1_scale_off, l.w1_scale_bytes));
        EXTENSA_ASSERT(same(".w2.weight", l.w2_data_off, l.w2_data_bytes) && same(".w2.weight_scale", l.w2_scale_off, l.w2_scale_bytes));
    }
    EXTENSA_ASSERT(!m5::pack_expert_slots(ar, spec, arena.data(), arena.size() - 1, 1, err));
#ifndef _WIN32
    const std::string store = (dir / "store.bin").string();
    uint64_t fp = 0;
    EXTENSA_ASSERT(extensa::expert_store_fingerprint(spec, fp, err) && extensa::expert_store_build(store, spec, fp, 2, err));
    std::vector<uint8_t> file(spec.payload_bytes());
    std::FILE* f = std::fopen(store.c_str(), "rb");
    EXTENSA_ASSERT(f != nullptr && std::fseek(f, extensa::kExpertStoreHeaderBytes, SEEK_SET) == 0);
    EXTENSA_ASSERT(std::fread(file.data(), 1, file.size(), f) == file.size() && std::fclose(f) == 0 && file == arena);
#endif
}

}  // namespace

void test_mistral5_config_weights() {
    std::printf("[test] mistral5 config + weights\n");
    test_config_nano();
    test_config_flash();
    test_config_rejects();
    test_key_map();
    test_transpose();
    test_mxfp8();
    test_dense_policy();
    test_memory_plan();
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() / ("extensa-m5-weights-" + std::to_string(stamp));
    EXTENSA_ASSERT(std::filesystem::create_directory(dir));
    test_tiny_checkpoint(dir);
    std::filesystem::remove_all(dir);
    std::printf("[test] mistral5 config + weights: PASS\n");
}

// configure.py builds define EXTENSA_MODEL_MISTRAL5 and call the function above from tests/test_main.cpp.
#ifndef EXTENSA_MODEL_MISTRAL5
static void validate_model_dir(const std::string& dir) {
    std::string err;
    m5::Mistral5Config cfg;
    extensa::SafeTensorsArchive ar;
    m5::WeightMap map;
    extensa::ExpertStoreSpec spec;
    if (!m5::load_config(dir, cfg, err) || !ar.open(dir, err)) {
        std::fprintf(stderr, "%s: %s\n", dir.c_str(), err.c_str());
        EXTENSA_ASSERT_MSG(false, "cannot open model directory");
    }
    const auto inv = m5::validate_checkpoint_tensors(ar, cfg);
    for (const auto& p : inv.problems) std::fprintf(stderr, "%s\n", p.c_str());
    std::printf("  %s: %llu keys, %llu mapped text, %llu vision, %llu unmapped, %llu missing\n", dir.c_str(),
                (unsigned long long)inv.total, (unsigned long long)inv.mapped_text(), (unsigned long long)inv.vision,
                (unsigned long long)inv.unmapped, (unsigned long long)inv.missing);
    EXTENSA_ASSERT(inv.ok() && m5::build_weight_map(ar, cfg, map, err));
    EXTENSA_ASSERT(m5::build_expert_store_spec(ar, cfg, true, spec, err) && spec.num_slots == cfg.total_routed_slots(true));
}

int main(int argc, char** argv) {
    test_mistral5_config_weights();
    for (int i = 1; i < argc; ++i) validate_model_dir(argv[i]);
    return 0;
}
#endif
