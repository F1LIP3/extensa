# Environment variables

Every `EXTENSA_*` environment variable the runtime reads, grouped by area. Run `python3 -B scripts/check_env_docs.py --list` for the live list of keys and the files that read them. CI fails when a key is read in `src/` or `include/` but missing here, or listed here but no longer read.

**Stability:** every key on this page is an unstable tuning or diagnostic knob, not part of the `v1.0.0` public surface (see [STABILITY.md](STABILITY.md)). Keys may change, change default, or disappear in any release. A CLI flag, where one exists, is the supported way to set the same thing.

Conventions:

- **Boolean** keys use `atoi`: `0` turns the feature off, any other integer turns it on. Unset or empty keeps the default. Some keys only check for exactly `0` (marked "`=0` disables").
- Numeric keys outside the stated range are ignored unless the entry says the value is clamped.
- "Blackwell" means compute capability 12.x (`sm_120a`); "Ada" means `sm_89`.
- Unless the entry names another model, a key applies to `qwen4_moe`.

## Memory and VRAM

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_VRAM_RECLAIM` | on | Boolean. VRAM reclaim policy with FP8 dense weights: INT8 DFlash2 drafter KV ring and the matching workspace/memory plan. Required by `EXTENSA_VRAM_RECLAIM_WEIGHTS`. | `include/extensa/models/qwen4_moe/config.hpp` |
| `EXTENSA_VRAM_RECLAIM_WEIGHTS` | off | Boolean. When `EXTENSA_VRAM_RECLAIM` is on (and `EXTENSA_DENSE_BF16` is off), compresses router gate BF16 to Q6_32 and (if `EXTENSA_HC_UP_NVFP4` is off) `hc.up` FP8 to Q6_256. Off by default because it changes routing numerics. | `include/extensa/models/qwen4_moe/config.hpp` |
| `EXTENSA_SC6_SCALES` | auto (on for constrained VRAM, off on 24+ GB GPUs where all 10,240 8-bit experts + surplus fit) | Boolean. Lossless 6-bit packed UE4M3 scales for routed NVFP4 experts (saves 48 KiB per expert). Not used with `--expert-store mmap`. | `include/extensa/models/qwen4_moe/config.hpp` |
| `EXTENSA_SHARED_NVFP4` | off | Boolean. Opt-in NVFP4 packing for the shared expert (`+33` VRAM slots on 8 GB GPUs; off by default so INT8 KV stays `<= 0.025` across dense+sparse positions and INT4 KV passes the 3,321-row corpus mean). Ignored on `sm_61` and with `EXTENSA_DENSE_BF16`. | `src/models/qwen4_moe/config.cpp` |
| `EXTENSA_HC_UP_NVFP4` | off | Boolean. Opt-in NVFP4 packing for `hc.up` (`+43` VRAM slots on 8 GB GPUs; off by default so INT8 KV stays `<= 0.025` across dense+sparse positions and INT4 KV passes the 3,321-row corpus mean). Ignored on `sm_61` and with `EXTENSA_DENSE_BF16`. | `src/models/qwen4_moe/config.cpp` |
| `EXTENSA_DENSE_BF16` | off | Boolean. Keeps dense weights in BF16 instead of on-load FP8 packing; this is the BF16 gold path for KLD. Also part of the prefix-cache model fingerprint. | `src/models/qwen4_moe/weights.cpp`, `src/main.cpp` |
| `EXTENSA_Q6_CEIL_SCALE` | off | Boolean (applies to `qwen4_moe` and `mistral5`). Rounds `Q6Block1024` (`bf16_to_q6_32_kernel`) FP8 E4M3 32-element group scales upward with `float_to_e4m3_ceil` instead of round-to-nearest-even, preventing peak-weight clipping in ~50% of groups. Off by default to keep Qwen4 bit-identical until GPU-gated on both models. | `src/ops/fp8_pack.cu` |
| `EXTENSA_VRAM_HEADROOM_MIB` | `--vram-headroom` (64) | VRAM left free when sizing the expert cache, 16–1024 MiB. `--vram-headroom` takes precedence. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_VRAM_KV_PAGES` | auto | Caps the number of QSA KV pages kept in VRAM (`>= 0`, capped at the context's page count). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_KV_HOST_CAP_PAGES` | auto (adaptive host KV page budget when expert pinning shares the WDDM lock-page quota; otherwise spill when host `MemAvailable` drops below 2.5 GiB + 1 page) | Caps KV pages held in host RAM before NVMe spill (`>= 0`). Explicit values override the adaptive auto budget. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_MAX_VRAM_SLOTS` | auto | Caps the number of VRAM expert-cache slots (`>= 0`). | `src/models/qwen4_moe/weights.cpp` |
| `EXTENSA_PIN_HEADROOM_MIB` | about 2.5 GiB | Host RAM left unpinned when pinning the expert arena, 256–16384 MiB. | `src/core/memory.cu` |
| `EXTENSA_PIN_SLAB_MIB` | 512 | Size of each pinned slab, 2–4096 MiB. | `src/core/memory.cu` |
| `EXTENSA_PIN_MAX_MIB` | unlimited | Upper bound on pinned host memory (`>= 0` MiB). Replaces the removed duplicate pin-ceiling knob (`..._PIN_CEILING_MIB`): if you set it, set this one to the smaller of the two old values (including `0`). | `src/core/memory.cu` |
| `EXTENSA_DISABLE_THP_PIN` | off | Boolean. Skips the 2 MiB-aligned transparent-hugepage pinned arena and its host registration. | `src/core/memory.cu` |
| `EXTENSA_CPU_THP` | on | Boolean. Advises transparent hugepages on the CPU MoE expert arena. | `src/core/memory.cu` |
| `EXTENSA_PLE_CACHE_MB` | 8, 64 or 256 MiB | In-RAM PLE row cache (1–256 MiB). `--ple-cache-mb` takes precedence. The default is 8 MiB below 24 GiB total RAM and 64 MiB otherwise. With at least 48 GiB total and 32 GiB available RAM, non-mmap experts and buffered reads, the default rises to 256 MiB. `--direct-ple` disables that increase. | `src/main.cpp`, `src/models/qwen4_moe/engine_init.cpp` |

## Prefill and decode

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_MAX_PREFILL_BATCH` | 16384 | Largest prefill megabatch in tokens (values from 256 up to 16384). | `src/models/qwen4_moe/engine_prefill_cache.cpp` |
| `EXTENSA_PREFILL_CPU_SHARE` | auto-tuned | Fraction of prefill MoE work sent to the CPU, clamped to 0.0–1.0. | `src/models/qwen4_moe/engine_internal.hpp` |
| `EXTENSA_PREFILL_FP8_TC` | on for `sm_89`+ | `=0` disables FP8 tensor-core prefill GEMMs. Cannot enable them below `sm_89`. | `src/ops/gemm.cu` |
| `EXTENSA_SM61_MOE_TILED` | on | Boolean. On `sm_61`, `=0` disables the register-tiled grouped MoE prefill kernels and falls back to the 16-token kernels. | `src/ops/gemv_sm61.cu` |
| `EXTENSA_PREFILL_FP8_FAST_ACCUM` | on | Boolean. Uses cuBLASLt FP8 fast accumulation in prefill. | `src/ops/gemm.cu` |
| `EXTENSA_PREFILL_FP4_TC` | on for `sm_120`+ | `=0` disables FP4 tensor-core grouped MoE prefill kernels. Needs a CUDA toolkit with FP4 support. | `src/ops/gemv_moe_nvfp4_prefill.cu` |
| `EXTENSA_DETERMINISTIC_PREFILL` | off (`dump-logits`: on) | Boolean, read at engine init. On all-VRAM GPUs, batched prefill sums routed-expert outputs exactly in fixed point, so repeat runs give identical bits instead of float-atomic order noise. Costs 16 KiB/token of prefill scratch and about 13% prefill speed on the RTX 5090. `dump-logits` enables it unless set to `0`. | `src/models/qwen4_moe/engine_init.cpp`, `src/main.cpp` |
| `EXTENSA_GDN_WY_V4` | on for Blackwell | Boolean. Gated DeltaNet chunkwise WY prefill v4 kernel; off falls back to v3. | `include/extensa/models/qwen4_moe/gdn_prefill_v4.cuh` |
| `EXTENSA_QSA_QMMA_SF` | on for Blackwell | Boolean. `QMMA.SF` scaled tensor-core path for QSA attention. | `src/models/qwen4_moe/ops_qsa_prefill.cu` |
| `EXTENSA_DECODE_GRAPH` | auto | On `sm_75` and newer, graphs default on when all 10,240 experts reside in VRAM and no CPU-only SC6 outliers remain. They default off on hybrid setups (including 8 GB laptops) and `sm_61`. Set `0` for eager execution or `1` to request graphs where supported. Mistral 5: graphs of consecutive GDP blocks default on at 24 GB VRAM and above when routing is resolved on the GPU (runtime expert LRU or all experts resident), and stay off at 12 GB and below even with `1`. | `src/models/qwen4_moe/decode_graph.cpp`, `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_PDL` | on (only effective on `sm_90`+) | Boolean. Programmatic dependent launch between kernels. | `src/core/memory.cu` |
| `EXTENSA_MOE_STREAM8` | on for `sm_89`+ | Boolean. Streams decode MoE experts in groups of eight. | `src/ops/gemv_moe_nvfp4_decode.cu` |
| `EXTENSA_LMHEAD_SCREEN_TOPK` | off | Boolean. Opt-in bit-plane `p0`-screened exact `lm_head` top-k (`gemv_q6_lmhead_screened_topk_batch`); default off (unscreened `gemv_q6_lmhead_topk_batch` is faster for small `top_k`, avoiding a ~20 tok/s Mistral 5 K1 regression). | `src/ops/gemv_q6_lmhead.cu` |
| `EXTENSA_Q6_DP4A` | off | Boolean. Enables Q6 dense GEMV with per-32 INT8 activations and `__dp4a`. Mistral5 can reuse Q8_1 activations from fused RMSNorm for decode and verify batches up to 8. Other GEMVs quantize into per-stream scratch or use shared memory when scratch is unavailable. | `src/ops/gemv_q6.cu` |
| `EXTENSA_CPU_THREADS` | topology-based (`phys - 1` on non-SMT `>= 4`-core hosts; `phys` on SMT/hybrid, max 16) | Worker threads for CPU-side MoE experts. `qwen4_moe`: at least 1, clamped to the hardware thread count. Non-SMT hosts with at least 4 cores automatically reserve 1 core for OS/CUDA dispatch (e.g. 3 workers on 4C/4T). Setting it overrides auto-detection and turns off the hybrid thread-count auto-probe. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_CPU_SPIN_MODE` | `auto` | How CPU workers wait: `auto`, `hybrid`, `short`, `tpause` (also `umwait`, `waitpkg`) or `legacy`. Unknown values mean `auto`. | `src/ops/cpu_nvfp4.cpp`, `src/ops/cpu_nvfp4_kernels.cpp` |
| `EXTENSA_PCORE_SPIN_US` | 35 | Microseconds a P-core busy-spins before a low-power wait. CPU pool: 0–20000; decode device join: clamped to 0–500. | `src/models/qwen4_moe/engine_internal.hpp`, `src/ops/cpu_nvfp4_kernels.cpp` |
| `EXTENSA_CPU_HYBRID_AUTO` | on | Boolean. Lets the CPU pool probe P-core/E-core thread counts on hybrid CPUs. | `src/ops/cpu_nvfp4.cpp` |

Eligible single-token (B=1) decode steps use the all-VRAM graph path. Branching verification can replay only dense attention rounds that end within the indexer budget (2,048 tokens by default). Sparse branching rounds run eagerly.

The graph threshold is separate from host memory release. Releasing the host expert arena requires all experts in VRAM, no CPU-only outliers, 1,024 prefill scratch slots and room for at least one hot KV page. That requires 11,271 slots with INT8 KV or 11,268 with INT4 KV. A zero VRAM page cap keeps the host arena.

## Speculation and DFlash2

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_SPEC_RELAXED` | off | Relaxed speculative acceptance, same syntax as `--spec-relaxed`: `1`/`on`/`true` = 0.5/1.2, `TAU` or `TAU/H`, `0`/`off` disables. `--spec-relaxed` overrides it. Output is no longer exactly the target distribution. | `src/models/qwen4_moe/spec_tree.cpp` |
| `EXTENSA_SAM_SKIP_DRAFT` | on | Boolean. Skips drafter runs when the suffix automaton already has a long enough match. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_SAM_SKIP_MIN_MATCH` | 5 | Match length that triggers a draft skip, clamped to 3–64. Setting it marks the threshold as explicit, so the per-request adaptive threshold is not applied. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_DRAFT_VOCAB` | 40960, or the full vocabulary for multilingual prompts | Fixed drafter vocabulary limit, 0–248320 (0 = full). Setting it turns off online vocabulary widening. | `src/models/qwen4_moe/engine_init.cpp`, `src/models/qwen4_moe/engine_prefill_cache.cpp` |
| `EXTENSA_SUFFIX_CACHE` | on | Boolean. Suffix-cache drafting. | `include/extensa/models/qwen4_moe/suffix_cache.hpp` |
| `EXTENSA_ALL_VRAM_ADAPTIVE_V` | `0` | All-VRAM adaptive verify width. `0` (default) = legacy `SpecCostModel`; `1` = online 2-parameter GPU-MoE unique-expert slope with a `{3, 5, 8}` bucketed ladder; `2` = causal `compute_causal_trim_window` snapped to `{3, 5, 8}`. Only the exact strings `1` and `2` are accepted; anything else (including malformed or overflowing values) falls back to `0`. Only activates when every routed expert is VRAM-resident on large Blackwell (`all_vram`); 8 GB hybrid / RTX 5060 keep bit-identical legacy output. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_ALL_VRAM_TRIM_TAU` | `0.30` sampled / `0.22` greedy | Causal-trim survival threshold used when `EXTENSA_ALL_VRAM_ADAPTIVE_V=2`; values `<= 0` or non-finite fall back to the per-mode default. | `src/models/qwen4_moe/spec_tree.cpp` |
| `EXTENSA_DRAFT_TEMP_SCALE` | `0.60` | DFlash2 stochastic draft shaping temperature multiplier, clamped to `[0.2, 1.5]`. Applied only on all-VRAM large Blackwell; 8 GB hybrid / RTX 5060 keep the historical `0.60` constant even when set. | `src/models/qwen4_moe/spec_tree.cpp` |
| `EXTENSA_DRAFT_TOP_P` | `0.90` | DFlash2 stochastic draft top-p cap, clamped to `(0, 1]`; values `<= 0` fall back to the default. Applied only on all-VRAM large Blackwell; 8 GB hybrid / RTX 5060 keep the historical `0.90` cap even when set. | `src/models/qwen4_moe/spec_tree.cpp` |

## Cache and I/O

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_EXPERT_STORE` | `ram` | Expert store mode, `ram` or `mmap` (Linux only). `--expert-store` overrides it. | `src/core/expert_store.cpp` |
| `EXTENSA_EXPERT_STORE_PATH` | auto | Backing file for the mmap expert store. `--expert-store-path` overrides it. | `src/core/expert_store.cpp` |
| `EXTENSA_EXPERT_STORE_MADV` | `random` | `madvise` hint for the mmap expert store: `random`, `normal` or `sequential`. Any other value is an error. | `src/models/qwen4_moe/weights.cpp` |
| `EXTENSA_SLEEP_RETAIN_RAM` | on | Boolean. With `--idle-sleep`, keeps the pinned host expert arena in RAM while sleeping for fast wake. `=0` releases host RAM on sleep. | `src/main.cpp` |
| `EXTENSA_PREFIX_CACHE_DISK_MIB` | `serve`: 2048 when at least 16 GiB of disk is free; otherwise 0 | Disk prefix-cache budget in MiB (`0` disables). `--prefix-cache-disk-mib` overrides it. Setting either one counts as explicit and turns off the automatic `serve` default. | `src/core/radix_prefix_cache.cpp`, `src/main.cpp` |
| `EXTENSA_PREFIX_CACHE_DIR` | XDG cache directory | Disk prefix-cache directory. `--prefix-cache-dir` overrides it. | `src/core/radix_prefix_cache.cpp` |
| `EXTENSA_PREFIX_CACHE_WRITE_MODE` | `lazy` | `lazy` keeps prefixes in RAM during active turns and flushes on idle, sleep, shutdown or eviction; `eager` writes every turn. Any other value is an error. | `src/core/radix_prefix_cache.cpp` |
| `EXTENSA_PREFIX_LOGIT_CACHE` | on | `=0` disables the prefix logit cache. | `src/models/qwen4_moe/engine_cache.cpp` |
| `EXTENSA_IDLE_THINK_COMPACT` | on | Boolean. Runs preemptible idle `<think>`-strip prefix compaction in `serve` for Qwen4 multi-turn chats when reasoning is omitted in history (uses extra idle GPU prefill; returned text is unchanged; `=0` disables). | `src/server/http_server.cpp` |
| `EXTENSA_MULTIMODAL_CACHE` | on | `0`, `false` or `off` disables caching of image encodings. | `src/models/qwen4_moe/engine_prefill_cache.cpp` |
| `EXTENSA_KV_NVME_SPILL` | on | `=0` disables spilling KV pages to NVMe. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_KV_SPILL_DIR` | prefix-cache directory, else `kv-spill` next to the default prefix-cache directory | Directory for the KV spill file (created `0700`). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_IOURING_TIMEOUT_MS` | 10000 | `io_uring` read timeout in ms, capped at 600000. | `src/core/io_uring_store.cpp` |
| `EXTENSA_IOURING_WORKERS` | auto (from core count) | `io_uring` worker count. Prefill I/O threads: 1–16. Kernel `io-wq` workers: 1–32. | `src/core/io_uring_store.cpp` |

## Vision and experimental backends

The NPU keys only take effect in builds configured with `--enable-npu-vision`. The iGPU keys only take effect with `--enable-vk-igpu`.

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_NPU_VISION` | off | `1`, `true`, `yes`, `on` or `auto` runs the vision encoder on the Intel NPU through OpenVINO. | `src/models/qwen4_moe/vision_npu.cpp` |
| `EXTENSA_NPU_VISION_PREC` | `w8a16` | NPU vision precision: `fp16`/`f16`, otherwise W8A16. | `src/models/qwen4_moe/vision_npu.cpp` |
| `EXTENSA_NPU_VISION_MAX_PATCHES` | 2048 | Largest number of patches per image on the NPU, clamped to 256–3200. | `src/models/qwen4_moe/vision_npu.cpp` |
| `EXTENSA_NPU_VISION_CACHE_DIR` | `$XDG_CACHE_HOME/extensa/npu-vision` (`~/.cache/...`); `%LOCALAPPDATA%\extensa\npu-vision` on Windows | OpenVINO compiled-model cache directory. | `src/models/qwen4_moe/vision_npu.cpp` |
| `EXTENSA_IGPU` | off | Boolean. Enables the Vulkan iGPU NVFP4 MoE co-processor. Not supported with `--expert-store mmap`. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_IGPU_MIN_U` | 8 | Smallest number of CPU-side unique experts in a decode step before work is offloaded to the iGPU, 2–64. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_IGPU_FRAC` | 0.45 | Fraction of those CPU-side experts sent to the iGPU, above 0.05 and up to 1.0. | `src/models/qwen4_moe/engine_init.cpp` |

## Diagnostics and overrides

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_CUDA_SYNC_TIMEOUT_MS` | 120000 | Watchdog for host waits on the GPU, in ms; `0` disables it. | `src/core/memory.cu` |
| `EXTENSA_PCIE_SYSFS` | on | `=0` skips reading the PCIe link speed from sysfs. | `src/core/memory.cu` |
| `EXTENSA_LOAD_PROFILE` | off | Boolean. Prints model-load timing. | `src/models/qwen4_moe/weights.cpp` |
| `EXTENSA_MOE_SUBPROFILE` | off | Any value except empty or one starting with `0` prints a per-stage MoE prefill timing breakdown. | `src/models/qwen4_moe/engine_prefill.cpp` |
| `EXTENSA_QSA_SUBPROFILE` | off | Exactly `1` prints a per-stage QSA prefill timing breakdown. | `src/models/qwen4_moe/engine_prefill.cpp` |

## Wave 5 fusion switches

F1–F6 independently enable the fusions below, subject to device, layout and shape checks.
Engine init reads them once. Unset, empty or `atoi == 0` disables a switch. All default off,
so no F1/F2 scratch is reserved by default.

Compared with `77dec51`, eligible non-bitplane B=1 Q6 GEMVs on large Blackwell use a new
PDL v2 warp kernel. Some unfused `lm_head` and HC/PLE launches now use PDL, which can
change graph dependencies. With PDL enabled, v2 defaults on at CC >= 120, including HC
and stream8 on 8 GB `sm_120`. These changes are independent of F1–F6.

| Key | Default | Effect | Source |
|---|---|---|---|
<<<<<<< HEAD
| `EXTENSA_W5_F1` | off | Fused q6 `hc_down` residual + per-stream RMSNorm prologue (`hc_read_fused_q6_fp8_batch_with_residual`, ResMode 1/2) replacing `gr_post_residual_rmsnorm` + the fused HC read at the single-token MLP HC read and the batched chunk MLP HC read (chunked at 8). Uses the init-time ping-pong R/inject scratch (R_in must not alias R_out; partial R overlap unsupported). P1 trigger timing is independent. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_W5_F2` | off | Fused BF16 router GEMV + top-8 + device route plan (`moe_router_bf16_top8_plan_batch`) for the BF16 `router_gate` path, batch <= 8 only; the Q6 router, the hybrid mapped-publish path and wider batches keep the legacy `gemv_bf16_batch`/`gemv_bf16` + `moe_router_top8_and_plan_batch` pair (which keeps the P3 early-trigger lever). Uses the init-time self-resetting retirement counter. Writes the standard separate ids/weights layout (`pack_weights_after_ids == false` semantics). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_W5_F3` | off | Fused GDN-out RMSNorm*sigmoid(z) + `gdn_out` Q6 GEMV (`gemv_q6_gdn_out_norm_gate_b1`) in the single-token FP16-state decode path: the recurrent window emits the raw output and one fused launch replaces the norm+gate epilogue + GEMV. B == 1 only; requires attn != z and 16 B alignment (else legacy). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_W5_F4` | off | Inline GDN conv1d + SiLU + L2-norm inside the recurrent window (`gdn_conv_silu_recurrent_window_f16`, incl. its `gdn_conv_hist_qk_update_kernel` follow-up) in the batched chunk GDN path, non-branching only. Branching verify/spec keeps the unfused `gdn_conv_silu_preprocess_window` + `gdn_recurrent_window_f16` pair (fused HasBranch is REG ~172). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_W5_F5` | off | Heterogeneous QSA `qsa_prep_qkv_rope` + `qsa_indexer_append_k` fusion (`qsa_prep_qkv_rope_and_indexer_append_i8_window`, one launch) in both the eager chunk path and the verify/spec path; supports linear + tree and INT8/INT4 KV identically to the unfused pair. Batch < 16 only: at batch >= 16 the fused launcher skips the legacy `launch_indexer_append_k_prefill` route, so the engine guard falls back to the unfused pair. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_W5_F6` | off | Tail group: (a) fused PLE key/val projections with in-kernel FP8 dequant (`gemv_q6_ple_key_val_fused`, B == 1); (b) PLE-2 `ple_norm_gate_conv_res_rmsnorm` (norm+gate+conv+residual+rmsnorm in one launch) for plain decode with `write_hist` and no branch tree only -- verify/spec keeps the 3-kernel path; (c) graphed embed + Layer-0 RMSNorm (`replicate_embed_and_rmsnorm_l0`, single + batched) -- the layer-0 attn RMSNorm is emitted by the fusion and NOT recomputed; (d) the W5A fused screened `lm_head` chain inside `gemv_q6_lmhead_screened_argmax_batch` (pass1 B == 1 fused when `w.cols <= 2048`, `seed_merge_eval`, `rescore_finalize`). `EXTENSA_W5_F6=0` keeps the unfused screened stages (`prep_x`, `pass1`, `seed_merge`, `eval`, `compact`, `rescore`, `finalize`). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_UNIFIED_SPEC_GRAPH` | off | Capture speculative acceptance and GDN, PLE and QSA commits in one graph on large Blackwell GPUs with all experts resident, DFlash2, FP16 GDN and zero RoPE delta. Requires `1 <= eff_k <= 64` and `1 <= V <= 16`. Constraints, host repetition penalties, relaxed greedy verification, greedy ReAnchor and CPU stochastic proposals use legacy verification. The tail uses one pinned params H2D before replay and one result D2H plus stream sync after replay. Up to eight keys cover greedy/stochastic, GDN f16/f16_inline and tree/linear. DFlash2 consumes device metadata on the next draft or commits immediately above eight rows. The engine attempts to pin and map the existing ~970 MiB host embedding table for device anchor lookup and keeps row uploads if mapping fails. Stochastic drafts still upload sampling and tree settings. Off leaves the legacy launches and VRAM budget unchanged. | `src/models/qwen4_moe/engine_init.cpp` |

## Mistral 5 (`--models=mistral5`)

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_M5_BULK_PREFILL` | on | Layer-major Mistral 5 prefill for prompts over 128 tokens (up to 16K tokens per pass, workspace borrowed from the VRAM expert cache). `0` keeps the 64-token chunk path. Needs DMA expert offload with pinned RAM. | `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_M5_PREFILL_MOE_V2` | on for Blackwell (`sm_120a`) | Boolean (`=0` disables). Uses V2 fused W4A8 grouped MXFP4 prefill kernels (`n16`/`n64`/`n128` with 2-stage `cp.async`, `z_split`, coalesced `float2` reductions, and fused Clamped ReLU² + block-32 MXFP8 epilogue eliminating `inter_f32`). Set `0` to roll back to V1 `n32`/`n8` W4A8 kernels. | `src/ops/gemv_moe_mxfp4.cu` |
| `EXTENSA_M5_DECODE_MOE_MODE` | `f16tc` on `sm_80`+, `simt_v2` below `sm_80` | Decode/verify MXFP4 routed expert kernel mode: `f16tc` (unified FP16-TC W4A16 `m16n8k16` + exact FP32 UE8M0 + fused `inter_f16` + zero-atomic router-order reduce), `simt_v2` (pure FP32 SIMT W4A16 fallback with hoisted unpack, tiled SMEM, and zero-atomic reduce), or `legacy` (original `PortableW4A16` per-row path). | `src/ops/gemv_moe_mxfp4_decode_tc.cu` |
| `EXTENSA_M5_DENSE_MODE` | `hybrid` | Override Mistral 5 dense weight quantization mode (`native`, `mxfp8`, `hybrid`). | `src/main.cpp` |
| `EXTENSA_M5_DRAFT_VOCAB` | `65536` | Lossless contiguous prefix row count scored by the Mistral 5 MTP draft `lm_head` (`MtpDraftVocabPolicy`, 1024-aligned, minimum `2048`). Covers all special tokens, all 256 byte tokens, and the top 64,280 Tekken BPE merges with zero copy / zero extra VRAM (`1/4` LM-head traffic per draft step). Set `262144` (full vocab) to disable pruning. Target `verify()` always scores the full vocabulary. | `src/models/mistral5/mtp_fast_draft.cpp` |
| `EXTENSA_M5_HYBRID_KEEP_BF16` | off | Boolean. In `hybrid` mode, opt in to BF16 for `attention.indexer.wk` and `routed_expert_down_proj` and checkpoint MXFP8 for `attention.indexer.wq_b`. Keeping the down projection in BF16 flipped a near tie on row 6 of the 26-token cold gate. | `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_M5_GDP_SCAN_V2` | on for `sm_80`+ | Boolean. FP16 Tensor Core 2-pass chunkwise WY prefill (`gdp_wy_prep_v2` + `gdp_wy_scan_v2`, 96-CTA 4x24 `DV=16`, ~23.6 KiB SMEM, FP32 register state, pow2-scaled FP16 `M/P`). `0` or `<sm_80` falls back to legacy FP32 SIMT WY prefill. | `src/models/mistral5/ops_gdp.cu` |
| `EXTENSA_M5_MIN_DRAFT_PROB` | `0.52` | Minimum top-1 probability required to keep a depth-0 draft with the Mistral 5 MTP head (finite float in `[0, 1]`). Overrides `EngineOptions::min_draft_prob`. | `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_M5_PREFILL_FP8_DENSE` | `1` on `sm_89`+ | Mistral 5 bulk prefill dense projection mode: `1`/`all` uses `cublasLt` FP8-TC with once-per-layer dequantization on all eligible dense projections; `qat_only` uses FP8-TC only on QAT-MXFP8 tensors and keeps BF16-native GDP/indexer-K/down/up projections in hoisted BF16; `0`/`off` keeps all bulk dense projections in hoisted BF16. | `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_M5_PIN_MTP_EXPERTS` | on when MTP is enabled and `expert_cache_slots >= 4096` | Boolean. Permanently preloads and pins all routed experts of the Mistral 5 MTP MoE layer (`layer = num_moe_layers`, 512 experts on Nano) in VRAM so LRU never evicts them, and skips host mailbox round-trips (`serve_routes`) and PCIe DMA on every MTP draft step. Allocated at the tail of the expert cache so bulk prefill `lend_slots` never disturbs pinned slots. | `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_M5_PIN_EARLY_LAYERS` | auto (up to 2 early MoE layers on 24+ GiB DMA hosts with `>= 8000` slots, keeping `>= 260` slots/layer for unpinned layers) | Non-negative integer (`0` disables). Permanently preloads and pins early trunk MoE layers (`0..N-1`) in VRAM so LRU never evicts them and decode/verify resolves their slots directly on GPU without host mailbox handoffs. Subject to the safety floor preserving at least `max(2 * top_k * window_rows, num_experts)` evictable LRU slots. | `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_M5_Q2_LMHEAD` | off | Boolean. Opt-in 2-bit (`Q2_32` `AsymZeroPoint`, ~253 MiB) screened `lm_head` (`gemv_q2_lmhead_screened_topk`, `max_cand = 512`, exact rescore against `head_.q6`/`head_.bf`/`head_.mx`) for greedy decode/verify argmax (`B=1..32`, tiled in chunks of 8) and MTP `draft_token()` (`K=16`). Default off pending Electra 100% 26-token recall verification. | `src/ops/gemv_q2_lmhead.cu`, `src/models/mistral5/engine_init.cpp`, `src/models/mistral5/engine_decode.cpp` |
| `EXTENSA_M5_SERIAL_MOE` | off | Disable `shortcut_moe_pos1` cross-stream / CPU overlap and execute routed MXFP4 experts serially after the sequence mixer (for parity testing and A/B debugging). | `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_M5_SUFFIX_DRAFT` | auto | Boolean override for Mistral 5 zero-GPU-cost suffix/lookup drafting (`B <= 32`). `1` enables suffix/lookup even with `--no-mtp`; `0` disables suffix/lookup even when MTP is active. Unset enables suffix/lookup when MTP is enabled or in automatic draft mode. | `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_M5_DSA_TC_PREFILL` | on for Blackwell (`sm_120a`) | Boolean. Enables the L4 Mistral 5 DSA fast path: `QMMA.SF` FP8 Tensor-Core indexer scoring, 2-launch bit-exact GVR Top-K selection, `ldmatrix.trans`/`cp.async` MQA prefill, and direct 528 B/tok FP8-KV Tensor-Core MQA prefill. Set `0` to roll back to the legacy SIMT indexer, radix/tiled Top-K, and BF16-workspace MQA prefill kernels. | `src/models/mistral5/ops_dsa.cu` |
| `EXTENSA_CPU_OFF_ON_FAST_LINK` | auto | Mistral 5 uses GPU DMA for pinned experts on SM 12.x PCIe 5 x16 or faster, and keeps the most recently used experts in VRAM (LRU). Set 0 to force CPU decode misses or 1 to force DMA. | `src/models/mistral5/engine_init.cpp` |
| `EXTENSA_M5_DMA_CPU_MISS` | off | Boolean, Mistral 5, only meaningful with DMA mode on (`EXTENSA_CPU_OFF_ON_FAST_LINK`). Keeps the pinned host expert store and the VRAM LRU cache, but computes cold expert misses on the AVX-512 CPU MXFP4 pool in parallel with GPU hot-expert execution instead of DMAing multi-MB expert weights over PCIe; only the ~12 KB latent input/output vectors cross the link. The first single-token decode retires GPU-resolved routing and CUDA graphs, so decode and verify windows take the host-routed hybrid path (verify goes row by row) and suffix/lookup drafting (gated on GPU routing in `speculative_step`) stays off; the first decode token may print one graph-capture fallback notice per GDP block group. Decode misses are not promoted into VRAM (prefill chunks keep their existing LRU admission), so every decode miss is recomputed on the CPU. Off until A/B-proven against GPU-only DMA cold decode (gate: KLD <= 0.025, top-1 100% on the 26-token check). | `src/models/mistral5/engine_init.cpp`, `src/models/mistral5/engine_decode.cpp` |
=======
| `EXTENSA_W5_F1` | off | Fused q6 `hc_down` residual + per-stream RMSNorm prologue (`hc_read_fused_q6_fp8_batch_with_residual`, ResMode 1/2) replacing `gr_post_residual_rmsnorm` + the fused HC read at the single-token MLP HC read and the batched chunk MLP HC read (chunked at 8). Uses the init-time ping-pong R/inject scratch (R_in must not alias R_out; partial R overlap unsupported). P1 trigger timing is independent. | `src/models/qwen4_moe/engine_decode.cpp`, `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_W5_F2` | off | Fused BF16 router GEMV + top-8 + device route plan (`moe_router_bf16_top8_plan_batch`) for the BF16 `router_gate` path, batch <= 8 only; the Q6 router, the hybrid mapped-publish path and wider batches keep the legacy `gemv_bf16_batch`/`gemv_bf16` + `moe_router_top8_and_plan_batch` pair (which keeps the P3 early-trigger lever). Uses the init-time self-resetting retirement counter. Writes the standard separate ids/weights layout (`pack_weights_after_ids == false` semantics). | `src/models/qwen4_moe/engine_decode.cpp`, `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_W5_F3` | off | Fused GDN-out RMSNorm*sigmoid(z) + `gdn_out` Q6 GEMV (`gemv_q6_gdn_out_norm_gate_b1`) in the single-token FP16-state decode path: the recurrent window emits the raw output and one fused launch replaces the norm+gate epilogue + GEMV. B == 1 only; requires attn != z and 16 B alignment (else legacy). | `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_W5_F4` | off | Inline GDN conv1d + SiLU + L2-norm inside the recurrent window (`gdn_conv_silu_recurrent_window_f16`, incl. its `gdn_conv_hist_qk_update_kernel` follow-up) in the batched chunk GDN path, non-branching only. Branching verify/spec keeps the unfused `gdn_conv_silu_preprocess_window` + `gdn_recurrent_window_f16` pair (fused HasBranch is REG ~172). | `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_W5_F5` | off | Heterogeneous QSA `qsa_prep_qkv_rope` + `qsa_indexer_append_k` fusion (`qsa_prep_qkv_rope_and_indexer_append_i8_window`, one launch) in both the eager chunk path and the verify/spec path; supports linear + tree and INT8/INT4 KV identically to the unfused pair. Batch < 16 only: at batch >= 16 the fused launcher skips the legacy `launch_indexer_append_k_prefill` route, so the engine guard falls back to the unfused pair. | `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_W5_F6` | off | Tail group: (a) fused PLE key/val projections with in-kernel FP8 dequant (`gemv_q6_ple_key_val_fused`, B == 1); (b) PLE-2 `ple_norm_gate_conv_res_rmsnorm` (norm+gate+conv+residual+rmsnorm in one launch) for plain decode with `write_hist` and no branch tree only -- verify/spec keeps the 3-kernel path; (c) graphed embed + Layer-0 RMSNorm (`replicate_embed_and_rmsnorm_l0`, single + batched) -- the layer-0 attn RMSNorm is emitted by the fusion and NOT recomputed; (d) the W5A fused screened `lm_head` chain inside `gemv_q6_lmhead_screened_argmax_batch` (pass1 B == 1 fused when `w.cols <= 2048`, `seed_merge_eval`, `rescore_finalize`). `EXTENSA_W5_F6=0` keeps the unfused screened stages (`prep_x`, `pass1`, `seed_merge`, `eval`, `compact`, `rescore`, `finalize`). | `src/models/qwen4_moe/engine_decode.cpp`, `src/ops/gemv_q6_lmhead.cu` |
| `EXTENSA_UNIFIED_SPEC_GRAPH` | off | Capture speculative acceptance and GDN, PLE and QSA commits in one graph on large Blackwell GPUs with all experts resident, DFlash2, FP16 GDN and zero RoPE delta. Requires `1 <= eff_k <= 64` and `1 <= V <= 16`. Constraints, host repetition penalties, relaxed greedy verification and CPU stochastic proposals use legacy verification. The tail uses one pinned params H2D before replay and one result D2H plus stream sync after replay. Up to eight keys cover greedy/stochastic, GDN f16/f16_inline and tree/linear. DFlash2 consumes device metadata on the next draft or commits immediately above eight rows. The engine attempts to pin and map the existing ~970 MiB host embedding table for device anchor lookup and keeps row uploads if mapping fails. Stochastic drafts still upload sampling and tree settings. Off leaves the legacy launches and VRAM budget unchanged. | `src/models/qwen4_moe/engine_decode_spec.cpp`, `src/models/qwen4_moe/engine_init.cpp`, `src/models/qwen4_moe/dflash2.cpp` |
>>>>>>> b8879fa (chore: remove Tier-2 superseded kernels, dead ends, and always-on toggles (S1-S3, S5))
