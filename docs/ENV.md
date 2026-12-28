# Environment variables

Every `EXTENSA_*` environment variable the runtime reads, grouped by area. Run `python3 -B scripts/check_env_docs.py --list` for the live list of keys and the files that read them. CI fails when a key is read in `src/` or `include/` but missing here, or listed here but no longer read.

**Stability:** every key on this page is an unstable tuning or diagnostic knob, not part of the `v1.0.0` public surface (see [STABILITY.md](STABILITY.md)). Keys may change, change default, or disappear in any release. A CLI flag, where one exists, is the supported way to set the same thing.

Conventions:

- **Boolean** keys use `atoi`: `0` turns the feature off, any other integer turns it on. Unset or empty keeps the default. Some keys only check for exactly `0` (marked "`=0` disables").
- Numeric keys outside the stated range are ignored unless the entry says the value is clamped.
- "Blackwell" means compute capability 12.x (`sm_120a`); "Ada" means `sm_89`.
- Unless the entry names another model, a key applies to `qwen4_moe`.

## Quick reference

Most users should prefer the documented CLI flags and leave environment variables unset. The table below lists the handful of keys most commonly used for validation, benchmarking, and diagnostics; every key is documented in full in the sections that follow. Reproduction commands are in [`scripts/reproduce_v1.sh`](../scripts/reproduce_v1.sh).

| Use case | Key | Setting |
|---|---|---|
| KLD gold reference (BF16 dense + INT8 KV; NVFP4 routed experts) | `EXTENSA_DENSE_BF16` | `=1` |
| Cold prompt benchmarks (disable cross-request suffix cache) | `EXTENSA_SUFFIX_CACHE` | `=0` |
| Deterministic prefill bits (fixed-point routed MoE sum) | `EXTENSA_DETERMINISTIC_PREFILL` | `=1` |
| Disable CUDA decode graphs for eager debugging | `EXTENSA_DECODE_GRAPH` | `=0` |
| Cap CPU MoE worker threads explicitly | `EXTENSA_CPU_THREADS` | `<N>` |
| Disable `io_uring` (container seccomp fallback) | `EXTENSA_IOURING_DISABLE` | `=1` |
| Print model-load timing breakdown | `EXTENSA_LOAD_PROFILE` | `=1` |

## Memory and VRAM

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_MODEL_DIR` | `~/.local/share/extensa` | Root for `up` and installer checkpoints. | `src/core/up.cpp` |
| `EXTENSA_VRAM_RECLAIM` | on | Boolean. VRAM reclaim policy with FP8 dense weights: INT8 DFlash2 drafter KV ring and the matching workspace/memory plan. Required by `EXTENSA_VRAM_RECLAIM_WEIGHTS`. | `include/extensa/models/qwen4_moe/config.hpp` |
| `EXTENSA_VRAM_RECLAIM_WEIGHTS` | off | Boolean. When `EXTENSA_VRAM_RECLAIM` is on (and `EXTENSA_DENSE_BF16` is off), compresses router gate BF16 to Q6_32 and (if both `EXTENSA_HC_NVFP4` and `EXTENSA_HC_UP_NVFP4` are off) `hc.up` FP8 to Q6_256. Off by default because it changes routing numerics. | `include/extensa/models/qwen4_moe/config.hpp` |
| `EXTENSA_SC6_SCALES` | auto (on for constrained VRAM, off on 24+ GB GPUs where all 10,240 8-bit experts + surplus fit) | Boolean. Lossless 6-bit packed UE4M3 scales for routed NVFP4 experts (saves 48 KiB per expert). Not used with `--expert-store mmap`. | `include/extensa/models/qwen4_moe/config.hpp` |
| `EXTENSA_SHARED_NVFP4` | off | Boolean. Opt-in NVFP4 packing for the shared expert (`+33` VRAM slots on 8 GB GPUs; off by default so INT8 KV stays `<= 0.025` across dense+sparse positions and INT4 KV passes the 3,321-row corpus mean). Ignored on `sm_61` and with `EXTENSA_DENSE_BF16`. | `src/models/qwen4_moe/config.cpp` |
| `EXTENSA_HC_NVFP4` | off | Boolean. Opt-in NVFP4 packing for both `hc.down` and `hc.up` (overrides `EXTENSA_HC_UP_NVFP4=0`). Ignored on `sm_61` and with `EXTENSA_DENSE_BF16`. | `src/models/qwen4_moe/config.cpp` |
| `EXTENSA_HC_UP_NVFP4` | off | Boolean. Opt-in NVFP4 packing for `hc.up` (`+43` VRAM slots on 8 GB GPUs; off by default so INT8 KV stays `<= 0.025` across dense+sparse positions and INT4 KV passes the 3,321-row corpus mean). Ignored on `sm_61` and with `EXTENSA_DENSE_BF16`. | `src/models/qwen4_moe/config.cpp` |
| `EXTENSA_DENSE_BF16` | off | Boolean. Keeps dense weights in BF16 instead of on-load FP8 packing; this is the BF16 gold path for KLD. Also part of the prefix-cache model fingerprint. | `src/models/qwen4_moe/weights.cpp`, `src/main.cpp` |
| `EXTENSA_VRAM_HEADROOM_MIB` | `--vram-headroom` (64) | VRAM left free when sizing the expert cache, 16–1024 MiB. Overrides the CLI value. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_VRAM_KV_PAGES` | auto | Caps the number of QSA KV pages kept in VRAM (`>= 0`, capped at the context's page count). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_KV_HOST_CAP_PAGES` | auto (spill when host `MemAvailable` drops below 2.5 GiB + 1 page) | Caps KV pages held in host RAM before NVMe spill (`>= 0`). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_KV_PREFETCH_3L` | on | Boolean. Enables 3-layer-ahead async sparse KV prefetch on a dedicated non-blocking CUDA copy stream (`kv_prefetch_stream_`): while the 3 GDN+MoE layers preceding each QSA layer compute on the main stream, hot cold-host KV layer slices are DMA-staged into a double-buffered VRAM staging pool and synced via `cudaStreamWaitEvent` right before QSA attention. Zero VRAM cost when all KV pages fit in VRAM (staging allocates lazily only once KV pages spill to host RAM). Set `=0` to disable for A/B comparison. | `include/extensa/models/qwen4_moe/kv_prefetch.hpp`, `src/models/qwen4_moe/engine_init.cpp`, `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_MAX_VRAM_SLOTS` | auto | Caps the number of VRAM expert-cache slots (`>= 0`). | `src/models/qwen4_moe/weights.cpp` |
| `EXTENSA_PIN_HEADROOM_MIB` | about 2.5 GiB | Host RAM left unpinned when pinning the expert arena, 256–16384 MiB. | `src/core/memory.cu` |
| `EXTENSA_PIN_SLAB_MIB` | 512 | Size of each pinned slab, 2–4096 MiB. | `src/core/memory.cu` |
| `EXTENSA_PIN_MAX_MIB` | unlimited | Upper bound on pinned host memory (`>= 0` MiB). Replaces the removed duplicate pin-ceiling knob (`..._PIN_CEILING_MIB`): if you set it, set this one to the smaller of the two old values (including `0`). | `src/core/memory.cu` |
| `EXTENSA_DISABLE_THP_PIN` | off | Boolean. Skips the 2 MiB-aligned transparent-hugepage pinned arena and its host registration. | `src/core/memory.cu` |
| `EXTENSA_CPU_THP` | on | Boolean. Advises transparent hugepages on the CPU MoE expert arena. | `src/core/memory.cu` |
| `EXTENSA_PLE_CACHE_MB` | 8, 64 or 256 MiB | In-RAM PLE row cache (1–256 MiB). `--ple-cache-mb` takes precedence. The default is 8 MiB below 24 GiB total RAM and 64 MiB otherwise. With at least 48 GiB total and 32 GiB available RAM, non-mmap experts and buffered reads, the default rises to 256 MiB. `--direct-ple` disables that increase. | `src/models/qwen4_moe/engine_init.cpp` |

## Prefill and decode

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_MAX_PREFILL_BATCH` | 16384 | Largest prefill megabatch in tokens (values from 256 up to 16384). | `src/models/qwen4_moe/engine_prefill_cache.cpp` |
| `EXTENSA_PREFILL_CPU_SHARE` | auto-tuned | Fraction of prefill MoE work sent to the CPU, clamped to 0.0–1.0. | `src/models/qwen4_moe/engine_internal.hpp` |
| `EXTENSA_PREFILL_FP8_TC` | on for `sm_89`+ (`dump-hidden`: set from `--fp8-tc`, default `0`) | `=0` disables FP8 tensor-core prefill GEMMs. Cannot enable them below `sm_89`. `dump-hidden` overrides it from `--fp8-tc` (BF16 dense by default, which is closer to the BF16 model). | `src/ops/gemm.cu` |
| `EXTENSA_PREFILL_FP8_FAST_ACCUM` | on | Boolean. Uses cuBLASLt FP8 fast accumulation in prefill. | `src/ops/gemm.cu` |
| `EXTENSA_PREFILL_FP4_TC` | on for `sm_100`+ (`dump-hidden`: forced off) | `=0` disables FP4 tensor-core grouped MoE prefill kernels. Needs a CUDA toolkit with FP4 support. `dump-hidden` unconditionally forces it to `0` (W4A16 MoE prefill). | `src/ops/gemv_moe_nvfp4_prefill.cu`, `include/extensa/models/qwen4_moe/hidden_dump.hpp` |
| `EXTENSA_DETERMINISTIC_PREFILL` | off (`dump-logits`, `dump-hidden`: on) | Boolean, read at engine init. On all-VRAM GPUs, batched prefill sums routed-expert outputs exactly in fixed point, so repeat runs give identical bits instead of float-atomic order noise. Costs 16 KiB/token of prefill scratch and about 13% prefill speed on the RTX 5090. `dump-logits` enables it unless set to `0`; `dump-hidden` forces it on. | `src/models/qwen4_moe/engine_init.cpp`, `src/main.cpp` |
| `EXTENSA_PREFILL_MOE_OPT` | on for Blackwell | Boolean. Blackwell grouped NVFP4 MoE prefill path; setting it on also enables it on `sm_100`. | `src/ops/gemm_blackwell.cu` |
| `EXTENSA_PREFILL_QSA_WAVE_OPT` | on for `sm_120`+ with `>= 64 MiB` L2 | Boolean. Enables the compact 4-CTA/SM XOR-swizzled 2Q INT8-KV sparse/dense QSA prefill kernel (`qsa_prefill_sparse_i8_tc_2q_opt_kernel`) and wave-aligned super-tile window sizing. | `src/models/qwen4_moe/ops_qsa_prefill.cu`, `src/models/qwen4_moe/engine_prefill.cpp` |
| `EXTENSA_PREFILL_AUX_OVERLAP` | on for `sm_120`+ with `>= 64 MiB` L2 | Boolean. Overlaps independent prefill work on `moe_aux_stream_` (shared expert vs routed NVFP4 MoE, QSA indexer vs QKV RoPE/KV pack, GDN `w_z` FP8 projection vs `gdn_conv_silu` + `gdn_wy_prefill`). | `src/models/qwen4_moe/ops_qsa_prefill.cu`, `src/models/qwen4_moe/engine_prefill.cpp` |
| `EXTENSA_PREFILL_FUSE_NEXT_HC` | on for `sm_120`+ with `>= 64 MiB` L2 | Boolean. Defers `add_gated_shared_batch` into the next layer's `gr_rmsnorm_fp8_inject` (SMEM-staged load-once across 4 HC streams) on eligible all-GPU FP8-TC prefill layers (exact FP32 FMA order; eliminates 38 launches and `block_out` round-trip traffic). | `src/models/qwen4_moe/ops_qsa_prefill.cu`, `src/models/qwen4_moe/ops_hc_ple.cu`, `src/models/qwen4_moe/engine_prefill.cpp` |
| `EXTENSA_GDN_WY_V4` | on for Blackwell | Boolean. Gated DeltaNet chunkwise WY prefill v4 kernel; off falls back to v3. | `include/extensa/models/qwen4_moe/gdn_prefill_v4.cuh` |
| `EXTENSA_QSA_QMMA_SF` | on for Blackwell | Boolean. `QMMA.SF` scaled tensor-core path for QSA attention. | `src/models/qwen4_moe/ops_qsa_common.cuh` |
| `EXTENSA_PLE_FUSED` | on | `=0` disables the fused PLE prefill path. | `src/models/qwen4_moe/engine_prefill.cpp` |
| `EXTENSA_DECODE_GRAPH` | auto | On `sm_75` and newer, graphs default on when all 10,240 experts reside in VRAM and no CPU-only SC6 outliers remain. They default off on hybrid setups (including 8 GB laptops) and `sm_61`. Set `0` for eager execution or `1` to request graphs where supported. | `src/models/qwen4_moe/decode_graph.cpp` |
| `EXTENSA_L2_PERSIST` | `auto` (on for GPUs with `>= 48` MiB L2 such as RTX 5090 96 MiB L2; off on smaller GPUs) | CUDA L2 persisting set-aside (`cudaLimitPersistingL2CacheSize`) and `cudaAccessPolicyWindow` (`Persisting`/`Streaming`, `hitRatio=1.0`) for hot decode states and activations on the decode stream and inside captured CUDA Graph nodes. Accepts `auto`, `0`/`off`/`false`, or `1`/`on`/`true`. Reset cleanly on teardown/sleep via `cudaCtxResetPersistingL2Cache()`. | `src/core/memory.cu` |
| `EXTENSA_L2_PERSIST_MB` | auto (bounded by `min(persistingL2CacheMaxSize, L2 / 2, runtime_vram)`) | Optional explicit persisting L2 set-aside target in MiB (`0` disables; positive values are clamped to `persistingL2CacheMaxSize`). | `src/core/memory.cu` |
| `EXTENSA_FULL_CUDA_GRAPH` | auto (on when safe: all-VRAM `sm_75`+) | Boolean. Enables full-step CUDA Graph capture extensions for `B=1` and `B=8`: captures the embed-to-HC prologue and `B=2..8` verify `lm_head` tail inside the single all-VRAM graph, reads dynamic `rope_delta` from the 64 B device-side `DecodeGraphParams` (`d_step_meta`) so multimodal decode never breaks graph replay, and enables flat non-conditional per-layer graphs (plus `B=1` redirect) on hybrid GPUs when set to `1`. Set `0` to opt out while keeping legacy `EXTENSA_DECODE_GRAPH` behavior (`EXTENSA_DECODE_GRAPH=0` still disables all decode graphs). | `src/models/qwen4_moe/decode_graph.cpp` |
| `EXTENSA_WIDE_VERIFY_GRAPH` | `2` on large Blackwell `all_vram`, `0` otherwise | Integer (`0`, `1`, `2`), read once. Controls greedy wide-verify width on large Blackwell (`>= 128` SMs) `all_vram` hosts. `2` (default) caps greedy SAM/Shadow-SAM/Suffix-cache verify width at `8` so all verify rounds stay in fast `V<=8` CUDA graphs; `1` captures/replays the `V=16` verify graph and snaps `V` in `9..15` to `8`; `0` restores legacy eager `V=10..16`. Always `0` on `< 128`-SM / 8 GB / hybrid GPUs. | `src/models/qwen4_moe/decode_graph.cpp`, `src/models/qwen4_moe/engine_decode.cpp`, `src/models/qwen4_moe/engine_decode_spec.cpp` |
| `EXTENSA_SPEC_ROUND_TIMING` | `0` | Opt-in (`=1`). Prints a single end-of-request `[spec-timing]` breakdown line (`draft`, `verify`, `accept`, `rollback`, `commit`, `host_gap`, `total ms/r`, `sam`, `avg_V`, `avg_AL`) to `stderr` with zero extra CUDA syncs and zero overhead when off. | `src/server/http_server_sse.cpp`, `src/main.cpp` |
| `EXTENSA_PDL` | on (only effective on `sm_90`+) | Boolean. Programmatic dependent launch between kernels. | `src/core/memory.cu` |
| `EXTENSA_MOE_STREAM8` | on for `sm_89`+ | Boolean. Streams decode MoE experts in groups of eight. | `src/ops/gemv_moe_nvfp4_decode.cu` |
| `EXTENSA_LMHEAD_TOPK_PIPE` | on | Boolean. Pipelined `lm_head` top-k. | `src/ops/gemv_q6_lmhead.cu` |
| `EXTENSA_CPU_THREADS` | physical-core count from topology discovery | Worker threads for CPU-side MoE experts. `qwen4_moe`: at least 1, clamped to the hardware thread count. Setting it also turns off the hybrid thread-count auto-probe. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_CPU_SPIN_MODE` | `auto` | How CPU workers wait: `auto`, `hybrid`, `short`, `tpause` (also `umwait`, `waitpkg`) or `legacy`. Unknown values mean `auto`. | `src/ops/cpu_nvfp4.cpp`, `src/ops/cpu_nvfp4_kernels.cpp` |
| `EXTENSA_PCORE_SPIN_US` | 35 | Microseconds a P-core busy-spins before a low-power wait. CPU pool: 0–20000; decode device join: clamped to 0–500. | `src/ops/cpu_nvfp4_kernels.cpp`, `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_CPU_DOWN_PF16` | on | Boolean. FP16 prefetch for the CPU expert down projection. | `src/ops/cpu_nvfp4.cpp` |
| `EXTENSA_CPU_HYBRID_AUTO` | on | Boolean. Lets the CPU pool probe P-core/E-core thread counts on hybrid CPUs. | `src/ops/cpu_nvfp4.cpp` |

Eligible single-token (B=1) decode steps use the all-VRAM graph path. Branching verification can replay only dense attention rounds that end within the indexer budget (2,048 tokens by default). Sparse branching rounds run eagerly.

The graph threshold is separate from host memory release. Releasing the host expert arena requires all experts in VRAM, no CPU-only outliers, 1,024 prefill scratch slots and room for at least one hot KV page. That requires 11,271 slots with INT8 KV or 11,268 with INT4 KV. A zero VRAM page cap keeps the host arena.

## Speculation and DFlash2

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_SPEC_RELAXED` | off | Relaxed speculative acceptance, same syntax as `--spec-relaxed`: `1`/`on`/`true` = 0.5/1.2, `TAU` or `TAU/H`, `0`/`off` disables. `--spec-relaxed` overrides it. Output is no longer exactly the target distribution. | `src/models/qwen4_moe/spec_tree.cpp` |
| `EXTENSA_DFLASH_REANCHOR` | off | Boolean. Opt-in ReAnchor: reuses rejected-row target state to re-anchor DFlash2 proposals after a one-token insertion shift. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_SAM_SKIP_DRAFT` | on | Boolean. Skips drafter runs when the suffix automaton already has a long enough match. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_SAM_SKIP_MIN_MATCH` | 5 | Match length that triggers a draft skip, clamped to 3–64. Setting it marks the threshold as explicit, so the per-request adaptive threshold is not applied. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_DRAFT_VOCAB` | 40960, or the full vocabulary for multilingual prompts | Fixed drafter vocabulary limit, 0–248320 (0 = full). Setting it turns off online vocabulary widening. | `src/models/qwen4_moe/engine_prefill_cache.cpp`, `src/models/qwen4_moe/engine_decode_spec.cpp` |
| `EXTENSA_SUFFIX_CACHE` | on | Boolean. Cross-request suffix-cache drafting over both recent generated outputs (priority 1) and incoming prompt/tool-observation tokens (priority 2, strictly lossless at `T=0` and `T>0`). Setting `=0` disables both prompt and output lookup with zero allocation. | `include/extensa/models/qwen4_moe/suffix_cache.hpp` |
| `EXTENSA_SUFFIX_PROMPT_MAX_TOKENS` | `16384` | Tail token cap indexed per prompt/tool-observation into the suffix cache's separate prompt ring, clamped to `0`–`65536` (`0` disables prompt indexing while keeping output suffix lookup active; negative or malformed values fall back to `16384`). | `include/extensa/models/qwen4_moe/suffix_cache.hpp` |
| `EXTENSA_ALL_VRAM_ADAPTIVE_V` | `0` | All-VRAM adaptive verify width. `0` (default) = legacy `SpecCostModel`; `1` = online 2-parameter GPU-MoE unique-expert slope with a `{3, 5, 8}` bucketed ladder; `2` = causal `compute_causal_trim_window` snapped to `{3, 5, 8}`. Only the exact strings `1` and `2` are accepted; anything else (including malformed or overflowing values) falls back to `0`. Only activates when every routed expert is VRAM-resident on large Blackwell (`all_vram`); 8 GB hybrid / RTX 5060 keep bit-identical legacy output. | `src/models/qwen4_moe/dflash2.cpp` |
| `EXTENSA_ALL_VRAM_TRIM_TAU` | `0.30` sampled / `0.22` greedy | Causal-trim survival threshold used when `EXTENSA_ALL_VRAM_ADAPTIVE_V=2`; values `<= 0` or non-finite fall back to the per-mode default. | `src/models/qwen4_moe/spec_tree.cpp` |
| `EXTENSA_DRAFT_TEMP_SCALE` | `0.60` | DFlash2 stochastic draft shaping temperature multiplier, clamped to `[0.2, 1.5]`. Applied only on all-VRAM large Blackwell; 8 GB hybrid / RTX 5060 keep the historical `0.60` constant even when set. | `src/models/qwen4_moe/spec_tree.cpp` |
| `EXTENSA_DRAFT_TOP_P` | `0.90` | DFlash2 stochastic draft top-p cap, clamped to `(0, 1]`; values `<= 0` fall back to the default. Applied only on all-VRAM large Blackwell; 8 GB hybrid / RTX 5060 keep the historical `0.90` cap even when set. | `src/models/qwen4_moe/spec_tree.cpp` |

## Cache and I/O

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_EXPERT_STORE` | `ram` | Expert store mode, `ram` or `mmap` (Linux only). `--expert-store` overrides it. | `src/core/expert_store.cpp`, `src/core/up.cpp` |
| `EXTENSA_EXPERT_STORE_PATH` | auto | Backing file for the mmap expert store. `--expert-store-path` overrides it. | `src/core/expert_store.cpp` |
| `EXTENSA_EXPERT_STORE_MADV` | `random` | `madvise` hint for the mmap expert store: `random`, `normal` or `sequential`. Any other value is an error. | `src/models/qwen4_moe/weights.cpp` |
| `EXTENSA_FAST_LOAD` | on | Boolean. Fast model load and warm reuse of host expert memory. | `src/models/qwen4_moe/weights.cpp`, `src/main.cpp` |
| `EXTENSA_PREFIX_CACHE_DISK_MIB` | `serve`: 2048 when at least 16 GiB of disk is free; otherwise 0 | Disk prefix-cache budget in MiB (`0` disables). `--prefix-cache-disk-mib` overrides it. Setting either one counts as explicit and turns off the automatic `serve` default. | `src/core/radix_prefix_cache.cpp`, `src/main.cpp` |
| `EXTENSA_PREFIX_CACHE_DIR` | XDG cache directory | Disk prefix-cache directory. `--prefix-cache-dir` overrides it. | `src/core/radix_prefix_cache.cpp` |
| `EXTENSA_PREFIX_CACHE_WRITE_MODE` | `lazy` | `lazy` keeps prefixes in RAM during active turns and flushes on idle, sleep, shutdown or eviction; `eager` writes every turn. Any other value is an error. | `src/core/radix_prefix_cache.cpp` |
| `EXTENSA_PREFIX_LOGIT_CACHE` | on | `=0` disables the prefix logit cache. | `src/models/qwen4_moe/engine_cache.cpp` |
| `EXTENSA_IDLE_THINK_COMPACT` | on | Boolean. Runs preemptible idle `<think>`-strip prefix compaction in `serve` for Qwen4 multi-turn chats when reasoning is omitted in history (uses extra idle GPU prefill; returned text is unchanged; `=0` disables). | `src/server/http_server_sse.cpp` |
| `EXTENSA_MULTIMODAL_CACHE` | on | `0`, `false` or `off` disables caching of image encodings. | `src/models/qwen4_moe/engine_prefill_cache.cpp` |
| `EXTENSA_KV_NVME_SPILL` | on | `=0` disables spilling KV pages to NVMe. | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_KV_SPILL_DIR` | prefix-cache directory, else `kv-spill` next to the default prefix-cache directory | Directory for the KV spill file (created `0700`). | `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_IOURING_DISABLE` | off | Boolean (`1` only). Skip `io_uring` and serve NVMe reads with synchronous buffered `pread()`. The same fallback starts automatically when `io_uring_setup` returns `EPERM`, `EACCES`, `ENOSYS` or `EOPNOTSUPP` (Docker/Kubernetes default seccomp, `kernel.io_uring_disabled`). | `src/core/io_uring_store.cpp` |
| `EXTENSA_IOURING_TIMEOUT_MS` | 10000 | `io_uring` read timeout in ms, capped at 600000. | `src/core/io_uring_store.cpp` |
| `EXTENSA_IOURING_WORKERS` | auto (from core count) | `io_uring` worker count. Prefill I/O threads: 1–16. Kernel `io-wq` workers: 1–32. | `src/core/io_uring_store.cpp` |
| `EXTENSA_PLE_MT_URING` | on | `=0` disables the multi-threaded `io_uring` PLE prefill reader. | `src/core/io_uring_store.cpp` |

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

## Internal A/B switches

These switches exist for paired A/B kernel gating (`tools/bench_ab.py`) and architecture bring-up. Normal users should leave all of them unset.

### Blackwell decode and kernel switches

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_PDL_EARLY_TRIGGER` | on | Boolean, read once (unset or empty = on). Moves the trigger earlier for HC up (P1), MoE combine (P2), router planning (P3), GR residual RMSNorm (P4) and stream8 gate/up (P6). Setting `0` keeps the late trigger at these sites. P2/P4 preloads remain. PLE and tail triggers have fixed positions, including the cluster trigger before the inject tail. | `src/ops/gemv_q6.cu`, `src/ops/gemv_moe_nvfp4_decode.cu`, `src/models/qwen4_moe/dflash2_ops.cu`, `src/models/qwen4_moe/ops_hc_ple.cu` |
| `EXTENSA_MOE_L2_HINTS` | on inside `EXTENSA_MOE_T8_PIPE` (CUDA `>= 13.4`), off in legacy `stream8` | Boolean. Controls Blackwell `L2::cache_hint` (`evict_first`) streaming hints on NVFP4 MoE `stream8` decode/verify weights and block scales. When unset, defaults **on** inside `EXTENSA_MOE_T8_PIPE` on CUDA `>= 13.4` (`CUDART_VERSION >= 13040`) and **off** in legacy `stream8`; `=1` enables it in legacy `stream8` too, and `=0` forces it **off** in both paths. Strictly gated to large Blackwell (`>= 128` SMs); ignored on 8 GB / smaller GPUs. Requesting `1` on CUDA `< 13.4` builds logs a one-time diagnostic and runs as a safe no-op (`StreamHints=false`). | `src/ops/gemv_moe_nvfp4_decode.cu` |
| `EXTENSA_MOE_T8_PIPE` | on for large Blackwell (`>= 128` SMs), off otherwise | Boolean, read once. Enables large-Blackwell `sm_120a` software-pipelined NVFP4 MoE decode/verify kernels (`H=2048, I=512, B=1..8, U<=64`): double-buffered `Stream8WFrag` `gate_up` (8 CTAs/SM, `STACK:0`, immediate post-`pdl_wait()` trigger) and `DownPar=4` `Stream8Frag` `down`/`down_fused` (`__launch_bounds__(512, 1)`, `STACK:0`, pre-`pdl_wait()` settled router/plan header & first-4-experts W2 prefetch, SMEM `s_u_tok`/`s_u_w` cache, single-step fused epilogue, and default-on `L2::cache_hint` `evict_first` on CUDA `>= 13.4` unless `EXTENSA_MOE_L2_HINTS=0`). Strictly gated to large Blackwell (`>= 128` SMs, non-`sm_61`); `=0` reverts to legacy `stream8` for A/B comparison. Never alters 8 GB / RTX 5060. | `src/ops/gemv_moe_nvfp4_decode.cu` |
| `EXTENSA_BW120_E4_KERNELS` | on for large Blackwell (`>= 128` SMs), off otherwise | Boolean. Enables Track E4 large-Blackwell decode/verify kernel upgrades: early `pdl_trigger()` on hot DFlash2 NVFP4 kernels + 256-CTA 8-row/CTA `df2_nvfp4_gemv_f16in` (`L.o` / `L.down`), pre-`gate_up_bw` `ev_moe_join_` wait restoring all 40 direct `gate_up_bw -> down_bw` PDL edges, 256-CTA 1-row/CTA BF16 router GEMV (`B=5..8`), and bitmask-inverted `B<=8` router top-8 + plan (0-ULP bit-exact). Setting `0` restores legacy paths. Strictly gated to large Blackwell (`>= 128` SMs, non-`sm_61`); ignored on 8 GB / smaller GPUs. | `src/ops/gemv_moe_nvfp4_decode.cu`, `src/ops/gemv_q6.cu`, `src/models/qwen4_moe/dflash2_ops.cu` |
| `EXTENSA_Q6_B1_VEC` | on for large Blackwell (`>= 128` SMs), off otherwise | Boolean. Unified-`Q6_32` single-token (`B=1`) vector/HFMA2 kernels (`gemv_q6_warp_pdl_vec`, and dedicated `B=1` `gdn_inputs`/`qsa_inputs` HFMA2 kernels; the 516-CTA `B=1` `hc.down` retile is always on for large Blackwell). Strictly gated to large Blackwell (`>= 128` SMs, non-`sm_61`); `=0` falls back to the legacy `B=1` kernels for A/B comparison. Never alters 8 GB / smaller GPUs. | `src/ops/gemv_q6.cu` |
| `EXTENSA_LB_BATCH_RETILE` | off | Boolean, read once. `=1` enables the large Blackwell (`>= 128` SMs) `B=2..8` decode retile: HalfTile `hc.down`/`hc.up` (260/256 CTAs) and the wide shared-expert MXFP8 grids. Off by default because on the RTX 5090 it made DFlash2 verify rounds about 0.2 ms slower (paired `bench_ab`, CI excluding zero); `B>1` then uses the split8 shape (132/128 full-tile CTAs, TwoN shared expert) while `B=1` keeps its 516/512-CTA plans. Never alters 8 GB / smaller GPUs. | `src/ops/gemv_q6.cu`, `include/extensa/ops/detail/large_blackwell_grid.hpp` |
| `EXTENSA_SMALL_BW_ROUTER_PDL` | on | Boolean, read once (unset or empty = on). Small Blackwell / hybrid GPUs only (`< 128` SMs, PDL v2): the `B=2..8` BF16 MoE router GEMV (`[256, 2048]`, `gemv_bf16_batch`) runs as a PDL kernel that issues its weights before `pdl_wait()`, reuses activations across 2 rows per CTA at `B>=5`, and triggers its dependent early. Bit-exact with the legacy block kernel. On the RTX 5060 Laptop the HC read -> router chain is 0.2-1.8 us faster per layer (`tools/mb_small_bw.sh router`). `=0` restores the legacy launch for A/B. Never alters large Blackwell. | `src/ops/gemv_fp8_bf16.cu` |
| `EXTENSA_SMALL_BW_HC_OPT` | on | Boolean, read once (unset or empty = on). Small Blackwell / hybrid GPUs only (`< 128` SMs, PDL v2): `hc_read_fused_q6_fp8_batch` (`B=1..8`) runs 128-CTA SplitK=8 Q6 `hc.down` (100% pre-wait preload, `evict_first`, split-batch `uint4` `block_inject`, 4-warp coalesced FP16 partial stores in the existing 32 KB scratch — 0 extra VRAM) and 128-CTA OneTile FP8 `hc.up` (lower registers / higher occupancy, `evict_first`, 4-warp coalesced stores). Eliminates the 64-CTA 2.46-wave imbalance on 26-SM GPUs. `=0` restores the legacy 64/68-CTA SplitK=4 path for A/B. Never alters large Blackwell. | `src/ops/gemv_q6.cu` |
| `EXTENSA_SMALL_BW_SHARED_MXFP8` | on | Boolean, read once (unset or empty = on). Small Blackwell / hybrid GPUs only (`< 128` SMs, PDL v2, `B=1..8`, `hidden >= 4*inter`): `shared_expert_fused_mxfp8_batch` runs a PDL-chained 129-CTA SplitK=2 full-tile `m16n8k16` TC gate+up kernel (eliminating the 33-CTA 1.27-wave tail on 26 SMs; FP32 partials reuse idle `out_dev` — 0 extra VRAM), a 16-CTA L2-resident SwiGLU reduction, and a 128-CTA full-preload `evict_first` `shared_down` kernel. `=0` restores the legacy 33-CTA non-PDL path for A/B. Never alters large Blackwell. | `src/ops/gemv_fp8_bf16.cu` |
| `EXTENSA_FUSED_MOE_EPILOGUE` | auto (on for all-VRAM large Blackwell; strictly off on hybrid / 8 GB GPUs) | Boolean. Fuses `routed + sigmoid(shared_gate) * shared_out`, the 4-stream HC post-residual write, and optional next-layer per-stream RMSNorm into the `stream8` MoE down-projection epilogue (joining the forked shared expert right before `down_stream8` so `shared_expert` still overlaps router + `gate_up`). Eliminates intermediate `d_b_block_out_` round-trips and 40 `moe_combine_post_residual_rmsnorm` launches on B=1 decode and B=2..8 verify (CUDA-graph and Wave 5C unified spec-graph safe). Setting `=0` forces the legacy unfused combine path for A/B/B/A gating; setting `=1` never activates on hybrid / non-large-Blackwell GPUs (`0` extra VRAM on 8 GB RTX 5060). | `src/ops/gemv_moe_nvfp4_decode.cu`, `src/models/qwen4_moe/engine_init.cpp`, `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_B1_MOE_VEC` | off | Boolean, read once. `=1` opts in (large Blackwell only). Off by default because on the RTX 5090 it made plain `B=1` decode about 13% slower than `stream8` (paired runs; turning off both this and `EXTENSA_B1_FUSIONS` restores Wave 1 plain speed). Dedicated single-token (`B=1`) warp-vector NVFP4 routed MoE kernels (`nvfp4_grouped_gate_up_b1_vec`: 1024 CTAs, zero SMEM/barriers; `nvfp4_grouped_down_b1_vec{_fused}`: 512 CTAs across all 170 SMs, 8 KiB SMEM `inter_f16` staging, zero MMA waste). Strictly gated to large Blackwell (`>= 128` SMs, non-`sm_61`) and `B=1` only; Unset or `=0` uses `stream8`. Never alters 8 GB / RTX 5060 or `B>1`. | `src/ops/gemv_moe_nvfp4_decode.cu` |
| `EXTENSA_B1_FUSIONS` | off | Boolean, read once. `=1` opts in (large Blackwell only). Off by default because on the RTX 5090 they made plain `B=1` decode about 16% slower than the unfused path (paired runs). Large-Blackwell single-token (`B=1`) plain-decode fusions: 256-CTA 4-warp BF16 router+top-8+plan, fused `gdn_out_norm_gate + post_residual_rmsnorm` (30L) & `qsa_o + post_residual_rmsnorm` (10L), QSA `prep+idx_append`, and Embed+L0 / PLE-1/2 fusions. Strictly gated to large Blackwell (`>= 128` SMs, non-`sm_61`) and `B=1` only; Unset or `=0` uses the unfused paths. Never alters 8 GB / RTX 5060 or `B>1`. | `src/ops/gemv_q6.cu`, `src/ops/gemv_fp8_bf16.cu`, `src/models/qwen4_moe/engine_init.cpp`, `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_B1_GDN_RECURRENT` | on for large Blackwell (`>= 128` SMs), off otherwise | Boolean, read once. Standalone gate for the 512-CTA zero-SMEM `gdn_recurrent_b1_f16` kernel (`B=1`, non-branching, `write_state=true`, 0-ULP bit-exact), decoupled from `EXTENSA_B1_FUSIONS`. Strictly gated to large Blackwell (`>= 128` SMs); `=0` falls back to `gdn_recurrent_window_f16` for A/B comparison. Never alters 8 GB / RTX 5060 or `B>1`. | `src/models/qwen4_moe/ops_gdn.cu` |
| `EXTENSA_BW120_HC_SHARED` | on for large Blackwell (`>= 128` SMs), off otherwise | Boolean, read once (unset or empty = on). Large Blackwell (`>= 128` SMs, `sm_90+` cluster launch) only: enables the 4-CTA DSM cluster fused RMSNorm + Q6_32 `hc.down` + `block_inject` kernel, the 1024-CTA 2-warp A16 FP8 `hc.up+mix` kernel, the 256-CTA PDL BF16 router GEMV, and the 513/512-CTA 2-warp `uint4` MXFP8 shared-expert SwiGLU + Down/SharedScale kernels across `B=1..8`. Set `=0` to restore the legacy large-Blackwell paths for A/B/B/A comparison. Never alters `< 128`-SM GPUs (e.g. 8 GB RTX 5060); on `>= 128`-SM large Blackwell, router and shared-expert paths require `all_vram` while HC cluster kernels run on packed Q6+FP8 decode. | `src/ops/gemv_q6.cu`, `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_B1_LMHEAD_VEC` | on for large Blackwell (`>= 128` SMs), off otherwise | Boolean, read once. Standalone gate for the 680-CTA `B=1` vector screened greedy `lm_head` 4-launch chain (`q6_screen_pass1_argmax_b1_vec_kernel`, bit-exact argmax), decoupled from `EXTENSA_B1_FUSIONS`. Strictly gated to large Blackwell (`>= 128` SMs, non-`sm_61`); `=0` falls back to the standard screened `lm_head` chain for A/B comparison. Never alters 8 GB / RTX 5060 or `B>1`. | `src/ops/gemv_q6_lmhead.cu` |

### Wave 5 fusion switches

F1–F6 independently enable the fusions below, subject to device, layout and shape checks.
Engine init reads them once. Unset, empty or `atoi == 0` disables a switch. All default off,
so no F1/F2 scratch is reserved by default.

Compared with `77dec51`, eligible non-bitplane B=1 Q6 GEMVs on large Blackwell use a new
PDL v2 warp kernel. Some unfused `lm_head` and HC/PLE launches now use PDL, which can
change graph dependencies. With PDL enabled, v2 defaults on at CC >= 120, including HC
and stream8 on 8 GB `sm_120`. These changes are independent of F1–F6 and
`EXTENSA_PDL_EARLY_TRIGGER`.

| Key | Default | Effect | Source |
|---|---|---|---|
| `EXTENSA_W5_F1` | off | Fused q6 `hc_down` residual + per-stream RMSNorm prologue (`hc_read_fused_q6_fp8_batch_with_residual`, ResMode 1/2) replacing `gr_post_residual_rmsnorm` + the fused HC read at the single-token MLP HC read and the batched chunk MLP HC read (chunked at 8). Uses the init-time ping-pong R/inject scratch (R_in must not alias R_out; partial R overlap unsupported). P1 trigger timing is independent. | `src/models/qwen4_moe/engine_decode.cpp`, `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_W5_F2` | off | Fused BF16 router GEMV + top-8 + device route plan (`moe_router_bf16_top8_plan_batch`) for the BF16 `router_gate` path, batch <= 8 only; the Q6 router, the hybrid mapped-publish path and wider batches keep the legacy `gemv_bf16_batch`/`gemv_bf16` + `moe_router_top8_and_plan_batch` pair (which keeps the P3 early-trigger lever). Uses the init-time self-resetting retirement counter. Writes the standard separate ids/weights layout (`pack_weights_after_ids == false` semantics). | `src/models/qwen4_moe/engine_decode.cpp`, `src/models/qwen4_moe/engine_init.cpp` |
| `EXTENSA_W5_F3` | off | Fused GDN-out RMSNorm*sigmoid(z) + `gdn_out` Q6 GEMV (`gemv_q6_gdn_out_norm_gate_b1`) in the single-token FP16-state decode path: the recurrent window emits the raw output and one fused launch replaces the norm+gate epilogue + GEMV. B == 1 only; requires attn != z and 16 B alignment (else legacy). | `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_W5_F4` | off | Inline GDN conv1d + SiLU + L2-norm inside the recurrent window (`gdn_conv_silu_recurrent_window_f16`, incl. its `gdn_conv_hist_qk_update_kernel` follow-up) in the batched chunk GDN path, non-branching only. Branching verify/spec keeps the unfused `gdn_conv_silu_preprocess_window` + `gdn_recurrent_window_f16` pair (fused HasBranch is REG ~172). | `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_W5_F5` | off | Heterogeneous QSA `qsa_prep_qkv_rope` + `qsa_indexer_append_k` fusion (`qsa_prep_qkv_rope_and_indexer_append_i8_window`, one launch) in both the eager chunk path and the verify/spec path; supports linear + tree and INT8/INT4 KV identically to the unfused pair. Batch < 16 only: at batch >= 16 the fused launcher skips the legacy `launch_indexer_append_k_prefill` route, so the engine guard falls back to the unfused pair. | `src/models/qwen4_moe/engine_decode.cpp` |
| `EXTENSA_W5_F6` | off | Tail group: (a) fused PLE key/val projections with in-kernel FP8 dequant (`gemv_q6_ple_key_val_fused`, B == 1); (b) PLE-2 `ple_norm_gate_conv_res_rmsnorm` (norm+gate+conv+residual+rmsnorm in one launch) for plain decode with `write_hist` and no branch tree only -- verify/spec keeps the 3-kernel path; (c) graphed embed + Layer-0 RMSNorm (`replicate_embed_and_rmsnorm_l0`, single + batched) -- the layer-0 attn RMSNorm is emitted by the fusion and NOT recomputed; (d) the W5A fused screened `lm_head` chain inside `gemv_q6_lmhead_screened_argmax_batch` (pass1 B == 1 fused when `w.cols <= 2048`, `seed_merge_eval`, `rescore_finalize`). `EXTENSA_W5_F6=0` keeps the unfused screened stages (`prep_x`, `pass1`, `seed_merge`, `eval`, `compact`, `rescore`, `finalize`). | `src/models/qwen4_moe/engine_decode.cpp`, `src/ops/gemv_q6_lmhead.cu` |
| `EXTENSA_UNIFIED_SPEC_GRAPH` | off | Capture speculative acceptance and GDN, PLE and QSA commits in one graph on large Blackwell GPUs with all experts resident, DFlash2, FP16 GDN and zero RoPE delta. Requires `1 <= eff_k <= 64` and `1 <= V <= 16`. Constraints, host repetition penalties, relaxed greedy verification, greedy ReAnchor and CPU stochastic proposals use legacy verification. The tail uses one pinned params H2D before replay and one result D2H plus stream sync after replay. Up to eight keys cover greedy/stochastic, GDN f16/f16_inline and tree/linear. DFlash2 consumes device metadata on the next draft or commits immediately above eight rows. The engine attempts to pin and map the existing ~970 MiB host embedding table for device anchor lookup and keeps row uploads if mapping fails. Stochastic drafts still upload sampling and tree settings. Off leaves the legacy launches and VRAM budget unchanged. | `src/models/qwen4_moe/engine_decode_spec.cpp`, `src/models/qwen4_moe/engine_init.cpp`, `src/models/qwen4_moe/dflash2.cpp` |
