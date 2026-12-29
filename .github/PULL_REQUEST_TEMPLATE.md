## Summary

<!-- What changed and why? One logical change per PR. -->

## Verification

- [ ] `./build/extensa-test --cpu-only` passes
- [ ] Relevant `tools/` and `scripts/` self-tests pass (see `CONTRIBUTING.md`)
- [ ] `docs/ENV.md` updated if any `EXTENSA_*` variable was added, changed, or removed
- [ ] Change preserves portability across `sm_61`–`sm_120a`, Linux, and Windows MSVC (and experimental backends stay opt-in)

## GPU / Kernel Receipts (required for inference-path changes)

<!-- Delete or mark N/A if this PR does not touch CUDA/CPU kernels, weight packing, KV/cache formats, or the inference path. See CONTRIBUTING.md for thresholds. -->

- **Fidelity (`tools/eval_kld.py`):** GPU, model, prompt set, mean KLD (`<= 0.025`), `p95`, `max`
- **Speed (`tools/bench_ab.py`):** paired A/B/B/A output (plus `--aa` noise floor if claiming a speedup)
- **Prefill (`--prefill-stride`, if applicable):** repeatability + accuracy vs full decode gold
