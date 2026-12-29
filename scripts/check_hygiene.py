#!/usr/bin/env python3
"""Reject new sprint names and test includes of private source headers."""

import argparse
import re
import sys
import tempfile
import tokenize
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "include", "tests")
CPP_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".inl",
                ".ipp", ".comp", ".glsl"}
SPRINT = r"(?:[wp]\d+|(?:phase|sprint|wave)[_-]?\d+)"
SPRINT_FILE = re.compile(rf"(?:^|[_-]){SPRINT}(?=[_-]|$)|[_-]v\d+$", re.IGNORECASE)
SPRINT_SYMBOL = re.compile(rf"(?:^|_){SPRINT}(?=_)", re.IGNORECASE)
SPRINT_TEST_SUFFIX = re.compile(rf"_{SPRINT}$", re.IGNORECASE)
CPP_TOKEN = re.compile(
    r'R"(?P<delimiter>[^\s()\\]{0,16})\([\s\S]*?\)(?P=delimiter)"'
    r'|//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|(?<!\w)\'(?:\\.|[^\'\\\n])*\''
)
REACH_IN = re.compile(r'^[^\S\n]*#[^\S\n]*include[^\S\n]*["<]'
                      r'((?:\./)*(?:\.\./(?:\./)*)+src/[^">\n]+)[">]', re.MULTILINE)
FUNCTION_NAME = re.compile(r"\b([A-Za-z_]\w*)(?=\s*\()")
TEST_NAME = re.compile(r"\b(test_\w+)\b", re.IGNORECASE)

# Wave 3C/3D will drain this baseline as tests and private headers are reorganized.
# Removed entries are harmless. Symbol names can move with reorganized tests.
LEGACY_ALLOWLIST = {
    "files": {
        "include/extensa/models/qwen4_moe/gdn_prefill_v4.cuh",
        "include/extensa/models/qwen4_moe/w5_fusions.hpp",
        "tests/test_w1_cpu.hpp",
        "tests/test_w2_lmhead.hpp",
        "tests/test_w2_prefill.hpp",
        "tests/test_w2_sc6.hpp",
        "tests/test_w2_spec.hpp",
        "tests/test_w5_gdn_qsa.hpp",
        "tests/test_w5_q6_fusions.hpp",
        "tests/test_w5_router.hpp",
        "tests/test_w5_spec_fold.hpp",
        "tests/test_w5_tail_ple.hpp",
    },
    "symbols": {
        "W5_ASSERT_MSG_FMT",
        "run_all_w2_sc6_tests",
        "run_w1_cpu_tests_and_microbench",
        "run_w1_qsa_gdn_suite",
        "run_w2_lmhead_tests_and_microbench",
        "run_w2_prefill_tests_and_microbench",
        "run_w2_spec_tests",
        "run_w4_b1_moe_down_parity",
        "run_w5_gdn_qsa_tests",
        "run_w5_q6_fusion_tests",
        "run_w5_router_tests",
        "run_w5_tail_ple_parity_tests",
        "set_w1_all_positive",
        "test_p1_cpu_topology_physical_cores",
        "test_p1_iouring_timeout_and_pread_fallback",
        "test_p1_ple_cache_layout",
        "test_phase10_cost_model_and_reanchor",
        "test_phase10_indexer_128k",
        "test_phase11_auto_config",
        "test_phase11_gpu_rep_penalty_philox_and_verify_ple",
        "test_phase2_kernels_parity",
        "test_phase3_decode_spec_promo_and_partial_pin",
        "test_phase4_decode_pcie_split_and_inplace_promo",
        "test_phase4_dflash2_kernels",
        "test_phase5_kernel_floor_and_pdl",
        "test_phase6_disk_prefix_cache",
        "test_phase6_kernels",
        "test_phase8_elastic_paged_kv",
        "test_phase9_draft_gather_and_gpu_selector",
        "test_prefill_phase1_megabatch_hybrid_and_ple",
        "test_prefill_phase2_fp4_tc_hc_and_qsa",
        "test_sparse_w2_benchmark",
        "test_w1_dense_2tok_and_orescale",
        "test_w1_gdn_norm_v2",
        "test_w1_gvr_topk_and_52cta_indexer",
        "test_w1_qmma_sf",
        "test_w2_long_prefill_dense_bench",
        "test_w2_moe_and_dense_prefill_bench",
        "test_w2_multiturn_boundary_compaction",
        "test_w2_prefix_logit_cache_bit_exact",
        "test_w2_router_hc_fusions",
        "test_w2_router_packed_d2h_and_zero_spill",
        "test_w2_s57_pacing_convergence",
        "test_w2_sc6",
        "test_w2_shadow_view_sam",
        "test_w4_b1_moe_down_parity",
        "test_w4_shared_expert_mxfp8_b1_b8",
        "test_w5_f1_hc_residual_parity",
        "test_w5_f3_gdn_out_b1_parity",
        "test_w5_f6_ple_key_val_parity",
        "test_w5_fused_bf16_router_top8_plan_parity",
        "test_w5_gdn_conv_silu_recurrent_parity",
        "test_w5_gdn_qsa_parity",
        "test_w5_q6_fusion_parity",
        "test_w5_qsa_prep_append_fusion_parity",
        "test_w5_router_top8_plan_parity",
        "test_w5_spec_fold",
        "test_w5_spec_fold_branch_b_dist_src_parity",
        "test_w5_spec_fold_df2_anchor_embed_parity",
        "test_w5_spec_fold_gdn_ple_commit_parity",
        "test_w5_spec_fold_greedy_accept_parity",
        "test_w5_spec_fold_parity",
        "test_w5_spec_fold_qsa_parity",
        "test_w5_spec_fold_stochastic_accept_parity",
        "test_w5_tail_ple",
        "test_w5_tail_ple_parity",
        "test_wave0_p0_safety_cpu",
        "w5_alloc_router_state",
        "w5_assert_plans_match",
        "w5_assert_res_eq",
        "w5_back_to_back_unsynced_run",
        "w5_bits_equal_f32",
        "w5_d2h",
        "w5_d2h_and_assert_parity",
        "w5_f32",
        "w5_f32_to_bf16",
        "w5_f32_to_bf16_trunc",
        "w5_fill_f32",
        "w5_fill_scenario",
        "w5_graph_replay_run",
        "w5_h2d",
        "w5_hash32",
        "w5_host_postprocess",
        "w5_launch_fused",
        "w5_lcg",
        "w5_max_abs_diff",
        "w5_poison_fused_outputs",
        "w5_router_parity_run",
        "w5_run_reference",
        "w5_tok",
        "w5_uniform",
        "w5_upload_inputs",
    },
    "includes": {
        ("tests/test_core_server_cache.cpp", "../src/core/cache_paths.hpp"),
        ("tests/test_core_server_protocol.cpp", "../src/ops/cpu_nvfp4_internal.hpp"),
        ("tests/test_main.cpp", "../src/core/cache_paths.hpp"),
        ("tests/test_main.cpp", "../src/core/setup/setup_internal.hpp"),
        ("tests/test_main.cpp", "../src/models/qwen4_moe/vision_npu_probe.hpp"),
    },
}


def mask_cpp(source, keep_strings=False):
    def mask(match):
        token = match[0]
        if keep_strings and token.startswith('"'):
            return token
        return "".join("\n" if char == "\n" else " " for char in token)

    return CPP_TOKEN.sub(mask, source)


def test_symbols(path):
    if path.suffix == ".py":
        with tokenize.open(path) as source:
            tokens = (token for token in tokenize.generate_tokens(source.readline)
                      if token.type not in {tokenize.COMMENT, tokenize.NL})
            previous = None
            for token in tokens:
                if token.type == tokenize.NAME and token.string.startswith("test_"):
                    yield token.string
                if token.string == "(" and previous and previous.type == tokenize.NAME:
                    yield previous.string
                previous = token
    elif path.suffix in CPP_SUFFIXES:
        code = mask_cpp(path.read_text(encoding="utf-8"))
        yield from FUNCTION_NAME.findall(code)
        yield from TEST_NAME.findall(code)


def scan(root):
    found = {"files": set(), "symbols": set(), "includes": Counter()}
    for dirname in SCAN_DIRS:
        base = root / dirname
        if not base.is_dir():
            raise ValueError(f"missing scan directory {base}")
        for path in base.rglob("*"):
            if not path.is_file() or "__pycache__" in path.relative_to(base).parts:
                continue
            rel = path.relative_to(root).as_posix()
            if SPRINT_FILE.search(path.stem):
                found["files"].add(rel)
            if dirname != "tests":
                continue
            for name in test_symbols(path):
                if SPRINT_SYMBOL.search(name) or (
                    name.lower().startswith("test_") and SPRINT_TEST_SUFFIX.search(name)
                ):
                    found["symbols"].add((rel, name))
            if path.suffix in CPP_SUFFIXES:
                source = path.read_text(encoding="utf-8")
                # Splicing happens before C++ preprocessing, including in directives.
                source = source.replace("\\\n", "")
                for header in REACH_IN.findall(mask_cpp(source, keep_strings=True)):
                    found["includes"][rel, header] += 1
    return found


def violations(found, allowlist):
    errors = [f"{path}: sprint-named file" for path in sorted(found["files"] - allowlist["files"])]
    errors.extend(f"{path}: sprint-named test symbol {name}"
                  for path, name in sorted(found["symbols"]) if name not in allowlist["symbols"])
    errors.extend(f"{path}: private source include {header}"
                  for (path, header), count in sorted(found["includes"].items())
                  if count > 1 or (path, header) not in allowlist["includes"])
    return errors


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for dirname in SCAN_DIRS:
            (root / dirname).mkdir()
        legacy = root / "tests/test_w2_legacy.cpp"
        legacy.write_text('#include "../src/legacy.hpp"\nvoid test_w2_legacy() {}\n', encoding="utf-8")
        allowed = {
            "files": {"tests/test_w2_legacy.cpp"},
            "symbols": {"test_w2_legacy"},
            "includes": {("tests/test_w2_legacy.cpp", "../src/legacy.hpp")},
        }
        assert not violations(scan(root), allowed)
        with legacy.open("a", encoding="utf-8") as source:
            source.write('#include "../src/legacy.hpp"\n')
        assert violations(scan(root), allowed) == ["tests/test_w2_legacy.cpp: private source include ../src/legacy.hpp"]
        legacy.unlink()
        legitimate = root / "tests/test_protocol.cpp"
        legitimate.write_text(
            '// void test_w100_comment() {}\n/* #include "../src/comment.hpp" */\n'
            'const char* example = R"(void test_p1_example() {})";\n'
            '#include "extensa/core/runtime_config.hpp"\nvoid test_protocol() {}\n', encoding="utf-8"
        )
        assert not violations(scan(root), allowed), "stale entries and source examples must be harmless"
        (root / "include/w100_extension.hpp").touch()
        (root / "src/phase-6-build.cpp").touch()
        with legitimate.open("a", encoding="utf-8") as source:
            source.write('void test_p1_new() {}\nvoid run_wave12_tuning() {}\n'
                         '# include /* private */ <../src/legacy.hpp>\n')
        assert violations(scan(root), allowed) == [
            "include/w100_extension.hpp: sprint-named file",
            "src/phase-6-build.cpp: sprint-named file",
            "tests/test_protocol.cpp: sprint-named test symbol run_wave12_tuning",
            "tests/test_protocol.cpp: sprint-named test symbol test_p1_new",
            "tests/test_protocol.cpp: private source include ../src/legacy.hpp",
        ]
    print("PASS: check_hygiene self-test (legacy entries, stale entries and new violations)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0

    try:
        found = scan(ROOT)
        errors = violations(found, LEGACY_ALLOWLIST)
    except (OSError, ValueError, SyntaxError, tokenize.TokenError) as exc:
        errors = [str(exc)]
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    symbols = {name for _, name in found["symbols"]}
    print(f"PASS: hygiene ({len(found['files'])} legacy files, {len(symbols)} legacy test symbols, "
          f"{len(found['includes'])} legacy test includes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
