#pragma once

#include "extensa/kit/spec_tree.hpp"
#include "extensa/kit/spec_verify.hpp"

namespace extensa::models::qwen4_moe {

using ::extensa::kit::DraftTreeConfig;
using ::extensa::kit::ShadowViewSam;
using ::extensa::kit::SpecRelaxedConfig;
using ::extensa::kit::TreeSpecDesc;
using ::extensa::kit::TreeVerifyHostResult;
using ::extensa::kit::all_vram_trim_override;
using ::extensa::kit::all_vram_trim_tau;
using ::extensa::kit::causal_trim_tau;
using ::extensa::kit::choose_stoch_alt_branch_width;
using ::extensa::kit::compute_causal_trim_window;
using ::extensa::kit::diff_reapply_prefix;
using ::extensa::kit::diff_strip_prefix_view;
using ::extensa::kit::draft_shaping_eff_top_p;
using ::extensa::kit::draft_shaping_fixed_mult;
using ::extensa::kit::draft_shaping_scale;
using ::extensa::kit::draft_shaping_top_p;
using ::extensa::kit::json_escape_for_string;
using ::extensa::kit::json_unescape_view;
using ::extensa::kit::kStochBetaGrid;
using ::extensa::kit::kStochBetaGridSize;
using ::extensa::kit::parse_spec_relaxed_spec;
using ::extensa::kit::predict_poly_progression;
using ::extensa::kit::quantize_all_vram_verify_width;
using ::extensa::kit::select_optimal_tree_topology;
using ::extensa::kit::spec_relaxed_from_env;
using ::extensa::kit::verify_tree_spectr_gbv_host;

namespace kernels {
using ::extensa::kit::VerifyAcceptResult;
using ::extensa::kit::verify_accept_stochastic_batch_ex;
}  // namespace kernels

}  // namespace extensa::models::qwen4_moe
