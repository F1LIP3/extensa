// Dedicated AVX2 + FMA translation unit for CPU MXFP4 compact & raw kernels.
#include "extensa/ops/detail/cpu_mxfp4_avx2_common.hpp"

namespace extensa::ops::mxfp4_detail {

#if EXTENSA_MXFP4_AVX2_ENABLED
namespace {
constexpr KernelOps kOpsAvx2{
    &run_task_one_avx2_impl<false>,
    &run_task_batch_avx2_impl<false>,
    &run_raw_one_avx2_impl<false>,
    &reduce_add_avx2,
    &accum_add_avx2,
};
}  // namespace

const KernelOps& kernel_ops_avx2() { return kOpsAvx2; }
#else
const KernelOps& kernel_ops_avx2() { return kernel_ops_scalar(); }
#endif

}  // namespace extensa::ops::mxfp4_detail
