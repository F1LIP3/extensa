// Dedicated AVX-VNNI (256-bit VEX vpdpbusd) translation unit for CPU MXFP4 compact & raw kernels.
#include "extensa/ops/detail/cpu_mxfp4_avx2_common.hpp"

namespace extensa::ops::mxfp4_detail {

#if EXTENSA_MXFP4_AVX2_ENABLED && (defined(__AVXVNNI__) || (defined(_MSC_VER) && !defined(__clang__) && _MSC_VER >= 1934 && defined(__AVX2__)))
namespace {
constexpr KernelOps kOpsAvxVnni{
    &run_task_one_avx2_impl<true>,
    &run_task_batch_avx2_impl<true>,
    &run_raw_one_avx2_impl<true>,
    &reduce_add_avx2,
    &accum_add_avx2,
};
}  // namespace

const KernelOps& kernel_ops_avxvnni() { return kOpsAvxVnni; }
#else
const KernelOps& kernel_ops_avxvnni() { return kernel_ops_avx2(); }
#endif

}  // namespace extensa::ops::mxfp4_detail
