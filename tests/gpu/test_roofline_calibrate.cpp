#include "test_roofline_calibrate.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace extensa::tests {
namespace {

// The probe kernels are PTX, JIT-compiled by the driver for whatever GPU is present
// (sm_61 .. sm_120a), so this file stays a plain C++ translation unit.
constexpr const char* kProbePtx = R"PTX(
.version 7.0
.target sm_61
.address_size 64

.visible .entry ex_empty()
{
    ret;
}

.visible .entry ex_read(.param .u64 p_src, .param .u64 p_n, .param .u64 p_out, .param .u32 p_verify)
{
    .reg .pred %p<3>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    ld.param.u32 %r22, [p_verify];
    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_n];
    ld.param.u64 %rd3, [p_out];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd3, %rd3;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %nctaid.x;
    mul.wide.u32 %rd4, %r1, %r2;
    cvt.u64.u32 %rd5, %r3;
    add.u64 %rd4, %rd4, %rd5;
    mul.wide.u32 %rd6, %r4, %r2;
    shl.b64 %rd7, %rd6, 4;
    shl.b64 %rd8, %rd6, 2;
    mov.u32 %r20, 0;
    sub.u64 %rd13, %rd8, %rd6;
    add.u64 %rd9, %rd4, %rd13;
    setp.ge.u64 %p1, %rd9, %rd2;
    @%p1 bra DONE;
    shl.b64 %rd10, %rd4, 4;
    add.u64 %rd10, %rd1, %rd10;
    shl.b64 %rd11, %rd7, 2;
LOOP:
    ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd10];
    add.u64 %rd12, %rd10, %rd7;
    ld.global.v4.u32 {%r9, %r10, %r11, %r12}, [%rd12];
    add.u64 %rd12, %rd12, %rd7;
    ld.global.v4.u32 {%r13, %r14, %r15, %r16}, [%rd12];
    add.u64 %rd12, %rd12, %rd7;
    ld.global.v4.u32 {%r17, %r18, %r19, %r21}, [%rd12];
    add.u32 %r20, %r20, %r5;
    add.u32 %r20, %r20, %r6;
    add.u32 %r20, %r20, %r7;
    add.u32 %r20, %r20, %r8;
    add.u32 %r20, %r20, %r9;
    add.u32 %r20, %r20, %r10;
    add.u32 %r20, %r20, %r11;
    add.u32 %r20, %r20, %r12;
    add.u32 %r20, %r20, %r13;
    add.u32 %r20, %r20, %r14;
    add.u32 %r20, %r20, %r15;
    add.u32 %r20, %r20, %r16;
    add.u32 %r20, %r20, %r17;
    add.u32 %r20, %r20, %r18;
    add.u32 %r20, %r20, %r19;
    add.u32 %r20, %r20, %r21;
    add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd9, %rd9, %rd8;
    setp.lt.u64 %p2, %rd9, %rd2;
    @%p2 bra LOOP;
DONE:
    setp.eq.u32 %p1, %r22, 0;
    @%p1 bra NOVERIFY;
    red.global.add.u32 [%rd3], %r20;
    bra.uni END;
NOVERIFY:
    setp.ne.u32 %p1, %r20, 2134567891;
    @%p1 bra END;
    st.global.u32 [%rd3], %r20;
END:
    ret;
}
)PTX";

#define ROOF_CHECK(call)                                                                   \
    do {                                                                                   \
        const cudaError_t roof_err_ = (call);                                              \
        if (roof_err_ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[roofs] %s failed: %s\n", #call, cudaGetErrorString(roof_err_)); \
            return false;                                                                  \
        }                                                                                  \
    } while (0)

struct Roofs {
    double dram_read_gb_s = 0, dram_read_median_gb_s = 0;
    double l2_read_gb_s = 0;
    double pcie_h2d_gb_s = 0, pcie_d2h_gb_s = 0;
    double host_read_gb_s = 0;
    double launch_eager_us = 0, launch_graph_us = 0;
    int host_threads = 0;
};

struct Probe {
    cudaLibrary_t lib = nullptr;
    const void* empty = nullptr;
    const void* read = nullptr;
    unsigned blocks = 0;
    unsigned threads = 256;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    uint32_t* sink = nullptr;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

// Times `reps` back-to-back read sweeps over `count` uint4 elements; returns GB/s per trial.
// `words` is a host copy of the buffer (pseudo-random, so no DRAM compression can help). One
// verify launch first sums every word the kernel reads, so an index bug that skips or
// double-reads elements fails the calibration instead of inflating GB/s.
bool time_read(Probe& p, const void* buf, size_t count, const std::vector<uint32_t>& words, int reps,
               int trials, std::vector<double>& out) {
    const size_t total_threads = size_t(p.blocks) * p.threads;
    unsigned blocks = p.blocks;
    if (count < 4 * total_threads) blocks = unsigned(std::max<size_t>(1, count / (4 * p.threads)));
    const size_t quad = size_t(4) * blocks * p.threads;
    unsigned long long used = (count / quad) * quad;
    unsigned verify = 1;
    void* args[] = {&buf, &used, &p.sink, &verify};
    ROOF_CHECK(cudaMemsetAsync(p.sink, 0, sizeof(uint32_t), p.stream));
    ROOF_CHECK(cudaLaunchKernel(p.read, dim3(blocks), dim3(p.threads), args, 0, p.stream));
    uint32_t got = 0;
    ROOF_CHECK(cudaMemcpyAsync(&got, p.sink, sizeof(got), cudaMemcpyDeviceToHost, p.stream));
    ROOF_CHECK(cudaStreamSynchronize(p.stream));
    uint32_t want = 0;
    for (size_t i = 0; i < size_t(used) * 4; ++i) want += words[i];
    if (got != want) {
        std::fprintf(stderr, "[roofs] read coverage mismatch: %u elements, sum %u != %u\n",
                     unsigned(used), got, want);
        return false;
    }
    verify = 0;
    for (int t = -1; t < trials; ++t) {  // t == -1 is warm-up
        ROOF_CHECK(cudaEventRecord(p.start, p.stream));
        for (int r = 0; r < reps; ++r)
            ROOF_CHECK(cudaLaunchKernel(p.read, dim3(blocks), dim3(p.threads), args, 0, p.stream));
        ROOF_CHECK(cudaEventRecord(p.stop, p.stream));
        ROOF_CHECK(cudaEventSynchronize(p.stop));
        float ms = 0;
        ROOF_CHECK(cudaEventElapsedTime(&ms, p.start, p.stop));
        if (t >= 0) out.push_back(double(used) * 16.0 * reps / (double(ms) * 1e6));
    }
    return true;
}

bool time_copy(Probe& p, void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, double& best) {
    for (int t = -1; t < 8; ++t) {
        ROOF_CHECK(cudaEventRecord(p.start, p.stream));
        ROOF_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, p.stream));
        ROOF_CHECK(cudaEventRecord(p.stop, p.stream));
        ROOF_CHECK(cudaEventSynchronize(p.stop));
        float ms = 0;
        ROOF_CHECK(cudaEventElapsedTime(&ms, p.start, p.stop));
        if (t >= 0) best = std::max(best, double(bytes) / (double(ms) * 1e6));
    }
    return true;
}

bool measure_launch(Probe& p, Roofs& r) {
    constexpr int kEager = 4000, kNodes = 200, kGraphReps = 20;
    for (int i = 0; i < 100; ++i)
        ROOF_CHECK(cudaLaunchKernel(p.empty, dim3(1), dim3(32), nullptr, 0, p.stream));
    ROOF_CHECK(cudaStreamSynchronize(p.stream));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kEager; ++i)
        ROOF_CHECK(cudaLaunchKernel(p.empty, dim3(1), dim3(32), nullptr, 0, p.stream));
    ROOF_CHECK(cudaStreamSynchronize(p.stream));
    auto t1 = std::chrono::steady_clock::now();
    r.launch_eager_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kEager;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ROOF_CHECK(cudaStreamBeginCapture(p.stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kNodes; ++i)
        ROOF_CHECK(cudaLaunchKernel(p.empty, dim3(1), dim3(32), nullptr, 0, p.stream));
    ROOF_CHECK(cudaStreamEndCapture(p.stream, &graph));
    ROOF_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    ROOF_CHECK(cudaGraphLaunch(exec, p.stream));
    ROOF_CHECK(cudaStreamSynchronize(p.stream));
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kGraphReps; ++i) ROOF_CHECK(cudaGraphLaunch(exec, p.stream));
    ROOF_CHECK(cudaStreamSynchronize(p.stream));
    t1 = std::chrono::steady_clock::now();
    r.launch_graph_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (kGraphReps * kNodes);
    ROOF_CHECK(cudaGraphExecDestroy(exec));
    ROOF_CHECK(cudaGraphDestroy(graph));
    return true;
}

void measure_host_read(Roofs& r) {
    constexpr size_t kBytes = size_t(512) << 20;
    const unsigned n_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 32u);
    const size_t words = kBytes / sizeof(uint64_t), slice = words / n_threads;
    std::vector<uint64_t> buf(words);
    std::vector<uint64_t> sinks(size_t(n_threads) * 8, 0);  // 64-byte stride avoids false sharing
    auto run = [&](bool fill) {
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < n_threads; ++t) {
            pool.emplace_back([&, t] {
                uint64_t* s = buf.data() + t * slice;
                if (fill) {
                    for (size_t i = 0; i < slice; ++i) s[i] = i * 0x9E3779B97F4A7C15ull;
                    return;
                }
                uint64_t a = 0, b = 0, c = 0, d = 0;
                for (size_t i = 0; i + 4 <= slice; i += 4) {
                    a ^= s[i]; b ^= s[i + 1]; c ^= s[i + 2]; d ^= s[i + 3];
                }
                sinks[size_t(t) * 8] = a ^ b ^ c ^ d;
            });
        }
        for (auto& th : pool) th.join();
    };
    run(true);
    for (int trial = 0; trial < 6; ++trial) {
        const auto t0 = std::chrono::steady_clock::now();
        run(false);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (trial > 0) r.host_read_gb_s = std::max(r.host_read_gb_s, double(slice * n_threads * 8) / (s * 1e9));
    }
    uint64_t x = 0;
    for (uint64_t v : sinks) x ^= v;
    if (x == 0x1234567) std::fprintf(stderr, "[roofs] sink\n");
    r.host_threads = int(n_threads);
}

bool measure(int dev, Probe& p, Roofs& r) {
    int sms = 0, max_threads = 0, l2 = 0;
    ROOF_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    ROOF_CHECK(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
    ROOF_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    p.blocks = unsigned(sms) * unsigned(std::max(1, max_threads / int(p.threads)));

    ROOF_CHECK(cudaLibraryLoadData(&p.lib, kProbePtx, nullptr, nullptr, 0, nullptr, nullptr, 0));
    cudaKernel_t k_empty = nullptr, k_read = nullptr;
    ROOF_CHECK(cudaLibraryGetKernel(&k_empty, p.lib, "ex_empty"));
    ROOF_CHECK(cudaLibraryGetKernel(&k_read, p.lib, "ex_read"));
    p.empty = reinterpret_cast<const void*>(k_empty);
    p.read = reinterpret_cast<const void*>(k_read);
    ROOF_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
    ROOF_CHECK(cudaEventCreate(&p.start));
    ROOF_CHECK(cudaEventCreate(&p.stop));
    ROOF_CHECK(cudaMalloc(&p.sink, sizeof(uint32_t)));

    // (a) cold-L2 DRAM streaming read: a 256 MiB sweep is >= 2x any current L2.
    constexpr size_t kDram = size_t(256) << 20;
    void* dram = nullptr;
    ROOF_CHECK(cudaMalloc(&dram, kDram));
    std::vector<uint32_t> words(kDram / sizeof(uint32_t));
    uint32_t x = 0x9E3779B9u;
    for (auto& w : words) {  // xorshift32
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        w = x;
    }
    ROOF_CHECK(cudaMemcpy(dram, words.data(), kDram, cudaMemcpyHostToDevice));
    std::vector<double> gbs;
    if (!time_read(p, dram, kDram / 16, words, 1, 12, gbs)) return false;
    r.dram_read_gb_s = *std::max_element(gbs.begin(), gbs.end());
    r.dram_read_median_gb_s = median(gbs);

    // (b) L2-hot read: half the L2, re-read many times.
    const size_t l2_bytes = std::max<size_t>(size_t(l2) / 2, size_t(1) << 20);
    gbs.clear();
    if (!time_read(p, dram, l2_bytes / 16, words, 64, 8, gbs)) return false;
    r.l2_read_gb_s = *std::max_element(gbs.begin(), gbs.end());

    // (c) pinned PCIe H2D / D2H.
    constexpr size_t kPcie = size_t(64) << 20;
    void* host = nullptr;
    ROOF_CHECK(cudaMallocHost(&host, kPcie));
    std::memset(host, 0x3c, kPcie);
    if (!time_copy(p, dram, host, kPcie, cudaMemcpyHostToDevice, r.pcie_h2d_gb_s)) return false;
    if (!time_copy(p, host, dram, kPcie, cudaMemcpyDeviceToHost, r.pcie_d2h_gb_s)) return false;
    ROOF_CHECK(cudaFreeHost(host));
    ROOF_CHECK(cudaFree(dram));

    // (e) empty-kernel launch floor.
    if (!measure_launch(p, r)) return false;
    return true;
}

std::string format_uuid(const cudaUUID_t& u) {
    std::string s = "GPU-";
    char hex[3];
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) s += '-';
        std::snprintf(hex, sizeof(hex), "%02x", unsigned(static_cast<unsigned char>(u.bytes[i])));
        s += hex;
    }
    return s;
}

std::string json_escape(const char* in) {
    std::string out;
    for (const char* c = in; *c; ++c) {
        if (*c == '"' || *c == '\\') out += '\\';
        if (static_cast<unsigned char>(*c) >= 0x20) out += *c;
    }
    return out;
}

}  // namespace

int test_roofline_calibrate() {
    int dev = 0, driver = 0, runtime = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::fprintf(stderr, "[roofs] no CUDA device available\n");
        return 1;
    }
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    Probe p;
    Roofs r;
    const bool ok = measure(dev, p, r);
    if (p.sink) cudaFree(p.sink);
    if (p.start) cudaEventDestroy(p.start);
    if (p.stop) cudaEventDestroy(p.stop);
    if (p.stream) cudaStreamDestroy(p.stream);
    if (p.lib) cudaLibraryUnload(p.lib);
    if (!ok) return 1;
    measure_host_read(r);

    std::printf(
        "{\n"
        "  \"schema\": 1,\n"
        "  \"gpu\": {\"name\": \"%s\", \"uuid\": \"%s\", \"cc\": \"%d.%d\", \"sm_count\": %d,"
        " \"l2_bytes\": %d, \"vram_bytes\": %zu, \"driver\": %d, \"runtime\": %d},\n"
        "  \"dram_read_gb_s\": %.1f,\n"
        "  \"dram_read_median_gb_s\": %.1f,\n"
        "  \"l2_read_gb_s\": %.1f,\n"
        "  \"pcie_h2d_gb_s\": %.2f,\n"
        "  \"pcie_d2h_gb_s\": %.2f,\n"
        "  \"host_read_gb_s\": %.1f,\n"
        "  \"host_threads\": %d,\n"
        "  \"launch_eager_us\": %.2f,\n"
        "  \"launch_graph_us\": %.2f,\n"
        "  \"coverage_verified\": true\n"
        "}\n",
        json_escape(prop.name).c_str(), format_uuid(prop.uuid).c_str(), prop.major, prop.minor,
        prop.multiProcessorCount, prop.l2CacheSize, size_t(prop.totalGlobalMem), driver, runtime,
        r.dram_read_gb_s, r.dram_read_median_gb_s, r.l2_read_gb_s, r.pcie_h2d_gb_s, r.pcie_d2h_gb_s,
        r.host_read_gb_s, r.host_threads, r.launch_eager_us, r.launch_graph_us);
    return 0;
}

}  // namespace extensa::tests
