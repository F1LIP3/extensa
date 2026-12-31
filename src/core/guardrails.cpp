#include "extensa/core/guardrails.hpp"

#include "extensa/core/memory.hpp"
#include "extensa/core/runtime_config.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <thread>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#else
#include <dlfcn.h>
#include <filesystem>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#endif

namespace extensa {

namespace {

// Minimal ABI-exact NVML declarations (zero NVML SDK header dependency).
using nvmlReturn_t = int;
using nvmlDevice_t = void*;
constexpr nvmlReturn_t kNvmlSuccess = 0;
constexpr unsigned int kNvmlTempGpu = 0u;
constexpr unsigned int kNvmlClockSm = 1u;
constexpr unsigned int kNvmlClockMem = 2u;

struct NvmlMemoryV1 {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

struct NvmlMemoryV2 {
    unsigned int version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
};

constexpr unsigned int kNvmlMemoryV2Version =
    (2u << 24u) | static_cast<unsigned int>(sizeof(NvmlMemoryV2));

using FnNvmlInit = nvmlReturn_t (*)();
using FnNvmlShutdown = nvmlReturn_t (*)();
using FnNvmlGetByPci = nvmlReturn_t (*)(const char*, nvmlDevice_t*);
using FnNvmlGetByIdx = nvmlReturn_t (*)(unsigned int, nvmlDevice_t*);
using FnNvmlMemV2 = nvmlReturn_t (*)(nvmlDevice_t, NvmlMemoryV2*);
using FnNvmlMemV1 = nvmlReturn_t (*)(nvmlDevice_t, NvmlMemoryV1*);
using FnNvmlTemp = nvmlReturn_t (*)(nvmlDevice_t, unsigned int, unsigned int*);
using FnNvmlPower = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*);
using FnNvmlClock = nvmlReturn_t (*)(nvmlDevice_t, unsigned int, unsigned int*);
using FnNvmlPcie = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*);
using FnNvmlThrottle = nvmlReturn_t (*)(nvmlDevice_t, unsigned long long*);

void* load_sym(void* lib, const char* name) noexcept {
    if (!lib || !name) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return ::dlsym(lib, name);
#endif
}

void close_lib(void* lib) noexcept {
    if (!lib) return;
#ifdef _WIN32
    ::FreeLibrary(static_cast<HMODULE>(lib));
#else
    ::dlclose(lib);
#endif
}

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
void query_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t& eax, uint32_t& ebx, uint32_t& ecx, uint32_t& edx) noexcept {
#ifdef _MSC_VER
    int regs[4]{0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    eax = static_cast<uint32_t>(regs[0]);
    ebx = static_cast<uint32_t>(regs[1]);
    ecx = static_cast<uint32_t>(regs[2]);
    edx = static_cast<uint32_t>(regs[3]);
#else
    __cpuid_count(leaf, subleaf, eax, ebx, ecx, edx);
#endif
}

uint64_t read_xcr0() noexcept {
#ifdef _MSC_VER
    return static_cast<uint64_t>(_xgetbv(0));
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32u) | static_cast<uint64_t>(eax);
#endif
}
#endif

uint32_t detect_physical_core_count(uint32_t logical) noexcept {
#ifdef _WIN32
    DWORD len = 0;
    ::GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (::GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            uint32_t count = 0;
            size_t off = 0;
            while (off < len) {
                const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (info->Size == 0) break;
                if (info->Relationship == RelationProcessorCore) ++count;
                off += info->Size;
            }
            if (count > 0) return count;
        }
    }
    return std::max<uint32_t>(1u, logical / 2u);
#else
    std::set<std::pair<int, int>> cores;
    std::error_code ec;
    const std::filesystem::path cpu_root("/sys/devices/system/cpu");
    if (std::filesystem::is_directory(cpu_root, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(cpu_root, ec)) {
            if (ec) break;
            const std::string name = entry.path().filename().string();
            if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
                name[3] < '0' || name[3] > '9') {
                continue;
            }
            int pkg = 0, core = -1;
            {
                std::ifstream f_pkg(entry.path() / "topology/physical_package_id");
                f_pkg >> pkg;
            }
            {
                std::ifstream f_core(entry.path() / "topology/core_id");
                if (f_core >> core) {
                    cores.emplace(pkg, core);
                }
            }
        }
    }
    if (!cores.empty()) return static_cast<uint32_t>(cores.size());
    return std::max<uint32_t>(1u, logical / 2u);
#endif
}

}  // namespace

CpuIsaInfo detect_cpu_isa() noexcept {
    CpuIsaInfo info{};
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    query_cpuid(0u, 0u, eax, ebx, ecx, edx);
    const uint32_t max_leaf = eax;
    if (max_leaf < 1u) return info;

    query_cpuid(1u, 0u, eax, ebx, ecx, edx);
    const bool osxsave = (ecx & (1u << 27u)) != 0u;
    const bool avx = (ecx & (1u << 28u)) != 0u;
    const bool fma = (ecx & (1u << 12u)) != 0u;
    const bool f16c = (ecx & (1u << 29u)) != 0u;
    if (!osxsave) return info;

    const uint64_t xcr0 = read_xcr0();
    const bool ymm_ok = (xcr0 & 0x6ull) == 0x6ull;       // XMM + YMM saved by OS
    const bool zmm_ok = (xcr0 & 0xE6ull) == 0xE6ull;     // OPMASK + ZMM_Hi256 + Hi16_ZMM

    if (avx && ymm_ok) {
        info.fma = fma;
        info.f16c = f16c;
    }

    if (max_leaf >= 7u) {
        query_cpuid(7u, 0u, eax, ebx, ecx, edx);
        const uint32_t max_subleaf = eax;
        if (ymm_ok) {
            info.avx2 = (ebx & (1u << 5u)) != 0u;
        }
        if (zmm_ok) {
            info.avx512f = (ebx & (1u << 16u)) != 0u;
            info.avx512bw = (ebx & (1u << 30u)) != 0u;
            info.avx512vl = (ebx & (1u << 31u)) != 0u;
            info.avx512_vnni = (ecx & (1u << 11u)) != 0u;
        }
        if (max_subleaf >= 1u) {
            query_cpuid(7u, 1u, eax, ebx, ecx, edx);
            if (ymm_ok) {
                info.avx_vnni = (eax & (1u << 4u)) != 0u;
            }
            if (zmm_ok && info.avx512f && info.avx512bw && info.avx512vl) {
                info.avx512_bf16 = (eax & (1u << 5u)) != 0u;
            }
        }
    }
#endif
    return info;
}

std::string format_cpu_isa(const CpuIsaInfo& isa) {
    std::string out;
    auto add = [&](const char* name) {
        if (!out.empty()) out += ", ";
        out += name;
    };
    if (isa.avx512_bf16) add("AVX-512 BF16");
    if (isa.avx512_vnni) add("AVX-512 VNNI");
    else if (isa.avx512f && isa.avx512bw && isa.avx512vl) add("AVX-512");
    if (isa.avx_vnni) add("AVX-VNNI");
    if (isa.avx2) add("AVX2");
    if (isa.fma) add("FMA");
    if (isa.f16c) add("F16C");
    return out.empty() ? "scalar" : out;
}

CpuLoadInfo query_cpu_load_info() noexcept {
    CpuLoadInfo out{};
    const uint32_t logical = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    static const uint32_t kPhysical = detect_physical_core_count(logical);
    out.logical_cores = logical;
    out.physical_cores = kPhysical;

#ifdef _WIN32
    static std::mutex s_mu;
    static uint64_t s_prev_idle = 0, s_prev_kernel = 0, s_prev_user = 0;
    static double s_last_ratio = 0.0;
    FILETIME ft_idle{}, ft_kernel{}, ft_user{};
    if (::GetSystemTimes(&ft_idle, &ft_kernel, &ft_user)) {
        auto to_u64 = [](const FILETIME& ft) -> uint64_t {
            return (static_cast<uint64_t>(ft.dwHighDateTime) << 32u) | static_cast<uint64_t>(ft.dwLowDateTime);
        };
        const uint64_t idle = to_u64(ft_idle);
        const uint64_t kernel = to_u64(ft_kernel);
        const uint64_t user = to_u64(ft_user);
        std::lock_guard<std::mutex> lk(s_mu);
        if (s_prev_kernel != 0 || s_prev_user != 0) {
            const uint64_t d_idle = idle - s_prev_idle;
            const uint64_t d_total = (kernel - s_prev_kernel) + (user - s_prev_user);
            if (d_total > 0 && d_total >= d_idle) {
                s_last_ratio = static_cast<double>(d_total - d_idle) / static_cast<double>(d_total);
            }
        }
        s_prev_idle = idle;
        s_prev_kernel = kernel;
        s_prev_user = user;
        out.loadavg_1m = s_last_ratio * static_cast<double>(out.physical_cores);
        out.valid = true;
    }
#else
    std::ifstream f("/proc/loadavg");
    double l1 = 0.0;
    if (f >> l1) {
        out.loadavg_1m = std::max(0.0, l1);
        out.valid = true;
    }
#endif
    return out;
}

GuardrailDecision evaluate_guardrails(const GuardrailConfig& cfg,
                                      const GuardrailProbes& probes,
                                      uint32_t base_cpu_threads) noexcept {
    GuardrailDecision d{};
    const uint32_t phys = std::max<uint32_t>(1u, probes.physical_cores);
    const uint32_t default_threads =
        base_cpu_threads > 0u ? base_cpu_threads : std::max<uint32_t>(1u, phys > 1u ? phys - 1u : 1u);
    d.recommended_cpu_threads = default_threads;

    if (!cfg.enabled) {
        return d;
    }

    if (probes.has_vram) {
        const uint64_t soft_floor = cfg.vram_soft_floor_for_total(probes.vram_total_bytes);
        if (probes.vram_free_bytes < cfg.vram_hard_floor_bytes) {
            d.vram_state = PressureLevel::Hard;
            d.allow_vram_kv_expand = false;
            d.shed_hot_kv_to_host = true;
            // Borrowed-VRAM Vision Path 2 allocates 0 MiB via cudaMalloc (carving pre-allocated
            // unpinned expert slots and reusing cuBLASLt workspace), so gate it only on the driver
            // safety floor rather than the 300 MiB external-VRAM growth hard floor.
            d.allow_gpu_vision_borrow = (probes.vram_free_bytes >= cfg.vram_vision_borrow_floor_bytes);
        } else if (probes.vram_free_bytes < soft_floor) {
            d.vram_state = PressureLevel::Soft;
            d.allow_vram_kv_expand = false;
            d.shed_hot_kv_to_host = false;
            d.allow_gpu_vision_borrow = true;
        }
    }

    if (probes.has_ram) {
        if (probes.ram_available_bytes < cfg.ram_hard_floor_bytes) {
            d.ram_state = PressureLevel::Hard;
            d.flush_radix_to_disk = true;
            d.drop_non_root_radix = true;
            d.trim_vision_lru_to_one = true;
            d.reject_unbounded_scratch = true;
        } else if (probes.ram_available_bytes < cfg.ram_soft_floor_bytes) {
            d.ram_state = PressureLevel::Soft;
            d.flush_radix_to_disk = true;
        }
    }

    if (probes.has_cpu) {
        const double ratio = probes.cpu_loadavg_1m / static_cast<double>(phys);
        if (ratio >= cfg.cpu_hard_load_ratio) {
            d.cpu_state = PressureLevel::Hard;
            d.cpu_throttled = true;
            const uint32_t capped = std::max<uint32_t>(
                2u, static_cast<uint32_t>(std::floor(0.50 * static_cast<double>(phys))));
            d.recommended_cpu_threads = std::min(default_threads, capped);
        } else if (ratio >= cfg.cpu_soft_load_ratio) {
            d.cpu_state = PressureLevel::Soft;
            d.cpu_throttled = true;
            const uint32_t capped = std::max<uint32_t>(
                2u, static_cast<uint32_t>(std::floor(0.75 * static_cast<double>(phys))));
            d.recommended_cpu_threads = std::min(default_threads, capped);
        }
    }

    return d;
}

GuardrailConfig default_guardrail_config() noexcept {
    GuardrailConfig cfg{};
    cfg.enabled = env::parse_env_bool("EXTENSA_GUARDRAILS", true);
    return cfg;
}

NvmlMonitor::~NvmlMonitor() {
    shutdown();
}

bool NvmlMonitor::init(const std::string& pci_bus_id, uint32_t fallback_index) noexcept {
    shutdown();

#ifdef _WIN32
    lib_handle_ = static_cast<void*>(::LoadLibraryA("nvml.dll"));
#else
    lib_handle_ = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_handle_) lib_handle_ = ::dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
#endif
    if (!lib_handle_) return false;

    auto fn_init = reinterpret_cast<FnNvmlInit>(load_sym(lib_handle_, "nvmlInit_v2"));
    if (!fn_init) fn_init = reinterpret_cast<FnNvmlInit>(load_sym(lib_handle_, "nvmlInit"));
    fn_shutdown_ = load_sym(lib_handle_, "nvmlShutdown");
    if (!fn_init || !fn_shutdown_) {
        shutdown();
        return false;
    }

    if (fn_init() != kNvmlSuccess) {
        shutdown();
        return false;
    }
    initialized_ = true;

    auto fn_by_pci = reinterpret_cast<FnNvmlGetByPci>(load_sym(lib_handle_, "nvmlDeviceGetHandleByPciBusId_v2"));
    if (!fn_by_pci) {
        fn_by_pci = reinterpret_cast<FnNvmlGetByPci>(load_sym(lib_handle_, "nvmlDeviceGetHandleByPciBusId"));
    }
    auto fn_by_idx = reinterpret_cast<FnNvmlGetByIdx>(load_sym(lib_handle_, "nvmlDeviceGetHandleByIndex_v2"));
    if (!fn_by_idx) {
        fn_by_idx = reinterpret_cast<FnNvmlGetByIdx>(load_sym(lib_handle_, "nvmlDeviceGetHandleByIndex"));
    }

    nvmlDevice_t dev = nullptr;
    if (!pci_bus_id.empty() && fn_by_pci && fn_by_pci(pci_bus_id.c_str(), &dev) == kNvmlSuccess && dev != nullptr) {
        device_ = dev;
        bound_pci_bus_id_ = pci_bus_id;
    } else if (fn_by_idx && fn_by_idx(fallback_index, &dev) == kNvmlSuccess && dev != nullptr) {
        device_ = dev;
        bound_pci_bus_id_ = pci_bus_id;
    } else {
        shutdown();
        return false;
    }

    fn_mem_v2_ = load_sym(lib_handle_, "nvmlDeviceGetMemoryInfo_v2");
    fn_mem_v1_ = load_sym(lib_handle_, "nvmlDeviceGetMemoryInfo");
    fn_temp_ = load_sym(lib_handle_, "nvmlDeviceGetTemperature");
    fn_power_ = load_sym(lib_handle_, "nvmlDeviceGetPowerUsage");
    fn_clock_ = load_sym(lib_handle_, "nvmlDeviceGetClockInfo");
    fn_pcie_gen_ = load_sym(lib_handle_, "nvmlDeviceGetCurrPcieLinkGeneration");
    fn_pcie_width_ = load_sym(lib_handle_, "nvmlDeviceGetCurrPcieLinkWidth");
    fn_throttle_ = load_sym(lib_handle_, "nvmlDeviceGetCurrentClocksEventReasons");
    if (!fn_throttle_) {
        fn_throttle_ = load_sym(lib_handle_, "nvmlDeviceGetCurrentClocksThrottleReasons");
    }
    return true;
}

void NvmlMonitor::shutdown() noexcept {
    if (initialized_ && fn_shutdown_) {
        auto fn = reinterpret_cast<FnNvmlShutdown>(fn_shutdown_);
        (void) fn();
    }
    initialized_ = false;
    device_ = nullptr;
    bound_pci_bus_id_.clear();
    fn_shutdown_ = nullptr;
    fn_mem_v2_ = nullptr;
    fn_mem_v1_ = nullptr;
    fn_temp_ = nullptr;
    fn_power_ = nullptr;
    fn_clock_ = nullptr;
    fn_pcie_gen_ = nullptr;
    fn_pcie_width_ = nullptr;
    fn_throttle_ = nullptr;
    if (lib_handle_) {
        close_lib(lib_handle_);
        lib_handle_ = nullptr;
    }
}

bool NvmlMonitor::query(GpuTelemetry& out) const noexcept {
    out = GpuTelemetry{};
    if (!available()) return false;

    bool got_mem = false;
    if (fn_mem_v2_) {
        NvmlMemoryV2 mem{};
        mem.version = kNvmlMemoryV2Version;
        if (reinterpret_cast<FnNvmlMemV2>(fn_mem_v2_)(device_, &mem) == kNvmlSuccess) {
            out.vram_phys_total_bytes = static_cast<uint64_t>(mem.total);
            out.vram_phys_used_bytes = static_cast<uint64_t>(mem.used);
            out.vram_phys_free_bytes = static_cast<uint64_t>(mem.free);
            got_mem = true;
        }
    }
    if (!got_mem && fn_mem_v1_) {
        NvmlMemoryV1 mem{};
        if (reinterpret_cast<FnNvmlMemV1>(fn_mem_v1_)(device_, &mem) == kNvmlSuccess) {
            out.vram_phys_total_bytes = static_cast<uint64_t>(mem.total);
            out.vram_phys_used_bytes = static_cast<uint64_t>(mem.used);
            out.vram_phys_free_bytes = static_cast<uint64_t>(mem.free);
            got_mem = true;
        }
    }
    if (!got_mem) return false;

    out.nvml_ok = true;
    out.pci_bus_id = bound_pci_bus_id_;

    unsigned int v = 0;
    if (fn_temp_ && reinterpret_cast<FnNvmlTemp>(fn_temp_)(device_, kNvmlTempGpu, &v) == kNvmlSuccess) {
        out.temp_c = v;
    }
    if (fn_power_ && reinterpret_cast<FnNvmlPower>(fn_power_)(device_, &v) == kNvmlSuccess) {
        out.power_w = static_cast<double>(v) / 1000.0;
    }
    if (fn_clock_ && reinterpret_cast<FnNvmlClock>(fn_clock_)(device_, kNvmlClockSm, &v) == kNvmlSuccess) {
        out.sm_clock_mhz = v;
    }
    if (fn_clock_ && reinterpret_cast<FnNvmlClock>(fn_clock_)(device_, kNvmlClockMem, &v) == kNvmlSuccess) {
        out.mem_clock_mhz = v;
    }
    if (fn_pcie_gen_ && reinterpret_cast<FnNvmlPcie>(fn_pcie_gen_)(device_, &v) == kNvmlSuccess) {
        out.pcie_gen = v;
    }
    if (fn_pcie_width_ && reinterpret_cast<FnNvmlPcie>(fn_pcie_width_)(device_, &v) == kNvmlSuccess) {
        out.pcie_width = v;
    }
    unsigned long long reasons = 0;
    if (fn_throttle_ && reinterpret_cast<FnNvmlThrottle>(fn_throttle_)(device_, &reasons) == kNvmlSuccess) {
        out.throttle_reasons = static_cast<uint64_t>(reasons);
    }
    return true;
}

GuardrailMonitor::GuardrailMonitor(GuardrailConfig cfg) : cfg_(cfg) {}

bool GuardrailMonitor::init_nvml(const std::string& pci_bus_id, uint32_t fallback_index) noexcept {
    return nvml_.init(pci_bus_id, fallback_index);
}

GuardrailSnapshot GuardrailMonitor::sample(uint32_t base_cpu_threads) const noexcept {
    GuardrailSnapshot snap{};
    const auto mem = query_host_mem_info();
    snap.ram_available_bytes = mem.available_bytes;
    snap.ram_total_bytes = mem.total_bytes;
    snap.cpu = query_cpu_load_info();
    (void) nvml_.query(snap.gpu);

    GuardrailProbes probes{};
    probes.has_vram = snap.gpu.nvml_ok && snap.gpu.vram_phys_total_bytes > 0;
    probes.vram_total_bytes = snap.gpu.vram_phys_total_bytes;
    probes.vram_free_bytes = snap.gpu.vram_phys_free_bytes;
    probes.has_ram = mem.available_bytes > 0;
    probes.ram_available_bytes = mem.available_bytes;
    probes.has_cpu = snap.cpu.valid;
    probes.physical_cores = snap.cpu.physical_cores;
    probes.cpu_loadavg_1m = snap.cpu.loadavg_1m;

    snap.decision = evaluate_guardrails(cfg_, probes, base_cpu_threads);
    return snap;
}

GuardrailMonitor& global_guardrail_monitor() noexcept {
    static GuardrailMonitor instance{};
    return instance;
}

}  // namespace extensa
