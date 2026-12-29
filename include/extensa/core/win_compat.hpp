#pragma once

// Portable OS compatibility shim for Extensa.
// Provides zero-overhead 1:1 passthrough to POSIX on Linux and native Win32/Winsock2
// implementations on Windows (_WIN32) with zero MSYS/MinGW dependency.
//
// Define EXTENSA_WIN_COMPAT_NET before including this header in translation units
// that use socket/networking helpers (keeps <winsock2.h> out of CUDA .cu files).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "extensa/core/compiler.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI
#endif
#ifdef EXTENSA_WIN_COMPAT_NET
#include <winsock2.h>
#include <ws2tcpip.h>
#endif
#include <windows.h>
#include <malloc.h>
#include <algorithm>
#include <climits>
#include <csignal>
#else
#include <cerrno>
#include <csignal>
#include <dlfcn.h>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <unistd.h>
#ifdef EXTENSA_WIN_COMPAT_NET
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#endif
#endif

namespace extensa::compat {

#ifdef _WIN32
using ssize_t = std::ptrdiff_t;
using socket_t = uintptr_t;
inline constexpr socket_t kInvalidSocket = ~static_cast<socket_t>(0);
inline constexpr const char* kVulkanLibName = "vulkan-1.dll";
#else
using ssize_t = ::ssize_t;
using socket_t = int;
inline constexpr socket_t kInvalidSocket = -1;
inline constexpr const char* kVulkanLibName = "libvulkan.so.1";
#endif

// ---------------------------------------------------------------------------
// Error formatting
// ---------------------------------------------------------------------------

#ifdef _WIN32
inline std::string win32_error_string(DWORD code) {
    char* buf = nullptr;
    const DWORD len = ::FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPSTR>(&buf), 0, nullptr);
    std::string msg;
    if (len > 0 && buf != nullptr) {
        msg.assign(buf, len);
        while (!msg.empty() && (msg.back() == '\r' || msg.back() == '\n' || msg.back() == ' ')) {
            msg.pop_back();
        }
    } else {
        msg = "Win32 error " + std::to_string(static_cast<unsigned long>(code));
    }
    if (buf != nullptr) ::LocalFree(buf);
    return msg;
}
#endif

// ---------------------------------------------------------------------------
// Aligned memory allocation & hugepage hints
// ---------------------------------------------------------------------------

inline void* aligned_alloc_bytes(size_t alignment, size_t size) {
    if (size == 0) return nullptr;
#ifdef _WIN32
    return ::_aligned_malloc(size, alignment);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, alignment, size) != 0) return nullptr;
    return p;
#endif
}

inline void aligned_free_bytes(void* p) {
    if (p == nullptr) return;
#ifdef _WIN32
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}

inline void advise_hugepage(void* p, size_t size) {
#ifdef _WIN32
    (void) p;
    (void) size;
#else
    if (p != nullptr && size > 0) {
        (void) ::madvise(p, size, MADV_HUGEPAGE);
    }
#endif
}

// ---------------------------------------------------------------------------
// Host RAM & disk space queries
// ---------------------------------------------------------------------------

// Whether the system would reserve this much more. Windows grows an automatic page
// file on demand, so only a try tells. Nothing is kept, and no RAM is used.
inline bool can_reserve_bytes(uint64_t bytes) {
#ifdef _WIN32
    void* p = ::VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (p) ::VirtualFree(p, 0, MEM_RELEASE);
    return p != nullptr;
#else
    (void)bytes;
    return true;
#endif
}

inline void query_host_mem_bytes(uint64_t& total_bytes, uint64_t& available_bytes, uint64_t& swap_free_bytes) {
    total_bytes = 0;
    available_bytes = 0;
    swap_free_bytes = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        total_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        available_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
        swap_free_bytes = (ms.ullAvailPageFile > ms.ullAvailPhys)
                              ? static_cast<uint64_t>(ms.ullAvailPageFile - ms.ullAvailPhys)
                              : 0ull;
    }
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemTotal:") total_bytes = kb * 1024ull;
        else if (key == "MemAvailable:") available_bytes = kb * 1024ull;
        else if (key == "SwapFree:") swap_free_bytes = kb * 1024ull;
    }
#endif
}

// Memory that Windows still accepts to reserve before it has to grow its page file.
// It can be less than the free RAM. Elsewhere, free RAM plus free swap.
inline uint64_t query_reservable_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return ::GlobalMemoryStatusEx(&ms) ? static_cast<uint64_t>(ms.ullAvailPageFile) : 0ull;
#else
    uint64_t total = 0, available = 0, swap = 0;
    query_host_mem_bytes(total, available, swap);
    return available + swap;
#endif
}

inline bool query_free_disk_bytes(const char* path, uint64_t& free_bytes) {
    free_bytes = 0;
    if (path == nullptr || path[0] == '\0') return false;
#ifdef _WIN32
    ULARGE_INTEGER avail{};
    if (!::GetDiskFreeSpaceExA(path, &avail, nullptr, nullptr)) return false;
    free_bytes = static_cast<uint64_t>(avail.QuadPart);
    return true;
#else
    struct statvfs st{};
    if (::statvfs(path, &st) != 0) return false;
    free_bytes = static_cast<uint64_t>(st.f_bavail) * static_cast<uint64_t>(st.f_frsize);
    return true;
#endif
}

// ---------------------------------------------------------------------------
// Dynamic library loading (Vulkan iGPU)
// ---------------------------------------------------------------------------

inline void* dl_open(const char* name) {
#ifdef _WIN32
    return static_cast<void*>(::LoadLibraryA(name));
#else
    return ::dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

inline void* dl_sym(void* lib, const char* sym) {
    if (lib == nullptr) return nullptr;
#ifdef _WIN32
    return reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(lib), sym));
#else
    return ::dlsym(lib, sym);
#endif
}

inline void dl_close(void* lib) {
    if (lib == nullptr) return;
#ifdef _WIN32
    ::FreeLibrary(static_cast<HMODULE>(lib));
#else
    ::dlclose(lib);
#endif
}

// ---------------------------------------------------------------------------
// CPU thread affinity & topology discovery
// ---------------------------------------------------------------------------

inline void pin_thread_to_cpu(uint32_t cpu_idx) {
#ifdef _WIN32
    if (cpu_idx < 64u) {
        const DWORD_PTR mask = static_cast<DWORD_PTR>(1ull) << cpu_idx;
        (void) ::SetThreadAffinityMask(::GetCurrentThread(), mask);
    }
#else
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_idx, &cpuset);
    (void) ::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
}

#ifdef _WIN32
// Extract physical core SMT sibling groups and hybrid P/E sets on Windows via
// GetLogicalProcessorInformationEx so cpu_nvfp4::build_cpu_topology_plan() applies
// identical physical-core selection & headroom rules on Linux and Windows.
inline void query_windows_cpu_topology(uint32_t hw,
                                       std::vector<uint32_t>& p_cores,
                                       std::vector<uint32_t>& e_cores,
                                       std::vector<std::vector<uint32_t>>& siblings_by_cpu) {
    p_cores.clear();
    e_cores.clear();
    siblings_by_cpu.assign(hw, {});

    uint64_t l3_mask = 0;
    DWORD len = 0;
    (void) ::GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (::GetLogicalProcessorInformationEx(
                RelationCache,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            DWORD off = 0;
            while (off + sizeof(DWORD) <= len) {
                const auto* info =
                    reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (info->Size == 0) break;
                if (info->Relationship == RelationCache && info->Cache.Level == 3 &&
                    info->Cache.GroupMask.Group == 0) {
                    l3_mask |= static_cast<uint64_t>(info->Cache.GroupMask.Mask);
                }
                off += info->Size;
            }
        }
    }

    struct CoreRec {
        uint8_t eff_class;
        bool has_l3;
        std::vector<uint32_t> cpus;
    };
    std::vector<CoreRec> cores;
    uint8_t max_eff = 0;
    uint8_t min_eff = 255;

    len = 0;
    (void) ::GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (::GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &len)) {
            DWORD off = 0;
            while (off + sizeof(DWORD) <= len) {
                const auto* info =
                    reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (info->Size == 0) break;
                if (info->Relationship == RelationProcessorCore &&
                    info->Processor.GroupCount >= 1 &&
                    info->Processor.GroupMask[0].Group == 0) {
                    const uint64_t mask = static_cast<uint64_t>(info->Processor.GroupMask[0].Mask);
                    std::vector<uint32_t> sibs;
                    for (uint32_t bit = 0; bit < 64u; ++bit) {
                        if ((mask & (1ull << bit)) != 0) sibs.push_back(bit);
                    }
                    if (!sibs.empty()) {
                        for (uint32_t c : sibs) {
                            if (c >= siblings_by_cpu.size()) siblings_by_cpu.resize(c + 1u);
                            siblings_by_cpu[c] = sibs;
                        }
                        const uint8_t ec = static_cast<uint8_t>(info->Processor.EfficiencyClass);
                        const bool has_l3 = (l3_mask == 0) || ((mask & l3_mask) != 0);
                        if (has_l3) {
                            max_eff = std::max(max_eff, ec);
                            min_eff = std::min(min_eff, ec);
                        }
                        cores.push_back({ec, has_l3, std::move(sibs)});
                    }
                }
                off += info->Size;
            }
        }
    }

    // Populate p_cores / e_cores only on hybrid CPUs (multiple efficiency classes or LP-E cores lacking L3).
    bool has_non_l3 = false;
    for (const auto& cr : cores) {
        if (!cr.has_l3) {
            has_non_l3 = true;
            break;
        }
    }
    if (!cores.empty() && (max_eff > min_eff || has_non_l3)) {
        for (const auto& cr : cores) {
            if (!cr.has_l3) continue;
            auto& dst = (cr.eff_class == max_eff) ? p_cores : e_cores;
            for (uint32_t c : cr.cpus) dst.push_back(c);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Process / environment helpers (for tests & defaults)
// ---------------------------------------------------------------------------

inline uint64_t current_pid() {
#ifdef _WIN32
    return static_cast<uint64_t>(::GetCurrentProcessId());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

inline void set_env(const char* name, const char* value) {
#ifdef _WIN32
    (void) ::_putenv_s(name, value ? value : "");
#else
    (void) ::setenv(name, value ? value : "", 1);
#endif
}

inline void unset_env(const char* name) {
#ifdef _WIN32
    (void) ::_putenv_s(name, "");
#else
    (void) ::unsetenv(name);
#endif
}

inline const char* user_home_dir() {
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') return home;
#ifdef _WIN32
    if (const char* up = std::getenv("USERPROFILE"); up && up[0] != '\0') return up;
#endif
    return nullptr;
}

// Opt out of Windows 11 EcoQoS / background execution-speed power throttling on hybrid CPUs.
// Uses kernel32 SetProcessInformation (zero extra link dependencies on Windows 8+).
// Safe no-op returning false on non-Windows platforms or older Windows SDKs.
inline bool disable_windows_power_throttling() {
#ifdef _WIN32
#ifdef PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    PROCESS_POWER_THROTTLING_STATE state{};
    state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    state.StateMask = 0;  // 0 = explicitly disable EcoQoS execution-speed throttling
    return ::SetProcessInformation(
               ::GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof(state)) != 0;
#else
    return false;
#endif
#else
    return false;
#endif
}

// Pure-C++ mapping from raw NVML PCIe link queries to normalized link capability fields.
// NVML's nvmlDeviceGetMaxPcieLinkGeneration returns min(endpoint, system/upstream) max gen,
// avoiding P8 idle Gen1 downclocking; nvmlDeviceGetGpuMaxPcieLinkGeneration (optional) returns
// the GPU endpoint max gen. Invalid or out-of-range readings are sanitized to 0.
struct NvmlPcieLinkResolved {
    int endpoint_max_gen{0};
    int upstream_max_gen{0};
    int endpoint_cur_gen{0};
    int endpoint_cur_width{0};
    int effective_gen{0};
    int effective_width{0};
};

inline NvmlPcieLinkResolved resolve_pcie_link_from_nvml(unsigned int sys_max_gen,
                                                        unsigned int gpu_max_gen,
                                                        unsigned int cur_gen,
                                                        unsigned int cur_width,
                                                        unsigned int max_width) {
    auto sanitize_gen = [](unsigned int g) -> int {
        return (g >= 1u && g <= 6u) ? static_cast<int>(g) : 0;
    };
    auto sanitize_width = [](unsigned int w) -> int {
        return (w >= 1u && w <= 32u) ? static_cast<int>(w) : 0;
    };
    NvmlPcieLinkResolved r{};
    const int sys_max = sanitize_gen(sys_max_gen);
    const int gpu_max = sanitize_gen(gpu_max_gen);
    const int cur = sanitize_gen(cur_gen);
    const int cw = sanitize_width(cur_width);
    const int mw = sanitize_width(max_width);

    r.endpoint_max_gen = (gpu_max > 0) ? gpu_max : sys_max;
    r.upstream_max_gen = sys_max;
    r.endpoint_cur_gen = cur;
    r.endpoint_cur_width = cw;

    if (sys_max > 0 && gpu_max > 0) {
        r.effective_gen = (sys_max < gpu_max) ? sys_max : gpu_max;
    } else if (sys_max > 0) {
        r.effective_gen = sys_max;
    } else if (cur > 0) {
        r.effective_gen = cur;
    } else {
        r.effective_gen = gpu_max;
    }

    if (cw > 0 && mw > 0) {
        r.effective_width = (cw < mw) ? cw : mw;
    } else if (cw > 0) {
        r.effective_width = cw;
    } else {
        r.effective_width = mw;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Signal / console ctrl-C handling
// ---------------------------------------------------------------------------

namespace detail {
inline void (*g_stop_callback)() = nullptr;

inline void posix_signal_trampoline(int) {
    if (g_stop_callback != nullptr) g_stop_callback();
}

#ifdef _WIN32
inline BOOL WINAPI win32_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            if (g_stop_callback != nullptr) g_stop_callback();
            return TRUE;
        default:
            return FALSE;
    }
}
#endif
}  // namespace detail

inline void install_stop_signal_handlers(void (*on_stop)()) {
    detail::g_stop_callback = on_stop;
    std::signal(SIGINT, detail::posix_signal_trampoline);
    std::signal(SIGTERM, detail::posix_signal_trampoline);
#ifdef _WIN32
    (void) ::SetConsoleCtrlHandler(detail::win32_ctrl_handler, TRUE);
#else
    ::signal(SIGPIPE, SIG_IGN);
#endif
}

}  // namespace extensa::compat

#ifdef EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_net.hpp"
#endif
