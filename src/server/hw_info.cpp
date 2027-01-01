#include "hw_info.hpp"

#include <chrono>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace extensa::server {
namespace {

// Minimal NVML C ABI (stable across driver versions).
struct NvmlUtilization { unsigned gpu; unsigned memory; };
struct NvmlMemory { unsigned long long total; unsigned long long free; unsigned long long used; };

typedef int (*FnInit)();
typedef int (*FnGetCount)(unsigned*);
typedef int (*FnGetHandle)(unsigned, void**);
typedef int (*FnGetName)(void*, char*, unsigned);
typedef int (*FnGetTemp)(void*, int, unsigned*);
typedef int (*FnGetPower)(void*, unsigned*);
typedef int (*FnGetPowerLimit)(void*, unsigned*);
typedef int (*FnGetFan)(void*, unsigned*);
typedef int (*FnGetUtil)(void*, NvmlUtilization*);
typedef int (*FnGetMemInfo)(void*, NvmlMemory*);
typedef int (*FnGetClocksEventReasons)(void*, unsigned long long*);
typedef int (*FnGetPerformanceState)(void*, unsigned*);

struct Nvml {
    bool initialized{false};
    FnGetCount get_count{nullptr};
    FnGetHandle get_handle{nullptr};
    FnGetName get_name{nullptr};
    FnGetTemp get_temp{nullptr};
    FnGetPower get_power{nullptr};
    FnGetPowerLimit get_power_limit{nullptr};
    FnGetFan get_fan{nullptr};
    FnGetUtil get_util{nullptr};
    FnGetMemInfo get_mem_info{nullptr};
    FnGetClocksEventReasons get_clocks_event_reasons{nullptr};
    FnGetPerformanceState get_performance_state{nullptr};
};

Nvml g_nvml;
bool g_nvml_tried{false};
std::mutex g_hw_mu;
HwSnapshot g_hw;
std::chrono::steady_clock::time_point g_hw_last_refresh{};
bool g_hw_refresh_valid{false};
int g_hw_fail_streak{0};
std::chrono::steady_clock::time_point g_hw_last_success{};
bool g_hw_has_success{false};

#ifdef _WIN32
void* load_nvml_lib() { return reinterpret_cast<void*>(::LoadLibraryA("nvml.dll")); }
void* nvml_sym(void* lib, const char* name) {
    return reinterpret_cast<void*>(::GetProcAddress(static_cast<HMODULE>(lib), name));
}
#else
void* load_nvml_lib() {
    void* h = ::dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = ::dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
    return h;
}
void* nvml_sym(void* lib, const char* name) { return ::dlsym(lib, name); }
#endif

// Caller holds g_hw_mu. One attempt only: absent NVML must not cost a dlopen per poll.
void nvml_load() {
    void* lib = load_nvml_lib();
    if (!lib) return;
    void* init = nvml_sym(lib, "nvmlInit_v2");
    if (!init) init = nvml_sym(lib, "nvmlInit");
    if (!init) return;
    if (reinterpret_cast<FnInit>(init)() != 0) return;
    g_nvml.initialized = true;
    g_nvml.get_count = reinterpret_cast<FnGetCount>(nvml_sym(lib, "nvmlDeviceGetCount_v2"));
    g_nvml.get_handle = reinterpret_cast<FnGetHandle>(nvml_sym(lib, "nvmlDeviceGetHandleByIndex_v2"));
    g_nvml.get_name = reinterpret_cast<FnGetName>(nvml_sym(lib, "nvmlDeviceGetName"));
    g_nvml.get_temp = reinterpret_cast<FnGetTemp>(nvml_sym(lib, "nvmlDeviceGetTemperature"));
    g_nvml.get_power = reinterpret_cast<FnGetPower>(nvml_sym(lib, "nvmlDeviceGetPowerUsage"));
    g_nvml.get_power_limit = reinterpret_cast<FnGetPowerLimit>(nvml_sym(lib, "nvmlDeviceGetEnforcedPowerLimit"));
    g_nvml.get_fan = reinterpret_cast<FnGetFan>(nvml_sym(lib, "nvmlDeviceGetFanSpeed"));
    g_nvml.get_util = reinterpret_cast<FnGetUtil>(nvml_sym(lib, "nvmlDeviceGetUtilizationRates"));
    g_nvml.get_mem_info = reinterpret_cast<FnGetMemInfo>(nvml_sym(lib, "nvmlDeviceGetMemoryInfo"));
    g_nvml.get_clocks_event_reasons =
        reinterpret_cast<FnGetClocksEventReasons>(nvml_sym(lib, "nvmlDeviceGetCurrentClocksEventReasons"));
    g_nvml.get_performance_state =
        reinterpret_cast<FnGetPerformanceState>(nvml_sym(lib, "nvmlDeviceGetPerformanceState"));
}

// Caller holds g_hw_mu.
void hw_refresh_locked() {
    if (!g_nvml_tried) {
        g_nvml_tried = true;
        nvml_load();
    }
    // Count consecutive device-query failures. After 3, mark the snapshot unhealthy so a GPU
    // that dropped off the bus mid-life is not served as live telemetry forever (stale-as-live).
    const auto note_fail = [] {
        if (++g_hw_fail_streak >= 3) g_hw.ok = false;
    };
    if (!g_nvml.initialized || !g_nvml.get_count || !g_nvml.get_handle) {
        note_fail();
        return;
    }
    unsigned count = 0;
    if (g_nvml.get_count(&count) != 0 || count == 0) {
        note_fail();
        return;
    }
    void* dev = nullptr;
    if (g_nvml.get_handle(0, &dev) != 0) {
        note_fail();
        return;
    }
    g_hw_fail_streak = 0;
    HwSnapshot s;
    s.ok = true;
    char name[128] = {0};
    if (g_nvml.get_name && g_nvml.get_name(dev, name, sizeof(name)) == 0) s.gpu_name = name;
    unsigned temp = 0;
    if (g_nvml.get_temp && g_nvml.get_temp(dev, 0 /* NVML_TEMPERATURE_GPU */, &temp) == 0) {
        s.temp_c = temp;
        s.temp_valid = true;
    }
    unsigned pw = 0, pl = 0, fan = 0;
    if (g_nvml.get_power && g_nvml.get_power(dev, &pw) == 0) s.power_w = pw / 1000.0;
    if (g_nvml.get_power_limit && g_nvml.get_power_limit(dev, &pl) == 0) s.power_limit_w = pl / 1000.0;
    if (g_nvml.get_fan && g_nvml.get_fan(dev, &fan) == 0) {
        s.fan_pct = fan;
        s.fan_valid = true;
    }
    NvmlUtilization u{};
    if (g_nvml.get_util && g_nvml.get_util(dev, &u) == 0) {
        s.util_gpu = u.gpu;
        s.util_mem = u.memory;
    }
    NvmlMemory m{};
    if (g_nvml.get_mem_info && g_nvml.get_mem_info(dev, &m) == 0) {
        s.vram_total = m.total;
        s.vram_used = m.used;
        s.vram_free = m.free;
    }
    // Decode clocks-throttle reasons. Only the concerning bits are surfaced; idle, app-clock,
    // sync-boost and display-clock bits are normal and left out. Bit values per nvml.h:
    // SW power cap 0x4, HW slowdown 0x8, SW thermal 0x20, HW thermal 0x40, HW power brake 0x80.
    if (g_nvml.get_clocks_event_reasons) {
        unsigned long long mask = 0;
        if (g_nvml.get_clocks_event_reasons(dev, &mask) == 0 && mask != 0) {
            std::string t;
            const auto add = [&t](const char* label) {
                if (!t.empty()) t += ", ";
                t += label;
            };
            if (mask & 0x60ull) add("thermal");       // SW (0x20) or HW (0x40) thermal slowdown
            if (mask & 0x04ull) add("sw power cap");  // driver holding clocks under the power limit
            if (mask & 0x80ull) add("hw power brake");
            if (mask & 0x08ull) add("hw slowdown");
            s.throttle = t;
        }
    }
    if (g_nvml.get_performance_state) {
        unsigned ps = 0;
        if (g_nvml.get_performance_state(dev, &ps) == 0 && ps <= 8) s.pstate = static_cast<int>(ps);
    }
    g_hw = s;
    g_hw_last_success = std::chrono::steady_clock::now();
    g_hw_has_success = true;
}

}  // namespace

HwSnapshot hw_snapshot() {
    std::lock_guard<std::mutex> lk(g_hw_mu);
    const auto now = std::chrono::steady_clock::now();
    if (!g_hw_refresh_valid || now - g_hw_last_refresh >= std::chrono::milliseconds(1500)) {
        hw_refresh_locked();
        g_hw_last_refresh = std::chrono::steady_clock::now();
        g_hw_refresh_valid = true;
    }
    HwSnapshot out = g_hw;
    if (out.ok && g_hw_has_success) {
        out.age_s = std::chrono::duration<double>(now - g_hw_last_success).count();
    }
    return out;
}

}  // namespace extensa::server