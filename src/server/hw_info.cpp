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
};

Nvml g_nvml;
bool g_nvml_tried{false};
std::mutex g_hw_mu;
HwSnapshot g_hw;
std::chrono::steady_clock::time_point g_hw_last_refresh{};
bool g_hw_refresh_valid{false};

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
}

// Caller holds g_hw_mu.
void hw_refresh_locked() {
    if (!g_nvml_tried) {
        g_nvml_tried = true;
        nvml_load();
    }
    if (!g_nvml.initialized || !g_nvml.get_count || !g_nvml.get_handle) return;
    unsigned count = 0;
    if (g_nvml.get_count(&count) != 0 || count == 0) return;
    void* dev = nullptr;
    if (g_nvml.get_handle(0, &dev) != 0) return;
    HwSnapshot s;
    s.ok = true;
    char name[128] = {0};
    if (g_nvml.get_name && g_nvml.get_name(dev, name, sizeof(name)) == 0) s.gpu_name = name;
    unsigned temp = 0;
    if (g_nvml.get_temp && g_nvml.get_temp(dev, 0 /* NVML_TEMPERATURE_GPU */, &temp) == 0) s.temp_c = temp;
    unsigned pw = 0, pl = 0, fan = 0;
    if (g_nvml.get_power && g_nvml.get_power(dev, &pw) == 0) s.power_w = pw / 1000.0;
    if (g_nvml.get_power_limit && g_nvml.get_power_limit(dev, &pl) == 0) s.power_limit_w = pl / 1000.0;
    if (g_nvml.get_fan && g_nvml.get_fan(dev, &fan) == 0) s.fan_pct = fan;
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
    g_hw = s;
}

}  // namespace

const HwSnapshot& hw_snapshot() {
    std::lock_guard<std::mutex> lk(g_hw_mu);
    const auto now = std::chrono::steady_clock::now();
    if (!g_hw_refresh_valid || now - g_hw_last_refresh >= std::chrono::milliseconds(1500)) {
        hw_refresh_locked();
        g_hw_last_refresh = std::chrono::steady_clock::now();
        g_hw_refresh_valid = true;
    }
    return g_hw;
}

}  // namespace extensa::server