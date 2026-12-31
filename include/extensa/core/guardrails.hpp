#pragma once

// Cross-platform RAM/VRAM/CPU guardrails and dynamic NVML telemetry monitor.
// Strictly CUDA-free (safe for standalone --vulkan builds and Windows MSVC without NVML SDK).

#include <cstdint>
#include <string>

namespace extensa {

enum class PressureLevel : uint8_t {
    Ok = 0,
    Soft = 1,
    Hard = 2,
};

inline const char* pressure_level_name(PressureLevel level) noexcept {
    switch (level) {
        case PressureLevel::Ok: return "ok";
        case PressureLevel::Soft: return "soft";
        case PressureLevel::Hard: return "hard";
    }
    return "unknown";
}

struct CpuIsaInfo {
    bool avx2{false};
    bool fma{false};
    bool f16c{false};
    bool avx_vnni{false};
    bool avx512f{false};
    bool avx512bw{false};
    bool avx512vl{false};
    bool avx512_vnni{false};
    bool avx512_bf16{false};
};

struct CpuLoadInfo {
    uint32_t physical_cores{1};
    uint32_t logical_cores{1};
    double loadavg_1m{0.0};
    bool valid{false};
};

struct GpuTelemetry {
    bool nvml_ok{false};
    uint64_t vram_phys_total_bytes{0};
    uint64_t vram_phys_used_bytes{0};
    uint64_t vram_phys_free_bytes{0};
    uint32_t temp_c{0};
    double power_w{0.0};
    uint32_t sm_clock_mhz{0};
    uint32_t mem_clock_mhz{0};
    uint32_t pcie_gen{0};
    uint32_t pcie_width{0};
    uint64_t throttle_reasons{0};
    std::string pci_bus_id;
};

struct GuardrailConfig {
    bool enabled{true};
    uint64_t vram_hard_floor_bytes{300ull << 20};          // 300 MiB physical NVML free (external VRAM growth / KV expand)
    uint64_t vram_vision_borrow_floor_bytes{24ull << 20};  // 24 MiB driver safety floor for 0-MiB borrowed-VRAM Vision Path 2
    uint64_t vram_soft_floor_low_bytes{352ull << 20};      // 352 MiB on <= 8 GiB GPUs
    uint64_t vram_soft_floor_high_bytes{512ull << 20};     // 512 MiB on > 8 GiB GPUs
    uint64_t ram_hard_floor_bytes{3ull << 30};             // 3.0 GiB MemAvailable
    uint64_t ram_soft_floor_bytes{4ull << 30};             // 4.0 GiB MemAvailable
    double cpu_soft_load_ratio{0.80};                      // 80% of physical cores
    double cpu_hard_load_ratio{0.90};                      // 90% of physical cores

    uint64_t vram_soft_floor_for_total(uint64_t total_vram_bytes) const noexcept {
        constexpr uint64_t kEightGiB = (8ull << 30) + (512ull << 20);
        return (total_vram_bytes > 0 && total_vram_bytes <= kEightGiB)
                   ? vram_soft_floor_low_bytes
                   : vram_soft_floor_high_bytes;
    }
};

struct GuardrailProbes {
    bool has_vram{false};
    uint64_t vram_total_bytes{0};
    uint64_t vram_free_bytes{0};
    bool has_ram{false};
    uint64_t ram_available_bytes{0};
    bool has_cpu{false};
    uint32_t physical_cores{1};
    double cpu_loadavg_1m{0.0};
};

struct GuardrailDecision {
    PressureLevel vram_state{PressureLevel::Ok};
    PressureLevel ram_state{PressureLevel::Ok};
    PressureLevel cpu_state{PressureLevel::Ok};

    bool allow_vram_kv_expand{true};
    bool shed_hot_kv_to_host{false};
    bool allow_gpu_vision_borrow{true};

    bool flush_radix_to_disk{false};
    bool drop_non_root_radix{false};
    bool trim_vision_lru_to_one{false};
    bool reject_unbounded_scratch{false};

    bool cpu_throttled{false};
    uint32_t recommended_cpu_threads{1};
};

struct GuardrailSnapshot {
    GpuTelemetry gpu{};
    CpuLoadInfo cpu{};
    uint64_t ram_available_bytes{0};
    uint64_t ram_total_bytes{0};
    GuardrailDecision decision{};
};

// Runtime CPUID feature detection (checks OSXSAVE XCR0 bits for AVX/AVX-512 safety).
CpuIsaInfo detect_cpu_isa() noexcept;
std::string format_cpu_isa(const CpuIsaInfo& isa);

// Cross-platform physical/logical core count and 1-min load average (/proc/loadavg or GetSystemTimes).
CpuLoadInfo query_cpu_load_info() noexcept;

// Pure deterministic guardrail policy evaluator (used by live monitor and synthetic pressure tests).
GuardrailDecision evaluate_guardrails(const GuardrailConfig& cfg,
                                      const GuardrailProbes& probes,
                                      uint32_t base_cpu_threads) noexcept;

// Reads EXTENSA_GUARDRAILS env toggle (default true) into a GuardrailConfig.
GuardrailConfig default_guardrail_config() noexcept;

// Dynamic NVML loader (dlopen("libnvidia-ml.so.1") / LoadLibraryA("nvml.dll"), PCI-bus matched).
class NvmlMonitor {
public:
    NvmlMonitor() = default;
    ~NvmlMonitor();

    NvmlMonitor(const NvmlMonitor&) = delete;
    NvmlMonitor& operator=(const NvmlMonitor&) = delete;

    // Initialize dynamic NVML and bind to the GPU matching `pci_bus_id` (or index fallback if empty).
    bool init(const std::string& pci_bus_id = {}, uint32_t fallback_index = 0u) noexcept;
    void shutdown() noexcept;

    bool available() const noexcept { return initialized_ && device_ != nullptr; }
    bool query(GpuTelemetry& out) const noexcept;

private:
    void* lib_handle_{nullptr};
    void* device_{nullptr};
    bool initialized_{false};
    std::string bound_pci_bus_id_;

    // Function pointers resolved dynamically from libnvidia-ml / nvml.dll.
    void* fn_shutdown_{nullptr};
    void* fn_mem_v2_{nullptr};
    void* fn_mem_v1_{nullptr};
    void* fn_temp_{nullptr};
    void* fn_power_{nullptr};
    void* fn_clock_{nullptr};
    void* fn_pcie_gen_{nullptr};
    void* fn_pcie_width_{nullptr};
    void* fn_throttle_{nullptr};
};

// Stateful workstation guardrail monitor combining live NVML + RAM + CPU load probes.
class GuardrailMonitor {
public:
    explicit GuardrailMonitor(GuardrailConfig cfg = default_guardrail_config());

    bool init_nvml(const std::string& pci_bus_id = {}, uint32_t fallback_index = 0u) noexcept;
    void set_config(const GuardrailConfig& cfg) noexcept { cfg_ = cfg; }
    const GuardrailConfig& config() const noexcept { return cfg_; }
    bool nvml_available() const noexcept { return nvml_.available(); }

    GuardrailSnapshot sample(uint32_t base_cpu_threads = 0u) const noexcept;

private:
    GuardrailConfig cfg_{};
    NvmlMonitor nvml_;
};

// Shared process-wide guardrail monitor configured at startup (PCI bus ID supplied by CUDA entrypoints).
GuardrailMonitor& global_guardrail_monitor() noexcept;

}  // namespace extensa
