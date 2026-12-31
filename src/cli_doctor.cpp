#include "extensa/cli_args.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/disk_prefix_cache.hpp"
#include "extensa/core/guardrails.hpp"
#include "extensa/core/memory.hpp"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#ifndef _WIN32
#include <dlfcn.h>
#include <sys/utsname.h>
#ifdef __GLIBC__
#include <gnu/libc-version.h>
#endif
#endif

namespace extensa {

void print_doctor() {
    std::printf("Extensa %s (git %s)\n", kExtensaVersion, EXTENSA_REVISION);
    std::string driver = "unknown";
    std::string cpu = "unknown";
#ifdef _WIN32
    std::puts("OS: Windows");
    if (const char* name = std::getenv("PROCESSOR_IDENTIFIER")) cpu = name;
    const char* uring = "n/a";
    const char* pcre = "linked";
#else
    struct utsname os{};
    uname(&os);
    const char* glibc = "n/a";
#ifdef __GLIBC__
    glibc = gnu_get_libc_version();
#endif
    std::printf("OS: %s %s %s, glibc %s\n", os.sysname, os.release, os.machine, glibc);
    std::ifstream("/sys/module/nvidia/version") >> driver;
    std::ifstream info("/proc/cpuinfo");
    for (std::string line; std::getline(info, line);) {
        if (line.starts_with("model name") && line.find(": ") != std::string::npos) {
            cpu = line.substr(line.find(": ") + 2);
            break;
        }
    }
    const char* uring = dlsym(RTLD_DEFAULT, "io_uring_queue_init") ? "OK" : "missing";
    const char* pcre = dlsym(RTLD_DEFAULT, "pcre2_compile_8") ? "OK" : "missing";
#endif
    const auto mem = extensa::query_host_mem_info();
    const auto cpu_load = extensa::query_cpu_load_info();
    const auto isa = extensa::detect_cpu_isa();
    std::printf("CPU: %s (%u physical / %u logical threads, load1m=%.2f)\n",
                cpu.c_str(), cpu_load.physical_cores, cpu_load.logical_cores, cpu_load.loadavg_1m);
    std::printf("CPU ISA: %s\n", extensa::format_cpu_isa(isa).c_str());
    std::printf("RAM: %.1f GiB total, %.1f GiB available\n",
                mem.total_bytes / 1073741824.0, mem.available_bytes / 1073741824.0);

    int runtime = 0;
    std::printf("NVIDIA driver: %s, CUDA runtime ", driver.c_str());
    if (cudaRuntimeGetVersion(&runtime) == cudaSuccess) {
        std::printf("%d.%d\n", runtime / 1000, runtime / 10 % 100);
    } else {
        std::puts("unavailable");
    }

    cudaDeviceProp gpu{};
    const auto status = cudaGetDeviceProperties(&gpu, 0);
    std::string pci_bus_id;
    if (status == cudaSuccess) {
        char pci_buf[64]{};
        if (cudaDeviceGetPCIBusId(pci_buf, sizeof(pci_buf), 0) == cudaSuccess) {
            pci_bus_id = pci_buf;
        }
        std::printf("GPU 0: %s (sm_%d%d), %zu MiB VRAM%s%s\n", gpu.name, gpu.major, gpu.minor,
                    gpu.totalGlobalMem >> 20, pci_bus_id.empty() ? "" : ", PCI ",
                    pci_bus_id.c_str());
    } else {
        std::printf("GPU 0: %s\n", cudaGetErrorString(status));
    }

    extensa::NvmlMonitor nvml;
    extensa::GpuTelemetry telem{};
    if (nvml.init(pci_bus_id, 0u) && nvml.query(telem)) {
        std::printf("NVML: %.0f MiB free / %.0f MiB used (%.0f MiB total), %u C, %.1f W, SM %u MHz, PCIe Gen%ux%u\n",
                    telem.vram_phys_free_bytes / 1048576.0,
                    telem.vram_phys_used_bytes / 1048576.0,
                    telem.vram_phys_total_bytes / 1048576.0,
                    telem.temp_c, telem.power_w, telem.sm_clock_mhz,
                    telem.pcie_gen, telem.pcie_width);
    } else {
        std::puts("NVML: unavailable");
    }

    const std::string pcache_dir = extensa::default_prefix_cache_dir();
    uint64_t disk_free = 0;
    if (!pcache_dir.empty() && extensa::query_free_disk_bytes_for_path(pcache_dir, disk_free)) {
        std::printf("Prefix cache dir: %s (%.1f GiB free)\n",
                    pcache_dir.c_str(), disk_free / 1073741824.0);
    }
    std::printf("Libraries: liburing %s, PCRE2 %s\n", uring, pcre);
}

}  // namespace extensa
