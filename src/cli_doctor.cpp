#include "extensa/cli_args.hpp"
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
    std::printf("CPU: %s (%u threads), %.1f GiB RAM\n", cpu.c_str(), std::thread::hardware_concurrency(),
                extensa::query_host_mem_info().total_bytes / 1073741824.0);
    int runtime = 0;
    std::printf("NVIDIA driver: %s, CUDA runtime ", driver.c_str());
    if (cudaRuntimeGetVersion(&runtime) == cudaSuccess) {
        std::printf("%d.%d\n", runtime / 1000, runtime / 10 % 100);
    } else {
        std::puts("unavailable");
    }
    cudaDeviceProp gpu{};
    const auto status = cudaGetDeviceProperties(&gpu, 0);
    if (status == cudaSuccess) {
        std::printf("GPU 0: %s (sm_%d%d), %zu MiB VRAM\n", gpu.name, gpu.major, gpu.minor,
                    gpu.totalGlobalMem >> 20);
    } else {
        std::printf("GPU 0: %s\n", cudaGetErrorString(status));
    }
    std::printf("Libraries: liburing %s, PCRE2 %s\n", uring, pcre);
}

}  // namespace extensa
