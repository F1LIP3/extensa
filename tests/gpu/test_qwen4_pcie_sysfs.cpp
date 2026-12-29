#include "../support/scoped_env.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"

#include <cstdio>
#include <string>

namespace extensa::tests {

void test_pcie_sysfs_detection() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    // 1. PCIe sysfs link gen/width detection + toggle
    {
        DeviceInfo dev{};
        std::string err;
        EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());
        const uint32_t burst = calibrate_pcie_base_burst(dev.pcie_gen, dev.pcie_width);
        std::printf("[CHECK] PCIe detected: GPU='%s' Gen%d x%d -> calibrate_pcie_base_burst=%u\n",
                    dev.name.c_str(), dev.pcie_gen, dev.pcie_width, burst);
#ifndef _WIN32
        EXTENSA_ASSERT_MSG(dev.pcie_gen >= 1 && dev.pcie_width >= 1,
                           "Expected non-zero PCIe gen/width from Linux sysfs");
#endif
        {
            ScopedEnv g("EXTENSA_PCIE_SYSFS", "0");
            DeviceInfo dev_off{};
            EXTENSA_ASSERT_MSG(query_device_info(0, dev_off, err), err.c_str());
            EXTENSA_ASSERT(dev_off.pcie_gen == 0 && dev_off.pcie_width == 0);
            EXTENSA_ASSERT(calibrate_pcie_base_burst(dev_off.pcie_gen, dev_off.pcie_width) == 18u);
        }
        std::printf("[PASS] w1_pcie_sysfs_detection (Gen%d x%d -> %u/r, toggle off -> 18/r)\n",
                    dev.pcie_gen, dev.pcie_width, burst);
    }
}

}  // namespace extensa::tests
