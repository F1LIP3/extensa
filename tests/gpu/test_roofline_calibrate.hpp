#pragma once

namespace extensa::tests {

// Measures empirical hardware roofs and prints one JSON object on stdout:
// cold-L2 DRAM read, L2-hot read, pinned PCIe H2D/D2H, host DRAM read, and the
// empty-kernel launch floor (eager and CUDA graph). Returns a process exit code.
// Invoked by `extensa-test --calibrate-roofs`; consumed by `tools/extensa_gate.py calibrate`.
int test_roofline_calibrate();

}  // namespace extensa::tests
