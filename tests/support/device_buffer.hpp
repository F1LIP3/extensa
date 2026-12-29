#pragma once

#ifndef EXTENSA_NO_CUDA

#include "extensa/core/assert.hpp"

#include <cuda_runtime_api.h>
#include <cstddef>
#include <limits>
#include <utility>

namespace extensa::tests {

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        if (count == 0) return;
        EXTENSA_ASSERT(count <= std::numeric_limits<std::size_t>::max() / sizeof(T));
        void* device_ptr = nullptr;
        const auto status = cudaMalloc(&device_ptr, count * sizeof(T));
        EXTENSA_ASSERT_MSG(status == cudaSuccess, cudaGetErrorString(status));
        ptr_ = static_cast<T*>(device_ptr);
    }

    ~DeviceBuffer() {
        if (ptr_) (void) cudaFree(ptr_);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}

    T* get() const { return ptr_; }

private:
    T* ptr_ = nullptr;
};

}  // namespace extensa::tests

#endif  // EXTENSA_NO_CUDA
