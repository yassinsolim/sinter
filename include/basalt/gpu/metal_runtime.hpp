// include/basalt/gpu/metal_runtime.hpp
// Pure C++20 interface to the Apple Silicon Metal 4 runtime (no Objective-C types).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::metal {

class MetalError : public std::runtime_error {
public:
    explicit MetalError(const std::string& msg) : std::runtime_error(msg) {}
};

struct DeviceInfo {
    std::string name;
    uint64_t recommended_working_set_bytes = 0;
    uint64_t max_buffer_bytes = 0;
    uint64_t max_threadgroup_memory_bytes = 0;
    bool unified_memory = false;
    bool supports_metal4 = false;
    bool supports_nax = false;  // Apple10+ (M5 Neural Accelerators)
};

class MetalBuffer {
public:
    MetalBuffer() = default;
    ~MetalBuffer();
    MetalBuffer(MetalBuffer&&) noexcept;
    MetalBuffer& operator=(MetalBuffer&&) noexcept;
    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;

    void* host_ptr() const noexcept;
    size_t bytes() const noexcept;
    uint64_t gpu_address() const noexcept;
    bool valid() const noexcept;

    void* native_handle() const noexcept;  // id<MTLBuffer> (bridged)

private:
    friend class MetalDevice;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalBuffer(std::unique_ptr<Impl> impl);
};

struct Dim3 {
    uint32_t x = 1;
    uint32_t y = 1;
    uint32_t z = 1;
};

struct BufferBinding {
    const MetalBuffer* buffer = nullptr;
    size_t offset = 0;
    uint32_t index = 0;
};

struct BytesBinding {
    const void* data = nullptr;
    size_t size = 0;
    uint32_t index = 0;
};

class MetalPipeline {
public:
    MetalPipeline() = default;
    ~MetalPipeline();
    MetalPipeline(MetalPipeline&&) noexcept;
    MetalPipeline& operator=(MetalPipeline&&) noexcept;
    MetalPipeline(const MetalPipeline&) = delete;
    MetalPipeline& operator=(const MetalPipeline&) = delete;

    uint32_t thread_execution_width() const noexcept;
    uint32_t max_total_threads_per_threadgroup() const noexcept;
    bool valid() const noexcept;
    void* native_handle() const noexcept;

private:
    friend class MetalDevice;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalPipeline(std::unique_ptr<Impl> impl);
};

/// Single-encoder command-buffer batching stream (Metal equivalent of CUDA stream + graph batching).
class MetalStream {
public:
    ~MetalStream();
    MetalStream(MetalStream&&) noexcept;
    MetalStream& operator=(MetalStream&&) noexcept;
    MetalStream(const MetalStream&) = delete;
    MetalStream& operator=(const MetalStream&) = delete;

    /// Begin a new batched command buffer + compute encoder.
    void begin();

    /// Encode a compute dispatch into the active encoder.
    void dispatch(const MetalPipeline& pipeline,
                  Dim3 threadgroups,
                  Dim3 threads_per_threadgroup,
                  const std::vector<BufferBinding>& buffers,
                  const std::vector<BytesBinding>& bytes = {},
                  uint32_t threadgroup_mem_bytes = 0,
                  uint32_t threadgroup_mem_index = 0);

    /// Insert a device-memory barrier between dependent dispatches within the same encoder.
    void memory_barrier();

    /// End the active encoder, commit the command buffer, and wait for GPU completion.
    /// Returns GPU execution time in milliseconds (GPUStartTime -> GPUEndTime) when available.
    double commit_and_wait();

    /// End the active encoder and commit asynchronously without blocking the CPU.
    void commit_async();

private:
    friend class MetalDevice;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit MetalStream(std::unique_ptr<Impl> impl);
};

class MetalDevice {
public:
    MetalDevice();
    ~MetalDevice();
    MetalDevice(MetalDevice&&) noexcept;
    MetalDevice& operator=(MetalDevice&&) noexcept;
    MetalDevice(const MetalDevice&) = delete;
    MetalDevice& operator=(const MetalDevice&) = delete;

    const DeviceInfo& info() const noexcept;

    /// Allocate a unified-memory (MTLResourceStorageModeShared) buffer.
    MetalBuffer alloc(size_t bytes);

    /// Wrap an existing page-aligned host allocation (e.g. mmap) with zero copy.
    MetalBuffer wrap_no_copy(void* ptr, size_t bytes);

    /// Load a precompiled .metallib from disk.
    void load_library(const std::string& metallib_path);

    /// Fetch (or compile and cache) a compute pipeline state by kernel function name.
    MetalPipeline get_pipeline(const std::string& function_name);

    /// Create an execution stream backed by a dedicated MTLCommandQueue.
    MetalStream create_stream();

    /// Current GPU allocated bytes reported by Metal.
    uint64_t current_allocated_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::metal
