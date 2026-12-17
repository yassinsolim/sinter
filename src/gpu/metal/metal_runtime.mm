// src/gpu/metal/metal_runtime.mm
// Objective-C++ ARC implementation of the Sinter Metal 4 runtime.
#include "basalt/gpu/metal_runtime.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <unordered_map>

namespace basalt::metal {

// -----------------------------------------------------------------------------
// MetalBuffer
// -----------------------------------------------------------------------------
struct MetalBuffer::Impl {
    id<MTLBuffer> buf = nil;
    size_t size = 0;
};

MetalBuffer::MetalBuffer() noexcept = default;
MetalBuffer::MetalBuffer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MetalBuffer::~MetalBuffer() = default;
MetalBuffer::MetalBuffer(MetalBuffer&&) noexcept = default;
MetalBuffer& MetalBuffer::operator=(MetalBuffer&&) noexcept = default;

void* MetalBuffer::host_ptr() const noexcept {
    return (impl_ && impl_->buf) ? [impl_->buf contents] : nullptr;
}

size_t MetalBuffer::bytes() const noexcept {
    return impl_ ? impl_->size : 0;
}

uint64_t MetalBuffer::gpu_address() const noexcept {
    return (impl_ && impl_->buf) ? [impl_->buf gpuAddress] : 0;
}

bool MetalBuffer::valid() const noexcept {
    return impl_ && impl_->buf != nil;
}

void* MetalBuffer::native_handle() const noexcept {
    return (impl_ && impl_->buf) ? (__bridge void*) impl_->buf : nullptr;
}

// -----------------------------------------------------------------------------
// MetalPipeline
// -----------------------------------------------------------------------------
struct MetalPipeline::Impl {
    id<MTLComputePipelineState> pso = nil;
};
MetalPipeline::MetalPipeline() noexcept = default;
MetalPipeline::MetalPipeline(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MetalPipeline::~MetalPipeline() = default;
MetalPipeline::MetalPipeline(MetalPipeline&&) noexcept = default;
MetalPipeline& MetalPipeline::operator=(MetalPipeline&&) noexcept = default;

uint32_t MetalPipeline::thread_execution_width() const noexcept {
    return (impl_ && impl_->pso) ? (uint32_t) [impl_->pso threadExecutionWidth] : 0;
}

uint32_t MetalPipeline::max_total_threads_per_threadgroup() const noexcept {
    return (impl_ && impl_->pso) ? (uint32_t) [impl_->pso maxTotalThreadsPerThreadgroup] : 0;
}

bool MetalPipeline::valid() const noexcept {
    return impl_ && impl_->pso != nil;
}

void* MetalPipeline::native_handle() const noexcept {
    return (impl_ && impl_->pso) ? (__bridge void*) impl_->pso : nullptr;
}

// -----------------------------------------------------------------------------
// MetalStream
// -----------------------------------------------------------------------------
struct MetalStream::Impl {
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;
};

MetalStream::MetalStream(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MetalStream::~MetalStream() {
    @autoreleasepool {
        if (impl_ && impl_->enc) {
            [impl_->enc endEncoding];
            impl_->enc = nil;
        }
    }
}
MetalStream::MetalStream(MetalStream&&) noexcept = default;
MetalStream& MetalStream::operator=(MetalStream&&) noexcept = default;

void MetalStream::begin() {
    @autoreleasepool {
        if (impl_->enc) {
            [impl_->enc endEncoding];
            impl_->enc = nil;
        }
        impl_->cmd = [impl_->queue commandBufferWithUnretainedReferences];
        if (!impl_->cmd) {
            throw MetalError("MetalStream::begin: failed to create MTLCommandBuffer");
        }
        impl_->enc = [impl_->cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        if (!impl_->enc) {
            throw MetalError("MetalStream::begin: failed to create MTLComputeCommandEncoder");
        }
    }
}

void MetalStream::dispatch(const MetalPipeline& pipeline,
                           Dim3 threadgroups,
                           Dim3 threads_per_threadgroup,
                           const std::vector<BufferBinding>& buffers,
                           const std::vector<BytesBinding>& bytes,
                           uint32_t threadgroup_mem_bytes,
                           uint32_t threadgroup_mem_index) {
    if (!impl_->enc) {
        throw MetalError("MetalStream::dispatch called before begin()");
    }
    if (!pipeline.valid()) {
        throw MetalError("MetalStream::dispatch called with invalid pipeline");
    }
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>) pipeline.native_handle();
    [impl_->enc setComputePipelineState:pso];

    for (const auto& b : buffers) {
        id<MTLBuffer> buf = b.buffer ? (__bridge id<MTLBuffer>) b.buffer->native_handle() : nil;
        [impl_->enc setBuffer:buf offset:b.offset atIndex:b.index];
    }
    for (const auto& c : bytes) {
        [impl_->enc setBytes:c.data length:c.size atIndex:c.index];
    }
    if (threadgroup_mem_bytes > 0) {
        [impl_->enc setThreadgroupMemoryLength:threadgroup_mem_bytes atIndex:threadgroup_mem_index];
    }
    [impl_->enc dispatchThreadgroups:MTLSizeMake(threadgroups.x, threadgroups.y, threadgroups.z)
               threadsPerThreadgroup:MTLSizeMake(threads_per_threadgroup.x,
                                                 threads_per_threadgroup.y,
                                                 threads_per_threadgroup.z)];
}

void MetalStream::memory_barrier() {
    if (impl_->enc) {
        [impl_->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

double MetalStream::commit_and_wait() {
    @autoreleasepool {
        if (!impl_->cmd) return 0.0;
        if (impl_->enc) {
            [impl_->enc endEncoding];
            impl_->enc = nil;
        }
        id<MTLCommandBuffer> cmd = impl_->cmd;
        impl_->cmd = nil;
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) {
            NSError* err = [cmd error];
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown GPU command buffer error";
            throw MetalError("MetalStream::commit_and_wait failed: " + msg);
        }
        const double start = [cmd GPUStartTime];
        const double end = [cmd GPUEndTime];
        return (end > start) ? (end - start) * 1000.0 : 0.0;
    }
}

void MetalStream::commit_async() {
    @autoreleasepool {
        if (!impl_->cmd) return;
        if (impl_->enc) {
            [impl_->enc endEncoding];
            impl_->enc = nil;
        }
        id<MTLCommandBuffer> cmd = impl_->cmd;
        impl_->cmd = nil;
        [cmd commit];
    }
}

// -----------------------------------------------------------------------------
// MetalDevice
// -----------------------------------------------------------------------------
struct MetalDevice::Impl {
    id<MTLDevice> dev = nil;
    id<MTLLibrary> lib = nil;
    DeviceInfo info;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_cache;
};

MetalDevice::MetalDevice() : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        impl_->dev = MTLCreateSystemDefaultDevice();
        if (!impl_->dev) {
            throw MetalError("MetalDevice: no Metal-capable GPU found");
        }
        impl_->info.name = [[impl_->dev name] UTF8String];
        impl_->info.recommended_working_set_bytes = (uint64_t) [impl_->dev recommendedMaxWorkingSetSize];
        impl_->info.max_buffer_bytes = (uint64_t) [impl_->dev maxBufferLength];
        impl_->info.max_threadgroup_memory_bytes = (uint64_t) [impl_->dev maxThreadgroupMemoryLength];
        impl_->info.unified_memory = [impl_->dev hasUnifiedMemory] != NO;
        impl_->info.supports_metal4 = [impl_->dev supportsFamily:MTLGPUFamilyMetal4] != NO;
        impl_->info.supports_nax = [impl_->dev supportsFamily:MTLGPUFamilyApple10] != NO;
    }
}

MetalDevice::~MetalDevice() = default;
MetalDevice::MetalDevice(MetalDevice&&) noexcept = default;
MetalDevice& MetalDevice::operator=(MetalDevice&&) noexcept = default;

const DeviceInfo& MetalDevice::info() const noexcept {
    return impl_->info;
}

MetalBuffer MetalDevice::alloc(size_t bytes) {
    @autoreleasepool {
        if (bytes == 0) bytes = 16;
        id<MTLBuffer> buf = [impl_->dev newBufferWithLength:bytes
                                                    options:MTLResourceStorageModeShared];
        if (!buf) {
            throw MetalError("MetalDevice::alloc failed for " + std::to_string(bytes) + " bytes");
        }
        auto bi = std::make_unique<MetalBuffer::Impl>();
        bi->buf = buf;
        bi->size = bytes;
        return MetalBuffer(std::move(bi));
    }
}

MetalBuffer MetalDevice::wrap_no_copy(void* ptr, size_t bytes) {
    @autoreleasepool {
        id<MTLBuffer> buf = [impl_->dev newBufferWithBytesNoCopy:ptr
                                                          length:bytes
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
        if (!buf) {
            throw MetalError("MetalDevice::wrap_no_copy failed (pointer/length must be page-aligned)");
        }
        auto bi = std::make_unique<MetalBuffer::Impl>();
        bi->buf = buf;
        bi->size = bytes;
        return MetalBuffer(std::move(bi));
    }
}

void MetalDevice::load_library(const std::string& metallib_path) {
    @autoreleasepool {
        NSString* ns_path = [NSString stringWithUTF8String:metallib_path.c_str()];
        NSURL* url = [NSURL fileURLWithPath:ns_path];
        NSError* err = nil;
        id<MTLLibrary> lib = [impl_->dev newLibraryWithURL:url error:&err];
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw MetalError("MetalDevice::load_library(" + metallib_path + ") failed: " + msg);
        }
        impl_->lib = lib;
        impl_->pso_cache.clear();
    }
}

MetalPipeline MetalDevice::get_pipeline(const std::string& function_name) {
    @autoreleasepool {
        if (!impl_->lib) {
            throw MetalError("MetalDevice::get_pipeline called before load_library()");
        }
        auto it = impl_->pso_cache.find(function_name);
        if (it != impl_->pso_cache.end()) {
            auto pi = std::make_unique<MetalPipeline::Impl>();
            pi->pso = it->second;
            return MetalPipeline(std::move(pi));
        }
        NSString* ns_name = [NSString stringWithUTF8String:function_name.c_str()];
        id<MTLFunction> fn = [impl_->lib newFunctionWithName:ns_name];
        if (!fn) {
            throw MetalError("MetalDevice::get_pipeline: function not found: " + function_name);
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [impl_->dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw MetalError("MetalDevice::get_pipeline(" + function_name + ") compile failed: " + msg);
        }
        impl_->pso_cache.emplace(function_name, pso);
        auto pi = std::make_unique<MetalPipeline::Impl>();
        pi->pso = pso;
        return MetalPipeline(std::move(pi));
    }
}

MetalStream MetalDevice::create_stream() {
    @autoreleasepool {
        id<MTLCommandQueue> q = [impl_->dev newCommandQueue];
        if (!q) {
            throw MetalError("MetalDevice::create_stream: failed to create MTLCommandQueue");
        }
        auto si = std::make_unique<MetalStream::Impl>();
        si->queue = q;
        return MetalStream(std::move(si));
    }
}

uint64_t MetalDevice::current_allocated_bytes() const noexcept {
    return impl_->dev ? (uint64_t) [impl_->dev currentAllocatedSize] : 0;
}

}  // namespace basalt::metal
