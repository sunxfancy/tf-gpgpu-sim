// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <cstddef>

// CUDA driver entry points. Device pointers are simulator addresses.
// A launch loads the PTX module, executes the named entry, and runs the cycle model.
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUarray = void*;
using CUtexref = void*;
using CUsurfref = void*;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr CUresult CUDA_ERROR_INVALID_VALUE = 1;
constexpr CUresult CUDA_ERROR_NOT_INITIALIZED = 3;
constexpr CUresult CUDA_ERROR_INVALID_HANDLE = 400;
constexpr CUresult CUDA_ERROR_NOT_READY = 600;
constexpr CUresult CUDA_ERROR_NOT_FOUND = 500;

CUresult cuGetErrorString(CUresult error, const char** text);
CUresult cuGetErrorName(CUresult error, const char** text);
CUresult cuDriverGetVersion(int* version);
CUresult cuInit(unsigned flags);
CUresult cuDeviceGetCount(int* count);
CUresult cuDeviceGet(CUdevice* device, int ordinal);
CUresult cuDeviceGetName(char* name, int length, CUdevice device);
CUresult cuDeviceTotalMem(std::size_t* bytes, CUdevice device);
CUresult cuMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes);
CUresult cuDeviceGetAttribute(int* value, int attribute, CUdevice device);
CUresult cuCtxCreate(CUcontext* context, unsigned flags, CUdevice device);
CUresult cuCtxDestroy(CUcontext context);
CUresult cuCtxGetCurrent(CUcontext* context);
CUresult cuCtxSetCurrent(CUcontext context);
CUresult cuCtxPushCurrent(CUcontext context);
CUresult cuCtxPopCurrent(CUcontext* context);
CUresult cuDevicePrimaryCtxRetain(CUcontext* context, CUdevice device);
CUresult cuDevicePrimaryCtxRelease(CUdevice device);
CUresult cuDevicePrimaryCtxSetFlags(CUdevice device, unsigned flags);
CUresult cuDevicePrimaryCtxGetState(CUdevice device, unsigned* flags, int* active);
CUresult cuDevicePrimaryCtxReset(CUdevice device);
CUresult cuCtxGetFlags(unsigned* flags);
CUresult cuCtxGetApiVersion(CUcontext context, unsigned* version);
CUresult cuCtxSetCacheConfig(int config);
CUresult cuCtxGetCacheConfig(int* config);
CUresult cuCtxSetSharedMemConfig(int config);
CUresult cuCtxGetSharedMemConfig(int* config);
CUresult cuCtxSetLimit(int limit, std::size_t value);
CUresult cuCtxGetLimit(std::size_t* value, int limit);
CUresult cuCtxGetStreamPriorityRange(int* least, int* greatest);
CUresult cuDeviceGetByPCIBusId(CUdevice* device, const char* pci_bus_id);
CUresult cuCtxGetDevice(CUdevice* device);
CUresult cuCtxSynchronize();
CUresult cuDeviceComputeCapability(int* major, int* minor, CUdevice device);
CUresult cuDeviceGetPCIBusId(char* pci_bus_id, int length, CUdevice device);
CUresult cuMemAlloc(CUdeviceptr* device, std::size_t bytes);
CUresult cuMemAllocPitch(CUdeviceptr* device, std::size_t* pitch, std::size_t width, std::size_t height, unsigned element_size);
CUresult cuMemGetAddressRange(CUdeviceptr* base, std::size_t* bytes, CUdeviceptr pointer);
CUresult cuMemAllocManaged(CUdeviceptr* device, std::size_t bytes, unsigned flags);
CUresult cuMemFree(CUdeviceptr device);
CUresult cuPointerGetAttribute(void* data, int attribute, CUdeviceptr pointer);
CUresult cuMemAllocHost(void** host, std::size_t bytes);
CUresult cuMemHostAlloc(void** host, std::size_t bytes, unsigned flags);
CUresult cuMemHostGetDevicePointer(CUdeviceptr* device, void* host, unsigned flags);
CUresult cuMemHostGetFlags(unsigned* flags, void* host);
CUresult cuMemFreeHost(void* host);
CUresult cuMemcpyHtoD(CUdeviceptr device, const void* host, std::size_t bytes);
CUresult cuMemcpyDtoH(void* host, CUdeviceptr device, std::size_t bytes);
CUresult cuMemsetD8(CUdeviceptr device, unsigned char value, std::size_t bytes);
CUresult cuMemsetD16(CUdeviceptr device, unsigned short value, std::size_t count);
CUresult cuMemsetD16Async(CUdeviceptr device, unsigned short value, std::size_t count, CUstream stream);
CUresult cuMemsetD2D32(CUdeviceptr device, std::size_t pitch, unsigned value, std::size_t width, std::size_t height);
CUresult cuMemsetD32(CUdeviceptr device, unsigned value, std::size_t count);
CUresult cuMemsetD8Async(CUdeviceptr device, unsigned char value, std::size_t bytes, CUstream stream);
CUresult cuMemsetD32Async(CUdeviceptr device, unsigned value, std::size_t count, CUstream stream);
CUresult cuMemsetD2D8(CUdeviceptr device, std::size_t pitch, unsigned char value, std::size_t width, std::size_t height);
CUresult cuModuleLoad(CUmodule* module, const char* path);
CUresult cuModuleLoadData(CUmodule* module, const void* image);
CUresult cuModuleLoadDataEx(CUmodule* module, const void* image, unsigned option_count, void* options, void** option_values);
CUresult cuModuleLoadFatBinary(CUmodule* module, const void* fatbin);
CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* name);
enum CUfunction_attribute {
    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1,
    CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2,
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3,
    CU_FUNC_ATTRIBUTE_NUM_REGS = 4
};
CUresult cuFuncGetAttribute(int* value, CUfunction_attribute attribute, CUfunction function);
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int* num_blocks, CUfunction function, int block_size, std::size_t dynamic_smem);
CUresult cuModuleGetGlobal(CUdeviceptr* device, std::size_t* bytes, CUmodule module, const char* name);
CUresult cuMemcpyDtoD(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes);
CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes);
CUresult cuMemcpyDtoDAsync(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream);
CUresult cuMemPrefetchAsync(CUdeviceptr device, std::size_t bytes, CUdevice destination, CUstream stream);
CUresult cuLaunchKernel(CUfunction function,
                        unsigned grid_x, unsigned grid_y, unsigned grid_z,
                        unsigned block_x, unsigned block_y, unsigned block_z,
                        unsigned shared_bytes, CUstream stream,
                        void** params, void** extra);
CUresult cuModuleUnload(CUmodule module);
CUresult cuStreamCreate(CUstream* stream, unsigned flags);
CUresult cuStreamCreateWithPriority(CUstream* stream, unsigned flags, int priority);
CUresult cuStreamGetPriority(CUstream stream, int* priority);
CUresult cuStreamGetFlags(CUstream stream, unsigned* flags);
CUresult cuStreamDestroy(CUstream stream);
CUresult cuStreamSynchronize(CUstream stream);
CUresult cuStreamQuery(CUstream stream);
CUresult cuMemcpyHtoDAsync(CUdeviceptr device, const void* host, std::size_t bytes, CUstream stream);
CUresult cuMemcpyDtoHAsync(void* host, CUdeviceptr device, std::size_t bytes, CUstream stream);
CUresult cuEventCreate(CUevent* event, unsigned flags);
CUresult cuEventRecord(CUevent event, CUstream stream);
CUresult cuEventSynchronize(CUevent event);
CUresult cuEventElapsedTime(float* milliseconds, CUevent start, CUevent end);
CUresult cuEventDestroy(CUevent event);
CUresult cuEventQuery(CUevent event);
CUresult cuStreamWaitEvent(CUstream stream, CUevent event, unsigned flags);

// CUDA runtime memory entry points. They create the driver context on first use.
using cudaError_t = int;
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4
};
constexpr int cudaCpuDeviceId = -1;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;
constexpr cudaError_t cudaErrorNotReady = 600;

cudaError_t cudaMalloc(void** pointer, std::size_t bytes);
cudaError_t cudaMallocPitch(void** pointer, std::size_t* pitch, std::size_t width, std::size_t height);
cudaError_t cudaMallocManaged(void** pointer, std::size_t bytes, unsigned flags = 1);
cudaError_t cudaFree(void* pointer);
enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost = 1,
    cudaMemoryTypeDevice = 2,
    cudaMemoryTypeManaged = 3
};
struct cudaPointerAttributes {
    cudaMemoryType type;
    int device;
    void* devicePointer;
    void* hostPointer;
};
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* pointer);
cudaError_t cudaMallocHost(void** pointer, std::size_t bytes);
cudaError_t cudaHostAlloc(void** pointer, std::size_t bytes, unsigned flags);
cudaError_t cudaFreeHost(void* pointer);
cudaError_t cudaHostGetDevicePointer(void** device, void* host, unsigned flags);
cudaError_t cudaMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes);
cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaMemcpy2D(void* dst, std::size_t dst_pitch, const void* src, std::size_t src_pitch,
                         std::size_t width, std::size_t height, cudaMemcpyKind kind);
cudaError_t cudaMemset2D(void* pointer, std::size_t pitch, int value, std::size_t width, std::size_t height);
cudaError_t cudaMemset(void* pointer, int value, std::size_t bytes);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaDeviceReset();
struct cudaFuncAttributes {
    std::size_t sharedSizeBytes;
    std::size_t constSizeBytes;
    std::size_t localSizeBytes;
    int maxThreadsPerBlock;
    int numRegs;
};
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attributes, const void* function);
cudaError_t cudaFuncSetAttribute(const void* function, int attribute, int value);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* num_blocks, const void* function, int block_size, std::size_t dynamic_smem);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* num_blocks, const void* function, int block_size,
                                                                  std::size_t dynamic_smem, unsigned flags);
cudaError_t cudaDeviceCanAccessPeer(int* can_access, int device, int peer);
cudaError_t cudaOccupancyMaxPotentialBlockSize(int* min_grid_size, int* block_size, const void* function, std::size_t dynamic_smem, int block_size_limit);
cudaError_t cudaOccupancyMaxPotentialBlockSizeWithFlags(int* min_grid_size, int* block_size, const void* function, std::size_t dynamic_smem, int block_size_limit, unsigned flags);
cudaError_t cudaGetDeviceCount(int* count);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDevice(int* device);
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();
cudaError_t cudaDriverGetVersion(int* version);
cudaError_t cudaRuntimeGetVersion(int* version);
enum cudaDeviceAttr {
    cudaDevAttrMaxThreadsPerBlock = 1,
    cudaDevAttrWarpSize = 10,
    cudaDevAttrClockRate = 13,
    cudaDevAttrMultiProcessorCount = 16
};
struct cudaDeviceProp {
    char name[256];
    std::size_t totalGlobalMem;
    int warpSize;
    int maxThreadsPerBlock;
    int clockRate;
    int multiProcessorCount;
};
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties, int device);
cudaError_t cudaDeviceGetPCIBusId(char* pci_bus_id, int length, int device);
cudaError_t cudaChooseDevice(int* device, const cudaDeviceProp* properties);
cudaError_t cudaThreadSynchronize();
cudaError_t cudaThreadExit();
cudaError_t cudaSetDeviceFlags(unsigned flags);
cudaError_t cudaDeviceGetLimit(std::size_t* value, int limit);
cudaError_t cudaDeviceSetLimit(int limit, std::size_t value);
cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device);
using cudaStream_t = void*;
using cudaEvent_t = void*;
cudaError_t cudaStreamCreate(cudaStream_t* stream);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned flags);
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned flags, int priority);
cudaError_t cudaStreamGetPriority(cudaStream_t stream, int* priority);
cudaError_t cudaStreamQuery(cudaStream_t stream);
cudaError_t cudaStreamDestroy(cudaStream_t stream);
cudaError_t cudaStreamSynchronize(cudaStream_t stream);
cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaMemsetAsync(void* pointer, int value, std::size_t bytes, cudaStream_t stream);
cudaError_t cudaMemcpy2DAsync(void* dst, std::size_t dst_pitch, const void* src, std::size_t src_pitch,
                              std::size_t width, std::size_t height, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaEventCreate(cudaEvent_t* event);
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream);
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventElapsedTime(float* milliseconds, cudaEvent_t start, cudaEvent_t end);
cudaError_t cudaEventDestroy(cudaEvent_t event);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned flags);
cudaError_t cudaEventQuery(cudaEvent_t event);
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned flags);
cudaError_t cudaMemPrefetchAsync(const void* pointer, std::size_t bytes, int device, cudaStream_t stream = nullptr);

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

// Registration hooks used by host code in place of an nvcc fatbinary.
void** __cudaRegisterFatBinary(void* fatCubin);
void __cudaRegisterFunction(void** fatCubinHandle, const char* hostFun, char* deviceFun,
                            const char* deviceName, int threadLimit, void* tid, void* bid,
                            void* blockDim, void* gridDim, int* warpSize);
void __cudaRegisterVar(void** fatCubinHandle, char* hostVar, char* deviceAddress, const char* deviceName,
                       int ext, std::size_t size, int constant, int global);
void __cudaUnregisterFatBinary(void** fatCubinHandle);
void __cudaRegisterFatBinaryEnd(void** fatCubinHandle);
void __cudaRegisterTexture(void** fatCubinHandle, const void* hostVar, const void** deviceAddress,
                           const char* deviceName, int dim, int norm, int ext);
void __cudaRegisterShared(void** fatCubinHandle, void** devicePtr);
void __cudaRegisterSharedVar(void** fatCubinHandle, void** devicePtr, std::size_t size, std::size_t alignment, int storage);
unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, std::size_t shared_bytes = 0, cudaStream_t stream = nullptr);
cudaError_t __cudaPopCallConfiguration(dim3* grid, dim3* block, std::size_t* shared_bytes, cudaStream_t* stream);
cudaError_t cudaLaunchKernel(const void* function, dim3 grid, dim3 block,
                             void** args, std::size_t shared_bytes, cudaStream_t stream);
cudaError_t cudaGetSymbolAddress(void** device, const void* symbol);
cudaError_t cudaGetSymbolSize(std::size_t* size, const void* symbol);
struct cudaChannelFormatDesc {
    int x, y, z, w;
    int f;
};
using cudaArray_t = void*;
cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, int format);
cudaError_t cudaMallocArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, std::size_t width, std::size_t height = 0);
cudaError_t cudaFreeArray(cudaArray_t array);
cudaError_t cudaMemcpyToArray(cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                              const void* src, std::size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaMemcpyFromArray(void* dst, cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                std::size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaBindTexture(std::size_t* offset, const void* texref, const void* device,
                            const cudaChannelFormatDesc* desc, std::size_t bytes);
cudaError_t cudaBindTextureToArray(const void* texref, cudaArray_t array, const cudaChannelFormatDesc* desc);
cudaError_t cudaUnbindTexture(const void* texref);
struct CUDA_ARRAY_DESCRIPTOR {
    std::size_t Width;
    std::size_t Height;
    unsigned Format;
    unsigned NumChannels;
};
CUresult cuArrayCreate(CUarray* array, const CUDA_ARRAY_DESCRIPTOR* desc);
CUresult cuArrayDestroy(CUarray array);
CUresult cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR* desc, CUarray array);
CUresult cuMemcpyHtoA(CUarray array, std::size_t offset, const void* host, std::size_t bytes);
CUresult cuMemcpyAtoH(void* host, CUarray array, std::size_t offset, std::size_t bytes);
CUresult cuTexRefCreate(CUtexref* texref);
CUresult cuTexRefDestroy(CUtexref texref);
CUresult cuTexRefSetAddress(std::size_t* offset, CUtexref texref, CUdeviceptr address, std::size_t bytes);
CUresult cuTexRefSetArray(CUtexref texref, CUarray array, unsigned flags);
CUresult cuTexRefGetAddress(CUdeviceptr* address, CUtexref texref);
CUresult cuModuleGetTexRef(CUtexref* texref, CUmodule module, const char* name);
CUresult cuSurfRefSetArray(CUsurfref surfref, CUarray array, unsigned flags);
CUresult cuModuleGetSurfRef(CUsurfref* surfref, CUmodule module, const char* name);
CUresult cuTexRefSetFlags(CUtexref texref, unsigned flags);
CUresult cuTexRefGetFlags(unsigned* flags, CUtexref texref);
CUresult cuTexRefSetFilterMode(CUtexref texref, unsigned mode);
CUresult cuTexRefGetFilterMode(unsigned* mode, CUtexref texref);
CUresult cuTexRefSetAddressMode(CUtexref texref, int dim, unsigned mode);
CUresult cuTexRefGetAddressMode(unsigned* mode, CUtexref texref, int dim);
CUresult cuTexRefSetFormat(CUtexref texref, unsigned format, int channels);
CUresult cuTexRefGetFormat(unsigned* format, int* channels, CUtexref texref);
CUresult cuTexRefGetArray(CUarray* array, CUtexref texref);
enum CUmemorytype {
    CU_MEMORYTYPE_HOST = 1,
    CU_MEMORYTYPE_DEVICE = 2,
    CU_MEMORYTYPE_ARRAY = 3
};
struct CUDA_MEMCPY2D {
    std::size_t srcXInBytes;
    std::size_t srcY;
    CUmemorytype srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    std::size_t srcPitch;
    std::size_t dstXInBytes;
    std::size_t dstY;
    CUmemorytype dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    std::size_t dstPitch;
    std::size_t WidthInBytes;
    std::size_t Height;
};
CUresult cuMemcpy2D(const CUDA_MEMCPY2D* copy);
CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* copy, CUstream stream);
CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream);
CUresult cuMemHostRegister(void* host, std::size_t bytes, unsigned flags);
CUresult cuMemHostUnregister(void* host);
CUresult cuMemAdvise(CUdeviceptr device, std::size_t bytes, int advice, CUdevice destination);
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* num_blocks, CUfunction function, int block_size, std::size_t dynamic_smem, unsigned flags);
CUresult cuFuncSetCacheConfig(CUfunction function, int config);
using CUstreamCallback = void (*)(CUstream stream, CUresult status, void* user);
CUresult cuStreamAddCallback(CUstream stream, CUstreamCallback callback, void* user, unsigned flags);
cudaError_t cudaHostRegister(void* host, std::size_t bytes, unsigned flags);
cudaError_t cudaHostUnregister(void* host);
cudaError_t cudaFuncSetCacheConfig(const void* function, int config);
struct CUDA_ARRAY3D_DESCRIPTOR {
    std::size_t Width;
    std::size_t Height;
    std::size_t Depth;
    unsigned Format;
    unsigned NumChannels;
    unsigned Flags;
};
CUresult cuArray3DCreate(CUarray* array, const CUDA_ARRAY3D_DESCRIPTOR* desc);
CUresult cuArray3DGetDescriptor(CUDA_ARRAY3D_DESCRIPTOR* desc, CUarray array);
struct CUDA_MEMCPY3D {
    std::size_t srcXInBytes;
    std::size_t srcY;
    std::size_t srcZ;
    std::size_t srcLOD;
    CUmemorytype srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    void* reserved0;
    std::size_t srcPitch;
    std::size_t srcHeight;
    std::size_t dstXInBytes;
    std::size_t dstY;
    std::size_t dstZ;
    std::size_t dstLOD;
    CUmemorytype dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    void* reserved1;
    std::size_t dstPitch;
    std::size_t dstHeight;
    std::size_t WidthInBytes;
    std::size_t Height;
    std::size_t Depth;
};
CUresult cuMemcpy3D(const CUDA_MEMCPY3D* copy);
CUresult cuMemcpy3DAsync(const CUDA_MEMCPY3D* copy, CUstream stream);
struct CUDA_MEMCPY3D_PEER {
    std::size_t srcXInBytes;
    std::size_t srcY;
    std::size_t srcZ;
    std::size_t srcLOD;
    CUmemorytype srcMemoryType;
    const void* srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    CUcontext srcContext;
    std::size_t srcPitch;
    std::size_t srcHeight;
    std::size_t dstXInBytes;
    std::size_t dstY;
    std::size_t dstZ;
    std::size_t dstLOD;
    CUmemorytype dstMemoryType;
    void* dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    CUcontext dstContext;
    std::size_t dstPitch;
    std::size_t dstHeight;
    std::size_t WidthInBytes;
    std::size_t Height;
    std::size_t Depth;
};
CUresult cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER* copy);
CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER* copy, CUstream stream);
CUresult cuParamSetTexRef(CUfunction function, int texunit, CUtexref texref);
CUresult cuMemsetD2D16(CUdeviceptr device, std::size_t pitch, unsigned short value, std::size_t width, std::size_t height);
CUresult cuPointerGetAttributes(unsigned count, int* attributes, void** data, CUdeviceptr pointer);
CUresult cuCtxAttach(CUcontext* context, unsigned flags);
CUresult cuCtxDetach(CUcontext context);
CUresult cuDeviceCanAccessPeer(int* can_access, CUdevice device, CUdevice peer);
cudaError_t cudaGetTextureAlignmentOffset(std::size_t* offset, const void* texref);
using CUmipmappedArray = void*;
CUresult cuTexRefGetMipmappedArray(CUmipmappedArray* array, CUtexref texref);
using CUtexObject = unsigned long long;
enum CUresourcetype {
    CU_RESOURCE_TYPE_ARRAY = 0,
    CU_RESOURCE_TYPE_MIPMAPPED_ARRAY = 1,
    CU_RESOURCE_TYPE_LINEAR = 2,
    CU_RESOURCE_TYPE_PITCH2D = 3
};
struct CUDA_RESOURCE_DESC {
    CUresourcetype resType;
    union {
        struct {
            CUarray hArray;
        } array;
        struct {
            CUmipmappedArray hMipmappedArray;
        } mipmap;
        struct {
            CUdeviceptr devPtr;
            unsigned format;
            unsigned numChannels;
            std::size_t sizeInBytes;
        } linear;
        struct {
            CUdeviceptr devPtr;
            unsigned format;
            unsigned numChannels;
            std::size_t width;
            std::size_t height;
            std::size_t pitchInBytes;
        } pitch2D;
        struct {
            int reserved[32];
        } reserved;
    } res;
    unsigned flags;
};
struct CUDA_TEXTURE_DESC {
    unsigned addressMode[3];
    unsigned filterMode;
    unsigned flags;
    unsigned maxAnisotropy;
    unsigned mipmapFilterMode;
    float mipmapLevelBias;
    float minMipmapLevelClamp;
    float maxMipmapLevelClamp;
    float borderColor[4];
    int reserved[12];
};
struct CUDA_RESOURCE_VIEW_DESC {
    unsigned format;
    std::size_t width;
    std::size_t height;
    std::size_t depth;
    unsigned firstMipmapLevel;
    unsigned lastMipmapLevel;
    unsigned firstLayer;
    unsigned lastLayer;
};
CUresult cuMipmappedArrayCreate(CUmipmappedArray* array, const CUDA_ARRAY3D_DESCRIPTOR* desc, unsigned levels);
CUresult cuMipmappedArrayGetLevel(CUarray* level, CUmipmappedArray array, unsigned index);
CUresult cuMipmappedArrayDestroy(CUmipmappedArray array);
CUresult cuTexObjectCreate(CUtexObject* object, const CUDA_RESOURCE_DESC* resource,
                           const CUDA_TEXTURE_DESC* texture, const CUDA_RESOURCE_VIEW_DESC* view);
CUresult cuTexObjectDestroy(CUtexObject object);
CUresult cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC* resource, CUtexObject object);
CUresult cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC* texture, CUtexObject object);
CUresult cuTexRefSetMipmapFilterMode(CUtexref texref, unsigned mode);
CUresult cuTexRefGetMipmapFilterMode(unsigned* mode, CUtexref texref);
CUresult cuTexRefSetMipmapLevelBias(CUtexref texref, float bias);
CUresult cuTexRefGetMipmapLevelBias(float* bias, CUtexref texref);
CUresult cuTexRefSetMipmapLevelClamp(CUtexref texref, float minimum, float maximum);
CUresult cuTexRefGetMipmapLevelClamp(float* minimum, float* maximum, CUtexref texref);
CUresult cuTexRefSetMaxAnisotropy(CUtexref texref, unsigned anisotropy);
CUresult cuTexRefGetMaxAnisotropy(int* anisotropy, CUtexref texref);
CUresult cuTexRefSetBorderColor(CUtexref texref, float* color);
CUresult cuTexRefGetBorderColor(float* color, CUtexref texref);
using CUsurfObject = unsigned long long;
CUresult cuSurfObjectCreate(CUsurfObject* object, const CUDA_RESOURCE_DESC* resource);
CUresult cuSurfObjectDestroy(CUsurfObject object);
CUresult cuSurfObjectGetResourceDesc(CUDA_RESOURCE_DESC* resource, CUsurfObject object);
CUresult cuFuncSetBlockShape(CUfunction function, int x, int y, int z);
CUresult cuFuncSetSharedSize(CUfunction function, unsigned bytes);
CUresult cuParamSetSize(CUfunction function, unsigned bytes);
CUresult cuParamSeti(CUfunction function, int offset, unsigned value);
CUresult cuParamSetf(CUfunction function, int offset, float value);
CUresult cuParamSetv(CUfunction function, int offset, void* data, unsigned bytes);
CUresult cuLaunch(CUfunction function);
CUresult cuLaunchGrid(CUfunction function, int grid_x, int grid_y);
CUresult cuLaunchGridAsync(CUfunction function, int grid_x, int grid_y, CUstream stream);
CUresult cuStreamWriteValue32(CUstream stream, CUdeviceptr address, unsigned value, unsigned flags);
CUresult cuStreamWriteValue64(CUstream stream, CUdeviceptr address, unsigned long long value, unsigned flags);
CUresult cuStreamWaitValue32(CUstream stream, CUdeviceptr address, unsigned value, unsigned flags);
CUresult cuStreamWaitValue64(CUstream stream, CUdeviceptr address, unsigned long long value, unsigned flags);
cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, std::size_t bytes,
                               std::size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyHostToDevice);
cudaError_t cudaMemcpyFromSymbol(void* dst, const void* symbol, std::size_t bytes,
                                 std::size_t offset = 0, cudaMemcpyKind kind = cudaMemcpyDeviceToHost);
using CUlinkState = void*;
enum CUjitInputType {
    CU_JIT_INPUT_CUBIN = 0,
    CU_JIT_INPUT_PTX = 1,
    CU_JIT_INPUT_FATBINARY = 2,
    CU_JIT_INPUT_OBJECT = 3,
    CU_JIT_INPUT_LIBRARY = 4
};
CUresult cuLinkCreate(unsigned option_count, int* options, void** values, CUlinkState* state);
CUresult cuLinkAddData(CUlinkState state, CUjitInputType type, void* data, std::size_t bytes, const char* name,
                       unsigned option_count, int* options, void** values);
CUresult cuLinkAddFile(CUlinkState state, CUjitInputType type, const char* path,
                       unsigned option_count, int* options, void** values);
CUresult cuLinkComplete(CUlinkState state, void** image, std::size_t* bytes);
CUresult cuLinkDestroy(CUlinkState state);
CUresult cuMemcpyDtoA(CUarray array, std::size_t offset, CUdeviceptr device, std::size_t bytes);
CUresult cuMemcpyAtoD(CUdeviceptr device, CUarray array, std::size_t offset, std::size_t bytes);
CUresult cuMemcpyAtoA(CUarray dst, std::size_t dst_offset, CUarray src, std::size_t src_offset, std::size_t bytes);
CUresult cuMemcpyHtoAAsync(CUarray array, std::size_t offset, const void* host, std::size_t bytes, CUstream stream);
CUresult cuMemcpyAtoHAsync(void* host, CUarray array, std::size_t offset, std::size_t bytes, CUstream stream);
CUresult cuMemcpy2DUnaligned(const CUDA_MEMCPY2D* copy);
CUresult cuTexRefSetAddress2D(CUtexref texref, const CUDA_ARRAY_DESCRIPTOR* desc, CUdeviceptr address, std::size_t pitch);
CUresult cuTexRefSetMipmappedArray(CUtexref texref, CUmipmappedArray array, unsigned flags);
CUresult cuSurfRefGetArray(CUarray* array, CUsurfref surfref);
CUresult cuOccupancyMaxPotentialBlockSize(int* min_grid, int* block_size, CUfunction function,
                                          std::size_t dynamic_smem, int block_limit);
cudaError_t cudaConfigureCall(dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream);
cudaError_t cudaSetupArgument(const void* argument, std::size_t bytes, std::size_t offset);
cudaError_t cudaLaunch(const void* function);
cudaError_t cudaGetErrorName(cudaError_t error, const char** name);
cudaError_t cudaGetErrorString(cudaError_t error, const char** text);
cudaError_t cudaMemcpy2DToArray(cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                const void* src, std::size_t pitch, std::size_t width, std::size_t height,
                                cudaMemcpyKind kind);
cudaError_t cudaMemcpy2DFromArray(void* dst, std::size_t pitch, cudaArray_t array,
                                  std::size_t width_offset, std::size_t height_offset,
                                  std::size_t width, std::size_t height, cudaMemcpyKind kind);
cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                     const void* src, std::size_t pitch, std::size_t width, std::size_t height,
                                     cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaMemcpy2DFromArrayAsync(void* dst, std::size_t pitch, cudaArray_t array,
                                       std::size_t width_offset, std::size_t height_offset,
                                       std::size_t width, std::size_t height, cudaMemcpyKind kind,
                                       cudaStream_t stream);
using cudaTextureObject_t = unsigned long long;
cudaError_t cudaCreateTextureObject(cudaTextureObject_t* object, const CUDA_RESOURCE_DESC* resource,
                                    const CUDA_TEXTURE_DESC* texture, const CUDA_RESOURCE_VIEW_DESC* view);
cudaError_t cudaDestroyTextureObject(cudaTextureObject_t object);
cudaError_t cudaProfilerStart();
cudaError_t cudaProfilerStop();
cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest);
constexpr std::size_t CU_IPC_HANDLE_SIZE = 64;
struct CUipcMemHandle {
    char reserved[CU_IPC_HANDLE_SIZE];
};
CUresult cuIpcGetMemHandle(CUipcMemHandle* handle, CUdeviceptr pointer);
CUresult cuIpcOpenMemHandle(CUdeviceptr* pointer, CUipcMemHandle handle, unsigned flags);
CUresult cuIpcCloseMemHandle(CUdeviceptr pointer);
CUresult cuIpcGetEventHandle(CUipcMemHandle* handle, CUevent event);
CUresult cuIpcOpenEventHandle(CUevent* event, CUipcMemHandle handle);
enum CUmem_range_attribute {
    CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY = 1,
    CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION = 2,
    CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY = 3,
    CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION = 4
};
CUresult cuMemRangeGetAttribute(void* data, std::size_t data_bytes, CUmem_range_attribute attribute,
                                CUdeviceptr pointer, std::size_t bytes);
CUresult cuMemRangeGetAttributes(void** data, std::size_t* data_bytes, CUmem_range_attribute* attributes,
                                 std::size_t count, CUdeviceptr pointer, std::size_t bytes);
CUresult cuPointerSetAttribute(const void* value, int attribute, CUdeviceptr pointer);
CUresult cuStreamAttachMemAsync(CUstream stream, CUdeviceptr pointer, std::size_t bytes, unsigned flags);
enum CUstreamBatchMemOpType {
    CU_STREAM_MEM_OP_WAIT_VALUE_32 = 1,
    CU_STREAM_MEM_OP_WRITE_VALUE_32 = 2,
    CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES = 3,
    CU_STREAM_MEM_OP_WAIT_VALUE_64 = 4,
    CU_STREAM_MEM_OP_WRITE_VALUE_64 = 5
};
union CUstreamBatchMemOpParams {
    CUstreamBatchMemOpType operation;
    struct {
        CUstreamBatchMemOpType operation;
        CUdeviceptr address;
        union {
            unsigned value;
            unsigned long long value64;
        };
        unsigned flags;
        CUdeviceptr alias;
    } waitValue;
    struct {
        CUstreamBatchMemOpType operation;
        CUdeviceptr address;
        union {
            unsigned value;
            unsigned long long value64;
        };
        unsigned flags;
        CUdeviceptr alias;
    } writeValue;
    struct {
        CUstreamBatchMemOpType operation;
        unsigned flags;
    } flushRemoteWrites;
    unsigned long long pad[6];
};
CUresult cuStreamBatchMemOp(CUstream stream, unsigned count, CUstreamBatchMemOpParams* params, unsigned flags);
CUresult cuMemcpyPeer(CUdeviceptr dst, CUcontext dst_context, CUdeviceptr src, CUcontext src_context, std::size_t bytes);
CUresult cuMemcpyPeerAsync(CUdeviceptr dst, CUcontext dst_context, CUdeviceptr src, CUcontext src_context,
                           std::size_t bytes, CUstream stream);
CUresult cuMemsetD2D8Async(CUdeviceptr device, std::size_t pitch, unsigned char value, std::size_t width,
                           std::size_t height, CUstream stream);
CUresult cuMemsetD2D16Async(CUdeviceptr device, std::size_t pitch, unsigned short value, std::size_t width,
                            std::size_t height, CUstream stream);
CUresult cuMemsetD2D32Async(CUdeviceptr device, std::size_t pitch, unsigned value, std::size_t width,
                            std::size_t height, CUstream stream);
CUresult cuDeviceGetP2PAttribute(int* value, int attribute, CUdevice src, CUdevice dst);
CUresult cuCtxEnablePeerAccess(CUcontext peer, unsigned flags);
CUresult cuCtxDisablePeerAccess(CUcontext peer);
cudaError_t cudaMemcpyToArrayAsync(cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                   const void* src, std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaMemcpyFromArrayAsync(void* dst, cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                     std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream);
cudaError_t cudaMemcpyArrayToArray(cudaArray_t dst, std::size_t dst_width, std::size_t dst_height,
                                   cudaArray_t src, std::size_t src_width, std::size_t src_height,
                                   std::size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaIpcGetMemHandle(CUipcMemHandle* handle, void* pointer);
cudaError_t cudaIpcOpenMemHandle(void** pointer, CUipcMemHandle handle, unsigned flags);
cudaError_t cudaIpcCloseMemHandle(void* pointer);
struct CUdevprop {
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
    int sharedMemPerBlock;
    int totalConstantMemory;
    int SIMDWidth;
    int memPitch;
    int regsPerBlock;
    int clockRate;
    int textureAlign;
};
CUresult cuDeviceGetProperties(CUdevprop* properties, CUdevice device);
CUresult cuTexObjectGetResourceViewDesc(CUDA_RESOURCE_VIEW_DESC* view, CUtexObject object);
CUresult cuFuncSetSharedMemConfig(CUfunction function, int config);
CUresult cuProfilerStart();
CUresult cuProfilerStop();
CUresult cuProfilerInitialize(const char* config, const char* output, int mode);
CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(int* min_grid, int* block_size, CUfunction function,
                                                   std::size_t dynamic_smem, int block_limit, unsigned flags);
using CUgraphicsResource = void*;
CUresult cuGraphicsGLRegisterBuffer(CUgraphicsResource* resource, unsigned buffer, unsigned flags);
CUresult cuGraphicsUnregisterResource(CUgraphicsResource resource);
CUresult cuGraphicsResourceSetMapFlags(CUgraphicsResource resource, unsigned flags);
CUresult cuGraphicsMapResources(unsigned count, CUgraphicsResource* resources, CUstream stream);
CUresult cuGraphicsUnmapResources(unsigned count, CUgraphicsResource* resources, CUstream stream);
CUresult cuGraphicsResourceGetMappedPointer(CUdeviceptr* pointer, std::size_t* bytes, CUgraphicsResource resource);
cudaError_t cudaGetChannelDesc(cudaChannelFormatDesc* desc, cudaArray_t array);
cudaError_t cudaGetTextureReference(const void** texref, const void* symbol);
cudaError_t cudaMemcpy2DArrayToArray(cudaArray_t dst, std::size_t dst_width, std::size_t dst_height,
                                     cudaArray_t src, std::size_t src_width, std::size_t src_height,
                                     std::size_t width, std::size_t height, cudaMemcpyKind kind);
cudaError_t cudaGLRegisterBufferObject(unsigned buffer);
cudaError_t cudaGLMapBufferObject(void** pointer, unsigned buffer);
cudaError_t cudaGLUnmapBufferObject(unsigned buffer);
cudaError_t cudaGLUnregisterBufferObject(unsigned buffer);
cudaError_t cudaGraphicsGLRegisterBuffer(CUgraphicsResource* resource, unsigned buffer, unsigned flags);
cudaError_t cudaGraphicsMapResources(int count, CUgraphicsResource* resources, cudaStream_t stream);
cudaError_t cudaGraphicsUnmapResources(int count, CUgraphicsResource* resources, cudaStream_t stream);
cudaError_t cudaGraphicsResourceGetMappedPointer(void** pointer, std::size_t* bytes, CUgraphicsResource resource);
cudaError_t cudaGraphicsUnregisterResource(CUgraphicsResource resource);
struct CUuuid {
    char bytes[16];
};
CUresult cuGetExportTable(const void** table, const CUuuid* uuid);
cudaError_t cudaGetExportTable(const void** table, const CUuuid* uuid);
CUresult cuMemcpyHtoD_v2(CUdeviceptr device, const void* host, std::size_t bytes);
CUresult cuMemcpyDtoH_v2(void* host, CUdeviceptr device, std::size_t bytes);
CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes);
CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D* copy);
CUresult cuMemsetD8_v2(CUdeviceptr device, unsigned char value, std::size_t bytes);
CUresult cuMemsetD32_v2(CUdeviceptr device, unsigned value, std::size_t count);
cudaError_t cudaSetValidDevices(int* devices, int count);
CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr device, const void* host, std::size_t bytes, CUstream stream);
CUresult cuMemcpyDtoHAsync_v2(void* host, CUdeviceptr device, std::size_t bytes, CUstream stream);
CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream);
CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D* copy, CUstream stream);
CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D* copy);
CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D* copy, CUstream stream);
CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D* copy);
CUresult cuMemcpyHtoA_v2(CUarray array, std::size_t offset, const void* host, std::size_t bytes);
CUresult cuMemcpyAtoH_v2(void* host, CUarray array, std::size_t offset, std::size_t bytes);
CUresult cuMemcpyDtoA_v2(CUarray array, std::size_t offset, CUdeviceptr device, std::size_t bytes);
CUresult cuMemcpyAtoD_v2(CUdeviceptr device, CUarray array, std::size_t offset, std::size_t bytes);
CUresult cuMemcpyAtoA_v2(CUarray dst, std::size_t dst_offset, CUarray src, std::size_t src_offset, std::size_t bytes);
CUresult cuMemcpyHtoAAsync_v2(CUarray array, std::size_t offset, const void* host, std::size_t bytes, CUstream stream);
CUresult cuMemcpyAtoHAsync_v2(void* host, CUarray array, std::size_t offset, std::size_t bytes, CUstream stream);
CUresult cuMemsetD16_v2(CUdeviceptr device, unsigned short value, std::size_t count);
CUresult cuMemsetD2D8_v2(CUdeviceptr device, std::size_t pitch, unsigned char value, std::size_t width, std::size_t height);
CUresult cuMemsetD2D16_v2(CUdeviceptr device, std::size_t pitch, unsigned short value, std::size_t width, std::size_t height);
CUresult cuMemsetD2D32_v2(CUdeviceptr device, std::size_t pitch, unsigned value, std::size_t width, std::size_t height);
CUresult cuTexRefSetAddress2D_v2(CUtexref texref, const CUDA_ARRAY_DESCRIPTOR* desc, CUdeviceptr address, std::size_t pitch);
CUresult cuMemcpy_ptds(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes);
CUresult cuMemcpyPeer_ptds(CUdeviceptr dst, CUcontext dst_context, CUdeviceptr src, CUcontext src_context, std::size_t bytes);
CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr device, const void* host, std::size_t bytes);
CUresult cuMemcpyDtoH_v2_ptds(void* host, CUdeviceptr device, std::size_t bytes);
CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes);
CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D* copy);
CUresult cuMemsetD8_v2_ptds(CUdeviceptr device, unsigned char value, unsigned count);
CUresult cuMemsetD16_v2_ptds(CUdeviceptr device, unsigned short value, unsigned count);
CUresult cuMemsetD32_v2_ptds(CUdeviceptr device, unsigned value, unsigned count);
CUresult cuMemsetD2D8_v2_ptds(CUdeviceptr device, unsigned pitch, unsigned char value, unsigned width, unsigned height);
CUresult cuMemsetD2D16_v2_ptds(CUdeviceptr device, unsigned pitch, unsigned short value, unsigned width, unsigned height);
CUresult cuMemsetD2D32_v2_ptds(CUdeviceptr device, unsigned pitch, unsigned value, unsigned width, unsigned height);
CUresult cuMemcpyAsync_ptsz(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream);
CUresult cuMemcpyPeerAsync_ptsz(CUdeviceptr dst, CUcontext dst_context, CUdeviceptr src, CUcontext src_context,
                               std::size_t bytes, CUstream stream);
CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr device, const void* host, std::size_t bytes, CUstream stream);
CUresult cuMemcpyDtoHAsync_v2_ptsz(void* host, CUdeviceptr device, std::size_t bytes, CUstream stream);
CUresult cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream);
CUresult cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D* copy, CUstream stream);
CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D* copy, CUstream stream);
CUresult cuMemcpyHtoAAsync_v2_ptsz(CUarray array, std::size_t offset, const void* host, std::size_t bytes, CUstream stream);
CUresult cuMemcpyAtoHAsync_v2_ptsz(void* host, CUarray array, std::size_t offset, std::size_t bytes, CUstream stream);
CUresult cuMemsetD8Async_ptsz(CUdeviceptr device, unsigned char value, std::size_t bytes, CUstream stream);
CUresult cuMemsetD2D8Async_ptsz(CUdeviceptr device, std::size_t pitch, unsigned char value, std::size_t width,
                               std::size_t height, CUstream stream);
CUresult cuLaunchKernel_ptsz(CUfunction function,
                             unsigned grid_x, unsigned grid_y, unsigned grid_z,
                             unsigned block_x, unsigned block_y, unsigned block_z,
                             unsigned shared_bytes, CUstream stream,
                             void** params, void** extra);
CUresult cuEventRecord_ptsz(CUevent event, CUstream stream);
CUresult cuStreamWriteValue32_ptsz(CUstream stream, CUdeviceptr address, unsigned value, unsigned flags);
CUresult cuStreamWaitValue32_ptsz(CUstream stream, CUdeviceptr address, unsigned value, unsigned flags);
CUresult cuStreamBatchMemOp_ptsz(CUstream stream, unsigned count, CUstreamBatchMemOpParams* params, unsigned flags);
CUresult cuStreamGetPriority_ptsz(CUstream stream, int* priority);
CUresult cuStreamGetFlags_ptsz(CUstream stream, unsigned* flags);
CUresult cuStreamWaitEvent_ptsz(CUstream stream, CUevent event, unsigned flags);
CUresult cuStreamAddCallback_ptsz(CUstream stream, CUstreamCallback callback, void* user, unsigned flags);
CUresult cuStreamSynchronize_ptsz(CUstream stream);
CUresult cuStreamQuery_ptsz(CUstream stream);
CUresult cuStreamAttachMemAsync_ptsz(CUstream stream, CUdeviceptr pointer, std::size_t bytes, unsigned flags);
CUresult cuGraphicsMapResources_ptsz(unsigned count, CUgraphicsResource* resources, CUstream stream);
CUresult cuGraphicsUnmapResources_ptsz(unsigned count, CUgraphicsResource* resources, CUstream stream);
CUresult cuMemPrefetchAsync_ptsz(CUdeviceptr device, std::size_t bytes, CUdevice destination, CUstream stream);
CUresult cuGraphicsSubResourceGetMappedArray(CUarray* array, CUgraphicsResource resource, unsigned index, unsigned level);
CUresult cuGraphicsResourceGetMappedMipmappedArray(CUmipmappedArray* array, CUgraphicsResource resource);
int __cudaSynchronizeThreads(void**, void*);
