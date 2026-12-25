// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "config.hpp"
#include "driver.hpp"
#include "ptx.hpp"
#include "sim.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <zlib.h>
#include <zstd.h>

namespace {
struct Param {
    std::string name;
    unsigned bytes = 0;
};

struct GlobalVar {
    CUdeviceptr address = 0;
    std::size_t bytes = 0;
};

struct Module {
    std::string path;
    std::string owned_path;
    std::unordered_map<std::string, GlobalVar> globals;
};

struct Function {
    Module* module = nullptr;
    std::string name;
    std::vector<Param> params;
    unsigned block[3] = {1, 1, 1};
    unsigned shared = 0;
    std::vector<std::uint8_t> packed;
};

PtxMemory memory;
std::unordered_map<CUdeviceptr, std::size_t> allocations;
struct CudaArray {
    std::vector<std::uint8_t> bytes;
    std::size_t width = 0;
    std::size_t height = 1;
    std::size_t depth = 1;
    unsigned elem = 4;
};
std::unordered_map<void*, CudaArray> arrays;
struct TextureBind {
    bool from_array = false;
    void* array = nullptr;
    CUdeviceptr address = 0;
    std::size_t bytes = 0;
    unsigned elem = 4;
    std::size_t width = 0;
    std::size_t height = 1;
    std::size_t pitch = 0;
    void* mipmap = nullptr;
};
TextureBind texture_bind;
bool texture_bound = false;
const void* bound_texref = nullptr;
unsigned long long bound_texobject = 0;
void* surface_array = nullptr;
bool surface_bound = false;
std::unordered_map<void*, TextureBind> texrefs;
struct TexAttr {
    unsigned flags = 0;
    unsigned filter = 0;
    unsigned address_mode[3] = {0, 0, 0};
    unsigned format = 3;
    int channels = 1;
    unsigned anisotropy = 1;
    unsigned mip_filter = 0;
    float mip_bias = 0;
    float mip_min = 0;
    float mip_max = 0;
    float border[4] = {};
};
std::unordered_map<void*, TexAttr> texattrs;
struct RegisteredTexture {
    std::string name;
    int dim = 0;
    int norm = 0;
};
std::unordered_map<const void*, RegisteredTexture> registered_textures;
std::unordered_map<const void*, TextureBind> runtime_binds;
std::unordered_set<void*> registered_host;
struct Mipmap {
    std::vector<CUarray> levels;
    CUDA_ARRAY3D_DESCRIPTOR desc{};
};
std::unordered_map<void*, Mipmap> mipmaps;
std::unordered_set<void*> mip_levels;
struct TexObject {
    CUDA_RESOURCE_DESC resource{};
    CUDA_TEXTURE_DESC texture{};
    CUDA_RESOURCE_VIEW_DESC view{};
    bool has_view = false;
};
struct GraphicsResource {
    CUdeviceptr pointer = 0;
    std::size_t bytes = 0;
    unsigned flags = 0;
    bool mapped = false;
    unsigned buffer = 0;
};
std::unordered_map<void*, GraphicsResource> graphics;
std::unordered_map<unsigned, void*> gl_buffers;
int shared_mem_config = 0;
std::unordered_map<unsigned long long, TexObject> texobjects;

unsigned channel_bytes(const cudaChannelFormatDesc* desc) {
    if (!desc) return 4;
    int bits = desc->x + desc->y + desc->z + desc->w;
    if (bits <= 0 || bits % 8) return 0;
    return static_cast<unsigned>(bits / 8);
}

bool fill_texture(PtxTexture& out, const TextureBind& bind, const void* texref, unsigned long long texobject) {
    out = PtxTexture{};
    out.sampler = true;
    if (texobject && texobjects.count(texobject)) {
        const auto& desc = texobjects[texobject].texture;
        out.filter = desc.filterMode;
        out.flags = desc.flags;
        for (unsigned i = 0; i < 3; ++i) out.address[i] = desc.addressMode[i];
        for (unsigned i = 0; i < 4; ++i) out.border[i] = desc.borderColor[i];
    } else if (texref && texattrs.count(const_cast<void*>(texref))) {
        const auto& attr = texattrs[const_cast<void*>(texref)];
        out.filter = attr.filter;
        out.flags = attr.flags;
        for (unsigned i = 0; i < 3; ++i) out.address[i] = attr.address_mode[i];
        for (unsigned i = 0; i < 4; ++i) out.border[i] = attr.border[i];
    }
    if (!bind.elem) return false;
    const std::uint8_t* source = nullptr;
    std::vector<std::uint8_t> linear;
    std::size_t bytes = bind.bytes;
    if (bind.from_array) {
        if (!arrays.count(bind.array)) return false;
        auto* stored = static_cast<CudaArray*>(bind.array);
        source = stored->bytes.data();
        bytes = stored->bytes.size();
        out.width = static_cast<unsigned>(stored->width);
        out.height = static_cast<unsigned>(stored->height);
    } else {
        std::size_t row = bind.width * bind.elem;
        if (bind.pitch && bind.height && row) {
            linear.resize(row * bind.height);
            for (std::size_t y = 0; y < bind.height; ++y) {
                for (std::size_t i = 0; i < row; ++i) {
                    auto found = memory.global.find(bind.address + y * bind.pitch + i);
                    linear[y * row + i] = found == memory.global.end() ? 0 : found->second;
                }
            }
            bytes = linear.size();
            out.width = static_cast<unsigned>(bind.width);
            out.height = static_cast<unsigned>(bind.height);
        } else {
            linear.resize(bytes);
            for (std::size_t i = 0; i < bytes; ++i) {
                auto found = memory.global.find(bind.address + i);
                linear[i] = found == memory.global.end() ? 0 : found->second;
            }
            out.width = static_cast<unsigned>(bytes / bind.elem);
            out.height = 1;
        }
        source = linear.data();
    }
    std::size_t count = bytes / bind.elem;
    for (std::size_t i = 0; i < count; ++i) {
        std::uint64_t value = 0;
        for (unsigned byte = 0; byte < bind.elem && byte < 8; ++byte)
            value |= static_cast<std::uint64_t>(source[i * bind.elem + byte]) << (8 * byte);
        out.texels[i] = value;
    }
    return true;
}

void refresh_texture() {
    memory.texture.clear();
    memory.textures.clear();
    memory.texture_bound = texture_bound;
    memory.tex_sampler = texture_bound;
    memory.tex_filter = 0;
    memory.tex_flags = 0;
    memory.tex_address[0] = memory.tex_address[1] = memory.tex_address[2] = 0;
    memory.tex_border[0] = memory.tex_border[1] = memory.tex_border[2] = memory.tex_border[3] = 0;
    if (bound_texobject && texobjects.count(bound_texobject)) {
        const auto& desc = texobjects[bound_texobject].texture;
        memory.tex_filter = desc.filterMode;
        memory.tex_flags = desc.flags;
        for (unsigned i = 0; i < 3; ++i) memory.tex_address[i] = desc.addressMode[i];
        for (unsigned i = 0; i < 4; ++i) memory.tex_border[i] = desc.borderColor[i];
    } else if (bound_texref && texattrs.count(const_cast<void*>(bound_texref))) {
        const auto& attr = texattrs[const_cast<void*>(bound_texref)];
        memory.tex_filter = attr.filter;
        memory.tex_flags = attr.flags;
        for (unsigned i = 0; i < 3; ++i) memory.tex_address[i] = attr.address_mode[i];
        for (unsigned i = 0; i < 4; ++i) memory.tex_border[i] = attr.border[i];
    }
    memory.tex_width = 0;
    memory.tex_height = 0;
    if (texture_bound && texture_bind.elem) {
        PtxTexture current;
        if (fill_texture(current, texture_bind, bound_texref, bound_texobject)) {
            memory.texture = current.texels;
            memory.tex_width = current.width;
            memory.tex_height = current.height;
        }
    }
    for (const auto& item : registered_textures) {
        auto bound = runtime_binds.find(item.first);
        if (bound == runtime_binds.end()) continue;
        PtxTexture named;
        if (fill_texture(named, bound->second, item.first, 0)) memory.textures[item.second.name] = std::move(named);
    }
}

void refresh_surface() {
    memory.surface.clear();
    memory.surface_bound = surface_bound;
    memory.surf_width = 0;
    memory.surf_height = 0;
    if (!surface_bound || !surface_array || !arrays.count(surface_array)) return;
    auto* stored = static_cast<CudaArray*>(surface_array);
    memory.surf_width = static_cast<unsigned>(stored->width);
    memory.surf_height = static_cast<unsigned>(stored->height);
    std::size_t count = stored->elem ? stored->bytes.size() / stored->elem : 0;
    for (std::size_t i = 0; i < count; ++i) {
        std::uint64_t value = 0;
        for (unsigned byte = 0; byte < stored->elem && byte < 8; ++byte)
            value |= static_cast<std::uint64_t>(stored->bytes[i * stored->elem + byte]) << (8 * byte);
        memory.surface[i] = value;
    }
}

void store_surface() {
    if (!surface_bound || !surface_array || !arrays.count(surface_array)) return;
    auto* stored = static_cast<CudaArray*>(surface_array);
    for (const auto& item : memory.surface) {
        std::size_t offset = static_cast<std::size_t>(item.first) * stored->elem;
        if (offset + stored->elem > stored->bytes.size()) continue;
        for (unsigned byte = 0; byte < stored->elem && byte < 8; ++byte)
            stored->bytes[offset + byte] = static_cast<std::uint8_t>(item.second >> (8 * byte));
    }
}
struct HostAlloc {
    std::size_t bytes = 0;
    unsigned flags = 0;
    bool mapped = false;
};
std::unordered_map<void*, HostAlloc> host_allocations;
std::unordered_map<CUdeviceptr, void*> mapped_host;
std::unordered_map<unsigned long long, CUDA_RESOURCE_DESC> surfobjects;
struct LinkState {
    std::string image;
};
std::unordered_map<void*, LinkState> links;
struct LaunchArgument {
    std::size_t offset = 0;
    std::vector<std::uint8_t> bytes;
};
struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t shared = 0;
    cudaStream_t stream = nullptr;
    std::vector<LaunchArgument> arguments;
};
std::vector<LaunchConfig> launch_stack;
struct Managed {
    void* host = nullptr;
    CUdeviceptr device = 0;
    std::size_t bytes = 0;
    int read_mostly = 0;
    int preferred = -2;
    int accessed_by = -2;
    int last_prefetch = -2;
};
std::unordered_map<void*, Managed> managed_by_host;
std::unordered_map<CUdeviceptr, void*> managed_by_device;
CUdeviceptr next_address = 0x10000;
bool initialized = false;
bool context_created = false;
CUcontext current_context = nullptr;
std::vector<CUcontext> context_stack;
int primary_refs = 0;
std::unordered_map<CUmodule, Module> modules;
std::unordered_map<CUfunction, Function> functions;
std::uintptr_t next_handle = 1;
struct StreamInfo {
    unsigned flags = 0;
    int priority = 0;
};
std::unordered_map<CUstream, StreamInfo> streams;
unsigned context_flags = 0;
int cache_config = 0;
int shared_config = 0;
std::size_t limit_stack = 1024;
std::size_t limit_printf = 1024 * 1024;
std::size_t limit_heap = 8 * 1024 * 1024;
unsigned primary_flags = 0;
unsigned device_flags = 0;
struct Event {
    bool recorded = false;
    long long cycle = 0;
};
std::unordered_map<CUevent, Event> events;
long long simulated_cycles = 0;
cudaError_t last_error = cudaSuccess;

cudaError_t remember(cudaError_t error) {
    if (error != cudaSuccess) last_error = error;
    return error;
}

bool known_stream(CUstream stream) {
    return !stream || streams.count(stream);
}

CUresult fail(const std::exception&) {
    return CUDA_ERROR_INVALID_VALUE;
}

void require_range(CUdeviceptr device, std::size_t bytes) {
    for (const auto& item : allocations) {
        if (device >= item.first && device + bytes >= device && device + bytes <= item.first + item.second)
            return;
    }
    throw std::runtime_error("CUDA driver access is outside allocated device memory");
}

std::vector<Param> read_params(const std::string& path, const std::string& entry) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open PTX module");
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    auto start = text.find(".entry " + entry);
    if (start == std::string::npos) throw std::runtime_error("PTX entry not found");
    auto open = text.find('(', start);
    auto close = text.find(')', open);
    if (open == std::string::npos || close == std::string::npos) return {};
    std::string signature = text.substr(open + 1, close - open - 1);
    std::vector<Param> params;
    std::size_t pos = 0;
    while ((pos = signature.find(".param", pos)) != std::string::npos) {
        pos += 6;
        auto skip = [&] {
            while (pos < signature.size() && (signature[pos] == ' ' || signature[pos] == '\t' ||
                                               signature[pos] == '\r' || signature[pos] == '\n'))
                ++pos;
        };
        skip();
        if (signature.compare(pos, 6, ".align") == 0) {
            pos += 6;
            skip();
            while (pos < signature.size() && signature[pos] >= '0' && signature[pos] <= '9') ++pos;
            skip();
        }
        if (pos >= signature.size() || signature[pos] != '.') break;
        auto type_end = signature.find_first_of(" \t\r\n", pos);
        if (type_end == std::string::npos) break;
        std::string type = signature.substr(pos, type_end - pos);
        pos = type_end;
        skip();
        auto name_end = signature.find_first_of(" \t\r\n,[]", pos);
        if (name_end == pos) break;
        if (name_end == std::string::npos) name_end = signature.size();
        Param param;
        param.name = signature.substr(pos, name_end - pos);
        unsigned count = 1;
        pos = name_end;
        skip();
        if (pos < signature.size() && signature[pos] == '[') {
            auto close = signature.find(']', pos);
            if (close == std::string::npos) break;
            count = static_cast<unsigned>(std::stoul(signature.substr(pos + 1, close - pos - 1)));
            pos = close + 1;
        }
        unsigned elem = type == ".u64" || type == ".b64" || type == ".s64" || type == ".f64" ? 8u :
                        type == ".u16" || type == ".s16" || type == ".b16" || type == ".f16" ? 2u :
                        type == ".u8" || type == ".s8" || type == ".b8" ? 1u : 4u;
        param.bytes = elem * count;
        params.push_back(param);
    }
    return params;
}

std::string read_text(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open PTX module");
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

std::string entry_body(const std::string& text, const std::string& entry) {
    auto start = text.find(".entry " + entry);
    if (start == std::string::npos) start = text.find(".func " + entry);
    if (start == std::string::npos) throw std::runtime_error("PTX entry not found");
    auto open = text.find('{', start);
    if (open == std::string::npos) throw std::runtime_error("PTX entry not found");
    int depth = 0;
    for (std::size_t i = open; i < text.size(); ++i) {
        if (text[i] == '{') ++depth;
        else if (text[i] == '}') {
            --depth;
            if (depth == 0) return text.substr(open, i - open + 1);
        }
    }
    throw std::runtime_error("PTX entry not found");
}

int declared_registers(const std::string& body) {
    int total = 0;
    std::size_t pos = 0;
    while ((pos = body.find(".reg", pos)) != std::string::npos) {
        auto semi = body.find(';', pos);
        if (semi == std::string::npos) break;
        std::string decl = body.substr(pos, semi - pos);
        auto open = decl.find('<');
        auto close = decl.find('>', open);
        total += open != std::string::npos && close != std::string::npos
                     ? std::stoi(decl.substr(open + 1, close - open - 1))
                     : 1;
        pos = semi + 1;
    }
    return total;
}

std::size_t declared_space_bytes(const std::string& text, const char* space) {
    std::size_t total = 0;
    std::size_t pos = 0;
    const std::string token = std::string(".") + space;
    while ((pos = text.find(token, pos)) != std::string::npos) {
        auto semi = text.find(';', pos);
        if (semi == std::string::npos) break;
        std::string decl = text.substr(pos, semi - pos);
        auto open = decl.find('[');
        auto close = decl.find(']', open);
        std::size_t count = 1;
        if (open != std::string::npos && close != std::string::npos && close > open + 1)
            count = static_cast<std::size_t>(std::stoull(decl.substr(open + 1, close - open - 1)));
        else if (open != std::string::npos && close == open + 1)
            count = 0;
        std::size_t width = 1;
        if (decl.find(".b16") != std::string::npos || decl.find(".u16") != std::string::npos ||
            decl.find(".s16") != std::string::npos || decl.find(".f16") != std::string::npos)
            width = 2;
        else if (decl.find(".b64") != std::string::npos || decl.find(".u64") != std::string::npos ||
                 decl.find(".s64") != std::string::npos || decl.find(".f64") != std::string::npos)
            width = 8;
        else if (decl.find(".b32") != std::string::npos || decl.find(".u32") != std::string::npos ||
                 decl.find(".s32") != std::string::npos || decl.find(".f32") != std::string::npos)
            width = 4;
        total += count * width;
        pos = semi + 1;
    }
    return total;
}
}

constexpr int kCudaVersion = 11020;

const char* error_name(CUresult error) {
    if (error == CUDA_SUCCESS) return "CUDA_SUCCESS";
    if (error == CUDA_ERROR_INVALID_VALUE) return "CUDA_ERROR_INVALID_VALUE";
    if (error == CUDA_ERROR_NOT_INITIALIZED) return "CUDA_ERROR_NOT_INITIALIZED";
    if (error == CUDA_ERROR_INVALID_HANDLE) return "CUDA_ERROR_INVALID_HANDLE";
    if (error == CUDA_ERROR_NOT_FOUND) return "CUDA_ERROR_NOT_FOUND";
    if (error == 600) return "CUDA_ERROR_NOT_READY";
    return "CUDA_ERROR_UNKNOWN";
}

const char* error_text(CUresult error) {
    if (error == CUDA_SUCCESS) return "no error";
    if (error == CUDA_ERROR_INVALID_VALUE) return "invalid argument";
    if (error == CUDA_ERROR_NOT_INITIALIZED) return "initialization error";
    if (error == CUDA_ERROR_INVALID_HANDLE) return "invalid resource handle";
    if (error == CUDA_ERROR_NOT_FOUND) return "named symbol not found";
    if (error == 600) return "device not ready";
    return "unknown error";
}

CUresult cuGetErrorName(CUresult error, const char** text) {
    if (!text) return CUDA_ERROR_INVALID_VALUE;
    *text = error_name(error);
    return CUDA_SUCCESS;
}

CUresult cuGetErrorString(CUresult error, const char** text) {
    if (!text) return CUDA_ERROR_INVALID_VALUE;
    *text = error_text(error);
    return CUDA_SUCCESS;
}

CUresult cuDriverGetVersion(int* version) {
    if (!version) return CUDA_ERROR_INVALID_VALUE;
    *version = kCudaVersion;
    return CUDA_SUCCESS;
}

CUresult cuInit(unsigned) {
    initialized = true;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int* count) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    *count = 1;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice* device, int ordinal) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!device || ordinal != 0) return CUDA_ERROR_INVALID_VALUE;
    *device = 0;
    return CUDA_SUCCESS;
}

constexpr std::size_t kDeviceMemory = 1ull << 30;
constexpr int kWarpSize = 32;
constexpr int kMaxThreadsPerBlock = 1024;
constexpr int kClockRateKHz = 1000000;
constexpr int kSharedMemPerBlock = 48 * 1024;
constexpr char kDeviceName[] = "tf-gpgpu-sim";

SimConfig device_config() {
    const char* path = std::getenv("GPUSIM_CONFIG");
    if (!path || !path[0]) return {};
    return load_config(path);
}

CUresult cuDeviceGetName(char* name, int length, CUdevice device) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!name || length <= 0 || device != 0) return CUDA_ERROR_INVALID_VALUE;
    int i = 0;
    for (; i + 1 < length && kDeviceName[i]; ++i) name[i] = kDeviceName[i];
    name[i] = '\0';
    return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem(std::size_t* bytes, CUdevice device) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!bytes || device != 0) return CUDA_ERROR_INVALID_VALUE;
    *bytes = kDeviceMemory;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int* value, int attribute, CUdevice device) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!value || device != 0) return CUDA_ERROR_INVALID_VALUE;
    if (attribute == 1) *value = kMaxThreadsPerBlock;
    else if (attribute == 10) *value = kWarpSize;
    else if (attribute == 13) *value = kClockRateKHz;
    else if (attribute == 16) {
        try {
            *value = device_config().sms;
        } catch (const std::exception&) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    else return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUresult cuCtxCreate(CUcontext* context, unsigned flags, CUdevice device) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!context || device != 0) return CUDA_ERROR_INVALID_VALUE;
    context_created = true;
    current_context = reinterpret_cast<CUcontext>(1);
    context_flags = flags;
    *context = current_context;
    return CUDA_SUCCESS;
}

CUresult cuCtxDestroy(CUcontext context) {
    if (!context || context != current_context) return CUDA_ERROR_INVALID_VALUE;
    current_context = nullptr;
    context_created = false;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext* context) {
    if (!context) return CUDA_ERROR_INVALID_VALUE;
    *context = current_context;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCurrent(CUcontext context) {
    if (context && context != reinterpret_cast<CUcontext>(1)) return CUDA_ERROR_INVALID_VALUE;
    current_context = context;
    context_created = context != nullptr;
    return CUDA_SUCCESS;
}

CUresult cuCtxPushCurrent(CUcontext context) {
    if (!context) return CUDA_ERROR_INVALID_VALUE;
    context_stack.push_back(current_context);
    return cuCtxSetCurrent(context);
}

CUresult cuCtxPopCurrent(CUcontext* context) {
    if (context_stack.empty()) return CUDA_ERROR_INVALID_VALUE;
    if (context) *context = current_context;
    CUcontext previous = context_stack.back();
    context_stack.pop_back();
    return cuCtxSetCurrent(previous);
}

CUresult cuCtxGetFlags(unsigned* flags) {
    if (!current_context) return CUDA_ERROR_NOT_INITIALIZED;
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    *flags = context_flags;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetApiVersion(CUcontext context, unsigned* version) {
    if (!context || context != reinterpret_cast<CUcontext>(1) || !version) return CUDA_ERROR_INVALID_VALUE;
    *version = static_cast<unsigned>(kCudaVersion);
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCacheConfig(int config) {
    if (!current_context) return CUDA_ERROR_NOT_INITIALIZED;
    if (config < 0 || config > 3) return CUDA_ERROR_INVALID_VALUE;
    cache_config = config;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCacheConfig(int* config) {
    if (!current_context) return CUDA_ERROR_NOT_INITIALIZED;
    if (!config) return CUDA_ERROR_INVALID_VALUE;
    *config = cache_config;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetSharedMemConfig(int config) {
    if (!current_context) return CUDA_ERROR_NOT_INITIALIZED;
    if (config < 0 || config > 2) return CUDA_ERROR_INVALID_VALUE;
    shared_config = config;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetSharedMemConfig(int* config) {
    if (!current_context) return CUDA_ERROR_NOT_INITIALIZED;
    if (!config) return CUDA_ERROR_INVALID_VALUE;
    *config = shared_config;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetLimit(int limit, std::size_t value) {
    if (!current_context) return CUDA_ERROR_NOT_INITIALIZED;
    if (limit == 0) limit_stack = value;
    else if (limit == 1) limit_printf = value;
    else if (limit == 2) limit_heap = value;
    else return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetLimit(std::size_t* value, int limit) {
    if (!current_context) return CUDA_ERROR_NOT_INITIALIZED;
    if (!value) return CUDA_ERROR_INVALID_VALUE;
    if (limit == 0) *value = limit_stack;
    else if (limit == 1) *value = limit_printf;
    else if (limit == 2) *value = limit_heap;
    else return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetStreamPriorityRange(int* least, int* greatest) {
    if (!current_context) return CUDA_ERROR_NOT_INITIALIZED;
    if (least) *least = 0;
    if (greatest) *greatest = 0;
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxSetFlags(CUdevice device, unsigned flags) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (device != 0) return CUDA_ERROR_INVALID_VALUE;
    primary_flags = flags;
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxGetState(CUdevice device, unsigned* flags, int* active) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (device != 0 || !flags || !active) return CUDA_ERROR_INVALID_VALUE;
    *flags = primary_flags;
    *active = primary_refs > 0 ? 1 : 0;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetByPCIBusId(CUdevice* device, const char* pci_bus_id) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!device || !pci_bus_id) return CUDA_ERROR_INVALID_VALUE;
    if (std::string(pci_bus_id) != "0000:00:00.0" && std::string(pci_bus_id) != "0000:00:00")
        return CUDA_ERROR_INVALID_VALUE;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuMemHostGetFlags(unsigned* flags, void* host) {
    if (!flags || !host || !host_allocations.count(host)) return CUDA_ERROR_INVALID_VALUE;
    *flags = 0;
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRetain(CUcontext* context, CUdevice device) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!context || device != 0) return CUDA_ERROR_INVALID_VALUE;
    if (!context_created) {
        CUcontext created = nullptr;
        if (cuCtxCreate(&created, 0, device) != CUDA_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
    }
    ++primary_refs;
    *context = reinterpret_cast<CUcontext>(1);
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxRelease(CUdevice device) {
    if (device != 0 || primary_refs <= 0) return CUDA_ERROR_INVALID_VALUE;
    --primary_refs;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetDevice(CUdevice* device) {
    if (!current_context) return CUDA_ERROR_NOT_INITIALIZED;
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuDeviceComputeCapability(int* major, int* minor, CUdevice device) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!major || !minor || device != 0) return CUDA_ERROR_INVALID_VALUE;
    *major = 7;
    *minor = 0;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetPCIBusId(char* pci_bus_id, int length, CUdevice device) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!pci_bus_id || length <= 0 || device != 0) return CUDA_ERROR_INVALID_VALUE;
    const char* id = "0000:00:00.0";
    int i = 0;
    for (; i + 1 < length && id[i]; ++i) pci_bus_id[i] = id[i];
    pci_bus_id[i] = 0;
    return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize() {
    return context_created ? CUDA_SUCCESS : CUDA_ERROR_NOT_INITIALIZED;
}

std::size_t allocated_bytes() {
    std::size_t used = 0;
    for (const auto& item : allocations) used += item.second;
    return used;
}

CUresult cuMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!free_bytes || !total_bytes) return CUDA_ERROR_INVALID_VALUE;
    auto used = allocated_bytes();
    *total_bytes = kDeviceMemory;
    *free_bytes = used < kDeviceMemory ? kDeviceMemory - used : 0;
    return CUDA_SUCCESS;
}

CUresult cuMemAlloc(CUdeviceptr* device, std::size_t bytes) {
    if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
    if (!device || !bytes) return CUDA_ERROR_INVALID_VALUE;
    if (bytes > kDeviceMemory - allocated_bytes()) return CUDA_ERROR_INVALID_VALUE;
    *device = next_address;
    allocations[*device] = bytes;
    next_address += (bytes + 255) & ~CUdeviceptr(255);
    return CUDA_SUCCESS;
}

CUresult cuMemAllocPitch(CUdeviceptr* device, std::size_t* pitch, std::size_t width, std::size_t height, unsigned element_size) {
    if (!device || !pitch || !width || !height) return CUDA_ERROR_INVALID_VALUE;
    if (element_size != 4 && element_size != 8 && element_size != 16) return CUDA_ERROR_INVALID_VALUE;
    std::size_t aligned = (width + 255) & ~std::size_t(255);
    if (aligned < width) return CUDA_ERROR_INVALID_VALUE;
    if (height > (~std::size_t(0)) / aligned) return CUDA_ERROR_INVALID_VALUE;
    CUresult allocated = cuMemAlloc(device, aligned * height);
    if (allocated != CUDA_SUCCESS) return allocated;
    *pitch = aligned;
    return CUDA_SUCCESS;
}

CUresult cuMemGetAddressRange(CUdeviceptr* base, std::size_t* bytes, CUdeviceptr pointer) {
    if (!base || !bytes) return CUDA_ERROR_INVALID_VALUE;
    for (const auto& item : allocations) {
        if (pointer >= item.first && pointer < item.first + item.second) {
            *base = item.first;
            *bytes = item.second;
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemAllocManaged(CUdeviceptr* device, std::size_t bytes, unsigned flags) {
    if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
    if (!device || !bytes || (flags != 0 && flags != 1)) return CUDA_ERROR_INVALID_VALUE;
    void* host = std::malloc(bytes);
    if (!host) return CUDA_ERROR_INVALID_VALUE;
    if (cuMemAlloc(device, bytes) != CUDA_SUCCESS) {
        std::free(host);
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memset(host, 0, bytes);
    for (std::size_t i = 0; i < bytes; ++i) memory.global[*device + i] = 0;
    managed_by_host[host] = Managed{host, *device, bytes};
    managed_by_device[*device] = host;
    return CUDA_SUCCESS;
}

CUresult cuMemFree(CUdeviceptr device) {
    auto managed = managed_by_device.find(device);
    if (managed != managed_by_device.end()) {
        auto record = managed_by_host.find(managed->second);
        if (record != managed_by_host.end()) {
            std::free(record->second.host);
            managed_by_host.erase(record);
        }
        managed_by_device.erase(managed);
    }
    auto found = allocations.find(device);
    if (found == allocations.end()) return CUDA_ERROR_INVALID_VALUE;
    for (std::size_t i = 0; i < found->second; ++i) memory.global.erase(device + i);
    allocations.erase(found);
    return CUDA_SUCCESS;
}

CUresult cuPointerGetAttribute(void* data, int attribute, CUdeviceptr pointer) {
    if (!data) return CUDA_ERROR_INVALID_VALUE;
    auto managed = managed_by_device.find(pointer);
    bool device_pointer = allocations.count(pointer) != 0;
    void* host = managed == managed_by_device.end() ? nullptr : managed->second;
    if (!device_pointer && !host) {
        for (const auto& candidate : host_allocations) {
            if (candidate.first == reinterpret_cast<void*>(static_cast<std::uintptr_t>(pointer))) host = candidate.first;
        }
    }
    if (!device_pointer && !host) return CUDA_ERROR_INVALID_VALUE;
    if (attribute == 2) {
        *static_cast<unsigned*>(data) = managed != managed_by_device.end() ? 2u : device_pointer ? 2u : 1u;
    } else if (attribute == 3) {
        *static_cast<CUdeviceptr*>(data) = device_pointer ? pointer : 0;
    } else if (attribute == 4) {
        *static_cast<void**>(data) = host;
    } else if (attribute == 9) {
        *static_cast<int*>(data) = 0;
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemAllocHost(void** host, std::size_t bytes) {
    if (!initialized) return CUDA_ERROR_NOT_INITIALIZED;
    if (!host || !bytes) return CUDA_ERROR_INVALID_VALUE;
    void* pointer = std::malloc(bytes);
    if (!pointer) return CUDA_ERROR_INVALID_VALUE;
    host_allocations[pointer] = HostAlloc{bytes, 0, false};
    *host = pointer;
    return CUDA_SUCCESS;
}

void map_host(void* host, std::size_t bytes) {
    CUdeviceptr address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(host));
    allocations[address] = bytes;
    mapped_host[address] = host;
    auto* source = static_cast<const std::uint8_t*>(host);
    for (std::size_t i = 0; i < bytes; ++i) memory.global[address + i] = source[i];
}

void unmap_host(void* host) {
    CUdeviceptr address = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(host));
    auto found = mapped_host.find(address);
    if (found == mapped_host.end()) return;
    auto alloc = host_allocations.find(host);
    std::size_t bytes = alloc == host_allocations.end() ? 0 : alloc->second.bytes;
    for (std::size_t i = 0; i < bytes; ++i) memory.global.erase(address + i);
    allocations.erase(address);
    mapped_host.erase(found);
}

void sync_mapped_to_device() {
    for (const auto& item : mapped_host) {
        auto alloc = host_allocations.find(item.second);
        if (alloc == host_allocations.end()) continue;
        auto* source = static_cast<const std::uint8_t*>(item.second);
        for (std::size_t i = 0; i < alloc->second.bytes; ++i) memory.global[item.first + i] = source[i];
    }
}

void sync_mapped_from_device() {
    for (const auto& item : mapped_host) {
        auto alloc = host_allocations.find(item.second);
        if (alloc == host_allocations.end()) continue;
        auto* dest = static_cast<std::uint8_t*>(item.second);
        for (std::size_t i = 0; i < alloc->second.bytes; ++i) {
            auto found = memory.global.find(item.first + i);
            dest[i] = found == memory.global.end() ? 0 : found->second;
        }
    }
}

CUresult cuMemHostAlloc(void** host, std::size_t bytes, unsigned flags) {
    if (flags != 0 && flags != 1 && flags != 2 && flags != 4) return CUDA_ERROR_INVALID_VALUE;
    CUresult allocated = cuMemAllocHost(host, bytes);
    if (allocated != CUDA_SUCCESS) return allocated;
    host_allocations[*host].flags = flags;
    if (flags & 2) {
        host_allocations[*host].mapped = true;
        map_host(*host, bytes);
    }
    return CUDA_SUCCESS;
}

CUresult cuMemHostGetDevicePointer(CUdeviceptr* device, void* host, unsigned flags) {
    if (!device || !host || flags != 0) return CUDA_ERROR_INVALID_VALUE;
    if (!host_allocations.count(host)) return CUDA_ERROR_INVALID_VALUE;
    *device = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(host));
    return CUDA_SUCCESS;
}

CUresult cuMemFreeHost(void* host) {
    if (!host) return CUDA_SUCCESS;
    if (registered_host.count(host)) return CUDA_ERROR_INVALID_VALUE;
    auto found = host_allocations.find(host);
    if (found->second.mapped) unmap_host(host);
    host_allocations.erase(found);
    std::free(host);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoD(CUdeviceptr device, const void* host, std::size_t bytes) {
    try {
        if (!host) return CUDA_ERROR_INVALID_VALUE;
        require_range(device, bytes);
        auto* source = static_cast<const std::uint8_t*>(host);
        for (std::size_t i = 0; i < bytes; ++i) memory.global[device + i] = source[i];
        auto mapped = mapped_host.find(device);
        if (mapped != mapped_host.end()) {
            auto* dest = static_cast<std::uint8_t*>(mapped->second);
            for (std::size_t i = 0; i < bytes; ++i) dest[i] = source[i];
        }
        return CUDA_SUCCESS;
    } catch (const std::exception& error) {
        return fail(error);
    }
}

const Managed* managed_span(const void* pointer, std::size_t bytes, bool& host_side) {
    auto address = reinterpret_cast<std::uintptr_t>(pointer);
    for (const auto& item : managed_by_host) {
        auto host = reinterpret_cast<std::uintptr_t>(item.second.host);
        if (address >= host && address + bytes >= address && address + bytes <= host + item.second.bytes) {
            host_side = true;
            return &item.second;
        }
        if (address >= item.second.device && address + bytes >= address &&
            address + bytes <= item.second.device + item.second.bytes) {
            host_side = false;
            return &item.second;
        }
    }
    return nullptr;
}

void copy_managed_to_device(const Managed& item, std::size_t offset, std::size_t bytes) {
    auto* source = static_cast<const std::uint8_t*>(item.host) + offset;
    for (std::size_t i = 0; i < bytes; ++i) memory.global[item.device + offset + i] = source[i];
}

void copy_managed_to_host(const Managed& item, std::size_t offset, std::size_t bytes) {
    auto* dest = static_cast<std::uint8_t*>(item.host) + offset;
    for (std::size_t i = 0; i < bytes; ++i) {
        auto found = memory.global.find(item.device + offset + i);
        dest[i] = found == memory.global.end() ? 0 : found->second;
    }
}

CUresult cuMemPrefetchAsync(CUdeviceptr device, std::size_t bytes, CUdevice destination, CUstream stream) {
    if (!known_stream(stream) || !bytes) return CUDA_ERROR_INVALID_VALUE;
    bool host_side = false;
    const Managed* item = managed_span(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(device)), bytes, host_side);
    if (!item) return CUDA_ERROR_INVALID_VALUE;
    std::size_t offset = host_side
        ? static_cast<std::size_t>(device - static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(item->host)))
        : static_cast<std::size_t>(device - item->device);
    if (destination == 0) copy_managed_to_device(*item, offset, bytes);
    else if (destination == -1) copy_managed_to_host(*item, offset, bytes);
    else return CUDA_ERROR_INVALID_VALUE;
    managed_by_host[item->host].last_prefetch = destination;
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoD(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes) {
    try {
        if (!bytes) return CUDA_ERROR_INVALID_VALUE;
        require_range(dst, bytes);
        require_range(src, bytes);
        std::vector<std::uint8_t> copy(bytes);
        for (std::size_t i = 0; i < bytes; ++i) {
            auto found = memory.global.find(src + i);
            if (found == memory.global.end()) throw std::runtime_error("CUDA copy from uninitialized device memory");
            copy[i] = found->second;
        }
        for (std::size_t i = 0; i < bytes; ++i) memory.global[dst + i] = copy[i];
        return CUDA_SUCCESS;
    } catch (const std::exception& error) {
        return fail(error);
    }
}

CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes) {
    return cuMemcpyDtoD(dst, src, bytes);
}

CUresult cuMemcpyDtoDAsync(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpyDtoD(dst, src, bytes);
}

CUresult cuMemcpyDtoH(void* host, CUdeviceptr device, std::size_t bytes) {
    try {
        if (!host) return CUDA_ERROR_INVALID_VALUE;
        require_range(device, bytes);
        for (const auto& mapped : mapped_host) {
            auto alloc = host_allocations.find(mapped.second);
            if (alloc == host_allocations.end() || device < mapped.first ||
                device + bytes > mapped.first + alloc->second.bytes)
                continue;
            auto* source = static_cast<const std::uint8_t*>(mapped.second) + (device - mapped.first);
            auto* dest = static_cast<std::uint8_t*>(host);
            for (std::size_t i = 0; i < bytes; ++i) {
                dest[i] = source[i];
                memory.global[device + i] = source[i];
            }
            return CUDA_SUCCESS;
        }
        auto* dest = static_cast<std::uint8_t*>(host);
        for (std::size_t i = 0; i < bytes; ++i) {
            auto found = memory.global.find(device + i);
            if (found == memory.global.end()) throw std::runtime_error("CUDA copy from uninitialized device memory");
            dest[i] = found->second;
        }
        return CUDA_SUCCESS;
    } catch (const std::exception& error) {
        return fail(error);
    }
}

CUresult cuMemsetD8(CUdeviceptr device, unsigned char value, std::size_t bytes) {
    try {
        if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
        require_range(device, bytes);
        for (std::size_t i = 0; i < bytes; ++i) memory.global[device + i] = value;
        return CUDA_SUCCESS;
    } catch (const std::exception& error) {
        return fail(error);
    }
}

CUresult cuMemsetD16(CUdeviceptr device, unsigned short value, std::size_t count) {
    try {
        if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
        require_range(device, count * 2);
        for (std::size_t i = 0; i < count; ++i) {
            memory.global[device + i * 2] = static_cast<std::uint8_t>(value);
            memory.global[device + i * 2 + 1] = static_cast<std::uint8_t>(value >> 8);
        }
        return CUDA_SUCCESS;
    } catch (const std::exception& error) {
        return fail(error);
    }
}

CUresult cuMemsetD16Async(CUdeviceptr device, unsigned short value, std::size_t count, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemsetD16(device, value, count);
}

CUresult cuMemsetD8Async(CUdeviceptr device, unsigned char value, std::size_t bytes, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemsetD8(device, value, bytes);
}

CUresult cuMemsetD32Async(CUdeviceptr device, unsigned value, std::size_t count, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemsetD32(device, value, count);
}

CUresult cuMemsetD2D8(CUdeviceptr device, std::size_t pitch, unsigned char value, std::size_t width, std::size_t height) {
    if (!width || !height || pitch < width) return CUDA_ERROR_INVALID_VALUE;
    for (std::size_t row = 0; row < height; ++row) {
        CUresult filled = cuMemsetD8(device + row * pitch, value, width);
        if (filled != CUDA_SUCCESS) return filled;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemsetD32(CUdeviceptr device, unsigned value, std::size_t count) {
    try {
        if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
        require_range(device, count * 4);
        for (std::size_t i = 0; i < count; ++i) {
            memory.global[device + i * 4] = static_cast<std::uint8_t>(value);
            memory.global[device + i * 4 + 1] = static_cast<std::uint8_t>(value >> 8);
            memory.global[device + i * 4 + 2] = static_cast<std::uint8_t>(value >> 16);
            memory.global[device + i * 4 + 3] = static_cast<std::uint8_t>(value >> 24);
        }
        return CUDA_SUCCESS;
    } catch (const std::exception& error) {
        return fail(error);
    }
}

CUresult cuMemsetD2D32(CUdeviceptr device, std::size_t pitch, unsigned value, std::size_t width, std::size_t height) {
    if (!width || !height || pitch < width * 4 || pitch % 4) return CUDA_ERROR_INVALID_VALUE;
    for (std::size_t row = 0; row < height; ++row) {
        CUresult filled = cuMemsetD32(device + row * pitch, value, width);
        if (filled != CUDA_SUCCESS) return filled;
    }
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxReset(CUdevice device) {
    if (device != 0) return CUDA_ERROR_INVALID_VALUE;
    return cudaDeviceReset() == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuModuleLoad(CUmodule* module, const char* path) {
    if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
    if (!module || !path) return CUDA_ERROR_INVALID_VALUE;
    std::ifstream file(path);
    if (!file) return CUDA_ERROR_NOT_FOUND;
    try {
        Module loaded;
        loaded.path = path;
        for (const auto& decl : ptx_module_globals(path)) {
            if (decl.bytes > kDeviceMemory - allocated_bytes()) return CUDA_ERROR_INVALID_VALUE;
            next_address = (next_address + decl.align - 1) / decl.align * decl.align;
            GlobalVar var{next_address, decl.bytes};
            allocations[var.address] = var.bytes;
            next_address += (decl.bytes + 255) & ~CUdeviceptr(255);
            for (std::size_t i = 0; i < decl.bytes; ++i) memory.global[var.address + i] = 0;
            for (std::size_t i = 0; i < decl.init.size(); ++i) {
                auto value = decl.init[i];
                for (unsigned byte = 0; byte < decl.width; ++byte)
                    memory.global[var.address + i * decl.width + byte] = static_cast<std::uint8_t>(value >> (8 * byte));
            }
            loaded.globals[decl.name] = var;
        }
        auto handle = reinterpret_cast<CUmodule>(next_handle++);
        modules[handle] = std::move(loaded);
        *module = handle;
        return CUDA_SUCCESS;
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
}

std::uint16_t read_u16(const unsigned char* data) {
    return static_cast<std::uint16_t>(data[0] | (data[1] << 8));
}

std::uint32_t read_u32(const unsigned char* data) {
    return static_cast<std::uint32_t>(data[0] | (data[1] << 8) | (data[2] << 16) | (data[3] << 24));
}

std::uint64_t read_u64(const unsigned char* data) {
    return static_cast<std::uint64_t>(read_u32(data)) | (static_cast<std::uint64_t>(read_u32(data + 4)) << 32);
}

bool lz4_block_decompress(const unsigned char* src, std::size_t src_bytes, std::string& dst, std::size_t dst_bytes) {
    dst.assign(dst_bytes, '\0');
    std::size_t in = 0;
    std::size_t out = 0;
    auto extend = [&](std::size_t& length) {
        if (length != 15) return true;
        unsigned extra = 0;
        do {
            if (in == src_bytes) return false;
            extra = src[in++];
            if (extra > dst_bytes - length) return false;
            length += extra;
        } while (extra == 255);
        return true;
    };
    while (in < src_bytes) {
        unsigned token = src[in++];
        std::size_t length = token >> 4;
        if (!extend(length) || length > src_bytes - in || length > dst_bytes - out) return false;
        if (length) std::memcpy(dst.data() + out, src + in, length);
        in += length;
        out += length;
        if (in == src_bytes) break;
        if (src_bytes - in < 2) return false;
        std::size_t distance = read_u16(src + in);
        in += 2;
        if (!distance || distance > out) return false;
        length = token & 15u;
        if (!extend(length)) return false;
        length += 4;
        if (length > dst_bytes - out) return false;
        for (std::size_t i = 0; i < length; ++i) dst[out + i] = dst[out + i - distance];
        out += length;
    }
    if (out != dst_bytes) return false;
    while (!dst.empty() && dst.back() == '\0') dst.pop_back();
    return true;
}

const void* fatbin_blob(const void* image) {
    const auto* data = static_cast<const unsigned char*>(image);
    if (!data || read_u32(data) != 0x466243B1u) return image;
    const void* blob = nullptr;
    std::memcpy(&blob, data + 8, sizeof(blob));
    return blob;
}

bool fatbin_ptx_one(const unsigned char* data, std::string& ptx, std::size_t& consumed) {
    consumed = 0;
    if (!data || read_u32(data) != 0xBA55ED50u) return false;
    std::uint16_t header = read_u16(data + 6);
    std::uint64_t size = read_u64(data + 8);
    if (header < 16) return false;
    consumed = header + static_cast<std::size_t>(size);
    std::size_t pos = header;
    std::size_t end = consumed;
    while (pos + 64 <= end) {
        std::uint16_t kind = read_u16(data + pos);
        std::uint32_t entry_header = read_u32(data + pos + 4);
        std::uint64_t payload = read_u64(data + pos + 8);
        std::uint32_t compressed = read_u32(data + pos + 16);
        std::uint64_t flags = read_u64(data + pos + 40);
        std::uint64_t unpacked = read_u64(data + pos + 56);
        if (entry_header < 64 || pos + entry_header + payload > end) return false;
        if (kind == 1) {
            const unsigned char* body = data + pos + entry_header;
            if (flags & 0x8000u) {
                if (!compressed || !unpacked) return false;
                ptx.assign(static_cast<std::size_t>(unpacked), '\0');
                std::size_t wrote = ZSTD_decompress(ptx.data(), ptx.size(), body, compressed);
                if (ZSTD_isError(wrote)) return false;
                ptx.resize(wrote);
            } else if (flags & (0x2000u | 0x4000u)) {
                if (!compressed || !unpacked) return false;
                if (!lz4_block_decompress(body, compressed, ptx, static_cast<std::size_t>(unpacked))) return false;
            } else if (flags & 0x1000u) {
                if (!compressed || !unpacked) return false;
                ptx.assign(static_cast<std::size_t>(unpacked), '\0');
                uLongf wrote = static_cast<uLongf>(unpacked);
                if (uncompress(reinterpret_cast<Bytef*>(ptx.data()), &wrote, body, compressed) != Z_OK) return false;
                ptx.resize(wrote);
                while (!ptx.empty() && ptx.back() == '\0') ptx.pop_back();
            } else {
                ptx.assign(reinterpret_cast<const char*>(body), static_cast<std::size_t>(payload));
                while (!ptx.empty() && ptx.back() == '\0') ptx.pop_back();
            }
            return ptx.find(".version") != std::string::npos;
        }
        pos += entry_header + static_cast<std::size_t>(payload);
    }
    return false;
}

bool fatbin_ptx(const void* image, std::string& ptx) {
    image = fatbin_blob(image);
    const auto* data = static_cast<const unsigned char*>(image);
    while (data && read_u32(data) == 0xBA55ED50u) {
        std::size_t consumed = 0;
        if (fatbin_ptx_one(data, ptx, consumed)) return true;
        if (!consumed) return false;
        data += consumed;
    }
    return false;
}

CUresult cuModuleLoadData(CUmodule* module, const void* image) {
    if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    std::string extracted;
    const char* text = static_cast<const char*>(image);
    if (fatbin_ptx(image, extracted)) text = extracted.c_str();
    else if (std::string(text).find(".version") == std::string::npos) return CUDA_ERROR_INVALID_VALUE;
    auto path = std::filesystem::temp_directory_path() /
                ("tf-gpgpu-sim-" + std::to_string(next_handle) + ".ptx");
    {
        std::ofstream file(path, std::ios::binary);
        if (!file) return CUDA_ERROR_INVALID_VALUE;
        file << text;
    }
    CUresult loaded = cuModuleLoad(module, path.string().c_str());
    if (loaded != CUDA_SUCCESS) {
        std::error_code error;
        std::filesystem::remove(path, error);
        return loaded;
    }
    modules[*module].path = path.string();
    modules[*module].owned_path = path.string();
    return CUDA_SUCCESS;
}

CUresult cuModuleLoadDataEx(CUmodule* module, const void* image, unsigned, void*, void**) {
    return cuModuleLoadData(module, image);
}

CUresult cuModuleLoadFatBinary(CUmodule* module, const void* fatbin) {
    std::string ptx;
    if (!fatbin_ptx(fatbin, ptx)) return CUDA_ERROR_INVALID_VALUE;
    return cuModuleLoadData(module, ptx.c_str());
}

CUresult cuModuleGetGlobal(CUdeviceptr* device, std::size_t* bytes, CUmodule module, const char* name) {
    auto found = modules.find(module);
    if (found == modules.end() || !name || (!device && !bytes)) return CUDA_ERROR_INVALID_VALUE;
    auto symbol = found->second.globals.find(name);
    if (symbol == found->second.globals.end()) return CUDA_ERROR_NOT_FOUND;
    if (device) *device = symbol->second.address;
    if (bytes) *bytes = symbol->second.bytes;
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction* function, CUmodule module, const char* name) {
    try {
        auto found = modules.find(module);
        if (found == modules.end() || !function || !name) return CUDA_ERROR_INVALID_HANDLE;
        Function loaded;
        loaded.module = &found->second;
        loaded.name = name;
        loaded.params = read_params(found->second.path, name);
        auto handle = reinterpret_cast<CUfunction>(next_handle++);
        functions[handle] = std::move(loaded);
        *function = handle;
        return CUDA_SUCCESS;
    } catch (const std::exception&) {
        return CUDA_ERROR_NOT_FOUND;
    }
}

CUresult cuFuncGetAttribute(int* value, CUfunction_attribute attribute, CUfunction function) {
    try {
        auto found = functions.find(function);
        if (!value || found == functions.end() || !found->second.module) return CUDA_ERROR_INVALID_HANDLE;
        const std::string text = read_text(found->second.module->path);
        if (attribute == CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK) *value = kMaxThreadsPerBlock;
        else if (attribute == CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
            *value = static_cast<int>(declared_space_bytes(text, "shared"));
        else if (attribute == CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES)
            *value = static_cast<int>(declared_space_bytes(text, "const"));
        else if (attribute == CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
            *value = static_cast<int>(declared_space_bytes(text, "local"));
        else if (attribute == CU_FUNC_ATTRIBUTE_NUM_REGS)
            *value = declared_registers(entry_body(text, found->second.name));
        else return CUDA_ERROR_INVALID_VALUE;
        return CUDA_SUCCESS;
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
}

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int* num_blocks, CUfunction function, int block_size, std::size_t dynamic_smem) {
    if (!num_blocks || block_size <= 0 || block_size > kMaxThreadsPerBlock) return CUDA_ERROR_INVALID_VALUE;
    int shared = 0;
    if (cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function) != CUDA_SUCCESS)
        return CUDA_ERROR_INVALID_HANDLE;
    if (static_cast<std::size_t>(shared) + dynamic_smem > static_cast<std::size_t>(kSharedMemPerBlock)) {
        *num_blocks = 0;
        return CUDA_SUCCESS;
    }
    try {
        *num_blocks = device_config().ctas_per_sm;
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

struct RegisteredVar {
    std::string path;
    std::string name;
    std::size_t bytes = 0;
    bool constant = false;
    std::vector<std::uint8_t> data;
};
std::unordered_map<const void*, RegisteredVar> variables;

void fill_launch_constants(PtxLaunch& launch, const std::string& path) {
    for (const auto& item : variables) {
        if (!item.second.constant || item.second.path != path) continue;
        launch.constants[item.second.name] = item.second.data;
    }
}

CUresult cuLaunchKernel(CUfunction function,
                        unsigned grid_x, unsigned grid_y, unsigned grid_z,
                        unsigned block_x, unsigned block_y, unsigned block_z,
                        unsigned shared_bytes, CUstream stream, void** params, void**) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    try {
        auto found = functions.find(function);
        if (found == functions.end()) return CUDA_ERROR_INVALID_HANDLE;
        if (!grid_x || !grid_y || !grid_z || !block_x || !block_y || !block_z)
            return CUDA_ERROR_INVALID_VALUE;
        if (!found->second.params.empty() && !params) return CUDA_ERROR_INVALID_VALUE;
        PtxLaunch launch;
        launch.memory = &memory;
        launch.entry = found->second.name;
        for (const auto& symbol : found->second.module->globals)
            launch.globals[symbol.first] = symbol.second.address;
        fill_launch_constants(launch, found->second.module->path);
        launch.set_threads = true;
        launch.set_grid = true;
        launch.set_dynamic_shared = true;
        launch.dynamic_shared = shared_bytes;
        launch.grid[0] = grid_x;
        launch.grid[1] = grid_y;
        launch.grid[2] = grid_z;
        launch.threads[0] = block_x;
        launch.threads[1] = block_y;
        launch.threads[2] = block_z;
        for (std::size_t i = 0; i < found->second.params.size(); ++i) {
            if (!params[i]) return CUDA_ERROR_INVALID_VALUE;
            const auto& param = found->second.params[i];
            const auto* data = static_cast<const std::uint8_t*>(params[i]);
            auto slice = [&](unsigned offset, unsigned width) {
                std::uint64_t value = 0;
                for (unsigned byte = 0; byte < width && offset + byte < param.bytes; ++byte)
                    value |= static_cast<std::uint64_t>(data[offset + byte]) << (8 * byte);
                return value;
            };
            unsigned base_width = param.bytes >= 8 ? 8u : param.bytes;
            launch.params[param.name] = slice(0, base_width);
            for (unsigned offset = 4; offset < param.bytes; offset += 4) {
                unsigned width = (offset % 8 == 0 && offset + 8 <= param.bytes) ? 8u : std::min(4u, param.bytes - offset);
                launch.params[param.name + "+" + std::to_string(offset)] = slice(offset, width);
            }
        }
        for (const auto& item : managed_by_host) {
            auto* source = static_cast<const std::uint8_t*>(item.second.host);
            for (std::size_t i = 0; i < item.second.bytes; ++i)
                memory.global[item.second.device + i] = source[i];
        }
        sync_mapped_to_device();
        refresh_texture();
        refresh_surface();
        auto launch_config = device_config();
        auto warps = run_ptx(found->second.module->path, &launch, &launch_config);
        simulated_cycles += simulate_warps(warps, true, false, device_config());
        memory.global = std::move(launch.memory->global);
        memory.surface = std::move(launch.memory->surface);
        store_surface();
        for (const auto& item : managed_by_host) {
            auto* dest = static_cast<std::uint8_t*>(item.second.host);
            for (std::size_t i = 0; i < item.second.bytes; ++i) {
                auto found_byte = memory.global.find(item.second.device + i);
                dest[i] = found_byte == memory.global.end() ? 0 : found_byte->second;
            }
        }
        sync_mapped_from_device();
        return CUDA_SUCCESS;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return fail(error);
    }
}

CUresult cuModuleUnload(CUmodule module) {
    auto found = modules.find(module);
    if (found == modules.end()) return CUDA_ERROR_INVALID_HANDLE;
    for (const auto& symbol : found->second.globals) {
        for (std::size_t i = 0; i < symbol.second.bytes; ++i) memory.global.erase(symbol.second.address + i);
        allocations.erase(symbol.second.address);
    }
    std::string owned = found->second.owned_path;
    modules.erase(found);
    if (!owned.empty()) {
        std::error_code error;
        std::filesystem::remove(owned, error);
    }
    return CUDA_SUCCESS;
}

CUresult cuStreamCreate(CUstream* stream, unsigned flags) {
    if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
    if (!stream) return CUDA_ERROR_INVALID_VALUE;
    auto handle = reinterpret_cast<CUstream>(next_handle++);
    streams[handle] = StreamInfo{flags, 0};
    *stream = handle;
    return CUDA_SUCCESS;
}

CUresult cuStreamCreateWithPriority(CUstream* stream, unsigned flags, int priority) {
    CUresult created = cuStreamCreate(stream, flags);
    if (created != CUDA_SUCCESS) return created;
    streams[*stream].priority = priority;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetPriority(CUstream stream, int* priority) {
    if (!priority) return CUDA_ERROR_INVALID_VALUE;
    if (!stream) {
        *priority = 0;
        return CUDA_SUCCESS;
    }
    auto found = streams.find(stream);
    if (found == streams.end()) return CUDA_ERROR_INVALID_HANDLE;
    *priority = found->second.priority;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetFlags(CUstream stream, unsigned* flags) {
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    if (!stream) {
        *flags = 0;
        return CUDA_SUCCESS;
    }
    auto found = streams.find(stream);
    if (found == streams.end()) return CUDA_ERROR_INVALID_HANDLE;
    *flags = found->second.flags;
    return CUDA_SUCCESS;
}

CUresult cuStreamDestroy(CUstream stream) {
    if (!stream || !streams.erase(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return CUDA_SUCCESS;
}

CUresult cuStreamSynchronize(CUstream stream) {
    if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return CUDA_SUCCESS;
}

CUresult cuStreamQuery(CUstream stream) {
    if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoDAsync(CUdeviceptr device, const void* host, std::size_t bytes, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpyHtoD(device, host, bytes);
}

CUresult cuMemcpyDtoHAsync(void* host, CUdeviceptr device, std::size_t bytes, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpyDtoH(host, device, bytes);
}

CUresult cuEventCreate(CUevent* event, unsigned) {
    if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
    if (!event) return CUDA_ERROR_INVALID_VALUE;
    auto handle = reinterpret_cast<CUevent>(next_handle++);
    events[handle] = Event{};
    *event = handle;
    return CUDA_SUCCESS;
}

CUresult cuEventRecord(CUevent event, CUstream stream) {
    auto found = events.find(event);
    if (found == events.end() || !known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    found->second.recorded = true;
    found->second.cycle = simulated_cycles;
    return CUDA_SUCCESS;
}

CUresult cuEventSynchronize(CUevent event) {
    auto found = events.find(event);
    if (found == events.end()) return CUDA_ERROR_INVALID_HANDLE;
    if (!found->second.recorded) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUresult cuEventElapsedTime(float* milliseconds, CUevent start, CUevent end) {
    auto first = events.find(start);
    auto second = events.find(end);
    if (!milliseconds || first == events.end() || second == events.end()) return CUDA_ERROR_INVALID_VALUE;
    if (!first->second.recorded || !second->second.recorded) return CUDA_ERROR_INVALID_VALUE;
    // One simulated cycle is one nanosecond at the documented 1 GHz clock.
    *milliseconds = static_cast<float>(second->second.cycle - first->second.cycle) / 1000000.0f;
    return CUDA_SUCCESS;
}

CUresult cuEventDestroy(CUevent event) {
    if (!events.erase(event)) return CUDA_ERROR_INVALID_HANDLE;
    return CUDA_SUCCESS;
}

CUresult cuEventQuery(CUevent event) {
    auto found = events.find(event);
    if (found == events.end()) return CUDA_ERROR_INVALID_HANDLE;
    // Recorded work has already finished, because a launch or copy returns only after it completes.
    return found->second.recorded ? CUDA_SUCCESS : 600;
}

CUresult cuStreamWaitEvent(CUstream stream, CUevent event, unsigned) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    auto found = events.find(event);
    if (found == events.end()) return CUDA_ERROR_INVALID_HANDLE;
    if (!found->second.recorded) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

namespace {
cudaError_t ensure_runtime() {
    if (cuInit(0) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    if (!context_created) {
        CUdevice device = 0;
        CUcontext context = nullptr;
        if (cuDeviceGet(&device, 0) != CUDA_SUCCESS || cuCtxCreate(&context, 0, device) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

CUdeviceptr device_address(const void* pointer) {
    return static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(pointer));
}
}

cudaError_t cudaMalloc(void** pointer, std::size_t bytes) {
    if (!pointer || ensure_runtime() != cudaSuccess) return cudaErrorInvalidValue;
    CUdeviceptr device = 0;
    if (cuMemAlloc(&device, bytes) != CUDA_SUCCESS) return cudaErrorInvalidValue;
    *pointer = reinterpret_cast<void*>(static_cast<std::uintptr_t>(device));
    return cudaSuccess;
}

cudaError_t cudaMallocPitch(void** pointer, std::size_t* pitch, std::size_t width, std::size_t height) {
    if (!pointer || !pitch || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    CUdeviceptr device = 0;
    if (cuMemAllocPitch(&device, pitch, width, height, 4) != CUDA_SUCCESS) return remember(cudaErrorInvalidValue);
    *pointer = reinterpret_cast<void*>(static_cast<std::uintptr_t>(device));
    return cudaSuccess;
}

cudaError_t cudaMallocManaged(void** pointer, std::size_t bytes, unsigned flags) {
    if (!pointer || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    CUdeviceptr device = 0;
    if (cuMemAllocManaged(&device, bytes, flags) != CUDA_SUCCESS) return remember(cudaErrorInvalidValue);
    *pointer = managed_by_device[device];
    return cudaSuccess;
}

cudaError_t cudaFree(void* pointer) {
    if (!pointer) return cudaSuccess;
    auto managed = managed_by_host.find(pointer);
    CUdeviceptr device = managed == managed_by_host.end() ? device_address(pointer) : managed->second.device;
    return cuMemFree(device) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* pointer) {
    if (!attributes || !pointer) return remember(cudaErrorInvalidValue);
    auto managed = managed_by_host.find(const_cast<void*>(pointer));
    if (managed != managed_by_host.end()) {
        attributes->type = cudaMemoryTypeManaged;
        attributes->device = 0;
        attributes->devicePointer = reinterpret_cast<void*>(static_cast<std::uintptr_t>(managed->second.device));
        attributes->hostPointer = managed->second.host;
        return cudaSuccess;
    }
    if (host_allocations.count(const_cast<void*>(pointer))) {
        attributes->type = cudaMemoryTypeHost;
        attributes->device = 0;
        attributes->devicePointer = nullptr;
        attributes->hostPointer = const_cast<void*>(pointer);
        return cudaSuccess;
    }
    if (allocations.count(device_address(pointer))) {
        attributes->type = cudaMemoryTypeDevice;
        attributes->device = 0;
        attributes->devicePointer = const_cast<void*>(pointer);
        attributes->hostPointer = nullptr;
        return cudaSuccess;
    }
    return remember(cudaErrorInvalidValue);
}

cudaError_t cudaMallocHost(void** pointer, std::size_t bytes) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuMemAllocHost(pointer, bytes) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaHostAlloc(void** pointer, std::size_t bytes, unsigned flags) {
    if (flags != 0 && flags != 1 && flags != 2 && flags != 4) return remember(cudaErrorInvalidValue);
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuMemHostAlloc(pointer, bytes, flags) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaFreeHost(void* pointer) {
    return remember(cuMemFreeHost(pointer) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaHostGetDevicePointer(void** device, void* host, unsigned flags) {
    if (!device || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    CUdeviceptr address = 0;
    if (cuMemHostGetDevicePointer(&address, host, flags) != CUDA_SUCCESS) return remember(cudaErrorInvalidValue);
    *device = reinterpret_cast<void*>(static_cast<std::uintptr_t>(address));
    return cudaSuccess;
}

cudaError_t cudaMemGetInfo(std::size_t* free_bytes, std::size_t* total_bytes) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuMemGetInfo(free_bytes, total_bytes) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind) {
    if (!dst || !src || ensure_runtime() != cudaSuccess) return cudaErrorInvalidValue;
    bool dst_host_side = false, src_host_side = false;
    const Managed* dst_managed = managed_span(dst, bytes, dst_host_side);
    const Managed* src_managed = managed_span(src, bytes, src_host_side);
    auto device_of = [&](const void* pointer, const Managed* managed, bool host_side) {
        if (!managed) return device_address(pointer);
        auto address = reinterpret_cast<std::uintptr_t>(pointer);
        if (!host_side) return static_cast<CUdeviceptr>(address);
        return managed->device + (address - reinterpret_cast<std::uintptr_t>(managed->host));
    };
    if (kind == cudaMemcpyDefault) {
        bool dst_device = dst_managed || allocations.count(device_address(dst));
        bool src_device = src_managed || allocations.count(device_address(src));
        if (!src_device && dst_device) kind = cudaMemcpyHostToDevice;
        else if (src_device && !dst_device) kind = cudaMemcpyDeviceToHost;
        else if (src_device && dst_device) kind = cudaMemcpyDeviceToDevice;
        else kind = cudaMemcpyHostToHost;
    }
    if (kind == cudaMemcpyHostToDevice) {
        auto device = device_of(dst, dst_managed, dst_host_side);
        if (cuMemcpyHtoD(device, src, bytes) != CUDA_SUCCESS) return cudaErrorInvalidValue;
        if (dst_managed) {
            std::size_t offset = static_cast<std::size_t>(device - dst_managed->device);
            copy_managed_to_host(*dst_managed, offset, bytes);
        }
        return cudaSuccess;
    }
    if (kind == cudaMemcpyDeviceToHost) {
        auto device = device_of(src, src_managed, src_host_side);
        if (src_managed) {
            std::size_t offset = static_cast<std::size_t>(device - src_managed->device);
            copy_managed_to_device(*src_managed, offset, bytes);
        }
        return cuMemcpyDtoH(dst, device, bytes) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
    }
    if (kind == cudaMemcpyDeviceToDevice) {
        try {
            auto dst_device = device_of(dst, dst_managed, dst_host_side);
            auto src_device = device_of(src, src_managed, src_host_side);
            if (src_managed) {
                std::size_t offset = static_cast<std::size_t>(src_device - src_managed->device);
                copy_managed_to_device(*src_managed, offset, bytes);
            }
            require_range(dst_device, bytes);
            require_range(src_device, bytes);
            std::vector<std::uint8_t> copy(bytes);
            if (cuMemcpyDtoH(copy.data(), src_device, bytes) != CUDA_SUCCESS) return cudaErrorInvalidValue;
            if (cuMemcpyHtoD(dst_device, copy.data(), bytes) != CUDA_SUCCESS) return cudaErrorInvalidValue;
            if (dst_managed) {
                std::size_t offset = static_cast<std::size_t>(dst_device - dst_managed->device);
                copy_managed_to_host(*dst_managed, offset, bytes);
            }
            return cudaSuccess;
        } catch (const std::exception&) {
            return cudaErrorInvalidValue;
        }
    }
    if (kind == cudaMemcpyHostToHost) {
        auto* out = static_cast<std::uint8_t*>(dst);
        auto* in = static_cast<const std::uint8_t*>(src);
        for (std::size_t i = 0; i < bytes; ++i) out[i] = in[i];
        return cudaSuccess;
    }
    return cudaErrorInvalidValue;
}

cudaError_t cudaMemcpy2D(void* dst, std::size_t dst_pitch, const void* src, std::size_t src_pitch,
                         std::size_t width, std::size_t height, cudaMemcpyKind kind) {
    if (!dst || !src || !width || !height || dst_pitch < width || src_pitch < width)
        return remember(cudaErrorInvalidValue);
    auto* out = static_cast<std::uint8_t*>(dst);
    auto* in = static_cast<const std::uint8_t*>(src);
    for (std::size_t row = 0; row < height; ++row) {
        cudaError_t copied = cudaMemcpy(out + row * dst_pitch, in + row * src_pitch, width, kind);
        if (copied != cudaSuccess) return remember(copied);
    }
    return cudaSuccess;
}

cudaError_t cudaMemPrefetchAsync(const void* pointer, std::size_t bytes, int device, cudaStream_t stream) {
    if (!pointer || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuMemPrefetchAsync(device_address(pointer), bytes, device, stream) == CUDA_SUCCESS
                    ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaMemset(void* pointer, int value, std::size_t bytes) {
    if (!pointer || ensure_runtime() != cudaSuccess) return cudaErrorInvalidValue;
    try {
        auto device = device_address(pointer);
        require_range(device, bytes);
        for (std::size_t i = 0; i < bytes; ++i)
            memory.global[device + i] = static_cast<std::uint8_t>(value);
        return cudaSuccess;
    } catch (const std::exception&) {
        return cudaErrorInvalidValue;
    }
}

cudaError_t cudaMemsetAsync(void* pointer, int value, std::size_t bytes, cudaStream_t stream) {
    if (!known_stream(stream)) return remember(cudaErrorInvalidValue);
    return cudaMemset(pointer, value, bytes);
}

cudaError_t cudaDeviceSynchronize() {
    return remember(cuCtxSynchronize() == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGetDeviceCount(int* count) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuDeviceGetCount(count) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaSetDevice(int device) {
    if (ensure_runtime() != cudaSuccess || device != 0) return remember(cudaErrorInvalidValue);
    return cudaSuccess;
}

cudaError_t cudaGetDevice(int* device) {
    if (!device || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    *device = 0;
    return cudaSuccess;
}

cudaError_t cudaGetLastError() {
    cudaError_t error = last_error;
    last_error = cudaSuccess;
    return error;
}

cudaError_t cudaPeekAtLastError() {
    return last_error;
}

cudaError_t cudaDriverGetVersion(int* version) {
    if (!version) return remember(cudaErrorInvalidValue);
    *version = kCudaVersion;
    return cudaSuccess;
}

cudaError_t cudaRuntimeGetVersion(int* version) {
    if (!version) return remember(cudaErrorInvalidValue);
    *version = kCudaVersion;
    return cudaSuccess;
}

cudaError_t cudaDeviceGetPCIBusId(char* pci_bus_id, int length, int device) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuDeviceGetPCIBusId(pci_bus_id, length, device) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaChooseDevice(int* device, const cudaDeviceProp*) {
    if (!device || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    *device = 0;
    return cudaSuccess;
}

cudaError_t cudaThreadSynchronize() {
    return cudaDeviceSynchronize();
}

cudaError_t cudaThreadExit() {
    return cudaDeviceReset();
}

cudaError_t cudaSetDeviceFlags(unsigned flags) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    device_flags = flags;
    return cudaSuccess;
}

cudaError_t cudaDeviceGetLimit(std::size_t* value, int limit) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuCtxGetLimit(value, limit) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaDeviceSetLimit(int limit, std::size_t value) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuCtxSetLimit(limit, value) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaStreamQuery(cudaStream_t stream) {
    if (!stream) return remember(cudaErrorInvalidValue);
    return remember(cuStreamQuery(stream) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaStreamCreateWithPriority(cudaStream_t* stream, unsigned flags, int priority) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuStreamCreateWithPriority(stream, flags, priority) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaStreamGetPriority(cudaStream_t stream, int* priority) {
    return remember(cuStreamGetPriority(stream, priority) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaMemcpy2DAsync(void* dst, std::size_t dst_pitch, const void* src, std::size_t src_pitch,
                              std::size_t width, std::size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
    if (!known_stream(stream)) return remember(cudaErrorInvalidValue);
    return cudaMemcpy2D(dst, dst_pitch, src, src_pitch, width, height, kind);
}

cudaError_t cudaMemset2D(void* pointer, std::size_t pitch, int value, std::size_t width, std::size_t height) {
    if (!pointer || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuMemsetD2D8(device_address(pointer), pitch, static_cast<unsigned char>(value), width, height) == CUDA_SUCCESS
                    ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuDeviceGetAttribute(value, static_cast<int>(attribute), device) == CUDA_SUCCESS
                        ? cudaSuccess
                        : cudaErrorInvalidValue);
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties, int device) {
    if (!properties || ensure_runtime() != cudaSuccess || device != 0)
        return remember(cudaErrorInvalidValue);
    *properties = {};
    if (cuDeviceGetName(properties->name, static_cast<int>(sizeof(properties->name)), device) != CUDA_SUCCESS)
        return remember(cudaErrorInvalidValue);
    properties->totalGlobalMem = kDeviceMemory;
    properties->warpSize = kWarpSize;
    properties->maxThreadsPerBlock = kMaxThreadsPerBlock;
    properties->clockRate = kClockRateKHz;
    try {
        properties->multiProcessorCount = device_config().sms;
    } catch (const std::exception&) {
        return remember(cudaErrorInvalidValue);
    }
    return cudaSuccess;
}

cudaError_t cudaStreamCreate(cudaStream_t* stream) {
    if (ensure_runtime() != cudaSuccess) return cudaErrorInvalidValue;
    return cuStreamCreate(stream, 0) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned flags) {
    if (flags != 0 && flags != 1) return remember(cudaErrorInvalidValue);
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuStreamCreate(stream, flags) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    return cuStreamDestroy(stream) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    if (ensure_runtime() != cudaSuccess) return cudaErrorInvalidValue;
    return cuStreamSynchronize(stream) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    if (!known_stream(stream) || ensure_runtime() != cudaSuccess) return cudaErrorInvalidValue;
    return cudaMemcpy(dst, src, bytes, kind);
}

cudaError_t cudaEventCreate(cudaEvent_t* event) {
    if (ensure_runtime() != cudaSuccess) return cudaErrorInvalidValue;
    return cuEventCreate(event, 0) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (ensure_runtime() != cudaSuccess) return cudaErrorInvalidValue;
    return cuEventRecord(event, stream) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    return cuEventSynchronize(event) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaEventElapsedTime(float* milliseconds, cudaEvent_t start, cudaEvent_t end) {
    return cuEventElapsedTime(milliseconds, start, end) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    return cuEventDestroy(event) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned flags) {
    if (flags != 0 && flags != 2) return remember(cudaErrorInvalidValue);
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuEventCreate(event, flags) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaEventQuery(cudaEvent_t event) {
    auto result = cuEventQuery(event);
    if (result == CUDA_SUCCESS) return cudaSuccess;
    if (result == 600) return remember(cudaErrorNotReady);
    return remember(cudaErrorInvalidValue);
}

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned flags) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuStreamWaitEvent(stream, event, flags) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

namespace {
struct Registered {
    std::string path;
    std::string entry;
};
std::unordered_map<void**, std::string> fatbins;
std::unordered_map<const void*, Registered> kernels;
std::unordered_map<std::string, CUmodule> loaded_modules;
std::unordered_map<void**, std::string> owned_images;

std::string materialize_image(void* image, std::string& owned) {
    owned.clear();
    if (!image) return "";
    std::string ptx;
    const char* text = static_cast<const char*>(image);
    if (fatbin_ptx(image, ptx) || std::string(text).find(".version") != std::string::npos) {
        if (ptx.empty()) ptx = text;
        auto path = std::filesystem::temp_directory_path() /
                    ("tf-gpgpu-sim-fatbin-" + std::to_string(reinterpret_cast<std::uintptr_t>(image)) + ".ptx");
        std::ofstream file(path, std::ios::binary);
        if (!file) return "";
        file << ptx;
        owned = path.string();
        return owned;
    }
    return text;
}

CUmodule cached_module(const std::string& path) {
    auto found = loaded_modules.find(path);
    if (found != loaded_modules.end()) return found->second;
    CUmodule module = nullptr;
    if (cuModuleLoad(&module, path.c_str()) != CUDA_SUCCESS) return nullptr;
    loaded_modules[path] = module;
    return module;
}

CUresult symbol_range(const void* symbol, std::size_t offset, std::size_t bytes, CUdeviceptr& address) {
    auto found = variables.find(symbol);
    if (found == variables.end() || !bytes || offset > found->second.bytes || bytes > found->second.bytes - offset)
        return CUDA_ERROR_INVALID_VALUE;
    if (ensure_runtime() != cudaSuccess) return CUDA_ERROR_INVALID_VALUE;
    CUmodule module = cached_module(found->second.path);
    if (!module) return CUDA_ERROR_NOT_FOUND;
    CUdeviceptr base = 0;
    std::size_t size = 0;
    CUresult got = cuModuleGetGlobal(&base, &size, module, found->second.name.c_str());
    if (got != CUDA_SUCCESS) return got;
    if (offset > size || bytes > size - offset) return CUDA_ERROR_INVALID_VALUE;
    address = base + offset;
    return CUDA_SUCCESS;
}
}

void** __cudaRegisterFatBinary(void* fatCubin) {
    auto* handle = new void*;
    *handle = fatCubin;
    std::string owned;
    fatbins[handle] = materialize_image(fatCubin, owned);
    if (!owned.empty()) owned_images[handle] = owned;
    return handle;
}

void __cudaRegisterFunction(void** fatCubinHandle, const char* hostFun, char* deviceFun,
                            const char* deviceName, int, void*, void*, void*, void*, int*) {
    auto found = fatbins.find(fatCubinHandle);
    if (found == fatbins.end() || !hostFun) return;
    const char* entry = deviceName && deviceName[0] ? deviceName : deviceFun;
    if (!entry) return;
    kernels[hostFun] = Registered{found->second, entry};
}

void __cudaRegisterVar(void** fatCubinHandle, char* hostVar, char*, const char* deviceName,
                       int, std::size_t size, int constant, int global) {
    auto found = fatbins.find(fatCubinHandle);
    if (found == fatbins.end() || !hostVar || !deviceName || !size) return;
    if (!global && !constant) return;
    RegisteredVar stored{found->second, deviceName, size, constant != 0 && global == 0, {}};
    if (stored.constant) stored.data.assign(size, 0);
    variables[hostVar] = std::move(stored);
}

void __cudaRegisterFatBinaryEnd(void** fatCubinHandle) {
    (void)fatCubinHandle;
}

void __cudaRegisterTexture(void** fatCubinHandle, const void* hostVar, const void**,
                           const char* deviceName, int dim, int norm, int) {
    if (!fatCubinHandle || !fatbins.count(fatCubinHandle) || !hostVar || !deviceName || !deviceName[0]) return;
    registered_textures[hostVar] = RegisteredTexture{deviceName, dim, norm};
}

void __cudaRegisterShared(void** fatCubinHandle, void** devicePtr) {
    (void)fatCubinHandle;
    (void)devicePtr;
}

void __cudaRegisterSharedVar(void** fatCubinHandle, void** devicePtr, std::size_t, std::size_t, int) {
    (void)fatCubinHandle;
    (void)devicePtr;
}

unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream) {
    return cudaConfigureCall(grid, block, shared_bytes, stream) == cudaSuccess ? 0u : 1u;
}

cudaError_t __cudaPopCallConfiguration(dim3* grid, dim3* block, std::size_t* shared_bytes, cudaStream_t* stream) {
    if (!grid || !block || !shared_bytes || !stream || launch_stack.empty()) return remember(cudaErrorInvalidValue);
    LaunchConfig config = launch_stack.back();
    launch_stack.pop_back();
    *grid = config.grid;
    *block = config.block;
    *shared_bytes = config.shared;
    *stream = config.stream;
    return cudaSuccess;
}

void __cudaUnregisterFatBinary(void** fatCubinHandle) {
    auto found = fatbins.find(fatCubinHandle);
    if (found != fatbins.end()) {
        auto module = loaded_modules.find(found->second);
        if (module != loaded_modules.end()) {
            cuModuleUnload(module->second);
            loaded_modules.erase(module);
        }
    }
    fatbins.erase(fatCubinHandle);
    auto owned = owned_images.find(fatCubinHandle);
    if (owned != owned_images.end()) {
        std::error_code error;
        std::filesystem::remove(owned->second, error);
        owned_images.erase(owned);
    }
    delete fatCubinHandle;
}

cudaError_t cudaLaunchKernel(const void* function, dim3 grid, dim3 block,
                             void** args, std::size_t shared_bytes, cudaStream_t stream) {
    auto found = kernels.find(function);
    if (found == kernels.end() || ensure_runtime() != cudaSuccess) return cudaErrorInvalidValue;
    CUmodule module = cached_module(found->second.path);
    if (!module) return cudaErrorInvalidValue;
    CUfunction entry = nullptr;
    if (cuModuleGetFunction(&entry, module, found->second.entry.c_str()) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    CUresult launched = cuLaunchKernel(entry, grid.x, grid.y, grid.z, block.x, block.y, block.z,
                                       static_cast<unsigned>(shared_bytes), stream, args, nullptr);
    return launched == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t cudaGetSymbolAddress(void** device, const void* symbol) {
    if (!device) return remember(cudaErrorInvalidValue);
    CUdeviceptr address = 0;
    auto found = variables.find(symbol);
    if (found == variables.end()) return remember(cudaErrorInvalidValue);
    if (symbol_range(symbol, 0, found->second.bytes, address) != CUDA_SUCCESS)
        return remember(cudaErrorInvalidValue);
    *device = reinterpret_cast<void*>(static_cast<std::uintptr_t>(address));
    return cudaSuccess;
}

cudaError_t cudaGetSymbolSize(std::size_t* size, const void* symbol) {
    if (!size) return remember(cudaErrorInvalidValue);
    auto found = variables.find(symbol);
    if (found == variables.end()) return remember(cudaErrorInvalidValue);
    *size = found->second.bytes;
    return cudaSuccess;
}

cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* src, std::size_t bytes,
                               std::size_t offset, cudaMemcpyKind kind) {
    if (!src || kind != cudaMemcpyHostToDevice) return remember(cudaErrorInvalidValue);
    auto constant = variables.find(symbol);
    if (constant != variables.end() && constant->second.constant) {
        if (!bytes || offset > constant->second.bytes || bytes > constant->second.bytes - offset)
            return remember(cudaErrorInvalidValue);
        std::memcpy(constant->second.data.data() + offset, src, bytes);
        return cudaSuccess;
    }
    CUdeviceptr address = 0;
    if (symbol_range(symbol, offset, bytes, address) != CUDA_SUCCESS) return remember(cudaErrorInvalidValue);
    return remember(cuMemcpyHtoD(address, src, bytes) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaMemcpyFromSymbol(void* dst, const void* symbol, std::size_t bytes,
                                 std::size_t offset, cudaMemcpyKind kind) {
    if (!dst || kind != cudaMemcpyDeviceToHost) return remember(cudaErrorInvalidValue);
    auto constant = variables.find(symbol);
    if (constant != variables.end() && constant->second.constant) {
        if (!bytes || offset > constant->second.bytes || bytes > constant->second.bytes - offset)
            return remember(cudaErrorInvalidValue);
        std::memcpy(dst, constant->second.data.data() + offset, bytes);
        return cudaSuccess;
    }
    CUdeviceptr address = 0;
    if (symbol_range(symbol, offset, bytes, address) != CUDA_SUCCESS) return remember(cudaErrorInvalidValue);
    return remember(cuMemcpyDtoH(dst, address, bytes) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attributes, const void* function) {
    auto found = kernels.find(function);
    if (!attributes || found == kernels.end() || ensure_runtime() != cudaSuccess)
        return remember(cudaErrorInvalidValue);
    CUmodule module = cached_module(found->second.path);
    if (!module) return remember(cudaErrorInvalidValue);
    CUfunction entry = nullptr;
    if (cuModuleGetFunction(&entry, module, found->second.entry.c_str()) != CUDA_SUCCESS)
        return remember(cudaErrorInvalidValue);
    int regs = 0, shared = 0, constant = 0, local = 0, threads = 0;
    if (cuFuncGetAttribute(&threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, entry) != CUDA_SUCCESS ||
        cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, entry) != CUDA_SUCCESS ||
        cuFuncGetAttribute(&constant, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, entry) != CUDA_SUCCESS ||
        cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, entry) != CUDA_SUCCESS ||
        cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, entry) != CUDA_SUCCESS)
        return remember(cudaErrorInvalidValue);
    attributes->sharedSizeBytes = static_cast<std::size_t>(shared);
    attributes->constSizeBytes = static_cast<std::size_t>(constant);
    attributes->localSizeBytes = static_cast<std::size_t>(local);
    attributes->maxThreadsPerBlock = threads;
    attributes->numRegs = regs;
    return cudaSuccess;
}

cudaError_t cudaFuncSetAttribute(const void* function, int, int) {
    if (!function || kernels.find(function) == kernels.end()) return remember(cudaErrorInvalidValue);
    return cudaSuccess;
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* num_blocks, const void* function, int block_size, std::size_t dynamic_smem) {
    auto found = kernels.find(function);
    if (!num_blocks || found == kernels.end() || ensure_runtime() != cudaSuccess)
        return remember(cudaErrorInvalidValue);
    CUmodule module = cached_module(found->second.path);
    if (!module) return remember(cudaErrorInvalidValue);
    CUfunction entry = nullptr;
    if (cuModuleGetFunction(&entry, module, found->second.entry.c_str()) != CUDA_SUCCESS)
        return remember(cudaErrorInvalidValue);
    return remember(cuOccupancyMaxActiveBlocksPerMultiprocessor(num_blocks, entry, block_size, dynamic_smem) == CUDA_SUCCESS
                        ? cudaSuccess
                        : cudaErrorInvalidValue);
}

cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* num_blocks, const void* function, int block_size,
                                                                  std::size_t dynamic_smem, unsigned flags) {
    if (flags != 0) return remember(cudaErrorInvalidValue);
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(num_blocks, function, block_size, dynamic_smem);
}

cudaError_t cudaDeviceCanAccessPeer(int* can_access, int device, int peer) {
    if (!can_access || device != 0 || peer != 0) return remember(cudaErrorInvalidValue);
    *can_access = 0;
    return cudaSuccess;
}

cudaError_t cudaOccupancyMaxPotentialBlockSize(int* min_grid_size, int* block_size, const void* function, std::size_t dynamic_smem, int block_size_limit) {
    if (!min_grid_size || !block_size) return remember(cudaErrorInvalidValue);
    int limit = block_size_limit > 0 ? block_size_limit : kMaxThreadsPerBlock;
    if (limit > kMaxThreadsPerBlock) limit = kMaxThreadsPerBlock;
    int best_blocks = -1;
    int best_size = 0;
    for (int size = (limit / kWarpSize) * kWarpSize; size >= kWarpSize; size -= kWarpSize) {
        int blocks = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, function, size, dynamic_smem) != cudaSuccess)
            return remember(cudaErrorInvalidValue);
        if (blocks > best_blocks) {
            best_blocks = blocks;
            best_size = size;
        }
    }
    if (best_blocks <= 0 || best_size == 0) return remember(cudaErrorInvalidValue);
    try {
        *min_grid_size = device_config().sms * best_blocks;
    } catch (const std::exception&) {
        return remember(cudaErrorInvalidValue);
    }
    *block_size = best_size;
    return cudaSuccess;
}

cudaError_t cudaOccupancyMaxPotentialBlockSizeWithFlags(int* min_grid_size, int* block_size, const void* function,
                                                       std::size_t dynamic_smem, int block_size_limit, unsigned flags) {
    if (flags != 0) return remember(cudaErrorInvalidValue);
    return cudaOccupancyMaxPotentialBlockSize(min_grid_size, block_size, function, dynamic_smem, block_size_limit);
}

cudaError_t cudaDeviceReset() {
    std::vector<CUmodule> loaded;
    for (const auto& item : modules) loaded.push_back(item.first);
    for (CUmodule module : loaded) cuModuleUnload(module);
    loaded_modules.clear();
    for (const auto& item : managed_by_host) std::free(item.second.host);
    managed_by_host.clear();
    managed_by_device.clear();
    for (auto& item : host_allocations) {
        if (!registered_host.count(item.first)) std::free(item.first);
    }
    host_allocations.clear();
    mapped_host.clear();
    surfobjects.clear();
    for (auto& item : links) delete static_cast<LinkState*>(item.first);
    links.clear();
    launch_stack.clear();
    registered_textures.clear();
    runtime_binds.clear();
    memory.global.clear();
    memory.texture.clear();
    memory.textures.clear();
    memory.texture_bound = false;
    memory.tex_width = 0;
    memory.tex_height = 0;
    memory.symbol.clear();
    memory.symbol_next = 0;
    allocations.clear();
    functions.clear();
    streams.clear();
    events.clear();
    next_address = 0x10000;
    simulated_cycles = 0;
    context_stack.clear();
    primary_refs = 0;
    current_context = nullptr;
    context_created = false;
    context_flags = 0;
    cache_config = 0;
    shared_config = 0;
    limit_stack = 1024;
    limit_printf = 1024 * 1024;
    limit_heap = 8 * 1024 * 1024;
    primary_flags = 0;
    device_flags = 0;
    for (auto& item : arrays) delete static_cast<CudaArray*>(item.first);
    arrays.clear();
    texrefs.clear();
    texattrs.clear();
    registered_host.clear();
    for (auto& item : mipmaps) delete static_cast<Mipmap*>(item.first);
    mipmaps.clear();
    mip_levels.clear();
    texobjects.clear();
    for (auto& item : graphics) delete static_cast<GraphicsResource*>(item.first);
    graphics.clear();
    gl_buffers.clear();
    shared_mem_config = 0;
    texture_bound = false;
    bound_texref = nullptr;
    bound_texobject = 0;
    texture_bind = TextureBind{};
    surface_bound = false;
    surface_array = nullptr;
    memory.surface.clear();
    memory.surface_bound = false;
    last_error = cudaSuccess;
    return cudaSuccess;
}

cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, int format) {
    return cudaChannelFormatDesc{x, y, z, w, format};
}

cudaError_t cudaMallocArray(cudaArray_t* array, const cudaChannelFormatDesc* desc, std::size_t width, std::size_t height) {
    if (!array || !width || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    unsigned elem = channel_bytes(desc);
    if (!elem) return remember(cudaErrorInvalidValue);
    if (!height) height = 1;
    if (width > (~std::size_t(0)) / height || width * height > (~std::size_t(0)) / elem)
        return remember(cudaErrorInvalidValue);
    auto* handle = new CudaArray;
    handle->width = width;
    handle->height = height;
    handle->elem = elem;
    handle->bytes.assign(width * height * elem, 0);
    arrays[handle] = CudaArray{};
    *array = handle;
    return cudaSuccess;
}

cudaError_t cudaFreeArray(cudaArray_t array) {
    auto found = arrays.find(array);
    if (found == arrays.end() || mip_levels.count(array)) return remember(cudaErrorInvalidValue);
    if (texture_bound && texture_bind.from_array && texture_bind.array == array) texture_bound = false;
    if (surface_bound && surface_array == array) {
        surface_bound = false;
        surface_array = nullptr;
    }
    arrays.erase(found);
    delete static_cast<CudaArray*>(array);
    return cudaSuccess;
}

cudaError_t cudaMemcpyToArray(cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                              const void* src, std::size_t bytes, cudaMemcpyKind kind) {
    auto found = arrays.find(array);
    if (!src || found == arrays.end() || kind != cudaMemcpyHostToDevice) return remember(cudaErrorInvalidValue);
    auto* stored = static_cast<CudaArray*>(array);
    std::size_t offset = (height_offset * stored->width + width_offset) * stored->elem;
    if (offset + bytes < offset || offset + bytes > stored->bytes.size()) return remember(cudaErrorInvalidValue);
    auto* in = static_cast<const std::uint8_t*>(src);
    for (std::size_t i = 0; i < bytes; ++i) stored->bytes[offset + i] = in[i];
    return cudaSuccess;
}

cudaError_t cudaMemcpyFromArray(void* dst, cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                std::size_t bytes, cudaMemcpyKind kind) {
    auto found = arrays.find(array);
    if (!dst || found == arrays.end() || kind != cudaMemcpyDeviceToHost) return remember(cudaErrorInvalidValue);
    auto* stored = static_cast<CudaArray*>(array);
    std::size_t offset = (height_offset * stored->width + width_offset) * stored->elem;
    if (offset + bytes < offset || offset + bytes > stored->bytes.size()) return remember(cudaErrorInvalidValue);
    auto* out = static_cast<std::uint8_t*>(dst);
    for (std::size_t i = 0; i < bytes; ++i) out[i] = stored->bytes[offset + i];
    return cudaSuccess;
}

cudaError_t cudaBindTexture(std::size_t* offset, const void* texref, const void* device,
                            const cudaChannelFormatDesc* desc, std::size_t bytes) {
    if (!texref || !device || !bytes || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    unsigned elem = channel_bytes(desc);
    if (!elem || bytes % elem) return remember(cudaErrorInvalidValue);
    try {
        require_range(device_address(device), bytes);
    } catch (const std::exception&) {
        return remember(cudaErrorInvalidValue);
    }
    texture_bind = TextureBind{false, nullptr, device_address(device), bytes, elem, bytes / elem, 1};
    texture_bound = true;
    bound_texref = texref;
    bound_texobject = 0;
    runtime_binds[texref] = texture_bind;
    auto registered = registered_textures.find(texref);
    if (registered != registered_textures.end() && registered->second.norm)
        texattrs[const_cast<void*>(texref)].flags |= 2u;
    if (offset) *offset = 0;
    return cudaSuccess;
}

cudaError_t cudaBindTextureToArray(const void* texref, cudaArray_t array, const cudaChannelFormatDesc* desc) {
    auto found = arrays.find(array);
    if (!texref || found == arrays.end()) return remember(cudaErrorInvalidValue);
    auto* stored = static_cast<CudaArray*>(array);
    unsigned elem = desc ? channel_bytes(desc) : stored->elem;
    if (!elem) return remember(cudaErrorInvalidValue);
    texture_bind = TextureBind{true, array, 0, stored->bytes.size(), elem, stored->width, stored->height};
    texture_bound = true;
    bound_texref = texref;
    bound_texobject = 0;
    runtime_binds[texref] = texture_bind;
    auto registered = registered_textures.find(texref);
    if (registered != registered_textures.end() && registered->second.norm)
        texattrs[const_cast<void*>(texref)].flags |= 2u;
    return cudaSuccess;
}

cudaError_t cudaUnbindTexture(const void* texref) {
    if (!texref) return remember(cudaErrorInvalidValue);
    runtime_binds.erase(texref);
    texture_bound = false;
    bound_texref = nullptr;
    bound_texobject = 0;
    return cudaSuccess;
}

unsigned array_elem_bytes(unsigned format, unsigned channels) {
    unsigned width = 4;
    if (format == 1 || format == 8) width = 1;
    else if (format == 2 || format == 9 || format == 0x10) width = 2;
    if (!channels) channels = 1;
    return width * channels;
}

CUresult cuArrayCreate(CUarray* array, const CUDA_ARRAY_DESCRIPTOR* desc) {
    if (!array || !desc || !desc->Width) return CUDA_ERROR_INVALID_VALUE;
    if (!context_created) return CUDA_ERROR_NOT_INITIALIZED;
    unsigned elem = array_elem_bytes(desc->Format, desc->NumChannels);
    std::size_t height = desc->Height ? desc->Height : 1;
    if (desc->Width > (~std::size_t(0)) / height || desc->Width * height > (~std::size_t(0)) / elem)
        return CUDA_ERROR_INVALID_VALUE;
    auto* handle = new CudaArray;
    handle->width = desc->Width;
    handle->height = height;
    handle->elem = elem;
    handle->bytes.assign(desc->Width * height * elem, 0);
    arrays[handle] = CudaArray{};
    *array = handle;
    return CUDA_SUCCESS;
}

CUresult cuArrayDestroy(CUarray array) {
    return cudaFreeArray(array) == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR* desc, CUarray array) {
    if (!desc || !arrays.count(array)) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<CudaArray*>(array);
    desc->Width = stored->width;
    desc->Height = stored->height;
    desc->Format = stored->elem == 1 ? 1u : stored->elem == 2 ? 2u : 3u;
    desc->NumChannels = 1;
    return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoA(CUarray array, std::size_t offset, const void* host, std::size_t bytes) {
    if (!arrays.count(array) || !host) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<CudaArray*>(array);
    if (offset + bytes < offset || offset + bytes > stored->bytes.size()) return CUDA_ERROR_INVALID_VALUE;
    auto* in = static_cast<const std::uint8_t*>(host);
    for (std::size_t i = 0; i < bytes; ++i) stored->bytes[offset + i] = in[i];
    return CUDA_SUCCESS;
}

CUresult cuMemcpyAtoH(void* host, CUarray array, std::size_t offset, std::size_t bytes) {
    if (!arrays.count(array) || !host) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<CudaArray*>(array);
    if (offset + bytes < offset || offset + bytes > stored->bytes.size()) return CUDA_ERROR_INVALID_VALUE;
    auto* out = static_cast<std::uint8_t*>(host);
    for (std::size_t i = 0; i < bytes; ++i) out[i] = stored->bytes[offset + i];
    return CUDA_SUCCESS;
}

CUresult cuTexRefCreate(CUtexref* texref) {
    if (!texref || !context_created) return CUDA_ERROR_INVALID_VALUE;
    auto handle = reinterpret_cast<CUtexref>(next_handle++);
    texrefs[handle] = TextureBind{};
    texattrs[handle] = TexAttr{};
    *texref = handle;
    return CUDA_SUCCESS;
}

CUresult cuTexRefDestroy(CUtexref texref) {
    texattrs.erase(texref);
    if (!texrefs.erase(texref)) return CUDA_ERROR_INVALID_HANDLE;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetAddress(std::size_t* offset, CUtexref texref, CUdeviceptr address, std::size_t bytes) {
    if (!texrefs.count(texref) || !bytes) return CUDA_ERROR_INVALID_VALUE;
    try {
        require_range(address, bytes);
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    texture_bind = TextureBind{false, nullptr, address, bytes, 4, bytes / 4, 1};
    texture_bound = true;
    bound_texref = texref;
    bound_texobject = 0;
    texrefs[texref] = texture_bind;
    if (offset) *offset = 0;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetArray(CUtexref texref, CUarray array, unsigned) {
    if (!texrefs.count(texref) || !arrays.count(array)) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<CudaArray*>(array);
    texture_bind = TextureBind{true, array, 0, stored->bytes.size(), stored->elem, stored->width, stored->height};
    texture_bound = true;
    bound_texref = texref;
    bound_texobject = 0;
    texrefs[texref] = texture_bind;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetAddress(CUdeviceptr* address, CUtexref texref) {
    auto found = texrefs.find(texref);
    if (!address || found == texrefs.end()) return CUDA_ERROR_INVALID_VALUE;
    *address = found->second.address;
    return CUDA_SUCCESS;
}

CUresult cuModuleGetTexRef(CUtexref* texref, CUmodule module, const char* name) {
    if (!texref || !module || !name || !modules.count(module)) return CUDA_ERROR_INVALID_VALUE;
    if (texrefs.empty()) {
        CUtexref created = nullptr;
        if (cuTexRefCreate(&created) != CUDA_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
    }
    *texref = texrefs.begin()->first;
    return CUDA_SUCCESS;
}

CUresult cuSurfRefSetArray(CUsurfref, CUarray array, unsigned) {
    if (!arrays.count(array)) return CUDA_ERROR_INVALID_VALUE;
    surface_array = array;
    surface_bound = true;
    return CUDA_SUCCESS;
}

CUresult cuModuleGetSurfRef(CUsurfref* surfref, CUmodule module, const char* name) {
    if (!surfref || !module || !name || !modules.count(module)) return CUDA_ERROR_INVALID_VALUE;
    static char surf_token;
    *surfref = &surf_token;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetFlags(CUtexref texref, unsigned flags) {
    if (!texrefs.count(texref)) return CUDA_ERROR_INVALID_HANDLE;
    texattrs[texref].flags = flags;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetFlags(unsigned* flags, CUtexref texref) {
    if (!flags || !texrefs.count(texref)) return CUDA_ERROR_INVALID_VALUE;
    *flags = texattrs[texref].flags;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetFilterMode(CUtexref texref, unsigned mode) {
    if (!texrefs.count(texref) || mode > 1) return CUDA_ERROR_INVALID_VALUE;
    texattrs[texref].filter = mode;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetFilterMode(unsigned* mode, CUtexref texref) {
    if (!mode || !texrefs.count(texref)) return CUDA_ERROR_INVALID_VALUE;
    *mode = texattrs[texref].filter;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetAddressMode(CUtexref texref, int dim, unsigned mode) {
    if (!texrefs.count(texref) || dim < 0 || dim > 2 || mode > 3) return CUDA_ERROR_INVALID_VALUE;
    texattrs[texref].address_mode[dim] = mode;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetAddressMode(unsigned* mode, CUtexref texref, int dim) {
    if (!mode || !texrefs.count(texref) || dim < 0 || dim > 2) return CUDA_ERROR_INVALID_VALUE;
    *mode = texattrs[texref].address_mode[dim];
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetFormat(CUtexref texref, unsigned format, int channels) {
    if (!texrefs.count(texref) || channels < 1 || channels > 4) return CUDA_ERROR_INVALID_VALUE;
    texattrs[texref].format = format;
    texattrs[texref].channels = channels;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetFormat(unsigned* format, int* channels, CUtexref texref) {
    if (!format || !channels || !texrefs.count(texref)) return CUDA_ERROR_INVALID_VALUE;
    *format = texattrs[texref].format;
    *channels = texattrs[texref].channels;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetArray(CUarray* array, CUtexref texref) {
    auto found = texrefs.find(texref);
    if (!array || found == texrefs.end() || !found->second.from_array) return CUDA_ERROR_INVALID_VALUE;
    *array = found->second.array;
    return CUDA_SUCCESS;
}

bool copy_region(CUmemorytype type, const void* host, CUdeviceptr device, CUarray array,
                 std::size_t x, std::size_t y, std::size_t z, std::size_t pitch, std::size_t height,
                 std::uint8_t* row, std::size_t width, bool write) {
    if (type == CU_MEMORYTYPE_HOST) {
        if (!host) return false;
        auto* base = static_cast<std::uint8_t*>(const_cast<void*>(host)) + (z * height + y) * pitch + x;
        if (write) {
            for (std::size_t i = 0; i < width; ++i) base[i] = row[i];
        } else {
            for (std::size_t i = 0; i < width; ++i) row[i] = base[i];
        }
        return true;
    }
    if (type == CU_MEMORYTYPE_DEVICE) {
        try {
            require_range(device + (z * height + y) * pitch + x, width);
        } catch (const std::exception&) {
            return false;
        }
        CUdeviceptr at = device + (z * height + y) * pitch + x;
        if (write) {
            for (std::size_t i = 0; i < width; ++i) memory.global[at + i] = row[i];
        } else {
            for (std::size_t i = 0; i < width; ++i) {
                auto found = memory.global.find(at + i);
                if (found == memory.global.end()) return false;
                row[i] = found->second;
            }
        }
        return true;
    }
    if (type == CU_MEMORYTYPE_ARRAY) {
        if (!arrays.count(array)) return false;
        auto* stored = static_cast<CudaArray*>(array);
        std::size_t at = ((z * stored->height + y) * stored->width) * stored->elem + x;
        if (at + width > stored->bytes.size()) return false;
        if (write) {
            for (std::size_t i = 0; i < width; ++i) stored->bytes[at + i] = row[i];
        } else {
            for (std::size_t i = 0; i < width; ++i) row[i] = stored->bytes[at + i];
        }
        return true;
    }
    return false;
}

CUresult cuMemcpy2D(const CUDA_MEMCPY2D* copy) {
    if (!copy || !copy->WidthInBytes || !copy->Height) return CUDA_ERROR_INVALID_VALUE;
    std::size_t src_pitch = copy->srcPitch ? copy->srcPitch : copy->WidthInBytes;
    std::size_t dst_pitch = copy->dstPitch ? copy->dstPitch : copy->WidthInBytes;
    if (src_pitch < copy->WidthInBytes || dst_pitch < copy->WidthInBytes) return CUDA_ERROR_INVALID_VALUE;
    std::vector<std::uint8_t> row(copy->WidthInBytes);
    for (std::size_t y = 0; y < copy->Height; ++y) {
        if (!copy_region(copy->srcMemoryType, copy->srcHost, copy->srcDevice, copy->srcArray,
                         copy->srcXInBytes, copy->srcY + y, 0, src_pitch, 1, row.data(), copy->WidthInBytes, false))
            return CUDA_ERROR_INVALID_VALUE;
        if (!copy_region(copy->dstMemoryType, copy->dstHost, copy->dstDevice, copy->dstArray,
                         copy->dstXInBytes, copy->dstY + y, 0, dst_pitch, 1, row.data(), copy->WidthInBytes, true))
            return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* copy, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpy2D(copy);
}

CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpy(dst, src, bytes);
}

CUresult cuMemHostRegister(void* host, std::size_t bytes, unsigned flags) {
    if (!host || !bytes || (flags != 0 && flags != 1 && flags != 2 && flags != 4)) return CUDA_ERROR_INVALID_VALUE;
    registered_host.insert(host);
    if (flags & 2) {
        host_allocations[host] = HostAlloc{bytes, flags, true};
        map_host(host, bytes);
    }
    return CUDA_SUCCESS;
}

CUresult cuMemHostUnregister(void* host) {
    if (!registered_host.erase(host)) return CUDA_ERROR_INVALID_VALUE;
    auto found = host_allocations.find(host);
    if (found != host_allocations.end() && found->second.mapped && found->second.flags) {
        unmap_host(host);
        host_allocations.erase(found);
    }
    return CUDA_SUCCESS;
}

CUresult cuMemAdvise(CUdeviceptr device, std::size_t bytes, int advice, CUdevice destination) {
    if (destination != 0 && destination != -1) return CUDA_ERROR_INVALID_VALUE;
    bool host_side = false;
    const Managed* item = managed_span(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(device)), bytes, host_side);
    if (!item) {
        try {
            require_range(device, bytes);
        } catch (const std::exception&) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        return CUDA_SUCCESS;
    }
    auto& stored = managed_by_host[item->host];
    if (advice == 1) stored.read_mostly = 1;
    else if (advice == 2) stored.read_mostly = 0;
    else if (advice == 3) stored.preferred = destination;
    else if (advice == 4) stored.preferred = -2;
    else if (advice == 5) stored.accessed_by = destination;
    else if (advice == 6) stored.accessed_by = -2;
    else return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* num_blocks, CUfunction function, int block_size, std::size_t dynamic_smem, unsigned) {
    return cuOccupancyMaxActiveBlocksPerMultiprocessor(num_blocks, function, block_size, dynamic_smem);
}

CUresult cuFuncSetCacheConfig(CUfunction function, int config) {
    if (!functions.count(function) || config < 0 || config > 3) return CUDA_ERROR_INVALID_VALUE;
    cache_config = config;
    return CUDA_SUCCESS;
}

CUresult cuStreamAddCallback(CUstream stream, CUstreamCallback callback, void* user, unsigned flags) {
    if (!callback || flags != 0 || !known_stream(stream)) return CUDA_ERROR_INVALID_VALUE;
    callback(stream, CUDA_SUCCESS, user);
    return CUDA_SUCCESS;
}

cudaError_t cudaHostRegister(void* host, std::size_t bytes, unsigned flags) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuMemHostRegister(host, bytes, flags) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaHostUnregister(void* host) {
    return remember(cuMemHostUnregister(host) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaFuncSetCacheConfig(const void* function, int config) {
    if (!function || kernels.find(function) == kernels.end() || config < 0 || config > 3)
        return remember(cudaErrorInvalidValue);
    cache_config = config;
    return cudaSuccess;
}

CUresult cuArray3DCreate(CUarray* array, const CUDA_ARRAY3D_DESCRIPTOR* desc) {
    if (!array || !desc || !desc->Width || !context_created) return CUDA_ERROR_INVALID_VALUE;
    unsigned elem = array_elem_bytes(desc->Format, desc->NumChannels);
    std::size_t height = desc->Height ? desc->Height : 1;
    std::size_t depth = desc->Depth ? desc->Depth : 1;
    if (desc->Width > (~std::size_t(0)) / height) return CUDA_ERROR_INVALID_VALUE;
    std::size_t plane = desc->Width * height;
    if (plane > (~std::size_t(0)) / depth || plane * depth > (~std::size_t(0)) / elem)
        return CUDA_ERROR_INVALID_VALUE;
    auto* handle = new CudaArray;
    handle->width = desc->Width;
    handle->height = height;
    handle->depth = depth;
    handle->elem = elem;
    handle->bytes.assign(plane * depth * elem, 0);
    arrays[handle] = CudaArray{};
    *array = handle;
    return CUDA_SUCCESS;
}

CUresult cuArray3DGetDescriptor(CUDA_ARRAY3D_DESCRIPTOR* desc, CUarray array) {
    if (!desc || !arrays.count(array)) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<CudaArray*>(array);
    desc->Width = stored->width;
    desc->Height = stored->height == 1 ? 0 : stored->height;
    desc->Depth = stored->depth == 1 ? 0 : stored->depth;
    desc->Format = stored->elem == 1 ? 1u : stored->elem == 2 ? 2u : 3u;
    desc->NumChannels = 1;
    desc->Flags = 0;
    return CUDA_SUCCESS;
}

CUresult cuMemcpy3D(const CUDA_MEMCPY3D* copy) {
    if (!copy || !copy->WidthInBytes || !copy->Height || !copy->Depth) return CUDA_ERROR_INVALID_VALUE;
    std::size_t src_pitch = copy->srcPitch ? copy->srcPitch : copy->WidthInBytes;
    std::size_t dst_pitch = copy->dstPitch ? copy->dstPitch : copy->WidthInBytes;
    std::size_t src_height = copy->srcHeight ? copy->srcHeight : copy->Height;
    std::size_t dst_height = copy->dstHeight ? copy->dstHeight : copy->Height;
    if (src_pitch < copy->WidthInBytes || dst_pitch < copy->WidthInBytes) return CUDA_ERROR_INVALID_VALUE;
    std::vector<std::uint8_t> row(copy->WidthInBytes);
    for (std::size_t z = 0; z < copy->Depth; ++z) {
        for (std::size_t y = 0; y < copy->Height; ++y) {
            if (!copy_region(copy->srcMemoryType, copy->srcHost, copy->srcDevice, copy->srcArray,
                             copy->srcXInBytes, copy->srcY + y, copy->srcZ + z, src_pitch, src_height,
                             row.data(), copy->WidthInBytes, false))
                return CUDA_ERROR_INVALID_VALUE;
            if (!copy_region(copy->dstMemoryType, copy->dstHost, copy->dstDevice, copy->dstArray,
                             copy->dstXInBytes, copy->dstY + y, copy->dstZ + z, dst_pitch, dst_height,
                             row.data(), copy->WidthInBytes, true))
                return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return CUDA_SUCCESS;
}

CUresult cuMemcpy3DAsync(const CUDA_MEMCPY3D* copy, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpy3D(copy);
}

CUresult cuMemsetD2D16(CUdeviceptr device, std::size_t pitch, unsigned short value, std::size_t width, std::size_t height) {
    if (!width || !height || pitch < width * 2 || pitch % 2) return CUDA_ERROR_INVALID_VALUE;
    for (std::size_t row = 0; row < height; ++row) {
        CUresult filled = cuMemsetD16(device + row * pitch, value, width);
        if (filled != CUDA_SUCCESS) return filled;
    }
    return CUDA_SUCCESS;
}

CUresult cuPointerGetAttributes(unsigned count, int* attributes, void** data, CUdeviceptr pointer) {
    if (!count || !attributes || !data) return CUDA_ERROR_INVALID_VALUE;
    for (unsigned i = 0; i < count; ++i) {
        if (!data[i]) return CUDA_ERROR_INVALID_VALUE;
        if (cuPointerGetAttribute(data[i], attributes[i], pointer) != CUDA_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

CUresult cuCtxAttach(CUcontext* context, unsigned) {
    if (!context || !current_context) return CUDA_ERROR_INVALID_VALUE;
    *context = current_context;
    return CUDA_SUCCESS;
}

CUresult cuCtxDetach(CUcontext context) {
    if (!context || context != current_context) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUresult cuDeviceCanAccessPeer(int* can_access, CUdevice device, CUdevice peer) {
    if (!can_access || device != 0 || peer != 0) return CUDA_ERROR_INVALID_VALUE;
    *can_access = 0;
    return CUDA_SUCCESS;
}

cudaError_t cudaGetTextureAlignmentOffset(std::size_t* offset, const void* texref) {
    if (!offset || !texref) return remember(cudaErrorInvalidValue);
    *offset = 0;
    return cudaSuccess;
}

std::size_t mip_extent(std::size_t base, unsigned level) {
    if (!base) return 0;
    std::size_t value = base >> level;
    return value ? value : 1;
}

unsigned mip_limit(const CUDA_ARRAY3D_DESCRIPTOR& desc) {
    std::size_t extent = std::max(desc.Width, std::max(desc.Height, desc.Depth));
    unsigned levels = 1;
    while (extent > 1) {
        extent >>= 1;
        ++levels;
    }
    return levels;
}

CUresult cuMipmappedArrayCreate(CUmipmappedArray* array, const CUDA_ARRAY3D_DESCRIPTOR* desc, unsigned levels) {
    if (!array || !desc || !desc->Width || !context_created) return CUDA_ERROR_INVALID_VALUE;
    unsigned limit = mip_limit(*desc);
    if (!levels) levels = 1;
    if (levels > limit) levels = limit;
    auto* handle = new Mipmap;
    handle->desc = *desc;
    for (unsigned level = 0; level < levels; ++level) {
        CUDA_ARRAY3D_DESCRIPTOR level_desc = *desc;
        level_desc.Width = mip_extent(desc->Width, level);
        level_desc.Height = mip_extent(desc->Height, level);
        level_desc.Depth = mip_extent(desc->Depth, level);
        CUarray created = nullptr;
        if (cuArray3DCreate(&created, &level_desc) != CUDA_SUCCESS) {
            for (CUarray existing : handle->levels) {
                mip_levels.erase(existing);
                cudaFreeArray(existing);
            }
            delete handle;
            return CUDA_ERROR_INVALID_VALUE;
        }
        mip_levels.insert(created);
        handle->levels.push_back(created);
    }
    mipmaps[handle] = Mipmap{};
    *array = handle;
    return CUDA_SUCCESS;
}

CUresult cuMipmappedArrayGetLevel(CUarray* level, CUmipmappedArray array, unsigned index) {
    auto found = mipmaps.find(array);
    if (!level || found == mipmaps.end()) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<Mipmap*>(array);
    if (index >= stored->levels.size()) return CUDA_ERROR_INVALID_VALUE;
    *level = stored->levels[index];
    return CUDA_SUCCESS;
}

CUresult cuMipmappedArrayDestroy(CUmipmappedArray array) {
    auto found = mipmaps.find(array);
    if (found == mipmaps.end()) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<Mipmap*>(array);
    for (CUarray level : stored->levels) {
        mip_levels.erase(level);
        cudaFreeArray(level);
    }
    mipmaps.erase(found);
    delete stored;
    return CUDA_SUCCESS;
}

bool bind_texture_resource(const CUDA_RESOURCE_DESC& resource) {
    if (resource.resType == CU_RESOURCE_TYPE_ARRAY) {
        if (!arrays.count(resource.res.array.hArray)) return false;
        auto* stored = static_cast<CudaArray*>(resource.res.array.hArray);
        texture_bind = TextureBind{true, resource.res.array.hArray, 0, stored->bytes.size(), stored->elem,
                                   stored->width, stored->height, 0};
        texture_bound = true;
        return true;
    }
    if (resource.resType == CU_RESOURCE_TYPE_MIPMAPPED_ARRAY) {
        CUarray level = nullptr;
        if (cuMipmappedArrayGetLevel(&level, resource.res.mipmap.hMipmappedArray, 0) != CUDA_SUCCESS) return false;
        CUDA_RESOURCE_DESC array_desc{};
        array_desc.resType = CU_RESOURCE_TYPE_ARRAY;
        array_desc.res.array.hArray = level;
        return bind_texture_resource(array_desc);
    }
    if (resource.resType == CU_RESOURCE_TYPE_LINEAR) {
        unsigned elem = array_elem_bytes(resource.res.linear.format, resource.res.linear.numChannels);
        if (!elem || !resource.res.linear.sizeInBytes || resource.res.linear.sizeInBytes % elem) return false;
        try {
            require_range(resource.res.linear.devPtr, resource.res.linear.sizeInBytes);
        } catch (const std::exception&) {
            return false;
        }
        texture_bind = TextureBind{false, nullptr, resource.res.linear.devPtr, resource.res.linear.sizeInBytes, elem,
                                   resource.res.linear.sizeInBytes / elem, 1, 0};
        texture_bound = true;
        return true;
    }
    if (resource.resType == CU_RESOURCE_TYPE_PITCH2D) {
        unsigned elem = array_elem_bytes(resource.res.pitch2D.format, resource.res.pitch2D.numChannels);
        std::size_t row = resource.res.pitch2D.width * elem;
        if (!elem || !resource.res.pitch2D.width || !resource.res.pitch2D.height ||
            resource.res.pitch2D.pitchInBytes < row)
            return false;
        try {
            require_range(resource.res.pitch2D.devPtr,
                          (resource.res.pitch2D.height - 1) * resource.res.pitch2D.pitchInBytes + row);
        } catch (const std::exception&) {
            return false;
        }
        texture_bind = TextureBind{false, nullptr, resource.res.pitch2D.devPtr,
                                   resource.res.pitch2D.pitchInBytes * resource.res.pitch2D.height, elem,
                                   resource.res.pitch2D.width, resource.res.pitch2D.height,
                                   resource.res.pitch2D.pitchInBytes};
        texture_bound = true;
        return true;
    }
    return false;
}

CUresult cuTexObjectCreate(CUtexObject* object, const CUDA_RESOURCE_DESC* resource,
                           const CUDA_TEXTURE_DESC* texture, const CUDA_RESOURCE_VIEW_DESC* view) {
    if (!object || !resource || !texture || resource->flags || !context_created) return CUDA_ERROR_INVALID_VALUE;
    if (!bind_texture_resource(*resource)) return CUDA_ERROR_INVALID_VALUE;
    CUtexObject handle = next_handle++;
    TexObject stored{*resource, *texture, {}, false};
    if (view) {
        stored.view = *view;
        stored.has_view = true;
    }
    texobjects[handle] = stored;
    bound_texref = nullptr;
    bound_texobject = handle;
    *object = handle;
    return CUDA_SUCCESS;
}

CUresult cuTexObjectDestroy(CUtexObject object) {
    if (!texobjects.erase(object)) return CUDA_ERROR_INVALID_HANDLE;
    return CUDA_SUCCESS;
}

CUresult cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC* resource, CUtexObject object) {
    auto found = texobjects.find(object);
    if (!resource || found == texobjects.end()) return CUDA_ERROR_INVALID_VALUE;
    *resource = found->second.resource;
    return CUDA_SUCCESS;
}

CUresult cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC* texture, CUtexObject object) {
    auto found = texobjects.find(object);
    if (!texture || found == texobjects.end()) return CUDA_ERROR_INVALID_VALUE;
    *texture = found->second.texture;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetMipmapFilterMode(CUtexref texref, unsigned mode) {
    if (!texrefs.count(texref) || mode > 1) return CUDA_ERROR_INVALID_VALUE;
    texattrs[texref].mip_filter = mode;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetMipmapFilterMode(unsigned* mode, CUtexref texref) {
    if (!mode || !texrefs.count(texref)) return CUDA_ERROR_INVALID_VALUE;
    *mode = texattrs[texref].mip_filter;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetMipmapLevelBias(CUtexref texref, float bias) {
    if (!texrefs.count(texref)) return CUDA_ERROR_INVALID_VALUE;
    texattrs[texref].mip_bias = bias;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetMipmapLevelBias(float* bias, CUtexref texref) {
    if (!bias || !texrefs.count(texref)) return CUDA_ERROR_INVALID_VALUE;
    *bias = texattrs[texref].mip_bias;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetMipmapLevelClamp(CUtexref texref, float minimum, float maximum) {
    if (!texrefs.count(texref) || minimum > maximum) return CUDA_ERROR_INVALID_VALUE;
    texattrs[texref].mip_min = minimum;
    texattrs[texref].mip_max = maximum;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetMipmapLevelClamp(float* minimum, float* maximum, CUtexref texref) {
    if (!minimum || !maximum || !texrefs.count(texref)) return CUDA_ERROR_INVALID_VALUE;
    *minimum = texattrs[texref].mip_min;
    *maximum = texattrs[texref].mip_max;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetMaxAnisotropy(CUtexref texref, unsigned anisotropy) {
    if (!texrefs.count(texref) || !anisotropy) return CUDA_ERROR_INVALID_VALUE;
    texattrs[texref].anisotropy = anisotropy;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetMaxAnisotropy(int* anisotropy, CUtexref texref) {
    if (!anisotropy || !texrefs.count(texref)) return CUDA_ERROR_INVALID_VALUE;
    *anisotropy = static_cast<int>(texattrs[texref].anisotropy);
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetBorderColor(CUtexref texref, float* color) {
    if (!texrefs.count(texref) || !color) return CUDA_ERROR_INVALID_VALUE;
    for (int i = 0; i < 4; ++i) texattrs[texref].border[i] = color[i];
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetBorderColor(float* color, CUtexref texref) {
    if (!color || !texrefs.count(texref)) return CUDA_ERROR_INVALID_VALUE;
    for (int i = 0; i < 4; ++i) color[i] = texattrs[texref].border[i];
    return CUDA_SUCCESS;
}

CUresult cuSurfObjectCreate(CUsurfObject* object, const CUDA_RESOURCE_DESC* resource) {
    if (!object || !resource || resource->flags || resource->resType != CU_RESOURCE_TYPE_ARRAY ||
        !arrays.count(resource->res.array.hArray) || !context_created)
        return CUDA_ERROR_INVALID_VALUE;
    surface_array = resource->res.array.hArray;
    surface_bound = true;
    CUsurfObject handle = next_handle++;
    surfobjects[handle] = *resource;
    *object = handle;
    return CUDA_SUCCESS;
}

CUresult cuSurfObjectDestroy(CUsurfObject object) {
    if (!surfobjects.erase(object)) return CUDA_ERROR_INVALID_HANDLE;
    return CUDA_SUCCESS;
}

CUresult cuSurfObjectGetResourceDesc(CUDA_RESOURCE_DESC* resource, CUsurfObject object) {
    auto found = surfobjects.find(object);
    if (!resource || found == surfobjects.end()) return CUDA_ERROR_INVALID_VALUE;
    *resource = found->second;
    return CUDA_SUCCESS;
}

CUresult cuFuncSetBlockShape(CUfunction function, int x, int y, int z) {
    auto found = functions.find(function);
    if (found == functions.end() || x <= 0 || y <= 0 || z <= 0) return CUDA_ERROR_INVALID_VALUE;
    found->second.block[0] = static_cast<unsigned>(x);
    found->second.block[1] = static_cast<unsigned>(y);
    found->second.block[2] = static_cast<unsigned>(z);
    return CUDA_SUCCESS;
}

CUresult cuFuncSetSharedSize(CUfunction function, unsigned bytes) {
    auto found = functions.find(function);
    if (found == functions.end()) return CUDA_ERROR_INVALID_HANDLE;
    found->second.shared = bytes;
    return CUDA_SUCCESS;
}

CUresult cuParamSetSize(CUfunction function, unsigned bytes) {
    auto found = functions.find(function);
    if (found == functions.end()) return CUDA_ERROR_INVALID_HANDLE;
    found->second.packed.assign(bytes, 0);
    return CUDA_SUCCESS;
}

CUresult cuParamSetv(CUfunction function, int offset, void* data, unsigned bytes) {
    auto found = functions.find(function);
    if (found == functions.end() || offset < 0 || !data) return CUDA_ERROR_INVALID_VALUE;
    auto start = static_cast<std::size_t>(offset);
    if (start + bytes < start || start + bytes > found->second.packed.size()) return CUDA_ERROR_INVALID_VALUE;
    std::memcpy(found->second.packed.data() + start, data, bytes);
    return CUDA_SUCCESS;
}

CUresult cuParamSeti(CUfunction function, int offset, unsigned value) {
    return cuParamSetv(function, offset, &value, sizeof(value));
}

CUresult cuParamSetf(CUfunction function, int offset, float value) {
    return cuParamSetv(function, offset, &value, sizeof(value));
}

CUresult launch_packed(CUfunction function, unsigned grid_x, unsigned grid_y, unsigned grid_z, CUstream stream) {
    auto found = functions.find(function);
    if (found == functions.end()) return CUDA_ERROR_INVALID_HANDLE;
    std::vector<void*> params(found->second.params.size());
    std::size_t offset = 0;
    for (std::size_t i = 0; i < found->second.params.size(); ++i) {
        unsigned width = found->second.params[i].bytes ? found->second.params[i].bytes : 4;
        offset = (offset + width - 1) / width * width;
        if (offset + width > found->second.packed.size()) return CUDA_ERROR_INVALID_VALUE;
        params[i] = found->second.packed.data() + offset;
        offset += width;
    }
    return cuLaunchKernel(function, grid_x, grid_y, grid_z,
                          found->second.block[0], found->second.block[1], found->second.block[2],
                          found->second.shared, stream, params.empty() ? nullptr : params.data(), nullptr);
}

CUresult cuLaunch(CUfunction function) {
    return launch_packed(function, 1, 1, 1, nullptr);
}

CUresult cuLaunchGrid(CUfunction function, int grid_x, int grid_y) {
    if (grid_x <= 0 || grid_y <= 0) return CUDA_ERROR_INVALID_VALUE;
    return launch_packed(function, static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y), 1, nullptr);
}

CUresult cuLaunchGridAsync(CUfunction function, int grid_x, int grid_y, CUstream stream) {
    if (!known_stream(stream) || grid_x <= 0 || grid_y <= 0) return CUDA_ERROR_INVALID_VALUE;
    return launch_packed(function, static_cast<unsigned>(grid_x), static_cast<unsigned>(grid_y), 1, stream);
}

bool stream_value_ready(unsigned long long observed, unsigned long long value, unsigned flags) {
    if (flags == 1) return observed == value;
    if (flags == 2) return (observed & value) != 0;
    if (flags == 3) return (~(observed | value)) != 0;
    return static_cast<long long>(observed - value) >= 0;
}

CUresult write_stream_value(CUstream stream, CUdeviceptr address, unsigned long long value, unsigned bytes) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    try {
        require_range(address, bytes);
        for (unsigned i = 0; i < bytes; ++i)
            memory.global[address + i] = static_cast<std::uint8_t>(value >> (8 * i));
        return CUDA_SUCCESS;
    } catch (const std::exception& error) {
        return fail(error);
    }
}

CUresult wait_stream_value(CUstream stream, CUdeviceptr address, unsigned long long value, unsigned flags, unsigned bytes) {
    if (!known_stream(stream) || flags > 3) return CUDA_ERROR_INVALID_VALUE;
    try {
        require_range(address, bytes);
        unsigned long long observed = 0;
        for (unsigned i = 0; i < bytes; ++i) {
            auto found = memory.global.find(address + i);
            observed |= static_cast<unsigned long long>(found == memory.global.end() ? 0 : found->second) << (8 * i);
        }
        return stream_value_ready(observed, value, flags) ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
    } catch (const std::exception& error) {
        return fail(error);
    }
}

CUresult cuStreamWriteValue32(CUstream stream, CUdeviceptr address, unsigned value, unsigned) {
    return write_stream_value(stream, address, value, 4);
}

CUresult cuStreamWriteValue64(CUstream stream, CUdeviceptr address, unsigned long long value, unsigned) {
    return write_stream_value(stream, address, value, 8);
}

CUresult cuStreamWaitValue32(CUstream stream, CUdeviceptr address, unsigned value, unsigned flags) {
    return wait_stream_value(stream, address, value, flags, 4);
}

CUresult cuStreamWaitValue64(CUstream stream, CUdeviceptr address, unsigned long long value, unsigned flags) {
    return wait_stream_value(stream, address, value, flags, 8);
}

bool link_ptx(const void* data, std::size_t bytes, std::string& text) {
    if (!data || !bytes) return false;
    text.assign(static_cast<const char*>(data), bytes);
    return text.find(".version") != std::string::npos;
}

CUresult cuLinkCreate(unsigned, int*, void**, CUlinkState* state) {
    if (!state || !context_created) return CUDA_ERROR_INVALID_VALUE;
    auto* created = new LinkState;
    links[created] = LinkState{};
    *state = created;
    return CUDA_SUCCESS;
}

CUresult cuLinkAddData(CUlinkState state, CUjitInputType type, void* data, std::size_t bytes, const char*,
                       unsigned, int*, void**) {
    auto found = links.find(state);
    std::string text;
    if (found == links.end() || type != CU_JIT_INPUT_PTX || !link_ptx(data, bytes, text))
        return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<LinkState*>(state);
    if (!stored->image.empty()) stored->image.push_back('\n');
    stored->image += text;
    return CUDA_SUCCESS;
}

CUresult cuLinkAddFile(CUlinkState state, CUjitInputType type, const char* path,
                       unsigned option_count, int* options, void** values) {
    if (!path) return CUDA_ERROR_INVALID_VALUE;
    std::ifstream file(path, std::ios::binary);
    if (!file) return CUDA_ERROR_INVALID_VALUE;
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return cuLinkAddData(state, type, text.data(), text.size(), path, option_count, options, values);
}

CUresult cuLinkComplete(CUlinkState state, void** image, std::size_t* bytes) {
    auto found = links.find(state);
    if (found == links.end() || !image || !bytes) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<LinkState*>(state);
    if (stored->image.empty()) return CUDA_ERROR_INVALID_VALUE;
    *image = stored->image.data();
    *bytes = stored->image.size();
    return CUDA_SUCCESS;
}

CUresult cuLinkDestroy(CUlinkState state) {
    auto found = links.find(state);
    if (found == links.end()) return CUDA_ERROR_INVALID_VALUE;
    delete static_cast<LinkState*>(state);
    links.erase(found);
    return CUDA_SUCCESS;
}

CUresult cuMemcpyDtoA(CUarray array, std::size_t offset, CUdeviceptr device, std::size_t bytes) {
    if (!arrays.count(array) || !bytes) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<CudaArray*>(array);
    if (offset + bytes < offset || offset + bytes > stored->bytes.size()) return CUDA_ERROR_INVALID_VALUE;
    try {
        require_range(device, bytes);
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (std::size_t i = 0; i < bytes; ++i) {
        auto found = memory.global.find(device + i);
        if (found == memory.global.end()) return CUDA_ERROR_INVALID_VALUE;
        stored->bytes[offset + i] = found->second;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemcpyAtoD(CUdeviceptr device, CUarray array, std::size_t offset, std::size_t bytes) {
    if (!arrays.count(array) || !bytes) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<CudaArray*>(array);
    if (offset + bytes < offset || offset + bytes > stored->bytes.size()) return CUDA_ERROR_INVALID_VALUE;
    try {
        require_range(device, bytes);
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (std::size_t i = 0; i < bytes; ++i) memory.global[device + i] = stored->bytes[offset + i];
    return CUDA_SUCCESS;
}

CUresult cuMemcpyAtoA(CUarray dst, std::size_t dst_offset, CUarray src, std::size_t src_offset, std::size_t bytes) {
    if (!arrays.count(dst) || !arrays.count(src) || !bytes) return CUDA_ERROR_INVALID_VALUE;
    auto* out = static_cast<CudaArray*>(dst);
    auto* in = static_cast<CudaArray*>(src);
    if (dst_offset + bytes < dst_offset || src_offset + bytes < src_offset ||
        dst_offset + bytes > out->bytes.size() || src_offset + bytes > in->bytes.size())
        return CUDA_ERROR_INVALID_VALUE;
    for (std::size_t i = 0; i < bytes; ++i) out->bytes[dst_offset + i] = in->bytes[src_offset + i];
    return CUDA_SUCCESS;
}

CUresult cuMemcpyHtoAAsync(CUarray array, std::size_t offset, const void* host, std::size_t bytes, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpyHtoA(array, offset, host, bytes);
}

CUresult cuMemcpyAtoHAsync(void* host, CUarray array, std::size_t offset, std::size_t bytes, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpyAtoH(host, array, offset, bytes);
}

CUresult cuMemcpy2DUnaligned(const CUDA_MEMCPY2D* copy) {
    return cuMemcpy2D(copy);
}

CUresult cuTexRefSetAddress2D(CUtexref texref, const CUDA_ARRAY_DESCRIPTOR* desc, CUdeviceptr address, std::size_t pitch) {
    if (!texrefs.count(texref) || !desc || !desc->Width || !pitch) return CUDA_ERROR_INVALID_VALUE;
    unsigned elem = array_elem_bytes(desc->Format, desc->NumChannels);
    std::size_t height = desc->Height ? desc->Height : 1;
    if (!elem || pitch < desc->Width * elem) return CUDA_ERROR_INVALID_VALUE;
    try {
        require_range(address, (height - 1) * pitch + desc->Width * elem);
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    texture_bind = TextureBind{false, nullptr, address, pitch * height, elem, desc->Width, height, pitch};
    texture_bound = true;
    texrefs[texref] = texture_bind;
    return CUDA_SUCCESS;
}

CUresult cuTexRefSetMipmappedArray(CUtexref texref, CUmipmappedArray array, unsigned) {
    CUarray level = nullptr;
    if (cuMipmappedArrayGetLevel(&level, array, 0) != CUDA_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
    CUresult bound = cuTexRefSetArray(texref, level, 0);
    if (bound != CUDA_SUCCESS) return bound;
    texrefs[texref].mipmap = array;
    if (texture_bind.array == level) texture_bind.mipmap = array;
    return CUDA_SUCCESS;
}

CUresult cuTexRefGetMipmappedArray(CUmipmappedArray* array, CUtexref texref) {
    auto found = texrefs.find(texref);
    if (!array || found == texrefs.end() || !found->second.mipmap) return CUDA_ERROR_INVALID_VALUE;
    *array = found->second.mipmap;
    return CUDA_SUCCESS;
}

CUresult cuParamSetTexRef(CUfunction function, int texunit, CUtexref texref) {
    auto found = texrefs.find(texref);
    if (!functions.count(function) || texunit < 0 || found == texrefs.end()) return CUDA_ERROR_INVALID_VALUE;
    texture_bind = found->second;
    texture_bound = true;
    bound_texref = texref;
    bound_texobject = 0;
    return CUDA_SUCCESS;
}

CUresult cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER* copy) {
    if (!copy) return CUDA_ERROR_INVALID_VALUE;
    CUDA_MEMCPY3D local{};
    local.srcXInBytes = copy->srcXInBytes;
    local.srcY = copy->srcY;
    local.srcZ = copy->srcZ;
    local.srcLOD = copy->srcLOD;
    local.srcMemoryType = copy->srcMemoryType;
    local.srcHost = copy->srcHost;
    local.srcDevice = copy->srcDevice;
    local.srcArray = copy->srcArray;
    local.srcPitch = copy->srcPitch;
    local.srcHeight = copy->srcHeight;
    local.dstXInBytes = copy->dstXInBytes;
    local.dstY = copy->dstY;
    local.dstZ = copy->dstZ;
    local.dstLOD = copy->dstLOD;
    local.dstMemoryType = copy->dstMemoryType;
    local.dstHost = copy->dstHost;
    local.dstDevice = copy->dstDevice;
    local.dstArray = copy->dstArray;
    local.dstPitch = copy->dstPitch;
    local.dstHeight = copy->dstHeight;
    local.WidthInBytes = copy->WidthInBytes;
    local.Height = copy->Height;
    local.Depth = copy->Depth;
    return cuMemcpy3D(&local);
}

CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER* copy, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpy3DPeer(copy);
}

CUresult cuSurfRefGetArray(CUarray* array, CUsurfref) {
    if (!array || !surface_bound || !surface_array) return CUDA_ERROR_INVALID_VALUE;
    *array = surface_array;
    return CUDA_SUCCESS;
}

CUresult cuOccupancyMaxPotentialBlockSize(int* min_grid, int* block_size, CUfunction function,
                                          std::size_t dynamic_smem, int block_limit) {
    if (!min_grid || !block_size) return CUDA_ERROR_INVALID_VALUE;
    int limit = block_limit > 0 ? block_limit : kMaxThreadsPerBlock;
    if (limit > kMaxThreadsPerBlock) limit = kMaxThreadsPerBlock;
    int best_blocks = -1;
    int best_size = 0;
    for (int size = (limit / kWarpSize) * kWarpSize; size >= kWarpSize; size -= kWarpSize) {
        int blocks = 0;
        if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, function, size, dynamic_smem) != CUDA_SUCCESS)
            return CUDA_ERROR_INVALID_VALUE;
        if (blocks > best_blocks) {
            best_blocks = blocks;
            best_size = size;
        }
    }
    if (best_blocks <= 0 || best_size == 0) return CUDA_ERROR_INVALID_VALUE;
    try {
        *min_grid = device_config().sms * best_blocks;
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *block_size = best_size;
    return CUDA_SUCCESS;
}

cudaError_t cudaConfigureCall(dim3 grid, dim3 block, std::size_t shared_bytes, cudaStream_t stream) {
    if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z || ensure_runtime() != cudaSuccess)
        return remember(cudaErrorInvalidValue);
    if (stream && !known_stream(stream)) return remember(cudaErrorInvalidValue);
    launch_stack.push_back(LaunchConfig{grid, block, shared_bytes, stream, {}});
    return cudaSuccess;
}

cudaError_t cudaSetupArgument(const void* argument, std::size_t bytes, std::size_t offset) {
    if (!argument || !bytes || launch_stack.empty()) return remember(cudaErrorInvalidValue);
    LaunchArgument stored;
    stored.offset = offset;
    stored.bytes.resize(bytes);
    std::memcpy(stored.bytes.data(), argument, bytes);
    launch_stack.back().arguments.push_back(std::move(stored));
    return cudaSuccess;
}

cudaError_t cudaLaunch(const void* function) {
    if (launch_stack.empty()) return remember(cudaErrorInvalidValue);
    LaunchConfig config = std::move(launch_stack.back());
    launch_stack.pop_back();
    std::sort(config.arguments.begin(), config.arguments.end(),
              [](const LaunchArgument& left, const LaunchArgument& right) { return left.offset < right.offset; });
    std::vector<void*> args;
    for (auto& argument : config.arguments) args.push_back(argument.bytes.data());
    return cudaLaunchKernel(function, config.grid, config.block, args.empty() ? nullptr : args.data(),
                            config.shared, config.stream);
}

cudaError_t cudaGetErrorName(cudaError_t error, const char** name) {
    if (!name) return remember(cudaErrorInvalidValue);
    if (error == cudaSuccess) *name = "cudaSuccess";
    else if (error == cudaErrorInvalidValue) *name = "cudaErrorInvalidValue";
    else if (error == cudaErrorNotReady) *name = "cudaErrorNotReady";
    else *name = "cudaErrorUnknown";
    return cudaSuccess;
}

cudaError_t cudaGetErrorString(cudaError_t error, const char** text) {
    if (!text) return remember(cudaErrorInvalidValue);
    if (error == cudaSuccess) *text = "no error";
    else if (error == cudaErrorInvalidValue) *text = "invalid argument";
    else if (error == cudaErrorNotReady) *text = "device not ready";
    else *text = "unknown error";
    return cudaSuccess;
}

bool copy_array_rows(cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                     void* host, CUdeviceptr device, std::size_t pitch, std::size_t width, std::size_t height,
                     bool host_side, bool write_array) {
    auto found = arrays.find(array);
    if (found == arrays.end() || !width || !height) return false;
    auto* stored = static_cast<CudaArray*>(array);
    std::size_t row_pitch = pitch ? pitch : width;
    if (row_pitch < width) return false;
    for (std::size_t row = 0; row < height; ++row) {
        std::size_t at = ((height_offset + row) * stored->width) * stored->elem + width_offset;
        if (at + width < at || at + width > stored->bytes.size()) return false;
        if (host_side) {
            auto* bytes = static_cast<std::uint8_t*>(host) + row * row_pitch;
            if (!bytes) return false;
            for (std::size_t i = 0; i < width; ++i) {
                if (write_array) stored->bytes[at + i] = bytes[i];
                else bytes[i] = stored->bytes[at + i];
            }
        } else {
            try {
                require_range(device + row * row_pitch, width);
            } catch (const std::exception&) {
                return false;
            }
            for (std::size_t i = 0; i < width; ++i) {
                if (write_array) {
                    auto byte = memory.global.find(device + row * row_pitch + i);
                    if (byte == memory.global.end()) return false;
                    stored->bytes[at + i] = byte->second;
                } else {
                    memory.global[device + row * row_pitch + i] = stored->bytes[at + i];
                }
            }
        }
    }
    return true;
}

cudaError_t cudaMemcpy2DToArray(cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                const void* src, std::size_t pitch, std::size_t width, std::size_t height,
                                cudaMemcpyKind kind) {
    bool host_side = kind == cudaMemcpyHostToDevice;
    if (!src || (!host_side && kind != cudaMemcpyDeviceToDevice)) return remember(cudaErrorInvalidValue);
    if (!copy_array_rows(array, width_offset, height_offset, const_cast<void*>(src), device_address(src),
                         pitch, width, height, host_side, true))
        return remember(cudaErrorInvalidValue);
    return cudaSuccess;
}

cudaError_t cudaMemcpy2DFromArray(void* dst, std::size_t pitch, cudaArray_t array,
                                  std::size_t width_offset, std::size_t height_offset,
                                  std::size_t width, std::size_t height, cudaMemcpyKind kind) {
    bool host_side = kind == cudaMemcpyDeviceToHost;
    if (!dst || (!host_side && kind != cudaMemcpyDeviceToDevice)) return remember(cudaErrorInvalidValue);
    if (!copy_array_rows(array, width_offset, height_offset, dst, device_address(dst),
                         pitch, width, height, host_side, false))
        return remember(cudaErrorInvalidValue);
    return cudaSuccess;
}

cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                     const void* src, std::size_t pitch, std::size_t width, std::size_t height,
                                     cudaMemcpyKind kind, cudaStream_t stream) {
    if (stream && !known_stream(stream)) return remember(cudaErrorInvalidValue);
    return cudaMemcpy2DToArray(array, width_offset, height_offset, src, pitch, width, height, kind);
}

cudaError_t cudaMemcpy2DFromArrayAsync(void* dst, std::size_t pitch, cudaArray_t array,
                                       std::size_t width_offset, std::size_t height_offset,
                                       std::size_t width, std::size_t height, cudaMemcpyKind kind,
                                       cudaStream_t stream) {
    if (stream && !known_stream(stream)) return remember(cudaErrorInvalidValue);
    return cudaMemcpy2DFromArray(dst, pitch, array, width_offset, height_offset, width, height, kind);
}

cudaError_t cudaCreateTextureObject(cudaTextureObject_t* object, const CUDA_RESOURCE_DESC* resource,
                                    const CUDA_TEXTURE_DESC* texture, const CUDA_RESOURCE_VIEW_DESC* view) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuTexObjectCreate(object, resource, texture, view) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaDestroyTextureObject(cudaTextureObject_t object) {
    return remember(cuTexObjectDestroy(object) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaProfilerStart() {
    return ensure_runtime() == cudaSuccess ? cudaSuccess : remember(cudaErrorInvalidValue);
}

cudaError_t cudaProfilerStop() {
    return cudaProfilerStart();
}

cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) {
    if ((!least && !greatest) || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    if (least) *least = 0;
    if (greatest) *greatest = 0;
    return cudaSuccess;
}

CUresult cuIpcGetMemHandle(CUipcMemHandle* handle, CUdeviceptr pointer) {
    if (!handle) return CUDA_ERROR_INVALID_VALUE;
    try {
        require_range(pointer, 1);
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    std::memset(handle->reserved, 0, CU_IPC_HANDLE_SIZE);
    std::memcpy(handle->reserved, &pointer, sizeof(pointer));
    return CUDA_SUCCESS;
}

CUresult cuIpcOpenMemHandle(CUdeviceptr* pointer, CUipcMemHandle handle, unsigned flags) {
    if (!pointer || (flags != 0 && flags != 1)) return CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr address = 0;
    std::memcpy(&address, handle.reserved, sizeof(address));
    try {
        require_range(address, 1);
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pointer = address;
    return CUDA_SUCCESS;
}

CUresult cuIpcCloseMemHandle(CUdeviceptr pointer) {
    try {
        require_range(pointer, 1);
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

CUresult cuIpcGetEventHandle(CUipcMemHandle* handle, CUevent event) {
    if (!handle || !events.count(event)) return CUDA_ERROR_INVALID_VALUE;
    std::memset(handle->reserved, 0, CU_IPC_HANDLE_SIZE);
    auto token = reinterpret_cast<std::uintptr_t>(event);
    std::memcpy(handle->reserved, &token, sizeof(token));
    return CUDA_SUCCESS;
}

CUresult cuIpcOpenEventHandle(CUevent* event, CUipcMemHandle handle) {
    if (!event) return CUDA_ERROR_INVALID_VALUE;
    std::uintptr_t token = 0;
    std::memcpy(&token, handle.reserved, sizeof(token));
    auto opened = reinterpret_cast<CUevent>(token);
    if (!events.count(opened)) return CUDA_ERROR_INVALID_VALUE;
    *event = opened;
    return CUDA_SUCCESS;
}

CUresult cuMemRangeGetAttribute(void* data, std::size_t data_bytes, CUmem_range_attribute attribute,
                                CUdeviceptr pointer, std::size_t bytes) {
    if (!data || !bytes) return CUDA_ERROR_INVALID_VALUE;
    bool host_side = false;
    const Managed* item = managed_span(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(pointer)), bytes, host_side);
    if (!item) return CUDA_ERROR_INVALID_VALUE;
    const Managed& stored = managed_by_host[item->host];
    if (attribute == CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY) {
        if (data_bytes != 4) return CUDA_ERROR_INVALID_VALUE;
        *static_cast<int*>(data) = stored.read_mostly;
        return CUDA_SUCCESS;
    }
    if (attribute == CU_MEM_RANGE_ATTRIBUTE_PREFERRED_LOCATION) {
        if (data_bytes != 4) return CUDA_ERROR_INVALID_VALUE;
        *static_cast<int*>(data) = stored.preferred;
        return CUDA_SUCCESS;
    }
    if (attribute == CU_MEM_RANGE_ATTRIBUTE_LAST_PREFETCH_LOCATION) {
        if (data_bytes != 4) return CUDA_ERROR_INVALID_VALUE;
        *static_cast<int*>(data) = stored.last_prefetch;
        return CUDA_SUCCESS;
    }
    if (attribute == CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY) {
        if (!data_bytes || data_bytes % 4) return CUDA_ERROR_INVALID_VALUE;
        auto* ids = static_cast<int*>(data);
        std::size_t slots = data_bytes / 4;
        for (std::size_t i = 0; i < slots; ++i) ids[i] = -2;
        if (stored.accessed_by != -2) ids[0] = stored.accessed_by;
        return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemRangeGetAttributes(void** data, std::size_t* data_bytes, CUmem_range_attribute* attributes,
                                 std::size_t count, CUdeviceptr pointer, std::size_t bytes) {
    if (!data || !data_bytes || !attributes || !count) return CUDA_ERROR_INVALID_VALUE;
    for (std::size_t i = 0; i < count; ++i) {
        CUresult queried = cuMemRangeGetAttribute(data[i], data_bytes[i], attributes[i], pointer, bytes);
        if (queried != CUDA_SUCCESS) return queried;
    }
    return CUDA_SUCCESS;
}

CUresult cuPointerSetAttribute(const void* value, int attribute, CUdeviceptr pointer) {
    if (!value || attribute != 6) return CUDA_ERROR_INVALID_VALUE;
    try {
        require_range(pointer, 1);
    } catch (const std::exception&) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

CUresult cuStreamAttachMemAsync(CUstream stream, CUdeviceptr pointer, std::size_t bytes, unsigned flags) {
    if (!known_stream(stream) || flags > 4) return CUDA_ERROR_INVALID_VALUE;
    bool host_side = false;
    if (!managed_span(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(pointer)), bytes ? bytes : 1, host_side))
        return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUresult cuStreamBatchMemOp(CUstream stream, unsigned count, CUstreamBatchMemOpParams* params, unsigned flags) {
    if (!known_stream(stream) || (count && !params) || flags) return CUDA_ERROR_INVALID_VALUE;
    for (unsigned i = 0; i < count; ++i) {
        CUresult result = CUDA_SUCCESS;
        if (params[i].operation == CU_STREAM_MEM_OP_WAIT_VALUE_32)
            result = cuStreamWaitValue32(stream, params[i].waitValue.address, params[i].waitValue.value, params[i].waitValue.flags);
        else if (params[i].operation == CU_STREAM_MEM_OP_WRITE_VALUE_32)
            result = cuStreamWriteValue32(stream, params[i].writeValue.address, params[i].writeValue.value, params[i].writeValue.flags);
        else if (params[i].operation == CU_STREAM_MEM_OP_WAIT_VALUE_64)
            result = cuStreamWaitValue64(stream, params[i].waitValue.address, params[i].waitValue.value64, params[i].waitValue.flags);
        else if (params[i].operation == CU_STREAM_MEM_OP_WRITE_VALUE_64)
            result = cuStreamWriteValue64(stream, params[i].writeValue.address, params[i].writeValue.value64, params[i].writeValue.flags);
        else if (params[i].operation != CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES)
            return CUDA_ERROR_INVALID_VALUE;
        if (result != CUDA_SUCCESS) return result;
    }
    return CUDA_SUCCESS;
}

CUresult cuMemcpyPeer(CUdeviceptr dst, CUcontext dst_context, CUdeviceptr src, CUcontext src_context, std::size_t bytes) {
    if (!dst_context || !src_context || dst_context != current_context || src_context != current_context)
        return CUDA_ERROR_INVALID_VALUE;
    return cuMemcpyDtoD(dst, src, bytes);
}

CUresult cuMemcpyPeerAsync(CUdeviceptr dst, CUcontext dst_context, CUdeviceptr src, CUcontext src_context,
                           std::size_t bytes, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemcpyPeer(dst, dst_context, src, src_context, bytes);
}

CUresult cuMemsetD2D8Async(CUdeviceptr device, std::size_t pitch, unsigned char value, std::size_t width,
                           std::size_t height, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemsetD2D8(device, pitch, value, width, height);
}

CUresult cuMemsetD2D16Async(CUdeviceptr device, std::size_t pitch, unsigned short value, std::size_t width,
                            std::size_t height, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemsetD2D16(device, pitch, value, width, height);
}

CUresult cuMemsetD2D32Async(CUdeviceptr device, std::size_t pitch, unsigned value, std::size_t width,
                            std::size_t height, CUstream stream) {
    if (!known_stream(stream)) return CUDA_ERROR_INVALID_HANDLE;
    return cuMemsetD2D32(device, pitch, value, width, height);
}

CUresult cuDeviceGetP2PAttribute(int* value, int attribute, CUdevice src, CUdevice dst) {
    if (!value || src != 0 || dst != 0 || attribute < 1 || attribute > 4) return CUDA_ERROR_INVALID_VALUE;
    *value = 0;
    return CUDA_SUCCESS;
}

CUresult cuCtxEnablePeerAccess(CUcontext peer, unsigned flags) {
    if (!peer || peer != current_context || flags) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuCtxDisablePeerAccess(CUcontext peer) {
    if (!peer || peer != current_context) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_ERROR_INVALID_VALUE;
}

cudaError_t cudaMemcpyToArrayAsync(cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                   const void* src, std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    if (stream && !known_stream(stream)) return remember(cudaErrorInvalidValue);
    return cudaMemcpyToArray(array, width_offset, height_offset, src, bytes, kind);
}

cudaError_t cudaMemcpyFromArrayAsync(void* dst, cudaArray_t array, std::size_t width_offset, std::size_t height_offset,
                                     std::size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    if (stream && !known_stream(stream)) return remember(cudaErrorInvalidValue);
    return cudaMemcpyFromArray(dst, array, width_offset, height_offset, bytes, kind);
}

cudaError_t cudaMemcpyArrayToArray(cudaArray_t dst, std::size_t dst_width, std::size_t dst_height,
                                   cudaArray_t src, std::size_t src_width, std::size_t src_height,
                                   std::size_t bytes, cudaMemcpyKind kind) {
    if (kind != cudaMemcpyDeviceToDevice || !arrays.count(dst) || !arrays.count(src))
        return remember(cudaErrorInvalidValue);
    auto* out = static_cast<CudaArray*>(dst);
    auto* in = static_cast<CudaArray*>(src);
    std::size_t dst_offset = (dst_height * out->width + dst_width) * out->elem;
    std::size_t src_offset = (src_height * in->width + src_width) * in->elem;
    return remember(cuMemcpyAtoA(dst, dst_offset, src, src_offset, bytes) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaIpcGetMemHandle(CUipcMemHandle* handle, void* pointer) {
    if (!pointer || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuIpcGetMemHandle(handle, device_address(pointer)) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaIpcOpenMemHandle(void** pointer, CUipcMemHandle handle, unsigned flags) {
    if (!pointer || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    CUdeviceptr address = 0;
    if (cuIpcOpenMemHandle(&address, handle, flags) != CUDA_SUCCESS) return remember(cudaErrorInvalidValue);
    *pointer = reinterpret_cast<void*>(static_cast<std::uintptr_t>(address));
    return cudaSuccess;
}

cudaError_t cudaIpcCloseMemHandle(void* pointer) {
    if (!pointer) return remember(cudaErrorInvalidValue);
    return remember(cuIpcCloseMemHandle(device_address(pointer)) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

CUresult cuDeviceGetProperties(CUdevprop* properties, CUdevice device) {
    if (!properties || device != 0) return CUDA_ERROR_INVALID_VALUE;
    properties->maxThreadsPerBlock = 1024;
    properties->maxThreadsDim[0] = 1024;
    properties->maxThreadsDim[1] = 1024;
    properties->maxThreadsDim[2] = 64;
    properties->maxGridSize[0] = 2147483647;
    properties->maxGridSize[1] = 65535;
    properties->maxGridSize[2] = 65535;
    properties->sharedMemPerBlock = 48 * 1024;
    properties->totalConstantMemory = 64 * 1024;
    properties->SIMDWidth = 32;
    properties->memPitch = 2147483647;
    properties->regsPerBlock = 65536;
    properties->clockRate = 1000000;
    properties->textureAlign = 256;
    return CUDA_SUCCESS;
}

CUresult cuTexObjectGetResourceViewDesc(CUDA_RESOURCE_VIEW_DESC* view, CUtexObject object) {
    auto found = texobjects.find(object);
    if (!view || found == texobjects.end() || !found->second.has_view) return CUDA_ERROR_INVALID_VALUE;
    *view = found->second.view;
    return CUDA_SUCCESS;
}

CUresult cuFuncSetSharedMemConfig(CUfunction function, int config) {
    if (!functions.count(function) || config < 0 || config > 2) return CUDA_ERROR_INVALID_VALUE;
    shared_mem_config = config;
    return CUDA_SUCCESS;
}

CUresult cuProfilerStart() {
    return context_created ? CUDA_SUCCESS : CUDA_ERROR_NOT_INITIALIZED;
}

CUresult cuProfilerStop() {
    return cuProfilerStart();
}

CUresult cuProfilerInitialize(const char* config, const char* output, int mode) {
    if (!config || !output || mode < 0) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(int* min_grid, int* block_size, CUfunction function,
                                                   std::size_t dynamic_smem, int block_limit, unsigned flags) {
    if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
    return cuOccupancyMaxPotentialBlockSize(min_grid, block_size, function, dynamic_smem, block_limit);
}

CUresult register_gl_buffer(CUgraphicsResource* resource, unsigned buffer, unsigned flags) {
    if (!resource || !context_created || flags > 4) return CUDA_ERROR_INVALID_VALUE;
    if (gl_buffers.count(buffer)) return CUDA_ERROR_INVALID_VALUE;
    CUdeviceptr pointer = 0;
    if (cuMemAlloc(&pointer, 4096) != CUDA_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
    auto* created = new GraphicsResource;
    created->pointer = pointer;
    created->bytes = 4096;
    created->flags = flags;
    created->buffer = buffer;
    graphics[created] = *created;
    gl_buffers[buffer] = created;
    *resource = created;
    return CUDA_SUCCESS;
}

CUresult cuGraphicsGLRegisterBuffer(CUgraphicsResource* resource, unsigned buffer, unsigned flags) {
    return register_gl_buffer(resource, buffer, flags);
}

CUresult cuGraphicsUnregisterResource(CUgraphicsResource resource) {
    auto found = graphics.find(resource);
    if (found == graphics.end()) return CUDA_ERROR_INVALID_VALUE;
    auto* stored = static_cast<GraphicsResource*>(resource);
    if (stored->mapped) return CUDA_ERROR_INVALID_VALUE;
    gl_buffers.erase(stored->buffer);
    if (stored->pointer) cuMemFree(stored->pointer);
    graphics.erase(found);
    delete stored;
    return CUDA_SUCCESS;
}

CUresult cuGraphicsResourceSetMapFlags(CUgraphicsResource resource, unsigned flags) {
    auto found = graphics.find(resource);
    if (found == graphics.end() || flags > 2) return CUDA_ERROR_INVALID_VALUE;
    static_cast<GraphicsResource*>(resource)->flags = flags;
    found->second.flags = flags;
    return CUDA_SUCCESS;
}

CUresult cuGraphicsMapResources(unsigned count, CUgraphicsResource* resources, CUstream stream) {
    if (!known_stream(stream) || (count && !resources)) return CUDA_ERROR_INVALID_VALUE;
    for (unsigned i = 0; i < count; ++i) {
        if (!graphics.count(resources[i])) return CUDA_ERROR_INVALID_VALUE;
        static_cast<GraphicsResource*>(resources[i])->mapped = true;
        graphics[resources[i]].mapped = true;
    }
    return CUDA_SUCCESS;
}

CUresult cuGraphicsUnmapResources(unsigned count, CUgraphicsResource* resources, CUstream stream) {
    if (!known_stream(stream) || (count && !resources)) return CUDA_ERROR_INVALID_VALUE;
    for (unsigned i = 0; i < count; ++i) {
        if (!graphics.count(resources[i]) || !static_cast<GraphicsResource*>(resources[i])->mapped)
            return CUDA_ERROR_INVALID_VALUE;
        static_cast<GraphicsResource*>(resources[i])->mapped = false;
        graphics[resources[i]].mapped = false;
    }
    return CUDA_SUCCESS;
}

CUresult cuGraphicsResourceGetMappedPointer(CUdeviceptr* pointer, std::size_t* bytes, CUgraphicsResource resource) {
    auto found = graphics.find(resource);
    if (!pointer || found == graphics.end() || !static_cast<GraphicsResource*>(resource)->mapped)
        return CUDA_ERROR_INVALID_VALUE;
    *pointer = static_cast<GraphicsResource*>(resource)->pointer;
    if (bytes) *bytes = static_cast<GraphicsResource*>(resource)->bytes;
    return CUDA_SUCCESS;
}

cudaError_t cudaGetChannelDesc(cudaChannelFormatDesc* desc, cudaArray_t array) {
    if (!desc || !arrays.count(array)) return remember(cudaErrorInvalidValue);
    auto* stored = static_cast<CudaArray*>(array);
    *desc = cudaCreateChannelDesc(static_cast<int>(stored->elem * 8), 0, 0, 0, 0);
    return cudaSuccess;
}

cudaError_t cudaGetTextureReference(const void** texref, const void* symbol) {
    if (!texref || !symbol || ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    *texref = symbol;
    return cudaSuccess;
}

cudaError_t cudaMemcpy2DArrayToArray(cudaArray_t dst, std::size_t dst_width, std::size_t dst_height,
                                     cudaArray_t src, std::size_t src_width, std::size_t src_height,
                                     std::size_t width, std::size_t height, cudaMemcpyKind kind) {
    if (kind != cudaMemcpyDeviceToDevice || !width || !height || !arrays.count(dst) || !arrays.count(src))
        return remember(cudaErrorInvalidValue);
    auto* out = static_cast<CudaArray*>(dst);
    auto* in = static_cast<CudaArray*>(src);
    for (std::size_t row = 0; row < height; ++row) {
        std::size_t dst_offset = ((dst_height + row) * out->width + dst_width) * out->elem;
        std::size_t src_offset = ((src_height + row) * in->width + src_width) * in->elem;
        if (cuMemcpyAtoA(dst, dst_offset, src, src_offset, width) != CUDA_SUCCESS)
            return remember(cudaErrorInvalidValue);
    }
    return cudaSuccess;
}

cudaError_t cudaGLRegisterBufferObject(unsigned buffer) {
    CUgraphicsResource resource = nullptr;
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(register_gl_buffer(&resource, buffer, 0) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGLMapBufferObject(void** pointer, unsigned buffer) {
    auto found = gl_buffers.find(buffer);
    if (!pointer || found == gl_buffers.end()) return remember(cudaErrorInvalidValue);
    CUgraphicsResource resource = found->second;
    if (cuGraphicsMapResources(1, &resource, nullptr) != CUDA_SUCCESS) return remember(cudaErrorInvalidValue);
    CUdeviceptr address = 0;
    if (cuGraphicsResourceGetMappedPointer(&address, nullptr, resource) != CUDA_SUCCESS)
        return remember(cudaErrorInvalidValue);
    *pointer = reinterpret_cast<void*>(static_cast<std::uintptr_t>(address));
    return cudaSuccess;
}

cudaError_t cudaGLUnmapBufferObject(unsigned buffer) {
    auto found = gl_buffers.find(buffer);
    if (found == gl_buffers.end()) return remember(cudaErrorInvalidValue);
    CUgraphicsResource resource = found->second;
    return remember(cuGraphicsUnmapResources(1, &resource, nullptr) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGLUnregisterBufferObject(unsigned buffer) {
    auto found = gl_buffers.find(buffer);
    if (found == gl_buffers.end()) return remember(cudaErrorInvalidValue);
    return remember(cuGraphicsUnregisterResource(found->second) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphicsGLRegisterBuffer(CUgraphicsResource* resource, unsigned buffer, unsigned flags) {
    if (ensure_runtime() != cudaSuccess) return remember(cudaErrorInvalidValue);
    return remember(cuGraphicsGLRegisterBuffer(resource, buffer, flags) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphicsMapResources(int count, CUgraphicsResource* resources, cudaStream_t stream) {
    if (count < 0) return remember(cudaErrorInvalidValue);
    return remember(cuGraphicsMapResources(static_cast<unsigned>(count), resources, stream) == CUDA_SUCCESS
                    ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphicsUnmapResources(int count, CUgraphicsResource* resources, cudaStream_t stream) {
    if (count < 0) return remember(cudaErrorInvalidValue);
    return remember(cuGraphicsUnmapResources(static_cast<unsigned>(count), resources, stream) == CUDA_SUCCESS
                    ? cudaSuccess : cudaErrorInvalidValue);
}

cudaError_t cudaGraphicsResourceGetMappedPointer(void** pointer, std::size_t* bytes, CUgraphicsResource resource) {
    if (!pointer) return remember(cudaErrorInvalidValue);
    CUdeviceptr address = 0;
    if (cuGraphicsResourceGetMappedPointer(&address, bytes, resource) != CUDA_SUCCESS)
        return remember(cudaErrorInvalidValue);
    *pointer = reinterpret_cast<void*>(static_cast<std::uintptr_t>(address));
    return cudaSuccess;
}

cudaError_t cudaGraphicsUnregisterResource(CUgraphicsResource resource) {
    return remember(cuGraphicsUnregisterResource(resource) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

namespace {
void* export_table[4] = {reinterpret_cast<void*>(static_cast<std::uintptr_t>(3)), nullptr, nullptr, nullptr};
}

CUresult cuGetExportTable(const void** table, const CUuuid* uuid) {
    if (!table || !uuid) return CUDA_ERROR_INVALID_VALUE;
    *table = export_table;
    return CUDA_SUCCESS;
}

cudaError_t cudaGetExportTable(const void** table, const CUuuid* uuid) {
    return remember(cuGetExportTable(table, uuid) == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue);
}

CUresult cuMemcpyHtoD_v2(CUdeviceptr device, const void* host, std::size_t bytes) {
    return cuMemcpyHtoD(device, host, bytes);
}

CUresult cuMemcpyDtoH_v2(void* host, CUdeviceptr device, std::size_t bytes) {
    return cuMemcpyDtoH(host, device, bytes);
}

CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes) {
    return cuMemcpyDtoD(dst, src, bytes);
}

CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D* copy) {
    return cuMemcpy2D(copy);
}

CUresult cuMemsetD8_v2(CUdeviceptr device, unsigned char value, std::size_t bytes) {
    return cuMemsetD8(device, value, bytes);
}

CUresult cuMemsetD32_v2(CUdeviceptr device, unsigned value, std::size_t count) {
    return cuMemsetD32(device, value, count);
}

cudaError_t cudaSetValidDevices(int* devices, int count) {
    if (count < 0 || (count > 0 && !devices)) return remember(cudaErrorInvalidValue);
    for (int i = 0; i < count; ++i) {
        if (devices[i] != 0) return remember(cudaErrorInvalidValue);
    }
    return remember(cudaSuccess);
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr device, const void* host, std::size_t bytes, CUstream stream) {
    return cuMemcpyHtoDAsync(device, host, bytes, stream);
}
CUresult cuMemcpyDtoHAsync_v2(void* host, CUdeviceptr device, std::size_t bytes, CUstream stream) {
    return cuMemcpyDtoHAsync(host, device, bytes, stream);
}
CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream) {
    return cuMemcpyDtoDAsync(dst, src, bytes, stream);
}
CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D* copy, CUstream stream) {
    return cuMemcpy2DAsync(copy, stream);
}
CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D* copy) { return cuMemcpy3D(copy); }
CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D* copy, CUstream stream) { return cuMemcpy3DAsync(copy, stream); }
CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D* copy) { return cuMemcpy2DUnaligned(copy); }
CUresult cuMemcpyHtoA_v2(CUarray array, std::size_t offset, const void* host, std::size_t bytes) {
    return cuMemcpyHtoA(array, offset, host, bytes);
}
CUresult cuMemcpyAtoH_v2(void* host, CUarray array, std::size_t offset, std::size_t bytes) {
    return cuMemcpyAtoH(host, array, offset, bytes);
}
CUresult cuMemcpyDtoA_v2(CUarray array, std::size_t offset, CUdeviceptr device, std::size_t bytes) {
    return cuMemcpyDtoA(array, offset, device, bytes);
}
CUresult cuMemcpyAtoD_v2(CUdeviceptr device, CUarray array, std::size_t offset, std::size_t bytes) {
    return cuMemcpyAtoD(device, array, offset, bytes);
}
CUresult cuMemcpyAtoA_v2(CUarray dst, std::size_t dst_offset, CUarray src, std::size_t src_offset, std::size_t bytes) {
    return cuMemcpyAtoA(dst, dst_offset, src, src_offset, bytes);
}
CUresult cuMemcpyHtoAAsync_v2(CUarray array, std::size_t offset, const void* host, std::size_t bytes, CUstream stream) {
    return cuMemcpyHtoAAsync(array, offset, host, bytes, stream);
}
CUresult cuMemcpyAtoHAsync_v2(void* host, CUarray array, std::size_t offset, std::size_t bytes, CUstream stream) {
    return cuMemcpyAtoHAsync(host, array, offset, bytes, stream);
}
CUresult cuMemsetD16_v2(CUdeviceptr device, unsigned short value, std::size_t count) {
    return cuMemsetD16(device, value, count);
}
CUresult cuMemsetD2D8_v2(CUdeviceptr device, std::size_t pitch, unsigned char value, std::size_t width, std::size_t height) {
    return cuMemsetD2D8(device, pitch, value, width, height);
}
CUresult cuMemsetD2D16_v2(CUdeviceptr device, std::size_t pitch, unsigned short value, std::size_t width, std::size_t height) {
    return cuMemsetD2D16(device, pitch, value, width, height);
}
CUresult cuMemsetD2D32_v2(CUdeviceptr device, std::size_t pitch, unsigned value, std::size_t width, std::size_t height) {
    return cuMemsetD2D32(device, pitch, value, width, height);
}
CUresult cuTexRefSetAddress2D_v2(CUtexref texref, const CUDA_ARRAY_DESCRIPTOR* desc, CUdeviceptr address, std::size_t pitch) {
    return cuTexRefSetAddress2D(texref, desc, address, pitch);
}
CUresult cuMemcpy_ptds(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes) { return cuMemcpy(dst, src, bytes); }
CUresult cuMemcpyPeer_ptds(CUdeviceptr dst, CUcontext dst_context, CUdeviceptr src, CUcontext src_context, std::size_t bytes) {
    return cuMemcpyPeer(dst, dst_context, src, src_context, bytes);
}
CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr device, const void* host, std::size_t bytes) {
    return cuMemcpyHtoD(device, host, bytes);
}
CUresult cuMemcpyDtoH_v2_ptds(void* host, CUdeviceptr device, std::size_t bytes) {
    return cuMemcpyDtoH(host, device, bytes);
}
CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes) {
    return cuMemcpyDtoD(dst, src, bytes);
}
CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D* copy) { return cuMemcpy3D(copy); }
CUresult cuMemsetD8_v2_ptds(CUdeviceptr device, unsigned char value, unsigned count) {
    return cuMemsetD8(device, value, count);
}
CUresult cuMemsetD16_v2_ptds(CUdeviceptr device, unsigned short value, unsigned count) {
    return cuMemsetD16(device, value, count);
}
CUresult cuMemsetD32_v2_ptds(CUdeviceptr device, unsigned value, unsigned count) {
    return cuMemsetD32(device, value, count);
}
CUresult cuMemsetD2D8_v2_ptds(CUdeviceptr device, unsigned pitch, unsigned char value, unsigned width, unsigned height) {
    return cuMemsetD2D8(device, pitch, value, width, height);
}
CUresult cuMemsetD2D16_v2_ptds(CUdeviceptr device, unsigned pitch, unsigned short value, unsigned width, unsigned height) {
    return cuMemsetD2D16(device, pitch, value, width, height);
}
CUresult cuMemsetD2D32_v2_ptds(CUdeviceptr device, unsigned pitch, unsigned value, unsigned width, unsigned height) {
    return cuMemsetD2D32(device, pitch, value, width, height);
}
CUresult cuMemcpyAsync_ptsz(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream) {
    return cuMemcpyAsync(dst, src, bytes, stream);
}
CUresult cuMemcpyPeerAsync_ptsz(CUdeviceptr dst, CUcontext dst_context, CUdeviceptr src, CUcontext src_context,
                               std::size_t bytes, CUstream stream) {
    return cuMemcpyPeerAsync(dst, dst_context, src, src_context, bytes, stream);
}
CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr device, const void* host, std::size_t bytes, CUstream stream) {
    return cuMemcpyHtoDAsync(device, host, bytes, stream);
}
CUresult cuMemcpyDtoHAsync_v2_ptsz(void* host, CUdeviceptr device, std::size_t bytes, CUstream stream) {
    return cuMemcpyDtoHAsync(host, device, bytes, stream);
}
CUresult cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream) {
    return cuMemcpyDtoDAsync(dst, src, bytes, stream);
}
CUresult cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D* copy, CUstream stream) {
    return cuMemcpy2DAsync(copy, stream);
}
CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D* copy, CUstream stream) {
    return cuMemcpy3DAsync(copy, stream);
}
CUresult cuMemcpyHtoAAsync_v2_ptsz(CUarray array, std::size_t offset, const void* host, std::size_t bytes, CUstream stream) {
    return cuMemcpyHtoAAsync(array, offset, host, bytes, stream);
}
CUresult cuMemcpyAtoHAsync_v2_ptsz(void* host, CUarray array, std::size_t offset, std::size_t bytes, CUstream stream) {
    return cuMemcpyAtoHAsync(host, array, offset, bytes, stream);
}
CUresult cuMemsetD8Async_ptsz(CUdeviceptr device, unsigned char value, std::size_t bytes, CUstream stream) {
    return cuMemsetD8Async(device, value, bytes, stream);
}
CUresult cuMemsetD2D8Async_ptsz(CUdeviceptr device, std::size_t pitch, unsigned char value, std::size_t width,
                               std::size_t height, CUstream stream) {
    return cuMemsetD2D8Async(device, pitch, value, width, height, stream);
}
CUresult cuLaunchKernel_ptsz(CUfunction function,
                             unsigned grid_x, unsigned grid_y, unsigned grid_z,
                             unsigned block_x, unsigned block_y, unsigned block_z,
                             unsigned shared_bytes, CUstream stream,
                             void** params, void** extra) {
    return cuLaunchKernel(function, grid_x, grid_y, grid_z, block_x, block_y, block_z, shared_bytes, stream, params, extra);
}
CUresult cuEventRecord_ptsz(CUevent event, CUstream stream) { return cuEventRecord(event, stream); }
CUresult cuStreamWriteValue32_ptsz(CUstream stream, CUdeviceptr address, unsigned value, unsigned flags) {
    return cuStreamWriteValue32(stream, address, value, flags);
}
CUresult cuStreamWaitValue32_ptsz(CUstream stream, CUdeviceptr address, unsigned value, unsigned flags) {
    return cuStreamWaitValue32(stream, address, value, flags);
}
CUresult cuStreamBatchMemOp_ptsz(CUstream stream, unsigned count, CUstreamBatchMemOpParams* params, unsigned flags) {
    return cuStreamBatchMemOp(stream, count, params, flags);
}
CUresult cuStreamGetPriority_ptsz(CUstream stream, int* priority) { return cuStreamGetPriority(stream, priority); }
CUresult cuStreamGetFlags_ptsz(CUstream stream, unsigned* flags) { return cuStreamGetFlags(stream, flags); }
CUresult cuStreamWaitEvent_ptsz(CUstream stream, CUevent event, unsigned flags) {
    return cuStreamWaitEvent(stream, event, flags);
}
CUresult cuStreamAddCallback_ptsz(CUstream stream, CUstreamCallback callback, void* user, unsigned flags) {
    return cuStreamAddCallback(stream, callback, user, flags);
}
CUresult cuStreamSynchronize_ptsz(CUstream stream) { return cuStreamSynchronize(stream); }
CUresult cuStreamQuery_ptsz(CUstream stream) { return cuStreamQuery(stream); }
CUresult cuStreamAttachMemAsync_ptsz(CUstream stream, CUdeviceptr pointer, std::size_t bytes, unsigned flags) {
    return cuStreamAttachMemAsync(stream, pointer, bytes, flags);
}
CUresult cuGraphicsMapResources_ptsz(unsigned count, CUgraphicsResource* resources, CUstream stream) {
    return cuGraphicsMapResources(count, resources, stream);
}
CUresult cuGraphicsUnmapResources_ptsz(unsigned count, CUgraphicsResource* resources, CUstream stream) {
    return cuGraphicsUnmapResources(count, resources, stream);
}
CUresult cuMemPrefetchAsync_ptsz(CUdeviceptr device, std::size_t bytes, CUdevice destination, CUstream stream) {
    return cuMemPrefetchAsync(device, bytes, destination, stream);
}
CUresult cuGraphicsSubResourceGetMappedArray(CUarray* array, CUgraphicsResource, unsigned, unsigned) {
    if (array) *array = nullptr;
    return CUDA_ERROR_INVALID_VALUE;
}
CUresult cuGraphicsResourceGetMappedMipmappedArray(CUmipmappedArray* array, CUgraphicsResource) {
    if (array) *array = nullptr;
    return CUDA_ERROR_INVALID_VALUE;
}
int __cudaSynchronizeThreads(void**, void*) { return 0; }
