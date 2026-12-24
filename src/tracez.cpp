// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "traceg.hpp"
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <zstd.h>

namespace {
std::uint32_t read_u32(std::istream& in) {
    unsigned char bytes[4];
    if (!in.read(reinterpret_cast<char*>(bytes), 4)) throw std::runtime_error("truncated tracez");
    return std::uint32_t(bytes[0]) | std::uint32_t(bytes[1]) << 8 |
           std::uint32_t(bytes[2]) << 16 | std::uint32_t(bytes[3]) << 24;
}

std::uint64_t read_u64(std::istream& in) {
    std::uint64_t value = read_u32(in);
    return value | std::uint64_t(read_u32(in)) << 32;
}

std::string read_bytes(std::istream& in, std::uint32_t size) {
    std::string data(size, '\0');
    if (size && !in.read(data.data(), size)) throw std::runtime_error("truncated tracez");
    return data;
}

std::string decompress(const std::string& input, ZSTD_DDict* dictionary) {
    ZSTD_DCtx* context = ZSTD_createDCtx();
    if (!context) throw std::runtime_error("cannot create zstd context");
    if (dictionary && ZSTD_isError(ZSTD_DCtx_refDDict(context, dictionary))) {
        ZSTD_freeDCtx(context);
        throw std::runtime_error("invalid tracez dictionary");
    }
    std::string output;
    std::string chunk(ZSTD_DStreamOutSize(), '\0');
    ZSTD_inBuffer in{input.data(), input.size(), 0};
    while (in.pos < in.size) {
        ZSTD_outBuffer out{chunk.data(), chunk.size(), 0};
        auto rc = ZSTD_decompressStream(context, &out, &in);
        if (ZSTD_isError(rc)) {
            ZSTD_freeDCtx(context);
            throw std::runtime_error("tracez decompression failed");
        }
        output.append(chunk.data(), out.pos);
        if (rc == 0) break;
    }
    ZSTD_freeDCtx(context);
    if (output.empty()) throw std::runtime_error("empty tracez frame");
    return output;
}
}

std::vector<WarpTrace> read_tracez(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open trace");
    std::string header;
    for (char ch = 0; file.get(ch) && ch != '\0';) header.push_back(ch);
    if (!file) throw std::runtime_error("truncated tracez header");
    auto dict_size = read_u32(file);
    read_u32(file);
    auto dictionary_bytes = read_bytes(file, dict_size);
    ZSTD_DDict* dictionary = nullptr;
    if (dict_size) {
        dictionary = ZSTD_createDDict(dictionary_bytes.data(), dictionary_bytes.size());
        if (!dictionary) throw std::runtime_error("invalid tracez dictionary");
    }
    file.seekg(-8, std::ios::end);
    auto index_offset = read_u64(file);
    file.seekg(static_cast<std::streamoff>(index_offset), std::ios::beg);
    auto blocks = read_u32(file);
    std::ostringstream text;
    text << header;
    if (header.empty() || header.back() != '\n') text << '\n';
    try {
        for (std::uint32_t block = 0; block < blocks; ++block) {
            auto x = read_u32(file), y = read_u32(file), z = read_u32(file);
            auto cx = read_u32(file), cy = read_u32(file), cz = read_u32(file);
            auto tx = read_u32(file), ty = read_u32(file), tz = read_u32(file);
            auto rank = read_u32(file);
            auto warps = read_u32(file);
            struct WarpIndex {
                std::uint32_t insts = 0;
                std::uint64_t offset = 0;
            };
            std::vector<WarpIndex> index(warps);
            for (auto& warp : index) {
                warp.insts = read_u32(file);
                auto chunks = read_u32(file);
                warp.offset = read_u64(file);
                for (std::uint32_t chunk = 0; chunk < chunks; ++chunk) read_u32(file);
            }
            auto resume = file.tellg();
            text << "#BEGIN_TB\nthread block = " << x << ',' << y << ',' << z
                 << "\ncluster id = " << cx << ',' << cy << ',' << cz
                 << "\ncluster cta = " << tx << ',' << ty << ',' << tz
                 << "\ncluster rank = " << rank << '\n';
            for (std::uint32_t warp = 0; warp < warps; ++warp) {
                file.seekg(static_cast<std::streamoff>(index[warp].offset), std::ios::beg);
                auto insts = read_u32(file);
                auto chunks = read_u32(file);
                if (insts != index[warp].insts) throw std::runtime_error("tracez warp count mismatch");
                text << "warp = " << warp << "\ninsts = " << insts << '\n';
                std::uint32_t seen = 0;
                for (std::uint32_t chunk = 0; chunk < chunks; ++chunk) {
                    auto size = read_u32(file);
                    auto plain = decompress(read_bytes(file, size), dictionary);
                    text << plain;
                    if (plain.empty() || plain.back() != '\n') text << '\n';
                    for (char ch : plain) if (ch == '\n') ++seen;
                    if (!plain.empty() && plain.back() != '\n') ++seen;
                }
                if (seen != insts) throw std::runtime_error("tracez instruction count mismatch");
            }
            text << "#END_TB\n";
            file.seekg(resume);
        }
    } catch (...) {
        if (dictionary) ZSTD_freeDDict(dictionary);
        throw;
    }
    if (dictionary) ZSTD_freeDDict(dictionary);
    std::istringstream input(text.str());
    return read_traceg(input);
}
