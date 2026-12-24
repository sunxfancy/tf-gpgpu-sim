// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "traceg.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <lzma.h>

std::vector<WarpTrace> read_tracexz(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open trace");
    std::string input((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    lzma_stream stream = LZMA_STREAM_INIT;
    if (lzma_stream_decoder(&stream, UINT64_MAX, LZMA_CONCATENATED) != LZMA_OK)
        throw std::runtime_error("cannot start xz decoder");
    std::string output;
    std::string chunk(1 << 16, '\0');
    stream.next_in = reinterpret_cast<const std::uint8_t*>(input.data());
    stream.avail_in = input.size();
    lzma_ret status = LZMA_OK;
    while (status == LZMA_OK) {
        stream.next_out = reinterpret_cast<std::uint8_t*>(chunk.data());
        stream.avail_out = chunk.size();
        status = lzma_code(&stream, stream.avail_in ? LZMA_RUN : LZMA_FINISH);
        output.append(chunk.data(), chunk.size() - stream.avail_out);
    }
    lzma_end(&stream);
    if (status != LZMA_STREAM_END) throw std::runtime_error("xz decompression failed");
    std::istringstream text(output);
    return read_traceg(text);
}
