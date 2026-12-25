// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "runtime.hpp"
#include "ptx.hpp"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
std::uint64_t number(const std::string& text) {
    std::size_t idx = 0;
    int base = text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X') ? 16 : 10;
    auto value = std::stoull(text, &idx, base);
    if (idx != text.size()) throw std::runtime_error("invalid runtime number");
    return value;
}

bool keyword(const std::string& text) {
    return text == "threads" || text == "grid" || text == "param";
}

void read_dims(std::istringstream& in, unsigned dims[3], const char* what) {
    std::string text;
    if (!(in >> text) || keyword(text)) throw std::runtime_error(std::string("missing ") + what);
    dims[0] = static_cast<unsigned>(number(text));
    dims[1] = 1;
    dims[2] = 1;
    auto position = in.tellg();
    if (in >> text) {
        if (keyword(text)) in.seekg(position);
        else {
            dims[1] = static_cast<unsigned>(number(text));
            position = in.tellg();
            if (in >> text) {
                if (keyword(text)) in.seekg(position);
                else dims[2] = static_cast<unsigned>(number(text));
            } else {
                in.clear();
            }
        }
    } else {
        in.clear();
    }
    if (!dims[0] || !dims[1] || !dims[2]) throw std::runtime_error(std::string("invalid ") + what);
}

std::uint64_t load_word(const PtxMemory& memory, std::uint64_t address) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < 4; ++i) {
        auto found = memory.global.find(address + i);
        if (found == memory.global.end()) throw std::runtime_error("runtime read from uninitialized device memory");
        value |= static_cast<std::uint64_t>(found->second) << (8 * i);
    }
    return value;
}

void store_word(PtxMemory& memory, std::uint64_t address, std::uint64_t value) {
    for (unsigned i = 0; i < 4; ++i)
        memory.global[address + i] = static_cast<std::uint8_t>(value >> (8 * i));
}
}

std::vector<std::vector<WarpTrace>> execute_launch(const std::string& path, const SimConfig& config) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open launch script");
    const auto base = std::filesystem::path(path).parent_path();
    PtxMemory memory;
    std::unordered_map<std::string, std::uint64_t> allocations;
    std::unordered_map<std::string, std::uint64_t> sizes;
    std::uint64_t next_address = 0x10000;
    auto require = [&](const std::string& name, std::uint64_t offset, std::uint64_t bytes) {
        auto found = allocations.find(name);
        if (found == allocations.end()) throw std::runtime_error("unknown allocation " + name);
        if (offset + bytes < offset || offset + bytes > sizes[name])
            throw std::runtime_error("runtime access is outside " + name);
        return found->second + offset;
    };
    std::vector<std::vector<WarpTrace>> kernels;
    std::string line;
    while (std::getline(file, line)) {
        auto comment = line.find('#');
        if (comment != std::string::npos) line.resize(comment);
        std::istringstream in(line);
        std::string op;
        if (!(in >> op)) continue;
        if (op == "malloc") {
            std::string name, bytes_text;
            if (!(in >> name >> bytes_text)) throw std::runtime_error("invalid malloc");
            auto bytes = number(bytes_text);
            if (!bytes || allocations.count(name)) throw std::runtime_error("invalid malloc");
            allocations[name] = next_address;
            sizes[name] = bytes;
            next_address += (bytes + 255) & ~std::uint64_t(255);
        } else if (op == "store") {
            std::string name, offset_text, value_text;
            if (!(in >> name >> offset_text >> value_text)) throw std::runtime_error("invalid store");
            store_word(memory, require(name, number(offset_text), 4), number(value_text));
        } else if (op == "h2d") {
            std::string name, offset_text, value_text;
            if (!(in >> name >> offset_text)) throw std::runtime_error("invalid h2d");
            auto offset = number(offset_text);
            while (in >> value_text) {
                store_word(memory, require(name, offset, 4), number(value_text));
                offset += 4;
            }
        } else if (op == "memset") {
            std::string name, value_text;
            if (!(in >> name >> value_text)) throw std::runtime_error("invalid memset");
            auto value = number(value_text);
            if (value > 255) throw std::runtime_error("invalid memset");
            auto base_address = require(name, 0, sizes[name]);
            for (std::uint64_t i = 0; i < sizes[name]; ++i)
                memory.global[base_address + i] = static_cast<std::uint8_t>(value);
        } else if (op == "memcpy") {
            std::string dst, dst_off, src, src_off, bytes_text;
            if (!(in >> dst >> dst_off >> src >> src_off >> bytes_text)) throw std::runtime_error("invalid memcpy");
            auto bytes = number(bytes_text);
            auto dst_address = require(dst, number(dst_off), bytes);
            auto src_address = require(src, number(src_off), bytes);
            std::vector<std::uint8_t> copy(bytes);
            for (std::uint64_t i = 0; i < bytes; ++i) {
                auto found = memory.global.find(src_address + i);
                if (found == memory.global.end()) throw std::runtime_error("runtime copy from uninitialized device memory");
                copy[i] = found->second;
            }
            for (std::uint64_t i = 0; i < bytes; ++i) memory.global[dst_address + i] = copy[i];
        } else if (op == "free") {
            std::string name;
            if (!(in >> name)) throw std::runtime_error("invalid free");
            auto found = allocations.find(name);
            if (found == allocations.end()) throw std::runtime_error("unknown allocation " + name);
            for (std::uint64_t i = 0; i < sizes[name]; ++i) memory.global.erase(found->second + i);
            allocations.erase(found);
            sizes.erase(name);
        } else if (op == "launch") {
            std::string kernel;
            if (!(in >> kernel)) throw std::runtime_error("invalid launch");
            std::filesystem::path kernel_path(kernel);
            if (kernel_path.is_relative()) kernel_path = base / kernel_path;
            PtxLaunch launch;
            launch.memory = &memory;
            if (memory.symbol_next < next_address) memory.symbol_next = next_address;
            std::string key;
            while (in >> key) {
                if (key == "threads") {
                    read_dims(in, launch.threads, "threads");
                    launch.set_threads = true;
                } else if (key == "grid") {
                    read_dims(in, launch.grid, "grid");
                    launch.set_grid = true;
                } else if (key == "param") {
                    std::string param, value;
                    if (!(in >> param >> value)) throw std::runtime_error("invalid param");
                    auto found = allocations.find(value);
                    launch.params[param] = found == allocations.end() ? number(value) : found->second;
                } else {
                    throw std::runtime_error("unknown launch option " + key);
                }
            }
            kernels.push_back(run_ptx(kernel_path.string(), &launch, &config));
            if (memory.symbol_next > next_address)
                next_address = (memory.symbol_next + 255) & ~std::uint64_t(255);
        } else if (op == "expect") {
            std::string name, offset_text, value_text;
            if (!(in >> name >> offset_text >> value_text)) throw std::runtime_error("invalid expect");
            if (load_word(memory, require(name, number(offset_text), 4)) != number(value_text))
                throw std::runtime_error("runtime result mismatch");
        } else {
            throw std::runtime_error("unknown runtime command " + op);
        }
    }
    if (kernels.empty()) throw std::runtime_error("launch script has no kernel");
    return kernels;
}
