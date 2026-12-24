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

std::vector<std::vector<WarpTrace>> execute_launch(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open launch script");
    const auto base = std::filesystem::path(path).parent_path();
    PtxMemory memory;
    std::unordered_map<std::string, std::uint64_t> allocations;
    std::uint64_t next_address = 0x10000;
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
            next_address += (bytes + 255) & ~std::uint64_t(255);
        } else if (op == "store") {
            std::string name, offset_text, value_text;
            if (!(in >> name >> offset_text >> value_text)) throw std::runtime_error("invalid store");
            auto found = allocations.find(name);
            if (found == allocations.end()) throw std::runtime_error("unknown allocation " + name);
            store_word(memory, found->second + number(offset_text), number(value_text));
        } else if (op == "launch") {
            std::string kernel;
            if (!(in >> kernel)) throw std::runtime_error("invalid launch");
            std::filesystem::path kernel_path(kernel);
            if (kernel_path.is_relative()) kernel_path = base / kernel_path;
            PtxLaunch launch;
            launch.memory = &memory;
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
            kernels.push_back(run_ptx(kernel_path.string(), &launch));
        } else if (op == "expect") {
            std::string name, offset_text, value_text;
            if (!(in >> name >> offset_text >> value_text)) throw std::runtime_error("invalid expect");
            auto found = allocations.find(name);
            if (found == allocations.end()) throw std::runtime_error("unknown allocation " + name);
            if (load_word(memory, found->second + number(offset_text)) != number(value_text))
                throw std::runtime_error("runtime result mismatch");
        } else {
            throw std::runtime_error("unknown runtime command " + op);
        }
    }
    if (kernels.empty()) throw std::runtime_error("launch script has no kernel");
    return kernels;
}
