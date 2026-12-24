// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "texture.hpp"
#include <stdexcept>
#include <unordered_set>

TexCache::TexCache(int lines) : kLines(lines) {
    if (lines <= 0) throw std::runtime_error("texture cache must have at least one line");
}

namespace {
std::unordered_set<std::uint64_t> unique_lines(const Instruction& inst) {
    std::unordered_set<std::uint64_t> lines;
    for (auto address : inst.addresses) lines.insert(address / 64);
    return lines;
}
}

int TexCache::latency(const Instruction& inst, const Dram& dram) const {
    if (inst.kind != 'T') return 1;
    int cycles = 0;
    for (auto line : unique_lines(inst))
        cycles += lines_.count(line) ? 2 : dram.latency(line) + 8;
    return cycles ? cycles : 2;
}

void TexCache::touch(std::uint64_t line) {
    auto found = lines_.find(line);
    if (found != lines_.end()) lru_.erase(found->second);
    else if (static_cast<int>(lru_.size()) == kLines) {
        lines_.erase(lru_.back());
        lru_.pop_back();
    }
    lru_.push_front(line);
    lines_[line] = lru_.begin();
}

void TexCache::access_dram(const Instruction& inst, Dram& dram) {
    if (inst.kind != 'T') return;
    for (auto line : unique_lines(inst))
        if (!lines_.count(line)) dram.access(line);
}

void TexCache::install(const Instruction& inst, Dram& dram) {
    if (inst.kind != 'T') return;
    for (auto line : unique_lines(inst)) touch(line);
    (void)dram;
}
