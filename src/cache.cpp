// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "cache.hpp"
#include <unordered_set>
#include <vector>

namespace {
std::unordered_set<std::uint64_t> unique_lines(const Instruction& inst) {
    std::unordered_set<std::uint64_t> lines;
    for (auto address : inst.addresses) lines.insert(address / 128);
    return lines;
}
}

int L1Cache::latency(const Instruction& inst, const Dram& dram) const {
    if (inst.kind != 'M') return 1;
    if (!inst.grouped || inst.addresses.empty()) return 3;
    int cycles = 0;
    for (auto line : unique_lines(inst))
        // A miss also pays 4 cycles to the memory partition and 4 cycles back.
        cycles += lines_.count(line) ? 3 : dram.latency(line) + 8;
    return cycles;
}

void L1Cache::touch(std::uint64_t line) {
    auto found = lines_.find(line);
    if (found != lines_.end()) lru_.erase(found->second);
    else if (static_cast<int>(lru_.size()) == kLines) {
        lines_.erase(lru_.back());
        lru_.pop_back();
    }
    lru_.push_front(line);
    lines_[line] = lru_.begin();
}

void L1Cache::install(const Instruction& inst, Dram& dram) {
    if (inst.kind != 'M' || !inst.grouped) return;
    for (auto line : unique_lines(inst)) {
        if (!lines_.count(line)) dram.access(line);
        touch(line);
    }
}
