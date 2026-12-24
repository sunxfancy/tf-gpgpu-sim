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

int L1Cache::latency(const Instruction& inst, const L2Cache& l2, const Dram& dram) const {
    if (inst.kind != 'M') return 1;
    if (!inst.grouped || inst.addresses.empty()) return 3;
    int cycles = 0;
    for (auto line : unique_lines(inst)) {
        if (lines_.count(line)) {
            cycles += 3;
            continue;
        }
        // A miss pays 4 cycles to the memory partition, 8 cycles in L2, and 4 cycles back.
        // An L2 miss also pays the DRAM latency for that line.
        cycles += 16 + (l2.contains(line) ? 0 : dram.latency(line));
    }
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

void L1Cache::install(const Instruction& inst, L2Cache& l2, Dram& dram) {
    if (inst.kind != 'M' || !inst.grouped) return;
    for (auto line : unique_lines(inst)) {
        if (!lines_.count(line)) {
            if (!l2.contains(line)) dram.access(line);
            l2.install(line);
        }
        touch(line);
    }
}
