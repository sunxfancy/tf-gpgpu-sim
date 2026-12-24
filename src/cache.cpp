// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "cache.hpp"
#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace {
std::vector<std::uint64_t> unique_lines(const Instruction& inst) {
    std::unordered_set<std::uint64_t> seen;
    std::vector<std::uint64_t> lines;
    for (auto address : inst.addresses) {
        auto line = address / 128;
        if (seen.insert(line).second) lines.push_back(line);
    }
    return lines;
}
}

namespace {
bool writes_memory(const Instruction& inst) {
    return inst.opcode.rfind("st.", 0) == 0 || inst.opcode.rfind("ST", 0) == 0 ||
           inst.opcode.rfind("atom.", 0) == 0;
}

int writeback_cost(std::uint64_t line, const L2Cache& l2, const Dram& dram) {
    return 16 + (l2.contains(line) ? 0 : dram.latency(line));
}
}

L1Cache::L1Cache(int lines) : kLines(lines) {
    if (lines <= 0) throw std::runtime_error("L1 must have at least one line");
}

int L1Cache::latency(const Instruction& inst, const L2Cache& l2, const Dram& dram) const {
    if (inst.kind != 'M') return 1;
    if (!inst.grouped || inst.addresses.empty()) return 3;
    auto order = lru_;
    auto dirty = dirty_;
    int cycles = 0;
    for (auto line : unique_lines(inst)) {
        auto found = std::find(order.begin(), order.end(), line);
        if (found != order.end()) {
            order.erase(found);
            order.push_front(line);
            cycles += 3;
            continue;
        }
        // A miss pays 4 cycles to the memory partition, 8 cycles in L2, and 4 cycles back.
        // An L2 miss also pays the DRAM latency for that line.
        cycles += 16 + (l2.contains(line) ? 0 : dram.latency(line) + l2.eviction_cost(line, dram));
        if (static_cast<int>(order.size()) == kLines) {
            auto victim = order.back();
            if (dirty.count(victim))
                cycles += writeback_cost(victim, l2, dram) + l2.eviction_cost(victim, dram);
            dirty.erase(victim);
            order.pop_back();
        }
        order.push_front(line);
    }
    return cycles;
}

bool L1Cache::miss(const Instruction& inst) const {
    if (inst.kind != 'M' || !inst.grouped || inst.addresses.empty()) return false;
    for (auto line : unique_lines(inst))
        if (!lines_.count(line)) return true;
    return false;
}

void L1Cache::touch(std::uint64_t line) {
    auto found = lines_.find(line);
    if (found != lines_.end()) lru_.erase(found->second);
    else if (static_cast<int>(lru_.size()) == kLines) {
        auto victim = lru_.back();
        dirty_.erase(victim);
        lines_.erase(victim);
        lru_.pop_back();
    }
    lru_.push_front(line);
    lines_[line] = lru_.begin();
}

void L1Cache::install(const Instruction& inst, L2Cache& l2, Dram& dram) {
    if (inst.kind != 'M' || !inst.grouped) return;
    const bool store = writes_memory(inst);
    for (auto line : unique_lines(inst)) {
        if (!lines_.count(line)) {
            if (static_cast<int>(lru_.size()) == kLines && dirty_.count(lru_.back())) {
                auto victim = lru_.back();
                if (!l2.contains(victim)) dram.access(victim);
                l2.install(victim, true, dram);
            }
            if (!l2.contains(line)) dram.access(line);
            l2.install(line, false, dram);
        }
        touch(line);
        if (store) dirty_.insert(line);
    }
}
