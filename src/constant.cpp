// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "constant.hpp"
#include <stdexcept>
#include <unordered_set>

ConstCache::ConstCache(int lines, int assoc) : kLines(lines), kAssoc(assoc > 0 ? assoc : lines) {
    if (lines <= 0) throw std::runtime_error("constant cache must have at least one line");
    if (kAssoc <= 0 || lines % kAssoc != 0)
        throw std::runtime_error("constant cache lines must be a multiple of the associativity");
    lru_.assign(static_cast<std::size_t>(lines / kAssoc), {});
}

int ConstCache::set_of(std::uint64_t line) const {
    return static_cast<int>(line % static_cast<std::uint64_t>(lru_.size()));
}

namespace {
std::unordered_set<std::uint64_t> unique_lines(const Instruction& inst) {
    std::unordered_set<std::uint64_t> lines;
    for (auto address : inst.addresses) lines.insert(address / 64);
    return lines;
}
}

int ConstCache::latency(const Instruction& inst, const Dram& dram, const Interconnect& xbar) const {
    if (inst.kind != 'C') return 1;
    int cycles = 0;
    bool missed = false;
    for (auto line : unique_lines(inst)) {
        if (lines_.count(line)) cycles += 2;
        else {
            missed = true;
            cycles += dram.latency(line) + 8;
        }
    }
    if (missed) cycles += xbar.wait();
    return cycles ? cycles : 2;
}

bool ConstCache::miss(const Instruction& inst) const {
    if (inst.kind != 'C') return false;
    for (auto line : unique_lines(inst))
        if (!lines_.count(line)) return true;
    return false;
}

void ConstCache::touch(std::uint64_t line) {
    auto& set = lru_[static_cast<std::size_t>(set_of(line))];
    auto found = lines_.find(line);
    if (found != lines_.end()) set.erase(found->second);
    else if (static_cast<int>(set.size()) == kAssoc) {
        lines_.erase(set.back());
        set.pop_back();
    }
    set.push_front(line);
    lines_[line] = set.begin();
}

void ConstCache::access_dram(const Instruction& inst, Dram& dram) {
    if (inst.kind != 'C') return;
    for (auto line : unique_lines(inst))
        if (!lines_.count(line)) dram.access(line);
}

void ConstCache::install(const Instruction& inst, Dram& dram) {
    if (inst.kind != 'C') return;
    for (auto line : unique_lines(inst)) touch(line);
    (void)dram;
}
