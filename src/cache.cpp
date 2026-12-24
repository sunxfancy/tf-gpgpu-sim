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
           inst.opcode.rfind("atom.", 0) == 0 || inst.opcode.rfind("red.", 0) == 0;
}

int writeback_cost(std::uint64_t line, const L2Cache& l2, const Dram& dram) {
    return l2.bank_wait(line) + 16 + (l2.contains(line) ? 0 : dram.latency(line));
}
}

L1Cache::L1Cache(int lines, int banks, int assoc)
    : kLines(lines), kBanks(banks), kAssoc(assoc > 0 ? assoc : lines), busy_until_(banks, 0) {
    if (lines <= 0) throw std::runtime_error("L1 must have at least one line");
    if (banks <= 0) throw std::runtime_error("L1 must have at least one bank");
    if (kAssoc <= 0 || lines % kAssoc != 0)
        throw std::runtime_error("L1 lines must be a multiple of the associativity");
    lru_.assign(static_cast<std::size_t>(lines / kAssoc), {});
}

void L1Cache::begin_cycle(int cycle) {
    now_ = cycle;
}

int L1Cache::set_of(std::uint64_t line) const {
    return static_cast<int>(line % static_cast<std::uint64_t>(lru_.size()));
}

int L1Cache::latency(const Instruction& inst, const L2Cache& l2, const Dram& dram, const Interconnect& xbar) const {
    if (inst.kind != 'M') return 1;
    if (!inst.grouped || inst.addresses.empty()) return 3;
    auto order = lru_;
    auto dirty = dirty_;
    int cycles = 0;
    bool missed = false;
    auto busy = busy_until_;
    for (auto line : unique_lines(inst)) {
        auto& until = busy[line % static_cast<std::uint64_t>(kBanks)];
        int start = until > now_ ? until : now_;
        cycles += start - now_;
        until = start + 1;
        auto& set = order[static_cast<std::size_t>(set_of(line))];
        auto found = std::find(set.begin(), set.end(), line);
        if (found != set.end()) {
            set.erase(found);
            set.push_front(line);
            cycles += 3;
            continue;
        }
        // A miss pays 4 cycles to the memory partition, 8 cycles in L2, and 4 cycles back.
        // An L2 miss also pays the DRAM latency for that line.
        missed = true;
        cycles += l2.bank_wait(line) + 16 + (l2.contains(line) ? 0 : dram.latency(line) + l2.eviction_cost(line, dram));
        if (static_cast<int>(set.size()) == kAssoc) {
            auto victim = set.back();
            if (dirty.count(victim))
                cycles += writeback_cost(victim, l2, dram) + l2.eviction_cost(victim, dram);
            dirty.erase(victim);
            set.pop_back();
        }
        set.push_front(line);
    }
    if (missed) cycles += xbar.wait();
    return cycles;
}

bool L1Cache::miss(const Instruction& inst) const {
    if (inst.kind != 'M' || !inst.grouped || inst.addresses.empty()) return false;
    for (auto line : unique_lines(inst))
        if (!lines_.count(line)) return true;
    return false;
}

void L1Cache::touch(std::uint64_t line) {
    auto& set = lru_[static_cast<std::size_t>(set_of(line))];
    auto found = lines_.find(line);
    if (found != lines_.end()) set.erase(found->second);
    else if (static_cast<int>(set.size()) == kAssoc) {
        auto victim = set.back();
        dirty_.erase(victim);
        lines_.erase(victim);
        set.pop_back();
    }
    set.push_front(line);
    lines_[line] = set.begin();
}

void L1Cache::access_dram(const Instruction& inst, L2Cache& l2, Dram& dram) {
    if (inst.kind != 'M' || !inst.grouped) return;
    std::unordered_set<std::uint64_t> present;
    for (const auto& item : lines_) present.insert(item.first);
    auto lru = lru_;
    auto dirty = dirty_;
    for (auto line : unique_lines(inst)) {
        auto& until = busy_until_[line % static_cast<std::uint64_t>(kBanks)];
        int start = until > now_ ? until : now_;
        until = start + 1;
        if (present.count(line)) continue;
        auto& set = lru[static_cast<std::size_t>(set_of(line))];
        if (static_cast<int>(set.size()) == kAssoc && dirty.count(set.back())) {
            auto victim = set.back();
            if (!l2.contains(victim)) dram.access(victim);
            l2.access(victim);
            l2.access_dram(victim, dram);
        }
        l2.access(line);
        if (!l2.contains(line)) dram.access(line);
        l2.access_dram(line, dram);
        if (static_cast<int>(set.size()) == kAssoc) {
            present.erase(set.back());
            dirty.erase(set.back());
            set.pop_back();
        }
        set.push_front(line);
        present.insert(line);
    }
}

void L1Cache::install(const Instruction& inst, L2Cache& l2, Dram& dram) {
    if (inst.kind != 'M' || !inst.grouped) return;
    const bool store = writes_memory(inst);
    for (auto line : unique_lines(inst)) {
        if (!lines_.count(line)) {
            auto& set = lru_[static_cast<std::size_t>(set_of(line))];
            if (static_cast<int>(set.size()) == kAssoc && dirty_.count(set.back()))
                l2.install(set.back(), true, dram);
            l2.install(line, false, dram);
        }
        touch(line);
        if (store) dirty_.insert(line);
    }
    (void)dram;
}
