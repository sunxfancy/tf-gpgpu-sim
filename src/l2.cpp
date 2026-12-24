// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "l2.hpp"
#include <stdexcept>

L2Cache::L2Cache(int lines, int banks) : kLines(lines), kBanks(banks), busy_until_(banks, 0) {
    if (lines <= 0) throw std::runtime_error("L2 must have at least one line");
    if (banks <= 0) throw std::runtime_error("L2 must have at least one bank");
}

void L2Cache::begin_cycle(int cycle) {
    now_ = cycle;
}

bool L2Cache::contains(std::uint64_t line) const {
    return lines_.count(line) != 0;
}

int L2Cache::bank_wait(std::uint64_t line) const {
    int until = busy_until_[line % static_cast<std::uint64_t>(kBanks)];
    return until > now_ ? until - now_ : 0;
}

void L2Cache::access(std::uint64_t line) {
    auto& until = busy_until_[line % static_cast<std::uint64_t>(kBanks)];
    int start = until > now_ ? until : now_;
    until = start + 1;
}

int L2Cache::eviction_cost(std::uint64_t line, const Dram& dram) const {
    if (contains(line) || static_cast<int>(lru_.size()) < kLines) return 0;
    auto victim = lru_.back();
    return dirty_.count(victim) ? dram.latency(victim) : 0;
}

void L2Cache::access_dram(std::uint64_t line, Dram& dram) {
    if (contains(line) || static_cast<int>(lru_.size()) < kLines) return;
    auto victim = lru_.back();
    if (dirty_.count(victim)) dram.access(victim);
}

void L2Cache::install(std::uint64_t line, bool dirty, Dram& dram) {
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
    if (dirty) dirty_.insert(line);
    else dirty_.erase(line);
    (void)dram;
}
