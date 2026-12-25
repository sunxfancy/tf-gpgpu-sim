// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "l2.hpp"
#include <stdexcept>

L2Cache::L2Cache(int lines, int banks, int assoc)
    : kLines(lines), kBanks(banks), kAssoc(assoc > 0 ? assoc : lines), busy_until_(banks, 0) {
    if (lines <= 0) throw std::runtime_error("L2 must have at least one line");
    if (banks <= 0) throw std::runtime_error("L2 must have at least one bank");
    if (kAssoc <= 0 || lines % kAssoc != 0)
        throw std::runtime_error("L2 lines must be a multiple of the associativity");
    lru_.assign(static_cast<std::size_t>(lines / kAssoc), {});
}

void L2Cache::begin_cycle(int cycle) {
    now_ = cycle;
}

int L2Cache::set_of(std::uint64_t line) const {
    return static_cast<int>(line % static_cast<std::uint64_t>(lru_.size()));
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
    const auto& set = lru_[static_cast<std::size_t>(set_of(line))];
    if (contains(line) || static_cast<int>(set.size()) < kAssoc) return 0;
    auto victim = set.back();
    return dirty_.count(victim) ? dram.latency(victim) : 0;
}

void L2Cache::access_dram(std::uint64_t line, Dram& dram) {
    const auto& set = lru_[static_cast<std::size_t>(set_of(line))];
    if (contains(line) || static_cast<int>(set.size()) < kAssoc) return;
    auto victim = set.back();
    if (dirty_.count(victim)) dram.access(victim);
}

void L2Cache::install(std::uint64_t line, bool dirty, Dram& dram) {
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
    if (dirty) dirty_.insert(line);
    else dirty_.erase(line);
    (void)dram;
}
