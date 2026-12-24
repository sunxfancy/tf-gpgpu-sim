// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "dram.hpp"
#include <cstdint>
#include <list>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Shared fully associative write-back L2 with 8 lines of 128 bytes. A hit costs 8 cycles.
// Lines map to banks. A bank accepts one lookup per cycle, and a later lookup waits.
// Evicting a dirty line writes that line to DRAM.
class L2Cache {
public:
    explicit L2Cache(int lines = 8, int banks = 4);
    void begin_cycle(int cycle);
    bool contains(std::uint64_t line) const;
    int bank_wait(std::uint64_t line) const;
    int eviction_cost(std::uint64_t line, const Dram& dram) const;
    void install(std::uint64_t line, bool dirty, Dram& dram);
    void access(std::uint64_t line);
    void access_dram(std::uint64_t line, Dram& dram);

private:
    int kLines = 8;
    int kBanks = 4;
    int now_ = 0;
    std::vector<int> busy_until_;
    std::list<std::uint64_t> lru_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> lines_;
    std::unordered_set<std::uint64_t> dirty_;
};
