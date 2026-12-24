// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "dram.hpp"
#include "l2.hpp"
#include "trace.hpp"
#include "xbar.hpp"
#include <cstdint>
#include <list>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Write-back L1 with 4 lines of 128 bytes. The default associativity equals
// the line count, so the cache is fully associative. A hit costs 3 cycles per
// line. A miss checks the shared L2, then DRAM, and installs the line. A miss
// waits if the shared interconnect is still busy. Evicting a dirty line writes
// it back through L2 and DRAM.
class L1Cache {
public:
    explicit L1Cache(int lines = 4, int banks = 4, int assoc = 0);
    void begin_cycle(int cycle);
    int latency(const Instruction& inst, const L2Cache& l2, const Dram& dram, const Interconnect& xbar) const;
    bool miss(const Instruction& inst) const;
    void install(const Instruction& inst, L2Cache& l2, Dram& dram);
    void access_dram(const Instruction& inst, L2Cache& l2, Dram& dram);

private:
    int kLines = 4;
    int kBanks = 4;
    int kAssoc = 4;
    int now_ = 0;
    std::vector<int> busy_until_;
    std::vector<std::list<std::uint64_t>> lru_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> lines_;
    std::unordered_set<std::uint64_t> dirty_;
    int set_of(std::uint64_t line) const;
    void touch(std::uint64_t line);
};
