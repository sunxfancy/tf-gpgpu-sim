// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "dram.hpp"
#include "xbar.hpp"
#include "trace.hpp"
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

// Per-SM constant cache with 4 lines of 64 bytes. The default associativity
// equals the line count. A hit costs 2 cycles.
// A miss pays 4 cycles out, the DRAM latency, and 4 cycles back.
class ConstCache {
public:
    explicit ConstCache(int lines = 4, int assoc = 0);
    int latency(const Instruction& inst, const Dram& dram, const Interconnect& xbar) const;
    bool miss(const Instruction& inst) const;
    void install(const Instruction& inst, Dram& dram);
    void access_dram(const Instruction& inst, Dram& dram);

private:
    int kLines = 4;
    int kAssoc = 4;
    std::vector<std::list<std::uint64_t>> lru_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> lines_;
    int set_of(std::uint64_t line) const;
    void touch(std::uint64_t line);
};
