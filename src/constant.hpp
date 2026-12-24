// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "dram.hpp"
#include "xbar.hpp"
#include "trace.hpp"
#include <cstdint>
#include <list>
#include <unordered_map>

// Per-SM constant cache with 4 lines of 64 bytes. A hit costs 2 cycles.
// A miss pays 4 cycles out, the DRAM latency, and 4 cycles back.
class ConstCache {
public:
    explicit ConstCache(int lines = 4);
    int latency(const Instruction& inst, const Dram& dram, const Interconnect& xbar) const;
    bool miss(const Instruction& inst) const;
    void install(const Instruction& inst, Dram& dram);
    void access_dram(const Instruction& inst, Dram& dram);

private:
    int kLines = 4;
    std::list<std::uint64_t> lru_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> lines_;
    void touch(std::uint64_t line);
};
