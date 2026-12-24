// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "dram.hpp"
#include "trace.hpp"
#include <cstdint>
#include <list>
#include <unordered_map>

// Fully associative L1 with 4 lines of 128 bytes. A hit costs 3 cycles per
// line. A miss pays the DRAM latency for that line and installs the line.
class L1Cache {
public:
    int latency(const Instruction& inst, const Dram& dram) const;
    void install(const Instruction& inst, Dram& dram);

private:
    static constexpr int kLines = 4;
    std::list<std::uint64_t> lru_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> lines_;
    void touch(std::uint64_t line);
};
