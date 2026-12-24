// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <cstdint>
#include <vector>

// Four DRAM banks. A request to the open row costs 10 cycles. A request that
// must open a different row costs 30 cycles.
class Dram {
public:
    explicit Dram(int banks = 4);
    int latency(std::uint64_t line) const;
    void access(std::uint64_t line);

private:
    int kBanks = 4;
    std::vector<int> open_row_;
};
