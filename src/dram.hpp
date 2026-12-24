// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <cstdint>
#include <vector>

// DRAM channels and banks. A line maps to channel line % channels, then to
// bank (line / channels) % banks. A request to the open row costs 10 cycles.
// A request that must open a different row costs 30 cycles. A later request
// waits until that bank finishes the request already queued on it.
class Dram {
public:
    explicit Dram(int banks = 4, int channels = 1);
    void begin_cycle(int cycle);
    int latency(std::uint64_t line) const;
    void access(std::uint64_t line);

private:
    int kBanks = 4;
    int kChannels = 1;
    int now_ = 0;
    std::vector<int> open_row_;
    std::vector<int> busy_until_;
    int index(std::uint64_t line) const;
    int row(std::uint64_t line) const;
};
