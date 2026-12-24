// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "dram.hpp"
#include <stdexcept>

Dram::Dram(int banks) : kBanks(banks), open_row_(banks, -1), busy_until_(banks, 0) {
    if (banks <= 0) throw std::runtime_error("DRAM must have at least one bank");
}

void Dram::begin_cycle(int cycle) {
    now_ = cycle;
}

int Dram::latency(std::uint64_t line) const {
    int bank = static_cast<int>(line % kBanks);
    int row = static_cast<int>(line / kBanks);
    int wait = busy_until_[bank] > now_ ? busy_until_[bank] - now_ : 0;
    return wait + (open_row_[bank] == row ? 10 : 30);
}

void Dram::access(std::uint64_t line) {
    int bank = static_cast<int>(line % kBanks);
    int row = static_cast<int>(line / kBanks);
    int start = busy_until_[bank] > now_ ? busy_until_[bank] : now_;
    busy_until_[bank] = start + (open_row_[bank] == row ? 10 : 30);
    open_row_[bank] = row;
}
