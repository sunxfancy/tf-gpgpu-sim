// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "dram.hpp"
#include <stdexcept>

Dram::Dram(int banks) : kBanks(banks), open_row_(banks, -1) {
    if (banks <= 0) throw std::runtime_error("DRAM must have at least one bank");
}

int Dram::latency(std::uint64_t line) const {
    int bank = static_cast<int>(line % kBanks);
    int row = static_cast<int>(line / kBanks);
    return open_row_[bank] == row ? 10 : 30;
}

void Dram::access(std::uint64_t line) {
    int bank = static_cast<int>(line % kBanks);
    open_row_[bank] = static_cast<int>(line / kBanks);
}
