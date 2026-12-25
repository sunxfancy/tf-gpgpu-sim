// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "dram.hpp"

Dram::Dram() : open_row_(kBanks, -1) {}

int Dram::latency(std::uint64_t line) const {
    int bank = static_cast<int>(line % kBanks);
    int row = static_cast<int>(line / kBanks);
    return open_row_[bank] == row ? 10 : 30;
}

void Dram::access(std::uint64_t line) {
    int bank = static_cast<int>(line % kBanks);
    open_row_[bank] = static_cast<int>(line / kBanks);
}
