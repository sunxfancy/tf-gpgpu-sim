// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "dram.hpp"
#include <stdexcept>

Dram::Dram(int banks, int channels)
    : kBanks(banks), kChannels(channels),
      open_row_(static_cast<std::size_t>(banks) * static_cast<std::size_t>(channels), -1),
      busy_until_(static_cast<std::size_t>(banks) * static_cast<std::size_t>(channels), 0) {
    if (banks <= 0) throw std::runtime_error("DRAM must have at least one bank");
    if (channels <= 0) throw std::runtime_error("DRAM must have at least one channel");
}

void Dram::begin_cycle(int cycle) {
    now_ = cycle;
}

int Dram::index(std::uint64_t line) const {
    int channel = static_cast<int>(line % static_cast<std::uint64_t>(kChannels));
    int bank = static_cast<int>((line / static_cast<std::uint64_t>(kChannels)) % static_cast<std::uint64_t>(kBanks));
    return channel * kBanks + bank;
}

int Dram::row(std::uint64_t line) const {
    return static_cast<int>(line / (static_cast<std::uint64_t>(kChannels) * static_cast<std::uint64_t>(kBanks)));
}

int Dram::latency(std::uint64_t line) const {
    int slot = index(line);
    int wait = busy_until_[slot] > now_ ? busy_until_[slot] - now_ : 0;
    return wait + (open_row_[slot] == row(line) ? 10 : 30);
}

void Dram::access(std::uint64_t line) {
    int slot = index(line);
    int start = busy_until_[slot] > now_ ? busy_until_[slot] : now_;
    busy_until_[slot] = start + (open_row_[slot] == row(line) ? 10 : 30);
    open_row_[slot] = row(line);
}
