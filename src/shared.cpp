// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "shared.hpp"
#include <algorithm>
#include <array>
#include <unordered_set>

int shared_latency(const Instruction& inst) {
    if (inst.kind != 'S') return 1;
    std::array<std::unordered_set<std::uint64_t>, 32> banks;
    for (auto address : inst.addresses)
        banks[(address / 4) % 32].insert(address);
    int latency = 1;
    for (const auto& bank : banks)
        latency = std::max(latency, static_cast<int>(bank.size()));
    return latency;
}
