// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "model.hpp"
#include <stdexcept>
#include <unordered_set>

int opcode_from_kind(char kind) {
    if (kind == 'A') return 1;
    if (kind == 'M') return 2;
    if (kind == 'S') return 3;
    if (kind == 'B') return 4;
    if (kind == 'C') return 5;
    if (kind == 'T') return 6;
    throw std::runtime_error("invalid instruction kind");
}

Step scalar_step(int cycle,
                 const std::vector<int>& opcode,
                 const std::vector<int>& ready,
                 const std::vector<int>& memory_free,
                 const std::vector<int>& mem_latency,
                 const std::vector<int>& sm) {
    Step result{std::vector<int>(opcode.size()), ready, memory_free};
    std::unordered_set<int> claimed;
    for (size_t i = 0; i < opcode.size(); ++i) {
        if (cycle < ready[i] || opcode[i] == 0) continue;
        int latency = mem_latency[i] > 0 ? mem_latency[i] : 1;
        if (opcode[i] == 2) {
            if (claimed.count(sm[i]) || cycle < memory_free[i]) continue;
            claimed.insert(sm[i]);
            latency = mem_latency[i];
            for (size_t other = 0; other < sm.size(); ++other)
                if (sm[other] == sm[i]) result.memory_free[other] = cycle + latency;
        } else if (opcode[i] == 3 || opcode[i] == 5 || opcode[i] == 6) {
            latency = mem_latency[i];
        } else if (opcode[i] != 1 && opcode[i] != 4) {
            continue;
        }
        result.issued[i] = 1;
        result.ready[i] = cycle + latency;
    }
    return result;
}
