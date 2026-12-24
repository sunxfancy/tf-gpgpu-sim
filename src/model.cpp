// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "model.hpp"
#include <stdexcept>

int opcode_from_kind(char kind) {
    if (kind == 'A') return 1;
    if (kind == 'M') return 2;
    throw std::runtime_error("invalid instruction kind");
}

Step scalar_step(int cycle,
                 const std::vector<int>& opcode,
                 const std::vector<int>& ready,
                 int memory_free,
                 const std::vector<int>& mem_latency) {
    Step result{std::vector<int>(opcode.size()), ready, memory_free};
    for (size_t i = 0; i < opcode.size(); ++i) {
        if (cycle < ready[i] || opcode[i] == 0) continue;
        int latency = 1;
        if (opcode[i] == 2) {
            if (cycle < result.memory_free) continue;
            latency = mem_latency[i];
            result.memory_free = cycle + latency;
        }
        result.issued[i] = 1;
        result.ready[i] = cycle + latency;
    }
    return result;
}
