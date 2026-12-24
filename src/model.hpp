// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "step.hpp"
#include <vector>

// kind must be 'A' or 'M'. 'A' returns 1, 'M' returns 2. Any other character throws std::runtime_error.
int opcode_from_kind(char kind);

// opcode[i]: 0 exhausted, 1 compute, 2 memory.
// Ready compute warps issue together and become ready at cycle + 1.
// Ready memory requests arbitrate by ascending warp index. The winner and the
// shared slot both become ready at cycle + mem_latency[i] when memory_free <= cycle.
Step scalar_step(int cycle,
                 const std::vector<int>& opcode,
                 const std::vector<int>& ready,
                 int memory_free,
                 const std::vector<int>& mem_latency);
