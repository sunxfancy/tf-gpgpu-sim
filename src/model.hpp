// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "step.hpp"
#include <vector>

// kind must be 'A', 'M', 'S', 'B', 'C', or 'T'. These return 1 through 6.
// Any other character throws std::runtime_error.
int opcode_from_kind(char kind);

// opcode[i]: 0 exhausted, 1 compute, 2 global memory, 3 shared memory, 4 barrier,
// 5 constant memory, 6 texture.
// Ready compute and barrier warps issue together and become ready at cycle + 1.
// Ready shared-memory, constant-memory, and texture warps issue together and
// become ready at cycle + mem_latency[i].
// Ready global-memory requests arbitrate by ascending warp index within one SM.
// The winner and that SM's slot both become ready at cycle + mem_latency[i]
// when memory_free[i] <= cycle. memory_free and sm are indexed by warp.
Step scalar_step(int cycle,
                 const std::vector<int>& opcode,
                 const std::vector<int>& ready,
                 const std::vector<int>& memory_free,
                 const std::vector<int>& mem_latency,
                 const std::vector<int>& sm);
