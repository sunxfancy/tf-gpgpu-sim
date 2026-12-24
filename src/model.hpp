// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "step.hpp"
#include <vector>

// opcode[i]: 0 exhausted, 1 compute, 2 memory.
// Ready compute warps issue together and become ready at cycle + 1.
// Ready memory requests arbitrate by ascending warp index. The winner and the
// shared slot both become ready at cycle + 3 when memory_free <= cycle.
Step scalar_step(int cycle,
                 const std::vector<int>& opcode,
                 const std::vector<int>& ready,
                 int memory_free);
