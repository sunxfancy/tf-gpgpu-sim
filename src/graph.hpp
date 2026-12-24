// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "step.hpp"
#include <memory>
#include <vector>

// Inputs are the current head opcode, ready cycle, per-warp memory-slot time,
// and the SM that owns each warp. Memory arbitration is independent on each SM.
class CycleGraph {
public:
    explicit CycleGraph(int warps);
    ~CycleGraph();
    Step run(int cycle,
             const std::vector<int>& op,
             const std::vector<int>& ready,
             const std::vector<int>& memory_free,
             const std::vector<int>& mem_latency,
             const std::vector<int>& sm);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
