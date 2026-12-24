// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "step.hpp"
#include <memory>
#include <vector>

// One resident warp per SM. Inputs are the current head opcode and ready cycle.
class CycleGraph {
public:
    explicit CycleGraph(int warps);
    ~CycleGraph();
    Step run(int cycle,
             const std::vector<int>& op,
             const std::vector<int>& ready,
             int memory_free,
             const std::vector<int>& mem_latency);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
