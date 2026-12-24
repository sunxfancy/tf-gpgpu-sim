// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <memory>
#include <vector>

// One resident warp per SM. Inputs are the current head opcode and ready cycle.
struct Step {
    std::vector<int> issued;
    std::vector<int> ready;
    int memory_free;
};
class CycleGraph {
public:
    explicit CycleGraph(int warps);
    ~CycleGraph();
    Step run(int cycle, const std::vector<int>& op, const std::vector<int>& ready, int memory_free);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

