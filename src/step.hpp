// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <vector>

struct Step {
    std::vector<int> issued;
    std::vector<int> ready;
    std::vector<int> memory_free;
};
