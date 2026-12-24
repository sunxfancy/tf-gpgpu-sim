#pragma once
#include <vector>

struct Step {
    std::vector<int> issued;
    std::vector<int> ready;
    int memory_free;
};
