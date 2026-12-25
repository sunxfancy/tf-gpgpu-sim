// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

// Per-SM instruction cache. A line holds 4 instructions. A disabled cache
// reports every lookup as a hit. Associativity 0 means fully associative.
class ICache {
public:
    explicit ICache(int lines = 0, int assoc = 0);
    bool contains(std::uint64_t line) const;
    void install(std::uint64_t line);

private:
    int kLines = 0;
    int kAssoc = 0;
    std::vector<std::list<std::uint64_t>> lru_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> lines_;
    int set_of(std::uint64_t line) const;
};
