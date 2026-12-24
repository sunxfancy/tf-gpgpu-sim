// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <cstdint>
#include <list>
#include <unordered_map>

// Per-SM instruction cache. A line holds 4 instructions. A disabled cache
// reports every lookup as a hit.
class ICache {
public:
    explicit ICache(int lines = 0);
    bool contains(std::uint64_t line) const;
    void install(std::uint64_t line);

private:
    int kLines = 0;
    std::list<std::uint64_t> lru_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> lines_;
};
