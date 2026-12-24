// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <cstdint>
#include <list>
#include <unordered_map>

// Shared fully associative L2 with 8 lines of 128 bytes. A hit costs 8 cycles.
class L2Cache {
public:
    bool contains(std::uint64_t line) const;
    void install(std::uint64_t line);

private:
    static constexpr int kLines = 8;
    std::list<std::uint64_t> lru_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> lines_;
};
