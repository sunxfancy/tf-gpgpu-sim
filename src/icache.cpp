// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "icache.hpp"
#include <stdexcept>

ICache::ICache(int lines) : kLines(lines) {
    if (lines < 0) throw std::runtime_error("instruction cache lines cannot be negative");
}

bool ICache::contains(std::uint64_t line) const {
    return kLines == 0 || lines_.count(line) != 0;
}

void ICache::install(std::uint64_t line) {
    if (kLines == 0) return;
    auto found = lines_.find(line);
    if (found != lines_.end()) lru_.erase(found->second);
    else if (static_cast<int>(lru_.size()) == kLines) {
        lines_.erase(lru_.back());
        lru_.pop_back();
    }
    lru_.push_front(line);
    lines_[line] = lru_.begin();
}
