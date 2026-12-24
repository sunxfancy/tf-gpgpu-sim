// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "l2.hpp"

bool L2Cache::contains(std::uint64_t line) const {
    return lines_.count(line) != 0;
}

void L2Cache::install(std::uint64_t line) {
    auto found = lines_.find(line);
    if (found != lines_.end()) lru_.erase(found->second);
    else if (static_cast<int>(lru_.size()) == kLines) {
        lines_.erase(lru_.back());
        lru_.pop_back();
    }
    lru_.push_front(line);
    lines_[line] = lru_.begin();
}
