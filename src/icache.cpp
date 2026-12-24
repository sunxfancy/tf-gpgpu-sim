// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "icache.hpp"
#include <algorithm>
#include <stdexcept>

ICache::ICache(int lines, int assoc) : kLines(lines), kAssoc(assoc > 0 ? assoc : lines) {
    if (lines < 0) throw std::runtime_error("instruction cache lines cannot be negative");
    if (lines == 0) return;
    if (kAssoc <= 0 || lines % kAssoc != 0)
        throw std::runtime_error("instruction cache lines must be a multiple of the associativity");
    lru_.assign(static_cast<std::size_t>(lines / kAssoc), {});
}

int ICache::set_of(std::uint64_t line) const {
    return static_cast<int>(line % static_cast<std::uint64_t>(lru_.size()));
}

bool ICache::contains(std::uint64_t line) const {
    return kLines == 0 || lines_.count(line) != 0;
}

void ICache::install(std::uint64_t line) {
    if (kLines == 0) return;
    auto found = lines_.find(line);
    auto& set = lru_[static_cast<std::size_t>(set_of(line))];
    if (found != lines_.end()) set.erase(found->second);
    else if (static_cast<int>(set.size()) == kAssoc) {
        lines_.erase(set.back());
        set.pop_back();
    }
    set.push_front(line);
    lines_[line] = set.begin();
}
