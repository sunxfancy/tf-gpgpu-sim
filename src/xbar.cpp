// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "xbar.hpp"

void Interconnect::begin_cycle(int cycle) {
    now_ = cycle;
}

int Interconnect::wait() const {
    return busy_until_ > now_ ? busy_until_ - now_ : 0;
}

void Interconnect::transfer() {
    int start = busy_until_ > now_ ? busy_until_ : now_;
    busy_until_ = start + 4;
}
