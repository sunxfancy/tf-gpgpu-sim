// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once

// One shared interconnect. A transfer occupies it for 4 cycles. A later
// request waits until the transfer already queued has finished.
class Interconnect {
public:
    void begin_cycle(int cycle);
    int wait() const;
    void transfer();

private:
    int now_ = 0;
    int busy_until_ = 0;
};
