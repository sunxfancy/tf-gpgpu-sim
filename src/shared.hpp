// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "trace.hpp"

// Shared memory has 32 banks of 4-byte words. The latency is the largest
// number of distinct addresses that land in one bank, and at least 1.
// Threads that touch the same address broadcast and count as one access.
int shared_latency(const Instruction& inst);
