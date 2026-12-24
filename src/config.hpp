// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include <string>

// Architecture sizes. Defaults match the current timing model.
struct SimConfig {
    int sms = 2;
    int ctas_per_sm = 1;
    int mshr = 4;
    int l1_lines = 4;
    int l1_banks = 4;
    int l1_assoc = 0;
    int l2_lines = 8;
    int l2_banks = 4;
    int l2_assoc = 0;
    int const_lines = 4;
    int const_assoc = 0;
    int tex_lines = 4;
    int tex_assoc = 0;
    int dram_banks = 4;
    int dram_channels = 1;
    int reg_banks = 4;
    int icache_lines = 0;
    int icache_assoc = 0;
    int leakage = 2;
    int schedulers = 2;
    std::string scheduler = "rr";
};

SimConfig load_config(const std::string& path);
