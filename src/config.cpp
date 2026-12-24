// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "config.hpp"
#include <fstream>
#include <stdexcept>

namespace {
int integer(const std::string& key, const std::string& text, bool allow_zero) {
    std::size_t idx = 0;
    int value = std::stoi(text, &idx);
    if (idx != text.size() || value < 0 || (!allow_zero && value == 0))
        throw std::runtime_error("invalid config value for " + key);
    return value;
}
}

SimConfig load_config(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open config");
    SimConfig config;
    std::string key, value;
    while (file >> key) {
        if (!key.empty() && key[0] == '#') {
            std::string rest;
            std::getline(file, rest);
            continue;
        }
        if (!(file >> value)) throw std::runtime_error("missing config value for " + key);
        if (key == "sms") config.sms = integer(key, value, false);
        else if (key == "ctas_per_sm") config.ctas_per_sm = integer(key, value, false);
        else if (key == "mshr") config.mshr = integer(key, value, false);
        else if (key == "l1_lines") config.l1_lines = integer(key, value, false);
        else if (key == "l1_banks") config.l1_banks = integer(key, value, false);
        else if (key == "l1_assoc") config.l1_assoc = integer(key, value, false);
        else if (key == "l2_lines") config.l2_lines = integer(key, value, false);
        else if (key == "l2_banks") config.l2_banks = integer(key, value, false);
        else if (key == "l2_assoc") config.l2_assoc = integer(key, value, false);
        else if (key == "const_lines") config.const_lines = integer(key, value, false);
        else if (key == "const_assoc") config.const_assoc = integer(key, value, false);
        else if (key == "tex_lines") config.tex_lines = integer(key, value, false);
        else if (key == "tex_assoc") config.tex_assoc = integer(key, value, false);
        else if (key == "dram_banks") config.dram_banks = integer(key, value, false);
        else if (key == "dram_channels") config.dram_channels = integer(key, value, false);
        else if (key == "reg_banks") config.reg_banks = integer(key, value, false);
        else if (key == "icache_lines") config.icache_lines = integer(key, value, true);
        else if (key == "icache_assoc") config.icache_assoc = integer(key, value, false);
        else if (key == "leakage") config.leakage = integer(key, value, true);
        else if (key == "schedulers") config.schedulers = integer(key, value, false);
        else if (key == "scheduler") {
            if (value != "rr" && value != "gto" && value != "two_level")
                throw std::runtime_error("invalid config value for scheduler");
            config.scheduler = value;
        }
        else throw std::runtime_error("unknown config key " + key);
    }
    return config;
}
