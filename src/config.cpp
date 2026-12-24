// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "config.hpp"
#include <fstream>
#include <stdexcept>

namespace {
int positive(const std::string& key, const std::string& text) {
    std::size_t idx = 0;
    int value = std::stoi(text, &idx);
    if (idx != text.size() || value <= 0) throw std::runtime_error("invalid config value for " + key);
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
        if (key == "sms") config.sms = positive(key, value);
        else if (key == "ctas_per_sm") config.ctas_per_sm = positive(key, value);
        else if (key == "mshr") config.mshr = positive(key, value);
        else if (key == "l1_lines") config.l1_lines = positive(key, value);
        else if (key == "l2_lines") config.l2_lines = positive(key, value);
        else if (key == "const_lines") config.const_lines = positive(key, value);
        else if (key == "tex_lines") config.tex_lines = positive(key, value);
        else if (key == "dram_banks") config.dram_banks = positive(key, value);
        else throw std::runtime_error("unknown config key " + key);
    }
    return config;
}
