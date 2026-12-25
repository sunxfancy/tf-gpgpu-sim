// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "ptx_support.hpp"
#include "trace.hpp"
#include <functional>
#include <sstream>
#include <string>
#include <vector>

struct PtxExec {
    std::string& opcode;
    std::istringstream& in;
    std::string& a;
    std::string& b;
    std::string& c;
    std::vector<ptx::Thread>& state;
    std::vector<unsigned>& active;
    unsigned threads = 0;
    unsigned base = 0;
    Instruction& inst;
    std::function<void(std::string&)> next;
    std::function<void(std::vector<std::string>&)> parse_list;
    std::function<unsigned(const std::string&)> reg_id;
};

bool exec_mma(PtxExec& ctx);
