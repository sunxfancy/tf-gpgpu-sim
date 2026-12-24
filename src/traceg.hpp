// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "trace.hpp"
#include <istream>
#include <vector>

std::vector<WarpTrace> read_traceg(std::istream& input);
std::vector<WarpTrace> read_tracez(const std::string& path);
std::vector<WarpTrace> read_tracexz(const std::string& path);
