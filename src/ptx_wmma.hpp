// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "ptx_mma.hpp"
#include <cstdint>
#include <functional>
#include <string>

bool exec_wmma(PtxExec& ctx, ptx::ByteSpace& memory, ptx::ByteSpace& shared,
               const std::function<std::uint64_t(unsigned, const std::string&)>& address_value);
