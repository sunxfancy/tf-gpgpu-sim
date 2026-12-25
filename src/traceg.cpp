// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "traceg.hpp"
#include <charconv>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T> T number(std::string token, int base = 10) {
    if (base == 16 && token.size() > 2 && token[0] == '0' &&
        (token[1] == 'x' || token[1] == 'X')) token.erase(0, 2);
    T value{};
    auto end = token.data() + token.size();
    auto result = std::from_chars(token.data(), end, value, base);
    require(result.ec == std::errc{} && result.ptr == end, "invalid numeric field");
    return value;
}

std::string field(std::istream& in) {
    std::string s;
    require(bool(in >> s), "missing field");
    return s;
}

std::vector<unsigned> registers(std::istream& in) {
    unsigned count = number<unsigned>(field(in));
    std::vector<unsigned> regs;
    regs.reserve(count);
    while (count--) {
        auto reg = field(in);
        require(reg.front() == 'R', "expected register");
        regs.push_back(number<unsigned>(reg.substr(1)));
    }
    return regs;
}

unsigned active_lanes(std::uint32_t mask) {
    unsigned lanes = 0;
    for (; mask; mask &= mask - 1) ++lanes;
    return lanes;
}

bool lane_active(std::uint32_t mask, int lane) {
    return (mask & (std::uint32_t{1} << lane)) != 0;
}

// Accel-Sim v1.3.0 base_stride_decompress, compacted to active lanes.
std::vector<std::uint64_t> expand_stride(std::uint64_t base, std::int64_t stride,
                                         std::uint32_t mask) {
    std::vector<std::uint64_t> addresses;
    bool first_bit1_found = false;
    bool last_bit1_found = false;
    std::uint64_t addra = base;
    for (int s = 0; s < 32; ++s) {
        if (lane_active(mask, s) && !first_bit1_found) {
            first_bit1_found = true;
            addresses.push_back(base);
        } else if (first_bit1_found && !last_bit1_found) {
            if (lane_active(mask, s)) {
                addra += static_cast<std::uint64_t>(stride);
                addresses.push_back(addra);
            } else {
                last_bit1_found = true;
            }
        } else if (lane_active(mask, s)) {
            addresses.push_back(0);
        }
    }
    return addresses;
}

// Accel-Sim v1.3.0 base_delta_decompress, compacted to active lanes.
// The first active lane stays at the base; later active lanes consume deltas
// in order, so the last parsed delta is unused.
std::vector<std::uint64_t> expand_delta(std::uint64_t base,
                                        const std::vector<std::int64_t>& deltas,
                                        std::uint32_t mask) {
    std::vector<std::uint64_t> addresses;
    bool first_bit1_found = false;
    std::uint64_t last_address = 0;
    unsigned delta_index = 0;
    for (int s = 0; s < 32; ++s) {
        if (lane_active(mask, s) && !first_bit1_found) {
            addresses.push_back(base);
            first_bit1_found = true;
            last_address = base;
        } else if (lane_active(mask, s) && first_bit1_found) {
            require(delta_index < deltas.size(), "missing field");
            last_address += static_cast<std::uint64_t>(deltas[delta_index++]);
            addresses.push_back(last_address);
        }
    }
    return addresses;
}

Instruction instruction(const std::string& line, bool lineinfo) {
    std::istringstream in(line);
    Instruction inst;
    inst.grouped = true;
    if (lineinfo) inst.line = number<unsigned>(field(in));
    inst.pc = number<std::uint64_t>(field(in), 16);
    inst.mask = number<std::uint32_t>(field(in), 16);
    inst.dest = registers(in);
    inst.opcode = field(in);
    inst.src = registers(in);
    inst.width = number<unsigned>(field(in));
    if (inst.width) {
        unsigned lanes = active_lanes(inst.mask);
        switch (number<unsigned>(field(in))) {
        case 0:
            inst.addresses.reserve(lanes);
            for (unsigned i = 0; i < lanes; ++i)
                inst.addresses.push_back(number<std::uint64_t>(field(in), 16));
            break;
        case 1: {
            auto base = number<std::uint64_t>(field(in), 16);
            auto stride = number<std::int64_t>(field(in));
            inst.addresses = expand_stride(base, stride, inst.mask);
            break;
        }
        case 2: {
            auto base = number<std::uint64_t>(field(in), 16);
            std::vector<std::int64_t> deltas;
            deltas.reserve(lanes);
            for (unsigned i = 0; i < lanes; ++i)
                deltas.push_back(number<std::int64_t>(field(in)));
            inst.addresses = expand_delta(base, deltas, inst.mask);
            break;
        }
        default: throw std::runtime_error("unknown address mode");
        }
    }
    std::string imm;
    if (in >> imm) {
        // Immediate representation can inherit hexadecimal formatting.
        if (imm.front() == '-') imm.erase(0, 1);
        number<std::uint64_t>(imm, 16);
        require(!(in >> imm), "unexpected instruction suffix");
    }
    inst.kind = inst.width ? 'M' : 'A';
    return inst;
}
}

std::vector<WarpTrace> read_traceg(std::istream& input) {
    std::vector<WarpTrace> warps;
    std::unordered_set<unsigned> ids;
    bool block = false, coordinates = false, needs_count = false, started = false;
    unsigned version = 0, remaining = 0, lineinfo = 0;
    unsigned block_x = 0, block_y = 0, block_z = 0;
    size_t lineno = 0, total = 0;
    try {
        for (std::string line; std::getline(input, line);) {
            ++lineno;
            const auto first = line.find_first_not_of(" \t\r");
            if (first == std::string::npos) continue;
            line = line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
            if (remaining) {
                warps.back().insts.push_back(instruction(line, lineinfo != 0));
                --remaining;
                continue;
            }
            if (line == "#BEGIN_TB") {
                require(!block && version >= 3 && version <= 5, "expected grouped tracer version 3-5");
                started = block = true;
                coordinates = false;
                ids.clear();
            } else if (line == "#END_TB") {
                require(block && coordinates && !needs_count, "incomplete block");
                block = false;
            } else if (line.front() == '#') {
                continue;
            } else {
                auto eq = line.find('=');
                require(eq != std::string::npos, "expected header or block field");
                auto key = line.substr(0, line.find_last_not_of(" \t", eq - 1) + 1);
                auto pos = line.find_first_not_of(" \t", eq + 1);
                require(pos != std::string::npos, "missing field value");
                auto value = line.substr(pos);
                if (!started && key.front() == '-') {
                    if (key == "-accelsim tracer version") version = number<unsigned>(value);
                    if (key == "-enable lineinfo") {
                        lineinfo = number<unsigned>(value);
                        require(lineinfo <= 1, "invalid lineinfo flag");
                    }
                } else if (block && key == "thread block" && !coordinates) {
                    std::istringstream axes(value);
                    unsigned coords[3];
                    for (int i = 0; i < 3; ++i) {
                        std::string part;
                        require(bool(std::getline(axes, part, ',')), "missing CTA coordinate");
                        coords[i] = number<unsigned>(part);
                    }
                    require(axes.eof(), "extra CTA coordinates");
                    block_x = coords[0];
                    block_y = coords[1];
                    block_z = coords[2];
                    coordinates = true;
                } else if (block && coordinates && key == "warp" && !needs_count) {
                    auto id = number<unsigned>(value);
                    require(ids.insert(id).second, "duplicate warp ID");
                    WarpTrace warp;
                    warp.block_x = block_x;
                    warp.block_y = block_y;
                    warp.block_z = block_z;
                    warp.warp = id;
                    warps.push_back(std::move(warp));
                    needs_count = true;
                } else if (block && needs_count && key == "insts") {
                    remaining = number<unsigned>(value);
                    require(remaining <= (std::numeric_limits<int>::max()-3)/3 - total,
                            "trace exceeds cycle range");
                    total += remaining;
                    needs_count = false;
                } else throw std::runtime_error("unexpected trace field");
            }
        }
        require(input.eof() && !block && !warps.empty(), "truncated or empty trace");
    } catch (const std::exception& e) {
        throw std::runtime_error("traceg line " + std::to_string(lineno) + ": " + e.what());
    }
    return warps;
}
