// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "ptx_mma.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ptx;

bool exec_mma(PtxExec& ctx) {
    auto& opcode = ctx.opcode;
    auto& in = ctx.in;
    auto& a = ctx.a;
    auto& b = ctx.b;
    auto& c = ctx.c;
    auto& state = ctx.state;
    auto& active = ctx.active;
    unsigned threads = ctx.threads;
    unsigned base = ctx.base;
    auto& inst = ctx.inst;
    auto next = [&](std::string& out) { ctx.next(out); };
    auto parse_list = [&](std::vector<std::string>& regs) { ctx.parse_list(regs); };
    auto reg_id = [&](const std::string& name) { return ctx.reg_id(name); };
    if (opcode.rfind("mma.", 0) != 0) return false;
    bool handled = false;
            if (opcode.rfind("mma.sync.aligned.", 0) == 0 &&
                       opcode.find(".row.col.s32.b1.b1.s32.") != std::string::npos &&
                       (opcode.find(".m8n8k128.") != std::string::npos || opcode.find(".m16n8k128.") != std::string::npos ||
                        opcode.find(".m16n8k256.") != std::string::npos)) {
                handled = true;
                const bool bit_xor = opcode.size() >= 9 && opcode.compare(opcode.size() - 9, 9, ".xor.popc") == 0;
                const bool bit_and = opcode.size() >= 9 && opcode.compare(opcode.size() - 9, 9, ".and.popc") == 0;
                if (!bit_xor && !bit_and) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool m8 = opcode.find(".m8n8k128.") != std::string::npos;
                const bool wide = opcode.find(".m16n8k256.") != std::string::npos;
                const unsigned aregs = m8 ? 1u : wide ? 4u : 2u;
                const unsigned bregs = m8 ? 1u : wide ? 2u : 1u;
                const unsigned cregs = m8 ? 2u : 4u;
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                if (dest.size() != cregs || cf.size() != cregs || af.size() != aregs || bf.size() != bregs)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                auto bit = [&](unsigned lane, const std::string& reg, unsigned index) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return static_cast<int>((bits >> index) & 1u);
                };
                int a[16][256] = {};
                int b[256][8] = {};
                const unsigned kdim = m8 ? 128u : wide ? 256u : 128u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < aregs * 32; ++i) {
                        unsigned row = m8 ? group : ((i < 32 || (i >= 64 && i < 96)) ? group : group + 8);
                        unsigned col = tidg * 32 + (i & 31u);
                        if (m8) col = tidg * 32 + i;
                        else if (wide) col = i < 64 ? tidg * 32 + i : tidg * 32 + (i & 31u) + 128u;
                        a[row][col] = bit(lane, af[i / 32], i & 31u);
                    }
                    for (unsigned i = 0; i < bregs * 32; ++i) {
                        unsigned row = tidg * 32 + (i & 31u) + (i >= 32 ? 128u : 0u);
                        b[row][group] = bit(lane, bf[i / 32], i & 31u);
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < cregs; ++i) {
                        unsigned row = m8 ? group : (i < 2 ? group : group + 8);
                        unsigned col = tidg * 2 + (i & 1u);
                        std::int32_t sum = static_cast<std::int32_t>(state[base + lane].reg[cf[i]]);
                        int count = 0;
                        for (unsigned k = 0; k < kdim; ++k) {
                            int combined = bit_xor ? (a[row][k] ^ b[k][col]) : (a[row][k] & b[k][col]);
                            count += combined;
                        }
                        sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(sum) + static_cast<std::uint32_t>(count));
                        state[base + lane].reg[dest[i]] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(sum));
                    }
                }
            } else if ((opcode.rfind("mma.sp.sync.aligned.", 0) == 0 ||
                        opcode.rfind("mma.sp::ordered_metadata.sync.aligned.", 0) == 0) &&
                       opcode.find(".row.col.") != std::string::npos &&
                       (opcode.find(".s8.") != std::string::npos || opcode.find(".u8.") != std::string::npos) &&
                       opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".s32") == 0) {
                handled = true;
                const bool wide = opcode.find(".m16n8k64.") != std::string::npos;
                const bool narrow = opcode.find(".m16n8k32.") != std::string::npos;
                if (!wide && !narrow) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool sat = opcode.find(".satfinite.") != std::string::npos;
                std::string stem = opcode.substr(0, opcode.size() - 4);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                if ((atype != "s8" && atype != "u8") || (btype != "s8" && btype != "u8"))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                std::string meta, selector_text;
                next(meta); next(selector_text);
                const unsigned selector = static_cast<unsigned>(number(selector_text));
                if (selector > (wide ? 0u : 1u)) throw std::runtime_error("invalid sparse mma selector");
                if (dest.size() != 4 || cf.size() != 4 || af.size() != (wide ? 4u : 2u) || bf.size() != (wide ? 4u : 2u))
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!meta.empty() && meta[0] == '%') inst.src.push_back(reg_id(meta));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, bool sign) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    auto raw = static_cast<int>((bits >> (8 * index)) & 0xffu);
                    if (sign && raw >= 128) raw -= 256;
                    return raw;
                };
                auto index_of = [&](unsigned group, unsigned row, unsigned chunk_col, unsigned which) {
                    unsigned tid = wide ? group * 4 + (chunk_col >= 32 ? 2u : 0u) + (row >= 8 ? 1u : 0u)
                                        : group * 4 + selector * 2 + (row >= 8 ? 1u : 0u);
                    unsigned local = wide ? (chunk_col % 32) / 4 : chunk_col / 4;
                    auto bits = static_cast<std::uint32_t>(state[base + tid].reg[meta]);
                    return (bits >> (local * 4 + which * 2)) & 3u;
                };
                int a[16][64] = {};
                int b[64][8] = {};
                const unsigned kdim = wide ? 64u : 32u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    unsigned acount = wide ? 16u : 8u;
                    for (unsigned i = 0; i < acount; ++i) {
                        unsigned row = wide ? ((i < 4 || (i >= 8 && i < 12)) ? group : group + 8)
                                            : (i < 4 ? group : group + 8);
                        unsigned first = tidg * 8 + (wide && i >= 8 ? 32u : 0u);
                        unsigned chunk_col = first + ((i & 3u) / 2u) * 4;
                        unsigned column = chunk_col + index_of(group, row, chunk_col, i & 1u);
                        a[row][column] = element(lane, af[i / 4], i & 3, atype == "s8");
                    }
                    unsigned bcount = wide ? 16u : 8u;
                    for (unsigned i = 0; i < bcount; ++i) {
                        unsigned row = tidg * 4 + (i & 3) + (i / 4) * 16;
                        b[row][group] = element(lane, bf[i / 4], i & 3, btype == "s8");
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        std::int64_t sum = static_cast<std::int32_t>(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < kdim; ++k) sum += static_cast<std::int64_t>(a[row][k]) * b[k][col];
                        if (sat) {
                            if (sum > 2147483647LL) sum = 2147483647LL;
                            if (sum < -2147483648LL) sum = -2147483648LL;
                        } else {
                            sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(sum));
                        }
                        state[base + lane].reg[dest[i]] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<std::int32_t>(sum)));
                    }
                }
            } else if ((opcode.rfind("mma.sp.sync.aligned.", 0) == 0 ||
                        opcode.rfind("mma.sp::ordered_metadata.sync.aligned.", 0) == 0) &&
                       opcode.find(".row.col.") != std::string::npos &&
                       (opcode.find(".s4.") != std::string::npos || opcode.find(".u4.") != std::string::npos) &&
                       opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".s32") == 0) {
                handled = true;
                const bool wide = opcode.find(".m16n8k128.") != std::string::npos;
                const bool narrow = opcode.find(".m16n8k64.") != std::string::npos;
                if (!wide && !narrow) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool sat = opcode.find(".satfinite.") != std::string::npos;
                std::string stem = opcode.substr(0, opcode.size() - 4);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                if ((atype != "s4" && atype != "u4") || (btype != "s4" && btype != "u4"))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                std::string meta, selector_text;
                next(meta); next(selector_text);
                const unsigned selector = static_cast<unsigned>(number(selector_text));
                if (selector > (wide ? 0u : 1u)) throw std::runtime_error("invalid sparse mma selector");
                if (dest.size() != 4 || cf.size() != 4 || af.size() != (wide ? 4u : 2u) || bf.size() != (wide ? 4u : 2u))
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!meta.empty() && meta[0] == '%') inst.src.push_back(reg_id(meta));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, bool sign) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    auto raw = static_cast<int>((bits >> (4 * index)) & 0xfu);
                    if (sign && raw >= 8) raw -= 16;
                    return raw;
                };
                auto index_of = [&](unsigned group, unsigned row, unsigned chunk_col, unsigned which) {
                    unsigned tid = wide ? group * 4 + (chunk_col >= 64 ? 2u : 0u) + (row >= 8 ? 1u : 0u)
                                        : group * 4 + selector * 2 + (row >= 8 ? 1u : 0u);
                    unsigned local = wide ? (chunk_col % 64) / 8 : chunk_col / 8;
                    auto bits = static_cast<std::uint32_t>(state[base + tid].reg[meta]);
                    return (bits >> (local * 4 + which * 2)) & 3u;
                };
                int a[16][128] = {};
                int b[128][8] = {};
                const unsigned kdim = wide ? 128u : 64u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    unsigned acount = wide ? 32u : 16u;
                    for (unsigned i = 0; i < acount; ++i) {
                        unsigned row = wide ? ((i < 8 || (i >= 16 && i < 24)) ? group : group + 8)
                                            : (i < 8 ? group : group + 8);
                        unsigned first = tidg * 16 + (wide && i >= 16 ? 64u : 0u);
                        unsigned chunk_col = first + ((i & 7u) / 4u) * 8;
                        unsigned pair = index_of(group, row, chunk_col, (i & 3u) / 2u);
                        unsigned column = chunk_col + pair * 2 + (i & 1u);
                        a[row][column] = element(lane, af[i / 8], i & 7, atype == "s4");
                    }
                    unsigned bcount = wide ? 32u : 16u;
                    for (unsigned i = 0; i < bcount; ++i) {
                        unsigned row = tidg * 8 + (i & 7) + (i / 8) * 32;
                        b[row][group] = element(lane, bf[i / 8], i & 7, btype == "s4");
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        std::int64_t sum = static_cast<std::int32_t>(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < kdim; ++k) sum += static_cast<std::int64_t>(a[row][k]) * b[k][col];
                        if (sat) {
                            if (sum > 2147483647LL) sum = 2147483647LL;
                            if (sum < -2147483648LL) sum = -2147483648LL;
                        } else {
                            sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(sum));
                        }
                        state[base + lane].reg[dest[i]] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<std::int32_t>(sum)));
                    }
                }
            } else if ((opcode.rfind("mma.sp.sync.aligned.m16n8k128.row.col.kind::mxf4", 0) == 0 ||
                        opcode.rfind("mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4", 0) == 0) &&
                       opcode.find(".block_scale") != std::string::npos &&
                       opcode.find(".e2m1.e2m1.f32.") != std::string::npos &&
                       opcode.size() >= 6 &&
                       (opcode.compare(opcode.size() - 6, 6, ".ue8m0") == 0 ||
                        opcode.compare(opcode.size() - 6, 6, ".ue4m3") == 0)) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool nv = opcode.find(".kind::mxf4nvf4.") != std::string::npos;
                const bool plain = opcode.find(".kind::mxf4.") != std::string::npos;
                if (nv == plain) throw std::runtime_error("unsupported PTX instruction " + opcode);
                const bool scale4 = opcode.find(".scale_vec::4X.") != std::string::npos;
                const bool scale2 = opcode.find(".scale_vec::2X.") != std::string::npos ||
                                    (plain && opcode.find(".scale_vec::") == std::string::npos);
                const bool ue4 = opcode.compare(opcode.size() - 6, 6, ".ue4m3") == 0;
                if ((!scale2 && !scale4) || (scale2 && scale4) || (plain && (scale4 || ue4)) ||
                    (nv && opcode.find(".scale_vec::") == std::string::npos) || (ue4 && !scale4))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                auto clean = [](std::string text) {
                    std::string out;
                    for (char ch : text)
                        if (ch != '{' && ch != '}' && ch != ',') out.push_back(ch);
                    return out;
                };
                std::string meta, selector_text, scale_a, byte_a, thread_a, scale_b, byte_b, thread_b;
                next(meta); next(selector_text);
                next(scale_a); next(byte_a); next(thread_a); next(scale_b); next(byte_b); next(thread_b);
                if (number(selector_text) != 0) throw std::runtime_error("invalid sparse mma selector");
                const unsigned byte_id_a = static_cast<unsigned>(number(clean(byte_a)));
                const unsigned thread_id_a = static_cast<unsigned>(number(clean(thread_a)));
                const unsigned byte_id_b = static_cast<unsigned>(number(clean(byte_b)));
                const unsigned thread_id_b = static_cast<unsigned>(number(clean(thread_b)));
                const unsigned chunks = scale4 ? 4u : 2u;
                if (thread_id_a > 1 || thread_id_b > 3 ||
                    (scale4 && (byte_id_a != 0 || byte_id_b != 0)) ||
                    (scale2 && ((byte_id_a != 0 && byte_id_a != 2) || (byte_id_b != 0 && byte_id_b != 2))))
                    throw std::runtime_error("invalid mma scale selector");
                if (dest.size() != 4 || cf.size() != 4 || af.size() != 4 || bf.size() != 4)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!meta.empty() && meta[0] == '%') inst.src.push_back(reg_id(meta));
                if (!scale_a.empty() && scale_a[0] == '%') inst.src.push_back(reg_id(scale_a));
                if (!scale_b.empty() && scale_b[0] == '%') inst.src.push_back(reg_id(scale_b));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return e2m1_to_float((bits >> (4 * index)) & 0xfu);
                };
                auto index_of = [&](unsigned group, unsigned row, unsigned chunk_col, unsigned which) {
                    unsigned tid = group * 4 + (chunk_col >= 64 ? 2u : 0u) + (row >= 8 ? 1u : 0u);
                    unsigned local = (chunk_col % 64) / 8;
                    auto bits = static_cast<std::uint32_t>(state[base + tid].reg[meta]);
                    return (bits >> (local * 4 + which * 2)) & 3u;
                };
                auto scale_value = [&](unsigned lane, const std::string& reg, unsigned byte) {
                    auto bits = static_cast<std::uint32_t>(operand(state[base + lane], reg, base + lane, threads));
                    auto raw = static_cast<std::uint8_t>((bits >> (8 * byte)) & 0xffu);
                    return ue4 ? ue4m3_to_float(raw) : ue8m0_to_float(raw);
                };
                float a[16][128] = {};
                float b[128][8] = {};
                float scale_a_row[16][4] = {};
                float scale_b_col[4][8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 32; ++i) {
                        unsigned row = (i < 8 || (i >= 16 && i < 24)) ? group : group + 8;
                        unsigned first = tidg * 16 + (i >= 16 ? 64u : 0u);
                        unsigned chunk_col = first + ((i & 7u) / 4u) * 8;
                        unsigned pair = index_of(group, row, chunk_col, (i & 3u) / 2u);
                        unsigned column = chunk_col + pair * 2 + (i & 1u);
                        a[row][column] = element(lane, af[i / 8], i & 7);
                    }
                    for (unsigned i = 0; i < 32; ++i) {
                        unsigned row = tidg * 8 + (i & 7) + (i / 8) * 32;
                        b[row][group] = element(lane, bf[i / 8], i & 7);
                    }
                    const bool owns_a = thread_id_a == 0 ? tidg < 2 : tidg >= 2;
                    if (owns_a) {
                        unsigned row = group + (tidg & 1u) * 8;
                        for (unsigned chunk = 0; chunk < chunks; ++chunk)
                            scale_a_row[row][chunk] = scale_value(lane, scale_a, byte_id_a + chunk);
                    }
                    if (tidg == thread_id_b) {
                        for (unsigned chunk = 0; chunk < chunks; ++chunk)
                            scale_b_col[chunk][group] = scale_value(lane, scale_b, byte_id_b + chunk);
                    }
                }
                const unsigned chunk_k = 128u / chunks;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = bits_float(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < 128; ++k) {
                            unsigned chunk = k / chunk_k;
                            sum = std::fma(a[row][k] * scale_a_row[row][chunk],
                                           b[k][col] * scale_b_col[chunk][col], sum);
                        }
                        state[base + lane].reg[dest[i]] = float_bits(sum);
                    }
                }
            } else if ((opcode.rfind("mma.sp.sync.aligned.m16n8k64.row.col.kind::mxf8f6f4.block_scale", 0) == 0 ||
                        opcode.rfind("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.kind::mxf8f6f4.block_scale", 0) == 0) &&
                       opcode.size() >= 6 && opcode.compare(opcode.size() - 6, 6, ".ue8m0") == 0) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                if (opcode.find(".scale_vec::") != std::string::npos &&
                    opcode.find(".scale_vec::1X.") == std::string::npos)
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::string stem = opcode.substr(0, opcode.size() - 6);
                auto sdot = stem.rfind('.');
                if (sdot == std::string::npos || stem.substr(sdot + 1) != "f32")
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                stem.resize(sdot);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                stem.resize(adot == std::string::npos ? 0 : adot);
                auto ddot = stem.rfind('.');
                std::string dtype = ddot == std::string::npos ? "" : stem.substr(ddot + 1);
                auto known = [](const std::string& type) {
                    return type == "e4m3" || type == "e5m2" || type == "e3m2" || type == "e2m3" || type == "e2m1";
                };
                if (!known(atype) || !known(btype) || dtype != "f32")
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                auto clean = [](std::string text) {
                    std::string out;
                    for (char ch : text)
                        if (ch != '{' && ch != '}' && ch != ',') out.push_back(ch);
                    return out;
                };
                std::string meta, selector_text, scale_a, byte_a, thread_a, scale_b, byte_b, thread_b;
                next(meta); next(selector_text);
                next(scale_a); next(byte_a); next(thread_a); next(scale_b); next(byte_b); next(thread_b);
                if (number(selector_text) != 0) throw std::runtime_error("invalid sparse mma selector");
                const unsigned byte_id_a = static_cast<unsigned>(number(clean(byte_a)));
                const unsigned thread_id_a = static_cast<unsigned>(number(clean(thread_a)));
                const unsigned byte_id_b = static_cast<unsigned>(number(clean(byte_b)));
                const unsigned thread_id_b = static_cast<unsigned>(number(clean(thread_b)));
                if (byte_id_a > 3 || byte_id_b > 3 || thread_id_a > 1 || thread_id_b > 3)
                    throw std::runtime_error("invalid mma scale selector");
                if (dest.size() != 4 || cf.size() != 4 || af.size() != 4 || bf.size() != 4)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!meta.empty() && meta[0] == '%') inst.src.push_back(reg_id(meta));
                if (!scale_a.empty() && scale_a[0] == '%') inst.src.push_back(reg_id(scale_a));
                if (!scale_b.empty() && scale_b[0] == '%') inst.src.push_back(reg_id(scale_b));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, const std::string& type) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return narrow_float(static_cast<std::uint8_t>((bits >> (8 * index)) & 0xffu), type);
                };
                auto index_of = [&](unsigned group, unsigned row, unsigned chunk_col, unsigned which) {
                    unsigned tid = group * 4 + (chunk_col >= 32 ? 2u : 0u) + (row >= 8 ? 1u : 0u);
                    unsigned local = (chunk_col % 32) / 4;
                    auto bits = static_cast<std::uint32_t>(state[base + tid].reg[meta]);
                    return (bits >> (local * 4 + which * 2)) & 3u;
                };
                float a[16][64] = {};
                float b[64][8] = {};
                float scale_a_row[16] = {};
                float scale_b_col[8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned row = (i < 4 || (i >= 8 && i < 12)) ? group : group + 8;
                        unsigned first = tidg * 8 + (i >= 8 ? 32u : 0u);
                        unsigned chunk_col = first + ((i & 3u) / 2u) * 4;
                        unsigned column = chunk_col + index_of(group, row, chunk_col, i & 1u);
                        a[row][column] = element(lane, af[i / 4], i & 3, atype);
                    }
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned row = tidg * 4 + (i & 3) + (i / 4) * 16;
                        b[row][group] = element(lane, bf[i / 4], i & 3, btype);
                    }
                    const bool owns_a = thread_id_a == 0 ? tidg < 2 : tidg >= 2;
                    if (owns_a) {
                        unsigned row = group + (tidg & 1u) * 8;
                        auto bits = static_cast<std::uint32_t>(operand(state[base + lane], scale_a, base + lane, threads));
                        scale_a_row[row] = ue8m0_to_float(static_cast<std::uint8_t>((bits >> (8 * byte_id_a)) & 0xffu));
                    }
                    if (tidg == thread_id_b) {
                        auto bits = static_cast<std::uint32_t>(operand(state[base + lane], scale_b, base + lane, threads));
                        scale_b_col[group] = ue8m0_to_float(static_cast<std::uint8_t>((bits >> (8 * byte_id_b)) & 0xffu));
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = bits_float(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < 64; ++k)
                            sum = std::fma(a[row][k] * scale_a_row[row], b[k][col] * scale_b_col[col], sum);
                        state[base + lane].reg[dest[i]] = float_bits(sum);
                    }
                }
            } else if ((opcode.rfind("mma.sp.sync.aligned.m16n8k64.row.col.kind::f8f6f4.", 0) == 0 ||
                        opcode.rfind("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.kind::f8f6f4.", 0) == 0) &&
                       opcode.find(".block_scale") == std::string::npos &&
                       opcode.size() >= 4 &&
                       (opcode.compare(opcode.size() - 4, 4, ".f32") == 0 || opcode.compare(opcode.size() - 4, 4, ".f16") == 0)) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool half_accum = opcode.compare(opcode.size() - 4, 4, ".f16") == 0;
                std::string stem = opcode.substr(0, opcode.size() - 4);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                stem.resize(adot == std::string::npos ? 0 : adot);
                auto ddot = stem.rfind('.');
                std::string dtype = ddot == std::string::npos ? "" : stem.substr(ddot + 1);
                auto known = [](const std::string& type) {
                    return type == "e4m3" || type == "e5m2" || type == "e3m2" || type == "e2m3" || type == "e2m1";
                };
                if (!known(atype) || !known(btype) || dtype != (half_accum ? "f16" : "f32"))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                std::string meta, selector_text;
                next(meta); next(selector_text);
                if (number(selector_text) != 0) throw std::runtime_error("invalid sparse mma selector");
                const unsigned accum_regs = half_accum ? 2u : 4u;
                if (dest.size() != accum_regs || cf.size() != accum_regs || af.size() != 4 || bf.size() != 4)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!meta.empty() && meta[0] == '%') inst.src.push_back(reg_id(meta));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, const std::string& type) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return narrow_float(static_cast<std::uint8_t>((bits >> (8 * index)) & 0xffu), type);
                };
                auto index_of = [&](unsigned group, unsigned row, unsigned chunk_col, unsigned which) {
                    unsigned tid = group * 4 + (chunk_col >= 32 ? 2u : 0u) + (row >= 8 ? 1u : 0u);
                    unsigned local = (chunk_col % 32) / 4;
                    auto bits = static_cast<std::uint32_t>(state[base + tid].reg[meta]);
                    return (bits >> (local * 4 + which * 2)) & 3u;
                };
                float a[16][64] = {};
                float b[64][8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned row = (i < 4 || (i >= 8 && i < 12)) ? group : group + 8;
                        unsigned first = tidg * 8 + (i >= 8 ? 32u : 0u);
                        unsigned chunk_col = first + ((i & 3u) / 2u) * 4;
                        unsigned column = chunk_col + index_of(group, row, chunk_col, i & 1u);
                        a[row][column] = element(lane, af[i / 4], i & 3, atype);
                    }
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned row = tidg * 4 + (i & 3) + (i / 4) * 16;
                        b[row][group] = element(lane, bf[i / 4], i & 3, btype);
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = 0;
                        if (half_accum) {
                            auto bits = static_cast<std::uint32_t>(state[base + lane].reg[cf[i / 2]]);
                            sum = half_to_float(static_cast<std::uint16_t>((i & 1) ? bits >> 16 : bits));
                        } else {
                            sum = bits_float(state[base + lane].reg[cf[i]]);
                        }
                        for (unsigned k = 0; k < 64; ++k) sum = std::fma(a[row][k], b[k][col], sum);
                        if (half_accum) {
                            auto& slot = state[base + lane].reg[dest[i / 2]];
                            auto narrowed = float_to_half(sum);
                            if ((i & 1) == 0) slot = narrowed;
                            else slot |= static_cast<std::uint32_t>(narrowed) << 16;
                        } else {
                            state[base + lane].reg[dest[i]] = float_bits(sum);
                        }
                    }
                }
            } else if ((opcode.rfind("mma.sp.sync.aligned.", 0) == 0 ||
                        opcode.rfind("mma.sp::ordered_metadata.sync.aligned.", 0) == 0) &&
                       opcode.find(".row.col.f32.") != std::string::npos &&
                       opcode.find(".m16n8k64.") != std::string::npos &&
                       opcode.find(".kind") == std::string::npos &&
                       (opcode.find(".e4m3.") != std::string::npos || opcode.find(".e5m2.") != std::string::npos) &&
                       opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f32") == 0) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                std::string stem = opcode.substr(0, opcode.size() - 4);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                if ((atype != "e4m3" && atype != "e5m2") || (btype != "e4m3" && btype != "e5m2"))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                std::string meta, selector_text;
                next(meta); next(selector_text);
                if (number(selector_text) != 0) throw std::runtime_error("invalid sparse mma selector");
                if (dest.size() != 4 || cf.size() != 4 || af.size() != 4 || bf.size() != 4)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!meta.empty() && meta[0] == '%') inst.src.push_back(reg_id(meta));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, bool e5m2) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return fp8_to_float(static_cast<std::uint8_t>((bits >> (8 * index)) & 0xffu), e5m2);
                };
                auto index_of = [&](unsigned group, unsigned row, unsigned chunk_col, unsigned which) {
                    unsigned tid = group * 4 + (chunk_col >= 32 ? 2u : 0u) + (row >= 8 ? 1u : 0u);
                    unsigned local = (chunk_col % 32) / 4;
                    auto bits = static_cast<std::uint32_t>(state[base + tid].reg[meta]);
                    return (bits >> (local * 4 + which * 2)) & 3u;
                };
                float a[16][64] = {};
                float b[64][8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned row = (i < 4 || (i >= 8 && i < 12)) ? group : group + 8;
                        unsigned first = tidg * 8 + (i >= 8 ? 32u : 0u);
                        unsigned chunk_col = first + ((i & 3u) / 2u) * 4;
                        unsigned column = chunk_col + index_of(group, row, chunk_col, i & 1u);
                        a[row][column] = element(lane, af[i / 4], i & 3, atype == "e5m2");
                    }
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned row = tidg * 4 + (i & 3) + (i / 4) * 16;
                        b[row][group] = element(lane, bf[i / 4], i & 3, btype == "e5m2");
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = bits_float(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < 64; ++k) sum = std::fma(a[row][k], b[k][col], sum);
                        state[base + lane].reg[dest[i]] = float_bits(sum);
                    }
                }
            } else if ((opcode.rfind("mma.sp.sync.aligned.", 0) == 0 ||
                        opcode.rfind("mma.sp::ordered_metadata.sync.aligned.", 0) == 0) &&
                       opcode.find(".row.col.f32.tf32.tf32.f32") != std::string::npos) {
                handled = true;
                const bool wide = opcode.find(".m16n8k16.") != std::string::npos;
                const bool narrow = opcode.find(".m16n8k8.") != std::string::npos;
                if (!wide && !narrow) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                std::string meta, selector_text;
                next(meta); next(selector_text);
                const unsigned selector = static_cast<unsigned>(number(selector_text));
                if (selector > (wide ? 1u : 3u)) throw std::runtime_error("invalid sparse mma selector");
                if (dest.size() != 4 || cf.size() != 4 || af.size() != (wide ? 4u : 2u) || bf.size() != (wide ? 4u : 2u))
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!meta.empty() && meta[0] == '%') inst.src.push_back(reg_id(meta));
                unsigned base = active.front() - (active.front() % 32);
                auto tf32 = [&](unsigned lane, const std::string& reg) {
                    return bits_float(state[base + lane].reg[reg] & 0xffffe000u);
                };
                auto index_of = [&](unsigned group, unsigned row, unsigned firstcol) {
                    unsigned tid = wide ? group * 4 + selector * 2 + (firstcol >= 8 ? 1u : 0u)
                                        : group * 4 + selector;
                    unsigned local = wide ? (firstcol % 8) / 2 : firstcol / 2;
                    auto bits = static_cast<std::uint32_t>(state[base + tid].reg[meta]);
                    unsigned nibble = (bits >> (local * 4 + (row >= 8 ? 16u : 0u))) & 0xfu;
                    return nibble == 0xeu ? 1u : 0u;
                };
                float a[16][16] = {};
                float b[16][8] = {};
                const unsigned kdim = wide ? 16u : 8u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    unsigned acount = wide ? 4u : 2u;
                    for (unsigned i = 0; i < acount; ++i) {
                        unsigned row = (i & 1u) ? group + 8 : group;
                        unsigned first = tidg * 2 + (wide && i >= 2 ? 8u : 0u);
                        a[row][first + index_of(group, row, first)] = tf32(lane, af[i]);
                    }
                    unsigned bcount = wide ? 4u : 2u;
                    for (unsigned i = 0; i < bcount; ++i)
                        b[tidg + i * 4][group] = tf32(lane, bf[i]);
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = bits_float(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < kdim; ++k) sum += a[row][k] * b[k][col];
                        state[base + lane].reg[dest[i]] = float_bits(sum);
                    }
                }
            } else if ((opcode.rfind("mma.sp.sync.aligned.", 0) == 0 ||
                        opcode.rfind("mma.sp::ordered_metadata.sync.aligned.", 0) == 0) &&
                       opcode.find(".row.col.") != std::string::npos &&
                       ((opcode.find(".f16.f16.f32") != std::string::npos || opcode.find(".bf16.bf16.f32") != std::string::npos) &&
                        opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f32") == 0 ||
                        opcode.find(".f16.f16.f16") != std::string::npos &&
                        opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f16") == 0)) {
                handled = true;
                const bool wide = opcode.find(".m16n8k32.") != std::string::npos;
                const bool narrow = opcode.find(".m16n8k16.") != std::string::npos;
                if (!wide && !narrow) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool bf16 = opcode.find(".bf16.") != std::string::npos;
                const bool half_accum = opcode.find(".f16.f16.f16") != std::string::npos;
                if (half_accum && (bf16 || opcode.find(".row.col.f16.f16.f16.f16") == std::string::npos))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                std::string meta, selector_text;
                next(meta); next(selector_text);
                const unsigned selector = static_cast<unsigned>(number(selector_text));
                if (selector > (wide ? 1u : 3u)) throw std::runtime_error("invalid sparse mma selector");
                const unsigned accum_regs = half_accum ? 2u : 4u;
                if (dest.size() != accum_regs || cf.size() != accum_regs || af.size() != (wide ? 4u : 2u) || bf.size() != (wide ? 4u : 2u))
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!meta.empty() && meta[0] == '%') inst.src.push_back(reg_id(meta));
                unsigned base = active.front() - (active.front() % 32);
                auto half = [&](unsigned lane, const std::string& reg, unsigned index) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    auto narrowed = static_cast<std::uint16_t>(bits >> (16 * index));
                    return bf16 ? bf16_to_float(narrowed) : half_to_float(narrowed);
                };
                auto metadata_lane = [&](unsigned group, bool high_row) {
                    if (!wide) return group * 4 + selector;
                    return group * 4 + selector * 2 + (high_row ? 1u : 0u);
                };
                auto index_of = [&](unsigned group, unsigned row, unsigned chunk, unsigned which) {
                    unsigned lane = metadata_lane(group, row >= 8);
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[meta]);
                    unsigned shift = chunk * 4 + which * 2;
                    if (!wide && row >= 8) shift += 16;
                    return (bits >> shift) & 3u;
                };
                float a[16][32] = {};
                float b[32][8] = {};
                const unsigned kdim = wide ? 32u : 16u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    unsigned chunks = wide ? 2u : 1u;
                    for (unsigned chunk = 0; chunk < chunks; ++chunk) {
                        for (unsigned row_half = 0; row_half < 2; ++row_half) {
                            unsigned row = group + row_half * 8;
                            unsigned packed = chunk * 4 + row_half * 2;
                            unsigned first = tidg * 4 + chunk * 16;
                            for (unsigned which = 0; which < 2; ++which) {
                                unsigned column = first + index_of(group, row, tidg + chunk * 4, which);
                                a[row][column] = half(lane, af[packed / 2], which);
                            }
                        }
                    }
                    unsigned bcount = wide ? 8u : 4u;
                    for (unsigned i = 0; i < bcount; ++i) {
                        unsigned row = tidg * 2 + (i & 1) + (i / 2) * 8;
                        b[row][group] = half(lane, bf[i / 2], i & 1);
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = 0;
                        if (half_accum) {
                            auto bits = static_cast<std::uint32_t>(state[base + lane].reg[cf[i / 2]]);
                            sum = half_to_float(static_cast<std::uint16_t>((i & 1) ? bits >> 16 : bits));
                        } else {
                            sum = bits_float(state[base + lane].reg[cf[i]]);
                        }
                        for (unsigned k = 0; k < kdim; ++k) sum = std::fma(a[row][k], b[k][col], sum);
                        if (half_accum) {
                            auto& slot = state[base + lane].reg[dest[i / 2]];
                            auto narrowed = float_to_half(sum);
                            if ((i & 1) == 0) slot = narrowed;
                            else slot |= static_cast<std::uint32_t>(narrowed) << 16;
                        } else {
                            state[base + lane].reg[dest[i]] = float_bits(sum);
                        }
                    }
                }
            } else if (opcode.rfind("mma.sync.aligned.", 0) == 0 &&
                       opcode.find(".row.col.f64.f64.f64.f64") != std::string::npos &&
                       (opcode.find(".m8n8k4.") != std::string::npos || opcode.find(".m16n8k4.") != std::string::npos ||
                        opcode.find(".m16n8k8.") != std::string::npos || opcode.find(".m16n8k16.") != std::string::npos)) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                std::string stem = opcode;
                if (stem.size() >= 3 && stem.compare(stem.size() - 3, 3, ".rn") == 0) stem.resize(stem.size() - 3);
                if (stem.size() < 16 || stem.compare(stem.size() - 16, 16, ".f64.f64.f64.f64") != 0)
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                const bool m8 = stem.find(".m8n8k4.") != std::string::npos;
                const unsigned kdim = m8 ? 4u : stem.find(".m16n8k16.") != std::string::npos ? 16u
                                              : stem.find(".m16n8k8.") != std::string::npos ? 8u : 4u;
                const unsigned aregs = m8 ? 1u : kdim == 16 ? 8u : kdim == 8 ? 4u : 2u;
                const unsigned bregs = m8 ? 1u : kdim == 16 ? 4u : kdim == 8 ? 2u : 1u;
                const unsigned cregs = m8 ? 2u : 4u;
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                if (dest.size() != cregs || cf.size() != cregs || af.size() != aregs || bf.size() != bregs)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                double a[16][16] = {};
                double b[16][8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    if (m8) {
                        a[group][tidg] = bits_double(state[base + lane].reg[af[0]]);
                        b[tidg][group] = bits_double(state[base + lane].reg[bf[0]]);
                    } else {
                        for (unsigned i = 0; i < aregs; ++i) {
                            unsigned row = (i & 1u) ? group + 8 : group;
                            unsigned col = tidg + (i / 2) * 4;
                            a[row][col] = bits_double(state[base + lane].reg[af[i]]);
                        }
                        for (unsigned i = 0; i < bregs; ++i) {
                            unsigned row = tidg + i * 4;
                            b[row][group] = bits_double(state[base + lane].reg[bf[i]]);
                        }
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < cregs; ++i) {
                        unsigned row = m8 ? group : (i < 2 ? group : group + 8);
                        unsigned col = tidg * 2 + (i & 1u);
                        double sum = bits_double(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < kdim; ++k) sum = std::fma(a[row][k], b[k][col], sum);
                        state[base + lane].reg[dest[i]] = double_bits(sum);
                    }
                }
            } else if (opcode.rfind("mma.sync.aligned.m8n8k4.", 0) == 0 &&
                       opcode.find(".f16.f16.") != std::string::npos) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const auto layouts = opcode.find(".m8n8k4.");
                if (layouts == std::string::npos) throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::string rest = opcode.substr(layouts + 8);
                const bool a_row = rest.rfind("row.", 0) == 0;
                const bool a_col = rest.rfind("col.", 0) == 0;
                if (!a_row && !a_col) throw std::runtime_error("unsupported PTX instruction " + opcode);
                rest = rest.substr(4);
                const bool b_row = rest.rfind("row.", 0) == 0;
                const bool b_col = rest.rfind("col.", 0) == 0;
                const bool f32_accum = opcode.size() >= 16 && opcode.compare(opcode.size() - 16, 16, ".f32.f16.f16.f32") == 0;
                const bool f16_accum = opcode.size() >= 16 && opcode.compare(opcode.size() - 16, 16, ".f16.f16.f16.f16") == 0;
                if ((!b_row && !b_col) || (!f32_accum && !f16_accum))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                (void)a_col;
                (void)b_row;
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                const unsigned accum_regs = f32_accum ? 8u : 4u;
                if (dest.size() != accum_regs || cf.size() != accum_regs || af.size() != 2 || bf.size() != 2)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                auto half = [&](unsigned lane, const std::string& reg, unsigned index) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return half_to_float(static_cast<std::uint16_t>(bits >> (16 * index)));
                };
                float a[4][8][4] = {};
                float b[4][4][8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = (lane % 16) / 4;
                    bool high = lane >= 16;
                    for (unsigned i = 0; i < 4; ++i) {
                        float value = half(lane, af[i / 2], i & 1);
                        if (a_row) {
                            unsigned row = (lane % 4) + (high ? 4u : 0u);
                            a[group][row][i] = value;
                        } else {
                            unsigned row = (i % 4) + (high ? 4u : 0u);
                            a[group][row][lane % 4] = value;
                        }
                        float bvalue = half(lane, bf[i / 2], i & 1);
                        if (b_col) {
                            unsigned col = (lane % 4) + (high ? 4u : 0u);
                            b[group][i][col] = bvalue;
                        } else {
                            unsigned col = i + (high ? 4u : 0u);
                            b[group][lane % 4][col] = bvalue;
                        }
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = (lane % 16) / 4;
                    bool high = lane >= 16;
                    unsigned count = f32_accum ? 8u : 8u;
                    for (unsigned i = 0; i < count; ++i) {
                        unsigned row = 0, col = 0;
                        if (f32_accum) {
                            unsigned x = (lane & 1u) + (i & 2u);
                            row = high ? x + 4u : x;
                            col = (i & 4u) + (lane & 2u) + (i & 1u);
                        } else {
                            row = (lane % 4) + (high ? 4u : 0u);
                            col = i;
                        }
                        float sum = 0;
                        if (f32_accum) sum = bits_float(state[base + lane].reg[cf[i]]);
                        else {
                            auto bits = static_cast<std::uint32_t>(state[base + lane].reg[cf[i / 2]]);
                            sum = half_to_float(static_cast<std::uint16_t>((i & 1) ? bits >> 16 : bits));
                        }
                        for (unsigned k = 0; k < 4; ++k) sum += a[group][row][k] * b[group][k][col];
                        if (f32_accum) state[base + lane].reg[dest[i]] = float_bits(sum);
                        else {
                            auto& slot = state[base + lane].reg[dest[i / 2]];
                            auto narrowed = float_to_half(sum);
                            if ((i & 1) == 0) slot = narrowed;
                            else slot |= static_cast<std::uint32_t>(narrowed) << 16;
                        }
                    }
                }
            } else if ((opcode.rfind("mma.sync.aligned.m8n8k16.", 0) == 0 ||
                        opcode.rfind("mma.sync.aligned.m8n8k32.", 0) == 0) &&
                       opcode.find(".row.col.") != std::string::npos &&
                       opcode.find(".s32.") != std::string::npos &&
                       opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".s32") == 0) {
                handled = true;
                const bool bits4 = opcode.find(".m8n8k32.") != std::string::npos;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool sat = opcode.find(".satfinite.") != std::string::npos;
                std::string stem = opcode.substr(0, opcode.size() - 4);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                const bool types_ok = bits4 ? ((atype == "s4" || atype == "u4") && (btype == "s4" || btype == "u4"))
                                            : ((atype == "s8" || atype == "u8") && (btype == "s8" || btype == "u8"));
                if (!types_ok) throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                if (dest.size() != 2 || cf.size() != 2 || af.size() != 1 || bf.size() != 1)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                const unsigned width = bits4 ? 4u : 8u;
                const unsigned count = bits4 ? 8u : 4u;
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, bool sign) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    auto raw = static_cast<int>((bits >> (width * index)) & ((1u << width) - 1u));
                    if (sign && raw >= static_cast<int>(1u << (width - 1))) raw -= static_cast<int>(1u << width);
                    return raw;
                };
                int a[8][32] = {};
                int b[32][8] = {};
                const unsigned kdim = bits4 ? 32u : 16u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < count; ++i) {
                        unsigned col = tidg * count + i;
                        a[group][col] = element(lane, af[0], i, atype == "s8" || atype == "s4");
                        b[col][group] = element(lane, bf[0], i, btype == "s8" || btype == "s4");
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 2; ++i) {
                        unsigned col = tidg * 2 + i;
                        std::int64_t sum = static_cast<std::int32_t>(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < kdim; ++k) sum += static_cast<std::int64_t>(a[group][k]) * b[k][col];
                        if (sat) {
                            if (sum > 2147483647LL) sum = 2147483647LL;
                            if (sum < -2147483648LL) sum = -2147483648LL;
                        } else {
                            sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(sum));
                        }
                        state[base + lane].reg[dest[i]] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<std::int32_t>(sum)));
                    }
                }
            } else if (opcode.rfind("mma.sync.aligned.m16n8k64.row.col.kind::mxf4", 0) == 0 &&
                       opcode.find(".block_scale") != std::string::npos &&
                       opcode.find(".e2m1.e2m1.f32.") != std::string::npos &&
                       opcode.size() >= 6 &&
                       (opcode.compare(opcode.size() - 6, 6, ".ue8m0") == 0 ||
                        opcode.compare(opcode.size() - 6, 6, ".ue4m3") == 0)) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool nv = opcode.find(".kind::mxf4nvf4.") != std::string::npos;
                const bool plain = opcode.find(".kind::mxf4.") != std::string::npos;
                if (nv == plain) throw std::runtime_error("unsupported PTX instruction " + opcode);
                const bool scale4 = opcode.find(".scale_vec::4X.") != std::string::npos;
                const bool scale2 = opcode.find(".scale_vec::2X.") != std::string::npos ||
                                    (plain && opcode.find(".scale_vec::") == std::string::npos);
                const bool ue4 = opcode.compare(opcode.size() - 6, 6, ".ue4m3") == 0;
                if ((!scale2 && !scale4) || (scale2 && scale4) || (plain && (scale4 || ue4)) ||
                    (nv && opcode.find(".scale_vec::") == std::string::npos) || (ue4 && !scale4))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                auto clean = [](std::string text) {
                    std::string out;
                    for (char ch : text)
                        if (ch != '{' && ch != '}' && ch != ',') out.push_back(ch);
                    return out;
                };
                std::string scale_a, byte_a, thread_a, scale_b, byte_b, thread_b;
                next(scale_a); next(byte_a); next(thread_a); next(scale_b); next(byte_b); next(thread_b);
                const unsigned byte_id_a = static_cast<unsigned>(number(clean(byte_a)));
                const unsigned thread_id_a = static_cast<unsigned>(number(clean(thread_a)));
                const unsigned byte_id_b = static_cast<unsigned>(number(clean(byte_b)));
                const unsigned thread_id_b = static_cast<unsigned>(number(clean(thread_b)));
                const unsigned chunks = scale4 ? 4u : 2u;
                if (thread_id_a > 1 || thread_id_b > 3 ||
                    (scale4 && (byte_id_a != 0 || byte_id_b != 0)) ||
                    (scale2 && ((byte_id_a != 0 && byte_id_a != 2) || (byte_id_b != 0 && byte_id_b != 2))))
                    throw std::runtime_error("invalid mma scale selector");
                if (dest.size() != 4 || cf.size() != 4 || af.size() != 4 || bf.size() != 2)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!scale_a.empty() && scale_a[0] == '%') inst.src.push_back(reg_id(scale_a));
                if (!scale_b.empty() && scale_b[0] == '%') inst.src.push_back(reg_id(scale_b));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return e2m1_to_float((bits >> (4 * index)) & 0xfu);
                };
                auto scale_value = [&](unsigned lane, const std::string& reg, unsigned byte) {
                    auto bits = static_cast<std::uint32_t>(operand(state[base + lane], reg, base + lane, threads));
                    auto raw = static_cast<std::uint8_t>((bits >> (8 * byte)) & 0xffu);
                    return ue4 ? ue4m3_to_float(raw) : ue8m0_to_float(raw);
                };
                float a[16][64] = {};
                float b[64][8] = {};
                float scale_a_row[16][4] = {};
                float scale_b_col[4][8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 32; ++i) {
                        unsigned row = (i < 8 || (i >= 16 && i < 24)) ? group : group + 8;
                        unsigned col = tidg * 8 + (i & 7) + (i >= 16 ? 32u : 0u);
                        a[row][col] = element(lane, af[i / 8], i & 7);
                    }
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned row = tidg * 8 + (i & 7) + (i >= 8 ? 32u : 0u);
                        b[row][group] = element(lane, bf[i / 8], i & 7);
                    }
                    const bool owns_a = thread_id_a == 0 ? tidg < 2 : tidg >= 2;
                    if (owns_a) {
                        unsigned row = group + (tidg & 1u) * 8;
                        for (unsigned chunk = 0; chunk < chunks; ++chunk)
                            scale_a_row[row][chunk] = scale_value(lane, scale_a, byte_id_a + chunk);
                    }
                    if (tidg == thread_id_b) {
                        for (unsigned chunk = 0; chunk < chunks; ++chunk)
                            scale_b_col[chunk][group] = scale_value(lane, scale_b, byte_id_b + chunk);
                    }
                }
                const unsigned chunk_k = 64u / chunks;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = bits_float(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < 64; ++k) {
                            unsigned chunk = k / chunk_k;
                            sum = std::fma(a[row][k] * scale_a_row[row][chunk],
                                           b[k][col] * scale_b_col[chunk][col], sum);
                        }
                        state[base + lane].reg[dest[i]] = float_bits(sum);
                    }
                }
            } else if (opcode.rfind("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale", 0) == 0 &&
                       opcode.size() >= 6 && opcode.compare(opcode.size() - 6, 6, ".ue8m0") == 0) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                if (opcode.find(".scale_vec::") != std::string::npos &&
                    opcode.find(".scale_vec::1X.") == std::string::npos)
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::string stem = opcode.substr(0, opcode.size() - 6);
                auto sdot = stem.rfind('.');
                if (sdot == std::string::npos || stem.substr(sdot + 1) != "f32")
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                stem.resize(sdot);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                stem.resize(adot == std::string::npos ? 0 : adot);
                auto ddot = stem.rfind('.');
                std::string dtype = ddot == std::string::npos ? "" : stem.substr(ddot + 1);
                auto known = [](const std::string& type) {
                    return type == "e4m3" || type == "e5m2" || type == "e3m2" || type == "e2m3" || type == "e2m1";
                };
                if (!known(atype) || !known(btype) || dtype != "f32")
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                auto clean = [](std::string text) {
                    std::string out;
                    for (char ch : text)
                        if (ch != '{' && ch != '}' && ch != ',') out.push_back(ch);
                    return out;
                };
                std::string scale_a, byte_a, thread_a, scale_b, byte_b, thread_b;
                next(scale_a); next(byte_a); next(thread_a); next(scale_b); next(byte_b); next(thread_b);
                const unsigned byte_id_a = static_cast<unsigned>(number(clean(byte_a)));
                const unsigned thread_id_a = static_cast<unsigned>(number(clean(thread_a)));
                const unsigned byte_id_b = static_cast<unsigned>(number(clean(byte_b)));
                const unsigned thread_id_b = static_cast<unsigned>(number(clean(thread_b)));
                if (byte_id_a > 3 || byte_id_b > 3 || thread_id_a > 1 || thread_id_b > 3)
                    throw std::runtime_error("invalid mma scale selector");
                if (dest.size() != 4 || cf.size() != 4 || af.size() != 4 || bf.size() != 2)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                if (!scale_a.empty() && scale_a[0] == '%') inst.src.push_back(reg_id(scale_a));
                if (!scale_b.empty() && scale_b[0] == '%') inst.src.push_back(reg_id(scale_b));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, const std::string& type) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return narrow_float(static_cast<std::uint8_t>((bits >> (8 * index)) & 0xffu), type);
                };
                float a[16][32] = {};
                float b[32][8] = {};
                float scale_a_row[16] = {};
                float scale_b_col[8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned row = (i < 4 || (i >= 8 && i < 12)) ? group : group + 8;
                        unsigned col = tidg * 4 + (i & 3) + (i >= 8 ? 16u : 0u);
                        a[row][col] = element(lane, af[i / 4], i & 3, atype);
                    }
                    for (unsigned i = 0; i < 8; ++i) {
                        unsigned row = tidg * 4 + (i & 3) + (i >= 4 ? 16u : 0u);
                        b[row][group] = element(lane, bf[i / 4], i & 3, btype);
                    }
                    const bool owns_a = thread_id_a == 0 ? tidg < 2 : tidg >= 2;
                    if (owns_a) {
                        unsigned row = group + (tidg & 1u) * 8;
                        auto bits = static_cast<std::uint32_t>(operand(state[base + lane], scale_a, base + lane, threads));
                        scale_a_row[row] = ue8m0_to_float(static_cast<std::uint8_t>((bits >> (8 * byte_id_a)) & 0xffu));
                    }
                    if (tidg == thread_id_b) {
                        auto bits = static_cast<std::uint32_t>(operand(state[base + lane], scale_b, base + lane, threads));
                        scale_b_col[group] = ue8m0_to_float(static_cast<std::uint8_t>((bits >> (8 * byte_id_b)) & 0xffu));
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = bits_float(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < 32; ++k)
                            sum = std::fma(a[row][k] * scale_a_row[row], b[k][col] * scale_b_col[col], sum);
                        state[base + lane].reg[dest[i]] = float_bits(sum);
                    }
                }
            } else if (opcode.rfind("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.", 0) == 0 &&
                       opcode.find(".block_scale") == std::string::npos &&
                       opcode.size() >= 4 &&
                       (opcode.compare(opcode.size() - 4, 4, ".f32") == 0 || opcode.compare(opcode.size() - 4, 4, ".f16") == 0)) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool half_accum = opcode.compare(opcode.size() - 4, 4, ".f16") == 0;
                std::string stem = opcode.substr(0, opcode.size() - 4);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                stem.resize(adot == std::string::npos ? 0 : adot);
                auto ddot = stem.rfind('.');
                std::string dtype = ddot == std::string::npos ? "" : stem.substr(ddot + 1);
                auto known = [](const std::string& type) {
                    return type == "e4m3" || type == "e5m2" || type == "e3m2" || type == "e2m3" || type == "e2m1";
                };
                if (!known(atype) || !known(btype) || dtype != (half_accum ? "f16" : "f32"))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                const unsigned accum_regs = half_accum ? 2u : 4u;
                if (dest.size() != accum_regs || cf.size() != accum_regs || af.size() != 4 || bf.size() != 2)
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, const std::string& type) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return narrow_float(static_cast<std::uint8_t>((bits >> (8 * index)) & 0xffu), type);
                };
                float a[16][32] = {};
                float b[32][8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 16; ++i) {
                        unsigned row = (i < 4 || (i >= 8 && i < 12)) ? group : group + 8;
                        unsigned col = tidg * 4 + (i & 3) + (i >= 8 ? 16u : 0u);
                        a[row][col] = element(lane, af[i / 4], i & 3, atype);
                    }
                    for (unsigned i = 0; i < 8; ++i) {
                        unsigned row = tidg * 4 + (i & 3) + (i >= 4 ? 16u : 0u);
                        b[row][group] = element(lane, bf[i / 4], i & 3, btype);
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = 0;
                        if (half_accum) {
                            auto bits = static_cast<std::uint32_t>(state[base + lane].reg[cf[i / 2]]);
                            sum = half_to_float(static_cast<std::uint16_t>((i & 1) ? bits >> 16 : bits));
                        } else {
                            sum = bits_float(state[base + lane].reg[cf[i]]);
                        }
                        for (unsigned k = 0; k < 32; ++k) sum = std::fma(a[row][k], b[k][col], sum);
                        if (half_accum) {
                            auto& slot = state[base + lane].reg[dest[i / 2]];
                            auto narrowed = float_to_half(sum);
                            if ((i & 1) == 0) slot = narrowed;
                            else slot |= static_cast<std::uint32_t>(narrowed) << 16;
                        } else {
                            state[base + lane].reg[dest[i]] = float_bits(sum);
                        }
                    }
                }
            } else if (opcode.rfind("mma.sync.aligned.m16n8k", 0) == 0 &&
                       opcode.find(".row.col.") != std::string::npos &&
                       opcode.find(".kind") == std::string::npos &&
                       (opcode.find(".e4m3.") != std::string::npos || opcode.find(".e5m2.") != std::string::npos) &&
                       opcode.size() >= 4 &&
                       (opcode.compare(opcode.size() - 4, 4, ".f32") == 0 || opcode.compare(opcode.size() - 4, 4, ".f16") == 0)) {
                handled = true;
                const bool wide = opcode.find(".m16n8k32.") != std::string::npos;
                const bool narrow = opcode.find(".m16n8k16.") != std::string::npos;
                if (!wide && !narrow) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool half_accum = opcode.compare(opcode.size() - 4, 4, ".f16") == 0;
                auto type_at = [&](bool second) {
                    std::string stem = opcode.substr(0, opcode.size() - 4);
                    auto dot = stem.rfind('.');
                    std::string btype = dot == std::string::npos ? "" : stem.substr(dot + 1);
                    if (!second) {
                        stem.resize(dot == std::string::npos ? 0 : dot);
                        dot = stem.rfind('.');
                        return dot == std::string::npos ? std::string() : stem.substr(dot + 1);
                    }
                    return btype;
                };
                const std::string atype = type_at(false);
                const std::string btype = type_at(true);
                if ((atype != "e4m3" && atype != "e5m2") || (btype != "e4m3" && btype != "e5m2"))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                const unsigned accum_regs = half_accum ? 2u : 4u;
                if (dest.size() != accum_regs || cf.size() != accum_regs ||
                    af.size() != (wide ? 4u : 2u) || bf.size() != (wide ? 2u : 1u))
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, bool e5m2) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    return fp8_to_float(static_cast<std::uint8_t>((bits >> (8 * index)) & 0xffu), e5m2);
                };
                float a[16][32] = {};
                float b[32][8] = {};
                const unsigned kdim = wide ? 32u : 16u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    unsigned acount = wide ? 16u : 8u;
                    for (unsigned i = 0; i < acount; ++i) {
                        unsigned row = wide ? ((i < 4 || (i >= 8 && i < 12)) ? group : group + 8)
                                            : (i < 4 ? group : group + 8);
                        unsigned col = tidg * 4 + (i & 3) + (wide && i >= 8 ? 16u : 0u);
                        a[row][col] = element(lane, af[i / 4], i & 3, atype == "e5m2");
                    }
                    unsigned bcount = wide ? 8u : 4u;
                    for (unsigned i = 0; i < bcount; ++i) {
                        unsigned row = tidg * 4 + (i & 3) + (wide && i >= 4 ? 16u : 0u);
                        unsigned col = group;
                        b[row][col] = element(lane, bf[i / 4], i & 3, btype == "e5m2");
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = 0;
                        if (half_accum) {
                            auto bits = static_cast<std::uint32_t>(state[base + lane].reg[cf[i / 2]]);
                            sum = half_to_float(static_cast<std::uint16_t>((i & 1) ? bits >> 16 : bits));
                        } else {
                            sum = bits_float(state[base + lane].reg[cf[i]]);
                        }
                        for (unsigned k = 0; k < kdim; ++k) sum = std::fma(a[row][k], b[k][col], sum);
                        if (half_accum) {
                            auto& slot = state[base + lane].reg[dest[i / 2]];
                            auto narrowed = float_to_half(sum);
                            if ((i & 1) == 0) slot = narrowed;
                            else slot |= static_cast<std::uint32_t>(narrowed) << 16;
                        } else {
                            state[base + lane].reg[dest[i]] = float_bits(sum);
                        }
                    }
                }
            } else if (opcode.rfind("mma.sync.aligned.m16n8k", 0) == 0 &&
                       opcode.find(".row.col.") != std::string::npos &&
                       opcode.find(".s32.") != std::string::npos &&
                       (opcode.find(".s4.") != std::string::npos || opcode.find(".u4.") != std::string::npos) &&
                       opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".s32") == 0) {
                handled = true;
                const bool wide = opcode.find(".m16n8k64.") != std::string::npos;
                const bool narrow = opcode.find(".m16n8k32.") != std::string::npos;
                if (!wide && !narrow) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool sat = opcode.find(".satfinite.") != std::string::npos;
                std::string stem = opcode.substr(0, opcode.size() - 4);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                if ((atype != "s4" && atype != "u4") || (btype != "s4" && btype != "u4"))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                if (dest.size() != 4 || cf.size() != 4 || af.size() != (wide ? 4u : 2u) || bf.size() != (wide ? 2u : 1u))
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, bool sign) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    auto raw = static_cast<int>((bits >> (4 * index)) & 0xfu);
                    if (sign && raw >= 8) raw -= 16;
                    return raw;
                };
                int a[16][64] = {};
                int b[64][8] = {};
                const unsigned kdim = wide ? 64u : 32u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    unsigned acount = wide ? 32u : 16u;
                    for (unsigned i = 0; i < acount; ++i) {
                        unsigned row = wide ? ((i < 8 || (i >= 16 && i < 24)) ? group : group + 8)
                                            : (i < 8 ? group : group + 8);
                        unsigned col = tidg * 8 + (i & 7) + (wide && i >= 16 ? 32u : 0u);
                        a[row][col] = element(lane, af[i / 8], i & 7, atype == "s4");
                    }
                    unsigned bcount = wide ? 16u : 8u;
                    for (unsigned i = 0; i < bcount; ++i) {
                        unsigned row = tidg * 8 + (i & 7) + (wide && i >= 8 ? 32u : 0u);
                        unsigned col = group;
                        b[row][col] = element(lane, bf[i / 8], i & 7, btype == "s4");
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        std::int64_t sum = static_cast<std::int32_t>(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < kdim; ++k) sum += static_cast<std::int64_t>(a[row][k]) * b[k][col];
                        if (sat) {
                            if (sum > 2147483647LL) sum = 2147483647LL;
                            if (sum < -2147483648LL) sum = -2147483648LL;
                        } else {
                            sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(sum));
                        }
                        state[base + lane].reg[dest[i]] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<std::int32_t>(sum)));
                    }
                }
            } else if (opcode.rfind("mma.sync.aligned.m16n8k", 0) == 0 &&
                       opcode.find(".row.col.") != std::string::npos &&
                       opcode.find(".s32.") != std::string::npos &&
                       (opcode.find(".s8.") != std::string::npos || opcode.find(".u8.") != std::string::npos) &&
                       opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".s32") == 0) {
                handled = true;
                const bool wide = opcode.find(".m16n8k32.") != std::string::npos;
                const bool narrow = opcode.find(".m16n8k16.") != std::string::npos;
                if (!wide && !narrow) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool sat = opcode.find(".satfinite.") != std::string::npos;
                // The opcode ends with .atype.btype.s32, so the two element types are the tokens before the final .s32.
                std::string stem = opcode.substr(0, opcode.size() - 4);
                auto bdot = stem.rfind('.');
                std::string btype = bdot == std::string::npos ? "" : stem.substr(bdot + 1);
                stem.resize(bdot == std::string::npos ? 0 : bdot);
                auto adot = stem.rfind('.');
                std::string atype = adot == std::string::npos ? "" : stem.substr(adot + 1);
                if ((atype != "s8" && atype != "u8") || (btype != "s8" && btype != "u8"))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                if (dest.size() != 4 || cf.size() != 4 || af.size() != (wide ? 4u : 2u) || bf.size() != (wide ? 2u : 1u))
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                auto element = [&](unsigned lane, const std::string& reg, unsigned index, bool sign) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    auto raw = static_cast<int>((bits >> (8 * index)) & 0xffu);
                    if (sign && raw >= 128) raw -= 256;
                    return raw;
                };
                int a[16][32] = {};
                int b[32][8] = {};
                const unsigned kdim = wide ? 32u : 16u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    unsigned acount = wide ? 16u : 8u;
                    for (unsigned i = 0; i < acount; ++i) {
                        unsigned row = wide ? ((i < 4 || (i >= 8 && i < 12)) ? group : group + 8)
                                            : (i < 4 ? group : group + 8);
                        unsigned col = tidg * 4 + (i & 3) + (wide && i >= 8 ? 16 : 0);
                        a[row][col] = element(lane, af[i / 4], i & 3, atype == "s8");
                    }
                    unsigned bcount = wide ? 8u : 4u;
                    for (unsigned i = 0; i < bcount; ++i) {
                        unsigned row = tidg * 4 + (i & 3) + (wide && i >= 4 ? 16 : 0);
                        unsigned col = group;
                        b[row][col] = element(lane, bf[i / 4], i & 3, btype == "s8");
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        std::int64_t sum = static_cast<std::int32_t>(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < kdim; ++k) sum += static_cast<std::int64_t>(a[row][k]) * b[k][col];
                        if (sat) {
                            if (sum > 2147483647LL) sum = 2147483647LL;
                            if (sum < -2147483648LL) sum = -2147483648LL;
                        } else {
                            sum = static_cast<std::int32_t>(static_cast<std::uint32_t>(sum));
                        }
                        state[base + lane].reg[dest[i]] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(static_cast<std::int32_t>(sum)));
                    }
                }
            } else if (opcode == "mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32" ||
                       opcode == "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32") {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool wide = opcode.find(".m16n8k8.") != std::string::npos;
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                if (dest.size() != 4 || cf.size() != 4 || af.size() != (wide ? 4u : 2u) || bf.size() != (wide ? 2u : 1u))
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                auto tf32 = [&](unsigned lane, const std::string& reg) {
                    return bits_float(state[base + lane].reg[reg] & 0xffffe000u);
                };
                float a[16][8] = {};
                float b[8][8] = {};
                const unsigned kdim = wide ? 8u : 4u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    if (wide) {
                        a[group][tidg] = tf32(lane, af[0]);
                        a[group + 8][tidg] = tf32(lane, af[1]);
                        a[group][tidg + 4] = tf32(lane, af[2]);
                        a[group + 8][tidg + 4] = tf32(lane, af[3]);
                        b[tidg][group] = tf32(lane, bf[0]);
                        b[tidg + 4][group] = tf32(lane, bf[1]);
                    } else {
                        a[group][tidg] = tf32(lane, af[0]);
                        a[group + 8][tidg] = tf32(lane, af[1]);
                        b[tidg][group] = tf32(lane, bf[0]);
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = bits_float(state[base + lane].reg[cf[i]]);
                        for (unsigned k = 0; k < kdim; ++k) sum += a[row][k] * b[k][col];
                        state[base + lane].reg[dest[i]] = float_bits(sum);
                    }
                }
            } else if (opcode == "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32" ||
                       opcode == "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" ||
                       opcode == "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32" ||
                       opcode == "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" ||
                       opcode == "mma.sync.aligned.m16n8k32.row.col.f32.bf16.bf16.f32" ||
                       opcode == "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16" ||
                       opcode == "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16") {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("mma requires a full warp");
                const bool k32 = opcode.find("k32.") != std::string::npos;
                const bool wide = k32 || opcode.find("k16.") != std::string::npos;
                const bool bf16 = opcode.find(".bf16.") != std::string::npos;
                const bool half_accum = opcode.find(".f16.f16.f16.f16") != std::string::npos;
                std::vector<std::string> dest, af, bf, cf;
                parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                const unsigned accum_regs = half_accum ? 2u : 4u;
                if (dest.size() != accum_regs || cf.size() != accum_regs || af.size() != (k32 ? 8u : wide ? 4u : 2u) || bf.size() != (k32 ? 4u : wide ? 2u : 1u))
                    throw std::runtime_error("invalid mma fragment");
                inst.kind = 'A';
                for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                for (const auto& reg : af) inst.src.push_back(reg_id(reg));
                for (const auto& reg : bf) inst.src.push_back(reg_id(reg));
                for (const auto& reg : cf) inst.src.push_back(reg_id(reg));
                unsigned base = active.front() - (active.front() % 32);
                auto half = [&](unsigned lane, const std::string& reg, unsigned index) {
                    auto bits = static_cast<std::uint32_t>(state[base + lane].reg[reg]);
                    auto narrowed = static_cast<std::uint16_t>(bits >> (16 * index));
                    return bf16 ? bf16_to_float(narrowed) : half_to_float(narrowed);
                };
                float a[16][32] = {};
                float b[32][8] = {};
                const unsigned kdim = k32 ? 32u : wide ? 16u : 8u;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    unsigned acount = k32 ? 16u : wide ? 8u : 4u;
                    for (unsigned i = 0; i < acount; ++i) {
                        unsigned row = (i % 8 < 2 || (i % 8 >= 4 && i % 8 < 6)) ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1) + ((i % 8) >= 4 ? 8 : 0) + (i >= 8 ? 16 : 0);
                        a[row][col] = half(lane, af[i / 2], i & 1);
                    }
                    unsigned bcount = k32 ? 8u : wide ? 4u : 2u;
                    for (unsigned i = 0; i < bcount; ++i) {
                        unsigned row = tidg * 2 + (i & 1) + ((i % 4) >= 2 ? 8 : 0) + (i >= 4 ? 16 : 0);
                        unsigned col = group;
                        b[row][col] = half(lane, bf[i / 2], i & 1);
                    }
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned group = lane >> 2;
                    unsigned tidg = lane % 4;
                    for (unsigned i = 0; i < 4; ++i) {
                        unsigned row = i < 2 ? group : group + 8;
                        unsigned col = tidg * 2 + (i & 1);
                        float sum = 0;
                        if (half_accum) {
                            auto bits = static_cast<std::uint32_t>(state[base + lane].reg[cf[i / 2]]);
                            sum = half_to_float(static_cast<std::uint16_t>((i & 1) ? bits >> 16 : bits));
                        } else {
                            sum = bits_float(state[base + lane].reg[cf[i]]);
                        }
                        for (unsigned k = 0; k < kdim; ++k) sum += a[row][k] * b[k][col];
                        if (half_accum) {
                            auto& slot = state[base + lane].reg[dest[i / 2]];
                            auto narrowed = float_to_half(sum);
                            if ((i & 1) == 0) slot = narrowed;
                            else slot |= static_cast<std::uint32_t>(narrowed) << 16;
                        } else {
                            state[base + lane].reg[dest[i]] = float_bits(sum);
                        }
                    }
                }
            }
    return handled;
}
