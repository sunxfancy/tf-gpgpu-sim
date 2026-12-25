// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "ptx_wmma.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ptx;

bool exec_wmma(PtxExec& ctx, ptx::ByteSpace& memory, ptx::ByteSpace& shared,
               const std::function<std::uint64_t(unsigned, const std::string&)>& address_value) {
    auto& opcode = ctx.opcode;
    auto& in = ctx.in;
    auto& state = ctx.state;
    auto& active = ctx.active;
    auto& inst = ctx.inst;
    auto next = [&](std::string& out) { ctx.next(out); };
    auto parse_list = [&](std::vector<std::string>& regs) { ctx.parse_list(regs); };
    auto reg_id = [&](const std::string& name) { return ctx.reg_id(name); };
    if (opcode.rfind("wmma.", 0) != 0) return false;
    bool handled = false;
            if (opcode.rfind("wmma.load.", 0) == 0 || opcode.rfind("wmma.store.", 0) == 0 ||
                       opcode.rfind("wmma.mma.", 0) == 0) {
                handled = true;
                if (active.size() != 32) throw std::runtime_error("wmma requires a full warp");
                const bool load = opcode.rfind("wmma.load.", 0) == 0;
                const bool store = opcode.rfind("wmma.store.", 0) == 0;
                const bool shared_space = opcode.find(".shared") != std::string::npos;
                const bool global_space = opcode.find(".global") != std::string::npos;
                unsigned shape_m = 0, shape_n = 0, shape_k = 16;
                if (opcode.find(".m16n16k16") != std::string::npos) {
                    shape_m = 16;
                    shape_n = 16;
                } else if (opcode.find(".m8n32k16") != std::string::npos) {
                    shape_m = 8;
                    shape_n = 32;
                } else if (opcode.find(".m32n8k16") != std::string::npos) {
                    shape_m = 32;
                    shape_n = 8;
                } else if (opcode.find(".m16n16k8") != std::string::npos) {
                    shape_m = 16;
                    shape_n = 16;
                    shape_k = 8;
                } else if (opcode.find(".m8n8k4") != std::string::npos) {
                    shape_m = 8;
                    shape_n = 8;
                    shape_k = 4;
                } else if (opcode.find(".m8n8k32") != std::string::npos) {
                    shape_m = 8;
                    shape_n = 8;
                    shape_k = 32;
                } else if (opcode.find(".m8n8k128") != std::string::npos) {
                    shape_m = 8;
                    shape_n = 8;
                    shape_k = 128;
                } else {
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                }
                unsigned base = active.front() - (active.front() % 32);
                auto& space = shared_space || !global_space ? shared : memory;
                if (load || store) {
                    std::vector<std::string> regs;
                    std::string address_text, stride_text;
                    if (load) {
                        parse_list(regs);
                        next(address_text);
                    } else {
                        next(address_text);
                        parse_list(regs);
                    }
                    if (in >> stride_text) {
                        if (!stride_text.empty() && stride_text.back() == ',') stride_text.pop_back();
                    }
                    const bool f32 = opcode.find(".f32") != std::string::npos;
                    const bool bits1 = opcode.find(".b1") != std::string::npos;
                    const bool bits4 = opcode.find(".s4") != std::string::npos || opcode.find(".u4") != std::string::npos;
                    const bool integer = bits1 || bits4 || opcode.find(".s8") != std::string::npos || opcode.find(".u8") != std::string::npos ||
                                         opcode.find(".s32") != std::string::npos;
                    const bool bf16 = opcode.find(".bf16") != std::string::npos;
                    const bool tf32 = opcode.find(".tf32") != std::string::npos;
                    const bool f64 = opcode.find(".f64") != std::string::npos;
                    const bool matrix_c = opcode.find(".c.") != std::string::npos || opcode.find(".d.") != std::string::npos;
                    unsigned expect_regs = matrix_c ? (f32 || integer ? 8u : 4u) : 8u;
                    if (f64) expect_regs = matrix_c ? 2u : 1u;
                    if (tf32 && !matrix_c) expect_regs = 4u;
                    if (bf16 && !matrix_c) {
                        const bool matrix_a_regs = opcode.find(".a.") != std::string::npos;
                        if (shape_m == 8) expect_regs = matrix_a_regs ? 2u : 8u;
                        else if (shape_m == 32) expect_regs = matrix_a_regs ? 8u : 2u;
                        else expect_regs = 4u;
                    }
                    if (integer && !matrix_c) {
                        const bool matrix_a_regs = opcode.find(".a.") != std::string::npos;
                        if (shape_m == 8) expect_regs = matrix_a_regs ? 1u : 4u;
                        else if (shape_m == 32) expect_regs = matrix_a_regs ? 4u : 1u;
                        else expect_regs = 2u;
                    }
                    if ((shape_k == 32 || shape_k == 128) && shape_m == 8) expect_regs = matrix_c ? 2u : 1u;
                    if (regs.size() != expect_regs) throw std::runtime_error("invalid wmma fragment");
                    const bool row = opcode.find(".row") != std::string::npos;
                    const bool matrix_a = opcode.find(".a.") != std::string::npos;
                    const bool matrix_b = opcode.find(".b.") != std::string::npos;
                    unsigned default_stride = shape_n;
                    if (matrix_a) default_stride = row ? shape_k : shape_m;
                    else if (matrix_b) default_stride = row ? shape_n : shape_k;
                    else default_stride = row ? shape_n : shape_m;
                    unsigned stride = stride_text.empty() ? default_stride : static_cast<unsigned>(number(stride_text));
                    auto address = address_value(base, address_text);
                    inst.kind = shared_space || !global_space ? 'S' : 'M';
                    inst.width = f64 ? 8 : (f32 || tf32 || (integer && matrix_c)) ? 4 : integer ? 1 : 2;
                    inst.addresses.push_back(address);
                    for (const auto& reg : regs) {
                        if (load) inst.dest.push_back(reg_id(reg));
                        else inst.src.push_back(reg_id(reg));
                    }
                    for (unsigned lane = 0; lane < 32; ++lane) {
                        unsigned tid = base + lane;
                        unsigned count = matrix_c ? 8u : 16u;
                        if (integer) count = matrix_c ? 8u : static_cast<unsigned>(regs.size()) * 4u;
                        if (shape_k == 32 && shape_m == 8) count = matrix_c ? 2u : 8u;
                        if (shape_k == 128 && shape_m == 8) count = matrix_c ? 2u : 32u;
                        else if (bf16 && !matrix_c) count = static_cast<unsigned>(regs.size()) * 2u;
                        else if (tf32 && !matrix_c) count = static_cast<unsigned>(regs.size());
                        else if (f64) count = static_cast<unsigned>(regs.size());
                        const unsigned rows = matrix_a ? shape_m : matrix_b ? shape_k : shape_m;
                        const unsigned cols = matrix_a ? shape_k : shape_n;
                        const unsigned elements = rows * cols;
                        const unsigned elem_bytes = f64 ? 8u : (f32 || tf32 || (integer && matrix_c)) ? 4u : integer ? 1u : 2u;
                        const unsigned pack = bits1 && !matrix_c ? 32u : bits4 && !matrix_c ? 8u : integer && !matrix_c ? 4u : 2u;
                        for (unsigned i = 0; i < count; ++i) {
                            unsigned linear = (lane * count + i) % elements;
                            unsigned row_index = linear / cols;
                            unsigned col_index = linear % cols;
                            unsigned lead = row ? row_index : col_index;
                            unsigned follow = row ? col_index : row_index;
                            auto element_index = static_cast<std::uint64_t>(lead) * stride + follow;
                            auto at = address + element_index * elem_bytes;
                            if (bits4 && !matrix_c) at = address + element_index / 2;
                            if (bits1 && !matrix_c) at = address + element_index / 8;
                            if (load) {
                                if (f64) {
                                    state[tid].reg[regs[i]] = load_bytes(space, at, 8, false, "PTX load from uninitialized address");
                                } else if (f32 || tf32 || (integer && matrix_c)) {
                                    auto bits = load_bytes(space, at, 4, false, "PTX load from uninitialized address");
                                    state[tid].reg[regs[i]] = bits;
                                } else if (bits1 && !matrix_c) {
                                    auto bits = load_bytes(space, at, 1, false, "PTX load from uninitialized address");
                                    auto bit = (bits >> (element_index & 7u)) & 1u;
                                    auto& slot = state[tid].reg[regs[0]];
                                    if (i == 0) slot = 0;
                                    slot |= bit << i;
                                } else if (bits4 && !matrix_c) {
                                    auto bits = load_bytes(space, at, 1, false, "PTX load from uninitialized address");
                                    auto nibble = (element_index & 1u) ? (bits >> 4) : (bits & 0xfu);
                                    auto& slot = state[tid].reg[regs[0]];
                                    if (i == 0) slot = 0;
                                    slot |= (nibble & 0xfu) << (4u * i);
                                } else if (integer) {
                                    auto bits = load_bytes(space, at, 1, false, "PTX load from uninitialized address");
                                    auto& slot = state[tid].reg[regs[i / pack]];
                                    if (i % pack == 0) slot = 0;
                                    slot |= (bits & 0xffu) << (8u * (i % pack));
                                } else {
                                    auto bits = load_bytes(space, at, 2, false, "PTX load from uninitialized address");
                                    auto& slot = state[tid].reg[regs[i / 2]];
                                    if ((i & 1) == 0) slot = bits;
                                    else slot |= bits << 16;
                                }
                            } else if (lane * count + i < elements) {
                                if (f64) {
                                    store_bytes(space, at, state[tid].reg[regs[i]], 8);
                                } else if (f32 || tf32 || (integer && matrix_c)) {
                                    store_bytes(space, at, state[tid].reg[regs[i]], 4);
                                } else if (bits1 && !matrix_c) {
                                    auto bit = (state[tid].reg[regs[0]] >> i) & 1u;
                                    auto old = load_bytes(space, at, 1, true, "");
                                    auto mask = 1u << (element_index & 7u);
                                    store_bytes(space, at, bit ? (old | mask) : (old & ~mask), 1);
                                } else if (bits4 && !matrix_c) {
                                    auto nibble = (state[tid].reg[regs[0]] >> (4u * i)) & 0xfu;
                                    auto old = load_bytes(space, at, 1, true, "");
                                    auto packed = (element_index & 1u) ? ((old & 0x0fu) | (nibble << 4)) : ((old & 0xf0u) | nibble);
                                    store_bytes(space, at, packed, 1);
                                } else if (integer) {
                                    auto bits = state[tid].reg[regs[i / pack]];
                                    store_bytes(space, at, (bits >> (8u * (i % pack))) & 0xffu, 1);
                                } else {
                                    auto bits = state[tid].reg[regs[i / 2]];
                                    store_bytes(space, at, (i & 1) ? bits >> 16 : bits, 2);
                                }
                            }
                        }
                    }
                } else {
                    std::vector<std::string> dest, af, bf, cf;
                    parse_list(dest); parse_list(af); parse_list(bf); parse_list(cf);
                    const bool bits1 = opcode.find(".b1") != std::string::npos;
                    const bool bits4 = opcode.find(".s4") != std::string::npos || opcode.find(".u4") != std::string::npos;
                    const bool integer = bits1 || bits4 || opcode.find(".s8") != std::string::npos || opcode.find(".u8") != std::string::npos;
                    const bool bf16 = opcode.find(".bf16") != std::string::npos;
                    const bool tf32 = opcode.find(".tf32") != std::string::npos;
                    const bool f64 = opcode.find(".f64") != std::string::npos;
                    const bool signed_int = opcode.find(".s8") != std::string::npos;
                    const bool satfinite = opcode.find(".satfinite") != std::string::npos;
                    const bool f32 = opcode.find(".f32.f32") != std::string::npos || opcode.rfind(".f32") == opcode.size() - 4;
                    unsigned a_regs = 8, b_regs = 8;
                    if (f64) {
                        a_regs = 1;
                        b_regs = 1;
                    }
                    if (tf32) {
                        a_regs = 4;
                        b_regs = 4;
                    }
                    if (bf16) {
                        if (shape_m == 8) {
                            a_regs = 2;
                            b_regs = 8;
                        } else if (shape_m == 32) {
                            a_regs = 8;
                            b_regs = 2;
                        } else {
                            a_regs = 4;
                            b_regs = 4;
                        }
                    }
                    if (integer) {
                        if (shape_m == 8) {
                            a_regs = 1;
                            b_regs = 4;
                        } else if (shape_m == 32) {
                            a_regs = 4;
                            b_regs = 1;
                        } else {
                            a_regs = 2;
                            b_regs = 2;
                        }
                    }
                    if (bits1 || bits4) {
                        a_regs = 1;
                        b_regs = 1;
                    }
                    if (dest.size() != (bits1 || bits4 || f64 ? 2u : f32 || integer ? 8u : 4u) || cf.size() != dest.size() ||
                        af.size() != a_regs || bf.size() != b_regs)
                        throw std::runtime_error("invalid wmma fragment");
                    inst.kind = 'A';
                    if (f64) {
                        double a[8][4] = {};
                        double b[4][8] = {};
                        for (unsigned lane = 0; lane < 32; ++lane) {
                            unsigned linear_a = lane % (shape_m * shape_k);
                            a[linear_a / shape_k][linear_a % shape_k] = bits_double(state[base + lane].reg[af[0]]);
                            unsigned linear_b = lane % (shape_k * shape_n);
                            b[linear_b / shape_n][linear_b % shape_n] = bits_double(state[base + lane].reg[bf[0]]);
                        }
                        for (unsigned lane = 0; lane < 32; ++lane) {
                            for (unsigned i = 0; i < 2; ++i) {
                                unsigned linear = lane * 2 + i;
                                unsigned row = linear / shape_n;
                                unsigned col = linear % shape_n;
                                double sum = bits_double(state[base + lane].reg[cf[i]]);
                                for (unsigned k = 0; k < shape_k; ++k) sum += a[row][k] * b[k][col];
                                state[base + lane].reg[dest[i]] = double_bits(sum);
                            }
                        }
                    } else if (bits1) {
                        const bool use_xor = opcode.find(".xor.") != std::string::npos;
                        int a[8][128] = {};
                        int b[128][8] = {};
                        for (unsigned lane = 0; lane < 32; ++lane) {
                            auto abits = static_cast<std::uint32_t>(state[base + lane].reg[af[0]]);
                            auto bbits = static_cast<std::uint32_t>(state[base + lane].reg[bf[0]]);
                            for (unsigned i = 0; i < 32; ++i) {
                                unsigned linear = lane * 32 + i;
                                a[linear / shape_k][linear % shape_k] = static_cast<int>((abits >> i) & 1u);
                                b[linear / shape_n][linear % shape_n] = static_cast<int>((bbits >> i) & 1u);
                            }
                        }
                        for (unsigned lane = 0; lane < 32; ++lane) {
                            for (unsigned i = 0; i < 2; ++i) {
                                unsigned linear = lane * 2 + i;
                                unsigned row = linear / shape_n;
                                unsigned col = linear % shape_n;
                                std::int32_t sum = static_cast<std::int32_t>(state[base + lane].reg[cf[i]]);
                                for (unsigned k = 0; k < shape_k; ++k) {
                                    int bit = use_xor ? (a[row][k] ^ b[k][col]) : (a[row][k] & b[k][col]);
                                    sum += bit;
                                }
                                state[base + lane].reg[dest[i]] = static_cast<std::uint32_t>(sum);
                            }
                        }
                    } else if (bits4) {
                        int a[8][32] = {};
                        int b[32][8] = {};
                        const bool signed_a = opcode.find(".s4.") != std::string::npos;
                        for (unsigned lane = 0; lane < 32; ++lane) {
                            for (unsigned i = 0; i < 8; ++i) {
                                unsigned linear = lane * 8 + i;
                                auto abits = static_cast<std::uint32_t>(state[base + lane].reg[af[0]]);
                                auto bbits = static_cast<std::uint32_t>(state[base + lane].reg[bf[0]]);
                                int aval = static_cast<int>((abits >> (4u * i)) & 0xfu);
                                int bval = static_cast<int>((bbits >> (4u * i)) & 0xfu);
                                if (signed_a && aval >= 8) aval -= 16;
                                if (opcode.find(".s4.s32") != std::string::npos && bval >= 8) bval -= 16;
                                a[linear / shape_k][linear % shape_k] = aval;
                                b[linear / shape_n][linear % shape_n] = bval;
                            }
                        }
                        for (unsigned lane = 0; lane < 32; ++lane) {
                            for (unsigned i = 0; i < 2; ++i) {
                                unsigned linear = lane * 2 + i;
                                unsigned row = linear / shape_n;
                                unsigned col = linear % shape_n;
                                std::int64_t sum = static_cast<std::int32_t>(state[base + lane].reg[cf[i]]);
                                for (unsigned k = 0; k < shape_k; ++k) sum += static_cast<std::int64_t>(a[row][k]) * b[k][col];
                                if (satfinite) {
                                    if (sum > std::numeric_limits<std::int32_t>::max()) sum = std::numeric_limits<std::int32_t>::max();
                                    if (sum < std::numeric_limits<std::int32_t>::min()) sum = std::numeric_limits<std::int32_t>::min();
                                }
                                state[base + lane].reg[dest[i]] = static_cast<std::uint32_t>(static_cast<std::int32_t>(sum));
                            }
                        }
                    } else if (integer) {
                        int a[32][16] = {};
                        int b[16][32] = {};
                        const unsigned a_count = a_regs * 4u;
                        const unsigned b_count = b_regs * 4u;
                        for (unsigned lane = 0; lane < 32; ++lane) {
                            for (unsigned i = 0; i < a_count; ++i) {
                                unsigned linear = (lane * a_count + i) % (shape_m * shape_k);
                                auto bits = static_cast<std::uint32_t>(state[base + lane].reg[af[i / 4]]);
                                int value = static_cast<int>((bits >> (8u * (i % 4))) & 0xffu);
                                if (signed_int && value >= 128) value -= 256;
                                a[linear / shape_k][linear % shape_k] = value;
                            }
                            for (unsigned i = 0; i < b_count; ++i) {
                                unsigned linear = (lane * b_count + i) % (shape_k * shape_n);
                                auto bits = static_cast<std::uint32_t>(state[base + lane].reg[bf[i / 4]]);
                                int value = static_cast<int>((bits >> (8u * (i % 4))) & 0xffu);
                                if (signed_int && value >= 128) value -= 256;
                                b[linear / shape_n][linear % shape_n] = value;
                            }
                        }
                        for (unsigned lane = 0; lane < 32; ++lane) {
                            for (unsigned i = 0; i < 8; ++i) {
                                unsigned linear = lane * 8 + i;
                                unsigned row = linear / shape_n;
                                unsigned col = linear % shape_n;
                                std::int64_t sum = static_cast<std::int32_t>(state[base + lane].reg[cf[i]]);
                                for (unsigned k = 0; k < shape_k; ++k) sum += a[row][k] * b[k][col];
                                if (satfinite) {
                                    if (sum > std::numeric_limits<std::int32_t>::max())
                                        sum = std::numeric_limits<std::int32_t>::max();
                                    if (sum < std::numeric_limits<std::int32_t>::min())
                                        sum = std::numeric_limits<std::int32_t>::min();
                                }
                                state[base + lane].reg[dest[i]] = static_cast<std::uint32_t>(static_cast<std::int32_t>(sum));
                            }
                        }
                    } else {
                    float a[32][16] = {};
                    float b[16][32] = {};
                    const unsigned a_count = tf32 ? a_regs : a_regs * 2u;
                    const unsigned b_count = tf32 ? b_regs : b_regs * 2u;
                    for (unsigned lane = 0; lane < 32; ++lane) {
                        for (unsigned i = 0; i < a_count; ++i) {
                            unsigned linear_a = (lane * a_count + i) % (shape_m * shape_k);
                            if (tf32) {
                                auto bits = static_cast<std::uint32_t>(state[base + lane].reg[af[i]]);
                                a[linear_a / shape_k][linear_a % shape_k] = bits_float(bits & 0xffffe000u);
                            } else {
                                auto bits = static_cast<std::uint32_t>(state[base + lane].reg[af[i / 2]]);
                                auto narrowed = static_cast<std::uint16_t>((i & 1) ? bits >> 16 : bits);
                                a[linear_a / shape_k][linear_a % shape_k] =
                                    bf16 ? bf16_to_float(narrowed) : half_to_float(narrowed);
                            }
                        }
                        for (unsigned i = 0; i < b_count; ++i) {
                            unsigned linear_b = (lane * b_count + i) % (shape_k * shape_n);
                            if (tf32) {
                                auto bits = static_cast<std::uint32_t>(state[base + lane].reg[bf[i]]);
                                b[linear_b / shape_n][linear_b % shape_n] = bits_float(bits & 0xffffe000u);
                            } else {
                                auto bits = static_cast<std::uint32_t>(state[base + lane].reg[bf[i / 2]]);
                                auto narrowed = static_cast<std::uint16_t>((i & 1) ? bits >> 16 : bits);
                                b[linear_b / shape_n][linear_b % shape_n] =
                                    bf16 ? bf16_to_float(narrowed) : half_to_float(narrowed);
                            }
                        }
                    }
                    for (unsigned lane = 0; lane < 32; ++lane) {
                        for (unsigned i = 0; i < 8; ++i) {
                            unsigned linear = lane * 8 + i;
                            unsigned row = linear / shape_n;
                            unsigned col = linear % shape_n;
                            float sum = 0;
                            if (f32) sum = bits_float(state[base + lane].reg[cf[i]]);
                            else {
                                auto bits = static_cast<std::uint32_t>(state[base + lane].reg[cf[i / 2]]);
                                sum = half_to_float(static_cast<std::uint16_t>((i & 1) ? bits >> 16 : bits));
                            }
                            for (unsigned k = 0; k < shape_k; ++k) sum += a[row][k] * b[k][col];
                            if (f32) state[base + lane].reg[dest[i]] = float_bits(sum);
                            else {
                                auto& slot = state[base + lane].reg[dest[i / 2]];
                                auto half = float_to_half(sum);
                                if ((i & 1) == 0) slot = half;
                                else slot |= static_cast<std::uint32_t>(half) << 16;
                            }
                        }
                    }
                    }
                }
            }
    return handled;
}
