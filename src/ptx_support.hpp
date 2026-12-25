// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#pragma once
#include "ptx.hpp"
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ptx {
struct Thread {
    std::unordered_map<std::string, std::uint64_t> reg;
    bool done = false;
    bool carry = false;
    unsigned cta_x = 0, cta_y = 0, cta_z = 0;
    unsigned ncta_x = 1, ncta_y = 1, ncta_z = 1;
    unsigned ntid_x = 1, ntid_y = 1, ntid_z = 1;
    unsigned smid = 0;
    unsigned nsmid = 2;
    std::uint64_t clock = 0;
    std::uint64_t timer = 0;
    std::uint64_t gridid = 1;
    unsigned shared_size = 0;
    unsigned dynamic_size = 0;
};

using ByteSpace = std::unordered_map<std::uint64_t, std::uint8_t>;

struct PtxIncrement {
    unsigned tid = 0;
    std::string reg;
    std::uint64_t add = 0;
};

extern const std::unordered_map<std::string, std::uint64_t>* symbol_address;
extern bool ftz_active;
extern bool sat_active;
extern bool nan_minmax;
extern bool xorsign_minmax;
extern bool abs_minmax;
extern bool mip_level;
extern bool mip_grad;
extern int round_mode;
extern const ByteSpace* ptx_shared_space;
extern const ByteSpace* ptx_global_space;
extern const ByteSpace* ptx_local_space;
extern const ByteSpace* ptx_const_space;
extern unsigned ptx_space_width;
extern unsigned ptx_space_cta;
extern unsigned ptx_space_threads;
extern std::vector<PtxIncrement> ptx_increments;

struct RoundScope {
    int previous;
    explicit RoundScope(int mode);
    ~RoundScope();
};

std::string trim(std::string s);
unsigned word_width(std::uint64_t value);
void store_bytes(ByteSpace& space, std::uint64_t address, std::uint64_t value, unsigned width);
std::uint64_t load_bytes(const ByteSpace& space, std::uint64_t address, unsigned width, bool sign_extend,
                        const char* missing);
unsigned element_width(const std::string& opcode);
unsigned vector_lanes(const std::string& opcode);
bool signed_load(const std::string& opcode);
bool memory_type_ok(const std::string& opcode);
std::uint64_t mul_hi_u64(std::uint64_t lhs, std::uint64_t rhs);

template <typename T>
bool unordered_compare(const std::string& opcode, T lhs, T rhs) {
    if (std::isnan(lhs) || std::isnan(rhs)) return true;
    if (opcode.find(".geu.") != std::string::npos) return lhs >= rhs;
    if (opcode.find(".gtu.") != std::string::npos) return lhs > rhs;
    if (opcode.find(".ltu.") != std::string::npos) return lhs < rhs;
    if (opcode.find(".leu.") != std::string::npos) return lhs <= rhs;
    if (opcode.find(".neu.") != std::string::npos) return lhs != rhs;
    return lhs == rhs;
}

std::int32_t sat_s32(std::int64_t value);
std::int32_t signed_24(std::uint64_t value);
std::uint64_t mul_hi_s64(std::int64_t lhs, std::int64_t rhs);
std::uint64_t number(const std::string& text);
std::uint64_t read_reg(const Thread& thread, std::string name);
bool indexed_special(const std::string& text, const char* prefix, unsigned limit, unsigned& index, bool wide);
bool cluster_special(const std::string& text);
bool special_reg(const std::string& text);
void read_dims(std::istringstream& in, unsigned& x, unsigned& y, unsigned& z, const char* what);
bool take_operand_mod(std::string& text, bool& negate, bool& absolute);
std::string operand_register(std::string text);
float saturate_f32(float value);
float flush_f32(float value);
std::uint32_t float_bits(float value);
float bits_float(std::uint64_t bits);
std::uint64_t double_bits(double value);
double bits_double(std::uint64_t bits);
float fp8_to_float(std::uint8_t bits, bool e5m2);
std::uint8_t float_to_fp8(float value, bool e5m2, bool satfinite);
float narrow_float(std::uint8_t container, const std::string& type);
float ue8m0_to_float(std::uint8_t bits);
float e2m1_to_float(unsigned bits);
float ue4m3_to_float(std::uint8_t bits);
float half_to_float(std::uint16_t half);
std::uint16_t float_to_half(float value);
std::uint16_t float_to_half_away(float value);
float bf16_to_float(std::uint16_t value);
std::uint16_t float_to_bf16(float value);
std::uint16_t float_to_bf16_directed(float value, char mode);
std::uint16_t float_to_bf16_away(float value);
std::uint16_t float_to_half_directed(float value, char mode);
std::uint32_t float_to_tf32(float value);
std::uint32_t float_to_tf32_even(float value);
std::int32_t trunc_to_s32(double value);
std::uint32_t trunc_to_u32(double value);
std::int64_t trunc_to_s64(double value);
std::uint64_t trunc_to_u64(double value);
double nearest_even(double value);
double double_operand(const Thread& thread, std::string text, unsigned tid, unsigned threads);
float float_operand(const Thread& thread, std::string text, unsigned tid, unsigned threads);
float half_operand(const Thread& thread, std::string text, unsigned tid, unsigned threads);
std::uint64_t operand(const Thread& thread, std::string text, unsigned tid, unsigned threads);
std::string param_name(std::string text);
std::string address_reg(std::string text);
bool ptxplus_memory(const std::string& text);
char ptxplus_space(const std::string& text);
std::uint64_t ptxplus_address(const Thread& thread, std::string text, unsigned tid);
std::uint64_t ptxplus_base(const std::string& text);
std::uint64_t ptxplus_load(const Thread& thread, const std::string& text, unsigned tid);
std::string next_wide_reg(const std::string& name);
bool label_line(const std::string& line, std::string& name, std::string& rest);
unsigned global_width(const std::string& type);
bool take_prefix(std::string& line, const char* prefix);
bool parse_global_decl(std::string line, PtxGlobal& out, bool& external);
std::uint64_t align_up(std::uint64_t address, std::uint64_t align);
}
