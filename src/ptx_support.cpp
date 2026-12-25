// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "ptx_support.hpp"
#include <algorithm>
#include <cctype>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ptx {
std::string trim(std::string s) {
    auto first = s.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    auto last = s.find_last_not_of(" \t\r");
    return s.substr(first, last - first + 1);
}

unsigned word_width(std::uint64_t value) {
    return value > 0xffffffffull ? 8u : 4u;
}

void store_bytes(ByteSpace& space, std::uint64_t address, std::uint64_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i)
        space[address + i] = static_cast<std::uint8_t>(value >> (8 * i));
}

std::uint64_t load_bytes(const ByteSpace& space, std::uint64_t address, unsigned width, bool sign_extend,
                        const char* missing) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i) {
        auto found = space.find(address + i);
        if (found == space.end()) throw std::runtime_error(missing);
        value |= static_cast<std::uint64_t>(found->second) << (8 * i);
    }
    if (sign_extend && width < 8) {
        const unsigned bits = width * 8;
        const std::uint64_t sign = 1ull << (bits - 1);
        if (value & sign) value |= ~((1ull << bits) - 1);
    }
    return value;
}

unsigned element_width(const std::string& opcode) {
    if (opcode.find("64") != std::string::npos) return 8;
    if (opcode.find("16") != std::string::npos) return 2;
    if (opcode.find(".u8") != std::string::npos || opcode.find(".s8") != std::string::npos ||
        opcode.find(".b8") != std::string::npos)
        return 1;
    return 4;
}

unsigned vector_lanes(const std::string& opcode) {
    if (opcode.find(".v4.") != std::string::npos) return 4;
    if (opcode.find(".v3.") != std::string::npos) return 3;
    if (opcode.find(".v2.") != std::string::npos) return 2;
    return 1;
}

bool signed_load(const std::string& opcode) {
    return opcode.find(".s8") != std::string::npos || opcode.find(".s16") != std::string::npos ||
           opcode.find(".s32") != std::string::npos || opcode.find(".s64") != std::string::npos;
}

bool memory_type_ok(const std::string& opcode) {
    static const char* types[] = {".u8", ".s8", ".b8", ".u16", ".s16", ".b16", ".u32", ".s32", ".b32",
                                  ".f32", ".u64", ".s64", ".b64", ".f64"};
    const unsigned lanes = vector_lanes(opcode);
    if (lanes > 1) {
        const char* marker = lanes == 4 ? ".v4." : lanes == 3 ? ".v3." : ".v2.";
        if (opcode.find(marker) == std::string::npos) return false;
    }
    for (const char* type : types)
        if (opcode.size() >= std::strlen(type) && opcode.compare(opcode.size() - std::strlen(type), std::strlen(type), type) == 0)
            return lanes == 1 || element_width(opcode) * lanes <= 16 || lanes == 3;
    return false;
}

std::uint64_t mul_hi_u64(std::uint64_t lhs, std::uint64_t rhs) {
    const std::uint64_t mask = 0xffffffffull;
    std::uint64_t lhs0 = lhs & mask, lhs1 = lhs >> 32;
    std::uint64_t rhs0 = rhs & mask, rhs1 = rhs >> 32;
    std::uint64_t low = lhs0 * rhs0;
    std::uint64_t cross0 = lhs0 * rhs1;
    std::uint64_t cross1 = lhs1 * rhs0;
    std::uint64_t high = lhs1 * rhs1;
    std::uint64_t mid = (low >> 32) + (cross0 & mask) + (cross1 & mask);
    return high + (cross0 >> 32) + (cross1 >> 32) + (mid >> 32);
}

std::int32_t sat_s32(std::int64_t value) {
    if (value > std::numeric_limits<std::int32_t>::max()) return std::numeric_limits<std::int32_t>::max();
    if (value < std::numeric_limits<std::int32_t>::min()) return std::numeric_limits<std::int32_t>::min();
    return static_cast<std::int32_t>(value);
}

std::int32_t signed_24(std::uint64_t value) {
    auto bits = static_cast<std::uint32_t>(value) & 0x00ffffffu;
    if (bits & 0x00800000u) bits |= 0xff000000u;
    return static_cast<std::int32_t>(bits);
}

std::uint64_t mul_hi_s64(std::int64_t lhs, std::int64_t rhs) {
    auto unsigned_lhs = static_cast<std::uint64_t>(lhs);
    auto unsigned_rhs = static_cast<std::uint64_t>(rhs);
    auto high = mul_hi_u64(unsigned_lhs, unsigned_rhs);
    if (lhs < 0) high -= unsigned_rhs;
    if (rhs < 0) high -= unsigned_lhs;
    return high;
}

std::uint64_t number(const std::string& text) {
    if (!text.empty() && text[0] == '-') {
        std::size_t idx = 0;
        auto value = std::stoll(text, &idx, 10);
        if (idx != text.size()) throw std::runtime_error("invalid PTX number");
        return static_cast<std::uint64_t>(value);
    }
    std::size_t idx = 0;
    int base = text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X') ? 16 : 10;
    auto value = std::stoull(text, &idx, base);
    if (idx != text.size()) throw std::runtime_error("invalid PTX number");
    return value;
}

bool ptxplus_memory(const std::string& text);
std::uint64_t ptxplus_load(const Thread& thread, const std::string& text, unsigned tid);

std::uint64_t read_reg(const Thread& thread, std::string name) {
    if (name == "%tid.x") throw std::runtime_error("tid must be read directly");
    int half = 0;
    if (name.size() > 3 && name.compare(name.size() - 3, 3, ".lo") == 0) {
        half = 1;
        name.resize(name.size() - 3);
    } else if (name.size() > 3 && name.compare(name.size() - 3, 3, ".hi") == 0) {
        half = 2;
        name.resize(name.size() - 3);
    }
    auto it = thread.reg.find(name);
    if (it == thread.reg.end()) throw std::runtime_error("undefined PTX register " + name);
    if (half == 1) return it->second & 0xffffu;
    if (half == 2) return (it->second >> 16) & 0xffffu;
    return it->second;
}

bool indexed_special(const std::string& text, const char* prefix, unsigned limit, unsigned& index, bool wide) {
    const std::string head = prefix;
    if (text.rfind(head, 0) != 0) return false;
    std::string rest = text.substr(head.size());
    if (wide) {
        if (rest.size() < 4 || rest.compare(rest.size() - 3, 3, "_64") != 0) return false;
        rest.resize(rest.size() - 3);
    } else if (rest.size() >= 3 && rest.compare(rest.size() - 3, 3, "_64") == 0) {
        return false;
    }
    if (rest.empty() || rest.find_first_not_of("0123456789") != std::string::npos) return false;
    index = static_cast<unsigned>(std::stoul(rest));
    return index < limit;
}

bool cluster_special(const std::string& text) {
    static const char* names[] = {
        "%clusterid.x", "%clusterid.y", "%clusterid.z",
        "%nclusterid.x", "%nclusterid.y", "%nclusterid.z",
        "%cluster_ctaid.x", "%cluster_ctaid.y", "%cluster_ctaid.z",
        "%cluster_nctaid.x", "%cluster_nctaid.y", "%cluster_nctaid.z",
        "%cluster_ctarank", "%cluster_nctarank", "%is_explicit_cluster"
    };
    for (const char* name : names)
        if (text == name) return true;
    return false;
}

bool special_reg(const std::string& text) {
    unsigned index = 0;
    if (indexed_special(text, "%envreg", 32, index, false) ||
        indexed_special(text, "%pm", 8, index, false) ||
        indexed_special(text, "%pm", 8, index, true) ||
        cluster_special(text))
        return true;
    return text == "%tid.x" || text == "%tid.y" || text == "%tid.z" ||
           text == "%ntid.x" || text == "%ntid.y" || text == "%ntid.z" ||
           text == "%ctaid.x" || text == "%ctaid.y" || text == "%ctaid.z" ||
           text == "%nctaid.x" || text == "%nctaid.y" || text == "%nctaid.z" ||
           text == "%laneid" || text == "%warpid" || text == "%nwarpid" ||
           text == "%smid" || text == "%nsmid" || text == "%clock" || text == "%clock64" ||
           text == "%halfclock" || text == "%clock_hi" || text == "%gridid" || text == "%globaltimer" ||
           text == "%globaltimer_lo" || text == "%globaltimer_hi" ||
           text == "%total_smem_size" || text == "%dynamic_smem_size" || text == "%aggr_smem_size" ||
           text == "WARP_SZ" ||
           text == "%lanemask_eq" || text == "%lanemask_lt" || text == "%lanemask_le" ||
           text == "%lanemask_gt" || text == "%lanemask_ge";
}

void read_dims(std::istringstream& in, unsigned& x, unsigned& y, unsigned& z, const char* what) {
    std::string first;
    if (!(in >> first)) throw std::runtime_error(std::string("invalid ") + what);
    x = static_cast<unsigned>(number(first));
    y = 1;
    z = 1;
    std::string next;
    if (in >> next) y = static_cast<unsigned>(number(next));
    if (in >> next) z = static_cast<unsigned>(number(next));
    if (!x || !y || !z) throw std::runtime_error(std::string("invalid ") + what);
}

std::uint64_t operand(const Thread& thread, std::string text, unsigned tid, unsigned threads);

bool take_operand_mod(std::string& text, bool& negate, bool& absolute) {
    negate = false;
    absolute = false;
    if (text.size() >= 3 && text.front() == '|' && text.back() == '|') {
        absolute = true;
        text = text.substr(1, text.size() - 2);
    }
    if (text.size() >= 2 && text.front() == '-' &&
        (text[1] == '%' || text[1] == '|' || text[1] == 's' || text[1] == 'g' || text[1] == 'l' || text[1] == 'c')) {
        negate = true;
        text.erase(text.begin());
        if (text.size() >= 3 && text.front() == '|' && text.back() == '|') {
            absolute = true;
            text = text.substr(1, text.size() - 2);
        }
    }
    return negate || absolute;
}

std::string operand_register(std::string text) {
    bool negate = false, absolute = false;
    take_operand_mod(text, negate, absolute);
    return text;
}

const std::unordered_map<std::string, std::uint64_t>* symbol_address = nullptr;
bool ftz_active = false;
bool sat_active = false;
bool nan_minmax = false;
bool xorsign_minmax = false;
bool abs_minmax = false;
bool mip_level = false;
bool mip_grad = false;
int round_mode = FE_TONEAREST;

RoundScope::RoundScope(int mode) : previous(std::fegetround()) {
    if (mode != previous) std::fesetround(mode);
}

RoundScope::~RoundScope() {
    if (std::fegetround() != previous) std::fesetround(previous);
}

float saturate_f32(float value) {
    if (std::isnan(value) || value < 0.0f) return 0.0f;
    if (value > 1.0f) return 1.0f;
    return value;
}

float flush_f32(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0 && (bits & 0x007fffffu) != 0) {
        bits &= 0x80000000u;
        std::memcpy(&value, &bits, sizeof(value));
    }
    return value;
}

std::uint32_t float_bits(float value) {
    if (ftz_active) value = flush_f32(value);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float bits_float(std::uint64_t bits) {
    float value = 0;
    auto narrowed = static_cast<std::uint32_t>(bits);
    std::memcpy(&value, &narrowed, sizeof(value));
    return value;
}

std::uint64_t double_bits(double value) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

double bits_double(std::uint64_t bits) {
    double value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float fp8_to_float(std::uint8_t bits, bool e5m2) {
    const unsigned sign = bits >> 7;
    const unsigned exp_bits = e5m2 ? 5u : 4u;
    const unsigned mant_bits = e5m2 ? 2u : 3u;
    const unsigned exp = (bits >> mant_bits) & ((1u << exp_bits) - 1u);
    const unsigned mant = bits & ((1u << mant_bits) - 1u);
    const int bias = e5m2 ? 15 : 7;
    float value = 0;
    if (exp == 0) {
        value = std::ldexp(static_cast<float>(mant) / static_cast<float>(1u << mant_bits), 1 - bias);
    } else if (e5m2 && exp == 31) {
        value = mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else if (!e5m2 && exp == 15 && mant == 7) {
        value = std::numeric_limits<float>::quiet_NaN();
    } else {
        value = std::ldexp(1.0f + static_cast<float>(mant) / static_cast<float>(1u << mant_bits), static_cast<int>(exp) - bias);
    }
    return sign ? -value : value;
}

std::uint8_t float_to_fp8(float value, bool e5m2, bool satfinite) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t sign = (bits >> 31) & 1u;
    const int exp = static_cast<int>((bits >> 23) & 0xffu);
    std::uint32_t mant = bits & 0x7fffffu;
    const unsigned exp_bits = e5m2 ? 5u : 4u;
    const unsigned mant_bits = e5m2 ? 2u : 3u;
    const int bias = e5m2 ? 15 : 7;
    const unsigned max_exp = e5m2 ? 30u : 15u;
    const unsigned max_mant = e5m2 ? 3u : 6u;
    if (exp == 255) {
        if (mant) return static_cast<std::uint8_t>((sign << 7) | ((1u << mant_bits) - 1u) | (((1u << exp_bits) - 1u) << mant_bits));
        if (satfinite || !e5m2) return static_cast<std::uint8_t>((sign << 7) | (max_exp << mant_bits) | max_mant);
        return static_cast<std::uint8_t>((sign << 7) | (0x1fu << 2));
    }
    if (exp == 0 && mant == 0) return static_cast<std::uint8_t>(sign << 7);
    int unbiased = exp - 127;
    int target_exp = unbiased + bias;
    const unsigned shift = 23u - mant_bits;
    if (target_exp <= 0) {
        mant |= 0x800000u;
        int sub_shift = static_cast<int>(shift) + 1 - target_exp;
        if (sub_shift >= 32) return static_cast<std::uint8_t>(sign << 7);
        std::uint32_t half = 1u << (sub_shift - 1);
        std::uint32_t rounded = mant >> sub_shift;
        std::uint32_t rest = mant & ((1u << sub_shift) - 1u);
        if (rest > half || (rest == half && (rounded & 1u))) ++rounded;
        return static_cast<std::uint8_t>((sign << 7) | rounded);
    }
    std::uint32_t half = 1u << (shift - 1);
    std::uint32_t rounded = mant >> shift;
    std::uint32_t rest = mant & ((1u << shift) - 1u);
    if (rest > half || (rest == half && (rounded & 1u))) ++rounded;
    if (rounded == (1u << mant_bits)) {
        rounded = 0;
        ++target_exp;
    }
    if (target_exp > static_cast<int>(max_exp) || (!e5m2 && target_exp == 15 && rounded > max_mant)) {
        if (satfinite || !e5m2) return static_cast<std::uint8_t>((sign << 7) | (max_exp << mant_bits) | max_mant);
        return static_cast<std::uint8_t>((sign << 7) | (0x1fu << 2));
    }
    return static_cast<std::uint8_t>((sign << 7) | (static_cast<unsigned>(target_exp) << mant_bits) | rounded);
}

float narrow_float(std::uint8_t container, const std::string& type) {
    if (type == "e4m3" || type == "e5m2") return fp8_to_float(container, type == "e5m2");
    unsigned bits = container;
    unsigned exp_bits = 0, mant_bits = 0;
    int bias = 0;
    if (type == "e2m1") {
        bits = (container >> 2) & 0xfu;
        exp_bits = 2;
        mant_bits = 1;
        bias = 1;
    } else if (type == "e3m2" || type == "e2m3") {
        bits = container & 0x3fu;
        exp_bits = type == "e3m2" ? 3u : 2u;
        mant_bits = type == "e3m2" ? 2u : 3u;
        bias = type == "e3m2" ? 3 : 1;
    } else {
        throw std::runtime_error("unsupported narrow float type " + type);
    }
    const unsigned sign = bits >> (exp_bits + mant_bits);
    const unsigned exp = (bits >> mant_bits) & ((1u << exp_bits) - 1u);
    const unsigned mant = bits & ((1u << mant_bits) - 1u);
    float value = 0;
    if (exp == 0)
        value = std::ldexp(static_cast<float>(mant) / static_cast<float>(1u << mant_bits), 1 - bias);
    else
        value = std::ldexp(1.0f + static_cast<float>(mant) / static_cast<float>(1u << mant_bits),
                           static_cast<int>(exp) - bias);
    return sign ? -value : value;
}

float ue8m0_to_float(std::uint8_t bits) {
    if (bits == 0xff) return std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f, static_cast<int>(bits) - 127);
}

float e2m1_to_float(unsigned bits) {
    bits &= 0xfu;
    const unsigned sign = bits >> 3;
    const unsigned exp = (bits >> 1) & 3u;
    const unsigned mant = bits & 1u;
    float value = 0;
    if (exp == 0) value = std::ldexp(static_cast<float>(mant) / 2.0f, 0);
    else value = std::ldexp(1.0f + static_cast<float>(mant) / 2.0f, static_cast<int>(exp) - 1);
    return sign ? -value : value;
}

float ue4m3_to_float(std::uint8_t bits) {
    bits &= 0x7fu;
    if (bits == 0x7f) return std::numeric_limits<float>::quiet_NaN();
    const unsigned exp = (bits >> 3) & 0xfu;
    const unsigned mant = bits & 7u;
    if (exp == 0) return std::ldexp(static_cast<float>(mant) / 8.0f, 1 - 7);
    return std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
}

float half_to_float(std::uint16_t half) {
    std::uint32_t sign = (half >> 15) & 1u;
    std::uint32_t exp = (half >> 10) & 0x1fu;
    std::uint32_t mant = half & 0x3ffu;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign << 31;
        else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ffu;
            bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

std::uint16_t float_to_half(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::uint32_t sign = (bits >> 16) & 0x8000u;
    std::uint32_t raw_exp = (bits >> 23) & 0xffu;
    std::uint32_t mant = bits & 0x7fffffu;
    if (raw_exp == 0xff) return static_cast<std::uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0u));
    int exp = static_cast<int>(raw_exp) - 127 + 15;
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        int shift = 14 - exp;
        std::uint32_t half_mant = mant >> shift;
        std::uint32_t remainder = mant & ((1u << shift) - 1u);
        std::uint32_t halfway = 1u << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (half_mant & 1u))) ++half_mant;
        return static_cast<std::uint16_t>(sign | half_mant);
    }
    std::uint32_t half_mant = mant >> 13;
    std::uint32_t remainder = mant & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
        if (half_mant == 0x400u) {
            half_mant = 0;
            ++exp;
            if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | half_mant);
}

std::uint16_t float_to_half_away(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::uint32_t sign = (bits >> 16) & 0x8000u;
    std::uint32_t raw_exp = (bits >> 23) & 0xffu;
    std::uint32_t mant = bits & 0x7fffffu;
    if (raw_exp == 0xff) return static_cast<std::uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0u));
    int exp = static_cast<int>(raw_exp) - 127 + 15;
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x800000u;
        int shift = 14 - exp;
        std::uint32_t half_mant = mant >> shift;
        std::uint32_t remainder = mant & ((1u << shift) - 1u);
        std::uint32_t halfway = 1u << (shift - 1);
        if (remainder >= halfway) ++half_mant;
        return static_cast<std::uint16_t>(sign | half_mant);
    }
    std::uint32_t half_mant = mant >> 13;
    std::uint32_t remainder = mant & 0x1fffu;
    if (remainder >= 0x1000u) {
        ++half_mant;
        if (half_mant == 0x400u) {
            half_mant = 0;
            ++exp;
            if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | half_mant);
}

float bf16_to_float(std::uint16_t value) {
    std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float result = 0;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

std::uint16_t float_to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        std::uint16_t narrowed = static_cast<std::uint16_t>(bits >> 16);
        if (bits & 0x007fffffu) narrowed |= 0x0040u;
        return narrowed;
    }
    std::uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<std::uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

std::uint16_t float_to_bf16_directed(float value, char mode) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        std::uint16_t narrowed = static_cast<std::uint16_t>(bits >> 16);
        if (bits & 0x007fffffu) narrowed |= 0x0040u;
        return narrowed;
    }
    const bool negative = (bits & 0x80000000u) != 0;
    std::uint32_t kept = bits >> 16;
    std::uint32_t rest = bits & 0xffffu;
    if (rest && ((mode == 'p' && !negative) || (mode == 'm' && negative))) ++kept;
    return static_cast<std::uint16_t>(kept);
}

std::uint16_t float_to_bf16_away(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        std::uint16_t narrowed = static_cast<std::uint16_t>(bits >> 16);
        if (bits & 0x007fffffu) narrowed |= 0x0040u;
        return narrowed;
    }
    std::uint32_t kept = bits >> 16;
    std::uint32_t rest = bits & 0xffffu;
    if (rest > 0x8000u || rest == 0x8000u) ++kept;
    return static_cast<std::uint16_t>(kept);
}

std::uint16_t float_to_half_directed(float value, char mode) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::uint32_t sign = (bits >> 16) & 0x8000u;
    std::uint32_t raw_exp = (bits >> 23) & 0xffu;
    std::uint32_t mant = bits & 0x7fffffu;
    const bool negative = sign != 0;
    if (raw_exp == 0xff) return static_cast<std::uint16_t>(sign | 0x7c00u | (mant ? 0x200u : 0u));
    int exp = static_cast<int>(raw_exp) - 127 + 15;
    auto round_up = [&](std::uint32_t remainder, std::uint32_t halfway) {
        if (!remainder) return false;
        if (mode == 'z') return false;
        if (mode == 'p') return !negative;
        if (mode == 'm') return negative;
        return remainder > halfway;
    };
    if (exp >= 31) {
        if (mode == 'z') return static_cast<std::uint16_t>(sign | 0x7bffu);
        if (mode == 'p') return negative ? static_cast<std::uint16_t>(0xfbffu) : static_cast<std::uint16_t>(0x7c00u);
        if (mode == 'm') return negative ? static_cast<std::uint16_t>(0xfc00u) : static_cast<std::uint16_t>(0x7bffu);
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            if ((mode == 'p' && !negative) || (mode == 'm' && negative)) return static_cast<std::uint16_t>(sign | 1u);
            return static_cast<std::uint16_t>(sign);
        }
        mant |= 0x800000u;
        int shift = 14 - exp;
        std::uint32_t half_mant = mant >> shift;
        std::uint32_t remainder = mant & ((1u << shift) - 1u);
        if (round_up(remainder, 1u << (shift - 1))) ++half_mant;
        return static_cast<std::uint16_t>(sign | half_mant);
    }
    std::uint32_t half_mant = mant >> 13;
    std::uint32_t remainder = mant & 0x1fffu;
    if (round_up(remainder, 0x1000u)) {
        ++half_mant;
        if (half_mant == 0x400u) {
            half_mant = 0;
            ++exp;
            if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | half_mant);
}

std::uint32_t float_to_tf32(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) return bits & 0xffffe000u;
    // .rna rounds to nearest, and a tie rounds away from zero.
    return (bits + 0x00001000u) & 0xffffe000u;
}

std::uint32_t float_to_tf32_even(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) return bits & 0xffffe000u;
    std::uint32_t lsb = (bits >> 13) & 1u;
    return (bits + 0x00000fffu + lsb) & 0xffffe000u;
}

std::int32_t trunc_to_s32(double value) {
    if (std::isnan(value)) return 0;
    if (value >= 2147483648.0) return std::numeric_limits<std::int32_t>::max();
    if (value < -2147483648.0) return std::numeric_limits<std::int32_t>::min();
    return static_cast<std::int32_t>(value);
}

std::uint32_t trunc_to_u32(double value) {
    if (std::isnan(value) || value <= 0) return 0;
    if (value >= 4294967296.0) return 0xffffffffu;
    return static_cast<std::uint32_t>(value);
}

std::int64_t trunc_to_s64(double value) {
    if (std::isnan(value)) return 0;
    if (value >= 9223372036854775808.0) return std::numeric_limits<std::int64_t>::max();
    if (value < -9223372036854775808.0) return std::numeric_limits<std::int64_t>::min();
    return static_cast<std::int64_t>(value);
}

std::uint64_t trunc_to_u64(double value) {
    if (std::isnan(value) || value <= 0) return 0;
    if (value >= 18446744073709551616.0) return ~0ull;
    return static_cast<std::uint64_t>(value);
}

double nearest_even(double value) {
    if (!std::isfinite(value)) return value;
    double lower = std::floor(value);
    double fraction = value - lower;
    if (fraction < 0.5) return lower;
    if (fraction > 0.5) return lower + 1.0;
    return std::fmod(std::fabs(lower), 2.0) == 0.0 ? lower : lower + 1.0;
}

double double_operand(const Thread& thread, std::string text, unsigned tid, unsigned threads) {
    bool negate = false, absolute = false;
    if (take_operand_mod(text, negate, absolute)) {
        double value = double_operand(thread, text, tid, threads);
        if (absolute) value = std::fabs(value);
        if (negate) value = -value;
        return value;
    }
    if (ptxplus_memory(text)) return bits_double(ptxplus_load(thread, text, tid));
    if (!text.empty() && (text[0] == '%' || special_reg(text)))
        return bits_double(operand(thread, text, tid, threads));
    if (text.size() > 2 && text[0] == '0' && (text[1] == 'd' || text[1] == 'D'))
        return bits_double(number("0x" + text.substr(2)));
    char* end = nullptr;
    double value = std::strtod(text.c_str(), &end);
    if (!end || *end != '\0') throw std::runtime_error("invalid PTX double");
    return value;
}

float float_operand(const Thread& thread, std::string text, unsigned tid, unsigned threads) {
    bool negate = false, absolute = false;
    if (take_operand_mod(text, negate, absolute)) {
        float value = float_operand(thread, text, tid, threads);
        if (absolute) value = std::fabs(value);
        if (negate) value = -value;
        return ftz_active ? flush_f32(value) : value;
    }
    if (ptxplus_memory(text)) {
        float value = bits_float(ptxplus_load(thread, text, tid));
        return ftz_active ? flush_f32(value) : value;
    }
    if (!text.empty() && (text[0] == '%' || special_reg(text))) {
        float value = bits_float(operand(thread, text, tid, threads));
        return ftz_active ? flush_f32(value) : value;
    }
    if (text.size() > 2 && text[0] == '0' && (text[1] == 'f' || text[1] == 'F')) {
        float value = bits_float(number("0x" + text.substr(2)));
        return ftz_active ? flush_f32(value) : value;
    }
    char* end = nullptr;
    float value = std::strtof(text.c_str(), &end);
    if (!end || *end != '\0') throw std::runtime_error("invalid PTX float");
    return ftz_active ? flush_f32(value) : value;
}

float half_operand(const Thread& thread, std::string text, unsigned tid, unsigned threads) {
    if (!text.empty() && (text[0] == '%' || special_reg(text)))
        return half_to_float(static_cast<std::uint16_t>(operand(thread, text, tid, threads)));
    return float_operand(thread, text, tid, threads);
}

std::uint64_t operand(const Thread& thread, std::string text, unsigned tid, unsigned threads) {
    bool negate = false, absolute = false;
    if (take_operand_mod(text, negate, absolute)) {
        auto value = operand(thread, text, tid, threads);
        if (absolute) {
            if ((value >> 32) == 0 || (value >> 32) == 0xffffffffu) {
                auto narrowed = static_cast<std::int32_t>(value);
                value = static_cast<std::uint32_t>(narrowed < 0 ? -narrowed : narrowed);
            } else {
                auto signed_value = static_cast<std::int64_t>(value);
                if (signed_value < 0) value = static_cast<std::uint64_t>(-signed_value);
            }
        }
        if (negate) value = static_cast<std::uint64_t>(-static_cast<std::int64_t>(value));
        return value;
    }
    if (ptxplus_memory(text)) return ptxplus_load(thread, text, tid);
    if (text == "%tid.x") return tid % thread.ntid_x;
    if (text == "%tid.y") return (tid / thread.ntid_x) % thread.ntid_y;
    if (text == "%tid.z") return tid / (thread.ntid_x * thread.ntid_y);
    if (text == "%ntid.x") return thread.ntid_x;
    if (text == "%ntid.y") return thread.ntid_y;
    if (text == "%ntid.z") return thread.ntid_z;
    if (text == "%ctaid.x") return thread.cta_x;
    if (text == "%ctaid.y") return thread.cta_y;
    if (text == "%ctaid.z") return thread.cta_z;
    if (text == "%nctaid.x") return thread.ncta_x;
    if (text == "%nctaid.y") return thread.ncta_y;
    if (text == "%nctaid.z") return thread.ncta_z;
    if (text == "%laneid") return tid % 32;
    if (text == "%warpid") return tid / 32;
    if (text == "%nwarpid") return (threads + 31) / 32;
    if (text == "%smid") return thread.smid;
    if (text == "%nsmid") return thread.nsmid;
    if (text == "%clock" || text == "%clock64") return thread.clock;
    if (text == "%halfclock") return thread.clock / 2;
    if (text == "%clock_hi") return thread.clock >> 32;
    if (text == "%gridid") return thread.gridid;
    if (text == "%globaltimer") return thread.timer;
    if (text == "%globaltimer_lo") return thread.timer & 0xffffffffu;
    if (text == "%globaltimer_hi") return thread.timer >> 32;
    if (text == "%total_smem_size" || text == "%aggr_smem_size") return thread.shared_size;
    if (text == "%dynamic_smem_size") return thread.dynamic_size;
    if (text == "WARP_SZ") return 32;
    if (text == "%cluster_ctarank" || text == "%is_explicit_cluster") return 0;
    if (text == "%cluster_nctarank") return 1;
    if (text == "%cluster_ctaid.x" || text == "%cluster_ctaid.y" || text == "%cluster_ctaid.z") return 0;
    if (text == "%cluster_nctaid.x" || text == "%cluster_nctaid.y" || text == "%cluster_nctaid.z") return 1;
    if (text == "%clusterid.x") return thread.cta_x;
    if (text == "%clusterid.y") return thread.cta_y;
    if (text == "%clusterid.z") return thread.cta_z;
    if (text == "%nclusterid.x") return thread.ncta_x;
    if (text == "%nclusterid.y") return thread.ncta_y;
    if (text == "%nclusterid.z") return thread.ncta_z;
    unsigned special_index = 0;
    if (indexed_special(text, "%envreg", 32, special_index, false)) {
        if (special_index == 6) return thread.ncta_x;
        if (special_index == 7) return thread.ncta_y;
        if (special_index == 8) return thread.ncta_z;
        if (special_index == 9) {
            if (thread.ncta_z == 1 && thread.ncta_y == 1) return 1;
            if (thread.ncta_z == 1) return 2;
            return 3;
        }
        return 0;
    }
    if (indexed_special(text, "%pm", 8, special_index, false) ||
        indexed_special(text, "%pm", 8, special_index, true))
        return 0;
    if (text == "%lanemask_eq" || text == "%lanemask_lt" || text == "%lanemask_le" ||
        text == "%lanemask_gt" || text == "%lanemask_ge") {
        unsigned lane = tid % 32;
        std::uint32_t equal = 1u << lane;
        std::uint32_t lower = lane == 0 ? 0u : equal - 1u;
        std::uint32_t including = lower | equal;
        if (text == "%lanemask_eq") return equal;
        if (text == "%lanemask_lt") return lower;
        if (text == "%lanemask_le") return including;
        if (text == "%lanemask_gt") return ~including;
        return ~lower;
    }
    if (!text.empty() && text[0] == '%') return read_reg(thread, text);
    if (symbol_address) {
        auto found = symbol_address->find(text);
        if (found != symbol_address->end()) return found->second;
    }
    return number(text);
}

std::string param_name(std::string text) {
    if (text.size() < 3 || text.front() != '[' || text.back() != ']')
        throw std::runtime_error("expected PTX parameter operand");
    return text.substr(1, text.size() - 2);
}

std::string address_reg(std::string text) {
    if (text.size() < 3 || text.front() != '[' || text.back() != ']')
        throw std::runtime_error("expected PTX address operand");
    return text.substr(1, text.size() - 2);
}

const ByteSpace* ptx_shared_space = nullptr;
const ByteSpace* ptx_global_space = nullptr;
const ByteSpace* ptx_local_space = nullptr;
unsigned ptx_space_width = 4;
unsigned ptx_space_cta = 0;
unsigned ptx_space_threads = 1;
std::vector<PtxIncrement> ptx_increments;

bool ptxplus_memory(const std::string& text) {
    auto bracket = text.find('[');
    if (bracket == std::string::npos || text.back() != ']' || bracket == 0) return false;
    std::string space = text.substr(0, bracket);
    return space[0] == 's' || space[0] == 'g' || space[0] == 'l' || space[0] == 'c';
}

const ByteSpace* ptx_const_space = nullptr;

char ptxplus_space(const std::string& text) {
    if (text[0] == 's' || text[0] == 'g' || text[0] == 'l') return text[0];
    return 'c';
}

std::uint64_t ptxplus_address(const Thread& thread, std::string text, unsigned tid) {
    auto bracket = text.find('[');
    std::string inner = text.substr(bracket + 1, text.size() - bracket - 2);
    auto plus_eq = inner.find("+=");
    std::string inc_text;
    if (plus_eq != std::string::npos) {
        inc_text = inner.substr(plus_eq + 2);
        inner.resize(plus_eq);
    }
    std::uint64_t address = 0;
    auto split = inner.find_first_of("+");
    std::string left = split == std::string::npos ? inner : inner.substr(0, split);
    std::string right = split == std::string::npos ? std::string() : inner.substr(split + 1);
    auto value_of = [&](const std::string& item) -> std::uint64_t {
        if (!item.empty() && item[0] == '%') return read_reg(thread, item);
        return number(item);
    };
    address = value_of(left);
    if (!right.empty()) address += value_of(right);
    if (!inc_text.empty()) {
        if (left.empty() || left[0] != '%') throw std::runtime_error("invalid PTXPlus postincrement");
        ptx_increments.push_back({tid, left, value_of(inc_text)});
    }
    return address;
}

std::uint64_t ptxplus_base(const std::string& text) {
    auto bracket = text.find('[');
    if (bracket == std::string::npos || !symbol_address) return 0;
    std::string prefix = text.substr(0, bracket);
    auto found = symbol_address->find(prefix);
    return found == symbol_address->end() ? 0 : found->second;
}

std::uint64_t ptxplus_load(const Thread& thread, const std::string& text, unsigned tid) {
    auto address = ptxplus_address(thread, text, tid) + ptxplus_base(text);
    char space_name = ptxplus_space(text);
    const ByteSpace* space = space_name == 's' ? ptx_shared_space : space_name == 'l' ? ptx_local_space :
                             space_name == 'c' ? ptx_const_space : ptx_global_space;
    if (!space) throw std::runtime_error("PTXPlus memory is not available");
    auto key = address;
    if (space_name == 'l')
        key = ((static_cast<std::uint64_t>(ptx_space_cta * ptx_space_threads + tid) << 32) | address);
    return load_bytes(*space, key, ptx_space_width, false, "PTXPlus load from uninitialized address");
}

std::string next_wide_reg(const std::string& name) {
    std::size_t digit = name.size();
    while (digit > 0 && std::isdigit(static_cast<unsigned char>(name[digit - 1]))) --digit;
    if (digit == name.size() || digit == 0 || name[0] != '%')
        throw std::runtime_error("invalid PTXPlus wide register " + name);
    return name.substr(0, digit) + std::to_string(std::stoul(name.substr(digit)) + 1);
}

bool label_line(const std::string& line, std::string& name, std::string& rest) {
    auto colon = line.find(':');
    if (colon == std::string::npos || colon == 0) return false;
    for (std::size_t i = 0; i < colon; ++i) {
        unsigned char ch = static_cast<unsigned char>(line[i]);
        if (!std::isalnum(ch) && ch != '_' && ch != '$') return false;
    }
    name = line.substr(0, colon);
    rest = trim(line.substr(colon + 1));
    return true;
}

unsigned global_width(const std::string& type) {
    if (type == ".b8" || type == ".u8" || type == ".s8") return 1;
    if (type == ".b16" || type == ".u16" || type == ".s16" || type == ".f16") return 2;
    if (type == ".b32" || type == ".u32" || type == ".s32" || type == ".f32") return 4;
    if (type == ".b64" || type == ".u64" || type == ".s64" || type == ".f64") return 8;
    return 0;
}

bool take_prefix(std::string& line, const char* prefix) {
    std::string text(prefix);
    if (line.rfind(text, 0) != 0) return false;
    if (line.size() > text.size() && line[text.size()] != ' ' && line[text.size()] != '\t') return false;
    line = trim(line.substr(text.size()));
    return true;
}

bool parse_global_decl(std::string line, PtxGlobal& out, bool& external) {
    external = false;
    if (!line.empty() && line.back() == ';') line.pop_back();
    line = trim(line);
    while (take_prefix(line, ".visible") || take_prefix(line, ".weak") || take_prefix(line, ".common")) {
    }
    if (take_prefix(line, ".extern")) external = true;
    if (!take_prefix(line, ".global")) return false;
    out = PtxGlobal{};
    if (take_prefix(line, ".align")) {
        std::istringstream align_in(line);
        std::string align_text;
        if (!(align_in >> align_text)) throw std::runtime_error("invalid PTX global alignment");
        out.align = static_cast<unsigned>(number(align_text));
        std::getline(align_in, line);
        line = trim(line);
    }
    std::istringstream in(line);
    std::string type;
    if (!(in >> type)) throw std::runtime_error("invalid PTX global declaration");
    if (type == ".texref" || type == ".samplerref" || type == ".surfref") return false;
    out.width = global_width(type);
    if (!out.align || !out.width) throw std::runtime_error("invalid PTX global declaration");
    std::string name;
    if (!(in >> name)) throw std::runtime_error("invalid PTX global declaration");
    std::uint64_t count = 1;
    auto bracket = name.find('[');
    if (bracket != std::string::npos) {
        auto close = name.find(']', bracket);
        if (close == std::string::npos || close + 1 != name.size())
            throw std::runtime_error("invalid PTX global declaration");
        count = number(name.substr(bracket + 1, close - bracket - 1));
        name = name.substr(0, bracket);
    }
    if (name.empty() || !count || count > (1u << 20)) throw std::runtime_error("invalid PTX global declaration");
    out.name = name;
    out.bytes = static_cast<std::size_t>(count) * out.width;
    std::string rest;
    std::getline(in, rest);
    rest = trim(rest);
    if (rest.empty()) return true;
    if (rest[0] != '=') throw std::runtime_error("invalid PTX global initializer");
    rest = trim(rest.substr(1));
    if (!rest.empty() && rest.front() == '{') {
        if (rest.back() != '}') throw std::runtime_error("invalid PTX global initializer");
        rest = rest.substr(1, rest.size() - 2);
        for (char& ch : rest) if (ch == ',') ch = ' ';
    }
    std::istringstream values(rest);
    std::string item;
    while (values >> item) out.init.push_back(number(item));
    if (out.init.empty() || out.init.size() > count) throw std::runtime_error("invalid PTX global initializer");
    return true;
}

std::uint64_t align_up(std::uint64_t address, std::uint64_t align) {
    return (address + align - 1) / align * align;
}
}
