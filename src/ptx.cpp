// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "ptx.hpp"
#include "config.hpp"
#include <algorithm>
#include <cctype>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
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
};

std::string trim(std::string s) {
    auto first = s.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    auto last = s.find_last_not_of(" \t\r");
    return s.substr(first, last - first + 1);
}

using ByteSpace = std::unordered_map<std::uint64_t, std::uint8_t>;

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
    if (opcode.find(".v2.") != std::string::npos) return 2;
    return 1;
}

bool signed_load(const std::string& opcode) {
    return opcode.find(".s8") != std::string::npos || opcode.find(".s16") != std::string::npos ||
           opcode.find(".s32") != std::string::npos || opcode.find(".s64") != std::string::npos;
}

bool memory_type_ok(const std::string& opcode) {
    static const char* types[] = {".u8", ".s8", ".b8", ".u16", ".s16", ".b16", ".u32", ".s32", ".b32",
                                  ".f32", ".u64", ".s64", ".b64", ".f64", ".v2.u32", ".v2.s32", ".v2.f32",
                                  ".v2.u64", ".v4.u32", ".v4.s32", ".v4.f32"};
    for (const char* type : types)
        if (opcode.size() >= std::strlen(type) && opcode.compare(opcode.size() - std::strlen(type), std::strlen(type), type) == 0)
            return true;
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

struct RoundScope {
    int previous;
    explicit RoundScope(int mode) : previous(std::fegetround()) {
        if (mode != previous) std::fesetround(mode);
    }
    ~RoundScope() {
        if (std::fegetround() != previous) std::fesetround(previous);
    }
};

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
    if (text == "%dynamic_smem_size") return 0;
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
struct PtxIncrement {
    unsigned tid = 0;
    std::string reg;
    std::uint64_t add = 0;
};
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

std::vector<WarpTrace> run_ptx(const std::string& path, PtxLaunch* launch, const SimConfig* config) {
    static std::uint64_t next_gridid = 1;
    const std::uint64_t gridid = next_gridid++;
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open trace");
    unsigned ntid_x = 0, ntid_y = 1, ntid_z = 1;
    unsigned grid_x = 1, grid_y = 1, grid_z = 1;
    ByteSpace memory;
    if (launch && launch->memory) memory = launch->memory->global;
    ByteSpace shared;
    ByteSpace constant;
    ByteSpace local;
    std::unordered_map<std::uint64_t, std::uint64_t> texture;
    std::unordered_map<std::uint64_t, std::uint64_t> surface;
    unsigned tex_width = 0;
    unsigned tex_height = 0;
    bool tex_sampler = false;
    unsigned tex_filter = 0;
    unsigned tex_flags = 0;
    unsigned tex_address[3] = {0, 0, 0};
    float tex_border[4] = {};
    unsigned surf_width = 0;
    unsigned surf_height = 0;
    unsigned surf_depth = 0;
    unsigned surf_layers = 0;
    std::unordered_map<std::string, std::uint64_t> params;
    std::unordered_map<std::string, std::uint64_t> params_hi;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> expect;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> expect_shared;
    std::vector<std::string> program;
    std::unordered_map<std::string, std::size_t> labels;
    std::unordered_map<std::string, std::vector<std::string>> branch_targets;
    std::unordered_map<std::string, std::size_t> entries;
    std::unordered_map<std::string, std::uint64_t> symbols;
    std::unordered_map<std::uint64_t, std::string> opaque;
    std::uint64_t shared_next = 0;
    bool ptxplus_kernel = false;
    std::vector<std::pair<std::string, unsigned>> param_decls;
    auto note_params = [&](const std::string& text) {
        std::size_t pos = 0;
        while ((pos = text.find(".param", pos)) != std::string::npos) {
            auto type_start = text.find('.', pos + 6);
            if (type_start == std::string::npos) break;
            auto type_end = text.find_first_of(" \t\r\n", type_start);
            if (type_end == std::string::npos) break;
            auto name_start = text.find_first_not_of(" \t\r\n", type_end);
            if (name_start == std::string::npos) break;
            auto name_end = text.find_first_of(" \t\r\n,)", name_start);
            std::string type = text.substr(type_start, type_end - type_start);
            std::string name = text.substr(name_start, name_end - name_start);
            unsigned bytes = type == ".u64" || type == ".b64" || type == ".s64" || type == ".f64" ? 8u : 4u;
            if (!name.empty()) param_decls.push_back({name, bytes});
            pos = name_end == std::string::npos ? text.size() : name_end;
        }
    };
    std::uint64_t local_next = 0;
    std::uint64_t const_next = 0;
    std::uint64_t global_next = 0x10000;
    struct FuncSig {
        std::string ret;
        std::vector<std::string> args;
    };
    std::unordered_map<std::string, FuncSig> funcs;
    std::string pending_sig;
    std::string pending_sig_name;
    auto finish_sig = [&]() {
        if (pending_sig_name.empty()) return;
        FuncSig sig;
        auto open = pending_sig.find('(');
        auto name_at = pending_sig.find(pending_sig_name);
        if (open != std::string::npos && name_at != std::string::npos && open < name_at) {
            auto close = pending_sig.find(')', open);
            if (close != std::string::npos) {
                std::string ret = pending_sig.substr(open, close - open);
                auto named = ret.find_last_of(" \t");
                if (named != std::string::npos) sig.ret = ret.substr(named + 1);
            }
        }
        std::size_t pos = 0;
        bool skipped_ret = sig.ret.empty();
        while ((pos = pending_sig.find(".param", pos)) != std::string::npos) {
            auto type_end = pending_sig.find_first_of(" \t", pending_sig.find('.', pos + 6));
            if (type_end == std::string::npos) break;
            auto name_start = pending_sig.find_first_not_of(" \t", type_end);
            if (name_start == std::string::npos) break;
            auto name_end = pending_sig.find_first_of(" \t,)", name_start);
            std::string pname = pending_sig.substr(name_start, name_end - name_start);
            if (!skipped_ret) skipped_ret = true;
            else if (!pname.empty()) sig.args.push_back(pname);
            pos = name_end == std::string::npos ? pending_sig.size() : name_end;
        }
        funcs[pending_sig_name] = std::move(sig);
        pending_sig.clear();
        pending_sig_name.clear();
    };
    std::string pending_entry;
    std::string pending_targets;
    std::string kernel_name;
    if (launch && !launch->entry.empty()) kernel_name = launch->entry;
    for (std::string line; std::getline(file, line);) {
        line = trim(line);
        if (line.find('$') != std::string::npos) ptxplus_kernel = true;
        if (line.rfind(".version", 0) == 0 && line.find('+') != std::string::npos) ptxplus_kernel = true;
        if (line.find(".func") == std::string::npos && line.find(".param") != std::string::npos &&
            (line.find(".entry") != std::string::npos || line.rfind(".param", 0) == 0))
            note_params(line);
        if (line.rfind("// gpusim.threads ", 0) == 0) {
            std::istringstream in(line.substr(18));
            read_dims(in, ntid_x, ntid_y, ntid_z, "gpusim.threads");
        } else if (line.rfind("// gpusim.grid ", 0) == 0) {
            std::istringstream in(line.substr(15));
            read_dims(in, grid_x, grid_y, grid_z, "gpusim.grid");
        }
        else if (line.rfind("// gpusim.param ", 0) == 0) {
            std::istringstream in(line.substr(16));
            std::string name, value;
            if (!(in >> name >> value)) throw std::runtime_error("invalid gpusim.param line");
            params[name] = number(value);
            std::string high;
            if (in >> high) params_hi[name] = number(high);
        }
        else if (line.rfind("// gpusim.mem ", 0) == 0) {
            std::istringstream in(line.substr(14));
            std::string address, value;
            if (!(in >> address >> value)) throw std::runtime_error("invalid gpusim.mem line");
            auto stored = number(value);
            store_bytes(memory, number(address), stored, word_width(stored));
        } else if (line.rfind("// gpusim.texwidth ", 0) == 0) {
            tex_width = static_cast<unsigned>(number(trim(line.substr(19))));
        } else if (line.rfind("// gpusim.texheight ", 0) == 0) {
            tex_height = static_cast<unsigned>(number(trim(line.substr(20))));
        } else if (line.rfind("// gpusim.texfilter ", 0) == 0) {
            tex_filter = static_cast<unsigned>(number(trim(line.substr(20))));
            tex_sampler = true;
        } else if (line.rfind("// gpusim.texaddr ", 0) == 0) {
            auto mode = static_cast<unsigned>(number(trim(line.substr(18))));
            tex_address[0] = tex_address[1] = tex_address[2] = mode;
            tex_sampler = true;
        } else if (line.rfind("// gpusim.texnorm ", 0) == 0) {
            if (number(trim(line.substr(18)))) tex_flags |= 2u;
            tex_sampler = true;
        } else if (line.rfind("// gpusim.tex2 ", 0) == 0) {
            std::istringstream in(line.substr(15));
            std::string x, y, value;
            if (!(in >> x >> y >> value)) throw std::runtime_error("invalid gpusim.tex2 line");
            if (!tex_width) throw std::runtime_error("gpusim.tex2 needs gpusim.texwidth");
            texture[number(y) * tex_width + number(x)] = number(value);
        } else if (line.rfind("// gpusim.tex3 ", 0) == 0) {
            std::istringstream in(line.substr(15));
            std::string x, y, z, value;
            if (!(in >> x >> y >> z >> value)) throw std::runtime_error("invalid gpusim.tex3 line");
            if (!tex_width || !tex_height) throw std::runtime_error("gpusim.tex3 needs gpusim.texwidth and gpusim.texheight");
            texture[(number(z) * tex_height + number(y)) * tex_width + number(x)] = number(value);
        } else if (line.rfind("// gpusim.surfwidth ", 0) == 0) {
            surf_width = static_cast<unsigned>(number(trim(line.substr(20))));
        } else if (line.rfind("// gpusim.surfheight ", 0) == 0) {
            surf_height = static_cast<unsigned>(number(trim(line.substr(21))));
        } else if (line.rfind("// gpusim.surfdepth ", 0) == 0) {
            surf_depth = static_cast<unsigned>(number(trim(line.substr(20))));
        } else if (line.rfind("// gpusim.surf3 ", 0) == 0) {
            std::istringstream in(line.substr(16));
            std::string x, y, z, value;
            if (!(in >> x >> y >> z >> value)) throw std::runtime_error("invalid gpusim.surf3 line");
            if (!surf_width || !surf_height) throw std::runtime_error("gpusim.surf3 needs gpusim.surfwidth and gpusim.surfheight");
            surface[(number(z) * surf_height + number(y)) * surf_width + number(x)] = number(value);
        } else if (line.rfind("// gpusim.surfarray ", 0) == 0) {
            surf_layers = static_cast<unsigned>(number(trim(line.substr(20))));
        } else if (line.rfind("// gpusim.surfa ", 0) == 0) {
            std::istringstream in(line.substr(16));
            std::string layer, x, y, z, value;
            if (!(in >> layer >> x >> y >> z >> value)) throw std::runtime_error("invalid gpusim.surfa line");
            if (!surf_width || !surf_height || !surf_depth)
                throw std::runtime_error("gpusim.surfa needs gpusim.surfwidth, gpusim.surfheight, and gpusim.surfdepth");
            auto plane = static_cast<std::uint64_t>(surf_width) * surf_height * surf_depth;
            surface[number(layer) * plane + (number(z) * surf_height + number(y)) * surf_width + number(x)] = number(value);
        } else if (line.rfind("// gpusim.surf2 ", 0) == 0) {
            std::istringstream in(line.substr(16));
            std::string x, y, value;
            if (!(in >> x >> y >> value)) throw std::runtime_error("invalid gpusim.surf2 line");
            if (!surf_width) throw std::runtime_error("gpusim.surf2 needs gpusim.surfwidth");
            surface[number(y) * surf_width + number(x)] = number(value);
        } else if (line.rfind("// gpusim.surf ", 0) == 0) {
            std::istringstream in(line.substr(15));
            std::string address, value;
            if (!(in >> address >> value)) throw std::runtime_error("invalid gpusim.surf line");
            surface[number(address)] = number(value);
        } else if (line.rfind("// gpusim.tex ", 0) == 0) {
            std::istringstream in(line.substr(14));
            std::string address, value;
            if (!(in >> address >> value)) throw std::runtime_error("invalid gpusim.tex line");
            texture[number(address)] = number(value);
        } else if (line.rfind("// gpusim.const ", 0) == 0) {
            std::istringstream in(line.substr(16));
            std::string address, value;
            if (!(in >> address >> value)) throw std::runtime_error("invalid gpusim.const line");
            auto stored = number(value);
            store_bytes(constant, number(address), stored, word_width(stored));
        } else if (line.rfind("// gpusim.smem ", 0) == 0) {
            std::istringstream in(line.substr(15));
            std::string address, value;
            if (!(in >> address >> value)) throw std::runtime_error("invalid gpusim.smem line");
            auto stored = number(value);
            store_bytes(shared, number(address), stored, word_width(stored));
        } else if (line.rfind("// gpusim.expect.smem ", 0) == 0) {
            std::istringstream in(line.substr(22));
            std::string address, value;
            if (!(in >> address >> value)) throw std::runtime_error("invalid gpusim.expect.smem line");
            expect_shared.push_back({number(address), number(value)});
        } else if (line.rfind("// gpusim.expect ", 0) == 0) {
            std::istringstream in(line.substr(17));
            std::string address, value;
            if (!(in >> address >> value)) throw std::runtime_error("invalid gpusim.expect line");
            expect.push_back({number(address), number(value)});
        } else if ([&] {
            PtxGlobal decl;
            bool external = false;
            if (!parse_global_decl(line, decl, external)) return false;
            if (external) return true;
            if (symbols.count(decl.name)) throw std::runtime_error("invalid PTX global declaration");
            std::uint64_t address = 0;
            if (launch && launch->globals.count(decl.name)) {
                address = launch->globals[decl.name];
            } else if (launch && launch->memory && launch->memory->symbol.count(path + "\n" + decl.name)) {
                address = launch->memory->symbol[path + "\n" + decl.name];
            } else {
                auto& next = launch && launch->memory ? launch->memory->symbol_next : global_next;
                if (!next) next = 0x10000;
                next = align_up(next, decl.align);
                address = next;
                next += decl.bytes;
                if (launch && launch->memory) launch->memory->symbol[path + "\n" + decl.name] = address;
            }
            symbols[decl.name] = address;
            bool fresh = true;
            for (std::size_t i = 0; i < decl.bytes; ++i) {
                if (memory.count(address + i)) fresh = false;
            }
            if (fresh) {
                for (std::size_t i = 0; i < decl.bytes; ++i) memory[address + i] = 0;
                for (std::size_t i = 0; i < decl.init.size(); ++i)
                    store_bytes(memory, address + i * decl.width, decl.init[i], decl.width);
            }
            return true;
        }()) {
        } else if ([&] {
            std::string decl = line;
            if (!decl.empty() && decl.back() == ';') decl.pop_back();
            decl = trim(decl);
            while (take_prefix(decl, ".visible") || take_prefix(decl, ".weak") || take_prefix(decl, ".common")) {
            }
            if (!take_prefix(decl, ".global")) return false;
            std::istringstream in(decl);
            std::string type, name;
            if (!(in >> type >> name)) return false;
            if (type != ".texref" && type != ".samplerref" && type != ".surfref") return false;
            if (name.empty() || symbols.count(name)) throw std::runtime_error("invalid PTX opaque declaration");
            std::uint64_t address = 0;
            if (launch && launch->memory && launch->memory->symbol.count(path + "\n" + name)) {
                address = launch->memory->symbol[path + "\n" + name];
            } else {
                auto& next = launch && launch->memory ? launch->memory->symbol_next : global_next;
                if (!next) next = 0x10000;
                next = align_up(next, 8);
                address = next;
                next += 8;
                if (launch && launch->memory) launch->memory->symbol[path + "\n" + name] = address;
            }
            symbols[name] = address;
            opaque[address] = type;
            return true;
        }()) {
        } else if (line.rfind(".shared", 0) == 0 || line.rfind(".local", 0) == 0 || line.rfind(".const", 0) == 0) {
            const bool shared_decl = line.rfind(".shared", 0) == 0;
            const bool const_decl = line.rfind(".const", 0) == 0;
            std::string decl = line;
            if (decl.rfind(".const[", 0) == 0) {
                auto bank_close = decl.find(']');
                if (bank_close == std::string::npos) throw std::runtime_error("invalid PTX memory declaration");
                decl = ".const" + decl.substr(bank_close + 1);
            }
            auto bracket = decl.rfind('[');
            auto close = decl.find(']', bracket == std::string::npos ? 0 : bracket);
            if (bracket == std::string::npos || close == std::string::npos || close < bracket)
                throw std::runtime_error("invalid PTX memory declaration");
            std::string head = trim(decl.substr(0, bracket));
            auto space = head.find_last_of(" \t");
            if (space == std::string::npos) throw std::runtime_error("invalid PTX memory declaration");
            std::string name = head.substr(space + 1);
            std::string type_text = head;
            auto type_at = type_text.find_last_of('.');
            unsigned width = 1;
            if (type_at != std::string::npos) {
                std::string type = type_text.substr(type_at);
                auto cut = type.find_first_of(" \t");
                if (cut != std::string::npos) type.resize(cut);
                unsigned typed = global_width(type);
                if (typed) width = typed;
            }
            auto count = number(decl.substr(bracket + 1, close - bracket - 1));
            auto bytes = count * width;
            unsigned align = width;
            auto align_at = decl.find(".align");
            if (align_at != std::string::npos) {
                std::istringstream align_in(decl.substr(align_at + 6));
                std::string align_text;
                if (!(align_in >> align_text)) throw std::runtime_error("invalid PTX alignment");
                align = static_cast<unsigned>(number(align_text));
            }
            if (!align || name.empty() || symbols.count(name)) throw std::runtime_error("invalid PTX memory declaration");
            auto& next = shared_decl ? shared_next : const_decl ? const_next : local_next;
            next = (next + align - 1) / align * align;
            symbols[name] = next;
            next += bytes;
            std::string init = decl.substr(close + 1);
            while (init.find('}') == std::string::npos && decl.find('=') != std::string::npos) {
                std::string more;
                if (!std::getline(file, more)) throw std::runtime_error("invalid PTX memory initializer");
                init += " " + trim(more);
            }
            auto eq = init.find('=');
            if (eq != std::string::npos) {
                init = init.substr(eq + 1);
                for (char& ch : init) if (ch == '{' || ch == '}' || ch == ',' || ch == ';') ch = ' ';
                std::istringstream values(init);
                std::string item;
                std::uint64_t index = 0;
                ByteSpace& target = shared_decl ? shared : constant;
                while (values >> item) {
                    if (!shared_decl && !const_decl) break;
                    store_bytes(target, symbols[name] + index * width, number(item), width);
                    ++index;
                }
            }
        } else if (line.find(".func") != std::string::npos || line.find(".entry") != std::string::npos) {
            std::string name = line;
            auto paren = name.rfind('(');
            if (paren != std::string::npos) name = name.substr(0, paren);
            name = trim(name);
            auto space = name.find_last_of(" \t)");
            if (space != std::string::npos) name = name.substr(space + 1);
            pending_entry = name;
            pending_sig_name = name;
            pending_sig = line;
            int depth = 0;
            for (char ch : pending_sig) depth += ch == '(' ? 1 : ch == ')' ? -1 : 0;
            if (depth == 0 && pending_sig.find('(') != std::string::npos) finish_sig();
            if (line.find(".entry") != std::string::npos && (!launch || launch->entry.empty()))
                kernel_name = name;
        } else if (!pending_sig_name.empty()) {
            pending_sig += " " + line;
            int depth = 0;
            for (char ch : pending_sig) depth += ch == '(' ? 1 : ch == ')' ? -1 : 0;
            if (depth == 0) finish_sig();
        } else if (!line.empty() && (line.rfind(".branchtargets", 0) == 0 ||
                   (line[0] != '/' && line[0] != '.' && line != "{" && line != "}" &&
                    line != "(" && line != ")" && line != ");"))) {
            std::string name, rest;
            if (label_line(line, name, rest)) {
                if (labels.count(name)) throw std::runtime_error("duplicate PTX label " + name);
                labels[name] = program.size();
                line = rest;
                if (line.empty()) {
                    pending_targets = name;
                    continue;
                }
            } else if (line.rfind(".branchtargets", 0) == 0) {
                name = pending_targets;
            }
            if (!line.empty() && line.back() == ';') line.pop_back();
            line = trim(line);
            if (line.rfind(".branchtargets", 0) == 0) {
                if (name.empty()) throw std::runtime_error("invalid PTX branch targets");
                std::string list = trim(line.substr(std::strlen(".branchtargets")));
                std::vector<std::string> targets;
                std::string token;
                for (char ch : list + ",") {
                    if (ch == ',' || std::isspace(static_cast<unsigned char>(ch))) {
                        if (token.empty()) continue;
                        auto compact = token.find('<');
                        if (compact != std::string::npos && token.back() == '>') {
                            std::string prefix = token.substr(0, compact);
                            unsigned count = static_cast<unsigned>(number(token.substr(compact + 1, token.size() - compact - 2)));
                            for (unsigned i = 0; i < count; ++i) targets.push_back(prefix + std::to_string(i));
                        } else {
                            targets.push_back(token);
                        }
                        token.clear();
                    } else {
                        token.push_back(ch);
                    }
                }
                if (targets.empty() || branch_targets.count(name)) throw std::runtime_error("invalid PTX branch targets");
                branch_targets[name] = std::move(targets);
                pending_targets.clear();
                continue;
            }
            if (!line.empty()) {
                if (!pending_entry.empty()) {
                    entries[pending_entry] = program.size();
                    pending_entry.clear();
                }
                program.push_back(line);
            }
        }
    }
    if (launch && launch->memory && launch->memory->texture_bound) {
        texture = launch->memory->texture;
        tex_width = launch->memory->tex_width;
        tex_height = launch->memory->tex_height;
        tex_sampler = launch->memory->tex_sampler;
        tex_filter = launch->memory->tex_filter;
        tex_flags = launch->memory->tex_flags;
        for (unsigned i = 0; i < 3; ++i) tex_address[i] = launch->memory->tex_address[i];
        for (unsigned i = 0; i < 4; ++i) tex_border[i] = launch->memory->tex_border[i];
    }
    if (launch && launch->memory && launch->memory->surface_bound) {
        surface = launch->memory->surface;
        surf_width = launch->memory->surf_width;
        surf_height = launch->memory->surf_height;
    }
    if (launch && launch->set_threads) {
        ntid_x = launch->threads[0];
        ntid_y = launch->threads[1];
        ntid_z = launch->threads[2];
    }
    if (launch && launch->set_grid) {
        grid_x = launch->grid[0];
        grid_y = launch->grid[1];
        grid_z = launch->grid[2];
    }
    if (launch) {
        for (const auto& param : launch->params) params[param.first] = param.second;
    }
    unsigned threads = ntid_x * ntid_y * ntid_z;
    unsigned grid = grid_x * grid_y * grid_z;
    unsigned sms = 2;
    if (config && config->sms > 0) sms = static_cast<unsigned>(config->sms);
    if (!threads || !grid || program.empty()) throw std::runtime_error("empty PTX kernel");
    symbol_address = &symbols;
    struct ClearSymbols {
        ~ClearSymbols() { symbol_address = nullptr; }
    } clear_symbols;
    auto shared_init = shared;
    std::vector<WarpTrace> launched;
    std::unordered_map<std::string, unsigned> reg_ids;
    auto reg_id = [&](const std::string& name) {
        auto found = reg_ids.find(name);
        if (found != reg_ids.end()) return found->second;
        unsigned id = static_cast<unsigned>(reg_ids.size() + 1);
        reg_ids[name] = id;
        return id;
    };
    for (unsigned cta = 0; cta < grid; ++cta) {
    unsigned cta_x = cta % grid_x;
    unsigned cta_y = (cta / grid_x) % grid_y;
    unsigned cta_z = cta / (grid_x * grid_y);
    shared = shared_init;
    std::vector<std::uint64_t> local_sp(threads, local_next);
    if (ptxplus_kernel) {
        std::uint64_t offset = 0;
        for (const auto& decl : param_decls) {
            offset = (offset + decl.second - 1) / decl.second * decl.second;
            auto found = params.find(decl.first);
            std::uint64_t value = found == params.end() ? 0 : found->second;
            store_bytes(shared, 0x10 + offset, value, decl.second);
            offset += decl.second;
        }
    }
    ptx_shared_space = &shared;
    ptx_global_space = &memory;
    ptx_local_space = &local;
    ptx_const_space = &constant;
    ptx_space_cta = cta;
    ptx_space_threads = threads;
    ByteSpace sstarr;
    std::string sst_dest;
    std::string sst_base;
    std::vector<std::uint32_t> sst_fill(threads, 0);
    bool sst_pending = false;
    struct Mbarrier {
        bool valid = false;
        std::uint32_t expected = 0;
        std::uint32_t pending = 0;
        std::uint32_t phase = 0;
        std::int32_t tx = 0;
    };
    std::unordered_map<std::uint64_t, Mbarrier> barriers;
    std::unordered_map<std::uint64_t, std::uint32_t> tmem;
    unsigned tmem_next = 0;
    std::unordered_map<unsigned, unsigned> tmem_alloc;
    std::vector<Thread> state(threads);
    for (auto& thread : state) {
        thread.cta_x = cta_x;
        thread.smid = cta % sms;
        thread.nsmid = sms;
        thread.cta_y = cta_y;
        thread.cta_z = cta_z;
        thread.ncta_x = grid_x;
        thread.ncta_y = grid_y;
        thread.ncta_z = grid_z;
        thread.ntid_x = ntid_x;
        thread.ntid_y = ntid_y;
        thread.ntid_z = ntid_z;
        thread.gridid = gridid;
        thread.shared_size = static_cast<unsigned>(shared_next);
    }
    if (ptxplus_kernel) {
        for (unsigned tid = 0; tid < threads; ++tid) {
            unsigned tid_x = tid % ntid_x;
            unsigned tid_y = (tid / ntid_x) % ntid_y;
            unsigned tid_z = tid / (ntid_x * ntid_y);
            state[tid].reg["%r0"] = tid_x + (tid_y << 16) + (tid_z << 26);
        }
    }
    std::vector<WarpTrace> warps((threads + 31) / 32);
    for (unsigned w = 0; w < warps.size(); ++w) {
        warps[w].warp = w;
        warps[w].block_x = cta_x;
        warps[w].block_y = cta_y;
        warps[w].block_z = cta_z;
    }
    std::size_t start_pc = 0;
    if (!kernel_name.empty()) {
        auto found = entries.find(kernel_name);
        if (found == entries.end()) throw std::runtime_error("PTX kernel entry has no instructions");
        start_pc = found->second;
    }
    std::vector<std::size_t> tpc(threads, start_pc);
    std::vector<std::vector<std::size_t>> returns(threads);
    std::vector<std::vector<std::unordered_map<std::string, std::uint64_t>>> frames(threads);
    std::vector<std::vector<std::string>> ret_dest(threads);
    for (unsigned tid = 0; tid < threads; ++tid) frames[tid].push_back({});
    std::vector<std::vector<std::size_t>> breaks(threads);
    std::vector<char> warp_done(warps.size(), 0);
    std::vector<char> signaled_barrier(warps.size(), 0);
    std::vector<unsigned> signaled_id(warps.size(), 0);
    std::vector<unsigned> red_count(warps.size(), 0);
    std::vector<std::string> red_dest(warps.size());
    std::vector<char> at_barrier(warps.size(), 0);
    std::vector<unsigned> barrier_id(warps.size(), 0);
    std::vector<std::size_t> wgmma_done((warps.size() + 3) / 4, static_cast<std::size_t>(-1));
    int steps = 0;
    while (true) {
        bool any = false;
        for (unsigned w = 0; w < warps.size(); ++w) any = any || !warp_done[w];
        if (!any) break;
        if (++steps > 1000000) throw std::runtime_error("PTX kernel exceeded step limit");

        bool released = false;
        for (unsigned w = 0; w < warps.size(); ++w) {
            if (warp_done[w] || !at_barrier[w]) continue;
            bool ready = true;
            for (unsigned other = 0; other < warps.size(); ++other) {
                if (warp_done[other]) continue;
                bool waiting = at_barrier[other] && barrier_id[other] == barrier_id[w];
                bool signaled = signaled_barrier[other] && signaled_id[other] == barrier_id[w];
                if (!waiting && !signaled) ready = false;
            }
            if (!ready) continue;
            released = true;
            unsigned popc = 0;
            bool red_and = true, red_or = false, saw_red = false;
            for (unsigned other = 0; other < warps.size(); ++other) {
                if (!at_barrier[other] || barrier_id[other] != barrier_id[w] || red_dest[other].empty()) continue;
                saw_red = true;
                popc += red_count[other];
                if (!red_count[other]) red_and = false;
                if (red_count[other]) red_or = true;
            }
            if (saw_red && warps[w].insts.back().opcode == "bar.red.and.pred") popc = red_and ? 1u : 0u;
            if (saw_red && warps[w].insts.back().opcode == "bar.red.or.pred") popc = red_or ? 1u : 0u;
            if (saw_red && warps[w].insts.back().opcode == "bar.red.xor.pred") {
                popc = 0;
                for (unsigned other = 0; other < warps.size(); ++other) {
                    if (!at_barrier[other] || barrier_id[other] != barrier_id[w] || red_dest[other].empty()) continue;
                    popc ^= red_count[other];
                }
            }
            for (unsigned other = 0; other < warps.size(); ++other) {
                if (warp_done[other]) continue;
                if (signaled_barrier[other] && signaled_id[other] == barrier_id[w]) signaled_barrier[other] = 0;
                if (!at_barrier[other] || barrier_id[other] != barrier_id[w]) continue;
                at_barrier[other] = 0;
                unsigned base = other * 32;
                unsigned lanes = std::min(32u, threads - base);
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    unsigned tid = base + lane;
                    if (state[tid].done) continue;
                    if (!red_dest[other].empty()) state[tid].reg[red_dest[other]] = popc;
                    tpc[tid] += 1;
                }
                if (sst_pending && barrier_id[w] == 16) {
                    auto base_address = operand(state[0], sst_base, 0, threads);
                    unsigned offset = 0;
                    for (unsigned tid = 0; tid < threads; ++tid) {
                        auto bits = static_cast<std::uint32_t>(load_bytes(
                            sstarr, static_cast<std::uint64_t>(tid) * 4, 4, false,
                            "PTX sst read from uninitialized slot"));
                        if (bits_float(bits) == 0.0f) continue;
                        store_bytes(memory, base_address + offset * 4, bits, 4);
                        store_bytes(memory, base_address + (threads + offset) * 4, tid, 4);
                        ++offset;
                    }
                    auto end = offset ? base_address + 4ull * (offset - 1) : base_address - 4;
                    auto fill = sst_fill[threads - 1];
                    while (offset < threads) {
                        store_bytes(memory, base_address + offset * 4, fill, 4);
                        ++offset;
                    }
                    for (unsigned tid = 0; tid < threads; ++tid)
                        if (!state[tid].done) state[tid].reg[sst_dest] = end;
                    sstarr.clear();
                    sst_pending = false;
                }
                red_dest[other].clear();
                red_count[other] = 0;
            }
        }
        if (released) continue;

        for (unsigned w = 0; w < warps.size(); ++w) {
            if (warp_done[w] || at_barrier[w]) continue;
            unsigned base = w * 32;
            unsigned lanes = std::min(32u, threads - base);
            std::size_t pc = program.size();
            for (unsigned lane = 0; lane < lanes; ++lane)
                if (!state[base + lane].done) pc = std::min(pc, tpc[base + lane]);
            if (pc == program.size()) {
                warp_done[w] = 1;
                continue;
            }
            if (pc >= program.size()) throw std::runtime_error("PTX kernel did not exit");
            std::vector<unsigned> active;
            for (unsigned lane = 0; lane < lanes; ++lane) {
                unsigned tid = base + lane;
                if (!state[tid].done && tpc[tid] == pc) active.push_back(tid);
            }
            if (active.empty()) {
                warp_done[w] = 1;
                continue;
            }
            for (unsigned tid : active) {
                ++state[tid].clock;
                ++state[tid].timer;
            }

            std::string instruction = program[pc];
            for (char& ch : instruction)
                if (ch == '$') ch = '%';
            ptx_increments.clear();
            ptx_space_width = instruction.find("bb128") != std::string::npos ? 16u :
                              (instruction.find("64") != std::string::npos) ? 8u : 4u;
            std::string memory_dest;
            std::string half_dest;
            std::string pair_pred;
            std::string pair_other;
            bool pair_negate = false;
            {
                std::istringstream scan(instruction);
                std::string token;
                std::vector<std::string> tokens;
                while (scan >> token) {
                    if (!token.empty() && token.back() == ',') token.pop_back();
                    if (!token.empty()) tokens.push_back(token);
                }
                std::size_t op_at = 0;
                if (!tokens.empty() && !tokens[0].empty() && tokens[0][0] == '@') op_at = 1;
                if (op_at < tokens.size()) {
                    std::string op = tokens[op_at];
                    auto rewrite_address = [&](std::string& item) {
                        if (!ptxplus_memory(item)) return '\0';
                        char space = ptxplus_space(item);
                        auto bracket = item.find('[');
                        item = item.substr(bracket);
                        return space;
                    };
                    if ((op.rfind("ld.", 0) == 0 || op.rfind("st.", 0) == 0) &&
                        op.find(".global.") == std::string::npos && op.find(".shared.") == std::string::npos &&
                        op.find(".local.") == std::string::npos && op.find(".const.") == std::string::npos) {
                        std::size_t addr_at = op.rfind("ld.", 0) == 0 ? op_at + 2 : op_at + 1;
                        if (addr_at < tokens.size()) {
                            std::string named = tokens[addr_at];
                            char space = rewrite_address(tokens[addr_at]);
                            if (space && symbol_address && named.find('[') != std::string::npos) {
                                std::string prefix = named.substr(0, named.find('['));
                                if (symbol_address->count(prefix)) {
                                    std::string inner = tokens[addr_at].substr(1, tokens[addr_at].size() - 2);
                                    tokens[addr_at] = "[" + prefix + "+" + inner + "]";
                                }
                            }
                            const char* name = space == 's' ? ".shared" : space == 'l' ? ".local" : space == 'g' ? ".global" : space == 'c' ? ".const" : nullptr;
                            if (name) {
                                auto dot = op.find('.');
                                op.insert(dot == std::string::npos ? op.size() : dot, name);
                                tokens[op_at] = op;
                            }
                        }
                    } else if (op_at + 1 < tokens.size() && ptxplus_memory(tokens[op_at + 1]) &&
                               op.rfind("st.", 0) != 0 && op.rfind("bra", 0) != 0) {
                        memory_dest = tokens[op_at + 1];
                        tokens[op_at + 1] = "%ptxdst";
                    }
                    if (op_at + 1 < tokens.size() && tokens[op_at + 1].size() > 3 &&
                        tokens[op_at + 1][0] == '%' && op.rfind("st.", 0) != 0 && op.rfind("bra", 0) != 0 &&
                        (tokens[op_at + 1].compare(tokens[op_at + 1].size() - 3, 3, ".lo") == 0 ||
                         tokens[op_at + 1].compare(tokens[op_at + 1].size() - 3, 3, ".hi") == 0)) {
                        half_dest = tokens[op_at + 1];
                        tokens[op_at + 1] = "%ptxhalf";
                    }
                    if (ptxplus_kernel && op_at + 1 < tokens.size()) {
                        auto slash = tokens[op_at + 1].find('\\');
                        auto bar = tokens[op_at + 1].find('|');
                        if (slash != std::string::npos) {
                            pair_pred = tokens[op_at + 1].substr(0, slash);
                            pair_other = tokens[op_at + 1].substr(slash + 1);
                            tokens[op_at + 1] = pair_other;
                        } else if (bar != std::string::npos &&
                                   tokens[op_at + 1].compare(0, 2, "%p") == 0 &&
                                   tokens[op_at + 1].compare(bar + 1, 2, "%p") == 0) {
                            pair_pred = tokens[op_at + 1].substr(0, bar);
                            pair_other = tokens[op_at + 1].substr(bar + 1);
                            pair_negate = true;
                            tokens[op_at + 1] = pair_pred;
                        }
                    }
                    instruction.clear();
                    for (std::size_t i = 0; i < tokens.size(); ++i) {
                        if (i) instruction.push_back(' ');
                        instruction += tokens[i];
                    }
                }
            }
            std::istringstream in(instruction);
            std::string opcode, a, b, c, pred, pred_flag, bool_op;
            bool pred_neg = false;
            in >> opcode;
            if (!opcode.empty() && opcode[0] == '@') {
                pred = opcode.substr(1);
                if (!pred.empty() && pred[0] == '!') {
                    pred_neg = true;
                    pred.erase(pred.begin());
                }
                for (const char* flag : {".cf", ".sf", ".zf", ".of", ".nsf"}) {
                    if (pred.size() > std::strlen(flag) &&
                        pred.compare(pred.size() - std::strlen(flag), std::strlen(flag), flag) == 0) {
                        pred_flag = flag;
                        pred.resize(pred.size() - std::strlen(flag));
                        break;
                    }
                }
                if (pred.empty() || pred[0] != '%') throw std::runtime_error("invalid PTX predicate");
                if (!(in >> opcode)) throw std::runtime_error("missing PTX opcode");
            }
            if (!opcode.empty() && opcode.back() == ',') opcode.pop_back();
            auto next = [&](std::string& out) {
                if (!(in >> out)) throw std::runtime_error("missing PTX operand");
                if (!out.empty() && out.back() == ',') out.pop_back();
            };
            auto split_brace = [&](std::string text, std::vector<std::string>& regs) {
                while (!text.empty() && (text.back() == ',' || text.back() == '}')) text.pop_back();
                if (!text.empty() && text.front() == '{') text.erase(text.begin());
                for (char& ch : text) if (ch == ',') ch = ' ';
                std::istringstream parts(text);
                std::string item;
                while (parts >> item) {
                    while (!item.empty() && item.back() == ',') item.pop_back();
                    if (!item.empty() && item != "{" && item != "}") regs.push_back(item);
                }
            };
            auto parse_list = [&](std::vector<std::string>& regs) {
                std::string token;
                if (!(in >> token)) throw std::runtime_error("missing PTX operand");
                if (token == "{") {
                    if (!(in >> token)) throw std::runtime_error("missing PTX operand");
                }
                split_brace(token, regs);
                while (token.find('}') == std::string::npos) {
                    if (!(in >> token)) throw std::runtime_error("missing PTX operand");
                    split_brace(token, regs);
                }
            };
            auto enabled = [&](unsigned tid) {
                if (pred.empty()) return true;
                auto bits = read_reg(state[tid], pred);
                bool value = bits != 0;
                if (ptxplus_kernel && pred_flag.empty()) value = (bits & 1u) == 0;
                if (pred_flag == ".cf") value = (bits & 4u) != 0;
                else if (pred_flag == ".sf") value = (bits & 2u) != 0;
                else if (pred_flag == ".zf") value = (bits & 1u) != 0;
                else if (pred_flag == ".of") value = (bits & 8u) != 0;
                else if (pred_flag == ".nsf") value = (bits & 2u) == 0;
                return pred_neg ? !value : value;
            };
            auto split_flag_dest = [&](std::string& dest) {
                auto bar = dest.find('|');
                if (bar == std::string::npos) return std::string();
                std::string flag = dest.substr(0, bar);
                dest = dest.substr(bar + 1);
                if (flag.empty() || flag[0] != '%' || dest.empty() || dest[0] != '%')
                    throw std::runtime_error("invalid PTX condition-code destination");
                return flag;
            };
            auto write_flags = [&](unsigned tid, const std::string& flag, std::uint32_t result,
                                   bool carry, bool overflow) {
                if (flag.empty()) return;
                std::uint32_t bits = 0;
                if (result == 0) bits |= 1u;
                if (result & 0x80000000u) bits |= 2u;
                if (carry) bits |= 4u;
                if (overflow) bits |= 8u;
                state[tid].reg[flag] = bits;
            };
            auto address_base = [&](const std::string& text) {
                std::string inner = address_reg(text);
                auto split = inner.find_first_of("+-");
                if (split != std::string::npos) inner.resize(split);
                return inner;
            };
            auto address_value = [&](unsigned tid, const std::string& text) {
                std::string inner = address_reg(text);
                std::int64_t offset = 0;
                auto inc_at = inner.find("+=");
                std::string inc_text;
                if (inc_at != std::string::npos) {
                    inc_text = inner.substr(inc_at + 2);
                    inner.resize(inc_at);
                }
                auto split = inner.find_first_of("+-");
                std::string rest;
                if (split != std::string::npos) {
                    rest = inner.substr(split + 1);
                    if (rest.empty() || rest[0] != '%') {
                        offset = static_cast<std::int64_t>(number(rest));
                        if (inner[split] == '-') offset = -offset;
                    }
                    inner.resize(split);
                }
                if (!inc_text.empty()) {
                    if (inner.empty() || inner[0] != '%') throw std::runtime_error("invalid PTXPlus postincrement");
                    std::uint64_t add = (!inc_text.empty() && inc_text[0] == '%') ? read_reg(state[tid], inc_text) : number(inc_text);
                    ptx_increments.push_back({tid, inner, add});
                }
                std::uint64_t base_address = 0;
                if (!inner.empty() && inner[0] == '%') base_address = read_reg(state[tid], inner);
                else if (symbol_address && symbol_address->count(inner)) base_address = symbol_address->at(inner);
                else base_address = number(inner);
                if (!rest.empty() && rest[0] == '%') {
                    auto other = read_reg(state[tid], rest);
                    return address_reg(text)[split] == '-' ? base_address - other : base_address + other;
                }
                return static_cast<std::uint64_t>(static_cast<std::int64_t>(base_address) + offset);
            };

            for (const char* qualifier : {".volatile", ".relaxed", ".acquire", ".release", ".mmio", ".weak"}) {
                auto at = opcode.find(qualifier);
                if (at != std::string::npos) opcode.erase(at, std::strlen(qualifier));
            }
            if (opcode.rfind("ld.", 0) == 0 || opcode.rfind("st.", 0) == 0 ||
                opcode.rfind("atom.", 0) == 0 || opcode.rfind("red.", 0) == 0 ||
                opcode.rfind("prefetch.", 0) == 0) {
                for (const char* scope : {".cta", ".gpu", ".sys"}) {
                    auto at = opcode.find(scope);
                    if (at != std::string::npos) opcode.erase(at, std::strlen(scope));
                }
            }
            ftz_active = false;
            auto ftz_at = opcode.find(".ftz");
            if (ftz_at != std::string::npos) {
                opcode.erase(ftz_at, 4);
                ftz_active = true;
            }
            sat_active = false;
            auto sat_at = opcode.find(".sat");
            if (sat_at != std::string::npos && opcode.find(".satfinite") == std::string::npos &&
                ((opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f32") == 0) ||
                 opcode.rfind("cvt.", 0) == 0)) {
                opcode.erase(sat_at, 4);
                sat_active = true;
            }
            if (opcode == "ret.uni") opcode = "ret";
            if (opcode.rfind("mma.load.", 0) == 0) opcode.replace(0, 3, "wmma");
            else if (opcode.rfind("mma.store.", 0) == 0) opcode.replace(0, 3, "wmma");
            else if (opcode.rfind("mma.mma.", 0) == 0) opcode.replace(0, 3, "wmma");
            if (opcode.rfind("wmma.sync.", 0) == 0) opcode.replace(0, 4, "wmma.mma");
            round_mode = FE_TONEAREST;
            nan_minmax = false;
            xorsign_minmax = false;
            abs_minmax = false;
            mip_level = false;
            mip_grad = false;
            if (opcode.rfind("tex.a.1d.", 0) == 0) opcode.replace(3, 5, ".a1d");
            else if (opcode.rfind("tex.a.2d.", 0) == 0) opcode.replace(3, 5, ".a2d");
            else if (opcode.rfind("tex.a.cube.", 0) == 0) opcode.replace(3, 7, ".acube");
            if (opcode.rfind("tld4.a.2d.", 0) == 0) opcode.replace(4, 5, ".a2d");
            if (opcode.rfind("lop3.and.", 0) == 0 || opcode.rfind("lop3.or.", 0) == 0 || opcode.rfind("lop3.xor.", 0) == 0) {
                auto cut = opcode.find('.', 5);
                if (cut != std::string::npos) opcode.erase(4, cut - 4);
            }
            if (opcode.rfind("tex.base.", 0) == 0) opcode.erase(3, 5);
            else if (opcode.rfind("tex.level.", 0) == 0) {
                opcode.erase(3, 6);
                mip_level = true;
            } else if (opcode.rfind("tex.grad.", 0) == 0) {
                opcode.erase(3, 5);
                mip_grad = true;
            }
            if (opcode.rfind("barrier.", 0) == 0) opcode.replace(0, 8, "bar.");
            if (opcode == "min.abs.f32" || opcode == "max.abs.f32" ||
                opcode == "min.abs.f16" || opcode == "max.abs.f16" ||
                opcode == "min.abs.bf16" || opcode == "max.abs.bf16") {
                abs_minmax = true;
                opcode.erase(opcode.find(".abs"), 4);
            }
            if (opcode == "min.NaN.f32" || opcode == "max.NaN.f32" ||
                opcode == "min.NaN.f64" || opcode == "max.NaN.f64" ||
                opcode == "min.NaN.f16" || opcode == "max.NaN.f16") {
                nan_minmax = true;
                opcode.erase(opcode.find(".NaN"), 4);
            }
            if (opcode == "min.xorsign.abs.f32" || opcode == "max.xorsign.abs.f32") {
                xorsign_minmax = true;
                opcode.erase(opcode.find(".xorsign.abs"), 12);
            }
            bool_op.clear();
            {
                const bool rounded =
                    opcode.rfind("add.", 0) == 0 || opcode.rfind("sub.", 0) == 0 ||
                    opcode.rfind("mul.", 0) == 0 || opcode.rfind("div.", 0) == 0 ||
                    opcode.rfind("mad.", 0) == 0 || opcode.rfind("fma.", 0) == 0 ||
                    opcode.rfind("sqrt.", 0) == 0 || opcode.rfind("rcp.", 0) == 0 ||
                    opcode.rfind("rsqrt.", 0) == 0;
                if (rounded && (opcode.find(".f32") != std::string::npos || opcode.find(".f64") != std::string::npos)) {
                    auto take_round = [&](const char* token, int mode) {
                        auto at = opcode.find(token);
                        if (at == std::string::npos) return false;
                        opcode.replace(at, std::strlen(token), ".");
                        round_mode = mode;
                        return true;
                    };
                    const bool stripped_round =
                        take_round(".rz.", FE_TOWARDZERO) || take_round(".rm.", FE_DOWNWARD) ||
                        take_round(".rp.", FE_UPWARD) || take_round(".rn.", FE_TONEAREST);
                    if (stripped_round && opcode.rfind("fma.", 0) == 0 && opcode.find(".rn.") == std::string::npos &&
                        (opcode.find(".f32") != std::string::npos || opcode.find(".f64") != std::string::npos))
                        opcode.insert(4, "rn.");
                    if (stripped_round && opcode == "sqrt.f32") opcode = "sqrt.rn.f32";
                    else if (stripped_round && opcode == "rcp.f32") opcode = "rcp.rn.f32";
                    else if (stripped_round && opcode == "rsqrt.f32") opcode = "rsqrt.approx.f32";
                    else if (stripped_round && opcode == "sqrt.f64") opcode = "sqrt.rn.f64";
                    else if (stripped_round && opcode == "rcp.f64") opcode = "rcp.rn.f64";
                    else if (stripped_round && opcode == "rsqrt.f64") opcode = "rsqrt.rn.f64";
                }
            }
            if (opcode.rfind("setp.", 0) == 0 || opcode.rfind("set.", 0) == 0) {
                for (const char* op : {".and.", ".or.", ".xor."}) {
                    auto at = opcode.find(op);
                    if (at != std::string::npos) {
                        bool_op = op;
                        opcode.replace(at, std::strlen(op), ".");
                        break;
                    }
                }
            }
            if (opcode == "add.rn.f32") opcode = "add.f32";
            else if (opcode == "sub.rn.f32") opcode = "sub.f32";
            else if (opcode == "mul.rn.f32") opcode = "mul.f32";
            else if (opcode == "mad.rn.f32") opcode = "mad.f32";
            auto half_at = opcode.find(".half");
            if (half_at != std::string::npos) opcode.erase(half_at, 5);
            if (opcode == "sin.f32") opcode = "sin.approx.f32";
            else if (opcode == "cos.f32") opcode = "cos.approx.f32";
            else if (opcode == "lg2.f32") opcode = "lg2.approx.f32";
            else if (opcode == "ex2.f32") opcode = "ex2.approx.f32";
            else if (opcode == "rcp.f32") opcode = "rcp.approx.f32";
            else if (opcode == "rsqrt.f32") opcode = "rsqrt.approx.f32";
            else if (opcode == "sqrt.f32") opcode = "sqrt.approx.f32";
            if (opcode == "sin.f64") opcode = "sin.approx.f64";
            else if (opcode == "cos.f64") opcode = "cos.approx.f64";
            else if (opcode == "lg2.f64") opcode = "lg2.approx.f64";
            else if (opcode == "ex2.f64") opcode = "ex2.approx.f64";
            if (opcode.rfind("cvt.", 0) == 0) {
                auto rewrite_integer_round = [&](const char* from, const char* to) {
                    auto at = opcode.find(from);
                    if (at == std::string::npos) return;
                    std::string dest = opcode.substr(at + std::strlen(from));
                    const bool integer_dest =
                        dest.rfind("s8.", 0) == 0 || dest.rfind("u8.", 0) == 0 ||
                        dest.rfind("s16.", 0) == 0 || dest.rfind("u16.", 0) == 0 ||
                        dest.rfind("s32.", 0) == 0 || dest.rfind("u32.", 0) == 0 ||
                        dest.rfind("s64.", 0) == 0 || dest.rfind("u64.", 0) == 0 ||
                        dest.rfind("b8.", 0) == 0 || dest.rfind("b16.", 0) == 0 ||
                        dest.rfind("b32.", 0) == 0 || dest.rfind("b64.", 0) == 0;
                    if (integer_dest) opcode.replace(at, std::strlen(from), to);
                };
                rewrite_integer_round(".rz.", ".rzi.");
                rewrite_integer_round(".rn.", ".rni.");
                if (opcode == "cvt.rn.f32.f64") opcode = "cvt.f32.f64";
                else if (opcode == "cvt.rn.f64.f32") opcode = "cvt.f64.f32";
            }
            if (opcode == "div.full.f32") opcode = "div.rn.f32";
            if (opcode == "add.rn.f64") opcode = "add.f64";
            else if (opcode == "sub.rn.f64") opcode = "sub.f64";
            else if (opcode == "mul.rn.f64") opcode = "mul.f64";
            else if (opcode == "mad.rn.f64") opcode = "mad.f64";
            else if (opcode == "mad.sat.s32") opcode = "mad.lo.sat.s32";
            if (opcode.rfind("setp.", 0) == 0 || opcode.rfind("set.", 0) == 0) {
                const bool equality = opcode.find(".eq.") != std::string::npos || opcode.find(".ne.") != std::string::npos;
                if (equality) {
                    for (const auto& bits : {std::pair<const char*, const char*>{".b64", ".u64"},
                                             {".b32", ".u32"}, {".b16", ".u16"}, {".b8", ".u8"}}) {
                        for (auto at = opcode.find(bits.first); at != std::string::npos; at = opcode.find(bits.first))
                            opcode.replace(at, 4, bits.second);
                    }
                }
                const bool unsigned_source =
                    opcode.size() >= 4 &&
                    (opcode.compare(opcode.size() - 3, 3, ".u8") == 0 ||
                     opcode.compare(opcode.size() - 4, 4, ".u16") == 0 ||
                     opcode.compare(opcode.size() - 4, 4, ".u32") == 0 ||
                     opcode.compare(opcode.size() - 4, 4, ".u64") == 0);
                if (unsigned_source) {
                    auto alias = [&](const char* from, const char* to) {
                        auto at = opcode.find(from);
                        if (at != std::string::npos) opcode.replace(at, std::strlen(from), to);
                    };
                    alias(".lo.", ".lt.");
                    alias(".ls.", ".le.");
                    alias(".hi.", ".gt.");
                    alias(".hs.", ".ge.");
                }
            }
            if (opcode.rfind("ld.async.", 0) == 0) opcode.erase(3, 6);
            else if (opcode.rfind("st.async.", 0) == 0) opcode.erase(3, 6);
            if (opcode.rfind("red.async.", 0) == 0) {
                opcode.erase(4, 6);
                for (const char* drop : {".relaxed", ".release", ".cluster", ".cta", ".gpu", ".sys",
                                         ".mbarrier::complete_tx::bytes"}) {
                    auto at = opcode.find(drop);
                    if (at != std::string::npos) opcode.erase(at, std::strlen(drop));
                }
                for (const char* space : {"shared::cluster", "shared::cta"}) {
                    auto at = opcode.find(space);
                    if (at != std::string::npos) opcode.replace(at, std::strlen(space), "shared");
                }
                std::string scope = ".shared";
                auto space = opcode.find(".shared");
                if (space == std::string::npos) {
                    space = opcode.find(".global");
                    if (space != std::string::npos) scope = ".global";
                }
                if (space != std::string::npos) opcode.erase(space, scope.size());
                opcode.insert(3, scope);
            }
            if (opcode.rfind("ld.", 0) == 0 || opcode.rfind("st.", 0) == 0) {
                for (const char* space : {"shared::cluster", "shared::cta"}) {
                    auto at = opcode.find(space);
                    if (at != std::string::npos) opcode.replace(at, std::strlen(space), "shared");
                }
                auto at = opcode.find(".mbarrier::complete_tx::bytes");
                if (at != std::string::npos) opcode.erase(at, std::strlen(".mbarrier::complete_tx::bytes"));
            }
            if (opcode.rfind("ldu.", 0) == 0) opcode.replace(0, 3, "ld");
            if (opcode.rfind("surst.", 0) == 0) opcode.replace(0, 5, "sust");
            if (opcode == "mad.lo.cc.u32") opcode = "mad.cc.lo.u32";
            else if (opcode == "mad.hi.cc.u32") opcode = "mad.cc.hi.u32";
            else if (opcode == "mad.lo.cc.s32") opcode = "mad.cc.lo.s32";
            else if (opcode == "mad.hi.cc.s32") opcode = "mad.cc.hi.s32";
            if (opcode == "add.bf16") opcode = "add.rn.bf16";
            else if (opcode == "sub.bf16") opcode = "sub.rn.bf16";
            else if (opcode == "mul.bf16") opcode = "mul.rn.bf16";
            if (opcode == "add.bf16x2") opcode = "add.rn.bf16x2";
            else if (opcode == "sub.bf16x2") opcode = "sub.rn.bf16x2";
            else if (opcode == "mul.bf16x2") opcode = "mul.rn.bf16x2";
            if (opcode == "add.cc.s32") opcode = "add.cc.u32";
            else if (opcode == "sub.cc.s32") opcode = "sub.cc.u32";
            else if (opcode == "addc.s32") opcode = "addc.u32";
            else if (opcode == "subc.s32") opcode = "subc.u32";
            else if (opcode == "addc.cc.s32") opcode = "addc.cc.u32";
            else if (opcode == "subc.cc.s32") opcode = "subc.cc.u32";
            if (opcode.rfind("bar.cta.", 0) == 0) opcode.replace(0, 8, "bar.");
            Instruction inst;
            inst.grouped = true;
            inst.pc = pc;
            inst.opcode = opcode;
            inst.kind = 'A';
            for (unsigned tid : active) inst.mask |= 1u << (tid - base);
            if (!pred.empty()) inst.src.push_back(reg_id(pred));

            const bool wide_type = opcode.find(".ff64") != std::string::npos ||
                                   opcode.find(".bb64") != std::string::npos ||
                                   opcode.find(".bb128") != std::string::npos;
            if (wide_type) {
                std::string wide = opcode;
                for (const char* round : {".rn", ".rz"}) {
                    auto at = wide.find(round);
                    if (at != std::string::npos) wide.erase(at, std::strlen(round));
                }
                const unsigned lanes_wide = wide.find(".bb128") != std::string::npos ? 4u : 2u;
                const bool fp_wide = wide.find(".ff64") != std::string::npos;
                auto take_wide = [&](std::vector<std::string>& regs) {
                    std::string token;
                    if (!(in >> token)) throw std::runtime_error("missing PTX operand");
                    if (!token.empty() && token.front() == '{') {
                        split_brace(token, regs);
                        while (token.find('}') == std::string::npos) {
                            if (!(in >> token)) throw std::runtime_error("missing PTX operand");
                            split_brace(token, regs);
                        }
                    } else if (!token.empty() && token[0] == '%') {
                        regs.push_back(token);
                        std::string cur = token;
                        for (unsigned i = 1; i < lanes_wide; ++i) {
                            cur = next_wide_reg(cur);
                            regs.push_back(cur);
                        }
                    } else {
                        throw std::runtime_error("expected PTXPlus wide register operand");
                    }
                    if (regs.size() != lanes_wide) throw std::runtime_error("invalid PTXPlus wide register operand");
                };
                auto read_wide = [&](const Thread& thread, const std::vector<std::string>& regs) {
                    std::uint64_t value = 0;
                    for (unsigned i = 0; i < regs.size() && i < 2; ++i)
                        value |= (read_reg(thread, regs[i]) & 0xffffffffu) << (32 * i);
                    return value;
                };
                auto write_wide = [&](Thread& thread, const std::vector<std::string>& regs, std::uint64_t value,
                                      const std::uint64_t* high) {
                    for (unsigned i = 0; i < regs.size(); ++i) {
                        std::uint64_t part = i < 2 ? value : (high ? *high : 0);
                        thread.reg[regs[i]] = static_cast<std::uint32_t>(part >> (32 * (i % 2)));
                    }
                };
                auto regs_from = [&](std::string text) {
                    std::vector<std::string> regs;
                    if (!text.empty() && text.front() == '{') {
                        if (text.back() == '}') text = text.substr(1, text.size() - 2);
                        else text.erase(text.begin());
                        for (char& ch : text) if (ch == ',') ch = ' ';
                        std::istringstream parts(text);
                        std::string item;
                        while (parts >> item) regs.push_back(item);
                    } else if (!text.empty() && text[0] == '%') {
                        regs.push_back(text);
                        std::string cur = text;
                        for (unsigned i = 1; i < lanes_wide; ++i) {
                            cur = next_wide_reg(cur);
                            regs.push_back(cur);
                        }
                    }
                    if (regs.size() != lanes_wide) throw std::runtime_error("invalid PTXPlus wide register operand");
                    return regs;
                };
                auto read_src = [&](const Thread& thread, unsigned tid, std::string text) {
                    if (!text.empty() && (text[0] == '{' || text[0] == '%'))
                        return read_wide(thread, regs_from(text));
                    if (ptxplus_memory(text)) return ptxplus_load(thread, text, tid);
                    if (fp_wide) return double_bits(double_operand(thread, text, tid, threads));
                    return number(text);
                };
                auto note_src = [&](const std::string& text) {
                    if (!text.empty() && text[0] == '%') inst.src.push_back(reg_id(text));
                };
                auto take_src = [&](std::string& out) {
                    if (!(in >> out)) throw std::runtime_error("missing PTX operand");
                    if (!out.empty() && out.front() == '{') {
                        while (out.find('}') == std::string::npos) {
                            std::string more;
                            if (!(in >> more)) throw std::runtime_error("missing PTX operand");
                            if (!out.empty() && out.back() != ',') out.push_back(',');
                            out += more;
                        }
                    }
                    if (!out.empty() && out.back() == ',') out.pop_back();
                };
                if (wide.rfind("ld.", 0) == 0 || wide.rfind("st.", 0) == 0) {
                    const bool load = wide.rfind("ld.", 0) == 0;
                    const bool local_space = wide.find(".local.") != std::string::npos;
                    const bool shared_space = wide.find(".shared.") != std::string::npos;
                    const bool const_space = wide.find(".const.") != std::string::npos;
                    if (!local_space && !shared_space && !const_space && wide.find(".global.") == std::string::npos)
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    std::vector<std::string> regs;
                    std::string address_text;
                    if (load) {
                        take_wide(regs);
                        next(address_text);
                    } else {
                        next(address_text);
                        take_wide(regs);
                    }
                    inst.kind = shared_space ? 'S' : const_space ? 'C' : 'M';
                    inst.width = lanes_wide * 4;
                    if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                        inst.src.push_back(reg_id(address_base(address_text)));
                    for (const auto& reg : regs) {
                        if (load) inst.dest.push_back(reg_id(reg));
                        else inst.src.push_back(reg_id(reg));
                    }
                    auto& space = local_space ? local : shared_space ? shared : const_space ? constant : memory;
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        auto address = address_value(tid, address_text);
                        auto key = local_space ? ((static_cast<std::uint64_t>(cta * threads + tid) << 32) | address) : address;
                        inst.addresses.push_back(key);
                        if (load) {
                            auto low = load_bytes(space, key, 8, false, "PTX load from uninitialized address");
                            std::uint64_t high = 0;
                            if (lanes_wide == 4)
                                high = load_bytes(space, key + 8, 8, false, "PTX load from uninitialized address");
                            write_wide(state[tid], regs, low, lanes_wide == 4 ? &high : nullptr);
                        } else {
                            auto low = read_wide(state[tid], regs);
                            store_bytes(space, key, low, 8);
                            if (lanes_wide == 4) {
                                std::uint64_t high = (read_reg(state[tid], regs[2]) & 0xffffffffu) |
                                                     ((read_reg(state[tid], regs[3]) & 0xffffffffu) << 32);
                                store_bytes(space, key + 8, high, 8);
                            }
                        }
                    }
                } else if (wide == "mov.ff64" || wide == "mov.bb64" || wide == "mov.bb128") {
                    std::vector<std::string> dest;
                    take_wide(dest);
                    std::string src;
                    take_src(src);
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        if (lanes_wide == 4) {
                            auto from = regs_from(src);
                            for (unsigned i = 0; i < 4; ++i)
                                state[tid].reg[dest[i]] = read_reg(state[tid], from[i]) & 0xffffffffu;
                        } else {
                            write_wide(state[tid], dest, read_src(state[tid], tid, src), nullptr);
                        }
                    }
                    for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                    note_src(src);
                } else if (wide == "cvt.ff64.f32" || wide == "cvt.f32.ff64") {
                    if (wide == "cvt.ff64.f32") {
                        std::vector<std::string> dest;
                        take_wide(dest);
                        std::string src;
                        next(src);
                        for (unsigned tid : active) {
                            if (!enabled(tid)) continue;
                            write_wide(state[tid], dest, double_bits(float_operand(state[tid], src, tid, threads)), nullptr);
                        }
                        for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                        note_src(src);
                    } else {
                        next(a);
                        std::string src;
                        take_src(src);
                        for (unsigned tid : active) {
                            if (!enabled(tid)) continue;
                            state[tid].reg[a] = float_bits(static_cast<float>(bits_double(read_src(state[tid], tid, src))));
                        }
                        inst.dest = {reg_id(a)};
                        note_src(src);
                    }
                } else if (wide == "neg.ff64" || wide == "abs.ff64") {
                    std::vector<std::string> dest;
                    take_wide(dest);
                    std::string src;
                    take_src(src);
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        double value = bits_double(read_src(state[tid], tid, src));
                        value = wide == "neg.ff64" ? -value : std::fabs(value);
                        write_wide(state[tid], dest, double_bits(value), nullptr);
                    }
                    for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                    note_src(src);
                } else if (wide == "add.ff64" || wide == "sub.ff64" || wide == "mul.ff64" || wide == "div.ff64" ||
                           wide == "min.ff64" || wide == "max.ff64" || wide == "mad.ff64" || wide == "fma.ff64" ||
                           wide == "add.bb64" || wide == "sub.bb64" || wide == "mul.lo.bb64" ||
                           wide == "and.bb64" || wide == "or.bb64" || wide == "xor.bb64" ||
                           wide == "shl.bb64" || wide == "shr.u64.bb64" || wide == "shr.bb64" ||
                           wide == "and.bb128" || wide == "or.bb128" || wide == "xor.bb128") {
                    std::vector<std::string> dest;
                    take_wide(dest);
                    std::string lhs_text, rhs_text, add_text;
                    take_src(lhs_text);
                    take_src(rhs_text);
                    if (wide == "mad.ff64" || wide == "fma.ff64") take_src(add_text);
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        if (lanes_wide == 4) {
                            auto load4 = [&](const std::string& text, std::uint64_t& low, std::uint64_t& high) {
                                auto regs = regs_from(text);
                                low = (read_reg(state[tid], regs[0]) & 0xffffffffu) |
                                      ((read_reg(state[tid], regs[1]) & 0xffffffffu) << 32);
                                high = (read_reg(state[tid], regs[2]) & 0xffffffffu) |
                                       ((read_reg(state[tid], regs[3]) & 0xffffffffu) << 32);
                            };
                            std::uint64_t left_low = 0, left_high = 0, right_low = 0, right_high = 0;
                            load4(lhs_text, left_low, left_high);
                            load4(rhs_text, right_low, right_high);
                            std::uint64_t out_low = wide == "and.bb128" ? left_low & right_low :
                                                    wide == "or.bb128" ? left_low | right_low : left_low ^ right_low;
                            std::uint64_t out_high = wide == "and.bb128" ? left_high & right_high :
                                                     wide == "or.bb128" ? left_high | right_high : left_high ^ right_high;
                            write_wide(state[tid], dest, out_low, &out_high);
                        } else if (fp_wide) {
                            double lhs = bits_double(read_src(state[tid], tid, lhs_text));
                            double rhs = bits_double(read_src(state[tid], tid, rhs_text));
                            double value = wide == "add.ff64" ? lhs + rhs :
                                           wide == "sub.ff64" ? lhs - rhs :
                                           wide == "mul.ff64" ? lhs * rhs :
                                           wide == "div.ff64" ? lhs / rhs :
                                           wide == "min.ff64" ? std::min(lhs, rhs) :
                                           wide == "max.ff64" ? std::max(lhs, rhs) :
                                           lhs * rhs + bits_double(read_src(state[tid], tid, add_text));
                            write_wide(state[tid], dest, double_bits(value), nullptr);
                        } else {
                            auto lhs = read_src(state[tid], tid, lhs_text);
                            auto rhs = read_src(state[tid], tid, rhs_text);
                            std::uint64_t value = wide == "add.bb64" ? lhs + rhs :
                                                  wide == "sub.bb64" ? lhs - rhs :
                                                  wide == "mul.lo.bb64" ? lhs * rhs :
                                                  wide == "and.bb64" ? lhs & rhs :
                                                  wide == "or.bb64" ? lhs | rhs :
                                                  wide == "xor.bb64" ? lhs ^ rhs :
                                                  wide == "shl.bb64" ? lhs << (rhs & 63u) :
                                                  lhs >> (rhs & 63u);
                            write_wide(state[tid], dest, value, nullptr);
                        }
                    }
                    for (const auto& reg : dest) inst.dest.push_back(reg_id(reg));
                    note_src(lhs_text);
                    note_src(rhs_text);
                    note_src(add_text);
                } else {
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                }
            } else {
            int ptx_dispatch = 0;
            if (ptx_dispatch == 0) {
            if (opcode == "nop") {
                inst.kind = 'A';
            } else if (opcode == "trap" || opcode == "brkpt") {
                throw std::runtime_error(opcode == "trap" ? "PTX trap" : "PTX breakpoint");
            } else if (opcode == "nanosleep.u32") {
                next(a);
                for (unsigned tid : active)
                    if (enabled(tid) && !a.empty() && a[0] == '%') inst.src.push_back(reg_id(a));
            } else if (opcode == "exit") {
                for (unsigned tid : active)
                    if (enabled(tid)) state[tid].done = true;
            } else if (opcode == "ret" || opcode == "retp") {
                for (unsigned tid : active) {
                    if (!enabled(tid)) {
                        tpc[tid] = pc + 1;
                        continue;
                    }
                    if (returns[tid].empty()) state[tid].done = true;
                    else {
                        if (frames[tid].size() > 1) {
                            auto callee = frames[tid].back();
                            frames[tid].pop_back();
                            if (!ret_dest[tid].empty()) {
                                std::string dest = ret_dest[tid].back();
                                ret_dest[tid].pop_back();
                                std::string ret_name;
                                auto func_at = callee.find("__funcname");
                                if (func_at != callee.end()) {
                                    auto sig = funcs.end();
                                    (void)sig;
                                }
                                std::uint64_t value = 0;
                                bool have = false;
                                for (const auto& item : callee) {
                                    if (item.first.rfind("__", 0) == 0) continue;
                                    value = item.second;
                                    have = true;
                                }
                                // The return parameter is stored under its declared name.
                                for (const auto& func : funcs) {
                                    if (!func.second.ret.empty() && callee.count(func.second.ret)) {
                                        value = callee[func.second.ret];
                                        have = true;
                                    }
                                }
                                if (have && !dest.empty()) {
                                    if (dest[0] == '%') state[tid].reg[dest] = value;
                                    else frames[tid].back()[dest] = value;
                                }
                            }
                        }
                        tpc[tid] = returns[tid].back();
                        returns[tid].pop_back();
                    }
                }
            } else if (opcode == "call" || opcode == "call.uni" || opcode == "callp" || opcode == "callp.uni") {
                next(a);
                if (!a.empty() && a.back() == ';') a.pop_back();
                std::string ret_name;
                if (!a.empty() && a.front() == '(') {
                    ret_name = a.substr(1);
                    if (!ret_name.empty() && ret_name.back() == ')') ret_name.pop_back();
                    next(a);
                }
                std::vector<std::string> actuals;
                std::string extra;
                if (in >> extra) {
                    if (!extra.empty() && extra.back() == ';') extra.pop_back();
                    if (!extra.empty() && extra.front() == '(') {
                        if (extra == "(") next(extra);
                        else extra.erase(extra.begin());
                        while (true) {
                            bool end = !extra.empty() && extra.back() == ')';
                            if (end) extra.pop_back();
                            if (!extra.empty()) actuals.push_back(extra);
                            if (end) break;
                            next(extra);
                        }
                    }
                }
                auto found = entries.find(a);
                if (found == entries.end()) throw std::runtime_error("unknown PTX function " + a);
                auto sig = funcs.find(a);
                for (unsigned tid : active) {
                    if (!enabled(tid)) {
                        tpc[tid] = pc + 1;
                        continue;
                    }
                    std::unordered_map<std::string, std::uint64_t> frame;
                    if (sig != funcs.end()) {
                        if (!actuals.empty() && actuals.size() != sig->second.args.size())
                            throw std::runtime_error("PTX call argument count mismatch");
                        for (std::size_t i = 0; i < actuals.size() && i < sig->second.args.size(); ++i) {
                            const auto& actual = actuals[i];
                            std::uint64_t value = 0;
                            if (!actual.empty() && actual[0] == '%') value = read_reg(state[tid], actual);
                            else if (frames[tid].back().count(actual)) value = frames[tid].back()[actual];
                            else value = number(actual);
                            frame[sig->second.args[i]] = value;
                        }
                    }
                    frames[tid].push_back(std::move(frame));
                    ret_dest[tid].push_back(ret_name);
                    returns[tid].push_back(pc + 1);
                    tpc[tid] = found->second;
                }
            } else if (opcode == "pmevent" || opcode.rfind("pmevent.", 0) == 0) {
                if (in >> a) {
                    if (!a.empty() && a.back() == ',') a.pop_back();
                }
            } else if (opcode == "sst" || opcode == "sst.u32" || opcode == "sst.s32" || opcode == "sst.f32" ||
                       opcode == "sst.b32") {
                next(a); next(b); next(c);
                std::string value_text;
                next(value_text);
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    unsigned tid = base + lane;
                    if (!state[tid].done && tpc[tid] != pc)
                        throw std::runtime_error("divergent PTX sst");
                }
                sst_dest = a;
                sst_base = b;
                sst_pending = true;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    sst_fill[tid] = static_cast<std::uint32_t>(operand(state[tid], a, tid, threads));
                    auto index = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                    auto value = static_cast<std::uint32_t>(operand(state[tid], value_text, tid, threads));
                    store_bytes(sstarr, static_cast<std::uint64_t>(index) * 4, value, 4);
                }
                inst.kind = 'B';
                inst.barrier = 16;
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!value_text.empty() && value_text[0] == '%') inst.src.push_back(reg_id(value_text));
                warps[w].insts.push_back(std::move(inst));
                at_barrier[w] = 1;
                barrier_id[w] = 16;
                continue;
            } else if (opcode == "ssy") {
                if (in >> a) {
                    if (!a.empty() && a.back() == ',') a.pop_back();
                    if (!labels.count(a)) throw std::runtime_error("unknown PTX label " + a);
                }
            } else if (opcode == "breakaddr") {
                next(a);
                auto found = labels.find(a);
                if (found == labels.end()) throw std::runtime_error("unknown PTX label " + a);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    breaks[tid].push_back(found->second);
                }
            } else if (opcode == "break") {
                for (unsigned tid : active) {
                    if (!enabled(tid)) {
                        tpc[tid] = pc + 1;
                        continue;
                    }
                    if (breaks[tid].empty()) throw std::runtime_error("PTX break with an empty break stack");
                    tpc[tid] = breaks[tid].back();
                    breaks[tid].pop_back();
                }
            } else if (opcode == "bra" || opcode == "bra.uni") {
                next(a);
                auto found = labels.find(a);
                if (found == labels.end()) throw std::runtime_error("unknown PTX label " + a);
                for (unsigned tid : active)
                    tpc[tid] = enabled(tid) ? found->second : pc + 1;
            } else if (opcode == "brx.idx" || opcode == "brx.idx.uni") {
                next(a);
                next(b);
                auto table = branch_targets.find(b);
                if (table == branch_targets.end()) throw std::runtime_error("unknown PTX branch targets " + b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) {
                        tpc[tid] = pc + 1;
                        continue;
                    }
                    auto index = static_cast<std::uint32_t>(operand(state[tid], a, tid, threads));
                    if (index >= table->second.size()) throw std::runtime_error("PTX branch index out of range");
                    auto found = labels.find(table->second[index]);
                    if (found == labels.end()) throw std::runtime_error("unknown PTX label " + table->second[index]);
                    tpc[tid] = found->second;
                }
                if (!a.empty() && a[0] == '%') inst.src.push_back(reg_id(a));
            } else if (opcode == "mov.u32" || opcode == "mov.s32" || opcode == "mov.u64" || opcode == "mov.b64" ||
                       opcode == "mov.s64" || opcode == "mov.f32") {
                std::vector<std::string> pack_dest, pack_src;
                bool unpack = false, pack = false;
                next(a);
                if (opcode == "mov.b64" && !a.empty() && a.front() == '{') {
                    unpack = true;
                    a.push_back(' ');
                    std::string joined = a;
                    while (joined.find('}') == std::string::npos) {
                        std::string more;
                        next(more);
                        joined += " " + more;
                    }
                    for (char& ch : joined) if (ch == '{' || ch == '}' || ch == ',') ch = ' ';
                    std::istringstream parts(joined);
                    std::string item;
                    while (parts >> item) pack_dest.push_back(item);
                    next(b);
                } else {
                    next(b);
                    if (opcode == "mov.b64" && !b.empty() && b.front() == '{') {
                        pack = true;
                        std::string joined = b;
                        while (joined.find('}') == std::string::npos) {
                            std::string more;
                            next(more);
                            joined += " " + more;
                        }
                        for (char& ch : joined) if (ch == '{' || ch == '}' || ch == ',') ch = ' ';
                        std::istringstream parts(joined);
                        std::string item;
                        while (parts >> item) pack_src.push_back(item);
                    }
                }
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (unpack) {
                        auto bits = operand(state[tid], b, tid, threads);
                        if (pack_dest.size() < 2) throw std::runtime_error("invalid PTX mov operand");
                        if (pack_dest[0] != "_") state[tid].reg[pack_dest[0]] = bits & 0xffffffffu;
                        if (pack_dest[1] != "_") state[tid].reg[pack_dest[1]] = bits >> 32;
                    } else if (pack) {
                        if (pack_src.size() < 2) throw std::runtime_error("invalid PTX mov operand");
                        auto low = operand(state[tid], pack_src[0], tid, threads) & 0xffffffffu;
                        auto high = operand(state[tid], pack_src[1], tid, threads) & 0xffffffffu;
                        state[tid].reg[a] = low | (high << 32);
                    } else {
                        state[tid].reg[a] = opcode == "mov.f32" ? float_bits(float_operand(state[tid], b, tid, threads))
                                                                : operand(state[tid], b, tid, threads);
                    }
                }
                if (unpack) {
                    for (const auto& dest : pack_dest) if (dest != "_") inst.dest.push_back(reg_id(dest));
                } else {
                    inst.dest = {reg_id(a)};
                }
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
                for (const auto& src : pack_src) if (!src.empty() && src[0] == '%') inst.src.push_back(reg_id(src));
            } else if (opcode == "cvt.f32.u32" || opcode == "cvt.rn.f32.u32" ||
                       opcode == "cvt.f32.s32" || opcode == "cvt.rn.f32.s32" ||
                       opcode == "cvt.f32.f32" || opcode == "cvt.rn.f32.f32" ||
                       opcode == "cvt.rz.f32.f32" || opcode == "cvt.rm.f32.f32" || opcode == "cvt.rp.f32.f32" ||
                       opcode == "cvt.rzi.f32.f32" || opcode == "cvt.rmi.f32.f32" || opcode == "cvt.rpi.f32.f32" ||
                       opcode == "cvt.rni.f32.f32" ||
                       opcode == "cvt.u32.f32" || opcode == "cvt.rzi.u32.f32" || opcode == "cvt.rni.u32.f32" ||
                       opcode == "cvt.rmi.u32.f32" || opcode == "cvt.rpi.u32.f32" ||
                       opcode == "cvt.s32.f32" || opcode == "cvt.rzi.s32.f32" || opcode == "cvt.rni.s32.f32" ||
                       opcode == "cvt.rmi.s32.f32" || opcode == "cvt.rpi.s32.f32") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode == "cvt.rni.u32.f32")
                        state[tid].reg[a] = trunc_to_u32(nearest_even(float_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rmi.u32.f32")
                        state[tid].reg[a] = trunc_to_u32(std::floor(float_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rpi.u32.f32")
                        state[tid].reg[a] = trunc_to_u32(std::ceil(float_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.u32.f32" || opcode == "cvt.rzi.u32.f32")
                        state[tid].reg[a] = sat_active ? trunc_to_u32(float_operand(state[tid], b, tid, threads))
                                                       : static_cast<std::uint32_t>(float_operand(state[tid], b, tid, threads));
                    else if (opcode == "cvt.rni.s32.f32")
                        state[tid].reg[a] = static_cast<std::uint32_t>(trunc_to_s32(nearest_even(float_operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rmi.s32.f32")
                        state[tid].reg[a] = static_cast<std::uint32_t>(trunc_to_s32(std::floor(float_operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rpi.s32.f32")
                        state[tid].reg[a] = static_cast<std::uint32_t>(trunc_to_s32(std::ceil(float_operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.s32.f32" || opcode == "cvt.rzi.s32.f32")
                        state[tid].reg[a] = sat_active ? static_cast<std::uint32_t>(trunc_to_s32(float_operand(state[tid], b, tid, threads)))
                                                       : static_cast<std::uint32_t>(static_cast<std::int32_t>(float_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rz.f32.f32" || opcode == "cvt.rm.f32.f32" || opcode == "cvt.rp.f32.f32" ||
                             opcode == "cvt.rzi.f32.f32" || opcode == "cvt.rmi.f32.f32" || opcode == "cvt.rpi.f32.f32" ||
                             opcode == "cvt.rni.f32.f32") {
                        float value = float_operand(state[tid], b, tid, threads);
                        if (opcode == "cvt.rz.f32.f32" || opcode == "cvt.rzi.f32.f32") value = std::trunc(value);
                        else if (opcode == "cvt.rm.f32.f32" || opcode == "cvt.rmi.f32.f32") value = std::floor(value);
                        else if (opcode == "cvt.rp.f32.f32" || opcode == "cvt.rpi.f32.f32") value = std::ceil(value);
                        else value = static_cast<float>(nearest_even(value));
                        state[tid].reg[a] = float_bits(sat_active ? saturate_f32(value) : value);
                    } else if (opcode == "cvt.f32.f32" || opcode == "cvt.rn.f32.f32") {
                        float value = float_operand(state[tid], b, tid, threads);
                        state[tid].reg[a] = float_bits(sat_active ? saturate_f32(value) : value);
                    } else if (opcode == "cvt.f32.s32" || opcode == "cvt.rn.f32.s32") {
                        float value = static_cast<float>(static_cast<std::int32_t>(operand(state[tid], b, tid, threads)));
                        state[tid].reg[a] = float_bits(sat_active ? saturate_f32(value) : value);
                    } else {
                        float value = static_cast<float>(operand(state[tid], b, tid, threads));
                        state[tid].reg[a] = float_bits(sat_active ? saturate_f32(value) : value);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "cvt.u64.u32" || opcode == "cvt.s64.s32" ||
                       opcode == "cvt.u32.u64" || opcode == "cvt.s32.s64" ||
                       opcode == "cvt.s32.u32" || opcode == "cvt.u32.s32" ||
                       opcode == "cvt.u32.u32" || opcode == "cvt.s32.s32" || opcode == "cvt.b32.b32" ||
                       opcode == "cvt.s64.u32" || opcode == "cvt.u64.s32" ||
                       opcode == "cvt.s64.u64" || opcode == "cvt.u64.s64") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto value = operand(state[tid], b, tid, threads);
                    if (opcode == "cvt.s64.s32" || opcode == "cvt.u64.s32")
                        state[tid].reg[a] = static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(value)));
                    else if (opcode == "cvt.u32.u64" || opcode == "cvt.s32.s64" ||
                             opcode == "cvt.s32.u32" || opcode == "cvt.u32.s32" ||
                             opcode == "cvt.u32.u32" || opcode == "cvt.s32.s32" || opcode == "cvt.b32.b32") {
                        if (sat_active && opcode == "cvt.u32.s32" && static_cast<std::int32_t>(value) < 0)
                            state[tid].reg[a] = 0;
                        else if (sat_active && opcode == "cvt.s32.u32" && value > 0x7fffffffu)
                            state[tid].reg[a] = 0x7fffffffu;
                        else
                            state[tid].reg[a] = static_cast<std::uint32_t>(value);
                    }
                    else if (opcode == "cvt.s64.u64" || opcode == "cvt.u64.s64")
                        state[tid].reg[a] = value;
                    else
                        state[tid].reg[a] = static_cast<std::uint32_t>(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode.rfind("cvta.", 0) == 0 &&
                       (opcode.size() >= 4 && (opcode.compare(opcode.size() - 4, 4, ".u64") == 0 ||
                                               opcode.compare(opcode.size() - 4, 4, ".u32") == 0)) &&
                       (opcode.find(".global.") != std::string::npos || opcode.find(".shared.") != std::string::npos ||
                        opcode.find(".local.") != std::string::npos || opcode.find(".const.") != std::string::npos ||
                        opcode.find(".param.") != std::string::npos)) {
                next(a); next(b);
                const bool narrow = opcode.compare(opcode.size() - 4, 4, ".u32") == 0;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto value = operand(state[tid], b, tid, threads);
                    state[tid].reg[a] = narrow ? static_cast<std::uint32_t>(value) : value;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "mov.pred") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    bool value = false;
                    bool negate = !b.empty() && b[0] == '!';
                    std::string name = negate ? b.substr(1) : b;
                    if (!name.empty() && name[0] == '%') {
                        value = read_reg(state[tid], name) != 0;
                        if (negate) value = !value;
                    } else {
                        value = number(name) != 0;
                    }
                    state[tid].reg[a] = value ? 1 : 0;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && (b[0] == '%' || b[0] == '!')) {
                    std::string name = b[0] == '!' ? b.substr(1) : b;
                    if (!name.empty() && name[0] == '%') inst.src.push_back(reg_id(name));
                }
            } else if (opcode == "cnot.b16" || opcode == "cnot.b32" || opcode == "cnot.b64") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto value = operand(state[tid], b, tid, threads);
                    if (opcode == "cnot.b16") value = static_cast<std::uint16_t>(value);
                    else if (opcode == "cnot.b32") value = static_cast<std::uint32_t>(value);
                    state[tid].reg[a] = value == 0 ? 1 : 0;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode.rfind("st.param.", 0) == 0) {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    frames[tid].back()[param_name(a)] = operand(state[tid], b, tid, threads);
                }
            } else if (opcode.rfind("ld.param.", 0) == 0) {
                const unsigned lanes_in_param = opcode.find(".v4.") != std::string::npos ? 4u :
                                                opcode.find(".v2.") != std::string::npos ? 2u : 1u;
                const unsigned param_width = opcode.find(".u64") != std::string::npos || opcode.find(".s64") != std::string::npos ||
                                             opcode.find(".b64") != std::string::npos || opcode.find(".f64") != std::string::npos ? 8u : 4u;
                std::vector<std::string> dests;
                if (lanes_in_param > 1) parse_list(dests);
                else {
                    next(a);
                    dests.push_back(a);
                }
                next(b);
                std::string pname = param_name(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    std::uint64_t packed = 0;
                    auto local = frames[tid].back().find(pname);
                    if (local != frames[tid].back().end() && pname != "__funcname") packed = local->second;
                    else {
                        auto found = params.find(pname);
                        if (found == params.end()) throw std::runtime_error("undefined PTX parameter " + pname);
                        packed = found->second;
                    }
                    std::uint64_t high = 0;
                    auto found_hi = params_hi.find(pname);
                    if (found_hi != params_hi.end()) high = found_hi->second;
                    for (unsigned lane = 0; lane < lanes_in_param; ++lane) {
                        std::uint64_t piece = 0;
                        if (param_width == 8) piece = lane == 0 ? packed : high;
                        else {
                            std::uint64_t word = lane < 2 ? packed : high;
                            piece = (word >> ((lane % 2u) * 32u)) & 0xffffffffu;
                        }
                        state[tid].reg[dests[lane]] = piece;
                    }
                    if (lanes_in_param == 1) state[tid].reg[dests[0]] = packed;
                }
                for (const auto& dest : dests) inst.dest.push_back(reg_id(dest));
            } else if (opcode.rfind("set.", 0) == 0 &&
                       (opcode.find(".u32.") != std::string::npos || opcode.find(".s32.") != std::string::npos) &&
                       (opcode.find(".eq.") != std::string::npos || opcode.find(".ne.") != std::string::npos ||
                        opcode.find(".lt.") != std::string::npos || opcode.find(".le.") != std::string::npos ||
                        opcode.find(".gt.") != std::string::npos || opcode.find(".ge.") != std::string::npos ||
                        opcode.find(".equ.") != std::string::npos || opcode.find(".neu.") != std::string::npos ||
                        opcode.find(".ltu.") != std::string::npos || opcode.find(".leu.") != std::string::npos ||
                        opcode.find(".gtu.") != std::string::npos || opcode.find(".geu.") != std::string::npos) &&
                       (opcode.size() >= 4 && (opcode.compare(opcode.size() - 4, 4, ".u32") == 0 ||
                                               opcode.compare(opcode.size() - 4, 4, ".s32") == 0 ||
                                               opcode.compare(opcode.size() - 4, 4, ".u64") == 0 ||
                                               opcode.compare(opcode.size() - 4, 4, ".s64") == 0 ||
                                               opcode.compare(opcode.size() - 4, 4, ".f32") == 0 ||
                                               opcode.compare(opcode.size() - 4, 4, ".f64") == 0 ||
                                               opcode.compare(opcode.size() - 4, 4, ".f16") == 0 ||
                                               opcode.compare(opcode.size() - 5, 5, ".bf16") == 0))) {
                next(a); next(b); next(c);
                std::string bool_src;
                if (!bool_op.empty()) next(bool_src);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    bool value = false;
                    if (opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f32") == 0) {
                        auto lhs = float_operand(state[tid], b, tid, threads);
                        auto rhs = float_operand(state[tid], c, tid, threads);
                        if (opcode.find(".equ.") != std::string::npos || opcode.find(".neu.") != std::string::npos ||
                            opcode.find(".ltu.") != std::string::npos || opcode.find(".leu.") != std::string::npos ||
                            opcode.find(".gtu.") != std::string::npos || opcode.find(".geu.") != std::string::npos)
                            value = unordered_compare(opcode, lhs, rhs);
                        else value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f64") == 0) {
                        auto lhs = double_operand(state[tid], b, tid, threads);
                        auto rhs = double_operand(state[tid], c, tid, threads);
                        if (opcode.find(".equ.") != std::string::npos || opcode.find(".neu.") != std::string::npos ||
                            opcode.find(".ltu.") != std::string::npos || opcode.find(".leu.") != std::string::npos ||
                            opcode.find(".gtu.") != std::string::npos || opcode.find(".geu.") != std::string::npos)
                            value = unordered_compare(opcode, lhs, rhs);
                        else value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.size() >= 5 && opcode.compare(opcode.size() - 5, 5, ".bf16") == 0) {
                        auto lhs = bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads)));
                        auto rhs = bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], c, tid, threads)));
                        if (opcode.find(".equ.") != std::string::npos || opcode.find(".neu.") != std::string::npos ||
                            opcode.find(".ltu.") != std::string::npos || opcode.find(".leu.") != std::string::npos ||
                            opcode.find(".gtu.") != std::string::npos || opcode.find(".geu.") != std::string::npos)
                            value = unordered_compare(opcode, lhs, rhs);
                        else value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f16") == 0) {
                        auto lhs = half_operand(state[tid], b, tid, threads);
                        auto rhs = half_operand(state[tid], c, tid, threads);
                        if (opcode.find(".equ.") != std::string::npos || opcode.find(".neu.") != std::string::npos ||
                            opcode.find(".ltu.") != std::string::npos || opcode.find(".leu.") != std::string::npos ||
                            opcode.find(".gtu.") != std::string::npos || opcode.find(".geu.") != std::string::npos)
                            value = unordered_compare(opcode, lhs, rhs);
                        else value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".s32") == 0) {
                        auto lhs = static_cast<std::int32_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::int32_t>(operand(state[tid], c, tid, threads));
                        value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".s64") == 0) {
                        auto lhs = static_cast<std::int64_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::int64_t>(operand(state[tid], c, tid, threads));
                        value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else {
                        auto lhs = operand(state[tid], b, tid, threads);
                        auto rhs = operand(state[tid], c, tid, threads);
                        if (opcode.compare(opcode.size() - 4, 4, ".u32") == 0) {
                            lhs = static_cast<std::uint32_t>(lhs);
                            rhs = static_cast<std::uint32_t>(rhs);
                        }
                        value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    }
                    if (!bool_op.empty()) {
                        bool negate = !bool_src.empty() && bool_src[0] == '!';
                        std::string pred_name = negate ? bool_src.substr(1) : bool_src;
                        bool other = read_reg(state[tid], pred_name) != 0;
                        if (negate) other = !other;
                        if (bool_op == ".and.") value = value && other;
                        else if (bool_op == ".or.") value = value || other;
                        else value = value != other;
                    }
                    state[tid].reg[a] = value ? 0xffffffffu : 0u;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "lop3.b32") {
                next(a); next(b); next(c);
                std::string third, lut_text;
                next(third); next(lut_text);
                auto lut = static_cast<unsigned>(number(lut_text));
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    auto mid = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                    auto rhs = static_cast<std::uint32_t>(operand(state[tid], third, tid, threads));
                    std::uint32_t result = 0;
                    for (int bit = 0; bit < 32; ++bit) {
                        unsigned index = ((lhs >> bit) & 1u) | (((mid >> bit) & 1u) << 1) | (((rhs >> bit) & 1u) << 2);
                        if (lut & (1u << index)) result |= 1u << bit;
                    }
                    state[tid].reg[a] = result;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!third.empty() && third[0] == '%') inst.src.push_back(reg_id(third));
            } else if (opcode == "dp4a.u32.u32" || opcode == "dp4a.s32.s32" ||
                       opcode == "dp4a.u32.s32" || opcode == "dp4a.s32.u32" ||
                       opcode == "dp4a.sat.u32.u32" || opcode == "dp4a.sat.s32.s32" ||
                       opcode == "dp4a.sat.u32.s32" || opcode == "dp4a.sat.s32.u32") {
                const bool sat = opcode.find(".sat.") != std::string::npos;
                next(a); next(b); next(c);
                std::string addend;
                next(addend);
                const bool signed_a = opcode.find(".s32.") != std::string::npos;
                const bool signed_b = opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".s32") == 0;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    auto rhs = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                    std::int64_t sum = static_cast<std::int32_t>(operand(state[tid], addend, tid, threads));
                    for (int byte = 0; byte < 4; ++byte) {
                        int left = static_cast<int>((lhs >> (8 * byte)) & 0xffu);
                        int right = static_cast<int>((rhs >> (8 * byte)) & 0xffu);
                        if (signed_a && left >= 128) left -= 256;
                        if (signed_b && right >= 128) right -= 256;
                        sum += left * right;
                    }
                    const bool signed_result = opcode.rfind(".s32") == opcode.size() - 4;
                    if (sat) {
                        if (signed_result) {
                            if (sum > std::numeric_limits<std::int32_t>::max()) sum = std::numeric_limits<std::int32_t>::max();
                            if (sum < std::numeric_limits<std::int32_t>::min()) sum = std::numeric_limits<std::int32_t>::min();
                        } else {
                            if (sum < 0) sum = 0;
                            if (sum > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()))
                                sum = std::numeric_limits<std::uint32_t>::max();
                        }
                    }
                    state[tid].reg[a] = static_cast<std::uint32_t>(sum);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "dp2a.lo.u32.u32" || opcode == "dp2a.hi.u32.u32" ||
                       opcode == "dp2a.lo.s32.s32" || opcode == "dp2a.hi.s32.s32" ||
                       opcode == "dp2a.lo.u32.s32" || opcode == "dp2a.hi.u32.s32" ||
                       opcode == "dp2a.lo.s32.u32" || opcode == "dp2a.hi.s32.u32") {
                next(a); next(b); next(c);
                std::string addend;
                next(addend);
                const bool high = opcode.find(".hi.") != std::string::npos;
                const bool signed_a = opcode.find(".s32.") != std::string::npos;
                const bool signed_b = opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".s32") == 0;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    auto rhs = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                    std::int32_t sum = static_cast<std::int32_t>(operand(state[tid], addend, tid, threads));
                    for (int half = 0; half < 2; ++half) {
                        int left = static_cast<int>((lhs >> (16 * half)) & 0xffffu);
                        int right = static_cast<int>((rhs >> (8 * (half + (high ? 2 : 0)))) & 0xffu);
                        if (signed_a && left >= 32768) left -= 65536;
                        if (signed_b && right >= 128) right -= 256;
                        sum += left * right;
                    }
                    state[tid].reg[a] = static_cast<std::uint32_t>(sum);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "istypep.texref" || opcode == "istypep.samplerref" || opcode == "istypep.surfref" ||
                       opcode == "istypep.tex" || opcode == "istypep.sampler" || opcode == "istypep.surf") {
                next(a); next(b);
                const std::string want = (opcode == "istypep.texref" || opcode == "istypep.tex") ? ".texref" :
                                         (opcode == "istypep.samplerref" || opcode == "istypep.sampler") ? ".samplerref" : ".surfref";
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto address = operand(state[tid], b, tid, threads);
                    auto found = opaque.find(address);
                    state[tid].reg[a] = found != opaque.end() && found->second == want ? 1 : 0;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "isspacep.global" || opcode == "isspacep.shared" ||
                       opcode == "isspacep.local" || opcode == "isspacep.const") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto address = operand(state[tid], b, tid, threads);
                    bool inside = opcode == "isspacep.shared" ? address < shared_next :
                                  opcode == "isspacep.const" ? address < const_next :
                                  opcode == "isspacep.local" ? address < local_next :
                                  address >= shared_next && address >= const_next && address >= local_next;
                    state[tid].reg[a] = inside ? 1 : 0;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "bar.warp.sync" || opcode == "bar.warp") {
                std::string mask_text;
                if (in >> mask_text) {
                    if (!mask_text.empty() && mask_text.back() == ',') mask_text.pop_back();
                    if (!mask_text.empty() && mask_text[0] == '%') inst.src.push_back(reg_id(mask_text));
                }
                inst.kind = 'A';
            } else if (opcode == "activemask.b32") {
                next(a);
                std::uint32_t mask = 0;
                for (unsigned tid : active) mask |= 1u << (tid - base);
                for (unsigned tid : active) state[tid].reg[a] = mask;
                inst.dest = {reg_id(a)};
            } else if (opcode == "sad.u32" || opcode == "sad.s32" || opcode == "sad.u64" || opcode == "sad.s64") {
                next(a); next(b); next(c);
                std::string addend;
                next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto add = operand(state[tid], addend, tid, threads);
                    if (opcode == "sad.s32") {
                        auto lhs = static_cast<std::int32_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::int32_t>(operand(state[tid], c, tid, threads));
                        auto diff = lhs > rhs ? lhs - rhs : rhs - lhs;
                        state[tid].reg[a] = static_cast<std::uint32_t>(diff) + static_cast<std::uint32_t>(add);
                    } else if (opcode == "sad.s64") {
                        auto lhs = static_cast<std::int64_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::int64_t>(operand(state[tid], c, tid, threads));
                        auto unsigned_lhs = static_cast<std::uint64_t>(lhs);
                        auto unsigned_rhs = static_cast<std::uint64_t>(rhs);
                        auto diff = lhs > rhs ? unsigned_lhs - unsigned_rhs : unsigned_rhs - unsigned_lhs;
                        state[tid].reg[a] = diff + add;
                    } else if (opcode == "sad.u64") {
                        auto lhs = operand(state[tid], b, tid, threads);
                        auto rhs = operand(state[tid], c, tid, threads);
                        auto diff = lhs > rhs ? lhs - rhs : rhs - lhs;
                        state[tid].reg[a] = diff + add;
                    } else {
                        auto lhs = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                        auto diff = lhs > rhs ? lhs - rhs : rhs - lhs;
                        state[tid].reg[a] = diff + static_cast<std::uint32_t>(add);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "setp.nan.f32" || opcode == "setp.num.f32" ||
                       opcode == "setp.nan.f64" || opcode == "setp.num.f64" ||
                       opcode == "setp.nan.f16" || opcode == "setp.num.f16" ||
                       opcode == "setp.nan.bf16" || opcode == "setp.num.bf16") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    bool nan = false;
                    if (opcode.find(".f64") != std::string::npos)
                        nan = std::isnan(double_operand(state[tid], b, tid, threads));
                    else if (opcode.find(".bf16") != std::string::npos)
                        nan = std::isnan(bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode.find(".f16") != std::string::npos)
                        nan = std::isnan(half_operand(state[tid], b, tid, threads));
                    else
                        nan = std::isnan(float_operand(state[tid], b, tid, threads));
                    state[tid].reg[a] = (opcode.find(".nan.") != std::string::npos ? nan : !nan) ? 1 : 0;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "setp.ge.u32" || opcode == "setp.gt.u32" || opcode == "setp.lt.u32" ||
                       opcode == "setp.le.u32" || opcode == "setp.eq.u32" || opcode == "setp.ne.u32" ||
                       opcode == "setp.ge.s32" || opcode == "setp.gt.s32" || opcode == "setp.lt.s32" ||
                       opcode == "setp.le.s32" || opcode == "setp.eq.s32" || opcode == "setp.ne.s32" ||
                       opcode == "setp.ge.u64" || opcode == "setp.gt.u64" || opcode == "setp.lt.u64" ||
                       opcode == "setp.le.u64" || opcode == "setp.eq.u64" || opcode == "setp.ne.u64" ||
                       opcode == "setp.ge.s64" || opcode == "setp.gt.s64" || opcode == "setp.lt.s64" ||
                       opcode == "setp.le.s64" || opcode == "setp.eq.s64" || opcode == "setp.ne.s64" ||
                       opcode == "setp.ge.f32" || opcode == "setp.gt.f32" || opcode == "setp.lt.f32" ||
                       opcode == "setp.le.f32" || opcode == "setp.eq.f32" || opcode == "setp.ne.f32" ||
                       opcode == "setp.ge.f64" || opcode == "setp.gt.f64" || opcode == "setp.lt.f64" ||
                       opcode == "setp.le.f64" || opcode == "setp.eq.f64" || opcode == "setp.ne.f64" ||
                       opcode == "setp.ge.f16" || opcode == "setp.gt.f16" || opcode == "setp.lt.f16" ||
                       opcode == "setp.le.f16" || opcode == "setp.eq.f16" || opcode == "setp.ne.f16" ||
                       opcode == "setp.ge.bf16" || opcode == "setp.gt.bf16" || opcode == "setp.lt.bf16" ||
                       opcode == "setp.le.bf16" || opcode == "setp.eq.bf16" || opcode == "setp.ne.bf16" ||
                       opcode == "setp.equ.bf16" || opcode == "setp.neu.bf16" || opcode == "setp.ltu.bf16" ||
                       opcode == "setp.leu.bf16" || opcode == "setp.gtu.bf16" || opcode == "setp.geu.bf16" ||
                       opcode == "setp.equ.f16" || opcode == "setp.neu.f16" || opcode == "setp.ltu.f16" ||
                       opcode == "setp.leu.f16" || opcode == "setp.gtu.f16" || opcode == "setp.geu.f16" ||
                       opcode == "setp.equ.f32" || opcode == "setp.neu.f32" || opcode == "setp.ltu.f32" ||
                       opcode == "setp.leu.f32" || opcode == "setp.gtu.f32" || opcode == "setp.geu.f32" ||
                       opcode == "setp.equ.f64" || opcode == "setp.neu.f64" || opcode == "setp.ltu.f64" ||
                       opcode == "setp.leu.f64" || opcode == "setp.gtu.f64" || opcode == "setp.geu.f64" ||
                       opcode == "setp.ge.u16" || opcode == "setp.gt.u16" || opcode == "setp.lt.u16" ||
                       opcode == "setp.le.u16" || opcode == "setp.eq.u16" || opcode == "setp.ne.u16" ||
                       opcode == "setp.ge.s16" || opcode == "setp.gt.s16" || opcode == "setp.lt.s16" ||
                       opcode == "setp.le.s16" || opcode == "setp.eq.s16" || opcode == "setp.ne.s16" ||
                       opcode == "setp.ge.u8" || opcode == "setp.gt.u8" || opcode == "setp.lt.u8" ||
                       opcode == "setp.le.u8" || opcode == "setp.eq.u8" || opcode == "setp.ne.u8" ||
                       opcode == "setp.ge.s8" || opcode == "setp.gt.s8" || opcode == "setp.lt.s8" ||
                       opcode == "setp.le.s8" || opcode == "setp.eq.s8" || opcode == "setp.ne.s8") {
                next(a); next(b); next(c);
                std::string bool_src;
                if (!bool_op.empty()) next(bool_src);
                const bool fp = opcode.find(".f32") != std::string::npos;
                const bool fp64 = opcode.find(".f64") != std::string::npos;
                const bool fp16 = opcode.find(".f16") != std::string::npos || opcode.find(".bf16") != std::string::npos;
                const bool unordered = opcode.find(".equ.") != std::string::npos || opcode.find(".neu.") != std::string::npos ||
                                       opcode.find(".ltu.") != std::string::npos || opcode.find(".leu.") != std::string::npos ||
                                       opcode.find(".gtu.") != std::string::npos || opcode.find(".geu.") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    bool value = false;
                    if (fp) {
                        auto lhs = float_operand(state[tid], b, tid, threads);
                        auto rhs = float_operand(state[tid], c, tid, threads);
                        if (unordered) value = unordered_compare(opcode, lhs, rhs);
                        else value = opcode == "setp.ge.f32" ? lhs >= rhs :
                                opcode == "setp.gt.f32" ? lhs > rhs :
                                opcode == "setp.lt.f32" ? lhs < rhs :
                                opcode == "setp.le.f32" ? lhs <= rhs :
                                opcode == "setp.ne.f32" ? lhs != rhs : lhs == rhs;
                    } else if (fp64) {
                        auto lhs = double_operand(state[tid], b, tid, threads);
                        auto rhs = double_operand(state[tid], c, tid, threads);
                        if (unordered) value = unordered_compare(opcode, lhs, rhs);
                        else value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (fp16) {
                        const bool bf16 = opcode.find(".bf16") != std::string::npos;
                        auto lhs = bf16 ? bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads)))
                                        : half_operand(state[tid], b, tid, threads);
                        auto rhs = bf16 ? bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], c, tid, threads)))
                                        : half_operand(state[tid], c, tid, threads);
                        if (opcode.find(".equ.") != std::string::npos || opcode.find(".neu.") != std::string::npos ||
                            opcode.find(".ltu.") != std::string::npos || opcode.find(".leu.") != std::string::npos ||
                            opcode.find(".gtu.") != std::string::npos || opcode.find(".geu.") != std::string::npos)
                            value = unordered_compare(opcode, lhs, rhs);
                        else value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.find(".s8") != std::string::npos) {
                        auto lhs = static_cast<std::int8_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::int8_t>(operand(state[tid], c, tid, threads));
                        value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.find(".u8") != std::string::npos) {
                        auto lhs = static_cast<std::uint8_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::uint8_t>(operand(state[tid], c, tid, threads));
                        value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.find(".s16") != std::string::npos) {
                        auto lhs = static_cast<std::int16_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::int16_t>(operand(state[tid], c, tid, threads));
                        value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.find(".u16") != std::string::npos) {
                        auto lhs = static_cast<std::uint16_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::uint16_t>(operand(state[tid], c, tid, threads));
                        value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else if (opcode.find(".s32") != std::string::npos) {
                        auto lhs = static_cast<std::int32_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::int32_t>(operand(state[tid], c, tid, threads));
                        value = opcode == "setp.ge.s32" ? lhs >= rhs :
                                opcode == "setp.gt.s32" ? lhs > rhs :
                                opcode == "setp.lt.s32" ? lhs < rhs :
                                opcode == "setp.le.s32" ? lhs <= rhs :
                                opcode == "setp.ne.s32" ? lhs != rhs : lhs == rhs;
                    } else if (opcode.find(".s64") != std::string::npos) {
                        auto lhs = static_cast<std::int64_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::int64_t>(operand(state[tid], c, tid, threads));
                        value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    } else {
                        auto lhs = operand(state[tid], b, tid, threads);
                        auto rhs = operand(state[tid], c, tid, threads);
                        value = opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                                opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                                opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                                opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                                opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                    }
                    if (!bool_op.empty()) {
                        bool negate = !bool_src.empty() && bool_src[0] == '!';
                        std::string pred_name = negate ? bool_src.substr(1) : bool_src;
                        bool other = read_reg(state[tid], pred_name) != 0;
                        if (negate) other = !other;
                        if (bool_op == ".and.") value = value && other;
                        else if (bool_op == ".or.") value = value || other;
                        else value = value != other;
                    }
                    state[tid].reg[a] = value ? 1 : 0;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "and.pred" || opcode == "or.pred" || opcode == "xor.pred" || opcode == "not.pred") {
                next(a); next(b);
                std::string c;
                if (opcode != "not.pred") next(c);
                auto pred_value = [&](unsigned tid, std::string text) {
                    bool negate = !text.empty() && text[0] == '!';
                    if (negate) text.erase(text.begin());
                    bool value = read_reg(state[tid], text) != 0;
                    return negate ? !value : value;
                };
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    bool lhs = pred_value(tid, b);
                    bool value = opcode == "not.pred" ? !lhs :
                                 opcode == "and.pred" ? lhs && pred_value(tid, c) :
                                 opcode == "or.pred" ? lhs || pred_value(tid, c) :
                                 lhs != pred_value(tid, c);
                    state[tid].reg[a] = value ? 1 : 0;
                }
                inst.dest = {reg_id(a)};
                auto pred_name = [](std::string text) {
                    if (!text.empty() && text[0] == '!') text.erase(text.begin());
                    return text;
                };
                inst.src.push_back(reg_id(pred_name(b)));
                if (!c.empty()) inst.src.push_back(reg_id(pred_name(c)));
            } else if (opcode == "copysign.f32" || opcode == "copysign.f64") {
                next(a); next(b); next(c);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode == "copysign.f32")
                        state[tid].reg[a] = float_bits(std::copysign(float_operand(state[tid], c, tid, threads),
                                                                     float_operand(state[tid], b, tid, threads)));
                    else
                        state[tid].reg[a] = double_bits(std::copysign(double_operand(state[tid], c, tid, threads),
                                                                      double_operand(state[tid], b, tid, threads)));
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode.rfind("testp.", 0) == 0) {
                next(a); next(b);
                const bool wide = opcode.find(".f64") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    double value = wide ? double_operand(state[tid], b, tid, threads)
                                        : float_operand(state[tid], b, tid, threads);
                    bool result = false;
                    if (opcode.find(".finite.") != std::string::npos) result = std::isfinite(value);
                    else if (opcode.find(".infinite.") != std::string::npos) result = std::isinf(value);
                    else if (opcode.find(".number.") != std::string::npos) result = !std::isnan(value);
                    else if (opcode.find(".notanumber.") != std::string::npos ||
                             opcode.find(".nan.") != std::string::npos) result = std::isnan(value);
                    else if (opcode.find(".normal.") != std::string::npos) result = std::isnormal(value);
                    else if (opcode.find(".subnormal.") != std::string::npos)
                        result = std::fpclassify(value) == FP_SUBNORMAL;
                    else throw std::runtime_error("unsupported PTX instruction " + opcode);
                    state[tid].reg[a] = result ? 1 : 0;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode.rfind("slct.", 0) == 0) {
                next(a); next(b); next(c);
                std::string select;
                next(select);
                const bool float_select = opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f32") == 0;
                const bool float_dest = opcode.find(".f32.") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    bool take_first = float_select ? float_operand(state[tid], select, tid, threads) >= 0.0f
                                                   : static_cast<std::int32_t>(operand(state[tid], select, tid, threads)) >= 0;
                    const std::string& chosen = take_first ? b : c;
                    state[tid].reg[a] = float_dest ? float_bits(float_operand(state[tid], chosen, tid, threads))
                                                   : operand(state[tid], chosen, tid, threads);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!select.empty() && select[0] == '%') inst.src.push_back(reg_id(select));
            } else if (opcode == "selp.u32" || opcode == "selp.s32" || opcode == "selp.b32" ||
                       opcode == "selp.u64" || opcode == "selp.s64" || opcode == "selp.b64" ||
                       opcode == "selp.u16" || opcode == "selp.s16" || opcode == "selp.b16" ||
                       opcode == "selp.u8" || opcode == "selp.s8" || opcode == "selp.b8" ||
                       opcode == "selp.f32" || opcode == "selp.f64" ||
                       opcode == "selp.f16" || opcode == "selp.bf16") {
                next(a); next(b); next(c);
                std::string pred_text;
                next(pred_text);
                const bool negate = !pred_text.empty() && pred_text[0] == '!';
                if (negate) pred_text.erase(pred_text.begin());
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    bool take = read_reg(state[tid], pred_text) != 0;
                    if (negate) take = !take;
                    const std::string& chosen = take ? b : c;
                    if (opcode == "selp.f32")
                        state[tid].reg[a] = float_bits(float_operand(state[tid], chosen, tid, threads));
                    else if (opcode == "selp.f64")
                        state[tid].reg[a] = double_bits(double_operand(state[tid], chosen, tid, threads));
                    else
                        state[tid].reg[a] = operand(state[tid], chosen, tid, threads);
                }
                inst.dest = {reg_id(a)};
                inst.src.push_back(reg_id(pred_text));
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%' && !special_reg(c)) inst.src.push_back(reg_id(c));
            } else if (opcode == "mov.f64") {
                next(a); next(b);
                for (unsigned tid : active)
                    if (enabled(tid)) state[tid].reg[a] = double_bits(double_operand(state[tid], b, tid, threads));
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "cvt.f64.f32" || opcode == "cvt.f32.f64" ||
                       opcode == "cvt.rn.f64.f64" || opcode == "cvt.rz.f64.f64" ||
                       opcode == "cvt.rm.f64.f64" || opcode == "cvt.rp.f64.f64" ||
                       opcode == "cvt.rni.f64.f64" || opcode == "cvt.rzi.f64.f64" ||
                       opcode == "cvt.rmi.f64.f64" || opcode == "cvt.rpi.f64.f64") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode == "cvt.f64.f32")
                        state[tid].reg[a] = double_bits(float_operand(state[tid], b, tid, threads));
                    else if (opcode == "cvt.f32.f64")
                        state[tid].reg[a] = float_bits(static_cast<float>(double_operand(state[tid], b, tid, threads)));
                    else {
                        double value = double_operand(state[tid], b, tid, threads);
                        if (opcode == "cvt.rz.f64.f64" || opcode == "cvt.rzi.f64.f64") value = std::trunc(value);
                        else if (opcode == "cvt.rm.f64.f64" || opcode == "cvt.rmi.f64.f64") value = std::floor(value);
                        else if (opcode == "cvt.rp.f64.f64" || opcode == "cvt.rpi.f64.f64") value = std::ceil(value);
                        else if (opcode == "cvt.rni.f64.f64") value = nearest_even(value);
                        state[tid].reg[a] = double_bits(value);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "cvt.f64.s32" || opcode == "cvt.rn.f64.s32" ||
                       opcode == "cvt.f64.u32" || opcode == "cvt.rn.f64.u32" ||
                       opcode == "cvt.f64.s64" || opcode == "cvt.rn.f64.s64" ||
                       opcode == "cvt.f64.u64" || opcode == "cvt.rn.f64.u64" ||
                       opcode == "cvt.f32.s64" || opcode == "cvt.rn.f32.s64" ||
                       opcode == "cvt.f32.u64" || opcode == "cvt.rn.f32.u64" ||
                       opcode == "cvt.s32.f64" || opcode == "cvt.rzi.s32.f64" || opcode == "cvt.rni.s32.f64" ||
                       opcode == "cvt.rmi.s32.f64" || opcode == "cvt.rpi.s32.f64" ||
                       opcode == "cvt.u32.f64" || opcode == "cvt.rzi.u32.f64" || opcode == "cvt.rni.u32.f64" ||
                       opcode == "cvt.rmi.u32.f64" || opcode == "cvt.rpi.u32.f64" ||
                       opcode == "cvt.s64.f64" || opcode == "cvt.rzi.s64.f64" || opcode == "cvt.rni.s64.f64" ||
                       opcode == "cvt.rmi.s64.f64" || opcode == "cvt.rpi.s64.f64" ||
                       opcode == "cvt.u64.f64" || opcode == "cvt.rzi.u64.f64" || opcode == "cvt.rni.u64.f64" ||
                       opcode == "cvt.rmi.u64.f64" || opcode == "cvt.rpi.u64.f64") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode == "cvt.f64.s32" || opcode == "cvt.rn.f64.s32")
                        state[tid].reg[a] = double_bits(static_cast<double>(static_cast<std::int32_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.f64.u32" || opcode == "cvt.rn.f64.u32")
                        state[tid].reg[a] = double_bits(static_cast<double>(static_cast<std::uint32_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.f64.s64" || opcode == "cvt.rn.f64.s64")
                        state[tid].reg[a] = double_bits(static_cast<double>(static_cast<std::int64_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.f64.u64" || opcode == "cvt.rn.f64.u64")
                        state[tid].reg[a] = double_bits(static_cast<double>(operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.f32.s64" || opcode == "cvt.rn.f32.s64")
                        state[tid].reg[a] = float_bits(static_cast<float>(static_cast<std::int64_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.f32.u64" || opcode == "cvt.rn.f32.u64")
                        state[tid].reg[a] = float_bits(static_cast<float>(operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rni.s32.f64")
                        state[tid].reg[a] = static_cast<std::uint32_t>(trunc_to_s32(nearest_even(double_operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rmi.s32.f64")
                        state[tid].reg[a] = static_cast<std::uint32_t>(trunc_to_s32(std::floor(double_operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rpi.s32.f64")
                        state[tid].reg[a] = static_cast<std::uint32_t>(trunc_to_s32(std::ceil(double_operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.s32.f64" || opcode == "cvt.rzi.s32.f64")
                        state[tid].reg[a] = static_cast<std::uint32_t>(trunc_to_s32(double_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rni.u32.f64")
                        state[tid].reg[a] = trunc_to_u32(nearest_even(double_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rmi.u32.f64")
                        state[tid].reg[a] = trunc_to_u32(std::floor(double_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rpi.u32.f64")
                        state[tid].reg[a] = trunc_to_u32(std::ceil(double_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.u32.f64" || opcode == "cvt.rzi.u32.f64")
                        state[tid].reg[a] = trunc_to_u32(double_operand(state[tid], b, tid, threads));
                    else if (opcode == "cvt.rni.s64.f64")
                        state[tid].reg[a] = static_cast<std::uint64_t>(trunc_to_s64(nearest_even(double_operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rmi.s64.f64")
                        state[tid].reg[a] = static_cast<std::uint64_t>(trunc_to_s64(std::floor(double_operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rpi.s64.f64")
                        state[tid].reg[a] = static_cast<std::uint64_t>(trunc_to_s64(std::ceil(double_operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.s64.f64" || opcode == "cvt.rzi.s64.f64")
                        state[tid].reg[a] = static_cast<std::uint64_t>(trunc_to_s64(double_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rni.u64.f64")
                        state[tid].reg[a] = trunc_to_u64(nearest_even(double_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rmi.u64.f64")
                        state[tid].reg[a] = trunc_to_u64(std::floor(double_operand(state[tid], b, tid, threads)));
                    else if (opcode == "cvt.rpi.u64.f64")
                        state[tid].reg[a] = trunc_to_u64(std::ceil(double_operand(state[tid], b, tid, threads)));
                    else
                        state[tid].reg[a] = trunc_to_u64(double_operand(state[tid], b, tid, threads));
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "abs.f64" || opcode == "neg.f64" || opcode == "sqrt.rn.f64" ||
                       opcode == "rcp.approx.f64" || opcode == "rcp.rn.f64" ||
                       opcode == "rsqrt.approx.f64" || opcode == "rsqrt.rn.f64" ||
                       opcode == "sin.approx.f64" || opcode == "cos.approx.f64" ||
                       opcode == "lg2.approx.f64" || opcode == "ex2.approx.f64") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    double value = double_operand(state[tid], b, tid, threads);
                    if (opcode == "abs.f64") value = std::fabs(value);
                    else if (opcode == "neg.f64") value = -value;
                    else if (opcode == "sqrt.rn.f64") value = std::sqrt(value);
                    else if (opcode == "rsqrt.approx.f64" || opcode == "rsqrt.rn.f64") value = 1.0 / std::sqrt(value);
                    else if (opcode == "sin.approx.f64") value = std::sin(value);
                    else if (opcode == "cos.approx.f64") value = std::cos(value);
                    else if (opcode == "lg2.approx.f64") value = std::log2(value);
                    else if (opcode == "ex2.approx.f64") value = std::exp2(value);
                    else value = 1.0 / value;
                    state[tid].reg[a] = double_bits(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "min.f64" || opcode == "max.f64" || opcode == "mad.f64" || opcode == "fma.rn.f64") {
                next(a); next(b); next(c);
                std::string addend;
                if (opcode == "mad.f64" || opcode == "fma.rn.f64") next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = double_operand(state[tid], b, tid, threads);
                    auto rhs = double_operand(state[tid], c, tid, threads);
                    RoundScope rounding(round_mode);
                    double value = opcode == "min.f64" ? ((nan_minmax && (std::isnan(lhs) || std::isnan(rhs))) ? std::numeric_limits<double>::quiet_NaN() : std::min(lhs, rhs)) :
                                   opcode == "max.f64" ? ((nan_minmax && (std::isnan(lhs) || std::isnan(rhs))) ? std::numeric_limits<double>::quiet_NaN() : std::max(lhs, rhs)) :
                                   lhs * rhs + double_operand(state[tid], addend, tid, threads);
                    state[tid].reg[a] = double_bits(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "add.f64" || opcode == "sub.f64" || opcode == "mul.f64" || opcode == "div.f64" ||
                       opcode == "div.rn.f64") {
                next(a); next(b); next(c);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = double_operand(state[tid], b, tid, threads);
                    auto rhs = double_operand(state[tid], c, tid, threads);
                    RoundScope rounding(round_mode);
                    double value = opcode == "add.f64" ? lhs + rhs :
                                   opcode == "sub.f64" ? lhs - rhs :
                                   opcode == "mul.f64" ? lhs * rhs : lhs / rhs;
                    state[tid].reg[a] = double_bits(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "suld.1d.u32" || opcode == "suld.2d.u32" || opcode == "suld.3d.u32" ||
                       opcode == "sust.1d.u32" || opcode == "sust.2d.u32" || opcode == "sust.3d.u32" ||
                       opcode.rfind("suld.b.", 0) == 0 || opcode.rfind("sust.b.", 0) == 0 ||
                       opcode.rfind("suld.p.", 0) == 0 || opcode.rfind("sust.p.", 0) == 0 ||
                       opcode.rfind("suld.a.", 0) == 0 || opcode.rfind("sust.a.", 0) == 0 ||
                       opcode.rfind("sured.", 0) == 0) {
                const bool reduce = opcode.rfind("sured.", 0) == 0;
                const bool load = opcode.rfind("suld.", 0) == 0;
                const bool two_d = opcode.find(".2d") != std::string::npos;
                const bool three_d = opcode.find(".3d") != std::string::npos;
                const bool array_surf = opcode.find(".a.") != std::string::npos || opcode.find(".a1d") != std::string::npos ||
                                        opcode.find(".a2d") != std::string::npos || opcode.find(".a3d") != std::string::npos;
                std::string index_text, y_text, z_text, layer_text, value_text;
                std::string reduce_op;
                bool signed_reduce = opcode.find(".s32") != std::string::npos;
                std::string clamp = "trap";
                if (reduce) {
                    if (opcode.find(".add.") != std::string::npos) reduce_op = "add";
                    else if (opcode.find(".min.") != std::string::npos) reduce_op = "min";
                    else if (opcode.find(".max.") != std::string::npos) reduce_op = "max";
                    else if (opcode.find(".and.") != std::string::npos) reduce_op = "and";
                    else if (opcode.find(".or.") != std::string::npos) reduce_op = "or";
                    else throw std::runtime_error("unsupported PTX instruction " + opcode);
                    if (opcode.find(".clamp") != std::string::npos) clamp = "clamp";
                    else if (opcode.find(".zero") != std::string::npos) clamp = "zero";
                    next(a);
                    if (!a.empty() && a.front() == '[') {
                        std::string coord = a;
                        while (coord.find(']') == std::string::npos) {
                            std::string more;
                            next(more);
                            coord += "," + more;
                        }
                        if (!coord.empty() && coord.back() == ']') coord.pop_back();
                        if (!coord.empty() && coord.front() == '[') coord.erase(coord.begin());
                        auto comma = coord.find(',');
                        std::string inside = coord;
                        if (comma != std::string::npos) {
                            std::string first = coord.substr(0, comma);
                            while (!first.empty() && first.front() == ' ') first.erase(first.begin());
                            if (!first.empty() && first.front() != '%' && first.front() != '{' &&
                                first.front() != '-' && (first.front() < '0' || first.front() > '9'))
                                inside = coord.substr(comma + 1);
                        }
                        while (!inside.empty() && (inside.front() == ' ' || inside.front() == ',')) inside.erase(inside.begin());
                        if (!inside.empty() && inside.front() == '{') inside.erase(inside.begin());
                        if (!inside.empty() && inside.back() == '}') inside.pop_back();
                        auto split = inside.find(',');
                        index_text = split == std::string::npos ? inside : inside.substr(0, split);
                        while (!index_text.empty() && index_text.back() == ' ') index_text.pop_back();
                        if (array_surf) {
                            if (split == std::string::npos) throw std::runtime_error("invalid PTX surface operand");
                            std::string rest = inside.substr(split + 1);
                            while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
                            auto xsplit = rest.find(',');
                            index_text = xsplit == std::string::npos ? rest : rest.substr(0, xsplit);
                            while (!index_text.empty() && index_text.back() == ' ') index_text.pop_back();
                            layer_text = inside.substr(0, split);
                            while (!layer_text.empty() && layer_text.back() == ' ') layer_text.pop_back();
                            if (two_d || three_d) {
                                if (xsplit == std::string::npos) throw std::runtime_error("invalid PTX surface operand");
                                y_text = rest.substr(xsplit + 1);
                                while (!y_text.empty() && y_text.front() == ' ') y_text.erase(y_text.begin());
                                if (three_d) {
                                    auto ysplit = y_text.find(',');
                                    if (ysplit == std::string::npos) throw std::runtime_error("invalid PTX surface operand");
                                    z_text = y_text.substr(ysplit + 1);
                                    y_text.resize(ysplit);
                                    while (!y_text.empty() && y_text.back() == ' ') y_text.pop_back();
                                    while (!z_text.empty() && z_text.front() == ' ') z_text.erase(z_text.begin());
                                }
                            }
                        } else if (two_d || three_d) {
                            if (split == std::string::npos) throw std::runtime_error("invalid PTX surface operand");
                            y_text = inside.substr(split + 1);
                            while (!y_text.empty() && y_text.front() == ' ') y_text.erase(y_text.begin());
                            if (three_d) {
                                auto ysplit = y_text.find(',');
                                if (ysplit == std::string::npos) throw std::runtime_error("invalid PTX surface operand");
                                z_text = y_text.substr(ysplit + 1);
                                y_text.resize(ysplit);
                                while (!y_text.empty() && y_text.back() == ' ') y_text.pop_back();
                                while (!z_text.empty() && z_text.front() == ' ') z_text.erase(z_text.begin());
                            }
                        }
                        next(value_text);
                    } else {
                        if (array_surf) {
                            layer_text = a;
                            next(index_text);
                        } else {
                            index_text = a;
                        }
                        if (two_d || three_d) next(y_text);
                        if (three_d) next(z_text);
                        next(value_text);
                    }
                } else {
                    if (load) {
                        next(a);
                        if (!a.empty() && a.front() == '{') {
                            std::string joined = a;
                            while (joined.find('}') == std::string::npos) {
                                std::string more;
                                next(more);
                                joined += more;
                            }
                            if (joined.front() == '{') joined.erase(joined.begin());
                            if (!joined.empty() && joined.back() == '}') joined.pop_back();
                            auto comma = joined.find(',');
                            a = comma == std::string::npos ? joined : joined.substr(0, comma);
                        }
                    }
                    next(index_text);
                    if (!index_text.empty() && index_text.front() == '[') {
                        std::string coord = index_text;
                        while (coord.find(']') == std::string::npos) {
                            std::string more;
                            next(more);
                            coord += "," + more;
                        }
                        if (coord.back() == ']') coord.pop_back();
                        coord.erase(coord.begin());
                        auto comma = coord.find(',');
                        if (comma != std::string::npos) coord = coord.substr(comma + 1);
                        if (!coord.empty() && coord.front() == '{') coord.erase(coord.begin());
                        if (!coord.empty() && coord.back() == '}') coord.pop_back();
                        auto split = coord.find(',');
                        index_text = split == std::string::npos ? coord : coord.substr(0, split);
                        if (array_surf) {
                            if (split == std::string::npos) throw std::runtime_error("invalid PTX surface operand");
                            layer_text = index_text;
                            std::string rest = coord.substr(split + 1);
                            auto xsplit = rest.find(',');
                            index_text = xsplit == std::string::npos ? rest : rest.substr(0, xsplit);
                            if (two_d || three_d) {
                                if (xsplit == std::string::npos) throw std::runtime_error("invalid PTX surface operand");
                                y_text = rest.substr(xsplit + 1);
                                if (three_d) {
                                    auto ysplit = y_text.find(',');
                                    if (ysplit == std::string::npos) throw std::runtime_error("invalid PTX surface operand");
                                    z_text = y_text.substr(ysplit + 1);
                                    y_text.resize(ysplit);
                                }
                            }
                        } else if ((two_d || three_d) && split != std::string::npos) {
                            y_text = coord.substr(split + 1);
                            if (three_d) {
                                auto ysplit = y_text.find(',');
                                if (ysplit == std::string::npos) throw std::runtime_error("invalid PTX surface operand");
                                z_text = y_text.substr(ysplit + 1);
                                y_text.resize(ysplit);
                            }
                        }
                    } else if (array_surf) {
                        layer_text = index_text;
                        next(index_text);
                        if (two_d || three_d) next(y_text);
                        if (three_d) next(z_text);
                    } else if (two_d || three_d) {
                        next(y_text);
                        if (three_d) next(z_text);
                    }
                    if (!load) next(value_text);
                    if (!value_text.empty() && value_text.front() == '{') {
                        if (value_text.back() == '}') value_text.pop_back();
                        value_text.erase(value_text.begin());
                        auto comma = value_text.find(',');
                        if (comma != std::string::npos) value_text.resize(comma);
                    }
                }
                inst.kind = 'T';
                inst.width = 4;
                if (load) inst.dest = {reg_id(a)};
                else if (!value_text.empty() && value_text[0] == '%') inst.src.push_back(reg_id(value_text));
                if (!index_text.empty() && index_text[0] == '%') inst.src.push_back(reg_id(index_text));
                if (!y_text.empty() && y_text[0] == '%') inst.src.push_back(reg_id(y_text));
                if (!z_text.empty() && z_text[0] == '%') inst.src.push_back(reg_id(z_text));
                if (!layer_text.empty() && layer_text[0] == '%') inst.src.push_back(reg_id(layer_text));
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto index = operand(state[tid], index_text, tid, threads);
                    std::uint64_t y_index = 0;
                    std::uint64_t z_index = 0;
                    std::uint64_t layer_index = 0;
                    if (two_d || three_d) y_index = operand(state[tid], y_text, tid, threads);
                    if (three_d) z_index = operand(state[tid], z_text, tid, threads);
                    if (array_surf) layer_index = operand(state[tid], layer_text, tid, threads);
                    if (opcode.find(".b.") != std::string::npos) {
                        const unsigned elem = opcode.find(".b8") != std::string::npos ? 1u :
                                              opcode.find(".b16") != std::string::npos ? 2u : 4u;
                        index /= elem;
                        y_index /= elem;
                        z_index /= elem;
                    }
                    if (three_d) {
                        if (!surf_width || !surf_height) throw std::runtime_error("surface 3d needs gpusim.surfwidth and gpusim.surfheight");
                        index = (z_index * surf_height + y_index) * surf_width + index;
                    } else if (two_d) {
                        if (!surf_width) throw std::runtime_error("surface 2d needs gpusim.surfwidth");
                        index = y_index * surf_width + index;
                    }
                    if (array_surf) {
                        if (!surf_width) throw std::runtime_error("surface array needs gpusim.surfwidth");
                        unsigned height = surf_height ? surf_height : 1u;
                        unsigned depth = surf_depth ? surf_depth : 1u;
                        index += layer_index * surf_width * height * depth;
                    }
                    if (reduce) {
                        unsigned width = surf_width;
                        unsigned height = surf_height;
                        unsigned depth = surf_depth;
                        if (!width) {
                            for (const auto& item : surface) width = std::max(width, static_cast<unsigned>(item.first) + 1u);
                        }
                        if ((two_d || three_d) && !height && width) {
                            for (const auto& item : surface)
                                height = std::max(height, static_cast<unsigned>(item.first / width) + 1u);
                        }
                        if (three_d && !depth && width && height) {
                            for (const auto& item : surface)
                                depth = std::max(depth, static_cast<unsigned>(item.first / (width * height)) + 1u);
                        }
                        std::int64_t x = static_cast<std::int64_t>(operand(state[tid], index_text, tid, threads));
                        std::int64_t y = (two_d || three_d) ? static_cast<std::int64_t>(operand(state[tid], y_text, tid, threads)) : 0;
                        std::int64_t z = three_d ? static_cast<std::int64_t>(operand(state[tid], z_text, tid, threads)) : 0;
                        bool out = x < 0 || (width && static_cast<unsigned>(x) >= width) ||
                                   ((two_d || three_d) && (y < 0 || (height && static_cast<unsigned>(y) >= height))) ||
                                   (three_d && (z < 0 || (depth && static_cast<unsigned>(z) >= depth)));
                        if (out && clamp == "trap") throw std::runtime_error("PTX surface reduction out of bounds");
                        if (out && clamp == "zero") continue;
                        if (out && clamp == "clamp") {
                            if (x < 0) x = 0;
                            if (width && static_cast<unsigned>(x) >= width) x = width - 1;
                            if (two_d || three_d) {
                                if (y < 0) y = 0;
                                if (height && static_cast<unsigned>(y) >= height) y = height - 1;
                            }
                            if (three_d) {
                                if (z < 0) z = 0;
                                if (depth && static_cast<unsigned>(z) >= depth) z = depth - 1;
                            }
                        }
                        index = three_d ? (static_cast<std::uint64_t>(z) * height + static_cast<std::uint64_t>(y)) * width +
                                              static_cast<std::uint64_t>(x)
                                      : two_d ? static_cast<std::uint64_t>(y) * width + static_cast<std::uint64_t>(x)
                                              : static_cast<std::uint64_t>(x);
                        if (array_surf) {
                            auto layer = static_cast<std::uint64_t>(operand(state[tid], layer_text, tid, threads));
                            unsigned plane_h = height ? height : 1u;
                            unsigned plane_d = depth ? depth : 1u;
                            index += layer * width * plane_h * plane_d;
                        }
                    }
                    inst.addresses.push_back(index * 4);
                    if (load) {
                        auto found = surface.find(index);
                        if (found == surface.end()) throw std::runtime_error("PTX surface index is empty");
                        state[tid].reg[a] = found->second;
                    } else if (reduce) {
                        auto found = surface.find(index);
                        if (found == surface.end()) throw std::runtime_error("PTX surface index is empty");
                        auto old = found->second;
                        auto value = operand(state[tid], value_text, tid, threads);
                        if (reduce_op == "add") found->second = old + value;
                        else if (reduce_op == "and") found->second = old & value;
                        else if (reduce_op == "or") found->second = old | value;
                        else if (reduce_op == "min") {
                            if (signed_reduce)
                                found->second = static_cast<std::uint64_t>(std::min(static_cast<std::int32_t>(old), static_cast<std::int32_t>(value)));
                            else found->second = std::min(old, value);
                        } else if (signed_reduce) {
                            found->second = static_cast<std::uint64_t>(std::max(static_cast<std::int32_t>(old), static_cast<std::int32_t>(value)));
                        } else {
                            found->second = std::max(old, value);
                        }
                    } else {
                        surface[index] = operand(state[tid], value_text, tid, threads);
                    }
                }
            } else if (opcode.rfind("vadd.", 0) == 0 || opcode.rfind("vsub.", 0) == 0 ||
                       opcode.rfind("vabsdiff.", 0) == 0 || opcode.rfind("vmin.", 0) == 0 ||
                       opcode.rfind("vmax.", 0) == 0 || opcode.rfind("vavrg.", 0) == 0) {
                std::vector<std::string> parts;
                std::string piece;
                for (char ch : opcode + ".") {
                    if (ch == '.') {
                        if (!piece.empty()) parts.push_back(piece);
                        piece.clear();
                    } else {
                        piece.push_back(ch);
                    }
                }
                if (parts.size() < 4 || (parts[1] != "u32" && parts[1] != "s32") ||
                    (parts[2] != "u32" && parts[2] != "s32") || (parts[3] != "u32" && parts[3] != "s32"))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                bool sat = false;
                std::string secop;
                for (std::size_t i = 4; i < parts.size(); ++i) {
                    if (parts[i] == "sat") sat = true;
                    else if (parts[i] == "add" || parts[i] == "min" || parts[i] == "max") secop = parts[i];
                    else throw std::runtime_error("unsupported PTX instruction " + opcode);
                }
                const bool signed_dst = parts[1] == "s32";
                const bool signed_a = parts[2] == "s32";
                const bool signed_b = parts[3] == "s32";
                auto split_sel = [](std::string text, std::string& sel) {
                    sel.clear();
                    auto dot = text.rfind('.');
                    if (dot == std::string::npos || text.empty() || text[0] != '%') return text;
                    std::string tail = text.substr(dot);
                    if (tail == ".b0" || tail == ".b1" || tail == ".b2" || tail == ".b3" || tail == ".h0" || tail == ".h1") {
                        sel = tail;
                        return text.substr(0, dot);
                    }
                    return text;
                };
                auto extract = [](std::uint32_t bits, const std::string& sel, bool sign) {
                    std::uint32_t part = bits;
                    unsigned width = 32;
                    if (sel == ".b0" || sel == ".b1" || sel == ".b2" || sel == ".b3") {
                        unsigned shift = static_cast<unsigned>(sel[2] - '0') * 8u;
                        part = (bits >> shift) & 0xffu;
                        width = 8;
                    } else if (sel == ".h0" || sel == ".h1") {
                        part = sel == ".h1" ? bits >> 16 : bits & 0xffffu;
                        width = 16;
                    }
                    if (sign && width < 32 && (part & (1u << (width - 1))))
                        part |= ~((1u << width) - 1u);
                    if (sign) return static_cast<std::int64_t>(static_cast<std::int32_t>(part));
                    return static_cast<std::int64_t>(part);
                };
                std::string dest_sel, a_sel, b_sel, c_text;
                next(a); next(b);
                std::string dest = split_sel(a, dest_sel);
                std::string left = split_sel(b, a_sel);
                next(b);
                std::string right = split_sel(b, b_sel);
                const bool merge = !dest_sel.empty();
                if (merge || !secop.empty()) next(c_text);
                if (merge && !secop.empty()) throw std::runtime_error("unsupported PTX instruction " + opcode);
                inst.kind = 'A';
                inst.dest = {reg_id(dest)};
                if (!left.empty() && left[0] == '%') inst.src.push_back(reg_id(left));
                if (!right.empty() && right[0] == '%') inst.src.push_back(reg_id(right));
                if (!c_text.empty() && c_text[0] == '%') inst.src.push_back(reg_id(c_text));
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto ta = extract(static_cast<std::uint32_t>(operand(state[tid], left, tid, threads)), a_sel, signed_a);
                    auto tb = extract(static_cast<std::uint32_t>(operand(state[tid], right, tid, threads)), b_sel, signed_b);
                    std::int64_t tmp = 0;
                    if (parts[0] == "vadd") tmp = ta + tb;
                    else if (parts[0] == "vsub") tmp = ta - tb;
                    else if (parts[0] == "vabsdiff") tmp = ta > tb ? ta - tb : tb - ta;
                    else if (parts[0] == "vmin") tmp = std::min(ta, tb);
                    else if (parts[0] == "vavrg") tmp = signed_a || signed_b ? (ta + tb) / 2 : (ta + tb + 1) / 2;
                    else tmp = std::max(ta, tb);
                    if (sat) {
                        std::int64_t lo = 0, hi = 0;
                        if (dest_sel == ".b0" || dest_sel == ".b1" || dest_sel == ".b2" || dest_sel == ".b3") {
                            lo = signed_dst ? -128 : 0;
                            hi = signed_dst ? 127 : 255;
                        } else if (dest_sel == ".h0" || dest_sel == ".h1") {
                            lo = signed_dst ? -32768 : 0;
                            hi = signed_dst ? 32767 : 65535;
                        } else {
                            lo = signed_dst ? std::numeric_limits<std::int32_t>::min() : 0;
                            hi = signed_dst ? std::numeric_limits<std::int32_t>::max() : 0xffffffffll;
                        }
                        if (tmp < lo) tmp = lo;
                        if (tmp > hi) tmp = hi;
                    }
                    std::uint32_t result = static_cast<std::uint32_t>(tmp);
                    if (!secop.empty()) {
                        std::int64_t tc = signed_dst
                            ? static_cast<std::int64_t>(static_cast<std::int32_t>(operand(state[tid], c_text, tid, threads)))
                            : static_cast<std::int64_t>(static_cast<std::uint32_t>(operand(state[tid], c_text, tid, threads)));
                        std::int64_t widened = signed_dst ? static_cast<std::int64_t>(static_cast<std::int32_t>(result))
                                                          : static_cast<std::int64_t>(result);
                        if (secop == "add") widened += tc;
                        else if (secop == "min") widened = std::min(widened, tc);
                        else widened = std::max(widened, tc);
                        result = static_cast<std::uint32_t>(widened);
                    } else if (merge) {
                        auto cbits = static_cast<std::uint32_t>(operand(state[tid], c_text, tid, threads));
                        if (dest_sel == ".h0") result = (result & 0xffffu) | (cbits & 0xffff0000u);
                        else if (dest_sel == ".h1") result = ((result & 0xffffu) << 16) | (cbits & 0xffffu);
                        else {
                            unsigned shift = static_cast<unsigned>(dest_sel[2] - '0') * 8u;
                            result = ((result & 0xffu) << shift) | (cbits & ~(0xffu << shift));
                        }
                    }
                    state[tid].reg[dest] = result;
                }
            } else if (opcode.rfind("vshl.", 0) == 0 || opcode.rfind("vshr.", 0) == 0 ||
                       opcode.rfind("vmad.", 0) == 0 || opcode.rfind("vset.", 0) == 0) {
                std::vector<std::string> parts;
                std::string piece;
                for (char ch : opcode + ".") {
                    if (ch == '.') {
                        if (!piece.empty()) parts.push_back(piece);
                        piece.clear();
                    } else {
                        piece.push_back(ch);
                    }
                }
                auto split_sel = [](std::string text, std::string& sel) {
                    sel.clear();
                    auto dot = text.rfind('.');
                    if (dot == std::string::npos || text.empty() || text[0] != '%') return text;
                    std::string tail = text.substr(dot);
                    if (tail == ".b0" || tail == ".b1" || tail == ".b2" || tail == ".b3" || tail == ".h0" || tail == ".h1") {
                        sel = tail;
                        return text.substr(0, dot);
                    }
                    return text;
                };
                auto extract = [](std::uint32_t bits, const std::string& sel, bool sign) {
                    std::uint32_t part = bits;
                    unsigned width = 32;
                    if (sel == ".b0" || sel == ".b1" || sel == ".b2" || sel == ".b3") {
                        part = (bits >> (static_cast<unsigned>(sel[2] - '0') * 8u)) & 0xffu;
                        width = 8;
                    } else if (sel == ".h0" || sel == ".h1") {
                        part = sel == ".h1" ? bits >> 16 : bits & 0xffffu;
                        width = 16;
                    }
                    if (sign && width < 32 && (part & (1u << (width - 1))))
                        part |= ~((1u << width) - 1u);
                    if (sign) return static_cast<std::int64_t>(static_cast<std::int32_t>(part));
                    return static_cast<std::int64_t>(part);
                };
                auto take = [&](std::string& text, bool& negate, std::string& sel) {
                    next(text);
                    negate = false;
                    if (text == "-") {
                        negate = true;
                        next(text);
                    } else if (!text.empty() && text[0] == '-') {
                        negate = true;
                        text.erase(text.begin());
                    }
                    text = split_sel(text, sel);
                };
                auto merge_into = [](std::uint32_t result, const std::string& dest_sel, std::uint32_t cbits) {
                    if (dest_sel == ".h0") return (result & 0xffffu) | (cbits & 0xffff0000u);
                    if (dest_sel == ".h1") return ((result & 0xffffu) << 16) | (cbits & 0xffffu);
                    unsigned shift = static_cast<unsigned>(dest_sel[2] - '0') * 8u;
                    return ((result & 0xffu) << shift) | (cbits & ~(0xffu << shift));
                };
                const bool shift = parts[0] == "vshl" || parts[0] == "vshr";
                const bool mad = parts[0] == "vmad";
                const bool compare = parts[0] == "vset";
                bool sat = false, plus_one = false, wrap = false, clamp = false;
                std::string secop, cmp, scale;
                std::string dtype, atype, btype;
                if (shift) {
                    if (parts.size() < 4 || (parts[1] != "u32" && parts[1] != "s32") ||
                        (parts[2] != "u32" && parts[2] != "s32") || parts[3] != "u32")
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    dtype = parts[1];
                    atype = parts[2];
                    btype = "u32";
                    for (std::size_t i = 4; i < parts.size(); ++i) {
                        if (parts[i] == "sat") sat = true;
                        else if (parts[i] == "wrap") wrap = true;
                        else if (parts[i] == "clamp") clamp = true;
                        else if (parts[i] == "add" || parts[i] == "min" || parts[i] == "max") secop = parts[i];
                        else throw std::runtime_error("unsupported PTX instruction " + opcode);
                    }
                    if (!wrap && !clamp) clamp = true;
                } else if (compare) {
                    if (parts.size() < 4 || (parts[1] != "u32" && parts[1] != "s32") ||
                        (parts[2] != "u32" && parts[2] != "s32"))
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    dtype = "u32";
                    atype = parts[1];
                    btype = parts[2];
                    cmp = parts[3];
                    if (cmp != "eq" && cmp != "ne" && cmp != "lt" && cmp != "le" && cmp != "gt" && cmp != "ge")
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    for (std::size_t i = 4; i < parts.size(); ++i) {
                        if (parts[i] == "add" || parts[i] == "min" || parts[i] == "max") secop = parts[i];
                        else throw std::runtime_error("unsupported PTX instruction " + opcode);
                    }
                } else {
                    if (parts.size() < 4 || (parts[1] != "u32" && parts[1] != "s32") ||
                        (parts[2] != "u32" && parts[2] != "s32") || (parts[3] != "u32" && parts[3] != "s32"))
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    dtype = parts[1];
                    atype = parts[2];
                    btype = parts[3];
                    for (std::size_t i = 4; i < parts.size(); ++i) {
                        if (parts[i] == "sat") sat = true;
                        else if (parts[i] == "po") plus_one = true;
                        else if (parts[i] == "shr7" || parts[i] == "shr15") scale = parts[i];
                        else throw std::runtime_error("unsupported PTX instruction " + opcode);
                    }
                }
                std::string dest_sel, a_sel, b_sel, c_sel, c_text;
                bool neg_a = false, neg_b = false, neg_c = false;
                next(a);
                std::string dest = split_sel(a, dest_sel);
                take(b, neg_a, a_sel);
                std::string left = b;
                std::string right;
                take(right, neg_b, b_sel);
                const bool merge = !dest_sel.empty();
                if (mad || merge || !secop.empty()) take(c_text, neg_c, c_sel);
                if (mad && (merge || !c_sel.empty())) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (plus_one && (neg_a || neg_b || neg_c)) throw std::runtime_error("unsupported PTX instruction " + opcode);
                inst.kind = 'A';
                inst.dest = {reg_id(dest)};
                if (!left.empty() && left[0] == '%') inst.src.push_back(reg_id(left));
                if (!right.empty() && right[0] == '%') inst.src.push_back(reg_id(right));
                if (!c_text.empty() && c_text[0] == '%') inst.src.push_back(reg_id(c_text));
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto ta = extract(static_cast<std::uint32_t>(operand(state[tid], left, tid, threads)), a_sel, atype == "s32");
                    auto tb = extract(static_cast<std::uint32_t>(operand(state[tid], right, tid, threads)), b_sel, btype == "s32");
                    std::uint32_t result = 0;
                    if (shift) {
                        std::uint64_t amount = static_cast<std::uint64_t>(tb);
                        if (clamp && amount > 32) amount = 32;
                        if (wrap) amount &= 0x1fu;
                        std::int64_t tmp = 0;
                        if (parts[0] == "vshl") {
                            tmp = amount >= 64 ? 0 : static_cast<std::int64_t>(static_cast<std::uint64_t>(ta) << amount);
                        } else if (atype == "s32") {
                            if (amount >= 64) tmp = ta < 0 ? -1 : 0;
                            else if (amount == 0) tmp = ta;
                            else {
                                auto bits = static_cast<std::uint64_t>(ta);
                                auto shifted = bits >> amount;
                                if (ta < 0) shifted |= ~0ull << (64 - amount);
                                tmp = static_cast<std::int64_t>(shifted);
                            }
                        } else {
                            tmp = amount >= 64 ? 0 : static_cast<std::int64_t>(static_cast<std::uint64_t>(ta) >> amount);
                        }
                        if (sat) {
                            std::int64_t lo = dtype == "s32" ? std::numeric_limits<std::int32_t>::min() : 0;
                            std::int64_t hi = dtype == "s32" ? std::numeric_limits<std::int32_t>::max() : 0xffffffffll;
                            if (merge && (dest_sel[1] == 'b')) {
                                lo = dtype == "s32" ? -128 : 0;
                                hi = dtype == "s32" ? 127 : 255;
                            } else if (merge) {
                                lo = dtype == "s32" ? -32768 : 0;
                                hi = dtype == "s32" ? 32767 : 65535;
                            }
                            if (tmp < lo) tmp = lo;
                            if (tmp > hi) tmp = hi;
                        }
                        result = static_cast<std::uint32_t>(tmp);
                    } else if (compare) {
                        bool pass = cmp == "eq" ? ta == tb : cmp == "ne" ? ta != tb : cmp == "lt" ? ta < tb :
                                    cmp == "le" ? ta <= tb : cmp == "gt" ? ta > tb : ta >= tb;
                        result = pass ? 1u : 0u;
                    } else {
                        const bool signed_final = atype == "s32" || btype == "s32" || (neg_a != neg_b) || neg_c;
                        std::int64_t product = ta * tb;
                        std::uint64_t wide = static_cast<std::uint64_t>(product);
                        std::uint64_t lsb = 0;
                        auto craw = static_cast<std::uint32_t>(operand(state[tid], c_text, tid, threads));
                        std::uint64_t cwide = signed_final
                            ? static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(craw)))
                            : craw;
                        if (plus_one) lsb = 1;
                        else if (neg_a != neg_b) {
                            wide = ~wide;
                            lsb = 1;
                        } else if (neg_c) {
                            cwide = ~cwide;
                            lsb = 1;
                        }
                        wide = wide + cwide + lsb;
                        if (scale == "shr7" || scale == "shr15") {
                            unsigned amount = scale == "shr7" ? 7u : 15u;
                            if (signed_final) {
                            auto signed_wide = static_cast<std::int64_t>(wide);
                            auto bits = static_cast<std::uint64_t>(signed_wide) >> amount;
                            if (signed_wide < 0) bits |= ~0ull << (64 - amount);
                            wide = bits;
                            } else {
                                wide >>= amount;
                            }
                        }
                        std::int64_t tmp = signed_final ? static_cast<std::int64_t>(wide)
                                                        : static_cast<std::int64_t>(wide & 0xffffffffull);
                        if (!signed_final) tmp = static_cast<std::int64_t>(wide);
                        if (sat) {
                            if (signed_final) {
                                if (tmp < std::numeric_limits<std::int32_t>::min()) tmp = std::numeric_limits<std::int32_t>::min();
                                if (tmp > std::numeric_limits<std::int32_t>::max()) tmp = std::numeric_limits<std::int32_t>::max();
                            } else if (wide > 0xffffffffull) {
                                tmp = 0xffffffffll;
                            }
                        }
                        if (!signed_final && !sat) tmp = static_cast<std::int64_t>(wide & 0xffffffffull);
                        result = static_cast<std::uint32_t>(tmp);
                    }
                    if (!secop.empty()) {
                        auto craw = static_cast<std::uint32_t>(operand(state[tid], c_text, tid, threads));
                        std::int64_t tc = dtype == "s32" ? static_cast<std::int64_t>(static_cast<std::int32_t>(craw))
                                                         : static_cast<std::int64_t>(craw);
                        std::int64_t widened = dtype == "s32" ? static_cast<std::int64_t>(static_cast<std::int32_t>(result))
                                                              : static_cast<std::int64_t>(result);
                        if (secop == "add") widened += tc;
                        else if (secop == "min") widened = std::min(widened, tc);
                        else widened = std::max(widened, tc);
                        result = static_cast<std::uint32_t>(widened);
                    } else if (merge) {
                        result = merge_into(result, dest_sel, static_cast<std::uint32_t>(operand(state[tid], c_text, tid, threads)));
                    }
                    state[tid].reg[dest] = result;
                }
            } else {
                ptx_dispatch = 1;
            }
            }
            if (ptx_dispatch == 1) {
            if (opcode.rfind("vadd2.", 0) == 0 || opcode.rfind("vsub2.", 0) == 0 ||
                       opcode.rfind("vavrg2.", 0) == 0 || opcode.rfind("vabsdiff2.", 0) == 0 ||
                       opcode.rfind("vmin2.", 0) == 0 || opcode.rfind("vmax2.", 0) == 0 ||
                       opcode.rfind("vset2.", 0) == 0 || opcode.rfind("vadd4.", 0) == 0 ||
                       opcode.rfind("vsub4.", 0) == 0 || opcode.rfind("vavrg4.", 0) == 0 ||
                       opcode.rfind("vabsdiff4.", 0) == 0 || opcode.rfind("vmin4.", 0) == 0 ||
                       opcode.rfind("vmax4.", 0) == 0 || opcode.rfind("vset4.", 0) == 0) {
                std::vector<std::string> parts;
                std::string piece;
                for (char ch : opcode + ".") {
                    if (ch == '.') {
                        if (!piece.empty()) parts.push_back(piece);
                        piece.clear();
                    } else {
                        piece.push_back(ch);
                    }
                }
                const bool dual = parts[0].back() == '2';
                const bool compare = parts[0].rfind("vset", 0) == 0;
                bool sat = false, accumulate = false;
                std::string atype, btype, cmp;
                if (compare) {
                    if (parts.size() < 4 || (parts[1] != "u32" && parts[1] != "s32") ||
                        (parts[2] != "u32" && parts[2] != "s32"))
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    atype = parts[1];
                    btype = parts[2];
                    cmp = parts[3];
                    if (cmp != "eq" && cmp != "ne" && cmp != "lt" && cmp != "le" && cmp != "gt" && cmp != "ge")
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    for (std::size_t i = 4; i < parts.size(); ++i) {
                        if (parts[i] == "add") accumulate = true;
                        else throw std::runtime_error("unsupported PTX instruction " + opcode);
                    }
                } else {
                    if (parts.size() < 4 || (parts[1] != "u32" && parts[1] != "s32") ||
                        (parts[2] != "u32" && parts[2] != "s32") || (parts[3] != "u32" && parts[3] != "s32"))
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    atype = parts[2];
                    btype = parts[3];
                    for (std::size_t i = 4; i < parts.size(); ++i) {
                        if (parts[i] == "sat") sat = true;
                        else if (parts[i] == "add") accumulate = true;
                        else throw std::runtime_error("unsupported PTX instruction " + opcode);
                    }
                    if (sat && accumulate) throw std::runtime_error("unsupported PTX instruction " + opcode);
                }
                const bool signed_dst = !compare && parts[1] == "s32";
                auto split_sel = [](std::string text, std::string& sel) {
                    sel.clear();
                    auto dot = text.rfind('.');
                    if (dot == std::string::npos || text.empty() || text[0] != '%') return text;
                    sel = text.substr(dot);
                    return text.substr(0, dot);
                };
                std::string dest_sel, a_sel, b_sel;
                next(a); next(b);
                std::string dest = split_sel(a, dest_sel);
                std::string left = split_sel(b, a_sel);
                next(b);
                std::string right = split_sel(b, b_sel);
                std::string c_text;
                next(c_text);
                if (dest_sel.empty()) dest_sel = dual ? ".h10" : ".b3210";
                if (a_sel.empty()) a_sel = dual ? ".h10" : ".b3210";
                if (b_sel.empty()) b_sel = dual ? ".h32" : ".b7654";
                const unsigned lanes_n = dual ? 2u : 4u;
                const unsigned width = dual ? 16u : 8u;
                auto lane_index = [&](const std::string& sel, unsigned lane) {
                    if (sel.size() != lanes_n + 2 || sel[1] != (dual ? 'h' : 'b'))
                        throw std::runtime_error("invalid PTX video selector");
                    char digit = sel[sel.size() - 1 - lane];
                    if (digit < '0' || digit > (dual ? '3' : '7'))
                        throw std::runtime_error("invalid PTX video selector");
                    return static_cast<unsigned>(digit - '0');
                };
                auto mask_has = [&](unsigned lane) {
                    for (std::size_t i = 2; i < dest_sel.size(); ++i)
                        if (dest_sel[i] == static_cast<char>('0' + lane)) return true;
                    return false;
                };
                auto extend = [&](std::uint32_t bits, unsigned index, bool sign) {
                    std::uint32_t part = dual ? ((index & 1u) ? bits >> 16 : bits & 0xffffu)
                                              : (bits >> (8u * (index & 3u))) & 0xffu;
                    if (sign && (part & (1u << (width - 1)))) part |= ~((1u << width) - 1u);
                    if (sign) return static_cast<std::int64_t>(static_cast<std::int32_t>(part));
                    return static_cast<std::int64_t>(part);
                };
                inst.kind = 'A';
                inst.dest = {reg_id(dest)};
                if (!left.empty() && left[0] == '%') inst.src.push_back(reg_id(left));
                if (!right.empty() && right[0] == '%') inst.src.push_back(reg_id(right));
                if (!c_text.empty() && c_text[0] == '%') inst.src.push_back(reg_id(c_text));
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto abits = static_cast<std::uint32_t>(operand(state[tid], left, tid, threads));
                    auto bbits = static_cast<std::uint32_t>(operand(state[tid], right, tid, threads));
                    auto cbits = static_cast<std::uint32_t>(operand(state[tid], c_text, tid, threads));
                    std::uint32_t result = accumulate ? cbits : 0u;
                    for (unsigned lane = 0; lane < lanes_n; ++lane) {
                        unsigned ia = lane_index(a_sel, lane);
                        unsigned ib = lane_index(b_sel, lane);
                        auto ta = extend(ia < (dual ? 2u : 4u) ? abits : bbits, ia, atype == "s32");
                        auto tb = extend(ib < (dual ? 2u : 4u) ? abits : bbits, ib, btype == "s32");
                        std::int64_t tmp = 0;
                        if (compare) {
                            bool pass = cmp == "eq" ? ta == tb : cmp == "ne" ? ta != tb : cmp == "lt" ? ta < tb :
                                        cmp == "le" ? ta <= tb : cmp == "gt" ? ta > tb : ta >= tb;
                            tmp = pass ? 1 : 0;
                        } else if (parts[0].rfind("vadd", 0) == 0) tmp = ta + tb;
                        else if (parts[0].rfind("vsub", 0) == 0) tmp = ta - tb;
                        else if (parts[0].rfind("vabsdiff", 0) == 0) tmp = ta > tb ? ta - tb : tb - ta;
                        else if (parts[0].rfind("vmin", 0) == 0) tmp = std::min(ta, tb);
                        else if (parts[0].rfind("vmax", 0) == 0) tmp = std::max(ta, tb);
                        else {
                            auto sum = ta + tb;
                            if (sum >= 0) tmp = (sum + 1) >> 1;
                            else tmp = -(((-sum) + 1) >> 1);
                        }
                        if (sat) {
                            std::int64_t lo = signed_dst ? -(1ll << (width - 1)) : 0;
                            std::int64_t hi = signed_dst ? (1ll << (width - 1)) - 1 : (1ll << width) - 1;
                            if (tmp < lo) tmp = lo;
                            if (tmp > hi) tmp = hi;
                        }
                        if (accumulate) {
                            if (mask_has(lane)) result = static_cast<std::uint32_t>(result + tmp);
                        } else if (mask_has(lane)) {
                            std::uint32_t piece_bits = static_cast<std::uint32_t>(tmp) & ((1u << width) - 1u);
                            result |= piece_bits << (width * lane);
                        } else {
                            std::uint32_t piece_bits = dual ? ((lane ? cbits >> 16 : cbits) & 0xffffu)
                                                            : (cbits >> (8u * lane)) & 0xffu;
                            result |= piece_bits << (width * lane);
                        }
                    }
                    state[tid].reg[dest] = result;
                }
            } else if (opcode.rfind("suq.", 0) == 0 || opcode.rfind("txq.", 0) == 0) {
                const bool surface_query = opcode.rfind("suq.", 0) == 0;
                const bool query_f32 = opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f32") == 0;
                if (opcode.size() < 8 || (opcode.compare(opcode.size() - 4, 4, ".b32") != 0 && !query_f32))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::string query = opcode.substr(4, opcode.size() - 8);
                const bool level = query.rfind("level.", 0) == 0;
                if (query_f32 && !level) throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (level) query = query.substr(6);
                if (surface_query && level) throw std::runtime_error("unsupported PTX instruction " + opcode);
                next(a);
                next(b);
                std::string lod_text;
                if (level) next(lod_text);
                if (b.empty() || (b.front() == '[' && (b.size() < 3 || b.back() != ']')))
                    throw std::runtime_error("invalid PTX query operand");
                inst.kind = 'A';
                inst.dest = {reg_id(a)};
                auto ref = (b.front() == '[') ? b.substr(1, b.size() - 2) : b;
                if (!ref.empty() && ref[0] == '%') inst.src.push_back(reg_id(ref));
                if (!lod_text.empty() && lod_text[0] == '%') inst.src.push_back(reg_id(lod_text));
                const auto& elems = surface_query ? surface : texture;
                unsigned width = surface_query ? surf_width : tex_width;
                unsigned height = surface_query ? surf_height : tex_height;
                if (!width) {
                    for (const auto& item : elems) width = std::max(width, static_cast<unsigned>(item.first) + 1u);
                }
                if (!height) {
                    if (!width) height = 0;
                    else if (!(surface_query ? surf_width : tex_width)) height = elems.empty() ? 0u : 1u;
                    else {
                        for (const auto& item : elems)
                            height = std::max(height, static_cast<unsigned>(item.first / width) + 1u);
                    }
                }
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    unsigned lod = level ? static_cast<unsigned>(operand(state[tid], lod_text, tid, threads)) : 0u;
                    std::uint32_t value = 0;
                    if (query == "width") value = lod ? 0u : width;
                    else if (query == "height") value = lod ? 0u : height;
                    else if (query == "depth") value = lod ? 0u : (surface_query && surf_depth ? surf_depth : 1u);
                    else if (level) throw std::runtime_error("unsupported PTX instruction " + opcode);
                    else if (query == "channel_data_type") value = 3;
                    else if (query == "channel_order") value = 0;
                    else if (query == "array_size" || query == "num_mipmap_levels" || query == "num_samples") value = 0;
                    else if (query == "memory_layout") {
                        if (!surface_query) throw std::runtime_error("unsupported PTX instruction " + opcode);
                        value = 1;
                    } else if (query == "normalized_coords") {
                        if (surface_query) throw std::runtime_error("unsupported PTX instruction " + opcode);
                        value = (tex_flags & 2u) ? 1u : 0u;
                    } else if (query == "force_unnormalized_coords") {
                        if (surface_query) throw std::runtime_error("unsupported PTX instruction " + opcode);
                        value = (tex_flags & 2u) ? 0u : 1u;
                    } else if (query == "filter_mode") {
                        if (surface_query) throw std::runtime_error("unsupported PTX instruction " + opcode);
                        value = tex_filter;
                    } else if (query == "addr_mode_0" || query == "addr_mode_1" || query == "addr_mode_2") {
                        if (surface_query) throw std::runtime_error("unsupported PTX instruction " + opcode);
                        value = tex_sampler ? tex_address[query.back() - '0'] : 3u;
                    } else {
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    }
                    if (query_f32) state[tid].reg[a] = float_bits(static_cast<float>(value));
                    else state[tid].reg[a] = value;
                }
            } else if (opcode == "tex.1d.u32" || opcode == "tex.2d.u32" ||
                       opcode.rfind("tex.1d.v4.", 0) == 0 || opcode.rfind("tex.2d.v4.", 0) == 0 ||
                       opcode.rfind("tex.1d.v2.", 0) == 0 || opcode.rfind("tex.2d.v2.", 0) == 0 ||
                       opcode == "tex.3d.u32" || opcode.rfind("tex.3d.v4.", 0) == 0 ||
                       opcode.rfind("tex.3d.v2.", 0) == 0 ||
                       opcode == "tex.a1d.u32" || opcode.rfind("tex.a1d.v4.", 0) == 0 ||
                       opcode.rfind("tex.a1d.v2.", 0) == 0 ||
                       opcode == "tex.a2d.u32" || opcode.rfind("tex.a2d.v4.", 0) == 0 ||
                       opcode.rfind("tex.a2d.v2.", 0) == 0 ||
                       opcode.rfind("tex.cube.", 0) == 0 ||
                       opcode.rfind("tex.acube.", 0) == 0 ||
                       opcode.rfind("tex.2dms.", 0) == 0 ||
                       opcode.rfind("tex.a2dms.", 0) == 0) {
                const bool vector_tex = opcode.find(".v4.") != std::string::npos || opcode.find(".v2.") != std::string::npos;
                const bool two_d = opcode.find(".2d.") != std::string::npos;
                const bool three_d = opcode.find(".3d.") != std::string::npos;
                const bool array_1d = opcode.find(".a1d.") != std::string::npos || opcode == "tex.a1d.u32";
                const bool array_2d = opcode.find(".a2d.") != std::string::npos || opcode == "tex.a2d.u32";
                const bool cube = opcode.find(".cube.") != std::string::npos;
                const bool acube = opcode.find(".acube.") != std::string::npos;
                const bool ms2d = opcode.find(".2dms.") != std::string::npos;
                const bool array_ms = opcode.find(".a2dms.") != std::string::npos;
                const bool float_coord = opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f32") == 0;
                const bool float_tex = opcode.find(".v4.f32.") != std::string::npos ||
                                       opcode.find(".v2.f32.") != std::string::npos ||
                                       (!vector_tex && opcode.size() >= 4 &&
                                        opcode.compare(opcode.size() - 4, 4, ".f32") == 0);
                std::vector<std::string> dests, coords;
                std::string y_text, z_text, layer_text, lod_text;
                if (vector_tex) {
                    parse_list(dests);
                    next(b);
                    if (!b.empty() && b.front() == '[') {
                        std::string joined = b;
                        while (joined.find(']') == std::string::npos) {
                            std::string more;
                            next(more);
                            joined += "," + more;
                        }
                        if (joined.front() == '[') joined.erase(joined.begin());
                        if (!joined.empty() && joined.back() == ']') joined.pop_back();
                        auto comma = joined.find(',');
                        std::string inside = joined;
                        if (comma != std::string::npos) {
                            std::string first = joined.substr(0, comma);
                            while (!first.empty() && first.front() == ' ') first.erase(first.begin());
                            if (!first.empty() && first.front() != '%' && first.front() != '{' &&
                                first.front() != '-' && (first.front() < '0' || first.front() > '9'))
                                inside = joined.substr(comma + 1);
                        }
                        for (char& ch : inside) if (ch == '{' || ch == '}' || ch == ',') ch = ' ';
                        std::istringstream parts(inside);
                        std::string item;
                        while (parts >> item) coords.push_back(item);
                    } else {
                        parse_list(coords);
                    }
                    if (dests.empty() || coords.empty()) throw std::runtime_error("invalid PTX texture operand");
                    a = dests.front();
                    if (array_1d || array_2d || array_ms) {
                        layer_text = coords.front();
                        if (coords.size() < (array_2d || array_ms ? 3u : 2u)) throw std::runtime_error("invalid PTX texture operand");
                        b = coords[1];
                        if (array_2d) y_text = coords[2];
                        if (array_ms) {
                            if (coords.size() < 4) throw std::runtime_error("invalid PTX texture operand");
                            y_text = coords[2];
                            z_text = coords[3];
                        }
                    } else if (cube || acube) {
                        if (coords.size() < (acube ? 4u : 3u)) throw std::runtime_error("invalid PTX texture operand");
                        if (acube) layer_text = coords[0];
                        b = coords[acube ? 1 : 0];
                        y_text = coords[acube ? 2 : 1];
                        z_text = coords[acube ? 3 : 2];
                    } else if (ms2d) {
                        if (coords.size() < 3) throw std::runtime_error("invalid PTX texture operand");
                        layer_text = coords[0];
                        b = coords[1];
                        y_text = coords[2];
                    } else {
                        b = coords.front();
                        if ((two_d || three_d) && coords.size() > 1) y_text = coords[1];
                        if (three_d && coords.size() > 2) z_text = coords[2];
                    }
                    if (mip_level) next(lod_text);
                    if (mip_grad) {
                        std::vector<std::string> grad;
                        parse_list(grad);
                        parse_list(grad);
                    }
                } else {
                    next(a);
                    if (mip_level || mip_grad) throw std::runtime_error("invalid PTX texture operand");
                    if (array_1d || array_2d) {
                        next(layer_text);
                        next(b);
                        if (array_2d) next(y_text);
                    } else if (cube) {
                        next(b); next(y_text); next(z_text);
                    } else {
                        next(b);
                        if (two_d || three_d) next(y_text);
                        if (three_d) next(z_text);
                    }
                }
                inst.kind = 'T';
                inst.width = 4;
                if (!a.empty() && a != "_" && a[0] == '%') inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!y_text.empty() && y_text[0] == '%') inst.src.push_back(reg_id(y_text));
                if (!z_text.empty() && z_text[0] == '%') inst.src.push_back(reg_id(z_text));
                if (!layer_text.empty() && layer_text[0] == '%') inst.src.push_back(reg_id(layer_text));
                if (!lod_text.empty() && lod_text[0] == '%') inst.src.push_back(reg_id(lod_text));
                auto spatial = [&](unsigned tid, const std::string& text) {
                    if (float_coord || cube)
                        return static_cast<std::int64_t>(float_operand(state[tid], text, tid, threads));
                    return static_cast<std::int64_t>(operand(state[tid], text, tid, threads));
                };
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (mip_level && operand(state[tid], lod_text, tid, threads) != 0) {
                        if (!a.empty() && a != "_") state[tid].reg[a] = 0;
                        for (std::size_t i = 1; i < dests.size(); ++i) {
                            if (dests[i] != "_" && !dests[i].empty() && dests[i][0] == '%')
                                state[tid].reg[dests[i]] = 0;
                        }
                        continue;
                    }
                    std::uint64_t index = 0;
                    if (array_1d) {
                        if (!tex_width) throw std::runtime_error("tex.a1d needs gpusim.texwidth");
                        auto layer = operand(state[tid], layer_text, tid, threads);
                        auto x = spatial(tid, b);
                        if (x < 0) throw std::runtime_error("PTX texture index is empty");
                        index = layer * tex_width + static_cast<std::uint64_t>(x);
                    } else if (array_2d) {
                        if (!tex_width || !tex_height) throw std::runtime_error("tex.a2d needs gpusim.texwidth and gpusim.texheight");
                        auto layer = operand(state[tid], layer_text, tid, threads);
                        auto x = spatial(tid, b);
                        auto y = spatial(tid, y_text);
                        if (x < 0 || y < 0) throw std::runtime_error("PTX texture index is empty");
                        index = (layer * tex_height + static_cast<std::uint64_t>(y)) * tex_width +
                                static_cast<std::uint64_t>(x);
                    } else if (ms2d || array_ms) {
                        if (!tex_width) throw std::runtime_error("tex.2dms needs gpusim.texwidth");
                        auto sample = array_ms ? operand(state[tid], b, tid, threads)
                                               : operand(state[tid], layer_text, tid, threads);
                        if (sample != 0) {
                            if (!a.empty() && a != "_") state[tid].reg[a] = 0;
                            for (std::size_t i = 1; i < dests.size(); ++i) {
                                if (dests[i] != "_" && !dests[i].empty() && dests[i][0] == '%')
                                    state[tid].reg[dests[i]] = 0;
                            }
                            continue;
                        }
                        auto x = array_ms ? operand(state[tid], y_text, tid, threads)
                                          : operand(state[tid], b, tid, threads);
                        auto y = array_ms ? operand(state[tid], z_text, tid, threads)
                                          : operand(state[tid], y_text, tid, threads);
                        index = y * tex_width + x;
                        if (array_ms) {
                            if (!tex_height) throw std::runtime_error("tex.a2dms needs gpusim.texheight");
                            auto layer = operand(state[tid], layer_text, tid, threads);
                            index = (layer * tex_height + y) * tex_width + x;
                        }
                    } else if (cube || acube) {
                        if (!tex_width) throw std::runtime_error("tex.cube needs gpusim.texwidth");
                        const unsigned face_height = tex_height ? tex_height : tex_width;
                        float s = float_operand(state[tid], b, tid, threads);
                        float t = float_operand(state[tid], y_text, tid, threads);
                        float r = float_operand(state[tid], z_text, tid, threads);
                        float ax = std::fabs(s), ay = std::fabs(t), az = std::fabs(r);
                        unsigned face = 4;
                        float sc = 0, tc = 0, ma = 1;
                        if (ax >= ay && ax >= az && ax > 0) {
                            ma = ax;
                            if (s >= 0) { face = 0; sc = -r; tc = -t; }
                            else { face = 1; sc = r; tc = -t; }
                        } else if (ay >= az && ay > 0) {
                            ma = ay;
                            if (t >= 0) { face = 2; sc = s; tc = r; }
                            else { face = 3; sc = s; tc = -r; }
                        } else if (az > 0) {
                            ma = az;
                            if (r >= 0) { face = 4; sc = s; tc = -t; }
                            else { face = 5; sc = -s; tc = -t; }
                        }
                        float u = (sc / ma + 1.0f) * 0.5f;
                        float v = (tc / ma + 1.0f) * 0.5f;
                        int x = static_cast<int>(std::floor(u * static_cast<float>(tex_width)));
                        int y = static_cast<int>(std::floor(v * static_cast<float>(face_height)));
                        if (x < 0) x = 0;
                        if (y < 0) y = 0;
                        if (x >= static_cast<int>(tex_width)) x = static_cast<int>(tex_width) - 1;
                        if (y >= static_cast<int>(face_height)) y = static_cast<int>(face_height) - 1;
                        index = (static_cast<std::uint64_t>(face) * face_height + static_cast<std::uint64_t>(y)) *
                                    tex_width +
                                static_cast<std::uint64_t>(x);
                        if (acube) {
                            auto layer = operand(state[tid], layer_text, tid, threads);
                            index += layer * 6u * face_height * tex_width;
                        }
                    } else {
                        index = operand(state[tid], b, tid, threads);
                        if (two_d) {
                            if (!tex_width) throw std::runtime_error("tex.2d needs gpusim.texwidth");
                            index = operand(state[tid], y_text, tid, threads) * tex_width + index;
                        } else if (three_d) {
                            if (!tex_width || !tex_height) throw std::runtime_error("tex.3d needs gpusim.texwidth and gpusim.texheight");
                            auto y = operand(state[tid], y_text, tid, threads);
                            auto z = operand(state[tid], z_text, tid, threads);
                            index = (z * tex_height + y) * tex_width + index;
                        }
                    }
                    std::uint64_t sampled = 0;
                    const bool plain = !array_1d && !array_2d && !ms2d && !array_ms && !cube && !acube;
                    if (tex_sampler && plain) {
                        auto coord = [&](const std::string& text) {
                            if (text.empty()) return 0.0f;
                            if (float_coord) return float_operand(state[tid], text, tid, threads);
                            return static_cast<float>(static_cast<std::int64_t>(operand(state[tid], text, tid, threads)));
                        };
                        auto wrap_index = [](int value, int limit) {
                            if (limit <= 0) return 0;
                            int mapped = value % limit;
                            if (mapped < 0) mapped += limit;
                            return mapped;
                        };
                        auto mirror_index = [&](int value, int limit) {
                            if (limit <= 0) return 0;
                            int period = limit * 2;
                            int mapped = value % period;
                            if (mapped < 0) mapped += period;
                            if (mapped >= limit) mapped = period - 1 - mapped;
                            return mapped;
                        };
                        unsigned width = tex_width ? tex_width : 1u;
                        unsigned height = tex_height ? tex_height : 1u;
                        unsigned depth = 1;
                        if (three_d && tex_width && tex_height) {
                            for (const auto& item : texture)
                                depth = std::max(depth, static_cast<unsigned>(item.first / (tex_width * tex_height)) + 1u);
                        }
                        auto texel = [&](int x, int y, int z) {
                            auto map_axis = [&](int value, int limit, unsigned mode) {
                                if (mode == 1) {
                                    if (value < 0) return 0;
                                    if (value >= limit) return limit - 1;
                                    return value;
                                }
                                if (mode == 2) return mirror_index(value, limit);
                                if (mode == 3) return -1;
                                return wrap_index(value, limit);
                            };
                            int mx = map_axis(x, static_cast<int>(width), tex_address[0]);
                            int my = two_d || three_d ? map_axis(y, static_cast<int>(height), tex_address[1]) : 0;
                            int mz = three_d ? map_axis(z, static_cast<int>(depth), tex_address[2]) : 0;
                            if (mx < 0 || my < 0 || mz < 0) return tex_border[0];
                            std::uint64_t at = static_cast<std::uint64_t>(mx);
                            if (two_d) at = static_cast<std::uint64_t>(my) * width + static_cast<std::uint64_t>(mx);
                            if (three_d) at = (static_cast<std::uint64_t>(mz) * height + static_cast<std::uint64_t>(my)) * width +
                                              static_cast<std::uint64_t>(mx);
                            auto found_texel = texture.find(at);
                            if (found_texel == texture.end()) return 0.0f;
                            return static_cast<float>(found_texel->second);
                        };
                        float fx = coord(b);
                        float fy = (two_d || three_d) ? coord(y_text) : 0.0f;
                        float fz = three_d ? coord(z_text) : 0.0f;
                        if (tex_flags & 2u) {
                            fx *= static_cast<float>(width);
                            fy *= static_cast<float>(height);
                        }
                        int ix = static_cast<int>(std::floor(fx));
                        int iy = static_cast<int>(std::floor(fy));
                        int iz = static_cast<int>(std::floor(fz));
                        float value = 0;
                        if (tex_filter == 1 && float_tex && (two_d || !three_d)) {
                            float ax = fx - std::floor(fx);
                            float ay = two_d ? fy - std::floor(fy) : 0.0f;
                            if (two_d) {
                                float t00 = texel(ix, iy, iz);
                                float t10 = texel(ix + 1, iy, iz);
                                float t01 = texel(ix, iy + 1, iz);
                                float t11 = texel(ix + 1, iy + 1, iz);
                                value = (1.0f - ax) * (1.0f - ay) * t00 + ax * (1.0f - ay) * t10 +
                                        (1.0f - ax) * ay * t01 + ax * ay * t11;
                            } else {
                                value = (1.0f - ax) * texel(ix, 0, 0) + ax * texel(ix + 1, 0, 0);
                            }
                        } else {
                            value = texel(ix, iy, iz);
                        }
                        sampled = float_tex ? float_bits(value) : static_cast<std::uint64_t>(value);
                        index = static_cast<std::uint64_t>(ix < 0 ? 0 : ix);
                    } else {
                        auto found = texture.find(index);
                        if (found == texture.end()) throw std::runtime_error("PTX texture index is empty");
                        sampled = float_tex ? float_bits(static_cast<float>(found->second)) : found->second;
                    }
                    inst.addresses.push_back(index * 4);
                    if (!a.empty() && a != "_") state[tid].reg[a] = sampled;
                    for (std::size_t i = 1; i < dests.size(); ++i) {
                        if (dests[i] != "_" && !dests[i].empty() && dests[i][0] == '%')
                            state[tid].reg[dests[i]] = 0;
                    }
                }
            } else if (opcode.rfind("tld4.", 0) == 0 && opcode.find(".v4.") != std::string::npos &&
                       (opcode.find(".2d.") != std::string::npos || opcode.find(".a2d.") != std::string::npos ||
                        opcode.find(".cube.") != std::string::npos)) {
                const bool float_tex = opcode.find(".v4.f32.") != std::string::npos;
                const bool float_coord = opcode.size() >= 4 && opcode.compare(opcode.size() - 4, 4, ".f32") == 0;
                const bool array_2d = opcode.find(".a2d.") != std::string::npos;
                const bool cube = opcode.find(".cube.") != std::string::npos;
                std::vector<std::string> dests, coords;
                parse_list(dests);
                next(b);
                if (!b.empty() && b.front() == '[') {
                    std::string joined = b;
                    while (joined.find(']') == std::string::npos) {
                        std::string more;
                        next(more);
                        joined += "," + more;
                    }
                    if (!joined.empty() && joined.front() == '[') joined.erase(joined.begin());
                    if (!joined.empty() && joined.back() == ']') joined.pop_back();
                    auto comma = joined.find(',');
                    std::string inside = joined;
                    if (comma != std::string::npos) {
                        std::string first = joined.substr(0, comma);
                        while (!first.empty() && first.front() == ' ') first.erase(first.begin());
                        if (!first.empty() && first.front() != '%' && first.front() != '{' &&
                            first.front() != '-' && (first.front() < '0' || first.front() > '9'))
                            inside = joined.substr(comma + 1);
                    }
                    for (char& ch : inside) if (ch == '{' || ch == '}' || ch == ',') ch = ' ';
                    std::istringstream parts(inside);
                    std::string item;
                    while (parts >> item) coords.push_back(item);
                } else {
                    parse_list(coords);
                }
                if (dests.size() < 4 || coords.size() < (array_2d || cube ? 3u : 2u))
                    throw std::runtime_error("invalid PTX texture operand");
                a = dests.front();
                std::string layer_text;
                std::string y_text;
                std::string z_text;
                if (array_2d) {
                    layer_text = coords[0];
                    b = coords[1];
                    y_text = coords[2];
                } else if (cube) {
                    b = coords[0];
                    y_text = coords[1];
                    z_text = coords[2];
                } else {
                    b = coords.front();
                    y_text = coords[1];
                }
                inst.kind = 'T';
                inst.width = 16;
                for (const auto& dest : dests) {
                    if (!dest.empty() && dest != "_" && dest[0] == '%') inst.dest.push_back(reg_id(dest));
                }
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!y_text.empty() && y_text[0] == '%') inst.src.push_back(reg_id(y_text));
                if (!z_text.empty() && z_text[0] == '%') inst.src.push_back(reg_id(z_text));
                if (!layer_text.empty() && layer_text[0] == '%') inst.src.push_back(reg_id(layer_text));
                if (!tex_width) throw std::runtime_error("tld4 needs gpusim.texwidth");
                if (array_2d && !tex_height) throw std::runtime_error("tld4.a2d needs gpusim.texheight");
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    std::int64_t x = 0, y = 0;
                    std::uint64_t layer = 0;
                    unsigned face = 0;
                    const unsigned face_height = tex_height ? tex_height : tex_width;
                    if (cube) {
                        float s = float_operand(state[tid], b, tid, threads);
                        float t = float_operand(state[tid], y_text, tid, threads);
                        float r = float_operand(state[tid], z_text, tid, threads);
                        float ax = std::fabs(s), ay = std::fabs(t), az = std::fabs(r);
                        float sc = 0, tc = 0, ma = 1;
                        face = 4;
                        if (ax >= ay && ax >= az && ax > 0) {
                            ma = ax;
                            if (s >= 0) { face = 0; sc = -r; tc = -t; }
                            else { face = 1; sc = r; tc = -t; }
                        } else if (ay >= az && ay > 0) {
                            ma = ay;
                            if (t >= 0) { face = 2; sc = s; tc = r; }
                            else { face = 3; sc = s; tc = -r; }
                        } else if (az > 0) {
                            ma = az;
                            if (r >= 0) { face = 4; sc = s; tc = -t; }
                            else { face = 5; sc = -s; tc = -t; }
                        }
                        float u = (sc / ma + 1.0f) * 0.5f;
                        float v = (tc / ma + 1.0f) * 0.5f;
                        x = static_cast<std::int64_t>(std::floor(u * static_cast<float>(tex_width)));
                        y = static_cast<std::int64_t>(std::floor(v * static_cast<float>(face_height)));
                    } else if (float_coord) {
                        x = static_cast<std::int64_t>(float_operand(state[tid], b, tid, threads));
                        y = static_cast<std::int64_t>(float_operand(state[tid], y_text, tid, threads));
                    } else {
                        x = static_cast<std::int64_t>(operand(state[tid], b, tid, threads));
                        y = static_cast<std::int64_t>(operand(state[tid], y_text, tid, threads));
                    }
                    if (array_2d) layer = operand(state[tid], layer_text, tid, threads);
                    const std::int64_t xs[4] = {x, x + 1, x + 1, x};
                    const std::int64_t ys[4] = {y, y, y + 1, y + 1};
                    for (int i = 0; i < 4; ++i) {
                        std::int64_t sx = xs[i], sy = ys[i];
                        if (cube) {
                            if (sx < 0) sx = 0;
                            if (sy < 0) sy = 0;
                            if (sx >= static_cast<std::int64_t>(tex_width)) sx = static_cast<std::int64_t>(tex_width) - 1;
                            if (sy >= static_cast<std::int64_t>(face_height)) sy = static_cast<std::int64_t>(face_height) - 1;
                        } else if (sx < 0 || sy < 0) {
                            throw std::runtime_error("PTX texture index is empty");
                        }
                        auto index = static_cast<std::uint64_t>(sy) * tex_width + static_cast<std::uint64_t>(sx);
                        if (array_2d) index = (layer * tex_height + static_cast<std::uint64_t>(sy)) * tex_width +
                                              static_cast<std::uint64_t>(sx);
                        if (cube) index = (static_cast<std::uint64_t>(face) * face_height + static_cast<std::uint64_t>(sy)) *
                                              tex_width +
                                          static_cast<std::uint64_t>(sx);
                        inst.addresses.push_back(index * 4);
                        auto found = texture.find(index);
                        if (found == texture.end()) throw std::runtime_error("PTX texture index is empty");
                        auto sampled = float_tex ? float_bits(static_cast<float>(found->second)) : found->second;
                        if (dests[static_cast<std::size_t>(i)] != "_" && !dests[static_cast<std::size_t>(i)].empty() &&
                            dests[static_cast<std::size_t>(i)][0] == '%')
                            state[tid].reg[dests[static_cast<std::size_t>(i)]] = sampled;
                    }
                }
            } else if (opcode == "cvt.rna.tf32.f32" || opcode == "cvt.rn.tf32.f32") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float value = float_operand(state[tid], b, tid, threads);
                    state[tid].reg[a] = opcode == "cvt.rn.tf32.f32" ? float_to_tf32_even(value) : float_to_tf32(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "cvt.f32.bf16" || opcode == "cvt.rn.f32.bf16" || opcode == "cvt.rn.bf16.f32" ||
                       opcode == "cvt.rn.bf16.s32" || opcode == "cvt.rn.bf16.u32" ||
                       opcode == "cvt.rzi.s32.bf16" || opcode == "cvt.rzi.u32.bf16") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode == "cvt.f32.bf16" || opcode == "cvt.rn.f32.bf16")
                        state[tid].reg[a] = float_bits(bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rn.bf16.s32")
                        state[tid].reg[a] = float_to_bf16(static_cast<float>(static_cast<std::int32_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rn.bf16.u32")
                        state[tid].reg[a] = float_to_bf16(static_cast<float>(static_cast<std::uint32_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rzi.s32.bf16")
                        state[tid].reg[a] = static_cast<std::uint32_t>(static_cast<std::int32_t>(
                            bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads)))));
                    else if (opcode == "cvt.rzi.u32.bf16")
                        state[tid].reg[a] = static_cast<std::uint32_t>(
                            bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads))));
                    else
                        state[tid].reg[a] = float_to_bf16(float_operand(state[tid], b, tid, threads));
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "cvt.f32.f16" || opcode == "cvt.rn.f32.f16" || opcode == "cvt.f16.f32" || opcode == "cvt.rn.f16.f32" ||
                       opcode == "cvt.rna.f16.f32" || opcode == "cvt.rn.relu.f16.f32" ||
                       opcode == "cvt.rz.f16.f32" || opcode == "cvt.rp.f16.f32" || opcode == "cvt.rm.f16.f32" ||
                       opcode == "cvt.rn.f16.s32" || opcode == "cvt.rn.f16.u32" ||
                       opcode == "cvt.rzi.s32.f16" || opcode == "cvt.rzi.u32.f16" ||
                       opcode == "cvt.s32.f16" || opcode == "cvt.u32.f16") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode == "cvt.f32.f16" || opcode == "cvt.rn.f32.f16")
                        state[tid].reg[a] = float_bits(half_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rn.f16.s32")
                        state[tid].reg[a] = float_to_half(static_cast<float>(static_cast<std::int32_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rn.f16.u32")
                        state[tid].reg[a] = float_to_half(static_cast<float>(static_cast<std::uint32_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rzi.s32.f16" || opcode == "cvt.s32.f16")
                        state[tid].reg[a] = static_cast<std::uint32_t>(static_cast<std::int32_t>(
                            half_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads)))));
                    else if (opcode == "cvt.rzi.u32.f16" || opcode == "cvt.u32.f16")
                        state[tid].reg[a] = static_cast<std::uint32_t>(
                            half_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rna.f16.f32")
                        state[tid].reg[a] = float_to_half_away(float_operand(state[tid], b, tid, threads));
                    else if (opcode == "cvt.rn.relu.f16.f32") {
                        float value = float_operand(state[tid], b, tid, threads);
                        if (value < 0) value = 0;
                        state[tid].reg[a] = float_to_half(value);
                    } else if (opcode == "cvt.rz.f16.f32" || opcode == "cvt.rp.f16.f32" || opcode == "cvt.rm.f16.f32") {
                        char mode = opcode == "cvt.rz.f16.f32" ? 'z' : opcode == "cvt.rp.f16.f32" ? 'p' : 'm';
                        state[tid].reg[a] = float_to_half_directed(float_operand(state[tid], b, tid, threads), mode);
                    } else
                        state[tid].reg[a] = float_to_half(float_operand(state[tid], b, tid, threads));
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "cvt.rn.f16x2.f32" || opcode == "cvt.rn.bf16x2.f32" ||
                       opcode == "cvt.rn.relu.f16x2.f32") {
                next(a); next(b); next(c);
                const bool bf16 = opcode.find(".bf16x2.") != std::string::npos;
                const bool relu = opcode.find(".relu.") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float hi = float_operand(state[tid], b, tid, threads);
                    float lo = float_operand(state[tid], c, tid, threads);
                    if (relu && hi < 0) hi = 0;
                    if (relu && lo < 0) lo = 0;
                    auto high = bf16 ? float_to_bf16(hi) : float_to_half(hi);
                    auto low = bf16 ? float_to_bf16(lo) : float_to_half(lo);
                    state[tid].reg[a] = (static_cast<std::uint32_t>(high) << 16) | low;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "cvt.rn.bf16.f16" || opcode == "cvt.rn.f16.bf16" ||
                       opcode == "cvt.rna.bf16.f32" || opcode == "cvt.rn.relu.bf16.f32") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode == "cvt.rn.bf16.f16")
                        state[tid].reg[a] = float_to_bf16(half_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rn.f16.bf16")
                        state[tid].reg[a] = float_to_half(bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads))));
                    else if (opcode == "cvt.rna.bf16.f32")
                        state[tid].reg[a] = float_to_bf16_away(float_operand(state[tid], b, tid, threads));
                    else {
                        float value = float_operand(state[tid], b, tid, threads);
                        if (value < 0) value = 0;
                        state[tid].reg[a] = float_to_bf16(value);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "neg.f16" || opcode == "abs.f16") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float value = half_operand(state[tid], b, tid, threads);
                    state[tid].reg[a] = float_to_half(opcode == "neg.f16" ? -value : std::fabs(value));
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "ex2.approx.f16" || opcode == "lg2.approx.f16" || opcode == "sin.approx.f16" ||
                       opcode == "cos.approx.f16" || opcode == "sqrt.approx.f16" || opcode == "rsqrt.approx.f16" ||
                       opcode == "rcp.approx.f16" || opcode == "tanh.approx.f16") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float value = half_operand(state[tid], b, tid, threads);
                    float result = opcode == "ex2.approx.f16" ? std::exp2(value) :
                                   opcode == "lg2.approx.f16" ? std::log2(value) :
                                   opcode == "sin.approx.f16" ? std::sin(value) :
                                   opcode == "cos.approx.f16" ? std::cos(value) :
                                   opcode == "rsqrt.approx.f16" ? 1.0f / std::sqrt(value) :
                                   opcode == "rcp.approx.f16" ? 1.0f / value :
                                   opcode == "tanh.approx.f16" ? std::tanh(value) : std::sqrt(value);
                    state[tid].reg[a] = float_to_half(result);
                }
                inst.dest = {reg_id(a)};
                inst.kind = 'S';
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "min.xorsign.abs.f16" || opcode == "max.xorsign.abs.f16") {
                next(a); next(b); next(c);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float lhs = half_operand(state[tid], b, tid, threads);
                    float rhs = half_operand(state[tid], c, tid, threads);
                    const bool sign = std::signbit(lhs) != std::signbit(rhs);
                    lhs = std::fabs(lhs);
                    rhs = std::fabs(rhs);
                    float value = 0;
                    if (std::isnan(lhs) && std::isnan(rhs)) value = lhs;
                    else if (std::isnan(lhs)) value = rhs;
                    else if (std::isnan(rhs)) value = lhs;
                    else value = opcode == "min.xorsign.abs.f16" ? std::min(lhs, rhs) : std::max(lhs, rhs);
                    if (!std::isnan(value)) value = std::copysign(value, sign ? -1.0f : 1.0f);
                    state[tid].reg[a] = float_to_half(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "add.rn.bf16" || opcode == "sub.rn.bf16" || opcode == "mul.rn.bf16" ||
                       opcode == "fma.rn.bf16" ||
                       opcode == "min.bf16" || opcode == "max.bf16" || opcode == "neg.bf16" || opcode == "abs.bf16") {
                next(a); next(b);
                const bool unary = opcode == "neg.bf16" || opcode == "abs.bf16";
                std::string addend;
                if (!unary) next(c);
                if (opcode == "fma.rn.bf16") next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float lhs = bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads)));
                    float rhs = unary ? 0.0f : bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], c, tid, threads)));
                    if (abs_minmax && (opcode == "min.bf16" || opcode == "max.bf16")) {
                        lhs = std::fabs(lhs);
                        rhs = std::fabs(rhs);
                    }
                    float value = opcode == "add.rn.bf16" ? lhs + rhs :
                                  opcode == "sub.rn.bf16" ? lhs - rhs :
                                  opcode == "mul.rn.bf16" ? lhs * rhs :
                                  opcode == "fma.rn.bf16" ? lhs * rhs + bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], addend, tid, threads))) :
                                  opcode == "min.bf16" ? std::min(lhs, rhs) :
                                  opcode == "max.bf16" ? std::max(lhs, rhs) :
                                  opcode == "neg.bf16" ? -lhs : std::fabs(lhs);
                    state[tid].reg[a] = float_to_bf16(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "add.rn.bf16x2" || opcode == "sub.rn.bf16x2" || opcode == "mul.rn.bf16x2" ||
                       opcode == "fma.rn.bf16x2" || opcode == "min.bf16x2" || opcode == "max.bf16x2" ||
                       opcode == "neg.bf16x2" || opcode == "abs.bf16x2") {
                next(a); next(b);
                const bool unary = opcode == "neg.bf16x2" || opcode == "abs.bf16x2";
                std::string addend;
                if (!unary) next(c);
                if (opcode == "fma.rn.bf16x2") next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    auto rhs = unary ? 0u : static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                    auto third = addend.empty() ? 0u : static_cast<std::uint32_t>(operand(state[tid], addend, tid, threads));
                    std::uint32_t packed = 0;
                    for (unsigned half = 0; half < 2; ++half) {
                        float x = bf16_to_float(static_cast<std::uint16_t>(lhs >> (16 * half)));
                        float y = bf16_to_float(static_cast<std::uint16_t>(rhs >> (16 * half)));
                        float z = bf16_to_float(static_cast<std::uint16_t>(third >> (16 * half)));
                        float value = opcode == "add.rn.bf16x2" ? x + y :
                                      opcode == "sub.rn.bf16x2" ? x - y :
                                      opcode == "mul.rn.bf16x2" ? x * y :
                                      opcode == "fma.rn.bf16x2" ? x * y + z :
                                      opcode == "min.bf16x2" ? std::min(x, y) :
                                      opcode == "max.bf16x2" ? std::max(x, y) :
                                      opcode == "neg.bf16x2" ? -x : std::fabs(x);
                        packed |= static_cast<std::uint32_t>(float_to_bf16(value)) << (16 * half);
                    }
                    state[tid].reg[a] = packed;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "add.f16" || opcode == "add.rn.f16" || opcode == "sub.f16" || opcode == "sub.rn.f16" ||
                       opcode == "mul.f16" || opcode == "mul.rn.f16" || opcode == "min.f16" || opcode == "max.f16") {
                next(a); next(b); next(c);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float lhs = half_operand(state[tid], b, tid, threads);
                    float rhs = half_operand(state[tid], c, tid, threads);
                    if (abs_minmax && (opcode == "min.f16" || opcode == "max.f16")) {
                        lhs = std::fabs(lhs);
                        rhs = std::fabs(rhs);
                    }
                    float value = opcode.rfind("add.", 0) == 0 ? lhs + rhs :
                                  opcode.rfind("sub.", 0) == 0 ? lhs - rhs :
                                  opcode == "min.f16" ? ((nan_minmax && (std::isnan(lhs) || std::isnan(rhs))) ? std::numeric_limits<float>::quiet_NaN() : std::min(lhs, rhs)) :
                                  opcode == "max.f16" ? ((nan_minmax && (std::isnan(lhs) || std::isnan(rhs))) ? std::numeric_limits<float>::quiet_NaN() : std::max(lhs, rhs)) : lhs * rhs;
                    state[tid].reg[a] = float_to_half(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "mov.b8" || opcode == "mov.u8" || opcode == "mov.s8" ||
                       opcode == "add.u8" || opcode == "add.s8" || opcode == "sub.u8" || opcode == "sub.s8" ||
                       opcode == "mul.lo.u8" || opcode == "mul.lo.s8" || opcode == "mul.wide.u8" ||
                       opcode == "mul.wide.s8" || opcode == "mad.lo.u8" || opcode == "mad.lo.s8" ||
                       opcode == "min.u8" || opcode == "min.s8" || opcode == "max.u8" || opcode == "max.s8" ||
                       opcode == "and.b8" || opcode == "or.b8" || opcode == "xor.b8" || opcode == "not.b8" ||
                       opcode == "shl.b8" || opcode == "shr.u8" || opcode == "shr.s8" ||
                       opcode == "neg.s8" || opcode == "abs.s8" ||
                       opcode == "cvt.u8.u32" || opcode == "cvt.s8.s32" || opcode == "cvt.u8.s32" ||
                       opcode == "cvt.s8.u32" || opcode == "cvt.u32.u8" || opcode == "cvt.s32.s8" ||
                       opcode == "cvt.u32.s8" || opcode == "cvt.s32.u8" || opcode == "cvt.u8.u16" ||
                       opcode == "cvt.u16.u8" || opcode == "cvt.s16.s8" || opcode == "cvt.s8.s16") {
                next(a); next(b);
                const bool unary = opcode == "mov.b8" || opcode == "mov.u8" || opcode == "mov.s8" ||
                                   opcode == "not.b8" || opcode == "neg.s8" || opcode == "abs.s8" ||
                                   opcode.rfind("cvt.", 0) == 0;
                std::string c, addend;
                if (!unary) next(c);
                if (opcode == "mad.lo.u8" || opcode == "mad.lo.s8") next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto raw = operand(state[tid], b, tid, threads);
                    std::uint8_t lhs = static_cast<std::uint8_t>(raw);
                    std::uint8_t rhs = unary ? 0 : static_cast<std::uint8_t>(operand(state[tid], c, tid, threads));
                    std::uint8_t add = addend.empty() ? 0 : static_cast<std::uint8_t>(operand(state[tid], addend, tid, threads));
                    std::uint32_t result = lhs;
                    if (opcode == "add.u8" || opcode == "add.s8") result = static_cast<std::uint8_t>(lhs + rhs);
                    else if (opcode == "sub.u8" || opcode == "sub.s8") result = static_cast<std::uint8_t>(lhs - rhs);
                    else if (opcode == "mul.lo.u8" || opcode == "mul.lo.s8") result = static_cast<std::uint8_t>(lhs * rhs);
                    else if (opcode == "mad.lo.u8" || opcode == "mad.lo.s8")
                        result = static_cast<std::uint8_t>(lhs * rhs + add);
                    else if (opcode == "mul.wide.u8") result = static_cast<std::uint32_t>(lhs) * rhs;
                    else if (opcode == "mul.wide.s8")
                        result = static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int8_t>(lhs)) *
                                                            static_cast<std::int8_t>(rhs));
                    else if (opcode == "min.u8") result = std::min(lhs, rhs);
                    else if (opcode == "max.u8") result = std::max(lhs, rhs);
                    else if (opcode == "min.s8")
                        result = static_cast<std::uint8_t>(std::min(static_cast<std::int8_t>(lhs), static_cast<std::int8_t>(rhs)));
                    else if (opcode == "max.s8")
                        result = static_cast<std::uint8_t>(std::max(static_cast<std::int8_t>(lhs), static_cast<std::int8_t>(rhs)));
                    else if (opcode == "and.b8") result = lhs & rhs;
                    else if (opcode == "or.b8") result = lhs | rhs;
                    else if (opcode == "xor.b8") result = lhs ^ rhs;
                    else if (opcode == "not.b8") result = static_cast<std::uint8_t>(~lhs);
                    else if (opcode == "shl.b8") result = static_cast<std::uint8_t>(lhs << (rhs & 7u));
                    else if (opcode == "shr.u8") result = static_cast<std::uint8_t>(lhs >> (rhs & 7u));
                    else if (opcode == "shr.s8")
                        result = static_cast<std::uint8_t>(static_cast<std::int8_t>(lhs) >> (rhs & 7u));
                    else if (opcode == "neg.s8") result = static_cast<std::uint8_t>(-static_cast<std::int8_t>(lhs));
                    else if (opcode == "abs.s8") {
                        auto signed_lhs = static_cast<std::int8_t>(lhs);
                        result = static_cast<std::uint8_t>(signed_lhs < 0 ? -signed_lhs : signed_lhs);
                    } else if (opcode == "cvt.u32.u8" || opcode == "cvt.s32.u8" || opcode == "cvt.u16.u8") result = lhs;
                    else if (opcode == "cvt.s32.s8" || opcode == "cvt.u32.s8" || opcode == "cvt.s16.s8")
                        result = static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int8_t>(lhs)));
                    else if (opcode.rfind("cvt.", 0) == 0) {
                        if (sat_active && opcode.find(".s8.") != std::string::npos) {
                            auto signed_raw = static_cast<std::int64_t>(raw);
                            if (opcode.find(".s32") != std::string::npos || opcode.find(".s16") != std::string::npos)
                                signed_raw = static_cast<std::int32_t>(raw);
                            if (signed_raw > 127) signed_raw = 127;
                            if (signed_raw < -128) signed_raw = -128;
                            result = static_cast<std::uint8_t>(signed_raw);
                        } else if (sat_active) {
                            result = raw > 255u ? 255u : static_cast<std::uint8_t>(raw);
                            if (opcode.find(".s32") != std::string::npos && static_cast<std::int32_t>(raw) < 0) result = 0;
                        } else {
                            result = static_cast<std::uint8_t>(raw);
                        }
                    }
                    state[tid].reg[a] = result;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode.rfind("cvt.pack.", 0) == 0) {
                std::string convert;
                if (opcode.find(".u16.") != std::string::npos) convert = "u16";
                else if (opcode.find(".s16.") != std::string::npos) convert = "s16";
                else if (opcode.find(".u8.") != std::string::npos) convert = "u8";
                else if (opcode.find(".s8.") != std::string::npos) convert = "s8";
                else if (opcode.find(".u4.") != std::string::npos) convert = "u4";
                else if (opcode.find(".s4.") != std::string::npos) convert = "s4";
                else if (opcode.find(".u2.") != std::string::npos) convert = "u2";
                else if (opcode.find(".s2.") != std::string::npos) convert = "s2";
                else throw std::runtime_error("unsupported PTX instruction " + opcode);
                const bool wide = convert == "u16" || convert == "s16";
                const bool relu = opcode.find(".relu") != std::string::npos;
                next(a); next(b); next(c);
                std::string pack_src;
                if (!wide) next(pack_src);
                auto clamp_pack = [&](std::int64_t value) {
                    std::int64_t lo = 0, hi = 0;
                    if (convert == "u16") hi = 65535;
                    else if (convert == "s16") { lo = -32768; hi = 32767; }
                    else if (convert == "u8") hi = 255;
                    else if (convert == "s8") { lo = -128; hi = 127; }
                    else if (convert == "u4") hi = 15;
                    else if (convert == "s4") { lo = -8; hi = 7; }
                    else if (convert == "u2") hi = 3;
                    else { lo = -2; hi = 1; }
                    if (value < lo) value = lo;
                    if (value > hi) value = hi;
                    if (relu && value < 0) value = 0;
                    return value;
                };
                const unsigned size = convert == "u16" || convert == "s16" ? 16u :
                                      convert == "u8" || convert == "s8" ? 8u :
                                      convert == "u4" || convert == "s4" ? 4u : 2u;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto ta = clamp_pack(static_cast<std::int32_t>(operand(state[tid], b, tid, threads)));
                    auto tb = clamp_pack(static_cast<std::int32_t>(operand(state[tid], c, tid, threads)));
                    std::uint32_t mask = size == 16 ? 0xffffu : ((1u << size) - 1u);
                    std::uint32_t packed = (static_cast<std::uint32_t>(tb) & mask) |
                                           ((static_cast<std::uint32_t>(ta) & mask) << size);
                    if (!wide) {
                        auto src = static_cast<std::uint32_t>(operand(state[tid], pack_src, tid, threads));
                        packed |= (src & ((1u << (32u - 2u * size)) - 1u)) << (2u * size);
                    }
                    state[tid].reg[a] = packed;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!pack_src.empty() && pack_src[0] == '%') inst.src.push_back(reg_id(pack_src));
            } else if (opcode == "cvt.rzi.s8.f32" || opcode == "cvt.rni.s8.f32" ||
                       opcode == "cvt.rmi.s8.f32" || opcode == "cvt.rpi.s8.f32" ||
                       opcode == "cvt.rzi.u8.f32" || opcode == "cvt.rni.u8.f32" ||
                       opcode == "cvt.rmi.u8.f32" || opcode == "cvt.rpi.u8.f32" ||
                       opcode == "cvt.s8.f32" || opcode == "cvt.u8.f32") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    double value = float_operand(state[tid], b, tid, threads);
                    if (opcode.find(".rni.") != std::string::npos) value = nearest_even(value);
                    else if (opcode.find(".rmi.") != std::string::npos) value = std::floor(value);
                    else if (opcode.find(".rpi.") != std::string::npos) value = std::ceil(value);
                    else value = std::trunc(value);
                    if (opcode.find(".s8.") != std::string::npos) {
                        auto converted = trunc_to_s32(value);
                        if (converted > 127) converted = 127;
                        if (converted < -128) converted = -128;
                        state[tid].reg[a] = static_cast<std::uint32_t>(converted);
                    } else {
                        auto converted = trunc_to_u32(value);
                        if (converted > 255u) converted = 255u;
                        state[tid].reg[a] = converted;
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "cvt.rzi.s16.f32" || opcode == "cvt.rni.s16.f32" ||
                       opcode == "cvt.rmi.s16.f32" || opcode == "cvt.rpi.s16.f32" ||
                       opcode == "cvt.rzi.u16.f32" || opcode == "cvt.rni.u16.f32" ||
                       opcode == "cvt.rmi.u16.f32" || opcode == "cvt.rpi.u16.f32" ||
                       opcode == "cvt.s16.f32" || opcode == "cvt.u16.f32") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    double value = float_operand(state[tid], b, tid, threads);
                    if (opcode.find(".rni.") != std::string::npos) value = nearest_even(value);
                    else if (opcode.find(".rmi.") != std::string::npos) value = std::floor(value);
                    else if (opcode.find(".rpi.") != std::string::npos) value = std::ceil(value);
                    else value = std::trunc(value);
                    if (opcode.find(".s16.") != std::string::npos) {
                        auto converted = trunc_to_s32(value);
                        if (converted > 32767) converted = 32767;
                        if (converted < -32768) converted = -32768;
                        state[tid].reg[a] = static_cast<std::uint32_t>(converted);
                    } else {
                        auto converted = trunc_to_u32(value);
                        if (converted > 65535u) converted = 65535u;
                        state[tid].reg[a] = converted;
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "mov.b16" || opcode == "mov.u16" || opcode == "mov.s16" ||
                       opcode == "add.u16" || opcode == "add.s16" || opcode == "sub.u16" || opcode == "sub.s16" ||
                       opcode == "mul.lo.u16" || opcode == "mul.lo.s16" ||
                       opcode == "mul.wide.u16" ||
                       opcode == "mul.wide.s16" || opcode == "mad.wide.u16" || opcode == "mad.wide.s16" ||
                       opcode == "mad.lo.u16" || opcode == "mad.lo.s16" ||
                       opcode == "min.u16" || opcode == "min.s16" || opcode == "max.u16" || opcode == "max.s16" ||
                       opcode == "and.b16" || opcode == "or.b16" || opcode == "xor.b16" || opcode == "not.b16" ||
                       opcode == "shl.b16" || opcode == "shr.u16" || opcode == "shr.s16" ||
                       opcode == "neg.s16" || opcode == "abs.s16" ||
                       opcode == "cvt.u16.u32" || opcode == "cvt.s16.s32" || opcode == "cvt.u16.s32" ||
                       opcode == "cvt.s16.u32" || opcode == "cvt.u32.u16" || opcode == "cvt.s32.s16" ||
                       opcode == "cvt.u32.s16" || opcode == "cvt.s32.u16" || opcode == "cvt.u16.u64" ||
                       opcode == "cvt.s64.s16") {
                next(a); next(b);
                const bool unary = opcode == "mov.b16" || opcode == "mov.u16" || opcode == "mov.s16" ||
                                   opcode == "not.b16" || opcode == "neg.s16" || opcode == "abs.s16" ||
                                   opcode.rfind("cvt.", 0) == 0;
                std::string c, addend;
                if (!unary) next(c);
                if (opcode == "mad.lo.u16" || opcode == "mad.lo.s16" ||
                    opcode == "mad.wide.u16" || opcode == "mad.wide.s16") next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto raw = operand(state[tid], b, tid, threads);
                    std::uint16_t lhs = static_cast<std::uint16_t>(raw);
                    std::uint16_t rhs = unary ? 0 : static_cast<std::uint16_t>(operand(state[tid], c, tid, threads));
                    std::uint16_t add = addend.empty() ? 0 : static_cast<std::uint16_t>(operand(state[tid], addend, tid, threads));
                    std::uint32_t result = lhs;
                    if (opcode == "add.u16" || opcode == "add.s16") result = static_cast<std::uint16_t>(lhs + rhs);
                    else if (opcode == "sub.u16" || opcode == "sub.s16") result = static_cast<std::uint16_t>(lhs - rhs);
                    else if (opcode == "mul.lo.u16" || opcode == "mul.lo.s16") result = static_cast<std::uint16_t>(lhs * rhs);
                    else if (opcode == "mad.lo.u16" || opcode == "mad.lo.s16")
                        result = static_cast<std::uint16_t>(lhs * rhs + add);
                    else if (opcode == "mul.wide.u16") result = static_cast<std::uint32_t>(lhs) * rhs;
                    else if (opcode == "mul.wide.s16")
                        result = static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int16_t>(lhs)) *
                                                            static_cast<std::int16_t>(rhs));
                    else if (opcode == "mad.wide.u16")
                        result = static_cast<std::uint32_t>(lhs) * rhs +
                                 static_cast<std::uint32_t>(operand(state[tid], addend, tid, threads));
                    else if (opcode == "mad.wide.s16") {
                        auto product = static_cast<std::int32_t>(static_cast<std::int16_t>(lhs)) *
                                       static_cast<std::int16_t>(rhs);
                        result = static_cast<std::uint32_t>(
                            product + static_cast<std::int32_t>(operand(state[tid], addend, tid, threads)));
                    }
                    else if (opcode == "min.u16") result = std::min(lhs, rhs);
                    else if (opcode == "max.u16") result = std::max(lhs, rhs);
                    else if (opcode == "min.s16")
                        result = static_cast<std::uint16_t>(std::min(static_cast<std::int16_t>(lhs), static_cast<std::int16_t>(rhs)));
                    else if (opcode == "max.s16")
                        result = static_cast<std::uint16_t>(std::max(static_cast<std::int16_t>(lhs), static_cast<std::int16_t>(rhs)));
                    else if (opcode == "and.b16") result = lhs & rhs;
                    else if (opcode == "or.b16") result = lhs | rhs;
                    else if (opcode == "xor.b16") result = lhs ^ rhs;
                    else if (opcode == "not.b16") result = static_cast<std::uint16_t>(~lhs);
                    else if (opcode == "shl.b16") result = static_cast<std::uint16_t>(lhs << (rhs & 15u));
                    else if (opcode == "shr.u16") result = static_cast<std::uint16_t>(lhs >> (rhs & 15u));
                    else if (opcode == "shr.s16")
                        result = static_cast<std::uint16_t>(static_cast<std::int16_t>(lhs) >> (rhs & 15u));
                    else if (opcode == "neg.s16") result = static_cast<std::uint16_t>(-static_cast<std::int16_t>(lhs));
                    else if (opcode == "abs.s16") {
                        auto signed_lhs = static_cast<std::int16_t>(lhs);
                        result = static_cast<std::uint16_t>(signed_lhs < 0 ? -signed_lhs : signed_lhs);
                    } else if (opcode == "cvt.u32.u16" || opcode == "cvt.s32.u16") result = lhs;
                    else if (opcode == "cvt.s32.s16" || opcode == "cvt.u32.s16")
                        result = static_cast<std::uint32_t>(static_cast<std::int32_t>(static_cast<std::int16_t>(lhs)));
                    else if (opcode == "cvt.s64.s16") {
                        state[tid].reg[a] = static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int16_t>(lhs)));
                        continue;
                    } else if (opcode.rfind("cvt.", 0) == 0) {
                        if (sat_active && opcode.find(".s16.") != std::string::npos) {
                            auto signed_raw = static_cast<std::int32_t>(raw);
                            if (signed_raw > 32767) signed_raw = 32767;
                            if (signed_raw < -32768) signed_raw = -32768;
                            result = static_cast<std::uint16_t>(signed_raw);
                        } else if (sat_active) {
                            result = raw > 65535u ? 65535u : static_cast<std::uint16_t>(raw);
                            if (opcode.find(".s32") != std::string::npos && static_cast<std::int32_t>(raw) < 0) result = 0;
                        } else {
                            result = static_cast<std::uint16_t>(raw);
                        }
                    }
                    state[tid].reg[a] = result;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "mov.b32") {
                std::vector<std::string> pack_dest, pack_src;
                bool unpack = false, pack = false;
                next(a);
                if (!a.empty() && a.front() == '{') {
                    unpack = true;
                    std::string joined = a;
                    while (joined.find('}') == std::string::npos) {
                        std::string more;
                        next(more);
                        joined += " " + more;
                    }
                    for (char& ch : joined) if (ch == '{' || ch == '}' || ch == ',') ch = ' ';
                    std::istringstream parts(joined);
                    std::string item;
                    while (parts >> item) pack_dest.push_back(item);
                    next(b);
                } else {
                    next(b);
                    if (!b.empty() && b.front() == '{') {
                        pack = true;
                        std::string joined = b;
                        while (joined.find('}') == std::string::npos) {
                            std::string more;
                            next(more);
                            joined += " " + more;
                        }
                        for (char& ch : joined) if (ch == '{' || ch == '}' || ch == ',') ch = ' ';
                        std::istringstream parts(joined);
                        std::string item;
                        while (parts >> item) pack_src.push_back(item);
                    }
                }
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (unpack) {
                        auto bits = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                        if (pack_dest.size() < 2) throw std::runtime_error("invalid PTX mov operand");
                        if (pack_dest[0] != "_") state[tid].reg[pack_dest[0]] = bits & 0xffffu;
                        if (pack_dest[1] != "_") state[tid].reg[pack_dest[1]] = bits >> 16;
                    } else if (pack) {
                        if (pack_src.size() < 2) throw std::runtime_error("invalid PTX mov operand");
                        auto low = operand(state[tid], pack_src[0], tid, threads) & 0xffffu;
                        auto high = operand(state[tid], pack_src[1], tid, threads) & 0xffffu;
                        state[tid].reg[a] = static_cast<std::uint32_t>(low | (high << 16));
                    } else {
                        state[tid].reg[a] = operand(state[tid], b, tid, threads);
                    }
                }
                if (unpack) {
                    for (const auto& dest : pack_dest) if (dest != "_") inst.dest.push_back(reg_id(dest));
                } else {
                    inst.dest = {reg_id(a)};
                }
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
                for (const auto& src : pack_src) if (!src.empty() && src[0] == '%') inst.src.push_back(reg_id(src));
            } else if (opcode == "neg.f16x2" || opcode == "abs.f16x2") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto bits = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    std::uint32_t packed = 0;
                    for (unsigned half = 0; half < 2; ++half) {
                        float value = half_to_float(static_cast<std::uint16_t>(bits >> (16 * half)));
                        packed |= static_cast<std::uint32_t>(float_to_half(opcode == "neg.f16x2" ? -value : std::fabs(value))) << (16 * half);
                    }
                    state[tid].reg[a] = packed;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if ((opcode.rfind("setp.", 0) == 0 || opcode.rfind("set.", 0) == 0) &&
                       opcode.size() >= 6 && opcode.compare(opcode.size() - 6, 6, ".f16x2") == 0 &&
                       (opcode.find(".eq.") != std::string::npos || opcode.find(".ne.") != std::string::npos ||
                        opcode.find(".lt.") != std::string::npos || opcode.find(".le.") != std::string::npos ||
                        opcode.find(".gt.") != std::string::npos || opcode.find(".ge.") != std::string::npos)) {
                next(a); next(b); next(c);
                std::string second;
                auto split = a.find('|');
                if (opcode.rfind("setp.", 0) == 0) {
                    if (split == std::string::npos) throw std::runtime_error("invalid f16x2 predicate");
                    second = a.substr(split + 1);
                    a.resize(split);
                } else if (opcode.find(".u32.") == std::string::npos && opcode.find(".s32.") == std::string::npos &&
                           opcode.find(".f16x2.f16x2") == std::string::npos) {
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                }
                auto compare = [&](float lhs, float rhs) {
                    return opcode.find(".ge.") != std::string::npos ? lhs >= rhs :
                           opcode.find(".gt.") != std::string::npos ? lhs > rhs :
                           opcode.find(".lt.") != std::string::npos ? lhs < rhs :
                           opcode.find(".le.") != std::string::npos ? lhs <= rhs :
                           opcode.find(".ne.") != std::string::npos ? lhs != rhs : lhs == rhs;
                };
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    auto rhs = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                    bool low = compare(half_to_float(static_cast<std::uint16_t>(lhs)),
                                       half_to_float(static_cast<std::uint16_t>(rhs)));
                    bool high = compare(half_to_float(static_cast<std::uint16_t>(lhs >> 16)),
                                        half_to_float(static_cast<std::uint16_t>(rhs >> 16)));
                    if (opcode.rfind("setp.", 0) == 0) {
                        state[tid].reg[a] = low ? 1 : 0;
                        state[tid].reg[second] = high ? 1 : 0;
                    } else {
                        state[tid].reg[a] = (low ? 0xffffu : 0u) | (high ? 0xffff0000u : 0u);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!second.empty()) inst.dest.push_back(reg_id(second));
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "add.f16x2" || opcode == "add.rn.f16x2" || opcode == "sub.f16x2" || opcode == "sub.rn.f16x2" ||
                       opcode == "mul.f16x2" || opcode == "mul.rn.f16x2" || opcode == "min.f16x2" || opcode == "max.f16x2" ||
                       opcode == "fma.rn.f16x2") {
                next(a); next(b); next(c);
                std::string addend;
                if (opcode == "fma.rn.f16x2") next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    auto rhs = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                    auto third = addend.empty() ? 0u : static_cast<std::uint32_t>(operand(state[tid], addend, tid, threads));
                    std::uint32_t packed = 0;
                    for (unsigned half = 0; half < 2; ++half) {
                        float x = half_to_float(static_cast<std::uint16_t>(lhs >> (16 * half)));
                        float y = half_to_float(static_cast<std::uint16_t>(rhs >> (16 * half)));
                        float value = opcode.rfind("add.", 0) == 0 ? x + y :
                                      opcode.rfind("sub.", 0) == 0 ? x - y :
                                      opcode.rfind("mul.", 0) == 0 ? x * y :
                                      opcode == "min.f16x2" ? std::min(x, y) :
                                      opcode == "max.f16x2" ? std::max(x, y) :
                                      x * y + half_to_float(static_cast<std::uint16_t>(third >> (16 * half)));
                        packed |= static_cast<std::uint32_t>(float_to_half(value)) << (16 * half);
                    }
                    state[tid].reg[a] = packed;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "fma.rn.f16") {
                next(a); next(b); next(c);
                std::string addend;
                next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float value = half_operand(state[tid], b, tid, threads) * half_operand(state[tid], c, tid, threads) +
                                  half_operand(state[tid], addend, tid, threads);
                    state[tid].reg[a] = float_to_half(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "add.f32" || opcode == "sub.f32" || opcode == "mul.f32" || opcode == "div.f32" ||
                       opcode == "div.rn.f32" || opcode == "div.approx.f32" ||
                       opcode == "min.f32" || opcode == "max.f32") {
                next(a); next(b); next(c);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = float_operand(state[tid], b, tid, threads);
                    auto rhs = float_operand(state[tid], c, tid, threads);
                    RoundScope rounding(round_mode);
                    float value = opcode == "add.f32" ? lhs + rhs :
                                  opcode == "sub.f32" ? lhs - rhs :
                                  opcode == "mul.f32" ? lhs * rhs :
                                  opcode == "div.f32" || opcode == "div.rn.f32" || opcode == "div.approx.f32" ? lhs / rhs :
                                  opcode == "min.f32" ? ((nan_minmax && (std::isnan(lhs) || std::isnan(rhs))) ? std::numeric_limits<float>::quiet_NaN() : std::min(lhs, rhs)) :
                                  opcode == "max.f32" ? ((nan_minmax && (std::isnan(lhs) || std::isnan(rhs))) ? std::numeric_limits<float>::quiet_NaN() : std::max(lhs, rhs)) : lhs / rhs;
                    if (xorsign_minmax && (opcode == "min.f32" || opcode == "max.f32")) {
                        const bool sign = std::signbit(lhs) != std::signbit(rhs);
                        lhs = std::fabs(lhs);
                        rhs = std::fabs(rhs);
                        if (nan_minmax && (std::isnan(lhs) || std::isnan(rhs))) value = std::numeric_limits<float>::quiet_NaN();
                        else if (std::isnan(lhs) && std::isnan(rhs)) value = lhs;
                        else if (std::isnan(lhs)) value = rhs;
                        else if (std::isnan(rhs)) value = lhs;
                        else value = opcode == "min.f32" ? std::min(lhs, rhs) : std::max(lhs, rhs);
                        if (!std::isnan(value)) value = std::copysign(value, sign ? -1.0f : 1.0f);
                    }
                    if (abs_minmax && (opcode == "min.f32" || opcode == "max.f32") && !xorsign_minmax) {
                        lhs = std::fabs(lhs);
                        rhs = std::fabs(rhs);
                        if (nan_minmax && (std::isnan(lhs) || std::isnan(rhs))) value = std::numeric_limits<float>::quiet_NaN();
                        else if (std::isnan(lhs)) value = rhs;
                        else if (std::isnan(rhs)) value = lhs;
                        else value = opcode == "min.f32" ? std::min(lhs, rhs) : std::max(lhs, rhs);
                    }
                    if (sat_active) value = saturate_f32(value);
                    state[tid].reg[a] = float_bits(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "bfind.u32" || opcode == "bfind.s32" ||
                       opcode == "bfind.shiftamt.u32" || opcode == "bfind.shiftamt.s32" ||
                       opcode == "bmsk.clamp.b32" ||
                       opcode == "bmsk.wrap.b32" || opcode == "fns.b32") {
                next(a); next(b);
                std::string second, third;
                const bool find32 = opcode.rfind("bfind.", 0) == 0;
                if (!find32) next(second);
                if (opcode == "fns.b32") next(third);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (find32) {
                        auto value = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                        if (opcode.find(".s32") != std::string::npos && (value & 0x80000000u)) value = ~value;
                        if (!value) state[tid].reg[a] = 0xffffffffu;
                        else {
                            unsigned position = 31;
                            while ((value & 0x80000000u) == 0) {
                                value <<= 1;
                                --position;
                            }
                            state[tid].reg[a] = opcode.find(".shiftamt.") != std::string::npos ? 31u - position : position;
                        }
                    } else if (opcode == "bmsk.clamp.b32" || opcode == "bmsk.wrap.b32") {
                        unsigned position = static_cast<unsigned>(operand(state[tid], b, tid, threads));
                        unsigned length = static_cast<unsigned>(operand(state[tid], second, tid, threads));
                        if (opcode == "bmsk.wrap.b32") {
                            position &= 31u;
                            length &= 31u;
                        } else {
                            if (position > 32) position = 32;
                            if (length > 32) length = 32;
                        }
                        std::uint32_t mask = 0;
                        for (unsigned bit = 0; bit < length; ++bit) {
                            unsigned at = position + bit;
                            if (opcode == "bmsk.wrap.b32") at &= 31u;
                            if (at < 32) mask |= 1u << at;
                        }
                        state[tid].reg[a] = mask;
                    } else {
                        auto mask = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                        int base_bit = static_cast<int>(static_cast<std::uint32_t>(operand(state[tid], second, tid, threads)));
                        int offset = static_cast<int>(static_cast<std::uint32_t>(operand(state[tid], third, tid, threads)));
                        int found = -1;
                        int step = offset < 0 ? -1 : 1;
                        int remaining = offset < 0 ? -offset : offset;
                        if (remaining == 0) remaining = 1;
                        for (int bit = base_bit; bit >= 0 && bit < 32; bit += step) {
                            if ((mask >> bit) & 1u) {
                                --remaining;
                                if (remaining == 0) {
                                    found = bit;
                                    break;
                                }
                            }
                        }
                        state[tid].reg[a] = found < 0 ? 0xffffffffu : static_cast<unsigned>(found);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!second.empty() && second[0] == '%') inst.src.push_back(reg_id(second));
                if (!third.empty() && third[0] == '%') inst.src.push_back(reg_id(third));
            } else if (opcode == "clz.b64" || opcode == "popc.b64" || opcode == "brev.b64") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto value = operand(state[tid], b, tid, threads);
                    if (opcode == "clz.b64") {
                        unsigned zeros = 0;
                        if (!value) zeros = 64;
                        else while ((value & 0x8000000000000000ull) == 0) {
                            value <<= 1;
                            ++zeros;
                        }
                        state[tid].reg[a] = zeros;
                    } else if (opcode == "popc.b64") {
                        unsigned ones = 0;
                        for (; value; value &= value - 1) ++ones;
                        state[tid].reg[a] = ones;
                    } else {
                        std::uint64_t reversed = 0;
                        for (int bit = 0; bit < 64; ++bit)
                            reversed |= ((value >> bit) & 1ull) << (63 - bit);
                        state[tid].reg[a] = reversed;
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "bfind.u64" || opcode == "bfind.s64" ||
                       opcode == "bfind.shiftamt.u64" || opcode == "bfind.shiftamt.s64") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto value = operand(state[tid], b, tid, threads);
                    if (opcode.find(".s64") != std::string::npos && (value & 0x8000000000000000ull)) value = ~value;
                    if (!value) state[tid].reg[a] = 0xffffffffu;
                    else {
                        unsigned position = 63;
                        while ((value & 0x8000000000000000ull) == 0) {
                            value <<= 1;
                            --position;
                        }
                        state[tid].reg[a] = opcode.find(".shiftamt.") != std::string::npos ? 63u - position : position;
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "bfe.u64" || opcode == "bfe.s64" || opcode == "szext.clamp.u32" || opcode == "szext.wrap.u32" ||
                       opcode == "szext.clamp.s32" || opcode == "szext.wrap.s32" ||
                       opcode == "szext.clamp.b32" || opcode == "szext.wrap.b32") {
                next(a); next(b); next(c);
                std::string length_text;
                if (opcode == "bfe.u64" || opcode == "bfe.s64") next(length_text);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto value = operand(state[tid], b, tid, threads);
                    unsigned width = static_cast<unsigned>(operand(state[tid], c, tid, threads));
                    if (opcode == "bfe.u64" || opcode == "bfe.s64") {
                        unsigned start = width;
                        unsigned len = static_cast<unsigned>(operand(state[tid], length_text, tid, threads));
                        if (!len || start >= 64) state[tid].reg[a] = 0;
                        else {
                            unsigned take = std::min(len, 64u - start);
                            std::uint64_t mask = take == 64 ? ~0ull : ((1ull << take) - 1ull);
                            std::uint64_t bits = (value >> start) & mask;
                            if (opcode == "bfe.s64" && take < 64 && (bits & (1ull << (take - 1))))
                                bits |= ~mask;
                            state[tid].reg[a] = bits;
                        }
                    } else {
                        if (opcode.find(".wrap.") != std::string::npos) width &= 31u;
                        else if (width > 32) width = 32;
                        std::uint32_t source = static_cast<std::uint32_t>(value);
                        if (!width) state[tid].reg[a] = 0;
                        else if (width >= 32) state[tid].reg[a] = source;
                        else {
                            std::uint32_t mask = (1u << width) - 1u;
                            std::uint32_t bits = source & mask;
                            if (opcode.find(".s32") != std::string::npos && (bits & (1u << (width - 1))))
                                bits |= ~mask;
                            state[tid].reg[a] = bits;
                        }
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!length_text.empty() && length_text[0] == '%') inst.src.push_back(reg_id(length_text));
            } else if (opcode == "clz.b32" || opcode == "popc.b32" || opcode == "brev.b32" ||
                       opcode == "rcp.approx.f32" || opcode == "rcp.rn.f32" || opcode == "sqrt.rn.f32" || opcode == "sqrt.approx.f32" ||
                       opcode == "rsqrt.approx.f32" || opcode == "sin.approx.f32" || opcode == "cos.approx.f32" ||
                       opcode == "lg2.approx.f32" || opcode == "ex2.approx.f32" || opcode == "tanh.approx.f32") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode == "rcp.approx.f32" || opcode == "rcp.rn.f32" || opcode == "sqrt.rn.f32" || opcode == "sqrt.approx.f32" ||
                        opcode == "rsqrt.approx.f32" || opcode == "sin.approx.f32" || opcode == "cos.approx.f32" ||
                        opcode == "lg2.approx.f32" || opcode == "ex2.approx.f32" || opcode == "tanh.approx.f32") {
                        float value = float_operand(state[tid], b, tid, threads);
                        RoundScope rounding(round_mode);
                        float result = opcode == "rcp.approx.f32" || opcode == "rcp.rn.f32" ? 1.0f / value :
                                       opcode == "rsqrt.approx.f32" ? 1.0f / std::sqrt(value) :
                                       opcode == "sin.approx.f32" ? std::sin(value) :
                                       opcode == "cos.approx.f32" ? std::cos(value) :
                                       opcode == "lg2.approx.f32" ? std::log2(value) :
                                       opcode == "ex2.approx.f32" ? std::exp2(value) :
                                       opcode == "tanh.approx.f32" ? std::tanh(value) : std::sqrt(value);
                        state[tid].reg[a] = float_bits(result);
                    } else {
                        auto value = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                        if (opcode == "clz.b32") {
                            unsigned zeros = 0;
                            if (!value) zeros = 32;
                            else while ((value & 0x80000000u) == 0) {
                                value <<= 1;
                                ++zeros;
                            }
                            state[tid].reg[a] = zeros;
                        } else if (opcode == "popc.b32") {
                            unsigned ones = 0;
                            for (; value; value &= value - 1) ++ones;
                            state[tid].reg[a] = ones;
                        }
                        else {
                            std::uint32_t reversed = 0;
                            for (int bit = 0; bit < 32; ++bit)
                                reversed |= ((value >> bit) & 1u) << (31 - bit);
                            state[tid].reg[a] = reversed;
                        }
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "abs.f32" || opcode == "abs.s32" || opcode == "neg.s32" ||
                       opcode == "abs.s64" || opcode == "neg.s64" ||
                       opcode == "neg.f32" || opcode == "not.b32" || opcode == "not.b64") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode == "abs.f32")
                        state[tid].reg[a] = float_bits(std::fabs(float_operand(state[tid], b, tid, threads)));
                    else if (opcode == "neg.f32")
                        state[tid].reg[a] = float_bits(-float_operand(state[tid], b, tid, threads));
                    else if (opcode == "not.b32")
                        state[tid].reg[a] = ~static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    else if (opcode == "not.b64")
                        state[tid].reg[a] = ~operand(state[tid], b, tid, threads);
                    else if (opcode == "neg.s32") {
                        auto value = static_cast<std::int32_t>(operand(state[tid], b, tid, threads));
                        state[tid].reg[a] = static_cast<std::uint32_t>(-value);
                    } else if (opcode == "neg.s64") {
                        state[tid].reg[a] = 0 - operand(state[tid], b, tid, threads);
                    } else if (opcode == "abs.s64") {
                        auto value = operand(state[tid], b, tid, threads);
                        state[tid].reg[a] = static_cast<std::int64_t>(value) < 0 ? 0 - value : value;
                    } else {
                        auto value = static_cast<std::int32_t>(operand(state[tid], b, tid, threads));
                        state[tid].reg[a] = static_cast<std::uint32_t>(value < 0 ? -value : value);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%' && !special_reg(b)) inst.src.push_back(reg_id(b));
            } else if (opcode == "mad.f32" || opcode == "fma.rn.f32") {
                next(a); next(b); next(c);
                std::string addend;
                next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    RoundScope rounding(round_mode);
                    auto value = float_operand(state[tid], b, tid, threads) * float_operand(state[tid], c, tid, threads) +
                                 float_operand(state[tid], addend, tid, threads);
                    if (sat_active) value = saturate_f32(value);
                    state[tid].reg[a] = float_bits(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "mad.wide.u32" || opcode == "mad.wide.s32" || opcode == "bfe.u32" ||
                       opcode == "bfe.s32" || opcode == "prmt.b32" ||
                       opcode == "prmt.b32.f4e" || opcode == "prmt.b32.b4e" || opcode == "prmt.b32.rc8" ||
                       opcode == "prmt.b32.ecl" || opcode == "prmt.b32.ecr" || opcode == "prmt.b32.rc16" ||
                       opcode == "prmt.f4e.b32" || opcode == "prmt.b4e.b32" || opcode == "prmt.rc8.b32" ||
                       opcode == "prmt.ecl.b32" || opcode == "prmt.ecr.b32" || opcode == "prmt.rc16.b32") {
                next(a); next(b); next(c);
                std::string extra;
                next(extra);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = operand(state[tid], b, tid, threads);
                    auto rhs = operand(state[tid], c, tid, threads);
                    auto addend = operand(state[tid], extra, tid, threads);
                    if (opcode == "mad.wide.u32")
                        state[tid].reg[a] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(lhs)) *
                                            static_cast<std::uint32_t>(rhs) + addend;
                    else if (opcode == "mad.wide.s32")
                        state[tid].reg[a] = static_cast<std::uint64_t>(
                            static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) *
                            static_cast<std::int32_t>(rhs) + static_cast<std::int64_t>(addend));
                    else if (opcode == "bfe.u32" || opcode == "bfe.s32") {
                        unsigned start = static_cast<unsigned>(rhs);
                        unsigned len = static_cast<unsigned>(addend);
                        std::uint32_t value = static_cast<std::uint32_t>(lhs);
                        if (!len || start >= 32) state[tid].reg[a] = 0;
                        else {
                            unsigned width = std::min(len, 32u - start);
                            std::uint32_t mask = width == 32 ? 0xffffffffu : ((1u << width) - 1u);
                            std::uint32_t bits = (value >> start) & mask;
                            if (opcode == "bfe.s32" && width < 32 && (bits & (1u << (width - 1))))
                                bits |= ~mask;
                            state[tid].reg[a] = bits;
                        }
                    } else {
                        std::uint64_t source = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(rhs)) << 32) |
                                               static_cast<std::uint32_t>(lhs);
                        std::uint32_t control = static_cast<std::uint32_t>(addend);
                        static const unsigned tables[6][4][4] = {
                            {{0, 1, 2, 3}, {1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}},
                            {{0, 7, 6, 5}, {1, 0, 7, 6}, {2, 1, 0, 7}, {3, 2, 1, 0}},
                            {{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}},
                            {{0, 1, 2, 3}, {1, 1, 2, 3}, {2, 2, 2, 3}, {3, 3, 3, 3}},
                            {{0, 0, 0, 0}, {0, 1, 1, 1}, {0, 1, 2, 2}, {0, 1, 2, 3}},
                            {{0, 1, 0, 1}, {2, 3, 2, 3}, {0, 1, 0, 1}, {2, 3, 2, 3}},
                        };
                        int mode = -1;
                        if (opcode.find(".f4e") != std::string::npos) mode = 0;
                        else if (opcode.find(".b4e") != std::string::npos) mode = 1;
                        else if (opcode.find(".rc8") != std::string::npos) mode = 2;
                        else if (opcode.find(".ecl") != std::string::npos) mode = 3;
                        else if (opcode.find(".ecr") != std::string::npos) mode = 4;
                        else if (opcode.find(".rc16") != std::string::npos) mode = 5;
                        std::uint32_t result = 0;
                        for (int byte = 0; byte < 4; ++byte) {
                            unsigned select = mode < 0 ? ((control >> (4 * byte)) & 0xfu)
                                                       : tables[mode][control & 3u][byte];
                            unsigned value = static_cast<unsigned>((source >> (8 * (select & 7u))) & 0xffu);
                            if (mode < 0 && (select & 8u)) value = (value & 0x80u) ? 0xffu : 0u;
                            result |= value << (8 * byte);
                        }
                        state[tid].reg[a] = result;
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!extra.empty() && extra[0] == '%') inst.src.push_back(reg_id(extra));
            } else if (opcode == "bfi.b32" || opcode == "bfi.b64") {
                next(a); next(b); next(c);
                std::string start_text, len_text;
                next(start_text); next(len_text);
                const bool wide = opcode == "bfi.b64";
                const unsigned bits = wide ? 64u : 32u;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto insert = operand(state[tid], b, tid, threads);
                    auto base_value = operand(state[tid], c, tid, threads);
                    if (!wide) {
                        insert = static_cast<std::uint32_t>(insert);
                        base_value = static_cast<std::uint32_t>(base_value);
                    }
                    unsigned start = static_cast<unsigned>(operand(state[tid], start_text, tid, threads));
                    unsigned len = static_cast<unsigned>(operand(state[tid], len_text, tid, threads));
                    if (!len || start >= bits) state[tid].reg[a] = base_value;
                    else {
                        unsigned width = std::min(len, bits - start);
                        std::uint64_t mask = width == 64 ? ~0ull : ((1ull << width) - 1ull);
                        state[tid].reg[a] = (base_value & ~(mask << start)) | ((insert & mask) << start);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!start_text.empty() && start_text[0] == '%') inst.src.push_back(reg_id(start_text));
                if (!len_text.empty() && len_text[0] == '%') inst.src.push_back(reg_id(len_text));
            } else if (opcode == "mul24.lo.u32" || opcode == "mul24.hi.u32" ||
                       opcode == "mul24.lo.s32" || opcode == "mul24.hi.s32" ||
                       opcode == "mad24.lo.u32" || opcode == "mad24.hi.u32" ||
                       opcode == "mad24.lo.s32" || opcode == "mad24.hi.s32" ||
                       opcode == "mad24.lo.sat.s32" || opcode == "add.sat.s32" ||
                       opcode == "sub.sat.s32" || opcode == "mad.lo.sat.s32" ||
                       opcode == "add.sat.u32" || opcode == "sub.sat.u32" ||
                       opcode == "mad.lo.sat.u32" || opcode == "mad.hi.sat.s32") {
                next(a); next(b); next(c);
                std::string addend;
                if (opcode.rfind("mad", 0) == 0) next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = operand(state[tid], b, tid, threads);
                    auto rhs = operand(state[tid], c, tid, threads);
                    auto add = addend.empty() ? 0 : operand(state[tid], addend, tid, threads);
                    if (opcode == "add.sat.s32") {
                        auto sum = static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) +
                                   static_cast<std::int32_t>(rhs);
                        state[tid].reg[a] = static_cast<std::uint32_t>(sat_s32(sum));
                    } else if (opcode == "sub.sat.s32") {
                        auto diff = static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) -
                                    static_cast<std::int32_t>(rhs);
                        state[tid].reg[a] = static_cast<std::uint32_t>(sat_s32(diff));
                    } else if (opcode == "mad.lo.sat.s32") {
                        auto product = static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) *
                                       static_cast<std::int32_t>(rhs);
                        state[tid].reg[a] = static_cast<std::uint32_t>(
                            sat_s32(product + static_cast<std::int32_t>(add)));
                    } else if (opcode == "add.sat.u32") {
                        auto sum = static_cast<std::uint64_t>(static_cast<std::uint32_t>(lhs)) +
                                   static_cast<std::uint32_t>(rhs);
                        state[tid].reg[a] = sum > 0xffffffffu ? 0xffffffffu : static_cast<std::uint32_t>(sum);
                    } else if (opcode == "sub.sat.u32") {
                        auto left = static_cast<std::uint32_t>(lhs);
                        auto right = static_cast<std::uint32_t>(rhs);
                        state[tid].reg[a] = left < right ? 0u : left - right;
                    } else if (opcode == "mad.lo.sat.u32") {
                        auto product = static_cast<std::uint64_t>(static_cast<std::uint32_t>(lhs)) *
                                       static_cast<std::uint32_t>(rhs) + static_cast<std::uint32_t>(add);
                        state[tid].reg[a] = product > 0xffffffffu ? 0xffffffffu : static_cast<std::uint32_t>(product);
                    } else if (opcode == "mad.hi.sat.s32") {
                        auto product = static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) *
                                       static_cast<std::int32_t>(rhs);
                        auto high = static_cast<std::int64_t>(product >> 32);
                        state[tid].reg[a] = static_cast<std::uint32_t>(
                            sat_s32(high + static_cast<std::int32_t>(add)));
                    } else if (opcode.find(".s32") != std::string::npos) {
                        auto product = static_cast<std::int64_t>(signed_24(lhs)) * signed_24(rhs);
                        if (opcode.find(".hi.") != std::string::npos) product >>= 16;
                        else product = static_cast<std::int32_t>(product);
                        if (opcode.rfind("mad24.", 0) == 0)
                            product += static_cast<std::int32_t>(add);
                        if (opcode == "mad24.lo.sat.s32") product = sat_s32(product);
                        state[tid].reg[a] = static_cast<std::uint32_t>(static_cast<std::int32_t>(product));
                    } else {
                        auto product = static_cast<std::uint64_t>(lhs & 0x00ffffffu) * (rhs & 0x00ffffffu);
                        std::uint32_t result = opcode.find(".hi.") != std::string::npos
                                                   ? static_cast<std::uint32_t>(product >> 16)
                                                   : static_cast<std::uint32_t>(product);
                        if (opcode.rfind("mad24.", 0) == 0) result += static_cast<std::uint32_t>(add);
                        state[tid].reg[a] = result;
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "mad.lo.u32" || opcode == "mad.lo.s32" || opcode == "mad.hi.u32" ||
                       opcode == "mad.hi.s32" || opcode == "min.u32" || opcode == "max.u32" ||
                       opcode == "min.s32" || opcode == "max.s32" || opcode == "rem.u32" || opcode == "rem.s32" ||
                       opcode == "div.u32" || opcode == "div.s32" ||
                       opcode == "div.u64" || opcode == "div.s64" || opcode == "rem.u64" || opcode == "rem.s64" ||
                       opcode == "mad.lo.u64" || opcode == "mad.lo.s64" || opcode == "mad.hi.u64" ||
                       opcode == "mad.hi.s64") {
                next(a); next(b); next(c);
                std::string flag_pred = split_flag_dest(a);
                std::string addend;
                if (opcode == "mad.lo.u32" || opcode == "mad.lo.s32" || opcode == "mad.hi.u32" ||
                    opcode == "mad.hi.s32" || opcode == "mad.lo.u64" || opcode == "mad.lo.s64" ||
                    opcode == "mad.hi.u64" || opcode == "mad.hi.s64") next(addend);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = operand(state[tid], b, tid, threads);
                    auto rhs = operand(state[tid], c, tid, threads);
                    if (opcode == "mad.lo.u32" || opcode == "mad.lo.u64" || opcode == "mad.lo.s64")
                        state[tid].reg[a] = lhs * rhs + operand(state[tid], addend, tid, threads);
                    else if (opcode == "mad.hi.u64")
                        state[tid].reg[a] = mul_hi_u64(lhs, rhs) + operand(state[tid], addend, tid, threads);
                    else if (opcode == "mad.hi.s64")
                        state[tid].reg[a] = mul_hi_s64(static_cast<std::int64_t>(lhs), static_cast<std::int64_t>(rhs)) +
                                            operand(state[tid], addend, tid, threads);
                    else if (opcode == "mad.lo.s32") {
                        auto product = static_cast<std::int32_t>(lhs) * static_cast<std::int32_t>(rhs);
                        state[tid].reg[a] = static_cast<std::uint32_t>(product + static_cast<std::int32_t>(operand(state[tid], addend, tid, threads)));
                    } else if (opcode == "mad.hi.u32") {
                        auto product = static_cast<std::uint64_t>(static_cast<std::uint32_t>(lhs)) *
                                       static_cast<std::uint32_t>(rhs);
                        state[tid].reg[a] = static_cast<std::uint32_t>(product >> 32) +
                                            static_cast<std::uint32_t>(operand(state[tid], addend, tid, threads));
                    } else if (opcode == "mad.hi.s32") {
                        auto product = static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) *
                                       static_cast<std::int32_t>(rhs);
                        state[tid].reg[a] = static_cast<std::uint32_t>(static_cast<std::int32_t>(product >> 32) +
                                            static_cast<std::int32_t>(operand(state[tid], addend, tid, threads)));
                    } else if (opcode == "min.u32") state[tid].reg[a] = std::min(lhs, rhs);
                    else if (opcode == "max.u32") state[tid].reg[a] = std::max(lhs, rhs);
                    else if (opcode == "min.s32")
                        state[tid].reg[a] = static_cast<std::uint32_t>(std::min(static_cast<std::int32_t>(lhs), static_cast<std::int32_t>(rhs)));
                    else if (opcode == "max.s32")
                        state[tid].reg[a] = static_cast<std::uint32_t>(std::max(static_cast<std::int32_t>(lhs), static_cast<std::int32_t>(rhs)));
                    else if (opcode == "div.s32" || opcode == "rem.s32") {
                        auto divisor = static_cast<std::int32_t>(rhs);
                        if (!divisor) throw std::runtime_error("PTX division by zero");
                        auto quotient = static_cast<std::int32_t>(lhs) / divisor;
                        auto remainder = static_cast<std::int32_t>(lhs) % divisor;
                        state[tid].reg[a] = static_cast<std::uint32_t>(opcode == "div.s32" ? quotient : remainder);
                    } else if (opcode == "div.u32") {
                        if (!rhs) throw std::runtime_error("PTX division by zero");
                        state[tid].reg[a] = lhs / rhs;
                    } else if (opcode == "div.u64" || opcode == "rem.u64") {
                        if (!rhs) throw std::runtime_error("PTX division by zero");
                        state[tid].reg[a] = opcode == "div.u64" ? lhs / rhs : lhs % rhs;
                    } else if (opcode == "div.s64" || opcode == "rem.s64") {
                        auto divisor = static_cast<std::int64_t>(rhs);
                        if (!divisor) throw std::runtime_error("PTX division by zero");
                        auto dividend = static_cast<std::int64_t>(lhs);
                        if (dividend == std::numeric_limits<std::int64_t>::min() && divisor == -1) {
                            state[tid].reg[a] = opcode == "div.s64" ? lhs : 0;
                        } else {
                            auto quotient = dividend / divisor;
                            auto remainder = dividend % divisor;
                            state[tid].reg[a] = static_cast<std::uint64_t>(opcode == "div.s64" ? quotient : remainder);
                        }
                    } else {
                        if (!rhs) throw std::runtime_error("PTX remainder by zero");
                        state[tid].reg[a] = lhs % rhs;
                    }
                    if (!flag_pred.empty() && (opcode == "mad.lo.u32" || opcode == "mad.lo.s32" ||
                                               opcode == "mad.hi.u32" || opcode == "mad.hi.s32")) {
                        auto result = static_cast<std::uint32_t>(state[tid].reg[a]);
                        auto add = static_cast<std::uint32_t>(operand(state[tid], addend, tid, threads));
                        bool carry = false;
                        bool overflow = false;
                        if (opcode == "mad.lo.u32" || opcode == "mad.hi.u32") {
                            auto wide = static_cast<std::uint64_t>(static_cast<std::uint32_t>(lhs)) *
                                            static_cast<std::uint32_t>(rhs) + add;
                            carry = wide > 0xffffffffull;
                        } else {
                            auto wide = static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) *
                                            static_cast<std::int32_t>(rhs) + static_cast<std::int32_t>(add);
                            carry = static_cast<std::uint64_t>(wide) > 0xffffffffull;
                            overflow = wide > 2147483647ll || wide < -2147483648ll;
                        }
                        write_flags(tid, flag_pred, result, carry, overflow);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!flag_pred.empty()) inst.dest.push_back(reg_id(flag_pred));
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "add.cc.u32" || opcode == "addc.u32" || opcode == "addc.cc.u32" ||
                       opcode == "sub.cc.u32" || opcode == "subc.u32" || opcode == "subc.cc.u32" ||
                       opcode == "add.cc.u64" || opcode == "addc.u64" || opcode == "addc.cc.u64" ||
                       opcode == "sub.cc.u64" || opcode == "subc.u64" || opcode == "subc.cc.u64") {
                const bool wide64 = opcode.find("64") != std::string::npos;
                next(a); next(b); next(c);
                const bool subtract = opcode.rfind("sub", 0) == 0;
                const bool use_carry = opcode.find("addc", 0) == 0 || opcode.find("subc", 0) == 0;
                const bool write_carry = opcode.find(".cc.") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = operand(state[tid], b, tid, threads);
                    auto rhs = operand(state[tid], c, tid, threads);
                    std::uint64_t carry_in = use_carry && state[tid].carry ? 1u : 0u;
                    if (!wide64) {
                        lhs = static_cast<std::uint32_t>(lhs);
                        rhs = static_cast<std::uint32_t>(rhs);
                    }
                    if (!wide64) {
                        std::uint64_t wide = subtract ? lhs - rhs - carry_in : lhs + rhs + carry_in;
                        state[tid].reg[a] = static_cast<std::uint32_t>(wide);
                        if (write_carry && !subtract) state[tid].carry = wide > 0xffffffffull;
                        if (write_carry && subtract) state[tid].carry = lhs < rhs + carry_in;
                    } else if (subtract) {
                        state[tid].reg[a] = lhs - rhs - carry_in;
                        if (write_carry) state[tid].carry = lhs < rhs || (carry_in && lhs - rhs < carry_in);
                    } else {
                        auto sum = lhs + rhs;
                        bool carry = sum < lhs;
                        auto with_carry = sum + carry_in;
                        if (with_carry < sum) carry = true;
                        state[tid].reg[a] = with_carry;
                        if (write_carry) state[tid].carry = carry;
                    }
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "mad.cc.lo.u32" || opcode == "madc.lo.u32" || opcode == "madc.lo.cc.u32" ||
                       opcode == "mad.cc.hi.u32" || opcode == "madc.hi.u32" || opcode == "madc.hi.cc.u32" ||
                       opcode == "mad.cc.lo.s32" || opcode == "mad.cc.hi.s32" ||
                       opcode == "madc.lo.s32" || opcode == "madc.hi.s32" ||
                       opcode == "madc.lo.cc.s32" || opcode == "madc.hi.cc.s32") {
                next(a); next(b); next(c);
                std::string addend;
                next(addend);
                const bool high = opcode.find(".hi.") != std::string::npos;
                const bool use_carry = opcode.find("madc", 0) == 0;
                const bool write_carry = opcode.find(".cc.") != std::string::npos;
                const bool signed_mad = opcode.find(".s32") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto add = static_cast<std::uint32_t>(operand(state[tid], addend, tid, threads));
                    std::uint64_t carry_in = use_carry && state[tid].carry ? 1u : 0u;
                    std::uint64_t wide = 0;
                    if (signed_mad) {
                        auto product = static_cast<std::int64_t>(static_cast<std::int32_t>(operand(state[tid], b, tid, threads))) *
                                       static_cast<std::int32_t>(operand(state[tid], c, tid, threads));
                        auto part = high ? static_cast<std::uint32_t>(static_cast<std::uint64_t>(product) >> 32)
                                         : static_cast<std::uint32_t>(product);
                        wide = static_cast<std::uint64_t>(part) + add + carry_in;
                        state[tid].reg[a] = static_cast<std::uint32_t>(wide);
                    } else {
                        auto lhs = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                        auto rhs = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                        wide = static_cast<std::uint64_t>(lhs) * rhs + add + carry_in;
                        state[tid].reg[a] = high ? static_cast<std::uint32_t>(wide >> 32)
                                                 : static_cast<std::uint32_t>(wide);
                    }
                    if (write_carry) state[tid].carry = wide > 0xffffffffull;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
            } else if (opcode == "mul.wide.u32" || opcode == "mul.wide.s32" || opcode == "mul.lo.u32" || opcode == "mul.lo.s32" ||
                       opcode == "add.u64" || opcode == "add.u32" || opcode == "add.s32" || opcode == "add.s64" ||
                       opcode == "sub.u64" || opcode == "sub.u32" || opcode == "sub.s32" || opcode == "sub.s64" ||
                       opcode == "and.b32" || opcode == "or.b32" || opcode == "xor.b32" ||
                       opcode == "and.b64" || opcode == "or.b64" || opcode == "xor.b64" ||
                       opcode == "shl.b32" || opcode == "shr.u32" || opcode == "shr.s32" ||
                       opcode == "shl.b64" || opcode == "shr.u64" || opcode == "shr.s64" ||
                       opcode == "min.u64" || opcode == "max.u64" || opcode == "min.s64" || opcode == "max.s64" ||
                       opcode == "mul.lo.u64" || opcode == "mul.lo.s64" ||
                       opcode == "mul.hi.u32" || opcode == "mul.hi.s32" ||
                       opcode == "mul.hi.u64" || opcode == "mul.hi.s64") {
                next(a); next(b); next(c);
                std::string flag_pred = split_flag_dest(a);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = operand(state[tid], b, tid, threads);
                    auto rhs = operand(state[tid], c, tid, threads);
                    if (opcode == "mul.wide.u32")
                        state[tid].reg[a] = static_cast<std::uint64_t>(static_cast<std::uint32_t>(lhs)) *
                                            static_cast<std::uint32_t>(rhs);
                    else if (opcode == "mul.wide.s32")
                        state[tid].reg[a] = static_cast<std::uint64_t>(
                            static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) * static_cast<std::int32_t>(rhs));
                    else if (opcode == "mul.lo.u32") state[tid].reg[a] = lhs * rhs;
                    else if (opcode == "mul.lo.s32")
                        state[tid].reg[a] = static_cast<std::uint32_t>(static_cast<std::int32_t>(lhs) * static_cast<std::int32_t>(rhs));
                    else if (opcode == "sub.u64" || opcode == "sub.u32" || opcode == "sub.s64") state[tid].reg[a] = lhs - rhs;
                    else if (opcode == "sub.s32")
                        state[tid].reg[a] = static_cast<std::uint32_t>(static_cast<std::int32_t>(lhs) - static_cast<std::int32_t>(rhs));
                    else if (opcode == "add.s32")
                        state[tid].reg[a] = static_cast<std::uint32_t>(static_cast<std::int32_t>(lhs) + static_cast<std::int32_t>(rhs));
                    else if (opcode == "add.s64") state[tid].reg[a] = lhs + rhs;
                    else if (opcode == "and.b32" || opcode == "and.b64") state[tid].reg[a] = lhs & rhs;
                    else if (opcode == "or.b32" || opcode == "or.b64") state[tid].reg[a] = lhs | rhs;
                    else if (opcode == "xor.b32" || opcode == "xor.b64") state[tid].reg[a] = lhs ^ rhs;
                    else if (opcode == "shl.b32") state[tid].reg[a] = lhs << (rhs & 31u);
                    else if (opcode == "shr.u32") state[tid].reg[a] = static_cast<std::uint32_t>(lhs) >> (rhs & 31u);
                    else if (opcode == "shr.s32")
                        state[tid].reg[a] = static_cast<std::uint32_t>(static_cast<std::int32_t>(lhs) >> (rhs & 31u));
                    else if (opcode == "shl.b64") state[tid].reg[a] = lhs << (rhs & 63u);
                    else if (opcode == "shr.u64") state[tid].reg[a] = lhs >> (rhs & 63u);
                    else if (opcode == "shr.s64")
                        state[tid].reg[a] = static_cast<std::uint64_t>(static_cast<std::int64_t>(lhs) >> (rhs & 63u));
                    else if (opcode == "min.u64") state[tid].reg[a] = std::min(lhs, rhs);
                    else if (opcode == "max.u64") state[tid].reg[a] = std::max(lhs, rhs);
                    else if (opcode == "min.s64")
                        state[tid].reg[a] = static_cast<std::uint64_t>(std::min(static_cast<std::int64_t>(lhs), static_cast<std::int64_t>(rhs)));
                    else if (opcode == "max.s64")
                        state[tid].reg[a] = static_cast<std::uint64_t>(std::max(static_cast<std::int64_t>(lhs), static_cast<std::int64_t>(rhs)));
                    else if (opcode == "mul.lo.u64" || opcode == "mul.lo.s64") state[tid].reg[a] = lhs * rhs;
                    else if (opcode == "mul.hi.u64") state[tid].reg[a] = mul_hi_u64(lhs, rhs);
                    else if (opcode == "mul.hi.s64")
                        state[tid].reg[a] = mul_hi_s64(static_cast<std::int64_t>(lhs), static_cast<std::int64_t>(rhs));
                    else if (opcode == "mul.hi.u32")
                        state[tid].reg[a] = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(lhs)) *
                                             static_cast<std::uint32_t>(rhs)) >> 32;
                    else if (opcode == "mul.hi.s32") {
                        auto product = static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) *
                                       static_cast<std::int32_t>(rhs);
                        state[tid].reg[a] = static_cast<std::uint32_t>(product >> 32);
                    }
                    else state[tid].reg[a] = lhs + rhs;
                    if (!flag_pred.empty() && (opcode == "add.u32" || opcode == "add.s32" ||
                                               opcode == "sub.u32" || opcode == "sub.s32")) {
                        auto left = static_cast<std::uint32_t>(lhs);
                        auto right = static_cast<std::uint32_t>(rhs);
                        auto result = static_cast<std::uint32_t>(state[tid].reg[a]);
                        bool subtract = opcode.rfind("sub.", 0) == 0;
                        bool carry = subtract ? left < right : static_cast<std::uint64_t>(left) + right > 0xffffffffull;
                        bool overflow = false;
                        if (opcode == "add.s32" || opcode == "sub.s32") {
                            auto sl = static_cast<std::int32_t>(left);
                            auto sr = static_cast<std::int32_t>(right);
                            auto wide = subtract ? static_cast<std::int64_t>(sl) - sr
                                                 : static_cast<std::int64_t>(sl) + sr;
                            overflow = wide > 2147483647ll || wide < -2147483648ll;
                        }
                        write_flags(tid, flag_pred, result, carry, overflow);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!flag_pred.empty()) inst.dest.push_back(reg_id(flag_pred));
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "andn.b32" || opcode == "orn.b32" || opcode == "nandn.b32" || opcode == "norn.b32" ||
                       opcode == "andn.b64" || opcode == "orn.b64" || opcode == "nandn.b64" || opcode == "norn.b64") {
                next(a); next(b); next(c);
                const bool wide = opcode.find("64") != std::string::npos;
                const std::uint64_t mask = wide ? ~0ull : 0xffffffffull;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto lhs = operand(state[tid], b, tid, threads) & mask;
                    auto rhs = operand(state[tid], c, tid, threads) & mask;
                    std::uint64_t result = 0;
                    if (opcode.rfind("andn.", 0) == 0) result = lhs & ~rhs;
                    else if (opcode.rfind("orn.", 0) == 0) result = lhs | ~rhs;
                    else if (opcode.rfind("nandn.", 0) == 0) result = ~(lhs & ~rhs);
                    else result = ~lhs & rhs;
                    state[tid].reg[a] = result & mask;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "shf.l.clamp.b32" || opcode == "shf.l.wrap.b32" ||
                       opcode == "shf.r.clamp.b32" || opcode == "shf.r.wrap.b32") {
                next(a); next(b); next(c);
                std::string shift_text;
                next(shift_text);
                const bool left = opcode.find(".l.") != std::string::npos;
                const bool clamp = opcode.find(".clamp.") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto low = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    auto high = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                    auto amount = static_cast<std::uint32_t>(operand(state[tid], shift_text, tid, threads));
                    unsigned n = clamp ? std::min(amount, 32u) : (amount & 31u);
                    std::uint32_t result = 0;
                    if (left) {
                        if (n == 0) result = high;
                        else if (n == 32) result = low;
                        else result = (high << n) | (low >> (32 - n));
                    } else if (n == 0) result = low;
                    else if (n == 32) result = high;
                    else result = (high << (32 - n)) | (low >> n);
                    state[tid].reg[a] = result;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!shift_text.empty() && shift_text[0] == '%') inst.src.push_back(reg_id(shift_text));
            } else if (opcode == "shfl.idx.b32" || opcode == "shfl.up.b32" || opcode == "shfl.down.b32" ||
                       opcode == "shfl.bfly.b32" || opcode == "shfl.sync.idx.b32" || opcode == "shfl.sync.up.b32" ||
                       opcode == "shfl.sync.down.b32" || opcode == "shfl.sync.bfly.b32") {
                next(a); next(b); next(c);
                std::string clamp_text, mask_text;
                next(clamp_text);
                if (opcode.rfind("shfl.sync.", 0) == 0) next(mask_text);
                std::unordered_map<unsigned, std::uint64_t> incoming;
                for (unsigned tid : active) incoming[tid] = read_reg(state[tid], b);
                unsigned clamp = static_cast<unsigned>(operand(state[active.front()], clamp_text, active.front(), threads)) & 31u;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    unsigned lane = tid - base;
                    unsigned delta = static_cast<unsigned>(operand(state[tid], c, tid, threads));
                    unsigned source = lane;
                    if (opcode.find(".idx.") != std::string::npos) source = delta & 31u;
                    else if (opcode.find(".up.") != std::string::npos) source = lane >= delta ? lane - delta : lane;
                    else if (opcode.find(".down.") != std::string::npos) source = lane + delta;
                    else source = lane ^ delta;
                    unsigned source_tid = base + source;
                    bool valid = source <= clamp && source < lanes && incoming.count(source_tid);
                    state[tid].reg[a] = valid ? incoming[source_tid] : incoming[tid];
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "vote.ballot.b32" || opcode == "vote.any.pred" || opcode == "vote.all.pred" ||
                       opcode == "vote.sync.ballot.b32" || opcode == "vote.sync.any.pred" || opcode == "vote.sync.all.pred" ||
                       opcode == "vote.uni.ballot.b32" || opcode == "vote.uni.any.pred" || opcode == "vote.uni.all.pred" ||
                       opcode == "vote.sync.uni.pred") {
                next(a); next(b);
                std::string mask_text;
                std::uint32_t members = 0xffffffffu;
                if (opcode.rfind("vote.sync.", 0) == 0) {
                    next(mask_text);
                    members = static_cast<std::uint32_t>(operand(state[active.front()], mask_text, active.front(), threads));
                }
                bool negate = !b.empty() && b[0] == '!';
                std::string pred = negate ? b.substr(1) : b;
                std::uint32_t ballot = 0;
                bool any = false, all = true;
                for (unsigned tid : active) {
                    unsigned lane = tid - base;
                    if (((members >> lane) & 1u) == 0) continue;
                    bool value = read_reg(state[tid], pred) != 0;
                    if (negate) value = !value;
                    if (value) {
                        ballot |= 1u << lane;
                        any = true;
                    } else {
                        all = false;
                    }
                }
                for (unsigned tid : active) {
                    if (opcode == "vote.ballot.b32" || opcode == "vote.sync.ballot.b32" ||
                        opcode == "vote.uni.ballot.b32") state[tid].reg[a] = ballot;
                    else if (opcode == "vote.any.pred" || opcode == "vote.sync.any.pred" ||
                             opcode == "vote.uni.any.pred") state[tid].reg[a] = any ? 1 : 0;
                    else if (opcode == "vote.sync.uni.pred") state[tid].reg[a] = any == all ? 1 : 0;
                    else state[tid].reg[a] = all ? 1 : 0;
                }
                inst.dest = {reg_id(a)};
                inst.src.push_back(reg_id(pred));
            } else if (opcode == "elect.sync") {
                next(a); next(b);
                auto members = static_cast<std::uint32_t>(operand(state[active.front()], b, active.front(), threads));
                std::string pred_reg;
                std::string dest_reg = a;
                auto split = dest_reg.find('|');
                if (split != std::string::npos) {
                    pred_reg = dest_reg.substr(split + 1);
                    dest_reg.resize(split);
                }
                unsigned leader = 32;
                for (unsigned tid : active) {
                    unsigned lane = tid - base;
                    if (((members >> lane) & 1u) == 0) continue;
                    if (!enabled(tid)) continue;
                    if (lane < leader) leader = lane;
                }
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    unsigned lane = tid - base;
                    bool elected = leader < 32 && lane == leader && ((members >> lane) & 1u) != 0;
                    if (!dest_reg.empty() && dest_reg[0] == '%' && dest_reg != "_")
                        state[tid].reg[dest_reg] = leader < 32 ? leader : 0xffffffffu;
                    if (!pred_reg.empty() && pred_reg != "_")
                        state[tid].reg[pred_reg] = elected ? 1 : 0;
                }
                if (!dest_reg.empty() && dest_reg[0] == '%') inst.dest.push_back(reg_id(dest_reg));
                if (!pred_reg.empty() && pred_reg[0] == '%') inst.dest.push_back(reg_id(pred_reg));
            } else if (opcode == "match.any.sync.b32" || opcode == "match.all.sync.b32" ||
                       opcode == "match.any.sync.b64" || opcode == "match.all.sync.b64") {
                next(a); next(b);
                std::string mask_text;
                next(mask_text);
                auto members = static_cast<std::uint32_t>(operand(state[active.front()], mask_text, active.front(), threads));
                std::string value_reg = b;
                std::string pred_reg;
                auto split = a.find('|');
                if (split != std::string::npos) {
                    pred_reg = a.substr(split + 1);
                    a.resize(split);
                }
                for (unsigned tid : active) {
                    unsigned lane = tid - base;
                    if (((members >> lane) & 1u) == 0) continue;
                    auto value = operand(state[tid], value_reg, tid, threads);
                    std::uint32_t matched = 0;
                    bool all = true;
                    for (unsigned other : active) {
                        unsigned other_lane = other - base;
                        if (((members >> other_lane) & 1u) == 0) continue;
                        if (operand(state[other], value_reg, other, threads) == value) matched |= 1u << other_lane;
                        else all = false;
                    }
                    if (opcode == "match.any.sync.b32" || opcode == "match.any.sync.b64") state[tid].reg[a] = matched;
                    else {
                        state[tid].reg[a] = all ? members : 0;
                        if (!pred_reg.empty()) state[tid].reg[pred_reg] = all ? 1 : 0;
                    }
                }
                if (!a.empty() && a[0] == '%') inst.dest.push_back(reg_id(a));
                if (!pred_reg.empty()) inst.dest.push_back(reg_id(pred_reg));
                if (!value_reg.empty() && value_reg[0] == '%') inst.src.push_back(reg_id(value_reg));
            } else if (opcode == "redux.sync.add.f32") {
                next(a); next(b);
                std::string mask_text;
                next(mask_text);
                auto members = static_cast<std::uint32_t>(operand(state[active.front()], mask_text, active.front(), threads));
                float reduced = 0;
                for (unsigned tid : active) {
                    unsigned lane = tid - base;
                    if (((members >> lane) & 1u) == 0) continue;
                    reduced += float_operand(state[tid], b, tid, threads);
                }
                for (unsigned tid : active) state[tid].reg[a] = float_bits(reduced);
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "redux.sync.add.u32" || opcode == "redux.sync.min.u32" || opcode == "redux.sync.max.u32" ||
                       opcode == "redux.sync.add.s32" || opcode == "redux.sync.min.s32" || opcode == "redux.sync.max.s32" ||
                       opcode == "redux.sync.and.b32" || opcode == "redux.sync.or.b32" || opcode == "redux.sync.xor.b32") {
                next(a); next(b);
                std::string mask_text;
                next(mask_text);
                auto members = static_cast<std::uint32_t>(operand(state[active.front()], mask_text, active.front(), threads));
                bool started = false;
                std::uint32_t reduced = 0;
                for (unsigned tid : active) {
                    unsigned lane = tid - base;
                    if (((members >> lane) & 1u) == 0) continue;
                    auto value = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    if (!started) {
                        reduced = value;
                        started = true;
                    } else if (opcode == "redux.sync.add.u32" || opcode == "redux.sync.add.s32") reduced += value;
                    else if (opcode == "redux.sync.min.u32") reduced = std::min(reduced, value);
                    else if (opcode == "redux.sync.max.u32") reduced = std::max(reduced, value);
                    else if (opcode == "redux.sync.min.s32")
                        reduced = static_cast<std::uint32_t>(std::min(static_cast<std::int32_t>(reduced),
                                                                      static_cast<std::int32_t>(value)));
                    else if (opcode == "redux.sync.max.s32")
                        reduced = static_cast<std::uint32_t>(std::max(static_cast<std::int32_t>(reduced),
                                                                      static_cast<std::int32_t>(value)));
                    else if (opcode == "redux.sync.and.b32") reduced &= value;
                    else if (opcode == "redux.sync.or.b32") reduced |= value;
                    else reduced ^= value;
                }
                for (unsigned tid : active) state[tid].reg[a] = reduced;
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode.rfind("wmma.load.", 0) == 0 || opcode.rfind("wmma.store.", 0) == 0 ||
                       opcode.rfind("wmma.mma.", 0) == 0) {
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
            } else if (opcode.rfind("cp.async.mbarrier.arrive", 0) == 0) {
                for (const char* qualifier : {".shared::cta", ".shared"}) {
                    auto at = opcode.find(qualifier);
                    if (at != std::string::npos) opcode.erase(at, std::strlen(qualifier));
                }
                if (opcode != "cp.async.mbarrier.arrive.b64" &&
                    opcode != "cp.async.mbarrier.arrive.noinc.b64")
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                const bool noinc = opcode.find(".noinc.") != std::string::npos;
                std::string address_text;
                next(address_text);
                inst.kind = 'S';
                inst.width = 8;
                if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                    inst.src.push_back(reg_id(address_base(address_text)));
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto address = address_value(tid, address_text);
                    inst.addresses.push_back(address);
                    auto found = barriers.find(address);
                    if (found == barriers.end() || !found->second.valid)
                        throw std::runtime_error("mbarrier is not initialized");
                    auto& barrier = found->second;
                    if (!noinc) {
                        if (barrier.pending + 1 >= (1u << 20))
                            throw std::runtime_error("invalid mbarrier arrival count");
                        barrier.pending += 1;
                    }
                    if (barrier.pending == 0)
                        throw std::runtime_error("invalid mbarrier arrive count");
                    barrier.pending -= 1;
                    if (barrier.pending == 0 && barrier.tx == 0) {
                        barrier.phase += 1;
                        barrier.pending = barrier.expected;
                    }
                }
            } else if (opcode.rfind("cp.async.bulk.tensor.", 0) == 0) {
                const bool dims5 = opcode.find(".5d.") != std::string::npos;
                const bool dims4 = opcode.find(".4d.") != std::string::npos;
                const bool dims3 = opcode.find(".3d.") != std::string::npos;
                const bool dims2 = opcode.find(".2d.") != std::string::npos;
                const bool dims1 = opcode.find(".1d.") != std::string::npos;
                const bool bulk_group = opcode.find(".bulk_group") != std::string::npos;
                if ((!dims1 && !dims2 && !dims3 && !dims4 && !dims5) ||
                    (opcode.find(".mbarrier::complete_tx::bytes") == std::string::npos && !bulk_group))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::string destination, tensor_text, barrier_text;
                next(destination);
                next(tensor_text);
                while (tensor_text.find(']') == std::string::npos) {
                    std::string more;
                    next(more);
                    if (!tensor_text.empty() && tensor_text.back() != ',' && more.front() != ',') tensor_text += ",";
                    tensor_text += more;
                }
                if (!bulk_group) next(barrier_text);
                if (!tensor_text.empty() && tensor_text.front() == '[') tensor_text.erase(tensor_text.begin());
                if (!tensor_text.empty() && tensor_text.back() == ']') tensor_text.pop_back();
                auto comma = tensor_text.find(',');
                if (comma == std::string::npos) throw std::runtime_error("invalid tensor copy operand");
                std::string map_text = tensor_text.substr(0, comma);
                std::string coord_text = tensor_text.substr(comma + 1);
                if (!coord_text.empty() && coord_text.front() == '{') coord_text.erase(coord_text.begin());
                if (!coord_text.empty() && coord_text.back() == '}') coord_text.pop_back();
                std::vector<std::string> coords;
                std::string item;
                for (char ch : coord_text) {
                    if (ch == ',') {
                        if (!item.empty()) coords.push_back(item);
                        item.clear();
                    } else if (ch != ' ') item.push_back(ch);
                }
                if (!item.empty()) coords.push_back(item);
                if ((dims1 && coords.size() < 1) || (dims2 && coords.size() < 2) || (dims3 && coords.size() < 3) ||
                    (dims4 && coords.size() < 4) || (dims5 && coords.size() < 5))
                    throw std::runtime_error("invalid tensor coordinates");
                inst.kind = 'M';
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto map = operand(state[tid], map_text, tid, threads);
                    auto global = load_bytes(memory, map, 8, false, "PTX load from uninitialized address");
                    auto dim0 = static_cast<std::uint32_t>(load_bytes(memory, map + 8, 4, false, "PTX load from uninitialized address"));
                    auto dim1 = static_cast<std::uint32_t>(load_bytes(memory, map + 12, 4, false, "PTX load from uninitialized address"));
                    auto elem = static_cast<std::uint32_t>(load_bytes(memory, map + 16, 4, false, "PTX load from uninitialized address"));
                    auto pitch = static_cast<std::uint32_t>(load_bytes(memory, map + 20, 4, false, "PTX load from uninitialized address"));
                    auto box0 = static_cast<std::uint32_t>(load_bytes(memory, map + 24, 4, false, "PTX load from uninitialized address"));
                    auto box1 = (dims2 || dims3 || dims4 || dims5) ? static_cast<std::uint32_t>(load_bytes(memory, map + 28, 4, false, "PTX load from uninitialized address")) : 1u;
                    auto dim2 = (dims3 || dims4 || dims5) ? static_cast<std::uint32_t>(load_bytes(memory, map + 32, 4, false, "PTX load from uninitialized address")) : 1u;
                    auto box2 = (dims3 || dims4 || dims5) ? static_cast<std::uint32_t>(load_bytes(memory, map + 36, 4, false, "PTX load from uninitialized address")) : 1u;
                    auto dim3 = (dims4 || dims5) ? static_cast<std::uint32_t>(load_bytes(memory, map + 40, 4, false, "PTX load from uninitialized address")) : 1u;
                    auto box3 = (dims4 || dims5) ? static_cast<std::uint32_t>(load_bytes(memory, map + 44, 4, false, "PTX load from uninitialized address")) : 1u;
                    auto dim4 = dims5 ? static_cast<std::uint32_t>(load_bytes(memory, map + 48, 4, false, "PTX load from uninitialized address")) : 1u;
                    auto box4 = dims5 ? static_cast<std::uint32_t>(load_bytes(memory, map + 52, 4, false, "PTX load from uninitialized address")) : 1u;
                    if (!elem || !box0 || !box1 || !box2 || !box3 || !box4 || !dim0) throw std::runtime_error("invalid tensor map");
                    if (!pitch) pitch = dim0 * elem;
                    auto coord0 = static_cast<std::int32_t>(operand(state[tid], coords[0], tid, threads));
                    auto coord1 = (dims2 || dims3 || dims4 || dims5) ? static_cast<std::int32_t>(operand(state[tid], coords[1], tid, threads)) : 0;
                    auto coord2 = (dims3 || dims4 || dims5) ? static_cast<std::int32_t>(operand(state[tid], coords[2], tid, threads)) : 0;
                    auto coord3 = (dims4 || dims5) ? static_cast<std::int32_t>(operand(state[tid], coords[3], tid, threads)) : 0;
                    auto coord4 = dims5 ? static_cast<std::int32_t>(operand(state[tid], coords[4], tid, threads)) : 0;
                    auto shared_address = address_value(tid, destination);
                    std::uint32_t copied = 0;
                    auto plane = static_cast<std::uint64_t>(pitch) * (dim1 ? dim1 : 1u);
                    auto volume = plane * (dim2 ? dim2 : 1u);
                    auto hyper = volume * (dim3 ? dim3 : 1u);
                    for (std::uint32_t outer = 0; outer < box4; ++outer) {
                    for (std::uint32_t block = 0; block < box3; ++block) {
                    for (std::uint32_t slice = 0; slice < box2; ++slice) {
                        for (std::uint32_t row = 0; row < box1; ++row) {
                            for (std::uint32_t col = 0; col < box0; ++col) {
                                std::int32_t x = coord0 + static_cast<std::int32_t>(col);
                                std::int32_t y = coord1 + static_cast<std::int32_t>(row);
                                std::int32_t z = coord2 + static_cast<std::int32_t>(slice);
                                std::int32_t w = coord3 + static_cast<std::int32_t>(block);
                                std::int32_t v = coord4 + static_cast<std::int32_t>(outer);
                                std::uint64_t value = 0;
                                if (x >= 0 && y >= 0 && z >= 0 && w >= 0 && v >= 0 && static_cast<std::uint32_t>(x) < dim0 &&
                                    (!(dims2 || dims3 || dims4 || dims5) || static_cast<std::uint32_t>(y) < dim1) &&
                                    (!(dims3 || dims4 || dims5) || static_cast<std::uint32_t>(z) < dim2) &&
                                    (!(dims4 || dims5) || static_cast<std::uint32_t>(w) < dim3) &&
                                    (!dims5 || static_cast<std::uint32_t>(v) < dim4)) {
                                    auto source = global + static_cast<std::uint64_t>(v) * hyper +
                                                  static_cast<std::uint64_t>(w) * volume +
                                                  static_cast<std::uint64_t>(z) * plane +
                                                  static_cast<std::uint64_t>(y) * pitch + static_cast<std::uint64_t>(x) * elem;
                                    value = load_bytes(memory, source, elem, false, "PTX load from uninitialized address");
                                }
                                store_bytes(shared, shared_address + copied, value, elem);
                                copied += elem;
                            }
                        }
                    }
                    }
                    }
                    if (!bulk_group) {
                        auto barrier_address = address_value(tid, barrier_text);
                        auto found = barriers.find(barrier_address);
                        if (found == barriers.end() || !found->second.valid)
                            throw std::runtime_error("mbarrier is not initialized");
                        auto& barrier = found->second;
                        barrier.tx -= static_cast<std::int32_t>(copied);
                        if (barrier.pending == 0 && barrier.tx == 0) {
                            barrier.phase += 1;
                            barrier.pending = barrier.expected;
                        }
                    }
                    inst.width = copied;
                    inst.addresses.push_back(global);
                }
            } else if (opcode.rfind("tensormap.replace.", 0) == 0) {
                std::string map_text, value_text;
                next(map_text);
                next(value_text);
                std::uint64_t field = 0;
                unsigned width = 8;
                if (opcode.find(".global_address.") != std::string::npos) field = 0;
                else if (opcode.find(".rank.") != std::string::npos) { field = 32; width = 4; }
                else if (opcode.find(".box_dim.") != std::string::npos) { field = 24; width = 4; }
                else if (opcode.find(".global_dim.") != std::string::npos) { field = 8; width = 4; }
                else if (opcode.find(".element_stride.") != std::string::npos) { field = 36; width = 4; }
                else throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (opcode.find(".global_dim.") != std::string::npos || opcode.find(".box_dim.") != std::string::npos ||
                    opcode.find(".element_stride.") != std::string::npos) {
                    auto ordinal = opcode.find(".global_dim.") != std::string::npos ? opcode.find(".global_dim.") + 12 :
                                   opcode.find(".box_dim.") != std::string::npos ? opcode.find(".box_dim.") + 9 :
                                   opcode.find(".element_stride.") + 16;
                    if (ordinal < opcode.size() && opcode[ordinal] == '1') field += 4;
                }
                inst.kind = 'M';
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto map = map_text.size() >= 2 && map_text.front() == '[' ? address_value(tid, map_text)
                                                                              : operand(state[tid], map_text, tid, threads);
                    auto value = operand(state[tid], value_text, tid, threads);
                    store_bytes(memory, map + field, value, width);
                    inst.addresses.push_back(map + field);
                }
            } else if (opcode.rfind("tensormap.cp_fenceproxy.", 0) == 0) {
                std::string extra;
                while (in >> extra) {}
                inst.kind = 'A';
            } else if (opcode.rfind("clusterlaunchcontrol.try_cancel.", 0) == 0) {
                std::string destination, barrier_text;
                next(destination);
                next(barrier_text);
                inst.kind = 'S';
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto address = address_value(tid, destination);
                    store_bytes(shared, address, 0, 8);
                    store_bytes(shared, address + 8, 0, 8);
                }
            } else if (opcode.rfind("clusterlaunchcontrol.query_cancel.", 0) == 0) {
                std::string dest, source;
                next(dest);
                next(source);
                inst.kind = 'S';
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    state[tid].reg[dest] = 0;
                }
                inst.dest = {reg_id(dest)};
            } else if (opcode.rfind("alloca.", 0) == 0 || opcode.rfind("stacksave.", 0) == 0 ||
                       opcode.rfind("stackrestore.", 0) == 0) {
                std::string dest, size_text;
                next(dest);
                if (opcode.rfind("alloca.", 0) == 0) next(size_text);
                inst.kind = 'A';
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (opcode.rfind("alloca.", 0) == 0) {
                        auto size = operand(state[tid], size_text, tid, threads);
                        local_sp[tid] = (local_sp[tid] + 15) / 16 * 16;
                        state[tid].reg[dest] = local_sp[tid];
                        local_sp[tid] += size ? size : 1;
                        if (local_sp[tid] > local_next) local_next = local_sp[tid];
                    } else if (opcode.rfind("stacksave.", 0) == 0) {
                        state[tid].reg[dest] = local_sp[tid];
                    } else {
                        local_sp[tid] = operand(state[tid], dest, tid, threads);
                    }
                }
                if (opcode.rfind("stackrestore.", 0) != 0) inst.dest = {reg_id(dest)};
            } else if (opcode.rfind("cp.async.bulk", 0) == 0) {
                if (opcode.find(".prefetch.") != std::string::npos) {
                    std::string extra;
                    while (in >> extra) {}
                    inst.kind = 'A';
                } else if (opcode == "cp.async.bulk.commit_group" ||
                    opcode.rfind("cp.async.bulk.wait_group", 0) == 0) {
                    if (opcode != "cp.async.bulk.commit_group") {
                        std::string groups;
                        next(groups);
                        if (number(groups) > 64) throw std::runtime_error("invalid cp.async.bulk wait group");
                    }
                    inst.kind = opcode == "cp.async.bulk.commit_group" ? 'A' : 'B';
                } else {
                    if (opcode.find(".multicast") != std::string::npos ||
                        opcode.find(".cp_mask") != std::string::npos)
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    const bool to_shared = opcode.find(".shared::cta.global.") != std::string::npos ||
                                           opcode.find(".shared::cluster.global.") != std::string::npos;
                    const bool to_global = opcode.find(".global.shared::cta.") != std::string::npos;
                    const bool complete_tx = opcode.find(".mbarrier::complete_tx::bytes") != std::string::npos;
                    const bool bulk_group = opcode.find(".bulk_group") != std::string::npos;
                    if ((!to_shared && !to_global) || (to_shared && !complete_tx) || (to_global && !bulk_group))
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    std::string destination, source, size_text, barrier_text;
                    next(destination); next(source); next(size_text);
                    if (to_shared) next(barrier_text);
                    if (opcode.find(".L2::cache_hint") != std::string::npos) {
                        std::string policy;
                        next(policy);
                    }
                    inst.kind = 'M';
                    if (!address_base(destination).empty() && address_base(destination)[0] == '%')
                        inst.src.push_back(reg_id(address_base(destination)));
                    if (!address_base(source).empty() && address_base(source)[0] == '%')
                        inst.src.push_back(reg_id(address_base(source)));
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        auto destination_address = address_value(tid, destination);
                        auto source_address = address_value(tid, source);
                        auto size = static_cast<std::uint32_t>(operand(state[tid], size_text, tid, threads));
                        if (size == 0 || (size % 16) != 0)
                            throw std::runtime_error("invalid cp.async.bulk size");
                        if ((destination_address % 16) != 0 || (source_address % 16) != 0)
                            throw std::runtime_error("unaligned cp.async.bulk address");
                        inst.width = size;
                        inst.addresses.push_back(to_shared ? source_address : destination_address);
                        for (std::uint32_t offset = 0; offset < size; ++offset) {
                            if (to_shared) {
                                auto byte = load_bytes(memory, source_address + offset, 1, false,
                                                       "PTX load from uninitialized address");
                                store_bytes(shared, destination_address + offset, byte, 1);
                            } else {
                                auto byte = load_bytes(shared, source_address + offset, 1, false,
                                                       "PTX load from uninitialized address");
                                store_bytes(memory, destination_address + offset, byte, 1);
                            }
                        }
                        if (to_shared) {
                            auto barrier_address = address_value(tid, barrier_text);
                            auto found = barriers.find(barrier_address);
                            if (found == barriers.end() || !found->second.valid)
                                throw std::runtime_error("mbarrier is not initialized");
                            auto& barrier = found->second;
                            barrier.tx -= static_cast<std::int32_t>(size);
                            if (barrier.tx < -((1 << 20) - 1))
                                throw std::runtime_error("invalid mbarrier transaction count");
                            if (barrier.pending == 0 && barrier.tx == 0) {
                                barrier.phase += 1;
                                barrier.pending = barrier.expected;
                            }
                        }
                    }
                }
            } else {
                ptx_dispatch = 2;
            }
            }
            if (ptx_dispatch == 2) {
            if (opcode == "cp.async.commit_group" || opcode == "cp.async.wait_group" ||
                       opcode == "cp.async.wait_all") {
                if (opcode == "cp.async.wait_group") {
                    std::string groups;
                    next(groups);
                    if (number(groups) > 64) throw std::runtime_error("invalid cp.async wait group");
                }
                inst.kind = opcode == "cp.async.commit_group" ? 'A' : 'B';
            } else if (opcode.rfind("cp.async.", 0) == 0 && opcode.find(".shared.global") != std::string::npos) {
                std::string destination, source, size_text;
                next(destination); next(source); next(size_text);
                auto width = static_cast<unsigned>(number(size_text));
                if (width != 4 && width != 8 && width != 16)
                    throw std::runtime_error("invalid cp.async size");
                unsigned source_width = width;
                std::string extra;
                if (in >> extra) {
                    if (!extra.empty() && extra.back() == ',') extra.pop_back();
                    source_width = static_cast<unsigned>(number(extra));
                    if (source_width > width) throw std::runtime_error("invalid cp.async source size");
                }
                inst.kind = 'M';
                inst.width = width;
                if (!address_base(destination).empty() && address_base(destination)[0] == '%')
                    inst.src.push_back(reg_id(address_base(destination)));
                if (!address_base(source).empty() && address_base(source)[0] == '%')
                    inst.src.push_back(reg_id(address_base(source)));
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto shared_address = address_value(tid, destination);
                    auto global_address = address_value(tid, source);
                    inst.addresses.push_back(global_address);
                    for (unsigned offset = 0; offset < source_width; ++offset) {
                        auto byte = load_bytes(memory, global_address + offset, 1, false,
                                               "PTX load from uninitialized address");
                        store_bytes(shared, shared_address + offset, byte, 1);
                    }
                    for (unsigned offset = source_width; offset < width; ++offset)
                        store_bytes(shared, shared_address + offset, 0, 1);
                }
            } else if (opcode == "prefetch.global" || opcode.rfind("prefetch.global.", 0) == 0 ||
                       opcode == "prefetchu.L1" || opcode == "prefetchu.L2") {
                std::string address_text;
                next(address_text);
                inst.kind = 'M';
                inst.width = 4;
                if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                    inst.src.push_back(reg_id(address_base(address_text)));
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    inst.addresses.push_back(address_value(tid, address_text));
                }
            } else if (opcode == "movmatrix.sync.aligned.m8n8.trans.b16") {
                if (active.size() != 32 || threads % 32 != 0)
                    throw std::runtime_error("movmatrix requires a full warp");
                next(a); next(b);
                unsigned warp_base = active.front() - (active.front() % 32);
                std::uint16_t matrix[8][8] = {};
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned tid = warp_base + lane;
                    auto packed = static_cast<std::uint32_t>(read_reg(state[tid], b));
                    unsigned row = lane / 4;
                    unsigned col = 2 * (lane % 4);
                    matrix[row][col] = static_cast<std::uint16_t>(packed);
                    matrix[row][col + 1] = static_cast<std::uint16_t>(packed >> 16);
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned tid = warp_base + lane;
                    unsigned row = lane / 4;
                    unsigned col = 2 * (lane % 4);
                    std::uint32_t packed = matrix[col][row] | (static_cast<std::uint32_t>(matrix[col + 1][row]) << 16);
                    state[tid].reg[a] = packed;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode.rfind("ldmatrix.sync.aligned.m8n8.", 0) == 0 &&
                       opcode.find(".b16") != std::string::npos) {
                unsigned matrices = opcode.find(".x4") != std::string::npos ? 4 :
                                    opcode.find(".x2") != std::string::npos ? 2 :
                                    opcode.find(".x1") != std::string::npos ? 1 : 0;
                if (!matrices || (opcode.find(".shared") == std::string::npos && opcode.find(".b16") == std::string::npos))
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32 || threads % 32 != 0)
                    throw std::runtime_error("ldmatrix requires a full warp");
                std::vector<std::string> regs;
                std::string address_text;
                parse_list(regs);
                next(address_text);
                if (regs.size() != matrices) throw std::runtime_error("invalid ldmatrix destination");
                const bool transpose = opcode.find(".trans") != std::string::npos;
                inst.kind = 'S';
                inst.width = 16;
                if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                    inst.src.push_back(reg_id(address_base(address_text)));
                for (const auto& reg : regs) inst.dest.push_back(reg_id(reg));
                std::vector<std::uint64_t> row_address(matrices * 8);
                for (unsigned row = 0; row < matrices * 8; ++row) {
                    unsigned provider = active.front() - (active.front() % 32) + row;
                    row_address[row] = address_value(provider, address_text);
                    for (unsigned col = 0; col < 8; col += 4)
                        inst.addresses.push_back(row_address[row] + col * 2);
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned tid = active.front() - (active.front() % 32) + lane;
                    for (unsigned matrix = 0; matrix < matrices; ++matrix) {
                        unsigned row = lane / 4;
                        unsigned col = 2 * (lane % 4);
                        std::uint32_t packed = 0;
                        for (unsigned half = 0; half < 2; ++half) {
                            unsigned src_row = transpose ? col + half : row;
                            unsigned src_col = transpose ? row : col + half;
                            auto address = row_address[matrix * 8 + src_row] + src_col * 2;
                            auto bits = static_cast<std::uint32_t>(load_bytes(shared, address, 2, false,
                                                                              "PTX load from uninitialized address"));
                            packed |= bits << (16 * half);
                        }
                        state[tid].reg[regs[matrix]] = packed;
                    }
                }
            } else if (opcode.rfind("stmatrix.sync.aligned.m8n8.", 0) == 0 &&
                       opcode.find(".b16") != std::string::npos) {
                unsigned matrices = opcode.find(".x4") != std::string::npos ? 4 :
                                    opcode.find(".x2") != std::string::npos ? 2 :
                                    opcode.find(".x1") != std::string::npos ? 1 : 0;
                if (!matrices || opcode.find(".shared") == std::string::npos)
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                if (active.size() != 32 || threads % 32 != 0)
                    throw std::runtime_error("stmatrix requires a full warp");
                std::string address_text;
                std::vector<std::string> regs;
                next(address_text);
                parse_list(regs);
                if (regs.size() != matrices) throw std::runtime_error("invalid stmatrix source");
                const bool transpose = opcode.find(".trans") != std::string::npos;
                inst.kind = 'S';
                inst.width = 16;
                if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                    inst.src.push_back(reg_id(address_base(address_text)));
                for (const auto& reg : regs) inst.src.push_back(reg_id(reg));
                std::vector<std::uint64_t> row_address(matrices * 8);
                for (unsigned row = 0; row < matrices * 8; ++row) {
                    unsigned provider = active.front() - (active.front() % 32) + row;
                    row_address[row] = address_value(provider, address_text);
                    for (unsigned col = 0; col < 8; col += 4)
                        inst.addresses.push_back(row_address[row] + col * 2);
                }
                for (unsigned lane = 0; lane < 32; ++lane) {
                    unsigned tid = active.front() - (active.front() % 32) + lane;
                    for (unsigned matrix = 0; matrix < matrices; ++matrix) {
                        unsigned row = lane / 4;
                        unsigned col = 2 * (lane % 4);
                        auto packed = static_cast<std::uint32_t>(state[tid].reg[regs[matrix]]);
                        for (unsigned half = 0; half < 2; ++half) {
                            unsigned dst_row = transpose ? col + half : row;
                            unsigned dst_col = transpose ? row : col + half;
                            auto address = row_address[matrix * 8 + dst_row] + dst_col * 2;
                            store_bytes(shared, address, packed >> (16 * half), 2);
                        }
                    }
                }
            } else if (opcode.rfind("mma.sync.aligned.", 0) == 0 &&
                       opcode.find(".row.col.s32.b1.b1.s32.") != std::string::npos &&
                       (opcode.find(".m8n8k128.") != std::string::npos || opcode.find(".m16n8k128.") != std::string::npos ||
                        opcode.find(".m16n8k256.") != std::string::npos)) {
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
            } else if (opcode.rfind("ld.local.", 0) == 0 || opcode.rfind("st.local.", 0) == 0 ||
                       opcode.rfind("ld.global.", 0) == 0 || opcode.rfind("st.global.", 0) == 0 ||
                       opcode.rfind("ld.shared.", 0) == 0 || opcode.rfind("st.shared.", 0) == 0 ||
                       opcode.rfind("ld.const.", 0) == 0) {
                if (!memory_type_ok(opcode)) throw std::runtime_error("unsupported PTX instruction " + opcode);
                const bool load = opcode.rfind("ld.", 0) == 0;
                const bool local_space = opcode.find(".local.") != std::string::npos;
                const bool shared_space = opcode.find(".shared.") != std::string::npos;
                const bool const_space = opcode.find(".const.") != std::string::npos;
                const unsigned lanes_in_access = vector_lanes(opcode);
                const unsigned elem = element_width(opcode);
                std::vector<std::string> regs;
                std::string address_text;
                if (lanes_in_access > 1) {
                    if (load) {
                        parse_list(regs);
                        next(address_text);
                    } else {
                        next(address_text);
                        parse_list(regs);
                    }
                } else if (load) {
                    next(a); next(address_text);
                    regs.push_back(a);
                } else {
                    next(address_text); next(b);
                    regs.push_back(b);
                    std::string extra;
                    if (in >> extra) {}
                }
                if (regs.size() != lanes_in_access) throw std::runtime_error("invalid PTX vector operand");
                inst.kind = shared_space ? 'S' : const_space ? 'C' : 'M';
                inst.width = elem * lanes_in_access;
                if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                    inst.src.push_back(reg_id(address_base(address_text)));
                for (const auto& reg : regs) {
                    if (load) inst.dest.push_back(reg_id(reg));
                    else {
                        auto name = operand_register(reg);
                        if (!name.empty() && name[0] == '%') inst.src.push_back(reg_id(name));
                    }
                }
                auto& space = local_space ? local : shared_space ? shared : const_space ? constant : memory;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto address = address_value(tid, address_text);
                    auto key = local_space ? ((static_cast<std::uint64_t>(cta * threads + tid) << 32) | address) : address;
                    if (shared_space) {
                        for (unsigned off = 0; off < inst.width; off += 4) inst.addresses.push_back(address + off);
                    } else {
                        inst.addresses.push_back(key);
                    }
                    for (unsigned lane = 0; lane < lanes_in_access; ++lane) {
                        auto at = key + lane * elem;
                        if (load) {
                            state[tid].reg[regs[lane]] = load_bytes(
                                space, at, elem, signed_load(opcode),
                                local_space ? "PTX load from uninitialized local address"
                                            : "PTX load from uninitialized address");
                        } else {
                            auto value = operand(state[tid], regs[lane], tid, threads);
                            if (elem < 8) value = static_cast<std::uint32_t>(value) & ((elem == 4) ? 0xffffffffu : (elem == 2 ? 0xffffu : 0xffu));
                            store_bytes(space, at, value, elem);
                        }
                    }
                }
            } else if (opcode.rfind("atom.global.", 0) == 0 || opcode.rfind("atom.shared.", 0) == 0 ||
                       opcode.rfind("red.global.", 0) == 0 || opcode.rfind("red.shared.", 0) == 0) {
                const bool red = opcode.rfind("red.", 0) == 0;
                const bool cas = opcode.find(".cas.") != std::string::npos;
                const bool known = opcode.find(".add.") != std::string::npos || opcode.find(".exch.") != std::string::npos ||
                                   opcode.find(".min.") != std::string::npos || opcode.find(".max.") != std::string::npos ||
                                   opcode.find(".and.") != std::string::npos || opcode.find(".or.") != std::string::npos ||
                                   opcode.find(".xor.") != std::string::npos || opcode.find(".inc.") != std::string::npos ||
                                   opcode.find(".dec.") != std::string::npos || cas;
                if (!known || (red && cas)) throw std::runtime_error("unsupported PTX instruction " + opcode);
                next(a);
                std::string address_text, value_text, compare_text, dest;
                if (red || (!a.empty() && a.front() == '[')) {
                    address_text = a;
                    next(value_text);
                    if (cas) {
                        compare_text = value_text;
                        next(value_text);
                    }
                    if (red) {
                        std::string extra;
                        if (in >> extra) {
                            if (!extra.empty() && extra.back() == ',') extra.pop_back();
                        }
                    }
                } else {
                    dest = a;
                    next(address_text);
                    if (cas) next(compare_text);
                    next(value_text);
                }
                const bool local_atom = opcode.find(".shared.") != std::string::npos;
                const bool wide = opcode.find("64") != std::string::npos;
                const bool signed_minmax = opcode.find(".s32") != std::string::npos || opcode.find(".s64") != std::string::npos;
                inst.kind = local_atom ? 'S' : 'M';
                inst.width = wide ? 8 : 4;
                if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                    inst.src.push_back(reg_id(address_base(address_text)));
                if (cas) {
                    auto name = operand_register(compare_text);
                    if (!name.empty() && name[0] == '%') inst.src.push_back(reg_id(name));
                }
                {
                    auto name = operand_register(value_text);
                    if (!name.empty() && name[0] == '%') inst.src.push_back(reg_id(name));
                }
                if (!dest.empty()) inst.dest = {reg_id(dest)};
                auto& space = local_atom ? shared : memory;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto address = address_value(tid, address_text);
                    inst.addresses.push_back(address);
                    const unsigned width = wide ? 8 : 4;
                    auto old = load_bytes(space, address, width, false, "PTX atomic on uninitialized address");
                    auto value = operand(state[tid], value_text, tid, threads);
                    if (!wide) {
                        old = static_cast<std::uint32_t>(old);
                        value = static_cast<std::uint32_t>(value);
                    }
                    auto updated = old;
                    if (cas) {
                        auto compare = operand(state[tid], compare_text, tid, threads);
                        if (!wide) compare = static_cast<std::uint32_t>(compare);
                        if (old == compare) updated = value;
                    } else if (opcode.find(".add.") != std::string::npos && opcode.find(".f32") != std::string::npos) {
                        updated = float_bits(bits_float(old) + bits_float(value));
                    } else if (opcode.find(".add.") != std::string::npos && opcode.find(".f64") != std::string::npos) {
                        updated = double_bits(bits_double(old) + bits_double(value));
                    } else if (opcode.find(".add.") != std::string::npos) updated = old + value;
                    else if (opcode.find(".exch.") != std::string::npos) updated = value;
                    else if (opcode.find(".min.") != std::string::npos) {
                        if (signed_minmax && wide)
                            updated = static_cast<std::uint64_t>(std::min(static_cast<std::int64_t>(old), static_cast<std::int64_t>(value)));
                        else if (signed_minmax)
                            updated = static_cast<std::uint32_t>(std::min(static_cast<std::int32_t>(old), static_cast<std::int32_t>(value)));
                        else updated = std::min(old, value);
                    } else if (opcode.find(".max.") != std::string::npos) {
                        if (signed_minmax && wide)
                            updated = static_cast<std::uint64_t>(std::max(static_cast<std::int64_t>(old), static_cast<std::int64_t>(value)));
                        else if (signed_minmax)
                            updated = static_cast<std::uint32_t>(std::max(static_cast<std::int32_t>(old), static_cast<std::int32_t>(value)));
                        else updated = std::max(old, value);
                    }                     else if (opcode.find(".and.") != std::string::npos) updated = old & value;
                    else if (opcode.find(".or.") != std::string::npos) updated = old | value;
                    else if (opcode.find(".inc.") != std::string::npos) updated = old >= value ? 0 : old + 1;
                    else if (opcode.find(".dec.") != std::string::npos) updated = (old == 0 || old > value) ? value : old - 1;
                    else updated = old ^ value;
                    store_bytes(space, address, updated, width);
                    if (!dest.empty()) state[tid].reg[dest] = old;
                }
            } else if (opcode.rfind("mbarrier.", 0) == 0) {
                for (const char* qualifier : {".shared::cta", ".shared", ".cta", ".cluster", ".layout::v0"}) {
                    auto at = opcode.find(qualifier);
                    if (at != std::string::npos) opcode.erase(at, std::strlen(qualifier));
                }
                const bool init = opcode == "mbarrier.init.b64";
                const bool inval = opcode == "mbarrier.inval.b64";
                const bool arrive = opcode == "mbarrier.arrive.b64" || opcode == "mbarrier.arrive.noComplete.b64" ||
                                    opcode == "mbarrier.arrive.expect_tx.b64";
                const bool drop = opcode == "mbarrier.arrive_drop.b64" ||
                                  opcode == "mbarrier.arrive_drop.expect_tx.b64";
                const bool wait = opcode == "mbarrier.test_wait.b64" || opcode == "mbarrier.try_wait.b64" ||
                                  opcode == "mbarrier.test_wait.parity.b64" || opcode == "mbarrier.try_wait.parity.b64";
                const bool pending = opcode == "mbarrier.pending_count.b64";
                const bool expect_tx = opcode == "mbarrier.expect_tx.b64";
                const bool complete_tx = opcode == "mbarrier.complete_tx.b64";
                if (!init && !inval && !arrive && !drop && !wait && !pending && !expect_tx && !complete_tx)
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                const bool expect_arrive = opcode.find(".expect_tx.") != std::string::npos;
                const bool parity = opcode.find(".parity.") != std::string::npos;
                const bool no_complete = opcode.find(".noComplete.") != std::string::npos;
                auto barrier_at = [&](std::uint64_t address) -> Mbarrier& {
                    auto found = barriers.find(address);
                    if (found == barriers.end() || !found->second.valid)
                        throw std::runtime_error("mbarrier is not initialized");
                    return found->second;
                };
                auto complete_phase = [](Mbarrier& barrier) {
                    if (barrier.pending == 0 && barrier.tx == 0) {
                        barrier.phase += 1;
                        barrier.pending = barrier.expected;
                    }
                };
                auto add_tx = [](Mbarrier& barrier, std::int32_t delta) {
                    barrier.tx += delta;
                    if (barrier.tx > ((1 << 20) - 1) || barrier.tx < -((1 << 20) - 1))
                        throw std::runtime_error("invalid mbarrier transaction count");
                };
                if (pending) {
                    next(a); next(b);
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        state[tid].reg[a] = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    }
                    inst.dest = {reg_id(a)};
                    if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                } else if (init || inval) {
                    std::string address_text, count_text;
                    next(address_text);
                    if (init) next(count_text);
                    inst.kind = 'S';
                    inst.width = 8;
                    if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                        inst.src.push_back(reg_id(address_base(address_text)));
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        auto address = address_value(tid, address_text);
                        inst.addresses.push_back(address);
                        if (inval) {
                            barriers[address].valid = false;
                            continue;
                        }
                        auto count = static_cast<std::uint32_t>(operand(state[tid], count_text, tid, threads));
                        if (count == 0 || count >= (1u << 20))
                            throw std::runtime_error("invalid mbarrier arrival count");
                        barriers[address] = Mbarrier{true, count, count, 0, 0};
                    }
                } else if (expect_tx || complete_tx) {
                    std::string address_text, count_text;
                    next(address_text); next(count_text);
                    inst.kind = 'S';
                    inst.width = 8;
                    if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                        inst.src.push_back(reg_id(address_base(address_text)));
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        auto address = address_value(tid, address_text);
                        inst.addresses.push_back(address);
                        auto& barrier = barrier_at(address);
                        auto count = static_cast<std::int32_t>(operand(state[tid], count_text, tid, threads));
                        if (count <= 0) throw std::runtime_error("invalid mbarrier transaction count");
                        add_tx(barrier, complete_tx ? -count : count);
                        if (complete_tx) complete_phase(barrier);
                    }
                } else if (arrive || drop) {
                    std::string address_text, count_text;
                    next(a); next(address_text);
                    if (in >> count_text) {
                        if (!count_text.empty() && count_text.back() == ',') count_text.pop_back();
                    }
                    inst.kind = 'S';
                    inst.width = 8;
                    if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                        inst.src.push_back(reg_id(address_base(address_text)));
                    if (!a.empty() && a[0] == '%') inst.dest.push_back(reg_id(a));
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        auto address = address_value(tid, address_text);
                        inst.addresses.push_back(address);
                        auto& barrier = barrier_at(address);
                        std::uint32_t count = 1;
                        if (!count_text.empty() && !expect_arrive)
                            count = static_cast<std::uint32_t>(operand(state[tid], count_text, tid, threads));
                        if (expect_arrive) {
                            if (count_text.empty()) throw std::runtime_error("missing mbarrier transaction count");
                            auto tx_count = static_cast<std::int32_t>(operand(state[tid], count_text, tid, threads));
                            if (tx_count <= 0) throw std::runtime_error("invalid mbarrier transaction count");
                            add_tx(barrier, tx_count);
                        }
                        if (count == 0 || count > barrier.pending)
                            throw std::runtime_error("invalid mbarrier arrive count");
                        std::uint32_t phase_before = barrier.phase;
                        std::uint32_t pending_before = barrier.pending;
                        if (drop) {
                            if (count >= barrier.expected)
                                throw std::runtime_error("invalid mbarrier drop count");
                            barrier.expected -= count;
                        }
                        barrier.pending -= count;
                        if (no_complete && barrier.pending == 0 && barrier.tx == 0)
                            throw std::runtime_error("mbarrier.arrive.noComplete completed the phase");
                        complete_phase(barrier);
                        if (!a.empty() && a[0] == '%')
                            state[tid].reg[a] = (static_cast<std::uint64_t>(phase_before) << 32) | pending_before;
                    }
                } else {
                    std::string address_text, phase_text;
                    next(a); next(address_text); next(phase_text);
                    inst.kind = 'S';
                    inst.width = 8;
                    if (!address_base(address_text).empty() && address_base(address_text)[0] == '%')
                        inst.src.push_back(reg_id(address_base(address_text)));
                    if (!phase_text.empty() && phase_text[0] == '%') inst.src.push_back(reg_id(phase_text));
                    if (!a.empty() && a[0] == '%') inst.dest.push_back(reg_id(a));
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        auto address = address_value(tid, address_text);
                        inst.addresses.push_back(address);
                        auto& barrier = barrier_at(address);
                        auto phase_value = operand(state[tid], phase_text, tid, threads);
                        bool complete = false;
                        if (parity) complete = (barrier.phase & 1u) != (phase_value & 1u);
                        else complete = barrier.phase > static_cast<std::uint32_t>(phase_value >> 32);
                        if (!a.empty() && a[0] == '%') state[tid].reg[a] = complete ? 1 : 0;
                    }
                }
            } else if (opcode == "addp.u32" || opcode == "addp.s32" ||
                       opcode == "madp.lo.u32" || opcode == "madp.hi.u32" || opcode == "madp.wide.u32") {
                next(a); next(b); next(c);
                std::string flag_pred = split_flag_dest(a);
                std::string addend, carry_pred;
                if (opcode.rfind("madp.", 0) == 0) next(addend);
                next(carry_pred);
                const bool wide = opcode == "madp.wide.u32";
                const bool high = opcode == "madp.hi.u32";
                const bool mad = opcode.rfind("madp.", 0) == 0;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto carry_bits = operand(state[tid], carry_pred, tid, threads);
                    std::uint64_t carry_in = ((carry_bits & 4u) != 0 || carry_bits == 1u) ? 1u : 0u;
                    auto lhs = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    auto rhs = static_cast<std::uint32_t>(operand(state[tid], c, tid, threads));
                    std::uint64_t wide_result = 0;
                    if (mad) {
                        auto add = static_cast<std::uint32_t>(operand(state[tid], addend, tid, threads));
                        wide_result = static_cast<std::uint64_t>(lhs) * rhs + add + carry_in;
                    } else {
                        wide_result = static_cast<std::uint64_t>(lhs) + rhs + carry_in;
                    }
                    if (wide) state[tid].reg[a] = wide_result;
                    else state[tid].reg[a] = high ? static_cast<std::uint32_t>(wide_result >> 32)
                                                  : static_cast<std::uint32_t>(wide_result);
                    if (!flag_pred.empty()) {
                        auto result = static_cast<std::uint32_t>(state[tid].reg[a]);
                        bool carry = wide_result > 0xffffffffull;
                        bool overflow = false;
                        if (opcode == "addp.s32") {
                            auto wide_signed = static_cast<std::int64_t>(static_cast<std::int32_t>(lhs)) +
                                               static_cast<std::int32_t>(rhs) + static_cast<std::int64_t>(carry_in);
                            overflow = wide_signed > 2147483647ll || wide_signed < -2147483648ll;
                        }
                        write_flags(tid, flag_pred, result, carry, overflow);
                    }
                }
                inst.dest = {reg_id(a)};
                if (!flag_pred.empty()) inst.dest.push_back(reg_id(flag_pred));
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
                if (!addend.empty() && addend[0] == '%') inst.src.push_back(reg_id(addend));
                if (!carry_pred.empty() && carry_pred[0] == '%') inst.src.push_back(reg_id(carry_pred));
            } else if (opcode == "membar.cta" || opcode == "membar.gl" || opcode == "membar.sys" ||
                       opcode == "fence.sc.cta" || opcode == "fence.sc.gpu" || opcode == "fence.sc.sys" ||
                       opcode == "fence.acq_rel.cta" || opcode == "fence.acq_rel.gpu" ||
                       opcode == "fence.acq_rel.sys" || opcode == "fence.sc.cluster" ||
                       opcode == "membar.cluster") {
                inst.kind = 'A';
            } else if (opcode == "bar.cluster.arrive" || opcode == "bar.cluster.wait") {
                inst.barrier = 0;
                if (opcode == "bar.cluster.arrive") {
                    inst.kind = 'A';
                    signaled_barrier[w] = 1;
                    signaled_id[w] = 0;
                    for (unsigned tid : active)
                        if (!state[tid].done) tpc[tid] = pc + 1;
                    warps[w].insts.push_back(std::move(inst));
                    continue;
                }
                inst.kind = 'B';
                warps[w].insts.push_back(std::move(inst));
                at_barrier[w] = 1;
                barrier_id[w] = 0;
                continue;
            } else if (opcode == "bar.sync" || opcode == "bar.arrive" || opcode == "bar.red.popc.u32" ||
                       opcode == "bar.red.and.pred" || opcode == "bar.red.or.pred" ||
                       opcode == "bar.red.xor.pred") {
                std::string dest, pred, barrier_text;
                if (opcode == "bar.red.popc.u32" || opcode == "bar.red.and.pred" || opcode == "bar.red.or.pred" ||
                    opcode == "bar.red.xor.pred") {
                    next(dest); next(barrier_text); next(pred);
                } else {
                    next(barrier_text);
                }
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    unsigned tid = base + lane;
                    if (!state[tid].done && tpc[tid] != pc)
                        throw std::runtime_error("divergent PTX barrier");
                }
                inst.barrier = static_cast<unsigned>(number(barrier_text));
                if (opcode == "bar.arrive") {
                    inst.kind = 'A';
                    signaled_barrier[w] = 1;
                    signaled_id[w] = inst.barrier;
                    for (unsigned tid : active)
                        if (!state[tid].done) tpc[tid] = pc + 1;
                    warps[w].insts.push_back(std::move(inst));
                    continue;
                }
                inst.kind = 'B';
                if (opcode == "bar.red.popc.u32" || opcode == "bar.red.and.pred" || opcode == "bar.red.or.pred" ||
                    opcode == "bar.red.xor.pred") {
                    unsigned count = 0;
                    bool all = true, any = false, parity = false;
                    for (unsigned tid : active) {
                        if (read_reg(state[tid], pred)) {
                            ++count;
                            any = true;
                            parity = !parity;
                        } else {
                            all = false;
                        }
                    }
                    if (opcode == "bar.red.and.pred") red_count[w] = all ? 1u : 0u;
                    else if (opcode == "bar.red.or.pred") red_count[w] = any ? 1u : 0u;
                    else if (opcode == "bar.red.xor.pred") red_count[w] = parity ? 1u : 0u;
                    else red_count[w] = count;
                    red_dest[w] = dest;
                    inst.dest = {reg_id(dest)};
                    inst.src.push_back(reg_id(pred));
                }
                warps[w].insts.push_back(std::move(inst));
                at_barrier[w] = 1;
                barrier_id[w] = warps[w].insts.back().barrier;
                continue;
            } else if (opcode == "cvt.rn.satfinite.f16.f32" || opcode == "cvt.rn.satfinite.bf16.f32" ||
                       opcode == "cvt.rn.relu.satfinite.f16.f32" || opcode == "cvt.rn.relu.satfinite.bf16.f32") {
                next(a); next(b);
                const bool bf16 = opcode.find(".bf16.") != std::string::npos;
                const bool relu = opcode.find(".relu.") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float value = float_operand(state[tid], b, tid, threads);
                    if (relu && value < 0) value = 0;
                    std::uint16_t narrowed = bf16 ? float_to_bf16(value) : float_to_half(value);
                    const std::uint16_t inf = bf16 ? 0x7f80u : 0x7c00u;
                    const std::uint16_t max_finite = bf16 ? 0x7f7fu : 0x7bffu;
                    if (!std::isnan(value) && (narrowed & 0x7fffu) == inf)
                        narrowed = static_cast<std::uint16_t>((narrowed & 0x8000u) | max_finite);
                    state[tid].reg[a] = narrowed;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "cvt.rn.f16x2.s32" || opcode == "cvt.rn.f16x2.u32") {
                next(a); next(b); next(c);
                const bool signed_src = opcode.find(".s32") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float hi = signed_src ? static_cast<float>(static_cast<std::int32_t>(operand(state[tid], b, tid, threads)))
                                          : static_cast<float>(static_cast<std::uint32_t>(operand(state[tid], b, tid, threads)));
                    float lo = signed_src ? static_cast<float>(static_cast<std::int32_t>(operand(state[tid], c, tid, threads)))
                                          : static_cast<float>(static_cast<std::uint32_t>(operand(state[tid], c, tid, threads)));
                    state[tid].reg[a] = (static_cast<std::uint32_t>(float_to_half(hi)) << 16) | float_to_half(lo);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "ex2.approx.f16x2" || opcode == "lg2.approx.f16x2" || opcode == "tanh.approx.f16x2") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto bits = static_cast<std::uint32_t>(operand(state[tid], b, tid, threads));
                    std::uint32_t packed = 0;
                    for (unsigned half = 0; half < 2; ++half) {
                        float value = half_to_float(static_cast<std::uint16_t>(bits >> (16 * half)));
                        float result = opcode == "ex2.approx.f16x2" ? std::exp2(value) :
                                       opcode == "lg2.approx.f16x2" ? std::log2(value) : std::tanh(value);
                        packed |= static_cast<std::uint32_t>(float_to_half(result)) << (16 * half);
                    }
                    state[tid].reg[a] = packed;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode.rfind("createpolicy.", 0) == 0 || opcode.rfind("discard.", 0) == 0 ||
                       opcode.rfind("applypriority.", 0) == 0 || opcode.rfind("griddepcontrol.", 0) == 0 ||
                       opcode.rfind("setmaxnreg.", 0) == 0 || opcode.rfind("cp.async.bulk.prefetch.", 0) == 0 ||
                       opcode.rfind("fence.proxy.", 0) == 0 || opcode.rfind("fence.mbarrier_init", 0) == 0) {
                std::string extra;
                std::string dest;
                if (opcode.rfind("createpolicy.", 0) == 0) next(dest);
                while (in >> extra) {}
                if (!dest.empty()) {
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        state[tid].reg[dest] = 0;
                    }
                    inst.dest = {reg_id(dest)};
                }
                inst.kind = 'A';
            } else if (opcode.rfind("mapa.", 0) == 0) {
                std::string rank;
                next(a); next(b); next(rank);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    state[tid].reg[a] = operand(state[tid], b, tid, threads);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode.rfind("getctarank.", 0) == 0) {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    state[tid].reg[a] = 0;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "mov.b128") {
                next(a);
                std::vector<std::string> pack_dest, pack_src;
                auto read_pair = [&](std::string first, std::vector<std::string>& out) {
                    if (first.empty() || first.front() != '{') throw std::runtime_error("invalid PTX mov operand");
                    std::string joined = first;
                    while (joined.find('}') == std::string::npos) {
                        std::string more;
                        next(more);
                        joined += " " + more;
                    }
                    for (char& ch : joined) if (ch == '{' || ch == '}' || ch == ',') ch = ' ';
                    std::istringstream parts(joined);
                    std::string item;
                    while (parts >> item) out.push_back(item);
                    if (out.size() < 2) throw std::runtime_error("invalid PTX mov operand");
                };
                const bool unpack = !a.empty() && a.front() == '{';
                if (unpack) {
                    read_pair(a, pack_dest);
                    next(b);
                    read_pair(b, pack_src);
                } else {
                    next(b);
                    read_pair(b, pack_src);
                    read_pair(a, pack_dest);
                }
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (pack_dest[0] != "_") state[tid].reg[pack_dest[0]] = operand(state[tid], pack_src[0], tid, threads);
                    if (pack_dest[1] != "_") state[tid].reg[pack_dest[1]] = operand(state[tid], pack_src[1], tid, threads);
                }
                for (const auto& dest : pack_dest) if (dest != "_") inst.dest.push_back(reg_id(dest));
            } else if (opcode.rfind("multimem.", 0) == 0) {
                const bool load = opcode.find(".ld_reduce.") != std::string::npos;
                const bool store = opcode.find(".st.") != std::string::npos;
                const bool reduce = opcode.find(".red.") != std::string::npos;
                if (!load && !store && !reduce) throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::string address_text, value_text;
                if (load) {
                    next(a);
                    next(address_text);
                } else if (store) {
                    next(address_text);
                    next(value_text);
                } else {
                    next(address_text);
                    next(value_text);
                }
                const unsigned width = opcode.find("64") != std::string::npos ? 8u :
                                       opcode.find("16") != std::string::npos ? 2u : 4u;
                inst.kind = 'M';
                inst.width = width;
                if (load) inst.dest = {reg_id(a)};
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto address = address_value(tid, address_text);
                    inst.addresses.push_back(address);
                    if (load) {
                        state[tid].reg[a] = load_bytes(memory, address, width, opcode.find(".s32") != std::string::npos,
                                                       "PTX load from uninitialized address");
                    } else if (store) {
                        store_bytes(memory, address, operand(state[tid], value_text, tid, threads), width);
                    } else {
                        auto old = load_bytes(memory, address, width, false, "PTX load from uninitialized address");
                        auto value = operand(state[tid], value_text, tid, threads);
                        std::uint64_t result = old;
                        if (opcode.find(".add.") != std::string::npos) result = old + value;
                        else if (opcode.find(".min.") != std::string::npos) result = std::min(old, value);
                        else if (opcode.find(".max.") != std::string::npos) result = std::max(old, value);
                        else if (opcode.find(".and.") != std::string::npos) result = old & value;
                        else if (opcode.find(".or.") != std::string::npos) result = old | value;
                        else if (opcode.find(".xor.") != std::string::npos) result = old ^ value;
                        else throw std::runtime_error("unsupported PTX instruction " + opcode);
                        store_bytes(memory, address, result, width);
                    }
                }
            } else if (opcode == "cvt.rz.bf16.f32" || opcode == "cvt.rp.bf16.f32" || opcode == "cvt.rm.bf16.f32") {
                next(a); next(b);
                char mode = opcode == "cvt.rz.bf16.f32" ? 'z' : opcode == "cvt.rp.bf16.f32" ? 'p' : 'm';
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    state[tid].reg[a] = float_to_bf16_directed(float_operand(state[tid], b, tid, threads), mode);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "cvt.rn.bf16x2.s32" || opcode == "cvt.rn.bf16x2.u32") {
                next(a); next(b); next(c);
                const bool signed_src = opcode.find(".s32") != std::string::npos;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float hi = signed_src ? static_cast<float>(static_cast<std::int32_t>(operand(state[tid], b, tid, threads)))
                                          : static_cast<float>(static_cast<std::uint32_t>(operand(state[tid], b, tid, threads)));
                    float lo = signed_src ? static_cast<float>(static_cast<std::int32_t>(operand(state[tid], c, tid, threads)))
                                          : static_cast<float>(static_cast<std::uint32_t>(operand(state[tid], c, tid, threads)));
                    state[tid].reg[a] = (static_cast<std::uint32_t>(float_to_bf16(hi)) << 16) | float_to_bf16(lo);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "min.xorsign.abs.bf16" || opcode == "max.xorsign.abs.bf16" ||
                       opcode == "min.NaN.bf16" || opcode == "max.NaN.bf16") {
                next(a); next(b); next(c);
                const bool xorsign = opcode.find(".xorsign.") != std::string::npos;
                const bool nan_mode = opcode.find(".NaN.") != std::string::npos;
                const bool minimum = opcode.rfind("min.", 0) == 0;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float lhs = bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads)));
                    float rhs = bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], c, tid, threads)));
                    float value = 0;
                    if (xorsign) {
                        const bool sign = std::signbit(lhs) != std::signbit(rhs);
                        lhs = std::fabs(lhs);
                        rhs = std::fabs(rhs);
                        if (std::isnan(lhs) && std::isnan(rhs)) value = lhs;
                        else if (std::isnan(lhs)) value = rhs;
                        else if (std::isnan(rhs)) value = lhs;
                        else value = minimum ? std::min(lhs, rhs) : std::max(lhs, rhs);
                        if (!std::isnan(value)) value = std::copysign(value, sign ? -1.0f : 1.0f);
                    } else if (nan_mode && (std::isnan(lhs) || std::isnan(rhs))) {
                        value = std::numeric_limits<float>::quiet_NaN();
                    } else if (std::isnan(lhs)) value = rhs;
                    else if (std::isnan(rhs)) value = lhs;
                    else value = minimum ? std::min(lhs, rhs) : std::max(lhs, rhs);
                    state[tid].reg[a] = float_to_bf16(value);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "copysign.f16") {
                next(a); next(b); next(c);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float sign = half_operand(state[tid], b, tid, threads);
                    float magnitude = half_operand(state[tid], c, tid, threads);
                    state[tid].reg[a] = float_to_half(std::copysign(magnitude, sign));
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "ex2.approx.bf16" || opcode == "lg2.approx.bf16" || opcode == "sin.approx.bf16" ||
                       opcode == "cos.approx.bf16" || opcode == "sqrt.approx.bf16" || opcode == "rsqrt.approx.bf16" ||
                       opcode == "rcp.approx.bf16" || opcode == "tanh.approx.bf16") {
                next(a); next(b);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float value = bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads)));
                    float result = opcode == "ex2.approx.bf16" ? std::exp2(value) :
                                   opcode == "lg2.approx.bf16" ? std::log2(value) :
                                   opcode == "sin.approx.bf16" ? std::sin(value) :
                                   opcode == "cos.approx.bf16" ? std::cos(value) :
                                   opcode == "rsqrt.approx.bf16" ? 1.0f / std::sqrt(value) :
                                   opcode == "rcp.approx.bf16" ? 1.0f / value :
                                   opcode == "tanh.approx.bf16" ? std::tanh(value) : std::sqrt(value);
                    state[tid].reg[a] = float_to_bf16(result);
                }
                inst.dest = {reg_id(a)};
                inst.kind = 'S';
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            } else if (opcode == "copysign.bf16") {
                next(a); next(b); next(c);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float sign = bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], b, tid, threads)));
                    float magnitude = bf16_to_float(static_cast<std::uint16_t>(operand(state[tid], c, tid, threads)));
                    state[tid].reg[a] = float_to_bf16(std::copysign(magnitude, sign));
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "cvt.rz.f16x2.f32" || opcode == "cvt.rp.f16x2.f32" || opcode == "cvt.rm.f16x2.f32" ||
                       opcode == "cvt.rn.satfinite.f16x2.f32") {
                next(a); next(b); next(c);
                const bool satfinite = opcode.find(".satfinite.") != std::string::npos;
                char mode = opcode.find(".rz.") != std::string::npos ? 'z' :
                            opcode.find(".rp.") != std::string::npos ? 'p' :
                            opcode.find(".rm.") != std::string::npos ? 'm' : 'n';
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    float hi = float_operand(state[tid], b, tid, threads);
                    float lo = float_operand(state[tid], c, tid, threads);
                    auto narrow = [&](float value) {
                        std::uint16_t bits = mode == 'n' ? float_to_half(value) : float_to_half_directed(value, mode);
                        if (satfinite && !std::isnan(value) && (bits & 0x7fffu) == 0x7c00u)
                            bits = static_cast<std::uint16_t>((bits & 0x8000u) | 0x7bffu);
                        return bits;
                    };
                    state[tid].reg[a] = (static_cast<std::uint32_t>(narrow(hi)) << 16) | narrow(lo);
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode == "add.rn.f32x2" || opcode == "add.f32x2" || opcode == "sub.rn.f32x2" || opcode == "sub.f32x2" ||
                       opcode == "mul.rn.f32x2" || opcode == "mul.f32x2" || opcode == "fma.rn.f32x2" ||
                       opcode == "min.f32x2" || opcode == "max.f32x2") {
                next(a); next(b); next(c);
                std::string addend;
                if (opcode == "fma.rn.f32x2") next(addend);
                auto half_bits = [](std::uint64_t bits, unsigned half) {
                    return bits_float(half ? bits >> 32 : bits);
                };
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto left = operand(state[tid], b, tid, threads);
                    auto right = operand(state[tid], c, tid, threads);
                    auto third = addend.empty() ? 0 : operand(state[tid], addend, tid, threads);
                    std::uint64_t packed = 0;
                    for (unsigned half = 0; half < 2; ++half) {
                        float lhs = half_bits(left, half);
                        float rhs = half_bits(right, half);
                        float value = opcode.rfind("add.", 0) == 0 ? lhs + rhs :
                                      opcode.rfind("sub.", 0) == 0 ? lhs - rhs :
                                      opcode.rfind("mul.", 0) == 0 ? lhs * rhs :
                                      opcode == "min.f32x2" ? std::min(lhs, rhs) :
                                      opcode == "max.f32x2" ? std::max(lhs, rhs) :
                                      lhs * rhs + half_bits(third, half);
                        packed |= static_cast<std::uint64_t>(float_bits(value)) << (32 * half);
                    }
                    state[tid].reg[a] = packed;
                }
                inst.dest = {reg_id(a)};
                if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
                if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
            } else if (opcode.rfind("wgmma.mma_async.", 0) == 0) {
                if (threads < 128 || (w % 4) > 3) throw std::runtime_error("wgmma requires a warpgroup");
                unsigned group = w / 4;
                unsigned group_base = group * 128;
                if (group_base + 128 > threads) throw std::runtime_error("wgmma requires a warpgroup");
                auto warp_pc = [&](unsigned warp) {
                    std::size_t found = program.size();
                    unsigned warp_base = warp * 32;
                    for (unsigned lane = 0; lane < 32; ++lane)
                        if (!state[warp_base + lane].done) found = std::min(found, tpc[warp_base + lane]);
                    return found;
                };
                bool ready = true;
                for (unsigned peer = group * 4; peer < group * 4 + 4; ++peer)
                    if (warp_done[peer] || warp_pc(peer) != pc) ready = false;
                if (wgmma_done[group] == pc) {
                    inst.kind = 'A';
                } else if (!ready || w != group * 4) {
                    continue;
                } else {
                    const bool tf32 = opcode.find(".tf32.tf32") != std::string::npos;
                    if (opcode.find(".m64n") == std::string::npos ||
                        (opcode.find("k16") == std::string::npos && !(tf32 && opcode.find("k8") != std::string::npos)) ||
                        opcode.find(".f32.") == std::string::npos ||
                        (opcode.find(".f16.f16") == std::string::npos && opcode.find(".bf16.bf16") == std::string::npos && !tf32))
                        throw std::runtime_error("unsupported PTX instruction " + opcode);
                    const unsigned kdim = tf32 ? 8u : 16u;
                    const unsigned elem_bytes = tf32 ? 4u : 2u;
                    auto n_at = opcode.find(".m64n") + 5;
                    auto n_end = opcode.find('k', n_at);
                    unsigned shape_n = static_cast<unsigned>(number(opcode.substr(n_at, n_end - n_at)));
                    if (!shape_n || shape_n % 8 || shape_n > 256) throw std::runtime_error("unsupported PTX instruction " + opcode);
                    const bool bf16 = opcode.find(".bf16.bf16") != std::string::npos;
                    std::vector<std::string> dest, af;
                    parse_list(dest);
                    std::string second;
                    next(second);
                    bool a_regs = !second.empty() && second.front() == '{';
                    std::string adesc, bdesc;
                    if (a_regs) {
                        std::string joined = second;
                        while (joined.find('}') == std::string::npos) {
                            std::string more;
                            next(more);
                            if (!joined.empty() && joined.back() != ',' && !more.empty() && more.front() != ',') joined += ",";
                            joined += more;
                        }
                        if (!joined.empty() && joined.front() == '{') joined.erase(joined.begin());
                        if (!joined.empty() && joined.back() == '}') joined.pop_back();
                        for (char& ch : joined) if (ch == ',') ch = ' ';
                        std::istringstream parts(joined);
                        std::string item;
                        while (parts >> item) af.push_back(item);
                        next(bdesc);
                    } else {
                        adesc = second;
                        next(bdesc);
                    }
                    std::string scale_d, scale_a, scale_b, trans_a = "0", trans_b = "0";
                    next(scale_d); next(scale_a); next(scale_b);
                    if (!a_regs) next(trans_a);
                    next(trans_b);
                    if (dest.size() != shape_n / 2 || (a_regs && (tf32 || af.size() != 4)))
                        throw std::runtime_error("invalid wgmma fragment");
                    auto decode = [](std::uint64_t desc) {
                        struct Matrix {
                            std::uint64_t start = 0, lbo = 0, sbo = 0;
                            unsigned swizzle = 0;
                        } matrix;
                        matrix.start = (desc & 0x3fffu) << 4;
                        matrix.lbo = ((desc >> 16) & 0x3fffu) << 4;
                        matrix.sbo = ((desc >> 32) & 0x3fffu) << 4;
                        matrix.swizzle = static_cast<unsigned>((desc >> 62) & 3u);
                        return matrix;
                    };
                    auto load_half = [&](std::uint64_t address) {
                        auto bits = static_cast<std::uint16_t>(load_bytes(shared, address, 2, false, "PTX load from uninitialized address"));
                        return bf16 ? bf16_to_float(bits) : half_to_float(bits);
                    };
                    auto matrix_value = [&](const decltype(decode(0))& matrix, unsigned major, unsigned minor, bool transpose) {
                        if (matrix.swizzle) throw std::runtime_error("wgmma swizzle is unsupported");
                        std::uint64_t address = matrix.start;
                        if (!transpose) address += static_cast<std::uint64_t>(minor) * matrix.lbo + static_cast<std::uint64_t>(major) * elem_bytes;
                        else address += static_cast<std::uint64_t>(major) * matrix.lbo + static_cast<std::uint64_t>(minor) * elem_bytes;
                        if (matrix.sbo && minor >= 8) address += static_cast<std::uint64_t>(minor / 8) * matrix.sbo;
                        if (tf32) return bits_float(static_cast<std::uint32_t>(load_bytes(shared, address, 4, false, "PTX load from uninitialized address")));
                        return load_half(address);
                    };
                    std::vector<std::vector<float>> a(64, std::vector<float>(kdim));
                    std::vector<std::vector<float>> b(kdim, std::vector<float>(shape_n));
                    auto bmat = decode(operand(state[group_base], bdesc, group_base, threads));
                    bool trans_b_flag = operand(state[group_base], trans_b, group_base, threads) != 0;
                    for (unsigned k = 0; k < kdim; ++k)
                        for (unsigned n = 0; n < shape_n; ++n)
                            b[k][n] = matrix_value(bmat, k, n, trans_b_flag);
                    if (a_regs) {
                        for (unsigned tid = group_base; tid < group_base + 128; ++tid) {
                            unsigned lane = tid % 32;
                            unsigned warp = (tid - group_base) / 32;
                            unsigned row = warp * 16 + lane / 4;
                            for (unsigned i = 0; i < 8; ++i) {
                                auto packed = static_cast<std::uint32_t>(state[tid].reg[af[i / 2]]);
                                auto bits = static_cast<std::uint16_t>((i & 1) ? packed >> 16 : packed);
                                unsigned elem_row = row + ((i & 2) ? 8u : 0u);
                                unsigned k = (lane % 4) * 4 + (i & 1) + ((i & 4) ? 2u : 0u);
                                a[elem_row][k] = bf16 ? bf16_to_float(bits) : half_to_float(bits);
                            }
                        }
                    } else {
                        auto amat = decode(operand(state[group_base], adesc, group_base, threads));
                        bool trans_a_flag = operand(state[group_base], trans_a, group_base, threads) != 0;
                        for (unsigned m = 0; m < 64; ++m)
                            for (unsigned k = 0; k < kdim; ++k)
                                a[m][k] = matrix_value(amat, k, m, trans_a_flag);
                    }
                    float scale_a_value = static_cast<std::int32_t>(operand(state[group_base], scale_a, group_base, threads)) < 0 ? -1.0f : 1.0f;
                    float scale_b_value = static_cast<std::int32_t>(operand(state[group_base], scale_b, group_base, threads)) < 0 ? -1.0f : 1.0f;
                    bool accumulate = operand(state[group_base], scale_d, group_base, threads) != 0;
                    for (unsigned tid = group_base; tid < group_base + 128; ++tid) {
                        unsigned lane = tid % 32;
                        unsigned warp = (tid - group_base) / 32;
                        unsigned row = warp * 16 + lane / 4;
                        unsigned col = (lane % 4) * 2;
                        for (unsigned g = 0; g < shape_n / 8; ++g) {
                            for (unsigned li = 0; li < 4; ++li) {
                                unsigned elem_row = row + ((li >= 2) ? 8u : 0u);
                                unsigned elem_col = col + g * 8 + (li & 1u);
                                float sum = 0;
                                for (unsigned k = 0; k < kdim; ++k)
                                    sum += scale_a_value * a[elem_row][k] * scale_b_value * b[k][elem_col];
                                unsigned reg = g * 4 + li;
                                if (accumulate) sum += bits_float(static_cast<std::uint32_t>(state[tid].reg[dest[reg]]));
                                state[tid].reg[dest[reg]] = float_bits(sum);
                            }
                        }
                    }
                    wgmma_done[group] = pc;
                    inst.kind = 'A';
                }
            } else if (opcode.rfind("cp.reduce.async.bulk.", 0) == 0) {
                if (opcode.find(".add.") == std::string::npos || opcode.find(".u32") == std::string::npos)
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                std::string destination, source, size_text;
                next(destination); next(source); next(size_text);
                inst.kind = 'M';
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto dst = address_value(tid, destination);
                    auto src = address_value(tid, source);
                    auto size = operand(state[tid], size_text, tid, threads);
                    if (!size || size % 4) throw std::runtime_error("invalid cp.reduce.async.bulk size");
                    for (std::uint64_t offset = 0; offset < size; offset += 4) {
                        auto add = load_bytes(shared, src + offset, 4, false, "PTX load from uninitialized address");
                        auto old = load_bytes(memory, dst + offset, 4, false, "PTX load from uninitialized address");
                        store_bytes(memory, dst + offset, old + add, 4);
                    }
                    inst.addresses.push_back(dst);
                }
            } else if (opcode.rfind("st.bulk", 0) == 0) {
                std::string address_text, size_text, fill_text;
                next(address_text);
                next(size_text);
                next(fill_text);
                inst.kind = 'S';
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto address = address_value(tid, address_text);
                    auto size = operand(state[tid], size_text, tid, threads);
                    auto fill = static_cast<std::uint8_t>(operand(state[tid], fill_text, tid, threads));
                    if (!size || size > 1u << 20) throw std::runtime_error("invalid st.bulk size");
                    for (std::uint64_t i = 0; i < size; ++i) store_bytes(shared, address + i, fill, 1);
                    inst.addresses.push_back(address);
                }
                inst.width = 1;
            } else if (opcode.rfind("wgmma.fence", 0) == 0 || opcode.rfind("wgmma.commit_group", 0) == 0 ||
                       opcode.rfind("wgmma.wait_group", 0) == 0) {
                std::string extra;
                while (in >> extra) {}
                inst.kind = 'A';
            } else if (opcode.rfind("tcgen05.", 0) == 0) {
                if (opcode.rfind("tcgen05.alloc.", 0) == 0) {
                    std::string destination, cols_text;
                    next(destination);
                    next(cols_text);
                    auto cols = static_cast<unsigned>(number(cols_text));
                    if (cols < 32 || cols > 512 || (cols & (cols - 1)) || tmem_next + cols > 512)
                        throw std::runtime_error("invalid tcgen05 allocation");
                    unsigned base = tmem_next;
                    tmem_alloc[base] = cols;
                    tmem_next += cols;
                    inst.kind = 'S';
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        store_bytes(shared, address_value(tid, destination), base, 4);
                    }
                } else if (opcode.rfind("tcgen05.dealloc.", 0) == 0) {
                    std::string address_text, cols_text;
                    next(address_text);
                    next(cols_text);
                    if (!address_text.empty() && address_text.front() == '[' && address_text.back() == ']')
                        address_text = address_text.substr(1, address_text.size() - 2);
                    auto address = static_cast<unsigned>(operand(state[active.front()], address_text, active.front(), threads));
                    auto cols = static_cast<unsigned>(number(cols_text));
                    auto found = tmem_alloc.find(address);
                    if (found == tmem_alloc.end() || found->second != cols)
                        throw std::runtime_error("invalid tcgen05 deallocation");
                    tmem_alloc.erase(found);
                    inst.kind = 'A';
                } else if (opcode.rfind("tcgen05.relinquish_alloc_permit", 0) == 0 ||
                           opcode.rfind("tcgen05.wait::", 0) == 0 ||
                           opcode.rfind("tcgen05.fence::", 0) == 0) {
                    inst.kind = 'A';
                } else if (opcode.rfind("tcgen05.commit.", 0) == 0) {
                    std::string barrier_text;
                    next(barrier_text);
                    inst.kind = 'S';
                    for (unsigned tid : active) {
                        if (!enabled(tid)) continue;
                        auto address = address_value(tid, barrier_text);
                        auto found = barriers.find(address);
                        if (found == barriers.end() || !found->second.valid)
                            throw std::runtime_error("mbarrier is not initialized");
                        auto& barrier = found->second;
                        if (barrier.pending == 0) throw std::runtime_error("invalid mbarrier arrive count");
                        barrier.pending -= 1;
                        if (barrier.pending == 0 && barrier.tx == 0) {
                            barrier.phase += 1;
                            barrier.pending = barrier.expected;
                        }
                    }
                } else if (opcode.rfind("tcgen05.ld.", 0) == 0 || opcode.rfind("tcgen05.st.", 0) == 0) {
                    if (active.size() != 32) throw std::runtime_error("tcgen05 requires a full warp");
                    const bool shape32 = opcode.find(".32x32b") != std::string::npos;
                    const bool shape16 = opcode.find(".16x64b") != std::string::npos || opcode.find(".16x128b") != std::string::npos ||
                                         opcode.find(".16x256b") != std::string::npos;
                    if (!shape32 && !shape16) throw std::runtime_error("unsupported PTX instruction " + opcode);
                    unsigned regs_per = 1;
                    if (opcode.find(".16x128b") != std::string::npos) regs_per = 2;
                    if (opcode.find(".16x256b") != std::string::npos) regs_per = 4;
                    unsigned count = 1;
                    auto xat = opcode.find(".x");
                    if (xat != std::string::npos) {
                        std::string digits = opcode.substr(xat + 2);
                        auto dot = digits.find('.');
                        if (dot != std::string::npos) digits.resize(dot);
                        count = static_cast<unsigned>(number(digits));
                    }
                    if (!count || count > 128) throw std::runtime_error("invalid tcgen05 shape");
                    const bool load = opcode.rfind("tcgen05.ld.", 0) == 0;
                    std::vector<std::string> regs;
                    std::string address_text;
                    if (load) {
                        parse_list(regs);
                        next(address_text);
                    } else {
                        next(address_text);
                        parse_list(regs);
                    }
                    if (regs.size() != count * regs_per) throw std::runtime_error("invalid tcgen05 fragment");
                    inst.kind = 'A';
                    unsigned base = active.front() - (active.front() % 32);
                    if (!address_text.empty() && address_text.front() == '[' && address_text.back() == ']')
                        address_text = address_text.substr(1, address_text.size() - 2);
                    auto taddr = static_cast<std::uint32_t>(operand(state[base], address_text, base, threads));
                    unsigned lane0 = taddr >> 16;
                    unsigned col0 = taddr & 0xffffu;
                    unsigned lanes = shape16 ? 16u : 32u;
                    for (unsigned lane = 0; lane < lanes; ++lane) {
                        unsigned tid = base + lane;
                        for (unsigned i = 0; i < count * regs_per; ++i) {
                            std::uint64_t key = (static_cast<std::uint64_t>(lane0 + lane) << 16) | (col0 + i);
                            if (load) {
                                auto found = tmem.find(key);
                                state[tid].reg[regs[i]] = found == tmem.end() ? 0u : found->second;
                                inst.dest.push_back(reg_id(regs[i]));
                            } else {
                                tmem[key] = static_cast<std::uint32_t>(state[tid].reg[regs[i]]);
                            }
                        }
                    }
                } else {
                    throw std::runtime_error("unsupported PTX instruction " + opcode);
                }
            } else if ((opcode.find(".e4m3") != std::string::npos || opcode.find(".e5m2") != std::string::npos) &&
                       opcode.rfind("cvt.", 0) == 0) {
                next(a); next(b);
                const bool e5m2 = opcode.find("e5m2") != std::string::npos;
                auto fp8_at = opcode.find(e5m2 ? ".e5m2" : ".e4m3");
                auto float_at = opcode.find(".f16");
                if (float_at == std::string::npos) float_at = opcode.find(".bf16");
                if (float_at == std::string::npos) float_at = opcode.find(".f32");
                const bool to_fp8 = fp8_at != std::string::npos && float_at != std::string::npos && fp8_at < float_at;
                const bool packed = opcode.find("x2") != std::string::npos;
                const bool satfinite = opcode.find(".satfinite") != std::string::npos;
                const bool from_f16 = opcode.find(".f16") != std::string::npos;
                const bool from_bf16 = opcode.find(".bf16") != std::string::npos;
                inst.kind = 'A';
                inst.dest = {reg_id(a)};
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto source = operand(state[tid], b, tid, threads);
                    if (!to_fp8) {
                        if (packed) {
                            float low = fp8_to_float(static_cast<std::uint8_t>(source), e5m2);
                            float high = fp8_to_float(static_cast<std::uint8_t>(source >> 8), e5m2);
                            if (from_bf16)
                                state[tid].reg[a] = float_to_bf16(low) | (static_cast<std::uint32_t>(float_to_bf16(high)) << 16);
                            else
                                state[tid].reg[a] = float_to_half(low) | (static_cast<std::uint32_t>(float_to_half(high)) << 16);
                        } else {
                            float value = fp8_to_float(static_cast<std::uint8_t>(source), e5m2);
                            state[tid].reg[a] = from_bf16 ? float_to_bf16(value) : float_to_half(value);
                        }
                    } else if (packed) {
                        float low = from_bf16 ? bf16_to_float(static_cast<std::uint16_t>(source)) :
                                    from_f16 ? half_to_float(static_cast<std::uint16_t>(source)) : bits_float(static_cast<std::uint32_t>(source));
                        float high = from_bf16 ? bf16_to_float(static_cast<std::uint16_t>(source >> 16)) :
                                     from_f16 ? half_to_float(static_cast<std::uint16_t>(source >> 16)) : bits_float(static_cast<std::uint32_t>(source >> 32));
                        state[tid].reg[a] = float_to_fp8(low, e5m2, satfinite) |
                                            (static_cast<std::uint32_t>(float_to_fp8(high, e5m2, satfinite)) << 8);
                    } else {
                        float value = from_bf16 ? bf16_to_float(static_cast<std::uint16_t>(source)) :
                                      from_f16 ? half_to_float(static_cast<std::uint16_t>(source)) :
                                      bits_float(static_cast<std::uint32_t>(source));
                        state[tid].reg[a] = float_to_fp8(value, e5m2, satfinite);
                    }
                }
            } else {
                throw std::runtime_error("unsupported PTX instruction " + opcode);
            }
            }
            }
            if (opcode != "bra" && opcode != "bra.uni" && opcode != "brx.idx" && opcode != "brx.idx.uni" &&
                opcode != "call" && opcode != "call.uni" && opcode != "callp" && opcode != "callp.uni" &&
                opcode != "ret" && opcode != "retp" && opcode != "break") {
                for (unsigned tid : active)
                    if (!state[tid].done) tpc[tid] = pc + 1;
            }
            if (!half_dest.empty()) {
                bool high = half_dest.compare(half_dest.size() - 3, 3, ".hi") == 0;
                std::string base_reg = half_dest.substr(0, half_dest.size() - 3);
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto value = read_reg(state[tid], "%ptxhalf") & 0xffffu;
                    auto old = state[tid].reg[base_reg];
                    state[tid].reg[base_reg] = high ? ((old & 0xffffu) | (value << 16))
                                                    : ((old & 0xffff0000u) | value);
                }
            }
            if (!pair_pred.empty() && !pair_other.empty()) {
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    if (pair_negate) {
                        state[tid].reg[pair_other] = read_reg(state[tid], pair_pred) == 0 ? 1 : 0;
                    } else {
                        state[tid].reg[pair_pred] = read_reg(state[tid], pair_other) == 0 ? 1 : 0;
                    }
                }
            }
            if (!memory_dest.empty()) {
                char space_name = ptxplus_space(memory_dest);
                ByteSpace* space = space_name == 's' ? &shared : space_name == 'l' ? &local :
                                   space_name == 'c' ? &constant : &memory;
                for (unsigned tid : active) {
                    if (!enabled(tid)) continue;
                    auto address = ptxplus_address(state[tid], memory_dest, tid) + ptxplus_base(memory_dest);
                    auto key = address;
                    if (space_name == 'l')
                        key = ((static_cast<std::uint64_t>(cta * threads + tid) << 32) | address);
                    auto value = read_reg(state[tid], "%ptxdst");
                    if (ptx_space_width < 8) value = static_cast<std::uint32_t>(value);
                    store_bytes(*space, key, value, ptx_space_width);
                }
            }
            for (const auto& inc : ptx_increments)
                state[inc.tid].reg[inc.reg] = read_reg(state[inc.tid], inc.reg) + inc.add;
            warps[w].insts.push_back(std::move(inst));
            bool live = false;
            for (unsigned lane = 0; lane < lanes; ++lane) live = live || !state[base + lane].done;
            if (!live) warp_done[w] = 1;
        }
    }

    for (const auto& thread : state)
        if (!thread.done) throw std::runtime_error("PTX kernel did not exit");
    for (const auto& item : expect_shared) {
        if (load_bytes(shared, item.first, word_width(item.second), false,
                       "PTX shared result mismatch") != item.second)
            throw std::runtime_error("PTX shared result mismatch");
    }
    for (auto& warp : warps) launched.push_back(std::move(warp));
    }
    for (const auto& item : expect) {
        if (load_bytes(memory, item.first, word_width(item.second), false, "PTX result mismatch") != item.second)
            throw std::runtime_error("PTX result mismatch");
    }
    if (launch && launch->memory) {
        launch->memory->global = std::move(memory);
        if (launch->memory->surface_bound) launch->memory->surface = surface;
    }
    return launched;
}

std::vector<PtxGlobal> ptx_module_globals(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open PTX module");
    std::vector<PtxGlobal> globals;
    for (std::string line; std::getline(file, line);) {
        line = trim(line);
        PtxGlobal decl;
        bool external = false;
        if (!parse_global_decl(line, decl, external) || external) continue;
        globals.push_back(std::move(decl));
    }
    return globals;
}
