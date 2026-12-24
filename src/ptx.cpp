// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "ptx.hpp"
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace {
struct Thread {
    std::unordered_map<std::string, std::uint64_t> reg;
    bool done = false;
};

std::string trim(std::string s) {
    auto first = s.find_first_not_of(" \t\r");
    if (first == std::string::npos) return {};
    auto last = s.find_last_not_of(" \t\r");
    return s.substr(first, last - first + 1);
}

std::uint64_t number(const std::string& text) {
    std::size_t idx = 0;
    int base = text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X') ? 16 : 10;
    auto value = std::stoull(text, &idx, base);
    if (idx != text.size()) throw std::runtime_error("invalid PTX number");
    return value;
}

std::uint64_t read_reg(const Thread& thread, std::string name) {
    if (name == "%tid.x") throw std::runtime_error("tid must be read directly");
    auto it = thread.reg.find(name);
    if (it == thread.reg.end()) throw std::runtime_error("undefined PTX register " + name);
    return it->second;
}

std::uint64_t operand(const Thread& thread, std::string text, unsigned tid) {
    if (text == "%tid.x") return tid;
    if (!text.empty() && text[0] == '%') return read_reg(thread, text);
    return number(text);
}

std::string address_reg(std::string text) {
    if (text.size() < 3 || text.front() != '[' || text.back() != ']')
        throw std::runtime_error("expected PTX address operand");
    return text.substr(1, text.size() - 2);
}
}

std::vector<WarpTrace> run_ptx(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open trace");
    unsigned threads = 0;
    std::unordered_map<std::uint64_t, std::uint32_t> memory;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> expect;
    std::vector<std::string> program;
    for (std::string line; std::getline(file, line);) {
        line = trim(line);
        if (line.rfind("// gpusim.threads ", 0) == 0) threads = static_cast<unsigned>(number(trim(line.substr(18))));
        else if (line.rfind("// gpusim.mem ", 0) == 0) {
            std::istringstream in(line.substr(14));
            std::string address, value;
            if (!(in >> address >> value)) throw std::runtime_error("invalid gpusim.mem line");
            memory[number(address)] = static_cast<std::uint32_t>(number(value));
        } else if (line.rfind("// gpusim.expect ", 0) == 0) {
            std::istringstream in(line.substr(17));
            std::string address, value;
            if (!(in >> address >> value)) throw std::runtime_error("invalid gpusim.expect line");
            expect.push_back({number(address), static_cast<std::uint32_t>(number(value))});
        } else if (!line.empty() && line[0] != '/' && line[0] != '.' && line != "{" && line != "}") {
            if (line.back() == ';') line.pop_back();
            program.push_back(trim(line));
        }
    }
    if (!threads || program.empty()) throw std::runtime_error("empty PTX kernel");
    std::vector<Thread> state(threads);
    std::vector<WarpTrace> warps((threads + 31) / 32);
    for (unsigned w = 0; w < warps.size(); ++w) warps[w].warp = w;
    std::unordered_map<std::string, unsigned> reg_ids;
    auto reg_id = [&](const std::string& name) {
        auto found = reg_ids.find(name);
        if (found != reg_ids.end()) return found->second;
        unsigned id = static_cast<unsigned>(reg_ids.size() + 1);
        reg_ids[name] = id;
        return id;
    };

    for (std::size_t pc = 0; pc < program.size(); ++pc) {
        std::istringstream in(program[pc]);
        std::string opcode, a, b, c;
        in >> opcode;
        if (!opcode.empty() && opcode.back() == ',') opcode.pop_back();
        auto next = [&](std::string& out) {
            if (!(in >> out)) throw std::runtime_error("missing PTX operand");
            if (!out.empty() && out.back() == ',') out.pop_back();
        };
        Instruction inst;
        inst.grouped = true;
        inst.pc = pc;
        inst.opcode = opcode;
        inst.kind = 'A';
        for (unsigned tid = 0; tid < threads; ++tid) {
            if (state[tid].done) continue;
            inst.mask |= 1u << (tid % 32);
        }
        if (opcode == "exit") {
            for (unsigned tid = 0; tid < threads; ++tid)
                if (inst.mask & (1u << (tid % 32))) state[tid].done = true;
        } else if (opcode == "mov.u32") {
            next(a); next(b);
            for (unsigned tid = 0; tid < threads; ++tid)
                if (!state[tid].done) state[tid].reg[a] = operand(state[tid], b, tid);
            inst.dest = {reg_id(a)};
            if (!b.empty() && b[0] == '%' && b != "%tid.x") inst.src = {reg_id(b)};
        } else if (opcode == "mul.wide.u32" || opcode == "add.u64" || opcode == "add.u32") {
            next(a); next(b); next(c);
            for (unsigned tid = 0; tid < threads; ++tid) {
                if (state[tid].done) continue;
                auto lhs = operand(state[tid], b, tid);
                auto rhs = operand(state[tid], c, tid);
                state[tid].reg[a] = opcode == "mul.wide.u32" ? lhs * rhs : lhs + rhs;
            }
            inst.dest = {reg_id(a)};
            if (!b.empty() && b[0] == '%') inst.src.push_back(reg_id(b));
            if (!c.empty() && c[0] == '%') inst.src.push_back(reg_id(c));
        } else if (opcode == "ld.global.u32") {
            next(a); next(b);
            inst.kind = 'M';
            inst.width = 4;
            inst.dest = {reg_id(a)};
            inst.src = {reg_id(address_reg(b))};
            for (unsigned tid = 0; tid < threads; ++tid) {
                if (state[tid].done) continue;
                auto address = read_reg(state[tid], address_reg(b));
                inst.addresses.push_back(address);
                auto found = memory.find(address);
                if (found == memory.end()) throw std::runtime_error("PTX load from uninitialized address");
                state[tid].reg[a] = found->second;
            }
        } else if (opcode == "st.global.u32") {
            next(a); next(b);
            inst.kind = 'M';
            inst.width = 4;
            inst.src = {reg_id(address_reg(a)), reg_id(b)};
            for (unsigned tid = 0; tid < threads; ++tid) {
                if (state[tid].done) continue;
                auto address = read_reg(state[tid], address_reg(a));
                inst.addresses.push_back(address);
                memory[address] = static_cast<std::uint32_t>(read_reg(state[tid], b));
            }
        } else {
            throw std::runtime_error("unsupported PTX instruction " + opcode);
        }
        warps[0].insts.push_back(std::move(inst));
        bool any = false;
        for (const auto& thread : state) any = any || !thread.done;
        if (!any) break;
    }
    for (const auto& thread : state)
        if (!thread.done) throw std::runtime_error("PTX kernel did not exit");
    for (const auto& item : expect) {
        auto found = memory.find(item.first);
        if (found == memory.end() || found->second != item.second)
            throw std::runtime_error("PTX result mismatch");
    }
    return warps;
}
