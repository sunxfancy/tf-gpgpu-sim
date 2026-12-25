// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "ptx_wave.hpp"
#include <tensorflow/c/c_api.h>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct WaveOp {
    std::string opcode;
    std::string a;
    std::string b;
    std::string c;
};

std::uint64_t parse_imm(const std::string& text) {
    return ptx::number(text);
}

bool is_reg(const std::string& text) {
    return !text.empty() && text[0] == '%' && !ptx::special_reg(text);
}

std::string address_reg(const std::string& text) {
    if (text.size() < 3 || text.front() != '[' || text.back() != ']') return {};
    std::string inner = text.substr(1, text.size() - 2);
    if (inner.empty() || inner[0] != '%' || inner.find_first_of("+-") != std::string::npos) return {};
    return inner;
}

bool numeric_imm(const std::string& text) {
    if (text.empty()) return false;
    std::size_t i = text[0] == '-' ? 1 : 0;
    if (i >= text.size()) return false;
    if (text.compare(i, 2, "0x") == 0 || text.compare(i, 2, "0X") == 0) i += 2;
    if (i >= text.size()) return false;
    for (; i < text.size(); ++i) {
        unsigned char ch = static_cast<unsigned char>(text[i]);
        if (!std::isxdigit(ch)) return false;
    }
    return true;
}

bool value_operand(const std::string& text) {
    return text == "%tid.x" || is_reg(text) || numeric_imm(text);
}

bool param_operand(const std::string& text) {
    return text.size() >= 3 && text.front() == '[' && text.back() == ']' && text.find('%') == std::string::npos;
}

bool supported(const std::string& opcode) {
    return opcode == "mov.u32" || opcode == "mov.u64" || opcode == "mul.wide.u32" ||
           opcode == "add.u64" || opcode == "add.u32" || opcode == "ld.global.u32" ||
           opcode == "st.global.u32" || opcode == "ld.param.u64" || opcode == "ld.param.u32" ||
           opcode == "exit";
}

bool parse_wave(const std::vector<std::string>& program, std::vector<WaveOp>& ops) {
    ops.clear();
    if (program.empty()) return false;
    for (std::string line : program) {
        if (!line.empty() && line.back() == ';') line.pop_back();
        line = ptx::trim(line);
        if (line.empty()) continue;
        if (line[0] == '@' || line.back() == ':') return false;
        std::istringstream in(line);
        WaveOp op;
        if (!(in >> op.opcode) || !supported(op.opcode)) return false;
        auto read = [&](std::string& out) {
            if (!(in >> out)) return false;
            if (!out.empty() && out.back() == ',') out.pop_back();
            return true;
        };
        if (op.opcode == "exit") {
            ops.push_back(op);
            continue;
        }
        if (op.opcode.rfind("st.", 0) == 0) {
            if (!read(op.a) || !read(op.b)) return false;
        } else if (!read(op.a) || !read(op.b)) {
            return false;
        }
        if (op.opcode == "mul.wide.u32" || op.opcode == "add.u64" || op.opcode == "add.u32") {
            if (!read(op.c)) return false;
        }
        std::string extra;
        if (in >> extra) return false;
        if (op.opcode == "ld.global.u32" && (address_reg(op.b).empty() || !is_reg(op.a))) return false;
        if (op.opcode == "st.global.u32" && (address_reg(op.a).empty() || !value_operand(op.b))) return false;
        if ((op.opcode == "ld.param.u64" || op.opcode == "ld.param.u32") && (!is_reg(op.a) || !param_operand(op.b)))
            return false;
        if ((op.opcode == "mov.u32" || op.opcode == "mov.u64") && (!is_reg(op.a) || !value_operand(op.b))) return false;
        if ((op.opcode == "mul.wide.u32" || op.opcode == "add.u64" || op.opcode == "add.u32") &&
            (!is_reg(op.a) || !value_operand(op.b) || !value_operand(op.c)))
            return false;
        ops.push_back(op);
    }
    return !ops.empty() && ops.back().opcode == "exit";
}

struct Graph {
    TF_Graph* graph = nullptr;
    TF_Session* session = nullptr;
    TF_Output left{};
    TF_Output right{};
    TF_Output out{};
    int n = 0;
};

TF_Tensor* tensor_i64(const std::int64_t* data, int n) {
    std::int64_t dim = n;
    TF_Tensor* tensor = TF_AllocateTensor(TF_INT64, &dim, 1, static_cast<std::size_t>(n) * sizeof(std::int64_t));
    if (!tensor) throw std::bad_alloc();
    std::memcpy(TF_TensorData(tensor), data, static_cast<std::size_t>(n) * sizeof(std::int64_t));
    return tensor;
}

Graph& cached_graph(const std::string& opcode, int n) {
    static std::unordered_map<std::string, Graph> cache;
    std::string key = opcode + ":" + std::to_string(n);
    auto found = cache.find(key);
    if (found != cache.end()) return found->second;
    Graph built;
    built.n = n;
    built.graph = TF_NewGraph();
    TF_Status* status = TF_NewStatus();
    auto placeholder = [&](const char* name) {
        TF_OperationDescription* desc = TF_NewOperation(built.graph, "Placeholder", name);
        TF_SetAttrType(desc, "dtype", TF_INT64);
        std::int64_t dim = n;
        TF_SetAttrShape(desc, "shape", &dim, 1);
        TF_Operation* op = TF_FinishOperation(desc, status);
        if (TF_GetCode(status) != TF_OK) throw std::runtime_error(TF_Message(status));
        return TF_Output{op, 0};
    };
    built.left = placeholder("lhs");
    built.right = placeholder("rhs");
    const char* type = opcode == "mul" ? "Mul" : "AddV2";
    TF_OperationDescription* desc = TF_NewOperation(built.graph, type, "wave");
    TF_AddInput(desc, built.left);
    TF_AddInput(desc, built.right);
    TF_Operation* op = TF_FinishOperation(desc, status);
    if (TF_GetCode(status) != TF_OK) throw std::runtime_error(TF_Message(status));
    built.out = TF_Output{op, 0};
    TF_SessionOptions* options = TF_NewSessionOptions();
    built.session = TF_NewSession(built.graph, options, status);
    TF_DeleteSessionOptions(options);
    if (TF_GetCode(status) != TF_OK) throw std::runtime_error(TF_Message(status));
    TF_DeleteStatus(status);
    auto [it, _] = cache.emplace(key, built);
    return it->second;
}

std::vector<std::uint64_t> wave_binary(const std::string& opcode,
                                       const std::vector<std::uint64_t>& lhs,
                                       const std::vector<std::uint64_t>& rhs) {
    const int n = static_cast<int>(lhs.size());
    Graph& graph = cached_graph(opcode, n);
    std::vector<std::int64_t> left(lhs.begin(), lhs.end());
    std::vector<std::int64_t> right(rhs.begin(), rhs.end());
    TF_Tensor* inputs[2] = {tensor_i64(left.data(), n), tensor_i64(right.data(), n)};
    TF_Output ports[2] = {graph.left, graph.right};
    TF_Tensor* output = nullptr;
    TF_Status* status = TF_NewStatus();
    TF_SessionRun(graph.session, nullptr, ports, inputs, 2, &graph.out, &output, 1, nullptr, 0, nullptr, status);
    TF_DeleteTensor(inputs[0]);
    TF_DeleteTensor(inputs[1]);
    if (TF_GetCode(status) != TF_OK) {
        std::string message = TF_Message(status);
        TF_DeleteStatus(status);
        throw std::runtime_error(message);
    }
    const auto* data = static_cast<const std::int64_t*>(TF_TensorData(output));
    std::vector<std::uint64_t> result(data, data + n);
    TF_DeleteTensor(output);
    TF_DeleteStatus(status);
    return result;
}

std::uint64_t read_reg(const std::unordered_map<std::string, std::vector<std::uint64_t>>& regs,
                       const std::string& name, unsigned tid, unsigned tid_x) {
    if (name == "%tid.x") return tid_x;
    if (is_reg(name)) {
        auto found = regs.find(name);
        if (found == regs.end()) throw std::runtime_error("undefined PTX register " + name);
        return found->second[tid];
    }
    return parse_imm(name);
}

void note_reg(std::unordered_map<std::string, unsigned>& ids, const std::string& name, Instruction& inst, bool dest) {
    if (!is_reg(name) || ptx::special_reg(name)) return;
    auto found = ids.find(name);
    if (found == ids.end()) {
        unsigned id = static_cast<unsigned>(ids.size() + 1);
        ids[name] = id;
        found = ids.find(name);
    }
    if (dest) inst.dest.push_back(found->second);
    else inst.src.push_back(found->second);
}

}  // namespace

bool run_ptx_wave(const std::vector<std::string>& program,
                  const std::unordered_map<std::string, std::uint64_t>& params,
                  ptx::ByteSpace& memory,
                  unsigned ntid_x, unsigned ntid_y, unsigned ntid_z,
                  unsigned grid_x, unsigned grid_y, unsigned grid_z,
                  std::vector<WarpTrace>& warps) {
    std::vector<WaveOp> ops;
    if (!parse_wave(program, ops)) return false;
    const unsigned threads = ntid_x * ntid_y * ntid_z;
    const unsigned grid = grid_x * grid_y * grid_z;
    warps.clear();
    for (unsigned cta = 0; cta < grid; ++cta) {
        std::unordered_map<std::string, std::vector<std::uint64_t>> regs;
        auto ensure = [&](const std::string& name) -> std::vector<std::uint64_t>& {
            auto& slot = regs[name];
            if (slot.size() != threads) slot.assign(threads, 0);
            return slot;
        };
        std::unordered_map<std::string, unsigned> ids;
        const unsigned warp_count = (threads + 31) / 32;
        std::vector<WarpTrace> local(warp_count);
        for (unsigned w = 0; w < warp_count; ++w) {
            local[w].warp = w;
            local[w].block_x = cta % grid_x;
            local[w].block_y = (cta / grid_x) % grid_y;
            local[w].block_z = cta / (grid_x * grid_y);
        }
        for (std::size_t pc = 0; pc < ops.size(); ++pc) {
            const WaveOp& op = ops[pc];
            std::vector<std::uint64_t> lhs(threads), rhs(threads), result(threads);
            for (unsigned tid = 0; tid < threads; ++tid) {
                unsigned tid_x = tid % ntid_x;
                if (op.opcode == "mov.u32" || op.opcode == "mov.u64") {
                    result[tid] = read_reg(regs, op.b, tid, tid_x);
                    if (op.opcode == "mov.u32") result[tid] = static_cast<std::uint32_t>(result[tid]);
                } else if (op.opcode == "ld.param.u64" || op.opcode == "ld.param.u32") {
                    std::string name = op.b;
                    if (!name.empty() && name.front() == '[') name = name.substr(1, name.size() - 2);
                    auto found = params.find(name);
                    if (found == params.end()) throw std::runtime_error("undefined PTX parameter " + name);
                    result[tid] = found->second;
                } else if (op.opcode == "mul.wide.u32" || op.opcode == "add.u64" || op.opcode == "add.u32") {
                    lhs[tid] = read_reg(regs, op.b, tid, tid_x);
                    rhs[tid] = read_reg(regs, op.c, tid, tid_x);
                } else if (op.opcode == "ld.global.u32") {
                    lhs[tid] = read_reg(regs, address_reg(op.b), tid, tid_x);
                } else if (op.opcode == "st.global.u32") {
                    lhs[tid] = read_reg(regs, address_reg(op.a), tid, tid_x);
                    rhs[tid] = read_reg(regs, op.b, tid, tid_x);
                }
            }
            if (op.opcode == "mul.wide.u32") result = wave_binary("mul", lhs, rhs);
            else if (op.opcode == "add.u64" || op.opcode == "add.u32") {
                result = wave_binary("add", lhs, rhs);
                if (op.opcode == "add.u32")
                    for (auto& value : result) value = static_cast<std::uint32_t>(value);
            }
            if (op.opcode != "exit" && op.opcode != "st.global.u32" && op.opcode != "ld.global.u32")
                ensure(op.a) = result;
            if (op.opcode == "ld.global.u32") {
                for (unsigned tid = 0; tid < threads; ++tid)
                    ensure(op.a)[tid] = ptx::load_bytes(memory, lhs[tid], 4, false, "PTX load from uninitialized address");
            }
            if (op.opcode == "st.global.u32") {
                for (unsigned tid = 0; tid < threads; ++tid)
                    ptx::store_bytes(memory, lhs[tid], rhs[tid], 4);
            }
            for (unsigned w = 0; w < warp_count; ++w) {
                unsigned base = w * 32;
                unsigned lanes = std::min(32u, threads - base);
                Instruction inst;
                inst.grouped = true;
                inst.pc = pc;
                inst.opcode = op.opcode;
                inst.kind = (op.opcode.rfind("ld.global", 0) == 0 || op.opcode.rfind("st.global", 0) == 0) ? 'M' : 'A';
                inst.mask = lanes == 32 ? 0xffffffffu : ((1u << lanes) - 1u);
                if (inst.kind == 'M') inst.width = 4;
                if (op.opcode == "ld.global.u32") {
                    note_reg(ids, address_reg(op.b), inst, false);
                    note_reg(ids, op.a, inst, true);
                    for (unsigned lane = 0; lane < lanes; ++lane) inst.addresses.push_back(lhs[base + lane]);
                } else if (op.opcode == "st.global.u32") {
                    note_reg(ids, address_reg(op.a), inst, false);
                    note_reg(ids, op.b, inst, false);
                    for (unsigned lane = 0; lane < lanes; ++lane) inst.addresses.push_back(lhs[base + lane]);
                } else if (op.opcode != "exit") {
                    note_reg(ids, op.a, inst, true);
                    note_reg(ids, op.b, inst, false);
                    note_reg(ids, op.c, inst, false);
                }
                local[w].insts.push_back(std::move(inst));
            }
        }
        for (auto& warp : local) warps.push_back(std::move(warp));
    }
    return true;
}
