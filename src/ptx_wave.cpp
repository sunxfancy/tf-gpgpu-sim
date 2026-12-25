// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "ptx_wave.hpp"
#include <tensorflow/c/c_api.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct WaveOp {
    std::string pred;
    bool pred_neg = false;
    std::string opcode;
    std::string a;
    std::string b;
    std::string c;
};

bool is_reg(const std::string& text) {
    return !text.empty() && text[0] == '%' && !ptx::special_reg(text);
}

bool wave_special(const std::string& text) {
    return text == "%tid.x" || text == "%tid.y" || text == "%tid.z" ||
           text == "%ntid.x" || text == "%ntid.y" || text == "%ntid.z" ||
           text == "%ctaid.x" || text == "%ctaid.y" || text == "%ctaid.z" ||
           text == "%nctaid.x" || text == "%nctaid.y" || text == "%nctaid.z";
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
    return wave_special(text) || is_reg(text) || numeric_imm(text);
}

bool param_operand(const std::string& text) {
    return text.size() >= 3 && text.front() == '[' && text.back() == ']' && text.find('%') == std::string::npos;
}

struct Address {
    std::string base;
    std::int64_t offset = 0;
};

bool parse_address(const std::string& text, Address& address) {
    if (text.size() < 3 || text.front() != '[' || text.back() != ']') return false;
    std::string inner = text.substr(1, text.size() - 2);
    if (inner.empty() || inner.find("+=") != std::string::npos) return false;
    auto split = inner.find_first_of("+-", 1);
    if (split == std::string::npos) {
        address.base = inner;
        address.offset = 0;
    } else {
        address.base = inner.substr(0, split);
        std::string rest = inner.substr(split + 1);
        if (!numeric_imm(rest) || rest.find_first_of("+-") != std::string::npos) return false;
        address.offset = static_cast<std::int64_t>(ptx::number(rest));
        if (inner[split] == '-') address.offset = -address.offset;
    }
    if (address.base.empty() || address.base.find('%') != std::string::npos && !is_reg(address.base)) return false;
    if (!is_reg(address.base) && !numeric_imm(address.base) &&
        !std::isalpha(static_cast<unsigned char>(address.base[0])) && address.base[0] != '_')
        return false;
    return true;
}

bool cvta_opcode(const std::string& opcode) {
    if (opcode.rfind("cvta.", 0) != 0) return false;
    if (opcode.size() < 4) return false;
    bool width = opcode.compare(opcode.size() - 4, 4, ".u64") == 0 ||
                 opcode.compare(opcode.size() - 4, 4, ".u32") == 0;
    if (!width) return false;
    return opcode.find(".global.") != std::string::npos || opcode.find(".shared.") != std::string::npos ||
           opcode.find(".local.") != std::string::npos || opcode.find(".const.") != std::string::npos ||
           opcode.find(".param.") != std::string::npos;
}

bool setp_opcode(const std::string& opcode) {
    return opcode == "setp.eq.u32" || opcode == "setp.ne.u32" || opcode == "setp.lt.u32" ||
           opcode == "setp.le.u32" || opcode == "setp.gt.u32" || opcode == "setp.ge.u32" ||
           opcode == "setp.eq.s32" || opcode == "setp.ne.s32" || opcode == "setp.lt.s32" ||
           opcode == "setp.le.s32" || opcode == "setp.gt.s32" || opcode == "setp.ge.s32";
}

bool supported(const std::string& opcode) {
    return opcode == "mov.u32" || opcode == "mov.u64" || opcode == "mul.wide.u32" ||
           opcode == "add.u64" || opcode == "add.u32" || opcode == "add.s32" ||
           opcode == "sub.u64" || opcode == "sub.u32" ||
           opcode == "ld.global.u32" || opcode == "st.global.u32" ||
           opcode == "ld.param.u64" || opcode == "ld.param.u32" ||
           opcode == "bra" || opcode == "bra.uni" || opcode == "exit" ||
           cvta_opcode(opcode) || setp_opcode(opcode);
}

bool binary_opcode(const std::string& opcode) {
    return opcode == "mul.wide.u32" || opcode == "add.u64" || opcode == "add.u32" || opcode == "add.s32" ||
           opcode == "sub.u64" || opcode == "sub.u32" || setp_opcode(opcode);
}

bool parse_wave(const std::vector<std::string>& program,
               const std::unordered_map<std::string, std::size_t>& labels,
               std::vector<WaveOp>& ops) {
    ops.clear();
    if (program.empty()) return false;
    for (std::string line : program) {
        if (!line.empty() && line.back() == ';') line.pop_back();
        line = ptx::trim(line);
        if (line.empty()) continue;
        WaveOp op;
        std::istringstream in(line);
        std::string head;
        if (!(in >> head)) return false;
        if (!head.empty() && head[0] == '@') {
            op.pred = head.substr(1);
            if (!op.pred.empty() && op.pred[0] == '!') {
                op.pred_neg = true;
                op.pred.erase(op.pred.begin());
            }
            if (!is_reg(op.pred) || op.pred.find('.') != std::string::npos) return false;
            if (!(in >> op.opcode)) return false;
        } else {
            op.opcode = head;
        }
        if (!supported(op.opcode)) return false;
        auto read = [&](std::string& out) {
            if (!(in >> out)) return false;
            if (!out.empty() && out.back() == ',') out.pop_back();
            return true;
        };
        if (op.opcode == "exit") {
            std::string extra;
            if (in >> extra) return false;
            ops.push_back(op);
            continue;
        }
        if (op.opcode == "bra" || op.opcode == "bra.uni") {
            if (!read(op.a) || !labels.count(op.a)) return false;
        } else if (op.opcode == "st.global.u32") {
            Address address;
            if (!read(op.a) || !read(op.b) || !parse_address(op.a, address) || !value_operand(op.b)) return false;
        } else if (!read(op.a) || !read(op.b)) {
            return false;
        }
        if (binary_opcode(op.opcode) && !read(op.c)) return false;
        std::string extra;
        if (in >> extra) return false;
        if (op.opcode == "ld.global.u32") {
            Address address;
            if (!is_reg(op.a) || !parse_address(op.b, address)) return false;
        }
        if ((op.opcode == "ld.param.u64" || op.opcode == "ld.param.u32") && (!is_reg(op.a) || !param_operand(op.b)))
            return false;
        if ((op.opcode == "mov.u32" || op.opcode == "mov.u64" || cvta_opcode(op.opcode)) &&
            (!is_reg(op.a) || !value_operand(op.b)))
            return false;
        if (binary_opcode(op.opcode) && (!is_reg(op.a) || !value_operand(op.b) || !value_operand(op.c)))
            return false;
        ops.push_back(op);
    }
    return !ops.empty();
}

struct Graph {
    TF_Graph* graph = nullptr;
    TF_Session* session = nullptr;
    TF_Output left{};
    TF_Output right{};
    TF_Output out{};
    bool predicate = false;
    int n = 0;
};

TF_Tensor* tensor_i64(const std::int64_t* data, int n) {
    std::int64_t dim = n;
    TF_Tensor* tensor = TF_AllocateTensor(TF_INT64, &dim, 1, static_cast<std::size_t>(n) * sizeof(std::int64_t));
    if (!tensor) throw std::bad_alloc();
    std::memcpy(TF_TensorData(tensor), data, static_cast<std::size_t>(n) * sizeof(std::int64_t));
    return tensor;
}

const char* tf_op(const std::string& opcode) {
    if (opcode == "mul") return "Mul";
    if (opcode == "add") return "AddV2";
    if (opcode == "sub") return "Sub";
    if (opcode == "eq") return "Equal";
    if (opcode == "ne") return "NotEqual";
    if (opcode == "lt") return "Less";
    if (opcode == "le") return "LessEqual";
    if (opcode == "gt") return "Greater";
    if (opcode == "ge") return "GreaterEqual";
    return nullptr;
}

Graph& cached_graph(const std::string& opcode, int n) {
    static std::unordered_map<std::string, Graph> cache;
    std::string key = opcode + ":" + std::to_string(n);
    auto found = cache.find(key);
    if (found != cache.end()) return found->second;
    const char* type = tf_op(opcode);
    if (!type) throw std::runtime_error("unsupported wave graph " + opcode);
    Graph built;
    built.n = n;
    built.predicate = opcode == "eq" || opcode == "ne" || opcode == "lt" || opcode == "le" ||
                      opcode == "gt" || opcode == "ge";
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
    TF_OperationDescription* desc = TF_NewOperation(built.graph, type, "wave");
    TF_AddInput(desc, built.left);
    TF_AddInput(desc, built.right);
    if (built.predicate) TF_SetAttrBool(desc, "incompatible_shape_error", 1);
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
    std::vector<std::uint64_t> result(static_cast<std::size_t>(n));
    if (graph.predicate) {
        const auto* data = static_cast<const unsigned char*>(TF_TensorData(output));
        for (int i = 0; i < n; ++i) result[static_cast<std::size_t>(i)] = data[i] ? 1 : 0;
    } else {
        const auto* data = static_cast<const std::int64_t*>(TF_TensorData(output));
        for (int i = 0; i < n; ++i) result[static_cast<std::size_t>(i)] = static_cast<std::uint64_t>(data[i]);
    }
    TF_DeleteTensor(output);
    TF_DeleteStatus(status);
    return result;
}

std::string compare_name(const std::string& opcode) {
    if (opcode.find(".eq.") != std::string::npos) return "eq";
    if (opcode.find(".ne.") != std::string::npos) return "ne";
    if (opcode.find(".lt.") != std::string::npos) return "lt";
    if (opcode.find(".le.") != std::string::npos) return "le";
    if (opcode.find(".gt.") != std::string::npos) return "gt";
    return "ge";
}

std::uint64_t special_value(const std::string& name, unsigned tid,
                            unsigned ntid_x, unsigned ntid_y, unsigned ntid_z,
                            unsigned cta_x, unsigned cta_y, unsigned cta_z,
                            unsigned grid_x, unsigned grid_y, unsigned grid_z) {
    unsigned tid_x = tid % ntid_x;
    unsigned tid_y = (tid / ntid_x) % ntid_y;
    unsigned tid_z = tid / (ntid_x * ntid_y);
    if (name == "%tid.x") return tid_x;
    if (name == "%tid.y") return tid_y;
    if (name == "%tid.z") return tid_z;
    if (name == "%ntid.x") return ntid_x;
    if (name == "%ntid.y") return ntid_y;
    if (name == "%ntid.z") return ntid_z;
    if (name == "%ctaid.x") return cta_x;
    if (name == "%ctaid.y") return cta_y;
    if (name == "%ctaid.z") return cta_z;
    if (name == "%nctaid.x") return grid_x;
    if (name == "%nctaid.y") return grid_y;
    if (name == "%nctaid.z") return grid_z;
    throw std::runtime_error("unsupported PTX special register " + name);
}

std::uint64_t read_value(const std::unordered_map<std::string, std::vector<std::uint64_t>>& regs,
                         const std::string& name, unsigned tid,
                         unsigned ntid_x, unsigned ntid_y, unsigned ntid_z,
                         unsigned cta_x, unsigned cta_y, unsigned cta_z,
                         unsigned grid_x, unsigned grid_y, unsigned grid_z) {
    if (wave_special(name))
        return special_value(name, tid, ntid_x, ntid_y, ntid_z, cta_x, cta_y, cta_z, grid_x, grid_y, grid_z);
    if (is_reg(name)) {
        auto found = regs.find(name);
        if (found == regs.end()) throw std::runtime_error("undefined PTX register " + name);
        return found->second[tid];
    }
    return ptx::number(name);
}

std::uint64_t address_of(const std::unordered_map<std::string, std::vector<std::uint64_t>>& regs,
                         const Address& address, unsigned tid,
                         const std::unordered_map<std::string, std::uint64_t>& symbols,
                         unsigned ntid_x, unsigned ntid_y, unsigned ntid_z,
                         unsigned cta_x, unsigned cta_y, unsigned cta_z,
                         unsigned grid_x, unsigned grid_y, unsigned grid_z) {
    std::uint64_t base = 0;
    if (is_reg(address.base))
        base = read_value(regs, address.base, tid, ntid_x, ntid_y, ntid_z, cta_x, cta_y, cta_z, grid_x, grid_y, grid_z);
    else if (numeric_imm(address.base))
        base = ptx::number(address.base);
    else {
        auto found = symbols.find(address.base);
        if (found == symbols.end()) throw std::runtime_error("undefined PTX address " + address.base);
        base = found->second;
    }
    return static_cast<std::uint64_t>(static_cast<std::int64_t>(base) + address.offset);
}

void note_reg(std::unordered_map<std::string, unsigned>& ids, const std::string& name, Instruction& inst, bool dest) {
    if (!is_reg(name)) return;
    auto found = ids.find(name);
    if (found == ids.end()) {
        unsigned id = static_cast<unsigned>(ids.size() + 1);
        ids[name] = id;
        found = ids.find(name);
    }
    if (dest) inst.dest.push_back(found->second);
    else inst.src.push_back(found->second);
}

bool enabled(const WaveOp& op, const std::unordered_map<std::string, std::vector<std::uint64_t>>& regs, unsigned tid) {
    if (op.pred.empty()) return true;
    auto found = regs.find(op.pred);
    if (found == regs.end()) throw std::runtime_error("undefined PTX register " + op.pred);
    bool value = found->second[tid] != 0;
    return op.pred_neg ? !value : value;
}

std::uint64_t narrow_result(const std::string& opcode, std::uint64_t value) {
    if (opcode == "mov.u32" || opcode == "add.u32" || opcode == "sub.u32" || opcode == "ld.global.u32" ||
        opcode == "ld.param.u32" || (cvta_opcode(opcode) && opcode.compare(opcode.size() - 4, 4, ".u32") == 0))
        return static_cast<std::uint32_t>(value);
    if (opcode == "add.s32")
        return static_cast<std::uint32_t>(static_cast<std::int32_t>(value));
    return value;
}

}  // namespace

bool run_ptx_wave(const std::vector<std::string>& program,
                  const std::unordered_map<std::string, std::size_t>& labels,
                  std::size_t start_pc,
                  const std::unordered_map<std::string, std::uint64_t>& params,
                  const std::unordered_map<std::string, std::uint64_t>& symbols,
                  ptx::ByteSpace& memory,
                  unsigned ntid_x, unsigned ntid_y, unsigned ntid_z,
                  unsigned grid_x, unsigned grid_y, unsigned grid_z,
                  std::vector<WarpTrace>& warps) {
    std::vector<WaveOp> ops;
    if (!parse_wave(program, labels, ops) || start_pc >= ops.size()) return false;
    const unsigned threads = ntid_x * ntid_y * ntid_z;
    const unsigned grid = grid_x * grid_y * grid_z;
    warps.clear();
    std::unordered_map<std::string, unsigned> ids;
    for (unsigned cta = 0; cta < grid; ++cta) {
        const unsigned cta_x = cta % grid_x;
        const unsigned cta_y = (cta / grid_x) % grid_y;
        const unsigned cta_z = cta / (grid_x * grid_y);
        std::unordered_map<std::string, std::vector<std::uint64_t>> regs;
        auto ensure = [&](const std::string& name) -> std::vector<std::uint64_t>& {
            auto& slot = regs[name];
            if (slot.size() != threads) slot.assign(threads, 0);
            return slot;
        };
        const unsigned warp_count = (threads + 31) / 32;
        std::vector<WarpTrace> local(warp_count);
        for (unsigned w = 0; w < warp_count; ++w) {
            local[w].warp = w;
            local[w].block_x = cta_x;
            local[w].block_y = cta_y;
            local[w].block_z = cta_z;
        }
        std::vector<std::size_t> pc(threads, start_pc);
        std::vector<char> done(threads, 0);
        int steps = 0;
        while (true) {
            bool any = false;
            for (unsigned tid = 0; tid < threads; ++tid) any = any || !done[tid];
            if (!any) break;
            if (++steps > 1000000) throw std::runtime_error("PTX kernel exceeded step limit");
            for (unsigned w = 0; w < warp_count; ++w) {
                unsigned base = w * 32;
                unsigned lanes = std::min(32u, threads - base);
                std::size_t at = ops.size();
                for (unsigned lane = 0; lane < lanes; ++lane)
                    if (!done[base + lane]) at = std::min(at, pc[base + lane]);
                if (at == ops.size()) continue;
                if (at >= ops.size()) throw std::runtime_error("PTX kernel did not exit");
                std::vector<unsigned> active;
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    unsigned tid = base + lane;
                    if (!done[tid] && pc[tid] == at) active.push_back(tid);
                }
                if (active.empty()) continue;
                const WaveOp& op = ops[at];
                std::vector<char> live(threads, 0);
                for (unsigned tid : active)
                    if (enabled(op, regs, tid)) live[tid] = 1;

                std::vector<std::uint64_t> lhs(threads, 0), rhs(threads, 0), result(threads, 0);
                auto gather = [&](const std::string& name, std::vector<std::uint64_t>& out) {
                    for (unsigned tid = 0; tid < threads; ++tid) {
                        if (!live[tid]) continue;
                        out[tid] = read_value(regs, name, tid, ntid_x, ntid_y, ntid_z,
                                              cta_x, cta_y, cta_z, grid_x, grid_y, grid_z);
                    }
                };
                if (op.opcode == "mov.u32" || op.opcode == "mov.u64" || cvta_opcode(op.opcode)) {
                    gather(op.b, result);
                } else if (op.opcode == "ld.param.u64" || op.opcode == "ld.param.u32") {
                    std::string name = ptx::param_name(op.b);
                    auto found = params.find(name);
                    if (found == params.end()) throw std::runtime_error("undefined PTX parameter " + name);
                    for (unsigned tid = 0; tid < threads; ++tid)
                        if (live[tid]) result[tid] = found->second;
                } else if (binary_opcode(op.opcode)) {
                    gather(op.b, lhs);
                    gather(op.c, rhs);
                    if (op.opcode == "mul.wide.u32") {
                        for (unsigned tid = 0; tid < threads; ++tid) {
                            lhs[tid] = static_cast<std::uint32_t>(lhs[tid]);
                            rhs[tid] = static_cast<std::uint32_t>(rhs[tid]);
                        }
                        result = wave_binary("mul", lhs, rhs);
                    } else if (setp_opcode(op.opcode)) {
                        const bool signed_cmp = op.opcode.find(".s32") != std::string::npos;
                        for (unsigned tid = 0; tid < threads; ++tid) {
                            if (signed_cmp) {
                                lhs[tid] = static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(lhs[tid])));
                                rhs[tid] = static_cast<std::uint64_t>(static_cast<std::int64_t>(static_cast<std::int32_t>(rhs[tid])));
                            } else {
                                lhs[tid] = static_cast<std::uint32_t>(lhs[tid]);
                                rhs[tid] = static_cast<std::uint32_t>(rhs[tid]);
                            }
                        }
                        result = wave_binary(compare_name(op.opcode), lhs, rhs);
                    } else if (op.opcode.rfind("sub.", 0) == 0) {
                        result = wave_binary("sub", lhs, rhs);
                    } else {
                        result = wave_binary("add", lhs, rhs);
                    }
                } else if (op.opcode == "ld.global.u32" || op.opcode == "st.global.u32") {
                    Address address;
                    parse_address(op.opcode == "ld.global.u32" ? op.b : op.a, address);
                    for (unsigned tid = 0; tid < threads; ++tid) {
                        if (!live[tid]) continue;
                        Address base = address;
                        base.offset = 0;
                        lhs[tid] = address_of(regs, base, tid, symbols, ntid_x, ntid_y, ntid_z,
                                              cta_x, cta_y, cta_z, grid_x, grid_y, grid_z);
                    }
                    if (address.offset != 0) {
                        std::vector<std::uint64_t> offset(threads, static_cast<std::uint64_t>(address.offset));
                        lhs = wave_binary("add", lhs, offset);
                    }
                    if (op.opcode == "st.global.u32") gather(op.b, rhs);
                }

                if (op.opcode != "exit" && op.opcode != "bra" && op.opcode != "bra.uni" &&
                    op.opcode != "st.global.u32" && op.opcode != "ld.global.u32") {
                    auto& dest = ensure(op.a);
                    for (unsigned tid : active) {
                        if (!live[tid]) continue;
                        dest[tid] = narrow_result(op.opcode, result[tid]);
                    }
                }
                if (op.opcode == "ld.global.u32") {
                    auto& dest = ensure(op.a);
                    for (unsigned tid : active) {
                        if (!live[tid]) continue;
                        dest[tid] = ptx::load_bytes(memory, lhs[tid], 4, false, "PTX load from uninitialized address");
                    }
                }
                if (op.opcode == "st.global.u32") {
                    for (unsigned tid : active) {
                        if (!live[tid]) continue;
                        ptx::store_bytes(memory, lhs[tid], static_cast<std::uint32_t>(rhs[tid]), 4);
                    }
                }
                if (op.opcode == "bra" || op.opcode == "bra.uni") {
                    auto found = labels.find(op.a);
                    if (found == labels.end()) throw std::runtime_error("unknown PTX label " + op.a);
                    for (unsigned tid : active)
                        pc[tid] = live[tid] ? found->second : at + 1;
                } else if (op.opcode == "exit") {
                    for (unsigned tid : active) {
                        if (live[tid]) done[tid] = 1;
                        else pc[tid] = at + 1;
                    }
                } else {
                    for (unsigned tid : active)
                        if (!done[tid]) pc[tid] = at + 1;
                }

                Instruction inst;
                inst.grouped = true;
                inst.pc = at;
                inst.opcode = op.opcode;
                inst.kind = (op.opcode == "ld.global.u32" || op.opcode == "st.global.u32") ? 'M' : 'A';
                for (unsigned tid : active) inst.mask |= 1u << (tid - base);
                if (inst.kind == 'M') inst.width = 4;
                if (!op.pred.empty()) note_reg(ids, op.pred, inst, false);
                if (op.opcode == "ld.global.u32") {
                    Address address;
                    parse_address(op.b, address);
                    note_reg(ids, address.base, inst, false);
                    note_reg(ids, op.a, inst, true);
                    for (unsigned tid : active)
                        if (live[tid]) inst.addresses.push_back(lhs[tid]);
                } else if (op.opcode == "st.global.u32") {
                    Address address;
                    parse_address(op.a, address);
                    note_reg(ids, address.base, inst, false);
                    if (is_reg(op.b)) note_reg(ids, op.b, inst, false);
                    for (unsigned tid : active)
                        if (live[tid]) inst.addresses.push_back(lhs[tid]);
                } else if (op.opcode != "exit" && op.opcode != "bra" && op.opcode != "bra.uni") {
                    note_reg(ids, op.a, inst, true);
                    if (!op.b.empty() && op.b[0] == '%' && !ptx::special_reg(op.b)) note_reg(ids, op.b, inst, false);
                    if (!op.c.empty() && op.c[0] == '%' && !ptx::special_reg(op.c)) note_reg(ids, op.c, inst, false);
                } else if ((op.opcode == "bra" || op.opcode == "bra.uni") && !op.a.empty() && op.a[0] == '%') {
                    note_reg(ids, op.a, inst, false);
                }
                local[w].insts.push_back(std::move(inst));
            }
        }
        for (unsigned tid = 0; tid < threads; ++tid)
            if (!done[tid]) throw std::runtime_error("PTX kernel did not exit");
        for (auto& warp : local) warps.push_back(std::move(warp));
    }
    return true;
}
