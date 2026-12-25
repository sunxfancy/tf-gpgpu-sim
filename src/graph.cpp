// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "graph.hpp"
#include <tensorflow/c/c_api.h>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Tensor = std::unique_ptr<TF_Tensor, decltype(&TF_DeleteTensor)>;
Tensor tensor(const int* data, int size, bool scalar) {
    static_assert(sizeof(int) == 4);
    int64_t dim = size;
    Tensor t(TF_AllocateTensor(TF_INT32, scalar ? nullptr : &dim, scalar ? 0 : 1,
                               size * sizeof(int)), TF_DeleteTensor);
    if (!t) throw std::bad_alloc();
    std::memcpy(TF_TensorData(t.get()), data, size * sizeof(int));
    return t;
}
using Port = TF_Output;
}

struct CycleGraph::Impl {
    std::unique_ptr<TF_Status, decltype(&TF_DeleteStatus)> status{TF_NewStatus(), TF_DeleteStatus};
    std::unique_ptr<TF_Graph, decltype(&TF_DeleteGraph)> graph{TF_NewGraph(), TF_DeleteGraph};
    TF_Session* session = nullptr;
    std::array<Port,6> inputs{};
    std::array<Port,3> outputs{};
    int n;
    int names = 0;
    explicit Impl(int count) : n(count) {}
    ~Impl() {
        if (session) {
            TF_CloseSession(session, status.get());
            TF_DeleteSession(session, status.get());
        }
    }
    void check() {
        if (TF_GetCode(status.get()) != TF_OK) throw std::runtime_error(TF_Message(status.get()));
    }
    std::string unique(const char* prefix) { return std::string(prefix) + std::to_string(names++); }
    Port finish(TF_OperationDescription* d) {
        auto* op = TF_FinishOperation(d, status.get());
        check();
        return {op, 0};
    }
    Port input(const char* name, bool scalar) {
        auto* d = TF_NewOperation(graph.get(), "Placeholder", name);
        TF_SetAttrType(d, "dtype", TF_INT32);
        int64_t dim = n;
        TF_SetAttrShape(d, "shape", scalar ? nullptr : &dim, scalar ? 0 : 1);
        return finish(d);
    }
    Port constant(const char* name, const int* data, int size, bool scalar) {
        auto t = tensor(data, size, scalar);
        auto* d = TF_NewOperation(graph.get(), "Const", name);
        TF_SetAttrType(d, "dtype", TF_INT32);
        TF_SetAttrTensor(d, "value", t.get(), status.get());
        check();
        return finish(d);
    }
    Port number(const char* name, int value) { return constant(name, &value, 1, true); }
    Port node(const char* type, const char* name, std::initializer_list<Port> args) {
        auto* d = TF_NewOperation(graph.get(), type, name);
        for (auto p : args) TF_AddInput(d, p);
        return finish(d);
    }
    Port slice(Port value, int index) {
        auto begin = constant(unique("begin").c_str(), &index, 1, false);
        int one = 1;
        auto size = constant(unique("size").c_str(), &one, 1, false);
        auto* d = TF_NewOperation(graph.get(), "Slice", unique("slice").c_str());
        TF_AddInput(d, value);
        TF_AddInput(d, begin);
        TF_AddInput(d, size);
        return finish(d);
    }
    Port concat(const std::vector<Port>& parts) {
        if (parts.size() == 1) return parts.front();
        auto axis = number(unique("axis").c_str(), 0);
        auto* d = TF_NewOperation(graph.get(), "ConcatV2", unique("concat").c_str());
        TF_AddInputList(d, parts.data(), static_cast<int>(parts.size()));
        TF_AddInput(d, axis);
        TF_SetAttrInt(d, "N", static_cast<int64_t>(parts.size()));
        return finish(d);
    }
    void build() {
        auto cycle = input("cycle", true), opcode = input("opcode", false);
        auto ready = input("ready", false), free = input("memory_free", false);
        auto latency = input("mem_latency", false), sm = input("sm", false);
        inputs = {cycle, opcode, ready, free, latency, sm};
        auto zero = number("zero", 0), one = number("one", 1), two = number("two", 2);
        auto three = number("three", 3), four = number("four", 4), five = number("five", 5);
        auto six = number("six", 6);
        auto eligible = node("LessEqual","eligible",{ready,cycle});
        auto alu = node("Equal","alu",{opcode,one});
        auto mem = node("Equal","mem",{opcode,two});
        auto shared = node("Equal","shared",{opcode,three});
        auto barrier = node("Equal","barrier",{opcode,four});
        auto constant = node("Equal","constant",{opcode,five});
        auto texture = node("Equal","texture",{opcode,six});
        auto request = node("LogicalAnd","request",{eligible,mem});
        auto available = node("LessEqual","available",{free,cycle});
        std::vector<Port> grants;
        for (int i = 0; i < n; ++i) {
            auto wins = slice(request, i);
            auto mine = slice(sm, i);
            for (int j = 0; j < i; ++j) {
                auto earlier = slice(request, j);
                auto same = node("Equal", unique("same").c_str(), {slice(sm, j), mine});
                auto blocked = node("LogicalAnd", unique("blocked").c_str(), {same, earlier});
                auto clear = node("LogicalNot", unique("clear").c_str(), {blocked});
                wins = node("LogicalAnd", unique("wins").c_str(), {wins, clear});
            }
            auto slot = slice(available, i);
            grants.push_back(node("LogicalAnd", unique("grant").c_str(), {wins, slot}));
        }
        auto grant = concat(grants);
        auto issue_alu = node("LogicalAnd","issue_alu",{alu,eligible});
        auto issue_shared = node("LogicalAnd","issue_shared",{shared,eligible});
        auto issue_constant = node("LogicalAnd","issue_constant",{constant,eligible});
        auto issue_texture = node("LogicalAnd","issue_texture",{texture,eligible});
        auto issue_barrier = node("LogicalAnd","issue_barrier",{barrier,eligible});
        auto issue_local = node("LogicalOr","issue_local",{issue_alu,issue_barrier});
        auto issue_const_tex = node("LogicalOr","issue_const_tex",{issue_constant,issue_texture});
        auto issue_cached = node("LogicalOr","issue_cached",{issue_shared,issue_const_tex});
        auto issue_open = node("LogicalOr","issue_open",{issue_local,issue_cached});
        auto issue = node("LogicalOr","issued",{issue_open,grant});
        auto next = node("AddV2","next_cycle",{cycle,one});
        auto mem_done = node("AddV2","memory_completion",{cycle,latency});
        auto local_ready = node("SelectV2","local_ready",{issue_local,mem_done,ready});
        auto timed = node("LogicalOr","timed_issue",{grant,issue_cached});
        auto next_ready = node("SelectV2","next_ready",{timed,mem_done,local_ready});
        auto next_free = free;
        for (int j = 0; j < n; ++j) {
            auto granted = slice(grant, j);
            auto owner = slice(sm, j);
            auto same = node("Equal", unique("owner").c_str(), {sm, owner});
            auto update = node("LogicalAnd", unique("update").c_str(), {same, granted});
            auto done = node("AddV2", unique("slot_done").c_str(), {cycle, slice(latency, j)});
            next_free = node("SelectV2", unique("next_free").c_str(), {update, done, next_free});
        }
        outputs = {node("SelectV2","issue_mask",{issue,one,zero}), next_ready, next_free};
        auto* options = TF_NewSessionOptions();
        session = TF_NewSession(graph.get(), options, status.get());
        TF_DeleteSessionOptions(options);
        check();
    }
};

CycleGraph::CycleGraph(int n) : impl(std::make_unique<Impl>(n)) { impl->build(); }
CycleGraph::~CycleGraph() = default;
Step CycleGraph::run(int cycle, const std::vector<int>& opcode, const std::vector<int>& ready,
                     const std::vector<int>& free, const std::vector<int>& mem_latency,
                     const std::vector<int>& sm) {
    auto& g = *impl;
    std::array<Tensor,6> feed{tensor(&cycle,1,true),tensor(opcode.data(),g.n,false),
                              tensor(ready.data(),g.n,false),tensor(free.data(),g.n,false),
                              tensor(mem_latency.data(),g.n,false),tensor(sm.data(),g.n,false)};
    TF_Tensor* values[6];
    for (int i=0; i<6; ++i) values[i] = feed[i].get();
    TF_Tensor* out[3]{};
    TF_SessionRun(g.session,nullptr,g.inputs.data(),values,6,g.outputs.data(),out,3,
                  nullptr,0,nullptr,g.status.get());
    std::array<Tensor,3> owned{Tensor(out[0],TF_DeleteTensor),Tensor(out[1],TF_DeleteTensor),
                               Tensor(out[2],TF_DeleteTensor)};
    g.check();
    auto data = [&](int i) { return static_cast<const int*>(TF_TensorData(owned[i].get())); };
    return {{data(0),data(0)+g.n},{data(1),data(1)+g.n},{data(2),data(2)+g.n}};
}
