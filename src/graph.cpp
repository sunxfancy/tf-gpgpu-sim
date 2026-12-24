// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "graph.hpp"
#include <tensorflow/c/c_api.h>
#include <array>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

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
    std::array<Port,5> inputs{};
    std::array<Port,3> outputs{};
    int n;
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
    void build() {
        auto cycle = input("cycle", true), opcode = input("opcode", false);
        auto ready = input("ready", false), free = input("memory_free", true);
        auto latency = input("mem_latency", false);
        inputs = {cycle, opcode, ready, free, latency};
        auto zero = number("zero", 0), one = number("one", 1), two = number("two", 2);
        auto three = number("three", 3), four = number("four", 4);
        auto sentinel = number("sentinel", n);
        std::vector<int> ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        auto id = constant("warp_ids", ids.data(), n, false);
        auto eligible = node("LessEqual","eligible",{ready,cycle});
        auto alu = node("Equal","alu",{opcode,one});
        auto mem = node("Equal","mem",{opcode,two});
        auto shared = node("Equal","shared",{opcode,three});
        auto barrier = node("Equal","barrier",{opcode,four});
        auto request = node("LogicalAnd","request",{eligible,mem});
        auto candidates = node("SelectV2","candidates",{request,id,sentinel});
        auto winner = node("Min","lowest_id",{candidates,zero});
        auto available = node("LessEqual","available",{free,cycle});
        auto selected = node("Equal","selected",{id,winner});
        auto grant = node("LogicalAnd","grant",{selected,available});
        auto issue_alu = node("LogicalAnd","issue_alu",{alu,eligible});
        auto issue_shared = node("LogicalAnd","issue_shared",{shared,eligible});
        auto issue_barrier = node("LogicalAnd","issue_barrier",{barrier,eligible});
        auto issue_local = node("LogicalOr","issue_local",{issue_alu,issue_barrier});
        auto issue_open = node("LogicalOr","issue_open",{issue_local,issue_shared});
        auto issue = node("LogicalOr","issued",{issue_open,grant});
        auto next = node("AddV2","next_cycle",{cycle,one});
        auto mem_done = node("AddV2","memory_completion",{cycle,latency});
        auto granted_latency = node("SelectV2","granted_latency",{grant,latency,zero});
        auto winner_latency = node("Max","winner_latency",{granted_latency,zero});
        auto done = node("AddV2","slot_completion",{cycle,winner_latency});
        auto local_ready = node("SelectV2","local_ready",{issue_local,next,ready});
        auto timed = node("LogicalOr","timed_issue",{grant,issue_shared});
        auto has_request = node("Less","has_request",{winner,sentinel});
        auto reserve = node("LogicalAnd","reserve",{has_request,available});
        outputs = {node("SelectV2","issue_mask",{issue,one,zero}),
                   node("SelectV2","next_ready",{timed,mem_done,local_ready}),
                   node("SelectV2","next_free",{reserve,done,free})};
        auto* options = TF_NewSessionOptions();
        session = TF_NewSession(graph.get(), options, status.get());
        TF_DeleteSessionOptions(options);
        check();
    }
};

CycleGraph::CycleGraph(int n) : impl(std::make_unique<Impl>(n)) { impl->build(); }
CycleGraph::~CycleGraph() = default;
Step CycleGraph::run(int cycle, const std::vector<int>& opcode, const std::vector<int>& ready, int free,
                     const std::vector<int>& mem_latency) {
    auto& g = *impl;
    std::array<Tensor,5> feed{tensor(&cycle,1,true),tensor(opcode.data(),g.n,false),
                              tensor(ready.data(),g.n,false),tensor(&free,1,true),
                              tensor(mem_latency.data(),g.n,false)};
    TF_Tensor* values[5];
    for (int i=0; i<5; ++i) values[i] = feed[i].get();
    TF_Tensor* out[3]{};
    TF_SessionRun(g.session,nullptr,g.inputs.data(),values,5,g.outputs.data(),out,3,
                  nullptr,0,nullptr,g.status.get());
    std::array<Tensor,3> owned{Tensor(out[0],TF_DeleteTensor),Tensor(out[1],TF_DeleteTensor),
                               Tensor(out[2],TF_DeleteTensor)};
    g.check();
    auto data = [&](int i) { return static_cast<const int*>(TF_TensorData(owned[i].get())); };
    return {{data(0),data(0)+g.n},{data(1),data(1)+g.n},*data(2)};
}

