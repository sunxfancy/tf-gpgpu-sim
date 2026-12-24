# Cycle model and Accel-Sim trace interface

[中文](design.md) · [Build and run](../README.en.md)

## Design and ownership

C++17 reads dynamic warp instruction streams. TensorFlow expresses readiness and arbitration within a cycle. The graph makes dependencies between requests, grants and state updates explicit for cycle-by-cycle checks. The host CPU or GPU determines simulation throughput. The modeled architecture determines the reported cycle count.

| Module | Current responsibility |
|---|---|
| [trace.cpp](../src/trace.cpp) | Reads `.trace` and `.traceg`. Grouped records keep the PC, mask, registers, memory width and expanded per-lane addresses. Timing still uses the A/M sequence projected from those records. [traceg.cpp](../src/traceg.cpp) still parses the grouped text. |
| [model.cpp](../src/model.cpp) | Holds the scalar cycle rules. `--verify` compares the graph output against this reference every cycle. |
| [graph.cpp](../src/graph.cpp) | Uses the TensorFlow C ABI from C++ to build a graph and session for a fixed warp count and reuse them each cycle. |
| [main.cpp](../src/main.cpp) | Parses arguments, owns instruction cursors, cycle progression and termination, and prints the result. |

## Cycle semantics

Cycles start at zero. Inputs are the current cycle, next instruction class per warp, earliest issue cycle per warp and earliest release cycle of the shared memory-request slot. Class 0 marks an exhausted warp, 1 a compute instruction and 2 a memory instruction.

1. All ready compute instructions may issue together. Their warps become ready the next cycle.
2. The graph takes the minimum candidate index among ready memory requests, using warp encounter order. If the slot is available, the winning warp and slot both become available three cycles later.
3. The graph returns an issue mask, updated readiness and the slot release time. C++ advances only the cursors of issuing warps. Reported cycles include the latency of the last instruction.
4. A `.traceg` uses a register scoreboard. A warp cannot issue while a source or destination register is still reserved by an unfinished instruction. A later instruction with no register dependence may issue before an earlier memory instruction completes. A `.trace` has no register fields, so a warp still waits for its previous instruction to finish.
5. A `.traceg` memory instruction coalesces addresses into 128-byte lines. Each distinct line is one transaction.
6. Coalesced lines look up a 4-line fully associative L1. A hit costs 3 cycles per line. A miss checks an 8-line fully associative L2 shared by both SMs: 4 cycles out, 8 cycles on an L2 hit, and 4 cycles back. An L2 miss then accesses one of 4 DRAM banks: 10 cycles if the row is already open, or 30 cycles to open a different row. A `.trace` memory instruction has no addresses and still occupies the slot for 3 cycles.
7. Shared memory uses 32 banks of 4-byte words. Latency is the largest number of distinct addresses in one bank, and at least 1 cycle. Threads that touch the same address broadcast and count once. Shared accesses do not occupy the global memory slot.
8. `bar.sync` holds a warp until every unfinished warp in the same CTA has reached the same barrier. The barrier itself takes 1 cycle.
9. A constant load looks up that SM's constant cache: 4 fully associative lines of 64 bytes. A hit costs 2 cycles. A miss pays 4 cycles out, the DRAM row latency, and 4 cycles back. Constant loads do not occupy the global memory slot.
10. Each issued instruction adds activity energy: 1 for compute and barriers, 4 for shared memory, 3 for constant memory, and 8 for global or local memory. The result line prints `energy`.
11. Grouped traces and PTX use two SMs. Each SM issues at most one ready warp per cycle, in round-robin order, and keeps its own L1 and memory slot. Each SM admits one CTA at a time. Extra CTAs wait until an SM frees its slot. A plain `.trace` still lets every ready warp issue in the same cycle and shares one memory slot.

If two warps on the same SM request memory at cycle 0, the first warp occupies that SM's slot. Warps on different SMs may each issue a memory request in the same cycle.

## Trace compatibility

Plain text uses A/M for compute and memory. A file ending in `.traceg` selects the grouped reader for a single decompressed kernel, accepting tracer versions 3–5. It reads optional source lines, PCs, active masks, registers, SASS mnemonics and memory fields. It consumes list, base-stride and base-delta encodings using the mask where required. Only the zero/nonzero memory-width distinction feeds timing. Addresses, registers, PCs and masks are retained for the scoreboard, coalescing, L1, DRAM and `--dump`. A `.ptx` file is executed first for the documented PTX subset, then the dynamic instructions enter the same timing model. The current subset is `mov.u32`, `mov.u64`, `mov.f32`, `cvt.f32.u32`, `cvt.u32.f32`, `cvta.to.global.u64`, `ld.param.u32`, `ld.param.u64`, `mul.wide.u32`, `mul.lo.u32`, `add.u64`, `add.u32`, `sub.u64`, `sub.u32`, `add.f32`, `sub.f32`, `mul.f32`, `div.f32`, `min.f32`, `max.f32`, `abs.f32`, `mad.f32`, `mad.lo.u32`, `min.u32`, `max.u32`, `rem.u32`, `abs.s32`, `and.b32`, `xor.b32`, `shl.b32`, `shr.u32`, `setp.ge.u32`, `setp.lt.u32`, `setp.eq.u32`, `setp.ge.f32`, `setp.lt.f32`, `setp.eq.f32`, `bra`, `ld.global.u32`, `ld.global.f32`, `ld.global.u64`, `ld.global.f64`, `st.global.u32`, `st.global.f32`, `st.global.u64`, `st.global.f64`, `ld.shared.u32`, `ld.shared.u64`, `st.shared.u32`, `st.shared.u64`, `ld.const.u32`, `ld.const.f32`, `ld.const.u64`, `ld.const.f64`, `ld.local.u32`, `ld.local.u64`, `st.local.u32`, `st.local.u64`, atom add, exch, cas, min, max, and, or, and xor on global and shared memory, `vote.ballot.b32`, `vote.any.pred`, `vote.all.pred`, `shfl.idx.b32`, `shfl.up.b32`, `shfl.down.b32`, `shfl.bfly.b32` and the matching `shfl.sync` forms, `bar.sync`, `mov.f64`, `add.f64`, `sub.f64`, `mul.f64`, `div.f64`, `cvt.f64.f32`, `cvt.f32.f64`, `tex.1d.u32`, `call`, `call.uni`, `ret` and `exit`. Texture elements come from `// gpusim.tex`, and `tex.1d.u32` reads by integer index. Function arguments pass through registers. `call` saves the return address, and `ret` returns to the caller. A shuffle reads the source lane in the same warp. If that lane is inactive or past the clamp, the thread keeps its own value. Local memory is private to each thread, and the timing address places the thread id in the high 32 bits so the same local address in two threads does not coalesce. Constant memory is initialized by `// gpusim.const`. An atomic add runs in thread order within the warp and returns the old value. Parameter values come from `// gpusim.param` lines. `// gpusim.grid` sets the CTA count and defaults to 1. Functional execution runs CTAs in order, and each CTA has its own shared memory. Timing simulation then admits those CTAs under the SM capacity. The x, y, and z components of `%tid`, `%ntid`, `%ctaid`, and `%nctaid` come from that launch. `// gpusim.threads` and `// gpusim.grid` may list one, two, or three dimensions. If threads in a warp reach different PCs, the warp executes the lower PC first, then the other path, and reconverges when the PCs match again. The format reference is the [Accel-Sim v1.3.0 parser](https://github.com/accel-sim/accel-sim-framework/blob/v1.3.0/gpu-simulator/trace-parser/trace_parser.cc).

The entry point accepts one file. Decompress compressed inputs first. Multi-kernel command lists, binary tracez and v6 extensions remain outside the reader. Cache, coalescing or register-scoreboard models will require a richer parser output retaining per-lane addresses, widths and register dependencies.

## Validation and performance plan

The CTest cases passed on this Linux x64 host with GCC and the TensorFlow 2.10 CPU SDK. The synthetic grouped fixture contains two CTAs and exercises all three address encodings. It reports `cycles=50 issued=5 warps=2`. With `--verify`, both implementations receive identical inputs and their outputs are compared every cycle. Interoperability with real NVBit traces, cycle correlation with Accel-Sim or hardware, and R9700 performance remain unverified. [Grouped fixture](../examples/contention.traceg) · [Test definitions](../CMakeLists.txt)

The host currently calls SessionRun once per cycle and reads back state. The next experiment should compare dynamic instruction counts and per-warp order on the same real trace, then measure single-instance latency and multi-configuration throughput separately. If host dispatch dominates, move multiple cycles into the graph. If arbitration dominates, implement a custom GPU operation behind the same input/output contract. CUDA is an option on NVIDIA. The R9700 path requires validation of the TensorFlow/ROCm and HIP custom-op toolchain. Whole-region XLA compilation also needs a suitable lowering or custom call. [TensorFlow custom ops](https://www.tensorflow.org/guide/create_op) · [OpenXLA custom calls](https://openxla.org/xla/custom_call)

## Related work

- Accel-Sim adds a SASS trace frontend to a GPGPU-Sim-based performance model. This project adopts the frontend/backend separation and input format while defining its own timing rules. [Accel-Sim](https://accel-sim.github.io/)
- Research on parallelizing GPGPU-Sim examines compute cores, clock domains and shared resources. It provides contention scenarios for parallelization experiments. [Parallelization study](https://drops.dagstuhl.de/storage/01oasics/oasics-vol141-parma-ditam2026/html/OASIcs.PARMA-DITAM.2026.6/OASIcs.PARMA-DITAM.2026.6.html)
- GEM uses CUDA for RTL simulation and illustrates partitioning and synchronization choices. RTeAAL Sim expresses RTL simulation as sparse tensor algebra and evaluates its prototype on CPUs. Both model hardware at a finer granularity than the warp-level prototype here. [GEM](https://github.com/NVlabs/GEM) · [RTeAAL Sim](https://arxiv.org/abs/2601.18140)
