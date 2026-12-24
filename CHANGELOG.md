# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Split the simulator into trace, scalar model, TensorFlow graph, and driver modules.
- Keep grouped-trace instruction fields and print them with `--dump`.
- Stall grouped-trace issue on register dependencies with a scoreboard.
- Coalesce grouped-trace memory addresses into 128-byte transactions.
- Model a 4-line L1 cache with a 3-cycle hit.
- Send L1 misses to a 4-bank DRAM model with row hits and row conflicts.
- Execute a small PTX subset and time the resulting dynamic trace.
- Add 4-cycle interconnect latency each way on L1 misses.
- Model shared-memory bank conflicts and CTA barriers, and execute uniform PTX branches.
- Serialize divergent PTX branches within a warp and reconverge when the paths meet.
- Issue at most one ready warp per cycle on grouped traces and PTX.
- Place grouped CTAs on two SMs, each with its own L1, memory slot, and one-CTA capacity.
- Load PTX kernel parameters and execute address conversion plus more integer arithmetic.
- Send L1 misses through a shared 8-line L2 before DRAM.
- Execute global and shared atomic adds in the PTX subset.
- Execute f32 arithmetic and constant-memory loads in the PTX subset.
- Give each SM a 4-line constant cache for constant-memory loads.
- Execute per-thread local memory and warp vote instructions.
- Execute warp shuffle instructions, including the sync forms.
- Execute exchange, compare-and-swap, min, max, and bitwise atomics.
- Report activity energy from the issued instruction mix.
- Launch a PTX grid of multiple CTAs and expose `%ctaid.x` and `%nctaid.x`.
- Support 2D and 3D thread and CTA indices.
- Load and store 64-bit values in global, shared, local, and constant memory.
- Execute PTX device-function calls and returns.
- Execute mad, min, max, absolute value, and remainder.
- Execute f64 arithmetic and 1D texture loads.
- Add 2D texture loads and a per-SM texture cache.
- Make L1 write-back and charge dirty-line evictions.
- Make L2 write-back and charge dirty L2 evictions.
- Allow up to 4 outstanding L1 misses per SM.
- Make memory fences wait for outstanding accesses.
- Execute or, not, negate, select, high multiply, arithmetic shift, and extra compares.
- Make PTX memory byte-addressable and execute 8-bit, 16-bit, signed, and vector loads and stores.
- Load SM count, CTA capacity, MSHR count, cache sizes, and DRAM banks from `--config`.
- Add a `.launch` runtime that allocates device memory, launches PTX, and checks readback.
- Add an optional per-SM instruction cache. A miss stalls the warp until the fill completes.
- Report leakage energy and total energy in addition to activity energy.
- Execute signed 32-bit PTX arithmetic, division, and compares.
- Add runtime host copies, device copies, memset, and free.
- Execute lane and warp special registers and common integer conversions.
- Execute predicate logic and uniform branches.
- Queue DRAM requests per bank so a later request waits for the bank.
- Execute 64-bit atomics, signed atomic min and max, and reductions.
- Parse `.shared` and `.local` declarations and resolve their symbol addresses.
- Resolve constant symbols, register-plus-offset addresses, and more parameter loads.
- Queue L1, constant, texture, and instruction-cache misses on one shared interconnect.
- Queue L2 lookups per bank so a later lookup waits for that bank.
- Give division and remainder a 4-cycle special-function latency.
- Delay issue when source registers collide on a register-file bank.
- Execute wide multiply-add, bit counting, bit field, byte permute, reciprocal, square root, and non-coherent global loads.
- Add a CUDA driver subset that host programs can call to allocate, copy, launch PTX, and read results.
- Expose the CUDA driver entry points `cuInit`, `cuMemAlloc`, `cuMemcpyHtoD`, `cuModuleLoad`, and `cuLaunchKernel`.
- Charge extra energy for special-function instructions, L1 hits and misses, and DRAM accesses.
- Add CUDA runtime memory entry points for allocate, free, copy, memset, and synchronize.
- Launch a registered PTX kernel through `cudaLaunchKernel`.
- Execute integer compares into registers, `lop3`, `activemask`, `sad`, prefetch, signed float conversion, and more special-function math.
- Queue L1 accesses per bank so lines that share a bank wait.
- Execute atomic and reduction increment and decrement.
- Execute `bar.arrive` and `bar.red.popc.u32`.
- Execute volatile memory operations, floating-point atomic adds, and predicate barrier reductions.
- Execute `vote.sync` and `match.any`/`match.all` warp operations.
- Execute bit find, bit mask, find-nth-set, and warp reductions.
- Select round-robin or greedy-then-oldest warp scheduling.
- Execute `cp.async` copies from global memory into shared memory.
- Add CUDA streams, asynchronous copies, and events timed from simulated cycles.
- Map DRAM lines onto configurable memory channels.
- Execute 1D and 2D surface loads and stores through the texture cache.
- Report register-file, cache, and interconnect activity counts.
- Make L1 cache associativity configurable.
- Make L2 cache associativity configurable.
- Make constant and texture cache associativity configurable.
- Report activity energy by pipeline and memory component.
- Execute `isspacep` and `bar.warp.sync`.
- Add CUDA device queries and driver memset entry points.
- Execute `mad.hi` and additional double-precision operations.
- Execute carry and borrow arithmetic.
- Execute 64-bit carry arithmetic and `madc`.
- Execute `slct`, `copysign`, and `testp`.
- Execute 64-bit bit operations and `szext`.
- Execute 64-bit logic, shifts, min, max, and multiply.
- Execute 64-bit signed arithmetic, division, `mul.hi`, and compares.
- Execute 64-bit multiply-add, `bfi.b64`, `selp` for 64-bit values, and f64 compares.
- Convert between f64 and 32-bit or 64-bit integers.
- Execute 64-bit `set` compares, `sad`, and signed `bfe`.
- Make instruction-cache associativity configurable.
- Add a two-level warp scheduler.
- Report simulated CUDA device properties and attributes.
- Allocate pinned host memory for CUDA copies.
- Report free device memory and reject allocations past the reported capacity.
- Query CUDA events, wait on them from a stream, and execute `bfe.s32`.
- Execute `dp4a` byte dot products.
- Execute `dp2a` halfword-byte dot products.
- Execute `tanh.approx.f32`, rounded and approximate f32 divides, and `rcp.rn.f32`.
- Execute rounded f64 divide, reciprocal, and reciprocal square root.
- Execute f16 conversion, add, subtract, multiply, and fused multiply-add.
- Execute f16 min, max, abs, neg, and integer conversions.
- Compare f16 values with `setp` and `set.u32`.
- Allocate PTX module globals and look them up with `cuModuleGetGlobal` and the CUDA symbol copies.
- Run Accel-Sim command lists with `MemcpyHtoD` and multiple kernel traces.
- Read tracer version 6 grouped traces and zstd `.tracez` kernels.
- Decompress `.traceg.xz` kernels, including those named by a command list.
- Execute `ldmatrix` and `mma.sync` for f16 fragments with f32 accumulation.
- Allocate managed memory and report CUDA pointer attributes.
- Execute packed `f16x2` arithmetic and `mov.b32`.
- Execute WMMA load, multiply-accumulate, and store for `.m16n16k16`.
- Copy and prefetch managed memory, and execute `nanosleep.u32`.
- Manage CUDA contexts, load PTX modules from memory, query function attributes, and reset the device.
- Compare packed `f16x2` values and store `ldmatrix` fragments with `stmatrix`.
- Execute integer `mma.sync` for `.m16n8k16` and `.m16n8k32` with `.s8` or `.u8` inputs and `.s32` accumulation.
- Convert `bf16` values and execute `bf16` `mma.sync` with f32 accumulation.
- Convert `tf32` values and execute `tf32` `mma.sync` for `.m16n8k4` and `.m16n8k8`.
- Report occupancy and the configured SM count from the CUDA runtime.
- Load PTX from CUDA fatbinaries, including zstd-compressed PTX entries.
- Decompress LZ4-compressed PTX entries in CUDA fatbinaries.
- Decompress zlib-compressed PTX entries in CUDA fatbinaries.
- Accept the CUDA fatbinary wrapper that nvcc passes to `__cudaRegisterFatBinary`.
- Load PTX from a later fatbinary when earlier concatenated fatbinaries contain only cubin.
- Execute f32 PTX with `.ftz` flush-to-zero and the `.rn` forms of add, subtract, multiply, and multiply-add.
- Read `%smid`, `%nsmid`, `%clock`, `%clock64`, and the `%lanemask` special registers.
- Accept scoped PTX loads, stores, atomics, and reductions, plus `fence` and cache-level `prefetch.global`.
- Execute 16-bit integer PTX arithmetic, logic, compares, selects, and conversions.
- Execute `mul24`, `mad24`, and saturating signed 32-bit add, subtract, and multiply-add.
- Execute unordered f32 and f64 compares, including `nan` and `num`.
- Convert addresses with the remaining `cvta` forms, move predicates, and execute `cnot`.
- Execute `vote.uni` and signed `redux.sync` add, min, and max.
- Execute 8-bit integer PTX arithmetic, logic, compares, selects, and conversions.
- Execute `elect.sync` and 64-bit `match.sync`.
- Transpose an `m8n8` `b16` fragment with `movmatrix`, and accept `prefetchu`.
- Execute CTA `mbarrier` init, arrive, drop, wait, and pending-count operations.
- Track `mbarrier` transaction counts, and arrive on an `mbarrier` when `cp.async` copies finish.
- Execute funnel shifts, negated logic, uniform loads, `nop`, `trap`, and `brkpt`.
- Execute WMMA load, multiply, and store for `m32n8k16` and `m8n32k16`.
- Execute integer WMMA with `s8` or `u8` inputs and `s32` accumulation.
- Execute bf16 WMMA with `f32` accumulation.
- Execute tf32 WMMA for `m16n16k8` with `f32` accumulation.
- Execute f64 WMMA for `m8n8k4`.
- Execute `brx.idx` through a `.branchtargets` list.
- Query texture and surface attributes with `txq` and `suq`.
- Execute scalar video add, subtract, absolute difference, min, and max.
- Execute scalar video shift, multiply-accumulate, and compare.
- Execute SIMD video arithmetic, average, and compare.
- Reduce surface elements with `sured`.
- Accumulate `mma.sync` f16 fragments in f16.
- Execute `mma.sync` for `.m8n8k4` with f16 inputs.
- Execute integer `mma.sync` for `.m16n8k32` and `.m16n8k64` with `.s4` or `.u4` inputs.
- Execute integer `mma.sync` for `.m8n8k16` with 8-bit inputs and `.m8n8k32` with 4-bit inputs.
- Execute `mma.sync` for f64 inputs with shapes `.m8n8k4`, `.m16n8k4`, `.m16n8k8`, and `.m16n8k16`.
- Execute single-bit `mma.sync` with `xor.popc` and `and.popc`.
- Execute FP8 `mma.sync` for `.e4m3` and `.e5m2` inputs.
- Execute sparse `mma.sp` for f16 and bf16 inputs.
- Execute sparse `mma.sp` for s8 and u8 inputs.
- Execute sparse `mma.sp` for tf32 inputs.
- Execute sparse `mma.sp` for FP8 inputs.

### Added

- BSD 3-Clause license, third-party notices, and community health files.
- GitHub Actions workflow for Windows and Linux builds.
- Linux CMake runtime library path handling.
- Linux build instructions in the README.
- Automatic download of the TensorFlow 2.10 CPU SDK during CMake configure.

## [0.1.0] - 2026-12-24

### Added

- C++17 TensorFlow timing simulator with a scalar `--verify` reference.
- Plain `A`/`M` traces and grouped Accel-Sim text traces for tracer versions 3–5.
- Sample fixtures and CTest cases for the contention examples.
