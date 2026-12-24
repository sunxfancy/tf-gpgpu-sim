# TensorFlow GPGPU timing simulator
[中文](README.md) · [Design and references](docs/design.en.md) · [Contributing](CONTRIBUTING.en.md)

Standalone C++17 trace-driven prototype. Each nonempty line represents one resident warp on a separate SM. A issues a one-cycle ALU operation and M issues a blocking three-cycle memory operation. Each warp executes in order and can issue on the cycle its previous operation completes. All SMs share one outstanding memory slot, with the lowest line number winning arbitration. The reported cycle count includes final completion.

## Build and verify

Install CMake 3.21+ and a C++17 compiler. If `TENSORFLOW_ROOT` is unset, configure downloads the official TensorFlow 2.10 CPU SDK into `.cache/libtensorflow`. Point `TENSORFLOW_ROOT` at an already extracted SDK to skip the download. Windows x64 has been verified with MSVC, and Linux x64 has been verified with GCC.

Windows:

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\gpusim.exe examples/contention.trace --verify
```

Linux:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
./build/gpusim examples/contention.trace --verify
./build/gpusim examples/contention.traceg --verify --config examples/one-sm.config
./build/gpusim examples/add.launch --verify
./build/cuda_host examples/runtime_add.ptx examples/module_global.ptx
```

`examples/contention.trace` prints `cycles=9 issued=5 warps=2 energy=26 leakage=18 total_energy=44 l1_hit=0 l1_miss=0 l2_hit=0 dram=0`. `examples/contention.traceg` goes through coalescing, the L1 cache, the L2 cache, the interconnect, and DRAM and prints `cycles=61 issued=5 warps=2 energy=43 leakage=244 total_energy=287 l1_hit=1 l1_miss=2 l2_hit=1 dram=1`. With --verify, the simulator checks each cycle's issue mask, readiness times and memory slot release time against an independent scalar implementation. With `--dump`, it prints each warp's dynamic instruction order. A `.traceg` dump also prints the PC, mask, opcode, width and expanded addresses.

## Implementation scope

src/trace.cpp reads both `.trace` and `.traceg`. src/model.cpp provides the scalar cycle reference. src/graph.cpp builds and reuses a TensorFlow graph from C++ through the TensorFlow C ABI. src/main.cpp handles program counters and cycle progression. The current correctness baseline makes one SessionRun call per cycle. Local verification uses the TensorFlow 2.10 CPU SDK. Grouped traces and the PTX path include a register scoreboard, coalescing, L1, L2, interconnect, DRAM, shared-memory bank conflicts, CTA barriers, two SMs by default, and a scheduler that issues one warp per SM each cycle and admits one CTA per SM. CUDA device queries and launches read the SM count and the CTAs per SM from `GPUSIM_CONFIG`. The default order is round-robin, and the config can select greedy-then-oldest. PTX covers the documented subset, including packed `f16x2` compares, `stmatrix`, integer `mma.sync`, `bf16` and `tf32` conversion and multiply-accumulate, and the f32 `.ftz` flush-to-zero and `.rn` rounding forms. The kernel can also read `%smid`, `%nsmid`, `%clock`, `%clock64`, and `%lanemask`. It can also read `%gridid`, `%envreg`, `%pm`, `%globaltimer`, the shared-memory size registers, and the cluster registers. Loads, stores, atomics, and reductions may name a `.cta`, `.gpu`, or `.sys` scope, and `fence` and cache-level `prefetch.global` also execute. 16-bit integers support arithmetic, logic, compares, selects, and conversions. `mul24`, `mad24`, and saturating signed 32-bit add, subtract, and multiply-add also execute. f32 and f64 support unordered compares and the `nan` and `num` tests. The remaining `cvta` address conversions, `mov.pred`, and `cnot` also execute. `vote.uni` and signed `redux.sync` add, min, and max also execute. 8-bit integers support arithmetic, logic, compares, selects, and conversions. `elect.sync` and 64-bit `match.sync` also execute. `movmatrix` can transpose an `m8n8` `b16` fragment, and `prefetchu` also executes. A CTA `mbarrier` can be initialized, arrived on, and waited on, and the pending count from before the arrive can be read back. The barrier can also track a transaction count, and `cp.async` completion can arrive on that barrier. Funnel shifts, negated logic, uniform loads, and `nop` also execute, and `trap` or `brkpt` stops the kernel. WMMA also executes `m32n8k16` and `m8n32k16`. Integer WMMA can take `s8` or `u8` inputs and accumulate in `s32`. bf16 WMMA accumulates in `f32`. tf32 WMMA executes `m16n16k8` and accumulates in `f32`. f64 WMMA executes `m8n8k4`. `brx.idx` jumps to a label selected from a `.branchtargets` list. `txq` and `suq` query texture and surface dimensions and attributes. Scalar video `vadd`, `vsub`, `vabsdiff`, `vmin`, `vmax`, `vshl`, `vshr`, `vmad`, and `vset` also execute. SIMD video instructions also run arithmetic, average, and compare across halfwords or bytes. `sured` reduces a surface element with add, min, max, and, or. `mma.sync` can also accumulate f16 fragments in f16. `mma.sync` also executes `.m8n8k4`. Integer `mma.sync` also accepts `.s4` or `.u4` inputs for shapes `.m16n8k32` and `.m16n8k64`. It also executes 8-bit `.m8n8k16` and 4-bit `.m8n8k32`. `mma.sync` also accepts f64 inputs for shapes `.m8n8k4`, `.m16n8k4`, `.m16n8k8`, and `.m16n8k16`. Single-bit `mma.sync` also accumulates with `xor.popc` or `and.popc`. FP8 `mma.sync` also accepts `.e4m3` and `.e5m2` inputs. `.kind::f8f6f4` `mma.sync` accepts `.e4m3`, `.e5m2`, `.e3m2`, `.e2m3`, and `.e2m1` inputs. Sparse `.kind::f8f6f4` `mma.sp` uses the same element types with shape `.m16n8k64`. Block-scaled `.kind::mxf8f6f4` `mma.sync` multiplies each row of A and each column of B by a `ue8m0` scale. Block-scaled `.kind::mxf4` and `.kind::mxf4nvf4` `mma.sync` use densely packed `.e2m1` inputs and shape `.m16n8k64`. Sparse `mma.sp` also accepts f16 and bf16 inputs. Sparse `mma.sp` also accepts s8 and u8 inputs for shapes `.m16n8k32` and `.m16n8k64`. Sparse `mma.sp` also accepts tf32 inputs for shapes `.m16n8k8` and `.m16n8k16`. Sparse `mma.sp` also accepts `.e4m3` and `.e5m2` inputs for shape `.m16n8k64`. Sparse `mma.sp` also accepts s4 and u4 inputs for shapes `.m16n8k64` and `.m16n8k128`. Sparse f16 `mma.sp` can also accumulate in f16. `istypep` reports whether an address points to a `.texref`, `.samplerref`, or `.surfref`. `cp.async.bulk` copies a 16-byte range between global and shared memory and completes an mbarrier transaction or a bulk group. A divergent branch serializes the two paths inside the warp. A `.launch` script can allocate device memory, launch PTX, and check values read back. A host program can call the CUDA driver subset to allocate memory, copy bytes, launch PTX, and read the result. The runtime also provides streams, asynchronous copies, events, context switching, PTX module load from memory, function attribute queries, device reset, occupancy queries, and PTX loading from a fatbinary, from concatenated fatbinaries, and from the fatbinary wrapper nvcc passes. Full PTX/SASS, integration with real CUDA programs, and a detailed power model are not implemented yet. Graph-side cycle loops and custom GPU operations are future extensions. GPU performance has yet to be measured.


## Accel-Sim input

Run `gpusim examples/contention.traceg --verify` on one decompressed, CTA- and warp-grouped text kernel trace. The reader follows the [Accel-Sim v1.3.0 parser](https://github.com/accel-sim/accel-sim-framework/blob/v1.3.0/gpu-simulator/trace-parser/trace_parser.cc) and accepts tracer versions 3–6. It handles optional source lines and list, base-stride and base-delta addresses. Memory width selects M or A. Warp priority follows file order. A grouped trace places CTAs on two SMs, and each SM admits one CTA at a time. Registers, addresses and masks feed the scoreboard, coalescing, cache and DRAM timing. The example is synthetic. `examples/kernelslist.g` runs one `MemcpyHtoD` and two `kernel-issue.traceg` kernels and prints `total_cycles=34`. `examples/issue6.traceg` reads version 6, and `examples/kernel-issue.tracez` reads a compressed kernel. `examples/kernel-issue.traceg.xz` reads the compressed grouped trace and prints the same `cycles=2 issued=2 warps=2` as the plain file.

## License

This project is released under the [BSD 3-Clause License](LICENSE). Third-party dependencies and format references are listed in [NOTICE](NOTICE). TensorFlow is downloaded at configure time and remains under the [TensorFlow license](https://github.com/tensorflow/tensorflow/blob/master/LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
