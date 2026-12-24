# TensorFlow GPGPU timing simulator
[中文](README.md) · [Design and references](docs/design.en.md)

Standalone C++17 trace-driven prototype. Each nonempty line represents one resident warp on a separate SM. A issues a one-cycle ALU operation and M issues a blocking three-cycle memory operation. Each warp executes in order and can issue on the cycle its previous operation completes. All SMs share one outstanding memory slot, with the lowest line number winning arbitration. The reported cycle count includes final completion.

## Build and verify

Tested on Windows x64 with MSVC 2026 and the [TensorFlow 2.10 CPU SDK](https://storage.googleapis.com/tensorflow/libtensorflow/libtensorflow-cpu-windows-x86_64-2.10.0.zip). Extract the SDK to the path below or point TENSORFLOW_ROOT at the directory containing include and lib. Install CMake and the Visual Studio C++ toolchain.

```powershell
cmake -S . -B build -A x64 -DTENSORFLOW_ROOT=C:/sdk/libtensorflow
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\gpusim.exe examples/contention.trace --verify
```

The sample prints `cycles=9 issued=5 warps=2`. With --verify, the simulator checks each cycle's issue mask, readiness times and memory slot release time against an independent scalar implementation.

## Implementation scope

src/graph.cpp builds and reuses a TensorFlow graph from C++ through the TensorFlow C ABI. src/main.cpp handles trace input, program counters and cycle progression. The current correctness baseline makes one SessionRun call per cycle. PTX/SASS decoding, caches, DRAM, interconnects and per-register scoreboarding are outside the current model. Graph-side cycle loops and custom GPU operations are future extensions. GPU performance has yet to be measured.


## Accel-Sim input

Run `gpusim examples/contention.traceg --verify` on one decompressed, CTA- and warp-grouped text kernel trace. The reader follows the [Accel-Sim v1.3.0 parser](https://github.com/accel-sim/accel-sim-framework/blob/v1.3.0/gpu-simulator/trace-parser/trace_parser.cc) and accepts tracer versions 3–5. It handles optional source lines and list, base-stride and base-delta addresses. Memory width selects M or A. Warp priority follows file order and all CTAs are resident together. PCs, addresses, mnemonics, registers and masks do not affect timing. The example is synthetic. Decompress files before use. Command lists, binary tracez and v6 extensions are outside this reader's scope.
