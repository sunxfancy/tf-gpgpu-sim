# TensorFlow GPGPU 时序模拟器
[English](README.en.md) · [设计与参考](docs/design.md)

独立的 C++17 trace 驱动原型。每个非空行表示一个 SM 上的一个常驻 warp，字符 A 表示 1 周期 ALU 指令，M 表示 3 周期阻塞访存。每个 warp 按序执行，上一条完成的周期即可再次发射。所有 SM 共享一个在途访存槽，最低行号优先。最终周期数包含最后一条指令完成所需的时间。

## 构建与验证

Windows x64 已用 MSVC 2026 和 [TensorFlow 2.10 CPU SDK](https://storage.googleapis.com/tensorflow/libtensorflow/libtensorflow-cpu-windows-x86_64-2.10.0.zip) 验证。解压到下方路径，或修改路径指向包含 include 和 lib 的目录。需要 CMake 和 Visual Studio C++ 工具链。

```powershell
cmake -S . -B build -A x64 -DTENSORFLOW_ROOT=C:/sdk/libtensorflow
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\gpusim.exe examples/contention.trace --verify
```

样例输出为 `cycles=9 issued=5 warps=2`。加上 --verify 后，每周期对照独立标量实现检查发射掩码、就绪周期和访存槽释放周期。

## 实现边界

src/graph.cpp 用 TensorFlow C ABI 在 C++ 中构建并复用计算图。src/main.cpp 负责 trace 读取、程序计数器和周期推进。目前每周期一次 SessionRun，适合作为正确性基线。未实现 PTX/SASS 解码、缓存、DRAM、片上网络和独立寄存器记分牌。图内多周期循环及 GPU 自定义算子属于后续扩展，GPU 性能尚未测量。


## Accel-Sim 输入

运行 `gpusim examples/contention.traceg --verify` 可读取单个已解压、按 CTA 和 warp 分组的文本 kernel trace。解析依据为 [Accel-Sim v1.3.0](https://github.com/accel-sim/accel-sim-framework/blob/v1.3.0/gpu-simulator/trace-parser/trace_parser.cc)，接受 tracer version 3–5。支持可选源码行号及逐地址、基址加步长、基址加差值三种地址编码。当前仅按访存宽度将动态指令投影为 M 或 A，各 warp 按文件顺序分配优先级，所有 CTA 同时驻留。PC、地址、操作码、寄存器和掩码不参与时序计算。示例为人工构造。压缩文件须先解压；命令列表、二进制 tracez 和 v6 扩展尚未接入。
