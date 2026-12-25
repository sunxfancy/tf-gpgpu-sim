# TensorFlow GPGPU 时序模拟器
[English](README.en.md) · [设计与参考](docs/design.md) · [贡献指南](CONTRIBUTING.md)

独立的 C++17 trace 驱动原型。每个非空行表示一个 SM 上的一个常驻 warp，字符 A 表示 1 周期 ALU 指令，M 表示 3 周期阻塞访存。每个 warp 按序执行，上一条完成的周期即可再次发射。所有 SM 共享一个在途访存槽，最低行号优先。最终周期数包含最后一条指令完成所需的时间。

## 构建与验证

需要 CMake 3.21+ 和 C++17 编译器。未设置 `TENSORFLOW_ROOT` 时，配置阶段会下载官方 TensorFlow 2.10 CPU SDK 到 `.cache/libtensorflow`。若已有解压后的 SDK，把它传给 `TENSORFLOW_ROOT` 即可跳过下载。Windows x64 已用 MSVC 验证，Linux x64 已用 GCC 验证。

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

`examples/contention.trace` 输出 `cycles=9 issued=5 warps=2 energy=26 leakage=18 total_energy=44 l1_hit=0 l1_miss=0 l2_hit=0 dram=0`。`examples/contention.traceg` 会走合并访存、L1、L2、互连和 DRAM，输出 `cycles=61 issued=5 warps=2 energy=43 leakage=244 total_energy=287 l1_hit=1 l1_miss=2 l2_hit=1 dram=1`。加上 --verify 后，每周期对照独立标量实现检查发射掩码、就绪周期和访存槽释放周期。加上 `--dump` 会打印每个 warp 的动态指令顺序；`.traceg` 还会打印 PC、掩码、操作码、宽度和展开后的地址。

## 实现边界

src/trace.cpp 统一读取 `.trace` 与 `.traceg`。src/model.cpp 提供标量周期参考。src/graph.cpp 用 TensorFlow C ABI 在 C++ 中构建并复用计算图。src/main.cpp 负责程序计数器和周期推进。目前每周期一次 SessionRun，适合作为正确性基线。本机验证使用 TensorFlow 2.10 CPU SDK。分组 trace 和 PTX 路径包含寄存器记分牌、合并访存、L1、L2、互连、DRAM、共享内存 bank 冲突、CTA 屏障，默认两个 SM，以及每个 SM 每周期只发射一个 warp、同时只接纳一个 CTA。CUDA 设备查询和启动读取 `GPUSIM_CONFIG` 中的 SM 数和每 SM 的 CTA 数。默认按轮询调度，配置可以改成贪心再最老。PTX 只覆盖文档中的子集，其中包括打包的 `f16x2` 比较、`stmatrix`、整数 `mma.sync` 以及 `bf16` 和 `tf32` 的转换与乘加，还有 f32 的 `.ftz` 冲零和 `.rn` 舍入形式。还可以读取 `%smid`、`%nsmid`、`%clock`、`%clock64` 和 `%lanemask`。还可以读取 `%gridid`、`%envreg`、`%pm`、`%globaltimer`、共享内存大小寄存器和 cluster 寄存器。访存和原子操作可以带 `.cta`、`.gpu` 或 `.sys` 作用域，`fence` 与带缓存级别的 `prefetch.global` 也可以执行。16 位整数可以做算术、逻辑、比较、选择和转换。还可以执行 `mul24`、`mad24`，以及带饱和的有符号 32 位加、减和乘加。f32 和 f64 支持无序比较，以及 `nan` 和 `num` 判断。还可以做其余 `cvta` 地址转换、`mov.pred` 和 `cnot`。还可以执行 `vote.uni` 和有符号的 `redux.sync` 加、最小、最大。8 位整数可以做算术、逻辑、比较、选择和转换。还可以执行 `elect.sync` 和 64 位 `match.sync`。`movmatrix` 可以转置 `m8n8` 的 `b16` 片段，`prefetchu` 也可以执行。CTA 内的 `mbarrier` 可以初始化、到达、等待，并读出到达前的待完成次数。屏障还可以跟踪事务计数，`cp.async` 完成后可以对屏障做到达。还可以执行漏斗移位、带取反的逻辑、统一加载和 `nop`，`trap` 与 `brkpt` 会停止内核。WMMA 还可以执行 `m32n8k16` 和 `m8n32k16`。整数 WMMA 可以用 `s8` 或 `u8` 输入，并在 `s32` 中累加。bf16 WMMA 在 `f32` 中累加。tf32 WMMA 执行 `m16n16k8`，并在 `f32` 中累加。f64 WMMA 执行 `m8n8k4`。`brx.idx` 按索引跳到 `.branchtargets` 列出的标签。`txq` 和 `suq` 可以查询纹理和表面的尺寸与属性。还可以执行标量视频指令 `vadd`、`vsub`、`vabsdiff`、`vmin`、`vmax`、`vshl`、`vshr`、`vmad` 和 `vset`。还可以执行 SIMD 视频指令，对半字或字节并行做算术、平均和比较。`sured` 可以对表面元素做加、最小、最大、与和或归约。`mma.sync` 的 f16 片段也可以在 f16 中累加。还可以执行 `.m8n8k4` 的 `mma.sync`。整数 `mma.sync` 还可以用 `.s4` 或 `.u4` 输入，形状为 `.m16n8k32` 和 `.m16n8k64`。还可以执行 `.m8n8k16` 的 8 位整数乘加和 `.m8n8k32` 的 4 位整数乘加。`mma.sync` 还可以用 f64 输入，形状为 `.m8n8k4`、`.m16n8k4`、`.m16n8k8` 和 `.m16n8k16`。还可以执行 `.b1` 的 `mma.sync`，用 `xor.popc` 或 `and.popc` 累加。还可以执行 `.e4m3` 和 `.e5m2` 的 FP8 `mma.sync`。还可以执行 `.kind::f8f6f4` 的 `mma.sync`，输入可以是 `.e4m3`、`.e5m2`、`.e3m2`、`.e2m3` 或 `.e2m1`。稀疏的 `.kind::f8f6f4` `mma.sp` 使用相同的元素类型，形状为 `.m16n8k64`。带块缩放的 `.kind::mxf8f6f4` `mma.sync` 用 `ue8m0` 缩放 A 的每一行和 B 的每一列。带块缩放的 `.kind::mxf4` 和 `.kind::mxf4nvf4` `mma.sync` 使用紧凑打包的 `.e2m1` 输入，形状为 `.m16n8k64`。稀疏且带块缩放的 `.kind::mxf8f6f4` `mma.sp` 使用形状 `.m16n8k64`，A 的每一行和 B 的每一列各用一个 `ue8m0` 缩放。稀疏且带块缩放的 `.kind::mxf4` 和 `.kind::mxf4nvf4` `mma.sp` 使用形状 `.m16n8k128` 和 4:8 成对稀疏。`callp` 和 `retp` 与 `call` 和 `ret` 一样调用和返回，谓词为假时跳过这次调用或返回。`breakaddr` 压入一个标签，`break` 跳到该标签并弹出它，`ssy` 不改变功能结果。整数结果还可以把零、符号、进位和溢出标志写入谓词，`@%p.cf`、`@%p.sf`、`@%p.zf` 和 `@%p.of` 测试这些标志。`addp` 和 `madp` 会加上这个进位标志，`surst` 与 `sust` 一样写入表面元素。`sst` 为每个线程存一个值，等 CTA 到齐后把非零值和对应线程号写到全局内存。`pmevent` 不改变功能结果。PTXPlus 的 `$` 寄存器与 `%` 寄存器相同，`s[]`、`g[]` 和 `l[]` 分别访问共享、全局和局部内存，也可以带寄存器偏移和后增量。`.lo` 和 `.hi` 读写寄存器的低 16 位和高 16 位。`c[]`、`constant0[]` 和以 `c` 开头的常量操作数读取常量内存。`.ff64`、`.bb64` 和 `.bb128` 把 64 位或 128 位值放在从左到右的 32 位寄存器里，左边是最低的 32 位。PTXPlus 启动时把 `%tid.x`、`%tid.y` 和 `%tid.z` 分别放进 `$r0` 的第 0、16 和 26 位，并把 kernel 参数按声明顺序写到共享内存，起始地址是 `0x10`。以 `l` 开头的操作数访问局部内存，例如 `l0[]`。`setp` 的目标写成 `$p0|$p1` 时，第二个谓词是第一个的否定。目标写成 `$p0\$r1` 时，结果写入寄存器，并在结果为 0 时把谓词置 1。PTXPlus 的普通谓词在零标志为 0 时执行。`.const`、`.shared` 和 `.local` 声明按元素个数乘以元素大小分配，`.const` 声明可以带初始值。后一个常量符号接在前一个后面。`%halfclock` 读出该线程已执行指令数的一半。`call (out), func, (in)` 把调用者的参数传给函数，返回时把函数的返回参数写回 `out`。函数里用 `ld.param` 和 `st.param` 读写这些参数。还可以执行 `tex.1d.v4.f32.s32` 这类向量纹理读取，坐标是有符号整数，结果写成 f32。cuobjdump 写出的 `sin.f32`、`cos.f32`、`lg2.f32`、`ex2.f32`、`rcp.f32`、`rsqrt.f32` 和 `sqrt.f32` 按特殊功能单元执行。`.half` 形式的 `mov`、`add`、`mul`、`rcp` 和 `mul24` 按去掉 `.half` 后的同一条指令执行。还可以执行 cuobjdump 写出的转换：整数目标上的 `cvt.rz` 向零舍入，`cvt.rn` 按最近偶数舍入，以及 `cvt.f32.s32` 和同宽度的有符号、无符号整数转换。大括号寄存器列表里可以有空格，也可以没有空格。还可以执行 `mov.s32`，以及 `cvt.u32.u32`、`cvt.s32.s32` 和 `cvt.b32.b32`。源操作数可以写成 `-%r1` 或 `|%r1|`，分别表示取负和取绝对值。存储和原子操作的源可以是立即数。还可以执行 `bfind.shiftamt`、`div.full.f32` 和 `mov.b64`。f32 的 `add`、`mul`、`mad` 和 `fma` 可以带 `.sat`，结果限制在 0 到 1。还可以执行 `fma.rz.f32`、`mad.rz.f32` 和 `ret.uni`。`prmt` 还可以使用 `f4e`、`b4e`、`rc8`、`ecl`、`ecr` 和 `rc16` 模式。`cvt` 可以带 `.sat`：整数目标钳到该类型的范围，浮点目标钳到 0 到 1。`suld.b` 和 `sust.b` 按字节坐标访问表面，`ld.param.v2` 从打包参数里取出两个 32 位值。无符号比较还可以写成 `lo`、`ls`、`hi` 和 `hs`，位类型可以做相等比较。`cvt` 可以按 `rmi`、`rpi`、`rm`、`rp` 和 `rz` 舍入，f64 的 `add`、`sub`、`mul` 可以带 `.rn`，`mad.sat.s32` 按饱和乘加执行。f32 和 f64 的加减乘除、乘加、平方根和倒数可以带 `.rz`、`.rm` 和 `.rp`。`setp` 可以把比较结果再和另一个谓词做 `and`、`or` 或 `xor`。`vote.sync.uni` 在参与线程的谓词全部相同的时候为真。`mov.b32` 可以把两个 16 位寄存器收成一个 32 位值，也可以拆开；`mov.b64` 对两个 32 位寄存器做同样的事。`cvt.rn.f32.f16` 把 f16 转成 f32，f32 也可以按舍入模式转成 16 位整数。`tex.1d.v2` 按已有的纹理取样返回第一个分量，其余分量写 0。`tex.3d` 按 x、y、z 读取三维纹理。`min.NaN` 和 `max.NaN` 在任一操作数是 NaN 时返回 NaN。f32 可以转成 8 位整数。`add.sat.u32`、`sub.sat.u32` 和 `mad.lo.sat.u32` 把无符号结果钳到 32 位范围，`mad.hi.sat.s32` 把乘积高半与加数之和钳到有符号 32 位范围。`cvt.pack` 把两个饱和后的窄整数装进目标寄存器。`tld4` 按二维坐标取出双线性覆盖的四个纹理样本。`sust.p` 和 `suld.p` 按元素坐标读写表面，`sured` 也可以只写坐标而不写表面名。`mad.wide.u16` 和 `mad.wide.s16` 把 16 位乘积加上 32 位加数。`tex.a1d` 和 `tex.a2d` 先选纹理层再取样，`tex.cube` 按方向选立方体面。`txq` 和 `suq` 的引用可以不带方括号。`min.xorsign.abs.f32` 和 `max.xorsign.abs.f32` 比较绝对值，并用两个源符号的异或作为结果符号。`tex.base`、`tex.level` 和 `tex.grad` 读取已保存的纹理层，非零 LOD 返回 0。还可以读取立方体贴图数组、多重采样纹理，以及 `tld4` 的数组和立方体形式。`ld.param.v4.u32` 和 `ld.param.v2.u64` 可以读取 16 字节参数。`istypep.tex` 与 `barrier.sync` 也可以执行。`min.abs.f32` 和 `max.abs.f32` 比较绝对值。f16 可以做近似特殊函数，以及 `min.xorsign.abs` 和 `max.xorsign.abs`。bf16 可以做加减乘、最小、最大、取负和取绝对值，`bf16x2` 可以做乘。`cvt.rn.f16x2.f32` 和 `cvt.rn.bf16x2.f32` 把两个 f32 装进一个寄存器。`cvt.rna.f16.f32` 在正好一半时向远离零的方向舍入，`cvt.rn.relu.f16.f32` 把负数变成 0。`mad.hi.cc` 和 `mad.lo.cc` 按已有的进位乘加执行。`testp.nan` 判断 NaN。bf16 还可以做乘加，`bf16x2` 可以做乘加、最小、最大、取负和取绝对值。`setp` 可以比较 bf16。f16 和 bf16 可以互相转换。`cvt.rz`、`cvt.rp` 和 `cvt.rm` 可以把 f32 转成 f16。有符号的 `add.cc`、`sub.cc`、`addc`、`subc` 和 `madc` 也可以执行。还可以执行 f16 和 bf16 的稀疏 `mma.sp`。还可以执行 s8 和 u8 的稀疏 `mma.sp`，形状为 `.m16n8k32` 和 `.m16n8k64`。还可以执行 tf32 的稀疏 `mma.sp`，形状为 `.m16n8k8` 和 `.m16n8k16`。还可以执行 `.e4m3` 和 `.e5m2` 的稀疏 `mma.sp`，形状为 `.m16n8k64`。还可以执行 s4 和 u4 的稀疏 `mma.sp`，形状为 `.m16n8k64` 和 `.m16n8k128`。f16 的稀疏 `mma.sp` 也可以用 f16 累加。`istypep` 可以判断一个地址是否指向 `.texref`、`.samplerref` 或 `.surfref`。`cp.async.bulk` 可以在全局内存和共享内存之间拷贝按 16 字节对齐的区间，并完成 mbarrier 事务或 bulk group。warp 内部分支会串行执行两条路径。`.launch` 脚本可以分配设备内存、启动 PTX 并检查读回结果。主机程序可以调用 CUDA 驱动子集来分配内存、拷贝字节、启动 PTX 并读回结果。运行时还提供流、异步拷贝、事件、上下文切换、从内存加载 PTX、函数属性查询、设备复位、占用率查询，以及从 fatbinary、首尾相接的 fatbinary，和 nvcc 传入的 fatbinary 包装结构加载 PTX。完整 PTX/SASS、与真实 CUDA 程序的对接和详细功耗模型尚未实现。图内多周期循环及 GPU 自定义算子属于后续扩展，GPU 性能尚未测量。


## Accel-Sim 输入

运行 `gpusim examples/contention.traceg --verify` 可读取单个已解压、按 CTA 和 warp 分组的文本 kernel trace。解析依据为 [Accel-Sim v1.3.0](https://github.com/accel-sim/accel-sim-framework/blob/v1.3.0/gpu-simulator/trace-parser/trace_parser.cc)，接受 tracer version 3–6。支持可选源码行号及逐地址、基址加步长、基址加差值三种地址编码。访存宽度把动态指令分成 M 或 A。各 warp 按文件顺序分配优先级。分组 trace 把 CTA 放到两个 SM 上，每个 SM 同时只接纳一个 CTA。寄存器、地址和掩码参与记分牌、合并访存、缓存和 DRAM 时序。示例为人工构造。`examples/kernelslist.g` 依次执行一次 `MemcpyHtoD` 和两个 `kernel-issue.traceg`，输出 `total_cycles=34`。`examples/issue6.traceg` 读取 version 6，`examples/kernel-issue.tracez` 读取压缩 kernel。`examples/kernel-issue.traceg.xz` 直接读取压缩分组 trace，输出与未压缩文件相同的 `cycles=2 issued=2 warps=2`。

## 许可证

本项目以 [BSD 3-Clause](LICENSE) 发布。第三方依赖与格式来源见 [NOTICE](NOTICE)。TensorFlow 在配置时下载，其许可以 [TensorFlow 项目](https://github.com/tensorflow/tensorflow/blob/master/LICENSE) 为准。引用方式见 [CITATION.cff](CITATION.cff)。
