# 周期模型与 Accel-Sim 接口设计

[English](design.en.md) · [构建与运行](../README.md)

## 设计目标与分层

用 C++17 读取动态 warp 指令流，用 TensorFlow 表达同一周期内的就绪判断与资源仲裁。选择计算图是为了让候选请求、仲裁结果和状态更新之间的依赖可见，便于逐周期验证。宿主 CPU 或 GPU 决定仿真执行速度；目标架构的规则决定报告的模拟周期数。

| 模块 | 当前职责 |
|---|---|
| [trace.cpp](../src/trace.cpp) | 统一读取 `.trace` 与 `.traceg`。分组记录保留 PC、掩码、寄存器、访存宽度和展开后的逐 lane 地址；时序仍使用由这些记录投影出的 A/M 序列。[traceg.cpp](../src/traceg.cpp) 继续解析分组文本。 |
| [model.cpp](../src/model.cpp) | 保存周期规则的标量实现。`--verify` 用它对照计算图的逐周期输出。 |
| [graph.cpp](../src/graph.cpp) | 通过 TensorFlow C ABI 在 C++ 中为给定 warp 数创建计算图和 session，每个周期复用同一张图。 |
| [main.cpp](../src/main.cpp) | 解析参数，维护各 warp 的指令游标、当前周期与完成条件，并打印结果。 |
| [runtime.cpp](../src/runtime.cpp) | 读取 `.launch` 脚本，分配和释放设备内存，做主机到设备和设备间拷贝、按字节填充，启动 PTX，并检查读回结果。设备内存在多次启动之间保留。 |
| [driver.cpp](../src/driver.cpp) | 提供 CUDA 驱动入口：`cuInit`、`cuDeviceGet`、`cuCtxCreate`、`cuMemAlloc`、`cuMemFree`、`cuMemcpyHtoD`、`cuMemcpyDtoH`、`cuModuleLoad`、`cuModuleGetFunction`、`cuLaunchKernel` 和 `cuCtxSynchronize`。启动时按 PTX 入口的参数顺序读取 kernel 参数。驱动入口还包括 `cuMemsetD8` 和 `cuMemsetD32`。运行时入口 `cudaMalloc`、`cudaFree`、`cudaMemcpy`、`cudaMemset` 和 `cudaDeviceSynchronize` 走同一套设备内存。`cudaGetDeviceCount`、`cudaSetDevice`、`cudaGetDevice` 和 `cudaGetLastError` 报告这一个模拟设备。`cudaLaunchKernel` 通过注册的 PTX 路径和入口名启动 kernel。流和事件入口包括 `cudaStreamCreate`、`cudaStreamSynchronize`、`cudaMemcpyAsync`、`cudaEventRecord` 和 `cudaEventElapsedTime`。启动和拷贝在调用返回前完成。事件记录当时累计的模拟周期，经过时间按 1 GHz 把周期换成毫秒。 |

## 一个周期的含义

周期从 0 开始。图输入为当前周期、各 warp 的下一条指令类别、各 warp 最早可发射的周期，以及共享访存槽最早可用的周期。指令类别 0 表示该 warp 已耗尽，1 表示计算，2 表示访存。

1. 所有就绪的计算指令可同时发射，其 warp 在下一周期就绪。
2. 就绪的访存请求按文件中的 warp 出现顺序仲裁。图对候选号取最小值；若槽在本周期可用，获准 warp 和槽均在三个周期后再次就绪。
3. 图输出发射掩码、新的就绪周期和访存槽释放周期。C++ 只推进成功发射的 warp 游标。完成周期包含最后一条指令的延迟。
4. `.traceg` 使用寄存器记分牌：源寄存器或目的寄存器仍被未完成指令占用时，该 warp 本周期不能发射。没有寄存器依赖的后续指令可以在前一条访存完成前发射。普通计算指令 1 周期完成。`div.u32`、`div.s32`、`div.f32`、`div.f64`、`rem.u32`、`rem.s32`、`rcp.approx.f32`、`sqrt.rn.f32`、`sqrt.approx.f32`、`rsqrt.approx.f32`、`sin.approx.f32`、`cos.approx.f32`、`lg2.approx.f32`、`ex2.approx.f32`、`sqrt.rn.f64` 和 `rcp.approx.f64` 走特殊功能单元，4 周期完成。每个 SM 的寄存器堆默认有 4 个 bank。源寄存器编号对 bank 数取模，得到读取的 bank。同一 bank 上每多读一个不同的源寄存器，操作数收集多等 1 周期，收集完成前该 warp 不能发射。不同 warp 的收集可以同时进行。`.trace` 没有寄存器字段，仍按上一条指令完成后再发射。
5. `.traceg` 访存按 128 字节线合并。同一条线只算一次事务。
6. 合并后的线进入写回 L1。默认 4 路全相联。`l1_assoc` 可以改相联度，行数必须能被相联度整除。组号是 `line % (lines / assoc)`。L1 有 4 个 bank，每个 bank 每周期接受一次访问；同一指令里落到同一 bank 的后一条线要多等周期。命中每条线 3 周期。存储把该线标为脏。逐出脏线时再按 L2 和 DRAM 的代价写回。未命中先查两个 SM 共享的写回 L2。默认 8 路全相联。`l2_assoc` 可以改相联度，行数必须能被相联度整除。组号是 `line % (lines / assoc)`。L2 有 4 个 bank，每个 bank 每周期接受一次查找；同一 bank 上后到的查找要等前一次结束。L2 逐出脏线时再写回 DRAM。去程 4 周期，L2 命中 8 周期，回程 4 周期。L2 未命中再访问 DRAM。默认 1 个通道、每个通道 4 个 bank。一条线先按 `line % channels` 选通道，再按 `(line / channels) % banks` 选 bank。已打开的行 10 周期，需要打开新行 30 周期。同一 bank 上后到的请求要等前一个请求结束。不同通道上的请求互不等待。未命中还要经过一条共享互连。这条互连每次传送占用 4 周期；若它仍被占用，后到的请求先等待。没有地址的 `.trace` 访存仍占用 3 个周期。
7. `.shared`、`.local` 和 `.const` 声明会分配符号地址，指令可以用这些符号名。地址也可以写成 `[reg+imm]` 或 `[symbol+imm]`。`ld.param` 支持更多标量类型。共享内存按 32 个 bank、每字 4 字节计。延迟等于同一 bank 上不同地址的最大个数，至少 1 周期。同一地址的多个线程按广播计一次。共享访存不占用全局访存槽。
8. `bar.sync` 让 warp 等到同一 CTA 中尚未结束的 warp 都到达同一屏障后再继续。屏障本身占 1 周期。`bar.arrive` 只报到，不等待。`bar.warp.sync` 只同步本 warp，占 1 周期。`isspacep` 按已声明的共享、常量、局部范围判断地址空间，其余地址视为全局。`bar.red.popc.u32` 在屏障处统计谓词为真的线程数。`bar.red.and.pred` 和 `bar.red.or.pred` 对谓词做与、或归约。`cp.async` 把全局内存字节拷到共享内存，时序按全局访存计。`cp.async.wait_group` 和 `cp.async.wait_all` 等到本 warp 尚未完成的这些拷贝结束。加载、存储和原子操作接受 `.volatile`、`.relaxed`、`.acquire` 和 `.release`。`atom.add.f32` 和 `atom.add.f64` 按浮点相加。
9. 常量加载进入每个 SM 自己的常量缓存：默认 4 路全相联，每线 64 字节。`const_assoc` 可以改相联度。命中 2 周期。未命中支付去程 4 周期、DRAM 行延迟和回程 4 周期。未命中时若共享互连仍忙，还要先等待。常量加载不占用全局访存槽。
10. 每条已发射指令计入活动能量：计算和屏障 1，共享访存 4，常量访存 3，全局或局部访存 8。特殊功能单元指令再加 2。分组全局访存命中 L1 再加 1，未命中再加 4；若 L2 也未命中，再加 8。结果行打印 `energy`，以及 `l1_hit`、`l1_miss`、`l2_hit` 和 `dram`。另外打印寄存器读次数 `rf_reads`，共享、常量、纹理访问次数，以及互连传送次数 `xbar`。活动能量再按部件打印：`alu_energy`、`sfu_energy`、`shared_energy`、`const_energy`、`tex_energy` 和 `mem_energy`，它们的和等于 `energy`。每次寄存器读计 1，打印为 `rf_energy`。每个 SM 每个周期再计入漏电能量，默认 2。`leakage` 是漏电合计，`total_energy` 是活动能量加漏电。`--config` 可以改每个 SM 每周期的漏电。
11. 每个 SM 有 4 个 MSHR。未命中占用一个 MSHR 直到完整延迟结束，但访存端口下一周期即可再接收请求。MSHR 用尽时，新的未命中不能发射。
12. 分组 trace 和 PTX 默认使用两个 SM。每个 SM 每个周期选择一个已就绪的 warp 发射，并各自保有 L1 和访存槽。默认调度是轮询。`scheduler gto` 改为贪心再最老：上一周期发射的 warp 若仍可发射就继续发射，否则选择等待最久的 warp。每个 SM 同时只接纳一个 CTA；多出来的 CTA 等到有 SM 空出后再进入。普通 `.trace` 仍允许所有就绪 warp 在同一周期发射，并共用一个访存槽。`--config` 可以改 SM 数、每 SM 的 CTA 数、MSHR 数、L1/L2/常量/纹理缓存行数、L1 bank 数、L1 相联度、L2 bank 数、L2 相联度、常量缓存相联度、纹理缓存相联度、DRAM bank 数、DRAM 通道数、寄存器 bank 数和 `scheduler`。未给出的项保持上述默认值。`icache_lines` 默认为 0，表示不模拟指令缓存。大于 0 时，每个 SM 有自己的指令缓存，每行 4 条指令。未命中时该 warp 不能发射，填充需要 16 周期加上 DRAM 行延迟。若共享互连仍忙，填充还要先等待，并占用这条互连 4 周期。

例如，若同一 SM 上两个 warp 在周期 0 请求访存，首个 warp 占用该 SM 的槽。不同 SM 可以在同一周期各自发射一条访存。

## Trace 兼容范围

简单文本输入用 A/M 表示计算与访存。扩展名为 `.traceg` 时，读取单个已解压的 kernel，接受 tracer version 3–5。读取器处理可选源码行号、PC、活跃掩码、寄存器、SASS 助记符和访存字段，按掩码读取逐地址、基址加步长或基址加差值编码。仅访存宽度是否为零决定时序类别。地址、寄存器、PC 和掩码会保留，供记分牌、合并访存、L1、DRAM 和 `--dump` 使用。扩展名为 `.ptx` 时，先执行文档中列出的 PTX 子集，再把动态指令送进同一套时序模型。当前支持 `mov.u32`、`mov.u64`、`mov.f32`、`cvt.f32.u32`、`cvt.u32.f32`、`cvta.to.global.u64`、`ld.param.u32`、`ld.param.u64`、`mul.wide.u32`、`mul.wide.s32`、`mul.lo.u32`、`mul.lo.s32`、`mul.hi.s32`、`add.u64`、`add.u32`、`add.s32`、`sub.u64`、`sub.u32`、`sub.s32`、`add.f32`、`sub.f32`、`mul.f32`、`div.f32`、`rcp.approx.f32`、`sqrt.rn.f32`、`sqrt.approx.f32`、`min.f32`、`max.f32`、`abs.f32`、`mad.f32`、`mad.lo.u32`、`mad.lo.s32`、`mad.wide.u32`、`mad.wide.s32`、`fma.rn.f32`、`min.u32`、`max.u32`、`min.s32`、`max.s32`、`rem.u32`、`rem.s32`、`div.u32`、`div.s32`、`abs.s32`、`and.b32`、`or.b32`、`xor.b32`、`not.b32`、`shl.b32`、`shr.u32`、`shr.s32`、`mul.hi.u32`、`clz.b32`、`popc.b32`、`brev.b32`、`bfe.u32`、`bfi.b32`、`prmt.b32`、`set` 比较并写入 0 或 `0xffffffff`、`lop3.b32`、`activemask.b32`、`sad.u32`、`sad.s32`、`prefetch.global`、`cvt.rn.f32.s32`、`rsqrt.approx.f32`、`sin.approx.f32`、`cos.approx.f32`、`lg2.approx.f32`、`ex2.approx.f32`、`bfind.u32`、`bfind.s32`、`bmsk.clamp.b32`、`bmsk.wrap.b32`、`fns.b32`、`redux.sync.add.u32`、`redux.sync.min.u32`、`redux.sync.max.u32`、`redux.sync.and.b32`、`redux.sync.or.b32`、`redux.sync.xor.b32`、`cp.async.ca.shared.global`、`cp.async.cg.shared.global`、`cp.async.commit_group`、`cp.async.wait_group`、`cp.async.wait_all`、`isspacep.global`、`isspacep.shared`、`isspacep.local`、`isspacep.const`、`bar.warp.sync`、`mad.hi.u32`、`mad.hi.s32`、`abs.f64`、`neg.f64`、`min.f64`、`max.f64`、`mad.f64`、`fma.rn.f64`、`sqrt.rn.f64`、`rcp.approx.f64`、`add.cc.u32`、`addc.u32`、`addc.cc.u32`、`sub.cc.u32`、`subc.u32`、`subc.cc.u32`、`add.cc.u64`、`addc.u64`、`addc.cc.u64`、`sub.cc.u64`、`subc.u64`、`subc.cc.u64`、`mad.cc.lo.u32`、`madc.lo.u32`、`madc.lo.cc.u32`、`mad.cc.hi.u32`、`madc.hi.u32`、`madc.hi.cc.u32`、`slct`、`copysign.f32`、`copysign.f64`、`testp`、`clz.b64`、`popc.b64`、`brev.b64`、`bfind.u64`、`bfind.s64`、`bfe.u64`、`szext`、`neg.s32`、`neg.f32`、`selp.u32`、`selp.s32`、`selp.b32`、`selp.u64`、`selp.f32`、`setp.ge.u32`、`setp.gt.u32`、`setp.lt.u32`、`setp.le.u32`、`setp.eq.u32`、`setp.ne.u32`、`setp.ge.s32`、`setp.gt.s32`、`setp.lt.s32`、`setp.le.s32`、`setp.eq.s32`、`setp.ne.s32`、`setp.ge.f32`、`setp.gt.f32`、`setp.lt.f32`、`setp.le.f32`、`setp.eq.f32`、`setp.ne.f32`、`and.pred`、`or.pred`、`xor.pred`、`not.pred`、`bra`、`bra.uni`、`ld.global.nc.u32`、`ld.global.u32`、`ld.global.f32`、`ld.global.u64`、`ld.global.f64`、`st.global.u32`、`st.global.f32`、`st.global.u64`、`st.global.f64`、`ld.shared.u32`、`ld.shared.u64`、`st.shared.u32`、`st.shared.u64`、`ld.const.u32`、`ld.const.f32`、`ld.const.u64`、`ld.const.f64`、`ld.local.u32`、`ld.local.u64`、`st.local.u32`、`st.local.u64`，以及这些空间上的 8 位、16 位和有符号加载，还有 `v2`、`v4` 形式。功能内存按字节保存。`gpusim.mem` 和 `gpusim.expect` 在数值不超过 32 位时读写 4 字节，否则读写 8 字节。全局和共享空间上的 atom 与 red，支持 add、exch、cas、min、max、and、or、xor、inc、dec，以及 64 位和有符号 min、max、`vote.ballot.b32`、`vote.any.pred`、`vote.all.pred`、`vote.sync.ballot.b32`、`vote.sync.any.pred`、`vote.sync.all.pred`、`match.any.sync.b32`、`match.all.sync.b32`、`shfl.idx.b32`、`shfl.up.b32`、`shfl.down.b32`、`shfl.bfly.b32` 以及对应的 `shfl.sync` 形式、`bar.sync`、`bar.arrive`、`bar.red.popc.u32`、`membar.cta`、`membar.gl`、`membar.sys`、`mov.f64`、`add.f64`、`sub.f64`、`mul.f64`、`div.f64`、`cvt.f64.f32`、`cvt.f32.f64`、`tex.1d.u32`、`suld.1d.u32`、`suld.2d.u32`、`sust.1d.u32`、`sust.2d.u32`、`call`、`call.uni`、`ret` 和 `exit`。内存屏障等到本 warp 尚未完成的访存结束。`membar.cta`、`membar.gl` 和 `membar.sys` 在时序上使用同一等待。`tex.2d.u32` 按 x、y 读取。纹理元素由 `// gpusim.tex` 或 `// gpusim.tex2` 提供。`suld` 和 `sust` 读写表面元素，元素由 `// gpusim.surf` 或 `// gpusim.surf2` 提供。表面访问走纹理缓存。纹理加载进入每个 SM 的纹理缓存：默认 4 路全相联。`tex_assoc` 可以改相联度。命中 2 周期，未命中支付互连和 DRAM。未命中时若共享互连仍忙，还要先等待。函数参数通过寄存器传递，`call` 保存返回地址，`ret` 返回调用点。shuffle 从同一 warp 的源 lane 取值；源 lane 不活跃或超出 clamp 时保留本线程原值。局部内存按线程分开保存，时序地址把线程号放在高 32 位，因此不同线程的同一局部地址不会合并成一次访存。常量内存由 `// gpusim.const` 初始化。原子加在同一 warp 内按线程顺序执行，并返回旧值。参数值由 `// gpusim.param` 提供。`// gpusim.grid` 给出 CTA 数量，默认 1。功能执行按 CTA 顺序进行，每个 CTA 有自己的共享内存；时序模拟再把这些 CTA 按 SM 容量准入。`%tid`、`%ntid`、`%ctaid` 和 `%nctaid` 的 x、y、z 分量来自这次发射。`%laneid` 是 warp 内的 lane 号，`%warpid` 是 CTA 内的 warp 号，`%nwarpid` 是该 CTA 的 warp 数。还支持 `cvt.u64.u32`、`cvt.s64.s32`、`cvt.u32.u64` 和 `cvt.s32.s64`。`// gpusim.threads` 和 `// gpusim.grid` 可以写成一个、两个或三个维度。同一 warp 内线程走到不同 PC 时，先执行较低的 PC，再执行另一条路径，并在 PC 重新一致后汇合。对照版本固定为 [Accel-Sim v1.3.0 解析器](https://github.com/accel-sim/accel-sim-framework/blob/v1.3.0/gpu-simulator/trace-parser/trace_parser.cc)。

当前入口只接收单文件，压缩输入需预先解压。多 kernel 命令列表、二进制 tracez 和 v6 扩展尚未接入。引入缓存、合并访存或寄存器记分牌时，应先扩充解析器输出，保留逐 lane 地址、宽度和寄存器依赖。

## 验证与性能路线

本机 Linux x64 与 GCC、TensorFlow 2.10 CPU SDK 上，CTest 已通过。分组样例是人工构造的两个 CTA，覆盖三种地址编码，结果为 `cycles=61 issued=5 warps=2 energy=43 leakage=244 total_energy=287 l1_hit=1 l1_miss=2 l2_hit=1 dram=1`。`--verify` 比较同一输入下两个实现的逐周期输出。真实 NVBit trace 的互操作性、与 Accel-Sim 或硬件的周期相关性，以及 R9700 的运行性能仍待验证。[分组样例](../examples/contention.traceg) · [测试定义](../CMakeLists.txt)

当前每周期调用一次 SessionRun 并回传状态。下一步可先用同一份真实 trace 检查动态指令数和每个 warp 的顺序，再分别测单实例耗时与多配置吞吐。若瓶颈来自主机调度，可将多周期循环移入图；若集中在仲裁，可保留相同输入输出契约并实现 GPU 自定义算子。NVIDIA 路径可用 CUDA；R9700 路径需先验证 TensorFlow/ROCm 与 HIP 算子工具链。若要求整个区域经 XLA 编译，还需提供对应的 lowering 或 custom call。[TensorFlow 自定义算子](https://www.tensorflow.org/guide/create_op) · [OpenXLA custom call](https://openxla.org/xla/custom_call)

## 相关工作

- Accel-Sim 在 GPGPU-Sim 性能模型上加入 SASS trace 前端。项目借鉴前后端分离并复用输入格式，当前时序规则由本项目独立定义。[Accel-Sim 项目](https://accel-sim.github.io/)
- GPGPU-Sim 并行化研究讨论计算核心、时钟域与共享资源的并行边界，可用于选择性能实验的争用场景。[并行化研究](https://drops.dagstuhl.de/storage/01oasics/oasics-vol141-parma-ditam2026/html/OASIcs.PARMA-DITAM.2026.6/OASIcs.PARMA-DITAM.2026.6.html)
- GEM 用 CUDA 加速 RTL 仿真，可参考其分区和同步设计。RTeAAL Sim 用稀疏张量代数表达 RTL 仿真，其原型在 CPU 上评估。两项工作的建模粒度均低于本项目的 warp 级模型。[GEM](https://github.com/NVlabs/GEM) · [RTeAAL Sim](https://arxiv.org/abs/2601.18140)
