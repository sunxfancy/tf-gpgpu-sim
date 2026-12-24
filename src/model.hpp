#pragma once
#include <vector>

struct Step {
    std::vector<int> issued;
    std::vector<int> ready;
    int memory_free;
};

// opcode[i]: 0 表示 warp 已耗尽，1 表示计算，2 表示访存。
// 语义必须与当前 reference() 完全一致：
// 1. cycle < ready[i] 或 opcode[i] == 0 时，该 warp 本周期不发射。
// 2. 就绪的计算指令可以同时发射，ready 变为 cycle + 1。
// 3. 就绪的访存按 warp 下标从小到大仲裁；只有 memory_free <= cycle 时才能占用共享访存槽。
// 4. 获准的访存使该 warp 和槽都在 cycle + 3 再次就绪。
// 5. 未发射的 warp 保持原来的 ready。
Step scalar_step(int cycle,
                 const std::vector<int>& opcode,
                 const std::vector<int>& ready,
                 int memory_free);
