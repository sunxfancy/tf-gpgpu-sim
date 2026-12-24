// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Xiaofan Sun
#include "driver.hpp"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: cuda_host KERNEL.ptx [--verify]\n";
        return 2;
    }
    bool verify = argc > 2 && std::string(argv[2]) == "--verify";
    try {
        gpusimCuInit();
        auto device = gpusimCuMemAlloc(8);
        std::uint32_t input[2] = {7, 9};
        gpusimCuMemcpyHtoD(device, input, sizeof(input));
        const char* names[2] = {"vec", "count"};
        std::uint64_t values[2] = {device, 2};
        gpusimCuLaunch(argv[1], "addone", 1, 2, names, values, 2, verify);
        std::uint32_t output[2] = {};
        gpusimCuMemcpyDtoH(output, device, sizeof(output));
        gpusimCuMemFree(device);
        if (output[0] != 8 || output[1] != 10) throw std::runtime_error("host result mismatch");
        std::cout << "host_ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
