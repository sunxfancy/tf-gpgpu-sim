# 贡献指南

感谢关注本项目。这是一个研究原型，欢迎问题报告、文档修正和范围清晰的补丁。

[English](CONTRIBUTING.en.md)

## 行为准则

参与本仓库即表示同意遵守 [行为准则](CODE_OF_CONDUCT.md)。

## 开发环境

1. 安装 CMake 3.21+ 和 C++17 编译器。
2. 配置、构建并运行测试。未设置 `TENSORFLOW_ROOT` 时会自动下载 TensorFlow 2.10 CPU SDK：

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Linux:

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

## 提交变更

1. 从 `main` 开分支。
2. 保持改动聚焦。模型语义变化应同步更新 `docs/design.md` 与 `docs/design.en.md`。
3. 运行两项 CTest。涉及周期模型时，用 `--verify` 对照标量参考实现。
4. 若修改了用户可见行为，同时更新中英文 README。
5. 发起 Pull Request，说明动机、测试方法和结果。

提交即表示你有权提供该贡献，并同意以本仓库的 [BSD 3-Clause](LICENSE) 许可证发布。

## 报告问题

请使用 Issue 模板，并附上操作系统、编译器、TensorFlow SDK 版本、完整命令和输出。安全问题请按 [SECURITY.md](SECURITY.md) 私下报告。
