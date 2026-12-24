# Contributing

Thanks for your interest in this research prototype. Bug reports, documentation fixes and focused patches are welcome.

[中文](CONTRIBUTING.md)

## Code of conduct

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

1. Install CMake 3.21+ and a C++17 compiler.
2. Configure, build and test. If `TENSORFLOW_ROOT` is unset, configure downloads the TensorFlow 2.10 CPU SDK:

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

## Submitting changes

1. Branch from `main`.
2. Keep the change focused. If cycle semantics change, update both `docs/design.md` and `docs/design.en.md`.
3. Run both CTest cases. For cycle-model changes, use `--verify` against the scalar reference.
4. If user-visible behavior changes, update both README files.
5. Open a pull request that states the motivation, test method and results.

By submitting a contribution, you confirm that you have the right to provide it and that you agree to license it under the repository [BSD 3-Clause License](LICENSE).

## Reporting issues

Please use the issue templates and include the operating system, compiler, TensorFlow SDK version, full command and output. Report security issues privately as described in [SECURITY.md](SECURITY.md).
