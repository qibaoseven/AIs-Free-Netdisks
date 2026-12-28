# iOSNative 产物清单（2026-12-26，更新至 2026-12-28）

构建环境：Linux x86_64（2 核 / 4 GB RAM，无 Mac/Xcode），Nyxian `iPhoneOS26.5.sdk`，Clang 24 测试版（`toolchain/ios-clang24`）+ Swift 6.3.2 clang 21.1 + xtool `ld64.lld`。
全部产物目标三元组：`arm64-apple-ios17.0`，Mach-O 的 `LC_BUILD_VERSION` 均为 `platform ios, minos 17.0, sdk 26.5`。
校验结果见 `logs/verify.log`（`ALL CHECKS PASSED`）；逐文件 SHA-256 见 `dist/MANIFEST.sha256`（1821 行）。

## 1. 可执行文件（`dist/bin/`，55 MB）

| 文件 | 版本 | 大小 | 说明 |
|---|---|---:|---|
| `git` | 2.56.1 | 4.0 MB | 静态链接 OpenSSL 3.6.5 / zlib；启用 PCRE2；HTTPS 通过 helper 完成 |
| `git-remote-http` | 2.56.1 | 8.4 MB | 静态链接 libcurl 8.24.0 + OpenSSL + zlib/zstd；提供 HTTP/HTTPS transport |
| `git-remote-https` | — | 符号链接 | 指向 `git-remote-http` |
| `gh` | 2.108.0 | 37 MB | Go 1.27.5 `GOOS=ios GOARCH=arm64 CGO_ENABLED=1`，外部链接 `ios-clang` |
| `curl` | 8.24.0 | 6.2 MB | 静态 OpenSSL/zlib/zstd，关闭 LDAP/SSH/HTTP2/libpsl |
| `curl-config` / `pcre2-config` | — | 脚本 | 供 pkg-config/交叉构建使用 |

使用 Git 的 HTTPS 功能时，把 `GIT_EXEC_PATH` 指向包含 `git-remote-https` 的目录（如 App 的 Resources 目录）。

## 2. 静态库与头文件（`dist/lib/` 48 MB，`dist/include/` 6.8 MB / 439 个头文件）

| 库 | 版本 | 大小 | 备注 |
|---|---|---:|---|
| `libssl.a` / `libcrypto.a` | OpenSSL 3.6.5 | 1.5 MB / 8.3 MB | `ios64-cross`，含 arm64 asm |
| `libcurl.a` | curl 8.24.0 | 1.4 MB | 静态 OpenSSL/zlib/zstd |
| `libsqlite3.a` | SQLite 3.50.4 | 1.8 MB | amalgamation；开启 FTS5/JSON1/RTREE |
| `libmlx.a` | MLX 0.33.0 | 32 MB | **Metal GPU 后端 + CPU（Accelerate）**；离线全 JIT（内嵌核心 `.metal`，设备端 `newLibraryWithSource` 编译）；补丁 `patches/mlx-0.33.0-ios.patch` |
| `libz.a` | zlib 1.3.1 | 109 KB | 静态 |
| `libzstd.a` | zstd 1.5.7 | 869 KB | 静态，多线程关闭 |
| `liblzma.a` | xz 5.8.5 | 255 KB | CMake 构建 |
| `libbz2.a` | bzip2 1.0.8 | 73 KB | 静态 |
| `liblz4.a` | lz4 1.12.0 | 202 KB | 静态 |
| `libyaml.a` | libyaml 0.2.7 | 145 KB | 静态 |
| `libexpat.a` | expat 2.11.0 | 240 KB | 静态 |
| `libpcre2-8.a` / `libpcre2-posix.a` | PCRE2 10.50 | 408 KB / 5 KB | JIT 关闭 |
| `libffi.a` | libffi 3.8.3 | 56 KB | 静态 |

综合 smoke 程序（zlib + SQLite + OpenSSL + PCRE2 + curl + yaml + expat + MLX + Accelerate）已成功链接为 arm64 iOS Mach-O。

## 3. CPython 3.15.2（`dist/python/`，81 MB）

| 项目 | 大小 / 数量 | 说明 |
|---|---:|---|
| `Python.framework/Python` | 5.5 MB | arm64 iOS 动态库，`@rpath/Python.framework/Python` |
| `Python.framework/Headers/` | — | CPython 头文件（含 `pyconfig.h`） |
| `lib/libpython3.15.a` | 35 MB | 静态库 |
| `bin/python3.15` | 49 KB | iOS arm64 launcher（链接 `-framework Python`） |
| `bin/python3.15-config` | 脚本 | 交叉编译辅助 |
| `lib/python3.15/` | 34 MB / 699 个 `.py` | 标准库（已去掉 `test`、`idlelib`、`tkinter`、`ensurepip` 与 `__pycache__`） |
| `lib/python3.15/lib-dynload/` | 67 个 `.so` / 19 MB | 全部为 arm64 iOS dylib；含 `_ssl`、`_hashlib`、`_sqlite3`、`_ctypes`、`zlib`、`_bz2`、`_lzma`、`_zstd`、`_uuid` 等 |
| `lib/python3.15/site-packages/` | 1.9 MB | `requests` 2.34.2 + `urllib3` 2.8.1 + `certifi` 2026.11.20 + `idna` 3.22 + `charset_normalizer` 3.5.3（纯 Python） |

构建汇总：`Checked 116 modules (36 built-in, 67 shared, 12 n/a on ios-17.0-arm64-iphoneos, 0 disabled, 1 missing, 0 failed on import)`。
唯一缺失的可选加速模块是 `_decimal`（纯 Python 的 `_pydecimal.py` / `decimal.py` 回退仍在包内）。

本地补丁：
- `Modules/_uuidmodule.c`：iOS 的 libuuid 没有 `uuid_generate_time_safe()`，补丁 `#undef HAVE_UUID_GENERATE_TIME_SAFE` 后回退到 `uuid_generate_time()`（配合 `MODULE__UUID_CFLAGS=-I$IOS_SDK/usr/include/uuid`、`MODULE__UUID_LDFLAGS=` 避免误用宿主 `/usr/include/uuid` 与 `-luuid`）。

## 4. 未构建 / 阻塞项

| 用户要求 | 状态 | 依据 |
|---|---|---|
| Clang 24（测试版） | ✅ 已采用 | `Debian clang 24.0.0` 测试版作为 iOS 交叉编译器（`toolchain/ios-clang24` / `ios-clang++24`），见 README |
| 最新 GCC 16.2 | 未构建 | GCC 不支持 `arm64-apple-ios` 目标，也没有 iOS libSystem/ObjC ABI 支持 |
| Node.js 26 | ✅ 26.15.1 已建 | V8 jitless/lite 解释执行；见 README 与下方 Node 章节 |
| NumPy / SciPy | ✅ 已交叉编译 | 已装入 Python 3.15 site-packages（Meson 交叉文件 `toolchain/ios-meson-cross.ini` / `ios-scipy-cross.ini`） |
| MLX Metal GPU | ✅ 已构建并链接验证 | 见下方 MLX Metal 章节；Linux 无法做真机 GPU 执行验证 |
| PyTorch iOS (Metal) | ✅ v2.8.0 已建 | 官方 iOS Metal/MPSCNN 后端（`at::kMetal`，非 macOS 的 `torch.backends.mps`）；Python 绑定见下方 `torch_ios` |

## 5. 复现

```bash
cd Native/iOSNative
./scripts/build_base_libs.sh   # 15 个基础库（OpenSSL/curl/SQLite/...）
./scripts/build_tools.sh       # git 2.56.1（HTTPS）+ gh 2.108.0
./scripts/build_mlx_metal.sh    # MLX 0.33.0 Metal GPU + CPU（离线全 JIT）
./scripts/build_python.sh      # CPython 3.15.2 framework + stdlib + requests
./scripts/verify.sh            # 全量 Mach-O 平台校验 + 生成 MANIFEST.sha256
```

## Node.js 26.15.1（iOS arm64，无 JIT）— 2026-12-27 新增

- 位置：`dist/node/`（153 MB）；`dist/node/bin/node`（43 MB）、`dist/node/lib/*.a`（32 个静态库，105 MB）、`dist/node/include/node/`（Node/V8/OpenSSL/uv 等头文件）。
- 校验：`file` 为 `Mach-O 64-bit arm64 executable`；`LC_BUILD_VERSION platform ios, sdk 26.5, minos 17.0`；`_main` 与 `_node_module_register` 符号存在；`v26.15.1`、`--jitless`、`v8_enable_lite_mode: 1` 字符串存在；动态依赖仅 `CoreFoundation`、`Security`、`libSystem.B.dylib`、`libc++.1.dylib`。
- 构建：GitHub Actions workflow `build-node.yml`，run `52081343150`（job `161038582317`）PASS，输出提交 `5d6afa2`（`ci-output-node`，同时保存在共享仓库分支 `node-ios-26.15.1-arm64`）。
- 源码/补丁：`patches/node-v26.15.1-ios.patch`（v8-lite、uv、abseil、c-ares、iOS `SecTrustSettings` 回退等）；CI 脚本 `ci/build-node-collect.sh`；release 包 `release/Node-v26.15.1-iOS-arm64-2026-12-27.tar.gz`。
- 限制：iOS 禁止 JIT，V8 采用 `--jitless` + lite 模式解释执行；Linux 上无法运行 iOS 二进制，未做真机运行验证。

## PyTorch v2.8.0 iOS arm64 Metal/MPSCNN — 2026-12-28 新增

- 位置：`dist/pytorch/`（161 MB；`include/`、`lib/`、`share/`、`lib/cmake/`）。
- 库：`libtorch_cpu.a` 105 MB（560 个 Mach-O arm64 对象，含 `MetalAten.mm.o`、`MetalContext.mm.o`、`MPSCNN*.mm.o`、`MPSImage*.mm.o` 等，1066 个 Metal/MPSCNN 符号）、`libc10.a` 1.6 MB、`libeigen_blas.a` 1.3 MB、`libtorch.a`、`libfmt.a`、`libcpuinfo.a`、`libpthreadpool.a`。
- 校验：抽样对象 `file` = `Mach-O 64-bit arm64 object`，`LC_BUILD_VERSION platform ios, sdk 26.5, minos 17.0`；`libtorch_cpu` 中 `MetalContext.mm.o` 含 `OBJC_CLASS_$_MetalContext`，`MPSCNNConvOp.mm.o` 含 `OBJC_CLASS_$_MPSCNNConvOp`。
- 构建：GitHub Actions `build-pytorch-linux.yml`，run `52305380391` PASS（19m15s）；脚本 `ci/build-pytorch-ios-linux.sh`；补丁 `ci/patches/pytorch-v2.8.0-ios.patch`；输出分支 `pytorch-ios-2.8.0-arm64-metal`（commit `6b8fdf1`）。参数：`USE_PYTORCH_METAL=ON`、`BUILD_LITE_INTERPRETER=ON`、`TRACING_BASED=OFF`、`BUILD_SHARED_LIBS=OFF`、MinSizeRel，Clang 24 + iPhoneOS26.5 SDK + ld64.lld。
- 说明：这是官方 iOS Metal 后端（`at::kMetal` + MPSCNN/MPS），不是 macOS 专属的 `torch.backends.mps`；Metal shader 由 PyTorch 在运行时从内嵌 `MetalShaders.h` 编译，因此无离线 `metal` 编译器也可构建。未做真机推理验证。
- release：`release/PyTorch-v2.8.0-iOS-arm64-Metal-2026-12-28.tar.gz`（29 MB，SHA-256 `6f27713d386e357d2bf65834988677a1599acc9870b5147730041bc758a6edc8`）。

## ANEForge 0.5.0 iOS arm64 — 2026-12-28 新增

- Python 包：`dist/python/lib/python3.15/site-packages/aneforge/`（PyPI 0.5.0，纯 Python + NumPy）；`_lib/libane_e5rt_dispatch.dylib` 88 KB（Mach-O arm64，`platform ios, sdk 26.5, minos 17.0`，依赖 Foundation/libobjc/libc++/libSystem，运行时 `dlopen("/System/Library/PrivateFrameworks/Espresso.framework/Espresso")` 调用 `e5rt_*`）。
- invoker 交叉编译通过：`layer_invoker`、`rank_invoker`、`sdpa_invoker`、`persistent_worker` 均为 arm64 iOS 17+ 可执行文件（Foundation/IOSurface）。
- 说明：上游通过 `xcrun clang++` 运行时编译并 `subprocess` 执行 invoker；普通 iOS App 沙盒不允许 `fork/exec`，且无 xcrun，因此仅核心 ctypes dylib 路线可直接用，bridge 算子需改造为进程内 dylib 调用。ANE 走私有 Espresso 框架，仅侧载/越狱/测试用途，不能上架 App Store。
- release：`release/ANEForge-0.5.0-iOS-arm64-2026-12-28.tar.gz`（377 KB，SHA-256 `551da701ada70ae65abcb809890d843b5aa47daf45cf42ee7efe6b8fc0c0e2ce`）。


## MLX 0.33.0 iOS arm64 Metal GPU + CPU — 2026-12-28 新增

- 位置：`dist/lib/libmlx.a`（32 MB，109 个对象；CPU-only 旧版备份 `build/mlx/libmlx-cpu-only-backup.a`），头文件 `dist/include/mlx/`。
- 组成：CPU 后端（Accelerate BLAS）+ Metal 后端全部对象（`MetalAllocator`、`MetalContext`、`metal.cpp`、`jit_kernels.cpp`、`jit_extra_kernels.cpp`、`conv`/`scaled_dot_product_attention`/`quantized`/`softmax`/`rope`/`sort`/`reduce`/`random` 等），全部 arm64 iOS 17+。
- 离线全 JIT 方案（`patches/mlx-0.33.0-ios.patch`，构建脚本 `scripts/build_mlx_metal.sh`）：`MLX_METAL_JIT=ON` 且 `MLX_METAL_JIT_ONLY`；原先必须预编译的 12 个核心 `.metal`（+`fence`）由 `scripts/gen_mlx_jit_extra.py` 内联进 `jit_extra_kernels.cpp`，`device.cpp` 的 `load_default_library` 改用 `newLibraryWithSource` 从内嵌源码编译默认库；`make_compiled_preamble.sh` 改用 `ios-clang24` + `toolchain/metal-stubs` 伪 Metal 头预处理。其余 Metal 算子使用 MLX 自带 `MLX_METAL_JIT` 运行时编译。设备端 Metal shader 编译是公共 API，不是 CPU 代码 JIT。
- 链接验证：`toolchain/lib/libclang_rt.ios.a` 增补 `___isPlatformVersionAtLeast` / `___isPlatformOrVariantPlatformVersionAtLeast`（`@available` 检查需要）；`set_default_device(Device::gpu)` + `matmul` C++ 冒烟程序成功链接为 iOS 17 arm64 Mach-O（`-framework Metal -framework Foundation -framework Accelerate -framework QuartzCore`）。
- 限制：Linux 无法运行 iOS Metal，GPU 真机执行未验证；首次 GPU 调用有数秒 shader 运行时编译开销。
- release：`release/MLX-v0.33.0-iOS-arm64-Metal-2026-12-28.tar.gz`（5.7 MB，SHA-256 `c809796cfcb59fbe5fb96839059622569d96a205a7edf8ec68dcde2b15c32696`）。

## torch_ios 2.8.0 — PyTorch iOS Python 绑定（CPython 3.15 arm64）— 2026-12-28 新增

- 位置：`dist/python/lib/python3.15/site-packages/torch_ios/`（`_torch_ios.cpython-315-iphoneos.so` 68 MB、`__init__.py`、`README.md`）；源码 `src/torch-ios/torch_ios/`；构建脚本 `scripts/build_torch_ios_py.sh`。
- 方式：PyTorch 2.8 对 iOS/Android 移动构建强制 `BUILD_PYTHON=OFF`，因此用原生 CPython C API 写扩展并静态链接 LibTorch-Lite (`libtorch_cpu.a`/`libc10.a` 等) + Metal/MPS/MPSGraph。Mach-O arm64，`LC_BUILD_VERSION platform ios sdk 26.5 minos 17.0`，`LC_ID_DYLIB @rpath/torch_ios/_torch_ios.cpython-315-iphoneos.so`，依赖 `@rpath/Python.framework/Python` 及系统框架。
- API：`torch_ios.load(path, device="metal"|"cpu")` 加载手机端可执行的 `.ptl`（`_save_for_lite_interpreter` 导出，`torch::jit::_load_for_mobile`）；模块 `forward(...)` / `run_method(name, ...)` / `named_parameters()`；numpy/缓冲区 ↔ IValue 张量自动转换，`device="metal"` 时输入在 `torch::kMetal` 上执行、输出回 CPU。
- 验证：Linux 宿主用同源码（g++ C++20 + 宿主 torch 2.16 CPU + Python 3.12）加载 `.ptl` 并数值回归通过（`allclose=True`）；iOS 产物通过 Mach-O 平台与符号检查（`_PyInit__torch_ios`、`_load_for_mobile`）。Metal 真机推理未验证。
- release：`release/torch_ios-2.8.0-iOS-arm64-Python315-2026-12-28.tar.gz`（15 MB，SHA-256 `091556da5e825616e025a130d322cbbc29365fd5f4342e10f1c5934b4176c6f5`）。
