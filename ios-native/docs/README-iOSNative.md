# iOSNative — 在 Linux 上原生交叉编译 iOS arm64 工具与库

本目录用于**绕开 iSH**，直接为 iOS 17+ / arm64 交叉编译原生 Mach-O 静态库与可执行文件。
编译环境是 Linux x86_64（无 Mac / Xcode，2 核 / 4 GB 验证通过），使用：

- Nyxian 项目提供的 `iPhoneOS26.5.sdk`
- Swift 6.3.2 工具链里的 clang 21 / llvm-ar，以及 xtool toolset 中的 `ld64.lld`（LLVM 21.1.6）
- 自建包装器 `toolchain/ios-clang` / `ios-clang++`：固定 `-target arm64-apple-ios17.0`、`-isysroot`，链接时显式传 `-arch arm64 -platform_version ios 17.0 26.5 -syslibroot` 并走 `ld64.lld`

> 说明：Swift 工具链自带的 `ld64.lld` 对 iOS 平台直接报错；必须用 xtool 下载的 `toolset/bin/ld64.lld` 并显式传 `-platform_version`。`ld64.lld` 仍会打印 "does not support linking for platform iOS. Proceed at your own risk." 警告，但已能生成 `LC_BUILD_VERSION platform ios` 的 Mach-O。链接含软浮点/compiler-rt 符号（如 `___divsc3`）的 C++ 代码时还需要加 `-lclang_rt.ios`。

## 快速使用

```bash
cd Native/iOSNative
source toolchain/env.sh                     # 设置 CC/CXX/AR/PREFIX/IOS_SDK
# 典型编译 / 链接：
$CC -O2 -Ifoo/include -c foo.c -o foo.o
$CXX -std=c++20 main.cpp -I$PREFIX/include -L$PREFIX/lib -lmlx -lcurl -lssl -lcrypto \
  -lsqlite3 -lpcre2-8 -lz -lclang_rt.ios -framework Accelerate -framework Security \
  -framework CoreFoundation -framework SystemConfiguration -o demo
./scripts/verify.sh                         # 检查 Mach-O 平台并生成 dist/MANIFEST.sha256
```

复现构建（源码包在 `src/`，编译在 `build/`，产物在 `dist/`，脚本均已通过 `bash -n`）：

```bash
./scripts/build_base_libs.sh   # zlib/zstd/xz/bzip2/lz4/sqlite/expat/pcre2/libffi/libyaml/openssl/curl
./scripts/build_tools.sh       # git 2.56.1（HTTPS）+ gh 2.108.0
./scripts/build_mlx_metal.sh    # MLX 0.33.0 Metal GPU + CPU（离线全 JIT 补丁）
./scripts/build_python.sh      # CPython 3.15.2 framework + stdlib + requests
./scripts/verify.sh            # 全量校验 + 哈希
```

完整产物表、体积和未构建项见 [`MANIFEST.md`](MANIFEST.md)。

## 已完成产物（均已实际编译并验证为 iOS arm64 Mach-O）

| 组件 | 版本 | 产物 | 说明 |
|---|---|---|---|
| Git | 2.56.1 | `dist/bin/git`（4.0 MB）、`git-remote-http`（8.4 MB）、`git-remote-https` | 静态链接 OpenSSL 3.6.5、zlib、PCRE2；**已启用 HTTPS**（`git-remote-https` 静态链接 libcurl 8.24.0）；关闭 expat/gettext/TclTk/Perl/Python/Rust 与 fsmonitor |
| GitHub CLI (`gh`) | 2.108.0 | `dist/bin/gh`（37 MB） | Go 1.27.5 `GOOS=ios GOARCH=arm64 CGO_ENABLED=1`，用 `ios-clang` 外部链接 |
| curl | 8.24.0 | `dist/bin/curl`（6.2 MB）、`libcurl.a` | 静态 OpenSSL，启用 zlib/zstd；关闭 LDAP/SSH/HTTP2/libpsl |
| CPython | 3.15.2 | `dist/python/`（81 MB） | `Python.framework`（5.5 MB arm64 dylib）、`libpython3.15.a`（35 MB）、launcher、699 个标准库 `.py`、**67 个 `.so` 扩展**（`_ssl`/`_hashlib`/`_sqlite3`/`_ctypes`/`_bz2`/`_lzma`/`_zstd`/`_uuid` 等）；116 个模块检查：36 built-in、67 shared、12 n/a、1 missing（可选 `_decimal`，纯 Python 回退在）、0 failed |
| requests | 2.34.2 | `dist/python/lib/python3.15/site-packages/` | 含 urllib3 2.8.1、certifi 2026.11.20、idna 3.22、charset_normalizer 3.5.3（纯 Python 回退） |
| OpenSSL | 3.6.5 | `libssl.a`、`libcrypto.a`、头文件 | `ios64-cross` 配置 + 包装器重新编译，含 arm64 asm |
| zlib | 1.3.1 | `libz.a` | 覆盖 Darwin 下 `AR=libtool` 的默认，改用 `llvm-ar` |
| zstd | 1.5.7 | `libzstd.a` | CMake，多线程关闭 |
| xz / liblzma | 5.8.5 | `liblzma.a` | CMake（源码 tag 无 configure 脚本） |
| bzip2 | 1.0.8 | `libbz2.a` | Makefile |
| lz4 | 1.12.0 | `liblz4.a` | Makefile |
| SQLite | 3.50.4 | `libsqlite3.a` + 头文件 | amalgamation；shell CLI 因 iOS SDK 禁用 `system()` 未编 |
| expat | 2.11.0 | `libexpat.a` | CMake |
| PCRE2 | 10.50 | `libpcre2-8.a`、`libpcre2-posix.a` | CMake，关闭 JIT（iOS W^X） |
| libffi | 3.8.3 | `libffi.a` | release tarball + configure（codeload tag 无 configure） |
| libyaml | 0.2.7 | `libyaml.a` | CMake |
| MLX | 0.33.0 | `dist/lib/libmlx.a`（32 MB） | **Metal GPU 后端 + CPU 后端（Accelerate BLAS）均已编入**（对象 109 个，含 `MetalAllocator`/`MetalContext`/`extra_kernels` 等；旧 CPU-only 版备份在 `build/mlx/libmlx-cpu-only-backup.a`）。补丁 `patches/mlx-0.33.0-ios.patch`：① iOS 上禁用 CPU `jit_compiler.cpp` 的 `std::system`；② `MLX_METAL_JIT=ON` + `MLX_METAL_JIT_ONLY` 离线全 JIT——12 个核心 `.metal` kernel（+`fence`）内联进 `jit_extra_kernels.cpp`，其余算子走 MLX 运行时 JIT，所有 Metal shader 在设备上通过 `newLibraryWithSource` 运行时编译（Apple 公共 API，首次调用有数秒编译开销；不是 CPU 可执行代码 JIT）；③ `make_compiled_preamble.sh` 改用 `ios-clang24` + `toolchain/metal-stubs` 伪头预处理，不需要 `xcrun metal`。链接需 `-framework Metal -framework Foundation -framework Accelerate -framework QuartzCore`，并依赖 `toolchain/lib/libclang_rt.ios.a` 新增的 `___isPlatformVersionAtLeast`。已在 Linux 完成 GPU API（`set_default_device(gpu)` + `matmul`）链接冒烟（arm64 iOS 17 Mach-O）；**未做 iOS 真机 GPU 执行验证** |

CPython 本地补丁：`Modules/_uuidmodule.c` 在 iOS 上 `#undef HAVE_UUID_GENERATE_TIME_SAFE`，回退到 SDK libuuid 提供的 `uuid_generate_time()`；构建时用 `MODULE__UUID_CFLAGS=-I$IOS_SDK/usr/include/uuid`、`MODULE__UUID_LDFLAGS=` 避免链接宿主 `-luuid`。

另外用 `dist` 里的库链接了一个综合 C++ smoke 程序（zlib + SQLite + OpenSSL + PCRE2 + curl + yaml + expat + MLX + Accelerate），成功产出 23 MB 的 arm64 iOS Mach-O，证明这些库可以共同链接。`scripts/verify.sh` 对全部可执行文件、15 个 `.a`、Python framework 及 67 个 `.so` 校验通过，生成 1821 行 `dist/MANIFEST.sha256`。

## 请求清单对照（含无法编译项与原因）

| 用户要求 | 结果 | 原因 / 证据 |
|---|---|---|
| **Clang 24（测试版）** | ✅ 已采用 | 使用 `Debian clang version 24.0.0 (++20261119065354+16721c9d8e82-1~exp1)` 测试版作为 iOS 交叉编译器（`toolchain/ios-clang24` / `ios-clang++24`），Node.js iOS、ncnn iOS 扩展等均由它编译。 |
| **GCC 16.2** | 不构建 | GCC 不支持 `arm64-apple-ios` 目标；iOS SDK 与 ld64.lld 的 iOS 链接路径是 Apple clang/Darwin 体系。已改为以 Clang 路线为主。 |
| **Node.js 26** | ✅ 26.15.1 | `dist/node/`（153 MB）：`bin/node`（43 MB，Mach-O arm64，LC_BUILD_VERSION `platform ios, sdk 26.5, minos 17.0`，仅依赖 CoreFoundation/Security/libSystem/libc++）、32 个静态库 105 MB（`libnode_base.a`、`libv8_*.a`、`libopenssl.a` 等）和 Node/V8/OpenSSL/uv 头文件。GitHub Actions Run `52081343150` PASS；configure 使用 `--v8-lite-mode --v8-disable-maglev --v8-options=--jitless --without-node-snapshot`，V8 为 jitless/lite 解释执行（无 JIT），补丁在 `patches/node-v26.15.1-ios.patch`（含 iOS 无 `SecTrustSettings` 回退）。`node-verify.txt` 里的 `Exec format error` 只是 Linux runner 不能执行 iOS 二进制，产物自身校验通过；未在真机运行。 |
| **Python 3.15.2** | ✅ 已完成 | 见上表；`dist/python/` 可直接嵌入 App 或作为测试框架。 |
| **Git** | ✅ 2.56.1 | 含 HTTPS helper；运行时需将 `GIT_EXEC_PATH` 指向包含 `git-remote-https` 的目录。 |
| **gh** | ✅ 2.108.0 | 见上表。 |
| **requests** | ✅ 已打包 | 纯 Python 包及依赖已 vendor 到 `dist/python/lib/python3.15/site-packages`。 |
| **NumPy / SciPy** | ✅ 已打包 | NumPy 与 SciPy 已交叉编译并装入 `dist/python/lib/python3.15/site-packages/`（配合 `toolchain/ios-meson-cross.ini`、`ios-scipy-cross.ini`）。 |
| **MLX（Metal GPU）** | ✅ GPU + CPU 已编译并链接验证 | `libmlx.a` 32 MB 含 Metal 后端全部对象（`MetalAllocator`、`MetalContext`、`jit_kernels`、`jit_extra_kernels`、conv/sdpa/quantized 等），采用 `MLX_METAL_JIT=ON` 离线全 JIT：核心 `.metal` 内联、设备端 `newLibraryWithSource` 编译，不再依赖 `xcrun metal`。C++ 冒烟程序（强制 `Device::gpu` + `matmul`）成功链接为 iOS 17 arm64 Mach-O。Linux 无法运行 iOS Metal，真机执行待验证。发布包 `release/MLX-v0.33.0-iOS-arm64-Metal-2026-12-28.tar.gz`。 |
| **PyTorch Python 绑定（`torch_ios`）** | ✅ 已交叉编译为 CPython 3.15 iOS 扩展 | 官方 PyTorch 2.8 在 iOS/Android 移动构建强制 `BUILD_PYTHON=OFF`，桌面 `torch` 包又依赖 macOS 专属 MPS，因此提供原生 C API 扩展 `torch_ios`（68 MB，`dist/python/lib/python3.15/site-packages/torch_ios/_torch_ios.cpython-315-iphoneos.so`，arm64 iOS 17+，`@rpath/Python.framework` + LibTorch-Lite + Metal/MPS/MPSGraph）。API：`torch_ios.load(path, device="metal"|"cpu")` 加载 `_save_for_lite_interpreter` 导出的 `.ptl`，`module.forward(...)` / `run_method` / `named_parameters()`，numpy ↔ ATen 张量自动转换，`Device::metal` 下输入 tensor 自动 `.metal()`、输出 `.cpu()`。已在 Linux 宿主用同源码（torch 2.16 CPU）完成模型加载与数值回归（allclose=True）；iOS 二进制仅做 Mach-O 符号/平台校验，**Metal 推理需真机验证**。源码 `src/torch-ios/`，发布包 `release/torch_ios-2.8.0-iOS-arm64-Python315-2026-12-28.tar.gz`。 |
| **PyTorch iOS（Metal / MPS）** | ✅ v2.8.0 已构建 | `dist/pytorch/`（161 MB）：101 MB `libtorch_cpu.a`（560 个对象，含 `MetalAten.mm.o`、`MetalContext.mm.o`、`MPSCNNConvOp.mm.o` 等全部 `aten/src/ATen/native/metal` 文件，1066 个 Metal/MPSCNN 符号）、`libc10.a`、`libtorch.a`、`libeigen_blas.a` 等；对象均为 Mach-O arm64、`LC_BUILD_VERSION platform ios, sdk 26.5, minos 17.0`。通过 GitHub Actions `ubuntu-24.04` + Clang 24 + iPhoneOS26.5 SDK 交叉构建（run `52305380391` PASS，分支 `pytorch-ios-2.8.0-arm64-metal`），`-DUSE_PYTORCH_METAL=ON -DBUILD_LITE_INTERPRETER=ON`。这是 PyTorch 官方 **iOS Metal 后端**（`at::kMetal`，MPSCNN/Metal Performance Shaders，运行时编译内嵌 `MetalShaders.h`），不是 macOS 的 `torch.backends.mps`（`torch.mps` 依赖 IOKit/MTLGPUFamilyMac2，仅 macOS）。 |
| **ANEForge 0.5.0（ANE）** | ✅ 已交叉编译 | PyPI `aneforge==0.5.0`（直接驱动 Apple Neural Engine 的 e5rt/Espresso 栈）已装入 `dist/python/lib/python3.15/site-packages/aneforge/`；`_lib/libane_e5rt_dispatch.dylib`（88 KB，arm64 iOS 17+，Foundation/libobjc/libc++/libSystem，运行时 dlopen `Espresso.framework`）及 4 个 invoker（`layer/rank/sdpa/persistent_worker`）均用 Clang 24 + iPhoneOS26.5 SDK 编译为 iOS Mach-O。核心图执行走 ctypes；invoker 依赖上游 `xcrun`/子进程，普通 iOS 沙盒不能 `exec`，需改造成进程内调用；ANE 属私有框架，仅侧载/测试用途。release 包 `release/ANEForge-0.5.0-iOS-arm64-2026-12-28.tar.gz`。 |

## 运行层面的事实限制

这些产物是 **iOS 原生 arm64 Mach-O**，不是 Linux 可执行文件。在非越狱 iOS 上：

- 普通 App 沙箱不允许随意 `fork/exec` 外部 CLI 二进制；CLI 可执行文件需通过 xtool/Xcode 以调试/嵌入方式运行，或把静态库链接进 App（推荐）；
- 动态库必须放在 App 的 `Frameworks` 内并签名；运行 CPython 时还需把 `lib/python3.15` 放入 App 资源目录并设置 `PYTHONHOME`/`PYTHONPATH`，把 `Python.framework` 放进 `Frameworks` 并配置 `@rpath`；
- Git HTTPS 需要 `GIT_EXEC_PATH` 指向 `git-remote-https` 所在目录（或把 helper 放入默认 exec-path）；
- GPU/Metal、JIT、`system()`、`fork()` 等能力受 iOS 平台限制，不能照搬 iSH 里的完整 Linux 用户态。

因此集成时，建议把 `libmlx.a`、`libcurl.a`、`libssl.a`、`libsqlite3.a` 等作为静态库链接进 `DeepSwiftHarnessApp`，用 Swift/ObjC 桥接调用；CLI 二进制作为 xtool 调试或未来的 App 内工具使用。

## 许可证提醒

各组件保留各自许可证：OpenSSL Apache-2.0、curl curl、zlib zlib、zstd BSD/GPLv2、xz 0BSD、bzip2 BSD-like、lz4 BSD、PCRE2 BSD、expat MIT、libffi MIT、libyaml MIT、SQLite Public Domain、Git GPL-2.0、gh MIT、MLX MIT、CPython PSF-2.0、requests Apache-2.0、urllib3 MIT、certifi MPL-2.0、idna BSD-3-Clause、charset_normalizer MIT。DeepSwiftHarness 的 iOS 整包因 OpenMinis iSH（GPL-3.0）须按 GPLv3 分发，集成其他组件时请复核许可证兼容性。