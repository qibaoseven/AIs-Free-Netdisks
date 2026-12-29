# 在 Linux 上用 Nyxian SDK + xtool 编译 iOS 端

本文件记录在没有 Mac / Xcode 的 Linux 主机上，用 **Nyxian 的 iOS 26.5 SDK** + **xtool 1.26.0** 实际编译 `DeepSwiftHarness` iOS 端的完整路线。验证结果见文末。

## 前置条件

| 组件 | 版本 / 来源 |
| --- | --- |
| Swift Linux 工具链 | **6.3.2**（必须与 SDK 内 `Swift.swiftinterface` 的 Apple Swift 6.3.2 匹配），`swiftly install 6.3.2` |
| iOS SDK | Nyxian：`https://nyxian.app/bootstrap/iPhoneOS26.5.sdk.zip`（约 33 MB，解压后约 219 MB） |
| xtool | 1.26.0（AppImage，`--appimage-extract` 后运行 `squashfs-root/AppRun`） |
| iSH 源码 | 本仓库子模块 `Native/OpenMinisISH/deps/ish`（OpenMinis/ish-arm64，GPL-3.0） |
| 其他 | meson、ninja、Nyxian 仓库 `Shared/{swift,lib,include}.zip` 里的 `libclang_rt.ios.a` / Swift 资源 |

下文假设：

```bash
export SWIFT_TC=$HOME/.local/share/swiftly/toolchains/6.3.2/usr
export PATH="$SWIFT_TC/bin:$PATH"
export SDK=$HOME/.local/ios-sdk/sdk_extract/iPhoneOS26.5.sdk
export XTOOL=$HOME/.local/xtool-app/squashfs-root/AppRun
export REPO=$HOME/Doubao/chats/38462063122205442/DeepSwiftHarness
```

## 1. 修补 SDK 的 Swift 接口版本标记

官方 Linux 6.3.2 与 Apple 6.3.2 的版本字符串不同，直接编译会报
`this SDK is not supported by the compiler`。把 `Swift.swiftinterface` 第 2 行改成
Linux 编译器的版本串即可（两边 Swift 语言版本/ABI 一致）：

```bash
sed -i '2s#.*#// swift-compiler-version: Swift version 6.3.2 (swift-6.3.2-RELEASE)#' \
  "$SDK/usr/lib/swift/Swift.swiftmodule/arm64e-apple-ios.swiftinterface"
```

## 2. 组装 Darwin Swift SDK（`darwin.artifactbundle`）

xtool 的 `sdk build` 需要一个 `Xcode.app/Contents/Developer` 目录。用 Linux Swift
6.3.2 的资源目录 + Nyxian SDK 拼一个即可：

1. 复制 `$SWIFT_TC/lib/swift` 到伪 Xcode 的
   `Toolchains/XcodeDefault.xctoolchain/usr/lib/swift`；
2. **删除**其中 Linux 专用的覆盖层目录 `os/ dispatch/ Block/ CoreFoundation/
   _FoundationCShims/ _foundation_unicode/ pm/ swiftToCxx/ _InternalSwiftScan/`，
   它们会遮蔽 iOS SDK 的 `os/object.h`、`dispatch/dispatch.h` 等同名头文件（不删会报
   `unexpected type name 'OS_object'`）；
3. 合并 Nyxian `Shared/swift.zip` 的 `swift/iphoneos` 与 `swift/shims`；
4. 把 SwiftShims 所需的 C++ 运行时头（`swift/Basic/type_traits.h`、
   `swift/Basic/Compiler.h`、`swift/Basic/Unreachable.h`、`swift/Runtime/{Atomic,Config,Debug,Heap}.h`、
   手写最小 `swift/Runtime/CMakeConfig.h` 声明 6.3）放到 `usr/include`（非 Swift
   importer 路径时可忽略）；
5. 复制 `$SWIFT_TC/lib/clang/21` 到 `Toolchains/.../usr/lib/clang`（`swift/clang` 不能留符号链接）；
6. 三个平台目录 `Platforms/{iPhoneOS,MacOSX,iPhoneSimulator}.platform/`，每个放
   `Info.plist`（含 `DefaultProperties.SDKROOT/ARCHS`）、`Developer/SDKs/<Name>26.5.sdk`
   以及无版本号符号链接 `<Name>.sdk -> <Name>26.5.sdk`（iPhoneOS 用 Nyxian SDK，
   另外两个仅为满足 xtool 校验）；`Developer/Library/{Frameworks,PrivateFrameworks}`、
   `Developer/usr/lib` 空目录；
7. `libclang_rt.ios.a` 从 Nyxian `Shared/lib.zip` 取出，放到 `$SDK/usr/lib/`；
8. 构建并安装：

```bash
$XTOOL sdk build "$FAKE_XCODE/Xcode.app" "$HOME/.local/darwin-sdk-build"
$XTOOL sdk install --slim "$HOME/.local/darwin-sdk-build/darwin.xtoolsdk"
```

9. 安装后的 SDK 缺两个 SwiftShims 搜索路径（xtool 1.26 在 Linux + Swift 6.3.2 下走
   native SwiftPM），在
   `~/.config/swiftpm/swift-sdks/darwin.artifactbundle/toolset.json` 与
   `toolset-swb.json` 的 `swiftCompiler.extraCLIOptions` 前面补上：

```
-Xfrontend -I<bundle>/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift/shims
-Xfrontend -I<bundle>/Developer/Platforms/iPhoneOS.platform/Developer/SDKs/iPhoneOS26.5.sdk/usr/lib/swift
```

## 3. 在 Linux 上交叉编译 iSH 静态库

xtool 的 toolset 提供 `ld64.lld`，因此 meson 可以直接用 Linux clang + iOS SDK 交叉编译：

```bash
# cross file 中 c = [clang, '-target', 'arm64-apple-ios14.0', '-isysroot', $SDK]
# c_link_args = ['-fuse-ld=lld', '-L' + $SDK + '/usr/lib']
# sys_root = $SDK, needs_exe_wrapper = true
meson setup build-ios --cross-file build-ios/ios-cross.txt \
  --buildtype=release -Db_ndebug=true -Dlog='' -Dlog_handler=nslog \
  -Dkernel=ish -Dengine=asbestos -Dguest_arch=arm64 -Djit=true -Djit_emit=false
ninja -C build-ios libish.a libish_emu.a libfakefs.a vdso/arm64/libvdso.so.elf
```

两个兼容性处理（`scripts/build_ish_linux.sh` 已自动执行）：

- meson 的 `cc.find_library('sqlite3')` 会尝试链接测试程序，而 lld 拒绝为 iOS 生成
  测试可执行文件；把 `meson.build` 中该行改成
  `sqlite3 = declare_dependency(link_args: ['-lsqlite3'])` 即可；
- 头文件与库拷到 `Native/OpenMinisISH/deps/{include,libs,resources}`（已在 `.gitignore`）。

## 4. 编译 App

```bash
cd "$REPO"
export DSH_IOS_CROSS=1
export CC=$(which clang) CXX=$(which clang++) AR=$(which llvm-ar)
$XTOOL dev build                # 输出 xtool/DeepSwiftHarness.app
```

`Package.swift` 在 `DSH_IOS_CROSS=1` 时把 `DSHUI`、ObjC 桥接目标 `DSHISHBridge`
与 App 目标以 **library** 形式加入（xtool 要求 App 为 library product），普通 Linux
`swift test` 仍只编译 4 个核心模块。`xtool.yml` 声明 bundle ID 与三个 rootfs 资源（`alpine-rootfs`、`alpine325-rootfs`、`ubuntu2604-rootfs`）。

## 5. 打包 IPA

```bash
cd "$REPO"
./scripts/build_ios_xtool.sh
./scripts/package_ipa.sh
# 产物：dist/DeepSwiftHarness-1.0.0-unsigned.ipa
```

`package_ipa.sh` 会把 `xtool/DeepSwiftHarness.app` 放进 `Payload/` 并 zip 成未签名 IPA，同时补全 `Info.plist`
（`CFBundleDisplayName=DeepSwift Harness`、`UIApplicationSceneManifest`、文件共享开关、`ITSAppUsesNonExemptEncryption=false`）。
侧载签名可用 AltStore / Sideloadly / ESign / TrollStore 等；未签名包不能直接安装到普通设备。

## 当前包内组成（2026-12-28）

- 原生 SwiftUI 多端 App（iOS/iPadOS 17+ arm64）：`DeepSwiftHarness.app/DeepSwiftHarness`（约 5 MB Mach-O）。
- 原生 Swift 终端：`Sources/DeepSwiftHarnessApp/Terminal/Native/*`（ANSI 解析、终端缓冲、Canvas 渲染、输入辅助栏）；已删除 xterm.js `terminal.bundle` 与 `WKWebView` 桥，App 内无 `.js`。
- iSH 内核：OpenMinis/ish-arm64 的 arm64 静态库（AOT-only：`-Djit=true -Djit_emit=false`，无 JIT 可执行内存），`ISHRuntime` 提供交互终端与 `BashTool` 的 `ISHShellExecutor`。
- Alpine 3.21 rootfs：`alpine-rootfs/`（约 10 MB，默认，fakefs schema v3），含 `/usr/local/bin/setup-desktop`、`/usr/local/bin/dsh-desktop-start`、`/etc/profile.d/dsh.sh`。
- Alpine 3.25 rootfs：`alpine325-rootfs/`（约 11 MB，fakefs schema v3），同样注入桌面脚本。
- Ubuntu 26.04 rootfs：`ubuntu2604-rootfs/`（约 110 MB，glibc/apt），桌面脚本会同步替换 deb822 `ubuntu.sources` 镜像并安装 Xvfb/IceWM/x11vnc。
- DSH 桌面：`DesktopHost` 注册进 `DesktopHostRegistry`，聊天页工具栏打开 `ISHDesktopScreen`；guest 内运行 `Xvfb :1` + IceWM（优先，轻量）/XFCE（若已装）+ `x11vnc :5900 -nopw`；宿主是原生 Swift RFB 3.8 客户端（Raw encoding、自动重连、触摸指针、keysym 键盘）。
- 新增工具：`apply_patch`（多文件 Add/Delete/Update/Move 补丁）与 `web_search`（DuckDuckGo HTML 解析），均已注册进 `BuiltinTools`。

## 验证结果（本机实际执行）

- `xtool dev build` 成功；`Build complete!`，App bundle 约 125 MB（含两个 rootfs，已压缩为约 36 MB 的未签名 IPA）。
- `swift test`：核心模块 26 项全部通过。
- IPA 校验：`unzip -tq` 无错误；`Info.plist` 含场景清单与显示名；可执行文件为 `Mach-O 64-bit arm64 executable`；`find . -name '*.js'` 为空；rootfs `README`/`meta.db` 完整性 `pragma integrity_check=ok`，`/bin/sh`、`/bin/busybox`、`/usr/local/bin/setup-desktop` 的 `S_IFMT` 类型位与权限正确。
- 不可在本机验证的部分：Linux x86_64 不能执行 iOS arm64 App，也不能构建 iSH arm64 主机模拟器（缺失 `asbestos/guest-arm64/gadgets-x86_64/entry.S`）。因此 iSH 内核启动、rootfs 挂载、Alpine shell、原生终端渲染、Xvfb/IceWM/x11vnc、VNC 客户端仅做编译/静态校验，**尚未真机运行验证**。

## 已知限制

- 产物为未签名 IPA（debug 构建，无 Apple 签名/描述文件），未在真机运行；
- Ubuntu rootfs 是实验选项：上游 OpenMinis-CI 的 Ubuntu 仅用于 Android PRoot（见其 `LINUX.md`），iOS 仍以 Alpine + iSH 为主；glibc/apt 在 iSH 下未知；
- 桌面依赖 `setup-desktop` 首次联网执行 `apk`/`apt` 安装 Xvfb/IceWM/x11vnc；iSH 没有 `/dev/fb0`/DRM 驱动，显示走 Xvfb + VNC 用户态链路；Xvfb、IceWM 对 iSH 系统调用（`memfd`/`shm`/`epoll` 等）的兼容性未验证；
- VNC 客户端仅支持 Raw encoding 与 None 认证（x11vnc 以 `-nopw` 启动）、只监听 127.0.0.1，不支持剪贴板/文件传输；
- MCP、subagent/Team、插件市场与插件管理、后台任务、定时任务、目标/计划、技能、会话检索控制、ask_user、交付物、文档与 worktree 已实现原生 Swift 工具和界面；上游 508 个 package 中浏览器/计算机使用、SSH、账户/connector、Office 编辑等仍未逐包移植，对照见 `docs/PARITY.md`；
- lld 对 `-stack_size` 仅警告未实现；Nyxian SDK 仅 arm64/arm64e 设备，无模拟器版本。
