# M7AWebViewHost（iOS 版）

从 March7thAssistant 的 macOS 宿主 `tools/macos/webview_host/main.swift` 移植出来的 iOS App：
在 iPhone / iPad 上用一个 **近乎透明的 UIWindow + WKWebView** 加载《云·星穹铁道》网页版（`https://sr.mihoyo.com/cloud/`），
注入同一份 `assets/cloud/webkit_bridge.js`，对外暴露与 macOS 宿主**完全相同**的 `127.0.0.1` + `X-M7A-Token` HTTP 控制接口。

> 只适合自签名（免费 Apple ID / 自签工具）装到自己的设备上做实验，不要上架。
> 依赖的桥接脚本来自 March7thAssistant，原项目为 GPL-3.0，本移植同样按 GPL-3.0 对待；云游戏账号风险自担。

## 目录

```
ios-webview-host/
├── project.yml                 # XcodeGen 工程描述
├── Info.plist                  # xcodegen generate 时生成
├── Sources/
│   ├── AppDelegate.swift       # @main，注册 SceneDelegate
│   ├── SceneDelegate.swift     # 读配置、起 HTTP 服务、启动宿主
│   ├── HostConfig.swift        # Documents/m7a-host-config.json 读写；session 文件
│   ├── CloudWebHost.swift      # 从 MacWebCloudHost 移植的 WKWebView 宿主（核心）
│   └── LocalControlServer.swift# 从 macOS 版原样移植的回环 HTTP 服务
└── Resources/
    └── webkit_bridge.js        # 直接复制自 assets/cloud/webkit_bridge.js，未改动
```

## 构建（免费 Apple ID 即可）

**方式 A：XcodeGen（推荐）**

```bash
brew install xcodegen
cd ios-webview-host
xcodegen generate
open M7AWebViewHost.xcodeproj
```

Xcode 里选中 target → Signing & Capabilities → 勾 Automatically manage signing，Team 选你的 Personal Team（免费 Apple ID）。
Bundle ID 改成唯一的（例如 `top.m7a.webviewhost.<你的名字>`）。手机开启开发者模式并信任开发者证书，然后 Run。

**方式 B：手工建工程**

Xcode → New Project → iOS → App（Interface 选 Storyboard 也行，随后删掉自动生成的 `ViewController.swift`、`Main.storyboard`、`AppDelegate.swift`）→
把 `Sources/` 里的 5 个 swift 文件和 `Resources/webkit_bridge.js` 拖进工程（注意勾选 Copy items if needed、target 勾选 App），
然后在 Info 里加：`UIFileSharingEnabled = YES`、`LSSupportsOpeningDocumentsInPlace = YES`、`UILaunchScreen = {}`（空字典）。
`AppDelegate` 已经带 `@main`，不需要 storyboard。

免费签名约束照旧：7 天过期、同时最多 3 个免费 App、要重新连 Mac 重签。

## 配置

首次启动会在 App 的 Documents 目录生成 `m7a-host-config.json`（在「文件」App →「我的 iPhone」→ 三月七网页宿主 里能看到，或在 Xcode → Devices → 下载容器）：

| 字段 | 默认 | 说明 |
|---|---|---|
| `mode` | `"stealth"` | `stealth` = 有头但看不见；`visible` = 正常全屏窗口（登录、调试、抓包时用） |
| `port` | `18377` | HTTP 控制端口；0 = 随机 |
| `token` | 自动生成 | `X-M7A-Token` 请求头，与 macOS 版同一套校验 |
| `url` | `https://sr.mihoyo.com/cloud/` | 首次加载地址 |
| `ephemeral` | `false` | true = 不持久化（每次要重新登录） |
| `storeUUID` | 自动生成 | `WKWebsiteDataStore(forIdentifier:)` 用，固定住登录态 |
| `stealthAlpha` | `0.01` | stealth 窗口 alpha，真机看不清就调 0.002，怕不渲染就调 0.03~0.05 |
| `stealthWidth/Height` | `1280/720` | stealth 窗口逻辑尺寸（对齐 macOS 版 NSWindow） |
| `bindHost` | `"127.0.0.1"` | 走 USB 端口转发保持 127.0.0.1；改 `0.0.0.0` 可局域网直连（务必守住 token） |
| `dimBrightness` | `false` | stealth 时把系统亮度压到 0（会改系统亮度，切回 visible / 退出时恢复） |
| `idleExitSeconds` | `0` | >0 时：超过这么久无控制请求就 releaseAll + stopGame 并退出 |

改完配置是把 App 划掉重启（不是重装）。运行中的端口、token 还会写到 `m7a-host-session.json`，内容与 macOS 版字段兼容并多一个 `"platform": "ios"`。

## stealth 模式在 iOS 上是怎么做的

和 macOS 版的差异都在窗口这一层，其余全部沿用：

| | macOS 版 | 这个 iOS 版 |
|---|---|---|
| 窗口 | 无边框 `NSWindow`，`alpha=0.002`，`level=.statusBar`，`ignoresMouseEvents`，`activationPolicy=.accessory` | `UIWindow`，`alpha=0.01`（可配），`windowLevel = normal - 1`，`isUserInteractionEnabled=false`，frame 1280×720，`isIdleTimerDisabled=true` 保持亮屏 |
| 进程 | 独立可执行 `m7a-webview-host`，Python 子进程拉起，owner PID watchdog | 宿主和 UI 在同一个 App 进程里，没有子进程 / watchdog / 命令行参数；配置走 Documents |
| 防降频 | JS 里伪造 `visibilityState=visible`、`hidden=false`、`hasFocus()=true`，拦 `visibilitychange` | 完全相同的 `webkit_bridge.js`（`spoofVisibility` 默认就是开） |
| 静音 | `setBackgroundMute(true)` 静音所有 video/audio/AudioContext | 相同 |
| 指针锁 | JS 假 `requestPointerLock` / `pointerlockchange` | 相同（iOS 本来也没有鼠标指针锁） |
| 输入 | Python 调 `/eval` 执行 `window.__m7aWebKitBridge.mouseAction / keyAction / relativeMove`，全是 JS 合成事件（`isTrusted=false`） | 相同，接口一模一样 |
| 抓帧 | JS `video → canvas → toDataURL → m7frame(handler) → Swift → HTTP 二进制` | 相同 |
| 快照 | `NSImage` + `NSBitmapImageRep` PNG | `WKWebView.takeSnapshot` → `UIImage.pngData()` |
| 剪贴板 | `NSPasteboard` | `UIPasteboard`（桥接脚本自己的 30s 虚拟剪贴板照常生效） |
| 退出 | `NSApp.terminate` | cleanup 完 `exit(0)` |

**必须知道的一点**：iOS 没有 macOS 那种“隐身也要能待在后台”的宽松调度。App 切后台或锁屏后系统很快会挂起整个进程，WKWebView 的视频/定时器都会停。
所以 stealth 模式的前提是**App 保持在前台**（屏幕可以几乎全黑，但别按 Home、别锁屏）；`sceneDidEnterBackground` 里只会打一条警告日志。没有做后台保活，也不建议在非越狱设备上折腾。

## 怎么让原来的 Python 控制器连上来

macOS 版是 Python `subprocess.Popen` 一个子进程再 `WebKitHostClient(port, token)` 连它。iOS 版没有子进程，改成连接“已经在手机上跑着的 App”：

1. 手机和 Mac 连数据线，把手机上的 18377 转发到 Mac 本机 18377：
   ```bash
   pymobiledevice3 usbmux forward 18377 18377
   # 或者 libimobiledevice：iproxy 18377 18377
   ```
   （iOS 17+ 需要先完成 rppairing；免越狱、免费签名都适用。）
2. 从手机 `m7a-host-config.json` 里拿 `token`。
3. 现有代码里的 `WebKitHostClient` 可以直接用（同一套 POST + `X-M7A-Token`）：

```python
from module.game.cloud_webkit import WebKitHostClient

host = WebKitHostClient(port=18377, token="<token>")
print(host.request_json("/status"))
print(host.request_json("/probe"))

# 点一下逻辑坐标 (960, 540)：就是 macOS 版 webkit_input 发出的同一条脚本
script = ("if (!window.__m7aWebKitBridge) return JSON.stringify({ok:false});"
          "return JSON.stringify(await window.__m7aWebKitBridge.mouseAction({action:'click',x:960,y:540,durationMs:55}));")
print(host.request_json("/eval", {"script": script, "async": True}))

img, headers, err = host.request_binary("/capture", {"crop": [0, 0, 1, 1], "format": "jpeg", "quality": 0.92, "method": "2d"})
```

要让 `WebKitCloudSession` 整套直接用，只需把 `module/game/cloud_webkit.py` 里的 `_spawn_host()` 换成“读 token → `WebKitHostClient(port=18377, token=...)` → `/status` 握手 → `/adopt`”，并在 `is_webkit_supported_platform()` 里放行 iOS attach 模式（Python 仍跑在 Mac 上，`darwin` 判断本来就是通过的，所以实际上只要跳过 `_spawn_host` 里找可执行文件那一段）。

## 真机上最需要先验证的几件事

Linux 容器里没有 Xcode，**这份代码没有编译和上机跑过**，下面是移植时按 iOS 行为推断、必须先实测的点：

1. **先 `mode: "visible"` 跑通整条链路**：页面加载 → `/probe` 里能看到 `video.found=true`、`rvfcFrames` 在涨 → `/capture` 能拿到画面 → `mouseAction` 点击有效。visible 通了再切 stealth。
2. **alpha≈0.01 的窗口里 WKWebView 是否照常解码视频**：这是整个 stealth 思路成立与否的关键。如果 `rvfcFrames` 不涨或 `video.paused=true`，依次试：调大 `stealthAlpha`（0.03/0.05）、`dimBrightness: true`、把 `windowLevel` 改成 `.normal`（`CloudWebHost.swift` 的 `setWindowMode` 里一行）。
3. **窗口大于屏幕**：`stealthWidth/Height=1280×720` 在多数 iPhone 上超出物理屏幕，UIWindow 允许，但页面布局/视频解码是否受影响要实测；不行就把尺寸改成屏幕尺寸。逻辑坐标不依赖这个——`webkit_bridge.js` 用 `getBoundingClientRect()` 换算 1920×1080 → client 坐标。
4. **`mediaTypesRequiringUserActionForPlayback = []` + `allowsInlineMediaPlayback = true`** 下自动播放是否放行（原版 macOS 也是这么配的，UA 也用了同一个桌面 Safari UA）。
5. **`evaluateJavaScript(_:in: frameInfo, in: .page)` 能否拿到登录 iframe**：依赖 `LOGIN_IFRAME_REGISTER_SCRIPT` 在子 frame 里 post 到 `m7loginFrame` 并带上 `message.frameInfo`，与 macOS 相同，实机用 `/status` 的 `hasLoginFrame` 验证。
6. **登录/风控**：登录态可以通过 visible 模式手动扫码获得、写入持久 store；stealth 下若触发网页自己弹的登录/验证，用 visible 模式处理。云·星穹铁道游戏层不校验 `isTrusted` 是 macOS/Android 两端生产验证过的，但登录页、验证码不在这个结论范围内。
7. **调试手段**：`webView.isInspectable = true` 已打开；Mac 用 Safari → 开发 → 你的 iPhone → 选中该 WKWebView 可直接在控制台看 `document.visibilityState`、`video.paused`、`performance` 等。