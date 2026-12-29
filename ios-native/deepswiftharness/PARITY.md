# DeepSwift Harness ↔ DeepSeek Harness 对齐清单

上游基准：`deepseek-ai/deepseek-harness` @ `22f5e5ba5f`（master，2026-12-26）。
上游规模：26,526 个受版本控制文件，508 个 `package.json`，8,302 个 `.ts` + 1,125 个 `.tsx`。

状态图例：✅ 已实现（有测试）｜🟡 部分实现｜⬜ 未开始。

## 1. 核心（packages/core、packages/llm）

| 上游包 | 职责 | DeepSwift Harness 对应 | 状态 |
| --- | --- | --- | --- |
| `@deepseek-ai/dsh-llm` | LLM 服务 seam / 适配器接口 | `LLMStreaming` + `CancellableStream`（DSHLLM） | ✅ |
| `@deepseek-ai/dsh-llm-deepseek` | DeepSeek Chat Completions 适配 | `DeepSeekClient`（SSE 流、思考流、工具调用增量、usage） | ✅ |
| `@deepseek-ai/dsh-llm-retry` | 重试策略 | 408 / 429 / 5xx 最多 2 次指数退避重试 | 🟡（基础版） |
| `@deepseek-ai/dsh-token-meter` | token 计量与缓存命中 | `TokenUsage`（含 `prompt_cache_hit_tokens` / `miss`） | ✅ |
| `@deepseek-ai/dsh-agent-loop` | 模型 → 工具 → 再请求的多步循环、取消、并行工具 | `AgentLoop`（`maxSteps`、`maxParallelToolCalls`、取消保留已输出文本、空响应报错） | 🟡（核心链路；无 inbox splice / 事件投影 / 请求 header 快照） |
| `@deepseek-ai/dsh-session` / `session-data` / `session-store` | 会话数据与持久化 | `Session`、`ChatMessage`、`SessionStore`（JSON 文件/会话） | 🟡（无事件溯源与投影） |
| `@deepseek-ai/dsh-system-prompt` | 系统提示词组装与分段更新 | `SystemPromptBuilder`（用户提示词 + 平台/工作目录/日期） | 🟡 |
| `@deepseek-ai/dsh-core` scope | 服务作用域 / 插件上下文 | 未实现（当前用 init 注入依赖） | ⬜ |
| `@deepseek-ai/dsh-compaction` | 上下文压缩 | 未实现 | ⬜ |
| `@deepseek-ai/dsh-context` | 上下文窗口管理 | 未实现 | ⬜ |

## 2. 工具（packages/*/tool-*、packages/shell、packages/fs）

| 上游包 / 工具 | 对应 Swift 实现 | 状态 |
| --- | --- | --- |
| `dsh-tool-fs`：`read` / `write` / `edit` / `apply_patch` | `ReadTool` / `WriteTool` / `EditTool` / `ApplyPatchTool`（`*** Begin Patch` 多文件 Add/Delete/Update/Move、全量预检） | ✅/🟡（`apply_patch` 已实现；无 `read_image`、先读后写策略） |
| `dsh-tool-fs-search`：`glob` / `grep` | `GlobTool` / `GrepTool`（纯 Swift，GlobMatcher + NSRegularExpression） | ✅（已实现参数与 glob 过滤） |
| `dsh-tool-bash` / `dsh-shell-local` | `BashTool`（macOS/Linux：`/bin/bash -lc`；iOS：经 `LocalShellRegistry` → `ISHShellExecutor` 在内嵌 OpenMinis ARM64 iSH Alpine 沙箱中跑 `/bin/sh -c`；超时终止、退出码、输出截断） | 🟡（iOS 已具备真实 Linux shell，但无后台任务/PTY 工具接口） |
| `dsh-tool-todo`：`todo_write` | `TodoWriteTool` + `Session.todos` 回填 | ✅ |
| `dsh-tool-web`：`web_fetch` / `web_search` | `WebFetchTool`（HTML 去标签 + 截断）；`WebSearchTool`（DuckDuckGo HTML 解析，返回标题/URL/摘要） | ✅/🟡（基础可用；无提供方 seam） |
| `dsh-tool-str-replace-editor` | — | ⬜ |
| `dsh-tool-terminal` / `dsh-tool-bash-persistent` / `dsh-tool-pwsh*` | — | ⬜ |
| `dsh-tool-jobs` / 后台任务 | — | ⬜ |
| `dsh-tool-subagent*` / `dsh-tool-agent-team` | `SubagentTools` + `SubagentManager`：`subagent` / `subagent_fork` / `list_subagent_models` / `list_agents` / `wait_agent` / `send_message` / `interrupt_agent`、`team_task_*`；后台运行、通知注入、任务板持久化 | ✅ 原生实现 |
| `dsh-tool-skill` / `dsh-skill` | — | ⬜ |
| `dsh-tool-lsp` / `dsh-lsp` | — | ⬜ |
| `dsh-tool-schedule` / `dsh-schedule`、`dsh-tool-goal` | — | ⬜ |
| `dsh-tool-document`（Office）、`dsh-tool-present`（交付物） | — | ⬜ |
| `dsh-tool-session-list` / `session-query` / `session-search` | — | ⬜ |
| `dsh-tool-ask-user` / `userQuestions` | 审批弹窗只处理工具许可，不含模型提问 | ⬜ |
| MCP（`dsh-mcp-*`、`tool-mcp-*`） | `MCPClient` / `MCPManager`：Streamable HTTP 与 stdio（macOS/Linux）、initialize / tools / resources / prompts / call，`mcp__<server>__<tool>` 代理工具与设置页管理 | ✅ 原生实现（iOS 上 stdio 受沙箱限制，建议 HTTP） |
| worktree / plugin_manager / plugin_market / jobs / schedule / goal / plan / skill / present / document / ask_user / session_* | `WorktreeTool`、`PluginManager`+`PluginMarketTool`（format 1 索引、npm/git 安装、技能/MCP 声明）、`JobManager`、`ScheduleStore`+`ScheduleCenter`（5 段 cron / RRULE）、`GoalStore`、`PlanTool`、`SkillRegistry`、`DeliverableCenter`、`DocumentTool`、`AskUserTool`、会话检索/分叉/导出 | ✅ 原生实现；浏览器/计算机使用/IM/exec-host 等仍待接 |

## 3. 界面（packages/client）

| 上游包 | DeepSwift Harness 对应 | 状态 |
| --- | --- | --- |
| `ui-theme` | `DSHTheme`：品牌蓝 rgb(65,118,230)、deepseek-450/500、中性色、圆角 4/8/12/16/20/28、浅/深色适配 | 🟡（核心 token；无字体设置与完整静态色板） |
| `ui-layout` / `ui-sidebar` / `ui-session` | `MainRootView` + `SessionListView`（macOS/visionOS 分栏；iOS 单栏 + Sheet；tvOS 左栏 360pt） | 🟡 |
| `ui-chat` / `ui-conversation` / `ui-renderer` | `ChatView`、`MessageRow`、`MarkdownText`（行内 Markdown）、`StreamingRow` | 🟡（无代码高亮、表格块、富内容渲染器） |
| `ui-tool` | `ToolCallCard`（图标、状态徽标、参数/结果展开、失败态） | 🟡 |
| `ui-reasoning`（思考过程） | `ReasoningView` 折叠面板 + 流式思考文本 | ✅ |
| `ui-todo`（检查清单） | 通过 `Session.todos` 收集；侧栏未单独渲染清单视图 | 🟡 |
| `ui-approval` | 工具审批弹窗（允许 / 拒绝，展示工具名与参数） | ✅ |
| `ui-input-trigger` / `ui-attachment` / `ui-commands` / `ui-shortcuts` | 基础输入框（`ComposerView`）；`/` 命令、附件、快捷键未实现 | ⬜ |
| `ui-settings*`（账号、模型、shell、web-search、subagent、agent-loop 等） | `SettingsView`：Base URL、模型、API Key、批准策略、步数、并行数、工作目录、子智能体模型/步数、定时任务、MCP/插件/技能入口、系统提示词 | ✅ 原生实现 |
| `ui-account*` / `deepseek-auth` / `deepseek-chat-import` | — | ⬜ |
| `ui-plan` / `ui-jobs` / `ui-schedule` / `ui-skill` / `ui-subagent` / `ui-agent-team` / `ui-plugin-*` | `AutomationView`（定时任务、后台任务、子智能体、团队任务板）、`MCPManageView`、`PluginMarketView`、`SkillsView`、`UserQuestionSheet`（ask_user） | ✅ 原生实现；文件浏览器/代码查看器等仍待做 |
| `ui-terminal`（上游 Web 终端面板） | iOS：聊天工具栏「终端」Sheet，内核 = OpenMinis ARM64 iSH（`Native/OpenMinisISH/ISHKernelBridge`），渲染器 = 原生 Swift ANSI 终端（`Terminal/Native/*`，已移除 xterm.js/WKWebView，App 内无 JS）；带 Esc/Ctrl/Tab/方向键辅助栏 | 🟡（仅 iOS；xtool 编译通过，未在真机验证） |
| i18n（`locale/*.json`，约 10 种语言） | UI 文案为简体中文硬编码 | ⬜ |

## 4. 宿主与生态（apps、packages/boot、api、connector 等）

| 上游 | DeepSwift Harness | 状态 |
| --- | --- | --- |
| `apps/web`（Vite Web UI + `127.0.0.1:3080` 服务）/ `apps/desktop`（Electron）/ `apps/cli` | 原生 SwiftUI App（无本地 HTTP 服务） | 替代实现（形态不同） |
| `dsh-api`（gateway / session-controller / workspace-controller 等） | 无（本地进程内直接调用） | ⬜ |
| 插件系统（Cordis、`boot/plugin-manager`、`plugin-market`、`bundle/*`） | `PluginManager`：format 1 市场索引、npm/git 下载解包、manifest（skills/mcpServers/commands/prompts/systemPrompt）、启用/卸载持久化；`PluginSkillRegistry` 注入技能 | ✅ 原生实现（未实现 Cordis 运行时钩子） |
| `packages/connector`、`account`、`browser-use`、`computer-use`、`mcp`、`ssh`、`subagent`、`team`、`schedule`、`goal`、`plan` | MCP/subagent/team/schedule/goal/plan 均为原生 Swift 实现；`connector/account/ssh/browser-use/computer-use` 尚未接入 | 🟡 |
| `sdk` / `acp` / `bundle/headless` / `ptc-runtime` | 无（可用 `AgentLoop` + 自定义 `LLMStreaming` 做嵌入） | ⬜ |
| `storage` / `credentials` / `telemetry` / `feedback` / `document` / `deliverables` | 本地 JSON + Keychain；无遥测/反馈 | 🟡 |

## 5. 平台差异说明

- **macOS**：上游功能的合理落点，唯独去掉了 Node/Electron 运行时，改为原生 Swift/SwiftUI 进程。
- **iOS / iPadOS**：系统不允许直接 fork 子进程，因此通过内嵌的 **OpenMinis ARM64 iSH**（Alpine Linux 沙箱，fakefs rootfs）提供真实 Linux shell：
  `ISHBootManager` 首次启动时把资源包里的 `alpine-rootfs` 拷到 `Documents/alpine-rootfs` 并启动内核，随后把宿主 `Documents` 以 bind mount 挂到 guest `/root`，
  使文件工具与 shell 看到同一棵目录树。`BashTool` 通过 `LocalShellRegistry.shared.executor`（`ISHShellExecutor`）在 guest 内执行命令；
  聊天工具栏的「终端」按钮打开交互式 `/bin/sh -l`，渲染器已改为**原生 Swift 终端**（ANSI 解析、终端缓冲、Canvas 绘制、原生输入与辅助键盘，移植自 OpenMinis 的 Swift 终端），App 内不再包含 xterm.js/terminal.bundle 或任何业务 JS。
  内核与桥接代码来自 GPL-3.0 的 OpenMinis / ish-arm64，故 iOS 整包按 GPL-3.0 分发。
  **三个 rootfs**：默认 Alpine 3.21（musl/busybox，约 10 MB）、Alpine 3.25（约 11 MB）、Ubuntu 26.04（glibc/apt，约 110 MB，已移除冗余硬链接 coreutils 农场）；设置页可切换，均为 fakefs schema v3，由纯 Python 转换器 `fakefs_import.py` 生成并注入 `setup-desktop` / `dsh-desktop-start`。ARM64 iSH 内核已补齐 Alpine 3.21 → 3.25+ 使用的 `fchmodat2` / `openat2` / `cachestat` 等系统调用与表项。
  **桌面（setup Desktop / 视频驱动）**：iSH 内核没有 `/dev/fb0`/DRM framebuffer；采用用户态显示链路——guest 内 `Xvfb :1`（1280×800x24）+ IceWM（轻量，若装有 XFCE 则回退）+ `x11vnc`（127.0.0.1:5900，None auth），宿主用纯 Swift POSIX socket RFB 3.8 客户端接收 Raw framebuffer 并绘制，支持触摸指针与 X11 keysym 键盘输入，无 WKWebView/noVNC。聊天工具栏的桌面按钮会先执行 `setup-desktop`（apk/apt 安装 Xvfb、IceWM、x11vnc、xterm），再启动 `dsh-desktop-start`。
  **验证状态**：`xtool` 已成功编译 iOS arm64 App 并打包成未签名 IPA，`swift test` 26 项通过；静态校验了 IPA 结构、Info.plist、rootfs `pragma integrity_check=ok` 与文件类型位。Linux x86_64 无法执行 iOS arm64 二进制，也不能构建 iSH arm64 主机模拟器，因此 iSH 内核启动、rootfs 挂载、Alpine shell、原生终端、Xvfb/IceWM/x11vnc、Swift VNC 客户端均**尚未真机动态验证**。
  首次真机/模拟器验证检查清单：
  1. 侧载 IPA 后查看 Console 是否出现 `[DeepSwiftHarness iSH] kernel booted`；
  2. 打开终端确认 `/bin/sh` 启动、`apk --version` 可用，`ls /root` 能看到 Documents 里的文件；
  3. 设置页切 Ubuntu 后重启 App（仅实验性，glibc/apt 在 iSH 下可能因系统调用差异失败）；
  4. 点桌面按钮，首次会 `apk add` 下载依赖（需网络与空间），观察日志中 `[dsh] desktop ready` 与 `__DSH_DESKTOP_READY__`；
  5. 若 VNC 连接失败，查看 guest `/var/log/{xvfb,wm,x11vnc}.log`；VNC 客户端支持 Raw encoding 与自动重连 15 秒。
- **visionOS / tvOS / watchOS**：系统沙箱不允许创建 shell 子进程，也未集成 iSH，`bash` 返回结构化错误，模型会改用文件工具；
  「功能完全一致」在 watchOS / tvOS 上还受输入方式与屏幕尺寸约束，UI 需要按平台重排（已实现精简版）。

## 6. 建议的迭代顺序

1. **补齐文件工具**：`apply_patch`、`read_image`、二进制/大文件保护、先读后写策略（fs observation）。
2. **会话能力**：重命名/置顶/搜索、事件日志与投影、上下文压缩（compaction）、token 预算提示。
3. **工具生态**：后台任务（jobs）与 PTY 终端、`web_search`、`ask_user_question`、`present` 交付物卡片。
4. **插件化**：把 `Tool` / `LLMStreaming` 提升为可注册扩展点（Swift Package 插件 + 清单），对应 Cordis 的「一切皆插件」。
5. **账户与导入**：DeepSeek 账号 OAuth、导入 DeepSeek 聊天记录（需要反向工程上游 `deepseek-chat-import`）。
6. **多端增强**：visionOS 空间布局与玻璃材质、iPad 分栏（`NavigationSplitView`）、tvOS 焦点导航与远程输入、watchOS 表盘小组件与语音输入。
7. **UI 对齐**：代码高亮、表格/公式渲染、文件侧栏与终端面板（macOS/iPadOS）、设置分组细化、i18n。
8. **网络与协议**：MCP 客户端、SSH 远程主机、ACP / SDK / headless 模式、本地 HTTP 网关（供外部调用）。