# auto-gakumas

[**中文**](README.zh.md) | [English](README.md) | [日本語](README.ja.md)

> **零 LLM** 的端到端自动化方案，适用于**学園アイドルマスター（Gakumas）H.I.F 本戦**卡牌对战——从制作日程到最终对战，支持 **MuMu 原生宿主机 IPC（默认零 ADB）** 或 ADB + 拟人化安全框随机点击 + 本地视觉 + PPO/ISMCTS 规划器全自动完成。

---

## 概述

`auto-gakumas` 通过 MuMu 模拟器完整驱动一次 Gakumas 制作周期：

1. **日程 & 课程** — 按固定每周日程选择课程/休息。
2. **卡牌奖励** — 评估并选取技能卡奖励；自动丢弃被禁/低价值卡；若换牌界面出现不可除外 M 卡则点击刷新；强制换牌时自动保护已定制强化卡。
3. **商店** — 升级卡牌、购买饮料、在最终离开前耗尽 P 点；最后一次访问时刷新商店直至 P 点花尽。
4. **H.I.F 本戦（第 1、2 局）** — 使用本地 `PPO + SO-ISMCTS` 决策引擎，无需任何云端 API 调用。

整套流程离线运行，运行时无需 LLM。

---

## 架构

```
MuMu 原生宿主机 IPC（默认零 ADB，约 11 ms/帧） / ADB（备用）
  • 直连 external_renderer_ipc.dll 实现共享内存截屏与宿主机触控注入
  • 720×1600 实机校准安全框 + 截断二维高斯拟人化随机点击与连贯双击
        │
        ▼
LiveScreenRecognizer          ← OpenCV + OCR
  • 场景检测 & 橙色 L 角选框识别
  • 卡牌/饮料/分数 OCR & 定制徽章检测
  • P点"三明治法"OCR（白色描边数字、单帧尖峰拦截与商店连续自愈）
  • 自定义改造菜单防误判路由 & 亮橙 `実行する` / 低位 `× 終了` 视觉兜底
  • 斜体纠偏剩余回合环 OCR + 连续 2 帧跳变恢复
  • 战斗手牌动画稳定等待 & 選択中卡死重试
        │
        ▼
LocalHybridDecisionAgent      ← 规则引擎 + 本地 ML
  ├── ScheduleAgent            （课程/休息选择）
  ├── CardRewardAgent          （卡牌选取、换牌保护与丢弃规则）
  ├── ShopAgent                （升级/购买/刷新 + 访问次数追踪）
  └── LiveBattlePlanner        ← PPO价值网络 + SO-ISMCTS + 步进自愈同步
            │
            └── HeadlessBattleSimulator  （快速本地推演 & P道具触发）
```

### 核心模块

| 路径 | 说明 |
|---|---|
| `demo/run_hif_local.py` | 主入口（`--controller-mode mumu_ipc\|adb`，默认 `mumu_ipc`）；支持 `on_step_callback` / `on_frame_callback` 回调 |
| `demo/maa_bridge/mumu_ipc_controller.py` | `MuMuIpcController`（直连 `external_renderer_ipc.dll`，零 ADB 触控与 ~11 ms 共享内存截屏，支持自动探测本机实例） |
| `demo/maa_bridge/click_zones.py` | 实机 `720×1600` 校准点击热区与截断二维高斯拟人化随机采样（胶囊/圆形/卡面/矩形内缩 + 抬起连贯双击） |
| `demo/agent/local_agent.py` | `LocalHybridDecisionAgent` 总调度；P-idol 数值 fallback；商店访问状态机；强制换牌定制卡保护 |
| `demo/maa_bridge/runner.py` | 步进循环；安全框随机点击；战斗手牌动画等待；5 张扇形手牌收束与 `選択中` 卡死重试；商店 P 点连续自愈 |
| `demo/vision/live_adb_recognizer.py` | `LiveScreenRecognizer`；实机校准热区；P 点三明治 OCR 与尖峰拦截；自定义菜单解析；斜体纠偏回合环 OCR；商店图标缓存 |
| `demo/sim/live_battle_planner.py` | `LiveBattlePlanner`；考前商店后台异步 PPO 预训练；一战→二战饮料 `#25` 保留机制；finisher 门控与步进自愈同步 |
| `demo/sim/battle_simulator.py` | `HeadlessBattleSimulator`；5张手牌上限；清零型终结卡与禁双倍规则；感性 P 道具（`#27092 届けたい想い` 等） |
| `demo/sim/ismcts.py` | SO-ISMCTS；反 SKIP 剪枝；Trouble 牌除外兜底；清零型终结卡剪枝 |
| `demo/sim/rl_env.py` | `GakumasActionCodec`；合法动作掩码与劣势动作剪枝 |
| `demo/core/idol_guides.py` | P-idol 默认能力值查询与能力轴排序 |
| `demo/core/hif_catalog.py` | `ProducePreferences`、HIF 回忆能力模板、职业元数据 |
| `demo/core/tracker.py` | 局内状态追踪（牌组、手牌、P道具、制作步骤） |
| `demo/web/hif_session.py` | Web 工作台后端 Session 管理（SSE、配置、MuMu IPC / ADB 控制器切换、`configs/` 配置库读写与实时画面预览） |
| `demo/web/static/hif_workbench.js` | 三职业配置器 + 多维度卡牌偏好过滤编辑器 + PPO / SO-ISMCTS 后端引擎选择 |
| `rust_sim/` | `gakumas_sim_rs` 原生 Rust 扩展（PyO3 + Rayon）：Maskable PPO 训练加速（约 16–20x）与 `RustISMCTSSearcher` SO-ISMCTS 树搜索加速（约 28–36x，全量适配感性与理性） |
| `desktop_app/` & `demo/desktop_main.py` | Windows 原生桌面端启动器（`AutoGakumas.exe`，Edge WebView2 + 系统托盘 + 单实例互斥 + Win32 Job Object 零残留子进程） |
| `demo/env_bootstrap.py` & `scripts/setup_env.ps1` | 一键自动环境检测与配置（含 `setup_env.bat`）、PyPI 镜像回退、预编译轮子安装及 `logs/`、`configs/` 目录解析 |
| `gakumas_library.db` | SQLite 数据库（926 张卡牌、28 种饮料） |

---

## H.I.F Workbench Web UI

用于配置和启动制作流程的本地 Web 界面，无需使用命令行。

**启动：**
```bash
python -m demo.web.server --host 127.0.0.1 --port 8765 --open
```

**功能：**

- **输入与截屏模式切换** — 在 WebUI 中一键切换 **MuMu 原生宿主机 IPC**（默认，零 ADB、约 11 ms 截屏、支持自动探测本机 MuMu 实例与拟人化随机点击开关）和 **ADB** 模式
- **PPO / SO-ISMCTS 后端引擎选择** — 在 H.I.F 工作台与系统设置中可手动选择 `auto`（Rust 优先自动回退）/ `rust` / `python`，并实时展示编译加速状态与上次搜索/训练耗时
- **三职业选择器**（Sense / Logic / Anomaly），含 P-Idol 目录与能力值预览
- **配置模式：**
  - `auto` — 通过当前控制器（MuMu IPC / ADB）自动扫描识别开局卡组/P道具
  - `manual` — 跳过扫描，直接注入手填卡组 + P道具列表
  - `hybrid` — 自动扫描 + 手动指定 HIF 回忆钩子合并
- **手动卡组/P道具编辑器** — 从完整数据库逐张构建卡组
- **HIF 回忆编辑器** — 4格回忆卡、被动词条、Wiki 预设组（除外眠気/追加使用数等）
- **制作偏好面板** — 多维过滤器（类型/稀有度/强化/效果关键词/分配状态）；设置优先/避免/保留卡列表；禁用饮料ID
- **实时画面预览** — 运行中通过 MuMu IPC（或 ADB）实时镜像屏幕
- **配置库一键保存与导入/导出（`configs/`）** — 点击「保存到配置库」直接保存至 `configs/` 子文件夹并在下拉框实时加载；桌面端原生文件对话框同样默认定位到 `configs/`
- **环境检测与一键修复** — 在「系统设置」页查看 Python / 依赖包 / Rust 加速模块 / `logs/` 与 `configs/` 路径状态，并可一键自动检测/修复
- **SSE 进度流** — 浏览器内逐步自动化日志实时推送

---

## 特殊规则

### 饮料 #19 — 初星スペシャル青汁（已禁用）
永不选取、购买或使用。若收到则通过 `捨てる` 自动丢弃。

### 饮料 #25 — 特製ハツボシエキス（严格门控与二战保留策略）
仅当以下**三条件同时满足**时才饮用：
1. 手中已有一张非 Legend 的 Active 卡（排除清零型终结卡）。
2. 饮用后该 Active 卡立即可打出。
3. 本回合随即打出该 Active 卡。

**一战 → 二战自动保留**：进入第一次考试（H.I.F 本戦 W7 或中间审查）若持有 **≥ 2 瓶 `#25`**，规划器在预训练、模拟推演与实时护栏全链路自动保留 **1 瓶**带入第二次考试（W9 / 最终审查），均衡两场考试爆发得分；若一战开局仅持有 1 瓶则不锁，照常用于本场爆发。

### 防检测输入 — MuMu 原生宿主机 IPC 与校准拟人化点击
- **零 ADB 原生宿主机 IPC（`mumu_ipc`，默认）**：直连 MuMu 模拟器 `external_renderer_ipc.dll` 完成触控注入与 ~11 ms 共享内存截屏，可彻底关闭模拟器 ADB 调试。
- **校准安全点击热区（`click_zones.py`）**：对菜单胶囊按钮、圆形饮料/休む图标、战斗 `SKIP`、商店 `× 終了` 以及 3~5 张扇形手牌进行 `720×1600` 实机边界校准，在安全内缩框内使用截断二维高斯分布随机采样落点，并配合打牌抬起连贯双击锚点（`σ = 6 px`）与随机按压/双击时长。

### 商店 — 花光 P 点与自定义改造防卡死
最后一次访问商店（`W8 インターバル`）优先买满饮料，再用余钱自定义改造/强化卡牌并刷新直至 P 点耗尽。内置自定义改造子界面防误判路由（防止点选方案后回落 `shop`）、亮橙 `実行する` 与低位 `× 終了` 视觉兜底，以及 P 点 OCR 单帧虚高拦截与多步连续自愈校准。

### 换牌 — M 卡刷新与定制卡保护
- 前期换牌若出现不可除外的 M 卡，点击刷新重滚换牌池。
- 强制 H.I.F `チェンジ` 界面下，自动保护已定制强化卡（`カスタマイズ済`），直接切换至未定制槽位，避免取消返回第 1 页死循环。

### 战斗 — 终结卡连击与资源清零型终结卡规则
- **成长型终结连击（`#162/#163 → #813/#814`）**：仅在追踪到 `goodConditionTurns ≥ 13` 时触发（或 OCR 被遮挡且处于最后 2 回合时允许）。
- **资源清零型单发终结卡（`#618/#619 世界一の勇気`、`#152/#153 届いて`）**：严格留至最后 1 回合（`turns_remaining == 1`）；禁止消耗已就绪的 `2x`（`#162/#163` 或 `#25`）以免第二次触发打在已清零数值上；仅在最后 1 回合且缺手时检索。
- **免行动产眠気卡 → 除外眠気卡零消耗联动（`#711/#713 → #297[mem:exile]/#585` 等）**：当抽牌堆与弃牌堆尚无 `#23 眠気` 且手牌同时持有免行动产眠気过牌卡与牌堆/弃牌除外眠気卡时，自动延后除外卡、优先打出产眠気卡无污染抽牌并获取属性，随后立即打出除外卡将该眠気放逐，白赚一次行动收益（若牌堆/弃牌已有眠気则维持先除外排雷再抽牌；内置双步资源推演与防断费护栏，Python & Rust SO-ISMCTS 1:1 同步）。

### 战斗 — 出牌可靠性与模拟器自愈同步
- **手牌动画稳定**：读牌前等待手牌区域帧差均值低于 6.0（最多 3 次探测 × 0.85 秒），避免抽牌动画中误识别。
- **5 张扇形手牌收束点击与重试**：外侧槽位点击自动向内收束（`13.5%–86.5%` 宽度），二次确认点击抬起后位置；若卡牌卡在 `選択中` 则自动补点重试，未确认打出时不误记消耗。
- **步进反馈自愈**：若 `limit=1` 卡在设备上未真正触发而仍留在手中，自动回滚模拟器幻觉状态（`double_card_effect_cards`、`cards_used`、误进回合），并基于手牌变化对齐真实剩余回合数。

### 自动返回主页与免费 AP 药水恢复
- **大厅子界面自动返回**：开局若停留在任务（`ミッション`）等非培育大厅子页面，自动识别并点击左下角 `🏠`（`ホームへ戻る`）回到主页继续启动培育（培育局内过场动画受状态锁保护，不会误触）。
- **仅使用免费体力药水恢复 AP**：遇到 `AP回復` 弹窗时仅自动选择免费的 `APドリンク`（`+` → `回復する` → `閉じる`），**严禁消耗宝石（`ジュエル`）**。

---

## 环境要求与自动配置

- **操作系统**：Windows 10 / 11（64 位）
- **Python**：**CPython 3.12+**（推荐，首次运行可通过下方一键脚本自动安装与配置）
- **OCR**：Windows 内置 **WinRT 日语 OCR（`ja`）**（无需安装 `tesseract`）。若系统尚未安装日语 OCR 语言包，请以管理员身份运行 PowerShell 执行：
  ```powershell
  Add-WindowsCapability -Online -Name "Language.OCR~~~ja-JP~0.0.1.0"
  ```
- **桌面端运行库**：Microsoft Edge WebView2 Runtime（Windows 10/11 通常已预装；缺失时一键脚本可自动安装）
- **MuMu 模拟器 12 / MuMu 5 (NX)**（**模拟器推荐配置：分辨率 `720×1600`、`DPI 320`，竖屏**）
  - **MuMu 原生宿主机 IPC（默认）**：零 ADB 依赖，自动发现 `external_renderer_ipc.dll`（可关闭模拟器 ADB 调试）
  - **ADB（备用可选）**：例如 `127.0.0.1:16384`（仅 `--controller-mode adb` 时需要 `adb`）
- **可选（源码编译）**：Rust 1.80+ 与 MSVC 构建工具（仅在从源码编译 `AutoGakumas.exe` 或 `gakumas_sim_rs` 时需要；若 `wheels/` 下存在预编译 `.whl` 将直接自动安装）
- 模拟器中已安装 Gakumas，且仓库包含只读数据库 `gakumas_library.db`

> **模拟器推荐显示配置（`720×1600` / `DPI 320`）**
> 本项目全部视觉识别区域（商店网格、卡图/饮料图标、选中角标、HUD P 点与扇形手牌点击坐标）均以 **竖屏 `720×1600` 分辨率、`DPI 320`** 为基准调校。请务必将该配置设为模拟器默认显示参数，以获得最佳 OCR 准确率与点击稳定性。

### 一键自动配置运行环境（推荐）

直接双击根目录的 **`setup_env.bat`**，或在 PowerShell 中运行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1

# 仅检测当前环境状态 / 使用 Python 直接检查并自动修复：
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1 -CheckOnly
python -m demo.env_bootstrap --setup
```

脚本会自动完成以下全部配置（日志写入 `logs/env_setup.log`）：
1. 自动创建 `logs/` 与 `configs/` 专用子文件夹；
2. 检测可用 Python 3.12+（若缺失则自动通过 `winget` 或 python.org 官方静默安装器进行用户级安装）；
3. 若当前解释器尚未同时就绪依赖与 Rust 加速模块（含 `uv` 等 PEP 668 `EXTERNALLY-MANAGED` 托管环境），自动创建并使用隔离的 `.venv` 虚拟环境；
4. 安装 `demo/requirements.txt` 缺失依赖（官方源超时自动切换清华 TUNA / 阿里云 PyPI 镜像）；
5. 自动安装 `wheels/` 下匹配的 `gakumas_sim_rs-*.whl` Rust 加速包（若无预编译包且本机有 `cargo` 则自动通过 `maturin` 编译安装）；
6. 检测 Edge WebView2 Runtime 与 Windows WinRT 日语 OCR (`ja`) 状态。

---

## 使用指南

### 方式一：Windows 安装包 / 原生桌面端（`AutoGakumas-Setup-0.1.4-x64.exe` / `AutoGakumas.exe`，推荐）

**直接安装（图形向导 / 静默安装）**：
- 双击 **`dist\AutoGakumas-Setup-0.1.4-x64.exe`** 启动 Windows 原生安装向导（默认安装至 `%LOCALAPPDATA%\Programs\AutoGakumas`，无需管理员权限，自动创建桌面/开始菜单快捷方式并注册到系统「应用和功能」）。
- 卸载时通过系统「应用和功能」或安装目录内 `Uninstall.exe` 卸载，**默认保留您的 `configs/` 配置与 `logs/` 日志**（勾选「同时删除个人配置与运行日志」或传入 `--purge-user-data` 才会一并清理）。
- 支持静默安装/卸载参数（适合自动化部署）：
  ```powershell
  .\dist\AutoGakumas-Setup-0.1.4-x64.exe --silent --dir "D:\AutoGakumas" | Out-Null
  "D:\AutoGakumas\Uninstall.exe" --uninstall --silent | Out-Null
  ```

**从源码一键打包 Windows 安装包 / 桌面端**：

```powershell
# 一键构建 Rust 加速轮子 + AutoGakumas.exe + Windows 安装包 -> dist\AutoGakumas-Setup-0.1.4-x64.exe
# （也可直接双击根目录 build_installer.bat）
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_installer.ps1

# 仅构建 Rust 加速轮子 + Windows 原生桌面端 AutoGakumas.exe
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_portable.ps1

# 可选：跳过 wheel 重编译，并打包独立绿色便携目录 -> dist\AutoGakumas-win64\
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_portable.ps1 -SkipWheel -BundlePortable
```

构建完成后直接双击 **`AutoGakumas.exe`** 即可启动：
- **零黑框原生窗口**：内置 Edge WebView2 与系统托盘，退出时通过 Win32 Job Object 自动清理全部子进程（零残留）。
- **启动自动配环境**：首次运行若缺少 Python 或依赖包，会在启动页实时展示进度并自动调用环境配置流程；也可通过 `AutoGakumas.exe --setup-env` 或 `AutoGakumas.exe --smoke-test` 在命令行完成环境配置与自检。
- **桌面端快捷栏与托盘**：顶部桌面工具栏与右下角托盘菜单均提供一键 **导入/导出配置 JSON**、**打开配置目录（`configs/`）**、**打开日志目录（`logs/`）**、**打开截图目录** 与 **停止当前培育**。

### 方式二：H.I.F Workbench Web UI（浏览器模式）

```bash
python -m demo.web.server --host 127.0.0.1 --port 8765 --open
# 自动打开 http://127.0.0.1:8765 → H.I.F 培育台
```

1. 选择职业流派与 P 偶像，或直接从顶部下拉框加载 `configs/` 中的配置文件。
2. 在「运行配置与启动」页确认控制模式（默认 `MuMu 原生宿主机 IPC`）、录入模式（推荐 `hybrid` 混合模式）以及 PPO / SO-ISMCTS 加速后端（默认 `auto`）。
3. 点击「保存到配置库」可将当前方案一键保存至 `configs/`，下次启动自动加载或随时切换；点击「▶ 启动 H.I.F 自动化」开始全自动培育。

### 方式三：命令行（无界面 CLI）

```bash
# 默认：MuMu 原生宿主机 IPC + Rust 优先 PPO/SO-ISMCTS（日志自动存入 logs/，档案存入 configs/）
python -m demo.run_hif_local \
    --controller-mode mumu_ipc \
    --mumu-index 0 \
    --plan logic \
    --scenario hif_honsen \
    --loadout-mode hybrid \
    --ppo-backend auto \
    --ismcts-backend auto \
    --initial-library configs/hif_config_logic_163.json

# 备用：ADB 模式
python -m demo.run_hif_local \
    --controller-mode adb \
    --adb 127.0.0.1:16384 \
    --plan sense \
    --ppo-backend auto \
    --ismcts-backend auto
```

> 提示：CLI 传入不带目录的裸文件名时（如 `--initial-library hif_config_logic_163.json`、`--csv-out run.csv`、`--log-out run.log`、`--library-out lib.json`），会自动分别定位到 `configs/` 或 `logs/` 子文件夹。

### 目录约定（运行日志与配置文件分离）

| 目录 | 存放内容 | 自定义覆盖方式 |
|---|---|---|
| `logs/` | 桌面端/后端服务日志 `backend.log`、环境配置日志 `env_setup.log`、单局运行日志 `hif_run_*.log` 与逐步结构化记录 `hif_run_*.csv` | `--log-dir <路径>` 或环境变量 `AUTOGAKUMAS_LOGS_DIR` |
| `configs/` | 导出的培育方案 `hif_config_*.json`、实机扫描档案 `produce_library_*.json`、自动持久化配置 `hif_autosave.json` / `app_settings.json` 与桌面窗口状态 `window.json` | `--configs-dir <路径>` 或环境变量 `AUTOGAKUMAS_CONFIGS_DIR` |

---

## 测试

```bash
python -m pytest demo/tests/ -q
```

---

## 实测结果

| 运行 | 模式 | 局数 | 第1局得分 | 第2局得分 / 综合表现 |
|------|------|------|-----------|----------------------|
| live7 | ADB | 2/2 ✅ | — | +1,594,997 |
| ipc_d25res（理性 #31） | MuMu 原生 IPC（零 ADB） | 2/2 ✅ | 1,523,392 | ~1,700,000+（终结前 1,244,330） |
| ipc_ismcts_rs（理性 #163） | MuMu IPC + Rust PPO / SO-ISMCTS | 2/2 ✅ | W7 `bestVal=698,420` | 赛后 H.I.F 综合分 **3,408,264**（58/58 步 Rust 搜索均耗时 **11.12 ms**） |

---

## 数据来源

卡牌与饮料数据来自 [gakumas-tools/gakumas-tools](https://github.com/gakumas-tools/gakumas-tools)（commit `a82c3a3`，2026-11-15）。

---

## 许可

仅供个人研究使用。游戏资产版权归 © Bandai Namco Entertainment 所有。
