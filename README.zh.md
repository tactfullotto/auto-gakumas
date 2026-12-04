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
| `demo/web/hif_session.py` | Web 工作台后端 Session 管理（SSE、配置、MuMu IPC / ADB 控制器切换与实时画面预览） |
| `demo/web/static/hif_workbench.js` | 三职业配置器 + 多维度卡牌偏好过滤编辑器 |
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
- **三职业选择器**（Sense / Logic / Anomaly），含 P-Idol 目录与能力值预览
- **配置模式：**
  - `auto` — 通过当前控制器（MuMu IPC / ADB）自动扫描识别开局卡组/P道具
  - `manual` — 跳过扫描，直接注入手填卡组 + P道具列表
  - `hybrid` — 自动扫描 + 手动指定 HIF 回忆钩子合并
- **手动卡组/P道具编辑器** — 从完整数据库逐张构建卡组
- **HIF 回忆编辑器** — 4格回忆卡、被动词条、Wiki 预设组（除外眠気/追加使用数等）
- **制作偏好面板** — 多维过滤器（类型/稀有度/强化/效果关键词/分配状态）；设置优先/避免/保留卡列表；禁用饮料ID
- **实时画面预览** — 运行中通过 MuMu IPC（或 ADB）实时镜像屏幕
- **库 JSON 导入/导出** — 保存并重载完整配置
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

### 战斗 — 出牌可靠性与模拟器自愈同步
- **手牌动画稳定**：读牌前等待手牌区域帧差均值低于 6.0（最多 3 次探测 × 0.85 秒），避免抽牌动画中误识别。
- **5 张扇形手牌收束点击与重试**：外侧槽位点击自动向内收束（`13.5%–86.5%` 宽度），二次确认点击抬起后位置；若卡牌卡在 `選択中` 则自动补点重试，未确认打出时不误记消耗。
- **步进反馈自愈**：若 `limit=1` 卡在设备上未真正触发而仍留在手中，自动回滚模拟器幻觉状态（`double_card_effect_cards`、`cards_used`、误进回合），并基于手牌变化对齐真实剩余回合数。

---

## 环境要求

- Python 3.11
- MuMu 模拟器 12 / MuMu 5 (NX)（**模拟器推荐配置：分辨率 `720×1600`、`DPI 320`，竖屏**）
  - **MuMu 原生宿主机 IPC（默认）**：零 ADB 依赖，自动发现 `external_renderer_ipc.dll`（可关闭模拟器 ADB 调试）
  - **ADB（备用可选）**：例如 `127.0.0.1:16384`
- 模拟器中已安装 Gakumas
- `gakumas_library.db`（已包含在仓库中）

> **模拟器推荐显示配置（`720×1600` / `DPI 320`）**
> 本项目全部视觉识别区域（商店网格、卡图/饮料图标、选中角标、HUD P 点与扇形手牌点击坐标）均以 **竖屏 `720×1600` 分辨率、`DPI 320`** 为基准调校。请务必将该配置设为模拟器默认显示参数，以获得最佳 OCR 准确率与点击稳定性。

```bash
pip install -r demo/requirements.txt
```

同时需要将 `tesseract` 加入 PATH（仅在使用 `--controller-mode adb` 时需要 `adb`）。

---

## 使用方法

### 命令行（无界面）
```bash
# 默认：MuMu 原生宿主机 IPC 模式（零 ADB + 拟人化安全框随机点击）
python -m demo.run_hif_local \
    --controller-mode mumu_ipc \
    --mumu-index 0 \
    --plan logic \
    --scenario hif_honsen \
    --initial-library hif_config.json \
    --csv-out hif_run.csv

# 备用：ADB 模式
python -m demo.run_hif_local \
    --controller-mode adb \
    --adb 127.0.0.1:16384 \
    --plan sense
```

### Web UI
```bash
python -m demo.web.server --host 127.0.0.1 --port 8765 --open
# 自动打开 http://127.0.0.1:8765 → H.I.F Workbench 标签
```

---

## 测试

```bash
python -m pytest demo/tests/ -q
```

共 **458 项**离线单元与集成测试（排除真机 E2E）。

---

## 实测结果

| 运行 | 模式 | 局数 | 第1局得分 | 第2局得分 |
|------|------|------|-----------|-----------|
| live7 | ADB | 2/2 ✅ | — | +1,594,997 |
| ipc_d25res（理性 #31） | MuMu 原生 IPC（零 ADB） | 2/2 ✅ | 1,523,392 | ~1,700,000+（终结前 1,244,330） |

---

## 数据来源

卡牌与饮料数据来自 [gakumas-tools/gakumas-tools](https://github.com/gakumas-tools/gakumas-tools)（commit `a82c3a3`，2026-11-15）。

---

## 许可

仅供个人研究使用。游戏资产版权归 © Bandai Namco Entertainment 所有。
