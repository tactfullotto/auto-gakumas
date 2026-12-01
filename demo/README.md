# Gakumas 纯本地离线智能打牌与 MaaFramework 自动化系统 (`demo/`)

本目录实现了一个保持根目录既有资产（`cards/`、`drinks/`、`reference/`、`gakumas_library.db`、`manifest.json`、`README.md`）**完全只读**、**100% 本地离线运行（零外部 LLM API 依赖）** 的《学园偶像大师》（Gakumas）智能打牌与自动化系统。

## 目录结构

```text
demo/
├── app.py                   # CLI、Rich 三面板与 --mode ui 启动入口
├── run_hif_local.py         # H.I.F 本戦纯本地端到端自动化 CLI（ADB + PPO + SO-ISMCTS）
├── web/                     # 参考 MFAAvalonia 结构的桌面风格 Web 前端与 HTTP/SSE API
├── schemas.py               # 跨模块数据契约 (ScreenObservation / LegalAction / DecisionResult)
├── requirements.txt         # 纯本地运行依赖清单
├── core/                    # 只读知识库查询、状态追踪、费用规则、攻略与观测摘要构建
├── vision/                  # 本地职业白名单图像识别、卡库扫描、ROI/OCR 与 Mock 合成帧生成器
├── sim/                     # 本戦战斗模拟器、Maskable PPO 策略网络与 SO-ISMCTS 在线搜索
├── agent/                   # 纯本地混合决策智能体 (LocalHybridDecisionAgent) 与快速启发式规则引擎 (LocalDecisionAgent)
├── maa_bridge/              # Base/Mock/ADB/Win32 控制器、pipeline.json、CustomRecognition/Action 与 Runner
└── tests/                   # 单元测试、集成测试与端到端离线闭环测试
```

## 快速运行

在工作区根目录 `c:\Users\josha\Desktop\gakumas` 下执行：

### 0. 启动 MFAAvalonia 风格前端控制台（推荐）

启动基于毛玻璃多实例布局的前端控制界面（含 H.I.F 培育工作台、任务队列、实时视图与 BBox/点击准星叠加、多实例监视、只读卡牌图鉴与 ADB/本地引擎设置）：

```bash
python demo/app.py --mode ui --ui-port 8765 --open-browser
```

启动后在浏览器访问 `http://127.0.0.1:8765/` 即可一键切换 `Mock 合成帧` / `ADB 模拟器` / `Win32 窗口` 模式及 `启发式规则` / `PPO + SO-ISMCTS 混合引擎`。

### 1. Mock 演示模式（完全离线）

自动基于 `cards/` 与 `drinks/` 合成培育日程、三选一加卡、战斗打牌与弹窗画面，并展示 3 个 Rich 实时面板：

```bash
python demo/app.py --mode mock --plan sense --steps 5 --engine hybrid
```

遍历感性 / 理性 / 异常全部三种职业：

```bash
python demo/app.py --mode mock --plan all --steps 4 --delay 0
```

### 2. ADB 实机 / Android 模拟器与 H.I.F 本地混合引擎

直接运行纯本地 H.I.F 自动化：

```bash
python -m demo.run_hif_local --adb 127.0.0.1:16384 --plan logic --loadout-mode hybrid
```

或通过通用 CLI 连接模拟器：

```bash
python demo/app.py --mode adb --host 192.168.0.115 --port 5555 --root-pwd root/114514 --plan sense --steps 5
```

### 3. Win32 桌面窗口模式

```bash
python demo/app.py --mode win32 --window-title "学园偶像大师" --plan sense --steps 5
```

## 运行全部离线测试

```bash
python -m pytest demo/tests/ -q
```
