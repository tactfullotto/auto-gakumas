# auto-gakumas

[中文](README.zh.md) | [**English**](README.md) | [日本語](README.ja.md)

> **Zero-LLM** end-to-end automation for the **学園アイドルマスター (Gakumas) H.I.F 本戦** card game — from produce schedule to final battle, powered by **MuMu native host IPC (zero-ADB default)** or ADB + calibrated humanized touch + local vision + PPO/ISMCTS planner.

---

## Overview

`auto-gakumas` drives MuMu emulator through an entire Gakumas produce cycle:

1. **Schedule & Lessons** — follows a fixed weekly schedule, selects lessons and rest.
2. **Card Rewards** — evaluates and picks card rewards; auto-discards banned/low-value cards; retries shop refresh if unremovable M-cards appear in swap screen; protects customized cards on mandatory swaps.
3. **Shop** — upgrades cards, buys drinks, spends remaining P-points before final departure; refreshes shop to maximize spend in the last visit.
4. **H.I.F 本戦 (Rounds 1 & 2)** — plays both battle rounds using a local `PPO + SO-ISMCTS` decision engine with no cloud API calls.

The entire pipeline runs offline. No LLM or remote inference is required at runtime.

---

## Architecture

```
MuMu Native Host IPC (default, zero-ADB, ~11 ms/frame)  /  ADB (fallback)
  • direct shared-memory capture & host touch via external_renderer_ipc.dll
  • calibrated safe click-zones + truncated 2D Gaussian humanized random taps
        │
        ▼
LiveScreenRecognizer          ← OpenCV + OCR
  • scene detection & L-corner deck selection
  • card/drink/score OCR & customization badge check
  • P-point sandwich OCR (outlined white digits, spike guard & shop self-healing)
  • customize-menu routing & bright-orange `実行する` / low `終了` visual fallbacks
  • italic-deshear turn-ring OCR + 2-frame drop recovery
  • battle hand animation stabiliser & stuck-selection retry
        │
        ▼
LocalHybridDecisionAgent      ← rule engine + local ML
  ├── ScheduleAgent            (lesson / rest selection)
  ├── CardRewardAgent          (card pick, swap protection & discard rules)
  ├── ShopAgent                (upgrade / buy / refresh + visit tracking)
  └── LiveBattlePlanner        ← PPO value network + SO-ISMCTS + step self-healing
            │
            └── HeadlessBattleSimulator  (fast local rollouts & P-item triggers)
```

### Key modules

| Path | Description |
|---|---|
| `demo/run_hif_local.py` | Main entry point (`--controller-mode mumu_ipc\|adb`, default `mumu_ipc`); supports `on_step_callback` / `on_frame_callback` hooks |
| `demo/maa_bridge/mumu_ipc_controller.py` | `MuMuIpcController` via `external_renderer_ipc.dll` (zero-ADB host touch & ~11 ms shared-memory screencap, auto instance discovery) |
| `demo/maa_bridge/click_zones.py` | Real-screen-calibrated `720×1600` hitboxes & truncated 2D Gaussian humanized random sampling (`pill`/`circle`/`card`/`rect` + double-tap coherence) |
| `demo/agent/local_agent.py` | `LocalHybridDecisionAgent` orchestrator; P-idol stat fallback; shop visit state machine; mandatory swap protection |
| `demo/maa_bridge/runner.py` | Step loop; bbox-bounded humanized tapping; battle hand animation wait; 5-card fanned tap clamping & `選択中` stuck-card retry; shop P-point reconciliation |
| `demo/vision/live_adb_recognizer.py` | `LiveScreenRecognizer`; calibrated UI hitboxes; P-point sandwich OCR & spike guard; customize-menu parser; italic-deshear turn-ring OCR; shop icon cache |
| `demo/sim/live_battle_planner.py` | `LiveBattlePlanner`; post-shop async PPO pretraining; Exam 1→Exam 2 Drink `#25` reservation; finisher combo gating; step-feedback self-healing |
| `demo/sim/battle_simulator.py` | `HeadlessBattleSimulator`; 5-card hand cap; resource-zeroing finisher & 2x-forbid rules; Sense P-items (`#27092 届けたい想い`, etc.) |
| `demo/sim/ismcts.py` | SO-ISMCTS; anti-SKIP pruning; trouble-exile fallback; zeroing-finisher pruning |
| `demo/sim/rl_env.py` | `GakumasActionCodec`; legal action masking & dominated-action pruning |
| `demo/core/idol_guides.py` | P-idol default stat lookup & stat-axis ordering |
| `demo/core/hif_catalog.py` | `ProducePreferences`, HIF memory ability templates, plan metadata |
| `demo/core/tracker.py` | In-run state tracker (deck, hand, P-items, produce step) |
| `demo/web/hif_session.py` | Web workbench session manager (SSE, loadout config, MuMu IPC / ADB controller switcher, `configs/` library storage & live preview) |
| `demo/web/static/hif_workbench.js` | 3-profession configurator + multi-filter card preference editor + PPO / SO-ISMCTS backend switcher |
| `rust_sim/` | `gakumas_sim_rs` native Rust extension (PyO3 + Rayon): Maskable PPO training (~16–20x speedup) & `RustISMCTSSearcher` SO-ISMCTS (~28–36x speedup for Logic & Sense) |
| `desktop_app/` & `demo/desktop_main.py` | Native Windows desktop launcher (`AutoGakumas.exe`, Edge WebView2 + system tray + single-instance mutex + Win32 Job Object zero-orphan lifecycle) |
| `demo/env_bootstrap.py` & `scripts/setup_env.ps1` | One-click automatic environment checker & provisioner (with `setup_env.bat`), PyPI mirror fallback, prebuilt wheel installer, and `logs/` & `configs/` path resolver |
| `gakumas_library.db` | SQLite card & drink database (926 cards, 28 drinks) |

---

## H.I.F Workbench Web UI

A local web interface for configuring and launching produce runs without touching the CLI.

**Launch:**
```bash
python -m demo.web.server --host 127.0.0.1 --port 8765 --open
```

**Features:**

- **Input & capture backend switcher** — toggle between **MuMu Native Host IPC** (default, zero-ADB, ~11 ms capture, auto-detect local instances, humanized random click toggle) and **ADB** directly in the Web UI
- **PPO & SO-ISMCTS engine selector** — switch `auto` (Rust-preferred with automatic Python fallback) / `rust` / `python` backends with live acceleration status & search latency indicators
- **3-profession selector** (Sense / Logic / Anomaly) with P-Idol catalog and stat preview
- **Loadout modes:**
  - `auto` — scan deck/P-items at run start via active controller (MuMu IPC / ADB)
  - `manual` — skip scan; inject a hand-crafted deck + P-item list directly
  - `hybrid` — scan + manually specified H.I.F memory hooks merged at start
- **Manual card/P-item editor** — build your deck card by card from the full DB
- **H.I.F Memory editor** — 4-slot memory cards, passive bonuses, and wiki preset groups
- **Produce Preferences panel** — multi-filter card selector (type / rarity / upgraded / effect keyword / assignment status); set priority/avoid/keep card lists; banned drink IDs
- **Live screen preview** — real-time screen mirror over MuMu IPC (or ADB) during a run
- **One-click `configs/` save & JSON import/export** — save profiles directly into the dedicated `configs/` subfolder and reload from the dropdown (native file dialogs in Desktop mode also open directly in `configs/`)
- **Environment diagnostics & one-click repair** — inspect Python, dependencies, Rust acceleration, and `logs/` + `configs/` paths from Settings and repair with one click
- **SSE progress stream** — live step-by-step automation log in the browser

---

## Special Rules

### Drink #19 — 初星スペシャル青汁 (banned)
Never select, buy, or use. Auto-discarded via `捨てる` if received.

### Drink #25 — 特製ハツボシエキス (strict gating & Exam 2 reservation)
Only consumed when **all three** conditions hold:
1. A non-Legend Active card (excluding resource-zeroing finishers) is already in hand.
2. The active card is playable immediately after the drink effect.
3. Commits to playing that Active card the same turn.

**Exam 1 → Exam 2 reservation**: When entering Exam 1 (H.I.F Round 1 / W7 or midterm) holding **≥ 2 bottles of `#25`**, the planner automatically reserves **1 bottle** for Exam 2 (H.I.F Round 2 / W9) across pretraining, simulation, and live action guards to keep both rounds evenly scored. Holding only 1 bottle in Exam 1 remains freely usable.

### Anti-Detection Input — MuMu Native Host IPC & Calibrated Humanized Clicking
- **Zero-ADB Host IPC (`mumu_ipc`, default)**: Connects directly to MuMu Player's `external_renderer_ipc.dll` for both touch input and ~11 ms shared-memory screen capture, allowing emulator ADB debugging to be disabled completely.
- **Calibrated safe click-zones (`click_zones.py`)**: All menus, pills, circles (P-drinks / `休む` / `ホーム`), battle `SKIP`, shop `× 終了`, and 3–5 fanned battle cards sample randomized coordinates strictly inside shape-inset safe hitboxes using a truncated 2D Gaussian distribution, with coherent lifted double-tap anchors (`σ = 6 px`) and randomized press-hold (`45–95 ms`) / double-tap intervals.

### Shop — spend all P-points & customize menu resilience
On the final shop visit (`W8 インターバル`), fills all drink slots first, then customizes/upgrades cards and refreshes until P-points are exhausted. Includes customize-menu sub-screen routing (preventing post-selection misrouting to `shop`), visual fallbacks for bright-orange `実行する` / low `× 終了`, and P-point OCR spike protection with multi-step reconciliation.

### Card swap — M-card refresh & customization protection
- If an unremovable M-card appears in the early-game card exchange, click refresh to reroll.
- On mandatory H.I.F `チェンジ` screens, customized cards (`カスタマイズ済`) are protected by immediately switching to a non-customized slot instead of looping on cancel.

### Battle — finisher combo & resource-zeroing finisher rules
- **Scaling finisher (`#162/#163 → #813/#814`)**: combo is only allowed when tracked `goodConditionTurns ≥ 13` (or OCR is occluded in the last 2 turns while the finisher is visually playable).
- **Resource-zeroing solo finishers (`#618/#619 世界一の勇気`, `#152/#153 届いて`)**: held strictly until the final turn (`turns_remaining == 1`), never paired with armed `2x` (`#162/#163` or `#25`) so the second trigger doesn't fire on a zeroed stat, and tutored only on the final turn if missing from hand.
- **Free trouble-generator → deck/discard trouble-exiler combo ordering (`#711/#713 → #297[mem:exile]/#585`, etc.)**: when `draw_pile` and `discard_pile` contain 0 `#23 眠気` and hand holds both a free trouble-generating draw/stat card and a deck/discard trouble-exiler, the planner defers the exiler, plays the generator first (drawing from a clean deck and gaining stats), and immediately exiles the newly created `眠気` afterward for a net-free action (reversing to exile-first whenever deck/discard already holds `眠気`; guarded by two-step resource projection & starvation checks with 1:1 Python/Rust SO-ISMCTS parity).

### Battle — tap reliability & simulator self-healing
- **Hand animation stabiliser**: waits for hand-area motion < 6.0 mean-pixel-delta (up to 3 probes × 0.85 s) before reading cards.
- **5-card fanned tap clamping & retry**: clamps outer card taps inward (`13.5%–86.5%` width), confirms on the lifted hitbox, and retries automatically if a card remains stuck in `選択中`.
- **Step-feedback self-healing**: if a `limit=1` card fails to fire on device and stays in hand, rolls back phantom simulator state (`double_card_effect_cards`, `cards_used`, premature turn advance) and reconciles remaining turns against hand changes.

### Auto-Return to Home & Free AP Potion Recovery
- **Lobby sub-menu auto-return**: if launched on a non-produce lobby sub-menu (e.g. `ミッション`), automatically detects and taps the bottom-left `🏠` (`ホームへ戻る`) button to return Home (guarded against firing during mid-produce cutscenes).
- **Free AP drink replenishment only**: when an `AP回復` modal appears, automatically refills AP using free `APドリンク` potions (`+` → `回復する` → `閉じる`) and **strictly refuses Jewel (`ジュエル`) consumption**.

---

## Requirements & Automatic Environment Setup

- **OS**: Windows 10 / 11 (64-bit)
- **Python**: **CPython 3.12+** (recommended; automatically installed/configured via the one-click script below)
- **OCR**: Built-in **Windows WinRT Japanese OCR (`ja`)** (no `tesseract` needed). If missing, install via elevated PowerShell:
  ```powershell
  Add-WindowsCapability -Online -Name "Language.OCR~~~ja-JP~0.0.1.0"
  ```
- **Desktop Runtime**: Microsoft Edge WebView2 Runtime (preinstalled on Windows 10/11; auto-installed by the setup script if absent)
- **MuMu Player 12 / MuMu Player 5 (NX)** (**Recommended display config: `720×1600` resolution, `320 DPI`, portrait**)
  - **MuMu Native Host IPC (default)**: zero-ADB; auto-discovers `external_renderer_ipc.dll` (ADB debugging can be turned off)
  - **ADB (optional fallback)**: e.g. `127.0.0.1:16384` (`adb` is only needed with `--controller-mode adb`)
- **Optional (building from source)**: Rust 1.80+ & MSVC Build Tools (only needed to build `AutoGakumas.exe` or `gakumas_sim_rs` from source; prebuilt `.whl` files under `wheels/` are installed automatically)
- Gakumas installed in emulator + read-only `gakumas_library.db` (included in repo)

> **Recommended Emulator Settings (`720×1600`, `DPI 320`)**
> All vision ROIs (shop grids, card/drink icons, L-corner selection brackets, HUD P-points, and fanned hand tap regions) are calibrated for portrait **`720×1600` @ `320 DPI`**. Using this exact display configuration is strongly recommended for reliable OCR and tap accuracy.

### One-Click Automatic Setup (Recommended)

Double-click **`setup_env.bat`** in the repository root, or run in PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1

# Check-only mode or direct Python check/repair:
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1 -CheckOnly
python -m demo.env_bootstrap --setup
```

The bootstrapper automatically (logging to `logs/env_setup.log`):
1. Creates dedicated `logs/` and `configs/` subfolders;
2. Locates Python 3.12+ (or installs user-scoped CPython 3.12 via `winget` / python.org silent installer);
3. Creates an isolated `.venv` whenever the discovered interpreter is missing dependencies or Rust acceleration (safely protecting `uv` / PEP 668 `EXTERNALLY-MANAGED` Python installations);
4. Installs missing packages from `demo/requirements.txt` (with automatic PyPI mirror fallback);
5. Installs a compatible prebuilt `wheels/gakumas_sim_rs-*.whl` (or compiles via `maturin` if `cargo` is available);
6. Verifies Microsoft Edge WebView2 Runtime and Windows WinRT Japanese OCR (`ja`).

---

## Usage Guide

### Option 1: Windows Installer / Native Desktop App (`AutoGakumas-Setup-0.1.3-x64.exe` / `AutoGakumas.exe`, Recommended)

**Installing (GUI Wizard / Unattended CLI)**:
- Double-click **`dist\AutoGakumas-Setup-0.1.3-x64.exe`** to launch the native Windows Setup Wizard (installs per-user to `%LOCALAPPDATA%\Programs\AutoGakumas` by default with no UAC admin prompt, creates Desktop & Start Menu shortcuts, and registers in Windows "Apps & Features").
- Uninstalling via "Apps & Features" or `Uninstall.exe` **preserves your `configs/` and `logs/` by default** (pass `--purge-user-data` or check the purge box in the GUI to remove them too).
- Supports unattended silent CLI flags:
  ```powershell
  .\dist\AutoGakumas-Setup-0.1.3-x64.exe --silent --dir "D:\AutoGakumas" | Out-Null
  "D:\AutoGakumas\Uninstall.exe" --uninstall --silent | Out-Null
  ```

**Building the Windows Installer / Desktop App from source**:

```powershell
# One-command build: Rust wheel + AutoGakumas.exe + standalone installer -> dist\AutoGakumas-Setup-0.1.3-x64.exe
# (Or double-click build_installer.bat in the repo root)
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_installer.ps1

# Build Rust acceleration wheel + native Windows AutoGakumas.exe only
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_portable.ps1

# Optional: skip wheel rebuild and stage a clean portable folder -> dist\AutoGakumas-win64\
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_portable.ps1 -SkipWheel -BundlePortable
```

Double-click **`AutoGakumas.exe`** to launch:
- **Zero-console native window**: Edge WebView2 UI + system tray + single-instance guard + Win32 Job Object guaranteeing zero orphan Python/PPO subprocesses on exit.
- **Automatic first-run setup**: if Python or required dependencies are missing, the splash screen displays live progress while auto-provisioning the runtime environment (`AutoGakumas.exe --setup-env` and `AutoGakumas.exe --smoke-test` are also supported on CLI).
- **Quick actions**: top desktop toolbar & tray menu provide one-click **Import/Export JSON**, **Open Configs (`configs/`)**, **Open Logs (`logs/`)**, **Open Debug Screenshots**, and **Stop Run**.

### Option 2: H.I.F Workbench Web UI (Browser)

```bash
python -m demo.web.server --host 127.0.0.1 --port 8765 --open
# Opens http://127.0.0.1:8765  →  H.I.F Workbench tab
```

1. Pick a profession and P-Idol, or load an existing profile from the `configs/` dropdown.
2. Confirm input mode (`MuMu Native Host IPC` default), loadout mode (`hybrid` recommended), and PPO / SO-ISMCTS engines (`auto` default).
3. Click **Save to Config Library** to persist the JSON directly into `configs/`, then launch H.I.F automation.

### Option 3: CLI (Headless)

```bash
# Default: MuMu native host IPC + Rust-preferred PPO/SO-ISMCTS (logs -> logs/, library -> configs/)
python -m demo.run_hif_local \
    --controller-mode mumu_ipc \
    --mumu-index 0 \
    --plan logic \
    --scenario hif_honsen \
    --loadout-mode hybrid \
    --ppo-backend auto \
    --ismcts-backend auto \
    --initial-library configs/hif_config_logic_163.json

# Fallback: ADB mode
python -m demo.run_hif_local \
    --controller-mode adb \
    --adb 127.0.0.1:16384 \
    --plan sense \
    --ppo-backend auto \
    --ismcts-backend auto
```

> Tip: passing bare filenames to `--initial-library`, `--library-out`, `--csv-out`, or `--log-out` automatically resolves them inside `configs/` or `logs/`.

### Subfolder Layout (`logs/` & `configs/`)

| Directory | Contents | Override |
|---|---|---|
| `logs/` | Desktop/backend log `backend.log`, setup log `env_setup.log`, per-run logs `hif_run_*.log`, and per-step CSV traces `hif_run_*.csv` | `--log-dir <path>` or `AUTOGAKUMAS_LOGS_DIR` |
| `configs/` | Exported/saved loadout JSONs `hif_config_*.json`, scanned libraries `produce_library_*.json`, auto-persisted settings `hif_autosave.json` / `app_settings.json`, and desktop `window.json` | `--configs-dir <path>` or `AUTOGAKUMAS_CONFIGS_DIR` |

---

## Tests

```bash
python -m pytest demo/tests/ -q
```

---

## Live Results

| Run | Mode | Rounds | Round 1 Score | Round 2 / Overall Result |
|-----|------|--------|---------------|--------------------------|
| live7 | ADB | 2/2 ✅ | — | +1,594,997 |
| ipc_d25res (Logic #31) | MuMu IPC (zero-ADB) | 2/2 ✅ | 1,523,392 | ~1,700,000+ (pre-finisher 1,244,330) |
| ipc_ismcts_rs (Logic #163) | MuMu IPC + Rust PPO / SO-ISMCTS | 2/2 ✅ | W7 `bestVal=698,420` | Combined H.I.F score **3,408,264** (58/58 Rust ISMCTS decisions avg **11.12 ms**) |

---

## Data Sources

Card and drink data from [gakumas-tools/gakumas-tools](https://github.com/gakumas-tools/gakumas-tools) (commit `a82c3a3`, 2026-11-15).

---

## License

Research / personal use. Game assets © Bandai Namco Entertainment.
