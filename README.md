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
| `demo/web/hif_session.py` | Web workbench session manager (SSE, loadout config, MuMu IPC / ADB controller switcher & live preview) |
| `demo/web/static/hif_workbench.js` | 3-profession configurator + multi-filter card preference editor |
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
- **3-profession selector** (Sense / Logic / Anomaly) with P-Idol catalog and stat preview
- **Loadout modes:**
  - `auto` — scan deck/P-items at run start via active controller (MuMu IPC / ADB)
  - `manual` — skip scan; inject a hand-crafted deck + P-item list directly
  - `hybrid` — scan + manually specified H.I.F memory hooks merged at start
- **Manual card/P-item editor** — build your deck card by card from the full DB
- **H.I.F Memory editor** — 4-slot memory cards, passive bonuses, and wiki preset groups
- **Produce Preferences panel** — multi-filter card selector (type / rarity / upgraded / effect keyword / assignment status); set priority/avoid/keep card lists; banned drink IDs
- **Live screen preview** — real-time screen mirror over MuMu IPC (or ADB) during a run
- **Library JSON import/export** — save and reload full loadout configs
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

### Battle — tap reliability & simulator self-healing
- **Hand animation stabiliser**: waits for hand-area motion < 6.0 mean-pixel-delta (up to 3 probes × 0.85 s) before reading cards.
- **5-card fanned tap clamping & retry**: clamps outer card taps inward (`13.5%–86.5%` width), confirms on the lifted hitbox, and retries automatically if a card remains stuck in `選択中`.
- **Step-feedback self-healing**: if a `limit=1` card fails to fire on device and stays in hand, rolls back phantom simulator state (`double_card_effect_cards`, `cards_used`, premature turn advance) and reconciles remaining turns against hand changes.

---

## Requirements

- Python 3.11
- MuMu Player 12 / MuMu Player 5 (NX) (**Recommended display config: `720×1600` resolution, `320 DPI`, portrait**)
  - **MuMu Native Host IPC (default)**: zero-ADB; auto-discovers `external_renderer_ipc.dll` (ADB debugging can be turned off)
  - **ADB (optional fallback)**: e.g. `127.0.0.1:16384`
- Gakumas installed in emulator
- `gakumas_library.db` (included in repo)

> **Recommended Emulator Settings (`720×1600`, `DPI 320`)**
> All vision ROIs (shop grids, card/drink icons, L-corner selection brackets, HUD P-points, and fanned hand tap regions) are calibrated for portrait **`720×1600` @ `320 DPI`**. Using this exact display configuration is strongly recommended for reliable OCR and tap accuracy.

```bash
pip install -r demo/requirements.txt
```

Also requires `tesseract` on PATH (`adb` is only needed when using `--controller-mode adb`).

---

## Usage

### CLI (headless)
```bash
# Default: MuMu native host IPC (zero-ADB, humanized random click-zones enabled)
python -m demo.run_hif_local \
    --controller-mode mumu_ipc \
    --mumu-index 0 \
    --plan logic \
    --scenario hif_honsen \
    --initial-library hif_config.json \
    --csv-out hif_run.csv

# Fallback: ADB mode
python -m demo.run_hif_local \
    --controller-mode adb \
    --adb 127.0.0.1:16384 \
    --plan sense
```

### Web UI
```bash
python -m demo.web.server --host 127.0.0.1 --port 8765 --open
# Opens http://127.0.0.1:8765  →  H.I.F Workbench tab
```

---

## Tests

```bash
python -m pytest demo/tests/ -q
```

**458** offline unit & integration tests (excluding live-device E2E).

---

## Live Results

| Run | Mode | Rounds | Round 1 Score | Round 2 Score |
|-----|------|--------|---------------|---------------|
| live7 | ADB | 2/2 ✅ | — | +1,594,997 |
| ipc_d25res (Logic #31) | MuMu IPC (zero-ADB) | 2/2 ✅ | 1,523,392 | ~1,700,000+ (pre-finisher 1,244,330) |

---

## Data Sources

Card and drink data from [gakumas-tools/gakumas-tools](https://github.com/gakumas-tools/gakumas-tools) (commit `a82c3a3`, 2026-11-15).

---

## License

Research / personal use. Game assets © Bandai Namco Entertainment.
