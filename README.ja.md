# auto-gakumas

[中文](README.zh.md) | [English](README.md) | [**日本語**](README.ja.md)

> **LLM 不使用**のエンドツーエンド自動化ツール。**学園アイドルマスター H.I.F 本戦**カードゲームを、**MuMu ネイティブホスト IPC（デフォルト・ゼロ ADB）** または ADB + 擬人化ランダムクリック + ローカルビジョン + PPO/ISMCTS プランナーで完全自動化します。

---

## 概要

`auto-gakumas` は MuMu エミュレーターを通じて、Gakumas のプロデュースサイクル全体を自動操作します：

1. **スケジュール & レッスン** — 固定週次スケジュールに従い、レッスン・休憩を選択。
2. **カード報酬** — スキルカード報酬を評価・選択。禁止/低価値カードは自動廃棄。交換画面に除外不可の M カードが表示された場合はリフレッシュし、強制チェンジ時はカスタマイズ済みカードを保護。
3. **ショップ** — カード強化・ドリンク購入・P ポイントの完全消費（最終訪問時は P ポイントが尽きるまでリフレッシュ）。
4. **H.I.F 本戦（第 1・第 2 ラウンド）** — ローカルの `PPO + SO-ISMCTS` 決定エンジンで対戦。クラウド API 不要。

すべてオフラインで動作。実行時に LLM は不要です。

---

## アーキテクチャ

```
MuMu ネイティブホスト IPC（デフォルト・ゼロ ADB・約 11 ms/frame） / ADB（フォールバック）
  • external_renderer_ipc.dll 直結による共有メモリキャプチャ & ホストタッチ注入
  • 720×1600 実機校正セーフクリック領域 + 切断 2 次元正規分布ランダムタップ
        │
        ▼
LiveScreenRecognizer          ← OpenCV + OCR
  • シーン検出 & オレンジ L 字選択枠検出
  • カード/ドリンク/スコア OCR & カスタマイズバッジ判定
  • Pポイント「サンドイッチ法」OCR（白縁数字・スパイク抑制 & ショップ自己修復）
  • カスタマイズメニュー誤ルーティング防止 & 実行する/終了ビジュアルフォールバック
  • 斜体補正付き残りターンリング OCR + 連続 2 フレーム復旧
  • バトル手札アニメーション安定待機 & 選択中スタック再試行
        │
        ▼
LocalHybridDecisionAgent      ← ルールエンジン + ローカル ML
  ├── ScheduleAgent            （レッスン / 休憩選択）
  ├── CardRewardAgent          （カード選択・交換保護・廃棄ルール）
  ├── ShopAgent                （強化 / 購入 / リフレッシュ + 訪問カウント）
  └── LiveBattlePlanner        ← PPO価値ネットワーク + SO-ISMCTS + ステップ自己修復
            │
            └── HeadlessBattleSimulator  （高速ローカルロールアウト & Pアイテム発動）
```

### 主要モジュール

| パス | 説明 |
|---|---|
| `demo/run_hif_local.py` | メインエントリ（`--controller-mode mumu_ipc\|adb`、デフォルト `mumu_ipc`）；`on_step_callback` / `on_frame_callback` フック対応 |
| `demo/maa_bridge/mumu_ipc_controller.py` | `MuMuIpcController`（`external_renderer_ipc.dll` 経由のゼロ ADB タッチ & ~11 ms 共有メモリ画面取得、インスタンス自動検出） |
| `demo/maa_bridge/click_zones.py` | 実機 `720×1600` 校正セーフクリック領域 & 切断 2 次元正規分布ランダムサンプリング（形状内縮 + 連続ダブルタップ） |
| `demo/agent/local_agent.py` | `LocalHybridDecisionAgent` オーケストレーター；P-idol ステータス フォールバック；ショップ訪問ステートマシン；強制チェンジ保護 |
| `demo/maa_bridge/runner.py` | ステップループ；セーフ領域ランダムクリック；手札アニメーション待機；5 枚扇形タップ補正 & `選択中` スタック再試行；ショップ P ポイント自己修復 |
| `demo/vision/live_adb_recognizer.py` | `LiveScreenRecognizer`；実機校正ヒットボックス；P ポイント サンドイッチ OCR & スパイク防止；カスタマイズメニュー解析；ターンリング OCR |
| `demo/sim/live_battle_planner.py` | `LiveBattlePlanner`；ショップ後非同期 PPO 事前学習；1 戦→2 戦ドリンク `#25` 温存；フィニッシャー制御；ステップ自己修復 |
| `demo/sim/battle_simulator.py` | `HeadlessBattleSimulator`；手札 5 枚上限強制；ゼロ化フィニッシャー & 2 倍消費禁止規則；センス P アイテム（`#27092 届けたい想い` 等） |
| `demo/sim/ismcts.py` | SO-ISMCTS；アンチ SKIP 枝刈り；トラブルカード除外フォールバック；ゼロ化フィニッシャー枝刈り |
| `demo/sim/rl_env.py` | `GakumasActionCodec`；合法アクションマスク & 劣位アクション枝刈り |
| `demo/core/idol_guides.py` | P-idol デフォルトステータス参照 & ステータス軸順序 |
| `demo/core/hif_catalog.py` | `ProducePreferences`、HIF メモリアビリティテンプレート、プラン メタデータ |
| `demo/core/tracker.py` | 局内状態トラッカー（デッキ・手札・P アイテム・プロデュースステップ） |
| `demo/web/hif_session.py` | Web ワークベンチ バックエンド（SSE・設定・MuMu IPC / ADB 切替・`configs/` 設定保存・ライブ画面プレビュー） |
| `demo/web/static/hif_workbench.js` | 3 職業コンフィギュレーター + 多次元カード優先度フィルタエディタ + PPO / SO-ISMCTS エンジン切替 |
| `rust_sim/` | `gakumas_sim_rs` ネイティブ Rust 拡張（PyO3 + Rayon）：Maskable PPO 学習高速化（約 16–20 倍）& `RustISMCTSSearcher` SO-ISMCTS 探索高速化（約 28–36 倍、センス・ロジック完全対応） |
| `desktop_app/` & `demo/desktop_main.py` | Windows ネイティブデスクトップアプリ（`AutoGakumas.exe`、Edge WebView2・システムトレイ・単一インスタンス・Win32 Job Object による子プロセス完全終了） |
| `demo/env_bootstrap.py` & `scripts/setup_env.ps1` | ワンクリック自動環境構築・診断修復（`setup_env.bat` 同梱）、PyPI ミラーフォールバック、wheel 自動導入、`logs/`・`configs/` ディレクトリ管理 |
| `gakumas_library.db` | SQLite データベース（926 枚カード・28 種ドリンク） |

---

## H.I.F Workbench Web UI

CLI を使わずにプロデュースを設定・起動できるローカル Web インターフェース。

**起動：**
```bash
python -m demo.web.server --host 127.0.0.1 --port 8765 --open
```

**機能：**

- **入力・画面取得モード切替** — WebUI から **MuMu ネイティブホスト IPC**（デフォルト・ゼロ ADB・約 11 ms 取得・ローカルインスタンス検出・擬人化ランダムクリック切替）と **ADB** を手動切替可能
- **PPO / SO-ISMCTS バックエンド選択** — `auto`（Rust 優先＋自動フォールバック）/ `rust` / `python` を UI から切替可能、加速状態と探索レイテンシをリアルタイム表示
- **3 職業セレクター**（Sense / Logic / Anomaly）P-Idol カタログ & ステータスプレビュー付き
- **ローディングモード：**
  - `auto` — 選択中のコントローラー（MuMu IPC / ADB）でデッキ / P アイテムを自動検出
  - `manual` — スキャンをスキップ；手入力デッキ + P アイテムリストを直接注入
  - `hybrid` — スキャン + 手動指定 HIF メモリフックを開幕時にマージ
- **手動カード / P アイテムエディタ** — 全 DB からカードを 1 枚ずつデッキ構築
- **HIF メモリエディタ** — 4 スロットメモリカード・パッシブボーナス・Wiki プリセットグループ
- **プロデュース設定パネル** — 多次元フィルタ（タイプ / レア度 / 強化済み / 効果キーワード / 割当ステータス）；優先 / 避ける / キープカードリスト；禁止ドリンク ID
- **ライブ画面プレビュー** — MuMu IPC（または ADB）経由のリアルタイム画面ミラー
- **`configs/` 設定ライブラリ保存 & JSON インポート/エクスポート** — ワンクリックで `configs/` サブフォルダへ保存してドロップダウンから即再読込可能（デスクトップ版のファイルダイアログも `configs/` を既定表示）
- **環境診断 & ワンクリック自動修復** — 「システム設定」画面から Python・依存パッケージ・Rust 拡張・`logs/`・`configs/` パスを確認し修復可能
- **SSE 進行ストリーム** — ブラウザ内リアルタイムログ

---

## 特別ルール

### ドリンク #19 — 初星スペシャル青汁（禁止）
選択・購入・使用を一切しない。受け取った場合は `捨てる` で自動廃棄。

### ドリンク #25 — 特製ハツボシエキス（厳格制御 & 第2ラウンド温存）
以下の**3 条件すべて**が揃った場合のみ使用：
1. 手札に非 Legend の Active カード（リソースゼロ化フィニッシャーを除く）がある。
2. ドリンク効果後にその Active カードを即座にプレイできる。
3. 同ターン内にその Active カードをプレイすることを確約。

**第 1 戦 → 第 2 戦自動温存**：第 1 戦（H.I.F 本戦 W7 / 中間試験）開始時に `#25` を **2 本以上**所持している場合、事前学習・シミュレーター・実戦ガード全体で **1 本を自動的に第 2 戦（W9 / 最終試験）へ温存**し、両ラウンドのスコアを均等化します（1 本のみ所持時は温存せず使用可能）。

### 検知対策入力 — MuMu ネイティブホスト IPC & 擬人化ランダムクリック
- **ゼロ ADB ホスト IPC（`mumu_ipc`・デフォルト）**：MuMu の `external_renderer_ipc.dll` へ直結し、タッチ注入と約 11 ms の共有メモリ画面取得を実施。エミュレーターの ADB デバッグを無効化したまま動作します。
- **実機校正セーフクリック領域（`click_zones.py`）**：各種ピルボタン、円形ドリンク/休むアイコン、`SKIP`、ショップ `× 終了`、3〜5 枚扇形手札すべてを `720×1600` 実機基準で校正し、切断 2 次元正規分布で内縮領域内をランダムタップ（カード持ち上げ連動ダブルタップ & 押下時間ランダム化）。

### ショップ — P ポイント完全消費 & カスタマイズ画面安定化
最終訪問時（`W8 インターバル`）はドリンク枠を優先補充した後、カスタマイズ/強化とリフレッシュで P ポイントを完全消費します。カスタマイズ選択後のショップ誤判定防止、オレンジ `実行する` / 下部 `× 終了` のビジュアルフォールバック、および P ポイント OCR スパイク防止と連続自己修復を搭載。

### カード交換 — M カードリフレッシュ & カスタマイズ保護
- 前半のカード交換で除外不可の M カードが出た場合、リフレッシュで引き直す。
- 強制 H.I.F `チェンジ` 画面ではカスタマイズ済みカード（`カスタマイズ済`）を保護し、キャンセル無限ループを避けて即座に未カスタマイズ枠へ切り替える。

### バトル — フィニッシャーコンボ & リソースゼロ化フィニッシャー規則
- **スケール型コンボ（`#162/#163 → #813/#814`）**：追跡中の `goodConditionTurns ≥ 13` の場合のみ許可（または残り 2 ターン以内で OCR が遮蔽され #814 が視覚的にプレイ可能な場合も許可）。
- **リソースゼロ化フィニッシャー（`#618/#619 世界一の勇気`、`#152/#153 届いて`）**：最終ターン（`turns_remaining == 1`）まで厳格に温存し、2 回目発動がゼロ化後に空振りしないよう 2 倍状態（`#162/#163` / `#25`）を消費させない。サーチも最終ターンで手札不在時のみ実施。
- **行動消費なし眠気生成 → デッキ/捨て札眠気除外コンボ優先順序（`#711/#713 → #297[mem:exile]/#585` 等）**：山札・捨て札に `#23 眠気` が 0 枚で、手札に行動消費なしの眠気生成カードと山札/捨て札眠気除外カードが揃っている場合、除外カードを後回しにして眠気生成カードで無汚染ドロー＆バフ獲得を行い、直後に生成された眠気を除外して実質無料で 1 行動分を獲得（山札/捨て札に既に眠気がある場合は従来どおり除外を優先；2 段階リソース推演と枯渇ガードを備え Python/Rust SO-ISMCTS で 1:1 同期）。

### バトル — プレイ信頼性 & シミュレーター自己修復
- **手札アニメーション安定待機**：カード読み取り前に手札エリアの平均ピクセル差が 6.0 未満になるまで待機（最大 3 回 × 0.85 秒）。
- **5 枚扇形タップ補正 & 再試行**：外周カードのタップ位置を内側（画面幅 `13.5%–86.5%`）に補正し、持ち上げ後の座標で確定。`選択中` のまま未発動の場合は自動再タップし、未確認プレイを誤消費扱いしない。
- **ステップフィードバック自己修復**：`limit=1` カードが端末上で不発のまま手札に残った場合、シミュレーターの幻影状態（`double_card_effect_cards`、`cards_used`、早まったターン進行）を巻き戻し、手札変化から実ターン数へ整合。

### ホーム自動復帰 & 無料 AP ドリンク回復
- **ロビー画面からの自動ホーム復帰**：プロデュース開始前にミッション（`ミッション`）等のサブ画面にいる場合、左下の `🏠`（`ホームへ戻る`）を自動タップしてホームへ戻ります（プロデュース中の演出画面では誤作動防止ガードが動作）。
- **無料 AP ドリンク限定回復**：`AP回復` モーダル表示時は無料の `APドリンク`（`+` → `回復する` → `閉じる`）のみを自動使用し、**ジュエル（`ジュエル`）は一切消費しません**。

---

## 環境要件と自動環境構築

- **OS**：Windows 10 / 11（64 bit）
- **Python**：**CPython 3.12+**（推奨・下記ワンクリックスクリプトで自動導入可能）
- **OCR**：Windows 標準の **WinRT 日本語 OCR（`ja`）**（`tesseract` 不要）。未導入の場合は管理者 PowerShell で以下を実行：
  ```powershell
  Add-WindowsCapability -Online -Name "Language.OCR~~~ja-JP~0.0.1.0"
  ```
- **デスクトップ実行環境**：Microsoft Edge WebView2 Runtime（Windows 10/11 は通常プリインストール済み；未導入時は自動セットアップ）
- **MuMu Player 12 / MuMu 5 (NX)**（**エミュレーター推奨設定：解像度 `720×1600`、`DPI 320`、縦画面**）
  - **MuMu ネイティブホスト IPC（デフォルト）**：ゼロ ADB、`external_renderer_ipc.dll` を自動検出（ADB デバッグ無効可）
  - **ADB（オプション）**：例 `127.0.0.1:16384`（`adb` は `--controller-mode adb` 使用時のみ必要）
- **任意（ソースビルド時）**：Rust 1.80+ & MSVC Build Tools（`wheels/` にビルド済み `.whl` がある場合は自動インストール）
- エミュレーター内に Gakumas インストール済み + 読み取り専用 `gakumas_library.db`（リポジトリ同梱）

> **エミュレーター推奨ディスプレイ設定（`720×1600` / `DPI 320`）**
> 画像認識 ROI（ショップグリッド・カード/ドリンクアイコン・選択枠・HUD P ポイント・扇形手札タップ座標）は **縦画面 `720×1600`・`DPI 320`** を基準に調整されています。OCR 精度とタップ安定性のため、この設定を推奨します。

### ワンクリック自動環境構築（推奨）

リポジトリ直下の **`setup_env.bat`** をダブルクリックするか、PowerShell で実行してください：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1

# 環境チェックのみ / Python から直接チェック・修復：
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_env.ps1 -CheckOnly
python -m demo.env_bootstrap --setup
```

以下を自動実行します（ログは `logs/env_setup.log` へ保存）：
1. `logs/`・`configs/` サブフォルダを自動作成；
2. Python 3.12+ を検出（未導入なら `winget` または python.org 公式インストーラーでユーザー導入）；
3. 依存パッケージまたは Rust 加速モジュールが未導入の場合（`uv` 等の PEP 668 `EXTERNALLY-MANAGED` 環境を含む）、分離された `.venv` を自動作成；
4. `demo/requirements.txt` の不足パッケージを導入（PyPI ミラー自動フォールバック対応）；
5. `wheels/gakumas_sim_rs-*.whl` を自動導入（未配置かつ `cargo` 環境がある場合は `maturin` で自動ビルド）；
6. WebView2 Runtime と WinRT 日本語 OCR (`ja`) を確認。

---

## 使用方法

### 方法 1：Windows インストーラー / デスクトップアプリ（`AutoGakumas-Setup-0.1.4-x64.exe` / `AutoGakumas.exe`・推奨）

**インストール（GUI ウィザード / サイレント実行）**：
- **`dist\AutoGakumas-Setup-0.1.4-x64.exe`** をダブルクリックしてインストーラーを起動します（既定でユーザー領域 `%LOCALAPPDATA%\Programs\AutoGakumas` に管理者権限不要で導入し、デスクトップ／スタートメニューショートカット作成および Windows「アプリと機能」への登録を自動実施）。
- `Uninstall.exe` または「アプリと機能」からのアンインストール時は**既定で `configs/` と `logs/` を保持**します（完全削除したい場合は `--purge-user-data` または GUI のチェックボックスを選択）。
- サイレント実行オプションにも対応：
  ```powershell
  .\dist\AutoGakumas-Setup-0.1.4-x64.exe --silent --dir "D:\AutoGakumas" | Out-Null
  "D:\AutoGakumas\Uninstall.exe" --uninstall --silent | Out-Null
  ```

**ソースから Windows インストーラー／アプリをビルドする場合**：

```powershell
# ワンコマンドで Rust wheel + AutoGakumas.exe + 単体インストーラーを生成 -> dist\AutoGakumas-Setup-0.1.4-x64.exe
# （ルート直下の build_installer.bat をダブルクリックでも可）
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_installer.ps1

# Rust 拡張 wheel + Windows ネイティブアプリ AutoGakumas.exe のみビルド
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_portable.ps1

# 任意：ポータブル配布フォルダ生成 -> dist\AutoGakumas-win64\
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_portable.ps1 -SkipWheel -BundlePortable
```

**`AutoGakumas.exe`** をダブルクリックして起動します：
- **コンソール窓なしのネイティブ UI**：Edge WebView2・システムトレイ・単一インスタンス制御・Win32 Job Object により終了時の孤立プロセスを完全に防止します。
- **初回起動時の自動環境構築**：Python や依存パッケージが不足している場合、スプラッシュ画面に進捗を表示しながら自動構築します（`AutoGakumas.exe --setup-env` / `--smoke-test` も利用可能）。
- **ツールバー & トレイメニュー**：JSON インポート/エクスポート、**設定フォルダ（`configs/`）を開く**、**ログフォルダ（`logs/`）を開く**、デバッグスクリーンショットを開く、実行停止にワンクリックでアクセスできます。

### 方法 2：H.I.F Workbench Web UI（ブラウザ）

```bash
python -m demo.web.server --host 127.0.0.1 --port 8765 --open
# http://127.0.0.1:8765 が自動で開きます → H.I.F 培育台
```

### 方法 3：CLI（ヘッドレス）

```bash
# デフォルト：MuMu ネイティブホスト IPC + Rust 優先 PPO/SO-ISMCTS（ログは logs/、設定は configs/ へ保存）
python -m demo.run_hif_local \
    --controller-mode mumu_ipc \
    --mumu-index 0 \
    --plan logic \
    --scenario hif_honsen \
    --loadout-mode hybrid \
    --ppo-backend auto \
    --ismcts-backend auto \
    --initial-library configs/hif_config_logic_163.json

# フォールバック：ADB モード
python -m demo.run_hif_local \
    --controller-mode adb \
    --adb 127.0.0.1:16384 \
    --plan sense \
    --ppo-backend auto \
    --ismcts-backend auto
```

### ディレクトリ構成（ログと設定ファイルの分離）

| フォルダ | 保存内容 | パス上書き方法 |
|---|---|---|
| `logs/` | バックエンドログ `backend.log`、環境構築ログ `env_setup.log`、実行ログ `hif_run_*.log`、ステップ CSV `hif_run_*.csv` | `--log-dir <パス>` または環境変数 `AUTOGAKUMAS_LOGS_DIR` |
| `configs/` | 設定 JSON `hif_config_*.json`、スキャン済みデッキ `produce_library_*.json`、自動保存設定 `hif_autosave.json` / `app_settings.json`、ウィンドウ状態 `window.json` | `--configs-dir <パス>` または環境変数 `AUTOGAKUMAS_CONFIGS_DIR` |

---

## テスト

```bash
python -m pytest demo/tests/ -q
```

---

## 実測結果

| 実行 | モード | ラウンド数 | 第1ラウンド スコア | 第2ラウンド / 総合結果 |
|------|--------|-----------|-------------------|----------------------|
| live7 | ADB | 2/2 ✅ | — | +1,594,997 |
| ipc_d25res（ロジック #31） | MuMu IPC（ゼロ ADB） | 2/2 ✅ | 1,523,392 | ~1,700,000+（終結前 1,244,330） |
| ipc_ismcts_rs（ロジック #163） | MuMu IPC + Rust PPO / SO-ISMCTS | 2/2 ✅ | W7 `bestVal=698,420` | 終了後 H.I.F 総合スコア **3,408,264**（58/58 手 Rust 探索平均 **11.12 ms**） |

---

## データソース

カード・ドリンクデータは [gakumas-tools/gakumas-tools](https://github.com/gakumas-tools/gakumas-tools)（commit `a82c3a3`、2026-11-15）から抽出。

---

## ライセンス

個人研究・個人利用のみ。ゲームアセットの著作権は © Bandai Namco Entertainment に帰属します。
