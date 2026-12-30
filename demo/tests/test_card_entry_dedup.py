"""Regression tests for card-entry duplicate guards across auto scroll-scan and WebUI manual entry.

Rules verified:
1. 重複不可 (`is_unique`) cards are strictly unique globally by `base_id` (max 1 copy):
   - Auto-scanner (`HifLoadoutScanner`) never emits 2 copies across frames or within a frame,
     and upgrades base -> '+' in place while merging memory hooks & customizations.
   - WebUI backend (`HifWorkbenchSession.update_loadout` & `import_library`) and `/api/library/cards`
     expose `is_unique` / `base_id`, drop duplicate unique IDs, and replace base <-> '+' in place.
   - WebUI frontend (`hif_workbench.js`) disables `+1` on unique cards, disables re-adding exact
     duplicates in the picker, swaps base <-> '+' variants in place, and guards rapid double-clicks.
2. Non-unique cards during auto scroll-scan:
   - Cross-frame consecutive duplicates (including scroll `+520` drift, base -> '+' misread, and
     dropped bottom card) are blocked and merged into 1 entry.
   - Genuinely adjacent duplicates ARE allowed ONLY when 2+ distinct copies (`Δy >= 75px`) are
     captured simultaneously inside the SAME single frame.
   - Non-adjacent genuine copies (e.g. `[A, B, A]`) are preserved.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from demo.core.db import GakumasDB
from demo.vision.loadout_scanner import HifLoadoutScanner
from demo.web.server import create_web_server


def _make_viewport_frame(
    icon_rel_ys: Sequence[int],
    *,
    seed: int,
    h: int = 1600,
    w: int = 720,
    icon_h: int = 100,
) -> np.ndarray:
    """Synthesize a 720x1600 detail-modal frame with distinct textured icon spans at viewport-relative ys."""
    rng = np.random.default_rng(seed)
    frame = np.full((h, w, 3), 255, dtype=np.uint8)
    y_top = int(h * 0.254)
    for ry in icon_rel_ys:
        ay = y_top + int(ry)
        frame[ay : ay + icon_h, 55:170] = rng.integers(25, 135, size=(icon_h, 115, 3), dtype=np.uint8)
        frame[ay + 10 : ay + icon_h - 10, 200:600] = rng.integers(180, 240, size=(icon_h - 20, 400, 3), dtype=np.uint8)
    return frame


def _install_page_ocr(
    scanner: HifLoadoutScanner,
    page_specs: List[Tuple[np.ndarray, List[Dict[str, Any]]]],
) -> None:
    """Patch scanner JA/EN OCR to serve deterministic lines per frame viewport."""
    y_top, y_bot = int(1600 * 0.254), int(1600 * 0.858)
    vp_list = [(fr[y_top:y_bot, :].copy(), lines) for fr, lines in page_specs]

    def _fake_ja(arr: np.ndarray, *a, **kw):
        ah = arr.shape[0]
        if 220 <= ah <= 300:
            return {
                "text": "SSR ガラクタロード 秦谷 美鈴",
                "lines": [
                    {"text": "SSR ガラクタロード", "bbox": [180, 20, 460, 50]},
                    {"text": "秦谷 美鈴", "bbox": [180, 55, 360, 85]},
                ],
            }
        if ah >= 900:
            for vp_ref, lns in vp_list:
                if arr.shape == vp_ref.shape and np.array_equal(arr, vp_ref):
                    return {"text": " ".join(x["text"] for x in lns), "lines": lns}
        return {"text": "", "lines": []}

    scanner.ocr = SimpleNamespace(recognize_array=_fake_ja)
    scanner.reco.en_ocr = SimpleNamespace(recognize_array=lambda *_a, **_kw: {"text": "2200", "lines": []})


def test_scanner_unique_card_base_to_plus_upgrade_and_hook_merge_under_scroll_drift():
    """#304 輝くキミへ (clipped, no '+') on frame 0 followed by #305 輝くキミへ+ (with memory hook) on frame 1
    with uncorrelated scroll (+520 fallback) must produce ONLY ONE #305 with hooks preserved."""
    with GakumasDB("gakumas_library.db") as db:
        scanner = HifLoadoutScanner(db=db)
        try:
            fr0 = _make_viewport_frame([180, 430], seed=101)
            fr1 = _make_viewport_frame([140, 390], seed=202)  # completely different texture -> corr < 0.50 (+520 fallback!)
            fr2 = _make_viewport_frame([140, 390], seed=303)

            _install_page_ocr(
                scanner,
                [
                    (
                        fr0,
                        [
                            {"text": "スキルカード", "bbox": [24, 120, 160, 145]},
                            {"text": "私がスター+", "bbox": [200, 185, 420, 215]},
                            {"text": "好印象消費1 / ターン追加+1", "bbox": [200, 225, 520, 255]},
                            {"text": "輝くキミへ", "bbox": [200, 435, 420, 465]},
                            {"text": "好印象+4", "bbox": [200, 475, 420, 505]},
                        ],
                    ),
                    (
                        fr1,
                        [
                            {"text": "輝くキミへ+", "bbox": [200, 145, 440, 175]},
                            {"text": "レッスン開始時手札に入る / 好印象+5", "bbox": [200, 185, 580, 215]},
                            {"text": "私がスター+", "bbox": [200, 395, 440, 425]},
                            {"text": "好印象消費1 / ターン追加+1", "bbox": [200, 435, 520, 465]},
                        ],
                    ),
                    (
                        fr2,
                        [
                            {"text": "輝くキミへ+", "bbox": [200, 145, 440, 175]},
                            {"text": "トラブルカードを除外", "bbox": [200, 185, 520, 215]},
                            {"text": "せのびの魔法+", "bbox": [200, 395, 440, 425]},
                        ],
                    ),
                ],
            )

            res = scanner.parse_detail_frames([fr0, fr1, fr2], plan="logic")
            assert res.deck_card_ids == [171, 305, 772], f"Unexpected deck: {res.deck_card_ids}"
            assert res.card_memory_hooks[305]["force_initial_hand"] is True
            assert res.card_memory_hooks[305]["exiles_trouble_on_play"] is True
            assert 304 not in res.card_memory_hooks
        finally:
            scanner.close()


def test_scanner_blocks_cross_frame_consecutive_non_unique_duplicates_and_allows_same_frame_pairs():
    """Verify non-unique card (#135 イメトレ+ / #134 イメトレ) duplicate gating:
    1) Cross-frame consecutive #134 -> #135+ under broken scroll correlation (+520 fallback) merges to 1x #135+.
    2) Cross-frame consecutive #135 -> #135 when NEVER seen twice in the same frame merges to 1x #135+.
    3) Genuinely adjacent pair captured TOGETHER in one frame (`sy1=130` & `sy1=360`) allows 2x #135+,
       and a subsequent frame showing only the trailing #135+ does NOT add a 3rd copy.
    """
    with GakumasDB("gakumas_library.db") as db:
        scanner = HifLoadoutScanner(db=db)
        try:
            # Case A: cross-frame consecutive #134 -> #135+ with broken scroll delta -> MUST stay 1 copy!
            fr_a0 = _make_viewport_frame([180, 430], seed=11)
            fr_a1 = _make_viewport_frame([150, 400], seed=22)  # uncorrelated -> triggers +520 fallback
            fr_a2 = _make_viewport_frame([420, 660], seed=33)  # even downward bounce -> consecutive guard still blocks!
            _install_page_ocr(
                scanner,
                [
                    (
                        fr_a0,
                        [
                            {"text": "スキルカード", "bbox": [24, 120, 160, 145]},
                            {"text": "ワクワクが止まらない+", "bbox": [200, 185, 480, 215]},
                            {"text": "イメトレ", "bbox": [200, 435, 380, 465]},
                        ],
                    ),
                    (
                        fr_a1,
                        [
                            {"text": "イメトレ+", "bbox": [200, 155, 400, 185]},
                            {"text": "手書きのメッセージ+", "bbox": [200, 405, 480, 435]},
                        ],
                    ),
                    (
                        fr_a2,
                        [
                            {"text": "手書きのメッセージ+", "bbox": [200, 425, 480, 455]},
                            {"text": "届いて！+", "bbox": [200, 665, 420, 695]},
                        ],
                    ),
                ],
            )
            res_a = scanner.parse_detail_frames([fr_a0, fr_a1, fr_a2], plan="logic")
            assert res_a.deck_card_ids == [129, 135, 177, 153], f"Case A unexpected: {res_a.deck_card_ids}"

            # Case B: TWO genuinely adjacent #135 イメトレ+ captured TOGETHER in one single frame -> ALLOWED (2 copies),
            # then trailing single #135 on next frame does NOT add a 3rd copy!
            fr_b0 = _make_viewport_frame([180, 430], seed=41)
            fr_b1 = _make_viewport_frame([130, 360, 590], seed=52)  # TWO #135 stacked 230px apart in ONE frame!
            fr_b2 = _make_viewport_frame([120, 350], seed=63)       # Only 1 #135 still visible at top
            _install_page_ocr(
                scanner,
                [
                    (
                        fr_b0,
                        [
                            {"text": "スキルカード", "bbox": [24, 120, 160, 145]},
                            {"text": "ワクワクが止まらない+", "bbox": [200, 185, 480, 215]},
                            {"text": "イメトレ+", "bbox": [200, 435, 400, 465]},
                        ],
                    ),
                    (
                        fr_b1,
                        [
                            {"text": "イメトレ+", "bbox": [200, 135, 400, 165]},
                            {"text": "イメトレ+", "bbox": [200, 365, 400, 395]},
                            {"text": "手書きのメッセージ+", "bbox": [200, 595, 480, 625]},
                        ],
                    ),
                    (
                        fr_b2,
                        [
                            {"text": "イメトレ+", "bbox": [200, 125, 400, 155]},
                            {"text": "手書きのメッセージ+", "bbox": [200, 355, 480, 385]},
                        ],
                    ),
                ],
            )
            res_b = scanner.parse_detail_frames([fr_b0, fr_b1, fr_b2], plan="logic")
            assert res_b.deck_card_ids == [129, 135, 135, 177], f"Case B unexpected: {res_b.deck_card_ids}"
        finally:
            scanner.close()


def test_scanner_preserves_non_adjacent_non_unique_copies_and_handles_dropped_bottom_card():
    """Verify:
    1) Non-adjacent non-unique copies (`[135, 177, 135, 153]`) on clean scroll are BOTH preserved.
    2) When scroll correlation fails (`corr < 0.50`) AND a clipped bottom card was dropped on frame 1,
       frame 1's leading card matching frame 0's penultimate card is linked instead of duplicated.
    """
    with GakumasDB("gakumas_library.db") as db:
        scanner = HifLoadoutScanner(db=db)
        try:
            # 1. Clean high-corr textured document with [135, 177, 135, 153]
            rng = np.random.default_rng(77)
            doc = np.full((2200, 720, 3), 255, dtype=np.uint8)
            for by in (580, 820, 1060, 1300):
                doc[by : by + 100, 55:170] = rng.integers(30, 135, size=(100, 115, 3), dtype=np.uint8)
                doc[by + 10 : by + 90, 200:600] = rng.integers(180, 238, size=(80, 400, 3), dtype=np.uint8)
            f0 = doc[:1600].copy()         # vp offset 406 -> rel y: 174, 414, 654
            f1 = doc[420:2020].copy()      # vp offset 826 -> rel y: 234 (1060), 474 (1300)
            _install_page_ocr(
                scanner,
                [
                    (
                        f0,
                        [
                            {"text": "スキルカード", "bbox": [24, 110, 160, 135]},
                            {"text": "イメトレ+", "bbox": [200, 178, 400, 208]},
                            {"text": "手書きのメッセージ+", "bbox": [200, 418, 480, 448]},
                            {"text": "イメトレ+", "bbox": [200, 658, 400, 688]},
                        ],
                    ),
                    (
                        f1,
                        [
                            {"text": "イメトレ+", "bbox": [200, 238, 400, 268]},
                            {"text": "届いて！+", "bbox": [200, 478, 420, 508]},
                        ],
                    ),
                ],
            )
            res_nonadj = scanner.parse_detail_frames([f0, f1], plan="logic")
            assert res_nonadj.deck_card_ids == [135, 177, 135, 153], f"Unexpected: {res_nonadj.deck_card_ids}"

            # 2. Broken scroll corr + dropped bottom card #177 -> leading #135 on frame 1 must NOT duplicate!
            g0 = _make_viewport_frame([170, 400, 630], seed=81)
            g1 = _make_viewport_frame([150, 410], seed=92)
            _install_page_ocr(
                scanner,
                [
                    (
                        g0,
                        [
                            {"text": "スキルカード", "bbox": [24, 110, 160, 135]},
                            {"text": "ワクワクが止まらない+", "bbox": [200, 175, 480, 205]},
                            {"text": "イメトレ+", "bbox": [200, 405, 400, 435]},
                            {"text": "手書きのメッセージ+", "bbox": [200, 635, 480, 665]},
                        ],
                    ),
                    (
                        g1,
                        [
                            {"text": "イメトレ+", "bbox": [200, 155, 400, 185]},
                            {"text": "届いて！+", "bbox": [200, 415, 420, 445]},
                        ],
                    ),
                ],
            )
            res_drop = scanner.parse_detail_frames([g0, g1], plan="logic")
            assert res_drop.deck_card_ids == [129, 135, 177, 153], f"Unexpected: {res_drop.deck_card_ids}"
        finally:
            scanner.close()


def test_scanner_intact_144px_icon_top_clipped_955_and_tight_crop_preserve():
    """Live scan regressions from #174 H.I.F loadout scan:
    1) Standard 144px tall card icons on 720x1600 must NOT be split in half by _find_left_icon_spans.
    2) A top-clipped bottom half of #955 伝われ～～～っ！+ (`sy1=0..91`, missing 'やる気+2') on f_idx>0
       must NOT trigger the #171 body-text fallback and emit a phantom #171.
    3) Tight-title 2x crop returning noisier text ('カ足齲隹感の基本') must NOT overwrite a valid
       full-viewport match ('足齲隹感の基本' -> #678 距離感の基本).
    """
    with GakumasDB("gakumas_library.db") as db:
        scanner = HifLoadoutScanner(db=db)
        try:
            # 1. Single 144px icon on 966px viewport stays 1 span; merged 198px pair still splits into 2
            vp = np.full((966, 720, 3), 255, dtype=np.uint8)
            vp[279:423, int(720 * 0.08) : int(720 * 0.22)] = 90
            assert len(scanner._find_left_icon_spans(vp, 720)) == 1

            # 2 & 3. Top-clipped #955 sliver on frame 1 + garbled tight crop on #678
            fr0 = _make_viewport_frame([280, 584], seed=301, icon_h=144)
            fr1 = _make_viewport_frame([0, 253, 557], seed=302, icon_h=144)
            # Clip frame 1's top icon to 91px (simulating #955 scrolled half off the top)
            y_top = int(1600 * 0.254)
            fr1[y_top + 91 : y_top + 144, :] = 255

            vp0 = fr0[y_top : int(1600 * 0.858), :].copy()
            vp1 = fr1[y_top : int(1600 * 0.858), :].copy()

            def _fake_ja(arr: np.ndarray, *a, **kw):
                ah = arr.shape[0]
                if 220 <= ah <= 300:
                    return {
                        "text": "SSR ガラクタロード 藤田 ことね",
                        "lines": [
                            {"text": "SSR ガラクタロード", "bbox": [180, 20, 460, 50]},
                            {"text": "藤田 ことね", "bbox": [180, 55, 360, 85]},
                        ],
                    }
                if ah >= 900 and np.array_equal(arr, vp0):
                    return {
                        "text": "",
                        "lines": [
                            {"text": "スキルカード", "bbox": [24, 210, 160, 235]},
                            {"text": "伝われ~~~っ!+", "bbox": [200, 281, 440, 310]},
                            {"text": "やる気+2 / ターン追加+1 / スキルカード使用数追加+1", "bbox": [200, 325, 560, 355]},
                            {"text": "足齲隹感の基本", "bbox": [200, 586, 370, 615]},
                            {"text": "元気+4 / やる気+2", "bbox": [200, 630, 364, 658]},
                        ],
                    }
                if ah >= 900 and np.array_equal(arr, vp1):
                    return {
                        "text": "",
                        "lines": [
                            {"text": "ターン追加+1", "bbox": [218, 23, 403, 50]},
                            {"text": "スキルカード使用数追加+1", "bbox": [218, 57, 525, 76]},
                            {"text": "スキルカードを引く", "bbox": [218, 87, 416, 106]},
                            {"text": "足齲隹感の基本", "bbox": [200, 255, 370, 285]},
                            {"text": "ひなたぼっこ+", "bbox": [200, 560, 386, 587]},
                        ],
                    }
                # Tight-title 2x crop (~116px high): simulate noisy leading 'カ' that previously broke matching
                if 80 <= ah <= 160:
                    return {"text": "カ足齲隹感の基本", "lines": [{"text": "カ足齲隹感の基本", "bbox": [10, 10, 220, 40]}]}
                return {"text": "", "lines": []}

            scanner.ocr = SimpleNamespace(recognize_array=_fake_ja)
            scanner.reco.en_ocr = SimpleNamespace(recognize_array=lambda *_a, **_kw: {"text": "2248", "lines": []})
            res = scanner.parse_detail_frames([fr0, fr1], plan="logic")
            assert res.deck_card_ids == [955, 678, 133], f"Unexpected deck: {res.deck_card_ids}"
            assert 171 not in res.deck_card_ids
        finally:
            scanner.close()


def _http_json(url: str, payload: Dict[str, Any] | None = None) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_webui_manual_loadout_unique_limits_import_dedup_and_js_guards(tmp_path: Path):
    """Verify WebUI manual card entry enforces 重複不可 uniqueness on API + import + frontend JS."""
    httpd, manager = create_web_server(
        host="127.0.0.1",
        port=0,
        auto_preview=False,
        logs_dir=tmp_path / "logs",
        configs_dir=tmp_path / "configs",
        persist_runtime_settings=False,
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        # 1. /api/library/cards exposes boolean is_unique + integer base_id
        st_lib, lib_res = _http_json(f"{base_url}/api/library/cards?plan=logic&limit=1000")
        assert st_lib == 200
        by_id = {int(c["id"]): c for c in lib_res["items"]}
        assert by_id[171]["is_unique"] is True and by_id[171]["base_id"] == 170
        assert by_id[170]["is_unique"] is True and by_id[170]["base_id"] == 170
        assert by_id[135]["is_unique"] is False

        # 2. POST /api/hif/loadout rejects duplicate 重複不可 IDs while keeping multiple non-unique copies
        st1, res1 = _http_json(f"{base_url}/api/hif/loadout", {"deck_ids": [171, 171, 135, 135]})
        assert st1 == 200
        assert res1["dedup_unique_removed"] == 1
        assert res1["state"]["deck_ids"] == [171, 135, 135]
        dc_map = {c["card_id"]: c for c in res1["state"]["deck_cards"]}
        assert dc_map[171]["is_unique"] is True
        assert dc_map[135]["is_unique"] is False

        # 3. Switching base <-> '+' of a 重複不可 card replaces in place instead of adding a 2nd copy
        st2, res2 = _http_json(f"{base_url}/api/hif/loadout", {"deck_ids": [171, 135, 170]})
        assert st2 == 200
        assert res2["dedup_unique_removed"] == 1
        assert res2["state"]["deck_ids"] == [170, 135]

        st3, res3 = _http_json(f"{base_url}/api/hif/loadout", {"deck_ids": [170, 135, 171]})
        assert st3 == 200
        assert res3["dedup_unique_removed"] == 1
        assert res3["state"]["deck_ids"] == [171, 135]

        # 4. Importing a JSON library with duplicate 重複不可 cards prefers upgraded '+' and preserves non-unique copies
        st4, res4 = _http_json(
            f"{base_url}/api/hif/import-library",
            {"data": {"plan": "logic", "deck_ids": [304, 305, 171, 171, 23, 23]}},
        )
        assert st4 == 200
        assert res4["state"]["deck_ids"] == [305, 171, 23, 23]

        # 5. Frontend hif_workbench.js includes unique-card button locking, variant swap, and click debounce
        js_src = (Path(__file__).resolve().parents[1] / "web" / "static" / "hif_workbench.js").read_text(encoding="utf-8")
        assert "function isUniqueCard(" in js_src
        assert "async function addCardToDeck(" in js_src
        assert "✓ 已录入" in js_src
        assert "⇄ 替换强化+" in js_src
        assert "deckMutating" in js_src
        assert "lastDeckAddClick" in js_src
    finally:
        manager.stop_all()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
        manager.close()


def test_stitched_long_image_official_mode_boxes_ghost_erasure_and_adjacent_copies():
    """Verify the official stitched long-screenshot scanner mode:
    1) Stitches multi-scroll viewports cleanly, skips stagnant bottom duplicate frames, and overwrites
       intermediate bottom-right floating '目' button ghosts with clean pixels from subsequent frames.
    2) Segments every rounded gray-bordered card box (ignoring inner title/body divider lines and
       surviving the floating '目' pill on the very last box).
    3) Accurately extracts P-items, section split, genuine adjacent non-unique copies (#135, #135),
       and unique cards (#171) via a single per-box OCR pass.
    """
    with GakumasDB("gakumas_library.db") as db:
        scanner = HifLoadoutScanner(db=db)
        try:
            W, H_DOC = 720, 2600
            y_top, y_bot = int(1600 * 0.254), int(1600 * 0.858)
            h_vp = y_bot - y_top
            rng = np.random.default_rng(123)
            doc = np.full((H_DOC, W, 3), 255, dtype=np.uint8)

            # Box layout in viewport-document coordinates (offset by +y_top in full doc):
            # Box 0 (P-item #536): rel 120..410
            # Gutter 'スキルカード': rel 410..465 (gap=55px)
            # Box 1 (#135): rel 465..755
            # Box 2 (#135 adjacent genuine copy!): rel 775..1065
            # Box 3 (#171 unique): rel 1085..1375
            box_specs = [
                (120, 410, "p_item", "夢中にさせる輝き", "レッスン開始時、次に使用する伝われ"),
                (465, 755, "card", "イメトレ+", "元気+11 / やる気+5"),
                (775, 1065, "card", "イメトレ+", "元気+11 / やる気+5"),
                (1085, 1375, "card", "私がスター+", "好印象消費1 / ターン追加+1"),
            ]
            # Encode each box's unique index into a deterministic RGB signature inside the text column
            # so our fake OCR can identify each box crop directly without brittle global offsets!
            for idx_b, (ry1, ry2, _sec, _title, _body) in enumerate(box_specs):
                ay1, ay2 = y_top + ry1, y_top + ry2
                # Outer rounded gray card border (x=30..688)
                doc[ay1 : ay1 + 3, 38:680] = (198, 198, 198)
                doc[ay2 - 3 : ay2, 38:680] = (198, 198, 198)
                doc[ay1 + 8 : ay2 - 8, 30:33] = (198, 198, 198)
                doc[ay1 + 8 : ay2 - 8, 686:689] = (198, 198, 198)
                # Inner horizontal title/body divider line (must NOT split the box!)
                doc[ay1 + 58 : ay1 + 60, 200:650] = (205, 205, 205)
                # Unique textured left icon + text-column texture for crisp template matching
                doc[ay1 + 16 : ay1 + 158, 52:176] = rng.integers(30, 145, size=(142, 124, 3), dtype=np.uint8)
                doc[ay1 + 72 : ay2 - 24, 210:560] = rng.integers(170, 225, size=(ay2 - ay1 - 96, 350, 3), dtype=np.uint8)
                # Tiny index tag pixel at (ay1+18, 220) inside text_crop
                doc[ay1 + 18 : ay1 + 24, 220:230] = (40 + idx_b * 40, 200, 100)

            # Stamp a distinctive gutter marker in the 'スキルカード' gutter (rel 425..450)
            doc[y_top + 425 : y_top + 450, 40:160] = (10, 10, 210)

            # Capture 4 frames (scrolls 0, 340, 620, and a stagnant duplicate at 620)
            # AND stamp a floating bottom-right '目' pill (white fill + gray ring) onto EVERY frame!
            scroll_ys = [0, 340, 620, 620]
            frames: List[np.ndarray] = []
            for sy in scroll_ys:
                fr = doc[sy : sy + 1600].copy()
                # Floating '目' button in bottom-right of viewport (rel y=810..895, x=605..692)
                fr[y_top + 810 : y_top + 895, 605:692] = (250, 250, 250)
                fr[y_top + 815 : y_top + 890, 620:675] = (120, 120, 120)
                frames.append(fr)

            # Verify stitching directly: 3 unique positions, clean, intermediate floating pill erased!
            stitched, got_h_vp, is_clean = scanner._stitch_detail_viewports(frames)
            assert is_clean is True and stitched is not None and got_h_vp == h_vp
            assert stitched.shape[0] == 620 + h_vp
            # At rel y=820..880 (where frame 0's floating dark-gray pill sat at x=620..675),
            # frame 1 & 2 MUST have overwritten it with clean white background (>240)!
            assert float(stitched[820:880, 625:670].mean()) > 240.0

            boxes = scanner._segment_stitched_card_boxes(stitched, got_h_vp)
            assert len(boxes) == 4, f"Expected 4 card boxes, got {boxes}"

            def _fake_ja(arr: np.ndarray, *a, **kw):
                ah, aw = arr.shape[:2]
                if 220 <= ah <= 300 and aw == W:
                    return {
                        "text": "SSR ガラクタロード 藤田 ことね",
                        "lines": [
                            {"text": "SSR ガラクタロード", "bbox": [180, 20, 460, 50]},
                            {"text": "藤田 ことね", "bbox": [180, 55, 360, 85]},
                        ],
                    }
                # Section gutter upscaled 2x (contains blue marker B=210, R=10)
                if ((arr[:, :, 2] > 190) & (arr[:, :, 0] < 30)).sum() > 200:
                    return {"text": "スキルカード", "lines": [{"text": "スキルカード", "bbox": [10, 10, 180, 40]}]}
                # Per-box text_crop: identify by our deterministic marker pixel at (R=40+idx*40, G=200, B=100)
                g_mask = (np.abs(arr[:, :, 1].astype(int) - 200) <= 5) & (np.abs(arr[:, :, 2].astype(int) - 100) <= 5)
                if g_mask.sum() >= 10:
                    r_val = int(np.median(arr[:, :, 0][g_mask]))
                    idx_b = int(round((r_val - 40) / 40.0))
                    if 0 <= idx_b < len(box_specs):
                        _, _, _, title_s, body_s = box_specs[idx_b]
                        return {
                            "text": f"{title_s} {body_s}",
                            "lines": [
                                {"text": title_s, "bbox": [10, 12, 260, 40]},
                                {"text": body_s, "bbox": [10, 68, 380, 96]},
                            ],
                        }
                return {"text": "", "lines": []}

            scanner.ocr = SimpleNamespace(recognize_array=_fake_ja)
            scanner.reco.en_ocr = SimpleNamespace(recognize_array=lambda *_a, **_kw: {"text": "2200", "lines": []})

            res = scanner.parse_detail_frames(frames, plan="logic")
            assert [p["item_id"] for p in res.p_items] == [536]
            assert res.deck_card_ids == [135, 135, 171], f"Unexpected stitched deck: {res.deck_card_ids}"
            assert res.screenshots_scanned == 4
        finally:
            scanner.close()

