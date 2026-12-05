"""Verification tests for Auto-Return to Home (🏠) from lobby sub-menus and Free AP Recovery Potion (AP回復)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.prompt import PromptBuilder
from demo.maa_bridge.custom_recognition import GakumasSceneRoutingRecognition
from demo.schemas import BoundingBox, LegalAction, ScreenObservation
from demo.vision.live_adb_recognizer import LiveScreenRecognizer


PREFLIGHT_MISSIONS_PNG = Path(
    r"C:\Users\josha\.gemini\antigravity\brain\fe6dd989-6098-4b6e-b340-f9b0dcf8fd5a\scratch\preflight.png"
)


def _options_to_legal_actions(obs: ScreenObservation) -> List[LegalAction]:
    acts: List[LegalAction] = []
    for idx, opt in enumerate(obs.options or ()):
        cid = int(opt.get("choice_id", idx))
        name = str(opt.get("name") or opt.get("title") or f"option_{idx}")
        desc = str(opt.get("title") or opt.get("description") or name)
        bb_raw = opt.get("bbox") or {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}
        bb = bb_raw if isinstance(bb_raw, BoundingBox) else BoundingBox(**bb_raw)
        acts.append(
            LegalAction(
                choice_id=cid,
                action_type="pick_option",
                description=f"选择: {desc}",
                bbox=bb,
                payload={"name": name, "title": str(opt.get("title") or name)},
            )
        )
    return acts


def _make_blank_720x1600() -> np.ndarray:
    """Return a neutral dark-gray synthetic 720x1600 BGR frame."""
    return np.full((1600, 720, 3), 240, dtype=np.uint8)


def _draw_orange_confirm_button(frame: np.ndarray, x1: int = 380, y1: int = 1040, x2: int = 630, y2: int = 1130) -> None:
    """Paint a bright orange Gakumas confirm button in RGB (R=245, G=120, B=20)."""
    frame[y1:y2, x1:x2] = (245, 120, 20)


def _draw_visual_plus_button(frame: np.ndarray, cx: int = 585, cy: int = 690, radius: int = 24) -> None:
    """Draw a Gakumas orange circular `+` stepper control with crisp white `+` strokes in RGB."""
    frame[cy - 50 : cy + 50, cx - 50 : cx + 50] = (235, 235, 235)
    cv2.circle(frame, (cx, cy), radius, (245, 125, 25), thickness=-1)
    cv2.line(frame, (cx - 11, cy), (cx + 11, cy), (255, 255, 255), thickness=4)
    cv2.line(frame, (cx, cy - 11), (cx, cy + 11), (255, 255, 255), thickness=4)


def _make_mock_recognizer(db: GakumasDB, lines: List[Dict[str, Any]], *, orange_text: str = "") -> LiveScreenRecognizer:
    reco = LiveScreenRecognizer(db=db)
    full_text = "\n".join(str(ln["text"]) for ln in lines)

    def _fake_ocr(arr: np.ndarray, *a, **kw):
        ah, aw = arr.shape[:2]
        # Full-frame OCR call
        if ah >= 1400 and aw >= 650:
            return {"text": full_text, "lines": lines}
        # Cropped button OCR call (e.g. _ocr_bottom_orange_button)
        if orange_text:
            return {
                "text": orange_text,
                "lines": [{"text": orange_text, "bbox": [4, 4, max(8, aw - 4), max(8, ah - 4)]}],
            }
        return {"text": "", "lines": []}

    reco.ocr = SimpleNamespace(recognize_array=_fake_ocr)
    reco.en_ocr = SimpleNamespace(recognize_array=_fake_ocr)
    return reco


# ---------------------------------------------------------------------------
# 1. Real Captured Missions Screen (`preflight.png`) -> Auto-Return to Home
# ---------------------------------------------------------------------------


def test_real_preflight_missions_frame_returns_home_not_produce_setup():
    """Verify real 720x1600 Daily Missions screenshot triggers popup 'ホームへ戻る' at (42..134, 1492..1564)."""
    assert PREFLIGHT_MISSIONS_PNG.exists(), f"Missing real test frame: {PREFLIGHT_MISSIONS_PNG}"
    frame_bgr = cv2.imread(str(PREFLIGHT_MISSIONS_PNG))
    assert frame_bgr is not None and frame_bgr.shape == (1600, 720, 3)
    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    db = GakumasDB("gakumas_library.db")
    try:
        reco = LiveScreenRecognizer(db=db)
        obs = reco.recognize(frame, plan="logic")
        assert obs.scene_type == "popup", f"Expected popup, got {obs.scene_type!r} (activity={obs.week_activity!r})"
        assert obs.scene_type != "produce_setup"

        home_opts = [o for o in (obs.options or ()) if o.get("name") == "ホームへ戻る"]
        assert len(home_opts) == 1, f"Expected single ホームへ戻る option, got {obs.options}"
        bb = home_opts[0]["bbox"]
        assert 40 <= bb["xmin"] <= 55 and 120 <= bb["xmax"] <= 145
        assert 1480 <= bb["ymin"] <= 1505 and 1550 <= bb["ymax"] <= 1575
        # Must NOT target 一括受取 (mid-lower area around y=1250..1410)
        assert bb["ymin"] >= 1480

        # Also verify GakumasSceneRoutingRecognition wrapper produces matching popup + legal action
        router = GakumasSceneRoutingRecognition(db=db, plan="logic", scenario_id="hif_honsen", p_idol_id=163)
        r_obs = router.recognize(frame)
        assert r_obs is not None and r_obs.scene_type == "popup"
        assert any(o.get("name") == "ホームへ戻る" for o in (r_obs.options or ()))

        # LocalHybridDecisionAgent picks ホームへ戻る before entering produce
        agent = LocalHybridDecisionAgent(db=db)
        try:
            acts = _options_to_legal_actions(obs)
            dec = agent.decide("", acts, obs=obs)
            assert dec.choice_id == home_opts[0]["choice_id"]
            chosen = next(a for a in acts if a.choice_id == dec.choice_id)
            assert (chosen.payload or {}).get("name") == "ホームへ戻る"
        finally:
            agent.close()
    finally:
        db.close()


def test_synthetic_lobby_submenu_with_support_card_mission_and_midproduce_guard():
    """Bare 'サポートカード' inside mission text must NOT trigger produce_setup; mid-produce blocks ホームへ戻る."""
    frame = _make_blank_720x1600()
    lines = [
        {"text": "ミッション", "bbox": [70, 50, 210, 90]},
        {"text": "デイリー", "bbox": [80, 180, 190, 220]},
        {"text": "ウィークリー", "bbox": [240, 180, 390, 220]},
        {"text": "サポートカードを1回強化しよう", "bbox": [90, 420, 520, 460]},
        {"text": "一括受取", "bbox": [280, 1300, 440, 1350]},
    ]
    db = GakumasDB("gakumas_library.db")
    try:
        reco = _make_mock_recognizer(db, lines)
        obs = reco.recognize(frame, plan="logic")
        assert obs.scene_type == "popup"
        assert any(o.get("name") == "ホームへ戻る" for o in (obs.options or ()))

        # Mid-produce guard: when _has_entered_produce is True, agent must prefer other options over ホームへ戻る
        agent = LocalHybridDecisionAgent(db=db)
        try:
            agent._has_entered_produce = True
            acts = [
                LegalAction(
                    choice_id=0,
                    action_type="pick_option",
                    description="选择: ホームへ戻る (🏠)",
                    bbox=BoundingBox(xmin=42, ymin=1492, xmax=134, ymax=1564),
                    payload={"name": "ホームへ戻る"},
                ),
                LegalAction(
                    choice_id=1,
                    action_type="pick_option",
                    description="选择: 閉じる",
                    bbox=BoundingBox(xmin=240, ymin=1200, xmax=480, ymax=1280),
                    payload={"name": "閉じる"},
                ),
            ]
            dec = agent.decide("", acts, obs=obs)
            assert dec.choice_id == 1
        finally:
            agent.close()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. Synthetic AP Recovery Potion (AP回復) Modals — Free Drink vs Jewel Safety
# ---------------------------------------------------------------------------


def test_ap_recovery_free_drink_unlit_confirm_clicks_plus():
    """Free APドリンク tab with unlit confirm + '+' button -> recognizer emits & agent picks 'APドリンク+'."""
    db = GakumasDB("gakumas_library.db")
    try:
        # Case A: OCR '+' on drink row
        frame_ocr = _make_blank_720x1600()
        lines_ocr = [
            {"text": "AP回復", "bbox": [280, 320, 440, 365]},
            {"text": "APドリンク", "bbox": [120, 420, 310, 460]},
            {"text": "ジュエル", "bbox": [430, 420, 560, 460]},  # inactive tab header must NOT trigger Jewel refusal!
            {"text": "APドリンク10", "bbox": [180, 620, 390, 660]},
            {"text": "所持数 12", "bbox": [180, 675, 310, 710]},
            {"text": "+", "bbox": [570, 650, 620, 700]},
            {"text": "キャンセル", "bbox": [110, 1060, 290, 1110]},
            {"text": "回復する", "bbox": [430, 1060, 580, 1110]},  # unlit gray button
        ]
        reco = _make_mock_recognizer(db, lines_ocr)
        obs = reco.recognize(frame_ocr, plan="logic")
        assert obs.scene_type == "popup"
        names = [o.get("name") for o in (obs.options or ())]
        assert "APドリンク+" in names, f"Expected APドリンク+ in {names}"
        assert "回復する" not in names

        agent = LocalHybridDecisionAgent(db=db)
        try:
            acts = _options_to_legal_actions(obs)
            dec = agent.decide("", acts, obs=obs)
            chosen = next(a for a in acts if a.choice_id == dec.choice_id)
            assert (chosen.payload or {}).get("name") == "APドリンク+"

            # Case B: Visual circular '+' without OCR '+' token
            frame_vis = _make_blank_720x1600()
            _draw_visual_plus_button(frame_vis, cx=585, cy=690, radius=24)
            lines_vis = [ln for ln in lines_ocr if ln["text"] != "+"]
            reco_vis = _make_mock_recognizer(db, lines_vis)
            obs_vis = reco_vis.recognize(frame_vis, plan="logic")
            assert obs_vis.scene_type == "popup"
            assert any(o.get("name") == "APドリンク+" for o in (obs_vis.options or ()))
            acts_vis = _options_to_legal_actions(obs_vis)
            dec_vis = agent.decide("", acts_vis, obs=obs_vis)
            chosen_vis = next(a for a in acts_vis if a.choice_id == dec_vis.choice_id)
            assert (chosen_vis.payload or {}).get("name") == "APドリンク+"
        finally:
            agent.close()
    finally:
        db.close()


def test_ap_recovery_free_drink_lit_orange_confirm_clicks_recover():
    """Free APドリンク tab with lit orange '回復する' button -> chooses '回復する'."""
    frame = _make_blank_720x1600()
    _draw_orange_confirm_button(frame, x1=380, y1=1040, x2=630, y2=1130)
    lines = [
        {"text": "AP回復", "bbox": [280, 320, 440, 365]},
        {"text": "APドリンク", "bbox": [120, 420, 310, 460]},
        {"text": "ジュエル", "bbox": [430, 420, 560, 460]},
        {"text": "APドリンク10", "bbox": [180, 620, 390, 660]},
        {"text": "所持数 12", "bbox": [180, 675, 310, 710]},
        {"text": "+", "bbox": [570, 650, 620, 700]},
        {"text": "キャンセル", "bbox": [110, 1060, 290, 1110]},
        {"text": "回復する", "bbox": [430, 1060, 580, 1110]},
    ]
    db = GakumasDB("gakumas_library.db")
    try:
        reco = _make_mock_recognizer(db, lines, orange_text="回復する")
        obs = reco.recognize(frame, plan="logic")
        assert obs.scene_type == "popup"
        names = [o.get("name") for o in (obs.options or ())]
        assert "回復する" in names, f"Expected 回復する in {names}"

        agent = LocalHybridDecisionAgent(db=db)
        try:
            acts = _options_to_legal_actions(obs)
            dec = agent.decide("", acts, obs=obs)
            chosen = next(a for a in acts if a.choice_id == dec.choice_id)
            assert (chosen.payload or {}).get("name") == "回復する"
        finally:
            agent.close()
    finally:
        db.close()


def test_ap_recovery_post_recovery_completion_popup_closes_cleanly():
    """Post-recovery 'APを回復しました' popup -> chooses '閉じる' / 'OK' / '次へ'."""
    frame = _make_blank_720x1600()
    lines = [
        {"text": "AP回復", "bbox": [280, 480, 440, 520]},
        {"text": "APを回復しました", "bbox": [200, 680, 520, 730]},
        {"text": "閉じる", "bbox": [280, 1020, 440, 1080]},
    ]
    db = GakumasDB("gakumas_library.db")
    try:
        reco = _make_mock_recognizer(db, lines)
        obs = reco.recognize(frame, plan="logic")
        assert obs.scene_type == "popup"
        names = [o.get("name") for o in (obs.options or ())]
        assert any(n in ("閉じる", "OK", "次へ") for n in names), f"Unexpected completion options: {names}"

        agent = LocalHybridDecisionAgent(db=db)
        try:
            acts = _options_to_legal_actions(obs)
            dec = agent.decide("", acts, obs=obs)
            chosen = next(a for a in acts if a.choice_id == dec.choice_id)
            assert (chosen.payload or {}).get("name") in ("閉じる", "OK", "次へ")
        finally:
            agent.close()
    finally:
        db.close()


def test_ap_recovery_jewel_tab_switches_to_drink_tab_and_jewel_only_strictly_refuses():
    """Jewel tab switches to APドリンクタブ if visible; Jewel-only/zero-stock strictly refuses (NEVER spends Jewels!)."""
    db = GakumasDB("gakumas_library.db")
    try:
        agent = LocalHybridDecisionAgent(db=db)
        try:
            # 1) Jewel tab active WITH visible APドリンク tab -> switches to APドリンクタブ
            frame_tab = _make_blank_720x1600()
            _draw_orange_confirm_button(frame_tab, x1=380, y1=1040, x2=630, y2=1130)
            lines_tab = [
                {"text": "AP回復", "bbox": [280, 320, 440, 365]},
                {"text": "APドリンク", "bbox": [120, 420, 310, 460]},
                {"text": "ジュエル", "bbox": [430, 420, 560, 460]},
                {"text": "ジュエルを消費してAPを回復しますか？", "bbox": [110, 640, 610, 685]},
                {"text": "無償ジュエル 50", "bbox": [200, 720, 460, 760]},
                {"text": "キャンセル", "bbox": [110, 1060, 290, 1110]},
                {"text": "回復する", "bbox": [430, 1060, 580, 1110]},
            ]
            reco_tab = _make_mock_recognizer(db, lines_tab, orange_text="回復する")
            obs_tab = reco_tab.recognize(frame_tab, plan="logic")
            assert obs_tab.scene_type == "popup"
            tab_names = [o.get("name") for o in (obs_tab.options or ())]
            assert "APドリンクタブ" in tab_names
            assert "回復する" not in tab_names
            acts_tab = _options_to_legal_actions(obs_tab)
            dec_tab = agent.decide("", acts_tab, obs=obs_tab)
            chosen_tab = next(a for a in acts_tab if a.choice_id == dec_tab.choice_id)
            assert (chosen_tab.payload or {}).get("name") == "APドリンクタブ"

            # 2) Jewel-only modal (NO APドリンク tab) with lit orange confirm -> strictly refuses!
            frame_jewel = _make_blank_720x1600()
            _draw_orange_confirm_button(frame_jewel, x1=380, y1=1040, x2=630, y2=1130)
            lines_jewel = [
                {"text": "AP回復", "bbox": [280, 320, 440, 365]},
                {"text": "ジュエルを消費してAPを回復しますか？", "bbox": [110, 640, 610, 685]},
                {"text": "有償ジュエル 0 / 無償ジュエル 500", "bbox": [140, 720, 580, 760]},
                {"text": "キャンセル", "bbox": [110, 1060, 290, 1110]},
                {"text": "回復する", "bbox": [430, 1060, 580, 1110]},
            ]
            reco_j = _make_mock_recognizer(db, lines_jewel, orange_text="回復する")
            obs_j = reco_j.recognize(frame_jewel, plan="logic")
            assert obs_j.scene_type == "popup"
            j_names = [o.get("name") for o in (obs_j.options or ())]
            assert "回復する" not in j_names and "決定" not in j_names
            assert any(n in ("キャンセル", "ジュエル消耗停止") for n in j_names)
            acts_j = _options_to_legal_actions(obs_j)
            dec_j = agent.decide("", acts_j, obs=obs_j)
            chosen_j = next(a for a in acts_j if a.choice_id == dec_j.choice_id)
            assert (chosen_j.payload or {}).get("name") in ("キャンセル", "ジュエル消耗停止")

            # 3) Zero-stock free APドリンク -> refuses '+' & refuses confirm
            frame_zero = _make_blank_720x1600()
            lines_zero = [
                {"text": "AP回復", "bbox": [280, 320, 440, 365]},
                {"text": "APドリンク", "bbox": [120, 420, 310, 460]},
                {"text": "ジュエル", "bbox": [430, 420, 560, 460]},
                {"text": "APドリンク10", "bbox": [180, 620, 390, 660]},
                {"text": "所持数 0", "bbox": [180, 675, 310, 710]},
                {"text": "+", "bbox": [570, 650, 620, 700]},
                {"text": "キャンセル", "bbox": [110, 1060, 290, 1110]},
            ]
            reco_z = _make_mock_recognizer(db, lines_zero)
            obs_z = reco_z.recognize(frame_zero, plan="logic")
            assert obs_z.scene_type == "popup"
            z_names = [o.get("name") for o in (obs_z.options or ())]
            assert "APドリンク+" not in z_names and "回復する" not in z_names
            assert any(n in ("キャンセル", "ジュエル消耗停止") for n in z_names)

            # 4) Direct LocalHybridDecisionAgent safety guard: even if '回復する' is offered with 'ジュエルを消費',
            #    agent MUST choose 'キャンセル' (NEVER '回復する'!).
            direct_obs = ScreenObservation(
                scene_type="popup",
                plan="logic",
                scenario_id="hif_honsen",
                raw_text="AP回復\nジュエルを消費してAPを回復しますか？\n無償ジュエル 50",
            )
            direct_acts = [
                LegalAction(
                    choice_id=0,
                    action_type="pick_option",
                    description="选择: 回復する",
                    bbox=BoundingBox(xmin=400, ymin=1050, xmax=600, ymax=1120),
                    payload={"name": "回復する"},
                ),
                LegalAction(
                    choice_id=1,
                    action_type="pick_option",
                    description="选择: キャンセル",
                    bbox=BoundingBox(xmin=100, ymin=1050, xmax=300, ymax=1120),
                    payload={"name": "キャンセル"},
                ),
            ]
            dec_dir = agent.decide("", direct_acts, obs=direct_obs)
            assert dec_dir.choice_id == 1, "Agent MUST refuse Jewel confirmation!"
        finally:
            agent.close()
    finally:
        db.close()

    assert not Path("demo/state").exists()
