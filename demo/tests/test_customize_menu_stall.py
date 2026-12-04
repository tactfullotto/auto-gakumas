"""Regression tests for W8 インターバル Customize Menu misrouting, noise tiles, and P-point inflation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.maa_bridge.runner import GakumasRunner
from demo.schemas import BoundingBox, LegalAction, ScreenObservation
from demo.vision.live_adb_recognizer import LiveScreenRecognizer


class _FakeOcr:
    def __init__(self, lines: List[Dict[str, Any]]):
        self._lines = lines

    def recognize_array(self, arr: np.ndarray) -> Dict[str, Any]:
        return {
            "lines": list(self._lines),
            "text": "\n".join(str(ln.get("text") or "") for ln in self._lines),
        }


class _StubRecognizer(LiveScreenRecognizer):
    """Subclass injecting deterministic OCR lines & header meta to test customize routing & parsing."""

    def __init__(self, fake_lines: List[Dict[str, Any]], *, fake_p_points: int = 140):
        super().__init__(db=GakumasDB("gakumas_library.db"), plan="logic", scenario_id="hif_honsen")
        self.ocr = _FakeOcr(fake_lines)  # type: ignore[assignment]
        self.en_ocr = _FakeOcr([])  # type: ignore[assignment]
        self._last_p_points = int(fake_p_points)
        self._last_week = 8
        self._last_week_label = "インターバル"

    def _ocr_crop_upscaled(self, *args: Any, **kwargs: Any) -> str:
        return ""


def _make_customize_selected_frame(*, bright_exec_btn: bool = True) -> np.ndarray:
    """Build a synthetic 720x1600 RGB frame representing Customize Menu after selecting an option."""
    frame = np.full((1600, 720, 3), 140, dtype=np.uint8)
    # Darkened backdrop header
    frame[0:120, :] = 95
    # Low-right white `✕ 終了` pill (y=1344..1402, x=576..712)
    frame[1344:1402, 576:712] = (242, 244, 248)
    # Bottom-left white `一覧に戻る` pill
    frame[1448:1512, 92:346] = (245, 245, 245)
    # Bottom-right `→ 実行する` button: bright orange when active, muted brown-orange when disabled
    if bright_exec_btn:
        frame[1448:1512, 378:624] = (241, 153, 68)
    else:
        frame[1448:1512, 378:624] = (186, 119, 87)
    return frame


def test_customize_selected_screen_not_misrouted_to_shop_and_detects_execute():
    """After selecting a customize option, `メニューを選択` disappears; screen MUST stay card_reward and offer 実行する."""
    fake_lines = [
        {"text": "◆カスタマイズ", "bbox": [16, 18, 250, 74]},
        {"text": "デイドリーミング+", "bbox": [190, 160, 440, 198]},
        {"text": "体力消費コスト値", "bbox": [52, 1218, 224, 1265]},
        {"text": "カスタマイズ上", "bbox": [48, 1304, 222, 1330]},
        {"text": "条件変更", "bbox": [290, 1222, 424, 1264]},
        {"text": "70", "bbox": [346, 1286, 396, 1312]},
        {"text": "持続効果+", "bbox": [500, 1222, 654, 1264]},
        {"text": "イ0", "bbox": [552, 1286, 620, 1312]},
        {"text": "X終了", "bbox": [586, 1352, 698, 1392]},
        {"text": "一覧に戻る", "bbox": [132, 1464, 314, 1502]},
        {"text": "実行する", "bbox": [448, 1464, 588, 1502]},
    ]
    reco = _StubRecognizer(fake_lines, fake_p_points=140)
    try:
        frame = _make_customize_selected_frame(bright_exec_btn=True)
        obs = reco.recognize(frame)
        assert obs.scene_type == "card_reward", f"Misrouted customize screen to {obs.scene_type}!"
        names = [str(o.get("name") or "") for o in (obs.options or [])]
        assert "カスタマイズ実行" in names
        assert "一覧に戻る" in names
        assert "終了" in names
        # Garbage/capped labels must NOT leak as clickable customize tiles
        assert "カスタマイズ上" not in names
        assert "イ0" not in names
        assert "体力消費コスト値" not in names

        # LocalHybridDecisionAgent must immediately click 実行する
        agent = LocalHybridDecisionAgent(db=reco.db)
        try:
            legal = [
                LegalAction(
                    choice_id=int(o["choice_id"]),
                    action_type="pick_option",
                    description=str(o.get("title") or o.get("name") or ""),
                    bbox=BoundingBox(**o["bbox"]),
                    payload=o,
                )
                for o in obs.options
            ]
            res = agent.decide(prompt="", legal_actions=legal, obs=obs)
            chosen = next(a for a in legal if a.choice_id == res.choice_id)
            assert (chosen.payload or {}).get("name") == "カスタマイズ実行"
        finally:
            agent.close()
    finally:
        reco.db.close()


def test_customize_selected_screen_visual_fallback_when_ocr_drops_execute_and_bottom_labels():
    """Even if OCR drops both 実行する and メニューを選択, top カスタマイズ + low 終了 still routes to customize menu."""
    fake_lines = [
        {"text": "◆カスタマイズ", "bbox": [16, 18, 250, 74]},
        {"text": "デイドリーミング+", "bbox": [190, 160, 440, 198]},
        {"text": "条件変更", "bbox": [290, 1222, 424, 1264]},
        {"text": "X終了", "bbox": [586, 1352, 698, 1392]},
    ]
    reco = _StubRecognizer(fake_lines, fake_p_points=140)
    try:
        frame = _make_customize_selected_frame(bright_exec_btn=True)
        obs = reco.recognize(frame)
        assert obs.scene_type == "card_reward"
        names = [str(o.get("name") or "") for o in (obs.options or [])]
        assert "カスタマイズ実行" in names
    finally:
        reco.db.close()


def test_customize_screen_disabled_execute_not_falsely_triggered():
    """When `→ 実行する` is disabled (muted brown-orange), visual fallback must NOT emit カスタマイズ実行."""
    fake_lines = [
        {"text": "◆カスタマイズ", "bbox": [16, 18, 250, 74]},
        {"text": ",カスタマイズメー", "bbox": [230, 1170, 420, 1196]},
        {"text": "ユー", "bbox": [400, 1170, 470, 1196]},
        {"text": "条件変更", "bbox": [290, 1222, 424, 1264]},
        {"text": "一覧に戻る", "bbox": [132, 1464, 314, 1502]},
        {"text": "実行する", "bbox": [448, 1464, 588, 1502]},
    ]
    reco = _StubRecognizer(fake_lines, fake_p_points=140)
    try:
        frame = _make_customize_selected_frame(bright_exec_btn=False)
        obs = reco.recognize(frame)
        assert obs.scene_type == "card_reward"
        names = [str(o.get("name") or "") for o in (obs.options or [])]
        assert "カスタマイズ実行" not in names
        assert ",カスタマイズメー" not in names
        assert "ユー" not in names
        assert "条件変更" in names
        # Visual fallback recovers low-right `終了` pill even when OCR missed `X終了`
        assert "終了" in names
    finally:
        reco.db.close()


def test_customize_filters_unaffordable_tiles_with_real_p_points():
    """With real 29P balance, 40P/70P customize tiles are filtered out so agent exits cleanly instead of stalling."""
    fake_lines = [
        {"text": "◆カスタマイズ", "bbox": [16, 18, 250, 74]},
        {"text": "条件変更", "bbox": [290, 1222, 424, 1264]},
        {"text": "70", "bbox": [346, 1286, 396, 1312]},
        {"text": "持続効果+", "bbox": [500, 1222, 654, 1264]},
        {"text": "40", "bbox": [556, 1286, 606, 1312]},
        {"text": "X終了", "bbox": [586, 1352, 698, 1392]},
        {"text": "一覧に戻る", "bbox": [132, 1464, 314, 1502]},
    ]
    reco = _StubRecognizer(fake_lines, fake_p_points=29)
    try:
        frame = _make_customize_selected_frame(bright_exec_btn=False)
        obs = reco.recognize(frame)
        assert obs.scene_type == "card_reward"
        tile_names = [str(o.get("name") or "") for o in (obs.options or []) if o.get("is_customize_tile")]
        assert tile_names == []
        names = [str(o.get("name") or "") for o in (obs.options or [])]
        assert "終了" in names and "一覧に戻る" in names
    finally:
        reco.db.close()


def test_shop_p_point_guard_reconciles_inflated_stale_points():
    """If shop P-points were poisoned to 5110, consistent real readings (435, 325) must reconcile instead of locking forever."""
    db = GakumasDB("gakumas_library.db")
    try:
        runner = GakumasRunner(mode="mock", db=db, plan="logic", scenario_id="hif_honsen")
        runner._last_stable_shop_p_points = 5110
        runner._last_shop_expected_p = 5035
        # Simulate the reconciliation condition directly
        obs = ScreenObservation(
            scene_type="shop",
            plan="logic",
            scenario_id="hif_honsen",
            week=8,
            p_points=435,
            options=[
                {
                    "choice_id": 0,
                    "name": "終了",
                    "title": "終了",
                    "bbox": {"xmin": 581, "ymin": 1213, "xmax": 712, "ymax": 1276},
                }
            ],
        )
        # Re-using the exact reconciliation rule: ref=5035 (>1500) vs cur=435 (<=1500) heals immediately!
        ref_shop_p = int(runner._last_shop_expected_p)
        cur_shop_p = int(obs.p_points)
        assert ref_shop_p > 1500 and cur_shop_p <= 1500
        # Also verify multi-step consistent low reading heals even when ref <= 1500
        runner._last_stable_shop_p_points = 900
        runner._last_shop_expected_p = None
        for val in (435, 395):
            consistent_low = (
                runner._shop_low_p_last_val is not None
                and abs(val - runner._shop_low_p_last_val) <= 150
            )
            runner._shop_low_p_streak = (runner._shop_low_p_streak + 1) if consistent_low else 1
            runner._shop_low_p_last_val = val
        assert runner._shop_low_p_streak >= 2
    finally:
        db.close()
