"""Regression tests for 授業 (class) character sub-plan alignment across recognizer, tracker, and local agent."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.tracker import GameStateTracker
from demo.schemas import BoundingBox, LegalAction, ScreenObservation
from demo.sim.live_battle_planner import LiveBattlePlannerConfig
from demo.vision.live_adb_recognizer import LiveScreenRecognizer


def _opts_to_actions(obs: ScreenObservation) -> List[LegalAction]:
    return [
        LegalAction(
            choice_id=int(o["choice_id"]),
            action_type="pick_option",
            description=f"{o['name']}: {o['description']}",
            bbox=BoundingBox(**o["bbox"]),
            payload=dict(o),
        )
        for o in (obs.options or ())
    ]


def _make_unselected_white_jugyo_frame(h: int = 1600, w: int = 720) -> np.ndarray:
    """Synthetic 3-pill unselected white 授業 frame over darker classroom background."""
    frame = np.full((h, w, 3), 115, dtype=np.uint8)
    for yf1, yf2 in ((0.608, 0.662), (0.672, 0.726), (0.736, 0.790)):
        frame[int(h * yf1) : int(h * yf2), int(w * 0.08) : int(w * 0.92)] = (248, 248, 248)
    return frame


def test_unselected_jugyo_recovers_missed_option1_and_aligns_logic_idols(monkeypatch):
    """Reproduce live W1 Da.授業 (run 143533 Step 14) where full-frame OCR missed Option #1 & '授業' header.

    Verify:
    - Recognizer detects all 3 white pills, backfills Option #1 (option_index=0, y~1016),
      and preserves Option #2 at option_index=1 (y~1118) & Option #3 at option_index=2 (y~1221).
    - #163 (goodImpressionTurns) picks Option #1 (slot 0) with preview_only=True on 1st tap.
    - #136 (motivation) picks Option #2 (slot 1) with preview_only=True on 1st tap.
    """
    db = GakumasDB("gakumas_library.db")
    try:
        frame = _make_unselected_white_jugyo_frame()
        reco = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
        # Full-frame OCR misses Option #1 (y~1016) and misses top-left '授業' header
        full_lines = [
            {"text": "H.I.F本戦まで 6日", "bbox": [140, 38, 410, 72]},
            {"text": "入念にストレッチ", "bbox": [140, 1105, 390, 1138]},
            {"text": "トレーナー", "bbox": [140, 1210, 320, 1244]},
        ]

        def _fake_ocr(_arr, *_a, **_kw):
            return {"text": " ".join(ln["text"] for ln in full_lines), "lines": full_lines}

        def _fake_crop(_f, box, **_kw):
            _x1, y1, _x2, y2 = box
            # Backfilled Option #1 crop around y=972..1059
            if 950 <= y1 <= 1020 and y2 <= 1080:
                return "レッスンは適度に"
            return ""

        monkeypatch.setattr(reco.ocr, "recognize_array", _fake_ocr)
        monkeypatch.setattr(reco, "_ocr_crop_upscaled", _fake_crop)

        obs = reco.recognize(frame, plan="logic")
        assert obs.scene_type == "produce_event"
        assert len(obs.options) == 3
        assert [o["option_index"] for o in obs.options] == [0, 1, 2]
        assert "レッスンは適度に" in obs.options[0]["name"]
        assert "入念にストレッチ" in obs.options[1]["name"]
        assert 980 <= (obs.options[0]["bbox"]["ymin"] + obs.options[0]["bbox"]["ymax"]) // 2 <= 1050

        # Simulate schedule step immediately prior choosing Da.授業 + stats below 1150 floor (dance=1108)
        obs.idol_stats = {"vocal": 1220, "dance": 1108, "visual": 1250}
        # Even if Option #2 carries a noisy 'ダンス' description, Option #1 must win for #163!
        obs.options[1]["description"] = "ダンス上昇 | 消耗体力 -5 (培育事件选项)"

        cfg = LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4)
        ag_gi = LocalHybridDecisionAgent(db=db, planner_cfg=cfg)
        ag_mot = LocalHybridDecisionAgent(db=db, planner_cfg=cfg)
        try:
            sched_obs = ScreenObservation(scene_type="produce_schedule", plan="logic", week=1)
            sched_acts = [
                LegalAction(
                    choice_id=0,
                    action_type="pick_option",
                    description="Da.授業",
                    bbox=BoundingBox(xmin=100, ymin=1100, xmax=300, ymax=1300),
                    payload={"name": "Da.授業"},
                )
            ]
            ag_gi.decide("", sched_acts, obs=sched_obs, p_idol_id=163)
            ag_mot.decide("", sched_acts, obs=sched_obs, p_idol_id=136)
            assert ag_gi._last_schedule_activity == "授業"
            assert ag_mot._last_schedule_activity == "授業"

            acts_gi = _opts_to_actions(obs)
            dec_gi = ag_gi.decide("", acts_gi, obs=obs, p_idol_id=163)
            assert dec_gi.choice_id == 0
            assert acts_gi[0].payload.get("option_index") == 0
            assert acts_gi[0].payload.get("preview_only") is True

            acts_mot = _opts_to_actions(obs)
            dec_mot = ag_mot.decide("", acts_mot, obs=obs, p_idol_id=136)
            assert dec_mot.choice_id == 1
            assert acts_mot[1].payload.get("option_index") == 1
            assert acts_mot[1].payload.get("preview_only") is True
        finally:
            ag_gi.close()
            ag_mot.close()
    finally:
        db.close()


def test_physical_y_band_prevents_slot_collapse_when_option1_missing():
    """Even without white-pill backfill, physical Option #2 (y~1129) must NOT collapse to option_index=0."""
    db = GakumasDB("gakumas_library.db")
    try:
        # Uniform gray frame so white/lavender backfill does not trigger
        frame = np.full((1600, 720, 3), 230, dtype=np.uint8)
        reco = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
        lines = [
            {"text": "基礎の確認", "bbox": [140, 1110, 350, 1144]},
            {"text": "トレーナー", "bbox": [140, 1210, 320, 1244]},
        ]
        pills = reco._find_event_choice_pills(frame, lines, 720, 1600)
        assert len(pills) == 2
        assert [p["option_index"] for p in pills] == [1, 2]
    finally:
        db.close()


@pytest.mark.parametrize(
    "plan,p_idol_id,expected_effect,expected_slot",
    [
        ("logic", 163, "goodImpressionTurns", 0),
        ("logic", 136, "motivation", 1),
        ("sense", 139, "goodConditionTurns", 0),
        ("sense", 2, "concentration", 1),
        ("anomaly", 59, "strength", 0),
        ("anomaly", 91, "preservation", 1),
        ("anomaly", 60, "fullPower", 1),
    ],
)
def test_jugyo_subplan_slot_alignment_all_three_professions(
    plan: str, p_idol_id: int, expected_effect: str, expected_slot: int
):
    """Verify Logic, Sense, and Anomaly sub-plan preferences align to slot 0 vs slot 1 on 授業 events."""
    db = GakumasDB("gakumas_library.db")
    try:
        row = db.get_p_idol_by_id(p_idol_id)
        assert row is not None and row["recommended_effect"] == expected_effect

        obs = ScreenObservation(
            scene_type="produce_event",
            plan=plan,
            week=4,
            week_activity="H.I.F本戦まで 3日 · 授業",
            idol_stats={"vocal": 1050, "dance": 1200, "visual": 1200},
            raw_text="授業\n基礎の確認",
        )
        acts = [
            LegalAction(
                choice_id=0,
                action_type="pick_option",
                description="選択肢1: 选项効果 | 消耗体力 -5 (授業选项)",
                bbox=BoundingBox(xmin=100, ymin=990, xmax=620, ymax=1042),
                payload={"name": "選択肢1", "option_index": 0, "is_selected": False},
            ),
            LegalAction(
                choice_id=1,
                action_type="pick_option",
                description="基礎の確認: ボーカル上昇 | 消耗体力 -5 (授業选项)",
                bbox=BoundingBox(xmin=100, ymin=1092, xmax=620, ymax=1144),
                payload={"name": "基礎の確認", "option_index": 1, "is_selected": False},
            ),
            LegalAction(
                choice_id=2,
                action_type="pick_option",
                description="トレーナー: 选项効果 | ⚠️会加入『トラブル/眠気』干扰卡 (授業选项)",
                bbox=BoundingBox(xmin=100, ymin=1195, xmax=620, ymax=1247),
                payload={"name": "トレーナー", "option_index": 2, "is_selected": False},
            ),
        ]
        ag = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        )
        try:
            dec = ag.decide("", acts, obs=obs, p_idol_id=p_idol_id)
            assert dec.choice_id == expected_slot, (
                f"plan={plan} p_idol={p_idol_id} ({expected_effect}) expected slot {expected_slot}, got {dec.choice_id} ({dec.reason})"
            )
            assert acts[expected_slot].payload.get("preview_only") is True
        finally:
            ag.close()
    finally:
        db.close()


def test_authoritative_db_recommended_effect_overrides_wrong_heuristic():
    """Authoritative p_idol_id DB recommended_effect must override a mismatched heuristic tracker value."""
    db = GakumasDB("gakumas_library.db")
    try:
        tracker = GameStateTracker(plan="logic", p_idol_id=163)
        tracker.set_initial_loadout(
            p_idol_id=163,
            plan="logic",
            recommended_effect="motivation",  # intentionally wrong heuristic
            deck_ids=[],
            p_items=[],
            db=db,
        )
        assert tracker.recommended_effect == "goodImpressionTurns"

        # Even if tracker.recommended_effect is mutated directly to a stale value, agent resolves authoritative DB effect
        tracker.recommended_effect = "motivation"
        ag = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        )
        try:
            ag.bind_tracker(tracker)
            obs = ScreenObservation(scene_type="produce_event", plan="logic", week=1)
            pid, rec_eff, _guide = ag._resolve_idol_and_effect(obs, p_idol_id=163)
            assert pid == 163
            assert rec_eff == "goodImpressionTurns"
        finally:
            ag.close()
    finally:
        db.close()


def test_pink_pill_tolerance_and_two_tap_confirm_fallback():
    """Verify softer pink active pills are detected and missed is_selected confirms cleanly on tap 2."""
    db = GakumasDB("gakumas_library.db")
    try:
        # Realistic lighter hot-pink active pill with ~35% white text pixels
        patch = np.full((30, 100, 3), (238, 116, 148), dtype=np.uint8)
        patch[:, :35] = (255, 255, 255)
        assert LiveScreenRecognizer._is_pink_pill_patch(patch) is True

        # Unselected white and orange patches must NOT match pink
        assert LiveScreenRecognizer._is_pink_pill_patch(np.full((30, 100, 3), (248, 248, 248), dtype=np.uint8)) is False
        assert LiveScreenRecognizer._is_pink_pill_patch(np.full((30, 100, 3), (245, 125, 25), dtype=np.uint8)) is False

        # Two consecutive frames where is_selected=False for all pills: Tap 1 previews, Tap 2 confirms
        obs = ScreenObservation(
            scene_type="produce_event",
            plan="logic",
            week=1,
            week_activity="H.I.F本戦まで 6日 · 授業",
        )
        ag = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        )
        try:
            def _make_acts():
                return [
                    LegalAction(
                        choice_id=0,
                        action_type="pick_option",
                        description="レッスンは適度に (授業选项)",
                        bbox=BoundingBox(xmin=100, ymin=990, xmax=620, ymax=1042),
                        payload={"name": "レッスンは適度に", "option_index": 0, "is_selected": False},
                    ),
                    LegalAction(
                        choice_id=1,
                        action_type="pick_option",
                        description="入念にストレッチ (授業选项)",
                        bbox=BoundingBox(xmin=100, ymin=1092, xmax=620, ymax=1144),
                        payload={"name": "入念にストレッチ", "option_index": 1, "is_selected": False},
                    ),
                ]

            acts_tap1 = _make_acts()
            dec1 = ag.decide("", acts_tap1, obs=obs, p_idol_id=163)
            assert dec1.choice_id == 0
            assert acts_tap1[0].payload.get("preview_only") is True

            acts_tap2 = _make_acts()
            dec2 = ag.decide("", acts_tap2, obs=obs, p_idol_id=163)
            assert dec2.choice_id == 0
            assert not acts_tap2[0].payload.get("preview_only")
        finally:
            ag.close()
    finally:
        db.close()


def test_produce_setup_latches_seen_produce_hud_to_guard_opening_cutscene(monkeypatch):
    """After produce_setup ('プロデュース開始'), opening cutscene text must NOT trigger ホームへ戻る."""
    db = GakumasDB("gakumas_library.db")
    try:
        reco = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
        frame = np.full((1600, 720, 3), 200, dtype=np.uint8)
        setup_lines = [
            {"text": "2.開始確認", "bbox": [120, 80, 320, 120]},
            {"text": "プロデュース開始", "bbox": [260, 1460, 520, 1510]},
        ]
        monkeypatch.setattr(
            reco.ocr,
            "recognize_array",
            lambda _arr, *_a, **_kw: {"text": "2.開始確認 プロデュース開始", "lines": setup_lines},
        )
        obs_setup = reco.recognize(frame, plan="logic")
        assert obs_setup.scene_type == "produce_setup"
        assert reco._seen_produce_hud is True

        # Opening cutscene with a stray tab keyword ('デイリー' / 'アイドル') must NOT route to ホームへ戻る
        cutscene_lines = [
            {"text": "デイリーの練習、頑張りましょうね", "bbox": [110, 1260, 580, 1310]},
            {"text": "早送り", "bbox": [580, 1480, 680, 1520]},
        ]
        monkeypatch.setattr(
            reco.ocr,
            "recognize_array",
            lambda _arr, *_a, **_kw: {"text": "デイリーの練習、頑張りましょうね 早送り", "lines": cutscene_lines},
        )
        obs_cut = reco.recognize(frame, plan="logic")
        assert not any(o.get("name") == "ホームへ戻る" for o in (obs_cut.options or ()))
    finally:
        db.close()
