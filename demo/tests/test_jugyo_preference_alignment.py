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


def test_blue_and_yellow_jugyo_selected_pill_detection_and_zero_oscillation(monkeypatch):
    """Reproduce GitHub Issue #1 (Da blue 授業 & Vi yellow 授業):
    - Vivid blue (Da) and golden-yellow (Vi) selected pills must be detected as is_selected=True
      instead of vanishing from obs.options (which caused Option 1 <-> Option 3 infinite looping).
    - Non-branch preview text (e.g. 'ダンス上昇+180') must NOT erase Option 1's preferred_slot bonus.
    - Anti-oscillation guard must break A -> B -> A preview ping-pong even if a pill is dropped.
    """
    # 1. Color patch classifiers
    blue_sel = np.full((30, 100, 3), (28, 142, 248), dtype=np.uint8)
    blue_sel[:, :35] = (255, 255, 255)  # ~35% white text
    assert LiveScreenRecognizer._is_blue_pill_patch(blue_sel) is True
    assert LiveScreenRecognizer._is_selected_event_pill_patch(blue_sel) is True
    assert LiveScreenRecognizer._is_pink_pill_patch(blue_sel) is False

    yellow_sel = np.full((30, 100, 3), (245, 178, 22), dtype=np.uint8)
    yellow_sel[:, :35] = (255, 255, 255)
    assert LiveScreenRecognizer._is_yellow_pill_patch(yellow_sel) is True
    assert LiveScreenRecognizer._is_selected_event_pill_patch(yellow_sel) is True
    assert LiveScreenRecognizer._is_pink_pill_patch(yellow_sel) is False

    # Dimmed lavender, white, and dark-orange buttons must NOT trigger blue/yellow selected pill
    lavender = np.full((30, 100, 3), (177, 173, 220), dtype=np.uint8)
    white = np.full((30, 100, 3), (248, 248, 248), dtype=np.uint8)
    orange_btn = np.full((30, 100, 3), (245, 125, 25), dtype=np.uint8)
    for neg in (lavender, white, orange_btn):
        assert LiveScreenRecognizer._is_blue_pill_patch(neg) is False
        assert LiveScreenRecognizer._is_yellow_pill_patch(neg) is False
        assert LiveScreenRecognizer._is_selected_event_pill_patch(neg) is False

    db = GakumasDB("gakumas_library.db")
    try:
        reco = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
        h, w = 1600, 720
        slots = ((0.608, 0.662), (0.672, 0.726), (0.736, 0.790))

        for sel_color, pv_label in (((28, 142, 248), "ダンス上昇+180"), ((245, 178, 22), "ビジュアル上昇+180")):
            # Frame 1: all 3 pills unselected white; Frame 2: Option 1 selected in blue/yellow, Options 2 & 3 dimmed
            f_unselected = _make_unselected_white_jugyo_frame(h=h, w=w)
            f_selected = np.full((h, w, 3), 115, dtype=np.uint8)
            for idx, (yf1, yf2) in enumerate(slots):
                color = sel_color if idx == 0 else (182, 186, 204)
                f_selected[int(h * yf1) : int(h * yf2), int(w * 0.08) : int(w * 0.92)] = color

            full_lines = [{"text": "H.I.F本戦まで 6日", "bbox": [140, 38, 410, 72]}]
            monkeypatch.setattr(
                reco.ocr,
                "recognize_array",
                lambda arr, *_a, **_kw: (
                    {"text": "H.I.F本戦まで 6日", "lines": full_lines}
                    if getattr(arr, "shape", None) is not None and arr.shape[:2] == (h, w)
                    else {"text": "", "lines": []}
                ),
            )
            monkeypatch.setattr(
                reco,
                "_ocr_crop_upscaled",
                lambda _f, box, **_kw: pv_label if (box[1] >= int(h * 0.45) and box[3] <= int(h * 0.61)) else "",
            )

            obs1 = reco.recognize(f_unselected, plan="logic")
            assert obs1.scene_type == "produce_event"
            assert [o["option_index"] for o in obs1.options] == [0, 1, 2]
            assert not any(o.get("is_selected") for o in obs1.options)

            obs2 = reco.recognize(f_selected, plan="logic")
            assert obs2.scene_type == "produce_event"
            assert [o["option_index"] for o in obs2.options] == [0, 1, 2]
            assert obs2.options[0]["is_selected"] is True
            assert obs2.options[1]["is_selected"] is False
            assert obs2.options[2]["is_selected"] is False
            assert pv_label in str(obs2.options[0].get("preview_text") or "")

            ag = LocalHybridDecisionAgent(
                db=db,
                planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
            )
            try:
                acts1 = _opts_to_actions(obs1)
                dec1 = ag.decide("", acts1, obs=obs1, p_idol_id=163)
                assert dec1.choice_id == 0
                assert acts1[0].payload.get("preview_only") is True

                acts2 = _opts_to_actions(obs2)
                dec2 = ag.decide("", acts2, obs=obs2, p_idol_id=163)
                assert dec2.choice_id == 0
                assert not acts2[0].payload.get("preview_only")
            finally:
                ag.close()

        # 2. Defensive anti-oscillation guard: even if Option 1 & Option 3 vanish alternately (log Steps 41-43),
        #    agent breaks the 1 -> 3 -> 1 loop cleanly on Step 3 by confirming instead of previewing forever.
        ag_guard = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        )
        try:
            obs_ev = ScreenObservation(
                scene_type="produce_event",
                plan="logic",
                week=1,
                week_activity="培育事件 (1日目 · 授业 (授業))",
            )

            def _mk(opt_indices: List[int]) -> List[LegalAction]:
                return [
                    LegalAction(
                        choice_id=ci,
                        action_type="pick_option",
                        description=f"选择: 授業选项{oi + 1} (选项効果 | 无体力消耗 (免费) (培育事件选项))",
                        bbox=BoundingBox(xmin=100, ymin=990 + oi * 100, xmax=620, ymax=1042 + oi * 100),
                        payload={"name": f"授業选项{oi + 1}", "option_index": oi, "is_selected": False},
                    )
                    for ci, oi in enumerate(opt_indices)
                ]

            a_s1 = _mk([0, 1, 2])
            d_s1 = ag_guard.decide("", a_s1, obs=obs_ev, p_idol_id=163)
            assert a_s1[d_s1.choice_id].payload["option_index"] == 0
            assert a_s1[d_s1.choice_id].payload.get("preview_only") is True

            a_s2 = _mk([1, 2])  # Option 1 vanished
            d_s2 = ag_guard.decide("", a_s2, obs=obs_ev, p_idol_id=163)
            assert a_s2[d_s2.choice_id].payload["option_index"] == 2
            assert a_s2[d_s2.choice_id].payload.get("preview_only") is True

            a_s3 = _mk([0, 1])  # Option 3 vanished, Option 1 returned -> MUST confirm, NOT preview again!
            d_s3 = ag_guard.decide("", a_s3, obs=obs_ev, p_idol_id=163)
            assert a_s3[d_s3.choice_id].payload["option_index"] == 0
            assert not a_s3[d_s3.choice_id].payload.get("preview_only")
        finally:
            ag_guard.close()
    finally:
        db.close()


def test_manual_idol_stats_override_training_priority_for_misuzu_main_da(tmp_path):
    """Manually setting Misuzu #163 (default Vo>Vi>Da) to main Da (Da=2400, Vi=1800, Vo=1400)
    overrides lesson/SP/授業 stat priority while keeping live cap/floor checks and default idols unchanged."""
    from demo.core.idol_guides import derive_stat_order_from_stats, get_idol_stat_order, is_custom_stat_order
    from demo.web.hif_session import HifWorkbenchSession

    db = GakumasDB("gakumas_library.db")
    try:
        assert get_idol_stat_order(163, db=db) == ("vocal", "visual", "dance")
        da_main_stats = {"vocal": 1400, "dance": 2400, "visual": 1800}
        assert derive_stat_order_from_stats(da_main_stats, p_idol_id=163, db=db) == ("dance", "visual", "vocal")
        assert is_custom_stat_order(da_main_stats, p_idol_id=163, db=db) is True
        # Tie-breaking uses character default (Vo before Vi)
        assert derive_stat_order_from_stats({"vocal": 1800, "dance": 2400, "visual": 1800}, p_idol_id=163, db=db) == (
            "dance",
            "vocal",
            "visual",
        )
        # Default Misuzu stats are NOT marked custom
        assert is_custom_stat_order({"vocal": 2400, "dance": 1400, "visual": 1800}, p_idol_id=163, db=db) is False

        tracker = GameStateTracker(plan="logic", p_idol_id=163)
        tracker.set_configured_idol_stats(da_main_stats, p_idol_id=163, db=db)
        assert tracker.preferred_stat_order == ("dance", "visual", "vocal")

        # Live HUD update (where early-game Vo > Da) updates battle idol_stats but MUST NOT clobber custom priority
        obs_live_vo_higher = ScreenObservation(
            scene_type="produce_schedule",
            plan="logic",
            scenario_id="hif_honsen",
            week=3,
            stamina=40,
            max_stamina=44,
            idol_stats={"vocal": 1480, "dance": 1320, "visual": 1240},
        )
        tracker.update_observation(obs_live_vo_higher)
        assert tracker.idol_stats["vocal"] == 1480
        assert tracker.preferred_stat_order == ("dance", "visual", "vocal")

        ag = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        )
        try:
            ag.bind_tracker(tracker)
            lesson_acts = [
                LegalAction(choice_id=0, action_type="pick_option", description="Vo.レッスン", bbox=BoundingBox(xmin=50, ymin=1000, xmax=200, ymax=1180), payload={"name": "Vo.レッスン"}),
                LegalAction(choice_id=1, action_type="pick_option", description="Da.レッスン", bbox=BoundingBox(xmin=250, ymin=1000, xmax=400, ymax=1180), payload={"name": "Da.レッスン"}),
                LegalAction(choice_id=2, action_type="pick_option", description="Vi.レッスン", bbox=BoundingBox(xmin=450, ymin=1000, xmax=600, ymax=1180), payload={"name": "Vi.レッスン"}),
            ]
            # Even though live Vo=1480 > Da=1320, custom Main-Da config picks Da.レッスン!
            assert ag.decide("", lesson_acts, obs=obs_live_vo_higher, p_idol_id=163).choice_id == 1

            # When live Da is near STAT_CAP (3200), live cap guard STILL fires and switches to secondary Vi!
            obs_da_capped = obs_live_vo_higher.model_copy(
                update={"idol_stats": {"vocal": 1400, "dance": 3120, "visual": 1800}}
            )
            assert ag.decide("", lesson_acts, obs=obs_da_capped, p_idol_id=163).choice_id == 2

            # On 授業 (all stats >= 1150), avoids capping custom primary Da and picks custom secondary Vi!
            jugyo_acts = [
                LegalAction(choice_id=0, action_type="pick_option", description="Vo.授業", bbox=BoundingBox(xmin=50, ymin=1000, xmax=200, ymax=1180), payload={"name": "Vo.授業"}),
                LegalAction(choice_id=1, action_type="pick_option", description="Da.授業", bbox=BoundingBox(xmin=250, ymin=1000, xmax=400, ymax=1180), payload={"name": "Da.授業"}),
                LegalAction(choice_id=2, action_type="pick_option", description="Vi.授業", bbox=BoundingBox(xmin=450, ymin=1000, xmax=600, ymax=1180), payload={"name": "Vi.授業"}),
            ]
            assert ag.decide("", jugyo_acts, obs=obs_live_vo_higher, p_idol_id=163).choice_id == 2

            # On 授業 when any live stat < 1150 (e.g. Vo=980), floor guard still raises < 1150 first!
            obs_vo_low = obs_live_vo_higher.model_copy(
                update={"idol_stats": {"vocal": 980, "dance": 1600, "visual": 1400}}
            )
            assert ag.decide("", jugyo_acts, obs=obs_vo_low, p_idol_id=163).choice_id == 0
        finally:
            ag.close()

        # Verify HifWorkbenchSession exposes effective_stat_order & is_custom_stat_order cleanly
        sess = HifWorkbenchSession(
            db=db,
            broadcast_fn=lambda *_a, **_kw: None,
            configs_dir=tmp_path / "configs",
            logs_dir=tmp_path / "logs",
        )
        sess.select_idol({"p_idol_id": 163, "auto_seed_signature": True})
        st_default = sess.get_state()
        assert st_default["default_stat_order"] == ["vocal", "visual", "dance"]
        assert st_default["effective_stat_order"] == ["vocal", "visual", "dance"]
        assert st_default["is_custom_stat_order"] is False

        sess.update_loadout({"idol_stats": da_main_stats})
        st_custom = sess.get_state()
        assert st_custom["effective_stat_order"] == ["dance", "visual", "vocal"]
        assert st_custom["is_custom_stat_order"] is True
        lib_payload = sess.build_library_payload()
        assert lib_payload["effective_stat_order"] == ["dance", "visual", "vocal"]
        assert lib_payload["is_custom_stat_order"] is True
    finally:
        db.close()


def test_schedule_da_main_174_tiebreak_and_sp_two_step_continuity():
    """Verify #174 Kotone (Da>Vi>Vo) breaks multi-SP ties for Da, and 2-step SP tap keeps SP tile locked
    when the 2nd frame obscures the SP badge (reproducing run 145955 W2 Step 43->44 & W5 Step 130->131)."""
    db = GakumasDB("gakumas_library.db")
    try:
        tracker = GameStateTracker(plan="logic", p_idol_id=174)
        tracker.set_configured_idol_stats(
            {"vocal": 1400, "dance": 2400, "visual": 1800},
            p_idol_id=174,
            db=db,
        )
        assert tracker.preferred_stat_order is None

        ag = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        )
        try:
            ag.bind_tracker(tracker)
            ag.set_configured_idol_stats({"vocal": 1400, "dance": 2400, "visual": 1800}, p_idol_id=174)

            obs_w5 = ScreenObservation(
                scene_type="produce_schedule",
                plan="logic",
                scenario_id="hif_honsen",
                week=5,
                stamina=27,
                max_stamina=45,
                idol_stats={"vocal": 1365, "dance": 2491, "visual": 2041},
            )
            multi_sp_acts = [
                LegalAction(
                    choice_id=0,
                    action_type="pick_option",
                    description="Vo.SP公開レッスン",
                    bbox=BoundingBox(xmin=50, ymin=1260, xmax=200, ymax=1420),
                    payload={"name": "Vo.SP公開レッスン", "is_sp": True},
                ),
                LegalAction(
                    choice_id=1,
                    action_type="pick_option",
                    description="Da.SP公開レッスン",
                    bbox=BoundingBox(xmin=250, ymin=1260, xmax=400, ymax=1420),
                    payload={"name": "Da.SP公開レッスン", "is_sp": True},
                ),
                LegalAction(
                    choice_id=2,
                    action_type="pick_option",
                    description="Vi.公開レッスン",
                    bbox=BoundingBox(xmin=450, ymin=1260, xmax=600, ymax=1420),
                    payload={"name": "Vi.公開レッスン"},
                ),
            ]
            # Multi-SP tie-break with #174 default Da>Vi>Vo must pick Da.SP (choice_id=1), never Vo.SP
            dec_sp = ag.decide("", multi_sp_acts, obs=obs_w5, p_idol_id=174)
            assert dec_sp.choice_id == 1
            assert "order=Da>Vi>Vo" in dec_sp.reason

            # 2-step SP continuity: suppose only Vi rolls SP on W2, then frame 2 hides the SP badge
            obs_w2 = obs_w5.model_copy(update={"week": 2, "stamina": 40})
            vi_sp_only = [
                LegalAction(
                    choice_id=0,
                    action_type="pick_option",
                    description="Vo.公開レッスン",
                    bbox=BoundingBox(xmin=50, ymin=1260, xmax=200, ymax=1420),
                    payload={"name": "Vo.公開レッスン"},
                ),
                LegalAction(
                    choice_id=1,
                    action_type="pick_option",
                    description="Da.公開レッスン",
                    bbox=BoundingBox(xmin=250, ymin=1260, xmax=400, ymax=1420),
                    payload={"name": "Da.公開レッスン"},
                ),
                LegalAction(
                    choice_id=2,
                    action_type="pick_option",
                    description="Vi.SP公開レッスン",
                    bbox=BoundingBox(xmin=450, ymin=1260, xmax=600, ymax=1420),
                    payload={"name": "Vi.SP公開レッスン", "is_sp": True},
                ),
            ]
            dec_w2_s1 = ag.decide("", vi_sp_only, obs=obs_w2, p_idol_id=174)
            assert dec_w2_s1.choice_id == 2

            plain_lessons = [
                LegalAction(
                    choice_id=0,
                    action_type="pick_option",
                    description="Vo.公開レッスン",
                    bbox=BoundingBox(xmin=50, ymin=1260, xmax=200, ymax=1420),
                    payload={"name": "Vo.公開レッスン"},
                ),
                LegalAction(
                    choice_id=1,
                    action_type="pick_option",
                    description="Da.公開レッスン",
                    bbox=BoundingBox(xmin=250, ymin=1260, xmax=400, ymax=1420),
                    payload={"name": "Da.公開レッスン"},
                ),
                LegalAction(
                    choice_id=2,
                    action_type="pick_option",
                    description="Vi.公開レッスン",
                    bbox=BoundingBox(xmin=450, ymin=1260, xmax=600, ymax=1420),
                    payload={"name": "Vi.公開レッスン"},
                ),
            ]
            # Frame 2 on the same week W2 must stay on Vi (choice_id=2) instead of switching away to Da!
            dec_w2_s2 = ag.decide("", plain_lessons, obs=obs_w2, p_idol_id=174)
            assert dec_w2_s2.choice_id == 2
            assert "confirmed 2nd tap" in dec_w2_s2.reason

            # After advancing to W5 with no SP tiles, continuity expires and Da.公開レッスン wins normally
            dec_w5_plain = ag.decide("", plain_lessons, obs=obs_w5, p_idol_id=174)
            assert dec_w5_plain.choice_id == 1
        finally:
            ag.close()
    finally:
        db.close()
