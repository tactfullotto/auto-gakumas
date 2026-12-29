"""Regression tests for the `Pドリンク所持上限` vertical multi-select keep checklist modal
(`保持しておくドリンクを選んでください` / `受け取ったドリンク` / `手持ちのドリンク` / `残す`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.schemas import BoundingBox, LegalAction, ScreenObservation
from demo.sim.live_battle_planner import LiveBattlePlannerConfig
from demo.vision.live_adb_recognizer import LiveScreenRecognizer


def _make_drink_checklist_frame(
    rows: List[Tuple[int, bool]],
    *,
    confirm_active: bool = False,
    h: int = 1600,
    w: int = 720,
) -> np.ndarray:
    """Synthesize a 720x1600 `Pドリンク所持上限` keep-checklist modal with given `(cy, is_checked)` rows."""
    frame = np.full((h, w, 3), 255, dtype=np.uint8)
    # Top orange header banner
    frame[int(h * 0.05) : int(h * 0.095), int(w * 0.04) : int(w * 0.96)] = (248, 190, 75)
    # Right scrollbar track/thumb
    frame[int(h * 0.17) : int(h * 0.83), int(w * 0.94) : int(w * 0.948)] = (120, 120, 120)
    for cy, checked in rows:
        bg_col = (255, 237, 196) if checked else (248, 247, 245)
        frame[max(0, cy - 46) : min(h, cy + 46), int(w * 0.06) : int(w * 0.925)] = bg_col
        # Checkbox square at x=612..646, y=cy-13..cy+13
        cb_col = (245, 130, 18) if checked else (190, 190, 190)
        frame[max(0, cy - 13) : min(h, cy + 13), int(w * 0.850) : int(w * 0.897)] = cb_col
    # Bottom 残す button
    btn_col = (248, 132, 24) if confirm_active else (182, 118, 87)
    frame[int(h * 0.896) : int(h * 0.948), int(w * 0.32) : int(w * 0.68)] = btn_col
    return frame


def test_drink_keep_checklist_parser_and_multi_step_agent_selection(monkeypatch):
    """Verify vertical `Pドリンク所持上限` checklist modal:
    1) Recognizes all 6 drink rows, checked/unchecked orange vs gray checkboxes, section split, and `あとN個選択`.
    2) Never falls back to fake `受け取らない` at y=1170 or slices row text as horizontal card slots.
    3) Agent unchecks lower-value checked drinks (and banned #19 青汁), checks top-4 drinks (including 2x #25),
       clicks bottom `残す`, sets `_expecting_drink_discard=True`, and confirms any follow-up discard popup.
    """
    db = GakumasDB("gakumas_library.db")
    try:
        reco = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
        h, w = 1600, 720
        # 2 received (#1 初星水, #12 ブーストエキス) + 4 held (#9 ミックススムージー, #24 厳選初星ブレンド, #25, #25)
        row_specs = [
            (421, False, 1),   # #1 初星水 (280)
            (576, False, 12),  # #12 ブーストエキス (1110)
            (816, True, 9),    # #9 ミックススムージー (670) -> currently checked, should be unchecked!
            (947, False, 24),  # #24 厳選初星ブレンド (840)
            (1121, True, 25),  # #25 特製ハツボシエキス (1590) -> keep!
            (1337, False, 25), # #25 特製ハツボシエキス (1590) -> check!
        ]
        frame = _make_drink_checklist_frame([(cy, chk) for cy, chk, _ in row_specs], confirm_active=False, h=h, w=w)

        full_lines = [
            {"text": "Pドリンク所持上限", "bbox": [61, 97, 335, 127]},
            {"text": "Pドリンク所持数が上限に達しています。", "bbox": [55, 182, 482, 205]},
            {"text": "保持しておくドリンクを選んでください。", "bbox": [54, 218, 492, 241]},
            {"text": "受け取ったドリンク", "bbox": [62, 303, 337, 332]},
            {"text": "手持ちのドリンク", "bbox": [62, 698, 307, 727]},
            {"text": "残す", "bbox": [310, 1462, 410, 1497]},
            {"text": "あと2個選択", "bbox": [305, 1520, 416, 1538]},
        ]
        monkeypatch.setattr(
            reco.ocr,
            "recognize_array",
            lambda arr, *_a, **_kw: (
                {"text": " ".join(l["text"] for l in full_lines), "lines": full_lines}
                if getattr(arr, "shape", None) is not None and arr.shape[:2] == (h, w)
                else {"text": "", "lines": []}
            ),
        )

        def _fake_icon_match(_f, _x1, y1, _x2, y2):
            cy = (y1 + y2) // 2
            nearest = min(row_specs, key=lambda r: abs(r[0] - cy))
            return db.get_drink_by_id(nearest[2]), 0.94

        monkeypatch.setattr(reco, "_match_square_drink_slot_with_score", _fake_icon_match)

        obs = reco.recognize(frame, plan="logic")
        assert obs.scene_type == "card_reward"
        assert len(obs.options) == 7  # 6 drink rows + 1 残す button
        assert not any(o.get("name") == "受け取らない" for o in obs.options)
        rows_out = [o for o in obs.options if not o.get("is_keep_confirm")]
        confirm_out = next(o for o in obs.options if o.get("is_keep_confirm"))
        assert [r["drink_id"] for r in rows_out] == [1, 12, 9, 24, 25, 25]
        assert [r["is_checked"] for r in rows_out] == [False, False, True, False, True, False]
        assert [r["drink_section"] for r in rows_out] == ["received", "received", "held", "held", "held", "held"]
        assert confirm_out["name"] == "残す"
        assert confirm_out["keep_cap"] == 4
        assert confirm_out["remaining_to_select"] == 2
        assert confirm_out["confirm_active"] is False
        # Click boxes must stay clear of left `i` detail icon (x~135) and scrollbar (x~680)
        for r in rows_out:
            assert r["bbox"]["xmin"] >= 350 and r["bbox"]["xmax"] <= 660

        ag = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        )
        try:
            sim_opts = [dict(o) for o in obs.options]
            confirmed = False
            for _step in range(8):
                acts = [
                    LegalAction(
                        choice_id=int(o["choice_id"]),
                        action_type="pick_option",
                        description=f"{o['title']}: {o['description']}",
                        bbox=BoundingBox(**o["bbox"]),
                        payload=dict(o),
                    )
                    for o in sim_opts
                ]
                dec = ag.decide("", acts, obs=obs, p_idol_id=174)
                chosen = sim_opts[dec.choice_id]
                if chosen.get("is_keep_confirm"):
                    confirmed = True
                    break
                chosen["is_checked"] = not bool(chosen.get("is_checked"))
                chk_cnt = sum(1 for o in sim_opts if not o.get("is_keep_confirm") and o.get("is_checked"))
                rem = max(0, 4 - chk_cnt)
                for o in sim_opts:
                    o["remaining_to_select"] = rem
                    o["confirm_active"] = (rem == 0)

            assert confirmed is True
            assert ag._expecting_drink_discard is True
            kept_ids = sorted(int(o["drink_id"]) for o in sim_opts if not o.get("is_keep_confirm") and o.get("is_checked"))
            assert kept_ids == [12, 24, 25, 25]

            # Follow-up discard confirmation popup after clicking 残す must be confirmed, NOT cancelled!
            popup_obs = ScreenObservation(
                scene_type="popup",
                plan="logic",
                week=5,
                raw_text="選択していないPドリンクは破棄されます。よろしいですか？",
            )
            popup_acts = [
                LegalAction(
                    choice_id=0,
                    action_type="pick_option",
                    description="キャンセル",
                    bbox=BoundingBox(xmin=80, ymin=1000, xmax=320, ymax=1080),
                    payload={"name": "キャンセル"},
                ),
                LegalAction(
                    choice_id=1,
                    action_type="pick_option",
                    description="決定",
                    bbox=BoundingBox(xmin=380, ymin=1000, xmax=620, ymax=1080),
                    payload={"name": "決定"},
                ),
            ]
            dec_pop = ag.decide("", popup_acts, obs=popup_obs, p_idol_id=174)
            assert dec_pop.choice_id == 1
        finally:
            ag.close()
    finally:
        db.close()


def test_drink_keep_checklist_always_unchecks_banned_aojiru():
    """If banned #19 初星スペシャル青汁 is pre-checked when 4/4 are selected, agent must uncheck it before confirming."""
    db = GakumasDB("gakumas_library.db")
    try:
        ag = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        )
        try:
            obs = ScreenObservation(scene_type="card_reward", plan="logic", scenario_id="hif_honsen", week=5)
            rows = [
                (0, 19, True, "held", "初星スペシャル青汁"),
                (1, 25, True, "held", "特製ハツボシエキス"),
                (2, 25, True, "held", "特製ハツボシエキス"),
                (3, 12, True, "held", "ブーストエキス"),
                (4, 21, False, "received", "厳選初星ティー"),
            ]
            acts = [
                LegalAction(
                    choice_id=idx,
                    action_type="pick_option",
                    description=nm,
                    bbox=BoundingBox(xmin=400, ymin=400 + idx * 140, xmax=640, ymax=440 + idx * 140),
                    payload={
                        "choice_id": idx,
                        "drink_id": did,
                        "slot_idx": idx,
                        "is_drink_keep_checklist": True,
                        "is_checked": chk,
                        "drink_section": sec,
                        "keep_cap": 4,
                        "remaining_to_select": 0,
                        "confirm_active": True,
                        "name": f"保持饮料选项{idx + 1}",
                        "title": nm,
                    },
                )
                for idx, did, chk, sec, nm in rows
            ]
            acts.append(
                LegalAction(
                    choice_id=5,
                    action_type="pick_option",
                    description="残す",
                    bbox=BoundingBox(xmin=230, ymin=1433, xmax=489, ymax=1516),
                    payload={
                        "choice_id": 5,
                        "is_drink_keep_checklist": True,
                        "is_keep_confirm": True,
                        "keep_cap": 4,
                        "remaining_to_select": 0,
                        "confirm_active": True,
                        "name": "残す",
                    },
                )
            )
            dec = ag.decide("", acts, obs=obs, p_idol_id=163)
            assert dec.choice_id == 0  # MUST uncheck banned #19 青汁 instead of confirming 残す!
        finally:
            ag.close()
    finally:
        db.close()
