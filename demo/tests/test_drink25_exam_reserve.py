"""Unit tests for Drink #25 (特製ハツボシエキス) Exam 1 -> Exam 2 reservation rule."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import pytest

from demo.core.db import GakumasDB
from demo.schemas import BoundingBox, LegalAction, RecognizedCard, RecognizedDrink, ScreenObservation
from demo.sim.live_battle_planner import LiveBattlePlanner, LiveBattlePlannerConfig


@dataclass
class _StubTracker:
    p_idol_id: int = 31
    plan: str = "logic"
    scenario_id: str = "hif_honsen"
    produce_deck: List[int] = field(default_factory=lambda: [273, 772, 159, 137, 139, 97, 399, 153])
    idol_stats: Dict[str, int] = field(default_factory=lambda: {"dance": 2400, "vocal": 1800, "visual": 1400})
    equipped_p_items: List[dict] = field(default_factory=list)
    card_memory_hooks: Dict[int, dict] = field(default_factory=dict)
    card_customizations: Dict[int, dict] = field(default_factory=dict)
    memory_passives: List[dict] = field(default_factory=list)


def _make_obs(
    *,
    week: int,
    turns_remaining: int,
    drink_ids: List[int],
    card_ids: List[int],
    scenario_id: str = "hif_honsen",
    genki: int = 400,
    stamina: int = 30,
) -> ScreenObservation:
    cards = [
        RecognizedCard(
            card_id=cid,
            name=f"card_{cid}",
            bbox=BoundingBox(xmin=100 + i * 120, ymin=1200, xmax=210 + i * 120, ymax=1420),
            playable=True,
            visual_playable=True,
        )
        for i, cid in enumerate(card_ids)
    ]
    drinks = [
        RecognizedDrink(
            drink_id=did,
            name="特製ハツボシエキス" if did == 25 else f"drink_{did}",
            bbox=BoundingBox(xmin=20 + i * 90, ymin=1480, xmax=96 + i * 90, ymax=1560),
            playable=True,
        )
        for i, did in enumerate(drink_ids)
    ]
    return ScreenObservation(
        scene_type="battle_turn",
        scenario_id=scenario_id,
        plan="logic",
        week=week,
        total_weeks=9 if scenario_id == "hif_honsen" else 13,
        turn=1,
        turns_remaining=turns_remaining,
        stamina=stamina,
        max_stamina=44,
        genki=genki,
        score=10_000,
        buffs={"motivation": 60, "goodImpressionTurns": 12},
        cards=cards,
        drinks=drinks,
        week_activity="ダンス 4000%",
    )


def _make_legal_actions(obs: ScreenObservation) -> List[LegalAction]:
    acts: List[LegalAction] = []
    cid_idx = 0
    for c in obs.cards:
        acts.append(
            LegalAction(
                choice_id=cid_idx,
                action_type="play_card",
                description=f"打出卡牌: {c.name}",
                bbox=c.bbox,
                payload={"card_id": c.card_id, "name": c.name},
            )
        )
        cid_idx += 1
    for d in obs.drinks:
        acts.append(
            LegalAction(
                choice_id=cid_idx,
                action_type="use_drink",
                description=f"使用饮料: {d.name}",
                bbox=d.bbox,
                payload={"drink_id": d.drink_id, "name": d.name},
            )
        )
        cid_idx += 1
    acts.append(
        LegalAction(
            choice_id=cid_idx,
            action_type="end_turn",
            description="SKIP",
            bbox=BoundingBox(xmin=628, ymin=1064, xmax=702, ymax=1136),
            payload={"name": "SKIP"},
        )
    )
    return acts


def _make_planner(db: GakumasDB) -> LiveBattlePlanner:
    cfg = LiveBattlePlannerConfig(
        ppo_hidden_dim=32,
        ppo_episodes=16,
        ppo_episodes_per_update=8,
        ismcts_simulations=6,
        policy_cache_dir=None,
        async_pretrain_after_shop=False,
        reserve_drink25_for_second_exam=True,
    )
    return LiveBattlePlanner(db=db, cfg=cfg)


def test_exam1_with_two_drink25_reserves_one_and_blocks_last_bottle():
    db = GakumasDB("gakumas_library.db")
    try:
        planner = _make_planner(db)
        tracker = _StubTracker()

        # Enter W7 (H.I.F Exam 1, 9T) holding 2x #25 + 1x #18
        obs_start = _make_obs(
            week=7,
            turns_remaining=9,
            drink_ids=[25, 18, 25],
            card_ids=[159, 137, 139],
        )
        acts_start = _make_legal_actions(obs_start)
        planner.decide_battle_action(obs_start, acts_start, tracker=tracker)

        assert planner._battle_is_first_exam is True
        assert planner._battle_reserve_drink25_count == 1
        assert planner._battle_cfg is not None
        # Only 1 of the 2 bottles is exposed to the Exam 1 BattleConfig & simulator
        assert sum(1 for d in planner._battle_cfg.drinks if d.drink_id == 25) == 1
        assert planner._sim is not None
        assert planner._sim.count_active_retrigger_drinks() == 1
        assert planner._is_drink25_blocked_by_reserve(obs_start) is False

        # Mid-battle (rem=5, #772 せのびの魔法+ in hand): while 2 bottles remain, #25 -> #772 combo IS allowed
        obs_combo_ok = _make_obs(
            week=7,
            turns_remaining=5,
            drink_ids=[25, 25],
            card_ids=[772, 273, 652],
        )
        acts_combo_ok = _make_legal_actions(obs_combo_ok)
        cid_ok, _reason_ok, _ = planner.decide_battle_action(obs_combo_ok, acts_combo_ok, tracker=tracker)
        chosen_ok = next(a for a in acts_combo_ok if a.choice_id == cid_ok)
        assert chosen_ok.action_type == "use_drink"
        assert int((chosen_ok.payload or {}).get("drink_id") or 0) == 25

        # After drinking 1 bottle, only the final reserved #25 remains -> MUST NOT be used even with #772 in hand!
        obs_last_bottle = _make_obs(
            week=7,
            turns_remaining=5,
            drink_ids=[25],
            card_ids=[772, 273, 652],
        )
        acts_last = _make_legal_actions(obs_last_bottle)
        cid_last, _reason_last, _ = planner.decide_battle_action(obs_last_bottle, acts_last, tracker=tracker)
        chosen_last = next(a for a in acts_last if a.choice_id == cid_last)

        assert planner._sim.count_active_retrigger_drinks() == 0
        assert planner._is_drink25_blocked_by_reserve(obs_last_bottle) is True
        assert not (
            chosen_last.action_type == "use_drink"
            and int((chosen_last.payload or {}).get("drink_id") or 0) == 25
        )
    finally:
        db.close()


def test_exam1_with_single_drink25_does_not_reserve_and_can_combo():
    db = GakumasDB("gakumas_library.db")
    try:
        planner = _make_planner(db)
        tracker = _StubTracker()

        # Enter W7 (Exam 1) holding only 1x #25 -> rule only triggers when holding >=2 bottles
        obs_one = _make_obs(
            week=7,
            turns_remaining=5,
            drink_ids=[25],
            card_ids=[772, 273, 652],
        )
        acts_one = _make_legal_actions(obs_one)
        cid, _reason, _ = planner.decide_battle_action(obs_one, acts_one, tracker=tracker)
        chosen = next(a for a in acts_one if a.choice_id == cid)

        assert planner._battle_is_first_exam is True
        assert planner._battle_reserve_drink25_count == 0
        assert planner._sim is not None
        assert planner._sim.count_active_retrigger_drinks() == 1
        assert planner._is_drink25_blocked_by_reserve(obs_one) is False
        assert chosen.action_type == "use_drink"
        assert int((chosen.payload or {}).get("drink_id") or 0) == 25
    finally:
        db.close()


def test_exam2_week9_never_reserves_drink25():
    db = GakumasDB("gakumas_library.db")
    try:
        planner = _make_planner(db)
        tracker = _StubTracker()

        # Enter W9 (H.I.F Exam 2, 12T) with 2x #25 -> all bottles usable, nothing reserved
        obs_r2 = _make_obs(
            week=9,
            turns_remaining=12,
            drink_ids=[25, 18, 25],
            card_ids=[159, 137, 139],
        )
        acts_r2 = _make_legal_actions(obs_r2)
        planner.decide_battle_action(obs_r2, acts_r2, tracker=tracker)

        assert planner._battle_is_first_exam is False
        assert planner._battle_reserve_drink25_count == 0
        assert planner._battle_cfg is not None
        assert sum(1 for d in planner._battle_cfg.drinks if d.drink_id == 25) == 2
        assert planner._sim is not None
        assert planner._sim.count_active_retrigger_drinks() == 2

        # Down to the final #25 on W9 with #772 in window -> fires #25 combo immediately
        obs_r2_last = _make_obs(
            week=9,
            turns_remaining=5,
            drink_ids=[25],
            card_ids=[772, 273, 652],
        )
        acts_r2_last = _make_legal_actions(obs_r2_last)
        cid, _reason, _ = planner.decide_battle_action(obs_r2_last, acts_r2_last, tracker=tracker)
        chosen = next(a for a in acts_r2_last if a.choice_id == cid)

        assert planner._is_drink25_blocked_by_reserve(obs_r2_last) is False
        assert chosen.action_type == "use_drink"
        assert int((chosen.payload or {}).get("drink_id") or 0) == 25
    finally:
        db.close()


def test_exam1_reservation_persists_across_retrain_and_clears_on_reset_session():
    db = GakumasDB("gakumas_library.db")
    try:
        planner = _make_planner(db)
        tracker = _StubTracker()

        obs_w7_start = _make_obs(
            week=7,
            turns_remaining=9,
            drink_ids=[25, 25],
            card_ids=[159, 137, 139],
        )
        planner.decide_battle_action(obs_w7_start, _make_legal_actions(obs_w7_start), tracker=tracker)
        assert 7 in planner._reserved_drink25_weeks

        # Simulate battle reset mid-W7 (e.g. re-entering or re-training W7 after 1 bottle already consumed)
        planner.reset_battle()
        obs_w7_after = _make_obs(
            week=7,
            turns_remaining=5,
            drink_ids=[25],
            card_ids=[772, 273, 652],
        )
        acts_after = _make_legal_actions(obs_w7_after)
        cid, _reason, _ = planner.decide_battle_action(obs_w7_after, acts_after, tracker=tracker)
        chosen = next(a for a in acts_after if a.choice_id == cid)
        assert planner._battle_reserve_drink25_count == 1
        assert not (
            chosen.action_type == "use_drink"
            and int((chosen.payload or {}).get("drink_id") or 0) == 25
        )

        # Full session reset clears the remembered week for the next produce run
        planner.reset_session()
        assert not planner._reserved_drink25_weeks
    finally:
        db.close()


def test_exam1_with_three_drink25_allows_two_and_reserves_final_one():
    db = GakumasDB("gakumas_library.db")
    try:
        planner = _make_planner(db)
        tracker = _StubTracker()

        obs_three = _make_obs(
            week=7,
            turns_remaining=9,
            drink_ids=[25, 25, 25],
            card_ids=[159, 137, 139],
        )
        planner.decide_battle_action(obs_three, _make_legal_actions(obs_three), tracker=tracker)
        assert planner._battle_reserve_drink25_count == 1
        assert planner._sim is not None
        assert planner._sim.count_active_retrigger_drinks() == 2

        # Down to 2 bottles -> 1 bottle still usable
        obs_two = _make_obs(
            week=7,
            turns_remaining=5,
            drink_ids=[25, 25],
            card_ids=[772, 273, 652],
        )
        acts_two = _make_legal_actions(obs_two)
        cid2, _, _ = planner.decide_battle_action(obs_two, acts_two, tracker=tracker)
        assert planner._sim.count_active_retrigger_drinks() == 1
        assert acts_two[cid2].action_type == "use_drink"
        assert int((acts_two[cid2].payload or {}).get("drink_id") or 0) == 25

        # Down to final 1 bottle -> strictly reserved for Exam 2
        obs_one_left = _make_obs(
            week=7,
            turns_remaining=5,
            drink_ids=[25],
            card_ids=[772, 273, 652],
        )
        acts_one = _make_legal_actions(obs_one_left)
        cid1, _, _ = planner.decide_battle_action(obs_one_left, acts_one, tracker=tracker)
        assert planner._sim.count_active_retrigger_drinks() == 0
        assert not (
            acts_one[cid1].action_type == "use_drink"
            and int((acts_one[cid1].payload or {}).get("drink_id") or 0) == 25
        )
    finally:
        db.close()
