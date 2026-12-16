"""Deterministic regression tests for all non-signature skill card review fixes
(P0-1, P0-2, P0-3, P1-1..P1-6, P2-1..P2-3).
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.idol_guides import P_IDOL_GUIDE_REGISTRY
from demo.core.rules import has_immediate_card_uses_gain, summarize_dsl_actions
from demo.core.tracker import GameStateTracker
from demo.schemas import BoundingBox, LegalAction, RecognizedCard, ScreenObservation
from demo.sim.battle_simulator import (
    BattleConfig,
    CardConfig,
    CardInstance,
    HeadlessBattleSimulator,
    TurnMultiplierSpec,
    _make_card_config,
)
from demo.sim.ismcts import ISMCTSAgent, ISMCTSConfig
from demo.sim.live_battle_planner import (
    LiveBattlePlanner,
    LiveBattlePlannerConfig,
    build_live_battle_config,
)
from demo.sim.maskable_ppo import PolicyValueNet
from demo.sim.plan_rules import LogicBattleRules, SenseBattleRules
from demo.sim.rl_env import GakumasActionCodec, GakumasFeatureEncoder
from demo.vision.loadout_scanner import (
    _extract_text_customization_features,
    _normalize_ocr_effect_text,
    infer_card_customizations_from_scan,
)

DB_PATH = PROJECT_ROOT / "gakumas_library.db"
BBOX_0 = BoundingBox(xmin=0, ymin=0, xmax=100, ymax=100)


@pytest.fixture(scope="module")
def db() -> GakumasDB:
    inst = GakumasDB(str(DB_PATH))
    yield inst
    inst.close()


def _make_rec_card(db: GakumasDB, cid: int, *, playable: bool = True, visual_playable: Optional[bool] = None) -> RecognizedCard:
    row = db.get_card_by_id(cid)
    assert row is not None, f"Card #{cid} missing from DB"
    return RecognizedCard(
        card_id=cid,
        name=str(row["name"]),
        upgraded=bool(row.get("upgraded")),
        playable=playable,
        visual_playable=visual_playable,
        bbox=BBOX_0,
        type=str(row.get("type") or "active"),
        rarity=str(row.get("rarity") or "R"),
    )


def _make_play_action(db: GakumasDB, choice_id: int, cid: int) -> LegalAction:
    row = db.get_card_by_id(cid)
    assert row is not None, f"Card #{cid} missing from DB"
    return LegalAction(
        choice_id=choice_id,
        action_type="play_card",
        description=f"打出《{row['name']}》(#{cid})",
        bbox=BBOX_0,
        payload={"card_id": cid, "base_id": int(row.get("base_id") or cid)},
    )


def _make_end_turn_action(choice_id: int) -> LegalAction:
    return LegalAction(
        choice_id=choice_id,
        action_type="end_turn",
        description="跳过回合 (SKIP)",
        bbox=BBOX_0,
        payload={},
    )


# ---------------------------------------------------------------------------
# P0-1: loadout_scanner KeyError: 'score' on score_hits-diff cards
# ---------------------------------------------------------------------------


def test_p0_1_scanner_score_hits_no_keyerror(db: GakumasDB) -> None:
    """P0-1: Customization inference never raises KeyError on score_hits-diff cards (badge False & True)."""
    named_ids = (163, 113, 105, 57, 247, 453, 705, 707, 752)
    for cid in named_ids:
        row = db.get_card_by_id(cid)
        assert row is not None
        base_desc = str(row.get("description") or "")
        for badge in (False, True):
            res_base = infer_card_customizations_from_scan(
                db, row, base_desc, badge_detected=badge, badge_count=(1 if badge else None)
            )
            assert isinstance(res_base, dict)
            if not badge:
                assert res_base == {}, f"Card #{cid} base desc false positive: {res_base}"
            # Also exercise obs['score_hits'] > 0 branch directly
            res_score = infer_card_customizations_from_scan(
                db,
                row,
                base_desc + "\nパラメータ+6",
                badge_detected=badge,
                badge_count=(1 if badge else None),
            )
            assert isinstance(res_score, dict)

    # Confirm #163 (国民的アイドル+, avail=[26, 3]) accurately infers CUST#3 when パラメータ+6 appears
    row163 = db.get_card_by_id(163)
    assert row163 is not None
    inferred_163 = infer_card_customizations_from_scan(
        db,
        row163,
        str(row163["description"] or "") + "\nパラメータ+6",
        badge_detected=False,
    )
    assert inferred_163.get("levels") == {"3": 1}

    # Sweep ALL non-signature upgraded cards with customizations to guarantee 0 crashes DB-wide
    rows = db.connection.execute(
        "SELECT id FROM cards WHERE is_signature=0 AND upgraded=1 AND available_customization_ids_json != '[]' ORDER BY id"
    ).fetchall()
    assert len(rows) >= 100
    for r in rows:
        row = db.get_card_by_id(int(r["id"]))
        assert row is not None
        desc = str(row.get("description") or "")
        for badge in (False, True):
            out = infer_card_customizations_from_scan(db, row, desc, badge_detected=badge)
            assert isinstance(out, dict)


# ---------------------------------------------------------------------------
# P0-2: exchangeHand cards are never dominating free cards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exch_cid", [160, 161, 474, 475, 823, 824])
def test_p0_2_exchange_hand_not_dominating_free_card(db: GakumasDB, exch_cid: int) -> None:
    """P0-2: exchangeHand cards (#160/#161, #474/#475, #823/#824) must NOT dominate or prune #782 at rem=1."""
    cfg = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=163,
        deck_card_ids=[exch_cid, 782, 137, 137, 137],
        equipped_p_items=[],
        total_turns=8,
        stamina=40,
        max_stamina=40,
    )
    sim = HeadlessBattleSimulator(cfg, db=db, seed=1)
    exch_inst = next(c for c in sim._all_instances.values() if c.cfg.card_id == exch_cid)
    c782 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 782)
    sim.hand = [exch_inst, c782]
    sim.turns_remaining = 1
    sim.card_uses_remaining = 1
    sim.genki = 20
    sim.consumed_genki = 30
    sim.stamina = 40

    assert exch_inst.cfg._has_exchange_hand is True
    assert sim.is_free_action_card(exch_inst) is True
    assert sim.is_safe_dominating_free_card(exch_inst) is False

    codec = GakumasActionCodec(cfg)
    mask, amap = codec.legal_mask_and_map(sim, prune_dominated=True)
    legal_cids = {
        sim.hand[idx].cfg.card_id for aid, (k, idx) in amap.items() if mask[aid] and k == "card"
    }
    assert 782 in legal_cids, f"exchangeHand card #{exch_cid} illegally pruned #782 at rem=1"
    assert exch_cid in legal_cids


# ---------------------------------------------------------------------------
# P0-3: Conditional cardUsesRemaining+=1 (#508/#509, #626/#627) + rules API
# ---------------------------------------------------------------------------


def test_p0_3_conditional_card_uses_remaining_and_rules(db: GakumasDB) -> None:
    """P0-3: Conditional `cardUsesRemaining+=1` evaluates post-cost snapshot accurately; rules API supports include_conditional."""
    # 1. Simulator checks: #627 at HP=20/40 (post-cost 19 < 20) & #508/#509 at GI=0 & #626 at HP=10/40
    cfg = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=163,
        deck_card_ids=[508, 509, 626, 627, 782],
        equipped_p_items=[],
        total_turns=8,
        stamina=40,
        max_stamina=40,
    )
    sim = HeadlessBattleSimulator(cfg, db=db, seed=1)
    by_cid = {c.cfg.card_id: c for c in sim._all_instances.values()}
    c508, c509, c626, c627, c782 = by_cid[508], by_cid[509], by_cid[626], by_cid[627], by_cid[782]
    codec = GakumasActionCodec(cfg)

    for rem in (1, 2):
        # #627 at HP=20/40: stamina-=1 -> post-cost 19 < 20 (maxStamina*0.5) => NOT free, NOT dominating
        sim.turns_remaining = rem
        sim.stamina = 20
        sim.max_stamina = 40
        sim.genki = 20
        sim.consumed_genki = 25
        sim.card_uses_remaining = 1
        sim.hand = [c627, c782]
        assert sim.is_free_action_card(c627) is False
        assert sim.is_safe_dominating_free_card(c627) is False
        if rem == 1:
            assert sim.count_playable_non_free_cards() == 2
            mask, amap = codec.legal_mask_and_map(sim, prune_dominated=True)
            legal_cids = {sim.hand[idx].cfg.card_id for aid, (k, idx) in amap.items() if mask[aid] and k == "card"}
            assert {627, 782}.issubset(legal_cids)
        else:
            # #782 requires turnsRemaining==1 so only #627 is playable (and non-free)
            assert sim.count_playable_non_free_cards() == 1

        # #627 at HP=21/40: post-cost 20 >= 20 => free; under doubleCostTurns=1 post-cost 19 < 20 => NOT free
        sim.stamina = 21
        assert sim.is_free_action_card(c627) is True
        sim.buffs["doubleCostTurns"] = 1
        assert sim.is_free_action_card(c627) is False
        sim.buffs["doubleCostTurns"] = 0

        # #627 at HP=20/40 with runtime owner.growth["g.typedCost"]=1 -> cost 0 -> post-cost 20 >= 20 => free
        sim.stamina = 20
        c627.growth["g.typedCost"] = 1.0
        assert sim.is_free_action_card(c627) is True
        c627.growth.clear()

        # #626 at HP=10/40 alongside #782
        sim.stamina = 10
        sim.hand = [c626, c782]
        assert sim.is_free_action_card(c626) is False
        assert sim.is_safe_dominating_free_card(c626) is False
        if rem == 1:
            mask, amap = codec.legal_mask_and_map(sim, prune_dominated=True)
            legal_cids = {sim.hand[idx].cfg.card_id for aid, (k, idx) in amap.items() if mask[aid] and k == "card"}
            assert {626, 782}.issubset(legal_cids)

        # #508/#509 at GI=0 (and GI=8, pre-action < 10) alongside #782
        sim.stamina = 40
        for c_harm in (c508, c509):
            sim.hand = [c_harm, c782]
            for gi_val in (0, 8):
                sim.buffs["goodImpressionTurns"] = gi_val
                assert sim.is_free_action_card(c_harm) is False
                assert sim.is_safe_dominating_free_card(c_harm) is False
            if rem == 1:
                sim.buffs["goodImpressionTurns"] = 0
                mask, amap = codec.legal_mask_and_map(sim, prune_dominated=True)
                legal_cids = {sim.hand[idx].cfg.card_id for aid, (k, idx) in amap.items() if mask[aid] and k == "card"}
                assert {c_harm.cfg.card_id, 782}.issubset(legal_cids)
            sim.buffs["goodImpressionTurns"] = 10
            assert sim.is_free_action_card(c_harm) is True

    # 2. rules.has_immediate_card_uses_gain(..., include_conditional=...)
    def _check_rule(cid: int, *, exp_inc: bool, exp_uncond: bool) -> None:
        row = db.get_card_by_id(cid)
        assert row is not None
        dsl = str(row.get("dsl_actions") or "")
        pe = json.loads(row.get("parsed_effects_json") or "{}")
        assert has_immediate_card_uses_gain(dsl, pe, include_conditional=True) is exp_inc
        assert has_immediate_card_uses_gain(dsl, pe, include_conditional=False) is exp_uncond
        assert has_immediate_card_uses_gain(dsl, None, include_conditional=True) is exp_inc
        assert has_immediate_card_uses_gain(dsl, None, include_conditional=False) is exp_uncond

    # Delayed at:turn / at:startOfTurn -> always False
    for cid in (598, 599, 720):
        _check_rule(cid, exp_inc=False, exp_uncond=False)
    # Conditional immediate -> True iff include_conditional=True
    for cid in (508, 509, 626, 627):
        _check_rule(cid, exp_inc=True, exp_uncond=False)
    # Unconditional immediate -> True for both
    for cid in (162, 163, 170, 171, 584, 585, 723):
        _check_rule(cid, exp_inc=True, exp_uncond=True)


# ---------------------------------------------------------------------------
# P1-1: #723 王者の風格 unblocked across plan_rules, simulator, and planner
# ---------------------------------------------------------------------------


def test_p1_1_723_ouja_no_fukaku_unblocked(db: GakumasDB) -> None:
    """P1-1: #723 is NOT held as timed score buff; voluntary SKIP is allowed when turnSkipped trigger is live."""
    cfg = build_live_battle_config(
        db=db,
        plan="sense",
        p_idol_id=144,
        deck_card_ids=[723, 776, 55, 57, 105, 113, 23],
        equipped_p_items=[],
        total_turns=8,
        stamina=40,
        max_stamina=40,
    )
    sim = HeadlessBattleSimulator(cfg, db=db, seed=1)
    by_cid = {c.cfg.card_id: c for c in sim._all_instances.values()}
    c723, c776, c55, c23 = by_cid[723], by_cid[776], by_cid[55], by_cid[23]

    # 1. SenseBattleRules & LiveBattlePlanner timed score buff classification
    sense_rules = SenseBattleRules()
    assert sense_rules.is_timed_score_buff_card(c723.cfg) is False
    assert sense_rules.is_timed_score_buff_card(c776.cfg) is True

    planner = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig(ppo_episodes=1))
    assert planner._is_timed_score_buff_card_id(723) is False
    assert planner._is_timed_score_buff_card_id(776) is True

    # 2. Play #723 -> turnSkipped trigger is live; should_prune_blank_end_turn returns False at rem>=2
    sim.hand = [c723, c55, c23]
    sim.draw_pile = [by_cid[57], by_cid[105], by_cid[113], by_cid[776]]
    sim.discard_pile = []
    sim.genki = 10
    sim.stamina = 35
    sim.turns_remaining = 6
    sim.card_uses_remaining = 1

    assert sim.has_active_turn_skipped_trigger() is False
    assert sim.should_prune_blank_end_turn(has_non_trouble_card=True, has_trouble_card=True, stamina=35, turns_remaining=6) is True

    sim.play_card(0)  # play #723 (free action -> still same turn, trigger armed)
    assert sim.has_active_turn_skipped_trigger() is True
    assert sim.should_prune_blank_end_turn(has_non_trouble_card=True, has_trouble_card=True, stamina=35, turns_remaining=6) is False
    assert sim.is_trouble_exile_mandatory(turns_remaining=6) is False
    # At rem=1, blank end_turn must still be pruned (no skipping on final turn)
    assert sim.should_prune_blank_end_turn(has_non_trouble_card=True, has_trouble_card=True, stamina=35, turns_remaining=1) is True

    codec = GakumasActionCodec(cfg)
    mask, amap = codec.legal_mask_and_map(sim, prune_dominated=True)
    assert bool(mask[codec.end_turn_action_id]) is True

    # 3. LiveBattlePlanner [Anti-SKIP override] preserves intentional SKIP when #723 trigger is live,
    #    and DOES override SKIP when trigger is absent!
    enc = GakumasFeatureEncoder(codec)
    net = PolicyValueNet(obs_dim=enc.obs_dim, num_actions=codec.num_actions, hidden_dim=32, seed=1)

    class _AlwaysSkipISMCTS:
        cfg = ISMCTSConfig(num_simulations=4)

        def select_action(self, sim_arg, rng_arg, *, allowed_root_actions=None):
            return codec.end_turn_action_id, {
                "best_q_score": 5000.0,
                "visits": 4,
                "top_actions": [("END_TURN", 4, 5000.0)],
            }

    planner._battle_cfg = cfg
    planner._sim = sim.clone(keep_logs=False)
    planner._codec = codec
    planner._encoder = enc
    planner._net = net
    planner._ismcts = _AlwaysSkipISMCTS()  # type: ignore[assignment]
    planner._battle_initial_turns = 8
    planner._is_new_battle = lambda obs, tracker=None: False  # type: ignore[method-assign]

    obs_skip = ScreenObservation(
        scene_type="battle_turn",
        plan="sense",
        turn=1,
        turns_remaining=6,
        stamina=35,
        max_stamina=40,
        genki=10,
        card_uses_remaining=1,
        cards=[_make_rec_card(db, 55), _make_rec_card(db, 23)],
    )
    legal_acts = [_make_play_action(db, 1, 55), _make_play_action(db, 2, 23), _make_end_turn_action(3)]

    # Trigger active -> preserves intentional SKIP (choice_id=3) without [Anti-SKIP override]
    assert planner._has_active_turn_skip_trigger() is True
    cid_with_tr, reason_with_tr, _ = planner.decide_battle_action(obs_skip, legal_acts)
    assert cid_with_tr == 3, f"Expected intentional SKIP preserved for #723, got choice={cid_with_tr} ({reason_with_tr})"
    assert "[Anti-SKIP override]" not in reason_with_tr

    # Clear turnSkipped trigger -> [Anti-SKIP override] must now override SKIP to playable card #55 (choice_id=1)
    planner._sim.triggers.clear()
    assert planner._has_active_turn_skip_trigger() is False
    cid_no_tr, reason_no_tr, _ = planner.decide_battle_action(obs_skip, legal_acts)
    assert cid_no_tr == 1, f"Expected Anti-SKIP override to play #55, got choice={cid_no_tr} ({reason_no_tr})"
    assert "[Anti-SKIP override]" in reason_no_tr

    # 4. Actually executing SKIP in sim fires #723's turnSkipped reward next turn (+110% score, +1 use, +2 draw)
    sim.step("end_turn", -1)
    assert any(abs(v - 1.1) < 1e-6 for v, _t, *_ in sim.timed_score_buffs)
    assert sim.card_uses_remaining == 2
    assert len(sim.hand) == 5
    # Verify an exhausted limit=1 turnSkipped trigger is NOT considered active
    for tr in sim.triggers:
        if tr.phase == "turnSkipped":
            tr.limit = 1
            tr.triggers_count = 1
    assert sim.has_active_turn_skipped_trigger() is False
    assert sim.should_prune_blank_end_turn(has_non_trouble_card=True, has_trouble_card=False, stamina=35, turns_remaining=5) is True


# ---------------------------------------------------------------------------
# P1-2: #474/#475 練習再開！(+) notify_action_executed has_draw & no false turn advance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("card_id", [474, 475])
def test_p1_2_474_475_exchange_hand_no_false_turn_advance(db: GakumasDB, card_id: int) -> None:
    """P1-2: Playing #474/#475 sets has_draw=True and _sync_sim_to_observation does NOT advance turn or decay timed_score_buffs."""
    cfg = build_live_battle_config(
        db=db,
        plan="sense",
        p_idol_id=144,
        deck_card_ids=[card_id, 55, 57, 105, 113, 163],
        equipped_p_items=[],
        total_turns=10,
        stamina=40,
        max_stamina=40,
    )
    sim = HeadlessBattleSimulator(cfg, db=db, seed=1)
    by_cid = {c.cfg.card_id: c for c in sim._all_instances.values()}
    sim.hand = [by_cid[card_id], by_cid[55], by_cid[57]]
    sim.draw_pile = [by_cid[105], by_cid[113], by_cid[163]]
    sim.discard_pile = []
    sim.turn = 1
    sim.turns_elapsed = 0
    sim.turns_remaining = 10
    sim.card_uses_remaining = 1
    sim.genki = 10
    # Seed a timed_score_buff with TTL=2 to confirm it does NOT falsely decay on same-turn hand replacement
    sim.timed_score_buffs = [(0.5, 2, False)]

    planner = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig(ppo_episodes=1))
    planner._battle_cfg = cfg
    planner._sim = sim
    planner._battle_initial_turns = 10
    planner._last_turns_remaining = 10

    planner.notify_action_executed(_make_play_action(db, 1, card_id))
    assert planner._pending_step_feedback is not None
    assert planner._pending_step_feedback["has_draw"] is True
    assert planner._pending_step_feedback["sim_advanced_turn"] is False

    # Next observation is still T1 (turns_remaining=10) with completely replaced 3-card hand
    obs_after = ScreenObservation(
        scene_type="battle_turn",
        plan="sense",
        turn=1,
        turns_remaining=10,
        stamina=40,
        max_stamina=40,
        genki=7,
        card_uses_remaining=1,
        cards=[_make_rec_card(db, 105), _make_rec_card(db, 113), _make_rec_card(db, 163)],
    )
    planner._sync_sim_to_observation(obs_after, [_make_play_action(db, 1, 105)])

    assert planner._sim.turn == 1
    assert planner._sim.turns_remaining == 10
    assert planner._sim.timed_score_buffs == [(0.5, 2, False)]


# ---------------------------------------------------------------------------
# P1-3: #246/#247 花萌ゆ季節(+) codec exposure + order invariance + tracker no deck pollution
# ---------------------------------------------------------------------------


def test_p1_3_246_247_random_upgraded_card_codec_and_tracker(db: GakumasDB) -> None:
    """P1-3: #246/#247 spawned card is exposed & playable via GakumasActionCodec (SCALAR_DIMS==158, order-invariant)
    and GameStateTracker.sync_observed_hand never pollutes produce_deck.
    """
    assert GakumasFeatureEncoder.SCALAR_DIMS == 162

    # 1. Deck WITHOUT addRandomUpgraded keeps 0 dynamic card slots
    cfg_plain = build_live_battle_config(
        db=db, plan="logic", p_idol_id=163, deck_card_ids=[137, 171, 782], equipped_p_items=[], total_turns=8
    )
    codec_plain = GakumasActionCodec(cfg_plain)
    assert codec_plain.dynamic_card_slots == []

    # 2. Deck WITH #247 reserves 5 semantic dynamic slots and exposes spawned card
    cfg_gen = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=163,
        deck_card_ids=[247, 137, 137, 137, 782],
        equipped_p_items=[],
        total_turns=8,
        stamina=40,
        max_stamina=40,
    )
    codec = GakumasActionCodec(cfg_gen)
    enc = GakumasFeatureEncoder(codec)
    assert len(codec.dynamic_card_slots) == 5

    sim = HeadlessBattleSimulator(cfg_gen, db=db, seed=42)
    c247 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 247)
    others = [c for c in sim._all_instances.values() if c.cfg.card_id != 247]
    sim.hand = [c247]
    sim.draw_pile = list(others)
    sim.discard_pile = []
    sim.genki = 30
    sim.stamina = 40
    sim.buffs["goodImpressionTurns"] = 10
    sim.buffs["motivation"] = 10
    sim.card_uses_remaining = 1

    # Draw-pile order invariance check before & after spawn
    obs_before_1 = enc.encode(sim)
    sim.draw_pile.reverse()
    obs_before_2 = enc.encode(sim)
    sim.draw_pile.reverse()
    assert np.allclose(obs_before_1, obs_before_2)

    sim.play_card(0)
    assert len(sim.hand) == 1, "Playing #247 should spawn 1 upgraded card into hand"
    spawned = sim.hand[0]
    assert spawned.cfg.upgraded is True

    # Ensure spawned card is playable regardless of random card's resource requirement
    sim.genki = 50
    sim.stamina = 40
    sim.buffs["goodImpressionTurns"] = 20
    sim.buffs["motivation"] = 20
    sim.buffs["goodConditionTurns"] = 20
    sim.buffs["concentration"] = 20
    sim.card_uses_remaining = 1

    obs_after_1 = enc.encode(sim)
    sim.draw_pile.reverse()
    obs_after_2 = enc.encode(sim)
    sim.draw_pile.reverse()
    assert np.allclose(obs_after_1, obs_after_2)

    assert sim.can_play_card(spawned) is True
    mask, amap = codec.legal_mask_and_map(sim, prune_dominated=False)
    spawned_aids = [aid for aid, (k, idx) in amap.items() if mask[aid] and k == "card" and idx == 0]
    assert len(spawned_aids) == 1, f"Spawned card #{spawned.cfg.card_id} not exposed by legal_mask_and_map"

    # Actually play the spawned card through the codec action mapping
    kind, idx = amap[spawned_aids[0]]
    cards_before = sim.cards_used
    sim.step(kind, idx)
    assert sim.cards_used == cards_before + 1

    # Collision spill: two distinct unslotted mental cards in hand simultaneously must BOTH get distinct legal action slots
    sim.card_uses_remaining = 1
    sim.genki = 50
    sim.stamina = 40
    unslotted_a = CardInstance(uid=90001, cfg=_make_card_config(db, 105))
    unslotted_b = CardInstance(uid=90002, cfg=_make_card_config(db, 113))
    sim.hand = [unslotted_a, unslotted_b]
    mask_col, amap_col = codec.legal_mask_and_map(sim, prune_dominated=False)
    exposed_hidxs = {idx for aid, (k, idx) in amap_col.items() if mask_col[aid] and k == "card"}
    assert exposed_hidxs == {0, 1}, f"Dynamic slot collision dropped a spawned card: {amap_col}"

    # 3. Tracker: sync_observed_hand must NOT permanently pollute produce_deck after playing #247 (or #246)
    for gen_cid in (246, 247):
        tr = GameStateTracker(plan="logic", p_idol_id=163)
        tr.produce_deck = [gen_cid, 137, 137, 171, 782]
        orig_deck = list(tr.produce_deck)
        tr.start_new_battle(db=db)
        tr.sync_observed_hand([_make_rec_card(db, c) for c in (gen_cid, 137, 171)], db=db, turn=1, turns_remaining=8)
        tr.record_card_play(gen_cid, db=db)
        assert tr.battle_pending_random_hand_cards == 1

        # Observe temporary random upgraded card #105 (not in produce_deck)
        tr.sync_observed_hand([_make_rec_card(db, c) for c in (137, 171, 105)], db=db, turn=1, turns_remaining=8)
        assert tr.battle_pending_random_hand_cards == 0
        assert 105 in tr.battle_hand
        assert 105 in tr.battle_generated_cards
        assert 105 not in tr.produce_deck
        assert tr.produce_deck == orig_deck

        # Next battle clears battle-generated state and keeps produce_deck pristine
        tr.start_new_battle(db=db)
        assert tr.battle_pending_random_hand_cards == 0
        assert tr.battle_generated_cards == []
        assert tr.produce_deck == orig_deck

    # Control: when NO random-generator card was played (pending == 0), a legitimate missing card still syncs to produce_deck
    tr_ctl = GameStateTracker(plan="logic", p_idol_id=163)
    tr_ctl.produce_deck = [137, 171]
    tr_ctl.start_new_battle(db=db)
    tr_ctl.sync_observed_hand([_make_rec_card(db, c) for c in (137, 171, 105)], db=db, turn=1, turns_remaining=8)
    assert 105 in tr_ctl.produce_deck


# ---------------------------------------------------------------------------
# P1-4 (all 5 tracker bugs): a, b, c, d, e
# ---------------------------------------------------------------------------


def test_p1_4a_tracker_152_153_genki_zero_reconcile(db: GakumasDB) -> None:
    """P1-4(a): #152/#153 sets genki=0 and reconcile_live_battle_state keeps obs.genki == 0."""
    for cid in (152, 153):
        tr = GameStateTracker(plan="logic", p_idol_id=163)
        tr.produce_deck = [cid, 137, 171]
        tr.start_new_battle(db=db)
        tr.stamina = 40
        tr.genki = 25

        tr.record_card_play(cid, db=db)
        assert tr.genki == 0
        assert tr._last_card_zeroed_genki is True

        obs = ScreenObservation(
            scene_type="battle_turn", plan="logic", turn=1, turns_remaining=8, stamina=39, max_stamina=40, genki=0
        )
        tr.reconcile_live_battle_state(obs)
        assert obs.genki == 0
        assert tr.genki == 0

        # Subsequent positive genki gain clears the flag normally
        tr.record_card_play(99911, limit_count=None, dsl_actions="genki+=5")
        assert tr.genki == 5
        assert tr._last_card_zeroed_genki is False


def test_p1_4b_tracker_725_gi_effect_buff_not_stack_gain(db: GakumasDB) -> None:
    """P1-4(b): #725 setGoodImpressionTurnsEffectBuff does NOT multiply GI stack gain; only gain buff does."""
    tr = GameStateTracker(plan="logic", p_idol_id=163)
    tr.produce_deck = [725, 137]
    tr.start_new_battle(db=db)
    tr.buffs["goodImpressionTurns"] = 6
    tr.genki = 20

    tr.record_card_play(725, db=db)
    assert tr.good_impression_effect_buff == pytest.approx(1.0)
    assert tr.buffs["goodImpressionTurns"] == 6

    # Card & drink GI stack gain must NOT be multiplied by good_impression_effect_buff
    tr.record_card_play(99921, limit_count=None, dsl_actions="goodImpressionTurns+=3")
    assert tr.buffs["goodImpressionTurns"] == 9  # 6 + 3 (NOT 6 + 6)
    tr.record_drink_use(99922, dsl_actions="goodImpressionTurns+=3")
    assert tr.buffs["goodImpressionTurns"] == 12  # 9 + 3 (NOT 9 + 6)

    # Actual good_impression_gain_buff DOES multiply GI stack gain
    tr.record_card_play(99923, limit_count=None, dsl_actions="setGoodImpressionTurnsBuff(0.5,3)")
    assert tr.good_impression_gain_buff == pytest.approx(0.5)
    assert tr.good_impression_gain_buff_turns == 3
    tr.record_card_play(99924, limit_count=None, dsl_actions="goodImpressionTurns+=3")
    assert tr.buffs["goodImpressionTurns"] == 17  # 12 + ceil(3 * 1.5) = 17


def test_p1_4c_tracker_170_171_turns_remaining_increase_no_fake_turn_end(db: GakumasDB) -> None:
    """P1-4(c): #170/#171 increasing turns_remaining (5 -> 6) must NOT trigger fake turn end / discard hand."""
    for star_cid in (170, 171):
        tr = GameStateTracker(plan="logic", p_idol_id=163)
        tr.produce_deck = [star_cid, 137, 782, 105, 55]
        tr.start_new_battle(db=db)
        tr.buffs["goodImpressionTurns"] = 10
        tr.turns_remaining = 5

        tr.sync_observed_hand([_make_rec_card(db, c) for c in (star_cid, 137, 782)], db=db, turn=3, turns_remaining=5)
        assert tr.battle_hand == [star_cid, 137, 782]
        assert tr.battle_discard_pile == []

        tr.record_card_play(star_cid, db=db)
        assert tr.turns_remaining == 6
        assert star_cid in tr.battle_exhaust_pile

        # Same turn, turns_remaining rose 5 -> 6 (extra turn granted); #137 and #782 remain in hand!
        next_hand = [137, 782, 105] if star_cid == 171 else [137, 782]
        tr.sync_observed_hand([_make_rec_card(db, c) for c in next_hand], db=db, turn=3, turns_remaining=6)
        assert tr._battle_tracked_turns_remaining == 6
        assert tr.battle_hand == next_hand
        assert 137 not in tr.battle_discard_pile
        assert 782 not in tr.battle_discard_pile

        # True next turn (turns_remaining drops 6 -> 5) DOES discard unplayed hand
        tr.sync_observed_hand([_make_rec_card(db, 55)], db=db, turn=4, turns_remaining=5)
        assert 137 in tr.battle_discard_pile
        assert 782 in tr.battle_discard_pile


def test_p1_4d_tracker_card_uses_remaining_accuracy(db: GakumasDB) -> None:
    """P1-4(d): #598/#599, #720, #508, #626 accurately update tracker.card_uses_remaining."""
    # Delayed at:turn / at:startOfTurn (#598, #599, #720) -> MUST consume 1 use (1 -> 0)
    for delayed_cid in (598, 599, 720):
        tr = GameStateTracker(plan="sense")
        tr.start_new_battle(db=db)
        tr.stamina = 40
        tr.buffs["goodConditionTurns"] = 10
        tr.card_uses_remaining = 1
        tr.record_card_play(delayed_cid, db=db)
        assert tr.card_uses_remaining == 0, f"Delayed card #{delayed_cid} falsely kept card_uses_remaining"

    # #508: conditional goodImpressionTurns>=10
    tr508 = GameStateTracker(plan="logic")
    tr508.start_new_battle(db=db)
    tr508.buffs["goodImpressionTurns"] = 0
    tr508.card_uses_remaining = 1
    tr508.record_card_play(508, db=db)
    assert tr508.card_uses_remaining == 0

    tr508.buffs["goodImpressionTurns"] = 10
    tr508.card_uses_remaining = 1
    tr508.record_card_play(508, db=db)
    assert tr508.card_uses_remaining == 1

    # #626: stamina-=1; if:stamina>=maxStamina*0.5 -> post-cost check
    tr626 = GameStateTracker(plan="logic")
    tr626.start_new_battle(db=db)
    tr626.max_stamina = 40
    tr626.stamina = 20  # post-cost 19 < 20
    tr626.card_uses_remaining = 1
    tr626.record_card_play(626, db=db)
    assert tr626.card_uses_remaining == 0

    tr626.stamina = 21  # post-cost 20 >= 20
    tr626.card_uses_remaining = 1
    tr626.record_card_play(626, db=db)
    assert tr626.card_uses_remaining == 1


def test_p1_4e_tracker_nullify_cost_stamina_modifiers_and_trouble_exile(db: GakumasDB) -> None:
    """P1-4(e): #608/#609 nullifyCostCards, stamina-= half/double/nullify modifiers, and #584/#585 trouble removal."""
    # 1. #608/#609 grants nullifyCostCards+=1 and waives next stamina-= / cost-= card
    for cid in (608, 609):
        tr = GameStateTracker(plan="logic")
        tr.start_new_battle(db=db)
        tr.stamina = 40
        tr.genki = 10
        tr.record_card_play(cid, db=db)
        assert tr.buffs.get("nullifyCostCards", 0) == 1
        st_before = tr.stamina
        tr.record_card_play(99931, limit_count=None, dsl_cost="stamina-=5", dsl_actions="")
        assert tr.stamina == st_before
        assert tr.buffs.get("nullifyCostCards", 0) == 0

    # 2. stamina-= respects halfCostTurns and doubleCostTurns
    tr_mod = GameStateTracker(plan="logic")
    tr_mod.start_new_battle(db=db)
    tr_mod.stamina = 40
    tr_mod.buffs["halfCostTurns"] = 1
    tr_mod.record_card_play(99932, limit_count=None, dsl_cost="stamina-=5", dsl_actions="")
    assert tr_mod.stamina == 37  # 40 - ceil(5 * 0.5) = 37

    tr_mod.buffs["halfCostTurns"] = 0
    tr_mod.buffs["doubleCostTurns"] = 1
    tr_mod.record_card_play(99933, limit_count=None, dsl_cost="stamina-=5", dsl_actions="")
    assert tr_mod.stamina == 27  # 37 - 10 = 27

    # 3. #584/#585 removeRandom[trouble & (deck | discarded)] moves #23 into battle_exhaust_pile
    for rm_cid, zone_name in ((584, "draw"), (585, "discard")):
        tr_rm = GameStateTracker(plan="logic")
        tr_rm.produce_deck = [rm_cid, 23, 137]
        tr_rm.start_new_battle(db=db)
        tr_rm.genki = 20
        tr_rm.battle_hand = [rm_cid]
        if zone_name == "draw":
            tr_rm.battle_draw_pile = [23, 137]
            tr_rm.battle_discard_pile = []
        else:
            tr_rm.battle_draw_pile = [137]
            tr_rm.battle_discard_pile = [23]
        tr_rm.battle_exhaust_pile = []

        tr_rm.record_card_play(rm_cid, db=db)
        assert 23 in tr_rm.battle_exhaust_pile
        assert 23 not in tr_rm.battle_draw_pile
        assert 23 not in tr_rm.battle_discard_pile


# ---------------------------------------------------------------------------
# P1-5: loadout_scanner detects CUST#39 (upgradeHand1) without false positives
# ---------------------------------------------------------------------------


def test_p1_5_scanner_cust39_upgrade_hand(db: GakumasDB) -> None:
    """P1-5: Scanner detects CUST#39 on #87, #117, #171, #609, #802 with zero false positive on #816."""
    cust39_ids = (87, 117, 171, 609, 802)
    phrasings = (
        "\n手札にあるスキルカードをレッスン中強化",
        "\nレッスン中強化",
    )
    for cid in cust39_ids:
        row = db.get_card_by_id(cid)
        assert row is not None
        base_desc = str(row.get("description") or "")
        # Base un-customized description must not trigger CUST#39
        assert infer_card_customizations_from_scan(db, row, base_desc, badge_detected=False) == {}
        for phrase in phrasings:
            for badge in (False, True):
                res = infer_card_customizations_from_scan(
                    db,
                    row,
                    base_desc + phrase,
                    badge_detected=badge,
                    badge_count=(1 if badge else None),
                )
                assert res.get("levels") == {"39": 1}, (
                    f"Card #{cid} failed CUST#39 detection (badge={badge}, phrase={phrase!r}): {res}"
                )

    # False-positive guard on #816 (contains 手札に入る + 集中強化, NOT upgradeHand)
    row816 = db.get_card_by_id(816)
    assert row816 is not None
    feat816 = _extract_text_customization_features(_normalize_ocr_effect_text(str(row816["description"] or "")))
    assert feat816["flags"]["has_upgrade_hand"] is False
    assert infer_card_customizations_from_scan(db, row816, str(row816["description"] or ""), badge_detected=False) == {}

    # Also ensure #609 with FIH + 集中強化 text does not false-positive CUST#39
    row609 = db.get_card_by_id(609)
    assert row609 is not None
    feat_fih_conc = _extract_text_customization_features(
        _normalize_ocr_effect_text(str(row609["description"] or "") + "\nレッスン開始時手札に入る\n集中強化5%")
    )
    assert feat_fih_conc["flags"]["has_upgrade_hand"] is False


# ---------------------------------------------------------------------------
# P1-6: #47 元気な挨拶+ with CUST#30 ({30: 1}) reduces stamina cost 3 -> 2;
#       CUST#29 (green g.cost) does NOT affect red stamina-= cost (Ruling #2).
# ---------------------------------------------------------------------------


def test_p1_6_card47_cust29_stamina_cost_reduction(db: GakumasDB) -> None:
    """P1-6: #47 元気な挨拶+ uses red stamina-=3; CUST#30 reduces it 3 -> 2 while green CUST#29 leaves it at 3."""
    cfg_base = build_live_battle_config(
        db=db, plan="logic", p_idol_id=163, deck_card_ids=[47, 137], equipped_p_items=[], total_turns=8
    )
    sim_base = HeadlessBattleSimulator(cfg_base, db=db, seed=1)
    c47_base = next(c for c in sim_base._all_instances.values() if c.cfg.card_id == 47)
    assert sim_base._effective_cost(c47_base.cfg, owner=c47_base) == ("stamina", 3)

    cfg_cust = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=163,
        deck_card_ids=[47, 137],
        equipped_p_items=[],
        total_turns=8,
        card_customizations={47: {"levels": {"30": 1}}},
    )
    sim_cust = HeadlessBattleSimulator(cfg_cust, db=db, seed=1)
    c47_cust = next(c for c in sim_cust._all_instances.values() if c.cfg.card_id == 47)
    assert sim_cust._effective_cost(c47_cust.cfg, owner=c47_cust) == ("stamina", 2)

    sim_cust.hand = [c47_cust]
    sim_cust.stamina = 30
    sim_cust.genki = 15  # stamina-= bypasses genki shield
    sim_cust.card_uses_remaining = 1
    sim_cust.play_card(0)
    assert sim_cust.stamina == 28
    assert sim_cust.genki == 15

    # Verify direct _make_card_config: CUST#30 reduces red stamina 3 -> 2, green CUST#29 leaves red stamina at 3
    c47_c30 = _make_card_config(db, 47, customizations={30: 1})
    assert sim_base._effective_cost(c47_c30, owner=CardInstance(uid=998, cfg=c47_c30)) == ("stamina", 2)
    c47_c29 = _make_card_config(db, 47, customizations={29: 1})
    assert sim_base._effective_cost(c47_c29, owner=CardInstance(uid=999, cfg=c47_c29)) == ("stamina", 3)


# ---------------------------------------------------------------------------
# P2-1: LocalHybridDecisionAgent Legend rarity "L", #162/#163, Logic GI elites
# ---------------------------------------------------------------------------


def test_p2_1_local_agent_legend_national_idol_and_logic_gi(db: GakumasDB) -> None:
    """P2-1: LocalHybridDecisionAgent protects/scores all rarity=='L' cards, boosts #162/#163 above #55/#57,
    and protects/positively scores #584/#585, #743/#744, #771/#772 in Logic GI builds.
    """
    agent = LocalHybridDecisionAgent(db=db)
    tr = GameStateTracker(plan="sense", p_idol_id=144)
    tr.produce_deck = [105, 113]
    agent.tracker = tr

    # 1. Every rarity == 'L' card in DB is protected from removal and gets Legend rarity_pts (240) & strong scores
    l_rows = db.connection.execute(
        "SELECT id, name, plan, description, rarity FROM cards WHERE rarity = 'L' ORDER BY id"
    ).fetchall()
    assert len(l_rows) >= 20
    for r in l_rows:
        cid = int(r["id"])
        cplan = str(r["plan"] or "sense")
        desc = str(r["description"] or "")
        assert agent.is_protected_from_removal(cid, desc=desc, plan=cplan) is True, (
            f"Legend card #{cid} ({r['name']}) not protected from removal"
        )

    # Verify rarity_pts["L"] == 240 produces identical rarity delta to "LEGEND" on #782 in Logic GI
    guide_logic_gi = P_IDOL_GUIDE_REGISTRY[163]
    tr_logic = GameStateTracker(plan="logic", p_idol_id=163)
    tr_logic.produce_deck = [137]
    agent.tracker = tr_logic

    r782 = db.get_card_by_id(782)
    assert r782 is not None and r782["rarity"] == "L"
    sc782_draft = agent._score_skill_card(
        card_id=782,
        title=r782["name"],
        desc=r782["description"] or "",
        target_effect="goodImpressionTurns",
        guide=guide_logic_gi,
        plan="logic",
        for_removal=False,
        p_idol_id=163,
    )
    sc782_rem = agent._score_skill_card(
        card_id=782,
        title=r782["name"],
        desc=r782["description"] or "",
        target_effect="goodImpressionTurns",
        guide=guide_logic_gi,
        plan="logic",
        for_removal=True,
        p_idol_id=163,
    )
    assert sc782_draft >= 2000
    assert sc782_rem <= -2500

    # Verify exact rarity_pts["L"] == 240 delta vs an SSR-rarity dummy row with identical stats/DSL
    row_l = {"id": 999801, "base_id": 999801, "name": "DummyL", "rarity": "L", "type": "mental", "plan": "free", "dsl_actions": "score+=5", "dsl_cost": "cost-=1", "dsl_conditions": "", "description": ""}
    row_ssr = dict(row_l, id=999802, base_id=999802, name="DummySSR", rarity="SSR")
    orig_get = db.get_card_by_id
    try:
        db.get_card_by_id = lambda cid: row_l if cid == 999801 else (row_ssr if cid == 999802 else orig_get(cid))  # type: ignore[method-assign]
        # Off-plan ('anomaly' vs 'logic') suppresses the plan-matched +1800 Legend bonus, isolating pure rarity_pts:
        row_l["plan"] = "anomaly"
        row_ssr["plan"] = "anomaly"
        s_l = agent._score_skill_card(
            card_id=999801, title="DummyL", desc="", target_effect="goodImpressionTurns",
            guide=guide_logic_gi, plan="logic", for_removal=False, p_idol_id=163,
        )
        s_ssr = agent._score_skill_card(
            card_id=999802, title="DummySSR", desc="", target_effect="goodImpressionTurns",
            guide=guide_logic_gi, plan="logic", for_removal=False, p_idol_id=163,
        )
        assert s_l - s_ssr == 40  # rarity_pts["L"] (240) - rarity_pts["SSR"] (200) == 40
    finally:
        db.get_card_by_id = orig_get  # type: ignore[method-assign]

    # 2. #162/#163 国民的アイドル(+) protected and decisively outranks #55/#57 in Sense goodConditionTurns build
    guide_sense = P_IDOL_GUIDE_REGISTRY[114]
    tr_sense = GameStateTracker(plan="sense", p_idol_id=114)
    tr_sense.produce_deck = [105]
    agent.tracker = tr_sense
    scores_sense: Dict[int, float] = {}
    for cid in (162, 163, 55, 57):
        row = db.get_card_by_id(cid)
        assert row is not None
        scores_sense[cid] = agent._score_skill_card(
            card_id=cid,
            title=row["name"],
            desc=row["description"] or "",
            target_effect="goodConditionTurns",
            guide=guide_sense,
            plan="sense",
            for_removal=False,
            p_idol_id=114,
        )
    assert agent.is_protected_from_removal(162, plan="sense", p_idol_id=114) is True
    assert agent.is_protected_from_removal(163, plan="sense", p_idol_id=114) is True
    assert scores_sense[162] > scores_sense[55] + 1000
    assert scores_sense[162] > scores_sense[57] + 1000
    assert scores_sense[163] > scores_sense[55] + 1000
    assert scores_sense[163] > scores_sense[57] + 1000

    # 3. #584/#585, #743/#744, #771/#772 protected & positively scored in Logic GI build
    agent.tracker = tr_logic
    for cid in (584, 585, 743, 744, 771, 772):
        row = db.get_card_by_id(cid)
        assert row is not None
        assert agent.is_protected_from_removal(cid, desc=row["description"] or "", plan="logic", p_idol_id=163) is True
        sc_d = agent._score_skill_card(
            card_id=cid,
            title=row["name"],
            desc=row["description"] or "",
            target_effect="goodImpressionTurns",
            guide=guide_logic_gi,
            plan="logic",
            for_removal=False,
            p_idol_id=163,
        )
        sc_r = agent._score_skill_card(
            card_id=cid,
            title=row["name"],
            desc=row["description"] or "",
            target_effect="goodImpressionTurns",
            guide=guide_logic_gi,
            plan="logic",
            for_removal=True,
            p_idol_id=163,
        )
        assert sc_d > 1500, f"Logic GI card #{cid} draft score too low: {sc_d}"
        assert sc_r < -1500, f"Logic GI card #{cid} removal score not negative enough: {sc_r}"


# ---------------------------------------------------------------------------
# P2-2: summarize_dsl_actions has 0 raw English DSL token leaks across all 403 non-sig cards
# ---------------------------------------------------------------------------


def test_p2_2_summarize_dsl_actions_zero_english_leaks_all_403_non_sig(db: GakumasDB) -> None:
    """P2-2: Zero raw English DSL token leaks across all 403 non-signature (sense/logic/free) cards."""
    rows = db.connection.execute(
        "SELECT id, name, plan, dsl_actions, dsl_effects FROM cards "
        "WHERE is_signature = 0 AND plan IN ('sense', 'logic', 'free') ORDER BY id"
    ).fetchall()
    assert len(rows) == 403

    leak_re = re.compile(r"[a-z]{3,}")
    allowed_ascii = {"A", "M", "R", "SR", "SSR", "L", "T", "x0", "x1", "x2", "x3", "x4"}

    leaks: List[Tuple[int, str, str, str]] = []
    for r in rows:
        cid = int(r["id"])
        nm = str(r["name"])
        for kind, dsl in (("actions", r["dsl_actions"]), ("effects", r["dsl_effects"])):
            if not dsl:
                continue
            summary = summarize_dsl_actions(str(dsl))
            assert summary.strip(), f"Card #{cid} ({nm}) {kind} produced empty summary"
            if leak_re.search(summary):
                leaks.append((cid, nm, kind, summary))
                continue
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", summary):
                if tok not in allowed_ascii and not re.fullmatch(r"x\d+(?:\.\d+)?", tok):
                    leaks.append((cid, nm, kind, f"{tok} in {summary}"))
    assert leaks == [], f"Raw English DSL leaks found: {leaks[:10]}"

    # Explicitly assert all 17 reported cards have non-empty Chinese summaries without English leaks
    reported_17 = (100, 101, 292, 293, 106, 107, 626, 627, 152, 153, 170, 171, 584, 585, 608, 609, 782)
    for cid in reported_17:
        row = db.get_card_by_id(cid)
        assert row is not None
        combined = "; ".join(x for x in (row.get("dsl_actions"), row.get("dsl_effects")) if x)
        s = summarize_dsl_actions(combined)
        assert s.strip() and not leak_re.search(s), f"Card #{cid} leaked English DSL: {s!r}"
        assert any("\u4e00" <= ch <= "\u9fff" for ch in s), f"Card #{cid} summary missing Chinese text: {s!r}"


# ---------------------------------------------------------------------------
# P2-3: owner=inst growth cost across sim/plan_rules/planner, ismcts trouble preservation, nullifyCostCards guard
# ---------------------------------------------------------------------------


def test_p2_3_owner_growth_cost_ismcts_trouble_and_nullify_guard(db: GakumasDB) -> None:
    """P2-3: Runtime g.cost/g.typedCost respected via owner=inst; ISMCTS preserves troubles; nullifyCostCards guard works."""
    # 1. battle_simulator & plan_rules: owner=inst runtime g.cost / g.typedCost
    cfg = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=163,
        deck_card_ids=[584, 47, 743, 609, 247, 137],
        equipped_p_items=[],
        drinks=[25],
        total_turns=8,
        stamina=10,
        max_stamina=40,
    )
    sim = HeadlessBattleSimulator(cfg, db=db, seed=1)
    by_cid = {c.cfg.card_id: c for c in sim._all_instances.values()}
    c584, c47, c743, c609, c247, c137 = (
        by_cid[584],
        by_cid[47],
        by_cid[743],
        by_cid[609],
        by_cid[247],
        by_cid[137],
    )

    # #584 base cost-=7: with genki=0, stamina=6 -> unaffordable without growth, affordable with g.cost=2 (cost=5)
    sim.hand = [c584]
    sim.genki = 0
    sim.stamina = 6
    sim.card_uses_remaining = 1
    assert sim._effective_cost(c584.cfg, owner=c584) == ("cost", 7)
    assert sim.can_play_card(c584) is False
    c584.growth["g.cost"] = 2.0
    assert sim._effective_cost(c584.cfg, owner=c584) == ("cost", 5)
    assert sim.can_play_card(c584) is True
    acts = sim.legal_actions()
    assert any(k == "card" and "cost-5" in lbl for k, _idx, lbl in acts)

    # plan_rules.LogicBattleRules._can_use_active_retrigger_for_candidates respects owner=inst growth
    # Drink #25 drops stamina by 2 and adds doubleCostTurns+=1.
    # #743 has motivation-=2; at motivation=1, normally unaffordable, but with g.typedCost=1 (cost 1) becomes affordable!
    dr25 = next(d for d in sim.available_drinks if d.drink_id == 25)
    sim.hand = [c743]
    sim.stamina = 20
    sim.buffs["motivation"] = 1
    sim.card_uses_remaining = 1
    logic_rules = LogicBattleRules()
    assert logic_rules._can_use_active_retrigger_for_candidates(sim, dr25, [c743]) is False
    c743.growth["g.typedCost"] = 1.0
    assert logic_rules._can_use_active_retrigger_for_candidates(sim, dr25, [c743]) is True
    c743.growth.clear()
    c584.growth.clear()

    # live_battle_planner._sync_sim_to_observation respects owner=inst growth during UI playability reconciliation
    planner = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig(ppo_episodes=1))
    planner._battle_cfg = cfg
    planner._sim = sim.clone(keep_logs=False)
    planner._battle_initial_turns = 8
    p_c743 = next(c for c in planner._sim._all_instances.values() if c.cfg.card_id == 743)
    p_c743.growth["g.typedCost"] = 2.0  # motivation cost 2 -> 0
    planner._sim.hand = [p_c743]
    planner._sim.buffs["motivation"] = 0
    obs_sync = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        turn=1,
        turns_remaining=8,
        stamina=20,
        max_stamina=40,
        genki=0,
        buffs={"motivation": 0},
        cards=[_make_rec_card(db, 743, playable=True, visual_playable=True)],
    )
    planner._sync_sim_to_observation(obs_sync, [_make_play_action(db, 1, 743)])
    # Because g.typedCost reduced #743's cost to 0, reconciliation must NOT falsely bump motivation to 2
    assert planner._sim.buffs.get("motivation", 0) == 0

    # 2. ismcts.root_action_bonus respects sim.should_preserve_active_troubles()
    cfg_tr = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=163,
        deck_card_ids=[585, 137, 427, 23, 23, 23],
        equipped_p_items=[],
        total_turns=8,
        stamina=40,
        max_stamina=40,
    )
    sim_tr = HeadlessBattleSimulator(cfg_tr, db=db, seed=1)
    tr_by_cid: Dict[int, List[CardInstance]] = {}
    for c in sim_tr._all_instances.values():
        tr_by_cid.setdefault(c.cfg.card_id, []).append(c)
    sim_tr.hand = [tr_by_cid[585][0], tr_by_cid[137][0]]
    # Only 1 trouble (#23) active while #427 キセキの魔法+ is unexhausted -> should_preserve_active_troubles() is True
    sim_tr.draw_pile = [tr_by_cid[427][0], tr_by_cid[23][0]]
    sim_tr.discard_pile = []
    sim_tr.exhaust_pile = [tr_by_cid[23][1], tr_by_cid[23][2]]
    sim_tr.genki = 20
    sim_tr.turn = 1
    sim_tr.turns_remaining = 8
    assert sim_tr.should_preserve_active_troubles() is True
    assert sim_tr.has_trouble_in_deck_or_discard() is True

    codec_tr = GakumasActionCodec(cfg_tr)
    enc_tr = GakumasFeatureEncoder(codec_tr)
    aid_585 = codec_tr.card_slot_index(tr_by_cid[585][0].cfg)
    mcts_no_bonus = ISMCTSAgent(
        codec=codec_tr,
        encoder=enc_tr,
        net=None,
        cfg=ISMCTSConfig(
            num_simulations=24,
            early_trouble_exile_q_bonus=0.0,
            early_trouble_exile_max_turn=5,
            prune_dominated_free_actions=False,
        ),
    )
    mcts_huge_bonus = ISMCTSAgent(
        codec=codec_tr,
        encoder=enc_tr,
        net=None,
        cfg=ISMCTSConfig(
            num_simulations=24,
            early_trouble_exile_q_bonus=500.0,
            early_trouble_exile_max_turn=5,
            prune_dominated_free_actions=False,
        ),
    )
    a_pres_0, stats_pres_0 = mcts_no_bonus.select_action(sim_tr, random.Random(7))
    a_pres_b, stats_pres_b = mcts_huge_bonus.select_action(sim_tr, random.Random(7))
    # When preserving troubles, early_trouble_exile_q_bonus MUST be skipped -> identical search trace!
    assert a_pres_b == a_pres_0
    assert stats_pres_b["top_actions"] == stats_pres_0["top_actions"]

    # Exhaust #427 -> should_preserve_active_troubles() becomes False -> #585 DOES receive early_trouble_exile_q_bonus
    sim_tr.draw_pile = [tr_by_cid[23][0]]
    sim_tr.exhaust_pile.append(tr_by_cid[427][0])
    assert sim_tr.should_preserve_active_troubles() is False
    a_exile_b, stats_exile_b = mcts_huge_bonus.select_action(sim_tr, random.Random(7))
    assert a_exile_b == aid_585
    visits_585 = dict((nm, v) for nm, v, _q in stats_exile_b["top_actions"]).get(
        codec_tr.action_name(aid_585), 0
    )
    assert visits_585 >= 18, f"Expected #585 to dominate visits with early_trouble_exile_q_bonus, got {stats_exile_b}"

    # 3. is_safe_dominating_free_card avoids wasting nullifyCostCards on cheap free card ahead of costlier card
    sim.hand = [c247, c584]  # #247 (free, cost-=1) vs #584 (cost-=7)
    sim.genki = 10
    sim.stamina = 40
    sim.turns_remaining = 5
    sim.card_uses_remaining = 1
    sim.buffs["nullifyCostCards"] = 0
    assert sim.is_safe_dominating_free_card(c247) is True

    sim.buffs["nullifyCostCards"] = 1
    assert sim.is_safe_dominating_free_card(c247) is False, (
        "Cheap free card #247 (cost-=1) must NOT dominate and waste nullifyCostCards ahead of #584 (cost-=7)"
    )
    # Conversely, #584 (cost-=7) IS the costlier free card, so nullifyCostCards guard does NOT block #584
    assert sim.is_safe_dominating_free_card(c584) is True
    # And if the other card is cheaper/equal (e.g. #247 cost-=1 alongside #609 cost-=1), #247 is not blocked
    sim.hand = [c247, c609]
    assert sim.is_safe_dominating_free_card(c247) is True

    # Under nullifyCostActiveCards=1, Mental free card #247 does NOT consume the Active-only waiver, so it stays safe
    sim.buffs["nullifyCostCards"] = 0
    sim.buffs["nullifyCostActiveCards"] = 1
    sim.hand = [c247, c584]
    assert sim.is_safe_dominating_free_card(c247) is True
