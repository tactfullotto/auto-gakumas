"""Regression tests covering all 11 findings (L-01 through L-11) from the full Logic P-idol runtime audit."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.idol_guides import P_IDOL_GUIDE_REGISTRY
from demo.core.tracker import GameStateTracker
from demo.schemas import ScreenObservation
from demo.sim.battle_simulator import (
    ActiveTrigger,
    HeadlessBattleSimulator,
    TurnMultiplierSpec,
)
from demo.sim.live_battle_planner import (
    LiveBattlePlanner,
    LiveBattlePlannerConfig,
    build_live_battle_config,
)
from demo.sim.p_item_dsl import (
    LOGIC_DSL_P_ITEM_SPECS,
    SENSE_DSL_P_ITEM_SPECS,
    get_required_trigger_card_base_ids,
)
from demo.sim.rl_env import GakumasActionCodec, GakumasFeatureEncoder
from demo.vision.loadout_scanner import match_p_item_by_text
from demo.web.hif_session import HifWorkbenchSession, _resolve_p_item_icon_url

DB_PATH = PROJECT_ROOT / "gakumas_library.db"


@pytest.fixture(scope="module")
def db() -> GakumasDB:
    inst = GakumasDB(str(DB_PATH))
    yield inst
    inst.close()


def test_l01_conditional_free_action_card(db: GakumasDB) -> None:
    """L-01: Conditional `cardUsesRemaining+=1` cards (#348/#508/#626/#817) are free iff condition holds post-cost."""
    cfg = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=52,
        deck_card_ids=[348, 508, 626, 137],
        equipped_p_items=[],
        total_turns=8,
        stamina=44,
        max_stamina=44,
    )
    sim = HeadlessBattleSimulator(cfg, db=db, seed=1)
    c348 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 348)
    c508 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 508)
    c626 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 626)
    sim.hand = [c348, c508, c626]

    sim.buffs["goodImpressionTurns"] = 0
    assert sim.is_free_action_card(c348) is False
    assert sim.is_free_action_card(c508) is False

    sim.buffs["goodImpressionTurns"] = 3
    assert sim.is_free_action_card(c348) is True
    assert sim.is_free_action_card(c508) is False

    sim.buffs["goodImpressionTurns"] = 10
    assert sim.is_free_action_card(c508) is True

    # #626: stamina-=1; if:stamina>=maxStamina*0.5 -> needs post-cost stamina >= 22
    sim.stamina = 22
    assert sim.is_free_action_card(c626) is False
    sim.stamina = 23
    assert sim.is_free_action_card(c626) is True

    # Confirm #348 played at GI=0 actually ends the turn (matching is_free_action_card == False)
    sim.buffs["goodImpressionTurns"] = 0
    sim.hand = [c348]
    sim.card_uses_remaining = 1
    sim.play_card(0)
    assert sim.turn == 2


def test_l02_safe_dominating_free_card_guards(db: GakumasDB) -> None:
    """L-02: Guard multiplicative free cards (#729), P-item gates (PI#333/#210), and `cost-=` spillover (#484)."""
    # 1. PID #122 #729 (goodImpressionTurns*=1.1 / if:motivation>=9 score+=) must not prune #137 at GI=0
    cfg122 = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=122,
        deck_card_ids=[729, 137],
        equipped_p_items=[{"item_id": 373, "mode": "stage"}],
        total_turns=8,
    )
    sim122 = HeadlessBattleSimulator(cfg122, db=db, seed=1)
    c729 = next(c for c in sim122._all_instances.values() if c.cfg.card_id == 729)
    c137 = next(c for c in sim122._all_instances.values() if c.cfg.card_id == 137)
    sim122.hand = [c729, c137]
    sim122.buffs["goodImpressionTurns"] = 0
    sim122.buffs["motivation"] = 0
    sim122.genki = 10
    assert sim122.is_safe_dominating_free_card(c729) is False
    codec122 = GakumasActionCodec(cfg122)
    mask122, amap122 = codec122.legal_mask_and_map(sim122, prune_dominated=True)
    legal_cids_122 = {
        sim122.hand[idx].cfg.card_id for aid, (k, idx) in amap122.items() if mask122[aid] and k == "card"
    }
    assert {729, 137}.issubset(legal_cids_122)

    # 2. PID #110 #831 + PI#333 (needs genki>=30 on direct GI increase >=7)
    cfg110 = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=110,
        deck_card_ids=[831, 137],
        equipped_p_items=[{"item_id": 333, "mode": "stage"}],
        total_turns=8,
    )
    sim110 = HeadlessBattleSimulator(cfg110, db=db, seed=1)
    c831 = next(c for c in sim110._all_instances.values() if c.cfg.card_id == 831)
    c137b = next(c for c in sim110._all_instances.values() if c.cfg.card_id == 137)
    sim110.hand = [c831, c137b]
    sim110.genki = 0
    assert sim110.is_safe_dominating_free_card(c831) is False
    sim110.genki = 30
    assert sim110.is_safe_dominating_free_card(c831) is True

    # 3. PID #73 #484 (cost-=12) + PI#210 (stamina>=maxStamina*0.5): low HP, PI#210 gate, genki shield, starvation
    cfg73 = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=73,
        deck_card_ids=[484, 60, 137],
        equipped_p_items=[{"item_id": 210, "mode": "stage"}],
        total_turns=8,
        stamina=44,
        max_stamina=44,
    )
    sim73 = HeadlessBattleSimulator(cfg73, db=db, seed=1)
    c484 = next(c for c in sim73._all_instances.values() if c.cfg.card_id == 484)
    c60 = next(c for c in sim73._all_instances.values() if c.cfg.card_id == 60)
    sim73.hand = [c484, c60]
    sim73.genki = 0
    sim73.stamina = 13  # spillover drops HP to 1 <= 2
    assert sim73.is_safe_dominating_free_card(c484) is False
    sim73.stamina = 26  # spillover drops HP to 14 < 22 (breaks PI#210 stamina>=50%)
    assert sim73.is_safe_dominating_free_card(c484) is False
    sim73.genki = 20  # cost-=12 fully absorbed by genki (no HP loss, leaves 8 genki)
    sim73.stamina = 35
    assert sim73.is_safe_dominating_free_card(c484) is True


def test_l03_webui_pid110_excludes_generated_tokens(db: GakumasDB) -> None:
    """L-03: WebUI select_idol(110) and catalog never inject battle-generated token #832/#833."""
    sess = HifWorkbenchSession(db=db, broadcast_fn=lambda ev, data: None)
    sess.select_idol({"p_idol_id": 110, "plan": "logic"})
    assert sess.deck_ids == [607]
    cat = sess.build_catalog()
    p110 = next(p for p in cat["p_idols"] if int(p["id"]) == 110)
    assert 832 not in p110["signature_card_ids"]
    assert 833 not in p110["signature_card_ids"]
    assert 607 in p110["signature_card_ids"]


def test_l04_all_logic_and_sense_pidol_p_item_icons_present(db: GakumasDB) -> None:
    """L-04: All 94 Logic DSL P-items, 101 Sense DSL P-items, and 63/63 Logic idols resolve valid icon PNGs."""
    for spec in (*LOGIC_DSL_P_ITEM_SPECS, *SENSE_DSL_P_ITEM_SPECS):
        iid = int(spec["item_id"])
        url = _resolve_p_item_icon_url(iid, str(spec["name"]))
        assert url is not None, f"Missing icon for P-item #{iid} {spec['name']}"
        assert (PROJECT_ROOT / "p_items" / "icons" / f"{iid}.png").is_file()

    sess = HifWorkbenchSession(db=db, broadcast_fn=lambda ev, data: None)
    rows = db.connection.execute(
        "SELECT id FROM p_idols WHERE plan = 'logic' AND id != 132 ORDER BY id"
    ).fetchall()
    assert len(rows) == 63
    for row in rows:
        pid = int(row["id"])
        sess.select_idol({"p_idol_id": pid, "plan": "logic"})
        assert len(sess.p_items) == 1
        assert sess.p_items[0].get("icon_url"), f"PID#{pid} unique P-item missing icon_url"


def test_l05_campus_mode_required_trigger_card_protection_and_fallback(db: GakumasDB) -> None:
    """L-05: All 5 Logic Campus mode!! `usedCardBaseId` trigger cards are protected, prioritized, and in fallback decks."""
    agent = LocalHybridDecisionAgent(db=db)
    cases = [(68, 64), (72, 40), (73, 60), (76, 58), (98, 132)]
    for pid, bid in cases:
        assert bid in get_required_trigger_card_base_ids(pid)
        guide = P_IDOL_GUIDE_REGISTRY[pid]
        crow = db.get_card_by_id(bid)
        assert crow is not None
        tr = GameStateTracker()
        tr.p_idol_id = pid
        tr.plan = "logic"
        tr.produce_deck = [bid, 137]
        agent.tracker = tr

        assert agent.is_protected_from_removal(bid, desc=crow["description"] or "", plan="logic", p_idol_id=pid) is True
        sc_rem = agent._score_skill_card(
            card_id=bid,
            title=crow["name"],
            desc=crow["description"] or "",
            target_effect=guide.recommended_effect,
            guide=guide,
            plan="logic",
            for_removal=True,
            p_idol_id=pid,
        )
        assert sc_rem < -3000, f"PID#{pid} #{bid} removal score too high: {sc_rem}"

        # Missing from deck -> strong draft priority
        tr.produce_deck = [137]
        sc_draft = agent._score_skill_card(
            card_id=bid,
            title=crow["name"],
            desc=crow["description"] or "",
            target_effect=guide.recommended_effect,
            guide=guide,
            plan="logic",
            for_removal=False,
            p_idol_id=pid,
        )
        assert sc_draft > 3500, f"PID#{pid} #{bid} draft score too low: {sc_draft}"

        # Fallback deck includes the trigger card family
        cfg = build_live_battle_config(
            db=db, plan="logic", p_idol_id=pid, deck_card_ids=[], equipped_p_items=[], total_turns=8
        )
        assert bid in {c.base_id for c in cfg.deck}


def test_l06_dsl_p_item_hud_remaining_counts_sync(db: GakumasDB) -> None:
    """L-06: Generic DSL P-items sync both finite `limit` (PI#208) and periodic `effectCounter` (PI#496) from HUD."""
    planner = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig(ppo_episodes=10))
    cfg72 = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=72,
        deck_card_ids=[483, 41, 137],
        equipped_p_items=[{"item_id": 208, "name": "描いた夢へのあゆみ", "mode": "stage"}],
        total_turns=8,
    )
    planner._sim = HeadlessBattleSimulator(cfg72, db=db, seed=1)
    planner._battle_initial_turns = 8
    obs_rem1 = ScreenObservation(
        scene_type="battle_turn", plan="logic", week=7, turns_remaining=8,
        stamina=40, max_stamina=44, p_item_remaining_counts={0: 1},
    )
    planner._sync_sim_to_observation(obs_rem1, [])
    assert planner._sim.pending_extra_turns() == 1

    obs_rem0 = ScreenObservation(
        scene_type="battle_turn", plan="logic", week=7, turns_remaining=7,
        stamina=38, max_stamina=44, p_item_remaining_counts={0: 0},
    )
    planner._sync_sim_to_observation(obs_rem0, [])
    assert planner._sim.pending_extra_turns() == 0

    # Periodic effectCounter%2==1 (PI#496)
    planner2 = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig(ppo_episodes=10))
    cfg159 = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=159,
        deck_card_ids=[888, 137],
        equipped_p_items=[{"item_id": 496, "name": "アジタート", "mode": "stage"}],
        total_turns=8,
    )
    planner2._sim = HeadlessBattleSimulator(cfg159, db=db, seed=1)
    planner2._battle_initial_turns = 8
    obs159 = ScreenObservation(
        scene_type="battle_turn", plan="logic", week=7, turns_remaining=8,
        stamina=40, max_stamina=44, p_item_remaining_counts={0: 1},
    )
    planner2._sync_sim_to_observation(obs159, [])
    tr496 = next(t for t in planner2._sim.triggers if t.owner_uid == -496)
    ck = planner2._sim._trig_counter_key(tr496)
    assert planner2._sim.card_effect_counters.get(ck) == 1


def test_l07_truncated_body_ocr_disambiguation_by_p_idol_id() -> None:
    """L-07: Truncated body-only OCR disambiguates identical-body SSR/R Logic P-items using `p_idol_id`."""
    assert match_p_item_by_text("", "ターン開始時、やる気が3以上の場合、好印象+3、やる気消費1", p_idol_id=50)["item_id"] == 139
    assert match_p_item_by_text("", "ターン開始時、やる気が3以上の場合、好印象+3、やる気消費1", p_idol_id=54)["item_id"] == 152

    assert match_p_item_by_text("", "直接効果でやる気が増加後、やる気+3", p_idol_id=24)["item_id"] == 53
    assert match_p_item_by_text("", "直接効果でやる気が増加後、やる気+3", p_idol_id=6)["item_id"] == 18

    assert match_p_item_by_text("", "直接効果で体力が減少した時、好印象+2", p_idol_id=41)["item_id"] == 116
    assert match_p_item_by_text("", "直接効果で体力が減少した時、好印象+2", p_idol_id=33)["item_id"] == 94


def test_l08_rl_encoder_mot_gain_buff_and_has_motivation_engine(db: GakumasDB) -> None:
    """L-08: `total_mot_gain_buff()` is encoded in RL obs[157] and recognized by `has_motivation_engine()`."""
    assert GakumasFeatureEncoder.SCALAR_DIMS == 162
    cfg107 = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=107,
        deck_card_ids=[601, 137],
        equipped_p_items=[{"item_id": 323, "mode": "stage"}],
        total_turns=8,
    )
    sim = HeadlessBattleSimulator(cfg107, db=db, seed=1)
    codec = GakumasActionCodec(cfg107)
    enc = GakumasFeatureEncoder(codec)
    # T1 startOfTurn activates PI#323 setMotivationBuff(0.5, 3)
    assert sim.total_mot_gain_buff() == pytest.approx(0.5)
    assert sim.has_motivation_engine() is True
    obs_active = enc.encode(sim)
    assert obs_active[157] == pytest.approx(0.25)

    sim.timed_mot_gain_buffs.clear()
    obs_clear = enc.encode(sim)
    assert obs_clear[157] == pytest.approx(0.0)


def test_l09_same_ttl_timed_buff_merging_matches_upstream(db: GakumasDB) -> None:
    """L-09: Adding a timed buff with same remaining TTL merges into existing entry and keeps its `fresh` flag."""
    cfg = build_live_battle_config(
        db=db, plan="logic", p_idol_id=110, deck_card_ids=[831, 607, 137], equipped_p_items=[], total_turns=8
    )
    cfg.turn_schedule = [TurnMultiplierSpec("Vo", 1.0)] * 8
    cfg.randomize_turn_schedule = False
    sim = HeadlessBattleSimulator(cfg, db=db, seed=1)
    # Existing non-fresh entry with remaining TTL=3 (e.g. from prior turn)
    sim.timed_gi_effect_buffs = [(0.7, 3, False)]
    # New call adds +0.2 with TTL=3 during playable turn (is_fresh=True) -> merges into (0.9, 3, False)
    sim._merge_timed_buff(sim.timed_gi_effect_buffs, 0.2, 3, True)
    assert len(sim.timed_gi_effect_buffs) == 1
    assert sim.timed_gi_effect_buffs[0][0] == pytest.approx(0.9)
    assert sim.timed_gi_effect_buffs[0][1] == 3
    assert sim.timed_gi_effect_buffs[0][2] is False
    # After EOT step, merged entry decrements together from 3 -> 2 (not 1 extra turn)
    stepped = sim._step_timed_buffs(sim.timed_gi_effect_buffs)
    assert stepped == [(pytest.approx(0.9), 2, False)]


def test_l10_tracker_set_motivation_buff_and_score_debuff(db: GakumasDB) -> None:
    """L-10: GameStateTracker tracks setMotivationBuff, setScoreDebuff (with nullifyDebuff), decay, and checkpoints."""
    tr = GameStateTracker()
    tr.start_new_battle(db=db)
    tr.record_card_play(
        card_id=999001,
        dsl_actions="setMotivationBuff(0.5, 2); setScoreDebuff(0.75, 2)",
        db=db,
    )
    assert tr.motivation_gain_buff == pytest.approx(0.5)
    assert tr.motivation_gain_buff_turns == 2
    assert tr.score_debuff == pytest.approx(0.75)
    assert tr.score_debuff_turns == 2

    # Subsequent motivation+=4 gets +50% -> +6
    tr.record_card_play(card_id=999002, dsl_actions="motivation+=4", db=db)
    assert tr.buffs["motivation"] == 6

    # Checkpoint round-trip preserves fields
    ckpt = tr.export_checkpoint()
    tr2 = GameStateTracker()
    tr2.load_checkpoint(ckpt, db=db)
    assert tr2.motivation_gain_buff == pytest.approx(0.5)
    assert tr2.score_debuff == pytest.approx(0.75)

    # nullifyDebuff blocks setScoreDebuff
    tr2.buffs["nullifyDebuff"] = 1
    tr2.record_card_play(card_id=999003, dsl_actions="setScoreDebuff(0.5, 2)", db=db)
    assert tr2.buffs["nullifyDebuff"] == 0
    assert tr2.score_debuff == pytest.approx(0.75)

    # End-of-turn decay clears both after 2 turns
    tr2.record_turn_end(db=db)
    assert tr2.motivation_gain_buff_turns == 1 and tr2.score_debuff_turns == 1
    tr2.record_turn_end(db=db)
    assert tr2.motivation_gain_buff == 0.0 and tr2.score_debuff == 0.0


def test_l11_indirect_stat_change_events_respect_is_direct_effect(db: GakumasDB) -> None:
    """L-11: Indirect resource increases dispatch *Increased with `isDirectEffect=False` (direct-only triggers skip)."""
    cfg = build_live_battle_config(
        db=db, plan="logic", p_idol_id=88, deck_card_ids=[534, 137], equipped_p_items=[], total_turns=8
    )
    cfg.turn_schedule = [TurnMultiplierSpec("Vo", 1.0)] * 8
    cfg.randomize_turn_schedule = False
    sim = HeadlessBattleSimulator(cfg, db=db, seed=1)
    sim.score = 0
    # Add one indirect-capable trigger (no isDirectEffect) and one direct-only trigger (with isDirectEffect)
    sim.triggers.append(
        ActiveTrigger(
            owner_name="IndirectListener",
            owner_uid=-99001,
            phase="goodImpressionTurnsIncreased",
            conditions=[],
            actions=[{"type": "assignment", "lhs": "score", "op": "+=", "rhs": {"type": "number", "value": 10}}],
            limit=1,
        )
    )
    sim.triggers.append(
        ActiveTrigger(
            owner_name="DirectOnlyListener",
            owner_uid=-99002,
            phase="goodImpressionTurnsIncreased",
            conditions=[{"type": "identifier", "name": "isDirectEffect"}],
            actions=[{"type": "assignment", "lhs": "score", "op": "+=", "rhs": {"type": "number", "value": 100}}],
            limit=1,
        )
    )
    sim._add_good_impression_indirect(3)
    assert sim.score == 10, f"Expected only indirect listener (+10), got score={sim.score}"
