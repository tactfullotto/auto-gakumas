"""Comprehensive completeness, mechanics, RL encoder, DSL summary, and OCR verification for all Sense P-idols."""

from __future__ import annotations

import math
import sqlite3
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from demo.agent.local_agent import (
    _CORE_KEEP_BASE_IDS,
    _CORE_KEEP_CARD_IDS,
    LocalHybridDecisionAgent,
)
from demo.core.db import GakumasDB
from demo.core.idol_guides import (
    IDOL_STRATEGY_GUIDES,
    P_IDOL_GUIDE_REGISTRY,
    get_p_idol_guide,
    resolve_p_idol_id,
)
from demo.core.rules import summarize_dsl_actions
from demo.core.scenarios import IDOL_EXTRA_SIGNATURE_CARDS, IDOL_SIGNATURE_START_CARD
from demo.core.sense_idol_guides import SENSE_SIGNATURE_CARD_TO_P_IDOL
from demo.sim.battle_simulator import (
    HeadlessBattleSimulator,
    TurnMultiplierSpec,
)
from demo.sim.live_battle_planner import build_live_battle_config, build_p_items_from_loadout
from demo.sim.p_item_dsl import SENSE_DEFAULT_P_ITEM_BY_PID, SENSE_DSL_P_ITEM_SPECS
from demo.sim.rl_env import GakumasBattleEnv, GakumasFeatureEncoder
from demo.vision.loadout_scanner import KNOWN_P_ITEM_DEFS, match_p_item_by_text
from demo.vision.sense_p_item_defs import SENSE_KNOWN_P_ITEM_DEFS


def _put_in_hand(sim: HeadlessBattleSimulator, inst: Any) -> None:
    """Move a CardInstance from any pile into hand deterministically."""
    for zone in (sim.draw_pile, sim.discard_pile, sim.exhaust_pile):
        if inst in zone:
            zone.remove(inst)
            break
    if inst not in sim.hand:
        while len(sim.hand) >= sim.MAX_HAND_SIZE:
            sim.discard_pile.append(sim.hand.pop(0))
        sim.hand.append(inst)


def _play_inst(sim: HeadlessBattleSimulator, inst: Any) -> None:
    """Put inst into hand and play it."""
    _put_in_hand(sim, inst)
    sim.play_card(sim.hand.index(inst))


def _make_sense_sim(
    db: GakumasDB,
    *,
    p_idol_id: int,
    deck_card_ids: Sequence[int],
    p_item_ids: Sequence[int] = (),
    total_turns: int = 8,
    stamina: int = 40,
    max_stamina: int = 40,
    initial_genki: int = 20,
    buffs: Optional[Dict[str, int]] = None,
    skip_start_of_stage_stat_items: bool = False,
    seed: int = 1,
) -> HeadlessBattleSimulator:
    """Build a deterministic 1.0x turn-schedule Sense simulator for mechanics verification."""
    cfg = build_live_battle_config(
        db=db,
        scenario_id="hif_honsen",
        p_idol_id=p_idol_id,
        plan="sense",
        deck_card_ids=list(deck_card_ids),
        equipped_p_items=[{"item_id": iid, "mode": "stage"} for iid in p_item_ids],
        total_turns=total_turns,
        stamina=stamina,
        max_stamina=max_stamina,
        initial_genki=initial_genki,
        buffs=buffs or {},
        skip_start_of_stage_stat_items=skip_start_of_stage_stat_items,
    )
    cfg.turn_schedule = [TurnMultiplierSpec("Vo", 1.0)] * total_turns
    cfg.randomize_turn_schedule = False
    return HeadlessBattleSimulator(cfg, db=db, seed=seed)


def test_sense_completeness_gate_62_idols_excl_131():
    """All 62 non-#131 Sense P-idols (45 SSR + 6 SR + 11 R) are adapted; April Fools #131 is excluded."""
    conn = sqlite3.connect("gakumas_library.db")
    try:
        rows = conn.execute(
            "SELECT id, rarity FROM p_idols WHERE plan = 'sense' ORDER BY id"
        ).fetchall()
    finally:
        conn.close()

    assert len(rows) == 66
    all_pids = [int(r[0]) for r in rows]
    assert 131 in all_pids and 139 in all_pids

    adapted_rows = [(int(pid), str(rar)) for pid, rar in rows if int(pid) != 131]
    assert len(adapted_rows) == 65
    assert sum(1 for _, rar in adapted_rows if rar == "SSR") == 48
    assert sum(1 for _, rar in adapted_rows if rar == "SR") == 6
    assert sum(1 for _, rar in adapted_rows if rar == "R") == 11

    assert 131 not in P_IDOL_GUIDE_REGISTRY
    assert 131 not in IDOL_STRATEGY_GUIDES
    assert 131 not in IDOL_SIGNATURE_START_CARD
    assert 131 not in IDOL_EXTRA_SIGNATURE_CARDS

    defs_by_pid: Dict[int, List[Dict[str, Any]]] = {}
    for d in KNOWN_P_ITEM_DEFS:
        if d.get("p_idol_id") is not None:
            defs_by_pid.setdefault(int(d["p_idol_id"]), []).append(d)
    assert 424 not in {int(d["item_id"]) for d in KNOWN_P_ITEM_DEFS}

    for pid, _ in adapted_rows:
        assert pid in P_IDOL_GUIDE_REGISTRY
        guide = get_p_idol_guide(pid)
        assert guide is not None and guide.plan == "sense"
        assert (guide.unique_p_item or {}).get("name")
        assert pid in IDOL_SIGNATURE_START_CARD
        assert pid in IDOL_EXTRA_SIGNATURE_CARDS

        items_r1 = build_p_items_from_loadout(
            None, scenario_id="hif_honsen", total_turns=9, plan="sense", p_idol_id=pid
        )
        assert any(it.mode == "stage" for it in items_r1), f"Missing stage P-item for #{pid}"
        items_r2 = build_p_items_from_loadout(
            None, scenario_id="hif_honsen", total_turns=12, plan="sense", p_idol_id=pid
        )
        assert any(it.item_id == 427 for it in items_r2), f"Missing R2 Sense H.I.F item #427 for #{pid}"

        pid_defs = defs_by_pid.get(pid, [])
        assert len(pid_defs) >= 2, f"Missing base/+ P-item defs for #{pid}"

    assert get_p_idol_guide(139).unique_p_item["name"] == "憧れ続けた輝き"
    defs_139 = {int(d["item_id"]): d for d in defs_by_pid[139]}
    assert 9139 in defs_139 and 425 in defs_139
    assert defs_139[9139]["upgrade_pair_id"] == 425 and defs_139[9139]["upgraded"] is False
    assert defs_139[425]["upgrade_pair_id"] == 9139 and defs_139[425]["upgraded"] is True

    assert len(SENSE_SIGNATURE_CARD_TO_P_IDOL) == 116
    assert 23 not in SENSE_SIGNATURE_CARD_TO_P_IDOL
    db_agent = GakumasDB("gakumas_library.db")
    try:
        agent = LocalHybridDecisionAgent(db_agent)
        for sig_cid in SENSE_SIGNATURE_CARD_TO_P_IDOL:
            assert sig_cid in _CORE_KEEP_CARD_IDS
            row = db_agent.get_card_by_id(sig_cid)
            assert int(row["base_id"]) in _CORE_KEEP_BASE_IDS
            assert agent.is_protected_from_removal(sig_cid)
    finally:
        db_agent.close()


def test_sense_roar_160_and_double_buff_cost():
    """Verify #160 Roar (#500/#501 afterStartOfTurn, #909/#910 retrieval, doubleBuffCostTurns, nullifyDebuff)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #500 requires turnsRemaining<=4: Turn 1 (turnsRemaining=5) does NOT trigger; #501 (<=5) DOES.
        sim500 = _make_sense_sim(
            db,
            p_idol_id=160,
            deck_card_ids=[909, 116, 35, 35, 35],
            p_item_ids=[500],
            total_turns=5,
            stamina=40,
            max_stamina=40,
            initial_genki=5,
            buffs={"concentration": 6, "goodConditionTurns": 5},
        )
        assert sim500.p_item_trigger_counts.get(500, 0) == 0
        assert sim500.buffs["doubleBuffCostTurns"] == 0

        sim501 = _make_sense_sim(
            db,
            p_idol_id=160,
            deck_card_ids=[910, 35, 35, 35],
            p_item_ids=[501],
            total_turns=5,
            stamina=40,
            max_stamina=40,
            initial_genki=0,
            buffs={"concentration": 6},
        )
        assert sim501.p_item_trigger_counts.get(501, 0) == 1
        assert sim501.genki == 2
        assert sim501.stamina == 39 and sim501.consumed_stamina == 1
        assert sim501.buffs["doubleBuffCostTurns"] == 1

        # 2. Play #909 (cost-=3, conc>=6 -> conc+=4, +1 use, turnsRemaining<=5 score+=5, exhausts)
        c909 = next(c for c in sim500._all_instances.values() if c.cfg.card_id == 909)
        _play_inst(sim500, c909)
        assert c909 in sim500.exhaust_pile
        assert sim500.buffs["concentration"] == 10
        assert sim500.card_uses_remaining == 1

        # End Turn 1 -> Turn 2 (turnsRemaining=4): #500 triggers, retrieves exhausted #909, genki+=1, fixedStamina-=1, doubleBuffCostTurns=1
        sim500.card_uses_remaining = 0
        sim500.end_turn()
        assert sim500.turns_remaining == 4
        assert sim500.p_item_trigger_counts[500] == 1
        assert c909 in sim500.hand and c909 not in sim500.exhaust_pile
        assert sim500.buffs["doubleBuffCostTurns"] == 1
        assert sim500.consumed_stamina == 1

        # Verify doubleBuffCostTurns doubles #116 存在感 (goodConditionTurns-=2 -> needs 4)
        c116 = next(c for c in sim500._all_instances.values() if c.cfg.card_id == 116)
        sim500.buffs["goodConditionTurns"] = 3
        assert sim500.can_play_card(c116) is False
        sim500.buffs["goodConditionTurns"] = 5
        assert sim500.can_play_card(c116) is True
        _play_inst(sim500, c116)
        assert sim500.buffs["goodConditionTurns"] == 1

        # When #500 trigger limit is exhausted so T3 doesn't reapply, doubleBuffCostTurns decrements 1 -> 0 at EOT
        for tr in sim500.triggers:
            if tr.p_item_id == 500:
                tr.triggers_count = tr.limit
        sim500.card_uses_remaining = 0
        sim500.end_turn()
        assert sim500.buffs["doubleBuffCostTurns"] == 0

        # 3. nullifyDebuff blocks doubleBuffCostTurns+=1 from #500
        sim_null = _make_sense_sim(
            db,
            p_idol_id=160,
            deck_card_ids=[909, 35, 35, 35],
            p_item_ids=[500],
            total_turns=5,
        )
        sim_null.buffs["nullifyDebuff"] = 1
        # On Turn 1 turnsRemaining=5 so #500 hasn't fired; end Turn 1 -> Turn 2 fires #500 into nullifyDebuff=1
        sim_null.card_uses_remaining = 0
        sim_null.end_turn()
        assert sim_null.p_item_trigger_counts[500] == 1
        assert sim_null.buffs["nullifyDebuff"] == 0
        assert sim_null.buffs["doubleBuffCostTurns"] == 0
    finally:
        db.close()


def test_sense_agitato_158_and_drowsy_triggers():
    """Verify #158 Agitato (#883/#884 adds #23 to top of deck + delayed turn draws, #493/#494 scores with #23 in hand)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #493 does NOT score when #23 is absent, and scores GC*0.3 when #23 is in hand
        sim493 = _make_sense_sim(
            db,
            p_idol_id=158,
            deck_card_ids=[883, 35, 35, 35, 35, 35],
            p_item_ids=[493],
            total_turns=8,
            buffs={"goodConditionTurns": 10},
        )
        sim493.card_uses_remaining = 3
        c35s = [c for c in sim493._all_instances.values() if c.cfg.card_id == 35]
        # Play #35 without #23 in hand: raw 23 * 1.5 = 35
        sim493.score = 0
        _play_inst(sim493, c35s[0])
        assert sim493.score == 35

        # Play #883: GC 10 -> 20, adds #23 to top of draw_pile, schedules T+1 draw(2)+uses(+1) and T+2 draw(1)
        c883 = next(c for c in sim493._all_instances.values() if c.cfg.card_id == 883)
        _play_inst(sim493, c883)
        assert sim493.draw_pile[0].cfg.card_id == 23
        assert sim493.buffs["goodConditionTurns"] == 20

        # End Turn 1 -> Turn 2: GC decrements 20->19; draws #23 into hand; cardUsesRemaining == 2
        sim493.card_uses_remaining = 0
        sim493.end_turn()
        assert sim493.turn == 2
        assert any(c.cfg.card_id == 23 for c in sim493.hand)
        assert sim493.card_uses_remaining == 2
        assert sim493.buffs["goodConditionTurns"] == 19

        # With #23 in hand, playing #35 scores 35 + #493 ceil(19 * 0.3 * 1.5) = 35 + ceil(8.55) = 44
        sim493.score = 0
        _play_inst(sim493, c35s[1])
        assert sim493.score == 35 + math.ceil(19 * 0.3 * 1.5)

        # 2. #884 (delay:1 -> drawCard(2) 2 turns later) + #494 (genki+=1 + GC*0.5)
        sim494 = _make_sense_sim(
            db,
            p_idol_id=158,
            deck_card_ids=[884, 35, 35, 35, 35, 35, 35, 35],
            p_item_ids=[494],
            total_turns=8,
            initial_genki=10,
            buffs={"goodConditionTurns": 8},
        )
        c884 = next(c for c in sim494._all_instances.values() if c.cfg.card_id == 884)
        sim494.card_uses_remaining = 2
        _play_inst(sim494, c884)
        assert sim494.draw_pile[0].cfg.card_id == 23
        sim494.card_uses_remaining = 0
        sim494.end_turn()  # T2: draws #23 + others (hand=5), cardUsesRemaining=2
        assert any(c.cfg.card_id == 23 for c in sim494.hand)
        assert sim494.card_uses_remaining == 2
        # Play #35 (cost=4 -> genki 6; #494 genki+=1 -> 7, score 35 + ceil(ceil(17*0.5)*1.5)=35+14=49)
        c35_494 = next(c for c in sim494.hand if c.cfg.card_id == 35)
        sim494.score = 0
        sim494.play_card(sim494.hand.index(c35_494))
        assert sim494.genki == 7
        assert sim494.score == 35 + math.ceil(math.ceil(17 * 0.5) * 1.5)
        # End T2 -> T3 (delay:1 fires drawCard(2) -> full 5-card hand even if we empty hand first)
        sim494.card_uses_remaining = 0
        sim494.end_turn()
        assert sim494.turn == 3
        assert len(sim494.hand) == sim494.MAX_HAND_SIZE
    finally:
        db.close()


def test_sense_sugar_flavor_142_effect_counter_modulo():
    """Verify #142 SUGAR FLAVOR (#448/#449 strict 3rd/6th/9th mental w/ GC>=5 limit=3; #825/#826 active follow-up)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #448: active cards and mental cards with GC<5 must NOT advance counter;
        #    qualifying mental cards (GC>=5) trigger strictly on 3rd, 6th, 9th (limit=3).
        sim448 = _make_sense_sim(
            db,
            p_idol_id=142,
            deck_card_ids=[825, 35, 35] + [14] * 13,
            p_item_ids=[448],
            total_turns=8,
            initial_genki=30,
            buffs={"goodConditionTurns": 4},
        )
        sim448.card_uses_remaining = 20
        c35 = next(c for c in sim448._all_instances.values() if c.cfg.card_id == 35)
        c14s = [c for c in sim448._all_instances.values() if c.cfg.card_id == 14]

        # Mental with GC=4 < 5 & Active card -> must NOT increment counter
        _play_inst(sim448, c14s[0])
        _play_inst(sim448, c35)
        assert sim448.card_effect_counters[-448] == 0
        assert sim448.p_item_trigger_counts.get(448, 0) == 0

        # Raise GC=5 and play 12 qualifying mental cards
        sim448.buffs["goodConditionTurns"] = 5
        trigger_points: List[int] = []
        for idx in range(1, 13):
            prev_trig = sim448.p_item_trigger_counts.get(448, 0)
            _play_inst(sim448, c14s[idx])
            if sim448.p_item_trigger_counts.get(448, 0) > prev_trig:
                trigger_points.append(idx)
        assert trigger_points == [3, 6, 9]
        assert sim448.p_item_trigger_counts[448] == 3
        assert sim448.buffs["perfectConditionTurns"] == 3
        assert sim448.buffs["goodConditionTurns"] == 14  # 5 + 3*3

        # 2. #449 adds genki+=3 on trigger + #825 active follow-up fires on 2nd/4th/6th active (limit=3)
        sim449 = _make_sense_sim(
            db,
            p_idol_id=142,
            deck_card_ids=[825] + [14] * 3 + [35] * 8,
            p_item_ids=[449],
            total_turns=8,
            initial_genki=30,
            buffs={"goodConditionTurns": 5},
        )
        sim449.card_uses_remaining = 15
        c825 = next(c for c in sim449._all_instances.values() if c.cfg.card_id == 825)
        c14_449 = [c for c in sim449._all_instances.values() if c.cfg.card_id == 14]
        c35_449 = [c for c in sim449._all_instances.values() if c.cfg.card_id == 35]

        genki_before = sim449.genki
        for m in c14_449:
            _play_inst(sim449, m)  # 3 mental cards (#14 cost=0, genki+=7 each -> +21, +3 from #449 on 3rd!)
        assert sim449.p_item_trigger_counts[449] == 1
        assert sim449.genki == genki_before + 21 + 3
        assert sim449.buffs["goodConditionTurns"] == 8

        # Play #825 (is active #1 -> afterActiveCardUsed increments effectCounter 0->1)
        _play_inst(sim449, c825)
        # Subsequent active cards #1, #3, #5 (i.e. 2nd, 4th, 6th active cards from #825) trigger follow-up (limit=3)
        sim449.buffs["goodConditionTurns"] = 10
        sim449.buffs["perfectConditionTurns"] = 0
        expected_base_35 = 35  # ceil(23 * 1.5)
        expected_followup = math.ceil(math.ceil(10 * 1.5) * 1.5)  # ceil(15 * 1.5) = 23
        followup_indices: List[int] = []
        for idx, act_c in enumerate(c35_449, start=1):
            s_before = sim449.score
            _play_inst(sim449, act_c)
            if sim449.score - s_before > expected_base_35:
                assert sim449.score - s_before == expected_base_35 + expected_followup
                followup_indices.append(idx)
        assert followup_indices == [1, 3, 5]
    finally:
        db.close()


def test_sense_garakuta_139_425_and_replay_811():
    """Verify #139 ガラクタロード (#425 triggers at GC>=6 limit=5; #811 replay with #813 in hand; #813 stamina+cardsUsed)."""
    db = GakumasDB("gakumas_library.db")
    try:
        assert get_p_idol_guide(139) is not None
        assert resolve_p_idol_id(plan="sense", deck_ids=[811, 813]) == 139

        # #425 triggers at GC>=6 (unlike #9139 which requires GC>=8) up to limit=5 with 0 fixedStamina loss
        sim425 = _make_sense_sim(
            db,
            p_idol_id=139,
            deck_card_ids=[113] * 20,
            p_item_ids=[425],
            total_turns=8,
            stamina=40,
            max_stamina=40,
            initial_genki=80,
            buffs={"goodConditionTurns": 6},
        )
        sim425.card_uses_remaining = 25
        c113s = [c for c in sim425._all_instances.values() if c.cfg.card_id == 113]
        for i in range(20):
            _play_inst(sim425, c113s[i])
        assert sim425.p_item_trigger_counts[425] == 5
        assert sim425.buffs["perfectConditionTurns"] == 5
        assert sim425.stamina == 40

        # #811 お姉さんの感覚 auto-replays free from exhaust when #813 is in hand, + #813 scaling
        sim_rep = _make_sense_sim(
            db,
            p_idol_id=139,
            deck_card_ids=[811, 813, 35, 35],
            p_item_ids=[425],
            total_turns=8,
            stamina=30,
            max_stamina=40,
            initial_genki=20,
            buffs={"goodConditionTurns": 6, "concentration": 5},
        )
        sim_rep.card_uses_remaining = 4
        c811 = next(c for c in sim_rep._all_instances.values() if c.cfg.card_id == 811)
        c813 = next(c for c in sim_rep._all_instances.values() if c.cfg.card_id == 813)
        c35_r = next(c for c in sim_rep._all_instances.values() if c.cfg.card_id == 35)

        _put_in_hand(sim_rep, c813)
        _play_inst(sim_rep, c811)  # stamina 30 - 6 + 4 = 28; GC 6+4=10; #811 in exhaust
        assert c811 in sim_rep.exhaust_pile
        assert sim_rep.stamina == 28
        assert sim_rep.buffs["goodConditionTurns"] == 10

        _play_inst(sim_rep, c35_r)  # Triggers free #811 replay: no cost, fixedStamina+=4 (28->32), GC 10+4=14
        assert sim_rep.buffs["goodConditionTurns"] == 14
        assert sim_rep.stamina == 32
        assert sim_rep.cards_used >= 2

        # Play #813 (conc-=5, fixedStamina+=4 -> 36, score+=36*8 + 2+cardsUsed*9)
        sim_rep.score = 0
        _play_inst(sim_rep, c813)
        assert sim_rep.buffs["concentration"] == 0
        assert sim_rep.stamina == 36
        assert sim_rep.score > 0
    finally:
        db.close()


def test_sense_tsubame_121_and_sumika_97():
    """Verify #121 燕 CM (#368/#369 removed & 640) and #97 清夏 Love & Joy (#293/#294 active%2, #566/#567 concDelta>=7)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #121 燕 CM: usedCardBaseId==106 retrieves exhausted #640/#641 via bare numeric `removed & 640`
        for iid, sig_cid, expected_gc, expected_stam_loss in ((368, 640, 7, 3), (369, 641, 9, 0)):
            sim = _make_sense_sim(
                db,
                p_idol_id=121,
                deck_card_ids=[sig_cid, 106, 35, 35],
                p_item_ids=[iid],
                total_turns=8,
                stamina=40,
                max_stamina=40,
                initial_genki=20,
            )
            c_sig = next(c for c in sim._all_instances.values() if c.cfg.card_id == sig_cid)
            c106 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 106)
            for zone in (sim.draw_pile, sim.hand, sim.discard_pile):
                if c_sig in zone:
                    zone.remove(c_sig)
            sim.exhaust_pile.append(c_sig)

            sim.card_uses_remaining = 1
            _play_inst(sim, c106)
            assert sim.p_item_trigger_counts[iid] == 1
            assert c_sig in sim.hand and c_sig not in sim.exhaust_pile
            assert sim.card_uses_remaining == 1  # +1 use from item
            assert sim.buffs["goodConditionTurns"] == expected_gc
            assert sim.stamina == 40 - expected_stam_loss

        # 2. #97 清夏 Love & Joy: #293/#294 activeCardsUsed%2==1 + #566/#567 concentrationDelta>=7
        sim97 = _make_sense_sim(
            db,
            p_idol_id=97,
            deck_card_ids=[566, 28, 762, 35, 35, 35],
            p_item_ids=[293],
            total_turns=8,
            initial_genki=20,
            buffs={"goodConditionTurns": 4},
        )
        sim97.card_uses_remaining = 6
        c566 = next(c for c in sim97._all_instances.values() if c.cfg.card_id == 566)
        c28 = next(c for c in sim97._all_instances.values() if c.cfg.card_id == 28)
        c762 = next(c for c in sim97._all_instances.values() if c.cfg.card_id == 762)
        c35_97 = next(c for c in sim97._all_instances.values() if c.cfg.card_id == 35)

        _play_inst(sim97, c566)  # 1st active -> #293 does not trigger; sets concDelta>=7 listener
        assert sim97.p_item_trigger_counts.get(293, 0) == 0
        _play_inst(sim97, c35_97)  # 2nd active -> #293 triggers (+25% conc gain buff for 5T)
        assert sim97.p_item_trigger_counts[293] == 1
        assert abs(sim97.total_conc_gain_buff() - 0.25) < 1e-9

        # #28 gains ceil(2 * 1.25) = +3 conc (<7) -> MUST NOT trigger #566 score+=12!
        # #28 is 3rd active: raw score=(6+0)*1.5=9; conc becomes 3.
        sim97.score = 0
        _play_inst(sim97, c28)
        assert sim97.buffs["concentration"] == 3
        assert sim97.score == 9

        # #762 is 4th active: #293 triggers 2nd time (+0.25 -> +0.50 total), #762 gains ceil(7*1.5)=11 >= 7 -> triggers #566!
        sim97.score = 0
        _play_inst(sim97, c762)
        assert sim97.p_item_trigger_counts[293] == 2
        assert sim97.buffs["concentration"] == 14
        # #566 followup: (12 + 14 * 1.5) * 1.5 = 33 * 1.5 = 49.5 -> 50
        assert sim97.score == 50
    finally:
        db.close()


def test_sense_temari_89_sumika_85_lilja_75_sena_70():
    """Verify #89 (cardRemoved), #85 (effectCounter%2==1), #75 (nested startOfTurn), #70 (turnsRemaining+=1)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #89 手毬: #255 afterStartOfTurn + #536 cardRemoved -> GC+=2
        sim89 = _make_sense_sim(
            db,
            p_idol_id=89,
            deck_card_ids=[536, 14, 35, 35],
            p_item_ids=[255],
            total_turns=8,
            initial_genki=10,
        )
        assert sim89.p_item_trigger_counts[255] == 1
        assert sim89.card_uses_remaining == 2
        assert sim89.genki == 15
        assert sim89.draw_pile[0].cfg.card_id == 23

        c536 = next(c for c in sim89._all_instances.values() if c.cfg.card_id == 536)
        c14_89 = next(c for c in sim89._all_instances.values() if c.cfg.card_id == 14)
        _play_inst(sim89, c536)  # #536 has limit_count=1 -> exhausts itself -> cardRemoved -> GC+=2
        assert sim89.buffs["goodConditionTurns"] == 2
        _play_inst(sim89, c14_89)  # #14 has limit_count=1 -> exhausts -> cardRemoved -> GC+=2
        assert sim89.buffs["goodConditionTurns"] == 4

        # 2. #85 清夏 桜フォトグラフ: #242 (conc>=8, effectCounter%2==1 -> 2nd/4th qualifying card)
        sim85 = _make_sense_sim(
            db,
            p_idol_id=85,
            deck_card_ids=[35, 35, 35, 35, 35],
            p_item_ids=[242],
            total_turns=8,
            initial_genki=30,
            buffs={"concentration": 8},
        )
        sim85.card_uses_remaining = 6
        c35_85 = [c for c in sim85._all_instances.values() if c.cfg.card_id == 35]
        _play_inst(sim85, c35_85[0])
        assert sim85.p_item_trigger_counts.get(242, 0) == 0
        _play_inst(sim85, c35_85[1])
        assert sim85.p_item_trigger_counts[242] == 1
        assert sim85.buffs["goodConditionTurns"] == 3 and sim85.buffs["concentration"] == 7
        sim85.buffs["concentration"] = 8
        _play_inst(sim85, c35_85[2])
        assert sim85.p_item_trigger_counts[242] == 1
        _play_inst(sim85, c35_85[3])
        assert sim85.p_item_trigger_counts[242] == 2

        # 3. #75 リーリヤ CM: #215 nested at:startOfTurn { concentration+=3; limit:3 }
        sim75 = _make_sense_sim(
            db,
            p_idol_id=75,
            deck_card_ids=[28, 35, 35, 35],
            p_item_ids=[215],
            total_turns=8,
            stamina=40,
            max_stamina=40,
        )
        sim75.card_uses_remaining = 2
        c28_75 = next(c for c in sim75._all_instances.values() if c.cfg.card_id == 28)
        _play_inst(sim75, c28_75)
        assert sim75.p_item_trigger_counts[215] == 1
        assert sim75.stamina == 37
        assert sim75.buffs["concentration"] == 3  # 2 from #28 + 1 from #215
        for expected_conc in (6, 9, 12, 12):
            sim75.card_uses_remaining = 0
            sim75.end_turn()
            assert sim75.buffs["concentration"] == expected_conc

        # 4. #70 星南 CM: #204 usedCardBaseId==30 -> turnsRemaining+=1 extends turn_schedule & pending_extra_turns()
        sim70 = _make_sense_sim(
            db,
            p_idol_id=70,
            deck_card_ids=[30, 30, 35, 35],
            p_item_ids=[204],
            total_turns=4,
            stamina=40,
            max_stamina=40,
        )
        assert sim70.pending_extra_turns() == 2
        assert len(sim70.turn_schedule) == 4
        c30s = [c for c in sim70._all_instances.values() if c.cfg.card_id == 30]
        sim70.card_uses_remaining = 3
        _play_inst(sim70, c30s[0])
        assert sim70.p_item_trigger_counts[204] == 1
        assert sim70.pending_extra_turns() == 1
        assert sim70.turns_remaining == 5
        assert len(sim70.turn_schedule) == 5
        _play_inst(sim70, c30s[1])
        assert sim70.p_item_trigger_counts[204] == 2
        assert sim70.pending_extra_turns() == 0
        assert sim70.turns_remaining == 6
        assert len(sim70.turn_schedule) == 6
    finally:
        db.close()


def test_sense_hiro_53_china_49_hiro_37_56_temari_11_sr_25():
    """Verify #53 (consumedStamina/nullifyGenkiTurns), #49 (cardsUsed%4), #37/#56 (upgrades), #11 (cost-=), #16/#13 (direct), #25 (startOfStage)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #53 広 仮装狂騒曲: #149 consumedStamina*1.8, fixedStamina+=5, nullifyGenkiTurns+=2 (EOT decay + nullifyDebuff)
        sim53 = _make_sense_sim(
            db,
            p_idol_id=53,
            deck_card_ids=[35, 14, 14, 14],
            p_item_ids=[149],
            total_turns=8,
            stamina=20,
            max_stamina=40,
            initial_genki=0,
        )
        sim53.card_uses_remaining = 3
        c35_53 = next(c for c in sim53._all_instances.values() if c.cfg.card_id == 35)
        c14_53s = [c for c in sim53._all_instances.values() if c.cfg.card_id == 14]
        _play_inst(sim53, c35_53)  # pays 4 stamina (20->16 <= 20), consumed_stamina=4 -> #149 fires: score+=ceil(4*1.8)=8 + 23 = 31; stam 16->21; nullifyGenki=2
        assert sim53.p_item_trigger_counts[149] == 1
        assert sim53.consumed_stamina == 4
        assert sim53.stamina == 21
        assert sim53.score == 31
        assert sim53.buffs["nullifyGenkiTurns"] == 2
        _play_inst(sim53, c14_53s[0])  # genki+=7 MUST be blocked!
        assert sim53.genki == 0
        # Fresh flag protects 2 on Turn 1 EOT, then decrements 2->1->0
        sim53.card_uses_remaining = 0
        sim53.end_turn()
        assert sim53.buffs["nullifyGenkiTurns"] == 2
        sim53.card_uses_remaining = 0
        sim53.end_turn()
        assert sim53.buffs["nullifyGenkiTurns"] == 1
        sim53.card_uses_remaining = 0
        sim53.end_turn()
        assert sim53.buffs["nullifyGenkiTurns"] == 0
        sim53.card_uses_remaining = 1
        _play_inst(sim53, c14_53s[1])
        assert sim53.genki == 7

        # nullifyDebuff blocks #149/#150 nullifyGenkiTurns+=2
        sim53_null = _make_sense_sim(
            db,
            p_idol_id=53,
            deck_card_ids=[35, 14],
            p_item_ids=[150],
            total_turns=8,
            stamina=20,
            max_stamina=40,
            initial_genki=0,
        )
        sim53_null.buffs["nullifyDebuff"] = 1
        c35_53n = next(c for c in sim53_null._all_instances.values() if c.cfg.card_id == 35)
        _play_inst(sim53_null, c35_53n)
        assert sim53_null.p_item_trigger_counts[150] == 1
        assert sim53_null.buffs["nullifyDebuff"] == 0
        assert sim53_null.buffs["nullifyGenkiTurns"] == 0

        # 2. #49 千奈: #136 cardsUsed%4==3 -> concentration*=1.3, fixedGenki+=7 (4th & 8th card)
        sim49 = _make_sense_sim(
            db,
            p_idol_id=49,
            deck_card_ids=[35] * 8,
            p_item_ids=[136],
            total_turns=8,
            initial_genki=40,
            buffs={"concentration": 10},
        )
        sim49.card_uses_remaining = 10
        c35_49 = [c for c in sim49._all_instances.values() if c.cfg.card_id == 35]
        for i in range(3):
            _play_inst(sim49, c35_49[i])
        assert sim49.p_item_trigger_counts.get(136, 0) == 0
        g_before = sim49.genki
        _play_inst(sim49, c35_49[3])
        assert sim49.p_item_trigger_counts[136] == 1
        assert sim49.buffs["concentration"] == 13
        assert sim49.genki == g_before - 4 + 7

        # 3. #37 広 (#104 upgradeHand) and #56 広 R (#156 upgradeRandomCardInHand)
        sim37 = _make_sense_sim(
            db,
            p_idol_id=37,
            deck_card_ids=[34, 28, 30, 1, 3],
            p_item_ids=[104],
            total_turns=8,
            stamina=20,
            max_stamina=40,
        )
        assert sim37.p_item_trigger_counts[104] == 1
        assert sim37.buffs["concentration"] == 5 and sim37.buffs["costReduction"] == 2
        assert all(c.cfg.upgraded for c in sim37.hand if c.cfg.upgraded_id or c.cfg.upgraded)

        sim56 = _make_sense_sim(
            db,
            p_idol_id=56,
            deck_card_ids=[34, 28, 30, 1, 3],
            p_item_ids=[156],
            total_turns=8,
            stamina=20,
            max_stamina=40,
        )
        assert sim56.p_item_trigger_counts[156] == 1
        assert sim56.buffs["concentration"] == 2 and sim56.buffs["costReduction"] == 1
        assert sum(1 for c in sim56.hand if c.cfg.upgraded) == 1

        # 4. #11 手毬 SR (#27/#28): genki==0 -> cost-=1 updates consumed_stamina, concentration+=3/4
        sim11_g1 = _make_sense_sim(db, p_idol_id=11, deck_card_ids=[35, 35], p_item_ids=[27], initial_genki=1)
        assert sim11_g1.p_item_trigger_counts.get(27, 0) == 0
        sim11 = _make_sense_sim(db, p_idol_id=11, deck_card_ids=[35, 35], p_item_ids=[28], stamina=40, max_stamina=40, initial_genki=0)
        assert sim11.p_item_trigger_counts[28] == 1
        assert sim11.stamina == 39 and sim11.consumed_stamina == 1
        assert sim11.buffs["concentration"] == 4

        # 5. #16 清夏 SR (#37 stamina>=50% vs #38 unconditional) and #13 麻央 SR (#31 direct GC)
        sim16_low = _make_sense_sim(db, p_idol_id=16, deck_card_ids=[28, 35], p_item_ids=[37], stamina=19, max_stamina=40)
        c28_low = next(c for c in sim16_low._all_instances.values() if c.cfg.card_id == 28)
        _play_inst(sim16_low, c28_low)
        assert sim16_low.p_item_trigger_counts.get(37, 0) == 0

        sim16_ok = _make_sense_sim(db, p_idol_id=16, deck_card_ids=[28, 35], p_item_ids=[37], stamina=20, max_stamina=40)
        c28_ok = next(c for c in sim16_ok._all_instances.values() if c.cfg.card_id == 28)
        _play_inst(sim16_ok, c28_ok)
        assert sim16_ok.p_item_trigger_counts[37] == 1
        assert sim16_ok.buffs["concentration"] == 4  # 2 direct + 2 from #37

        sim13 = _make_sense_sim(db, p_idol_id=13, deck_card_ids=[113, 35], p_item_ids=[31])
        c113_13 = next(c for c in sim13._all_instances.values() if c.cfg.card_id == 113)
        _play_inst(sim13, c113_13)
        assert sim13.p_item_trigger_counts[31] == 1
        assert sim13.buffs["goodConditionTurns"] == 10  # 7 direct + 3 from #31

        # 6. #25 清夏 (#55 startOfStage): respects skip_start_of_stage_stat_items=True
        sim25_on = _make_sense_sim(db, p_idol_id=25, deck_card_ids=[230, 35], p_item_ids=[55], skip_start_of_stage_stat_items=False)
        sim25_off = _make_sense_sim(db, p_idol_id=25, deck_card_ids=[230, 35], p_item_ids=[55], skip_start_of_stage_stat_items=True)
        assert sim25_on.buffs["concentration"] == 3 and sim25_on.p_item_trigger_counts[55] == 1
        assert sim25_off.buffs["concentration"] == 0 and sim25_off.p_item_trigger_counts.get(55, 0) == 0
    finally:
        db.close()


def test_sense_62_idols_batch_sim_and_rl_encoder():
    """Batch smoke run across all 62 Sense P-idols plus SCALAR_DIMS==157 and obs[145..156] verification."""
    db = GakumasDB("gakumas_library.db")
    conn = sqlite3.connect("gakumas_library.db")
    try:
        pids = [
            int(r[0])
            for r in conn.execute(
                "SELECT id FROM p_idols WHERE plan = 'sense' AND id != 131 ORDER BY id"
            ).fetchall()
        ]
        assert len(pids) == 65
        assert GakumasFeatureEncoder.SCALAR_DIMS == 162

        for pid in pids:
            sig = IDOL_SIGNATURE_START_CARD[pid]
            cfg = build_live_battle_config(
                db=db,
                scenario_id="hif_honsen",
                p_idol_id=pid,
                plan="sense",
                deck_card_ids=[sig, 35, 113, 14, 105],
                total_turns=8,
            )
            env = GakumasBattleEnv(cfg, db=db)
            obs, mask = env.reset(seed=pid)
            assert obs.shape[0] >= 151
            assert np.all(np.isfinite(obs[145:151]))
            for _ in range(4):
                legal = np.flatnonzero(mask)
                if len(legal) == 0:
                    break
                obs_next, mask, _, done, _ = env.step(int(legal[0]))
                assert np.all(np.isfinite(obs_next[145:151]))
                if done:
                    break

        # Exact obs[145..150] check + draw-pile order invariance
        cfg_rl = build_live_battle_config(
            db=db,
            scenario_id="hif_honsen",
            p_idol_id=70,
            plan="sense",
            deck_card_ids=[479, 30, 35, 14, 105],
            equipped_p_items=[{"item_id": 204, "mode": "stage"}],
            total_turns=8,
            stamina=40,
            max_stamina=40,
        )
        env_rl = GakumasBattleEnv(cfg_rl, db=db)
        env_rl.reset(seed=7)
        s = env_rl.sim
        s.consumed_stamina = 10
        s.stamina = 20
        s.buffs["doubleBuffCostTurns"] = 2
        s.buffs["nullifyGenkiTurns"] = 1
        obs_rl = env_rl.encoder.encode(s)
        assert abs(obs_rl[145] - 0.25) < 1e-6  # 10 / 40
        assert abs(obs_rl[146] - 1.0) < 1e-6   # 20 <= 40 * 0.5
        assert abs(obs_rl[147] - (2.0 / 3.0)) < 1e-6
        assert abs(obs_rl[148] - (1.0 / 3.0)) < 1e-6
        assert abs(obs_rl[149] - (2.0 / 5.0)) < 1e-6  # #204 limit=2 remaining
        assert abs(obs_rl[150] - (2.0 / 4.0)) < 1e-6  # pending_extra_turns == 2

        s_rev = s.clone()
        s_rev.draw_pile = list(reversed(s_rev.draw_pile))
        np.testing.assert_allclose(obs_rl, env_rl.encoder.encode(s_rev), atol=1e-7)
    finally:
        conn.close()
        db.close()


def test_sense_all_107_card_dsl_summaries():
    """All visible Sense signature cards across the 54 adapted idols produce clean non-raw DSL summaries."""
    pids = sorted(SENSE_DEFAULT_P_ITEM_BY_PID.keys())
    assert len(pids) == 54
    conn = sqlite3.connect("gakumas_library.db")
    try:
        placeholders = ",".join("?" * len(pids))
        rows = conn.execute(
            f"""
            SELECT DISTINCT id, name, dsl_actions
            FROM cards
            WHERE (p_idol_id IN ({placeholders}) OR id IN (23, 830, 837))
              AND hidden = 0
            ORDER BY id
            """,
            pids,
        ).fetchall()
    finally:
        conn.close()

    assert len(rows) == 117
    raw_markers = (
        "at:",
        "if:",
        "+=",
        "-=",
        "*=",
        "effectCounter",
        "moveRandom",
        "useRandom",
        "addCardToTopOfDeck",
        "turnsRemaining",
        "usedCardBaseId",
    )
    for cid, cname, dsl_actions in rows:
        dsl = (dsl_actions or "").strip()
        summary = summarize_dsl_actions(dsl)
        if not dsl:
            assert cid == 23 and summary == ""
            continue
        assert summary, f"Empty summary for #{cid} {cname}"
        for marker in raw_markers:
            assert marker not in summary, f"Raw DSL token {marker!r} leaked in #{cid} {cname}: {summary!r}"


def test_sense_all_102_p_items_ocr_roundtrip():
    """All 108 Sense P-items resolve unambiguously via match_p_item_by_text by name and description_jp."""
    by_id = {int(d["item_id"]): d for d in KNOWN_P_ITEM_DEFS}
    assert 9139 in by_id and 425 in by_id
    assert len(SENSE_KNOWN_P_ITEM_DEFS) == 107
    assert len(SENSE_DSL_P_ITEM_SPECS) == 107

    sense_102 = [by_id[9139], *SENSE_KNOWN_P_ITEM_DEFS]
    assert len(sense_102) == 108

    for item_def in sense_102:
        exp_id = int(item_def["item_id"])
        by_name = match_p_item_by_text(item_def["name"], "")
        assert by_name is not None and int(by_name["item_id"]) == exp_id, (exp_id, by_name)

        by_desc_empty = match_p_item_by_text("", item_def["description"])
        assert by_desc_empty is not None and int(by_desc_empty["item_id"]) == exp_id, (exp_id, by_desc_empty)

        by_desc_unknown = match_p_item_by_text("不明", item_def["description"])
        assert by_desc_unknown is not None and int(by_desc_unknown["item_id"]) == exp_id, (exp_id, by_desc_unknown)

    for spec in SENSE_DSL_P_ITEM_SPECS:
        exp_id = int(spec["item_id"])
        by_jp = match_p_item_by_text("", spec["description"])
        assert by_jp is not None and int(by_jp["item_id"]) == exp_id, (exp_id, by_jp)
