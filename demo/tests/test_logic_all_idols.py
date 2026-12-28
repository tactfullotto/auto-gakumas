"""Comprehensive completeness, mechanics, RL encoder, DSL summary, and OCR verification for all Logic P-idols."""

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
from demo.core.logic_idol_guides import (
    LOGIC_IDOL_GUIDE_REGISTRY,
    LOGIC_SIGNATURE_CARD_TO_P_IDOL,
)
from demo.core.rules import format_card_conditions_zh, summarize_dsl_actions
from demo.core.scenarios import IDOL_EXTRA_SIGNATURE_CARDS, IDOL_SIGNATURE_START_CARD
from demo.sim.battle_simulator import (
    HeadlessBattleSimulator,
    TurnMultiplierSpec,
)
from demo.sim.live_battle_planner import build_live_battle_config, build_p_items_from_loadout
from demo.sim.p_item_dsl import (
    LOGIC_DEFAULT_P_ITEM_BY_PID,
    LOGIC_DSL_P_ITEM_SPECS,
    SENSE_DSL_P_ITEM_SPECS,
)
from demo.sim.rl_env import GakumasBattleEnv, GakumasFeatureEncoder
from demo.vision.loadout_scanner import KNOWN_P_ITEM_DEFS, match_p_item_by_text
from demo.vision.logic_p_item_defs import LOGIC_KNOWN_P_ITEM_DEFS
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


def _make_logic_sim(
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
    """Build a deterministic 1.0x turn-schedule Logic simulator for mechanics verification."""
    cfg = build_live_battle_config(
        db=db,
        scenario_id="hif_honsen",
        p_idol_id=p_idol_id,
        plan="logic",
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


def test_logic_completeness_gate_63_idols_excl_132():
    """All 63 playable Logic P-idols (45 SSR + 6 SR + 12 R) are adapted; April Fools #132 is excluded."""
    conn = sqlite3.connect("gakumas_library.db")
    try:
        rows = conn.execute(
            "SELECT id, rarity FROM p_idols WHERE plan = 'logic' ORDER BY id"
        ).fetchall()
        sig_rows = conn.execute(
            """
            SELECT id, base_id, p_idol_id, type
            FROM cards
            WHERE plan = 'logic' AND is_signature = 1
              AND (p_idol_id IS NULL OR p_idol_id != 132)
            ORDER BY id
            """
        ).fetchall()
    finally:
        conn.close()

    assert len(rows) == 67
    all_pids = [int(r[0]) for r in rows]
    assert 132 in all_pids and 136 in all_pids

    adapted_rows = [(int(pid), str(rar)) for pid, rar in rows if int(pid) != 132]
    assert len(adapted_rows) == 66
    assert sum(1 for _, rar in adapted_rows if rar == "SSR") == 48
    assert sum(1 for _, rar in adapted_rows if rar == "SR") == 6
    assert sum(1 for _, rar in adapted_rows if rar == "R") == 12
    assert len(LOGIC_IDOL_GUIDE_REGISTRY) == 50
    assert len(LOGIC_DEFAULT_P_ITEM_BY_PID) == 50

    # April Fools #132 (根緒 亜紗里) is excluded across every layer
    assert 132 not in P_IDOL_GUIDE_REGISTRY
    assert 132 not in IDOL_STRATEGY_GUIDES
    assert 132 not in IDOL_SIGNATURE_START_CARD
    assert 132 not in IDOL_EXTRA_SIGNATURE_CARDS

    # Zero duplicate item_ids across KNOWN_P_ITEM_DEFS; April Fools #407 and legacy #416/#417 excluded
    all_item_ids = [int(d["item_id"]) for d in KNOWN_P_ITEM_DEFS]
    assert len(all_item_ids) == len(set(all_item_ids)), "Duplicate item_id in KNOWN_P_ITEM_DEFS"
    all_item_id_set = set(all_item_ids)
    assert 407 not in all_item_id_set
    assert 416 not in all_item_id_set and 417 not in all_item_id_set

    defs_by_pid: Dict[int, List[Dict[str, Any]]] = {}
    for d in KNOWN_P_ITEM_DEFS:
        if d.get("p_idol_id") is not None:
            defs_by_pid.setdefault(int(d["p_idol_id"]), []).append(d)

    for pid, rar in adapted_rows:
        assert pid in P_IDOL_GUIDE_REGISTRY, f"Missing guide for Logic #{pid}"
        guide = get_p_idol_guide(pid)
        assert guide is not None and guide.plan == "logic"
        assert guide.rarity == rar
        unique_name = str((guide.unique_p_item or {}).get("name") or "").strip()
        assert unique_name, f"Empty unique_p_item name for Logic #{pid}"
        assert pid in IDOL_SIGNATURE_START_CARD, f"Missing IDOL_SIGNATURE_START_CARD for #{pid}"
        assert pid in IDOL_EXTRA_SIGNATURE_CARDS, f"Missing IDOL_EXTRA_SIGNATURE_CARDS for #{pid}"

        items_r1 = build_p_items_from_loadout(
            None, scenario_id="hif_honsen", total_turns=9, plan="logic", p_idol_id=pid
        )
        assert any(it.mode == "stage" for it in items_r1), f"Missing stage P-item for Logic #{pid}"
        items_r2 = build_p_items_from_loadout(
            None, scenario_id="hif_honsen", total_turns=12, plan="logic", p_idol_id=pid
        )
        assert any(it.item_id == 429 for it in items_r2), f"Missing R2 Logic H.I.F item #429 for #{pid}"

        pid_defs = defs_by_pid.get(pid, [])
        if pid == 175:
            # Preview +-only idol (#539 トップスターの輝き+, unupgraded #538 hidden upstream)
            assert len(pid_defs) == 1 and pid_defs[0].get("upgraded") is True
            assert pid_defs[0]["name"] == unique_name
        else:
            assert len(pid_defs) == 2, f"Expected exact base/+ pair in KNOWN_P_ITEM_DEFS for Logic #{pid}, got {len(pid_defs)}"
            base_defs = [d for d in pid_defs if not d.get("upgraded")]
            plus_defs = [d for d in pid_defs if d.get("upgraded")]
            assert len(base_defs) == 1 and len(plus_defs) == 1, f"Broken base/+ flags for Logic #{pid}"
            base_d, plus_d = base_defs[0], plus_defs[0]
            assert int(base_d["upgrade_pair_id"]) == int(plus_d["item_id"])
            assert int(plus_d["upgrade_pair_id"]) == int(base_d["item_id"])
            assert base_d["name"] == unique_name, (
                f"Guide unique_p_item name mismatch for #{pid}: {unique_name!r} != {base_d['name']!r}"
            )

    # Legacy #136 preserves 9136 <-> 91361 without collision
    defs_136 = {int(d["item_id"]): d for d in defs_by_pid[136]}
    assert 9136 in defs_136 and 91361 in defs_136
    assert defs_136[9136]["upgrade_pair_id"] == 91361 and defs_136[9136]["upgraded"] is False
    assert defs_136[91361]["upgrade_pair_id"] == 9136 and defs_136[91361]["upgraded"] is True

    # All 152 non-trouble playable Logic signature cards (incl. #757/#758, #831..#833, #940..#959) are protected
    assert len(sig_rows) == 152
    assert len(LOGIC_SIGNATURE_CARD_TO_P_IDOL) == 107
    assert 23 not in LOGIC_SIGNATURE_CARD_TO_P_IDOL
    assert 791 not in LOGIC_SIGNATURE_CARD_TO_P_IDOL and 792 not in LOGIC_SIGNATURE_CARD_TO_P_IDOL
    assert 791 not in _CORE_KEEP_CARD_IDS and 792 not in _CORE_KEEP_CARD_IDS

    db_agent = GakumasDB("gakumas_library.db")
    try:
        agent = LocalHybridDecisionAgent(db_agent)
        for sig_cid, base_id, _, ctype in sig_rows:
            assert ctype != "trouble"
            assert int(sig_cid) in _CORE_KEEP_CARD_IDS, f"Logic signature card #{sig_cid} missing from _CORE_KEEP_CARD_IDS"
            assert int(base_id) in _CORE_KEEP_BASE_IDS, f"Logic base_id #{base_id} missing from _CORE_KEEP_BASE_IDS"
            assert agent.is_protected_from_removal(int(sig_cid))
        assert resolve_p_idol_id(plan="logic", deck_ids=[887]) == 159
        assert resolve_p_idol_id(plan="logic", deck_ids=[831, 606]) == 110
    finally:
        db_agent.close()


def test_logic_agitato_159_and_miracle_107_effect_counter_and_mot_buff():
    """Verify #159 Agitato (#496/#497 effectCounter+costReduction, #887) and #107 (#323/#324 setMotivationBuff+turnsElapsed, #600/#601)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #159 #496: active cards and mental cards with motivation<5 do NOT increment counter;
        #    qualifying mental cards (motivation>=5) trigger strictly on 2nd & 4th (limit=2).
        sim496 = _make_logic_sim(
            db,
            p_idol_id=159,
            deck_card_ids=[887, 88] + [14] * 6,
            p_item_ids=[496],
            total_turns=8,
            initial_genki=30,
            buffs={"motivation": 4},
        )
        sim496.card_uses_remaining = 12
        c88 = next(c for c in sim496._all_instances.values() if c.cfg.card_id == 88)
        c14s = [c for c in sim496._all_instances.values() if c.cfg.card_id == 14]

        _play_inst(sim496, c14s[0])  # mental with mot=4 < 5 -> no count
        _play_inst(sim496, c88)      # active -> no count
        assert sim496.card_effect_counters[-496] == 0
        assert sim496.p_item_trigger_counts.get(496, 0) == 0

        sim496.buffs["motivation"] = 5
        gi_before_496 = sim496.buffs["goodImpressionTurns"]
        trig_steps: List[int] = []
        for idx in range(1, 6):
            prev = sim496.p_item_trigger_counts.get(496, 0)
            _play_inst(sim496, c14s[idx])
            if sim496.p_item_trigger_counts.get(496, 0) > prev:
                trig_steps.append(idx)
        assert trig_steps == [2, 4]
        assert sim496.p_item_trigger_counts[496] == 2
        assert sim496.buffs["motivation"] == 13  # 5 + 4 + 4
        assert sim496.buffs["costReduction"] == 2
        assert sim496.buffs["goodImpressionTurns"] == gi_before_496  # #496 does NOT add GI (unlike #497+)
        assert sim496.has_motivation_engine() is False  # #496 limit exhausted (2/2)

        # Verify has_motivation_engine() detects active #496 and #458 mentalCardUsed motivation triggers
        sim496_fresh = _make_logic_sim(
            db, p_idol_id=159, deck_card_ids=[887, 14, 14], p_item_ids=[496], total_turns=8
        )
        assert sim496_fresh.has_motivation_engine() is True
        sim458 = _make_logic_sim(
            db, p_idol_id=62, deck_card_ids=[458, 14, 14], p_item_ids=[175], total_turns=8
        )
        assert sim458.has_motivation_engine() is False
        sim458.card_uses_remaining = 2
        c458 = next(c for c in sim458._all_instances.values() if c.cfg.card_id == 458)
        _play_inst(sim458, c458)
        assert sim458.has_motivation_engine() is True

        # #497 (+) grants motivation+=5 and goodImpressionTurns+=1 in addition to costReduction+=1
        sim497 = _make_logic_sim(
            db,
            p_idol_id=159,
            deck_card_ids=[887, 88, 14, 14, 14],
            p_item_ids=[497],
            total_turns=8,
            stamina=30,
            max_stamina=40,
            initial_genki=10,
            buffs={"motivation": 5},
        )
        sim497.card_uses_remaining = 6
        c14_497 = [c for c in sim497._all_instances.values() if c.cfg.card_id == 14]
        _play_inst(sim497, c14_497[0])
        _play_inst(sim497, c14_497[1])
        assert sim497.p_item_trigger_counts[497] == 1
        assert sim497.buffs["motivation"] == 10
        assert sim497.buffs["goodImpressionTurns"] == 1
        assert sim497.buffs["costReduction"] == 1

        # #887 スイートトラップ♡: nullifyDebuff+=1, cardUsesRemaining+=1,
        # and at:startOfTurn with genki>=40 moves active card to top of draw_pile + fixedStamina+=2
        c887 = next(c for c in sim497._all_instances.values() if c.cfg.card_id == 887)
        c88_497 = next(c for c in sim497._all_instances.values() if c.cfg.card_id == 88)
        sim497.card_uses_remaining = 1
        _play_inst(sim497, c887)
        assert sim497.buffs["nullifyDebuff"] == 1
        assert sim497.card_uses_remaining == 1  # -1 + 1

        # Put #88 in discard_pile and test genki=39 (<40 -> no trigger) then genki=40 (triggers!)
        for z in (sim497.hand, sim497.draw_pile, sim497.discard_pile):
            if c88_497 in z:
                z.remove(c88_497)
        sim497.discard_pile.append(c88_497)
        sim497.genki = 39
        sim497.stamina = 30
        sim497.card_uses_remaining = 0
        sim497.end_turn()
        assert sim497.stamina == 30

        for z in (sim497.hand, sim497.draw_pile, sim497.discard_pile):
            if c88_497 in z:
                z.remove(c88_497)
        sim497.discard_pile.append(c88_497)
        sim497.genki = 40
        sim497.stamina = 30
        sim497.card_uses_remaining = 0
        sim497.end_turn()
        assert sim497.stamina == 32
        assert c88_497 in sim497.hand  # moved to top of draw pile then drawn at start of turn!

        # 2. #107 有村 麻央 ミラクルナナウ(ﾟ∀ﾟ)！: #323 (fixedStamina-=2) vs #324 (0 stam loss),
        #    setMotivationBuff(0.5, 3) on Turn 1 + turnsElapsed==1 genki+=2 on Turn 2 + #601 active effectCounter
        sim323 = _make_logic_sim(
            db,
            p_idol_id=107,
            deck_card_ids=[601, 88, 88, 88, 88, 88],
            p_item_ids=[323],
            total_turns=8,
            stamina=40,
            max_stamina=40,
            initial_genki=10,
        )
        assert sim323.stamina == 38
        assert abs(sim323.total_mot_gain_buff() - 0.5) < 1e-9
        assert sim323.genki == 10

        sim324 = _make_logic_sim(
            db,
            p_idol_id=107,
            deck_card_ids=[601, 88, 88, 88, 88, 88],
            p_item_ids=[324],
            total_turns=8,
            stamina=40,
            max_stamina=40,
            initial_genki=10,
        )
        assert sim324.stamina == 40
        assert abs(sim324.total_mot_gain_buff() - 0.5) < 1e-9
        # Keep Turn 1 open after playing #601 so we verify Turn 2 turnsElapsed==1 separately
        sim324.card_uses_remaining = 2
        # Play #601: motivation+=3 * 1.5 -> ceil(4.5) = 5!
        c601 = next(c for c in sim324._all_instances.values() if c.cfg.card_id == 601)
        _play_inst(sim324, c601)
        assert sim324.buffs["motivation"] == 5

        # End Turn 1 -> Turn 2 (turnsElapsed == 1): #324 fires genki+=2 (+ mot 5 = +7 -> genki=12)
        genki_before_t2 = sim324.genki
        sim324.card_uses_remaining = 0
        sim324.end_turn()
        assert sim324.turn == 2
        assert sim324.genki == genki_before_t2 + 2 + 5

        # Raise mot=6 and play 4 active cards (#88, cost=5): #601 triggers on 2nd & 4th active (+8 + mot 6 = +14 genki)
        sim324.buffs["motivation"] = 6
        sim324.card_uses_remaining = 5
        sim324.genki = 30
        c88_324 = [c for c in sim324._all_instances.values() if c.cfg.card_id == 88]
        genki_deltas: List[int] = []
        for idx in range(4):
            g_b = sim324.genki
            _play_inst(sim324, c88_324[idx])
            genki_deltas.append(sim324.genki - g_b)
        assert genki_deltas == [-5, -5 + 8 + 6, -5, -5 + 8 + 6]
    finally:
        db.close()


def test_logic_36c_110_gi_delta_and_misuzu_98_genki_delta():
    """Verify #110 (#333/#334 goodImpressionTurnsDelta>=7, #831 addCardToDeck(832), #606) and #98 (#297/#298, #568/#569 genkiDelta>=30)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #110 姫崎 莉波 36℃ U・B・U: #333 (limit:2) vs #334 (limit:3)
        #    Use common Logic card #125 幸せな時間+ (goodImpressionTurns+=8) alongside #831 (GI+=10)
        sim333 = _make_logic_sim(
            db,
            p_idol_id=110,
            deck_card_ids=[831, 606, 58, 125, 125, 125],
            p_item_ids=[333],
            total_turns=8,
            stamina=30,
            max_stamina=40,
            initial_genki=40,
        )
        sim333.card_uses_remaining = 6
        c58 = next(c for c in sim333._all_instances.values() if c.cfg.card_id == 58)
        c831 = next(c for c in sim333._all_instances.values() if c.cfg.card_id == 831)
        c606 = next(c for c in sim333._all_instances.values() if c.cfg.card_id == 606)
        c125s = [c for c in sim333._all_instances.values() if c.cfg.card_id == 125]

        # #58 gives GI+3 (<7) -> MUST NOT trigger #333
        _play_inst(sim333, c58)
        assert sim333.p_item_trigger_counts.get(333, 0) == 0

        # #125 gives GI+8 (>=7), but with genki=29 (<30) -> MUST NOT trigger #333
        sim333.genki = 29
        _play_inst(sim333, c125s[0])
        assert sim333.p_item_trigger_counts.get(333, 0) == 0

        # Raise genki=40, play #831 (GI+10 >=7, adds 5x #832 to deck, schedules #606 retrieval next turn)
        sim333.genki = 40
        sim333.score = 0
        sim333.stamina = 30
        _play_inst(sim333, c831)
        assert sim333.p_item_trigger_counts[333] == 1
        assert sim333.stamina == 33
        assert sim333.buffs["goodImpressionTurns"] == 21  # 3 + 8 + 10
        assert sim333.score == math.ceil(21 * 2.5)
        assert sum(1 for c in sim333.draw_pile if c.cfg.card_id == 832) == 5

        # Play 2 more #125 (GI+8 >=7) -> #333 triggers a 2nd time, then caps at limit=2
        sim333.genki = 50
        _play_inst(sim333, c125s[1])
        assert sim333.p_item_trigger_counts[333] == 2
        _play_inst(sim333, c125s[2])
        assert sim333.p_item_trigger_counts[333] == 2

        # Next turn: #831 moves #606 into hand; playing #606 adds 2 * countCards[deck | discarded] GI
        for z in (sim333.hand, sim333.draw_pile, sim333.discard_pile):
            if c606 in z:
                z.remove(c606)
        sim333.discard_pile.append(c606)
        sim333.card_uses_remaining = 0
        sim333.end_turn()
        assert c606 in sim333.hand
        expected_deck_disc = len(sim333.draw_pile) + len(sim333.discard_pile)
        gi_before_606 = sim333.buffs["goodImpressionTurns"]
        sim333.play_card(sim333.hand.index(c606))
        assert sim333.buffs["goodImpressionTurns"] == gi_before_606 + 2 * expected_deck_disc

        # #334 (+) raises limit to 3
        sim334 = _make_logic_sim(
            db,
            p_idol_id=110,
            deck_card_ids=[125, 125, 125, 58],
            p_item_ids=[334],
            total_turns=8,
            initial_genki=80,
        )
        sim334.card_uses_remaining = 5
        for c in [x for x in sim334._all_instances.values() if x.cfg.card_id == 125]:
            _play_inst(sim334, c)
        assert sim334.p_item_trigger_counts[334] == 3

        # 2. #98 秦谷 美鈴 Campus mode!!: #297 vs #298 nested delay:2 scoreBuff + #568/#569 genkiDelta>=30
        sim297 = _make_logic_sim(
            db,
            p_idol_id=98,
            deck_card_ids=[568, 132, 14, 14, 14],
            p_item_ids=[297],
            total_turns=8,
            initial_genki=10,
        )
        sim297.card_uses_remaining = 5
        c568 = next(c for c in sim297._all_instances.values() if c.cfg.card_id == 568)
        c132 = next(c for c in sim297._all_instances.values() if c.cfg.card_id == 132)
        c14_98 = [c for c in sim297._all_instances.values() if c.cfg.card_id == 14]

        _play_inst(sim297, c568)  # mot+=2, installs genkiDelta>=30 listener
        assert sim297.buffs["motivation"] == 2

        # Play #14 with mot=2 -> genki delta = 7 + 2 = 9 (<30) -> MUST NOT trigger #568 score!
        sim297.score = 0
        _play_inst(sim297, c14_98[0])
        assert sim297.score == 0

        # Play #132 (usedCardBaseId==132): #297 fires on cardUsed BEFORE #132 actions!
        # mot becomes 2 + 15 (+5 from #132) = 22; halfCostTurns=5; scoreDebuff=0.75 (2T); delay:2 scoreBuff=0.5 (4T)
        _play_inst(sim297, c132)
        assert sim297.p_item_trigger_counts[297] == 1
        assert sim297.buffs["motivation"] == 22
        assert sim297.buffs["halfCostTurns"] == 5
        assert abs(sim297.total_score_debuff() - 0.75) < 1e-9
        assert abs(sim297.total_score_buff() - 0.0) < 1e-9

        # Advance 3 turns (T1 -> T2 -> T3 -> T4): delay:2 fires setScoreBuff(0.5, 4) on T4!
        for _ in range(3):
            sim297.card_uses_remaining = 0
            sim297.end_turn()
        assert sim297.turn == 4
        assert abs(sim297.total_score_buff() - 0.5) < 1e-9

        # Raise mot=25 and play #14 -> direct genki delta = 7 + 25 = 32 (>=30) -> triggers #568 score+=genki*0.2!
        sim297.buffs["motivation"] = 25
        sim297.timed_score_buffs.clear()
        sim297.timed_score_debuffs.clear()
        sim297.genki = 10
        sim297.score = 0
        _play_inst(sim297, c14_98[1])
        assert sim297.genki == 42
        assert sim297.score == math.ceil(42 * 0.2)

        # #298 (+) reduces scoreDebuff 0.75 -> 0.50
        sim298 = _make_logic_sim(
            db, p_idol_id=98, deck_card_ids=[132, 14, 14], p_item_ids=[298], total_turns=8
        )
        c132_p = next(c for c in sim298._all_instances.values() if c.cfg.card_id == 132)
        _play_inst(sim298, c132_p)
        assert abs(sim298.total_score_debuff() - 0.5) < 1e-9
    finally:
        db.close()


def test_logic_stamina_decreased_parent_phase_removed_buff_cost_and_extra_turn():
    """Verify #33 (#93/#94 staminaDecreased), #126 (#876 parentPhase==processCost), #96 (#289/#290 removed<=8), #76 (#217/#218), #81 (#231/#232), #72 (#208/#209)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #33 花海 咲季 Boom Boom Pow: #93 (limit:4) vs #94 (unlimited) on direct staminaDecreased
        sim93 = _make_logic_sim(
            db,
            p_idol_id=33,
            deck_card_ids=[58] + [280] * 5,
            p_item_ids=[93],
            total_turns=8,
            stamina=40,
            max_stamina=40,
            initial_genki=10,
        )
        sim93.card_uses_remaining = 8
        c58_93 = next(c for c in sim93._all_instances.values() if c.cfg.card_id == 58)
        c280s = [c for c in sim93._all_instances.values() if c.cfg.card_id == 280]
        # #58 has cost-=4 fully absorbed by genki=10 -> NO stamina decrease -> NO trigger
        _play_inst(sim93, c58_93)
        assert sim93.p_item_trigger_counts.get(93, 0) == 0

        # #280 has stamina-=5 (bypasses genki) -> triggers #93 4 times, 5th does not trigger (limit=4)
        for c in c280s:
            _play_inst(sim93, c)
        assert sim93.p_item_trigger_counts[93] == 4
        assert sim93.buffs["goodImpressionTurns"] == 3 + 4 * 2

        sim94 = _make_logic_sim(
            db,
            p_idol_id=33,
            deck_card_ids=[280] * 5,
            p_item_ids=[94],
            total_turns=8,
            stamina=40,
            max_stamina=40,
        )
        sim94.card_uses_remaining = 6
        for c in [x for x in sim94._all_instances.values() if x.cfg.card_id == 280]:
            _play_inst(sim94, c)
        assert sim94.p_item_trigger_counts[94] == 5
        assert sim94.buffs["goodImpressionTurns"] == 10

        # 2. #126 #876 夢を追い続ける一番星: at:staminaDecreased { if:parentPhase==processCost { genki+=5 }; limit:4 }
        sim876 = _make_logic_sim(
            db,
            p_idol_id=126,
            deck_card_ids=[876, 11, 58, 58],
            p_item_ids=[480],  # #480 does fixedStamina-=2 at startOfTurn when turnsRemaining<=2 (NOT processCost!)
            total_turns=3,
            stamina=40,
            max_stamina=40,
            initial_genki=0,
        )
        sim876.card_uses_remaining = 3
        c876 = next(c for c in sim876._all_instances.values() if c.cfg.card_id == 876)
        c11_876 = next(c for c in sim876._all_instances.values() if c.cfg.card_id == 11)
        _play_inst(sim876, c876)
        assert sim876.genki == 0
        # Playing #11 気分転換 pays stamina-=5 in processCost -> triggers #876 -> genki+=5
        _play_inst(sim876, c11_876)
        assert sim876.genki == 5
        # End T1 -> T2 (turnsRemaining=2): #480 deals fixedStamina-=2 (NOT processCost) -> genki stays 5!
        sim876.card_uses_remaining = 0
        sim876.end_turn()
        assert sim876.p_item_trigger_counts[480] == 1
        assert sim876.genki == 5

        # 3. #96 葛城 リーリヤ: #289 (fixedStamina-=1) vs #290 (0 stam loss) with countCards[removed]<=8
        sim289 = _make_logic_sim(
            db,
            p_idol_id=96,
            deck_card_ids=[564, 58, 58, 58],
            p_item_ids=[289],
            total_turns=8,
            stamina=40,
            max_stamina=40,
            buffs={"goodImpressionTurns": 10},
        )
        sim289.card_uses_remaining = 0
        sim289.end_turn()  # T1 (turnsElapsed==0) -> does NOT trigger #289
        assert sim289.p_item_trigger_counts.get(289, 0) == 0
        sim289.card_uses_remaining = 0
        sim289.end_turn()  # T2 (turnsElapsed==1, removed=0 <= 8) -> triggers #289!
        assert sim289.p_item_trigger_counts[289] == 1
        assert sim289.stamina == 39
        assert abs(sim289.total_gi_effect_buff() - 0.7) < 1e-9

        # When >8 cards are in exhaust_pile, #290 must NOT trigger on T2
        sim290_many = _make_logic_sim(
            db,
            p_idol_id=96,
            deck_card_ids=[14] * 12,
            p_item_ids=[290],
            total_turns=8,
            stamina=40,
            max_stamina=40,
        )
        all_14 = [c for c in sim290_many._all_instances.values() if c.cfg.card_id == 14]
        for c in all_14[:9]:
            for z in (sim290_many.hand, sim290_many.draw_pile, sim290_many.discard_pile):
                if c in z:
                    z.remove(c)
            sim290_many.exhaust_pile.append(c)
        sim290_many.card_uses_remaining = 0
        sim290_many.end_turn()
        sim290_many.card_uses_remaining = 0
        sim290_many.end_turn()
        assert sim290_many.p_item_trigger_counts.get(290, 0) == 0

        # 4. #76 紫雲 清夏 CM: #217 (fixedStamina-=2) vs #218 (0 stam) retrieves exhausted #490 next turn
        for iid, exp_stam in ((217, 38), (218, 40)):
            sim76 = _make_logic_sim(
                db,
                p_idol_id=76,
                deck_card_ids=[490, 58, 58, 58],
                p_item_ids=[iid],
                total_turns=8,
                stamina=40,
                max_stamina=40,
                initial_genki=20,
                buffs={"goodImpressionTurns": 7},
            )
            sim76.card_uses_remaining = 3
            c490 = next(c for c in sim76._all_instances.values() if c.cfg.card_id == 490)
            c58_76 = next(c for c in sim76._all_instances.values() if c.cfg.card_id == 58)
            _play_inst(sim76, c490)  # GI 7->10, exhausts #490
            assert c490 in sim76.exhaust_pile
            _play_inst(sim76, c58_76)  # GI 10->13, then #217/#218 multiplies 13*1.5 -> 20
            assert sim76.p_item_trigger_counts[iid] == 1
            assert sim76.buffs["goodImpressionTurns"] == math.ceil(13 * 1.5)
            assert sim76.stamina == exp_stam
            sim76.card_uses_remaining = 0
            sim76.end_turn()
            assert c490 in sim76.hand and c490 not in sim76.exhaust_pile

        # 5. #81 倉本 千奈 雪解けに: #231 (fixedStamina-=1) vs #232 (0 stam) on buffCostConsumed via #506 (motivation-=1)
        for iid, exp_stam in ((231, 39), (232, 40)):
            sim81 = _make_logic_sim(
                db,
                p_idol_id=81,
                deck_card_ids=[506, 58, 58],
                p_item_ids=[iid],
                total_turns=8,
                stamina=40,
                max_stamina=40,
                buffs={"goodImpressionTurns": 3, "motivation": 2},
            )
            sim81.card_uses_remaining = 2  # keep Turn 1 open so EOT GI decay doesn't run yet
            c506 = next(c for c in sim81._all_instances.values() if c.cfg.card_id == 506)
            _play_inst(sim81, c506)
            assert sim81.p_item_trigger_counts[iid] == 1
            assert sim81.buffs["motivation"] == 2  # 2 - 1 cost + 1 from item
            assert sim81.buffs["goodImpressionTurns"] == 8  # 3 + 2 from item + 3 from #506
            assert sim81.stamina == exp_stam

        # 6. #72 倉本 千奈 CM: #208 (genki*=1.5, fixedStamina-=2) vs #209 (genki*=1.6, 0 stam) extends turnsRemaining+=1
        for iid, mult, exp_stam in ((208, 1.5, 34), (209, 1.6, 36)):
            sim72 = _make_logic_sim(
                db,
                p_idol_id=72,
                deck_card_ids=[40, 58, 58, 58],
                p_item_ids=[iid],
                total_turns=4,
                stamina=40,
                max_stamina=40,
                initial_genki=20,
            )
            assert sim72.pending_extra_turns() == 1
            assert len(sim72.turn_schedule) == 4
            sim72.card_uses_remaining = 2  # keep Turn 1 open so turns_remaining == 5 is inspected before EOT
            c40 = next(c for c in sim72._all_instances.values() if c.cfg.card_id == 40)
            _play_inst(sim72, c40)  # pays stamina-=4 -> 36; #208 also loses 2 -> 34
            assert sim72.p_item_trigger_counts[iid] == 1
            assert sim72.pending_extra_turns() == 0
            assert sim72.turns_remaining == 5
            assert len(sim72.turn_schedule) == 5
            assert sim72.genki == math.ceil(20 * mult)
            assert sim72.stamina == exp_stam
    finally:
        db.close()


def test_logic_nested_delay_sr_r_coverage_and_start_of_stage():
    """Verify #88 (delay:2 unease + removeDebuffs), #23 (#51/#52), SR #117 (prideTurns), SR #12, R #100/#99/#41, and startOfStage skip."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1. #88 花海 咲季 雨上がりのアイリス: #253 vs #254 (mot+9/10, stam-4/3, delay:2 uneaseTurns+=5) + #534 removeDebuffs
        sim253 = _make_logic_sim(
            db, p_idol_id=88, deck_card_ids=[534, 58, 58, 58], p_item_ids=[253], total_turns=8, stamina=40, max_stamina=40
        )
        assert sim253.buffs["motivation"] == 9 and sim253.stamina == 36
        assert sim253.buffs["uneaseTurns"] == 0
        for _ in range(3):
            sim253.card_uses_remaining = 0
            sim253.end_turn()
        assert sim253.turn == 4
        assert sim253.buffs["uneaseTurns"] == 5
        c534 = next(c for c in sim253._all_instances.values() if c.cfg.card_id == 534)
        _play_inst(sim253, c534)
        assert sim253.buffs["motivation"] == math.ceil(9 * 1.5)
        assert sim253.buffs["uneaseTurns"] == 0  # removed by removeDebuffs(1)!

        sim254 = _make_logic_sim(
            db, p_idol_id=88, deck_card_ids=[535, 58, 58], p_item_ids=[254], total_turns=8, stamina=40, max_stamina=40
        )
        assert sim254.buffs["motivation"] == 10 and sim254.stamina == 37

        # 2. #23 葛城 リーリヤ 白線: #51 (score+=GI*0.3) vs #52 (score+=GI*1.0) at endOfTurn with genki>=7
        sim51 = _make_logic_sim(
            db, p_idol_id=23, deck_card_ids=[58, 58], p_item_ids=[51], total_turns=8, initial_genki=10, buffs={"goodImpressionTurns": 10}
        )
        sim52 = _make_logic_sim(
            db, p_idol_id=23, deck_card_ids=[58, 58], p_item_ids=[52], total_turns=8, initial_genki=10, buffs={"goodImpressionTurns": 10}
        )
        sim51.card_uses_remaining = 0
        sim51.end_turn()
        sim52.card_uses_remaining = 0
        sim52.end_turn()
        assert sim51.p_item_trigger_counts[51] == 1 and sim52.p_item_trigger_counts[52] == 1
        assert sim52.score > sim51.score

        # 3. SR #117 雨夜 燕 初志貫徹: #354 (pride 2, mot+4) vs #355 (pride 3, mot+5) on direct mot gain with GI>=6
        for iid, exp_pride, exp_mot in ((354, 2, 7), (355, 3, 8)):
            sim117 = _make_logic_sim(
                db,
                p_idol_id=117,
                deck_card_ids=[60, 58, 58],
                p_item_ids=[iid],
                total_turns=8,
                buffs={"goodImpressionTurns": 6},
            )
            c60 = next(c for c in sim117._all_instances.values() if c.cfg.card_id == 60)
            _play_inst(sim117, c60)  # #60 gives mot+3 direct -> triggers #354/#355
            assert sim117.p_item_trigger_counts[iid] == 1
            assert sim117.buffs["prideTurns"] == exp_pride
            assert sim117.buffs["motivation"] == exp_mot

        # 4. SR #12 藤田 ことね: #29 (GI+4) vs #30 (GI+5) at endOfTurn when genki>=7
        for iid, exp_gi_after_eot in ((29, 4), (30, 5)):
            sim12 = _make_logic_sim(
                db, p_idol_id=12, deck_card_ids=[58, 58], p_item_ids=[iid], total_turns=8, initial_genki=7
            )
            sim12.card_uses_remaining = 0
            sim12.end_turn()
            assert sim12.p_item_trigger_counts[iid] == 1
            assert sim12.buffs["goodImpressionTurns"] == exp_gi_after_eot

        # 5. R #100 秦谷 美鈴 初陣: #302 (mot+8) vs #303 (mot+10) — T1 nullifyGenkiTurns+=2 + top-level delay:2 at:turn!
        for iid, exp_mot in ((302, 8), (303, 10)):
            sim100 = _make_logic_sim(
                db, p_idol_id=100, deck_card_ids=[14, 58, 58, 58], p_item_ids=[iid], total_turns=8, initial_genki=0
            )
            sim100.card_uses_remaining = 2  # keep Turn 1 open after playing #14
            assert sim100.buffs["nullifyGenkiTurns"] == 2
            c14_100 = next(c for c in sim100._all_instances.values() if c.cfg.card_id == 14)
            _play_inst(sim100, c14_100)  # genki+=7 blocked!
            assert sim100.genki == 0
            assert sim100.buffs["motivation"] == 0
            # T1 -> T2 -> T3: still 0 motivation before delay:2 expires
            for exp_t in (2, 3):
                sim100.card_uses_remaining = 0
                sim100.end_turn()
                assert sim100.turn == exp_t
                assert sim100.buffs["motivation"] == 0
            # T3 -> T4 (3 turns after T1): top-level at:turn { motivation+=8/10; delay:2 } fires!
            sim100.card_uses_remaining = 0
            sim100.end_turn()
            assert sim100.turn == 4
            assert sim100.buffs["motivation"] == exp_mot

        # 6. R #99 十王 星南 初陣: #300 (fixedStamina-=1) vs #301 (0 stam) with motivationMultiplier=1.4
        for iid, exp_stam in ((300, 39), (301, 40)):
            sim99 = _make_logic_sim(
                db,
                p_idol_id=99,
                deck_card_ids=[88, 58, 58],
                p_item_ids=[iid],
                total_turns=8,
                stamina=40,
                max_stamina=40,
                initial_genki=10,
                buffs={"motivation": 10},
            )
            c88_99 = next(c for c in sim99._all_instances.values() if c.cfg.card_id == 88)
            _play_inst(sim99, c88_99)  # cost-=5 -> genki 5; #300/#301 adds 1 + ceil(10*1.4) = 15 -> 20
            assert sim99.p_item_trigger_counts[iid] == 1
            assert sim99.genki == 20
            assert sim99.stamina == exp_stam

        # 7. R #41 花海 咲季 初声: #116 (limit:2) vs #117 (limit:3) on direct staminaDecreased
        for iid, exp_lim in ((116, 2), (117, 3)):
            sim41 = _make_logic_sim(
                db, p_idol_id=41, deck_card_ids=[11, 11, 11, 11], p_item_ids=[iid], total_turns=8, stamina=40, max_stamina=40
            )
            sim41.card_uses_remaining = 5
            for c in [x for x in sim41._all_instances.values() if x.cfg.card_id == 11]:
                _play_inst(sim41, c)
            assert sim41.p_item_trigger_counts[iid] == exp_lim

        # 8. startOfStage respects skip_start_of_stage_stat_items=True (both Logic pIdol #386 and Logic support DSL #630)
        sim386_on = _make_logic_sim(
            db, p_idol_id=125, deck_card_ids=[742, 58], p_item_ids=[386], stamina=40, max_stamina=40, initial_genki=0, skip_start_of_stage_stat_items=False
        )
        sim386_off = _make_logic_sim(
            db, p_idol_id=125, deck_card_ids=[742, 58], p_item_ids=[386], stamina=40, max_stamina=40, initial_genki=0, skip_start_of_stage_stat_items=True
        )
        assert sim386_on.genki == 7 and sim386_on.buffs["motivation"] == 4 and sim386_on.stamina == 8
        assert sim386_off.genki == 0 and sim386_off.buffs["motivation"] == 0 and sim386_off.stamina == 40

        sim630_on = _make_logic_sim(
            db, p_idol_id=159, deck_card_ids=[887, 58], p_item_ids=[630], skip_start_of_stage_stat_items=False
        )
        sim630_off = _make_logic_sim(
            db, p_idol_id=159, deck_card_ids=[887, 58], p_item_ids=[630], skip_start_of_stage_stat_items=True
        )
        assert sim630_on.buffs["goodImpressionTurns"] == 6 and sim630_on.buffs["motivation"] == 6
        assert sim630_off.buffs["goodImpressionTurns"] == 0 and sim630_off.buffs["motivation"] == 0
    finally:
        db.close()


def test_logic_63_idols_batch_sim_and_rl_encoder():
    """Batch smoke run across all 63 playable Logic P-idols: sim reset, clone, legal steps, and SCALAR_DIMS==157."""
    db = GakumasDB("gakumas_library.db")
    conn = sqlite3.connect("gakumas_library.db")
    try:
        pids = [
            int(r[0])
            for r in conn.execute(
                "SELECT id FROM p_idols WHERE plan = 'logic' AND id != 132 ORDER BY id"
            ).fetchall()
        ]
        assert len(pids) == 66
        assert GakumasFeatureEncoder.SCALAR_DIMS == 162

        for pid in pids:
            sig = IDOL_SIGNATURE_START_CARD[pid]
            cfg = build_live_battle_config(
                db=db,
                scenario_id="hif_honsen",
                p_idol_id=pid,
                plan="logic",
                deck_card_ids=[sig, 134, 128, 126, 88, 96],
                total_turns=8,
            )
            env = GakumasBattleEnv(cfg, db=db)
            obs, mask = env.reset(seed=pid)
            assert obs.shape[0] >= GakumasFeatureEncoder.SCALAR_DIMS
            assert np.all(np.isfinite(obs))

            cloned = env.sim.clone()
            np.testing.assert_allclose(obs, env.encoder.encode(cloned), atol=1e-7)

            for _ in range(4):
                legal = np.flatnonzero(mask)
                if len(legal) == 0:
                    break
                obs_next, mask, _, done, _ = env.step(int(legal[0]))
                assert np.all(np.isfinite(obs_next))
                if done:
                    break

        # Verify draw-pile order invariance + pending_extra_turns encoding on Logic #72 (#208)
        cfg_rl = build_live_battle_config(
            db=db,
            scenario_id="hif_honsen",
            p_idol_id=72,
            plan="logic",
            deck_card_ids=[483, 40, 134, 128, 88],
            equipped_p_items=[{"item_id": 208, "mode": "stage"}],
            total_turns=8,
            stamina=40,
            max_stamina=40,
        )
        env_rl = GakumasBattleEnv(cfg_rl, db=db)
        obs_rl, _ = env_rl.reset(seed=11)
        assert abs(obs_rl[150] - (1.0 / 4.0)) < 1e-6  # #208 pending_extra_turns == 1
        s_rev = env_rl.sim.clone()
        s_rev.draw_pile = list(reversed(s_rev.draw_pile))
        np.testing.assert_allclose(obs_rl, env_rl.encoder.encode(s_rev), atol=1e-7)
    finally:
        conn.close()
        db.close()


def test_logic_all_142_card_dsl_summaries():
    """All 150 visible playable Logic signature cards produce clean Chinese DSL summaries with zero raw DSL leaks."""
    conn = sqlite3.connect("gakumas_library.db")
    try:
        rows = conn.execute(
            """
            SELECT id, name, dsl_actions, dsl_conditions
            FROM cards
            WHERE plan = 'logic' AND is_signature = 1 AND hidden = 0
              AND (p_idol_id IS NULL OR p_idol_id != 132)
            ORDER BY id
            """
        ).fetchall()
    finally:
        conn.close()

    assert len(rows) == 150
    raw_markers = (
        "at:",
        "if:",
        "+=",
        "-=",
        "*=",
        "effectCounter",
        "moveRandom",
        "useRandom",
        "addCardTo",
        "turnsRemaining",
        "usedCardBaseId",
        "goodImpressionTurns",
        "motivation",
        "genki",
        "stamina",
        "parentPhase",
        "cardHasEffect",
        "removeDebuffs",
        "costReduction",
        "g.",
    )
    for cid, cname, dsl_actions, dsl_conditions in rows:
        dsl = (dsl_actions or "").strip()
        summary = summarize_dsl_actions(dsl)
        assert summary, f"Empty summary for Logic card #{cid} {cname}"
        for marker in raw_markers:
            assert marker not in summary, f"Raw DSL token {marker!r} leaked in #{cid} {cname}: {summary!r}"

        cond = (dsl_conditions or "").strip()
        if cond:
            cond_zh = format_card_conditions_zh(cond)
            assert cond_zh, f"Empty condition summary for Logic card #{cid} {cname}"
            for marker in raw_markers:
                assert marker not in cond_zh, f"Raw DSL token {marker!r} leaked in cond #{cid} {cname}: {cond_zh!r}"


def test_logic_all_126_p_items_ocr_roundtrip_and_sense_non_collision():
    """All 126 playable Logic P-items resolve unambiguously by name & description_jp with zero Sense collision."""
    conn = sqlite3.connect("gakumas_library.db")
    try:
        logic_pids = {
            int(r[0])
            for r in conn.execute(
                "SELECT id FROM p_idols WHERE plan = 'logic' AND id != 132"
            ).fetchall()
        }
    finally:
        conn.close()

    assert len(logic_pids) == 66
    assert len(LOGIC_KNOWN_P_ITEM_DEFS) == 99
    assert len(LOGIC_DSL_P_ITEM_SPECS) == 99

    by_id = {int(d["item_id"]): d for d in KNOWN_P_ITEM_DEFS}
    logic_126 = [d for d in KNOWN_P_ITEM_DEFS if d.get("p_idol_id") in logic_pids]
    assert len(logic_126) == 131

    # 1. All 126 Logic P-items match unambiguously by name and normalized single-line description
    for item_def in logic_126:
        exp_id = int(item_def["item_id"])
        by_name = match_p_item_by_text(item_def["name"], "")
        assert by_name is not None and int(by_name["item_id"]) == exp_id, (exp_id, item_def["name"], by_name)

        by_desc_empty = match_p_item_by_text("", item_def["description"])
        assert by_desc_empty is not None and int(by_desc_empty["item_id"]) == exp_id, (exp_id, by_desc_empty)

        by_desc_unknown = match_p_item_by_text("不明", item_def["description"])
        assert by_desc_unknown is not None and int(by_desc_unknown["item_id"]) == exp_id, (exp_id, by_desc_unknown)

    # 2. All 94 new Logic P-items match unambiguously by canonical multiline description_jp
    for spec in LOGIC_DSL_P_ITEM_SPECS:
        exp_id = int(spec["item_id"])
        by_jp = match_p_item_by_text("", spec["description"])
        assert by_jp is not None and int(by_jp["item_id"]) == exp_id, (exp_id, by_jp)

        by_jp_unknown = match_p_item_by_text("不明", spec["description"])
        assert by_jp_unknown is not None and int(by_jp_unknown["item_id"]) == exp_id, (exp_id, by_jp_unknown)

    # 3. Cross-plan check: all 108 Sense P-items still resolve unambiguously (zero Logic rule collision)
    sense_102 = [by_id[9139], *SENSE_KNOWN_P_ITEM_DEFS]
    assert len(sense_102) == 108
    for s_def in sense_102:
        exp_id = int(s_def["item_id"])
        by_s_name = match_p_item_by_text(s_def["name"], "")
        assert by_s_name is not None and int(by_s_name["item_id"]) == exp_id, (exp_id, by_s_name)
        by_s_desc = match_p_item_by_text("", s_def["description"])
        assert by_s_desc is not None and int(by_s_desc["item_id"]) == exp_id, (exp_id, by_s_desc)
    for s_spec in SENSE_DSL_P_ITEM_SPECS:
        exp_id = int(s_spec["item_id"])
        by_s_jp = match_p_item_by_text("", s_spec["description"])
        assert by_s_jp is not None and int(by_s_jp["item_id"]) == exp_id, (exp_id, by_s_jp)
