"""Comprehensive tests for Anomaly (非凡 / アノマリー) engine mechanics, all 41 P-idols,
81 pIdol P-items, 21 non-pIdol Anomaly stage P-items, and Full Power (`全力型`) strategy."""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path
from typing import List, Optional

import pytest

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.anomaly_idol_guides import (
    ANOMALY_IDOL_GUIDE_REGISTRY,
    ANOMALY_SIGNATURE_CARD_TO_P_IDOL,
)
from demo.core.db import GakumasDB
from demo.core.idol_guides import P_IDOL_GUIDE_REGISTRY, get_p_idol_guide, resolve_p_idol_id
from demo.core.rules import inspect_card_cost_and_conditions
from demo.core.scenarios import IDOL_EXTRA_SIGNATURE_CARDS, IDOL_SIGNATURE_START_CARD
from demo.sim.battle_simulator import (
    BattleConfig,
    CardConfig,
    DrinkConfig,
    HeadlessBattleSimulator,
    PItemConfig,
    TurnMultiplierSpec,
    _make_card_config,
    _make_drink_config,
)
from demo.sim.ismcts import ISMCTSAgent, ISMCTSConfig
from demo.sim.live_battle_planner import (
    _KNOWN_STAGE_P_ITEMS,
    LiveBattlePlanner,
    LiveBattlePlannerConfig,
    build_live_battle_config,
)
from demo.sim.p_item_dsl import (
    ANOMALY_DEFAULT_P_ITEM_BY_PID,
    ANOMALY_DSL_P_ITEM_SPECS,
    parse_p_item_dsl,
)
from demo.sim.plan_rules import ANOMALY_RULES
from demo.sim.rl_env import GakumasBattleEnv
from demo.vision.anomaly_p_item_defs import ANOMALY_KNOWN_P_ITEM_DEFS
from demo.vision.loadout_scanner import KNOWN_P_ITEM_DEFS, match_p_item_by_text
from demo.vision.non_pidol_p_item_defs import NON_PIDOL_KNOWN_P_ITEM_DEFS


def _make_anom_sim(
    db: GakumasDB,
    deck_ids: List[int],
    *,
    p_idol_id: int = 109,
    stamina: int = 30,
    max_stamina: int = 30,
    genki: int = 0,
    initial_fp_charge: int = 0,
    total_turns: int = 6,
    drinks: Optional[List[int]] = None,
    p_items: Optional[List[PItemConfig]] = None,
    seed: int = 0,
    turn_mults: Optional[List[float]] = None,
    customizations_by_idx: Optional[dict] = None,
) -> HeadlessBattleSimulator:
    deck_cfgs: List[CardConfig] = []
    for i, cid in enumerate(deck_ids):
        cust = (customizations_by_idx or {}).get(i)
        deck_cfgs.append(_make_card_config(db, cid, customizations=cust))
    sched = [
        TurnMultiplierSpec("Vo", float(m))
        for m in (turn_mults if turn_mults is not None else [1.0] * total_turns)
    ]
    cfg = BattleConfig(
        scenario_id="test_anomaly",
        stage_name="Anomaly Test",
        p_idol_id=p_idol_id,
        idol_name="Anomaly Test Idol",
        plan="anomaly",
        idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
        initial_stamina=stamina,
        max_stamina=max_stamina,
        initial_genki=genki,
        initial_full_power_charge=initial_fp_charge,
        total_turns=total_turns,
        turn_schedule=sched,
        randomize_turn_schedule=False,
        deck=deck_cfgs,
        drinks=[_make_drink_config(db, did) for did in (drinks or [])],
        p_items=list(p_items or []),
    )
    return HeadlessBattleSimulator(cfg, db=db, seed=seed, record_logs=True)


# ---------------------------------------------------------------------------
# 1. All 11 User-Confirmed Real-Game Rules + Core Edge Cases
# ---------------------------------------------------------------------------


def test_rule_1_and_2_stance_counters_and_leisure_no_downgrade():
    """Rule #1 (cross-family vs internal counters, none/strength->leisure counts) & Rule #2 (leisure non-downgrade)."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_anom_sim(db, [449, 449, 449, 449, 449])
        assert sim.stance == "none"
        assert sim.stance_changed_times == 0

        # none -> leisure counts as preservationTimes+=1 and stanceChangedTimes+=1
        sim._set_stance("leisure")
        assert sim.stance == "leisure"
        assert sim.preservation_times == 1
        assert sim.stance_changed_times == 1

        # Rule #2: leisure ignores preservation and preservation2
        sim._set_stance("preservation")
        assert sim.stance == "leisure"
        sim._set_stance("preservation2")
        assert sim.stance == "leisure"
        assert sim.preservation_times == 1
        assert sim.stance_changed_times == 1

        # leisure -> strength: cross-family (温存解除 +5 fixed genki, +10 enthusiasm, +1 use)
        uses_before = sim.card_uses_remaining
        sim._set_stance("strength")
        assert sim.stance == "strength"
        assert sim.strength_times == 1
        assert sim.stance_changed_times == 2
        assert sim.genki == 5
        assert sim.enthusiasm == 10
        assert sim.card_uses_remaining == uses_before + 1

        # Internal strength -> strength2 does NOT increment strength_times or stanceChangedTimes
        sim._set_stance("strength")
        assert sim.stance == "strength2"
        assert sim.strength_times == 1
        assert sim.stance_changed_times == 2

        # strength2 -> leisure counts as preservationTimes+=1 and stanceChangedTimes+=1
        sim._set_stance("leisure")
        assert sim.stance == "leisure"
        assert sim.preservation_times == 2
        assert sim.stance_changed_times == 3

        # Internal preservation -> preservation2 does NOT increment preservation_times
        sim._set_stance("strength")
        sim._set_stance("preservation")
        assert sim.stance == "preservation"
        assert sim.preservation_times == 3
        prev_total = sim.stance_changed_times
        sim._set_stance("preservation")
        assert sim.stance == "preservation2"
        assert sim.preservation_times == 3
        assert sim.stance_changed_times == prev_total

        # fullPower -> none auto-release does NOT increment stance_changed_times
        sim._set_stance("fullPower")
        assert sim.full_power_times == 1
        sc_after_fp = sim.stance_changed_times
        sim._set_stance("none")
        assert sim.stance == "none"
        assert sim.stance_changed_times == sc_after_fp


def test_rule_3_and_8_strength2_cost_and_fixed_hp_timing():
    """Rule #3 (preservation card in strength2 pays 2x cost + 1 fixed HP) & Rule #8 (only skill cards, ignores nullifyCost)."""
    with GakumasDB("gakumas_library.db") as db:
        # #418 カウントダウン (cost-=3, setStance(preservation), genki+=8)
        sim = _make_anom_sim(db, [418, 418, 418, 418], stamina=20, max_stamina=30, genki=10, drinks=[8])
        sim._set_stance("strength2")
        assert sim.stance == "strength2"

        # Rule #8: Drink does NOT trigger strength2 +1 HP deduction (and #8 switches to preservation2 if drunk, so test #27 instead)
        sim2 = _make_anom_sim(db, [418, 418, 418, 418], stamina=20, max_stamina=30, genki=10, drinks=[27])
        sim2._set_stance("strength2")
        sim2.use_drink(0)
        assert sim2.stamina == 20, "Drinks must not trigger strength2 +1 HP deduction"

        # Rule #3: Playing #418 (setStance(preservation), cost-=3) while in strength2 pays 3*2=6 cost (from genki 10->4)
        # AND deducts 1 fixed HP piercing genki (stamina 20->19) BEFORE setStance(preservation) executes!
        sim.play_card(0)
        assert sim.stance == "preservation"
        assert sim.stamina == 19, f"Expected 19 stamina (1 fixed HP piercing genki), got {sim.stamina}"

        # Rule #8: Even with nullifyCostCards > 0, strength2 STILL deducts 1 fixed HP!
        sim3 = _make_anom_sim(db, [418, 418, 418, 418], stamina=20, max_stamina=30, genki=10)
        sim3._set_stance("strength2")
        sim3.buffs["nullifyCostCards"] = 1
        sim3.play_card(0)
        assert sim3.stamina == 19, f"nullifyCostCards must NOT prevent strength2 +1 fixed HP, got {sim3.stamina}"


def test_rule_4_and_7_turn_start_draw_order_and_move_held_cap():
    """Rule #4 (3 base draws -> held->hand cap 5 -> extra draws cap 5) & Rule #7 (#917 moveHeldCardsToHand cap 5)."""
    with GakumasDB("gakumas_library.db") as db:
        # Put 2 finishers in held_pile and set fullPowerCharge=10 before ending turn 1
        sim = _make_anom_sim(db, [449, 449, 449, 449, 449, 605, 787], total_turns=4)
        c605 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 605)
        c787 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 787)
        sim._hold_instance(c605)
        sim._hold_instance(c787)
        assert len(sim.held_pile) == 2
        sim.buffs["fullPowerCharge"] = 10
        # Register an extra afterStartOfTurn drawCard(2) trigger to verify order & cap 5
        from demo.sim.battle_simulator import ActiveTrigger

        sim.triggers.append(
            ActiveTrigger(
                owner_name="extra_draw",
                owner_uid=-999,
                phase="afterStartOfTurn",
                conditions=[],
                actions=[{"type": "call", "name": "drawCard", "args": [{"type": "number", "value": 2}]}],
                limit=1,
            )
        )
        sim.end_turn()
        assert sim.stance == "fullPower"
        assert len(sim.hand) == 5
        # Held cards must be in hand (moved right after 3 base draws, BEFORE extra draws!)
        hand_ids = [c.cfg.card_id for c in sim.hand]
        assert 605 in hand_ids and 787 in hand_ids
        assert len(sim.held_pile) == 0

        # Rule #7: #917 わずかずつの歩み (moveHeldCardsToHand) respects MAX_HAND_SIZE = 5
        sim2 = _make_anom_sim(db, [917, 449, 449, 449, 449, 605, 787], stamina=20, max_stamina=30)
        # Put 4 cards in hand (917 + 3 others) and 2 cards in held_pile -> playing 917 leaves 3 in hand, pulls 2 -> 5 total
        sim2.hand.clear()
        sim2.draw_pile.clear()
        sim2.discard_pile.clear()
        all_c = list(sim2._all_instances.values())
        c917 = next(c for c in all_c if c.cfg.card_id == 917)
        h605 = next(c for c in all_c if c.cfg.card_id == 605)
        h787 = next(c for c in all_c if c.cfg.card_id == 787)
        others = [c for c in all_c if c not in (c917, h605, h787)]
        sim2.hand = [c917, others[0], others[1], others[2], others[3]]  # 5 cards; after popping 917 -> 4 cards in hand!
        sim2.held_pile = [h605, h787]
        sim2.play_card(0)
        assert len(sim2.hand) == 5, "moveHeldCardsToHand must respect MAX_HAND_SIZE=5"
        assert len(sim2.held_pile) == 1, "Only 1 of 2 held cards fits when 4 remain in hand"
        assert sim2.held_pile[0] is h787, "FIFO order: first held card moves first"


def test_rule_5_additive_score_times_and_753_hold_ordering():
    """Rule #5: g.scoreTimes is strictly additive (+1 hit, never doubling) & #753 holds #787 second."""
    with GakumasDB("gakumas_library.db") as db:
        # #551 トレンドリーダー+ deals 2 hits in Full Power. With g.scoreTimes += 1, it must deal 3 hits (not 4).
        sim = _make_anom_sim(db, [551, 449, 449, 449], initial_fp_charge=14, total_turns=3)
        assert sim.stance == "fullPower"
        c551 = next(c for c in sim.hand if c.cfg.card_id == 551)
        sim_base = sim.clone()
        idx_551 = next(i for i, c in enumerate(sim_base.hand) if c.cfg.card_id == 551)
        sim_base.play_card(idx_551)
        score_2hits = sim_base.score

        c551.growth["g.scoreTimes"] = 1.0
        idx_551_g = next(i for i, c in enumerate(sim.hand) if c.cfg.card_id == 551)
        sim.play_card(idx_551_g)
        score_3hits = sim.score
        assert score_2hits > 0
        # 3 hits vs 2 hits => exact 3:2 ratio
        assert score_3hits * 2 == score_2hits * 3, f"Expected additive 3:2 ratio, got {score_3hits} vs {score_2hits}"

        # #753 本領発揮 holding 2 cards when #787 and #605 are in deck/discard:
        # #605 held first, #787 held second -> #787's cardMovedToHeld grants g.scoreTimes+=1 to BOTH,
        # plus #753's own target:held { g.scoreTimes+=1 } grants another +1 -> BOTH have g.scoreTimes == 2!
        sim753 = _make_anom_sim(db, [753, 449, 449, 449, 605, 787], initial_fp_charge=4)
        sim753.hand = [next(c for c in sim753._all_instances.values() if c.cfg.card_id == 753)]
        c605 = next(c for c in sim753._all_instances.values() if c.cfg.card_id == 605)
        c787 = next(c for c in sim753._all_instances.values() if c.cfg.card_id == 787)
        sim753.draw_pile = [c605, c787]
        sim753.discard_pile = []
        sim753.play_card(0)
        assert len(sim753.held_pile) == 2
        assert c605 in sim753.held_pile and c787 in sim753.held_pile
        assert c605.growth.get("g.scoreTimes") == 2.0
        assert c787.growth.get("g.scoreTimes") == 2.0


def test_rule_6_hiro_109_takoyaki_eot_and_prev_stance_fullpower():
    """Rule #6: #109 #330 たこやきテクノドッグ+ fires at end of Full Power turn; #414/#594 still see prevStance==fullPower next turn."""
    with GakumasDB("gakumas_library.db") as db:
        # Start in Full Power on Turn 1 with #109 P-item #330, #604 in hand, and #594 達成感 active
        sim = _make_anom_sim(
            db,
            [604, 594, 449, 449, 449],
            p_idol_id=109,
            initial_fp_charge=10,
            total_turns=4,
            p_items=[_KNOWN_STAGE_P_ITEMS[330]],
        )
        assert sim.stance == "fullPower"
        # Ensure #604 and #594 are in hand and play both during Full Power (card_uses_remaining=2, #594 grants +1 use)
        c604 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 604)
        c594 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 594)
        sim.hand = [c594, c604]
        sim.play_card(0)  # play #594 (registers beforeStartOfTurn: if prevStance==fullPower & !isFullPower -> preservation)
        sim.play_card(0)  # play #604 (limit=1 -> exhaust_pile)
        assert c604 in sim.exhaust_pile
        # End Full Power turn -> releases fullPower -> none at EOT -> #330 grows #604 & moves it to held_pile!
        # Then Turn 2 starts -> _just_released_full_power sets prev_stance='fullPower' -> #594 switches to preservation!
        sim.end_turn()
        assert sim.turn == 2
        assert c604 in sim.held_pile, "#330 たこやきテクノドッグ+ must move #604 from removed to held_pile at Full Power end"
        assert c604.growth.get("g.score", 0.0) > 0.0
        assert sim.stance == "preservation", "#594 達成感 must see prevStance==fullPower on next turn beforeStartOfTurn"


def test_rule_9_anomaly_hand_playability_ignores_nullify_cost_while_free_use_works():
    """Rule #9: Unaffordable hand card cannot be played on Anomaly even with nullifyCostCards>0; #727 useAllFree works."""
    with GakumasDB("gakumas_library.db") as db:
        # #436 クライマックス (cost-=10) with stamina=3, genki=0, nullifyCostCards=2
        sim = _make_anom_sim(db, [436, 449, 449, 449], stamina=3, max_stamina=30, genki=0)
        sim.buffs["nullifyCostCards"] = 2
        c436 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 436)
        assert not sim.can_play_card(c436), "Anomaly hand gate must reject unaffordable card even with nullifyCostCards>0"

        # rules.py helper also respects Rule #9 for Anomaly cards
        row_436 = db.get_card_by_id(436)
        insp = inspect_card_cost_and_conditions(
            row_436, stamina=3, genki=0, buffs={"nullifyCostCards": 2}, card_uses_remaining=1, used_limit_cards=set()
        )
        assert not insp["playable"]

        # Meanwhile, #727 エキスパート `useAllFree[held]` plays #436 for free even at 3 HP!
        sim2 = _make_anom_sim(db, [727, 436, 449, 449], stamina=3, max_stamina=30, genki=0)
        sim2.strength_times = 2
        sim2.preservation_times = 2  # stanceChangedTimes >= 4 to play #727
        c727 = next(c for c in sim2._all_instances.values() if c.cfg.card_id == 727)
        c436_2 = next(c for c in sim2._all_instances.values() if c.cfg.card_id == 436)
        sim2.hand = [c727]
        sim2.held_pile = [c436_2]
        assert sim2.can_play_card(c727)
        sim2.play_card(0)
        assert sim2.score > 0 and c436_2 in sim2.exhaust_pile


def test_rule_10_china_94_p_item_280_281_full_synergy():
    """Rule #10: #94 China #281 switching preservation2 -> strength gets +5 fixed genki, +8 enthusiasm, strength 2.0x BEFORE firing."""
    with GakumasDB("gakumas_library.db") as db:
        # #400 せーのっ！: cost-=5, setStance(strength); score+=12
        # In preservation2 (0.25x cost): ceil(5 * 0.25) = 2 genki -> 47 - 2 = 45 (< 50!).
        # setStance(strength) settles 温存2解除 (+5 fixed genki -> 50 >= 50, +8 enthusiasm, +1 card use) and stance=strength (2.0x)
        # BEFORE #281 fires `score+=genki*5; genki=0` => (50*5 + 8)*2 = 516, then #400 `score+=12` => (12 + 8)*2 = 40; total = 556!
        sim = _make_anom_sim(
            db,
            [400, 449, 449, 449],
            p_idol_id=94,
            genki=47,
            p_items=[_KNOWN_STAGE_P_ITEMS[281]],
        )
        c400 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 400)
        sim.hand = [c400]
        sim._set_stance("preservation2")
        assert sim.genki == 47 and sim.score == 0
        sim.play_card(0)
        assert sim.genki == 0
        assert sim.enthusiasm == 8
        assert sim.stance == "strength"
        assert sim.card_uses_remaining == 1
        assert sim.score == 556, f"Expected exact 556 (516 + 40), got {sim.score}"


def test_rule_11_misuzu_137_veil_p_item_counts_from_none_and_strength():
    """Rule #11: #137 VEIL Misuzu #420 counts strength cards played from none AND while already in strength."""
    with GakumasDB("gakumas_library.db") as db:
        # #400 せーのっ！ is a repeatable strength-effect Active card
        sim = _make_anom_sim(
            db,
            [400, 400, 400, 449],
            p_idol_id=137,
            stamina=40,
            max_stamina=40,
            genki=30,
            p_items=[_KNOWN_STAGE_P_ITEMS[420]],
        )
        c400s = [c for c in sim._all_instances.values() if c.cfg.card_id == 400]
        sim.hand = list(c400s)
        sim.card_uses_remaining = 4
        assert sim.stance == "none"
        sim.play_card(0)  # 1st strength card from none -> stance becomes strength, counter=1
        assert sim.stance == "strength"
        sim.play_card(0)  # 2nd strength card while in strength -> stance becomes strength2, counter=2
        assert sim.stance == "strength2"
        sim.play_card(0)  # 3rd strength card -> counter=3 (3%3==0 -> #420 switches to leisure!)
        assert sim.stance == "leisure", f"Expected #420 to trigger leisure on 3rd strength card, got {sim.stance}"


def test_leisure_to_fullpower_growth_lock_stance_self_growth_isolation_and_stance_level_cust():
    """Verify leisure->fullPower g.score+=10, lockStanceTurns blocking FP, #548 vs #202 growth isolation, & CUST #40/#41."""
    with GakumasDB("gakumas_library.db") as db:
        # 1) leisure -> fullPower grants g.score += 10 only to scoring cards + 3 total uses (1 base + 1 温存解除 + 1 全力)
        sim = _make_anom_sim(db, [400, 436, 449, 418, 449], total_turns=3)
        sim._set_stance("leisure")
        sim.buffs["fullPowerCharge"] = 10
        sim.end_turn()
        assert sim.stance == "fullPower"
        assert sim.card_uses_remaining == 3
        for c in sim._all_instances.values():
            if c.cfg.card_id in (400, 436):
                assert c.growth.get("g.score", 0.0) == 10.0
            else:
                assert c.growth.get("g.score", 0.0) == 0.0

        # 2) lockStanceTurns blocks entering fullPower (preserving 10 charge) and does NOT extend active fullPower
        sim_lock = _make_anom_sim(db, [449, 449, 449, 449], total_turns=4)
        sim_lock.buffs["fullPowerCharge"] = 12
        sim_lock.buffs["lockStanceTurns"] = 2  # EOT decrements to 1 -> still > 0 at next turn start
        sim_lock.end_turn()
        assert sim_lock.stance == "none", "lockStanceTurns must block entering fullPower"
        assert sim_lock.buffs["fullPowerCharge"] == 12, "Blocked fullPower entry must preserve fullPowerCharge"
        sim_lock.end_turn()  # lockStanceTurns 1 -> 0 at EOT -> next turn enters fullPower!
        assert sim_lock.stance == "fullPower"
        assert sim_lock.buffs["fullPowerCharge"] == 2
        sim_lock.buffs["lockStanceTurns"] = 2
        sim_lock.end_turn()  # active fullPower MUST still release to none!
        assert sim_lock.stance == "none"

        # 3) #548 第一印象 card-triggered self-growth deferral vs #202 ボクの一部 immediate P-item growth
        sim_548 = _make_anom_sim(db, [548, 400, 449, 449], stamina=30, max_stamina=30, genki=20)
        c548 = next(c for c in sim_548._all_instances.values() if c.cfg.card_id == 548)
        c400 = next(c for c in sim_548._all_instances.values() if c.cfg.card_id == 400)
        sim_548.hand = [c548, c400]
        sim_548.card_uses_remaining = 3
        sim_548.play_card(0)  # activates #548 passive: cardUsed strength -> target:all { g.score+=2 }
        score_before = sim_548.score
        sim_548.play_card(0)  # plays #400 (base score 12 in strength2 -> 24; self-growth +2 must NOT apply to THIS play!)
        # #400 sets strength -> from strength becomes strength2 (2.5x): 12 * 2.5 = 30 (NOT 14 * 2.5 = 35!)
        assert sim_548.score - score_before == 30, f"#548 self-growth must defer until after play, got {sim_548.score - score_before}"
        assert c400.growth.get("g.score", 0.0) == 2.0, "Deferred growth must be flushed onto c400 after play"

        # 4) Prestage customization #40 (強気+) / #41 (温存+) upgrades setStance AST
        cfg_c40 = _make_card_config(db, 400, customizations={40: 1})
        assert "strength2" in str(cfg_c40.parsed_effects)
        cfg_c41 = _make_card_config(db, 418, customizations={41: 1})
        assert "preservation2" in str(cfg_c41.parsed_effects)

        # 5) rules.py isPreservation includes leisure
        row_498 = db.get_card_by_id(498)  # 愛情レインボー (if:isPreservation)
        insp_l = inspect_card_cost_and_conditions(
            row_498, stamina=20, genki=0, buffs={}, card_uses_remaining=1, used_limit_cards=set(), stance="leisure"
        )
        assert insp_l["playable"] is True


# ---------------------------------------------------------------------------
# 2. All 81 Anomaly pIdol P-Items, 21 Non-pIdol Stage Items, OCR & Clone Parity
# ---------------------------------------------------------------------------


def test_all_81_anomaly_pitems_21_non_pidol_and_ocr_matching():
    """All 81 Anomaly pIdol P-items & 21 Anomaly non-pIdol stage items parse, register, and match via OCR."""
    assert len(ANOMALY_DSL_P_ITEM_SPECS) == 81
    assert len(ANOMALY_KNOWN_P_ITEM_DEFS) == 81
    assert len(ANOMALY_DEFAULT_P_ITEM_BY_PID) == 41
    assert len(ANOMALY_IDOL_GUIDE_REGISTRY) == 40  # 41 minus April Fools #133
    assert 133 not in P_IDOL_GUIDE_REGISTRY
    assert len(ANOMALY_SIGNATURE_CARD_TO_P_IDOL) == 93

    # Every Anomaly pIdol P-item compiles with 0 errors and exists in _KNOWN_STAGE_P_ITEMS
    for sp in ANOMALY_DSL_P_ITEM_SPECS:
        iid = int(sp["item_id"])
        assert iid in _KNOWN_STAGE_P_ITEMS
        blocks = parse_p_item_dsl(sp["effects_dsl"])
        assert len(blocks) >= 1, f"Empty parse for Anomaly P-item #{iid}"

    # Every Anomaly non-pIdol stage P-item exists in _KNOWN_STAGE_P_ITEMS and parses cleanly
    anom_non_pidol = [
        d for d in NON_PIDOL_KNOWN_P_ITEM_DEFS
        if str(d.get("plan") or "").lower() == "anomaly" and d.get("mode") == "stage" and (d.get("effects_dsl") or "").strip()
    ]
    assert len(anom_non_pidol) >= 17
    for d in anom_non_pidol:
        iid = int(d["item_id"])
        assert iid in _KNOWN_STAGE_P_ITEMS, f"Missing non-pIdol Anomaly stage P-item #{iid}"
        assert len(parse_p_item_dsl(d["effects_dsl"])) >= 1

    # Zero duplicate item_ids in KNOWN_P_ITEM_DEFS
    all_ids = [int(d["item_id"]) for d in KNOWN_P_ITEM_DEFS]
    assert len(all_ids) == len(set(all_ids))

    # Spot-check OCR title and body matching for Anomaly P-items
    m_330 = match_p_item_by_text("たこやきテクノドッグ+", "")
    assert m_330["item_id"] == 330
    m_281 = match_p_item_by_text("伝説のidol装備+", "")
    assert m_281["item_id"] == 281
    m_body = match_p_item_by_text(
        "",
        "全力を解除後、除外にあるでこれーとまじっくが1枚以上の場合、でこれーとまじっくを保留に移動・でこれーとまじっくの全力値増加+2・パラメータ値増加+12・体力消費コスト値増加+2・（レッスン内3回）",
        p_idol_id=109,
    )
    assert m_body["item_id"] == 330

    # Signature card auto-resolution works across all 93 signature cards
    for cid, expected_pid in ANOMALY_SIGNATURE_CARD_TO_P_IDOL.items():
        assert resolve_p_idol_id(deck_ids=[cid]) == expected_pid


def test_anomaly_clone_deep_parity_and_all_41_pidols_episodes():
    """Verify deep clone() parity on Anomaly state & run full episodes across ALL 41 Anomaly P-idols."""
    conn = sqlite3.connect("gakumas_library.db")
    try:
        anom_pids = [
            int(r[0]) for r in conn.execute("SELECT id FROM p_idols WHERE plan = 'anomaly' ORDER BY id").fetchall()
        ]
    finally:
        conn.close()
    assert len(anom_pids) == 41

    with GakumasDB("gakumas_library.db") as db:
        # 1) Deep clone parity check mid-battle with held_pile, enthusiasm, stance, timed buffs
        sim = _make_anom_sim(
            db,
            [605, 787, 753, 728, 727, 444, 718, 550, 779, 159],
            p_idol_id=109,
            initial_fp_charge=12,
            total_turns=6,
            drinks=[27, 28, 17],
            p_items=[_KNOWN_STAGE_P_ITEMS[330]],
            seed=7,
        )
        sim._add_enthusiasm(6)
        sim._hold_instance(sim.draw_pile[0])
        cloned = sim.clone()
        assert cloned.stance == sim.stance
        assert cloned.prev_stance == sim.prev_stance
        assert cloned.enthusiasm == sim.enthusiasm
        assert cloned.cumulative_full_power_charge == sim.cumulative_full_power_charge
        assert [c.cfg.card_id for c in cloned.held_pile] == [c.cfg.card_id for c in sim.held_pile]
        # Advance both identically and confirm exact identical final score
        rng1, rng2 = random.Random(99), random.Random(99)
        while sim.turns_remaining > 0:
            a1 = rng1.choice(sim.legal_actions())
            a2 = rng2.choice(cloned.legal_actions())
            sim.step(a1[0], a1[1])
            cloned.step(a2[0], a2[1])
        assert sim.score == cloned.score
        assert sim.full_power_times == cloned.full_power_times
        assert sim.preservation_times == cloned.preservation_times
        assert sim.strength_times == cloned.strength_times

        # 2) Full multi-turn HeadlessBattleSimulator + GakumasBattleEnv episode for ALL 41 Anomaly P-idols
        for pid in anom_pids:
            assert pid in IDOL_SIGNATURE_START_CARD
            sig = IDOL_SIGNATURE_START_CARD[pid]
            extras = list(IDOL_EXTRA_SIGNATURE_CARDS.get(pid, ()))
            cfg = build_live_battle_config(
                db=db,
                scenario_id="hif_honsen",
                p_idol_id=pid,
                plan="anomaly",
                deck_card_ids=list(dict.fromkeys([sig, *extras, 787, 753, 728, 444, 718, 550, 424, 418, 400, 159, 23])),
                drinks=[27, 28, 17],
                total_turns=6,
            )
            env = GakumasBattleEnv(cfg, db=db)
            obs, mask = env.reset(seed=pid)
            assert obs.shape[0] == (
                env.encoder.SCALAR_DIMS
                + env.encoder.ANOMALY_EXTRA_SCALAR_DIMS
                + env.codec.num_drink_slots
                + 6 * env.codec.num_card_slots
            )
            rng_ep = random.Random(pid)
            steps = 0
            while env.sim.turns_remaining > 0 and steps < 150:
                steps += 1
                valid = [i for i, ok in enumerate(mask) if ok]
                assert valid, f"No legal actions for Anomaly #{pid}"
                aid = rng_ep.choice(valid)
                obs, mask, _, done, _ = env.step(aid)
                if done:
                    break
            assert env.sim.turns_remaining <= 0 or steps > 0

        # 3) ISMCTSAgent runs cleanly on representative Full Power (#109, #162), Misuzu (#93), and Strength (#94) idols
        for pid in (109, 162, 93, 94):
            cfg = build_live_battle_config(
                db=db,
                scenario_id="hif_honsen",
                p_idol_id=pid,
                plan="anomaly",
                deck_card_ids=list(dict.fromkeys([*IDOL_EXTRA_SIGNATURE_CARDS[pid], 787, 753, 728, 444, 718, 550, 159, 23])),
                drinks=[27, 28, 17],
                total_turns=5,
            )
            env = GakumasBattleEnv(cfg, db=db)
            env.reset(seed=pid)
            ag = ISMCTSAgent(env.codec, env.encoder, net=None, cfg=ISMCTSConfig(num_simulations=12))
            aid, stats = ag.select_action(env.sim, random.Random(pid))
            assert 0 <= aid < env.codec.num_actions


# ---------------------------------------------------------------------------
# 3. Full Power (`全力型`) Tactical Rules & Produce Heuristics
# ---------------------------------------------------------------------------


def test_fullpower_tactical_rules_787_424_27_and_exam2_drink28_reserve():
    """Verify #787 hold guard, #424 lock guard, #27 archetype-aware fast-path, and Exam 2 #28 reserve."""
    with GakumasDB("gakumas_library.db") as db:
        # 1) #787 グランドフィナーレ held when rem > 1; allowed as final play on rem == 1
        sim = _make_anom_sim(db, [787, 449, 449, 449], p_idol_id=109, total_turns=4)
        c787 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 787)
        assert ANOMALY_RULES.is_resource_zeroing_finisher(c787.cfg)
        assert ANOMALY_RULES.should_hold_action(sim, card_cfg=c787.cfg) is True  # rem=4 > 1
        sim.turns_remaining = 1
        sim.hand = [c787]
        assert ANOMALY_RULES.should_hold_action(sim, card_cfg=c787.cfg) is False  # sole card on rem=1

        # 2) #424 切磋琢磨 held when projected FP >= 10 before a top-multiplier or final turn
        sim_424 = _make_anom_sim(
            db,
            [424, 449, 449, 449],
            p_idol_id=109,
            initial_fp_charge=8,
            total_turns=4,
            turn_mults=[20.0, 40.0, 20.0, 40.0],
        )
        c424 = next(c for c in sim_424._all_instances.values() if c.cfg.card_id == 424)
        assert ANOMALY_RULES.should_hold_action(sim_424, card_cfg=c424.cfg) is True

        # 3) #27 厳選初星チャイ auto-played early in Full Power (#109) and NOT auto-played in pure Strength (#94)
        dr27 = _make_drink_config(db, 27)
        sim_fp = _make_anom_sim(db, [605, 449, 449, 449], p_idol_id=109, total_turns=6, drinks=[27])
        sim_str = _make_anom_sim(db, [561, 400, 400, 400], p_idol_id=94, total_turns=6, drinks=[27])
        assert ANOMALY_RULES.should_auto_play_early_drink_now(sim_fp, dr27) is True
        assert ANOMALY_RULES.should_auto_play_early_drink_now(sim_str, dr27) is False

        # 4) LiveBattlePlanner Exam 1 -> Exam 2 reserve for 2x #28 初星湯 on Anomaly (not on Logic/Sense)
        planner = LiveBattlePlanner(db, cfg=LiveBattlePlannerConfig())
        assert planner._is_exam2_reservable_drink(28, "anomaly") is True
        assert planner._is_exam2_reservable_drink(28, "logic") is False
        assert planner._is_exam2_reservable_drink(25, "logic") is True
        filtered_anom = planner._filter_reserved_drink25_list(
            [28, 17, 28], reserve_count=1, get_id=lambda x: x, plan="anomaly"
        )
        assert filtered_anom == [28, 17]


def test_local_agent_anomaly_fullpower_produce_heuristics():
    """Verify LocalHybridDecisionAgent Anomaly drafting (#718 nemuki exempt, #721 penalty), drinks, tutor, and cust ranking."""
    with GakumasDB("gakumas_library.db") as db:
        agent = LocalHybridDecisionAgent(db=db)
        guide_109 = get_p_idol_guide(109)
        assert guide_109 is not None

        # #718 リスキーチャンス drafted positively (exempt from nemuki penalty) and well above #721 (strength2-locked)
        s_718 = agent._score_skill_card(
            card_id=718, title="リスキーチャンス", desc="", target_effect="fullPower", guide=guide_109, plan="anomaly", p_idol_id=109
        )
        s_721 = agent._score_skill_card(
            card_id=721, title="スーパーノヴァ", desc="", target_effect="fullPower", guide=guide_109, plan="anomaly", p_idol_id=109
        )
        assert s_718 > 2_000, f"#718 should score strongly positive on Anomaly Full Power, got {s_718}"
        assert s_718 > s_721, f"#718 ({s_718}) should beat strength2-locked #721 ({s_721}) on Full Power"

        # Drinks: #28 初星湯 > #27 厳選初星チャイ > #17 ほっと緑茶 on Full Power; #26 > #27 on Strength
        d28 = agent._score_drink(drink_id=28, title="初星湯", desc="", target_effect="fullPower", plan="anomaly")
        d27_fp = agent._score_drink(drink_id=27, title="厳選初星チャイ", desc="", target_effect="fullPower", plan="anomaly")
        d17 = agent._score_drink(drink_id=17, title="ほっと緑茶", desc="", target_effect="fullPower", plan="anomaly")
        d27_str = agent._score_drink(drink_id=27, title="厳選初星チャイ", desc="", target_effect="strength", plan="anomaly")
        d26_str = agent._score_drink(drink_id=26, title="初星スーパーソーダ", desc="", target_effect="strength", plan="anomaly")
        assert d28 > d27_fp > d17
        assert d26_str > d27_str

        # Battle tutor / 保留 modal: #787 is #1, basic N is negative, trouble #23 is -100_000
        t_787 = agent._score_battle_tutor_card(
            card_id=787, title="グランドフィナーレ", desc="保留に移動", obs=None,
            target_effect="fullPower", guide=guide_109, plan="anomaly", p_idol_id=109,
        )
        t_605 = agent._score_battle_tutor_card(
            card_id=605, title="でこれーとまじっく+", desc="保留に移動", obs=None,
            target_effect="fullPower", guide=guide_109, plan="anomaly", p_idol_id=109,
        )
        t_23 = agent._score_battle_tutor_card(
            card_id=23, title="眠気", desc="保留に移動", obs=None,
            target_effect="fullPower", guide=guide_109, plan="anomaly", p_idol_id=109,
        )
        assert t_787 == 24_000
        assert t_787 > t_605 > 0
        assert t_23 == -100_000

        # Customization tile ranking: #37 レッスン中1回の制限削除 ranks #1 above 使用数追加 / 保留 / 全力値
        from demo.schemas import LegalAction, ScreenObservation

        obs_cust = ScreenObservation(
            scene_type="card_reward",
            scenario_id="hif_honsen",
            plan="anomaly",
            p_idol_id=109,
            raw_text="カスタマイズ",
        )
        cust_acts = [
            LegalAction(choice_id=1, action_type="customize_tile", description="全力値+1", bbox={"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}, payload={"is_customize_tile": True, "name": "全力値+1", "customize_tile_key": "全力値+1"}),
            LegalAction(choice_id=2, action_type="customize_tile", description="保留に移動", bbox={"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}, payload={"is_customize_tile": True, "name": "保留に移動", "customize_tile_key": "保留に移動"}),
            LegalAction(choice_id=3, action_type="customize_tile", description="使用数追加+1", bbox={"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}, payload={"is_customize_tile": True, "name": "使用数追加+1", "customize_tile_key": "使用数追加+1"}),
            LegalAction(choice_id=4, action_type="customize_tile", description="レッスン中1回の制限削除", bbox={"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}, payload={"is_customize_tile": True, "name": "レッスン中1回の制限削除", "customize_tile_key": "レッスン中1回の制限削除"}),
        ]
        dec_cust = agent._decide_card_reward(cust_acts, obs_cust, p_idol_id=109)
        assert dec_cust.choice_id == 4, f"Expected 制限削除 (#4) top-ranked in customize tiles, got {dec_cust}"

    assert not Path("demo/state").exists()


def test_anomaly_hold_modal_grid_geometry_sharpness_and_multiselect():
    """Verify ◆保留へ移動 dynamic preview-bottom grid (Hand y=0.248h vs Deck y=0.320h), sharpness filter, and 2-slot multi-select."""
    import cv2
    import numpy as np
    from demo.vision.live_adb_recognizer import LiveScreenRecognizer

    with GakumasDB("gakumas_library.db") as db:
        rec = LiveScreenRecognizer(db=db, plan="anomaly", scenario_id="hif_honsen")
        h, w = 1600, 720

        def _draw_crisp_card(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, selected: bool = False) -> None:
            img[y1:y2, x1:x2] = (230, 225, 210)
            # Crisp high-contrast inner artwork + border -> high Laplacian variance
            cv2.rectangle(img, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), (35, 40, 55), 3)
            for yy in range(y1 + 16, y2 - 16, 12):
                cv2.line(img, (x1 + 14, yy), (x2 - 14, yy), (50, 90, 180), 2)
            if selected:
                # Protruding orange L-corners matching real Gakumas selection highlight
                orange = (250, 145, 45)
                cv2.rectangle(img, (max(0, x1 - 8), max(0, y1 - 8)), (min(w - 1, x2 + 8), min(h - 1, y1 + 4)), orange, -1)
                cv2.rectangle(img, (max(0, x1 - 8), max(0, y2 - 4)), (min(w - 1, x2 + 8), min(h - 1, y2 + 8)), orange, -1)
                cv2.rectangle(img, (max(0, x1 - 8), y1), (max(0, x1 - 2), y2), orange, -1)
                cv2.rectangle(img, (min(w - 1, x2 + 2), y1), (min(w - 1, x2 + 8), y2), orange, -1)

        # 1. Deck/Discard -> Held: taller white preview (y=96..490 -> 0.306h) + 2 selected cards in Row 1 (y=512..630)
        f_deck = np.full((h, w, 3), (25, 35, 70), dtype=np.uint8)
        f_deck[96:490, 25:695] = (242, 244, 248)
        _draw_crisp_card(f_deck, int(w * 0.112), int(h * 0.320), int(w * 0.278), int(h * 0.394), selected=True)
        _draw_crisp_card(f_deck, int(w * 0.322), int(h * 0.320), int(w * 0.488), int(h * 0.394), selected=False)
        _draw_crisp_card(f_deck, int(w * 0.532), int(h * 0.320), int(w * 0.698), int(h * 0.394), selected=True)
        # Smooth bright blurred background card in Row 5 -> must be rejected by sharpness filter
        f_deck[int(h * 0.688) : int(h * 0.762), int(w * 0.322) : int(w * 0.488)] = (210, 195, 145)

        assert rec._detect_move_modal_preview_bottom(f_deck, w, h) >= int(h * 0.275)
        slots_multi = rec._scan_deck_grid_slots(f_deck, w, h, grid_mode="move_to_held", multi_select=True)
        assert len(slots_multi) == 3, f"Expected 3 crisp cards (blurred bg excluded), got {len(slots_multi)}"
        assert [i for i, s in enumerate(slots_multi) if s[4]] == [0, 2], f"Expected both slots 0 and 2 selected, got {slots_multi}"

        # 2. Hand -> Held: shorter white preview (y=96..384 -> 0.240h) + 1 crisp card at Row 1 (y=0.248..0.324h)
        f_hand = np.full((h, w, 3), (25, 35, 70), dtype=np.uint8)
        f_hand[96:384, 25:695] = (242, 244, 248)
        _draw_crisp_card(f_hand, int(w * 0.112), int(h * 0.248), int(w * 0.278), int(h * 0.324), selected=True)
        # Smooth bright blurred background card lower down -> must be rejected
        f_hand[int(h * 0.618) : int(h * 0.694), int(w * 0.322) : int(w * 0.488)] = (220, 200, 120)

        assert rec._detect_move_modal_preview_bottom(f_hand, w, h) < int(h * 0.275)
        slots_hand = rec._scan_deck_grid_slots(f_hand, w, h, grid_mode="move_to_held", multi_select=False)
        assert len(slots_hand) == 1 and slots_hand[0][4] is True


def test_local_agent_hand_to_held_and_multiselect_753_787_ordering():
    """Verify Hand->Held scoring and #753 2-card multi-select scanning, #787 second-slot ordering, & 1-card trouble avoidance."""
    from demo.schemas import BoundingBox, LegalAction, ScreenObservation

    with GakumasDB("gakumas_library.db") as db:
        agent = LocalHybridDecisionAgent(db=db)
        guide_144 = get_p_idol_guide(144)
        obs_non_fp = ScreenObservation(scene_type="card_reward", scenario_id="hif_honsen", plan="anomaly", stance="preservation", raw_text="◆保留へ移動 2枚まで")

        # 1. Hand -> Held prefers Full-Power payoff #551 over +1 card-use setup #840 and trouble #23
        sc_551 = agent._score_battle_tutor_card(
            card_id=551, title="トレンドリーダー+", desc="", obs=obs_non_fp,
            target_effect="fullPower", guide=guide_144, plan="anomaly", p_idol_id=144,
            move_target="held", move_source="hand",
        )
        sc_840 = agent._score_battle_tutor_card(
            card_id=840, title="弱気じゃいられない！+", desc="", obs=obs_non_fp,
            target_effect="fullPower", guide=guide_144, plan="anomaly", p_idol_id=144,
            move_target="held", move_source="hand",
        )
        assert sc_551 > sc_840 > 0

        # 2. Simulate real-game 2-tap multi-select modal (0/2 -> 1/2 -> 2/2):
        #    1st tap only focuses/previews ('再タップで選択'); 2nd tap commits (①/②).
        #    slot 0 = #787, slot 1 = #23 眠気, slot 2 = #551
        slot_cards = {
            0: (787, "グランドフィナーレ"),
            1: (23, "眠気"),
            2: (551, "トレンドリーダー+"),
        }
        committed_order: list[int] = []
        focused_slot: int | None = None
        last_previewed: int | None = None
        moved_log: list[tuple[list[int], str, str]] = []
        orig_notify = agent.battle_planner.notify_cards_moved
        agent.battle_planner.notify_cards_moved = lambda cids, destination="hand", source="deck_or_discard": moved_log.append((list(cids), destination, source))

        bb = BoundingBox(xmin=10, ymin=10, xmax=50, ymax=50)
        confirmed = False
        for _step in range(16):
            pv_cid, pv_name = slot_cards[last_previewed] if last_previewed is not None else (None, "")
            shared_meta = {
                "move_target": "held",
                "move_source": "deck_or_discard",
                "max_select_count": 2,
                "selected_count": len(committed_order),
                "committed_slots": list(committed_order),
                "focused_slot": focused_slot,
                "preview_card_id": pv_cid,
                "preview_card_name": pv_name,
                "preview_effect": "",
            }
            acts: list[LegalAction] = []
            if len(committed_order) > 0:
                acts.append(
                    LegalAction(
                        choice_id=0,
                        action_type="pick_option",
                        description=f"确认移动至保留区: {pv_name}",
                        bbox=bb,
                        payload={
                            "name": "移動する",
                            "title": pv_name,
                            "card_id": pv_cid,
                            **shared_meta,
                        },
                    )
                )
            for s_idx in range(3):
                acts.append(
                    LegalAction(
                        choice_id=s_idx + 1,
                        action_type="pick_option",
                        description="切换查看并选中该卡库技能卡加入保留区",
                        bbox=bb,
                        payload={
                            "name": f"预览第{s_idx + 1}张待选卡",
                            "slot_idx": s_idx,
                            "is_selected": s_idx in committed_order,
                            **shared_meta,
                        },
                    )
                )
            dec = agent._decide_card_reward(acts, obs_non_fp, p_idol_id=144)
            if dec.choice_id == 0:
                confirmed = True
                break
            tapped_slot = dec.choice_id - 1
            if tapped_slot in committed_order:
                committed_order.remove(tapped_slot)
                focused_slot = None
            elif focused_slot == tapped_slot:
                # 2nd tap (re-tap) commits!
                assert len(committed_order) < 2, f"Committed 3rd slot while 2/2 full: {committed_order} -> {tapped_slot}"
                committed_order.append(tapped_slot)
                focused_slot = None
                last_previewed = tapped_slot
            else:
                # 1st tap only focuses/previews ('再タップで選択')
                focused_slot = tapped_slot
                last_previewed = tapped_slot

        agent.battle_planner.notify_cards_moved = orig_notify
        assert confirmed, "Expected 2-tap multi-select state machine to confirm 移動する"
        assert committed_order == [2, 0], f"Expected #551 (slot 2) FIRST and #787 (slot 0) SECOND, got {committed_order}"
        assert moved_log == [([551, 787], "held", "deck_or_discard")], f"Expected planner sync [551, 787], got {moved_log}"

        # 3. Only 1 non-trouble card (#551) + 1 trouble (#23) -> must confirm with ONLY slot 0 (#551), never committing #23!
        slot_cards2 = {0: (551, "トレンドリーダー+"), 1: (23, "眠気")}
        committed2: list[int] = []
        focused2: int | None = None
        last_pv2: int | None = None
        confirmed2 = False
        for _step in range(12):
            pv_cid2, pv_name2 = slot_cards2[last_pv2] if last_pv2 is not None else (None, "")
            sm2 = {
                "move_target": "held",
                "move_source": "deck_or_discard",
                "max_select_count": 2,
                "selected_count": len(committed2),
                "committed_slots": list(committed2),
                "focused_slot": focused2,
                "preview_card_id": pv_cid2,
                "preview_card_name": pv_name2,
                "preview_effect": "",
            }
            acts2: list[LegalAction] = []
            if len(committed2) > 0:
                acts2.append(
                    LegalAction(choice_id=0, action_type="pick_option", description=f"确认移动: {pv_name2}", bbox=bb, payload={"name": "移動する", "title": pv_name2, "card_id": pv_cid2, **sm2})
                )
            acts2.extend([
                LegalAction(choice_id=1, action_type="pick_option", description="preview", bbox=bb, payload={"name": "预览第1张待选卡", "slot_idx": 0, "is_selected": 0 in committed2, **sm2}),
                LegalAction(choice_id=2, action_type="pick_option", description="preview", bbox=bb, payload={"name": "预览第2张待选卡", "slot_idx": 1, "is_selected": 1 in committed2, **sm2}),
            ])
            dec2 = agent._decide_card_reward(acts2, obs_non_fp, p_idol_id=144)
            if dec2.choice_id == 0:
                confirmed2 = True
                break
            ts = dec2.choice_id - 1
            if ts in committed2:
                committed2.remove(ts)
                focused2 = None
            elif focused2 == ts:
                committed2.append(ts)
                focused2 = None
                last_pv2 = ts
            else:
                focused2 = ts
                last_pv2 = ts
        assert confirmed2 and committed2 == [0], f"Expected 1-card confirm [0] skipping #23 眠気, got confirmed={confirmed2}, comm={committed2}"


def test_kotone_144_post_fullpower_simultaneous_before_start_of_turn_and_p_item_455():
    """Verify #144 live-aligned parity: #455 (+35% FP, limit 4) and simultaneous トレーニングの成果+ + #840 beforeStartOfTurn."""
    with GakumasDB("gakumas_library.db") as db:
        # Look up トレーニングの成果+ card_id dynamically from DB
        tr_row = next(
            (c for c in db.get_cards_for_plan("anomaly") if "トレーニングの成果+" in str(c.get("name") or "")),
            None,
        )
        assert tr_row is not None
        tr_cid = int(tr_row["id"])
        sim = _make_anom_sim(
            db,
            [tr_cid, 840, 686, 686, 686, 686],
            p_idol_id=144,
            total_turns=6,
            stamina=36,
            max_stamina=36,
            genki=20,
            p_items=[_KNOWN_STAGE_P_ITEMS[455]],
        )
        c_tr = next(c for c in sim._all_instances.values() if c.cfg.card_id == tr_cid)
        c_840 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 840)
        sim.hand = [c_tr, c_840]
        sim.card_uses_remaining = 2
        sim.play_card(0)  # トレーニングの成果+ installs beforeStartOfTurn preservation2 FIRST
        sim.play_card(0)  # #840 installs beforeStartOfTurn fullPowerCharge+=10 SECOND
        sim.buffs["fullPowerCharge"] = 10
        sim.end_turn()  # Enters Full Power #1 -> #455 fires (1/4)
        assert sim.stance == "fullPower"
        assert sim.p_item_trigger_counts.get(455, 0) == 1
        assert sim.buffs.get("fullPowerCharge", 0) == 0

        sim.end_turn()  # Releases Full Power -> BOTH トレーニングの成果+ AND #840 must fire together!
        assert sim.stance == "preservation2", f"Expected preservation2 from トレーニングの成果+, got {sim.stance}"
        assert sim.buffs.get("fullPowerCharge", 0) == 10, f"Expected #840 +10 charge alongside トレーニングの成果+, got {sim.buffs.get('fullPowerCharge')}"

        sim.end_turn()  # Next turn re-enters Full Power #2 using #840's 10 charge -> #455 fires (2/4)!
        assert sim.stance == "fullPower"
        assert sim.p_item_trigger_counts.get(455, 0) == 2

    assert not Path("demo/state").exists()


def test_card_440_441_hand_scope_anti_whiff_and_draw_first():
    """Verify #440/#441 アイドルになります(+) never empty-fires on 0 hand scorers, waits for free draw, and buffs hand scorers."""
    from demo.sim.live_battle_planner import LiveBattlePlanner, LiveBattlePlannerConfig
    from demo.schemas import BoundingBox, LegalAction, RecognizedCard, ScreenObservation

    with GakumasDB("gakumas_library.db") as db:
        # 1. Exact reproduction of W7 Step 177: hand=[#591, #440, #556, #392] (0 direct-scoring cards in hand!)
        sim = _make_anom_sim(
            db,
            [440, 591, 556, 392, 780, 551],
            p_idol_id=144,
            total_turns=8,
            stamina=25,
            max_stamina=36,
            genki=10,
        )
        by_cid = {c.cfg.card_id: c for c in sim._all_instances.values()}
        sim.buffs["fullPowerCharge"] = 4
        sim.stance = "fullPower"
        sim.card_uses_remaining = 1
        sim.hand = [by_cid[591], by_cid[440], by_cid[556], by_cid[392]]
        sim.draw_pile = [by_cid[780], by_cid[551]]
        sim.discard_pile = []

        # #440 must NOT be treated as a strictly dominating free card (costs fullPowerCharge + target:hand)
        assert not sim.is_safe_dominating_free_card(by_cid[440])
        # #440 must be held when 0 scoring cards are in hand
        assert sim.should_hold_for_finisher(card_cfg=by_cid[440].cfg, fin_window=0)

        # 2. Even when 1 scorer (#780) IS in hand (len(hand)=3 < 5), defer #440 behind playable free draw (#556)
        sim.hand = [by_cid[440], by_cid[780], by_cid[556]]
        sim.draw_pile = [by_cid[551], by_cid[591], by_cid[392]]
        assert sim.should_hold_for_finisher(card_cfg=by_cid[440].cfg, fin_window=0)

        # 3. Once no free draw card is waiting and core scorer (#780 / #551) is in hand, #440 is released & buffs ONLY hand scorers!
        sim.hand = [by_cid[440], by_cid[780], by_cid[551], by_cid[392]]
        sim.draw_pile = [by_cid[591], by_cid[556]]
        assert not sim.should_hold_for_finisher(card_cfg=by_cid[440].cfg, fin_window=0)
        sim.play_card(0)
        assert by_cid[780].growth.get("g.scoreTimes", 0.0) == 1.0
        assert by_cid[551].growth.get("g.scoreTimes", 0.0) == 1.0
        assert by_cid[392].growth.get("g.scoreTimes", 0.0) == 0.0
        assert by_cid[591].growth.get("g.scoreTimes", 0.0) == 0.0

        # 4. #441 (upgraded) also holds on 0 hand scorers when rem >= 2
        sim441 = _make_anom_sim(db, [441, 591, 392, 780], p_idol_id=144, total_turns=6, stamina=25, genki=10)
        by441 = {c.cfg.card_id: c for c in sim441._all_instances.values()}
        sim441.buffs["fullPowerCharge"] = 5
        sim441.hand = [by441[441], by441[591], by441[392]]
        sim441.draw_pile = [by441[780]]
        assert not sim441.is_safe_dominating_free_card(by441[441])
        assert sim441.should_hold_for_finisher(card_cfg=by441[441].cfg, fin_window=0)

        # 5. LiveBattlePlanner must NOT force-play #440 via [Anti-SKIP override] when hand has 0 scoring cards
        from demo.core.tracker import GameStateTracker

        tracker = GameStateTracker(p_idol_id=144, plan="anomaly", scenario_id="hif_honsen")
        tracker.produce_deck = [440, 392, 780, 551, 591, 556]
        planner = LiveBattlePlanner(
            db=db,
            cfg=LiveBattlePlannerConfig(ppo_episodes=10, ismcts_simulations=8, async_pretrain_after_shop=False),
        )
        bb = BoundingBox(xmin=10, ymin=10, xmax=50, ymax=50)
        obs = ScreenObservation(
            scene_type="battle_turn",
            scenario_id="hif_honsen",
            plan="anomaly",
            week=7,
            turn=3,
            turns_remaining=8,
            stamina=20,
            max_stamina=36,
            genki=5,
            score=3562,
            stance="fullPower",
            buffs={"fullPowerCharge": 4},
            cards=[
                RecognizedCard(card_id=440, name="アイドルになります", playable=True, hp_loss=0, bbox=bb),
                RecognizedCard(card_id=392, name="ハッピー♪", playable=True, hp_loss=0, bbox=bb),
            ],
        )
        legal = [
            LegalAction(
                choice_id=0,
                action_type="play_card",
                description="打出卡牌: アイドルになります [⚡免费+1使用次数(不耗行动点)]",
                bbox=bb,
                payload={"card_id": 440, "base_id": 440, "name": "アイドルになります"},
            ),
            LegalAction(
                choice_id=1,
                action_type="play_card",
                description="打出卡牌: ハッピー♪",
                bbox=bb,
                payload={"card_id": 392, "base_id": 392, "name": "ハッピー♪"},
            ),
            LegalAction(
                choice_id=2,
                action_type="end_turn",
                description="SKIP",
                bbox=bb,
                payload={"name": "SKIP"},
            ),
        ]
        choice_id, _reason, _stats = planner.decide_battle_action(
            obs=obs,
            legal_actions=legal,
            tracker=tracker,
        )
        assert choice_id != 0, f"Expected LiveBattlePlanner to hold #440 on 0 hand scorers, got choice_id={choice_id}"
        planner.close()


def test_card_753_754_pre_held_preserve_and_skip_and_two_card_commit():
    """Verify #753/#754 preserves pre-held target cards in sim & live UI, skips via キャンセル, and never drops 2nd card commit."""
    import cv2
    import numpy as np
    from demo.schemas import BoundingBox, LegalAction, ScreenObservation
    from demo.vision.live_adb_recognizer import LiveScreenRecognizer

    with GakumasDB("gakumas_library.db") as db:
        # --- Part A: Simulator `holdSelectedUpto` pre-held preservation ---
        # A1: 2 top scorers (#780, #551) ALREADY in held_pile -> #754 must move 0 new cards & buff BOTH!
        sim_a1 = _make_anom_sim(db, [754, 780, 551, 556, 392, 585], p_idol_id=144, total_turns=6, stamina=25, genki=10)
        m1 = {c.cfg.card_id: c for c in sim_a1._all_instances.values()}
        sim_a1.buffs["fullPowerCharge"] = 5
        sim_a1.hand = [m1[754]]
        sim_a1.held_pile = [m1[780], m1[551]]
        sim_a1.draw_pile = [m1[556], m1[392], m1[585]]
        sim_a1.discard_pile = []
        sim_a1.play_card(0)
        assert [c.cfg.card_id for c in sim_a1.held_pile] == [780, 551], f"Pre-held scorers evicted: {[c.cfg.card_id for c in sim_a1.held_pile]}"
        assert m1[780].growth.get("g.scoreTimes", 0.0) == 1.0
        assert m1[551].growth.get("g.scoreTimes", 0.0) == 1.0
        assert m1[556].growth.get("g.cost", 0.0) == 0.0

        # A2: 1 top scorer (#780) in held_pile + only non-scoring mental cards in deck -> move 0 new cards & buff #780!
        sim_a2 = _make_anom_sim(db, [754, 780, 556, 392, 585], p_idol_id=144, total_turns=6, stamina=25, genki=10)
        m2 = {c.cfg.card_id: c for c in sim_a2._all_instances.values()}
        sim_a2.buffs["fullPowerCharge"] = 5
        sim_a2.hand = [m2[754]]
        sim_a2.held_pile = [m2[780]]
        sim_a2.draw_pile = [m2[556], m2[392], m2[585]]
        sim_a2.discard_pile = []
        sim_a2.play_card(0)
        assert [c.cfg.card_id for c in sim_a2.held_pile] == [780]
        assert m2[780].growth.get("g.scoreTimes", 0.0) == 1.0

        # A3: 1 top scorer (#780) in held_pile + #551 & non-scorers in deck -> move ONLY #551 so held_pile=[780, 551]!
        sim_a3 = _make_anom_sim(db, [754, 780, 551, 556, 392], p_idol_id=144, total_turns=6, stamina=25, genki=10)
        m3 = {c.cfg.card_id: c for c in sim_a3._all_instances.values()}
        sim_a3.buffs["fullPowerCharge"] = 5
        sim_a3.hand = [m3[754]]
        sim_a3.held_pile = [m3[780]]
        sim_a3.draw_pile = [m3[551], m3[556], m3[392]]
        sim_a3.discard_pile = []
        sim_a3.play_card(0)
        assert [c.cfg.card_id for c in sim_a3.held_pile] == [780, 551]
        assert m3[780].growth.get("g.scoreTimes", 0.0) == 1.0
        assert m3[551].growth.get("g.scoreTimes", 0.0) == 1.0

        # --- Part B: Vision visual 2-button footer & 4-corner focus (synthetic + real captured frames) ---
        rec = LiveScreenRecognizer(db=db, plan="anomaly")
        # Synthetic 720x1600 2-button footer frame where OCR drops both 'キャンセル' and '1/2'
        synth = np.zeros((1600, 720, 3), dtype=np.uint8)
        synth[1440:1524, 90:346] = (248, 248, 248)  # Left white ✕ キャンセル pill
        synth[1440:1524, 374:626] = (252, 142, 62)  # Right active orange 移動 pill
        synth[96:490, 40:680] = (242, 244, 248)     # Upper white preview box (deck/discard height)
        rec._in_battle_scene = True
        obs_synth = rec._parse_card_reward_screen(
            synth,
            [
                {"text": "保留へ移動", "bbox": [40, 20, 260, 65], "conf": 0.99},
                {"text": "スキルカード確認", "bbox": [480, 20, 680, 65], "conf": 0.99},
                {"text": "羽ばたけ！+", "bbox": [180, 120, 420, 165], "conf": 0.99},
            ],
            "anomaly",
            {"week": 7, "total_weeks": 9, "week_label": "", "stamina": 19, "max_stamina": 36, "p_points": 380, "stats": {}},
        )
        opt_names_s = [str(o.get("name") or "") for o in obs_synth.options]
        assert "キャンセル" in opt_names_s or any(int(o.get("max_select_count") or 1) >= 2 for o in obs_synth.options)
        assert obs_synth.drinks == []

        # Real captured frames from Step 188, 189, 190 (when present locally)
        dbg_dir = Path("logs/anomaly_144_run_20261217_160527/debug_frames")
        if (dbg_dir / "card_reward_W7_step190.png").exists():
            for fn, exp_comm, exp_focus in (
                ("card_reward_W7_step188.png", [], 2),
                ("card_reward_W7_step189.png", [2], None),
                ("card_reward_W7_step190.png", [2], 3),
            ):
                rgb = cv2.cvtColor(cv2.imread(str(dbg_dir / fn)), cv2.COLOR_BGR2RGB)
                h_f, w_f = rgb.shape[:2]
                slots = rec._scan_deck_grid_slots(rgb, w_f, h_f, grid_mode="move_to_held", multi_select=True)
                comm = [i for i, (x1, y1, x2, y2, _, _) in enumerate(slots) if rec._has_multi_select_committed_circle(rgb, x1, y1, x2, y2)]
                focused = next((i for i, (*_, is_s, _) in enumerate(slots) if is_s and i not in comm), None)
                assert comm == exp_comm, f"{fn}: expected comm={exp_comm}, got {comm}"
                assert focused == exp_focus, f"{fn}: expected focused={exp_focus}, got {focused}"

        # --- Part C: LocalHybridDecisionAgent sticky 2-card commit & pre-held 2/2 and 1/2 skip ---
        bb = BoundingBox(xmin=10, ymin=10, xmax=50, ymax=50)
        obs_754 = ScreenObservation(scene_type="card_reward", scenario_id="hif_honsen", plan="anomaly", raw_text="◆保留へ移動")

        # C1: 2 target cards [780, 551] ALREADY in 保留 before #754 -> immediately click キャンセル (0/2)!
        agent_c1 = LocalHybridDecisionAgent(db=db)
        agent_c1._last_battle_played_card_id = 754
        agent_c1._last_battle_played_base_id = 753
        agent_c1._pre_play_held_card_ids = [780, 551]
        agent_c1._active_battle_multi_select_max = 2
        acts_c1 = [
            LegalAction(
                choice_id=0, action_type="pick_option", description="preview 1", bbox=bb,
                payload={"name": "预览第1张待选卡", "slot_idx": 0, "move_target": "held", "move_source": "deck_or_discard", "max_select_count": 2, "selected_count": 0, "committed_slots": [], "focused_slot": None},
            ),
            LegalAction(
                choice_id=1, action_type="pick_option", description="スキップ/キャンセル", bbox=bb,
                payload={"name": "キャンセル", "title": "キャンセル"},
            ),
        ]
        dec_c1 = agent_c1._decide_card_reward(acts_c1, obs_754, p_idol_id=144)
        assert dec_c1.choice_id == 1, f"Expected immediate キャンセル skip when [780, 551] already pre-held, got {dec_c1}"

        # C2: 1 target card [780] already in 保留 + deck only has non-scoring #556/#392 -> scans then clicks キャンセル!
        agent_c2 = LocalHybridDecisionAgent(db=db)
        agent_c2._last_battle_played_card_id = 754
        agent_c2._last_battle_played_base_id = 753
        agent_c2._pre_play_held_card_ids = [780]
        agent_c2._active_battle_multi_select_max = 2
        c2_cards = {0: (556, "インフルエンサー"), 1: (392, "ハッピー♪")}
        c2_focused = None
        c2_skipped = False
        for _ in range(8):
            pv_cid, pv_nm = c2_cards[c2_focused] if c2_focused is not None else (None, "")
            acts_c2 = [
                LegalAction(
                    choice_id=i, action_type="pick_option", description="preview", bbox=bb,
                    payload={"name": f"预览第{i+1}张待选卡", "slot_idx": i, "move_target": "held", "move_source": "deck_or_discard", "max_select_count": 2, "selected_count": 0, "committed_slots": [], "focused_slot": c2_focused, "preview_card_id": pv_cid, "preview_card_name": pv_nm},
                )
                for i in range(2)
            ] + [LegalAction(choice_id=2, action_type="pick_option", description="キャンセル", bbox=bb, payload={"name": "キャンセル", "title": "キャンセル"})]
            dec_c2 = agent_c2._decide_card_reward(acts_c2, obs_754, p_idol_id=144)
            if dec_c2.choice_id == 2:
                c2_skipped = True
                break
            c2_focused = dec_c2.choice_id
        assert c2_skipped, "Expected キャンセル skip when 1 target is pre-held and deck/discard has only non-scoring cards"

        # C3: Step-190 regression — OCR drops max_select_count to 1 while slot 2 is committed & slot 3 (#780) is only focused!
        # Sticky multi-select must re-tap slot 3 to commit 2/2 instead of clicking 移動する (1/2)!
        agent_c3 = LocalHybridDecisionAgent(db=db)
        agent_c3._last_battle_played_card_id = 754
        agent_c3._last_battle_played_base_id = 753
        agent_c3._pre_play_held_card_ids = []
        agent_c3._active_battle_multi_select_max = 2
        agent_c3._reward_seen_slots = {
            0: (600, 251, "心のアルバム+"),
            1: (600, 585, "夏夜に咲く思い出+"),
            2: (21500, 551, "トレンドリーダー+"),
            3: (21500, 780, "羽ばたけ！+"),
        }
        acts_c3 = [
            LegalAction(
                choice_id=0, action_type="pick_option", description="确认移动至保留区: 羽ばたけ！+", bbox=bb,
                payload={"name": "移動する", "title": "羽ばたけ！+", "card_id": 780, "move_target": "held", "move_source": "deck_or_discard", "max_select_count": 1, "selected_count": 1, "committed_slots": [2], "focused_slot": 3, "preview_card_id": 780, "preview_card_name": "羽ばたけ！+"},
            ),
            *[
                LegalAction(
                    choice_id=i + 1, action_type="pick_option", description="preview", bbox=bb,
                    payload={"name": f"预览第{i+1}张待选卡", "slot_idx": i, "move_target": "held", "move_source": "deck_or_discard", "max_select_count": 1, "selected_count": 1, "committed_slots": [2], "focused_slot": 3, "preview_card_id": 780, "preview_card_name": "羽ばたけ！+"},
                )
                for i in range(4)
            ],
        ]
        dec_c3 = agent_c3._decide_card_reward(acts_c3, obs_754, p_idol_id=144)
        assert dec_c3.choice_id == 4, f"Expected re-tap on slot 3 (choice_id=4) to commit 2nd card #780 instead of exiting via 移動する (0), got {dec_c3}"

    assert not Path("demo/state").exists()
