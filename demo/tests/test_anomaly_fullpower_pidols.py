"""Verification suite for all 19 Anomaly Full-Power P-idols (17 fullPower + #91/#93 Misuzu),
#92 strength-axis exclusion, simulation mechanics, AnomalyBattleRules tactical holds/priors,
LocalHybridDecisionAgent drafting/guards/modals, and LiveScreenRecognizer synthetic frames."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.anomaly_idol_guides import ANOMALY_IDOL_GUIDE_REGISTRY
from demo.core.db import GakumasDB
from demo.core.idol_guides import get_p_idol_guide
from demo.core.rules import format_card_conditions_zh, inspect_card_cost_and_conditions
from demo.core.tracker import GameStateTracker
from demo.schemas import (
    BoundingBox,
    LegalAction,
    ScreenObservation,
)
from demo.sim.battle_simulator import (
    BattleConfig,
    CardConfig,
    HeadlessBattleSimulator,
    PItemConfig,
    TurnMultiplierSpec,
    _make_card_config,
    _make_drink_config,
)
from demo.sim.ismcts import ISMCTSConfig
from demo.sim.live_battle_planner import (
    _ANOMALY_FULL_POWER_OR_PRES_PIDS,
    _KNOWN_STAGE_P_ITEMS,
    LiveBattlePlanner,
    LiveBattlePlannerConfig,
)
from demo.sim.plan_rules import ANOMALY_RULES, AnomalyBattleRules
from demo.vision.live_adb_recognizer import LiveScreenRecognizer


FULL_POWER_17_PIDS: Tuple[int, ...] = (
    60, 65, 71, 74, 77, 82, 84, 86, 105, 109, 120, 123, 144, 147, 156, 157, 162, 172,
)
FULL_POWER_19_PIDS: Tuple[int, ...] = FULL_POWER_17_PIDS + (91, 93)
STRENGTH_EXCLUDED_PIDS: Tuple[int, ...] = (92, 129, 135, 161, 168)


def _make_sim(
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
) -> HeadlessBattleSimulator:
    deck_cfgs: List[CardConfig] = [_make_card_config(db, cid) for cid in deck_ids]
    sched = [
        TurnMultiplierSpec("Vo", float(m))
        for m in (turn_mults if turn_mults is not None else [1.0] * total_turns)
    ]
    cfg = BattleConfig(
        scenario_id="test_fp_pidols",
        stage_name="FullPower Audit Test",
        p_idol_id=p_idol_id,
        idol_name=f"PID_{p_idol_id}",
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


def _place_hand(sim: HeadlessBattleSimulator, card_ids: List[int]) -> None:
    """Move requested card_ids to hand cleanly from any pile."""
    chosen = []
    used_uids = set()
    for cid in card_ids:
        inst = next(
            c for c in sim._all_instances.values()
            if c.cfg.card_id == cid and c.uid not in used_uids
        )
        used_uids.add(inst.uid)
        chosen.append(inst)
    for z in (sim.hand, sim.draw_pile, sim.discard_pile, sim.exhaust_pile, sim.held_pile):
        z[:] = [c for c in z if c.uid not in used_uids]
    rest = [c for c in sim.hand]
    sim.hand = chosen
    sim.draw_pile.extend(rest)


# ---------------------------------------------------------------------------
# 1. Guides & #92 Strength-Axis Scope Verification
# ---------------------------------------------------------------------------


def test_guides_all_19_fullpower_pidols_and_92_strength_exclusion():
    """Verify all 19 Full-Power P-idol guides, key fixes, and strict #92 strength-axis exclusion."""
    with GakumasDB("gakumas_library.db") as db:
        assert len(ANOMALY_IDOL_GUIDE_REGISTRY) == 41
        for pid in FULL_POWER_19_PIDS:
            g = get_p_idol_guide(pid)
            assert g is not None, f"Missing guide for PID #{pid}"
            assert g.plan == "anomaly"
            trig = str((g.unique_p_item or {}).get("trigger") or "")
            assert trig and "见DSL精确触发条件" not in trig, f"PID #{pid} still has boilerplate trigger"
            assert g.recommended_cards, f"PID #{pid} missing recommended_cards"
            for cid in g.recommended_cards:
                assert db.get_card_by_id(int(cid)) is not None, f"PID #{pid} references invalid card #{cid}"

        # #60 typo fixed (全力値+4/+5 & 消費体力減少2/3ターン, NOT +3/+4)
        g60 = get_p_idol_guide(60)
        blob60 = " ".join(g60.core_mechanics) + " " + " ".join(g60.signature_cards)
        assert "+4/+5" in blob60 or ("全力値+4" in blob60 and "全力値+5" in blob60)
        assert "全力値+3/+4" not in blob60

        # #71 has #394/#395 嬉しい誤算(+)
        g71 = get_p_idol_guide(71)
        assert 394 in g71.recommended_cards and 395 in g71.recommended_cards

        # #74 has #380/#381 ジャストアピール(+)
        g74 = get_p_idol_guide(74)
        assert 380 in g74.recommended_cards and 381 in g74.recommended_cards

        # #82 has 強気 bridge cards
        g82 = get_p_idol_guide(82)
        assert any(cid in g82.recommended_cards for cid in (702, 703, 432, 433, 769, 770))
        assert "強気" in " ".join(g82.core_mechanics)

        # #147 has #935 恩に報いる一番星 full Japanese description
        g147 = get_p_idol_guide(147)
        blob147 = " ".join(g147.signature_cards) + " " + " ".join(g147.core_mechanics)
        assert "恩に報いる一番星" in blob147
        assert "体力消費コスト値増加+5" in blob147
        assert "パラメータ上昇回数増加+1" in blob147
        assert "パラメータ値増加+10" in blob147

        # #109 & #162 warn against #37 レッスン中1回の制限削除
        for pid_warn in (109, 162):
            gw = get_p_idol_guide(pid_warn)
            blob_w = " ".join(gw.anti_synergies) + " " + " ".join(gw.core_mechanics)
            assert "制限削除" in blob_w or "#37" in blob_w, f"PID #{pid_warn} missing #37 制限削除 warning"

        # #92 [ゆっくり、一歩ずつ] 秦谷 美鈴 (SR) MUST be strength-axis everywhere (Scope Update #61)
        g92 = get_p_idol_guide(92)
        assert g92 is not None
        assert g92.recommended_effect == "strength"
        assert g92.caution_cards == {}
        assert 542 in g92.recommended_cards and 543 in g92.recommended_cards

        assert 92 not in AnomalyBattleRules.FULL_POWER_AND_MISUZU_PIDS
        assert 92 not in _ANOMALY_FULL_POWER_OR_PRES_PIDS
        assert set(FULL_POWER_19_PIDS) == set(AnomalyBattleRules.FULL_POWER_AND_MISUZU_PIDS)
        assert set(FULL_POWER_19_PIDS) == set(_ANOMALY_FULL_POWER_OR_PRES_PIDS)

        sim_92 = _make_sim(db, [542, 372, 372, 372, 372], p_idol_id=92, drinks=[27], total_turns=6)
        dr27 = _make_drink_config(db, 27)
        assert ANOMALY_RULES.should_auto_play_early_drink_now(sim_92, dr27) is False

        agent = LocalHybridDecisionAgent(db=db, planner_cfg=LiveBattlePlannerConfig())
        assert agent._resolve_idol_and_effect(None, p_idol_id=92)[1] == "strength"

        # Other strength-axis idols (#129, #135, #161, #168) also remain strength and outside FP sets
        for spid in STRENGTH_EXCLUDED_PIDS:
            sg = get_p_idol_guide(spid)
            assert sg is not None and sg.recommended_effect == "strength"
            assert spid not in AnomalyBattleRules.FULL_POWER_AND_MISUZU_PIDS
            assert spid not in _ANOMALY_FULL_POWER_OR_PRES_PIDS


# ---------------------------------------------------------------------------
# 2. Core Bug Fixes & Deep Mechanics Across All 19 Full-Power P-idols
# ---------------------------------------------------------------------------


def test_105_582_plus_753_delayed_turn_no_recursion_and_p_item_315_316():
    """#105 #582 + #753 delayed at:turn fullPowerCharge+=5 in 温存 triggers +1 ONCE with zero RecursionError."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_sim(
            db,
            [582, 753, 449, 449, 449, 449],
            p_idol_id=105,
            stamina=30,
            genki=10,
            initial_fp_charge=2,
            total_turns=6,
            p_items=[_KNOWN_STAGE_P_ITEMS[315]],
        )
        _place_hand(sim, [582, 753])
        sim.card_uses_remaining = 3
        sim.play_card(0)  # #582 -> preservation2 + at:fullPowerChargeIncreased (+1 if isDirectEffect & isPreservation)
        assert sim.stance == "preservation2"
        sim.play_card(0)  # #753 (costs 2 FP charge -> 0; schedules at:turn fullPowerCharge+=5)
        assert sim.buffs.get("fullPowerCharge", 0) == 0

        # Next turn: #753's at:turn fires fullPowerCharge+=5 while still preservation2 -> #582 adds +1 ONCE (total 6)
        sim.end_turn()
        assert sim.buffs.get("fullPowerCharge", 0) == 6, (
            f"Expected 5 (#753) + 1 (#582) = 6 without RecursionError, got {sim.buffs.get('fullPowerCharge')}"
        )

        # Verify #315 vs #316 夢見る星(+): 3 cards in 全力 -> +50% charge buff, -1/0 HP, next-turn preservation2
        for iid, expected_hp_loss in ((315, 1), (316, 0)):
            sim_p = _make_sim(
                db,
                [448, 449, 448, 449, 448, 449],
                p_idol_id=105,
                stamina=30,
                genki=20,
                initial_fp_charge=10,
                total_turns=5,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            assert sim_p.stance == "fullPower"
            sim_p.card_uses_remaining = 4
            hp_before = sim_p.stamina
            sim_p.play_card(0)  # card 1
            sim_p.play_card(0)  # card 2
            assert sim_p.p_item_trigger_counts.get(iid, 0) == 0
            sim_p.play_card(0)  # card 3 -> triggers #315/#316!
            assert sim_p.p_item_trigger_counts.get(iid, 0) >= 1
            assert sim_p.stamina == hp_before - expected_hp_loss
            assert sim_p.total_fp_charge_buff() == pytest.approx(0.5)
            # Clear charge so next turn doesn't re-enter fullPower before preservation2
            sim_p.buffs["fullPowerCharge"] = 0
            sim_p.end_turn()
            assert sim_p.stance == "preservation2"


def test_hold_card_zone_isolation_65_120_vs_109():
    """#65/#120 plain holdCard never pulls from exhaust_pile; #109 holdCard[removed](604) still pulls from exhaust_pile."""
    with GakumasDB("gakumas_library.db") as db:
        # #65 #184/#185: exhausted #466 MUST NOT be pulled into held_pile, while draw/discard #466 IS pulled
        for iid, charge_gain in ((184, 5), (185, 8)):
            sim_ex = _make_sim(
                db,
                [466, 449, 449, 449, 449],
                p_idol_id=65,
                total_turns=4,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            c466 = next(c for c in sim_ex._all_instances.values() if c.cfg.card_id == 466)
            for z in (sim_ex.hand, sim_ex.draw_pile, sim_ex.discard_pile, sim_ex.held_pile):
                if c466 in z:
                    z.remove(c466)
            sim_ex.exhaust_pile.append(c466)
            sim_ex.cumulative_full_power_charge = 5
            sim_ex.end_turn()
            assert sim_ex.p_item_trigger_counts.get(iid, 0) == 1
            assert sim_ex.buffs.get("fullPowerCharge", 0) == charge_gain
            assert c466 in sim_ex.exhaust_pile and c466 not in sim_ex.held_pile

            # Non-exhausted #466 in draw_pile IS pulled into held_pile
            sim_ok = _make_sim(
                db,
                [466, 449, 449, 449, 449],
                p_idol_id=65,
                total_turns=4,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            c466_ok = next(c for c in sim_ok._all_instances.values() if c.cfg.card_id == 466)
            for z in (sim_ok.hand, sim_ok.discard_pile, sim_ok.exhaust_pile, sim_ok.held_pile):
                if c466_ok in z:
                    z.remove(c466_ok)
            if c466_ok not in sim_ok.draw_pile:
                sim_ok.draw_pile.append(c466_ok)
            sim_ok.cumulative_full_power_charge = 5
            sim_ok.end_turn()
            assert c466_ok in sim_ok.held_pile

        # #120 #364/#365: exhausted #638 MUST NOT be pulled; non-exhausted #638 IS pulled
        sim120 = _make_sim(
            db,
            [638, 449, 449, 449, 449],
            p_idol_id=120,
            total_turns=4,
            p_items=[_KNOWN_STAGE_P_ITEMS[364]],
        )
        c638 = next(c for c in sim120._all_instances.values() if c.cfg.card_id == 638)
        for z in (sim120.hand, sim120.draw_pile, sim120.discard_pile, sim120.held_pile):
            if c638 in z:
                z.remove(c638)
        sim120.exhaust_pile.append(c638)
        sim120.buffs["fullPowerCharge"] = 10
        sim120.end_turn()
        assert sim120.p_item_trigger_counts.get(364, 0) == 1
        assert c638 in sim120.exhaust_pile and c638 not in sim120.held_pile

        # #109 #329/#330: holdCard[removed](604) MUST still pull #604 from exhaust_pile on Full Power release
        for iid, score_grow in ((329, 5), (330, 12)):
            sim109 = _make_sim(
                db,
                [604, 449, 449, 449, 449],
                p_idol_id=109,
                stamina=30,
                initial_fp_charge=10,
                total_turns=5,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            assert sim109.stance == "fullPower"
            _place_hand(sim109, [604])
            sim109.card_uses_remaining = 2
            c604 = sim109.hand[0]
            sim109.play_card(0)
            assert c604 in sim109.exhaust_pile
            sim109.buffs["fullPowerCharge"] = 0
            sim109.end_turn()  # Full Power releases -> #329/#330 pulls #604 from exhaust_pile into held_pile!
            assert sim109.p_item_trigger_counts.get(iid, 0) == 1
            assert c604 in sim109.held_pile
            assert c604 not in sim109.exhaust_pile
            assert c604.growth.get("g.score") == pytest.approx(score_grow)
            assert c604.growth.get("g.fullPowerCharge") == pytest.approx(2.0)
            assert c604.growth.get("g.typedCost") == pytest.approx(-2.0)


def test_123_829_use_selected_never_self_kills_with_787_and_p_item_381_382():
    """#123 #829 useSelected must skip #787 when turns_remaining > 1, use #787 on final turn, and trigger #381/#382."""
    with GakumasDB("gakumas_library.db") as db:
        # Mid-battle (turns_remaining > 1 after end_turn): must NOT play #787
        sim_mid = _make_sim(
            db,
            [829, 787, 406, 449, 449, 449],
            p_idol_id=123,
            stamina=30,
            max_stamina=30,
            genki=10,
            initial_fp_charge=5,
            total_turns=5,
            p_items=[_KNOWN_STAGE_P_ITEMS[381]],
        )
        _place_hand(sim_mid, [829])
        sim_mid.card_uses_remaining = 1
        sim_mid.play_card(0)  # #829 adds +5 FP charge (5->10) & +1 use; schedules startOfTurn useSelected
        assert sim_mid.buffs.get("fullPowerCharge", 0) == 10
        sim_mid.end_turn()  # Enters Full Power on turn 2 (turns_remaining == 4 > 1) -> #829 fires
        assert sim_mid.stance == "fullPower"
        assert sim_mid.stamina > 0, "#829 must NOT self-kill with #787 when turns_remaining > 1"
        c787_mid = next(c for c in sim_mid._all_instances.values() if c.cfg.card_id == 787)
        c406_mid = next(c for c in sim_mid._all_instances.values() if c.cfg.card_id == 406)
        assert c787_mid not in sim_mid.exhaust_pile, "#787 must remain unplayed mid-battle"
        assert c406_mid in sim_mid.exhaust_pile, "Expected safe Full-Power active #406 to be selected instead"
        assert sim_mid.p_item_trigger_counts.get(381, 0) == 1

        # Final turn (turns_remaining == 1): #829 SHOULD pick #787 for max final burst!
        sim_fin = _make_sim(
            db,
            [829, 787, 406, 418, 449, 449],
            p_idol_id=123,
            stamina=30,
            max_stamina=30,
            genki=10,
            initial_fp_charge=5,
            total_turns=2,
            p_items=[_KNOWN_STAGE_P_ITEMS[382]],
        )
        _place_hand(sim_fin, [829])
        sim_fin.card_uses_remaining = 1
        sim_fin.play_card(0)
        sim_fin.end_turn()  # Turn 2 of 2 (turns_remaining == 1) -> #829 picks #787!
        assert sim_fin.stance == "fullPower"
        c787_fin = next(c for c in sim_fin._all_instances.values() if c.cfg.card_id == 787)
        assert c787_fin in sim_fin.exhaust_pile, "Expected #829 to unleash #787 on final turn"
        assert sim_fin.p_item_trigger_counts.get(382, 0) == 1
        # Verify #382 buffed mental cards WITH genki+= (#418) by +5, while non-genki mental (#449) stays at 0
        c418_fin = next(c for c in sim_fin._all_instances.values() if c.cfg.card_id == 418)
        c449_fin = next(c for c in sim_fin._all_instances.values() if c.cfg.card_id == 449)
        assert c418_fin.growth.get("g.genki") == pytest.approx(5.0)
        assert c449_fin.growth.get("g.genki", 0.0) == pytest.approx(0.0)


def test_147_20_charge_overcharge_triggers_463_464_and_935():
    """#147 #463/#464 & #935 require remaining fullPowerCharge >= 10 AFTER paying 10 (>= 20 pre-turn)."""
    with GakumasDB("gakumas_library.db") as db:
        # 15 pre-turn charge -> only 5 remaining -> NEITHER #463 nor #935 triggers
        sim_low = _make_sim(
            db,
            [935, 406, 480, 604, 449, 449],
            p_idol_id=147,
            stamina=30,
            total_turns=4,
            p_items=[_KNOWN_STAGE_P_ITEMS[463]],
        )
        _place_hand(sim_low, [935])
        sim_low.play_card(0)
        sim_low.buffs["fullPowerCharge"] = 15
        sim_low.end_turn()
        assert sim_low.stance == "fullPower"
        assert sim_low.p_item_trigger_counts.get(463, 0) == 0
        assert sim_low.buffs.get("fullPowerCharge", 0) == 5
        assert all(c.growth.get("g.staminaCost", 0) == 0 for c in sim_low._all_instances.values())
        c406_low = next(c for c in sim_low._all_instances.values() if c.cfg.card_id == 406)
        assert c406_low.growth.get("g.scoreTimes", 0) == 0

        # 20 pre-turn charge -> 10 remaining -> BOTH #464 AND #935 trigger!
        sim_hi = _make_sim(
            db,
            [935, 406, 480, 604, 449, 449],
            p_idol_id=147,
            stamina=30,
            total_turns=4,
            p_items=[_KNOWN_STAGE_P_ITEMS[464]],
        )
        _place_hand(sim_hi, [935])
        sim_hi.play_card(0)
        sim_hi.buffs["fullPowerCharge"] = 20
        sim_hi.end_turn()
        assert sim_hi.stance == "fullPower"
        assert sim_hi.p_item_trigger_counts.get(464, 0) == 1
        assert sim_hi.genki >= 6
        assert sim_hi.buffs.get("fullPowerCharge", 0) == 16  # 20 - 10 + 6
        buffed_cards = [c for c in sim_hi._all_instances.values() if c.growth.get("g.scoreTimes", 0) >= 1]
        assert len(buffed_cards) == 2
        for bc in buffed_cards:
            assert bc.growth.get("g.score", 0) >= 13  # +3 from #464 + 10 from #935
            assert bc.growth.get("g.staminaCost", 0) == pytest.approx(-5.0)
        # Non-stamina cards (#406/#480) preferred over stamina-= card (#604)
        assert all(bc.cfg.card_id != 604 for bc in buffed_cards)


def test_156_488_489_double_buff_cost_and_fullpower_non_overwrite():
    """#156 #488/#489 adds +1/+2 additive fullPowerCharge cost (T1: 2->3, T2+: 2->4; #779 4->5/6) and never overwrites active Full Power."""
    with GakumasDB("gakumas_library.db") as db:
        for iid, expected_buff in ((488, 0.25), (489, 0.40)):
            sim = _make_sim(
                db,
                [877, 779, 449, 449, 449],
                p_idol_id=156,
                stamina=30,
                initial_fp_charge=14,  # Enters Full Power on Turn 1 with 4 remaining!
                total_turns=5,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            # #488/#489 startOfTurn MUST NOT overwrite active Full Power
            assert sim.stance == "fullPower"
            assert sim.buffs.get("doubleBuffCostTurns", 0) == 1
            assert sim.total_fp_charge_buff() == pytest.approx(expected_buff)
            c877 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 877)
            c779 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 779)
            cost_var, eff_amt = sim._effective_cost(c877.cfg, owner=c877)
            assert cost_var == "fullPowerCharge" and eff_amt == 3, (
                f"Expected #877 cost 2+1=3 on Turn 1 under doubleBuffCostTurns, got {cost_var}={eff_amt}"
            )
            assert sim._effective_cost(c779.cfg, owner=c779) == ("fullPowerCharge", 5)
            # Play #877 paying 3 FP charge (4 -> 1) and gaining +10% fullPowerEffectBuff
            _place_hand(sim, [877])
            sim.play_card(0)
            assert sim.buffs.get("fullPowerCharge", 0) == 1
            assert sim.total_fp_effect_buff() == pytest.approx(0.10)
            # Turn 2 (non-Full Power): #488/#489 switches stance to preservation; T1 (+1) carries over + T2 (+1) -> steady-state +2!
            sim.end_turn()
            assert sim.stance == "preservation"
            assert sim.buffs.get("doubleBuffCostTurns", 0) == 2
            assert sim._effective_cost(c877.cfg, owner=c877) == ("fullPowerCharge", 4)
            assert sim._effective_cost(c779.cfg, owner=c779) == ("fullPowerCharge", 6)
            # Turn 3: T1 expires, T2 carries over + T3 (+1) -> steady-state +2!
            sim.end_turn()
            assert sim.buffs.get("doubleBuffCostTurns", 0) == 2
            assert sim._effective_cost(c877.cfg, owner=c877) == ("fullPowerCharge", 4)
            assert sim._effective_cost(c779.cfg, owner=c779) == ("fullPowerCharge", 6)


def test_162_915_replay_and_917_506_507_recycle_loop():
    """#162 #915 再演 triggers once per Full Power turn after 2 post-exhaust cards & #506/#507 recycles #917 to top of deck."""
    with GakumasDB("gakumas_library.db") as db:
        for iid, expected_hp_delta, expected_genki_delta in ((506, -1, 0), (507, 0, 2)):
            sim = _make_sim(
                db,
                [915, 917, 449, 449, 449, 449],
                p_idol_id=162,
                stamina=30,
                max_stamina=30,
                genki=10,
                initial_fp_charge=0,
                total_turns=5,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            # Turn 1: play #915 to exhaust it so 再演 is armed for Full Power turns
            _place_hand(sim, [915])
            c915 = sim.hand[0]
            sim.card_uses_remaining = 1
            sim.play_card(0)
            assert c915 in sim.exhaust_pile
            assert sim.card_uses_remaining == 1  # #915 grants +1 use

            # Arm Full Power for Turn 2
            sim.buffs["fullPowerCharge"] = 10
            sim.end_turn()
            assert sim.stance == "fullPower"

            # Put #917 and two #449 in hand; play #917 (post-exhaust card #1) then #449 (post-exhaust card #2 -> #915 再演!)
            _place_hand(sim, [917, 449, 449])
            c917 = sim.hand[0]
            hp_before_917 = sim.stamina
            genki_before_917 = sim.genki
            sim.play_card(0)  # #917 (stamina-=8, +3 uses -> exhausts -> #506/#507 moves #917 to top of draw_pile!)
            assert sim.p_item_trigger_counts.get(iid, 0) == 1
            assert sim.draw_pile[0] is c917, "#506/#507 must recycle #917 from exhaust_pile to top of draw_pile"
            assert sim.stamina == hp_before_917 - 8 + expected_hp_delta
            assert sim.genki == genki_before_917 + expected_genki_delta

            uses_before_c2 = sim.card_uses_remaining
            fp_before_c2 = sim.buffs.get("fullPowerCharge", 0)
            sim.play_card(0)  # Post-exhaust card #2 (#449, +5 FP charge) -> #915 再演 fires (+1 FP, +1 use)!
            assert sim.buffs.get("fullPowerCharge", 0) == fp_before_c2 + 5 + 1
            assert sim.card_uses_remaining == uses_before_c2 - 1 + 1


def test_remaining_fullpower_pidols_base_and_plus_p_items():
    """Verify base & + stage P-item triggers for #60, #71, #74, #77, #82, #84, #86, #91, #93, #120, #144, #157."""
    with GakumasDB("gakumas_library.db") as db:
        # #60 (#170/#171 みんなの憧れ(+)): cardUsed in fullPower -> +9/+18 score & +9 genki
        for iid, base_sc in ((170, 9), (171, 18)):
            sim = _make_sim(db, [448, 449, 449, 449], p_idol_id=60, initial_fp_charge=10, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            _place_hand(sim, [448])
            sim.play_card(0)
            assert sim.p_item_trigger_counts.get(iid, 0) == 1
            assert sim.genki == 9
            assert sim.score == base_sc * 3  # 3.0x Full Power multiplier

        # #71 (#206/#207 きみが見つけた私(+)): after #394 -> +60% scoreBuff(2T), +10/+15 FP charge, -1 HP
        for iid, fp_add in ((206, 10), (207, 15)):
            sim = _make_sim(db, [394, 480, 449, 449], p_idol_id=71, stamina=30, genki=10, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            _place_hand(sim, [394])
            sim.card_uses_remaining = 2
            sim.play_card(0)
            assert sim.p_item_trigger_counts.get(iid, 0) == 1
            assert sim.buffs.get("fullPowerCharge", 0) == 2 + fp_add
            assert sim.stamina == 29
            assert sim.total_score_buff() == pytest.approx(0.6)
            # Entering Full Power grows #480 g.scoreTimes += 1
            c480 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 480)
            sim.end_turn()
            assert sim.stance == "fullPower"
            assert c480.growth.get("g.scoreTimes") == pytest.approx(1.0)

        # #74 (#212/#213 叶える覚悟(+)): after #380 with >=1 held card
        for iid, exp_stance, exp_fp, exp_cost in ((212, "preservation", 2, -2.0), (213, "preservation2", 4, -1.0)):
            sim = _make_sim(db, [380, 406, 449, 449], p_idol_id=74, stamina=30, genki=10, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            c406 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 406)
            sim._hold_instance(c406)
            _place_hand(sim, [380])
            sim.play_card(0)
            assert sim.p_item_trigger_counts.get(iid, 0) == 1
            assert sim.stance == exp_stance
            assert sim.buffs.get("fullPowerCharge", 0) == 2 + exp_fp
            assert c406.growth.get("g.scoreTimes") == pytest.approx(1.0)
            assert c406.growth.get("g.cost") == pytest.approx(exp_cost)

        # #77 (#222/#223 れんしゅーのしるし(+)): cardHasEffect(fullPowerCharge) -> +10/+13 genki
        for iid, exp_g in ((222, 10), (223, 13)):
            sim = _make_sim(db, [448, 449, 449, 449], p_idol_id=77, stamina=30, genki=0, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            _place_hand(sim, [448])
            sim.play_card(0)
            assert sim.p_item_trigger_counts.get(iid, 0) == 1
            assert sim.genki == exp_g

        # #82 (#234/#235 まあるい春色(+)): entering fullPower requires strength_times >= 1
        sim82_skip = _make_sim(db, [510, 449, 449, 449], p_idol_id=82, initial_fp_charge=10, p_items=[_KNOWN_STAGE_P_ITEMS[234]])
        assert sim82_skip.p_item_trigger_counts.get(234, 0) == 0
        for iid, hp_loss in ((234, 2), (235, 0)):
            sim82 = _make_sim(db, [510, 428, 449, 449], p_idol_id=82, stamina=30, genki=10, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            _place_hand(sim82, [510])
            sim82.play_card(0)  # #510 sets strength (+1 strength_times) & +5 FP charge
            sim82.buffs["fullPowerCharge"] = 10
            hp_b = sim82.stamina
            sim82.end_turn()  # Enters Full Power -> #234/#235 fires!
            assert sim82.stance == "fullPower"
            assert sim82.p_item_trigger_counts.get(iid, 0) == 1
            assert sim82.stamina == hp_b - hp_loss
            c428 = next(c for c in sim82._all_instances.values() if c.cfg.card_id == 428)
            assert c428.growth.get("g.score", 0) >= 11

        # #84 (#240/#241 積み重ねた努力(+)): startOfTurn cumFP >= 5 -> +6/+8 genki (limit 2) & #522 next-turn hit
        for iid, g_gain in ((240, 6), (241, 8)):
            sim84 = _make_sim(db, [522, 449, 449, 449], p_idol_id=84, stamina=30, genki=10, total_turns=4, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            _place_hand(sim84, [522])
            sim84.card_uses_remaining = 2
            sim84.buffs["fullPowerCharge"] = 8
            sim84.cumulative_full_power_charge = 8
            sim84.play_card(0)  # #522 -> +2 FP charge (now 10, cum=10), schedules next-turn 8 + cumFP*3
            sim84.end_turn()  # Turn 2: enters Full Power, #240/#241 triggers, #522 delayed hit lands at 3.0x!
            assert sim84.stance == "fullPower"
            assert sim84.p_item_trigger_counts.get(iid, 0) == 1
            assert sim84.score == (8 + 10 * 3) * 3  # 114
            assert sim84.genki >= g_gain

        # #86 (#246/#247 運命の出逢い(+)): afterStartOfTurn in fullPower -> +10 genki, +3 FP, hand g.score+=10 (scoring cards only), -3/0 HP
        for iid, hp_loss in ((246, 3), (247, 0)):
            sim86 = _make_sim(db, [406, 406, 449, 449], p_idol_id=86, stamina=30, initial_fp_charge=10, total_turns=4, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            assert sim86.stance == "fullPower"
            assert sim86.p_item_trigger_counts.get(iid, 0) == 1
            assert sim86.genki == 10
            assert sim86.buffs.get("fullPowerCharge", 0) == 3
            assert sim86.stamina == 30 - hp_loss
            assert any(c.cfg.card_id == 406 for c in sim86.hand)
            for c in sim86.hand:
                if c.cfg.card_id == 406:
                    assert c.growth.get("g.score") == pytest.approx(10.0)
                else:
                    assert c.growth.get("g.score", 0.0) == pytest.approx(0.0)

        # #91 (#261/#262) & #93 (#265/#266) Misuzu: after 温存効果 card in fullPower -> cumFP 60% / 140% burst
        for pid_m, iid, mult, hp_loss in ((91, 261, 0.6, 0), (91, 262, 0.6, 0), (93, 265, 1.4, 1), (93, 266, 1.4, 0)):
            sim_m = _make_sim(db, [418, 449, 449, 449], p_idol_id=pid_m, stamina=30, genki=10, initial_fp_charge=10, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            sim_m.cumulative_full_power_charge = 10
            _place_hand(sim_m, [418])  # #418 カウントダウン (setStance(preservation))
            sim_m.play_card(0)
            assert sim_m.p_item_trigger_counts.get(iid, 0) == 1
            assert sim_m.stamina == 30 - hp_loss
            assert sim_m.score == int(10 * mult) * 3

        # #120 (#364/#365 交わした約束(+)) + #638 EOT <=9 score
        for iid in (364, 365):
            sim120 = _make_sim(db, [638, 449, 449, 449], p_idol_id=120, stamina=30, total_turns=4, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            sim120.buffs["fullPowerCharge"] = 10
            sim120.cumulative_full_power_charge = 10
            sim120.end_turn()  # #364/#365 holds #638, +5 genki, next-turn +50% charge buff
            assert sim120.p_item_trigger_counts.get(iid, 0) == 1
            assert sim120.total_fp_charge_buff() == pytest.approx(0.5)

        # #144 (#454/#455 あこがれチャージャー(+)): +25% / +35% fullPowerEffectBuff
        for iid, exp_eff in ((454, 0.25), (455, 0.35)):
            sim144 = _make_sim(db, [449, 449, 449, 449], p_idol_id=144, initial_fp_charge=10, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            assert sim144.p_item_trigger_counts.get(iid, 0) == 1
            assert sim144.total_fp_effect_buff() == pytest.approx(exp_eff)

        # #157 (#491/#492 小悪魔の色気(+)) + #881 growth every 2 全力効果 cards
        for iid, fp_add in ((491, 1), (492, 2)):
            sim157 = _make_sim(db, [881, 448, 449, 449, 449], p_idol_id=157, stamina=30, genki=10, initial_fp_charge=10, p_items=[_KNOWN_STAGE_P_ITEMS[iid]])
            assert sim157.p_item_trigger_counts.get(iid, 0) == 1
            assert sim157.genki == 10 + 7
            assert sim157.buffs.get("fullPowerCharge", 0) == fp_add
            _place_hand(sim157, [448, 449])
            sim157.card_uses_remaining = 3
            sim157.play_card(0)
            sim157.play_card(0)
            c881 = next(c for c in sim157._all_instances.values() if c.cfg.card_id == 881)
            assert c881.growth.get("g.score") == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# 3. AnomalyBattleRules Tactical Holds & ISMCTS Priors
# ---------------------------------------------------------------------------


def test_anomaly_battle_rules_holds_and_priors_for_fullpower_pidols():
    """Verify AnomalyBattleRules tactical holds & ISMCTS priors for #71, #74, #82, #84, #105, #109, #147, #162."""
    with GakumasDB("gakumas_library.db") as db:
        cfg_mcts = ISMCTSConfig()

        # #84: hold #522 on final turn when an immediate scorer is playable; boost #522 before Full Power
        sim84 = _make_sim(db, [522, 428, 449, 449], p_idol_id=84, stamina=30, genki=10, total_turns=1)
        _place_hand(sim84, [522, 428])
        sim84.card_uses_remaining = 1
        assert ANOMALY_RULES.should_hold_action(sim84, card_cfg=sim84.hand[0].cfg) is True

        sim84_pre = _make_sim(db, [522, 449, 449, 449], p_idol_id=84, stamina=30, genki=10, initial_fp_charge=8, total_turns=4)
        _place_hand(sim84_pre, [522, 449])
        priors_84 = np.array([0.1, 0.1], dtype=np.float64)
        ANOMALY_RULES.apply_ismcts_priors(sim84_pre, [0, 1], {0: ("card", 0), 1: ("card", 1)}, priors_84, cfg_mcts)
        assert priors_84[0] > priors_84[1]

        # #74: hold #380 when held_pile empty & #212 untriggered; boost #380 once held_pile >= 1
        sim74 = _make_sim(db, [380, 486, 406, 449], p_idol_id=74, stamina=30, genki=10, total_turns=5, p_items=[_KNOWN_STAGE_P_ITEMS[212]])
        _place_hand(sim74, [380, 486])
        assert ANOMALY_RULES.should_hold_action(sim74, card_cfg=sim74.hand[0].cfg) is True
        c406 = next(c for c in sim74._all_instances.values() if c.cfg.card_id == 406)
        sim74._hold_instance(c406)
        assert ANOMALY_RULES.should_hold_action(sim74, card_cfg=sim74.hand[0].cfg) is False
        priors_74 = np.array([0.1, 0.1], dtype=np.float64)
        ANOMALY_RULES.apply_ismcts_priors(sim74, [0, 1], {0: ("card", 0), 1: ("card", 1)}, priors_74, cfg_mcts)
        assert priors_74[0] > priors_74[1]

        # #71: hold #480 early (eff_rem > 3 & full_power_times < 2); boost #394 when #206 untriggered
        sim71 = _make_sim(db, [480, 394, 449, 449], p_idol_id=71, stamina=30, genki=10, total_turns=6, p_items=[_KNOWN_STAGE_P_ITEMS[206]])
        sim71.full_power_times = 1
        _place_hand(sim71, [480, 394])
        assert ANOMALY_RULES.should_hold_action(sim71, card_cfg=sim71.hand[0].cfg) is True
        priors_71 = np.array([0.1, 0.1], dtype=np.float64)
        ANOMALY_RULES.apply_ismcts_priors(sim71, [0, 1], {0: ("card", 0), 1: ("card", 1)}, priors_71, cfg_mcts)
        assert priors_71[1] > priors_71[0]

        # #82: boost #510 / 強気 card when strength_times == 0
        sim82 = _make_sim(db, [510, 449, 449, 449], p_idol_id=82, stamina=30, genki=10, total_turns=5, p_items=[_KNOWN_STAGE_P_ITEMS[234]])
        _place_hand(sim82, [510, 449])
        priors_82 = np.array([0.1, 0.1], dtype=np.float64)
        ANOMALY_RULES.apply_ismcts_priors(sim82, [0, 1], {0: ("card", 0), 1: ("card", 1)}, priors_82, cfg_mcts)
        assert priors_82[0] > priors_82[1]

        # #105: boost #582 early; boost +1使用数 card in 全力 while turn_cards_used < 3
        sim105 = _make_sim(db, [582, 449, 449, 449], p_idol_id=105, stamina=30, genki=10, total_turns=5, p_items=[_KNOWN_STAGE_P_ITEMS[315]])
        _place_hand(sim105, [582, 449])
        priors_105 = np.array([0.1, 0.1], dtype=np.float64)
        ANOMALY_RULES.apply_ismcts_priors(sim105, [0, 1], {0: ("card", 0), 1: ("card", 1)}, priors_105, cfg_mcts)
        assert priors_105[0] > priors_105[1]

        sim105_fp = _make_sim(db, [440, 449, 449, 449], p_idol_id=105, stamina=30, initial_fp_charge=13, total_turns=5, p_items=[_KNOWN_STAGE_P_ITEMS[315]])
        _place_hand(sim105_fp, [440, 449])  # #440 アイドルになります (+1使用数)
        priors_105_fp = np.array([0.1, 0.1], dtype=np.float64)
        ANOMALY_RULES.apply_ismcts_priors(sim105_fp, [0, 1], {0: ("card", 0), 1: ("card", 1)}, priors_105_fp, cfg_mcts)
        assert priors_105_fp[0] > priors_105_fp[1]

        # #109: boost #604 in 全力
        sim109 = _make_sim(db, [604, 449, 449, 449], p_idol_id=109, stamina=30, initial_fp_charge=10, total_turns=5, p_items=[_KNOWN_STAGE_P_ITEMS[329]])
        _place_hand(sim109, [604, 449])
        priors_109 = np.array([0.1, 0.1], dtype=np.float64)
        ANOMALY_RULES.apply_ismcts_priors(sim109, [0, 1], {0: ("card", 0), 1: ("card", 1)}, priors_109, cfg_mcts)
        assert priors_109[0] > priors_109[1]

        # #147: boost #847 & #935
        sim147 = _make_sim(db, [847, 935, 449, 449], p_idol_id=147, stamina=30, total_turns=5, p_items=[_KNOWN_STAGE_P_ITEMS[463]])
        _place_hand(sim147, [847, 935, 449])
        priors_147 = np.array([0.1, 0.1, 0.1], dtype=np.float64)
        ANOMALY_RULES.apply_ismcts_priors(sim147, [0, 1, 2], {0: ("card", 0), 1: ("card", 1), 2: ("card", 2)}, priors_147, cfg_mcts)
        assert priors_147[0] > priors_147[2]
        assert priors_147[1] > priors_147[2]

        # #162: boost #915 & boost #917 when held_pile >= 1
        sim162 = _make_sim(db, [915, 917, 406, 449], p_idol_id=162, stamina=30, total_turns=5, p_items=[_KNOWN_STAGE_P_ITEMS[506]])
        c406_162 = next(c for c in sim162._all_instances.values() if c.cfg.card_id == 406)
        sim162._hold_instance(c406_162)
        _place_hand(sim162, [915, 917, 449])
        priors_162 = np.array([0.1, 0.1, 0.1], dtype=np.float64)
        ANOMALY_RULES.apply_ismcts_priors(sim162, [0, 1, 2], {0: ("card", 0), 1: ("card", 1), 2: ("card", 2)}, priors_162, cfg_mcts)
        assert priors_162[0] > priors_162[2]
        assert priors_162[1] > priors_162[2]


# ---------------------------------------------------------------------------
# 4. LocalHybridDecisionAgent: Drafting/Protection, #37 Guard, #829/#935 Modals
# ---------------------------------------------------------------------------


def test_agent_71_394_and_74_380_drafting_and_deletion_immunity():
    """#71/#394 and #74/#380 get high drafting priority and strict deletion immunity."""
    with GakumasDB("gakumas_library.db") as db:
        for pid, req_cid, req_name in ((71, 394, "嬉しい誤算"), (74, 380, "ジャストアピール")):
            tracker = GameStateTracker(plan="anomaly")
            tracker.p_idol_id = pid
            tracker.produce_deck = [1, 3, 13]  # Required card not owned yet
            agent = LocalHybridDecisionAgent(
                db=db,
                planner_cfg=LiveBattlePlannerConfig(),
            )
            agent.tracker = tracker
            guide = get_p_idol_guide(pid)
            draft_score = agent._score_skill_card(
                card_id=req_cid,
                title=req_name,
                desc="",
                target_effect="fullPower",
                guide=guide,
                plan="anomaly",
                for_removal=False,
                p_idol_id=pid,
            )
            other_score = agent._score_skill_card(
                card_id=418,
                title="カウントダウン",
                desc="",
                target_effect="fullPower",
                guide=guide,
                plan="anomaly",
                for_removal=False,
                p_idol_id=pid,
            )
            assert draft_score > other_score + 2_000, f"PID #{pid} must strongly prioritize drafting #{req_cid}"

            # Once 1 copy is owned, for_removal MUST be strictly protected (<= -15_000)
            tracker.produce_deck = [1, 3, req_cid]
            rem_score = agent._score_skill_card(
                card_id=req_cid,
                title=req_name,
                desc="",
                target_effect="fullPower",
                guide=guide,
                plan="anomaly",
                for_removal=True,
                p_idol_id=pid,
            )
            assert rem_score <= -15_000, f"PID #{pid} single copy #{req_cid} must have deletion immunity, got {rem_score}"


def test_agent_forbids_limit_remove_customization_on_604_915_917():
    """#37 レッスン中1回の制限削除 is strictly blocked on #604, #915, #917."""
    with GakumasDB("gakumas_library.db") as db:
        bb = BoundingBox(xmin=100, ymin=100, xmax=300, ymax=200)
        for pid, cid, cname in (
            (109, 604, "でこれーとまじっく"),
            (162, 915, "なにかを続ける尊さ"),
            (162, 917, "わずかずつの歩み"),
        ):
            tracker = GameStateTracker(plan="anomaly")
            tracker.p_idol_id = pid
            agent = LocalHybridDecisionAgent(
                db=db,
                planner_cfg=LiveBattlePlannerConfig(),
            )
            agent.tracker = tracker
            obs = ScreenObservation(
                scene_type="card_reward",
                plan="anomaly",
                week=5,
                raw_text=f"カスタマイズ {cname} レッスン中1回の制限削除 パラメータ値増加+10",
            )
            acts = [
                LegalAction(
                    choice_id=0,
                    action_type="pick_option",
                    description="レッスン中1回の制限削除",
                    bbox=bb,
                    payload={
                        "name": "レッスン中1回の制限削除",
                        "title": "レッスン中1回の制限削除",
                        "is_customize_tile": True,
                        "customize_tile_key": "レッスン中1回の制限削除",
                        "card_id": cid,
                        "cost": 50,
                    },
                ),
                LegalAction(
                    choice_id=1,
                    action_type="pick_option",
                    description="パラメータ値増加+10",
                    bbox=bb,
                    payload={
                        "name": "パラメータ値増加+10",
                        "title": "パラメータ値増加+10",
                        "is_customize_tile": True,
                        "customize_tile_key": "パラメータ値増加+10",
                        "card_id": cid,
                        "cost": 50,
                    },
                ),
                LegalAction(
                    choice_id=2,
                    action_type="pick_option",
                    description="一覧に戻る",
                    bbox=bb,
                    payload={"name": "一覧に戻る"},
                ),
            ]
            dec = agent.decide("", acts, obs=obs, p_idol_id=pid)
            assert dec.choice_id == 1, f"Expected safe customize tile over 制限削除 for #{cid}, got {dec}"

            # If ONLY 制限削除 tile exists, agent must exit (一覧に戻る) rather than attach 制限削除!
            acts_only_bad = [acts[0], acts[2]]
            dec_exit = agent.decide("", acts_only_bad, obs=obs, p_idol_id=pid)
            assert dec_exit.choice_id == 2, f"Expected exit when only 制限削除 available for #{cid}, got {dec_exit}"


def test_agent_829_use_selected_and_935_buff_selected_modal_loops():
    """Verify #829 use_selected (1-card, anti-self-kill) & #935 buff_selected (2-card multi-select) modal loops."""
    with GakumasDB("gakumas_library.db") as db:
        bb = BoundingBox(xmin=100, ymin=100, xmax=260, ymax=260)
        tracker = GameStateTracker(plan="anomaly")
        tracker.p_idol_id = 123
        tracker.in_battle = True
        agent = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(),
        )
        agent.tracker = tracker

        # 1) #829 use_selected mid-battle (turns_remaining=4): must pick #406 over #787 and #23
        obs_mid = ScreenObservation(
            scene_type="card_reward",
            plan="anomaly",
            week=8,
            turns_remaining=4,
            stamina=25,
            max_stamina=30,
            genki=5,
            stance="fullPower",
            raw_text="使用するスキルカードを選択 使用する",
        )
        direct_acts = [
            LegalAction(
                choice_id=0, action_type="pick_option", description="眠気", bbox=bb,
                payload={"name": "眠気", "title": "眠気", "card_id": 23, "move_target": "use_selected"},
            ),
            LegalAction(
                choice_id=1, action_type="pick_option", description="グランドフィナーレ", bbox=bb,
                payload={"name": "グランドフィナーレ", "title": "グランドフィナーレ", "card_id": 787, "move_target": "use_selected"},
            ),
            LegalAction(
                choice_id=2, action_type="pick_option", description="汗と成長", bbox=bb,
                payload={"name": "汗と成長", "title": "汗と成長", "card_id": 406, "move_target": "use_selected"},
            ),
        ]
        dec_mid = agent.decide("", direct_acts, obs=obs_mid, p_idol_id=123)
        assert dec_mid.choice_id == 2, f"Mid-battle #829 must choose safe #406 over #787/#23, got {dec_mid}"

        # Final turn (turns_remaining=1): #829 picks #787!
        obs_fin = obs_mid.model_copy(update={"turns_remaining": 1})
        dec_fin = agent.decide("", direct_acts, obs=obs_fin, p_idol_id=123)
        assert dec_fin.choice_id == 1, f"Final-turn #829 should choose #787, got {dec_fin}"

        # 2) #935 buff_selected 2-card multi-select loop: prefers #406 & #480 over stamina-= #604 and trouble #23
        tracker.p_idol_id = 147
        obs_935 = ScreenObservation(
            scene_type="card_reward",
            plan="anomaly",
            week=8,
            turns_remaining=3,
            stamina=25,
            max_stamina=30,
            stance="fullPower",
            raw_text="スキルカードを選択 2枚まで 0/2 再タップで選択 選択する",
        )
        slot_cards = {
            0: (23, "眠気"),
            1: (604, "でこれーとまじっく"),
            2: (406, "汗と成長"),
            3: (480, "アイドルにしてくれた"),
        }
        committed: List[int] = []
        focused: Optional[int] = None
        last_pv: Optional[int] = None
        confirmed = False
        for _ in range(25):
            pv_cid, pv_name = slot_cards[last_pv] if last_pv is not None else (None, "")
            shared = {
                "move_target": "buff_selected",
                "move_source": "all_non_removed",
                "max_select_count": 2,
                "selected_count": len(committed),
                "committed_slots": list(committed),
                "focused_slot": focused,
                "preview_card_id": pv_cid,
                "preview_card_name": pv_name,
                "preview_effect": "",
            }
            acts_935: List[LegalAction] = []
            if committed:
                acts_935.append(
                    LegalAction(
                        choice_id=0, action_type="pick_option", description=f"選択する: {pv_name}", bbox=bb,
                        payload={"name": "選択する", "title": pv_name, "card_id": pv_cid, **shared},
                    )
                )
            for s_idx in range(4):
                acts_935.append(
                    LegalAction(
                        choice_id=s_idx + 1, action_type="pick_option", description=f"slot {s_idx}", bbox=bb,
                        payload={"name": f"预览第{s_idx + 1}张待选卡", "slot_idx": s_idx, "is_selected": s_idx in committed, **shared},
                    )
                )
            dec = agent._decide_card_reward(acts_935, obs_935, p_idol_id=147)
            if dec.choice_id == 0:
                confirmed = True
                break
            ts = dec.choice_id - 1
            if ts in committed:
                committed.remove(ts)
                focused = None
            elif focused == ts:
                assert len(committed) < 2
                committed.append(ts)
                focused = None
                last_pv = ts
            else:
                focused = ts
                last_pv = ts

        assert confirmed, "Expected #935 2-card buff_selected modal loop to confirm"
        assert set(committed) == {2, 3}, f"Expected non-stamina finishers #406 (slot 2) & #480 (slot 3), got {committed}"

        # 3) LiveBattlePlanner.notify_cards_moved must be a safe no-op for use_selected / buff_selected
        planner = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig())
        sim_sync = _make_sim(db, [406, 480, 449, 449], p_idol_id=147)
        planner._sim = sim_sync
        planner._battle_initial_turns = 5
        assert len(sim_sync.held_pile) == 0
        planner.notify_cards_moved([406], destination="use_selected")
        planner.notify_cards_moved([406, 480], destination="buff_selected")
        assert len(sim_sync.held_pile) == 0, "use_selected / buff_selected must never pollute sim.held_pile"


# ---------------------------------------------------------------------------
# 5. LiveScreenRecognizer Synthetic-Frame Recognition of #829 & #935 Modals
# ---------------------------------------------------------------------------


def _make_synthetic_modal_frame(w: int = 720, h: int = 1280) -> np.ndarray:
    """Create a bright card-modal canvas with an active orange confirm pill at bottom."""
    frame = np.full((h, w, 3), 245, dtype=np.uint8)
    # Orange confirm button region around y=[0.84*h, 0.90*h], x=[0.35*w, 0.65*w] (RGB: R>230, G~110, B~20)
    frame[int(h * 0.84):int(h * 0.90), int(w * 0.35):int(w * 0.65)] = (245, 115, 25)
    return frame


def test_recognizer_synthetic_frames_for_829_use_selected_and_935_buff_selected():
    """Verify synthetic-frame recognition of #829 use_selected, #935 buff_selected, and non-regression on popups/rewards."""
    w, h = 720, 1280
    frame = _make_synthetic_modal_frame(w, h)
    with GakumasDB("gakumas_library.db") as db:
        rec = LiveScreenRecognizer(db=db)

        meta = {
            "week": 8,
            "total_weeks": 12,
            "week_label": "最終試験",
            "stamina": 25,
            "max_stamina": 30,
            "p_points": 100,
            "stats": {"vocal": 1500, "dance": 1500, "visual": 1500},
        }
        # 1) #829 in-battle use_selected modal (both _parse_card_reward_screen and full recognize() routing)
        rec._in_battle_scene = True
        lines_829 = [
            {"text": "使用する", "bbox": [40, 60, 180, 95], "conf": 0.99},
            {"text": "使用するスキルカードを選択", "bbox": [160, 140, 560, 180], "conf": 0.99},
            {"text": "汗と成長", "bbox": [240, 260, 420, 300], "conf": 0.98},
            {"text": "全力の場合、使用可 パラメータ+37", "bbox": [240, 310, 600, 345], "conf": 0.96},
            {"text": "使用する", "bbox": [290, 1100, 430, 1140], "conf": 0.99},
        ]
        obs_829 = rec._parse_card_reward_screen(frame, lines_829, "anomaly", meta)
        assert obs_829.scene_type == "card_reward"
        assert rec._in_battle_scene is True
        claim_829 = next((o for o in obs_829.options if o.get("name") == "使用する"), None)
        assert claim_829 is not None, f"Expected 使用する confirm option, got {obs_829.options}"
        assert claim_829.get("move_target") == "use_selected"
        assert claim_829.get("max_select_count") == 1

        def _stub_ocr(stub_lines: List[Dict[str, object]]) -> None:
            rec.ocr = SimpleNamespace(
                recognize_array=lambda img: {"lines": stub_lines if img.shape[:2] == (h, w) else []}
            )
            rec.en_ocr = SimpleNamespace(recognize_array=lambda _img: {"text": ""})

        # Verify full recognize() preserves _in_battle_scene & routes #829 to card_reward
        rec._in_battle_scene = True
        _stub_ocr(lines_829)
        obs_829_full = rec.recognize(frame, plan="anomaly")
        assert obs_829_full.scene_type == "card_reward"
        assert rec._in_battle_scene is True
        assert any(o.get("move_target") == "use_selected" for o in obs_829_full.options)

        # 2) #935 in-battle 2-card buff_selected modal (2-button footer: right-side orange confirm pill at y=0.90..0.952)
        frame_935 = np.full((h, w, 3), 245, dtype=np.uint8)
        frame_935[int(h * 0.900):int(h * 0.952), int(w * 0.52):int(w * 0.87)] = (254, 141, 69)
        rec._in_battle_scene = True
        lines_935 = [
            {"text": "スキルカード選択", "bbox": [40, 60, 230, 95], "conf": 0.99},
            {"text": "スキルカードを2枚まで選択", "bbox": [160, 140, 560, 180], "conf": 0.99},
            {"text": "再タップで選択", "bbox": [260, 190, 460, 220], "conf": 0.98},
            {"text": "汗と成長", "bbox": [240, 260, 420, 300], "conf": 0.98},
            {"text": "1/2", "bbox": [520, 1040, 590, 1070], "conf": 0.98},
            {"text": "選択する", "bbox": [440, 1170, 580, 1205], "conf": 0.99},
        ]
        obs_935 = rec._parse_card_reward_screen(frame_935, lines_935, "anomaly", meta)
        assert obs_935.scene_type == "card_reward"
        assert rec._in_battle_scene is True
        claim_935 = next((o for o in obs_935.options if o.get("name") in ("選択する", "決定")), None)
        assert claim_935 is not None, f"Expected 選択する/決定 confirm option, got {obs_935.options}"
        assert claim_935.get("move_target") == "buff_selected"
        assert claim_935.get("max_select_count") == 2

        # Verify full recognize() preserves _in_battle_scene & routes #935 to card_reward
        rec._in_battle_scene = True
        _stub_ocr(lines_935)
        obs_935_full = rec.recognize(frame_935, plan="anomaly")
        assert obs_935_full.scene_type == "card_reward"
        assert rec._in_battle_scene is True
        assert any(o.get("move_target") == "buff_selected" and o.get("max_select_count") == 2 for o in obs_935_full.options)

        # 3) Non-regression: produce card reward ('受け取る') must NOT be misclassified as battle modal
        rec._in_battle_scene = False
        lines_reward = [
            {"text": "スキルカード獲得", "bbox": [180, 70, 520, 110], "conf": 0.99},
            {"text": "汗と成長", "bbox": [240, 260, 420, 300], "conf": 0.98},
            {"text": "受け取る", "bbox": [290, 1100, 430, 1140], "conf": 0.99},
        ]
        obs_rew = rec._parse_card_reward_screen(frame, lines_reward, "anomaly", meta)
        assert obs_rew.scene_type == "card_reward"
        assert rec._in_battle_scene is False
        assert all(o.get("move_target") not in ("use_selected", "buff_selected") for o in obs_rew.options)

        # 4) Non-regression: in-battle drink detail popup ('Pドリンク詳細' + '使う') must route to popup via recognize()
        rec._in_battle_scene = True
        dark_frame = np.full((h, w, 3), 30, dtype=np.uint8)
        lines_drink = [
            {"text": "Pドリンク詳細", "bbox": [220, 360, 500, 400], "conf": 0.99},
            {"text": "厳選初星チャイ", "bbox": [220, 430, 500, 470], "conf": 0.98},
            {"text": "使う", "bbox": [380, 820, 500, 860], "conf": 0.99},
            {"text": "キャンセル", "bbox": [180, 820, 320, 860], "conf": 0.99},
        ]
        _stub_ocr(lines_drink)
        obs_dr = rec.recognize(dark_frame, plan="anomaly")
        assert obs_dr.scene_type == "popup", f"In-battle drink popup must remain scene_type='popup', got {obs_dr.scene_type}"

    assert not Path("demo/state").exists()


# ---------------------------------------------------------------------------
# 6. Comprehensive Regression Suite for All 9 User-Confirmed Real-Game Rulings
# ---------------------------------------------------------------------------


def test_ruling_1_additive_fullpower_effect_buff_455_plus_877():
    """Ruling #1: #144 #455 (+35%) + #156 #877 (+10%) stack additively on 3.0x -> 3.0 + 0.35 + 0.10 = 3.45x."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_sim(
            db,
            [877, 406, 449, 449],
            p_idol_id=144,
            stamina=30,
            genki=10,
            initial_fp_charge=12,  # Enters Full Power with 2 remaining
            total_turns=4,
            p_items=[_KNOWN_STAGE_P_ITEMS[455]],
        )
        assert sim.stance == "fullPower"
        assert sim.total_fp_effect_buff() == pytest.approx(0.35)
        assert sim._compute_final_score_gain(100.0) == 335

        _place_hand(sim, [877, 406])
        sim.card_uses_remaining = 3
        sim.play_card(0)  # #877 adds +10% fullPowerEffectBuff (1T)
        assert sim.total_fp_effect_buff() == pytest.approx(0.45)
        assert sim._compute_final_score_gain(100.0) == 345

        # Play #406 (score+=37): ceil(37 * 3.45) = ceil(127.65) = 128
        sc_before = sim.score
        sim.play_card(0)
        assert sim.score - sc_before == 128


def test_ruling_2_strict_red_heart_vs_green_heart_cost_independence_and_576():
    """Ruling #2: Strict independence of green-heart (g.cost) vs red-heart (g.staminaCost) + #576/#577 raises both."""
    with GakumasDB("gakumas_library.db") as db:
        # 1) #735 (g.cost-=8 on active & effect(fullPowerCharge)):
        #    raises green-heart #787 (0->8) and #406 (1->9),
        #    does NOT raise red-heart #604 (stamina-=1 stays 1) or #550 (fullPowerCharge-=2 stays 2).
        sim735 = _make_sim(
            db,
            [735, 787, 406, 604, 550, 449],
            p_idol_id=123,
            stamina=40,
            max_stamina=40,
            genki=20,
        )
        _place_hand(sim735, [735])
        sim735.play_card(0)
        sim735.stance = "none"  # Clear preservation 0.5x to inspect raw effective cost
        c787 = next(c for c in sim735._all_instances.values() if c.cfg.card_id == 787)
        c406 = next(c for c in sim735._all_instances.values() if c.cfg.card_id == 406)
        c604 = next(c for c in sim735._all_instances.values() if c.cfg.card_id == 604)
        c550 = next(c for c in sim735._all_instances.values() if c.cfg.card_id == 550)
        for c in (c787, c406, c604, c550):
            assert c.growth.get("g.score") == pytest.approx(40.0)
            assert c.growth.get("g.cost") == pytest.approx(-8.0)
        assert sim735._effective_cost(c787.cfg, owner=c787) == ("cost", 8)
        assert sim735._effective_cost(c406.cfg, owner=c406) == ("cost", 9)
        assert sim735._effective_cost(c604.cfg, owner=c604) == ("stamina", 1)
        assert sim735._effective_cost(c550.cfg, owner=c550) == ("fullPowerCharge", 2)

        # 2) #935 (g.staminaCost-=5): raises red-heart #604 (1->6), does NOT raise green-heart #787 (0) / #428 (6) / #429 (5).
        sim935 = _make_sim(
            db,
            [935, 604, 787, 428, 429, 449],
            p_idol_id=147,
            stamina=40,
            max_stamina=40,
            total_turns=4,
        )
        for cid, exp in ((604, ("stamina", 6)), (787, ("cost", 0)), (428, ("cost", 6)), (429, ("cost", 5))):
            inst = next(c for c in sim935._all_instances.values() if c.cfg.card_id == cid)
            inst.growth["g.staminaCost"] = -5.0
            assert sim935._effective_cost(inst.cfg, owner=inst) == exp

        # Also test actual #935 end-to-end trigger selecting #604 + #787 (only 2 non-removed active/targets besides #449)
        sim935_live = _make_sim(
            db,
            [935, 604, 787],
            p_idol_id=147,
            stamina=40,
            max_stamina=40,
            total_turns=4,
        )
        _place_hand(sim935_live, [935])
        sim935_live.play_card(0)  # #935 exhausts, leaving only #604 and #787 non-removed
        sim935_live.buffs["fullPowerCharge"] = 20
        sim935_live.end_turn()
        c604_l = next(c for c in sim935_live._all_instances.values() if c.cfg.card_id == 604)
        c787_l = next(c for c in sim935_live._all_instances.values() if c.cfg.card_id == 787)
        assert c604_l.growth.get("g.staminaCost") == pytest.approx(-5.0)
        assert c787_l.growth.get("g.staminaCost") == pytest.approx(-5.0)
        assert sim935_live._effective_cost(c604_l.cfg, owner=c604_l) == ("stamina", 6)
        assert sim935_live._effective_cost(c787_l.cfg, owner=c787_l) == ("cost", 0)

        # 3) #576/#577 raises BOTH green-heart mental (#449: 3->4) AND red-heart mental (#917: stamina 8->9) by +1.
        for cid_576 in (576, 577):
            sim576 = _make_sim(
                db,
                [cid_576, 917, 449, 449],
                stamina=40,
                max_stamina=40,
                genki=20,
            )
            sim576._set_stance("strength")
            _place_hand(sim576, [cid_576])
            sim576.play_card(0)
            sim576.stance = "none"
            c449 = next(c for c in sim576._all_instances.values() if c.cfg.card_id == 449)
            c917 = next(c for c in sim576._all_instances.values() if c.cfg.card_id == 917)
            assert c449.growth.get("g.cost") == pytest.approx(-1.0)
            assert c449.growth.get("g.staminaCost") == pytest.approx(-1.0)
            assert c917.growth.get("g.cost") == pytest.approx(-1.0)
            assert c917.growth.get("g.staminaCost") == pytest.approx(-1.0)
            assert sim576._effective_cost(c449.cfg, owner=c449) == ("cost", 4)
            assert sim576._effective_cost(c917.cfg, owner=c917) == ("stamina", 9)


def test_ruling_3_147_463_464_and_935_exact_boundary_19_vs_20():
    """Ruling #3: #147 #463/#464 & #935 do NOT fire at 19 pre-turn 全力値 (9 rem) and DO fire at 20 (10 rem)."""
    with GakumasDB("gakumas_library.db") as db:
        for iid in (463, 464):
            # 19 pre-turn -> 9 remaining after paying 10 -> MUST NOT fire!
            sim19 = _make_sim(
                db,
                [935, 406, 480, 449, 449],
                p_idol_id=147,
                stamina=30,
                total_turns=4,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            _place_hand(sim19, [935])
            sim19.play_card(0)
            sim19.buffs["fullPowerCharge"] = 19
            sim19.end_turn()
            assert sim19.stance == "fullPower"
            assert sim19.buffs.get("fullPowerCharge", 0) == 9
            assert sim19.p_item_trigger_counts.get(iid, 0) == 0
            c406_19 = next(c for c in sim19._all_instances.values() if c.cfg.card_id == 406)
            assert c406_19.growth.get("g.scoreTimes", 0) == 0
            assert all(c.growth.get("g.staminaCost", 0) == 0 for c in sim19._all_instances.values())

            # 20 pre-turn -> 10 remaining after paying 10 -> BOTH #463/#464 AND #935 MUST fire!
            sim20 = _make_sim(
                db,
                [935, 406, 480, 449, 449],
                p_idol_id=147,
                stamina=30,
                total_turns=4,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            _place_hand(sim20, [935])
            sim20.play_card(0)
            sim20.buffs["fullPowerCharge"] = 20
            sim20.end_turn()
            assert sim20.stance == "fullPower"
            assert sim20.p_item_trigger_counts.get(iid, 0) == 1
            buffed_935 = [c for c in sim20._all_instances.values() if c.growth.get("g.scoreTimes", 0) >= 1]
            assert len(buffed_935) == 2


def test_ruling_4_fullpower_and_preservation_effect_names_and_synergies():
    """Ruling #4: _effect_names includes fullPowerCharge on #406/#466/#550/#787/#838/#877, excludes #410/#440/#480/#590/#749/#911; preservation includes #540/#544."""
    fp_included = (406, 466, 550, 787, 838, 877)
    fp_excluded = (410, 440, 480, 590, 749, 911)
    with GakumasDB("gakumas_library.db") as db:
        for cid in fp_included:
            cfg = _make_card_config(db, cid)
            assert "fullPowerCharge" in cfg._effect_names, f"Expected fullPowerCharge in #{cid} {cfg.name}"
        for cid in fp_excluded:
            cfg = _make_card_config(db, cid)
            assert "fullPowerCharge" not in cfg._effect_names, f"#{cid} {cfg.name} must NOT have fullPowerCharge"
        for cid in (540, 544):
            cfg = _make_card_config(db, cid)
            assert "preservation" in cfg._effect_names, f"Expected preservation in #{cid} {cfg.name}"

        # 1) Verify via #735 (`target:active & effect(fullPowerCharge) { g.score+=40; g.cost-=8 }`)
        sim735 = _make_sim(
            db,
            [735, *fp_included, *fp_excluded],
            p_idol_id=123,
            stamina=40,
            max_stamina=40,
            genki=20,
        )
        _place_hand(sim735, [735])
        sim735.play_card(0)
        for cid in fp_included:
            inst = next(c for c in sim735._all_instances.values() if c.cfg.card_id == cid)
            assert inst.growth.get("g.score") == pytest.approx(40.0), f"#735 must buff #{cid}"
        for cid in fp_excluded:
            inst = next(c for c in sim735._all_instances.values() if c.cfg.card_id == cid)
            assert inst.growth.get("g.score", 0.0) == pytest.approx(0.0), f"#735 must NOT buff #{cid}"

        # 2) Verify via #234 (`entering fullPower -> target:active & effect(fullPowerCharge) { g.score+=11 }`)
        sim234 = _make_sim(
            db,
            [510, *fp_included, *fp_excluded],
            p_idol_id=82,
            stamina=40,
            max_stamina=40,
            genki=20,
            p_items=[_KNOWN_STAGE_P_ITEMS[234]],
        )
        _place_hand(sim234, [510])
        sim234.play_card(0)  # sets strength_times=1
        sim234.buffs["fullPowerCharge"] = 10
        sim234.end_turn()
        assert sim234.p_item_trigger_counts.get(234, 0) == 1
        for cid in fp_included:
            inst = next(c for c in sim234._all_instances.values() if c.cfg.card_id == cid)
            assert inst.growth.get("g.score", 0.0) >= 11.0, f"#234 must buff #{cid}"
        for cid in fp_excluded:
            inst = next(c for c in sim234._all_instances.values() if c.cfg.card_id == cid)
            assert inst.growth.get("g.score", 0.0) == pytest.approx(0.0), f"#234 must NOT buff #{cid}"

        # 3) Verify via #544 (`target:effect(fullPowerCharge) { g.score+=4 }`)
        sim544 = _make_sim(
            db,
            [544, *fp_included, *fp_excluded],
            p_idol_id=93,
            stamina=40,
            max_stamina=40,
            genki=20,
        )
        _place_hand(sim544, [544])
        sim544.play_card(0)
        for cid in fp_included:
            inst = next(c for c in sim544._all_instances.values() if c.cfg.card_id == cid)
            assert inst.growth.get("g.score") == pytest.approx(4.0), f"#544 must buff #{cid}"
        for cid in fp_excluded:
            inst = next(c for c in sim544._all_instances.values() if c.cfg.card_id == cid)
            assert inst.growth.get("g.score", 0.0) == pytest.approx(0.0), f"#544 must NOT buff #{cid}"

        # 4) Verify via #881 (`at:cardUsed if:cardHasEffect(fullPowerCharge) -> every 2 triggers g.score+=8`)
        sim881 = _make_sim(
            db,
            [881, 406, 466, 410, 480],
            p_idol_id=157,
            stamina=40,
            max_stamina=40,
            genki=20,
            initial_fp_charge=10,
        )
        _place_hand(sim881, [410, 480, 406, 466])
        sim881.card_uses_remaining = 5
        c881 = next(c for c in sim881._all_instances.values() if c.cfg.card_id == 881)
        sim881.play_card(0)  # #410 (excluded)
        sim881.play_card(0)  # #480 (excluded)
        assert c881.growth.get("g.score", 0.0) == pytest.approx(0.0)
        sim881.play_card(0)  # #406 (included #1)
        sim881.play_card(0)  # #466 (included #2 -> triggers #881 +8!)
        assert c881.growth.get("g.score") == pytest.approx(8.0)

        # 5) Verify LocalHybridDecisionAgent._score_skill_card #123 bonus parity
        agent = LocalHybridDecisionAgent(db=db)
        g123 = get_p_idol_guide(123)
        for cid in fp_included:
            row = db.get_card_by_id(cid)
            s_123 = agent._score_skill_card(
                card_id=cid, title=row["name"], desc="", target_effect="fullPower", guide=g123, plan="anomaly", p_idol_id=123
            )
            s_109 = agent._score_skill_card(
                card_id=cid, title=row["name"], desc="", target_effect="fullPower", guide=g123, plan="anomaly", p_idol_id=109
            )
            assert s_123 - s_109 == 500, f"Expected +500 #123 全力効果 bonus on #{cid}, got {s_123 - s_109}"
        for cid in fp_excluded:
            row = db.get_card_by_id(cid)
            s_123 = agent._score_skill_card(
                card_id=cid, title=row["name"], desc="", target_effect="fullPower", guide=g123, plan="anomaly", p_idol_id=123
            )
            s_109 = agent._score_skill_card(
                card_id=cid, title=row["name"], desc="", target_effect="fullPower", guide=g123, plan="anomaly", p_idol_id=109
            )
            assert s_123 - s_109 == 0, f"Expected 0 #123 全力効果 bonus on excluded #{cid}, got {s_123 - s_109}"


def test_ruling_5_105_582_with_394_only_triggers_from_preservation():
    """Ruling #5: #105 #582 does NOT trigger +1 when #394 is played from none/strength, and DOES trigger +1 from preservation."""
    with GakumasDB("gakumas_library.db") as db:
        for start_stance, initial_fp, expected_delta in (
            ("none", 0, 2),
            ("none", 1, 2),          # Even when #394 later switches stance -> preservation, fp+=2 ran while none!
            ("strength", 0, 2),
            ("strength", 1, 2),      # fp+=2 ran while strength, before setStance(preservation)!
            ("preservation", 0, 3),  # +2 from #394 + 1 from #582
            ("preservation", 1, 3),
        ):
            sim = _make_sim(
                db,
                [582, 394, 449, 449],
                p_idol_id=105,
                stamina=40,
                max_stamina=40,
                genki=20,
            )
            _place_hand(sim, [582, 394])
            sim.card_uses_remaining = 3
            sim.play_card(0)  # Activates #582 passive
            sim.stance = start_stance
            sim.buffs["fullPowerCharge"] = initial_fp
            sim.play_card(0)  # Plays #394 嬉しい誤算
            actual_delta = sim.buffs.get("fullPowerCharge", 0) - initial_fp
            assert actual_delta == expected_delta, (
                f"From {start_stance} (fp={initial_fp}), expected delta {expected_delta}, got {actual_delta}"
            )


def test_ruling_6_65_184_185_next_turn_fp_and_hand_hold_plus_120_364_365():
    """Ruling #6: #65 #184/#185 enters 全力 on NEXT turn & pulls #466 from hand into held_pile; #120 #364/#365 pulls #638 from hand at EOT."""
    with GakumasDB("gakumas_library.db") as db:
        # 1) #65 #184 (+5) & #185 (+8): reaching >=10 at Turn 2 startOfTurn enters 全力 on NEXT turn (Turn 3),
        #    and holdCard(466) pulls #466 into held_pile even when #466 is in hand.
        for iid, start_fp in ((184, 5), (185, 2)):
            sim65 = _make_sim(
                db,
                [466, 449, 449, 449, 449],
                p_idol_id=65,
                total_turns=5,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            sim65.buffs["fullPowerCharge"] = start_fp
            sim65.cumulative_full_power_charge = 5
            sim65.end_turn()  # Turn 2 startOfTurn fires #184/#185 -> charge hits 10, stays non-FP on Turn 2!
            assert sim65.turn == 2
            assert sim65.stance != "fullPower", f"#{iid} must enter 全力 on NEXT turn (Turn 3), not Turn 2"
            assert sim65.buffs.get("fullPowerCharge", 0) == 10
            c466 = next(c for c in sim65._all_instances.values() if c.cfg.card_id == 466)
            assert c466 in sim65.held_pile
            # Turn 3 enters Full Power and pulls held #466 into hand!
            sim65.end_turn()
            assert sim65.turn == 3
            assert sim65.stance == "fullPower"
            assert c466 in sim65.hand

            # Directly confirm #184/#185 holdCard(466) pulls #466 out of `hand` into `held_pile`
            sim65_h = _make_sim(
                db,
                [466, 449, 449, 449],
                p_idol_id=65,
                total_turns=4,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            _place_hand(sim65_h, [466])
            c466_h = sim65_h.hand[0]
            sim65_h.cumulative_full_power_charge = 5
            sim65_h._fire_phase("startOfTurn", is_direct=False)
            assert c466_h in sim65_h.held_pile and c466_h not in sim65_h.hand

        # 2) #120 #364/#365 pulls #638 directly from `hand` into `held_pile` at EOT!
        for iid in (364, 365):
            sim120 = _make_sim(
                db,
                [638, 449, 449, 449, 449],
                p_idol_id=120,
                total_turns=4,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            _place_hand(sim120, [638])
            c638 = sim120.hand[0]
            sim120.buffs["fullPowerCharge"] = 10
            held_from_hand: List[bool] = []
            orig_hold = sim120._hold_instance

            def _spy_hold(inst, _orig=orig_hold, _log=held_from_hand, _sim=sim120):
                if inst.cfg.card_id == 638:
                    _log.append(inst in _sim.hand)
                return _orig(inst)

            sim120._hold_instance = _spy_hold
            sim120.end_turn()
            assert sim120.p_item_trigger_counts.get(iid, 0) == 1
            assert held_from_hand == [True], f"Expected #{iid} to pull #638 directly from hand at EOT"
            assert sim120.stance == "fullPower"
            assert c638 in sim120.hand  # Moved from held_pile -> hand on Turn 2 Full Power entry


def test_ruling_7_156_additive_buff_cost_enthusiasm_reset_and_rules_agent_parity():
    """Ruling #7: #156 #488/#489 T1=+1/T2+=+2 (#877: 3/4, #779: 5/6 NOT 8), enthusiasm EOT reset, rules.py & local_agent.py parity."""
    with GakumasDB("gakumas_library.db") as db:
        # 1) Simulator steady-state +1 -> +2 -> +2 and strict enthusiasm EOT reset (no carryover)
        for iid in (488, 489):
            sim = _make_sim(
                db,
                [877, 779, 449, 449, 449],
                p_idol_id=156,
                stamina=40,
                max_stamina=40,
                initial_fp_charge=0,
                total_turns=5,
                p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
            )
            c877 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 877)
            c779 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 779)
            expected_by_turn = {1: (1, 3, 5), 2: (2, 4, 6), 3: (2, 4, 6)}
            for t in (1, 2, 3):
                exp_dbc, exp_877, exp_779 = expected_by_turn[t]
                assert sim.buffs.get("doubleBuffCostTurns", 0) == exp_dbc
                assert sim._effective_cost(c877.cfg, owner=c877) == ("fullPowerCharge", exp_877)
                assert sim._effective_cost(c779.cfg, owner=c779) == ("fullPowerCharge", exp_779)
                sim._add_enthusiasm(12)
                assert sim.enthusiasm == 12
                sim.end_turn()
                assert sim.enthusiasm == 0, f"sim.enthusiasm must reset to 0 at EOT (Turn {t}), got {sim.enthusiasm}"

        # 2) LiveBattlePlanner._sync_sim_to_observation clears stale enthusiasm on fresh turn when absent from obs.buffs
        planner = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig())
        sim_sync = _make_sim(db, [877, 449, 449, 449], p_idol_id=156, total_turns=5)
        sim_sync._add_enthusiasm(15)
        assert sim_sync.enthusiasm == 15
        planner._sim = sim_sync
        planner._battle_initial_turns = 5
        obs_t2 = ScreenObservation(
            scene_type="battle",
            plan="anomaly",
            p_idol_id=156,
            turns_remaining=4,  # Advances turn 1 -> 2
            stamina=30,
            max_stamina=30,
            genki=0,
            buffs={},
        )
        planner._sync_sim_to_observation(obs_t2, [])
        assert sim_sync.enthusiasm == 0, "Stale enthusiasm must never carry across turns in LiveBattlePlanner"

        # 3) demo/core/rules.py matches additive +inc for Anomaly fullPowerCharge-= cards
        r877 = db.get_card_by_id(877)
        r779 = db.get_card_by_id(779)
        for row, base_c in ((r877, 2), (r779, 4)):
            for dbc in (1, 2):
                need = base_c + dbc
                insp_no = inspect_card_cost_and_conditions(
                    row,
                    stamina=30,
                    genki=0,
                    buffs={"fullPowerCharge": need - 1, "doubleBuffCostTurns": dbc, "cumulativeFullPowerCharge": 10},
                    card_uses_remaining=1,
                    used_limit_cards=set(),
                )
                insp_ok = inspect_card_cost_and_conditions(
                    row,
                    stamina=30,
                    genki=0,
                    buffs={"fullPowerCharge": need, "doubleBuffCostTurns": dbc, "cumulativeFullPowerCharge": 10},
                    card_uses_remaining=1,
                    used_limit_cards=set(),
                )
                assert insp_ok["effective_cost"] == need
                assert insp_no["playable"] is False
                assert insp_ok["playable"] is True
                fmt = format_card_conditions_zh(
                    row["dsl_conditions"],
                    row["dsl_cost"],
                    context={"plan": "anomaly", "fullPowerCharge": need, "doubleBuffCostTurns": dbc, "cumulativeFullPowerCharge": 10},
                )
                assert f"消耗全力充能{need}" in fmt

        # 4) demo/agent/local_agent.py _score_battle_tutor_card use_selected affordability uses +inc (NOT *2)
        agent = LocalHybridDecisionAgent(db=db)
        g156 = get_p_idol_guide(156)
        obs_ok = ScreenObservation(
            scene_type="card_reward",
            plan="anomaly",
            stamina=30,
            genki=0,
            stance="fullPower",
            turns_remaining=3,
            buffs={"fullPowerCharge": 6, "doubleBuffCostTurns": 2},
        )
        obs_no = obs_ok.model_copy(update={"buffs": {"fullPowerCharge": 5, "doubleBuffCostTurns": 2}})
        sc_ok = agent._score_battle_tutor_card(
            card_id=779, title="羽ばたけ！", desc="", obs=obs_ok,
            target_effect="fullPower", guide=g156, plan="anomaly", p_idol_id=156, move_target="use_selected",
        )
        sc_no = agent._score_battle_tutor_card(
            card_id=779, title="羽ばたけ！", desc="", obs=obs_no,
            target_effect="fullPower", guide=g156, plan="anomaly", p_idol_id=156, move_target="use_selected",
        )
        assert sc_ok - sc_no == 20_000, f"Expected #779 at dbc=2 to be affordable at 6 (4+2) and unaffordable at 5, got {sc_ok} vs {sc_no}"


def test_ruling_8_120_638_eot_3x_stacking_and_123_829_pre_draw_timing():
    """Ruling #8: #120 #638 EOT hit gets 3.0x in 全力 (charge<=9) & stacks on replay; #123 #829 runs before drawing 3-card hand."""
    with GakumasDB("gakumas_library.db") as db:
        # 1) #120 #638 played twice in Full Power with charge 12 -> 6 -> 0 (<= 9): BOTH EOT hits fire at 3.0x!
        sim120 = _make_sim(
            db,
            [638, 638, 449, 449],
            p_idol_id=120,
            stamina=30,
            initial_fp_charge=22,  # Enters Full Power with 12 remaining
            total_turns=4,
        )
        assert sim120.stance == "fullPower"
        _place_hand(sim120, [638, 638])
        sim120.card_uses_remaining = 3
        sim120.cumulative_full_power_charge = 10
        sim120.play_card(0)  # charge 12 -> 6
        sim120.play_card(0)  # charge 6 -> 0
        sc_before = sim120.score
        sim120.end_turn()
        # 2 stacked triggers * (2 + 10) * 3.0x Full Power = 72
        assert sim120.score - sc_before == 72, f"Expected stacked 2x #638 EOT at 3.0x = 72, got {sim120.score - sc_before}"

        # When charge >= 10 at EOT, #638 EOT condition (fullPowerCharge <= 9) does NOT fire
        sim120_hi = _make_sim(
            db,
            [638, 449, 449, 449],
            p_idol_id=120,
            stamina=30,
            initial_fp_charge=26,  # Enters Full Power with 16 remaining -> after #638 (16-6=10 >= 10)
            total_turns=4,
        )
        _place_hand(sim120_hi, [638])
        sim120_hi.play_card(0)
        assert sim120_hi.buffs.get("fullPowerCharge", 0) == 10
        sc_hi = sim120_hi.score
        sim120_hi.end_turn()
        assert sim120_hi.score == sc_hi

        # 2) #123 #829 runs at startOfTurn BEFORE drawing the 3-card hand (len(hand) == 0 during selection)
        sim123 = _make_sim(
            db,
            [829, 406, 449, 449, 449],
            p_idol_id=123,
            stamina=30,
            genki=10,
            initial_fp_charge=5,
            total_turns=4,
        )
        _place_hand(sim123, [829])
        sim123.play_card(0)
        hand_lens_during_select: List[int] = []
        orig_rank = sim123._rank_card_for_use_selected

        def _spy_rank(inst, *args, **kwargs):
            hand_lens_during_select.append(len(sim123.hand))
            return orig_rank(inst, *args, **kwargs)

        sim123._rank_card_for_use_selected = _spy_rank
        sim123.end_turn()
        assert hand_lens_during_select and set(hand_lens_during_select) == {0}, (
            f"Expected len(hand)==0 during #829 startOfTurn selection, saw {hand_lens_during_select}"
        )
        assert len(sim123.hand) == 3


def test_ruling_9_162_915_post_play_2_cards_last_use_continuation_and_caps():
    """Ruling #9: #162 #915 never counts itself or earlier cards, requires 2 cards AFTER #915, keeps turn alive on last use, max 1/turn & 3/lesson."""
    with GakumasDB("gakumas_library.db") as db:
        # Case A: #915 played as Card #1 during 全力 -> requires 2 post-#915 cards, last-use continuation, max 1/turn
        sim_a = _make_sim(
            db,
            [915, 448, 448, 448, 448, 449],
            p_idol_id=162,
            stamina=40,
            max_stamina=40,
            genki=30,
            initial_fp_charge=10,
            total_turns=6,
        )
        assert sim_a.stance == "fullPower"
        _place_hand(sim_a, [915, 448, 448, 448, 448])
        sim_a.card_uses_remaining = 2
        sim_a.play_card(0)  # Card #1 = #915 (+1 FP, +1 use -> uses=2; does NOT count itself)
        assert sim_a.buffs.get("fullPowerCharge", 0) == 1
        assert sim_a.card_uses_remaining == 2

        fp1 = sim_a.buffs.get("fullPowerCharge", 0)
        sim_a.play_card(0)  # Post-#915 Card #1 = #448 (+4 FP, uses 2->1; NO 再演 yet!)
        assert sim_a.buffs.get("fullPowerCharge", 0) == fp1 + 4
        assert sim_a.card_uses_remaining == 1

        fp2 = sim_a.buffs.get("fullPowerCharge", 0)
        sim_a.play_card(0)  # Post-#915 Card #2 = #448 on LAST card use (1->0) -> 再演 fires (+1 FP, +1 use -> uses=1)!
        assert sim_a.turn == 1
        assert sim_a.buffs.get("fullPowerCharge", 0) == fp2 + 4 + 1
        assert sim_a.card_uses_remaining == 1, "再演 on last card use must restore cardUsesRemaining+=1 so turn continues!"

        # Playing 2 more cards in the SAME turn must NOT trigger a 2nd 再演 (max 1/turn)
        sim_a.card_uses_remaining = 3
        fp3 = sim_a.buffs.get("fullPowerCharge", 0)
        sim_a.play_card(0)
        sim_a.play_card(0)
        assert sim_a.buffs.get("fullPowerCharge", 0) == fp3 + 8  # Pure 4+4, zero 2nd replay

        # Case B: #915 played as Card #3 AFTER 2 earlier cards during 全力 -> ignores earlier cards, still requires 2 post-#915 cards!
        sim_b = _make_sim(
            db,
            [448, 448, 915, 448, 448, 449],
            p_idol_id=162,
            stamina=40,
            max_stamina=40,
            genki=30,
            initial_fp_charge=10,
            total_turns=6,
        )
        _place_hand(sim_b, [448, 448, 915, 448, 448])
        sim_b.card_uses_remaining = 5
        sim_b.play_card(0)  # Earlier card #1
        sim_b.play_card(0)  # Earlier card #2
        fp_b0 = sim_b.buffs.get("fullPowerCharge", 0)
        sim_b.play_card(0)  # Card #3 = #915 (+1 FP, +1 use; MUST NOT trigger 再演!)
        assert sim_b.buffs.get("fullPowerCharge", 0) == fp_b0 + 1
        fp_b1 = sim_b.buffs.get("fullPowerCharge", 0)
        sim_b.play_card(0)  # Post-#915 Card #1 (#448 -> +4 FP; NO 再演!)
        assert sim_b.buffs.get("fullPowerCharge", 0) == fp_b1 + 4
        fp_b2 = sim_b.buffs.get("fullPowerCharge", 0)
        sim_b.play_card(0)  # Post-#915 Card #2 (#448 -> +4 FP + 1 再演!)
        assert sim_b.buffs.get("fullPowerCharge", 0) == fp_b2 + 4 + 1

        # Case C: Lesson cap = 3 times per lesson (fires on FP turns 1, 2, 3, and does NOT fire on FP turn 4!)
        sim_c = _make_sim(
            db,
            [915, 448, 448, 449, 449],
            p_idol_id=162,
            stamina=60,
            max_stamina=60,
            genki=60,
            initial_fp_charge=0,
            total_turns=8,
        )
        _place_hand(sim_c, [915])
        sim_c.play_card(0)  # Exhaust #915 on Turn 1
        replay_triggers = 0
        for fp_round in range(1, 5):
            sim_c.buffs["fullPowerCharge"] = 10
            sim_c.end_turn()
            assert sim_c.stance == "fullPower"
            _place_hand(sim_c, [448, 448])
            sim_c.card_uses_remaining = 2
            sim_c.play_card(0)  # Post-exhaust #1
            fp_before = sim_c.buffs.get("fullPowerCharge", 0)
            turn_before_c2 = sim_c.turn
            sim_c.play_card(0)  # Post-exhaust #2 on LAST card use (1->0)
            delta = sim_c.buffs.get("fullPowerCharge", 0) - fp_before
            if fp_round <= 3:
                assert delta == 5, f"FP round {fp_round} should trigger #915 再演 (+4+1=5), got {delta}"
                assert sim_c.turn == turn_before_c2, "再演 on last card use must keep the turn open"
                assert sim_c.card_uses_remaining == 1
                replay_triggers += 1
            else:
                assert delta == 4, f"FP round 4 must respect 3/lesson cap (no 再演, +4 only), got {delta}"
                assert sim_c.turn == turn_before_c2 + 1, "Without 再演, spending the last card use must end the turn"
        assert replay_triggers == 3

    assert not Path("demo/state").exists()
