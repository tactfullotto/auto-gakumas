"""Comprehensive regression tests for all P0, P1, and P2 Sense/Logic engine audit fixes."""

from __future__ import annotations

import copy
import random

import numpy as np

from demo.agent.local_agent import LocalHybridDecisionAgent, _CORE_KEEP_BASE_IDS, _CORE_KEEP_CARD_IDS
from demo.core.db import GakumasDB
from demo.sim.battle_simulator import (
    ActiveTrigger,
    BattleConfig,
    CardConfig,
    DEBUFF_FIELDS_ORDER,
    HeadlessBattleSimulator,
    PItemConfig,
    TurnMultiplierSpec,
    _build_hif_p_items,
    _build_lilja_64_hif_p_items,
    _build_misuzu_163_unupgraded_p_item,
    _build_sena_126_hif_p_items,
    _build_sense_hif_p_items,
    _build_ume_136_hif_p_items,
    _make_card_config,
    _make_drink_config,
    apply_card_customizations,
)
from demo.sim.ismcts import ISMCTSAgent, ISMCTSConfig
from demo.sim.live_battle_planner import (
    _KNOWN_STAGE_P_ITEMS,
    build_live_battle_config,
    build_p_items_from_loadout,
)
from demo.sim.p_item_dsl import build_non_pidol_stage_p_item_configs, parse_p_item_dsl
from demo.sim.plan_rules import LogicBattleRules, SenseBattleRules
from demo.sim.rl_env import GakumasActionCodec, GakumasFeatureEncoder
from demo.vision.loadout_scanner import KNOWN_P_ITEM_DEFS, match_p_item_by_text


def _simple_sim(
    db: GakumasDB,
    *,
    plan: str = "sense",
    p_idol_id: int = 139,
    deck_ids: list[int] | None = None,
    p_items: list[PItemConfig] | None = None,
    drinks: list[int] | None = None,
    stamina: int = 44,
    max_stamina: int = 44,
    genki: int = 0,
    gi: int = 0,
    mot: int = 0,
    gc: int = 0,
    pc: int = 0,
    conc: int = 0,
    turns: int = 6,
    attr: str = "Vo",
    mult: float = 1.0,
    turn_schedule: list[TurnMultiplierSpec] | None = None,
    seed: int = 7,
) -> HeadlessBattleSimulator:
    deck_cfgs = [_make_card_config(db, cid) for cid in (deck_ids or [14, 14, 14, 14, 14])]
    drink_cfgs = [_make_drink_config(db, did) for did in (drinks or [])]
    sched = turn_schedule or [TurnMultiplierSpec(attr, mult) for _ in range(turns)]
    cfg = BattleConfig(
        scenario_id="hif_honsen",
        stage_name="audit_fix_test",
        p_idol_id=p_idol_id,
        idol_name="Audit Test Idol",
        plan=plan,
        idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
        initial_stamina=stamina,
        max_stamina=max_stamina,
        initial_genki=genki,
        initial_good_impression=gi,
        initial_motivation=mot,
        initial_good_condition=gc,
        initial_perfect_condition=pc,
        initial_concentration=conc,
        total_turns=turns,
        turn_schedule=sched,
        deck=deck_cfgs,
        drinks=drink_cfgs,
        p_items=list(p_items or []),
    )
    return HeadlessBattleSimulator(cfg, db=db, seed=seed)


# =====================================================================
# P0 — Core Engine Formulas & DSL Semantics (E-01 .. E-05)
# =====================================================================


def test_p0_e01_stamina_cost_reduction_and_increase():
    """E-01: stamina-= costs respect costReduction & costIncrease (matching upstream resolveStamina)."""
    db = GakumasDB("gakumas_library.db")
    try:
        sim = _simple_sim(db, plan="sense", p_idol_id=140, stamina=40, max_stamina=44)
        c815 = sim._new_instance(_make_card_config(db, 815))  # stamina-=5
        c817 = sim._new_instance(_make_card_config(db, 817))  # stamina-=7, heal 20% (+9), >=80% (+1 use)

        # costReduction=2 reduces #815 stamina-=5 -> 3
        sim.buffs["costReduction"] = 2
        assert sim._effective_cost(c815.cfg) == ("stamina", 3)
        sim.hand = [c815]
        sim.stamina = 40
        sim.card_uses_remaining = 1
        sim.play_card(0)
        assert sim.stamina == 37  # 40 - 3

        # costIncrease=2 raises #815 stamina-=5 -> 7
        sim.buffs["costReduction"] = 0
        sim.buffs["costIncrease"] = 2
        c815_b = sim._new_instance(_make_card_config(db, 815))
        assert sim._effective_cost(c815_b.cfg) == ("stamina", 7)
        sim.hand = [c815_b]
        sim.stamina = 40
        sim.card_uses_remaining = 1
        sim.play_card(0)
        assert sim.stamina == 33  # 40 - 7

        # #817 (stamina-=7) at stamina=41/44 (80%=35.2): without costReduction, 41-7=34 < 35.2 -> False;
        # with costReduction=2, 41-5=36 >= 35.2 -> True!
        sim.buffs["costIncrease"] = 0
        sim.buffs["costReduction"] = 0
        sim.stamina = 41
        assert sim.is_free_action_card(c817) is False
        sim.buffs["costReduction"] = 2
        assert sim.is_free_action_card(c817) is True
    finally:
        db.close()


def test_p0_e02_multiplier_scope_isolation_and_nesting():
    """E-02: concentrationMultiplier/motivationMultiplier do not leak across 2x retriggers or get wiped by nested triggers."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1) #141 コール&レスポンス+ (score+=15; if:conc>=3 { concentrationMultiplier=1.5; score+=34 })
        #    with conc=10, doubleCardEffectCards=1 -> exact 148 (25+49 + 25+49), NOT 153!
        sim = _simple_sim(db, plan="sense", conc=10, mult=1.0)
        c141 = sim._new_instance(_make_card_config(db, 141))
        sim.hand = [c141]
        sim.double_card_effect_cards = 1
        sim.card_uses_remaining = 1
        sim.play_card(0)
        assert sim.score == 148
        assert sim.concentration_multiplier == 1.0

        # 2) Nested phase trigger inside an action block must save/restore outer motivation_multiplier
        sim_m = _simple_sim(db, plan="logic", mot=10, genki=0, mult=1.0)
        sim_m.triggers.append(
            ActiveTrigger(
                owner_name="nested_hook",
                owner_uid=-9991,
                phase="motivationIncreased",
                conditions=[],
                actions=[{"type": "assignment", "lhs": "score", "op": "+=", "rhs": {"type": "number", "value": 1}}],
                effects=[],
            )
        )
        # Outer block sets motivationMultiplier=2.0, increases motivation (+2 -> fires nested trigger),
        # then adds genki+=5 which MUST still use motivationMultiplier=2.0 (5 + 12*2 = 29)!
        sim_m._trigger_action_blocks(
            [
                {
                    "conditions": [],
                    "actions": [
                        {"type": "assignment", "lhs": "motivationMultiplier", "op": "=", "rhs": {"type": "number", "value": 2.0}},
                        {"type": "assignment", "lhs": "motivation", "op": "+=", "rhs": {"type": "number", "value": 2}},
                        {"type": "assignment", "lhs": "genki", "op": "+=", "rhs": {"type": "number", "value": 5}},
                    ],
                }
            ],
            is_from_card=True,
        )
        assert sim_m.buffs["motivation"] == 12
        assert sim_m.genki == 29  # 5 + 12 * 2.0 (would be 17 if nested trigger wiped motivationMultiplier)
        assert sim_m.motivation_multiplier == 1.0
    finally:
        db.close()


def test_p0_e03_score_single_ceil_and_poor_condition_multiplier():
    """E-03: single intermediate ceil before turn multiplier + multiplicative 0.668 poorConditionTurns (incl. Logic EOT & #9136)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1) Single intermediate ceil: step1=15, gc>0 (1.5x), scoreBuff=0.5 (1.5x), turn_mult=40.0
        #    ceil(15 * 1.5 * 1.5) = ceil(33.75) = 34; 34 * 40 = 1360 (old buggy double-ceil gave 1400)
        sim = _simple_sim(db, plan="sense", gc=5, mult=40.0)
        sim.timed_score_buffs.append([0.5, 2, False])
        assert sim._compute_final_score_gain(15.0) == 1360

        # 2) poorConditionTurns multiplicative * 0.668 even with perfectConditionTurns (gc=10, pc=2 -> cond_mult=2.5)
        sim_p = _simple_sim(db, plan="sense", gc=10, pc=2, mult=1.0)
        sim_p.buffs["poorConditionTurns"] = 1
        # ceil(100 * 2.5 * 0.668) = ceil(167.0) = 167 (old buggy subtraction gave 100 * 2.17 = 217)
        assert sim_p._compute_final_score_gain(100.0) == 167

        # 3) Logic EOT Good Impression applies poorConditionTurns (* 0.668)
        sim_l = _simple_sim(db, plan="logic", p_idol_id=163, gi=10, mult=1.0)
        sim_l.buffs["poorConditionTurns"] = 2
        sim_l.score = 0
        sim_l.end_turn()
        # EOT GI: ceil(10 * 0.668) = 7 (not 10)
        assert sim_l.score == 7

        # 4) #9136 夢を創るステッキ EOT score also respects poorConditionTurns (* 0.668)
        sim_u = _simple_sim(
            db,
            plan="logic",
            p_idol_id=136,
            genki=20,
            mult=1.0,
            p_items=_build_ume_136_hif_p_items(include_upgraded=False),
        )
        sim_u.turn = 3
        sim_u.turns_remaining = 2
        sim_u.genki = 20
        sim_u.buffs["poorConditionTurns"] = 2
        sim_u.score = 0
        sim_u.end_turn()
        # raw = 20 * 1.1 = 22 -> ceil(22 * 0.668) = ceil(14.696) = 15
        assert sim_u.score == 15
    finally:
        db.close()


def test_p0_e04_good_impression_multiply_triggers_phase_and_delta():
    """E-04: goodImpressionTurns*= fires goodImpressionTurnsIncreased with accurate delta (triggering #509 & #778)."""
    db = GakumasDB("gakumas_library.db")
    try:
        sim = _simple_sim(
            db,
            plan="logic",
            p_idol_id=122,
            gi=20,
            mot=4,
            p_items=[_KNOWN_STAGE_P_ITEMS[509]],
        )
        c778 = sim._new_instance(_make_card_config(db, 778))
        c730 = sim._new_instance(_make_card_config(db, 730))  # if:mot<=8 { goodImpressionTurns*=1.1 }
        sim.hand = [c778, c730]
        sim.card_uses_remaining = 3
        sim.play_card(0)  # play #778 びしっとキメ顔+ (registers goodImpressionTurnsIncreased -> score+=gi*1.3)
        gi_counter_before = sim.p_item_gi_counters[509]
        score_before = sim.score
        sim.play_card(0)  # play #730 夢と現の境界線+: gi 20 -> 22 (+2)
        assert sim.buffs["goodImpressionTurns"] == 22
        assert sim.p_item_gi_counters[509] == gi_counter_before + 1
        assert sim.score > score_before  # #778 triggered on *= increase!
    finally:
        db.close()


def test_p0_e05_dsl_phases_actions_growth_and_operands():
    """E-05: staminaDecreased+parentPhase, genkiIncreased+genkiDelta, card growth, cheering sticks, addCardToHand, cardSourceType."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1) Non-pIdol stage P-items #286, #287, #405 are now auto-registered!
        np_items = build_non_pidol_stage_p_item_configs()
        assert {286, 287, 405, 427, 428, 430}.issubset(set(np_items))

        # 2) #286 勝利をその手に (addCardToHand(111)) & #287 迷子のお呼び出し (addCardToHand(131))
        sim_286 = _simple_sim(db, plan="sense", p_items=[np_items[286], np_items[287]])
        hand_cids = {c.cfg.card_id for c in sim_286.hand}
        assert 111 in hand_cids and 131 in hand_cids

        # 3) #876 夢を追い続ける一番星 & #726 最強パフォーマー & #405 演技のたしなみ:
        #    staminaDecreased + parentPhase==processCost fires on stamina cost, NOT on action fixedStamina-=
        sim_sd = _simple_sim(db, plan="logic", p_idol_id=126, stamina=40, max_stamina=44, attr="Vi", p_items=[np_items[405]])
        c876 = sim_sd._new_instance(_make_card_config(db, 876))
        c726 = sim_sd._new_instance(_make_card_config(db, 726))
        c14 = sim_sd._new_instance(_make_card_config(db, 14))  # cost-=3 (uses stamina when genki==0)
        sim_sd.hand = [c876, c726, c14]
        sim_sd.genki = 0
        sim_sd.card_uses_remaining = 3
        sim_sd.play_card(0)  # play #876 (free, registers staminaDecreased{processCost -> genki+=5})
        assert sim_sd.genki == 0  # #876 has no stamina cost -> did NOT trigger
        sim_sd.play_card(0)  # play #726 (cost-=8 consumes 8 stamina in processCost!)
        # Triggers #876 (+5 genki) & #405 (Vi turn -> GI+=2, halfCostTurns+=2)
        assert sim_sd.genki >= 5
        assert sim_sd.buffs["goodImpressionTurns"] >= 2
        assert sim_sd.buffs["halfCostTurns"] >= 2
        # Now play a stamina-= card (#815) so #726's staminaDecreased trigger also fires!
        c815 = sim_sd._new_instance(_make_card_config(db, 815))
        sim_sd.hand = [c815]
        genki_before_815 = sim_sd.genki
        sim_sd.play_card(0)
        assert sim_sd.genki > genki_before_815  # #876 (+5) + #726 (+4 + mot*2.5)
        # Action-phase fixedStamina-= must NOT fire parentPhase==processCost!
        genki_before_action_loss = sim_sd.genki
        sim_sd._exec_single_action(
            {"type": "assignment", "lhs": "fixedStamina", "op": "-=", "rhs": {"type": "number", "value": 2}},
        )
        assert sim_sd.genki == genki_before_action_loss

        # 4) #725 究極スマイル: target:all { g.goodImpressionTurns+=6 } grows active cards
        sim_725 = _simple_sim(db, plan="logic", p_idol_id=163, genki=20)
        c725 = sim_725._new_instance(_make_card_config(db, 725))
        c137 = sim_725._new_instance(_make_card_config(db, 137))  # やる気は満点+ or GI card -> use #204 (goodImpressionTurns+=6)
        c204 = sim_725._new_instance(_make_card_config(db, 204))  # goodImpressionTurns+=6
        sim_725.hand = [c725, c204, c137]
        sim_725.card_uses_remaining = 2
        sim_725.play_card(0)  # play #725 -> all active cards get g.goodImpressionTurns += 6
        assert c204.growth.get("g.goodImpressionTurns", 0.0) == 6.0
        sim_725.buffs["goodImpressionTurns"] = 0
        sim_725.play_card(0)  # play #204: base 6 + growth 6 = 12!
        assert sim_725.buffs["goodImpressionTurns"] == 12

        # 5) addRandomBasicCardToDeckAtRandom on #427/#428/#430 pads 10-card deck to 22 without burying force_initial_hand
        c159 = _make_card_config(db, 159, force_initial_hand_override=True)
        cfg_427 = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="pad_427",
            p_idol_id=139,
            idol_name="姫崎 莉波",
            plan="sense",
            idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
            initial_stamina=44,
            max_stamina=44,
            total_turns=12,
            turn_schedule=[TurnMultiplierSpec("Vi", 1.0)] * 12,
            deck=[c159] + [_make_card_config(db, 14)] * 9,
            p_items=[np_items[427]],
        )
        sim_427 = HeadlessBattleSimulator(cfg_427, db=db, seed=5)
        total_cards = len(sim_427.hand) + len(sim_427.draw_pile) + len(sim_427.discard_pile) + len(sim_427.exhaust_pile)
        assert total_cards == 22
        assert any(c.cfg.card_id == 159 for c in sim_427.hand)

        # 6) addRandomUpgradedCardToHand (#246 花萌ゆ季節) & addRandomUpgradedSSRCardToHand (#19 青汁)
        sim_246 = _simple_sim(db, plan="sense", genki=10, drinks=[19])
        c246 = sim_246._new_instance(_make_card_config(db, 246))
        sim_246.hand = [c246]
        sim_246.card_uses_remaining = 1
        sim_246.play_card(0)
        assert len(sim_246.hand) == 1 and sim_246.hand[0].cfg.upgraded is True
        sim_246.use_drink(0)
        assert len(sim_246.hand) == 2 and sim_246.hand[-1].cfg.rarity == "SSR" and sim_246.hand[-1].cfg.upgraded is True

        # 7) cardSourceType==pIdol in DSL evaluates True only for pIdol cards, False for produce cards
        p_src = PItemConfig(
            item_id=99901,
            name="TestSourceType",
            mode="stage",
            dsl_effects="at:cardUsed { if:cardSourceType==pIdol { score+=10 } }",
        )
        sim_src = _simple_sim(db, plan="sense", p_items=[p_src], mult=1.0)
        c_prod = sim_src._new_instance(_make_card_config(db, 14))  # produce card
        c_pidol = sim_src._new_instance(_make_card_config(db, 812))  # pIdol signature card
        sim_src.hand = [c_prod, c_pidol]
        sim_src.card_uses_remaining = 2
        sim_src.score = 0
        sim_src.play_card(0)  # produce card -> must NOT trigger p_src
        assert sim_src.p_item_trigger_counts.get(99901, 0) == 0
        sim_src.play_card(0)  # pIdol card -> MUST trigger p_src
        assert sim_src.p_item_trigger_counts.get(99901, 0) == 1
    finally:
        db.close()


# =====================================================================
# P0 — P-Idol & P-Item Alignment (#126, #139, #136, #163, #9, #9140/#9141)
# =====================================================================


def test_p0_pidol_126_139_136_163_9_and_support_items():
    """Verify #126, #139/#9139, #136/#91361, #163/#508, #9 makeup pouch, #9140, #9141, and unmapped Logic fallback."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1) #126 [赤裸々] 十王 星南: #390/#391 registered, default loadout & fallback deck, _CORE_KEEP, codec #757, #390 trigger
        assert 390 in _KNOWN_STAGE_P_ITEMS and 391 in _KNOWN_STAGE_P_ITEMS
        known_ids = {int(d["item_id"]) for d in KNOWN_P_ITEM_DEFS}
        assert {390, 391, 508, 509}.issubset(known_ids)
        cfg_126 = build_live_battle_config(
            db=db,
            deck_card_ids=[],
            equipped_p_items=None,
            p_idol_id=126,
            plan="logic",
            scenario_id="hif_honsen",
            total_turns=12,
        )
        assert [it.item_id for it in cfg_126.p_items if it.mode == "stage"] == [390, 429]
        assert 509 not in {it.item_id for it in cfg_126.p_items}
        deck_126_ids = {c.card_id for c in cfg_126.deck}
        assert 756 in deck_126_ids and 876 in deck_126_ids
        codec_126 = GakumasActionCodec(cfg_126, db=db)
        assert (757, False, False) in codec_126.card_key_to_action
        assert {755, 756, 876, 799, 800, 854}.issubset(_CORE_KEEP_CARD_IDS)
        assert {755, 876, 799, 854}.issubset(_CORE_KEEP_BASE_IDS)
        agent = LocalHybridDecisionAgent(db)
        for cid in (755, 756, 876, 799, 800, 854):
            assert agent.is_protected_from_removal(cid)

        # #390 最初の鳥 fires on turn 2 (turnsElapsed%2==1) when genki>=30, heals +1, adds score+=genki*0.2*removed_757
        sim_126 = _simple_sim(
            db,
            plan="logic",
            p_idol_id=126,
            stamina=30,
            max_stamina=44,
            genki=40,
            p_items=_build_sena_126_hif_p_items(upgraded=False),
            turns=4,
            mult=1.0,
        )
        sim_126.exhaust_pile.append(sim_126._new_instance(_make_card_config(db, 757)))
        sim_126.exhaust_pile.append(sim_126._new_instance(_make_card_config(db, 757)))
        sim_126.card_uses_remaining = 0  # prevent +2 voluntary-skip rest recovery on Turn 1
        sim_126.score = 0
        sim_126.end_turn()  # enters turn 2 (turnsElapsed == 1), fires at:turn
        assert sim_126.stamina == 31
        assert sim_126.score == 16  # 40 * 0.2 * 2 = 16

        # 2) Unmapped Logic idol (e.g. p_idol_id=999) does NOT inherit Misuzu's #509/#404
        items_999_r1 = build_p_items_from_loadout(None, scenario_id="hif_honsen", total_turns=9, plan="logic", p_idol_id=999)
        items_999_r2 = build_p_items_from_loadout(None, scenario_id="hif_honsen", total_turns=12, plan="logic", p_idol_id=999)
        assert items_999_r1 == []
        assert [it.item_id for it in items_999_r2] == [429]

        # 3) #139 #9139 憧れ続けた輝き: cardUsed timing (4th card itself benefits from newly granted PC!), limit:5, works at stamina==0
        p9139 = next(it for it in _build_sense_hif_p_items() if it.item_id == 9139)
        sim_9139 = _simple_sim(db, plan="sense", p_idol_id=139, stamina=0, max_stamina=44, gc=10, p_items=[p9139], mult=1.0)
        sim_9139.card_effect_counters[-9139] = 3  # next GC card is 4th -> triggers at cardUsed BEFORE score resolution!
        sim_9139.genki = 20
        c812 = sim_9139._new_instance(_make_card_config(db, 812))  # goodConditionTurns+=..., score+=...
        sim_9139.hand = [c812]
        sim_9139.draw_pile = [sim_9139._new_instance(_make_card_config(db, 14))]
        sim_9139.card_uses_remaining = 1
        sim_9139.play_card(0)
        # Triggered at stamina==0! Granted PC>=1, +1 use, +1 draw
        assert sim_9139.buffs["perfectConditionTurns"] >= 1
        assert sim_9139.p_item_trigger_counts[9139] == 1
        assert len(sim_9139.hand) == 1
        assert sim_9139.card_uses_remaining == 1
        # Verify limit:5 cap (24 GC cards -> capped at 5 triggers, not 6)
        sim_cap = _simple_sim(db, plan="sense", p_idol_id=139, stamina=40, max_stamina=44, gc=20, p_items=[p9139], mult=1.0)
        sim_cap.genki = 200
        sim_cap.card_uses_remaining = 30
        for _ in range(24):
            sim_cap.hand = [sim_cap._new_instance(_make_card_config(db, 295))]
            sim_cap.play_card(0)
        assert sim_cap.p_item_trigger_counts[9139] == 5

        # 4) #136 #91361 夢を創るステッキ+ draws 2 cards next turn (vs #9136 draws 1)
        sim_91361 = _simple_sim(
            db,
            plan="logic",
            p_idol_id=136,
            genki=10,
            turns=5,
            p_items=_build_ume_136_hif_p_items(include_upgraded=True)[1:],
        )
        sim_91361.turn = 3
        sim_91361.turns_remaining = 3
        sim_91361.draw_pile = [sim_91361._new_instance(_make_card_config(db, 14)) for _ in range(6)]
        sim_91361.hand = []
        sim_91361.end_turn()  # normal turn draw 3 + #91361 next-turn draw 2 = 5!
        assert len(sim_91361.hand) == 5

        # 5) #163 #508 星々を統べる輝き (unupgraded) deducts 1 fixedStamina on trigger and OCR distinguishes 508 vs 509
        assert match_p_item_by_text("星々を統べる輝き")["item_id"] == 508
        assert match_p_item_by_text("星々を統べる輝き+")["item_id"] == 509
        sim_508 = _simple_sim(db, plan="logic", p_idol_id=163, stamina=30, max_stamina=44, p_items=[_build_misuzu_163_unupgraded_p_item()])
        for _ in range(4):
            sim_508._add_good_impression_direct(2)
        assert sim_508.p_item_trigger_counts[508] == 1
        assert sim_508.stamina == 29  # fixedStamina-=1

        # 6) #9 [学園生活] 姫崎 莉波: #23/#24 いつものメイクポーチ(+) does NOT trigger phantom +6/+6 H.I.F pouch buff
        cfg_9 = build_live_battle_config(
            db=db,
            deck_card_ids=[199, 105, 113],
            equipped_p_items=[{"item_id": 23, "canonical_name": "いつものメイクポーチ", "source_type": "pIdol", "mode": "stage"}],
            p_idol_id=9,
            plan="sense",
            scenario_id="hif_honsen",
        )
        assert cfg_9.initial_good_condition == 0 and cfg_9.initial_concentration == 0
        # Real H.I.F pouch (#433 ポーチ（黄）) still grants +6/+6
        cfg_pouch = build_live_battle_config(
            db=db,
            deck_card_ids=[199, 105, 113],
            equipped_p_items=[{"item_id": 433, "canonical_name": "ポーチ（黄）", "source_type": "produce", "mode": "produce"}],
            p_idol_id=9,
            plan="sense",
            scenario_id="hif_honsen",
        )
        assert cfg_pouch.initial_good_condition == 6 and cfg_pouch.initial_concentration == 6

        # 7) #9141 ひとりだちシューズ heals ceil(maxStamina*0.15) on Da turn when stamina<=50%, limit:2
        p9141 = next(it for it in _build_sense_hif_p_items() if it.item_id == 9141)
        sim_9141 = _simple_sim(
            db,
            plan="sense",
            stamina=20,
            max_stamina=44,
            turns=4,
            turn_schedule=[TurnMultiplierSpec("Da", 1.0)] * 4,
            p_items=[p9141],
        )
        # Turn 1 Da: 20 <= 22 -> heals ceil(44*0.15)=7 -> 27
        assert sim_9141.stamina == 27
        assert sim_9141.p_item_trigger_counts[9141] == 1

        # 8) #9140 包まれるやさしさ uses _grant_p_item_genki (adds motivation, respects nullifyGenkiTurns)
        p9140 = next(it for it in _build_sense_hif_p_items() if it.item_id == 9140)
        sim_9140 = _simple_sim(
            db,
            plan="sense",
            gc=12,
            mot=5,
            attr="Vi",
            p_items=[p9140],
        )
        assert sim_9140.genki == 15  # 10 + 5 motivation!
    finally:
        db.close()


# =====================================================================
# P1 — Engine Edge Cases & Planner / RL / ISMCTS Rules
# =====================================================================


def test_p1_engine_edge_cases():
    """Verify all P1 engine fixes: indirect AdditionBuff, multi-hit custs, nullifyCost priority, nested free, cardRemoved, pinned_top, group:1, removeDebuffs order."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1) Indirect goodConditionTurnsAdditionBuff & motivationAdditionBuff apply even when is_from_card=False (indirect)
        sim = _simple_sim(db, plan="sense", gc=0, mot=0)
        sim.timed_gc_addition_buffs.append([2, 2, False])
        sim.timed_mot_addition_buffs.append([3, 2, False])
        sim._trigger_action_blocks(
            [
                {
                    "conditions": [],
                    "actions": [
                        {"type": "assignment", "lhs": "goodConditionTurns", "op": "+=", "rhs": {"type": "number", "value": 4}},
                        {"type": "assignment", "lhs": "motivation", "op": "+=", "rhs": {"type": "number", "value": 2}},
                    ],
                }
            ],
            is_from_card=False,
        )
        assert sim.buffs["goodConditionTurns"] == 6  # 4 + 2
        assert sim.buffs["motivation"] == 5  # 2 + 3

        # 2) apply_card_customizations bumps ALL matching hits & wraps non-number scaling without adding 2nd score+=
        r427 = db.get_card_by_id(427)
        assert r427 is not None
        import json as _json
        p427 = _json.loads(r427["parsed_effects_json"])
        mod427, _, _, _ = apply_card_customizations(
            p427,
            force_initial_hand=bool(r427["force_initial_hand"]),
            limit_count=r427["limit_count"],
            dsl_actions=str(r427["dsl_actions"] or ""),
            db=db,
            customization_levels={6: 1},
        )
        # Both score+=goodImpressionTurns*5 clauses must become *6.6
        mult_vals = []
        def _collect_mults(nodes):
            for n in nodes or ():
                if isinstance(n, dict):
                    if n.get("type") == "assignment" and n.get("lhs") == "score":
                        rhs = n.get("rhs") or {}
                        if rhs.get("type") == "binary" and rhs.get("op") == "*":
                            mult_vals.append(round(float(rhs["right"]["value"]), 2))
                    _collect_mults(n.get("actions"))
        _collect_mults(mod427.get("actions"))
        assert mult_vals == [6.6, 6.6]

        # Non-number score rhs + score_delta wraps in binary '+' (1 score action, NOT 2)
        p_scale = {
            "conditions": [],
            "cost": [],
            "actions": [
                {
                    "conditions": [],
                    "actions": [
                        {
                            "type": "assignment",
                            "lhs": "score",
                            "op": "+=",
                            "rhs": {
                                "type": "binary",
                                "op": "*",
                                "left": {"type": "identifier", "name": "goodConditionTurns"},
                                "right": {"type": "number", "value": 2},
                            },
                        }
                    ],
                }
            ],
            "effects": [],
        }
        mod_sc, _, _, _ = apply_card_customizations(
            p_scale,
            force_initial_hand=False,
            limit_count=None,
            dsl_actions="score+=goodConditionTurns*2",
            db=db,
            custom_modifiers={"score_delta": 5},
        )
        assert len(mod_sc["actions"]) == 1
        assert len(mod_sc["actions"][0]["actions"]) == 1
        assert mod_sc["actions"][0]["actions"][0]["rhs"]["type"] == "binary"
        assert mod_sc["actions"][0]["actions"][0]["rhs"]["op"] == "+"

        # 3) nullifyCostCards consumed BEFORE nullifyCostActiveCards on Active card (#30 ファンサ, active, cost-=2)
        sim_nc = _simple_sim(db, plan="sense", genki=0, stamina=40)
        sim_nc.buffs["nullifyCostCards"] = 1
        sim_nc.buffs["nullifyCostActiveCards"] = 1
        c30 = sim_nc._new_instance(_make_card_config(db, 30))
        sim_nc.hand = [c30]
        sim_nc.card_uses_remaining = 1
        sim_nc.play_card(0)
        assert sim_nc.buffs["nullifyCostCards"] == 0
        assert sim_nc.buffs["nullifyCostActiveCards"] == 1
        assert sim_nc.stamina == 40

        # 4) Nested free play preserves outer _buff_cost_consumed
        sim_nf = _simple_sim(db, plan="sense", gc=10, conc=10, p_items=[_KNOWN_STAGE_P_ITEMS[384]])
        # #384 ひろがる未来へ triggers on buffCostConsumed when gc>=3
        sim_nf._buff_cost_consumed = True
        c_free = sim_nf._new_instance(_make_card_config(db, 14))
        sim_nf.hand = [c_free]
        sim_nf._use_card(c_free, using_free=True)
        assert sim_nf._buff_cost_consumed is True

        # 5) removeRandom & _exile_one_trouble do NOT fire cardRemoved
        card_removed_hits = 0
        sim_rm = _simple_sim(db, plan="sense")
        sim_rm.triggers.append(
            ActiveTrigger(
                owner_name="rm_watch",
                owner_uid=-9992,
                phase="cardRemoved",
                conditions=[],
                actions=[{"type": "assignment", "lhs": "goodConditionTurns", "op": "+=", "rhs": {"type": "number", "value": 1}}],
                effects=[],
            )
        )
        t23 = sim_rm._new_instance(_make_card_config(db, 23))
        sim_rm.draw_pile = [t23, sim_rm._new_instance(_make_card_config(db, 14))]
        sim_rm.pinned_top_deck_count = 1
        sim_rm._exile_one_trouble()
        assert sim_rm.buffs["goodConditionTurns"] == 0  # NO cardRemoved fired
        assert sim_rm.pinned_top_deck_count == 0  # synced when removing pinned top card!

        # 6) group:1 runs AFTER group:0 in afterStartOfTurn (#180/#181 海の向こうまで+)
        sim_grp = _simple_sim(
            db,
            plan="logic",
            p_idol_id=64,
            mot=6,
            p_items=_build_lilja_64_hif_p_items(include_upgraded=True)[1:],
        )
        # Register a group:0 afterStartOfTurn trigger giving motivation+=4
        sim_grp.triggers.append(
            ActiveTrigger(
                owner_name="grp0_mot",
                owner_uid=-9993,
                phase="afterStartOfTurn",
                conditions=[],
                actions=[{"type": "assignment", "lhs": "motivation", "op": "+=", "rhs": {"type": "number", "value": 4}}],
                effects=[],
                group=0,
            )
        )
        sim_grp.buffs["motivation"] = 6
        sim_grp.p_item_trigger_counts[181] = 0
        sim_grp._fire_phase("afterStartOfTurn", is_direct=False)
        # group:0 runs first (6 + 4 = 10), then #181 group:1 multiplies 10 * 1.3 = 13!
        assert sim_grp.buffs["motivation"] == 13

        # 7) removeDebuffs(1) removes in canonical DEBUFF_FIELDS_ORDER (doubleCostTurns before costIncrease, opposite of alphabetical!)
        sim_db = _simple_sim(db, plan="sense")
        sim_db.buffs["costIncrease"] = 2  # alphabetically 'c' < 'd', but later in canonical order!
        sim_db.buffs["doubleCostTurns"] = 2  # index 0 in DEBUFF_FIELDS_ORDER!
        assert DEBUFF_FIELDS_ORDER.index("doubleCostTurns") < DEBUFF_FIELDS_ORDER.index("costIncrease")
        sim_db._exec_single_action(
            {"type": "call", "name": "removeDebuffs", "args": [{"type": "number", "value": 1}]},
        )
        assert sim_db.buffs["doubleCostTurns"] == 0
        assert sim_db.buffs["costIncrease"] == 2
    finally:
        db.close()


def test_p1_planner_rules_rl_and_ismcts():
    """Verify P-01..P-05: pending_extra_turns, cheering stick dedup, #308/#309 hold guard, count_playable_non_free, RL 157 dims, ISMCTS mental retrigger."""
    db = GakumasDB("gakumas_library.db")
    try:
        # P-01: #204 いつかの小さな星 pending_extra_turns checks whether #30 ファンサ is in active deck!
        p204 = _KNOWN_STAGE_P_ITEMS[204]
        sim_no30 = _simple_sim(db, plan="sense", p_idol_id=70, deck_ids=[14, 14, 14, 14, 14], p_items=[p204])
        assert sim_no30.pending_extra_turns() == 0
        sim_w30 = _simple_sim(db, plan="sense", p_idol_id=70, deck_ids=[30, 14, 14, 14, 14], p_items=[p204])
        assert sim_w30.pending_extra_turns() == 2

        # P-01: SenseBattleRules uses effective_turns_remaining()
        s_rules = SenseBattleRules()
        sim_eff = _simple_sim(db, plan="sense", p_idol_id=70, deck_ids=[30, 619, 14, 14, 14], p_items=[p204], turns=3)
        sim_eff.turns_remaining = 1  # raw=1, but pending_extra_turns=2 -> effective=3!
        assert sim_eff.effective_turns_remaining() == 3
        assert s_rules.should_hold_action(sim_eff, card_cfg=_make_card_config(db, 619), fin_window=2) is True

        # P-02: Sense R2 defaults to #427, and explicit #428 or #430 prevents duplicate cheering stick
        r2_sense = build_p_items_from_loadout(None, scenario_id="hif_honsen", total_turns=12, plan="sense", p_idol_id=139)
        assert [it.item_id for it in r2_sense] == [9139, 427]
        r2_dedup = build_p_items_from_loadout(
            [{"item_id": 9139}, {"item_id": 428}],
            scenario_id="hif_honsen",
            total_turns=12,
            plan="sense",
            p_idol_id=139,
        )
        assert [it.item_id for it in r2_dedup] == [9139, 428]
        r2_dedup_logic = build_p_items_from_loadout(
            [{"item_id": 509}, {"item_id": 430}],
            scenario_id="hif_honsen",
            total_turns=12,
            plan="logic",
            p_idol_id=163,
        )
        assert [it.item_id for it in r2_dedup_logic] == [509, 430]

        # P-03: #308/#309 入道雲と、きみ(+) is NOT held as a double-effect enabler, whereas #162/#163 IS held
        sim_308 = _simple_sim(db, plan="sense", deck_ids=[814, 309, 163, 14, 14], turns=8)
        sim_308.turns_remaining = 6
        assert s_rules.is_double_effect_enabler(_make_card_config(db, 308)) is False
        assert s_rules.is_double_effect_enabler(_make_card_config(db, 309)) is False
        assert s_rules.is_double_effect_enabler(_make_card_config(db, 162)) is True
        assert s_rules.should_hold_action(sim_308, card_cfg=_make_card_config(db, 309), fin_window=2) is False
        assert s_rules.should_hold_action(sim_308, card_cfg=_make_card_config(db, 163), fin_window=2) is True

        # P-04: count_playable_non_free_cards includes #153 on #136 consumedGenki engine on non-final turn
        sim_136 = _simple_sim(db, plan="logic", p_idol_id=136, genki=15, turns=6, p_items=_build_ume_136_hif_p_items(include_upgraded=False))
        sim_136.turns_remaining = 5
        sim_136.hand = [sim_136._new_instance(_make_card_config(db, 153))]
        assert sim_136.count_playable_non_free_cards() == 1
        sim_163 = _simple_sim(db, plan="logic", p_idol_id=163, genki=15, turns=6, p_items=[_KNOWN_STAGE_P_ITEMS[509]])
        sim_163.turns_remaining = 5
        sim_163.hand = [sim_163._new_instance(_make_card_config(db, 153))]
        assert sim_163.count_playable_non_free_cards() == 0

        # P-05: RL encoder SCALAR_DIMS == 157 & debuffs encoded in obs[151..156]; clone() parity; ISMCTS mental retrigger
        assert GakumasFeatureEncoder.SCALAR_DIMS == 162
        codec = GakumasActionCodec(sim_136.config, db=db)
        enc = GakumasFeatureEncoder(codec)
        sim_136.buffs["poorConditionTurns"] = 2
        sim_136.buffs["uneaseTurns"] = 3
        sim_136.buffs["noActiveTurns"] = 1
        sim_136.buffs["noMentalTurns"] = 2
        sim_136.buffs["noCardUseTurns"] = 1
        sim_136.buffs["costIncrease"] = 4
        obs = enc.encode(sim_136)
        assert np.allclose(obs[151:157], [2 / 5.0, 3 / 5.0, 1 / 3.0, 2 / 3.0, 1 / 3.0, 4 / 5.0])

        # ISMCTS treats armed mental retrigger (#319/#320) as armed_2x (suppresses early trouble exile override)
        sim_m = _simple_sim(db, plan="sense", p_idol_id=106, deck_ids=[589, 105, 113, 23, 14], turns=8)
        sim_m.triggers.append(
            ActiveTrigger(
                owner_name="しゅきしゅきはーと",
                owner_uid=-319,
                phase="mentalCardUsed",
                conditions=[],
                actions=[{"type": "assignment", "lhs": "doubleCardEffectCards", "op": "+=", "rhs": {"type": "number", "value": 1}}],
                effects=[],
                limit=1,
                ttl=1,
                grants_double_card_effect=True,
            )
        )
        assert sim_m.has_armed_mental_retrigger(same_turn_only=True) is True
        c_mem = _make_card_config(db, 105, exiles_trouble_on_play=True)
        sim_m.hand = [sim_m._new_instance(c_mem), sim_m._new_instance(_make_card_config(db, 14))]
        sim_m.draw_pile = [sim_m._new_instance(_make_card_config(db, 23))]
        codec_m = GakumasActionCodec(sim_m.config, db=db)
        enc_m = GakumasFeatureEncoder(codec_m)
        agent_m = ISMCTSAgent(codec_m, enc_m, cfg=ISMCTSConfig(num_simulations=4))
        mask_m, map_m = codec_m.legal_mask_and_map(sim_m, prune_dominated=False)
        priors_m, _ = agent_m._priors_and_value(
            enc_m.encode(sim_m), mask_m, list(map_m.keys()), sim=sim_m, action_map=map_m
        )
        # Because armed_2x is True via mental retrigger, uniform priors without net stay uniform (no early exile boost)
        aid_mem = codec_m.card_slot_index(c_mem)
        aid_14 = codec_m.card_slot_index(sim_m.hand[1].cfg)
        assert np.isclose(priors_m[aid_mem], priors_m[aid_14])

        # clone() preserves all new fields without sharing mutable dicts and matches __init__ keys 100%
        sim_136.hand[0].growth["g.score"] = 5.0
        sim_136.good_impression_turns_delta = 7
        sim_136.genki_delta = 12
        sim_136.stamina_delta = 3
        sim_136.parent_phase = "processCost"
        cloned = sim_136.clone()
        assert set(sim_136.__dict__) == set(cloned.__dict__)
        assert cloned.good_impression_turns_delta == 7
        assert cloned.genki_delta == 12
        assert cloned.stamina_delta == 3
        assert cloned.parent_phase == "processCost"
        assert cloned.hand[0].growth == {"g.score": 5.0}
        cloned.hand[0].growth["g.score"] = 99.0
        assert sim_136.hand[0].growth["g.score"] == 5.0
    finally:
        db.close()


# =====================================================================
# P2 — Parser Hardening & Logic Unadapted Prerequisites
# =====================================================================


def test_p2_inline_if_preservation_and_logic_prerequisites():
    """P2: _compile_inline_if preserves limit/ttl/delay; Logic unadapted prerequisites (staminaDecreased, goodImpressionTurnsDelta, genkiIncreased+genkiDelta)."""
    db = GakumasDB("gakumas_library.db")
    try:
        # 1) Inline if: with limit/ttl/delay preserved in compiled effects
        blocks = parse_p_item_dsl(
            "at:startOfTurn { score+=1; if:stamina>=10 { genki+=2; limit:2; ttl:3; delay:1 } }"
        )
        assert len(blocks) == 1
        inline_effs = blocks[0]["effects"]
        assert len(inline_effs) == 1
        assert inline_effs[0]["limit"] == 2
        assert inline_effs[0]["ttl"] == 3
        assert inline_effs[0]["delay"] == 1

        # 2) goodImpressionTurnsDelta prerequisite (#333/#334 アイドルになりたい(+))
        p_gi_delta = PItemConfig(
            item_id=99933,
            name="TestGIDelta",
            mode="stage",
            dsl_effects="at:goodImpressionTurnsIncreased { if:isDirectEffect & goodImpressionTurnsDelta>=4 { genki+=goodImpressionTurnsDelta; limit:2 } }",
        )
        sim_gid = _simple_sim(db, plan="logic", p_items=[p_gi_delta])
        sim_gid._add_good_impression_direct(2)  # delta=2 < 4 -> does NOT fire
        assert sim_gid.genki == 0
        sim_gid._add_good_impression_direct(5)  # delta=5 >= 4 -> fires, genki += 5
        assert sim_gid.genki == 5

        # 3) genkiIncreased + genkiDelta prerequisite (#568 憧れのアイドル)
        sim_568 = _simple_sim(db, plan="logic", mot=0, genki=0, mult=1.0)
        c568 = sim_568._new_instance(_make_card_config(db, 568))
        c_small_g = CardConfig(
            card_id=99501,
            name="TestSmallGenki",
            base_id=99501,
            upgraded_id=None,
            card_type="mental",
            rarity="R",
            upgraded=False,
            limit_count=None,
            force_initial_hand=False,
            p_idol_id=None,
            is_signature=False,
            dsl_cost="",
            dsl_actions="genki+=10",
            dsl_effects="",
            parsed_effects={
                "conditions": [],
                "cost": [],
                "actions": [{"conditions": [], "actions": [{"type": "assignment", "lhs": "genki", "op": "+=", "rhs": {"type": "number", "value": 10}}]}],
                "effects": [],
            },
        )
        c_big_g = CardConfig(
            card_id=99502,
            name="TestBigGenki",
            base_id=99502,
            upgraded_id=None,
            card_type="mental",
            rarity="R",
            upgraded=False,
            limit_count=None,
            force_initial_hand=False,
            p_idol_id=None,
            is_signature=False,
            dsl_cost="",
            dsl_actions="genki+=30",
            dsl_effects="",
            parsed_effects={
                "conditions": [],
                "cost": [],
                "actions": [{"conditions": [], "actions": [{"type": "assignment", "lhs": "genki", "op": "+=", "rhs": {"type": "number", "value": 30}}]}],
                "effects": [],
            },
        )
        sim_568.hand = [c568, sim_568._new_instance(c_small_g), sim_568._new_instance(c_big_g)]
        sim_568.card_uses_remaining = 4  # keep Turn 1 open after 3 plays so at:turn (+5 genki) doesn't auto-fire yet
        sim_568.play_card(0)  # registers at:genkiIncreased { if:isDirectEffect & genkiDelta>=30 { score+=genki*0.2 } }
        sim_568.score = 0
        sim_568.play_card(0)  # genki += 10 + 2(mot) = 12 (<30) -> must NOT fire
        assert sim_568.score == 0
        sim_568.play_card(0)  # genki += 30 + 2(mot) = 32 (>=30) -> total genki = 44 -> score += ceil(44 * 0.2) = 9
        assert sim_568.genki == 44
        assert sim_568.score == 9
    finally:
        db.close()
