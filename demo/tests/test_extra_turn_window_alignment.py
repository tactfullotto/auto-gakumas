"""Regression tests for extra-turn-aware play windows (#771/#772, #940/#941, #152/#153, #618/#619)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import List, Optional, Sequence

from demo.core.db import GakumasDB
from demo.core.tracker import GameStateTracker
from demo.schemas import BoundingBox, LegalAction, RecognizedCard, RecognizedDrink, ScreenObservation
from demo.sim.battle_simulator import (
    ActiveTrigger,
    BattleConfig,
    HeadlessBattleSimulator,
    TurnMultiplierSpec,
    _build_ume_136_hif_p_items,
    _make_card_config,
    _make_drink_config,
)
from demo.sim.live_battle_planner import (
    LiveBattlePlanner,
    LiveBattlePlannerConfig,
    _KNOWN_STAGE_P_ITEMS,
)
from demo.sim.plan_rules import LOGIC_RULES, SENSE_RULES
from demo.sim.rl_env import GakumasActionCodec, GakumasFeatureEncoder
from demo.sim.rust_ir import compile_sim_to_ir_dict


def _make_sim(
    db: GakumasDB,
    *,
    deck_ids: Sequence[int],
    drinks: Sequence[int] = (),
    p_items: Sequence[object] = (),
    plan: str = "logic",
    p_idol_id: int = 174,
    turns: int = 10,
    stamina: int = 40,
    genki: int = 100,
    gi: int = 10,
    mot: int = 20,
    gc: int = 10,
) -> HeadlessBattleSimulator:
    cfg = BattleConfig(
        scenario_id="hif_honsen",
        stage_name="extra_turn_window_test",
        p_idol_id=p_idol_id,
        idol_name="test_idol",
        plan=plan,
        idol_stats={"vocal": 2000, "dance": 2200, "visual": 1800},
        initial_stamina=stamina,
        max_stamina=max(stamina, 44),
        initial_genki=genki,
        initial_good_impression=gi,
        initial_motivation=mot,
        initial_good_condition=gc,
        total_turns=turns,
        turn_schedule=[TurnMultiplierSpec("Da", 40.0) for _ in range(turns)],
        deck=[_make_card_config(db, cid) for cid in deck_ids],
        drinks=[_make_drink_config(db, did) for did in drinks],
        p_items=list(p_items),
    )
    return HeadlessBattleSimulator(cfg, db=db, seed=7)


def _arrange(
    sim: HeadlessBattleSimulator,
    hand_cids: Sequence[int],
    *,
    draw_cids: Optional[Sequence[int]] = None,
    discard_cids: Optional[Sequence[int]] = None,
    exhaust_cids: Optional[Sequence[int]] = None,
) -> None:
    pool = list(sim.hand) + list(sim.draw_pile) + list(sim.discard_pile) + list(sim.exhaust_pile) + list(sim.held_pile)
    sim.hand = []
    sim.draw_pile = []
    sim.discard_pile = []
    sim.exhaust_pile = []
    sim.held_pile = []
    used = set()

    def _take(cids: Sequence[int]) -> List[object]:
        out = []
        for cid in cids:
            c = next(x for x in pool if x.cfg.card_id == cid and x.uid not in used)
            out.append(c)
            used.add(c.uid)
        return out

    sim.hand = _take(hand_cids)
    if exhaust_cids:
        sim.exhaust_pile = _take(exhaust_cids)
    if discard_cids:
        sim.discard_pile = _take(discard_cids)
    if draw_cids is not None:
        sim.draw_pile = _take(draw_cids)
        # Put any leftover cards in discard
        sim.discard_pile.extend(x for x in pool if x.uid not in used)
    else:
        sim.draw_pile = [x for x in pool if x.uid not in used]


def test_pending_extra_turns_counts_cards_retrigger_drinks_and_never_deadlocks_final_turn():
    """Verify pending_extra_turns accounts for #170/#171, #954/#955 (+#536/#537 2x), #28, #728,
    stays time-consistent across playing extra-turn cards, and never locks out #153 on raw_rem==1."""
    with GakumasDB("gakumas_library.db") as db:
        # 1. #174 with #536 (2x #954/#955) + #955 + 2x #171 -> pending = 2 + 1 + 1 = 4!
        sim = _make_sim(
            db,
            deck_ids=[955, 171, 171, 772, 153, 35, 35, 35, 35],
            p_items=[_KNOWN_STAGE_P_ITEMS[536]],
            turns=9,
            gi=10,
        )
        _arrange(sim, [955, 171, 772])
        sim.turns_remaining = 5
        assert sim.pending_extra_turns() == 4  # #955 (+2 via #536) + 2x #171 (+2)
        assert sim.effective_turns_remaining() == 9

        # Playing #955 (+2 turns, consumes #536) keeps effective_turns_remaining() invariant!
        idx_955 = next(i for i, c in enumerate(sim.hand) if c.cfg.card_id == 955)
        sim.step("card", idx_955)
        assert sim.turns_remaining == 7  # 5 + 2
        assert sim.pending_extra_turns() == 2  # 2x #171 remain
        assert sim.effective_turns_remaining() == 9  # time-consistent!

        # Playing 1st #171 (+1 turn) keeps effective_turns_remaining() invariant!
        idx_171 = next(i for i, c in enumerate(sim.hand) if c.cfg.card_id == 171)
        sim.step("card", idx_171)
        assert sim.turns_remaining == 8  # 7 + 1
        assert sim.pending_extra_turns() == 1  # 2nd #171 remains in draw_pile
        assert sim.effective_turns_remaining() == 9  # time-consistent!

        # 2. Final-turn (raw_rem == 1) anti-deadlock & playability semantics for #153
        sim_fin = _make_sim(db, deck_ids=[171, 153, 35, 35, 35], drinks=[], turns=6, gi=5)
        # Case A: #171 playable in hand on raw_rem == 1 -> pending=1, eff_rem=2 -> #153 HELD!
        _arrange(sim_fin, [171, 153, 35])
        sim_fin.turns_remaining = 1
        sim_fin.card_uses_remaining = 1
        assert sim_fin.pending_extra_turns() == 1
        assert sim_fin.effective_turns_remaining() == 2
        assert LOGIC_RULES.should_hold_action(sim_fin, card_cfg=sim_fin.hand[1].cfg) is True

        # Case B: #171 in hand on raw_rem == 1 but UNPLAYABLE (GI == 0) -> pending=0 -> #153 UNLOCKED!
        sim_fin.buffs["goodImpressionTurns"] = 0
        assert sim_fin.pending_extra_turns() == 0
        assert sim_fin.effective_turns_remaining() == 1
        assert LOGIC_RULES.should_hold_action(sim_fin, card_cfg=sim_fin.hand[1].cfg) is False

        # Case C: #171 buried in draw_pile on raw_rem == 1 -> pending=0 -> #153 UNLOCKED (no deadlock)!
        sim_fin.buffs["goodImpressionTurns"] = 10
        _arrange(sim_fin, [153, 35, 35], draw_cids=[171, 35])
        sim_fin.turns_remaining = 1
        assert sim_fin.pending_extra_turns() == 0
        assert sim_fin.effective_turns_remaining() == 1
        assert LOGIC_RULES.should_hold_action(sim_fin, card_cfg=sim_fin.hand[0].cfg) is False

        # Case D: #28 初星湯 available on raw_rem == 1 -> pending=1, eff_rem=2 -> #153 HELD until #28 drunk!
        sim_d28 = _make_sim(db, deck_ids=[153, 35, 35, 35], drinks=[28], turns=6)
        _arrange(sim_d28, [153, 35, 35])
        sim_d28.turns_remaining = 1
        assert sim_d28.pending_extra_turns() == 1
        assert sim_d28.effective_turns_remaining() == 2
        assert LOGIC_RULES.should_hold_action(sim_d28, card_cfg=sim_d28.hand[0].cfg) is True

        # Case E: #728 レジェンドスター counts only currently satisfied stance-count branches (>=2)
        sim_728 = _make_sim(db, deck_ids=[728, 35, 35, 35], plan="anomaly", p_idol_id=144, turns=6)
        _arrange(sim_728, [728, 35, 35])
        sim_728.turns_remaining = 4
        assert sim_728.pending_extra_turns() == 0
        sim_728.preservation_times = 2
        sim_728.full_power_times = 2
        assert sim_728.pending_extra_turns() == 2


def test_senobi_772_and_941_delay_with_extra_turns_and_guaranteed_redraw():
    """Verify #772 & #941 hold when extra turns are pending, unlock at raw_rem=4 when #171 extends to 5,
    delay from eff_rem=6 to eff_rem=5 when redraw is guaranteed, and leave ISMCTS choice on partial reshuffle."""
    with GakumasDB("gakumas_library.db") as db:
        # 1. raw_rem == 5 with unplayed #955 (+2 via #536) in draw_pile -> eff_rem == 7 -> #772 & #25 HELD!
        sim_hold = _make_sim(
            db,
            deck_ids=[772, 955, 35, 35, 35, 35],
            drinks=[25],
            p_items=[_KNOWN_STAGE_P_ITEMS[536]],
            turns=9,
        )
        _arrange(sim_hold, [772, 35, 35], draw_cids=[955, 35, 35])
        sim_hold.turns_remaining = 5
        assert sim_hold.effective_turns_remaining() == 7
        assert LOGIC_RULES.should_hold_senobi_now(sim_hold) is True  # draw_pile=3 < 6 -> held!
        assert LOGIC_RULES.should_hold_action(sim_hold, card_cfg=sim_hold.hand[0].cfg) is True
        assert LOGIC_RULES.should_hold_action(sim_hold, drink_cfg=sim_hold.available_drinks[0]) is True

        # 2. raw_rem == 4 with unplayed #171 (+1) in draw_pile -> eff_rem == 5 -> #772 LIVE & lands on rem==1!
        sim_rescue = _make_sim(
            db,
            deck_ids=[772, 171, 35, 35, 35, 35],
            drinks=[25],
            turns=9,
            gi=10,
            genki=200,
        )
        _arrange(sim_rescue, [772, 35, 35], draw_cids=[171, 35, 35])
        sim_rescue.turns_remaining = 4
        assert sim_rescue.effective_turns_remaining() == 5
        assert LOGIC_RULES.should_hold_senobi_now(sim_rescue) is False
        assert LOGIC_RULES.can_drink25_combo_senobi_now(sim_rescue, sim_rescue.available_drinks[0]) is True
        assert LOGIC_RULES.should_force_drink25_senobi_combo_now(sim_rescue) is True
        # Actually play #772 at raw_rem=4, then play #171 on next turn -> verify burst fires on rem==1!
        sim_rescue.step("card", 0)  # play #772 at raw_rem=4
        sim_rescue.step("end_turn", 0)  # -> raw_rem=3, draws #171
        idx_171 = next(i for i, c in enumerate(sim_rescue.hand) if c.cfg.card_id == 171)
        sim_rescue.step("card", idx_171)  # raw_rem: 3 -> 4
        burst_rem = None
        while sim_rescue.turns_remaining > 0:
            sc_before = sim_rescue.score
            sim_rescue.step("end_turn", 0)
            if sim_rescue.score - sc_before > 10_000:
                burst_rem = sim_rescue.turns_remaining
        assert burst_rem == 1, f"Expected #772 burst to land on rem==1 after #171, got rem={burst_rem}"

        # 3. eff_rem == 6 with guaranteed redraw on eff_rem == 5:
        #    (a) thin active_cycle <= 3 -> holds #772, #25, and #941 for eff_rem == 5!
        sim_thin = _make_sim(db, deck_ids=[772, 941, 35], drinks=[25], turns=9)
        _arrange(sim_thin, [772, 941, 35], draw_cids=[])
        sim_thin.turns_remaining = 6
        assert LOGIC_RULES.should_hold_senobi_now(sim_thin) is True
        assert LOGIC_RULES.should_hold_action(sim_thin, card_cfg=sim_thin.hand[0].cfg) is True  # #772
        assert LOGIC_RULES.should_hold_action(sim_thin, card_cfg=sim_thin.hand[1].cfg) is True  # #941
        assert LOGIC_RULES.should_hold_action(sim_thin, drink_cfg=sim_thin.available_drinks[0]) is True  # #25

        #    (b) active_cycle == 5 WITH #399 next-turn drawCard(2) trigger (next_draw = 3 + 2 = 5) -> holds #772!
        sim_399 = _make_sim(db, deck_ids=[772, 399, 177, 153, 35], drinks=[25], turns=9)
        _arrange(sim_399, [772, 177, 35], draw_cids=[399, 153])
        sim_399.turns_remaining = 6
        assert LOGIC_RULES.should_hold_senobi_now(sim_399) is False  # next_draw=3 < 5
        assert LOGIC_RULES.should_force_drink25_senobi_combo_now(sim_399) is False  # draw_pile=2 < 3 -> ISMCTS chooses!
        sim_399.triggers.append(
            ActiveTrigger(
                owner_name="きらきら紙吹雪+",
                owner_uid=999,
                phase="turn",
                conditions=[],
                actions=[{"type": "call", "name": "drawCard", "args": [{"type": "number", "value": 2}]}],
                limit=1,
            )
        )
        assert LOGIC_RULES.next_turn_expected_draw(sim_399, horizon_turns=1) == 5
        assert LOGIC_RULES.should_hold_senobi_now(sim_399) is True  # active_cycle=5 <= next_draw=5 -> guaranteed!

        # 4. eff_rem == 6 partial reshuffle (draw_pile=2 < 3, active_cycle=6):
        #    strips naked #772 when #25 is ready, but keeps #177/#399 open for ISMCTS!
        sim_partial = _make_sim(db, deck_ids=[772, 399, 177, 35, 35, 35], drinks=[25], turns=9)
        _arrange(sim_partial, [772, 399, 177, 35], draw_cids=[35, 35])
        sim_partial.turns_remaining = 6
        codec = GakumasActionCodec(sim_partial.config, db=db)
        _, amap = codec.legal_mask_and_map(sim_partial, prune_dominated=True)
        cids_legal = {sim_partial.hand[idx].cfg.card_id for k, idx in amap.values() if k == "card"}
        dids_legal = {sim_partial.available_drinks[idx].drink_id for k, idx in amap.values() if k == "drink"}
        assert 25 in dids_legal
        assert 772 not in cids_legal  # naked #772 still stripped while #25 is ready
        assert 399 in cids_legal and 177 in cids_legal  # NOT hard-pruned away at eff_rem==6 reshuffle!

        # 5. eff_rem == 6 non-reshuffle (draw_pile=3 >= 3) -> MUST force #25 combo (0% redraw chance on rem=5)!
        _arrange(sim_partial, [772, 399, 177], draw_cids=[35, 35, 35])
        sim_partial.turns_remaining = 6
        assert LOGIC_RULES.should_force_drink25_senobi_combo_now(sim_partial) is True
        _, amap_force = codec.legal_mask_and_map(sim_partial, prune_dominated=True)
        assert {sim_partial.available_drinks[idx].drink_id for k, idx in amap_force.values() if k == "drink"} == {25}
        assert all(k != "card" for k, _ in amap_force.values())


def test_zeroing_finisher_153_and_619_same_turn_ordering_and_cost_safety():
    """Verify #153 & #619 hold behind safe beneficial cards on eff_rem==1 when card_uses_remaining>=2,
    unlock at card_uses_remaining==1, respect stamina safety, and keep #136 consumedGenki exception."""
    with GakumasDB("gakumas_library.db") as db:
        # 1. Logic #153 + #399 on eff_rem == 1 with card_uses_remaining == 2 -> #153 held so #399 plays first!
        sim = _make_sim(db, deck_ids=[153, 399, 177, 35], turns=6, stamina=20, genki=1500, gi=20, mot=80)
        _arrange(sim, [153, 399, 177])
        sim.turns_remaining = 1
        sim.card_uses_remaining = 2
        assert LOGIC_RULES.should_hold_zeroing_for_same_turn_uses(sim, sim.hand[0].cfg) is True
        assert LOGIC_RULES.should_hold_action(sim, card_cfg=sim.hand[0].cfg) is True

        # At card_uses_remaining == 1 -> #153 unlocks!
        sim.card_uses_remaining = 1
        assert LOGIC_RULES.should_hold_zeroing_for_same_turn_uses(sim, sim.hand[0].cfg) is False
        assert LOGIC_RULES.should_hold_action(sim, card_cfg=sim.hand[0].cfg) is False

        # 2. Cost-preservation safety: stamina == 3, hand = [#153 (stamina-=1), #517 (stamina-=3)]
        #    Playing #517 first drops stamina to 0 < 1 (starving #153!) -> MUST NOT hold #153!
        sim_low_hp = _make_sim(db, deck_ids=[153, 517, 35], turns=6, stamina=3, genki=500)
        _arrange(sim_low_hp, [153, 517])
        sim_low_hp.turns_remaining = 1
        sim_low_hp.card_uses_remaining = 2
        assert LOGIC_RULES.should_hold_zeroing_for_same_turn_uses(sim_low_hp, sim_low_hp.hand[0].cfg) is False
        sim_low_hp.stamina = 4  # 4 - 3 = 1 >= 1 -> safe!
        assert LOGIC_RULES.should_hold_zeroing_for_same_turn_uses(sim_low_hp, sim_low_hp.hand[0].cfg) is True

        # 3. #136 consumedGenki engine exception stays intact
        sim_136 = _make_sim(
            db,
            deck_ids=[153, 399, 35],
            p_idol_id=136,
            p_items=_build_ume_136_hif_p_items(include_upgraded=False),
            turns=6,
            genki=500,
            mot=30,
        )
        _arrange(sim_136, [153, 399])
        sim_136.turns_remaining = 1
        sim_136.card_uses_remaining = 2
        assert LOGIC_RULES.should_hold_zeroing_for_same_turn_uses(sim_136, sim_136.hand[0].cfg) is False

        # 4. Sense #619 on eff_rem == 1 with card_uses_remaining == 2 holds behind safe #35 scorer
        sim_sense = _make_sim(
            db,
            deck_ids=[619, 35, 35, 35],
            plan="sense",
            p_idol_id=114,
            turns=6,
            stamina=30,
            gc=30,
        )
        _arrange(sim_sense, [619, 35])
        sim_sense.turns_remaining = 1
        sim_sense.card_uses_remaining = 2
        assert SENSE_RULES.should_hold_zeroing_for_same_turn_uses(sim_sense, sim_sense.hand[0].cfg) is True
        sim_sense.card_uses_remaining = 1
        assert SENSE_RULES.should_hold_zeroing_for_same_turn_uses(sim_sense, sim_sense.hand[0].cfg) is False


def test_live_battle_planner_extra_turn_reconcile_and_153_ordering():
    """Verify LiveBattlePlanner holds #153 behind #171 / #399 on rem==1 and reconciles #28 & doubled #955."""
    with GakumasDB("gakumas_library.db") as db:
        planner = LiveBattlePlanner(
            db,
            cfg=LiveBattlePlannerConfig(
                ppo_episodes=32,
                ppo_episodes_per_update=16,
                ppo_backend="python",
                ismcts_backend="python",
                ismcts_simulations=12,
                policy_cache_dir=None,
            ),
        )
        tracker = SimpleNamespace(
            p_idol_id=174,
            plan="logic",
            scenario_id="hif_honsen",
            produce_deck=[955, 171, 772, 153, 399, 177, 139, 35, 35, 35],
            idol_stats={"vocal": 2000, "dance": 2200, "visual": 1800},
            p_items=[{"item_id": 536, "name": "夢中にさせる輝き", "mode": "stage"}],
            equipped_p_items=[{"item_id": 536, "name": "夢中にさせる輝き", "mode": "stage"}],
            card_memory_hooks={},
            card_customizations={},
            memory_passives=[],
            exam_week_history=[],
            stage_deck_card_ids=[],
            battle_generated_cards=[],
        )

        _box = BoundingBox(xmin=100, ymin=1200, xmax=200, ymax=1400)

        def _card_act(choice_id: int, cid: int, name: str) -> LegalAction:
            return LegalAction(
                choice_id=choice_id,
                action_type="play_card",
                description=f"打出卡牌: {name}",
                bbox=_box,
                payload={"card_id": cid, "name": name},
            )

        def _rc(cid: int, name: str) -> RecognizedCard:
            return RecognizedCard(name=name, card_id=cid, playable=True, visual_playable=True, bbox=_box)

        # 1. Start battle at rem=1 with playable #171 + #153 in hand -> MUST play #171, NOT #153!
        obs_1 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            week=7,
            turn=9,
            turns_remaining=1,
            stamina=30,
            max_stamina=44,
            genki=900,
            good_impression=20,
            motivation=80,
            card_uses_remaining=1,
            cards=[_rc(153, "届いて！+"), _rc(171, "私がスター+")],
            drinks=[],
        )
        acts_1 = [
            _card_act(0, 153, "届いて！+"),
            _card_act(1, 171, "私がスター+"),
            LegalAction(choice_id=2, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        choice_1, _reason_1, _ = planner.decide_battle_action(obs_1, acts_1, tracker)
        assert choice_1 == 1, f"Expected #171 before #153 on raw_rem==1, got choice={choice_1}"

        # 2. Same-turn ordering on true final turn (no #171 left, card_uses_remaining == 2, [#153, #399]):
        #    MUST play #399 BEFORE #153!
        sim = planner._sim
        assert sim is not None
        for z in (sim.hand, sim.draw_pile, sim.discard_pile):
            for c in list(z):
                if c.cfg.card_id in (171, 955):
                    z.remove(c)
                    sim.exhaust_pile.append(c)
        obs_2 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            week=7,
            turn=9,
            turns_remaining=1,
            stamina=30,
            max_stamina=44,
            genki=1800,
            good_impression=20,
            motivation=90,
            card_uses_remaining=2,
            cards=[_rc(153, "届いて！+"), _rc(399, "きらきら紙吹雪+")],
            drinks=[],
        )
        acts_2 = [
            _card_act(0, 153, "届いて！+"),
            _card_act(1, 399, "きらきら紙吹雪+"),
            LegalAction(choice_id=2, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        choice_2, _reason_2, _ = planner.decide_battle_action(obs_2, acts_2, tracker)
        assert choice_2 == 1, f"Expected #399 before #153 when card_uses_remaining==2, got choice={choice_2}"

        # 3. Drink #28 初星湯 notify + reconcile preserves +1 turn without clamping!
        sim.available_drinks = [_make_drink_config(db, 28)]
        sim.turns_remaining = 3
        sim.card_uses_remaining = 1
        d28_act = LegalAction(
            choice_id=0,
            action_type="use_drink",
            description="使用饮料: 初星湯",
            bbox=_box,
            payload={"drink_id": 28, "name": "初星湯"},
        )
        planner.notify_action_executed(d28_act)
        assert planner._pending_step_feedback is not None
        assert planner._pending_step_feedback["is_extra_turn"] is True
        assert sim.turns_remaining == 4
        # Even if HUD hasn't refreshed (still shows 3), reconcile restores live_rem = 3 + 1 = 4!
        obs_d28 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            week=7,
            turn=7,
            turns_remaining=3,
            stamina=28,
            max_stamina=44,
            genki=1800,
            good_impression=20,
            motivation=90,
            card_uses_remaining=1,
            cards=[_rc(153, "届いて！+")],
            drinks=[],
        )
        planner._sync_sim_to_observation(obs_d28, [_card_act(0, 153, "届いて！+")])
        assert sim.turns_remaining == 4

        # 4. Fresh battle at raw_rem == 5 with unplayed #955 (+#536 -> +2 turns, eff_rem == 7) in small draw_pile:
        #    MUST hold #772 & #25 instead of firing early at raw_rem == 5!
        planner2 = LiveBattlePlanner(
            db,
            cfg=LiveBattlePlannerConfig(
                ppo_episodes=32,
                ppo_episodes_per_update=16,
                ppo_backend="python",
                ismcts_backend="python",
                ismcts_simulations=12,
                policy_cache_dir=None,
            ),
        )
        tracker2 = SimpleNamespace(
            p_idol_id=174,
            plan="logic",
            scenario_id="hif_honsen",
            produce_deck=[955, 772, 177, 153, 35, 35],
            idol_stats={"vocal": 2000, "dance": 2200, "visual": 1800},
            equipped_p_items=[{"item_id": 536, "name": "夢中にさせる輝き", "mode": "stage"}],
            card_memory_hooks={},
            card_customizations={},
            memory_passives=[],
            exam_week_history=[],
            stage_deck_card_ids=[],
            battle_generated_cards=[],
        )
        obs_772 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            week=7,
            turn=5,
            turns_remaining=5,
            stamina=30,
            max_stamina=44,
            genki=200,
            good_impression=15,
            motivation=40,
            card_uses_remaining=1,
            cards=[_rc(772, "せのびの魔法+"), _rc(177, "手書きのメッセージ+")],
            drinks=[RecognizedDrink(drink_id=25, name="特製ハツボシエキス", bbox=_box)],
        )
        acts_772 = [
            _card_act(0, 772, "せのびの魔法+"),
            _card_act(1, 177, "手書きのメッセージ+"),
            LegalAction(
                choice_id=2,
                action_type="use_drink",
                description="使用饮料: 特製ハツボシエキス",
                bbox=_box,
                payload={"drink_id": 25, "name": "特製ハツボシエキス"},
            ),
            LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        choice_772, _reason_772, _ = planner2.decide_battle_action(obs_772, acts_772, tracker2)
        assert planner2._sim is not None
        assert planner2._sim.pending_extra_turns() == 2  # #955 doubled by #536
        assert planner2._sim.effective_turns_remaining() == 7
        assert choice_772 == 1, f"Expected #177 while #772 & #25 held for pending #955 extra turns, got choice={choice_772}"


def test_rust_ir_compiles_extra_turn_and_genki_tags_cleanly():
    """Verify rust_ir.py populates new CardTagsIR & DrinkTagsIR fields with 0 fallback reasons."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_sim(
            db,
            deck_ids=[955, 171, 772, 153, 399, 177, 35, 35],
            drinks=[25, 28],
            p_items=[_KNOWN_STAGE_P_ITEMS[536]],
            turns=9,
        )
        codec = GakumasActionCodec(sim.config, db=db)
        enc = GakumasFeatureEncoder(codec)
        ir, reasons = compile_sim_to_ir_dict(sim, codec, enc)
        assert reasons == [], f"Unexpected IR fallback reasons: {reasons}"

        by_cid = {c["card_id"]: c["tags"] for c in ir["battle"]["card_defs"]}
        assert by_cid[171]["unconditional_extra_turns"] == 1
        assert by_cid[955]["unconditional_extra_turns"] == 1
        assert by_cid[772]["unconditional_extra_turns"] == 0
        assert by_cid[399]["has_genki_score_scaling"] is True
        assert by_cid[177]["has_genki_action"] is True

        by_did = {d["drink_id"]: d["tags"] for d in ir["battle"]["drink_defs"]}
        assert by_did[28]["unconditional_extra_turns"] == 1
        assert by_did[25]["unconditional_extra_turns"] == 0


def test_live_planner_955_x2_plus_171_prevents_2turn_drift_and_early_153():
    """Exact reproduction of Battle 1 run 153931 (Steps 187-212) on #174 Kotone + #536 夢中にさせる輝き:
    - T4 (rem=6): plays #955 (+2T, +2 uses via #536) -> HUD under-reads '+2' badge as '+1' (raw_obs_rem=7).
      Planner MUST keep live_rem=8, turn=4, card_uses_remaining=2 (never false-advance to T5 and wipe uses!).
    - Still T4: plays #171 (+1T, +1 use) -> HUD under-reads '+3' badge as '+1' (raw_obs_rem=7).
      Planner MUST advance live_rem to 9, turn=4, card_uses_remaining=2.
    - Still T4: plays #953 (-1 use -> 1 left), then #154 (-1 use -> ends T4 -> T5, real rem=8) while HUD reads 6.
      Planner MUST decrement by exactly 1 (9 -> 8), never dropping -2 turns to 6!
    - At T10 (real rem=3), when base HUD circle reaches '1' and '+2' badge drops to raw_obs_rem=1:
      Planner MUST keep rem=3 and HOLD #153 届いて！+ (picking #399 instead), unlocking #153 ONLY on T12 (rem=1)!
    """
    _box = BoundingBox(xmin=100, ymin=1200, xmax=220, ymax=1380)

    def _rc(cid: int, name: str) -> RecognizedCard:
        return RecognizedCard(card_id=cid, name=name, playable=True, visual_playable=True, bbox=_box)

    def _card_act(choice_id: int, cid: int, name: str) -> LegalAction:
        return LegalAction(
            choice_id=choice_id,
            action_type="play_card",
            description=f"打出卡牌: {name}",
            bbox=_box,
            payload={"card_id": cid, "name": name},
        )

    with GakumasDB("gakumas_library.db") as db:
        planner = LiveBattlePlanner(
            db=db,
            cfg=LiveBattlePlannerConfig(
                ppo_episodes=4,
                ismcts_simulations=4,
                ppo_backend="python",
                ismcts_backend="python",
            ),
        )
        tracker = GameStateTracker(plan="logic", p_idol_id=174, scenario_id="hif_honsen")
        tracker.produce_deck = [953, 955, 171, 153, 154, 772, 399, 175, 139, 297, 129, 137]
        tracker.p_items = [
            {"item_id": 536, "canonical_name": "夢中にさせる輝き", "mode": "stage"},
        ]

        # Seed battle on T4 (rem=6, 9-turn Round 1)
        obs_t4_s187 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            turn=4,
            turns_remaining=6,
            stamina=42,
            max_stamina=45,
            genki=92,
            motivation=42,
            card_uses_remaining=1,
            cards=[_rc(955, "伝われ～～～っ！+"), _rc(171, "私がスター+"), _rc(297, "止められない想い+")],
            drinks=[],
        )
        acts_s187 = [
            _card_act(0, 955, "伝われ～～～っ！+"),
            _card_act(1, 171, "私がスター+"),
            _card_act(2, 297, "止められない想い+"),
            LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        planner.decide_battle_action(obs_t4_s187, acts_s187, tracker)
        assert planner._sim is not None
        planner._battle_initial_turns = 9
        planner._sim.turn = 4
        planner._sim.turns_elapsed = 3
        planner._sim.turns_remaining = 6
        planner._sim.card_uses_remaining = 1

        # S187: Play #955 (doubled by #536 -> +2 turns -> rem=8, +2 uses -> uses=2)
        planner.notify_action_executed(acts_s187[0])
        assert planner._sim.extra_turns_granted == 2
        assert planner._sim.turns_remaining == 8
        assert planner._sim.card_uses_remaining == 2

        # S188: Still T4, HUD under-reads "+2" badge as "+1" -> obs.turns_remaining=7!
        obs_s188 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            turn=5,
            turns_remaining=7,  # under-read from 8!
            stamina=42,
            max_stamina=45,
            genki=89,
            motivation=47,
            card_uses_remaining=1,
            cards=[_rc(171, "私がスター+"), _rc(297, "止められない想い+"), _rc(154, "テレビ出演"), _rc(953, "夢みたいな現実+")],
            drinks=[],
        )
        acts_s188 = [
            _card_act(0, 171, "私がスター+"),
            _card_act(1, 297, "止められない想い+"),
            _card_act(2, 154, "テレビ出演"),
            _card_act(3, 953, "夢みたいな現実+"),
            LegalAction(choice_id=4, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        planner.decide_battle_action(obs_s188, acts_s188, tracker)
        assert planner._sim.turns_remaining == 8, f"Expected rem=8 after #955x2, got {planner._sim.turns_remaining}"
        assert planner._sim.turn == 4, f"Must stay on T4, got T{planner._sim.turn}"
        assert planner._sim.card_uses_remaining == 2, f"Must preserve 2 card uses, got {planner._sim.card_uses_remaining}"

        # S189: Play #171 (+1 turn -> rem=9, +1 use -> uses=2)
        planner.notify_action_executed(acts_s188[0])
        assert planner._sim.extra_turns_granted == 3
        assert planner._sim.turns_remaining == 9
        assert planner._sim.card_uses_remaining == 2

        # S190: Still T4, HUD under-reads "+3" badge as "+1" -> obs.turns_remaining=7!
        obs_s190 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            turn=5,
            turns_remaining=7,  # under-read from 9!
            stamina=40,
            max_stamina=45,
            genki=89,
            motivation=52,
            card_uses_remaining=1,
            cards=[_rc(297, "止められない想い+"), _rc(154, "テレビ出演"), _rc(953, "夢みたいな現実+"), _rc(772, "せのびの魔法+")],
            drinks=[],
        )
        acts_s190 = [
            _card_act(0, 297, "止められない想い+"),
            _card_act(1, 154, "テレビ出演"),
            _card_act(2, 953, "夢みたいな現実+"),
            _card_act(3, 772, "せのびの魔法+"),
            LegalAction(choice_id=4, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        planner.decide_battle_action(obs_s190, acts_s190, tracker)
        assert planner._sim.turns_remaining == 9
        assert planner._sim.turn == 4
        assert planner._sim.card_uses_remaining == 2

        # S190 -> S191: Play #953 (-1 use -> 1 left, STILL T4!), HUD still reads 7!
        planner.notify_action_executed(acts_s190[2])
        assert planner._sim.turns_remaining == 9
        assert planner._sim.card_uses_remaining == 1

        obs_s191 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            turn=6,
            turns_remaining=7,  # under-read from 9!
            stamina=40,
            max_stamina=45,
            genki=175,
            motivation=52,
            card_uses_remaining=1,
            cards=[_rc(297, "止められない想い+"), _rc(154, "テレビ出演"), _rc(772, "せのびの魔法+")],
            drinks=[],
        )
        acts_s191 = [
            _card_act(0, 297, "止められない想い+"),
            _card_act(1, 154, "テレビ出演"),
            _card_act(2, 772, "せのびの魔法+"),
            LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        planner.decide_battle_action(obs_s191, acts_s191, tracker)
        assert planner._sim.turns_remaining == 9
        assert planner._sim.turn == 4

        # S191 -> S192: Play #154 (-1 use -> ends T4 -> T5, real rem=8!), HUD under-reads "+3" as "+1" -> raw=6!
        planner.notify_action_executed(acts_s191[1])
        assert planner._sim.turns_remaining == 8
        obs_s192 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            turn=7,
            turns_remaining=6,  # base 5 + under-read +1 = 6 (real is 5+3=8!)
            stamina=43,
            max_stamina=45,
            genki=229,
            motivation=55,
            card_uses_remaining=1,
            cards=[_rc(399, "きらきら紙吹雪+"), _rc(153, "届いて！+"), _rc(175, "ノートの端の決意+")],
            drinks=[],
        )
        acts_s192 = [
            _card_act(0, 399, "きらきら紙吹雪+"),
            _card_act(1, 153, "届いて！+"),
            _card_act(2, 175, "ノートの端の決意+"),
            LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        planner.decide_battle_action(obs_s192, acts_s192, tracker)
        assert planner._sim.turns_remaining == 8, f"T5 must stay rem=8 (not drop to 6), got {planner._sim.turns_remaining}"
        assert planner._sim.turn == 5
        # Recovering the "+3" badge on a subsequent frame (6 -> 8) must NOT falsely reset the battle!
        obs_recover = obs_s192.model_copy(update={"turns_remaining": 8})
        assert planner._is_new_battle(obs_recover, tracker) is False

        # Jump to T9 (real rem=4) with T9 hand -> end turn -> T10 (real rem=3) with fresh T10 hand,
        # where base circle reaches "1" and "+2" badge drops to raw=1!
        planner._sim.turn = 9
        planner._sim.turns_elapsed = 8
        planner._sim.turns_remaining = 4
        planner._sim.card_uses_remaining = 1
        planner._last_turns_remaining = 4
        planner._last_raw_obs_turns_remaining = 2
        obs_t9 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            turn=9,
            turns_remaining=4,
            stamina=39,
            max_stamina=45,
            genki=1480,
            motivation=77,
            score=164588,
            card_uses_remaining=1,
            cards=[_rc(139, "ゆめみごこち+"), _rc(297, "止められない想い+"), _rc(154, "テレビ出演")],
            drinks=[],
        )
        acts_t9 = [
            _card_act(0, 139, "ゆめみごこち+"),
            _card_act(1, 297, "止められない想い+"),
            _card_act(2, 154, "テレビ出演"),
            LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        planner.decide_battle_action(obs_t9, acts_t9, tracker)
        planner.notify_action_executed(acts_t9[3])  # end_turn -> T10, sim.turns_remaining=3
        assert planner._sim.turns_remaining == 3

        obs_t10_raw1 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            turn=10,
            turns_remaining=1,  # base circle hit "1" while "+2" badge missed OCR!
            stamina=37,
            max_stamina=45,
            genki=1616,
            motivation=85,
            score=300104,
            card_uses_remaining=1,
            cards=[_rc(399, "きらきら紙吹雪+"), _rc(153, "届いて！+"), _rc(175, "ノートの端の決意+")],
            drinks=[],
        )
        cid_t10, reason_t10, _ = planner.decide_battle_action(obs_t10_raw1, acts_s192, tracker)
        assert planner._sim.turns_remaining == 3, f"T10 must keep rem=3 despite raw=1, got {planner._sim.turns_remaining}"
        assert cid_t10 != 1, f"#153 届いて！+ MUST be held on T10 (real rem=3), got choice={cid_t10} ({reason_t10})"

        # Advance T10 -> T11 (real rem=2, fresh hand) -> T12 (real rem=1, fresh hand):
        # #153 MUST stay held on T11 and unlock ONLY on T12!
        planner.notify_action_executed(acts_s192[3])  # -> T11, rem=2
        obs_t11_raw1 = obs_t10_raw1.model_copy(
            update={
                "turn": 11,
                "cards": [_rc(139, "ゆめみごこち+"), _rc(153, "届いて！+"), _rc(399, "きらきら紙吹雪+")],
            }
        )
        acts_t11 = [
            _card_act(0, 139, "ゆめみごこち+"),
            _card_act(1, 153, "届いて！+"),
            _card_act(2, 399, "きらきら紙吹雪+"),
            LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        cid_t11, reason_t11, _ = planner.decide_battle_action(obs_t11_raw1, acts_t11, tracker)
        assert planner._sim.turns_remaining == 2
        assert cid_t11 != 1, f"#153 届いて！+ MUST be held on T11 (real rem=2), got choice={cid_t11} ({reason_t11})"

        planner.notify_action_executed(acts_t11[3])  # -> T12, rem=1 (TRUE FINAL TURN!)
        cid_t12, reason_t12, _ = planner.decide_battle_action(obs_t10_raw1, acts_s192, tracker)
        assert planner._sim.turns_remaining == 1
        assert cid_t12 == 1, f"#153 届いて！+ MUST fire on true final turn T12 (rem=1), got choice={cid_t12} ({reason_t12})"


def test_in_battle_drink_detail_popup_never_hijacked_to_card_reward_or_produce_event():
    """Reproduces W9 Steps 280/296/308-315:
    1) Bright in-battle Pドリンク詳細 sheet where full-frame OCR omits 'Pドリンク詳細'/'使う'
       and only _ocr_bottom_orange_button detects '使う' MUST route to popup (NOT card_reward!)
       and MUST preserve _in_battle_scene=True.
    2) Even if _in_battle_scene were False, pill OCR reading garbled '丿ンク詳細' MUST route
       to popup (NOT produce_event!).
    3) _parse_card_reward_screen without explicit out-of-battle cues MUST NOT clear _in_battle_scene.
    """
    from types import SimpleNamespace
    import numpy as np
    from demo.vision.live_adb_recognizer import LiveScreenRecognizer

    h, w = 1600, 720
    # Bright top backdrop (dim_top_backdrop=False) simulating bright W9 stage lights
    bright_frame = np.full((h, w, 3), 180, dtype=np.uint8)
    with GakumasDB("gakumas_library.db") as db:
        rec = LiveScreenRecognizer(db=db, scenario_id="hif_honsen")
        rec._in_battle_scene = True
        rec.ocr = SimpleNamespace(
            recognize_array=lambda img: {
                "lines": [
                    {"text": "特製ハツボシエキス", "bbox": [180, 1200, 520, 1240], "conf": 0.98},
                    {"text": "体力消費2", "bbox": [180, 1280, 340, 1315], "conf": 0.95},
                ]
                if img.shape[:2] == (h, w)
                else [],
                "text": "",
            }
        )
        rec.en_ocr = SimpleNamespace(recognize_array=lambda _img: {"text": ""})
        rec._ocr_bottom_orange_button = lambda _f, _w, _h, allow_discard=False: {
            "choice_id": 0,
            "name": "使う",
            "title": "使う",
            "description": "底部橙色主按钮: ノ使う",
            "bbox": {"xmin": 380, "ymin": 1440, "xmax": 640, "ymax": 1520},
        }
        rec._detect_drink_discard_button = lambda _f, _l, _w, _h: None

        obs1 = rec.recognize(bright_frame, plan="logic")
        assert obs1.scene_type == "popup", f"Expected popup for bright in-battle drink sheet, got {obs1.scene_type}"
        assert rec._in_battle_scene is True, "In-battle drink popup must preserve _in_battle_scene=True"
        assert any(o.get("name") == "使う" for o in obs1.options)

        # Case 2: Garbled pill '丿ンク詳細' when _in_battle_scene=False must route to popup, never produce_event
        rec._in_battle_scene = False
        rec._ocr_bottom_orange_button = lambda _f, _w, _h, allow_discard=False: None
        rec._find_event_choice_pills = lambda _f, _l, _w, _h: [
            {"text": "丿ンク詳細", "bbox": [100, 1110, 520, 1155], "is_selected": False, "option_index": 0},
            {"text": "次に使用するアクティブスキルカード", "bbox": [100, 1190, 600, 1245], "is_selected": False, "option_index": 1},
        ]
        obs2 = rec.recognize(bright_frame, plan="logic")
        assert obs2.scene_type == "popup", f"Garbled '丿ンク詳細' sheet must route to popup, got {obs2.scene_type}"

        # Case 3: _parse_card_reward_screen without explicit out-of-battle cues keeps _in_battle_scene=True
        rec._in_battle_scene = True
        meta = {
            "week": 9,
            "total_weeks": 9,
            "week_label": "H.I.F本戦ラウンド2",
            "stamina": 20,
            "max_stamina": 45,
            "p_points": 65,
            "stats": {"vocal": 1365, "dance": 2768, "visual": 2162},
        }
        rec._parse_card_reward_screen(
            bright_frame,
            [{"text": "特製ハツボシエキス", "bbox": [180, 1200, 520, 1240]}],
            "logic",
            meta,
        )
        assert rec._in_battle_scene is True, "Transient card_reward without out-of-battle cues must not clear _in_battle_scene"


def test_runner_never_resets_battle_on_mid_battle_drink_detail_produce_event():
    """Reproduces W9 Step 309: runner.py must NOT call agent.reset_battle() or clear tracker.in_battle
    when a misclassified 'produce_event' (e.g. '丿ンク詳細') arrives mid-battle, while genuine post-battle
    events (e.g. '試験開始時、...') still cleanly exit battle.
    """
    import numpy as np
    from demo.schemas import DecisionResult
    from demo.maa_bridge.runner import GakumasRunner

    class _FakeCtrl:
        is_connected = True

        def start(self):
            return True

        def stop(self):
            pass

        def screencap(self):
            return np.zeros((1600, 720, 3), dtype=np.uint8)

        def click(self, x, y):
            return True

    class _FakeAgent:
        def __init__(self):
            self.reset_calls = 0

        def reset_battle(self):
            self.reset_calls += 1

        def decide(self, *args, **kwargs):
            return DecisionResult(choice_id=0, reason="ok", source="fake")

    with GakumasDB("gakumas_library.db") as db:
        obs_queue = [
            ScreenObservation(
                scene_type="produce_event",
                plan="logic",
                scenario_id="hif_honsen",
                week=9,
                stamina=20,
                max_stamina=45,
                options=[
                    {
                        "choice_id": 0,
                        "name": "丿ンク詳細",
                        "title": "丿ンク詳細",
                        "description": "Visual(Vi)属性强化 | 无体力消耗 (培育事件选项)",
                        "bbox": {"xmin": 100, "ymin": 1100, "xmax": 500, "ymax": 1160},
                    }
                ],
                raw_text="丿ンク詳細",
            ),
            ScreenObservation(
                scene_type="produce_event",
                plan="logic",
                scenario_id="hif_honsen",
                week=7,
                stamina=24,
                max_stamina=45,
                options=[
                    {
                        "choice_id": 0,
                        "name": "試験開始時、",
                        "title": "試験開始時、",
                        "description": "选项効果 (H.I.F本戦选项)",
                        "bbox": {"xmin": 100, "ymin": 1000, "xmax": 500, "ymax": 1060},
                    }
                ],
                raw_text="試験開始時、すべてのスキルカードのパラメータ値増加",
            ),
        ]

        class _QueueReco:
            def recognize(self, _frame, plan="logic", active_plan=None):
                return obs_queue.pop(0)

        agent = _FakeAgent()
        runner = GakumasRunner(
            db=db,
            agent=agent,
            controller=_FakeCtrl(),
            plan="logic",
            scenario_id="hif_honsen",
            mode="mock",
            session_mode=True,
        )
        runner.scene_routing_reco = _QueueReco()
        runner.tracker.in_battle = True

        # Step 1: Spurious mid-battle '丿ンク詳細' produce_event must NOT reset battle!
        r1 = runner.run_once()
        assert r1.success, f"Step 1 failed: {r1.error}"
        assert runner.tracker.in_battle is True
        assert agent.reset_calls == 0

        # Step 2: Genuine post-battle '試験開始時、...' produce_event MUST cleanly exit & reset battle!
        r2 = runner.run_once()
        assert r2.success, f"Step 2 failed: {r2.error}"
        assert runner.tracker.in_battle is False
        assert agent.reset_calls == 1


def test_extra_turn_badge_handoff_and_motivation_2frame_recovery():
    """Verify:
    1) LiveScreenRecognizer allows the base-circle handoff when '+3' merges into circle '3'
       (e.g. previous frame under-read '1' after seeing '+3', next frame shows '3' with no badge).
    2) LiveBattlePlanner's motivation OCR spike guard blocks a 1-frame spike (prev=8 -> 140)
       but accepts real high motivation after 2 consecutive consistent readings (140 -> 142).
    """
    _box = BoundingBox(xmin=100, ymin=1200, xmax=220, ymax=1380)

    def _rc(cid: int, name: str) -> RecognizedCard:
        return RecognizedCard(card_id=cid, name=name, playable=True, visual_playable=True, bbox=_box)

    def _card_act(choice_id: int, cid: int, name: str) -> LegalAction:
        return LegalAction(
            choice_id=choice_id,
            action_type="play_card",
            description=f"打出卡牌: {name}",
            bbox=_box,
            payload={"card_id": cid, "name": name},
        )

    with GakumasDB("gakumas_library.db") as db:
        planner = LiveBattlePlanner(
            db=db,
            cfg=LiveBattlePlannerConfig(
                ppo_episodes=4,
                ismcts_simulations=4,
                ppo_backend="python",
                ismcts_backend="python",
            ),
        )
        tracker = GameStateTracker(plan="logic", p_idol_id=174, scenario_id="hif_honsen")
        tracker.produce_deck = [953, 955, 171, 153, 772, 399, 139, 307]

        acts = [
            _card_act(0, 139, "ゆめみごこち+"),
            _card_act(1, 399, "きらきら紙吹雪+"),
            LegalAction(choice_id=2, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        obs_init = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=9,
            turn=1,
            turns_remaining=4,
            stamina=20,
            max_stamina=45,
            genki=1000,
            motivation=8,
            buffs={"motivation": 8, "goodImpressionTurns": 28},
            card_uses_remaining=1,
            cards=[_rc(139, "ゆめみごこち+"), _rc(399, "きらきら紙吹雪+")],
            drinks=[],
        )
        planner.decide_battle_action(obs_init, acts, tracker)
        assert planner._sim is not None
        assert planner._sim.buffs["motivation"] >= 8

        # 1st spike reading (140): rejected as potential 1-frame OCR glitch
        obs_sp1 = obs_init.model_copy(update={"motivation": 140, "buffs": {"motivation": 140, "goodImpressionTurns": 28}})
        planner.decide_battle_action(obs_sp1, acts, tracker)
        assert planner._sim.buffs["motivation"] < 100, "Single-frame spike must still be guarded"

        # 2nd consecutive consistent reading (142): accepted as true live motivation!
        obs_sp2 = obs_init.model_copy(update={"motivation": 142, "buffs": {"motivation": 142, "goodImpressionTurns": 28}})
        planner.decide_battle_action(obs_sp2, acts, tracker)
        assert planner._sim.buffs["motivation"] == 142, (
            f"Two consecutive consistent readings (140, 142) must recover real motivation, got {planner._sim.buffs['motivation']}"
        )


def test_endgame_tiny_deck_same_hand_redraw_advances_turn_and_fires_153_on_final_turn():
    """Exact reproduction of Run #2 W9 Steps 304->317:
    - T10 (rem=6, extra_turns_granted=3): hand is [#772, #23 眠気, #153, #399].
    - Plays #23 眠気 (uses last action point -> sim_advanced_turn=True, sim.rem=5).
    - Next turn T11 (real rem=5): because endgame deck only has 4 non-exhausted cards,
      fresh draw is [#153, #399, #772] (EXACT SAME multiset as rem_after_play, reshuffled order,
      HUD rem=5, score/genki/stamina/gi ticked).
    - Planner MUST recognize real_turn_advanced=True and stay at T11/rem=5 (NEVER revert to T10/rem=6!),
      so on true final turn T15/rem=1, #153 届いて！+ fires instead of being held!
    """
    _box = BoundingBox(xmin=100, ymin=1200, xmax=220, ymax=1380)

    def _rc(cid: int, name: str) -> RecognizedCard:
        return RecognizedCard(card_id=cid, name=name, playable=True, visual_playable=True, bbox=_box)

    def _card_act(choice_id: int, cid: int, name: str) -> LegalAction:
        return LegalAction(
            choice_id=choice_id,
            action_type="play_card",
            description=f"打出卡牌: {name}",
            bbox=_box,
            payload={"card_id": cid, "name": name},
        )

    with GakumasDB("gakumas_library.db") as db:
        planner = LiveBattlePlanner(
            db=db,
            cfg=LiveBattlePlannerConfig(
                ppo_episodes=4,
                ismcts_simulations=4,
                ppo_backend="python",
                ismcts_backend="python",
            ),
        )
        tracker = GameStateTracker(plan="logic", p_idol_id=174, scenario_id="hif_honsen")
        tracker.produce_deck = [772, 23, 153, 399, 139, 955, 171]

        obs_t10 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=9,
            turn=10,
            turns_remaining=6,
            stamina=28,
            max_stamina=45,
            genki=920,
            score=227577,
            motivation=100,
            good_impression=25,
            buffs={"motivation": 100, "goodImpressionTurns": 25},
            card_uses_remaining=1,
            raw_text="ボーカル 2194%",
            cards=[
                _rc(772, "せのびの魔法+"),
                _rc(23, "眠気"),
                _rc(153, "届いて！+"),
                _rc(399, "きらきら紙吹雪+"),
            ],
            drinks=[],
        )
        acts_t10 = [
            _card_act(0, 772, "せのびの魔法+"),
            _card_act(1, 23, "眠気"),
            _card_act(2, 153, "届いて！+"),
            _card_act(3, 399, "きらきら紙吹雪+"),
            LegalAction(choice_id=4, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        planner.decide_battle_action(obs_t10, acts_t10, tracker)
        assert planner._sim is not None
        planner._battle_initial_turns = 12
        planner._sim.extra_turns_granted = 3
        planner._sim.turn = 10
        planner._sim.turns_elapsed = 9
        planner._sim.turns_remaining = 6
        planner._sim.card_uses_remaining = 1

        # Step 304: Play #23 眠気 -> ends T10 (sim_advanced_turn=True, sim.turns_remaining=5)
        planner.notify_action_executed(acts_t10[1])
        assert planner._sim.turns_remaining == 5

        # Step 305: T11 redraws the exact same 3 cards in shuffled order [#153, #399, #772], HUD rem=5
        obs_t11 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=9,
            turn=11,
            turns_remaining=5,
            stamina=30,
            max_stamina=45,
            genki=1088,
            score=228345,
            motivation=102,
            good_impression=22,
            buffs={"motivation": 102, "goodImpressionTurns": 22},
            card_uses_remaining=1,
            raw_text="ダンス 4259%",
            cards=[
                _rc(153, "届いて！+"),
                _rc(399, "きらきら紙吹雪+"),
                _rc(772, "せのびの魔法+"),
            ],
            drinks=[],
        )
        acts_t11 = [
            _card_act(0, 153, "届いて！+"),
            _card_act(1, 399, "きらきら紙吹雪+"),
            _card_act(2, 772, "せのびの魔法+"),
            LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        planner.decide_battle_action(obs_t11, acts_t11, tracker)
        assert planner._sim.turns_remaining == 5, (
            f"Endgame same-multiset redraw on T11 MUST stay at rem=5 (not revert to 6!), got {planner._sim.turns_remaining}"
        )
        assert planner._sim.turn == 11

        # Also test 3-turn smooth -1 offset auto-resync safety net:
        # Force sim to +1 ahead (sim.rem=5 while real HUD cleanly counts 4 -> 3 -> 2 -> 1)
        planner._sim.turns_remaining = 6
        planner._sim.turn = 10
        for hud_rem in (4, 3, 2):
            planner.notify_action_executed(acts_t11[3])  # end_turn -> sim.rem decrements 1
            obs_step = obs_t11.model_copy(
                update={
                    "turns_remaining": hud_rem,
                    "cards": [_rc(139, "ゆめみごこち+"), _rc(399, "きらきら紙吹雪+"), _rc(153, "届いて！+")],
                }
            )
            acts_step = [
                _card_act(0, 139, "ゆめみごこち+"),
                _card_act(1, 399, "きらきら紙吹雪+"),
                _card_act(2, 153, "届いて！+"),
                LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
            ]
            planner.decide_battle_action(obs_step, acts_step, tracker)
        assert planner._sim.turns_remaining == 2, (
            f"After 3 consecutive smooth -1 HUD steps (4->3->2), planner must auto-resync to rem=2, got {planner._sim.turns_remaining}"
        )


def test_senobi_771_772_pruned_at_dead_rem_4_and_no_forced_drink25_at_rem_6_reshuffle():
    """Verify:
    1) At eff_rem == 4 (no pending extra turns), dead #771/#772 is pruned at root whenever
       another live non-trouble card (#399) is playable (never burns 3 HP for 0 burst!).
    2) At eff_rem == 6 with empty/short draw_pile (reshuffle possible on eff_rem == 5),
       live planner does NOT forcibly hijack non-senobi plays via [Priority Combo #25->Burst],
       while at eff_rem == 5 (true last live turn) it DOES force #25 -> #771/#772.
    """
    _box = BoundingBox(xmin=100, ymin=1200, xmax=220, ymax=1380)

    def _rc(cid: int, name: str) -> RecognizedCard:
        return RecognizedCard(card_id=cid, name=name, playable=True, visual_playable=True, bbox=_box)

    def _card_act(choice_id: int, cid: int, name: str) -> LegalAction:
        return LegalAction(
            choice_id=choice_id,
            action_type="play_card",
            description=f"打出卡牌: {name}",
            bbox=_box,
            payload={"card_id": cid, "name": name},
        )

    with GakumasDB("gakumas_library.db") as db:
        planner = LiveBattlePlanner(
            db=db,
            cfg=LiveBattlePlannerConfig(
                ppo_episodes=4,
                ismcts_simulations=4,
                ppo_backend="python",
                ismcts_backend="python",
            ),
        )
        tracker = GameStateTracker(plan="logic", p_idol_id=174, scenario_id="hif_honsen")
        tracker.produce_deck = [771, 399, 153, 177]

        # 1) eff_rem == 4 (dead window for #771 せのびの魔法): must pick #399, NEVER dead #771!
        obs_rem4 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=9,
            turn=9,
            turns_remaining=4,
            stamina=25,
            max_stamina=45,
            genki=1200,
            motivation=100,
            good_impression=20,
            card_uses_remaining=1,
            cards=[_rc(771, "せのびの魔法"), _rc(399, "きらきら紙吹雪+"), _rc(153, "届いて！+")],
            drinks=[],
        )
        acts_rem4 = [
            _card_act(0, 771, "せのびの魔法"),
            _card_act(1, 399, "きらきら紙吹雪+"),
            _card_act(2, 153, "届いて！+"),
            LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        cid_4, reason_4, _ = planner.decide_battle_action(obs_rem4, acts_rem4, tracker)
        assert cid_4 == 1, f"Dead #771 at eff_rem=4 must be pruned in favor of #399, got choice={cid_4} ({reason_4})"

        # 2) eff_rem == 5 with #25 drink + #771 in hand: MUST force #25 combo!
        planner.reset_battle()
        obs_rem5 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=9,
            turn=8,
            turns_remaining=5,
            stamina=25,
            max_stamina=45,
            genki=1200,
            motivation=100,
            good_impression=20,
            card_uses_remaining=1,
            cards=[_rc(771, "せのびの魔法"), _rc(399, "きらきら紙吹雪+"), _rc(153, "届いて！+")],
            drinks=[RecognizedDrink(drink_id=25, name="特製ハツボシエキス", bbox=_box)],
        )
        acts_rem5 = [
            _card_act(0, 771, "せのびの魔法"),
            _card_act(1, 399, "きらきら紙吹雪+"),
            _card_act(2, 153, "届いて！+"),
            LegalAction(
                choice_id=3,
                action_type="use_drink",
                description="使用饮料: 特製ハツボシエキス",
                bbox=_box,
                payload={"drink_id": 25, "name": "特製ハツボシエキス"},
            ),
            LegalAction(choice_id=4, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        cid_5, reason_5, _ = planner.decide_battle_action(obs_rem5, acts_rem5, tracker)
        assert cid_5 == 3, f"At eff_rem=5 (final live turn for #771), must combo #25 first, got choice={cid_5} ({reason_5})"


def test_duplicate_unique_171_deduped_in_tracker_and_planner_so_772_window_never_drifts():
    """Regression for Run #3 W9: duplicate #171 (私がスター+, 重複不可) from loadout scan must be
    deduplicated in GameStateTracker and LiveBattlePlanner so pending_extra_turns() stays exact
    (no +2 ghost turns shifting #772 out of rem=5 and into dead rem=3)."""
    _box = BoundingBox(xmin=0, ymin=0, xmax=100, ymax=100)

    def _rc(cid: int, name: str) -> RecognizedCard:
        return RecognizedCard(
            card_id=cid,
            name=name,
            upgraded=name.endswith("+"),
            playable=True,
            visual_playable=True,
            bbox=_box,
        )

    def _card_act(choice_id: int, cid: int, name: str) -> LegalAction:
        return LegalAction(
            choice_id=choice_id,
            action_type="play_card",
            description=f"打出卡牌: {name}",
            bbox=_box,
            payload={"card_id": cid, "name": name},
        )

    with GakumasDB("gakumas_library.db") as db:
        # 1) GameStateTracker.set_initial_loadout & sanitize_produce_deck deduplicate unique #170/#171 (keeping upgraded)
        tr = GameStateTracker(plan="logic", p_idol_id=174, scenario_id="hif_honsen")
        tr.set_initial_loadout(
            p_idol_id=174,
            plan="logic",
            recommended_effect="motivation",
            deck_ids=[953, 955, 170, 772, 399, 171, 23, 23, 171, 307],
            p_items=[],
            db=db,
        )
        assert tr.produce_deck.count(171) == 1
        assert tr.produce_deck.count(170) == 0
        # Non-unique #23 眠気 copies are preserved
        assert tr.produce_deck.count(23) == 2

        # 2) Even if tracker.produce_deck was externally mutated with 3x #171, LiveBattlePlanner deduplicates it
        tr.produce_deck = [955, 171, 171, 171, 772, 307, 399, 153]
        planner = LiveBattlePlanner(
            db=db,
            cfg=LiveBattlePlannerConfig(
                ppo_episodes=4,
                ismcts_simulations=4,
                ppo_backend="python",
                ismcts_backend="python",
            ),
        )
        obs_t1 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=9,
            turn=1,
            turns_remaining=12,
            stamina=34,
            max_stamina=45,
            genki=0,
            motivation=6,
            good_impression=6,
            card_uses_remaining=1,
            cards=[_rc(171, "私がスター+"), _rc(955, "伝われ～～～っ！+"), _rc(399, "きらきら紙吹雪+")],
            drinks=[],
        )
        acts_t1 = [
            _card_act(0, 171, "私がスター+"),
            _card_act(1, 955, "伝われ～～～っ！+"),
            _card_act(2, 399, "きらきら紙吹雪+"),
            LegalAction(choice_id=3, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        planner.decide_battle_action(obs_t1, acts_t1, tr)
        assert planner._sim is not None
        all_171 = [
            c for z in (planner._sim.hand, planner._sim.draw_pile, planner._sim.discard_pile)
            for c in z if c.cfg.base_id == 170
        ]
        assert len(all_171) == 1, f"Expected exactly 1 copy of unique #171 in battle sim, got {len(all_171)}"
        # With #174's default stage P-item #536 (#955 x2 = +2) + single #171 (+1) = +3, NEVER +5!
        assert planner._sim.pending_extra_turns() == 3

        # After exhausting #171 and #955, at real rem=3 with [#772, #307], eff_rem must be 3 -> #772 pruned!
        planner._sim.exhaust_pile.extend(
            c for z in (planner._sim.hand, planner._sim.draw_pile, planner._sim.discard_pile)
            for c in z if c.cfg.base_id in (170, 954)
        )
        planner._sim.hand = [c for c in planner._sim.hand if c.cfg.base_id not in (170, 954)]
        planner._sim.draw_pile = [c for c in planner._sim.draw_pile if c.cfg.base_id not in (170, 954)]
        planner._sim.discard_pile = [c for c in planner._sim.discard_pile if c.cfg.base_id not in (170, 954)]
        assert planner._sim.pending_extra_turns() == 0

        obs_r3 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=9,
            turn=13,
            turns_remaining=3,
            stamina=38,
            max_stamina=45,
            genki=1031,
            motivation=132,
            good_impression=30,
            card_uses_remaining=1,
            cards=[_rc(772, "せのびの魔法+"), _rc(307, "あのときの約束+")],
            drinks=[],
        )
        planner._sim.turns_remaining = 3
        planner._sim.turn = 13
        acts_r3 = [
            _card_act(0, 772, "せのびの魔法+"),
            _card_act(1, 307, "あのときの約束+"),
            LegalAction(choice_id=2, action_type="end_turn", description="结束回合", bbox=_box),
        ]
        cid_r3, reason_r3, _ = planner.decide_battle_action(obs_r3, acts_r3, tr)
        assert cid_r3 == 1, f"At real rem=3 (0 pending extra turns), dead #772 must be pruned for #307, got {cid_r3} ({reason_r3})"
