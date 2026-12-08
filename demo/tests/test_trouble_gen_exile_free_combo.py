"""Regression tests for Free Trouble-Generator -> Trouble-Exiler combo ordering.

Verifies that when draw_pile and discard_pile contain 0 `#23 眠気` and hand holds both:
- a free-action trouble-generating card (`#711 冒険心+`, `#713 気まぐれハート+`, Sense `#705/#707`, etc.), and
- an unused deck/discard trouble-exiling card (e.g. `#297 止められない想い+[mem:exile]`,
  `#299 オトメゴコロ+[mem:exile]`, `#585 夏夜に咲く思い出+`, `#105[mem:exile]`),

the simulator, action mask, ISMCTS, and LiveBattlePlanner play the trouble-generator FIRST
and immediately exile the newly generated `眠気` SECOND for a free penalty-less extra action.
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import numpy as np

from demo.core.db import GakumasDB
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
from demo.sim.live_battle_planner import LiveBattlePlanner, LiveBattlePlannerConfig
from demo.sim.rl_env import GakumasActionCodec, GakumasFeatureEncoder


def _build_battle_sim(
    db: GakumasDB,
    deck: Sequence[CardConfig],
    *,
    plan: str = "logic",
    p_idol_id: int = 31,
    total_turns: int = 12,
    turn: int = 2,
    stamina: int = 36,
    genki: int = 10,
    gi: int = 6,
    mot: int = 6,
    conc: int = 6,
    gc: int = 6,
    card_uses: int = 1,
    hand_specs: Sequence[Tuple[int, bool]],
    draw_ids: Sequence[int],
    discard_ids: Sequence[int] = (),
    exhaust_ids: Sequence[int] = (),
) -> Tuple[HeadlessBattleSimulator, GakumasActionCodec, GakumasFeatureEncoder]:
    bcfg = BattleConfig(
        scenario_id="hif_honsen",
        stage_name="HIF",
        p_idol_id=p_idol_id,
        idol_name="TestIdol",
        plan=plan,
        idol_stats={"Vo": 1500, "Da": 1500, "Vi": 1500},
        initial_stamina=44,
        max_stamina=44,
        total_turns=total_turns,
        turn_schedule=[TurnMultiplierSpec("Vo", 40.0) for _ in range(total_turns)],
        deck=list(deck),
        drinks=[],
        p_items=[],
    )
    sim = HeadlessBattleSimulator(bcfg, db=db, seed=42, record_logs=False)
    sim.turn = turn
    sim.turns_elapsed = max(0, turn - 1)
    sim.turns_remaining = max(1, total_turns - turn + 1)
    sim.stamina = stamina
    sim.genki = genki
    sim.card_uses_remaining = card_uses
    sim.buffs["goodImpressionTurns"] = gi
    sim.buffs["motivation"] = mot
    sim.buffs["concentration"] = conc
    sim.buffs["goodConditionTurns"] = gc

    used: set[int] = set()

    def _take(cid: int, exiles: Optional[bool] = None) -> CardInstance:
        inst = next(
            c
            for c in sim._all_instances.values()
            if c.uid not in used
            and c.cfg.card_id == cid
            and (exiles is None or bool(c.cfg.exiles_trouble_on_play) == exiles)
        )
        used.add(inst.uid)
        return inst

    sim.hand = [_take(cid, ex) for cid, ex in hand_specs]
    sim.draw_pile = [_take(cid) for cid in draw_ids]
    sim.discard_pile = [_take(cid) for cid in discard_ids]
    sim.exhaust_pile = [_take(cid) for cid in exhaust_ids]

    codec = GakumasActionCodec(bcfg, db=db)
    encoder = GakumasFeatureEncoder(codec)
    return sim, codec, encoder


def test_logic_711_and_713_play_before_297_mem_exile_when_deck_has_no_trouble():
    with GakumasDB("gakumas_library.db") as db:
        for gen_cid in (711, 713):
            for uses in (1, 2):
                for turn_val in (2, 7):
                    c_gen = _make_card_config(db, gen_cid)
                    c_297 = _make_card_config(db, 297, exiles_trouble_on_play=True)
                    c_127 = _make_card_config(db, 127)
                    c_35a = _make_card_config(db, 35)
                    c_35b = _make_card_config(db, 35)
                    deck = [c_gen, c_297, c_127, c_35a, c_35b]
                    sim, codec, encoder = _build_battle_sim(
                        db,
                        deck,
                        turn=turn_val,
                        card_uses=uses,
                        hand_specs=[(297, True), (gen_cid, False), (127, False)],
                        draw_ids=[35, 35],
                    )
                    aid_gen = codec.card_slot_index(c_gen)
                    aid_297 = codec.card_slot_index(c_297)

                    assert sim.has_trouble_in_deck_or_discard() is False
                    assert sim.is_safe_dominating_free_card(sim.hand[1]) is True
                    assert sim.is_safe_dominating_free_card(sim.hand[0]) is False
                    assert sim.should_defer_exiler_for_free_trouble_generator(sim.hand[0]) is True

                    # Step 1: ISMCTS selects #711 / #713 FIRST (not #297[mem:exile])
                    agent = ISMCTSAgent(codec, encoder, net=None, cfg=ISMCTSConfig(num_simulations=24))
                    chosen_1, _ = agent.select_action(sim, random.Random(101))
                    assert chosen_1 == aid_gen, f"Expected #{gen_cid} before #297 (uses={uses}, turn={turn_val}), got {codec.action_name(chosen_1)}"

                    # Execute Step 1 -> #23 眠気 lands in draw_pile, card_uses_remaining unchanged!
                    kind_1, idx_1 = codec.resolve_action(sim, chosen_1)
                    sim.step(kind_1, idx_1)
                    assert sim.card_uses_remaining == uses
                    assert sim.has_trouble_in_deck_or_discard() is True
                    assert any(c.cfg.card_id == 23 for c in sim.draw_pile)

                    # Step 2: Now #297[mem:exile] is no longer deferred and immediately exiles the new #23 眠気!
                    chosen_2, _ = agent.select_action(sim, random.Random(102))
                    assert chosen_2 == aid_297, f"Expected #297 right after #{gen_cid}, got {codec.action_name(chosen_2)}"
                    kind_2, idx_2 = codec.resolve_action(sim, chosen_2)
                    sim.step(kind_2, idx_2)
                    assert sim.card_uses_remaining == uses
                    assert sim.has_active_troubles() is False
                    assert any(c.cfg.card_id == 23 for c in sim.exhaust_pile)


def test_logic_711_and_713_play_before_585_dsl_exiler_when_deck_has_no_trouble():
    with GakumasDB("gakumas_library.db") as db:
        for gen_cid in (711, 713):
            c_gen = _make_card_config(db, gen_cid)
            c_585 = _make_card_config(db, 585)
            c_127 = _make_card_config(db, 127)
            deck = [c_gen, c_585, c_127, _make_card_config(db, 35), _make_card_config(db, 35)]
            sim, codec, encoder = _build_battle_sim(
                db,
                deck,
                turn=3,
                card_uses=1,
                hand_specs=[(585, False), (gen_cid, False), (127, False)],
                draw_ids=[35, 35],
            )
            aid_gen = codec.card_slot_index(c_gen)
            aid_585 = codec.card_slot_index(c_585)

            agent = ISMCTSAgent(codec, encoder, net=None, cfg=ISMCTSConfig(num_simulations=24))
            chosen_1, _ = agent.select_action(sim, random.Random(201))
            assert chosen_1 == aid_gen

            k1, i1 = codec.resolve_action(sim, chosen_1)
            sim.step(k1, i1)
            assert sim.has_trouble_in_deck_or_discard() is True

            chosen_2, _ = agent.select_action(sim, random.Random(202))
            assert chosen_2 == aid_585

            k2, i2 = codec.resolve_action(sim, chosen_2)
            sim.step(k2, i2)
            assert sim.has_active_troubles() is False
            assert any(c.cfg.card_id == 23 for c in sim.exhaust_pile)
            assert sim.card_uses_remaining == 1


def test_713_unlocks_299_mem_exile_from_zero_motivation():
    with GakumasDB("gakumas_library.db") as db:
        c_713 = _make_card_config(db, 713)
        c_299 = _make_card_config(db, 299, exiles_trouble_on_play=True)
        c_127 = _make_card_config(db, 127)
        deck = [c_713, c_299, c_127, _make_card_config(db, 35), _make_card_config(db, 35)]
        sim, codec, encoder = _build_battle_sim(
            db,
            deck,
            turn=2,
            mot=0,
            card_uses=1,
            hand_specs=[(299, True), (713, False), (127, False)],
            draw_ids=[35, 35],
        )
        aid_713 = codec.card_slot_index(c_713)
        aid_299 = codec.card_slot_index(c_299)

        # #299 costs motivation-=3 so it is initially unplayable, yet #713 grants motivation+=6!
        assert sim.can_play_card(sim.hand[0]) is False
        assert sim.is_safe_dominating_free_card(sim.hand[1]) is True

        agent = ISMCTSAgent(codec, encoder, net=None, cfg=ISMCTSConfig(num_simulations=24))
        chosen_1, _ = agent.select_action(sim, random.Random(301))
        assert chosen_1 == aid_713
        k1, i1 = codec.resolve_action(sim, chosen_1)
        sim.step(k1, i1)
        assert sim.buffs["motivation"] >= 6
        assert sim.has_trouble_in_deck_or_discard() is True

        chosen_2, _ = agent.select_action(sim, random.Random(302))
        assert chosen_2 == aid_299
        k2, i2 = codec.resolve_action(sim, chosen_2)
        sim.step(k2, i2)
        assert sim.has_active_troubles() is False


def test_sense_705_and_707_pair_with_free_memory_exiler():
    with GakumasDB("gakumas_library.db") as db:
        for gen_cid in (705, 707):
            c_gen = _make_card_config(db, gen_cid)
            c_585 = _make_card_config(db, 585)
            c_14 = _make_card_config(db, 14)
            deck = [c_gen, c_585, c_14, _make_card_config(db, 14), _make_card_config(db, 14)]
            sim, codec, encoder = _build_battle_sim(
                db,
                deck,
                plan="sense",
                p_idol_id=1,
                turn=2,
                hand_specs=[(585, False), (gen_cid, False), (14, False)],
                draw_ids=[14, 14],
            )
            aid_gen = codec.card_slot_index(c_gen)
            aid_585 = codec.card_slot_index(c_585)

            agent = ISMCTSAgent(codec, encoder, net=None, cfg=ISMCTSConfig(num_simulations=24))
            chosen_1, _ = agent.select_action(sim, random.Random(401))
            assert chosen_1 == aid_gen
            k1, i1 = codec.resolve_action(sim, chosen_1)
            sim.step(k1, i1)

            chosen_2, _ = agent.select_action(sim, random.Random(402))
            assert chosen_2 == aid_585


def test_two_generators_one_exiler_only_forces_one_pair():
    with GakumasDB("gakumas_library.db") as db:
        c_711 = _make_card_config(db, 711)
        c_713 = _make_card_config(db, 713)
        c_297 = _make_card_config(db, 297, exiles_trouble_on_play=True)
        c_127 = _make_card_config(db, 127)
        deck = [c_711, c_713, c_297, c_127, _make_card_config(db, 35), _make_card_config(db, 35)]
        sim, codec, encoder = _build_battle_sim(
            db,
            deck,
            turn=2,
            hand_specs=[(297, True), (711, False), (713, False), (127, False)],
            draw_ids=[35, 35],
        )
        aid_711 = codec.card_slot_index(c_711)
        aid_713 = codec.card_slot_index(c_713)
        aid_297 = codec.card_slot_index(c_297)

        agent = ISMCTSAgent(codec, encoder, net=None, cfg=ISMCTSConfig(num_simulations=24))
        chosen_1, _ = agent.select_action(sim, random.Random(501))
        assert chosen_1 in (aid_711, aid_713)
        k1, i1 = codec.resolve_action(sim, chosen_1)
        sim.step(k1, i1)

        # Now draw_pile has 1 trouble -> remaining generator is NOT dominating; #297 plays immediately!
        chosen_2, _ = agent.select_action(sim, random.Random(502))
        assert chosen_2 == aid_297
        k2, i2 = codec.resolve_action(sim, chosen_2)
        sim.step(k2, i2)

        # After #297 exhausted, the remaining generator has NO exiler partner -> not forced as dominating free card
        rem_gen = next(c for c in sim.hand if c.cfg.card_id in (711, 713))
        assert sim.is_safe_dominating_free_card(rem_gen) is False


def test_negative_guards_existing_trouble_low_stamina_and_trouble_synergy():
    with GakumasDB("gakumas_library.db") as db:
        c_711 = _make_card_config(db, 711)
        c_297 = _make_card_config(db, 297, exiles_trouble_on_play=True)
        c_127 = _make_card_config(db, 127)
        c_23 = _make_card_config(db, 23)
        c_427 = _make_card_config(db, 427)

        # Guard 1: Deck ALREADY has #23 眠気 -> play #297 FIRST (clear deck before #711 draws!)
        deck_t = [c_711, c_297, c_127, c_23, _make_card_config(db, 35)]
        sim_t, codec_t, enc_t = _build_battle_sim(
            db,
            deck_t,
            turn=2,
            hand_specs=[(297, True), (711, False), (127, False)],
            draw_ids=[23, 35],
        )
        assert sim_t.has_trouble_in_deck_or_discard() is True
        assert sim_t.is_safe_dominating_free_card(sim_t.hand[0]) is True
        assert sim_t.is_safe_dominating_free_card(sim_t.hand[1]) is False
        agent_t = ISMCTSAgent(codec_t, enc_t, net=None, cfg=ISMCTSConfig(num_simulations=24))
        chosen_t, _ = agent_t.select_action(sim_t, random.Random(601))
        assert chosen_t == codec_t.card_slot_index(c_297)

        # Guard 2: Tight stamina (stamina=5, genki=0 -> #711 cost-=2 leaves stamina=3 < 4 for #297!)
        deck_hp = [c_711, c_297, c_127, _make_card_config(db, 35)]
        sim_hp, _, _ = _build_battle_sim(
            db,
            deck_hp,
            turn=2,
            stamina=5,
            genki=0,
            hand_specs=[(297, True), (711, False), (127, False)],
            draw_ids=[35],
        )
        assert sim_hp.can_pair_free_trouble_gen_with_exiler(sim_hp.hand[1], sim_hp.hand[0], require_free_exiler=True) is False
        assert sim_hp.is_safe_dominating_free_card(sim_hp.hand[1]) is False
        assert sim_hp.should_defer_exiler_for_free_trouble_generator(sim_hp.hand[0]) is False

        # Guard 3: Unexhausted #427 キセキの魔法+ preserves troubles -> no pairing/deferral
        deck_syn = [c_711, c_297, c_427, _make_card_config(db, 35)]
        sim_syn, _, _ = _build_battle_sim(
            db,
            deck_syn,
            turn=2,
            hand_specs=[(297, True), (711, False)],
            draw_ids=[427, 35],
        )
        assert sim_syn.should_preserve_active_troubles() is True
        assert sim_syn.is_safe_dominating_free_card(sim_syn.hand[1]) is False
        assert sim_syn.should_defer_exiler_for_free_trouble_generator(sim_syn.hand[0]) is False


def test_unpruned_priors_rank_generator_above_deferred_exiler():
    with GakumasDB("gakumas_library.db") as db:
        c_711 = _make_card_config(db, 711)
        c_297 = _make_card_config(db, 297, exiles_trouble_on_play=True)
        c_127 = _make_card_config(db, 127)
        deck = [c_711, c_297, c_127, _make_card_config(db, 35)]
        sim, codec, encoder = _build_battle_sim(
            db,
            deck,
            turn=2,
            hand_specs=[(297, True), (711, False), (127, False)],
            draw_ids=[35],
        )
        aid_711 = codec.card_slot_index(c_711)
        aid_297 = codec.card_slot_index(c_297)

        class _BiasedNet:
            def predict_single(self, _obs: np.ndarray, mask: np.ndarray):
                probs = np.zeros(codec.num_actions, dtype=np.float64)
                probs[aid_297] = 0.80
                probs[aid_711] = 0.10
                probs[codec.card_slot_index(c_127)] = 0.08
                probs[codec.end_turn_action_id] = 0.02
                probs[~mask] = 0.0
                return probs, 0.0

        agent = ISMCTSAgent(
            codec,
            encoder,
            net=_BiasedNet(),  # type: ignore[arg-type]
            cfg=ISMCTSConfig(num_simulations=8, prune_dominated_free_actions=False),
        )
        mask, action_map = codec.legal_mask_and_map(sim, prune_dominated=False)
        priors, _ = agent._priors_and_value(
            encoder.encode(sim),
            mask,
            list(action_map.keys()),
            sim=sim,
            action_map=action_map,
        )
        assert priors[aid_711] > priors[aid_297] * 3.5


def test_live_battle_planner_selects_711_before_297_mem_exile():
    with GakumasDB("gakumas_library.db") as db:
        c_711 = _make_card_config(db, 711)
        c_297 = _make_card_config(db, 297, exiles_trouble_on_play=True)
        c_127 = _make_card_config(db, 127)
        deck = [c_711, c_297, c_127, _make_card_config(db, 35), _make_card_config(db, 35)]
        sim, codec, encoder = _build_battle_sim(
            db,
            deck,
            turn=2,
            hand_specs=[(297, True), (711, False), (127, False)],
            draw_ids=[35, 35],
        )

        planner = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig(ismcts_backend="python"))
        planner._sim = sim
        planner._codec = codec
        planner._encoder = encoder
        planner._net = None
        planner._ismcts = ISMCTSAgent(codec, encoder, net=None, cfg=ISMCTSConfig(num_simulations=24))
        planner._battle_cfg = sim.config
        planner._trained_signature = "test"
        planner._card_memory_hooks = {297: {"exiles_trouble_on_play": True}}

        box = BoundingBox(xmin=0, ymin=0, xmax=100, ymax=100)
        act_297 = LegalAction(choice_id=0, action_type="play_card", description="#297 止められない想い+", bbox=box, payload={"card_id": 297})
        act_711 = LegalAction(choice_id=1, action_type="play_card", description="#711 冒険心+", bbox=box, payload={"card_id": 711})
        act_127 = LegalAction(choice_id=2, action_type="play_card", description="#127 アイドル魂+", bbox=box, payload={"card_id": 127})
        act_end = LegalAction(choice_id=3, action_type="end_turn", description="SKIP", bbox=box, payload={})

        assert planner._early_card_priority_tier(act_711) == 2
        assert planner._early_card_priority_tier(act_297) == 0

        obs = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            turn=2,
            turns_remaining=11,
            stamina=36,
            max_stamina=44,
            genki=10,
            score=0,
            buffs={"goodImpressionTurns": 6, "motivation": 6},
            cards=[
                RecognizedCard(slot_index=0, card_id=297, name="止められない想い+", playable=True, bbox=box),
                RecognizedCard(slot_index=1, card_id=711, name="冒険心+", playable=True, bbox=box),
                RecognizedCard(slot_index=2, card_id=127, name="アイドル魂+", playable=True, bbox=box),
            ],
            drinks=[],
        )

        # Call select_action through planner's live decision path with sync bypassed via already-aligned sim
        planner._sync_sim_to_observation = lambda *_a, **_kw: None  # type: ignore[method-assign]
        choice_id, _reason, _dbg = planner.decide_battle_action(
            obs,
            [act_297, act_711, act_127, act_end],
        )
        assert choice_id == 1, f"Expected LiveBattlePlanner to pick #711 (choice_id=1) before #297, got choice_id={choice_id}"
