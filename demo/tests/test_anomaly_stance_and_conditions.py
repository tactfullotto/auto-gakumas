"""
Regression tests for Anomaly stance, counter conditions, cost plumbing,
visual playability reconciliation, and read-only DB fallback descriptions.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from demo.core.db import GakumasDB
from demo.core.prompt import PromptBuilder
from demo.core.rules import (
    evaluate_single_condition,
    inspect_card_cost_and_conditions,
)
from demo.core.tracker import GameStateTracker
from demo.schemas import BoundingBox, RecognizedCard, ScreenObservation
from demo.sim.live_battle_planner import LiveBattlePlanner, LiveBattlePlannerConfig


_BOX = BoundingBox(xmin=100, ymin=1180, xmax=260, ymax=1450)


def _make_card(
    db: GakumasDB,
    cid: int,
    *,
    visual_playable: Optional[bool] = None,
) -> RecognizedCard:
    row = db.get_card_by_id(cid)
    assert row is not None, f"Card #{cid} missing from DB"
    return RecognizedCard(
        card_id=cid,
        name=str(row["name"]),
        upgraded=bool(row.get("upgraded")),
        playable=True,
        visual_playable=visual_playable,
        bbox=_BOX,
        type=str(row.get("type") or "active"),
        rarity=str(row.get("rarity") or "R"),
    )


def _play_ids(actions) -> List[int]:
    return [
        int((a.payload or {}).get("card_id") or 0)
        for a in actions
        if a.action_type == "play_card"
    ]


def test_db_fallback_descriptions_935_758_833():
    """#935 恩に報いる一番星 (plus #758, #833) return non-empty read-only fallback descriptions."""
    with GakumasDB("gakumas_library.db") as db:
        row_935 = db.get_card_by_id(935)
        assert row_935 is not None
        desc_935 = str(row_935.get("description") or "")
        assert "スキルカード使用数追加+1" in desc_935
        assert "パラメータ上昇回数増加+1" in desc_935
        assert "重複不可 レッスン中1回" in desc_935

        anom_cards = {int(r["id"]): r for r in db.get_cards_for_plan("anomaly")}
        assert 935 in anom_cards
        assert "重複不可 レッスン中1回" in str(anom_cards[935].get("description") or "")

        row_758 = db.get_card_by_id(758)
        assert row_758 is not None and "元気の130%" in str(row_758.get("description") or "")

        row_833 = db.get_card_by_id(833)
        assert row_833 is not None and "好印象+4" in str(row_833.get("description") or "")


def test_rules_is_preservation_leisure_and_stance_not_clobbered_by_buffs():
    """evaluate_single_condition('isPreservation') accepts leisure, and buffs['stance']=None cannot clobber stance."""
    ok_l, reason_l = evaluate_single_condition("isPreservation", {"stance": "leisure"})
    assert ok_l is True and reason_l == ""

    with GakumasDB("gakumas_library.db") as db:
        row_721 = db.get_card_by_id(721)  # スーパーノヴァ (if:stance==strength2)
        assert row_721 is not None
        insp = inspect_card_cost_and_conditions(
            card=row_721,
            stamina=20,
            genki=0,
            buffs={"stance": None},  # type: ignore[dict-item]
            card_uses_remaining=1,
            used_limit_cards=set(),
            stance="strength2",
        )
        assert insp["playable"] is True


def test_all_18_flagged_anomaly_cards_exact_plumbing_positive_and_negative():
    """All 18 cards from the audit resolve accurately in PromptBuilder via obs.stance, plan, and tracker counters."""
    with GakumasDB("gakumas_library.db") as db:
        pb = PromptBuilder(db)

        # (card_id, ok_stance, ok_buffs, ok_tracker_counters, bad_stance, bad_buffs)
        cases = [
            (466, "fullPower", {}, {}, "none", {}),
            (406, "fullPower", {}, {}, "preservation", {}),
            (628, "preservation", {}, {}, "none", {}),
            (628, "leisure", {}, {}, "strength", {}),
            (721, "strength2", {}, {}, "strength", {}),
            (404, "strength", {}, {}, "none", {}),
            (480, "strength", {}, {"full_power_times": 1}, "strength", {}),
            (727, "strength", {}, {"preservation_times": 2, "strength_times": 2}, "strength", {}),
            (849, "preservation", {}, {"preservation_times": 2}, "preservation", {}),
            (436, "leisure", {}, {}, "none", {}),  # stamina=8: leisure 0-cost ok, none 10-cost unaffordable
            (430, "preservation", {}, {}, "none", {}),
            (498, "leisure", {}, {}, "strength", {}),
            (514, "preservation2", {}, {}, "none", {}),
            (576, "strength", {}, {}, "preservation", {}),
            (656, "preservation", {}, {"preservation_times": 2, "strength_times": 1}, "preservation", {}),
            (779, "none", {"fullPowerCharge": 4}, {"cumulative_full_power_charge": 5}, "none", {"fullPowerCharge": 4}),
            (788, "preservation", {}, {}, "none", {}),
            (855, "none", {}, {"cumulative_full_power_charge": 10}, "none", {}),
            (911, "none", {"fullPowerCharge": 2}, {"cumulative_full_power_charge": 10}, "none", {"fullPowerCharge": 2}),
        ]

        for cid, ok_st, ok_buffs, ok_tr, bad_st, bad_buffs in cases:
            stamina_v = 8 if cid == 436 else 25
            tr_ok = GameStateTracker(plan="anomaly")
            tr_ok.in_battle = True
            for attr, val in ok_tr.items():
                setattr(tr_ok, attr, val)

            obs_ok = ScreenObservation(
                scene_type="battle_turn",
                plan="anomaly",
                turn=4,
                turns_remaining=6,
                stamina=stamina_v,
                max_stamina=30,
                genki=0,
                buffs=dict(ok_buffs),
                stance=ok_st,
                cards=[_make_card(db, cid, visual_playable=None)],
            )
            acts_ok = pb.generate_legal_actions_and_update_obs(obs_ok, tr_ok)
            assert cid in _play_ids(acts_ok), (
                f"Card #{cid} should be playable under stance={ok_st}, buffs={ok_buffs}, tr={ok_tr}; "
                f"got reason={obs_ok.cards[0].reason}"
            )

            # Negative check: unmet condition/cost with visual_playable=None must be rejected
            tr_bad = GameStateTracker(plan="anomaly")
            tr_bad.in_battle = True
            obs_bad = ScreenObservation(
                scene_type="battle_turn",
                plan="anomaly",
                turn=4,
                turns_remaining=6,
                stamina=stamina_v,
                max_stamina=30,
                genki=0,
                buffs=dict(bad_buffs),
                stance=bad_st,
                cards=[_make_card(db, cid, visual_playable=None)],
            )
            acts_bad = pb.generate_legal_actions_and_update_obs(obs_bad, tr_bad)
            assert cid not in _play_ids(acts_bad), (
                f"Card #{cid} should NOT be playable under stance={bad_st}, buffs={bad_buffs}, empty counters"
            )

            # Negative check with visual_playable=False must stay rejected even when state satisfies
            obs_dim = obs_ok.model_copy(
                update={"cards": [_make_card(db, cid, visual_playable=False)]}
            )
            acts_dim = pb.generate_legal_actions_and_update_obs(obs_dim, tr_ok)
            assert cid not in _play_ids(acts_dim), f"Dimmed card #{cid} must never be playable"


def test_anomaly_stance_cost_multipliers_and_preplay_gate_on_neutral_cards():
    """PromptBuilder applies 0x/0.25x/0.5x/2x stance cost scaling, strength2 +1 HP, and Anomaly pre-play gate on free cards."""
    with GakumasDB("gakumas_library.db") as db:
        pb = PromptBuilder(db)
        tr = GameStateTracker(plan="anomaly")
        tr.in_battle = True

        # #436 クライマックス (cost-=10) across stances
        expected_costs = {
            "none": (10, 10),
            "preservation": (5, 5),
            "preservation2": (3, 3),  # ceil(10 * 0.25) = 3
            "leisure": (0, 0),
            "strength": (20, 20),
            "strength2": (20, 21),  # 20 cost + 1 post-play fixed HP
        }
        for st, (exp_eff, exp_hp) in expected_costs.items():
            obs = ScreenObservation(
                scene_type="battle_turn",
                plan="anomaly",
                stamina=30,
                max_stamina=35,
                genki=0,
                stance=st,
                cards=[_make_card(db, 436, visual_playable=None)],
            )
            pb.generate_legal_actions_and_update_obs(obs, tr)
            assert obs.cards[0].effective_cost == exp_eff, f"stance={st}: expected eff={exp_eff}, got {obs.cards[0].effective_cost}"
            assert obs.cards[0].hp_loss == exp_hp, f"stance={st}: expected hp_loss={exp_hp}, got {obs.cards[0].hp_loss}"

        # Neutral ('free') card #1 アピールの基本 (cost-=1 -> in strength = 2) under Anomaly nullifyCostCards=1:
        # With stamina=2, genki=0, unnullified gate_hp_cost=2 -> stamina <= gate_hp_cost -> unplayable on Anomaly!
        obs_neut = ScreenObservation(
            scene_type="battle_turn",
            plan="anomaly",
            stamina=2,
            max_stamina=30,
            genki=0,
            buffs={"nullifyCostCards": 1},
            stance="strength",
            cards=[_make_card(db, 1, visual_playable=None)],
        )
        acts_neut = pb.generate_legal_actions_and_update_obs(obs_neut, tr)
        assert 1 not in _play_ids(acts_neut)

        # Anomaly doubleBuffCostTurns=+N additive check via PromptBuilder (#911 fullPowerCharge-=2 with dbc=2 needs 4)
        tr.cumulative_full_power_charge = 10
        obs_dbc_no = ScreenObservation(
            scene_type="battle_turn",
            plan="anomaly",
            stamina=20,
            max_stamina=30,
            buffs={"fullPowerCharge": 3, "doubleBuffCostTurns": 2},
            stance="none",
            cards=[_make_card(db, 911, visual_playable=None)],
        )
        assert 911 not in _play_ids(pb.generate_legal_actions_and_update_obs(obs_dbc_no, tr))
        obs_dbc_ok = obs_dbc_no.model_copy(
            update={
                "buffs": {"fullPowerCharge": 4, "doubleBuffCostTurns": 2},
                "cards": [_make_card(db, 911, visual_playable=None)],
            }
        )
        assert 911 in _play_ids(pb.generate_legal_actions_and_update_obs(obs_dbc_ok, tr))


def test_prompt_builder_customizations_relax_conditions_and_costs():
    """Customized #87 (preservationTimes>=1), #29 (cost-= -2), and #35 (fullPowerCharge-= -1) are respected in PromptBuilder."""
    with GakumasDB("gakumas_library.db") as db:
        pb = PromptBuilder(db)
        tr = GameStateTracker(plan="anomaly")
        tr.in_battle = True
        tr.preservation_times = 1
        tr.cumulative_full_power_charge = 10
        tr.card_customizations = {
            849: {"levels": {"87": 1}},  # preservationTimes>=2 -> >=1
            436: {"levels": {"29": 2}},  # cost-=10 -> cost-=6
            911: {"levels": {"35": 1}},  # fullPowerCharge-=2 -> fullPowerCharge-=1
        }
        obs = ScreenObservation(
            scene_type="battle_turn",
            plan="anomaly",
            stamina=8,
            max_stamina=30,
            genki=0,
            buffs={"fullPowerCharge": 1},
            stance="none",
            cards=[
                _make_card(db, 849, visual_playable=None),
                _make_card(db, 436, visual_playable=None),
                _make_card(db, 911, visual_playable=None),
            ],
        )
        acts = pb.generate_legal_actions_and_update_obs(obs, tr)
        pids = _play_ids(acts)
        assert 849 in pids
        assert 436 in pids and obs.cards[1].effective_cost == 6
        assert 911 in pids and obs.cards[2].effective_cost == 1


def test_visual_playable_recovery_in_prompt_and_live_battle_planner():
    """When attaching mid-battle (uninitialized counters or occluded stance), visual_playable=True recovers in BOTH PromptBuilder and LiveBattlePlanner."""
    with GakumasDB("gakumas_library.db") as db:
        pb = PromptBuilder(db)

        # Mid-battle attach: tracker has 0 counters, obs.stance is "none" (occluded), but #466 (isFullPower) & #727 (stanceChangedTimes>=4) are lit up!
        tr = GameStateTracker(plan="anomaly", p_idol_id=65, scenario_id="hif_honsen")
        tr.set_initial_loadout(
            p_idol_id=65,
            plan="anomaly",
            recommended_effect="fullPower",
            deck_ids=[466, 727, 480, 404, 418, 436],
            p_items=[],
            db=db,
        )
        obs = ScreenObservation(
            scene_type="battle_turn",
            plan="anomaly",
            scenario_id="hif_honsen",
            week=7,
            turn=6,
            turns_remaining=4,
            stamina=20,
            max_stamina=35,
            genki=0,
            buffs={},
            stance="none",
            cards=[
                _make_card(db, 466, visual_playable=True),
                _make_card(db, 727, visual_playable=True),
            ],
            drinks=[],
            options=[{"choice_id": 0, "name": "SKIP", "action_type": "end_turn"}],
        )
        acts = pb.generate_legal_actions_and_update_obs(obs, tr)
        assert 466 in _play_ids(acts)
        assert 727 in _play_ids(acts)

        # Idempotency check: calling generate_legal_actions_and_update_obs again keeps obs.buffs unmutated and output identical
        dump1 = obs.model_dump()
        acts2 = pb.generate_legal_actions_and_update_obs(obs, tr)
        assert obs.model_dump() == dump1
        assert [a.model_dump() for a in acts2] == [a.model_dump() for a in acts]
        assert obs.buffs == {}

        planner = LiveBattlePlanner(
            db=db,
            cfg=LiveBattlePlannerConfig(ppo_hidden_dim=32, ppo_episodes=8, ismcts_simulations=4),
        )
        try:
            cid, _reason, _stats = planner.decide_battle_action(obs, acts, tracker=tr)
            assert planner._sim is not None
            assert planner._sim.stance == "fullPower"
            assert planner._sim.full_power_times >= 1
            assert planner._sim.stance_changed_times >= 4
            for inst in planner._sim.hand:
                assert planner._sim.can_play_card(inst), f"sim.can_play_card failed for #{inst.cfg.card_id}"
            chosen = next(a for a in acts if a.choice_id == cid)
            assert chosen.action_type == "play_card"
            assert chosen.payload.get("card_id") in (466, 727)
        finally:
            planner.close()


def test_multiturn_tracker_and_planner_sync_no_double_count():
    """Multi-turn record_card_play + notify_action_executed + reconcile_live_battle_state syncs counters without double-counting."""
    with GakumasDB("gakumas_library.db") as db:
        pb = PromptBuilder(db)
        tr = GameStateTracker(plan="anomaly", p_idol_id=144, scenario_id="hif_honsen")
        tr.set_initial_loadout(
            p_idol_id=144,
            plan="anomaly",
            recommended_effect="fullPower",
            deck_ids=[418, 436, 480, 449, 449, 449],
            p_items=[],
            db=db,
        )
        tr.start_new_battle(db=db)

        planner = LiveBattlePlanner(
            db=db,
            cfg=LiveBattlePlannerConfig(ppo_hidden_dim=32, ppo_episodes=8, ismcts_simulations=4),
        )
        try:
            # Turn 1: play #418 カウントダウン (setStance(preservation), genki+=8)
            obs_t1 = ScreenObservation(
                scene_type="battle_turn",
                plan="anomaly",
                scenario_id="hif_honsen",
                week=7,
                turn=1,
                turns_remaining=10,
                stamina=30,
                max_stamina=35,
                genki=0,
                buffs={"fullPowerCharge": 0},
                stance="none",
                cards=[_make_card(db, 418, visual_playable=True)],
                options=[{"choice_id": 0, "name": "SKIP", "action_type": "end_turn"}],
            )
            tr.reconcile_live_battle_state(obs_t1, db=db)
            tr.update_observation(obs_t1)
            acts_t1 = pb.generate_legal_actions_and_update_obs(obs_t1, tr)
            cid1, _, _ = planner.decide_battle_action(obs_t1, acts_t1, tracker=tr)
            act1 = next(a for a in acts_t1 if a.choice_id == cid1)
            assert act1.action_type == "play_card" and act1.payload["card_id"] == 418

            # Both runner hooks fire: tracker.record_card_play then planner.notify_action_executed
            tr.record_card_play(418, db=db)
            planner.notify_action_executed(act1)
            assert tr.stance == "preservation"
            assert tr.preservation_times == 1, f"Expected preservation_times==1 (no double count), got {tr.preservation_times}"
            assert tr.stance_changed_times == 1

            # Turn 2 frame arrives in preservation with fullPowerCharge=10 -> still preservation_times==1
            obs_t2 = ScreenObservation(
                scene_type="battle_turn",
                plan="anomaly",
                scenario_id="hif_honsen",
                week=7,
                turn=2,
                turns_remaining=9,
                stamina=28,
                max_stamina=35,
                genki=8,
                buffs={"fullPowerCharge": 10},
                stance="preservation",
                cards=[_make_card(db, 418, visual_playable=True)],
                options=[{"choice_id": 0, "name": "SKIP", "action_type": "end_turn"}],
            )
            tr.reconcile_live_battle_state(obs_t2, db=db)
            tr.update_observation(obs_t2)
            assert tr.preservation_times == 1
            assert tr.cumulative_full_power_charge == 10

            # Turn 3 frame enters fullPower (consuming 10 charge -> remaining 2):
            # full_power_times becomes 1, cumulative_full_power_charge becomes 12, and #480 (fullPowerTimes>=1) unlocks!
            obs_t3 = ScreenObservation(
                scene_type="battle_turn",
                plan="anomaly",
                scenario_id="hif_honsen",
                week=7,
                turn=3,
                turns_remaining=8,
                stamina=28,
                max_stamina=35,
                genki=8,
                buffs={"fullPowerCharge": 2},
                stance="fullPower",
                cards=[_make_card(db, 480, visual_playable=None)],
                options=[{"choice_id": 0, "name": "SKIP", "action_type": "end_turn"}],
            )
            tr.reconcile_live_battle_state(obs_t3, db=db)
            tr.update_observation(obs_t3)
            assert tr.full_power_times == 1
            assert tr.cumulative_full_power_charge == 12
            assert tr.stance_changed_times == 2
            acts_t3 = pb.generate_legal_actions_and_update_obs(obs_t3, tr)
            assert 480 in _play_ids(acts_t3)

            # Checkpoint roundtrip preserves Anomaly stance & counters
            ck = tr.export_checkpoint()
            tr2 = GameStateTracker(plan="anomaly")
            tr2.load_checkpoint(ck, db=db)
            assert tr2.stance == "fullPower"
            assert tr2.full_power_times == 1
            assert tr2.preservation_times == 1
            assert tr2.cumulative_full_power_charge == 12
        finally:
            planner.close()


def test_anomaly_opening_memory_passive_templates_and_plan_scoping():
    """Anomaly Section B passive templates expose start_card_score_growth (+6) and exclude Sense/Logic opening buff traits."""
    from demo.core.hif_catalog import build_hif_memory_catalog

    with GakumasDB("gakumas_library.db") as db:
        cat = build_hif_memory_catalog(db)
        templates = cat["passive_templates"]
        by_key = {t["key"]: t for t in templates}

        assert "start_card_score_growth" in by_key
        assert "start_full_power_charge" not in by_key

        growth_tpl = by_key["start_card_score_growth"]
        assert growth_tpl["default_value"] == 6
        assert "すべてのスキルカードのパラメータ値増加" in growth_tpl["label"]
        assert growth_tpl["plans"] == ["anomaly"]

        anomaly_keys = {
            t["key"]
            for t in templates
            if "anomaly" in (t.get("plans") or ()) or "all" in (t.get("plans") or ())
        }
        assert "start_card_score_growth" in anomaly_keys
        for foreign_key in (
            "start_good_impression",
            "start_motivation",
            "start_good_condition",
            "start_concentration",
        ):
            assert foreign_key not in anomaly_keys, f"{foreign_key} should not appear in Anomaly templates"


def test_anomaly_initial_card_score_growth_and_pure_growth_start_of_stage_items():
    """start_card_score_growth and pure card-growth startOfStage P-items (#688/#695) still apply when skip_start_of_stage_stat_items=True."""
    from demo.sim.battle_simulator import HeadlessBattleSimulator
    from demo.sim.live_battle_planner import build_live_battle_config

    with GakumasDB("gakumas_library.db") as db:
        deck_ids = [418, 436, 480, 449, 449, 449]
        passives = [
            {"key": "start_card_score_growth", "value": 6},
            {"key": "start_card_score_growth", "value": 6},
        ]

        cfg_mem = build_live_battle_config(
            db=db,
            deck_card_ids=deck_ids,
            equipped_p_items=[],
            plan="anomaly",
            p_idol_id=144,
            memory_passives=passives,
            skip_start_of_stage_stat_items=True,
        )
        assert cfg_mem.initial_card_score_growth == 12
        sim_mem = HeadlessBattleSimulator(cfg_mem, seed=1)
        assert sim_mem._all_instances
        for inst in sim_mem._all_instances.values():
            exp_g = 12.0 if inst.cfg.card_id in (436, 480) else 0.0
            assert inst.growth.get("g.score", 0.0) == exp_g

        cfg_688 = build_live_battle_config(
            db=db,
            deck_card_ids=deck_ids,
            equipped_p_items=[{"item_id": 688, "name": "花ロボ（黄）", "mode": "stage"}],
            plan="anomaly",
            p_idol_id=144,
            memory_passives=passives,
            skip_start_of_stage_stat_items=True,
        )
        assert cfg_688.initial_card_score_growth == 12
        sim_688 = HeadlessBattleSimulator(cfg_688, seed=1)
        for inst in sim_688._all_instances.values():
            exp_g = 24.0 if inst.cfg.card_id in (436, 480) else 0.0
            assert inst.growth.get("g.score", 0.0) == exp_g

        cfg_695 = build_live_battle_config(
            db=db,
            deck_card_ids=deck_ids,
            equipped_p_items=[{"item_id": 695, "name": "羽もじゃ（黄）", "mode": "stage"}],
            plan="anomaly",
            p_idol_id=144,
            memory_passives=[],
            skip_start_of_stage_stat_items=True,
        )
        sim_695 = HeadlessBattleSimulator(cfg_695, seed=1)
        for inst in sim_695._all_instances.values():
            exp_g = 12.0 if inst.cfg.card_id in (436, 480) else 0.0
            assert inst.growth.get("g.score", 0.0) == exp_g


def test_webui_catalog_db_and_p_item_icons_integrity(tmp_path):
    """Verify WebUI #92 recommended_effect, #695 P-item catalog/icon, raw SQLite #935/#576/#577 fixes, and 0 missing real P-item icons."""
    import sqlite3
    from pathlib import Path
    from demo.vision.loadout_scanner import KNOWN_P_ITEM_DEFS
    from demo.web.hif_session import HifWorkbenchSession

    with GakumasDB("gakumas_library.db") as db:
        sess = HifWorkbenchSession(
            db,
            lambda *a, **k: None,
            logs_dir=tmp_path,
            configs_dir=tmp_path,
            persist_settings=False,
        )
        cat = sess.build_catalog()
        p92 = next(p for p in cat["p_idols"] if int(p["id"]) == 92)
        assert p92["recommended_effect"] == "strength"

        p695 = next((it for it in cat["p_items"] if int(it["item_id"]) == 695), None)
        assert p695 is not None
        assert p695["name"] == "羽もじゃ（黄）"
        assert p695.get("icon_url") == "/assets/p_items/icons/695.png"

    conn = sqlite3.connect("gakumas_library.db")
    try:
        desc_935 = conn.execute("SELECT description FROM cards WHERE id = 935").fetchone()[0]
        assert desc_935 and desc_935.strip()
        for cid in (576, 577):
            dsl_act = conn.execute("SELECT dsl_actions FROM cards WHERE id = ?", (cid,)).fetchone()[0]
            assert "g.staminaCost-=1" in (dsl_act or "")
    finally:
        conn.close()

    icons_dir = Path("p_items/icons")
    # Unreleased upstream preview +-only P-items (#533 for #172, #539 for #175) have no icon PNG upstream yet
    preview_no_icon_ids = {533, 539}
    missing_real = sorted({
        int(d["item_id"])
        for d in KNOWN_P_ITEM_DEFS
        if int(d["item_id"]) < 9000
        and int(d["item_id"]) not in preview_no_icon_ids
        and not (icons_dir / f"{int(d['item_id'])}.png").is_file()
    })
    assert missing_real == [], f"Missing P-item icons (<9000): {missing_real}"


def test_score_and_genki_growth_scope_only_applies_to_eligible_cards():
    """g.score/g.scoreTimes only apply to cards with direct score+=; g.genki only applies to cards with direct genki+=."""
    from demo.agent.local_agent import LocalHybridDecisionAgent
    from demo.sim.battle_simulator import (
        BattleConfig,
        HeadlessBattleSimulator,
        TurnMultiplierSpec,
        _make_card_config,
    )

    def _unit_sim(db: GakumasDB, card_ids, *, init_score_growth: int = 0, initial_fp: int = 0, total_turns: int = 4):
        cfg = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="Growth Scope Test",
            p_idol_id=147,
            idol_name="雨夜 燕",
            plan="anomaly",
            idol_stats={"vocal": 1000, "dance": 1000, "visual": 1000},
            initial_stamina=40,
            max_stamina=40,
            initial_genki=20,
            initial_full_power_charge=initial_fp,
            initial_card_score_growth=init_score_growth,
            total_turns=total_turns,
            turn_schedule=[TurnMultiplierSpec(attribute="Vo", multiplier=1.0) for _ in range(total_turns)],
            deck=[_make_card_config(db, cid) for cid in card_ids],
        )
        return HeadlessBattleSimulator(cfg, db=db, seed=0)

    with GakumasDB("gakumas_library.db") as db:
        # 1) g.score scope: literal (#406, #436), conditional (#550, #779), scaling (#604, #905) grow;
        #    non-scoring (#418, #449, #518, #727) and delayed-only at: (#522, #638, #660) do NOT grow!
        scorers = (406, 436, 550, 779, 604, 905)
        non_scorers = (418, 449, 518, 727, 522, 638, 660)
        sim_s = _unit_sim(db, [*scorers, *non_scorers], init_score_growth=10)
        by_cid = {c.cfg.card_id: c for c in sim_s._all_instances.values()}
        for cid in scorers:
            assert by_cid[cid].growth.get("g.score", 0.0) == 10.0, f"Expected g.score==10 on scorer #{cid}"
        for cid in non_scorers:
            assert by_cid[cid].growth.get("g.score", 0.0) == 0.0, f"Expected g.score==0 on non-scorer #{cid}"

        # Playing #406 (base 37 + 10 = 47) deals 47; playing #418/#449/#518 deals 0 direct score!
        sim_s.hand = [by_cid[406], by_cid[418], by_cid[449], by_cid[518]]
        sim_s.card_uses_remaining = 5
        sim_s.play_card(0)  # #406 -> 37 + 10 = 47
        assert sim_s.score == 47
        for _ in range(3):
            sim_s.play_card(0)
        assert sim_s.score == 47, "Non-scoring cards must deal 0 score even after all-card g.score growth"

        # 2) g.genki scope (#556 インフルエンサー: target:mental { g.genki+=5; g.cost-=1 }):
        #    applies to #418 (genki+=8 -> 8+5=13), NOT to #449 (no genki), #727 (no genki),
        #    #626 (fixedGenki+=5 -> still +5), or unupgraded #440 even if upgraded later via upgradeHand!
        sim_g = _unit_sim(db, [556, 418, 449, 727, 626, 440], total_turns=4)
        g_by_cid = {c.cfg.card_id: c for c in sim_g._all_instances.values()}
        sim_g.hand = [g_by_cid[556], g_by_cid[418], g_by_cid[626], g_by_cid[440]]
        sim_g.card_uses_remaining = 5
        sim_g.play_card(0)  # #556 -> mental g.genki+=5
        assert g_by_cid[418].growth.get("g.genki", 0.0) == 5.0
        assert g_by_cid[449].growth.get("g.genki", 0.0) == 0.0
        assert g_by_cid[727].growth.get("g.genki", 0.0) == 0.0
        assert g_by_cid[626].growth.get("g.genki", 0.0) == 0.0
        assert g_by_cid[440].growth.get("g.genki", 0.0) == 0.0

        # #418 (base cost-=2 + #556 g.cost-=1 -> cost 3 paid from genki; base genki+=8 + g.genki 5 = +13 -> net +10)
        genki_b = sim_g.genki
        sim_g.play_card(0)  # #418
        assert sim_g.genki - genki_b == 10

        # #626 (fixedGenki+=5, stamina-=1 -> exact +5 genki, NOT +10)
        genki_b = sim_g.genki
        sim_g.play_card(0)  # #626
        assert sim_g.genki - genki_b == 5

        # Upgrade #440 -> #441 (genki+=4) AFTER #556 already fired -> must still gain exact +4, NOT +9!
        sim_g.hand = [g_by_cid[440]]
        sim_g._upgrade_hand_cards(random_limit=None)
        assert g_by_cid[440].cfg.card_id == 441
        assert g_by_cid[440].growth.get("g.genki", 0.0) == 0.0
        genki_b = sim_g.genki
        sim_g.play_card(0)  # #441 (cost 0 in preservation, genki+=4)
        assert sim_g.genki - genki_b == 4

        # 3) #935 selectUpto[!removed](2) picks ONLY the 1 scoring card (#406), skipping #449/#518/#576
        sim_935 = _unit_sim(db, [935, 406, 449, 518, 576], total_turns=4)
        c_by_cid = {c.cfg.card_id: c for c in sim_935._all_instances.values()}
        sim_935.draw_pile.extend(sim_935.hand)
        sim_935.hand = []
        if c_by_cid[935] in sim_935.draw_pile:
            sim_935.draw_pile.remove(c_by_cid[935])
        sim_935.hand = [c_by_cid[935]]
        sim_935.card_uses_remaining = 2
        sim_935.play_card(0)
        sim_935.buffs["fullPowerCharge"] = 20
        sim_935.end_turn()
        assert c_by_cid[406].growth.get("g.scoreTimes", 0.0) == 1.0
        assert c_by_cid[406].growth.get("g.score", 0.0) == 10.0
        for cid in (449, 518, 576):
            assert c_by_cid[cid].growth.get("g.scoreTimes", 0.0) == 0.0
            assert c_by_cid[cid].growth.get("g.score", 0.0) == 0.0
            assert c_by_cid[cid].growth.get("g.staminaCost", 0.0) == 0.0

        # LocalHybridDecisionAgent buff_selected also rejects non-scoring cards (#449, #518, #576, #638)
        agent = LocalHybridDecisionAgent(db=db)
        sc_406 = agent._score_battle_tutor_card(
            card_id=406, title="汗と成長", desc="", obs=None,
            target_effect="fullPower", guide=None, plan="anomaly", p_idol_id=147,
            move_target="buff_selected",
        )
        assert sc_406 > 10_000
        for non_sc_cid in (449, 518, 576, 638, 727):
            row_ns = db.get_card_by_id(non_sc_cid)
            sc_ns = agent._score_battle_tutor_card(
                card_id=non_sc_cid, title=row_ns["name"], desc="", obs=None,
                target_effect="fullPower", guide=None, plan="anomaly", p_idol_id=147,
                move_target="buff_selected",
            )
            assert sc_ns < -4_000, f"buff_selected must reject non-scorer #{non_sc_cid}, got {sc_ns}"
