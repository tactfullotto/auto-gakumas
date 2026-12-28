"""Stage 2 Independent Full Sense Differential Parity, Dynamic Card Slots, and Benchmark Suite.

Verifies:
1. Full Sense DB & 62 P-idol IR v1 compilation coverage (cards, drinks, SENSE_DSL_P_ITEM_SPECS,
   non-pidol P-items, dynamic card slots) + Anomaly / #288 auto-fallback.
2. 0-diff step-by-step differential parity across ALL 62 non-#131 Sense P-idols (prune=True & False).
3. Targeted deterministic Sense engine mechanics (single ceil, perfectCondition, poorCondition,
   uneaseTurns, concentrationMultiplier isolation, doubleBuffCostTurns, nullifyGenkiTurns,
   nullifyCostCards/ActiveCards, removeDebuffs canonical order, Metamorphosis, scoreDebuff,
   #723 turnSkipped, #475 exchangeHand, #627 conditional uses).
4. Sense flagship #139 (#812/#814/#163/Drink#22 tutor/#425), zeroing finisher #619/#204,
   and major Sense idol archetypes (#158, #142, #167, #106, #130, #151, #97, #121, #286/#287).
5. Dynamic card slots (#246/#247 + Drink #19) lockstep parity, collision spill, and hand-size cap=5.
6. LiveBattlePlanner async pretrain log observability (consumes pretrain metadata BEFORE disk cache).
7. Real 2000-episode Sense H.I.F Round 2 PPO benchmark (Rust MT vs Python baseline + 64-seed cross-eval).
"""

from __future__ import annotations

import logging
from pathlib import Path
import random
import sqlite3
import time
from typing import Callable, List, Optional

import numpy as np

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.prompt import PromptBuilder
from demo.core.scenarios import IDOL_EXTRA_SIGNATURE_CARDS, IDOL_SIGNATURE_START_CARD
from demo.core.tracker import GameStateTracker
from demo.schemas import BoundingBox, LegalAction, RecognizedCard, RecognizedDrink, ScreenObservation
from demo.sim.battle_simulator import (
    BattleConfig,
    CardConfig,
    TurnMultiplierSpec,
    _make_card_config,
    _make_drink_config,
)
from demo.sim.live_battle_planner import (
    _KNOWN_STAGE_P_ITEMS,
    LiveBattlePlannerConfig,
    build_live_battle_config,
)
from demo.sim.maskable_ppo import MaskablePPOConfig, MaskablePPOTrainer
from demo.sim.p_item_dsl import SENSE_DSL_P_ITEM_SPECS, build_non_pidol_stage_p_item_configs
from demo.sim.rl_env import GakumasBattleEnv
from demo.sim.rust_bridge import (
    RustBattleEnvWrapper,
    _diff_step,
    _snapshot_python_state,
    run_step_parity_trace,
    train_ppo_with_rust,
)
from demo.sim.rust_ir import check_rust_support


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bbox(x: int = 100, y: int = 900) -> BoundingBox:
    return BoundingBox(xmin=x, ymin=y, xmax=x + 120, ymax=y + 180)


def _pick_card(card_id: int) -> Callable[[GakumasBattleEnv, np.ndarray], Optional[int]]:
    def _choose(env: GakumasBattleEnv, mask: np.ndarray) -> Optional[int]:
        for aid in np.flatnonzero(mask):
            sp = env.codec.specs[int(aid)]
            if sp.kind == "card" and sp.card_key is not None and sp.card_key[0] == card_id:
                return int(aid)
        return None

    return _choose


def _pick_drink(drink_id: int) -> Callable[[GakumasBattleEnv, np.ndarray], Optional[int]]:
    def _choose(env: GakumasBattleEnv, mask: np.ndarray) -> Optional[int]:
        for aid in np.flatnonzero(mask):
            sp = env.codec.specs[int(aid)]
            if sp.kind == "drink" and sp.drink_id == drink_id:
                return int(aid)
        return None

    return _choose


def _pick_end_turn() -> Callable[[GakumasBattleEnv, np.ndarray], Optional[int]]:
    def _choose(env: GakumasBattleEnv, mask: np.ndarray) -> Optional[int]:
        eid = env.codec.end_turn_action_id
        return int(eid) if mask[eid] else None

    return _choose


def _run_exact_sense_lockstep(
    name: str,
    cfg: BattleConfig,
    choosers: List[Callable[[GakumasBattleEnv, np.ndarray], Optional[int]]],
    *,
    db: GakumasDB,
    prune: bool = False,
) -> tuple[GakumasBattleEnv, RustBattleEnvWrapper]:
    env = GakumasBattleEnv(cfg, db=db, prune_dominated_free_actions=prune)
    ok, reasons = check_rust_support(env)
    assert ok and reasons == [], f"{name}: unsupported reasons: {reasons}"
    rs_env = RustBattleEnvWrapper.from_python_env(env)
    py_obs, py_mask = env.reset(seed=0)
    rs_obs, rs_mask = rs_env.reset_from_python_env(env, seed=0)

    d0 = _diff_step(
        0,
        None,
        py_obs,
        rs_obs,
        py_mask,
        rs_mask,
        _snapshot_python_state(env),
        rs_env.get_state(),
    )
    assert d0 is None, f"{name} reset diff: {d0}"

    for step_idx, choose in enumerate(choosers, 1):
        aid = choose(env, py_mask)
        assert aid is not None, (
            f"{name} step {step_idx}: action not found; "
            f"hand={[c.cfg.card_id for c in env.sim.hand]}, "
            f"legal={[env.codec.specs[int(a)].label for a in np.flatnonzero(py_mask)]}"
        )
        py_obs, py_mask, py_rew, py_done, _ = env.step(aid)
        rs_obs, rs_mask, rs_rew, rs_done, _ = rs_env.step(aid)
        sd = _diff_step(
            step_idx,
            aid,
            py_obs,
            rs_obs,
            py_mask,
            rs_mask,
            _snapshot_python_state(env),
            rs_env.get_state(),
            py_reward=py_rew,
            rs_reward=rs_rew,
            py_done=py_done,
            rs_done=rs_done,
        )
        assert sd is None, f"{name} step {step_idx} ({env.codec.specs[aid].label}) diff: {sd}"
        if py_done:
            break
    return env, rs_env


def _build_sense_hif_round2_preset(db: GakumasDB) -> BattleConfig:
    """Realistic 22-card Sense H.I.F Round 2 loadout (#139 [ガラクタロード] 姫崎 莉波 + #247 + Drink #19)."""
    deck_specs = [
        (812, False, False, False),  # お姉さんの感覚+ (固有1, 再演)
        (814, False, False, False),  # 自然体の魅力+ (固有2, 终结)
        (159, True, False, False),   # アイドル魂+ (开局手牌)
        (163, False, False, False),  # 国民的アイドル+ (2x)
        (776, False, False, False),  # 話題沸騰+ (2.5x GC + 30% scoreBuff)
        (107, False, False, False),  # 魅惑のパフォーマンス+ (PC 4T)
        (113, True, False, False),   # 始まりの合図+ (GC+7)
        (105, False, True, False),   # アドリブ+ (exile trouble)
        (111, False, False, False),  # 深呼吸+ (conc+4, GC+3)
        (165, False, False, False),  # 魅惑の視線+ (PC + halfCost)
        (295, False, True, False),   # スポットライト+ (GC+6 + draw)
        (762, False, False, False),  # 演出計画+ (conc+7)
        (785, False, False, False),  # Legend finisher
        (786, False, False, False),  # Legend PC+combo
        (722, False, False, False),  # Legend dual buff
        (117, False, False, True),   # 存在感+ (mem +1 use)
        (119, False, False, False),  # 静かな意志+ (conc+9)
        (301, False, False, False),  # 至高のエンタメ+
        (593, False, False, False),  # 成就+ (conc+4, GC+4)
        (75, False, False, False),   # 大声援+ (GC+4)
        (247, False, False, False),  # 花萌ゆ季節+ (dynamic card slots)
        (23, False, False, False),   # 眠気
    ]
    return BattleConfig(
        scenario_id="hif_honsen",
        stage_name="Sense H.I.F 本戦 ラウンド2 (12回合 #139)",
        p_idol_id=139,
        idol_name="[ガラクタロード] 姫崎 莉波",
        plan="sense",
        idol_stats={"vocal": 1600, "dance": 1900, "visual": 2700},
        initial_stamina=36,
        max_stamina=44,
        initial_genki=0,
        initial_good_condition=6,
        initial_concentration=6,
        total_turns=12,
        turn_schedule=[TurnMultiplierSpec("Vi", 40.0)] * 6
        + [TurnMultiplierSpec("Da", 35.0)] * 3
        + [TurnMultiplierSpec("Vo", 20.0)] * 3,
        randomize_turn_schedule=True,
        turn_schedule_attr_multipliers=(("Vi", 40.0), ("Da", 35.0), ("Vo", 20.0)),
        turn_schedule_counts=(6, 3, 3),
        deck=[
            _make_card_config(
                db,
                cid,
                force_initial_hand_override=fih,
                exiles_trouble_on_play=ex,
                free_extra_use_first_play=fe,
            )
            for cid, fih, ex, fe in deck_specs
        ],
        drinks=[_make_drink_config(db, did) for did in (22, 12, 14, 19)],
        p_items=[_KNOWN_STAGE_P_ITEMS[425], _KNOWN_STAGE_P_ITEMS[427]],
    )


# ---------------------------------------------------------------------------
# 1. Full Sense DB & 62 P-Idol Compilation Coverage + Fallback Guards
# ---------------------------------------------------------------------------


def test_full_sense_db_and_62_pidols_compilation_coverage():
    conn = sqlite3.connect("gakumas_library.db")
    try:
        sense_card_ids = [
            int(r[0])
            for r in conn.execute("SELECT id FROM cards WHERE plan IN ('sense', 'free') AND hidden = 0 ORDER BY id").fetchall()
        ]
        sense_drink_ids = [
            int(r[0])
            for r in conn.execute("SELECT id FROM drinks WHERE plan IN ('sense', 'free') ORDER BY id").fetchall()
        ]
        sense_pids = [
            int(r[0])
            for r in conn.execute("SELECT id FROM p_idols WHERE plan = 'sense' AND id != 131 ORDER BY id").fetchall()
        ]
    finally:
        conn.close()

    assert len(sense_card_ids) == 376
    assert len(sense_drink_ids) == 16
    assert len(sense_pids) == 65
    assert len(SENSE_DSL_P_ITEM_SPECS) == 107

    with GakumasDB("gakumas_library.db") as db:
        # 1) All 366 Sense+Free cards compile cleanly
        unsupported_cards = {}
        for cid in sense_card_ids:
            cfg = BattleConfig(
                scenario_id="cov",
                stage_name="cov",
                p_idol_id=139,
                idol_name="t",
                plan="sense",
                idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
                initial_stamina=40,
                max_stamina=44,
                total_turns=4,
                turn_schedule=[TurnMultiplierSpec("Vo", 1.0)] * 4,
                deck=[_make_card_config(db, cid)],
            )
            ok, reasons = check_rust_support(GakumasBattleEnv(cfg, db=db))
            if not ok:
                unsupported_cards[cid] = reasons
        assert unsupported_cards == {}, f"Unsupported Sense/Free cards: {unsupported_cards}"

        # 2) All 16 Sense+Free drinks (including Drink #19 青汁) compile cleanly
        unsupported_drinks = {}
        for did in sense_drink_ids:
            cfg = BattleConfig(
                scenario_id="cov",
                stage_name="cov",
                p_idol_id=139,
                idol_name="t",
                plan="sense",
                idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
                initial_stamina=40,
                max_stamina=44,
                total_turns=4,
                turn_schedule=[TurnMultiplierSpec("Vo", 1.0)] * 4,
                deck=[_make_card_config(db, 35)],
                drinks=[_make_drink_config(db, did)],
            )
            ok, reasons = check_rust_support(GakumasBattleEnv(cfg, db=db))
            if not ok:
                unsupported_drinks[did] = reasons
        assert unsupported_drinks == {}, f"Unsupported Sense/Free drinks: {unsupported_drinks}"

        # 3) All 101 SENSE_DSL_P_ITEM_SPECS compile cleanly
        unsupported_sense_specs = {}
        for iid in sorted(int(sp["item_id"]) for sp in SENSE_DSL_P_ITEM_SPECS):
            p_it = _KNOWN_STAGE_P_ITEMS[iid]
            cfg = BattleConfig(
                scenario_id="cov",
                stage_name="cov",
                p_idol_id=139,
                idol_name="t",
                plan="sense",
                idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
                initial_stamina=40,
                max_stamina=44,
                total_turns=4,
                turn_schedule=[TurnMultiplierSpec("Vo", 1.0)] * 4,
                deck=[_make_card_config(db, 35)],
                p_items=[p_it],
            )
            ok, reasons = check_rust_support(GakumasBattleEnv(cfg, db=db))
            if not ok:
                unsupported_sense_specs[iid] = reasons
        assert unsupported_sense_specs == {}, f"Unsupported SENSE_DSL_P_ITEM_SPECS: {unsupported_sense_specs}"

        # 4) All 62 non-#131 Sense P-idols (with signature cards + default P-items + #247 + Drinks #19/#22/#25)
        unsupported_pids = {}
        for pid in sense_pids:
            sig = IDOL_SIGNATURE_START_CARD[pid]
            extras = list(IDOL_EXTRA_SIGNATURE_CARDS.get(pid, ()))
            cfg = build_live_battle_config(
                db=db,
                scenario_id="hif_honsen",
                p_idol_id=pid,
                plan="sense",
                deck_card_ids=list(dict.fromkeys([sig, *extras, 159, 163, 776, 247, 35, 23])),
                drinks=[19, 22, 25],
                total_turns=12,
            )
            ok, reasons = check_rust_support(GakumasBattleEnv(cfg, db=db))
            if not ok:
                unsupported_pids[pid] = reasons
        assert unsupported_pids == {}, f"Unsupported Sense P-idols: {unsupported_pids}"

        # 5) _KNOWN_STAGE_P_ITEMS audit: all non-Anomaly stage P-items supported except #288 (Anomaly setStance);
        # Anomaly-plan stage P-items cleanly auto-fallback to Python.
        from demo.sim.p_item_dsl import ANOMALY_DSL_P_ITEM_SPECS
        from demo.vision.non_pidol_p_item_defs import NON_PIDOL_KNOWN_P_ITEM_DEFS

        anomaly_stage_item_ids = {int(sp["item_id"]) for sp in ANOMALY_DSL_P_ITEM_SPECS} | {
            int(d["item_id"]) for d in NON_PIDOL_KNOWN_P_ITEM_DEFS if str(d.get("plan") or "").lower() == "anomaly"
        }
        unsupported_known = {}
        for iid, p_it in sorted(_KNOWN_STAGE_P_ITEMS.items()):
            if p_it.mode != "stage" or iid in anomaly_stage_item_ids:
                continue
            cfg = BattleConfig(
                scenario_id="cov",
                stage_name="cov",
                p_idol_id=139,
                idol_name="t",
                plan="sense",
                idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
                initial_stamina=40,
                max_stamina=44,
                total_turns=4,
                turn_schedule=[TurnMultiplierSpec("Vo", 1.0)] * 4,
                deck=[_make_card_config(db, 35)],
                p_items=[p_it],
            )
            ok, reasons = check_rust_support(GakumasBattleEnv(cfg, db=db))
            if not ok:
                unsupported_known[iid] = reasons
        # #539 (Logic #175 preview +-only item) uses setGoodImpressionTurnsAdditionBuff -> safe Python fallback
        expected_python_fallback_non_anom = {539}
        assert set(unsupported_known.keys()) == expected_python_fallback_non_anom, (
            f"Unexpected unsupported non-Anomaly stage P-items: {unsupported_known}"
        )
        # Verify #288 (Anomaly setStance) is rejected by Rust compiler and cleanly auto-falls back to Python
        cfg_288_check = BattleConfig(
            scenario_id="cov",
            stage_name="cov",
            p_idol_id=139,
            idol_name="t",
            plan="sense",
            idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
            initial_stamina=40,
            max_stamina=44,
            total_turns=4,
            turn_schedule=[TurnMultiplierSpec("Vo", 1.0)] * 4,
            deck=[_make_card_config(db, 35)],
            p_items=[_KNOWN_STAGE_P_ITEMS[288]],
        )
        ok_288, reasons_288 = check_rust_support(GakumasBattleEnv(cfg_288_check, db=db))
        assert not ok_288 and any("setStance" in r for r in reasons_288)

        # Verify #288, Anomaly stage P-item (#330), and plan="anomaly" trigger clean Python auto-fallback in train_ppo_with_rust
        tiny_ppo = MaskablePPOConfig(
            hidden_dim=32, total_episodes=4, episodes_per_update=4, ppo_epochs=1, val_episodes=2, seed=1
        )
        cfg_288 = BattleConfig(
            scenario_id="fb_288",
            stage_name="fb_288",
            p_idol_id=139,
            idol_name="t",
            plan="sense",
            idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
            initial_stamina=40,
            max_stamina=44,
            total_turns=3,
            turn_schedule=[TurnMultiplierSpec("Vo", 1.0)] * 3,
            deck=[_make_card_config(db, 35)],
            p_items=[_KNOWN_STAGE_P_ITEMS[288]],
        )
        _, sum_288 = train_ppo_with_rust(GakumasBattleEnv(cfg_288, db=db), tiny_ppo, allow_fallback=True)
        assert sum_288["backend"] == "python"
        assert any("setStance" in r for r in sum_288["fallback_reasons"])

        cfg_anom_330 = BattleConfig(
            scenario_id="fb_anom_330",
            stage_name="fb_anom_330",
            p_idol_id=109,
            idol_name="篠澤 広",
            plan="anomaly",
            idol_stats={"vocal": 1500, "dance": 1500, "visual": 1500},
            initial_stamina=40,
            max_stamina=44,
            total_turns=3,
            turn_schedule=[TurnMultiplierSpec("Vo", 1.0)] * 3,
            deck=[_make_card_config(db, 605), _make_card_config(db, 159)],
            p_items=[_KNOWN_STAGE_P_ITEMS[330]],
        )
        _, sum_anom = train_ppo_with_rust(GakumasBattleEnv(cfg_anom_330, db=db), tiny_ppo, allow_fallback=True)
        assert sum_anom["backend"] == "python"


# ---------------------------------------------------------------------------
# 2. All 62 Sense P-Idols Step-by-Step 0-Diff Lockstep Parity
# ---------------------------------------------------------------------------


def test_all_62_sense_pidols_0_diff_lockstep_parity():
    """Run lockstep Python vs Rust traces across all 62 Sense P-idols (incl. #89) for BOTH prune=True & False."""
    conn = sqlite3.connect("gakumas_library.db")
    try:
        sense_pids = [
            int(r[0])
            for r in conn.execute("SELECT id FROM p_idols WHERE plan = 'sense' AND id != 131 ORDER BY id").fetchall()
        ]
    finally:
        conn.close()
    assert len(sense_pids) == 65

    total_steps = 0
    with GakumasDB("gakumas_library.db") as db:
        for pid in sense_pids:
            sig = IDOL_SIGNATURE_START_CARD[pid]
            extras = list(IDOL_EXTRA_SIGNATURE_CARDS.get(pid, ()))
            deck_ids = list(
                dict.fromkeys([sig, *extras, 159, 163, 776, 113, 105, 111, 295, 35, 30, 14, 117, 119, 301, 762, 23])
            )
            for prune in (True, False):
                cfg = build_live_battle_config(
                    db=db,
                    scenario_id="hif_honsen",
                    p_idol_id=pid,
                    plan="sense",
                    deck_card_ids=deck_ids,
                    drinks=[12, 14, 20, 18],
                    total_turns=8,
                    stamina=36,
                    max_stamina=44,
                    initial_genki=10,
                    buffs={"goodConditionTurns": 8, "concentration": 6},
                )
                env = GakumasBattleEnv(cfg, db=db, prune_dominated_free_actions=prune)
                rs_env = RustBattleEnvWrapper.from_python_env(env)
                py_obs, py_mask = env.reset(seed=pid)
                rs_obs, rs_mask = rs_env.reset_from_python_env(env, seed=pid)
                d0 = _diff_step(
                    0,
                    None,
                    py_obs,
                    rs_obs,
                    py_mask,
                    rs_mask,
                    _snapshot_python_state(env),
                    rs_env.get_state(),
                )
                assert d0 is None, f"pid={pid} prune={prune} reset diff: {d0}"

                arng = random.Random(70000 + pid * 2 + int(prune))
                done = False
                step = 0
                while not done and step < 60:
                    legal = [int(a) for a in np.flatnonzero(py_mask)]
                    if not legal:
                        break
                    sim = env.sim
                    safe_legal: List[int] = []
                    for a in legal:
                        sp = env.codec.specs[a]
                        if sp.kind == "card" and sp.card_key is not None:
                            c_row = db.get_card_by_id(sp.card_key[0])
                            dsl = ((c_row["dsl_actions"] or "") + " " + (c_row["dsl_effects"] or "")).lower() if c_row else ""
                            if any(tok in dsl for tok in ("random", "addcardtodeck(", "addcardtodeckatrandom")):
                                continue
                        safe_legal.append(a)
                    if not safe_legal:
                        break
                    aid = arng.choice(safe_legal)
                    prev_reshuf = sim.reshuffle_count
                    py_obs, py_mask, py_rew, py_done, _ = env.step(aid)
                    rs_obs, rs_mask, rs_rew, rs_done, _ = rs_env.step(aid)
                    step += 1
                    if env.sim.reshuffle_count > prev_reshuf:
                        break
                    sd = _diff_step(
                        step,
                        aid,
                        py_obs,
                        rs_obs,
                        py_mask,
                        rs_mask,
                        _snapshot_python_state(env),
                        rs_env.get_state(),
                        py_reward=py_rew,
                        rs_reward=rs_rew,
                        py_done=py_done,
                        rs_done=rs_done,
                    )
                    assert sd is None, f"pid={pid} prune={prune} step={step} act={env.codec.specs[aid].label} diff: {sd}"
                    total_steps += 1
                    done = py_done or rs_done

    assert total_steps >= 800


# ---------------------------------------------------------------------------
# 3. Targeted Sense Engine Audit Formulas, Debuffs, Multipliers & Triggers
# ---------------------------------------------------------------------------


def test_sense_engine_audit_formulas_debuffs_and_multipliers_parity():
    with GakumasDB("gakumas_library.db") as db:
        # 1) 2x #141 concentrationMultiplier=1.5 isolation (exact 148 per 1x, no bleed) + #776 2.5x GC + single ceil
        cfg_2x = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="s2x_141",
            p_idol_id=139,
            idol_name="rinami",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
            initial_stamina=40,
            max_stamina=44,
            initial_genki=30,
            initial_good_condition=12,
            initial_perfect_condition=2,
            initial_concentration=10,
            total_turns=2,
            turn_schedule=[TurnMultiplierSpec("Vi", 40.0), TurnMultiplierSpec("Vi", 40.0)],
            deck=[
                _make_card_config(db, 163, force_initial_hand_override=True),
                _make_card_config(db, 141, force_initial_hand_override=True),
                _make_card_config(db, 776, force_initial_hand_override=True),
                _make_card_config(db, 814, force_initial_hand_override=True),
                _make_card_config(db, 35, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(10)],
            ],
            drinks=[_make_drink_config(db, 12), _make_drink_config(db, 14)],
            p_items=[_KNOWN_STAGE_P_ITEMS[425]],
        )
        env_2x, _ = _run_exact_sense_lockstep(
            "2x_141_isolation_single_ceil",
            cfg_2x,
            [_pick_drink(12), _pick_drink(14), _pick_card(163), _pick_card(141), _pick_card(35)],
            db=db,
            prune=False,
        )
        assert env_2x.sim.score > 20_000

        # 2) poorConditionTurns (*0.668 w/ PC), uneaseTurns (*0.67), removeDebuffs(1) canonical order,
        #    and nullifyCostCards consumed BEFORE nullifyCostActiveCards on Active #30
        debuff_card = CardConfig(
            card_id=99801,
            name="DebuffSetup",
            base_id=99801,
            upgraded_id=None,
            card_type="mental",
            rarity="SR",
            upgraded=True,
            limit_count=1,
            force_initial_hand=True,
            p_idol_id=None,
            is_signature=False,
            parsed_effects={
                "conditions": [],
                "cost": [],
                "actions": [
                    {
                        "actions": [
                            {"type": "assignment", "lhs": "poorConditionTurns", "op": "+=", "rhs": {"type": "number", "value": 2}},
                            {"type": "assignment", "lhs": "uneaseTurns", "op": "+=", "rhs": {"type": "number", "value": 2}},
                            {"type": "assignment", "lhs": "costIncrease", "op": "+=", "rhs": {"type": "number", "value": 2}},
                            {"type": "assignment", "lhs": "doubleCostTurns", "op": "+=", "rhs": {"type": "number", "value": 2}},
                            {"type": "assignment", "lhs": "nullifyCostCards", "op": "+=", "rhs": {"type": "number", "value": 1}},
                            {"type": "assignment", "lhs": "nullifyCostActiveCards", "op": "+=", "rhs": {"type": "number", "value": 1}},
                            {"type": "assignment", "lhs": "cardUsesRemaining", "op": "+=", "rhs": {"type": "number", "value": 4}},
                        ]
                    }
                ],
                "effects": [],
            },
        )
        cleanse_card = CardConfig(
            card_id=99802,
            name="CleanseOne",
            base_id=99802,
            upgraded_id=None,
            card_type="mental",
            rarity="SR",
            upgraded=True,
            limit_count=1,
            force_initial_hand=True,
            p_idol_id=None,
            is_signature=False,
            parsed_effects={
                "conditions": [],
                "cost": [],
                "actions": [{"actions": [{"type": "call", "name": "removeDebuffs", "args": [{"type": "number", "value": 1}]}]}],
                "effects": [],
            },
        )
        cfg_deb = BattleConfig(
            scenario_id="debuff_audit",
            stage_name="debuff_audit",
            p_idol_id=139,
            idol_name="t",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=40,
            max_stamina=44,
            initial_genki=0,
            initial_good_condition=10,
            initial_perfect_condition=2,
            initial_concentration=4,
            total_turns=3,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 3,
            deck=[
                debuff_card,
                cleanse_card,
                _make_card_config(db, 30, force_initial_hand_override=True),
                _make_card_config(db, 14, force_initial_hand_override=True),
                _make_card_config(db, 35, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(10)],
            ],
            drinks=[],
            p_items=[],
        )
        env_deb, _ = _run_exact_sense_lockstep(
            "poor_unease_removeDebuffs_nullifyCostOrder",
            cfg_deb,
            [_pick_card(99801), _pick_card(99802), _pick_card(30), _pick_card(14), _pick_card(35)],
            db=db,
            prune=False,
        )
        assert env_deb.sim.buffs["doubleCostTurns"] == 0
        assert env_deb.sim.buffs["costIncrease"] == 2
        assert env_deb.sim.buffs["nullifyCostCards"] == 0
        assert env_deb.sim.buffs["nullifyCostActiveCards"] == 0
        assert env_deb.sim.genki == 5  # ceil(7 * 0.67)

        # 3) #160 Roar: #500 retrieves exhausted #909, applies doubleBuffCostTurns (doubling #116 GC cost)
        cfg_160 = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="s160_roar",
            p_idol_id=160,
            idol_name="sena160",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
            initial_stamina=40,
            max_stamina=44,
            initial_genki=20,
            initial_good_condition=10,
            initial_concentration=8,
            total_turns=5,
            turn_schedule=[TurnMultiplierSpec("Vi", 40.0)] * 5,
            deck=[
                _make_card_config(db, 909, force_initial_hand_override=True),
                _make_card_config(db, 116, force_initial_hand_override=True),
                _make_card_config(db, 159, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(15)],
            ],
            drinks=[],
            p_items=[_KNOWN_STAGE_P_ITEMS[500]],
        )
        _run_exact_sense_lockstep(
            "160_roar_doubleBuffCost",
            cfg_160,
            [_pick_card(909), _pick_card(116), _pick_end_turn(), _pick_card(909), _pick_card(35), _pick_card(909), _pick_card(35)],
            db=db,
            prune=False,
        )

        # 4) #53 Hiro: #149 consumedStamina*1.8 + nullifyGenkiTurns+=2 + EOT fresh decay (2 -> 2 -> 1 -> 0)
        cfg_53 = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="s53_hiro",
            p_idol_id=53,
            idol_name="hiro53",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
            initial_stamina=20,
            max_stamina=40,
            initial_genki=0,
            total_turns=5,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 5,
            deck=[
                _make_card_config(db, 35, force_initial_hand_override=True),
                _make_card_config(db, 14, force_initial_hand_override=True),
                _make_card_config(db, 159, force_initial_hand_override=True),
                *[_make_card_config(db, 14) for _ in range(15)],
            ],
            drinks=[],
            p_items=[_KNOWN_STAGE_P_ITEMS[149]],
        )
        env_53, _ = _run_exact_sense_lockstep(
            "53_hiro_nullifyGenkiTurns",
            cfg_53,
            [_pick_card(35), _pick_card(14), _pick_card(14), _pick_card(14)],
            db=db,
            prune=False,
        )
        assert env_53.sim.buffs["nullifyGenkiTurns"] == 0 and env_53.sim.genki == 7

        # 5) #164/#166 Metamorphosis + scoreDebuff + skip_start_of_stage_stat_items=True/False
        for skip_flag in (False, True):
            for pid, iid in ((164, 513), (166, 519)):
                cfg_m = BattleConfig(
                    scenario_id="hif_honsen",
                    stage_name=f"meta_{pid}_{skip_flag}",
                    p_idol_id=pid,
                    idol_name="meta",
                    plan="sense",
                    idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
                    initial_stamina=40,
                    max_stamina=44,
                    initial_genki=20,
                    initial_good_condition=6,
                    initial_concentration=6,
                    total_turns=4,
                    turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 4,
                    deck=[_make_card_config(db, 159, force_initial_hand_override=True)]
                    + [_make_card_config(db, 35) for _ in range(15)],
                    drinks=[],
                    p_items=[_KNOWN_STAGE_P_ITEMS[iid]],
                    skip_start_of_stage_stat_items=skip_flag,
                )
                _run_exact_sense_lockstep(
                    f"meta_{pid}_skip_{skip_flag}",
                    cfg_m,
                    [_pick_card(159), _pick_card(35), _pick_card(35), _pick_card(35), _pick_card(35)],
                    db=db,
                    prune=False,
                )

        # 6) #723 王者の風格: voluntary END_TURN allowed when turnSkipped trigger active (even w/ #23 in hand!)
        cfg_723 = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="s723_turnSkipped",
            p_idol_id=144,
            idol_name="test",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
            initial_stamina=35,
            max_stamina=40,
            initial_genki=10,
            initial_good_condition=6,
            initial_concentration=4,
            total_turns=4,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 4,
            deck=[
                _make_card_config(db, 723, force_initial_hand_override=True),
                _make_card_config(db, 55, force_initial_hand_override=True),
                _make_card_config(db, 23, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(15)],
            ],
            drinks=[],
            p_items=[],
        )
        env_723, _ = _run_exact_sense_lockstep(
            "723_turnSkipped_pruneT",
            cfg_723,
            [_pick_card(723), _pick_end_turn(), _pick_card(35), _pick_card(35)],
            db=db,
            prune=True,
        )
        assert env_723.sim.score > 5000

        # 7) #475 exchangeHand (not dominating free) & #627 conditional cardUsesRemaining+=1 post-cost stamina check
        cfg_475 = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="s475_627",
            p_idol_id=139,
            idol_name="test",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
            initial_stamina=21,
            max_stamina=40,
            initial_genki=10,
            initial_good_condition=8,
            initial_concentration=6,
            total_turns=2,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 2,
            deck=[
                _make_card_config(db, 475, force_initial_hand_override=True),
                _make_card_config(db, 627, force_initial_hand_override=True),
                _make_card_config(db, 35, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(10)],
            ],
            drinks=[],
            p_items=[],
        )
        _run_exact_sense_lockstep(
            "475_exchange_627_cond_uses",
            cfg_475,
            [_pick_card(627), _pick_card(475), _pick_card(35)],
            db=db,
            prune=True,
        )


# ---------------------------------------------------------------------------
# 4. Flagship #139, Drink #22 Tutor, Zeroing #619/#204 & Archetypes
# ---------------------------------------------------------------------------


def test_sense_flagship_139_zeroing_619_tutor_22_and_archetype_pruning_parity():
    with GakumasDB("gakumas_library.db") as db:
        np_items = build_non_pidol_stage_p_item_configs()

        # 1) #139 Flagship: #159 -> #163 (narrows to Drink #22 tutor!) -> Drink #22 fetches #814 -> 2x #814!
        cfg_tutor = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="s139_tutor22",
            p_idol_id=139,
            idol_name="rinami",
            plan="sense",
            idol_stats={"vocal": 1600, "dance": 1900, "visual": 2700},
            initial_stamina=36,
            max_stamina=44,
            initial_genki=10,
            initial_good_condition=15,
            initial_concentration=10,
            total_turns=2,
            turn_schedule=[TurnMultiplierSpec("Vi", 40.0)] * 2,
            deck=[
                _make_card_config(db, 163, force_initial_hand_override=True),
                _make_card_config(db, 159, force_initial_hand_override=True),
                _make_card_config(db, 113, force_initial_hand_override=True),
                _make_card_config(db, 814),
                _make_card_config(db, 776),
                _make_card_config(db, 35),
            ],
            drinks=[_make_drink_config(db, 22), _make_drink_config(db, 20)],
            p_items=[_KNOWN_STAGE_P_ITEMS[425]],
        )
        env_t, _ = _run_exact_sense_lockstep(
            "139_drink20_159_163_tutor22_814",
            cfg_tutor,
            [_pick_drink(20), _pick_card(159), _pick_card(163), _pick_drink(22), _pick_card(814)],
            db=db,
            prune=True,
        )
        assert env_t.sim.score > 50_000

        # 2) #114/#70 Zeroing finisher #619 + #204 pending_extra_turns + effective_turns_remaining hold
        cfg_zfin = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="s619_204",
            p_idol_id=70,
            idol_name="sena",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
            initial_stamina=40,
            max_stamina=44,
            initial_genki=30,
            initial_good_condition=12,
            initial_concentration=10,
            total_turns=2,
            turn_schedule=[TurnMultiplierSpec("Vi", 40.0)] * 2,
            deck=[
                _make_card_config(db, 619, force_initial_hand_override=True),
                _make_card_config(db, 163, force_initial_hand_override=True),
                _make_card_config(db, 30, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(10)],
            ],
            drinks=[_make_drink_config(db, 12), _make_drink_config(db, 22)],
            p_items=[_KNOWN_STAGE_P_ITEMS[204]],
        )
        _run_exact_sense_lockstep(
            "619_zfin_204_pending_extra_turns",
            cfg_zfin,
            [_pick_card(163), _pick_card(30), _pick_card(35), _pick_card(35), _pick_card(35)],
            db=db,
            prune=True,
        )

        # 3) #158 Agitato (#884 + #494) & #89 Temari (#255 + #536) & Non-pidol #286/#287 (startOfStage addCardToHand)
        cfg_158 = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="s158",
            p_idol_id=158,
            idol_name="lilja158",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
            initial_stamina=40,
            max_stamina=44,
            initial_genki=20,
            initial_good_condition=10,
            total_turns=5,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 5,
            deck=[
                _make_card_config(db, 884, force_initial_hand_override=True),
                _make_card_config(db, 35, force_initial_hand_override=True),
                _make_card_config(db, 35, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(15)],
            ],
            drinks=[],
            p_items=[_KNOWN_STAGE_P_ITEMS[494]],
        )
        _run_exact_sense_lockstep(
            "158_agitato_884_494",
            cfg_158,
            [_pick_card(884), _pick_card(35), _pick_card(35), _pick_card(35)],
            db=db,
            prune=False,
        )

        cfg_286 = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="non_pidol_286_287",
            p_idol_id=139,
            idol_name="t",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
            initial_stamina=40,
            max_stamina=44,
            initial_genki=10,
            total_turns=3,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 3,
            deck=[_make_card_config(db, 35) for _ in range(10)],
            drinks=[_make_drink_config(db, 18)],
            p_items=[np_items[286], np_items[287]],
        )
        env_286, _ = _run_exact_sense_lockstep(
            "non_pidol_286_287_addCardToHand",
            cfg_286,
            [_pick_drink(18), _pick_card(111), _pick_card(131)],
            db=db,
            prune=False,
        )
        assert env_286.sim.turn == 2


# ---------------------------------------------------------------------------
# 5. Dynamic Card Slots (#246/#247 + Drink #19) Lockstep Parity
# ---------------------------------------------------------------------------


def test_dynamic_card_slots_246_247_drink19_parity_hand_cap_and_collision_spill():
    with GakumasDB("gakumas_library.db") as db:
        # 1) Collision spill (2 distinct unslotted mental SSR cards simultaneously) + hand cap=5 no-op
        cfg_col = BattleConfig(
            scenario_id="dyn_col",
            stage_name="dyn_col",
            p_idol_id=139,
            idol_name="t",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=40,
            max_stamina=44,
            initial_genki=50,
            initial_good_condition=20,
            initial_concentration=20,
            total_turns=3,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 3,
            deck=[
                _make_card_config(db, 247, force_initial_hand_override=True),
                _make_card_config(db, 35, force_initial_hand_override=True),
                _make_card_config(db, 35, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(10)],
            ],
            drinks=[_make_drink_config(db, 19), _make_drink_config(db, 19), _make_drink_config(db, 19)],
            p_items=[],
        )
        env_col = GakumasBattleEnv(cfg_col, db=db, prune_dominated_free_actions=False)
        rs_col = RustBattleEnvWrapper.from_python_env(env_col)
        py_obs, py_mask = env_col.reset(seed=1)
        rs_obs, rs_mask = rs_col.reset_from_python_env(env_col, seed=1)

        cdefs = rs_col.ir_dict["battle"]["card_defs"]
        ssr_pool = rs_col.ir_dict["battle"]["random_upgraded_ssr_pool"]
        dyn_set = set(rs_col.ir_dict["codec"]["dynamic_card_slots"])
        assert len(dyn_set) == 5
        unslotted_mentals = [
            did
            for did in ssr_pool
            if cdefs[did]["card_type"] == "mental"
            and not cdefs[did]["tags"]["has_unconditional_card_uses_gain"]
            and cdefs[did]["slot_id"] in dyn_set
        ]
        assert len(unslotted_mentals) >= 2
        d1, d2 = unslotted_mentals[0], unslotted_mentals[1]
        cid1, cid2 = cdefs[d1]["card_id"], cdefs[d2]["card_id"]

        spawn_q = [cid1, cid2]
        orig_choice = env_col.sim.rng.choice

        def _forced_choice(seq):
            if spawn_q and spawn_q[0] in seq:
                return spawn_q.pop(0)
            return orig_choice(seq)

        env_col.sim.rng.choice = _forced_choice
        rs_col.set_forced_random_card_def_ids([d1, d2])

        d19_aid = _pick_drink(19)(env_col, py_mask)
        assert d19_aid is not None
        for step_i in range(1, 4):
            py_obs, py_mask, py_rew, py_done, _ = env_col.step(d19_aid)
            rs_obs, rs_mask, rs_rew, rs_done, _ = rs_col.step(d19_aid)
            sd = _diff_step(
                step_i,
                d19_aid,
                py_obs,
                rs_obs,
                py_mask,
                rs_mask,
                _snapshot_python_state(env_col),
                rs_col.get_state(),
                py_reward=py_rew,
                rs_reward=rs_rew,
                py_done=py_done,
                rs_done=rs_done,
            )
            assert sd is None, f"dyn_col step {step_i} diff: {sd}"

        assert len(env_col.sim.hand) == 5
        dyn_legal_py = sorted(a for a in dyn_set if py_mask[a])
        dyn_legal_rs = sorted(a for a in dyn_set if rs_mask[a])
        assert len(dyn_legal_py) == 2 and dyn_legal_py == dyn_legal_rs

        # Play one of the collided dynamic-slot cards and confirm 0 diffs
        play_dyn_aid = dyn_legal_py[0]
        py_obs, py_mask, py_rew, py_done, _ = env_col.step(play_dyn_aid)
        rs_obs, rs_mask, rs_rew, rs_done, _ = rs_col.step(play_dyn_aid)
        sd_play = _diff_step(
            4,
            play_dyn_aid,
            py_obs,
            rs_obs,
            py_mask,
            rs_mask,
            _snapshot_python_state(env_col),
            rs_col.get_state(),
            py_reward=py_rew,
            rs_reward=rs_rew,
            py_done=py_done,
            rs_done=rs_done,
        )
        assert sd_play is None, f"dyn_col play spawned card diff: {sd_play}"

        # 2) Multi-seed automatic forced-spawn lockstep trace via run_step_parity_trace (#246/#247 + Drink #19)
        cfg_dyn = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="dyn_slots",
            p_idol_id=139,
            idol_name="rinami",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
            initial_stamina=40,
            max_stamina=44,
            initial_genki=40,
            initial_good_condition=15,
            initial_concentration=15,
            total_turns=4,
            turn_schedule=[TurnMultiplierSpec("Vi", 40.0)] * 4,
            deck=[
                _make_card_config(db, 247, force_initial_hand_override=True),
                _make_card_config(db, 246, force_initial_hand_override=True),
                _make_card_config(db, 35, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(15)],
            ],
            drinks=[_make_drink_config(db, 19), _make_drink_config(db, 19)],
            p_items=[_KNOWN_STAGE_P_ITEMS[425]],
        )
        env_dyn = GakumasBattleEnv(cfg_dyn, db=db, prune_dominated_free_actions=False)
        for s in range(5):
            trace = run_step_parity_trace(env_dyn, seed=s, max_steps=10, stop_on_first_diff=True)
            assert trace["ok"] is True, f"dyn_slots seed={s} diff: {trace['first_diff']}"
            assert trace["steps_checked"] >= 4


# ---------------------------------------------------------------------------
# 6. Planner Async-Pretrain Log Observability (Consumes Pretrain Before Disk Cache)
# ---------------------------------------------------------------------------


def test_live_battle_planner_async_pretrain_log_observability_before_disk_cache(tmp_path: Path, caplog):
    """When fast Rust async pretrain finishes & writes disk cache before Turn 1, _train_for_battle must
    consume pretrain metadata FIRST and log backend=rust + real elapsed_s + bestVal (not disk_cache / 0)."""
    cache_dir = str(tmp_path / "sense_pretrain_cache")
    caplog.set_level(logging.INFO, logger="demo.sim.live_battle_planner")

    def _make_sense_agent(db: GakumasDB, *, async_pretrain: bool) -> tuple[LocalHybridDecisionAgent, GameStateTracker]:
        agent = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(
                ppo_hidden_dim=32,
                ppo_episodes=256,  # >= 256 so disk_cache_path is active!
                ppo_episodes_per_update=32,
                ismcts_simulations=4,
                early_stop_patience=0,
                policy_cache_dir=cache_dir,
                async_pretrain_after_shop=async_pretrain,
                pretrain_join_timeout_s=60.0,
            ),
        )
        tracker = GameStateTracker(plan="sense", p_idol_id=139, scenario_id="hif_honsen")
        tracker.set_initial_loadout(
            p_idol_id=139,
            plan="sense",
            recommended_effect="goodConditionTurns",
            deck_ids=[812, 814, 163, 159, 776, 113, 105, 295],
            p_items=[{"item_id": 425, "canonical_name": "憧れ続けた輝き+", "mode": "stage"}],
            db=db,
        )
        tracker.idol_stats = {"vocal": 2000, "dance": 1800, "visual": 2600}
        tracker.max_stamina = 44
        tracker.stamina = 44
        agent.tracker = tracker
        return agent, tracker

    obs_t1 = ScreenObservation(
        scene_type="battle_turn",
        plan="sense",
        scenario_id="hif_honsen",
        week=7,
        turn=1,
        turns_remaining=9,
        stamina=44,
        max_stamina=44,
        genki=0,
        score=0,
        idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
        buffs={"goodConditionTurns": 0, "concentration": 0},
        cards=[
            RecognizedCard(
                card_id=159,
                name="アイドル魂+",
                type="mental",
                upgraded=True,
                playable=True,
                visual_playable=True,
                bbox=_bbox(10, 1000),
            )
        ],
        drinks=[RecognizedDrink(drink_id=12, name="ブーストエキス", playable=True, bbox=_bbox(20, 1480))],
        options=[{"choice_id": 0, "name": "SKIP"}],
    )

    with GakumasDB("gakumas_library.db") as db:
        pb = PromptBuilder(db)

        # 1) Spawn async pretrain at W6 shop exit -> wait for completion (writes disk cache .npz!)
        agent1, tracker1 = _make_sense_agent(db, async_pretrain=True)
        try:
            obs_shop = ScreenObservation(
                scene_type="shop",
                plan="sense",
                scenario_id="hif_honsen",
                week=6,
                total_weeks=9,
                week_activity="6日目 · 相談",
                p_points=10,
                stamina=44,
                max_stamina=44,
                idol_stats={"vocal": 2000, "dance": 1800, "visual": 2600},
                drinks=[RecognizedDrink(drink_id=12, name="ブーストエキス", playable=True, bbox=_bbox(20, 80))],
                options=[{"choice_id": 0, "name": "終了", "title": "終了 (离开商店)"}],
            )
            agent1.decide(
                "",
                [
                    LegalAction(
                        choice_id=0,
                        action_type="select_option",
                        description="終了 (离开商店)",
                        bbox=_bbox(),
                        payload={"name": "終了", "title": "終了 (离开商店)"},
                    )
                ],
                obs=obs_shop,
            )

            deadline = time.perf_counter() + 30.0
            while time.perf_counter() < deadline and agent1.battle_planner.get_pretrain_status().get("status") != "ready":
                time.sleep(0.05)
            st = agent1.battle_planner.get_pretrain_status()
            assert st["status"] == "ready" and st.get("backend") == "rust"

            # Verify disk cache file was ALREADY created by worker before Turn 1
            assert len(list(Path(cache_dir).glob("*.npz"))) == 1

            # Enter Turn 1 with EXACT same cache key -> must consume pretrain metadata BEFORE disk cache!
            _, acts1 = pb.build_prompt(obs_t1, tracker1)
            caplog.clear()
            dec1 = agent1.decide("", acts1, obs=obs_t1)
            assert dec1.choice_id in {a.choice_id for a in acts1}
            assert agent1.battle_planner._last_train_cache_hit == "async_pretrain"
            assert agent1.battle_planner._last_train_backend == "rust"
            assert agent1.battle_planner._last_train_summary["best_val_mean"] > 0.0
            assert any(
                "Trained battle PPO+ISMCTS policy" in r.message
                and "backend=rust" in r.message
                and "cacheHit=async_pretrain" in r.message
                for r in caplog.records
            )
        finally:
            agent1.battle_planner.close()

        # 2) Control: fresh agent with NO pretrain job still hits disk cache cleanly
        agent2, tracker2 = _make_sense_agent(db, async_pretrain=False)
        try:
            _, acts2 = pb.build_prompt(obs_t1, tracker2)
            dec2 = agent2.decide("", acts2, obs=obs_t1)
            assert dec2.choice_id in {a.choice_id for a in acts2}
            assert agent2.battle_planner._last_train_cache_hit == "disk"
            assert agent2.battle_planner._last_train_backend == "disk_cache"
        finally:
            agent2.battle_planner.close()


# ---------------------------------------------------------------------------
# 7. 2000-Episode Sense H.I.F Round 2 PPO Benchmark & Cross-Eval Quality Parity
# ---------------------------------------------------------------------------


def test_2000_episode_sense_hif_round2_benchmark_and_cross_eval_parity():
    ppo_cfg = MaskablePPOConfig(
        hidden_dim=128,
        total_episodes=2000,
        episodes_per_update=32,
        ppo_epochs=4,
        minibatch_size=256,
        val_interval_updates=10,
        val_episodes=16,
        seed=2026,
    )
    eval_seeds = [95000 + i for i in range(64)]

    with GakumasDB("gakumas_library.db") as db:
        cfg = _build_sense_hif_round2_preset(db)
        env = GakumasBattleEnv(cfg, db=db)
        ok, reasons = check_rust_support(env)
        assert ok and reasons == [], f"Sense R2 benchmark unsupported: {reasons}"
        assert len(env.codec.dynamic_card_slots) == 5

        t0 = time.perf_counter()
        rs_net, rs_summary = train_ppo_with_rust(env, ppo_cfg, require_rust=True)
        rs_wall = time.perf_counter() - t0
        assert rs_summary["backend"] == "rust"
        assert rs_summary["episodes_trained"] == 2000
        assert rs_summary["fallback_reasons"] == []

        t1 = time.perf_counter()
        py_trainer = MaskablePPOTrainer(env, ppo_cfg)
        py_net, py_summary = py_trainer.train()
        py_wall = time.perf_counter() - t1
        assert py_summary["episodes_trained"] == 2000

        speedup = py_wall / max(rs_wall, 1e-6)
        assert speedup >= 5.0, f"Expected >=5x Sense Rust speedup, got {speedup:.2f}x (py={py_wall:.2f}s, rs={rs_wall:.2f}s)"

        eval_trainer = MaskablePPOTrainer(env, ppo_cfg)
        eval_trainer.net.set_weights(rs_net.get_weights())
        rs_on_py = eval_trainer.evaluate_greedy(eval_seeds)

        eval_trainer.net.set_weights(py_net.get_weights())
        py_on_py = eval_trainer.evaluate_greedy(eval_seeds)

        assert rs_on_py["mean"] > 500_000.0, f"Weak Sense Rust policy in Python env: {rs_on_py}"
        assert rs_on_py["mean"] >= 0.85 * py_on_py["mean"], (
            f"Sense Rust-trained mean ({rs_on_py['mean']:.1f}) lagged Python baseline ({py_on_py['mean']:.1f})"
        )
