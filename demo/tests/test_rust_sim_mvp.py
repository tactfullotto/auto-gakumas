"""Comprehensive verification suite for Rust-accelerated Gakumas sim, IR v1, and Maskable PPO MVP.

Covers:
1. IR v1 compilation, schema/version validation, and automatic fallback to pure Python.
2. Exact f64 PPO forward/backward mathematical parity & multi-thread determinism.
3. Step-by-step differential simulator & RL environment parity against Python `GakumasBattleEnv`.
4. Real 2000-episode Logic H.I.F PPO end-to-end speedup benchmark & cross-evaluation quality parity.
8. Logic `#163` (`memory_passives`, `draw_on_play`) parity & `LiveBattlePlanner` sync/async/cache/fallback integration.
9. Manual PPO backend selector (`auto` / `rust` / `python`), disk cache isolation, async pretrain, and CLI forwarding.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
import random
import time
from typing import Callable, List, Optional

import numpy as np
import pytest

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.prompt import PromptBuilder
from demo.core.tracker import GameStateTracker
from demo.schemas import BoundingBox, LegalAction, RecognizedCard, RecognizedDrink, ScreenObservation
from demo.sim import live_battle_planner, rust_bridge
from demo.sim.live_battle_planner import (
    LiveBattlePlannerConfig,
    VALID_PPO_BACKENDS,
    normalize_ppo_backend,
)
from demo.sim.battle_simulator import (
    BattleConfig,
    CardConfig,
    PItemConfig,
    TurnMultiplierSpec,
    _build_hif_p_items,
    _build_hiro_125_hif_p_items,
    _build_lilja_141_hif_p_items,
    _build_misuzu_163_unupgraded_p_item,
    _build_sena_126_hif_p_items,
    _build_sena_155_hif_p_items,
    _build_temari_138_hif_p_items,
    _build_ume_136_hif_p_items,
    _build_ume_146_hif_p_items,
    _make_card_config,
    _make_drink_config,
    build_last_run_hif_preset,
)
from demo.sim.maskable_ppo import MaskablePPOConfig, MaskablePPOTrainer, PolicyValueNet
from demo.sim.rl_env import GakumasBattleEnv
from demo.sim.rust_bridge import (
    RustBattleEnvWrapper,
    RustMaskablePPOTrainer,
    _diff_step,
    _snapshot_python_state,
    is_rust_available,
    ppo_forward_backward_parity,
    train_ppo_with_rust,
)
from demo.sim.rust_ir import (
    IR_VERSION,
    check_rust_support,
    compile_env_to_ir_dict,
    compile_env_to_ir_json,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


def _run_exact_lockstep(
    name: str,
    cfg: BattleConfig,
    choosers: List[Callable[[GakumasBattleEnv, np.ndarray], Optional[int]]],
    *,
    db: GakumasDB,
    prune: bool = False,
    mot_weight: float = 0.0,
) -> tuple[GakumasBattleEnv, RustBattleEnvWrapper]:
    env = GakumasBattleEnv(
        cfg,
        db=db,
        prune_dominated_free_actions=prune,
        motivation_cost_weight=mot_weight,
    )
    ok, reasons = check_rust_support(env)
    assert ok and reasons == [], f"{name}: unexpected unsupported reasons: {reasons}"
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
            f"{name} step {step_idx}: chooser returned None; "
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


def _run_random_lockstep(
    cfg: BattleConfig,
    *,
    db: GakumasDB,
    prune: bool,
    mot_weight: float = 0.0,
    n_seeds: int = 20,
    seed_offset: int = 0,
    skip_rng_ambiguous_cards: tuple[int, ...] = (713,),
) -> int:
    """Run seeded random legal actions in lockstep until reshuffle/done, asserting 0 diffs."""
    env = GakumasBattleEnv(
        cfg,
        db=db,
        prune_dominated_free_actions=prune,
        motivation_cost_weight=mot_weight,
    )
    ok, reasons = check_rust_support(env)
    assert ok and reasons == [], f"Unexpected unsupported reasons: {reasons}"
    rs_env = RustBattleEnvWrapper.from_python_env(env)

    total_steps = 0
    for s in range(n_seeds):
        seed = seed_offset + s
        py_obs, py_mask = env.reset(seed=seed)
        rs_obs, rs_mask = rs_env.reset_from_python_env(env, seed=seed)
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
        assert d0 is None, f"seed={seed} reset diff: {d0}"

        arng = random.Random(30000 + seed)
        done = False
        step = 0
        while not done and step < 120:
            legal = [int(a) for a in np.flatnonzero(py_mask)]
            if not legal:
                break
            sim = env.sim
            assert sim is not None
            troubles_active = sum(
                1
                for z in (sim.hand, sim.draw_pile, sim.discard_pile)
                for c in z
                if c.cfg.card_type == "trouble" or c.cfg.base_id == 23
            )
            pidol_cands = sum(
                1
                for z in (sim.draw_pile, sim.discard_pile)
                for c in z
                if c.cfg.source_type == "pIdol" or (c.cfg.is_signature and c.cfg.rarity != "L")
            )
            safe_legal: List[int] = []
            for a in legal:
                sp = env.codec.specs[a]
                if sp.kind == "card" and sp.card_key is not None:
                    cid = sp.card_key[0]
                    if cid in skip_rng_ambiguous_cards and len(sim.draw_pile) > 0:
                        continue
                    if sp.card_key[2] and troubles_active > 1:
                        continue
                elif sp.kind == "drink":
                    if sp.drink_id == 13 and pidol_cands > 1:
                        continue
                safe_legal.append(a)
            if not safe_legal:
                break

            aid = arng.choice(safe_legal)
            prev_reshuffle = sim.reshuffle_count
            py_obs, py_mask, py_rew, py_done, _ = env.step(aid)
            rs_obs, rs_mask, rs_rew, rs_done, _ = rs_env.step(aid)
            step += 1
            if env.sim.reshuffle_count > prev_reshuffle:
                # Python MT19937 and Rust Xoshiro256++ permute reshuffled discard piles differently.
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
            assert sd is None, f"seed={seed} step={step} act={env.codec.specs[aid].label} diff: {sd}"
            total_steps += 1
            done = py_done or rs_done

    assert total_steps > 0
    return total_steps


# ---------------------------------------------------------------------------
# 1. IR Compilation, Schema Validation & Auto-Fallback Tests
# ---------------------------------------------------------------------------


def test_ir_compiles_hif_presets_and_rejects_invalid_ir():
    assert is_rust_available(), "gakumas_sim_rs extension must be built and importable on Python 3.12"
    rust_mod = rust_bridge.get_rust_module()
    assert rust_mod is not None

    with GakumasDB("gakumas_library.db") as db:
        for stage in ("round1", "round2"):
            cfg = build_last_run_hif_preset(db=db, stage=stage)
            env = GakumasBattleEnv(cfg, db=db)
            supported, reasons = check_rust_support(env)
            assert supported is True, f"stage={stage} unsupported: {reasons}"
            assert reasons == []

            ppo_cfg = MaskablePPOConfig(total_episodes=32, episodes_per_update=16, val_episodes=4, seed=2026)
            ir_dict, compile_reasons = compile_env_to_ir_dict(env, ppo_cfg=ppo_cfg, strict=True)
            assert compile_reasons == []
            assert ir_dict["ir_version"] == IR_VERSION == 1
            assert ir_dict["features"]["obs_dim"] == env.obs_dim
            assert ir_dict["codec"]["num_actions"] == env.num_actions
            assert ir_dict["ppo"]["total_episodes"] == 32

            ir_json = compile_env_to_ir_json(env, ppo_cfg=ppo_cfg, strict=True)
            assert json.loads(ir_json)["ir_version"] == 1

            # Verify Rust rejects wrong IR version and malformed JSON cleanly with ValueError
            if stage == "round2":
                bad_ver = dict(ir_dict)
                bad_ver["ir_version"] = 2
                with pytest.raises(ValueError, match="Unsupported IR version"):
                    rust_mod.RustBattleEnv(json.dumps(bad_ver))
                with pytest.raises(ValueError, match="Unsupported IR version"):
                    rust_mod.train_ppo_from_ir(json.dumps(bad_ver), 1)
                with pytest.raises(ValueError):
                    rust_mod.RustBattleEnv("{not valid json")


def test_synthetic_unsupported_opcodes_and_mechanics_trigger_clean_fallback():
    tiny_ppo = MaskablePPOConfig(
        hidden_dim=32,
        total_episodes=8,
        episodes_per_update=4,
        ppo_epochs=1,
        minibatch_size=32,
        val_interval_updates=2,
        val_episodes=2,
        seed=77,
    )
    with GakumasDB("gakumas_library.db") as db:
        base_cfg = build_last_run_hif_preset(db=db, stage="round1")

        # 1. Synthetic unsupported AST call, assignment lhs, expr ident, target ident, and phase
        cfg_bad_ast = copy.deepcopy(base_cfg)
        bad_card = CardConfig(
            card_id=999901,
            name="SyntheticUnsupportedCard",
            base_id=999901,
            upgraded_id=None,
            card_type="mental",
            rarity="SSR",
            upgraded=True,
            limit_count=1,
            force_initial_hand=False,
            p_idol_id=None,
            is_signature=False,
            parsed_effects={
                "conditions": [
                    {
                        "type": "comparison",
                        "op": ">=",
                        "left": {"type": "identifier", "name": "cosmicBonus"},
                        "right": {"type": "number", "value": 1},
                    }
                ],
                "cost": [],
                "actions": [
                    {
                        "actions": [
                            {"type": "call", "name": "alienCustomEffect", "args": []},
                            {
                                "type": "assignment",
                                "lhs": "mysteryGauge",
                                "op": "+=",
                                "rhs": {"type": "number", "value": 3},
                            },
                            {
                                "type": "call",
                                "name": "removeRandom",
                                "target": {"type": "identifier", "name": "quantumZone"},
                                "args": [],
                            },
                        ]
                    }
                ],
                "effects": [
                    {
                        "phase": "alienPhase",
                        "conditions": [],
                        "actions": [{"type": "identifier", "name": "drawCard"}],
                    }
                ],
            },
        )
        cfg_bad_ast.deck.append(bad_card)
        env_bad_ast = GakumasBattleEnv(cfg_bad_ast, db=db)

        supported, reasons = check_rust_support(env_bad_ast)
        assert supported is False
        joined = " | ".join(reasons)
        assert "unsupported_expr_ident" in joined and "cosmicBonus" in joined
        assert "unsupported_action_call" in joined and "alienCustomEffect" in joined
        assert "unsupported_assign_lhs" in joined and "mysteryGauge" in joined
        assert "unsupported_target_ident" in joined and "quantumZone" in joined
        assert "unsupported_phase" in joined and "alienPhase" in joined

        with pytest.raises(ValueError, match="Unsupported features"):
            compile_env_to_ir_json(env_bad_ast, strict=True)
        with pytest.raises(ValueError, match="unsupported"):
            train_ppo_with_rust(env_bad_ast, tiny_ppo, require_rust=True)

        net_fb, summary_fb = train_ppo_with_rust(env_bad_ast, tiny_ppo, allow_fallback=True)
        assert summary_fb["backend"] == "python"
        assert summary_fb["episodes_trained"] == 8
        assert len(summary_fb["fallback_reasons"]) >= 5
        assert isinstance(net_fb, PolicyValueNet)
        obs0, mask0 = env_bad_ast.reset(seed=0)
        aid, _, _ = net_fb.select_action(obs0, mask0, greedy=True)
        assert mask0[aid]

        # 2. Stage 2 supported dynamic-slot mechanic: Drink #19 (青汁) now runs natively in Rust
        cfg_drink19 = copy.deepcopy(base_cfg)
        cfg_drink19.drinks.append(_make_drink_config(db, 19))
        env_drink19 = GakumasBattleEnv(cfg_drink19, db=db)
        sup19, reasons19 = check_rust_support(env_drink19)
        assert sup19 is True and reasons19 == []
        _, sum19 = train_ppo_with_rust(env_drink19, tiny_ppo, require_rust=True)
        assert sum19["backend"] == "rust"
        assert sum19["fallback_reasons"] == []

        # 3. Unsupported plan ("anomaly") -> clean auto-fallback
        cfg_anom = copy.deepcopy(base_cfg)
        cfg_anom.plan = "anomaly"
        env_anom = GakumasBattleEnv(cfg_anom, db=db)
        sup_a, reasons_a = check_rust_support(env_anom)
        assert sup_a is False
        assert any("unsupported_plan:anomaly" in r for r in reasons_a)
        _, sum_a = train_ppo_with_rust(env_anom, tiny_ppo, allow_fallback=True)
        assert sum_a["backend"] == "python"
        assert any("unsupported_plan:anomaly" in r for r in sum_a["fallback_reasons"])

        # 4. Unverified legacy hardcoded P-item -> clean auto-fallback
        cfg_pitem = copy.deepcopy(base_cfg)
        cfg_pitem.p_items.append(
            PItemConfig(
                item_id=999999,
                name="SyntheticHardcodedLegacyItem",
                mode="stage",
                grant_indirect_gi=5,
                trigger_on_nth_card_in_turn=3,
            )
        )
        env_pitem = GakumasBattleEnv(cfg_pitem, db=db)
        sup_p, reasons_p = check_rust_support(env_pitem)
        assert sup_p is False
        assert any("unsupported_hardcoded_p_item:999999" in r for r in reasons_p)


def test_missing_rust_module_and_runtime_error_auto_fallback(monkeypatch):
    tiny_ppo = MaskablePPOConfig(
        hidden_dim=32,
        total_episodes=8,
        episodes_per_update=4,
        ppo_epochs=1,
        minibatch_size=32,
        val_interval_updates=2,
        val_episodes=2,
        seed=88,
    )
    with GakumasDB("gakumas_library.db") as db:
        cfg = build_last_run_hif_preset(db=db, stage="round1")
        env = GakumasBattleEnv(cfg, db=db)

        # Case A: Rust module unavailable
        monkeypatch.setattr(rust_bridge, "get_rust_module", lambda force_reload=False: None)
        monkeypatch.setattr(rust_bridge, "get_rust_import_error", lambda: "ModuleNotFoundError: simulated")
        _, sum_missing = train_ppo_with_rust(env, tiny_ppo, allow_fallback=True)
        assert sum_missing["backend"] == "python"
        assert any("rust_module_unavailable" in r for r in sum_missing["fallback_reasons"])
        with pytest.raises(RuntimeError, match="Rust backend required"):
            train_ppo_with_rust(env, tiny_ppo, require_rust=True)

        # Case B: Rust runtime error during training
        class _FailingMod:
            @staticmethod
            def train_ppo_from_ir(ir_json: str, num_threads=None):
                raise RuntimeError("simulated rust failure")

        monkeypatch.setattr(rust_bridge, "get_rust_module", lambda force_reload=False: _FailingMod())
        _, sum_err = train_ppo_with_rust(env, tiny_ppo, allow_fallback=True)
        assert sum_err["backend"] == "python"
        assert any("rust_runtime_error" in r and "simulated rust failure" in r for r in sum_err["fallback_reasons"])
        with pytest.raises(RuntimeError, match="simulated rust failure"):
            train_ppo_with_rust(env, tiny_ppo, require_rust=True)


# ---------------------------------------------------------------------------
# 2. PPO Mathematical Parity & Determinism Tests
# ---------------------------------------------------------------------------


def test_ppo_forward_backward_math_parity_f64():
    net = PolicyValueNet(obs_dim=274, num_actions=25, hidden_dim=128, seed=42)
    rng = np.random.default_rng(12345)
    batch_size = 64

    obs = rng.normal(0.0, 2.5, size=(batch_size, 274))
    masks = rng.random((batch_size, 25)) < 0.35
    for i in range(batch_size):
        if i < 4:
            # Single legal action -> exact 0 entropy branch
            masks[i, :] = False
            masks[i, i % 25] = True
        elif i < 8:
            # All actions legal
            masks[i, :] = True
        elif not np.any(masks[i]):
            masks[i, 0] = True

    actions = np.array(
        [int(rng.choice(np.flatnonzero(masks[i]))) for i in range(batch_size)],
        dtype=np.int64,
    )
    # Inject large logit offsets to stress masked log-softmax stability
    net.params["bp"] = net.params["bp"] + rng.uniform(-30.0, 30.0, size=25)

    # Mix unclipped & heavily clipped ratios, positive/negative/zero advantages, and both Huber regimes
    old_log_probs = rng.uniform(-8.0, -0.05, size=batch_size)
    advantages = rng.normal(0.0, 2.0, size=batch_size)
    advantages[0] = 0.0
    advantages[1] = 3.5
    advantages[2] = -3.5
    returns = rng.normal(0.0, 4.0, size=batch_size)

    parity = ppo_forward_backward_parity(
        net,
        obs,
        masks,
        actions,
        old_log_probs,
        advantages,
        returns,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.015,
        huber_delta=0.5,
    )

    assert parity["logits_max_diff"] < 1e-12, f"logits diff: {parity['logits_max_diff']}"
    assert parity["values_max_diff"] < 1e-12, f"values diff: {parity['values_max_diff']}"
    for stat_k, stat_diff in parity["stat_diffs"].items():
        assert stat_diff < 1e-12, f"stat {stat_k} diff: {stat_diff}"
    for param_k, grad_diff in parity["grad_max_diffs"].items():
        assert grad_diff < 1e-12, f"grad {param_k} diff: {grad_diff}"
    assert parity["overall_max_diff"] < 1e-12


def test_rust_ppo_thread_determinism_early_stop_and_npz_roundtrip(tmp_path):
    with GakumasDB("gakumas_library.db") as db:
        cfg = build_last_run_hif_preset(db=db, stage="round2")
        env = GakumasBattleEnv(cfg, db=db)

        # Bit-for-bit identical weights across num_threads=1 and num_threads=4
        ppo_det = MaskablePPOConfig(
            hidden_dim=64,
            total_episodes=96,
            episodes_per_update=32,
            ppo_epochs=2,
            val_interval_updates=2,
            val_episodes=6,
            seed=2026,
        )
        net_1t, sum_1t = train_ppo_with_rust(env, ppo_det, num_threads=1, require_rust=True)
        net_4t, sum_4t = train_ppo_with_rust(env, ppo_det, num_threads=4, require_rust=True)
        assert sum_1t["backend"] == "rust" and sum_4t["backend"] == "rust"
        assert sum_1t["best_val_mean"] == sum_4t["best_val_mean"]
        for pname in PolicyValueNet.PARAM_NAMES:
            np.testing.assert_array_equal(net_1t.params[pname], net_4t.params[pname])

        # RustMaskablePPOTrainer drop-in API + progress_callback + early stopping + save/load npz
        cb_records: List[dict] = []
        ppo_es = MaskablePPOConfig(
            hidden_dim=64,
            total_episodes=320,
            episodes_per_update=32,
            ppo_epochs=2,
            val_interval_updates=1,
            val_episodes=4,
            early_stop_patience=2,
            early_stop_min_episodes=64,
            early_stop_min_rel_delta=0.5,
            seed=2026,
        )
        trainer = RustMaskablePPOTrainer(env, ppo_es, num_threads=2, require_rust=True)
        sup, rsns = trainer.check_support()
        assert sup is True and rsns == []
        trained_net, es_summary = trainer.train(progress_callback=cb_records.append)
        assert es_summary["backend"] == "rust"
        assert es_summary["stopped_early"] is True
        assert es_summary["episodes_trained"] < 320
        assert len(cb_records) == len(es_summary["history"])

        ev = trainer.evaluate_greedy([50000, 50001, 50002, 50003])
        assert ev["mean"] > 0.0

        npz_path = tmp_path / "rust_trained_policy.npz"
        trained_net.save_npz(npz_path)
        reloaded = PolicyValueNet.load_npz(npz_path)
        for pname in PolicyValueNet.PARAM_NAMES:
            np.testing.assert_array_equal(trained_net.params[pname], reloaded.params[pname])


# ---------------------------------------------------------------------------
# 3. Simulator & Environment Differential Parity Tests
# ---------------------------------------------------------------------------


def test_differential_random_traces_hif_round1_and_round2():
    with GakumasDB("gakumas_library.db") as db:
        cfg_r2 = build_last_run_hif_preset(db=db, stage="round2")
        steps_r2_t = _run_random_lockstep(cfg_r2, db=db, prune=True, mot_weight=0.0, n_seeds=25)
        steps_r2_f = _run_random_lockstep(cfg_r2, db=db, prune=False, mot_weight=0.0, n_seeds=25)
        steps_r2_pbrs = _run_random_lockstep(cfg_r2, db=db, prune=True, mot_weight=0.05, n_seeds=15)

        cfg_r1 = build_last_run_hif_preset(db=db, stage="round1")
        steps_r1_t = _run_random_lockstep(cfg_r1, db=db, prune=True, mot_weight=0.0, n_seeds=15)
        steps_r1_f = _run_random_lockstep(cfg_r1, db=db, prune=False, mot_weight=0.0, n_seeds=15)

        assert steps_r2_t >= 150
        assert steps_r2_f >= 150
        assert steps_r2_pbrs >= 100
        assert steps_r1_t >= 40
        assert steps_r1_f >= 30


def test_differential_deterministic_logic_mechanics_and_triggers():
    with GakumasDB("gakumas_library.db") as db:
        # A. Turn 1-2: #159 -> #129 (memory trouble exile + #404 Saki bento + EOT ceil == 400) -> Turn 2 upgradeHand #136->#137
        cfg_a = BattleConfig(
            scenario_id="diff_a",
            stage_name="saki_bento_upgrade",
            p_idol_id=163,
            idol_name="test",
            plan="logic",
            idol_stats={"vocal": 2730, "dance": 1572, "visual": 1849},
            initial_stamina=33,
            max_stamina=44,
            initial_genki=0,
            initial_good_impression=6,
            initial_motivation=6,
            total_turns=4,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 4,
            deck=[
                _make_card_config(db, 159, force_initial_hand_override=True),
                _make_card_config(db, 129, force_initial_hand_override=True, exiles_trouble_on_play=True),
                _make_card_config(db, 127, force_initial_hand_override=True),
                *[_make_card_config(db, 136) for _ in range(6)],
                _make_card_config(db, 23),
            ],
            drinks=[],
            p_items=_build_hif_p_items(include_cheering_stick=False),
        )
        env_a, _ = _run_exact_lockstep(
            "A_159_129_404_upgradeHand",
            cfg_a,
            [_pick_card(159), _pick_card(129), _pick_card(137)],
            db=db,
            prune=False,
        )
        assert env_a.sim.p_item_trigger_counts[404] == 1
        assert any(c.cfg.card_id == 23 for c in env_a.sim.exhaust_pile)

        # B. #920 Replay + #509 4-direct-GI + #404 + #159 nullifyDebuff blocking Drink #25 + #778 5T TTL expiry
        cfg_b = BattleConfig(
            scenario_id="diff_b",
            stage_name="920_replay_509_778_d25",
            p_idol_id=163,
            idol_name="test",
            plan="logic",
            idol_stats={"vocal": 2730, "dance": 1572, "visual": 1849},
            initial_stamina=33,
            max_stamina=44,
            initial_genki=30,
            initial_good_impression=10,
            initial_motivation=40,
            total_turns=7,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 7,
            deck=[
                _make_card_config(db, 159, force_initial_hand_override=True),
                _make_card_config(db, 137, force_initial_hand_override=True, free_extra_use_first_play=True),
                _make_card_config(db, 299, force_initial_hand_override=True),
                _make_card_config(db, 920, force_initial_hand_override=True, free_extra_use_first_play=True),
                _make_card_config(db, 778, force_initial_hand_override=True),
                *[_make_card_config(db, 299) for _ in range(25)],
            ],
            drinks=[_make_drink_config(db, 25), _make_drink_config(db, 25)],
            p_items=_build_hif_p_items(include_cheering_stick=False),
        )
        env_b, _ = _run_exact_lockstep(
            "B_920_replay_509_778_d25_TTL",
            cfg_b,
            [
                _pick_card(159),
                _pick_card(920),
                _pick_card(137),
                _pick_card(299),
                _pick_drink(25),
                _pick_card(778),
                _pick_card(299),
                _pick_card(299),
                _pick_end_turn(),
                _pick_card(299),
                _pick_end_turn(),
                _pick_card(299),
                _pick_end_turn(),
                _pick_card(299),
                _pick_end_turn(),
                _pick_card(299),
                _pick_end_turn(),
                _pick_card(299),
                _pick_end_turn(),
            ],
            db=db,
            prune=False,
        )
        assert env_b.sim.p_item_trigger_counts[509] >= 2
        assert env_b.sim.p_item_trigger_counts[404] == 1

        # C. Condition snapshot semantics (#127 mentalCardUsed +1 -> GI=10 before #299 snapshot; #173 GI gain buff)
        cfg_c = BattleConfig(
            scenario_id="diff_c",
            stage_name="snapshot_127_299_173",
            p_idol_id=163,
            idol_name="test",
            plan="logic",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=33,
            max_stamina=44,
            initial_genki=20,
            initial_good_impression=4,
            initial_motivation=10,
            total_turns=3,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 3,
            deck=[
                _make_card_config(db, 127, force_initial_hand_override=True, free_extra_use_first_play=True),
                _make_card_config(db, 299, force_initial_hand_override=True),
                _make_card_config(db, 173, force_initial_hand_override=True),
                *[_make_card_config(db, 179) for _ in range(10)],
            ],
            drinks=[],
            p_items=[],
        )
        env_c, _ = _run_exact_lockstep(
            "C_snapshot_127_299_173",
            cfg_c,
            [_pick_card(127), _pick_card(299), _pick_card(173)],
            db=db,
            prune=False,
        )
        assert abs(env_c.sim.total_gi_gain_buff() - 0.5) < 1e-6

        # D. Stacked Drink #25 x2 carry-over (only active cards consume #25; 2nd #25 survives to Turn 2)
        cfg_d = BattleConfig(
            scenario_id="diff_d",
            stage_name="stacked_d25",
            p_idol_id=163,
            idol_name="test",
            plan="logic",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=33,
            max_stamina=44,
            initial_genki=30,
            initial_good_impression=10,
            initial_motivation=10,
            total_turns=4,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 4,
            deck=[
                _make_card_config(db, 778, force_initial_hand_override=True, free_extra_use_first_play=True),
                _make_card_config(db, 299, force_initial_hand_override=True),
                _make_card_config(db, 179, force_initial_hand_override=True),
                *[_make_card_config(db, 922) for _ in range(15)],
            ],
            drinks=[_make_drink_config(db, 25), _make_drink_config(db, 25)],
            p_items=[],
        )
        env_d, _ = _run_exact_lockstep(
            "D_stacked_drink25",
            cfg_d,
            [
                _pick_drink(25),
                _pick_drink(25),
                _pick_card(778),
                _pick_card(299),
                _pick_end_turn(),
                _pick_card(922),
                _pick_end_turn(),
            ],
            db=db,
            prune=False,
        )
        assert env_d.sim.buffs["doubleCostTurns"] == 0 and env_d.sim.turn == 4

        # E. #161 exchangeHand + #297 cost + #713 spawning #23 on empty draw pile
        cfg_e = BattleConfig(
            scenario_id="diff_e",
            stage_name="exchange_161",
            p_idol_id=163,
            idol_name="test",
            plan="logic",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=33,
            max_stamina=44,
            initial_genki=0,
            initial_good_impression=6,
            initial_motivation=6,
            total_turns=3,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 3,
            deck=[
                _make_card_config(db, 161, force_initial_hand_override=True),
                _make_card_config(db, 297, force_initial_hand_override=True),
                _make_card_config(db, 713, force_initial_hand_override=True),
                _make_card_config(db, 179),
                _make_card_config(db, 179),
                _make_card_config(db, 179),
            ],
            drinks=[_make_drink_config(db, 25)],
            p_items=[],
        )
        _run_exact_lockstep(
            "E_161_exchange_and_297",
            cfg_e,
            [_pick_card(297), _pick_card(161), _pick_card(179)],
            db=db,
            prune=False,
        )

        cfg_f = BattleConfig(
            scenario_id="diff_f",
            stage_name="spawn_23_empty_draw",
            p_idol_id=163,
            idol_name="test",
            plan="logic",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=33,
            max_stamina=44,
            initial_genki=10,
            initial_good_impression=6,
            initial_motivation=6,
            total_turns=2,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 2,
            deck=[
                _make_card_config(db, 713, force_initial_hand_override=True),
                _make_card_config(db, 179, force_initial_hand_override=True),
                _make_card_config(db, 179, force_initial_hand_override=True),
            ],
            drinks=[],
            p_items=[],
        )
        _run_exact_lockstep("F_713_spawn_23", cfg_f, [_pick_card(713)], db=db, prune=False)

        # G. Mandatory trouble exile (#23) on non-final turn vs legal voluntary END_TURN (+2 HP) on final turn
        cfg_g = BattleConfig(
            scenario_id="diff_g",
            stage_name="trouble_mandatory",
            p_idol_id=163,
            idol_name="test",
            plan="logic",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=30,
            max_stamina=44,
            initial_genki=0,
            initial_good_impression=5,
            initial_motivation=5,
            total_turns=2,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 2,
            deck=[
                _make_card_config(db, 23, force_initial_hand_override=True),
                _make_card_config(db, 179, force_initial_hand_override=True),
                _make_card_config(db, 179, force_initial_hand_override=True),
                _make_card_config(db, 23),
                _make_card_config(db, 23),
                _make_card_config(db, 23),
            ],
            drinks=[],
            p_items=[],
        )
        for prune_flag in (False, True):
            env_g, _ = _run_exact_lockstep(
                f"G_trouble_prune_{prune_flag}",
                cfg_g,
                [_pick_card(23), _pick_end_turn()],
                db=db,
                prune=prune_flag,
            )
            assert env_g.sim.stamina == 32


def test_differential_logic_p_item_families_schedule_and_error_guards():
    with GakumasDB("gakumas_library.db") as db:
        # 1. Ume #136 stick (#9136) Turn 3 EOT + #800 genki==0 rebound + #171 extra turn schedule extension + #153
        cfg_ume = BattleConfig(
            scenario_id="pitem_ume136",
            stage_name="ume136",
            p_idol_id=136,
            idol_name="ume",
            plan="logic",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=40,
            max_stamina=44,
            initial_genki=25,
            initial_good_impression=4,
            initial_motivation=10,
            total_turns=5,
            turn_schedule=[
                TurnMultiplierSpec("Vo", 40.0),
                TurnMultiplierSpec("Vi", 35.0),
                TurnMultiplierSpec("Da", 20.0),
                TurnMultiplierSpec("Vi", 35.0),
                TurnMultiplierSpec("Vo", 40.0),
            ],
            deck=[
                _make_card_config(db, 800, force_initial_hand_override=True),
                _make_card_config(db, 171, force_initial_hand_override=True),
                _make_card_config(db, 153, force_initial_hand_override=True),
                *[_make_card_config(db, 179) for _ in range(18)],
            ],
            drinks=[_make_drink_config(db, 24)],
            p_items=_build_ume_136_hif_p_items(include_upgraded=False),
        )
        env_ume, _ = _run_exact_lockstep(
            "PItem_ume136_9136_171",
            cfg_ume,
            [
                _pick_drink(24),
                _pick_card(171),
                _pick_card(800),
                _pick_card(179),
                _pick_card(179),
                _pick_card(179),
                _pick_card(179),
                _pick_card(179),
            ],
            db=db,
            prune=True,
        )
        assert env_ume.sim.turn == 6 and env_ume.sim.turns_remaining == 0

        # 2. Senobi #772 delayed burst + Daydreaming #517 + #508 unupgraded P-item + Drinks #25/#24/#18/#11
        deck_senobi = [
            _make_card_config(db, 772, force_initial_hand_override=True),
            _make_card_config(db, 517, force_initial_hand_override=True),
            _make_card_config(db, 153, force_initial_hand_override=True),
            *[_make_card_config(db, cid) for cid in (771, 516, 152, 136, 137, 179, 175, 181, 299, 297, 127, 129, 305, 521, 617, 173, 99, 23, 159)],
        ]
        for turns in (7, 5, 4):
            cfg_s = BattleConfig(
                scenario_id=f"senobi_{turns}t",
                stage_name="senobi",
                p_idol_id=163,
                idol_name="test",
                plan="logic",
                idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
                initial_stamina=40,
                max_stamina=44,
                initial_genki=30,
                initial_good_impression=8,
                initial_motivation=12,
                total_turns=turns,
                turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * turns,
                deck=deck_senobi,
                drinks=[
                    _make_drink_config(db, 25),
                    _make_drink_config(db, 24),
                    _make_drink_config(db, 18),
                    _make_drink_config(db, 11),
                ],
                p_items=[_build_misuzu_163_unupgraded_p_item()],
            )
            _run_random_lockstep(cfg_s, db=db, prune=True, n_seeds=5)

        # 3. Additional Logic idol P-items: #446 Lilja, #423 Temari, #486 Sena155, #460 Ume146, #387 Hiro125, #391 Sena126 (pure DSL)
        p_item_configs = [
            (141, (820, 129, 127, 137, 299, 297, 179, 175, 181, 305, 521, 617, 173, 99, 159, 171, 778, 922), [24], _build_lilja_141_hif_p_items(include_upgraded=True)[-1:]),
            (138, (808, 810, 129, 127, 137, 299, 297, 179, 175, 181, 305, 521, 617, 173, 99, 159, 171, 778), [25], _build_temari_138_hif_p_items(include_upgraded=True)[-1:]),
            (155, (872, 129, 127, 137, 299, 297, 179, 175, 181, 305, 521, 617, 173, 99, 159, 171, 778, 922), [23], _build_sena_155_hif_p_items(include_upgraded=True)[-1:]),
            (146, (846, 129, 127, 137, 299, 297, 179, 175, 181, 305, 521, 617, 173, 99, 159, 171, 778, 922), [25], _build_ume_146_hif_p_items(include_upgraded=True)[-1:]),
            (125, (742, 129, 127, 137, 299, 297, 179, 175, 181, 305, 521, 617, 173, 99, 159, 171, 778, 922), [], _build_hiro_125_hif_p_items(include_upgraded=True)[-1:]),
            (126, (756, 129, 127, 137, 299, 297, 179, 175, 181, 305, 521, 617, 173, 99, 159, 171, 778, 922), [], _build_sena_126_hif_p_items(upgraded=True)),
        ]
        for pidol, cids, dids, pitems in p_item_configs:
            cfg_p = BattleConfig(
                scenario_id=f"pitem_{pidol}",
                stage_name=f"pitem_{pidol}",
                p_idol_id=pidol,
                idol_name=f"idol_{pidol}",
                plan="logic",
                idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
                initial_stamina=40,
                max_stamina=44,
                initial_genki=35,
                initial_good_impression=12,
                initial_motivation=10,
                total_turns=5,
                turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 5,
                deck=[_make_card_config(db, cid) for cid in cids],
                drinks=[_make_drink_config(db, did) for did in dids],
                p_items=pitems,
            )
            _run_random_lockstep(cfg_p, db=db, prune=True, n_seeds=5)

        # 4. #429 deck padding (<22 cards -> padded up to 22 in Rust)
        cfg_pad = BattleConfig(
            scenario_id="pad_429",
            stage_name="pad_429",
            p_idol_id=163,
            idol_name="test",
            plan="logic",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=33,
            max_stamina=44,
            initial_good_impression=6,
            initial_motivation=6,
            total_turns=3,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 3,
            deck=[_make_card_config(db, 179) for _ in range(18)],
            drinks=[],
            p_items=_build_hif_p_items(include_cheering_stick=True),
        )
        env_pad = GakumasBattleEnv(cfg_pad, db=db)
        rs_pad = RustBattleEnvWrapper.from_python_env(env_pad)
        obs_pad, _ = rs_pad.reset(seed=7)
        nd = env_pad.codec.num_drink_slots
        assert float(np.sum(obs_pad[162 + nd :])) == 22.0

        # 5. Rust randomized turn schedule invariants + illegal-action / pre-reset error guards
        cfg_r2 = build_last_run_hif_preset(db=db, stage="round2")
        env_r2 = GakumasBattleEnv(cfg_r2, db=db)
        rs_r2 = RustBattleEnvWrapper.from_python_env(env_r2)

        with pytest.raises(ValueError):
            rs_r2.step(0)  # step before reset

        schedules = set()
        for seed in range(40):
            o, m = rs_r2.reset(seed=seed)
            if seed == 0:
                illegal_ids = [i for i in range(len(m)) if not m[i]]
                assert illegal_ids
                with pytest.raises(ValueError):
                    rs_r2.step(illegal_ids[0])
            attrs = []
            done = False
            last_t = 0
            while not done:
                st = rs_r2.get_state()
                if st["turn"] != last_t:
                    last_t = st["turn"]
                    attr = "Vo" if o[5] > 0.5 else ("Da" if o[6] > 0.5 else "Vi")
                    attrs.append((attr, round(float(o[4]) * 40.0, 1)))
                eid = env_r2.codec.end_turn_action_id
                aid = eid if m[eid] else int(np.flatnonzero(m)[0])
                o, m, _, done, _ = rs_r2.step(aid)
            first12 = tuple(attrs[:12])
            assert len(first12) == 12
            assert first12.count(("Vo", 40.0)) == 6
            assert first12.count(("Vi", 35.0)) == 3
            assert first12.count(("Da", 20.0)) == 3
            assert first12[11] == ("Vo", 40.0)
            assert first12[9][0] != "Vo" and first12[10][0] != "Vo"
            schedules.add(first12)
        assert len(schedules) >= 15


# ---------------------------------------------------------------------------
# 4. 2000-Episode End-to-End Benchmark & Cross-Evaluation Quality Parity
# ---------------------------------------------------------------------------


def test_2000_episode_end_to_end_benchmark_and_cross_eval_quality():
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
    eval_seeds = [90000 + i for i in range(32)]

    with GakumasDB("gakumas_library.db") as db:
        cfg = build_last_run_hif_preset(db=db, stage="round2")
        env = GakumasBattleEnv(cfg, db=db)

        # Rust multi-threaded 2000-episode training
        t0 = time.perf_counter()
        rs_net, rs_summary = train_ppo_with_rust(env, ppo_cfg, require_rust=True)
        rs_wall = time.perf_counter() - t0

        assert rs_summary["backend"] == "rust"
        assert rs_summary["episodes_trained"] == 2000
        assert rs_summary["fallback_reasons"] == []
        assert rs_summary["best_val_mean"] > 1_500_000.0

        # Python baseline 2000-episode training
        t1 = time.perf_counter()
        py_trainer = MaskablePPOTrainer(env, ppo_cfg)
        py_net, py_summary = py_trainer.train()
        py_wall = time.perf_counter() - t1
        assert py_summary["episodes_trained"] == 2000

        speedup = py_wall / max(rs_wall, 1e-6)
        assert speedup >= 5.0, f"Expected >=5x Rust speedup, got {speedup:.2f}x (py={py_wall:.2f}s, rs={rs_wall:.2f}s)"

        # Cross-evaluate Rust-trained weights in Python GakumasBattleEnv vs Python baseline
        eval_trainer = MaskablePPOTrainer(env, ppo_cfg)
        eval_trainer.net.set_weights(rs_net.get_weights())
        rs_net_on_py = eval_trainer.evaluate_greedy(eval_seeds)

        eval_trainer.net.set_weights(py_net.get_weights())
        py_net_on_py = eval_trainer.evaluate_greedy(eval_seeds)

        # Also evaluate Rust-trained net on RustBattleEnv to confirm full-episode score distribution parity
        rs_env = RustBattleEnvWrapper.from_python_env(env)
        rs_scores: List[int] = []
        for s in eval_seeds:
            o, m = rs_env.reset(seed=s)
            done = False
            while not done:
                legal = np.flatnonzero(m)
                a = int(legal[0]) if legal.size == 1 else rs_net.select_action(o, m, greedy=True)[0]
                o, m, _, done, info = rs_env.step(a)
            rs_scores.append(int(info["score"]))
        rs_net_on_rs_mean = float(np.mean(rs_scores))

        # Rust-trained policy must achieve strong, comparable scores in Python env (not garbage)
        assert rs_net_on_py["mean"] > 1_500_000.0, f"Weak Rust policy in Python env: {rs_net_on_py}"
        assert rs_net_on_py["mean"] >= 0.85 * py_net_on_py["mean"], (
            f"Rust-trained mean ({rs_net_on_py['mean']:.1f}) lagged Python baseline ({py_net_on_py['mean']:.1f})"
        )
        rel_env_gap = abs(rs_net_on_py["mean"] - rs_net_on_rs_mean) / max(rs_net_on_py["mean"], 1.0)
        assert rel_env_gap < 0.15, (
            f"Cross-env score distribution mismatch: Py={rs_net_on_py['mean']:.1f}, Rs={rs_net_on_rs_mean:.1f}"
        )


# ---------------------------------------------------------------------------
# 5. Logic #163 Parity & LiveBattlePlanner Rust Integration Tests
# ---------------------------------------------------------------------------


def _bbox(x: int = 100, y: int = 900) -> BoundingBox:
    return BoundingBox(xmin=x, ymin=y, xmax=x + 120, ymax=y + 180)


def test_logic_163_memory_hooks_draw_on_play_and_all_memory_passives_parity():
    """Verify 0-diff parity for #163 hooks (#137 draw_on_play=1, #127 init, #129/#297/#299 exile) & all memory_passives."""
    with GakumasDB("gakumas_library.db") as db:
        passive_cases = [
            ("163_gi6_mot6", dict(initial_good_impression=6, initial_motivation=6)),
            (
                "163_all_6_passives",
                dict(
                    initial_good_impression=6,
                    initial_motivation=6,
                    initial_genki=5,
                    initial_good_condition=6,
                    initial_concentration=6,
                    initial_full_power_charge=3,
                ),
            ),
        ]
        for label, init_kw in passive_cases:
            cfg = BattleConfig(
                scenario_id="hif_honsen",
                stage_name=label,
                p_idol_id=163,
                idol_name="[ガラクタロード] 秦谷 美鈴",
                plan="logic",
                idol_stats={"vocal": 2400, "dance": 1400, "visual": 1800},
                initial_stamina=38,
                max_stamina=44,
                total_turns=5,
                turn_schedule=[
                    TurnMultiplierSpec("Vo", 40.0),
                    TurnMultiplierSpec("Vi", 35.0),
                    TurnMultiplierSpec("Da", 20.0),
                    TurnMultiplierSpec("Vi", 35.0),
                    TurnMultiplierSpec("Vo", 40.0),
                ],
                deck=[
                    _make_card_config(db, 159, force_initial_hand_override=True),
                    _make_card_config(db, 127, force_initial_hand_override=True),
                    _make_card_config(
                        db,
                        137,
                        force_initial_hand_override=True,
                        free_extra_use_first_play=True,
                        memory_extra_use_limit=1,
                        memory_draw_on_play=1,
                    ),
                    _make_card_config(db, 129, force_initial_hand_override=True, exiles_trouble_on_play=True),
                    _make_card_config(db, 920, force_initial_hand_override=True),
                    _make_card_config(db, 297, exiles_trouble_on_play=True),
                    _make_card_config(db, 299, exiles_trouble_on_play=True),
                    _make_card_config(db, 922),
                    _make_card_config(db, 23),
                    *[_make_card_config(db, 179) for _ in range(13)],
                ],
                drinks=[_make_drink_config(db, did) for did in (12, 14, 25, 18)],
                p_items=[it for it in _build_hif_p_items(include_cheering_stick=False) if it.item_id == 509],
                **init_kw,
            )
            env_p, _ = _run_exact_lockstep(
                label,
                cfg,
                [
                    _pick_card(159),
                    _pick_card(137),  # memory extra use + memory_draw_on_play=1
                    _pick_drink(18),
                    _pick_card(129),  # memory exile single #23
                    _pick_drink(12),
                    _pick_drink(14),
                    _pick_card(920),  # ends Turn 1 -> EOT settlement with buffs & memory passives
                ],
                db=db,
                prune=False,
            )
            assert env_p.sim.turn == 2
            assert any(c.cfg.card_id == 23 for c in env_p.sim.exhaust_pile)
            assert abs(env_p.sim.total_score_buff() - 0.40) < 1e-6
            if "all_6" in label:
                # initial_good_condition=6 decremented to 5 at Turn 1 EOT; initial_concentration=6 boosted EOT score
                assert env_p.sim.buffs["goodConditionTurns"] == 5
                assert env_p.sim.buffs["concentration"] == 6
                assert env_p.sim.score > 1500

        # Repeatable card with memory_extra_use_limit=2 & memory_draw_on_play=1:
        # 1st & 2nd play are free + draw 1, 3rd play consumes card_uses_remaining (1->0) and ends Turn 1 -> Turn 2.
        cfg_rep = BattleConfig(
            scenario_id="rep_mem_draw",
            stage_name="rep_mem_draw",
            p_idol_id=163,
            idol_name="test",
            plan="logic",
            idol_stats={"vocal": 2000, "dance": 1500, "visual": 1500},
            initial_stamina=38,
            max_stamina=44,
            initial_genki=20,
            initial_good_impression=6,
            initial_motivation=20,
            total_turns=3,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 3,
            deck=[
                _make_card_config(
                    db,
                    179,
                    force_initial_hand_override=True,
                    free_extra_use_first_play=True,
                    memory_extra_use_limit=2,
                    memory_draw_on_play=1,
                )
                for _ in range(3)
            ]
            + [_make_card_config(db, 175) for _ in range(12)],
            drinks=[],
            p_items=[],
        )
        env_rep, _ = _run_exact_lockstep(
            "rep_mem_draw_lim2",
            cfg_rep,
            [_pick_card(179), _pick_card(179), _pick_card(179)],
            db=db,
            prune=False,
        )
        assert env_rep.sim.turn == 2


def test_live_battle_planner_sync_disk_cache_and_fallback_integration(tmp_path: Path, caplog):
    """Verify LiveBattlePlanner sync Rust PPO, disk cache reuse, and Sense/Drink#19 auto-fallback."""
    cache_dir = str(tmp_path / "policy_cache")
    caplog.set_level(logging.INFO, logger="demo.sim.live_battle_planner")

    def _make_logic_163_agent(db: GakumasDB, *, ppo_episodes: int = 256) -> tuple[LocalHybridDecisionAgent, GameStateTracker]:
        agent = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(
                ppo_hidden_dim=32,
                ppo_episodes=ppo_episodes,
                ppo_episodes_per_update=min(32, ppo_episodes),
                ismcts_simulations=4,
                early_stop_patience=0,
                policy_cache_dir=cache_dir,
                async_pretrain_after_shop=False,
            ),
        )
        tracker = GameStateTracker(plan="logic", p_idol_id=163, scenario_id="hif_honsen")
        tracker.set_initial_loadout(
            p_idol_id=163,
            plan="logic",
            recommended_effect="goodImpressionTurns",
            deck_ids=[920, 922, 159, 127, 129, 137, 297, 299],
            p_items=[{"item_id": 509, "canonical_name": "星々を統べる輝き+", "mode": "stage"}],
            card_memory_hooks={
                127: {"force_initial_hand": True},
                129: {"exiles_trouble_on_play": True},
                137: {"free_extra_use_first_play": True, "extra_use_limit": 1, "draw_on_play": 1},
                297: {"exiles_trouble_on_play": True},
                299: {"exiles_trouble_on_play": True},
            },
            memory_passives=[
                {"key": "start_good_impression", "label": "試験開始時 好印象+X", "value": 6},
                {"key": "start_motivation", "label": "試験開始時 やる気+X", "value": 6},
            ],
            db=db,
        )
        tracker.idol_stats = {"vocal": 2400, "dance": 1400, "visual": 1800}
        tracker.max_stamina = 44
        tracker.stamina = 44
        agent.tracker = tracker
        return agent, tracker

    obs_logic_t1 = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        scenario_id="hif_honsen",
        week=7,
        turn=1,
        turns_remaining=9,
        stamina=44,
        max_stamina=44,
        genki=0,
        score=0,
        idol_stats={"vocal": 2400, "dance": 1400, "visual": 1800},
        buffs={"goodImpressionTurns": 6, "motivation": 6},
        cards=[
            RecognizedCard(card_id=159, name="アイドル魂+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(10, 1000)),
            RecognizedCard(card_id=127, name="ファンシーチャーム+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(160, 1000)),
            RecognizedCard(card_id=137, name="やる気は満点+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(310, 1000)),
        ],
        drinks=[
            RecognizedDrink(drink_id=12, name="初星ブーストエキス", playable=True, bbox=_bbox(20, 1480)),
            RecognizedDrink(drink_id=14, name="センブリソーダ", playable=True, bbox=_bbox(100, 1480)),
            RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_bbox(180, 1480)),
            RecognizedDrink(drink_id=18, name="初星ホエイプロテイン", playable=True, bbox=_bbox(260, 1480)),
        ],
        options=[{"choice_id": 0, "name": "SKIP"}],
    )

    with GakumasDB("gakumas_library.db") as db:
        pb = PromptBuilder(db)

        # 1) Fresh sync train on #163 Logic -> backend == "rust"
        agent1, tracker1 = _make_logic_163_agent(db)
        try:
            _, acts1 = pb.build_prompt(obs_logic_t1, tracker1)
            caplog.clear()
            dec1 = agent1.decide("", acts1, obs=obs_logic_t1)
            assert dec1.choice_id in {a.choice_id for a in acts1}
            assert agent1.battle_planner._last_train_backend == "rust"
            assert agent1.battle_planner._last_train_cache_hit is False
            assert agent1.battle_planner._last_train_summary is not None
            assert agent1.battle_planner._last_train_summary["fallback_reasons"] == []
            assert any("backend=rust" in rec.message for rec in caplog.records)
        finally:
            agent1.battle_planner.close()

        # 2) Second fresh agent with same policy_cache_dir -> disk cache hit
        agent2, tracker2 = _make_logic_163_agent(db)
        try:
            _, acts2 = pb.build_prompt(obs_logic_t1, tracker2)
            dec2 = agent2.decide("", acts2, obs=obs_logic_t1)
            assert dec2.choice_id in {a.choice_id for a in acts2}
            assert agent2.battle_planner._last_train_cache_hit == "disk"
            assert agent2.battle_planner._last_train_backend == "disk_cache"
        finally:
            agent2.battle_planner.close()

        # 3) Stage 2 supported: Logic deck containing #247 (花萌ゆ季節+ -> dynamic_card_slots) runs in Rust
        agent3, tracker3 = _make_logic_163_agent(db, ppo_episodes=16)
        tracker3.set_initial_loadout(
            p_idol_id=163,
            plan="logic",
            recommended_effect="goodImpressionTurns",
            deck_ids=[920, 922, 159, 127, 129, 137, 247],
            p_items=[{"item_id": 509, "canonical_name": "星々を統べる輝き+", "mode": "stage"}],
            db=db,
        )
        try:
            _, acts3 = pb.build_prompt(obs_logic_t1, tracker3)
            caplog.clear()
            dec3 = agent3.decide("", acts3, obs=obs_logic_t1)
            assert dec3.choice_id in {a.choice_id for a in acts3}
            assert agent3.battle_planner._last_train_backend == "rust"
            assert agent3.battle_planner._last_train_summary["fallback_reasons"] == []
            assert any("backend=rust" in rec.message for rec in caplog.records)
        finally:
            agent3.battle_planner.close()

        # 4) Stage 2 supported: Sense plan runs in Rust; Anomaly plan cleanly auto-falls back to Python
        agent_sense = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(
                ppo_hidden_dim=32,
                ppo_episodes=16,
                ppo_episodes_per_update=8,
                ismcts_simulations=4,
                early_stop_patience=0,
                policy_cache_dir=cache_dir,
                async_pretrain_after_shop=False,
            ),
        )
        tracker_sense = GameStateTracker(plan="sense", p_idol_id=139, scenario_id="hif_honsen")
        tracker_sense.set_initial_loadout(
            p_idol_id=139,
            plan="sense",
            recommended_effect="goodConditionTurns",
            deck_ids=[812, 814, 163, 776, 159],
            p_items=[{"item_id": 425, "canonical_name": "憧れ続けた輝き+", "mode": "stage"}],
            db=db,
        )
        tracker_sense.idol_stats = {"vocal": 2400, "dance": 1400, "visual": 1800}
        agent_sense.tracker = tracker_sense
        obs_sense = ScreenObservation(
            scene_type="battle_turn",
            plan="sense",
            scenario_id="hif_honsen",
            week=7,
            turn=1,
            turns_remaining=9,
            stamina=40,
            max_stamina=44,
            genki=0,
            score=0,
            idol_stats={"vocal": 2400, "dance": 1400, "visual": 1800},
            buffs={"goodConditionTurns": 4, "concentration": 2},
            cards=[
                RecognizedCard(card_id=159, name="アイドル魂+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(10, 1000)),
            ],
            drinks=[],
            options=[{"choice_id": 0, "name": "SKIP"}],
        )
        try:
            _, acts_s = pb.build_prompt(obs_sense, tracker_sense)
            dec_s = agent_sense.decide("", acts_s, obs=obs_sense)
            assert dec_s.choice_id in {a.choice_id for a in acts_s}
            assert agent_sense.battle_planner._last_train_backend == "rust"
            assert agent_sense.battle_planner._last_train_summary["fallback_reasons"] == []
        finally:
            agent_sense.battle_planner.close()

        agent_anom = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(
                ppo_hidden_dim=32,
                ppo_episodes=16,
                ppo_episodes_per_update=8,
                ismcts_simulations=4,
                early_stop_patience=0,
                policy_cache_dir=cache_dir,
                async_pretrain_after_shop=False,
            ),
        )
        tracker_anom = GameStateTracker(plan="anomaly", p_idol_id=163, scenario_id="hif_honsen")
        tracker_anom.set_initial_loadout(
            p_idol_id=163,
            plan="anomaly",
            recommended_effect="fullPowerCharge",
            deck_ids=[159, 14, 35],
            p_items=[],
            db=db,
        )
        tracker_anom.idol_stats = {"vocal": 2400, "dance": 1400, "visual": 1800}
        agent_anom.tracker = tracker_anom
        obs_anom = obs_sense.model_copy(update={"plan": "anomaly"})
        try:
            _, acts_a = pb.build_prompt(obs_anom, tracker_anom)
            caplog.clear()
            dec_a = agent_anom.decide("", acts_a, obs=obs_anom)
            assert dec_a.choice_id in {a.choice_id for a in acts_a}
            assert agent_anom.battle_planner._last_train_backend == "python"
            assert any("unsupported_plan:anomaly" in r for r in agent_anom.battle_planner._last_train_summary["fallback_reasons"])
            assert any("backend=python" in rec.message and "fallback=" in rec.message for rec in caplog.records)
        finally:
            agent_anom.battle_planner.close()


def test_live_battle_planner_async_pretrain_subprocess_rust_backend(tmp_path: Path, caplog):
    """Verify spawned _ppo_pretrain_worker runs Rust PPO and Turn 1 consumes it with backend=rust metadata/logs."""
    caplog.set_level(logging.INFO, logger="demo.sim.live_battle_planner")
    with GakumasDB("gakumas_library.db") as db:
        agent = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(
                ppo_hidden_dim=32,
                ppo_episodes=32,
                ppo_episodes_per_update=16,
                ismcts_simulations=4,
                early_stop_patience=0,
                policy_cache_dir=str(tmp_path / "async_policy_cache"),
                async_pretrain_after_shop=True,
                pretrain_join_timeout_s=60.0,
            ),
        )
        tracker = GameStateTracker(plan="logic", p_idol_id=163, scenario_id="hif_honsen")
        tracker.set_initial_loadout(
            p_idol_id=163,
            plan="logic",
            recommended_effect="goodImpressionTurns",
            deck_ids=[920, 922, 159, 127, 129, 137, 297, 299],
            p_items=[{"item_id": 509, "canonical_name": "星々を統べる輝き+", "mode": "stage"}],
            card_memory_hooks={
                127: {"force_initial_hand": True},
                129: {"exiles_trouble_on_play": True},
                137: {"free_extra_use_first_play": True, "extra_use_limit": 1, "draw_on_play": 1},
                297: {"exiles_trouble_on_play": True},
                299: {"exiles_trouble_on_play": True},
            },
            memory_passives=[
                {"key": "start_good_impression", "label": "試験開始時 好印象+X", "value": 6},
                {"key": "start_motivation", "label": "試験開始時 やる気+X", "value": 6},
            ],
            db=db,
        )
        tracker.idol_stats = {"vocal": 2400, "dance": 1400, "visual": 1800}
        tracker.max_stamina = 44
        tracker.stamina = 44
        agent.tracker = tracker
        pb = PromptBuilder(db)

        try:
            obs_shop_exit = ScreenObservation(
                scene_type="shop",
                plan="logic",
                scenario_id="hif_honsen",
                week=6,
                total_weeks=9,
                week_activity="6日目 · 相談",
                p_points=10,
                stamina=44,
                max_stamina=44,
                idol_stats={"vocal": 2400, "dance": 1400, "visual": 1800},
                drinks=[
                    RecognizedDrink(drink_id=14, name="センブリソーダ", playable=True, bbox=_bbox(20, 80)),
                    RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_bbox(100, 80)),
                ],
                options=[{"choice_id": 0, "name": "終了", "title": "終了 (离开商店)"}],
            )
            acts_exit = [
                LegalAction(
                    choice_id=0,
                    action_type="select_option",
                    description="終了 (离开商店)",
                    bbox=_bbox(),
                    payload={"name": "終了", "title": "終了 (离开商店)"},
                )
            ]
            agent.decide("", acts_exit, obs=obs_shop_exit)

            deadline = time.perf_counter() + 30.0
            status = agent.battle_planner.get_pretrain_status()
            while time.perf_counter() < deadline and status.get("status") != "ready":
                time.sleep(0.05)
                status = agent.battle_planner.get_pretrain_status()

            assert status["status"] == "ready", f"Async pretrain did not become ready: {status}"
            assert status.get("backend") == "rust", f"Expected Rust backend in async pretrain: {status}"
            assert status.get("fallback_reasons") == []

            tmp_w = agent.battle_planner._pretrain_job.out_weights_path
            tmp_m = agent.battle_planner._pretrain_job.out_meta_path

            obs_t1 = ScreenObservation(
                scene_type="battle_turn",
                plan="logic",
                scenario_id="hif_honsen",
                week=7,
                turn=1,
                turns_remaining=9,
                stamina=44,
                max_stamina=44,
                genki=0,
                score=0,
                idol_stats={"vocal": 2400, "dance": 1400, "visual": 1800},
                buffs={"goodImpressionTurns": 6, "motivation": 6},
                cards=[
                    RecognizedCard(card_id=159, name="アイドル魂+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(10, 1000)),
                    RecognizedCard(card_id=127, name="ファンシーチャーム+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(160, 1000)),
                ],
                drinks=[
                    RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_bbox(20, 1480)),
                    RecognizedDrink(drink_id=14, name="センブリソーダ", playable=True, bbox=_bbox(100, 1480)),
                ],
                options=[{"choice_id": 0, "name": "SKIP"}],
            )
            _, acts_t1 = pb.build_prompt(obs_t1, tracker)
            caplog.clear()
            dec_t1 = agent.decide("", acts_t1, obs=obs_t1)
            assert dec_t1.choice_id in {a.choice_id for a in acts_t1}
            assert agent.battle_planner._last_train_cache_hit == "async_pretrain"
            assert agent.battle_planner._last_train_backend == "rust"
            assert agent.battle_planner._last_train_summary["async_pretrain"] is True
            assert agent.battle_planner._last_train_summary["fallback_reasons"] == []
            assert not tmp_w.exists() and not tmp_m.exists()
            assert any("Reusing async pre-trained PPO policy" in r.message and "backend=rust" in r.message for r in caplog.records)
        finally:
            agent.battle_planner.close()


# ---------------------------------------------------------------------------
# 6. Manual PPO Backend Selector (auto / rust / python), Async Pretrain & CLI
# ---------------------------------------------------------------------------


def test_live_battle_planner_ppo_backend_modes_and_disk_cache_isolation(tmp_path: Path, caplog, monkeypatch):
    """Verify auto/rust/python backend modes, zero Rust calls in python mode, disk cache separation, and error guards."""
    assert VALID_PPO_BACKENDS == ("auto", "rust", "python")
    assert normalize_ppo_backend("auto") == "auto"
    assert normalize_ppo_backend("rust") == "rust"
    assert normalize_ppo_backend("python") == "python"
    assert normalize_ppo_backend("  PyThOn ") == "python"
    assert normalize_ppo_backend("RuSt") == "rust"
    assert normalize_ppo_backend("") == "auto"
    assert normalize_ppo_backend(None) == "auto"
    assert normalize_ppo_backend("invalid_engine") == "auto"

    assert LiveBattlePlannerConfig(ppo_backend=" PYTHON ").ppo_backend == "python"
    assert LiveBattlePlannerConfig(ppo_backend="bogus").ppo_backend == "auto"

    cache_dir = tmp_path / "backend_cache"
    caplog.set_level(logging.INFO, logger="demo.sim.live_battle_planner")

    rust_calls: List[str] = []
    orig_train_ppo_with_rust = live_battle_planner.train_ppo_with_rust

    def _spy_train_ppo_with_rust(*args, **kwargs):
        rust_calls.append(f"require_rust={kwargs.get('require_rust')}")
        return orig_train_ppo_with_rust(*args, **kwargs)

    monkeypatch.setattr(live_battle_planner, "train_ppo_with_rust", _spy_train_ppo_with_rust)

    obs_logic_3t = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        scenario_id="hif_honsen",
        week=7,
        turn=1,
        turns_remaining=3,
        stamina=44,
        max_stamina=44,
        genki=0,
        score=0,
        idol_stats={"vocal": 2400, "dance": 1400, "visual": 1800},
        buffs={"goodImpressionTurns": 6, "motivation": 6},
        cards=[
            RecognizedCard(card_id=159, name="アイドル魂+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(10, 1000)),
            RecognizedCard(card_id=127, name="ファンシーチャーム+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(160, 1000)),
            RecognizedCard(card_id=137, name="やる気は満点+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(310, 1000)),
        ],
        drinks=[
            RecognizedDrink(drink_id=14, name="センブリソーダ", playable=True, bbox=_bbox(20, 1480)),
            RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_bbox(100, 1480)),
        ],
        options=[{"choice_id": 0, "name": "SKIP"}],
    )

    obs_sense_3t = ScreenObservation(
        scene_type="battle_turn",
        plan="sense",
        scenario_id="hif_honsen",
        week=7,
        turn=1,
        turns_remaining=3,
        stamina=40,
        max_stamina=44,
        genki=0,
        score=0,
        idol_stats={"vocal": 2400, "dance": 1400, "visual": 1800},
        buffs={"goodConditionTurns": 4, "concentration": 2},
        cards=[
            RecognizedCard(card_id=159, name="アイドル魂+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(10, 1000)),
        ],
        drinks=[],
        options=[{"choice_id": 0, "name": "SKIP"}],
    )

    def _make_agent(
        db: GakumasDB,
        *,
        plan: str,
        p_idol_id: int,
        deck_ids: List[int],
        p_items: List[dict],
        ppo_backend: str,
        ppo_episodes: int,
        use_kwarg: bool = False,
    ) -> tuple[LocalHybridDecisionAgent, GameStateTracker]:
        cfg = LiveBattlePlannerConfig(
            ppo_hidden_dim=16,
            ppo_episodes=ppo_episodes,
            ppo_episodes_per_update=min(64, ppo_episodes),
            ppo_backend="auto" if use_kwarg else ppo_backend,
            ismcts_simulations=4,
            early_stop_patience=0,
            policy_cache_dir=str(cache_dir),
            async_pretrain_after_shop=False,
        )
        agent = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=cfg,
            ppo_backend=(ppo_backend if use_kwarg else None),
        )
        tracker = GameStateTracker(plan=plan, p_idol_id=p_idol_id, scenario_id="hif_honsen")
        tracker.set_initial_loadout(
            p_idol_id=p_idol_id,
            plan=plan,
            recommended_effect="goodImpressionTurns" if plan == "logic" else "goodConditionTurns",
            deck_ids=deck_ids,
            p_items=p_items,
            db=db,
        )
        tracker.idol_stats = {"vocal": 2400, "dance": 1400, "visual": 1800}
        tracker.max_stamina = 44
        tracker.stamina = 44
        agent.tracker = tracker
        return agent, tracker

    with GakumasDB("gakumas_library.db") as db:
        pb = PromptBuilder(db)

        # Verify LocalHybridDecisionAgent(ppo_backend=...) works with planner_cfg=None too
        bare_agent = LocalHybridDecisionAgent(db=db, ppo_backend="python")
        try:
            assert bare_agent.battle_planner.cfg.ppo_backend == "python"
            bare_status = bare_agent.battle_planner.get_ppo_backend_status()
            assert bare_status["configured_backend"] == "python"
            assert bare_status["rust_available"] is True
            assert bare_status["rust_import_error"] is None
            assert bare_status["last_train_backend"] is None
            assert bare_status["last_fallback_reasons"] == []
            assert bare_status["pretrain_status"] is None
        finally:
            bare_agent.battle_planner.close()

        logic_deck = [920, 922, 159, 127, 129, 137, 297, 299]
        logic_p_items = [{"item_id": 509, "canonical_name": "星々を統べる輝き+", "mode": "stage"}]
        sense_deck = [812, 814, 163, 776, 159]
        sense_p_items = [{"item_id": 425, "canonical_name": "憧れ続けた輝き+", "mode": "stage"}]

        # 1) Forced Rust on Logic (256 eps -> writes Rust/auto disk cache file #1)
        agent_rs, tr_rs = _make_agent(
            db, plan="logic", p_idol_id=163, deck_ids=logic_deck, p_items=logic_p_items,
            ppo_backend="rust", ppo_episodes=256,
        )
        try:
            _, acts = pb.build_prompt(obs_logic_3t, tr_rs)
            dec = agent_rs.decide("", acts, obs=obs_logic_3t)
            assert dec.choice_id in {a.choice_id for a in acts}
            assert len(rust_calls) == 1 and rust_calls[0] == "require_rust=True"
            assert agent_rs.battle_planner._last_train_cache_hit is False
            assert agent_rs.battle_planner._last_train_backend == "rust"
            st_rs = agent_rs.battle_planner.get_ppo_backend_status()
            assert st_rs["configured_backend"] == "rust"
            assert st_rs["rust_available"] is True
            assert st_rs["last_train_backend"] == "rust"
            assert st_rs["last_train_episodes"] == 256
            assert st_rs["last_train_elapsed_s"] is not None and st_rs["last_train_elapsed_s"] >= 0.0
            assert st_rs["last_fallback_reasons"] == []
        finally:
            agent_rs.battle_planner.close()

        npz_after_rust = sorted(p.name for p in cache_dir.glob("*.npz"))
        assert len(npz_after_rust) == 1, f"Expected 1 Rust disk cache file, found {npz_after_rust}"

        # 2) Auto mode on identical Logic deck & cache_dir shares warm Rust disk cache
        agent_auto_hit, tr_auto_hit = _make_agent(
            db, plan="logic", p_idol_id=163, deck_ids=logic_deck, p_items=logic_p_items,
            ppo_backend="auto", ppo_episodes=256,
        )
        try:
            _, acts = pb.build_prompt(obs_logic_3t, tr_auto_hit)
            agent_auto_hit.decide("", acts, obs=obs_logic_3t)
            assert agent_auto_hit.battle_planner._last_train_cache_hit == "disk"
            assert agent_auto_hit.battle_planner._last_train_backend == "disk_cache"
            assert len(rust_calls) == 1  # served from disk cache without retraining
        finally:
            agent_auto_hit.battle_planner.close()

        # 3) Forced Python on IDENTICAL Logic deck & cache_dir MUST bypass Rust AND use a separate disk cache path
        agent_py, tr_py = _make_agent(
            db, plan="logic", p_idol_id=163, deck_ids=logic_deck, p_items=logic_p_items,
            ppo_backend="python", ppo_episodes=256, use_kwarg=True,
        )
        try:
            assert agent_py.battle_planner.cfg.ppo_backend == "python"
            _, acts = pb.build_prompt(obs_logic_3t, tr_py)
            caplog.clear()
            dec = agent_py.decide("", acts, obs=obs_logic_3t)
            assert dec.choice_id in {a.choice_id for a in acts}
            assert len(rust_calls) == 1, f"Forced python must NOT invoke train_ppo_with_rust: {rust_calls}"
            assert agent_py.battle_planner._last_train_cache_hit is False, (
                "Forced python must NOT cross-serve Rust's cached weights!"
            )
            assert agent_py.battle_planner._last_train_backend == "python"
            assert agent_py.battle_planner._last_train_summary["forced_python"] is True
            assert agent_py.battle_planner._last_train_summary["fallback_reasons"] == []
            assert any("backend=python (forced)" in r.message for r in caplog.records)
            st_py = agent_py.battle_planner.get_ppo_backend_status()
            assert st_py["configured_backend"] == "python"
            assert st_py["last_train_backend"] == "python"
            assert st_py["last_fallback_reasons"] == []
        finally:
            agent_py.battle_planner.close()

        npz_after_py = sorted(p.name for p in cache_dir.glob("*.npz"))
        assert len(npz_after_py) == 2, f"Expected separate Python disk cache file (2 total), found {npz_after_py}"

        # 4) Second forced-Python agent on same deck hits Python's own disk cache (0 Rust calls)
        agent_py_hit, tr_py_hit = _make_agent(
            db, plan="logic", p_idol_id=163, deck_ids=logic_deck, p_items=logic_p_items,
            ppo_backend="python", ppo_episodes=256,
        )
        try:
            _, acts = pb.build_prompt(obs_logic_3t, tr_py_hit)
            agent_py_hit.decide("", acts, obs=obs_logic_3t)
            assert agent_py_hit.battle_planner._last_train_cache_hit == "disk"
            assert agent_py_hit.battle_planner._last_train_backend == "disk_cache"
            assert len(rust_calls) == 1
        finally:
            agent_py_hit.battle_planner.close()

        # 5) Forced Python and Forced Rust both work cleanly on Sense deck
        agent_sense_py, tr_sp = _make_agent(
            db, plan="sense", p_idol_id=139, deck_ids=sense_deck, p_items=sense_p_items,
            ppo_backend="python", ppo_episodes=16,
        )
        try:
            _, acts = pb.build_prompt(obs_sense_3t, tr_sp)
            agent_sense_py.decide("", acts, obs=obs_sense_3t)
            assert len(rust_calls) == 1  # still zero Rust calls for forced python
            assert agent_sense_py.battle_planner._last_train_backend == "python"
            assert agent_sense_py.battle_planner._last_train_summary["fallback_reasons"] == []
        finally:
            agent_sense_py.battle_planner.close()

        agent_sense_rs, tr_sr = _make_agent(
            db, plan="sense", p_idol_id=139, deck_ids=sense_deck, p_items=sense_p_items,
            ppo_backend="rust", ppo_episodes=16,
        )
        try:
            _, acts = pb.build_prompt(obs_sense_3t, tr_sr)
            agent_sense_rs.decide("", acts, obs=obs_sense_3t)
            assert len(rust_calls) == 2 and rust_calls[-1] == "require_rust=True"
            assert agent_sense_rs.battle_planner._last_train_backend == "rust"
            assert agent_sense_rs.battle_planner._last_train_summary["fallback_reasons"] == []
        finally:
            agent_sense_rs.battle_planner.close()

        # 6) Anomaly plan: forced Rust raises clear RuntimeError; auto falls back to Python
        obs_anom = obs_sense_3t.model_copy(update={"plan": "anomaly"})
        agent_anom_rs, tr_ar = _make_agent(
            db, plan="anomaly", p_idol_id=163, deck_ids=[159, 14, 35], p_items=[],
            ppo_backend="rust", ppo_episodes=16,
        )
        try:
            _, acts = pb.build_prompt(obs_anom, tr_ar)
            with pytest.raises(RuntimeError, match=r"Forced Rust PPO backend unavailable or unsupported.*unsupported_plan:anomaly"):
                agent_anom_rs.decide("", acts, obs=obs_anom)
        finally:
            agent_anom_rs.battle_planner.close()

        agent_anom_auto, tr_aa = _make_agent(
            db, plan="anomaly", p_idol_id=163, deck_ids=[159, 14, 35], p_items=[],
            ppo_backend="auto", ppo_episodes=16,
        )
        try:
            _, acts = pb.build_prompt(obs_anom, tr_aa)
            dec_aa = agent_anom_auto.decide("", acts, obs=obs_anom)
            assert dec_aa.choice_id in {a.choice_id for a in acts}
            st_aa = agent_anom_auto.battle_planner.get_ppo_backend_status()
            assert st_aa["configured_backend"] == "auto"
            assert st_aa["last_train_backend"] == "python"
            assert any("unsupported_plan:anomaly" in r for r in st_aa["last_fallback_reasons"])
        finally:
            agent_anom_auto.battle_planner.close()

        # 7) Simulated missing gakumas_sim_rs: forced Rust raises RuntimeError, auto falls back
        with monkeypatch.context() as mp:
            mp.setattr(rust_bridge, "get_rust_module", lambda force_reload=False: None)
            mp.setattr(rust_bridge, "get_rust_import_error", lambda: "simulated missing wheel")

            agent_unavail_rs, tr_ur = _make_agent(
                db, plan="sense", p_idol_id=139, deck_ids=sense_deck, p_items=sense_p_items,
                ppo_backend="rust", ppo_episodes=16,
            )
            try:
                _, acts = pb.build_prompt(obs_sense_3t, tr_ur)
                with pytest.raises(RuntimeError, match=r"Forced Rust PPO backend unavailable or unsupported.*rust_module_unavailable"):
                    agent_unavail_rs.decide("", acts, obs=obs_sense_3t)
            finally:
                agent_unavail_rs.battle_planner.close()

            agent_unavail_auto, tr_ua = _make_agent(
                db, plan="sense", p_idol_id=139, deck_ids=sense_deck, p_items=sense_p_items,
                ppo_backend="auto", ppo_episodes=16,
            )
            try:
                _, acts = pb.build_prompt(obs_sense_3t, tr_ua)
                dec_ua = agent_unavail_auto.decide("", acts, obs=obs_sense_3t)
                assert dec_ua.choice_id in {a.choice_id for a in acts}
                assert agent_unavail_auto.battle_planner._last_train_backend == "python"
                assert any("rust_module_unavailable" in r for r in agent_unavail_auto.battle_planner._last_train_summary["fallback_reasons"])
            finally:
                agent_unavail_auto.battle_planner.close()


def test_live_battle_planner_async_pretrain_respects_ppo_backend(tmp_path: Path, caplog):
    """Verify spawned async pretrain subprocess honors ppo_backend='python', 'rust', compatibility guard, and anomaly error."""
    caplog.set_level(logging.INFO, logger="demo.sim.live_battle_planner")

    def _run_shop_and_wait(agent: LocalHybridDecisionAgent, obs_shop: ScreenObservation, target_states=("ready", "failed")) -> dict:
        acts_exit = [
            LegalAction(
                choice_id=0,
                action_type="select_option",
                description="終了 (离开商店)",
                bbox=_bbox(),
                payload={"name": "終了", "title": "終了 (离开商店)"},
            )
        ]
        agent.decide("", acts_exit, obs=obs_shop)
        deadline = time.perf_counter() + 40.0
        status = agent.battle_planner.get_pretrain_status()
        while time.perf_counter() < deadline and status.get("status") not in target_states:
            time.sleep(0.05)
            status = agent.battle_planner.get_pretrain_status()
        return status

    obs_shop_logic = ScreenObservation(
        scene_type="shop",
        plan="logic",
        scenario_id="hif_honsen",
        week=6,
        total_weeks=9,
        week_activity="6日目 · 相談",
        p_points=10,
        stamina=44,
        max_stamina=44,
        idol_stats={"vocal": 2400, "dance": 1400, "visual": 1800},
        drinks=[
            RecognizedDrink(drink_id=14, name="センブリソーダ", playable=True, bbox=_bbox(20, 80)),
            RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_bbox(100, 80)),
        ],
        options=[{"choice_id": 0, "name": "終了", "title": "終了 (离开商店)"}],
    )

    obs_t1_logic = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        scenario_id="hif_honsen",
        week=7,
        turn=1,
        turns_remaining=9,
        stamina=44,
        max_stamina=44,
        genki=0,
        score=0,
        idol_stats={"vocal": 2400, "dance": 1400, "visual": 1800},
        buffs={"goodImpressionTurns": 6, "motivation": 6},
        cards=[
            RecognizedCard(card_id=159, name="アイドル魂+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(10, 1000)),
            RecognizedCard(card_id=127, name="ファンシーチャーム+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_bbox(160, 1000)),
        ],
        drinks=[
            RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_bbox(20, 1480)),
            RecognizedDrink(drink_id=14, name="センブリソーダ", playable=True, bbox=_bbox(100, 1480)),
        ],
        options=[{"choice_id": 0, "name": "SKIP"}],
    )

    with GakumasDB("gakumas_library.db") as db:
        pb = PromptBuilder(db)

        # 1) Async pretrain with ppo_backend="python" -> worker runs Python, Turn 1 reuses it
        agent_py = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(
                ppo_hidden_dim=16,
                ppo_episodes=16,
                ppo_episodes_per_update=8,
                ppo_backend="python",
                ismcts_simulations=4,
                early_stop_patience=0,
                policy_cache_dir=str(tmp_path / "async_py_cache"),
                async_pretrain_after_shop=True,
                pretrain_join_timeout_s=60.0,
            ),
        )
        tr_py = GameStateTracker(plan="logic", p_idol_id=163, scenario_id="hif_honsen")
        tr_py.set_initial_loadout(
            p_idol_id=163,
            plan="logic",
            recommended_effect="goodImpressionTurns",
            deck_ids=[920, 922, 159, 127, 129, 137, 297, 299],
            p_items=[{"item_id": 509, "canonical_name": "星々を統べる輝き+", "mode": "stage"}],
            db=db,
        )
        tr_py.idol_stats = {"vocal": 2400, "dance": 1400, "visual": 1800}
        tr_py.max_stamina = 44
        tr_py.stamina = 44
        agent_py.tracker = tr_py

        try:
            st = _run_shop_and_wait(agent_py, obs_shop_logic)
            assert st["status"] == "ready", f"Python async pretrain failed: {st}"
            assert st["ppo_backend"] == "python"
            assert st["backend"] == "python"
            assert st["fallback_reasons"] == []
            eng_pre = agent_py.battle_planner.get_ppo_backend_status()
            assert eng_pre["configured_backend"] == "python"
            assert eng_pre["pretrain_status"] is not None
            assert eng_pre["pretrain_status"]["backend"] == "python"

            _, acts = pb.build_prompt(obs_t1_logic, tr_py)
            caplog.clear()
            dec = agent_py.decide("", acts, obs=obs_t1_logic)
            assert dec.choice_id in {a.choice_id for a in acts}
            assert agent_py.battle_planner._last_train_cache_hit == "async_pretrain"
            assert agent_py.battle_planner._last_train_backend == "python"
            assert agent_py.battle_planner._last_train_summary["fallback_reasons"] == []
            assert any("Reusing async pre-trained PPO policy" in r.message and "backend=python" in r.message for r in caplog.records)
        finally:
            agent_py.battle_planner.close()

        # 2) Async pretrain with ppo_backend="rust" -> worker runs Rust, compatibility checks backend_mismatch, Turn 1 reuses it
        agent_rs = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(
                ppo_hidden_dim=16,
                ppo_episodes=16,
                ppo_episodes_per_update=8,
                ppo_backend="rust",
                ismcts_simulations=4,
                early_stop_patience=0,
                policy_cache_dir=str(tmp_path / "async_rs_cache"),
                async_pretrain_after_shop=True,
                pretrain_join_timeout_s=60.0,
            ),
        )
        tr_rs = GameStateTracker(plan="logic", p_idol_id=163, scenario_id="hif_honsen")
        tr_rs.set_initial_loadout(
            p_idol_id=163,
            plan="logic",
            recommended_effect="goodImpressionTurns",
            deck_ids=[920, 922, 159, 127, 129, 137, 297, 299],
            p_items=[{"item_id": 509, "canonical_name": "星々を統べる輝き+", "mode": "stage"}],
            db=db,
        )
        tr_rs.idol_stats = {"vocal": 2400, "dance": 1400, "visual": 1800}
        tr_rs.max_stamina = 44
        tr_rs.stamina = 44
        agent_rs.tracker = tr_rs

        try:
            st = _run_shop_and_wait(agent_rs, obs_shop_logic)
            assert st["status"] == "ready", f"Rust async pretrain failed: {st}"
            assert st["ppo_backend"] == "rust"
            assert st["backend"] == "rust"
            assert st["fallback_reasons"] == []

            # Compatibility guard rejects mismatched live backend
            job = agent_rs.battle_planner._pretrain_job
            assert job is not None
            agent_rs.battle_planner.cfg.ppo_backend = "python"
            compat_ok, compat_reason = agent_rs.battle_planner._is_pretrain_compatible(
                job,
                scenario_id=job.scenario_id,
                plan=job.plan,
                p_idol_id=job.p_idol_id,
                total_turns=job.target_turns,
                deck_ids=list(job.deck_ids),
                hooks_sig=job.hooks_sig,
                custs_sig=job.custs_sig,
                live_codec=job.codec,
                eff_ppo_episodes=job.ppo_episodes,
                finisher_window=job.finisher_window,
            )
            assert compat_ok is False and "backend_mismatch" in compat_reason
            agent_rs.battle_planner.cfg.ppo_backend = "rust"

            _, acts = pb.build_prompt(obs_t1_logic, tr_rs)
            dec = agent_rs.decide("", acts, obs=obs_t1_logic)
            assert dec.choice_id in {a.choice_id for a in acts}
            assert agent_rs.battle_planner._last_train_cache_hit == "async_pretrain"
            assert agent_rs.battle_planner._last_train_backend == "rust"
        finally:
            agent_rs.battle_planner.close()

        # 3) Async pretrain with ppo_backend="rust" on unsupported Anomaly plan fails cleanly with error metadata
        agent_anom = LocalHybridDecisionAgent(
            db=db,
            planner_cfg=LiveBattlePlannerConfig(
                ppo_hidden_dim=16,
                ppo_episodes=16,
                ppo_episodes_per_update=8,
                ppo_backend="rust",
                ismcts_simulations=4,
                early_stop_patience=0,
                policy_cache_dir=str(tmp_path / "async_anom_cache"),
                async_pretrain_after_shop=True,
                pretrain_join_timeout_s=60.0,
            ),
        )
        tr_anom = GameStateTracker(plan="anomaly", p_idol_id=163, scenario_id="hif_honsen")
        tr_anom.set_initial_loadout(
            p_idol_id=163,
            plan="anomaly",
            recommended_effect="fullPowerCharge",
            deck_ids=[159, 14, 35],
            p_items=[],
            db=db,
        )
        tr_anom.idol_stats = {"vocal": 2400, "dance": 1400, "visual": 1800}
        tr_anom.max_stamina = 44
        tr_anom.stamina = 44
        agent_anom.tracker = tr_anom

        try:
            obs_shop_anom = obs_shop_logic.model_copy(update={"plan": "anomaly"})
            st_anom = _run_shop_and_wait(agent_anom, obs_shop_anom)
            assert st_anom["status"] == "failed", f"Expected Anomaly forced-Rust async pretrain to fail, got {st_anom}"
            assert st_anom["ppo_backend"] == "rust"
            assert "unsupported_plan:anomaly" in str(st_anom.get("error") or "")
        finally:
            agent_anom.battle_planner.close()


def test_run_hif_local_cli_and_builder_ppo_backend_forwarding(monkeypatch):
    """Verify demo/run_hif_local.py CLI --ppo-backend and build_local_hif_runner forward cleanly to planner config."""
    from demo import run_hif_local

    # 1) Direct build_local_hif_runner forwarding for all 3 modes
    for mode in ("auto", "rust", "python"):
        runner = run_hif_local.build_local_hif_runner(
            controller_mode="mumu_ipc",
            loadout_mode="manual",
            ppo_episodes=128,
            ppo_backend=mode,
            ismcts_sims=8,
            async_pretrain_after_shop=False,
            checkpoint_path=None,
        )
        try:
            assert runner.agent.battle_planner.cfg.ppo_backend == mode
            st = runner.agent.battle_planner.get_ppo_backend_status()
            assert st["configured_backend"] == mode
            assert st["rust_available"] is True
        finally:
            runner.stop()
            if getattr(runner, "db", None) is not None:
                runner.db.close()

    # 2) CLI main() parses --ppo-backend (default auto, explicit rust/python, rejects invalid choice)
    captured_kwargs: List[dict] = []

    class _DummyDB:
        def close(self):
            pass

    class _DummyRunner:
        _csv_file_handle = None
        agent = None
        loadout_scanner = None

        def __init__(self):
            self.db = _DummyDB()

        def run_loop(self, **kwargs):
            return []

        def stop(self):
            pass

    def _fake_build_runner(**kwargs):
        captured_kwargs.append(dict(kwargs))
        return _DummyRunner()

    monkeypatch.setattr(run_hif_local, "build_local_hif_runner", _fake_build_runner)

    assert run_hif_local.main([]) == 0
    assert captured_kwargs[-1]["ppo_backend"] == "auto"

    for mode in ("rust", "python", "auto"):
        assert run_hif_local.main(["--ppo-backend", mode, "--max-steps", "1"]) == 0
        assert captured_kwargs[-1]["ppo_backend"] == mode

    with pytest.raises(SystemExit) as exc_info:
        run_hif_local.main(["--ppo-backend", "invalid_backend"])
    assert exc_info.value.code == 2

    assert not Path("demo/state").exists()
