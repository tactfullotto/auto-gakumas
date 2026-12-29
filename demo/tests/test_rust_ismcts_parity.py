"""Stage 1 Independent Verification Suite for Rust SO-ISMCTS (Logic + Sense Full Alignment).

Verifies:
1. Mid-battle `SimStateSnapshotIR` Round-Trip Parity & `determinize` Pin Preservation:
   - Logic & Sense mid-battle sims (active triggers, hardcoded P-items #509/#404/#513/#9136,
     all 12 timed buffs, CardGrowth, pinned_top_deck_count > 0, metamorphosis, memory_* counters,
     dynamic card slots / extra_card_defs).
   - Exact obs/mask/value/prior match (< 1e-9) AND exact pinned full-rollout terminal score match!
2. Exact Root Legal Set, Fast-Path, Prior Distribution & Root Action Bonus Parity (< 1e-9):
   - All 62 non-#131 Sense P-idols + representative Logic P-idols (#163, #136, #31, #122, #146).
   - Targeted Sense armed/combo states (#813 armed 2x, Drink #22 tutor, draw_pile<=3 wait,
     #619 zeroing hold & 2x forbid, early passive drink fast-path).
   - Targeted Logic armed/combo states (#25+#778, #25+#772, rem==7 deep-deck #772,
     eff_rem==2 #399 draw probe, #516 daydream genki>=200, early trouble exile non_extra_cap & q_bonus=0.03,
     allowed_root_actions, memory extra-use pruning).
3. End-to-End `RustISMCTSAgent`, Paired CRN Evaluation, Backend Modes (Config/Planner/Agent/CLI)
   & Logic/Sense Speedup Benchmarks (num_simulations=64 and 256) + Multi-Seed `play_episode` Parity.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import random
import sqlite3
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pytest

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.scenarios import IDOL_EXTRA_SIGNATURE_CARDS, IDOL_SIGNATURE_START_CARD
from demo.core.tracker import GameStateTracker
from demo.run_hif_local import build_local_hif_runner
from demo.schemas import BoundingBox, LegalAction, RecognizedCard, RecognizedDrink, ScreenObservation
from demo.sim.battle_simulator import (
    BattleConfig,
    CardConfig,
    CardInstance,
    HeadlessBattleSimulator,
    TurnMultiplierSpec,
    _make_card_config,
    _make_drink_config,
    build_last_run_hif_preset,
)
from demo.sim.ismcts import ISMCTSAgent, ISMCTSConfig
from demo.sim.live_battle_planner import (
    _KNOWN_STAGE_P_ITEMS,
    LiveBattlePlanner,
    LiveBattlePlannerConfig,
    build_live_battle_config,
)
from demo.sim.maskable_ppo import MaskablePPOConfig, PolicyValueNet
from demo.sim.rl_env import GakumasActionCodec, GakumasBattleEnv, GakumasFeatureEncoder
from demo.sim.rust_bridge import (
    RustBattleEnvWrapper,
    RustISMCTSAgent,
    _diff_step,
    _snapshot_python_state,
    is_rust_ismcts_available,
    train_ppo_with_rust,
)
from demo.sim.rust_ir import (
    compile_sim_to_ir_dict,
    serialize_ismcts_config,
    serialize_sim_state_snapshot,
)


# ---------------------------------------------------------------------------
# Reference Python Root + Prior Inspector (1:1 mirror of ISMCTSAgent.select_action)
# ---------------------------------------------------------------------------


def _python_inspect_root_and_priors(
    agent: ISMCTSAgent,
    sim: HeadlessBattleSimulator,
    *,
    allowed_root_actions: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    """Mirror `ISMCTSAgent.select_action` root filtering + `_priors_and_value` + `root_action_bonus`."""
    cfg = agent.cfg
    root_mask, root_map = agent.codec.legal_mask_and_map(sim, prune_dominated=False)
    root_legal = list(root_map.keys())
    if allowed_root_actions:
        filtered_legal = [a for a in root_legal if a in allowed_root_actions]
        if filtered_legal:
            root_legal = filtered_legal
            root_mask = np.zeros_like(root_mask)
            for a in root_legal:
                root_mask[a] = True

    fast_path: Optional[str] = None
    fast_path_action: Optional[int] = None

    if cfg.prune_dominated_free_actions and len(root_legal) > 1:
        rules = sim.plan_rules
        early_root_drinks = [
            a
            for a in root_legal
            if root_map.get(a, ("", -1))[0] == "drink"
            and rules.should_auto_play_early_drink_now(sim, sim.available_drinks[root_map[a][1]])
        ]
        if early_root_drinks:
            only_a = int(min(early_root_drinks))
            fast_path = "early_passive_drink"
            fast_path_action = only_a
            return {
                "root_legal": [only_a],
                "fast_path": fast_path,
                "fast_path_action": fast_path_action,
                "priors": [0.0] * agent.codec.num_actions,
                "value": 0.0,
                "root_action_bonus": {},
            }

        fin_win_d = getattr(agent.codec, "finisher_play_max_turns_remaining", 2)
        has_813_d = (
            sim.has_unexhausted_card_family(813)
            if (rules.plan_name == "sense" and fin_win_d > 0 and sim.double_card_effect_cards == 0)
            else False
        )
        drink_filtered = [
            a
            for a in root_legal
            if not (
                root_map.get(a, ("", -1))[0] == "drink"
                and (
                    not sim.can_use_active_retrigger_drink_now(sim.available_drinks[root_map[a][1]])
                    or sim.should_defer_drink_now(
                        sim.available_drinks[root_map[a][1]],
                        fin_window=fin_win_d,
                        has_813=has_813_d,
                    )
                )
            )
        ]
        if drink_filtered and len(drink_filtered) != len(root_legal):
            root_legal = drink_filtered
            root_mask = np.zeros_like(root_mask)
            for a in root_legal:
                root_mask[a] = True

        fin_window = getattr(agent.codec, "finisher_play_max_turns_remaining", 2)
        has_813 = sim.has_unexhausted_card_family(813) if rules.plan_name == "sense" else False
        has_zeroing = sim.has_unexhausted_zeroing_finisher()
        has_kimegao = sim.has_unexhausted_kimegao_card()
        hold_filtered = [
            a
            for a in root_legal
            if not sim.should_hold_for_finisher(
                card_cfg=sim.hand[root_map[a][1]].cfg if root_map.get(a, ("", -1))[0] == "card" else None,
                drink_cfg=sim.available_drinks[root_map[a][1]] if root_map.get(a, ("", -1))[0] == "drink" else None,
                fin_window=fin_window,
                has_813=has_813,
                has_zeroing=has_zeroing,
                has_kimegao=has_kimegao,
            )
        ]
        if hold_filtered and len(hold_filtered) != len(root_legal):
            root_legal = hold_filtered
            root_mask = np.zeros_like(root_mask)
            for a in root_legal:
                root_mask[a] = True

        if sim.double_card_effect_cards > 0 or sim.has_armed_active_retrigger(same_turn_only=True):
            other_2x_targets = any(
                root_map.get(a, ("", -1))[0] == "card"
                and not rules.is_trouble_card(sim.hand[root_map[a][1]].cfg)
                and not rules.is_resource_zeroing_finisher(sim.hand[root_map[a][1]].cfg)
                and sim.hand[root_map[a][1]].cfg.rarity != "L"
                and (sim.double_card_effect_cards > 0 or sim.hand[root_map[a][1]].cfg.card_type == "active")
                for a in root_legal
            )
            no_2x_zero_filtered = [
                a
                for a in root_legal
                if not (
                    root_map.get(a, ("", -1))[0] == "card"
                    and sim.should_forbid_double_on_card(
                        sim.hand[root_map[a][1]].cfg,
                        has_other_double_target=other_2x_targets,
                    )
                )
            ]
            if no_2x_zero_filtered and len(no_2x_zero_filtered) != len(root_legal):
                root_legal = no_2x_zero_filtered
                root_mask = np.zeros_like(root_mask)
                for a in root_legal:
                    root_mask[a] = True

        narrowed_root, handled_armed_active = rules.narrow_armed_or_combo_root_legal(
            sim,
            root_legal,
            root_map,
            fin_window=fin_window,
            end_turn_action_id=agent.codec.end_turn_action_id,
        )
        if narrowed_root is not None:
            root_legal = narrowed_root
            root_mask = np.zeros_like(root_mask)
            for a in root_legal:
                root_mask[a] = True

        if not handled_armed_active and len(root_legal) > 1:
            legal_h_indices = {
                root_map[a][1]
                for a in root_legal
                if root_map.get(a, ("", -1))[0] == "card"
            }
            non_deferred_root = [
                a
                for a in root_legal
                if not (
                    root_map.get(a, ("", -1))[0] == "card"
                    and sim.should_defer_exiler_for_free_trouble_generator(
                        sim.hand[root_map[a][1]],
                        candidate_hand_indices=legal_h_indices,
                    )
                )
            ]
            if non_deferred_root and len(non_deferred_root) != len(root_legal):
                root_legal = non_deferred_root
                root_mask = np.zeros_like(root_mask)
                for a in root_legal:
                    root_mask[a] = True

            if len(root_legal) > 1:
                if sim.card_uses_remaining == 1:
                    dom_aids = {
                        a
                        for a in root_legal
                        if root_map.get(a, ("", -1))[0] == "card"
                        and sim.is_safe_dominating_free_card(sim.hand[root_map[a][1]])
                    }
                else:
                    dom_aids = {
                        a
                        for a in root_legal
                        if root_map.get(a, ("", -1))[0] == "card"
                        and (
                            sim.has_unused_memory_extra_use(sim.hand[root_map[a][1]])
                            or sim.is_free_trouble_gen_paired_with_free_exiler(sim.hand[root_map[a][1]])
                            or (
                                not sim.should_preserve_active_troubles()
                                and sim.can_exile_deck_or_discard_trouble_on_play(sim.hand[root_map[a][1]])
                            )
                        )
                        and sim.is_safe_dominating_free_card(sim.hand[root_map[a][1]])
                    }
                    if dom_aids:
                        dom_aids |= {
                            a
                            for a in root_legal
                            if root_map.get(a, ("", -1))[0] == "card"
                            and sim.is_safe_dominating_free_card(sim.hand[root_map[a][1]])
                        }
                if dom_aids:
                    pruned_legal = [
                        a for a in root_legal if a in dom_aids or root_map.get(a, ("", -1))[0] == "drink"
                    ]
                    if pruned_legal:
                        root_legal = pruned_legal
                        root_mask = np.zeros_like(root_mask)
                        for a in root_legal:
                            root_mask[a] = True

        if agent.codec.end_turn_action_id in root_legal and len(root_legal) > 1:
            has_non_trouble_card = any(
                root_map.get(a, ("", -1))[0] == "card"
                and not sim.is_trouble_card(sim.hand[root_map[a][1]].cfg)
                for a in root_legal
            )
            has_trouble_card = any(
                root_map.get(a, ("", -1))[0] == "card"
                and sim.is_trouble_card(sim.hand[root_map[a][1]].cfg)
                for a in root_legal
            )
            if sim.should_prune_blank_end_turn(
                has_non_trouble_card=has_non_trouble_card,
                has_trouble_card=has_trouble_card,
            ):
                root_legal = [a for a in root_legal if a != agent.codec.end_turn_action_id]
                root_mask = np.zeros_like(root_mask)
                for a in root_legal:
                    root_mask[a] = True

    root_action_bonus: Dict[int, float] = {}
    if (
        cfg.early_trouble_exile_q_bonus > 0.0
        and sim.turn <= int(cfg.early_trouble_exile_max_turn)
        and sim.double_card_effect_cards == 0
        and not sim.has_armed_active_retrigger(same_turn_only=True)
        and not sim.has_armed_mental_retrigger(same_turn_only=True)
        and not sim.should_preserve_active_troubles()
        and sim.has_trouble_in_deck_or_discard()
    ):
        root_extra_use_aids = {
            a
            for a in root_legal
            if root_map.get(a, ("", -1))[0] == "card"
            and 0 <= root_map[a][1] < len(sim.hand)
            and sim.is_free_action_card(sim.hand[root_map[a][1]])
        }
        for a in root_legal:
            kind, idx = root_map.get(a, ("", -1))
            if kind == "card" and 0 <= idx < len(sim.hand):
                inst = sim.hand[idx]
                if (
                    (not root_extra_use_aids or a in root_extra_use_aids)
                    and sim.can_exile_deck_or_discard_trouble_on_play(inst, has_deck_discard_trouble=True)
                ):
                    root_action_bonus[int(a)] = float(cfg.early_trouble_exile_q_bonus)

    obs = agent.encoder.encode(sim) if agent.net is not None else np.empty(0, dtype=np.float64)
    priors, val = agent._priors_and_value(obs, root_mask, root_legal, sim=sim, action_map=root_map)
    return {
        "root_legal": [int(a) for a in root_legal],
        "fast_path": fast_path,
        "fast_path_action": fast_path_action,
        "priors": [float(x) for x in priors],
        "value": float(val),
        "root_action_bonus": root_action_bonus,
    }


def _assert_root_and_priors_parity(
    label: str,
    sim: HeadlessBattleSimulator,
    codec: GakumasActionCodec,
    encoder: GakumasFeatureEncoder,
    net: Optional[PolicyValueNet],
    cfg: ISMCTSConfig,
    *,
    allowed_root_actions: Optional[Set[int]] = None,
    tol: float = 1e-9,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    py_agent = ISMCTSAgent(codec=codec, encoder=encoder, net=net, cfg=cfg)
    rs_agent = RustISMCTSAgent(codec=codec, encoder=encoder, net=net, cfg=cfg, backend="rust")

    py_info = _python_inspect_root_and_priors(py_agent, sim, allowed_root_actions=allowed_root_actions)
    rs_info = rs_agent.inspect_root_and_priors(sim, allowed_root_actions=allowed_root_actions)

    assert rs_info["fast_path"] == py_info["fast_path"], (
        f"[{label}] fast_path mismatch: rust={rs_info['fast_path']} py={py_info['fast_path']}"
    )
    assert rs_info["fast_path_action"] == py_info["fast_path_action"], (
        f"[{label}] fast_path_action mismatch: rust={rs_info['fast_path_action']} py={py_info['fast_path_action']}"
    )
    assert sorted(int(a) for a in rs_info["root_legal"]) == sorted(int(a) for a in py_info["root_legal"]), (
        f"[{label}] root_legal mismatch:\n"
        f"  rust={[codec.action_name(int(a)) for a in rs_info['root_legal']]} ({rs_info['root_legal']})\n"
        f"  py  ={[codec.action_name(int(a)) for a in py_info['root_legal']]} ({py_info['root_legal']})"
    )

    if py_info["fast_path"] is None:
        rs_priors = np.asarray(rs_info["priors"], dtype=np.float64)
        py_priors = np.asarray(py_info["priors"], dtype=np.float64)
        assert rs_priors.shape == py_priors.shape, f"[{label}] priors shape mismatch"
        max_prior_diff = float(np.max(np.abs(rs_priors - py_priors))) if rs_priors.size else 0.0
        assert max_prior_diff < tol, (
            f"[{label}] priors max diff {max_prior_diff:.3e} >= {tol:.1e}:\n"
            + "\n".join(
                f"  a={a} ({codec.action_name(a)}): rust={rs_priors[a]:.12f} py={py_priors[a]:.12f} "
                f"diff={abs(rs_priors[a] - py_priors[a]):.3e}"
                for a in py_info["root_legal"]
                if abs(rs_priors[a] - py_priors[a]) >= tol
            )
        )
        val_diff = abs(float(rs_info["value"]) - float(py_info["value"]))
        assert val_diff < tol, f"[{label}] value mismatch: rust={rs_info['value']} py={py_info['value']} diff={val_diff:.3e}"

        rs_bonus = {int(k): float(v) for k, v in (rs_info.get("root_action_bonus") or {}).items()}
        py_bonus = {int(k): float(v) for k, v in (py_info.get("root_action_bonus") or {}).items()}
        assert set(rs_bonus.keys()) == set(py_bonus.keys()), (
            f"[{label}] root_action_bonus keys mismatch: rust={rs_bonus} py={py_bonus}"
        )
        for bk in py_bonus:
            assert abs(rs_bonus[bk] - py_bonus[bk]) < tol, (
                f"[{label}] root_action_bonus[{bk}] mismatch: rust={rs_bonus[bk]} py={py_bonus[bk]}"
            )
    return py_info, rs_info


def _build_sense_hif_round2_preset(db: GakumasDB) -> BattleConfig:
    """Realistic 22-card Sense H.I.F Round 2 loadout (#139 [ガラクタロード] 姫崎 莉波)."""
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


def _step_sim_safely(sim: HeadlessBattleSimulator, codec: GakumasActionCodec, rng: random.Random, steps: int) -> None:
    """Advance `sim` several legal steps while stopping before battle end."""
    for _ in range(steps):
        if sim.turns_remaining <= 1:
            break
        _, amap = codec.legal_mask_and_map(sim, prune_dominated=False)
        legal = list(amap.keys())
        if not legal:
            break
        aid = rng.choice(legal)
        kind, idx = amap[aid]
        sim.step(kind, idx)


def _assert_pinned_rollout_exact_match(
    label: str,
    sim: HeadlessBattleSimulator,
    codec: GakumasActionCodec,
    encoder: GakumasFeatureEncoder,
    net: PolicyValueNet,
    *,
    num_dets: int = 3,
) -> None:
    """Pin entire draw_pile and verify Rust vs Python full greedy rollout terminal scores match EXACTLY.

    This validates both `BattleSim::from_state_snapshot` (all mid-battle fields, triggers, hardcoded P-items,
    all 12 timed buffs, CardGrowth, metamorphosis, memory_* counters, extra_card_defs) AND `determinize`
    preserving `draw_pile[..pinned_top_deck_count]`.
    """
    sim_pinned = sim.clone()
    sim_pinned.pinned_top_deck_count = len(sim_pinned.draw_pile)
    cfg = ISMCTSConfig(
        num_simulations=4,
        value_weight=0.0,
        rollout_depth=0,
        rollout_temperature=0.0,
        prune_dominated_free_actions=True,
    )
    py_agent = ISMCTSAgent(codec=codec, encoder=encoder, net=net, cfg=cfg)
    rs_agent = RustISMCTSAgent(codec=codec, encoder=encoder, net=net, cfg=cfg, backend="rust")

    # 1) Exact obs/mask/prior/value parity at the mid-battle root
    _assert_root_and_priors_parity(f"{label}_root", sim_pinned, codec, encoder, net, cfg, tol=1e-9)

    # 2) Pick deterministic (non-random-spawning) candidate actions from current legal map
    _, amap = codec.legal_mask_and_map(sim_pinned, prune_dominated=False)
    cand_steps: List[Tuple[str, int]] = []
    for aid, (kind, idx) in amap.items():
        if kind == "card":
            c_dsl = ((sim_pinned.hand[idx].cfg.dsl_actions or "") + " " + (sim_pinned.hand[idx].cfg.dsl_effects or "")).lower()
            if any(tok in c_dsl for tok in ("random", "addcardtodeck(", "addcardtodeckatrandom")):
                continue
        elif kind == "drink":
            d_dsl = (sim_pinned.available_drinks[idx].dsl_actions or "").lower()
            if any(tok in d_dsl for tok in ("random", "addcardtohand")):
                continue
        cand_steps.append((kind, idx))
        if len(cand_steps) >= 2:
            break
    if not cand_steps:
        cand_steps = [("end_turn", 0)]

    # Run Python greedy rollout on each candidate (stopping if a reshuffle or random op would occur during rollout)
    rs_means, _ = rs_agent.evaluate_unmapped_candidates(
        sim_pinned,
        random.Random(777),
        cand_steps,
        baseline_step=None,
        num_dets=num_dets,
    )
    for ci, (ck, cidx) in enumerate(cand_steps):
        d = sim_pinned.determinize(random.Random(777 + ci), keep_logs=False)
        prev_reshuf = d.reshuffle_count
        d.step(ck, cidx)
        # Step greedily like _rollout_value, tracking if reshuffle happened
        rollout_clean = True
        steps = 0
        while d.turns_remaining > 0 and steps < cfg.max_steps_per_rollout:
            steps += 1
            mask, action_map = codec.legal_mask_and_map(d, prune_dominated=cfg.prune_dominated_free_actions)
            legal = list(action_map.keys())
            if len(legal) == 1:
                chosen = legal[0]
            else:
                obs = encoder.encode(d)
                probs, _ = net.predict_single(obs, mask)
                chosen = legal[int(np.argmax([probs[a] for a in legal]))]
            tk, tidx = action_map[chosen]
            if tk == "card":
                c_dsl = ((d.hand[tidx].cfg.dsl_actions or "") + " " + (d.hand[tidx].cfg.dsl_effects or "")).lower()
                if any(tok in c_dsl for tok in ("random", "addcardtodeck(", "addcardtodeckatrandom")):
                    rollout_clean = False
                    break
            elif tk == "drink":
                d_dsl = (d.available_drinks[tidx].dsl_actions or "").lower()
                if any(tok in d_dsl for tok in ("random", "addcardtohand")):
                    rollout_clean = False
                    break
            d.step(tk, tidx)
            if d.reshuffle_count > prev_reshuf:
                rollout_clean = False
                break
        if rollout_clean:
            py_score = float(d.score)
            assert abs(rs_means[ci] - py_score) < 1e-3, (
                f"[{label}] pinned rollout terminal score diff for step {(ck, cidx)}: "
                f"rust={rs_means[ci]:.4f} vs py={py_score:.4f}"
            )


# ---------------------------------------------------------------------------
# 1. Mid-battle SimStateSnapshotIR Round-Trip Parity & Determinize Pin Preservation
# ---------------------------------------------------------------------------


def test_midbattle_snapshot_roundtrip_and_determinize_pin_preservation():
    """Verify full mid-battle SimStateSnapshotIR round-trip for Logic & Sense + determinize pin preservation."""
    assert is_rust_ismcts_available(), "gakumas_sim_rs.RustISMCTSSearcher must be built & installed"

    with GakumasDB("gakumas_library.db") as db:
        # --- A. Logic mid-battle with hardcoded P-items #509, #404, #9136, all 12 timed buffs,
        #        CardGrowth, memory_* counters, pinned_top_deck_count, and ad-hoc extra_card_defs ---
        cfg_logic = build_last_run_hif_preset(db=db, stage="round2")
        # Include #509 (Misuzu), #404 (H.I.F / extra turn), and #9136 (Ume stick)
        extra_pitems = [
            _KNOWN_STAGE_P_ITEMS[509],
            _KNOWN_STAGE_P_ITEMS[404],
            _KNOWN_STAGE_P_ITEMS[9136],
        ]
        existing_ids = {int(it.item_id) for it in cfg_logic.p_items}
        cfg_logic.p_items = list(cfg_logic.p_items) + [it for it in extra_pitems if int(it.item_id) not in existing_ids]
        cfg_logic.randomize_turn_schedule = False
        cfg_logic.total_turns = 8
        cfg_logic.turn_schedule = cfg_logic.turn_schedule[:8]

        codec_l = GakumasActionCodec(cfg_logic, db=db)
        encoder_l = GakumasFeatureEncoder(codec_l)
        net_l = PolicyValueNet(encoder_l.obs_dim, codec_l.num_actions, hidden_dim=32, seed=42)

        sim_l = HeadlessBattleSimulator(cfg_logic, db=db, seed=101)
        _step_sim_safely(sim_l, codec_l, random.Random(101), steps=8)

        # Populate ALL 12 timed_* buff lists, CardGrowth, memory_* counters, hardcoded P-item counters
        sim_l.timed_gi_effect_buffs.append((0.25, 2, False))
        sim_l.timed_gi_gain_buffs.append((0.30, 3, True))
        sim_l.timed_score_buffs.append((0.50, 2, False))
        sim_l.timed_extra_gi_eot.append((2, 2, True))
        sim_l.timed_conc_effect_buffs.append((0.15, 2, False))
        sim_l.timed_gc_gain_buffs.append((0.20, 2, True))
        sim_l.timed_gc_addition_buffs.append((1, 2, False))
        sim_l.timed_conc_gain_buffs.append((0.20, 2, False))
        sim_l.timed_conc_addition_buffs.append((2, 2, True))
        sim_l.timed_mot_addition_buffs.append((2, 3, False))
        sim_l.timed_mot_gain_buffs.append((0.35, 2, True))
        sim_l.timed_score_debuffs.append((0.10, 2, False))
        sim_l.p_item_trigger_counts[509] = 1
        sim_l.p_item_trigger_counts[404] = 1
        sim_l.p_item_trigger_counts[9136] = 1
        sim_l.p_item_gi_counters[509] = 2
        if sim_l.hand:
            sim_l.hand[0].growth["g.score"] = 12.0
            sim_l.hand[0].growth["g.cost"] = -1.0
            sim_l.memory_extra_used_uids.add(sim_l.hand[0].uid)
            sim_l.memory_extra_used_base_ids.add(sim_l.hand[0].cfg.base_id)
            sim_l.memory_extra_use_counts[sim_l.hand[0].cfg.base_id] = 1
        if len(sim_l.hand) >= 2:
            sim_l.memory_exile_used_uids.add(sim_l.hand[1].uid)
            sim_l.memory_exile_used_base_ids.add(sim_l.hand[1].cfg.base_id)
        sim_l.pinned_top_deck_count = min(2, len(sim_l.draw_pile))

        # Verify snapshot serialization has 0 fallback reasons
        ir_l, ir_reasons_l = compile_sim_to_ir_dict(sim_l, codec_l, encoder_l)
        assert ir_reasons_l == [], f"Logic IR compile failed: {ir_reasons_l}"
        snap_l, snap_reasons_l = serialize_sim_state_snapshot(sim_l, codec_l, ir_l)
        assert snap_reasons_l == [], f"Logic snapshot serialize failed: {snap_reasons_l}"
        assert snap_l["pinned_top_deck_count"] == sim_l.pinned_top_deck_count
        assert len(snap_l["timed_score_buffs"]) >= 1 and len(snap_l["timed_score_debuffs"]) >= 1
        assert snap_l["card_effect_counters"].get("-509") == 2

        # Direct RustBattleEnv.load_state_snapshot + _diff_step + determinize obs-invariance check
        rs_env_l = RustBattleEnvWrapper(ir_l)
        rs_obs_l, rs_mask_l = rs_env_l._inner.load_state_snapshot(json.dumps(snap_l, separators=(",", ":")))
        py_obs_l = encoder_l.encode(sim_l)
        py_mask_l, _ = codec_l.legal_mask_and_map(sim_l, prune_dominated=True)
        sd_l = _diff_step(
            0,
            None,
            py_obs_l,
            np.asarray(rs_obs_l, dtype=np.float64),
            py_mask_l,
            np.asarray(rs_mask_l, dtype=bool),
            _snapshot_python_state(SimpleNamespace(sim=sim_l)),  # type: ignore[arg-type]
            rs_env_l.get_state(),
            obs_atol=1e-9,
        )
        assert sd_l is None, f"Logic load_state_snapshot diff: {sd_l}"
        pin_n = sim_l.pinned_top_deck_count
        expected_pinned_prefix = [c.cfg.card_id for c in sim_l.draw_pile[:pin_n]]
        for det_seed in (1, 2, 3, 4, 5):
            rs_env_l._inner.load_state_snapshot(json.dumps(snap_l, separators=(",", ":")))
            det_obs_l, det_mask_l = rs_env_l._inner.determinize(det_seed)
            assert np.max(np.abs(np.asarray(det_obs_l, dtype=np.float64) - py_obs_l)) < 1e-9
            assert np.array_equal(np.asarray(det_mask_l, dtype=bool), py_mask_l)
            det_st = rs_env_l.get_state()
            assert det_st["draw_card_ids"][:pin_n] == expected_pinned_prefix
            assert sorted(det_st["draw_card_ids"]) == sorted(c.cfg.card_id for c in sim_l.draw_pile)

        _assert_pinned_rollout_exact_match("logic_midbattle_full_state", sim_l, codec_l, encoder_l, net_l)

        # --- B. Sense mid-battle with hardcoded #513 (Metamorphosis!), dynamic card slots (#247 / Drink #19),
        #        ad-hoc mid-battle card -> extra_card_defs, CardGrowth, and pinned_top_deck_count ---
        cfg_sense = _build_sense_hif_round2_preset(db)
        cfg_sense.p_items = [_KNOWN_STAGE_P_ITEMS[425], _KNOWN_STAGE_P_ITEMS[513]]
        cfg_sense.randomize_turn_schedule = False
        cfg_sense.total_turns = 8
        cfg_sense.turn_schedule = cfg_sense.turn_schedule[:8]
        codec_s = GakumasActionCodec(cfg_sense, db=db)
        encoder_s = GakumasFeatureEncoder(codec_s)
        net_s = PolicyValueNet(encoder_s.obs_dim, codec_s.num_actions, hidden_dim=32, seed=43)

        sim_s = HeadlessBattleSimulator(cfg_sense, db=db, seed=202)
        _step_sim_safely(sim_s, codec_s, random.Random(202), steps=6)
        assert sim_s.metamorphosis in ("metamorphosisPreparation", "metamorphosisPerformance")
        # Inject an ad-hoc mid-battle card not in initial deck (tests extra_card_defs + dynamic slot)
        adhoc_cfg = _make_card_config(db, 141)  # アピール+ not in preset
        next_uid = max(sim_s._all_instances.keys(), default=0) + 1
        adhoc_inst = CardInstance(uid=next_uid, cfg=adhoc_cfg)
        adhoc_inst.growth["g.score"] = 8.0
        sim_s._all_instances[next_uid] = adhoc_inst
        sim_s._next_uid = max(getattr(sim_s, "_next_uid", next_uid + 1), next_uid + 1)
        if len(sim_s.hand) >= 5:
            sim_s.discard_pile.append(sim_s.hand.pop())
        sim_s.hand.append(adhoc_inst)
        sim_s.pinned_top_deck_count = min(2, len(sim_s.draw_pile))

        ir_s, ir_reasons_s = compile_sim_to_ir_dict(sim_s, codec_s, encoder_s)
        assert ir_reasons_s == [], f"Sense IR compile failed: {ir_reasons_s}"
        snap_s, snap_reasons_s = serialize_sim_state_snapshot(sim_s, codec_s, ir_s)
        assert snap_reasons_s == [], f"Sense snapshot serialize failed: {snap_reasons_s}"
        assert snap_s["metamorphosis"] == sim_s.metamorphosis

        # Direct RustBattleEnv.load_state_snapshot check on Sense mid-battle state (with #513 + extra_card_defs)
        rs_env_s = RustBattleEnvWrapper(ir_s)
        rs_obs_s, rs_mask_s = rs_env_s._inner.load_state_snapshot(json.dumps(snap_s, separators=(",", ":")))
        py_obs_s = encoder_s.encode(sim_s)
        py_mask_s, _ = codec_s.legal_mask_and_map(sim_s, prune_dominated=True)
        sd_s = _diff_step(
            0,
            None,
            py_obs_s,
            np.asarray(rs_obs_s, dtype=np.float64),
            py_mask_s,
            np.asarray(rs_mask_s, dtype=bool),
            _snapshot_python_state(SimpleNamespace(sim=sim_s)),  # type: ignore[arg-type]
            rs_env_s.get_state(),
            obs_atol=1e-9,
        )
        assert sd_s is None, f"Sense load_state_snapshot diff: {sd_s}"

        _assert_pinned_rollout_exact_match("sense_midbattle_513_metamorphosis_adhoc", sim_s, codec_s, encoder_s, net_s)

        # --- C. Determinize pin preservation check (partial pin = 1 card on top of 12-card draw_pile) ---
        # Construct a 1-turn state where playing a draw-1 card draws draw_pile[0].
        # Put a unique high-score card (#814) at draw_pile[0] and pin=1, surrounded by 10 low-score cards (#35).
        # With value_weight=0.0, rollout_depth=0, playing drawCard(1) + #814 MUST yield identical high score
        # across 16 different determinizations because draw_pile[0] is pinned!
        draw_card = CardConfig(
            card_id=99701,
            name="TestDrawOneFree",
            base_id=99701,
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
                            {"type": "call", "name": "drawCard", "args": [{"type": "number", "value": 1}]},
                            {"type": "assignment", "lhs": "cardUsesRemaining", "op": "+=", "rhs": {"type": "number", "value": 1}},
                        ]
                    }
                ],
                "effects": [],
            },
        )
        cfg_pin = BattleConfig(
            scenario_id="pin_test",
            stage_name="pin_test",
            p_idol_id=139,
            idol_name="pin_test",
            plan="sense",
            idol_stats={"vocal": 2000, "dance": 2000, "visual": 2000},
            initial_stamina=40,
            max_stamina=44,
            initial_good_condition=15,
            initial_concentration=10,
            total_turns=1,
            turn_schedule=[TurnMultiplierSpec("Vi", 40.0)],
            deck=[
                draw_card,
                _make_card_config(db, 814),
                *[_make_card_config(db, 35) for _ in range(12)],
            ],
            drinks=[],
            p_items=[],
        )
        codec_p = GakumasActionCodec(cfg_pin, db=db)
        encoder_p = GakumasFeatureEncoder(codec_p)
        sim_p = HeadlessBattleSimulator(cfg_pin, db=db, seed=1)
        # Arrange hand=[draw_card] and draw_pile=[#814, #35, #35, ...] with pinned_top_deck_count=1
        all_cards = list(sim_p.hand) + list(sim_p.draw_pile)
        c_draw = next(c for c in all_cards if c.cfg.card_id == 99701)
        c_814 = next(c for c in all_cards if c.cfg.card_id == 814)
        others = [c for c in all_cards if c.uid not in (c_draw.uid, c_814.uid)]
        sim_p.hand = [c_draw]
        sim_p.draw_pile = [c_814] + others
        sim_p.pinned_top_deck_count = 1
        sim_p.card_uses_remaining = 1

        # Greedy policy that prefers #814 over #35 (use a net biased or simply only #814 is in hand after draw!)
        # Actually after playing draw_card, hand has ONLY [#814], so rollout is 100% deterministic!
        rs_pin = RustISMCTSAgent(
            codec=codec_p,
            encoder=encoder_p,
            net=None,
            cfg=ISMCTSConfig(num_simulations=4, value_weight=0.0, rollout_depth=0),
            backend="rust",
        )
        py_pin = ISMCTSAgent(
            codec=codec_p,
            encoder=encoder_p,
            net=None,
            cfg=ISMCTSConfig(num_simulations=4, value_weight=0.0, rollout_depth=0),
        )
        # Expected exact score when #814 is drawn & played
        d_ref = sim_p.determinize(random.Random(123), keep_logs=False)
        d_ref.step("card", 0)
        assert d_ref.hand[0].cfg.card_id == 814
        d_ref.step("card", 0)
        expected_pinned_score = float(d_ref.score)
        assert expected_pinned_score > 1000.0

        # Across 20 determinizations in BOTH RustBattleEnv and RustISMCTSSearcher, #814 MUST remain pinned at index 0!
        ir_p, r_p = compile_sim_to_ir_dict(sim_p, codec_p, encoder_p)
        assert r_p == []
        snap_p, sr_p = serialize_sim_state_snapshot(sim_p, codec_p, ir_p)
        assert sr_p == []
        snap_p_json = json.dumps(snap_p, separators=(",", ":"))
        rs_env_p = RustBattleEnvWrapper(ir_p)
        draw_aid = codec_p.card_slot_index(draw_card)
        for det_seed in range(1, 21):
            rs_env_p._inner.load_state_snapshot(snap_p_json)
            rs_env_p._inner.determinize(det_seed)
            rs_env_p.step(draw_aid)
            assert rs_env_p.get_state()["hand_card_ids"] == [814], (
                f"RustBattleEnv.determinize(seed={det_seed}) broke pinned_top_deck_count=1: {rs_env_p.get_state()['hand_card_ids']}"
            )

        c_means, _ = rs_pin.evaluate_unmapped_candidates(
            sim_p, random.Random(999), [("card", 0)], baseline_step=None, num_dets=20
        )
        assert abs(c_means[0] - expected_pinned_score) < 1e-3, (
            f"Determinize failed to preserve pinned_top_deck_count=1: "
            f"rust_mean={c_means[0]:.2f} vs expected={expected_pinned_score:.2f}"
        )


# ---------------------------------------------------------------------------
# 2. Exact Root Legal Set & Prior Distribution Parity (< 1e-9)
#    All 62 Sense P-Idols + Representative Logic P-Idols
# ---------------------------------------------------------------------------


def test_all_62_sense_and_representative_logic_pidols_root_and_priors_parity():
    """Verify < 1e-9 parity on root_legal, fast_path, priors, value, and root_action_bonus across all 62 Sense + 5 Logic P-idols."""
    assert is_rust_ismcts_available()

    conn = sqlite3.connect("gakumas_library.db")
    try:
        sense_pids = [
            int(r[0])
            for r in conn.execute("SELECT id FROM p_idols WHERE plan = 'sense' AND id != 131 ORDER BY id").fetchall()
        ]
    finally:
        conn.close()
    assert len(sense_pids) == 65

    logic_pids = [163, 136, 31, 122, 146]
    mcts_cfg = ISMCTSConfig(num_simulations=8, prune_dominated_free_actions=True)
    total_checks = 0

    with GakumasDB("gakumas_library.db") as db:
        # 1) All 62 Sense P-idols (initial + mid-battle, with neural net AND net=None on subset)
        for pid in sense_pids:
            sig = IDOL_SIGNATURE_START_CARD[pid]
            extras = list(IDOL_EXTRA_SIGNATURE_CARDS.get(pid, ()))
            deck_ids = list(
                dict.fromkeys([sig, *extras, 159, 163, 776, 113, 105, 111, 295, 35, 117, 119, 301, 23])
            )
            cfg = build_live_battle_config(
                db=db,
                scenario_id="hif_honsen",
                p_idol_id=pid,
                plan="sense",
                deck_card_ids=deck_ids,
                drinks=[12, 14, 22, 18],
                total_turns=8,
                stamina=36,
                max_stamina=44,
                initial_genki=10,
                buffs={"goodConditionTurns": 8, "concentration": 6},
            )
            codec = GakumasActionCodec(cfg, db=db)
            encoder = GakumasFeatureEncoder(codec)
            net = PolicyValueNet(encoder.obs_dim, codec.num_actions, hidden_dim=32, seed=1000 + pid)
            sim = HeadlessBattleSimulator(cfg, db=db, seed=pid)

            _assert_root_and_priors_parity(f"sense_pid{pid}_init", sim, codec, encoder, net, mcts_cfg)
            total_checks += 1

            _step_sim_safely(sim, codec, random.Random(5000 + pid), steps=4)
            if sim.turns_remaining > 0:
                _assert_root_and_priors_parity(f"sense_pid{pid}_mid", sim, codec, encoder, net, mcts_cfg)
                total_checks += 1
                if pid % 10 == 0:
                    _assert_root_and_priors_parity(f"sense_pid{pid}_mid_nonet", sim, codec, encoder, None, mcts_cfg)
                    total_checks += 1

        # 2) Representative Logic P-idols (#163, #136, #31, #122, #146)
        for pid in logic_pids:
            sig = IDOL_SIGNATURE_START_CARD[pid]
            extras = list(IDOL_EXTRA_SIGNATURE_CARDS.get(pid, ()))
            deck_ids = list(
                dict.fromkeys([sig, *extras, 137, 299, 778, 772, 153, 517, 399, 171, 23])
            )
            cfg = build_live_battle_config(
                db=db,
                scenario_id="hif_honsen",
                p_idol_id=pid,
                plan="logic",
                deck_card_ids=deck_ids,
                drinks=[25, 13, 12],
                total_turns=10,
                stamina=36,
                max_stamina=44,
                initial_genki=20,
                buffs={"goodImpressionTurns": 8, "motivation": 8},
            )
            codec = GakumasActionCodec(cfg, db=db)
            encoder = GakumasFeatureEncoder(codec)
            net = PolicyValueNet(encoder.obs_dim, codec.num_actions, hidden_dim=32, seed=2000 + pid)
            sim = HeadlessBattleSimulator(cfg, db=db, seed=pid)

            _assert_root_and_priors_parity(f"logic_pid{pid}_init", sim, codec, encoder, net, mcts_cfg)
            total_checks += 1

            _step_sim_safely(sim, codec, random.Random(6000 + pid), steps=5)
            if sim.turns_remaining > 0:
                _assert_root_and_priors_parity(f"logic_pid{pid}_mid", sim, codec, encoder, net, mcts_cfg)
                _assert_root_and_priors_parity(f"logic_pid{pid}_mid_nonet", sim, codec, encoder, None, mcts_cfg)
                total_checks += 2

    assert total_checks >= 135


# ---------------------------------------------------------------------------
# 3. Targeted Sense & Logic Armed / Combo / Prior Edge-Case Parity (< 1e-9)
# ---------------------------------------------------------------------------


def test_targeted_sense_armed_combo_root_and_priors_parity():
    """Verify exact <1e-9 parity on Sense armed #813 2x, Drink #22 tutor, draw_pile<=3 wait, #619 zeroing, early passive drink."""
    assert is_rust_ismcts_available()
    mcts_cfg = ISMCTSConfig(num_simulations=8, prune_dominated_free_actions=True)

    with GakumasDB("gakumas_library.db") as db:
        # 1) Early passive drink fast-path (#20 マキアート)
        cfg_early = BattleConfig(
            scenario_id="sense_early_drink",
            stage_name="sense_early_drink",
            p_idol_id=139,
            idol_name="rinami",
            plan="sense",
            idol_stats={"vocal": 1800, "dance": 1800, "visual": 2400},
            initial_stamina=36,
            max_stamina=44,
            total_turns=6,
            turn_schedule=[TurnMultiplierSpec("Vi", 40.0)] * 6,
            deck=[_make_card_config(db, cid) for cid in (814, 163, 159, 35, 35, 35, 35, 35)],
            drinks=[_make_drink_config(db, 20), _make_drink_config(db, 12)],
            p_items=[],
        )
        codec_e = GakumasActionCodec(cfg_early, db=db)
        enc_e = GakumasFeatureEncoder(codec_e)
        net_e = PolicyValueNet(enc_e.obs_dim, codec_e.num_actions, hidden_dim=32, seed=11)
        sim_e = HeadlessBattleSimulator(cfg_early, db=db, seed=1)
        py_i, rs_i = _assert_root_and_priors_parity("sense_early_passive_drink", sim_e, codec_e, enc_e, net_e, mcts_cfg)
        assert rs_i["fast_path"] == "early_passive_drink"
        assert rs_i["fast_path_action"] == codec_e.drink_id_to_action[20]

        # Also check RustISMCTSAgent.select_action returns fast_path + skipped_search
        rs_agent_e = RustISMCTSAgent(codec=codec_e, encoder=enc_e, net=net_e, cfg=mcts_cfg, backend="rust")
        act_e, stats_e = rs_agent_e.select_action(sim_e, random.Random(1))
        assert act_e == codec_e.drink_id_to_action[20]
        assert stats_e.get("fast_path") == "early_passive_drink"
        assert stats_e.get("skipped_search") is True
        assert stats_e.get("backend") == "rust"

        # 2) Sense #814 armed 2x, Drink #22 tutor, and draw_pile <= 3 wait
        cfg_s = BattleConfig(
            scenario_id="sense_combos",
            stage_name="sense_combos",
            p_idol_id=139,
            idol_name="rinami",
            plan="sense",
            idol_stats={"vocal": 1800, "dance": 1800, "visual": 2600},
            initial_stamina=36,
            max_stamina=44,
            initial_good_condition=12,
            initial_concentration=10,
            total_turns=6,
            turn_schedule=[TurnMultiplierSpec("Vi", 40.0)] * 6,
            deck=[
                _make_card_config(db, 814),
                _make_card_config(db, 163),
                _make_card_config(db, 776),
                _make_card_config(db, 159),
                _make_card_config(db, 113),
                *[_make_card_config(db, 35) for _ in range(6)],
            ],
            drinks=[_make_drink_config(db, 22), _make_drink_config(db, 12)],
            p_items=[],
        )
        codec_s = GakumasActionCodec(cfg_s, db=db)
        enc_s = GakumasFeatureEncoder(codec_s)
        net_s = PolicyValueNet(enc_s.obs_dim, codec_s.num_actions, hidden_dim=32, seed=12)

        # 2a) Armed 2x with #814 in hand -> narrows to #814 + drinks
        sim_armed = HeadlessBattleSimulator(cfg_s, db=db, seed=2)
        all_c = list(sim_armed.hand) + list(sim_armed.draw_pile)
        c814 = next(c for c in all_c if c.cfg.card_id == 814)
        c776 = next(c for c in all_c if c.cfg.card_id == 776)
        c35 = next(c for c in all_c if c.cfg.card_id == 35)
        sim_armed.hand = [c814, c776, c35]
        sim_armed.draw_pile = [c for c in all_c if c.uid not in {x.uid for x in sim_armed.hand}]
        sim_armed.double_card_effect_cards = 1
        sim_armed.turns_remaining = 2
        py_a, rs_a = _assert_root_and_priors_parity("sense_814_armed_2x", sim_armed, codec_s, enc_s, net_s, mcts_cfg)
        assert codec_s.card_slot_index(c814.cfg) in rs_a["root_legal"]
        assert codec_s.card_slot_index(c35.cfg) not in rs_a["root_legal"]

        # 2b) Armed 2x with #814 in draw_pile & Drink #22 available -> narrows to Drink #22 (+ score buff drink #12)
        sim_tutor = HeadlessBattleSimulator(cfg_s, db=db, seed=3)
        all_c = list(sim_tutor.hand) + list(sim_tutor.draw_pile)
        c814 = next(c for c in all_c if c.cfg.card_id == 814)
        c776 = next(c for c in all_c if c.cfg.card_id == 776)
        c35s = [c for c in all_c if c.cfg.card_id == 35]
        sim_tutor.hand = [c776, c35s[0], c35s[1]]
        sim_tutor.draw_pile = [c814] + [c for c in all_c if c.uid not in {x.uid for x in sim_tutor.hand} and c.uid != c814.uid]
        sim_tutor.double_card_effect_cards = 1
        sim_tutor.turns_remaining = 2
        py_t, rs_t = _assert_root_and_priors_parity("sense_drink22_tutor_armed", sim_tutor, codec_s, enc_s, net_s, mcts_cfg)
        assert codec_s.drink_id_to_action[22] in rs_t["root_legal"]
        assert codec_s.card_slot_index(c776.cfg) not in rs_t["root_legal"]

        # 2c) Armed 2x with #814 in draw_pile (len<=3), no Drink #22, eff_rem==2 -> narrows to END_TURN (+ drinks)
        sim_wait = sim_tutor.clone()
        sim_wait.available_drinks = [d for d in sim_wait.available_drinks if d.drink_id != 22]
        sim_wait.discard_pile.extend(sim_wait.draw_pile[3:])
        sim_wait.draw_pile = sim_wait.draw_pile[:3]
        assert any(c.cfg.base_id == 813 for c in sim_wait.draw_pile) and len(sim_wait.draw_pile) <= 3
        py_w, rs_w = _assert_root_and_priors_parity("sense_draw_pile_le3_wait", sim_wait, codec_s, enc_s, net_s, mcts_cfg)
        assert codec_s.end_turn_action_id in rs_w["root_legal"]
        assert codec_s.card_slot_index(c776.cfg) not in rs_w["root_legal"]

        # 3) Sense #619 zeroing finisher: held at eff_rem > 1, and forbidden under armed 2x at eff_rem == 1 when other 2x target exists
        cfg_619 = BattleConfig(
            scenario_id="sense_619",
            stage_name="sense_619",
            p_idol_id=114,
            idol_name="china114",
            plan="sense",
            idol_stats={"vocal": 1800, "dance": 2400, "visual": 2000},
            initial_stamina=36,
            max_stamina=44,
            initial_good_condition=12,
            initial_concentration=10,
            total_turns=5,
            turn_schedule=[TurnMultiplierSpec("Da", 40.0)] * 5,
            deck=[
                _make_card_config(db, 619, force_initial_hand_override=True),
                _make_card_config(db, 776, force_initial_hand_override=True),
                _make_card_config(db, 35, force_initial_hand_override=True),
                *[_make_card_config(db, 35) for _ in range(8)],
            ],
            drinks=[_make_drink_config(db, 12)],
            p_items=[],
        )
        codec_619 = GakumasActionCodec(cfg_619, db=db)
        enc_619 = GakumasFeatureEncoder(codec_619)
        net_619 = PolicyValueNet(enc_619.obs_dim, codec_619.num_actions, hidden_dim=32, seed=13)
        sim_619 = HeadlessBattleSimulator(cfg_619, db=db, seed=4)
        sim_619.turns_remaining = 3
        py_z1, rs_z1 = _assert_root_and_priors_parity("sense_619_hold_rem3", sim_619, codec_619, enc_619, net_619, mcts_cfg)
        slot_619 = codec_619.card_slot_index(_make_card_config(db, 619))
        assert slot_619 not in rs_z1["root_legal"]

        sim_619_2x = sim_619.clone()
        sim_619_2x.turns_remaining = 1
        sim_619_2x.double_card_effect_cards = 1
        sim_619_2x.card_uses_remaining = 2
        py_z2, rs_z2 = _assert_root_and_priors_parity("sense_619_forbid_2x_rem1", sim_619_2x, codec_619, enc_619, net_619, mcts_cfg)
        assert slot_619 not in rs_z2["root_legal"]


def test_targeted_logic_armed_combo_priors_and_early_exile_parity():
    """Verify exact <1e-9 parity on Logic #25+#778, #25+#772, rem==7 deep-deck #772, eff_rem==2 #399, #516 daydream, early trouble exile."""
    assert is_rust_ismcts_available()
    mcts_cfg = ISMCTSConfig(num_simulations=8, prune_dominated_free_actions=True)

    with GakumasDB("gakumas_library.db") as db:
        cfg_l = BattleConfig(
            scenario_id="logic_combos",
            stage_name="logic_combos",
            p_idol_id=163,
            idol_name="misuzu163",
            plan="logic",
            idol_stats={"vocal": 2500, "dance": 1400, "visual": 2000},
            initial_stamina=36,
            max_stamina=44,
            initial_genki=60,
            initial_good_impression=10,
            initial_motivation=12,
            total_turns=12,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 12,
            deck=[
                _make_card_config(db, 778),  # びしっとキメ顔+
                _make_card_config(db, 772),  # せのびの魔法+
                _make_card_config(db, 153),  # 200%スマイル+ (zeroing finisher)
                _make_card_config(db, 399),  # きらきら紙吹雪+ (at:turn drawCard(2))
                _make_card_config(db, 517),  # デイドリーミング+ (base_id=516)
                _make_card_config(db, 299, exiles_trouble_on_play=True),  # オトメゴコロ+ (non-free trouble exile)
                _make_card_config(db, 137, free_extra_use_first_play=True, exiles_trouble_on_play=True),  # free + exile
                _make_card_config(db, 171, free_extra_use_first_play=True),  # free extra use
                _make_card_config(db, 23),   # 眠気
                *[_make_card_config(db, 35) for _ in range(9)],
            ],
            drinks=[_make_drink_config(db, 25), _make_drink_config(db, 13)],
            p_items=[_KNOWN_STAGE_P_ITEMS[509]],
        )
        codec = GakumasActionCodec(cfg_l, db=db)
        enc = GakumasFeatureEncoder(codec)
        net = PolicyValueNet(enc.obs_dim, codec.num_actions, hidden_dim=32, seed=77)

        def _arrange(sim: HeadlessBattleSimulator, hand_cids: Sequence[int]) -> None:
            pool = list(sim.hand) + list(sim.draw_pile) + list(sim.discard_pile) + list(sim.exhaust_pile)
            sim.hand = []
            sim.discard_pile = []
            sim.exhaust_pile = []
            used_uids = set()
            for cid in hand_cids:
                c = next(x for x in pool if x.cfg.card_id == cid and x.uid not in used_uids)
                sim.hand.append(c)
                used_uids.add(c.uid)
            sim.draw_pile = [x for x in pool if x.uid not in used_uids]

        # 1) #25 + #778 ready combo at rem=4 (strips naked #778, narrows to #25 + safe free + non-retrigger drinks, prior floor 0.45)
        sim1 = HeadlessBattleSimulator(cfg_l, db=db, seed=10)
        _arrange(sim1, [778, 35, 35])
        sim1.turns_remaining = 4
        sim1.turn = 9
        py1, rs1 = _assert_root_and_priors_parity("logic_d25_778_ready_combo", sim1, codec, enc, net, mcts_cfg)
        assert codec.drink_id_to_action[25] in rs1["root_legal"]
        assert codec.card_slot_index(_make_card_config(db, 778)) not in rs1["root_legal"]

        # 1b) Armed same-turn active retrigger with #778 in hand (after drinking #25)
        sim1_armed = sim1.clone()
        d25_idx = next(i for i, d in enumerate(sim1_armed.available_drinks) if d.drink_id == 25)
        sim1_armed.step("drink", d25_idx)
        assert sim1_armed.has_armed_active_retrigger(same_turn_only=True)
        py1b, rs1b = _assert_root_and_priors_parity("logic_d25_778_armed", sim1_armed, codec, enc, net, mcts_cfg)
        assert codec.card_slot_index(_make_card_config(db, 778)) in rs1b["root_legal"]

        # 2) #25 + #772 live window (eff_rem=5, exhausting #171 so raw_rem == eff_rem) AND dead window (eff_rem=3)
        def _exhaust_171(sim: HeadlessBattleSimulator) -> None:
            for z in (sim.draw_pile, sim.discard_pile):
                for c in list(z):
                    if c.cfg.card_id == 171:
                        z.remove(c)
                        sim.exhaust_pile.append(c)

        sim2 = HeadlessBattleSimulator(cfg_l, db=db, seed=11)
        _arrange(sim2, [772, 35, 35])
        _exhaust_171(sim2)
        sim2.turns_remaining = 5
        sim2.turn = 8
        _assert_root_and_priors_parity("logic_d25_772_ready_rem5", sim2, codec, enc, net, mcts_cfg)

        sim2_no_d25 = sim2.clone()
        sim2_no_d25.available_drinks = [d for d in sim2_no_d25.available_drinks if d.drink_id != 25]
        _assert_root_and_priors_parity("logic_772_live_rem5_floor044", sim2_no_d25, codec, enc, net, mcts_cfg)

        sim2_dead = sim2_no_d25.clone()
        sim2_dead.turns_remaining = 3
        sim2_dead.turn = 10
        _assert_root_and_priors_parity("logic_772_dead_rem3_suppress", sim2_dead, codec, enc, net, mcts_cfg)

        # 3) eff_rem == 7 deep-deck #772 (draw_pile >= 6 -> NOT held) vs shallow-deck (HELD) vs raw_rem==7 + unplayed #171 (eff_rem==8 -> HELD)
        sim3_deep = HeadlessBattleSimulator(cfg_l, db=db, seed=12)
        _arrange(sim3_deep, [772, 35, 35])
        _exhaust_171(sim3_deep)
        sim3_deep.turns_remaining = 7
        sim3_deep.turn = 6
        assert len(sim3_deep.draw_pile) >= 6
        py3d, rs3d = _assert_root_and_priors_parity("logic_772_rem7_deep_deck", sim3_deep, codec, enc, net, mcts_cfg)
        assert codec.card_slot_index(_make_card_config(db, 772)) in rs3d["root_legal"] or codec.drink_id_to_action[25] in rs3d["root_legal"]

        sim3_shallow = sim3_deep.clone()
        sim3_shallow.discard_pile.extend(sim3_shallow.draw_pile[4:])
        sim3_shallow.draw_pile = sim3_shallow.draw_pile[:4]
        py3s, rs3s = _assert_root_and_priors_parity("logic_772_rem7_shallow_deck", sim3_shallow, codec, enc, net, mcts_cfg)
        assert codec.card_slot_index(_make_card_config(db, 772)) not in rs3s["root_legal"]

        sim3_with_171 = HeadlessBattleSimulator(cfg_l, db=db, seed=12)
        _arrange(sim3_with_171, [772, 35, 35])
        sim3_with_171.turns_remaining = 7
        sim3_with_171.turn = 6
        assert sim3_with_171.effective_turns_remaining() == 8
        py3e, rs3e = _assert_root_and_priors_parity("logic_772_rem7_with_unplayed_171_held", sim3_with_171, codec, enc, net, mcts_cfg)
        assert codec.card_slot_index(_make_card_config(db, 772)) not in rs3e["root_legal"]

        # 4) eff_rem == 2 #399 draw probe (with unexhausted #153 & active_cycle_cards > 3 -> floor 0.38)
        sim4 = HeadlessBattleSimulator(cfg_l, db=db, seed=13)
        _arrange(sim4, [399, 35, 35])
        _exhaust_171(sim4)
        sim4.available_drinks = []
        sim4.turns_remaining = 2
        sim4.turn = 11
        _assert_root_and_priors_parity("logic_rem2_399_draw_probe", sim4, codec, enc, net, mcts_cfg)

        # 5) #517 (base_id=516) Daydream with genki >= 200 -> floor 0.32
        sim5 = HeadlessBattleSimulator(cfg_l, db=db, seed=14)
        _arrange(sim5, [517, 35, 35])
        sim5.available_drinks = []
        sim5.turns_remaining = 4
        sim5.turn = 9
        sim5.genki = 250
        _assert_root_and_priors_parity("logic_516_daydream_genki250", sim5, codec, enc, net, mcts_cfg)

        # 6) Early trouble exile (turn <= 5, trouble #23 in draw_pile):
        #    - Case A: non-free exile #299 + free card #171 (with prune=False to test non_extra_cap directly!)
        #    - Case B: non-free exile #299 + #35 -> root_action_bonus[#299] == 0.03!
        sim6a = HeadlessBattleSimulator(cfg_l, db=db, seed=15)
        _arrange(sim6a, [299, 171, 35])
        sim6a.available_drinks = []
        sim6a.turn = 2
        sim6a.turns_remaining = 11
        assert any(c.cfg.base_id == 23 for c in sim6a.draw_pile)
        cfg_no_prune = ISMCTSConfig(num_simulations=8, prune_dominated_free_actions=False)
        _assert_root_and_priors_parity("logic_early_exile_non_extra_cap", sim6a, codec, enc, net, cfg_no_prune)

        sim6b = HeadlessBattleSimulator(cfg_l, db=db, seed=16)
        _arrange(sim6b, [299, 35, 35])
        sim6b.available_drinks = []
        sim6b.turn = 2
        sim6b.turns_remaining = 11
        py6b, rs6b = _assert_root_and_priors_parity("logic_early_exile_q_bonus", sim6b, codec, enc, net, mcts_cfg)
        slot_299 = codec.card_slot_index(_make_card_config(db, 299, exiles_trouble_on_play=True))
        assert abs(rs6b["root_action_bonus"].get(slot_299, 0.0) - 0.03) < 1e-12

        # 7) card_uses_remaining > 1 with unused memory extra-use free card (#137) + allowed_root_actions intersection
        sim7 = HeadlessBattleSimulator(cfg_l, db=db, seed=17)
        _arrange(sim7, [137, 299, 35])
        sim7.card_uses_remaining = 2
        sim7.turn = 2
        sim7.turns_remaining = 11
        _assert_root_and_priors_parity("logic_card_uses_gt1_mem_extra", sim7, codec, enc, net, mcts_cfg)
        allowed_sub = {
            codec.card_slot_index(_make_card_config(db, 299, exiles_trouble_on_play=True)),
            codec.card_slot_index(_make_card_config(db, 35)),
        }
        _assert_root_and_priors_parity(
            "logic_allowed_root_actions",
            sim7,
            codec,
            enc,
            net,
            mcts_cfg,
            allowed_root_actions=allowed_sub,
        )


# ---------------------------------------------------------------------------
# 4. End-to-End RustISMCTSAgent, Paired CRN Eval, Backend Modes (Config/Planner/CLI)
# ---------------------------------------------------------------------------


def test_ismcts_backend_modes_planner_crn_agent_and_cli(caplog):
    """Verify ismcts_backend='auto'|'rust'|'python', Anomaly/#288 fallback, LiveBattlePlanner sync + CRN, CLI."""
    assert is_rust_ismcts_available()

    with GakumasDB("gakumas_library.db") as db:
        cfg_logic = build_last_run_hif_preset(db=db, stage="round2")
        codec = GakumasActionCodec(cfg_logic, db=db)
        encoder = GakumasFeatureEncoder(codec)
        net = PolicyValueNet(encoder.obs_dim, codec.num_actions, hidden_dim=32, seed=55)
        sim = HeadlessBattleSimulator(cfg_logic, db=db, seed=55)

        # 1) RustISMCTSAgent backend="rust" vs "python" vs "auto"
        for mode, expected_be in (("rust", "rust"), ("auto", "rust"), ("python", "python")):
            agent = RustISMCTSAgent(
                codec=codec,
                encoder=encoder,
                net=net,
                cfg=ISMCTSConfig(num_simulations=16),
                backend=mode,
            )
            best_a, stats = agent.select_action(sim, random.Random(100))
            assert 0 <= best_a < codec.num_actions
            assert stats["backend"] == expected_be
            assert float(stats["elapsed_ms"]) >= 0.0
            assert stats["fallback_reasons"] == []
            assert agent.last_backend == expected_be

        # 2) Unsupported P-item #288 (Anomaly setStance): auto -> python fallback; rust -> RuntimeError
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
            deck=[_make_card_config(db, 35) for _ in range(8)],
            p_items=[_KNOWN_STAGE_P_ITEMS[288]],
        )
        c288 = GakumasActionCodec(cfg_288, db=db)
        e288 = GakumasFeatureEncoder(c288)
        s288 = HeadlessBattleSimulator(cfg_288, db=db, seed=1)

        ag_auto = RustISMCTSAgent(c288, e288, None, ISMCTSConfig(num_simulations=8), backend="auto")
        _, st_auto = ag_auto.select_action(s288, random.Random(1))
        assert st_auto["backend"] == "python"
        assert any("setStance" in r for r in st_auto["fallback_reasons"])

        ag_strict = RustISMCTSAgent(c288, e288, None, ISMCTSConfig(num_simulations=8), backend="rust")
        with pytest.raises(RuntimeError):
            ag_strict.select_action(s288, random.Random(1))

        # 3) Paired CRN evaluation (Rust vs Python sanity on candidate vs baseline)
        ag_crn_rs = RustISMCTSAgent(codec, encoder, net, ISMCTSConfig(num_simulations=8), backend="rust")
        cand_m, base_m = ag_crn_rs.evaluate_unmapped_candidates(
            sim,
            random.Random(303),
            [("card", 0), ("card", 1)],
            baseline_step=("end_turn", 0),
            num_dets=6,
        )
        assert len(cand_m) == 2 and len(base_m) == 2
        assert all(np.isfinite(x) and x >= 0.0 for x in cand_m + base_m)

        # 4) LiveBattlePlanner sync decision + unmapped CRN path + INFO log + status fields
        for be_mode in ("rust", "python"):
            planner = LiveBattlePlanner(
                db=db,
                cfg=LiveBattlePlannerConfig(
                    ppo_episodes=64,
                    ppo_episodes_per_update=16,
                    ppo_backend="rust",
                    ismcts_backend=be_mode,
                    ismcts_simulations=12,
                    async_pretrain_after_shop=False,
                    policy_cache_dir=None,
                ),
            )
            try:
                tracker = GameStateTracker(plan="logic", scenario_id="hif_honsen", p_idol_id=163)
                tracker.stage_deck_card_ids = [920, 922, 137, 299, 778, 772, 153, 35, 35, 35, 35, 35]
                tracker.stage_p_items = [{"item_id": 509, "name": "星々を統べる輝き+"}]
                legal_acts = [
                    LegalAction(choice_id=1, action_type="play_card", description="使用 オトメゴコロ+", bbox=BoundingBox(xmin=100, ymin=900, xmax=220, ymax=1080), payload={"card_id": 299, "hand_index": 0}),
                    LegalAction(choice_id=2, action_type="play_card", description="使用 デイドリーミング+", bbox=BoundingBox(xmin=250, ymin=900, xmax=370, ymax=1080), payload={"card_id": 517, "hand_index": 1}),
                    LegalAction(choice_id=3, action_type="play_card", description="使用 アピール+", bbox=BoundingBox(xmin=400, ymin=900, xmax=520, ymax=1080), payload={"card_id": 35, "hand_index": 2}),
                    LegalAction(choice_id=4, action_type="end_turn", description="结束回合", bbox=BoundingBox(xmin=850, ymin=900, xmax=980, ymax=980), payload={}),
                ]
                obs = ScreenObservation(
                    scene_type="battle_turn",
                    plan="logic",
                    week=12,
                    turn=1,
                    turns_remaining=6,
                    card_uses_remaining=1,
                    stamina=34,
                    max_stamina=44,
                    genki=12,
                    score=0,
                    buffs={"goodImpressionTurns": 6, "motivation": 6},
                    cards=[
                        RecognizedCard(name="オトメゴコロ+", card_id=299, bbox=BoundingBox(xmin=100, ymin=900, xmax=220, ymax=1080)),
                        # Unmapped card #517 not in tracker.stage_deck_card_ids -> exercises paired CRN eval!
                        RecognizedCard(name="デイドリーミング+", card_id=517, bbox=BoundingBox(xmin=250, ymin=900, xmax=370, ymax=1080)),
                        RecognizedCard(name="アピール+", card_id=35, bbox=BoundingBox(xmin=400, ymin=900, xmax=520, ymax=1080)),
                    ],
                    drinks=[RecognizedDrink(name="初星ブーストエキス", drink_id=25, bbox=BoundingBox(xmin=60, ymin=760, xmax=130, ymax=830))],
                    legal_actions=legal_acts,
                )
                caplog.clear()
                with caplog.at_level(logging.INFO, logger="demo.sim.live_battle_planner"):
                    choice_id, reason, mstats = planner.decide_battle_action(obs, legal_acts, tracker)
                assert choice_id in {1, 2, 3, 4}
                assert f"ismctsBackend={be_mode}" in reason
                assert "ismctsMs=" in reason
                assert any(f"ismctsBackend={be_mode}" in rec.getMessage() for rec in caplog.records)
                st = planner.get_ppo_backend_status()
                assert st["ismcts_configured_backend"] == be_mode
                assert st["rust_ismcts_available"] is True
                assert st["last_ismcts_backend"] == be_mode
                assert isinstance(st["last_ismcts_elapsed_ms"], float) and st["last_ismcts_elapsed_ms"] >= 0.0
                assert st["last_ismcts_fallback_reasons"] == []
            finally:
                planner.close()

        # 5) LocalHybridDecisionAgent + build_local_hif_runner + CLI --ismcts-backend
        la = LocalHybridDecisionAgent(db=db, ismcts_backend="rust")
        assert la.battle_planner.cfg.ismcts_backend == "rust"

        runner = build_local_hif_runner(
            controller_mode="mumu_ipc",
            ismcts_backend="python",
            ppo_backend="rust",
            async_pretrain_after_shop=False,
        )
        try:
            assert runner.agent.battle_planner.cfg.ismcts_backend == "python"
            assert runner.agent.battle_planner.cfg.ppo_backend == "rust"
        finally:
            runner.agent.close()
            runner.db.close()

        # CLI parser accepts --ismcts-backend {auto,rust,python}
        import demo.run_hif_local as run_hif_local

        src_text = Path(run_hif_local.__file__).read_text(encoding="utf-8")
        assert '"--ismcts-backend"' in src_text
        assert "ismcts_backend=args.ismcts_backend" in src_text


# ---------------------------------------------------------------------------
# 5. Speedup Benchmark (64 & 256 sims on Logic & Sense Round 2) + Multi-Seed Episode Parity
# ---------------------------------------------------------------------------


def test_logic_and_sense_ismcts_speedup_benchmark_and_episode_score_parity(capsys):
    """Benchmark single-decision latency (64 & 256 sims) + multi-seed play_episode score parity on Logic & Sense Round 2."""
    assert is_rust_ismcts_available()

    with GakumasDB("gakumas_library.db") as db:
        presets = [
            ("Logic_R2", build_last_run_hif_preset(db=db, stage="round2")),
            ("Sense_R2_139", _build_sense_hif_round2_preset(db)),
        ]
        bench_lines: List[str] = []

        for name, bcfg in presets:
            env = GakumasBattleEnv(bcfg, db=db, score_scale=1_000_000.0, record_logs=False)
            ppo_cfg = MaskablePPOConfig(
                hidden_dim=64,
                total_episodes=256,
                episodes_per_update=32,
                ppo_epochs=2,
                val_episodes=4,
                seed=777,
            )
            net, ppo_sum = train_ppo_with_rust(env, ppo_cfg, require_rust=True)
            assert ppo_sum["backend"] == "rust"

            # Advance 2 steps so the root state is a realistic multi-action mid-battle turn
            sim_bench = HeadlessBattleSimulator(bcfg, db=db, seed=2026, record_logs=False)
            for _ in range(3):
                _, amap = env.codec.legal_mask_and_map(sim_bench, prune_dominated=True)
                if len(amap) >= 3:
                    break
                aid = next(iter(amap.keys()))
                sim_bench.step(*amap[aid])

            for n_sims in (64, 256):
                icfg = ISMCTSConfig(num_simulations=n_sims)
                py_ag = ISMCTSAgent(env.codec, env.encoder, net=net, cfg=icfg)
                rs_ag = RustISMCTSAgent(env.codec, env.encoder, net=net, cfg=icfg, backend="rust")

                # Warm up searcher compilation cache once (simulating steady-state mid-battle turn decisions)
                rs_ag.select_action(sim_bench, random.Random(1))

                # Measure Python (average of 2 calls for 256, 3 calls for 64)
                py_reps = 3 if n_sims == 64 else 2
                t0 = time.perf_counter()
                for r in range(py_reps):
                    py_ag.select_action(sim_bench, random.Random(100 + r))
                py_ms = (time.perf_counter() - t0) * 1000.0 / py_reps

                # Measure Rust (average of 5 calls)
                rs_reps = 5
                t1 = time.perf_counter()
                for r in range(rs_reps):
                    _, st_r = rs_ag.select_action(sim_bench, random.Random(100 + r))
                    assert st_r["backend"] == "rust"
                rs_ms = (time.perf_counter() - t1) * 1000.0 / rs_reps

                speedup = py_ms / max(rs_ms, 1e-6)
                bench_lines.append(
                    f"[BENCH {name} sims={n_sims}] Rust={rs_ms:.2f}ms vs Python={py_ms:.2f}ms -> {speedup:.1f}x speedup"
                )
                assert speedup >= 3.0, f"{name} sims={n_sims} speedup too low: {speedup:.2f}x (Rust={rs_ms:.2f}ms, Py={py_ms:.2f}ms)"

            # Multi-seed play_episode score parity (16 seeds, 32 sims)
            ep_seeds = list(range(3001, 3017))
            ep_cfg = ISMCTSConfig(num_simulations=32)
            py_ep_ag = ISMCTSAgent(env.codec, env.encoder, net=net, cfg=ep_cfg)
            rs_ep_ag = RustISMCTSAgent(env.codec, env.encoder, net=net, cfg=ep_cfg, backend="rust")

            py_scores: List[float] = []
            rs_scores: List[float] = []
            for s in ep_seeds:
                sim_p = HeadlessBattleSimulator(bcfg, db=db, seed=s, record_logs=False)
                sim_r = HeadlessBattleSimulator(bcfg, db=db, seed=s, record_logs=False)
                res_p, _ = py_ep_ag.play_episode(sim_p, random.Random(s))
                res_r, st_ep = rs_ep_ag.play_episode(sim_r, random.Random(s))
                assert st_ep["backend"] == "rust"
                py_scores.append(float(res_p.final_score))
                rs_scores.append(float(res_r.final_score))

            py_mean = float(np.mean(py_scores))
            rs_mean = float(np.mean(rs_scores))
            rel_ratio = rs_mean / max(py_mean, 1.0)
            bench_lines.append(
                f"[EPISODE {name} 6-seed sims=32] Rust_mean={rs_mean:,.0f} vs Python_mean={py_mean:,.0f} (ratio={rel_ratio:.3f})"
            )
            # Rust & Python SO-ISMCTS (different RNG streams) should achieve closely comparable episode scores
            assert 0.80 <= rel_ratio <= 1.25, (
                f"{name} multi-seed play_episode score divergence: Rust={rs_mean:,.0f} vs Py={py_mean:,.0f} (ratio={rel_ratio:.3f})"
            )

        with capsys.disabled():
            print("\n" + "\n".join(bench_lines))

    assert not Path("demo/state").exists()


# ---------------------------------------------------------------------------
# 6. Post-Stage-2 Battle & Runner Optimization Parity Tests
# ---------------------------------------------------------------------------


def test_logic_drink12_hold_without_zeroing_finisher_parity():
    """W7 S169: #163 Logic deck WITHOUT #152/#153 holds Drink #12 (dur=3) at rem=9..4 and unlocks at rem=3..1 (0-diff)."""
    assert is_rust_ismcts_available()

    with GakumasDB("gakumas_library.db") as db:
        # Logic #163 deck with NO #152/#153 zeroing finisher, drinks [#25, #12]
        cfg = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="w7_s169_drink12_hold",
            p_idol_id=163,
            idol_name="[ガラクタロード] 秦谷 美鈴",
            plan="logic",
            idol_stats={"vocal": 2500, "dance": 1400, "visual": 2000},
            initial_stamina=36,
            max_stamina=44,
            initial_genki=30,
            initial_good_impression=12,
            initial_motivation=12,
            total_turns=9,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 9,
            deck=[
                _make_card_config(db, 920),
                _make_card_config(db, 922),
                _make_card_config(db, 778),
                _make_card_config(db, 299),
                _make_card_config(db, 137),
                *[_make_card_config(db, 35) for _ in range(7)],
            ],
            drinks=[_make_drink_config(db, 25), _make_drink_config(db, 12)],
            p_items=[_KNOWN_STAGE_P_ITEMS[509]],
        )
        codec = GakumasActionCodec(cfg, db=db)
        encoder = GakumasFeatureEncoder(codec)
        net = PolicyValueNet(encoder.obs_dim, codec.num_actions, hidden_dim=32, seed=169)
        mcts_cfg = ISMCTSConfig(num_simulations=8, prune_dominated_free_actions=True)
        d12_aid = codec.drink_id_to_action[12]

        sim = HeadlessBattleSimulator(cfg, db=db, seed=169)
        assert not sim.has_unexhausted_zeroing_finisher()

        # Put non-burst cards in hand so #25 combo narrowing doesn't obscure #12 visibility
        pool = list(sim.hand) + list(sim.draw_pile)
        c35s = [c for c in pool if c.cfg.card_id == 35][:3]
        sim.hand = list(c35s)
        sim.draw_pile = [c for c in pool if c.uid not in {x.uid for x in sim.hand}]

        ir_dict, ir_reasons = compile_sim_to_ir_dict(sim, codec, encoder, prune_dominated_free_actions=True)
        assert ir_reasons == []
        rs_env = RustBattleEnvWrapper(ir_dict)

        for rem in range(9, 0, -1):
            sim.turns_remaining = rem
            sim.turn = 10 - rem

            # 1) Env mask parity (Python GakumasBattleEnv codec vs RustBattleEnv.load_state_snapshot)
            py_mask, _ = codec.legal_mask_and_map(sim, prune_dominated=True)
            snap, s_reasons = serialize_sim_state_snapshot(sim, codec, ir_dict)
            assert s_reasons == []
            _, rs_mask = rs_env._inner.load_state_snapshot(json.dumps(snap, separators=(",", ":")))
            rs_mask_arr = np.asarray(rs_mask, dtype=bool)
            assert np.array_equal(rs_mask_arr, py_mask), f"rem={rem}: env mask diff"

            # 2) ISMCTS root + prior parity (< 1e-9)
            _, rs_info = _assert_root_and_priors_parity(
                f"logic163_d12_rem{rem}", sim, codec, encoder, net, mcts_cfg
            )

            if rem > 3:
                assert not bool(py_mask[d12_aid]), f"Drink #12 must be held at rem={rem}"
                assert d12_aid not in rs_info["root_legal"], f"Rust ISMCTS must hold Drink #12 at rem={rem}"
            else:
                assert bool(py_mask[d12_aid]), f"Drink #12 must be unlocked at rem={rem}"
                assert d12_aid in rs_info["root_legal"], f"Rust ISMCTS must unlock Drink #12 at rem={rem}"


def test_logic_armed_drink25_free_mental_299_before_778_and_starvation_guard_parity():
    """W7 S190: Armed #25 + hand [#778, #23, #299] plays #299 first then 2x #778; starvation guard prevents unaffordable Mental."""
    assert is_rust_ismcts_available()

    with GakumasDB("gakumas_library.db") as db:
        cfg = BattleConfig(
            scenario_id="hif_honsen",
            stage_name="w7_s190_armed25_299_778",
            p_idol_id=163,
            idol_name="[ガラクタロード] 秦谷 美鈴",
            plan="logic",
            idol_stats={"vocal": 2500, "dance": 1400, "visual": 2000},
            initial_stamina=32,
            max_stamina=44,
            initial_genki=18,
            initial_good_impression=195,
            initial_motivation=51,
            total_turns=10,
            turn_schedule=[TurnMultiplierSpec("Vo", 40.0)] * 10,
            deck=[
                _make_card_config(db, 778),  # びしっとキメ顔+ (active burst, cost-=5)
                _make_card_config(db, 299),  # オトメゴコロ+ (free mental, motivation-=3)
                _make_card_config(db, 297),  # 止められない想い+ (free mental, stamina-=4 -> tests starvation!)
                _make_card_config(db, 23),   # 眠気
                _make_card_config(db, 920),
                _make_card_config(db, 922),
                *[_make_card_config(db, 35) for _ in range(6)],
            ],
            drinks=[_make_drink_config(db, 25)],
            p_items=[_KNOWN_STAGE_P_ITEMS[509]],
        )
        codec = GakumasActionCodec(cfg, db=db)
        encoder = GakumasFeatureEncoder(codec)
        net = PolicyValueNet(encoder.obs_dim, codec.num_actions, hidden_dim=32, seed=190)
        mcts_cfg = ISMCTSConfig(num_simulations=16, prune_dominated_free_actions=True)

        aid_778 = codec.card_slot_index(_make_card_config(db, 778))
        aid_299 = codec.card_slot_index(_make_card_config(db, 299))
        aid_297 = codec.card_slot_index(_make_card_config(db, 297))

        sim = HeadlessBattleSimulator(cfg, db=db, seed=190)
        pool = list(sim.hand) + list(sim.draw_pile)
        c778 = next(c for c in pool if c.cfg.card_id == 778)
        c23 = next(c for c in pool if c.cfg.card_id == 23)
        c299 = next(c for c in pool if c.cfg.card_id == 299)
        sim.hand = [c778, c23, c299]
        sim.draw_pile = [c for c in pool if c.uid not in {c778.uid, c23.uid, c299.uid}]
        sim.turn = 8
        sim.turns_elapsed = 7
        sim.turns_remaining = 3
        sim.card_uses_remaining = 1
        sim.stamina = 32
        sim.genki = 18
        sim.buffs["goodImpressionTurns"] = 195
        sim.buffs["motivation"] = 51

        # Arm Drink #25 (same-turn active retrigger)
        sim.step("drink", 0)
        assert sim.has_armed_active_retrigger(same_turn_only=True)
        assert sim.card_uses_remaining == 1

        # 1) Env mask parity (Python vs RustBattleEnv) + ISMCTS root/prior parity (< 1e-9) -> narrows to #299!
        ir_dict, ir_reasons = compile_sim_to_ir_dict(sim, codec, encoder, prune_dominated_free_actions=True)
        assert ir_reasons == []
        rs_env = RustBattleEnvWrapper(ir_dict)
        snap, sr = serialize_sim_state_snapshot(sim, codec, ir_dict)
        assert sr == []
        _, rs_mask = rs_env._inner.load_state_snapshot(json.dumps(snap, separators=(",", ":")))
        py_mask, _ = codec.legal_mask_and_map(sim, prune_dominated=True)
        assert np.array_equal(np.asarray(rs_mask, dtype=bool), py_mask)
        assert bool(py_mask[aid_299]) and not bool(py_mask[aid_778])

        _, rs_info = _assert_root_and_priors_parity("w7_s190_armed25_299_first", sim, codec, encoder, net, mcts_cfg)
        assert rs_info["root_legal"] == [aid_299]

        py_ag = ISMCTSAgent(codec, encoder, net=net, cfg=mcts_cfg)
        rs_ag = RustISMCTSAgent(codec, encoder, net=net, cfg=mcts_cfg, backend="rust")
        py_act1, _ = py_ag.select_action(sim, random.Random(1))
        rs_act1, st1 = rs_ag.select_action(sim, random.Random(1))
        assert py_act1 == aid_299 and rs_act1 == aid_299 and st1["backend"] == "rust"

        # 2) LiveBattlePlanner ALSO selects #299 first in this exact armed #25 state!
        planner = LiveBattlePlanner(
            db=db,
            cfg=LiveBattlePlannerConfig(
                ppo_episodes=32,
                ppo_episodes_per_update=16,
                ppo_backend="rust",
                ismcts_backend="rust",
                ismcts_simulations=8,
                async_pretrain_after_shop=False,
                policy_cache_dir=None,
            ),
        )
        try:
            planner._battle_cfg = cfg
            planner._codec = codec
            planner._encoder = encoder
            planner._net = net
            planner._ismcts = RustISMCTSAgent(codec, encoder, net=net, cfg=mcts_cfg, backend="rust")
            planner._sim = sim.clone()
            planner._battle_initial_turns = cfg.total_turns
            planner._battle_key = ("hif_honsen", "logic", 163, 12)
            legal_acts = [
                LegalAction(choice_id=1, action_type="play_card", description="使用 びしっとキメ顔+", bbox=BoundingBox(xmin=100, ymin=900, xmax=220, ymax=1080), payload={"card_id": 778, "hand_index": 0}),
                LegalAction(choice_id=2, action_type="play_card", description="使用 眠気", bbox=BoundingBox(xmin=250, ymin=900, xmax=370, ymax=1080), payload={"card_id": 23, "hand_index": 1}),
                LegalAction(choice_id=3, action_type="play_card", description="使用 オトメゴコロ+", bbox=BoundingBox(xmin=400, ymin=900, xmax=520, ymax=1080), payload={"card_id": 299, "hand_index": 2}),
                LegalAction(choice_id=4, action_type="end_turn", description="结束回合", bbox=BoundingBox(xmin=850, ymin=900, xmax=980, ymax=980), payload={}),
            ]
            obs_live = ScreenObservation(
                scene_type="battle_turn",
                plan="logic",
                week=7,
                turn=8,
                turns_remaining=3,
                card_uses_remaining=1,
                stamina=sim.stamina,
                max_stamina=sim.max_stamina,
                genki=sim.genki,
                score=sim.score,
                buffs={"goodImpressionTurns": 195, "motivation": 51},
                cards=[
                    RecognizedCard(name="びしっとキメ顔+", card_id=778, bbox=BoundingBox(xmin=100, ymin=900, xmax=220, ymax=1080)),
                    RecognizedCard(name="眠気", card_id=23, bbox=BoundingBox(xmin=250, ymin=900, xmax=370, ymax=1080)),
                    RecognizedCard(name="オトメゴコロ+", card_id=299, bbox=BoundingBox(xmin=400, ymin=900, xmax=520, ymax=1080)),
                ],
                drinks=[],
                legal_actions=legal_acts,
            )
            tracker = GameStateTracker(plan="logic", scenario_id="hif_honsen", p_idol_id=163)
            tracker.stage_deck_card_ids = [c.card_id for c in cfg.deck]
            # Bypass _is_new_battle so planner uses our exact armed #25 sim state
            planner._is_new_battle = lambda _o, _t=None: False  # type: ignore[method-assign]
            cid_live, reason_live, _ = planner.decide_battle_action(obs_live, legal_acts, tracker)
            assert cid_live == 3, f"LiveBattlePlanner should play #299 first, got choice={cid_live} ({reason_live})"
        finally:
            planner.close()

        # 3) Step #299 -> card_uses_remaining stays 1, #25 stays armed -> next action is 2x #778!
        sim_after_299 = sim.clone()
        h299 = next(i for i, c in enumerate(sim_after_299.hand) if c.cfg.card_id == 299)
        sim_after_299.step("card", h299)
        assert sim_after_299.card_uses_remaining == 1
        assert sim_after_299.has_armed_active_retrigger(same_turn_only=True)

        _, rs_info2 = _assert_root_and_priors_parity("w7_s190_after_299_play_778", sim_after_299, codec, encoder, net, mcts_cfg)
        assert rs_info2["root_legal"] == [aid_778]
        py_act2, _ = py_ag.select_action(sim_after_299, random.Random(2))
        rs_act2, _ = rs_ag.select_action(sim_after_299, random.Random(2))
        assert py_act2 == aid_778 and rs_act2 == aid_778

        # 4) card_uses_remaining == 2 (no unused memory extra-use) -> keeps BOTH {#778, #299} with 0-diff parity
        sim_uses2 = sim.clone()
        sim_uses2.card_uses_remaining = 2
        _, rs_info_u2 = _assert_root_and_priors_parity("w7_s190_uses2_keeps_both", sim_uses2, codec, encoder, net, mcts_cfg)
        assert set(rs_info_u2["root_legal"]) == {aid_778, aid_299}

        # 5) Starvation guard: hand [#778 (cost-=5 -> 10 w/ doubleCost), #297 (stamina-=4 -> 8 w/ doubleCost)]
        #    With genki=0, stamina=10: both are individually affordable, but playing #297 leaves stamina=2 < 10
        #    so #778 would become unaffordable -> MUST NOT pick #297 ahead of #778!
        sim_starve = sim.clone()
        pool_st = list(sim_starve.hand) + list(sim_starve.draw_pile)
        c778_s = next(c for c in pool_st if c.cfg.card_id == 778)
        c297_s = next(c for c in pool_st if c.cfg.card_id == 297)
        c23_s = next(c for c in pool_st if c.cfg.card_id == 23)
        sim_starve.hand = [c778_s, c23_s, c297_s]
        sim_starve.draw_pile = [c for c in pool_st if c.uid not in {c778_s.uid, c23_s.uid, c297_s.uid}]
        sim_starve.genki = 0
        _, c297_amt = sim_starve._effective_cost(c297_s.cfg, owner=c297_s)
        _, c778_amt = sim_starve._effective_cost(c778_s.cfg, owner=c778_s)
        assert c297_amt > 0 and c778_amt > 0
        sim_starve.stamina = max(c297_amt, c778_amt)
        assert sim_starve.stamina < c297_amt + c778_amt
        assert sim_starve.can_play_card(c297_s) and sim_starve.can_play_card(c778_s)

        snap_st, sr_st = serialize_sim_state_snapshot(sim_starve, codec, ir_dict)
        assert sr_st == []
        _, rs_mask_st = rs_env._inner.load_state_snapshot(json.dumps(snap_st, separators=(",", ":")))
        py_mask_st, _ = codec.legal_mask_and_map(sim_starve, prune_dominated=True)
        assert np.array_equal(np.asarray(rs_mask_st, dtype=bool), py_mask_st)
        assert bool(py_mask_st[aid_778]) and not bool(py_mask_st[aid_297])

        _, rs_info_st = _assert_root_and_priors_parity("w7_s190_starvation_guard", sim_starve, codec, encoder, net, mcts_cfg)
        assert rs_info_st["root_legal"] == [aid_778]


def test_runner_battle_transition_settle_wait_up_to_7_tries(monkeypatch):
    """Verify live controller waits past load_try == 4 (up to 7 tries) when battle_turn has options=[] (skip_ready=False)."""
    from demo.maa_bridge import runner as runner_mod
    from demo.maa_bridge.base_controller import BaseController
    from demo.maa_bridge.runner import GakumasRunner

    sleep_calls: List[float] = []
    monkeypatch.setattr(runner_mod.time, "sleep", lambda s: sleep_calls.append(float(s)))

    class _LiveStubController(BaseController):
        is_live_controller = True

        def __init__(self) -> None:
            self.caps = 0
            self.clicks: List[Tuple[int, int]] = []

        def connect(self) -> bool:
            return True

        def disconnect(self) -> None:
            pass

        def is_connected(self) -> bool:
            return True

        def screencap(self) -> np.ndarray:
            self.caps += 1
            return np.zeros((1600, 720, 3), dtype=np.uint8)

        def click(self, x: int, y: int) -> None:
            self.clicks.append((x, y))

        def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
            pass

        def get_resolution(self) -> Tuple[int, int]:
            return (720, 1600)

    class _SettlingReco:
        def __init__(self) -> None:
            self.calls = 0

        def recognize(self, _frame: np.ndarray) -> ScreenObservation:
            self.calls += 1
            if self.calls <= 6:
                # Mid-draw animation frames: battle_turn with options=[] (skip_ready=False)
                return ScreenObservation(
                    scene_type="battle_turn",
                    plan="logic",
                    turn=4,
                    turns_remaining=3,
                    cards=[RecognizedCard(name="アピール+", card_id=35, bbox=BoundingBox(xmin=100, ymin=900, xmax=220, ymax=1080))],
                    options=[],
                )
            # 7th frame (load_try == 6 < 7): fully settled with skip_ready=True (options non-empty)
            return ScreenObservation(
                scene_type="battle_turn",
                plan="logic",
                turn=4,
                turns_remaining=3,
                cards=[
                    RecognizedCard(name="アピール+", card_id=35, bbox=BoundingBox(xmin=100, ymin=900, xmax=220, ymax=1080)),
                    RecognizedCard(name="オトメゴコロ+", card_id=299, bbox=BoundingBox(xmin=260, ymin=900, xmax=380, ymax=1080)),
                ],
                options=[{"choice_id": 0, "name": "スキップ", "bbox": {"xmin": 560, "ymin": 1480, "xmax": 680, "ymax": 1560}}],
            )

    class _StubAgent:
        def decide(self, prompt="", legal_actions=(), **_kw):
            from demo.schemas import DecisionResult

            return DecisionResult(choice_id=legal_actions[0].choice_id, reason="stub_pick", source="local_hybrid")

    with GakumasDB("gakumas_library.db") as db:
        ctrl = _LiveStubController()
        reco = _SettlingReco()
        r = GakumasRunner(
            mode="mumu_ipc",
            controller=ctrl,
            db=db,
            agent=_StubAgent(),
            tracker=GameStateTracker(plan="logic", scenario_id="hif_honsen", p_idol_id=163),
            plan="logic",
            scenario_id="hif_honsen",
            p_idol_id=163,
            auto_resume=False,
        )
        r.scene_routing_reco = reco
        res = r.run_once()
        # Must wait past old 4-try cap: 6 unsettled captures (load_try=0..5) + 7th settled capture (load_try=6)
        assert reco.calls == 7, f"Expected 7 captures (6 settle waits + 1 settled), got {reco.calls}"
        assert sleep_calls.count(1.1) == 6, f"Expected 6x 1.1s settle sleeps, got {sleep_calls}"
        assert res.observation is not None and len(res.observation.cards) == 2

    assert not Path("demo/state").exists()

