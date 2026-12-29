//! Online Single-Observer Determinized Information-Set MCTS (SO-ISMCTS) in Rust.
//!
//! Designed for 1:1 behavioral parity with `demo/sim/ismcts.py` and `demo/sim/plan_rules.py`
//! across both **Sense** and **Logic** plans, with zero-allocation tree traversal & rollouts.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use crate::env::{encode_sim_obs, legal_mask_and_map_for_sim};
use crate::ir::{CardType, CompiledIR, ISMCTSConfigIR, Plan, Rarity};
use crate::math::FastRng;
use crate::ppo::{InferenceScratch, PolicyValueNet};
use crate::sim::{BattleSim, SimAction, MAX_HAND_SIZE, TURN_DRAW};

/// Running value range normalizer for PUCT Q-values within one search tree.
#[derive(Clone, Copy, Debug)]
pub struct MinMaxStats {
    pub minimum: f64,
    pub maximum: f64,
}

impl Default for MinMaxStats {
    fn default() -> Self {
        Self::new()
    }
}

impl MinMaxStats {
    #[inline]
    pub fn new() -> Self {
        Self {
            minimum: f64::INFINITY,
            maximum: f64::NEG_INFINITY,
        }
    }

    #[inline]
    pub fn update(&mut self, value: f64) {
        if value < self.minimum {
            self.minimum = value;
        }
        if value > self.maximum {
            self.maximum = value;
        }
    }

    #[inline]
    pub fn normalize(&self, value: f64) -> f64 {
        if self.maximum > self.minimum {
            (value - self.minimum) / (self.maximum - self.minimum)
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug)]
struct EdgeStats {
    action: usize,
    visits: u32,
    value_sum: f64,
    avail: u32,
    prior_sum: f64,
    prior_cnt: u32,
    child: Option<usize>,
}

#[derive(Clone, Debug, Default)]
struct ISMCTSNode {
    edges: Vec<EdgeStats>,
}

impl ISMCTSNode {
    #[inline]
    fn find_edge(&self, action: usize) -> Option<&EdgeStats> {
        self.edges.iter().find(|e| e.action == action)
    }

    #[inline]
    fn edge_or_insert_mut(&mut self, action: usize) -> &mut EdgeStats {
        if let Some(pos) = self.edges.iter().position(|e| e.action == action) {
            &mut self.edges[pos]
        } else {
            self.edges.push(EdgeStats {
                action,
                visits: 0,
                value_sum: 0.0,
                avail: 0,
                prior_sum: 0.0,
                prior_cnt: 0,
                child: None,
            });
            self.edges.last_mut().unwrap()
        }
    }
}

/// Diagnostic inspection result matching `inspect_root_and_priors` contract.
#[derive(Clone, Debug)]
pub struct RootInspection {
    pub root_legal: Vec<usize>,
    pub fast_path: Option<String>,
    pub fast_path_action: Option<usize>,
    pub priors: Vec<f64>,
    pub value: f64,
    pub root_action_bonus: HashMap<usize, f64>,
}

/// Search summary returned by `select_action`.
#[derive(Clone, Debug)]
pub struct SearchStats {
    pub best_q_score: f64,
    pub visits: usize,
    pub top_actions: Vec<(String, usize, f64)>,
    pub elapsed_ms: f64,
    pub fast_path: Option<String>,
    pub skipped_search: bool,
}

struct PreparedRoot {
    root_mask: Vec<bool>,
    root_map: Vec<Option<SimAction>>,
    root_legal: Vec<usize>,
    fast_path: Option<&'static str>,
    fast_path_action: Option<usize>,
}

struct SearchScratch {
    obs: Vec<f64>,
    mask: Vec<bool>,
    action_map: Vec<Option<SimAction>>,
    legal: Vec<usize>,
    priors: Vec<f64>,
    unexpanded: Vec<usize>,
    path: Vec<(usize, usize)>,
    sample_probs: Vec<f64>,
    net_scratch: Option<InferenceScratch>,
}

impl SearchScratch {
    fn new(obs_dim: usize, num_actions: usize, hidden_dim: Option<usize>) -> Self {
        Self {
            obs: vec![0.0; obs_dim],
            mask: vec![false; num_actions],
            action_map: vec![None; num_actions],
            legal: Vec::with_capacity(num_actions),
            priors: vec![0.0; num_actions],
            unexpanded: Vec::with_capacity(num_actions),
            path: Vec::with_capacity(64),
            sample_probs: Vec::with_capacity(num_actions),
            net_scratch: hidden_dim.map(|h| InferenceScratch::new(h, num_actions)),
        }
    }
}

/// Pure-Rust SO-ISMCTS searcher holding `CompiledIR` and optional `PolicyValueNet`.
pub struct ISMCTSSearcherCore {
    pub ir: Arc<CompiledIR>,
    pub net: Option<PolicyValueNet>,
    pub action_names: Vec<String>,
}

impl ISMCTSSearcherCore {
    pub fn new(ir: Arc<CompiledIR>, net: Option<PolicyValueNet>) -> Self {
        let num_actions = ir.codec.num_actions;
        let mut action_names: Vec<String> = (0..num_actions)
            .map(|aid| format!("ACTION_{aid}"))
            .collect();
        for slot in &ir.codec.card_slots {
            if slot.action_id < num_actions {
                action_names[slot.action_id] = slot.label.clone();
            }
        }
        for slot in &ir.codec.drink_slots {
            if slot.action_id < num_actions {
                action_names[slot.action_id] = slot.label.clone();
            }
        }
        if ir.codec.end_turn_action_id < num_actions {
            action_names[ir.codec.end_turn_action_id] = "END_TURN".to_string();
        }
        Self {
            ir,
            net,
            action_names,
        }
    }

    pub fn set_net(&mut self, net: Option<PolicyValueNet>) {
        self.net = net;
    }

    #[inline]
    pub fn action_name(&self, aid: usize) -> &str {
        self.action_names
            .get(aid)
            .map(String::as_str)
            .unwrap_or("UNKNOWN")
    }

    fn rebuild_mask(num_actions: usize, legal: &[usize], mask: &mut [bool]) {
        debug_assert_eq!(mask.len(), num_actions);
        mask.fill(false);
        for &a in legal {
            if a < num_actions {
                mask[a] = true;
            }
        }
    }

    /// 1:1 port of `SenseBattleRules` & `LogicBattleRules::narrow_armed_or_combo_root_legal`.
    fn narrow_armed_or_combo_root_legal(
        sim: &mut BattleSim,
        root_legal: &[usize],
        root_map: &[Option<SimAction>],
        fin_window: i32,
        end_turn_action_id: usize,
    ) -> (Option<Vec<usize>>, bool) {
        match sim.ir.battle.plan {
            Plan::Sense => {
                if sim.double_card_effect_cards <= 0 {
                    return (None, false);
                }
                let fin_root: HashSet<usize> = root_legal
                    .iter()
                    .copied()
                    .filter(|&a| {
                        matches!(root_map[a], Some(SimAction::Card(h_idx)) if sim
                            .card_def_by_uid(sim.hand[h_idx])
                            .tags
                            .is_late_scaling_finisher)
                    })
                    .collect();
                if !fin_root.is_empty() {
                    let pruned: Vec<usize> = root_legal
                        .iter()
                        .copied()
                        .filter(|&a| {
                            fin_root.contains(&a) || matches!(root_map[a], Some(SimAction::Drink(_)))
                        })
                        .collect();
                    if !pruned.is_empty() {
                        return (Some(pruned), true);
                    }
                }
                if sim.hand.len() < MAX_HAND_SIZE
                    && sim
                        .draw_pile
                        .iter()
                        .chain(sim.discard_pile.iter())
                        .any(|&u| sim.card_def_by_uid(u).base_id == 813)
                {
                    let tutor_root: HashSet<usize> = root_legal
                        .iter()
                        .copied()
                        .filter(|&a| {
                            matches!(root_map[a], Some(SimAction::Drink(d_idx)) if sim
                                .drink_def(sim.available_drinks[d_idx])
                                .tags
                                .is_tutor)
                        })
                        .collect();
                    if !tutor_root.is_empty() {
                        let pruned: Vec<usize> = root_legal
                            .iter()
                            .copied()
                            .filter(|&a| {
                                tutor_root.contains(&a)
                                    || matches!(root_map[a], Some(SimAction::Drink(d_idx)) if sim
                                        .drink_def(sim.available_drinks[d_idx])
                                        .tags
                                        .is_score_buff)
                            })
                            .collect();
                        return (Some(pruned), true);
                    }
                }
                let eff_rem = sim.effective_turns_remaining();
                if eff_rem > 1
                    && eff_rem <= fin_window.max(2)
                    && sim.draw_pile.len() <= 3
                    && sim
                        .draw_pile
                        .iter()
                        .any(|&u| sim.card_def_by_uid(u).base_id == 813)
                    && root_legal.contains(&end_turn_action_id)
                {
                    let pruned: Vec<usize> = root_legal
                        .iter()
                        .copied()
                        .filter(|&a| {
                            a == end_turn_action_id
                                || matches!(root_map[a], Some(SimAction::Drink(_)))
                        })
                        .collect();
                    if !pruned.is_empty() {
                        return (Some(pruned), true);
                    }
                }
                (None, false)
            }
            Plan::Logic => {
                if sim.has_armed_active_retrigger(true) {
                    let mut active_root: HashSet<usize> = root_legal
                        .iter()
                        .copied()
                        .filter(|&a| {
                            if let Some(SimAction::Card(h_idx)) = root_map[a] {
                                let c = sim.card_def_by_uid(sim.hand[h_idx]);
                                c.card_type == CardType::Active
                                    && c.rarity != Rarity::L
                                    && !c.tags.is_resource_zeroing_finisher
                            } else {
                                false
                            }
                        })
                        .collect();
                    if !active_root.is_empty() {
                        // _in_window_active_retrigger_targets
                        let rem = sim.effective_turns_remaining();
                        let sn_min = sim.ir.battle.senobi_play_min_turns_remaining;
                        let km_max = sim.ir.battle.kimegao_play_max_turns_remaining;
                        if rem < sn_min {
                            let non_dead: HashSet<usize> = active_root
                                .iter()
                                .copied()
                                .filter(|&a| match root_map[a] {
                                    Some(SimAction::Card(h_idx)) => !sim
                                        .card_def_by_uid(sim.hand[h_idx])
                                        .tags
                                        .is_senobi_delayed_burst,
                                    _ => false,
                                })
                                .collect();
                            if !non_dead.is_empty() {
                                active_root = non_dead;
                            }
                        }
                        let senobi_live = rem >= sn_min && !sim.should_hold_senobi_now();
                        let burst_hits: HashSet<usize> = active_root
                            .iter()
                            .copied()
                            .filter(|&a| match root_map[a] {
                                Some(SimAction::Card(h_idx)) => {
                                    let c = sim.card_def_by_uid(sim.hand[h_idx]);
                                    (rem <= km_max && c.tags.is_kimegao_burst)
                                        || (senobi_live && c.tags.is_senobi_delayed_burst)
                                }
                                _ => false,
                            })
                            .collect();
                        if !burst_hits.is_empty() {
                            active_root = burst_hits;
                        }
                        let active_target_uids: Vec<i64> = root_legal
                            .iter()
                            .copied()
                            .filter(|a| active_root.contains(a))
                            .filter_map(|a| match root_map[a] {
                                Some(SimAction::Card(h_idx)) => Some(sim.hand[h_idx]),
                                _ => None,
                            })
                            .collect();
                        let safe_mental: HashSet<usize> = root_legal
                            .iter()
                            .copied()
                            .filter(|&a| match root_map[a] {
                                Some(SimAction::Card(h_idx)) => sim
                                    .can_play_free_mental_before_armed_active(
                                        sim.hand[h_idx],
                                        &active_target_uids,
                                    ),
                                _ => false,
                            })
                            .collect();
                        let chosen_cards: HashSet<usize> = if !safe_mental.is_empty() {
                            let force_mental = sim.card_uses_remaining == 1
                                || safe_mental.iter().any(|&a| match root_map[a] {
                                    Some(SimAction::Card(h_idx)) => {
                                        sim.has_unused_memory_extra_use(sim.hand[h_idx])
                                    }
                                    _ => false,
                                });
                            if force_mental {
                                safe_mental
                            } else {
                                active_root.union(&safe_mental).copied().collect()
                            }
                        } else {
                            active_root
                        };
                        let pruned: Vec<usize> = root_legal
                            .iter()
                            .copied()
                            .filter(|&a| {
                                chosen_cards.contains(&a)
                                    || matches!(root_map[a], Some(SimAction::Drink(d_idx)) if !sim
                                        .drink_def(sim.available_drinks[d_idx])
                                        .tags
                                        .is_active_retrigger)
                            })
                            .collect();
                        if !pruned.is_empty() {
                            return (Some(pruned), true);
                        }
                    }
                }

                let eff_rem = sim.effective_turns_remaining();
                let max_win = sim
                    .ir
                    .battle
                    .kimegao_play_max_turns_remaining
                    .max(sim.ir.battle.senobi_play_max_turns_remaining);
                if (eff_rem <= max_win || !sim.should_hold_senobi_now())
                    && sim.double_card_effect_cards == 0
                    && !sim.has_armed_active_retrigger(true)
                {
                    let mut d25_combo_root: HashSet<usize> = HashSet::new();
                    let mut km_ready = false;
                    let mut sn_ready = false;
                    for &a in root_legal {
                        if let Some(SimAction::Drink(d_idx)) = root_map[a] {
                            let ddid = sim.available_drinks[d_idx];
                            let km = sim.can_drink25_combo_kimegao_now(ddid);
                            let sn = sim.can_drink25_combo_senobi_now(ddid);
                            if km || sn {
                                d25_combo_root.insert(a);
                                km_ready |= km;
                                sn_ready |= sn;
                            }
                        }
                    }
                    if !d25_combo_root.is_empty() {
                        let mut updated: Vec<usize> = root_legal.to_vec();
                        let naked_burst: HashSet<usize> = updated
                            .iter()
                            .copied()
                            .filter(|&a| match root_map[a] {
                                Some(SimAction::Card(h_idx)) => {
                                    let c = sim.card_def_by_uid(sim.hand[h_idx]);
                                    (km_ready && c.tags.is_kimegao_burst)
                                        || (sn_ready && c.tags.is_senobi_delayed_burst)
                                }
                                _ => false,
                            })
                            .collect();
                        if !naked_burst.is_empty() && naked_burst.len() < updated.len() {
                            updated.retain(|a| !naked_burst.contains(a));
                        }
                        let force_combo =
                            km_ready || (sn_ready && sim.should_force_drink25_senobi_combo_now());
                        if eff_rem >= 2 && force_combo {
                            let combo_pool: Vec<usize> = updated
                                .iter()
                                .copied()
                                .filter(|&a| {
                                    d25_combo_root.contains(&a)
                                        || matches!(root_map[a], Some(SimAction::Card(h_idx)) if sim
                                            .is_safe_dominating_free_card(sim.hand[h_idx], None))
                                        || matches!(root_map[a], Some(SimAction::Drink(d_idx)) if !sim
                                            .drink_def(sim.available_drinks[d_idx])
                                            .tags
                                            .is_active_retrigger)
                                })
                                .collect();
                            if !combo_pool.is_empty() {
                                return (Some(combo_pool), true);
                            }
                        }
                        if updated.len() != root_legal.len() {
                            return (Some(updated), false);
                        }
                    }
                }
                (None, false)
            }
            _ => (None, false),
        }
    }

    /// 1:1 port of root legal computation & pruning pipeline (`demo/sim/ismcts.py` lines 274-441).
    fn prepare_root(
        &self,
        sim: &mut BattleSim,
        cfg: &ISMCTSConfigIR,
        allowed_root_actions: Option<&[usize]>,
    ) -> PreparedRoot {
        let num_actions = self.ir.codec.num_actions;
        let end_turn_action_id = self.ir.codec.end_turn_action_id;
        let fin_window = self.ir.battle.finisher_play_max_turns_remaining;
        let plan = sim.ir.battle.plan;

        let mut root_mask = vec![false; num_actions];
        let mut root_map = vec![None; num_actions];
        legal_mask_and_map_for_sim(sim, false, &mut root_mask, &mut root_map);

        let mut root_legal: Vec<usize> = (0..num_actions).filter(|&a| root_mask[a]).collect();

        if let Some(allowed) = allowed_root_actions {
            if !allowed.is_empty() {
                let allowed_set: HashSet<usize> = allowed.iter().copied().collect();
                let filtered: Vec<usize> = root_legal
                    .iter()
                    .copied()
                    .filter(|a| allowed_set.contains(a))
                    .collect();
                if !filtered.is_empty() {
                    root_legal = filtered;
                    Self::rebuild_mask(num_actions, &root_legal, &mut root_mask);
                }
            }
        }

        if cfg.prune_dominated_free_actions && root_legal.len() > 1 {
            // 1. Early passive drink fast-path (#20/#23/#24)
            let eff_rem = sim.effective_turns_remaining();
            let mut min_early_drink: Option<usize> = None;
            for &a in &root_legal {
                if let Some(SimAction::Drink(d_idx)) = root_map[a] {
                    let ddef = sim.drink_def(sim.available_drinks[d_idx]);
                    if ddef.tags.is_early_auto_play && eff_rem >= ddef.tags.early_auto_play_min_rem
                    {
                        min_early_drink = Some(match min_early_drink {
                            None => a,
                            Some(cur) => cur.min(a),
                        });
                    }
                }
            }
            if let Some(only_a) = min_early_drink {
                root_legal = vec![only_a];
                Self::rebuild_mask(num_actions, &root_legal, &mut root_mask);
                return PreparedRoot {
                    root_mask,
                    root_map,
                    root_legal,
                    fast_path: Some("early_passive_drink"),
                    fast_path_action: Some(only_a),
                };
            }

            // 2. Active retrigger drink validity & drink deferral
            let has_813_d = plan == Plan::Sense
                && fin_window > 0
                && sim.double_card_effect_cards == 0
                && sim.has_unexhausted_card_family(813);
            let mut drink_filtered: Vec<usize> = Vec::with_capacity(root_legal.len());
            for &a in &root_legal {
                let drop_drink = if let Some(SimAction::Drink(d_idx)) = root_map[a] {
                    let ddid = sim.available_drinks[d_idx];
                    !sim.can_use_active_retrigger_drink_now(ddid)
                        || sim.should_defer_drink_now(ddid, fin_window, Some(has_813_d))
                } else {
                    false
                };
                if !drop_drink {
                    drink_filtered.push(a);
                }
            }
            if !drink_filtered.is_empty() && drink_filtered.len() != root_legal.len() {
                root_legal = drink_filtered;
                Self::rebuild_mask(num_actions, &root_legal, &mut root_mask);
            }

            // 3. Hold for finisher / burst window
            let has_813 = plan == Plan::Sense && sim.has_unexhausted_card_family(813);
            let has_zeroing = sim.has_unexhausted_zeroing_finisher();
            let has_kimegao = sim.has_unexhausted_kimegao_card();
            let has_senobi = sim.has_unexhausted_senobi_card();
            let mut hold_filtered: Vec<usize> = Vec::with_capacity(root_legal.len());
            for &a in &root_legal {
                let hold = match root_map[a] {
                    Some(SimAction::Card(h_idx)) => {
                        let cdid = sim.instances[(sim.hand[h_idx] - 1) as usize].def_id;
                        sim.should_hold_action(
                            Some(cdid),
                            None,
                            fin_window,
                            Some(has_813),
                            Some(has_zeroing),
                            Some(has_kimegao),
                            Some(has_senobi),
                        )
                    }
                    Some(SimAction::Drink(d_idx)) => {
                        let ddid = sim.available_drinks[d_idx];
                        sim.should_hold_action(
                            None,
                            Some(ddid),
                            fin_window,
                            Some(has_813),
                            Some(has_zeroing),
                            Some(has_kimegao),
                            Some(has_senobi),
                        )
                    }
                    _ => false,
                };
                if !hold {
                    hold_filtered.push(a);
                }
            }
            if !hold_filtered.is_empty() && hold_filtered.len() != root_legal.len() {
                root_legal = hold_filtered;
                Self::rebuild_mask(num_actions, &root_legal, &mut root_mask);
            }

            // 4. Forbid wasting armed 2x on zeroing finisher / dead senobi
            if sim.double_card_effect_cards > 0 || sim.has_armed_active_retrigger(true) {
                let other_2x_targets = root_legal.iter().any(|&a| {
                    if let Some(SimAction::Card(h_idx)) = root_map[a] {
                        let c = sim.card_def_by_uid(sim.hand[h_idx]);
                        !c.tags.is_trouble
                            && !c.tags.is_resource_zeroing_finisher
                            && c.rarity != Rarity::L
                            && (sim.double_card_effect_cards > 0 || c.card_type == CardType::Active)
                    } else {
                        false
                    }
                });
                let no_2x_zero_filtered: Vec<usize> = root_legal
                    .iter()
                    .copied()
                    .filter(|&a| {
                        if let Some(SimAction::Card(h_idx)) = root_map[a] {
                            let c = sim.card_def_by_uid(sim.hand[h_idx]);
                            !sim.should_forbid_double_on_card(c, other_2x_targets)
                        } else {
                            true
                        }
                    })
                    .collect();
                if !no_2x_zero_filtered.is_empty() && no_2x_zero_filtered.len() != root_legal.len()
                {
                    root_legal = no_2x_zero_filtered;
                    Self::rebuild_mask(num_actions, &root_legal, &mut root_mask);
                }
            }

            // 5. Plan-specific armed / combo narrowing
            let (narrowed_root, handled_armed_active) = Self::narrow_armed_or_combo_root_legal(
                sim,
                &root_legal,
                &root_map,
                fin_window,
                end_turn_action_id,
            );
            if let Some(narrowed) = narrowed_root {
                root_legal = narrowed;
                Self::rebuild_mask(num_actions, &root_legal, &mut root_mask);
            }

            // 6. Defer deck/discard trouble-exilers behind paired free trouble-generators,
            //    then apply safe dominating free card pruning (card_uses_remaining==1 and >1)
            if !handled_armed_active && root_legal.len() > 1 {
                let mut legal_h = vec![false; sim.hand.len()];
                for &a in &root_legal {
                    if let Some(SimAction::Card(h_idx)) = root_map[a] {
                        if h_idx < legal_h.len() {
                            legal_h[h_idx] = true;
                        }
                    }
                }
                let non_deferred: Vec<usize> = root_legal
                    .iter()
                    .copied()
                    .filter(|&a| match root_map[a] {
                        Some(SimAction::Card(h_idx)) if h_idx < sim.hand.len() => !sim
                            .should_defer_exiler_for_free_trouble_generator(
                                sim.hand[h_idx],
                                Some(&legal_h),
                            ),
                        _ => true,
                    })
                    .collect();
                if !non_deferred.is_empty() && non_deferred.len() != root_legal.len() {
                    root_legal = non_deferred;
                    Self::rebuild_mask(num_actions, &root_legal, &mut root_mask);
                }

                if root_legal.len() > 1 {
                    let mut dom_aids: HashSet<usize> = HashSet::new();
                    if sim.card_uses_remaining == 1 {
                        for &a in &root_legal {
                            if let Some(SimAction::Card(h_idx)) = root_map[a] {
                                if sim.is_safe_dominating_free_card(sim.hand[h_idx], None) {
                                    dom_aids.insert(a);
                                }
                            }
                        }
                    } else {
                        for &a in &root_legal {
                            if let Some(SimAction::Card(h_idx)) = root_map[a] {
                                let uid = sim.hand[h_idx];
                                if (sim.has_unused_memory_extra_use(uid)
                                    || sim.is_free_trouble_gen_paired_with_free_exiler(uid, None)
                                    || (!sim.should_preserve_active_troubles()
                                        && sim.can_exile_deck_or_discard_trouble_on_play(uid, None)))
                                    && sim.is_safe_dominating_free_card(uid, None)
                                {
                                    dom_aids.insert(a);
                                }
                            }
                        }
                        if !dom_aids.is_empty() {
                            for &a in &root_legal {
                                if let Some(SimAction::Card(h_idx)) = root_map[a] {
                                    if sim.is_safe_dominating_free_card(sim.hand[h_idx], None) {
                                        dom_aids.insert(a);
                                    }
                                }
                            }
                        }
                    }
                    if !dom_aids.is_empty() {
                        let pruned_legal: Vec<usize> = root_legal
                            .iter()
                            .copied()
                            .filter(|&a| {
                                dom_aids.contains(&a)
                                    || matches!(root_map[a], Some(SimAction::Drink(_)))
                            })
                            .collect();
                        if !pruned_legal.is_empty() {
                            root_legal = pruned_legal;
                            Self::rebuild_mask(num_actions, &root_legal, &mut root_mask);
                        }
                    }
                }
            }

            // 7. Blank END_TURN pruning
            if root_legal.len() > 1 && root_legal.contains(&end_turn_action_id) {
                let mut has_non_trouble_card = false;
                let mut has_trouble_card = false;
                for &a in &root_legal {
                    if let Some(SimAction::Card(h_idx)) = root_map[a] {
                        if sim.card_def_by_uid(sim.hand[h_idx]).tags.is_trouble {
                            has_trouble_card = true;
                        } else {
                            has_non_trouble_card = true;
                        }
                    }
                }
                if sim.should_prune_blank_end_turn(has_non_trouble_card, has_trouble_card) {
                    root_legal.retain(|&a| a != end_turn_action_id);
                    Self::rebuild_mask(num_actions, &root_legal, &mut root_mask);
                }
            }
        }

        PreparedRoot {
            root_mask,
            root_map,
            root_legal,
            fast_path: None,
            fast_path_action: None,
        }
    }

    fn compute_root_action_bonus(
        sim: &BattleSim,
        root_legal: &[usize],
        root_map: &[Option<SimAction>],
        cfg: &ISMCTSConfigIR,
        num_actions: usize,
    ) -> Vec<f64> {
        let mut bonus = vec![0.0; num_actions];
        if cfg.early_trouble_exile_q_bonus > 0.0
            && sim.turn <= cfg.early_trouble_exile_max_turn
            && sim.double_card_effect_cards == 0
            && !sim.has_armed_active_retrigger(true)
            && !sim.has_armed_mental_retrigger(true)
            && !sim.should_preserve_active_troubles()
            && sim.has_trouble_in_deck_or_discard()
        {
            let root_extra_use_aids: HashSet<usize> = root_legal
                .iter()
                .copied()
                .filter(|&a| {
                    matches!(root_map[a], Some(SimAction::Card(h_idx)) if h_idx < sim.hand.len() && sim.is_free_action_card(sim.hand[h_idx]))
                })
                .collect();
            for &a in root_legal {
                if let Some(SimAction::Card(h_idx)) = root_map[a] {
                    if h_idx < sim.hand.len() {
                        let uid = sim.hand[h_idx];
                        if (root_extra_use_aids.is_empty() || root_extra_use_aids.contains(&a))
                            && sim.can_exile_deck_or_discard_trouble_on_play(uid, Some(true))
                        {
                            bonus[a] = cfg.early_trouble_exile_q_bonus;
                        }
                    }
                }
            }
        }
        bonus
    }

    /// 1:1 port of `LogicBattleRules::apply_ismcts_priors`.
    fn apply_plan_ismcts_priors(
        sim: &mut BattleSim,
        legal_actions: &[usize],
        action_map: &[Option<SimAction>],
        priors: &mut [f64],
        cfg: &ISMCTSConfigIR,
    ) -> bool {
        if sim.ir.battle.plan != Plan::Logic {
            return false;
        }
        let eff_rem = sim.effective_turns_remaining();
        let armed_same_turn = sim.has_armed_active_retrigger(true);
        let km_max = sim.ir.battle.kimegao_play_max_turns_remaining;
        let sn_min = sim.ir.battle.senobi_play_min_turns_remaining;
        let should_hold_sn = sim.should_hold_senobi_now();

        let armed_kimegao_window = armed_same_turn && eff_rem <= km_max;
        let armed_senobi_window = armed_same_turn && eff_rem >= sn_min && !should_hold_sn;
        let senobi_live_window = eff_rem >= sn_min && !should_hold_sn;
        let senobi_dead_window = eff_rem < sn_min;

        let has_non_senobi_card = legal_actions.iter().any(|&a| {
            if let Some(SimAction::Card(h_idx)) = action_map[a] {
                if h_idx < sim.hand.len() {
                    let c = sim.card_def_by_uid(sim.hand[h_idx]);
                    return !c.tags.is_trouble && !c.tags.is_senobi_delayed_burst;
                }
            }
            false
        });
        let km_floor = cfg.kimegao_combo_prior_floor;
        let active_cycle_cards = sim.hand.len() + sim.draw_pile.len() + sim.discard_pile.len();
        let want_penultimate_draw_probe =
            eff_rem == 2 && sim.has_unexhausted_zeroing_finisher() && active_cycle_cards > TURN_DRAW;

        let mut modified = false;
        for &a in legal_actions {
            match action_map[a] {
                Some(SimAction::Card(h_idx)) if h_idx < sim.hand.len() => {
                    let uid = sim.hand[h_idx];
                    let c = sim.card_def_by_uid(uid);
                    let is_senobi = c.tags.is_senobi_delayed_burst;
                    let is_burst_armed = (armed_kimegao_window && c.tags.is_kimegao_burst)
                        || (armed_senobi_window && is_senobi);
                    if is_burst_armed && priors[a] < km_floor {
                        priors[a] = priors[a].max(km_floor);
                        modified = true;
                    } else if is_senobi && senobi_live_window {
                        let sn_floor = if eff_rem == sn_min { 0.44 } else { 0.34 };
                        if priors[a] < sn_floor {
                            priors[a] = sn_floor;
                            modified = true;
                        }
                    } else if is_senobi && senobi_dead_window && has_non_senobi_card {
                        if priors[a] > 0.05 {
                            priors[a] = 0.05;
                            modified = true;
                        }
                    }
                    if (c.is_daydream_genki_tick || c.base_id == 516)
                        && eff_rem >= 2
                        && sim.genki >= 200
                        && priors[a] < 0.32
                    {
                        priors[a] = 0.32;
                        modified = true;
                    }
                    if want_penultimate_draw_probe
                        && c.has_next_turn_draw_trigger
                        && priors[a] < 0.38
                    {
                        priors[a] = 0.38;
                        modified = true;
                    }
                }
                Some(SimAction::Drink(d_idx)) if d_idx < sim.available_drinks.len() => {
                    let ddid = sim.available_drinks[d_idx];
                    if (sim.can_drink25_combo_kimegao_now(ddid)
                        || sim.can_drink25_combo_senobi_now(ddid))
                        && priors[a] < km_floor
                    {
                        priors[a] = priors[a].max(km_floor);
                        modified = true;
                    }
                }
                _ => {}
            }
        }
        modified
    }

    /// 1:1 port of `ISMCTSAgent._priors_and_value`.
    fn priors_and_value(
        &self,
        obs: &[f64],
        mask: &[bool],
        legal_actions: &[usize],
        sim: &mut BattleSim,
        action_map: &[Option<SimAction>],
        cfg: &ISMCTSConfigIR,
        priors_out: &mut [f64],
        net_scratch: &mut Option<InferenceScratch>,
    ) -> f64 {
        let val = if let Some(net) = &self.net {
            let sc = net_scratch
                .as_mut()
                .expect("InferenceScratch initialized when net is present");
            let v = net.predict_single(obs, mask, sc);
            priors_out.copy_from_slice(&sc.probs);
            v
        } else {
            priors_out.fill(0.0);
            if !legal_actions.is_empty() {
                let u = 1.0 / (legal_actions.len() as f64);
                for &a in legal_actions {
                    priors_out[a] = u;
                }
            }
            0.0
        };

        if !legal_actions.is_empty() {
            let armed_2x = sim.double_card_effect_cards > 0
                || sim.has_armed_active_retrigger(true)
                || sim.has_armed_mental_retrigger(true);
            let preserve_troubles = sim.should_preserve_active_troubles();
            let has_troubles =
                !preserve_troubles && sim.has_active_troubles() && sim.effective_turns_remaining() >= 3;
            let early_exile_window = !armed_2x
                && !preserve_troubles
                && sim.turn <= cfg.early_trouble_exile_max_turn
                && sim.has_trouble_in_deck_or_discard();

            let mut legal_h = vec![false; sim.hand.len()];
            for &a in legal_actions {
                if let Some(SimAction::Card(h_idx)) = action_map[a] {
                    if h_idx < legal_h.len() {
                        legal_h[h_idx] = true;
                    }
                }
            }
            let mut extra_use_aids: Vec<usize> = Vec::new();
            let mut early_exile_aids: Vec<usize> = Vec::new();
            let mut late_mem_exile_aids: Vec<usize> = Vec::new();
            let mut deferred_exile_aids: Vec<usize> = Vec::new();
            let mut paired_gen_aids: Vec<usize> = Vec::new();
            let mut modified = false;

            for &a in legal_actions {
                if let Some(SimAction::Card(h_idx)) = action_map[a] {
                    if h_idx < sim.hand.len() {
                        let uid = sim.hand[h_idx];
                        let is_deferred_exiler = sim
                            .should_defer_exiler_for_free_trouble_generator(uid, Some(&legal_h));
                        if is_deferred_exiler {
                            deferred_exile_aids.push(a);
                        } else if sim.is_free_action_card(uid) {
                            extra_use_aids.push(a);
                        }
                        if !is_deferred_exiler
                            && !sim.has_trouble_in_deck_or_discard()
                            && !preserve_troubles
                            && sim.card_def_by_uid(uid).tags.generates_trouble
                            && sim.is_free_action_card(uid)
                        {
                            let mut has_exiler = false;
                            for (e_idx, &is_leg) in legal_h.iter().enumerate() {
                                if is_leg
                                    && e_idx != h_idx
                                    && sim.can_pair_free_trouble_gen_with_exiler(
                                        uid,
                                        sim.hand[e_idx],
                                        false,
                                    )
                                {
                                    has_exiler = true;
                                    break;
                                }
                            }
                            if has_exiler {
                                paired_gen_aids.push(a);
                            }
                        }
                        if sim.is_safe_dominating_free_card(uid, None)
                            && priors_out[a] < cfg.free_action_prior_floor
                        {
                            priors_out[a] = cfg.free_action_prior_floor;
                            modified = true;
                        }
                        if early_exile_window
                            && sim.can_exile_deck_or_discard_trouble_on_play(uid, Some(true))
                        {
                            early_exile_aids.push(a);
                        } else if !is_deferred_exiler
                            && has_troubles
                            && sim.has_unused_memory_exile(uid)
                        {
                            late_mem_exile_aids.push(a);
                        }
                    }
                }
            }

            if !paired_gen_aids.is_empty()
                && !armed_2x
                && !preserve_troubles
                && sim.effective_turns_remaining() >= 3
            {
                for &a in &paired_gen_aids {
                    if priors_out[a] < cfg.early_trouble_exile_prior_floor {
                        priors_out[a] = cfg.early_trouble_exile_prior_floor;
                        modified = true;
                    }
                }
            }

            if !deferred_exile_aids.is_empty() && !paired_gen_aids.is_empty() {
                let min_gen_p = paired_gen_aids
                    .iter()
                    .map(|&g| priors_out[g])
                    .fold(f64::INFINITY, f64::min);
                let defer_cap = (min_gen_p * 0.25).max(1e-4);
                for &a in &deferred_exile_aids {
                    if priors_out[a] > defer_cap {
                        priors_out[a] = defer_cap;
                        modified = true;
                    }
                }
            }

            for &a in &early_exile_aids {
                if !extra_use_aids.contains(&a) {
                    continue;
                }
                let cur_p = priors_out[a];
                let target_p = (cur_p * cfg.early_trouble_exile_prior_mult)
                    .max(cfg.free_action_prior_floor);
                if target_p > cur_p {
                    priors_out[a] = target_p;
                    modified = true;
                }
            }

            let non_extra_cap: Option<f64> = if !extra_use_aids.is_empty() {
                let min_extra_p = extra_use_aids
                    .iter()
                    .map(|&e| priors_out[e])
                    .fold(f64::INFINITY, f64::min);
                Some((min_extra_p - 1e-4).min(min_extra_p * 0.90).max(0.0))
            } else {
                None
            };

            for &a in &early_exile_aids {
                if extra_use_aids.contains(&a) {
                    continue;
                }
                let cur_p = priors_out[a];
                let mut target_p = (cur_p * cfg.early_trouble_exile_prior_mult)
                    .max(cfg.early_trouble_exile_prior_floor);
                if let Some(cap) = non_extra_cap {
                    target_p = target_p.min(cap);
                }
                if target_p > cur_p {
                    priors_out[a] = target_p;
                    modified = true;
                }
            }

            for &a in &late_mem_exile_aids {
                let cur_p = priors_out[a];
                let mut target_p = cur_p.max(cfg.memory_exile_prior_floor);
                if !extra_use_aids.contains(&a) {
                    if let Some(cap) = non_extra_cap {
                        target_p = target_p.min(cap);
                    }
                }
                if target_p > cur_p {
                    priors_out[a] = target_p;
                    modified = true;
                }
            }

            if Self::apply_plan_ismcts_priors(sim, legal_actions, action_map, priors_out, cfg) {
                modified = true;
            }

            if modified {
                let total: f64 = legal_actions
                    .iter()
                    .map(|&a| priors_out[a].max(0.0))
                    .sum();
                if total > 0.0 {
                    let inv_total = 1.0 / total;
                    for &a in legal_actions {
                        priors_out[a] = priors_out[a].max(0.0) * inv_total;
                    }
                }
            }
        }

        val
    }

    /// 1:1 port of `ISMCTSAgent._rollout_value`.
    fn rollout_value(
        &self,
        d: &mut BattleSim,
        rng: &mut FastRng,
        cfg: &ISMCTSConfigIR,
        scratch: &mut SearchScratch,
    ) -> f64 {
        let depth_limit = if cfg.rollout_depth > 0 {
            cfg.rollout_depth
        } else {
            cfg.max_steps_per_rollout
        };
        let mut steps = 0usize;
        let num_actions = self.ir.codec.num_actions;

        while d.turns_remaining > 0 && steps < depth_limit && steps < cfg.max_steps_per_rollout {
            steps += 1;
            legal_mask_and_map_for_sim(
                d,
                cfg.prune_dominated_free_actions,
                &mut scratch.mask,
                &mut scratch.action_map,
            );
            scratch.legal.clear();
            for a in 0..num_actions {
                if scratch.mask[a] {
                    scratch.legal.push(a);
                }
            }
            if scratch.legal.is_empty() {
                break;
            }
            let chosen = if scratch.legal.len() == 1 {
                scratch.legal[0]
            } else if let Some(net) = &self.net {
                encode_sim_obs(d, &mut scratch.obs);
                let sc = scratch
                    .net_scratch
                    .as_mut()
                    .expect("InferenceScratch present");
                let _v = net.predict_single(&scratch.obs, &scratch.mask, sc);
                if cfg.rollout_temperature <= 0.0 {
                    let mut best_a = scratch.legal[0];
                    let mut best_p = sc.probs[best_a];
                    for &a in &scratch.legal[1..] {
                        if sc.probs[a] > best_p {
                            best_p = sc.probs[a];
                            best_a = a;
                        }
                    }
                    best_a
                } else {
                    scratch.sample_probs.clear();
                    let temp = cfg.rollout_temperature;
                    let mut sum_p = 0.0;
                    if (temp - 1.0).abs() > 1e-6 {
                        let inv_t = 1.0 / temp;
                        for &a in &scratch.legal {
                            let sp = sc.probs[a].max(1e-30).powf(inv_t);
                            scratch.sample_probs.push(sp);
                            sum_p += sp;
                        }
                    } else {
                        for &a in &scratch.legal {
                            let sp = sc.probs[a];
                            scratch.sample_probs.push(sp);
                            sum_p += sp;
                        }
                    }
                    let u = rng.next_f64();
                    let mut cum = 0.0;
                    let mut pick = *scratch.legal.last().unwrap();
                    if sum_p > 0.0 {
                        let inv_sum = 1.0 / sum_p;
                        for (pos, &a) in scratch.legal.iter().enumerate() {
                            cum += scratch.sample_probs[pos] * inv_sum;
                            if u < cum {
                                pick = a;
                                break;
                            }
                        }
                    } else {
                        let inv_n = 1.0 / (scratch.legal.len() as f64);
                        for &a in &scratch.legal {
                            cum += inv_n;
                            if u < cum {
                                pick = a;
                                break;
                            }
                        }
                    }
                    pick
                }
            } else {
                let idx = d.rng.gen_range_usize(scratch.legal.len());
                scratch.legal[idx]
            };

            if let Some(act) = scratch.action_map[chosen] {
                d.step(act);
            } else {
                break;
            }
        }

        let base_score = (d.score as f64) / cfg.score_scale;
        if d.turns_remaining <= 0 {
            return base_score;
        }
        let Some(net) = &self.net else {
            return base_score;
        };

        encode_sim_obs(d, &mut scratch.obs);
        legal_mask_and_map_for_sim(
            d,
            self.ir.battle.prune_dominated_free_actions,
            &mut scratch.mask,
            &mut scratch.action_map,
        );
        let sc = scratch
            .net_scratch
            .as_mut()
            .expect("InferenceScratch present");
        let v_rem = net.predict_single(&scratch.obs, &scratch.mask, sc);
        base_score + v_rem.max(0.0)
    }

    /// 1:1 port of `ISMCTSAgent._evaluate_leaf`.
    fn evaluate_leaf(
        &self,
        d: &mut BattleSim,
        rng: &mut FastRng,
        cfg: &ISMCTSConfigIR,
        scratch: &mut SearchScratch,
    ) -> f64 {
        if d.turns_remaining <= 0 {
            return (d.score as f64) / cfg.score_scale;
        }
        let eff_vw = if self.net.is_some() {
            cfg.value_weight.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut v_est = 0.0;
        if eff_vw > 0.0 {
            if let Some(net) = &self.net {
                encode_sim_obs(d, &mut scratch.obs);
                legal_mask_and_map_for_sim(
                    d,
                    self.ir.battle.prune_dominated_free_actions,
                    &mut scratch.mask,
                    &mut scratch.action_map,
                );
                let sc = scratch
                    .net_scratch
                    .as_mut()
                    .expect("InferenceScratch present");
                let v_rem = net.predict_single(&scratch.obs, &scratch.mask, sc);
                v_est = (d.score as f64) / cfg.score_scale + v_rem.max(0.0);
            }
        }

        if eff_vw >= 1.0 {
            return v_est;
        }

        let r_est = self.rollout_value(d, rng, cfg, scratch);
        if eff_vw <= 0.0 {
            return r_est;
        }
        eff_vw * v_est + (1.0 - eff_vw) * r_est
    }

    /// Inspect exact root legal set, fast-path, priors, value, and root action bonus.
    pub fn inspect_root_and_priors(
        &self,
        sim: &mut BattleSim,
        cfg: &ISMCTSConfigIR,
        allowed_root_actions: Option<&[usize]>,
    ) -> Result<RootInspection, String> {
        let num_actions = self.ir.codec.num_actions;
        let obs_dim = self.ir.features.obs_dim;
        let prep = self.prepare_root(sim, cfg, allowed_root_actions);

        let mut obs = vec![0.0; obs_dim];
        if self.net.is_some() {
            encode_sim_obs(sim, &mut obs);
        }
        let mut priors = vec![0.0; num_actions];
        let mut net_scratch = self
            .net
            .as_ref()
            .map(|n| InferenceScratch::new(n.hidden_dim(), num_actions));

        let value = self.priors_and_value(
            &obs,
            &prep.root_mask,
            &prep.root_legal,
            sim,
            &prep.root_map,
            cfg,
            &mut priors,
            &mut net_scratch,
        );

        let bonus_vec = if prep.fast_path.is_some() {
            vec![0.0; num_actions]
        } else {
            Self::compute_root_action_bonus(
                sim,
                &prep.root_legal,
                &prep.root_map,
                cfg,
                num_actions,
            )
        };
        let mut root_action_bonus = HashMap::new();
        for (a, &b) in bonus_vec.iter().enumerate() {
            if b != 0.0 {
                root_action_bonus.insert(a, b);
            }
        }

        Ok(RootInspection {
            root_legal: prep.root_legal,
            fast_path: prep.fast_path.map(str::to_string),
            fast_path_action: prep.fast_path_action,
            priors,
            value,
            root_action_bonus,
        })
    }

    /// Run SO-ISMCTS from `sim` and return `(best_action_id, SearchStats)`.
    pub fn select_action(
        &self,
        sim: &mut BattleSim,
        cfg: &ISMCTSConfigIR,
        seed: i64,
        allowed_root_actions: Option<&[usize]>,
    ) -> Result<(usize, SearchStats), String> {
        let t0 = Instant::now();
        let num_actions = self.ir.codec.num_actions;
        let obs_dim = self.ir.features.obs_dim;

        let prep = self.prepare_root(sim, cfg, allowed_root_actions);
        if let (Some(fp), Some(only_a)) = (prep.fast_path, prep.fast_path_action) {
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                only_a,
                SearchStats {
                    best_q_score: sim.score as f64,
                    visits: 1,
                    top_actions: vec![(self.action_name(only_a).to_string(), 1, sim.score as f64)],
                    elapsed_ms,
                    fast_path: Some(fp.to_string()),
                    skipped_search: true,
                },
            ));
        }

        if prep.root_legal.is_empty() {
            return Err("No legal actions available from simulator state".to_string());
        }

        if prep.root_legal.len() == 1 {
            let only_a = prep.root_legal[0];
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok((
                only_a,
                SearchStats {
                    best_q_score: sim.score as f64,
                    visits: 1,
                    top_actions: vec![(self.action_name(only_a).to_string(), 1, sim.score as f64)],
                    elapsed_ms,
                    fast_path: None,
                    skipped_search: false,
                },
            ));
        }

        let n_sims = cfg.num_simulations.max(1);
        let mut nodes: Vec<ISMCTSNode> = Vec::with_capacity(n_sims + 1);
        nodes.push(ISMCTSNode::default());
        let mut min_max = MinMaxStats::new();

        let root_obs: Option<Vec<f64>> = if self.net.is_some() {
            let mut v = vec![0.0; obs_dim];
            encode_sim_obs(sim, &mut v);
            Some(v)
        } else {
            None
        };

        let root_action_bonus = Self::compute_root_action_bonus(
            sim,
            &prep.root_legal,
            &prep.root_map,
            cfg,
            num_actions,
        );

        let mut rng = FastRng::seed_from_i64(seed);
        let mut scratch = SearchScratch::new(
            obs_dim,
            num_actions,
            self.net.as_ref().map(PolicyValueNet::hidden_dim),
        );

        for _ in 0..n_sims {
            let mut d = sim.determinize(&mut rng);
            let mut node_idx = 0usize;
            scratch.path.clear();
            let mut depth = 0usize;

            while d.turns_remaining > 0 {
                let (mask_slice, map_slice, legal_slice): (
                    &[bool],
                    &[Option<SimAction>],
                    &[usize],
                ) = if depth == 0 {
                    (&prep.root_mask, &prep.root_map, &prep.root_legal)
                } else {
                    legal_mask_and_map_for_sim(
                        &mut d,
                        cfg.prune_dominated_free_actions,
                        &mut scratch.mask,
                        &mut scratch.action_map,
                    );
                    scratch.legal.clear();
                    for a in 0..num_actions {
                        if scratch.mask[a] {
                            scratch.legal.push(a);
                        }
                    }
                    (&scratch.mask, &scratch.action_map, &scratch.legal)
                };

                if legal_slice.is_empty() {
                    break;
                }

                scratch.unexpanded.clear();
                {
                    let node = &mut nodes[node_idx];
                    for &a in legal_slice {
                        let e = node.edge_or_insert_mut(a);
                        e.avail += 1;
                        if e.child.is_none() {
                            scratch.unexpanded.push(a);
                        }
                    }
                }

                if !scratch.unexpanded.is_empty() {
                    let obs_ref: &[f64] = if depth == 0 {
                        if let Some(ro) = &root_obs {
                            ro.as_slice()
                        } else {
                            &[]
                        }
                    } else if self.net.is_some() {
                        encode_sim_obs(&d, &mut scratch.obs);
                        &scratch.obs
                    } else {
                        &[]
                    };

                    let _val = self.priors_and_value(
                        obs_ref,
                        mask_slice,
                        legal_slice,
                        &mut d,
                        map_slice,
                        cfg,
                        &mut scratch.priors,
                        &mut scratch.net_scratch,
                    );

                    {
                        let node = &mut nodes[node_idx];
                        for &a in legal_slice {
                            let e = node.edge_or_insert_mut(a);
                            e.prior_sum += scratch.priors[a];
                            e.prior_cnt += 1;
                        }
                    }

                    let mut a_new = scratch.unexpanded[0];
                    let mut best_p = scratch.priors[a_new];
                    for &a in &scratch.unexpanded[1..] {
                        if scratch.priors[a] > best_p {
                            best_p = scratch.priors[a];
                            a_new = a;
                        }
                    }

                    let child_idx = nodes.len();
                    nodes.push(ISMCTSNode::default());
                    nodes[node_idx].edge_or_insert_mut(a_new).child = Some(child_idx);
                    scratch.path.push((node_idx, a_new));
                    if let Some(act) = map_slice[a_new] {
                        d.step(act);
                    }
                    break;
                }

                // All legal actions already expanded: select via PUCT
                let mut best_a = legal_slice[0];
                let mut best_score = f64::NEG_INFINITY;
                let mut best_child = 0usize;
                {
                    let node = &nodes[node_idx];
                    for &a in legal_slice {
                        let e = node.find_edge(a).expect("edge initialized above");
                        let visits = e.visits;
                        let avail = e.avail.max(1);
                        let prior = e.prior_sum / (e.prior_cnt.max(1) as f64);
                        let q_norm = if visits > 0 {
                            min_max.normalize(e.value_sum / (visits as f64))
                        } else {
                            0.0
                        };
                        let u = q_norm
                            + cfg.c_puct * prior * (avail as f64).sqrt() / (1.0 + visits as f64);
                        if u > best_score {
                            best_score = u;
                            best_a = a;
                            best_child = e.child.expect("expanded edge has child");
                        }
                    }
                }

                scratch.path.push((node_idx, best_a));
                if let Some(act) = map_slice[best_a] {
                    d.step(act);
                }
                node_idx = best_child;
                depth += 1;
            }

            let leaf_val = self.evaluate_leaf(&mut d, &mut rng, cfg, &mut scratch);
            for &(p_node, p_a) in &scratch.path {
                let eff_val = leaf_val + if p_node == 0 { root_action_bonus[p_a] } else { 0.0 };
                let e = nodes[p_node].edge_or_insert_mut(p_a);
                e.visits += 1;
                e.value_sum += eff_val;
                min_max.update(e.value_sum / (e.visits as f64));
            }
        }

        let root_node = &nodes[0];
        let action_key = |a: usize| -> (u32, f64) {
            if let Some(e) = root_node.find_edge(a) {
                if e.visits > 0 {
                    return (e.visits, e.value_sum / (e.visits as f64));
                }
            }
            (0, f64::NEG_INFINITY)
        };

        let mut best_action = prep.root_legal[0];
        let mut best_key = action_key(best_action);
        for &a in &prep.root_legal[1..] {
            let k = action_key(a);
            if k.0 > best_key.0 || (k.0 == best_key.0 && k.1 > best_key.1) {
                best_key = k;
                best_action = a;
            }
        }

        let best_vis = best_key.0 as usize;
        let best_q_score = if best_vis > 0 {
            (best_key.1 - root_action_bonus[best_action]) * cfg.score_scale
        } else {
            sim.score as f64
        };

        let mut ranked = prep.root_legal.clone();
        ranked.sort_by(|&a, &b| {
            let ka = action_key(a);
            let kb = action_key(b);
            kb.0.cmp(&ka.0).then_with(|| kb.1.total_cmp(&ka.1))
        });

        let top_actions: Vec<(String, usize, f64)> = ranked
            .iter()
            .take(5)
            .map(|&a| {
                let (vis, q_mean) = action_key(a);
                let q_score = if vis > 0 {
                    (q_mean - root_action_bonus[a]) * cfg.score_scale
                } else {
                    0.0
                };
                (self.action_name(a).to_string(), vis as usize, q_score)
            })
            .collect();

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((
            best_action,
            SearchStats {
                best_q_score,
                visits: best_vis,
                top_actions,
                elapsed_ms,
                fast_path: None,
                skipped_search: false,
            },
        ))
    }

    /// Paired Common-Random-Numbers (CRN) leaf evaluation of `candidate_steps` vs optional
    /// `baseline_step`, returning `(candidate_means, baseline_means)` scaled by `cfg.score_scale`.
    pub fn evaluate_action_pairs(
        &self,
        sim: &BattleSim,
        cfg: &ISMCTSConfigIR,
        candidate_steps: &[SimAction],
        baseline_step: Option<SimAction>,
        num_dets: usize,
        seed: i64,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let validate_step = |step: SimAction| -> Result<(), String> {
            match step {
                SimAction::Card(idx) if idx >= sim.hand.len() => Err(format!(
                    "candidate card index {idx} out of range (hand len {})",
                    sim.hand.len()
                )),
                SimAction::Drink(idx) if idx >= sim.available_drinks.len() => Err(format!(
                    "candidate drink index {idx} out of range (drinks len {})",
                    sim.available_drinks.len()
                )),
                _ => Ok(()),
            }
        };
        for &st in candidate_steps {
            validate_step(st)?;
        }
        if let Some(bst) = baseline_step {
            validate_step(bst)?;
        }

        if candidate_steps.is_empty() || num_dets == 0 {
            let b_out = if baseline_step.is_some() {
                vec![0.0; candidate_steps.len()]
            } else {
                Vec::new()
            };
            return Ok((vec![0.0; candidate_steps.len()], b_out));
        }

        let obs_dim = self.ir.features.obs_dim;
        let num_actions = self.ir.codec.num_actions;
        let mut scratch = SearchScratch::new(
            obs_dim,
            num_actions,
            self.net.as_ref().map(PolicyValueNet::hidden_dim),
        );

        let mut master_rng = FastRng::seed_from_i64(seed);
        let det_seeds: Vec<u64> = (0..num_dets).map(|_| master_rng.next_u64()).collect();
        let inv_n = 1.0 / (num_dets as f64);

        let mut cand_sums = vec![0.0; candidate_steps.len()];
        let mut base_sum = 0.0;

        for &det_seed in &det_seeds {
            let det_world = sim.determinize_with_seed(det_seed);
            let rollout_seed = det_seed ^ 0x517C_C1B7_2722_0A95;

            for (c_i, &c_step) in candidate_steps.iter().enumerate() {
                let mut d_c = det_world.clone();
                d_c.step(c_step);
                let mut r_rng = FastRng::seed_from_u64(rollout_seed);
                let val = self.evaluate_leaf(&mut d_c, &mut r_rng, cfg, &mut scratch)
                    * cfg.score_scale;
                cand_sums[c_i] += val;
            }

            if let Some(b_step) = baseline_step {
                let mut d_b = det_world;
                d_b.step(b_step);
                let mut r_rng = FastRng::seed_from_u64(rollout_seed);
                let val = self.evaluate_leaf(&mut d_b, &mut r_rng, cfg, &mut scratch)
                    * cfg.score_scale;
                base_sum += val;
            }
        }

        let cand_means: Vec<f64> = cand_sums.into_iter().map(|s| s * inv_n).collect();
        let base_means: Vec<f64> = if baseline_step.is_some() {
            vec![base_sum * inv_n; cand_means.len()]
        } else {
            Vec::new()
        };
        Ok((cand_means, base_means))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        ActionIR, ActiveTriggerSnapshotIR, BattleIR, BlockIR, BuffKey, CardIR,
        CardInstanceSnapshotIR, CardSlotIR, CardTagsIR, CmpOp, CodecIR, CostVar, DrinkIR,
        DrinkSlotIR, DrinkTagsIR, ExprIR, FeatureSpecIR, MoveCardsMode, PItemIR, PItemProbesIR,
        Phase, SimStateSnapshotIR, SourceType, StateVar, TargetIR, TurnSpecIR, Zone, IR_VERSION,
    };
    use crate::sim::Metamorphosis;

    fn make_card(def_id: usize, card_id: i32, base_id: i32, name: &str, slot_id: i32) -> CardIR {
        CardIR {
            def_id,
            card_id,
            base_id,
            name: name.into(),
            upgraded: true,
            upgraded_def_id: None,
            card_type: CardType::Active,
            rarity: Rarity::SSR,
            source_type: SourceType::Produce,
            is_signature: false,
            is_basic: false,
            limit_count: None,
            force_initial_hand: false,
            slot_id,
            exiles_trouble_on_play: false,
            free_extra_use_first_play: false,
            memory_extra_use_limit: 0,
            memory_draw_on_play: 0,
            cost_var: CostVar::None,
            cost_amount: 0,
            cost_expr: None,
            effect_names: vec![],
            tags: CardTagsIR::default(),
            has_next_turn_draw_trigger: false,
            is_daydream_genki_tick: false,
            play_conditions: vec![],
            action_blocks: vec![],
            passive_triggers: vec![],
        }
    }

    fn make_base_snapshot(
        instances: Vec<CardInstanceSnapshotIR>,
        hand: Vec<i64>,
        draw_pile: Vec<i64>,
        discard_pile: Vec<i64>,
        exhaust_pile: Vec<i64>,
        available_drinks: Vec<usize>,
        turn_schedule: Vec<TurnSpecIR>,
    ) -> SimStateSnapshotIR {
        let total = turn_schedule.len() as i32;
        SimStateSnapshotIR {
            turn: 1,
            turns_elapsed: 0,
            turns_remaining: total,
            card_uses_remaining: 1,
            stamina: 30,
            max_stamina: 40,
            genki: 0,
            score: 0,
            consumed_genki: 0,
            consumed_stamina: 0,
            consumed_good_impression_turns: 0,
            extra_turns_granted: 0,
            buffs: HashMap::new(),
            fresh_turn_stat_buffs: vec![],
            in_unfresh_phase: false,
            perm_gi_effect_buff: 0.0,
            perm_score_buff: 0.0,
            concentration_multiplier: 1.0,
            good_condition_multiplier: 1.0,
            motivation_multiplier: 1.0,
            perm_conc_effect_buff: 0.0,
            perm_gc_gain_buff: 0.0,
            perm_conc_gain_buff: 0.0,
            timed_gi_effect_buffs: vec![],
            timed_gi_gain_buffs: vec![],
            timed_score_buffs: vec![],
            timed_extra_gi_eot: vec![],
            timed_conc_effect_buffs: vec![],
            timed_gc_gain_buffs: vec![],
            timed_gc_addition_buffs: vec![],
            timed_conc_gain_buffs: vec![],
            timed_conc_addition_buffs: vec![],
            timed_mot_addition_buffs: vec![],
            timed_mot_gain_buffs: vec![],
            timed_score_debuffs: vec![],
            metamorphosis: "none".into(),
            good_condition_turns_delta: 0,
            concentration_delta: 0,
            good_impression_turns_delta: 0,
            motivation_delta: 0,
            genki_delta: 0,
            stamina_delta: 0,
            double_card_effect_cards: 0,
            turn_cards_used: 0,
            cards_used: 0,
            active_cards_used: 0,
            p_item_trigger_counts: HashMap::new(),
            p_item_max_triggers: HashMap::new(),
            p_item_milestones_fired: vec![],
            memory_extra_used_uids: vec![],
            memory_exile_used_uids: vec![],
            memory_extra_used_base_ids: vec![],
            memory_extra_use_counts: HashMap::new(),
            memory_exile_used_base_ids: vec![],
            card_effect_counters: HashMap::new(),
            card_turn_counters: HashMap::new(),
            next_counter_key: -100_000,
            has_any_motivation_card: false,
            instances,
            hand,
            draw_pile,
            pinned_top_deck_count: 0,
            discard_pile,
            exhaust_pile,
            used_card: None,
            last_used_card: None,
            moved_card: None,
            available_drinks,
            triggers: vec![],
            reshuffle_count: 0,
            turn_schedule,
            extra_card_defs: vec![],
        }
    }

    fn make_ir(
        plan: Plan,
        card_defs: Vec<CardIR>,
        drink_defs: Vec<DrinkIR>,
        p_items: Vec<PItemIR>,
        card_slots: Vec<CardSlotIR>,
        drink_slots: Vec<DrinkSlotIR>,
        total_turns: i32,
    ) -> CompiledIR {
        let num_card_slots = card_slots.len();
        let num_drink_slots = drink_slots.len();
        let end_turn_action_id = num_card_slots + num_drink_slots;
        let num_actions = end_turn_action_id + 1;
        let sched = (0..total_turns)
            .map(|_| TurnSpecIR {
                attribute: "Vo".into(),
                multiplier: 1.0,
            })
            .collect();
        CompiledIR {
            ir_version: IR_VERSION,
            battle: BattleIR {
                plan,
                scenario_id: "unit".into(),
                stage_name: "unit".into(),
                p_idol_id: 139,
                vocal: 2000,
                dance: 1500,
                visual: 1500,
                initial_stamina: 30,
                max_stamina: 40,
                initial_genki: 0,
                initial_good_impression: 0,
                initial_motivation: 0,
                initial_good_condition: 0,
                initial_perfect_condition: 0,
                initial_concentration: 0,
                initial_full_power_charge: 0,
                initial_score_buff: 0.0,
                total_turns,
                turn_schedule: sched,
                randomize_turn_schedule: false,
                turn_schedule_attr_multipliers: vec![],
                turn_schedule_counts: vec![],
                skip_start_of_stage_stat_items: false,
                has_consumed_genki_engine_idol_or_item: false,
                pad_deck_to_min_cards: 0,
                pad_deck_p_item_id: None,
                basic_padding_def_ids: vec![],
                random_upgraded_card_pool: vec![],
                random_upgraded_ssr_pool: vec![],
                score_scale: 1_000_000.0,
                finisher_play_max_turns_remaining: 2,
                prune_dominated_free_actions: true,
                motivation_cost_weight: 0.0,
                kimegao_play_max_turns_remaining: 5,
                senobi_play_min_turns_remaining: 5,
                senobi_play_max_turns_remaining: 6,
                card_defs,
                initial_deck: vec![],
                drink_defs,
                initial_drinks: vec![],
                p_items,
            },
            codec: CodecIR {
                num_actions,
                num_card_slots,
                num_drink_slots,
                end_turn_action_id,
                dynamic_card_slots: vec![],
                card_slots,
                drink_slots,
            },
            features: FeatureSpecIR {
                scalar_dims: 162,
                num_drink_slots,
                num_card_slots,
                obs_dim: 162 + num_drink_slots + 5 * num_card_slots,
                p_item_probes: PItemProbesIR::default(),
            },
            ppo: None,
        }
    }

    #[test]
    fn test_from_state_snapshot_roundtrip_hardcoded_p_items_and_extra_defs() {
        let c0 = make_card(0, 14, 14, "BasicScore", 0);
        // Hardcoded single-block P-item #404 + multi-block P-item #403 + non-hardcoded DSL P-item #999
        let p404 = PItemIR {
            item_id: 404,
            name: "Saki404".into(),
            mode: "stage".into(),
            max_triggers: Some(1),
            pad_deck_to_min_cards: 0,
            triggers: vec![BlockIR {
                phase: Some(Phase::AfterCardUsed),
                limit: Some(1),
                counts_as_p_item_trigger: true,
                counts_in_dsl_rem_obs: false,
                is_hardcoded_p_item_priority: true,
                ..Default::default()
            }],
        };
        let p403 = PItemIR {
            item_id: 403,
            name: "Milestone403".into(),
            mode: "stage".into(),
            max_triggers: Some(3),
            pad_deck_to_min_cards: 0,
            triggers: vec![
                BlockIR {
                    phase: Some(Phase::StartOfStage),
                    limit: Some(1),
                    counts_as_p_item_trigger: true,
                    counts_in_dsl_rem_obs: false,
                    is_hardcoded_p_item_priority: true,
                    ..Default::default()
                },
                BlockIR {
                    phase: Some(Phase::Turn),
                    limit: Some(1),
                    conditions: vec![ExprIR::Cmp {
                        cmp_op: CmpOp::Eq,
                        left: Box::new(ExprIR::Var {
                            name: StateVar::TurnsElapsed,
                        }),
                        right: Box::new(ExprIR::Num { value: 3.0 }),
                    }],
                    counts_as_p_item_trigger: true,
                    counts_in_dsl_rem_obs: false,
                    is_hardcoded_p_item_priority: true,
                    ..Default::default()
                },
                BlockIR {
                    phase: Some(Phase::Turn),
                    limit: Some(1),
                    conditions: vec![ExprIR::Cmp {
                        cmp_op: CmpOp::Eq,
                        left: Box::new(ExprIR::Var {
                            name: StateVar::TurnsElapsed,
                        }),
                        right: Box::new(ExprIR::Num { value: 7.0 }),
                    }],
                    counts_as_p_item_trigger: true,
                    counts_in_dsl_rem_obs: false,
                    is_hardcoded_p_item_priority: true,
                    ..Default::default()
                },
            ],
        };
        let p999_dsl = PItemIR {
            item_id: 999,
            name: "GenericDSL".into(),
            mode: "stage".into(),
            max_triggers: Some(2),
            pad_deck_to_min_cards: 0,
            triggers: vec![BlockIR {
                phase: Some(Phase::EndOfTurn),
                limit: Some(2),
                counts_as_p_item_trigger: true,
                counts_in_dsl_rem_obs: true,
                is_hardcoded_p_item_priority: false,
                ..Default::default()
            }],
        };

        let ir = Arc::new(make_ir(
            Plan::Logic,
            vec![c0],
            vec![],
            vec![p404, p403, p999_dsl],
            vec![CardSlotIR {
                action_id: 0,
                card_id: 14,
                free_extra_use: false,
                exiles_trouble: false,
                label: "#14".into(),
            }],
            vec![],
            8,
        ));

        let mut growth_map = HashMap::new();
        growth_map.insert("g.score".to_string(), 15.0);
        growth_map.insert("g.cost".to_string(), -2.0);
        let mut snap = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR {
                    uid: 1,
                    def_id: 0,
                    growth: growth_map,
                },
                CardInstanceSnapshotIR {
                    uid: 2,
                    def_id: 1, // resolves via extra_card_defs[0]
                    growth: HashMap::new(),
                },
            ],
            vec![1],
            vec![2],
            vec![],
            vec![],
            vec![],
            ir.battle.turn_schedule.clone(),
        );
        snap.turn = 5;
        snap.turns_elapsed = 4;
        snap.turns_remaining = 4;
        snap.score = 12345;
        snap.genki = 77;
        snap.metamorphosis = "metamorphosisPerformance".into();
        snap.buffs.insert("goodImpressionTurns".into(), 22);
        snap.buffs.insert("motivation".into(), 14);
        snap.fresh_turn_stat_buffs = vec!["goodImpressionTurns".into()];
        snap.timed_score_buffs = vec![(0.5, 3, false)];
        snap.timed_gc_addition_buffs = vec![(2, 2, true)];
        snap.p_item_trigger_counts.insert(404, 1);
        snap.p_item_trigger_counts.insert(403, 2);
        snap.p_item_milestones_fired = vec![(403, 3)];
        snap.card_effect_counters.insert(-404, 3);
        snap.extra_card_defs = vec![make_card(1, 555, 555, "AdHocExtra", 0)];
        // Non-hardcoded DSL P-item #999 serialized in snap.triggers (must NOT be duplicated!)
        snap.triggers = vec![ActiveTriggerSnapshotIR {
            owner_uid: -999,
            counter_key: -999,
            p_item_id: Some(999),
            phase: Phase::EndOfTurn,
            limit: Some(2),
            ttl: None,
            delay: None,
            group: 0,
            triggers_count: 1,
            is_passive_card_effect: false,
            is_card_reservation: false,
            grants_double_card_effect: false,
            counts_in_dsl_rem_obs: true,
            is_hardcoded_p_item_priority: false,
            block: BlockIR {
                phase: Some(Phase::EndOfTurn),
                limit: Some(2),
                counts_as_p_item_trigger: true,
                counts_in_dsl_rem_obs: true,
                ..Default::default()
            },
        }];

        let json = serde_json::to_string(&snap).unwrap();
        let parsed = SimStateSnapshotIR::from_json_str(&json).unwrap();
        let sim = BattleSim::from_state_snapshot(Arc::clone(&ir), &parsed).unwrap();

        assert_eq!(sim.turn, 5);
        assert_eq!(sim.score, 12345);
        assert_eq!(sim.genki, 77);
        assert_eq!(sim.metamorphosis, Metamorphosis::Performance);
        assert_eq!(sim.buffs[BuffKey::GoodImpressionTurns.idx()], 22);
        assert_eq!(sim.buffs[BuffKey::Motivation.idx()], 14);
        assert!(sim.fresh_turn_stat_buffs[BuffKey::GoodImpressionTurns.idx()]);
        assert_eq!(sim.timed_score_buffs, vec![(0.5, 3, false)]);
        assert_eq!(sim.timed_gc_addition_buffs, vec![(2, 2, true)]);
        assert_eq!(sim.card_def_by_uid(2).card_id, 555);
        let g = sim.instance(1).unwrap().growth.as_ref().unwrap();
        assert!((g.g_score - 15.0).abs() < 1e-12);
        assert!((g.g_cost - (-2.0)).abs() < 1e-12);

        // Hardcoded triggers reconstructed (1 for #404 + 3 for #403) + 1 serialized #999 = 5 total (ZERO dup!)
        assert_eq!(sim.triggers.len(), 5);
        let t404 = sim.triggers.iter().find(|t| t.p_item_id == Some(404)).unwrap();
        assert_eq!(t404.triggers_count, 1);
        assert_eq!(sim.card_effect_counters.get(&-404).copied(), Some(3));
        let t403_list: Vec<_> = sim
            .triggers
            .iter()
            .filter(|t| t.p_item_id == Some(403))
            .collect();
        assert_eq!(t403_list.len(), 3);
        assert_eq!(t403_list[0].triggers_count, 1); // StartOfStage
        assert_eq!(t403_list[1].triggers_count, 1); // milestone K=3 fired
        assert_eq!(t403_list[2].triggers_count, 0); // milestone K=7 not yet fired
        let t999_count = sim
            .triggers
            .iter()
            .filter(|t| t.p_item_id == Some(999))
            .count();
        assert_eq!(t999_count, 1);
    }

    #[test]
    fn test_determinize_preserves_pinned_top_deck_cards() {
        let c0 = make_card(0, 14, 14, "Card", 0);
        let ir = Arc::new(make_ir(
            Plan::Sense,
            vec![c0],
            vec![],
            vec![],
            vec![CardSlotIR {
                action_id: 0,
                card_id: 14,
                free_extra_use: false,
                exiles_trouble: false,
                label: "#14".into(),
            }],
            vec![],
            4,
        ));
        let instances: Vec<_> = (1..=12)
            .map(|uid| CardInstanceSnapshotIR {
                uid,
                def_id: 0,
                growth: HashMap::new(),
            })
            .collect();
        let mut snap = make_base_snapshot(
            instances,
            vec![1, 2],
            (3..=12).collect(),
            vec![],
            vec![],
            vec![],
            ir.battle.turn_schedule.clone(),
        );
        snap.pinned_top_deck_count = 3;
        let sim = BattleSim::from_state_snapshot(ir, &snap).unwrap();

        let mut rng = FastRng::seed_from_i64(2026);
        let mut saw_shuffled_tail = false;
        let orig_tail: Vec<i64> = (6..=12).collect();
        for _ in 0..16 {
            let det = sim.determinize(&mut rng);
            assert_eq!(&det.draw_pile[..3], &[3, 4, 5], "top 3 pinned cards must stay fixed");
            let mut sorted_tail = det.draw_pile[3..].to_vec();
            sorted_tail.sort_unstable();
            assert_eq!(sorted_tail, orig_tail);
            if det.draw_pile[3..] != orig_tail[..] {
                saw_shuffled_tail = true;
            }
        }
        assert!(saw_shuffled_tail, "unpinned tail should shuffle");
    }

    #[test]
    fn test_sense_813_root_narrowing_and_early_passive_drink_fast_path() {
        let mut c813 = make_card(0, 814, 813, "Finisher814", 0);
        c813.limit_count = Some(1);
        c813.tags.is_late_scaling_finisher = true;
        c813.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 100.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];
        let mut c_fill = make_card(1, 14, 14, "Filler", 1);
        c_fill.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 5.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        let d22 = DrinkIR {
            def_id: 0,
            drink_id: 22,
            name: "Tutor22".into(),
            rarity: Rarity::SSR,
            obs_idx: 0,
            action_id: 2,
            tags: DrinkTagsIR {
                is_tutor: true,
                draw_count: 1,
                ..Default::default()
            },
            action_blocks: vec![BlockIR {
                actions: vec![ActionIR::MoveCards {
                    mode: MoveCardsMode::SelectedToHand,
                    target: TargetIR::Zone { zone: Zone::Deck },
                    count: ExprIR::Num { value: 1.0 },
                }],
                ..Default::default()
            }],
        };
        let d20 = DrinkIR {
            def_id: 1,
            drink_id: 20,
            name: "Macchiato20".into(),
            rarity: Rarity::SSR,
            obs_idx: 1,
            action_id: 3,
            tags: DrinkTagsIR {
                is_early_auto_play: true,
                early_auto_play_min_rem: 2,
                ..Default::default()
            },
            action_blocks: vec![],
        };

        let ir = Arc::new(make_ir(
            Plan::Sense,
            vec![c813, c_fill],
            vec![d22, d20],
            vec![],
            vec![
                CardSlotIR {
                    action_id: 0,
                    card_id: 814,
                    free_extra_use: false,
                    exiles_trouble: false,
                    label: "#814".into(),
                },
                CardSlotIR {
                    action_id: 1,
                    card_id: 14,
                    free_extra_use: false,
                    exiles_trouble: false,
                    label: "#14".into(),
                },
            ],
            vec![
                DrinkSlotIR {
                    action_id: 2,
                    obs_idx: 0,
                    drink_id: 22,
                    label: "Tutor22".into(),
                },
                DrinkSlotIR {
                    action_id: 3,
                    obs_idx: 1,
                    drink_id: 20,
                    label: "Macchiato20".into(),
                },
            ],
            3,
        ));

        let searcher = ISMCTSSearcherCore::new(Arc::clone(&ir), None);
        let cfg = ISMCTSConfigIR::default();

        // Case A: Early passive drink #20 triggers fast-path at eff_rem >= 2
        let mut snap = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 0, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 2, def_id: 1, growth: HashMap::new() },
            ],
            vec![2],
            vec![1],
            vec![],
            vec![],
            vec![1], // Drink #20
            ir.battle.turn_schedule.clone(),
        );
        snap.turns_remaining = 3;
        let mut sim_a = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap).unwrap();
        let (act_a, stats_a) = searcher.select_action(&mut sim_a, &cfg, 7, None).unwrap();
        assert_eq!(act_a, 3);
        assert_eq!(stats_a.fast_path.as_deref(), Some("early_passive_drink"));
        assert!(stats_a.skipped_search);

        // Case B: Armed 2x + #813 in draw_pile + Tutor #22 available => narrowed to [Tutor22 (2)]
        snap.available_drinks = vec![0]; // Drink #22
        snap.turns_remaining = 2;
        snap.double_card_effect_cards = 1;
        let mut sim_b = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap).unwrap();
        let insp_b = searcher.inspect_root_and_priors(&mut sim_b, &cfg, None).unwrap();
        assert_eq!(insp_b.root_legal, vec![2]);

        // Case C: Armed 2x + #813 in hand + Filler in hand => narrowed to [#814 (0)]
        snap.hand = vec![1, 2];
        snap.draw_pile = vec![];
        snap.available_drinks = vec![];
        let mut sim_c = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap).unwrap();
        let insp_c = searcher.inspect_root_and_priors(&mut sim_c, &cfg, None).unwrap();
        assert_eq!(insp_c.root_legal, vec![0]);

        // Case D: Armed 2x + #813 in draw_pile (len<=3) + no tutor + rem==2 => wait with END_TURN (4)
        snap.hand = vec![2];
        snap.draw_pile = vec![1];
        snap.available_drinks = vec![];
        let mut sim_d = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap).unwrap();
        let insp_d = searcher.inspect_root_and_priors(&mut sim_d, &cfg, None).unwrap();
        assert_eq!(insp_d.root_legal, vec![4]);
    }

    #[test]
    fn test_logic_drink25_kimegao_combo_and_early_exile_prior_cap_and_q_bonus() {
        // Cards:
        // 0: #778 Kimegao burst (active)
        // 1: Free extra-use card (non-active mental, safe dominating? make it generate trouble or not safe-dom so non_extra_cap is tested cleanly)
        // 2: Non-extra-use card with memory exile
        // 3: Trouble card #23
        let mut c778 = make_card(0, 778, 777, "Kimegao+", 0);
        c778.card_type = CardType::Active;
        c778.tags.is_kimegao_burst = true;
        c778.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 200.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        let mut c_free = make_card(1, 300, 300, "FreeMental", 1);
        c_free.card_type = CardType::Mental;
        c_free.tags.has_unconditional_card_uses_gain = true;
        c_free.tags.has_exchange_hand = true; // prevents dominating-free root pruning so both cards stay legal for prior cap test!
        c_free.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AddCardUses {
                rhs: ExprIR::Num { value: 1.0 },
            }],
            ..Default::default()
        }];

        let mut c_exile = make_card(2, 400, 400, "ExileCard", 2);
        c_exile.card_type = CardType::Mental;
        c_exile.exiles_trouble_on_play = true;
        c_exile.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 50.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        let mut c_trouble = make_card(3, 23, 23, "Sleepy", 3);
        c_trouble.card_type = CardType::Trouble;
        c_trouble.rarity = Rarity::T;
        c_trouble.tags.is_trouble = true;

        let d25 = DrinkIR {
            def_id: 0,
            drink_id: 25,
            name: "Drink25".into(),
            rarity: Rarity::SSR,
            obs_idx: 0,
            action_id: 4,
            tags: DrinkTagsIR {
                is_active_retrigger: true,
                active_retrigger_stamina_drop: 2,
                active_retrigger_adds_double_cost: true,
                ..Default::default()
            },
            action_blocks: vec![],
        };

        let ir = Arc::new(make_ir(
            Plan::Logic,
            vec![c778, c_free, c_exile, c_trouble],
            vec![d25],
            vec![],
            vec![
                CardSlotIR { action_id: 0, card_id: 778, free_extra_use: false, exiles_trouble: false, label: "#778".into() },
                CardSlotIR { action_id: 1, card_id: 300, free_extra_use: false, exiles_trouble: false, label: "#300".into() },
                CardSlotIR { action_id: 2, card_id: 400, free_extra_use: false, exiles_trouble: true, label: "#400".into() },
                CardSlotIR { action_id: 3, card_id: 23, free_extra_use: false, exiles_trouble: false, label: "#23".into() },
            ],
            vec![DrinkSlotIR { action_id: 4, obs_idx: 0, drink_id: 25, label: "Drink25".into() }],
            5,
        ));

        let searcher = ISMCTSSearcherCore::new(Arc::clone(&ir), None);
        let cfg = ISMCTSConfigIR::default();

        // Test 1: Logic #25 + #778 ready combo at eff_rem == 3 narrows root to [Drink25 (4)]
        let mut snap = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 0, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 2, def_id: 2, growth: HashMap::new() },
            ],
            vec![1, 2],
            vec![],
            vec![],
            vec![],
            vec![0],
            ir.battle.turn_schedule.clone(),
        );
        snap.turn = 3;
        snap.turns_remaining = 3;
        let mut sim_combo = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap).unwrap();
        let insp_combo = searcher
            .inspect_root_and_priors(&mut sim_combo, &cfg, None)
            .unwrap();
        assert_eq!(insp_combo.root_legal, vec![4], "#25+#778 ready combo should narrow to Drink #25");

        // Test 2: Early trouble exile prior cap (`non_extra_cap`) + `root_action_bonus`
        let mut snap_ex = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 1, growth: HashMap::new() }, // c_free (action 1)
                CardInstanceSnapshotIR { uid: 2, def_id: 2, growth: HashMap::new() }, // c_exile (action 2)
                CardInstanceSnapshotIR { uid: 3, def_id: 3, growth: HashMap::new() }, // trouble in draw_pile
            ],
            vec![1, 2],
            vec![3],
            vec![],
            vec![],
            vec![],
            ir.battle.turn_schedule.clone(),
        );
        snap_ex.turn = 2;
        snap_ex.turns_remaining = 4;
        let mut sim_ex = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap_ex).unwrap();
        let insp_ex = searcher
            .inspect_root_and_priors(&mut sim_ex, &cfg, None)
            .unwrap();
        assert_eq!(insp_ex.root_legal, vec![1, 2]);
        // Because action 1 is a free extra-use card (`extra_use_aids`), non-extra early exile (action 2)
        // is capped below action 1 (`non_extra_cap`) AND gets no q_bonus when an extra-use card is in hand!
        assert!(insp_ex.priors[2] <= insp_ex.priors[1]);
        assert!(insp_ex.root_action_bonus.is_empty());

        // Now remove c_free from hand -> c_exile (action 2) vs c778 (held? rem=4<=5 so legal!)
        let mut snap_bonus = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 0, growth: HashMap::new() }, // c778 (action 0)
                CardInstanceSnapshotIR { uid: 2, def_id: 2, growth: HashMap::new() }, // c_exile (action 2)
                CardInstanceSnapshotIR { uid: 3, def_id: 3, growth: HashMap::new() }, // trouble in draw_pile
            ],
            vec![1, 2],
            vec![3],
            vec![],
            vec![],
            vec![],
            ir.battle.turn_schedule.clone(),
        );
        snap_bonus.turn = 2;
        snap_bonus.turns_remaining = 4;
        let mut sim_b = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap_bonus).unwrap();
        let insp_b = searcher
            .inspect_root_and_priors(&mut sim_b, &cfg, None)
            .unwrap();
        assert_eq!(insp_b.root_legal, vec![0, 2]);
        assert!((insp_b.root_action_bonus.get(&2).copied().unwrap_or(0.0) - 0.03).abs() < 1e-12);
        assert!(insp_b.priors[2] > insp_b.priors[0]);
    }

    #[test]
    fn test_puct_search_and_evaluate_action_pairs_crn_symmetry() {
        let mut c_big = make_card(0, 501, 501, "BigHit", 0);
        c_big.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 500.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];
        let mut c_small = make_card(1, 502, 502, "SmallHit", 1);
        c_small.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 10.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        let ir = Arc::new(make_ir(
            Plan::Sense,
            vec![c_big, c_small],
            vec![],
            vec![],
            vec![
                CardSlotIR { action_id: 0, card_id: 501, free_extra_use: false, exiles_trouble: false, label: "BigHit".into() },
                CardSlotIR { action_id: 1, card_id: 502, free_extra_use: false, exiles_trouble: false, label: "SmallHit".into() },
            ],
            vec![],
            2,
        ));

        let net = PolicyValueNet::new(ir.features.obs_dim, ir.codec.num_actions, 16, 42);
        let searcher = ISMCTSSearcherCore::new(Arc::clone(&ir), Some(net));

        let snap = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 0, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 2, def_id: 1, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 3, def_id: 1, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 4, def_id: 1, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 5, def_id: 1, growth: HashMap::new() },
            ],
            vec![1, 2],
            vec![3, 4, 5],
            vec![],
            vec![],
            vec![],
            ir.battle.turn_schedule.clone(),
        );
        let mut sim = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap).unwrap();

        let mut cfg = ISMCTSConfigIR::default();
        cfg.num_simulations = 32;
        cfg.value_weight = 0.0;
        let (best_a, stats) = searcher.select_action(&mut sim, &cfg, 123, None).unwrap();
        assert_eq!(best_a, 0, "PUCT search should pick BigHit (500) over SmallHit (10)");
        assert!(stats.visits > 0);
        assert!((stats.best_q_score - 510.0).abs() < 1e-6);
        assert_eq!(stats.top_actions[0].0, "BigHit");

        // CRN paired evaluation: identical step yields 0.0 diff; BigHit > SmallHit
        cfg.rollout_temperature = 0.5;
        let (c_means, b_means) = searcher
            .evaluate_action_pairs(
                &sim,
                &cfg,
                &[SimAction::Card(0), SimAction::Card(1)],
                Some(SimAction::Card(0)),
                8,
                999,
            )
            .unwrap();
        assert_eq!(c_means.len(), 2);
        assert_eq!(b_means.len(), 2);
        assert!((c_means[0] - b_means[0]).abs() < 1e-9, "CRN identical step must match exactly");
        assert!(c_means[0] > c_means[1] + 400.0);
    }

    #[test]
    fn test_logic_timed_score_buff_drink12_held_without_zeroing_finisher() {
        // Logic deck WITHOUT #152/#153 (no resource-zeroing finisher), holding Drink #12 (dur=3)
        // at rem=9..4 and unlocking at rem=3..1 in sim, env, and ismcts.
        let mut c_plain = make_card(0, 100, 100, "PlainMental", 0);
        c_plain.card_type = CardType::Mental;
        c_plain.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 20.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        let d12 = DrinkIR {
            def_id: 0,
            drink_id: 12,
            name: "BoostExtract12".into(),
            rarity: Rarity::SR,
            obs_idx: 0,
            action_id: 1,
            tags: DrinkTagsIR {
                is_score_buff: true,
                score_buff_duration: 3,
                ..Default::default()
            },
            action_blocks: vec![],
        };

        let mut ir = make_ir(
            Plan::Logic,
            vec![c_plain],
            vec![d12],
            vec![],
            vec![CardSlotIR {
                action_id: 0,
                card_id: 100,
                free_extra_use: false,
                exiles_trouble: false,
                label: "#100".into(),
            }],
            vec![DrinkSlotIR {
                action_id: 1,
                obs_idx: 0,
                drink_id: 12,
                label: "#12".into(),
            }],
            2,
        );
        ir.battle.total_turns = 10;
        ir.battle.turn_schedule = vec![
            TurnSpecIR {
                attribute: "Vo".into(),
                multiplier: 10.0,
            };
            10
        ];
        ir.battle.finisher_play_max_turns_remaining = 2;
        ir.battle.prune_dominated_free_actions = true;
        let ir = Arc::new(ir);
        let searcher = ISMCTSSearcherCore::new(Arc::clone(&ir), None);
        let cfg = ISMCTSConfigIR::default();

        // rem = 9: #12 must be held even with no zeroing finisher in deck
        let mut snap = make_base_snapshot(
            vec![CardInstanceSnapshotIR {
                uid: 1,
                def_id: 0,
                growth: HashMap::new(),
            }],
            vec![1],
            vec![],
            vec![],
            vec![],
            vec![0],
            ir.battle.turn_schedule.clone(),
        );
        snap.turn = 2;
        snap.turns_remaining = 9;
        let mut sim_rem9 = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap).unwrap();
        assert!(!sim_rem9.has_unexhausted_zeroing_finisher());
        assert!(sim_rem9.should_hold_action(None, Some(0), 2, None, None, None, None));
        let mut env_mask = vec![false; ir.codec.num_actions];
        let mut env_map = vec![None; ir.codec.num_actions];
        legal_mask_and_map_for_sim(&mut sim_rem9, true, &mut env_mask, &mut env_map);
        assert!(!env_mask[1], "Drink #12 must be held at rem=9 in env");
        let insp_rem9 = searcher
            .inspect_root_and_priors(&mut sim_rem9, &cfg, None)
            .unwrap();
        assert!(
            !insp_rem9.root_legal.contains(&1),
            "Drink #12 must be held at rem=9 in ISMCTS"
        );

        // rem = 3 (== dur): #12 must be unlocked in sim, env, and ismcts
        snap.turn = 8;
        snap.turns_remaining = 3;
        let mut sim_rem3 = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap).unwrap();
        assert!(!sim_rem3.should_hold_action(None, Some(0), 2, None, None, None, None));
        legal_mask_and_map_for_sim(&mut sim_rem3, true, &mut env_mask, &mut env_map);
        assert!(env_mask[1], "Drink #12 must be unlocked at rem=3 in env");
        let insp_rem3 = searcher
            .inspect_root_and_priors(&mut sim_rem3, &cfg, None)
            .unwrap();
        assert!(
            insp_rem3.root_legal.contains(&1),
            "Drink #12 must be unlocked at rem=3 in ISMCTS"
        );
    }

    #[test]
    fn test_logic_armed_drink25_free_mental_priority_and_starvation_guard() {
        // Cards:
        // 0: #778 Kimegao+ (Active, cost=10 -> 20 under DoubleCostTurns)
        // 1: #299 FreeMental (Mental, cost=4 -> 8 under DoubleCostTurns, +1 card_uses)
        // 2: #23 Trouble
        let mut c778 = make_card(0, 778, 777, "Kimegao+", 0);
        c778.card_type = CardType::Active;
        c778.cost_var = CostVar::Cost;
        c778.cost_amount = 10;
        c778.tags.is_kimegao_burst = true;
        c778.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 200.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        let mut c299 = make_card(1, 299, 298, "Otomegokoro+", 1);
        c299.card_type = CardType::Mental;
        c299.cost_var = CostVar::Cost;
        c299.cost_amount = 4;
        c299.tags.has_unconditional_card_uses_gain = true;
        c299.action_blocks = vec![BlockIR {
            actions: vec![
                ActionIR::AddCardUses {
                    rhs: ExprIR::Num { value: 1.0 },
                },
                ActionIR::AssignBuff {
                    key: BuffKey::GoodImpressionTurns,
                    assign_op: crate::ir::AssignOp::AddAssign,
                    rhs: ExprIR::Num { value: 5.0 },
                },
            ],
            ..Default::default()
        }];

        let mut c23 = make_card(2, 23, 23, "Trouble23", 2);
        c23.card_type = CardType::Trouble;
        c23.rarity = Rarity::T;
        c23.tags.is_trouble = true;

        // Also test buff-cost starvation on Motivation cards
        let mut c_act_mot = make_card(3, 801, 801, "MotActive", 3);
        c_act_mot.card_type = CardType::Active;
        c_act_mot.cost_var = CostVar::Motivation;
        c_act_mot.cost_amount = 8;

        let mut c_men_mot = make_card(4, 802, 802, "MotMental", 4);
        c_men_mot.card_type = CardType::Mental;
        c_men_mot.cost_var = CostVar::Motivation;
        c_men_mot.cost_amount = 5;
        c_men_mot.tags.has_unconditional_card_uses_gain = true;
        c_men_mot.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AddCardUses {
                rhs: ExprIR::Num { value: 1.0 },
            }],
            ..Default::default()
        }];

        let mut ir = make_ir(
            Plan::Logic,
            vec![c778, c299, c23, c_act_mot, c_men_mot],
            vec![],
            vec![],
            vec![
                CardSlotIR { action_id: 0, card_id: 778, free_extra_use: false, exiles_trouble: false, label: "#778".into() },
                CardSlotIR { action_id: 1, card_id: 299, free_extra_use: false, exiles_trouble: false, label: "#299".into() },
                CardSlotIR { action_id: 2, card_id: 23, free_extra_use: false, exiles_trouble: false, label: "#23".into() },
                CardSlotIR { action_id: 3, card_id: 801, free_extra_use: false, exiles_trouble: false, label: "#801".into() },
                CardSlotIR { action_id: 4, card_id: 802, free_extra_use: false, exiles_trouble: false, label: "#802".into() },
            ],
            vec![],
            5,
        );
        ir.battle.prune_dominated_free_actions = true;
        let ir = Arc::new(ir);
        let searcher = ISMCTSSearcherCore::new(Arc::clone(&ir), None);
        let cfg = ISMCTSConfigIR::default();

        let armed_d25_trigger = ActiveTriggerSnapshotIR {
            owner_uid: -1,
            counter_key: -1,
            p_item_id: None,
            phase: Phase::ActiveCardUsed,
            limit: Some(1),
            ttl: Some(1),
            delay: None,
            group: 0,
            triggers_count: 0,
            is_passive_card_effect: false,
            is_card_reservation: false,
            grants_double_card_effect: true,
            counts_in_dsl_rem_obs: false,
            is_hardcoded_p_item_priority: false,
            block: BlockIR::default(),
        };

        // Case A: Armed #25, rem=3, card_uses_remaining=1, HP=32, G=18, DoubleCostTurns=1
        // #299 costs 8 (leaves G=10, HP=32, pool=42 >= 20 for #778) -> narrow to [#299 (action 1)]
        let mut snap = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 0, growth: HashMap::new() }, // #778
                CardInstanceSnapshotIR { uid: 2, def_id: 1, growth: HashMap::new() }, // #299
                CardInstanceSnapshotIR { uid: 3, def_id: 2, growth: HashMap::new() }, // #23
            ],
            vec![1, 2, 3],
            vec![],
            vec![],
            vec![],
            vec![],
            ir.battle.turn_schedule.clone(),
        );
        snap.turn = 3;
        snap.turns_remaining = 3;
        snap.card_uses_remaining = 1;
        snap.stamina = 32;
        snap.genki = 18;
        snap.buffs.insert("doubleCostTurns".into(), 1);
        snap.triggers.push(armed_d25_trigger.clone());

        let mut sim_a = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap).unwrap();
        assert!(sim_a.has_armed_active_retrigger(true));
        assert!(sim_a.can_play_free_mental_before_armed_active(2, &[1]));

        let mut env_mask = vec![false; ir.codec.num_actions];
        let mut env_map = vec![None; ir.codec.num_actions];
        legal_mask_and_map_for_sim(&mut sim_a, true, &mut env_mask, &mut env_map);
        let env_legal_a: Vec<usize> = (0..ir.codec.num_actions).filter(|&a| env_mask[a]).collect();
        assert_eq!(env_legal_a, vec![1], "env should narrow to #299 first when card_uses_remaining==1");

        let insp_a = searcher
            .inspect_root_and_priors(&mut sim_a, &cfg, None)
            .unwrap();
        assert_eq!(insp_a.root_legal, vec![1], "ISMCTS should narrow to #299 first when card_uses_remaining==1");

        // After playing #299, card_uses_remaining==1, #25 still armed, #778 playable next!
        sim_a.play_card(1);
        assert_eq!(sim_a.card_uses_remaining, 1);
        assert!(sim_a.has_armed_active_retrigger(true));
        assert!(sim_a.can_play_card(1));
        legal_mask_and_map_for_sim(&mut sim_a, true, &mut env_mask, &mut env_map);
        let env_legal_after: Vec<usize> = (0..ir.codec.num_actions).filter(|&a| env_mask[a]).collect();
        assert_eq!(env_legal_after, vec![0], "after #299 resolves, #778 should be narrowed target");

        // Case B: card_uses_remaining == 2 (no unused memory extra-use) -> keep {#778 (0), #299 (1)}
        let mut snap_b = snap.clone();
        snap_b.card_uses_remaining = 2;
        let mut sim_b = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap_b).unwrap();
        legal_mask_and_map_for_sim(&mut sim_b, true, &mut env_mask, &mut env_map);
        let env_legal_b: Vec<usize> = (0..ir.codec.num_actions).filter(|&a| env_mask[a]).collect();
        assert_eq!(env_legal_b, vec![0, 1]);
        let insp_b = searcher
            .inspect_root_and_priors(&mut sim_b, &cfg, None)
            .unwrap();
        assert_eq!(insp_b.root_legal, vec![0, 1]);

        // Case C: Starvation guard: HP=12, G=10 (pool=22 >= 20 for #778, but #299 costs 8 -> post pool=14 < 20)
        // Must NOT pick Mental #299; must narrow to [#778 (action 0)]!
        let mut snap_starve = snap.clone();
        snap_starve.stamina = 12;
        snap_starve.genki = 10;
        let mut sim_starve = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap_starve).unwrap();
        assert!(sim_starve.can_play_card(1));
        assert!(sim_starve.can_play_card(2));
        assert!(
            !sim_starve.can_play_free_mental_before_armed_active(2, &[1]),
            "starvation guard must reject Mental when #778 becomes unaffordable"
        );
        legal_mask_and_map_for_sim(&mut sim_starve, true, &mut env_mask, &mut env_map);
        let env_legal_s: Vec<usize> = (0..ir.codec.num_actions).filter(|&a| env_mask[a]).collect();
        assert_eq!(env_legal_s, vec![0], "env starvation guard must keep #778 only");
        let insp_s = searcher
            .inspect_root_and_priors(&mut sim_starve, &cfg, None)
            .unwrap();
        assert_eq!(insp_s.root_legal, vec![0], "ISMCTS starvation guard must keep #778 only");

        // Case D: Buff-cost starvation guard (Motivation: Mental costs 5, Active costs 8)
        let mut snap_mot = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 3, growth: HashMap::new() }, // #801 MotActive (cost 8)
                CardInstanceSnapshotIR { uid: 2, def_id: 4, growth: HashMap::new() }, // #802 MotMental (cost 5)
            ],
            vec![1, 2],
            vec![],
            vec![],
            vec![],
            vec![],
            ir.battle.turn_schedule.clone(),
        );
        snap_mot.turn = 3;
        snap_mot.turns_remaining = 3;
        snap_mot.triggers.push(armed_d25_trigger);
        snap_mot.buffs.insert("motivation".into(), 10); // 10 - 5 = 5 < 8 => starve!
        let sim_mot_starve = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap_mot).unwrap();
        assert!(!sim_mot_starve.can_play_free_mental_before_armed_active(2, &[1]));

        snap_mot.buffs.insert("motivation".into(), 13); // 13 - 5 = 8 >= 8 => affordable!
        let sim_mot_ok = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap_mot).unwrap();
        assert!(sim_mot_ok.can_play_free_mental_before_armed_active(2, &[1]));
    }

    #[test]
    fn test_free_trouble_generator_precedes_deck_trouble_exiler_when_deck_clear() {
        // Case A/B/C cards:
        // 0: #711 (Active, cost=2, free extra use, generates trouble #23)
        // 1: #297 (Mental, stamina=4, free extra use, memory exiles_trouble_on_play=true)
        // 2: #100 (Mental filler)
        // 3: #23  (Trouble)
        let mut c711 = make_card(0, 711, 710, "Boukenshin+", 0);
        c711.card_type = CardType::Active;
        c711.cost_var = CostVar::Cost;
        c711.cost_amount = 2;
        c711.tags.generates_trouble = true;
        c711.tags.has_unconditional_card_uses_gain = true;
        c711.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AddCardUses {
                rhs: ExprIR::Num { value: 1.0 },
            }],
            ..Default::default()
        }];

        let mut c297 = make_card(1, 297, 296, "Tomerarenai+", 1);
        c297.card_type = CardType::Mental;
        c297.cost_var = CostVar::Stamina;
        c297.cost_amount = 4;
        c297.exiles_trouble_on_play = true;
        c297.tags.has_unconditional_card_uses_gain = true;
        c297.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AddCardUses {
                rhs: ExprIR::Num { value: 1.0 },
            }],
            ..Default::default()
        }];

        let mut c100 = make_card(2, 100, 100, "Filler", 2);
        c100.card_type = CardType::Mental;
        c100.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 20.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        let mut c23 = make_card(3, 23, 23, "Nemuke", 3);
        c23.card_type = CardType::Trouble;
        c23.rarity = Rarity::T;
        c23.tags.is_trouble = true;

        let mut ir = make_ir(
            Plan::Logic,
            vec![c711, c297, c100, c23.clone()],
            vec![],
            vec![],
            vec![
                CardSlotIR {
                    action_id: 0,
                    card_id: 711,
                    free_extra_use: false,
                    exiles_trouble: false,
                    label: "#711".into(),
                },
                CardSlotIR {
                    action_id: 1,
                    card_id: 297,
                    free_extra_use: false,
                    exiles_trouble: true,
                    label: "#297".into(),
                },
                CardSlotIR {
                    action_id: 2,
                    card_id: 100,
                    free_extra_use: false,
                    exiles_trouble: false,
                    label: "#100".into(),
                },
                CardSlotIR {
                    action_id: 3,
                    card_id: 23,
                    free_extra_use: false,
                    exiles_trouble: false,
                    label: "#23".into(),
                },
            ],
            vec![],
            4,
        );
        ir.battle.prune_dominated_free_actions = true;
        let ir = Arc::new(ir);
        let searcher = ISMCTSSearcherCore::new(Arc::clone(&ir), None);
        let cfg = ISMCTSConfigIR::default();
        let mut env_mask = vec![false; ir.codec.num_actions];
        let mut env_map = vec![None; ir.codec.num_actions];

        // Case A: 0 troubles in draw/discard -> #711 first, #297 deferred
        let mut snap_a = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 0, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 2, def_id: 1, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 3, def_id: 2, growth: HashMap::new() },
            ],
            vec![1, 2, 3],
            vec![],
            vec![],
            vec![],
            vec![],
            ir.battle.turn_schedule.clone(),
        );
        snap_a.stamina = 20;
        snap_a.genki = 5;
        snap_a.turn = 2;
        snap_a.turns_remaining = 4;
        let mut sim_a = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap_a).unwrap();
        assert!(sim_a.is_free_trouble_gen_paired_with_free_exiler(1, None));
        assert!(sim_a.should_defer_exiler_for_free_trouble_generator(2, None));
        legal_mask_and_map_for_sim(&mut sim_a, true, &mut env_mask, &mut env_map);
        let env_legal_a: Vec<usize> = (0..ir.codec.num_actions).filter(|&a| env_mask[a]).collect();
        assert_eq!(env_legal_a, vec![0], "env must narrow to #711 before deferred #297");
        let insp_a = searcher.inspect_root_and_priors(&mut sim_a, &cfg, None).unwrap();
        assert_eq!(insp_a.root_legal, vec![0], "ISMCTS must narrow to #711 before deferred #297");

        // Case B: 1 #23 trouble already in draw_pile -> #297 exiles first, #711 not paired
        let mut snap_b = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 0, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 2, def_id: 1, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 3, def_id: 2, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 4, def_id: 3, growth: HashMap::new() },
            ],
            vec![1, 2, 3],
            vec![4],
            vec![],
            vec![],
            vec![],
            ir.battle.turn_schedule.clone(),
        );
        snap_b.stamina = 20;
        snap_b.genki = 5;
        snap_b.turn = 2;
        snap_b.turns_remaining = 4;
        let mut sim_b = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap_b).unwrap();
        assert!(!sim_b.should_defer_exiler_for_free_trouble_generator(2, None));
        assert!(!sim_b.is_free_trouble_gen_paired_with_free_exiler(1, None));
        let insp_b = searcher.inspect_root_and_priors(&mut sim_b, &cfg, None).unwrap();
        assert_eq!(insp_b.root_legal, vec![1], "ISMCTS must exile existing draw_pile trouble with #297 first");

        // Case C: HP starvation guard (stamina=5, genki=0, turns_remaining=4):
        // #711 (cost=2 -> stamina=3) followed by #297 (stamina=4) is unaffordable -> must NOT pair or defer
        let mut snap_c = snap_a.clone();
        snap_c.stamina = 5;
        snap_c.genki = 0;
        let sim_c = BattleSim::from_state_snapshot(Arc::clone(&ir), &snap_c).unwrap();
        assert!(!sim_c.can_pair_free_trouble_gen_with_exiler(1, 2, true));
        assert!(!sim_c.should_defer_exiler_for_free_trouble_generator(2, None));

        // Case D: #713 (+6 motivation) unlocks #299[mem:exile] (motivation cost=3) starting from motivation=0
        let mut c713 = make_card(0, 713, 712, "Kimagure+", 0);
        c713.card_type = CardType::Mental;
        c713.cost_var = CostVar::Cost;
        c713.cost_amount = 1;
        c713.tags.generates_trouble = true;
        c713.tags.has_unconditional_card_uses_gain = true;
        c713.action_blocks = vec![BlockIR {
            actions: vec![
                ActionIR::AssignBuff {
                    key: BuffKey::Motivation,
                    assign_op: crate::ir::AssignOp::AddAssign,
                    rhs: ExprIR::Num { value: 6.0 },
                },
                ActionIR::AddCardUses {
                    rhs: ExprIR::Num { value: 1.0 },
                },
            ],
            ..Default::default()
        }];

        let mut c299 = make_card(1, 299, 298, "Otomegokoro+", 1);
        c299.card_type = CardType::Mental;
        c299.cost_var = CostVar::Motivation;
        c299.cost_amount = 3;
        c299.exiles_trouble_on_play = true;
        c299.tags.has_unconditional_card_uses_gain = true;
        c299.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AddCardUses {
                rhs: ExprIR::Num { value: 1.0 },
            }],
            ..Default::default()
        }];

        let mut ir_d = make_ir(
            Plan::Logic,
            vec![c713, c299, c23],
            vec![],
            vec![],
            vec![
                CardSlotIR {
                    action_id: 0,
                    card_id: 713,
                    free_extra_use: false,
                    exiles_trouble: false,
                    label: "#713".into(),
                },
                CardSlotIR {
                    action_id: 1,
                    card_id: 299,
                    free_extra_use: false,
                    exiles_trouble: true,
                    label: "#299".into(),
                },
                CardSlotIR {
                    action_id: 2,
                    card_id: 23,
                    free_extra_use: false,
                    exiles_trouble: false,
                    label: "#23".into(),
                },
            ],
            vec![],
            3,
        );
        ir_d.battle.prune_dominated_free_actions = true;
        let ir_d = Arc::new(ir_d);
        let searcher_d = ISMCTSSearcherCore::new(Arc::clone(&ir_d), None);

        let mut snap_d = make_base_snapshot(
            vec![
                CardInstanceSnapshotIR { uid: 1, def_id: 0, growth: HashMap::new() },
                CardInstanceSnapshotIR { uid: 2, def_id: 1, growth: HashMap::new() },
            ],
            vec![1, 2],
            vec![],
            vec![],
            vec![],
            vec![],
            ir_d.battle.turn_schedule.clone(),
        );
        snap_d.stamina = 20;
        snap_d.turn = 2;
        snap_d.turns_remaining = 4;
        let mut sim_d = BattleSim::from_state_snapshot(Arc::clone(&ir_d), &snap_d).unwrap();
        assert!(sim_d.can_pair_free_trouble_gen_with_exiler(1, 2, true));
        let insp_d = searcher_d.inspect_root_and_priors(&mut sim_d, &cfg, None).unwrap();
        assert_eq!(insp_d.root_legal, vec![0], "#713 must be prioritized to unlock and feed #299");
    }
}
