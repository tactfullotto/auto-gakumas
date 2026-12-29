//! Canonical action codec, 162-scalar + zone feature encoder, and RL environment
//! matching `demo/sim/rl_env.py` 1:1.

use std::collections::HashSet;
use std::sync::Arc;

use crate::ir::{
    BuffKey, CardIR, CardType, CompiledIR, Phase, Plan, Rarity, SimStateSnapshotIR, TurnSpecIR,
};
use crate::ppo::{PpoEnv, StepOutcome};
use crate::sim::{BattleSim, Metamorphosis, MotivationEconomy, SimAction, MAX_HAND_SIZE};

pub const SCALAR_DIMS: usize = 162;

pub fn card_slot_index_for_ir(ir: &CompiledIR, cfg: &CardIR) -> i32 {
    if cfg.slot_id >= 0 {
        return cfg.slot_id;
    }
    let dyn_slots = &ir.codec.dynamic_card_slots;
    if dyn_slots.len() >= 5 {
        if cfg.tags.has_unconditional_card_uses_gain
            || !cfg.tags.cond_card_uses_blocks.is_empty()
            || cfg.free_extra_use_first_play
        {
            return dyn_slots[0] as i32;
        }
        if cfg.card_type == CardType::Mental {
            return dyn_slots[1] as i32;
        }
        if cfg.card_type == CardType::Active {
            return if cfg.limit_count == Some(1) {
                dyn_slots[3] as i32
            } else {
                dyn_slots[2] as i32
            };
        }
        return dyn_slots[4] as i32;
    }
    -1
}

pub fn legal_mask_and_map_for_sim(
    sim: &mut BattleSim,
    prune_dominated: bool,
    mask_out: &mut [bool],
    map_out: &mut [Option<SimAction>],
) {
    let mut hp_buf = [false; MAX_HAND_SIZE];
    let hlen = sim.hand.len();
    if hlen <= MAX_HAND_SIZE {
        for (i, &u) in sim.hand.iter().enumerate() {
            hp_buf[i] = sim.can_play_card(u);
        }
        compute_legal_mask_and_map_for_sim(sim, &hp_buf[..hlen], prune_dominated, mask_out, map_out);
    } else {
        let hp: Vec<bool> = sim.hand.iter().map(|&u| sim.can_play_card(u)).collect();
        compute_legal_mask_and_map_for_sim(sim, &hp, prune_dominated, mask_out, map_out);
    }
}

pub fn encode_sim_obs(sim: &BattleSim, obs: &mut [f64]) {
    let econ = sim.active_motivation_economy();
    let mut hp_buf = [false; MAX_HAND_SIZE];
    let hlen = sim.hand.len();
    if hlen <= MAX_HAND_SIZE {
        for (i, &u) in sim.hand.iter().enumerate() {
            hp_buf[i] = sim.can_play_card(u);
        }
        encode_obs_for_sim(sim, &hp_buf[..hlen], econ, obs);
    } else {
        let hp: Vec<bool> = sim.hand.iter().map(|&u| sim.can_play_card(u)).collect();
        encode_obs_for_sim(sim, &hp, econ, obs);
    }
}

#[derive(Clone, Debug)]
pub struct EnvStepInfo {
    pub score: i64,
    pub turn: i32,
    pub mot_shaping: f64,
    pub motivation: i64,
    pub unplayable_mot_in_hand: i32,
}

pub struct RustBattleEnvCore {
    pub ir: Arc<CompiledIR>,
    pub sim: BattleSim,
    pub prev_mot_potential: f64,
    pub last_obs: Vec<f64>,
    pub last_mask: Vec<bool>,
    pub last_action_map: Vec<Option<SimAction>>,
}

impl RustBattleEnvCore {
    pub fn new(ir: Arc<CompiledIR>) -> Self {
        let obs_dim = ir.features.obs_dim;
        let num_actions = ir.codec.num_actions;
        let sim = BattleSim::new(Arc::clone(&ir), 0);
        let mut env = Self {
            ir,
            sim,
            prev_mot_potential: 0.0,
            last_obs: vec![0.0; obs_dim],
            last_mask: vec![false; num_actions],
            last_action_map: vec![None; num_actions],
        };
        env.refresh_obs_and_mask(true);
        env
    }

    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.ir.features.obs_dim
    }

    #[inline]
    pub fn num_actions(&self) -> usize {
        self.ir.codec.num_actions
    }

    pub fn reset_env(&mut self, seed: i64) {
        self.sim.reset(seed);
        self.refresh_obs_and_mask(true);
    }

    pub fn reset_env_deterministic(
        &mut self,
        seed: i64,
        draw_pile_def_ids: &[usize],
        turn_schedule: Vec<TurnSpecIR>,
    ) {
        self.sim
            .reset_deterministic(seed, draw_pile_def_ids, turn_schedule);
        self.refresh_obs_and_mask(true);
    }

    pub fn set_forced_random_card_def_ids(&mut self, def_ids: Vec<usize>) {
        self.sim.set_forced_random_card_def_ids(def_ids);
    }

    pub fn load_state_snapshot(&mut self, snap: &SimStateSnapshotIR) -> Result<(), String> {
        let sim = BattleSim::from_state_snapshot(Arc::clone(&self.ir), snap)?;
        self.ir = Arc::clone(&sim.ir);
        self.sim = sim;
        self.refresh_obs_and_mask(true);
        Ok(())
    }

    pub fn determinize_in_place(&mut self, seed: i64) {
        self.sim = self.sim.determinize_with_seed(seed as u64);
        self.refresh_obs_and_mask(true);
    }

    fn motivation_potential(&self, econ: MotivationEconomy) -> f64 {
        let w = self.ir.battle.motivation_cost_weight;
        if w <= 0.0 || self.sim.turns_remaining <= 0 {
            return 0.0;
        }
        if econ.spenders_total_cost <= 0 {
            return 0.0;
        }
        let rem_t = (self.sim.turns_remaining as f64).min(8.0);
        let target_mot = (2.5 + 0.75 * rem_t).min(10.0);
        let mot_eff = (self.sim.buffs[BuffKey::Motivation.idx()] as f64)
            + (if self.sim.has_motivation_engine() {
                4.0
            } else {
                0.0
            });
        let deficit_frac = (mot_eff / target_mot.max(1.0)).min(1.0) - 1.0;
        let brick_pen = -0.25 * (econ.unplayable_mot_in_hand.min(2) as f64);
        w * (rem_t / 8.0) * (deficit_frac + brick_pen)
    }

    fn compute_legal_mask_and_map(
        &mut self,
        hand_playable: &[bool],
        prune_dominated: bool,
        mask_out: &mut [bool],
        map_out: &mut [Option<SimAction>],
    ) {
        compute_legal_mask_and_map_for_sim(
            &mut self.sim,
            hand_playable,
            prune_dominated,
            mask_out,
            map_out,
        );
    }

    pub fn encode_obs(
        &self,
        hand_playable: &[bool],
        econ: MotivationEconomy,
        obs: &mut [f64],
    ) {
        encode_obs_for_sim(&self.sim, hand_playable, econ, obs);
    }
}

pub fn compute_legal_mask_and_map_for_sim(
    sim: &mut BattleSim,
    hand_playable: &[bool],
    prune_dominated: bool,
    mask_out: &mut [bool],
    map_out: &mut [Option<SimAction>],
) {
    mask_out.fill(false);
    map_out.fill(None);
    if sim.turns_remaining <= 0 {
        return;
    }

    let num_card_slots = sim.ir.codec.num_card_slots;
    let end_turn_id = sim.ir.codec.end_turn_action_id;
    let fin_window = sim.ir.battle.finisher_play_max_turns_remaining;

    // 1. Hand cards
    for (h_idx, &uid) in sim.hand.iter().enumerate() {
        if !hand_playable[h_idx] {
            continue;
        }
        let cfg = sim.card_def_by_uid(uid);
        let mut aid_i = card_slot_index_for_ir(&sim.ir, cfg);
        if aid_i >= 0 && (aid_i as usize) < num_card_slots {
            let mut aid = aid_i as usize;
            if let Some(SimAction::Card(existing_h)) = map_out[aid] {
                if sim.ir.codec.dynamic_card_slots.contains(&aid)
                    && sim.card_def_by_uid(sim.hand[existing_h]).card_id != cfg.card_id
                {
                    let dyn_s = &sim.ir.codec.dynamic_card_slots;
                    if dyn_s.len() >= 5 {
                        for &cand in &[dyn_s[4], dyn_s[0], dyn_s[1], dyn_s[2], dyn_s[3]] {
                            if map_out[cand].is_none() {
                                aid = cand;
                                break;
                            }
                        }
                    }
                }
            }
            aid_i = aid as i32;
        }
        if aid_i >= 0 && (aid_i as usize) < num_card_slots {
            let aid = aid_i as usize;
            if map_out[aid].is_none() {
                mask_out[aid] = true;
                map_out[aid] = Some(SimAction::Card(h_idx));
            }
        }
    }

    // 2. Drinks
    let mut has_813_for_drink: Option<bool> = None;
    let avail_drinks = sim.available_drinks.clone();
    for (d_idx, drink_def_id) in avail_drinks.into_iter().enumerate() {
        if !sim.can_use_drink(drink_def_id) {
            continue;
        }
        if prune_dominated {
            if has_813_for_drink.is_none() {
                has_813_for_drink = Some(
                    fin_window > 0
                        && sim.double_card_effect_cards == 0
                        && sim.has_unexhausted_card_family(813),
                );
            }
            if !sim.can_use_active_retrigger_drink_now(drink_def_id)
                || sim.should_defer_drink_now(drink_def_id, fin_window, has_813_for_drink)
            {
                continue;
            }
        }
        let aid = sim.ir.battle.drink_defs[drink_def_id].action_id;
        if aid < mask_out.len() && map_out[aid].is_none() {
            mask_out[aid] = true;
            map_out[aid] = Some(SimAction::Drink(d_idx));
        }
    }

    // 3. End Turn (forbid blank skip when playable trouble exile is mandatory)
    let has_playable_trouble = map_out.iter().any(|opt| {
        matches!(opt, Some(SimAction::Card(h_idx)) if sim.card_def_by_uid(sim.hand[*h_idx]).tags.is_trouble)
    });
    if !(has_playable_trouble && sim.is_trouble_exile_mandatory()) {
        mask_out[end_turn_id] = true;
        map_out[end_turn_id] = Some(SimAction::EndTurn);
    }

    if !prune_dominated {
        return;
    }

    // 4. Dominated pruning rules
    let eff_rem = sim.effective_turns_remaining();
    let plan = sim.ir.battle.plan;

    // 4a. Early auto-play permanent passive drinks (#20/#23/#24)
    let mut min_early_drink: Option<usize> = None;
    for (aid, opt) in map_out.iter().enumerate() {
        if let Some(SimAction::Drink(d_idx)) = *opt {
            let ddef = &sim.ir.battle.drink_defs[sim.available_drinks[d_idx]];
            if ddef.tags.is_early_auto_play && eff_rem >= ddef.tags.early_auto_play_min_rem {
                min_early_drink = Some(match min_early_drink {
                    None => aid,
                    Some(cur) => cur.min(aid),
                });
            }
        }
    }
    if let Some(only_aid) = min_early_drink {
        let kept = map_out[only_aid];
        mask_out.fill(false);
        map_out.fill(None);
        mask_out[only_aid] = true;
        map_out[only_aid] = kept;
        return;
    }

    // 4b. Finisher / burst hold pruning
    let has_813 = plan == Plan::Sense && sim.has_unexhausted_card_family(813);
    let has_zeroing = sim.has_unexhausted_zeroing_finisher();
    let has_kimegao = sim.has_unexhausted_kimegao_card();
    let has_senobi = sim.has_unexhausted_senobi_card();
    let mut held_aids: Vec<usize> = Vec::new();
    let mut total_legal = 0usize;
    for (aid, opt) in map_out.iter().enumerate() {
        let Some(act) = *opt else { continue };
        total_legal += 1;
        let hold = match act {
            SimAction::Card(h_idx) => {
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
            SimAction::Drink(d_idx) => {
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
            SimAction::EndTurn => false,
        };
        if hold {
            held_aids.push(aid);
        }
    }
    if !held_aids.is_empty() && held_aids.len() < total_legal {
        for aid in held_aids {
            mask_out[aid] = false;
            map_out[aid] = None;
        }
    }

    // 4c. Forbid wasting armed 2x on resource-zeroing finisher / dead senobi
    if sim.double_card_effect_cards > 0 || sim.has_armed_active_retrigger(true) {
        let other_2x_targets = map_out.iter().any(|opt| {
            if let Some(SimAction::Card(h_idx)) = *opt {
                let c = sim.card_def_by_uid(sim.hand[h_idx]);
                !c.tags.is_trouble
                    && !c.tags.is_resource_zeroing_finisher
                    && c.rarity != Rarity::L
                    && (sim.double_card_effect_cards > 0 || c.card_type == CardType::Active)
            } else {
                false
            }
        });
        let mut forbid_aids: Vec<usize> = Vec::new();
        let mut cur_legal = 0usize;
        for (aid, opt) in map_out.iter().enumerate() {
            let Some(act) = *opt else { continue };
            cur_legal += 1;
            if let SimAction::Card(h_idx) = act {
                let cfg = sim.card_def_by_uid(sim.hand[h_idx]);
                if sim.should_forbid_double_on_card(cfg, other_2x_targets) {
                    forbid_aids.push(aid);
                }
            }
        }
        if !forbid_aids.is_empty() && forbid_aids.len() < cur_legal {
            for aid in forbid_aids {
                mask_out[aid] = false;
                map_out[aid] = None;
            }
        }
    }

    // 4d. Plan-specific armed/combo narrowing
    let early_ret = narrow_armed_or_combo_for_sim(sim, mask_out, map_out, fin_window, end_turn_id);
    if early_ret {
        return;
    }

    // 4e. Defer deck/discard trouble-exilers behind paired free trouble-generators,
    //     then apply dominating free-card narrowing.
    let mut legal_h = vec![false; sim.hand.len()];
    for opt in map_out.iter() {
        if let Some(SimAction::Card(h_idx)) = *opt {
            if h_idx < legal_h.len() {
                legal_h[h_idx] = true;
            }
        }
    }
    let mut deferred_aids: Vec<usize> = Vec::new();
    let mut cur_legal_e = 0usize;
    for (aid, opt) in map_out.iter().enumerate() {
        let Some(act) = *opt else { continue };
        cur_legal_e += 1;
        if let SimAction::Card(h_idx) = act {
            if h_idx < sim.hand.len()
                && sim.should_defer_exiler_for_free_trouble_generator(
                    sim.hand[h_idx],
                    Some(&legal_h),
                )
            {
                deferred_aids.push(aid);
            }
        }
    }
    if !deferred_aids.is_empty() && deferred_aids.len() < cur_legal_e {
        for aid in deferred_aids {
            mask_out[aid] = false;
            map_out[aid] = None;
        }
    }

    let mut dom_aids: Vec<usize> = Vec::new();
    if sim.card_uses_remaining == 1 {
        for (aid, opt) in map_out.iter().enumerate() {
            if let Some(SimAction::Card(h_idx)) = *opt {
                if sim.is_safe_dominating_free_card(sim.hand[h_idx], Some(true)) {
                    dom_aids.push(aid);
                }
            }
        }
    } else {
        let mut has_trigger = false;
        for opt in map_out.iter() {
            if let Some(SimAction::Card(h_idx)) = *opt {
                let uid = sim.hand[h_idx];
                if (sim.has_unused_memory_extra_use(uid)
                    || sim.is_free_trouble_gen_paired_with_free_exiler(uid, None)
                    || (!sim.should_preserve_active_troubles()
                        && sim.can_exile_deck_or_discard_trouble_on_play(uid, None)))
                    && sim.is_safe_dominating_free_card(uid, Some(true))
                {
                    has_trigger = true;
                    break;
                }
            }
        }
        if has_trigger {
            for (aid, opt) in map_out.iter().enumerate() {
                if let Some(SimAction::Card(h_idx)) = *opt {
                    if sim.is_safe_dominating_free_card(sim.hand[h_idx], Some(true)) {
                        dom_aids.push(aid);
                    }
                }
            }
        }
    }
    if !dom_aids.is_empty() {
        for aid in 0..mask_out.len() {
            let keep = match map_out[aid] {
                Some(SimAction::Drink(_)) => true,
                Some(SimAction::Card(_)) => dom_aids.contains(&aid),
                _ => false,
            };
            if !keep {
                mask_out[aid] = false;
                map_out[aid] = None;
            }
        }
    }

    // 4f. Blank END_TURN pruning
    let legal_cnt = mask_out.iter().filter(|&&b| b).count();
    if mask_out[end_turn_id] && legal_cnt > 1 {
        let mut has_non_trouble = false;
        let mut has_trouble = false;
        for opt in map_out.iter() {
            if let Some(SimAction::Card(h_idx)) = *opt {
                if sim.card_def_by_uid(sim.hand[h_idx]).tags.is_trouble {
                    has_trouble = true;
                } else {
                    has_non_trouble = true;
                }
            }
        }
        if sim.should_prune_blank_end_turn(has_non_trouble, has_trouble) {
            mask_out[end_turn_id] = false;
            map_out[end_turn_id] = None;
        }
    }
}

fn narrow_armed_or_combo_for_sim(
    sim: &mut BattleSim,
    mask_out: &mut [bool],
    map_out: &mut [Option<SimAction>],
    fin_window: i32,
    end_turn_id: usize,
) -> bool {
    match sim.ir.battle.plan {
        Plan::Sense => {
            if sim.double_card_effect_cards <= 0 {
                return false;
            }
            let fin_aids: Vec<usize> = map_out
                .iter()
                .enumerate()
                .filter_map(|(aid, opt)| match *opt {
                    Some(SimAction::Card(h_idx))
                        if sim
                            .card_def_by_uid(sim.hand[h_idx])
                            .tags
                            .is_late_scaling_finisher =>
                    {
                        Some(aid)
                    }
                    _ => None,
                })
                .collect();
            if !fin_aids.is_empty() {
                for aid in 0..mask_out.len() {
                    let keep =
                        fin_aids.contains(&aid) || matches!(map_out[aid], Some(SimAction::Drink(_)));
                    if !keep {
                        mask_out[aid] = false;
                        map_out[aid] = None;
                    }
                }
                return true;
            }
            let tutor_aids: Vec<usize> = map_out
                .iter()
                .enumerate()
                .filter_map(|(aid, opt)| match *opt {
                    Some(SimAction::Drink(d_idx))
                        if sim.drink_def(sim.available_drinks[d_idx]).tags.is_tutor =>
                    {
                        Some(aid)
                    }
                    _ => None,
                })
                .collect();
            if !tutor_aids.is_empty()
                && sim.hand.len() < MAX_HAND_SIZE
                && sim
                    .draw_pile
                    .iter()
                    .chain(sim.discard_pile.iter())
                    .any(|&u| sim.card_def_by_uid(u).base_id == 813)
            {
                for aid in 0..mask_out.len() {
                    let keep = tutor_aids.contains(&aid)
                        || matches!(map_out[aid], Some(SimAction::Drink(d_idx)) if sim.drink_def(sim.available_drinks[d_idx]).tags.is_score_buff);
                    if !keep {
                        mask_out[aid] = false;
                        map_out[aid] = None;
                    }
                }
                return true;
            }
            let eff_rem = sim.effective_turns_remaining();
            if eff_rem > 1
                && eff_rem <= fin_window.max(2)
                && sim.draw_pile.len() <= 3
                && sim
                    .draw_pile
                    .iter()
                    .any(|&u| sim.card_def_by_uid(u).base_id == 813)
                && mask_out[end_turn_id]
            {
                for aid in 0..mask_out.len() {
                    let keep =
                        aid == end_turn_id || matches!(map_out[aid], Some(SimAction::Drink(_)));
                    if !keep {
                        mask_out[aid] = false;
                        map_out[aid] = None;
                    }
                }
                return true;
            }
            false
        }
        Plan::Logic => {
            if sim.has_armed_active_retrigger(true) {
                let mut active_aids: Vec<usize> = map_out
                    .iter()
                    .enumerate()
                    .filter_map(|(aid, opt)| match *opt {
                        Some(SimAction::Card(h_idx)) => {
                            let c = sim.card_def_by_uid(sim.hand[h_idx]);
                            if c.card_type == CardType::Active
                                && c.rarity != Rarity::L
                                && !c.tags.is_resource_zeroing_finisher
                            {
                                Some(aid)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    })
                    .collect();
                if !active_aids.is_empty() {
                    let rem = sim.effective_turns_remaining();
                    let sn_min = sim.ir.battle.senobi_play_min_turns_remaining;
                    let km_max = sim.ir.battle.kimegao_play_max_turns_remaining;
                    if rem < sn_min {
                        let non_dead: Vec<usize> = active_aids
                            .iter()
                            .copied()
                            .filter(|&aid| match map_out[aid] {
                                Some(SimAction::Card(h_idx)) => {
                                    !sim.card_def_by_uid(sim.hand[h_idx])
                                        .tags
                                        .is_senobi_delayed_burst
                                }
                                _ => false,
                            })
                            .collect();
                        if !non_dead.is_empty() {
                            active_aids = non_dead;
                        }
                    }
                    let senobi_live = rem >= sn_min && !sim.should_hold_senobi_now();
                    let burst_hits: Vec<usize> = active_aids
                        .iter()
                        .copied()
                        .filter(|&aid| match map_out[aid] {
                            Some(SimAction::Card(h_idx)) => {
                                let c = sim.card_def_by_uid(sim.hand[h_idx]);
                                (rem <= km_max && c.tags.is_kimegao_burst)
                                    || (senobi_live && c.tags.is_senobi_delayed_burst)
                            }
                            _ => false,
                        })
                        .collect();
                    let chosen_active = if burst_hits.is_empty() {
                        active_aids
                    } else {
                        burst_hits
                    };
                    let active_target_uids: Vec<i64> = chosen_active
                        .iter()
                        .filter_map(|&aid| match map_out[aid] {
                            Some(SimAction::Card(h_idx)) => Some(sim.hand[h_idx]),
                            _ => None,
                        })
                        .collect();
                    let safe_mental: Vec<usize> = map_out
                        .iter()
                        .enumerate()
                        .filter_map(|(aid, opt)| match *opt {
                            Some(SimAction::Card(h_idx)) => {
                                let uid = sim.hand[h_idx];
                                if sim.can_play_free_mental_before_armed_active(
                                    uid,
                                    &active_target_uids,
                                ) {
                                    Some(aid)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        })
                        .collect();
                    let chosen_cards: Vec<usize> = if !safe_mental.is_empty() {
                        let force_mental = sim.card_uses_remaining == 1
                            || safe_mental.iter().any(|&aid| match map_out[aid] {
                                Some(SimAction::Card(h_idx)) => {
                                    sim.has_unused_memory_extra_use(sim.hand[h_idx])
                                }
                                _ => false,
                            });
                        if force_mental {
                            safe_mental
                        } else {
                            let mut combined = chosen_active;
                            for aid in safe_mental {
                                if !combined.contains(&aid) {
                                    combined.push(aid);
                                }
                            }
                            combined
                        }
                    } else {
                        chosen_active
                    };
                    for aid in 0..mask_out.len() {
                        let keep = chosen_cards.contains(&aid)
                            || matches!(map_out[aid], Some(SimAction::Drink(d_idx)) if !sim.drink_def(sim.available_drinks[d_idx]).tags.is_active_retrigger);
                        if !keep {
                            mask_out[aid] = false;
                            map_out[aid] = None;
                        }
                    }
                    return true;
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
                let mut d25_combo_aids: Vec<usize> = Vec::new();
                let mut km_ready = false;
                let mut sn_ready = false;
                for (aid, opt) in map_out.iter().enumerate() {
                    if let Some(SimAction::Drink(d_idx)) = *opt {
                        let ddid = sim.available_drinks[d_idx];
                        let km = sim.can_drink25_combo_kimegao_now(ddid);
                        let sn = sim.can_drink25_combo_senobi_now(ddid);
                        if km || sn {
                            d25_combo_aids.push(aid);
                            km_ready |= km;
                            sn_ready |= sn;
                        }
                    }
                }
                if !d25_combo_aids.is_empty() {
                    let cur_legal = mask_out.iter().filter(|&&b| b).count();
                    let naked_burst: Vec<usize> = map_out
                        .iter()
                        .enumerate()
                        .filter_map(|(aid, opt)| match *opt {
                            Some(SimAction::Card(h_idx)) => {
                                let c = sim.card_def_by_uid(sim.hand[h_idx]);
                                if (km_ready && c.tags.is_kimegao_burst)
                                    || (sn_ready && c.tags.is_senobi_delayed_burst)
                                {
                                    Some(aid)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        })
                        .collect();
                    if !naked_burst.is_empty() && naked_burst.len() < cur_legal {
                        for aid in naked_burst {
                            mask_out[aid] = false;
                            map_out[aid] = None;
                        }
                    }
                    let force_combo =
                        km_ready || (sn_ready && sim.should_force_drink25_senobi_combo_now());
                    if eff_rem >= 2 && force_combo {
                        let mut any_kept = false;
                        let mut keep_flags = vec![false; mask_out.len()];
                        for aid in 0..mask_out.len() {
                            let keep = match map_out[aid] {
                                Some(_) if d25_combo_aids.contains(&aid) => true,
                                Some(SimAction::Card(h_idx)) => {
                                    sim.is_safe_dominating_free_card(sim.hand[h_idx], Some(true))
                                }
                                Some(SimAction::Drink(d_idx)) => !sim
                                    .drink_def(sim.available_drinks[d_idx])
                                    .tags
                                    .is_active_retrigger,
                                _ => false,
                            };
                            keep_flags[aid] = keep;
                            any_kept |= keep;
                        }
                        if any_kept {
                            for aid in 0..mask_out.len() {
                                if !keep_flags[aid] {
                                    mask_out[aid] = false;
                                    map_out[aid] = None;
                                }
                            }
                            return true;
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

pub fn encode_obs_for_sim(
    sim: &BattleSim,
    hand_playable: &[bool],
    econ: MotivationEconomy,
    obs: &mut [f64],
) {
    obs.fill(0.0);
    let probes = &sim.ir.features.p_item_probes;
    let mut idx = 0usize;

        // 1. Turn & schedule lookahead (17 dims)
        let (cur_attr, cur_mult) = sim.current_turn_spec();
        let attr_l = cur_attr.to_ascii_lowercase();
        let sched = &sim.turn_schedule;
        let sched_len = sched.len();
        let cur_t_idx = (sim.turn - 1) as isize;
        let mut max_mult = sched
            .iter()
            .map(|s| s.multiplier)
            .fold(f64::NEG_INFINITY, f64::max);
        if !max_mult.is_finite() {
            max_mult = 40.0;
        }
        if max_mult <= 0.0 {
            max_mult = 1.0;
        }

        obs[idx] = (sim.turn as f64) / 13.0;
        obs[idx + 1] = (sim.turns_remaining as f64) / 13.0;
        obs[idx + 2] = (sim.turns_elapsed as f64) / 13.0;
        obs[idx + 3] = if sim.turns_remaining <= 1 { 1.0 } else { 0.0 };
        obs[idx + 4] = cur_mult / max_mult;
        obs[idx + 5] = if attr_l.starts_with("vo") { 1.0 } else { 0.0 };
        obs[idx + 6] = if attr_l.starts_with("da") { 1.0 } else { 0.0 };
        obs[idx + 7] = if attr_l.starts_with("vi") { 1.0 } else { 0.0 };
        for offset in 1..=3isize {
            if (offset as i32) < sim.turns_remaining && sched_len > 0 {
                let s_idx = (cur_t_idx + offset).clamp(0, (sched_len - 1) as isize) as usize;
                obs[idx + 7 + (offset as usize)] = sched[s_idx].multiplier / max_mult;
            }
        }
        obs[idx + 11] = (sim.card_uses_remaining as f64) / 4.0;
        obs[idx + 12] = (sim.turn_cards_used as f64) / 6.0;
        obs[idx + 13] = (sim.cards_used as f64) / 30.0;

        let mut rem_vo = 0i32;
        let mut rem_vi = 0i32;
        let mut rem_da = 0i32;
        if sched_len > 0 {
            let end_off = sim.turns_remaining.max(1) as isize;
            for offset in 1..end_off {
                let s_idx = (cur_t_idx + offset).clamp(0, (sched_len - 1) as isize) as usize;
                let r_attr = sched[s_idx].attribute.to_ascii_lowercase();
                if r_attr.starts_with("vo") {
                    rem_vo += 1;
                } else if r_attr.starts_with("vi") {
                    rem_vi += 1;
                } else if r_attr.starts_with("da") {
                    rem_da += 1;
                }
            }
        }
        obs[idx + 14] = (rem_vo as f64) / 6.0;
        obs[idx + 15] = (rem_vi as f64) / 3.0;
        obs[idx + 16] = (rem_da as f64) / 3.0;
        idx += 17;

        // 2. Resources, score & core buffs (22 dims)
        let gi = sim.buffs[BuffKey::GoodImpressionTurns.idx()];
        let mot = sim.buffs[BuffKey::Motivation.idx()];
        let ex_cnt = sim.exhaust_pile.len();
        let max_stam = sim.max_stamina.max(1);

        obs[idx] = (sim.stamina as f64) / (max_stam as f64);
        obs[idx + 1] = (sim.genki as f64) / 60.0;
        obs[idx + 2] = ((sim.score.max(0) as f64).ln_1p()) / 15.0;
        obs[idx + 3] = (sim.score as f64) / 1_000_000.0;
        obs[idx + 4] = (gi as f64) / 150.0;
        obs[idx + 5] = if gi >= 10 { 1.0 } else { 0.0 };
        obs[idx + 6] = if gi >= 15 { 1.0 } else { 0.0 };
        obs[idx + 7] = (mot as f64) / 40.0;
        obs[idx + 8] = if mot >= 3 { 1.0 } else { 0.0 };
        obs[idx + 9] = if mot >= 4 { 1.0 } else { 0.0 };
        obs[idx + 10] = (sim.buffs[BuffKey::HalfCostTurns.idx()] as f64) / 5.0;
        obs[idx + 11] = (sim.buffs[BuffKey::DoubleCostTurns.idx()] as f64) / 3.0;
        obs[idx + 12] = (sim.buffs[BuffKey::NullifyDebuff.idx()] as f64) / 2.0;
        obs[idx + 13] = sim.total_gi_effect_buff() / 5.0;
        obs[idx + 14] = sim.perm_gi_effect_buff / 3.0;
        obs[idx + 15] = sim.total_gi_gain_buff();
        obs[idx + 16] = sim.total_score_buff();
        obs[idx + 17] = (sim.extra_gi_eot_triggers() as f64) / 3.0;
        obs[idx + 18] = (sim.double_card_effect_cards as f64) / 2.0;
        obs[idx + 19] = (ex_cnt as f64) / 22.0;
        obs[idx + 20] = if ex_cnt >= 7 { 1.0 } else { 0.0 };
        obs[idx + 21] = if ex_cnt >= 11 { 1.0 } else { 0.0 };
        idx += 22;

        // 3. P-items, #920, active triggers & memory-once state (29 dims)
        let cnt_509 = sim.card_effect_counters.get(&-509).copied().unwrap_or(0);
        let trig_404 = sim.p_item_trigger_counts.get(&404).copied().unwrap_or(0);

        obs[idx] = ((cnt_509.rem_euclid(4)) as f64) / 3.0;
        obs[idx + 1] = if probes.has_509 && cnt_509.rem_euclid(4) == 3 {
            1.0
        } else {
            0.0
        };
        obs[idx + 2] = if probes.has_404 && trig_404 == 0 {
            1.0
        } else {
            0.0
        };
        obs[idx + 3] = if probes.has_404 && trig_404 == 0 && sim.turn_cards_used == 1 {
            1.0
        } else {
            0.0
        };

        let mut c920_in_exhaust = 0.0;
        let mut c920_uid: Option<i64> = None;
        for &u in &sim.exhaust_pile {
            if sim.card_def_by_uid(u).base_id == 919 {
                c920_in_exhaust = 1.0;
                c920_uid = Some(u);
                break;
            }
        }
        let (c920_eff_mod, c920_turn_used) = if let Some(u) = c920_uid {
            let ec = sim.card_effect_counters.get(&u).copied().unwrap_or(0);
            let tc = sim.card_turn_counters.get(&u).copied().unwrap_or(0);
            (
                (ec.rem_euclid(3) as f64) / 2.0,
                if tc > 0 { 1.0 } else { 0.0 },
            )
        } else {
            (0.0, 0.0)
        };

        let mut c920_recasts_left = 0.0_f64;
        let mut t127_active = 0.0_f64;
        let mut t129_active = 0.0_f64;
        let mut t181_active = 0.0_f64;
        let mut t305_count = 0.0_f64;
        let mut t778_count = 0.0_f64;
        let mut t778_max_ttl = 0.0_f64;
        let mut t521_left = 0.0_f64;
        let mut t617_left = 0.0_f64;
        let mut d25_count = 0.0_f64;
        let mut d25_max_ttl = 0.0_f64;

        let mut c799_rem = 0i32;
        let mut c854_ttl = 0i32;
        let mut c819_recasts_left = 0.0_f64;
        let mut c807_recasts_left = 0.0_f64;
        let mut c809_eot_stacks = 0.0_f64;
        let mut c871_recasts_left = 0.0_f64;
        let mut c845_pending_bursts = 0.0_f64;
        let mut c929_recasts_left = 0.0_f64;
        let mut c815_recasts_left = 0.0_f64;
        let mut c588_passive_active = 0.0_f64;
        let mut c783_active = 0.0_f64;
        let mut c783_uid: Option<i64> = None;
        let mut c795_turn_pending = 0.0_f64;
        let mut c500_eot_ticks = 0.0_f64;
        let mut misuzu122_mental_mot_rem = 0i32;
        let mut dsl_p_item_rem_triggers = 0i32;
        let mut saki130_milestones_rem = 0i32;

        let eff_rem_3t = sim.effective_turns_remaining().max(1);
        let rem_future_turns = (eff_rem_3t - 1).max(0);
        let mut senobi_genki_ticks_eff = 0.0_f64;
        let mut senobi_live_burst_mult = 0.0_f64;
        let mut senobi_live_burst_eta = 0.0_f64;
        let mut daydream_eff_ticks = 0.0_f64;

        // Single pass over active triggers computing all trigger-derived scalar probes!
        for tr in &sim.triggers {
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    continue;
                }
            }
            if tr.counts_in_dsl_rem_obs && tr.p_item_id.is_some() {
                if let Some(lim) = tr.limit {
                    dsl_p_item_rem_triggers += (lim - tr.triggers_count).max(0);
                }
            }
            if let Some(lim) = tr.limit {
                if tr.triggers_count >= lim {
                    continue;
                }
            }

            if tr.owner_uid == -25 && tr.phase == Phase::ActiveCardUsed {
                d25_count += 1.0;
                let ttl_rem = tr.ttl.map_or(1.0, |t| (t + 1) as f64);
                if ttl_rem > d25_max_ttl {
                    d25_max_ttl = ttl_rem;
                }
                continue;
            }
            if (tr.owner_uid == -378 || tr.owner_uid == -379) && tr.phase == Phase::MentalCardUsed {
                let lim_tr = tr.limit.unwrap_or(5);
                misuzu122_mental_mot_rem += (lim_tr - tr.triggers_count).max(0);
                continue;
            }
            if (tr.owner_uid == -402 || tr.owner_uid == -403) && tr.phase == Phase::Turn {
                saki130_milestones_rem += 1;
                continue;
            }
            if tr.owner_uid <= 0 {
                continue;
            }
            let owner = sim.card_def_by_uid(tr.owner_uid);
            let bid = owner.base_id;
            match (bid, tr.phase) {
                (919, Phase::GoodImpressionTurnsIncreased) => {
                    if let Some(lim) = tr.limit {
                        c920_recasts_left = c920_recasts_left.max((lim - tr.triggers_count) as f64);
                    }
                }
                (126, Phase::MentalCardUsed) => t127_active = 1.0,
                (128, Phase::MentalCardUsed) => t129_active = 1.0,
                (180, Phase::EndOfTurn) => t181_active = 1.0,
                (304, Phase::CardUsed) => t305_count += 1.0,
                (777, Phase::GoodImpressionTurnsIncreased) => {
                    t778_count += 1.0;
                    let ttl_rem = tr.ttl.map_or(5.0, |t| (t + 1) as f64);
                    if ttl_rem > t778_max_ttl {
                        t778_max_ttl = ttl_rem;
                    }
                }
                (520, Phase::StartOfTurn) => {
                    let lim = tr.limit.unwrap_or(4);
                    t521_left = t521_left.max((lim - tr.triggers_count) as f64);
                }
                (616, Phase::AfterStartOfTurn) => {
                    let lim = tr.limit.unwrap_or(3);
                    t617_left = t617_left.max((lim - tr.triggers_count) as f64);
                }
                (799, Phase::StartOfTurn) => {
                    let lim = tr.limit.unwrap_or(3);
                    c799_rem = c799_rem.max(lim - tr.triggers_count);
                }
                (854, Phase::MotivationIncreased) => {
                    let ttl_rem = tr.ttl.map_or(5, |t| t + 1);
                    c854_ttl = c854_ttl.max(ttl_rem);
                }
                (819, Phase::MotivationIncreased) => {
                    if let Some(lim) = tr.limit {
                        c819_recasts_left = c819_recasts_left.max((lim - tr.triggers_count) as f64);
                    }
                }
                (807, Phase::AfterCardUsed) => {
                    if let Some(lim) = tr.limit {
                        c807_recasts_left = c807_recasts_left.max((lim - tr.triggers_count) as f64);
                    }
                }
                (809, Phase::EndOfTurn) => c809_eot_stacks += 1.0,
                (871, Phase::StartOfTurn) => {
                    if let Some(lim) = tr.limit {
                        c871_recasts_left = c871_recasts_left.max((lim - tr.triggers_count) as f64);
                    }
                }
                (845, Phase::Turn) => c845_pending_bursts += 1.0,
                (929, Phase::GoodConditionTurnsIncreased) => {
                    if let Some(lim) = tr.limit {
                        c929_recasts_left = c929_recasts_left.max((lim - tr.triggers_count) as f64);
                    }
                }
                (815, Phase::EveryTurn) => {
                    if let Some(lim) = tr.limit {
                        c815_recasts_left = c815_recasts_left.max((lim - tr.triggers_count) as f64);
                    }
                }
                (588, Phase::MentalCardUsed) => c588_passive_active = 1.0,
                (783, Phase::CardUsed) => {
                    if c783_uid.is_none() {
                        c783_active = 1.0;
                        c783_uid = Some(tr.owner_uid);
                    }
                }
                (795, Phase::Turn) => c795_turn_pending = 1.0,
                (500, Phase::EndOfTurn) => {
                    if let Some(lim) = tr.limit {
                        c500_eot_ticks += (lim - tr.triggers_count).max(0) as f64;
                    } else {
                        c500_eot_ticks += 1.0;
                    }
                }
                (771, Phase::StartOfTurn) => {
                    let lim_s = tr.limit.unwrap_or(3);
                    let left_s = (lim_s - tr.triggers_count).max(0);
                    senobi_genki_ticks_eff += (left_s.min(rem_future_turns)) as f64;
                }
                (771, Phase::Turn) => {
                    let d_rem = tr.delay.unwrap_or(-1);
                    let turns_to_fire = if d_rem >= 0 { (d_rem + 2).max(1) } else { 1 };
                    if turns_to_fire <= eff_rem_3t {
                        let mult_val = if owner.tags.senobi_burst_mult > 0.0 {
                            owner.tags.senobi_burst_mult
                        } else if owner.card_id == 772 || owner.upgraded {
                            2.8
                        } else {
                            1.8
                        };
                        senobi_live_burst_mult += mult_val;
                        let eta_val = (d_rem + 1).max(0) as f64;
                        if senobi_live_burst_eta <= 0.0 || eta_val < senobi_live_burst_eta {
                            senobi_live_burst_eta = eta_val;
                        }
                    }
                }
                (516, Phase::StartOfTurn) => {
                    let lim_dd = tr.limit.unwrap_or(if owner.upgraded { 4 } else { 3 });
                    let left_dd = (lim_dd - tr.triggers_count).max(0);
                    daydream_eff_ticks += (left_dd.min(rem_future_turns)) as f64;
                }
                _ => {}
            }
        }

        obs[idx + 4] = c920_in_exhaust;
        obs[idx + 5] = c920_eff_mod;
        obs[idx + 6] = c920_turn_used;
        obs[idx + 7] = c920_recasts_left / 2.0;
        obs[idx + 8] = t127_active;
        obs[idx + 9] = t129_active;
        obs[idx + 10] = t181_active;
        obs[idx + 11] = t305_count / 2.0;
        obs[idx + 12] = t778_count / 2.0;
        obs[idx + 13] = t778_max_ttl / 5.0;
        obs[idx + 14] = t521_left / 4.0;
        obs[idx + 15] = t617_left / 3.0;
        obs[idx + 16] = d25_count / 3.0;
        obs[idx + 17] = d25_max_ttl / 2.0;
        let gi_eff_area: f64 = sim
            .timed_gi_effect_buffs
            .iter()
            .map(|&(v, t, f)| v * ((t + if f { 1 } else { 0 }) as f64))
            .sum();
        obs[idx + 18] = gi_eff_area / 15.0;

        let mut seen_extra_bids: HashSet<i32> = HashSet::new();
        let mut total_rem_extra = 0i32;
        let mut mem_exiles_avail = 0i32;
        let mut troubles_in_active = 0i32;
        for &u in sim
            .hand
            .iter()
            .chain(sim.draw_pile.iter())
            .chain(sim.discard_pile.iter())
        {
            let cfg = sim.card_def_by_uid(u);
            if sim.has_unused_memory_extra_use(u) && seen_extra_bids.insert(cfg.base_id) {
                let lim = if cfg.memory_extra_use_limit > 0 {
                    cfg.memory_extra_use_limit
                } else if cfg.free_extra_use_first_play {
                    1
                } else {
                    0
                };
                let used = sim
                    .memory_extra_use_counts
                    .get(&cfg.base_id)
                    .copied()
                    .unwrap_or(0);
                total_rem_extra += (lim - used).max(0);
            }
            if sim.has_unused_memory_exile(u) {
                mem_exiles_avail += 1;
            }
            if cfg.card_type == CardType::Trouble || cfg.base_id == 23 {
                troubles_in_active += 1;
            }
        }

        let has_dom_free_in_hand = if sim
            .hand
            .iter()
            .enumerate()
            .any(|(i, &u)| sim.is_safe_dominating_free_card(u, Some(hand_playable[i])))
        {
            1.0
        } else {
            0.0
        };
        let has_exile_ready_in_hand = if sim.has_active_troubles()
            && sim
                .hand
                .iter()
                .enumerate()
                .any(|(i, &u)| hand_playable[i] && sim.has_unused_memory_exile(u))
        {
            1.0
        } else {
            0.0
        };
        let has_mem_extra_ready_in_hand = if sim
            .hand
            .iter()
            .enumerate()
            .any(|(i, &u)| hand_playable[i] && sim.has_unused_memory_extra_use(u))
        {
            1.0
        } else {
            0.0
        };

        obs[idx + 19] = ((total_rem_extra as f64) / 4.0).min(1.0);
        obs[idx + 20] = (mem_exiles_avail as f64) / 3.0;
        obs[idx + 21] = (troubles_in_active as f64) / 2.0;
        obs[idx + 22] = has_dom_free_in_hand;
        obs[idx + 23] = has_exile_ready_in_hand;
        obs[idx + 24] = has_mem_extra_ready_in_hand;
        obs[idx + 25] = (econ.spenders_total_cost as f64) / 15.0;
        obs[idx + 26] = (econ.gainers_count as f64) / 6.0;
        obs[idx + 27] = (econ.unplayable_mot_in_hand as f64) / 4.0;
        obs[idx + 28] = (((mot as f64)
            + if t129_active > 0.5 {
                (sim.effective_turns_remaining() as f64) * 1.2
            } else {
                0.0
            })
            / (econ.spenders_total_cost as f64).max(1.0))
        .min(1.5);
        idx += 29;

        // 3b. Sense core buffs (8 dims)
        let gc = sim.buffs[BuffKey::GoodConditionTurns.idx()];
        let pc = sim.buffs[BuffKey::PerfectConditionTurns.idx()];
        let conc = sim.buffs[BuffKey::Concentration.idx()];
        obs[idx] = (gc as f64) / 30.0;
        obs[idx + 1] = if gc >= 4 { 1.0 } else { 0.0 };
        obs[idx + 2] = if gc >= 8 { 1.0 } else { 0.0 };
        obs[idx + 3] = if gc >= 12 { 1.0 } else { 0.0 };
        obs[idx + 4] = (pc as f64) / 10.0;
        obs[idx + 5] = if pc >= 1 { 1.0 } else { 0.0 };
        obs[idx + 6] = (conc as f64) / 40.0;
        obs[idx + 7] = if conc >= 5 { 1.0 } else { 0.0 };
        idx += 8;

        // 3c. Motivation / ConsumedGenki / Top-Deck (#136) (7 dims)
        let mut ume_stick_rem = 0i32;
        for p in &probes.ume_stick_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            ume_stick_rem += (p.max_triggers - used).max(0);
        }
        let t_mod3 = sim.turn.rem_euclid(3);
        obs[idx] = (sim.consumed_genki as f64) / 120.0;
        obs[idx + 1] = if t_mod3 == 0 { 1.0 } else { 0.0 };
        obs[idx + 2] = (((3 - t_mod3) % 3) as f64) / 2.0;
        obs[idx + 3] = (ume_stick_rem as f64).min(3.0) / 3.0;
        obs[idx + 4] = (c799_rem as f64).min(3.0) / 3.0;
        obs[idx + 5] = (c854_ttl as f64).min(5.0) / 5.0;
        obs[idx + 6] = (sim.pinned_top_deck_count as f64).min(3.0) / 3.0;
        idx += 7;

        // 3d. Direct Motivation Engine & #141 Lilja (7 dims)
        let mut mot_item_rem = 0i32;
        let mut mot_item_cnt = 0i64;
        let mut mot_item_n = 5i64;
        for p in &probes.mot_engine_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            let rem_tr = (p.max_triggers - used).max(0);
            if rem_tr > 0 && mot_item_rem == 0 {
                mot_item_rem = rem_tr;
                mot_item_n = p.every_n.max(1) as i64;
                mot_item_cnt = sim
                    .card_effect_counters
                    .get(&-(p.item_id as i64))
                    .copied()
                    .unwrap_or(0);
            } else if rem_tr > 0 {
                mot_item_rem += rem_tr;
            }
        }
        let mut c819_in_exhaust = 0.0;
        let mut c819_uid: Option<i64> = None;
        for &u in &sim.exhaust_pile {
            if sim.card_def_by_uid(u).base_id == 819 {
                c819_in_exhaust = 1.0;
                c819_uid = Some(u);
                break;
            }
        }
        let c819_eff_mod = c819_uid.map_or(0.0, |u| {
            let ec = sim.card_effect_counters.get(&u).copied().unwrap_or(0);
            (ec.rem_euclid(5) as f64) / 4.0
        });
        obs[idx] = (sim.total_mot_addition_buff() as f64).min(4.0) / 4.0;
        obs[idx + 1] = if mot_item_rem > 0 {
            (mot_item_cnt.rem_euclid(mot_item_n) as f64) / ((mot_item_n - 1).max(1) as f64)
        } else {
            0.0
        };
        obs[idx + 2] = if mot_item_rem > 0 && mot_item_cnt.rem_euclid(mot_item_n) == mot_item_n - 1
        {
            1.0
        } else {
            0.0
        };
        obs[idx + 3] = (mot_item_rem as f64).min(2.0) / 2.0;
        obs[idx + 4] = c819_in_exhaust;
        obs[idx + 5] = c819_eff_mod;
        obs[idx + 6] = c819_recasts_left.min(2.0) / 2.0;
        idx += 7;

        // 3e. #138 Temari (5 dims)
        let mut temari_item_rem = 0.0;
        for p in &probes.temari_rem_eq_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            if used < p.max_triggers {
                temari_item_rem = 1.0;
                break;
            }
        }
        let mut c807_in_exhaust = 0.0;
        let mut c807_uid: Option<i64> = None;
        for &u in &sim.exhaust_pile {
            if sim.card_def_by_uid(u).base_id == 807 {
                c807_in_exhaust = 1.0;
                c807_uid = Some(u);
                break;
            }
        }
        let c807_turn_used = if let Some(u) = c807_uid {
            if sim.card_effect_counters.get(&u).copied().unwrap_or(0) > 0 {
                1.0
            } else {
                0.0
            }
        } else {
            0.0
        };
        obs[idx] = temari_item_rem;
        obs[idx + 1] = c807_in_exhaust;
        obs[idx + 2] = c807_recasts_left.min(2.0) / 2.0;
        obs[idx + 3] = c807_turn_used;
        obs[idx + 4] = c809_eot_stacks.min(4.0) / 4.0;
        idx += 5;

        // 3f. ConsumedGoodImpression & #155 Sena (5 dims)
        let mut extra_turn_rem = 0i32;
        for p in &probes.extra_turn_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            extra_turn_rem += (p.max_triggers - used).max(0);
        }
        let c871_in_exhaust = if sim
            .exhaust_pile
            .iter()
            .any(|&u| sim.card_def_by_uid(u).base_id == 871)
        {
            1.0
        } else {
            0.0
        };
        obs[idx] = (sim.consumed_good_impression_turns as f64) / 50.0;
        obs[idx + 1] = (extra_turn_rem as f64).min(2.0) / 2.0;
        obs[idx + 2] = c871_in_exhaust;
        obs[idx + 3] = c871_recasts_left.min(3.0) / 3.0;
        obs[idx + 4] = (sim.extra_turns_granted as f64).min(2.0) / 2.0;
        idx += 5;

        // 3g. #146 Ume (3 dims)
        let mut ume146_item_rem = 0i32;
        let mut ume146_active_parity = 0.0;
        for p in &probes.ume146_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            let rem_u = (p.max_triggers - used).max(0);
            ume146_item_rem += rem_u;
            let n_act = p.every_n.max(1) as i64;
            let cnt = sim
                .card_effect_counters
                .get(&-(p.item_id as i64))
                .copied()
                .unwrap_or(0);
            if rem_u > 0 && cnt.rem_euclid(n_act) == n_act - 1 {
                ume146_active_parity = 1.0;
            }
        }
        obs[idx] = (ume146_item_rem as f64).min(3.0) / 3.0;
        obs[idx + 1] = ume146_active_parity;
        obs[idx + 2] = c845_pending_bursts.min(4.0) / 4.0;
        idx += 3;

        // 3h. #125 Hiro (3 dims)
        let buff_cost_procs: i32 = probes
            .buff_cost_proc_item_ids
            .iter()
            .map(|id| sim.p_item_trigger_counts.get(id).copied().unwrap_or(0))
            .sum();
        obs[idx] = if sim.stamina >= max_stam { 1.0 } else { 0.0 };
        obs[idx + 1] = if (sim.stamina as f64) >= (max_stam as f64) * 0.8 {
            1.0
        } else if (sim.stamina as f64) >= (max_stam as f64) * 0.5 {
            0.5
        } else {
            0.0
        };
        obs[idx + 2] = (buff_cost_procs as f64).min(10.0) / 10.0;
        idx += 3;

        // 3i. Metamorphosis, ScoreDebuff, #167 Tsubame (6 dims)
        let mut tsubame167_item_rem = 0i32;
        let mut tsubame167_parity = 0.0_f64;
        for p in &probes.tsubame167_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            let rem_t = (p.max_triggers - used).max(0);
            tsubame167_item_rem += rem_t;
            if rem_t > 0 {
                let n_mc = p.every_n.max(1) as i64;
                let cur_mc = sim
                    .card_effect_counters
                    .get(&-(p.item_id as i64))
                    .copied()
                    .unwrap_or(0)
                    .rem_euclid(n_mc);
                tsubame167_parity =
                    tsubame167_parity.max((cur_mc as f64) / ((n_mc - 1).max(1) as f64));
            }
        }
        obs[idx] = if sim.metamorphosis == Metamorphosis::Preparation {
            1.0
        } else {
            0.0
        };
        obs[idx + 1] = if sim.metamorphosis == Metamorphosis::Performance {
            1.0
        } else {
            0.0
        };
        obs[idx + 2] = sim.total_score_debuff().min(1.0);
        obs[idx + 3] = (tsubame167_item_rem as f64).min(3.0) / 3.0;
        obs[idx + 4] = tsubame167_parity;
        obs[idx + 5] = c929_recasts_left.min(2.0) / 2.0;
        idx += 6;

        // 3j. #140 Hiro (6 dims)
        let mut hiro140_item_rem = 0i32;
        for p in &probes.hiro140_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            hiro140_item_rem += (p.max_triggers - used).max(0);
        }
        let mut c815_in_exhaust = 0.0;
        let mut c815_uid: Option<i64> = None;
        for &u in &sim.exhaust_pile {
            if sim.card_def_by_uid(u).base_id == 815 {
                c815_in_exhaust = 1.0;
                c815_uid = Some(u);
                break;
            }
        }
        let c815_eff_mod = c815_uid.map_or(0.0, |u| {
            let ec = sim.card_effect_counters.get(&u).copied().unwrap_or(0);
            ec.rem_euclid(2) as f64
        });
        obs[idx] = (sim.total_conc_addition_buff() as f64).min(4.0) / 4.0;
        obs[idx + 1] = (sim.buffs[BuffKey::CostReduction.idx()] as f64).min(5.0) / 5.0;
        obs[idx + 2] = (hiro140_item_rem as f64).min(3.0) / 3.0;
        obs[idx + 3] = c815_in_exhaust;
        obs[idx + 4] = c815_eff_mod;
        obs[idx + 5] = c815_recasts_left.min(2.0) / 2.0;
        idx += 6;

        // 3k. #151 Misuzu (3 dims)
        obs[idx] = if conc >= 13 { 1.0 } else { 0.0 };
        obs[idx + 1] = sim.total_conc_effect_buff().min(1.0);
        obs[idx + 2] = if probes.has_misuzu151 { 1.0 } else { 0.0 };
        idx += 3;

        // 3l. #114 China (2 dims)
        let mut china114_item_rem = 0i32;
        for p in &probes.china114_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            china114_item_rem += (p.max_triggers - used).max(0);
        }
        let has_618_unexhausted = if sim.has_unexhausted_card_family(618) {
            1.0
        } else {
            0.0
        };
        obs[idx] = (china114_item_rem as f64).min(3.0) / 3.0;
        obs[idx + 1] = has_618_unexhausted;
        idx += 2;

        // 3m. #106 Kotone (3 dims)
        let mut kotone106_item_rem = 0i32;
        for p in &probes.kotone106_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            kotone106_item_rem += (p.max_triggers - used).max(0);
        }
        obs[idx] = if kotone106_item_rem > 0 { 1.0 } else { 0.0 };
        obs[idx + 1] = if sim.has_armed_mental_retrigger(false) {
            1.0
        } else {
            0.0
        };
        obs[idx + 2] = c588_passive_active;
        idx += 3;

        // 3n. #130 Saki (3 dims)
        let c783_counter = c783_uid.map_or(0, |u| {
            sim.card_effect_counters.get(&u).copied().unwrap_or(0)
        });
        obs[idx] = c783_active;
        obs[idx + 1] = (c783_counter.rem_euclid(3) as f64) / 2.0;
        obs[idx + 2] = (saki130_milestones_rem as f64).min(2.0) / 2.0;
        idx += 3;

        // 3o. #127, #134, #124 (4 dims)
        let mut ume127_item_cnt = 0i64;
        let mut has_lilja134_item = false;
        let mut has_china124_item = false;
        for it in &sim.ir.battle.p_items {
            if it.mode != "stage" {
                continue;
            }
            if it.item_id == 393 || it.item_id == 394 {
                ume127_item_cnt = sim
                    .card_effect_counters
                    .get(&-(it.item_id as i64))
                    .copied()
                    .unwrap_or(0);
            }
            if it.item_id == 409 || it.item_id == 410 {
                has_lilja134_item = true;
            }
            if it.item_id == 384 || it.item_id == 385 {
                has_china124_item = true;
            }
        }
        obs[idx] = (ume127_item_cnt.rem_euclid(3) as f64) / 2.0;
        obs[idx + 1] = if has_lilja134_item && conc >= 13 {
            1.0
        } else {
            0.0
        };
        obs[idx + 2] = c795_turn_pending;
        obs[idx + 3] = if has_china124_item && gc >= 3 {
            1.0
        } else {
            0.0
        };
        idx += 4;

        // 3p. #31, #64, #79, #57 (6 dims)
        let mut ume31_ready = 0.0_f64;
        for p in &probes.ume31_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            if used < p.max_triggers {
                ume31_ready = ume31_ready.max(if mot >= (p.min_mot as i64) { 1.0 } else { 0.5 });
            }
        }
        let mut lilja64_rem = 0i32;
        for p in &probes.lilja64_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            lilja64_rem += (p.max_triggers - used).max(0);
        }
        let mut sena79_item_rem = 0i32;
        for p in &probes.sena79_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            sena79_item_rem += (p.max_triggers - used).max(0);
        }
        let mut rinami57_unused = false;
        let mut rinami57_max_pct = 0.0_f64;
        for p in &probes.rinami57_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            if used < p.max_triggers {
                rinami57_unused = true;
                rinami57_max_pct = rinami57_max_pct.max(p.gi_pct);
            }
        }
        obs[idx] = ume31_ready;
        obs[idx + 1] = (lilja64_rem as f64).min(3.0) / 3.0;
        obs[idx + 2] = (sena79_item_rem as f64).min(2.0) / 2.0;
        obs[idx + 3] = c500_eot_ticks.min(8.0) / 8.0;
        obs[idx + 4] = if rinami57_unused { 1.0 } else { 0.0 };
        obs[idx + 5] = if rinami57_unused {
            ((sim.genki as f64) * rinami57_max_pct).min(100.0) / 100.0
        } else {
            0.0
        };
        idx += 6;

        // 3q. #118, #122, #113 (6 dims)
        let pride_turns = sim.buffs[BuffKey::PrideTurns.idx()].max(0);
        let mut tsubame118_rem = 0i32;
        for p in &probes.tsubame118_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            tsubame118_rem += (p.max_triggers - used).max(0);
        }
        let mut misuzu122_ready = 0.0_f64;
        for p in &probes.misuzu122_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            if used < p.max_triggers {
                misuzu122_ready =
                    misuzu122_ready.max(if gi >= (p.min_gi as i64) { 1.0 } else { 0.5 });
            }
        }
        let mut temari113_rem = 0i32;
        for p in &probes.temari113_items {
            let used = sim.p_item_trigger_counts.get(&p.item_id).copied().unwrap_or(0);
            temari113_rem += (p.max_triggers - used).max(0);
        }
        obs[idx] = (pride_turns as f64).min(6.0) / 6.0;
        obs[idx + 1] = if pride_turns > 0 {
            (((gi.max(0).min(mot.max(0)) as f64) * 0.02).min(0.5)) / 0.5
        } else {
            0.0
        };
        obs[idx + 2] = (tsubame118_rem as f64).min(2.0) / 2.0;
        obs[idx + 3] = misuzu122_ready;
        obs[idx + 4] = (misuzu122_mental_mot_rem as f64).min(5.0) / 5.0;
        obs[idx + 5] = (temari113_rem as f64).min(2.0) / 2.0;
        idx += 6;

        // 3r. Universal P-item & state features (6 dims)
        obs[idx] = ((sim.consumed_stamina as f64) / (max_stam as f64)).min(1.0);
        obs[idx + 1] = if (sim.stamina as f64) <= (sim.max_stamina as f64) * 0.5 {
            1.0
        } else {
            0.0
        };
        obs[idx + 2] = (sim.buffs[BuffKey::DoubleBuffCostTurns.idx()] as f64).min(3.0) / 3.0;
        obs[idx + 3] = (sim.buffs[BuffKey::NullifyGenkiTurns.idx()] as f64).min(3.0) / 3.0;
        obs[idx + 4] = (dsl_p_item_rem_triggers as f64).min(5.0) / 5.0;
        obs[idx + 5] = (sim.pending_extra_turns() as f64).min(4.0) / 4.0;
        idx += 6;

        // 3s. Debuffs, play-lock & motivation gain buff state (7 dims)
        obs[idx] = (sim.buffs[BuffKey::PoorConditionTurns.idx()] as f64).min(5.0) / 5.0;
        obs[idx + 1] = (sim.buffs[BuffKey::UneaseTurns.idx()] as f64).min(5.0) / 5.0;
        obs[idx + 2] = (sim.buffs[BuffKey::NoActiveTurns.idx()] as f64).min(3.0) / 3.0;
        obs[idx + 3] = (sim.buffs[BuffKey::NoMentalTurns.idx()] as f64).min(3.0) / 3.0;
        obs[idx + 4] = (sim.buffs[BuffKey::NoCardUseTurns.idx()] as f64).min(3.0) / 3.0;
        obs[idx + 5] = (sim.buffs[BuffKey::CostIncrease.idx()] as f64).min(5.0) / 5.0;
        obs[idx + 6] = sim.total_mot_gain_buff().max(0.0).min(2.0) / 2.0;
        idx += 7;

        // 3t. Delayed genki burst & startOfTurn genki-score (#771/#772 & #516/#517) (4 dims)
        obs[idx] = senobi_genki_ticks_eff.min(6.0) / 6.0;
        obs[idx + 1] = senobi_live_burst_mult.min(5.6) / 5.6;
        obs[idx + 2] = senobi_live_burst_eta.min(4.0) / 4.0;
        obs[idx + 3] = daydream_eff_ticks.min(4.0) / 4.0;
        idx += 4;
        debug_assert_eq!(idx, SCALAR_DIMS);

        // 4. Drink counts
        let num_drinks = sim.ir.features.num_drink_slots;
        for &d_def in &sim.available_drinks {
            let d_pos = sim.ir.battle.drink_defs[d_def].obs_idx;
            if d_pos < num_drinks {
                obs[idx + d_pos] += 1.0 / 3.0;
            }
        }
        idx += num_drinks;

        // 5. Card zone multisets (hand_playable, hand_unplayable, draw, discard, exhaust)
        let nc = sim.ir.features.num_card_slots;
        let hp_off = idx;
        let hu_off = idx + nc;
        let dr_off = idx + 2 * nc;
        let di_off = idx + 3 * nc;
        let ex_off = idx + 4 * nc;

        for (i, &u) in sim.hand.iter().enumerate() {
            let slot = card_slot_index_for_ir(&sim.ir, sim.card_def_by_uid(u));
            if slot >= 0 && (slot as usize) < nc {
                if hand_playable[i] {
                    obs[hp_off + (slot as usize)] += 1.0;
                } else {
                    obs[hu_off + (slot as usize)] += 1.0;
                }
            }
        }
        for &u in &sim.draw_pile {
            let slot = card_slot_index_for_ir(&sim.ir, sim.card_def_by_uid(u));
            if slot >= 0 && (slot as usize) < nc {
                obs[dr_off + (slot as usize)] += 1.0;
            }
        }
        for &u in &sim.discard_pile {
            let slot = card_slot_index_for_ir(&sim.ir, sim.card_def_by_uid(u));
            if slot >= 0 && (slot as usize) < nc {
                obs[di_off + (slot as usize)] += 1.0;
            }
        }
        for &u in &sim.exhaust_pile {
            let slot = card_slot_index_for_ir(&sim.ir, sim.card_def_by_uid(u));
            if slot >= 0 && (slot as usize) < nc {
                obs[ex_off + (slot as usize)] += 1.0;
            }
        }
}

impl RustBattleEnvCore {
    fn refresh_obs_and_mask(&mut self, is_reset: bool) -> (f64, MotivationEconomy) {
        let hp: Vec<bool> = self
            .sim
            .hand
            .iter()
            .map(|&u| self.sim.can_play_card(u))
            .collect();
        let econ = self.sim.active_motivation_economy();
        let new_pot = self.motivation_potential(econ);
        let mot_shaping = if is_reset {
            self.prev_mot_potential = new_pot;
            0.0
        } else {
            let d = new_pot - self.prev_mot_potential;
            self.prev_mot_potential = new_pot;
            d
        };

        let mut obs = std::mem::take(&mut self.last_obs);
        self.encode_obs(&hp, econ, &mut obs);
        self.last_obs = obs;

        let mut mask = std::mem::take(&mut self.last_mask);
        let mut amap = std::mem::take(&mut self.last_action_map);
        if self.sim.turns_remaining <= 0 {
            mask.fill(false);
            amap.fill(None);
        } else {
            let prune = self.ir.battle.prune_dominated_free_actions;
            self.compute_legal_mask_and_map(&hp, prune, &mut mask, &mut amap);
        }
        self.last_mask = mask;
        self.last_action_map = amap;

        (mot_shaping, econ)
    }

    pub fn step_env(&mut self, action_id: usize) -> Result<(f64, bool, EnvStepInfo), String> {
        if action_id >= self.num_actions() {
            return Err(format!(
                "action_id {} out of range [0, {})",
                action_id,
                self.num_actions()
            ));
        }
        let prev_score = self.sim.score;
        let sim_act = if let Some(act) = self.last_action_map[action_id] {
            act
        } else {
            // Unpruned fallback resolution matching Python GakumasActionCodec.resolve_action
            let hp: Vec<bool> = self
                .sim
                .hand
                .iter()
                .map(|&u| self.sim.can_play_card(u))
                .collect();
            let mut full_mask = vec![false; self.num_actions()];
            let mut full_map = vec![None; self.num_actions()];
            self.compute_legal_mask_and_map(&hp, false, &mut full_mask, &mut full_map);
            match full_map[action_id] {
                Some(act) if full_mask[action_id] => act,
                _ => {
                    return Err(format!("Illegal canonical action_id={action_id}"));
                }
            }
        };

        self.sim.step(sim_act);
        let done = self.sim.turns_remaining <= 0;
        let (mot_shaping, econ) = self.refresh_obs_and_mask(false);
        let reward =
            ((self.sim.score - prev_score) as f64) / self.ir.battle.score_scale + mot_shaping;
        let info = EnvStepInfo {
            score: self.sim.score,
            turn: self.sim.turn,
            mot_shaping,
            motivation: self.sim.buffs[BuffKey::Motivation.idx()],
            unplayable_mot_in_hand: econ.unplayable_mot_in_hand,
        };
        Ok((reward, done, info))
    }

    pub fn state_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.sim.debug_state_snapshot())
            .map_err(|e| format!("Failed to serialize debug state JSON: {e}"))
    }
}

impl PpoEnv for RustBattleEnvCore {
    #[inline]
    fn obs_dim(&self) -> usize {
        self.ir.features.obs_dim
    }

    #[inline]
    fn num_actions(&self) -> usize {
        self.ir.codec.num_actions
    }

    fn reset(&mut self, seed: i64, obs_out: &mut [f64], mask_out: &mut [bool]) {
        self.reset_env(seed);
        obs_out.copy_from_slice(&self.last_obs);
        mask_out.copy_from_slice(&self.last_mask);
    }

    fn step(&mut self, action_id: usize, obs_out: &mut [f64], mask_out: &mut [bool]) -> StepOutcome {
        let (reward, done, info) = self
            .step_env(action_id)
            .expect("PPO selected illegal action_id");
        obs_out.copy_from_slice(&self.last_obs);
        mask_out.copy_from_slice(&self.last_mask);
        StepOutcome {
            reward,
            done,
            score: info.score,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        ActionIR, AssignOp, BattleIR, BlockIR, CardIR, CardSlotIR, CardTagsIR, CodecIR, CostVar,
        ExprIR, FeatureSpecIR, PItemProbesIR, Rarity, SourceType, TimedBuffKind, IR_VERSION,
    };

    #[test]
    fn test_sim_and_env_basic_gi_eot_and_score() {
        // Minimal 2-turn Logic battle verifying GI EOT settlement, ceil_int, score scaling, and obs_dim.
        let card0 = CardIR {
            def_id: 0,
            card_id: 100,
            base_id: 100,
            name: "TestGI".into(),
            upgraded: true,
            upgraded_def_id: None,
            card_type: CardType::Mental,
            rarity: Rarity::SR,
            source_type: SourceType::Produce,
            is_signature: false,
            is_basic: false,
            limit_count: None,
            force_initial_hand: true,
            slot_id: 0,
            exiles_trouble_on_play: false,
            free_extra_use_first_play: false,
            memory_extra_use_limit: 0,
            memory_draw_on_play: 0,
            cost_var: CostVar::Cost,
            cost_amount: 3,
            cost_expr: None,
            effect_names: vec!["goodImpressionTurns".into()],
            tags: CardTagsIR::default(),
            has_next_turn_draw_trigger: false,
            is_daydream_genki_tick: false,
            play_conditions: vec![],
            action_blocks: vec![BlockIR {
                actions: vec![
                    ActionIR::AssignBuff {
                        key: BuffKey::GoodImpressionTurns,
                        assign_op: AssignOp::AddAssign,
                        rhs: ExprIR::Num { value: 4.0 },
                    },
                    ActionIR::SetTimedBuff {
                        kind: TimedBuffKind::GiEffect,
                        val: ExprIR::Num { value: 0.5 },
                        ttl: None,
                        nullifiable: false,
                    },
                ],
                ..Default::default()
            }],
            passive_triggers: vec![],
        };

        let ir = CompiledIR {
            ir_version: IR_VERSION,
            battle: BattleIR {
                plan: Plan::Logic,
                scenario_id: "unit".into(),
                stage_name: "unit".into(),
                p_idol_id: 163,
                vocal: 2000,
                dance: 1500,
                visual: 1500,
                initial_stamina: 30,
                max_stamina: 40,
                initial_genki: 2,
                initial_good_impression: 6,
                initial_motivation: 0,
                initial_good_condition: 0,
                initial_perfect_condition: 0,
                initial_concentration: 0,
                initial_full_power_charge: 0,
                initial_score_buff: 0.0,
                total_turns: 2,
                turn_schedule: vec![
                    TurnSpecIR {
                        attribute: "Vo".into(),
                        multiplier: 10.0,
                    },
                    TurnSpecIR {
                        attribute: "Vo".into(),
                        multiplier: 20.0,
                    },
                ],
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
                prune_dominated_free_actions: false,
                motivation_cost_weight: 0.0,
                kimegao_play_max_turns_remaining: 5,
                senobi_play_min_turns_remaining: 5,
                senobi_play_max_turns_remaining: 6,
                card_defs: vec![card0],
                initial_deck: vec![0, 0, 0],
                drink_defs: vec![],
                initial_drinks: vec![],
                p_items: vec![],
            },
            codec: CodecIR {
                num_actions: 2,
                num_card_slots: 1,
                num_drink_slots: 0,
                end_turn_action_id: 1,
                dynamic_card_slots: vec![],
                card_slots: vec![CardSlotIR {
                    action_id: 0,
                    card_id: 100,
                    free_extra_use: false,
                    exiles_trouble: false,
                    label: "#100 TestGI".into(),
                }],
                drink_slots: vec![],
            },
            features: FeatureSpecIR {
                scalar_dims: 162,
                num_drink_slots: 0,
                num_card_slots: 1,
                obs_dim: 162 + 5,
                p_item_probes: PItemProbesIR::default(),
            },
            ppo: None,
        };

        // Round-trip through JSON to verify serde schema
        let json = serde_json::to_string(&ir).unwrap();
        let parsed = CompiledIR::from_json_str(&json).unwrap();
        let mut env = RustBattleEnvCore::new(Arc::new(parsed));
        env.reset_env(0);
        assert_eq!(env.obs_dim(), 167);
        assert_eq!(env.num_actions(), 2);
        assert!(env.last_mask[0]);
        assert!(env.last_mask[1]);

        // Play card 0: cost 3 drains 2 genki + 1 stamina (29), GI 6 -> 10, perm_gi_effect +0.5
        // EOT T1 (mult 10): raw = 10 * 1.5 = 15, final = 15 * 10 = 150; GI decrements 10 -> 9
        let (rew1, done1, info1) = env.step_env(0).unwrap();
        assert!(!done1);
        assert_eq!(info1.score, 150);
        assert!((rew1 - 150.0 / 1_000_000.0).abs() < 1e-12);
        assert_eq!(env.sim.stamina, 29);
        assert_eq!(env.sim.genki, 0);
        assert_eq!(env.sim.buffs[BuffKey::GoodImpressionTurns.idx()], 9);

        // End turn T2 (voluntary skip -> +2 HP -> 31, EOT mult 20: raw = 9 * 1.5 = 13.5 -> ceil 14 -> 14*20 = 280)
        let (_rew2, done2, info2) = env.step_env(1).unwrap();
        assert!(done2);
        assert_eq!(info2.score, 150 + 280);
        assert_eq!(env.sim.stamina, 31);
    }

    fn make_base_card(def_id: usize, card_id: i32, base_id: i32, name: &str, slot_id: i32) -> CardIR {
        CardIR {
            def_id,
            card_id,
            base_id,
            name: name.into(),
            upgraded: true,
            upgraded_def_id: None,
            card_type: CardType::Active,
            rarity: Rarity::SR,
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

    #[test]
    fn test_sense_scoring_conditions_concentration_poor_and_metamorphosis() {
        use crate::ir::{MultKind, PItemIR};

        // Card 0: concentrationMultiplier = 1.5; score += 10
        let mut c_score = make_base_card(0, 501, 501, "SenseHit", 0);
        c_score.force_initial_hand = true;
        c_score.action_blocks = vec![BlockIR {
            actions: vec![
                ActionIR::AssignMultiplier {
                    which: MultKind::Concentration,
                    assign_op: AssignOp::Assign,
                    rhs: ExprIR::Num { value: 1.5 },
                },
                ActionIR::AssignScore {
                    rhs: ExprIR::Num { value: 10.0 },
                    uses_gi: false,
                    uses_mot: false,
                    uses_genki: false,
                },
            ],
            ..Default::default()
        }];

        // Card 1: setScoreDebuff(0.2, 2) (tests nullifyDebuff interception + debuff application)
        let mut c_debuff = make_base_card(1, 502, 502, "SelfDebuff", 1);
        c_debuff.card_type = CardType::Mental;
        c_debuff.action_blocks = vec![
            BlockIR {
                actions: vec![
                    ActionIR::SetTimedBuff {
                        kind: TimedBuffKind::ScoreDebuff,
                        val: ExprIR::Num { value: 0.2 },
                        ttl: Some(ExprIR::Num { value: 2.0 }),
                        nullifiable: true,
                    },
                    ActionIR::AssignBuff {
                        key: BuffKey::Concentration,
                        assign_op: AssignOp::AddAssign,
                        rhs: ExprIR::Num { value: 2.0 },
                    },
                ],
                ..Default::default()
            },
        ];

        // P-item: afterStartOfStage setMetamorphosis + concentration+=1 (under Preparation => +2)
        let pi_meta = PItemIR {
            item_id: 512,
            name: "MetaTest".into(),
            mode: "stage".into(),
            max_triggers: Some(1),
            pad_deck_to_min_cards: 0,
            triggers: vec![BlockIR {
                phase: Some(Phase::AfterStartOfStage),
                actions: vec![
                    ActionIR::SetMetamorphosis,
                    ActionIR::AssignBuff {
                        key: BuffKey::Concentration,
                        assign_op: AssignOp::AddAssign,
                        rhs: ExprIR::Num { value: 1.0 },
                    },
                ],
                limit: Some(1),
                counts_as_p_item_trigger: true,
                ..Default::default()
            }],
        };

        let ir = CompiledIR {
            ir_version: IR_VERSION,
            battle: BattleIR {
                plan: Plan::Sense,
                scenario_id: "unit".into(),
                stage_name: "unit".into(),
                p_idol_id: 164,
                vocal: 2000,
                dance: 1500,
                visual: 1500,
                initial_stamina: 30,
                max_stamina: 40,
                initial_genki: 0,
                initial_good_impression: 0,
                initial_motivation: 0,
                initial_good_condition: 5,
                initial_perfect_condition: 2,
                initial_concentration: 4,
                initial_full_power_charge: 0,
                initial_score_buff: 0.2,
                total_turns: 2,
                turn_schedule: vec![
                    TurnSpecIR {
                        attribute: "Vo".into(),
                        multiplier: 10.0,
                    },
                    TurnSpecIR {
                        attribute: "Vo".into(),
                        multiplier: 10.0,
                    },
                ],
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
                prune_dominated_free_actions: false,
                motivation_cost_weight: 0.0,
                kimegao_play_max_turns_remaining: 5,
                senobi_play_min_turns_remaining: 5,
                senobi_play_max_turns_remaining: 6,
                card_defs: vec![c_score, c_debuff],
                initial_deck: vec![0, 1, 0, 1],
                drink_defs: vec![],
                initial_drinks: vec![],
                p_items: vec![pi_meta],
            },
            codec: CodecIR {
                num_actions: 3,
                num_card_slots: 2,
                num_drink_slots: 0,
                end_turn_action_id: 2,
                dynamic_card_slots: vec![],
                card_slots: vec![
                    CardSlotIR {
                        action_id: 0,
                        card_id: 501,
                        free_extra_use: false,
                        exiles_trouble: false,
                        label: "SenseHit".into(),
                    },
                    CardSlotIR {
                        action_id: 1,
                        card_id: 502,
                        free_extra_use: false,
                        exiles_trouble: false,
                        label: "SelfDebuff".into(),
                    },
                ],
                drink_slots: vec![],
            },
            features: FeatureSpecIR {
                scalar_dims: 162,
                num_drink_slots: 0,
                num_card_slots: 2,
                obs_dim: 162 + 10,
                p_item_probes: PItemProbesIR::default(),
            },
            ppo: None,
        };

        let mut env = RustBattleEnvCore::new(Arc::new(ir));
        env.reset_env_deterministic(
            0,
            &[0, 1, 0, 1],
            vec![
                TurnSpecIR { attribute: "Vo".into(), multiplier: 10.0 },
                TurnSpecIR { attribute: "Vo".into(), multiplier: 10.0 },
            ],
        );

        // After afterStartOfStage: metamorphosis == Preparation, concentration = 4 + (1+1) = 6
        assert_eq!(env.sim.metamorphosis, Metamorphosis::Preparation);
        assert_eq!(env.sim.buffs[BuffKey::Concentration.idx()], 6);

        // Inject poorConditionTurns = 1 & perm_conc_effect_buff = 0.5 to exercise full Sense formula:
        // raw=10, conc=6, conc_mult=1.5, conc_eff=1.5 => base = 10 + 6*1.5*1.5 = 23.5 => step1 = 24
        // gc=5, pc=2 => cond_mult = 1 + 0.5 + 0.5 = 2.0
        // score_buff=0.2, debuff_mult=0.75 (Preparation), poor_mult=0.668
        // step2 = ceil(24 * 2.0 * 1.2 * 0.75 * 0.668) = ceil(28.8576) = 29; final = 29 * 10 = 290
        env.sim.buffs[BuffKey::PoorConditionTurns.idx()] = 1;
        env.sim.perm_conc_effect_buff = 0.5;
        let (_r1, done1, info1) = env.step_env(0).unwrap();
        assert!(!done1);
        assert_eq!(info1.score, 290);

        // After Turn 1 ends (turns_elapsed=1 >= total_turns/2 = 1): metamorphosis transitions to Performance!
        assert_eq!(env.sim.metamorphosis, Metamorphosis::Performance);
        assert_eq!(env.sim.buffs[BuffKey::PoorConditionTurns.idx()], 0);
        // gc decremented 5 -> 4, pc decremented 2 -> 1
        assert_eq!(env.sim.buffs[BuffKey::GoodConditionTurns.idx()], 4);
        assert_eq!(env.sim.buffs[BuffKey::PerfectConditionTurns.idx()], 1);

        // Verify nullifyDebuff intercepts ScoreDebuff and Performance applies -1 to concentration gain (2 - 1 = +1)
        env.sim.buffs[BuffKey::NullifyDebuff.idx()] = 1;
        env.sim.card_uses_remaining = 2;
        let (_r_deb, done_deb, _info_deb) = env.step_env(1).unwrap();
        assert!(!done_deb);
        assert_eq!(env.sim.buffs[BuffKey::NullifyDebuff.idx()], 0);
        assert_eq!(env.sim.total_score_debuff(), 0.0);
        assert_eq!(env.sim.buffs[BuffKey::Concentration.idx()], 7); // 6 + (2 - 1)

        // Play SenseHit on Turn 2 under Performance (+0.25 score_buff -> 0.45 total, debuff_mult=1.0, poor=1.0):
        // base = 10 + 7*1.5*1.5 = 25.75 => step1 = 26
        // gc=4, pc=1 => cond_mult = 1 + 0.5 + 0.4 = 1.9
        // step2 = ceil(26 * 1.9 * 1.45) = ceil(71.63) = 72; final = 72 * 10 = 720
        let (_r2, done2, info2) = env.step_env(0).unwrap();
        assert!(done2);
        assert_eq!(info2.score, 290 + 720);

        // Verify DebugStateSnapshot includes Sense fields cleanly
        let snap_val: serde_json::Value = serde_json::from_str(&env.state_json().unwrap()).unwrap();
        assert_eq!(snap_val["metamorphosis"], "metamorphosisPerformance");
        assert_eq!(snap_val["buffs"]["concentration"], 7);
        assert!((snap_val["total_conc_effect_buff"].as_f64().unwrap() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_sense_813_double_effect_hold_and_narrow_armed_combo() {
        use crate::ir::{
            BinOp, DrinkIR, DrinkSlotIR, DrinkTagsIR, MoveCardsMode, StateVar, TargetIR, Zone,
        };

        // Card 0: #813 finisher (limit=1, score += 5 + cardsUsed * 2)
        let mut c813 = make_base_card(0, 814, 813, "Finisher813", 0);
        c813.rarity = Rarity::SSR;
        c813.limit_count = Some(1);
        c813.tags.is_late_scaling_finisher = true;
        c813.tags.has_score_action_dsl = true;
        c813.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Bin {
                    bin_op: BinOp::Add,
                    left: Box::new(ExprIR::Num { value: 5.0 }),
                    right: Box::new(ExprIR::Bin {
                        bin_op: BinOp::Mul,
                        left: Box::new(ExprIR::Var {
                            name: StateVar::CardsUsed,
                        }),
                        right: Box::new(ExprIR::Num { value: 2.0 }),
                    }),
                },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        // Card 1: #162 double-effect enabler (doubleCardEffectCards += 1; cardUsesRemaining += 1)
        let mut c162 = make_base_card(1, 163, 162, "Enabler162", 1);
        c162.card_type = CardType::Mental;
        c162.rarity = Rarity::SSR;
        c162.limit_count = Some(1);
        c162.tags.is_double_effect_enabler = true;
        c162.tags.has_unconditional_card_uses_gain = true;
        c162.tags.has_card_uses_dsl = true;
        c162.action_blocks = vec![BlockIR {
            actions: vec![
                ActionIR::AddDoubleCardEffect {
                    rhs: ExprIR::Num { value: 1.0 },
                },
                ActionIR::AddCardUses {
                    rhs: ExprIR::Num { value: 1.0 },
                },
            ],
            ..Default::default()
        }];

        // Card 2: filler active (score += 1)
        let mut c_fill = make_base_card(2, 14, 14, "Filler", 2);
        c_fill.tags.has_score_action_dsl = true;
        c_fill.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 1.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        // Drink 0: #22 tutor drink (moveSelectedToHand[deck | discarded](1))
        let d22 = DrinkIR {
            def_id: 0,
            drink_id: 22,
            name: "Tutor22".into(),
            rarity: Rarity::SSR,
            obs_idx: 0,
            action_id: 3,
            tags: DrinkTagsIR {
                is_tutor: true,
                draw_count: 1,
                ..Default::default()
            },
            action_blocks: vec![BlockIR {
                actions: vec![ActionIR::MoveCards {
                    mode: MoveCardsMode::SelectedToHand,
                    target: TargetIR::Or {
                        left: Box::new(TargetIR::Zone { zone: Zone::Deck }),
                        right: Box::new(TargetIR::Zone {
                            zone: Zone::Discarded,
                        }),
                    },
                    count: ExprIR::Num { value: 1.0 },
                }],
                ..Default::default()
            }],
        };

        let sched = vec![
            TurnSpecIR { attribute: "Vo".into(), multiplier: 1.0 },
            TurnSpecIR { attribute: "Vo".into(), multiplier: 1.0 },
            TurnSpecIR { attribute: "Vo".into(), multiplier: 1.0 },
        ];
        let ir = CompiledIR {
            ir_version: IR_VERSION,
            battle: BattleIR {
                plan: Plan::Sense,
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
                total_turns: 3,
                turn_schedule: sched.clone(),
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
                card_defs: vec![c813, c162, c_fill],
                initial_deck: vec![0, 1, 2, 2, 2, 2],
                drink_defs: vec![d22],
                initial_drinks: vec![0],
                p_items: vec![],
            },
            codec: CodecIR {
                num_actions: 5,
                num_card_slots: 3,
                num_drink_slots: 1,
                end_turn_action_id: 4,
                dynamic_card_slots: vec![],
                card_slots: vec![
                    CardSlotIR { action_id: 0, card_id: 814, free_extra_use: false, exiles_trouble: false, label: "#814".into() },
                    CardSlotIR { action_id: 1, card_id: 163, free_extra_use: false, exiles_trouble: false, label: "#163".into() },
                    CardSlotIR { action_id: 2, card_id: 14, free_extra_use: false, exiles_trouble: false, label: "#14".into() },
                ],
                drink_slots: vec![DrinkSlotIR {
                    action_id: 3,
                    obs_idx: 0,
                    drink_id: 22,
                    label: "Tutor22".into(),
                }],
            },
            features: FeatureSpecIR {
                scalar_dims: 162,
                num_drink_slots: 1,
                num_card_slots: 3,
                obs_dim: 162 + 1 + 15,
                p_item_probes: PItemProbesIR::default(),
            },
            ppo: None,
        };

        let mut env = RustBattleEnvCore::new(Arc::new(ir));
        // T1 hand = [c813, c162, c_fill], draw_pile = [c_fill, c_fill, c_fill]
        env.reset_env_deterministic(0, &[0, 1, 2, 2, 2, 2], sched.clone());
        // T1 (turns_remaining = 3 > fin_window = 2): #813, #162, and Drink #22 are ALL held!
        assert!(!env.last_mask[0], "#813 should be held on T1 (rem=3 > 2)");
        assert!(!env.last_mask[1], "#162 should be held on T1 (rem=3 > 2)");
        assert!(env.last_mask[2], "Filler should be playable on T1");
        assert!(!env.last_mask[3], "Tutor #22 should be held on T1");

        // Now reset with T1 hand = [c_fill, c_fill, c_fill] and T2 draw = [c162, c_fill, c_fill], c813 on bottom
        env.reset_env_deterministic(0, &[2, 2, 2, 1, 2, 2, 0], sched);
        // Play filler on T1 -> advances to T2 (turns_remaining = 2 <= fin_window)
        let (_r, done, _info) = env.step_env(2).unwrap();
        assert!(!done);
        assert_eq!(env.sim.turns_remaining, 2);
        // T2 hand has c162 (action 1), c_fill (action 2); c813 is in draw_pile
        assert!(env.last_mask[1], "#162 should be unlocked in finisher window");
        assert!(env.last_mask[3], "Drink #22 should be unlocked in finisher window");

        // Play #162 -> double_card_effect_cards == 1, card_uses_remaining == 1
        // Armed 2x + #813 in draw_pile + Tutor #22 available => narrow_armed_or_combo forces Tutor #22 ONLY!
        let (_r, done, _info) = env.step_env(1).unwrap();
        assert!(!done);
        assert_eq!(env.sim.double_card_effect_cards, 1);
        assert_eq!(env.last_mask, vec![false, false, false, true, false]);

        // Use Tutor #22 -> tutors #813 into hand => narrow_armed_or_combo forces #813 ONLY!
        let (_r, done, _info) = env.step_env(3).unwrap();
        assert!(!done);
        assert_eq!(env.last_mask, vec![true, false, false, false, false]);

        // Play #813 with armed 2x (cards_used == 2 before play: filler + #162):
        // Each execution scores 5 + 2*2 = 9; 2x fires twice => +18 (total score = 1 + 18 = 19)
        let (_r, done, info) = env.step_env(0).unwrap();
        assert!(!done);
        assert_eq!(env.sim.double_card_effect_cards, 0);
        assert_eq!(info.score, 19);
    }

    #[test]
    fn test_dynamic_card_slots_spawning_forced_queue_hand_cap_and_collision_spill() {
        use crate::ir::{DrinkIR, DrinkSlotIR, DrinkTagsIR};

        // Static deck cards:
        // def 0: #247 (AddRandomUpgradedToHand { ssr_only: false }; cardUsesRemaining += 1) -> slot 0
        let mut c247 = make_base_card(0, 247, 246, "HanaMoyu+", 0);
        c247.card_type = CardType::Mental;
        c247.rarity = Rarity::SSR;
        c247.tags.has_unconditional_card_uses_gain = true;
        c247.tags.has_card_uses_dsl = true;
        c247.action_blocks = vec![BlockIR {
            actions: vec![
                ActionIR::AddRandomUpgradedToHand { ssr_only: false },
                ActionIR::AddCardUses {
                    rhs: ExprIR::Num { value: 1.0 },
                },
            ],
            ..Default::default()
        }];

        // def 1: Filler card -> slot 1
        let mut c_fill = make_base_card(1, 14, 14, "Filler", 1);
        c_fill.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 2.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        // Dynamic pool cards (dynamic_card_slots = [2, 3, 4, 5, 6]):
        // def 2: MentalA -> dyn[1] = slot 3 (score += 10)
        let mut c_ment_a = make_base_card(2, 901, 900, "DynMentalA+", 3);
        c_ment_a.card_type = CardType::Mental;
        c_ment_a.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 10.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        // def 3: MentalB -> ALSO maps to dyn[1] = slot 3 (collision spills to dyn[4] = slot 6!)
        let mut c_ment_b = make_base_card(3, 903, 902, "DynMentalB+", 3);
        c_ment_b.card_type = CardType::Mental;
        c_ment_b.action_blocks = vec![BlockIR {
            actions: vec![ActionIR::AssignScore {
                rhs: ExprIR::Num { value: 25.0 },
                uses_gi: false,
                uses_mot: false,
                uses_genki: false,
            }],
            ..Default::default()
        }];

        // def 4: SSR Active limit=1 -> dyn[3] = slot 5, with passive cardUsed trigger (+3 genki)
        let mut c_ssr = make_base_card(4, 905, 904, "DynSsrActive+", 5);
        c_ssr.card_type = CardType::Active;
        c_ssr.rarity = Rarity::SSR;
        c_ssr.limit_count = Some(1);
        c_ssr.passive_triggers = vec![BlockIR {
            phase: Some(Phase::CardUsed),
            actions: vec![ActionIR::AssignFixedGenki {
                rhs: ExprIR::Num { value: 3.0 },
            }],
            ..Default::default()
        }];

        // Drink 0: #19 Aojiru (AddRandomUpgradedToHand { ssr_only: true }) -> action 7
        let d19 = DrinkIR {
            def_id: 0,
            drink_id: 19,
            name: "Aojiru19".into(),
            rarity: Rarity::SSR,
            obs_idx: 0,
            action_id: 7,
            tags: DrinkTagsIR::default(),
            action_blocks: vec![BlockIR {
                actions: vec![ActionIR::AddRandomUpgradedToHand { ssr_only: true }],
                ..Default::default()
            }],
        };

        let sched = vec![TurnSpecIR {
            attribute: "Vo".into(),
            multiplier: 1.0,
        }];
        let ir = CompiledIR {
            ir_version: IR_VERSION,
            battle: BattleIR {
                plan: Plan::Sense,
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
                total_turns: 1,
                turn_schedule: sched.clone(),
                randomize_turn_schedule: false,
                turn_schedule_attr_multipliers: vec![],
                turn_schedule_counts: vec![],
                skip_start_of_stage_stat_items: false,
                has_consumed_genki_engine_idol_or_item: false,
                pad_deck_to_min_cards: 0,
                pad_deck_p_item_id: None,
                basic_padding_def_ids: vec![],
                random_upgraded_card_pool: vec![2, 3, 4],
                random_upgraded_ssr_pool: vec![4],
                score_scale: 1_000_000.0,
                finisher_play_max_turns_remaining: 2,
                prune_dominated_free_actions: false,
                motivation_cost_weight: 0.0,
                kimegao_play_max_turns_remaining: 5,
                senobi_play_min_turns_remaining: 5,
                senobi_play_max_turns_remaining: 6,
                card_defs: vec![c247, c_fill, c_ment_a, c_ment_b, c_ssr],
                initial_deck: vec![0, 0, 1],
                drink_defs: vec![d19],
                initial_drinks: vec![0, 0],
                p_items: vec![],
            },
            codec: CodecIR {
                num_actions: 9,
                num_card_slots: 7, // 2 static + 5 dynamic [2,3,4,5,6]
                num_drink_slots: 1,
                end_turn_action_id: 8,
                dynamic_card_slots: vec![2, 3, 4, 5, 6],
                card_slots: vec![
                    CardSlotIR { action_id: 0, card_id: 247, free_extra_use: false, exiles_trouble: false, label: "#247".into() },
                    CardSlotIR { action_id: 1, card_id: 14, free_extra_use: false, exiles_trouble: false, label: "#14".into() },
                ],
                drink_slots: vec![DrinkSlotIR {
                    action_id: 7,
                    obs_idx: 0,
                    drink_id: 19,
                    label: "Aojiru19".into(),
                }],
            },
            features: FeatureSpecIR {
                scalar_dims: 162,
                num_drink_slots: 1,
                num_card_slots: 7,
                obs_dim: 162 + 1 + 35,
                p_item_probes: PItemProbesIR::default(),
            },
            ppo: None,
        };

        // Round-trip through JSON verifying exact wire format of AddRandomUpgradedToHand
        let json = serde_json::to_string(&ir).unwrap();
        assert!(json.contains("\"op\":\"add_random_upgraded_to_hand\",\"ssr_only\":false"));
        assert!(json.contains("\"op\":\"add_random_upgraded_to_hand\",\"ssr_only\":true"));
        let parsed = CompiledIR::from_json_str(&json).unwrap();

        let mut env = RustBattleEnvCore::new(Arc::new(parsed));
        env.reset_env_deterministic(0, &[0, 0, 1], sched);
        // Queue forced spawns: MentalA (def 2), MentalB (def 3), DynSsrActive (def 4), extra sentinel (def 2)
        env.set_forced_random_card_def_ids(vec![2, 3, 4, 2]);
        assert_eq!(env.sim.hand.len(), 3);

        // 1) Play first #247 (hand 3 -> pop 1 -> 2 -> spawn MentalA -> 3, card_uses_remaining still 1)
        let (_r, done, _info) = env.step_env(0).unwrap();
        assert!(!done);
        assert_eq!(env.sim.hand.len(), 3);
        assert!(env.last_mask[3], "MentalA should occupy dyn[1] = slot 3");
        assert!(!env.last_mask[6], "dyn[4] spill slot should still be empty");

        // 2) Play second #247 (hand 3 -> pop 1 -> 2 -> spawn MentalB -> 3)
        // Both MentalA (card_id 901) and MentalB (card_id 903) map to dyn[1] = slot 3 -> MentalB spills to dyn[4] = slot 6!
        let (_r, done, _info) = env.step_env(0).unwrap();
        assert!(!done);
        assert_eq!(env.sim.hand.len(), 3);
        assert!(env.last_mask[3], "MentalA remains on slot 3");
        assert!(env.last_mask[6], "MentalB collides on slot 3 and must spill to dyn[4] = slot 6");

        // Verify obs zone multiset puts BOTH MentalA and MentalB into slot 3 (hand_playable) matching rl_env.py
        let hp_off = 162 + 1;
        assert!((env.last_obs[hp_off + 3] - 2.0).abs() < 1e-12);

        // 3) Drink #19 spawns DynSsrActive (def 4 -> slot 5) with passive cardUsed trigger (hand 3 -> 4)
        let (_r, done, _info) = env.step_env(7).unwrap();
        assert!(!done);
        assert_eq!(env.sim.hand.len(), 4);
        assert!(env.last_mask[5], "DynSsrActive should occupy dyn[3] = slot 5");

        // 4) Drink second #19 fills hand to MAX_HAND_SIZE == 5 (consumes sentinel def 2)
        env.set_forced_random_card_def_ids(vec![4, 3]);
        let (_r, done, _info) = env.step_env(7).unwrap();
        assert!(!done);
        assert_eq!(env.sim.hand.len(), MAX_HAND_SIZE);
        assert_eq!(env.sim.forced_random_card_def_ids.len(), 1);

        // Manually invoke AddRandomUpgradedToHand at MAX_HAND_SIZE == 5 -> MUST NOT spawn or consume queue!
        env.sim.exec_single_action(
            &ActionIR::AddRandomUpgradedToHand { ssr_only: true },
            None,
            -19,
            None,
        );
        assert_eq!(env.sim.hand.len(), MAX_HAND_SIZE);
        assert_eq!(env.sim.forced_random_card_def_ids.len(), 1);

        // 5) Play spilled MentalB on action 6 -> scores 25 AND triggers passive cardUsed (+3 genki * 2 copies of DynSsrActive = +6)!
        let (_r, done, info) = env.step_env(6).unwrap();
        assert!(done);
        assert_eq!(info.score, 25);
        assert_eq!(env.sim.genki, 6);
    }
}
