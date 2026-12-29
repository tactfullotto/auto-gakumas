//! High-performance bytecode-driven Gakumas battle simulator matching `demo/sim/battle_simulator.py`
//! and `demo/sim/plan_rules.py` 1:1.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use serde::Serialize;

use crate::ir::{
    ActionIR, AddCardDest, AssignOp, BinOp, BlockIR, BuffKey, CardIR, CardType, CmpOp, CompiledIR,
    CostVar, DrinkIR, ExprIR, MoveCardsMode, MultKind, Phase, Plan, Rarity, SimStateSnapshotIR,
    SourceType, StateVar, StrOperandIR, StrVar, TargetIR, TimedBuffKind, TurnSpecIR, UseFreeMode,
    Zone, NUM_BUFF_KEYS,
};
use crate::math::{ceil_int, FastRng};

pub const MAX_HAND_SIZE: usize = 5;
pub const TURN_DRAW: usize = 3;

#[derive(Clone, Debug, Default)]
pub struct CardGrowth {
    pub g_cost: f64,
    pub g_typed_cost: f64,
    pub g_stamina_cost: f64,
    pub g_score: f64,
    pub g_score_by_gi: f64,
    pub g_score_by_mot: f64,
    pub g_score_by_genki: f64,
    pub g_score_times: f64,
    pub g_genki: f64,
    pub g_good_condition_turns: f64,
    pub g_perfect_condition_turns: f64,
    pub g_concentration: f64,
    pub g_good_impression_turns: f64,
    pub g_motivation: f64,
    pub g_full_power_charge: f64,
    pub g_half_cost_turns: f64,
}

impl CardGrowth {
    fn apply(&mut self, field: &str, op: AssignOp, val: f64) {
        let slot = match field {
            "g.cost" => &mut self.g_cost,
            "g.typedCost" => &mut self.g_typed_cost,
            "g.staminaCost" => &mut self.g_stamina_cost,
            "g.score" => &mut self.g_score,
            "g.scoreByGoodImpressionTurns" => &mut self.g_score_by_gi,
            "g.scoreByMotivation" => &mut self.g_score_by_mot,
            "g.scoreByGenki" => &mut self.g_score_by_genki,
            "g.scoreTimes" => &mut self.g_score_times,
            "g.genki" => &mut self.g_genki,
            "g.goodConditionTurns" => &mut self.g_good_condition_turns,
            "g.perfectConditionTurns" => &mut self.g_perfect_condition_turns,
            "g.concentration" => &mut self.g_concentration,
            "g.goodImpressionTurns" => &mut self.g_good_impression_turns,
            "g.motivation" => &mut self.g_motivation,
            "g.fullPowerCharge" => &mut self.g_full_power_charge,
            "g.halfCostTurns" => &mut self.g_half_cost_turns,
            _ => return,
        };
        match op {
            AssignOp::Assign => *slot = val,
            AssignOp::AddAssign => *slot += val,
            AssignOp::SubAssign => *slot -= val,
            AssignOp::MulAssign => *slot *= val,
            AssignOp::DivAssign => {
                if val != 0.0 {
                    *slot /= val;
                }
            }
        }
    }

    fn get_buff_growth(&self, key: BuffKey) -> f64 {
        match key {
            BuffKey::GoodConditionTurns => self.g_good_condition_turns,
            BuffKey::PerfectConditionTurns => self.g_perfect_condition_turns,
            BuffKey::Concentration => self.g_concentration,
            BuffKey::GoodImpressionTurns => self.g_good_impression_turns,
            BuffKey::Motivation => self.g_motivation,
            BuffKey::FullPowerCharge => self.g_full_power_charge,
            BuffKey::HalfCostTurns => self.g_half_cost_turns,
            _ => 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CardInstance {
    pub uid: i64,
    pub def_id: usize,
    pub growth: Option<Box<CardGrowth>>,
}

#[derive(Clone, Debug)]
pub struct ActiveTrigger {
    pub owner_uid: i64,
    pub counter_key: i64,
    pub p_item_id: Option<i32>,
    pub phase: Phase,
    pub limit: Option<i32>,
    pub ttl: Option<i32>,
    pub delay: Option<i32>,
    pub group: i32,
    pub triggers_count: i32,
    pub is_passive_card_effect: bool,
    pub is_card_reservation: bool,
    pub grants_double_card_effect: bool,
    pub counts_in_dsl_rem_obs: bool,
    pub is_hardcoded_p_item_priority: bool,
    pub block: BlockIR,
}

impl ActiveTrigger {
    /// True for stage P-item triggers that execute via hardcoded handlers in Python
    /// (so they are absent from Python's `sim.triggers` list).
    #[inline]
    pub fn is_hardcoded_p_item_trigger(&self) -> bool {
        self.is_hardcoded_p_item_priority
            || (self.p_item_id.is_some() && !self.counts_in_dsl_rem_obs)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metamorphosis {
    None,
    Preparation,
    Performance,
}

impl Metamorphosis {
    pub fn as_str(self) -> &'static str {
        match self {
            Metamorphosis::None => "none",
            Metamorphosis::Preparation => "metamorphosisPreparation",
            Metamorphosis::Performance => "metamorphosisPerformance",
        }
    }

    pub fn from_name(name: &str) -> Self {
        match name {
            "metamorphosisPreparation" => Metamorphosis::Preparation,
            "metamorphosisPerformance" => Metamorphosis::Performance,
            _ => Metamorphosis::None,
        }
    }
}

fn extract_turns_elapsed_eq_expr(expr: &ExprIR) -> Option<i32> {
    match expr {
        ExprIR::Cmp {
            cmp_op: CmpOp::Eq,
            left,
            right,
        } => match (left.as_ref(), right.as_ref()) {
            (
                ExprIR::Var {
                    name: StateVar::TurnsElapsed,
                },
                ExprIR::Num { value },
            )
            | (
                ExprIR::Num { value },
                ExprIR::Var {
                    name: StateVar::TurnsElapsed,
                },
            ) => Some(value.round() as i32),
            _ => None,
        },
        ExprIR::Bin {
            bin_op: BinOp::And,
            left,
            right,
        } => extract_turns_elapsed_eq_expr(left).or_else(|| extract_turns_elapsed_eq_expr(right)),
        _ => None,
    }
}

fn extract_turns_elapsed_eq(conds: &[ExprIR]) -> Option<i32> {
    for c in conds {
        if let Some(k) = extract_turns_elapsed_eq_expr(c) {
            return Some(k);
        }
    }
    None
}

#[derive(Clone, Debug)]
pub struct ConditionSnapshot {
    pub buffs: [i64; NUM_BUFF_KEYS],
    pub stamina: i64,
    pub genki: i64,
    pub score: i64,
    pub turns_elapsed: i32,
    pub turns_remaining: i32,
    pub turn_cards_used: i32,
    pub cards_used: i32,
    pub active_cards_used: i32,
    pub card_effect_counters: HashMap<i64, i64>,
    pub card_turn_counters: HashMap<i64, i64>,
    pub hand_uids: Vec<i64>,
    pub deck_uids: Vec<i64>,
    pub discard_uids: Vec<i64>,
    pub exhaust_uids: Vec<i64>,
    pub all_active_uids: Vec<i64>,
    pub card_rarity: &'static str,
    pub card_type: &'static str,
    pub used_card_id: i32,
    pub used_card_base_id: i32,
    pub moved_card_id: i32,
    pub moved_card_base_id: i32,
    pub last_used_card_type: &'static str,
    pub is_direct_effect: bool,
    pub consumed_genki: i64,
    pub consumed_stamina: i64,
    pub consumed_good_impression_turns: i64,
    pub good_condition_turns_delta: i64,
    pub concentration_delta: i64,
    pub good_impression_turns_delta: i64,
    pub motivation_delta: i64,
    pub genki_delta: i64,
    pub stamina_delta: i64,
    pub parent_phase: &'static str,
    pub card_source_type: &'static str,
    pub used_card_def_id: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct PostCardRes {
    stamina: i64,
    genki: i64,
    mot: i64,
    gi: i64,
    conc: i64,
    gc: i64,
    nullify_all: i64,
    nullify_act: i64,
    cost_red_delta: i64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MotivationEconomy {
    pub spenders_count: i32,
    pub spenders_total_cost: i32,
    pub gainers_count: i32,
    pub unplayable_mot_in_hand: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimAction {
    Card(usize),
    Drink(usize),
    EndTurn,
}

#[derive(Clone, Debug, Serialize)]
pub struct DebugStateSnapshot {
    pub turn: i32,
    pub turns_elapsed: i32,
    pub turns_remaining: i32,
    pub card_uses_remaining: i32,
    pub turn_cards_used: i32,
    pub cards_used: i32,
    pub active_cards_used: i32,
    pub stamina: i64,
    pub max_stamina: i64,
    pub genki: i64,
    pub score: i64,
    pub consumed_genki: i64,
    pub consumed_stamina: i64,
    pub consumed_good_impression_turns: i64,
    pub extra_turns_granted: i32,
    pub pinned_top_deck_count: usize,
    pub double_card_effect_cards: i32,
    pub metamorphosis: &'static str,
    pub buffs: HashMap<String, i64>,
    pub total_gi_effect_buff: f64,
    pub perm_gi_effect_buff: f64,
    pub total_gi_gain_buff: f64,
    pub total_score_buff: f64,
    pub total_score_debuff: f64,
    pub total_conc_effect_buff: f64,
    pub total_conc_gain_buff: f64,
    pub total_conc_addition_buff: i64,
    pub total_gc_gain_buff: f64,
    pub total_gc_addition_buff: i64,
    pub extra_gi_eot_triggers: i64,
    pub hand_card_ids: Vec<i32>,
    pub draw_card_ids: Vec<i32>,
    pub discard_card_ids: Vec<i32>,
    pub exhaust_card_ids: Vec<i32>,
    pub available_drink_ids: Vec<i32>,
    pub reshuffle_count: i32,
    pub active_trigger_count: usize,
    pub p_item_trigger_counts: HashMap<i32, i32>,
}

#[derive(Clone)]
pub struct BattleSim {
    pub ir: Arc<CompiledIR>,
    pub rng: FastRng,
    pub seed: i64,

    pub turn: i32,
    pub turns_elapsed: i32,
    pub turns_remaining: i32,
    pub card_uses_remaining: i32,
    pub stamina: i64,
    pub max_stamina: i64,
    pub genki: i64,
    pub consumed_genki: i64,
    pub consumed_stamina: i64,
    pub consumed_good_impression_turns: i64,
    pub extra_turns_granted: i32,
    pub score: i64,

    pub buffs: [i64; NUM_BUFF_KEYS],
    pub fresh_turn_stat_buffs: [bool; NUM_BUFF_KEYS],
    pub in_unfresh_phase: bool,

    pub perm_gi_effect_buff: f64,
    pub perm_score_buff: f64,
    pub concentration_multiplier: f64,
    pub good_condition_multiplier: f64,
    pub motivation_multiplier: f64,
    pub perm_conc_effect_buff: f64,
    pub perm_gc_gain_buff: f64,
    pub perm_conc_gain_buff: f64,

    pub timed_gi_effect_buffs: Vec<(f64, i32, bool)>,
    pub timed_gi_gain_buffs: Vec<(f64, i32, bool)>,
    pub timed_score_buffs: Vec<(f64, i32, bool)>,
    pub timed_extra_gi_eot: Vec<(i64, i32, bool)>,
    pub timed_conc_effect_buffs: Vec<(f64, i32, bool)>,
    pub timed_gc_gain_buffs: Vec<(f64, i32, bool)>,
    pub timed_gc_addition_buffs: Vec<(i64, i32, bool)>,
    pub timed_conc_gain_buffs: Vec<(f64, i32, bool)>,
    pub timed_conc_addition_buffs: Vec<(i64, i32, bool)>,
    pub timed_mot_addition_buffs: Vec<(i64, i32, bool)>,
    pub timed_mot_gain_buffs: Vec<(f64, i32, bool)>,
    pub timed_score_debuffs: Vec<(f64, i32, bool)>,

    pub metamorphosis: Metamorphosis,

    pub good_condition_turns_delta: i64,
    pub concentration_delta: i64,
    pub good_impression_turns_delta: i64,
    pub motivation_delta: i64,
    pub genki_delta: i64,
    pub stamina_delta: i64,

    pub double_card_effect_cards: i32,
    pub retrigger_claimed_this_card: bool,
    pub turn_cards_used: i32,
    pub cards_used: i32,
    pub active_cards_used: i32,
    pub phase: Option<Phase>,
    pub parent_phase: Option<Phase>,
    pub current_change_is_direct: bool,
    pub active_reservation_is_card: bool,
    pub free_card_uses: i32,
    pub buff_cost_consumed: bool,

    pub p_item_trigger_counts: HashMap<i32, i32>,
    pub p_item_max_triggers: HashMap<i32, Option<i32>>,

    pub memory_extra_used_uids: HashSet<i64>,
    pub memory_exile_used_uids: HashSet<i64>,
    pub memory_extra_used_base_ids: HashSet<i32>,
    pub memory_extra_use_counts: HashMap<i32, i32>,
    pub memory_exile_used_base_ids: HashSet<i32>,

    pub card_effect_counters: HashMap<i64, i64>,
    pub card_turn_counters: HashMap<i64, i64>,
    pub next_counter_key: i64,

    pub has_any_motivation_card: bool,
    pub instances: Vec<CardInstance>,
    pub hand: Vec<i64>,
    pub draw_pile: Vec<i64>,
    pub pinned_top_deck_count: usize,
    pub discard_pile: Vec<i64>,
    pub exhaust_pile: Vec<i64>,
    pub used_card: Option<i64>,
    pub last_used_card: Option<i64>,
    pub moved_card: Option<i64>,
    pub available_drinks: Vec<usize>, // indices into ir.battle.drink_defs

    pub triggers: Vec<ActiveTrigger>,
    pub reshuffle_count: i32,
    pub turn_schedule: Vec<TurnSpecIR>,
    pub forced_random_card_def_ids: VecDeque<usize>,
}

impl BattleSim {
    pub fn new(ir: Arc<CompiledIR>, seed: i64) -> Self {
        let mut sim = Self::create_blank(ir, seed);
        sim.reset(seed);
        sim
    }

    fn create_blank(ir: Arc<CompiledIR>, seed: i64) -> Self {
        let mut p_item_max_triggers = HashMap::new();
        for it in &ir.battle.p_items {
            p_item_max_triggers.insert(it.item_id, it.max_triggers);
        }
        Self {
            ir,
            rng: FastRng::seed_from_i64(seed),
            seed,
            turn: 1,
            turns_elapsed: 0,
            turns_remaining: 0,
            card_uses_remaining: 1,
            stamina: 0,
            max_stamina: 1,
            genki: 0,
            consumed_genki: 0,
            consumed_stamina: 0,
            consumed_good_impression_turns: 0,
            extra_turns_granted: 0,
            score: 0,
            buffs: [0; NUM_BUFF_KEYS],
            fresh_turn_stat_buffs: [false; NUM_BUFF_KEYS],
            in_unfresh_phase: true,
            perm_gi_effect_buff: 0.0,
            perm_score_buff: 0.0,
            concentration_multiplier: 1.0,
            good_condition_multiplier: 1.0,
            motivation_multiplier: 1.0,
            perm_conc_effect_buff: 0.0,
            perm_gc_gain_buff: 0.0,
            perm_conc_gain_buff: 0.0,
            timed_gi_effect_buffs: Vec::with_capacity(8),
            timed_gi_gain_buffs: Vec::with_capacity(4),
            timed_score_buffs: Vec::with_capacity(4),
            timed_extra_gi_eot: Vec::with_capacity(4),
            timed_conc_effect_buffs: Vec::with_capacity(4),
            timed_gc_gain_buffs: Vec::with_capacity(4),
            timed_gc_addition_buffs: Vec::with_capacity(4),
            timed_conc_gain_buffs: Vec::with_capacity(4),
            timed_conc_addition_buffs: Vec::with_capacity(4),
            timed_mot_addition_buffs: Vec::with_capacity(4),
            timed_mot_gain_buffs: Vec::with_capacity(4),
            timed_score_debuffs: Vec::with_capacity(4),
            metamorphosis: Metamorphosis::None,
            good_condition_turns_delta: 0,
            concentration_delta: 0,
            good_impression_turns_delta: 0,
            motivation_delta: 0,
            genki_delta: 0,
            stamina_delta: 0,
            double_card_effect_cards: 0,
            retrigger_claimed_this_card: false,
            turn_cards_used: 0,
            cards_used: 0,
            active_cards_used: 0,
            phase: None,
            parent_phase: None,
            current_change_is_direct: false,
            active_reservation_is_card: false,
            free_card_uses: 0,
            buff_cost_consumed: false,
            p_item_trigger_counts: HashMap::with_capacity(16),
            p_item_max_triggers,
            memory_extra_used_uids: HashSet::with_capacity(8),
            memory_exile_used_uids: HashSet::with_capacity(8),
            memory_extra_used_base_ids: HashSet::with_capacity(8),
            memory_extra_use_counts: HashMap::with_capacity(8),
            memory_exile_used_base_ids: HashSet::with_capacity(8),
            card_effect_counters: HashMap::with_capacity(16),
            card_turn_counters: HashMap::with_capacity(16),
            next_counter_key: -100_000,
            has_any_motivation_card: false,
            instances: Vec::with_capacity(32),
            hand: Vec::with_capacity(MAX_HAND_SIZE),
            draw_pile: Vec::with_capacity(32),
            pinned_top_deck_count: 0,
            discard_pile: Vec::with_capacity(32),
            exhaust_pile: Vec::with_capacity(32),
            used_card: None,
            last_used_card: None,
            moved_card: None,
            available_drinks: Vec::with_capacity(6),
            triggers: Vec::with_capacity(32),
            reshuffle_count: 0,
            turn_schedule: Vec::with_capacity(16),
            forced_random_card_def_ids: VecDeque::new(),
        }
    }

    fn reset_common_state(&mut self, seed: i64) {
        let b = &self.ir.battle;
        self.rng = FastRng::seed_from_i64(seed);
        self.seed = seed;

        self.turn = 1;
        self.turns_elapsed = 0;
        self.turns_remaining = b.total_turns;
        self.card_uses_remaining = 1;
        self.stamina = b.initial_stamina as i64;
        self.max_stamina = b.max_stamina as i64;
        self.genki = b.initial_genki as i64;
        self.consumed_genki = 0;
        self.consumed_stamina = 0;
        self.consumed_good_impression_turns = 0;
        self.extra_turns_granted = 0;
        self.score = 0;

        self.buffs = [0; NUM_BUFF_KEYS];
        self.buffs[BuffKey::GoodImpressionTurns.idx()] = b.initial_good_impression as i64;
        self.buffs[BuffKey::Motivation.idx()] = b.initial_motivation as i64;
        self.buffs[BuffKey::GoodConditionTurns.idx()] = b.initial_good_condition as i64;
        self.buffs[BuffKey::PerfectConditionTurns.idx()] = b.initial_perfect_condition as i64;
        self.buffs[BuffKey::Concentration.idx()] = b.initial_concentration as i64;
        self.buffs[BuffKey::FullPowerCharge.idx()] = b.initial_full_power_charge as i64;

        self.fresh_turn_stat_buffs = [false; NUM_BUFF_KEYS];
        self.in_unfresh_phase = true;

        self.perm_gi_effect_buff = 0.0;
        self.perm_score_buff = b.initial_score_buff;
        self.concentration_multiplier = 1.0;
        self.good_condition_multiplier = 1.0;
        self.motivation_multiplier = 1.0;
        self.perm_conc_effect_buff = 0.0;
        self.perm_gc_gain_buff = 0.0;
        self.perm_conc_gain_buff = 0.0;

        self.timed_gi_effect_buffs.clear();
        self.timed_gi_gain_buffs.clear();
        self.timed_score_buffs.clear();
        self.timed_extra_gi_eot.clear();
        self.timed_conc_effect_buffs.clear();
        self.timed_gc_gain_buffs.clear();
        self.timed_gc_addition_buffs.clear();
        self.timed_conc_gain_buffs.clear();
        self.timed_conc_addition_buffs.clear();
        self.timed_mot_addition_buffs.clear();
        self.timed_mot_gain_buffs.clear();
        self.timed_score_debuffs.clear();

        self.metamorphosis = Metamorphosis::None;
        self.good_condition_turns_delta = 0;
        self.concentration_delta = 0;
        self.good_impression_turns_delta = 0;
        self.motivation_delta = 0;
        self.genki_delta = 0;
        self.stamina_delta = 0;

        self.double_card_effect_cards = 0;
        self.retrigger_claimed_this_card = false;
        self.turn_cards_used = 0;
        self.cards_used = 0;
        self.active_cards_used = 0;
        self.phase = None;
        self.parent_phase = None;
        self.current_change_is_direct = false;
        self.active_reservation_is_card = false;
        self.free_card_uses = 0;
        self.buff_cost_consumed = false;

        self.p_item_trigger_counts.clear();
        for it in &b.p_items {
            self.p_item_trigger_counts.insert(it.item_id, 0);
        }

        self.memory_extra_used_uids.clear();
        self.memory_exile_used_uids.clear();
        self.memory_extra_used_base_ids.clear();
        self.memory_extra_use_counts.clear();
        self.memory_exile_used_base_ids.clear();

        self.card_effect_counters.clear();
        self.card_turn_counters.clear();
        self.next_counter_key = -100_000;

        self.has_any_motivation_card = false;
        self.instances.clear();
        self.hand.clear();
        self.draw_pile.clear();
        self.pinned_top_deck_count = 0;
        self.discard_pile.clear();
        self.exhaust_pile.clear();
        self.used_card = None;
        self.last_used_card = None;
        self.moved_card = None;
        self.available_drinks.clear();
        self.available_drinks.extend_from_slice(&b.initial_drinks);

        self.triggers.clear();
        self.reshuffle_count = 0;
        self.forced_random_card_def_ids.clear();
    }

    pub fn set_forced_random_card_def_ids(&mut self, def_ids: Vec<usize>) {
        self.forced_random_card_def_ids = VecDeque::from(def_ids);
    }

    pub fn reset(&mut self, seed: i64) {
        self.reset_common_state(seed);

        let b = &self.ir.battle;
        if b.randomize_turn_schedule
            && b.turn_schedule_attr_multipliers.len() == 3
            && b.turn_schedule_counts.len() == 3
        {
            self.turn_schedule = generate_stage_turn_schedule(
                &mut self.rng,
                &b.turn_schedule_attr_multipliers,
                &b.turn_schedule_counts,
                true,
            );
        } else {
            self.turn_schedule = b.turn_schedule.clone();
        }

        let initial_deck = b.initial_deck.clone();
        let mut init_cards: Vec<i64> = Vec::with_capacity(initial_deck.len());
        let mut rest_cards: Vec<i64> = Vec::with_capacity(initial_deck.len());
        for def_id in initial_deck {
            let uid = self.new_instance(def_id);
            self.register_passive_effects_for_card(uid);
            if self.card_def_by_uid(uid).force_initial_hand {
                init_cards.push(uid);
            } else {
                rest_cards.push(uid);
            }
        }

        // startOfStage P-item deck padding (#429 H.I.F応援棒（黄）)
        let pad_min = self.ir.battle.pad_deck_to_min_cards as usize;
        let total_cards = init_cards.len() + rest_cards.len();
        if pad_min > 0 && total_cards < pad_min && !self.ir.battle.basic_padding_def_ids.is_empty() {
            let needed = pad_min - total_cards;
            let basic_len = self.ir.battle.basic_padding_def_ids.len();
            for _ in 0..needed {
                let pick = self.rng.gen_range_usize(basic_len);
                let bdef = self.ir.battle.basic_padding_def_ids[pick];
                let buid = self.new_instance(bdef);
                self.register_passive_effects_for_card(buid);
                rest_cards.push(buid);
            }
            if let Some(pid) = self.ir.battle.pad_deck_p_item_id {
                *self.p_item_trigger_counts.entry(pid).or_insert(0) += 1;
            }
        }

        self.rng.shuffle(&mut rest_cards);
        self.draw_pile.clear();
        self.draw_pile.extend_from_slice(&init_cards);
        self.draw_pile.extend_from_slice(&rest_cards);

        self.register_p_item_triggers();
        self.fire_phase(Phase::StartOfStage, None, None, Some(false));
        self.fire_phase(Phase::AfterStartOfStage, None, None, Some(false));
        self.start_turn(true);
    }

    /// Deterministic reset for 1:1 parity testing against Python `HeadlessBattleSimulator`.
    /// Sets exact pre-draw `draw_pile` (by `def_id`) and exact `turn_schedule` BEFORE
    /// `startOfStage` / `afterStartOfStage` / `_start_turn(is_first_turn=True)`.
    pub fn reset_deterministic(
        &mut self,
        seed: i64,
        draw_pile_def_ids: &[usize],
        turn_schedule: Vec<TurnSpecIR>,
    ) {
        self.reset_common_state(seed);
        self.turn_schedule = turn_schedule;
        self.draw_pile.clear();
        for &def_id in draw_pile_def_ids {
            let uid = self.new_instance(def_id);
            self.register_passive_effects_for_card(uid);
            self.draw_pile.push(uid);
        }
        if self.ir.battle.pad_deck_to_min_cards > 0
            && self.ir.battle.initial_deck.len() < (self.ir.battle.pad_deck_to_min_cards as usize)
            && draw_pile_def_ids.len() > self.ir.battle.initial_deck.len()
        {
            if let Some(pid) = self.ir.battle.pad_deck_p_item_id {
                *self.p_item_trigger_counts.entry(pid).or_insert(0) += 1;
            }
        }
        self.register_p_item_triggers();
        self.fire_phase(Phase::StartOfStage, None, None, Some(false));
        self.fire_phase(Phase::AfterStartOfStage, None, None, Some(false));
        self.start_turn(true);
    }

    /// Reconstruct an exact mid-battle `BattleSim` from a serialized `SimStateSnapshotIR`.
    /// Handles `extra_card_defs` extensions, dense 1-based card instances + `CardGrowth`,
    /// all 26 buffs + 12 timed buff lists, and zero-duplication reconstruction of hardcoded
    /// stage P-item triggers merged with serialized non-hardcoded `snap.triggers`.
    pub fn from_state_snapshot(
        ir: Arc<CompiledIR>,
        snap: &SimStateSnapshotIR,
    ) -> Result<Self, String> {
        let eff_ir = if snap.extra_card_defs.is_empty() {
            Arc::clone(&ir)
        } else {
            let mut cloned_ir = (*ir).clone();
            cloned_ir.battle.card_defs.extend(snap.extra_card_defs.iter().cloned());
            Arc::new(cloned_ir)
        };

        let n_card_defs = eff_ir.battle.card_defs.len();
        let n_drink_defs = eff_ir.battle.drink_defs.len();
        let mut instances = Vec::with_capacity(snap.instances.len());
        let mut has_any_mot = snap.has_any_motivation_card;

        for (idx, ci) in snap.instances.iter().enumerate() {
            let expected_uid = (idx + 1) as i64;
            if ci.uid != expected_uid {
                return Err(format!(
                    "CardInstanceSnapshotIR uid mismatch at index {idx}: expected {expected_uid}, got {}",
                    ci.uid
                ));
            }
            if ci.def_id >= n_card_defs {
                return Err(format!(
                    "CardInstanceSnapshotIR def_id {} out of range [0, {n_card_defs})",
                    ci.def_id
                ));
            }
            let cdef = &eff_ir.battle.card_defs[ci.def_id];
            if cdef.tags.is_motivation_gainer || cdef.tags.has_motivation_cost {
                has_any_mot = true;
            }
            let growth = if ci.growth.is_empty() {
                None
            } else {
                let mut g = CardGrowth::default();
                for (k, &v) in &ci.growth {
                    g.apply(k, AssignOp::Assign, v);
                }
                Some(Box::new(g))
            };
            instances.push(CardInstance {
                uid: ci.uid,
                def_id: ci.def_id,
                growth,
            });
        }

        let max_uid = instances.len() as i64;
        let validate_uid = |uid: i64, label: &str| -> Result<(), String> {
            if uid < 1 || uid > max_uid {
                return Err(format!("{label} uid {uid} out of range [1, {max_uid}]"));
            }
            Ok(())
        };
        for &u in &snap.hand {
            validate_uid(u, "hand")?;
        }
        for &u in &snap.draw_pile {
            validate_uid(u, "draw_pile")?;
        }
        for &u in &snap.discard_pile {
            validate_uid(u, "discard_pile")?;
        }
        for &u in &snap.exhaust_pile {
            validate_uid(u, "exhaust_pile")?;
        }
        if let Some(u) = snap.used_card {
            validate_uid(u, "used_card")?;
        }
        if let Some(u) = snap.last_used_card {
            validate_uid(u, "last_used_card")?;
        }
        if let Some(u) = snap.moved_card {
            validate_uid(u, "moved_card")?;
        }
        for &d in &snap.available_drinks {
            if d >= n_drink_defs {
                return Err(format!(
                    "available_drinks def_id {d} out of range [0, {n_drink_defs})"
                ));
            }
        }

        let mut sim = Self::create_blank(Arc::clone(&eff_ir), 0);
        sim.turn = snap.turn;
        sim.turns_elapsed = snap.turns_elapsed;
        sim.turns_remaining = snap.turns_remaining;
        sim.card_uses_remaining = snap.card_uses_remaining;
        sim.stamina = snap.stamina;
        sim.max_stamina = snap.max_stamina.max(1);
        sim.genki = snap.genki;
        sim.consumed_genki = snap.consumed_genki;
        sim.consumed_stamina = snap.consumed_stamina;
        sim.consumed_good_impression_turns = snap.consumed_good_impression_turns;
        sim.extra_turns_granted = snap.extra_turns_granted;
        sim.score = snap.score;

        for (k, &v) in &snap.buffs {
            if let Some(bk) = BuffKey::from_name(k) {
                sim.buffs[bk.idx()] = v;
            }
        }
        for k in &snap.fresh_turn_stat_buffs {
            if let Some(bk) = BuffKey::from_name(k) {
                sim.fresh_turn_stat_buffs[bk.idx()] = true;
            }
        }
        sim.in_unfresh_phase = snap.in_unfresh_phase;

        sim.perm_gi_effect_buff = snap.perm_gi_effect_buff;
        sim.perm_score_buff = snap.perm_score_buff;
        sim.concentration_multiplier = snap.concentration_multiplier;
        sim.good_condition_multiplier = snap.good_condition_multiplier;
        sim.motivation_multiplier = snap.motivation_multiplier;
        sim.perm_conc_effect_buff = snap.perm_conc_effect_buff;
        sim.perm_gc_gain_buff = snap.perm_gc_gain_buff;
        sim.perm_conc_gain_buff = snap.perm_conc_gain_buff;

        sim.timed_gi_effect_buffs = snap.timed_gi_effect_buffs.clone();
        sim.timed_gi_gain_buffs = snap.timed_gi_gain_buffs.clone();
        sim.timed_score_buffs = snap.timed_score_buffs.clone();
        sim.timed_extra_gi_eot = snap.timed_extra_gi_eot.clone();
        sim.timed_conc_effect_buffs = snap.timed_conc_effect_buffs.clone();
        sim.timed_gc_gain_buffs = snap.timed_gc_gain_buffs.clone();
        sim.timed_gc_addition_buffs = snap.timed_gc_addition_buffs.clone();
        sim.timed_conc_gain_buffs = snap.timed_conc_gain_buffs.clone();
        sim.timed_conc_addition_buffs = snap.timed_conc_addition_buffs.clone();
        sim.timed_mot_addition_buffs = snap.timed_mot_addition_buffs.clone();
        sim.timed_mot_gain_buffs = snap.timed_mot_gain_buffs.clone();
        sim.timed_score_debuffs = snap.timed_score_debuffs.clone();

        sim.metamorphosis = Metamorphosis::from_name(&snap.metamorphosis);

        sim.good_condition_turns_delta = snap.good_condition_turns_delta;
        sim.concentration_delta = snap.concentration_delta;
        sim.good_impression_turns_delta = snap.good_impression_turns_delta;
        sim.motivation_delta = snap.motivation_delta;
        sim.genki_delta = snap.genki_delta;
        sim.stamina_delta = snap.stamina_delta;

        sim.double_card_effect_cards = snap.double_card_effect_cards;
        sim.turn_cards_used = snap.turn_cards_used;
        sim.cards_used = snap.cards_used;
        sim.active_cards_used = snap.active_cards_used;

        for it in &eff_ir.battle.p_items {
            sim.p_item_trigger_counts.entry(it.item_id).or_insert(0);
        }
        for (&k, &v) in &snap.p_item_trigger_counts {
            sim.p_item_trigger_counts.insert(k, v);
        }
        for (&k, &v) in &snap.p_item_max_triggers {
            sim.p_item_max_triggers.insert(k, v);
        }

        sim.memory_extra_used_uids = snap.memory_extra_used_uids.iter().copied().collect();
        sim.memory_exile_used_uids = snap.memory_exile_used_uids.iter().copied().collect();
        sim.memory_extra_used_base_ids = snap.memory_extra_used_base_ids.iter().copied().collect();
        sim.memory_extra_use_counts = snap.memory_extra_use_counts.clone();
        sim.memory_exile_used_base_ids = snap.memory_exile_used_base_ids.iter().copied().collect();

        sim.card_effect_counters = snap.card_effect_counters.clone();
        sim.card_turn_counters = snap.card_turn_counters.clone();
        sim.next_counter_key = snap.next_counter_key;
        sim.has_any_motivation_card = has_any_mot;

        sim.instances = instances;
        sim.hand = snap.hand.clone();
        sim.draw_pile = snap.draw_pile.clone();
        sim.pinned_top_deck_count = snap.pinned_top_deck_count.min(sim.draw_pile.len());
        sim.discard_pile = snap.discard_pile.clone();
        sim.exhaust_pile = snap.exhaust_pile.clone();
        sim.used_card = snap.used_card;
        sim.last_used_card = snap.last_used_card;
        sim.moved_card = snap.moved_card;
        sim.available_drinks = snap.available_drinks.clone();
        sim.reshuffle_count = snap.reshuffle_count;
        sim.turn_schedule = snap.turn_schedule.clone();

        // Reconstruct ONLY hardcoded stage P-item triggers from ir.battle.p_items
        // (non-hardcoded DSL stage P-item triggers come from snap.triggers with zero duplication).
        let skip_sos = eff_ir.battle.skip_start_of_stage_stat_items;
        let milestones_fired: HashSet<(i32, i32)> =
            snap.p_item_milestones_fired.iter().copied().collect();
        let stage_items: Vec<_> = eff_ir
            .battle
            .p_items
            .iter()
            .filter(|it| it.mode == "stage")
            .map(|it| (it.item_id, it.triggers.clone()))
            .collect();

        for (item_id, trigs) in stage_items {
            let ckey = -(item_id as i64);
            let mut hc_blocks: Vec<(Phase, BlockIR)> = Vec::new();
            for blk in trigs {
                let Some(phase) = blk.phase else { continue };
                if phase == Phase::StartOfStage && skip_sos {
                    continue;
                }
                let p_item_id = if blk.counts_as_p_item_trigger {
                    Some(item_id)
                } else {
                    None
                };
                let is_hc = blk.is_hardcoded_p_item_priority
                    || (p_item_id.is_some() && !blk.counts_in_dsl_rem_obs);
                if is_hc {
                    hc_blocks.push((phase, blk));
                }
            }
            if hc_blocks.is_empty() {
                continue;
            }
            sim.card_effect_counters.entry(ckey).or_insert(0);
            sim.card_turn_counters.entry(ckey).or_insert(0);

            let counted_blocks = hc_blocks
                .iter()
                .filter(|(_, b)| b.counts_as_p_item_trigger)
                .count();
            let item_trig_count = sim.p_item_trigger_counts.get(&item_id).copied().unwrap_or(0);

            for (phase, blk) in hc_blocks {
                let p_item_id = if blk.counts_as_p_item_trigger {
                    Some(item_id)
                } else {
                    None
                };
                let triggers_count = if !blk.counts_as_p_item_trigger {
                    0
                } else if counted_blocks <= 1 {
                    item_trig_count
                } else if matches!(phase, Phase::StartOfStage | Phase::AfterStartOfStage) {
                    1
                } else if phase == Phase::Turn {
                    if let Some(k) = extract_turns_elapsed_eq(&blk.conditions) {
                        if milestones_fired.contains(&(item_id, k)) || snap.turns_elapsed > k {
                            1
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                } else {
                    0
                };
                sim.triggers.push(ActiveTrigger {
                    owner_uid: ckey,
                    counter_key: ckey,
                    p_item_id,
                    phase,
                    limit: blk.limit,
                    ttl: blk.ttl,
                    delay: blk.delay,
                    group: blk.group,
                    triggers_count,
                    is_passive_card_effect: false,
                    is_card_reservation: false,
                    grants_double_card_effect: blk.grants_double_card_effect,
                    counts_in_dsl_rem_obs: blk.counts_in_dsl_rem_obs,
                    is_hardcoded_p_item_priority: blk.is_hardcoded_p_item_priority,
                    block: blk,
                });
            }
        }

        // Append all serialized non-hardcoded triggers in exact order.
        for tr in &snap.triggers {
            sim.triggers.push(ActiveTrigger {
                owner_uid: tr.owner_uid,
                counter_key: tr.counter_key,
                p_item_id: tr.p_item_id,
                phase: tr.phase,
                limit: tr.limit,
                ttl: tr.ttl,
                delay: tr.delay,
                group: tr.group,
                triggers_count: tr.triggers_count,
                is_passive_card_effect: tr.is_passive_card_effect,
                is_card_reservation: tr.is_card_reservation,
                grants_double_card_effect: tr.grants_double_card_effect,
                counts_in_dsl_rem_obs: tr.counts_in_dsl_rem_obs,
                is_hardcoded_p_item_priority: tr.is_hardcoded_p_item_priority,
                block: tr.block.clone(),
            });
        }

        Ok(sim)
    }

    /// Determinize using an explicit `det_seed`: clones state, seeds `cloned.rng` from
    /// `det_seed`, preserves `draw_pile[..pin]` (where `pin = min(pinned_top_deck_count, len)`),
    /// and shuffles `draw_pile[pin..]` with `cloned.rng`.
    pub fn determinize_with_seed(&self, det_seed: u64) -> Self {
        let mut cloned = self.clone();
        cloned.seed = det_seed as i64;
        cloned.rng = FastRng::seed_from_u64(det_seed);
        let pin = cloned.pinned_top_deck_count.min(cloned.draw_pile.len());
        if pin < cloned.draw_pile.len() {
            cloned.rng.shuffle(&mut cloned.draw_pile[pin..]);
        }
        cloned
    }

    /// Sample a determinized world compatible with the player's current information set,
    /// matching `HeadlessBattleSimulator.determinize` (preserving `draw_pile[..pin]`).
    pub fn determinize(&self, rng: &mut FastRng) -> Self {
        let det_seed = rng.next_u64();
        self.determinize_with_seed(det_seed)
    }

    #[inline]
    pub fn instance(&self, uid: i64) -> Option<&CardInstance> {
        if uid <= 0 {
            return None;
        }
        self.instances.get((uid - 1) as usize)
    }

    #[inline]
    pub fn card_def(&self, def_id: usize) -> &CardIR {
        &self.ir.battle.card_defs[def_id]
    }

    #[inline]
    pub fn card_def_by_uid(&self, uid: i64) -> &CardIR {
        let inst = &self.instances[(uid - 1) as usize];
        &self.ir.battle.card_defs[inst.def_id]
    }

    #[inline]
    pub fn drink_def(&self, def_id: usize) -> &DrinkIR {
        &self.ir.battle.drink_defs[def_id]
    }

    fn new_instance(&mut self, def_id: usize) -> i64 {
        let uid = (self.instances.len() + 1) as i64;
        self.instances.push(CardInstance {
            uid,
            def_id,
            growth: None,
        });
        let cfg = &self.ir.battle.card_defs[def_id];
        if cfg.tags.is_motivation_gainer || cfg.tags.has_motivation_cost {
            self.has_any_motivation_card = true;
        }
        uid
    }

    fn register_passive_effects_for_card(&mut self, uid: i64) {
        let def_id = self.instances[(uid - 1) as usize].def_id;
        let cfg = &self.ir.battle.card_defs[def_id];
        let base_id = cfg.base_id;
        let passives = cfg.passive_triggers.clone();
        if !passives.is_empty() || base_id == 919 || base_id == 819 {
            self.card_effect_counters.entry(uid).or_insert(0);
            self.card_turn_counters.entry(uid).or_insert(0);
        }
        for blk in passives {
            let Some(phase) = blk.phase else { continue };
            self.triggers.push(ActiveTrigger {
                owner_uid: uid,
                counter_key: uid,
                p_item_id: None,
                phase,
                limit: blk.limit,
                ttl: blk.ttl,
                delay: blk.delay,
                group: blk.group,
                triggers_count: 0,
                is_passive_card_effect: true,
                is_card_reservation: false,
                grants_double_card_effect: blk.grants_double_card_effect,
                counts_in_dsl_rem_obs: false,
                is_hardcoded_p_item_priority: false,
                block: blk,
            });
        }
    }

    fn register_p_item_triggers(&mut self) {
        let skip_sos = self.ir.battle.skip_start_of_stage_stat_items;
        let items: Vec<_> = self
            .ir
            .battle
            .p_items
            .iter()
            .filter(|it| it.mode == "stage")
            .map(|it| (it.item_id, it.triggers.clone()))
            .collect();

        for (item_id, trigs) in items {
            let ckey = -(item_id as i64);
            self.card_effect_counters.entry(ckey).or_insert(0);
            self.card_turn_counters.entry(ckey).or_insert(0);
            for blk in trigs {
                let Some(phase) = blk.phase else { continue };
                if phase == Phase::StartOfStage && skip_sos {
                    continue;
                }
                let p_item_id = if blk.counts_as_p_item_trigger {
                    Some(item_id)
                } else {
                    None
                };
                self.triggers.push(ActiveTrigger {
                    owner_uid: ckey,
                    counter_key: ckey,
                    p_item_id,
                    phase,
                    limit: blk.limit,
                    ttl: blk.ttl,
                    delay: blk.delay,
                    group: blk.group,
                    triggers_count: 0,
                    is_passive_card_effect: false,
                    is_card_reservation: false,
                    grants_double_card_effect: blk.grants_double_card_effect,
                    counts_in_dsl_rem_obs: blk.counts_in_dsl_rem_obs,
                    is_hardcoded_p_item_priority: blk.is_hardcoded_p_item_priority,
                    block: blk,
                });
            }
        }
    }

    fn start_turn(&mut self, is_first_turn: bool) {
        self.card_uses_remaining = 1;
        self.turn_cards_used = 0;
        self.in_unfresh_phase = true;
        let effects_before_turn_start = self.triggers.len();
        self.fire_phase(Phase::BeforeStartOfTurn, None, None, Some(false));
        self.fire_phase(Phase::StartOfTurn, None, None, Some(false));
        self.draw_cards(TURN_DRAW);
        if is_first_turn {
            for _ in 0..2 {
                if self.hand.len() >= MAX_HAND_SIZE || self.draw_pile.is_empty() {
                    break;
                }
                let top_uid = self.draw_pile[0];
                if self.card_def_by_uid(top_uid).force_initial_hand {
                    self.draw_cards(1);
                } else {
                    break;
                }
            }
        }
        self.fire_phase(Phase::AfterStartOfTurn, None, None, Some(false));
        self.fire_phase(
            Phase::Turn,
            None,
            Some(effects_before_turn_start),
            Some(false),
        );
        self.fire_phase(Phase::EveryTurn, None, None, Some(false));
        self.in_unfresh_phase = false;
    }

    #[inline]
    pub fn current_turn_spec(&self) -> (&str, f64) {
        let idx = (self.turn - 1).max(0) as usize;
        if let Some(sp) = self.turn_schedule.get(idx) {
            (&sp.attribute, sp.multiplier)
        } else if let Some(sp) = self.turn_schedule.last() {
            (&sp.attribute, sp.multiplier)
        } else {
            ("Vo", 1.0)
        }
    }

    fn extend_turn_schedule_for_extra_turns(&mut self) {
        let needed = ((self.turn - 1) + self.turns_remaining).max(0) as usize;
        while !self.turn_schedule.is_empty() && self.turn_schedule.len() < needed {
            let tail = self.turn_schedule.last().unwrap().clone();
            self.turn_schedule.push(tail);
        }
    }

    pub fn pending_extra_turns(&self) -> i32 {
        let mut pending = 0i32;
        let mut retrigger_charges: HashMap<i32, i32> = HashMap::new();
        for tr in &self.triggers {
            if tr.owner_uid >= 0 {
                continue;
            }
            let Some(lim) = tr.limit else { continue };
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    continue;
                }
            }
            let rem_tr = (lim - tr.triggers_count).max(0);
            if rem_tr <= 0 {
                continue;
            }
            if tr.block.grants_double_card_effect {
                if let Some(req_bid) = tr.block.required_used_card_base_id {
                    *retrigger_charges.entry(req_bid).or_insert(0) += rem_tr;
                }
            }
            if tr.block.pending_extra_turns_per_trigger <= 0 {
                continue;
            }
            if let Some(req_bid) = tr.block.required_used_card_base_id {
                if !self.has_unexhausted_card_family(req_bid) {
                    continue;
                }
            }
            pending += rem_tr * tr.block.pending_extra_turns_per_trigger;
        }
        let raw_rem = self.turns_remaining;
        if raw_rem > 0 {
            for &uid in &self.hand {
                let cfg = self.card_def_by_uid(uid);
                let et = cfg.tags.unconditional_extra_turns;
                if et <= 0 {
                    continue;
                }
                if raw_rem <= 2 && !self.can_play_card(uid) {
                    continue;
                }
                let mut add = et;
                if let Some(ch) = retrigger_charges.get_mut(&cfg.base_id) {
                    if *ch > 0 {
                        add += et;
                        *ch -= 1;
                    }
                }
                pending += add;
            }
            if raw_rem >= 2 {
                for &uid in self.draw_pile.iter().chain(self.discard_pile.iter()) {
                    let cfg = self.card_def_by_uid(uid);
                    let et = cfg.tags.unconditional_extra_turns;
                    if et <= 0 {
                        continue;
                    }
                    let mut add = et;
                    if let Some(ch) = retrigger_charges.get_mut(&cfg.base_id) {
                        if *ch > 0 {
                            add += et;
                            *ch -= 1;
                        }
                    }
                    pending += add;
                }
            }
            for &ddid in &self.available_drinks {
                let et_d = self.ir.battle.drink_defs[ddid].tags.unconditional_extra_turns;
                if et_d > 0 && self.can_use_drink(ddid) {
                    pending += et_d;
                }
            }
        }
        pending
    }

    #[inline]
    pub fn effective_turns_remaining(&self) -> i32 {
        self.turns_remaining + self.pending_extra_turns()
    }

    #[inline]
    pub fn total_gi_effect_buff(&self) -> f64 {
        self.perm_gi_effect_buff + self.timed_gi_effect_buffs.iter().map(|t| t.0).sum::<f64>()
    }

    #[inline]
    pub fn total_gi_gain_buff(&self) -> f64 {
        self.timed_gi_gain_buffs.iter().map(|t| t.0).sum::<f64>()
    }

    #[inline]
    pub fn total_score_buff(&self) -> f64 {
        self.perm_score_buff + self.timed_score_buffs.iter().map(|t| t.0).sum::<f64>()
    }

    #[inline]
    pub fn extra_gi_eot_triggers(&self) -> i64 {
        self.timed_extra_gi_eot.iter().map(|t| t.0).sum::<i64>()
    }

    #[inline]
    pub fn total_conc_effect_buff(&self) -> f64 {
        self.perm_conc_effect_buff
            + self.timed_conc_effect_buffs.iter().map(|t| t.0).sum::<f64>()
    }

    #[inline]
    pub fn total_gc_gain_buff(&self) -> f64 {
        self.perm_gc_gain_buff + self.timed_gc_gain_buffs.iter().map(|t| t.0).sum::<f64>()
    }

    #[inline]
    pub fn total_gc_addition_buff(&self) -> i64 {
        self.timed_gc_addition_buffs.iter().map(|t| t.0).sum::<i64>()
    }

    #[inline]
    pub fn total_conc_gain_buff(&self) -> f64 {
        self.perm_conc_gain_buff + self.timed_conc_gain_buffs.iter().map(|t| t.0).sum::<f64>()
    }

    #[inline]
    pub fn total_conc_addition_buff(&self) -> i64 {
        self.timed_conc_addition_buffs.iter().map(|t| t.0).sum::<i64>()
    }

    #[inline]
    pub fn total_mot_addition_buff(&self) -> i64 {
        self.timed_mot_addition_buffs.iter().map(|t| t.0).sum::<i64>()
    }

    #[inline]
    pub fn total_mot_gain_buff(&self) -> f64 {
        self.timed_mot_gain_buffs.iter().map(|t| t.0).sum::<f64>()
    }

    #[inline]
    pub fn total_score_debuff(&self) -> f64 {
        self.timed_score_debuffs.iter().map(|t| t.0).sum::<f64>()
    }

    #[inline]
    fn metamorphosis_addition(&self, amount: f64) -> i64 {
        if amount <= 0.0 {
            return 0;
        }
        match self.metamorphosis {
            Metamorphosis::Preparation => 1,
            Metamorphosis::Performance => -1,
            Metamorphosis::None => 0,
        }
    }

    #[inline]
    fn compute_concentration_gain(&self, base_amount: f64) -> i64 {
        if base_amount <= 0.0 {
            return 0;
        }
        let raw_c = (base_amount
            + (self.metamorphosis_addition(base_amount) as f64)
            + (self.total_conc_addition_buff() as f64))
            .max(0.0);
        if raw_c <= 0.0 {
            return 0;
        }
        ceil_int(raw_c * (1.0 + self.total_conc_gain_buff().max(0.0)))
    }

    #[inline]
    fn is_direct_change_context(&self) -> bool {
        self.phase.map_or(false, Phase::is_direct_change_phase) || self.active_reservation_is_card
    }

    fn has_active_phase_trigger(&self, phase: Phase) -> bool {
        for tr in &self.triggers {
            if tr.phase != phase {
                continue;
            }
            if let Some(lim) = tr.limit {
                if tr.triggers_count >= lim {
                    continue;
                }
            }
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    continue;
                }
            }
            if let Some(delay) = tr.delay {
                if delay >= 0 {
                    continue;
                }
            }
            return true;
        }
        false
    }

    fn fire_stamina_decreased_if_direct(&mut self, lost: i64) {
        if lost <= 0 {
            return;
        }
        let is_direct = self.is_direct_change_context();
        if !is_direct && !self.has_active_phase_trigger(Phase::StaminaDecreased) {
            return;
        }
        let prev = self.stamina_delta;
        self.stamina_delta = -lost;
        self.fire_phase(Phase::StaminaDecreased, None, None, Some(is_direct));
        self.stamina_delta = prev;
    }

    fn fire_genki_increased_if_direct(&mut self, gained: i64) {
        if gained <= 0 {
            return;
        }
        let is_direct = self.is_direct_change_context();
        if !is_direct && !self.has_active_phase_trigger(Phase::GenkiIncreased) {
            return;
        }
        let prev = self.genki_delta;
        self.genki_delta = gained;
        self.fire_phase(Phase::GenkiIncreased, None, None, Some(is_direct));
        self.genki_delta = prev;
    }

    fn fire_stat_increased(&mut self, phase: Phase, delta: i64, is_direct: bool) {
        if delta <= 0 {
            return;
        }
        if !is_direct && !self.has_active_phase_trigger(phase) {
            return;
        }
        match phase {
            Phase::GoodImpressionTurnsIncreased => {
                let prev = self.good_impression_turns_delta;
                self.good_impression_turns_delta = delta;
                self.fire_phase(phase, None, None, Some(is_direct));
                self.good_impression_turns_delta = prev;
            }
            Phase::MotivationIncreased => {
                let prev = self.motivation_delta;
                self.motivation_delta = delta;
                self.fire_phase(phase, None, None, Some(is_direct));
                self.motivation_delta = prev;
            }
            Phase::GoodConditionTurnsIncreased => {
                let prev = self.good_condition_turns_delta;
                self.good_condition_turns_delta = delta;
                self.fire_phase(phase, None, None, Some(is_direct));
                self.good_condition_turns_delta = prev;
            }
            Phase::ConcentrationIncreased => {
                let prev = self.concentration_delta;
                self.concentration_delta = delta;
                self.fire_phase(phase, None, None, Some(is_direct));
                self.concentration_delta = prev;
            }
            _ => {
                self.fire_phase(phase, None, None, Some(is_direct));
            }
        }
    }

    fn remove_from_zone(&mut self, zone: Zone, uid: i64) -> bool {
        match zone {
            Zone::Deck => {
                if let Some(pos) = self.draw_pile.iter().position(|&u| u == uid) {
                    if pos < self.pinned_top_deck_count {
                        self.pinned_top_deck_count = self.pinned_top_deck_count.saturating_sub(1);
                    }
                    self.draw_pile.remove(pos);
                    true
                } else {
                    false
                }
            }
            Zone::Hand => {
                if let Some(pos) = self.hand.iter().position(|&u| u == uid) {
                    self.hand.remove(pos);
                    true
                } else {
                    false
                }
            }
            Zone::Discarded => {
                if let Some(pos) = self.discard_pile.iter().position(|&u| u == uid) {
                    self.discard_pile.remove(pos);
                    true
                } else {
                    false
                }
            }
            Zone::Removed => {
                if let Some(pos) = self.exhaust_pile.iter().position(|&u| u == uid) {
                    self.exhaust_pile.remove(pos);
                    true
                } else {
                    false
                }
            }
            Zone::Held => false,
        }
    }

    fn consume_stamina(&mut self, amount: i64) -> i64 {
        if amount <= 0 || self.stamina <= 0 {
            return 0;
        }
        let lost = self.stamina.min(amount);
        self.stamina -= lost;
        self.consumed_stamina += lost;
        self.fire_stamina_decreased_if_direct(lost);
        lost
    }

    #[inline]
    fn set_buff_value(&mut self, key: BuffKey, new_val: i64) {
        let idx = key.idx();
        let prev = self.buffs[idx];
        let clamped = new_val.max(0);
        self.buffs[idx] = clamped;
        if key.is_eot_decrement() && prev == 0 && clamped > 0 && !self.in_unfresh_phase {
            self.fresh_turn_stat_buffs[idx] = true;
        }
    }

    fn merge_timed_f64(entries: &mut Vec<(f64, i32, bool)>, val: f64, ttl: i32, is_fresh: bool) {
        for e in entries.iter_mut() {
            if e.1 == ttl {
                e.0 += val;
                return;
            }
        }
        entries.push((val, ttl, is_fresh));
    }

    fn merge_timed_i64(entries: &mut Vec<(i64, i32, bool)>, val: i64, ttl: i32, is_fresh: bool) {
        for e in entries.iter_mut() {
            if e.1 == ttl {
                e.0 += val;
                return;
            }
        }
        entries.push((val, ttl, is_fresh));
    }

    fn step_timed_f64(entries: &mut Vec<(f64, i32, bool)>) {
        let mut write = 0usize;
        for read in 0..entries.len() {
            let (val, turns, fresh) = entries[read];
            if fresh {
                entries[write] = (val, turns, false);
                write += 1;
            } else if turns > 1 {
                entries[write] = (val, turns - 1, false);
                write += 1;
            }
        }
        entries.truncate(write);
    }

    fn step_timed_i64(entries: &mut Vec<(i64, i32, bool)>) {
        let mut write = 0usize;
        for read in 0..entries.len() {
            let (val, turns, fresh) = entries[read];
            if fresh {
                entries[write] = (val, turns, false);
                write += 1;
            } else if turns > 1 {
                entries[write] = (val, turns - 1, false);
                write += 1;
            }
        }
        entries.truncate(write);
    }

    pub fn compute_final_score_gain(&self, raw_score: f64, apply_sense_mods: bool) -> i64 {
        if raw_score <= 0.0 {
            return 0;
        }
        let (_, spec_mult) = self.current_turn_spec();
        let pride_bonus = if self.buffs[BuffKey::PrideTurns.idx()] > 0 {
            let gi_now = self.buffs[BuffKey::GoodImpressionTurns.idx()].max(0) as f64;
            let mot_now = self.buffs[BuffKey::Motivation.idx()].max(0) as f64;
            (gi_now.min(mot_now) * 0.02).min(0.5)
        } else {
            0.0
        };
        let score_buff = self.total_score_buff().max(0.0)
            + (if self.metamorphosis == Metamorphosis::Performance {
                0.25
            } else {
                0.0
            })
            + pride_bonus;
        let debuff_base = if self.metamorphosis == Metamorphosis::Preparation {
            0.75
        } else {
            1.0
        };
        let debuff_mult = (debuff_base - self.total_score_debuff().max(0.0)).max(0.0);
        let poor_mult = if self.buffs[BuffKey::PoorConditionTurns.idx()] > 0 {
            0.668
        } else {
            1.0
        };

        if !apply_sense_mods {
            let step1 = ceil_int(raw_score) as f64;
            let step2 = ceil_int(step1 * (1.0 + score_buff) * debuff_mult * poor_mult) as f64;
            return ceil_int(step2 * spec_mult);
        }

        let conc = self.buffs[BuffKey::Concentration.idx()].max(0) as f64;
        let conc_eff = 1.0 + self.total_conc_effect_buff().max(0.0);
        let base = raw_score + conc * self.concentration_multiplier * conc_eff;
        if base <= 0.0 {
            return 0;
        }
        let step1 = ceil_int(base) as f64;
        let gc = self.buffs[BuffKey::GoodConditionTurns.idx()].max(0);
        let pc = self.buffs[BuffKey::PerfectConditionTurns.idx()].max(0);
        let mut cond_bonus = 0.0;
        if gc > 0 {
            cond_bonus += 0.5;
            if pc > 0 {
                cond_bonus += 0.1 * (gc as f64);
            }
        }
        let cond_mult = 1.0 + cond_bonus * self.good_condition_multiplier;
        let step2 =
            ceil_int(step1 * cond_mult * (1.0 + score_buff) * debuff_mult * poor_mult) as f64;
        ceil_int(step2 * spec_mult)
    }

    fn all_active_uids(&self) -> Vec<i64> {
        let mut out = Vec::with_capacity(
            self.hand.len()
                + self.draw_pile.len()
                + self.discard_pile.len()
                + self.exhaust_pile.len()
                + 1,
        );
        out.extend_from_slice(&self.hand);
        out.extend_from_slice(&self.draw_pile);
        out.extend_from_slice(&self.discard_pile);
        out.extend_from_slice(&self.exhaust_pile);
        if let Some(u) = self.used_card {
            if !out.contains(&u) {
                out.push(u);
            }
        }
        out
    }

    fn snapshot_condition_state(
        &self,
        card_uid: Option<i64>,
        is_direct: Option<bool>,
    ) -> ConditionSnapshot {
        let ref_uid = card_uid.or(self.used_card);
        let direct_flag = is_direct.unwrap_or_else(|| self.is_direct_change_context());

        let (card_rarity, card_type, used_card_id, used_card_base_id, card_source_type, used_card_def_id) =
            if let Some(uid) = ref_uid {
                let inst = &self.instances[(uid - 1) as usize];
                let cfg = &self.ir.battle.card_defs[inst.def_id];
                let src = if cfg.source_type == SourceType::PIdol
                    || (cfg.is_signature && cfg.rarity != Rarity::L)
                {
                    "pIdol"
                } else {
                    cfg.source_type.as_str()
                };
                (
                    cfg.rarity.as_str(),
                    cfg.card_type.as_str(),
                    cfg.card_id,
                    cfg.base_id,
                    src,
                    Some(inst.def_id),
                )
            } else {
                ("", "", 0, 0, "", None)
            };

        let (moved_card_id, moved_card_base_id) = if let Some(uid) = self.moved_card {
            let cfg = self.card_def_by_uid(uid);
            (cfg.card_id, cfg.base_id)
        } else {
            (0, 0)
        };

        let last_used_card_type = if let Some(uid) = self.last_used_card {
            self.card_def_by_uid(uid).card_type.as_str()
        } else {
            ""
        };

        ConditionSnapshot {
            buffs: self.buffs,
            stamina: self.stamina,
            genki: self.genki,
            score: self.score,
            turns_elapsed: self.turns_elapsed,
            turns_remaining: self.turns_remaining,
            turn_cards_used: self.turn_cards_used,
            cards_used: self.cards_used,
            active_cards_used: self.active_cards_used,
            card_effect_counters: self.card_effect_counters.clone(),
            card_turn_counters: self.card_turn_counters.clone(),
            hand_uids: self.hand.clone(),
            deck_uids: self.draw_pile.clone(),
            discard_uids: self.discard_pile.clone(),
            exhaust_uids: self.exhaust_pile.clone(),
            all_active_uids: self.all_active_uids(),
            card_rarity,
            card_type,
            used_card_id,
            used_card_base_id,
            moved_card_id,
            moved_card_base_id,
            last_used_card_type,
            is_direct_effect: direct_flag,
            consumed_genki: self.consumed_genki,
            consumed_stamina: self.consumed_stamina,
            consumed_good_impression_turns: self.consumed_good_impression_turns,
            good_condition_turns_delta: self.good_condition_turns_delta,
            concentration_delta: self.concentration_delta,
            good_impression_turns_delta: self.good_impression_turns_delta,
            motivation_delta: self.motivation_delta,
            genki_delta: self.genki_delta,
            stamina_delta: self.stamina_delta,
            parent_phase: self.parent_phase.map_or("", Phase::as_str),
            card_source_type,
            used_card_def_id,
        }
    }

    pub fn draw_cards(&mut self, count: usize) -> usize {
        let mut drawn = 0usize;
        for _ in 0..count {
            if self.hand.len() >= MAX_HAND_SIZE {
                break;
            }
            if self.draw_pile.is_empty() {
                if self.discard_pile.is_empty() {
                    break;
                }
                std::mem::swap(&mut self.draw_pile, &mut self.discard_pile);
                self.pinned_top_deck_count = 0;
                self.rng.shuffle(&mut self.draw_pile);
                self.reshuffle_count += 1;
            }
            if self.draw_pile.is_empty() {
                break;
            }
            let uid = self.draw_pile.remove(0);
            if self.pinned_top_deck_count > 0 {
                self.pinned_top_deck_count -= 1;
            }
            self.hand.push(uid);
            drawn += 1;
            self.moved_card = Some(uid);
            self.fire_phase(Phase::CardMovedToHand, None, None, Some(true));
        }
        drawn
    }

    pub fn effective_cost_with_nullify(
        &self,
        uid: i64,
        ignore_nullify: bool,
    ) -> (CostVar, i64, Option<BuffKey>) {
        let inst = &self.instances[(uid - 1) as usize];
        let cfg = &self.ir.battle.card_defs[inst.def_id];
        if cfg.cost_var == CostVar::None {
            return (CostVar::Cost, 0, None);
        }
        let lhs = cfg.cost_var;
        let mut amt = if let Some(ref expr) = cfg.cost_expr {
            ceil_int(self.eval_expr(expr, None, None, None))
        } else {
            cfg.cost_amount as i64
        };

        if let Some(ref gr) = inst.growth {
            match lhs {
                CostVar::Cost => {
                    if gr.g_cost != 0.0 {
                        amt = ceil_int((amt as f64) - gr.g_cost).max(0);
                    }
                }
                CostVar::Stamina => {
                    let total_g = gr.g_cost + gr.g_typed_cost + gr.g_stamina_cost;
                    if total_g != 0.0 {
                        amt = ceil_int((amt as f64) - total_g).max(0);
                    }
                }
                _ => {
                    if gr.g_typed_cost != 0.0 {
                        amt = ceil_int((amt as f64) - gr.g_typed_cost).max(0);
                    }
                }
            }
        }

        if lhs == CostVar::Cost || lhs == CostVar::Stamina {
            if amt > 0 && !ignore_nullify {
                if self.buffs[BuffKey::NullifyCostCards.idx()] > 0 {
                    return (lhs, 0, Some(BuffKey::NullifyCostCards));
                }
                if cfg.card_type == CardType::Active
                    && self.buffs[BuffKey::NullifyCostActiveCards.idx()] > 0
                {
                    return (lhs, 0, Some(BuffKey::NullifyCostActiveCards));
                }
            }
            let mut eff_float = amt as f64;
            if self.buffs[BuffKey::HalfCostTurns.idx()] > 0 {
                eff_float *= 0.5;
            }
            if self.buffs[BuffKey::DoubleCostTurns.idx()] > 0 {
                eff_float *= 2.0;
            }
            let mut eff = ceil_int(eff_float);
            eff -= self.buffs[BuffKey::CostReduction.idx()];
            eff += self.buffs[BuffKey::CostIncrease.idx()];
            return (lhs, eff.max(0), None);
        }

        if self.buffs[BuffKey::DoubleBuffCostTurns.idx()] > 0 {
            if let Some(bk) = lhs.as_buff_key() {
                if bk.is_consumable_buff() {
                    amt *= 2;
                }
            }
        }
        (lhs, amt.max(0), None)
    }

    #[inline]
    pub fn effective_cost(&self, uid: i64) -> (CostVar, i64) {
        let (lhs, amt, _) = self.effective_cost_with_nullify(uid, false);
        (lhs, amt)
    }

    #[inline]
    fn is_stamina_cost_waived(&self, cfg: &CardIR) -> bool {
        self.buffs[BuffKey::NullifyCostCards.idx()] > 0
            || (cfg.card_type == CardType::Active
                && self.buffs[BuffKey::NullifyCostActiveCards.idx()] > 0)
    }

    pub fn can_play_card(&self, uid: i64) -> bool {
        if self.card_uses_remaining <= 0 {
            return false;
        }
        if self.buffs[BuffKey::NoCardUseTurns.idx()] > 0 {
            return false;
        }
        let cfg = self.card_def_by_uid(uid);
        if self.buffs[BuffKey::NoActiveTurns.idx()] > 0 && cfg.card_type == CardType::Active {
            return false;
        }
        if self.buffs[BuffKey::NoMentalTurns.idx()] > 0 && cfg.card_type == CardType::Mental {
            return false;
        }
        for (deb_k, eff_k) in [
            (BuffKey::NoGoodConditionTurnsTurns, "goodConditionTurns"),
            (BuffKey::NoConcentrationTurns, "concentration"),
            (BuffKey::NoGoodImpressionTurnsTurns, "goodImpressionTurns"),
            (BuffKey::NoMotivationTurns, "motivation"),
        ] {
            if self.buffs[deb_k.idx()] > 0 && cfg.effect_names.iter().any(|e| e == eff_k) {
                return false;
            }
        }
        if !cfg.play_conditions.is_empty() {
            let snap = self.snapshot_condition_state(Some(uid), Some(false));
            for cond in &cfg.play_conditions {
                if !self.eval_cond(cond, Some(&snap), None, Some(uid)) {
                    return false;
                }
            }
        }
        let (cost_var, eff_amt) = self.effective_cost(uid);
        match cost_var {
            CostVar::None => true,
            CostVar::Cost => (self.genki + self.stamina) >= eff_amt,
            CostVar::Stamina => self.stamina >= eff_amt,
            other => {
                if let Some(bk) = other.as_buff_key() {
                    self.buffs[bk.idx()] >= eff_amt
                } else {
                    true
                }
            }
        }
    }

    pub fn has_unused_memory_extra_use(&self, uid: i64) -> bool {
        let cfg = self.card_def_by_uid(uid);
        let eff_lim = if cfg.memory_extra_use_limit > 0 {
            cfg.memory_extra_use_limit
        } else if cfg.free_extra_use_first_play {
            1
        } else {
            0
        };
        if eff_lim <= 0 {
            return false;
        }
        if self.memory_extra_used_uids.contains(&uid)
            || self.memory_extra_used_base_ids.contains(&cfg.base_id)
        {
            return false;
        }
        self.memory_extra_use_counts
            .get(&cfg.base_id)
            .copied()
            .unwrap_or(0)
            < eff_lim
    }

    pub fn has_unused_memory_exile(&self, uid: i64) -> bool {
        let cfg = self.card_def_by_uid(uid);
        cfg.exiles_trouble_on_play
            && !self.memory_exile_used_uids.contains(&uid)
            && !self.memory_exile_used_base_ids.contains(&cfg.base_id)
    }

    pub fn is_free_action_card(&self, uid: i64) -> bool {
        if self.has_unused_memory_extra_use(uid) {
            return true;
        }
        let cfg = self.card_def_by_uid(uid);
        if cfg.tags.has_unconditional_card_uses_gain {
            return true;
        }
        if cfg.tags.cond_card_uses_blocks.is_empty() {
            return false;
        }
        let mut snap = self.snapshot_condition_state(Some(uid), Some(false));
        let (c_var, c_amt) = self.effective_cost(uid);
        if c_amt > 0 {
            match c_var {
                CostVar::Stamina => {
                    if !self.is_stamina_cost_waived(cfg) {
                        let hp_used = snap.stamina.min(c_amt);
                        snap.stamina = (snap.stamina - c_amt).max(0);
                        snap.consumed_stamina += hp_used;
                    }
                }
                CostVar::Cost => {
                    if !self.is_stamina_cost_waived(cfg) {
                        let g_used = snap.genki.min(c_amt);
                        snap.genki -= g_used;
                        snap.consumed_genki += g_used;
                        let hp_used = snap.stamina.min(c_amt - g_used);
                        snap.stamina = (snap.stamina - (c_amt - g_used)).max(0);
                        snap.consumed_stamina += hp_used;
                    }
                }
                other => {
                    if let Some(bk) = other.as_buff_key() {
                        let prev_b = snap.buffs[bk.idx()];
                        let new_b = (prev_b - c_amt).max(0);
                        snap.buffs[bk.idx()] = new_b;
                        if bk == BuffKey::GoodImpressionTurns {
                            snap.consumed_good_impression_turns += (prev_b - new_b).max(0);
                        }
                    }
                }
            }
        }
        cfg.tags
            .cond_card_uses_blocks
            .iter()
            .any(|conds| conds.iter().all(|c| self.eval_cond(c, Some(&snap), None, Some(uid))))
    }

    pub fn has_active_troubles(&self) -> bool {
        self.hand
            .iter()
            .chain(self.draw_pile.iter())
            .chain(self.discard_pile.iter())
            .any(|&u| self.card_def_by_uid(u).tags.is_trouble)
    }

    pub fn active_trouble_count(&self) -> i32 {
        self.hand
            .iter()
            .chain(self.draw_pile.iter())
            .chain(self.discard_pile.iter())
            .filter(|&&u| self.card_def_by_uid(u).tags.is_trouble)
            .count() as i32
    }

    pub fn min_troubles_wanted_for_synergy(&self) -> i32 {
        self.hand
            .iter()
            .chain(self.draw_pile.iter())
            .chain(self.discard_pile.iter())
            .map(|&u| self.card_def_by_uid(u).tags.trouble_synergy_min_count)
            .max()
            .unwrap_or(0)
    }

    pub fn should_preserve_active_troubles(&self) -> bool {
        let need = self.min_troubles_wanted_for_synergy();
        need > 0 && self.active_trouble_count() <= need
    }

    pub fn has_trouble_in_deck_or_discard(&self) -> bool {
        self.draw_pile
            .iter()
            .chain(self.discard_pile.iter())
            .any(|&u| self.card_def_by_uid(u).tags.is_trouble)
    }

    pub fn has_live_deck_or_discard_trouble_exile(&self, uid: i64) -> bool {
        let cfg = self.card_def_by_uid(uid);
        if cfg.tags.is_trouble {
            return false;
        }
        self.has_unused_memory_exile(uid) || cfg.tags.exiles_deck_or_discard_trouble_dsl
    }

    pub fn can_exile_deck_or_discard_trouble_on_play(
        &self,
        uid: i64,
        has_deck_discard_trouble: Option<bool>,
    ) -> bool {
        if !self.has_live_deck_or_discard_trouble_exile(uid) {
            return false;
        }
        has_deck_discard_trouble.unwrap_or_else(|| self.has_trouble_in_deck_or_discard())
    }

    fn immediate_unconditional_gains(cfg: &CardIR) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
        let mut g_genki = 0i64;
        let mut g_fixed_genki = 0i64;
        let mut g_stamina = 0i64;
        let mut g_mot = 0i64;
        let mut g_gi = 0i64;
        let mut g_conc = 0i64;
        let mut g_gc = 0i64;
        let mut g_cr = 0i64;
        for blk in &cfg.action_blocks {
            if blk.phase.is_some() || !blk.conditions.is_empty() {
                continue;
            }
            for act in &blk.actions {
                match act {
                    ActionIR::AssignGenki {
                        assign_op: AssignOp::AddAssign,
                        rhs: ExprIR::Num { value },
                    } if *value > 0.0 => g_genki += *value as i64,
                    ActionIR::AssignFixedGenki {
                        rhs: ExprIR::Num { value },
                    } if *value > 0.0 => g_fixed_genki += *value as i64,
                    ActionIR::AssignStamina {
                        assign_op: AssignOp::AddAssign,
                        rhs: ExprIR::Num { value },
                    }
                    | ActionIR::AssignFixedStamina {
                        assign_op: AssignOp::AddAssign,
                        rhs: ExprIR::Num { value },
                    } if *value > 0.0 => g_stamina += *value as i64,
                    ActionIR::AssignBuff {
                        key,
                        assign_op: AssignOp::AddAssign,
                        rhs: ExprIR::Num { value },
                    } if *value > 0.0 => match key {
                        BuffKey::Motivation => g_mot += *value as i64,
                        BuffKey::GoodImpressionTurns => g_gi += *value as i64,
                        BuffKey::Concentration => g_conc += *value as i64,
                        BuffKey::GoodConditionTurns => g_gc += *value as i64,
                        BuffKey::CostReduction => g_cr += *value as i64,
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        (g_genki, g_fixed_genki, g_stamina, g_mot, g_gi, g_conc, g_gc, g_cr)
    }

    fn initial_post_card_resources(&self) -> PostCardRes {
        PostCardRes {
            stamina: self.stamina,
            genki: self.genki,
            mot: self.buffs[BuffKey::Motivation.idx()],
            gi: self.buffs[BuffKey::GoodImpressionTurns.idx()],
            conc: self.buffs[BuffKey::Concentration.idx()],
            gc: self.buffs[BuffKey::GoodConditionTurns.idx()],
            nullify_all: self.buffs[BuffKey::NullifyCostCards.idx()],
            nullify_act: self.buffs[BuffKey::NullifyCostActiveCards.idx()],
            cost_red_delta: 0,
        }
    }

    fn project_post_card_resources(
        &self,
        res: PostCardRes,
        uid: i64,
        check_hp_floor: bool,
    ) -> Option<PostCardRes> {
        let cfg = self.card_def_by_uid(uid);
        if self.buffs[BuffKey::NoCardUseTurns.idx()] > 0 {
            return None;
        }
        if cfg.card_type == CardType::Active && self.buffs[BuffKey::NoActiveTurns.idx()] > 0 {
            return None;
        }
        if cfg.card_type == CardType::Mental && self.buffs[BuffKey::NoMentalTurns.idx()] > 0 {
            return None;
        }

        if !cfg.play_conditions.is_empty() {
            let mut snap = self.snapshot_condition_state(Some(uid), Some(false));
            snap.stamina = res.stamina;
            snap.genki = res.genki;
            snap.buffs[BuffKey::Motivation.idx()] = res.mot;
            snap.buffs[BuffKey::GoodImpressionTurns.idx()] = res.gi;
            snap.buffs[BuffKey::Concentration.idx()] = res.conc;
            snap.buffs[BuffKey::GoodConditionTurns.idx()] = res.gc;
            snap.buffs[BuffKey::NullifyCostCards.idx()] = res.nullify_all;
            snap.buffs[BuffKey::NullifyCostActiveCards.idx()] = res.nullify_act;
            snap.buffs[BuffKey::CostReduction.idx()] += res.cost_red_delta;
            if !cfg
                .play_conditions
                .iter()
                .all(|c| self.eval_cond(c, Some(&snap), None, Some(uid)))
            {
                return None;
            }
        }

        let (c_var, raw_eff_amt, _) = self.effective_cost_with_nullify(uid, true);
        let (_, _, live_nullify) = self.effective_cost_with_nullify(uid, false);

        let mut next = res;
        if c_var == CostVar::Cost || c_var == CostVar::Stamina {
            let has_pos_base = raw_eff_amt > 0 || live_nullify.is_some();
            let eff_amt = if has_pos_base && res.nullify_all > 0 {
                next.nullify_all -= 1;
                0
            } else if has_pos_base && cfg.card_type == CardType::Active && res.nullify_act > 0 {
                next.nullify_act -= 1;
                0
            } else {
                (raw_eff_amt - res.cost_red_delta).max(0)
            };

            if c_var == CostVar::Cost {
                if next.genki + next.stamina < eff_amt {
                    return None;
                }
                let sh = next.genki.min(eff_amt);
                next.genki -= sh;
                next.stamina -= eff_amt - sh;
            } else {
                if next.stamina < eff_amt {
                    return None;
                }
                next.stamina -= eff_amt;
            }
        } else if raw_eff_amt > 0 {
            match c_var {
                CostVar::Motivation => {
                    if next.mot < raw_eff_amt {
                        return None;
                    }
                    next.mot -= raw_eff_amt;
                }
                CostVar::GoodImpressionTurns => {
                    if next.gi < raw_eff_amt {
                        return None;
                    }
                    next.gi -= raw_eff_amt;
                }
                CostVar::Concentration => {
                    if next.conc < raw_eff_amt {
                        return None;
                    }
                    next.conc -= raw_eff_amt;
                }
                CostVar::GoodConditionTurns => {
                    if next.gc < raw_eff_amt {
                        return None;
                    }
                    next.gc -= raw_eff_amt;
                }
                other => {
                    if let Some(bk) = other.as_buff_key() {
                        if self.buffs[bk.idx()] < raw_eff_amt {
                            return None;
                        }
                    }
                }
            }
        }

        if check_hp_floor && next.stamina < res.stamina && self.turns_remaining > 2 && next.stamina <= 2 {
            return None;
        }

        let (g_gk, g_fgk, g_st, g_mot, g_gi, g_conc, g_gc, g_cr) =
            Self::immediate_unconditional_gains(cfg);
        if g_gk > 0 && self.buffs[BuffKey::NullifyGenkiTurns.idx()] <= 0 {
            next.genki += g_gk;
        }
        if g_fgk > 0 {
            next.genki += g_fgk;
        }
        if g_st > 0 {
            next.stamina = (next.stamina + g_st).min(self.max_stamina);
        }
        if g_mot > 0 && self.buffs[BuffKey::NoMotivationTurns.idx()] <= 0 {
            next.mot += g_mot;
        }
        if g_gi > 0 && self.buffs[BuffKey::NoGoodImpressionTurnsTurns.idx()] <= 0 {
            next.gi += g_gi;
        }
        if g_conc > 0 && self.buffs[BuffKey::NoConcentrationTurns.idx()] <= 0 {
            next.conc += g_conc;
        }
        if g_gc > 0 && self.buffs[BuffKey::NoGoodConditionTurnsTurns.idx()] <= 0 {
            next.gc += g_gc;
        }
        if g_cr > 0 {
            next.cost_red_delta += g_cr;
        }

        Some(next)
    }

    pub fn can_pair_free_trouble_gen_with_exiler(
        &self,
        gen_uid: i64,
        exile_uid: i64,
        require_free_exiler: bool,
    ) -> bool {
        if gen_uid == exile_uid {
            return false;
        }
        if self.has_trouble_in_deck_or_discard() || self.should_preserve_active_troubles() {
            return false;
        }

        let g_cfg = self.card_def_by_uid(gen_uid);
        let e_cfg = self.card_def_by_uid(exile_uid);
        if !self.can_play_card(gen_uid)
            || !self.is_free_action_card(gen_uid)
            || !g_cfg.tags.generates_trouble
            || g_cfg.tags.has_exchange_hand
            || g_cfg.tags.has_immediate_multiplicative_scaling
        {
            return false;
        }
        if !self.has_live_deck_or_discard_trouble_exile(exile_uid) {
            return false;
        }
        if e_cfg.tags.generates_trouble
            && self.has_live_deck_or_discard_trouble_exile(gen_uid)
            && gen_uid >= exile_uid
        {
            return false;
        }
        if require_free_exiler
            && (!self.is_free_action_card(exile_uid)
                || e_cfg.tags.has_exchange_hand
                || e_cfg.tags.has_immediate_multiplicative_scaling)
        {
            return false;
        }

        for cfg_x in [g_cfg, e_cfg] {
            if self.double_card_effect_cards > 0 && cfg_x.rarity != Rarity::L {
                return false;
            }
            if self.has_armed_active_retrigger(false)
                && cfg_x.card_type == CardType::Active
                && cfg_x.rarity != Rarity::L
            {
                return false;
            }
            if self.has_armed_mental_retrigger(false)
                && cfg_x.card_type == CardType::Mental
                && cfg_x.rarity != Rarity::L
            {
                return false;
            }
            if (self.ir.battle.plan == Plan::Sense && cfg_x.tags.is_double_effect_enabler)
                || cfg_x.tags.is_resource_zeroing_finisher
            {
                return false;
            }
        }

        let res0 = self.initial_post_card_resources();
        let Some(res1) = self.project_post_card_resources(res0, gen_uid, true) else {
            return false;
        };
        let Some(res2) = self.project_post_card_resources(res1, exile_uid, true) else {
            return false;
        };

        if require_free_exiler {
            let mut has_other_non_free = false;
            let mut any_other_ok = false;
            for &o in &self.hand {
                if o == gen_uid || o == exile_uid {
                    continue;
                }
                if self.can_play_card(o) && !self.is_free_action_card(o) {
                    has_other_non_free = true;
                    if self.project_post_card_resources(res2, o, false).is_some() {
                        any_other_ok = true;
                        break;
                    }
                }
            }
            if has_other_non_free && !any_other_ok {
                return false;
            }
        }
        true
    }

    pub fn is_free_trouble_gen_paired_with_free_exiler(
        &self,
        uid: i64,
        cand_mask: Option<&[bool]>,
    ) -> bool {
        if self.has_trouble_in_deck_or_discard() || self.should_preserve_active_troubles() {
            return false;
        }
        let cfg = self.card_def_by_uid(uid);
        if !cfg.tags.generates_trouble || !self.is_free_action_card(uid) {
            return false;
        }
        for (h_idx, &other) in self.hand.iter().enumerate() {
            if other == uid {
                continue;
            }
            if let Some(mask) = cand_mask {
                if !mask.get(h_idx).copied().unwrap_or(false) {
                    continue;
                }
            }
            if self.can_pair_free_trouble_gen_with_exiler(uid, other, true) {
                return true;
            }
        }
        false
    }

    pub fn should_defer_exiler_for_free_trouble_generator(
        &self,
        uid: i64,
        cand_mask: Option<&[bool]>,
    ) -> bool {
        if self.has_trouble_in_deck_or_discard() || self.should_preserve_active_troubles() {
            return false;
        }
        if !self.has_live_deck_or_discard_trouble_exile(uid) {
            return false;
        }
        for (h_idx, &other) in self.hand.iter().enumerate() {
            if other == uid {
                continue;
            }
            if let Some(mask) = cand_mask {
                if !mask.get(h_idx).copied().unwrap_or(false) {
                    continue;
                }
            }
            if self.can_pair_free_trouble_gen_with_exiler(other, uid, false) {
                return true;
            }
        }
        false
    }

    pub fn has_motivation_engine(&self) -> bool {
        if self.total_mot_addition_buff() > 0 || self.total_mot_gain_buff() > 0.0 {
            return true;
        }
        for &u in self
            .hand
            .iter()
            .chain(self.draw_pile.iter())
            .chain(self.discard_pile.iter())
            .chain(self.exhaust_pile.iter())
        {
            if self.card_def_by_uid(u).tags.is_motivation_engine_card {
                return true;
            }
        }
        for tr in &self.triggers {
            if let Some(lim) = tr.limit {
                if tr.triggers_count >= lim {
                    continue;
                }
            }
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    continue;
                }
            }
            if tr.phase != Phase::MentalCardUsed {
                continue;
            }
            if tr.owner_uid > 0 && self.card_def_by_uid(tr.owner_uid).tags.is_mental_mot_engine_card
            {
                return true;
            }
            if tr.block.grants_motivation_in_actions {
                return true;
            }
        }
        false
    }

    pub fn active_motivation_economy(&self) -> MotivationEconomy {
        if !self.has_any_motivation_card {
            return MotivationEconomy::default();
        }
        let mut econ = MotivationEconomy::default();
        let cur_mot = self.buffs[BuffKey::Motivation.idx()];
        for (z_idx, zone) in [&self.hand, &self.draw_pile, &self.discard_pile]
            .iter()
            .enumerate()
        {
            for &uid in *zone {
                let cfg = self.card_def_by_uid(uid);
                if cfg.tags.has_motivation_cost {
                    let (c_var, c_amt) = self.effective_cost(uid);
                    if c_var == CostVar::Motivation && c_amt > 0 {
                        econ.spenders_count += 1;
                        econ.spenders_total_cost += c_amt as i32;
                        if z_idx == 0 && cur_mot < c_amt {
                            econ.unplayable_mot_in_hand += 1;
                        }
                    }
                }
                if cfg.tags.is_motivation_gainer {
                    econ.gainers_count += 1;
                }
            }
        }
        econ
    }

    pub fn has_armed_active_retrigger(&self, same_turn_only: bool) -> bool {
        if !same_turn_only && self.double_card_effect_cards > 0 {
            return true;
        }
        for tr in &self.triggers {
            if !tr.grants_double_card_effect || tr.phase != Phase::ActiveCardUsed {
                continue;
            }
            if let Some(lim) = tr.limit {
                if tr.triggers_count >= lim {
                    continue;
                }
            }
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    continue;
                }
                if same_turn_only && ttl > 1 {
                    continue;
                }
            } else if same_turn_only {
                continue;
            }
            return true;
        }
        false
    }

    pub fn has_armed_mental_retrigger(&self, same_turn_only: bool) -> bool {
        for tr in &self.triggers {
            if !tr.grants_double_card_effect || tr.phase != Phase::MentalCardUsed {
                continue;
            }
            if let Some(lim) = tr.limit {
                if tr.triggers_count >= lim {
                    continue;
                }
            }
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    continue;
                }
                if same_turn_only && ttl > 1 {
                    continue;
                }
            } else if same_turn_only {
                continue;
            }
            return true;
        }
        false
    }

    pub fn has_unexhausted_card_family(&self, base_id: i32) -> bool {
        self.hand
            .iter()
            .chain(self.draw_pile.iter())
            .chain(self.discard_pile.iter())
            .any(|&u| self.card_def_by_uid(u).base_id == base_id)
    }

    pub fn has_unexhausted_kimegao_card(&self) -> bool {
        self.ir.battle.plan == Plan::Logic && self.has_unexhausted_card_family(777)
    }

    pub fn has_unexhausted_senobi_card(&self) -> bool {
        self.ir.battle.plan == Plan::Logic && self.has_unexhausted_card_family(771)
    }

    pub fn has_unexhausted_zeroing_finisher(&self) -> bool {
        self.hand
            .iter()
            .chain(self.draw_pile.iter())
            .chain(self.discard_pile.iter())
            .any(|&u| self.card_def_by_uid(u).tags.is_resource_zeroing_finisher)
    }

    pub fn count_active_retrigger_drinks(&self) -> usize {
        if self.ir.battle.plan != Plan::Logic {
            return 0;
        }
        self.available_drinks
            .iter()
            .filter(|&&d| self.drink_def(d).tags.is_active_retrigger)
            .count()
    }

    pub fn has_consumed_genki_engine(&self) -> bool {
        if self.ir.battle.has_consumed_genki_engine_idol_or_item {
            return true;
        }
        for &u in self
            .hand
            .iter()
            .chain(self.draw_pile.iter())
            .chain(self.discard_pile.iter())
        {
            if self.card_def_by_uid(u).tags.is_consumed_genki_engine_card {
                return true;
            }
        }
        for tr in &self.triggers {
            if let Some(lim) = tr.limit {
                if tr.triggers_count >= lim {
                    continue;
                }
            }
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    continue;
                }
            }
            if tr.owner_uid > 0
                && self
                    .card_def_by_uid(tr.owner_uid)
                    .tags
                    .is_consumed_genki_engine_card
            {
                return true;
            }
        }
        false
    }

    pub fn next_turn_expected_draw(&self, horizon_turns: i32) -> usize {
        let h = horizon_turns.max(1) as usize;
        let max_delay = (h as i32) - 1;
        let mut extra_draw = 0usize;
        for tr in &self.triggers {
            if tr.is_hardcoded_p_item_trigger() {
                continue;
            }
            if let Some(lim) = tr.limit {
                if tr.triggers_count >= lim {
                    continue;
                }
            }
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    continue;
                }
            }
            if !matches!(
                tr.phase,
                Phase::StartOfTurn | Phase::AfterStartOfTurn | Phase::Turn
            ) {
                continue;
            }
            if let Some(delay) = tr.delay {
                if delay > max_delay {
                    continue;
                }
            }
            let per_turn_d = tr.block.draw_cards_per_trigger.max(0) as usize;
            if per_turn_d > 0 {
                let rem_trig = match tr.limit {
                    None => h,
                    Some(lim) => h.min((lim - tr.triggers_count).max(0) as usize),
                };
                extra_draw += per_turn_d * rem_trig;
            }
        }
        h * TURN_DRAW + extra_draw
    }

    pub fn should_hold_senobi_now(&self) -> bool {
        if self.ir.battle.plan != Plan::Logic {
            return false;
        }
        let eff_rem = self.effective_turns_remaining();
        let max_rem = self.ir.battle.senobi_play_max_turns_remaining;
        if eff_rem < max_rem {
            return false;
        }
        if eff_rem == max_rem {
            let active_cycle = self.hand.len() + self.draw_pile.len() + self.discard_pile.len();
            return active_cycle <= self.next_turn_expected_draw(1);
        }
        if eff_rem == max_rem + 1 {
            let in_hand = self
                .hand
                .iter()
                .any(|&u| self.card_def_by_uid(u).tags.is_senobi_delayed_burst);
            if in_hand && self.draw_pile.len() >= self.next_turn_expected_draw(2) {
                return false;
            }
        }
        true
    }

    pub fn should_force_drink25_senobi_combo_now(&self) -> bool {
        if self.ir.battle.plan != Plan::Logic {
            return false;
        }
        let eff_rem = self.effective_turns_remaining();
        let min_rem = self.ir.battle.senobi_play_min_turns_remaining;
        let max_rem = self.ir.battle.senobi_play_max_turns_remaining;
        if eff_rem < min_rem || self.should_hold_senobi_now() {
            return false;
        }
        if eff_rem == min_rem {
            return true;
        }
        if eff_rem == max_rem {
            return self.draw_pile.len() >= self.next_turn_expected_draw(1);
        }
        false
    }

    pub fn should_hold_zeroing_for_same_turn_uses(&self, card_def_id: usize) -> bool {
        let cfg = &self.ir.battle.card_defs[card_def_id];
        if !cfg.tags.is_resource_zeroing_finisher {
            return false;
        }
        let is_logic = self.ir.battle.plan == Plan::Logic;
        if is_logic && self.has_consumed_genki_engine() {
            return false;
        }
        if self.effective_turns_remaining() != 1 || self.card_uses_remaining < 2 {
            return false;
        }
        let Some(&z_uid) = self.hand.iter().find(|&&u| {
            let c = self.card_def_by_uid(u);
            c.card_id == cfg.card_id || c.base_id == cfg.base_id
        }) else {
            return false;
        };
        if !self.can_play_card(z_uid) {
            return false;
        }
        let (z_var, z_amt) = self.effective_cost(z_uid);
        for &o_uid in &self.hand {
            if o_uid == z_uid {
                continue;
            }
            let o_cfg = self.card_def_by_uid(o_uid);
            if o_cfg.tags.is_trouble
                || o_cfg.tags.is_resource_zeroing_finisher
                || !self.can_play_card(o_uid)
            {
                continue;
            }
            let (o_var, o_amt) = self.effective_cost(o_uid);
            if is_logic {
                if o_var == CostVar::Cost
                    && o_amt > 0
                    && !o_cfg.tags.has_genki_action
                    && !o_cfg.tags.has_genki_score_scaling
                    && !self.is_free_action_card(o_uid)
                {
                    continue;
                }
            } else if o_var == CostVar::GoodConditionTurns
                && o_amt > 0
                && !o_cfg.tags.has_score_action_dsl
                && !self.is_free_action_card(o_uid)
            {
                continue;
            }
            let mut post_genki = self.genki;
            let mut post_stamina = self.stamina;
            let mut post_buffs = self.buffs;
            match o_var {
                CostVar::Cost => {
                    let spend_g = post_genki.min(o_amt);
                    post_genki -= spend_g;
                    post_stamina -= o_amt - spend_g;
                }
                CostVar::Stamina => {
                    post_stamina -= o_amt;
                }
                CostVar::None => {}
                other => {
                    if let Some(bk) = other.as_buff_key() {
                        post_buffs[bk.idx()] -= o_amt;
                    }
                }
            }
            if post_stamina < 0 {
                continue;
            }
            let z_ok = match z_var {
                CostVar::Cost => (post_genki + post_stamina) >= z_amt,
                CostVar::Stamina => post_stamina >= z_amt,
                CostVar::None => true,
                other => {
                    if let Some(bk) = other.as_buff_key() {
                        post_buffs[bk.idx()] >= z_amt
                    } else {
                        true
                    }
                }
            };
            if z_ok {
                return true;
            }
        }
        false
    }

    pub fn should_forbid_double_on_card(&self, cfg: &CardIR, has_other_double_target: bool) -> bool {
        let zeroing_forbid = if !cfg.tags.is_resource_zeroing_finisher || cfg.rarity == Rarity::L {
            false
        } else {
            let is_2x_target = self.double_card_effect_cards > 0
                || (self.has_armed_active_retrigger(true) && cfg.card_type == CardType::Active);
            if !is_2x_target {
                false
            } else if self.effective_turns_remaining() > 1 {
                true
            } else if !has_other_double_target {
                false
            } else if self.card_uses_remaining >= 2 {
                true
            } else {
                self.hand.iter().any(|&u| {
                    let c = self.card_def_by_uid(u);
                    self.can_play_card(u)
                        && self.is_free_action_card(u)
                        && !c.tags.is_trouble
                        && !c.tags.is_resource_zeroing_finisher
                        && c.rarity != Rarity::L
                        && (self.double_card_effect_cards > 0 || c.card_type == CardType::Active)
                })
            }
        };
        if zeroing_forbid {
            return true;
        }
        if self.ir.battle.plan == Plan::Logic
            && cfg.tags.is_senobi_delayed_burst
            && self.effective_turns_remaining() < self.ir.battle.senobi_play_min_turns_remaining
            && has_other_double_target
        {
            return true;
        }
        false
    }

    fn can_use_active_retrigger_for_candidates(&mut self, drink: &DrinkIR, candidates: &[i64]) -> bool {
        if candidates.is_empty() || self.has_armed_active_retrigger(false) {
            return false;
        }
        if self.hand.iter().any(|&u| {
            self.card_def_by_uid(u).card_type != CardType::Active
                && self.is_safe_dominating_free_card(u, None)
        }) {
            return false;
        }
        if self.card_uses_remaining <= 0
            || self.buffs[BuffKey::NoCardUseTurns.idx()] > 0
            || self.buffs[BuffKey::NoActiveTurns.idx()] > 0
        {
            return false;
        }
        let stam_drop = drink.tags.active_retrigger_stamina_drop as i64;
        let post_stam = (self.stamina - stam_drop).max(0);
        let orig_double_cost = self.buffs[BuffKey::DoubleCostTurns.idx()];
        let will_add_double = drink.tags.active_retrigger_adds_double_cost
            && self.buffs[BuffKey::NullifyDebuff.idx()] <= 0;

        if will_add_double {
            self.buffs[BuffKey::DoubleCostTurns.idx()] = orig_double_cost + 1;
        }
        let mut ok = false;
        for &uid in candidates {
            let cfg = self.card_def_by_uid(uid);
            if cfg.card_type != CardType::Active || cfg.rarity == Rarity::L {
                continue;
            }
            if cfg.tags.is_resource_zeroing_finisher {
                continue;
            }
            if !self.can_play_card(uid) {
                continue;
            }
            let (cost_var, eff_amt) = self.effective_cost(uid);
            let affordable = match cost_var {
                CostVar::None => true,
                CostVar::Cost => (self.genki + post_stam) >= eff_amt,
                CostVar::Stamina => post_stam >= eff_amt,
                other => other
                    .as_buff_key()
                    .map_or(true, |bk| self.buffs[bk.idx()] >= eff_amt),
            };
            if affordable {
                ok = true;
                break;
            }
        }
        if will_add_double {
            self.buffs[BuffKey::DoubleCostTurns.idx()] = orig_double_cost;
        }
        ok
    }

    pub fn can_use_active_retrigger_drink_now(&mut self, drink_def_id: usize) -> bool {
        let drink = self.ir.battle.drink_defs[drink_def_id].clone();
        if self.ir.battle.plan != Plan::Logic {
            return drink.drink_id != 25 && !drink.tags.is_active_retrigger;
        }
        if !drink.tags.is_active_retrigger {
            return true;
        }
        let hand_copy = self.hand.clone();
        self.can_use_active_retrigger_for_candidates(&drink, &hand_copy)
    }

    pub fn can_drink25_combo_kimegao_now(&mut self, drink_def_id: usize) -> bool {
        if self.ir.battle.plan != Plan::Logic {
            return false;
        }
        let drink = self.ir.battle.drink_defs[drink_def_id].clone();
        if !drink.tags.is_active_retrigger
            || self.effective_turns_remaining() > self.ir.battle.kimegao_play_max_turns_remaining
            || self.double_card_effect_cards != 0
        {
            return false;
        }
        let cands: Vec<i64> = self
            .hand
            .iter()
            .copied()
            .filter(|&u| self.card_def_by_uid(u).tags.is_kimegao_burst)
            .collect();
        self.can_use_active_retrigger_for_candidates(&drink, &cands)
    }

    pub fn can_drink25_combo_senobi_now(&mut self, drink_def_id: usize) -> bool {
        if self.ir.battle.plan != Plan::Logic {
            return false;
        }
        let drink = self.ir.battle.drink_defs[drink_def_id].clone();
        let eff_rem = self.effective_turns_remaining();
        if !drink.tags.is_active_retrigger
            || eff_rem < self.ir.battle.senobi_play_min_turns_remaining
            || self.should_hold_senobi_now()
            || self.double_card_effect_cards != 0
        {
            return false;
        }
        let cands: Vec<i64> = self
            .hand
            .iter()
            .copied()
            .filter(|&u| self.card_def_by_uid(u).tags.is_senobi_delayed_burst)
            .collect();
        self.can_use_active_retrigger_for_candidates(&drink, &cands)
    }

    pub fn should_hold_action(
        &mut self,
        card_def_id: Option<usize>,
        drink_def_id: Option<usize>,
        fin_window: i32,
        has_813: Option<bool>,
        has_zeroing: Option<bool>,
        has_kimegao: Option<bool>,
        has_senobi: Option<bool>,
    ) -> bool {
        let eff_rem = self.effective_turns_remaining();
        match self.ir.battle.plan {
            Plan::Sense => {
                if let Some(cdid) = card_def_id {
                    let is_zfin = self.ir.battle.card_defs[cdid].tags.is_resource_zeroing_finisher;
                    if is_zfin
                        && (eff_rem > 1 || self.should_hold_zeroing_for_same_turn_uses(cdid))
                    {
                        return true;
                    }
                }
                if fin_window <= 0 {
                    return false;
                }
                let has_fin = has_813.unwrap_or_else(|| self.has_unexhausted_card_family(813));
                let has_zfin = has_zeroing.unwrap_or_else(|| self.has_unexhausted_zeroing_finisher());
                let has_any_fin = has_fin || has_zfin;
                if self.double_card_effect_cards > 0 && (has_fin || !has_zfin) {
                    return false;
                }
                if let Some(cdid) = card_def_id {
                    let cfg = &self.ir.battle.card_defs[cdid];
                    if self.double_card_effect_cards == 0 && eff_rem > fin_window {
                        if cfg.tags.is_late_scaling_finisher {
                            return true;
                        }
                        if has_fin && cfg.tags.is_double_effect_enabler {
                            return true;
                        }
                    }
                    if has_any_fin
                        && cfg.tags.is_timed_score_buff_card
                        && eff_rem > (fin_window + 1).max(3)
                    {
                        return true;
                    }
                }
                if let Some(ddid) = drink_def_id {
                    if has_any_fin {
                        let dr = &self.ir.battle.drink_defs[ddid];
                        if dr.tags.is_tutor && eff_rem > fin_window {
                            return true;
                        }
                        if dr.tags.is_score_buff {
                            let dur = dr.tags.score_buff_duration;
                            if dur > 0 && eff_rem > dur {
                                return true;
                            }
                        }
                    }
                }
                false
            }
            Plan::Logic => {
                if let Some(cdid) = card_def_id {
                    let is_zfin = self.ir.battle.card_defs[cdid].tags.is_resource_zeroing_finisher;
                    let is_km = self.ir.battle.card_defs[cdid].tags.is_kimegao_burst;
                    let is_sn = self.ir.battle.card_defs[cdid].tags.is_senobi_delayed_burst;
                    let bid = self.ir.battle.card_defs[cdid].base_id;
                    if is_zfin
                        && !self.has_consumed_genki_engine()
                        && (eff_rem > 1 || self.should_hold_zeroing_for_same_turn_uses(cdid))
                    {
                        return true;
                    }
                    if is_km && eff_rem > self.ir.battle.kimegao_play_max_turns_remaining {
                        return true;
                    }
                    if is_sn {
                        if self.should_hold_senobi_now() || eff_rem <= 1 {
                            return true;
                        }
                    }
                    if bid == 940 {
                        let max_rem = self.ir.battle.senobi_play_max_turns_remaining;
                        if eff_rem > max_rem {
                            if eff_rem > max_rem + 1
                                || self.draw_pile.len() < self.next_turn_expected_draw(2)
                            {
                                return true;
                            }
                        } else if eff_rem == max_rem {
                            let active_cycle =
                                self.hand.len() + self.draw_pile.len() + self.discard_pile.len();
                            if active_cycle <= self.next_turn_expected_draw(1) {
                                return true;
                            }
                        }
                    }
                }
                if let Some(ddid) = drink_def_id {
                    let dr = self.ir.battle.drink_defs[ddid].clone();
                    if dr.tags.is_active_retrigger {
                        let has_km = has_kimegao.unwrap_or_else(|| self.has_unexhausted_kimegao_card());
                        let has_sn = has_senobi.unwrap_or_else(|| self.has_unexhausted_senobi_card());
                        if has_sn {
                            if self.should_hold_senobi_now() {
                                return true;
                            }
                            if eff_rem == self.ir.battle.senobi_play_max_turns_remaining
                                && self.count_active_retrigger_drinks() <= 1
                                && !self
                                    .hand
                                    .iter()
                                    .any(|&u| self.card_def_by_uid(u).tags.is_senobi_delayed_burst)
                            {
                                return true;
                            }
                        }
                        if has_km {
                            if eff_rem > self.ir.battle.kimegao_play_max_turns_remaining {
                                if !self.can_drink25_combo_senobi_now(ddid) {
                                    return true;
                                }
                            } else if eff_rem >= 3
                                && self.count_active_retrigger_drinks() <= 1
                                && !self
                                    .hand
                                    .iter()
                                    .any(|&u| self.card_def_by_uid(u).tags.is_kimegao_burst)
                                && !self.can_drink25_combo_senobi_now(ddid)
                            {
                                return true;
                            }
                        }
                    }
                    if fin_window > 0 && dr.tags.is_score_buff {
                        let dur = dr.tags.score_buff_duration;
                        if dur > 0 && eff_rem > dur {
                            return true;
                        }
                    }
                }
                false
            }
            _ => false,
        }
    }

    pub fn can_use_drink(&self, drink_def_id: usize) -> bool {
        let dr = &self.ir.battle.drink_defs[drink_def_id];
        let h_sz = self.hand.len();
        let is_active_ret_for_plan =
            self.ir.battle.plan == Plan::Logic && dr.tags.is_active_retrigger;
        let is_tutor_for_plan = self.ir.battle.plan == Plan::Sense && dr.tags.is_tutor;
        if h_sz == 0
            && (dr.tags.is_pure_extra_use
                || dr.tags.is_hand_upgrade
                || dr.tags.is_exchange_hand
                || is_active_ret_for_plan)
        {
            return false;
        }
        if h_sz >= MAX_HAND_SIZE {
            if is_tutor_for_plan {
                return false;
            }
            if dr.tags.draw_count > 0 && !dr.tags.is_score_buff {
                return false;
            }
        }
        true
    }

    pub fn count_playable_non_free_cards(&mut self, fin_window: i32, has_813: Option<bool>) -> i32 {
        let eff_rem = self.effective_turns_remaining();
        let plan = self.ir.battle.plan;
        let km_max = self.ir.battle.kimegao_play_max_turns_remaining;
        let mut cnt = 0i32;
        let mut resolved_813 = has_813;
        let hand_uids = self.hand.clone();
        for uid in hand_uids {
            let def_id = self.instances[(uid - 1) as usize].def_id;
            let tags = &self.ir.battle.card_defs[def_id].tags;
            if tags.is_trouble || self.is_free_action_card(uid) {
                continue;
            }
            if !self.can_play_card(uid) {
                continue;
            }
            if plan == Plan::Logic && tags.is_kimegao_burst && eff_rem > km_max {
                continue;
            }
            if plan == Plan::Logic
                && tags.is_senobi_delayed_burst
                && (self.should_hold_senobi_now() || eff_rem <= 1)
            {
                continue;
            }
            if tags.is_resource_zeroing_finisher && eff_rem > 1 {
                if !(plan == Plan::Logic && self.has_consumed_genki_engine()) {
                    continue;
                }
            }
            if fin_window > 0 && self.double_card_effect_cards == 0 {
                if resolved_813.is_none() {
                    resolved_813 =
                        Some(plan == Plan::Sense && self.has_unexhausted_card_family(813));
                }
                if self.should_hold_action(
                    Some(def_id),
                    None,
                    fin_window,
                    resolved_813,
                    None,
                    None,
                    None,
                ) {
                    continue;
                }
            }
            cnt += 1;
        }
        cnt
    }

    pub fn should_defer_drink_for_hand_cap(&self, drink_def_id: usize) -> bool {
        let dr = &self.ir.battle.drink_defs[drink_def_id];
        let eff_rem = self.effective_turns_remaining();
        let h_sz = self.hand.len();
        if !self.can_use_drink(drink_def_id) {
            return true;
        }
        let need = dr.tags.draw_count.max(0) as usize;
        if need == 0 {
            return false;
        }
        if self.ir.battle.plan == Plan::Sense && dr.tags.is_tutor {
            return h_sz >= MAX_HAND_SIZE;
        }
        if h_sz + need <= MAX_HAND_SIZE {
            return false;
        }
        let plan = self.ir.battle.plan;
        let km_max = self.ir.battle.kimegao_play_max_turns_remaining;
        let can_play_first = self.hand.iter().any(|&uid| {
            let cfg = self.card_def_by_uid(uid);
            self.can_play_card(uid)
                && !(plan == Plan::Sense && cfg.tags.is_late_scaling_finisher)
                && !(cfg.tags.is_resource_zeroing_finisher && eff_rem > 1)
                && !(plan == Plan::Logic && cfg.tags.is_kimegao_burst && eff_rem > km_max)
                && !(plan == Plan::Logic
                    && cfg.tags.is_senobi_delayed_burst
                    && (self.should_hold_senobi_now() || eff_rem <= 1))
                && !cfg.tags.is_trouble
        });
        if dr.tags.is_score_buff && eff_rem <= 1 {
            return can_play_first;
        }
        h_sz >= MAX_HAND_SIZE || can_play_first
    }

    pub fn should_defer_drink_now(
        &mut self,
        drink_def_id: usize,
        fin_window: i32,
        has_813: Option<bool>,
    ) -> bool {
        if self.should_defer_drink_for_hand_cap(drink_def_id) {
            return true;
        }
        let dr = &self.ir.battle.drink_defs[drink_def_id];
        if dr.tags.is_hand_upgrade && self.hand.is_empty() {
            return true;
        }
        if dr.tags.is_pure_extra_use {
            let cur_uses = self.card_uses_remaining.max(1);
            let non_free = self.count_playable_non_free_cards(fin_window, has_813);
            if non_free <= cur_uses {
                return true;
            }
        }
        false
    }

    pub fn has_active_turn_skipped_trigger(&self) -> bool {
        for tr in &self.triggers {
            if tr.phase != Phase::TurnSkipped {
                continue;
            }
            if let Some(lim) = tr.limit {
                if tr.triggers_count >= lim {
                    continue;
                }
            }
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    continue;
                }
            }
            if let Some(delay) = tr.delay {
                if delay >= 0 {
                    continue;
                }
            }
            return true;
        }
        false
    }

    pub fn is_trouble_exile_mandatory(&self) -> bool {
        if self.double_card_effect_cards != 0 || self.has_armed_active_retrigger(true) {
            return false;
        }
        if self.should_preserve_active_troubles() {
            return false;
        }
        let rem = self.effective_turns_remaining();
        if rem >= 2 && self.has_active_turn_skipped_trigger() {
            return false;
        }
        rem >= 2
    }

    pub fn should_prune_blank_end_turn(
        &self,
        has_non_trouble_card: bool,
        has_trouble_card: bool,
    ) -> bool {
        if self.double_card_effect_cards != 0 || self.has_armed_active_retrigger(true) {
            return false;
        }
        let rem = self.effective_turns_remaining();
        if rem >= 2 && self.has_active_turn_skipped_trigger() {
            return false;
        }
        if has_trouble_card && self.is_trouble_exile_mandatory() {
            return true;
        }
        if has_non_trouble_card && (self.stamina >= 6 || rem <= 1) {
            return true;
        }
        false
    }

    pub fn is_safe_dominating_free_card(&self, uid: i64, playable: Option<bool>) -> bool {
        if playable == Some(false) {
            return false;
        }
        if (playable.is_none() && !self.can_play_card(uid)) || !self.is_free_action_card(uid) {
            return false;
        }
        let cfg = self.card_def_by_uid(uid);
        if cfg.tags.generates_trouble {
            if !self.is_free_trouble_gen_paired_with_free_exiler(uid, None) {
                return false;
            }
        }
        if cfg.tags.has_exchange_hand {
            return false;
        }
        if self.double_card_effect_cards > 0 && cfg.rarity != Rarity::L {
            return false;
        }
        if self.has_armed_active_retrigger(false)
            && cfg.card_type == CardType::Active
            && cfg.rarity != Rarity::L
        {
            return false;
        }
        if self.has_armed_mental_retrigger(false)
            && cfg.card_type == CardType::Mental
            && cfg.rarity != Rarity::L
        {
            return false;
        }
        if (self.ir.battle.plan == Plan::Sense && cfg.tags.is_double_effect_enabler)
            || cfg.tags.is_resource_zeroing_finisher
        {
            return false;
        }
        if self.should_preserve_active_troubles()
            && (self.has_unused_memory_exile(uid)
                || self.can_exile_deck_or_discard_trouble_on_play(uid, None))
        {
            return false;
        }
        if self.should_defer_exiler_for_free_trouble_generator(uid, None) {
            return false;
        }
        if cfg.tags.has_immediate_multiplicative_scaling {
            return false;
        }
        if cfg.limit_count == Some(1) && self.turns_remaining > 2 {
            let has_cond_blk = cfg
                .action_blocks
                .iter()
                .any(|blk| blk.phase.is_none() && !blk.conditions.is_empty());
            if has_cond_blk {
                let snap = self.snapshot_condition_state(Some(uid), Some(false));
                for blk in &cfg.action_blocks {
                    if blk.phase.is_none()
                        && !blk.conditions.is_empty()
                        && !blk
                            .conditions
                            .iter()
                            .all(|c| self.eval_cond(c, Some(&snap), None, Some(uid)))
                    {
                        return false;
                    }
                }
            }
        }

        let other_playable: Vec<i64> = self
            .hand
            .iter()
            .copied()
            .filter(|&o| o != uid && self.can_play_card(o))
            .collect();
        let has_other_action = !other_playable.is_empty() || !self.available_drinks.is_empty();

        if has_other_action && !cfg.effect_names.is_empty() {
            for tr in &self.triggers {
                if tr.is_hardcoded_p_item_trigger() {
                    continue;
                }
                if let Some(lim) = tr.limit {
                    if tr.triggers_count >= lim {
                        continue;
                    }
                }
                if let Some(ttl) = tr.ttl {
                    if ttl < 0 {
                        continue;
                    }
                }
                if let Some(delay) = tr.delay {
                    if delay >= 0 {
                        continue;
                    }
                }
                let Some(inc_stat) = tr.phase.increase_stat_name() else {
                    continue;
                };
                if !cfg.effect_names.iter().any(|e| e == inc_stat) {
                    continue;
                }
                for atom in &tr.block.non_transient_cond_atoms {
                    if !self.eval_cond(atom, None, None, Some(tr.owner_uid)) {
                        return false;
                    }
                }
            }
        }

        let (c_var, c_amt, nullify_key) = self.effective_cost_with_nullify(uid, false);
        let cost_waived = nullify_key.is_some()
            || ((c_var == CostVar::Cost || c_var == CostVar::Stamina)
                && self.is_stamina_cost_waived(cfg));

        if let Some(nk) = nullify_key {
            if !other_playable.is_empty() {
                let (_, raw_amt, _) = self.effective_cost_with_nullify(uid, true);
                for &o in &other_playable {
                    let (o_var, _, o_nk) = self.effective_cost_with_nullify(o, false);
                    if o_nk == Some(nk) && (o_var == CostVar::Cost || o_var == CostVar::Stamina) {
                        let (_, o_raw_amt, _) = self.effective_cost_with_nullify(o, true);
                        if o_raw_amt > raw_amt {
                            return false;
                        }
                    }
                }
            }
        }

        if c_var == CostVar::Motivation && c_amt > 0 && self.turns_remaining > 4 {
            let mot_now = self.buffs[BuffKey::Motivation.idx()];
            let rem_mot = mot_now - c_amt;
            let has_eng = self.has_motivation_engine();
            if has_eng {
                if cfg.tags.is_repeatable_pure_active && rem_mot < 2 {
                    return false;
                }
            } else if cfg.tags.is_repeatable_pure_active {
                if rem_mot < 5 {
                    return false;
                }
            } else if rem_mot < 1 {
                return false;
            }
        }

        let mut hp_spill = 0i64;
        let mut rem_hp = self.stamina;
        let mut rem_pool = self.genki + self.stamina;
        if !cost_waived && c_amt > 0 {
            if c_var == CostVar::Stamina {
                hp_spill = self.stamina.min(c_amt);
                rem_hp = self.stamina - c_amt;
                rem_pool = self.genki + rem_hp.max(0);
            } else if c_var == CostVar::Cost {
                hp_spill = (c_amt - self.genki).max(0);
                rem_hp = self.stamina - hp_spill;
                let rem_genki = (self.genki - c_amt).max(0);
                rem_pool = rem_genki + rem_hp.max(0);
            }
        }

        if !cost_waived && (c_var == CostVar::Stamina || c_var == CostVar::Cost) && hp_spill > 0 {
            if self.turns_remaining > 2 && rem_hp <= 2 {
                return false;
            }
            if c_var == CostVar::Cost
                && hp_spill >= 4
                && other_playable.iter().any(|&o| {
                    let ocfg = self.card_def_by_uid(o);
                    ocfg.effect_names
                        .iter()
                        .any(|e| e == "genki" || e == "fixedGenki")
                })
            {
                return false;
            }
            if has_other_action {
                let mut hypothetical_snap: Option<ConditionSnapshot> = None;
                for tr in &self.triggers {
                    if tr.is_hardcoded_p_item_trigger() {
                        continue;
                    }
                    if let Some(lim) = tr.limit {
                        if tr.triggers_count >= lim {
                            continue;
                        }
                    }
                    if let Some(ttl) = tr.ttl {
                        if ttl < 0 {
                            continue;
                        }
                    }
                    if let Some(delay) = tr.delay {
                        if delay >= 0 {
                            continue;
                        }
                    }
                    for atom in &tr.block.stamina_cond_atoms {
                        if self.eval_cond(atom, None, None, Some(tr.owner_uid)) {
                            let hsnap = hypothetical_snap.get_or_insert_with(|| {
                                let mut s = self.snapshot_condition_state(None, None);
                                s.stamina = rem_hp.max(0);
                                s
                            });
                            if !self.eval_cond(atom, Some(hsnap), None, Some(tr.owner_uid)) {
                                return false;
                            }
                        }
                    }
                }
            }
        }

        let non_free_playable: Vec<i64> = other_playable
            .iter()
            .copied()
            .filter(|&o| !self.is_free_action_card(o))
            .collect();
        if !non_free_playable.is_empty() && c_amt > 0 {
            match c_var {
                CostVar::Motivation
                | CostVar::GoodImpressionTurns
                | CostVar::Concentration
                | CostVar::GoodConditionTurns => {
                    let bk = c_var.as_buff_key().unwrap();
                    let rem_val = self.buffs[bk.idx()] - c_amt;
                    let any_ok = non_free_playable.iter().any(|&o| {
                        let (ov_var, ov_amt) = self.effective_cost(o);
                        ov_var != c_var || rem_val >= ov_amt
                    });
                    if !any_ok {
                        return false;
                    }
                    if c_var == CostVar::GoodConditionTurns {
                        for &o in &non_free_playable {
                            let min_gc = self.card_def_by_uid(o).tags.min_gc_play_cond as i64;
                            if min_gc > 0 && rem_val < min_gc {
                                return false;
                            }
                        }
                    }
                }
                CostVar::Stamina if !cost_waived => {
                    let any_ok = non_free_playable.iter().any(|&o| {
                        let (ov_var, ov_amt) = self.effective_cost(o);
                        ov_var != CostVar::Stamina || rem_hp >= ov_amt
                    });
                    if !any_ok {
                        return false;
                    }
                }
                CostVar::Cost if !cost_waived => {
                    let any_ok = non_free_playable.iter().any(|&o| {
                        let (ov_var, ov_amt) = self.effective_cost(o);
                        let ocfg = self.card_def_by_uid(o);
                        if ov_amt <= 0
                            || ((ov_var == CostVar::Cost || ov_var == CostVar::Stamina)
                                && self.is_stamina_cost_waived(ocfg))
                        {
                            return true;
                        }
                        match ov_var {
                            CostVar::Cost => rem_pool >= ov_amt,
                            CostVar::Stamina => rem_hp >= ov_amt,
                            _ => true,
                        }
                    });
                    if !any_ok {
                        return false;
                    }
                }
                _ => {}
            }
        }

        true
    }

    pub fn can_play_free_mental_before_armed_active(
        &self,
        mental_uid: i64,
        active_uids: &[i64],
    ) -> bool {
        if active_uids.is_empty() {
            return false;
        }
        let cfg = self.card_def_by_uid(mental_uid);
        if cfg.card_type != CardType::Mental {
            return false;
        }
        if !self.is_safe_dominating_free_card(mental_uid, None) {
            return false;
        }
        let (m_var, m_amt) = self.effective_cost(mental_uid);
        let mut post_genki = self.genki;
        let mut post_stamina = self.stamina;
        let mut post_buffs = self.buffs;
        match m_var {
            CostVar::Cost => {
                let spend_g = post_genki.min(m_amt);
                post_genki -= spend_g;
                post_stamina -= m_amt - spend_g;
            }
            CostVar::Stamina => {
                post_stamina -= m_amt;
            }
            CostVar::None => {}
            other => {
                if let Some(bk) = other.as_buff_key() {
                    post_buffs[bk.idx()] -= m_amt;
                    if post_buffs[bk.idx()] < 0 {
                        return false;
                    }
                }
            }
        }
        if post_stamina < 0 {
            return false;
        }
        for &t_uid in active_uids {
            let (t_var, t_amt) = self.effective_cost(t_uid);
            let affordable = match t_var {
                CostVar::None => true,
                CostVar::Cost => (post_genki + post_stamina) >= t_amt,
                CostVar::Stamina => post_stamina >= t_amt,
                other => {
                    if let Some(bk) = other.as_buff_key() {
                        post_buffs[bk.idx()] >= t_amt
                    } else {
                        true
                    }
                }
            };
            if affordable {
                return true;
            }
        }
        false
    }

    // -----------------------------------------------------------------------
    // Step Execution: play_card / use_drink / end_turn
    // -----------------------------------------------------------------------

    pub fn step(&mut self, action: SimAction) {
        match action {
            SimAction::Card(h_idx) => self.play_card(h_idx),
            SimAction::Drink(d_idx) => self.use_drink(d_idx),
            SimAction::EndTurn => self.end_turn(),
        }
    }

    pub fn play_card(&mut self, hand_idx: usize) {
        let uid = self.hand.remove(hand_idx);
        self.use_card(uid, false);
    }

    fn use_card(&mut self, uid: i64, using_free: bool) {
        let def_id = self.instances[(uid - 1) as usize].def_id;
        let card_type = self.ir.battle.card_defs[def_id].card_type;
        let rarity = self.ir.battle.card_defs[def_id].rarity;
        let limit_count = self.ir.battle.card_defs[def_id].limit_count;
        let base_id = self.ir.battle.card_defs[def_id].base_id;
        let memory_extra_use_limit = self.ir.battle.card_defs[def_id].memory_extra_use_limit;
        let free_extra_use_first_play = self.ir.battle.card_defs[def_id].free_extra_use_first_play;
        let cfg_memory_draw = self.ir.battle.card_defs[def_id].memory_draw_on_play;

        let prev_used = self.used_card;
        let prev_buff_cost_consumed = self.buff_cost_consumed;
        let prev_retrigger_claimed = self.retrigger_claimed_this_card;
        self.used_card = Some(uid);
        self.retrigger_claimed_this_card = false;

        self.fire_phase(Phase::BeforeCardUsed, None, None, Some(false));
        let pre_cost_snap = self.snapshot_condition_state(Some(uid), Some(false));

        let mut skip_actions = false;
        self.buff_cost_consumed = false;
        let mut memory_draw_count = 0usize;

        if using_free {
            let play_conds = self.ir.battle.card_defs[def_id].play_conditions.clone();
            if !play_conds.is_empty() {
                let live_snap = self.snapshot_condition_state(Some(uid), Some(false));
                for cond in &play_conds {
                    if !self.eval_cond(cond, Some(&live_snap), None, Some(uid)) {
                        skip_actions = true;
                        break;
                    }
                }
            }
        } else {
            let outer_phase = self.phase;
            self.phase = Some(Phase::ProcessCost);
            let (cost_var, eff_amt, nullify_key) = self.effective_cost_with_nullify(uid, false);
            if let Some(nk) = nullify_key {
                let cur = self.buffs[nk.idx()];
                self.set_buff_value(nk, cur - 1);
            }
            if cost_var == CostVar::Cost && eff_amt > 0 {
                let shield_used = self.genki.min(eff_amt);
                self.genki -= shield_used;
                if shield_used > 0 {
                    self.consumed_genki += shield_used;
                }
                let hp_used = eff_amt - shield_used;
                self.consume_stamina(hp_used);
            } else if cost_var == CostVar::Stamina && eff_amt > 0 {
                self.consume_stamina(eff_amt);
            } else if eff_amt > 0 {
                if let Some(bk) = cost_var.as_buff_key() {
                    let prev_b = self.buffs[bk.idx()];
                    self.set_buff_value(bk, prev_b - eff_amt);
                    let new_b = self.buffs[bk.idx()];
                    if bk == BuffKey::GoodImpressionTurns && new_b < prev_b {
                        self.consumed_good_impression_turns += prev_b - new_b;
                    }
                    if bk.is_consumable_buff() && new_b < prev_b {
                        self.buff_cost_consumed = true;
                    }
                }
            }
            self.phase = outer_phase;

            let mut first_free = false;
            if self.has_unused_memory_extra_use(uid) {
                let new_cnt = self
                    .memory_extra_use_counts
                    .get(&base_id)
                    .copied()
                    .unwrap_or(0)
                    + 1;
                self.memory_extra_use_counts.insert(base_id, new_cnt);
                let eff_lim = if memory_extra_use_limit > 0 {
                    memory_extra_use_limit
                } else if free_extra_use_first_play {
                    1
                } else {
                    0
                };
                if new_cnt >= eff_lim {
                    self.memory_extra_used_uids.insert(uid);
                    self.memory_extra_used_base_ids.insert(base_id);
                }
                first_free = true;
                memory_draw_count = cfg_memory_draw.max(0) as usize;
            }
            if !first_free {
                self.card_uses_remaining = (self.card_uses_remaining - 1).max(0);
            }

            if self.has_unused_memory_exile(uid) {
                self.memory_exile_used_uids.insert(uid);
                self.memory_exile_used_base_ids.insert(base_id);
                self.exile_one_trouble();
            }
        }

        // cardUsed / activeCardUsed / mentalCardUsed
        self.fire_phase(Phase::CardUsed, Some(&pre_cost_snap), None, Some(false));
        if card_type == CardType::Active {
            self.fire_phase(Phase::ActiveCardUsed, Some(&pre_cost_snap), None, Some(false));
        } else if card_type == CardType::Mental {
            self.fire_phase(Phase::MentalCardUsed, Some(&pre_cost_snap), None, Some(false));
        }

        if !skip_actions {
            let outer_phase = self.phase;
            let prev_cm = self.concentration_multiplier;
            let prev_gcm = self.good_condition_multiplier;
            let prev_mm = self.motivation_multiplier;
            self.phase = Some(Phase::ProcessCard);

            let actions = self.ir.battle.card_defs[def_id].action_blocks.clone();
            if self.double_card_effect_cards > 0 && rarity != Rarity::L {
                self.double_card_effect_cards -= 1;
                self.next_counter_key -= 1;
                let ckey = self.next_counter_key;
                self.concentration_multiplier = 1.0;
                self.good_condition_multiplier = 1.0;
                self.motivation_multiplier = 1.0;
                self.trigger_action_blocks(&actions, Some(uid), uid, true, None, Some(ckey), None);
            }
            self.concentration_multiplier = 1.0;
            self.good_condition_multiplier = 1.0;
            self.motivation_multiplier = 1.0;
            self.trigger_action_blocks(&actions, Some(uid), uid, true, None, None, None);

            self.concentration_multiplier = prev_cm;
            self.good_condition_multiplier = prev_gcm;
            self.motivation_multiplier = prev_mm;
            self.phase = outer_phase;
        }

        self.cards_used += 1;
        self.turn_cards_used += 1;
        if card_type == CardType::Active {
            self.active_cards_used += 1;
        }

        let post_action_snap = self.snapshot_condition_state(Some(uid), Some(false));

        if limit_count == Some(1) {
            self.exhaust_pile.push(uid);
            self.fire_phase(
                Phase::CardRemoved,
                Some(&post_action_snap),
                None,
                Some(false),
            );
        } else {
            self.discard_pile.push(uid);
        }

        if memory_draw_count > 0 {
            self.draw_cards(memory_draw_count);
        }

        if self.buff_cost_consumed {
            self.fire_phase(
                Phase::BuffCostConsumed,
                Some(&pre_cost_snap),
                None,
                Some(false),
            );
            self.buff_cost_consumed = false;
        }

        self.fire_phase(
            Phase::AfterCardUsed,
            Some(&post_action_snap),
            None,
            Some(false),
        );
        if card_type == CardType::Active {
            self.fire_phase(
                Phase::AfterActiveCardUsed,
                Some(&post_action_snap),
                None,
                Some(false),
            );
        } else if card_type == CardType::Mental {
            self.fire_phase(
                Phase::AfterMentalCardUsed,
                Some(&post_action_snap),
                None,
                Some(false),
            );
        }

        self.last_used_card = Some(uid);
        self.used_card = prev_used;
        self.buff_cost_consumed = prev_buff_cost_consumed;
        self.retrigger_claimed_this_card = prev_retrigger_claimed;

        if !using_free && self.card_uses_remaining <= 0 {
            self.end_turn();
        }
    }

    pub fn use_drink(&mut self, drink_idx: usize) {
        let drink_def_id = self.available_drinks.remove(drink_idx);
        let drink_id = self.ir.battle.drink_defs[drink_def_id].drink_id;
        let actions = self.ir.battle.drink_defs[drink_def_id].action_blocks.clone();
        let owner_uid = -(drink_id as i64);

        let outer_phase = self.phase;
        self.phase = Some(Phase::UseDrink);
        self.trigger_action_blocks(&actions, None, owner_uid, false, None, None, None);
        self.phase = outer_phase;
    }

    pub fn end_turn(&mut self) {
        // 0. Voluntary SKIP recovers +2 HP and fires turnSkipped
        if self.card_uses_remaining > 0 {
            self.stamina = (self.stamina + 2).min(self.max_stamina);
            self.fire_phase(Phase::TurnSkipped, None, None, Some(false));
        }

        // 1. Fire endOfTurn listeners BEFORE discarding hand
        self.fire_phase(Phase::EndOfTurn, None, None, Some(false));

        // 2. Settle Good Impression score at end of turn
        let gi = self.buffs[BuffKey::GoodImpressionTurns.idx()];
        if gi > 0 {
            let n_ticks = (1 + self.extra_gi_eot_triggers()).max(0);
            let raw_tick = (gi as f64) * (1.0 + self.total_gi_effect_buff().max(0.0));
            for _ in 0..n_ticks {
                self.score += self.compute_final_score_gain(raw_tick, true);
            }
        }

        // 3. Decrement turn-based stat durations (respecting EOT fresh flags) & timed buffs
        for bk in BuffKey::EOT_DECREMENT_KEYS {
            let i = bk.idx();
            if self.fresh_turn_stat_buffs[i] {
                self.fresh_turn_stat_buffs[i] = false;
            } else if self.buffs[i] > 0 {
                self.buffs[i] -= 1;
            }
        }

        Self::step_timed_f64(&mut self.timed_gi_effect_buffs);
        Self::step_timed_f64(&mut self.timed_gi_gain_buffs);
        Self::step_timed_f64(&mut self.timed_score_buffs);
        Self::step_timed_i64(&mut self.timed_extra_gi_eot);
        Self::step_timed_f64(&mut self.timed_conc_effect_buffs);
        Self::step_timed_f64(&mut self.timed_gc_gain_buffs);
        Self::step_timed_i64(&mut self.timed_gc_addition_buffs);
        Self::step_timed_f64(&mut self.timed_conc_gain_buffs);
        Self::step_timed_i64(&mut self.timed_conc_addition_buffs);
        Self::step_timed_i64(&mut self.timed_mot_addition_buffs);
        Self::step_timed_f64(&mut self.timed_mot_gain_buffs);
        Self::step_timed_f64(&mut self.timed_score_debuffs);

        // 4. Reset one-turn fields & update trigger ttl/delay & prune expired triggers
        self.card_uses_remaining = 0;
        self.turn_cards_used = 0;
        self.triggers.retain_mut(|tr| {
            if let Some(ref mut ttl) = tr.ttl {
                if *ttl != -1 {
                    *ttl -= 1;
                }
            }
            if let Some(ref mut delay) = tr.delay {
                if *delay != -1 {
                    *delay -= 1;
                }
            }
            if let Some(lim) = tr.limit {
                if tr.triggers_count >= lim {
                    return false;
                }
            }
            if let Some(ttl) = tr.ttl {
                if ttl < 0 {
                    return false;
                }
            }
            true
        });

        // 5. Discard remaining hand
        self.discard_pile.extend(self.hand.drain(..));

        // 6. Advance turn if remaining
        self.turns_elapsed += 1;
        self.turns_remaining -= 1;
        if self.metamorphosis == Metamorphosis::Preparation
            && self.turns_elapsed >= (self.ir.battle.total_turns / 2)
        {
            self.metamorphosis = Metamorphosis::Performance;
        }
        if self.turns_remaining <= 0 {
            return;
        }
        self.turn += 1;
        self.start_turn(false);
    }

    fn exile_one_trouble(&mut self) {
        let mut cands: Vec<(Zone, i64)> = Vec::new();
        for (z, list) in [
            (Zone::Hand, &self.hand),
            (Zone::Deck, &self.draw_pile),
            (Zone::Discarded, &self.discard_pile),
        ] {
            for &uid in list {
                if self.card_def_by_uid(uid).tags.is_trouble {
                    cands.push((z, uid));
                }
            }
        }
        if cands.is_empty() {
            return;
        }
        let pick = self.rng.gen_range_usize(cands.len());
        let (zone, uid) = cands[pick];
        self.remove_from_zone(zone, uid);
        self.exhaust_pile.push(uid);
    }

    // -----------------------------------------------------------------------
    // Block / Trigger / Action / Expression VM
    // -----------------------------------------------------------------------

    fn apply_growth_actions(&mut self, targets: &[TargetIR], actions: &[ActionIR], owner_uid: i64) {
        let mut matched: HashSet<i64> = HashSet::new();
        for t in targets {
            for u in self.eval_target(t, None, Some(owner_uid)) {
                matched.insert(u);
            }
        }
        for uid in matched {
            if uid <= 0 {
                continue;
            }
            for act in actions {
                if let ActionIR::ApplyGrowth {
                    field,
                    assign_op,
                    rhs,
                } = act
                {
                    let val = self.eval_expr(rhs, None, None, Some(owner_uid));
                    let inst = &mut self.instances[(uid - 1) as usize];
                    let gr = inst.growth.get_or_insert_with(|| Box::new(CardGrowth::default()));
                    gr.apply(field, *assign_op, val);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn trigger_action_blocks(
        &mut self,
        blocks: &[BlockIR],
        owner_card_uid: Option<i64>,
        eff_owner_uid: i64,
        is_from_card: bool,
        cond_snap: Option<&ConditionSnapshot>,
        counter_key: Option<i64>,
        trig_ctx: Option<(i64, i64)>, // (owner_uid, counter_key)
    ) {
        if blocks.is_empty() {
            return;
        }
        let owned_snap;
        let snap = if let Some(s) = cond_snap {
            s
        } else {
            owned_snap = self.snapshot_condition_state(
                if is_from_card { owner_card_uid } else { None },
                None,
            );
            &owned_snap
        };

        for blk in blocks {
            if let Some(phase) = blk.phase {
                let ckey = counter_key.unwrap_or(eff_owner_uid);
                self.card_effect_counters.entry(ckey).or_insert(0);
                self.card_turn_counters.entry(ckey).or_insert(0);
                let is_card_res = is_from_card && phase == Phase::Turn && blk.limit == Some(1);
                self.triggers.push(ActiveTrigger {
                    owner_uid: eff_owner_uid,
                    counter_key: ckey,
                    p_item_id: None,
                    phase,
                    limit: blk.limit,
                    ttl: blk.ttl,
                    delay: blk.delay,
                    group: blk.group,
                    triggers_count: 0,
                    is_passive_card_effect: false,
                    is_card_reservation: is_card_res,
                    grants_double_card_effect: blk.grants_double_card_effect,
                    counts_in_dsl_rem_obs: false,
                    is_hardcoded_p_item_priority: false,
                    block: blk.clone(),
                });
                continue;
            }

            if !blk.conditions.is_empty() {
                let trig_ckey = trig_ctx.map(|t| t.1);
                let trig_ouid = trig_ctx.map(|t| t.0).or(Some(eff_owner_uid));
                let all_ok = blk
                    .conditions
                    .iter()
                    .all(|c| self.eval_cond(c, Some(snap), trig_ckey, trig_ouid));
                if !all_ok {
                    continue;
                }
            }

            if !blk.targets.is_empty() {
                self.apply_growth_actions(&blk.targets, &blk.actions, eff_owner_uid);
            } else if !blk.actions.is_empty() {
                let prev_cm = self.concentration_multiplier;
                let prev_gcm = self.good_condition_multiplier;
                let prev_mm = self.motivation_multiplier;
                self.concentration_multiplier = 1.0;
                self.good_condition_multiplier = 1.0;
                self.motivation_multiplier = 1.0;

                let mut score_repeats = owner_card_uid
                    .and_then(|u| self.instance(u))
                    .and_then(|inst| inst.growth.as_ref())
                    .map_or(0, |gr| gr.g_score_times.round() as i32)
                    .max(0);

                for act in &blk.actions {
                    self.exec_single_action(act, owner_card_uid, eff_owner_uid, trig_ctx);
                    if score_repeats > 0 && matches!(act, ActionIR::AssignScore { .. }) {
                        let reps = score_repeats;
                        score_repeats = 0;
                        for _ in 0..reps {
                            self.exec_single_action(act, owner_card_uid, eff_owner_uid, trig_ctx);
                        }
                    }
                }

                self.concentration_multiplier = prev_cm;
                self.good_condition_multiplier = prev_gcm;
                self.motivation_multiplier = prev_mm;
            }

            if !blk.effects.is_empty() {
                self.trigger_action_blocks(
                    &blk.effects,
                    owner_card_uid,
                    eff_owner_uid,
                    is_from_card,
                    Some(snap),
                    counter_key,
                    trig_ctx,
                );
            }
        }
    }

    fn fire_phase(
        &mut self,
        phase: Phase,
        condition_snapshot: Option<&ConditionSnapshot>,
        registered_before: Option<usize>,
        is_direct: Option<bool>,
    ) {
        let outer_phase = self.phase;
        let outer_parent = self.parent_phase;
        let outer_direct = self.current_change_is_direct;
        let outer_res_is_card = self.active_reservation_is_card;

        self.parent_phase = outer_phase;
        self.phase = Some(phase);
        self.active_reservation_is_card = false;
        self.current_change_is_direct = is_direct.unwrap_or_else(|| {
            outer_phase.map_or(false, Phase::is_direct_change_phase) || outer_res_is_card
        });

        let limit_len = registered_before
            .unwrap_or(self.triggers.len())
            .min(self.triggers.len());

        let mut matching: Vec<usize> = Vec::new();
        for ti in 0..limit_len {
            if self.triggers[ti].phase == phase {
                matching.push(ti);
            }
        }

        if !matching.is_empty() {
            // Stable sort by (group, !is_hardcoded_p_item_priority):
            // - group 0 hardcoded P-items run BEFORE group 0 normal triggers
            // - group 1 triggers (e.g. #180/#181) run AFTER group 0 with fresh snapshot
            matching.sort_by_key(|&ti| {
                let tr = &self.triggers[ti];
                (tr.group, !tr.is_hardcoded_p_item_priority)
            });

            let owned_init_snap = if condition_snapshot.is_none() {
                let needs_snap = matching.iter().any(|&ti| {
                    let tr = &self.triggers[ti];
                    if let Some(lim) = tr.limit {
                        if tr.triggers_count >= lim {
                            return false;
                        }
                    }
                    if let Some(ttl) = tr.ttl {
                        if ttl < 0 {
                            return false;
                        }
                    }
                    if let Some(delay) = tr.delay {
                        if delay >= 0 {
                            return false;
                        }
                    }
                    if tr.grants_double_card_effect && self.retrigger_claimed_this_card {
                        return false;
                    }
                    !tr.block.conditions.is_empty() || !tr.block.effects.is_empty()
                });
                if needs_snap {
                    Some(self.snapshot_condition_state(
                        self.used_card,
                        Some(self.current_change_is_direct),
                    ))
                } else {
                    None
                }
            } else {
                None
            };

            let first_group = self.triggers[matching[0]].group;
            let mut cur_group = first_group;
            let mut cur_owned_snap: Option<ConditionSnapshot> = owned_init_snap;

            for ti in matching {
                let grp = self.triggers[ti].group;
                if grp != cur_group {
                    cur_group = grp;
                    if condition_snapshot.is_none() {
                        cur_owned_snap = Some(self.snapshot_condition_state(
                            self.used_card,
                            Some(self.current_change_is_direct),
                        ));
                    }
                }

                // Check trigger liveness
                {
                    let tr = &self.triggers[ti];
                    if let Some(lim) = tr.limit {
                        if tr.triggers_count >= lim {
                            continue;
                        }
                    }
                    if let Some(pid) = tr.p_item_id {
                        if let Some(Some(max_t)) = self.p_item_max_triggers.get(&pid) {
                            let cur_cnt = self.p_item_trigger_counts.get(&pid).copied().unwrap_or(0);
                            if cur_cnt >= *max_t {
                                continue;
                            }
                        }
                    }
                    if let Some(ttl) = tr.ttl {
                        if ttl < 0 {
                            continue;
                        }
                    }
                    if let Some(delay) = tr.delay {
                        if delay >= 0 {
                            continue;
                        }
                    }
                    if tr.grants_double_card_effect && self.retrigger_claimed_this_card {
                        continue;
                    }
                }

                let owner_uid = self.triggers[ti].owner_uid;
                let counter_key = self.triggers[ti].counter_key;
                let is_card_res = self.triggers[ti].is_card_reservation;
                let p_item_id = self.triggers[ti].p_item_id;
                let grp_snap_ref = condition_snapshot.or(cur_owned_snap.as_ref());

                if !self.triggers[ti].block.conditions.is_empty() {
                    let conds = self.triggers[ti].block.conditions.clone();
                    let passed = conds.iter().all(|c| {
                        self.eval_cond(c, grp_snap_ref, Some(counter_key), Some(owner_uid))
                    });
                    if !passed {
                        continue;
                    }
                }

                self.triggers[ti].triggers_count += 1;
                if self.triggers[ti].grants_double_card_effect {
                    self.retrigger_claimed_this_card = true;
                }
                if let Some(pid) = p_item_id {
                    *self.p_item_trigger_counts.entry(pid).or_insert(0) += 1;
                }

                let prev_res = self.active_reservation_is_card;
                let prev_cm = self.concentration_multiplier;
                let prev_gcm = self.good_condition_multiplier;
                let prev_mm = self.motivation_multiplier;
                self.active_reservation_is_card = is_card_res;
                self.concentration_multiplier = 1.0;
                self.good_condition_multiplier = 1.0;
                self.motivation_multiplier = 1.0;

                let actions = self.triggers[ti].block.actions.clone();
                let effects = self.triggers[ti].block.effects.clone();

                for act in &actions {
                    self.exec_single_action(
                        act,
                        None,
                        owner_uid,
                        Some((owner_uid, counter_key)),
                    );
                }

                if !effects.is_empty() {
                    let active_uids = self.all_active_uids();
                    let owner_card_uid = if owner_uid > 0 && active_uids.contains(&owner_uid) {
                        Some(owner_uid)
                    } else if owner_uid >= 0 {
                        self.used_card
                    } else {
                        None
                    };
                    if owner_card_uid.is_some() || owner_uid < 0 {
                        self.trigger_action_blocks(
                            &effects,
                            owner_card_uid,
                            owner_uid,
                            is_card_res,
                            grp_snap_ref,
                            Some(counter_key),
                            Some((owner_uid, counter_key)),
                        );
                    }
                }

                self.concentration_multiplier = prev_cm;
                self.good_condition_multiplier = prev_gcm;
                self.motivation_multiplier = prev_mm;
                self.active_reservation_is_card = prev_res;
            }
        }

        self.phase = outer_phase;
        self.parent_phase = outer_parent;
        self.current_change_is_direct = outer_direct;
        self.active_reservation_is_card = outer_res_is_card;
    }

    fn add_good_impression_direct(&mut self, base_amt: f64) {
        if base_amt <= 0.0 {
            return;
        }
        let gain_mult = 1.0 + self.total_gi_gain_buff().max(0.0);
        let gained = ceil_int(base_amt * gain_mult);
        let cur = self.buffs[BuffKey::GoodImpressionTurns.idx()];
        let new_val = cur + gained;
        self.set_buff_value(BuffKey::GoodImpressionTurns, new_val);
        if new_val > cur {
            let prev = self.good_impression_turns_delta;
            self.good_impression_turns_delta = new_val - cur;
            self.fire_phase(Phase::GoodImpressionTurnsIncreased, None, None, Some(true));
            self.good_impression_turns_delta = prev;
        }
    }

    fn add_good_impression_indirect(&mut self, base_amt: f64) {
        if base_amt <= 0.0 {
            return;
        }
        let gain_mult = 1.0 + self.total_gi_gain_buff().max(0.0);
        let gained = ceil_int(base_amt * gain_mult);
        let cur = self.buffs[BuffKey::GoodImpressionTurns.idx()];
        let new_val = cur + gained;
        self.set_buff_value(BuffKey::GoodImpressionTurns, new_val);
        if new_val > cur {
            self.fire_stat_increased(Phase::GoodImpressionTurnsIncreased, new_val - cur, false);
        }
    }

    pub(crate) fn exec_single_action(
        &mut self,
        act: &ActionIR,
        owner_card_uid: Option<i64>,
        eff_owner_uid: i64,
        trig_ctx: Option<(i64, i64)>,
    ) {
        let trig_ckey = trig_ctx.map(|t| t.1);
        let trig_ouid = trig_ctx.map(|t| t.0).or(Some(eff_owner_uid));

        match act {
            ActionIR::AssignScore {
                rhs,
                uses_gi,
                uses_mot,
                uses_genki,
            } => {
                let mut val = self.eval_expr(rhs, None, trig_ckey, trig_ouid);
                if let Some(ouid) = owner_card_uid {
                    if let Some(ref gr) = self.instances[(ouid - 1) as usize].growth {
                        if *uses_gi && gr.g_score_by_gi != 0.0 {
                            val += (self.buffs[BuffKey::GoodImpressionTurns.idx()] as f64)
                                * gr.g_score_by_gi;
                        } else if *uses_mot && gr.g_score_by_mot != 0.0 {
                            val +=
                                (self.buffs[BuffKey::Motivation.idx()] as f64) * gr.g_score_by_mot;
                        } else if *uses_genki && gr.g_score_by_genki != 0.0 {
                            val += (self.genki as f64) * gr.g_score_by_genki;
                        } else if gr.g_score != 0.0 {
                            val += gr.g_score;
                        }
                    }
                }
                self.score += self.compute_final_score_gain(val, true);
            }

            ActionIR::AssignGenki { assign_op, rhs } => {
                let mut val = self.eval_expr(rhs, None, trig_ckey, trig_ouid);
                if *assign_op == AssignOp::AddAssign {
                    if let Some(ouid) = owner_card_uid {
                        if let Some(ref gr) = self.instances[(ouid - 1) as usize].growth {
                            val += gr.g_genki;
                        }
                    }
                    if self.buffs[BuffKey::NullifyGenkiTurns.idx()] > 0 {
                        return;
                    }
                    if val > 0.0 {
                        let prev_g = self.genki;
                        let mot_now = self.buffs[BuffKey::Motivation.idx()].max(0) as f64;
                        let mut raw_g = val + mot_now * self.motivation_multiplier;
                        if self.buffs[BuffKey::UneaseTurns.idx()] > 0 {
                            raw_g *= 0.67;
                        }
                        self.genki += ceil_int(raw_g);
                        if self.genki > prev_g {
                            self.fire_genki_increased_if_direct(self.genki - prev_g);
                        }
                    }
                } else {
                    let prev_g = self.genki;
                    match assign_op {
                        AssignOp::Assign => self.genki = ceil_int(val).max(0),
                        AssignOp::SubAssign => {
                            self.genki = ceil_int((self.genki as f64) - val.max(0.0)).max(0)
                        }
                        AssignOp::MulAssign => {
                            self.genki = ceil_int((self.genki as f64) * val).max(0)
                        }
                        AssignOp::DivAssign => {
                            if val > 0.0 {
                                self.genki = ceil_int((self.genki as f64) / val).max(0);
                            }
                        }
                        AssignOp::AddAssign => unreachable!(),
                    }
                    if self.genki < prev_g {
                        self.consumed_genki += prev_g - self.genki;
                    } else if self.genki > prev_g {
                        self.fire_genki_increased_if_direct(self.genki - prev_g);
                    }
                }
            }

            ActionIR::AssignFixedGenki { rhs } => {
                let val = self.eval_expr(rhs, None, trig_ckey, trig_ouid);
                let prev_g = self.genki;
                self.genki = ceil_int((self.genki as f64) + val).max(0);
                if self.genki > prev_g {
                    self.fire_genki_increased_if_direct(self.genki - prev_g);
                }
            }

            ActionIR::AssignStamina { assign_op, rhs } => {
                let val = self.eval_expr(rhs, None, trig_ckey, trig_ouid);
                match assign_op {
                    AssignOp::SubAssign => {
                        let mut eff_float = val;
                        if self.buffs[BuffKey::HalfCostTurns.idx()] > 0 {
                            eff_float *= 0.5;
                        }
                        if self.buffs[BuffKey::DoubleCostTurns.idx()] > 0 {
                            eff_float *= 2.0;
                        }
                        let mut cost_amt = ceil_int(eff_float);
                        cost_amt -= self.buffs[BuffKey::CostReduction.idx()];
                        cost_amt += self.buffs[BuffKey::CostIncrease.idx()];
                        self.consume_stamina(cost_amt.max(0));
                    }
                    AssignOp::AddAssign => {
                        self.stamina =
                            ceil_int((self.stamina as f64) + val).min(self.max_stamina);
                    }
                    AssignOp::Assign => {
                        let prev_s = self.stamina;
                        self.stamina = ceil_int(val).clamp(0, self.max_stamina);
                        if self.stamina < prev_s {
                            let lost = prev_s - self.stamina;
                            self.consumed_stamina += lost;
                            self.fire_stamina_decreased_if_direct(lost);
                        }
                    }
                    AssignOp::DivAssign => {
                        if val > 0.0 {
                            let prev_s = self.stamina;
                            self.stamina = ceil_int((self.stamina as f64) / val).max(0);
                            if self.stamina < prev_s {
                                let lost = prev_s - self.stamina;
                                self.consumed_stamina += lost;
                                self.fire_stamina_decreased_if_direct(lost);
                            }
                        }
                    }
                    AssignOp::MulAssign => {}
                }
            }

            ActionIR::AssignFixedStamina { assign_op, rhs } => {
                let val = self.eval_expr(rhs, None, trig_ckey, trig_ouid);
                match assign_op {
                    AssignOp::SubAssign => {
                        let prev_s = self.stamina;
                        self.stamina = ceil_int((self.stamina as f64) - val).max(0);
                        if self.stamina < prev_s {
                            let lost = prev_s - self.stamina;
                            self.consumed_stamina += lost;
                            self.fire_stamina_decreased_if_direct(lost);
                        }
                    }
                    AssignOp::AddAssign => {
                        self.stamina =
                            ceil_int((self.stamina as f64) + val).min(self.max_stamina);
                    }
                    _ => {}
                }
            }

            ActionIR::PayCost { rhs } => {
                let val = self.eval_expr(rhs, None, trig_ckey, trig_ouid);
                let mut eff_float = val;
                if self.buffs[BuffKey::HalfCostTurns.idx()] > 0 {
                    eff_float *= 0.5;
                }
                if self.buffs[BuffKey::DoubleCostTurns.idx()] > 0 {
                    eff_float *= 2.0;
                }
                let mut eff_amt = ceil_int(eff_float);
                eff_amt -= self.buffs[BuffKey::CostReduction.idx()];
                eff_amt += self.buffs[BuffKey::CostIncrease.idx()];
                eff_amt = eff_amt.max(0);
                if eff_amt > 0 {
                    let shield_used = self.genki.min(eff_amt);
                    if shield_used > 0 {
                        self.genki -= shield_used;
                        self.consumed_genki += shield_used;
                    }
                    let hp_used = eff_amt - shield_used;
                    if hp_used > 0 {
                        self.consume_stamina(hp_used);
                    }
                }
            }

            ActionIR::AddCardUses { rhs } => {
                let val = self.eval_expr(rhs, None, trig_ckey, trig_ouid);
                self.card_uses_remaining += val as i32;
            }

            ActionIR::AddTurnsRemaining { rhs } => {
                let val = self.eval_expr(rhs, None, trig_ckey, trig_ouid) as i32;
                self.turns_remaining += val;
                self.extra_turns_granted += val;
                self.extend_turn_schedule_for_extra_turns();
            }

            ActionIR::AddDoubleCardEffect { rhs } => {
                let val = self.eval_expr(rhs, None, trig_ckey, trig_ouid) as i32;
                self.double_card_effect_cards += val;
            }

            ActionIR::AssignMultiplier {
                which,
                assign_op,
                rhs,
            } => {
                let val = self.eval_expr(rhs, None, trig_ckey, trig_ouid);
                let target = match which {
                    MultKind::Concentration => &mut self.concentration_multiplier,
                    MultKind::GoodConditionTurns => &mut self.good_condition_multiplier,
                    MultKind::Motivation => &mut self.motivation_multiplier,
                };
                match assign_op {
                    AssignOp::Assign => *target = val.max(0.0),
                    AssignOp::AddAssign => *target = (*target + val).max(0.0),
                    AssignOp::MulAssign => *target = (*target * val).max(0.0),
                    AssignOp::SubAssign => *target = (*target - val).max(0.0),
                    AssignOp::DivAssign => {
                        if val > 0.0 {
                            *target = (*target / val).max(0.0);
                        }
                    }
                }
            }

            ActionIR::AssignEffectCounter {
                is_turn,
                assign_op,
                rhs,
            } => {
                if let Some((_, ckey)) = trig_ctx {
                    let val = self.eval_expr(rhs, None, trig_ckey, trig_ouid) as i64;
                    let map = if *is_turn {
                        &mut self.card_turn_counters
                    } else {
                        &mut self.card_effect_counters
                    };
                    let cur = map.get(&ckey).copied().unwrap_or(0);
                    let next_v = match assign_op {
                        AssignOp::Assign => val,
                        AssignOp::AddAssign => cur + val,
                        AssignOp::SubAssign => cur - val,
                        AssignOp::MulAssign => cur * val,
                        AssignOp::DivAssign => {
                            if val != 0 {
                                cur / val
                            } else {
                                cur
                            }
                        }
                    };
                    map.insert(ckey, next_v);
                }
            }

            ActionIR::AssignBuff {
                key,
                assign_op,
                rhs,
            } => {
                let mut val = self.eval_expr(rhs, None, trig_ckey, trig_ouid);
                if key.is_debuff()
                    && matches!(assign_op, AssignOp::AddAssign | AssignOp::Assign)
                    && val > 0.0
                {
                    if self.buffs[BuffKey::NullifyDebuff.idx()] > 0 {
                        self.buffs[BuffKey::NullifyDebuff.idx()] -= 1;
                        return;
                    }
                }
                if *assign_op == AssignOp::AddAssign {
                    if let Some(ouid) = owner_card_uid {
                        if let Some(ref gr) = self.instances[(ouid - 1) as usize].growth {
                            val += gr.get_buff_growth(*key);
                        }
                    }
                }
                match key {
                    BuffKey::GoodImpressionTurns => {
                        let is_direct = self.is_direct_change_context();
                        let cur = self.buffs[BuffKey::GoodImpressionTurns.idx()];
                        match assign_op {
                            AssignOp::AddAssign => {
                                if is_direct {
                                    self.add_good_impression_direct(val);
                                } else {
                                    self.add_good_impression_indirect(val);
                                }
                            }
                            AssignOp::MulAssign => {
                                let new_v = ceil_int((cur as f64) * val);
                                self.set_buff_value(BuffKey::GoodImpressionTurns, new_v);
                                if new_v > cur {
                                    self.fire_stat_increased(
                                        Phase::GoodImpressionTurnsIncreased,
                                        new_v - cur,
                                        is_direct,
                                    );
                                }
                            }
                            AssignOp::SubAssign => {
                                self.set_buff_value(
                                    BuffKey::GoodImpressionTurns,
                                    ceil_int((cur as f64) - val),
                                );
                            }
                            AssignOp::Assign => {
                                let new_v = ceil_int(val);
                                self.set_buff_value(BuffKey::GoodImpressionTurns, new_v);
                                if new_v > cur {
                                    self.fire_stat_increased(
                                        Phase::GoodImpressionTurnsIncreased,
                                        new_v - cur,
                                        is_direct,
                                    );
                                }
                            }
                            AssignOp::DivAssign => {
                                if val > 0.0 {
                                    self.set_buff_value(
                                        BuffKey::GoodImpressionTurns,
                                        ceil_int((cur as f64) / val),
                                    );
                                }
                            }
                        }
                    }

                    BuffKey::GoodConditionTurns => {
                        let cur = self.buffs[BuffKey::GoodConditionTurns.idx()];
                        let is_direct = self.is_direct_change_context();
                        match assign_op {
                            AssignOp::AddAssign => {
                                if val > 0.0 {
                                    let base_v =
                                        (val + self.metamorphosis_addition(val) as f64).max(0.0);
                                    let gain_mult = 1.0 + self.total_gc_gain_buff().max(0.0);
                                    let raw_g = base_v + self.total_gc_addition_buff() as f64;
                                    let gained = if raw_g > 0.0 {
                                        ceil_int(raw_g * gain_mult)
                                    } else {
                                        0
                                    };
                                    let new_v = cur + gained;
                                    self.set_buff_value(BuffKey::GoodConditionTurns, new_v);
                                    if new_v > cur {
                                        self.fire_stat_increased(
                                            Phase::GoodConditionTurnsIncreased,
                                            new_v - cur,
                                            is_direct,
                                        );
                                    }
                                }
                            }
                            AssignOp::SubAssign => {
                                self.set_buff_value(
                                    BuffKey::GoodConditionTurns,
                                    ceil_int((cur as f64) - val),
                                );
                            }
                            AssignOp::DivAssign => {
                                if val > 0.0 {
                                    self.set_buff_value(
                                        BuffKey::GoodConditionTurns,
                                        ceil_int((cur as f64) / val),
                                    );
                                }
                            }
                            AssignOp::Assign => {
                                let new_v = ceil_int(val);
                                self.set_buff_value(BuffKey::GoodConditionTurns, new_v);
                                if new_v > cur {
                                    self.fire_stat_increased(
                                        Phase::GoodConditionTurnsIncreased,
                                        new_v - cur,
                                        is_direct,
                                    );
                                }
                            }
                            AssignOp::MulAssign => {
                                let new_v = ceil_int((cur as f64) * val);
                                self.set_buff_value(BuffKey::GoodConditionTurns, new_v);
                                if val > 1.0 && new_v > cur {
                                    self.fire_stat_increased(
                                        Phase::GoodConditionTurnsIncreased,
                                        new_v - cur,
                                        is_direct,
                                    );
                                }
                            }
                        }
                    }

                    BuffKey::Concentration => {
                        let cur = self.buffs[BuffKey::Concentration.idx()];
                        let is_direct = self.is_direct_change_context();
                        match assign_op {
                            AssignOp::AddAssign => {
                                if val > 0.0 {
                                    let gained = self.compute_concentration_gain(val);
                                    let new_v = cur + gained;
                                    self.set_buff_value(BuffKey::Concentration, new_v);
                                    if new_v > cur {
                                        self.fire_stat_increased(
                                            Phase::ConcentrationIncreased,
                                            new_v - cur,
                                            is_direct,
                                        );
                                    }
                                }
                            }
                            AssignOp::SubAssign => {
                                self.set_buff_value(
                                    BuffKey::Concentration,
                                    ceil_int((cur as f64) - val),
                                );
                            }
                            AssignOp::DivAssign => {
                                if val > 0.0 {
                                    self.set_buff_value(
                                        BuffKey::Concentration,
                                        ceil_int((cur as f64) / val),
                                    );
                                }
                            }
                            AssignOp::Assign => {
                                let new_v = ceil_int(val);
                                self.set_buff_value(BuffKey::Concentration, new_v);
                                if new_v > cur {
                                    self.fire_stat_increased(
                                        Phase::ConcentrationIncreased,
                                        new_v - cur,
                                        is_direct,
                                    );
                                }
                            }
                            AssignOp::MulAssign => {
                                let new_v = ceil_int((cur as f64) * val);
                                self.set_buff_value(BuffKey::Concentration, new_v);
                                if val > 1.0 && new_v > cur {
                                    self.fire_stat_increased(
                                        Phase::ConcentrationIncreased,
                                        new_v - cur,
                                        is_direct,
                                    );
                                }
                            }
                        }
                    }

                    BuffKey::PerfectConditionTurns => {
                        let cur = self.buffs[BuffKey::PerfectConditionTurns.idx()];
                        match assign_op {
                            AssignOp::AddAssign => {
                                if val > 0.0 {
                                    let base_v =
                                        (val + self.metamorphosis_addition(val) as f64).max(0.0);
                                    let gained = ceil_int(base_v);
                                    if gained > 0 {
                                        self.set_buff_value(
                                            BuffKey::PerfectConditionTurns,
                                            cur + gained,
                                        );
                                    }
                                }
                            }
                            AssignOp::SubAssign => {
                                self.set_buff_value(
                                    BuffKey::PerfectConditionTurns,
                                    ceil_int((cur as f64) - val),
                                );
                            }
                            AssignOp::DivAssign => {
                                if val > 0.0 {
                                    self.set_buff_value(
                                        BuffKey::PerfectConditionTurns,
                                        ceil_int((cur as f64) / val),
                                    );
                                }
                            }
                            AssignOp::Assign => {
                                self.set_buff_value(BuffKey::PerfectConditionTurns, ceil_int(val));
                            }
                            AssignOp::MulAssign => {
                                self.set_buff_value(
                                    BuffKey::PerfectConditionTurns,
                                    ceil_int((cur as f64) * val),
                                );
                            }
                        }
                    }

                    BuffKey::Motivation => {
                        let cur = self.buffs[BuffKey::Motivation.idx()];
                        let is_direct = self.is_direct_change_context();
                        match assign_op {
                            AssignOp::AddAssign => {
                                if val > 0.0 {
                                    let add_b = self.total_mot_addition_buff() as f64;
                                    let gain_mult = 1.0 + self.total_mot_gain_buff().max(0.0);
                                    let gained = ceil_int((val + add_b) * gain_mult);
                                    let new_v = cur + gained;
                                    self.set_buff_value(BuffKey::Motivation, new_v);
                                    if new_v > cur {
                                        self.fire_stat_increased(
                                            Phase::MotivationIncreased,
                                            new_v - cur,
                                            is_direct,
                                        );
                                    }
                                }
                            }
                            AssignOp::SubAssign => {
                                self.set_buff_value(
                                    BuffKey::Motivation,
                                    ceil_int((cur as f64) - val),
                                );
                            }
                            AssignOp::DivAssign => {
                                if val > 0.0 {
                                    self.set_buff_value(
                                        BuffKey::Motivation,
                                        ceil_int((cur as f64) / val),
                                    );
                                }
                            }
                            AssignOp::Assign => {
                                let new_v = ceil_int(val);
                                self.set_buff_value(BuffKey::Motivation, new_v);
                                if new_v > cur {
                                    self.fire_stat_increased(
                                        Phase::MotivationIncreased,
                                        new_v - cur,
                                        is_direct,
                                    );
                                }
                            }
                            AssignOp::MulAssign => {
                                let new_v = ceil_int((cur as f64) * val);
                                self.set_buff_value(BuffKey::Motivation, new_v);
                                if val > 1.0 && new_v > cur {
                                    self.fire_stat_increased(
                                        Phase::MotivationIncreased,
                                        new_v - cur,
                                        is_direct,
                                    );
                                }
                            }
                        }
                    }

                    other => {
                        let cur = self.buffs[other.idx()];
                        let new_v = match assign_op {
                            AssignOp::AddAssign => ceil_int((cur as f64) + val),
                            AssignOp::SubAssign => ceil_int((cur as f64) - val),
                            AssignOp::DivAssign => {
                                if val > 0.0 {
                                    ceil_int((cur as f64) / val)
                                } else {
                                    cur
                                }
                            }
                            AssignOp::Assign => ceil_int(val),
                            AssignOp::MulAssign => ceil_int((cur as f64) * val),
                        };
                        self.set_buff_value(*other, new_v);
                    }
                }
            }

            ActionIR::SetTimedBuff {
                kind,
                val,
                ttl,
                nullifiable,
            } => {
                if *kind == TimedBuffKind::ScoreDebuff
                    && self.buffs[BuffKey::NullifyDebuff.idx()] > 0
                {
                    self.buffs[BuffKey::NullifyDebuff.idx()] -= 1;
                    return;
                }
                let b_val = self.eval_expr(val, None, trig_ckey, trig_ouid);
                let ttl_opt = ttl
                    .as_ref()
                    .map(|e| self.eval_expr(e, None, trig_ckey, trig_ouid) as i32);
                let is_fresh = !self.in_unfresh_phase;

                match kind {
                    TimedBuffKind::GiEffect => match ttl_opt {
                        None => self.perm_gi_effect_buff += b_val,
                        Some(t) => Self::merge_timed_f64(
                            &mut self.timed_gi_effect_buffs,
                            b_val,
                            t,
                            is_fresh,
                        ),
                    },
                    TimedBuffKind::GiGain => {
                        Self::merge_timed_f64(
                            &mut self.timed_gi_gain_buffs,
                            b_val,
                            ttl_opt.unwrap_or(999),
                            is_fresh,
                        );
                    }
                    TimedBuffKind::GiTimes => {
                        Self::merge_timed_i64(
                            &mut self.timed_extra_gi_eot,
                            ceil_int(b_val),
                            ttl_opt.unwrap_or(999),
                            is_fresh,
                        );
                    }
                    TimedBuffKind::ScoreBuff => match ttl_opt {
                        None => self.perm_score_buff += b_val,
                        Some(t) => {
                            Self::merge_timed_f64(&mut self.timed_score_buffs, b_val, t, is_fresh)
                        }
                    },
                    TimedBuffKind::ConcEffect => match ttl_opt {
                        None => self.perm_conc_effect_buff += b_val,
                        Some(t) => Self::merge_timed_f64(
                            &mut self.timed_conc_effect_buffs,
                            b_val,
                            t,
                            is_fresh,
                        ),
                    },
                    TimedBuffKind::ConcGain => match ttl_opt {
                        None => self.perm_conc_gain_buff += b_val,
                        Some(t) => Self::merge_timed_f64(
                            &mut self.timed_conc_gain_buffs,
                            b_val,
                            t,
                            is_fresh,
                        ),
                    },
                    TimedBuffKind::ConcAdd => {
                        Self::merge_timed_i64(
                            &mut self.timed_conc_addition_buffs,
                            ceil_int(b_val),
                            ttl_opt.unwrap_or(999),
                            is_fresh,
                        );
                    }
                    TimedBuffKind::GcGain => match ttl_opt {
                        None => self.perm_gc_gain_buff += b_val,
                        Some(t) => Self::merge_timed_f64(
                            &mut self.timed_gc_gain_buffs,
                            b_val,
                            t,
                            is_fresh,
                        ),
                    },
                    TimedBuffKind::GcAdd => {
                        Self::merge_timed_i64(
                            &mut self.timed_gc_addition_buffs,
                            ceil_int(b_val),
                            ttl_opt.unwrap_or(999),
                            is_fresh,
                        );
                    }
                    TimedBuffKind::MotAdd => {
                        Self::merge_timed_i64(
                            &mut self.timed_mot_addition_buffs,
                            ceil_int(b_val),
                            ttl_opt.unwrap_or(999),
                            is_fresh,
                        );
                    }
                    TimedBuffKind::MotGain => {
                        Self::merge_timed_f64(
                            &mut self.timed_mot_gain_buffs,
                            b_val,
                            ttl_opt.unwrap_or(999),
                            is_fresh,
                        );
                    }
                    TimedBuffKind::ScoreDebuff => {
                        let ttl_v = ttl_opt.unwrap_or(999);
                        if *nullifiable {
                            self.timed_score_debuffs.push((b_val, ttl_v, is_fresh));
                        } else {
                            Self::merge_timed_f64(
                                &mut self.timed_score_debuffs,
                                b_val,
                                ttl_v,
                                is_fresh,
                            );
                        }
                    }
                }
            }

            ActionIR::DrawCard { count } => {
                let n = (self.eval_expr(count, None, trig_ckey, trig_ouid) as i64).max(0) as usize;
                self.draw_cards(n);
            }

            ActionIR::ExchangeHand => {
                let n_old = self.hand.len();
                self.discard_pile.extend(self.hand.drain(..));
                self.draw_cards(n_old);
            }

            ActionIR::UpgradeHand { random_limit } => {
                let limit_opt = random_limit.as_ref().map(|e| {
                    (self.eval_expr(e, None, trig_ckey, trig_ouid) as i64).max(0) as usize
                });
                self.upgrade_hand_cards(limit_opt);
            }

            ActionIR::AddCard { dest, def_id } => match dest {
                AddCardDest::Deck => {
                    let uid = self.new_instance(*def_id);
                    self.register_passive_effects_for_card(uid);
                    let pos = self.rng.gen_range_inclusive_usize(0, self.draw_pile.len());
                    self.draw_pile.insert(pos, uid);
                    if pos < self.pinned_top_deck_count {
                        self.pinned_top_deck_count =
                            (self.pinned_top_deck_count + 1).min(self.draw_pile.len());
                    }
                }
                AddCardDest::TopOfDeck => {
                    let uid = self.new_instance(*def_id);
                    self.register_passive_effects_for_card(uid);
                    self.draw_pile.insert(0, uid);
                    self.pinned_top_deck_count =
                        (self.pinned_top_deck_count + 1).min(self.draw_pile.len());
                }
                AddCardDest::Hand => {
                    if self.hand.len() < MAX_HAND_SIZE {
                        let uid = self.new_instance(*def_id);
                        self.register_passive_effects_for_card(uid);
                        self.hand.push(uid);
                    }
                }
            },

            ActionIR::AddRandomBasicToDeck { count } => {
                let n_pad =
                    (self.eval_expr(count, None, trig_ckey, trig_ouid) as i64).max(0) as usize;
                if n_pad > 0 && !self.ir.battle.basic_padding_def_ids.is_empty() {
                    let mut init_prefix = 0usize;
                    if matches!(self.phase, Some(Phase::StartOfStage | Phase::AfterStartOfStage))
                        && self.turns_elapsed == 0
                    {
                        while init_prefix < self.draw_pile.len()
                            && self.card_def_by_uid(self.draw_pile[init_prefix]).force_initial_hand
                        {
                            init_prefix += 1;
                        }
                    }
                    let basic_len = self.ir.battle.basic_padding_def_ids.len();
                    for _ in 0..n_pad {
                        let pick = self.rng.gen_range_usize(basic_len);
                        let bdef = self.ir.battle.basic_padding_def_ids[pick];
                        let buid = self.new_instance(bdef);
                        self.register_passive_effects_for_card(buid);
                        let pos = self
                            .rng
                            .gen_range_inclusive_usize(init_prefix, self.draw_pile.len());
                        self.draw_pile.insert(pos, buid);
                        if pos < self.pinned_top_deck_count {
                            self.pinned_top_deck_count =
                                (self.pinned_top_deck_count + 1).min(self.draw_pile.len());
                        }
                    }
                }
            }

            ActionIR::AddRandomUpgradedToHand { ssr_only } => {
                if self.hand.len() >= MAX_HAND_SIZE {
                    return;
                }
                let pool = if *ssr_only {
                    &self.ir.battle.random_upgraded_ssr_pool
                } else {
                    &self.ir.battle.random_upgraded_card_pool
                };
                if pool.is_empty() {
                    return;
                }
                let def_id = if let Some(forced) = self.forced_random_card_def_ids.pop_front() {
                    if forced < self.ir.battle.card_defs.len() {
                        forced
                    } else {
                        pool[self.rng.gen_range_usize(pool.len())]
                    }
                } else {
                    pool[self.rng.gen_range_usize(pool.len())]
                };
                let uid = self.new_instance(def_id);
                self.register_passive_effects_for_card(uid);
                self.hand.push(uid);
            }

            ActionIR::MoveCards {
                mode,
                target,
                count,
            } => {
                let n_move =
                    (self.eval_expr(count, None, trig_ckey, trig_ouid) as i64).max(0) as usize;
                let matching: HashSet<i64> = self
                    .eval_target(target, None, trig_ouid)
                    .into_iter()
                    .collect();
                match mode {
                    MoveCardsMode::RandomToTopOfDeck => {
                        let mut cands: Vec<(Zone, i64)> = Vec::new();
                        for (z, list) in [
                            (Zone::Deck, &self.draw_pile),
                            (Zone::Discarded, &self.discard_pile),
                            (Zone::Removed, &self.exhaust_pile),
                            (Zone::Hand, &self.hand),
                        ] {
                            for &u in list {
                                if matching.contains(&u) {
                                    cands.push((z, u));
                                }
                            }
                        }
                        for _ in 0..n_move {
                            if cands.is_empty() {
                                break;
                            }
                            let pick = self.rng.gen_range_usize(cands.len());
                            let (z, uid) = cands.remove(pick);
                            self.remove_from_zone(z, uid);
                            self.draw_pile.insert(0, uid);
                            self.pinned_top_deck_count =
                                (self.pinned_top_deck_count + 1).min(self.draw_pile.len());
                            self.moved_card = Some(uid);
                        }
                    }
                    MoveCardsMode::SelectedToTopOfDeck => {
                        let mut cands: Vec<(Zone, i64)> = Vec::new();
                        for (z, list) in [
                            (Zone::Deck, &self.draw_pile),
                            (Zone::Discarded, &self.discard_pile),
                        ] {
                            for &u in list {
                                if matching.contains(&u) {
                                    cands.push((z, u));
                                }
                            }
                        }
                        cands.sort_by(|a, b| {
                            let ca = self.card_def_by_uid(a.1);
                            let cb = self.card_def_by_uid(b.1);
                            let ka = (
                                if ca.card_type == CardType::Trouble { 0 } else { 1 },
                                if ca.is_signature { 1 } else { 0 },
                                ca.rarity.rank_top_deck(),
                                if ca.tags.has_card_uses_dsl { 1 } else { 0 },
                                if ca.upgraded { 1 } else { 0 },
                                ca.card_id,
                            );
                            let kb = (
                                if cb.card_type == CardType::Trouble { 0 } else { 1 },
                                if cb.is_signature { 1 } else { 0 },
                                cb.rarity.rank_top_deck(),
                                if cb.tags.has_card_uses_dsl { 1 } else { 0 },
                                if cb.upgraded { 1 } else { 0 },
                                cb.card_id,
                            );
                            kb.cmp(&ka)
                        });
                        for ins_idx in 0..n_move {
                            if cands.is_empty() {
                                break;
                            }
                            let (z, uid) = cands.remove(0);
                            self.remove_from_zone(z, uid);
                            let pos = ins_idx.min(self.draw_pile.len());
                            self.draw_pile.insert(pos, uid);
                            self.pinned_top_deck_count =
                                (self.pinned_top_deck_count + 1).min(self.draw_pile.len());
                            self.moved_card = Some(uid);
                        }
                    }
                    MoveCardsMode::RandomToHand => {
                        let mut cands: Vec<(Zone, i64)> = Vec::new();
                        for (z, list) in [
                            (Zone::Deck, &self.draw_pile),
                            (Zone::Discarded, &self.discard_pile),
                            (Zone::Removed, &self.exhaust_pile),
                            (Zone::Hand, &self.hand),
                        ] {
                            for &u in list {
                                if matching.contains(&u) {
                                    cands.push((z, u));
                                }
                            }
                        }
                        for _ in 0..n_move {
                            if cands.is_empty() || self.hand.len() >= MAX_HAND_SIZE {
                                break;
                            }
                            let pick = self.rng.gen_range_usize(cands.len());
                            let (z, uid) = cands.remove(pick);
                            self.remove_from_zone(z, uid);
                            self.hand.push(uid);
                            self.moved_card = Some(uid);
                            self.fire_phase(Phase::CardMovedToHand, None, None, Some(true));
                        }
                    }
                    MoveCardsMode::SelectedToHand => {
                        let mut cands: Vec<(Zone, i64)> = Vec::new();
                        for (z, list) in [
                            (Zone::Deck, &self.draw_pile),
                            (Zone::Discarded, &self.discard_pile),
                        ] {
                            for &u in list {
                                if matching.contains(&u) {
                                    cands.push((z, u));
                                }
                            }
                        }
                        let mut has_fin_in_hand = self
                            .hand
                            .iter()
                            .any(|&u| self.card_def_by_uid(u).tags.is_late_scaling_finisher);
                        let has_zfin_in_hand = self
                            .hand
                            .iter()
                            .any(|&u| self.card_def_by_uid(u).tags.is_resource_zeroing_finisher);
                        let mut has_162_in_hand = self
                            .hand
                            .iter()
                            .any(|&u| self.card_def_by_uid(u).tags.is_double_effect_enabler);
                        let fin_unexhausted = self.has_unexhausted_card_family(813);
                        let turns_rem = self.effective_turns_remaining();
                        let in_fin_window =
                            turns_rem <= 2 || self.double_card_effect_cards > 0;
                        let dbl_cards = self.double_card_effect_cards;

                        for _ in 0..n_move {
                            if cands.is_empty() || self.hand.len() >= MAX_HAND_SIZE {
                                break;
                            }
                            let tutor_key = |uid: i64| -> (i32, i32, i32, i32, i32, i32, i32) {
                                let c = self.card_def_by_uid(uid);
                                if c.card_type == CardType::Trouble {
                                    return (-1, 0, 0, 0, 0, 0, 0);
                                }
                                let mut tier = 2;
                                if c.tags.is_resource_zeroing_finisher {
                                    tier = if turns_rem <= 1 && !has_zfin_in_hand {
                                        6
                                    } else {
                                        0
                                    };
                                } else if in_fin_window {
                                    if c.tags.is_late_scaling_finisher && !has_fin_in_hand {
                                        tier = 6;
                                    } else if c.tags.is_double_effect_enabler
                                        && dbl_cards == 0
                                        && !has_162_in_hand
                                        && fin_unexhausted
                                    {
                                        tier = 5;
                                    } else if c.tags.is_timed_score_buff_card {
                                        tier = 4;
                                    } else if c.base_id == 811 {
                                        tier = 3;
                                    }
                                } else if c.tags.is_late_scaling_finisher {
                                    tier = 0;
                                } else if c.base_id == 811 {
                                    tier = 5;
                                } else if c.tags.has_card_uses_dsl {
                                    tier = 4;
                                } else if c.tags.is_timed_score_buff_card {
                                    tier = 3;
                                }
                                (
                                    1,
                                    tier,
                                    if c.is_signature { 1 } else { 0 },
                                    c.rarity.rank_standard(),
                                    if c.tags.has_score_action_dsl || c.tags.has_card_uses_dsl {
                                        1
                                    } else {
                                        0
                                    },
                                    if c.upgraded { 1 } else { 0 },
                                    c.card_id,
                                )
                            };
                            cands.sort_by(|a, b| tutor_key(b.1).cmp(&tutor_key(a.1)));
                            let (z, uid) = cands.remove(0);
                            self.remove_from_zone(z, uid);
                            self.hand.push(uid);
                            self.moved_card = Some(uid);
                            let bid = self.card_def_by_uid(uid).base_id;
                            if bid == 813 {
                                has_fin_in_hand = true;
                            } else if bid == 162 {
                                has_162_in_hand = true;
                            }
                            self.fire_phase(Phase::CardMovedToHand, None, None, Some(true));
                        }
                    }
                }
            }

            ActionIR::RemoveRandom { target, count } => {
                let n_rem =
                    (self.eval_expr(count, None, trig_ckey, trig_ouid) as i64).max(0) as usize;
                let matching: HashSet<i64> = self
                    .eval_target(target, None, trig_ouid)
                    .into_iter()
                    .collect();
                let mut cands: Vec<(Zone, i64)> = Vec::new();
                for (z, list) in [
                    (Zone::Hand, &self.hand),
                    (Zone::Deck, &self.draw_pile),
                    (Zone::Discarded, &self.discard_pile),
                ] {
                    for &u in list {
                        if matching.contains(&u) {
                            cands.push((z, u));
                        }
                    }
                }
                for _ in 0..n_rem {
                    if cands.is_empty() {
                        break;
                    }
                    let pick = self.rng.gen_range_usize(cands.len());
                    let (z, uid) = cands.remove(pick);
                    self.remove_from_zone(z, uid);
                    self.exhaust_pile.push(uid);
                }
            }

            ActionIR::RemoveDebuffs { count } => {
                let n_clr =
                    (self.eval_expr(count, None, trig_ckey, trig_ouid) as i64).max(0) as usize;
                let mut cleared = 0usize;
                for dk in BuffKey::DEBUFF_KEYS_ORDER {
                    if cleared >= n_clr {
                        break;
                    }
                    if self.buffs[dk.idx()] > 0 {
                        self.buffs[dk.idx()] = 0;
                        cleared += 1;
                    }
                }
            }

            ActionIR::UseCardFree {
                mode,
                target,
                count,
            } => match mode {
                UseFreeMode::Random => {
                    let mut matching = self.eval_target(target, None, trig_ouid);
                    if !matching.is_empty() {
                        matching.sort_unstable();
                        matching.dedup();
                        let pick = self.rng.gen_range_usize(matching.len());
                        let chosen_uid = matching[pick];
                        for z in [Zone::Deck, Zone::Hand, Zone::Discarded, Zone::Removed] {
                            if self.remove_from_zone(z, chosen_uid) {
                                self.free_card_uses += 1;
                                self.use_card(chosen_uid, true);
                                self.free_card_uses -= 1;
                                break;
                            }
                        }
                    }
                }
                UseFreeMode::Selected => {
                    let n_sel =
                        (self.eval_expr(count, None, trig_ckey, trig_ouid) as i64).max(0) as usize;
                    let mut matching: HashSet<i64> = self
                        .eval_target(target, None, trig_ouid)
                        .into_iter()
                        .collect();
                    for _ in 0..n_sel {
                        let mut cands: Vec<(Zone, i64)> = Vec::new();
                        for (z, list) in [
                            (Zone::Hand, &self.hand),
                            (Zone::Deck, &self.draw_pile),
                            (Zone::Discarded, &self.discard_pile),
                            (Zone::Removed, &self.exhaust_pile),
                        ] {
                            for &u in list {
                                if matching.contains(&u) {
                                    cands.push((z, u));
                                }
                            }
                        }
                        if cands.is_empty() {
                            break;
                        }
                        cands.sort_by(|a, b| {
                            let ca = self.card_def_by_uid(a.1);
                            let cb = self.card_def_by_uid(b.1);
                            let ka = (
                                if ca.card_type == CardType::Trouble { 0 } else { 1 },
                                if ca.is_signature { 1 } else { 0 },
                                ca.rarity.rank_standard(),
                                if ca.upgraded { 1 } else { 0 },
                                ca.card_id,
                            );
                            let kb = (
                                if cb.card_type == CardType::Trouble { 0 } else { 1 },
                                if cb.is_signature { 1 } else { 0 },
                                cb.rarity.rank_standard(),
                                if cb.upgraded { 1 } else { 0 },
                                cb.card_id,
                            );
                            kb.cmp(&ka)
                        });
                        let (z, chosen_uid) = cands[0];
                        matching.remove(&chosen_uid);
                        self.remove_from_zone(z, chosen_uid);
                        self.free_card_uses += 1;
                        self.use_card(chosen_uid, true);
                        self.free_card_uses -= 1;
                    }
                }
            },

            ActionIR::SetMetamorphosis => {
                self.metamorphosis = Metamorphosis::Preparation;
            }

            ActionIR::ApplyGrowth { .. } => {}
        }
    }

    fn upgrade_hand_cards(&mut self, random_limit: Option<usize>) {
        let mut elig: Vec<i64> = self
            .hand
            .iter()
            .copied()
            .filter(|&uid| {
                let cfg = self.card_def_by_uid(uid);
                !cfg.upgraded && cfg.upgraded_def_id.is_some()
            })
            .collect();
        if let Some(lim) = random_limit {
            self.rng.shuffle(&mut elig);
            elig.truncate(lim);
        }
        for uid in elig {
            let up_def = self.card_def_by_uid(uid).upgraded_def_id;
            if let Some(new_def) = up_def {
                self.instances[(uid - 1) as usize].def_id = new_def;
                let ncfg = &self.ir.battle.card_defs[new_def];
                if ncfg.tags.is_motivation_gainer || ncfg.tags.has_motivation_cost {
                    self.has_any_motivation_card = true;
                }
            }
        }
    }

    fn eval_target(
        &self,
        node: &TargetIR,
        snap: Option<&ConditionSnapshot>,
        owner_uid: Option<i64>,
    ) -> Vec<i64> {
        let all_uids_owned;
        let all_uids: &[i64] = if let Some(s) = snap {
            &s.all_active_uids
        } else {
            all_uids_owned = self.all_active_uids();
            &all_uids_owned
        };

        match node {
            TargetIR::All => all_uids.to_vec(),
            TargetIR::This => match owner_uid {
                Some(u) if all_uids.contains(&u) => vec![u],
                _ => Vec::new(),
            },
            TargetIR::Zone { zone } => {
                if let Some(s) = snap {
                    match zone {
                        Zone::Hand => s.hand_uids.clone(),
                        Zone::Deck => s.deck_uids.clone(),
                        Zone::Discarded => s.discard_uids.clone(),
                        Zone::Removed => s.exhaust_uids.clone(),
                        Zone::Held => Vec::new(),
                    }
                } else {
                    match zone {
                        Zone::Hand => self.hand.clone(),
                        Zone::Deck => self.draw_pile.clone(),
                        Zone::Discarded => self.discard_pile.clone(),
                        Zone::Removed => self.exhaust_pile.clone(),
                        Zone::Held => Vec::new(),
                    }
                }
            }
            TargetIR::CardType { card_type } => all_uids
                .iter()
                .copied()
                .filter(|&u| self.card_def_by_uid(u).card_type == *card_type)
                .collect(),
            TargetIR::Rarity { rarity } => all_uids
                .iter()
                .copied()
                .filter(|&u| self.card_def_by_uid(u).rarity == *rarity)
                .collect(),
            TargetIR::Basic => all_uids
                .iter()
                .copied()
                .filter(|&u| self.card_def_by_uid(u).is_basic)
                .collect(),
            TargetIR::PIdol => all_uids
                .iter()
                .copied()
                .filter(|&u| {
                    let c = self.card_def_by_uid(u);
                    c.source_type == SourceType::PIdol || (c.is_signature && c.rarity != Rarity::L)
                })
                .collect(),
            TargetIR::BaseId { id } => all_uids
                .iter()
                .copied()
                .filter(|&u| self.card_def_by_uid(u).base_id == *id)
                .collect(),
            TargetIR::CardId { id } => all_uids
                .iter()
                .copied()
                .filter(|&u| self.card_def_by_uid(u).card_id == *id)
                .collect(),
            TargetIR::And { left, right } => {
                let l = self.eval_target(left, snap, owner_uid);
                if l.is_empty() {
                    return l;
                }
                let r = self.eval_target(right, snap, owner_uid);
                l.into_iter().filter(|u| r.contains(u)).collect()
            }
            TargetIR::Or { left, right } => {
                let mut l = self.eval_target(left, snap, owner_uid);
                let r = self.eval_target(right, snap, owner_uid);
                for u in r {
                    if !l.contains(&u) {
                        l.push(u);
                    }
                }
                l
            }
            TargetIR::Not { operand } => {
                let op = self.eval_target(operand, snap, owner_uid);
                all_uids
                    .iter()
                    .copied()
                    .filter(|u| !op.contains(u))
                    .collect()
            }
        }
    }

    fn resolve_str_operand<'a>(
        &'a self,
        op: &'a StrOperandIR,
        snap: Option<&'a ConditionSnapshot>,
    ) -> &'a str {
        match op {
            StrOperandIR::Lit { value } => value.as_str(),
            StrOperandIR::Var { var } => {
                if let Some(s) = snap {
                    match var {
                        StrVar::CardRarity => s.card_rarity,
                        StrVar::CardType => s.card_type,
                        StrVar::LastUsedCardType => s.last_used_card_type,
                        StrVar::ParentPhase => s.parent_phase,
                        StrVar::CardSourceType => s.card_source_type,
                    }
                } else {
                    match var {
                        StrVar::CardRarity => self
                            .used_card
                            .map_or("", |u| self.card_def_by_uid(u).rarity.as_str()),
                        StrVar::CardType => self
                            .used_card
                            .map_or("", |u| self.card_def_by_uid(u).card_type.as_str()),
                        StrVar::LastUsedCardType => self
                            .last_used_card
                            .map_or("", |u| self.card_def_by_uid(u).card_type.as_str()),
                        StrVar::ParentPhase => self.parent_phase.map_or("", Phase::as_str),
                        StrVar::CardSourceType => self.used_card.map_or("", |u| {
                            let cfg = self.card_def_by_uid(u);
                            if cfg.source_type == SourceType::PIdol
                                || (cfg.is_signature && cfg.rarity != Rarity::L)
                            {
                                "pIdol"
                            } else {
                                cfg.source_type.as_str()
                            }
                        }),
                    }
                }
            }
        }
    }

    pub fn eval_expr(
        &self,
        expr: &ExprIR,
        snap: Option<&ConditionSnapshot>,
        trig_ckey: Option<i64>,
        owner_uid: Option<i64>,
    ) -> f64 {
        match expr {
            ExprIR::Num { value } => *value,
            ExprIR::Buff { key } => {
                let v = if let Some(s) = snap {
                    s.buffs[key.idx()]
                } else {
                    self.buffs[key.idx()]
                };
                v as f64
            }
            ExprIR::Var { name } => match name {
                StateVar::MaxStamina => self.max_stamina as f64,
                StateVar::IsVocalTurn => {
                    if self.current_turn_spec().0.eq_ignore_ascii_case("vo")
                        || self
                            .current_turn_spec()
                            .0
                            .to_ascii_lowercase()
                            .starts_with("vo")
                    {
                        1.0
                    } else {
                        0.0
                    }
                }
                StateVar::IsDanceTurn => {
                    if self
                        .current_turn_spec()
                        .0
                        .to_ascii_lowercase()
                        .starts_with("da")
                    {
                        1.0
                    } else {
                        0.0
                    }
                }
                StateVar::IsVisualTurn => {
                    if self
                        .current_turn_spec()
                        .0
                        .to_ascii_lowercase()
                        .starts_with("vi")
                    {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => {
                    if let Some(s) = snap {
                        match name {
                            StateVar::Genki => s.genki as f64,
                            StateVar::Stamina => s.stamina as f64,
                            StateVar::Score => s.score as f64,
                            StateVar::ConsumedGenki => s.consumed_genki as f64,
                            StateVar::ConsumedStamina => s.consumed_stamina as f64,
                            StateVar::ConsumedGoodImpressionTurns => {
                                s.consumed_good_impression_turns as f64
                            }
                            StateVar::GoodConditionTurnsDelta => s.good_condition_turns_delta as f64,
                            StateVar::ConcentrationDelta => s.concentration_delta as f64,
                            StateVar::GoodImpressionTurnsDelta => {
                                s.good_impression_turns_delta as f64
                            }
                            StateVar::MotivationDelta => s.motivation_delta as f64,
                            StateVar::GenkiDelta => s.genki_delta as f64,
                            StateVar::StaminaDelta => s.stamina_delta as f64,
                            StateVar::TurnsElapsed => s.turns_elapsed as f64,
                            StateVar::TurnsRemaining => s.turns_remaining as f64,
                            StateVar::TurnCardsUsed => s.turn_cards_used as f64,
                            StateVar::CardsUsed => s.cards_used as f64,
                            StateVar::ActiveCardsUsed => s.active_cards_used as f64,
                            StateVar::UsedCardId => s.used_card_id as f64,
                            StateVar::UsedCardBaseId => s.used_card_base_id as f64,
                            StateVar::MovedCardId => s.moved_card_id as f64,
                            StateVar::MovedCardBaseId => s.moved_card_base_id as f64,
                            StateVar::IsDirectEffect => {
                                if s.is_direct_effect { 1.0 } else { 0.0 }
                            }
                            StateVar::EffectCounter => trig_ckey
                                .and_then(|k| s.card_effect_counters.get(&k).copied())
                                .unwrap_or(0)
                                as f64,
                            StateVar::EffectCounterTurn => trig_ckey
                                .and_then(|k| s.card_turn_counters.get(&k).copied())
                                .unwrap_or(0)
                                as f64,
                            StateVar::MaxStamina
                            | StateVar::IsVocalTurn
                            | StateVar::IsDanceTurn
                            | StateVar::IsVisualTurn => unreachable!(),
                        }
                    } else {
                        match name {
                            StateVar::Genki => self.genki as f64,
                            StateVar::Stamina => self.stamina as f64,
                            StateVar::Score => self.score as f64,
                            StateVar::ConsumedGenki => self.consumed_genki as f64,
                            StateVar::ConsumedStamina => self.consumed_stamina as f64,
                            StateVar::ConsumedGoodImpressionTurns => {
                                self.consumed_good_impression_turns as f64
                            }
                            StateVar::GoodConditionTurnsDelta => {
                                self.good_condition_turns_delta as f64
                            }
                            StateVar::ConcentrationDelta => self.concentration_delta as f64,
                            StateVar::GoodImpressionTurnsDelta => {
                                self.good_impression_turns_delta as f64
                            }
                            StateVar::MotivationDelta => self.motivation_delta as f64,
                            StateVar::GenkiDelta => self.genki_delta as f64,
                            StateVar::StaminaDelta => self.stamina_delta as f64,
                            StateVar::TurnsElapsed => self.turns_elapsed as f64,
                            StateVar::TurnsRemaining => self.turns_remaining as f64,
                            StateVar::TurnCardsUsed => self.turn_cards_used as f64,
                            StateVar::CardsUsed => self.cards_used as f64,
                            StateVar::ActiveCardsUsed => self.active_cards_used as f64,
                            StateVar::UsedCardId => self
                                .used_card
                                .map_or(0, |u| self.card_def_by_uid(u).card_id)
                                as f64,
                            StateVar::UsedCardBaseId => self
                                .used_card
                                .map_or(0, |u| self.card_def_by_uid(u).base_id)
                                as f64,
                            StateVar::MovedCardId => self
                                .moved_card
                                .map_or(0, |u| self.card_def_by_uid(u).card_id)
                                as f64,
                            StateVar::MovedCardBaseId => self
                                .moved_card
                                .map_or(0, |u| self.card_def_by_uid(u).base_id)
                                as f64,
                            StateVar::IsDirectEffect => {
                                if self.current_change_is_direct {
                                    1.0
                                } else {
                                    0.0
                                }
                            }
                            StateVar::EffectCounter => trig_ckey
                                .and_then(|k| self.card_effect_counters.get(&k).copied())
                                .unwrap_or(0)
                                as f64,
                            StateVar::EffectCounterTurn => trig_ckey
                                .and_then(|k| self.card_turn_counters.get(&k).copied())
                                .unwrap_or(0)
                                as f64,
                            StateVar::MaxStamina
                            | StateVar::IsVocalTurn
                            | StateVar::IsDanceTurn
                            | StateVar::IsVisualTurn => unreachable!(),
                        }
                    }
                }
            },
            ExprIR::CountCards { target } => {
                let mut uids = self.eval_target(target, snap, owner_uid);
                uids.sort_unstable();
                uids.dedup();
                uids.len() as f64
            }
            ExprIR::CardHasEffect { effect } => {
                let def_opt = if let Some(s) = snap {
                    s.used_card_def_id
                } else {
                    self.used_card
                        .map(|u| self.instances[(u - 1) as usize].def_id)
                };
                if let Some(did) = def_opt {
                    if self.ir.battle.card_defs[did]
                        .effect_names
                        .iter()
                        .any(|e| e == effect)
                    {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            }
            ExprIR::Floor { arg } => self.eval_expr(arg, snap, trig_ckey, owner_uid).floor(),
            ExprIR::Neg { arg } => -self.eval_expr(arg, snap, trig_ckey, owner_uid),
            ExprIR::Not { arg } => {
                if self.eval_cond(arg, snap, trig_ckey, owner_uid) {
                    0.0
                } else {
                    1.0
                }
            }
            ExprIR::Bin {
                bin_op,
                left,
                right,
            } => {
                if *bin_op == BinOp::And {
                    return if self.eval_cond(left, snap, trig_ckey, owner_uid)
                        && self.eval_cond(right, snap, trig_ckey, owner_uid)
                    {
                        1.0
                    } else {
                        0.0
                    };
                }
                if *bin_op == BinOp::Or {
                    return if self.eval_cond(left, snap, trig_ckey, owner_uid)
                        || self.eval_cond(right, snap, trig_ckey, owner_uid)
                    {
                        1.0
                    } else {
                        0.0
                    };
                }
                let lv = self.eval_expr(left, snap, trig_ckey, owner_uid);
                let rv = self.eval_expr(right, snap, trig_ckey, owner_uid);
                match bin_op {
                    BinOp::Add => lv + rv,
                    BinOp::Sub => lv - rv,
                    BinOp::Mul => lv * rv,
                    BinOp::Div => {
                        if rv != 0.0 {
                            lv / rv
                        } else {
                            0.0
                        }
                    }
                    BinOp::Mod => {
                        if rv != 0.0 {
                            // Match Python `%` (Euclidean/floor remainder sign matches divisor)
                            ((lv % rv) + rv) % rv
                        } else {
                            0.0
                        }
                    }
                    BinOp::And | BinOp::Or => unreachable!(),
                }
            }
            ExprIR::Cmp {
                cmp_op,
                left,
                right,
            } => {
                let lv = self.eval_expr(left, snap, trig_ckey, owner_uid);
                let rv = self.eval_expr(right, snap, trig_ckey, owner_uid);
                let ok = match cmp_op {
                    CmpOp::Ge => lv >= rv,
                    CmpOp::Le => lv <= rv,
                    CmpOp::Gt => lv > rv,
                    CmpOp::Lt => lv < rv,
                    CmpOp::Eq => (lv - rv).abs() < 1e-6,
                    CmpOp::Ne => (lv - rv).abs() >= 1e-6,
                };
                if ok { 1.0 } else { 0.0 }
            }
            ExprIR::StrCmp { ne, lhs, rhs } => {
                let ls = self.resolve_str_operand(lhs, snap);
                let rs = self.resolve_str_operand(rhs, snap);
                let ok = if *ne { ls != rs } else { ls == rs };
                if ok { 1.0 } else { 0.0 }
            }
        }
    }

    #[inline]
    pub fn eval_cond(
        &self,
        expr: &ExprIR,
        snap: Option<&ConditionSnapshot>,
        trig_ckey: Option<i64>,
        owner_uid: Option<i64>,
    ) -> bool {
        match expr {
            ExprIR::Not { arg } => !self.eval_cond(arg, snap, trig_ckey, owner_uid),
            ExprIR::Bin {
                bin_op: BinOp::And,
                left,
                right,
            } => {
                self.eval_cond(left, snap, trig_ckey, owner_uid)
                    && self.eval_cond(right, snap, trig_ckey, owner_uid)
            }
            ExprIR::Bin {
                bin_op: BinOp::Or,
                left,
                right,
            } => {
                self.eval_cond(left, snap, trig_ckey, owner_uid)
                    || self.eval_cond(right, snap, trig_ckey, owner_uid)
            }
            _ => self.eval_expr(expr, snap, trig_ckey, owner_uid) != 0.0,
        }
    }

    pub fn debug_state_snapshot(&self) -> DebugStateSnapshot {
        let active_trigger_count = self
            .triggers
            .iter()
            .filter(|tr| {
                tr.limit.map_or(true, |l| tr.triggers_count < l)
                    && tr.ttl.map_or(true, |t| t >= 0)
            })
            .count();
        let mut buffs_map = HashMap::with_capacity(NUM_BUFF_KEYS);
        buffs_map.insert(
            "goodImpressionTurns".into(),
            self.buffs[BuffKey::GoodImpressionTurns.idx()],
        );
        buffs_map.insert("motivation".into(), self.buffs[BuffKey::Motivation.idx()]);
        buffs_map.insert(
            "halfCostTurns".into(),
            self.buffs[BuffKey::HalfCostTurns.idx()],
        );
        buffs_map.insert(
            "doubleCostTurns".into(),
            self.buffs[BuffKey::DoubleCostTurns.idx()],
        );
        buffs_map.insert(
            "doubleBuffCostTurns".into(),
            self.buffs[BuffKey::DoubleBuffCostTurns.idx()],
        );
        buffs_map.insert(
            "nullifyDebuff".into(),
            self.buffs[BuffKey::NullifyDebuff.idx()],
        );
        buffs_map.insert(
            "nullifyGenkiTurns".into(),
            self.buffs[BuffKey::NullifyGenkiTurns.idx()],
        );
        buffs_map.insert(
            "noActiveTurns".into(),
            self.buffs[BuffKey::NoActiveTurns.idx()],
        );
        buffs_map.insert(
            "noMentalTurns".into(),
            self.buffs[BuffKey::NoMentalTurns.idx()],
        );
        buffs_map.insert(
            "noGoodConditionTurnsTurns".into(),
            self.buffs[BuffKey::NoGoodConditionTurnsTurns.idx()],
        );
        buffs_map.insert(
            "noConcentrationTurns".into(),
            self.buffs[BuffKey::NoConcentrationTurns.idx()],
        );
        buffs_map.insert(
            "noGoodImpressionTurnsTurns".into(),
            self.buffs[BuffKey::NoGoodImpressionTurnsTurns.idx()],
        );
        buffs_map.insert(
            "noMotivationTurns".into(),
            self.buffs[BuffKey::NoMotivationTurns.idx()],
        );
        buffs_map.insert(
            "lockStanceTurns".into(),
            self.buffs[BuffKey::LockStanceTurns.idx()],
        );
        buffs_map.insert(
            "noCardUseTurns".into(),
            self.buffs[BuffKey::NoCardUseTurns.idx()],
        );
        buffs_map.insert(
            "uneaseTurns".into(),
            self.buffs[BuffKey::UneaseTurns.idx()],
        );
        buffs_map.insert(
            "goodConditionTurns".into(),
            self.buffs[BuffKey::GoodConditionTurns.idx()],
        );
        buffs_map.insert(
            "perfectConditionTurns".into(),
            self.buffs[BuffKey::PerfectConditionTurns.idx()],
        );
        buffs_map.insert(
            "poorConditionTurns".into(),
            self.buffs[BuffKey::PoorConditionTurns.idx()],
        );
        buffs_map.insert(
            "concentration".into(),
            self.buffs[BuffKey::Concentration.idx()],
        );
        buffs_map.insert(
            "nullifyCostCards".into(),
            self.buffs[BuffKey::NullifyCostCards.idx()],
        );
        buffs_map.insert(
            "nullifyCostActiveCards".into(),
            self.buffs[BuffKey::NullifyCostActiveCards.idx()],
        );
        buffs_map.insert("prideTurns".into(), self.buffs[BuffKey::PrideTurns.idx()]);
        buffs_map.insert(
            "costReduction".into(),
            self.buffs[BuffKey::CostReduction.idx()],
        );
        buffs_map.insert(
            "costIncrease".into(),
            self.buffs[BuffKey::CostIncrease.idx()],
        );
        buffs_map.insert(
            "fullPowerCharge".into(),
            self.buffs[BuffKey::FullPowerCharge.idx()],
        );

        DebugStateSnapshot {
            turn: self.turn,
            turns_elapsed: self.turns_elapsed,
            turns_remaining: self.turns_remaining,
            card_uses_remaining: self.card_uses_remaining,
            turn_cards_used: self.turn_cards_used,
            cards_used: self.cards_used,
            active_cards_used: self.active_cards_used,
            stamina: self.stamina,
            max_stamina: self.max_stamina,
            genki: self.genki,
            score: self.score,
            consumed_genki: self.consumed_genki,
            consumed_stamina: self.consumed_stamina,
            consumed_good_impression_turns: self.consumed_good_impression_turns,
            extra_turns_granted: self.extra_turns_granted,
            pinned_top_deck_count: self.pinned_top_deck_count,
            double_card_effect_cards: self.double_card_effect_cards,
            metamorphosis: self.metamorphosis.as_str(),
            buffs: buffs_map,
            total_gi_effect_buff: self.total_gi_effect_buff(),
            perm_gi_effect_buff: self.perm_gi_effect_buff,
            total_gi_gain_buff: self.total_gi_gain_buff(),
            total_score_buff: self.total_score_buff(),
            total_score_debuff: self.total_score_debuff(),
            total_conc_effect_buff: self.total_conc_effect_buff(),
            total_conc_gain_buff: self.total_conc_gain_buff(),
            total_conc_addition_buff: self.total_conc_addition_buff(),
            total_gc_gain_buff: self.total_gc_gain_buff(),
            total_gc_addition_buff: self.total_gc_addition_buff(),
            extra_gi_eot_triggers: self.extra_gi_eot_triggers(),
            hand_card_ids: self
                .hand
                .iter()
                .map(|&u| self.card_def_by_uid(u).card_id)
                .collect(),
            draw_card_ids: self
                .draw_pile
                .iter()
                .map(|&u| self.card_def_by_uid(u).card_id)
                .collect(),
            discard_card_ids: self
                .discard_pile
                .iter()
                .map(|&u| self.card_def_by_uid(u).card_id)
                .collect(),
            exhaust_card_ids: self
                .exhaust_pile
                .iter()
                .map(|&u| self.card_def_by_uid(u).card_id)
                .collect(),
            available_drink_ids: self
                .available_drinks
                .iter()
                .map(|&d| self.drink_def(d).drink_id)
                .collect(),
            reshuffle_count: self.reshuffle_count,
            active_trigger_count,
            p_item_trigger_counts: self.p_item_trigger_counts.clone(),
        }
    }
}

pub fn generate_stage_turn_schedule(
    rng: &mut FastRng,
    attr_multipliers: &[TurnSpecIR],
    counts: &[i32],
    no_top_on_penultimate_two: bool,
) -> Vec<TurnSpecIR> {
    let mut paired: Vec<(&TurnSpecIR, i32)> = attr_multipliers
        .iter()
        .zip(counts.iter().copied())
        .collect();
    paired.sort_by(|a, b| b.0.multiplier.total_cmp(&a.0.multiplier));
    if paired.is_empty() {
        return Vec::new();
    }
    let (top_spec, top_cnt) = paired[0];

    let mut non_top: Vec<TurnSpecIR> = Vec::new();
    for &(spec, cnt) in &paired[1..] {
        for _ in 0..cnt.max(0) {
            non_top.push(spec.clone());
        }
    }
    rng.shuffle(&mut non_top);

    let last_turn = top_spec.clone();
    let mut rem_top: Vec<TurnSpecIR> = Vec::new();
    for _ in 0..(top_cnt - 1).max(0) {
        rem_top.push(top_spec.clone());
    }

    if no_top_on_penultimate_two && non_top.len() >= 2 {
        let penultimate = non_top[..2].to_vec();
        let mut prefix = rem_top;
        prefix.extend_from_slice(&non_top[2..]);
        rng.shuffle(&mut prefix);
        prefix.extend(penultimate);
        prefix.push(last_turn);
        return prefix;
    }

    let mut prefix = rem_top;
    prefix.extend(non_top);
    rng.shuffle(&mut prefix);
    prefix.push(last_turn);
    prefix
}
