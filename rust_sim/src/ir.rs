//! IR Contract v1 (`IR_VERSION = 1`) serde types matching `demo/sim/rust_ir.py`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::ppo::MaskablePPOConfig;

pub const IR_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledIR {
    pub ir_version: u32,
    pub battle: BattleIR,
    pub codec: CodecIR,
    pub features: FeatureSpecIR,
    #[serde(default)]
    pub ppo: Option<MaskablePPOConfig>,
}

// ---------------------------------------------------------------------------
// Core Enums
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Plan {
    Logic,
    Sense,
    Anomaly,
    Common,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CardType {
    Active,
    Mental,
    Trouble,
    Drink,
}

impl CardType {
    pub fn as_str(self) -> &'static str {
        match self {
            CardType::Active => "active",
            CardType::Mental => "mental",
            CardType::Trouble => "trouble",
            CardType::Drink => "drink",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Rarity {
    T,
    N,
    R,
    SR,
    SSR,
    L,
}

impl Rarity {
    pub fn as_str(self) -> &'static str {
        match self {
            Rarity::T => "T",
            Rarity::N => "N",
            Rarity::R => "R",
            Rarity::SR => "SR",
            Rarity::SSR => "SSR",
            Rarity::L => "L",
        }
    }

    pub fn rank_standard(self) -> i32 {
        match self {
            Rarity::SSR => 5,
            Rarity::SR => 4,
            Rarity::L => 3,
            Rarity::R => 2,
            Rarity::N => 1,
            Rarity::T => 0,
        }
    }

    pub fn rank_top_deck(self) -> i32 {
        match self {
            Rarity::L => 6,
            Rarity::SSR => 5,
            Rarity::SR => 4,
            Rarity::R => 3,
            Rarity::N => 2,
            Rarity::T => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SourceType {
    #[serde(rename = "default")]
    Default,
    #[serde(rename = "produce")]
    Produce,
    #[serde(rename = "pIdol")]
    PIdol,
    #[serde(rename = "support")]
    Support,
    #[serde(rename = "drink")]
    Drink,
}

impl SourceType {
    pub fn as_str(self) -> &'static str {
        match self {
            SourceType::Default => "default",
            SourceType::Produce => "produce",
            SourceType::PIdol => "pIdol",
            SourceType::Support => "support",
            SourceType::Drink => "drink",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Phase {
    #[serde(rename = "startOfStage")]
    StartOfStage,
    #[serde(rename = "afterStartOfStage")]
    AfterStartOfStage,
    #[serde(rename = "beforeStartOfTurn")]
    BeforeStartOfTurn,
    #[serde(rename = "startOfTurn")]
    StartOfTurn,
    #[serde(rename = "afterStartOfTurn")]
    AfterStartOfTurn,
    #[serde(rename = "turn")]
    Turn,
    #[serde(rename = "everyTurn")]
    EveryTurn,
    #[serde(rename = "beforeCardUsed")]
    BeforeCardUsed,
    #[serde(rename = "cardUsed")]
    CardUsed,
    #[serde(rename = "activeCardUsed")]
    ActiveCardUsed,
    #[serde(rename = "mentalCardUsed")]
    MentalCardUsed,
    #[serde(rename = "afterCardUsed")]
    AfterCardUsed,
    #[serde(rename = "afterActiveCardUsed")]
    AfterActiveCardUsed,
    #[serde(rename = "afterMentalCardUsed")]
    AfterMentalCardUsed,
    #[serde(rename = "cardRemoved")]
    CardRemoved,
    #[serde(rename = "cardMovedToHand")]
    CardMovedToHand,
    #[serde(rename = "cardMovedToHeld")]
    CardMovedToHeld,
    #[serde(rename = "buffCostConsumed")]
    BuffCostConsumed,
    #[serde(rename = "goodImpressionTurnsIncreased")]
    GoodImpressionTurnsIncreased,
    #[serde(rename = "motivationIncreased")]
    MotivationIncreased,
    #[serde(rename = "genkiIncreased")]
    GenkiIncreased,
    #[serde(rename = "goodConditionTurnsIncreased")]
    GoodConditionTurnsIncreased,
    #[serde(rename = "concentrationIncreased")]
    ConcentrationIncreased,
    #[serde(rename = "fullPowerChargeIncreased")]
    FullPowerChargeIncreased,
    #[serde(rename = "staminaDecreased")]
    StaminaDecreased,
    #[serde(rename = "turnSkipped")]
    TurnSkipped,
    #[serde(rename = "endOfTurn")]
    EndOfTurn,
    #[serde(rename = "useDrink")]
    UseDrink,
    #[serde(rename = "processCard")]
    ProcessCard,
    #[serde(rename = "processCost")]
    ProcessCost,
    #[serde(rename = "prestage")]
    Prestage,
    #[serde(rename = "checkCost")]
    CheckCost,
    #[serde(rename = "stanceChanged")]
    StanceChanged,
    #[serde(rename = "stanceValueChanged")]
    StanceValueChanged,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Phase::StartOfStage => "startOfStage",
            Phase::AfterStartOfStage => "afterStartOfStage",
            Phase::BeforeStartOfTurn => "beforeStartOfTurn",
            Phase::StartOfTurn => "startOfTurn",
            Phase::AfterStartOfTurn => "afterStartOfTurn",
            Phase::Turn => "turn",
            Phase::EveryTurn => "everyTurn",
            Phase::BeforeCardUsed => "beforeCardUsed",
            Phase::CardUsed => "cardUsed",
            Phase::ActiveCardUsed => "activeCardUsed",
            Phase::MentalCardUsed => "mentalCardUsed",
            Phase::AfterCardUsed => "afterCardUsed",
            Phase::AfterActiveCardUsed => "afterActiveCardUsed",
            Phase::AfterMentalCardUsed => "afterMentalCardUsed",
            Phase::CardRemoved => "cardRemoved",
            Phase::CardMovedToHand => "cardMovedToHand",
            Phase::CardMovedToHeld => "cardMovedToHeld",
            Phase::BuffCostConsumed => "buffCostConsumed",
            Phase::GoodImpressionTurnsIncreased => "goodImpressionTurnsIncreased",
            Phase::MotivationIncreased => "motivationIncreased",
            Phase::GenkiIncreased => "genkiIncreased",
            Phase::GoodConditionTurnsIncreased => "goodConditionTurnsIncreased",
            Phase::ConcentrationIncreased => "concentrationIncreased",
            Phase::FullPowerChargeIncreased => "fullPowerChargeIncreased",
            Phase::StaminaDecreased => "staminaDecreased",
            Phase::TurnSkipped => "turnSkipped",
            Phase::EndOfTurn => "endOfTurn",
            Phase::UseDrink => "useDrink",
            Phase::ProcessCard => "processCard",
            Phase::ProcessCost => "processCost",
            Phase::Prestage => "prestage",
            Phase::CheckCost => "checkCost",
            Phase::StanceChanged => "stanceChanged",
            Phase::StanceValueChanged => "stanceValueChanged",
        }
    }

    #[inline]
    pub fn is_direct_change_phase(self) -> bool {
        matches!(
            self,
            Phase::ProcessCard | Phase::ProcessCost | Phase::CardMovedToHand | Phase::CardMovedToHeld
        )
    }

    #[inline]
    pub fn increase_stat_name(self) -> Option<&'static str> {
        match self {
            Phase::GoodImpressionTurnsIncreased => Some("goodImpressionTurns"),
            Phase::MotivationIncreased => Some("motivation"),
            Phase::GenkiIncreased => Some("genki"),
            Phase::GoodConditionTurnsIncreased => Some("goodConditionTurns"),
            Phase::ConcentrationIncreased => Some("concentration"),
            _ => None,
        }
    }
}

pub const NUM_BUFF_KEYS: usize = 26;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum BuffKey {
    #[serde(rename = "goodImpressionTurns")]
    GoodImpressionTurns = 0,
    #[serde(rename = "motivation")]
    Motivation = 1,
    #[serde(rename = "halfCostTurns")]
    HalfCostTurns = 2,
    #[serde(rename = "doubleCostTurns")]
    DoubleCostTurns = 3,
    #[serde(rename = "doubleBuffCostTurns")]
    DoubleBuffCostTurns = 4,
    #[serde(rename = "nullifyDebuff")]
    NullifyDebuff = 5,
    #[serde(rename = "nullifyGenkiTurns")]
    NullifyGenkiTurns = 6,
    #[serde(rename = "noActiveTurns")]
    NoActiveTurns = 7,
    #[serde(rename = "noMentalTurns")]
    NoMentalTurns = 8,
    #[serde(rename = "noGoodConditionTurnsTurns")]
    NoGoodConditionTurnsTurns = 9,
    #[serde(rename = "noConcentrationTurns")]
    NoConcentrationTurns = 10,
    #[serde(rename = "noGoodImpressionTurnsTurns")]
    NoGoodImpressionTurnsTurns = 11,
    #[serde(rename = "noMotivationTurns")]
    NoMotivationTurns = 12,
    #[serde(rename = "uneaseTurns")]
    UneaseTurns = 13,
    #[serde(rename = "lockStanceTurns")]
    LockStanceTurns = 14,
    #[serde(rename = "noCardUseTurns")]
    NoCardUseTurns = 15,
    #[serde(rename = "goodConditionTurns")]
    GoodConditionTurns = 16,
    #[serde(rename = "perfectConditionTurns")]
    PerfectConditionTurns = 17,
    #[serde(rename = "poorConditionTurns")]
    PoorConditionTurns = 18,
    #[serde(rename = "concentration")]
    Concentration = 19,
    #[serde(rename = "nullifyCostCards")]
    NullifyCostCards = 20,
    #[serde(rename = "nullifyCostActiveCards")]
    NullifyCostActiveCards = 21,
    #[serde(rename = "prideTurns")]
    PrideTurns = 22,
    #[serde(rename = "costReduction")]
    CostReduction = 23,
    #[serde(rename = "costIncrease")]
    CostIncrease = 24,
    #[serde(rename = "fullPowerCharge")]
    FullPowerCharge = 25,
}

impl BuffKey {
    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    pub const EOT_DECREMENT_KEYS: [BuffKey; 18] = [
        BuffKey::GoodImpressionTurns,
        BuffKey::HalfCostTurns,
        BuffKey::DoubleCostTurns,
        BuffKey::GoodConditionTurns,
        BuffKey::PerfectConditionTurns,
        BuffKey::PoorConditionTurns,
        BuffKey::PrideTurns,
        BuffKey::DoubleBuffCostTurns,
        BuffKey::NullifyGenkiTurns,
        BuffKey::NoActiveTurns,
        BuffKey::NoMentalTurns,
        BuffKey::NoGoodConditionTurnsTurns,
        BuffKey::NoConcentrationTurns,
        BuffKey::NoGoodImpressionTurnsTurns,
        BuffKey::NoMotivationTurns,
        BuffKey::UneaseTurns,
        BuffKey::LockStanceTurns,
        BuffKey::NoCardUseTurns,
    ];

    pub const DEBUFF_KEYS_ORDER: [BuffKey; 14] = [
        BuffKey::DoubleCostTurns,
        BuffKey::DoubleBuffCostTurns,
        BuffKey::CostIncrease,
        BuffKey::NullifyGenkiTurns,
        BuffKey::NoActiveTurns,
        BuffKey::NoMentalTurns,
        BuffKey::NoGoodConditionTurnsTurns,
        BuffKey::NoConcentrationTurns,
        BuffKey::NoGoodImpressionTurnsTurns,
        BuffKey::NoMotivationTurns,
        BuffKey::UneaseTurns,
        BuffKey::PoorConditionTurns,
        BuffKey::LockStanceTurns,
        BuffKey::NoCardUseTurns,
    ];

    #[inline]
    pub const fn is_eot_decrement(self) -> bool {
        matches!(
            self,
            BuffKey::GoodImpressionTurns
                | BuffKey::HalfCostTurns
                | BuffKey::DoubleCostTurns
                | BuffKey::GoodConditionTurns
                | BuffKey::PerfectConditionTurns
                | BuffKey::PoorConditionTurns
                | BuffKey::PrideTurns
                | BuffKey::DoubleBuffCostTurns
                | BuffKey::NullifyGenkiTurns
                | BuffKey::NoActiveTurns
                | BuffKey::NoMentalTurns
                | BuffKey::NoGoodConditionTurnsTurns
                | BuffKey::NoConcentrationTurns
                | BuffKey::NoGoodImpressionTurnsTurns
                | BuffKey::NoMotivationTurns
                | BuffKey::UneaseTurns
                | BuffKey::LockStanceTurns
                | BuffKey::NoCardUseTurns
        )
    }

    #[inline]
    pub const fn is_debuff(self) -> bool {
        matches!(
            self,
            BuffKey::DoubleCostTurns
                | BuffKey::DoubleBuffCostTurns
                | BuffKey::CostIncrease
                | BuffKey::NullifyGenkiTurns
                | BuffKey::NoActiveTurns
                | BuffKey::NoMentalTurns
                | BuffKey::NoGoodConditionTurnsTurns
                | BuffKey::NoConcentrationTurns
                | BuffKey::NoGoodImpressionTurnsTurns
                | BuffKey::NoMotivationTurns
                | BuffKey::UneaseTurns
                | BuffKey::PoorConditionTurns
                | BuffKey::LockStanceTurns
                | BuffKey::NoCardUseTurns
        )
    }

    #[inline]
    pub const fn is_consumable_buff(self) -> bool {
        matches!(
            self,
            BuffKey::GoodConditionTurns
                | BuffKey::PerfectConditionTurns
                | BuffKey::Concentration
                | BuffKey::GoodImpressionTurns
                | BuffKey::Motivation
                | BuffKey::FullPowerCharge
        )
    }

    #[inline]
    pub fn from_name(name: &str) -> Option<BuffKey> {
        match name {
            "goodImpressionTurns" => Some(BuffKey::GoodImpressionTurns),
            "motivation" => Some(BuffKey::Motivation),
            "halfCostTurns" => Some(BuffKey::HalfCostTurns),
            "doubleCostTurns" => Some(BuffKey::DoubleCostTurns),
            "doubleBuffCostTurns" => Some(BuffKey::DoubleBuffCostTurns),
            "nullifyDebuff" => Some(BuffKey::NullifyDebuff),
            "nullifyGenkiTurns" => Some(BuffKey::NullifyGenkiTurns),
            "noActiveTurns" => Some(BuffKey::NoActiveTurns),
            "noMentalTurns" => Some(BuffKey::NoMentalTurns),
            "noGoodConditionTurnsTurns" => Some(BuffKey::NoGoodConditionTurnsTurns),
            "noConcentrationTurns" => Some(BuffKey::NoConcentrationTurns),
            "noGoodImpressionTurnsTurns" => Some(BuffKey::NoGoodImpressionTurnsTurns),
            "noMotivationTurns" => Some(BuffKey::NoMotivationTurns),
            "uneaseTurns" => Some(BuffKey::UneaseTurns),
            "lockStanceTurns" => Some(BuffKey::LockStanceTurns),
            "noCardUseTurns" => Some(BuffKey::NoCardUseTurns),
            "goodConditionTurns" => Some(BuffKey::GoodConditionTurns),
            "perfectConditionTurns" => Some(BuffKey::PerfectConditionTurns),
            "poorConditionTurns" => Some(BuffKey::PoorConditionTurns),
            "concentration" => Some(BuffKey::Concentration),
            "nullifyCostCards" => Some(BuffKey::NullifyCostCards),
            "nullifyCostActiveCards" => Some(BuffKey::NullifyCostActiveCards),
            "prideTurns" => Some(BuffKey::PrideTurns),
            "costReduction" => Some(BuffKey::CostReduction),
            "costIncrease" => Some(BuffKey::CostIncrease),
            "fullPowerCharge" => Some(BuffKey::FullPowerCharge),
            _ => None,
        }
    }

    #[inline]
    pub fn growth_field_name(self) -> Option<&'static str> {
        match self {
            BuffKey::GoodConditionTurns => Some("g.goodConditionTurns"),
            BuffKey::PerfectConditionTurns => Some("g.perfectConditionTurns"),
            BuffKey::Concentration => Some("g.concentration"),
            BuffKey::GoodImpressionTurns => Some("g.goodImpressionTurns"),
            BuffKey::Motivation => Some("g.motivation"),
            BuffKey::FullPowerCharge => Some("g.fullPowerCharge"),
            BuffKey::HalfCostTurns => Some("g.halfCostTurns"),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CostVar {
    #[serde(rename = "none")]
    None,
    #[serde(rename = "cost")]
    Cost,
    #[serde(rename = "stamina")]
    Stamina,
    #[serde(rename = "goodImpressionTurns")]
    GoodImpressionTurns,
    #[serde(rename = "motivation")]
    Motivation,
    #[serde(rename = "goodConditionTurns")]
    GoodConditionTurns,
    #[serde(rename = "perfectConditionTurns")]
    PerfectConditionTurns,
    #[serde(rename = "concentration")]
    Concentration,
    #[serde(rename = "fullPowerCharge")]
    FullPowerCharge,
}

impl CostVar {
    #[inline]
    pub fn as_buff_key(self) -> Option<BuffKey> {
        match self {
            CostVar::GoodImpressionTurns => Some(BuffKey::GoodImpressionTurns),
            CostVar::Motivation => Some(BuffKey::Motivation),
            CostVar::GoodConditionTurns => Some(BuffKey::GoodConditionTurns),
            CostVar::PerfectConditionTurns => Some(BuffKey::PerfectConditionTurns),
            CostVar::Concentration => Some(BuffKey::Concentration),
            CostVar::FullPowerCharge => Some(BuffKey::FullPowerCharge),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AssignOp {
    #[serde(rename = "+=")]
    AddAssign,
    #[serde(rename = "-=")]
    SubAssign,
    #[serde(rename = "*=")]
    MulAssign,
    #[serde(rename = "/=")]
    DivAssign,
    #[serde(rename = "=")]
    Assign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinOp {
    #[serde(rename = "+")]
    Add,
    #[serde(rename = "-")]
    Sub,
    #[serde(rename = "*")]
    Mul,
    #[serde(rename = "/")]
    Div,
    #[serde(rename = "%")]
    Mod,
    #[serde(rename = "&")]
    And,
    #[serde(rename = "|")]
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CmpOp {
    #[serde(rename = "==")]
    Eq,
    #[serde(rename = "!=")]
    Ne,
    #[serde(rename = "<")]
    Lt,
    #[serde(rename = "<=")]
    Le,
    #[serde(rename = ">")]
    Gt,
    #[serde(rename = ">=")]
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateVar {
    #[serde(rename = "genki")]
    Genki,
    #[serde(rename = "stamina")]
    Stamina,
    #[serde(rename = "maxStamina")]
    MaxStamina,
    #[serde(rename = "score")]
    Score,
    #[serde(rename = "consumedGenki")]
    ConsumedGenki,
    #[serde(rename = "consumedStamina")]
    ConsumedStamina,
    #[serde(rename = "consumedGoodImpressionTurns")]
    ConsumedGoodImpressionTurns,
    #[serde(rename = "goodConditionTurnsDelta")]
    GoodConditionTurnsDelta,
    #[serde(rename = "concentrationDelta")]
    ConcentrationDelta,
    #[serde(rename = "goodImpressionTurnsDelta")]
    GoodImpressionTurnsDelta,
    #[serde(rename = "motivationDelta")]
    MotivationDelta,
    #[serde(rename = "genkiDelta")]
    GenkiDelta,
    #[serde(rename = "staminaDelta")]
    StaminaDelta,
    #[serde(rename = "turnsElapsed")]
    TurnsElapsed,
    #[serde(rename = "turnsRemaining")]
    TurnsRemaining,
    #[serde(rename = "turnCardsUsed")]
    TurnCardsUsed,
    #[serde(rename = "cardsUsed")]
    CardsUsed,
    #[serde(rename = "activeCardsUsed")]
    ActiveCardsUsed,
    #[serde(rename = "usedCardId")]
    UsedCardId,
    #[serde(rename = "usedCardBaseId")]
    UsedCardBaseId,
    #[serde(rename = "movedCardId")]
    MovedCardId,
    #[serde(rename = "movedCardBaseId")]
    MovedCardBaseId,
    #[serde(rename = "isDirectEffect")]
    IsDirectEffect,
    #[serde(rename = "effectCounter")]
    EffectCounter,
    #[serde(rename = "effectCounterTurn")]
    EffectCounterTurn,
    #[serde(rename = "isVocalTurn")]
    IsVocalTurn,
    #[serde(rename = "isDanceTurn")]
    IsDanceTurn,
    #[serde(rename = "isVisualTurn")]
    IsVisualTurn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StrVar {
    #[serde(rename = "cardRarity")]
    CardRarity,
    #[serde(rename = "cardType")]
    CardType,
    #[serde(rename = "lastUsedCardType")]
    LastUsedCardType,
    #[serde(rename = "parentPhase")]
    ParentPhase,
    #[serde(rename = "cardSourceType")]
    CardSourceType,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TimedBuffKind {
    #[serde(rename = "giEffect")]
    GiEffect,
    #[serde(rename = "giGain")]
    GiGain,
    #[serde(rename = "giTimes")]
    GiTimes,
    #[serde(rename = "scoreBuff")]
    ScoreBuff,
    #[serde(rename = "concEffect")]
    ConcEffect,
    #[serde(rename = "concGain")]
    ConcGain,
    #[serde(rename = "concAdd")]
    ConcAdd,
    #[serde(rename = "gcGain")]
    GcGain,
    #[serde(rename = "gcAdd")]
    GcAdd,
    #[serde(rename = "motAdd")]
    MotAdd,
    #[serde(rename = "motGain")]
    MotGain,
    #[serde(rename = "scoreDebuff")]
    ScoreDebuff,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MultKind {
    #[serde(rename = "concentration")]
    Concentration,
    #[serde(rename = "goodConditionTurns")]
    GoodConditionTurns,
    #[serde(rename = "motivation")]
    Motivation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Zone {
    Hand,
    Deck,
    Discarded,
    Removed,
    Held,
}

// ---------------------------------------------------------------------------
// Bytecode AST Nodes
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TargetIR {
    All,
    This,
    Basic,
    PIdol,
    Zone { zone: Zone },
    CardType { card_type: CardType },
    Rarity { rarity: Rarity },
    BaseId { id: i32 },
    CardId { id: i32 },
    And { left: Box<TargetIR>, right: Box<TargetIR> },
    Or { left: Box<TargetIR>, right: Box<TargetIR> },
    Not { operand: Box<TargetIR> },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StrOperandIR {
    Var { var: StrVar },
    Lit { value: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ExprIR {
    Num { value: f64 },
    Buff { key: BuffKey },
    Var { name: StateVar },
    CountCards { target: TargetIR },
    CardHasEffect { effect: String },
    Floor { arg: Box<ExprIR> },
    Neg { arg: Box<ExprIR> },
    Not { arg: Box<ExprIR> },
    Bin { bin_op: BinOp, left: Box<ExprIR>, right: Box<ExprIR> },
    Cmp { cmp_op: CmpOp, left: Box<ExprIR>, right: Box<ExprIR> },
    StrCmp { ne: bool, lhs: StrOperandIR, rhs: StrOperandIR },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AddCardDest {
    Deck,
    TopOfDeck,
    Hand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoveCardsMode {
    RandomToHand,
    SelectedToHand,
    RandomToTopOfDeck,
    SelectedToTopOfDeck,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UseFreeMode {
    Random,
    Selected,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ActionIR {
    AssignScore {
        rhs: ExprIR,
        #[serde(default)]
        uses_gi: bool,
        #[serde(default)]
        uses_mot: bool,
        #[serde(default)]
        uses_genki: bool,
    },
    AssignGenki {
        assign_op: AssignOp,
        rhs: ExprIR,
    },
    AssignFixedGenki {
        rhs: ExprIR,
    },
    AssignStamina {
        assign_op: AssignOp,
        rhs: ExprIR,
    },
    AssignFixedStamina {
        assign_op: AssignOp,
        rhs: ExprIR,
    },
    PayCost {
        rhs: ExprIR,
    },
    AddCardUses {
        rhs: ExprIR,
    },
    AddTurnsRemaining {
        rhs: ExprIR,
    },
    AddDoubleCardEffect {
        rhs: ExprIR,
    },
    AssignBuff {
        key: BuffKey,
        assign_op: AssignOp,
        rhs: ExprIR,
    },
    AssignMultiplier {
        which: MultKind,
        assign_op: AssignOp,
        rhs: ExprIR,
    },
    AssignEffectCounter {
        is_turn: bool,
        assign_op: AssignOp,
        rhs: ExprIR,
    },
    SetTimedBuff {
        kind: TimedBuffKind,
        val: ExprIR,
        #[serde(default)]
        ttl: Option<ExprIR>,
        #[serde(default)]
        nullifiable: bool,
    },
    DrawCard {
        count: ExprIR,
    },
    ExchangeHand,
    UpgradeHand {
        #[serde(default)]
        random_limit: Option<ExprIR>,
    },
    AddCard {
        dest: AddCardDest,
        def_id: usize,
    },
    AddRandomBasicToDeck {
        count: ExprIR,
    },
    AddRandomUpgradedToHand {
        #[serde(default)]
        ssr_only: bool,
    },
    MoveCards {
        mode: MoveCardsMode,
        target: TargetIR,
        count: ExprIR,
    },
    RemoveRandom {
        target: TargetIR,
        count: ExprIR,
    },
    RemoveDebuffs {
        count: ExprIR,
    },
    UseCardFree {
        mode: UseFreeMode,
        target: TargetIR,
        count: ExprIR,
    },
    SetMetamorphosis,
    ApplyGrowth {
        field: String,
        assign_op: AssignOp,
        rhs: ExprIR,
    },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BlockIR {
    pub phase: Option<Phase>,
    pub conditions: Vec<ExprIR>,
    pub non_transient_cond_atoms: Vec<ExprIR>,
    pub stamina_cond_atoms: Vec<ExprIR>,
    pub targets: Vec<TargetIR>,
    pub actions: Vec<ActionIR>,
    pub effects: Vec<BlockIR>,
    pub limit: Option<i32>,
    pub ttl: Option<i32>,
    pub delay: Option<i32>,
    pub group: i32,
    pub grants_double_card_effect: bool,
    pub counts_as_p_item_trigger: bool,
    pub counts_in_dsl_rem_obs: bool,
    pub is_hardcoded_p_item_priority: bool,
    pub required_used_card_base_id: Option<i32>,
    pub pending_extra_turns_per_trigger: i32,
    pub draw_cards_per_trigger: i32,
    pub grants_motivation_in_actions: bool,
}

// ---------------------------------------------------------------------------
// Battle, Card, Drink, PItem IR
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurnSpecIR {
    pub attribute: String,
    pub multiplier: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BattleIR {
    pub plan: Plan,
    pub scenario_id: String,
    pub stage_name: String,
    pub p_idol_id: i32,
    pub vocal: i32,
    pub dance: i32,
    pub visual: i32,
    pub initial_stamina: i32,
    pub max_stamina: i32,
    #[serde(default)]
    pub initial_genki: i32,
    #[serde(default)]
    pub initial_good_impression: i32,
    #[serde(default)]
    pub initial_motivation: i32,
    #[serde(default)]
    pub initial_good_condition: i32,
    #[serde(default)]
    pub initial_perfect_condition: i32,
    #[serde(default)]
    pub initial_concentration: i32,
    #[serde(default)]
    pub initial_full_power_charge: i32,
    #[serde(default)]
    pub initial_score_buff: f64,
    pub total_turns: i32,
    pub turn_schedule: Vec<TurnSpecIR>,
    #[serde(default)]
    pub randomize_turn_schedule: bool,
    #[serde(default)]
    pub turn_schedule_attr_multipliers: Vec<TurnSpecIR>,
    #[serde(default)]
    pub turn_schedule_counts: Vec<i32>,
    #[serde(default)]
    pub skip_start_of_stage_stat_items: bool,
    #[serde(default)]
    pub has_consumed_genki_engine_idol_or_item: bool,
    #[serde(default)]
    pub pad_deck_to_min_cards: i32,
    #[serde(default)]
    pub pad_deck_p_item_id: Option<i32>,
    #[serde(default)]
    pub basic_padding_def_ids: Vec<usize>,
    #[serde(default)]
    pub random_upgraded_card_pool: Vec<usize>,
    #[serde(default)]
    pub random_upgraded_ssr_pool: Vec<usize>,
    pub score_scale: f64,
    pub finisher_play_max_turns_remaining: i32,
    pub prune_dominated_free_actions: bool,
    #[serde(default)]
    pub motivation_cost_weight: f64,
    #[serde(default = "default_kimegao_max")]
    pub kimegao_play_max_turns_remaining: i32,
    #[serde(default = "default_senobi_min")]
    pub senobi_play_min_turns_remaining: i32,
    #[serde(default = "default_senobi_max")]
    pub senobi_play_max_turns_remaining: i32,
    pub card_defs: Vec<CardIR>,
    pub initial_deck: Vec<usize>,
    pub drink_defs: Vec<DrinkIR>,
    pub initial_drinks: Vec<usize>,
    pub p_items: Vec<PItemIR>,
}

fn default_kimegao_max() -> i32 {
    5
}
fn default_senobi_min() -> i32 {
    5
}
fn default_senobi_max() -> i32 {
    6
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct CardTagsIR {
    pub is_trouble: bool,
    pub is_late_scaling_finisher: bool,
    pub is_resource_zeroing_finisher: bool,
    pub is_double_effect_enabler: bool,
    pub is_timed_score_buff_card: bool,
    pub is_kimegao_burst: bool,
    pub is_senobi_delayed_burst: bool,
    pub is_motivation_gainer: bool,
    pub has_motivation_cost: bool,
    pub has_unconditional_card_uses_gain: bool,
    pub cond_card_uses_blocks: Vec<Vec<ExprIR>>,
    pub has_immediate_multiplicative_scaling: bool,
    pub has_exchange_hand: bool,
    pub generates_trouble: bool,
    pub exiles_deck_or_discard_trouble_dsl: bool,
    pub trouble_synergy_min_count: i32,
    pub is_repeatable_pure_active: bool,
    pub is_consumed_genki_engine_card: bool,
    pub is_motivation_engine_card: bool,
    pub is_mental_mot_engine_card: bool,
    pub min_gc_play_cond: i32,
    pub senobi_burst_mult: f64,
    pub has_score_action_dsl: bool,
    pub has_card_uses_dsl: bool,
    pub unconditional_extra_turns: i32,
    pub has_genki_action: bool,
    pub has_genki_score_scaling: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CardIR {
    pub def_id: usize,
    pub card_id: i32,
    pub base_id: i32,
    pub name: String,
    pub upgraded: bool,
    #[serde(default)]
    pub upgraded_def_id: Option<usize>,
    pub card_type: CardType,
    pub rarity: Rarity,
    pub source_type: SourceType,
    #[serde(default)]
    pub is_signature: bool,
    #[serde(default)]
    pub is_basic: bool,
    #[serde(default)]
    pub limit_count: Option<i32>,
    #[serde(default)]
    pub force_initial_hand: bool,
    pub slot_id: i32,
    #[serde(default)]
    pub exiles_trouble_on_play: bool,
    #[serde(default)]
    pub free_extra_use_first_play: bool,
    #[serde(default)]
    pub memory_extra_use_limit: i32,
    #[serde(default)]
    pub memory_draw_on_play: i32,
    pub cost_var: CostVar,
    #[serde(default)]
    pub cost_amount: i32,
    #[serde(default)]
    pub cost_expr: Option<ExprIR>,
    #[serde(default)]
    pub effect_names: Vec<String>,
    #[serde(default)]
    pub tags: CardTagsIR,
    #[serde(default)]
    pub has_next_turn_draw_trigger: bool,
    #[serde(default)]
    pub is_daydream_genki_tick: bool,
    #[serde(default)]
    pub play_conditions: Vec<ExprIR>,
    #[serde(default)]
    pub action_blocks: Vec<BlockIR>,
    #[serde(default)]
    pub passive_triggers: Vec<BlockIR>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DrinkTagsIR {
    pub is_early_auto_play: bool,
    pub early_auto_play_min_rem: i32,
    pub is_score_buff: bool,
    pub score_buff_duration: i32,
    pub is_tutor: bool,
    pub is_hand_upgrade: bool,
    pub is_exchange_hand: bool,
    pub is_active_retrigger: bool,
    pub is_pure_extra_use: bool,
    pub draw_count: i32,
    pub active_retrigger_stamina_drop: i32,
    pub active_retrigger_adds_double_cost: bool,
    pub unconditional_extra_turns: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DrinkIR {
    pub def_id: usize,
    pub drink_id: i32,
    pub name: String,
    pub rarity: Rarity,
    pub obs_idx: usize,
    pub action_id: usize,
    #[serde(default)]
    pub tags: DrinkTagsIR,
    #[serde(default)]
    pub action_blocks: Vec<BlockIR>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PItemIR {
    pub item_id: i32,
    pub name: String,
    pub mode: String,
    #[serde(default)]
    pub max_triggers: Option<i32>,
    #[serde(default)]
    pub pad_deck_to_min_cards: i32,
    #[serde(default)]
    pub triggers: Vec<BlockIR>,
}

// ---------------------------------------------------------------------------
// CodecIR & FeatureSpecIR
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CardSlotIR {
    pub action_id: usize,
    pub card_id: i32,
    pub free_extra_use: bool,
    pub exiles_trouble: bool,
    pub label: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DrinkSlotIR {
    pub action_id: usize,
    pub obs_idx: usize,
    pub drink_id: i32,
    pub label: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CodecIR {
    pub num_actions: usize,
    pub num_card_slots: usize,
    pub num_drink_slots: usize,
    pub end_turn_action_id: usize,
    #[serde(default)]
    pub dynamic_card_slots: Vec<usize>,
    pub card_slots: Vec<CardSlotIR>,
    pub drink_slots: Vec<DrinkSlotIR>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MaxTrigItemProbe {
    pub item_id: i32,
    pub max_triggers: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EveryNItemProbe {
    pub item_id: i32,
    pub every_n: i32,
    pub max_triggers: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExtraTurnItemProbe {
    pub item_id: i32,
    pub max_triggers: i32,
    pub grant_extra_turns: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MinGiItemProbe {
    pub item_id: i32,
    pub min_gi: i32,
    pub max_triggers: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MinMotItemProbe {
    pub item_id: i32,
    pub min_mot: i32,
    pub max_triggers: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rinami57ItemProbe {
    pub item_id: i32,
    pub gi_pct: f64,
    pub max_triggers: i32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PItemProbesIR {
    pub has_509: bool,
    pub has_404: bool,
    pub ume_stick_items: Vec<MaxTrigItemProbe>,
    pub mot_engine_items: Vec<EveryNItemProbe>,
    pub temari_rem_eq_items: Vec<MaxTrigItemProbe>,
    pub extra_turn_items: Vec<ExtraTurnItemProbe>,
    pub ume146_items: Vec<EveryNItemProbe>,
    pub buff_cost_proc_item_ids: Vec<i32>,
    pub has_misuzu151: bool,
    pub china114_items: Vec<MaxTrigItemProbe>,
    pub kotone106_items: Vec<MaxTrigItemProbe>,
    pub tsubame118_items: Vec<MaxTrigItemProbe>,
    pub misuzu122_items: Vec<MinGiItemProbe>,
    pub temari113_items: Vec<MaxTrigItemProbe>,
    pub lilja64_items: Vec<MaxTrigItemProbe>,
    pub sena79_items: Vec<MaxTrigItemProbe>,
    pub ume31_items: Vec<MinMotItemProbe>,
    pub rinami57_items: Vec<Rinami57ItemProbe>,
    pub hiro140_items: Vec<MaxTrigItemProbe>,
    pub tsubame167_items: Vec<EveryNItemProbe>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FeatureSpecIR {
    pub scalar_dims: usize,
    pub num_drink_slots: usize,
    pub num_card_slots: usize,
    pub obs_dim: usize,
    #[serde(default)]
    pub p_item_probes: PItemProbesIR,
}

impl CompiledIR {
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let parsed: CompiledIR =
            serde_json::from_str(json_str).map_err(|e| format!("Failed to parse CompiledIR JSON: {e}"))?;
        if parsed.ir_version != IR_VERSION {
            return Err(format!(
                "Unsupported IR version {} (expected {})",
                parsed.ir_version, IR_VERSION
            ));
        }
        if parsed.features.scalar_dims != 162 {
            return Err(format!(
                "Expected scalar_dims == 162, got {}",
                parsed.features.scalar_dims
            ));
        }
        Ok(parsed)
    }
}

// ---------------------------------------------------------------------------
// Mid-Battle State Snapshot IR & SO-ISMCTS Config IR (Stage 1)
// ---------------------------------------------------------------------------

fn default_true() -> bool {
    true
}

fn default_one() -> f64 {
    1.0
}

fn default_neg_100k() -> i64 {
    -100_000
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CardInstanceSnapshotIR {
    pub uid: i64,
    pub def_id: usize,
    #[serde(default)]
    pub growth: HashMap<String, f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActiveTriggerSnapshotIR {
    pub owner_uid: i64,
    pub counter_key: i64,
    #[serde(default)]
    pub p_item_id: Option<i32>,
    pub phase: Phase,
    #[serde(default)]
    pub limit: Option<i32>,
    #[serde(default)]
    pub ttl: Option<i32>,
    #[serde(default)]
    pub delay: Option<i32>,
    #[serde(default)]
    pub group: i32,
    #[serde(default)]
    pub triggers_count: i32,
    #[serde(default)]
    pub is_passive_card_effect: bool,
    #[serde(default)]
    pub is_card_reservation: bool,
    #[serde(default)]
    pub grants_double_card_effect: bool,
    #[serde(default)]
    pub counts_in_dsl_rem_obs: bool,
    #[serde(default)]
    pub is_hardcoded_p_item_priority: bool,
    pub block: BlockIR,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimStateSnapshotIR {
    // Scalars
    pub turn: i32,
    pub turns_elapsed: i32,
    pub turns_remaining: i32,
    pub card_uses_remaining: i32,
    pub stamina: i64,
    pub max_stamina: i64,
    pub genki: i64,
    pub score: i64,
    #[serde(default)]
    pub consumed_genki: i64,
    #[serde(default)]
    pub consumed_stamina: i64,
    #[serde(default)]
    pub consumed_good_impression_turns: i64,
    #[serde(default)]
    pub extra_turns_granted: i32,

    // Buffs
    #[serde(default)]
    pub buffs: HashMap<String, i64>,
    #[serde(default)]
    pub fresh_turn_stat_buffs: Vec<String>,
    #[serde(default = "default_true")]
    pub in_unfresh_phase: bool,

    // Permanent buffs & multipliers
    #[serde(default)]
    pub perm_gi_effect_buff: f64,
    #[serde(default)]
    pub perm_score_buff: f64,
    #[serde(default = "default_one")]
    pub concentration_multiplier: f64,
    #[serde(default = "default_one")]
    pub good_condition_multiplier: f64,
    #[serde(default = "default_one")]
    pub motivation_multiplier: f64,
    #[serde(default)]
    pub perm_conc_effect_buff: f64,
    #[serde(default)]
    pub perm_gc_gain_buff: f64,
    #[serde(default)]
    pub perm_conc_gain_buff: f64,

    // All 12 timed buff lists
    #[serde(default)]
    pub timed_gi_effect_buffs: Vec<(f64, i32, bool)>,
    #[serde(default)]
    pub timed_gi_gain_buffs: Vec<(f64, i32, bool)>,
    #[serde(default)]
    pub timed_score_buffs: Vec<(f64, i32, bool)>,
    #[serde(default)]
    pub timed_extra_gi_eot: Vec<(i64, i32, bool)>,
    #[serde(default)]
    pub timed_conc_effect_buffs: Vec<(f64, i32, bool)>,
    #[serde(default)]
    pub timed_gc_gain_buffs: Vec<(f64, i32, bool)>,
    #[serde(default)]
    pub timed_gc_addition_buffs: Vec<(i64, i32, bool)>,
    #[serde(default)]
    pub timed_conc_gain_buffs: Vec<(f64, i32, bool)>,
    #[serde(default)]
    pub timed_conc_addition_buffs: Vec<(i64, i32, bool)>,
    #[serde(default)]
    pub timed_mot_addition_buffs: Vec<(i64, i32, bool)>,
    #[serde(default)]
    pub timed_mot_gain_buffs: Vec<(f64, i32, bool)>,
    #[serde(default)]
    pub timed_score_debuffs: Vec<(f64, i32, bool)>,

    // Metamorphosis
    #[serde(default)]
    pub metamorphosis: String,

    // 6 deltas
    #[serde(default)]
    pub good_condition_turns_delta: i64,
    #[serde(default)]
    pub concentration_delta: i64,
    #[serde(default)]
    pub good_impression_turns_delta: i64,
    #[serde(default)]
    pub motivation_delta: i64,
    #[serde(default)]
    pub genki_delta: i64,
    #[serde(default)]
    pub stamina_delta: i64,

    // Usage, P-items, memory flags, counters
    #[serde(default)]
    pub double_card_effect_cards: i32,
    #[serde(default)]
    pub turn_cards_used: i32,
    #[serde(default)]
    pub cards_used: i32,
    #[serde(default)]
    pub active_cards_used: i32,
    #[serde(default)]
    pub p_item_trigger_counts: HashMap<i32, i32>,
    #[serde(default)]
    pub p_item_max_triggers: HashMap<i32, Option<i32>>,
    #[serde(default)]
    pub p_item_milestones_fired: Vec<(i32, i32)>,
    #[serde(default)]
    pub memory_extra_used_uids: Vec<i64>,
    #[serde(default)]
    pub memory_exile_used_uids: Vec<i64>,
    #[serde(default)]
    pub memory_extra_used_base_ids: Vec<i32>,
    #[serde(default)]
    pub memory_extra_use_counts: HashMap<i32, i32>,
    #[serde(default)]
    pub memory_exile_used_base_ids: Vec<i32>,
    #[serde(default)]
    pub card_effect_counters: HashMap<i64, i64>,
    #[serde(default)]
    pub card_turn_counters: HashMap<i64, i64>,
    #[serde(default = "default_neg_100k")]
    pub next_counter_key: i64,
    #[serde(default)]
    pub has_any_motivation_card: bool,

    // Zones & schedule
    pub instances: Vec<CardInstanceSnapshotIR>,
    pub hand: Vec<i64>,
    pub draw_pile: Vec<i64>,
    #[serde(default)]
    pub pinned_top_deck_count: usize,
    pub discard_pile: Vec<i64>,
    pub exhaust_pile: Vec<i64>,
    #[serde(default)]
    pub used_card: Option<i64>,
    #[serde(default)]
    pub last_used_card: Option<i64>,
    #[serde(default)]
    pub moved_card: Option<i64>,
    pub available_drinks: Vec<usize>,
    #[serde(default)]
    pub triggers: Vec<ActiveTriggerSnapshotIR>,
    #[serde(default)]
    pub reshuffle_count: i32,
    pub turn_schedule: Vec<TurnSpecIR>,
    #[serde(default)]
    pub extra_card_defs: Vec<CardIR>,
}

impl SimStateSnapshotIR {
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        serde_json::from_str(json_str)
            .map_err(|e| format!("Failed to parse SimStateSnapshotIR JSON: {e}"))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ISMCTSConfigIR {
    pub num_simulations: usize,
    pub c_puct: f64,
    pub value_weight: f64,
    pub rollout_depth: usize,
    pub rollout_temperature: f64,
    pub score_scale: f64,
    pub max_steps_per_rollout: usize,
    pub prune_dominated_free_actions: bool,
    pub free_action_prior_floor: f64,
    pub memory_exile_prior_floor: f64,
    pub early_trouble_exile_max_turn: i32,
    pub early_trouble_exile_prior_floor: f64,
    pub early_trouble_exile_prior_mult: f64,
    pub early_trouble_exile_q_bonus: f64,
    pub kimegao_combo_prior_floor: f64,
}

impl Default for ISMCTSConfigIR {
    fn default() -> Self {
        Self {
            num_simulations: 64,
            c_puct: 1.25,
            value_weight: 0.35,
            rollout_depth: 0,
            rollout_temperature: 0.0,
            score_scale: 1_000_000.0,
            max_steps_per_rollout: 200,
            prune_dominated_free_actions: true,
            free_action_prior_floor: 0.40,
            memory_exile_prior_floor: 0.22,
            early_trouble_exile_max_turn: 5,
            early_trouble_exile_prior_floor: 0.34,
            early_trouble_exile_prior_mult: 1.6,
            early_trouble_exile_q_bonus: 0.03,
            kimegao_combo_prior_floor: 0.45,
        }
    }
}

impl ISMCTSConfigIR {
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        serde_json::from_str(json_str)
            .map_err(|e| format!("Failed to parse ISMCTSConfigIR JSON: {e}"))
    }
}
