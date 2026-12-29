"""Standalone AST-driven headless battle simulator for Gakumas."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import json
import math
import random
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from demo.core.db import GakumasDB
from demo.core.rules import ceil_int, has_immediate_card_uses_gain
from demo.sim.p_item_dsl import parse_p_item_dsl
from demo.sim.plan_rules import (
    ANOMALY_RULES,
    COMMON_RULES,
    LOGIC_RULES,
    SENSE_RULES,
    BasePlanBattleRules,
    LogicBattleRules,
    get_plan_rules,
)


_safe_ceil = ceil_int


EOT_DECREMENT_FIELDS = (
    "goodImpressionTurns",
    "halfCostTurns",
    "doubleCostTurns",
    "goodConditionTurns",
    "perfectConditionTurns",
    "poorConditionTurns",
    "prideTurns",
    "doubleBuffCostTurns",
    "nullifyGenkiTurns",
    "noActiveTurns",
    "noMentalTurns",
    "noGoodConditionTurnsTurns",
    "noConcentrationTurns",
    "noGoodImpressionTurnsTurns",
    "noMotivationTurns",
    "uneaseTurns",
    "lockStanceTurns",
    "noFullPowerTurns",
    "noCardUseTurns",
)
DEBUFF_FIELDS_ORDER: Tuple[str, ...] = (
    "doubleCostTurns",
    "doubleBuffCostTurns",
    "costIncrease",
    "nullifyGenkiTurns",
    "noActiveTurns",
    "noMentalTurns",
    "noGoodConditionTurnsTurns",
    "noConcentrationTurns",
    "noGoodImpressionTurnsTurns",
    "noMotivationTurns",
    "uneaseTurns",
    "poorConditionTurns",
    "lockStanceTurns",
    "noFullPowerTurns",
    "noCardUseTurns",
)
DEBUFF_FIELDS = frozenset(DEBUFF_FIELDS_ORDER)
DEBUFF_SPECIAL_ACTIONS = frozenset({"setScoreDebuff", "decreaseFullPowerCharge"})
CONSUMABLE_BUFF_FIELDS = frozenset({
    "goodConditionTurns",
    "perfectConditionTurns",
    "concentration",
    "goodImpressionTurns",
    "motivation",
    "fullPowerCharge",
})
GROWABLE_FIELDS = frozenset({
    "genki",
    "goodConditionTurns",
    "perfectConditionTurns",
    "concentration",
    "goodImpressionTurns",
    "motivation",
    "fullPowerCharge",
    "halfCostTurns",
})
DIRECT_CHANGE_PHASES = frozenset({
    "processCard",
    "processCost",
    "cardMovedToHand",
    "cardMovedToHeld",
})
REACTIVE_CHANGE_PHASES = frozenset({
    "fullPowerChargeIncreased",
    "genkiIncreased",
    "staminaDecreased",
    "goodImpressionTurnsIncreased",
    "goodConditionTurnsIncreased",
    "concentrationIncreased",
    "motivationIncreased",
    "stanceChanged",
    "stanceValueChanged",
})
KNOWN_PHASE_NAMES = frozenset({
    "activeCardUsed",
    "afterActiveCardUsed",
    "afterCardUsed",
    "afterMentalCardUsed",
    "afterStartOfStage",
    "afterStartOfTurn",
    "beforeCardUsed",
    "beforeStartOfTurn",
    "buffCostConsumed",
    "cardUsed",
    "cardMovedToHand",
    "cardMovedToHeld",
    "cardRemoved",
    "concentrationIncreased",
    "endOfTurn",
    "everyTurn",
    "fullPowerChargeIncreased",
    "genkiIncreased",
    "goodConditionTurnsIncreased",
    "goodImpressionTurnsIncreased",
    "mentalCardUsed",
    "motivationIncreased",
    "prestage",
    "processCard",
    "processCost",
    "checkCost",
    "staminaDecreased",
    "stanceChanged",
    "stanceValueChanged",
    "startOfStage",
    "startOfTurn",
    "turn",
    "turnSkipped",
    "useDrink",
})
KNOWN_SOURCE_TYPES = frozenset({"default", "produce", "pIdol", "support", "drink"})
KNOWN_STANCE_NAMES = frozenset({
    "none",
    "preservation",
    "preservation2",
    "leisure",
    "strength",
    "strength2",
    "fullPower",
})


@dataclass
class TurnMultiplierSpec:
    """Single-turn stage attribute and score multiplier."""

    attribute: str
    multiplier: float


def _action_effect_name(action: Dict[str, Any]) -> Optional[str]:
    if not isinstance(action, dict):
        return None
    atype = action.get("type")
    if atype == "assignment":
        return str(action.get("lhs") or "") or None
    if atype == "call":
        cname = str(action.get("name") or "")
        if cname == "setStance":
            args = action.get("args") or []
            if args:
                arg0 = args[0]
                raw_s = str((arg0.get("name") or arg0.get("value") or "") if isinstance(arg0, dict) else arg0)
                return re.sub(r"\d", "", raw_s) or None
        return cname or None
    if atype == "identifier":
        return str(action.get("name") or "") or None
    return None


def _is_reduction_action(action: Dict[str, Any]) -> bool:
    if not isinstance(action, dict) or action.get("type") != "assignment":
        return False
    op = action.get("op")
    if op in ("-=", "/="):
        return True
    if op == "=":
        rhs = action.get("rhs")
        if isinstance(rhs, dict) and rhs.get("type") == "number":
            return float(rhs.get("value") or 0) == 0.0
        return rhs == 0
    return False


def _expr_has_full_power_condition(node: Any) -> bool:
    """Return True if a condition AST subtree explicitly requires Full Power (`isFullPower` or `stance == fullPower`)."""
    if isinstance(node, list):
        return any(_expr_has_full_power_condition(item) for item in node)
    if not isinstance(node, dict):
        return False
    ntype = node.get("type")
    if ntype == "identifier":
        return str(node.get("name") or "") == "isFullPower"
    if ntype == "comparison" and node.get("op") == "==":
        left = node.get("left") or {}
        right = node.get("right") or {}
        pair = {
            (left.get("type"), str(left.get("name") or "")),
            (right.get("type"), str(right.get("name") or "")),
        }
        if pair == {("identifier", "stance"), ("identifier", "fullPower")}:
            return True
    if ntype == "unary" and node.get("op") == "!":
        return False
    for key in ("conditions", "left", "right", "operand", "args"):
        if key in node and _expr_has_full_power_condition(node[key]):
            return True
    return False


def _collect_card_effect_names(parsed_effects: Dict[str, Any]) -> frozenset[str]:
    """Mirror CardManager.getCardEffects: walk parsed actions + nested effects, skipping reductions."""
    if not isinstance(parsed_effects, dict):
        return frozenset()
    names: set[str] = set()

    def _walk(entries: Any) -> None:
        if not isinstance(entries, list):
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for act in entry.get("actions") or ():
                if _is_reduction_action(act):
                    continue
                nm = _action_effect_name(act)
                if nm:
                    names.add(nm)
                    if nm == "leisure":
                        names.add("preservation")
            if entry.get("effects"):
                _walk(entry["effects"])

    def _walk_fp_extra(entries: Any) -> bool:
        if not isinstance(entries, list):
            return False
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for cond in entry.get("conditions") or ():
                if _ast_contains_identifier(cond, "cumulativeFullPowerCharge"):
                    return True
            for act in entry.get("actions") or ():
                if not isinstance(act, dict):
                    continue
                atype = act.get("type")
                if atype == "assignment":
                    if _ast_contains_identifier(act.get("rhs"), "cumulativeFullPowerCharge"):
                        return True
                elif atype == "call":
                    cname = str(act.get("name") or "")
                    if cname in ("setFullPowerEffectBuff", "setFullPowerChargeBuff"):
                        return True
                    for arg in act.get("args") or ():
                        if _ast_contains_identifier(arg, "cumulativeFullPowerCharge"):
                            return True
            if entry.get("effects") and _walk_fp_extra(entry["effects"]):
                return True
        return False

    _walk(parsed_effects.get("actions") or ())
    if "fullPowerCharge" not in names:
        if (
            _expr_has_full_power_condition(parsed_effects.get("conditions") or ())
            or _walk_fp_extra(parsed_effects.get("actions") or ())
            or _walk_fp_extra(parsed_effects.get("effects") or ())
        ):
            names.add("fullPowerCharge")
    return frozenset(names)


_MULTIPLICATIVE_SCALING_FIELDS = frozenset({
    "goodImpressionTurns",
    "motivation",
    "genki",
    "goodConditionTurns",
    "concentration",
})

_INCREASE_PHASE_TO_STAT: Dict[str, str] = {
    "goodImpressionTurnsIncreased": "goodImpressionTurns",
    "motivationIncreased": "motivation",
    "genkiIncreased": "genki",
    "goodConditionTurnsIncreased": "goodConditionTurns",
    "concentrationIncreased": "concentration",
}

_TRANSIENT_TRIGGER_IDENTIFIERS = frozenset({
    "isDirectEffect",
    "goodImpressionTurnsDelta",
    "motivationDelta",
    "genkiDelta",
    "goodConditionTurnsDelta",
    "concentrationDelta",
    "staminaDelta",
    "parentPhase",
    "usedCardId",
    "usedCardBaseId",
    "movedCardId",
    "movedCardBaseId",
    "effectCounter",
})


def _extract_immediate_card_uses_info(
    parsed_effects: Dict[str, Any],
    fallback_has_gain: bool,
) -> Tuple[bool, Tuple[Tuple[Any, ...], ...], bool]:
    """Return (unconditional_card_uses_gain, conditional_cu_cond_tuples, has_immediate_mult)."""
    raw_actions = parsed_effects.get("actions") if isinstance(parsed_effects, dict) else None
    if not isinstance(raw_actions, list) or not raw_actions:
        return bool(fallback_has_gain), (), False
    uncond_cu = False
    cond_cu: List[Tuple[Any, ...]] = []
    has_mult = False

    def _walk(entries: Any, inherited_conds: Tuple[Any, ...]) -> None:
        nonlocal uncond_cu, has_mult
        if not isinstance(entries, list):
            return
        for blk in entries:
            if not isinstance(blk, dict) or blk.get("phase"):
                continue
            blk_conds = inherited_conds + tuple(blk.get("conditions") or ())
            for act in (blk.get("actions") or ()):
                if not isinstance(act, dict) or act.get("type") != "assignment":
                    continue
                lhs = act.get("lhs")
                op = act.get("op")
                if lhs == "cardUsesRemaining" and op == "+=":
                    if blk_conds:
                        cond_cu.append(blk_conds)
                    else:
                        uncond_cu = True
                elif op == "*=" and lhs in _MULTIPLICATIVE_SCALING_FIELDS:
                    has_mult = True
            if blk.get("effects"):
                _walk(blk.get("effects"), blk_conds)

    _walk(raw_actions, ())
    return uncond_cu, tuple(cond_cu), has_mult


def _has_immediate_exchange_hand(parsed_effects: Dict[str, Any], dsl_actions: str) -> bool:
    """Return True if a card's immediate (non-delayed) actions execute `exchangeHand`."""
    raw_actions = parsed_effects.get("actions") if isinstance(parsed_effects, dict) else None
    if isinstance(raw_actions, list) and raw_actions:
        def _walk(entries: Any) -> bool:
            if not isinstance(entries, list):
                return False
            for blk in entries:
                if not isinstance(blk, dict) or blk.get("phase"):
                    continue
                for act in (blk.get("actions") or ()):
                    if isinstance(act, dict) and act.get("name") == "exchangeHand":
                        return True
                if blk.get("effects") and _walk(blk["effects"]):
                    return True
            return False

        return _walk(raw_actions)
    return "exchangeHand" in (dsl_actions or "")


def _flatten_and_conditions(conds: Any) -> List[Dict[str, Any]]:
    """Flatten top-level conjunction (`&`) AST nodes into atomic condition nodes."""
    out: List[Dict[str, Any]] = []

    def _rec(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") in ("binary", "logical") and node.get("op") in ("&", "&&", "and"):
            _rec(node.get("left"))
            _rec(node.get("right"))
        else:
            out.append(node)

    for c in (conds or ()):
        _rec(c)
    return out


def _collect_expr_identifiers(node: Any) -> set[str]:
    """Collect all identifier names referenced anywhere in an expression/condition AST."""
    names: set[str] = set()

    def _rec(cur: Any) -> None:
        if not isinstance(cur, dict):
            return
        if cur.get("type") == "identifier":
            nm = cur.get("name")
            if nm:
                names.add(str(nm))
            return
        for k in ("left", "right", "operand", "arg"):
            if k in cur:
                _rec(cur[k])
        for a in (cur.get("args") or ()):
            _rec(a)

    _rec(node)
    return names


def _count_direct_action_lhs(clauses: Any, target_lhs: str) -> int:
    """Count direct (non-`at:` phase, non-`target:` growth) `target_lhs += ...` actions in parsed card actions."""
    if not isinstance(clauses, list):
        return 0
    cnt = 0
    for blk in clauses:
        if not isinstance(blk, dict):
            continue
        if blk.get("phase") or blk.get("targets"):
            continue
        for act in blk.get("actions") or ():
            if (
                isinstance(act, dict)
                and act.get("type") == "assignment"
                and act.get("lhs") == target_lhs
                and act.get("op") == "+="
            ):
                cnt += 1
        if blk.get("effects"):
            cnt += _count_direct_action_lhs(blk["effects"], target_lhs)
    return cnt


def _count_unconditional_extra_turns(parsed_effects: Dict[str, Any], dsl_actions: str = "") -> int:
    """Count literal unconditional top-level `turnsRemaining += k` in a card or drink's actions."""
    raw_actions = (parsed_effects or {}).get("actions") if isinstance(parsed_effects, dict) else None
    if isinstance(raw_actions, list) and raw_actions:
        total = 0
        for blk in raw_actions:
            if not isinstance(blk, dict):
                continue
            if blk.get("phase") or blk.get("targets") or blk.get("conditions"):
                continue
            for act in blk.get("actions") or ():
                if (
                    isinstance(act, dict)
                    and act.get("type") == "assignment"
                    and act.get("lhs") == "turnsRemaining"
                    and act.get("op") == "+="
                ):
                    rhs = act.get("rhs")
                    amt = (
                        int(float(rhs.get("value", 1)))
                        if isinstance(rhs, dict) and rhs.get("type") == "number"
                        else 1
                    )
                    total += max(0, amt)
        return total
    if dsl_actions and "turnsRemaining+=" in dsl_actions.replace(" ", ""):
        stripped = re.sub(r"\b(?:at|if)\s*:[^;{]*\{[^}]*\}", "", dsl_actions, flags=re.IGNORECASE)
        return sum(max(0, int(m)) for m in re.findall(r"\bturnsRemaining\s*\+=\s*(\d+)", stripped))
    return 0


def _has_direct_genki_score_scaling(parsed_effects: Dict[str, Any], dsl_actions: str = "") -> bool:
    """Return True if a card has an immediate `score += ...genki...` action."""
    raw_actions = (parsed_effects or {}).get("actions") if isinstance(parsed_effects, dict) else None
    if isinstance(raw_actions, list) and raw_actions:
        def _walk(clauses: Any) -> bool:
            if not isinstance(clauses, list):
                return False
            for blk in clauses:
                if not isinstance(blk, dict) or blk.get("phase") or blk.get("targets"):
                    continue
                for act in blk.get("actions") or ():
                    if (
                        isinstance(act, dict)
                        and act.get("type") == "assignment"
                        and act.get("lhs") == "score"
                        and act.get("op") == "+="
                        and _ast_contains_identifier(act.get("rhs"), "genki")
                    ):
                        return True
                if blk.get("effects") and _walk(blk["effects"]):
                    return True
            return False

        return _walk(raw_actions)
    if dsl_actions:
        stripped = re.sub(r"\bat\s*:[^;{]*\{[^}]*\}", "", dsl_actions, flags=re.IGNORECASE)
        return bool(re.search(r"\bscore\s*\+=\s*[^;]*\bgenki\b", stripped))
    return False


@dataclass
class CardConfig:
    """Deck card configuration with optional H.I.F memory/custom battle hooks."""

    card_id: int
    name: str
    base_id: int
    upgraded_id: Optional[int]
    card_type: str
    rarity: str
    upgraded: bool
    limit_count: Optional[int]
    force_initial_hand: bool
    p_idol_id: Optional[int]
    is_signature: bool
    dsl_conditions: str = ""
    dsl_cost: str = ""
    dsl_actions: str = ""
    dsl_effects: str = ""
    parsed_effects: Dict[str, Any] = field(default_factory=dict)
    exiles_trouble_on_play: bool = False
    free_extra_use_first_play: bool = False
    memory_extra_use_limit: int = 0
    memory_draw_on_play: int = 0
    customizations: Dict[int, int] = field(default_factory=dict)
    custom_modifiers: Dict[str, Any] = field(default_factory=dict)
    source_type: str = "produce"
    _conditions: Tuple[Any, ...] = field(init=False, repr=False, compare=False)
    _static_cost: Optional[Tuple[str, int]] = field(init=False, repr=False, compare=False)
    _is_motivation_gainer: bool = field(init=False, repr=False, compare=False)
    _has_motivation_cost: bool = field(init=False, repr=False, compare=False)
    _has_card_uses_gain: bool = field(init=False, repr=False, compare=False)
    _has_unconditional_card_uses_gain: bool = field(init=False, repr=False, compare=False)
    _cond_card_uses_blocks: Tuple[Tuple[Any, ...], ...] = field(init=False, repr=False, compare=False)
    _has_immediate_multiplicative_scaling: bool = field(init=False, repr=False, compare=False)
    _has_exchange_hand: bool = field(init=False, repr=False, compare=False)
    _exiles_deck_or_discard_trouble_dsl: bool = field(init=False, repr=False, compare=False)
    _trouble_synergy_min_count: int = field(init=False, repr=False, compare=False)
    _effect_names: frozenset[str] = field(init=False, repr=False, compare=False)
    _direct_score_hits: int = field(init=False, repr=False, compare=False)
    _has_score_action: bool = field(init=False, repr=False, compare=False)
    _direct_genki_hits: int = field(init=False, repr=False, compare=False)
    _has_genki_action: bool = field(init=False, repr=False, compare=False)
    _unconditional_extra_turns: int = field(init=False, repr=False, compare=False)
    _has_genki_score_scaling: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pe = self.parsed_effects if isinstance(self.parsed_effects, dict) else {}
        self._effect_names = _collect_card_effect_names(pe)
        self._direct_score_hits = _count_direct_action_lhs(pe.get("actions"), "score")
        self._has_score_action = self._direct_score_hits > 0
        self._direct_genki_hits = _count_direct_action_lhs(pe.get("actions"), "genki")
        self._has_genki_action = self._direct_genki_hits > 0
        self._unconditional_extra_turns = _count_unconditional_extra_turns(pe, self.dsl_actions)
        self._has_genki_score_scaling = _has_direct_genki_score_scaling(pe, self.dsl_actions)
        self._conditions = tuple(pe.get("conditions") or ())
        cost_clauses = pe.get("cost") or ()
        act_list = cost_clauses[0].get("actions") or () if cost_clauses else ()
        if not cost_clauses or not act_list:
            self._static_cost = ("__none__", 0)
        else:
            act = act_list[0]
            lhs = str(act.get("lhs") or "cost")
            rhs = act.get("rhs", 0)
            if isinstance(rhs, (int, float)):
                self._static_cost = (lhs, int(float(rhs)))
            elif isinstance(rhs, dict) and rhs.get("type") == "number":
                self._static_cost = (lhs, int(float(rhs.get("value") or 0)))
            else:
                self._static_cost = None
        dsl_txt = self.dsl_actions or ""
        self._is_motivation_gainer = ("motivation+=" in dsl_txt) or ("motivation" in self._effect_names)
        self._has_motivation_cost = (self._static_cost is None) or (self._static_cost[0] == "motivation")
        self._has_card_uses_gain = has_immediate_card_uses_gain(dsl_txt, pe)
        (
            self._has_unconditional_card_uses_gain,
            self._cond_card_uses_blocks,
            self._has_immediate_multiplicative_scaling,
        ) = _extract_immediate_card_uses_info(pe, self._has_card_uses_gain)
        self._has_exchange_hand = _has_immediate_exchange_hand(pe, dsl_txt)
        m_rem = re.search(r"removeRandom\s*\[([^\]]*)\]", dsl_txt, flags=re.IGNORECASE)
        rem_tgt = m_rem.group(1) if m_rem else ""
        self._exiles_deck_or_discard_trouble_dsl = bool(
            m_rem
            and re.search(r"\btrouble\b", rem_tgt, flags=re.IGNORECASE)
            and (
                re.search(r"\b(deck|discarded)\b", rem_tgt, flags=re.IGNORECASE)
                or not re.search(r"\bhand\b", rem_tgt, flags=re.IGNORECASE)
            )
        )
        max_tr_need = 0
        for m_tc in re.finditer(r"countCards\[([^\]]+)\]\s*>=\s*(\d+)", f"{dsl_txt}\n{self.dsl_effects or ''}"):
            tgt_inside = m_tc.group(1)
            if "!removed" in tgt_inside and re.search(r"\b(?:T|trouble)\b", tgt_inside):
                max_tr_need = max(max_tr_need, int(m_tc.group(2)))
        self._trouble_synergy_min_count = max_tr_need


@dataclass
class DrinkConfig:
    """Held P-drink configuration loaded from SQLite."""

    drink_id: int
    name: str
    rarity: str
    description: str
    dsl_actions: str = ""
    parsed_effects: Dict[str, Any] = field(default_factory=dict)
    _unconditional_extra_turns: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._unconditional_extra_turns = _count_unconditional_extra_turns(self.parsed_effects, self.dsl_actions)


@dataclass
class PItemConfig:
    """Equipped P-item passive configuration (stage battle or produce-phase)."""

    item_id: int
    name: str
    rarity: str = "SSR"
    mode: str = "stage"  # "stage" (战中触发) or "produce" (培育期/入场前生效)
    source_type: str = "support"
    description: str = ""
    dsl_effects: str = ""
    trigger_every_n_direct_gi: int = 0
    grant_extra_gi_eot_triggers: int = 0
    grant_extra_gi_eot_ttl: int = 0
    grant_gi_effect_buff: float = 0.0
    grant_gi_effect_ttl: Optional[int] = None
    stamina_cost_on_trigger: int = 0
    trigger_on_nth_card_in_turn: int = 0
    grant_indirect_gi: int = 0
    grant_perm_gi_effect_buff: float = 0.0
    pad_deck_to_min_cards: int = 0
    max_triggers: Optional[int] = None
    trigger_every_n_gc_cards: int = 0
    require_min_gc: int = 0
    grant_perfect_condition: int = 0
    grant_card_uses: int = 0
    grant_draw_cards: int = 0
    trigger_attr_turn: str = ""
    grant_genki: int = 0
    trigger_turns_remaining_lte: int = 0
    move_random_ssr_to_hand: int = 0
    grant_conc_pct_of_gc: float = 0.0
    trigger_every_n_turns_eot: int = 0
    genki_to_score_mult: float = 0.0
    clear_genki_on_trigger: bool = False
    grant_next_turn_draw: int = 0
    trigger_every_n_direct_mot: int = 0
    grant_genki_mot_mult: float = 1.0
    trigger_start_of_turn_rem_eq: int = 0
    grant_genki_pct_of_consumed: float = 0.0
    grant_extra_turns: int = 0
    grant_fixed_stamina: int = 0
    lose_gi_on_trigger: int = 0
    trigger_every_n_active_cards: int = 0
    require_min_gi: int = 0
    start_of_stage_genki: int = 0
    start_of_stage_motivation: int = 0
    start_of_stage_lose_stamina_pct: float = 0.0
    trigger_on_buff_cost_consumed: bool = False
    heal_fixed_stamina_pct: float = 0.0
    after_start_of_stage_metamorphosis: bool = False
    after_start_of_stage_conc: int = 0
    after_start_of_stage_gc: int = 0
    after_start_of_stage_score_debuff: float = 0.0
    after_start_of_stage_score_debuff_ttl: int = 0
    trigger_eot_turns_rem_lte: int = 0
    grant_eot_score: float = 0.0
    trigger_every_n_mental_cards: int = 0
    require_min_conc: int = 0
    grant_indirect_conc: int = 0
    grant_conc_effect_buff: float = 0.0
    grant_conc_effect_ttl: Optional[int] = None
    trigger_on_pidol_card_min_stamina_pct: float = 0.0
    grant_cost_reduction: int = 0
    trigger_after_mental_card: bool = False
    grant_mental_double_card_effect_ttl: int = 0
    start_of_stage_score_debuff: float = 0.0
    start_of_stage_score_debuff_ttl: int = 0
    turn_milestone_triggers: Tuple[Tuple[int, int, int, int], ...] = ()
    trigger_every_n_effect_cards: int = 0
    trigger_effect_card_name: str = ""
    grant_conc_per_removed: float = 0.0
    trigger_on_direct_gc_delta_min: int = 0
    grant_gc_pct_of_conc: float = 0.0
    divide_conc_on_trigger: float = 0.0
    lose_gc_on_trigger: int = 0
    require_min_mot: int = 0
    grant_indirect_mot: int = 0
    trigger_after_start_of_turn_min_mot: int = 0
    multiply_mot_on_trigger: float = 0.0
    trigger_after_effect_card_name: str = ""
    grant_gi_pct_of_genki: float = 0.0
    gi_to_score_mult: float = 0.0
    trigger_on_direct_mot_min_genki: int = 0
    trigger_start_of_turn_min_gi: int = 0
    grant_score_debuff: float = 0.0
    grant_score_debuff_ttl: int = 0
    grant_mental_card_used_mot: int = 0
    grant_mental_card_used_mot_limit: int = 0
    grant_gi_gain_buff: float = 0.0
    grant_gi_gain_buff_ttl: int = 0


_P_ITEM_GENERIC_FIELDS = frozenset({
    "item_id",
    "name",
    "rarity",
    "mode",
    "source_type",
    "description",
    "dsl_effects",
    "max_triggers",
})
_P_ITEM_HARDCODED_DEFAULTS: Optional[Tuple[Tuple[str, Any], ...]] = None


def _p_item_uses_hardcoded_handler(it: PItemConfig) -> bool:
    """Return True if a PItemConfig uses legacy hardcoded handler fields rather than generic DSL execution."""
    global _P_ITEM_HARDCODED_DEFAULTS
    if _P_ITEM_HARDCODED_DEFAULTS is None:
        from dataclasses import fields as _dc_fields

        _P_ITEM_HARDCODED_DEFAULTS = tuple(
            (f.name, f.default)
            for f in _dc_fields(PItemConfig)
            if f.name not in _P_ITEM_GENERIC_FIELDS
        )
    return any(getattr(it, fname) != dflt for fname, dflt in _P_ITEM_HARDCODED_DEFAULTS)


def generate_stage_turn_schedule(
    rng: random.Random,
    *,
    attr_multipliers: Tuple[Tuple[str, float], Tuple[str, float], Tuple[str, float]] = (
        ("Vo", 40.0),
        ("Vi", 35.0),
        ("Da", 20.0),
    ),
    counts: Tuple[int, int, int] = (6, 3, 3),
    no_top_on_penultimate_two: bool = True,
) -> List[TurnMultiplierSpec]:
    """Generate a randomized stage turn schedule matching idol stat hierarchy & constraints."""
    paired = sorted(zip(attr_multipliers, counts), key=lambda item: item[0][1], reverse=True)
    (top_attr, top_mult), top_cnt = paired[0]

    non_top: List[TurnMultiplierSpec] = []
    for (attr, mult), cnt in paired[1:]:
        non_top.extend(TurnMultiplierSpec(attr, mult) for _ in range(cnt))
    rng.shuffle(non_top)

    last_turn = TurnMultiplierSpec(top_attr, top_mult)
    rem_top = [TurnMultiplierSpec(top_attr, top_mult) for _ in range(max(0, top_cnt - 1))]

    if no_top_on_penultimate_two and len(non_top) >= 2:
        penultimate = non_top[:2]
        prefix = rem_top + non_top[2:]
        rng.shuffle(prefix)
        return prefix + penultimate + [last_turn]

    prefix = rem_top + non_top
    rng.shuffle(prefix)
    return prefix + [last_turn]


def _actions_grant_double_card_effect(
    actions: Optional[List[Dict[str, Any]]],
    effects: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """Return True if trigger actions or nested effect blocks add doubleCardEffectCards."""
    for act in actions or ():
        if act.get("type") == "assignment" and act.get("lhs") == "doubleCardEffectCards" and act.get("op") == "+=":
            return True
        if act.get("actions") and _actions_grant_double_card_effect(act.get("actions")):
            return True
    for eff in effects or ():
        if _actions_grant_double_card_effect(eff.get("actions"), eff.get("effects")):
            return True
    return False


@dataclass
class BattleConfig:
    """Complete pre-battle configuration for headless simulation."""

    scenario_id: str
    stage_name: str
    p_idol_id: int
    idol_name: str
    plan: str
    idol_stats: Dict[str, int]
    initial_stamina: int
    max_stamina: int
    initial_genki: int = 0
    initial_good_impression: int = 0
    initial_motivation: int = 0
    initial_good_condition: int = 0
    initial_perfect_condition: int = 0
    initial_concentration: int = 0
    initial_full_power_charge: int = 0
    initial_score_buff: float = 0.0
    initial_card_score_growth: int = 0
    total_turns: int = 12
    turn_schedule: List[TurnMultiplierSpec] = field(default_factory=list)
    randomize_turn_schedule: bool = False
    turn_schedule_attr_multipliers: Tuple[Tuple[str, float], Tuple[str, float], Tuple[str, float]] = (
        ("Vo", 40.0),
        ("Vi", 35.0),
        ("Da", 20.0),
    )
    turn_schedule_counts: Tuple[int, int, int] = (6, 3, 3)
    deck: List[CardConfig] = field(default_factory=list)
    drinks: List[DrinkConfig] = field(default_factory=list)
    p_items: List[PItemConfig] = field(default_factory=list)
    skip_start_of_stage_stat_items: bool = False
    extra_notes: List[str] = field(default_factory=list)


@dataclass
class CardInstance:
    """Runtime card instance tracked across hand/draw/discard/exhaust."""

    uid: int
    cfg: CardConfig
    growth: Dict[str, float] = field(default_factory=dict)


@dataclass
class ActiveTrigger:
    """Dynamic or passive phased listener registered in battle."""

    owner_name: str
    owner_uid: int
    phase: str
    conditions: List[Dict[str, Any]]
    actions: List[Dict[str, Any]]
    effects: List[Dict[str, Any]] = field(default_factory=list)
    targets: List[Any] = field(default_factory=list)
    limit: Optional[int] = None
    ttl: Optional[int] = None
    delay: Optional[int] = None
    triggers_count: int = 0
    effect_counter: int = 0
    turn_counter: int = 0
    is_passive_card_effect: bool = False
    is_from_exhaust_check: bool = False
    is_card_reservation: bool = False
    grants_double_card_effect: bool = False
    counter_key: Optional[int] = None
    p_item_id: Optional[int] = None
    group: int = 0


@dataclass
class ConditionSnapshot:
    """Shallow pre-phase/pre-action state snapshot for condition evaluation."""

    buffs: Dict[str, int]
    stamina: int
    genki: int
    score: int
    turns_elapsed: int
    turns_remaining: int
    turn_cards_used: int
    cards_used: int
    active_cards_used: int
    card_effect_counters: Dict[int, int]
    card_turn_counters: Dict[int, int]
    zone_uids: Dict[str, set[int]]
    card_rarity: str
    card_type: str
    used_card_id: int
    used_card_base_id: int
    moved_card_id: int
    moved_card_base_id: int
    last_used_card_type: str
    is_direct_effect: bool
    consumed_genki: int = 0
    consumed_stamina: int = 0
    consumed_good_impression_turns: int = 0
    good_condition_turns_delta: int = 0
    concentration_delta: int = 0
    good_impression_turns_delta: int = 0
    motivation_delta: int = 0
    genki_delta: int = 0
    stamina_delta: int = 0
    parent_phase: str = ""
    card_source_type: str = ""
    used_card_effect_names: frozenset[str] = frozenset()
    stance: str = "none"
    prev_stance: str = "none"
    enthusiasm: int = 0
    cumulative_full_power_charge: int = 0
    strength_times: int = 0
    preservation_times: int = 0
    full_power_times: int = 0
    stance_changed_by_direct_effect_times: int = 0


@dataclass
class BattleResult:
    """Structured outcome and trace of a single headless simulation."""

    seed: int
    final_score: int
    turns_played: int
    final_stamina: int
    max_stamina: int
    final_genki: int
    final_good_impression: int
    final_motivation: int
    final_gi_effect_buff: float
    exhaust_count: int
    reshuffle_count: int
    cards_played: List[str]
    drinks_used: List[str]
    exhausted_names: List[str]
    turn_logs: List[str]
    zone_counts: Dict[str, int]
    p_item_activations: Dict[str, int] = field(default_factory=dict)
    memory_triggers: List[str] = field(default_factory=list)
    turn_schedule: List[str] = field(default_factory=list)
    final_consumed_genki: int = 0


_GROWTH_VAR_TO_ACTION_LHS: Dict[str, str] = {
    "g.score": "score",
    "g.genki": "genki",
    "g.goodImpressionTurns": "goodImpressionTurns",
    "g.motivation": "motivation",
    "g.goodConditionTurns": "goodConditionTurns",
    "g.perfectConditionTurns": "perfectConditionTurns",
    "g.concentration": "concentration",
    "g.fullPowerCharge": "fullPowerCharge",
    "g.halfCostTurns": "halfCostTurns",
}

_SCALE_VAR_TO_NAME: Dict[str, str] = {
    "g.scoreByGoodImpressionTurns": "goodImpressionTurns",
    "g.scoreByMotivation": "motivation",
    "g.scoreByGenki": "genki",
}


def _card_can_apply_growth(cfg: CardConfig, growth_lhs: str) -> bool:
    """Return True if `growth_lhs` is eligible to take effect on `cfg`.

    - `g.score` / `g.scoreTimes` / `g.scoreBy*` only apply when the card already has a direct `score += ...` action.
    - `g.genki` only applies when the card already has a direct `genki += ...` action (NOT `fixedGenki`).
    - All other growth fields (cost/typedCost/staminaCost/buffs/stanceLevel) keep existing behavior.
    """
    if growth_lhs in ("g.score", "g.scoreTimes") or growth_lhs in _SCALE_VAR_TO_NAME:
        return bool(cfg._has_score_action)
    if growth_lhs == "g.genki":
        return bool(cfg._has_genki_action)
    return True


def _reduce_cost_ast(
    cost_clauses: List[Dict[str, Any]],
    delta: float,
    *,
    cost_only: Optional[bool],
    stamina_only: bool = False,
) -> None:
    """Reduce matching card cost AST clause(s) in-place by `delta` (clamped >= 0)."""
    if delta <= 0:
        return
    for clause in cost_clauses:
        for act in clause.get("actions") or ():
            if not isinstance(act, dict) or act.get("type") != "assignment":
                continue
            lhs = str(act.get("lhs") or "cost")
            if stamina_only:
                if lhs != "stamina":
                    continue
            elif cost_only is True and lhs != "cost":
                continue
            elif cost_only is False and lhs == "cost":
                continue
            rhs = act.get("rhs")
            if isinstance(rhs, dict) and rhs.get("type") == "number":
                cur_val = float(rhs.get("value") or 0)
                new_val = max(0, cur_val - float(delta))
                rhs["value"] = int(new_val) if abs(new_val - round(new_val)) < 1e-9 else round(new_val, 4)
                return


def _ast_contains_identifier(node: Any, identifier_name: str) -> bool:
    """Return True if an expression AST subtree references `identifier_name`."""
    if not isinstance(node, dict):
        return False
    ntype = node.get("type")
    if ntype == "identifier":
        return str(node.get("name") or "") == identifier_name
    if ntype in ("binary", "comparison"):
        return _ast_contains_identifier(node.get("left"), identifier_name) or _ast_contains_identifier(
            node.get("right"), identifier_name
        )
    if ntype == "unary":
        return _ast_contains_identifier(node.get("operand"), identifier_name)
    if ntype == "call":
        return any(_ast_contains_identifier(a, identifier_name) for a in (node.get("args") or ()))
    return False


def _bump_action_lhs_ast(
    action_clauses: List[Dict[str, Any]],
    target_lhs: str,
    delta: float,
    *,
    append_if_missing: bool = True,
) -> None:
    """Increment all existing direct `target_lhs += ...` AST assignments (optionally append if none exist)."""
    if delta == 0:
        return
    num_val = int(delta) if abs(delta - round(delta)) < 1e-9 else round(float(delta), 4)
    bumped = False

    def _walk_bump(clauses: List[Dict[str, Any]]) -> None:
        nonlocal bumped
        for blk in clauses:
            if not isinstance(blk, dict) or blk.get("phase") or blk.get("targets"):
                continue
            for act in blk.get("actions") or ():
                if not isinstance(act, dict) or act.get("type") != "assignment":
                    continue
                if act.get("lhs") != target_lhs or act.get("op") != "+=":
                    continue
                rhs = act.get("rhs")
                if isinstance(rhs, dict) and rhs.get("type") == "number":
                    new_val = float(rhs.get("value") or 0) + float(delta)
                    rhs["value"] = int(new_val) if abs(new_val - round(new_val)) < 1e-9 else round(new_val, 4)
                    bumped = True
                elif isinstance(rhs, dict):
                    act["rhs"] = {
                        "type": "binary",
                        "op": "+",
                        "left": copy.deepcopy(rhs),
                        "right": {"type": "number", "value": num_val},
                    }
                    bumped = True
            if blk.get("effects"):
                _walk_bump(blk["effects"])

    _walk_bump(action_clauses)
    if bumped or not append_if_missing:
        return

    action_clauses.append(
        {
            "actions": [
                {
                    "type": "assignment",
                    "lhs": target_lhs,
                    "op": "+=",
                    "rhs": {"type": "number", "value": num_val},
                }
            ]
        }
    )


def _bump_score_multiplier_ast(
    action_clauses: List[Dict[str, Any]],
    scale_var: str,
    delta: float,
    *,
    append_if_missing: bool = True,
) -> None:
    """Increase all direct `score += <scale_var> * K` multiplier constants by `delta` (optionally append)."""
    if delta == 0:
        return
    bumped = False

    def _walk_scale(clauses: List[Dict[str, Any]]) -> None:
        nonlocal bumped
        for blk in clauses:
            if not isinstance(blk, dict) or blk.get("phase") or blk.get("targets"):
                continue
            for act in blk.get("actions") or ():
                if not isinstance(act, dict) or act.get("type") != "assignment" or act.get("lhs") != "score":
                    continue
                rhs = act.get("rhs")
                if not isinstance(rhs, dict):
                    continue
                if rhs.get("type") == "identifier" and rhs.get("name") == scale_var:
                    act["rhs"] = {
                        "type": "binary",
                        "op": "*",
                        "left": {"type": "identifier", "name": scale_var},
                        "right": {"type": "number", "value": round(1.0 + float(delta), 4)},
                    }
                    bumped = True
                elif rhs.get("type") == "binary" and rhs.get("op") == "*":
                    left = rhs.get("left") or {}
                    right = rhs.get("right") or {}
                    if left.get("type") == "identifier" and left.get("name") == scale_var and right.get("type") == "number":
                        right["value"] = round(float(right.get("value") or 0) + float(delta), 4)
                        bumped = True
                    elif right.get("type") == "identifier" and right.get("name") == scale_var and left.get("type") == "number":
                        left["value"] = round(float(left.get("value") or 0) + float(delta), 4)
                        bumped = True
            if blk.get("effects"):
                _walk_scale(blk["effects"])

    _walk_scale(action_clauses)
    if bumped or not append_if_missing:
        return

    action_clauses.append(
        {
            "actions": [
                {
                    "type": "assignment",
                    "lhs": "score",
                    "op": "+=",
                    "rhs": {
                        "type": "binary",
                        "op": "*",
                        "left": {"type": "identifier", "name": scale_var},
                        "right": {"type": "number", "value": round(float(delta), 4)},
                    },
                }
            ]
        }
    )


def _bump_score_times_ast(action_clauses: List[Dict[str, Any]], extra_times: int) -> None:
    """Duplicate primary direct `score += ...` action `extra_times` times to model `scoreTimes+=N`."""
    if extra_times <= 0:
        return

    def _walk_times(clauses: Any) -> bool:
        if not isinstance(clauses, list):
            return False
        for blk in clauses:
            if not isinstance(blk, dict) or blk.get("phase") or blk.get("targets"):
                continue
            acts = blk.get("actions")
            if isinstance(acts, list):
                for idx, act in enumerate(acts):
                    if (
                        isinstance(act, dict)
                        and act.get("type") == "assignment"
                        and act.get("lhs") == "score"
                        and act.get("op") == "+="
                    ):
                        for _ in range(extra_times):
                            acts.insert(idx + 1, copy.deepcopy(act))
                        return True
            if blk.get("effects") and _walk_times(blk["effects"]):
                return True
        return False

    _walk_times(action_clauses)


def _apply_patch_entry(
    parsed: Dict[str, Any],
    sec: str,
    entry: Dict[str, Any],
    dsl_actions: str,
) -> str:
    """Apply a single customization condition/action/effect patch entry onto `parsed`."""
    op = entry.get("op")
    if op == "patch":
        anchor = entry.get("anchor")
        delta = entry.get("delta")
        if anchor and isinstance(delta, dict):
            for idx, existing in enumerate(parsed.get(sec) or ()):
                if isinstance(existing, dict) and existing.get("anchor") == anchor:
                    updated = copy.deepcopy(existing)
                    updated.update(copy.deepcopy(delta))
                    parsed[sec][idx] = updated
                    break
        return dsl_actions

    if op != "append":
        return dsl_actions
    eff = entry.get("effect")
    if not isinstance(eff, dict):
        return dsl_actions

    if sec == "effects" and eff.get("phase") == "prestage":
        for act in eff.get("actions") or ():
            if not isinstance(act, dict) or act.get("type") != "assignment":
                continue
            lhs = str(act.get("lhs") or "")
            rhs = act.get("rhs")
            if not (isinstance(rhs, dict) and rhs.get("type") == "number"):
                continue
            val = float(rhs.get("value") or 0)
            if lhs == "g.cost":
                _reduce_cost_ast(parsed.setdefault("cost", []), val, cost_only=True)
            elif lhs == "g.staminaCost":
                _reduce_cost_ast(parsed.setdefault("cost", []), val, cost_only=False, stamina_only=True)
            elif lhs == "g.typedCost":
                _reduce_cost_ast(parsed.setdefault("cost", []), val, cost_only=False)
            elif lhs in _GROWTH_VAR_TO_ACTION_LHS:
                _bump_action_lhs_ast(
                    parsed.setdefault("actions", []),
                    _GROWTH_VAR_TO_ACTION_LHS[lhs],
                    val,
                    append_if_missing=False,
                )
            elif lhs in _SCALE_VAR_TO_NAME:
                _bump_score_multiplier_ast(
                    parsed.setdefault("actions", []),
                    _SCALE_VAR_TO_NAME[lhs],
                    val,
                    append_if_missing=False,
                )
            elif lhs == "g.scoreTimes":
                _bump_score_times_ast(parsed.setdefault("actions", []), int(round(val)))
            elif lhs == "g.stanceLevel" and val >= 1:
                def _upgrade_stance_ast(blocks: Any) -> None:
                    if not isinstance(blocks, list):
                        return
                    for blk in blocks:
                        if not isinstance(blk, dict):
                            continue
                        for a in blk.get("actions") or ():
                            if isinstance(a, dict) and a.get("type") == "call" and a.get("name") == "setStance":
                                a_args = a.get("args") or []
                                if a_args and isinstance(a_args[0], dict):
                                    nm = str(a_args[0].get("name") or "")
                                    if nm == "strength":
                                        a_args[0]["name"] = "strength2"
                                    elif nm == "preservation":
                                        a_args[0]["name"] = "preservation2"
                        if blk.get("effects"):
                            _upgrade_stance_ast(blk["effects"])
                _upgrade_stance_ast(parsed.get("actions") or [])
                _upgrade_stance_ast(parsed.get("effects") or [])
        return dsl_actions

    parsed.setdefault(sec, []).append(copy.deepcopy(eff))
    if sec == "actions":
        for act in eff.get("actions") or ():
            if isinstance(act, dict) and act.get("lhs") == "cardUsesRemaining" and "cardUsesRemaining+=" not in dsl_actions:
                dsl_actions = f"{dsl_actions}; cardUsesRemaining+=1".strip("; ")
    return dsl_actions


def apply_card_customizations(
    parsed_effects: Dict[str, Any],
    *,
    force_initial_hand: bool,
    limit_count: Optional[int],
    dsl_actions: str,
    db: GakumasDB,
    customization_levels: Optional[Dict[Any, Any]] = None,
    custom_modifiers: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], bool, Optional[int], str]:
    """Apply official DB customizations and manual extra enhancements onto a card's cloned AST."""
    parsed = copy.deepcopy(parsed_effects) if isinstance(parsed_effects, dict) else {}
    fih = bool(force_initial_hand)
    lim = limit_count
    eff_dsl = str(dsl_actions or "")

    for raw_cid, raw_lv in sorted((customization_levels or {}).items(), key=lambda kv: int(kv[0])):
        try:
            cust_id = int(raw_cid)
            lv = int(raw_lv or 0)
        except (TypeError, ValueError):
            continue
        if lv <= 0 or cust_id <= 0:
            continue
        crow = db.get_customization_by_id(cust_id) if hasattr(db, "get_customization_by_id") else None
        if not crow:
            continue
        if crow.get("force_initial_hand") == 1:
            fih = True
        if crow.get("limit_count") == 0:
            lim = None
        if "cardUsesRemaining+=" in str(crow.get("dsl_actions") or "") and "cardUsesRemaining+=" not in eff_dsl:
            eff_dsl = f"{eff_dsl}; cardUsesRemaining+=1".strip("; ")
        try:
            patches = json.loads(crow.get("parsed_patches_json") or "{}")
        except Exception:
            patches = {}
        for sec in ("conditions", "cost", "actions", "effects"):
            for entry in patches.get(sec) or ():
                if not isinstance(entry, dict):
                    continue
                entry_lv = entry.get("level")
                if entry_lv is not None and int(entry_lv) != lv:
                    continue
                eff_dsl = _apply_patch_entry(parsed, sec, entry, eff_dsl)

    mods = custom_modifiers if isinstance(custom_modifiers, dict) else {}
    if mods.get("force_initial_hand"):
        fih = True
    if mods.get("remove_limit"):
        lim = None
    cost_red = int(mods.get("cost_reduction") or 0)
    if cost_red > 0:
        _reduce_cost_ast(parsed.setdefault("cost", []), float(cost_red), cost_only=None)
    mod_delta_map = (
        ("score_delta", "score"),
        ("good_impression_delta", "goodImpressionTurns"),
        ("motivation_delta", "motivation"),
        ("genki_delta", "genki"),
        ("good_condition_delta", "goodConditionTurns"),
        ("concentration_delta", "concentration"),
        ("full_power_charge_delta", "fullPowerCharge"),
    )
    for mod_k, lhs_k in mod_delta_map:
        dval = float(mods.get(mod_k) or 0)
        if dval != 0:
            _bump_action_lhs_ast(parsed.setdefault("actions", []), lhs_k, dval)

    return parsed, fih, lim, eff_dsl


def _make_card_config(
    db: GakumasDB,
    card_id: int,
    *,
    force_initial_hand_override: Optional[bool] = None,
    exiles_trouble_on_play: bool = False,
    free_extra_use_first_play: bool = False,
    memory_extra_use_limit: int = 0,
    memory_draw_on_play: int = 0,
    customizations: Optional[Dict[Any, Any]] = None,
    custom_modifiers: Optional[Dict[str, Any]] = None,
) -> CardConfig:
    row = db.get_card_by_id(card_id)
    if row is None:
        raise ValueError(f"Unknown card_id in gakumas_library.db: {card_id}")
    raw_parsed = json.loads(row.get("parsed_effects_json") or "{}")
    base_fih = (
        force_initial_hand_override
        if force_initial_hand_override is not None
        else bool(row.get("force_initial_hand"))
    )
    base_lim = int(row["limit_count"]) if row.get("limit_count") is not None else None
    base_dsl = str(row.get("dsl_actions") or "")

    clean_custs: Dict[int, int] = {}
    for k, v in (customizations or {}).items():
        try:
            ik, iv = int(k), int(v or 0)
            if ik > 0 and iv > 0:
                clean_custs[ik] = iv
        except (TypeError, ValueError):
            continue
    clean_mods: Dict[str, Any] = dict(custom_modifiers) if isinstance(custom_modifiers, dict) else {}

    if clean_custs or clean_mods:
        parsed, eff_fih, eff_lim, eff_dsl = apply_card_customizations(
            raw_parsed,
            force_initial_hand=base_fih,
            limit_count=base_lim,
            dsl_actions=base_dsl,
            db=db,
            customization_levels=clean_custs,
            custom_modifiers=clean_mods,
        )
    else:
        parsed, eff_fih, eff_lim, eff_dsl = raw_parsed, base_fih, base_lim, base_dsl

    cid_int = int(row["id"])
    bid_int = int(row.get("base_id") or row["id"])

    # Ruling #2: #576/#577 日が差す方へ(+) prints BOTH green cost+1 and red stamina-cost+1 on mental cards,
    # whereas upstream DB only encoded `g.cost -= 1`.
    if cid_int in (576, 577):
        for blk in parsed.get("actions") or ():
            if isinstance(blk, dict) and blk.get("targets") == ["mental"]:
                blk_acts = blk.setdefault("actions", [])
                if not any(isinstance(a, dict) and a.get("lhs") == "g.staminaCost" for a in blk_acts):
                    blk_acts.append(
                        {
                            "type": "assignment",
                            "lhs": "g.staminaCost",
                            "op": "-=",
                            "rhs": {"type": "number", "value": 1},
                        }
                    )

    # Ruling #9: #915/#916 なにかを続ける尊さ(+) counts ONLY skill cards played AFTER #915/#916 is already
    # in `removed` during Full Power (never counting itself or pre-play cards), max 1/turn & 3/lesson.
    if bid_int == 915:
        cond_fp_and_removed = {
            "type": "binary",
            "op": "&",
            "left": {"type": "identifier", "name": "isFullPower"},
            "right": {
                "type": "comparison",
                "op": ">",
                "left": {
                    "type": "call",
                    "name": "countCards",
                    "target": {
                        "type": "binary",
                        "op": "&",
                        "left": {
                            "type": "call",
                            "name": "baseId",
                            "target": None,
                            "args": [{"type": "number", "value": 915}],
                        },
                        "right": {"type": "identifier", "name": "removed"},
                    },
                    "args": [],
                },
                "right": {"type": "number", "value": 0},
            },
        }
        parsed["effects"] = [
            {
                "phase": "afterCardUsed",
                "conditions": [copy.deepcopy(cond_fp_and_removed)],
                "actions": [
                    {
                        "type": "assignment",
                        "lhs": "effectCounter",
                        "op": "+=",
                        "rhs": {"type": "number", "value": 1},
                    }
                ],
            },
            {
                "phase": "afterCardUsed",
                "conditions": [
                    copy.deepcopy(cond_fp_and_removed),
                    {
                        "type": "comparison",
                        "op": "==",
                        "left": {"type": "identifier", "name": "effectCounter"},
                        "right": {"type": "number", "value": 1},
                    },
                ],
                "actions": [
                    {
                        "type": "call",
                        "name": "useRandomCardFree",
                        "target": {
                            "type": "call",
                            "name": "baseId",
                            "target": None,
                            "args": [{"type": "number", "value": 915}],
                        },
                        "args": [],
                    }
                ],
                "limit": 3,
            },
            {
                "phase": "beforeStartOfTurn",
                "actions": [
                    {
                        "type": "assignment",
                        "lhs": "effectCounter",
                        "op": "=",
                        "rhs": {"type": "number", "value": 0},
                    }
                ],
            },
        ]

    eff_extra_limit = int(memory_extra_use_limit or 0)
    eff_free_extra = bool(free_extra_use_first_play or eff_extra_limit > 0)
    if eff_free_extra and eff_extra_limit <= 0:
        eff_extra_limit = 1
    return CardConfig(
        card_id=int(row["id"]),
        name=str(row["name"]),
        base_id=int(row.get("base_id") or row["id"]),
        upgraded_id=int(row["upgraded_id"]) if row.get("upgraded_id") else None,
        card_type=str(row.get("type") or "active"),
        rarity=str(row.get("rarity") or "N"),
        upgraded=bool(row.get("upgraded")),
        limit_count=eff_lim,
        force_initial_hand=eff_fih,
        p_idol_id=int(row["p_idol_id"]) if row.get("p_idol_id") is not None else None,
        is_signature=bool(row.get("is_signature")),
        dsl_conditions=str(row.get("dsl_conditions") or ""),
        dsl_cost=str(row.get("dsl_cost") or ""),
        dsl_actions=eff_dsl,
        dsl_effects=str(row.get("dsl_effects") or ""),
        parsed_effects=parsed,
        exiles_trouble_on_play=exiles_trouble_on_play,
        free_extra_use_first_play=eff_free_extra,
        memory_extra_use_limit=eff_extra_limit,
        memory_draw_on_play=max(0, int(memory_draw_on_play or 0)),
        customizations=clean_custs,
        custom_modifiers=clean_mods,
        source_type=str(row.get("source_type") or ("pIdol" if row.get("is_signature") else "produce")),
    )


def _make_drink_config(db: GakumasDB, drink_id: int) -> DrinkConfig:
    row = db.get_drink_by_id(drink_id)
    if row is None:
        raise ValueError(f"Unknown drink_id in gakumas_library.db: {drink_id}")
    parsed = json.loads(row.get("parsed_effects_json") or "{}")
    return DrinkConfig(
        drink_id=int(row["id"]),
        name=str(row["name"]),
        rarity=str(row.get("rarity") or "R"),
        description=str(row.get("description") or "").replace("\n", " / "),
        dsl_actions=str(row.get("dsl_actions") or ""),
        parsed_effects=parsed,
    )


def _build_hif_p_items(*, include_cheering_stick: bool = True) -> List[PItemConfig]:
    """Build all equipped P-items observed on the H.I.F 本戦 loadout."""
    items: List[PItemConfig] = [
        PItemConfig(
            item_id=509,
            name="星々を統べる輝き+",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="直接効果で好印象が4回増加毎: 2T 好印象追加発動+1 & 好印象強化+10% (無体力消耗)",
            dsl_effects="at:goodImpressionTurnsIncreased { if:isDirectEffect { effectCounter+=1; if:effectCounter%4==3 { setGoodImpressionTurnsTimesBuff(1,2); setGoodImpressionTurnsEffectBuff(0.1,2) } } }",
            trigger_every_n_direct_gi=4,
            grant_extra_gi_eot_triggers=1,
            grant_extra_gi_eot_ttl=2,
            grant_gi_effect_buff=0.10,
            grant_gi_effect_ttl=2,
            stamina_cost_on_trigger=0,
            max_triggers=None,
        ),
        PItemConfig(
            item_id=404,
            name="咲季の完全食・改",
            rarity="SSR",
            mode="stage",
            source_type="support",
            description="ターン内にスキルカードを2回使用時: 好印象+2(間接) & 永久好印象強化+25% (レッスン内1回)",
            dsl_effects="at:cardUsed { if:turnCardsUsed%2==1 { goodImpressionTurns+=2; setGoodImpressionTurnsEffectBuff(0.25) }; limit:1 }",
            trigger_on_nth_card_in_turn=2,
            grant_indirect_gi=2,
            grant_perm_gi_effect_buff=0.25,
            max_triggers=1,
        ),
    ]
    if include_cheering_stick:
        items.append(
            PItemConfig(
                item_id=429,
                name="H.I.F応援棒（黄）",
                rarity="SSR",
                mode="stage",
                source_type="produce",
                description="試験開始時: 山札が22枚未満なら基本スキルカードをランダム位置に補填 (開局GI=6/Mot=6固定)",
                dsl_effects="at:startOfStage { if:countCards[deck]<22 { addRandomBasicCardToDeckAtRandom(22-countCards[deck]) } }",
                pad_deck_to_min_cards=22,
                max_triggers=1,
            )
        )
    items.extend(
        [
            PItemConfig(
                item_id=436,
                name="ポーチ（黄）",
                rarity="SSR",
                mode="produce",
                source_type="produce",
                description="レッスン終了時Pドリンク獲得・次の試験開始時 好印象+2・やる気+2 (2回) [已計入固定初期 GI=6, Mot=6]",
            ),
            PItemConfig(
                item_id=447,
                name="H.I.Fワッペン",
                rarity="SSR",
                mode="produce",
                source_type="produce",
                description="スキルカード獲得時 スター性+10 (プロデュース中20回) [育成期専用・戦中不触発]",
            ),
            PItemConfig(
                item_id=61,
                name="美鈴からの贈り物",
                rarity="SR",
                mode="produce",
                source_type="support",
                description="Vo SPレッスン終了時(Vo>=400) ランダムなスキルカードを強化 [育成期専用・戦中不触発]",
            ),
            PItemConfig(
                item_id=510,
                name="過激め？チョイス",
                rarity="SSR",
                mode="produce",
                source_type="support",
                description="ロジックカード獲得時(Vo>=900) Vo+25・ランダムなスキルカードを強化 (2回) [育成期専用・戦中不触発]",
            ),
            PItemConfig(
                item_id=487,
                name="素敵なお仕事",
                rarity="SSR",
                mode="produce",
                source_type="support",
                description="スキルカードチェンジ時(Vi>=400) Vi+25・体力回復2 (3回) [育成期専用・戦中不触発]",
            ),
        ]
    )
    return items


def _build_misuzu_163_unupgraded_p_item() -> PItemConfig:
    """Build unupgraded Logic p_idol_id=163 ([ガラクタロード] 秦谷 美鈴) unique P-item #508."""
    return PItemConfig(
        item_id=508,
        name="星々を統べる輝き",
        rarity="SSR",
        mode="stage",
        source_type="pIdol",
        description="直接効果で好印象が4回増加毎: 2T 好印象追加発動+1 & 好印象強化+10% & 固定体力消費1",
        dsl_effects="at:goodImpressionTurnsIncreased { if:isDirectEffect { effectCounter+=1; if:effectCounter%4==3 { setGoodImpressionTurnsTimesBuff(1,2); setGoodImpressionTurnsEffectBuff(0.1,2); fixedStamina-=1 } } }",
        trigger_every_n_direct_gi=4,
        grant_extra_gi_eot_triggers=1,
        grant_extra_gi_eot_ttl=2,
        grant_gi_effect_buff=0.10,
        grant_gi_effect_ttl=2,
        stamina_cost_on_trigger=1,
        max_triggers=None,
    )


def _build_sena_126_hif_p_items(
    upgraded: Optional[bool] = None,
    *,
    include_upgraded: bool = True,
) -> List[PItemConfig]:
    """Build Logic p_idol_id=126 ([赤裸々] 十王 星南) unique P-items (#390/#391 最初の鳥(+))."""
    base_item = PItemConfig(
        item_id=390,
        name="最初の鳥",
        rarity="SSR",
        mode="stage",
        source_type="pIdol",
        description="2ターンごと、元気が30以上の場合、体力回復1・除外にある『私を超えて（翔）』の枚数×元気の20%分パラメータ上昇",
        dsl_effects="at:turn { if:turnsElapsed%2==1 & genki>=30 { fixedStamina+=1; score+=genki*0.2*countCards[removed & 757] } }",
        max_triggers=None,
    )
    upgraded_item = PItemConfig(
        item_id=391,
        name="最初の鳥+",
        rarity="SSR",
        mode="stage",
        source_type="pIdol",
        description="2ターンごと、元気が30以上の場合、体力回復2・除外にある『私を超えて（翔）』の枚数×元気の25%分パラメータ上昇",
        dsl_effects="at:turn { if:turnsElapsed%2==1 & genki>=30 { fixedStamina+=2; score+=genki*0.25*countCards[removed & 757] } }",
        max_triggers=None,
    )
    return _select_p_item_variants(base_item, upgraded_item, upgraded=upgraded, include_upgraded=include_upgraded)


def _build_sense_hif_p_items() -> List[PItemConfig]:
    """Build Sense H.I.F P-items ([ガラクタロード] 姫崎 莉波 & common Sense support items)."""
    return [
        PItemConfig(
            item_id=27092,
            name="届けたい想い",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="残り3ターン以内のターン開始後、ランダムな山札か捨札のSSRを手札に移動 + 好調の20%分集中増加 + 固定体力消費1 (3回)",
            dsl_effects="at:afterStartOfTurn { if:turnsRemaining<=3 { moveRandomToHand[SSR & (deck | discarded)]; concentration+=goodConditionTurns*0.2; fixedStamina-=1 }; limit:3 }",
            trigger_turns_remaining_lte=3,
            move_random_ssr_to_hand=1,
            grant_conc_pct_of_gc=0.20,
            stamina_cost_on_trigger=1,
            max_triggers=3,
        ),
        PItemConfig(
            item_id=9139,
            name="憧れ続けた輝き",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="好調8T以上時、好調効果スキルカード4回使用毎: 絶好調1T & 使用数+1 & 1ドロー & 固定体力-1（レッスン内5回）",
            dsl_effects="at:cardUsed { if:goodConditionTurns>=8 & cardHasEffect(goodConditionTurns) { effectCounter+=1; if:effectCounter%4==3 { perfectConditionTurns+=1; cardUsesRemaining+=1; drawCard; fixedStamina-=1; limit:5 } } }",
            max_triggers=5,
        ),
        PItemConfig(
            item_id=9140,
            name="包まれるやさしさ",
            rarity="SSR",
            mode="stage",
            source_type="support",
            description="【Viターン開始時】好調10T以上の場合: 絶好調4T & 元気+10 (レッスン内1回)",
            dsl_effects="at:startOfTurn { if:isVisualTurn & goodConditionTurns>=10 { perfectConditionTurns+=4; genki+=10 }; limit:1 }",
            trigger_attr_turn="Vi",
            require_min_gc=10,
            grant_perfect_condition=4,
            grant_genki=10,
            max_triggers=1,
        ),
        PItemConfig(
            item_id=9141,
            name="ひとりだちシューズ",
            rarity="SSR",
            mode="stage",
            source_type="support",
            description="【ダンスターンのみ】ターン開始時、体力が50%以下の場合、最大体力の15%分体力回復（レッスン内2回）",
            dsl_effects="at:startOfTurn { if:isDanceTurn & stamina<=maxStamina*0.5 { fixedStamina+=maxStamina*0.15 }; limit:2 }",
            max_triggers=2,
        ),
        PItemConfig(
            item_id=9142,
            name="ほっこりまんぶく",
            rarity="SSR",
            mode="produce",
            source_type="support",
            description="好調効果スキルカード獲得時ランダムPドリンク獲得 [育成期専用・戦中不触発]",
        ),
    ]


def _build_ume_136_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=136 ([真っ白いページと水彩の主人公] 花海 佑芽) unique P-items."""
    items = [
        PItemConfig(
            item_id=9136,
            name="夢を創るステッキ",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="3ターンごとのターン終了時、元気の110%分パラメータ上昇・元気を0にする・次のターン、スキルカードを引く（レッスン内3回）",
            dsl_effects="at:endOfTurn { if:turnsElapsed%3==2 { score+=genki*1.1; genki=0; at:turn { drawCard; limit:1 } }; limit:3 }",
            trigger_every_n_turns_eot=3,
            genki_to_score_mult=1.10,
            clear_genki_on_trigger=True,
            grant_next_turn_draw=1,
            max_triggers=3,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=91361,
                name="夢を創るステッキ+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="3ターンごとのターン終了時、元気の130%分パラメータ上昇・元気を0にする・次のターン、スキルカードを2枚引く（レッスン内3回）",
                dsl_effects="at:endOfTurn { if:turnsElapsed%3==2 { score+=genki*1.3; genki=0; at:turn { drawCard(2); limit:1 } }; limit:3 }",
                trigger_every_n_turns_eot=3,
                genki_to_score_mult=1.30,
                clear_genki_on_trigger=True,
                grant_next_turn_draw=2,
                max_triggers=3,
            )
        )
    return items


def _build_lilja_141_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=141 ([ガラクタロード] 葛城 リーリヤ) unique P-items."""
    items = [
        PItemConfig(
            item_id=445,
            name="強い意志の輝き",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="直接効果でやる気が5回増加時、元気+10（やる気効果を2倍適用）・固定体力消費1（レッスン内2回）",
            dsl_effects="at:motivationIncreased { if:isDirectEffect { effectCounter+=1; if:effectCounter%5==4 { motivationMultiplier=2; genki+=10; fixedStamina-=1; limit:2 } } }",
            trigger_every_n_direct_mot=5,
            grant_genki=10,
            grant_genki_mot_mult=2.0,
            stamina_cost_on_trigger=1,
            max_triggers=2,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=446,
                name="強い意志の輝き+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="直接効果でやる気が5回増加時、元気+15（やる気効果を2倍適用）（レッスン内2回・体力消費なし）",
                dsl_effects="at:motivationIncreased { if:isDirectEffect { effectCounter+=1; if:effectCounter%5==4 { motivationMultiplier=2; genki+=15; limit:2 } } }",
                trigger_every_n_direct_mot=5,
                grant_genki=15,
                grant_genki_mot_mult=2.0,
                stamina_cost_on_trigger=0,
                max_triggers=2,
            )
        )
    return items


def _build_temari_138_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=138 ([ガラクタロード] 月村 手毬) unique P-items."""
    items = [
        PItemConfig(
            item_id=422,
            name="太陽を超える輝き",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="最終ターンのターン開始時、ステージ中に消費した元気の75%分元気増加・スキルカードを2枚引く・固定体力消費3（レッスン内1回）",
            dsl_effects="at:startOfTurn { if:turnsRemaining==1 { genki+=consumedGenki*0.75; drawCard(2); fixedStamina-=3 }; limit:1 }",
            trigger_start_of_turn_rem_eq=1,
            grant_genki_pct_of_consumed=0.75,
            grant_draw_cards=2,
            stamina_cost_on_trigger=3,
            max_triggers=1,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=423,
                name="太陽を超える輝き+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="最終ターンのターン開始時、ステージ中に消費した元気の75%分元気増加・スキルカードを2枚引く・固定体力消費1（レッスン内1回）",
                dsl_effects="at:startOfTurn { if:turnsRemaining==1 { genki+=consumedGenki*0.75; drawCard(2); fixedStamina-=1 }; limit:1 }",
                trigger_start_of_turn_rem_eq=1,
                grant_genki_pct_of_consumed=0.75,
                grant_draw_cards=2,
                stamina_cost_on_trigger=1,
                max_triggers=1,
            )
        )
    return items


def _build_sena_155_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=155 ([ガラクタロード] 十王 星南) unique P-items."""
    items = [
        PItemConfig(
            item_id=485,
            name="頂点の輝き",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="最終ターンのターン開始時、好印象+5・ターン追加+1・好印象-6（レッスン内2回）",
            dsl_effects="at:startOfTurn { if:turnsRemaining==1 { goodImpressionTurns+=5; turnsRemaining+=1; goodImpressionTurns-=6 }; limit:2 }",
            trigger_start_of_turn_rem_eq=1,
            grant_indirect_gi=5,
            grant_extra_turns=1,
            grant_fixed_stamina=0,
            lose_gi_on_trigger=6,
            max_triggers=2,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=486,
                name="頂点の輝き+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="最終ターンのターン開始時、好印象+5・ターン追加+1・固定体力回復1・好印象-6（レッスン内2回）",
                dsl_effects="at:startOfTurn { if:turnsRemaining==1 { goodImpressionTurns+=5; turnsRemaining+=1; fixedStamina+=1; goodImpressionTurns-=6 }; limit:2 }",
                trigger_start_of_turn_rem_eq=1,
                grant_indirect_gi=5,
                grant_extra_turns=1,
                grant_fixed_stamina=1,
                lose_gi_on_trigger=6,
                max_triggers=2,
            )
        )
    return items


def _build_ume_146_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=146 ([GO MY WAY!!] 花海 佑芽) unique P-items."""
    items = [
        PItemConfig(
            item_id=459,
            name="アイドル博士の必需品",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="好印象が10以上の場合、アクティブスキルカードを2回使用するごとに、好印象+6・次のターン、スキルカードを引く（レッスン内2回）",
            dsl_effects="at:activeCardUsed { if:goodImpressionTurns>=10 { effectCounter+=1; if:effectCounter%2==1 { goodImpressionTurns+=6; at:turn { drawCard; limit:1 }; limit:2 } } }",
            trigger_every_n_active_cards=2,
            require_min_gi=10,
            grant_indirect_gi=6,
            grant_next_turn_draw=1,
            max_triggers=2,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=460,
                name="アイドル博士の必需品+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="好印象が10以上の場合、アクティブスキルカードを2回使用するごとに、好印象+6・次のターン、スキルカードを引く（レッスン内3回）",
                dsl_effects="at:activeCardUsed { if:goodImpressionTurns>=10 { effectCounter+=1; if:effectCounter%2==1 { goodImpressionTurns+=6; at:turn { drawCard; limit:1 }; limit:3 } } }",
                trigger_every_n_active_cards=2,
                require_min_gi=10,
                grant_indirect_gi=6,
                grant_next_turn_draw=1,
                max_triggers=3,
            )
        )
    return items


def _build_hiro_125_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=125 ([みちなるひろがる] 篠澤 広) unique P-items."""
    items = [
        PItemConfig(
            item_id=386,
            name="みちなるシグナル",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="レッスン開始時、元気+7・やる気+4・最大体力の80%分体力消費；以降、スキルカードコストで強化状態（好印象・やる気等）を消費するたびに最大体力の20%分体力回復・好印象強化+10%",
            dsl_effects="at:startOfStage { genki+=7; motivation+=4; fixedStamina-=maxStamina*0.8; limit:1 }; at:buffCostConsumed { fixedStamina+=maxStamina*0.2; setGoodImpressionTurnsEffectBuff(0.1) }",
            start_of_stage_genki=7,
            start_of_stage_motivation=4,
            start_of_stage_lose_stamina_pct=0.8,
            trigger_on_buff_cost_consumed=True,
            heal_fixed_stamina_pct=0.2,
            grant_perm_gi_effect_buff=0.1,
            max_triggers=None,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=387,
                name="みちなるシグナル+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="レッスン開始時、元気+8・やる気+5・最大体力の80%分体力消費；以降、スキルカードコストで強化状態（好印象・やる気等）を消費するたびに最大体力の20%分体力回復・好印象強化+10%",
                dsl_effects="at:startOfStage { genki+=8; motivation+=5; fixedStamina-=maxStamina*0.8; limit:1 }; at:buffCostConsumed { fixedStamina+=maxStamina*0.2; setGoodImpressionTurnsEffectBuff(0.1) }",
                start_of_stage_genki=8,
                start_of_stage_motivation=5,
                start_of_stage_lose_stamina_pct=0.8,
                trigger_on_buff_cost_consumed=True,
                heal_fixed_stamina_pct=0.2,
                grant_perm_gi_effect_buff=0.1,
                max_triggers=None,
            )
        )
    return items


def _build_kanae_164_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=164 ([メタモルフォーゼ] 氷渡 香名江) unique P-items."""
    items = [
        PItemConfig(
            item_id=512,
            name="なにかが変わる予感",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="レッスン開始後、メタモルフォーゼ（支度）・集中+1（レッスン内1回）",
            dsl_effects="at:afterStartOfStage { setMetamorphosis; concentration+=1; limit:1 }",
            after_start_of_stage_metamorphosis=True,
            after_start_of_stage_conc=1,
            max_triggers=1,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=513,
                name="なにかが変わる予感+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="レッスン開始後、メタモルフォーゼ（支度）・集中+1・好調1ターン（レッスン内1回）",
                dsl_effects="at:afterStartOfStage { setMetamorphosis; concentration+=1; goodConditionTurns+=1; limit:1 }",
                after_start_of_stage_metamorphosis=True,
                after_start_of_stage_conc=1,
                after_start_of_stage_gc=1,
                max_triggers=1,
            )
        )
    return items


def _build_kanae_165_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=165 ([憧れを抱いて一歩ずつ] 氷渡 香名江) unique P-items."""
    items = [
        PItemConfig(
            item_id=514,
            name="お返しの髪飾り",
            rarity="SR",
            mode="stage",
            source_type="pIdol",
            description="残り2ターン以内のターン終了時、パラメータ+3（レッスン内2回）",
            dsl_effects="at:endOfTurn { if:turnsRemaining<=2 { score+=3 }; limit:2 }",
            trigger_eot_turns_rem_lte=2,
            grant_eot_score=3.0,
            max_triggers=2,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=515,
                name="お返しの髪飾り+",
                rarity="SR",
                mode="stage",
                source_type="pIdol",
                description="残り2ターン以内のターン終了時、パラメータ+5（レッスン内2回）",
                dsl_effects="at:endOfTurn { if:turnsRemaining<=2 { score+=5 }; limit:2 }",
                trigger_eot_turns_rem_lte=2,
                grant_eot_score=5.0,
                max_triggers=2,
            )
        )
    return items


def _build_kanae_166_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=166 ([学園生活] 氷渡 香名江) unique P-items."""
    items = [
        PItemConfig(
            item_id=518,
            name="従者の必需品",
            rarity="R",
            mode="stage",
            source_type="pIdol",
            description="レッスン開始後、集中+2・パラメータ上昇量減少10%（2ターン）（レッスン内1回）",
            dsl_effects="at:afterStartOfStage { concentration+=2; setScoreDebuff(0.1,2); limit:1 }",
            after_start_of_stage_conc=2,
            after_start_of_stage_score_debuff=0.1,
            after_start_of_stage_score_debuff_ttl=2,
            max_triggers=1,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=519,
                name="従者の必需品+",
                rarity="R",
                mode="stage",
                source_type="pIdol",
                description="レッスン開始後、集中+3・パラメータ上昇量減少10%（2ターン）（レッスン内1回）",
                dsl_effects="at:afterStartOfStage { concentration+=3; setScoreDebuff(0.1,2); limit:1 }",
                after_start_of_stage_conc=3,
                after_start_of_stage_score_debuff=0.1,
                after_start_of_stage_score_debuff_ttl=2,
                max_triggers=1,
            )
        )
    return items


def _build_tsubame_167_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=167 ([アンバランス] 雨夜 燕) unique P-items."""
    items = [
        PItemConfig(
            item_id=520,
            name="乖離する美学",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="集中が13以上の場合、メンタルスキルカードを3回使用するごとに、集中+6（レッスン内3回）",
            dsl_effects="at:mentalCardUsed { if:concentration>=13 { effectCounter+=1; if:effectCounter%3==2 { concentration+=6; limit:3 } } }",
            trigger_every_n_mental_cards=3,
            require_min_conc=13,
            grant_indirect_conc=6,
            max_triggers=3,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=521,
                name="乖離する美学+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="集中が13以上の場合、メンタルスキルカードを3回使用するごとに、集中+6・元気+5（レッスン内3回）",
                dsl_effects="at:mentalCardUsed { if:concentration>=13 { effectCounter+=1; if:effectCounter%3==2 { concentration+=6; genki+=5; limit:3 } } }",
                trigger_every_n_mental_cards=3,
                require_min_conc=13,
                grant_indirect_conc=6,
                grant_genki=5,
                max_triggers=3,
            )
        )
    return items


def _build_hiro_140_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=140 ([ガラクタロード] 篠澤 広) unique P-items."""
    items = [
        PItemConfig(
            item_id=442,
            name="すべてを賭けた輝き",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="アイドル固有スキルカード使用後、体力が80%以上の場合、消費体力削減1・スキルカード使用数追加+1・固定体力消費2（レッスン内3回）",
            dsl_effects="at:afterCardUsed { if:cardSourceType==pIdol & stamina>=maxStamina*0.8 { costReduction+=1; cardUsesRemaining+=1; fixedStamina-=2 }; limit:3 }",
            trigger_on_pidol_card_min_stamina_pct=0.8,
            grant_cost_reduction=1,
            grant_card_uses=1,
            stamina_cost_on_trigger=2,
            max_triggers=3,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=443,
                name="すべてを賭けた輝き+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="アイドル固有スキルカード使用後、体力が80%以上の場合、消費体力削減1・元気+1・スキルカード使用数追加+1・固定体力消費1（レッスン内3回）",
                dsl_effects="at:afterCardUsed { if:cardSourceType==pIdol & stamina>=maxStamina*0.8 { costReduction+=1; genki+=1; cardUsesRemaining+=1; fixedStamina-=1 }; limit:3 }",
                trigger_on_pidol_card_min_stamina_pct=0.8,
                grant_cost_reduction=1,
                grant_genki=1,
                grant_card_uses=1,
                stamina_cost_on_trigger=1,
                max_triggers=3,
            )
        )
    return items


def _build_misuzu_151_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=151 ([「ねえ、言っちゃうよ。」] 秦谷 美鈴) unique P-items."""
    items = [
        PItemConfig(
            item_id=475,
            name="夏の足音",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="スキルカードコストで強化状態を消費した時、集中が13以上の場合、集中+2・集中効果増加5%（1ターン）・元気+1",
            dsl_effects="at:buffCostConsumed { if:concentration>=13 { concentration+=2; setConcentrationEffectBuff(0.05,1); genki+=1 } }",
            trigger_on_buff_cost_consumed=True,
            require_min_conc=13,
            grant_indirect_conc=2,
            grant_conc_effect_buff=0.05,
            grant_conc_effect_ttl=1,
            grant_genki=1,
            max_triggers=None,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=476,
                name="夏の足音+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="スキルカードコストで強化状態を消費した時、集中が13以上の場合、集中+3・集中効果増加5%（1ターン）・元気+1",
                dsl_effects="at:buffCostConsumed { if:concentration>=13 { concentration+=3; setConcentrationEffectBuff(0.05,1); genki+=1 } }",
                trigger_on_buff_cost_consumed=True,
                require_min_conc=13,
                grant_indirect_conc=3,
                grant_conc_effect_buff=0.05,
                grant_conc_effect_ttl=1,
                grant_genki=1,
                max_triggers=None,
            )
        )
    return items


def _build_china_114_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=114 ([空と約束] 倉本 千奈) unique P-items."""
    items = [
        PItemConfig(
            item_id=346,
            name="届けたい想い",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="残り3ターン以内のターン開始後、ランダムな山札か捨札のSSRスキルカードを手札に移動・好調の20%分集中増加・固定体力消費1（レッスン内3回）",
            dsl_effects="at:afterStartOfTurn { if:turnsRemaining<=3 { moveRandomToHand[SSR & (deck | discarded)]; concentration+=goodConditionTurns*0.2; fixedStamina-=1 }; limit:3 }",
            trigger_turns_remaining_lte=3,
            move_random_ssr_to_hand=1,
            grant_conc_pct_of_gc=0.20,
            stamina_cost_on_trigger=1,
            max_triggers=3,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=347,
                name="届けたい想い+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="残り3ターン以内のターン開始後、ランダムな山札か捨札のSSRスキルカードを手札に移動・好調の30%分集中増加・固定体力消費1（レッスン内3回）",
                dsl_effects="at:afterStartOfTurn { if:turnsRemaining<=3 { moveRandomToHand[SSR & (deck | discarded)]; concentration+=goodConditionTurns*0.3; fixedStamina-=1 }; limit:3 }",
                trigger_turns_remaining_lte=3,
                move_random_ssr_to_hand=1,
                grant_conc_pct_of_gc=0.30,
                stamina_cost_on_trigger=1,
                max_triggers=3,
            )
        )
    return items


def _build_kotone_106_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=106 ([自己肯定感爆上げ↑↑しゅきしゅきソング] 藤田 ことね) unique P-items."""
    items = [
        PItemConfig(
            item_id=319,
            name="しゅきしゅきはーと",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="メンタルスキルカード使用後、集中が13以上の場合、元気+2・スキルカードを引く・スキルカード使用数追加+1・次のメンタルスキルカード(Lを除く)効果追加発動（レッスン内1回）",
            dsl_effects="at:afterCardUsed[mental] { if:concentration>=13 { genki+=2; drawCard; cardUsesRemaining+=1; at:cardUsed[mental] { if:cardRarity!=L { doubleCardEffectCards+=1 }; limit:1; ttl:1 } } limit:1 }",
            trigger_after_mental_card=True,
            require_min_conc=13,
            grant_genki=2,
            grant_draw_cards=1,
            grant_card_uses=1,
            grant_mental_double_card_effect_ttl=1,
            max_triggers=1,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=320,
                name="しゅきしゅきはーと+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="メンタルスキルカード使用後、集中が13以上の場合、元気+10・スキルカードを2枚引く・スキルカード使用数追加+1・次のメンタルスキルカード(Lを除く)効果追加発動（レッスン内1回）",
                dsl_effects="at:afterCardUsed[mental] { if:concentration>=13 { genki+=10; drawCard(2); cardUsesRemaining+=1; at:cardUsed[mental] { if:cardRarity!=L { doubleCardEffectCards+=1 }; limit:1; ttl:1 } } limit:1 }",
                trigger_after_mental_card=True,
                require_min_conc=13,
                grant_genki=10,
                grant_draw_cards=2,
                grant_card_uses=1,
                grant_mental_double_card_effect_ttl=1,
                max_triggers=1,
            )
        )
    return items


def _build_saki_130_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=130 ([Wildest Flower] 花海 咲季) unique P-items."""
    items = [
        PItemConfig(
            item_id=402,
            name="すべてを超えた先へ",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="ステージ開始時、パラメータ上昇量減少20%（4ターン）・3ターン目やる気+2＆スキルカード使用数追加+1・6ターン目好印象+4（各レッスン内1回）",
            dsl_effects="at:startOfStage { setScoreDebuff(0.2,4); limit:1 }; at:turn { if:turnsElapsed==2 { motivation+=2; cardUsesRemaining+=1 }; limit:1 }; at:turn { if:turnsElapsed==5 { goodImpressionTurns+=4 }; limit:1 }",
            start_of_stage_score_debuff=0.2,
            start_of_stage_score_debuff_ttl=4,
            turn_milestone_triggers=((2, 2, 0, 1), (5, 0, 4, 0)),
            max_triggers=None,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=403,
                name="すべてを超えた先へ+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="ステージ開始時、パラメータ上昇量減少20%（4ターン）・3ターン目やる気+2＆スキルカード使用数追加+1・6ターン目好印象+4＆スキルカード使用数追加+1（各レッスン内1回）",
                dsl_effects="at:startOfStage { setScoreDebuff(0.2,4); limit:1 }; at:turn { if:turnsElapsed==2 { motivation+=2; cardUsesRemaining+=1 }; limit:1 }; at:turn { if:turnsElapsed==5 { goodImpressionTurns+=4; cardUsesRemaining+=1 }; limit:1 }",
                start_of_stage_score_debuff=0.2,
                start_of_stage_score_debuff_ttl=4,
                turn_milestone_triggers=((2, 2, 0, 1), (5, 0, 4, 1)),
                max_triggers=None,
            )
        )
    return items


def _build_ume_127_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=127 ([ENDLESS DANCE] 花海 佑芽) unique P-items."""
    items = [
        PItemConfig(
            item_id=393,
            name="知らない世界へ",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="集中効果のスキルカードを3回使用するごとに、集中+除外にあるスキルカード数の50%",
            dsl_effects="at:cardUsed { if:cardHasEffect(concentration) { effectCounter+=1; if:effectCounter%3==2 { concentration+=countCards[removed]*0.5 } } }",
            trigger_every_n_effect_cards=3,
            trigger_effect_card_name="concentration",
            grant_conc_per_removed=0.5,
            max_triggers=None,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=394,
                name="知らない世界へ+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="集中効果のスキルカードを3回使用するごとに、集中+除外にあるスキルカード数の50%・元気+2",
                dsl_effects="at:cardUsed { if:cardHasEffect(concentration) { effectCounter+=1; if:effectCounter%3==2 { concentration+=countCards[removed]*0.5; genki+=2 } } }",
                trigger_every_n_effect_cards=3,
                trigger_effect_card_name="concentration",
                grant_conc_per_removed=0.5,
                grant_genki=2,
                max_triggers=None,
            )
        )
    return items


def _build_lilja_134_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=134 ([ときめきエモーション] 葛城 リーリヤ) unique P-items."""
    items = [
        PItemConfig(
            item_id=409,
            name="わたしたちの約束",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="直接効果で好調が7ターン以上増加した時、集中が13以上の場合、好調が集中の75%分増加・集中半分・絶好調1ターン・元気+2",
            dsl_effects="at:goodConditionTurnsIncreased { if:isDirectEffect & goodConditionTurnsDelta>=7 & concentration>=13 { goodConditionTurns+=concentration*0.75; concentration/=2; perfectConditionTurns+=1; genki+=2 } }",
            trigger_on_direct_gc_delta_min=7,
            require_min_conc=13,
            grant_gc_pct_of_conc=0.75,
            divide_conc_on_trigger=2.0,
            grant_perfect_condition=1,
            grant_genki=2,
            max_triggers=None,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=410,
                name="わたしたちの約束+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="直接効果で好調が7ターン以上増加した時、集中が13以上の場合、好調が集中の75%分増加・集中半分・絶好調2ターン・元気+2",
                dsl_effects="at:goodConditionTurnsIncreased { if:isDirectEffect & goodConditionTurnsDelta>=7 & concentration>=13 { goodConditionTurns+=concentration*0.75; concentration/=2; perfectConditionTurns+=2; genki+=2 } }",
                trigger_on_direct_gc_delta_min=7,
                require_min_conc=13,
                grant_gc_pct_of_conc=0.75,
                divide_conc_on_trigger=2.0,
                grant_perfect_condition=2,
                grant_genki=2,
                max_triggers=None,
            )
        )
    return items


def _build_china_124_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Sense p_idol_id=124 ([みちなるひろがる] 倉本 千奈) unique P-items."""
    items = [
        PItemConfig(
            item_id=384,
            name="ひろがる未来へ",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="スキルカードコストで強化状態を消費した時、好調が3ターン以上の場合、集中+2・好調-1ターン・次のターン、スキルカードを引く",
            dsl_effects="at:buffCostConsumed { if:goodConditionTurns>=3 { concentration+=2; goodConditionTurns-=1; at:turn { drawCard; limit:1 } } }",
            trigger_on_buff_cost_consumed=True,
            require_min_gc=3,
            grant_indirect_conc=2,
            lose_gc_on_trigger=1,
            grant_next_turn_draw=1,
            max_triggers=None,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=385,
                name="ひろがる未来へ+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="スキルカードコストで強化状態を消費した時、好調が3ターン以上の場合、集中+2・好調-1ターン・次のターン、スキルカードを2枚引く",
                dsl_effects="at:buffCostConsumed { if:goodConditionTurns>=3 { concentration+=2; goodConditionTurns-=1; at:turn { drawCard(2); limit:1 } } }",
                trigger_on_buff_cost_consumed=True,
                require_min_gc=3,
                grant_indirect_conc=2,
                lose_gc_on_trigger=1,
                grant_next_turn_draw=2,
                max_triggers=None,
            )
        )
    return items


def _build_ume_31_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=31 ([The Rolling Riceball] 花海 佑芽) unique P-items."""
    items = [
        PItemConfig(
            item_id=87,
            name="転がり続ける元気の源",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="メンタルスキルカード使用後、やる気が5以上の場合、やる気+3・スキルカード使用数追加+1（レッスン内1回）",
            dsl_effects="at:afterCardUsed[mental] { if:motivation>=5 { motivation+=3; cardUsesRemaining+=1 }; limit:1 }",
            trigger_after_mental_card=True,
            require_min_mot=5,
            grant_indirect_mot=3,
            grant_card_uses=1,
            max_triggers=1,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=88,
                name="転がり続ける元気の源+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="メンタルスキルカード使用後、やる気が5以上の場合、やる気+5・スキルカード使用数追加+1（レッスン内1回）",
                dsl_effects="at:afterCardUsed[mental] { if:motivation>=5 { motivation+=5; cardUsesRemaining+=1 }; limit:1 }",
                trigger_after_mental_card=True,
                require_min_mot=5,
                grant_indirect_mot=5,
                grant_card_uses=1,
                max_triggers=1,
            )
        )
    return items


def _build_lilja_64_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=64 ([White Night! White Wish!] 葛城 リーリヤ) unique P-items."""
    items = [
        PItemConfig(
            item_id=180,
            name="海の向こうまで",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="ターン開始後、やる気が5以上の場合、やる気1.3倍・スキルカードを引く・固定体力消費1（レッスン内3回）",
            dsl_effects="at:afterStartOfTurn { if:motivation>=5 { motivation*=1.3; drawCard; fixedStamina-=1 }; limit:3; group:1 }",
            trigger_after_start_of_turn_min_mot=5,
            multiply_mot_on_trigger=1.3,
            grant_draw_cards=1,
            stamina_cost_on_trigger=1,
            max_triggers=3,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=181,
                name="海の向こうまで+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="ターン開始後、やる気が5以上の場合、やる気1.3倍・スキルカードを引く（レッスン内3回）",
                dsl_effects="at:afterStartOfTurn { if:motivation>=5 { motivation*=1.3; drawCard }; limit:3; group:1 }",
                trigger_after_start_of_turn_min_mot=5,
                multiply_mot_on_trigger=1.3,
                grant_draw_cards=1,
                stamina_cost_on_trigger=0,
                max_triggers=3,
            )
        )
    return items


def _build_sena_79_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=79 ([ハッピーミルフィーユ] 十王 星南) unique P-items."""
    items = [
        PItemConfig(
            item_id=226,
            name="相手への深い愛",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="アクティブスキルカード使用時、やる気が8以上の場合、元気+2（やる気効果を2.2倍適用）・固定体力消費2（レッスン内2回）",
            dsl_effects="at:cardUsed[active] { if:motivation>=8 { motivationMultiplier=2.2; genki+=2; fixedStamina-=2 }; limit:2 }",
            trigger_every_n_active_cards=1,
            require_min_mot=8,
            grant_genki=2,
            grant_genki_mot_mult=2.2,
            stamina_cost_on_trigger=2,
            max_triggers=2,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=227,
                name="相手への深い愛+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="アクティブスキルカード使用時、やる気が8以上の場合、元気+2（やる気効果を2.2倍適用）（レッスン内2回）",
                dsl_effects="at:cardUsed[active] { if:motivation>=8 { motivationMultiplier=2.2; genki+=2 }; limit:2 }",
                trigger_every_n_active_cards=1,
                require_min_mot=8,
                grant_genki=2,
                grant_genki_mot_mult=2.2,
                stamina_cost_on_trigger=0,
                max_triggers=2,
            )
        )
    return items


def _build_rinami_57_hif_p_items(*, include_upgraded: bool = True) -> List[PItemConfig]:
    """Build Logic p_idol_id=57 ([L.U.V] 姫崎 莉波) unique P-items."""
    items = [
        PItemConfig(
            item_id=158,
            name="これでばっちり",
            rarity="SSR",
            mode="stage",
            source_type="pIdol",
            description="体力回復効果のスキルカード使用後、元気の50%分好印象増加させ、元気を0にする・好印象の200%分パラメータ上昇・固定体力消費5（レッスン内1回）",
            dsl_effects="at:afterCardUsed { if:cardHasEffect(fixedStamina) { goodImpressionTurns+=genki*0.5; genki=0; score+=goodImpressionTurns*2; fixedStamina-=5 }; limit:1 }",
            trigger_after_effect_card_name="fixedStamina",
            grant_gi_pct_of_genki=0.5,
            clear_genki_on_trigger=True,
            gi_to_score_mult=2.0,
            stamina_cost_on_trigger=5,
            max_triggers=1,
        ),
    ]
    if include_upgraded:
        items.append(
            PItemConfig(
                item_id=159,
                name="これでばっちり+",
                rarity="SSR",
                mode="stage",
                source_type="pIdol",
                description="体力回復効果のスキルカード使用後、元気の70%分好印象増加させ、元気を0にする・好印象の200%分パラメータ上昇・固定体力消費5（レッスン内1回）",
                dsl_effects="at:afterCardUsed { if:cardHasEffect(fixedStamina) { goodImpressionTurns+=genki*0.7; genki=0; score+=goodImpressionTurns*2; fixedStamina-=5 }; limit:1 }",
                trigger_after_effect_card_name="fixedStamina",
                grant_gi_pct_of_genki=0.7,
                clear_genki_on_trigger=True,
                gi_to_score_mult=2.0,
                stamina_cost_on_trigger=5,
                max_triggers=1,
            )
        )
    return items


def _select_p_item_variants(
    base_item: PItemConfig,
    upgraded_item: PItemConfig,
    *,
    upgraded: Optional[bool],
    include_upgraded: bool,
) -> List[PItemConfig]:
    """Return [base], [upgraded], or [base, upgraded] supporting both builder conventions."""
    if upgraded is True:
        return [upgraded_item]
    if upgraded is False:
        return [base_item]
    return [base_item, upgraded_item] if include_upgraded else [base_item]


def _build_tsubame_118_hif_p_items(
    upgraded: Optional[bool] = None,
    *,
    include_upgraded: bool = True,
) -> List[PItemConfig]:
    """Build Logic p_idol_id=118 ([理論武装して] 雨夜 燕) unique P-items."""
    base_item = PItemConfig(
        item_id=356,
        name="ふさわしい、私",
        rarity="SSR",
        mode="stage",
        source_type="pIdol",
        description="やる気が増加した時（スキルカード効果によるものに限る）、元気が7以上の場合、やる気+4・元気+1・固定体力消費2（レッスン内2回）",
        dsl_effects="at:motivationIncreased { if:isDirectEffect & genki>=7 { motivation+=4; genki+=1; fixedStamina-=2 }; limit:2 }",
        trigger_on_direct_mot_min_genki=7,
        grant_indirect_mot=4,
        grant_genki=1,
        stamina_cost_on_trigger=2,
        max_triggers=2,
    )
    upgraded_item = PItemConfig(
        item_id=357,
        name="ふさわしい、私+",
        rarity="SSR",
        mode="stage",
        source_type="pIdol",
        description="やる気が増加した時（スキルカード効果によるものに限る）、元気が7以上の場合、やる気+6・元気+1・固定体力消費2（レッスン内2回）",
        dsl_effects="at:motivationIncreased { if:isDirectEffect & genki>=7 { motivation+=6; genki+=1; fixedStamina-=2 }; limit:2 }",
        trigger_on_direct_mot_min_genki=7,
        grant_indirect_mot=6,
        grant_genki=1,
        stamina_cost_on_trigger=2,
        max_triggers=2,
    )
    return _select_p_item_variants(base_item, upgraded_item, upgraded=upgraded, include_upgraded=include_upgraded)


def _build_misuzu_122_hif_p_items(
    upgraded: Optional[bool] = None,
    *,
    include_upgraded: bool = True,
) -> List[PItemConfig]:
    """Build Logic p_idol_id=122 ([Superlative] 秦谷 美鈴) unique P-items."""
    base_item = PItemConfig(
        item_id=378,
        name="だから、おいで",
        rarity="SSR",
        mode="stage",
        source_type="pIdol",
        description="ターン開始時、好印象が6以上の場合、好印象+10・スコア上昇量減少60%（2ターン）・メンタルスキルカード使用時やる気+1（5回）（レッスン内1回）",
        dsl_effects="at:startOfTurn { if:goodImpressionTurns>=6 { goodImpressionTurns+=10; setScoreDebuff(0.6, 2); at:cardUsed[mental] { motivation+=1; limit:5 } }; limit:1 }",
        trigger_start_of_turn_min_gi=6,
        grant_indirect_gi=10,
        grant_score_debuff=0.6,
        grant_score_debuff_ttl=2,
        grant_mental_card_used_mot=1,
        grant_mental_card_used_mot_limit=5,
        max_triggers=1,
    )
    upgraded_item = PItemConfig(
        item_id=379,
        name="だから、おいで+",
        rarity="SSR",
        mode="stage",
        source_type="pIdol",
        description="ターン開始時、好印象が6以上の場合、好印象+13・スコア上昇量減少60%（2ターン）・メンタルスキルカード使用時やる気+1（5回）（レッスン内1回）",
        dsl_effects="at:startOfTurn { if:goodImpressionTurns>=6 { goodImpressionTurns+=13; setScoreDebuff(0.6, 2); at:cardUsed[mental] { motivation+=1; limit:5 } }; limit:1 }",
        trigger_start_of_turn_min_gi=6,
        grant_indirect_gi=13,
        grant_score_debuff=0.6,
        grant_score_debuff_ttl=2,
        grant_mental_card_used_mot=1,
        grant_mental_card_used_mot_limit=5,
        max_triggers=1,
    )
    return _select_p_item_variants(base_item, upgraded_item, upgraded=upgraded, include_upgraded=include_upgraded)


def _build_temari_113_hif_p_items(
    upgraded: Optional[bool] = None,
    *,
    include_upgraded: bool = True,
) -> List[PItemConfig]:
    """Build Logic p_idol_id=113 ([がむしゃらに行こう！] 月村 手毬) unique P-items."""
    base_item = PItemConfig(
        item_id=343,
        name="高くジャンプ！",
        rarity="SSR",
        mode="stage",
        source_type="pIdol",
        description="2回スキルカードを使用する度、元気+5・好印象増加量+50%（1ターン）・固定体力消費1（レッスン内2回）",
        dsl_effects="at:cardUsed { if:turnCardsUsed%2==1 { genki+=5; setGoodImpressionTurnsBuff(0.5, 1); fixedStamina-=1 }; limit:2 }",
        trigger_on_nth_card_in_turn=2,
        grant_genki=5,
        grant_gi_gain_buff=0.5,
        grant_gi_gain_buff_ttl=1,
        stamina_cost_on_trigger=1,
        max_triggers=2,
    )
    upgraded_item = PItemConfig(
        item_id=344,
        name="高くジャンプ！+",
        rarity="SSR",
        mode="stage",
        source_type="pIdol",
        description="2回スキルカードを使用する度、元気+7・好印象増加量+50%（1ターン）（レッスン内2回）",
        dsl_effects="at:cardUsed { if:turnCardsUsed%2==1 { genki+=7; setGoodImpressionTurnsBuff(0.5, 1) }; limit:2 }",
        trigger_on_nth_card_in_turn=2,
        grant_genki=7,
        grant_gi_gain_buff=0.5,
        grant_gi_gain_buff_ttl=1,
        stamina_cost_on_trigger=0,
        max_triggers=2,
    )
    return _select_p_item_variants(base_item, upgraded_item, upgraded=upgraded, include_upgraded=include_upgraded)


def build_last_run_hif_preset(
    db: Optional[GakumasDB] = None,
    stage: str = "round2",
) -> BattleConfig:
    """
    Build H.I.F 本戦 battle configuration from the previous live run
    ([ガラクタロード] 秦谷 美鈴, p_idol_id=163) under alignment rules:
    - All skill cards upgraded (+); no customizations except #127/#129/#159 opening hand
    - All 8 equipped P-items loaded (stage + produce-phase)
    - Initial GI=6, Mot=6 fixed
    - Once-per-memory trigger limits per card instance
    """
    own_db = db is None
    active_db = db or GakumasDB("gakumas_library.db")
    try:
        stage_l = (stage or "round2").lower()

        # Tuple: (card_id, force_initial_hand, exiles_trouble_once, free_extra_use_once)
        if stage_l == "round1":
            deck_specs: List[Tuple[int, bool, bool, bool]] = [
                (920, False, False, False),  # ありのままのわたし+
                (922, False, False, False),  # 認めてくれるひと+
                (159, True, False, False),   # アイドル魂+ (固有開局手札)
                (129, True, True, False),    # ワクワクが止まらない+ (開局手札 + メモリー除外眠気 1回)
                (127, True, False, False),   # ファンシーチャーム+ (開局手札)
                (137, False, False, True),   # やる気は満点+ (メモリー再動 +1使用数 1回)
                (181, False, False, False),  # 虹色ドリーマー+
                (713, False, False, False),  # 気まぐれハート+
                (23, False, False, False),   # 眠気 (トラブル)
            ]
            drink_ids = [14, 13, 14, 25]
            schedule = [
                TurnMultiplierSpec("Vo", 44.10),
                TurnMultiplierSpec("Vo", 44.10),
                TurnMultiplierSpec("Da", 25.88),
                TurnMultiplierSpec("Vi", 50.85),
                TurnMultiplierSpec("Vi", 50.85),
                TurnMultiplierSpec("Vo", 44.10),
                TurnMultiplierSpec("Da", 25.88),
                TurnMultiplierSpec("Vi", 50.85),
                TurnMultiplierSpec("Vo", 44.10),
            ]
            stamina = 44
            init_gi = 6
            init_mot = 6
            stage_name = "H.I.F 本戦 ラウンド1 (9回合)"
            total_turns = 9
            idol_stats = {"vocal": 2444, "dance": 1468, "visual": 2463}
            p_items = _build_hif_p_items(include_cheering_stick=False)
        else:
            # Round 2 22-card aligned deck: 21 upgraded (+) skill cards + 1 #23 眠気
            deck_specs = [
                (920, False, False, False),  # ありのままのわたし+ (固有1)
                (922, False, False, False),  # 認めてくれるひと+ (固有2)
                (159, True, False, False),   # アイドル魂+ (固有開始時手札)
                (129, True, True, False),    # ワクワクが止まらない+ (開始時手札 + メモリー無料除外眠気 1回)
                (127, True, False, False),   # ファンシーチャーム+ (開始時手札)
                (299, False, True, False),   # オトメゴコロ+ (可重複, メモリー無料除外眠気 僅第1次発動)
                (297, False, True, False),   # 止められない想い+ (メモリー無料除外眠気 1回)
                (137, False, False, True),   # やる気は満点+ (#1 メモリー首次+1使用数 1回)
                (137, False, False, False),  # やる気は満点+ (#2 授業追加分・無メモリー再動)
                (778, False, False, False),  # びしっとキメ顔+
                (305, False, False, False),  # 輝くキミへ+
                (617, False, False, False),  # 対象、ロックオン+
                (521, False, False, False),  # 夢色リップ+
                (181, False, False, False),  # 虹色ドリーマー+
                (713, False, False, False),  # 気まぐれハート+ (戦中生成 #23 眠気)
                (161, False, False, False),  # 仕切り直し+
                (171, False, False, False),  # 私がスター+
                (99, False, False, False),   # アイドル宣言+
                (173, False, False, False),  # 星屑センセーション+
                (179, False, False, False),  # トキメキ+
                (175, False, False, False),  # ノートの端の決意+
                (23, False, False, False),   # 眠気 (初期編成トラブル)
            ]
            drink_ids = [13, 25, 25, 25]
            randomize_sched = True
            sched_attr_mults = (("Vo", 40.0), ("Vi", 35.0), ("Da", 20.0))
            sched_counts = (6, 3, 3)
            # Sample schedule obeying rule: Vo=4000%(6T), Vi=3500%(3T), Da=2000%(3T);
            # T12 fixed Vo 4000%, T10/T11 never Vo, T1..T9 randomized per battle seed.
            schedule = generate_stage_turn_schedule(
                random.Random(0),
                attr_multipliers=sched_attr_mults,
                counts=sched_counts,
            )
            stamina = 33
            init_gi = 6
            init_mot = 6
            stage_name = "H.I.F 本戦 ラウンド2 (12回合)"
            total_turns = 12
            idol_stats = {"vocal": 2730, "dance": 1572, "visual": 1849}
            p_items = _build_hif_p_items(include_cheering_stick=True)

        if stage_l == "round1":
            randomize_sched = False
            sched_attr_mults = (("Vi", 50.85), ("Vo", 44.10), ("Da", 25.88))
            sched_counts = (3, 4, 2)

        deck: List[CardConfig] = [
            _make_card_config(
                active_db,
                cid,
                force_initial_hand_override=force_init,
                exiles_trouble_on_play=exile_once,
                free_extra_use_first_play=extra_once,
            )
            for cid, force_init, exile_once, extra_once in deck_specs
        ]

        drinks = [_make_drink_config(active_db, did) for did in drink_ids]
        notes = [
            "全技能卡按全升级(+)載入，不額外計算カスタマイズ，僅保留 #127 ファンシーチャーム+ / #129 ワクワクが止まらない+ (及固有 #159) 開局入手法効果。",
            "初期パネル固定: 好印象 GI=6, やる気 Mot=6 (戰前サポ/H.I.F効果已固定折算於此)。",
            "每個回憶(メモリー)の『眠気除外 / 免費+1使用數』全場僅觸發1次: 即使重複卡 #299 オトメゴコロ+ 也僅第1次打出觸發除外; 僅編入槽1張 #137 やる気は満点+ 帶1次免費+1使用數。",
            "裝備全8個P道具已齊全載入: 戰中觸發3件 (#509 星々を統べる輝き+, #404 咲季の完全食・改, #429 H.I.F応援棒（黄）) + 育成期/入場合計5件 (#436 ポーチ（黄）, #447 H.I.Fワッペン, #61 美鈴からの贈り物, #510 過激め？チョイス, #487 素敵なお仕事)。",
            "場地倍率按默認三維排序配置: Vo 4000%(6T) / Vi 3500%(3T) / Da 2000%(3T); 第12回合固定 Vo 4000% (加賽T13沿用), 倒數第2/3回合(T10/T11)不出現 Vo, 其餘回合隨機分配。",
        ]
        return BattleConfig(
            scenario_id="hif_honsen",
            stage_name=stage_name,
            p_idol_id=163,
            idol_name="[ガラクタロード] 秦谷 美鈴",
            plan="logic",
            idol_stats=idol_stats,
            initial_stamina=stamina,
            max_stamina=44,
            initial_genki=0,
            initial_good_impression=init_gi,
            initial_motivation=init_mot,
            initial_score_buff=0.0,
            total_turns=total_turns,
            turn_schedule=schedule,
            randomize_turn_schedule=randomize_sched,
            turn_schedule_attr_multipliers=sched_attr_mults,
            turn_schedule_counts=sched_counts,
            deck=deck,
            drinks=drinks,
            p_items=p_items,
            extra_notes=notes,
        )
    finally:
        if own_db:
            active_db.close()


class HeadlessBattleSimulator:
    """Fast headless simulator executing gakumas-tools JSON ASTs and zone rules."""

    MAX_HAND_SIZE = 5
    OPENING_DRAW = 3
    TURN_DRAW = 3
    KIMEGAO_PLAY_MAX_TURNS_REMAINING = LogicBattleRules.KIMEGAO_PLAY_MAX_TURNS_REMAINING
    SENOBI_PLAY_MIN_TURNS_REMAINING = LogicBattleRules.SENOBI_PLAY_MIN_TURNS_REMAINING
    SENOBI_PLAY_MAX_TURNS_REMAINING = LogicBattleRules.SENOBI_PLAY_MAX_TURNS_REMAINING

    @property
    def plan_rules(self) -> BasePlanBattleRules:
        """Return independent battle rules for this battle's produce plan."""
        return get_plan_rules(getattr(self, "plan", None) or self.config.plan)

    def __init__(
        self,
        config: BattleConfig,
        db: Optional[GakumasDB] = None,
        seed: int = 0,
        *,
        record_logs: bool = True,
        card_cfg_cache: Optional[Dict[Tuple[Any, ...], CardConfig]] = None,
    ):
        self.config = config
        self._owns_db = db is None
        self.db = db or GakumasDB("gakumas_library.db")
        self._record_logs = record_logs
        self._card_cfg_cache: Dict[Tuple[Any, ...], CardConfig] = (
            card_cfg_cache if card_cfg_cache is not None else {}
        )
        for cfg in config.deck:
            key = (
                cfg.card_id,
                cfg.force_initial_hand,
                cfg.exiles_trouble_on_play,
                cfg.free_extra_use_first_play,
                cfg.memory_extra_use_limit,
                cfg.memory_draw_on_play,
                tuple(sorted(cfg.customizations.items())),
                tuple(sorted((str(k), v) for k, v in cfg.custom_modifiers.items())),
            )
            self._card_cfg_cache.setdefault(key, cfg)
        self.rng = random.Random(seed)
        self.seed = seed

        self.turn = 1
        self.turns_elapsed = 0
        self.turns_remaining = config.total_turns
        self.card_uses_remaining = 1
        self.stamina = config.initial_stamina
        self.max_stamina = config.max_stamina
        self.genki = config.initial_genki
        self.consumed_genki: int = 0
        self.consumed_stamina: int = 0
        self.consumed_good_impression_turns: int = 0
        self.extra_turns_granted: int = 0
        self.score = 0
        self.buffs: Dict[str, int] = {
            "goodImpressionTurns": config.initial_good_impression,
            "motivation": config.initial_motivation,
            "halfCostTurns": 0,
            "doubleCostTurns": 0,
            "doubleBuffCostTurns": 0,
            "nullifyDebuff": 0,
            "nullifyGenkiTurns": 0,
            "noActiveTurns": 0,
            "noMentalTurns": 0,
            "noGoodConditionTurnsTurns": 0,
            "noConcentrationTurns": 0,
            "noGoodImpressionTurnsTurns": 0,
            "noMotivationTurns": 0,
            "uneaseTurns": 0,
            "lockStanceTurns": 0,
            "noFullPowerTurns": 0,
            "noCardUseTurns": 0,
            "goodConditionTurns": config.initial_good_condition,
            "perfectConditionTurns": config.initial_perfect_condition,
            "poorConditionTurns": 0,
            "concentration": config.initial_concentration,
            "nullifyCostCards": 0,
            "nullifyCostActiveCards": 0,
            "prideTurns": 0,
            "fullPowerCharge": max(0, int(config.initial_full_power_charge or 0)),
        }
        self._is_anomaly_plan: bool = str(config.plan or "").strip().lower() == "anomaly"
        self.cumulative_full_power_charge: int = max(0, int(config.initial_full_power_charge or 0))
        self.stance: str = "none"
        self.prev_stance: str = "none"
        self._just_released_full_power: bool = False
        self.strength_times: int = 0
        self.preservation_times: int = 0
        self.full_power_times: int = 0
        self.stance_changed_by_direct_effect_times: int = 0
        self.enthusiasm: int = 0
        self.enthusiasm_multiplier: float = 1.0
        self.enthusiasm_extension_turns: int = 0
        self._enthusiasm_active_turn: int = -1
        self.timed_buff_cost_increase: List[Tuple[int, int, bool]] = []
        self.perm_enthusiasm_bonus: int = 0
        self.timed_enthusiasm_bonus: List[Tuple[int, int, bool]] = []
        self.perm_enthusiasm_buff: float = 0.0
        self.timed_enthusiasm_buff: List[Tuple[float, int, bool]] = []
        self.perm_fp_charge_buff: float = 0.0
        self.timed_fp_charge_buff: List[Tuple[float, int, bool]] = []
        self.timed_fp_charge_addition_buffs: List[Tuple[int, int, bool]] = []
        self.perm_fp_effect_buff: float = 0.0
        self.timed_fp_effect_buff: List[Tuple[float, int, bool]] = []
        self.perm_strength_effect_buff: float = 0.0
        self.timed_strength_effect_buff: List[Tuple[float, int, bool]] = []
        self._this_card_held: bool = False
        self._deferred_in_play_growth: List[Tuple[CardInstance, str, str, float]] = []
        self.perm_gi_effect_buff = 0.0
        self.perm_score_buff = config.initial_score_buff
        self.concentration_multiplier: float = 1.0
        self.good_condition_multiplier: float = 1.0
        self.motivation_multiplier: float = 1.0
        self.perm_conc_effect_buff: float = 0.0
        self.perm_gc_gain_buff: float = 0.0
        self.perm_conc_gain_buff: float = 0.0
        # Timed buffs store (amount, remaining_turns, fresh) matching BuffManager.js
        self.timed_gi_effect_buffs: List[Tuple[float, int, bool]] = []
        self.timed_gi_gain_buffs: List[Tuple[float, int, bool]] = []
        self.timed_gi_addition_buffs: List[Tuple[int, int, bool]] = []
        self.timed_score_buffs: List[Tuple[float, int, bool]] = []
        self.timed_extra_gi_eot: List[Tuple[int, int, bool]] = []
        self.timed_conc_effect_buffs: List[Tuple[float, int, bool]] = []
        self.timed_gc_gain_buffs: List[Tuple[float, int, bool]] = []
        self.timed_gc_addition_buffs: List[Tuple[int, int, bool]] = []
        self.timed_conc_gain_buffs: List[Tuple[float, int, bool]] = []
        self.timed_conc_addition_buffs: List[Tuple[int, int, bool]] = []
        self.timed_mot_addition_buffs: List[Tuple[int, int, bool]] = []
        self.timed_mot_gain_buffs: List[Tuple[float, int, bool]] = []
        self.timed_score_debuffs: List[Tuple[float, int, bool]] = []
        self.metamorphosis: str = "none"
        self.good_condition_turns_delta: int = 0
        self.concentration_delta: int = 0
        self.good_impression_turns_delta: int = 0
        self.motivation_delta: int = 0
        self.genki_delta: int = 0
        self.stamina_delta: int = 0
        self.fresh_turn_stat_buffs: set[str] = set()
        self.in_unfresh_phase: bool = True

        self.double_card_effect_cards = 0
        self._retrigger_claimed_this_card: bool = False
        self.turn_cards_used = 0
        self.cards_used = 0
        self.active_cards_used = 0
        self.phase: Optional[str] = None
        self.parent_phase: Optional[str] = None
        self._current_change_is_direct: bool = False
        self._active_reservation_is_card: bool = False
        self._reactive_phase_depth: int = 0
        self._in_fp_charge_increased: bool = False
        self._free_card_uses: int = 0
        self._buff_cost_consumed: bool = False

        self.p_item_gi_counters: Dict[int, int] = {it.item_id: 0 for it in config.p_items}
        self.p_item_mot_counters: Dict[int, int] = {it.item_id: 0 for it in config.p_items}
        self.p_item_active_gi_counters: Dict[int, int] = {it.item_id: 0 for it in config.p_items}
        self.p_item_sense_gc_counters: Dict[int, int] = {it.item_id: 0 for it in config.p_items}
        self.p_item_mental_conc_counters: Dict[int, int] = {it.item_id: 0 for it in config.p_items}
        self.p_item_effect_card_counters: Dict[int, int] = {it.item_id: 0 for it in config.p_items}
        self.p_item_trigger_counts: Dict[int, int] = {it.item_id: 0 for it in config.p_items}
        self.p_item_milestones_fired: set[Tuple[int, int]] = set()
        # Once-per-memory-card-instance (uid) and stage-wide base_id tracking
        self.memory_extra_used_uids: set[int] = set()
        self.memory_exile_used_uids: set[int] = set()
        self.memory_extra_used_base_ids: set[int] = set()
        self.memory_extra_use_counts: Dict[int, int] = {}
        self.memory_exile_used_base_ids: set[int] = set()
        self.memory_triggers_log: List[str] = []
        self.card_effect_counters: Dict[int, int] = {}
        self.card_turn_counters: Dict[int, int] = {}
        self._next_counter_key: int = -100000

        self._has_any_motivation_card: bool = False
        self.next_uid = 1
        self._all_instances: Dict[int, CardInstance] = {}
        self.hand: List[CardInstance] = []
        self.draw_pile: List[CardInstance] = []
        self.pinned_top_deck_count: int = 0
        self.discard_pile: List[CardInstance] = []
        self.exhaust_pile: List[CardInstance] = []
        self.held_pile: List[CardInstance] = []
        self.in_play_card: Optional[CardInstance] = None
        self.used_card: Optional[CardInstance] = None
        self.last_used_card: Optional[CardInstance] = None
        self.moved_card: Optional[CardInstance] = None
        self.available_drinks: List[DrinkConfig] = list(config.drinks)

        self.triggers: List[ActiveTrigger] = []
        self.reshuffle_count = 0
        self.cards_played_log: List[str] = []
        self.drinks_used_log: List[str] = []
        self.turn_logs: List[str] = []

        if config.randomize_turn_schedule:
            self.turn_schedule: List[TurnMultiplierSpec] = generate_stage_turn_schedule(
                self.rng,
                attr_multipliers=config.turn_schedule_attr_multipliers,
                counts=config.turn_schedule_counts,
            )
        else:
            self.turn_schedule = list(config.turn_schedule)

        self._setup_initial_zones_and_passives()

    def close(self) -> None:
        if self._owns_db:
            self.db.close()

    def _get_card_config_cached(
        self,
        card_id: int,
        *,
        force_initial_hand_override: Optional[bool] = None,
        exiles_trouble_on_play: bool = False,
        free_extra_use_first_play: bool = False,
        memory_extra_use_limit: int = 0,
        memory_draw_on_play: int = 0,
        customizations: Optional[Dict[int, int]] = None,
        custom_modifiers: Optional[Dict[str, Any]] = None,
    ) -> CardConfig:
        key = (
            card_id,
            force_initial_hand_override,
            exiles_trouble_on_play,
            free_extra_use_first_play,
            memory_extra_use_limit,
            memory_draw_on_play,
            tuple(sorted((customizations or {}).items())),
            tuple(sorted((str(k), v) for k, v in (custom_modifiers or {}).items())),
        )
        cfg = self._card_cfg_cache.get(key)
        if cfg is None:
            cfg = _make_card_config(
                self.db,
                card_id,
                force_initial_hand_override=force_initial_hand_override,
                exiles_trouble_on_play=exiles_trouble_on_play,
                free_extra_use_first_play=free_extra_use_first_play,
                memory_extra_use_limit=memory_extra_use_limit,
                memory_draw_on_play=memory_draw_on_play,
                customizations=customizations,
                custom_modifiers=custom_modifiers,
            )
            self._card_cfg_cache[key] = cfg
        return cfg

    def _new_instance(self, cfg: CardConfig) -> CardInstance:
        inst = CardInstance(uid=self.next_uid, cfg=cfg)
        self.next_uid += 1
        self._all_instances[inst.uid] = inst
        if cfg._is_motivation_gainer or cfg._has_motivation_cost:
            self._has_any_motivation_card = True
        return inst

    def _query_basic_padding_card_ids(self) -> List[int]:
        try:
            rows = self.db.connection.execute(
                "SELECT id FROM cards WHERE rarity='N' AND upgraded=0 AND plan IN (?, 'free') AND name LIKE '%基本%' ORDER BY id",
                (self.config.plan.lower(),),
            ).fetchall()
            ids = [int(r["id"]) for r in rows]
            if ids:
                return ids
        except Exception:
            pass
        return [1, 3, 13, 19, 21]

    def _register_passive_effects_for_card(self, inst: CardInstance) -> None:
        effects = inst.cfg.parsed_effects.get("effects") or []
        if effects or inst.cfg.base_id in (919, 819):
            self.card_effect_counters.setdefault(inst.uid, 0)
            self.card_turn_counters.setdefault(inst.uid, 0)
        has_before_turn_reset = False
        for eff in effects:
            phase = eff.get("phase")
            if not phase:
                continue
            eff_conds = list(eff.get("conditions") or [])
            eff_actions = list(eff.get("actions") or [])
            eff_nested = list(eff.get("effects") or [])
            if str(phase) == "beforeStartOfTurn" and any(
                isinstance(a, dict) and a.get("lhs") == "effectCounter" and a.get("lhsName") == "turn"
                for a in eff_actions
            ):
                has_before_turn_reset = True

            # #819/#820 わたしを支える言葉(+) spec: "2回まで・ターン内1回まで".
            # Inject per-turn effectCounter(turn) guard if omitted from DB AST (mirroring #919).
            if inst.cfg.base_id == 819 and str(phase) == "motivationIncreased":
                has_replay_call = any(
                    isinstance(a, dict)
                    and a.get("type") == "call"
                    and a.get("name") in ("useRandomCardFree", "useRandomFree")
                    for a in eff_actions
                )
                if has_replay_call:
                    cond_json = json.dumps(eff_conds)
                    if '"turn"' not in cond_json:
                        eff_conds.append(
                            {
                                "type": "comparison",
                                "op": "==",
                                "left": {
                                    "type": "call",
                                    "name": "effectCounter",
                                    "target": None,
                                    "args": [{"type": "identifier", "name": "turn"}],
                                },
                                "right": {"type": "number", "value": 0},
                            }
                        )
                    has_turn_inc = any(
                        isinstance(a, dict)
                        and a.get("lhs") == "effectCounter"
                        and a.get("lhsName") == "turn"
                        for a in eff_actions
                    )
                    if not has_turn_inc:
                        eff_actions.insert(
                            0,
                            {
                                "type": "assignment",
                                "lhs": "effectCounter",
                                "lhsName": "turn",
                                "op": "+=",
                                "rhs": {"type": "number", "value": 1},
                            },
                        )

            self.triggers.append(
                ActiveTrigger(
                    owner_name=inst.cfg.name,
                    owner_uid=inst.uid,
                    phase=str(phase),
                    conditions=eff_conds,
                    actions=eff_actions,
                    effects=eff_nested,
                    targets=list(eff.get("targets") or []),
                    limit=int(eff["limit"]) if eff.get("limit") is not None else None,
                    ttl=int(eff["ttl"]) if eff.get("ttl") is not None else None,
                    delay=int(eff["delay"]) if eff.get("delay") is not None else None,
                    is_passive_card_effect=True,
                    grants_double_card_effect=_actions_grant_double_card_effect(eff_actions, eff_nested),
                    group=int(eff.get("group", 0) or 0),
                )
            )
        if inst.cfg.base_id == 819 and effects and not has_before_turn_reset:
            self.triggers.append(
                ActiveTrigger(
                    owner_name=inst.cfg.name,
                    owner_uid=inst.uid,
                    phase="beforeStartOfTurn",
                    conditions=[],
                    actions=[
                        {
                            "type": "assignment",
                            "lhs": "effectCounter",
                            "lhsName": "turn",
                            "op": "=",
                            "rhs": {"type": "number", "value": 0},
                        }
                    ],
                    effects=[],
                    limit=None,
                    ttl=None,
                    delay=None,
                    is_passive_card_effect=True,
                    grants_double_card_effect=False,
                )
            )

    def _setup_initial_zones_and_passives(self) -> None:
        self.in_unfresh_phase = True
        init_cards: List[CardInstance] = []
        rest_cards: List[CardInstance] = []
        for cfg in self.config.deck:
            inst = self._new_instance(cfg)
            self._register_passive_effects_for_card(inst)
            if cfg.force_initial_hand:
                init_cards.append(inst)
            else:
                rest_cards.append(inst)

        # startOfStage P-item (#429 H.I.F応援棒（黄）): pad basic cards up to min deck size if < 22
        total_cards = len(init_cards) + len(rest_cards)
        for it in self.config.p_items:
            if it.mode != "stage" or it.pad_deck_to_min_cards <= 0:
                continue
            if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                continue
            if total_cards < it.pad_deck_to_min_cards:
                needed = it.pad_deck_to_min_cards - total_cards
                basic_ids = self._query_basic_padding_card_ids()
                for _ in range(needed):
                    bcid = self.rng.choice(basic_ids)
                    bcfg = self._get_card_config_cached(bcid)
                    binst = self._new_instance(bcfg)
                    self._register_passive_effects_for_card(binst)
                    rest_cards.append(binst)
                self.p_item_trigger_counts[it.item_id] += 1
                total_cards += needed

        self.rng.shuffle(rest_cards)
        self.draw_pile = init_cards + rest_cards
        init_score_growth = int(getattr(self.config, "initial_card_score_growth", 0) or 0)
        if init_score_growth > 0:
            for inst in self._all_instances.values():
                if _card_can_apply_growth(inst.cfg, "g.score"):
                    inst.growth["g.score"] = float(inst.growth.get("g.score", 0.0) or 0.0) + float(init_score_growth)
        self._register_dsl_p_item_triggers()
        self._fire_phase("startOfStage", is_direct=False)
        self._fire_phase("afterStartOfStage", is_direct=False)
        self._start_turn(is_first_turn=True)

    def _register_dsl_p_item_triggers(self) -> None:
        """Compile and register generic DSL triggers for stage P-items without hardcoded handlers."""
        for it in self.config.p_items:
            if it.mode != "stage" or not (it.dsl_effects or "").strip():
                continue
            if _p_item_uses_hardcoded_handler(it):
                continue
            ckey = -int(it.item_id)
            self.card_effect_counters.setdefault(ckey, 0)
            self.card_turn_counters.setdefault(ckey, 0)
            for blk in parse_p_item_dsl(it.dsl_effects):
                phase = str(blk.get("phase") or "")
                if not phase:
                    continue
                counts_trig = bool(blk.get("counts_as_p_item_trigger", True))
                blk_actions = list(blk.get("actions") or [])
                blk_effects = list(blk.get("effects") or [])
                blk_targets = list(blk.get("targets") or [])
                is_pure_card_growth_sos = (
                    bool(blk_actions)
                    and not blk_effects
                    and all(
                        (
                            isinstance(a, dict)
                            and str(a.get("type") or "") == "target_growth"
                            and bool(a.get("actions"))
                            and all(
                                isinstance(sa, dict)
                                and str(sa.get("lhs") or "").startswith("g.")
                                for sa in (a.get("actions") or ())
                            )
                        )
                        or (
                            bool(blk_targets)
                            and isinstance(a, dict)
                            and str(a.get("lhs") or "").startswith("g.")
                        )
                        for a in blk_actions
                    )
                )
                if phase == "startOfStage" and self.config.skip_start_of_stage_stat_items and not is_pure_card_growth_sos:
                    continue
                self.triggers.append(
                    ActiveTrigger(
                        owner_name=it.name,
                        owner_uid=-int(it.item_id),
                        phase=phase,
                        conditions=list(blk.get("conditions") or []),
                        actions=blk_actions,
                        effects=blk_effects,
                        targets=list(blk.get("targets") or []),
                        limit=int(blk["limit"]) if blk.get("limit") is not None else None,
                        ttl=int(blk["ttl"]) if blk.get("ttl") is not None else None,
                        delay=int(blk["delay"]) if blk.get("delay") is not None else None,
                        is_passive_card_effect=False,
                        is_card_reservation=False,
                        grants_double_card_effect=_actions_grant_double_card_effect(blk_actions, blk_effects),
                        counter_key=ckey,
                        p_item_id=int(it.item_id) if counts_trig else None,
                        group=int(blk.get("group", 0) or 0),
                    )
                )

    def _start_turn(self, *, is_first_turn: bool = False) -> None:
        self.card_uses_remaining = 1
        self.turn_cards_used = 0
        self.in_unfresh_phase = True
        effects_before_turn_start = len(self.triggers)
        self.prev_stance = "fullPower" if self._just_released_full_power else "none"
        self._just_released_full_power = False
        entered_fp = False
        if (
            int(self.buffs.get("lockStanceTurns", 0) or 0) == 0
            and int(self.buffs.get("noFullPowerTurns", 0) or 0) == 0
            and int(self.buffs.get("fullPowerCharge", 0) or 0) >= 10
        ):
            self._set_buff_value("fullPowerCharge", int(self.buffs.get("fullPowerCharge", 0) or 0) - 10)
            self._set_stance("fullPower")
            entered_fp = self.stance == "fullPower"
        self._fire_phase("beforeStartOfTurn", is_direct=False)
        self._fire_phase("startOfTurn", is_direct=False)
        # Rule #4: 1) Draw guaranteed 3 base cards -> 2) If entering Full Power, +1 use & move held->hand (cap 5) -> 3) Extra draws / force_initial_hand
        self.draw_cards(self.TURN_DRAW)
        if entered_fp:
            self.card_uses_remaining += 1
            self._move_held_cards_to_hand()
        if is_first_turn:
            for _ in range(2):
                if len(self.hand) >= self.MAX_HAND_SIZE or not self.draw_pile:
                    break
                if self.draw_pile[0].cfg.force_initial_hand:
                    self.draw_cards(1)
                else:
                    break
        self._fire_phase("afterStartOfTurn", is_direct=False)
        self._fire_phase("turn", registered_before=effects_before_turn_start, is_direct=False)
        self._fire_phase("everyTurn", is_direct=False)
        self.in_unfresh_phase = False

    def current_turn_spec(self) -> TurnMultiplierSpec:
        idx = self.turn - 1
        if 0 <= idx < len(self.turn_schedule):
            return self.turn_schedule[idx]
        if self.turn_schedule:
            return self.turn_schedule[-1]
        return TurnMultiplierSpec("Vo", 1.0)

    def _extend_turn_schedule_for_extra_turns(self) -> None:
        needed = max(0, (self.turn - 1) + int(self.turns_remaining))
        while self.turn_schedule and len(self.turn_schedule) < needed:
            tail = self.turn_schedule[-1]
            self.turn_schedule.append(TurnMultiplierSpec(tail.attribute, tail.multiplier))

    @staticmethod
    def _extract_required_used_card_base_id(conds: List[Dict[str, Any]]) -> Optional[int]:
        """Return baseId required by `usedCardBaseId == N` inside trigger conditions, if any."""
        def _walk(node: Any) -> Optional[int]:
            if not isinstance(node, dict):
                return None
            nt = node.get("type")
            if nt == "comparison" and node.get("op") == "==":
                l_n, r_n = node.get("left") or {}, node.get("right") or {}
                if l_n.get("type") == "identifier" and l_n.get("name") == "usedCardBaseId" and r_n.get("type") == "number":
                    return int(float(r_n.get("value") or 0))
                if r_n.get("type") == "identifier" and r_n.get("name") == "usedCardBaseId" and l_n.get("type") == "number":
                    return int(float(l_n.get("value") or 0))
            if nt == "binary" and node.get("op") == "&":
                return _walk(node.get("left")) or _walk(node.get("right"))
            return None

        for c in conds or ():
            found = _walk(c)
            if found:
                return found
        return None

    def _card_pending_extra_turns(self, inst: CardInstance) -> int:
        et = int(getattr(inst.cfg, "_unconditional_extra_turns", 0) or 0)
        if inst.cfg.base_id == 728:
            et += (
                (1 if self.preservation_times >= 2 else 0)
                + (1 if self.strength_times >= 2 else 0)
                + (1 if self.full_power_times >= 2 else 0)
            )
        return et

    def _card_retrigger_charges_by_base_id(self) -> Dict[int, int]:
        charges: Dict[int, int] = {}
        for tr in self.triggers:
            if tr.owner_uid >= 0 or tr.limit is None or not tr.grants_double_card_effect:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            rem_tr = max(0, int(tr.limit) - int(tr.triggers_count or 0))
            if rem_tr <= 0:
                continue
            req_bid = self._extract_required_used_card_base_id(tr.conditions)
            if req_bid is not None:
                charges[req_bid] = charges.get(req_bid, 0) + rem_tr
        return charges

    def pending_extra_turns(self) -> int:
        pending = 0
        for it in (self.config.p_items or ()):
            if it.mode == "stage" and int(getattr(it, "grant_extra_turns", 0) or 0) > 0 and it.max_triggers is not None:
                rem_trig = max(0, int(it.max_triggers) - int(self.p_item_trigger_counts.get(it.item_id, 0) or 0))
                pending += rem_trig * int(it.grant_extra_turns)
        for tr in self.triggers:
            if tr.owner_uid >= 0 or tr.limit is None:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            rem_tr = max(0, int(tr.limit) - int(tr.triggers_count or 0))
            if rem_tr <= 0:
                continue
            req_bid = self._extract_required_used_card_base_id(tr.conditions)
            if req_bid is not None and not self.has_unexhausted_card_family(req_bid):
                continue
            for act in (tr.actions or ()):
                if (
                    isinstance(act, dict)
                    and act.get("type") == "assignment"
                    and act.get("lhs") == "turnsRemaining"
                    and act.get("op") == "+="
                ):
                    rhs = act.get("rhs")
                    amt = int(float(rhs.get("value", 1))) if isinstance(rhs, dict) and rhs.get("type") == "number" else 1
                    pending += rem_tr * max(0, amt)
        raw_rem = int(self.turns_remaining)
        if raw_rem > 0:
            retrigger_charges = self._card_retrigger_charges_by_base_id()
            # In-hand extra-turn cards (#170/#171 私がスター(+), #954/#955 伝われ～～～っ！(+), #728):
            # on raw_rem <= 2 require can_play_card() so unplayable copies never lock out #153/#619 on the final turn.
            for inst in self.hand:
                et = self._card_pending_extra_turns(inst)
                if et <= 0:
                    continue
                if raw_rem <= 2 and not self.can_play_card(inst):
                    continue
                add = et
                bid = inst.cfg.base_id
                if retrigger_charges.get(bid, 0) > 0:
                    add += et
                    retrigger_charges[bid] -= 1
                pending += add
            # Deck/discard/held extra-turn cards only count when raw_rem >= 2 (future draw phases exist).
            if raw_rem >= 2:
                for zone in (self.draw_pile, self.discard_pile, self.held_pile):
                    for inst in zone:
                        et = self._card_pending_extra_turns(inst)
                        if et <= 0:
                            continue
                        add = et
                        bid = inst.cfg.base_id
                        if retrigger_charges.get(bid, 0) > 0:
                            add += et
                            retrigger_charges[bid] -= 1
                        pending += add
            # Usable extra-turn drinks (#28 初星湯) can be drunk immediately on any turn including raw_rem == 1.
            for dr in self.available_drinks:
                et_d = int(getattr(dr, "_unconditional_extra_turns", 0) or 0)
                if et_d > 0 and self.can_use_drink(dr):
                    pending += et_d
        return pending

    def effective_turns_remaining(self) -> int:
        return int(self.turns_remaining) + self.pending_extra_turns()

    def total_gi_effect_buff(self) -> float:
        return self.perm_gi_effect_buff + sum(v for v, _, _ in self.timed_gi_effect_buffs)

    def total_gi_gain_buff(self) -> float:
        return sum(v for v, _, _ in self.timed_gi_gain_buffs)

    def total_score_buff(self) -> float:
        return self.perm_score_buff + sum(v for v, _, _ in self.timed_score_buffs)

    def extra_gi_eot_triggers(self) -> int:
        return sum(v for v, _, _ in self.timed_extra_gi_eot)

    def total_conc_effect_buff(self) -> float:
        return self.perm_conc_effect_buff + sum(v for v, _, _ in self.timed_conc_effect_buffs)

    def total_gc_gain_buff(self) -> float:
        return self.perm_gc_gain_buff + sum(v for v, _, _ in self.timed_gc_gain_buffs)

    def total_gc_addition_buff(self) -> int:
        return sum(int(v) for v, _, _ in self.timed_gc_addition_buffs)

    def total_conc_gain_buff(self) -> float:
        return self.perm_conc_gain_buff + sum(v for v, _, _ in self.timed_conc_gain_buffs)

    def total_conc_addition_buff(self) -> int:
        return sum(int(v) for v, _, _ in self.timed_conc_addition_buffs)

    def _compute_concentration_gain(self, base_amount: float) -> int:
        amt = float(base_amount)
        if amt <= 0.0:
            return 0
        raw_c = max(0.0, amt + float(self._metamorphosis_addition(amt)) + float(self.total_conc_addition_buff()))
        if raw_c <= 0.0:
            return 0
        return _safe_ceil(raw_c * (1.0 + max(0.0, self.total_conc_gain_buff())))

    def _grant_p_item_genki(self, base_genki: int, *, mot_mult: Optional[float] = None) -> None:
        if base_genki <= 0 or int(self.buffs.get("nullifyGenkiTurns", 0) or 0) > 0:
            return
        mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
        eff_mult = float(self.motivation_multiplier) if mot_mult is None else float(mot_mult)
        raw_g = float(base_genki) + float(mot_now) * eff_mult
        if int(self.buffs.get("uneaseTurns", 0) or 0) > 0:
            raw_g *= 0.67
        self.genki += _safe_ceil(raw_g)

    def total_mot_addition_buff(self) -> int:
        return sum(int(v) for v, _, _ in self.timed_mot_addition_buffs)

    def total_gi_addition_buff(self) -> int:
        return sum(int(v) for v, _, _ in self.timed_gi_addition_buffs)

    def total_fp_charge_addition_buff(self) -> int:
        return sum(int(v) for v, _, _ in self.timed_fp_charge_addition_buffs)

    def total_mot_gain_buff(self) -> float:
        return sum(float(v) for v, _, _ in self.timed_mot_gain_buffs)

    def total_score_debuff(self) -> float:
        return sum(float(v) for v, _, _ in self.timed_score_debuffs)

    def _metamorphosis_addition(self, amount: float) -> int:
        if amount <= 0.0:
            return 0
        if self.metamorphosis == "metamorphosisPreparation":
            return 1
        if self.metamorphosis == "metamorphosisPerformance":
            return -1
        return 0

    def _is_direct_change_context(self) -> bool:
        if self.phase in REACTIVE_CHANGE_PHASES:
            return False
        if self.phase in DIRECT_CHANGE_PHASES:
            return True
        return self._reactive_phase_depth == 0 and self._active_reservation_is_card

    def _has_active_phase_trigger(self, phase: str) -> bool:
        for tr in self.triggers:
            if tr.phase != phase:
                continue
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            if tr.delay is not None and tr.delay >= 0:
                continue
            return True
        return False

    def _fire_stamina_decreased_if_direct(self, lost: int) -> None:
        if lost <= 0:
            return
        is_direct = self._is_direct_change_context()
        if not is_direct and not self._has_active_phase_trigger("staminaDecreased"):
            return
        prev_sd = self.stamina_delta
        self.stamina_delta = -int(lost)
        try:
            self._fire_phase("staminaDecreased", is_direct=is_direct)
        finally:
            self.stamina_delta = prev_sd

    def _fire_genki_increased_if_direct(self, gained: int) -> None:
        if gained <= 0:
            return
        is_direct = self._is_direct_change_context()
        if not is_direct and not self._has_active_phase_trigger("genkiIncreased"):
            return
        prev_gd = self.genki_delta
        self.genki_delta = int(gained)
        try:
            self._fire_phase("genkiIncreased", is_direct=is_direct)
        finally:
            self.genki_delta = prev_gd

    def _fire_stat_increased(self, phase: str, delta_attr: str, delta: int, is_direct: bool) -> None:
        if delta <= 0:
            return
        if not is_direct and not self._has_active_phase_trigger(phase):
            return
        prev_d = getattr(self, delta_attr)
        setattr(self, delta_attr, int(delta))
        try:
            self._fire_phase(phase, is_direct=is_direct)
        finally:
            setattr(self, delta_attr, prev_d)

    def _remove_from_zone(self, zlist: List[CardInstance], inst: CardInstance) -> None:
        """Remove `inst` from `zlist` and keep `pinned_top_deck_count` synchronized."""
        if zlist is self.draw_pile:
            idx = self.draw_pile.index(inst)
            if idx < self.pinned_top_deck_count:
                self.pinned_top_deck_count = max(0, self.pinned_top_deck_count - 1)
            self.draw_pile.pop(idx)
        else:
            zlist.remove(inst)

    def _consume_stamina(self, amount: int) -> int:
        if amount <= 0 or self.stamina <= 0:
            return 0
        lost = min(self.stamina, int(amount))
        self.stamina -= lost
        self.consumed_stamina += lost
        self._fire_stamina_decreased_if_direct(lost)
        return lost

    def _set_buff_value(self, key: str, new_val: int) -> None:
        prev = int(self.buffs.get(key, 0) or 0)
        clamped = max(0, int(new_val))
        self.buffs[key] = clamped
        if key in EOT_DECREMENT_FIELDS:
            if prev == 0 and clamped > 0 and not self.in_unfresh_phase:
                self.fresh_turn_stat_buffs.add(key)

    @staticmethod
    def _merge_timed_buff(
        entries: List[Tuple[Any, int, bool]],
        val: Any,
        ttl: int,
        is_fresh: bool,
    ) -> None:
        """Mirror upstream BuffManager.setBuff: merge same-TTL entries while preserving existing fresh flag."""
        for i, (old_val, old_turns, old_fresh) in enumerate(entries):
            if old_turns == ttl:
                entries[i] = (old_val + val, old_turns, old_fresh)
                return
        entries.append((val, ttl, is_fresh))

    @staticmethod
    def _step_timed_buffs(entries: List[Tuple[Any, int, bool]]) -> List[Tuple[Any, int, bool]]:
        out: List[Tuple[Any, int, bool]] = []
        for val, turns, fresh in entries:
            if fresh:
                out.append((val, turns, False))
            elif turns > 1:
                out.append((val, turns - 1, False))
        return out

    @staticmethod
    def _stance_family(s: str) -> str:
        if s in ("preservation", "preservation2", "leisure"):
            return "preservation"
        if s in ("strength", "strength2"):
            return "strength"
        return s

    def _stance_cost_multiplier(self) -> float:
        st = self.stance
        if st in ("strength", "strength2"):
            return 2.0
        if st == "preservation":
            return 0.5
        if st == "preservation2":
            return 0.25
        if st == "leisure":
            return 0.0
        return 1.0

    @property
    def stance_changed_times(self) -> int:
        return int(self.strength_times + self.preservation_times + self.full_power_times)

    def total_enthusiasm_bonus(self) -> int:
        return int(self.perm_enthusiasm_bonus) + sum(int(v) for v, _t, _f in self.timed_enthusiasm_bonus)

    def total_enthusiasm_buff(self) -> float:
        return float(self.perm_enthusiasm_buff) + sum(float(v) for v, _t, _f in self.timed_enthusiasm_buff)

    def total_fp_charge_buff(self) -> float:
        return float(self.perm_fp_charge_buff) + sum(float(v) for v, _t, _f in self.timed_fp_charge_buff)

    def total_fp_effect_buff(self) -> float:
        return float(self.perm_fp_effect_buff) + sum(float(v) for v, _t, _f in self.timed_fp_effect_buff)

    def total_strength_effect_buff(self) -> float:
        return float(self.perm_strength_effect_buff) + sum(float(v) for v, _t, _f in self.timed_strength_effect_buff)

    def _add_enthusiasm(self, base_amt: float) -> None:
        if float(base_amt) > 0.0:
            gained = _safe_ceil(
                (float(base_amt) + float(self.total_enthusiasm_bonus()))
                * (1.0 + max(0.0, self.total_enthusiasm_buff()))
            )
            if gained > 0:
                self.enthusiasm += gained
                self._enthusiasm_active_turn = self.turn

    def _add_fixed_genki(self, amt: float) -> None:
        if float(amt) > 0.0:
            prev_g = self.genki
            self.genki = max(0, _safe_ceil(float(self.genki) + float(amt)))
            if self.genki > prev_g:
                self._fire_genki_increased_if_direct(self.genki - prev_g)

    def _deduct_fixed_stamina(self, amount: float) -> int:
        if float(amount) <= 0.0:
            return 0
        prev_s = self.stamina
        self.stamina = max(0, _safe_ceil(float(self.stamina) - float(amount)))
        if self.stamina < prev_s:
            lost = prev_s - self.stamina
            self.consumed_stamina += lost
            self._fire_stamina_decreased_if_direct(lost)
            return lost
        return 0

    def _add_full_power_charge(self, val: float) -> None:
        if float(val) <= 0.0:
            return
        gained = _safe_ceil(
            (float(val) + float(self.total_fp_charge_addition_buff()))
            * (1.0 + max(0.0, self.total_fp_charge_buff()))
        )
        if gained <= 0:
            return
        cur = int(self.buffs.get("fullPowerCharge", 0) or 0)
        self._set_buff_value("fullPowerCharge", cur + gained)
        self.cumulative_full_power_charge += gained
        if self._in_fp_charge_increased:
            return
        is_direct = self._is_direct_change_context()
        self._in_fp_charge_increased = True
        try:
            self._fire_phase("fullPowerChargeIncreased", is_direct=is_direct)
        finally:
            self._in_fp_charge_increased = False

    def _set_stance(self, raw_stance: str) -> None:
        raw_s = str(raw_stance or "none")
        # Locking rules: active Full Power only releases to "none"; lockStanceTurns blocks non-"none" changes
        if self.stance == "fullPower" and raw_s != "none":
            return
        if raw_s != "none" and int(self.buffs.get("lockStanceTurns", 0) or 0) > 0:
            return
        if raw_s == "fullPower" and int(self.buffs.get("noFullPowerTurns", 0) or 0) > 0:
            return
        # Rule #2: leisure (のんびり) cannot be overwritten/downgraded by preservation/preservation2
        if self.stance == "leisure" and raw_s in ("preservation", "preservation2"):
            return
        # Same-family auto-step
        if raw_s == "preservation" and self.stance in ("preservation", "preservation2"):
            target = "preservation2"
        elif raw_s == "strength" and self.stance in ("strength", "strength2"):
            target = "strength2"
        else:
            target = raw_s
        if target == self.stance:
            return

        old = self.stance
        self.prev_stance = old
        self.stance = target
        old_fam = self._stance_family(old)
        new_fam = self._stance_family(target)
        is_card_direct_sc = self._is_direct_change_context()
        is_direct_sc = is_card_direct_sc or (old != "fullPower" and target == "fullPower")

        # Rule #1 & #10: cross-family change settles 温存解除 -> fires stanceChanged -> increments counters
        if new_fam != old_fam:
            if old_fam == "preservation" and target != "none":
                if old == "preservation":
                    self._add_enthusiasm(5)
                    self.card_uses_remaining += 1
                elif old == "preservation2":
                    self._add_enthusiasm(8)
                    self._add_fixed_genki(5)
                    self.card_uses_remaining += 1
                elif old == "leisure":
                    self._add_fixed_genki(5)
                    self.card_uses_remaining += 1
                    if target == "fullPower":
                        self._apply_growth_actions(
                            ["all"],
                            [{"type": "assignment", "lhs": "g.score", "op": "+=", "rhs": {"type": "number", "value": 10}}],
                        )
                    else:
                        self._add_enthusiasm(10)
            self._fire_phase("stanceChanged", is_direct=is_direct_sc)
            if target != "none":
                if new_fam == "preservation":
                    self.preservation_times += 1
                elif new_fam == "strength":
                    self.strength_times += 1
                elif new_fam == "fullPower":
                    self.full_power_times += 1
                if is_card_direct_sc:
                    self.stance_changed_by_direct_effect_times += 1

        self._fire_phase("stanceValueChanged", is_direct=is_direct_sc)

    def _hold_instance(self, inst: CardInstance) -> None:
        """Move `inst` into `held_pile` (max 2, FIFO eviction to discard_pile) and fire cardMovedToHeld."""
        for zlist in (self.hand, self.draw_pile, self.discard_pile, self.exhaust_pile, self.held_pile):
            if inst in zlist:
                self._remove_from_zone(zlist, inst)
        if inst is self.in_play_card:
            self._this_card_held = True
        while len(self.held_pile) >= 2:
            self.discard_pile.append(self.held_pile.pop(0))
        self.held_pile.append(inst)
        self.moved_card = inst
        self._fire_phase("cardMovedToHeld", is_direct=True)

    def _move_held_cards_to_hand(self) -> int:
        """Move cards FIFO from `held_pile` to `hand`, strictly capped at MAX_HAND_SIZE = 5 (Rule #4 & #7)."""
        moved = 0
        while self.held_pile and len(self.hand) < self.MAX_HAND_SIZE:
            inst = self.held_pile.pop(0)
            self.hand.append(inst)
            moved += 1
            self.moved_card = inst
            self._fire_phase("cardMovedToHand", is_direct=True)
        return moved

    def _rank_card_for_hold(self, inst: CardInstance) -> Tuple[Any, ...]:
        """Rank a candidate card for `holdSelected` / `holdSelectedUpto` (higher tuple = better to hold)."""
        c = inst.cfg
        if c.card_type == "trouble" or c.card_id == 23 or c.base_id == 23:
            return (-100, 0, 0, 0, 0)
        rarity_rank = {"L": 6, "SSR": 5, "SR": 4, "R": 3, "N": 1, "T": 0}
        dsl_a = c.dsl_actions or ""
        score_hits = c._direct_score_hits
        # Tier 100: #787 グランドフィナーレ (gains g.scoreTimes += 1 every time it enters held!)
        if c.base_id == 787:
            return (100, 10, 1, 1 if c.upgraded else 0, c.card_id)
        tier = 10
        # Top Full-Power / cumulativeFullPowerCharge / multi-hit direct Active finishers
        top_fp_bids = {
            838, 466, 406, 604, 797, 550, 779, 388, 372, 849, 434, 428,
            414, 480, 877, 881, 905, 942,
        }
        if c.base_id in top_fp_bids:
            tier = 70
        elif c.card_type == "active" and (
            "isfullpower" in dsl_a.lower()
            or "cumulativefullpowercharge" in dsl_a.lower()
            or score_hits >= 2
        ):
            tier = 62
        elif self.config.p_idol_id in (91, 93) and "preservation" in c._effect_names:
            tier = 58
        elif c.base_id in (522, 638, 438):
            tier = 52
        elif c.card_type == "active" and score_hits >= 1:
            tier = 40
        elif c.rarity == "N" and "基本" in c.name:
            tier = -10
        else:
            tier = 25
        eff_score_times = int(round(float(inst.growth.get("g.scoreTimes", 0.0) or 0.0))) if score_hits > 0 else 0
        return (
            tier,
            rarity_rank.get(c.rarity, 1),
            1 if c.is_signature else 0,
            score_hits + eff_score_times,
            1 if c.upgraded else 0,
            c.card_id,
        )

    def _rank_card_for_use_selected(self, inst: CardInstance, *, is_free: bool = False) -> Tuple[Any, ...]:
        """Rank a candidate card for `useSelected` / `useSelectedFree`.

        Strictly deprioritizes resource-zeroing finishers (#787 グランドフィナーレ / `fixedStamina-=maxStamina`)
        whenever `effective_turns_remaining() > 1` so mid-battle triggers (e.g. #123 #829 高みへ羽ばたく一番星)
        never self-kill, and prefers high-output Full Power scorers during `isFullPower`.
        """
        c = inst.cfg
        if c.card_type == "trouble" or c.card_id == 23 or c.base_id == 23:
            return (-2, -100, 0, 0, 0, 0, 0, c.card_id)
        dsl_a = c.dsl_actions or ""
        dsl_l = dsl_a.lower()
        is_zeroing = (c.base_id == 787) or ("fixedStamina-=maxStamina" in dsl_a)
        eff_rem = self.effective_turns_remaining()
        if is_zeroing and eff_rem > 1:
            return (-1, -50, 0, 0, 0, 0, 0, c.card_id)

        rarity_rank = {"L": 6, "SSR": 5, "SR": 4, "R": 3, "N": 1, "T": 0}
        # Detect direct (non-delayed) score+= outside `at:` blocks
        top_before_at = dsl_l.split("at:", 1)[0]
        imm_score_hits = c._direct_score_hits
        g_score_times = int(round(float(inst.growth.get("g.scoreTimes", 0.0) or 0.0))) if imm_score_hits > 0 else 0
        g_score = int(round(float(inst.growth.get("g.score", 0.0) or 0.0))) if imm_score_hits > 0 else 0

        if self.stance == "fullPower":
            top_fp_immediate_bids = {
                838, 466, 406, 604, 797, 911, 550, 779, 438, 388, 372, 849, 434, 428,
                414, 480, 877, 881, 905, 942,
            }
            if is_zeroing:
                tier = 100
            elif c.base_id in top_fp_immediate_bids:
                tier = 80
            elif c.card_type == "active" and imm_score_hits >= 1 and (
                "isfullpower" in dsl_l
                or "cumulativefullpowercharge" in dsl_l
                or imm_score_hits >= 2
                or g_score_times >= 1
                or g_score >= 20
            ):
                tier = 70
            elif c.card_type == "active" and imm_score_hits >= 1:
                tier = 55
            elif "cardusesremaining+=" in top_before_at:
                tier = 45
            elif c.rarity == "N" and "基本" in c.name:
                tier = 5
            else:
                tier = 25
            return (
                1,
                tier,
                imm_score_hits + g_score_times,
                g_score,
                rarity_rank.get(c.rarity, 1),
                1 if c.is_signature else 0,
                1 if c.upgraded else 0,
                c.card_id,
            )

        if is_free:
            rarity_rank_u = {"SSR": 5, "SR": 4, "L": 3, "R": 2, "N": 1, "T": 0}
            return (
                1,
                1 if c.is_signature else 0,
                rarity_rank_u.get(c.rarity, 1),
                1 if c.upgraded else 0,
                imm_score_hits + g_score_times,
                g_score,
                0,
                c.card_id,
            )

        hr = self._rank_card_for_hold(inst)
        return (1, *hr)

    def _compute_final_score_gain(self, raw_score: float, *, apply_sense_mods: bool = True) -> int:
        if raw_score <= 0:
            return 0
        spec = self.current_turn_spec()
        pride_bonus = 0.0
        if int(self.buffs.get("prideTurns", 0) or 0) > 0:
            gi_now = max(0, int(self.buffs.get("goodImpressionTurns", 0) or 0))
            mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
            pride_bonus = min(min(gi_now, mot_now) * 0.02, 0.5)
        score_buff = (
            max(0.0, self.total_score_buff())
            + (0.25 if self.metamorphosis == "metamorphosisPerformance" else 0.0)
            + pride_bonus
        )
        debuff_base = 0.75 if self.metamorphosis == "metamorphosisPreparation" else 1.0
        debuff_mult = max(0.0, debuff_base - max(0.0, self.total_score_debuff()))
        poor = max(0, int(self.buffs.get("poorConditionTurns", 0) or 0))
        poor_mult = 0.668 if poor > 0 else 1.0

        if not apply_sense_mods:
            step1 = _safe_ceil(raw_score)
            step2 = _safe_ceil(step1 * (1.0 + score_buff) * debuff_mult * poor_mult)
            return _safe_ceil(step2 * spec.multiplier)

        conc = max(0, int(self.buffs.get("concentration", 0) or 0))
        conc_eff = 1.0 + max(0.0, self.total_conc_effect_buff())
        base = (
            float(raw_score)
            + float(conc) * float(self.concentration_multiplier) * conc_eff
            + float(self.enthusiasm) * float(self.enthusiasm_multiplier)
        )
        if base <= 0:
            return 0
        step1 = _safe_ceil(base)
        gc = max(0, int(self.buffs.get("goodConditionTurns", 0) or 0))
        pc = max(0, int(self.buffs.get("perfectConditionTurns", 0) or 0))
        cond_bonus = 0.0
        if gc > 0:
            cond_bonus += 0.5
            if pc > 0:
                cond_bonus += 0.1 * gc
        cond_mult = 1.0 + cond_bonus * float(self.good_condition_multiplier)
        st = self.stance
        if st == "strength":
            stance_mult = 2.0 + max(0.0, self.total_strength_effect_buff())
        elif st == "strength2":
            stance_mult = 2.5 + max(0.0, self.total_strength_effect_buff())
        elif st == "preservation":
            stance_mult = 0.5
        elif st == "preservation2":
            stance_mult = 0.25
        elif st == "leisure":
            stance_mult = 0.0
        elif st == "fullPower":
            stance_mult = 3.0 + max(0.0, self.total_fp_effect_buff())
        else:
            stance_mult = 1.0
        if stance_mult <= 0.0:
            return 0
        # Mirror upstream resolvers.js: multiply cond_mult, stance_mult, scoreBuff, debuffMult, poor (0.668), then single safeCeil
        step2 = _safe_ceil(step1 * cond_mult * stance_mult * (1.0 + score_buff) * debuff_mult * poor_mult)
        return _safe_ceil(step2 * spec.multiplier)

    def _active_instances(self) -> Dict[int, CardInstance]:
        active: Dict[int, CardInstance] = {}
        for z in (self.hand, self.draw_pile, self.discard_pile, self.exhaust_pile, self.held_pile):
            for c in z:
                active[c.uid] = c
        if self.used_card is not None:
            active.setdefault(self.used_card.uid, self.used_card)
        return active

    def _snapshot_condition_state(
        self,
        *,
        card: Optional[CardInstance] = None,
        is_direct: Optional[bool] = None,
    ) -> ConditionSnapshot:
        ref_card = card if card is not None else self.used_card
        active = self._active_instances()
        direct_flag = (
            bool(is_direct)
            if is_direct is not None
            else self._is_direct_change_context()
        )
        ref_source_type = ""
        if ref_card is not None:
            ref_source_type = str(ref_card.cfg.source_type or "")
            if not ref_source_type and ref_card.cfg.is_signature and ref_card.cfg.rarity != "L":
                ref_source_type = "pIdol"
        return ConditionSnapshot(
            buffs=dict(self.buffs),
            stamina=self.stamina,
            genki=self.genki,
            score=self.score,
            turns_elapsed=self.turns_elapsed,
            turns_remaining=self.turns_remaining,
            turn_cards_used=self.turn_cards_used,
            cards_used=self.cards_used,
            active_cards_used=self.active_cards_used,
            card_effect_counters=dict(self.card_effect_counters),
            card_turn_counters=dict(self.card_turn_counters),
            zone_uids={
                "hand": {c.uid for c in self.hand},
                "deck": {c.uid for c in self.draw_pile},
                "discarded": {c.uid for c in self.discard_pile},
                "removed": {c.uid for c in self.exhaust_pile},
                "held": {c.uid for c in self.held_pile},
                "all": set(active.keys()),
            },
            card_rarity=ref_card.cfg.rarity if ref_card is not None else "",
            card_type=ref_card.cfg.card_type if ref_card is not None else "",
            used_card_id=ref_card.cfg.card_id if ref_card is not None else 0,
            used_card_base_id=ref_card.cfg.base_id if ref_card is not None else 0,
            moved_card_id=self.moved_card.cfg.card_id if self.moved_card is not None else 0,
            moved_card_base_id=self.moved_card.cfg.base_id if self.moved_card is not None else 0,
            last_used_card_type=self.last_used_card.cfg.card_type if self.last_used_card is not None else "",
            is_direct_effect=direct_flag,
            consumed_genki=self.consumed_genki,
            consumed_stamina=self.consumed_stamina,
            consumed_good_impression_turns=self.consumed_good_impression_turns,
            good_condition_turns_delta=self.good_condition_turns_delta,
            concentration_delta=self.concentration_delta,
            good_impression_turns_delta=self.good_impression_turns_delta,
            motivation_delta=self.motivation_delta,
            genki_delta=self.genki_delta,
            stamina_delta=self.stamina_delta,
            parent_phase=str(self.parent_phase or ""),
            card_source_type=ref_source_type,
            used_card_effect_names=ref_card.cfg._effect_names if ref_card is not None else frozenset(),
            stance=self.stance,
            prev_stance=self.prev_stance,
            enthusiasm=self.enthusiasm,
            cumulative_full_power_charge=self.cumulative_full_power_charge,
            strength_times=self.strength_times,
            preservation_times=self.preservation_times,
            full_power_times=self.full_power_times,
            stance_changed_by_direct_effect_times=self.stance_changed_by_direct_effect_times,
        )

    def draw_cards(self, count: int = 1) -> int:
        drawn = 0
        for _ in range(max(0, count)):
            if len(self.hand) >= self.MAX_HAND_SIZE:
                break
            if not self.draw_pile:
                if not self.discard_pile:
                    break
                self.draw_pile = list(self.discard_pile)
                self.discard_pile.clear()
                self.pinned_top_deck_count = 0
                self.rng.shuffle(self.draw_pile)
                self.reshuffle_count += 1
            if not self.draw_pile:
                break
            inst = self.draw_pile.pop(0)
            if self.pinned_top_deck_count > 0:
                self.pinned_top_deck_count -= 1
            self.hand.append(inst)
            drawn += 1
            self.moved_card = inst
            self._fire_phase("cardMovedToHand", is_direct=True)
        return drawn

    def _effective_cost_with_nullify(
        self,
        cfg: CardConfig,
        *,
        owner: Optional[CardInstance] = None,
        ignore_nullify: bool = False,
    ) -> Tuple[str, int, Optional[str]]:
        sc = cfg._static_cost
        if sc is not None:
            if sc[0] == "__none__":
                return ("cost", 0, None)
            lhs, amt = sc
        else:
            cost_clauses = cfg.parsed_effects.get("cost") or []
            if not cost_clauses:
                return ("cost", 0, None)
            act_list = cost_clauses[0].get("actions") or []
            if not act_list:
                return ("cost", 0, None)
            act = act_list[0]
            lhs = str(act.get("lhs") or "cost")
            amt = _safe_ceil(float(self._eval_expr(act.get("rhs", 0))))
        if owner is not None and owner.growth:
            if lhs == "cost":
                g_c = float(owner.growth.get("g.cost", 0.0) or 0.0)
                g_tc = float(owner.growth.get("g.typedCost", 0.0) or 0.0)
                total_g = g_c + g_tc
                if total_g:
                    amt = max(0, _safe_ceil(float(amt) - total_g))
            elif lhs == "stamina":
                g_tc = float(owner.growth.get("g.typedCost", 0.0) or 0.0)
                g_sc = float(owner.growth.get("g.staminaCost", 0.0) or 0.0)
                total_g = g_tc + g_sc
                if total_g:
                    amt = max(0, _safe_ceil(float(amt) - total_g))
            else:
                g_tc = float(owner.growth.get("g.typedCost", 0.0) or 0.0)
                if g_tc:
                    amt = max(0, _safe_ceil(float(amt) - g_tc))
        if lhs in ("cost", "stamina"):
            if amt > 0 and not ignore_nullify:
                # Mirror upstream CardManager.js L608-615: nullifyCostCards consumed before nullifyCostActiveCards
                if int(self.buffs.get("nullifyCostCards", 0) or 0) > 0:
                    return (lhs, 0, "nullifyCostCards")
                if cfg.card_type == "active" and int(self.buffs.get("nullifyCostActiveCards", 0) or 0) > 0:
                    return (lhs, 0, "nullifyCostActiveCards")
            eff_float = float(amt) * self._stance_cost_multiplier()
            if self.buffs.get("halfCostTurns", 0) > 0:
                eff_float *= 0.5
            if self.buffs.get("doubleCostTurns", 0) > 0:
                eff_float *= 2.0
            eff = _safe_ceil(eff_float)
            # Mirror upstream resolvers.js resolveCost & resolveStamina: costReduction/costIncrease apply to both
            eff -= int(self.buffs.get("costReduction", 0) or 0)
            eff += int(self.buffs.get("costIncrease", 0) or 0)
            return (lhs, max(0, eff), None)
        if lhs in CONSUMABLE_BUFF_FIELDS:
            if self._is_anomaly_plan:
                inc = (
                    sum(int(v) for v, _t, _f in self.timed_buff_cost_increase)
                    if self.timed_buff_cost_increase
                    else max(0, int(self.buffs.get("doubleBuffCostTurns", 0) or 0))
                )
                if inc > 0:
                    amt += inc
            elif self.buffs.get("doubleBuffCostTurns", 0) > 0:
                amt *= 2
        return (lhs, max(0, amt), None)

    def _effective_cost(self, cfg: CardConfig, *, owner: Optional[CardInstance] = None) -> Tuple[str, int]:
        lhs, eff_amt, _ = self._effective_cost_with_nullify(cfg, owner=owner)
        return (lhs, eff_amt)

    def can_play_card_ignoring_uses(self, inst: CardInstance) -> bool:
        if self.buffs.get("noCardUseTurns", 0) > 0:
            return False
        if self.buffs.get("noActiveTurns", 0) > 0 and inst.cfg.card_type == "active":
            return False
        if self.buffs.get("noMentalTurns", 0) > 0 and inst.cfg.card_type == "mental":
            return False
        for deb_k, eff_k in (
            ("noGoodConditionTurnsTurns", "goodConditionTurns"),
            ("noConcentrationTurns", "concentration"),
            ("noGoodImpressionTurnsTurns", "goodImpressionTurns"),
            ("noMotivationTurns", "motivation"),
        ):
            if self.buffs.get(deb_k, 0) > 0 and eff_k in inst.cfg._effect_names:
                return False
        conds = inst.cfg._conditions
        if conds:
            snap = self._snapshot_condition_state(card=inst, is_direct=False)
            for cond_node in conds:
                if not self._eval_condition(cond_node, snap=snap):
                    return False
        # Rule #9: on Anomaly, hand affordability gate ignores nullifyCostCards/nullifyCostActiveCards
        if self._is_anomaly_plan:
            cost_var, eff_amt, _ = self._effective_cost_with_nullify(inst.cfg, owner=inst, ignore_nullify=True)
        else:
            cost_var, eff_amt = self._effective_cost(inst.cfg, owner=inst)
        if cost_var == "cost":
            return (self.genki + self.stamina) >= eff_amt
        if cost_var == "stamina":
            return self.stamina >= eff_amt
        return int(self.buffs.get(cost_var, 0) or 0) >= eff_amt

    def can_play_card(self, inst: CardInstance) -> bool:
        if self.card_uses_remaining <= 0:
            return False
        return self.can_play_card_ignoring_uses(inst)

    def has_unused_memory_extra_use(self, inst: CardInstance) -> bool:
        effective_limit = int(
            getattr(inst.cfg, "memory_extra_use_limit", 0)
            or (1 if inst.cfg.free_extra_use_first_play else 0)
        )
        if effective_limit <= 0:
            return False
        if inst.uid in self.memory_extra_used_uids or inst.cfg.base_id in self.memory_extra_used_base_ids:
            return False
        return self.memory_extra_use_counts.get(inst.cfg.base_id, 0) < effective_limit

    def has_unused_memory_exile(self, inst: CardInstance) -> bool:
        return bool(
            inst.cfg.exiles_trouble_on_play
            and inst.uid not in self.memory_exile_used_uids
            and inst.cfg.base_id not in self.memory_exile_used_base_ids
        )

    def _is_stamina_cost_waived(self, cfg_c: CardConfig) -> bool:
        return bool(
            int(self.buffs.get("nullifyCostCards", 0) or 0) > 0
            or (
                cfg_c.card_type == "active"
                and int(self.buffs.get("nullifyCostActiveCards", 0) or 0) > 0
            )
        )

    def is_free_action_card(self, inst: CardInstance) -> bool:
        if self.has_unused_memory_extra_use(inst):
            return True
        if inst.cfg._has_unconditional_card_uses_gain:
            return True
        cond_blocks = inst.cfg._cond_card_uses_blocks
        if not cond_blocks:
            return False
        # Conditional immediate `cardUsesRemaining+=1` (e.g. #348/#349, #508/#509, #626/#627, #817/#818):
        # evaluate against the post-cost pre-action snapshot just like play_card() does.
        snap = self._snapshot_condition_state(card=inst, is_direct=False)
        c_var, c_amt = self._effective_cost(inst.cfg, owner=inst)
        if c_amt > 0:
            if c_var == "stamina":
                if not self._is_stamina_cost_waived(inst.cfg):
                    hp_used = min(snap.stamina, c_amt)
                    snap.stamina = max(0, snap.stamina - c_amt)
                    snap.consumed_stamina += hp_used
            elif c_var == "cost":
                if not self._is_stamina_cost_waived(inst.cfg):
                    g_used = min(snap.genki, c_amt)
                    snap.genki -= g_used
                    snap.consumed_genki += g_used
                    hp_used = min(snap.stamina, c_amt - g_used)
                    snap.stamina = max(0, snap.stamina - (c_amt - g_used))
                    snap.consumed_stamina += hp_used
            elif c_var in snap.buffs:
                snap.buffs = dict(snap.buffs)
                prev_b = int(snap.buffs.get(c_var, 0) or 0)
                new_b = max(0, prev_b - c_amt)
                snap.buffs[c_var] = new_b
                if c_var == "goodImpressionTurns":
                    snap.consumed_good_impression_turns += max(0, prev_b - new_b)
        return any(
            all(self._eval_condition(c, snap=snap) for c in conds)
            for conds in cond_blocks
        )

    @staticmethod
    def _trig_counter_key(trig: Optional[ActiveTrigger]) -> int:
        if trig is None:
            return 0
        return int(trig.counter_key) if trig.counter_key is not None else int(trig.owner_uid)

    def has_active_troubles(self) -> bool:
        return any(
            (c.cfg.card_type == "trouble" or c.cfg.base_id == 23)
            for z in (self.hand, self.draw_pile, self.discard_pile)
            for c in z
        )

    def active_trouble_count(self) -> int:
        return sum(
            1
            for z in (self.hand, self.draw_pile, self.discard_pile)
            for c in z
            if self.is_trouble_card(c.cfg)
        )

    def min_troubles_wanted_for_synergy(self) -> int:
        return max(
            (
                int(getattr(c.cfg, "_trouble_synergy_min_count", 0) or 0)
                for z in (self.hand, self.draw_pile, self.discard_pile)
                for c in z
            ),
            default=0,
        )

    def should_preserve_active_troubles(self) -> bool:
        need = self.min_troubles_wanted_for_synergy()
        return need > 0 and self.active_trouble_count() <= need

    def has_trouble_in_deck_or_discard(self) -> bool:
        """Return True if at least one trouble card (#23 眠気) is currently in draw_pile or discard_pile."""
        return any(
            self.is_trouble_card(c.cfg)
            for z in (self.draw_pile, self.discard_pile)
            for c in z
        )

    def has_live_deck_or_discard_trouble_exile(self, inst: CardInstance) -> bool:
        """Return True if playing `inst` attempts to exile a trouble card (#23 眠気) from draw_pile or discard_pile."""
        if self.is_trouble_card(inst.cfg):
            return False
        return bool(
            self.has_unused_memory_exile(inst)
            or getattr(inst.cfg, "_exiles_deck_or_discard_trouble_dsl", False)
        )

    def can_exile_deck_or_discard_trouble_on_play(
        self,
        inst: CardInstance,
        *,
        has_deck_discard_trouble: Optional[bool] = None,
    ) -> bool:
        """Return True if playing `inst` now can exile a trouble card from draw_pile or discard_pile."""
        if not self.has_live_deck_or_discard_trouble_exile(inst):
            return False
        has_t = (
            self.has_trouble_in_deck_or_discard()
            if has_deck_discard_trouble is None
            else bool(has_deck_discard_trouble)
        )
        return bool(has_t)

    @staticmethod
    def _immediate_unconditional_gains(cfg: CardConfig) -> Tuple[int, int, int, int, int, int, int, int]:
        """Extract conservative immediate literal `+=` gains:
        (genki, fixed_genki, stamina, motivation, goodImpressionTurns, concentration, goodConditionTurns, costReduction).
        """
        g_genki = 0
        g_fixed_genki = 0
        g_stamina = 0
        g_mot = 0
        g_gi = 0
        g_conc = 0
        g_gc = 0
        g_cr = 0
        for blk in (cfg.parsed_effects.get("actions") or ()):
            if not isinstance(blk, dict) or blk.get("phase") or blk.get("conditions"):
                continue
            for act in (blk.get("actions") or ()):
                if not isinstance(act, dict) or act.get("type") != "assignment" or act.get("op") != "+=":
                    continue
                rhs = act.get("rhs", 0)
                if isinstance(rhs, (int, float)):
                    val = int(float(rhs))
                elif isinstance(rhs, dict) and rhs.get("type") == "number":
                    val = int(float(rhs.get("value") or 0))
                else:
                    continue
                if val <= 0:
                    continue
                lhs = str(act.get("lhs") or "")
                if lhs == "genki":
                    g_genki += val
                elif lhs == "fixedGenki":
                    g_fixed_genki += val
                elif lhs in ("stamina", "fixedStamina"):
                    g_stamina += val
                elif lhs == "motivation":
                    g_mot += val
                elif lhs == "goodImpressionTurns":
                    g_gi += val
                elif lhs == "concentration":
                    g_conc += val
                elif lhs == "goodConditionTurns":
                    g_gc += val
                elif lhs == "costReduction":
                    g_cr += val
        return (g_genki, g_fixed_genki, g_stamina, g_mot, g_gi, g_conc, g_gc, g_cr)

    def _initial_post_card_resources(self) -> Tuple[int, int, int, int, int, int, int, int, int]:
        return (
            int(self.stamina),
            int(self.genki),
            int(self.buffs.get("motivation", 0) or 0),
            int(self.buffs.get("goodImpressionTurns", 0) or 0),
            int(self.buffs.get("concentration", 0) or 0),
            int(self.buffs.get("goodConditionTurns", 0) or 0),
            int(self.buffs.get("nullifyCostCards", 0) or 0),
            int(self.buffs.get("nullifyCostActiveCards", 0) or 0),
            0,
        )

    def _project_post_card_resources(
        self,
        res: Tuple[int, int, int, int, int, int, int, int, int],
        inst: CardInstance,
        *,
        check_hp_floor: bool = True,
        prev_changed_stance: bool = False,
    ) -> Optional[Tuple[int, int, int, int, int, int, int, int, int]]:
        """Conservatively verify `inst` is playable under projected resources `res` and return updated resources."""
        stamina, genki, mot, gi, conc, gc, nullify_all, nullify_act, cost_red_delta = res
        cfg = inst.cfg
        if int(self.buffs.get("noCardUseTurns", 0) or 0) > 0:
            return None
        if cfg.card_type == "active" and int(self.buffs.get("noActiveTurns", 0) or 0) > 0:
            return None
        if cfg.card_type == "mental" and int(self.buffs.get("noMentalTurns", 0) or 0) > 0:
            return None

        if cfg._conditions:
            if prev_changed_stance:
                return None
            snap = self._snapshot_condition_state(card=inst, is_direct=False)
            snap.stamina = stamina
            snap.genki = genki
            snap.buffs = dict(snap.buffs)
            snap.buffs["motivation"] = mot
            snap.buffs["goodImpressionTurns"] = gi
            snap.buffs["concentration"] = conc
            snap.buffs["goodConditionTurns"] = gc
            snap.buffs["nullifyCostCards"] = nullify_all
            snap.buffs["nullifyCostActiveCards"] = nullify_act
            snap.buffs["costReduction"] = int(snap.buffs.get("costReduction", 0) or 0) + cost_red_delta
            if not all(self._eval_condition(c, snap=snap) for c in cfg._conditions):
                return None

        c_var, raw_eff_amt, _ = self._effective_cost_with_nullify(cfg, owner=inst, ignore_nullify=True)
        _, _, live_nullify = self._effective_cost_with_nullify(cfg, owner=inst, ignore_nullify=False)

        next_stamina = stamina
        next_genki = genki
        next_mot = mot
        next_gi = gi
        next_conc = conc
        next_gc = gc
        next_nullify_all = nullify_all
        next_nullify_act = nullify_act
        next_cost_red_delta = cost_red_delta

        if c_var in ("cost", "stamina"):
            has_pos_base = (raw_eff_amt > 0) or (live_nullify is not None)
            if has_pos_base and nullify_all > 0:
                eff_amt = 0
                next_nullify_all = nullify_all - 1
            elif has_pos_base and cfg.card_type == "active" and nullify_act > 0:
                eff_amt = 0
                next_nullify_act = nullify_act - 1
            else:
                eff_amt = max(0, raw_eff_amt - cost_red_delta)

            if c_var == "cost":
                if next_genki + next_stamina < eff_amt:
                    return None
                sh = min(next_genki, eff_amt)
                next_genki -= sh
                next_stamina -= (eff_amt - sh)
            else:
                if next_stamina < eff_amt:
                    return None
                next_stamina -= eff_amt
        elif raw_eff_amt > 0:
            if c_var == "motivation":
                if next_mot < raw_eff_amt:
                    return None
                next_mot -= raw_eff_amt
            elif c_var == "goodImpressionTurns":
                if next_gi < raw_eff_amt:
                    return None
                next_gi -= raw_eff_amt
            elif c_var == "concentration":
                if next_conc < raw_eff_amt:
                    return None
                next_conc -= raw_eff_amt
            elif c_var == "goodConditionTurns":
                if next_gc < raw_eff_amt:
                    return None
                next_gc -= raw_eff_amt
            else:
                cur_other = int(self.buffs.get(c_var, 0) or 0)
                if cur_other < raw_eff_amt:
                    return None

        if check_hp_floor and next_stamina < stamina and self.turns_remaining > 2 and next_stamina <= 2:
            return None

        g_gk, g_fgk, g_st, g_mot, g_gi, g_conc, g_gc, g_cr = self._immediate_unconditional_gains(cfg)
        if g_gk > 0 and int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
            gk_add = g_gk
            if inst.growth:
                gk_add = max(0, gk_add + int(round(float(inst.growth.get("g.genki", 0.0) or 0.0))))
            next_genki += gk_add
        if g_fgk > 0:
            next_genki += g_fgk
        if g_st > 0:
            next_stamina = min(self.max_stamina, next_stamina + g_st)
        if g_mot > 0 and int(self.buffs.get("noMotivationTurns", 0) or 0) <= 0:
            next_mot += g_mot
        if g_gi > 0 and int(self.buffs.get("noGoodImpressionTurnsTurns", 0) or 0) <= 0:
            next_gi += g_gi
        if g_conc > 0 and int(self.buffs.get("noConcentrationTurns", 0) or 0) <= 0:
            next_conc += g_conc
        if g_gc > 0 and int(self.buffs.get("noGoodConditionTurnsTurns", 0) or 0) <= 0:
            next_gc += g_gc
        if g_cr > 0:
            next_cost_red_delta += g_cr

        return (
            next_stamina,
            next_genki,
            next_mot,
            next_gi,
            next_conc,
            next_gc,
            next_nullify_all,
            next_nullify_act,
            next_cost_red_delta,
        )

    def can_pair_free_trouble_gen_with_exiler(
        self,
        gen_inst: CardInstance,
        exile_inst: CardInstance,
        *,
        require_free_exiler: bool = True,
    ) -> bool:
        """Return True when playing free trouble-generator `gen_inst` (#711/#713/etc.) BEFORE deck/discard
        trouble-exiler `exile_inst` (#297[mem:exile]/#585/etc.) cleanly generates and immediately exiles
        1 `#23 眠気` while draw_pile + discard_pile currently have 0 troubles.
        """
        if gen_inst.uid == exile_inst.uid:
            return False
        if self.has_trouble_in_deck_or_discard() or self.should_preserve_active_troubles():
            return False

        g_cfg = gen_inst.cfg
        e_cfg = exile_inst.cfg
        if (
            not self.can_play_card(gen_inst)
            or not self.is_free_action_card(gen_inst)
            or not self.generates_trouble_card(g_cfg)
            or g_cfg._has_exchange_hand
            or g_cfg._has_immediate_multiplicative_scaling
        ):
            return False
        if not self.has_live_deck_or_discard_trouble_exile(exile_inst):
            return False
        # Break potential symmetry if a card both generates and exiles trouble
        if (
            self.generates_trouble_card(e_cfg)
            and self.has_live_deck_or_discard_trouble_exile(gen_inst)
            and gen_inst.uid >= exile_inst.uid
        ):
            return False
        if require_free_exiler and (
            not self.is_free_action_card(exile_inst)
            or e_cfg._has_exchange_hand
            or e_cfg._has_immediate_multiplicative_scaling
        ):
            return False

        rules = self.plan_rules
        for cfg_x in (g_cfg, e_cfg):
            if self.double_card_effect_cards > 0 and cfg_x.rarity != "L":
                return False
            if self.has_armed_active_retrigger() and cfg_x.card_type == "active" and cfg_x.rarity != "L":
                return False
            if self.has_armed_mental_retrigger() and cfg_x.card_type == "mental" and cfg_x.rarity != "L":
                return False
            if rules.is_double_effect_enabler(cfg_x) or rules.is_resource_zeroing_finisher(cfg_x):
                return False

        res0 = self._initial_post_card_resources()
        res1 = self._project_post_card_resources(res0, gen_inst, check_hp_floor=True)
        if res1 is None:
            return False
        g_changed_stance = "setstance" in (g_cfg.dsl_actions or "").lower()
        res2 = self._project_post_card_resources(
            res1,
            exile_inst,
            check_hp_floor=True,
            prev_changed_stance=g_changed_stance,
        )
        if res2 is None:
            return False

        if require_free_exiler:
            other_non_free = [
                o
                for o in self.hand
                if o.uid != gen_inst.uid
                and o.uid != exile_inst.uid
                and self.can_play_card(o)
                and not self.is_free_action_card(o)
            ]
            if other_non_free and not any(
                self._project_post_card_resources(
                    res2,
                    o,
                    check_hp_floor=False,
                    prev_changed_stance=g_changed_stance,
                )
                is not None
                for o in other_non_free
            ):
                return False
        return True

    def is_free_trouble_gen_paired_with_free_exiler(
        self,
        inst: CardInstance,
        *,
        candidate_hand_indices: Optional[Set[int]] = None,
    ) -> bool:
        """Return True if free trouble-generator `inst` has a ready free trouble-exiler partner in hand."""
        if self.has_trouble_in_deck_or_discard() or self.should_preserve_active_troubles():
            return False
        if not self.generates_trouble_card(inst.cfg) or not self.is_free_action_card(inst):
            return False
        for h_idx, other in enumerate(self.hand):
            if other.uid == inst.uid:
                continue
            if candidate_hand_indices is not None and h_idx not in candidate_hand_indices:
                continue
            if self.can_pair_free_trouble_gen_with_exiler(inst, other, require_free_exiler=True):
                return True
        return False

    def should_defer_exiler_for_free_trouble_generator(
        self,
        inst: CardInstance,
        *,
        candidate_hand_indices: Optional[Set[int]] = None,
    ) -> bool:
        """Return True when `inst` would waste a deck/discard trouble-exile on 0 troubles while a paired
        free trouble-generator (#711/#713/etc.) is playable in hand first.
        """
        if self.has_trouble_in_deck_or_discard() or self.should_preserve_active_troubles():
            return False
        if not self.has_live_deck_or_discard_trouble_exile(inst):
            return False
        for h_idx, other in enumerate(self.hand):
            if other.uid == inst.uid:
                continue
            if candidate_hand_indices is not None and h_idx not in candidate_hand_indices:
                continue
            if self.can_pair_free_trouble_gen_with_exiler(other, inst, require_free_exiler=False):
                return True
        return False

    def has_motivation_engine(self) -> bool:
        """Return True if an active trigger or #141 signature engine sustains Motivation."""
        if self.total_mot_addition_buff() > 0 or self.total_mot_gain_buff() > 0:
            return True
        if any(
            c.cfg.base_id in (807, 809, 819, 821)
            for z in (self.hand, self.draw_pile, self.discard_pile, self.exhaust_pile)
            for c in z
        ):
            return True
        all_inst = self._all_instances
        for tr in self.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            if tr.phase != "mentalCardUsed":
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is not None and owner.cfg.base_id == 128:
                return True
            for blk in (tr.actions or ()):
                if isinstance(blk, dict) and blk.get("lhs") == "motivation" and blk.get("op") in ("+=", "="):
                    return True
                for act in (blk.get("actions") or () if isinstance(blk, dict) else ()):
                    if act.get("lhs") == "motivation" and act.get("op") in ("+=", "="):
                        return True
        return False

    def active_motivation_economy(self) -> Dict[str, int]:
        """Return order-invariant summary of Motivation spenders and gainers across active deck zones."""
        if not self._has_any_motivation_card:
            return {
                "spenders_count": 0,
                "spenders_total_cost": 0,
                "gainers_count": 0,
                "unplayable_mot_in_hand": 0,
            }
        spenders_count = 0
        spenders_total_cost = 0
        gainers_count = 0
        unplayable_mot_in_hand = 0
        cur_mot = int(self.buffs.get("motivation", 0) or 0)
        for z_idx, zone in enumerate((self.hand, self.draw_pile, self.discard_pile)):
            for inst in zone:
                cfg = inst.cfg
                if cfg._has_motivation_cost:
                    c_var, c_amt = self._effective_cost(cfg, owner=inst)
                    if c_var == "motivation" and c_amt > 0:
                        spenders_count += 1
                        spenders_total_cost += int(c_amt)
                        if z_idx == 0 and cur_mot < c_amt:
                            unplayable_mot_in_hand += 1
                if cfg._is_motivation_gainer:
                    gainers_count += 1
        return {
            "spenders_count": spenders_count,
            "spenders_total_cost": spenders_total_cost,
            "gainers_count": gainers_count,
            "unplayable_mot_in_hand": unplayable_mot_in_hand,
        }

    def has_armed_active_retrigger(self, *, same_turn_only: bool = False) -> bool:
        """Return True if an Active-card double-effect trigger is armed.

        When `same_turn_only=True`, excludes untimed `double_card_effect_cards` and permanent (`ttl is None`)
        triggers, matching live turn-limited Active retrigger triggers (`ttl in (0, 1)`, i.e. both the
        activation turn `ttl == 1` and the expiring next turn `ttl == 0`).
        """
        if not same_turn_only and self.double_card_effect_cards > 0:
            return True
        for tr in self.triggers:
            if not tr.grants_double_card_effect or tr.phase != "activeCardUsed":
                continue
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            if same_turn_only and (tr.ttl is None or tr.ttl > 1):
                continue
            return True
        return False

    def has_armed_mental_retrigger(self, *, same_turn_only: bool = False) -> bool:
        """Return True if a Mental-only double-effect trigger is armed (`ttl in (0, 1)` when `same_turn_only=True`)."""
        for tr in self.triggers:
            if not tr.grants_double_card_effect or tr.phase != "mentalCardUsed":
                continue
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            if same_turn_only and (tr.ttl is None or tr.ttl > 1):
                continue
            return True
        return False

    @staticmethod
    def is_active_retrigger_drink(drink: DrinkConfig) -> bool:
        """Return True if `drink` grants an Active-only card effect retrigger (Logic #25)."""
        return LOGIC_RULES.is_active_retrigger_drink(drink)

    @staticmethod
    def is_kimegao_burst_card(cfg: CardConfig) -> bool:
        """Return True for Logic #777/#778 びしっとキメ顔(+)."""
        return LOGIC_RULES.is_kimegao_burst_card(cfg)

    def has_unexhausted_kimegao_card(self) -> bool:
        """Return True if any plan-owned #777/#778 card remains unexhausted."""
        return self.plan_rules.has_unexhausted_kimegao_card(self)

    @staticmethod
    def is_senobi_delayed_burst_card(cfg: CardConfig) -> bool:
        """Return True for Logic #771/#772 せのびの魔法(+)."""
        return LOGIC_RULES.is_senobi_delayed_burst_card(cfg)

    def has_unexhausted_senobi_card(self) -> bool:
        """Return True if any plan-owned #771/#772 card remains unexhausted."""
        return self.plan_rules.has_unexhausted_senobi_card(self)

    def count_active_retrigger_drinks(self) -> int:
        """Count available plan-owned Active-retrigger drinks remaining."""
        rules = self.plan_rules
        return sum(1 for d in self.available_drinks if rules.is_active_retrigger_drink(d))

    def can_use_active_retrigger_drink_now(self, drink: DrinkConfig) -> bool:
        """Permit #25 only on Logic after dominating free non-Active cards and with an affordable Active card."""
        return self.plan_rules.can_use_active_retrigger_drink_now(self, drink)

    def can_drink25_combo_kimegao_now(
        self,
        drink: DrinkConfig,
        kimegao_inst: Optional[CardInstance] = None,
    ) -> bool:
        """Return True when Logic #25 can immediately combo with an affordable #777/#778 inside the last 5 turns."""
        return self.plan_rules.can_drink25_combo_kimegao_now(self, drink, kimegao_inst=kimegao_inst)

    def has_ready_drink25_kimegao_combo(self) -> bool:
        """Return True if an available Active-retrigger drink can immediately combo with #777/#778."""
        return self.plan_rules.has_ready_drink25_kimegao_combo(self)

    def can_drink25_combo_senobi_now(
        self,
        drink: DrinkConfig,
        senobi_inst: Optional[CardInstance] = None,
    ) -> bool:
        """Return True when Logic #25 can immediately combo with an affordable #771/#772 inside rem 5..6."""
        return self.plan_rules.can_drink25_combo_senobi_now(self, drink, senobi_inst=senobi_inst)

    def has_ready_drink25_senobi_combo(self) -> bool:
        """Return True if an available Active-retrigger drink can immediately combo with #771/#772."""
        return self.plan_rules.has_ready_drink25_senobi_combo(self)

    @staticmethod
    def is_late_scaling_finisher(cfg: CardConfig) -> bool:
        """Return True for Sense limit=1 finishers whose score scales with total cardsUsed (#813/#814)."""
        return SENSE_RULES.is_late_scaling_finisher(cfg)

    @staticmethod
    def is_resource_zeroing_finisher(cfg: CardConfig) -> bool:
        """Return True for limit=1 finishers that scale on a stat and immediately zero it (#618/#619, #152/#153, #787)."""
        return (
            SENSE_RULES.is_resource_zeroing_finisher(cfg)
            or LOGIC_RULES.is_resource_zeroing_finisher(cfg)
            or ANOMALY_RULES.is_resource_zeroing_finisher(cfg)
        )

    def has_unexhausted_zeroing_finisher(self) -> bool:
        """Return True if any plan-specific resource-zeroing solo finisher remains unexhausted."""
        rules = self.plan_rules
        for zone in (self.hand, self.draw_pile, self.discard_pile, self.held_pile):
            if any(rules.is_resource_zeroing_finisher(c.cfg) for c in zone):
                return True
        return False

    def should_forbid_double_on_card(
        self,
        card_cfg: CardConfig,
        *,
        has_other_double_target: bool = True,
    ) -> bool:
        """Plan-scoped guard: never waste armed 2x on this plan's resource-zeroing finisher."""
        return self.plan_rules.should_forbid_double_on_card(
            self,
            card_cfg,
            has_other_double_target=has_other_double_target,
        )

    @staticmethod
    def is_double_effect_enabler(cfg: CardConfig) -> bool:
        """Return True for Sense cards that grant doubleCardEffectCards+= (#162/#163)."""
        return SENSE_RULES.is_double_effect_enabler(cfg)

    @staticmethod
    def is_score_buff_drink(drink: DrinkConfig) -> bool:
        """Return True for drinks granting timed score-gain multiplier (`setScoreBuff`, e.g. #12, #14)."""
        return COMMON_RULES.is_score_buff_drink(drink)

    @staticmethod
    def score_buff_drink_duration(drink: DrinkConfig) -> int:
        """Return timed turn duration for `setScoreBuff(amount, turns)` drinks (#12=3t, #14=5t)."""
        return COMMON_RULES.score_buff_drink_duration(drink)

    @staticmethod
    def is_timed_score_buff_card(cfg: CardConfig) -> bool:
        """Return True for Sense single-use burst cards granting timed `setScoreBuff` (#775/#776)."""
        return SENSE_RULES.is_timed_score_buff_card(cfg)

    @staticmethod
    def is_tutor_drink(drink: DrinkConfig) -> bool:
        """Return True for Sense drinks that move a chosen card from draw/discard to hand (#22)."""
        return SENSE_RULES.is_tutor_drink(drink)

    @staticmethod
    def is_trouble_card(card_cfg: CardConfig) -> bool:
        """Return True for trouble/interference cards (e.g. #23 眠気)."""
        return COMMON_RULES.is_trouble_card(card_cfg)

    @staticmethod
    def drink_draw_count(drink: DrinkConfig) -> int:
        """Count immediate cards added/drawn to hand by a drink (ignoring delayed `at:` triggers)."""
        return SENSE_RULES.drink_draw_count(drink)

    @staticmethod
    def is_pure_extra_use_drink(drink: DrinkConfig) -> bool:
        """Return True for pure +card-use drinks with no draw/score/buff side effects (e.g. #18)."""
        return COMMON_RULES.is_pure_extra_use_drink(drink)

    @staticmethod
    def is_hand_upgrade_drink(drink: DrinkConfig) -> bool:
        """Return True for Sense drinks that upgrade the current hand (#21)."""
        return SENSE_RULES.is_hand_upgrade_drink(drink)

    def count_playable_non_free_cards(self, *, fin_window: int = 0, has_813: Optional[bool] = None) -> int:
        """Count playable non-trouble cards in hand that actually consume a card use."""
        rules = self.plan_rules
        eff_rem = self.effective_turns_remaining()
        cnt = 0
        resolved_813: Optional[bool] = has_813
        for inst in self.hand:
            if rules.is_trouble_card(inst.cfg) or self.is_free_action_card(inst):
                continue
            if not self.can_play_card(inst):
                continue
            if (
                rules.is_kimegao_burst_card(inst.cfg)
                and eff_rem > self.KIMEGAO_PLAY_MAX_TURNS_REMAINING
            ):
                continue
            if (
                rules.is_senobi_delayed_burst_card(inst.cfg)
                and (rules.should_hold_senobi_now(self) or eff_rem <= 1)
            ):
                continue
            if rules.is_resource_zeroing_finisher(inst.cfg) and eff_rem > 1:
                if not (rules.plan_name == "logic" and LogicBattleRules._has_consumed_genki_engine(self)):
                    continue
            if fin_window > 0 and self.double_card_effect_cards == 0:
                if resolved_813 is None:
                    resolved_813 = rules.plan_name == "sense" and self.has_unexhausted_card_family(813)
                if self.should_hold_for_finisher(card_cfg=inst.cfg, fin_window=fin_window, has_813=resolved_813):
                    continue
            cnt += 1
        return cnt

    def can_use_drink(self, drink_cfg: DrinkConfig, *, hand_size: Optional[int] = None) -> bool:
        """Core engine legality rule: forbid wasting tutor/draw drinks at 5-card cap or #18/#21 on empty hand."""
        rules = self.plan_rules
        h_sz = len(self.hand) if hand_size is None else int(hand_size)
        if h_sz <= 0 and (
            rules.is_pure_extra_use_drink(drink_cfg)
            or rules.is_hand_upgrade_drink(drink_cfg)
            or rules.is_exchange_hand_drink(drink_cfg)
            or rules.is_active_retrigger_drink(drink_cfg)
        ):
            return False
        if h_sz >= self.MAX_HAND_SIZE:
            if rules.is_tutor_drink(drink_cfg):
                return False
            if rules.drink_draw_count(drink_cfg) > 0 and not rules.is_score_buff_drink(drink_cfg):
                return False
        return True

    def has_active_turn_skipped_trigger(self) -> bool:
        """Return True if an active, non-exhausted `turnSkipped` trigger (e.g. #723 王者の風格) is live."""
        for tr in self.triggers:
            if tr.phase != "turnSkipped":
                continue
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            if tr.delay is not None and tr.delay >= 0:
                continue
            return True
        return False

    def is_trouble_exile_mandatory(self, *, turns_remaining: Optional[int] = None) -> bool:
        """Core engine rule: on non-final turns without 2x / active retrigger armed, exiling #23 眠気 strictly beats blank SKIP."""
        if self.double_card_effect_cards != 0 or self.has_armed_active_retrigger(same_turn_only=True):
            return False
        if self.should_preserve_active_troubles():
            return False
        rem = self.effective_turns_remaining() if turns_remaining is None else int(turns_remaining)
        if rem >= 2 and self.has_active_turn_skipped_trigger():
            return False
        return rem >= 2

    def should_defer_drink_for_hand_cap(
        self,
        drink_cfg: DrinkConfig,
        *,
        hand_size: Optional[int] = None,
        has_playable_non_finisher: Optional[bool] = None,
    ) -> bool:
        """Defer draw/tutor drinks that would overflow the 5-card hand cap when cards can be played first."""
        rules = self.plan_rules
        eff_rem = self.effective_turns_remaining()
        h_sz = len(self.hand) if hand_size is None else int(hand_size)
        if not self.can_use_drink(drink_cfg, hand_size=h_sz):
            return True
        need = rules.drink_draw_count(drink_cfg)
        if need <= 0:
            return False
        if rules.is_tutor_drink(drink_cfg):
            return h_sz >= self.MAX_HAND_SIZE
        if h_sz + need <= self.MAX_HAND_SIZE:
            return False
        can_play_first = (
            bool(has_playable_non_finisher)
            if has_playable_non_finisher is not None
            else any(
                self.can_play_card(inst)
                and not rules.is_late_scaling_finisher(inst.cfg)
                and not (rules.is_resource_zeroing_finisher(inst.cfg) and eff_rem > 1)
                and not (
                    rules.is_kimegao_burst_card(inst.cfg)
                    and eff_rem > self.KIMEGAO_PLAY_MAX_TURNS_REMAINING
                )
                and not (
                    rules.is_senobi_delayed_burst_card(inst.cfg)
                    and (rules.should_hold_senobi_now(self) or eff_rem <= 1)
                )
                and not rules.is_trouble_card(inst.cfg)
                for inst in self.hand
            )
        )
        if rules.is_score_buff_drink(drink_cfg) and eff_rem <= 1:
            return bool(can_play_first)
        return bool(h_sz >= self.MAX_HAND_SIZE or can_play_first)

    def should_defer_drink_now(
        self,
        drink_cfg: DrinkConfig,
        *,
        hand_size: Optional[int] = None,
        has_playable_non_finisher: Optional[bool] = None,
        playable_non_free_cards: Optional[int] = None,
        card_uses_remaining: Optional[int] = None,
        fin_window: int = 0,
        has_813: Optional[bool] = None,
    ) -> bool:
        """Defer drinks that overflow hand cap, waste upgradeHand on empty hand, or waste pure +1 use."""
        rules = self.plan_rules
        if self.should_defer_drink_for_hand_cap(
            drink_cfg,
            hand_size=hand_size,
            has_playable_non_finisher=has_playable_non_finisher,
        ):
            return True
        h_sz = len(self.hand) if hand_size is None else int(hand_size)
        if rules.is_hand_upgrade_drink(drink_cfg) and h_sz <= 0:
            return True
        if rules.is_pure_extra_use_drink(drink_cfg):
            cur_uses = max(1, int(self.card_uses_remaining if card_uses_remaining is None else card_uses_remaining))
            non_free = (
                int(playable_non_free_cards)
                if playable_non_free_cards is not None
                else self.count_playable_non_free_cards(fin_window=fin_window, has_813=has_813)
            )
            if non_free <= cur_uses:
                return True
        return False

    def should_prune_blank_end_turn(
        self,
        *,
        has_non_trouble_card: bool,
        has_trouble_card: bool,
        stamina: Optional[int] = None,
        turns_remaining: Optional[int] = None,
    ) -> bool:
        """Return True when blank SKIP/end_turn must be pruned because useful plays or trouble exile exist."""
        if self.double_card_effect_cards != 0 or self.has_armed_active_retrigger(same_turn_only=True):
            return False
        st = self.stamina if stamina is None else int(stamina)
        rem = self.effective_turns_remaining() if turns_remaining is None else int(turns_remaining)
        if rem >= 2 and self.has_active_turn_skipped_trigger():
            return False
        if has_trouble_card and self.is_trouble_exile_mandatory(turns_remaining=rem):
            return True
        if has_non_trouble_card and (st >= 6 or rem <= 1):
            return True
        return False

    def should_hold_for_finisher(
        self,
        *,
        card_cfg: Optional[CardConfig] = None,
        drink_cfg: Optional[DrinkConfig] = None,
        fin_window: int,
        has_813: Optional[bool] = None,
        has_zeroing: Optional[bool] = None,
        has_kimegao: Optional[bool] = None,
        has_senobi: Optional[bool] = None,
    ) -> bool:
        """Hold plan-specific burst cards/drinks until their optimal windows."""
        return self.plan_rules.should_hold_action(
            self,
            card_cfg=card_cfg,
            drink_cfg=drink_cfg,
            fin_window=fin_window,
            has_813=has_813,
            has_zeroing=has_zeroing,
            has_kimegao=has_kimegao,
            has_senobi=has_senobi,
        )

    def has_unexhausted_card_family(self, base_id: int) -> bool:
        """Return True if any card with `base_id` remains in hand, draw pile, discard pile, or held pile."""
        bid = int(base_id)
        for zone in (self.hand, self.draw_pile, self.discard_pile, self.held_pile):
            if any(c.cfg.base_id == bid for c in zone):
                return True
        return False

    def generates_trouble_card(self, card_cfg: CardConfig) -> bool:
        """Return True when top-level or parsed actions generate a Trouble card (#23 眠気) into the deck."""
        dsl_l = (card_cfg.dsl_actions or "").lower()
        if re.search(r"\baddcardto(?:topof)?deck\s*\(\s*23\s*\)", dsl_l):
            return True
        for blk in (card_cfg.parsed_effects.get("actions") or ()):
            for act in (blk.get("actions") or ()):
                if (
                    isinstance(act, dict)
                    and act.get("type") == "call"
                    and act.get("name") in ("addCardToDeck", "addCardToTopOfDeck")
                ):
                    args = act.get("args") or []
                    if args and isinstance(args[0], dict) and args[0].get("type") == "number":
                        cid = int(args[0].get("value") or 0)
                        if cid == 23 or (cid > 0 and self.is_trouble_card(self._get_card_config_cached(cid))):
                            return True
        return False

    def is_safe_dominating_free_card(
        self,
        inst: CardInstance,
        *,
        playable: Optional[bool] = None,
    ) -> bool:
        """Return True when playing `inst` now strictly dominates spending the final action on a turn-ending card."""
        if playable is False:
            return False
        if (playable is None and not self.can_play_card(inst)) or not self.is_free_action_card(inst):
            return False
        cfg_c = inst.cfg
        # Cards that inject #23 眠気 into the draw pile (e.g. #714/#715 成長痛, #712 気まぐれハート, #710 冒険心)
        # carry real deck-pollution cost UNLESS deck/discard currently have 0 troubles and a playable free
        # trouble-exiler (#297[mem:exile], #585, etc.) in hand can immediately exile the generated trouble.
        if self.generates_trouble_card(cfg_c):
            if not self.is_free_trouble_gen_paired_with_free_exiler(inst):
                return False
        # Cards that replace the current hand (`exchangeHand`, e.g. #160/#161, #474/#475, #823/#824)
        # discard every other card currently held (e.g. #782 on rem=1) and must never force-prune other plays.
        if cfg_c._has_exchange_hand:
            return False
        # On Anomaly, stance changes / stance locks / hand-holds / self-holds / hand-or-held targeted buffs
        # depend critically on play order and current zone contents (#440/#441 target:hand, #753/#754 target:held).
        if self._is_anomaly_plan:
            dsl_low_a = (cfg_c.dsl_actions or "").lower()
            if (
                "setstance" in dsl_low_a
                or "lockstanceturns" in dsl_low_a
                or "holdselected" in dsl_low_a
                or "holdthiscard" in dsl_low_a
                or "target:hand" in dsl_low_a
                or "target:held" in dsl_low_a
            ):
                return False
        # Any non-L card (Mental or Active) consumes double_card_effect_cards in _use_card
        if self.double_card_effect_cards > 0 and cfg_c.rarity != "L":
            return False
        # Do not force a lower-value Active card to consume #25 Active-only retrigger
        if self.has_armed_active_retrigger() and cfg_c.card_type == "active" and cfg_c.rarity != "L":
            return False
        # Do not force a non-L Mental card to consume a Mental-only retrigger (#319/#320 しゅきしゅきはーと(+))
        if self.has_armed_mental_retrigger() and cfg_c.card_type == "mental" and cfg_c.rarity != "L":
            return False
        # Never auto-force plan double-effect enablers or resource-zeroing finishers prematurely
        rules_free = self.plan_rules
        if rules_free.is_double_effect_enabler(cfg_c) or rules_free.is_resource_zeroing_finisher(cfg_c):
            return False
        # Preserve active troubles when unexhausted trouble-synergy cards (#426/#427, #690..#701, #893..#904) need them
        if self.should_preserve_active_troubles() and (
            self.has_unused_memory_exile(inst) or self.can_exile_deck_or_discard_trouble_on_play(inst)
        ):
            return False
        # Do not force-play a deck/discard trouble-exiler on 0 troubles ahead of a ready free trouble-generator in hand
        if self.should_defer_exiler_for_free_trouble_generator(inst):
            return False
        # Cards with immediate multiplicative scaling (e.g. #729/#730 `goodImpressionTurns*=1.1`)
        # depend critically on play ordering and threshold switching; let MCTS evaluate order.
        if cfg_c._has_immediate_multiplicative_scaling:
            return False
        # Do not force a limit_count==1 card early when one of its immediate conditional bonus blocks is currently False
        if cfg_c.limit_count == 1 and self.turns_remaining > 2:
            snap = self._snapshot_condition_state(card=inst, is_direct=False)
            for blk in (cfg_c.parsed_effects.get("actions") or []):
                if (not blk.get("phase")) and blk.get("conditions") and not all(self._eval_condition(c, snap=snap) for c in blk["conditions"]):
                    return False
        # Do not auto-dominate #940/#941 海底のゆりかご(+) before its delay:3 final-turns landing window (rem<=6)
        if cfg_c.base_id == 940 and self.effective_turns_remaining() > 6:
            return False
        # Do not auto-dominate #950 皆さんを夢中に（輝） ahead of playable #948/#949 皆さんを夢中に(+) in hand
        if cfg_c.base_id == 950 and any(
            o.uid != inst.uid and o.cfg.base_id == 948 and self.can_play_card(o) for o in self.hand
        ):
            return False
        other_playable = [
            o for o in self.hand
            if o.uid != inst.uid and self.can_play_card(o)
        ]
        has_other_action = bool(other_playable or self.available_drinks)
        # Respect active P-item/trigger resource gates (e.g. PI#333/#334 needing genki>=30 on GI increase,
        # PI#354/#355 needing GI>=6 on motivation increase) when another card/drink can prepare the threshold first.
        if has_other_action and cfg_c._effect_names:
            for tr in self.triggers:
                if tr.limit is not None and tr.triggers_count >= tr.limit:
                    continue
                if tr.ttl is not None and tr.ttl < 0:
                    continue
                if tr.delay is not None and tr.delay >= 0:
                    continue
                inc_stat = _INCREASE_PHASE_TO_STAT.get(tr.phase)
                if not inc_stat or inc_stat not in cfg_c._effect_names:
                    continue
                for atom in _flatten_and_conditions(tr.conditions):
                    ids = _collect_expr_identifiers(atom)
                    if ids and ids.isdisjoint(_TRANSIENT_TRIGGER_IDENTIFIERS):
                        if not self._eval_condition(atom):
                            return False
        c_var, c_amt, nullify_key = self._effective_cost_with_nullify(cfg_c, owner=inst)
        cost_waived = nullify_key is not None or (c_var in ("cost", "stamina") and self._is_stamina_cost_waived(cfg_c))
        # Spending fullPowerCharge (e.g. #440/#441 fullPowerCharge-=3) is never resource-free and can block 全力 entry.
        if not cost_waived and c_var == "fullPowerCharge" and c_amt > 0:
            return False
        # Guard nullifyCostCards / nullifyCostActiveCards (#608/#609) so a cheap free card does not
        # consume the cost-waiver charge ahead of a strictly more expensive playable card in hand.
        if nullify_key is not None and other_playable:
            _, raw_amt, _ = self._effective_cost_with_nullify(cfg_c, owner=inst, ignore_nullify=True)
            for o in other_playable:
                o_var, _, o_nullify_key = self._effective_cost_with_nullify(o.cfg, owner=o)
                if o_nullify_key == nullify_key and o_var in ("cost", "stamina"):
                    _, o_raw_amt, _ = self._effective_cost_with_nullify(o.cfg, owner=o, ignore_nullify=True)
                    if o_raw_amt > raw_amt:
                        return False
        if c_var == "motivation" and c_amt > 0 and self.turns_remaining > 4:
            mot_now = int(self.buffs.get("motivation", 0) or 0)
            rem_mot = mot_now - c_amt
            has_eng = self.has_motivation_engine()
            is_repeatable_pure_active = (
                cfg_c.card_type == "active"
                and cfg_c.limit_count is None
                and "goodImpressionTurns+=" not in (cfg_c.dsl_actions or "")
            )
            if has_eng:
                if is_repeatable_pure_active and rem_mot < 2:
                    return False
            else:
                if is_repeatable_pure_active:
                    if rem_mot < 5:
                        return False
                elif rem_mot < 1:
                    return False
        hp_spill = 0
        rem_hp = self.stamina
        rem_pool = self.genki + self.stamina
        if not cost_waived and c_amt > 0:
            if c_var == "stamina":
                hp_spill = min(self.stamina, c_amt)
                rem_hp = self.stamina - c_amt
                rem_pool = self.genki + max(0, rem_hp)
            elif c_var == "cost":
                hp_spill = max(0, c_amt - self.genki)
                rem_hp = self.stamina - hp_spill
                rem_genki = max(0, self.genki - c_amt)
                rem_pool = rem_genki + max(0, rem_hp)
        if not cost_waived and c_var in ("stamina", "cost") and hp_spill > 0:
            if self.turns_remaining > 2 and rem_hp <= 2:
                return False
            # Avoid taking large HP spillover from `cost-=` (e.g. #484 エウレカ! cost-=12)
            # when another playable card in hand can build Genki shield first.
            if c_var == "cost" and hp_spill >= 4 and any(
                ("genki" in o.cfg._effect_names or "fixedGenki" in o.cfg._effect_names)
                for o in other_playable
            ):
                return False
            # Avoid dropping below an active stamina-threshold trigger (e.g. PI#210 stamina>=maxStamina*0.5)
            if has_other_action:
                orig_hp = self.stamina
                for tr in self.triggers:
                    if tr.limit is not None and tr.triggers_count >= tr.limit:
                        continue
                    if tr.ttl is not None and tr.ttl < 0:
                        continue
                    if tr.delay is not None and tr.delay >= 0:
                        continue
                    for atom in _flatten_and_conditions(tr.conditions):
                        if "stamina" in _collect_expr_identifiers(atom):
                            if self._eval_condition(atom):
                                self.stamina = max(0, rem_hp)
                                try:
                                    if not self._eval_condition(atom):
                                        return False
                                finally:
                                    self.stamina = orig_hp
        non_free_playable = [
            o for o in other_playable
            if not self.is_free_action_card(o)
        ]
        if non_free_playable and c_amt > 0:
            if c_var in ("motivation", "goodImpressionTurns", "concentration", "goodConditionTurns"):
                rem_val = int(self.buffs.get(c_var, 0) or 0) - c_amt
                if not any(
                    (ov := self._effective_cost(o.cfg, owner=o))[0] != c_var or rem_val >= ov[1]
                    for o in non_free_playable
                ):
                    return False
                if c_var == "goodConditionTurns":
                    for o in non_free_playable:
                        m_gc = re.search(r"goodConditionTurns\s*>=\s*(\d+)", o.cfg.dsl_conditions or "")
                        if m_gc and rem_val < int(m_gc.group(1)):
                            return False
            elif c_var == "stamina" and not cost_waived:
                if not any(
                    (ov := self._effective_cost(o.cfg, owner=o))[0] != "stamina" or rem_hp >= ov[1]
                    for o in non_free_playable
                ):
                    return False
            elif c_var == "cost" and not cost_waived:
                def _still_affordable_after_cost(o: CardInstance) -> bool:
                    ov_var, ov_amt = self._effective_cost(o.cfg, owner=o)
                    if ov_amt <= 0 or (ov_var in ("cost", "stamina") and self._is_stamina_cost_waived(o.cfg)):
                        return True
                    if ov_var == "cost":
                        return rem_pool >= ov_amt
                    if ov_var == "stamina":
                        return rem_hp >= ov_amt
                    return True
                if not any(_still_affordable_after_cost(o) for o in non_free_playable):
                    return False
        return True

    def legal_actions(self, *, include_voluntary_skip: bool = True) -> List[Tuple[str, int, str]]:
        """Return list of (kind, index, label): kind in {'card', 'drink', 'end_turn'}."""
        acts: List[Tuple[str, int, str]] = []
        has_playable_trouble = False
        for idx, inst in enumerate(self.hand):
            if self.can_play_card(inst):
                c_var, c_amt = self._effective_cost(inst.cfg, owner=inst)
                acts.append(("card", idx, f"{inst.cfg.name}({c_var}-{c_amt})"))
                if self.is_trouble_card(inst.cfg):
                    has_playable_trouble = True
        for didx, dr in enumerate(self.available_drinks):
            if not self.can_use_drink(dr):
                continue
            acts.append(("drink", didx, f"{dr.name}(#{dr.drink_id})"))
        forbid_skip_for_trouble = has_playable_trouble and self.is_trouble_exile_mandatory()
        if (not forbid_skip_for_trouble and include_voluntary_skip) or not any(a[0] == "card" for a in acts):
            acts.append(("end_turn", -1, "END_TURN"))
        return acts

    def play_card(self, hand_idx: int) -> None:
        inst = self.hand.pop(hand_idx)
        self._use_card(inst, using_free=False)

    def _use_card(self, inst: CardInstance, *, using_free: bool = False, consume_card_use: bool = True) -> None:
        cfg = inst.cfg
        prev_used = self.used_card
        prev_in_play = self.in_play_card
        prev_buff_cost_consumed = self._buff_cost_consumed
        prev_this_held = self._this_card_held
        prev_def_growth = self._deferred_in_play_growth
        prev_retrigger_claimed = self._retrigger_claimed_this_card
        self.used_card = inst
        self.in_play_card = inst
        self._this_card_held = False
        self._deferred_in_play_growth = []
        self._retrigger_claimed_this_card = False
        if self._record_logs:
            self.cards_played_log.append(f"T{self.turn}:{cfg.name}(再演)" if using_free else f"T{self.turn}:{cfg.name}")

        try:
            self._fire_phase("beforeCardUsed", is_direct=False)
            pre_cost_snap = self._snapshot_condition_state(card=inst, is_direct=False)

            skip_actions = False
            self._buff_cost_consumed = False
            memory_draw_count = 0
            if using_free:
                live_snap = self._snapshot_condition_state(card=inst, is_direct=False)
                for cond_node in cfg.parsed_effects.get("conditions") or []:
                    if not self._eval_condition(cond_node, snap=live_snap):
                        skip_actions = True
                        break
            else:
                outer_phase = self.phase
                self.phase = "processCost"
                try:
                    cost_var, eff_amt, nullify_key = self._effective_cost_with_nullify(cfg, owner=inst)
                    if nullify_key is not None:
                        self._set_buff_value(nullify_key, int(self.buffs.get(nullify_key, 0) or 0) - 1)
                    if cost_var == "cost" and eff_amt > 0:
                        shield_used = min(self.genki, eff_amt)
                        self.genki -= shield_used
                        if shield_used > 0:
                            self.consumed_genki += shield_used
                        hp_used = eff_amt - shield_used
                        self._consume_stamina(hp_used)
                    elif cost_var == "stamina" and eff_amt > 0:
                        self._consume_stamina(eff_amt)
                    elif cost_var != "cost" and eff_amt > 0:
                        prev_cost_buff = int(self.buffs.get(cost_var, 0) or 0)
                        self._set_buff_value(cost_var, prev_cost_buff - eff_amt)
                        new_cost_buff = int(self.buffs.get(cost_var, 0) or 0)
                        if cost_var == "goodImpressionTurns" and new_cost_buff < prev_cost_buff:
                            self.consumed_good_impression_turns += prev_cost_buff - new_cost_buff
                        if cost_var in CONSUMABLE_BUFF_FIELDS and new_cost_buff < prev_cost_buff:
                            self._buff_cost_consumed = True
                finally:
                    self.phase = outer_phase

                first_free = False
                if self.has_unused_memory_extra_use(inst):
                    bid = inst.cfg.base_id
                    new_cnt = self.memory_extra_use_counts.get(bid, 0) + 1
                    self.memory_extra_use_counts[bid] = new_cnt
                    effective_limit = int(
                        getattr(inst.cfg, "memory_extra_use_limit", 0)
                        or (1 if inst.cfg.free_extra_use_first_play else 0)
                    )
                    if new_cnt >= effective_limit:
                        self.memory_extra_used_uids.add(inst.uid)
                        self.memory_extra_used_base_ids.add(bid)
                    first_free = True
                    memory_draw_count = int(getattr(inst.cfg, "memory_draw_on_play", 0) or 0)
                    if self._record_logs:
                        draw_note = f"+抽{memory_draw_count}" if memory_draw_count > 0 else ""
                        self.memory_triggers_log.append(
                            f"T{self.turn}:{cfg.name}[uid={inst.uid}]->再動+1使用数{draw_note}({new_cnt}/{effective_limit})"
                        )
                if consume_card_use and not first_free:
                    self.card_uses_remaining = max(0, self.card_uses_remaining - 1)

                if self.has_unused_memory_exile(inst):
                    self.memory_exile_used_uids.add(inst.uid)
                    self.memory_exile_used_base_ids.add(inst.cfg.base_id)
                    exiled_name = self._exile_one_trouble()
                    if self._record_logs:
                        self.memory_triggers_log.append(
                            f"T{self.turn}:{cfg.name}[uid={inst.uid}]->除外:{exiled_name or '無トラブル'}"
                        )

            # cardUsed / activeCardUsed / mentalCardUsed (CardManager.js L561-578)
            self._fire_phase("cardUsed", condition_snapshot=pre_cost_snap, is_direct=False)
            if cfg.card_type == "active":
                self._fire_phase("activeCardUsed", condition_snapshot=pre_cost_snap, is_direct=False)
            elif cfg.card_type == "mental":
                self._fire_phase("mentalCardUsed", condition_snapshot=pre_cost_snap, is_direct=False)

            # Rule #3 & #8: strength2 deducts 1 fixed HP on any skill card play (even if card switches to preservation or nullifyCostCards > 0)
            if pre_cost_snap.stance == "strength2":
                self._deduct_fixed_stamina(1)

            if not skip_actions:
                outer_phase = self.phase
                prev_cm = self.concentration_multiplier
                prev_gcm = self.good_condition_multiplier
                prev_mm = self.motivation_multiplier
                prev_em = self.enthusiasm_multiplier
                self.phase = "processCard"
                try:
                    actions = cfg.parsed_effects.get("actions") or []
                    if self.double_card_effect_cards > 0 and cfg.rarity != "L":
                        self.double_card_effect_cards -= 1
                        self._next_counter_key -= 1
                        self.concentration_multiplier = 1.0
                        self.good_condition_multiplier = 1.0
                        self.motivation_multiplier = 1.0
                        self.enthusiasm_multiplier = 1.0
                        self._trigger_action_blocks(
                            actions,
                            owner=inst,
                            is_from_card=True,
                            counter_key=self._next_counter_key,
                        )
                    self.concentration_multiplier = 1.0
                    self.good_condition_multiplier = 1.0
                    self.motivation_multiplier = 1.0
                    self.enthusiasm_multiplier = 1.0
                    self._trigger_action_blocks(actions, owner=inst, is_from_card=True)
                finally:
                    self.concentration_multiplier = prev_cm
                    self.good_condition_multiplier = prev_gcm
                    self.motivation_multiplier = prev_mm
                    self.enthusiasm_multiplier = prev_em
                    self.phase = outer_phase

            # Flush deferred card-triggered in-play self-growth (e.g. #548 第一印象) after processCard completes
            if self._deferred_in_play_growth:
                for g_inst, g_lhs, g_op, g_val in self._deferred_in_play_growth:
                    if not _card_can_apply_growth(g_inst.cfg, g_lhs):
                        continue
                    cur_g = float(g_inst.growth.get(g_lhs, 0.0) or 0.0)
                    if g_op == "=":
                        g_inst.growth[g_lhs] = g_val
                    elif g_op == "+=":
                        g_inst.growth[g_lhs] = cur_g + g_val
                    elif g_op == "-=":
                        g_inst.growth[g_lhs] = cur_g - g_val
                self._deferred_in_play_growth.clear()

            self.cards_used += 1
            self.turn_cards_used += 1
            if cfg.card_type == "active":
                self.active_cards_used += 1

            post_action_snap = self._snapshot_condition_state(card=inst, is_direct=False)

            # Route played card AFTER actions complete (CardManager.js L602-615; skip if held via holdThisCard)
            if self._this_card_held or inst in self.held_pile:
                pass
            elif cfg.limit_count == 1:
                self.exhaust_pile.append(inst)
                self._fire_phase("cardRemoved", condition_snapshot=post_action_snap, is_direct=False)
            else:
                self.discard_pile.append(inst)

            if memory_draw_count > 0:
                self.draw_cards(memory_draw_count)

            if self._buff_cost_consumed:
                self._fire_phase("buffCostConsumed", condition_snapshot=pre_cost_snap, is_direct=False)
                self._buff_cost_consumed = False

            self._fire_phase("afterCardUsed", condition_snapshot=post_action_snap, is_direct=False)
            if cfg.card_type == "active":
                self._fire_phase("afterActiveCardUsed", condition_snapshot=post_action_snap, is_direct=False)
            elif cfg.card_type == "mental":
                self._fire_phase("afterMentalCardUsed", condition_snapshot=post_action_snap, is_direct=False)

            self.last_used_card = inst
        finally:
            self.used_card = prev_used
            self.in_play_card = prev_in_play
            self._buff_cost_consumed = prev_buff_cost_consumed
            self._this_card_held = prev_this_held
            self._deferred_in_play_growth = prev_def_growth
            self._retrigger_claimed_this_card = prev_retrigger_claimed

        if not using_free and consume_card_use and self.card_uses_remaining <= 0:
            self.end_turn()

    def use_drink(self, drink_idx: int) -> None:
        dr = self.available_drinks.pop(drink_idx)
        if self._record_logs:
            self.drinks_used_log.append(f"T{self.turn}:{dr.name}")
        fake_owner = CardInstance(
            uid=-dr.drink_id,
            cfg=CardConfig(
                card_id=-dr.drink_id,
                name=dr.name,
                base_id=-dr.drink_id,
                upgraded_id=None,
                card_type="drink",
                rarity=dr.rarity,
                upgraded=False,
                limit_count=1,
                force_initial_hand=False,
                p_idol_id=None,
                is_signature=False,
                source_type="drink",
            ),
        )
        outer_phase = self.phase
        self.phase = "useDrink"
        try:
            self._trigger_action_blocks(
                dr.parsed_effects.get("actions") or [],
                owner=fake_owner,
                is_from_card=False,
            )
        finally:
            self.phase = outer_phase

    def end_turn(self) -> None:
        # 0. Voluntary SKIP (remaining actions > 0) recovers +2 HP and fires turnSkipped
        if self.card_uses_remaining > 0:
            self.stamina = min(self.max_stamina, self.stamina + 2)
            self._fire_phase("turnSkipped", is_direct=False)

        # 1. Fire endOfTurn listeners BEFORE discarding hand (TurnManager.js L138 vs L167)
        self._fire_phase("endOfTurn", is_direct=False)

        # 2. Settle Good Impression score at end of turn
        # Note: `goodImpressionTurnsEffectBuff` (好印象強化) applies ONLY here to EOT ticks;
        # in-turn `score += goodImpressionTurns * k` (`好印象のXX%分パラメータ上昇`) is independent.
        gi = int(self.buffs.get("goodImpressionTurns", 0) or 0)
        if gi > 0:
            n_ticks = 1 + self.extra_gi_eot_triggers()
            raw_tick = gi * (1.0 + max(0.0, self.total_gi_effect_buff()))
            for _ in range(n_ticks):
                self.score += self._compute_final_score_gain(raw_tick, apply_sense_mods=True)

        # 3. Decrement turn-based stat durations (respecting EOT fresh flags) & timed buffs
        for bk in EOT_DECREMENT_FIELDS:
            if bk == "doubleBuffCostTurns" and self._is_anomaly_plan and self.timed_buff_cost_increase:
                continue
            if bk in self.fresh_turn_stat_buffs:
                self.fresh_turn_stat_buffs.discard(bk)
            elif self.buffs.get(bk, 0) > 0:
                self.buffs[bk] -= 1

        if self._is_anomaly_plan and self.timed_buff_cost_increase:
            self.timed_buff_cost_increase = self._step_timed_buffs(self.timed_buff_cost_increase)
            self.buffs["doubleBuffCostTurns"] = sum(int(v) for v, _t, _f in self.timed_buff_cost_increase)

        self.timed_gi_effect_buffs = self._step_timed_buffs(self.timed_gi_effect_buffs)
        self.timed_gi_gain_buffs = self._step_timed_buffs(self.timed_gi_gain_buffs)
        self.timed_gi_addition_buffs = self._step_timed_buffs(self.timed_gi_addition_buffs)
        self.timed_score_buffs = self._step_timed_buffs(self.timed_score_buffs)
        self.timed_extra_gi_eot = self._step_timed_buffs(self.timed_extra_gi_eot)
        self.timed_conc_effect_buffs = self._step_timed_buffs(self.timed_conc_effect_buffs)
        self.timed_gc_gain_buffs = self._step_timed_buffs(self.timed_gc_gain_buffs)
        self.timed_gc_addition_buffs = self._step_timed_buffs(self.timed_gc_addition_buffs)
        self.timed_conc_gain_buffs = self._step_timed_buffs(self.timed_conc_gain_buffs)
        self.timed_conc_addition_buffs = self._step_timed_buffs(self.timed_conc_addition_buffs)
        self.timed_mot_addition_buffs = self._step_timed_buffs(self.timed_mot_addition_buffs)
        self.timed_mot_gain_buffs = self._step_timed_buffs(self.timed_mot_gain_buffs)
        self.timed_score_debuffs = self._step_timed_buffs(self.timed_score_debuffs)
        self.timed_enthusiasm_bonus = self._step_timed_buffs(self.timed_enthusiasm_bonus)
        self.timed_enthusiasm_buff = self._step_timed_buffs(self.timed_enthusiasm_buff)
        self.timed_fp_charge_buff = self._step_timed_buffs(self.timed_fp_charge_buff)
        self.timed_fp_charge_addition_buffs = self._step_timed_buffs(self.timed_fp_charge_addition_buffs)
        self.timed_fp_effect_buff = self._step_timed_buffs(self.timed_fp_effect_buff)
        self.timed_strength_effect_buff = self._step_timed_buffs(self.timed_strength_effect_buff)
        if self.enthusiasm_extension_turns > 0:
            self.enthusiasm_extension_turns -= 1
            self._enthusiasm_active_turn = self.turn + 1
        else:
            self.enthusiasm = 0
            self._enthusiasm_active_turn = -1

        # 4. Reset one-turn fields & update trigger ttl/delay & prune expired triggers (ttl < 0)
        self.card_uses_remaining = 0
        self.turn_cards_used = 0
        surviving: List[ActiveTrigger] = []
        for tr in self.triggers:
            if tr.ttl is not None and tr.ttl != -1:
                tr.ttl -= 1
            if tr.delay is not None and tr.delay != -1:
                tr.delay -= 1
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            surviving.append(tr)
        self.triggers = surviving

        # 5. Discard remaining hand (TurnManager.js L167)
        while self.hand:
            self.discard_pile.append(self.hand.pop(0))

        # Rule #6: Release Full Power at the very end of the Full Power turn so #109 (#329/#330) fires here
        if self.stance == "fullPower":
            self._set_stance("none")
            self._just_released_full_power = True

        if self._record_logs:
            spec = self.current_turn_spec()
            self.turn_logs.append(
                f"T{self.turn}({spec.attribute} {spec.multiplier*100:.0f}%) end: "
                f"S={self.score}, HP={self.stamina}/{self.max_stamina}, G={self.genki}, "
                f"GI={self.buffs['goodImpressionTurns']}(+{int(round(self.total_gi_effect_buff()*100))}%), "
                f"Mot={self.buffs['motivation']}, Ex={len(self.exhaust_pile)}, Dis={len(self.discard_pile)}, Draw={len(self.draw_pile)}"
            )

        # 6. Advance turn if remaining
        self.turns_elapsed += 1
        self.turns_remaining -= 1
        if self.metamorphosis == "metamorphosisPreparation" and self.turns_elapsed >= (int(self.config.total_turns) // 2):
            self.metamorphosis = "metamorphosisPerformance"
        if self.turns_remaining <= 0:
            return
        self.turn += 1
        self._start_turn(is_first_turn=False)

    def _exile_one_trouble(self) -> Optional[str]:
        candidates: List[Tuple[List[CardInstance], int]] = []
        for zone in (self.hand, self.draw_pile, self.discard_pile):
            for idx, item in enumerate(zone):
                if item.cfg.card_type == "trouble" or item.cfg.card_id == 23 or item.cfg.base_id == 23:
                    candidates.append((zone, idx))
        if not candidates:
            return None
        zone, idx = self.rng.choice(candidates)
        exiled = zone[idx]
        self._remove_from_zone(zone, exiled)
        self.exhaust_pile.append(exiled)
        return exiled.cfg.name

    def _apply_growth_actions(
        self,
        target_specs: List[Any],
        actions: List[Dict[str, Any]],
        *,
        owner_uid: Optional[int] = None,
        trig: Optional[ActiveTrigger] = None,
    ) -> None:
        """Apply in-battle card growth (`target:... { g.* += ... }`) onto matched CardInstances."""
        active = self._active_instances()
        matched_uids: set[int] = set()
        for tspec in target_specs or ():
            matched_uids |= self._eval_target_ast(tspec, owner_uid=owner_uid)
        defer_in_play = bool(
            self.in_play_card is not None
            and self.phase in ("cardUsed", "activeCardUsed", "mentalCardUsed")
            and trig is not None
            and trig.owner_uid > 0
        )
        for uid in matched_uids:
            inst = active.get(uid)
            if inst is None:
                continue
            for act in actions or ():
                if not isinstance(act, dict) or act.get("type") != "assignment":
                    continue
                lhs = str(act.get("lhs") or "")
                op = str(act.get("op") or "+=")
                if not lhs.startswith("g."):
                    continue
                if not _card_can_apply_growth(inst.cfg, lhs):
                    continue
                val = float(self._eval_expr(act.get("rhs", 0), trig=trig))
                if defer_in_play and inst is self.in_play_card:
                    self._deferred_in_play_growth.append((inst, lhs, op, val))
                    continue
                cur = float(inst.growth.get(lhs, 0.0) or 0.0)
                if op == "=":
                    inst.growth[lhs] = val
                elif op == "+=":
                    inst.growth[lhs] = cur + val
                elif op == "-=":
                    inst.growth[lhs] = cur - val

    def _trigger_action_blocks(
        self,
        blocks: List[Dict[str, Any]],
        *,
        owner: Optional[CardInstance] = None,
        owner_name: Optional[str] = None,
        owner_uid: Optional[int] = None,
        is_from_card: bool,
        cond_snap: Optional[ConditionSnapshot] = None,
        counter_key: Optional[int] = None,
        trig: Optional[ActiveTrigger] = None,
    ) -> None:
        if not blocks:
            return
        eff_owner_name = (
            owner.cfg.name
            if owner is not None
            else (owner_name or (trig.owner_name if trig is not None else ""))
        )
        eff_owner_uid = (
            owner.uid
            if owner is not None
            else (owner_uid if owner_uid is not None else (trig.owner_uid if trig is not None else 0))
        )
        snap = cond_snap or self._snapshot_condition_state(
            card=owner if (is_from_card and owner is not None) else None,
        )
        for blk in blocks:
            if blk.get("phase"):
                ckey = int(counter_key) if counter_key is not None else eff_owner_uid
                self.card_effect_counters.setdefault(ckey, 0)
                self.card_turn_counters.setdefault(ckey, 0)
                phase_name = str(blk["phase"])
                limit_val = int(blk["limit"]) if blk.get("limit") is not None else None
                blk_actions = list(blk.get("actions") or [])
                blk_effects = list(blk.get("effects") or [])
                self.triggers.append(
                    ActiveTrigger(
                        owner_name=eff_owner_name,
                        owner_uid=eff_owner_uid,
                        phase=phase_name,
                        conditions=list(blk.get("conditions") or []),
                        actions=blk_actions,
                        effects=blk_effects,
                        targets=list(blk.get("targets") or []),
                        limit=limit_val,
                        ttl=int(blk["ttl"]) if blk.get("ttl") is not None else None,
                        delay=int(blk["delay"]) if blk.get("delay") is not None else None,
                        is_card_reservation=(is_from_card and phase_name == "turn" and limit_val == 1),
                        grants_double_card_effect=_actions_grant_double_card_effect(blk_actions, blk_effects),
                        counter_key=ckey,
                        group=int(blk.get("group", 0) or 0),
                    )
                )
                continue

            if blk.get("conditions"):
                if not all(self._eval_condition(c, snap=snap, trig=trig) for c in blk["conditions"]):
                    continue

            if blk.get("targets"):
                self._apply_growth_actions(blk["targets"], blk.get("actions") or [], owner_uid=eff_owner_uid, trig=trig)
            elif blk.get("actions"):
                prev_cm = self.concentration_multiplier
                prev_gcm = self.good_condition_multiplier
                prev_mm = self.motivation_multiplier
                prev_em = self.enthusiasm_multiplier
                self.concentration_multiplier = 1.0
                self.good_condition_multiplier = 1.0
                self.motivation_multiplier = 1.0
                self.enthusiasm_multiplier = 1.0
                try:
                    score_repeats = (
                        max(0, int(round(float(owner.growth.get("g.scoreTimes", 0.0) or 0.0))))
                        if (owner is not None and owner.growth)
                        else 0
                    )
                    for act in blk["actions"]:
                        self._exec_single_action(act, owner=owner, trig=trig)
                        if (
                            score_repeats > 0
                            and isinstance(act, dict)
                            and act.get("type") == "assignment"
                            and act.get("lhs") == "score"
                        ):
                            reps = score_repeats
                            score_repeats = 0
                            for _ in range(reps):
                                self._exec_single_action(act, owner=owner, trig=trig)
                finally:
                    self.concentration_multiplier = prev_cm
                    self.good_condition_multiplier = prev_gcm
                    self.motivation_multiplier = prev_mm
                    self.enthusiasm_multiplier = prev_em

            if blk.get("effects"):
                self._trigger_action_blocks(
                    blk["effects"],
                    owner=owner,
                    owner_name=eff_owner_name,
                    owner_uid=eff_owner_uid,
                    is_from_card=is_from_card,
                    cond_snap=snap,
                    counter_key=counter_key,
                    trig=trig,
                )

            if "type" in blk:
                self._exec_single_action(blk, owner=owner, trig=trig)

    def _fire_phase(
        self,
        phase: str,
        *,
        condition_snapshot: Optional[ConditionSnapshot] = None,
        registered_before: Optional[int] = None,
        is_direct: Optional[bool] = None,
    ) -> None:
        outer_phase = self.phase
        outer_parent = self.parent_phase
        outer_direct = self._current_change_is_direct
        outer_res_is_card = self._active_reservation_is_card
        outer_reactive_depth = self._reactive_phase_depth
        is_reactive = phase in REACTIVE_CHANGE_PHASES
        self.parent_phase = outer_phase
        self.phase = phase
        self._active_reservation_is_card = False
        if is_reactive:
            self._reactive_phase_depth += 1
        if is_direct is not None:
            self._current_change_is_direct = is_direct
        else:
            self._current_change_is_direct = (
                outer_phase not in REACTIVE_CHANGE_PHASES
                and outer_reactive_depth == 0
                and ((outer_phase in DIRECT_CHANGE_PHASES) or outer_res_is_card)
            )

        try:
            snapshot_triggers = (
                list(self.triggers[:registered_before])
                if registered_before is not None
                else list(self.triggers)
            )
            if condition_snapshot is not None:
                cond_snap = condition_snapshot
            else:
                needs_snap = False
                for tr in snapshot_triggers:
                    if tr.phase != phase:
                        continue
                    if tr.limit is not None and tr.triggers_count >= tr.limit:
                        continue
                    if tr.ttl is not None and tr.ttl < 0:
                        continue
                    if tr.delay is not None and tr.delay >= 0:
                        continue
                    if tr.grants_double_card_effect and self._retrigger_claimed_this_card:
                        continue
                    if tr.conditions or tr.effects:
                        needs_snap = True
                        break
                cond_snap = (
                    self._snapshot_condition_state(
                        card=self.used_card,
                        is_direct=self._current_change_is_direct,
                    )
                    if needs_snap
                    else None
                )

            # Stage P-items firing at cardUsed (#404 咲季の完全食・改; #343/#344 高くジャンプ！(+))
            if phase == "cardUsed":
                for it in self.config.p_items:
                    if it.mode != "stage" or it.trigger_on_nth_card_in_turn <= 0:
                        continue
                    n_mod = it.trigger_on_nth_card_in_turn
                    if (self.turn_cards_used % n_mod) != (n_mod - 1):
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    if it.grant_perm_gi_effect_buff > 0:
                        self.perm_gi_effect_buff += it.grant_perm_gi_effect_buff
                    if it.grant_indirect_gi > 0:
                        self._add_good_impression_indirect(it.grant_indirect_gi)
                    if it.grant_genki > 0:
                        self._grant_p_item_genki(int(it.grant_genki))
                    gi_gain_b = float(getattr(it, "grant_gi_gain_buff", 0.0) or 0.0)
                    if gi_gain_b > 0.0:
                        self._merge_timed_buff(
                            self.timed_gi_gain_buffs,
                            gi_gain_b,
                            max(1, int(getattr(it, "grant_gi_gain_buff_ttl", 0) or 1)),
                            not self.in_unfresh_phase,
                        )
                    if it.stamina_cost_on_trigger > 0:
                        self._consume_stamina(int(it.stamina_cost_on_trigger))

                # Stage P-items firing every N cards having a specific effect (#393/#394 知らない世界へ(+))
                used_effs = (
                    cond_snap.used_card_effect_names
                    if cond_snap is not None
                    else (self.used_card.cfg._effect_names if self.used_card is not None else frozenset())
                )
                for it in self.config.p_items:
                    trig_n = int(getattr(it, "trigger_every_n_effect_cards", 0) or 0)
                    eff_name = str(getattr(it, "trigger_effect_card_name", "") or "")
                    if it.mode != "stage" or trig_n <= 0 or not eff_name:
                        continue
                    if eff_name not in used_effs:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    new_cnt = self.p_item_effect_card_counters.get(it.item_id, 0) + 1
                    self.p_item_effect_card_counters[it.item_id] = new_cnt
                    if new_cnt % trig_n == 0:
                        self.p_item_trigger_counts[it.item_id] += 1
                        conc_per_rem = float(getattr(it, "grant_conc_per_removed", 0.0) or 0.0)
                        if conc_per_rem > 0.0:
                            raw_c = float(len(self.exhaust_pile)) * conc_per_rem
                            if raw_c > 0.0:
                                gained_c = self._compute_concentration_gain(raw_c)
                                if gained_c > 0:
                                    self._set_buff_value(
                                        "concentration",
                                        int(self.buffs.get("concentration", 0) or 0) + gained_c,
                                    )
                        if it.grant_genki > 0:
                            self._grant_p_item_genki(int(it.grant_genki))

            # Stage P-items firing at activeCardUsed (#459/#460 アイドル博士の必需品(+); #226/#227 相手への深い愛(+))
            if phase == "activeCardUsed":
                snap_buffs = cond_snap.buffs if cond_snap is not None else self.buffs
                gi_for_cond = int(snap_buffs.get("goodImpressionTurns", 0) or 0)
                mot_for_cond = int(snap_buffs.get("motivation", 0) or 0)
                for it in self.config.p_items:
                    if it.mode != "stage" or it.trigger_every_n_active_cards <= 0:
                        continue
                    if gi_for_cond < it.require_min_gi:
                        continue
                    if mot_for_cond < int(getattr(it, "require_min_mot", 0) or 0):
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    new_cnt = self.p_item_active_gi_counters.get(it.item_id, 0) + 1
                    self.p_item_active_gi_counters[it.item_id] = new_cnt
                    if new_cnt % it.trigger_every_n_active_cards == 0:
                        self.p_item_trigger_counts[it.item_id] += 1
                        if it.grant_genki > 0:
                            self._grant_p_item_genki(
                                int(it.grant_genki),
                                mot_mult=float(getattr(it, "grant_genki_mot_mult", 1.0) or 1.0),
                            )
                        if it.grant_indirect_gi > 0:
                            self._add_good_impression_indirect(float(it.grant_indirect_gi))
                        if it.grant_next_turn_draw > 0:
                            self.triggers.append(
                                ActiveTrigger(
                                    owner_name=it.name,
                                    owner_uid=-it.item_id,
                                    phase="turn",
                                    conditions=[],
                                    actions=[
                                        {
                                            "type": "call",
                                            "name": "drawCard",
                                            "args": [{"type": "number", "value": int(it.grant_next_turn_draw)}],
                                        }
                                    ],
                                    limit=1,
                                )
                            )
                        if it.stamina_cost_on_trigger > 0:
                            self._consume_stamina(int(it.stamina_cost_on_trigger))

            # Stage P-items firing at mentalCardUsed (#520/#521 乖離する美学(+))
            if phase == "mentalCardUsed":
                conc_for_cond = int(
                    (cond_snap.buffs if cond_snap is not None else self.buffs).get("concentration", 0) or 0
                )
                for it in self.config.p_items:
                    if it.mode != "stage" or int(getattr(it, "trigger_every_n_mental_cards", 0) or 0) <= 0:
                        continue
                    if conc_for_cond < int(getattr(it, "require_min_conc", 0) or 0):
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    new_cnt = self.p_item_mental_conc_counters.get(it.item_id, 0) + 1
                    self.p_item_mental_conc_counters[it.item_id] = new_cnt
                    if new_cnt % int(it.trigger_every_n_mental_cards) == 0:
                        self.p_item_trigger_counts[it.item_id] += 1
                        c_add = int(getattr(it, "grant_indirect_conc", 0) or 0)
                        if c_add > 0:
                            gained_c = self._compute_concentration_gain(c_add)
                            if gained_c > 0:
                                self._set_buff_value(
                                    "concentration",
                                    int(self.buffs.get("concentration", 0) or 0) + gained_c,
                                )
                        if it.grant_genki > 0 and int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                            mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
                            raw_g = float(it.grant_genki) + float(mot_now) * float(self.motivation_multiplier)
                            if int(self.buffs.get("uneaseTurns", 0) or 0) > 0:
                                raw_g *= 0.67
                            self.genki += _safe_ceil(raw_g)

            # Stage P-items firing at direct goodImpressionTurnsIncreased (#509 星々を統べる輝き+)
            if phase == "goodImpressionTurnsIncreased" and self._current_change_is_direct:
                is_fresh = not self.in_unfresh_phase
                for it in self.config.p_items:
                    if it.mode != "stage" or it.trigger_every_n_direct_gi <= 0:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_gi_counters[it.item_id] += 1
                    if self.p_item_gi_counters[it.item_id] % it.trigger_every_n_direct_gi == 0:
                        self.p_item_trigger_counts[it.item_id] += 1
                        if it.stamina_cost_on_trigger > 0:
                            self._consume_stamina(int(it.stamina_cost_on_trigger))
                        if it.grant_extra_gi_eot_triggers > 0:
                            self._merge_timed_buff(
                                self.timed_extra_gi_eot,
                                it.grant_extra_gi_eot_triggers,
                                max(1, it.grant_extra_gi_eot_ttl),
                                is_fresh,
                            )
                        if it.grant_gi_effect_buff > 0:
                            if it.grant_gi_effect_ttl is None:
                                self.perm_gi_effect_buff += it.grant_gi_effect_buff
                            else:
                                self._merge_timed_buff(
                                    self.timed_gi_effect_buffs,
                                    it.grant_gi_effect_buff,
                                    max(1, it.grant_gi_effect_ttl),
                                    is_fresh,
                                )

            # Stage P-items firing at direct motivationIncreased (#445/#446 強い意志の輝き(+))
            if phase == "motivationIncreased" and self._current_change_is_direct:
                for it in self.config.p_items:
                    if it.mode != "stage" or it.trigger_every_n_direct_mot <= 0:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    new_cnt = self.p_item_mot_counters.get(it.item_id, 0) + 1
                    self.p_item_mot_counters[it.item_id] = new_cnt
                    if new_cnt % it.trigger_every_n_direct_mot == 0:
                        self.p_item_trigger_counts[it.item_id] += 1
                        if int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                            mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
                            raw_g = float(it.grant_genki) + float(mot_now) * float(it.grant_genki_mot_mult)
                            if self.buffs.get("uneaseTurns", 0) > 0:
                                raw_g *= 0.67
                            self.genki += _safe_ceil(raw_g)
                        if it.stamina_cost_on_trigger > 0:
                            self._consume_stamina(int(it.stamina_cost_on_trigger))
                # #356/#357 ふさわしい、私(+): direct mot gain with genki>=7 -> indirect mot +4/+6, genki+1, fixedStamina-2
                for it in self.config.p_items:
                    min_g = int(getattr(it, "trigger_on_direct_mot_min_genki", 0) or 0)
                    if it.mode != "stage" or min_g <= 0:
                        continue
                    if self.genki < min_g:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    ind_mot = int(getattr(it, "grant_indirect_mot", 0) or 0)
                    if ind_mot > 0:
                        cur_m = int(self.buffs.get("motivation", 0) or 0)
                        gained_m = _safe_ceil(
                            (float(ind_mot) + float(self.total_mot_addition_buff()))
                            * (1.0 + max(0.0, self.total_mot_gain_buff()))
                        )
                        if gained_m > 0:
                            self._set_buff_value("motivation", cur_m + gained_m)
                    if it.grant_genki > 0:
                        self._grant_p_item_genki(int(it.grant_genki))
                    if it.stamina_cost_on_trigger > 0:
                        self._consume_stamina(int(it.stamina_cost_on_trigger))

            # Stage P-items firing at direct goodConditionTurnsIncreased (#409/#410 わたしたちの約束(+))
            if phase == "goodConditionTurnsIncreased" and self._current_change_is_direct:
                delta_val = int(
                    cond_snap.good_condition_turns_delta
                    if cond_snap is not None
                    else self.good_condition_turns_delta
                )
                conc_cond = int(
                    (cond_snap.buffs if cond_snap is not None else self.buffs).get("concentration", 0) or 0
                )
                for it in self.config.p_items:
                    min_delta = int(getattr(it, "trigger_on_direct_gc_delta_min", 0) or 0)
                    if it.mode != "stage" or min_delta <= 0:
                        continue
                    if delta_val < min_delta or conc_cond < int(getattr(it, "require_min_conc", 0) or 0):
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    cur_conc = int(self.buffs.get("concentration", 0) or 0)
                    gc_pct = float(getattr(it, "grant_gc_pct_of_conc", 0.0) or 0.0)
                    if gc_pct > 0.0:
                        raw_gc = float(cur_conc) * gc_pct
                        if raw_gc > 0.0:
                            base_gc = max(
                                0.0,
                                raw_gc
                                + float(self._metamorphosis_addition(raw_gc))
                                + float(self.total_gc_addition_buff()),
                            )
                            gained_gc = _safe_ceil(base_gc * (1.0 + max(0.0, self.total_gc_gain_buff())))
                            if gained_gc > 0:
                                self._set_buff_value(
                                    "goodConditionTurns",
                                    int(self.buffs.get("goodConditionTurns", 0) or 0) + gained_gc,
                                )
                    div_c = float(getattr(it, "divide_conc_on_trigger", 0.0) or 0.0)
                    if div_c > 0.0:
                        self._set_buff_value("concentration", _safe_ceil(float(cur_conc) / div_c))
                    if it.grant_perfect_condition > 0:
                        pc_base = max(
                            0,
                            int(it.grant_perfect_condition)
                            + self._metamorphosis_addition(float(it.grant_perfect_condition)),
                        )
                        if pc_base > 0:
                            self._set_buff_value(
                                "perfectConditionTurns",
                                int(self.buffs.get("perfectConditionTurns", 0) or 0) + pc_base,
                            )
                    if it.grant_genki > 0:
                        self._grant_p_item_genki(int(it.grant_genki))

            # Stage P-items firing at startOfTurn (e.g. 包まれるやさしさ: Vi turn & 好調>=10)
            if phase == "startOfTurn":
                for it in self.config.p_items:
                    if it.mode != "stage" or not it.trigger_attr_turn:
                        continue
                    if not self.current_turn_spec().attribute.lower().startswith(it.trigger_attr_turn.lower()):
                        continue
                    if int(self.buffs.get("goodConditionTurns", 0) or 0) < it.require_min_gc:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    if it.grant_perfect_condition > 0:
                        self._set_buff_value(
                            "perfectConditionTurns",
                            int(self.buffs.get("perfectConditionTurns", 0) or 0) + it.grant_perfect_condition,
                        )
                    if it.grant_genki > 0:
                        self._grant_p_item_genki(int(it.grant_genki))
                for it in self.config.p_items:
                    if it.mode != "stage" or it.trigger_start_of_turn_rem_eq <= 0:
                        continue
                    if self.turns_remaining != it.trigger_start_of_turn_rem_eq:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    if it.grant_genki_pct_of_consumed > 0 and int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                        mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
                        raw_g = float(self.consumed_genki) * float(it.grant_genki_pct_of_consumed) + float(mot_now)
                        if self.buffs.get("uneaseTurns", 0) > 0:
                            raw_g *= 0.67
                        if raw_g > 0:
                            self.genki += _safe_ceil(raw_g)
                    if it.grant_indirect_gi > 0:
                        self._add_good_impression_indirect(float(it.grant_indirect_gi))
                    if it.grant_extra_turns > 0:
                        self.turns_remaining += int(it.grant_extra_turns)
                        self.extra_turns_granted += int(it.grant_extra_turns)
                        self._extend_turn_schedule_for_extra_turns()
                    if it.grant_fixed_stamina > 0:
                        self.stamina = min(self.max_stamina, self.stamina + int(it.grant_fixed_stamina))
                    if it.lose_gi_on_trigger > 0:
                        self._set_buff_value(
                            "goodImpressionTurns",
                            int(self.buffs.get("goodImpressionTurns", 0) or 0) - int(it.lose_gi_on_trigger),
                        )
                    if it.grant_draw_cards > 0:
                        self.draw_cards(it.grant_draw_cards)
                    if it.stamina_cost_on_trigger > 0:
                        self._consume_stamina(int(it.stamina_cost_on_trigger))
                # #378/#379 だから、おいで(+): startOfTurn with goodImpressionTurns>=6 -> GI+10/+13, scoreDebuff(0.6,2), 5x mentalCardUsed mot+1
                for it in self.config.p_items:
                    min_gi_sot = int(getattr(it, "trigger_start_of_turn_min_gi", 0) or 0)
                    if it.mode != "stage" or min_gi_sot <= 0:
                        continue
                    if int(self.buffs.get("goodImpressionTurns", 0) or 0) < min_gi_sot:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    if it.grant_indirect_gi > 0:
                        self._add_good_impression_indirect(float(it.grant_indirect_gi))
                    s_deb = float(getattr(it, "grant_score_debuff", 0.0) or 0.0)
                    if s_deb > 0.0:
                        if int(self.buffs.get("nullifyDebuff", 0) or 0) > 0:
                            self.buffs["nullifyDebuff"] -= 1
                        else:
                            ttl_sd = max(1, int(getattr(it, "grant_score_debuff_ttl", 0) or 2))
                            self.timed_score_debuffs.append((s_deb, ttl_sd, not self.in_unfresh_phase))
                    mental_mot = int(getattr(it, "grant_mental_card_used_mot", 0) or 0)
                    if mental_mot > 0:
                        mental_lim = max(1, int(getattr(it, "grant_mental_card_used_mot_limit", 0) or 5))
                        self.triggers.append(
                            ActiveTrigger(
                                owner_name=it.name,
                                owner_uid=-it.item_id,
                                phase="mentalCardUsed",
                                conditions=[],
                                actions=[
                                    {
                                        "type": "assignment",
                                        "lhs": "motivation",
                                        "op": "+=",
                                        "rhs": {"type": "number", "value": mental_mot},
                                    }
                                ],
                                limit=mental_lim,
                                is_passive_card_effect=False,
                                is_card_reservation=False,
                            )
                        )

            # Stage P-items firing at afterStartOfTurn (e.g. #346/#347/#27092 届けたい想い(+): 残り3T以内 SSR移動 + 好調20%/30%集中 + 固定体力-1)
            if phase == "afterStartOfTurn":
                for it in self.config.p_items:
                    if it.mode != "stage" or it.trigger_turns_remaining_lte <= 0:
                        continue
                    if self.turns_remaining > it.trigger_turns_remaining_lte:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    if it.move_random_ssr_to_hand > 0 and len(self.hand) < self.MAX_HAND_SIZE:
                        ssr_cands = [
                            (zlist, inst)
                            for zlist in (self.draw_pile, self.discard_pile)
                            for inst in zlist
                            if inst.cfg.rarity == "SSR"
                        ]
                        for _ in range(it.move_random_ssr_to_hand):
                            if not ssr_cands or len(self.hand) >= self.MAX_HAND_SIZE:
                                break
                            zlist, moved_inst = ssr_cands.pop(self.rng.randrange(len(ssr_cands)))
                            if zlist is self.draw_pile:
                                old_idx = self.draw_pile.index(moved_inst)
                                if old_idx < self.pinned_top_deck_count:
                                    self.pinned_top_deck_count = max(0, self.pinned_top_deck_count - 1)
                            zlist.remove(moved_inst)
                            self.hand.append(moved_inst)
                            self.moved_card = moved_inst
                            self._fire_phase("cardMovedToHand", is_direct=True)
                    if it.grant_conc_pct_of_gc > 0:
                        cur_gc = int(self.buffs.get("goodConditionTurns", 0) or 0)
                        raw_add_c = float(cur_gc) * float(it.grant_conc_pct_of_gc)
                        if raw_add_c > 0.0:
                            gained = self._compute_concentration_gain(raw_add_c)
                            if gained > 0:
                                self._set_buff_value(
                                    "concentration",
                                    int(self.buffs.get("concentration", 0) or 0) + gained,
                                )
                    if it.stamina_cost_on_trigger > 0:
                        self._consume_stamina(int(it.stamina_cost_on_trigger))

            # Stage P-items firing at afterCardUsed (#442/#443 すべてを賭けた輝き(+); #158/#159 これでばっちり(+))
            if phase == "afterCardUsed" and self.used_card is not None:
                used_cfg = self.used_card.cfg
                used_eff_names = (
                    cond_snap.used_card_effect_names if cond_snap is not None else used_cfg._effect_names
                )
                for it in self.config.p_items:
                    eff_req = str(getattr(it, "trigger_after_effect_card_name", "") or "").strip()
                    if it.mode != "stage" or not eff_req:
                        continue
                    if eff_req not in used_eff_names:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    gi_pct = float(getattr(it, "grant_gi_pct_of_genki", 0.0) or 0.0)
                    if gi_pct > 0.0 and self.genki > 0:
                        self._add_good_impression_indirect(float(self.genki) * gi_pct)
                    if it.clear_genki_on_trigger and self.genki > 0:
                        self.consumed_genki += self.genki
                        self.genki = 0
                    gi_sc_mult = float(getattr(it, "gi_to_score_mult", 0.0) or 0.0)
                    if gi_sc_mult > 0.0:
                        cur_gi_now = int(self.buffs.get("goodImpressionTurns", 0) or 0)
                        if cur_gi_now > 0:
                            self.score += self._compute_final_score_gain(
                                float(cur_gi_now) * gi_sc_mult,
                                apply_sense_mods=True,
                            )
                    if it.stamina_cost_on_trigger > 0:
                        self._consume_stamina(int(it.stamina_cost_on_trigger))
                is_pidol_card = (
                    used_cfg.source_type == "pIdol"
                    or (used_cfg.is_signature and used_cfg.rarity != "L")
                )
                if is_pidol_card:
                    snap_stam = int(cond_snap.stamina if cond_snap is not None else self.stamina)
                    for it in self.config.p_items:
                        min_pct = float(getattr(it, "trigger_on_pidol_card_min_stamina_pct", 0.0) or 0.0)
                        if it.mode != "stage" or min_pct <= 0.0:
                            continue
                        if float(snap_stam) < float(self.max_stamina) * min_pct - 1e-9:
                            continue
                        if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                            continue
                        self.p_item_trigger_counts[it.item_id] += 1
                        cr_add = int(getattr(it, "grant_cost_reduction", 0) or 0)
                        if cr_add > 0:
                            self.buffs["costReduction"] = int(self.buffs.get("costReduction", 0) or 0) + cr_add
                        if it.grant_genki > 0 and int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                            mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
                            raw_g = float(it.grant_genki) + float(mot_now) * float(self.motivation_multiplier)
                            if int(self.buffs.get("uneaseTurns", 0) or 0) > 0:
                                raw_g *= 0.67
                            self.genki += _safe_ceil(raw_g)
                        if it.grant_card_uses > 0:
                            self.card_uses_remaining += int(it.grant_card_uses)
                        if it.stamina_cost_on_trigger > 0:
                            self._consume_stamina(int(it.stamina_cost_on_trigger))

                used_dsl = used_cfg.dsl_actions or ""
                if "goodConditionTurns+=" in used_dsl:
                    cur_gc = int(self.buffs.get("goodConditionTurns", 0) or 0)
                    for it in self.config.p_items:
                        if it.mode != "stage" or it.trigger_every_n_gc_cards <= 0:
                            continue
                        if cur_gc < it.require_min_gc:
                            continue
                        if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                            continue
                        self.p_item_sense_gc_counters[it.item_id] = self.p_item_sense_gc_counters.get(it.item_id, 0) + 1
                        if (
                            self.p_item_sense_gc_counters[it.item_id] % it.trigger_every_n_gc_cards == 0
                            and self.stamina >= it.stamina_cost_on_trigger
                        ):
                            self.p_item_trigger_counts[it.item_id] += 1
                            if it.stamina_cost_on_trigger > 0:
                                self._consume_stamina(int(it.stamina_cost_on_trigger))
                            if it.grant_perfect_condition > 0:
                                self._set_buff_value(
                                    "perfectConditionTurns",
                                    int(self.buffs.get("perfectConditionTurns", 0) or 0) + it.grant_perfect_condition,
                                )
                            if it.grant_card_uses > 0:
                                self.card_uses_remaining += it.grant_card_uses
                            if it.grant_draw_cards > 0:
                                self.draw_cards(it.grant_draw_cards)

            # Stage P-items firing strictly at afterMentalCardUsed (#319/#320 しゅきしゅきはーと(+); #87/#88 転がり続ける元気の源(+))
            if phase == "afterMentalCardUsed":
                snap_buffs_m = cond_snap.buffs if cond_snap is not None else self.buffs
                conc_for_cond = int(snap_buffs_m.get("concentration", 0) or 0)
                mot_for_cond = int(snap_buffs_m.get("motivation", 0) or 0)
                for it in self.config.p_items:
                    if it.mode != "stage" or not bool(getattr(it, "trigger_after_mental_card", False)):
                        continue
                    if conc_for_cond < int(getattr(it, "require_min_conc", 0) or 0):
                        continue
                    if mot_for_cond < int(getattr(it, "require_min_mot", 0) or 0):
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    ind_mot = int(getattr(it, "grant_indirect_mot", 0) or 0)
                    if ind_mot > 0:
                        cur_m = int(self.buffs.get("motivation", 0) or 0)
                        gain_mult = 1.0 + max(0.0, self.total_mot_gain_buff())
                        gained_m = _safe_ceil((float(ind_mot) + float(self.total_mot_addition_buff())) * gain_mult)
                        if gained_m > 0:
                            self._set_buff_value("motivation", cur_m + gained_m)
                    if it.grant_genki > 0 and int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                        mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
                        raw_g = float(it.grant_genki) + float(mot_now) * float(self.motivation_multiplier)
                        if int(self.buffs.get("uneaseTurns", 0) or 0) > 0:
                            raw_g *= 0.67
                        self.genki += _safe_ceil(raw_g)
                    if it.grant_draw_cards > 0:
                        self.draw_cards(it.grant_draw_cards)
                    if it.grant_card_uses > 0:
                        self.card_uses_remaining += int(it.grant_card_uses)
                    mental_dbl_ttl = int(getattr(it, "grant_mental_double_card_effect_ttl", 0) or 0)
                    if mental_dbl_ttl > 0:
                        self.triggers.append(
                            ActiveTrigger(
                                owner_name=it.name,
                                owner_uid=-it.item_id,
                                phase="mentalCardUsed",
                                conditions=[
                                    {
                                        "type": "comparison",
                                        "op": "!=",
                                        "left": {"type": "identifier", "name": "cardRarity"},
                                        "right": {"type": "identifier", "name": "L"},
                                    }
                                ],
                                actions=[
                                    {
                                        "type": "assignment",
                                        "lhs": "doubleCardEffectCards",
                                        "op": "+=",
                                        "rhs": {"type": "number", "value": 1},
                                    }
                                ],
                                limit=1,
                                ttl=mental_dbl_ttl,
                                is_passive_card_effect=False,
                                grants_double_card_effect=True,
                            )
                        )

            # Stage P-items firing at endOfTurn (e.g. #9136 夢を創るステッキ; #514/#515 お返しの髪飾り(+))
            if phase == "endOfTurn":
                for it in self.config.p_items:
                    if it.mode != "stage":
                        continue
                    if (
                        int(getattr(it, "trigger_eot_turns_rem_lte", 0) or 0) > 0
                        and float(getattr(it, "grant_eot_score", 0.0) or 0.0) > 0.0
                        and self.turns_remaining <= int(it.trigger_eot_turns_rem_lte)
                        and (it.max_triggers is None or self.p_item_trigger_counts[it.item_id] < it.max_triggers)
                    ):
                        self.p_item_trigger_counts[it.item_id] += 1
                        self.score += self._compute_final_score_gain(
                            float(it.grant_eot_score),
                            apply_sense_mods=True,
                        )
                    if it.trigger_every_n_turns_eot <= 0:
                        continue
                    if (self.turn % it.trigger_every_n_turns_eot) != 0:
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    if it.genki_to_score_mult > 0 and self.genki > 0:
                        self.score += self._compute_final_score_gain(
                            float(self.genki) * float(it.genki_to_score_mult),
                            apply_sense_mods=True,
                        )
                    if it.clear_genki_on_trigger and self.genki > 0:
                        self.consumed_genki += self.genki
                        self.genki = 0
                    if it.grant_next_turn_draw > 0:
                        self.triggers.append(
                            ActiveTrigger(
                                owner_name=it.name,
                                owner_uid=-it.item_id,
                                phase="turn",
                                conditions=[],
                                actions=[
                                    {
                                        "type": "call",
                                        "name": "drawCard",
                                        "args": [{"type": "number", "value": int(it.grant_next_turn_draw)}],
                                    }
                                ],
                                limit=1,
                            )
                        )

            # Stage P-items firing at afterStartOfStage (#512/#513 なにかが変わる予感(+); #518/#519 従者の必需品(+))
            if phase == "afterStartOfStage":
                for it in self.config.p_items:
                    if it.mode != "stage":
                        continue
                    has_meta = bool(getattr(it, "after_start_of_stage_metamorphosis", False))
                    c_add = int(getattr(it, "after_start_of_stage_conc", 0) or 0)
                    gc_add = int(getattr(it, "after_start_of_stage_gc", 0) or 0)
                    s_debuff = float(getattr(it, "after_start_of_stage_score_debuff", 0.0) or 0.0)
                    if not (has_meta or c_add > 0 or gc_add > 0 or s_debuff > 0.0):
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    if has_meta:
                        self.metamorphosis = "metamorphosisPreparation"
                    if self.config.skip_start_of_stage_stat_items:
                        if has_meta:
                            self.p_item_trigger_counts[it.item_id] += 1
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    if c_add > 0:
                        gained_c = self._compute_concentration_gain(c_add)
                        if gained_c > 0:
                            self._set_buff_value(
                                "concentration",
                                int(self.buffs.get("concentration", 0) or 0) + gained_c,
                            )
                    if gc_add > 0:
                        base_gc = max(0, gc_add + self._metamorphosis_addition(gc_add) + self.total_gc_addition_buff())
                        gained_gc = _safe_ceil(base_gc * (1.0 + max(0.0, self.total_gc_gain_buff()))) if base_gc > 0 else 0
                        if gained_gc > 0:
                            self._set_buff_value(
                                "goodConditionTurns",
                                int(self.buffs.get("goodConditionTurns", 0) or 0) + gained_gc,
                            )
                    if s_debuff > 0.0:
                        if int(self.buffs.get("nullifyDebuff", 0) or 0) > 0:
                            self.buffs["nullifyDebuff"] -= 1
                        else:
                            ttl_d = max(1, int(getattr(it, "after_start_of_stage_score_debuff_ttl", 0) or 2))
                            self.timed_score_debuffs.append((s_debuff, ttl_d, not self.in_unfresh_phase))

            # Stage P-items firing at startOfStage (#386/#387 みちなるシグナル(+); #402/#403 すべてを超えた先へ(+))
            if phase == "startOfStage" and not self.config.skip_start_of_stage_stat_items:
                for it in self.config.p_items:
                    if it.mode != "stage":
                        continue
                    s_debuff = float(getattr(it, "start_of_stage_score_debuff", 0.0) or 0.0)
                    has_s_eff = (
                        int(getattr(it, "start_of_stage_genki", 0) or 0) > 0
                        or int(getattr(it, "start_of_stage_motivation", 0) or 0) > 0
                        or float(getattr(it, "start_of_stage_lose_stamina_pct", 0.0) or 0.0) > 0.0
                        or s_debuff > 0.0
                    )
                    if not has_s_eff:
                        continue
                    g_add = int(getattr(it, "start_of_stage_genki", 0) or 0)
                    if g_add > 0 and int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                        mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
                        raw_g = float(g_add + mot_now)
                        if int(self.buffs.get("uneaseTurns", 0) or 0) > 0:
                            raw_g *= 0.67
                        self.genki += _safe_ceil(raw_g)
                    m_add = int(getattr(it, "start_of_stage_motivation", 0) or 0)
                    if m_add > 0:
                        self._set_buff_value(
                            "motivation",
                            int(self.buffs.get("motivation", 0) or 0) + m_add,
                        )
                    lose_pct = float(getattr(it, "start_of_stage_lose_stamina_pct", 0.0) or 0.0)
                    if lose_pct > 0.0:
                        prev_s = self.stamina
                        self.stamina = max(
                            0,
                            _safe_ceil(float(self.stamina) - float(self.max_stamina) * lose_pct),
                        )
                        if self.stamina < prev_s:
                            self.consumed_stamina += prev_s - self.stamina
                    if s_debuff > 0.0:
                        self.p_item_trigger_counts[it.item_id] += 1
                        if int(self.buffs.get("nullifyDebuff", 0) or 0) > 0:
                            self.buffs["nullifyDebuff"] -= 1
                        else:
                            ttl_sd = max(1, int(getattr(it, "start_of_stage_score_debuff_ttl", 0) or 4))
                            self.timed_score_debuffs.append((s_debuff, ttl_sd, not self.in_unfresh_phase))

            # Stage P-items firing at turn milestones (#402/#403 すべてを超えた先へ(+))
            if phase == "turn":
                for it in self.config.p_items:
                    if it.mode != "stage":
                        continue
                    milestones = getattr(it, "turn_milestone_triggers", ()) or ()
                    for t_el, m_add, gi_add, cu_add in milestones:
                        ms_key = (it.item_id, int(t_el))
                        if ms_key in self.p_item_milestones_fired or self.turns_elapsed != int(t_el):
                            continue
                        if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                            continue
                        self.p_item_milestones_fired.add(ms_key)
                        self.p_item_trigger_counts[it.item_id] += 1
                        if int(m_add) > 0:
                            gained_m = _safe_ceil(
                                (float(m_add) + float(self.total_mot_addition_buff()))
                                * (1.0 + max(0.0, self.total_mot_gain_buff()))
                            )
                            if gained_m > 0:
                                self._set_buff_value(
                                    "motivation",
                                    int(self.buffs.get("motivation", 0) or 0) + gained_m,
                                )
                        if int(gi_add) > 0:
                            self._add_good_impression_indirect(float(gi_add))
                        if int(cu_add) > 0:
                            self.card_uses_remaining += int(cu_add)

            # Stage P-items firing at buffCostConsumed (e.g. #384/#385 ひろがる未来へ(+); #386/#387 みちなるシグナル(+); #475/#476 夏の足音(+))
            if phase == "buffCostConsumed":
                snap_buffs = cond_snap.buffs if cond_snap is not None else self.buffs
                conc_for_cond = int(snap_buffs.get("concentration", 0) or 0)
                gc_for_cond = int(snap_buffs.get("goodConditionTurns", 0) or 0)
                is_fresh = not self.in_unfresh_phase
                for it in self.config.p_items:
                    if it.mode != "stage" or not bool(getattr(it, "trigger_on_buff_cost_consumed", False)):
                        continue
                    if conc_for_cond < int(getattr(it, "require_min_conc", 0) or 0):
                        continue
                    if gc_for_cond < int(getattr(it, "require_min_gc", 0) or 0):
                        continue
                    if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                        continue
                    self.p_item_trigger_counts[it.item_id] += 1
                    heal_pct = float(getattr(it, "heal_fixed_stamina_pct", 0.0) or 0.0)
                    if heal_pct > 0.0:
                        self.stamina = min(
                            self.max_stamina,
                            _safe_ceil(float(self.stamina) + float(self.max_stamina) * heal_pct),
                        )
                    if float(getattr(it, "grant_perm_gi_effect_buff", 0.0) or 0.0) > 0.0:
                        self.perm_gi_effect_buff += float(it.grant_perm_gi_effect_buff)
                    c_add = int(getattr(it, "grant_indirect_conc", 0) or 0)
                    if c_add > 0:
                        gained_c = self._compute_concentration_gain(c_add)
                        if gained_c > 0:
                            self._set_buff_value(
                                "concentration",
                                int(self.buffs.get("concentration", 0) or 0) + gained_c,
                            )
                    lose_gc = int(getattr(it, "lose_gc_on_trigger", 0) or 0)
                    if lose_gc > 0:
                        self._set_buff_value(
                            "goodConditionTurns",
                            int(self.buffs.get("goodConditionTurns", 0) or 0) - lose_gc,
                        )
                    if int(getattr(it, "grant_next_turn_draw", 0) or 0) > 0:
                        self.triggers.append(
                            ActiveTrigger(
                                owner_name=it.name,
                                owner_uid=-it.item_id,
                                phase="turn",
                                conditions=[],
                                actions=[
                                    {
                                        "type": "call",
                                        "name": "drawCard",
                                        "args": [{"type": "number", "value": int(it.grant_next_turn_draw)}],
                                    }
                                ],
                                limit=1,
                            )
                        )
                    c_eff = float(getattr(it, "grant_conc_effect_buff", 0.0) or 0.0)
                    if c_eff > 0.0:
                        c_eff_ttl = getattr(it, "grant_conc_effect_ttl", None)
                        if c_eff_ttl is None:
                            self.perm_conc_effect_buff += c_eff
                        else:
                            self.timed_conc_effect_buffs.append((c_eff, max(1, int(c_eff_ttl)), is_fresh))
                    if it.grant_genki > 0 and int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                        mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
                        raw_g = float(it.grant_genki) + float(mot_now) * float(self.motivation_multiplier)
                        if int(self.buffs.get("uneaseTurns", 0) or 0) > 0:
                            raw_g *= 0.67
                        self.genki += _safe_ceil(raw_g)

            matching_trigs = [tr for tr in snapshot_triggers if tr.phase == phase]
            groups_present = sorted({int(getattr(tr, "group", 0) or 0) for tr in matching_trigs})
            if phase == "afterStartOfTurn" and any(
                it.mode == "stage" and int(getattr(it, "trigger_after_start_of_turn_min_mot", 0) or 0) > 0
                for it in self.config.p_items
            ):
                if 1 not in groups_present:
                    groups_present = sorted({*groups_present, 1})

            for grp in groups_present:
                grp_trigs = [tr for tr in matching_trigs if int(getattr(tr, "group", 0) or 0) == grp]
                grp_snap = (
                    cond_snap
                    if (condition_snapshot is not None or grp == (groups_present[0] if groups_present else 0))
                    else self._snapshot_condition_state(
                        card=self.used_card,
                        is_direct=self._current_change_is_direct,
                    )
                )
                for tr in grp_trigs:
                    if tr.limit is not None and tr.triggers_count >= tr.limit:
                        continue
                    if tr.ttl is not None and tr.ttl < 0:
                        continue
                    if tr.delay is not None and tr.delay >= 0:
                        continue
                    if tr.grants_double_card_effect and self._retrigger_claimed_this_card:
                        continue
                    if tr.conditions and not all(self._eval_condition(c, snap=grp_snap, trig=tr) for c in tr.conditions):
                        continue
                    tr.triggers_count += 1
                    if tr.grants_double_card_effect:
                        self._retrigger_claimed_this_card = True
                    if tr.p_item_id is not None:
                        self.p_item_trigger_counts[tr.p_item_id] = self.p_item_trigger_counts.get(tr.p_item_id, 0) + 1
                    prev_res = self._active_reservation_is_card
                    prev_cm = self.concentration_multiplier
                    prev_gcm = self.good_condition_multiplier
                    prev_mm = self.motivation_multiplier
                    prev_em = self.enthusiasm_multiplier
                    self._active_reservation_is_card = tr.is_card_reservation
                    self.concentration_multiplier = 1.0
                    self.good_condition_multiplier = 1.0
                    self.motivation_multiplier = 1.0
                    self.enthusiasm_multiplier = 1.0
                    try:
                        if tr.targets:
                            self._apply_growth_actions(tr.targets, tr.actions, owner_uid=tr.owner_uid, trig=tr)
                        else:
                            for act in tr.actions:
                                self._exec_single_action(act, trig=tr)
                        if tr.effects:
                            owner_inst = self._active_instances().get(tr.owner_uid)
                            if owner_inst is None and tr.owner_uid >= 0:
                                owner_inst = self.used_card
                            if owner_inst is not None or tr.owner_uid < 0:
                                self._trigger_action_blocks(
                                    tr.effects,
                                    owner=owner_inst,
                                    owner_name=tr.owner_name,
                                    owner_uid=tr.owner_uid,
                                    is_from_card=tr.is_card_reservation,
                                    cond_snap=grp_snap,
                                    counter_key=tr.counter_key,
                                    trig=tr,
                                )
                    finally:
                        self.concentration_multiplier = prev_cm
                        self.good_condition_multiplier = prev_gcm
                        self.motivation_multiplier = prev_mm
                        self.enthusiasm_multiplier = prev_em
                        self._active_reservation_is_card = prev_res

                # Hardcoded group:1 afterStartOfTurn P-items (#180/#181 海の向こうまで(+)) run after group:0 triggers
                if phase == "afterStartOfTurn" and grp == 1:
                    for it in self.config.p_items:
                        min_mot = int(getattr(it, "trigger_after_start_of_turn_min_mot", 0) or 0)
                        if it.mode != "stage" or min_mot <= 0:
                            continue
                        cur_mot = int(self.buffs.get("motivation", 0) or 0)
                        if cur_mot < min_mot:
                            continue
                        if it.max_triggers is not None and self.p_item_trigger_counts[it.item_id] >= it.max_triggers:
                            continue
                        self.p_item_trigger_counts[it.item_id] += 1
                        mot_mult = float(getattr(it, "multiply_mot_on_trigger", 0.0) or 0.0)
                        if mot_mult > 0.0:
                            self._set_buff_value("motivation", _safe_ceil(float(cur_mot) * mot_mult))
                        if it.grant_draw_cards > 0:
                            self.draw_cards(int(it.grant_draw_cards))
                        if it.stamina_cost_on_trigger > 0:
                            self._consume_stamina(int(it.stamina_cost_on_trigger))
        finally:
            self.phase = outer_phase
            self.parent_phase = outer_parent
            self._current_change_is_direct = outer_direct
            self._active_reservation_is_card = outer_res_is_card
            self._reactive_phase_depth = outer_reactive_depth

    def _add_good_impression_direct(self, base_amt: float) -> None:
        if base_amt <= 0:
            return
        gain_mult = 1.0 + max(0.0, self.total_gi_gain_buff())
        gained = _safe_ceil((float(base_amt) + float(self.total_gi_addition_buff())) * gain_mult)
        cur = int(self.buffs.get("goodImpressionTurns", 0) or 0)
        new_val = cur + gained
        self._set_buff_value("goodImpressionTurns", new_val)
        if new_val > cur:
            prev_gid = self.good_impression_turns_delta
            self.good_impression_turns_delta = new_val - cur
            try:
                self._fire_phase("goodImpressionTurnsIncreased", is_direct=True)
            finally:
                self.good_impression_turns_delta = prev_gid

    def _add_good_impression_indirect(self, base_amt: float) -> None:
        if base_amt <= 0:
            return
        gain_mult = 1.0 + max(0.0, self.total_gi_gain_buff())
        gained = _safe_ceil((float(base_amt) + float(self.total_gi_addition_buff())) * gain_mult)
        cur = int(self.buffs.get("goodImpressionTurns", 0) or 0)
        new_val = cur + gained
        self._set_buff_value("goodImpressionTurns", new_val)
        if new_val > cur:
            self._fire_stat_increased("goodImpressionTurnsIncreased", "good_impression_turns_delta", new_val - cur, False)

    def _exec_single_action(
        self,
        act: Dict[str, Any],
        owner: Optional[CardInstance] = None,
        trig: Optional[ActiveTrigger] = None,
    ) -> None:
        atype = act.get("type")
        if atype == "target_growth":
            ouid = owner.uid if owner is not None else (trig.owner_uid if trig is not None else None)
            self._apply_growth_actions(
                act.get("targets") or [],
                act.get("actions") or [],
                owner_uid=ouid,
                trig=trig,
            )
            return
        if atype == "assignment":
            lhs = str(act.get("lhs") or "")
            lhs_name = act.get("lhsName")
            op = act.get("op")
            val = float(self._eval_expr(act.get("rhs", 0), trig=trig))

            if lhs == "effectCounter":
                if trig is not None:
                    ouid = self._trig_counter_key(trig)
                    if lhs_name == "turn":
                        cur = self.card_turn_counters.get(ouid, 0)
                        self.card_turn_counters[ouid] = int(val) if op == "=" else (cur + int(val))
                    else:
                        cur = self.card_effect_counters.get(ouid, 0)
                        new_cnt = int(val) if op == "=" else (cur + int(val))
                        self.card_effect_counters[ouid] = new_cnt
                        if ouid in (-9139, -424, -425):
                            self.p_item_sense_gc_counters[-ouid] = new_cnt
                return

            if lhs in DEBUFF_FIELDS and ((op == "+=" and val > 0) or (op == "=" and val > 0)):
                if self.buffs.get("nullifyDebuff", 0) > 0:
                    self.buffs["nullifyDebuff"] -= 1
                    return

            if lhs == "score" and op == "+=":
                # Apply per-instance runtime growth (e.g. target:all { g.score+=... }) matching resolvers.js L100-118
                if (
                    owner is not None
                    and owner.growth
                    and owner.cfg._has_score_action
                    and (not self._is_anomaly_plan or trig is None)
                ):
                    rhs_node = act.get("rhs")
                    if owner.growth.get("g.scoreByGoodImpressionTurns") and _ast_contains_identifier(
                        rhs_node, "goodImpressionTurns"
                    ):
                        val += float(self.buffs.get("goodImpressionTurns", 0) or 0) * float(
                            owner.growth["g.scoreByGoodImpressionTurns"]
                        )
                    elif owner.growth.get("g.scoreByMotivation") and _ast_contains_identifier(rhs_node, "motivation"):
                        val += float(self.buffs.get("motivation", 0) or 0) * float(owner.growth["g.scoreByMotivation"])
                    elif owner.growth.get("g.scoreByGenki") and _ast_contains_identifier(rhs_node, "genki"):
                        val += float(self.genki) * float(owner.growth["g.scoreByGenki"])
                    elif owner.growth.get("g.score"):
                        val += float(owner.growth["g.score"])
                # Direct / delayed `score += goodImpressionTurns * k` scales strictly by current GI stacks
                # (plus scoreBuffs & turn multiplier), independent of `goodImpressionTurnsEffectBuff` (EOT only).
                self.score += self._compute_final_score_gain(val, apply_sense_mods=True)
                return

            if op == "+=" and owner is not None and owner.growth and lhs in GROWABLE_FIELDS:
                if lhs != "genki" or (owner.cfg._has_genki_action and (not self._is_anomaly_plan or trig is None)):
                    g_add = float(owner.growth.get(f"g.{lhs}", 0.0) or 0.0)
                    if g_add:
                        val += g_add

            if lhs == "concentrationMultiplier":
                if op == "=":
                    self.concentration_multiplier = max(0.0, float(val))
                elif op == "+=":
                    self.concentration_multiplier = max(0.0, self.concentration_multiplier + float(val))
                elif op == "*=":
                    self.concentration_multiplier = max(0.0, self.concentration_multiplier * float(val))
                return

            if lhs == "goodConditionTurnsMultiplier":
                if op == "=":
                    self.good_condition_multiplier = max(0.0, float(val))
                elif op == "+=":
                    self.good_condition_multiplier = max(0.0, self.good_condition_multiplier + float(val))
                elif op == "*=":
                    self.good_condition_multiplier = max(0.0, self.good_condition_multiplier * float(val))
                return

            if lhs == "motivationMultiplier":
                if op == "=":
                    self.motivation_multiplier = max(0.0, float(val))
                elif op == "+=":
                    self.motivation_multiplier = max(0.0, self.motivation_multiplier + float(val))
                elif op == "*=":
                    self.motivation_multiplier = max(0.0, self.motivation_multiplier * float(val))
                return

            if lhs == "enthusiasmMultiplier":
                if op == "=":
                    self.enthusiasm_multiplier = max(0.0, float(val))
                elif op == "+=":
                    self.enthusiasm_multiplier = max(0.0, self.enthusiasm_multiplier + float(val))
                elif op == "*=":
                    self.enthusiasm_multiplier = max(0.0, self.enthusiasm_multiplier * float(val))
                return

            if lhs == "enthusiasmExtensionTurns":
                if op == "+=":
                    self.enthusiasm_extension_turns = max(0, self.enthusiasm_extension_turns + int(val))
                elif op == "=":
                    self.enthusiasm_extension_turns = max(0, int(val))
                return

            if lhs == "enthusiasm":
                if op == "+=":
                    self._add_enthusiasm(val)
                elif op == "=":
                    self.enthusiasm = max(0, _safe_ceil(float(val)))
                elif op == "-=":
                    self.enthusiasm = max(0, _safe_ceil(float(self.enthusiasm) - float(val)))
                elif op == "*=":
                    self.enthusiasm = max(0, _safe_ceil(float(self.enthusiasm) * float(val)))
                return

            if lhs == "fullPowerCharge":
                if op == "+=":
                    self._add_full_power_charge(val)
                elif op == "-=":
                    cur = int(self.buffs.get("fullPowerCharge", 0) or 0)
                    self._set_buff_value("fullPowerCharge", _safe_ceil(float(cur) - float(val)))
                elif op == "=":
                    self._set_buff_value("fullPowerCharge", _safe_ceil(float(val)))
                elif op == "/=":
                    if val > 0:
                        cur = int(self.buffs.get("fullPowerCharge", 0) or 0)
                        self._set_buff_value("fullPowerCharge", _safe_ceil(float(cur) / float(val)))
                elif op == "*=":
                    cur = int(self.buffs.get("fullPowerCharge", 0) or 0)
                    self._set_buff_value("fullPowerCharge", _safe_ceil(float(cur) * float(val)))
                return

            if lhs == "fixedGenki" and op == "+=":
                prev_g = self.genki
                self.genki = max(0, _safe_ceil(float(self.genki) + float(val)))
                if self.genki > prev_g:
                    self._fire_genki_increased_if_direct(self.genki - prev_g)
                return

            if lhs == "genki":
                if op == "+=":
                    if self.buffs.get("nullifyGenkiTurns", 0) > 0:
                        return
                    if float(val) > 0.0:
                        prev_g = self.genki
                        mot_now = max(0, int(self.buffs.get("motivation", 0) or 0))
                        raw_g = float(val) + float(mot_now) * float(self.motivation_multiplier)
                        if self.buffs.get("uneaseTurns", 0) > 0:
                            raw_g *= 0.67
                        self.genki += _safe_ceil(raw_g)
                        if self.genki > prev_g:
                            self._fire_genki_increased_if_direct(self.genki - prev_g)
                elif op == "=":
                    prev_g = self.genki
                    self.genki = max(0, _safe_ceil(float(val)))
                    if self.genki < prev_g:
                        self.consumed_genki += prev_g - self.genki
                    elif self.genki > prev_g:
                        self._fire_genki_increased_if_direct(self.genki - prev_g)
                elif op == "-=":
                    prev_g = self.genki
                    self.genki = max(0, _safe_ceil(float(self.genki) - max(0.0, float(val))))
                    if self.genki < prev_g:
                        self.consumed_genki += prev_g - self.genki
                elif op == "*=":
                    prev_g = self.genki
                    self.genki = max(0, _safe_ceil(float(self.genki) * float(val)))
                    if self.genki < prev_g:
                        self.consumed_genki += prev_g - self.genki
                    elif self.genki > prev_g:
                        self._fire_genki_increased_if_direct(self.genki - prev_g)
                elif op == "/=":
                    if val > 0:
                        prev_g = self.genki
                        self.genki = max(0, _safe_ceil(float(self.genki) / float(val)))
                        if self.genki < prev_g:
                            self.consumed_genki += prev_g - self.genki
                return

            if lhs == "goodImpressionTurns":
                is_direct = self._is_direct_change_context()
                if op == "+=":
                    if is_direct:
                        self._add_good_impression_direct(val)
                    else:
                        self._add_good_impression_indirect(val)
                elif op == "*=":
                    cur = int(self.buffs.get("goodImpressionTurns", 0) or 0)
                    new_val = _safe_ceil(cur * val)
                    self._set_buff_value("goodImpressionTurns", new_val)
                    if new_val > cur:
                        self._fire_stat_increased("goodImpressionTurnsIncreased", "good_impression_turns_delta", new_val - cur, is_direct)
                elif op == "-=":
                    cur = int(self.buffs.get("goodImpressionTurns", 0) or 0)
                    self._set_buff_value("goodImpressionTurns", _safe_ceil(float(cur) - float(val)))
                elif op == "=":
                    cur = int(self.buffs.get("goodImpressionTurns", 0) or 0)
                    new_val = _safe_ceil(float(val))
                    self._set_buff_value("goodImpressionTurns", new_val)
                    if new_val > cur:
                        self._fire_stat_increased("goodImpressionTurnsIncreased", "good_impression_turns_delta", new_val - cur, is_direct)
                elif op == "/=":
                    if val > 0:
                        cur = int(self.buffs.get("goodImpressionTurns", 0) or 0)
                        self._set_buff_value("goodImpressionTurns", _safe_ceil(float(cur) / float(val)))
                return

            if lhs == "cost" and op == "-=":
                eff_float = float(val) * self._stance_cost_multiplier()
                if self.buffs.get("halfCostTurns", 0) > 0:
                    eff_float *= 0.5
                if self.buffs.get("doubleCostTurns", 0) > 0:
                    eff_float *= 2.0
                eff_amt = _safe_ceil(eff_float)
                eff_amt -= int(self.buffs.get("costReduction", 0) or 0)
                eff_amt += int(self.buffs.get("costIncrease", 0) or 0)
                eff_amt = max(0, eff_amt)
                if eff_amt > 0:
                    shield_used = min(self.genki, eff_amt)
                    if shield_used > 0:
                        self.genki -= shield_used
                        self.consumed_genki += shield_used
                    hp_used = eff_amt - shield_used
                    if hp_used > 0:
                        self._consume_stamina(hp_used)
                return

            if lhs == "fixedStamina":
                if op == "-=":
                    prev_s = self.stamina
                    self.stamina = max(0, _safe_ceil(float(self.stamina) - float(val)))
                    if self.stamina < prev_s:
                        lost = prev_s - self.stamina
                        self.consumed_stamina += lost
                        self._fire_stamina_decreased_if_direct(lost)
                elif op == "+=":
                    self.stamina = min(self.max_stamina, _safe_ceil(float(self.stamina) + float(val)))
                return

            if lhs == "stamina":
                if op == "-=":
                    eff_float = float(val) * self._stance_cost_multiplier()
                    if self.buffs.get("halfCostTurns", 0) > 0:
                        eff_float *= 0.5
                    if self.buffs.get("doubleCostTurns", 0) > 0:
                        eff_float *= 2.0
                    cost_amt = _safe_ceil(eff_float)
                    cost_amt -= int(self.buffs.get("costReduction", 0) or 0)
                    cost_amt += int(self.buffs.get("costIncrease", 0) or 0)
                    self._consume_stamina(max(0, cost_amt))
                elif op == "+=":
                    self.stamina = min(self.max_stamina, _safe_ceil(float(self.stamina) + float(val)))
                elif op == "=":
                    prev_s = self.stamina
                    self.stamina = max(0, min(self.max_stamina, _safe_ceil(float(val))))
                    if self.stamina < prev_s:
                        lost = prev_s - self.stamina
                        self.consumed_stamina += lost
                        self._fire_stamina_decreased_if_direct(lost)
                elif op == "/=":
                    if val > 0:
                        prev_s = self.stamina
                        self.stamina = max(0, _safe_ceil(float(self.stamina) / float(val)))
                        if self.stamina < prev_s:
                            lost = prev_s - self.stamina
                            self.consumed_stamina += lost
                            self._fire_stamina_decreased_if_direct(lost)
                return

            if lhs == "cardUsesRemaining" and op == "+=":
                self.card_uses_remaining += int(val)
                return
            if lhs == "turnsRemaining" and op == "+=":
                self.turns_remaining += int(val)
                self.extra_turns_granted += int(val)
                self._extend_turn_schedule_for_extra_turns()
                return
            if lhs == "doubleCardEffectCards" and op == "+=":
                self.double_card_effect_cards += int(val)
                return

            if lhs == "goodConditionTurns":
                cur = int(self.buffs.get("goodConditionTurns", 0) or 0)
                is_direct = self._is_direct_change_context()
                if op == "+=":
                    amt = float(val)
                    if amt > 0.0:
                        base_v = max(0.0, amt + float(self._metamorphosis_addition(amt)))
                        gain_mult = 1.0 + max(0.0, self.total_gc_gain_buff())
                        add_b = self.total_gc_addition_buff()
                        raw_g = base_v + float(add_b)
                        gained = _safe_ceil(raw_g * gain_mult) if raw_g > 0.0 else 0
                        new_val = cur + gained
                        self._set_buff_value("goodConditionTurns", new_val)
                        if new_val > cur:
                            self._fire_stat_increased("goodConditionTurnsIncreased", "good_condition_turns_delta", new_val - cur, is_direct)
                elif op == "-=":
                    self._set_buff_value("goodConditionTurns", _safe_ceil(float(cur) - float(val)))
                elif op == "/=":
                    if val > 0:
                        self._set_buff_value("goodConditionTurns", _safe_ceil(float(cur) / float(val)))
                elif op == "=":
                    new_val = _safe_ceil(float(val))
                    self._set_buff_value("goodConditionTurns", new_val)
                    if new_val > cur:
                        self._fire_stat_increased("goodConditionTurnsIncreased", "good_condition_turns_delta", new_val - cur, is_direct)
                elif op == "*=":
                    new_val = _safe_ceil(cur * val)
                    self._set_buff_value("goodConditionTurns", new_val)
                    if val > 1.0 and new_val > cur:
                        self._fire_stat_increased("goodConditionTurnsIncreased", "good_condition_turns_delta", new_val - cur, is_direct)
                return

            if lhs == "concentration":
                cur = int(self.buffs.get("concentration", 0) or 0)
                is_direct = self._is_direct_change_context()
                if op == "+=":
                    amt = float(val)
                    if amt > 0.0:
                        gained = self._compute_concentration_gain(amt)
                        new_val = cur + gained
                        self._set_buff_value("concentration", new_val)
                        if new_val > cur:
                            self._fire_stat_increased("concentrationIncreased", "concentration_delta", new_val - cur, is_direct)
                elif op == "-=":
                    self._set_buff_value("concentration", _safe_ceil(float(cur) - float(val)))
                elif op == "/=":
                    if val > 0:
                        self._set_buff_value("concentration", _safe_ceil(float(cur) / float(val)))
                elif op == "=":
                    new_val = _safe_ceil(float(val))
                    self._set_buff_value("concentration", new_val)
                    if new_val > cur:
                        self._fire_stat_increased("concentrationIncreased", "concentration_delta", new_val - cur, is_direct)
                elif op == "*=":
                    new_val = _safe_ceil(cur * val)
                    self._set_buff_value("concentration", new_val)
                    if val > 1.0 and new_val > cur:
                        self._fire_stat_increased("concentrationIncreased", "concentration_delta", new_val - cur, is_direct)
                return

            if lhs == "perfectConditionTurns":
                cur = int(self.buffs.get("perfectConditionTurns", 0) or 0)
                amt = float(val)
                if op == "+=":
                    if amt > 0.0:
                        base_v = max(0.0, amt + float(self._metamorphosis_addition(amt)))
                        gained = _safe_ceil(base_v)
                        if gained > 0:
                            self._set_buff_value("perfectConditionTurns", cur + gained)
                elif op == "-=":
                    self._set_buff_value("perfectConditionTurns", _safe_ceil(float(cur) - amt))
                elif op == "/=":
                    if amt > 0.0:
                        self._set_buff_value("perfectConditionTurns", _safe_ceil(float(cur) / amt))
                elif op == "=":
                    self._set_buff_value("perfectConditionTurns", _safe_ceil(amt))
                elif op == "*=":
                    self._set_buff_value("perfectConditionTurns", _safe_ceil(float(cur) * amt))
                return

            if lhs == "motivation":
                cur = int(self.buffs.get("motivation", 0) or 0)
                amt = float(val)
                is_direct = self._is_direct_change_context()
                if op == "+=":
                    if amt > 0.0:
                        add_b = self.total_mot_addition_buff()
                        gain_mult = 1.0 + max(0.0, self.total_mot_gain_buff())
                        gained = _safe_ceil((amt + float(add_b)) * gain_mult)
                        new_v = cur + gained
                        self._set_buff_value("motivation", new_v)
                        if new_v > cur:
                            self._fire_stat_increased("motivationIncreased", "motivation_delta", new_v - cur, is_direct)
                elif op == "-=":
                    self._set_buff_value("motivation", _safe_ceil(float(cur) - amt))
                elif op == "/=":
                    if amt > 0.0:
                        self._set_buff_value("motivation", _safe_ceil(float(cur) / amt))
                elif op == "=":
                    new_v = _safe_ceil(amt)
                    self._set_buff_value("motivation", new_v)
                    if new_v > cur:
                        self._fire_stat_increased("motivationIncreased", "motivation_delta", new_v - cur, is_direct)
                elif op == "*=":
                    new_v = _safe_ceil(cur * val)
                    self._set_buff_value("motivation", new_v)
                    if val > 1.0 and new_v > cur:
                        self._fire_stat_increased("motivationIncreased", "motivation_delta", new_v - cur, is_direct)
                return

            if lhs == "doubleBuffCostTurns" and self._is_anomaly_plan:
                if op == "+=" and val > 0:
                    # Ruling #7: append (1, int(val), True) without merging so Turn 1 (+1) carries over and
                    # stacks with Turn 2's fresh (+1) into steady-state +2.
                    self.timed_buff_cost_increase.append((1, int(val), True))
                    self.buffs["doubleBuffCostTurns"] = sum(int(v) for v, _t, _f in self.timed_buff_cost_increase)
                elif op == "=" and val <= 0:
                    self.timed_buff_cost_increase.clear()
                    self.buffs["doubleBuffCostTurns"] = 0
                elif op == "=" and val > 0:
                    self.timed_buff_cost_increase = [(1, int(val), True)]
                    self.buffs["doubleBuffCostTurns"] = sum(int(v) for v, _t, _f in self.timed_buff_cost_increase)
                elif op == "-=" and val > 0:
                    dec = int(val)
                    while dec > 0 and self.timed_buff_cost_increase:
                        self.timed_buff_cost_increase.pop(0)
                        dec -= 1
                    self.buffs["doubleBuffCostTurns"] = sum(int(v) for v, _t, _f in self.timed_buff_cost_increase)
                return

            if (
                lhs in ("nullifyDebuff", "costReduction", "costIncrease", "nullifyCostCards", "nullifyCostActiveCards")
                or lhs in EOT_DECREMENT_FIELDS
                or lhs in DEBUFF_FIELDS
                or lhs in CONSUMABLE_BUFF_FIELDS
            ):
                cur = int(self.buffs.get(lhs, 0) or 0)
                if op == "+=":
                    self._set_buff_value(lhs, _safe_ceil(float(cur) + float(val)))
                elif op == "-=":
                    self._set_buff_value(lhs, _safe_ceil(float(cur) - float(val)))
                elif op == "/=":
                    if val > 0:
                        self._set_buff_value(lhs, _safe_ceil(float(cur) / float(val)))
                elif op == "=":
                    self._set_buff_value(lhs, _safe_ceil(float(val)))
                elif op == "*=":
                    self._set_buff_value(lhs, _safe_ceil(cur * val))
                return

        elif atype == "call":
            cname = act.get("name")
            if cname in DEBUFF_SPECIAL_ACTIONS and self.buffs.get("nullifyDebuff", 0) > 0:
                self.buffs["nullifyDebuff"] -= 1
                return
            args = [self._eval_expr(a, trig=trig) for a in (act.get("args") or [])]
            is_fresh = not self.in_unfresh_phase
            if cname == "setGoodImpressionTurnsEffectBuff":
                b_val = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_gi_effect_buff += b_val
                else:
                    self._merge_timed_buff(self.timed_gi_effect_buffs, b_val, ttl, is_fresh)
            elif cname == "setGoodImpressionTurnsBuff":
                b_val = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else 999
                self._merge_timed_buff(self.timed_gi_gain_buffs, b_val, ttl, is_fresh)
            elif cname == "setGoodImpressionTurnsAdditionBuff":
                b_val_i = _safe_ceil(float(args[0]))
                ttl = int(args[1]) if len(args) >= 2 else 999
                self._merge_timed_buff(self.timed_gi_addition_buffs, b_val_i, ttl, is_fresh)
            elif cname == "setGoodImpressionTurnsTimesBuff":
                b_val_i = _safe_ceil(float(args[0]))
                ttl = int(args[1]) if len(args) >= 2 else 999
                self._merge_timed_buff(self.timed_extra_gi_eot, b_val_i, ttl, is_fresh)
            elif cname == "setScoreBuff":
                b_val = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_score_buff += b_val
                else:
                    self._merge_timed_buff(self.timed_score_buffs, b_val, ttl, is_fresh)
            elif cname == "setConcentrationEffectBuff":
                b_val = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_conc_effect_buff += b_val
                else:
                    self._merge_timed_buff(self.timed_conc_effect_buffs, b_val, ttl, is_fresh)
            elif cname == "setConcentrationBuff":
                b_val = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_conc_gain_buff += b_val
                else:
                    self._merge_timed_buff(self.timed_conc_gain_buffs, b_val, ttl, is_fresh)
            elif cname == "setConcentrationAdditionBuff":
                b_val_i = _safe_ceil(float(args[0]))
                ttl = int(args[1]) if len(args) >= 2 else 999
                self._merge_timed_buff(self.timed_conc_addition_buffs, b_val_i, ttl, is_fresh)
            elif cname == "setGoodConditionTurnsBuff":
                b_val = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_gc_gain_buff += b_val
                else:
                    self._merge_timed_buff(self.timed_gc_gain_buffs, b_val, ttl, is_fresh)
            elif cname == "setGoodConditionTurnsAdditionBuff":
                b_val = _safe_ceil(float(args[0]))
                ttl = int(args[1]) if len(args) >= 2 else 999
                self._merge_timed_buff(self.timed_gc_addition_buffs, b_val, ttl, is_fresh)
            elif cname == "setMotivationAdditionBuff":
                b_val = _safe_ceil(float(args[0]))
                ttl = int(args[1]) if len(args) >= 2 else 999
                self._merge_timed_buff(self.timed_mot_addition_buffs, b_val, ttl, is_fresh)
            elif cname == "setMotivationBuff":
                b_val_f = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else 999
                self._merge_timed_buff(self.timed_mot_gain_buffs, b_val_f, ttl, is_fresh)
            elif cname == "setScoreDebuff":
                b_val_f = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else 999
                self._merge_timed_buff(self.timed_score_debuffs, b_val_f, ttl, is_fresh)
            elif cname == "setStance":
                raw_args = act.get("args") or []
                if raw_args:
                    a0 = raw_args[0]
                    sname = str((a0.get("name") or a0.get("value") or "") if isinstance(a0, dict) else a0)
                    if owner is not None and owner.growth and float(owner.growth.get("g.stanceLevel", 0.0) or 0.0) > 0:
                        if sname == "strength":
                            sname = "strength2"
                        elif sname == "preservation":
                            sname = "preservation2"
                    if sname:
                        self._set_stance(sname)
            elif cname == "setEnthusiasmBonus":
                b_val_i = _safe_ceil(float(args[0]))
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_enthusiasm_bonus += b_val_i
                else:
                    self._merge_timed_buff(self.timed_enthusiasm_bonus, b_val_i, ttl, is_fresh)
            elif cname == "setEnthusiasmBuff":
                b_val_f = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_enthusiasm_buff += b_val_f
                else:
                    self._merge_timed_buff(self.timed_enthusiasm_buff, b_val_f, ttl, is_fresh)
            elif cname == "setFullPowerChargeBuff":
                b_val_f = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_fp_charge_buff += b_val_f
                else:
                    self._merge_timed_buff(self.timed_fp_charge_buff, b_val_f, ttl, is_fresh)
            elif cname == "setFullPowerChargeAdditionBuff":
                b_val_i = _safe_ceil(float(args[0]))
                ttl = int(args[1]) if len(args) >= 2 else 999
                self._merge_timed_buff(self.timed_fp_charge_addition_buffs, b_val_i, ttl, is_fresh)
            elif cname == "setFullPowerEffectBuff":
                b_val_f = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_fp_effect_buff += b_val_f
                else:
                    self._merge_timed_buff(self.timed_fp_effect_buff, b_val_f, ttl, is_fresh)
            elif cname == "setStrengthEffectBuff":
                b_val_f = float(args[0])
                ttl = int(args[1]) if len(args) >= 2 else None
                if ttl is None:
                    self.perm_strength_effect_buff += b_val_f
                else:
                    self._merge_timed_buff(self.timed_strength_effect_buff, b_val_f, ttl, is_fresh)
            elif cname == "decreaseFullPowerCharge":
                dec = _safe_ceil(float(args[0])) if args else 0
                if dec > 0:
                    cur = int(self.buffs.get("fullPowerCharge", 0) or 0)
                    self._set_buff_value("fullPowerCharge", max(0, cur - dec))
            elif cname in ("holdThisCard", "holdThis"):
                if owner is not None and owner.uid > 0:
                    self._hold_instance(owner)
            elif cname == "holdCard":
                if args:
                    want_id = int(args[0])
                    target_ast = act.get("target")
                    found_inst: Optional[CardInstance] = None
                    if target_ast is not None:
                        owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                        matching_uids = self._eval_target_ast(target_ast, owner_uid=owner_uid)
                        for zlist in (self.draw_pile, self.discard_pile, self.hand, self.exhaust_pile):
                            for c in zlist:
                                if c.uid in matching_uids and (c.cfg.base_id == want_id or c.cfg.card_id == want_id):
                                    found_inst = c
                                    break
                            if found_inst is not None:
                                break
                    else:
                        for zlist in (self.draw_pile, self.discard_pile, self.hand):
                            for c in zlist:
                                if c.cfg.base_id == want_id or c.cfg.card_id == want_id:
                                    found_inst = c
                                    break
                            if found_inst is not None:
                                break
                    if found_inst is not None:
                        self._hold_instance(found_inst)
            elif cname in ("holdSelected", "holdSelectedUpto"):
                n_sel = int(args[0]) if args else 1
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(act.get("target"), owner_uid=owner_uid)
                cands_h: List[CardInstance] = []
                for zlist in (self.hand, self.draw_pile, self.discard_pile, self.exhaust_pile):
                    for c in zlist:
                        if c.uid in matching_uids and c is not self.in_play_card:
                            cands_h.append(c)
                cands_h.sort(key=self._rank_card_for_hold, reverse=True)
                owner_dsl = (owner.cfg.dsl_actions or "") if owner is not None else ""
                is_held_score_times_buff = bool(
                    owner is not None
                    and "target:held" in owner_dsl
                    and "g.scoreTimes" in owner_dsl
                )
                if cname == "holdSelectedUpto":
                    cands_h = [c for c in cands_h if self._rank_card_for_hold(c)[0] >= 0]
                    if is_held_score_times_buff:
                        # #753/#754 本領発揮(+): only move direct-scoring cards (non-scorers gain +0 scoreTimes
                        # while eating +6/+2 cost), and preserve target cards ALREADY in self.held_pile!
                        cands_h = [c for c in cands_h if c.cfg._has_score_action]
                        sim_held = list(self.held_pile)
                        picked_h: List[CardInstance] = []
                        for cand in cands_h:
                            if len(picked_h) >= max(0, n_sel):
                                break
                            if len(sim_held) < 2:
                                sim_held.append(cand)
                                picked_h.append(cand)
                            else:
                                oldest = sim_held[0]
                                cand_rank = self._rank_card_for_hold(cand)
                                old_rank = self._rank_card_for_hold(oldest)
                                should_replace = (
                                    (not oldest.cfg._has_score_action)
                                    or (cand.cfg.base_id == 787 and oldest.cfg.base_id != 787)
                                    or (cand_rank[0] >= old_rank[0] + 10)
                                )
                                if should_replace:
                                    sim_held.pop(0)
                                    sim_held.append(cand)
                                    picked_h.append(cand)
                    else:
                        picked_h = cands_h[: max(0, n_sel)]
                else:
                    picked_h = cands_h[: max(0, n_sel)]
                # On 2-card hold (#753 本領発揮), hold #787 second so #787's cardMovedToHeld buffs BOTH cards!
                if len(picked_h) == 2 and picked_h[0].cfg.base_id == 787 and picked_h[1].cfg.base_id != 787:
                    picked_h = [picked_h[1], picked_h[0]]
                for c in picked_h:
                    self._hold_instance(c)
            elif cname == "holdRandom":
                n_sel = int(args[0]) if args else 1
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(act.get("target"), owner_uid=owner_uid)
                cands_hr: List[CardInstance] = []
                for zlist in (self.hand, self.draw_pile, self.discard_pile, self.exhaust_pile):
                    for c in zlist:
                        if c.uid in matching_uids and c is not self.in_play_card:
                            cands_hr.append(c)
                for _ in range(max(0, n_sel)):
                    if not cands_hr:
                        break
                    pick_idx = self.rng.randrange(len(cands_hr))
                    self._hold_instance(cands_hr.pop(pick_idx))
            elif cname == "moveHeldCardsToHand":
                self._move_held_cards_to_hand()
            elif cname == "drawCard":
                n_draw = int(args[0]) if args else 1
                self.draw_cards(n_draw)
            elif cname == "addCardToDeck":
                cid = int(args[0])
                cfg = self._get_card_config_cached(cid)
                new_inst = self._new_instance(cfg)
                self._register_passive_effects_for_card(new_inst)
                pos = self.rng.randint(0, len(self.draw_pile))
                self.draw_pile.insert(pos, new_inst)
                if pos < self.pinned_top_deck_count:
                    self.pinned_top_deck_count = min(len(self.draw_pile), self.pinned_top_deck_count + 1)
            elif cname == "addCardToTopOfDeck":
                cid = int(args[0])
                cfg = self._get_card_config_cached(cid)
                new_inst = self._new_instance(cfg)
                self._register_passive_effects_for_card(new_inst)
                self.draw_pile.insert(0, new_inst)
                self.pinned_top_deck_count = min(len(self.draw_pile), self.pinned_top_deck_count + 1)
            elif cname == "addCardToHand":
                if len(self.hand) < self.MAX_HAND_SIZE and args:
                    cid = int(args[0])
                    cfg = self._get_card_config_cached(cid)
                    new_inst = self._new_instance(cfg)
                    self._register_passive_effects_for_card(new_inst)
                    self.hand.append(new_inst)
            elif cname == "addRandomBasicCardToDeckAtRandom":
                n_pad = max(0, int(args[0])) if args else 1
                if n_pad > 0:
                    basic_ids = self._query_basic_padding_card_ids()
                    init_prefix = 0
                    if self.phase in ("startOfStage", "afterStartOfStage") and self.turns_elapsed == 0:
                        while init_prefix < len(self.draw_pile) and self.draw_pile[init_prefix].cfg.force_initial_hand:
                            init_prefix += 1
                    for _ in range(n_pad):
                        bcid = self.rng.choice(basic_ids)
                        bcfg = self._get_card_config_cached(bcid)
                        binst = self._new_instance(bcfg)
                        self._register_passive_effects_for_card(binst)
                        pos = self.rng.randint(init_prefix, len(self.draw_pile))
                        self.draw_pile.insert(pos, binst)
                        if pos < self.pinned_top_deck_count:
                            self.pinned_top_deck_count = min(len(self.draw_pile), self.pinned_top_deck_count + 1)
            elif cname == "addRandomUpgradedCardToHand":
                self._add_random_upgraded_card_to_hand(rarities=("R", "SR", "SSR"))
            elif cname == "addRandomUpgradedSSRCardToHand":
                self._add_random_upgraded_card_to_hand(rarities=("SSR",))
            elif cname == "moveRandomToTopOfDeck":
                n_move = int(args[0]) if args else 1
                tgt = act.get("target")
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(tgt, owner_uid=owner_uid)
                candidates_top: List[Tuple[List[CardInstance], CardInstance]] = []
                for zlist in (self.draw_pile, self.discard_pile, self.exhaust_pile, self.hand):
                    for inst in zlist:
                        if inst.uid in matching_uids:
                            candidates_top.append((zlist, inst))
                for _ in range(max(0, n_move)):
                    if not candidates_top:
                        break
                    pick_idx = self.rng.randrange(len(candidates_top))
                    zlist, moved_inst = candidates_top.pop(pick_idx)
                    if zlist is self.draw_pile:
                        old_idx = self.draw_pile.index(moved_inst)
                        if old_idx < self.pinned_top_deck_count:
                            self.pinned_top_deck_count = max(0, self.pinned_top_deck_count - 1)
                    zlist.remove(moved_inst)
                    self.draw_pile.insert(0, moved_inst)
                    self.pinned_top_deck_count = min(len(self.draw_pile), self.pinned_top_deck_count + 1)
                    self.moved_card = moved_inst
            elif cname == "moveSelectedToTopOfDeck":
                n_move = int(args[0]) if args else 1
                tgt = act.get("target")
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(tgt, owner_uid=owner_uid)
                candidates_sel: List[Tuple[List[CardInstance], CardInstance]] = []
                for zlist in (self.draw_pile, self.discard_pile):
                    for inst in zlist:
                        if inst.uid in matching_uids:
                            candidates_sel.append((zlist, inst))
                rarity_rank_sel = {"L": 6, "SSR": 5, "SR": 4, "R": 3, "N": 2, "T": 0}
                candidates_sel.sort(
                    key=lambda item: (
                        0 if item[1].cfg.card_type == "trouble" else 1,
                        1 if item[1].cfg.is_signature else 0,
                        rarity_rank_sel.get(item[1].cfg.rarity, 1),
                        1 if ("cardUsesRemaining+=" in item[1].cfg.dsl_actions) else 0,
                        1 if item[1].cfg.upgraded else 0,
                        item[1].cfg.card_id,
                    ),
                    reverse=True,
                )
                for ins_idx in range(max(0, n_move)):
                    if not candidates_sel:
                        break
                    zlist, moved_inst = candidates_sel.pop(0)
                    if zlist is self.draw_pile:
                        old_idx = self.draw_pile.index(moved_inst)
                        if old_idx < self.pinned_top_deck_count:
                            self.pinned_top_deck_count = max(0, self.pinned_top_deck_count - 1)
                    zlist.remove(moved_inst)
                    target_pos = min(ins_idx, len(self.draw_pile))
                    self.draw_pile.insert(target_pos, moved_inst)
                    self.pinned_top_deck_count = min(len(self.draw_pile), self.pinned_top_deck_count + 1)
                    self.moved_card = moved_inst
            elif cname == "moveRandomToHand":
                n_move = int(args[0]) if args else 1
                tgt = act.get("target")
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(tgt, owner_uid=owner_uid)
                candidates: List[Tuple[List[CardInstance], CardInstance]] = []
                for zlist in (self.draw_pile, self.discard_pile, self.exhaust_pile, self.hand):
                    for inst in zlist:
                        if inst.uid in matching_uids:
                            candidates.append((zlist, inst))
                for _ in range(max(0, n_move)):
                    if not candidates or len(self.hand) >= self.MAX_HAND_SIZE:
                        break
                    pick_idx = self.rng.randrange(len(candidates))
                    zlist, moved_inst = candidates.pop(pick_idx)
                    self._remove_from_zone(zlist, moved_inst)
                    self.hand.append(moved_inst)
                    self.moved_card = moved_inst
                    self._fire_phase("cardMovedToHand", is_direct=True)
            elif cname == "moveSelectedToHand":
                n_move = int(args[0]) if args else 1
                tgt = act.get("target")
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(tgt, owner_uid=owner_uid)
                candidates = []
                for zlist in (self.draw_pile, self.discard_pile):
                    for inst in zlist:
                        if inst.uid in matching_uids:
                            candidates.append((zlist, inst))
                rarity_rank = {"SSR": 5, "SR": 4, "L": 3, "R": 2, "N": 1, "T": 0}
                has_fin_in_hand = any(self.is_late_scaling_finisher(c.cfg) for c in self.hand)
                has_zfin_in_hand = any(self.is_resource_zeroing_finisher(c.cfg) for c in self.hand)
                has_162_in_hand = any(self.is_double_effect_enabler(c.cfg) for c in self.hand)
                fin_unexhausted = self.has_unexhausted_card_family(813)
                eff_rem_tutor = self.effective_turns_remaining()
                in_fin_window = (eff_rem_tutor <= 2) or (self.double_card_effect_cards > 0)

                def _tutor_key(item: Tuple[List[CardInstance], CardInstance]) -> Tuple[Any, ...]:
                    c = item[1].cfg
                    if c.card_type == "trouble":
                        return (-1, 0, 0, 0, 0, 0)
                    tier = 2
                    if self.is_resource_zeroing_finisher(c):
                        # Only tutor resource-zeroing finisher (#618/#619, #152/#153) on final turn when not in hand
                        if eff_rem_tutor <= 1 and not has_zfin_in_hand:
                            tier = 6
                        else:
                            tier = 0
                    elif in_fin_window:
                        if self.is_late_scaling_finisher(c) and not has_fin_in_hand:
                            tier = 6
                        elif (
                            self.is_double_effect_enabler(c)
                            and self.double_card_effect_cards == 0
                            and not has_162_in_hand
                            and fin_unexhausted
                        ):
                            tier = 5
                        elif self.is_timed_score_buff_card(c):
                            tier = 4
                        elif c.base_id == 811:
                            tier = 3
                    else:
                        if self.is_late_scaling_finisher(c):
                            tier = 0
                        elif c.base_id == 811:
                            tier = 5
                        elif "cardUsesRemaining+=" in (c.dsl_actions or ""):
                            tier = 4
                        elif self.is_timed_score_buff_card(c):
                            tier = 3
                    return (
                        1,
                        tier,
                        1 if c.is_signature else 0,
                        rarity_rank.get(c.rarity, 1),
                        1 if ("score+=" in c.dsl_actions or "cardUsesRemaining+=" in c.dsl_actions) else 0,
                        1 if c.upgraded else 0,
                        c.card_id,
                    )

                for _ in range(max(0, n_move)):
                    if not candidates or len(self.hand) >= self.MAX_HAND_SIZE:
                        break
                    candidates.sort(key=_tutor_key, reverse=True)
                    zlist, moved_inst = candidates.pop(0)
                    self._remove_from_zone(zlist, moved_inst)
                    self.hand.append(moved_inst)
                    self.moved_card = moved_inst
                    if moved_inst.cfg.base_id == 813:
                        has_fin_in_hand = True
                    elif moved_inst.cfg.base_id == 162:
                        has_162_in_hand = True
                    self._fire_phase("cardMovedToHand", is_direct=True)
            elif cname == "removeRandom":
                n_rem = int(args[0]) if args else 1
                tgt = act.get("target")
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(tgt, owner_uid=owner_uid)
                candidates = []
                for zlist in (self.hand, self.draw_pile, self.discard_pile):
                    for inst in zlist:
                        if inst.uid in matching_uids:
                            candidates.append((zlist, inst))
                for _ in range(max(0, n_rem)):
                    if not candidates:
                        break
                    pick_idx = self.rng.randrange(len(candidates))
                    zlist, rem_inst = candidates.pop(pick_idx)
                    self._remove_from_zone(zlist, rem_inst)
                    self.exhaust_pile.append(rem_inst)
            elif cname == "removeDebuffs":
                n_clr = int(args[0]) if args else 1
                active_debuffs = [dk for dk in DEBUFF_FIELDS_ORDER if int(self.buffs.get(dk, 0) or 0) > 0]
                for dk in active_debuffs[: max(0, n_clr)]:
                    self.buffs[dk] = 0
            elif cname == "upgradeRandomCardInHand":
                n_up = int(args[0]) if args else 1
                self._upgrade_hand_cards(random_limit=max(0, n_up))
            elif cname == "upgradeHand":
                self._upgrade_hand_cards(random_limit=None)
            elif cname in ("useRandomCardFree", "useRandomFree"):
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(act.get("target"), owner_uid=owner_uid)
                if matching_uids:
                    chosen_uid = self.rng.choice(sorted(matching_uids))
                    for zlist in (self.draw_pile, self.hand, self.discard_pile, self.exhaust_pile):
                        idx = next((i for i, c in enumerate(zlist) if c.uid == chosen_uid), None)
                        if idx is not None:
                            chosen = zlist[idx]
                            self._remove_from_zone(zlist, chosen)
                            self._free_card_uses += 1
                            try:
                                self._use_card(chosen, using_free=True)
                            finally:
                                self._free_card_uses -= 1
                            break
            elif cname in ("useSelectedFree", "useSelectedCardFree"):
                n_sel = int(args[0]) if args else 1
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(act.get("target"), owner_uid=owner_uid)
                for _ in range(max(0, n_sel)):
                    cands_u: List[Tuple[List[CardInstance], CardInstance]] = []
                    for zlist in (self.hand, self.held_pile, self.draw_pile, self.discard_pile, self.exhaust_pile):
                        for c in zlist:
                            if c.uid in matching_uids and c is not self.in_play_card:
                                cands_u.append((zlist, c))
                    if not cands_u:
                        break
                    cands_u.sort(
                        key=lambda item: self._rank_card_for_use_selected(item[1], is_free=True),
                        reverse=True,
                    )
                    zlist, chosen = cands_u[0]
                    matching_uids.discard(chosen.uid)
                    self._remove_from_zone(zlist, chosen)
                    self._free_card_uses += 1
                    try:
                        self._use_card(chosen, using_free=True)
                    finally:
                        self._free_card_uses -= 1
            elif cname in ("useAllFree", "useAllCardsFree"):
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(act.get("target"), owner_uid=owner_uid)
                to_play: List[Tuple[List[CardInstance], CardInstance]] = []
                for zlist in (self.held_pile, self.hand, self.draw_pile, self.discard_pile, self.exhaust_pile):
                    for c in list(zlist):
                        if c.uid in matching_uids and c is not self.in_play_card:
                            to_play.append((zlist, c))
                for zlist, chosen in to_play:
                    if chosen in zlist:
                        self._remove_from_zone(zlist, chosen)
                    self._free_card_uses += 1
                    try:
                        self._use_card(chosen, using_free=True)
                    finally:
                        self._free_card_uses -= 1
            elif cname in ("useSelected", "useSelectedCard"):
                n_sel = int(args[0]) if args else 1
                owner_uid = owner.uid if owner else (trig.owner_uid if trig else None)
                matching_uids = self._eval_target_ast(act.get("target"), owner_uid=owner_uid)
                for _ in range(max(0, n_sel)):
                    cands_us: List[Tuple[List[CardInstance], CardInstance]] = []
                    for zlist in (self.hand, self.held_pile, self.draw_pile, self.discard_pile):
                        for c in zlist:
                            if (
                                c.uid in matching_uids
                                and c is not self.in_play_card
                                and self.can_play_card_ignoring_uses(c)
                            ):
                                cands_us.append((zlist, c))
                    if not cands_us:
                        break
                    cands_us.sort(
                        key=lambda item: self._rank_card_for_use_selected(item[1], is_free=False),
                        reverse=True,
                    )
                    zlist, chosen = cands_us[0]
                    matching_uids.discard(chosen.uid)
                    self._remove_from_zone(zlist, chosen)
                    self._use_card(chosen, using_free=False, consume_card_use=False)
            return

        elif atype == "identifier":
            name = act.get("name")
            if name in DEBUFF_SPECIAL_ACTIONS and self.buffs.get("nullifyDebuff", 0) > 0:
                self.buffs["nullifyDebuff"] -= 1
                return
            if name == "drawCard":
                self.draw_cards(1)
            elif name == "setMetamorphosis":
                self.metamorphosis = "metamorphosisPreparation"
            elif name == "exchangeHand":
                n_old = len(self.hand)
                while self.hand:
                    self.discard_pile.append(self.hand.pop(0))
                self.draw_cards(n_old)
            elif name == "upgradeHand":
                self._upgrade_hand_cards(random_limit=None)
            elif name == "upgradeRandomCardInHand":
                self._upgrade_hand_cards(random_limit=1)
            elif name == "addRandomUpgradedCardToHand":
                self._add_random_upgraded_card_to_hand(rarities=("R", "SR", "SSR"))
            elif name == "addRandomUpgradedSSRCardToHand":
                self._add_random_upgraded_card_to_hand(rarities=("SSR",))
            elif name in ("holdThisCard", "holdThis"):
                if owner is not None and owner.uid > 0:
                    self._hold_instance(owner)
            elif name == "moveHeldCardsToHand":
                self._move_held_cards_to_hand()

    def _add_random_upgraded_card_to_hand(self, *, rarities: Tuple[str, ...]) -> None:
        if len(self.hand) >= self.MAX_HAND_SIZE:
            return
        pool_ids: List[int] = []
        try:
            placeholders = ",".join("?" for _ in rarities)
            rows = self.db.connection.execute(
                f"SELECT id FROM cards WHERE upgraded=1 AND source_type='produce' AND plan IN (?, 'free') AND rarity IN ({placeholders}) ORDER BY id",
                (self.config.plan.lower(), *rarities),
            ).fetchall()
            pool_ids = [int(r["id"]) for r in rows]
        except Exception:
            pool_ids = []
        if not pool_ids:
            return
        cid = self.rng.choice(pool_ids)
        cfg = self._get_card_config_cached(cid)
        new_inst = self._new_instance(cfg)
        self._register_passive_effects_for_card(new_inst)
        self.hand.append(new_inst)

    def _upgrade_hand_cards(self, *, random_limit: Optional[int]) -> None:
        elig = [inst for inst in self.hand if not inst.cfg.upgraded and inst.cfg.upgraded_id]
        if random_limit is not None:
            self.rng.shuffle(elig)
            elig = elig[: max(0, random_limit)]
        for inst in elig:
            inst.cfg = self._get_card_config_cached(
                inst.cfg.upgraded_id,
                force_initial_hand_override=inst.cfg.force_initial_hand,
                exiles_trouble_on_play=inst.cfg.exiles_trouble_on_play,
                free_extra_use_first_play=inst.cfg.free_extra_use_first_play,
                memory_extra_use_limit=inst.cfg.memory_extra_use_limit,
                memory_draw_on_play=inst.cfg.memory_draw_on_play,
                customizations=inst.cfg.customizations,
                custom_modifiers=inst.cfg.custom_modifiers,
            )
            if inst.cfg._is_motivation_gainer or inst.cfg._has_motivation_cost:
                self._has_any_motivation_card = True

    def _eval_target_ast(
        self,
        node: Optional[Any],
        *,
        snap: Optional[ConditionSnapshot] = None,
        owner_uid: Optional[int] = None,
    ) -> set[int]:
        if isinstance(node, str):
            node = {"type": "identifier", "name": node}
        if not isinstance(node, dict):
            return set()
        active = self._active_instances()
        all_uids = snap.zone_uids["all"] if snap is not None else set(active.keys())
        ntype = node.get("type")

        if ntype == "binary":
            op = node.get("op")
            left = self._eval_target_ast(node.get("left"), snap=snap, owner_uid=owner_uid)
            right = self._eval_target_ast(node.get("right"), snap=snap, owner_uid=owner_uid)
            if op == "&":
                return left & right
            if op == "|":
                return left | right
            return set()

        if ntype == "unary" and node.get("op") == "!":
            operand = self._eval_target_ast(node.get("operand"), snap=snap, owner_uid=owner_uid)
            return all_uids - operand

        if ntype == "call":
            cname = node.get("name")
            args = node.get("args") or []
            if cname == "baseId" and args:
                a0 = args[0]
                want = int(a0.get("value") if a0.get("type") == "number" else a0.get("name", 0))
                return {uid for uid in all_uids if uid in active and active[uid].cfg.base_id == want}
            if cname == "id" and args:
                a0 = args[0]
                want = int(a0.get("value") if a0.get("type") == "number" else a0.get("name", 0))
                return {uid for uid in all_uids if uid in active and active[uid].cfg.card_id == want}
            if cname == "effect" and args:
                a0 = args[0]
                eff_nm = str((a0.get("name") or a0.get("value") or "") if isinstance(a0, dict) else a0)
                return {uid for uid in all_uids if uid in active and eff_nm in active[uid].cfg._effect_names}
            if cname == "selectUpto" and args:
                pool = self._eval_target_ast(node.get("target"), snap=snap, owner_uid=owner_uid)
                k = max(0, int(self._eval_expr(args[0], snap=snap)))
                if k <= 0 or not pool:
                    return set()
                pool_insts = [active[uid] for uid in pool if uid in active]
                # Prefer non-trouble, non-`stamina-=` (so #935 g.staminaCost-=5 costs 0 extra HP), high-ceiling scorers
                def _sel_key(inst: CardInstance) -> Tuple[Any, ...]:
                    c = inst.cfg
                    is_non_stamina = 1 if (c._static_cost is None or c._static_cost[0] != "stamina") else 0
                    hr = self._rank_card_for_hold(inst)
                    return (
                        1 if hr[0] >= 0 else 0,
                        is_non_stamina,
                        hr,
                    )
                pool_insts.sort(key=_sel_key, reverse=True)
                chosen_insts = [
                    inst
                    for inst in pool_insts
                    if inst.cfg._has_score_action and self._rank_card_for_hold(inst)[0] >= 0
                ][:k]
                return {inst.uid for inst in chosen_insts}
            return set()

        if ntype in ("identifier", "number"):
            if ntype == "identifier":
                target = str(node.get("name"))
            else:
                raw_v = node.get("value")
                target = str(int(raw_v)) if isinstance(raw_v, (int, float)) and float(raw_v).is_integer() else str(raw_v)
            if target == "this":
                return {owner_uid} if owner_uid is not None and owner_uid in all_uids else set()
            if target in ("hand", "deck", "discarded", "held", "removed"):
                if snap is not None:
                    return set(snap.zone_uids.get(target, set()))
                zone_map = {
                    "hand": self.hand,
                    "deck": self.draw_pile,
                    "discarded": self.discard_pile,
                    "removed": self.exhaust_pile,
                    "held": self.held_pile,
                }
                return {c.uid for c in zone_map[target]}
            if target == "all":
                return set(all_uids)
            if target in ("active", "mental", "trouble"):
                return {uid for uid in all_uids if uid in active and active[uid].cfg.card_type == target}
            if target == "basic":
                return {uid for uid in all_uids if uid in active and "基本" in active[uid].cfg.name}
            if target == "pIdol":
                return {
                    uid
                    for uid in all_uids
                    if uid in active
                    and (
                        active[uid].cfg.source_type == "pIdol"
                        or (active[uid].cfg.is_signature and active[uid].cfg.rarity != "L")
                    )
                }
            if target in ("T", "N", "R", "SR", "SSR", "L"):
                return {uid for uid in all_uids if uid in active and active[uid].cfg.rarity == target}
            if target in (
                "strength",
                "preservation",
                "fullPowerCharge",
                "enthusiasm",
                "goodImpressionTurns",
                "motivation",
                "goodConditionTurns",
                "concentration",
            ):
                return {uid for uid in all_uids if uid in active and target in active[uid].cfg._effect_names}
            if target.isdigit():
                want = int(target)
                return {uid for uid in all_uids if uid in active and active[uid].cfg.base_id == want}

        return set()

    def _eval_expr(
        self,
        expr: Any,
        *,
        snap: Optional[ConditionSnapshot] = None,
        trig: Optional[ActiveTrigger] = None,
    ) -> float:
        if isinstance(expr, (int, float)):
            return float(expr)
        if not isinstance(expr, dict):
            return 0.0
        etype = expr.get("type")
        if etype == "number":
            return float(expr.get("value", 0))
        if etype == "identifier":
            name = str(expr.get("name") or "")
            if snap is not None:
                if name in snap.buffs:
                    return float(snap.buffs.get(name, 0) or 0)
                if name == "genki":
                    return float(snap.genki)
                if name == "consumedGenki":
                    return float(snap.consumed_genki)
                if name == "consumedStamina":
                    return float(snap.consumed_stamina)
                if name == "consumedGoodImpressionTurns":
                    return float(snap.consumed_good_impression_turns)
                if name == "goodConditionTurnsDelta":
                    return float(snap.good_condition_turns_delta)
                if name == "concentrationDelta":
                    return float(snap.concentration_delta)
                if name == "goodImpressionTurnsDelta":
                    return float(snap.good_impression_turns_delta)
                if name == "motivationDelta":
                    return float(snap.motivation_delta)
                if name == "genkiDelta":
                    return float(snap.genki_delta)
                if name == "staminaDelta":
                    return float(snap.stamina_delta)
                if name == "stamina":
                    return float(snap.stamina)
                if name == "score":
                    return float(snap.score)
                if name == "turnsElapsed":
                    return float(snap.turns_elapsed)
                if name == "turnsRemaining":
                    return float(snap.turns_remaining)
                if name == "turnCardsUsed":
                    return float(snap.turn_cards_used)
                if name == "cardsUsed":
                    return float(snap.cards_used)
                if name == "activeCardsUsed":
                    return float(snap.active_cards_used)
                if name == "usedCardId":
                    return float(snap.used_card_id)
                if name == "usedCardBaseId":
                    return float(snap.used_card_base_id)
                if name == "movedCardId":
                    return float(snap.moved_card_id)
                if name == "movedCardBaseId":
                    return float(snap.moved_card_base_id)
                if name == "isDirectEffect":
                    return 1.0 if snap.is_direct_effect else 0.0
                if name == "effectCounter":
                    return float(snap.card_effect_counters.get(self._trig_counter_key(trig), 0) if trig is not None else 0)
                if name == "isPreservation":
                    return 1.0 if snap.stance in ("preservation", "preservation2", "leisure") else 0.0
                if name == "isStrength":
                    return 1.0 if snap.stance in ("strength", "strength2") else 0.0
                if name == "isFullPower":
                    return 1.0 if snap.stance == "fullPower" else 0.0
                if name == "enthusiasm":
                    return float(snap.enthusiasm)
                if name == "cumulativeFullPowerCharge":
                    return float(snap.cumulative_full_power_charge)
                if name == "strengthTimes":
                    return float(snap.strength_times)
                if name == "preservationTimes":
                    return float(snap.preservation_times)
                if name == "fullPowerTimes":
                    return float(snap.full_power_times)
                if name == "stanceChangedTimes":
                    return float(snap.strength_times + snap.preservation_times + snap.full_power_times)
                if name == "stanceChangedByDirectEffectTimes":
                    return float(snap.stance_changed_by_direct_effect_times)
            else:
                if name in self.buffs:
                    return float(self.buffs.get(name, 0) or 0)
                if name == "genki":
                    return float(self.genki)
                if name == "consumedGenki":
                    return float(self.consumed_genki)
                if name == "consumedStamina":
                    return float(self.consumed_stamina)
                if name == "consumedGoodImpressionTurns":
                    return float(self.consumed_good_impression_turns)
                if name == "goodConditionTurnsDelta":
                    return float(self.good_condition_turns_delta)
                if name == "concentrationDelta":
                    return float(self.concentration_delta)
                if name == "goodImpressionTurnsDelta":
                    return float(self.good_impression_turns_delta)
                if name == "motivationDelta":
                    return float(self.motivation_delta)
                if name == "genkiDelta":
                    return float(self.genki_delta)
                if name == "staminaDelta":
                    return float(self.stamina_delta)
                if name == "stamina":
                    return float(self.stamina)
                if name == "score":
                    return float(self.score)
                if name == "turnsElapsed":
                    return float(self.turns_elapsed)
                if name == "turnsRemaining":
                    return float(self.turns_remaining)
                if name == "turnCardsUsed":
                    return float(self.turn_cards_used)
                if name == "cardsUsed":
                    return float(self.cards_used)
                if name == "activeCardsUsed":
                    return float(self.active_cards_used)
                if name == "usedCardId":
                    return float(self.used_card.cfg.card_id if self.used_card is not None else 0)
                if name == "usedCardBaseId":
                    return float(self.used_card.cfg.base_id if self.used_card is not None else 0)
                if name == "movedCardId":
                    return float(self.moved_card.cfg.card_id if self.moved_card is not None else 0)
                if name == "movedCardBaseId":
                    return float(self.moved_card.cfg.base_id if self.moved_card is not None else 0)
                if name == "isDirectEffect":
                    return 1.0 if self._current_change_is_direct else 0.0
                if name == "effectCounter":
                    return float(self.card_effect_counters.get(self._trig_counter_key(trig), 0) if trig is not None else 0)
                if name == "isPreservation":
                    return 1.0 if self.stance in ("preservation", "preservation2", "leisure") else 0.0
                if name == "isStrength":
                    return 1.0 if self.stance in ("strength", "strength2") else 0.0
                if name == "isFullPower":
                    return 1.0 if self.stance == "fullPower" else 0.0
                if name == "enthusiasm":
                    return float(self.enthusiasm)
                if name == "cumulativeFullPowerCharge":
                    return float(self.cumulative_full_power_charge)
                if name == "strengthTimes":
                    return float(self.strength_times)
                if name == "preservationTimes":
                    return float(self.preservation_times)
                if name == "fullPowerTimes":
                    return float(self.full_power_times)
                if name == "stanceChangedTimes":
                    return float(self.strength_times + self.preservation_times + self.full_power_times)
                if name == "stanceChangedByDirectEffectTimes":
                    return float(self.stance_changed_by_direct_effect_times)

            if name == "maxStamina":
                return float(self.max_stamina)
            if name == "isVocalTurn":
                return 1.0 if self.current_turn_spec().attribute.lower().startswith("vo") else 0.0
            if name == "isDanceTurn":
                return 1.0 if self.current_turn_spec().attribute.lower().startswith("da") else 0.0
            if name == "isVisualTurn":
                return 1.0 if self.current_turn_spec().attribute.lower().startswith("vi") else 0.0
            return 0.0

        if etype == "call":
            cname = expr.get("name")
            if cname == "countCards":
                owner_uid = trig.owner_uid if trig is not None else None
                return float(len(self._eval_target_ast(expr.get("target"), snap=snap, owner_uid=owner_uid)))
            if cname == "effectCounter":
                counters = snap.card_turn_counters if snap is not None else self.card_turn_counters
                return float(counters.get(self._trig_counter_key(trig), 0) if trig is not None else 0)
            if cname == "floor":
                args = expr.get("args") or []
                return float(math.floor(self._eval_expr(args[0], snap=snap, trig=trig))) if args else 0.0
            if cname == "cardHasEffect":
                args = expr.get("args") or []
                if not args:
                    return 0.0
                arg0 = args[0]
                eff_name = str(arg0.get("name") or arg0.get("value") or "") if isinstance(arg0, dict) else str(arg0)
                eff_set = (
                    snap.used_card_effect_names
                    if snap is not None
                    else (self.used_card.cfg._effect_names if self.used_card is not None else frozenset())
                )
                return 1.0 if eff_name in eff_set else 0.0
            return 0.0

        if etype == "unary":
            op = expr.get("op")
            ov = self._eval_expr(expr.get("operand"), snap=snap, trig=trig)
            if op == "!":
                return 0.0 if bool(ov) else 1.0
            if op == "-":
                return -ov
            return 0.0

        if etype == "binary":
            op = expr.get("op")
            lv = self._eval_expr(expr.get("left"), snap=snap, trig=trig)
            rv = self._eval_expr(expr.get("right"), snap=snap, trig=trig)
            if op == "*":
                return lv * rv
            if op == "/":
                return lv / rv if rv != 0 else 0.0
            if op == "+":
                return lv + rv
            if op == "-":
                return lv - rv
            if op == "%":
                return lv % rv if rv != 0 else 0.0
            if op == "&":
                return 1.0 if (bool(lv) and bool(rv)) else 0.0
            if op == "|":
                return 1.0 if (bool(lv) or bool(rv)) else 0.0
        return 0.0

    def _resolve_str_operand(self, node: Dict[str, Any], snap: ConditionSnapshot) -> Optional[str]:
        if node.get("type") != "identifier":
            return None
        name = str(node.get("name") or "")
        if name == "cardRarity":
            return snap.card_rarity
        if name == "cardType":
            return snap.card_type
        if name == "lastUsedCardType":
            return snap.last_used_card_type
        if name == "parentPhase":
            return snap.parent_phase
        if name == "cardSourceType":
            return snap.card_source_type
        if name == "stance":
            return snap.stance
        if name == "prevStance":
            return snap.prev_stance
        if (
            name in ("T", "N", "R", "SR", "SSR", "L", "active", "mental", "trouble", "drink")
            or name in KNOWN_PHASE_NAMES
            or name in KNOWN_SOURCE_TYPES
            or name in KNOWN_STANCE_NAMES
        ):
            return name
        return None

    def _eval_condition(
        self,
        node: Dict[str, Any],
        *,
        snap: Optional[ConditionSnapshot] = None,
        trig: Optional[ActiveTrigger] = None,
    ) -> bool:
        cond_snap = snap or self._snapshot_condition_state()
        if "conditions" in node and isinstance(node["conditions"], list):
            return all(self._eval_condition(c, snap=cond_snap, trig=trig) for c in node["conditions"])
        ntype = node.get("type")
        if ntype == "unary" and node.get("op") == "!":
            return not self._eval_condition(node["operand"], snap=cond_snap, trig=trig)
        if ntype == "binary":
            op = node.get("op")
            if op == "&":
                return self._eval_condition(node["left"], snap=cond_snap, trig=trig) and self._eval_condition(
                    node["right"], snap=cond_snap, trig=trig
                )
            if op == "|":
                return self._eval_condition(node["left"], snap=cond_snap, trig=trig) or self._eval_condition(
                    node["right"], snap=cond_snap, trig=trig
                )
        if ntype == "comparison":
            op = node.get("op")
            l_node = node.get("left") or {}
            r_node = node.get("right") or {}
            l_str = self._resolve_str_operand(l_node, cond_snap)
            r_str = self._resolve_str_operand(r_node, cond_snap)
            if l_str is not None and r_str is not None:
                return (l_str != r_str) if op == "!=" else (l_str == r_str)
            lv = self._eval_expr(l_node, snap=cond_snap, trig=trig)
            rv = self._eval_expr(r_node, snap=cond_snap, trig=trig)
            if op == ">=":
                return lv >= rv
            if op == "<=":
                return lv <= rv
            if op == ">":
                return lv > rv
            if op == "<":
                return lv < rv
            if op == "==":
                return abs(lv - rv) < 1e-6
            if op == "!=":
                return abs(lv - rv) >= 1e-6
            return False
        if ntype == "identifier":
            name = str(node.get("name") or "")
            if name == "isDirectEffect":
                return cond_snap.is_direct_effect
            return bool(self._eval_expr(node, snap=cond_snap, trig=trig))
        return bool(self._eval_expr(node, snap=cond_snap, trig=trig))

    def step(self, kind: str, idx: int) -> None:
        if kind == "card":
            self.play_card(idx)
        elif kind == "drink":
            self.use_drink(idx)
        elif kind == "end_turn":
            self.end_turn()
        else:
            raise ValueError(f"Unknown action kind: {kind!r}")

    def build_result(self) -> BattleResult:
        return BattleResult(
            seed=self.seed,
            final_score=self.score,
            turns_played=self.turn,
            final_stamina=self.stamina,
            max_stamina=self.max_stamina,
            final_genki=self.genki,
            final_good_impression=int(self.buffs.get("goodImpressionTurns", 0) or 0),
            final_motivation=int(self.buffs.get("motivation", 0) or 0),
            final_gi_effect_buff=self.total_gi_effect_buff(),
            exhaust_count=len(self.exhaust_pile),
            reshuffle_count=self.reshuffle_count,
            cards_played=list(self.cards_played_log),
            drinks_used=list(self.drinks_used_log),
            exhausted_names=[c.cfg.name for c in self.exhaust_pile],
            turn_logs=list(self.turn_logs),
            zone_counts={
                "hand": len(self.hand),
                "draw": len(self.draw_pile),
                "discard": len(self.discard_pile),
                "exhaust": len(self.exhaust_pile),
                "held": len(self.held_pile),
            },
            p_item_activations={it.name: self.p_item_trigger_counts[it.item_id] for it in self.config.p_items},
            memory_triggers=list(self.memory_triggers_log),
            turn_schedule=[f"T{i+1}:{s.attribute} {s.multiplier*100:.0f}%" for i, s in enumerate(self.turn_schedule)],
            final_consumed_genki=self.consumed_genki,
        )

    def clone(self, *, seed: Optional[int] = None, keep_logs: bool = True) -> "HeadlessBattleSimulator":
        """Create a fast independent copy of the simulator state for MCTS rollouts."""
        cls = type(self)
        cloned = cls.__new__(cls)
        cloned.config = self.config
        cloned._owns_db = False
        cloned.db = self.db
        cloned._record_logs = keep_logs
        cloned._card_cfg_cache = self._card_cfg_cache
        cloned.turn_schedule = list(self.turn_schedule)

        if seed is not None:
            cloned.seed = seed
            cloned.rng = random.Random(seed)
        else:
            cloned.seed = self.seed
            cloned.rng = random.Random()
            cloned.rng.setstate(self.rng.getstate())

        cloned.turn = self.turn
        cloned.turns_elapsed = self.turns_elapsed
        cloned.turns_remaining = self.turns_remaining
        cloned.card_uses_remaining = self.card_uses_remaining
        cloned.stamina = self.stamina
        cloned.max_stamina = self.max_stamina
        cloned.genki = self.genki
        cloned.consumed_genki = self.consumed_genki
        cloned.consumed_stamina = self.consumed_stamina
        cloned.consumed_good_impression_turns = self.consumed_good_impression_turns
        cloned.extra_turns_granted = self.extra_turns_granted
        cloned.score = self.score
        cloned.buffs = dict(self.buffs)
        cloned._is_anomaly_plan = self._is_anomaly_plan
        cloned.cumulative_full_power_charge = self.cumulative_full_power_charge
        cloned.stance = self.stance
        cloned.prev_stance = self.prev_stance
        cloned._just_released_full_power = self._just_released_full_power
        cloned.strength_times = self.strength_times
        cloned.preservation_times = self.preservation_times
        cloned.full_power_times = self.full_power_times
        cloned.stance_changed_by_direct_effect_times = self.stance_changed_by_direct_effect_times
        cloned.enthusiasm = self.enthusiasm
        cloned.enthusiasm_multiplier = self.enthusiasm_multiplier
        cloned.enthusiasm_extension_turns = self.enthusiasm_extension_turns
        cloned._enthusiasm_active_turn = self._enthusiasm_active_turn
        cloned.timed_buff_cost_increase = list(self.timed_buff_cost_increase)
        cloned.perm_enthusiasm_bonus = self.perm_enthusiasm_bonus
        cloned.timed_enthusiasm_bonus = list(self.timed_enthusiasm_bonus)
        cloned.perm_enthusiasm_buff = self.perm_enthusiasm_buff
        cloned.timed_enthusiasm_buff = list(self.timed_enthusiasm_buff)
        cloned.perm_fp_charge_buff = self.perm_fp_charge_buff
        cloned.timed_fp_charge_buff = list(self.timed_fp_charge_buff)
        cloned.timed_fp_charge_addition_buffs = list(self.timed_fp_charge_addition_buffs)
        cloned.perm_fp_effect_buff = self.perm_fp_effect_buff
        cloned.timed_fp_effect_buff = list(self.timed_fp_effect_buff)
        cloned.perm_strength_effect_buff = self.perm_strength_effect_buff
        cloned.timed_strength_effect_buff = list(self.timed_strength_effect_buff)
        cloned._this_card_held = self._this_card_held
        cloned.perm_gi_effect_buff = self.perm_gi_effect_buff
        cloned.perm_score_buff = self.perm_score_buff
        cloned.concentration_multiplier = self.concentration_multiplier
        cloned.good_condition_multiplier = self.good_condition_multiplier
        cloned.motivation_multiplier = self.motivation_multiplier
        cloned.perm_conc_effect_buff = self.perm_conc_effect_buff
        cloned.perm_gc_gain_buff = self.perm_gc_gain_buff
        cloned.perm_conc_gain_buff = self.perm_conc_gain_buff
        cloned.timed_gi_effect_buffs = list(self.timed_gi_effect_buffs)
        cloned.timed_gi_gain_buffs = list(self.timed_gi_gain_buffs)
        cloned.timed_gi_addition_buffs = list(self.timed_gi_addition_buffs)
        cloned.timed_score_buffs = list(self.timed_score_buffs)
        cloned.timed_extra_gi_eot = list(self.timed_extra_gi_eot)
        cloned.timed_conc_effect_buffs = list(self.timed_conc_effect_buffs)
        cloned.timed_gc_gain_buffs = list(self.timed_gc_gain_buffs)
        cloned.timed_gc_addition_buffs = list(self.timed_gc_addition_buffs)
        cloned.timed_conc_gain_buffs = list(self.timed_conc_gain_buffs)
        cloned.timed_conc_addition_buffs = list(self.timed_conc_addition_buffs)
        cloned.timed_mot_addition_buffs = list(self.timed_mot_addition_buffs)
        cloned.timed_mot_gain_buffs = list(self.timed_mot_gain_buffs)
        cloned.timed_score_debuffs = list(self.timed_score_debuffs)
        cloned.metamorphosis = self.metamorphosis
        cloned.good_condition_turns_delta = self.good_condition_turns_delta
        cloned.concentration_delta = self.concentration_delta
        cloned.good_impression_turns_delta = self.good_impression_turns_delta
        cloned.motivation_delta = self.motivation_delta
        cloned.genki_delta = self.genki_delta
        cloned.stamina_delta = self.stamina_delta
        cloned.fresh_turn_stat_buffs = set(self.fresh_turn_stat_buffs)
        cloned.in_unfresh_phase = self.in_unfresh_phase

        cloned.double_card_effect_cards = self.double_card_effect_cards
        cloned._retrigger_claimed_this_card = self._retrigger_claimed_this_card
        cloned.turn_cards_used = self.turn_cards_used
        cloned.cards_used = self.cards_used
        cloned.active_cards_used = self.active_cards_used
        cloned.phase = self.phase
        cloned.parent_phase = self.parent_phase
        cloned._current_change_is_direct = self._current_change_is_direct
        cloned._active_reservation_is_card = self._active_reservation_is_card
        cloned._reactive_phase_depth = self._reactive_phase_depth
        cloned._in_fp_charge_increased = self._in_fp_charge_increased
        cloned._free_card_uses = self._free_card_uses
        cloned._buff_cost_consumed = self._buff_cost_consumed

        cloned.p_item_gi_counters = dict(self.p_item_gi_counters)
        cloned.p_item_mot_counters = dict(self.p_item_mot_counters)
        cloned.p_item_active_gi_counters = dict(self.p_item_active_gi_counters)
        cloned.p_item_sense_gc_counters = dict(self.p_item_sense_gc_counters)
        cloned.p_item_mental_conc_counters = dict(self.p_item_mental_conc_counters)
        cloned.p_item_effect_card_counters = dict(self.p_item_effect_card_counters)
        cloned.p_item_trigger_counts = dict(self.p_item_trigger_counts)
        cloned.p_item_milestones_fired = set(self.p_item_milestones_fired)
        cloned.memory_extra_used_uids = set(self.memory_extra_used_uids)
        cloned.memory_exile_used_uids = set(self.memory_exile_used_uids)
        cloned.memory_extra_used_base_ids = set(self.memory_extra_used_base_ids)
        cloned.memory_extra_use_counts = dict(self.memory_extra_use_counts)
        cloned.memory_exile_used_base_ids = set(self.memory_exile_used_base_ids)
        cloned.memory_triggers_log = list(self.memory_triggers_log) if keep_logs else []
        cloned.card_effect_counters = dict(self.card_effect_counters)
        cloned.card_turn_counters = dict(self.card_turn_counters)
        cloned._next_counter_key = self._next_counter_key

        cloned.next_uid = self.next_uid
        cloned_instances: Dict[int, CardInstance] = {
            uid: CardInstance(uid=c.uid, cfg=c.cfg, growth=dict(c.growth)) for uid, c in self._all_instances.items()
        }
        cloned._all_instances = cloned_instances
        cloned._has_any_motivation_card = self._has_any_motivation_card

        def _map_inst(c: Optional[CardInstance]) -> Optional[CardInstance]:
            if c is None:
                return None
            existing = cloned_instances.get(c.uid)
            if existing is None:
                existing = CardInstance(uid=c.uid, cfg=c.cfg, growth=dict(c.growth))
                cloned_instances[c.uid] = existing
            return existing

        cloned.hand = [cloned_instances[c.uid] for c in self.hand]
        cloned.draw_pile = [cloned_instances[c.uid] for c in self.draw_pile]
        cloned.pinned_top_deck_count = self.pinned_top_deck_count
        cloned.discard_pile = [cloned_instances[c.uid] for c in self.discard_pile]
        cloned.exhaust_pile = [cloned_instances[c.uid] for c in self.exhaust_pile]
        cloned.held_pile = [cloned_instances[c.uid] for c in self.held_pile]
        cloned._deferred_in_play_growth = [
            (cloned_instances.get(g_inst.uid, g_inst), g_lhs, g_op, g_val)
            for g_inst, g_lhs, g_op, g_val in self._deferred_in_play_growth
        ]
        cloned.in_play_card = _map_inst(self.in_play_card)
        cloned.used_card = _map_inst(self.used_card)
        cloned.last_used_card = _map_inst(self.last_used_card)
        cloned.moved_card = _map_inst(self.moved_card)
        cloned.available_drinks = list(self.available_drinks)

        cloned.triggers = [
            ActiveTrigger(
                owner_name=tr.owner_name,
                owner_uid=tr.owner_uid,
                phase=tr.phase,
                conditions=tr.conditions,
                actions=tr.actions,
                effects=tr.effects,
                targets=tr.targets,
                limit=tr.limit,
                ttl=tr.ttl,
                delay=tr.delay,
                triggers_count=tr.triggers_count,
                effect_counter=tr.effect_counter,
                turn_counter=tr.turn_counter,
                is_passive_card_effect=tr.is_passive_card_effect,
                is_from_exhaust_check=tr.is_from_exhaust_check,
                is_card_reservation=tr.is_card_reservation,
                grants_double_card_effect=tr.grants_double_card_effect,
                counter_key=tr.counter_key,
                p_item_id=tr.p_item_id,
                group=tr.group,
            )
            for tr in self.triggers
        ]
        cloned.reshuffle_count = self.reshuffle_count
        cloned.cards_played_log = list(self.cards_played_log) if keep_logs else []
        cloned.drinks_used_log = list(self.drinks_used_log) if keep_logs else []
        cloned.turn_logs = list(self.turn_logs) if keep_logs else []
        return cloned

    def determinize(self, rng: random.Random, *, keep_logs: bool = False) -> "HeadlessBattleSimulator":
        """Sample a determinized world compatible with the player's current information set."""
        cloned = self.clone(seed=rng.randrange(1 << 63), keep_logs=keep_logs)
        pin = max(0, min(cloned.pinned_top_deck_count, len(cloned.draw_pile)))
        if pin > 0:
            rest = cloned.draw_pile[pin:]
            cloned.rng.shuffle(rest)
            cloned.draw_pile = cloned.draw_pile[:pin] + rest
        else:
            cloned.rng.shuffle(cloned.draw_pile)
        return cloned

    def run_random_episode(self, max_steps: int = 300) -> BattleResult:
        steps = 0
        while self.turns_remaining > 0 and steps < max_steps:
            steps += 1
            acts = self.legal_actions()
            kind, idx, _label = self.rng.choice(acts)
            self.step(kind, idx)
        return self.build_result()


def describe_loaded_config(cfg: BattleConfig) -> str:
    """Format full loaded simulator parameters and deck table for human alignment."""
    lines: List[str] = []
    lines.append(f"=== 无头模拟器已加载配置 ({cfg.stage_name}) ===")
    lines.append(
        f"偶像: {cfg.idol_name} (#{cfg.p_idol_id}) | 流派: {cfg.plan} | "
        f"三维: Vo={cfg.idol_stats['vocal']} / Da={cfg.idol_stats['dance']} / Vi={cfg.idol_stats['visual']}"
    )
    lines.append(
        f"体力: {cfg.initial_stamina}/{cfg.max_stamina} | 初始元气: {cfg.initial_genki} | "
        f"初始好印象: {cfg.initial_good_impression} | 初始干劲: {cfg.initial_motivation} | 总回合: {cfg.total_turns}"
    )
    sched_str = ", ".join(f"T{i+1}:{s.attribute} {s.multiplier*100:.0f}%" for i, s in enumerate(cfg.turn_schedule))
    if cfg.randomize_turn_schedule:
        comp_str = " / ".join(
            f"{attr} {mult*100:.0f}%({cnt}T)"
            for (attr, mult), cnt in zip(cfg.turn_schedule_attr_multipliers, cfg.turn_schedule_counts)
        )
        lines.append(f"场地倍率规则: 随机分布 [{comp_str}; 末回固定最高倍率, 倒数第2/3回不出最高倍率] | 示例: {sched_str}")
    else:
        lines.append(f"逐回合场地倍率: {sched_str}")
    lines.append(f"装备 P道具 ({len(cfg.p_items)} 件):")
    for it in cfg.p_items:
        mode_tag = "战中" if it.mode == "stage" else "培育期"
        lines.append(f"  - [#{it.item_id:<3} {it.rarity}/{it.source_type}/{mode_tag}] {it.name}: {it.description}")
    lines.append(f"持有 P饮料 ({len(cfg.drinks)}):")
    for i, d in enumerate(cfg.drinks, 1):
        lines.append(f"  {i}. [#{d.drink_id}] {d.name} ({d.rarity}) | DSL={d.dsl_actions}")
    lines.append(f"卡库明细 ({len(cfg.deck)} 张):")
    for i, c in enumerate(cfg.deck, 1):
        tags: List[str] = []
        if c.force_initial_hand:
            tags.append("开局手牌")
        if c.limit_count == 1:
            tags.append("限1")
        if c.exiles_trouble_on_play:
            tags.append("メモリー:免费除外眠気(限1次)")
        if c.free_extra_use_first_play:
            lim = c.memory_extra_use_limit or 1
            draw_s = f"+抽{c.memory_draw_on_play}" if c.memory_draw_on_play > 0 else ""
            tags.append(f"メモリー:+1使用数{draw_s}(限{lim}次)")
        tag_txt = ", ".join(tags) if tags else "可重复"
        lines.append(
            f"  {i:2d}. [#{c.card_id:<3}] {c.name:<18} ({c.card_type}/{c.rarity}) | {c.dsl_cost or '0'} | {tag_txt} | DSL={c.dsl_actions}"
        )
    if cfg.extra_notes:
        lines.append("配置对齐说明:")
        for n in cfg.extra_notes:
            lines.append(f"  * {n}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run headless Gakumas battle simulator with random play")
    parser.add_argument("--stage", default="round2", choices=("round1", "round2"))
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    with GakumasDB("gakumas_library.db") as db:
        cfg = build_last_run_hif_preset(db=db, stage=args.stage)
        print(describe_loaded_config(cfg))
        for r_idx in range(args.runs):
            s_val = args.seed + r_idx
            sim = HeadlessBattleSimulator(cfg, db=db, seed=s_val)
            res = sim.run_random_episode()
            print(f"\n=== 随机打牌测试 #{r_idx + 1} (seed={res.seed}, 无策略权重纯随机) ===")
            print(
                f"最终得分: {res.final_score:,} | 回合数: {res.turns_played} | "
                f"剩余HP: {res.final_stamina}/{res.max_stamina} | 元气: {res.final_genki} | "
                f"好印象: {res.final_good_impression} (+{int(round(res.final_gi_effect_buff*100))}%) | "
                f"干劲: {res.final_motivation} | 除外区: {res.exhaust_count} 张 | 洗牌: {res.reshuffle_count} 次"
            )
            print(f"四区终局数量: {res.zone_counts}")
            print(f"P道具触发统计: {res.p_item_activations}")
            print(f"メモリー触发记录 ({len(res.memory_triggers)}): {res.memory_triggers}")
            print(f"喝掉饮料 ({len(res.drinks_used)}): {res.drinks_used}")
            print(f"出牌序列 ({len(res.cards_played)}): {res.cards_played}")
            print(f"除外区卡牌 ({len(res.exhausted_names)}): {res.exhausted_names}")
            print("逐回合战况:")
            for tl in res.turn_logs:
                print(f"  {tl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
