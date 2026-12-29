"""Component-extensible bytecode IR compiler (IR v1) for Rust-accelerated Gakumas simulation & PPO.

Compiles a live ``GakumasBattleEnv`` (and optional ``MaskablePPOConfig``) into a flat,
versioned, JSON-serializable intermediate representation (``IR_VERSION = 1``) consumed by
``gakumas_sim_rs`` (Rust simulator + Maskable PPO trainer).

Design principles:
- Cards, P-drinks, and declarative P-items all compile into the same unified ``BlockIR`` /
  ``ActionIR`` / ``ExprIR`` / ``TargetIR`` bytecode VM representation.
- Plan-specific heuristics from ``plan_rules.py`` and feature probes from ``rl_env.py`` are
  lowered to declarative component tags (``CardTagsIR``, ``DrinkTagsIR``) and ``FeatureSpecIR``.
- ``check_rust_support(env)`` statically verifies every plan, card, drink, P-item, and AST node
  against IR v1 capabilities so ``rust_bridge.py`` can auto-fallback to pure Python safely.
"""

from __future__ import annotations

from dataclasses import dataclass, fields as dc_fields
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from demo.core.db import GakumasDB
from demo.sim.battle_simulator import (
    BattleConfig,
    CardConfig,
    DrinkConfig,
    HeadlessBattleSimulator,
    KNOWN_PHASE_NAMES,
    KNOWN_SOURCE_TYPES,
    PItemConfig,
    _TRANSIENT_TRIGGER_IDENTIFIERS,
    _actions_grant_double_card_effect,
    _ast_contains_identifier,
    _collect_expr_identifiers,
    _flatten_and_conditions,
    _make_card_config,
    _p_item_uses_hardcoded_handler,
)
from demo.sim.maskable_ppo import MaskablePPOConfig
from demo.sim.p_item_dsl import parse_p_item_dsl
from demo.sim.plan_rules import BasePlanBattleRules, LogicBattleRules, get_plan_rules
from demo.sim.rl_env import GakumasActionCodec, GakumasBattleEnv, GakumasFeatureEncoder

IR_VERSION: int = 1

DEFAULT_SUPPORTED_PLANS: frozenset[str] = frozenset({"logic", "sense", "common", ""})

SUPPORTED_CARD_TYPES: frozenset[str] = frozenset({"active", "mental", "trouble", "drink"})
SUPPORTED_RARITIES: frozenset[str] = frozenset({"T", "N", "R", "SR", "SSR", "L"})
SUPPORTED_SOURCE_TYPES: frozenset[str] = frozenset({"default", "produce", "pIdol", "support", "drink"})
SUPPORTED_ZONES: frozenset[str] = frozenset({"hand", "deck", "discarded", "removed", "held"})

SUPPORTED_PHASES: frozenset[str] = frozenset({
    "startOfStage",
    "afterStartOfStage",
    "beforeStartOfTurn",
    "startOfTurn",
    "afterStartOfTurn",
    "turn",
    "everyTurn",
    "beforeCardUsed",
    "cardUsed",
    "activeCardUsed",
    "mentalCardUsed",
    "afterCardUsed",
    "afterActiveCardUsed",
    "afterMentalCardUsed",
    "cardRemoved",
    "cardMovedToHand",
    "cardMovedToHeld",
    "buffCostConsumed",
    "goodImpressionTurnsIncreased",
    "motivationIncreased",
    "genkiIncreased",
    "goodConditionTurnsIncreased",
    "concentrationIncreased",
    "fullPowerChargeIncreased",
    "staminaDecreased",
    "turnSkipped",
    "endOfTurn",
    "useDrink",
    "processCard",
    "processCost",
    "prestage",
})

SUPPORTED_BUFF_KEYS: frozenset[str] = frozenset({
    "goodImpressionTurns",
    "motivation",
    "halfCostTurns",
    "doubleCostTurns",
    "doubleBuffCostTurns",
    "nullifyDebuff",
    "nullifyGenkiTurns",
    "noActiveTurns",
    "noMentalTurns",
    "noGoodConditionTurnsTurns",
    "noConcentrationTurns",
    "noGoodImpressionTurnsTurns",
    "noMotivationTurns",
    "uneaseTurns",
    "lockStanceTurns",
    "noCardUseTurns",
    "goodConditionTurns",
    "perfectConditionTurns",
    "poorConditionTurns",
    "concentration",
    "nullifyCostCards",
    "nullifyCostActiveCards",
    "prideTurns",
    "costReduction",
    "costIncrease",
    "fullPowerCharge",
})

SUPPORTED_COST_VARS: frozenset[str] = frozenset({
    "none",
    "cost",
    "stamina",
    "goodImpressionTurns",
    "motivation",
    "goodConditionTurns",
    "perfectConditionTurns",
    "concentration",
    "fullPowerCharge",
})

SUPPORTED_ASSIGN_OPS: frozenset[str] = frozenset({"+=", "-=", "*=", "/=", "="})
SUPPORTED_BIN_OPS: frozenset[str] = frozenset({"+", "-", "*", "/", "%", "&", "|"})
SUPPORTED_CMP_OPS: frozenset[str] = frozenset({"==", "!=", "<", "<=", ">", ">="})

SUPPORTED_STATE_VARS: frozenset[str] = frozenset({
    "genki",
    "stamina",
    "maxStamina",
    "score",
    "consumedGenki",
    "consumedStamina",
    "consumedGoodImpressionTurns",
    "goodConditionTurnsDelta",
    "concentrationDelta",
    "goodImpressionTurnsDelta",
    "motivationDelta",
    "genkiDelta",
    "staminaDelta",
    "turnsElapsed",
    "turnsRemaining",
    "turnCardsUsed",
    "cardsUsed",
    "activeCardsUsed",
    "usedCardId",
    "usedCardBaseId",
    "movedCardId",
    "movedCardBaseId",
    "isDirectEffect",
    "effectCounter",
    "effectCounterTurn",
    "isVocalTurn",
    "isDanceTurn",
    "isVisualTurn",
})

SUPPORTED_STR_VARS: frozenset[str] = frozenset({
    "cardRarity",
    "cardType",
    "lastUsedCardType",
    "parentPhase",
    "cardSourceType",
})

SUPPORTED_STR_LITERALS: frozenset[str] = (
    frozenset({"T", "N", "R", "SR", "SSR", "L", "active", "mental", "trouble", "drink"})
    | KNOWN_PHASE_NAMES
    | KNOWN_SOURCE_TYPES
)

TIMED_BUFF_CALL_MAP: Dict[str, str] = {
    "setGoodImpressionTurnsEffectBuff": "giEffect",
    "setGoodImpressionTurnsBuff": "giGain",
    "setGoodImpressionTurnsTimesBuff": "giTimes",
    "setScoreBuff": "scoreBuff",
    "setConcentrationEffectBuff": "concEffect",
    "setConcentrationBuff": "concGain",
    "setConcentrationAdditionBuff": "concAdd",
    "setGoodConditionTurnsBuff": "gcGain",
    "setGoodConditionTurnsAdditionBuff": "gcAdd",
    "setMotivationAdditionBuff": "motAdd",
    "setMotivationBuff": "motGain",
    "setScoreDebuff": "scoreDebuff",
}

MULTIPLIER_LHS_MAP: Dict[str, str] = {
    "concentrationMultiplier": "concentration",
    "goodConditionTurnsMultiplier": "goodConditionTurns",
    "motivationMultiplier": "motivation",
}

MOVE_CALL_MODE_MAP: Dict[str, str] = {
    "moveRandomToHand": "random_to_hand",
    "moveSelectedToHand": "selected_to_hand",
    "moveRandomToTopOfDeck": "random_to_top_of_deck",
    "moveSelectedToTopOfDeck": "selected_to_top_of_deck",
}

ADD_CARD_DEST_MAP: Dict[str, str] = {
    "addCardToDeck": "deck",
    "addCardToTopOfDeck": "top_of_deck",
    "addCardToHand": "hand",
}

KNOWN_BLOCK_KEYS: frozenset[str] = frozenset({
    "phase",
    "conditions",
    "targets",
    "actions",
    "effects",
    "limit",
    "ttl",
    "delay",
    "group",
    "anchor",
    "counts_as_p_item_trigger",
    "level",
})

# Stage P-items that carry legacy hardcoded fields on PItemConfig AND have exact
# DSL equivalents in `dsl_effects` verified line-by-line against battle_simulator.py.
VERIFIED_HARDCODED_DSL_P_ITEM_IDS: frozenset[int] = frozenset({
    # Logic hardcoded P-items (Stage 1 + Stage 2)
    87,    # 転がり続ける元気の源
    88,    # 転がり続ける元気の源+
    158,   # これでばっちり
    159,   # これでばっちり+
    180,   # 海の向こうまで
    181,   # 海の向こうまで+
    226,   # 相手への深い愛
    227,   # 相手への深い愛+
    343,   # 高くジャンプ！
    344,   # 高くジャンプ！+
    356,   # ふさわしい、私
    357,   # ふさわしい、私+
    378,   # だから、おいで
    379,   # だから、おいで+
    386,   # みちなるシグナル
    387,   # みちなるシグナル+
    402,   # すべてを超えた先へ
    403,   # すべてを超えた先へ+
    404,   # 咲季の完全食・改
    422,   # 太陽を超える輝き
    423,   # 太陽を超える輝き+
    445,   # 強い意志の輝き
    446,   # 強い意志の輝き+
    459,   # アイドル博士の必需品
    460,   # アイドル博士の必需品+
    485,   # 頂点の輝き
    486,   # 頂点の輝き+
    508,   # 星々を統べる輝き
    509,   # 星々を統べる輝き+
    9136,  # 夢を創るステッキ
    91361, # 夢を創るステッキ+
    # Sense & shared hardcoded P-items (Stage 2)
    319,   # しゅきしゅきはーと
    320,   # しゅきしゅきはーと+
    346,   # 届けたい想い
    347,   # 届けたい想い+
    27092, # 届けたい想い (alt id)
    384,   # ひろがる未来へ
    385,   # ひろがる未来へ+
    393,   # 知らない世界へ
    394,   # 知らない世界へ+
    409,   # わたしたちの約束
    410,   # わたしたちの約束+
    442,   # すべてを賭けた輝き
    443,   # すべてを賭けた輝き+
    475,   # 夏の足音
    476,   # 夏の足音+
    512,   # なにかが変わる予感
    513,   # なにかが変わる予感+
    514,   # お返しの髪飾り
    515,   # お返しの髪飾り+
    518,   # 従者の必需品
    519,   # 従者の必需品+
    520,   # 乖離する美学
    521,   # 乖離する美学+
    9140,  # 包まれるやさしさ
})

# Hardcoded P-items whose setScoreDebuff checks nullifyDebuff in battle_simulator.py
# (generic DSL setScoreDebuff like #297/#298 does NOT check nullifyDebuff).
NULLIFIABLE_SCORE_DEBUFF_HARDCODED_P_ITEM_IDS: frozenset[int] = frozenset({
    378, 379, 402, 403, 518, 519,
})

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
_P_ITEM_FIELD_DEFAULTS: Tuple[Tuple[str, Any], ...] = tuple(
    (f.name, f.default) for f in dc_fields(PItemConfig) if f.name not in _P_ITEM_GENERIC_FIELDS
)


@dataclass(frozen=True)
class RustSupportReport:
    """Result of static IR v1 capability validation."""

    supported: bool
    reasons: List[str]
    ir_version: int = IR_VERSION


def _is_pad_only_p_item(it: PItemConfig) -> bool:
    """Return True if the only non-default hardcoded field on `it` is `pad_deck_to_min_cards`."""
    if int(getattr(it, "pad_deck_to_min_cards", 0) or 0) <= 0:
        return False
    for fname, dflt in _P_ITEM_FIELD_DEFAULTS:
        if fname == "pad_deck_to_min_cards":
            continue
        if getattr(it, fname) != dflt:
            return False
    return True


def _normalize_attr(attr: str) -> str:
    a = str(attr or "Vo").strip().lower()
    if a.startswith("da"):
        return "Da"
    if a.startswith("vi"):
        return "Vi"
    return "Vo"


def _normalize_plan(plan: Optional[str]) -> str:
    p = str(plan or "").strip().lower()
    if p in ("logic", "sense", "anomaly"):
        return p
    return "common"


def _card_dedup_key(cfg: CardConfig) -> Tuple[Any, ...]:
    pe_canon = json.dumps(cfg.parsed_effects or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return (
        int(cfg.card_id),
        int(cfg.base_id),
        str(cfg.name),
        str(cfg.card_type),
        str(cfg.rarity),
        bool(cfg.upgraded),
        cfg.upgraded_id,
        cfg.limit_count,
        bool(cfg.force_initial_hand),
        bool(cfg.is_signature),
        str(cfg.source_type),
        bool(cfg.exiles_trouble_on_play),
        bool(cfg.free_extra_use_first_play),
        int(cfg.memory_extra_use_limit),
        int(cfg.memory_draw_on_play),
        tuple(sorted((int(k), int(v)) for k, v in (cfg.customizations or {}).items())),
        tuple(sorted((str(k), v) for k, v in (cfg.custom_modifiers or {}).items())),
        pe_canon,
    )


def _extract_required_used_card_base_id(conds: Sequence[Any]) -> Optional[int]:
    return HeadlessBattleSimulator._extract_required_used_card_base_id(list(conds))


def _count_literal_pending_extra_turns(actions: Sequence[Any]) -> int:
    total = 0
    for act in actions or ():
        if (
            isinstance(act, dict)
            and act.get("type") == "assignment"
            and act.get("lhs") == "turnsRemaining"
            and act.get("op") == "+="
        ):
            rhs = act.get("rhs")
            amt = int(float(rhs.get("value", 1))) if isinstance(rhs, dict) and rhs.get("type") == "number" else 1
            total += max(0, amt)
    return total


def _count_literal_draw_cards(actions: Sequence[Any]) -> int:
    total = 0
    for act in actions or ():
        if not isinstance(act, dict):
            continue
        if act.get("type") == "identifier" and act.get("name") == "drawCard":
            total += 1
        elif act.get("type") == "call" and act.get("name") == "drawCard":
            args = act.get("args") or []
            if args and isinstance(args[0], dict) and args[0].get("type") == "number":
                total += max(1, int(float(args[0].get("value", 1))))
            else:
                total += 1
    return total


def _actions_grant_motivation(actions: Sequence[Any]) -> bool:
    for blk in actions or ():
        if isinstance(blk, dict) and blk.get("lhs") == "motivation" and blk.get("op") in ("+=", "="):
            return True
        if isinstance(blk, dict):
            for act in blk.get("actions") or ():
                if isinstance(act, dict) and act.get("lhs") == "motivation" and act.get("op") in ("+=", "="):
                    return True
    return False


def _card_generates_trouble(cfg: CardConfig, db: Optional[GakumasDB]) -> bool:
    dsl_l = (cfg.dsl_actions or "").lower()
    if re.search(r"\baddcardto(?:topof)?deck\s*\(\s*23\s*\)", dsl_l):
        return True
    for blk in (cfg.parsed_effects or {}).get("actions") or ():
        if not isinstance(blk, dict):
            continue
        for act in blk.get("actions") or ():
            if (
                isinstance(act, dict)
                and act.get("type") == "call"
                and act.get("name") in ("addCardToDeck", "addCardToTopOfDeck")
            ):
                args = act.get("args") or []
                if args and isinstance(args[0], dict) and args[0].get("type") == "number":
                    cid = int(float(args[0].get("value") or 0))
                    if cid == 23:
                        return True
                    if cid > 0 and db is not None:
                        row = db.get_card_by_id(cid)
                        if row is not None and (str(row.get("type") or "") == "trouble" or int(row.get("base_id") or 0) == 23):
                            return True
    return False


class _IRCompiler:
    """Stateful compiler lowering a GakumasBattleEnv + optional PPOConfig to IR v1 dict."""

    def __init__(
        self,
        env: GakumasBattleEnv,
        *,
        allow_plans: Optional[Iterable[str]] = None,
    ) -> None:
        self.env = env
        self.config: BattleConfig = env.config
        self.db: Optional[GakumasDB] = env.db
        self.codec: GakumasActionCodec = env.codec
        self.encoder: GakumasFeatureEncoder = env.encoder
        self.plan_raw: str = str(getattr(self.config, "plan", "logic") or "logic").strip().lower()
        self.plan_norm: str = _normalize_plan(self.plan_raw)
        self.rules: BasePlanBattleRules = get_plan_rules(self.plan_raw)
        self.allow_plans: Set[str] = (
            {str(p).strip().lower() for p in allow_plans}
            if allow_plans is not None
            else set(DEFAULT_SUPPORTED_PLANS)
        )

        self.reasons: List[str] = []
        self._reason_set: Set[str] = set()

        self._card_key_to_def_id: Dict[Tuple[Any, ...], int] = {}
        self._card_defs: List[Optional[Dict[str, Any]]] = []
        self._card_cfgs_by_def_id: List[CardConfig] = []
        self._spawn_card_cache: Dict[int, CardConfig] = {}
        self._needs_basic_pool: bool = False
        self._needs_random_upgraded_pool: bool = False
        self._needs_random_upgraded_ssr_pool: bool = False

    def _add_reason(self, reason: str) -> None:
        if reason not in self._reason_set:
            self._reason_set.add(reason)
            self.reasons.append(reason)

    def _query_basic_padding_card_ids(self) -> List[int]:
        if self.db is not None and hasattr(self.db, "connection"):
            try:
                rows = self.db.connection.execute(
                    "SELECT id FROM cards WHERE rarity='N' AND upgraded=0 AND plan IN (?, 'free') AND name LIKE '%基本%' ORDER BY id",
                    (self.plan_raw or "logic",),
                ).fetchall()
                ids = [int(r["id"]) for r in rows]
                if ids:
                    return ids
            except Exception:
                pass
        return [1, 3, 13, 19, 21]

    def _query_random_upgraded_card_ids(self, rarities: Tuple[str, ...]) -> List[int]:
        if self.db is None or not hasattr(self.db, "connection"):
            return []
        try:
            placeholders = ",".join("?" for _ in rarities)
            plan_q = str(getattr(self.config, "plan", "") or "").lower()
            rows = self.db.connection.execute(
                f"SELECT id FROM cards WHERE upgraded=1 AND source_type='produce' AND plan IN (?, 'free') AND rarity IN ({placeholders}) ORDER BY id",
                (plan_q, *rarities),
            ).fetchall()
            return [int(r["id"]) for r in rows]
        except Exception as exc:
            self._add_reason(f"random_upgraded_pool_query_error:{exc}")
            return []

    def _load_card_from_db(
        self,
        card_id: int,
        *,
        template: Optional[CardConfig] = None,
    ) -> Optional[CardConfig]:
        if template is None and card_id in self._spawn_card_cache:
            return self._spawn_card_cache[card_id]
        if self.db is None:
            return None
        try:
            if template is not None:
                cfg = _make_card_config(
                    self.db,
                    card_id,
                    force_initial_hand_override=template.force_initial_hand,
                    exiles_trouble_on_play=template.exiles_trouble_on_play,
                    free_extra_use_first_play=template.free_extra_use_first_play,
                    memory_extra_use_limit=template.memory_extra_use_limit,
                    memory_draw_on_play=template.memory_draw_on_play,
                    customizations=template.customizations,
                    custom_modifiers=template.custom_modifiers,
                )
            else:
                cfg = _make_card_config(self.db, card_id)
                self._spawn_card_cache[card_id] = cfg
            return cfg
        except Exception as exc:
            self._add_reason(f"missing_db_card:{card_id}:{exc}")
            return None

    def _register_card_cfg(self, cfg: CardConfig) -> int:
        key = _card_dedup_key(cfg)
        existing = self._card_key_to_def_id.get(key)
        if existing is not None:
            return existing
        def_id = len(self._card_defs)
        self._card_key_to_def_id[key] = def_id
        self._card_defs.append(None)  # Reserve slot before recursive compilation
        self._card_cfgs_by_def_id.append(cfg)
        compiled = self._compile_card(cfg, def_id)
        self._card_defs[def_id] = compiled
        return def_id

    def _resolve_str_operand(self, node: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(node, dict) or node.get("type") != "identifier":
            return None
        name = str(node.get("name") or "")
        if name in SUPPORTED_STR_VARS:
            return {"kind": "var", "var": name}
        if name in SUPPORTED_STR_LITERALS:
            return {"kind": "lit", "value": name}
        return None

    def _compile_target(self, node: Any, ctx: str) -> Dict[str, Any]:
        if isinstance(node, str):
            node = {"type": "identifier", "name": node}
        if not isinstance(node, dict):
            self._add_reason(f"unsupported_target_node:{ctx}:{node!r}")
            return {"op": "all"}
        ntype = node.get("type")
        if ntype == "binary":
            op = node.get("op")
            left = self._compile_target(node.get("left"), ctx)
            right = self._compile_target(node.get("right"), ctx)
            if op == "&":
                return {"op": "and", "left": left, "right": right}
            if op == "|":
                return {"op": "or", "left": left, "right": right}
            self._add_reason(f"unsupported_target_binop:{ctx}:{op}")
            return {"op": "all"}
        if ntype == "unary" and node.get("op") == "!":
            return {"op": "not", "operand": self._compile_target(node.get("operand"), ctx)}
        if ntype == "call":
            cname = str(node.get("name") or "")
            args = node.get("args") or []
            if cname in ("baseId", "id") and args:
                a0 = args[0]
                if isinstance(a0, dict):
                    raw = a0.get("value") if a0.get("type") == "number" else a0.get("name", 0)
                else:
                    raw = a0
                try:
                    want = int(float(raw))
                except (TypeError, ValueError):
                    self._add_reason(f"unsupported_target_call_arg:{ctx}:{cname}:{a0!r}")
                    return {"op": "all"}
                return {"op": "base_id" if cname == "baseId" else "card_id", "id": want}
            self._add_reason(f"unsupported_target_call:{ctx}:{cname}")
            return {"op": "all"}
        if ntype == "number":
            raw_v = node.get("value")
            try:
                return {"op": "base_id", "id": int(float(raw_v))}
            except (TypeError, ValueError):
                self._add_reason(f"unsupported_target_number:{ctx}:{raw_v!r}")
                return {"op": "all"}
        if ntype == "identifier":
            target = str(node.get("name") or "")
            if target == "this":
                return {"op": "this"}
            if target == "all":
                return {"op": "all"}
            if target == "basic":
                return {"op": "basic"}
            if target == "pIdol":
                return {"op": "p_idol"}
            if target in SUPPORTED_ZONES:
                return {"op": "zone", "zone": target}
            if target in ("active", "mental", "trouble"):
                return {"op": "card_type", "card_type": target}
            if target in SUPPORTED_RARITIES:
                return {"op": "rarity", "rarity": target}
            if target.isdigit():
                return {"op": "base_id", "id": int(target)}
            self._add_reason(f"unsupported_target_ident:{ctx}:{target}")
            return {"op": "all"}
        self._add_reason(f"unsupported_target_type:{ctx}:{ntype}")
        return {"op": "all"}

    def _compile_expr(self, expr: Any, ctx: str) -> Dict[str, Any]:
        if isinstance(expr, (int, float)):
            return {"op": "num", "value": float(expr)}
        if not isinstance(expr, dict):
            self._add_reason(f"unsupported_expr:{ctx}:{expr!r}")
            return {"op": "num", "value": 0.0}
        etype = expr.get("type")
        if etype == "number":
            return {"op": "num", "value": float(expr.get("value", 0.0))}
        if etype == "identifier":
            name = str(expr.get("name") or "")
            if name in SUPPORTED_BUFF_KEYS:
                return {"op": "buff", "key": name}
            if name in SUPPORTED_STATE_VARS:
                return {"op": "var", "name": name}
            self._add_reason(f"unsupported_expr_ident:{ctx}:{name}")
            return {"op": "num", "value": 0.0}
        if etype == "call":
            cname = str(expr.get("name") or "")
            args = expr.get("args") or []
            if cname == "countCards":
                return {"op": "count_cards", "target": self._compile_target(expr.get("target"), ctx)}
            if cname == "effectCounter":
                if args and isinstance(args[0], dict) and args[0].get("name") == "turn":
                    return {"op": "var", "name": "effectCounterTurn"}
                if not args:
                    return {"op": "var", "name": "effectCounter"}
                # Any named effectCounter(X) in battle_simulator.py reads card_turn_counters
                return {"op": "var", "name": "effectCounterTurn"}
            if cname == "floor":
                arg0 = self._compile_expr(args[0], ctx) if args else {"op": "num", "value": 0.0}
                return {"op": "floor", "arg": arg0}
            if cname == "cardHasEffect":
                if not args:
                    self._add_reason(f"unsupported_card_has_effect_no_args:{ctx}")
                    return {"op": "num", "value": 0.0}
                a0 = args[0]
                eff_name = str(a0.get("name") or a0.get("value") or "") if isinstance(a0, dict) else str(a0)
                return {"op": "card_has_effect", "effect": eff_name}
            self._add_reason(f"unsupported_expr_call:{ctx}:{cname}")
            return {"op": "num", "value": 0.0}
        if etype == "unary":
            op = str(expr.get("op") or "")
            arg = self._compile_expr(expr.get("operand"), ctx)
            if op == "-":
                return {"op": "neg", "arg": arg}
            if op == "!":
                return {"op": "not", "arg": arg}
            self._add_reason(f"unsupported_unary_op:{ctx}:{op}")
            return {"op": "num", "value": 0.0}
        if etype == "binary":
            op = str(expr.get("op") or "")
            if op not in SUPPORTED_BIN_OPS:
                self._add_reason(f"unsupported_bin_op:{ctx}:{op}")
                return {"op": "num", "value": 0.0}
            return {
                "op": "bin",
                "bin_op": op,
                "left": self._compile_expr(expr.get("left"), ctx),
                "right": self._compile_expr(expr.get("right"), ctx),
            }
        if etype == "comparison":
            op = str(expr.get("op") or "")
            if op not in SUPPORTED_CMP_OPS:
                self._add_reason(f"unsupported_cmp_op:{ctx}:{op}")
                return {"op": "num", "value": 0.0}
            l_node = expr.get("left") or {}
            r_node = expr.get("right") or {}
            l_str = self._resolve_str_operand(l_node)
            r_str = self._resolve_str_operand(r_node)
            if l_str is not None and r_str is not None:
                if op not in ("==", "!="):
                    self._add_reason(f"unsupported_str_cmp_op:{ctx}:{op}")
                return {"op": "str_cmp", "ne": op == "!=", "lhs": l_str, "rhs": r_str}
            return {
                "op": "cmp",
                "cmp_op": op,
                "left": self._compile_expr(l_node, ctx),
                "right": self._compile_expr(r_node, ctx),
            }
        self._add_reason(f"unsupported_expr_type:{ctx}:{etype}")
        return {"op": "num", "value": 0.0}

    def _compile_conditions_list(self, conds: Sequence[Any], ctx: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for node in conds or ():
            if isinstance(node, dict) and isinstance(node.get("conditions"), list):
                out.extend(self._compile_conditions_list(node["conditions"], ctx))
            else:
                out.append(self._compile_expr(node, ctx))
        return out

    def _compile_action(
        self,
        act: Any,
        ctx: str,
        *,
        is_growth_block: bool = False,
        nullifiable_score_debuff: bool = False,
    ) -> Dict[str, Any]:
        if not isinstance(act, dict):
            self._add_reason(f"unsupported_action_node:{ctx}:{act!r}")
            return {"op": "draw_card", "count": {"op": "num", "value": 0.0}}
        atype = act.get("type")

        if atype == "assignment":
            lhs = str(act.get("lhs") or "")
            lhs_name = act.get("lhsName")
            op = str(act.get("op") or "")
            if op not in SUPPORTED_ASSIGN_OPS:
                self._add_reason(f"unsupported_assign_op:{ctx}:{lhs}:{op}")
                return {"op": "draw_card", "count": {"op": "num", "value": 0.0}}
            rhs_node = act.get("rhs", 0)
            rhs = self._compile_expr(rhs_node, ctx)

            if is_growth_block or lhs.startswith("g."):
                if op not in ("=", "+=", "-="):
                    self._add_reason(f"unsupported_growth_op:{ctx}:{lhs}:{op}")
                return {"op": "apply_growth", "field": lhs, "assign_op": op, "rhs": rhs}

            if lhs == "effectCounter":
                if op not in ("=", "+="):
                    self._add_reason(f"unsupported_effect_counter_op:{ctx}:{op}")
                return {
                    "op": "assign_effect_counter",
                    "is_turn": str(lhs_name or "") == "turn",
                    "assign_op": op,
                    "rhs": rhs,
                }
            if lhs == "score":
                if op != "+=":
                    self._add_reason(f"unsupported_score_op:{ctx}:{op}")
                return {
                    "op": "assign_score",
                    "rhs": rhs,
                    "uses_gi": _ast_contains_identifier(rhs_node, "goodImpressionTurns"),
                    "uses_mot": _ast_contains_identifier(rhs_node, "motivation"),
                    "uses_genki": _ast_contains_identifier(rhs_node, "genki"),
                }
            if lhs == "genki":
                return {"op": "assign_genki", "assign_op": op, "rhs": rhs}
            if lhs == "fixedGenki":
                if op != "+=":
                    self._add_reason(f"unsupported_fixed_genki_op:{ctx}:{op}")
                return {"op": "assign_fixed_genki", "rhs": rhs}
            if lhs == "stamina":
                if op not in ("+=", "-=", "/=", "="):
                    self._add_reason(f"unsupported_stamina_op:{ctx}:{op}")
                return {"op": "assign_stamina", "assign_op": op, "rhs": rhs}
            if lhs == "fixedStamina":
                if op not in ("+=", "-="):
                    self._add_reason(f"unsupported_fixed_stamina_op:{ctx}:{op}")
                return {"op": "assign_fixed_stamina", "assign_op": op, "rhs": rhs}
            if lhs == "cost":
                if op != "-=":
                    self._add_reason(f"unsupported_cost_op:{ctx}:{op}")
                return {"op": "pay_cost", "rhs": rhs}
            if lhs == "cardUsesRemaining":
                if op != "+=":
                    self._add_reason(f"unsupported_card_uses_op:{ctx}:{op}")
                return {"op": "add_card_uses", "rhs": rhs}
            if lhs == "turnsRemaining":
                if op != "+=":
                    self._add_reason(f"unsupported_turns_remaining_op:{ctx}:{op}")
                return {"op": "add_turns_remaining", "rhs": rhs}
            if lhs == "doubleCardEffectCards":
                if op != "+=":
                    self._add_reason(f"unsupported_double_effect_op:{ctx}:{op}")
                return {"op": "add_double_card_effect", "rhs": rhs}
            if lhs in MULTIPLIER_LHS_MAP:
                if op not in ("=", "+=", "*="):
                    self._add_reason(f"unsupported_multiplier_op:{ctx}:{lhs}:{op}")
                return {
                    "op": "assign_multiplier",
                    "which": MULTIPLIER_LHS_MAP[lhs],
                    "assign_op": op,
                    "rhs": rhs,
                }
            if lhs in SUPPORTED_BUFF_KEYS:
                return {"op": "assign_buff", "key": lhs, "assign_op": op, "rhs": rhs}

            self._add_reason(f"unsupported_assign_lhs:{ctx}:{lhs}")
            return {"op": "draw_card", "count": {"op": "num", "value": 0.0}}

        if atype == "call":
            cname = str(act.get("name") or "")
            raw_args = act.get("args") or []
            if cname in TIMED_BUFF_CALL_MAP:
                if not raw_args:
                    self._add_reason(f"unsupported_timed_buff_no_args:{ctx}:{cname}")
                    return {"op": "draw_card", "count": {"op": "num", "value": 0.0}}
                val_expr = self._compile_expr(raw_args[0], ctx)
                ttl_expr = self._compile_expr(raw_args[1], ctx) if len(raw_args) >= 2 else None
                out_tb: Dict[str, Any] = {
                    "op": "set_timed_buff",
                    "kind": TIMED_BUFF_CALL_MAP[cname],
                    "val": val_expr,
                    "ttl": ttl_expr,
                }
                if nullifiable_score_debuff and cname == "setScoreDebuff":
                    out_tb["nullifiable"] = True
                return out_tb
            if cname == "drawCard":
                cnt = self._compile_expr(raw_args[0], ctx) if raw_args else {"op": "num", "value": 1.0}
                return {"op": "draw_card", "count": cnt}
            if cname == "exchangeHand":
                return {"op": "exchange_hand"}
            if cname == "upgradeHand":
                return {"op": "upgrade_hand", "random_limit": None}
            if cname == "upgradeRandomCardInHand":
                lim = self._compile_expr(raw_args[0], ctx) if raw_args else {"op": "num", "value": 1.0}
                return {"op": "upgrade_hand", "random_limit": lim}
            if cname in ADD_CARD_DEST_MAP:
                if not raw_args or not isinstance(raw_args[0], dict) or raw_args[0].get("type") != "number":
                    self._add_reason(f"unsupported_dynamic_add_card:{ctx}:{cname}")
                    return {"op": "draw_card", "count": {"op": "num", "value": 0.0}}
                cid = int(float(raw_args[0].get("value") or 0))
                spawn_cfg = self._load_card_from_db(cid)
                if spawn_cfg is None:
                    self._add_reason(f"unresolved_spawn_card:{ctx}:{cid}")
                    return {"op": "draw_card", "count": {"op": "num", "value": 0.0}}
                def_id = self._register_card_cfg(spawn_cfg)
                return {"op": "add_card", "dest": ADD_CARD_DEST_MAP[cname], "def_id": def_id}
            if cname == "addRandomBasicCardToDeckAtRandom":
                self._needs_basic_pool = True
                cnt = self._compile_expr(raw_args[0], ctx) if raw_args else {"op": "num", "value": 1.0}
                return {"op": "add_random_basic_to_deck", "count": cnt}
            if cname == "addRandomUpgradedCardToHand":
                self._needs_random_upgraded_pool = True
                return {"op": "add_random_upgraded_to_hand", "ssr_only": False}
            if cname == "addRandomUpgradedSSRCardToHand":
                self._needs_random_upgraded_ssr_pool = True
                return {"op": "add_random_upgraded_to_hand", "ssr_only": True}
            if cname in MOVE_CALL_MODE_MAP:
                cnt = self._compile_expr(raw_args[0], ctx) if raw_args else {"op": "num", "value": 1.0}
                tgt = self._compile_target(act.get("target"), ctx)
                return {"op": "move_cards", "mode": MOVE_CALL_MODE_MAP[cname], "target": tgt, "count": cnt}
            if cname == "removeRandom":
                cnt = self._compile_expr(raw_args[0], ctx) if raw_args else {"op": "num", "value": 1.0}
                tgt = self._compile_target(act.get("target"), ctx)
                return {"op": "remove_random", "target": tgt, "count": cnt}
            if cname == "removeDebuffs":
                cnt = self._compile_expr(raw_args[0], ctx) if raw_args else {"op": "num", "value": 1.0}
                return {"op": "remove_debuffs", "count": cnt}
            if cname in ("useRandomCardFree", "useRandomFree"):
                tgt = self._compile_target(act.get("target"), ctx)
                return {
                    "op": "use_card_free",
                    "mode": "random",
                    "target": tgt,
                    "count": {"op": "num", "value": 1.0},
                }
            if cname in ("useSelectedFree", "useSelectedCardFree"):
                cnt = self._compile_expr(raw_args[0], ctx) if raw_args else {"op": "num", "value": 1.0}
                tgt = self._compile_target(act.get("target"), ctx)
                return {"op": "use_card_free", "mode": "selected", "target": tgt, "count": cnt}
            if cname == "setMetamorphosis":
                return {"op": "set_metamorphosis"}

            self._add_reason(f"unsupported_action_call:{ctx}:{cname}")
            return {"op": "draw_card", "count": {"op": "num", "value": 0.0}}

        if atype == "identifier":
            name = str(act.get("name") or "")
            if name == "drawCard":
                return {"op": "draw_card", "count": {"op": "num", "value": 1.0}}
            if name == "exchangeHand":
                return {"op": "exchange_hand"}
            if name == "upgradeHand":
                return {"op": "upgrade_hand", "random_limit": None}
            if name == "upgradeRandomCardInHand":
                return {"op": "upgrade_hand", "random_limit": {"op": "num", "value": 1.0}}
            if name == "setMetamorphosis":
                return {"op": "set_metamorphosis"}
            if name == "addRandomUpgradedCardToHand":
                self._needs_random_upgraded_pool = True
                return {"op": "add_random_upgraded_to_hand", "ssr_only": False}
            if name == "addRandomUpgradedSSRCardToHand":
                self._needs_random_upgraded_ssr_pool = True
                return {"op": "add_random_upgraded_to_hand", "ssr_only": True}
            self._add_reason(f"unsupported_action_ident:{ctx}:{name}")
            return {"op": "draw_card", "count": {"op": "num", "value": 0.0}}

        self._add_reason(f"unsupported_action_type:{ctx}:{atype}")
        return {"op": "draw_card", "count": {"op": "num", "value": 0.0}}

    def _compile_block(
        self,
        blk: Any,
        ctx: str,
        *,
        counts_as_p_item_trigger: bool = False,
        counts_in_dsl_rem_obs: bool = False,
        is_hardcoded_p_item_priority: bool = False,
        nullifiable_score_debuff: bool = False,
    ) -> Dict[str, Any]:
        if not isinstance(blk, dict):
            self._add_reason(f"unsupported_block_node:{ctx}:{blk!r}")
            return self._empty_block()

        # Raw action node nested directly inside effects/actions list
        if "type" in blk and not any(k in blk for k in ("phase", "actions", "effects", "targets")):
            compiled_act = self._compile_action(
                blk, ctx, nullifiable_score_debuff=nullifiable_score_debuff
            )
            out = self._empty_block()
            out["actions"] = [compiled_act]
            return out

        unknown_keys = set(blk.keys()) - KNOWN_BLOCK_KEYS
        if unknown_keys:
            self._add_reason(f"unsupported_block_keys:{ctx}:{sorted(unknown_keys)}")

        raw_phase = blk.get("phase")
        phase: Optional[str] = str(raw_phase) if raw_phase else None
        if phase is not None and phase not in SUPPORTED_PHASES:
            self._add_reason(f"unsupported_phase:{ctx}:{phase}")

        raw_conds = list(blk.get("conditions") or ())
        compiled_conds = self._compile_conditions_list(raw_conds, ctx)

        # Pre-compile non-transient and stamina condition atoms matching battle_simulator.py
        non_transient_atoms: List[Dict[str, Any]] = []
        stamina_atoms: List[Dict[str, Any]] = []
        for atom in _flatten_and_conditions(raw_conds):
            ids = _collect_expr_identifiers(atom)
            if ids and ids.isdisjoint(_TRANSIENT_TRIGGER_IDENTIFIERS):
                non_transient_atoms.append(self._compile_expr(atom, ctx))
            if "stamina" in ids:
                stamina_atoms.append(self._compile_expr(atom, ctx))

        raw_targets = list(blk.get("targets") or ())
        compiled_targets = [self._compile_target(t, ctx) for t in raw_targets]
        is_growth_block = bool(compiled_targets)

        raw_actions = list(blk.get("actions") or ())
        compiled_actions = [
            self._compile_action(
                a,
                ctx,
                is_growth_block=is_growth_block,
                nullifiable_score_debuff=nullifiable_score_debuff,
            )
            for a in raw_actions
        ]

        raw_effects = list(blk.get("effects") or ())
        compiled_effects = [
            self._compile_block(
                e,
                ctx,
                counts_as_p_item_trigger=False,
                counts_in_dsl_rem_obs=False,
                is_hardcoded_p_item_priority=False,
                nullifiable_score_debuff=nullifiable_score_debuff,
            )
            for e in raw_effects
        ]

        limit_val = int(blk["limit"]) if blk.get("limit") is not None else None
        ttl_val = int(blk["ttl"]) if blk.get("ttl") is not None else None
        delay_val = int(blk["delay"]) if blk.get("delay") is not None else None
        group_val = int(blk.get("group", 0) or 0)

        return {
            "phase": phase,
            "conditions": compiled_conds,
            "non_transient_cond_atoms": non_transient_atoms,
            "stamina_cond_atoms": stamina_atoms,
            "targets": compiled_targets,
            "actions": compiled_actions,
            "effects": compiled_effects,
            "limit": limit_val,
            "ttl": ttl_val,
            "delay": delay_val,
            "group": group_val,
            "grants_double_card_effect": _actions_grant_double_card_effect(raw_actions, raw_effects),
            "counts_as_p_item_trigger": bool(counts_as_p_item_trigger),
            "counts_in_dsl_rem_obs": bool(counts_in_dsl_rem_obs),
            "is_hardcoded_p_item_priority": bool(is_hardcoded_p_item_priority),
            "required_used_card_base_id": _extract_required_used_card_base_id(raw_conds),
            "pending_extra_turns_per_trigger": _count_literal_pending_extra_turns(raw_actions),
            "draw_cards_per_trigger": _count_literal_draw_cards(raw_actions),
            "grants_motivation_in_actions": _actions_grant_motivation(raw_actions),
        }

    @staticmethod
    def _empty_block() -> Dict[str, Any]:
        return {
            "phase": None,
            "conditions": [],
            "non_transient_cond_atoms": [],
            "stamina_cond_atoms": [],
            "targets": [],
            "actions": [],
            "effects": [],
            "limit": None,
            "ttl": None,
            "delay": None,
            "group": 0,
            "grants_double_card_effect": False,
            "counts_as_p_item_trigger": False,
            "counts_in_dsl_rem_obs": False,
            "is_hardcoded_p_item_priority": False,
            "required_used_card_base_id": None,
            "pending_extra_turns_per_trigger": 0,
            "draw_cards_per_trigger": 0,
            "grants_motivation_in_actions": False,
        }

    def _compile_card(self, cfg: CardConfig, def_id: int) -> Dict[str, Any]:
        ctx = f"card#{cfg.card_id}"
        card_type = str(cfg.card_type or "active")
        if card_type not in SUPPORTED_CARD_TYPES:
            self._add_reason(f"unsupported_card_type:{ctx}:{card_type}")
        rarity = str(cfg.rarity or "N")
        if rarity not in SUPPORTED_RARITIES:
            self._add_reason(f"unsupported_rarity:{ctx}:{rarity}")
        source_type = str(cfg.source_type or ("pIdol" if cfg.is_signature else "produce"))
        if source_type not in SUPPORTED_SOURCE_TYPES:
            self._add_reason(f"unsupported_source_type:{ctx}:{source_type}")

        # Pre-compile upgraded target if this card is un-upgraded and has upgraded_id
        upgraded_def_id: Optional[int] = None
        if not cfg.upgraded and cfg.upgraded_id is not None:
            up_cfg = self._load_card_from_db(int(cfg.upgraded_id), template=cfg)
            if up_cfg is not None:
                upgraded_def_id = self._register_card_cfg(up_cfg)

        # Cost lowering
        pe = cfg.parsed_effects if isinstance(cfg.parsed_effects, dict) else {}
        cost_var = "none"
        cost_amount = 0
        cost_expr: Optional[Dict[str, Any]] = None
        sc = cfg._static_cost
        if sc is not None:
            if sc[0] != "__none__":
                cost_var = str(sc[0])
                cost_amount = int(sc[1])
        else:
            cost_clauses = pe.get("cost") or ()
            if cost_clauses and (cost_clauses[0].get("actions") or ()):
                c_act = cost_clauses[0]["actions"][0]
                cost_var = str(c_act.get("lhs") or "cost")
                cost_expr = self._compile_expr(c_act.get("rhs", 0), f"{ctx}.cost")
        if cost_var not in SUPPORTED_COST_VARS:
            self._add_reason(f"unsupported_cost_var:{ctx}:{cost_var}")

        play_conditions = self._compile_conditions_list(pe.get("conditions") or (), f"{ctx}.cond")
        action_blocks = [
            self._compile_block(blk, f"{ctx}.act[{i}]")
            for i, blk in enumerate(pe.get("actions") or ())
        ]

        # Passive effects (mirroring HeadlessBattleSimulator._register_passive_effects_for_card,
        # including #819 per-turn effectCounter(turn) guard injection).
        raw_passives = [dict(e) for e in (pe.get("effects") or ()) if isinstance(e, dict) and e.get("phase")]
        has_before_turn_reset = False
        normalized_passives: List[Dict[str, Any]] = []
        for eff in raw_passives:
            phase = str(eff["phase"])
            eff_conds = list(eff.get("conditions") or ())
            eff_actions = list(eff.get("actions") or ())
            eff_nested = list(eff.get("effects") or ())
            if phase == "beforeStartOfTurn" and any(
                isinstance(a, dict) and a.get("lhs") == "effectCounter" and a.get("lhsName") == "turn"
                for a in eff_actions
            ):
                has_before_turn_reset = True

            if cfg.base_id == 819 and phase == "motivationIncreased":
                has_replay_call = any(
                    isinstance(a, dict)
                    and a.get("type") == "call"
                    and a.get("name") in ("useRandomCardFree", "useRandomFree")
                    for a in eff_actions
                )
                if has_replay_call:
                    if '"turn"' not in json.dumps(eff_conds):
                        eff_conds.append({
                            "type": "comparison",
                            "op": "==",
                            "left": {
                                "type": "call",
                                "name": "effectCounter",
                                "target": None,
                                "args": [{"type": "identifier", "name": "turn"}],
                            },
                            "right": {"type": "number", "value": 0},
                        })
                    has_turn_inc = any(
                        isinstance(a, dict)
                        and a.get("lhs") == "effectCounter"
                        and a.get("lhsName") == "turn"
                        for a in eff_actions
                    )
                    if not has_turn_inc:
                        eff_actions.insert(0, {
                            "type": "assignment",
                            "lhs": "effectCounter",
                            "lhsName": "turn",
                            "op": "+=",
                            "rhs": {"type": "number", "value": 1},
                        })

            eff_copy = dict(eff)
            eff_copy["conditions"] = eff_conds
            eff_copy["actions"] = eff_actions
            eff_copy["effects"] = eff_nested
            normalized_passives.append(eff_copy)

        if cfg.base_id == 819 and raw_passives and not has_before_turn_reset:
            normalized_passives.append({
                "phase": "beforeStartOfTurn",
                "conditions": [],
                "actions": [{
                    "type": "assignment",
                    "lhs": "effectCounter",
                    "lhsName": "turn",
                    "op": "=",
                    "rhs": {"type": "number", "value": 0},
                }],
                "effects": [],
                "limit": None,
                "ttl": None,
                "delay": None,
            })

        passive_triggers = [
            self._compile_block(eff, f"{ctx}.eff[{i}]")
            for i, eff in enumerate(normalized_passives)
        ]

        cond_cu_blocks = [
            self._compile_conditions_list(cond_tup, f"{ctx}.cond_cu[{i}]")
            for i, cond_tup in enumerate(cfg._cond_card_uses_blocks)
        ]

        m_gc = re.search(r"goodConditionTurns\s*>=\s*(\d+)", cfg.dsl_conditions or "")
        min_gc_play_cond = int(m_gc.group(1)) if m_gc else 0
        is_senobi = bool(self.rules.is_senobi_delayed_burst_card(cfg))
        senobi_mult = (2.8 if (cfg.card_id == 772 or cfg.upgraded) else 1.8) if is_senobi else 0.0

        tags = {
            "is_trouble": bool(self.rules.is_trouble_card(cfg)),
            "is_late_scaling_finisher": bool(self.rules.is_late_scaling_finisher(cfg)),
            "is_resource_zeroing_finisher": bool(self.rules.is_resource_zeroing_finisher(cfg)),
            "is_double_effect_enabler": bool(self.rules.is_double_effect_enabler(cfg)),
            "is_timed_score_buff_card": bool(self.rules.is_timed_score_buff_card(cfg)),
            "is_kimegao_burst": bool(self.rules.is_kimegao_burst_card(cfg)),
            "is_senobi_delayed_burst": is_senobi,
            "is_motivation_gainer": bool(cfg._is_motivation_gainer),
            "has_motivation_cost": bool(cfg._has_motivation_cost),
            "has_unconditional_card_uses_gain": bool(cfg._has_unconditional_card_uses_gain),
            "cond_card_uses_blocks": cond_cu_blocks,
            "has_immediate_multiplicative_scaling": bool(cfg._has_immediate_multiplicative_scaling),
            "has_exchange_hand": bool(cfg._has_exchange_hand),
            "generates_trouble": _card_generates_trouble(cfg, self.db),
            "exiles_deck_or_discard_trouble_dsl": bool(cfg._exiles_deck_or_discard_trouble_dsl),
            "trouble_synergy_min_count": int(cfg._trouble_synergy_min_count),
            "is_repeatable_pure_active": bool(
                card_type == "active"
                and cfg.limit_count is None
                and "goodImpressionTurns+=" not in (cfg.dsl_actions or "")
            ),
            "is_consumed_genki_engine_card": int(cfg.base_id) in (799, 782),
            "is_motivation_engine_card": int(cfg.base_id) in (807, 809, 819, 821),
            "is_mental_mot_engine_card": int(cfg.base_id) == 128,
            "min_gc_play_cond": min_gc_play_cond,
            "senobi_burst_mult": senobi_mult,
            "has_score_action_dsl": "score+=" in (cfg.dsl_actions or ""),
            "has_card_uses_dsl": "cardUsesRemaining+=" in (cfg.dsl_actions or ""),
            "unconditional_extra_turns": int(getattr(cfg, "_unconditional_extra_turns", 0) or 0),
            "has_genki_action": bool(getattr(cfg, "_has_genki_action", False)),
            "has_genki_score_scaling": bool(getattr(cfg, "_has_genki_score_scaling", False)),
        }

        slot_id = int(self.codec.card_slot_index(cfg))
        mem_lim = int(
            getattr(cfg, "memory_extra_use_limit", 0)
            or (1 if cfg.free_extra_use_first_play else 0)
        )
        has_next_turn_draw_trigger = any(
            blk.get("phase") in ("turn", "startOfTurn", "afterStartOfTurn")
            and int(blk.get("delay") or 0) <= 0
            and any(
                isinstance(act_n, dict) and act_n.get("name") == "drawCard"
                for act_n in (blk.get("actions") or ())
            )
            for blk in (pe.get("actions") or ())
            if isinstance(blk, dict)
        )
        is_daydream_genki_tick = int(cfg.base_id) == 516

        return {
            "def_id": def_id,
            "card_id": int(cfg.card_id),
            "base_id": int(cfg.base_id),
            "name": str(cfg.name),
            "upgraded": bool(cfg.upgraded),
            "upgraded_def_id": upgraded_def_id,
            "card_type": card_type,
            "rarity": rarity,
            "source_type": source_type,
            "is_signature": bool(cfg.is_signature),
            "is_basic": "基本" in str(cfg.name),
            "limit_count": int(cfg.limit_count) if cfg.limit_count is not None else None,
            "force_initial_hand": bool(cfg.force_initial_hand),
            "slot_id": slot_id,
            "exiles_trouble_on_play": bool(cfg.exiles_trouble_on_play),
            "free_extra_use_first_play": bool(cfg.free_extra_use_first_play),
            "memory_extra_use_limit": mem_lim,
            "memory_draw_on_play": int(cfg.memory_draw_on_play),
            "cost_var": cost_var,
            "cost_amount": cost_amount,
            "cost_expr": cost_expr,
            "effect_names": sorted(str(n) for n in cfg._effect_names),
            "tags": tags,
            "play_conditions": play_conditions,
            "action_blocks": action_blocks,
            "passive_triggers": passive_triggers,
            "has_next_turn_draw_trigger": bool(has_next_turn_draw_trigger),
            "is_daydream_genki_tick": bool(is_daydream_genki_tick),
        }

    def _compile_drinks(self) -> Tuple[List[Dict[str, Any]], List[int]]:
        drink_defs: List[Dict[str, Any]] = []
        drink_key_to_def_id: Dict[Tuple[Any, ...], int] = {}
        initial_drinks: List[int] = []
        drink_obs_idx_map = {did: i for i, did in enumerate(self.codec.drink_slots)}

        for dr in self.config.drinks:
            pe_canon = json.dumps(dr.parsed_effects or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            dkey = (int(dr.drink_id), str(dr.name), str(dr.rarity), str(dr.dsl_actions or ""), pe_canon)
            def_id = drink_key_to_def_id.get(dkey)
            if def_id is None:
                def_id = len(drink_defs)
                drink_key_to_def_id[dkey] = def_id
                ctx = f"drink#{dr.drink_id}"
                rarity = str(dr.rarity or "R")
                if rarity not in SUPPORTED_RARITIES:
                    self._add_reason(f"unsupported_drink_rarity:{ctx}:{rarity}")
                action_blocks = [
                    self._compile_block(blk, f"{ctx}.act[{i}]")
                    for i, blk in enumerate((dr.parsed_effects or {}).get("actions") or ())
                ]
                dsl_l = (dr.dsl_actions or "").lower()
                is_early = bool(self.rules.is_early_auto_play_drink(dr))
                early_min_rem = 1 if (dr.drink_id == 23 or "goodimpressionturns" in dsl_l) else 2
                m_stam = re.search(r"fixedstamina-=(\d+)", dsl_l)
                stam_drop = int(m_stam.group(1)) if m_stam else (2 if dr.drink_id == 25 else 0)
                adds_double_cost = ("doublecostturns+=" in dsl_l) or (dr.drink_id == 25)

                action_id = self.codec.drink_id_to_action.get(dr.drink_id)
                obs_idx = drink_obs_idx_map.get(dr.drink_id)
                if action_id is None or obs_idx is None:
                    self._add_reason(f"missing_drink_codec_slot:{dr.drink_id}")
                    action_id = 0
                    obs_idx = 0

                drink_defs.append({
                    "def_id": def_id,
                    "drink_id": int(dr.drink_id),
                    "name": str(dr.name),
                    "rarity": rarity,
                    "obs_idx": int(obs_idx),
                    "action_id": int(action_id),
                    "tags": {
                        "is_early_auto_play": is_early,
                        "early_auto_play_min_rem": early_min_rem,
                        "is_score_buff": bool(self.rules.is_score_buff_drink(dr)),
                        "score_buff_duration": int(self.rules.score_buff_drink_duration(dr)),
                        "is_tutor": bool(self.rules.is_tutor_drink(dr)),
                        "is_hand_upgrade": bool(self.rules.is_hand_upgrade_drink(dr)),
                        "is_exchange_hand": bool(self.rules.is_exchange_hand_drink(dr)),
                        "is_active_retrigger": bool(self.rules.is_active_retrigger_drink(dr)),
                        "is_pure_extra_use": bool(self.rules.is_pure_extra_use_drink(dr)),
                        "draw_count": int(self.rules.drink_draw_count(dr)),
                        "active_retrigger_stamina_drop": stam_drop,
                        "active_retrigger_adds_double_cost": adds_double_cost,
                        "unconditional_extra_turns": int(getattr(dr, "_unconditional_extra_turns", 0) or 0),
                    },
                    "action_blocks": action_blocks,
                })
            initial_drinks.append(def_id)
        return drink_defs, initial_drinks

    def _compile_p_items(self) -> Tuple[List[Dict[str, Any]], int, Optional[int], List[int]]:
        p_items_ir: List[Dict[str, Any]] = []
        pad_min_cards = 0
        pad_item_id: Optional[int] = None
        basic_padding_def_ids: List[int] = []
        needs_basic_pool = False

        for it in self.config.p_items or ():
            mode = "stage" if str(it.mode or "stage") == "stage" else "produce"
            max_tr = int(it.max_triggers) if it.max_triggers is not None else None
            if mode != "stage":
                p_items_ir.append({
                    "item_id": int(it.item_id),
                    "name": str(it.name),
                    "mode": "produce",
                    "max_triggers": max_tr,
                    "pad_deck_to_min_cards": 0,
                    "triggers": [],
                })
                continue

            is_hardcoded = _p_item_uses_hardcoded_handler(it)
            if _is_pad_only_p_item(it):
                pad_n = int(it.pad_deck_to_min_cards)
                if pad_n > pad_min_cards:
                    pad_min_cards = pad_n
                    pad_item_id = int(it.item_id)
                needs_basic_pool = True
                self._needs_basic_pool = True
                p_items_ir.append({
                    "item_id": int(it.item_id),
                    "name": str(it.name),
                    "mode": "stage",
                    "max_triggers": max_tr,
                    "pad_deck_to_min_cards": pad_n,
                    "triggers": [],
                })
                continue

            dsl_src = str(it.dsl_effects or "").strip()
            if is_hardcoded:
                if int(it.item_id) not in VERIFIED_HARDCODED_DSL_P_ITEM_IDS or not dsl_src:
                    self._add_reason(f"unsupported_hardcoded_p_item:{it.item_id}:{it.name}")
                    p_items_ir.append({
                        "item_id": int(it.item_id),
                        "name": str(it.name),
                        "mode": "stage",
                        "max_triggers": max_tr,
                        "pad_deck_to_min_cards": 0,
                        "triggers": [],
                    })
                    continue

            if not dsl_src:
                p_items_ir.append({
                    "item_id": int(it.item_id),
                    "name": str(it.name),
                    "mode": "stage",
                    "max_triggers": max_tr,
                    "pad_deck_to_min_cards": 0,
                    "triggers": [],
                })
                continue

            if "addrandombasiccard" in dsl_src.lower():
                needs_basic_pool = True
                self._needs_basic_pool = True

            try:
                parsed_blocks = parse_p_item_dsl(dsl_src)
            except Exception as exc:
                self._add_reason(f"p_item_dsl_parse_error:{it.item_id}:{exc}")
                parsed_blocks = []

            nullifiable_sd = bool(
                is_hardcoded and int(it.item_id) in NULLIFIABLE_SCORE_DEBUFF_HARDCODED_P_ITEM_IDS
            )
            compiled_trigs: List[Dict[str, Any]] = []
            for b_idx, blk in enumerate(parsed_blocks):
                phase = str(blk.get("phase") or "")
                if not phase:
                    continue
                if phase == "startOfStage" and self.config.skip_start_of_stage_stat_items:
                    continue
                blk_use = blk
                # Hardcoded afterStartOfStage P-items (#512/#513 & #518/#519, battle_simulator.py:5234-5239):
                # when skip_start_of_stage_stat_items=True, #512/#513 still sets metamorphosis & increments
                # trigger count while skipping stat gains; #518/#519 is skipped completely.
                if is_hardcoded and phase == "afterStartOfStage" and self.config.skip_start_of_stage_stat_items:
                    if bool(getattr(it, "after_start_of_stage_metamorphosis", False)):
                        meta_acts = [
                            a for a in (blk.get("actions") or ())
                            if isinstance(a, dict)
                            and a.get("type") in ("identifier", "call")
                            and str(a.get("name") or "") == "setMetamorphosis"
                        ]
                        blk_use = dict(blk)
                        blk_use["actions"] = meta_acts
                    else:
                        continue
                counts_trig = bool(blk_use.get("counts_as_p_item_trigger", True))
                # #386/#387 みちなるシグナル(+) does not increment p_item_trigger_counts on startOfStage in Python
                if is_hardcoded and int(it.item_id) in (386, 387) and phase == "startOfStage":
                    counts_trig = False
                blk_group = int(blk_use.get("group", 0) or 0)
                compiled_trigs.append(
                    self._compile_block(
                        blk_use,
                        f"p_item#{it.item_id}[{b_idx}]",
                        counts_as_p_item_trigger=counts_trig,
                        counts_in_dsl_rem_obs=(not is_hardcoded) and counts_trig,
                        is_hardcoded_p_item_priority=bool(is_hardcoded and blk_group == 0),
                        nullifiable_score_debuff=nullifiable_sd,
                    )
                )

            p_items_ir.append({
                "item_id": int(it.item_id),
                "name": str(it.name),
                "mode": "stage",
                "max_triggers": max_tr,
                "pad_deck_to_min_cards": 0,
                "triggers": compiled_trigs,
            })

        if needs_basic_pool:
            for bcid in self._query_basic_padding_card_ids():
                bcfg = self._load_card_from_db(bcid)
                if bcfg is not None:
                    basic_padding_def_ids.append(self._register_card_cfg(bcfg))

        return p_items_ir, pad_min_cards, pad_item_id, basic_padding_def_ids

    def _compile_p_item_probes(self) -> Dict[str, Any]:
        items = list(self.config.p_items or ())
        item_ids = {int(it.item_id) for it in items}
        stage_items = [it for it in items if str(it.mode or "stage") == "stage"]

        ume_stick_items = [
            {"item_id": int(it.item_id), "max_triggers": int(it.max_triggers if it.max_triggers is not None else 3)}
            for it in stage_items
            if int(getattr(it, "trigger_every_n_turns_eot", 0) or 0) > 0
        ]
        mot_engine_items = [
            {
                "item_id": int(it.item_id),
                "every_n": int(getattr(it, "trigger_every_n_direct_mot", 0) or 0),
                "max_triggers": int(it.max_triggers if it.max_triggers is not None else 2),
            }
            for it in stage_items
            if int(getattr(it, "trigger_every_n_direct_mot", 0) or 0) > 0
        ]
        temari_rem_eq_items = [
            {"item_id": int(it.item_id), "max_triggers": int(it.max_triggers if it.max_triggers is not None else 1)}
            for it in stage_items
            if int(getattr(it, "trigger_start_of_turn_rem_eq", 0) or 0) > 0
        ]
        extra_turn_items = [
            {
                "item_id": int(it.item_id),
                "max_triggers": int(it.max_triggers if it.max_triggers is not None else 2),
                "grant_extra_turns": int(getattr(it, "grant_extra_turns", 0) or 0),
            }
            for it in stage_items
            if int(getattr(it, "grant_extra_turns", 0) or 0) > 0
        ]
        ume146_items = [
            {
                "item_id": int(it.item_id),
                "every_n": int(getattr(it, "trigger_every_n_active_cards", 0) or 0),
                "max_triggers": int(it.max_triggers if it.max_triggers is not None else 2),
            }
            for it in stage_items
            if int(getattr(it, "trigger_every_n_active_cards", 0) or 0) > 0
            and (int(getattr(it, "require_min_gi", 0) or 0) > 0 or int(getattr(it, "grant_indirect_gi", 0) or 0) > 0)
        ]
        buff_cost_proc_item_ids = [
            int(it.item_id)
            for it in stage_items
            if bool(getattr(it, "trigger_on_buff_cost_consumed", False))
        ]
        has_misuzu151 = any(
            bool(getattr(it, "trigger_on_buff_cost_consumed", False))
            and int(getattr(it, "require_min_conc", 0) or 0) >= 13
            for it in stage_items
        )
        china114_items = [
            {"item_id": int(it.item_id), "max_triggers": int(it.max_triggers if it.max_triggers is not None else 3)}
            for it in stage_items
            if int(getattr(it, "trigger_turns_remaining_lte", 0) or 0) > 0
        ]
        kotone106_items = [
            {"item_id": int(it.item_id), "max_triggers": int(it.max_triggers if it.max_triggers is not None else 1)}
            for it in stage_items
            if bool(getattr(it, "trigger_after_mental_card", False))
            and int(getattr(it, "grant_mental_double_card_effect_ttl", 0) or 0) > 0
        ]
        tsubame118_items = [
            {"item_id": int(it.item_id), "max_triggers": int(it.max_triggers if it.max_triggers is not None else 1)}
            for it in stage_items
            if int(getattr(it, "trigger_on_direct_mot_min_genki", 0) or 0) > 0
        ]
        misuzu122_items = [
            {
                "item_id": int(it.item_id),
                "min_gi": int(getattr(it, "trigger_start_of_turn_min_gi", 0) or 0),
                "max_triggers": int(it.max_triggers if it.max_triggers is not None else 1),
            }
            for it in stage_items
            if int(getattr(it, "trigger_start_of_turn_min_gi", 0) or 0) > 0
        ]
        temari113_items = [
            {"item_id": int(it.item_id), "max_triggers": int(it.max_triggers if it.max_triggers is not None else 1)}
            for it in stage_items
            if int(getattr(it, "trigger_on_nth_card_in_turn", 0) or 0) == 2
            and float(getattr(it, "grant_gi_gain_buff", 0.0) or 0.0) > 0.0
        ]
        lilja64_items = [
            {"item_id": int(it.item_id), "max_triggers": int(it.max_triggers if it.max_triggers is not None else 1)}
            for it in stage_items
            if int(getattr(it, "trigger_after_start_of_turn_min_mot", 0) or 0) > 0
        ]
        sena79_items = [
            {"item_id": int(it.item_id), "max_triggers": int(it.max_triggers if it.max_triggers is not None else 1)}
            for it in stage_items
            if int(getattr(it, "trigger_every_n_active_cards", 0) or 0) > 0
            and int(getattr(it, "require_min_mot", 0) or 0) > 0
        ]
        ume31_items = [
            {
                "item_id": int(it.item_id),
                "min_mot": int(getattr(it, "require_min_mot", 0) or 0),
                "max_triggers": int(it.max_triggers if it.max_triggers is not None else 1),
            }
            for it in stage_items
            if bool(getattr(it, "trigger_after_mental_card", False))
            and int(getattr(it, "require_min_mot", 0) or 0) > 0
        ]
        rinami57_items = [
            {
                "item_id": int(it.item_id),
                "gi_pct": float(getattr(it, "grant_gi_pct_of_genki", 0.0) or 0.0),
                "max_triggers": int(it.max_triggers if it.max_triggers is not None else 1),
            }
            for it in stage_items
            if str(getattr(it, "trigger_after_effect_card_name", "") or "").strip() == "fixedStamina"
        ]
        hiro140_items = [
            {"item_id": int(it.item_id), "max_triggers": int(it.max_triggers if it.max_triggers is not None else 3)}
            for it in stage_items
            if float(getattr(it, "trigger_on_pidol_card_min_stamina_pct", 0.0) or 0.0) > 0.0
        ]
        tsubame167_items = [
            {
                "item_id": int(it.item_id),
                "every_n": int(getattr(it, "trigger_every_n_mental_cards", 0) or 0),
                "max_triggers": int(it.max_triggers if it.max_triggers is not None else 3),
            }
            for it in stage_items
            if int(getattr(it, "trigger_every_n_mental_cards", 0) or 0) > 0
        ]

        return {
            "has_509": 509 in item_ids,
            "has_404": 404 in item_ids,
            "ume_stick_items": ume_stick_items,
            "mot_engine_items": mot_engine_items,
            "temari_rem_eq_items": temari_rem_eq_items,
            "extra_turn_items": extra_turn_items,
            "ume146_items": ume146_items,
            "buff_cost_proc_item_ids": buff_cost_proc_item_ids,
            "has_misuzu151": has_misuzu151,
            "china114_items": china114_items,
            "kotone106_items": kotone106_items,
            "tsubame118_items": tsubame118_items,
            "misuzu122_items": misuzu122_items,
            "temari113_items": temari113_items,
            "lilja64_items": lilja64_items,
            "sena79_items": sena79_items,
            "ume31_items": ume31_items,
            "rinami57_items": rinami57_items,
            "hiro140_items": hiro140_items,
            "tsubame167_items": tsubame167_items,
        }

    def _compile_codec(self) -> Dict[str, Any]:
        card_slots: List[Dict[str, Any]] = []
        drink_slots: List[Dict[str, Any]] = []
        drink_obs_idx = {did: i for i, did in enumerate(self.codec.drink_slots)}

        for spec in self.codec.specs:
            if spec.kind == "card" and spec.card_key is not None:
                cid, free_ex, exile_tr = spec.card_key
                card_slots.append({
                    "action_id": int(spec.action_id),
                    "card_id": int(cid),
                    "free_extra_use": bool(free_ex),
                    "exiles_trouble": bool(exile_tr),
                    "label": str(spec.label),
                })
            elif spec.kind == "drink" and spec.drink_id is not None:
                drink_slots.append({
                    "action_id": int(spec.action_id),
                    "obs_idx": int(drink_obs_idx[spec.drink_id]),
                    "drink_id": int(spec.drink_id),
                    "label": str(spec.label),
                })

        return {
            "num_actions": int(self.codec.num_actions),
            "num_card_slots": int(self.codec.num_card_slots),
            "num_drink_slots": int(self.codec.num_drink_slots),
            "end_turn_action_id": int(self.codec.end_turn_action_id),
            "dynamic_card_slots": [int(s) for s in self.codec.dynamic_card_slots],
            "card_slots": card_slots,
            "drink_slots": drink_slots,
        }

    @staticmethod
    def _compile_ppo_cfg(ppo_cfg: Optional[MaskablePPOConfig]) -> Optional[Dict[str, Any]]:
        if ppo_cfg is None:
            return None
        return {
            "hidden_dim": int(ppo_cfg.hidden_dim),
            "total_episodes": int(ppo_cfg.total_episodes),
            "episodes_per_update": int(ppo_cfg.episodes_per_update),
            "ppo_epochs": int(ppo_cfg.ppo_epochs),
            "minibatch_size": int(ppo_cfg.minibatch_size),
            "gamma": float(ppo_cfg.gamma),
            "gae_lambda": float(ppo_cfg.gae_lambda),
            "clip_eps": float(ppo_cfg.clip_eps),
            "lr_start": float(ppo_cfg.lr_start),
            "lr_end": float(ppo_cfg.lr_end),
            "vf_coef": float(ppo_cfg.vf_coef),
            "ent_coef_start": float(ppo_cfg.ent_coef_start),
            "ent_coef_end": float(ppo_cfg.ent_coef_end),
            "max_grad_norm": float(ppo_cfg.max_grad_norm),
            "huber_delta": float(ppo_cfg.huber_delta),
            "val_interval_updates": int(ppo_cfg.val_interval_updates),
            "val_episodes": int(ppo_cfg.val_episodes),
            "val_seed_offset": int(ppo_cfg.val_seed_offset),
            "early_stop_patience": int(ppo_cfg.early_stop_patience),
            "early_stop_min_episodes": int(ppo_cfg.early_stop_min_episodes),
            "early_stop_min_rel_delta": float(ppo_cfg.early_stop_min_rel_delta),
            "seed": int(ppo_cfg.seed),
        }

    def compile(self, ppo_cfg: Optional[MaskablePPOConfig] = None) -> Tuple[Dict[str, Any], List[str]]:
        if self.plan_raw not in self.allow_plans and self.plan_norm not in self.allow_plans:
            self._add_reason(f"unsupported_plan:{self.plan_raw or self.plan_norm}")

        initial_deck = [self._register_card_cfg(cfg) for cfg in self.config.deck]
        drink_defs, initial_drinks = self._compile_drinks()
        p_items_ir, pad_min_cards, pad_item_id, basic_padding_def_ids = self._compile_p_items()

        # Deferred dynamic card pool compilation (avoids recursion when #247 itself is in the pool)
        random_upgraded_card_pool: List[int] = []
        random_upgraded_ssr_pool: List[int] = []
        if self._needs_random_upgraded_pool:
            for rcid in self._query_random_upgraded_card_ids(("R", "SR", "SSR")):
                rcfg = self._load_card_from_db(rcid)
                if rcfg is not None:
                    random_upgraded_card_pool.append(self._register_card_cfg(rcfg))
        if self._needs_random_upgraded_ssr_pool:
            for rcid in self._query_random_upgraded_card_ids(("SSR",)):
                rcfg = self._load_card_from_db(rcid)
                if rcfg is not None:
                    random_upgraded_ssr_pool.append(self._register_card_cfg(rcfg))
        if self._needs_basic_pool and not basic_padding_def_ids:
            for bcid in self._query_basic_padding_card_ids():
                bcfg = self._load_card_from_db(bcid)
                if bcfg is not None:
                    basic_padding_def_ids.append(self._register_card_cfg(bcfg))

        codec_ir = self._compile_codec()
        features_ir = {
            "scalar_dims": int(GakumasFeatureEncoder.SCALAR_DIMS),
            "num_drink_slots": int(self.codec.num_drink_slots),
            "num_card_slots": int(self.codec.num_card_slots),
            "obs_dim": int(self.encoder.obs_dim),
            "p_item_probes": self._compile_p_item_probes(),
        }

        has_consumed_genki_engine = (
            int(getattr(self.config, "p_idol_id", 0) or 0) in (136, 138)
            or any(
                int(getattr(it, "trigger_every_n_turns_eot", 0) or 0) > 0
                or float(getattr(it, "grant_genki_pct_of_consumed", 0.0) or 0.0) > 0.0
                for it in (self.config.p_items or ())
            )
        )

        stats = self.config.idol_stats or {}
        turn_schedule = [
            {"attribute": _normalize_attr(s.attribute), "multiplier": float(s.multiplier)}
            for s in (self.config.turn_schedule or ())
        ]
        sched_attr_mults = [
            {"attribute": _normalize_attr(a), "multiplier": float(m)}
            for a, m in (self.config.turn_schedule_attr_multipliers or (("Vo", 40.0), ("Vi", 35.0), ("Da", 20.0)))
        ]
        sched_counts = [int(c) for c in (self.config.turn_schedule_counts or (6, 3, 3))]

        battle_ir = {
            "plan": self.plan_norm,
            "scenario_id": str(self.config.scenario_id or ""),
            "stage_name": str(self.config.stage_name or ""),
            "p_idol_id": int(self.config.p_idol_id or 0),
            "vocal": int(stats.get("vocal", 0) or 0),
            "dance": int(stats.get("dance", 0) or 0),
            "visual": int(stats.get("visual", 0) or 0),
            "initial_stamina": int(self.config.initial_stamina),
            "max_stamina": int(self.config.max_stamina),
            "initial_genki": int(self.config.initial_genki),
            "initial_good_impression": int(self.config.initial_good_impression),
            "initial_motivation": int(self.config.initial_motivation),
            "initial_good_condition": int(self.config.initial_good_condition),
            "initial_perfect_condition": int(self.config.initial_perfect_condition),
            "initial_concentration": int(self.config.initial_concentration),
            "initial_full_power_charge": int(self.config.initial_full_power_charge),
            "initial_score_buff": float(self.config.initial_score_buff),
            "total_turns": int(self.config.total_turns),
            "turn_schedule": turn_schedule,
            "randomize_turn_schedule": bool(self.config.randomize_turn_schedule),
            "turn_schedule_attr_multipliers": sched_attr_mults,
            "turn_schedule_counts": sched_counts,
            "skip_start_of_stage_stat_items": bool(self.config.skip_start_of_stage_stat_items),
            "has_consumed_genki_engine_idol_or_item": bool(has_consumed_genki_engine),
            "pad_deck_to_min_cards": int(pad_min_cards),
            "pad_deck_p_item_id": pad_item_id,
            "basic_padding_def_ids": basic_padding_def_ids,
            "random_upgraded_card_pool": random_upgraded_card_pool,
            "random_upgraded_ssr_pool": random_upgraded_ssr_pool,
            "score_scale": float(self.env.score_scale),
            "finisher_play_max_turns_remaining": int(self.env.finisher_play_max_turns_remaining),
            "prune_dominated_free_actions": bool(self.env.prune_dominated_free_actions),
            "motivation_cost_weight": float(self.env.motivation_cost_weight),
            "kimegao_play_max_turns_remaining": int(LogicBattleRules.KIMEGAO_PLAY_MAX_TURNS_REMAINING),
            "senobi_play_min_turns_remaining": int(LogicBattleRules.SENOBI_PLAY_MIN_TURNS_REMAINING),
            "senobi_play_max_turns_remaining": int(LogicBattleRules.SENOBI_PLAY_MAX_TURNS_REMAINING),
            "card_defs": [c for c in self._card_defs if c is not None],
            "initial_deck": initial_deck,
            "drink_defs": drink_defs,
            "initial_drinks": initial_drinks,
            "p_items": p_items_ir,
        }

        ir_dict: Dict[str, Any] = {
            "ir_version": IR_VERSION,
            "battle": battle_ir,
            "codec": codec_ir,
            "features": features_ir,
            "ppo": self._compile_ppo_cfg(ppo_cfg),
        }
        return ir_dict, list(self.reasons)


def check_rust_support(
    env: GakumasBattleEnv,
    *,
    allow_plans: Optional[Iterable[str]] = None,
) -> Tuple[bool, List[str]]:
    """Inspect ``env`` and return ``(supported, unsupported_reasons)`` for IR v1."""
    compiler = _IRCompiler(env, allow_plans=allow_plans)
    _, reasons = compiler.compile(ppo_cfg=None)
    return (len(reasons) == 0), reasons


def compile_env_to_ir_dict(
    env: GakumasBattleEnv,
    ppo_cfg: Optional[MaskablePPOConfig] = None,
    *,
    strict: bool = False,
    allow_plans: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Compile a live ``GakumasBattleEnv`` (+ optional ``MaskablePPOConfig``) to IR v1 dict."""
    compiler = _IRCompiler(env, allow_plans=allow_plans)
    ir_dict, reasons = compiler.compile(ppo_cfg=ppo_cfg)
    if strict and reasons:
        raise ValueError(f"Unsupported features for Rust IR v{IR_VERSION}: {', '.join(reasons)}")
    return ir_dict, reasons


def compile_env_to_ir_json(
    env: GakumasBattleEnv,
    ppo_cfg: Optional[MaskablePPOConfig] = None,
    *,
    strict: bool = True,
    allow_plans: Optional[Iterable[str]] = None,
) -> str:
    """Compile a live ``GakumasBattleEnv`` (+ optional ``MaskablePPOConfig``) to compact JSON."""
    ir_dict, _ = compile_env_to_ir_dict(env, ppo_cfg=ppo_cfg, strict=strict, allow_plans=allow_plans)
    return json.dumps(ir_dict, separators=(",", ":"), ensure_ascii=False)


def compile_battle_config_to_ir_json(
    config: BattleConfig,
    db: Optional[GakumasDB] = None,
    *,
    ppo_cfg: Optional[MaskablePPOConfig] = None,
    score_scale: float = 1_000_000.0,
    prune_dominated_free_actions: bool = True,
    motivation_cost_weight: float = 0.0,
    finisher_play_max_turns_remaining: int = 2,
    include_basic_padding: Optional[bool] = None,
    strict: bool = True,
    allow_plans: Optional[Iterable[str]] = None,
) -> str:
    """Convenience helper compiling a ``BattleConfig`` directly to IR v1 JSON."""
    with GakumasBattleEnv(
        config,
        db=db,
        score_scale=score_scale,
        prune_dominated_free_actions=prune_dominated_free_actions,
        motivation_cost_weight=motivation_cost_weight,
        finisher_play_max_turns_remaining=finisher_play_max_turns_remaining,
        include_basic_padding=include_basic_padding,
    ) as env:
        return compile_env_to_ir_json(env, ppo_cfg=ppo_cfg, strict=strict, allow_plans=allow_plans)


def extract_deterministic_reset_args(
    env: GakumasBattleEnv,
    ir_dict: Dict[str, Any],
) -> Tuple[List[int], List[Tuple[str, float]]]:
    """Extract ``(draw_pile_def_ids, turn_schedule)`` from a freshly reset ``GakumasBattleEnv``.

    Suitable for passing directly to ``RustBattleEnv.reset_deterministic(...)`` so Python
    and Rust start from identical post-shuffle deck order and turn schedule for 1:1 parity tests.
    """
    sim = env.sim
    if sim is None:
        raise RuntimeError("env.reset() must be called before extract_deterministic_reset_args()")

    card_defs = ir_dict["battle"]["card_defs"]
    lookup: Dict[Tuple[Any, ...], int] = {}
    for cdef in card_defs:
        sig = (
            int(cdef["card_id"]),
            bool(cdef["force_initial_hand"]),
            bool(cdef["exiles_trouble_on_play"]),
            bool(cdef["free_extra_use_first_play"]),
            int(cdef["memory_extra_use_limit"]),
            int(cdef["memory_draw_on_play"]),
        )
        lookup.setdefault(sig, int(cdef["def_id"]))
    fallback_by_cid: Dict[int, int] = {}
    for cdef in card_defs:
        fallback_by_cid.setdefault(int(cdef["card_id"]), int(cdef["def_id"]))

    battle_ir = ir_dict["battle"]
    init_deck_len = len(battle_ir.get("initial_deck") or env.config.deck)
    pad_min = int(battle_ir.get("pad_deck_to_min_cards", 0) or 0)
    pad_pid = battle_ir.get("pad_deck_p_item_id")
    pad_triggered = (
        pad_min > init_deck_len
        and pad_pid is not None
        and int(sim.p_item_trigger_counts.get(int(pad_pid), 0) or 0) > 0
    )
    pre_stage_count = max(init_deck_len, pad_min) if pad_triggered else init_deck_len

    # Exclude cards spawned during startOfStage/afterStartOfStage/afterStartOfTurn (uid > pre_stage_count),
    # because RustBattleEnv.reset_deterministic re-runs those phases on top of draw_pile_def_ids.
    pre_draw_cards = [
        inst
        for inst in (list(sim.hand) + list(sim.draw_pile))
        if int(inst.uid) <= pre_stage_count
    ]
    def_ids: List[int] = []
    for inst in pre_draw_cards:
        cfg = inst.cfg
        mem_lim = int(
            getattr(cfg, "memory_extra_use_limit", 0)
            or (1 if cfg.free_extra_use_first_play else 0)
        )
        sig = (
            int(cfg.card_id),
            bool(cfg.force_initial_hand),
            bool(cfg.exiles_trouble_on_play),
            bool(cfg.free_extra_use_first_play),
            mem_lim,
            int(cfg.memory_draw_on_play),
        )
        did = lookup.get(sig)
        if did is None:
            did = fallback_by_cid.get(int(cfg.card_id))
        if did is None:
            raise KeyError(f"Card #{cfg.card_id} ({cfg.name}) not found in compiled IR card_defs")
        def_ids.append(did)

    schedule = [(_normalize_attr(s.attribute), float(s.multiplier)) for s in sim.turn_schedule]
    return def_ids, schedule


class _SimEnvShim:
    """Lightweight ``GakumasBattleEnv``-compatible view over ``(sim, codec, encoder)``."""

    def __init__(
        self,
        sim: HeadlessBattleSimulator,
        codec: GakumasActionCodec,
        encoder: GakumasFeatureEncoder,
        *,
        score_scale: float = 1_000_000.0,
        prune_dominated_free_actions: bool = True,
        motivation_cost_weight: float = 0.0,
    ) -> None:
        self.config = sim.config
        self.db = sim.db
        self.codec = codec
        self.encoder = encoder
        self.score_scale = float(score_scale)
        self.finisher_play_max_turns_remaining = int(
            getattr(codec, "finisher_play_max_turns_remaining", 2)
        )
        self.prune_dominated_free_actions = bool(prune_dominated_free_actions)
        self.motivation_cost_weight = float(motivation_cost_weight)


def compile_sim_to_ir_dict(
    sim: HeadlessBattleSimulator,
    codec: GakumasActionCodec,
    encoder: GakumasFeatureEncoder,
    *,
    score_scale: float = 1_000_000.0,
    prune_dominated_free_actions: bool = True,
    strict: bool = False,
    allow_plans: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Compile a live ``(HeadlessBattleSimulator, codec, encoder)`` directly to IR v1 dict."""
    shim = _SimEnvShim(
        sim,
        codec,
        encoder,
        score_scale=score_scale,
        prune_dominated_free_actions=prune_dominated_free_actions,
    )
    compiler = _IRCompiler(shim, allow_plans=allow_plans)  # type: ignore[arg-type]
    ir_dict, reasons = compiler.compile(ppo_cfg=None)
    if strict and reasons:
        raise ValueError(f"Unsupported features for Rust IR v{IR_VERSION}: {', '.join(reasons)}")
    return ir_dict, reasons


def serialize_ismcts_config(cfg: Any) -> Dict[str, Any]:
    """Serialize an ``ISMCTSConfig`` instance into ``ISMCTSConfigIR`` JSON-compatible dict."""
    return {
        "num_simulations": int(getattr(cfg, "num_simulations", 64)),
        "c_puct": float(getattr(cfg, "c_puct", 1.25)),
        "value_weight": float(getattr(cfg, "value_weight", 0.35)),
        "rollout_depth": int(getattr(cfg, "rollout_depth", 0)),
        "rollout_temperature": float(getattr(cfg, "rollout_temperature", 0.0)),
        "score_scale": float(getattr(cfg, "score_scale", 1_000_000.0)),
        "max_steps_per_rollout": int(getattr(cfg, "max_steps_per_rollout", 200)),
        "prune_dominated_free_actions": bool(getattr(cfg, "prune_dominated_free_actions", True)),
        "free_action_prior_floor": float(getattr(cfg, "free_action_prior_floor", 0.40)),
        "memory_exile_prior_floor": float(getattr(cfg, "memory_exile_prior_floor", 0.22)),
        "early_trouble_exile_max_turn": int(getattr(cfg, "early_trouble_exile_max_turn", 5)),
        "early_trouble_exile_prior_floor": float(getattr(cfg, "early_trouble_exile_prior_floor", 0.34)),
        "early_trouble_exile_prior_mult": float(getattr(cfg, "early_trouble_exile_prior_mult", 1.6)),
        "early_trouble_exile_q_bonus": float(getattr(cfg, "early_trouble_exile_q_bonus", 0.03)),
        "kimegao_combo_prior_floor": float(getattr(cfg, "kimegao_combo_prior_floor", 0.45)),
    }


def _card_ir_match_sig(cdef: Dict[str, Any]) -> Tuple[Any, ...]:
    """Fast lookup signature for matching a ``CardConfig`` against compiled ``CardIR`` entries."""
    return (
        int(cdef["card_id"]),
        bool(cdef.get("force_initial_hand", False)),
        bool(cdef.get("exiles_trouble_on_play", False)),
        bool(cdef.get("free_extra_use_first_play", False)),
        int(cdef.get("memory_extra_use_limit", 0)),
        int(cdef.get("memory_draw_on_play", 0)),
        int(cdef["limit_count"]) if cdef.get("limit_count") is not None else None,
        int(cdef.get("slot_id", -1)),
    )


def _card_cfg_match_sig(cfg: CardConfig, codec: GakumasActionCodec) -> Tuple[Any, ...]:
    mem_lim = int(
        getattr(cfg, "memory_extra_use_limit", 0)
        or (1 if cfg.free_extra_use_first_play else 0)
    )
    return (
        int(cfg.card_id),
        bool(cfg.force_initial_hand),
        bool(cfg.exiles_trouble_on_play),
        bool(cfg.free_extra_use_first_play),
        mem_lim,
        int(cfg.memory_draw_on_play),
        int(cfg.limit_count) if cfg.limit_count is not None else None,
        int(codec.card_slot_index(cfg)),
    )


def _card_ir_body_key(cdef: Dict[str, Any]) -> str:
    """Canonical JSON body comparison key (ignoring ``def_id`` and ``upgraded_def_id``)."""
    cmp_dict = {
        k: v
        for k, v in cdef.items()
        if k not in ("def_id", "upgraded_def_id")
    }
    return json.dumps(cmp_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def serialize_sim_state_snapshot(
    sim: HeadlessBattleSimulator,
    codec: GakumasActionCodec,
    ir_dict: Dict[str, Any],
    *,
    allow_plans: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Serialize a live mid-battle ``HeadlessBattleSimulator`` into ``SimStateSnapshotIR``.

    Returns ``(snapshot_dict, fallback_reasons)``. When ``fallback_reasons`` is empty,
    ``snapshot_dict`` is guaranteed to deserialize cleanly into Rust ``SimStateSnapshotIR``
    and reconstruct an exact 1:1 ``BattleSim`` via ``BattleSim::from_state_snapshot``.

    Hardcoded stage P-item trigger rule:
    - Python keeps hardcoded stage P-items outside ``sim.triggers`` (tracking counts in
      ``sim.p_item_trigger_counts``, ``sim.p_item_*_counters``, and ``sim.p_item_milestones_fired``).
    - This serializer merges Python's hardcoded ``p_item_*_counters[item_id]`` into
      ``card_effect_counters[-item_id]`` and serializes ONLY ``sim.triggers`` (non-hardcoded
      triggers). Rust ``BattleSim::from_state_snapshot`` reconstructs hardcoded stage P-item
      triggers from ``ir.battle.p_items`` and appends ``snapshot.triggers``.
    """
    reasons: List[str] = []
    reason_set: Set[str] = set()

    def _add_reason(msg: str) -> None:
        if msg not in reason_set:
            reason_set.add(msg)
            reasons.append(msg)

    allowed = (
        {str(p).strip().lower() for p in allow_plans}
        if allow_plans is not None
        else set(DEFAULT_SUPPORTED_PLANS)
    )
    plan_raw = str(getattr(sim.config, "plan", "logic") or "logic").strip().lower()
    plan_norm = _normalize_plan(plan_raw)
    if plan_raw not in allowed and plan_norm not in allowed:
        _add_reason(f"unsupported_plan:{plan_raw or plan_norm}")

    battle_ir = ir_dict.get("battle") or {}
    base_card_defs: List[Dict[str, Any]] = list(battle_ir.get("card_defs") or ())
    base_card_count = len(base_card_defs)
    extra_card_defs: List[Dict[str, Any]] = []

    # Index existing CardIRs for O(1) resolution
    sig_to_defs: Dict[Tuple[Any, ...], List[int]] = {}
    body_key_to_def_id: Dict[str, int] = {}
    for cdef in base_card_defs:
        did = int(cdef["def_id"])
        sig_to_defs.setdefault(_card_ir_match_sig(cdef), []).append(did)
    # Build body keys lazily only if needed for customized/duplicate cards
    body_index_built = False

    def _ensure_body_index() -> None:
        nonlocal body_index_built
        if body_index_built:
            return
        for cdef in base_card_defs:
            body_key_to_def_id.setdefault(_card_ir_body_key(cdef), int(cdef["def_id"]))
        body_index_built = True

    adhoc_compiler: Optional[_IRCompiler] = None
    adhoc_dedup_cache: Dict[Tuple[Any, ...], int] = {}

    def _get_adhoc_compiler() -> _IRCompiler:
        nonlocal adhoc_compiler
        if adhoc_compiler is None:
            enc_stub = GakumasFeatureEncoder(codec)
            shim = _SimEnvShim(sim, codec, enc_stub)
            adhoc_compiler = _IRCompiler(shim, allow_plans=allow_plans)  # type: ignore[arg-type]
            # Seed _card_defs with placeholders for indices 0 .. base_card_count - 1 so any
            # newly registered card receives def_id = base_card_count + len(extra_card_defs).
            adhoc_compiler._card_defs = list(base_card_defs)
            adhoc_compiler._card_cfgs_by_def_id = [None] * base_card_count  # type: ignore[list-item]
            # Pre-seed _card_key_to_def_id for existing deck cards when matching
            for d_cfg in sim.config.deck:
                d_sig = _card_cfg_match_sig(d_cfg, codec)
                cands = sig_to_defs.get(d_sig)
                if cands and len(cands) == 1 and not d_cfg.customizations and not d_cfg.custom_modifiers:
                    adhoc_compiler._card_key_to_def_id.setdefault(_card_dedup_key(d_cfg), cands[0])
        return adhoc_compiler

    def _sync_extra_card_defs() -> None:
        if adhoc_compiler is None:
            return
        for r in adhoc_compiler.reasons:
            _add_reason(r)
        while len(extra_card_defs) < len(adhoc_compiler._card_defs) - base_card_count:
            idx = base_card_count + len(extra_card_defs)
            cdef = adhoc_compiler._card_defs[idx]
            if cdef is not None:
                extra_card_defs.append(cdef)
                sig_to_defs.setdefault(_card_ir_match_sig(cdef), []).append(idx)
                if body_index_built:
                    body_key_to_def_id.setdefault(_card_ir_body_key(cdef), idx)
            else:
                break

    def _resolve_card_def_id(cfg: CardConfig) -> int:
        has_custom = bool(cfg.customizations or cfg.custom_modifiers)
        sig = _card_cfg_match_sig(cfg, codec)
        cands = sig_to_defs.get(sig)
        if cands and len(cands) == 1 and not has_custom:
            return cands[0]

        dedup_k = _card_dedup_key(cfg)
        cached = adhoc_dedup_cache.get(dedup_k)
        if cached is not None:
            return cached

        comp = _get_adhoc_compiler()
        _ensure_body_index()
        # Compile into a temporary def_id to check if an identical CardIR already exists
        if cands:
            temp_ir = comp._compile_card(cfg, 0)
            bkey = _card_ir_body_key(temp_ir)
            existing_did = body_key_to_def_id.get(bkey)
            if existing_did is not None:
                adhoc_dedup_cache[dedup_k] = existing_did
                _sync_extra_card_defs()
                return existing_did

        new_did = comp._register_card_cfg(cfg)
        _sync_extra_card_defs()
        adhoc_dedup_cache[dedup_k] = new_did
        return new_did

    # Collect all CardInstances referenced anywhere in simulator state
    all_inst_by_uid: Dict[int, Any] = {}
    for uid_k, inst_v in (getattr(sim, "_all_instances", None) or {}).items():
        all_inst_by_uid[int(inst_v.uid)] = inst_v
    for zone_list in (sim.hand, sim.draw_pile, sim.discard_pile, sim.exhaust_pile):
        for inst_v in zone_list:
            all_inst_by_uid.setdefault(int(inst_v.uid), inst_v)
    for opt_inst in (sim.used_card, sim.last_used_card, sim.moved_card):
        if opt_inst is not None:
            all_inst_by_uid.setdefault(int(opt_inst.uid), opt_inst)

    sorted_uids = sorted(all_inst_by_uid.keys())
    is_dense_1based = (
        len(sorted_uids) == 0
        or (sorted_uids[0] == 1 and sorted_uids[-1] == len(sorted_uids))
    )
    uid_map: Optional[Dict[int, int]] = None
    if not is_dense_1based:
        uid_map = {old_u: i + 1 for i, old_u in enumerate(sorted_uids)}

    def _map_uid(u: int) -> int:
        if uid_map is None or u <= 0:
            return int(u)
        return int(uid_map.get(int(u), int(u)))

    instances_ir: List[Dict[str, Any]] = []
    for old_u in sorted_uids:
        inst = all_inst_by_uid[old_u]
        def_id = _resolve_card_def_id(inst.cfg)
        growth_out = {
            str(gk): float(gv)
            for gk, gv in (getattr(inst, "growth", None) or {}).items()
            if float(gv) != 0.0
        }
        instances_ir.append({
            "uid": _map_uid(old_u),
            "def_id": int(def_id),
            "growth": growth_out,
        })

    # Drinks resolution
    drink_defs_ir: List[Dict[str, Any]] = list(battle_ir.get("drink_defs") or ())
    drink_exact_map: Dict[Tuple[int, str, str], int] = {}
    drink_id_map: Dict[int, int] = {}
    for ddef in drink_defs_ir:
        ddid = int(ddef["def_id"])
        drink_exact_map.setdefault((int(ddef["drink_id"]), str(ddef["name"]), str(ddef["rarity"])), ddid)
        drink_id_map.setdefault(int(ddef["drink_id"]), ddid)

    available_drinks_ir: List[int] = []
    for dr in sim.available_drinks:
        d_idx = drink_exact_map.get((int(dr.drink_id), str(dr.name), str(dr.rarity)))
        if d_idx is None:
            d_idx = drink_id_map.get(int(dr.drink_id))
        if d_idx is None:
            _add_reason(f"unresolved_runtime_drink:{dr.drink_id}:{dr.name}")
        else:
            available_drinks_ir.append(int(d_idx))

    # Buffs & fresh_turn_stat_buffs
    buffs_ir: Dict[str, int] = {}
    for bk in SUPPORTED_BUFF_KEYS:
        buffs_ir[bk] = int(sim.buffs.get(bk, 0) or 0)
    for bk, bv in sim.buffs.items():
        if bk not in SUPPORTED_BUFF_KEYS and int(bv or 0) != 0:
            _add_reason(f"unsupported_runtime_buff:{bk}")
    fresh_buffs_ir = sorted(
        str(k) for k in (getattr(sim, "fresh_turn_stat_buffs", None) or ()) if k in SUPPORTED_BUFF_KEYS
    )

    # Counters: copy sim.card_effect_counters and merge Python's hardcoded P-item counters
    # into -item_id keys so Rust hardcoded P-item triggers (#509/#445/#459/#520/#393) match 1:1.
    card_effect_counters_ir: Dict[str, int] = {
        str(_map_uid(int(k))): int(v) for k, v in (sim.card_effect_counters or {}).items()
    }
    card_turn_counters_ir: Dict[str, int] = {
        str(_map_uid(int(k))): int(v) for k, v in (sim.card_turn_counters or {}).items()
    }
    hardcoded_counter_dicts = (
        getattr(sim, "p_item_gi_counters", None) or {},
        getattr(sim, "p_item_mot_counters", None) or {},
        getattr(sim, "p_item_active_gi_counters", None) or {},
        getattr(sim, "p_item_sense_gc_counters", None) or {},
        getattr(sim, "p_item_mental_conc_counters", None) or {},
        getattr(sim, "p_item_effect_card_counters", None) or {},
    )
    for it in sim.config.p_items or ():
        if str(it.mode or "stage") != "stage":
            continue
        if _p_item_uses_hardcoded_handler(it):
            iid = int(it.item_id)
            ckey_s = str(-iid)
            best_c = int(card_effect_counters_ir.get(ckey_s, 0))
            for cdict in hardcoded_counter_dicts:
                v = int(cdict.get(iid, 0) or 0)
                if v > best_c:
                    best_c = v
            if best_c != 0 or ckey_s in card_effect_counters_ir:
                card_effect_counters_ir[ckey_s] = best_c

    p_item_trigger_counts_ir = {
        str(int(k)): int(v) for k, v in (sim.p_item_trigger_counts or {}).items()
    }
    p_item_max_triggers_ir = {
        str(int(it.item_id)): (int(it.max_triggers) if it.max_triggers is not None else None)
        for it in (sim.config.p_items or ())
    }
    p_item_milestones_ir = [
        [int(iid), int(t_el)]
        for iid, t_el in sorted(getattr(sim, "p_item_milestones_fired", None) or ())
    ]

    # Non-hardcoded active triggers from sim.triggers
    triggers_ir: List[Dict[str, Any]] = []
    if sim.triggers:
        comp = _get_adhoc_compiler()
        for t_idx, tr in enumerate(sim.triggers):
            phase_s = str(tr.phase or "")
            if phase_s not in SUPPORTED_PHASES:
                _add_reason(f"unsupported_runtime_trigger_phase:{phase_s}")
                continue
            raw_blk = {
                "phase": phase_s,
                "conditions": list(tr.conditions or ()),
                "actions": list(tr.actions or ()),
                "effects": list(tr.effects or ()),
                "limit": tr.limit,
                "ttl": tr.ttl,
                "delay": tr.delay,
                "group": int(getattr(tr, "group", 0) or 0),
            }
            has_pid = tr.p_item_id is not None
            compiled_blk = comp._compile_block(
                raw_blk,
                f"runtime_trigger[{t_idx}]",
                counts_as_p_item_trigger=has_pid,
                counts_in_dsl_rem_obs=has_pid,
                is_hardcoded_p_item_priority=False,
            )
            _sync_extra_card_defs()
            raw_owner = int(tr.owner_uid)
            raw_ckey = int(tr.counter_key) if tr.counter_key is not None else raw_owner
            triggers_ir.append({
                "owner_uid": _map_uid(raw_owner),
                "counter_key": _map_uid(raw_ckey),
                "p_item_id": int(tr.p_item_id) if tr.p_item_id is not None else None,
                "phase": phase_s,
                "limit": int(tr.limit) if tr.limit is not None else None,
                "ttl": int(tr.ttl) if tr.ttl is not None else None,
                "delay": int(tr.delay) if tr.delay is not None else None,
                "group": int(getattr(tr, "group", 0) or 0),
                "triggers_count": int(tr.triggers_count),
                "is_passive_card_effect": bool(tr.is_passive_card_effect),
                "is_card_reservation": bool(tr.is_card_reservation),
                "grants_double_card_effect": bool(tr.grants_double_card_effect),
                "counts_in_dsl_rem_obs": bool(has_pid),
                "is_hardcoded_p_item_priority": False,
                "block": compiled_blk,
            })

    _sync_extra_card_defs()

    def _ser_timed_f(lst: Sequence[Tuple[Any, Any, Any]]) -> List[List[Any]]:
        return [[float(a), int(t), bool(f)] for a, t, f in (lst or ())]

    def _ser_timed_i(lst: Sequence[Tuple[Any, Any, Any]]) -> List[List[Any]]:
        return [[int(a), int(t), bool(f)] for a, t, f in (lst or ())]

    turn_schedule_ir = [
        {"attribute": _normalize_attr(s.attribute), "multiplier": float(s.multiplier)}
        for s in (sim.turn_schedule or ())
    ]

    snapshot: Dict[str, Any] = {
        "turn": int(sim.turn),
        "turns_elapsed": int(sim.turns_elapsed),
        "turns_remaining": int(sim.turns_remaining),
        "card_uses_remaining": int(sim.card_uses_remaining),
        "stamina": int(sim.stamina),
        "max_stamina": int(sim.max_stamina),
        "genki": int(sim.genki),
        "score": int(sim.score),
        "consumed_genki": int(sim.consumed_genki),
        "consumed_stamina": int(sim.consumed_stamina),
        "consumed_good_impression_turns": int(sim.consumed_good_impression_turns),
        "extra_turns_granted": int(getattr(sim, "extra_turns_granted", 0) or 0),
        "buffs": buffs_ir,
        "fresh_turn_stat_buffs": fresh_buffs_ir,
        "in_unfresh_phase": bool(getattr(sim, "in_unfresh_phase", True)),
        "perm_gi_effect_buff": float(sim.perm_gi_effect_buff),
        "perm_score_buff": float(sim.perm_score_buff),
        "concentration_multiplier": float(sim.concentration_multiplier),
        "good_condition_multiplier": float(sim.good_condition_multiplier),
        "motivation_multiplier": float(sim.motivation_multiplier),
        "perm_conc_effect_buff": float(sim.perm_conc_effect_buff),
        "perm_gc_gain_buff": float(sim.perm_gc_gain_buff),
        "perm_conc_gain_buff": float(sim.perm_conc_gain_buff),
        "timed_gi_effect_buffs": _ser_timed_f(sim.timed_gi_effect_buffs),
        "timed_gi_gain_buffs": _ser_timed_f(sim.timed_gi_gain_buffs),
        "timed_score_buffs": _ser_timed_f(sim.timed_score_buffs),
        "timed_extra_gi_eot": _ser_timed_i(sim.timed_extra_gi_eot),
        "timed_conc_effect_buffs": _ser_timed_f(sim.timed_conc_effect_buffs),
        "timed_gc_gain_buffs": _ser_timed_f(sim.timed_gc_gain_buffs),
        "timed_gc_addition_buffs": _ser_timed_i(sim.timed_gc_addition_buffs),
        "timed_conc_gain_buffs": _ser_timed_f(sim.timed_conc_gain_buffs),
        "timed_conc_addition_buffs": _ser_timed_i(sim.timed_conc_addition_buffs),
        "timed_mot_addition_buffs": _ser_timed_i(sim.timed_mot_addition_buffs),
        "timed_mot_gain_buffs": _ser_timed_f(sim.timed_mot_gain_buffs),
        "timed_score_debuffs": _ser_timed_f(sim.timed_score_debuffs),
        "metamorphosis": str(getattr(sim, "metamorphosis", "none") or "none"),
        "good_condition_turns_delta": int(sim.good_condition_turns_delta),
        "concentration_delta": int(sim.concentration_delta),
        "good_impression_turns_delta": int(sim.good_impression_turns_delta),
        "motivation_delta": int(sim.motivation_delta),
        "genki_delta": int(sim.genki_delta),
        "stamina_delta": int(sim.stamina_delta),
        "double_card_effect_cards": int(sim.double_card_effect_cards),
        "turn_cards_used": int(sim.turn_cards_used),
        "cards_used": int(sim.cards_used),
        "active_cards_used": int(sim.active_cards_used),
        "p_item_trigger_counts": p_item_trigger_counts_ir,
        "p_item_max_triggers": p_item_max_triggers_ir,
        "p_item_milestones_fired": p_item_milestones_ir,
        "memory_extra_used_uids": sorted(_map_uid(int(u)) for u in (sim.memory_extra_used_uids or ())),
        "memory_exile_used_uids": sorted(_map_uid(int(u)) for u in (sim.memory_exile_used_uids or ())),
        "memory_extra_used_base_ids": sorted(int(b) for b in (sim.memory_extra_used_base_ids or ())),
        "memory_extra_use_counts": {str(int(k)): int(v) for k, v in (sim.memory_extra_use_counts or {}).items()},
        "memory_exile_used_base_ids": sorted(int(b) for b in (sim.memory_exile_used_base_ids or ())),
        "card_effect_counters": card_effect_counters_ir,
        "card_turn_counters": card_turn_counters_ir,
        "next_counter_key": int(getattr(sim, "_next_counter_key", -100000)),
        "has_any_motivation_card": bool(getattr(sim, "_has_any_motivation_card", False)),
        "instances": instances_ir,
        "hand": [_map_uid(int(c.uid)) for c in sim.hand],
        "draw_pile": [_map_uid(int(c.uid)) for c in sim.draw_pile],
        "pinned_top_deck_count": int(getattr(sim, "pinned_top_deck_count", 0) or 0),
        "discard_pile": [_map_uid(int(c.uid)) for c in sim.discard_pile],
        "exhaust_pile": [_map_uid(int(c.uid)) for c in sim.exhaust_pile],
        "used_card": _map_uid(int(sim.used_card.uid)) if sim.used_card is not None else None,
        "last_used_card": _map_uid(int(sim.last_used_card.uid)) if sim.last_used_card is not None else None,
        "moved_card": _map_uid(int(sim.moved_card.uid)) if sim.moved_card is not None else None,
        "available_drinks": available_drinks_ir,
        "triggers": triggers_ir,
        "reshuffle_count": int(sim.reshuffle_count),
        "turn_schedule": turn_schedule_ir,
        "extra_card_defs": extra_card_defs,
    }
    return snapshot, reasons


def serialize_sim_state_snapshot_json(
    sim: HeadlessBattleSimulator,
    codec: GakumasActionCodec,
    ir_dict: Dict[str, Any],
    *,
    strict: bool = True,
    allow_plans: Optional[Iterable[str]] = None,
) -> str:
    """Serialize ``sim`` to compact ``SimStateSnapshotIR`` JSON."""
    snap, reasons = serialize_sim_state_snapshot(sim, codec, ir_dict, allow_plans=allow_plans)
    if strict and reasons:
        raise ValueError(f"Unsupported runtime state for Rust IR v{IR_VERSION}: {', '.join(reasons)}")
    return json.dumps(snap, separators=(",", ":"), ensure_ascii=False)
