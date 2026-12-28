"""Generic recursive-descent P-item DSL parser and Sense/Logic P-item specifications."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from demo.sim.battle_simulator import PItemConfig


_PHASE_BRACKET_MAP: Dict[Tuple[str, str], str] = {
    ("cardUsed", "active"): "activeCardUsed",
    ("cardUsed", "mental"): "mentalCardUsed",
    ("afterCardUsed", "active"): "afterActiveCardUsed",
    ("afterCardUsed", "mental"): "afterMentalCardUsed",
}

_ASSIGN_OPS = frozenset({"+=", "-=", "*=", "/=", "="})
_CMP_OPS = frozenset({"==", "!=", "<=", ">=", "<", ">"})
_DIRECTIVE_NAMES = frozenset({"limit", "ttl", "delay", "group"})


@dataclass(frozen=True)
class _Token:
    kind: str
    value: Any
    pos: int


@dataclass
class _ParsedBody:
    seq: List[Tuple[str, Any]]
    nested_triggers: List[Dict[str, Any]]
    limit: Optional[int] = None
    ttl: Optional[int] = None
    delay: Optional[int] = None
    group: Optional[int] = None


def _tokenize(src: str) -> List[_Token]:
    tokens: List[_Token] = []
    n = len(src)
    i = 0
    two_char = {"+=", "-=", "*=", "/=", "==", "!=", "<=", ">="}
    single_ops = set("+-*/%=<>&|!")
    punct = {
        "(": "LPAREN",
        ")": "RPAREN",
        "[": "LBRACK",
        "]": "RBRACK",
        "{": "LBRACE",
        "}": "RBRACE",
        ";": "SEMI",
        ":": "COLON",
        ",": "COMMA",
    }
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit():
            start = i
            has_dot = False
            while i < n and (src[i].isdigit() or (src[i] == "." and not has_dot and i + 1 < n and src[i + 1].isdigit())):
                if src[i] == ".":
                    has_dot = True
                i += 1
            lex = src[start:i]
            val: Any = float(lex) if has_dot else int(lex)
            tokens.append(_Token("NUM", val, start))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (
                src[i].isalnum()
                or src[i] == "_"
                or (src[i] == "." and i + 1 < n and src[i + 1].isalpha())
            ):
                i += 1
            tokens.append(_Token("IDENT", src[start:i], start))
            continue
        if i + 1 < n and src[i : i + 2] in two_char:
            tokens.append(_Token("OP", src[i : i + 2], i))
            i += 2
            continue
        if ch in single_ops:
            tokens.append(_Token("OP", ch, i))
            i += 1
            continue
        if ch in punct:
            tokens.append(_Token(punct[ch], ch, i))
            i += 1
            continue
        raise ValueError(f"Unexpected character {ch!r} at pos {i} in P-item DSL: {src!r}")
    tokens.append(_Token("EOF", None, n))
    return tokens


class _PItemDSLParser:
    """Deterministic recursive-descent parser for upstream gakumas-data P-item DSL."""

    def __init__(self, tokens: List[_Token], src: str):
        self.tokens = tokens
        self.src = src
        self.idx = 0

    def _peek(self, offset: int = 0) -> _Token:
        pos = self.idx + offset
        if pos >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[pos]

    def _consume(self, kind: Optional[str] = None, value: Any = None) -> _Token:
        tok = self._peek()
        if kind is not None and tok.kind != kind:
            raise ValueError(f"Expected {kind} but got {tok.kind}({tok.value!r}) at pos {tok.pos} in {self.src!r}")
        if value is not None and tok.value != value:
            raise ValueError(f"Expected {value!r} but got {tok.value!r} at pos {tok.pos} in {self.src!r}")
        self.idx += 1
        return tok

    def parse_top_level(self) -> List[Dict[str, Any]]:
        triggers: List[Dict[str, Any]] = []
        while self._peek().kind != "EOF":
            while self._peek().kind == "SEMI":
                self._consume("SEMI")
            if self._peek().kind == "EOF":
                break
            triggers.extend(self._parse_at_trigger())
        return triggers

    def _parse_at_trigger(self) -> List[Dict[str, Any]]:
        self._consume("IDENT", "at")
        self._consume("COLON")
        phase_tok = self._consume("IDENT")
        phase = str(phase_tok.value)
        base_conds: List[Dict[str, Any]] = []
        if self._peek().kind == "LBRACK":
            self._consume("LBRACK")
            filt = self._parse_expr()
            self._consume("RBRACK")
            if filt.get("type") == "identifier":
                sub = str(filt.get("name") or "")
                phase = _PHASE_BRACKET_MAP.get((phase, sub), f"{sub}{phase[0].upper()}{phase[1:]}")
            elif filt.get("type") == "call" and filt.get("name") == "baseId" and filt.get("args"):
                base_conds.append(
                    {
                        "type": "comparison",
                        "op": "==",
                        "left": {"type": "identifier", "name": "usedCardBaseId"},
                        "right": filt["args"][0],
                    }
                )
            elif filt.get("type") == "call" and filt.get("name") == "id" and filt.get("args"):
                base_conds.append(
                    {
                        "type": "comparison",
                        "op": "==",
                        "left": {"type": "identifier", "name": "usedCardId"},
                        "right": filt["args"][0],
                    }
                )
            else:
                raise ValueError(f"Unsupported at-phase bracket filter {filt!r} in {self.src!r}")
        self._consume("LBRACE")
        body = self._parse_body()
        self._consume("RBRACE")
        return self._compile_trigger_body(phase, base_conds, body)

    def _parse_body(self) -> _ParsedBody:
        seq: List[Tuple[str, Any]] = []
        nested_triggers: List[Dict[str, Any]] = []
        limit_val: Optional[int] = None
        ttl_val: Optional[int] = None
        delay_val: Optional[int] = None
        group_val: Optional[int] = None

        while self._peek().kind != "RBRACE":
            while self._peek().kind == "SEMI":
                self._consume("SEMI")
            if self._peek().kind == "RBRACE":
                break
            tok = self._peek()
            nxt = self._peek(1)
            if tok.kind == "IDENT" and tok.value == "at" and nxt.kind == "COLON":
                nested_triggers.extend(self._parse_at_trigger())
                continue
            if tok.kind == "IDENT" and tok.value == "if" and nxt.kind == "COLON":
                self._consume("IDENT", "if")
                self._consume("COLON")
                cond = self._parse_expr()
                self._consume("LBRACE")
                inner = self._parse_body()
                self._consume("RBRACE")
                seq.append(("if", (cond, inner)))
                continue
            if tok.kind == "IDENT" and tok.value == "target" and nxt.kind == "COLON":
                self._consume("IDENT", "target")
                self._consume("COLON")
                tgt_expr = self._parse_expr()
                self._consume("LBRACE")
                inner_tgt = self._parse_body()
                self._consume("RBRACE")
                seq.append(
                    (
                        "action",
                        {
                            "type": "target_growth",
                            "targets": [tgt_expr],
                            "actions": [item[1] for item in inner_tgt.seq if item[0] == "action"],
                        },
                    )
                )
                continue
            if tok.kind == "IDENT" and tok.value in _DIRECTIVE_NAMES and nxt.kind == "COLON":
                dname = str(self._consume("IDENT").value)
                self._consume("COLON")
                dval = self._parse_signed_int()
                if dname == "limit":
                    limit_val = dval
                elif dname == "ttl":
                    ttl_val = dval
                elif dname == "delay":
                    delay_val = dval
                elif dname == "group":
                    group_val = dval
                continue
            if tok.kind == "IDENT":
                if (
                    tok.value == "effectCounter"
                    and nxt.kind == "LPAREN"
                    and self._peek(2).kind == "IDENT"
                    and self._peek(3).kind == "RPAREN"
                    and self._peek(4).kind == "OP"
                    and self._peek(4).value in _ASSIGN_OPS
                ):
                    self._consume("IDENT")
                    self._consume("LPAREN")
                    lhs_name = str(self._consume("IDENT").value)
                    self._consume("RPAREN")
                    op = str(self._consume("OP").value)
                    rhs = self._parse_expr()
                    seq.append(
                        ("action", {"type": "assignment", "lhs": "effectCounter", "lhsName": lhs_name, "op": op, "rhs": rhs})
                    )
                    continue
                if nxt.kind == "OP" and nxt.value in _ASSIGN_OPS:
                    lhs = str(self._consume("IDENT").value)
                    op = str(self._consume("OP").value)
                    rhs = self._parse_expr()
                    seq.append(("action", {"type": "assignment", "lhs": lhs, "op": op, "rhs": rhs}))
                    continue
            expr = self._parse_primary()
            if expr.get("type") not in ("call", "identifier"):
                raise ValueError(f"Unsupported statement {expr!r} at pos {tok.pos} in {self.src!r}")
            seq.append(("action", expr))

        return _ParsedBody(
            seq=seq,
            nested_triggers=nested_triggers,
            limit=limit_val,
            ttl=ttl_val,
            delay=delay_val,
            group=group_val,
        )

    def _parse_signed_int(self) -> int:
        sign = 1
        if self._peek().kind == "OP" and self._peek().value == "-":
            self._consume("OP", "-")
            sign = -1
        tok = self._consume("NUM")
        return sign * int(tok.value)

    def _compile_trigger_body(
        self,
        phase: str,
        base_conditions: List[Dict[str, Any]],
        body: _ParsedBody,
        *,
        outer_limit: Optional[int] = None,
        outer_ttl: Optional[int] = None,
        outer_delay: Optional[int] = None,
        outer_group: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        eff_limit = body.limit if body.limit is not None else outer_limit
        eff_ttl = body.ttl if body.ttl is not None else outer_ttl
        eff_delay = body.delay if body.delay is not None else outer_delay
        eff_group = body.group if body.group is not None else (outer_group if outer_group is not None else 0)

        if len(body.seq) == 1 and body.seq[0][0] == "if" and not body.nested_triggers:
            cond, inner = body.seq[0][1]
            return self._compile_trigger_body(
                phase,
                [*base_conditions, cond],
                inner,
                outer_limit=eff_limit,
                outer_ttl=eff_ttl,
                outer_delay=eff_delay,
                outer_group=eff_group,
            )

        if_indices = [i for i, item in enumerate(body.seq) if item[0] == "if"]
        if not if_indices:
            return [
                {
                    "phase": phase,
                    "conditions": list(base_conditions),
                    "actions": [item[1] for item in body.seq],
                    "effects": list(body.nested_triggers),
                    "limit": eff_limit,
                    "ttl": eff_ttl,
                    "delay": eff_delay,
                    "group": int(eff_group),
                    "counts_as_p_item_trigger": True,
                }
            ]

        first_if = if_indices[0]
        preceding_actions = [item[1] for item in body.seq[:first_if]]
        uses_effect_counter = any(
            isinstance(act, dict) and act.get("type") == "assignment" and act.get("lhs") == "effectCounter"
            for act in preceding_actions
        )
        if len(if_indices) == 1 and first_if == len(body.seq) - 1 and uses_effect_counter:
            cond2, inner2 = body.seq[first_if][1]
            first_trig = {
                "phase": phase,
                "conditions": list(base_conditions),
                "actions": preceding_actions,
                "effects": list(body.nested_triggers),
                "limit": None,
                "ttl": eff_ttl,
                "delay": eff_delay,
                "group": int(eff_group),
                "counts_as_p_item_trigger": False,
            }
            second_trigs = self._compile_trigger_body(
                phase,
                [*base_conditions, cond2],
                inner2,
                outer_limit=eff_limit,
                outer_ttl=eff_ttl,
                outer_delay=eff_delay,
                outer_group=eff_group,
            )
            return [first_trig, *second_trigs]

        inline_effects: List[Dict[str, Any]] = []
        inline_actions: List[Dict[str, Any]] = []
        for kind, val in body.seq:
            if kind == "action":
                inline_actions.append(val)
            else:
                cond_i, inner_i = val
                inline_effects.extend(self._compile_inline_if(cond_i, inner_i))
        inline_effects.extend(body.nested_triggers)
        return [
            {
                "phase": phase,
                "conditions": list(base_conditions),
                "actions": inline_actions,
                "effects": inline_effects,
                "limit": eff_limit,
                "ttl": eff_ttl,
                "delay": eff_delay,
                "group": int(eff_group),
                "counts_as_p_item_trigger": True,
            }
        ]

    def _compile_inline_if(
        self,
        cond: Dict[str, Any],
        body: _ParsedBody,
        *,
        outer_limit: Optional[int] = None,
        outer_ttl: Optional[int] = None,
        outer_delay: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        eff_limit = body.limit if body.limit is not None else outer_limit
        eff_ttl = body.ttl if body.ttl is not None else outer_ttl
        eff_delay = body.delay if body.delay is not None else outer_delay
        if len(body.seq) == 1 and body.seq[0][0] == "if" and not body.nested_triggers:
            cond2, inner2 = body.seq[0][1]
            return self._compile_inline_if(
                {"type": "binary", "op": "&", "left": cond, "right": cond2},
                inner2,
                outer_limit=eff_limit,
                outer_ttl=eff_ttl,
                outer_delay=eff_delay,
            )
        actions: List[Dict[str, Any]] = []
        effects: List[Dict[str, Any]] = []
        for kind, val in body.seq:
            if kind == "action":
                actions.append(val)
            else:
                c2, i2 = val
                effects.extend(self._compile_inline_if(c2, i2))
        effects.extend(body.nested_triggers)
        blk: Dict[str, Any] = {"conditions": [cond], "actions": actions, "effects": effects}
        if eff_limit is not None:
            blk["limit"] = eff_limit
        if eff_ttl is not None:
            blk["ttl"] = eff_ttl
        if eff_delay is not None:
            blk["delay"] = eff_delay
        return [blk]

    def _parse_expr(self) -> Dict[str, Any]:
        return self._parse_or()

    def _parse_or(self) -> Dict[str, Any]:
        left = self._parse_and()
        while self._peek().kind == "OP" and self._peek().value == "|":
            op = str(self._consume("OP").value)
            right = self._parse_and()
            left = {"type": "binary", "op": op, "left": left, "right": right}
        return left

    def _parse_and(self) -> Dict[str, Any]:
        left = self._parse_cmp()
        while self._peek().kind == "OP" and self._peek().value == "&":
            op = str(self._consume("OP").value)
            right = self._parse_cmp()
            left = {"type": "binary", "op": op, "left": left, "right": right}
        return left

    def _parse_cmp(self) -> Dict[str, Any]:
        left = self._parse_add()
        while self._peek().kind == "OP" and self._peek().value in _CMP_OPS:
            op = str(self._consume("OP").value)
            right = self._parse_add()
            left = {"type": "comparison", "op": op, "left": left, "right": right}
        return left

    def _parse_add(self) -> Dict[str, Any]:
        left = self._parse_mul()
        while self._peek().kind == "OP" and self._peek().value in ("+", "-"):
            op = str(self._consume("OP").value)
            right = self._parse_mul()
            left = {"type": "binary", "op": op, "left": left, "right": right}
        return left

    def _parse_mul(self) -> Dict[str, Any]:
        left = self._parse_unary()
        while self._peek().kind == "OP" and self._peek().value in ("*", "/", "%"):
            op = str(self._consume("OP").value)
            right = self._parse_unary()
            left = {"type": "binary", "op": op, "left": left, "right": right}
        return left

    def _parse_unary(self) -> Dict[str, Any]:
        if self._peek().kind == "OP" and self._peek().value in ("!", "-"):
            op = str(self._consume("OP").value)
            return {"type": "unary", "op": op, "operand": self._parse_unary()}
        return self._parse_primary()

    def _parse_primary(self) -> Dict[str, Any]:
        tok = self._peek()
        if tok.kind == "LPAREN":
            self._consume("LPAREN")
            expr = self._parse_expr()
            self._consume("RPAREN")
            return expr
        if tok.kind == "NUM":
            self._consume("NUM")
            return {"type": "number", "value": tok.value}
        if tok.kind == "IDENT":
            name = str(self._consume("IDENT").value)
            target: Optional[Dict[str, Any]] = None
            args: List[Dict[str, Any]] = []
            has_call = False
            if self._peek().kind == "LBRACK":
                self._consume("LBRACK")
                target = self._parse_expr()
                self._consume("RBRACK")
                has_call = True
            if self._peek().kind == "LPAREN":
                self._consume("LPAREN")
                has_call = True
                if self._peek().kind != "RPAREN":
                    args.append(self._parse_expr())
                    while self._peek().kind == "COMMA":
                        self._consume("COMMA")
                        args.append(self._parse_expr())
                self._consume("RPAREN")
            if has_call:
                return {"type": "call", "name": name, "target": target, "args": args}
            return {"type": "identifier", "name": name}
        raise ValueError(f"Unexpected token {tok.kind}({tok.value!r}) at pos {tok.pos} in {self.src!r}")


@functools.lru_cache(maxsize=256)
def parse_p_item_dsl(effects_dsl: str) -> List[Dict[str, Any]]:
    """Compile an upstream gakumas-data P-item effects DSL string into battle simulator AST blocks."""
    src = (effects_dsl or "").strip()
    if not src:
        return []
    tokens = _tokenize(src)
    return _PItemDSLParser(tokens, src).parse_top_level()


SENSE_DSL_P_ITEM_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "item_id": 534,
        "p_idol_id": 173,
        "name": "燃え上がる輝き",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:goodConditionTurns>=1 & cardHasEffect(goodConditionTurns) { effectCounter+=1; if:effectCounter%2==1 { addCardToTopOfDeck(950) } } }",
        "description": "好調状態の場合、好調効果のスキルカードを2回使用するごとに、\n皆さんを夢中に（輝）を山札の一番上に生成",
    },
    {
        "item_id": 535,
        "p_idol_id": 173,
        "name": "燃え上がる輝き+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:goodConditionTurns>=1 & cardHasEffect(goodConditionTurns) { effectCounter+=1; if:effectCounter%2==1 { addCardToTopOfDeck(950); genki+=1 } } }",
        "description": "好調状態の場合、好調効果のスキルカードを2回使用するごとに、\n皆さんを夢中に（輝）を山札の一番上に生成\n元気+1",
    },
    {
        "item_id": 528,
        "p_idol_id": 170,
        "name": "幸せの標",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:concentration>=8 { concentration+=7; fixedStamina-=1 }; limit:1 }",
        "description": "ターン開始時、集中が8以上の場合、\n集中+7\n固定体力消費1\n（レッスン内1回）",
    },
    {
        "item_id": 529,
        "p_idol_id": 170,
        "name": "幸せの標+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:concentration>=8 { concentration+=9; fixedStamina-=1 }; limit:1 }",
        "description": "ターン開始時、集中が8以上の場合、\n集中+9\n固定体力消費1\n（レッスン内1回）",
    },
    {
        "item_id": 526,
        "p_idol_id": 169,
        "name": "飛翔の標",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:turnsRemaining<=2 { score+=9; fixedStamina-=1 }; limit:2 }",
        "description": "残り2ターン以内のターン開始後、\nパラメータ+9\n固定体力消費1\n（レッスン内2回）",
    },
    {
        "item_id": 527,
        "p_idol_id": 169,
        "name": "飛翔の標+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:turnsRemaining<=3 { score+=9; fixedStamina-=1 }; limit:3 }",
        "description": "残り3ターン以内のターン開始後、\nパラメータ+9\n固定体力消費1\n（レッスン内3回）",
    },
    {
        "item_id": 500,
        "p_idol_id": 160,
        "name": "世界を魅了する姿",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:turnsRemaining<=4 { genki+=1; moveRandomToHand[removed & baseId(909)]; fixedStamina-=1; doubleBuffCostTurns+=1 }; limit:4 }",
        "description": "残り4ターン以内のターン開始後、\n元気+1\n除外にある獲物はあなた1枚を手札に移動\n固定体力消費1\n強化状態コスト増加1ターン\n（レッスン内4回）",
    },
    {
        "item_id": 501,
        "p_idol_id": 160,
        "name": "世界を魅了する姿+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:turnsRemaining<=5 { genki+=2; moveRandomToHand[removed & baseId(909)]; fixedStamina-=1; doubleBuffCostTurns+=1 }; limit:5 }",
        "description": "残り5ターン以内のターン開始後、\n元気+2\n除外にある獲物はあなた1枚を手札に移動\n固定体力消費1\n強化状態コスト増加1ターン\n（レッスン内5回）",
    },
    {
        "item_id": 493,
        "p_idol_id": 158,
        "name": "天性の才能",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:countCards[hand & baseId(23)]>=1 { score+=goodConditionTurns*0.3 } }",
        "description": "スキルカード使用後、手札の眠気が1枚以上の場合、\n好調の30%分パラメータ上昇",
    },
    {
        "item_id": 494,
        "p_idol_id": 158,
        "name": "天性の才能+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:countCards[hand & baseId(23)]>=1 { genki+=1; score+=goodConditionTurns*0.5 } }",
        "description": "スキルカード使用後、手札の眠気が1枚以上の場合、\n元気+1\n好調の50%分パラメータ上昇",
    },
    {
        "item_id": 482,
        "p_idol_id": 154,
        "name": "勇気の標",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:concentration>=13 { cardUsesRemaining+=1; concentration+=4 }; limit:1 }",
        "description": "スキルカード使用時、集中が13以上の場合、\nスキルカード使用数追加+1\n集中+4\n（レッスン内1回）",
    },
    {
        "item_id": 483,
        "p_idol_id": 154,
        "name": "勇気の標+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:concentration>=13 { cardUsesRemaining+=1; concentration+=7 }; limit:1 }",
        "description": "スキルカード使用時、集中が13以上の場合、\nスキルカード使用数追加+1\n集中+7\n（レッスン内1回）",
    },
    {
        "item_id": 478,
        "p_idol_id": 152,
        "name": "憧れの標",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterActiveCardUsed { if:goodConditionTurns>=8 { goodConditionTurns+=4; cardUsesRemaining+=1 }; limit:1 }",
        "description": "アクティブスキルカード使用後、好調が8ターン以上の場合、\n好調4ターン\nスキルカード使用数追加+1\n（レッスン内1回）",
    },
    {
        "item_id": 479,
        "p_idol_id": 152,
        "name": "憧れの標+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterActiveCardUsed { if:goodConditionTurns>=8 { goodConditionTurns+=5; cardUsesRemaining+=1; genki+=5 }; limit:1 }",
        "description": "アクティブスキルカード使用後、好調が8ターン以上の場合、\n好調5ターン\nスキルカード使用数追加+1\n元気+5\n（レッスン内1回）",
    },
    {
        "item_id": 473,
        "p_idol_id": 150,
        "name": "溶けてゆく夏",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%3==2 { genki+=3; concentration+=2 }; limit:2 }",
        "description": "3ターンごとに、\n元気+3\n集中+2\n（レッスン内2回）",
    },
    {
        "item_id": 474,
        "p_idol_id": 150,
        "name": "溶けてゆく夏+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%3==2 { genki+=5; concentration+=3 }; limit:2 }",
        "description": "3ターンごとに、\n元気+5\n集中+3\n（レッスン内2回）",
    },
    {
        "item_id": 457,
        "p_idol_id": 145,
        "name": "ふらいとライオン",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:goodConditionTurns>=6 { perfectConditionTurns+=3; halfCostTurns+=2 }; limit:1 }",
        "description": "ターン開始時、好調が6ターン以上の場合、\n絶好調3ターン\n消費体力減少2ターン\n（レッスン内1回）",
    },
    {
        "item_id": 458,
        "p_idol_id": 145,
        "name": "ふらいとライオン+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:goodConditionTurns>=6 { perfectConditionTurns+=4; halfCostTurns+=3 }; limit:1 }",
        "description": "ターン開始時、好調が6ターン以上の場合、\n絶好調4ターン\n消費体力減少3ターン\n（レッスン内1回）",
    },
    {
        "item_id": 448,
        "p_idol_id": 142,
        "name": "溢れ出る想い",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[mental] { if:goodConditionTurns>=5 { effectCounter+=1; if:effectCounter%3==2 { goodConditionTurns+=3; perfectConditionTurns+=1; limit:3 } } }",
        "description": "好調が5ターン以上の場合、メンタルスキルカード使用後3回ごとに、\n好調3ターン\n絶好調1ターン\n（レッスン内3回）",
    },
    {
        "item_id": 449,
        "p_idol_id": 142,
        "name": "溢れ出る想い+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[mental] { if:goodConditionTurns>=5 { effectCounter+=1; if:effectCounter%3==2 { goodConditionTurns+=3; perfectConditionTurns+=1; genki+=3; limit:3 } } }",
        "description": "好調が5ターン以上の場合、メンタルスキルカード使用後3回ごとに、\n好調3ターン\n絶好調1ターン\n元気+3\n（レッスン内3回）",
    },
    {
        "item_id": 425,
        "p_idol_id": 139,
        "name": "憧れ続けた輝き+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:goodConditionTurns>=6 & cardHasEffect(goodConditionTurns) { effectCounter+=1; if:effectCounter%4==3 { perfectConditionTurns+=1; cardUsesRemaining+=1; drawCard; limit:5 } } }",
        "description": "好調が6ターン以上の場合、好調効果のスキルカードを4回使用するごとに、\n絶好調1ターン\nスキルカード使用数追加+1\nスキルカードを引く\n（レッスン内5回）",
    },
    {
        "item_id": 368,
        "p_idol_id": 121,
        "name": "あの頃憧れたヒーロー",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==106 { cardUsesRemaining+=1; moveRandomToHand[removed & 640]; goodConditionTurns+=7; fixedStamina-=3 }; limit:1 }",
        "description": "演出計画使用時、スキルカード使用数追加+1\n除外にあるダークヒーローの誕生を手札に移動\n好調7ターン\n固定体力消費3\n（レッスン内1回）",
    },
    {
        "item_id": 369,
        "p_idol_id": 121,
        "name": "あの頃憧れたヒーロー+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==106 { cardUsesRemaining+=1; moveRandomToHand[removed & 640]; goodConditionTurns+=9 }; limit:1 }",
        "description": "演出計画使用時、スキルカード使用数追加+1\n除外にあるダークヒーローの誕生を手札に移動\n好調9ターン\n（レッスン内1回）",
    },
    {
        "item_id": 349,
        "p_idol_id": 115,
        "name": "水も滴る王子様",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[active] { goodConditionTurns+=concentration*0.5; concentration+=1; limit:1 }",
        "description": "アクティブスキルカード使用後、集中の50%分好調増加\n集中+1\n（レッスン内1回）",
    },
    {
        "item_id": 350,
        "p_idol_id": 115,
        "name": "水も滴る王子様+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[active] { goodConditionTurns+=concentration*0.5; concentration+=3; limit:1 }",
        "description": "アクティブスキルカード使用後、集中の50%分好調増加\n集中+3\n（レッスン内1回）",
    },
    {
        "item_id": 337,
        "p_idol_id": 111,
        "name": "フレフレあたし！",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[active] { if:perfectConditionTurns>=1 { cardUsesRemaining+=1; drawCard; fixedStamina-=1 }; limit:2 }",
        "description": "アクティブスキルカード使用後、絶好調状態の場合、スキルカード使用数追加+1\nスキルカードを引く\n固定体力消費1\n（レッスン内2回）",
    },
    {
        "item_id": 338,
        "p_idol_id": 111,
        "name": "フレフレあたし！+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[active] { if:perfectConditionTurns>=1 { cardUsesRemaining+=1; drawCard(2) }; limit:2 }",
        "description": "アクティブスキルカード使用後、絶好調状態の場合、スキルカード使用数追加+1\nスキルカードを2枚引く\n（レッスン内2回）",
    },
    {
        "item_id": 313,
        "p_idol_id": 104,
        "name": "夜闇の星",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:turnsElapsed==3 { setGoodConditionTurnsBuff(0.5,4) }; limit:1 }",
        "description": "4ターン目開始時、好調増加量増加+50%（4ターン）\n（レッスン内1回）",
    },
    {
        "item_id": 314,
        "p_idol_id": 104,
        "name": "夜闇の星+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:turnsElapsed==3 { setGoodConditionTurnsBuff(0.5,5) }; limit:1 }",
        "description": "4ターン目開始時、好調増加量増加+50%（5ターン）\n（レッスン内1回）",
    },
    {
        "item_id": 293,
        "p_idol_id": 97,
        "name": "あの日の約束",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed[active] { if:activeCardsUsed%2==1 { setConcentrationBuff(0.25,5) }; limit:2 }",
        "description": "アクティブスキルカードを2回使用するごとに、集中増加量増加+25%（5ターン）\n（レッスン内2回）",
    },
    {
        "item_id": 294,
        "p_idol_id": 97,
        "name": "あの日の約束+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed[active] { if:activeCardsUsed%2==1 { setConcentrationBuff(0.25,5) }; limit:3 }",
        "description": "アクティブスキルカードを2回使用するごとに、集中増加量増加+25%（5ターン）\n（レッスン内3回）",
    },
    {
        "item_id": 284,
        "p_idol_id": 95,
        "name": "世界を救ったマイク",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:cardHasEffect(concentration) { halfCostTurns+=2 }; limit:2 }",
        "description": "集中効果のスキルカード使用時、消費体力減少2ターン\n（レッスン内2回）",
    },
    {
        "item_id": 285,
        "p_idol_id": 95,
        "name": "世界を救ったマイク+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:cardHasEffect(concentration) { halfCostTurns+=2 }; limit:3 }",
        "description": "集中効果のスキルカード使用時、消費体力減少2ターン\n（レッスン内3回）",
    },
    {
        "item_id": 255,
        "p_idol_id": 89,
        "name": "雨上がりの女神",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { cardUsesRemaining+=1; genki+=5; addCardToTopOfDeck(23); limit:5 }",
        "description": "ターン開始後、スキルカード使用数追加+1\n元気+5\n眠気を山札の一番上に生成\n（レッスン内5回）",
    },
    {
        "item_id": 256,
        "p_idol_id": 89,
        "name": "雨上がりの女神+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { cardUsesRemaining+=1; genki+=6; addCardToTopOfDeck(23); limit:5 }",
        "description": "ターン開始後、スキルカード使用数追加+1\n元気+6\n眠気を山札の一番上に生成\n（レッスン内5回）",
    },
    {
        "item_id": 242,
        "p_idol_id": 85,
        "name": "「Pっち」",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:concentration>=8 { effectCounter+=1; if:effectCounter%2==1 { goodConditionTurns+=3; concentration-=1 } } }",
        "description": "集中が8以上の場合、スキルカードを2回使用するごとに、好調3ターン\n集中消費1",
    },
    {
        "item_id": 243,
        "p_idol_id": 85,
        "name": "「Pっち」+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:concentration>=3 { effectCounter+=1; if:effectCounter%2==1 { goodConditionTurns+=3; concentration-=1 } } }",
        "description": "集中が3以上の場合、スキルカードを2回使用するごとに、好調3ターン\n集中消費1",
    },
    {
        "item_id": 215,
        "p_idol_id": 75,
        "name": "いつか見た夢",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==28 { concentration+=1; fixedStamina-=3; at:startOfTurn { concentration+=3; limit:3 } } limit:2 }",
        "description": "準備運動使用後、集中+1\n固定体力消費3\n以降の3ターンの間、ターン開始時、集中+3\n（レッスン内2回）",
    },
    {
        "item_id": 216,
        "p_idol_id": 75,
        "name": "いつか見た夢+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==28 { concentration+=1; fixedStamina-=1; at:startOfTurn { concentration+=3; limit:3 } } limit:2 }",
        "description": "準備運動使用後、集中+1\n固定体力消費1\n以降の3ターンの間、ターン開始時、集中+3\n（レッスン内2回）",
    },
    {
        "item_id": 204,
        "p_idol_id": 70,
        "name": "いつかの小さな星",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==30 { turnsRemaining+=1; perfectConditionTurns+=2; fixedStamina-=3 }; limit:2 }",
        "description": "ファンサ使用後、ターン追加+1\n絶好調2ターン\n固定体力消費3\n（レッスン内2回）",
    },
    {
        "item_id": 205,
        "p_idol_id": 70,
        "name": "いつかの小さな星+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==30 { turnsRemaining+=1; perfectConditionTurns+=3; fixedStamina-=2 }; limit:2 }",
        "description": "ファンサ使用後、ターン追加+1\n絶好調3ターン\n固定体力消費2\n（レッスン内2回）",
    },
    {
        "item_id": 190,
        "p_idol_id": 67,
        "name": "太陽まで届ける歌声",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==32 { concentration+=1; cardUsesRemaining+=1; fixedStamina-=1 }; limit:3 }",
        "description": "勢い任せ使用後、集中+1\nスキルカード使用数追加+1\n固定体力消費1\n（レッスン内3回）",
    },
    {
        "item_id": 191,
        "p_idol_id": 67,
        "name": "太陽まで届ける歌声+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==32 { concentration+=2; cardUsesRemaining+=1; fixedStamina-=1 }; limit:3 }",
        "description": "勢い任せ使用後、集中+2\nスキルカード使用数追加+1\n固定体力消費1\n（レッスン内3回）",
    },
    {
        "item_id": 188,
        "p_idol_id": 66,
        "name": "向き合う覚悟",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==24 { goodConditionTurns+=1; cardUsesRemaining+=1; fixedStamina-=1 }; limit:3 }",
        "description": "軽い足取り使用後、好調1ターン\nスキルカード使用数追加+1\n固定体力消費1\n（レッスン内3回）",
    },
    {
        "item_id": 189,
        "p_idol_id": 66,
        "name": "向き合う覚悟+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==24 { goodConditionTurns+=2; cardUsesRemaining+=1; fixedStamina-=1 }; limit:3 }",
        "description": "軽い足取り使用後、好調2ターン\nスキルカード使用数追加+1\n固定体力消費1\n（レッスン内3回）",
    },
    {
        "item_id": 177,
        "p_idol_id": 63,
        "name": "めりくりライオン",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=2 { score+=goodConditionTurns*0.7; fixedStamina-=1 }; limit:2 }",
        "description": "残り2ターン以内のターン開始時、好調の70%分パラメータ上昇\n固定体力消費1\n（レッスン内2回）",
    },
    {
        "item_id": 178,
        "p_idol_id": 63,
        "name": "めりくりライオン+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=2 { score+=goodConditionTurns*0.7 }; limit:2 }",
        "description": "残り2ターン以内のターン開始時、好調の70%分パラメータ上昇\n（レッスン内2回）",
    },
    {
        "item_id": 162,
        "p_idol_id": 58,
        "name": "アニメイト装備",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%2==1 & goodConditionTurns>=1 { concentration+=goodConditionTurns*0.4; concentration+=1 }; limit:2 }",
        "description": "2ターンごとに、好調状態の場合、好調の40%分集中増加\n集中+1\n（レッスン内2回）",
    },
    {
        "item_id": 163,
        "p_idol_id": 58,
        "name": "アニメイト装備+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%2==1 & goodConditionTurns>=1 { concentration+=goodConditionTurns*0.5; concentration+=1; genki+=3 }; limit:2 }",
        "description": "2ターンごとに、好調状態の場合、好調の50%分集中増加\n集中+1\n元気+3\n（レッスン内2回）",
    },
    {
        "item_id": 149,
        "p_idol_id": 53,
        "name": "いたずらパペット",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed[active] { if:stamina<=maxStamina*0.5 { score+=consumedStamina*1.8; fixedStamina+=5; nullifyGenkiTurns+=2 }; limit:2 }",
        "description": "アクティブスキルカード使用時、体力が50%以下の場合、レッスン中に消費した体力の180%分パラメータ上昇\n体力回復5\n元気増加無効2ターン\n（レッスン内2回）",
    },
    {
        "item_id": 150,
        "p_idol_id": 53,
        "name": "いたずらパペット+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed[active] { if:stamina<=maxStamina*0.5 { score+=consumedStamina*2.2; fixedStamina+=6; nullifyGenkiTurns+=2 }; limit:2 }",
        "description": "アクティブスキルカード使用時、体力が50%以下の場合、レッスン中に消費した体力の220%分パラメータ上昇\n体力回復6\n元気増加無効2ターン\n（レッスン内2回）",
    },
    {
        "item_id": 143,
        "p_idol_id": 51,
        "name": "う～ら～め～し～や～",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed[active] { fixedGenki+=5; limit:2 }",
        "description": "アクティブスキルカード使用時、固定元気+5\n（レッスン内2回）",
    },
    {
        "item_id": 144,
        "p_idol_id": 51,
        "name": "う～ら～め～し～や～+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed[active] { fixedGenki+=7; limit:2 }",
        "description": "アクティブスキルカード使用時、固定元気+7\n（レッスン内2回）",
    },
    {
        "item_id": 135,
        "p_idol_id": 49,
        "name": "温泉の後のお楽しみ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:cardsUsed%4==3 { concentration*=1.3; fixedGenki+=2 }; limit:2 }",
        "description": "スキルカードを4回使用するごとに、集中1.3倍\n固定元気+2\n（レッスン内2回）",
    },
    {
        "item_id": 136,
        "p_idol_id": 49,
        "name": "温泉の後のお楽しみ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:cardsUsed%4==3 { concentration*=1.3; fixedGenki+=7 }; limit:2 }",
        "description": "スキルカードを4回使用するごとに、集中1.3倍\n固定元気+7\n（レッスン内2回）",
    },
    {
        "item_id": 122,
        "p_idol_id": 44,
        "name": "ときめきのいっぱい",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining==1 { score+=3+3*cardsUsed; fixedStamina-=2 }; limit:1 }",
        "description": "最終ターンのターン開始時、パラメータ+3（レッスン中に使用したスキルカード1枚につき、パラメータ上昇量+3）\n固定体力消費2\n（レッスン内1回）",
    },
    {
        "item_id": 123,
        "p_idol_id": 44,
        "name": "ときめきのいっぱい+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining==1 { score+=5+3*cardsUsed; fixedStamina-=1 }; limit:1 }",
        "description": "最終ターンのターン開始時、パラメータ+5（レッスン中に使用したスキルカード1枚につき、パラメータ上昇量+3）\n固定体力消費1\n（レッスン内1回）",
    },
    {
        "item_id": 110,
        "p_idol_id": 39,
        "name": "瓶の中のきらめき",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:goodConditionTurns>=6 { goodConditionTurns+=2 }; limit:3 }",
        "description": "ターン終了時、好調が6ターン以上の場合、好調2ターン\n（レッスン内3回）",
    },
    {
        "item_id": 111,
        "p_idol_id": 39,
        "name": "瓶の中のきらめき+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:goodConditionTurns>=3 { goodConditionTurns+=2 }; limit:4 }",
        "description": "ターン終了時、好調が3ターン以上の場合、好調2ターン\n（レッスン内4回）",
    },
    {
        "item_id": 104,
        "p_idol_id": 37,
        "name": "まだ見ぬ世界へ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:stamina<=maxStamina*0.5 { concentration+=5; costReduction+=2; upgradeHand }; limit:1 }",
        "description": "ターン開始後、体力が50%以下の場合、集中+5\n消費体力削減2\n手札をすべてレッスン中強化\n（レッスン内1回）",
    },
    {
        "item_id": 105,
        "p_idol_id": 37,
        "name": "まだ見ぬ世界へ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:stamina<=maxStamina*0.5 { concentration+=7; costReduction+=3; upgradeHand }; limit:1 }",
        "description": "ターン開始後、体力が50%以下の場合、集中+7\n消費体力削減3\n手札をすべてレッスン中強化\n（レッスン内1回）",
    },
    {
        "item_id": 101,
        "p_idol_id": 36,
        "name": "きみと分け合う夏",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:halfCostTurns>=1 { perfectConditionTurns+=1; drawCard }; limit:2 }",
        "description": "ターン開始後、消費体力減少状態の場合、絶好調1ターン\nスキルカードを引く\n（レッスン内2回）",
    },
    {
        "item_id": 102,
        "p_idol_id": 36,
        "name": "きみと分け合う夏+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:halfCostTurns>=1 { perfectConditionTurns+=1; drawCard }; limit:3 }",
        "description": "ターン開始後、消費体力減少状態の場合、絶好調1ターン\nスキルカードを引く\n（レッスン内3回）",
    },
    {
        "item_id": 96,
        "p_idol_id": 34,
        "name": "最後の夏の思い出",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:concentration>=3 { genki+=10 }; limit:1 }",
        "description": "ターン開始時、集中が3以上の場合、元気+10\n（レッスン内1回）",
    },
    {
        "item_id": 97,
        "p_idol_id": 34,
        "name": "最後の夏の思い出+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:concentration>=3 { genki+=14 }; limit:1 }",
        "description": "ターン開始時、集中が3以上の場合、元気+14\n（レッスン内1回）",
    },
    {
        "item_id": 89,
        "p_idol_id": 32,
        "name": "最高にハッピーの源",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==278 { goodConditionTurns+=3; fixedGenki+=5 }; limit:1 }",
        "description": "アドレナリン全開使用時、好調3ターン\n固定元気+5\n（レッスン内1回）",
    },
    {
        "item_id": 90,
        "p_idol_id": 32,
        "name": "最高にハッピーの源+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==278 { goodConditionTurns+=3; fixedGenki+=11 }; limit:1 }",
        "description": "アドレナリン全開使用時、好調3ターン\n固定元気+11\n（レッスン内1回）",
    },
    {
        "item_id": 59,
        "p_idol_id": 27,
        "name": "等身大のレディリップ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=2 { score+=5 }; limit:2 }",
        "description": "残り2ターン以内のターン開始時、パラメータ+5\n（レッスン内2回）",
    },
    {
        "item_id": 60,
        "p_idol_id": 27,
        "name": "等身大のレディリップ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=3 { score+=5 }; limit:3 }",
        "description": "残り3ターン以内のターン開始時、パラメータ+5\n（レッスン内3回）",
    },
    {
        "item_id": 55,
        "p_idol_id": 25,
        "name": "ゲーセンの戦利品",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfStage { concentration+=3; limit:1 }",
        "description": "レッスン開始時、集中+3\n（レッスン内1回）",
    },
    {
        "item_id": 56,
        "p_idol_id": 25,
        "name": "ゲーセンの戦利品+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfStage { concentration+=4; limit:1 }",
        "description": "レッスン開始時、集中+4\n（レッスン内1回）",
    },
    {
        "item_id": 49,
        "p_idol_id": 22,
        "name": "内なる光の耳飾り",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:goodConditionTurns>=1 { concentration+=2; genki+=1 }; limit:2 }",
        "description": "ターン開始後、好調状態の場合、集中+2\n元気+1\n（レッスン内2回）",
    },
    {
        "item_id": 50,
        "p_idol_id": 22,
        "name": "内なる光の耳飾り+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:goodConditionTurns>=1 { concentration+=3; genki+=1 }; limit:2 }",
        "description": "ターン開始後、好調状態の場合、集中+3\n元気+1\n（レッスン内2回）",
    },
    {
        "item_id": 45,
        "p_idol_id": 20,
        "name": "自分を守るイヤホン",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:concentration>=5 { cardUsesRemaining+=1; concentration+=1 }; limit:1 }",
        "description": "スキルカード使用時、集中が5以上の場合、スキルカード使用数追加+1\n集中+1\n（レッスン内1回）",
    },
    {
        "item_id": 46,
        "p_idol_id": 20,
        "name": "自分を守るイヤホン+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:concentration>=5 { cardUsesRemaining+=1; concentration+=3 }; limit:1 }",
        "description": "スキルカード使用時、集中が5以上の場合、スキルカード使用数追加+1\n集中+3\n（レッスン内1回）",
    },
    {
        "item_id": 43,
        "p_idol_id": 19,
        "name": "共に戦うタオル",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[active] { goodConditionTurns+=1; cardUsesRemaining+=1; limit:1 }",
        "description": "アクティブスキルカード使用後、好調1ターン\nスキルカード使用数追加+1\n（レッスン内1回）",
    },
    {
        "item_id": 44,
        "p_idol_id": 19,
        "name": "共に戦うタオル+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[active] { goodConditionTurns+=1; cardUsesRemaining+=1; genki+=5; limit:1 }",
        "description": "アクティブスキルカード使用後、好調1ターン\nスキルカード使用数追加+1\n元気+5\n（レッスン内1回）",
    },
    {
        "item_id": 41,
        "p_idol_id": 18,
        "name": "きみへの差し入れ",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:concentration>=5 { fixedStamina+=2 }; limit:3 }",
        "description": "ターン開始時、集中が5以上の場合、体力回復2\n（レッスン内3回）",
    },
    {
        "item_id": 42,
        "p_idol_id": 18,
        "name": "きみへの差し入れ+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:concentration>=5 { fixedStamina+=2 }; limit:4 }",
        "description": "ターン開始時、集中が5以上の場合、体力回復2\n（レッスン内4回）",
    },
    {
        "item_id": 37,
        "p_idol_id": 16,
        "name": "放課後のらくがき",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:concentrationIncreased { if:isDirectEffect & stamina>=maxStamina*0.5 { concentration+=2 }; limit:2 }",
        "description": "直接効果で集中が増加後、体力が50%以上の場合、集中+2\n（レッスン内2回）",
    },
    {
        "item_id": 38,
        "p_idol_id": 16,
        "name": "放課後のらくがき+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:concentrationIncreased { if:isDirectEffect { concentration+=2 }; limit:2 }",
        "description": "直接効果で集中が増加後、集中+2\n（レッスン内2回）",
    },
    {
        "item_id": 31,
        "p_idol_id": 13,
        "name": "Dearリトルプリンス",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:goodConditionTurnsIncreased { if:isDirectEffect { goodConditionTurns+=3 }; limit:1 }",
        "description": "直接効果で好調が増加後、好調3ターン\n（レッスン内1回）",
    },
    {
        "item_id": 32,
        "p_idol_id": 13,
        "name": "Dearリトルプリンス+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:goodConditionTurnsIncreased { if:isDirectEffect { goodConditionTurns+=4 }; limit:1 }",
        "description": "直接効果で好調が増加後、好調4ターン\n（レッスン内1回）",
    },
    {
        "item_id": 27,
        "p_idol_id": 11,
        "name": "私の「初」の楽譜",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:genki==0 { cost-=1; concentration+=3 }; limit:2 }",
        "description": "ターン開始時、元気が0の場合、体力減少1\n集中+3\n（レッスン内2回）",
    },
    {
        "item_id": 28,
        "p_idol_id": 11,
        "name": "私の「初」の楽譜+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:genki==0 { cost-=1; concentration+=4 }; limit:2 }",
        "description": "ターン開始時、元気が0の場合、体力減少1\n集中+4\n（レッスン内2回）",
    },
    {
        "item_id": 25,
        "p_idol_id": 10,
        "name": "咲季の完全食レシピ",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:goodConditionTurns>=1 { genki+=9 }; limit:1 }",
        "description": "ターン開始時、好調状態の場合、元気+9\n（レッスン内1回）",
    },
    {
        "item_id": 26,
        "p_idol_id": 10,
        "name": "咲季の完全食レシピ+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:goodConditionTurns>=1 { genki+=12 }; limit:1 }",
        "description": "ターン開始時、好調状態の場合、元気+12\n（レッスン内1回）",
    },
    {
        "item_id": 304,
        "p_idol_id": 101,
        "name": "初陣の証・佑芽",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=2 { score+=goodConditionTurns*0.3; fixedStamina-=1 }; limit:2 }",
        "description": "残り2ターン以内のターン開始時、好調の30%分パラメータ上昇\n固定体力消費1\n（レッスン内2回）",
    },
    {
        "item_id": 305,
        "p_idol_id": 101,
        "name": "初陣の証・佑芽+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=2 { score+=goodConditionTurns*0.3 }; limit:2 }",
        "description": "残り2ターン以内のターン開始時、好調の30%分パラメータ上昇\n（レッスン内2回）",
    },
    {
        "item_id": 156,
        "p_idol_id": 56,
        "name": "初恋の証・広",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:stamina<=maxStamina*0.5 { concentration+=2; costReduction+=1; upgradeRandomCardInHand }; limit:1; group:1 }",
        "description": "ターン開始後、体力が50%以下の場合、集中+2\n消費体力削減1\nランダムな手札1枚をレッスン中強化\n（レッスン内1回）",
    },
    {
        "item_id": 157,
        "p_idol_id": 56,
        "name": "初恋の証・広+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:stamina<=maxStamina*0.5 { concentration+=4; costReduction+=2; upgradeRandomCardInHand }; limit:1; group:1 }",
        "description": "ターン開始後、体力が50%以下の場合、集中+4\n消費体力削減2\nランダムな手札1枚をレッスン中強化\n（レッスン内1回）",
    },
    {
        "item_id": 128,
        "p_idol_id": 46,
        "name": "初心の証・千奈",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining==1 { score+=2+cardsUsed; fixedStamina-=1 }; limit:1 }",
        "description": "最終ターンのターン開始時、パラメータ+2（レッスン中に使用したスキルカード1枚につき、パラメータ上昇量+1）\n固定体力消費1\n（レッスン内1回）",
    },
    {
        "item_id": 129,
        "p_idol_id": 46,
        "name": "初心の証・千奈+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining==1 { score+=6+cardsUsed; fixedStamina-=1 }; limit:1 }",
        "description": "最終ターンのターン開始時、パラメータ+6（レッスン中に使用したスキルカード1枚につき、パラメータ上昇量+1）\n固定体力消費1\n（レッスン内1回）",
    },
    {
        "item_id": 126,
        "p_idol_id": 45,
        "name": "初心の証・リーリヤ",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:goodConditionTurns>=6 { goodConditionTurns+=2; fixedStamina-=1 }; limit:2 }",
        "description": "ターン終了時、好調が6ターン以上の場合、好調2ターン\n固定体力消費1\n（レッスン内2回）",
    },
    {
        "item_id": 127,
        "p_idol_id": 45,
        "name": "初心の証・リーリヤ+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:goodConditionTurns>=6 { goodConditionTurns+=2 }; limit:2 }",
        "description": "ターン終了時、好調が6ターン以上の場合、好調2ターン\n（レッスン内2回）",
    },
    {
        "item_id": 120,
        "p_idol_id": 43,
        "name": "初声の証・ことね",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==326 { goodConditionTurns+=2 }; limit:1 }",
        "description": "初めてのご褒美使用時、好調2ターン\n（レッスン内1回）",
    },
    {
        "item_id": 121,
        "p_idol_id": 43,
        "name": "初声の証・ことね+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==326 { goodConditionTurns+=2; fixedGenki+=5 }; limit:1 }",
        "description": "初めてのご褒美使用時、好調2ターン\n固定元気+5\n（レッスン内1回）",
    },
    {
        "item_id": 23,
        "p_idol_id": 9,
        "name": "いつものメイクポーチ",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:cardUsed[active] { if:stamina>=maxStamina*0.5 { concentration+=2 }; limit:1 }",
        "description": "アクティブスキルカード使用時、体力が50%以上の場合、集中+2\n（レッスン内1回）",
    },
    {
        "item_id": 24,
        "p_idol_id": 9,
        "name": "いつものメイクポーチ+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:cardUsed[active] { if:stamina>=maxStamina*0.5 { concentration+=3 }; limit:1 }",
        "description": "アクティブスキルカード使用時、体力が50%以上の場合、集中+3\n（レッスン内1回）",
    },
    {
        "item_id": 19,
        "p_idol_id": 7,
        "name": "ピンクのお揃いブレス",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { concentration+=1; limit:2 }",
        "description": "ターン開始時、集中+1\n（レッスン内2回）",
    },
    {
        "item_id": 20,
        "p_idol_id": 7,
        "name": "ピンクのお揃いブレス+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { concentration+=1; limit:3 }",
        "description": "ターン開始時、集中+1\n（レッスン内3回）",
    },
    {
        "item_id": 13,
        "p_idol_id": 4,
        "name": "紳士風ハンカチーフ",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:goodConditionTurns>=1 { concentration+=1 }; limit:2 }",
        "description": "ターン開始後、好調状態の場合、集中+1\n（レッスン内2回）",
    },
    {
        "item_id": 14,
        "p_idol_id": 4,
        "name": "紳士風ハンカチーフ+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:goodConditionTurns>=1 { concentration+=2 }; limit:2 }",
        "description": "ターン開始後、好調状態の場合、集中+2\n（レッスン内2回）",
    },
    {
        "item_id": 9,
        "p_idol_id": 2,
        "name": "必携ステンレスボトル",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:concentration>=3 { concentration+=4 }; limit:1 }",
        "description": "ターン開始時、集中が3以上の場合、集中+4\n（レッスン内1回）",
    },
    {
        "item_id": 10,
        "p_idol_id": 2,
        "name": "必携ステンレスボトル+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:concentration>=3 { concentration+=6 }; limit:1 }",
        "description": "ターン開始時、集中が3以上の場合、集中+6\n（レッスン内1回）",
    },
    {
        "item_id": 7,
        "p_idol_id": 1,
        "name": "ばくおんライオン",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:goodConditionTurns>=1 { score+=6 }; limit:1 }",
        "description": "ターン開始時、好調状態の場合、パラメータ+6\n（レッスン内1回）",
    },
    {
        "item_id": 8,
        "p_idol_id": 1,
        "name": "ばくおんライオン+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:goodConditionTurns>=1 { score+=11 }; limit:1 }",
        "description": "ターン開始時、好調状態の場合、パラメータ+11\n（レッスン内1回）",
    },
)

SENSE_DEFAULT_P_ITEM_BY_PID: Dict[int, int] = {
    1: 7,
    2: 9,
    4: 13,
    7: 19,
    9: 23,
    10: 25,
    11: 27,
    13: 31,
    16: 37,
    18: 41,
    19: 43,
    20: 45,
    22: 49,
    25: 55,
    27: 59,
    32: 89,
    34: 96,
    36: 101,
    37: 104,
    39: 110,
    43: 120,
    44: 122,
    45: 126,
    46: 128,
    49: 135,
    51: 143,
    53: 149,
    56: 156,
    58: 162,
    63: 177,
    66: 188,
    67: 190,
    70: 204,
    75: 215,
    85: 242,
    89: 255,
    95: 284,
    97: 293,
    101: 304,
    104: 313,
    111: 337,
    115: 349,
    121: 368,
    139: 9139,
    142: 448,
    145: 457,
    150: 473,
    152: 478,
    154: 482,
    158: 493,
    160: 500,
    169: 526,
    170: 528,
    173: 534,
}


LOGIC_DSL_P_ITEM_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "item_id": 539,
        "p_idol_id": 175,
        "name": "トップスターの輝き+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:motivationIncreased { if:isDirectEffect { effectCounter+=1; if:effectCounter%2==1 { setGoodImpressionTurnsAdditionBuff(1,1); fixedStamina+=1; fixedGenki+=3; motivation-=1 } } }",
        "description": "直接効果でやる気が2回増加時、\n好印象増加量追加+1（1ターン）\n体力回復1\n固定元気+3\nやる気消費1",
    },
    {
        "item_id": 536,
        "p_idol_id": 174,
        "name": "夢中にさせる輝き",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfStage { fixedStamina-=1; limit:1 }; at:beforeCardUsed { if:usedCardBaseId==954 { doubleCardEffectCards+=1; limit:1 } }",
        "description": "レッスン開始時、\n次に使用する伝われ～～～っ！の効果をもう1回発動（1回）\n固定体力消費1\n（レッスン内1回）",
    },
    {
        "item_id": 537,
        "p_idol_id": 174,
        "name": "夢中にさせる輝き+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfStage { motivation+=1; limit:1 }; at:beforeCardUsed { if:usedCardBaseId==954 { doubleCardEffectCards+=1; limit:1 } }",
        "description": "レッスン開始時、\nやる気+1\n次に使用する伝われ～～～っ！の効果をもう1回発動（1回）\n（レッスン内1回）",
    },
    {
        "item_id": 530,
        "p_idol_id": 171,
        "name": "零れ落ちるメロディ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:activeCardUsed { moveRandomToHand[active & (deck | discarded)](2); cardUsesRemaining+=1; fixedStamina-=1; limit:1 }",
        "description": "アクティブスキルカード使用時、\nランダムな山札か捨札にあるアクティブスキルカード2枚を手札に移動\nスキルカード使用数追加+1\n固定体力消費1\n（レッスン内1回）",
    },
    {
        "item_id": 531,
        "p_idol_id": 171,
        "name": "零れ落ちるメロディ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:activeCardUsed { moveRandomToHand[active & (deck | discarded)](2); cardUsesRemaining+=1; genki+=2; limit:1 }",
        "description": "アクティブスキルカード使用時、\nランダムな山札か捨札にあるアクティブスキルカード2枚を手札に移動\nスキルカード使用数追加+1\n元気+2\n（レッスン内1回）",
    },
    {
        "item_id": 496,
        "p_idol_id": 159,
        "name": "規格外の魅力",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:mentalCardUsed { if:motivation>=5 { effectCounter+=1; if:effectCounter%2==1 { motivation+=4; costReduction+=1; limit:2 } } }",
        "description": "やる気が5以上の場合、メンタルスキルカードを2回使用するごとに、\nやる気+4\n消費体力削減1\n（レッスン内2回）",
    },
    {
        "item_id": 497,
        "p_idol_id": 159,
        "name": "規格外の魅力+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:mentalCardUsed { if:motivation>=5 { effectCounter+=1; if:effectCounter%2==1 { motivation+=5; goodImpressionTurns+=1; costReduction+=1; limit:2 } } }",
        "description": "やる気が5以上の場合、メンタルスキルカードを2回使用するごとに、\nやる気+5\n好印象+1\n消費体力削減1\n（レッスン内2回）",
    },
    {
        "item_id": 480,
        "p_idol_id": 153,
        "name": "可能性の標",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=2 { score+=genki*0.65; fixedStamina-=2 } }",
        "description": "残り2ターン以内のターン開始時、\n元気の65%分パラメータ上昇\n固定体力消費2",
    },
    {
        "item_id": 481,
        "p_idol_id": 153,
        "name": "可能性の標+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=2 { score+=genki*0.8; fixedStamina-=2 } }",
        "description": "残り2ターン以内のターン開始時、\n元気の80%分パラメータ上昇\n固定体力消費2",
    },
    {
        "item_id": 395,
        "p_idol_id": 128,
        "name": "箱庭のバラ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[mental] { if:goodImpressionTurns>=6 { genki+=4; goodImpressionTurns+=1 }; limit:2 }",
        "description": "メンタルスキルカード使用後、好印象が6以上の場合、元気+4\n好印象+1\n（レッスン内2回）",
    },
    {
        "item_id": 396,
        "p_idol_id": 128,
        "name": "箱庭のバラ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[mental] { if:goodImpressionTurns>=6 { genki+=4; goodImpressionTurns+=2 }; limit:2 }",
        "description": "メンタルスキルカード使用後、好印象が6以上の場合、元気+4\n好印象+2\n（レッスン内2回）",
    },
    {
        "item_id": 333,
        "p_idol_id": 110,
        "name": "アイドルになりたい",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:goodImpressionTurnsIncreased { if:isDirectEffect & goodImpressionTurnsDelta>=7 & genki>=30 { score+=goodImpressionTurns*2.5; fixedStamina+=3 }; limit:2 }",
        "description": "直接効果で好印象が7以上増加後、元気が30以上の場合、好印象の250%分パラメータ上昇\n体力回復3\n（レッスン内2回）",
    },
    {
        "item_id": 334,
        "p_idol_id": 110,
        "name": "アイドルになりたい+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:goodImpressionTurnsIncreased { if:isDirectEffect & goodImpressionTurnsDelta>=7 & genki>=30 { score+=goodImpressionTurns*2.5; fixedStamina+=3 }; limit:3 }",
        "description": "直接効果で好印象が7以上増加後、元気が30以上の場合、好印象の250%分パラメータ上昇\n体力回復3\n（レッスン内3回）",
    },
    {
        "item_id": 327,
        "p_idol_id": 108,
        "name": "シェアハピ缶バッジ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%2==1 { fixedStamina+=3; goodImpressionTurns+=1 }; limit:2 }",
        "description": "2ターンごとに、体力回復3\n好印象+1\n（レッスン内2回）",
    },
    {
        "item_id": 328,
        "p_idol_id": 108,
        "name": "シェアハピ缶バッジ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%2==1 { fixedStamina+=3; goodImpressionTurns+=2 }; limit:2 }",
        "description": "2ターンごとに、体力回復3\n好印象+2\n（レッスン内2回）",
    },
    {
        "item_id": 323,
        "p_idol_id": 107,
        "name": "ミラクルヘッド",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { setMotivationBuff(0.5,3); fixedStamina-=2; limit:1 }; at:turn { if:turnsElapsed==1 { genki+=2 }; limit:1 }",
        "description": "ターン開始時、やる気増加量増加+50%（3ターン）\n次のターン、元気+2\n固定体力消費2\n（レッスン内1回）",
    },
    {
        "item_id": 324,
        "p_idol_id": 107,
        "name": "ミラクルヘッド+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { setMotivationBuff(0.5,3); limit:1 }; at:turn { if:turnsElapsed==1 { genki+=2 }; limit:1 }",
        "description": "ターン開始時、やる気増加量増加+50%（3ターン）\n次のターン、元気+2\n（レッスン内1回）",
    },
    {
        "item_id": 311,
        "p_idol_id": 103,
        "name": "咲き誇る星",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[mental] { if:genki>=30 { goodImpressionTurns+=genki*0.5; goodImpressionTurns+=2 }; limit:1 }",
        "description": "メンタルスキルカード使用後、元気が30以上の場合、元気の50%分好印象増加\n好印象+2\n（レッスン内1回）",
    },
    {
        "item_id": 312,
        "p_idol_id": 103,
        "name": "咲き誇る星+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[mental] { if:genki>=30 { goodImpressionTurns+=genki*0.5; goodImpressionTurns+=5 }; limit:1 }",
        "description": "メンタルスキルカード使用後、元気が30以上の場合、元気の50%分好印象増加\n好印象+5\n（レッスン内1回）",
    },
    {
        "item_id": 297,
        "p_idol_id": 98,
        "name": "太陽を追い越す歌声",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==132 { motivation+=15; halfCostTurns+=5; setScoreDebuff(0.75, 2); at:turn { setScoreBuff(0.5, 4); limit:1; delay:2 } } limit:1 }",
        "description": "ひなたぼっこ使用時、やる気+15\n消費体力減少5ターン\nパラメータ上昇量減少75%（2ターン）\n3ターン後、パラメータ上昇量増加50%（4ターン）\n（レッスン内1回）",
    },
    {
        "item_id": 298,
        "p_idol_id": 98,
        "name": "太陽を追い越す歌声+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==132 { motivation+=15; halfCostTurns+=5; setScoreDebuff(0.5, 2); at:turn { setScoreBuff(0.5, 5); limit:1; delay:2 } } limit:1 }",
        "description": "ひなたぼっこ使用時、やる気+15\n消費体力減少5ターン\nパラメータ上昇量減少50%（2ターン）\n3ターン後、パラメータ上昇量増加50%（5ターン）\n（レッスン内1回）",
    },
    {
        "item_id": 289,
        "p_idol_id": 96,
        "name": "シルヴェスタ出撃！",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:turnsElapsed%2==1 & countCards[removed]<=8 { setGoodImpressionTurnsEffectBuff(0.7,3); fixedStamina-=1 } }",
        "description": "2ターンごとのターン終了時、除外にあるスキルカードが8枚以下の場合、好印象強化+70%（3ターン）\n固定体力消費1",
    },
    {
        "item_id": 290,
        "p_idol_id": 96,
        "name": "シルヴェスタ出撃！+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:turnsElapsed%2==1 & countCards[removed]<=8 { setGoodImpressionTurnsEffectBuff(0.7,3) } }",
        "description": "2ターンごとのターン終了時、除外にあるスキルカードが8枚以下の場合、好印象強化+70%（3ターン）",
    },
    {
        "item_id": 253,
        "p_idol_id": 88,
        "name": "雨上がりの花",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { motivation+=9; fixedStamina-=4; at:turn { uneaseTurns+=5; limit:1; delay:2 } limit:1 }",
        "description": "ターン開始時、やる気+9\n固定体力消費4\n3ターン後、不安5ターン\n（レッスン内1回）",
    },
    {
        "item_id": 254,
        "p_idol_id": 88,
        "name": "雨上がりの花+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { motivation+=10; fixedStamina-=3; at:turn { uneaseTurns+=5; limit:1; delay:2 } limit:1 }",
        "description": "ターン開始時、やる気+10\n固定体力消費3\n3ターン後、不安5ターン\n（レッスン内1回）",
    },
    {
        "item_id": 249,
        "p_idol_id": 87,
        "name": "一番星の挑戦状",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:goodImpressionTurns>=6 { goodImpressionTurns+=2; motivation+=2; fixedStamina-=1 }; limit:3 }",
        "description": "スキルカード使用後、好印象が6以上の場合、好印象+2\nやる気+2\n固定体力消費1\n（レッスン内3回）",
    },
    {
        "item_id": 250,
        "p_idol_id": 87,
        "name": "一番星の挑戦状+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:goodImpressionTurns>=6 { goodImpressionTurns+=2; motivation+=2 }; limit:3 }",
        "description": "スキルカード使用後、好印象が6以上の場合、好印象+2\nやる気+2\n（レッスン内3回）",
    },
    {
        "item_id": 231,
        "p_idol_id": 81,
        "name": "春のおとずれ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:buffCostConsumed { if:goodImpressionTurns>=3 { goodImpressionTurns+=2; motivation+=1; fixedStamina-=1 }; limit:4 }",
        "description": "スキルカードコストで強化状態を消費した時、好印象が3以上の場合、好印象+2\nやる気+1\n固定体力消費1\n（レッスン内4回）",
    },
    {
        "item_id": 232,
        "p_idol_id": 81,
        "name": "春のおとずれ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:buffCostConsumed { if:goodImpressionTurns>=3 { goodImpressionTurns+=2; motivation+=1 }; limit:4 }",
        "description": "スキルカードコストで強化状態を消費した時、好印象が3以上の場合、好印象+2\nやる気+1\n（レッスン内4回）",
    },
    {
        "item_id": 217,
        "p_idol_id": 76,
        "name": "翼",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==58 & genki>=7 { goodImpressionTurns*=1.5; fixedStamina-=2; at:turn { moveRandomToHand[baseId(490) & removed]; limit:1 } } limit:2 }",
        "description": "リスタート使用後、元気が7以上の場合、好印象1.5倍\n次のターン、除外にあるまた、飛べるを手札に移動\n固定体力消費2\n（レッスン内2回）",
    },
    {
        "item_id": 218,
        "p_idol_id": 76,
        "name": "翼+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==58 & genki>=7 { goodImpressionTurns*=1.5; at:turn { moveRandomToHand[baseId(490) & removed]; limit:1 } } limit:2 }",
        "description": "リスタート使用後、元気が7以上の場合、好印象1.5倍\n次のターン、除外にあるまた、飛べるを手札に移動\n（レッスン内2回）",
    },
    {
        "item_id": 210,
        "p_idol_id": 73,
        "name": "選びとった熱",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==60 & stamina>=maxStamina*0.5 { motivation+=2; cardUsesRemaining+=1; fixedStamina-=maxStamina*0.15 }; limit:5 }",
        "description": "えいえいおー使用時、体力が50%以上の場合、やる気+2\nスキルカード使用数追加+1\n最大体力の15%分固定体力消費\n（レッスン内5回）",
    },
    {
        "item_id": 211,
        "p_idol_id": 73,
        "name": "選びとった熱+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==60 & stamina>=maxStamina*0.5 { motivation+=3; cardUsesRemaining+=1; fixedStamina-=maxStamina*0.15 }; limit:5 }",
        "description": "えいえいおー使用時、体力が50%以上の場合、やる気+3\nスキルカード使用数追加+1\n最大体力の15%分固定体力消費\n（レッスン内5回）",
    },
    {
        "item_id": 208,
        "p_idol_id": 72,
        "name": "描いた夢へのあゆみ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==40 { turnsRemaining+=1; genki*=1.5; fixedStamina-=2 }; limit:1 }",
        "description": "ゆるふわおしゃべり使用時、ターン追加+1\n元気1.5倍\n固定体力消費2\n（レッスン内1回）",
    },
    {
        "item_id": 209,
        "p_idol_id": 72,
        "name": "描いた夢へのあゆみ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==40 { turnsRemaining+=1; genki*=1.6 }; limit:1 }",
        "description": "ゆるふわおしゃべり使用時、ターン追加+1\n元気1.6倍\n（レッスン内1回）",
    },
    {
        "item_id": 192,
        "p_idol_id": 68,
        "name": "あたしだけの一番星",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==64 { goodImpressionTurns+=2; cardUsesRemaining+=1; fixedStamina-=2 }; limit:3 }",
        "description": "思い出し笑い使用後、好印象+2\nスキルカード使用数追加+1\n固定体力消費2\n（レッスン内3回）",
    },
    {
        "item_id": 193,
        "p_idol_id": 68,
        "name": "あたしだけの一番星+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==64 { goodImpressionTurns+=3; cardUsesRemaining+=1; fixedStamina-=1 }; limit:3 }",
        "description": "思い出し笑い使用後、好印象+3\nスキルカード使用数追加+1\n固定体力消費1\n（レッスン内3回）",
    },
    {
        "item_id": 175,
        "p_idol_id": 62,
        "name": "費用0円愛情MAX",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:motivation>=5 { genki+=4 }; limit:2 }",
        "description": "ターン開始時、やる気が5以上の場合、元気+4\n（レッスン内2回）",
    },
    {
        "item_id": 176,
        "p_idol_id": 62,
        "name": "費用0円愛情MAX+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:motivation>=5 { genki+=6 }; limit:2 }",
        "description": "ターン開始時、やる気が5以上の場合、元気+6\n（レッスン内2回）",
    },
    {
        "item_id": 145,
        "p_idol_id": 52,
        "name": "ぶきっちょコウモリ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%3==2 & goodImpressionTurns>=3 { score+=genki*0.9; score+=motivation*1.6; goodImpressionTurns-=2 }; limit:3 }",
        "description": "3ターンごとに、好印象が3以上の場合、元気の90%分パラメータ上昇\nやる気の160%分パラメータ上昇\n好印象消費2\n（レッスン内3回）",
    },
    {
        "item_id": 146,
        "p_idol_id": 52,
        "name": "ぶきっちょコウモリ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%3==2 & goodImpressionTurns>=3 { score+=genki; score+=motivation*2.3; goodImpressionTurns-=2 }; limit:3 }",
        "description": "3ターンごとに、好印象が3以上の場合、元気の100%分パラメータ上昇\nやる気の230%分パラメータ上昇\n好印象消費2\n（レッスン内3回）",
    },
    {
        "item_id": 139,
        "p_idol_id": 50,
        "name": "スタイリッシュモード",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:motivation>=3 { goodImpressionTurns+=3; motivation-=1 }; limit:3 }",
        "description": "ターン開始時、やる気が3以上の場合、好印象+3\nやる気消費1\n（レッスン内3回）",
    },
    {
        "item_id": 140,
        "p_idol_id": 50,
        "name": "スタイリッシュモード+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:motivation>=3 { goodImpressionTurns+=3; motivation-=1 }; limit:4 }",
        "description": "ターン開始時、やる気が3以上の場合、好印象+3\nやる気消費1\n（レッスン内4回）",
    },
    {
        "item_id": 132,
        "p_idol_id": 48,
        "name": "ぱたぱたうちわ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:cardsUsed%3==2 { genki+=1; motivation+=3 }; limit:2 }",
        "description": "スキルカードを3回使用するごとに、元気+1\nやる気+3\n（レッスン内2回）",
    },
    {
        "item_id": 133,
        "p_idol_id": 48,
        "name": "ぱたぱたうちわ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:cardsUsed%3==2 { genki+=2; motivation+=4 }; limit:2 }",
        "description": "スキルカードを3回使用するごとに、元気+2\nやる気+4\n（レッスン内2回）",
    },
    {
        "item_id": 112,
        "p_idol_id": 40,
        "name": "ぱちぱち線香花火",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%3==2 & goodImpressionTurns>=6 { genki+=goodImpressionTurns; motivation+=2; fixedStamina-=1 }; limit:4 }",
        "description": "3ターンごとに、好印象が6以上の場合、好印象の100%分元気増加\nやる気+2\n固定体力消費1\n（レッスン内4回）",
    },
    {
        "item_id": 113,
        "p_idol_id": 40,
        "name": "ぱちぱち線香花火+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%3==2 & goodImpressionTurns>=6 { genki+=goodImpressionTurns; motivation+=3; fixedStamina-=1 } }",
        "description": "3ターンごとに、好印象が6以上の場合、好印象の100%分元気増加\nやる気+3\n固定体力消費1",
    },
    {
        "item_id": 108,
        "p_idol_id": 38,
        "name": "敗れ知らずのポイ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:goodImpressionTurns>=6 { fixedStamina+=4 }; limit:2 }",
        "description": "ターン開始時、好印象が6以上の場合、体力回復4\n（レッスン内2回）",
    },
    {
        "item_id": 109,
        "p_idol_id": 38,
        "name": "敗れ知らずのポイ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:goodImpressionTurns>=6 { fixedStamina+=5 }; limit:2 }",
        "description": "ターン開始時、好印象が6以上の場合、体力回復5\n（レッスン内2回）",
    },
    {
        "item_id": 98,
        "p_idol_id": 35,
        "name": "カエル印の扇風機",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[active] { if:motivation>=12 { score+=motivation*2.7; fixedStamina-=2 }; limit:4 }",
        "description": "アクティブスキルカード使用後、やる気が12以上の場合、やる気の270%分パラメータ上昇\n固定体力消費2\n（レッスン内4回）",
    },
    {
        "item_id": 99,
        "p_idol_id": 35,
        "name": "カエル印の扇風機+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[active] { if:motivation>=12 { score+=motivation*3.4; fixedStamina-=2 }; limit:4 }",
        "description": "アクティブスキルカード使用後、やる気が12以上の場合、やる気の340%分パラメータ上昇\n固定体力消費2\n（レッスン内4回）",
    },
    {
        "item_id": 93,
        "p_idol_id": 33,
        "name": "勝ちへのこだわり",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:staminaDecreased { if:isDirectEffect { goodImpressionTurns+=2 }; limit:4 }",
        "description": "直接効果で体力が減少した時、好印象+2\n（レッスン内4回）",
    },
    {
        "item_id": 94,
        "p_idol_id": 33,
        "name": "勝ちへのこだわり+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:staminaDecreased { if:isDirectEffect { goodImpressionTurns+=2 } }",
        "description": "直接効果で体力が減少した時、好印象+2",
    },
    {
        "item_id": 80,
        "p_idol_id": 28,
        "name": "これが、私",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:goodImpressionTurns>=10 { score+=goodImpressionTurns; genki+=3 }; limit:2 }",
        "description": "ターン終了時、好印象が10以上の場合、好印象の100%分パラメータ上昇\n元気+3\n（レッスン内2回）",
    },
    {
        "item_id": 81,
        "p_idol_id": 28,
        "name": "これが、私+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:goodImpressionTurns>=10 { score+=goodImpressionTurns; genki+=3 }; limit:3 }",
        "description": "ターン終了時、好印象が10以上の場合、好印象の100%分パラメータ上昇\n元気+3\n（レッスン内3回）",
    },
    {
        "item_id": 57,
        "p_idol_id": 26,
        "name": "みちくさ研究ノート",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=2 { score+=genki*0.5; fixedStamina-=1 } }",
        "description": "残り2ターン以内のターン開始時、元気の50%分パラメータ上昇\n固定体力消費1",
    },
    {
        "item_id": 58,
        "p_idol_id": 26,
        "name": "みちくさ研究ノート+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining<=2 { score+=genki*0.65; fixedStamina-=1 } }",
        "description": "残り2ターン以内のターン開始時、元気の65%分パラメータ上昇\n固定体力消費1",
    },
    {
        "item_id": 53,
        "p_idol_id": 24,
        "name": "ひみつ特訓カーデ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:motivationIncreased { if:isDirectEffect { motivation+=3 }; limit:2 }",
        "description": "直接効果でやる気が増加後、やる気+3\n（レッスン内2回）",
    },
    {
        "item_id": 54,
        "p_idol_id": 24,
        "name": "ひみつ特訓カーデ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:motivationIncreased { if:isDirectEffect { motivation+=3 }; limit:3 }",
        "description": "直接効果でやる気が増加後、やる気+3\n（レッスン内3回）",
    },
    {
        "item_id": 51,
        "p_idol_id": 23,
        "name": "夢へのライフログ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:genki>=7 { goodImpressionTurns*=1.5; score+=goodImpressionTurns*0.3 }; limit:1 }",
        "description": "ターン終了時、元気が7以上の場合、好印象1.5倍\n好印象の30%分パラメータ上昇\n（レッスン内1回）",
    },
    {
        "item_id": 52,
        "p_idol_id": 23,
        "name": "夢へのライフログ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:genki>=7 { goodImpressionTurns*=1.5; score+=goodImpressionTurns }; limit:1 }",
        "description": "ターン終了時、元気が7以上の場合、好印象1.5倍\n好印象の100%分パラメータ上昇\n（レッスン内1回）",
    },
    {
        "item_id": 47,
        "p_idol_id": 21,
        "name": "ピッグドリーム貯金箱",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:goodImpressionTurns>=6 { goodImpressionTurns+=3; cardUsesRemaining+=1 }; limit:1 }",
        "description": "スキルカード使用後、好印象が6以上の場合、好印象+3\nスキルカード使用数追加+1\n（レッスン内1回）",
    },
    {
        "item_id": 48,
        "p_idol_id": 21,
        "name": "ピッグドリーム貯金箱+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:goodImpressionTurns>=6 { goodImpressionTurns+=5; cardUsesRemaining+=1 }; limit:1 }",
        "description": "スキルカード使用後、好印象が6以上の場合、好印象+5\nスキルカード使用数追加+1\n（レッスン内1回）",
    },
    {
        "item_id": 354,
        "p_idol_id": 117,
        "name": "一筆入魂",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:motivationIncreased { if:isDirectEffect & goodImpressionTurns>=6 { prideTurns+=2; motivation+=4 }; limit:1 }",
        "description": "直接効果でやる気が増加後、好印象が6以上の場合、プライド（2ターン）\nやる気+4\n（レッスン内1回）",
    },
    {
        "item_id": 355,
        "p_idol_id": 117,
        "name": "一筆入魂+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:motivationIncreased { if:isDirectEffect & goodImpressionTurns>=6 { prideTurns+=3; motivation+=5 }; limit:1 }",
        "description": "直接効果でやる気が増加後、好印象が6以上の場合、プライド（3ターン）\nやる気+5\n（レッスン内1回）",
    },
    {
        "item_id": 85,
        "p_idol_id": 30,
        "name": "柴犬ポシェット",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%2==1 { genki+=5 }; limit:2 }",
        "description": "2ターンごとに、元気+5\n（レッスン内2回）",
    },
    {
        "item_id": 86,
        "p_idol_id": 30,
        "name": "柴犬ポシェット+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%2==1 { genki+=5 }; limit:3 }",
        "description": "2ターンごとに、元気+5\n（レッスン内3回）",
    },
    {
        "item_id": 39,
        "p_idol_id": 17,
        "name": "だれでもわかる入門書",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:genki>=7 { motivation+=5 }; limit:1 }",
        "description": "ターン開始時、元気が7以上の場合、やる気+5\n（レッスン内1回）",
    },
    {
        "item_id": 40,
        "p_idol_id": 17,
        "name": "だれでもわかる入門書+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:genki>=7 { motivation+=6 }; limit:1 }",
        "description": "ターン開始時、元気が7以上の場合、やる気+6\n（レッスン内1回）",
    },
    {
        "item_id": 35,
        "p_idol_id": 15,
        "name": "しょげないハンカチ",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[active] { score+=genki*0.6; fixedStamina-=2; limit:2 }",
        "description": "アクティブスキルカード使用後、元気の60%分パラメータ上昇\n固定体力消費2\n（レッスン内2回）",
    },
    {
        "item_id": 36,
        "p_idol_id": 15,
        "name": "しょげないハンカチ+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[active] { score+=genki*0.7; fixedStamina-=2; limit:2 }",
        "description": "アクティブスキルカード使用後、元気の70%分パラメータ上昇\n固定体力消費2\n（レッスン内2回）",
    },
    {
        "item_id": 33,
        "p_idol_id": 14,
        "name": "思い出ロボ",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:stamina>=maxStamina*0.5 { goodImpressionTurns+=3 }; limit:1 }",
        "description": "ターン終了時、体力が50%以上の場合、好印象+3\n（レッスン内1回）",
    },
    {
        "item_id": 34,
        "p_idol_id": 14,
        "name": "思い出ロボ+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:stamina>=maxStamina*0.5 { goodImpressionTurns+=4 }; limit:1 }",
        "description": "ターン終了時、体力が50%以上の場合、好印象+4\n（レッスン内1回）",
    },
    {
        "item_id": 29,
        "p_idol_id": 12,
        "name": "お気にのスニーカー",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:genki>=7 { goodImpressionTurns+=4 }; limit:1 }",
        "description": "ターン終了時、元気が7以上の場合、好印象+4\n（レッスン内1回）",
    },
    {
        "item_id": 30,
        "p_idol_id": 12,
        "name": "お気にのスニーカー+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:genki>=7 { goodImpressionTurns+=5 }; limit:1 }",
        "description": "ターン終了時、元気が7以上の場合、好印象+5\n（レッスン内1回）",
    },
    {
        "item_id": 302,
        "p_idol_id": 100,
        "name": "初陣の証・美鈴",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { nullifyGenkiTurns+=2; limit:1 }; at:turn { motivation+=8; limit:1; delay:2 }",
        "description": "ターン開始時、元気増加無効2ターン\n3ターン後、やる気+8\n（レッスン内1回）",
    },
    {
        "item_id": 303,
        "p_idol_id": 100,
        "name": "初陣の証・美鈴+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { nullifyGenkiTurns+=2; limit:1 }; at:turn { motivation+=10; limit:1; delay:2 }",
        "description": "ターン開始時、元気増加無効2ターン\n3ターン後、やる気+10\n（レッスン内1回）",
    },
    {
        "item_id": 300,
        "p_idol_id": 99,
        "name": "初陣の証・星南",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:cardUsed[active] { if:motivation>=5 { motivationMultiplier=1.4; genki+=1; fixedStamina-=1 }; limit:2 }",
        "description": "アクティブスキルカード使用時、やる気が5以上の場合、元気+1（やる気効果を1.4倍適用）\n固定体力消費1\n（レッスン内2回）",
    },
    {
        "item_id": 301,
        "p_idol_id": 99,
        "name": "初陣の証・星南+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:cardUsed[active] { if:motivation>=5 { motivationMultiplier=1.4; genki+=1 }; limit:2 }",
        "description": "アクティブスキルカード使用時、やる気が5以上の場合、元気+1（やる気効果を1.4倍適用）\n（レッスン内2回）",
    },
    {
        "item_id": 154,
        "p_idol_id": 55,
        "name": "初恋の証・清夏",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:motivation>=8 { score+=motivation*1.5; fixedStamina-=1 }; limit:2 }",
        "description": "スキルカード使用後、やる気が8以上の場合、やる気の150%分パラメータ上昇\n固定体力消費1\n（レッスン内2回）",
    },
    {
        "item_id": 155,
        "p_idol_id": 55,
        "name": "初恋の証・清夏+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:motivation>=8 { score+=motivation*2.1; fixedStamina-=1 }; limit:2 }",
        "description": "スキルカード使用後、やる気が8以上の場合、やる気の210%分パラメータ上昇\n固定体力消費1\n（レッスン内2回）",
    },
    {
        "item_id": 152,
        "p_idol_id": 54,
        "name": "初恋の証・麻央",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:motivation>=3 { goodImpressionTurns+=3; motivation-=1 }; limit:1 }",
        "description": "ターン開始時、やる気が3以上の場合、好印象+3\nやる気消費1\n（レッスン内1回）",
    },
    {
        "item_id": 153,
        "p_idol_id": 54,
        "name": "初恋の証・麻央+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:motivation>=3 { goodImpressionTurns+=3; motivation-=1 }; limit:2 }",
        "description": "ターン開始時、やる気が3以上の場合、好印象+3\nやる気消費1\n（レッスン内2回）",
    },
    {
        "item_id": 130,
        "p_idol_id": 47,
        "name": "初心の証・莉波",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:cardsUsed%3==2 { motivation+=2 }; limit:2 }",
        "description": "スキルカードを3回使用するごとに、やる気+2\n（レッスン内2回）",
    },
    {
        "item_id": 131,
        "p_idol_id": 47,
        "name": "初心の証・莉波+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:cardsUsed%3==2 { motivation+=3 }; limit:2 }",
        "description": "スキルカードを3回使用するごとに、やる気+3\n（レッスン内2回）",
    },
    {
        "item_id": 118,
        "p_idol_id": 42,
        "name": "初声の証・手毬",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:goodImpressionTurns>=6 { score+=goodImpressionTurns }; limit:2 }",
        "description": "ターン終了時、好印象が6以上の場合、好印象の100%分パラメータ上昇\n（レッスン内2回）",
    },
    {
        "item_id": 119,
        "p_idol_id": 42,
        "name": "初声の証・手毬+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:goodImpressionTurns>=6 { score+=goodImpressionTurns }; limit:3 }",
        "description": "ターン終了時、好印象が6以上の場合、好印象の100%分パラメータ上昇\n（レッスン内3回）",
    },
    {
        "item_id": 116,
        "p_idol_id": 41,
        "name": "初声の証・咲季",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:staminaDecreased { if:isDirectEffect { goodImpressionTurns+=2 }; limit:2 }",
        "description": "直接効果で体力が減少した時、好印象+2\n（レッスン内2回）",
    },
    {
        "item_id": 117,
        "p_idol_id": 41,
        "name": "初声の証・咲季+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:staminaDecreased { if:isDirectEffect { goodImpressionTurns+=2 }; limit:3 }",
        "description": "直接効果で体力が減少した時、好印象+2\n（レッスン内3回）",
    },
    {
        "item_id": 83,
        "p_idol_id": 29,
        "name": "テクノドッグ",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:motivation>=3 { motivation+=2 }; limit:1 }",
        "description": "スキルカード使用後、やる気が3以上の場合、やる気+2\n（レッスン内1回）",
    },
    {
        "item_id": 84,
        "p_idol_id": 29,
        "name": "テクノドッグ+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:motivation>=3 { motivation+=3 }; limit:1 }",
        "description": "スキルカード使用後、やる気が3以上の場合、やる気+3\n（レッスン内1回）",
    },
    {
        "item_id": 21,
        "p_idol_id": 8,
        "name": "超絶あんみんマスク",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining==1 { score+=genki*0.5; fixedStamina-=1 } }",
        "description": "最終ターンのターン開始時、元気の50%分パラメータ上昇\n固定体力消費1",
    },
    {
        "item_id": 22,
        "p_idol_id": 8,
        "name": "超絶あんみんマスク+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:turnsRemaining==1 { score+=genki*0.7; fixedStamina-=1 } }",
        "description": "最終ターンのターン開始時、元気の70%分パラメータ上昇\n固定体力消費1",
    },
    {
        "item_id": 17,
        "p_idol_id": 6,
        "name": "願いを叶えるお守り",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:motivationIncreased { if:isDirectEffect { motivation+=2 }; limit:1 }",
        "description": "直接効果でやる気が増加後、やる気+2\n（レッスン内1回）",
    },
    {
        "item_id": 18,
        "p_idol_id": 6,
        "name": "願いを叶えるお守り+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:motivationIncreased { if:isDirectEffect { motivation+=3 }; limit:1 }",
        "description": "直接効果でやる気が増加後、やる気+3\n（レッスン内1回）",
    },
    {
        "item_id": 15,
        "p_idol_id": 5,
        "name": "緑のお揃いブレス",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:goodImpressionTurnsIncreased { if:isDirectEffect { goodImpressionTurns+=3 }; limit:1 }",
        "description": "直接効果で好印象が増加後、好印象+3\n（レッスン内1回）",
    },
    {
        "item_id": 16,
        "p_idol_id": 5,
        "name": "緑のお揃いブレス+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:goodImpressionTurnsIncreased { if:isDirectEffect { goodImpressionTurns+=5 }; limit:1 }",
        "description": "直接効果で好印象が増加後、好印象+5\n（レッスン内1回）",
    },
    {
        "item_id": 11,
        "p_idol_id": 3,
        "name": "ちびども手作りメダル",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:goodImpressionTurns>=6 { goodImpressionTurns+=2 }; limit:2 }",
        "description": "ターン終了時、好印象が6以上の場合、好印象+2\n（レッスン内2回）",
    },
    {
        "item_id": 12,
        "p_idol_id": 3,
        "name": "ちびども手作りメダル+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:goodImpressionTurns>=6 { goodImpressionTurns+=2 }; limit:3 }",
        "description": "ターン終了時、好印象が6以上の場合、好印象+2\n（レッスン内3回）",
    },
)

LOGIC_DEFAULT_P_ITEM_BY_PID: Dict[int, int] = {
    3: 11,
    5: 15,
    6: 17,
    8: 21,
    12: 29,
    14: 33,
    15: 35,
    17: 39,
    21: 47,
    23: 51,
    24: 53,
    26: 57,
    28: 80,
    29: 83,
    30: 85,
    33: 93,
    35: 98,
    38: 108,
    40: 112,
    41: 116,
    42: 118,
    47: 130,
    48: 132,
    50: 139,
    52: 145,
    54: 152,
    55: 154,
    62: 175,
    68: 192,
    72: 208,
    73: 210,
    76: 217,
    81: 231,
    87: 249,
    88: 253,
    96: 289,
    98: 297,
    99: 300,
    100: 302,
    103: 311,
    107: 323,
    108: 327,
    110: 333,
    117: 354,
    128: 395,
    153: 480,
    159: 496,
    171: 530,
    174: 536,
    175: 539,
}



ANOMALY_DSL_P_ITEM_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "item_id": 168,
        "p_idol_id": 59,
        "name": "ティーキャディー",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[active] { if:isStrength { score+=5; fixedStamina+=1 }; limit:1 }",
        "description": "アクティブスキルカード使用後、強気の場合、パラメータ+5・体力回復1・（レッスン内1回）",
    },
    {
        "item_id": 169,
        "p_idol_id": 59,
        "name": "ティーキャディー+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[active] { if:isStrength { score+=7; fixedStamina+=3 }; limit:1 }",
        "description": "アクティブスキルカード使用後、強気の場合、パラメータ+7・体力回復3・（レッスン内1回）",
    },
    {
        "item_id": 170,
        "p_idol_id": 60,
        "name": "みんなの憧れ",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:isFullPower { score+=9; genki+=9 }; limit:1 }",
        "description": "スキルカード使用時、全力の場合、パラメータ+9・元気+9・（レッスン内1回）",
    },
    {
        "item_id": 171,
        "p_idol_id": 60,
        "name": "みんなの憧れ+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:isFullPower { score+=18; genki+=9 }; limit:1 }",
        "description": "スキルカード使用時、全力の場合、パラメータ+18・元気+9・（レッスン内1回）",
    },
    {
        "item_id": 172,
        "p_idol_id": 61,
        "name": "新しい、私",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[active] { if:isStrength { score+=8; fixedStamina+=4 }; limit:1 }",
        "description": "アクティブスキルカード使用後、強気の場合、パラメータ+8・体力回復4・（レッスン内1回）",
    },
    {
        "item_id": 173,
        "p_idol_id": 61,
        "name": "新しい、私+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[active] { if:isStrength { score+=12; fixedStamina+=6 }; limit:1 }",
        "description": "アクティブスキルカード使用後、強気の場合、パラメータ+12・体力回復6・（レッスン内1回）",
    },
    {
        "item_id": 184,
        "p_idol_id": 65,
        "name": "あの日のビニール傘",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:cumulativeFullPowerCharge>=5 { fullPowerCharge+=5; holdCard(466) }; limit:1 }",
        "description": "ターン開始時、このレッスン中の累計全力値が5以上の場合、全力値+5・踏切の先にを保留に移動・（レッスン内1回）",
    },
    {
        "item_id": 185,
        "p_idol_id": 65,
        "name": "あの日のビニール傘+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:cumulativeFullPowerCharge>=5 { fullPowerCharge+=8; holdCard(466) }; limit:1 }",
        "description": "ターン開始時、このレッスン中の累計全力値が5以上の場合、全力値+8・踏切の先にを保留に移動・（レッスン内1回）",
    },
    {
        "item_id": 202,
        "p_idol_id": 69,
        "name": "ボクの一部",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==382 & isPreservation { drawCard; halfCostTurns+=1; fixedStamina-=1; target:382 { g.score+=10 } }; limit:3 }",
        "description": "スターライト使用時、温存の場合、スキルカードを引く・消費体力減少1ターン・スターライトのパラメータ値増加+10・固定体力消費1・（レッスン内3回）",
    },
    {
        "item_id": 203,
        "p_idol_id": 69,
        "name": "ボクの一部+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:usedCardBaseId==382 & isPreservation { drawCard(2); halfCostTurns+=1; fixedStamina-=1; target:382 { g.score+=10 } }; limit:3 }",
        "description": "スターライト使用時、温存の場合、スキルカードを2枚引く・消費体力減少1ターン・スターライトのパラメータ値増加+10・固定体力消費1・（レッスン内3回）",
    },
    {
        "item_id": 206,
        "p_idol_id": 71,
        "name": "きみが見つけた私",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==394 { setScoreBuff(0.6,2); fullPowerCharge+=10; fixedStamina-=1 }; limit:1 }",
        "description": "嬉しい誤算使用後、パラメータ上昇量増加60%（2ターン）・全力値+10・固定体力消費1・（レッスン内1回）",
    },
    {
        "item_id": 207,
        "p_idol_id": 71,
        "name": "きみが見つけた私+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==394 { setScoreBuff(0.6,2); fullPowerCharge+=15; fixedStamina-=1 }; limit:1 }",
        "description": "嬉しい誤算使用後、パラメータ上昇量増加60%（2ターン）・全力値+15・固定体力消費1・（レッスン内1回）",
    },
    {
        "item_id": 212,
        "p_idol_id": 74,
        "name": "叶える覚悟",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==380 & countCards[held]>=1 { setStance(preservation); fullPowerCharge+=2; target:held { g.scoreTimes+=1; g.cost-=2 } } limit:1 }",
        "description": "ジャストアピール使用後、保留にあるスキルカードが1枚以上の場合、温存に変更・全力値+2・保留にあるスキルカードのパラメータ上昇回数増加+1・コスト値増加+2・（レッスン内1回）",
    },
    {
        "item_id": 213,
        "p_idol_id": 74,
        "name": "叶える覚悟+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==380 & countCards[held]>=1 { setStance(preservation2); fullPowerCharge+=4; target:held { g.scoreTimes+=1; g.cost-=1 } } limit:1 }",
        "description": "ジャストアピール使用後、保留にあるスキルカードが1枚以上の場合、温存2段階目に変更・全力値+4・保留にあるスキルカードのパラメータ上昇回数増加+1・コスト値増加+1・（レッスン内1回）",
    },
    {
        "item_id": 222,
        "p_idol_id": 77,
        "name": "れんしゅーのしるし",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:cardHasEffect(fullPowerCharge) { genki+=10 }; limit:1 }",
        "description": "全力効果のスキルカード使用時、元気+10・（レッスン内1回）",
    },
    {
        "item_id": 223,
        "p_idol_id": 77,
        "name": "れんしゅーのしるし+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:cardHasEffect(fullPowerCharge) { genki+=13 }; limit:1 }",
        "description": "全力効果のスキルカード使用時、元気+13・（レッスン内1回）",
    },
    {
        "item_id": 224,
        "p_idol_id": 78,
        "name": "あまいくちどけ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:isStrength { setStance(preservation); genki+=2 }; limit:2 }",
        "description": "ターン終了時、強気の場合、温存に変更・元気+2・（レッスン内2回）",
    },
    {
        "item_id": 225,
        "p_idol_id": 78,
        "name": "あまいくちどけ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:isStrength { setStance(preservation); genki+=5 }; limit:2 }",
        "description": "ターン終了時、強気の場合、温存に変更・元気+5・（レッスン内2回）",
    },
    {
        "item_id": 229,
        "p_idol_id": 80,
        "name": "勝利の1枚",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:isStrength { genki+=6 }; limit:2 }",
        "description": "ターン開始後、強気の場合、元気+6・（レッスン内2回）",
    },
    {
        "item_id": 230,
        "p_idol_id": 80,
        "name": "勝利の1枚+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:isStrength { genki+=8 }; limit:2 }",
        "description": "ターン開始後、強気の場合、元気+8・（レッスン内2回）",
    },
    {
        "item_id": 234,
        "p_idol_id": 82,
        "name": "まあるい春色",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:stanceChanged { if:isFullPower & strengthTimes>=1 { target:effect(fullPowerCharge) & active { g.score+=11 }; fixedStamina-=2; at:turn { setStance(preservation2); limit:1 } } limit:2 }",
        "description": "全力になった時、強気になった回数が1回以上の場合、全力効果のアクティブスキルカードのパラメータ値増加+11・次のターン、温存2段階目に変更・固定体力消費2・（レッスン内2回）",
    },
    {
        "item_id": 235,
        "p_idol_id": 82,
        "name": "まあるい春色+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:stanceChanged { if:isFullPower & strengthTimes>=1 { target:effect(fullPowerCharge) & active { g.score+=11 }; at:turn { setStance(preservation2); limit:1 } } limit:2 }",
        "description": "全力になった時、強気になった回数が1回以上の場合、全力効果のアクティブスキルカードのパラメータ値増加+11・次のターン、温存2段階目に変更・（レッスン内2回）",
    },
    {
        "item_id": 237,
        "p_idol_id": 83,
        "name": "小さな銀河",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed[mental] { if:stance==strength2 { target:mental { g.genki+=4 }; fixedStamina-=2 } limit:3 }",
        "description": "メンタルスキルカード使用時、強気2段階目の場合、メンタルスキルカードの元気値増加+4・固定体力消費2・（レッスン内3回）",
    },
    {
        "item_id": 238,
        "p_idol_id": 83,
        "name": "小さな銀河+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed[mental] { if:stance==strength2 { target:mental { g.genki+=4 }; fixedStamina-=1 } limit:3 }",
        "description": "メンタルスキルカード使用時、強気2段階目の場合、メンタルスキルカードの元気値増加+4・固定体力消費1・（レッスン内3回）",
    },
    {
        "item_id": 240,
        "p_idol_id": 84,
        "name": "積み重ねた努力",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:cumulativeFullPowerCharge>=5 { genki+=6 }; limit:2 }",
        "description": "ターン開始時、このレッスン中の累計全力値が5以上の場合、元気+6・（レッスン内2回）",
    },
    {
        "item_id": 241,
        "p_idol_id": 84,
        "name": "積み重ねた努力+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:cumulativeFullPowerCharge>=5 { genki+=8 }; limit:2 }",
        "description": "ターン開始時、このレッスン中の累計全力値が5以上の場合、元気+8・（レッスン内2回）",
    },
    {
        "item_id": 246,
        "p_idol_id": 86,
        "name": "運命の出逢い",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:isFullPower { genki+=10; fullPowerCharge+=3; fixedStamina-=3; target:hand { g.score+=10 }; at:turn { setStance(preservation); limit:1 } } limit:1 }",
        "description": "ターン開始後、全力の場合、元気+10・全力値+3・手札のパラメータ値増加+10・次のターン、温存に変更・固定体力消費3・（レッスン内1回）",
    },
    {
        "item_id": 247,
        "p_idol_id": 86,
        "name": "運命の出逢い+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:isFullPower { genki+=10; fullPowerCharge+=3; target:hand { g.score+=10 }; at:turn { setStance(preservation); limit:1 } } limit:1 }",
        "description": "ターン開始後、全力の場合、元気+10・全力値+3・手札のパラメータ値増加+10・次のターン、温存に変更・（レッスン内1回）",
    },
    {
        "item_id": 257,
        "p_idol_id": 90,
        "name": "雨上がりの虹",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[mental] { if:stance==preservation2 { setEnthusiasmBonus(4); fixedStamina-=1 }; limit:4 }",
        "description": "メンタルスキルカード使用後、温存2段階目の場合、熱意追加+4・固定体力消費1・（レッスン内4回）",
    },
    {
        "item_id": 258,
        "p_idol_id": 90,
        "name": "雨上がりの虹+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[mental] { if:stance==preservation2 { setEnthusiasmBonus(4) }; limit:4 }",
        "description": "メンタルスキルカード使用後、温存2段階目の場合、熱意追加+4・（レッスン内4回）",
    },
    {
        "item_id": 261,
        "p_idol_id": 91,
        "name": "休憩中のおやつ",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:cardHasEffect(preservation) & isFullPower { score+=floor(cumulativeFullPowerCharge*0.6) }; limit:3 }",
        "description": "温存効果のスキルカード使用後、全力の場合、累積全力値の60%分パラメータ上昇・（レッスン内3回）",
    },
    {
        "item_id": 262,
        "p_idol_id": 91,
        "name": "休憩中のおやつ+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:cardHasEffect(preservation) & isFullPower { score+=floor(cumulativeFullPowerCharge*0.6) } }",
        "description": "温存効果のスキルカード使用後、全力の場合、累積全力値の60%分パラメータ上昇",
    },
    {
        "item_id": 263,
        "p_idol_id": 92,
        "name": "そよ風に揺れる髪飾り",
        "rarity": "SR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[active] { setStance(preservation); fixedStamina-=2; target:effect(strength) { g.score+=3 } limit:2 }",
        "description": "アクティブスキルカード使用後、温存に変更・強気効果のスキルカードのパラメータ値増加+3・固定体力消費2・（レッスン内2回）",
    },
    {
        "item_id": 264,
        "p_idol_id": 92,
        "name": "そよ風に揺れる髪飾り+",
        "rarity": "SR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[active] { setStance(preservation); fixedStamina-=2; target:effect(strength) { g.score+=3 } limit:3 }",
        "description": "アクティブスキルカード使用後、温存に変更・強気効果のスキルカードのパラメータ値増加+3・固定体力消費2・（レッスン内3回）",
    },
    {
        "item_id": 265,
        "p_idol_id": 93,
        "name": "いつもの持ち物",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:cardHasEffect(preservation) & isFullPower { score+=cumulativeFullPowerCharge*1.4; fixedStamina-=1 } }",
        "description": "温存効果のスキルカード使用後、全力の場合、累積全力値の140%分パラメータ上昇・固定体力消費1",
    },
    {
        "item_id": 266,
        "p_idol_id": 93,
        "name": "いつもの持ち物+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:cardHasEffect(preservation) & isFullPower { score+=cumulativeFullPowerCharge*1.4 } }",
        "description": "温存効果のスキルカード使用後、全力の場合、累積全力値の140%分パラメータ上昇",
    },
    {
        "item_id": 280,
        "p_idol_id": 94,
        "name": "伝説のidol装備",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:stanceChanged { if:isDirectEffect & isStrength & genki>=50 { score+=genki*4.4; genki=0; fixedStamina-=2 }; limit:2 }",
        "description": "直接効果で強気になった時、元気が50以上の場合、元気の440%分パラメータ上昇させ、元気を0にする・固定体力消費2・（レッスン内2回）",
    },
    {
        "item_id": 281,
        "p_idol_id": 94,
        "name": "伝説のidol装備+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:stanceChanged { if:isDirectEffect & isStrength & genki>=50 { score+=genki*5; genki=0 }; limit:2 }",
        "description": "直接効果で強気になった時、元気が50以上の場合、元気の500%分パラメータ上昇させ、元気を0にする・（レッスン内2回）",
    },
    {
        "item_id": 307,
        "p_idol_id": 102,
        "name": "原点へのチケット",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:staminaDecreased { if:parentPhase==processCost { setEnthusiasmBuff(0.4) }; limit:3 }",
        "description": "スキルカードコストで体力減少時、熱意増加+40%・（レッスン内3回）",
    },
    {
        "item_id": 308,
        "p_idol_id": 102,
        "name": "原点へのチケット+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:staminaDecreased { if:parentPhase==processCost { setEnthusiasmBuff(0.6) }; limit:3 }",
        "description": "スキルカードコストで体力減少時、熱意増加+60%・（レッスン内3回）",
    },
    {
        "item_id": 315,
        "p_idol_id": 105,
        "name": "夢見る星",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:isFullPower & turnCardsUsed%3==2 { setFullPowerChargeBuff(0.5,1); fixedStamina-=1 }; group:1 }; at:cardUsed { if:isFullPower & turnCardsUsed%3==2 { at:turn { setStance(preservation2); limit:1 } }; group:11 }",
        "description": "全力の場合、ターン内にスキルカードを3回使用するごとに、全力値増加量増加+50%（1ターン）・固定体力消費1・次のターン、温存2段階目に変更",
    },
    {
        "item_id": 316,
        "p_idol_id": 105,
        "name": "夢見る星+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:isFullPower & turnCardsUsed%3==2 { setFullPowerChargeBuff(0.5,1) }; group:1 }; at:cardUsed { if:isFullPower & turnCardsUsed%3==2 { at:turn { setStance(preservation2); limit:1 } }; group:11 }",
        "description": "全力の場合、ターン内にスキルカードを3回使用するごとに、全力値増加量増加+50%（1ターン）・次のターン、温存2段階目に変更",
    },
    {
        "item_id": 329,
        "p_idol_id": 109,
        "name": "たこやきテクノドッグ",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:stanceChanged { if:prevStance==fullPower & countCards[removed & 604]>=1 { target:604 { g.fullPowerCharge+=2; g.score+=5; g.typedCost-=2 }; holdCard[removed](604) } limit:3 }",
        "description": "全力を解除後、除外にあるでこれーとまじっくが1枚以上の場合、でこれーとまじっくを保留に移動・でこれーとまじっくの全力値増加+2・パラメータ値増加+5・体力消費コスト値増加+2・（レッスン内3回）",
    },
    {
        "item_id": 330,
        "p_idol_id": 109,
        "name": "たこやきテクノドッグ+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:stanceChanged { if:prevStance==fullPower & countCards[removed & 604]>=1 { target:604 { g.fullPowerCharge+=2; g.score+=12; g.typedCost-=2 }; holdCard[removed](604) } limit:3 }",
        "description": "全力を解除後、除外にあるでこれーとまじっくが1枚以上の場合、でこれーとまじっくを保留に移動・でこれーとまじっくの全力値増加+2・パラメータ値増加+12・体力消費コスト値増加+2・（レッスン内3回）",
    },
    {
        "item_id": 341,
        "p_idol_id": 112,
        "name": "ごちゃまぜパッション",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:isStrength { setStance(preservation); genki+=6 }; limit:1 }",
        "description": "ターン開始時、強気の場合、温存に変更・元気+6・（レッスン内1回）",
    },
    {
        "item_id": 342,
        "p_idol_id": 112,
        "name": "ごちゃまぜパッション+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:isStrength { setStance(preservation); genki+=10 }; limit:1 }",
        "description": "ターン開始時、強気の場合、温存に変更・元気+10・（レッスン内1回）",
    },
    {
        "item_id": 352,
        "p_idol_id": 116,
        "name": "はばたくブローチ",
        "rarity": "R",
        "upgraded": False,
        "effects_dsl": "at:stanceChanged { if:isDirectEffect & isStrength { setEnthusiasmBonus(3) }; limit:1 }",
        "description": "直接効果で強気になった時、熱意追加+3・（レッスン内1回）",
    },
    {
        "item_id": 353,
        "p_idol_id": 116,
        "name": "はばたくブローチ+",
        "rarity": "R",
        "upgraded": True,
        "effects_dsl": "at:stanceChanged { if:isDirectEffect & isStrength { setEnthusiasmBonus(5) }; limit:1 }",
        "description": "直接効果で強気になった時、熱意追加+5・（レッスン内1回）",
    },
    {
        "item_id": 360,
        "p_idol_id": 119,
        "name": "地球とランデブー！",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:stanceChangedTimes>=4 { moveRandomToHand[effect(preservation) & (deck | discarded)]; target:634 { g.scoreTimes+=1; g.score+=10; g.cost-=4 } } limit:2 }",
        "description": "ターン開始後、指針を変更した回数が4回以上の場合、ランダムな山札か捨札の温存効果のスキルカードを手札に移動・グーチョキパーデポンのパラメータ上昇回数増加+1・パラメータ値増加+10・コスト値増加+4・（レッスン内2回）",
    },
    {
        "item_id": 361,
        "p_idol_id": 119,
        "name": "地球とランデブー！+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:stanceChangedTimes>=4 { moveRandomToHand[effect(preservation) & (deck | discarded)]; target:634 { g.scoreTimes+=1; g.score+=15; g.cost-=3 } } limit:2 }",
        "description": "ターン開始後、指針を変更した回数が4回以上の場合、ランダムな山札か捨札の温存効果のスキルカードを手札に移動・グーチョキパーデポンのパラメータ上昇回数増加+1・パラメータ値増加+15・コスト値増加+3・（レッスン内2回）",
    },
    {
        "item_id": 364,
        "p_idol_id": 120,
        "name": "交わした約束",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:fullPowerCharge>=10 { holdCard(638); genki+=5; at:turn { setFullPowerChargeBuff(0.5, 1); limit:1 } } limit:2 }",
        "description": "ターン終了時、全力値が10以上の場合、あふれ出る想いを保留に移動・元気+5・次のターン、全力値増加量増加+50%（1ターン）・（レッスン内2回）",
    },
    {
        "item_id": 365,
        "p_idol_id": 120,
        "name": "交わした約束+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:fullPowerCharge>=10 { holdCard(638); genki+=5; at:turn { setFullPowerChargeBuff(0.5, 1); limit:1 } } limit:3 }",
        "description": "ターン終了時、全力値が10以上の場合、あふれ出る想いを保留に移動・元気+5・次のターン、全力値増加量増加+50%（1ターン）・（レッスン内3回）",
    },
    {
        "item_id": 381,
        "p_idol_id": 123,
        "name": "憧れのはじまり",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:stanceChanged { if:isFullPower { nullifyCostActiveCards+=1; target:mental { g.genki+=4 } } limit:2 }",
        "description": "全力になった時、次に使用したアクティブスキルカードの消費体力を0にする（1回）・メンタルスキルカードの元気値増加+4・（レッスン内2回）",
    },
    {
        "item_id": 382,
        "p_idol_id": 123,
        "name": "憧れのはじまり+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:stanceChanged { if:isFullPower { nullifyCostActiveCards+=1; target:mental { g.genki+=5 } } limit:3 }",
        "description": "全力になった時、次に使用したアクティブスキルカードの消費体力を0にする（1回）・メンタルスキルカードの元気値増加+5・（レッスン内3回）",
    },
    {
        "item_id": 399,
        "p_idol_id": 129,
        "name": "ユートピアへの誘い",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:stanceChanged { if:isDirectEffect & isStrength & fullPowerCharge>=5 { genki+=4; fullPowerCharge-=2; target:active { g.score+=3 }; at:turn { drawCard; limit:1 } } }",
        "description": "直接効果で強気になった時、全力値が5以上の場合、元気+4・アクティブスキルカードのパラメータ値増加+3・全力値低下2・次のターン、スキルカードを引く",
    },
    {
        "item_id": 400,
        "p_idol_id": 129,
        "name": "ユートピアへの誘い+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:stanceChanged { if:isDirectEffect & isStrength & fullPowerCharge>=5 { genki+=6; fullPowerCharge-=2; target:active { g.score+=3 }; at:turn { drawCard; limit:1 } } }",
        "description": "直接効果で強気になった時、全力値が5以上の場合、元気+6・アクティブスキルカードのパラメータ値増加+3・全力値低下2・次のターン、スキルカードを引く",
    },
    {
        "item_id": 408,
        "p_idol_id": 133,
        "name": "あさり先生のおまもり",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:everyTurn { if:turnsElapsed%4==3 { moveRandomToTopOfDeck[baseId(793)] } }",
        "description": "4ターンごとに、アイドル固有スキルカードを山札の一番上に移動",
    },
    {
        "item_id": 411,
        "p_idol_id": 135,
        "name": "あたしたちの約束",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:endOfTurn { if:cumulativeFullPowerCharge>=13 { target:797 { g.scoreTimes+=1 }; fixedStamina-=1; at:turn { moveRandomToHand[baseId(797)]; limit:1 } }; limit:2 }",
        "description": "ターン終了時、このレッスン中の累計全力値が13以上の場合、いつもあなたの隣でのパラメータ上昇回数増加+1・固定体力消費1・次のターン、いつもあなたの隣でを手札に移動・（レッスン内2回）",
    },
    {
        "item_id": 412,
        "p_idol_id": 135,
        "name": "あたしたちの約束+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:endOfTurn { if:cumulativeFullPowerCharge>=13 { target:797 { g.scoreTimes+=1 }; at:turn { moveRandomToHand[baseId(797)]; limit:1 } }; limit:2 }",
        "description": "ターン終了時、このレッスン中の累計全力値が13以上の場合、いつもあなたの隣でのパラメータ上昇回数増加+1・次のターン、いつもあなたの隣でを手札に移動・（レッスン内2回）",
    },
    {
        "item_id": 419,
        "p_idol_id": 137,
        "name": "夜空を従える花",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:stance!=none & cardHasEffect(strength) { effectCounter+=1; if:effectCounter%3==2 { setStance(leisure); setEnthusiasmBuff(0.4,1); genki+=3; limit:5 } } }",
        "description": "いずれかの指針の場合、強気効果のスキルカード使用後3回ごとに、のんびりに変更・熱意増加+40%（1ターン）・元気+3・（レッスン内5回）",
    },
    {
        "item_id": 420,
        "p_idol_id": 137,
        "name": "夜空を従える花+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:stance!=none & cardHasEffect(strength) { effectCounter+=1; if:effectCounter%3==2 { setStance(leisure); setEnthusiasmBuff(0.4,1); genki+=3 } } }",
        "description": "いずれかの指針の場合、強気効果のスキルカード使用後3回ごとに、のんびりに変更・熱意増加+40%（1ターン）・元気+3",
    },
    {
        "item_id": 450,
        "p_idol_id": 143,
        "name": "揺れ動く想い",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed[active] { if:strengthTimes>=4 { setStance(strength); setEnthusiasmBonus(3,1) } }",
        "description": "アクティブスキルカード使用時、強気になった回数が4回以上の場合、・強気に変更・熱意追加+3（1ターン）",
    },
    {
        "item_id": 451,
        "p_idol_id": 143,
        "name": "揺れ動く想い+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed[active] { if:strengthTimes>=3 { setStance(strength); setEnthusiasmBonus(3,1) } }",
        "description": "アクティブスキルカード使用時、強気になった回数が3回以上の場合、・強気に変更・熱意追加+3（1ターン）",
    },
    {
        "item_id": 454,
        "p_idol_id": 144,
        "name": "あこがれチャージャー",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:stanceChanged { if:isFullPower { setFullPowerEffectBuff(0.25); limit:4 } }",
        "description": "全力になった時、・全力強化+25%・（レッスン内4回）",
    },
    {
        "item_id": 455,
        "p_idol_id": 144,
        "name": "あこがれチャージャー+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:stanceChanged { if:isFullPower { setFullPowerEffectBuff(0.35); limit:4 } }",
        "description": "全力になった時、・全力強化+35%・（レッスン内4回）",
    },
    {
        "item_id": 463,
        "p_idol_id": 147,
        "name": "火花散るナイトキラー",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:stanceChanged { if:isFullPower & fullPowerCharge>=10 { genki+=6; fullPowerCharge+=6; target:all { g.score+=3 }; limit:2 } }",
        "description": "全力になった時、全力値が10以上の場合、・元気+6・全力値+6・すべてのスキルカードのパラメータ値増加+3・（レッスン内2回）",
    },
    {
        "item_id": 464,
        "p_idol_id": 147,
        "name": "火花散るナイトキラー+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:stanceChanged { if:isFullPower & fullPowerCharge>=10 { genki+=6; fullPowerCharge+=6; target:all { g.score+=3 }; limit:3 } }",
        "description": "全力になった時、全力値が10以上の場合、・元気+6・全力値+6・すべてのスキルカードのパラメータ値増加+3・（レッスン内3回）",
    },
    {
        "item_id": 465,
        "p_idol_id": 148,
        "name": "不屈の輝き",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed[baseId(849)] { if:preservationTimes>=2 { target:849 { g.score+=100 }; at:turn { drawCard; limit:1 }; fixedStamina-=3 }; limit:2 }",
        "description": "手を伸ばした先に使用後、温存になった回数が2回以上の場合、・手を伸ばした先にのパラメータ値増加+100・次のターン、スキルカードを引く・固定体力消費3・（レッスン内2回）",
    },
    {
        "item_id": 466,
        "p_idol_id": 148,
        "name": "不屈の輝き+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed[baseId(849)] { if:preservationTimes>=2 { target:849 { g.score+=100 }; at:turn { drawCard; limit:1 } }; limit:2 }",
        "description": "手を伸ばした先に使用後、温存になった回数が2回以上の場合、・手を伸ばした先にのパラメータ値増加+100・次のターン、スキルカードを引く・（レッスン内2回）",
    },
    {
        "item_id": 469,
        "p_idol_id": 149,
        "name": "夏を編んだ影",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:cardUsed { if:cardHasEffect(strength) & stance==strength2 { setStrengthEffectBuff(0.35); at:turn { setStance(preservation); limit:1 } }; limit:2 }",
        "description": "強気効果のスキルカード使用時、強気2段階目の場合、・強気強化+35%・次のターン、温存に変更・（レッスン内2回）",
    },
    {
        "item_id": 470,
        "p_idol_id": 149,
        "name": "夏を編んだ影+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:cardUsed { if:cardHasEffect(strength) & stance==strength2 { setStrengthEffectBuff(0.6); at:turn { setStance(preservation); limit:1 } }; limit:2 }",
        "description": "強気効果のスキルカード使用時、強気2段階目の場合、・強気強化+60%・次のターン、温存に変更・（レッスン内2回）",
    },
    {
        "item_id": 488,
        "p_idol_id": 156,
        "name": "止まない嵐",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { setFullPowerChargeBuff(0.25,1); setStance(preservation); genki+=2; doubleBuffCostTurns+=1 }",
        "description": "ターン開始時、・全力値増加量増加+25%（1ターン）・温存に変更・元気+2・強化状態コスト増加1ターン",
    },
    {
        "item_id": 489,
        "p_idol_id": 156,
        "name": "止まない嵐+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { setFullPowerChargeBuff(0.4,1); setStance(preservation); genki+=2; doubleBuffCostTurns+=1 }",
        "description": "ターン開始時、・全力値増加量増加+40%（1ターン）・温存に変更・元気+2・強化状態コスト増加1ターン",
    },
    {
        "item_id": 491,
        "p_idol_id": 157,
        "name": "小悪魔の色気",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:startOfTurn { if:isFullPower { genki+=7; fullPowerCharge+=1 }; limit:2 }",
        "description": "ターン開始時、全力の場合、・元気+7・全力値+1・（レッスン内2回）",
    },
    {
        "item_id": 492,
        "p_idol_id": 157,
        "name": "小悪魔の色気+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfTurn { if:isFullPower { genki+=7; fullPowerCharge+=2 }; limit:2 }",
        "description": "ターン開始時、全力の場合、・元気+7・全力値+2・（レッスン内2回）",
    },
    {
        "item_id": 504,
        "p_idol_id": 161,
        "name": "ヒーローの輝き",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterStartOfTurn { if:cumulativeFullPowerCharge>=10 { genki+=4; setScoreBuff(0.25); moveRandomToHand[baseId(911) & (deck | discarded)] }; limit:1 }",
        "description": "ターン開始後、このレッスン中の累計全力値が10以上の場合、・元気+4・パラメータ上昇量増加25%・山札か捨札にある結果としての今1枚を手札に移動・（レッスン内1回）",
    },
    {
        "item_id": 505,
        "p_idol_id": 161,
        "name": "ヒーローの輝き+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterStartOfTurn { if:cumulativeFullPowerCharge>=10 { genki+=11; setScoreBuff(0.25); moveRandomToHand[baseId(911) & (deck | discarded)] }; limit:1 }",
        "description": "ターン開始後、このレッスン中の累計全力値が10以上の場合、・元気+11・パラメータ上昇量増加25%・山札か捨札にある結果としての今1枚を手札に移動・（レッスン内1回）",
    },
    {
        "item_id": 506,
        "p_idol_id": 162,
        "name": "夢見る輝き",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==917 { moveRandomToTopOfDeck[removed & baseId(917)]; fixedStamina-=1 }; limit:3 }",
        "description": "わずかずつの歩み使用後、・除外にあるわずかずつの歩み1枚を山札の一番上に移動・固定体力消費1・（レッスン内3回）",
    },
    {
        "item_id": 507,
        "p_idol_id": 162,
        "name": "夢見る輝き+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:usedCardBaseId==917 { moveRandomToTopOfDeck[removed & baseId(917)]; genki+=2 }; limit:3 }",
        "description": "わずかずつの歩み使用後、・除外にあるわずかずつの歩み1枚を山札の一番上に移動・元気+2・（レッスン内3回）",
    },
    {
        "item_id": 522,
        "p_idol_id": 168,
        "name": "轟く名前",
        "rarity": "SSR",
        "upgraded": False,
        "effects_dsl": "at:afterCardUsed { if:fullPowerTimes>=1 & cardHasEffect(strength) { effectCounter+=1; if:effectCounter%3==2 { setStance(preservation2); setStrengthEffectBuff(0.3); genki+=6; limit:2 } } }",
        "description": "全力になった回数が1回以上の場合、強気効果のスキルカード使用後3回ごとに、・温存2段階目に変更・強気強化+30%・元気+6・（レッスン内2回）",
    },
    {
        "item_id": 523,
        "p_idol_id": 168,
        "name": "轟く名前+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:afterCardUsed { if:fullPowerTimes>=1 & cardHasEffect(strength) { effectCounter+=1; if:effectCounter%3==2 { setStance(preservation2); setStrengthEffectBuff(0.3); genki+=14; limit:2 } } }",
        "description": "全力になった回数が1回以上の場合、強気効果のスキルカード使用後3回ごとに、・温存2段階目に変更・強気強化+30%・元気+14・（レッスン内2回）",
    },
    {
        "item_id": 533,
        "p_idol_id": 172,
        "name": "踏み出した輝き+",
        "rarity": "SSR",
        "upgraded": True,
        "effects_dsl": "at:startOfStage { setStance(preservation); setFullPowerChargeAdditionBuff(5,2); genki+=10; noFullPowerTurns+=2; poorConditionTurns+=2; limit:1 }; at:endOfTurn { holdSelectedUpto[deck | discarded](2); limit:1 }",
        "description": "レッスン開始後、・温存に変更・全力値増加量追加+5（2ターン）・元気+10・全力変更不可2ターン・スランプ2ターン・このターンのターン終了時、山札か捨札にあるスキルカードを2枚まで選択し、保留に移動・（レッスン内1回）",
    },
)

ANOMALY_DEFAULT_P_ITEM_BY_PID: Dict[int, int] = {
    59: 168,
    60: 170,
    61: 172,
    65: 184,
    69: 202,
    71: 206,
    74: 212,
    77: 222,
    78: 224,
    80: 229,
    82: 234,
    83: 237,
    84: 240,
    86: 246,
    90: 257,
    91: 261,
    92: 263,
    93: 265,
    94: 280,
    102: 307,
    105: 315,
    109: 329,
    112: 341,
    116: 352,
    119: 360,
    120: 364,
    123: 381,
    129: 399,
    133: 408,
    135: 411,
    137: 419,
    143: 450,
    144: 454,
    147: 463,
    148: 465,
    149: 469,
    156: 488,
    157: 491,
    161: 504,
    162: 506,
    168: 522,
    172: 533,
}

def _build_dsl_p_item_configs(specs: Tuple[Dict[str, Any], ...]) -> Dict[int, "PItemConfig"]:
    """Instantiate stage PItemConfig objects for a tuple of DSL-driven P-item specs."""
    from demo.sim.battle_simulator import PItemConfig

    configs: Dict[int, PItemConfig] = {}
    for spec in specs:
        blocks = parse_p_item_dsl(spec["effects_dsl"])
        counting_limits = [blk.get("limit") for blk in blocks if blk.get("counts_as_p_item_trigger", True)]
        max_triggers: Optional[int] = None
        if len(counting_limits) == 1 and counting_limits[0] is not None:
            max_triggers = int(counting_limits[0])
        elif len(counting_limits) > 1 and all(lim is not None for lim in counting_limits):
            max_triggers = sum(int(lim) for lim in counting_limits if lim is not None)
        item_id = int(spec["item_id"])
        configs[item_id] = PItemConfig(
            item_id=item_id,
            name=str(spec["name"]),
            rarity=str(spec["rarity"]),
            mode="stage",
            source_type="pIdol",
            description=str(spec["description"]),
            dsl_effects=str(spec["effects_dsl"]),
            max_triggers=max_triggers,
        )
    return configs


def build_sense_dsl_p_item_configs() -> Dict[int, "PItemConfig"]:
    """Instantiate stage PItemConfig objects for all 101 DSL-driven Sense P-items."""
    return _build_dsl_p_item_configs(SENSE_DSL_P_ITEM_SPECS)


def build_logic_dsl_p_item_configs() -> Dict[int, "PItemConfig"]:
    """Instantiate stage PItemConfig objects for all 94 DSL-driven Logic P-items."""
    return _build_dsl_p_item_configs(LOGIC_DSL_P_ITEM_SPECS)


def build_anomaly_dsl_p_item_configs() -> Dict[int, "PItemConfig"]:
    """Instantiate stage PItemConfig objects for all 81 DSL-driven Anomaly P-items."""
    return _build_dsl_p_item_configs(ANOMALY_DSL_P_ITEM_SPECS)


_PID_REQUIRED_TRIGGER_BASE_IDS: Dict[int, frozenset[int]] = {}
for _spec_group in (LOGIC_DSL_P_ITEM_SPECS, SENSE_DSL_P_ITEM_SPECS, ANOMALY_DSL_P_ITEM_SPECS):
    for _sp in _spec_group:
        _pid_raw = _sp.get("p_idol_id")
        if _pid_raw is None:
            continue
        _dsl_s = str(_sp.get("effects_dsl") or "")
        _hits = [int(m) for m in re.findall(r"\busedCardBaseId\s*==\s*(\d+)", _dsl_s)]
        _hits.extend(int(m) for m in re.findall(r"\[baseId\((\d+)\)\]", _dsl_s))
        if _hits:
            _pid_i = int(_pid_raw)
            _prev = _PID_REQUIRED_TRIGGER_BASE_IDS.get(_pid_i, frozenset())
            _PID_REQUIRED_TRIGGER_BASE_IDS[_pid_i] = _prev | frozenset(_hits)


def get_required_trigger_card_base_ids(p_idol_id: Optional[int]) -> frozenset[int]:
    """Return card base_ids explicitly required by the idol's unique P-item (`usedCardBaseId==N`)."""
    if p_idol_id is None:
        return frozenset()
    try:
        return _PID_REQUIRED_TRIGGER_BASE_IDS.get(int(p_idol_id), frozenset())
    except (TypeError, ValueError):
        return frozenset()


_UNSUPPORTED_STAGE_DSL_TOKENS: frozenset[str] = frozenset()


def _collect_dsl_tokens(node: Any, out: set[str]) -> None:
    if isinstance(node, list):
        for x in node:
            _collect_dsl_tokens(x, out)
    elif isinstance(node, dict):
        if node.get("phase"):
            out.add(str(node["phase"]))
        t = node.get("type")
        if t == "call" and node.get("name"):
            out.add(str(node["name"]))
        elif t == "assignment" and node.get("lhs"):
            out.add(str(node["lhs"]))
        elif t == "identifier" and node.get("name"):
            out.add(str(node["name"]))
        for v in node.values():
            if isinstance(v, (dict, list)):
                _collect_dsl_tokens(v, out)


def build_non_pidol_stage_p_item_configs() -> Dict[int, "PItemConfig"]:
    """Instantiate stage PItemConfig objects for compatible non-pIdol P-items."""
    from demo.sim.battle_simulator import PItemConfig
    from demo.vision.non_pidol_p_item_defs import NON_PIDOL_KNOWN_P_ITEM_DEFS

    configs: Dict[int, PItemConfig] = {}
    for spec in NON_PIDOL_KNOWN_P_ITEM_DEFS:
        if str(spec.get("mode") or "") != "stage":
            continue
        eff = str(spec.get("effects_dsl") or "").strip()
        if not eff:
            continue
        try:
            blocks = parse_p_item_dsl(eff)
        except Exception:
            continue
        tokens: set[str] = set()
        _collect_dsl_tokens(blocks, tokens)
        if tokens & _UNSUPPORTED_STAGE_DSL_TOKENS:
            continue
        counting_limits = [blk.get("limit") for blk in blocks if blk.get("counts_as_p_item_trigger", True)]
        max_triggers: Optional[int] = None
        if len(counting_limits) == 1 and counting_limits[0] is not None:
            max_triggers = int(counting_limits[0])
        elif len(counting_limits) > 1 and all(lim is not None for lim in counting_limits):
            max_triggers = sum(int(lim) for lim in counting_limits if lim is not None)
        item_id = int(spec["item_id"])
        configs[item_id] = PItemConfig(
            item_id=item_id,
            name=str(spec["name"]),
            rarity=str(spec.get("rarity") or "SSR"),
            mode="stage",
            source_type=str(spec.get("source_type") or "support"),
            description=str(spec.get("description") or ""),
            dsl_effects=eff,
            max_triggers=max_triggers,
        )
    return configs
