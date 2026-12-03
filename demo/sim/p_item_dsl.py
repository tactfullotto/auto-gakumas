"""Generic recursive-descent P-item DSL parser and Sense P-item specifications."""

from __future__ import annotations

from dataclasses import dataclass
import functools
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
            while i < n and (src[i].isalnum() or src[i] == "_"):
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
        if self._peek().kind == "LBRACK":
            self._consume("LBRACK")
            sub = str(self._consume("IDENT").value)
            self._consume("RBRACK")
            phase = _PHASE_BRACKET_MAP.get((phase, sub), f"{sub}{phase[0].upper()}{phase[1:]}")
        self._consume("LBRACE")
        body = self._parse_body()
        self._consume("RBRACE")
        return self._compile_trigger_body(phase, [], body)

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
}


def build_sense_dsl_p_item_configs() -> Dict[int, "PItemConfig"]:
    """Instantiate stage PItemConfig objects for all 101 DSL-driven Sense P-items."""
    from demo.sim.battle_simulator import PItemConfig

    configs: Dict[int, PItemConfig] = {}
    for spec in SENSE_DSL_P_ITEM_SPECS:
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


_UNSUPPORTED_STAGE_DSL_TOKENS = frozenset({
    "fullPowerChargeIncreased",
    "stanceChanged",
    "setEnthusiasmBonus",
    "isFullPower",
    "isPreservation",
    "isStrength",
    "preservation2",
    "stanceChangedTimes",
    "strengthTimes",
    "setStance",
})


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
