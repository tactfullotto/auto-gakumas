"""
Game rules and cost/playability evaluation engine for Gakumas.
"""

import math
import re
from typing import Any, Dict, Optional, Set, Tuple


def ceil_int(value: float) -> int:
    """Global Gakumas round-up rule: any positive fractional remainder rounds up
    (e.g. 1.1 -> 2, 1.6 -> 2, 2.0 -> 2) while suppressing IEEE-754 float noise.
    """
    v = float(value)
    rounded = round(v)
    if abs(v - rounded) < 1e-9:
        return int(rounded)
    return math.ceil(v)


_AT_PHASE_PREFIX_RE = re.compile(r"\bat\s*:[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]*\])?\s*\{")


def strip_phased_dsl_blocks(dsl: str) -> str:
    """Remove all `at:<phase>[...]{...}` blocks using balanced brace matching."""
    if not dsl or "at:" not in dsl:
        return dsl or ""
    out: list[str] = []
    pos = 0
    n = len(dsl)
    while pos < n:
        m = _AT_PHASE_PREFIX_RE.search(dsl, pos)
        if m is None:
            out.append(dsl[pos:])
            break
        out.append(dsl[pos : m.start()])
        i = m.end()
        depth = 1
        while i < n and depth > 0:
            ch = dsl[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        pos = i
    return "".join(out)


def _blocks_have_immediate_card_uses_gain(blocks: Any) -> bool:
    for blk in (blocks or ()):
        if not isinstance(blk, dict) or blk.get("phase"):
            continue
        for act in (blk.get("actions") or ()):
            if (
                isinstance(act, dict)
                and act.get("type") == "assignment"
                and act.get("lhs") == "cardUsesRemaining"
                and act.get("op") == "+="
            ):
                return True
        if blk.get("effects") and _blocks_have_immediate_card_uses_gain(blk["effects"]):
            return True
    return False


def has_immediate_card_uses_gain(dsl_actions: str = "", parsed_effects: Optional[Dict[str, Any]] = None) -> bool:
    """Return True iff card grants `cardUsesRemaining+=` immediately on play (excluding delayed `at:` triggers)."""
    if isinstance(parsed_effects, dict) and isinstance(parsed_effects.get("actions"), list):
        if _blocks_have_immediate_card_uses_gain(parsed_effects.get("actions")):
            return True
        # Fall back to string check only if immediate top-level text was appended post-parse (memory/custom)
        if not dsl_actions:
            return False
    return "cardusesremaining+=" in strip_phased_dsl_blocks(dsl_actions or "").lower()


def _split_top_level_dsl_clauses(dsl_actions: str) -> list[str]:
    """Split DSL string on top-level `;` outside `{...}` and `[...]` nesting."""
    clauses: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    for ch in dsl_actions:
        if ch == "{":
            brace_depth += 1
        elif ch == "}" and brace_depth > 0:
            brace_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch == ";" and brace_depth == 0 and bracket_depth == 0:
            part = "".join(buf).strip()
            if part:
                clauses.append(part)
            buf.clear()
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        clauses.append(tail)
    return clauses


def summarize_dsl_actions(dsl_actions: str) -> str:
    """
    Translates raw DSL action strings into concise, human-and-LLM-readable summaries.
    """
    if not dsl_actions:
        return ""

    actions = _split_top_level_dsl_clauses(dsl_actions)
    summaries = []

    for action in actions:
        # Score
        m = re.match(r"^score\+=(\d+)$", action)
        if m:
            summaries.append(f"得分+{m.group(1)}")
            continue
        m = re.match(r"^score\+=([a-zA-Z]+)\*([\d\.]+)", action)
        if m:
            var_sc, mult_sc = m.group(1), m.group(2)
            if var_sc == "genki":
                summaries.append(f"按护盾(元気)x{mult_sc}得分")
            elif var_sc == "goodConditionTurns":
                pct_sc = int(round(float(mult_sc) * 100))
                summaries.append(f"得分+好调×{pct_sc}%")
            elif var_sc == "goodImpressionTurns":
                pct_sc = int(round(float(mult_sc) * 100))
                summaries.append(f"按好印象×{pct_sc}%得分")
            elif var_sc == "motivation":
                pct_sc = int(round(float(mult_sc) * 100))
                summaries.append(f"按干劲×{pct_sc}%得分")
            else:
                summaries.append(f"得分+{var_sc}x{mult_sc}")
            continue
        m_var_sc = re.match(r"^score\+=([a-zA-Z]+)$", action)
        if m_var_sc:
            var_sc = m_var_sc.group(1)
            if var_sc == "goodImpressionTurns":
                summaries.append("按好印象×100%得分")
                continue
            elif var_sc == "genki":
                summaries.append("按护盾(元気)×100%得分")
                continue
        m_gimb = re.search(r"setGoodImpressionTurnsEffectBuff\(([\d\.]+)(?:,(\d+))?\)", action)
        if m_gimb:
            pct_b = int(round(float(m_gimb.group(1)) * 100))
            dur_b = m_gimb.group(2)
            summaries.append(f"好印象强化+{pct_b}%({dur_b}T)" if dur_b else f"好印象强化+{pct_b}%")
            continue
        m_tr = re.match(
            r"^if:countCards\[([^\]]+)\]\s*>=\s*(\d+)\s*\{\s*([^}]+)\s*\}$",
            action,
        )
        if m_tr:
            tgt_expr = m_tr.group(1)
            thresh = m_tr.group(2)
            inner = summarize_dsl_actions(m_tr.group(3).strip()) or m_tr.group(3).strip()
            has_not_removed = "!removed" in tgt_expr
            has_trouble_tok = bool(re.search(r"\b(?:T|trouble)\b", tgt_expr))
            if has_not_removed and has_trouble_tok:
                summaries.append(f"未除外干扰≥{thresh}→{inner}")
                continue
            if tgt_expr.strip() == "removed":
                summaries.append(f"除外≥{thresh}→{inner}")
                continue

        # Multipliers & timed score buffs
        m_gcm = re.match(r"^goodConditionTurnsMultiplier=([\d\.]+)$", action)
        if m_gcm:
            summaries.append(f"好调效果×{m_gcm.group(1)}")
            continue
        m_cm = re.match(r"^concentrationMultiplier=([\d\.]+)$", action)
        if m_cm:
            summaries.append(f"集中效果×{m_cm.group(1)}")
            continue
        m_sb = re.match(r"^setScoreBuff\(([\d\.]+)(?:,(\d+))?\)$", action)
        if m_sb:
            pct_sb = int(round(float(m_sb.group(1)) * 100))
            dur_sb = m_sb.group(2)
            summaries.append(f"后续得分+{pct_sb}%({dur_sb}T)" if dur_sb else f"后续得分+{pct_sb}%")
            continue
        m_mtop = re.match(r"^moveRandomToTopOfDeck\[([^\]]+)\](?:\((\d+)\))?$", action)
        if m_mtop:
            n_top = m_mtop.group(2) or "1"
            if re.search(r"\bSSR\b", m_mtop.group(1)):
                summaries.append(f"随机{n_top}张SSR置顶")
            else:
                summaries.append(f"随机{n_top}张置顶")
            continue
        m_mstop = re.match(r"^moveSelectedToTopOfDeck\[([^\]]+)\](?:\((\d+)\))?$", action)
        if m_mstop:
            n_top = m_mstop.group(2) or "1"
            summaries.append(f"自选{n_top}张置顶")
            continue
        if action.startswith("at:cardUsed") and "cardHasEffect(goodImpressionTurns)" in action and "setGoodImpressionTurnsTimesBuff" in action:
            summaries.append("好印象≥6每3张好印象卡→好印象追加发动+1(3T)")
            continue
        if action.startswith("at:afterCardUsed") and "goodConditionTurns<=" in action and "score+=" in action:
            m_gc_le = re.search(r"goodConditionTurns<=(\d+)", action)
            m_sc_p = re.search(r"score\+=(\d+)", action)
            m_cm_p = re.search(r"concentrationMultiplier=([\d\.]+)", action)
            gc_txt = m_gc_le.group(1) if m_gc_le else "20"
            sc_txt = m_sc_p.group(1) if m_sc_p else ""
            cm_txt = f"(集中×{m_cm_p.group(1)})" if m_cm_p else ""
            summaries.append(f"好调≤{gc_txt}每2牌追击+{sc_txt}{cm_txt}")
            continue
        if action.startswith("at:turn") and "cardUsesRemaining+=" in action:
            m_cu_n = re.search(r"cardUsesRemaining\+=(\d+)", action)
            m_del = re.search(r"\bdelay\s*:\s*(\d+)", action)
            n_cu = m_cu_n.group(1) if m_cu_n else "1"
            if m_del:
                summaries.append(f"{int(m_del.group(1)) + 1}回合后出牌+{n_cu}")
            else:
                summaries.append(f"下回合出牌+{n_cu}")
            continue
        if action.startswith("at:turn") and "score+=goodConditionTurns" in action:
            m_del = re.search(r"\bdelay\s*:\s*(\d+)", action)
            summaries.append(f"{int(m_del.group(1)) + 1}回合后得分+好调×100%" if m_del else "下回合得分+好调×100%")
            continue
        m_conc_if = re.match(
            r"^if:concentration\s*>=\s*(\d+)\s*\{\s*concentrationMultiplier=([\d\.]+)\s*;\s*score\+=(\d+)\s*\}$",
            action,
        )
        if m_conc_if:
            summaries.append(f"集中≥{m_conc_if.group(1)}→得分+{m_conc_if.group(3)}(集中×{m_conc_if.group(2)})")
            continue

        # Genki & Stamina
        m = re.match(r"^genki/=2\b", action)
        if m:
            summaries.append("护盾减半")
            continue
        m = re.match(r"^genki\+=(\d+)", action)
        if m:
            summaries.append(f"元气+{m.group(1)}")
            continue
        m = re.match(r"^fixedStamina\+=(\d+)", action)
        if m:
            summaries.append(f"体力+{m.group(1)}")
            continue
        m = re.match(r"^fixedStamina\-=(\d+)", action)
        if m:
            summaries.append(f"红血直扣{m.group(1)}")
            continue

        # Buffs
        m = re.match(r"^concentration\+=(\d+)", action)
        if m:
            summaries.append(f"集中+{m.group(1)}")
            continue
        m = re.match(r"^motivation\+=(\d+)", action)
        if m:
            summaries.append(f"干劲+{m.group(1)}")
            continue
        m = re.match(r"^goodConditionTurns=0\b", action)
        if m:
            summaries.append("好调归零")
            continue
        m = re.match(r"^goodConditionTurns\+=(\d+)", action)
        if m:
            summaries.append(f"好调+{m.group(1)}回合")
            continue
        m = re.match(r"^goodImpressionTurns\+=(\d+)", action)
        if m:
            summaries.append(f"好印象+{m.group(1)}回合")
            continue
        m = re.match(r"^perfectConditionTurns\+=(\d+)", action)
        if m:
            summaries.append(f"绝好调+{m.group(1)}回合")
            continue
        m = re.match(r"^fullPowerCharge\+=(\d+)", action)
        if m:
            summaries.append(f"全力充能+{m.group(1)}")
            continue
        m = re.match(r"^cardUsesRemaining\+=(\d+)", action)
        if m:
            summaries.append(f"出牌次数+{m.group(1)}")
            continue

        # Stances & utilities
        if "setStance(strength" in action:
            summaries.append("进入强气姿态")
        elif "setStance(preservation" in action:
            summaries.append("进入温存姿态")
        elif "setStance(fullPower" in action:
            summaries.append("进入全力姿态")
        elif "upgradeHand" in action:
            summaries.append("手牌全部升级")
        elif "exchangeHand" in action:
            summaries.append("重置手牌")
        elif "drawCard" in action:
            summaries.append("抽卡")
        elif "halfCostTurns" in action:
            m_hc = re.search(r"halfCostTurns\+=(\d+)", action)
            summaries.append(f"绿血消耗减半+{m_hc.group(1)}回合" if m_hc else "消耗体力减半")
        elif "doubleCostTurns" in action:
            summaries.append("消耗体力加倍")
        elif "setMetamorphosis" in action:
            summaries.append("变形(支度→披露)")
        elif re.search(r"setScoreDebuff\(([\d\.]+)(?:,(\d+))?\)", action):
            m_sd = re.search(r"setScoreDebuff\(([\d\.]+)(?:,(\d+))?\)", action)
            pct_sd = int(round(float(m_sd.group(1)) * 100))
            dur_sd = m_sd.group(2)
            summaries.append(f"得分-{pct_sd}%({dur_sd}T)" if dur_sd else f"得分-{pct_sd}%")
        elif re.search(r"setConcentrationEffectBuff\(([\d\.]+)(?:,(\d+))?\)", action):
            m_ceb = re.search(r"setConcentrationEffectBuff\(([\d\.]+)(?:,(\d+))?\)", action)
            pct_ceb = int(round(float(m_ceb.group(1)) * 100))
            dur_ceb = m_ceb.group(2)
            summaries.append(f"集中效果+{pct_ceb}%({dur_ceb}T)" if dur_ceb else f"集中效果+{pct_ceb}%")
        elif re.search(r"setConcentrationAdditionBuff\((\d+)(?:,(\d+))?\)", action):
            m_cab = re.search(r"setConcentrationAdditionBuff\((\d+)(?:,(\d+))?\)", action)
            summaries.append(f"集中获得+{m_cab.group(1)}({m_cab.group(2)}T)" if m_cab.group(2) else f"集中获得+{m_cab.group(1)}")
        elif re.search(r"setGoodImpressionTurnsTimesBuff\((\d+)(?:,(\d+))?\)", action):
            m_git = re.search(r"setGoodImpressionTurnsTimesBuff\((\d+)(?:,(\d+))?\)", action)
            summaries.append(
                f"好印象追加发动+{m_git.group(1)}({m_git.group(2)}T)"
                if m_git.group(2)
                else f"好印象追加发动+{m_git.group(1)}"
            )
        elif re.search(r"setConcentrationBuff\(([\d\.]+)(?:,(\d+))?\)", action):
            m_cb = re.search(r"setConcentrationBuff\(([\d\.]+)(?:,(\d+))?\)", action)
            pct_cb = int(round(float(m_cb.group(1)) * 100))
            dur_cb = m_cb.group(2)
            summaries.append(f"集中强化+{pct_cb}%({dur_cb}T)" if dur_cb else f"集中强化+{pct_cb}%")
        elif "goodConditionTurnsDelta" in action:
            m_gd = re.search(r"goodConditionTurnsDelta\s*>=\s*(\d+)", action)
            summaries.append(f"单次好调+{m_gd.group(1)}以上" if m_gd else "单次好调增量触发")
        else:
            # Fallback to truncated raw action
            clean = re.sub(r"[\{\}\[\]]", "", action).strip()
            if len(clean) > 25:
                clean = clean[:22] + "..."
            summaries.append(clean)

    # Deduplicate summaries while preserving order
    deduped = []
    seen = set()
    for s in summaries:
        if s not in seen:
            seen.add(s)
            deduped.append(s)

    result = ", ".join(deduped)
    if len(result) > 60:
        result = result[:57] + "..."
    return result


def evaluate_single_condition(condition_expr: str, context: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Evaluates a single condition expression (e.g. 'if:goodConditionTurns>=1', 'if:isFullPower').
    Returns (satisfied: bool, reason: str).
    """
    clean_expr = condition_expr.strip()
    if clean_expr.startswith("@usable"):
        clean_expr = clean_expr[len("@usable"):].strip()
    if clean_expr.startswith("if:"):
        clean_expr = clean_expr[len("if:"):].strip()

    if not clean_expr:
        return True, ""

    # Stance boolean checks
    if clean_expr == "isFullPower":
        is_ok = bool(context.get("isFullPower") or context.get("stance") == "fullPower")
        return is_ok, "" if is_ok else "需处于全力姿态"

    if clean_expr == "isPreservation":
        stance = str(context.get("stance", "none"))
        is_ok = bool(context.get("isPreservation") or stance in ("preservation", "preservation2"))
        return is_ok, "" if is_ok else "需处于温存姿态"

    if clean_expr == "isStrength":
        stance = str(context.get("stance", "none"))
        is_ok = bool(context.get("isStrength") or stance in ("strength", "strength2"))
        return is_ok, "" if is_ok else "需处于强气姿态"

    # Comparison checks: LHS OP RHS
    match = re.match(r"^([a-zA-Z_]+)(>=|<=|==|!=|>|<)(.+)$", clean_expr)
    if not match:
        # Unknown expression, treat as satisfied or log
        return True, ""

    lhs, op, rhs = match.group(1), match.group(2), match.group(3).strip()

    # Determine LHS value
    lhs_val = context.get(lhs, 0)

    # Determine RHS value
    if rhs == "none":
        rhs_val = "none"
        lhs_val = str(lhs_val)
    elif rhs == "strength2":
        rhs_val = "strength2"
        lhs_val = str(lhs_val)
    elif "maxStamina" in rhs:
        # e.g. maxStamina*0.5
        max_stam = float(context.get("maxStamina", 30))
        factor = float(rhs.replace("maxStamina*", "").replace("maxStamina", "1"))
        rhs_val = max_stam * factor
        lhs_val = float(lhs_val)
    else:
        try:
            rhs_val = float(rhs)
            lhs_val = float(lhs_val)
        except ValueError:
            rhs_val = rhs
            lhs_val = str(lhs_val)

    # Perform comparison
    satisfied = False
    if op == ">=":
        satisfied = lhs_val >= rhs_val
    elif op == "<=":
        satisfied = lhs_val <= rhs_val
    elif op == "==":
        satisfied = lhs_val == rhs_val
    elif op == "!=":
        satisfied = lhs_val != rhs_val
    elif op == ">":
        satisfied = lhs_val > rhs_val
    elif op == "<":
        satisfied = lhs_val < rhs_val

    if not satisfied:
        return False, f"条件未满足: {lhs}{op}{rhs} (当前值: {lhs_val})"

    return True, ""


_COST_BUFF_ZH: Dict[str, str] = {
    "concentration": "集中",
    "motivation": "干劲(やる気)",
    "goodConditionTurns": "好调",
    "goodImpressionTurns": "好印象",
    "perfectConditionTurns": "绝好调",
    "fullPowerCharge": "全力充能",
}


def _describe_single_condition_zh(cond_expr: str, context: Optional[Dict[str, Any]] = None) -> str:
    """Translate a single DSL usability condition into clear Chinese with optional live satisfaction status."""
    clean = cond_expr.strip()
    if clean.startswith("@usable"):
        clean = clean[len("@usable") :].strip()
    if clean.startswith("if:"):
        clean = clean[len("if:") :].strip()
    if not clean:
        return ""

    desc = ""
    if clean == "isFullPower":
        desc = "需处于全力姿态"
    elif clean == "isPreservation":
        desc = "需处于温存姿态"
    elif clean == "isStrength":
        desc = "需处于强气姿态"
    elif clean == "stance==strength2":
        desc = "需处于强气Lv2姿态"
    elif clean == "stance!=none":
        desc = "需处于任意姿态(非无姿态)"
    else:
        m = re.match(r"^([a-zA-Z_]+)(>=|<=|==|!=|>|<)(.+)$", clean)
        if m:
            lhs, op, rhs = m.group(1), m.group(2), m.group(3).strip()
            op_zh = {"==": "=", "!=": "≠", ">=": "≥", "<=": "≤"}.get(op, op)
            if lhs == "genki":
                desc = "需当前护盾(元気)=0" if (op == "==" and rhs == "0") else f"需当前护盾(元気){op_zh}{rhs}"
            elif lhs == "motivation":
                desc = f"需干劲(やる気){op_zh}{rhs}"
            elif lhs == "goodImpressionTurns":
                desc = f"需好印象{op_zh}{rhs}层"
            elif lhs == "goodConditionTurns":
                desc = f"需好调{op_zh}{rhs}回合"
            elif lhs == "goodConditionTurnsDelta":
                desc = f"单次直接好调+{op_zh}{rhs}"
            elif lhs == "perfectConditionTurns":
                desc = f"需绝好调{op_zh}{rhs}回合"
            elif lhs == "concentration":
                desc = f"需集中{op_zh}{rhs}"
            elif lhs == "stamina" and "maxStamina" in rhs:
                pct = int(round(float(rhs.replace("maxStamina*", "").replace("maxStamina", "1")) * 100))
                desc = f"需当前体力≥最大体力的{pct}%"
            elif lhs == "score":
                desc = f"需当前得分{op_zh}{rhs}"
            elif lhs == "turnsElapsed":
                desc = f"需已过回合≥{rhs}(第{int(float(rhs)) + 1}回合起)"
            elif lhs == "turnsRemaining":
                desc = f"限最后1回合(剩余回合={rhs})" if rhs == "1" else f"需剩余回合{op_zh}{rhs}"
            elif lhs == "fullPowerCharge":
                desc = f"需全力充能{op_zh}{rhs}"
            elif lhs == "cumulativeFullPowerCharge":
                desc = f"需累计全力充能{op_zh}{rhs}"
            elif lhs == "fullPowerTimes":
                desc = f"需本场进过全力姿态≥{rhs}次"
            elif lhs == "preservationTimes":
                desc = f"需本场进入温存≥{rhs}次"
            elif lhs == "stanceChangedTimes":
                desc = f"需本场切换姿态≥{rhs}次"
            else:
                desc = f"需满足 {lhs}{op_zh}{rhs}"
        else:
            desc = f"需满足条件 {clean}"

    if context is not None:
        ok, _ = evaluate_single_condition(clean, context)
        if ok:
            return f"{desc}[✅已满足]"
        cur_hint = ""
        m = re.match(r"^([a-zA-Z_]+)(>=|<=|==|!=|>|<)(.+)$", clean)
        if m:
            lhs = m.group(1)
            cur_val = context.get(lhs, 0)
            cur_hint = f",当前={cur_val}"
        return f"{desc}[❌未满足{cur_hint}]"
    return desc


def format_card_conditions_zh(
    dsl_conditions: str,
    dsl_cost: str = "",
    dsl_actions: str = "",
    context: Optional[Dict[str, Any]] = None,
    dsl_effects: str = "",
) -> str:
    """Summarize card usability prerequisites, buff costs, and embedded effect triggers in clear Chinese."""
    parts: list[str] = []

    cost_s = (dsl_cost or "").strip()
    m_cost = re.match(r"^([a-zA-Z]+)-=(\d+)$", cost_s)
    if m_cost and m_cost.group(1) not in ("cost", "stamina"):
        var, amt = m_cost.group(1), int(m_cost.group(2))
        var_zh = _COST_BUFF_ZH.get(var, var)
        if context is not None:
            cur_v = int(context.get(var, 0) or 0)
            mark = "✅已够" if cur_v >= amt else f"❌不足(当前{cur_v})"
            parts.append(f"消耗{var_zh}{amt}[{mark}]")
        else:
            parts.append(f"消耗{var_zh}{amt}")

    cond_s = (dsl_conditions or "").strip()
    if cond_s:
        for sub_c in [c.strip() for c in cond_s.split(";") if c.strip()]:
            zh = _describe_single_condition_zh(sub_c, context=context)
            if zh:
                parts.append(zh)

    act_s = dsl_actions or ""
    eff_s = dsl_effects or ""
    if "useRandomCardFree[baseId(919)]" in eff_s or ("baseId(919)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，后续每次直接增加好印象每满3次自动免费再使用(每T限1·共2次)")
    elif "useRandomCardFree[baseId(819)]" in eff_s or ("baseId(819)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，后续每次直接增加干劲每满5次自动免费再使用(每T限1·共2次)")
    elif "useRandomCardFree[baseId(815)]" in eff_s or ("baseId(815)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，每2回合体力≥80%时自动免费再使用(限2次)")
    elif "useRandomCardFree[baseId(807)]" in eff_s or ("baseId(807)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，后续每次使用《燃え盛る青い炎(+)》自动免费再使用并再次将其置顶牌库(每T限1·共2次)")
    elif "useRandomCardFree[baseId(871)]" in eff_s or ("baseId(871)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，最终回合开始自动免费再演(共3次)，每次依旧触发+1使用数与加好印象/干劲")
    elif "movedCardBaseId==821" in eff_s or "cardMovedToHand" in eff_s and "821" in eff_s:
        parts.append("移动时效果: 本卡进入手牌时直接干劲+3(可直接计数并吃干劲追加+1加成)")
    elif "at:endOfTurn" in act_s and "turnsRemaining==1" in act_s and "genki*1.5" in act_s:
        parts.append("终局爆发: 最终回合结束时追加造成【当前元気×150%】参数得分")
    elif "consumedGoodImpressionTurns*0.85" in act_s:
        parts.append("消耗好印象返还: 按【本场累计消耗好印象×85%】增加好印象后立即按好印象倍率爆发")
    elif "if:goodImpressionTurns>=10" in act_s and "delay:1" in act_s and "score+=goodImpressionTurns*" in act_s:
        parts.append("预约双段爆发: 好印象≥10时下回合触发好印象倍率爆发，好印象≥15时2回合后再触发高倍好印象爆发(理想打点为剩余3回合配合2倍效果)")
    elif "stamina==maxStamina" in act_s and "drawCard(2)" in act_s:
        parts.append("高血量阶梯爆发: 消耗2干劲(触发#386/#387强化状态消耗回20%血+10%好印象强化)，下回合抽2；体力≥50%/≥80%额外+1/+2好印象，满血(100%)追加好印象×220%(320%)可重复爆发")
    elif "addCardToTopOfDeck(757)" in act_s or ("cardHasEffect(genki)" in act_s and "at:cardUsed" in act_s):
        parts.append("触发机制: 本场后续每打出2张带元气(盾)效果的卡(第1、3、5…张)，自动在【牌堆】顶生成《私を超えて(翔)》")
    elif "cardHasEffect(goodImpressionTurns)" in act_s and "setGoodImpressionTurnsTimesBuff" in act_s:
        parts.append("触发机制: 好印象≥6时，后续每打出3张含好印象增益效果的卡即赋予3回合【好印象追加发动+1】(回合末额外结算1次好印象得分，可叠加)")
    elif "at:turn" in act_s and "score+=goodConditionTurns" in act_s:
        parts.append("延迟爆发: 下回合按当前【好调×100%】自动触发一次参数得分")
    elif "concentrationMultiplier=5" in act_s and "score+=" in act_s:
        parts.append("条件爆发: 执行前若集中≥10则按5倍/5.5倍集中加成打出高额参数得分(配合ひろがる未来へ(+)要求耗费前好调≥3)")
    elif "score+=goodConditionTurns*" in act_s and "goodConditionTurns=0" in act_s:
        parts.append("终局爆发(清零好调): 按【当前好调×1100%】爆发后将好调归零，务必留至最终回合(且不吃国民的偶像2倍效果)打出")
    elif "setConcentrationAdditionBuff" in act_s and "concentrationMultiplier=2" in act_s and "drawCard(2)" in act_s:
        parts.append("持续增益与过牌: 集中×2结算参数并赋予4T集中増加量追加+1，下回合抽2(耗集中≥13可联动夏の足音)")
    elif "goodConditionTurnsDelta>=" in act_s:
        parts.append("触发机制: 后续直接单次好调增量达标时追加好调(限2次)")
    elif "at:goodImpressionTurnsIncreased" in act_s:
        parts.append("触发机制: 后续直接效果增加好印象后自动触发追加效果")
    elif "at:cardUsed[mental]" in act_s:
        m_b = re.search(r"at:cardUsed\[mental\]\s*\{\s*([a-zA-Z]+)\+=(\d+)", act_s)
        if m_b:
            bzh = _COST_BUFF_ZH.get(m_b.group(1), m_b.group(1))
            parts.append(f"触发机制: 后续每打出M(精神)卡追加{bzh}+{m_b.group(2)}")
        else:
            parts.append("触发机制: 后续打出M(精神)卡时自动触发额外增益")
    elif "at:cardUsed[active]" in act_s:
        parts.append("触发机制: 后续打出A(主动)卡时自动触发额外增益")
    elif "at:endOfTurn" in act_s:
        m_e = re.search(r"at:endOfTurn\s*\{\s*if:([^{]+)\{", act_s)
        if m_e:
            parts.append(f"回合末条件触发({_describe_single_condition_zh(m_e.group(1), context=None)})")
        else:
            parts.append("触发机制: 回合结束时自动触发持续增益")

    rem_matches = list(re.finditer(r"if:countCards\[removed\]>=(\d+)", act_s))
    if rem_matches:
        cur_rem = int(context.get("removedCards", 0) or 0) if context is not None else None
        for m_r in rem_matches:
            th = int(m_r.group(1))
            if cur_rem is not None:
                mark_r = f"✅已满足(当前{cur_rem}张)" if cur_rem >= th else f"❌未达(当前{cur_rem}/{th}张)"
                parts.append(f"附加条件: 除外区≥{th}张[{mark_r}]")
            else:
                parts.append(f"附加条件: 除外区≥{th}张触发强力追加")
    elif "if:" in act_s:
        for m_if in re.finditer(r"if:([a-zA-Z0-9_>=<!.*]+)", act_s):
            parts.append(f"附加效果条件({_describe_single_condition_zh(m_if.group(1), context=None)})")
            break

    return "；".join(parts) if parts else "无特殊前置条件"


def inspect_card_cost_and_conditions(
    card: Dict[str, Any],
    stamina: int,
    genki: int,
    buffs: Dict[str, int],
    card_uses_remaining: int,
    used_limit_cards: Set[int],
    max_stamina: int = 30,
    turn: int = 1,
    turns_remaining: int = 10,
    score: int = 0,
    stance: str = "none",
    removed_count: int = 0,
) -> Dict[str, Any]:
    """
    Evaluate card usability and inspect full cost breakdown (green shielded vs red bypass-shield vs buff),
    net shield consumption, net HP loss, and Chinese trigger/condition explanation.
    """
    card_id = card.get("id", 0)
    base_id = card.get("base_id", card_id)
    dsl_cost = (card.get("dsl_cost") or "").strip()
    dsl_cond = (card.get("dsl_conditions") or "").strip()
    dsl_actions = (card.get("dsl_actions") or "").strip()
    dsl_effects = (card.get("dsl_effects") or "").strip()

    context: Dict[str, Any] = {
        "stamina": stamina,
        "maxStamina": max_stamina,
        "genki": genki,
        "score": score,
        "turn": turn,
        "turnsElapsed": max(0, turn - 1),
        "turnsRemaining": turns_remaining,
        "removedCards": removed_count,
        "stance": stance or buffs.get("stance", "none"),
        "isFullPower": stance == "fullPower" or bool(buffs.get("isFullPower")),
        "isPreservation": stance in ("preservation", "preservation2") or bool(buffs.get("isPreservation")),
        "isStrength": stance in ("strength", "strength2") or bool(buffs.get("isStrength")),
    }
    context.update(buffs)

    cost_type = "free"
    raw_cost = 0
    effective_cost = 0
    shield_cost = 0
    actual_hp_cost = 0
    buff_cost_fail = ""

    if dsl_cost:
        cost_match = re.match(r"^([a-zA-Z]+)-=(\d+)$", dsl_cost)
        if cost_match:
            var = cost_match.group(1)
            raw_cost = int(cost_match.group(2))
            if var == "cost":
                if buffs.get("nullifyCostCards", 0) > 0:
                    effective_cost = 0
                elif buffs.get("halfCostTurns", 0) > 0:
                    effective_cost = ceil_int(raw_cost / 2.0)
                elif buffs.get("doubleCostTurns", 0) > 0:
                    effective_cost = raw_cost * 2
                else:
                    effective_cost = raw_cost
                cost_type = "free" if raw_cost == 0 else "green"
                shield_cost = min(max(0, genki), effective_cost)
                actual_hp_cost = max(0, effective_cost - max(0, genki))
            elif var == "stamina":
                cost_type = "red"
                effective_cost = raw_cost
                shield_cost = 0
                actual_hp_cost = raw_cost
            else:
                cost_type = "buff"
                effective_cost = raw_cost
                curr_buff_val = buffs.get(var, 0)
                if curr_buff_val < raw_cost:
                    buff_cost_fail = f"{var}不足(需{raw_cost},当前{curr_buff_val})"

    # Also account for fixedStamina-= in dsl_actions if paired with a green cost
    m_fixed = re.search(r"(?<![a-zA-Z])fixedStamina-=(\d+)", dsl_actions)
    if m_fixed and cost_type != "red":
        fixed_loss = int(m_fixed.group(1))
        if fixed_loss > 0:
            actual_hp_cost += fixed_loss
            if cost_type == "free":
                cost_type = "red"
                raw_cost = fixed_loss
                effective_cost = fixed_loss

    condition_desc = format_card_conditions_zh(
        dsl_cond,
        dsl_cost=dsl_cost,
        dsl_actions=dsl_actions,
        context=context,
        dsl_effects=dsl_effects,
    )

    playable = True
    reason = "可用"
    if card.get("limit_count") == 1 and (card_id in used_limit_cards or base_id in used_limit_cards):
        playable = False
        reason = "本场对战已使用过(限1次)"
    elif card_uses_remaining <= 0:
        playable = False
        reason = "本回合出牌次数已耗尽"
    elif buff_cost_fail:
        playable = False
        reason = buff_cost_fail
    elif stamina <= actual_hp_cost:
        playable = False
        if cost_type == "red":
            reason = f"体力不足(🔴红血直扣{actual_hp_cost}无视护盾,当前体力{stamina})"
        else:
            reason = f"体力不足(需扣血{actual_hp_cost},当前体力{stamina})"
    elif dsl_cond:
        for sub_c in [c.strip() for c in dsl_cond.split(";") if c.strip()]:
            is_satisfied, fail_reason = evaluate_single_condition(sub_c, context)
            if not is_satisfied:
                playable = False
                reason = f"{fail_reason} ({_describe_single_condition_zh(sub_c, context=context)})"
                break

    return {
        "playable": playable,
        "hp_loss": actual_hp_cost,
        "reason": reason,
        "cost_type": cost_type,
        "raw_cost": raw_cost,
        "effective_cost": effective_cost,
        "shield_cost": shield_cost,
        "condition_desc": condition_desc,
    }


def evaluate_card_cost_and_usability(
    card: Dict[str, Any],
    stamina: int,
    genki: int,
    buffs: Dict[str, int],
    card_uses_remaining: int,
    used_limit_cards: Set[int],
    max_stamina: int = 30,
    turn: int = 1,
    turns_remaining: int = 10,
    score: int = 0,
    stance: str = "none",
    removed_count: int = 0,
) -> Tuple[bool, int, str]:
    """
    Evaluates whether a card can be played in the current state and computes
    net HP loss after genki absorption.

    Returns:
        (playable: bool, actual_hp_cost: int, reason: str)
    """
    res = inspect_card_cost_and_conditions(
        card=card,
        stamina=stamina,
        genki=genki,
        buffs=buffs,
        card_uses_remaining=card_uses_remaining,
        used_limit_cards=used_limit_cards,
        max_stamina=max_stamina,
        turn=turn,
        turns_remaining=turns_remaining,
        score=score,
        stance=stance,
        removed_count=removed_count,
    )
    return bool(res["playable"]), int(res["hp_loss"]), str(res["reason"])
