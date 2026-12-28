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
_IF_BLOCK_PREFIX_RE = re.compile(r"\bif\s*:[^{};]+\{")


def _strip_prefixed_brace_blocks(dsl: str, prefix_re: re.Pattern[str]) -> str:
    """Remove all `<prefix>{...}` blocks matching `prefix_re` using balanced brace matching."""
    out: list[str] = []
    pos = 0
    n = len(dsl)
    while pos < n:
        m = prefix_re.search(dsl, pos)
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


def strip_phased_dsl_blocks(dsl: str) -> str:
    """Remove all `at:<phase>[...]{...}` blocks using balanced brace matching."""
    if not dsl or "at:" not in dsl:
        return dsl or ""
    return _strip_prefixed_brace_blocks(dsl, _AT_PHASE_PREFIX_RE)


def strip_conditional_dsl_blocks(dsl: str) -> str:
    """Remove all `if:<cond>{...}` blocks using balanced brace matching."""
    if not dsl or "if:" not in dsl:
        return dsl or ""
    return _strip_prefixed_brace_blocks(dsl, _IF_BLOCK_PREFIX_RE)


def _blocks_have_immediate_card_uses_gain(blocks: Any, *, include_conditional: bool = True) -> bool:
    for blk in (blocks or ()):
        if not isinstance(blk, dict) or blk.get("phase"):
            continue
        if (not include_conditional) and blk.get("conditions"):
            continue
        for act in (blk.get("actions") or ()):
            if (
                isinstance(act, dict)
                and act.get("type") == "assignment"
                and act.get("lhs") == "cardUsesRemaining"
                and act.get("op") == "+="
            ):
                return True
        if blk.get("effects") and _blocks_have_immediate_card_uses_gain(
            blk["effects"], include_conditional=include_conditional
        ):
            return True
    return False


def has_immediate_card_uses_gain(
    dsl_actions: str = "",
    parsed_effects: Optional[Dict[str, Any]] = None,
    *,
    include_conditional: bool = True,
) -> bool:
    """Return True iff card grants `cardUsesRemaining+=` immediately on play (excluding delayed `at:` triggers).

    When `include_conditional=False`, conditional immediate blocks (`if:... { cardUsesRemaining+=... }`)
    are also excluded so only guaranteed unconditional immediate grants return True.
    """
    if isinstance(parsed_effects, dict) and isinstance(parsed_effects.get("actions"), list):
        if _blocks_have_immediate_card_uses_gain(
            parsed_effects.get("actions"), include_conditional=include_conditional
        ):
            return True
        # Fall back to string check only if immediate top-level text was appended post-parse (memory/custom)
        if not dsl_actions:
            return False
    stripped = strip_phased_dsl_blocks(dsl_actions or "")
    if not include_conditional:
        stripped = strip_conditional_dsl_blocks(stripped)
    return bool(re.search(r"\bcardusesremaining\s*\+=", stripped.lower()))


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


def _split_brace_block(clause: str) -> Optional[Tuple[str, str]]:
    """Split a top-level `<header> { <body> }` clause using balanced outer braces."""
    text = (clause or "").strip()
    if not text.endswith("}"):
        return None
    bracket_depth = 0
    open_idx = -1
    for i, ch in enumerate(text):
        if ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        elif ch == "{" and bracket_depth == 0:
            open_idx = i
            break
    if open_idx <= 0:
        return None
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                if i != len(text) - 1:
                    return None
                header = text[:open_idx].strip()
                body = text[open_idx + 1 : i].strip()
                return header, body
    return None


_SUMMARIZE_STAT_ZH: Dict[str, str] = {
    "motivation": "干劲",
    "goodImpressionTurns": "好印象",
    "goodConditionTurns": "好调",
    "perfectConditionTurns": "绝好调",
    "concentration": "集中",
    "genki": "元气",
    "turnsRemaining": "剩余回合",
    "turnsElapsed": "经过回合",
    "stamina": "体力",
}


def _translate_cond_expr_zh(cond_expr: str) -> Optional[str]:
    """Translate a compact DSL condition into concise Chinese for card summaries."""
    clean = (cond_expr or "").strip()
    if clean.startswith("if:"):
        clean = clean[3:].strip()
    if clean == "turnsRemaining==1":
        return "最终回合"
    m = re.match(
        r"^(turnsRemaining|turnsElapsed|perfectConditionTurns|goodConditionTurns|goodImpressionTurns|concentration|motivation|genki|stamina)\s*(<=|>=|<|>|==|!=)\s*(maxStamina\*[\d\.]+|maxStamina|\d+)$",
        clean,
    )
    if not m:
        return None
    lhs, op, rhs = m.group(1), m.group(2), m.group(3)
    stat_zh = _SUMMARIZE_STAT_ZH[lhs]
    op_zh = {"<=": "≤", ">=": "≥", "==": "=", "!=": "≠"}.get(op, op)
    if rhs.startswith("maxStamina*"):
        pct = int(round(float(rhs.split("*", 1)[1]) * 100))
        rhs_zh = f"{pct}%"
    elif rhs == "maxStamina":
        rhs_zh = "100%"
    else:
        rhs_zh = rhs
    return f"{stat_zh}{op_zh}{rhs_zh}"


def _translate_use_random_free(pool_expr: str, count_txt: Optional[str] = None) -> str:
    """Translate `useRandomFree[...]` into concise Chinese."""
    cnt = count_txt or "1"
    raw = (pool_expr or "").strip()
    if raw == "hand & SR":
        return f"免费随机打出{cnt}张手牌SR"
    tokens = [t.strip() for t in re.split(r"\s*&\s*", raw) if t.strip()]
    zone_map = {"hand": "手牌", "deck": "牌库", "discarded": "弃牌", "removed": "除外"}
    type_map = {"active": "主动卡", "mental": "精神卡", "trouble": "干扰卡"}
    parts: list[str] = []
    for tok in tokens:
        if tok in zone_map:
            parts.append(zone_map[tok])
        elif tok in type_map:
            parts.append(type_map[tok])
        else:
            parts.append(tok)
    label = "".join(parts) if parts else "卡"
    return f"免费随机打出{cnt}张{label}"


def _summarize_timed_inner_actions(clauses: list[str], *, collapse_repeat_hits: bool = True) -> str:
    """Summarize non-metadata inner clauses cleanly (collapsing repeated identical hits like score+=9×3)."""
    if not clauses:
        return ""
    if collapse_repeat_hits:
        score_counts: Dict[str, int] = {}
        order: list[Tuple[str, str]] = []
        for cl in clauses:
            m_sc = re.match(r"^score\+=(\d+)$", cl)
            if m_sc:
                val = m_sc.group(1)
                if val not in score_counts:
                    score_counts[val] = 0
                    order.append(("score", val))
                score_counts[val] += 1
            else:
                order.append(("raw", cl))
        parts: list[str] = []
        for kind, val in order:
            if kind == "score":
                cnt = score_counts[val]
                parts.append(f"得分+{val}×{cnt}" if cnt > 1 else f"得分+{val}")
            else:
                tr = summarize_dsl_actions(val)
                if tr:
                    parts.append(tr)
        return ", ".join(parts)
    return summarize_dsl_actions("; ".join(clauses))


def summarize_dsl_actions(dsl_actions: str) -> str:
    """
    Translates raw DSL action strings into concise, human-and-LLM-readable summaries.
    """
    if not dsl_actions:
        return ""

    actions = _split_top_level_dsl_clauses(dsl_actions)
    summaries = []

    for action in actions:
        action = re.sub(r"^@[a-zA-Z0-9_]+\s+", "", action).strip()
        # Score
        m = re.match(r"^score\+=(\d+)$", action)
        if m:
            summaries.append(f"得分+{m.group(1)}")
            continue
        m_sc_cu = re.match(r"^score\+=(\d+)\+cardsUsed\*(\d+)$", action)
        if m_sc_cu:
            summaries.append(f"得分+{m_sc_cu.group(1)}+已出牌数×{m_sc_cu.group(2)}")
            continue
        m = re.match(r"^score\+=([a-zA-Z]+)\*([\d\.]+)$", action)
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
            elif var_sc == "stamina":
                summaries.append(f"按当前体力×{mult_sc}得分")
            elif var_sc == "consumedGenki":
                pct_sc = int(round(float(mult_sc) * 100))
                summaries.append(f"按已消耗元气×{pct_sc}%得分")
            elif var_sc == "cumulativeFullPowerCharge":
                pct_sc = int(round(float(mult_sc) * 100))
                summaries.append(f"按累计全力值×{pct_sc}%得分")
            else:
                summaries.append(f"得分+{var_sc}x{mult_sc}")
            continue
        m_sc_cc = re.match(r"^score\+=countCards\[([^\]]+)\]\*(\d+)$", action)
        if m_sc_cc:
            pool_sc, mul_sc = m_sc_cc.group(1), m_sc_cc.group(2)
            if "removed" in pool_sc:
                summaries.append(f"除外区每张衍生卡得分+{mul_sc}")
            else:
                summaries.append(f"每张目标卡得分+{mul_sc}")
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
            elif var_sc == "goodConditionTurns":
                summaries.append("按好调×100%得分")
                continue
        m_gimb = re.search(r"setGoodImpressionTurnsEffectBuff\(([\d\.]+)(?:,(\d+))?\)", action)
        if m_gimb:
            pct_b = int(round(float(m_gimb.group(1)) * 100))
            dur_b = m_gimb.group(2)
            summaries.append(f"好印象强化+{pct_b}%({dur_b}T)" if dur_b else f"好印象强化+{pct_b}%")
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
        m_mm = re.match(r"^motivationMultiplier=([\d\.]+)$", action)
        if m_mm:
            summaries.append(f"干劲效果×{m_mm.group(1)}")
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
            pool_top = m_mtop.group(1)
            if re.search(r"\bSSR\b", pool_top):
                summaries.append(f"随机{n_top}张SSR置顶")
            elif re.search(r"\bmental\b", pool_top):
                summaries.append(f"随机{n_top}张M卡置顶")
            elif re.search(r"\bactive\b", pool_top):
                summaries.append(f"随机{n_top}张A卡置顶")
            else:
                summaries.append(f"随机{n_top}张置顶")
            continue
        m_mhand = re.match(r"^moveRandomToHand\[([^\]]+)\](?:\((\d+)\))?$", action)
        if m_mhand:
            n_hand = m_mhand.group(2) or "1"
            pool_h = m_mhand.group(1)
            m_bid = re.search(r"baseId\((\d+)\)", pool_h)
            if m_bid:
                summaries.append(f"检索卡#{m_bid.group(1)}入手")
            else:
                summaries.append(f"随机{n_hand}张入手")
            continue
        m_mstop = re.match(r"^moveSelectedToTopOfDeck\[([^\]]+)\](?:\((\d+)\))?$", action)
        if m_mstop:
            n_top = m_mstop.group(2) or "1"
            summaries.append(f"自选{n_top}张置顶")
            continue
        m_add_top = re.match(r"^addCardToTopOfDeck\(\s*(\d+)\s*\)$", action)
        if m_add_top:
            cid_top = m_add_top.group(1)
            summaries.append("牌库顶置入眠気" if cid_top == "23" else f"牌库顶置入卡#{cid_top}")
            continue
        m_add_deck = re.match(r"^addCardToDeck\(\s*(\d+)\s*\)$", action)
        if m_add_deck:
            cid_d = m_add_deck.group(1)
            summaries.append("牌库置入眠気" if cid_d == "23" else f"牌库置入卡#{cid_d}")
            continue
        m_add_hand = re.match(r"^addCardToHand\(\s*(\d+)\s*\)$", action)
        if m_add_hand:
            cid_h = m_add_hand.group(1)
            summaries.append("手牌置入眠気" if cid_h == "23" else f"手牌置入卡#{cid_h}")
            continue
        m_urf = re.match(r"^useRandomFree\[([^\]]+)\](?:\((\d+)\))?$", action)
        if m_urf:
            summaries.append(_translate_use_random_free(m_urf.group(1), m_urf.group(2)))
            continue
        if action == "addRandomUpgradedCardToHand":
            summaries.append("手牌生成随机强化卡")
            continue
        m_rmr = re.match(r"^removeRandom\[([^\]]+)\](?:\((\d+)\))?$", action)
        if m_rmr:
            pool_rm = m_rmr.group(1)
            n_rm = m_rmr.group(2) or "1"
            if re.search(r"\b(?:trouble|T)\b", pool_rm):
                if "deck" in pool_rm and "discarded" in pool_rm:
                    summaries.append(f"随机除外牌库/弃牌{n_rm}张干扰卡")
                elif "hand" in pool_rm:
                    summaries.append(f"随机除外手牌{n_rm}张干扰卡")
                else:
                    summaries.append(f"随机除外{n_rm}张干扰卡")
            else:
                summaries.append(f"随机除外{n_rm}张卡")
            continue

        # Balanced brace blocks: `if:... { ... }`, `at:... { ... }`, `target:... { ... }`
        blk = _split_brace_block(action)
        if blk is not None:
            hdr, body = blk
            if hdr.startswith("target:"):
                cleaned_body = re.sub(r"\bg\.", "", body)
                inner_tgt = summarize_dsl_actions(cleaned_body)
                if inner_tgt:
                    summaries.append(f"全牌{inner_tgt}" if hdr == "target:all" else inner_tgt)
                    continue

            m_tr_hdr = re.match(r"^if:countCards\[([^\]]+)\]\s*>=\s*(\d+)$", hdr)
            if m_tr_hdr:
                tgt_expr, thresh = m_tr_hdr.group(1), m_tr_hdr.group(2)
                inner = summarize_dsl_actions(body) or body
                has_not_removed = "!removed" in tgt_expr
                has_trouble_tok = bool(re.search(r"\b(?:T|trouble)\b", tgt_expr))
                if has_not_removed and has_trouble_tok:
                    summaries.append(f"未除外干扰≥{thresh}→{inner}")
                    continue
                if tgt_expr.strip() == "removed":
                    summaries.append(f"除外≥{thresh}→{inner}")
                    continue
                if "deck" in tgt_expr and "discarded" in tgt_expr:
                    summaries.append(f"牌库弃牌≥{thresh}→{inner}")
                    continue

            m_conc_hdr = re.match(r"^if:concentration\s*>=\s*(\d+)$", hdr)
            if m_conc_hdr:
                m_conc_body = re.match(
                    r"^concentrationMultiplier=([\d\.]+)\s*;\s*score\+=(\d+)$",
                    body,
                )
                if m_conc_body:
                    summaries.append(
                        f"集中≥{m_conc_hdr.group(1)}→得分+{m_conc_body.group(2)}(集中×{m_conc_body.group(1)})"
                    )
                    continue

            cond_zh = _translate_cond_expr_zh(hdr) if hdr.startswith("if:") else None
            if cond_zh is not None:
                inner = summarize_dsl_actions(body) or body
                summaries.append(f"{cond_zh}→{inner}")
                continue

            if hdr.startswith("at:cardUsed") and "cardHasEffect(goodImpressionTurns)" in body and "setGoodImpressionTurnsTimesBuff" in body:
                summaries.append("好印象≥6每3张好印象卡→好印象追加发动+1(3T)")
                continue

            if hdr == "at:cardUsed[active]":
                m_cu_dbl = re.search(r"if:cardRarity!=L\s*\{\s*doubleCardEffectCards\+=1\s*\}", body)
                if m_cu_dbl:
                    m_ttl = re.search(r"\bttl\s*:\s*(\d+)", body)
                    ttl_txt = f"({m_ttl.group(1)}T)" if m_ttl else ""
                    summaries.append(f"下张非L主动卡追加发动1次{ttl_txt}")
                    continue
                m_cua_cnt = re.match(
                    r"^if:([^{]+?)\s*\{\s*effectCounter\+=1\s*;\s*if:effectCounter%(\d+)==\d+\s*\{\s*(.+?)\s*\}\s*\}$",
                    body,
                )
                if m_cua_cnt:
                    c_zh = _translate_cond_expr_zh(m_cua_cnt.group(1)) or ""
                    mod_n = m_cua_cnt.group(2)
                    act_zh = summarize_dsl_actions(m_cua_cnt.group(3))
                    summaries.append(f"{c_zh}每{mod_n}张A卡→{act_zh}")
                    continue
                inner_cua = [
                    cl for cl in _split_top_level_dsl_clauses(body)
                    if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                ]
                summaries.append(f"每张A卡→{_summarize_timed_inner_actions(inner_cua)}")
                continue

            if hdr == "at:cardUsed[mental]":
                inner_cum = [
                    cl for cl in _split_top_level_dsl_clauses(body)
                    if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                ]
                summaries.append(f"每张M卡→{_summarize_timed_inner_actions(inner_cum)}")
                continue

            if hdr == "at:cardUsed":
                m_bid_cu = re.match(
                    r"^if:usedCardBaseId==(\d+)\s*\{\s*(.+?)\s*\}$",
                    body,
                )
                if m_bid_cu:
                    bid_cu = m_bid_cu.group(1)
                    act_clauses_b = [
                        cl for cl in _split_top_level_dsl_clauses(m_bid_cu.group(2))
                        if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                    ]
                    m_lim_b = re.search(r"\blimit\s*:\s*(\d+)", m_bid_cu.group(2))
                    lim_txt_b = f"(限{m_lim_b.group(1)}次)" if m_lim_b else ""
                    summaries.append(f"打出卡#{bid_cu}→{_summarize_timed_inner_actions(act_clauses_b)}{lim_txt_b}")
                    continue
                m_che_cnt = re.match(
                    r"^if:cardHasEffect\(([a-zA-Z]+)\)\s*\{\s*effectCounter\+=1\s*;\s*if:effectCounter%(\d+)==\d+\s*\{\s*(.+?)\s*\}\s*\}$",
                    body,
                )
                if m_che_cnt:
                    eff_zh = _SUMMARIZE_STAT_ZH.get(m_che_cnt.group(1), m_che_cnt.group(1))
                    mod_n = m_che_cnt.group(2)
                    act_zh = summarize_dsl_actions(m_che_cnt.group(3))
                    summaries.append(f"每{mod_n}张{eff_zh}卡→{act_zh}")
                    continue
                m_cu_ec = re.match(
                    r"^effectCounter\+=1\s*;\s*if:effectCounter%(\d+)==\d+\s*\{\s*(.+?)\s*\}$",
                    body,
                )
                if m_cu_ec:
                    mod_n = m_cu_ec.group(1)
                    act_clauses = [
                        cl for cl in _split_top_level_dsl_clauses(m_cu_ec.group(2))
                        if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                    ]
                    m_lim = re.search(r"\blimit\s*:\s*(\d+)", body)
                    lim_txt = f"(限{m_lim.group(1)}次)" if m_lim else ""
                    summaries.append(f"每{mod_n}张牌→{_summarize_timed_inner_actions(act_clauses)}{lim_txt}")
                    continue
                inner_cu = [
                    cl for cl in _split_top_level_dsl_clauses(body)
                    if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                ]
                summaries.append(f"出牌时→{_summarize_timed_inner_actions(inner_cu)}")
                continue

            if hdr == "at:mentalCardUsed":
                m_mc_ec = re.match(
                    r"^effectCounter\+=1\s*;\s*if:effectCounter%(\d+)==\d+\s*\{\s*(.+?)\s*\}$",
                    body,
                )
                if m_mc_ec:
                    mod_n = m_mc_ec.group(1)
                    act_clauses = [
                        cl for cl in _split_top_level_dsl_clauses(m_mc_ec.group(2))
                        if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                    ]
                    m_lim = re.search(r"\blimit\s*:\s*(\d+)", body)
                    lim_txt = f"(限{m_lim.group(1)}次)" if m_lim else ""
                    summaries.append(f"每{mod_n}张M卡→{_summarize_timed_inner_actions(act_clauses)}{lim_txt}")
                    continue
                inner_mc = [
                    cl for cl in _split_top_level_dsl_clauses(body)
                    if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                ]
                summaries.append(f"每张M卡→{_summarize_timed_inner_actions(inner_mc)}")
                continue

            if hdr == "at:cardMovedToHand":
                inner_cmh = [
                    cl for cl in _split_top_level_dsl_clauses(body)
                    if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                ]
                if len(inner_cmh) == 1:
                    sub_cmh = _split_brace_block(inner_cmh[0])
                    if sub_cmh is not None and re.match(r"^if:movedCardId==\d+$", sub_cmh[0]):
                        act_zh = summarize_dsl_actions(sub_cmh[1])
                        summaries.append(f"入手时→{act_zh}")
                        continue
                summaries.append(f"入手时→{_summarize_timed_inner_actions(inner_cmh)}")
                continue

            if hdr == "at:turnSkipped":
                inner_ts = [
                    cl for cl in _split_top_level_dsl_clauses(body)
                    if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                ]
                summaries.append(f"跳过回合→{_summarize_timed_inner_actions(inner_ts)}")
                continue

            if hdr == "at:afterCardUsed[active]":
                m_acu = re.search(
                    r"effectCounter\+=1\s*;\s*if:effectCounter%(\d+)==\d+\s*\{\s*score\+=goodConditionTurns\*([\d\.]+)(?:\s*;\s*limit:(\d+))?\s*\}",
                    body,
                )
                if m_acu:
                    mod_n = m_acu.group(1)
                    pct_acu = int(round(float(m_acu.group(2)) * 100))
                    lim_acu = f"(限{m_acu.group(3)}次)" if m_acu.group(3) else ""
                    summaries.append(f"每{mod_n}张A卡追击按好调×{pct_acu}%得分{lim_acu}")
                    continue

            if hdr.startswith("at:afterCardUsed") and "goodConditionTurns<=" in body and "score+=" in body:
                m_gc_le = re.search(r"goodConditionTurns<=(\d+)", body)
                m_sc_p = re.search(r"score\+=(\d+)", body)
                m_cm_p = re.search(r"concentrationMultiplier=([\d\.]+)", body)
                gc_txt = m_gc_le.group(1) if m_gc_le else "20"
                sc_txt = m_sc_p.group(1) if m_sc_p else ""
                cm_txt = f"(集中×{m_cm_p.group(1)})" if m_cm_p else ""
                summaries.append(f"好调≤{gc_txt}每2牌追击+{sc_txt}{cm_txt}")
                continue

            if hdr.startswith("at:afterCardUsed"):
                m_ache = re.match(r"^if:cardHasEffect\(([a-zA-Z]+)\)\s*\{\s*(.+?)\s*\}$", body)
                if m_ache:
                    eff_zh = _SUMMARIZE_STAT_ZH.get(m_ache.group(1), m_ache.group(1))
                    act_zh = summarize_dsl_actions(m_ache.group(2))
                    summaries.append(f"每张{eff_zh}卡后→{act_zh}")
                    continue
                inner_ac = [
                    cl for cl in _split_top_level_dsl_clauses(body)
                    if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                ]
                ac_prefix = "每张A卡后" if "[active]" in hdr else ("每张M卡后" if "[mental]" in hdr else "出牌后")
                summaries.append(f"{ac_prefix}→{_summarize_timed_inner_actions(inner_ac)}")
                continue

            if hdr == "at:concentrationIncreased":
                if "concentrationDelta>=" in body and "concentrationMultiplier=" in body and "score+=" in body:
                    m_cd = re.search(r"concentrationDelta>=(\d+)", body)
                    m_cm_i = re.search(r"concentrationMultiplier=([\d\.]+)", body)
                    m_sc_i = re.search(r"score\+=(\d+)", body)
                    summaries.append(
                        f"直接集中+{m_cd.group(1)}以上→追击得分+{m_sc_i.group(1)}(集中×{m_cm_i.group(1)})"
                    )
                    continue

            if hdr in ("at:genkiIncreased", "at:motivationIncreased", "at:goodImpressionTurnsIncreased"):
                inner_inc = _split_top_level_dsl_clauses(body)
                inc_limit: Optional[str] = None
                inc_ttl: Optional[str] = None
                inc_body: list[str] = []
                for icl in inner_inc:
                    if re.match(r"^limit\s*:\s*(\d+)$", icl):
                        inc_limit = re.match(r"^limit\s*:\s*(\d+)$", icl).group(1)
                    elif re.match(r"^ttl\s*:\s*(\d+)$", icl):
                        inc_ttl = re.match(r"^ttl\s*:\s*(\d+)$", icl).group(1)
                    elif not re.match(r"^(?:delay|group)\s*:\s*\d+$", icl):
                        inc_body.append(icl)
                inc_sfx = f"(限{inc_limit}次)" if inc_limit else (f"({inc_ttl}T)" if inc_ttl else "")
                stat_label = {
                    "at:genkiIncreased": "元气",
                    "at:motivationIncreased": "干劲",
                    "at:goodImpressionTurnsIncreased": "好印象",
                }[hdr]
                handled_inc = False
                if len(inc_body) == 1:
                    sub_inc = _split_brace_block(inc_body[0])
                    if sub_inc is not None:
                        s_hdr, s_body = sub_inc
                        m_delta = re.search(r"(?:genki|motivation|goodImpressionTurns)Delta\s*>=\s*(\d+)", s_hdr)
                        act_zh = summarize_dsl_actions(s_body)
                        if m_delta:
                            summaries.append(f"单次{stat_label}+{m_delta.group(1)}以上→{act_zh}{inc_sfx}")
                            handled_inc = True
                        elif "isDirectEffect" in s_hdr:
                            summaries.append(f"直接加{stat_label}→{act_zh}{inc_sfx}")
                            handled_inc = True
                if not handled_inc:
                    summaries.append(f"加{stat_label}→{_summarize_timed_inner_actions(inc_body)}{inc_sfx}")
                continue

            if hdr == "at:staminaDecreased":
                inner_sd = _split_top_level_dsl_clauses(body)
                sd_limit: Optional[str] = None
                sd_ttl: Optional[str] = None
                sd_body: list[str] = []
                for icl in inner_sd:
                    if re.match(r"^limit\s*:\s*(\d+)$", icl):
                        sd_limit = re.match(r"^limit\s*:\s*(\d+)$", icl).group(1)
                    elif re.match(r"^ttl\s*:\s*(\d+)$", icl):
                        sd_ttl = re.match(r"^ttl\s*:\s*(\d+)$", icl).group(1)
                    elif not re.match(r"^(?:delay|group)\s*:\s*\d+$", icl):
                        sd_body.append(icl)
                sd_sfx = f"(限{sd_limit}次)" if sd_limit else (f"({sd_ttl}T)" if sd_ttl else "")
                handled_sd = False
                if len(sd_body) == 1:
                    sub_sd = _split_brace_block(sd_body[0])
                    if sub_sd is not None:
                        s_hdr, s_body = sub_sd
                        act_zh = summarize_dsl_actions(s_body)
                        if "parentPhase==processCost" in s_hdr:
                            summaries.append(f"卡牌扣血时→{act_zh}{sd_sfx}")
                            handled_sd = True
                        elif "isDirectEffect" in s_hdr:
                            summaries.append(f"直接扣血时→{act_zh}{sd_sfx}")
                            handled_sd = True
                if not handled_sd:
                    summaries.append(f"扣血时→{_summarize_timed_inner_actions(sd_body)}{sd_sfx}")
                continue

            if hdr == "at:cardRemoved":
                inner_parts = [
                    cl for cl in _split_top_level_dsl_clauses(body)
                    if not re.match(r"^(?:limit|ttl|delay|group)\s*:\s*\d+$", cl)
                ]
                if len(inner_parts) == 1 and re.match(r"^goodConditionTurns\+=(\d+)$", inner_parts[0]):
                    n_gc = re.match(r"^goodConditionTurns\+=(\d+)$", inner_parts[0]).group(1)
                    summaries.append(f"卡牌除外时好调+{n_gc}")
                else:
                    summaries.append(f"卡牌除外时→{_summarize_timed_inner_actions(inner_parts)}")
                continue

            if hdr == "at:turn":
                inner_clauses = _split_top_level_dsl_clauses(body)
                delay_val = 0
                non_meta: list[str] = []
                for icl in inner_clauses:
                    m_d = re.match(r"^delay\s*:\s*(\d+)$", icl)
                    if m_d:
                        delay_val = int(m_d.group(1))
                    elif not re.match(r"^(?:limit|ttl|group)\s*:\s*\d+$", icl):
                        non_meta.append(icl)
                prefix = f"{delay_val + 1}回合后" if delay_val > 0 else "下回合"
                if len(non_meta) == 1 and re.match(r"^cardUsesRemaining\+=(\d+)$", non_meta[0]):
                    n_cu = re.match(r"^cardUsesRemaining\+=(\d+)$", non_meta[0]).group(1)
                    summaries.append(f"{prefix}出牌+{n_cu}")
                    continue
                if len(non_meta) == 1 and non_meta[0] == "score+=goodConditionTurns":
                    summaries.append(f"{prefix}得分+好调×100%")
                    continue
                turn_parts: list[str] = []
                turn_score_counts: Dict[str, int] = {}
                turn_order: list[Tuple[str, str]] = []
                for icl in non_meta:
                    m_ts = re.match(r"^score\+=(\d+)$", icl)
                    if m_ts:
                        sv = m_ts.group(1)
                        if sv not in turn_score_counts:
                            turn_score_counts[sv] = 0
                            turn_order.append(("score", sv))
                        turn_score_counts[sv] += 1
                    else:
                        turn_order.append(("raw", icl))
                for kind, val in turn_order:
                    if kind == "score":
                        cnt = turn_score_counts[val]
                        turn_parts.append(f"得分+{val}×{cnt}" if cnt > 1 else f"得分+{val}")
                    elif re.match(r"^drawCard\((\d+)\)$", val):
                        turn_parts.append(f"抽{re.match(r'^drawCard\((\d+)\)$', val).group(1)}张")
                    elif val == "drawCard":
                        turn_parts.append("抽卡")
                    elif re.match(r"^cardUsesRemaining\+=(\d+)$", val):
                        turn_parts.append(f"出牌+{re.match(r'^cardUsesRemaining\+=(\d+)$', val).group(1)}")
                    elif re.match(r"^concentrationMultiplier=([\d\.]+)$", val):
                        turn_parts.append(f"集中×{re.match(r'^concentrationMultiplier=([\d\.]+)$', val).group(1)}")
                    elif re.match(r"^goodConditionTurnsMultiplier=([\d\.]+)$", val):
                        turn_parts.append(f"好调×{re.match(r'^goodConditionTurnsMultiplier=([\d\.]+)$', val).group(1)}")
                    else:
                        sub_tr = summarize_dsl_actions(val)
                        if sub_tr:
                            turn_parts.append(sub_tr)
                summaries.append(f"{prefix}{'+'.join(turn_parts)}" if turn_parts else prefix)
                continue

            if hdr == "at:endOfTurn":
                if "score+=genki*" in body and "turnsRemaining" not in body:
                    m_eg = re.search(r"score\+=genki\*([\d\.]+)", body)
                    m_el = re.search(r"\blimit\s*:\s*(\d+)", body)
                    pct_eg = int(round(float(m_eg.group(1)) * 100)) if m_eg else 0
                    summaries.append(
                        f"回合末按元气×{pct_eg}%得分(限{m_el.group(1)}次)"
                        if m_el
                        else f"回合末按元气×{pct_eg}%得分"
                    )
                    continue
                inner_clauses = _split_top_level_dsl_clauses(body)
                eot_non_meta: list[str] = []
                eot_limit: Optional[str] = None
                eot_ttl: Optional[str] = None
                eot_delay = 0
                for icl in inner_clauses:
                    if re.match(r"^limit\s*:\s*(\d+)$", icl):
                        eot_limit = re.match(r"^limit\s*:\s*(\d+)$", icl).group(1)
                    elif re.match(r"^ttl\s*:\s*(\d+)$", icl):
                        eot_ttl = re.match(r"^ttl\s*:\s*(\d+)$", icl).group(1)
                    elif re.match(r"^delay\s*:\s*(\d+)$", icl):
                        eot_delay = int(re.match(r"^delay\s*:\s*(\d+)$", icl).group(1))
                    elif not re.match(r"^group\s*:\s*\d+$", icl):
                        eot_non_meta.append(icl)
                if len(eot_non_meta) == 1:
                    sub_blk = _split_brace_block(eot_non_meta[0])
                    if sub_blk and sub_blk[0] in ("if:turnsRemaining==1", "if:turnsRemaining<=1"):
                        m_fg_sc = re.match(r"^score\+=genki\*([\d\.]+)$", sub_blk[1])
                        if m_fg_sc:
                            pct_fg = int(round(float(m_fg_sc.group(1)) * 100))
                            summaries.append(f"最终回合末按元气×{pct_fg}%得分")
                        else:
                            inner_zh = summarize_dsl_actions(sub_blk[1]) or sub_blk[1]
                            summaries.append(f"最终回合末→{inner_zh}")
                        continue
                if len(eot_non_meta) == 1 and re.match(r"^score\+=(\d+)$", eot_non_meta[0]) and eot_limit and eot_delay == 0:
                    sc_n = re.match(r"^score\+=(\d+)$", eot_non_meta[0]).group(1)
                    summaries.append(f"回合末得分+{sc_n}(限{eot_limit}次)")
                    continue
                inner_zh = _summarize_timed_inner_actions(eot_non_meta)
                prefix = f"{eot_delay + 1}回合后回合末" if eot_delay > 0 else "回合末"
                suffix = f"(限{eot_limit}次)" if eot_limit else (f"({eot_ttl}T)" if eot_ttl else "")
                summaries.append(f"{prefix}{inner_zh}{suffix}")
                continue

            if hdr in ("at:startOfTurn", "at:afterStartOfTurn"):
                inner_clauses = _split_top_level_dsl_clauses(body)
                sot_non_meta: list[str] = []
                sot_limit: Optional[str] = None
                for icl in inner_clauses:
                    if re.match(r"^limit\s*:\s*(\d+)$", icl):
                        sot_limit = re.match(r"^limit\s*:\s*(\d+)$", icl).group(1)
                    elif not re.match(r"^(?:ttl|delay|group)\s*:\s*\d+$", icl):
                        sot_non_meta.append(icl)
                if len(sot_non_meta) == 1 and re.match(r"^goodConditionTurns\+=(\d+)$", sot_non_meta[0]) and not sot_limit:
                    n_gc = re.match(r"^goodConditionTurns\+=(\d+)$", sot_non_meta[0]).group(1)
                    summaries.append(f"每回合开始好调+{n_gc}")
                    continue
                inner_zh = _summarize_timed_inner_actions(sot_non_meta)
                suffix = f"(限{sot_limit}次)" if sot_limit else ""
                summaries.append(f"每回合开始{inner_zh}{suffix}")
                continue

        # Genki & Stamina
        m = re.match(r"^genki=0\b", action)
        if m:
            summaries.append("元气归零")
            continue
        m = re.match(r"^genki/=2\b", action)
        if m:
            summaries.append("护盾减半")
            continue
        m_gmul = re.match(r"^genki\*=([\d\.]+)$", action)
        if m_gmul:
            summaries.append(f"元气×{m_gmul.group(1)}")
            continue
        m_gcg = re.match(r"^genki\+=consumedGenki\*([\d\.]+)$", action)
        if m_gcg:
            pct_cg = int(round(float(m_gcg.group(1)) * 100))
            summaries.append(f"返还消耗元气×{pct_cg}%")
            continue
        m_gu = re.match(r"^genki\+=(\d+)\+cardsUsed\*(\d+)$", action)
        if m_gu:
            summaries.append(f"元气+{m_gu.group(1)}+已用牌×{m_gu.group(2)}")
            continue
        m = re.match(r"^genki\+=(\d+)$", action)
        if m:
            summaries.append(f"元气+{m.group(1)}")
            continue
        m_fg = re.match(r"^fixedGenki\+=(\d+)$", action)
        if m_fg:
            summaries.append(f"固定元气+{m_fg.group(1)}")
            continue
        m_ngt = re.match(r"^nullifyGenkiTurns\+=(\d+)$", action)
        if m_ngt:
            summaries.append(f"元气增加无效+{m_ngt.group(1)}回合")
            continue
        m_fsp = re.match(r"^fixedStamina\+=maxStamina\*([\d\.]+)$", action)
        if m_fsp:
            pct_fsp = int(round(float(m_fsp.group(1)) * 100))
            summaries.append(f"回复{pct_fsp}%最大体力")
            continue
        m = re.match(r"^fixedStamina\+=(\d+)$", action)
        if m:
            summaries.append(f"体力+{m.group(1)}")
            continue
        m = re.match(r"^fixedStamina\-=(\d+)$", action)
        if m:
            summaries.append(f"红血直扣{m.group(1)}")
            continue

        # Buffs
        if re.match(r"^concentration\+=goodConditionTurns$", action):
            summaries.append("集中+当前好调")
            continue
        m_cmul = re.match(r"^concentration\*=([\d\.]+)$", action)
        if m_cmul:
            summaries.append(f"集中×{m_cmul.group(1)}")
            continue
        m = re.match(r"^concentration\+=(\d+)$", action)
        if m:
            summaries.append(f"集中+{m.group(1)}")
            continue
        m_mmul = re.match(r"^motivation\*=([\d\.]+)$", action)
        if m_mmul:
            summaries.append(f"干劲×{m_mmul.group(1)}")
            continue
        m = re.match(r"^motivation\+=(\d+)$", action)
        if m:
            summaries.append(f"干劲+{m.group(1)}")
            continue
        m = re.match(r"^goodConditionTurns=0\b", action)
        if m:
            summaries.append("好调归零")
            continue
        m = re.match(r"^goodConditionTurns\+=(\d+)$", action)
        if m:
            summaries.append(f"好调+{m.group(1)}回合")
            continue
        m_gc_cc = re.match(r"^goodConditionTurns\+=countCards\[([^\]]+)\]$", action)
        if m_gc_cc:
            pool_gc = m_gc_cc.group(1)
            summaries.append("除外区每张衍生卡好调+1" if "removed" in pool_gc else "每张目标卡好调+1")
            continue
        m_gi_cc = re.match(r"^goodImpressionTurns\+=(\d+)\*countCards\[([^\]]+)\]$", action)
        if m_gi_cc:
            per_c, pool_c = m_gi_cc.group(1), m_gi_cc.group(2)
            if "deck" in pool_c and "discarded" in pool_c:
                summaries.append(f"牌库弃牌每张好印象+{per_c}")
            elif "removed" in pool_c:
                summaries.append(f"除外每张好印象+{per_c}")
            else:
                summaries.append(f"每张卡好印象+{per_c}")
            continue
        m_gi_cons = re.match(r"^goodImpressionTurns\+=consumedGoodImpressionTurns\*([\d\.]+)$", action)
        if m_gi_cons:
            pct_cgi = int(round(float(m_gi_cons.group(1)) * 100))
            summaries.append(f"返还消耗好印象×{pct_cgi}%")
            continue
        m = re.match(r"^goodImpressionTurns\+=(\d+)$", action)
        if m:
            summaries.append(f"好印象+{m.group(1)}回合")
            continue
        m_gim = re.match(r"^goodImpressionTurns\*=([\d\.]+)$", action)
        if m_gim:
            summaries.append(f"好印象×{m_gim.group(1)}")
            continue
        m = re.match(r"^perfectConditionTurns\+=(\d+)$", action)
        if m:
            summaries.append(f"绝好调+{m.group(1)}回合")
            continue
        m = re.match(r"^prideTurns\+=(\d+)$", action)
        if m:
            summaries.append(f"自尊(プライド)+{m.group(1)}回合")
            continue
        m = re.match(r"^fullPowerCharge\+=(\d+)$", action)
        if m:
            summaries.append(f"全力充能+{m.group(1)}")
            continue
        m = re.match(r"^cardUsesRemaining\+=(\d+)$", action)
        if m:
            summaries.append(f"出牌次数+{m.group(1)}")
            continue
        m_tr = re.match(r"^turnsRemaining\+=(\d+)$", action)
        if m_tr:
            summaries.append(f"回合追加+{m_tr.group(1)}")
            continue
        m_dce = re.match(r"^doubleCardEffectCards\+=(\d+)$", action)
        if m_dce:
            summaries.append(f"下张卡效果追加发动+{m_dce.group(1)}次")
            continue
        m_ncc = re.match(r"^nullifyCostCards\+=(\d+)$", action)
        if m_ncc:
            summaries.append(f"体力消耗归零+{m_ncc.group(1)}次")
            continue
        m_nat = re.match(r"^noActiveTurns\+=(\d+)$", action)
        if m_nat:
            summaries.append(f"禁主动卡+{m_nat.group(1)}回合")
            continue
        m_nfpt = re.match(r"^noFullPowerTurns\+=(\d+)$", action)
        if m_nfpt:
            summaries.append(f"全力变更不可+{m_nfpt.group(1)}回合")
            continue
        m_pct = re.match(r"^poorConditionTurns\+=(\d+)$", action)
        if m_pct:
            summaries.append(f"不调+{m_pct.group(1)}回合")
            continue
        m_sub_stat = re.match(
            r"^(perfectConditionTurns|goodConditionTurns|goodImpressionTurns|concentration|motivation)-=(\d+)$",
            action,
        )
        if m_sub_stat:
            st_zh = _SUMMARIZE_STAT_ZH[m_sub_stat.group(1)]
            summaries.append(f"{st_zh}-{m_sub_stat.group(2)}")
            continue
        m_nd = re.match(r"^nullifyDebuff\+=(\d+)$", action)
        if m_nd:
            summaries.append(f"低下状态无效+{m_nd.group(1)}")
            continue
        m_rd = re.match(r"^removeDebuffs\((\d+)\)$", action)
        if m_rd:
            summaries.append(f"净化{m_rd.group(1)}个低下状态")
            continue
        m_cr = re.match(r"^costReduction\+=(\d+)$", action)
        if m_cr:
            summaries.append(f"消耗体力削减+{m_cr.group(1)}")
            continue
        m_ci = re.match(r"^costIncrease\+=(\d+)$", action)
        if m_ci:
            summaries.append(f"消耗体力增加+{m_ci.group(1)}")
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
            m_dc_n = re.match(r"^drawCard\((\d+)\)$", action)
            summaries.append(f"抽{m_dc_n.group(1)}张" if m_dc_n else "抽卡")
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
        elif re.search(r"setGoodImpressionTurnsBuff\(([\d\.]+)(?:,(\d+))?\)", action):
            m_gib = re.search(r"setGoodImpressionTurnsBuff\(([\d\.]+)(?:,(\d+))?\)", action)
            pct_gib = int(round(float(m_gib.group(1)) * 100))
            dur_gib = m_gib.group(2)
            summaries.append(f"好印象获得+{pct_gib}%({dur_gib}T)" if dur_gib else f"好印象获得+{pct_gib}%")
        elif re.search(r"setGoodImpressionTurnsAdditionBuff\((\d+)(?:,(\d+))?\)", action):
            m_giab = re.search(r"setGoodImpressionTurnsAdditionBuff\((\d+)(?:,(\d+))?\)", action)
            summaries.append(f"好印象获得+{m_giab.group(1)}({m_giab.group(2)}T)" if m_giab.group(2) else f"好印象获得+{m_giab.group(1)}")
        elif re.search(r"setMotivationBuff\(([\d\.]+)(?:,(\d+))?\)", action):
            m_mb = re.search(r"setMotivationBuff\(([\d\.]+)(?:,(\d+))?\)", action)
            pct_mb = int(round(float(m_mb.group(1)) * 100))
            dur_mb = m_mb.group(2)
            summaries.append(f"干劲获得+{pct_mb}%({dur_mb}T)" if dur_mb else f"干劲获得+{pct_mb}%")
        elif re.search(r"setMotivationAdditionBuff\((\d+)(?:,(\d+))?\)", action):
            m_mab = re.search(r"setMotivationAdditionBuff\((\d+)(?:,(\d+))?\)", action)
            summaries.append(f"干劲获得+{m_mab.group(1)}({m_mab.group(2)}T)" if m_mab.group(2) else f"干劲获得+{m_mab.group(1)}")
        elif re.search(r"setGoodImpressionTurnsTimesBuff\((\d+)(?:,(\d+))?\)", action):
            m_git = re.search(r"setGoodImpressionTurnsTimesBuff\((\d+)(?:,(\d+))?\)", action)
            summaries.append(
                f"好印象追加发动+{m_git.group(1)}({m_git.group(2)}T)"
                if m_git.group(2)
                else f"好印象追加发动+{m_git.group(1)}"
            )
        elif re.search(r"setGoodConditionTurnsBuff\(([\d\.]+)(?:,(\d+))?\)", action):
            m_gcb = re.search(r"setGoodConditionTurnsBuff\(([\d\.]+)(?:,(\d+))?\)", action)
            pct_gcb = int(round(float(m_gcb.group(1)) * 100))
            dur_gcb = m_gcb.group(2)
            summaries.append(f"好调获得+{pct_gcb}%({dur_gcb}T)" if dur_gcb else f"好调获得+{pct_gcb}%")
        elif re.search(r"setGoodConditionTurnsAdditionBuff\((\d+)(?:,(\d+))?\)", action):
            m_gcab = re.search(r"setGoodConditionTurnsAdditionBuff\((\d+)(?:,(\d+))?\)", action)
            summaries.append(
                f"好调获得+{m_gcab.group(1)}({m_gcab.group(2)}T)"
                if m_gcab.group(2)
                else f"好调获得+{m_gcab.group(1)}"
            )
        elif re.search(r"setFullPowerChargeAdditionBuff\((\d+)(?:,(\d+))?\)", action):
            m_fpa = re.search(r"setFullPowerChargeAdditionBuff\((\d+)(?:,(\d+))?\)", action)
            summaries.append(
                f"全力值获得+{m_fpa.group(1)}({m_fpa.group(2)}T)"
                if m_fpa.group(2)
                else f"全力值获得+{m_fpa.group(1)}"
            )
        elif re.search(r"setFullPowerChargeBuff\(([\d\.]+)(?:,(\d+))?\)", action):
            m_fpb = re.search(r"setFullPowerChargeBuff\(([\d\.]+)(?:,(\d+))?\)", action)
            pct_fpb = int(round(float(m_fpb.group(1)) * 100))
            summaries.append(
                f"全力值获得+{pct_fpb}%({m_fpb.group(2)}T)"
                if m_fpb.group(2)
                else f"全力值获得+{pct_fpb}%"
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
        is_ok = bool(context.get("isPreservation") or stance in ("preservation", "preservation2", "leisure"))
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
                desc = f"需当前体力{op_zh}最大体力的{pct}%"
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
            elif lhs == "strengthTimes":
                desc = f"需本场进入强气≥{rhs}次"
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
        dbc = int(context.get("doubleBuffCostTurns", 0) or 0) if context else 0
        is_anomaly_ctx = var == "fullPowerCharge" or (
            bool(context) and str(context.get("plan") or "").strip().lower() == "anomaly"
        )
        if dbc > 0:
            eff_amt = (amt + dbc) if is_anomaly_ctx else (amt * 2)
        else:
            eff_amt = amt
        var_zh = _COST_BUFF_ZH.get(var, var)
        if context is not None:
            cur_v = int(context.get(var, 0) or 0)
            mark = "✅已够" if cur_v >= eff_amt else f"❌不足(当前{cur_v})"
            parts.append(f"消耗{var_zh}{eff_amt}[{mark}]")
        else:
            parts.append(f"消耗{var_zh}{eff_amt}")

    cond_s = (dsl_conditions or "").strip()
    if cond_s:
        for sub_c in [c.strip() for c in re.split(r"[;&]", cond_s) if c.strip()]:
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
    elif "useRandomCardFree[baseId(811)]" in eff_s or ("baseId(811)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，手牌保有《自然体の魅力(+)》时每出牌后自动免费再演(每T限1·共4次)")
    elif "useRandomCardFree[baseId(807)]" in eff_s or ("baseId(807)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，后续每次使用《燃え盛る青い炎(+)》自动免费再使用并再次将其置顶牌库(每T限1·共2次)")
    elif "useRandomCardFree[baseId(871)]" in eff_s or ("baseId(871)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，最终回合开始自动免费再演(共3次)，每次依旧触发+1使用数与加好印象/干劲")
    elif "useRandomCardFree[baseId(942)]" in eff_s or ("baseId(942)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，后续全力回合开始时自动免费再演(共2次)，且全力回数≥2使用后自身打分回数+1(共2次)")
    elif "useRandomCardFree[baseId(946)]" in eff_s or ("baseId(946)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，剩余≤3回合开始时自动免费再演(每T限1·共3次)")
    elif "useRandomCardFree[baseId(952)]" in eff_s or ("baseId(952)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，每2回合若当前干劲≥12自动免费再演(共2次)")
    elif "useRandomCardFree[baseId(956)]" in eff_s or ("baseId(956)" in eff_s and "removed" in eff_s):
        parts.append("触发机制(再演): 本卡打出进【除外】后，直接效果增加好印象且好印象≥10时自动免费再演(每T限1·共5次)")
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
    elif "at:concentrationIncreased" in act_s and "concentrationDelta>=" in act_s:
        parts.append("触发机制: 后续直接效果单次增加集中≥7时追加得分+12(集中×1.5)")
    elif "at:genkiIncreased" in act_s and "genkiDelta>=" in act_s:
        m_gd_i = re.search(r"genkiDelta>=(\d+)", act_s)
        parts.append(f"触发机制: 后续直接效果单次增加元气≥{m_gd_i.group(1)}时按当前元气倍率追加得分")
    elif "at:motivationIncreased" in act_s and "moveRandomToTopOfDeck" in act_s:
        parts.append("触发机制: 后续5回合内每次直接增加干劲时随机将1张M(精神)卡置于牌库顶")
    elif "at:staminaDecreased" in act_s and "parentPhase==processCost" in act_s:
        m_sd_lim = re.search(r"limit:(\d+)", act_s)
        lim_s = f"前{m_sd_lim.group(1)}次" if m_sd_lim else "每次"
        parts.append(f"触发机制: 后续{lim_s}因技能卡费用减少体力时自动回复元气")
    elif "at:afterCardUsed" in act_s and "cardHasEffect(genki)" in act_s:
        parts.append("触发机制: 后续每打出含元气(盾)效果的技能卡后自动好印象+1")
    elif "at:afterCardUsed" in act_s and "cardHasEffect(goodImpressionTurns)" in act_s:
        parts.append("触发机制: 后续每打出含好印象效果的技能卡后按好印象倍率追加得分")
    elif "at:afterCardUsed[active]" in act_s and "effectCounter%" in act_s:
        parts.append("触发机制: 后续每打出2张A(主动)卡追击按好调倍率得分(限3次)")
    elif "at:cardRemoved" in act_s:
        parts.append("触发机制: 后续每次有技能卡移动至【除外】时追加好调+2")
    elif "at:cardUsed[active]" in act_s and "doubleCardEffectCards+=1" in act_s:
        parts.append("触发机制: 下一张非L主动(A)卡效果追加发动1次(1T)")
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
    elif (
        "if:" in act_s
        and "at:concentrationIncreased" not in act_s
        and "at:afterCardUsed[active]" not in act_s
        and "doubleCardEffectCards+=1" not in act_s
    ):
        for m_if in re.finditer(r"if:([a-zA-Z0-9_>=<!.*]+)", act_s):
            tok_if = m_if.group(1)
            if any(
                skip in tok_if
                for skip in ("isDirectEffect", "cardHasEffect", "parentPhase", "effectCounter", "cardRarity", "usedCardBaseId")
            ):
                continue
            parts.append(f"附加效果条件({_describe_single_condition_zh(tok_if, context=None)})")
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

    raw_stance = stance if (stance and stance != "none") else (buffs.get("stance") or stance or "none")
    cur_stance = str(raw_stance or "none")
    battle_plan = str(card.get("battle_plan") or "").strip().lower()
    card_plan = str(card.get("plan") or "").strip().lower()
    buff_plan = str(buffs.get("plan") or "").strip().lower()
    is_anomaly_card = "anomaly" in (battle_plan, card_plan, buff_plan)
    eff_plan = "anomaly" if is_anomaly_card else (battle_plan or card_plan or buff_plan)

    context: Dict[str, Any] = dict(buffs)
    context.update(
        {
            "plan": eff_plan,
            "stamina": stamina,
            "maxStamina": max_stamina,
            "genki": genki,
            "score": score,
            "turn": turn,
            "turnsElapsed": max(0, turn - 1),
            "turnsRemaining": turns_remaining,
            "removedCards": removed_count,
            "stance": cur_stance,
            "isFullPower": cur_stance == "fullPower" or bool(buffs.get("isFullPower")),
            "isPreservation": cur_stance in ("preservation", "preservation2", "leisure") or bool(buffs.get("isPreservation")),
            "isStrength": cur_stance in ("strength", "strength2") or bool(buffs.get("isStrength")),
        }
    )

    stance_cost_mult = (
        2.0
        if cur_stance in ("strength", "strength2")
        else 0.5
        if cur_stance == "preservation"
        else 0.25
        if cur_stance == "preservation2"
        else 0.0
        if cur_stance == "leisure"
        else 1.0
    )

    cost_type = "free"
    raw_cost = 0
    effective_cost = 0
    shield_cost = 0
    actual_hp_cost = 0
    gate_hp_cost = 0
    buff_cost_fail = ""

    if dsl_cost:
        cost_match = re.match(r"^([a-zA-Z]+)-=(\d+)$", dsl_cost)
        if cost_match:
            var = cost_match.group(1)
            raw_cost = int(cost_match.group(2))
            if var == "cost":
                base_float = float(raw_cost) * stance_cost_mult
                if buffs.get("halfCostTurns", 0) > 0:
                    base_float *= 0.5
                if buffs.get("doubleCostTurns", 0) > 0:
                    base_float *= 2.0
                unnullified_cost = max(
                    0,
                    ceil_int(base_float)
                    - int(buffs.get("costReduction", 0) or 0)
                    + int(buffs.get("costIncrease", 0) or 0),
                )
                is_nullified = (
                    buffs.get("nullifyCostCards", 0) > 0
                    or (
                        str(card.get("type") or "").strip().lower() == "active"
                        and buffs.get("nullifyCostActiveCards", 0) > 0
                    )
                )
                if is_nullified:
                    effective_cost = 0
                else:
                    effective_cost = unnullified_cost
                cost_type = "free" if raw_cost == 0 else "green"
                shield_cost = min(max(0, genki), effective_cost)
                actual_hp_cost = max(0, effective_cost - max(0, genki))
                gate_hp_cost = max(0, unnullified_cost - max(0, genki)) if is_anomaly_card else actual_hp_cost
            elif var == "stamina":
                cost_type = "red"
                base_float = float(raw_cost) * stance_cost_mult
                effective_cost = max(
                    0,
                    ceil_int(base_float)
                    - int(buffs.get("costReduction", 0) or 0)
                    + int(buffs.get("costIncrease", 0) or 0),
                )
                shield_cost = 0
                actual_hp_cost = effective_cost
                gate_hp_cost = effective_cost
            else:
                cost_type = "buff"
                dbc = int(buffs.get("doubleBuffCostTurns", 0) or 0)
                if dbc > 0:
                    effective_cost = (
                        (raw_cost + dbc) if (var == "fullPowerCharge" or is_anomaly_card) else (raw_cost * 2)
                    )
                else:
                    effective_cost = raw_cost
                curr_buff_val = buffs.get(var, 0)
                if curr_buff_val < effective_cost:
                    buff_cost_fail = f"{var}不足(需{effective_cost},当前{curr_buff_val})"

    # Also account for fixedStamina-= in dsl_actions if paired with a green cost
    m_fixed = re.search(r"(?<![a-zA-Z])fixedStamina-=(\d+)", dsl_actions)
    if m_fixed and cost_type != "red":
        fixed_loss = int(m_fixed.group(1))
        if fixed_loss > 0:
            actual_hp_cost += fixed_loss
            gate_hp_cost += fixed_loss
            if cost_type == "free":
                cost_type = "red"
                raw_cost = fixed_loss
                effective_cost = fixed_loss

    # Anomaly strength2 (+1 fixed HP on any skill card after cardUsed, unaffected by nullifyCostCards;
    # not a pre-play cost gate so 1 HP can still play a 0-cost card and drop to 0 HP).
    if cur_stance == "strength2":
        actual_hp_cost += 1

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
    elif stamina <= gate_hp_cost:
        playable = False
        if cost_type == "red":
            reason = f"体力不足(🔴红血直扣{gate_hp_cost}无视护盾,当前体力{stamina})"
        else:
            reason = f"体力不足(需扣血{gate_hp_cost},当前体力{stamina})"
    elif dsl_cond:
        for sub_c in [c.strip() for c in re.split(r"[;&]", dsl_cond) if c.strip()]:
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
