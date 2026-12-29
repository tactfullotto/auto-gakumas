"""Plan-independent battle heuristics and tactical constraints for Gakumas (Sense / Logic / Anomaly)."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from demo.sim.battle_simulator import CardConfig, CardInstance, DrinkConfig, HeadlessBattleSimulator


def _strip_at_blocks(dsl: str) -> str:
    """Remove all `at:<phase>[...] { ... }` blocks (including nested braces) from a DSL string."""
    if not dsl or "at:" not in dsl.lower():
        return dsl or ""
    out: List[str] = []
    i = 0
    n = len(dsl)
    while i < n:
        m = re.match(r"\bat\s*:", dsl[i:], flags=re.IGNORECASE)
        if m:
            j = i + m.end()
            while j < n and dsl[j] != "{":
                j += 1
            if j < n and dsl[j] == "{":
                depth = 1
                j += 1
                while j < n and depth > 0:
                    if dsl[j] == "{":
                        depth += 1
                    elif dsl[j] == "}":
                        depth -= 1
                    j += 1
                i = j
                continue
        out.append(dsl[i])
        i += 1
    return "".join(out)


class BasePlanBattleRules:
    """Common/shared drink and card classification shared by all produce plans."""

    plan_name: str = "common"

    EARLY_AUTO_PLAY_DRINK_IDS: frozenset[int] = frozenset({20, 23, 24})

    @classmethod
    def is_early_auto_play_drink(cls, drink: Any) -> bool:
        """Return True for 0-cost, 0-downside permanent end-of-turn passive drinks
        (#20 厳選初星マキアート / #23 厳選初星ティー / #24 厳選初星ブレンド)
        that strictly dominate being used as early as possible without search."""
        if isinstance(drink, int):
            return int(drink) in cls.EARLY_AUTO_PLAY_DRINK_IDS
        did = int(getattr(drink, "drink_id", 0) or 0)
        if did in cls.EARLY_AUTO_PLAY_DRINK_IDS:
            return True
        dsl_l = str(getattr(drink, "dsl_actions", "") or "").lower().strip()
        if not dsl_l:
            return False
        return bool(
            re.fullmatch(
                r"at:endofturn\s*\{\s*(concentration|goodimpressionturns|motivation)\s*\+=\s*\d+\s*;?\s*\}",
                dsl_l,
            )
        )

    @classmethod
    def should_auto_play_early_drink_now(
        cls,
        sim: "HeadlessBattleSimulator",
        drink: Any,
        *,
        rem_turns: Optional[int] = None,
    ) -> bool:
        """Return True when an early-optimal permanent passive drink should fire immediately without search."""
        if not cls.is_early_auto_play_drink(drink):
            return False
        eff_rem = int(rem_turns if rem_turns is not None else sim.effective_turns_remaining())
        did = int(drink) if isinstance(drink, int) else int(getattr(drink, "drink_id", 0) or 0)
        dsl_l = "" if isinstance(drink, int) else str(getattr(drink, "dsl_actions", "") or "").lower()
        # #23 (goodImpressionTurns+=1 at endOfTurn) triggers BEFORE EOT Good Impression score settlement,
        # so it yields free score even on the final turn (eff_rem >= 1).
        # #20 (concentration+=1) and #24 (motivation+=1) only help subsequent turns (eff_rem >= 2).
        if did == 23 or "goodimpressionturns" in dsl_l:
            return eff_rem >= 1
        return eff_rem >= 2

    @staticmethod
    def is_trouble_card(card_cfg: Any) -> bool:
        """Return True for trouble/interference cards (e.g. #23 眠気)."""
        return card_cfg.card_type == "trouble" or card_cfg.base_id == 23 or card_cfg.card_id == 23

    @staticmethod
    def is_score_buff_drink(drink: Any) -> bool:
        """Return True for common drinks granting timed score-gain multiplier (`setScoreBuff`, e.g. #12, #14)."""
        return drink.drink_id in (12, 14) or "setscorebuff(" in (drink.dsl_actions or "").lower()

    @staticmethod
    def score_buff_drink_duration(drink: Any) -> int:
        """Return timed turn duration for `setScoreBuff(amount, turns)` drinks (#12=3t, #14=5t)."""
        dsl_l = (drink.dsl_actions or "").lower()
        m_dur = re.search(r"setscorebuff\([^,]+,\s*(\d+)\)", dsl_l)
        if m_dur:
            return max(1, int(m_dur.group(1)))
        if drink.drink_id == 12:
            return 3
        if drink.drink_id == 14:
            return 5
        return 0

    def is_tutor_drink(self, drink: Any) -> bool:
        """Return True for plan-specific tutor drinks moving a chosen card from draw/discard to hand."""
        return False

    def is_hand_upgrade_drink(self, drink: Any) -> bool:
        """Return True for drinks that upgrade cards in the current hand (e.g. #11 フレッシュビネガー, #21)."""
        return int(getattr(drink, "drink_id", 0) or 0) in (11, 21) or "upgradehand" in (
            getattr(drink, "dsl_actions", "") or ""
        ).lower()

    def is_exchange_hand_drink(self, drink: Any) -> bool:
        """Return True for drinks that replace the current hand (`exchangeHand`, e.g. #9 ミックススムージー)."""
        return int(getattr(drink, "drink_id", 0) or 0) == 9 or "exchangehand" in (
            getattr(drink, "dsl_actions", "") or ""
        ).lower()

    def is_active_retrigger_drink(self, drink: Any) -> bool:
        """Return True for plan-specific drinks that grant an Active-only card effect retrigger."""
        return False

    def is_late_scaling_finisher(self, cfg: Any) -> bool:
        """Return True for plan-specific limit=1 finishers scaling with total cardsUsed."""
        return False

    def is_resource_zeroing_finisher(self, cfg: Any) -> bool:
        """Return True for plan-specific limit=1 finishers that scale on a stat and immediately zero it."""
        return False

    def is_double_effect_enabler(self, cfg: Any) -> bool:
        """Return True for plan-specific cards granting `doubleCardEffectCards+=`."""
        return False

    def is_timed_score_buff_card(self, cfg: Any) -> bool:
        """Return True for plan-specific single-use cards granting timed `setScoreBuff`."""
        return False

    def is_kimegao_burst_card(self, cfg: Any) -> bool:
        """Return True for Logic-specific `#777/#778` burst cards."""
        return False

    def has_unexhausted_kimegao_card(self, sim: "HeadlessBattleSimulator") -> bool:
        """Return True if an unexhausted `#777/#778` burst card exists in the deck (Logic only)."""
        return False

    def is_senobi_delayed_burst_card(self, cfg: Any) -> bool:
        """Return True for Logic-specific `#771/#772` delayed genki-scaling burst cards."""
        return False

    def has_unexhausted_senobi_card(self, sim: "HeadlessBattleSimulator") -> bool:
        """Return True if an unexhausted `#771/#772` burst card exists in the deck (Logic only)."""
        return False

    def should_hold_senobi_now(self, sim: "HeadlessBattleSimulator") -> bool:
        """Return True when `#771/#772 せのびの魔法(+)` should be held for its optimal 4-turn landing window."""
        return False

    def should_force_drink25_senobi_combo_now(self, sim: "HeadlessBattleSimulator") -> bool:
        """Return True when `#25 -> #771/#772` must be forced immediately to avoid missing the landing window."""
        return False

    def should_hold_zeroing_for_same_turn_uses(
        self,
        sim: "HeadlessBattleSimulator",
        card_cfg: "CardConfig",
    ) -> bool:
        """On the true final turn (`eff_rem == 1`) with `card_uses_remaining >= 2`, hold a resource-zeroing
        finisher (`#152/#153`, `#618/#619`) behind other safe beneficial cards in hand so we don't zero
        genki / goodConditionTurns before finishing remaining plays."""
        return False

    def drink_draw_count(self, drink: Any) -> int:
        """Count immediate cards added/drawn to hand by a drink (ignoring delayed `at:` triggers)."""
        dsl_l = (drink.dsl_actions or "").lower()
        if self.is_tutor_drink(drink) or "moveselectedtohand" in dsl_l:
            return 1
        top_part = re.split(r"\bat\s*:", re.sub(r"\{[^}]*\}", "", dsl_l), maxsplit=1)[0]
        total = sum(int(m) for m in re.findall(r"drawcard\s*\(\s*(\d+)\s*\)", top_part))
        rem_top = re.sub(r"drawcard\s*\([^)]*\)", "", top_part)
        total += len(re.findall(r"\bdrawcard\b", rem_top))
        return total

    def is_pure_extra_use_drink(self, drink: Any) -> bool:
        """Return True for pure +card-use common drinks with no side effects (e.g. #18 初星ホエイプロテイン)."""
        if drink.drink_id == 18:
            return True
        dsl_l = (drink.dsl_actions or "").lower()
        if "cardusesremaining+=" not in dsl_l:
            return False
        if (
            self.is_tutor_drink(drink)
            or self.is_score_buff_drink(drink)
            or self.is_active_retrigger_drink(drink)
            or "doublecardeffectcards" in dsl_l
            or "moveselectedtohand" in dsl_l
            or self.drink_draw_count(drink) > 0
        ):
            return False
        rem = re.sub(r"cardusesremaining\s*\+=\s*\d+", "", dsl_l)
        rem = re.sub(r"[\s;]+", "", rem)
        return rem == ""

    def should_hold_action(
        self,
        sim: "HeadlessBattleSimulator",
        *,
        card_cfg: Optional["CardConfig"] = None,
        drink_cfg: Optional["DrinkConfig"] = None,
        fin_window: int = 0,
        has_813: Optional[bool] = None,
        has_zeroing: Optional[bool] = None,
        has_kimegao: Optional[bool] = None,
        has_senobi: Optional[bool] = None,
    ) -> bool:
        """Hold plan-specific burst cards/drinks until their optimal window."""
        return False

    def should_forbid_double_on_card(
        self,
        sim: "HeadlessBattleSimulator",
        card_cfg: "CardConfig",
        *,
        has_other_double_target: bool = True,
    ) -> bool:
        """Prevent wasting armed 2x on a plan's resource-zeroing finisher."""
        return False

    def can_use_active_retrigger_drink_now(
        self,
        sim: "HeadlessBattleSimulator",
        drink: "DrinkConfig",
    ) -> bool:
        """Permit plan-owned Active-retrigger drinks only when valid; disallow Logic #25 on non-Logic plans."""
        dsl_l = (drink.dsl_actions or "").lower()
        if drink.drink_id == 25 or "doublecardeffectcards" in dsl_l:
            return False
        return True

    def can_drink25_combo_kimegao_now(
        self,
        sim: "HeadlessBattleSimulator",
        drink: "DrinkConfig",
        kimegao_inst: Optional["CardInstance"] = None,
    ) -> bool:
        """Return True when Logic #25 can immediately combo with an affordable `#777/#778`."""
        return False

    def has_ready_drink25_kimegao_combo(self, sim: "HeadlessBattleSimulator") -> bool:
        """Return True if an armed-ready Logic `#25 -> #777/#778` combo exists in hand."""
        return False

    def can_drink25_combo_senobi_now(
        self,
        sim: "HeadlessBattleSimulator",
        drink: "DrinkConfig",
        senobi_inst: Optional["CardInstance"] = None,
    ) -> bool:
        """Return True when Logic #25 can immediately combo with an affordable `#771/#772`."""
        return False

    def has_ready_drink25_senobi_combo(self, sim: "HeadlessBattleSimulator") -> bool:
        """Return True if an armed-ready Logic `#25 -> #771/#772` combo exists in hand."""
        return False

    def narrow_armed_or_combo_action_map(
        self,
        sim: "HeadlessBattleSimulator",
        action_map: Dict[int, Tuple[str, int]],
        *,
        fin_window: int = 0,
        end_turn_action_id: int = -1,
    ) -> Tuple[Optional[Dict[int, Tuple[str, int]]], bool]:
        """Return `(filtered_action_map_or_None, early_return_flag)` for plan-specific armed/combo states."""
        return None, False

    def narrow_armed_or_combo_root_legal(
        self,
        sim: "HeadlessBattleSimulator",
        root_legal: List[int],
        root_map: Dict[int, Tuple[str, int]],
        *,
        fin_window: int = 0,
        end_turn_action_id: int = -1,
    ) -> Tuple[Optional[List[int]], bool]:
        """Return `(filtered_root_legal_or_None, handled_armed_active)` for SO-ISMCTS root pruning."""
        return None, False

    def apply_ismcts_priors(
        self,
        sim: "HeadlessBattleSimulator",
        legal_actions: List[int],
        action_map: Dict[int, Tuple[str, int]],
        priors: Any,
        cfg: Any,
    ) -> bool:
        """Optionally boost plan-specific prior probabilities; return True if modified."""
        return False


def _can_play_other_before_zeroing_safely(
    sim: "HeadlessBattleSimulator",
    rules: BasePlanBattleRules,
    z_cfg: "CardConfig",
    *,
    is_logic: bool,
) -> bool:
    """Return True if `eff_rem == 1`, `card_uses_remaining >= 2`, and another playable non-trouble,
    non-zeroing card in hand can be played first without starving `z_cfg`'s cost."""
    if sim.effective_turns_remaining() != 1 or sim.card_uses_remaining < 2:
        return False
    z_inst = next(
        (c for c in sim.hand if c.cfg.card_id == z_cfg.card_id or c.cfg.base_id == z_cfg.base_id),
        None,
    )
    if z_inst is None or not sim.can_play_card(z_inst):
        return False
    z_var, z_amt = sim._effective_cost(z_inst.cfg, owner=z_inst)
    for other in sim.hand:
        if other is z_inst:
            continue
        if rules.is_trouble_card(other.cfg) or rules.is_resource_zeroing_finisher(other.cfg):
            continue
        if not sim.can_play_card(other):
            continue
        o_var, o_amt = sim._effective_cost(other.cfg, owner=other)
        if is_logic:
            # Don't force a tiny genki-draining filler card ahead of #152/#153 unless it gains genki,
            # scales score on genki, or is a free action card.
            if (
                o_var == "cost"
                and o_amt > 0
                and not getattr(other.cfg, "_has_genki_action", False)
                and not getattr(other.cfg, "_has_genki_score_scaling", False)
                and not sim.is_free_action_card(other)
            ):
                continue
        else:
            if (
                o_var == "goodConditionTurns"
                and o_amt > 0
                and not getattr(other.cfg, "_has_score_action", False)
                and not sim.is_free_action_card(other)
            ):
                continue
        post_buff_delta: Dict[str, int] = {}
        if o_var == "cost":
            spend_g = min(sim.genki, o_amt)
            post_genki = sim.genki - spend_g
            post_stamina = sim.stamina - (o_amt - spend_g)
        elif o_var == "stamina":
            post_genki = sim.genki
            post_stamina = sim.stamina - o_amt
        elif o_var == "none":
            post_genki = sim.genki
            post_stamina = sim.stamina
        else:
            post_genki = sim.genki
            post_stamina = sim.stamina
            post_buff_delta[o_var] = o_amt
        if post_stamina < 0:
            continue
        if z_var == "cost":
            if (post_genki + post_stamina) >= z_amt:
                return True
        elif z_var == "stamina":
            if post_stamina >= z_amt:
                return True
        elif z_var == "none":
            return True
        else:
            if (int(sim.buffs.get(z_var, 0) or 0) - post_buff_delta.get(z_var, 0)) >= z_amt:
                return True
    return False


def _should_forbid_zeroing_double(
    sim: "HeadlessBattleSimulator",
    rules: BasePlanBattleRules,
    card_cfg: "CardConfig",
    *,
    has_other_double_target: bool = True,
) -> bool:
    """Shared guard against wasting an armed 2x buff/retrigger on a resource-zeroing finisher."""
    if not rules.is_resource_zeroing_finisher(card_cfg) or card_cfg.rarity == "L":
        return False
    is_2x_target = sim.double_card_effect_cards > 0 or (
        sim.has_armed_active_retrigger(same_turn_only=True) and card_cfg.card_type == "active"
    )
    if not is_2x_target:
        return False
    if sim.effective_turns_remaining() > 1:
        return True
    if not has_other_double_target:
        return False
    if sim.card_uses_remaining >= 2:
        return True
    return any(
        sim.can_play_card(inst)
        and sim.is_free_action_card(inst)
        and not rules.is_trouble_card(inst.cfg)
        and not rules.is_resource_zeroing_finisher(inst.cfg)
        and inst.cfg.rarity != "L"
        and (sim.double_card_effect_cards > 0 or inst.cfg.card_type == "active")
        for inst in sim.hand
    )


class SenseBattleRules(BasePlanBattleRules):
    """Sense-plan (センス / 好調・集中) independent cards, drinks, and battle rules."""

    plan_name: str = "sense"

    def is_late_scaling_finisher(self, cfg: Any) -> bool:
        return cfg.limit_count == 1 and (
            cfg.base_id == 813 or "cardsUsed" in (cfg.dsl_actions or "")
        )

    def is_resource_zeroing_finisher(self, cfg: Any) -> bool:
        if cfg.base_id == 618:
            return True
        if cfg.limit_count != 1:
            return False
        dsl = cfg.dsl_actions or ""
        if "score+=" not in dsl:
            return False
        return bool(re.search(r"\b(goodConditionTurns|concentration)\s*=\s*0\b", dsl))

    def is_double_effect_enabler(self, cfg: Any) -> bool:
        if cfg.base_id == 162:
            return True
        # #308/#309 入道雲と、きみ(+) is a goodCondition/halfCost tempo card with a 1-turn active-only retrigger,
        # not an unconditional double-effect enabler to hold until the finisher window.
        if cfg.base_id == 308:
            return False
        dsl = cfg.dsl_actions or ""
        top_part = re.split(r"\bat\s*:", re.sub(r"\{[^}]*\}", "", dsl), maxsplit=1)[0]
        return "doubleCardEffectCards+=" in top_part

    def is_timed_score_buff_card(self, cfg: Any) -> bool:
        if cfg.base_id == 775:
            return True
        if cfg.limit_count == 1:
            top_dsl = _strip_at_blocks(cfg.dsl_actions or "").lower()
            return bool(re.search(r"setscorebuff\([^,]+,\s*(\d+)\)", top_dsl))
        return False

    def is_tutor_drink(self, drink: Any) -> bool:
        return drink.drink_id == 22 or "moveselectedtohand" in (drink.dsl_actions or "").lower()

    def is_hand_upgrade_drink(self, drink: Any) -> bool:
        return drink.drink_id == 21 or "upgradehand" in (drink.dsl_actions or "").lower()

    def should_forbid_double_on_card(
        self,
        sim: "HeadlessBattleSimulator",
        card_cfg: "CardConfig",
        *,
        has_other_double_target: bool = True,
    ) -> bool:
        return _should_forbid_zeroing_double(sim, self, card_cfg, has_other_double_target=has_other_double_target)

    def should_hold_zeroing_for_same_turn_uses(
        self,
        sim: "HeadlessBattleSimulator",
        card_cfg: "CardConfig",
    ) -> bool:
        if not self.is_resource_zeroing_finisher(card_cfg):
            return False
        return _can_play_other_before_zeroing_safely(sim, self, card_cfg, is_logic=False)

    def should_hold_action(
        self,
        sim: "HeadlessBattleSimulator",
        *,
        card_cfg: Optional["CardConfig"] = None,
        drink_cfg: Optional["DrinkConfig"] = None,
        fin_window: int = 0,
        has_813: Optional[bool] = None,
        has_zeroing: Optional[bool] = None,
        has_kimegao: Optional[bool] = None,
        has_senobi: Optional[bool] = None,
    ) -> bool:
        eff_rem = sim.effective_turns_remaining()
        # Hold Sense zeroing finisher (#618/#619) until final turn (effective_turns_remaining == 1),
        # and on the final turn hold behind other safe plays while card_uses_remaining >= 2.
        if card_cfg is not None and self.is_resource_zeroing_finisher(card_cfg):
            if eff_rem > 1 or self.should_hold_zeroing_for_same_turn_uses(sim, card_cfg):
                return True
        # Hold #938/#939 私のなりたい姿(+) (limit=1) until concentration >= 10 so its 3rd 2x-conc hit fires.
        if (
            card_cfg is not None
            and card_cfg.base_id == 938
            and int(sim.buffs.get("concentration", 0) or 0) < 10
            and eff_rem >= 2
        ):
            return True
        # Hold #950 皆さんを夢中に（輝） while #948/#949 皆さんを夢中に(+) is playable in hand so #948/#949 buffs it first.
        if (
            card_cfg is not None
            and card_cfg.base_id == 950
            and any(c.cfg.base_id == 948 and sim.can_play_card(c) for c in sim.hand)
        ):
            return True
        if fin_window <= 0:
            return False
        has_fin = has_813 if has_813 is not None else sim.has_unexhausted_card_family(813)
        has_zfin = has_zeroing if has_zeroing is not None else sim.has_unexhausted_zeroing_finisher()
        has_any_fin = has_fin or has_zfin
        # In a #813/#814 deck, armed 2x unlocks immediate burst (#813/#814, #22 tutor, #12/#14).
        # In a #618/#619-only deck, early #162/#163 2x must not trigger #22/#12/#14/#775 prematurely.
        if sim.double_card_effect_cards > 0 and (has_fin or not has_zfin):
            return False
        if card_cfg is not None:
            if sim.double_card_effect_cards == 0 and eff_rem > fin_window:
                if self.is_late_scaling_finisher(card_cfg):
                    return True
                if has_fin and self.is_double_effect_enabler(card_cfg):
                    return True
            if has_any_fin and self.is_timed_score_buff_card(card_cfg) and eff_rem > max(3, fin_window + 1):
                return True
        if drink_cfg is not None and has_any_fin:
            if self.is_tutor_drink(drink_cfg) and eff_rem > fin_window:
                return True
            if self.is_score_buff_drink(drink_cfg):
                dur = self.score_buff_drink_duration(drink_cfg)
                if dur > 0 and eff_rem > dur:
                    return True
        return False

    def narrow_armed_or_combo_action_map(
        self,
        sim: "HeadlessBattleSimulator",
        action_map: Dict[int, Tuple[str, int]],
        *,
        fin_window: int = 0,
        end_turn_action_id: int = -1,
    ) -> Tuple[Optional[Dict[int, Tuple[str, int]]], bool]:
        if sim.double_card_effect_cards <= 0:
            return None, False
        fin_aids = {
            aid
            for aid, (kind, idx) in action_map.items()
            if kind == "card" and self.is_late_scaling_finisher(sim.hand[idx].cfg)
        }
        if fin_aids:
            return (
                {aid: v for aid, v in action_map.items() if aid in fin_aids or v[0] == "drink"},
                True,
            )
        tutor_aids = {
            aid
            for aid, (kind, idx) in action_map.items()
            if kind == "drink" and self.is_tutor_drink(sim.available_drinks[idx])
        }
        if (
            tutor_aids
            and len(sim.hand) < sim.MAX_HAND_SIZE
            and any(c.cfg.base_id == 813 for z in (sim.draw_pile, sim.discard_pile) for c in z)
        ):
            return (
                {
                    aid: v
                    for aid, v in action_map.items()
                    if aid in tutor_aids or (v[0] == "drink" and self.is_score_buff_drink(sim.available_drinks[v[1]]))
                },
                True,
            )
        eff_rem = sim.effective_turns_remaining()
        if (
            eff_rem > 1
            and eff_rem <= max(2, fin_window)
            and len(sim.draw_pile) <= 3
            and any(c.cfg.base_id == 813 for c in sim.draw_pile)
            and end_turn_action_id in action_map
        ):
            return (
                {
                    aid: v
                    for aid, v in action_map.items()
                    if aid == end_turn_action_id or v[0] == "drink"
                },
                True,
            )
        return None, False

    def narrow_armed_or_combo_root_legal(
        self,
        sim: "HeadlessBattleSimulator",
        root_legal: List[int],
        root_map: Dict[int, Tuple[str, int]],
        *,
        fin_window: int = 0,
        end_turn_action_id: int = -1,
    ) -> Tuple[Optional[List[int]], bool]:
        if sim.double_card_effect_cards <= 0:
            return None, False
        fin_root = {
            a
            for a in root_legal
            if root_map.get(a, ("", -1))[0] == "card"
            and self.is_late_scaling_finisher(sim.hand[root_map[a][1]].cfg)
        }
        if fin_root:
            pruned = [a for a in root_legal if a in fin_root or root_map.get(a, ("", -1))[0] == "drink"]
            if pruned:
                return pruned, True
        if (
            len(sim.hand) < sim.MAX_HAND_SIZE
            and any(c.cfg.base_id == 813 for z in (sim.draw_pile, sim.discard_pile) for c in z)
        ):
            tutor_root = {
                a
                for a in root_legal
                if root_map.get(a, ("", -1))[0] == "drink"
                and self.is_tutor_drink(sim.available_drinks[root_map[a][1]])
            }
            if tutor_root:
                pruned = [
                    a
                    for a in root_legal
                    if a in tutor_root
                    or (root_map.get(a, ("", -1))[0] == "drink" and self.is_score_buff_drink(sim.available_drinks[root_map[a][1]]))
                ]
                return pruned, True
        eff_rem = sim.effective_turns_remaining()
        if (
            eff_rem > 1
            and eff_rem <= max(2, fin_window)
            and len(sim.draw_pile) <= 3
            and any(c.cfg.base_id == 813 for c in sim.draw_pile)
            and end_turn_action_id in root_legal
        ):
            pruned = [a for a in root_legal if a == end_turn_action_id or root_map.get(a, ("", -1))[0] == "drink"]
            if pruned:
                return pruned, True
        return None, False

    def apply_ismcts_priors(
        self,
        sim: "HeadlessBattleSimulator",
        legal_actions: List[int],
        action_map: Dict[int, Tuple[str, int]],
        priors: Any,
        cfg: Any,
    ) -> bool:
        eff_rem = sim.effective_turns_remaining()
        conc = int(sim.buffs.get("concentration", 0) or 0)
        gc = int(sim.buffs.get("goodConditionTurns", 0) or 0)
        has_playable_948_in_hand = any(
            c.cfg.base_id == 948 and sim.can_play_card(c) for c in sim.hand
        )
        modified = False
        for a in legal_actions:
            kind, idx = action_map.get(a, ("", -1))
            if kind != "card" or not (0 <= idx < len(sim.hand)):
                continue
            inst = sim.hand[idx]
            bid = inst.cfg.base_id
            # #169 (#936/#937 スーパースターの光(+)): concentration>=6 -> +5/+7 concentration & +7 fixed HP
            if bid == 936 and eff_rem >= 2 and float(priors[a]) < 0.45:
                priors[a] = 0.45
                modified = True
            # #170 (#938/#939 私のなりたい姿(+)): unlock 3rd 2x-concentration hit at conc>=10
            elif bid == 938 and conc >= 10 and float(priors[a]) < 0.42:
                priors[a] = 0.42
                modified = True
            # #173 (#948/#949 皆さんを夢中に(+)): activate before #950 so every #950 grants +3 goodConditionTurns
            elif bid == 948 and float(priors[a]) < 0.45:
                priors[a] = 0.45
                modified = True
            # #173 (#946/#947 叶えた夢は、いまも(+)): get into removed before rem<=3 for up to 3x final-3-turn 再演
            elif bid == 946 and eff_rem >= 2:
                fl_946 = 0.46 if gc >= 20 else 0.43
                if float(priors[a]) < fl_946:
                    priors[a] = fl_946
                    modified = True
            # #173 (#950 皆さんを夢中に（輝）): free +1 use + draw scaling with removed #950 count (after #948/#949)
            elif bid == 950 and not has_playable_948_in_hand and (gc >= 10 or eff_rem >= 2):
                if float(priors[a]) < 0.42:
                    priors[a] = 0.42
                    modified = True
        return modified


class LogicBattleRules(BasePlanBattleRules):
    """Logic-plan (ロジック / 好印象・やる気) independent cards, drinks, and battle rules."""

    plan_name: str = "logic"
    KIMEGAO_PLAY_MAX_TURNS_REMAINING: int = 5
    SENOBI_PLAY_MIN_TURNS_REMAINING: int = 5
    SENOBI_PLAY_MAX_TURNS_REMAINING: int = 6

    def is_kimegao_burst_card(self, cfg: Any) -> bool:
        return cfg.base_id == 777 or cfg.card_id in (777, 778)

    def is_senobi_delayed_burst_card(self, cfg: Any) -> bool:
        return cfg.base_id == 771 or cfg.card_id in (771, 772)

    def is_active_retrigger_drink(self, drink: Any) -> bool:
        return drink.drink_id == 25 or ("doublecardeffectcards" in (drink.dsl_actions or "").lower())

    def is_resource_zeroing_finisher(self, cfg: Any) -> bool:
        if cfg.base_id == 152:
            return True
        if cfg.limit_count != 1:
            return False
        dsl = cfg.dsl_actions or ""
        if "score+=" not in dsl:
            return False
        return bool(re.search(r"\b(genki|goodImpressionTurns)\s*=\s*0\b", dsl))

    def has_unexhausted_kimegao_card(self, sim: "HeadlessBattleSimulator") -> bool:
        return sim.has_unexhausted_card_family(777)

    def has_unexhausted_senobi_card(self, sim: "HeadlessBattleSimulator") -> bool:
        return sim.has_unexhausted_card_family(771)

    @staticmethod
    def next_turn_expected_draw(sim: "HeadlessBattleSimulator", *, horizon_turns: int = 1) -> int:
        """Expected cards drawn over the next `horizon_turns` turn starts (base TURN_DRAW + active draw triggers)."""
        h = max(1, int(horizon_turns))
        turn_draw = max(1, int(getattr(sim, "TURN_DRAW", 3) or 3))
        extra_draw = 0
        max_delay = h - 1
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            if tr.phase not in ("startOfTurn", "afterStartOfTurn", "turn"):
                continue
            if tr.delay is not None and tr.delay > max_delay:
                continue
            per_turn_d = 0
            for act in (tr.actions or ()):
                if isinstance(act, dict) and act.get("name") == "drawCard":
                    args = act.get("args") or []
                    per_turn_d += (
                        max(1, int(float(args[0].get("value", 1))))
                        if args and isinstance(args[0], dict) and args[0].get("type") == "number"
                        else 1
                    )
            if per_turn_d > 0:
                rem_trig = h if tr.limit is None else min(h, max(0, int(tr.limit) - int(tr.triggers_count or 0)))
                extra_draw += per_turn_d * rem_trig
        return h * turn_draw + extra_draw

    def should_hold_senobi_now(self, sim: "HeadlessBattleSimulator") -> bool:
        """Hold `#771/#772 せのびの魔法(+)` (`at:startOfTurn genki+=2 x3` + `delay:3` 4-turn burst)
        until `eff_rem <= 6` so the 4-turn burst lands on the final 2 turns (`rem = 1..2`),
        AND delay from `eff_rem == 6` to `eff_rem == 5` whenever redrawing on `eff_rem == 5` is 100%
        guaranteed (`active_cycle <= next_turn_expected_draw(1)`), EXCEPT at `eff_rem == 7` when
        `#771/#772` is in hand and `draw_pile` is too deep to reshuffle before `eff_rem == 5`."""
        eff_rem = sim.effective_turns_remaining()
        if eff_rem < self.SENOBI_PLAY_MAX_TURNS_REMAINING:
            return False
        if eff_rem == self.SENOBI_PLAY_MAX_TURNS_REMAINING:
            active_cycle = len(sim.hand) + len(sim.draw_pile) + len(sim.discard_pile)
            if active_cycle <= self.next_turn_expected_draw(sim, horizon_turns=1):
                return True
            return False
        if eff_rem == self.SENOBI_PLAY_MAX_TURNS_REMAINING + 1:
            in_hand = any(self.is_senobi_delayed_burst_card(c.cfg) for c in sim.hand)
            if in_hand:
                if len(sim.draw_pile) >= self.next_turn_expected_draw(sim, horizon_turns=2):
                    return False
        return True

    def should_force_drink25_senobi_combo_now(self, sim: "HeadlessBattleSimulator") -> bool:
        """Force `#25 -> #771/#772` immediately only when skipping risks 0% redraw on the next live turn:
        - `eff_rem == 5` (true final live turn before `#772` dies at `eff_rem <= 4`),
        - `eff_rem == 6` with `len(draw_pile) >= next_turn_expected_draw(1)` (cannot reshuffle by `eff_rem == 5`),
        - `eff_rem == 7` deep-deck rescue (`not should_hold_senobi_now`).
        When `eff_rem == 6` and a reshuffle WILL happen on `eff_rem == 5`, leave other cards open so ISMCTS
        can weigh playing `#25+#772` now (`rem=2` burst) vs delaying for `eff_rem == 5` (`rem=1` burst)."""
        eff_rem = sim.effective_turns_remaining()
        if eff_rem < self.SENOBI_PLAY_MIN_TURNS_REMAINING or self.should_hold_senobi_now(sim):
            return False
        if eff_rem == self.SENOBI_PLAY_MIN_TURNS_REMAINING:
            return True
        if eff_rem == self.SENOBI_PLAY_MAX_TURNS_REMAINING:
            return len(sim.draw_pile) >= self.next_turn_expected_draw(sim, horizon_turns=1)
        return False

    def should_hold_zeroing_for_same_turn_uses(
        self,
        sim: "HeadlessBattleSimulator",
        card_cfg: "CardConfig",
    ) -> bool:
        if not self.is_resource_zeroing_finisher(card_cfg):
            return False
        if self._has_consumed_genki_engine(sim):
            return False
        return _can_play_other_before_zeroing_safely(sim, self, card_cfg, is_logic=True)

    @staticmethod
    def _has_consumed_genki_engine(sim: "HeadlessBattleSimulator") -> bool:
        if getattr(sim.config, "p_idol_id", None) in (136, 138):
            return True
        if any(
            getattr(it, "trigger_every_n_turns_eot", 0) > 0
            or getattr(it, "grant_genki_pct_of_consumed", 0.0) > 0
            for it in (sim.config.p_items or ())
        ):
            return True
        for z in (sim.hand, sim.draw_pile, sim.discard_pile):
            if any(c.cfg.base_id in (799, 782) for c in z):
                return True
        all_inst = sim._all_instances
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is not None and owner.cfg.base_id in (799, 782):
                return True
        return False

    def should_forbid_double_on_card(
        self,
        sim: "HeadlessBattleSimulator",
        card_cfg: "CardConfig",
        *,
        has_other_double_target: bool = True,
    ) -> bool:
        if _should_forbid_zeroing_double(sim, self, card_cfg, has_other_double_target=has_other_double_target):
            return True
        if (
            (self.is_senobi_delayed_burst_card(card_cfg) or card_cfg.base_id == 940)
            and sim.effective_turns_remaining() < self.SENOBI_PLAY_MIN_TURNS_REMAINING
            and has_other_double_target
        ):
            return True
        return False

    def _can_use_active_retrigger_for_candidates(
        self,
        sim: "HeadlessBattleSimulator",
        drink: "DrinkConfig",
        candidates: List["CardInstance"],
    ) -> bool:
        if not candidates or sim.has_armed_active_retrigger():
            return False
        if any(sim.is_safe_dominating_free_card(c) and c.cfg.card_type != "active" for c in sim.hand):
            return False
        if (
            sim.card_uses_remaining <= 0
            or sim.buffs.get("noCardUseTurns", 0) > 0
            or sim.buffs.get("noActiveTurns", 0) > 0
        ):
            return False

        dsl_l = (drink.dsl_actions or "").lower()
        m_stam = re.search(r"fixedstamina-=(\d+)", dsl_l)
        stam_drop = int(m_stam.group(1)) if m_stam else (2 if drink.drink_id == 25 else 0)
        adds_double_cost = ("doublecostturns+=" in dsl_l) or (drink.drink_id == 25)
        post_stam = max(0, sim.stamina - stam_drop)

        orig_double_cost = int(sim.buffs.get("doubleCostTurns", 0) or 0)
        will_add_double = adds_double_cost and int(sim.buffs.get("nullifyDebuff", 0) or 0) <= 0
        try:
            if will_add_double:
                sim.buffs["doubleCostTurns"] = orig_double_cost + 1
            for inst in candidates:
                if inst.cfg.card_type != "active" or inst.cfg.rarity == "L":
                    continue
                if self.is_resource_zeroing_finisher(inst.cfg):
                    continue
                if not sim.can_play_card(inst):
                    continue
                cost_var, eff_amt = sim._effective_cost(inst.cfg, owner=inst)
                if cost_var == "cost":
                    if (sim.genki + post_stam) >= eff_amt:
                        return True
                elif cost_var == "stamina":
                    if post_stam >= eff_amt:
                        return True
                elif int(sim.buffs.get(cost_var, 0) or 0) >= eff_amt:
                    return True
        finally:
            if will_add_double:
                sim.buffs["doubleCostTurns"] = orig_double_cost
        return False

    def can_use_active_retrigger_drink_now(
        self,
        sim: "HeadlessBattleSimulator",
        drink: "DrinkConfig",
    ) -> bool:
        if not self.is_active_retrigger_drink(drink):
            return True
        return self._can_use_active_retrigger_for_candidates(sim, drink, list(sim.hand))

    def can_drink25_combo_kimegao_now(
        self,
        sim: "HeadlessBattleSimulator",
        drink: "DrinkConfig",
        kimegao_inst: Optional["CardInstance"] = None,
    ) -> bool:
        if (
            not self.is_active_retrigger_drink(drink)
            or sim.effective_turns_remaining() > self.KIMEGAO_PLAY_MAX_TURNS_REMAINING
            or sim.double_card_effect_cards != 0
        ):
            return False
        if kimegao_inst is not None:
            if not self.is_kimegao_burst_card(kimegao_inst.cfg):
                return False
            cands = [kimegao_inst]
        else:
            cands = [c for c in sim.hand if self.is_kimegao_burst_card(c.cfg)]
        return self._can_use_active_retrigger_for_candidates(sim, drink, cands)

    def has_ready_drink25_kimegao_combo(self, sim: "HeadlessBattleSimulator") -> bool:
        return any(self.can_drink25_combo_kimegao_now(sim, d) for d in sim.available_drinks)

    def can_drink25_combo_senobi_now(
        self,
        sim: "HeadlessBattleSimulator",
        drink: "DrinkConfig",
        senobi_inst: Optional["CardInstance"] = None,
    ) -> bool:
        """Return True when #25 can immediately combo with an affordable `#771/#772` inside its live landing window."""
        eff_rem = sim.effective_turns_remaining()
        if (
            not self.is_active_retrigger_drink(drink)
            or eff_rem < self.SENOBI_PLAY_MIN_TURNS_REMAINING
            or self.should_hold_senobi_now(sim)
            or sim.double_card_effect_cards != 0
        ):
            return False
        if senobi_inst is not None:
            if not self.is_senobi_delayed_burst_card(senobi_inst.cfg):
                return False
            cands = [senobi_inst]
        else:
            cands = [c for c in sim.hand if self.is_senobi_delayed_burst_card(c.cfg)]
        return self._can_use_active_retrigger_for_candidates(sim, drink, cands)

    def has_ready_drink25_senobi_combo(self, sim: "HeadlessBattleSimulator") -> bool:
        return any(self.can_drink25_combo_senobi_now(sim, d) for d in sim.available_drinks)

    def _in_window_active_retrigger_targets(
        self,
        sim: "HeadlessBattleSimulator",
        active_ids: set[int],
        get_cfg: Any,
    ) -> set[int]:
        """Prioritize `#777/#778` (rem<=5) and `#771/#772` (live window), and drop dead `#771/#772` at rem<=4."""
        if not active_ids:
            return active_ids
        rem = sim.effective_turns_remaining()
        if rem < self.SENOBI_PLAY_MIN_TURNS_REMAINING:
            non_dead = {a for a in active_ids if not self.is_senobi_delayed_burst_card(get_cfg(a))}
            if non_dead:
                active_ids = non_dead
        senobi_live = (rem >= self.SENOBI_PLAY_MIN_TURNS_REMAINING) and (not self.should_hold_senobi_now(sim))
        burst_hits = {
            a
            for a in active_ids
            if (rem <= self.KIMEGAO_PLAY_MAX_TURNS_REMAINING and self.is_kimegao_burst_card(get_cfg(a)))
            or (senobi_live and self.is_senobi_delayed_burst_card(get_cfg(a)))
        }
        return burst_hits or active_ids

    def should_hold_action(
        self,
        sim: "HeadlessBattleSimulator",
        *,
        card_cfg: Optional["CardConfig"] = None,
        drink_cfg: Optional["DrinkConfig"] = None,
        fin_window: int = 0,
        has_813: Optional[bool] = None,
        has_zeroing: Optional[bool] = None,
        has_kimegao: Optional[bool] = None,
        has_senobi: Optional[bool] = None,
    ) -> bool:
        eff_rem = sim.effective_turns_remaining()
        # Hold Logic zeroing finisher (#152/#153) until final turn (effective_turns_remaining == 1),
        # and on the final turn hold behind safe beneficial plays while card_uses_remaining >= 2,
        # UNLESS the active deck/idol runs a consumedGenki engine (#136 / #799/#800 / #9136 / #782)
        # where mid-battle genki=0 intentionally feeds 80% genki rebound.
        if (
            card_cfg is not None
            and self.is_resource_zeroing_finisher(card_cfg)
            and not self._has_consumed_genki_engine(sim)
            and (eff_rem > 1 or self.should_hold_zeroing_for_same_turn_uses(sim, card_cfg))
        ):
            return True
        # Hold #777/#778 びしっとキメ顔(+) until the final 5 turns (turns_remaining <= 5).
        if (
            card_cfg is not None
            and self.is_kimegao_burst_card(card_cfg)
            and eff_rem > self.KIMEGAO_PLAY_MAX_TURNS_REMAINING
        ):
            return True
        # Hold #771/#772 せのびの魔法(+) (3 turns genki + 4-turn delayed burst) until its live landing window,
        # and avoid playing it on the final turn (rem <= 1) where neither its genki ticks nor burst can fire.
        if card_cfg is not None and self.is_senobi_delayed_burst_card(card_cfg):
            if self.should_hold_senobi_now(sim):
                return True
            if eff_rem <= 1:
                return True
        # Hold #940/#941 海底のゆりかご(+) (`delay:3` 4-turn genki*1.0/1.3 burst) until rem <= 6
        # (delaying from eff_rem == 6 to 5 when redraw is 100% guaranteed, and allowing deep-deck rescue at eff_rem == 7).
        if card_cfg is not None and card_cfg.base_id == 940:
            if eff_rem > self.SENOBI_PLAY_MAX_TURNS_REMAINING:
                if eff_rem > self.SENOBI_PLAY_MAX_TURNS_REMAINING + 1 or len(sim.draw_pile) < self.next_turn_expected_draw(
                    sim, horizon_turns=2
                ):
                    return True
            elif eff_rem == self.SENOBI_PLAY_MAX_TURNS_REMAINING:
                active_cycle = len(sim.hand) + len(sim.draw_pile) + len(sim.discard_pile)
                if active_cycle <= self.next_turn_expected_draw(sim, horizon_turns=1):
                    return True
        if drink_cfg is not None:
            if self.is_active_retrigger_drink(drink_cfg):
                has_km = has_kimegao if has_kimegao is not None else self.has_unexhausted_kimegao_card(sim)
                has_sn = has_senobi if has_senobi is not None else self.has_unexhausted_senobi_card(sim)
                if has_sn:
                    if self.should_hold_senobi_now(sim):
                        return True
                    if (
                        eff_rem == self.SENOBI_PLAY_MAX_TURNS_REMAINING
                        and sim.count_active_retrigger_drinks() <= 1
                        and not any(self.is_senobi_delayed_burst_card(c.cfg) for c in sim.hand)
                    ):
                        return True
                if has_km:
                    if eff_rem > self.KIMEGAO_PLAY_MAX_TURNS_REMAINING:
                        if not self.can_drink25_combo_senobi_now(sim, drink_cfg):
                            return True
                    elif (
                        eff_rem >= 3
                        and sim.count_active_retrigger_drinks() <= 1
                        and not any(self.is_kimegao_burst_card(c.cfg) for c in sim.hand)
                        and not self.can_drink25_combo_senobi_now(sim, drink_cfg)
                    ):
                        return True
            if fin_window > 0 and self.is_score_buff_drink(drink_cfg):
                dur = self.score_buff_drink_duration(drink_cfg)
                if dur > 0 and eff_rem > dur:
                    return True
        return False

    def can_play_free_mental_before_armed_active(
        self,
        sim: "HeadlessBattleSimulator",
        mental_inst: "CardInstance",
        active_target_insts: Any,
    ) -> bool:
        """Return True if a safe free Mental card can be played now without starving all armed Active targets."""
        if mental_inst.cfg.card_type != "mental":
            return False
        if not sim.is_safe_dominating_free_card(mental_inst):
            return False
        if not active_target_insts:
            return False
        m_var, m_amt = sim._effective_cost(mental_inst.cfg, owner=mental_inst)
        post_buff_delta: Dict[str, int] = {}
        if m_var == "cost":
            spend_g = min(sim.genki, m_amt)
            post_genki = sim.genki - spend_g
            post_stamina = sim.stamina - (m_amt - spend_g)
        elif m_var == "stamina":
            post_genki = sim.genki
            post_stamina = sim.stamina - m_amt
        elif m_var == "none":
            post_genki = sim.genki
            post_stamina = sim.stamina
        else:
            post_genki = sim.genki
            post_stamina = sim.stamina
            post_buff_delta[m_var] = m_amt
        if post_stamina < 0:
            return False
        for t_inst in active_target_insts:
            t_var, t_amt = sim._effective_cost(t_inst.cfg, owner=t_inst)
            if t_var == "cost":
                if (post_genki + post_stamina) >= t_amt:
                    return True
            elif t_var == "stamina":
                if post_stamina >= t_amt:
                    return True
            elif t_var == "none":
                return True
            else:
                if (int(sim.buffs.get(t_var, 0) or 0) - post_buff_delta.get(t_var, 0)) >= t_amt:
                    return True
        return False

    def narrow_armed_or_combo_action_map(
        self,
        sim: "HeadlessBattleSimulator",
        action_map: Dict[int, Tuple[str, int]],
        *,
        fin_window: int = 0,
        end_turn_action_id: int = -1,
    ) -> Tuple[Optional[Dict[int, Tuple[str, int]]], bool]:
        if sim.has_armed_active_retrigger(same_turn_only=True):
            active_aids = {
                aid
                for aid, (kind, idx) in action_map.items()
                if kind == "card"
                and sim.hand[idx].cfg.card_type == "active"
                and sim.hand[idx].cfg.rarity != "L"
                and not self.is_resource_zeroing_finisher(sim.hand[idx].cfg)
            }
            if active_aids:
                active_aids = self._in_window_active_retrigger_targets(
                    sim,
                    active_aids,
                    lambda a: sim.hand[action_map[a][1]].cfg,
                )
                active_target_insts = [sim.hand[action_map[a][1]] for a in active_aids]
                safe_mental = {
                    aid
                    for aid, (kind, idx) in action_map.items()
                    if kind == "card"
                    and self.can_play_free_mental_before_armed_active(
                        sim, sim.hand[idx], active_target_insts
                    )
                }
                if safe_mental:
                    if sim.card_uses_remaining == 1 or any(
                        sim.has_unused_memory_extra_use(sim.hand[action_map[a][1]])
                        for a in safe_mental
                    ):
                        chosen_cards = safe_mental
                    else:
                        chosen_cards = active_aids | safe_mental
                else:
                    chosen_cards = active_aids
                return (
                    {
                        aid: v
                        for aid, v in action_map.items()
                        if aid in chosen_cards
                        or (v[0] == "drink" and not self.is_active_retrigger_drink(sim.available_drinks[v[1]]))
                    },
                    True,
                )

        if (
            (
                sim.effective_turns_remaining() <= max(self.KIMEGAO_PLAY_MAX_TURNS_REMAINING, self.SENOBI_PLAY_MAX_TURNS_REMAINING)
                or not self.should_hold_senobi_now(sim)
            )
            and sim.double_card_effect_cards == 0
            and not sim.has_armed_active_retrigger(same_turn_only=True)
        ):
            d25_combo_aids = {
                aid
                for aid, (k, idx) in action_map.items()
                if k == "drink"
                and (
                    self.can_drink25_combo_kimegao_now(sim, sim.available_drinks[idx])
                    or self.can_drink25_combo_senobi_now(sim, sim.available_drinks[idx])
                )
            }
            if d25_combo_aids:
                km_ready = any(
                    self.can_drink25_combo_kimegao_now(sim, sim.available_drinks[action_map[aid][1]])
                    for aid in d25_combo_aids
                )
                sn_ready = any(
                    self.can_drink25_combo_senobi_now(sim, sim.available_drinks[action_map[aid][1]])
                    for aid in d25_combo_aids
                )
                out_map = dict(action_map)
                naked_burst = {
                    aid
                    for aid, (k, idx) in out_map.items()
                    if k == "card"
                    and (
                        (km_ready and self.is_kimegao_burst_card(sim.hand[idx].cfg))
                        or (sn_ready and self.is_senobi_delayed_burst_card(sim.hand[idx].cfg))
                    )
                }
                if naked_burst and len(naked_burst) < len(out_map):
                    for aid in naked_burst:
                        out_map.pop(aid, None)
                force_combo = km_ready or (sn_ready and self.should_force_drink25_senobi_combo_now(sim))
                if sim.effective_turns_remaining() >= 2 and force_combo:
                    narrowed = {
                        aid: v
                        for aid, v in out_map.items()
                        if aid in d25_combo_aids
                        or (v[0] == "card" and sim.is_safe_dominating_free_card(sim.hand[v[1]], playable=True))
                        or (v[0] == "drink" and not self.is_active_retrigger_drink(sim.available_drinks[v[1]]))
                    }
                    if narrowed:
                        return narrowed, True
                return out_map, False
        return None, False

    def narrow_armed_or_combo_root_legal(
        self,
        sim: "HeadlessBattleSimulator",
        root_legal: List[int],
        root_map: Dict[int, Tuple[str, int]],
        *,
        fin_window: int = 0,
        end_turn_action_id: int = -1,
    ) -> Tuple[Optional[List[int]], bool]:
        if sim.has_armed_active_retrigger(same_turn_only=True):
            active_root = {
                a
                for a in root_legal
                if root_map.get(a, ("", -1))[0] == "card"
                and sim.hand[root_map[a][1]].cfg.card_type == "active"
                and sim.hand[root_map[a][1]].cfg.rarity != "L"
                and not self.is_resource_zeroing_finisher(sim.hand[root_map[a][1]].cfg)
            }
            if active_root:
                active_root = self._in_window_active_retrigger_targets(
                    sim,
                    active_root,
                    lambda a: sim.hand[root_map[a][1]].cfg,
                )
                active_target_insts = [sim.hand[root_map[a][1]] for a in active_root]
                safe_mental = {
                    a
                    for a in root_legal
                    if root_map.get(a, ("", -1))[0] == "card"
                    and self.can_play_free_mental_before_armed_active(
                        sim, sim.hand[root_map[a][1]], active_target_insts
                    )
                }
                if safe_mental:
                    if sim.card_uses_remaining == 1 or any(
                        sim.has_unused_memory_extra_use(sim.hand[root_map[a][1]])
                        for a in safe_mental
                    ):
                        chosen_cards = safe_mental
                    else:
                        chosen_cards = active_root | safe_mental
                else:
                    chosen_cards = active_root
                pruned = [
                    a
                    for a in root_legal
                    if a in chosen_cards
                    or (
                        root_map.get(a, ("", -1))[0] == "drink"
                        and not self.is_active_retrigger_drink(sim.available_drinks[root_map[a][1]])
                    )
                ]
                if pruned:
                    return pruned, True

        if (
            (
                sim.effective_turns_remaining() <= max(self.KIMEGAO_PLAY_MAX_TURNS_REMAINING, self.SENOBI_PLAY_MAX_TURNS_REMAINING)
                or not self.should_hold_senobi_now(sim)
            )
            and sim.double_card_effect_cards == 0
            and not sim.has_armed_active_retrigger(same_turn_only=True)
        ):
            d25_combo_root = {
                a
                for a in root_legal
                if root_map.get(a, ("", -1))[0] == "drink"
                and (
                    self.can_drink25_combo_kimegao_now(sim, sim.available_drinks[root_map[a][1]])
                    or self.can_drink25_combo_senobi_now(sim, sim.available_drinks[root_map[a][1]])
                )
            }
            if d25_combo_root:
                km_ready = any(
                    self.can_drink25_combo_kimegao_now(sim, sim.available_drinks[root_map[a][1]])
                    for a in d25_combo_root
                )
                sn_ready = any(
                    self.can_drink25_combo_senobi_now(sim, sim.available_drinks[root_map[a][1]])
                    for a in d25_combo_root
                )
                updated = list(root_legal)
                naked_burst = {
                    a
                    for a in updated
                    if root_map.get(a, ("", -1))[0] == "card"
                    and (
                        (km_ready and self.is_kimegao_burst_card(sim.hand[root_map[a][1]].cfg))
                        or (sn_ready and self.is_senobi_delayed_burst_card(sim.hand[root_map[a][1]].cfg))
                    )
                }
                if naked_burst and len(naked_burst) < len(updated):
                    updated = [a for a in updated if a not in naked_burst]
                force_combo = km_ready or (sn_ready and self.should_force_drink25_senobi_combo_now(sim))
                if sim.effective_turns_remaining() >= 2 and force_combo:
                    combo_pool = [
                        a
                        for a in updated
                        if a in d25_combo_root
                        or (
                            root_map.get(a, ("", -1))[0] == "card"
                            and sim.is_safe_dominating_free_card(sim.hand[root_map[a][1]])
                        )
                        or (
                            root_map.get(a, ("", -1))[0] == "drink"
                            and not self.is_active_retrigger_drink(sim.available_drinks[root_map[a][1]])
                        )
                    ]
                    if combo_pool:
                        return combo_pool, True
                if len(updated) != len(root_legal):
                    return updated, False
        return None, False

    def apply_ismcts_priors(
        self,
        sim: "HeadlessBattleSimulator",
        legal_actions: List[int],
        action_map: Dict[int, Tuple[str, int]],
        priors: Any,
        cfg: Any,
    ) -> bool:
        eff_rem = sim.effective_turns_remaining()
        armed_same_turn = sim.has_armed_active_retrigger(same_turn_only=True)
        armed_kimegao_window = armed_same_turn and eff_rem <= self.KIMEGAO_PLAY_MAX_TURNS_REMAINING
        armed_senobi_window = (
            armed_same_turn
            and eff_rem >= self.SENOBI_PLAY_MIN_TURNS_REMAINING
            and not self.should_hold_senobi_now(sim)
        )
        senobi_live_window = (
            eff_rem >= self.SENOBI_PLAY_MIN_TURNS_REMAINING
            and not self.should_hold_senobi_now(sim)
        )
        senobi_dead_window = eff_rem < self.SENOBI_PLAY_MIN_TURNS_REMAINING
        has_non_senobi_card = any(
            action_map.get(a, ("", -1))[0] == "card"
            and 0 <= action_map[a][1] < len(sim.hand)
            and not self.is_trouble_card(sim.hand[action_map[a][1]].cfg)
            and not self.is_senobi_delayed_burst_card(sim.hand[action_map[a][1]].cfg)
            for a in legal_actions
        )
        km_floor = float(getattr(cfg, "kimegao_combo_prior_floor", 0.45))
        # On the penultimate turn (eff_rem == 2) with an unexhausted zeroing finisher (#152/#153)
        # and more than TURN_DRAW (3) active cards left in rotation, ensure next-turn draw cards
        # (e.g. #399 きらきら紙吹雪+ `at:turn { drawCard(2) }`, #251) receive adequate ISMCTS visits
        # so rollouts accurately weigh guaranteed final-turn finisher draws (capped at MAX_HAND_SIZE=5).
        active_cycle_cards = len(sim.hand) + len(sim.draw_pile) + len(sim.discard_pile)
        want_penultimate_draw_probe = (
            eff_rem == 2
            and sim.has_unexhausted_zeroing_finisher()
            and active_cycle_cards > int(getattr(sim, "TURN_DRAW", 3) or 3)
        )
        modified = False
        for a in legal_actions:
            kind, idx = action_map.get(a, ("", -1))
            if kind == "card" and 0 <= idx < len(sim.hand):
                inst = sim.hand[idx]
                is_senobi = self.is_senobi_delayed_burst_card(inst.cfg)
                is_burst_armed = (armed_kimegao_window and self.is_kimegao_burst_card(inst.cfg)) or (
                    armed_senobi_window and is_senobi
                )
                if is_burst_armed and float(priors[a]) < km_floor:
                    priors[a] = max(float(priors[a]), km_floor)
                    modified = True
                elif is_senobi and senobi_live_window:
                    # Ensure live #771/#772 (3 turns genki + 4-turn delayed burst) gets strong search visits,
                    # especially at rem==5 (the final turn that lands its 280% burst on rem==1!).
                    sn_floor = 0.44 if eff_rem == self.SENOBI_PLAY_MIN_TURNS_REMAINING else 0.34
                    if float(priors[a]) < sn_floor:
                        priors[a] = sn_floor
                        modified = True
                elif is_senobi and senobi_dead_window and has_non_senobi_card:
                    # At rem<=4, #771/#772's 4-turn 180%/280% burst CANNOT fire; suppress stale rem=5..6 PPO prior
                    # so ISMCTS accurately evaluates live scorers like #516/#517 デイドリーミング(+) & #273!
                    if float(priors[a]) > 0.05:
                        priors[a] = 0.05
                        modified = True
                if (
                    inst.cfg.base_id == 516
                    and eff_rem >= 2
                    and sim.genki >= 200
                    and float(priors[a]) < 0.32
                ):
                    # #516/#517 デイドリーミング(+) fires live startOfTurn genki-score ticks on every remaining turn
                    priors[a] = 0.32
                    modified = True
                # #171 (#940/#941 海底のゆりかご(+)): delay:3 (4-turns-later) genki*1.3 nuke lands on final 2 turns at rem=5..6
                if inst.cfg.base_id == 940 and eff_rem in (5, 6):
                    fl_940 = 0.42 if eff_rem == 5 else 0.36
                    if float(priors[a]) < fl_940:
                        priors[a] = fl_940
                        modified = True
                # #174 (#952/#953 夢みたいな現実(+)): get into removed early for every-2T motivation>=12 再演
                if inst.cfg.base_id == 952 and eff_rem >= 2 and float(priors[a]) < 0.45:
                    priors[a] = 0.45
                    modified = True
                # #174 (#954/#955 伝われ～～～っ！(+)): +1/+2 turns & draw/uses engine (doubled by #536/#537)
                if inst.cfg.base_id == 954 and float(priors[a]) < 0.45:
                    priors[a] = 0.45
                    modified = True
                # #175 (#957 ぜんぶを掴み取って+): get into removed early for up to 5x direct-GI 再演
                if inst.cfg.base_id == 956 and eff_rem >= 2 and float(priors[a]) < 0.45:
                    priors[a] = 0.45
                    modified = True
                # #175 (#959 走り続ける姿+): limit=1 free +1 use permanent 240% GI chase trigger (activate ASAP once GI>=10!)
                if inst.cfg.base_id == 958 and float(priors[a]) < 0.46:
                    priors[a] = 0.46
                    modified = True
                if want_penultimate_draw_probe:
                    has_next_turn_draw = any(
                        blk.get("phase") in ("turn", "startOfTurn", "afterStartOfTurn")
                        and int(blk.get("delay") or 0) <= 0
                        and any(
                            isinstance(act_n, dict) and act_n.get("name") == "drawCard"
                            for act_n in (blk.get("actions") or ())
                        )
                        for blk in ((inst.cfg.parsed_effects or {}).get("actions") or ())
                        if isinstance(blk, dict)
                    )
                    if has_next_turn_draw and float(priors[a]) < 0.38:
                        priors[a] = 0.38
                        modified = True
            elif kind == "drink" and 0 <= idx < len(sim.available_drinks):
                dr_i = sim.available_drinks[idx]
                if (
                    self.can_drink25_combo_kimegao_now(sim, dr_i)
                    or self.can_drink25_combo_senobi_now(sim, dr_i)
                ) and float(priors[a]) < km_floor:
                    priors[a] = max(float(priors[a]), km_floor)
                    modified = True
        return modified


class AnomalyBattleRules(BasePlanBattleRules):
    """Anomaly-plan (アノマリー / 全力型 + 温存・全力優先、強気基礎対応) independent battle rules."""

    plan_name: str = "anomaly"

    FULL_POWER_AND_MISUZU_PIDS: frozenset[int] = frozenset({
        60, 65, 71, 74, 77, 82, 84, 86, 105, 109, 120, 123, 144, 147, 156, 157, 162, 172,  # 18 fullPower
        91, 93,  # 2 preservation/fullPower Misuzu (#92 is strength-axis)
    })
    TOP_FP_FINISHER_BASE_IDS: frozenset[int] = frozenset({
        787, 838, 466, 406, 550, 779, 604, 797, 911, 438, 388, 905,
        428, 434, 414, 480, 510, 522, 638, 877, 881, 917, 942,
    })
    FP_SETUP_CHARGE_BASE_IDS: frozenset[int] = frozenset({
        728, 727, 753, 526, 444, 718, 550, 779, 434, 414, 552, 935, 594, 737, 879, 841,
        448, 486, 492, 510, 522, 582, 638, 735, 829, 839, 847, 915, 944,
    })
    HOLD_ENABLER_BASE_IDS: frozenset[int] = frozenset({486, 753, 444, 528, 424, 550, 779})

    @staticmethod
    def _has_p_item(sim: "HeadlessBattleSimulator", item_ids: Tuple[int, ...]) -> bool:
        return any(
            int(getattr(it, "item_id", 0) or 0) in item_ids
            for it in (getattr(sim.config, "p_items", None) or ())
        )

    @staticmethod
    def _p_item_triggers(sim: "HeadlessBattleSimulator", item_ids: Tuple[int, ...]) -> int:
        counts = getattr(sim, "p_item_trigger_counts", None) or {}
        return sum(int(counts.get(iid, 0) or 0) for iid in item_ids)

    @staticmethod
    def _has_immediate_score_card(cfg: Any) -> bool:
        top_dsl = _strip_at_blocks(str(getattr(cfg, "dsl_actions", "") or "")).lower()
        return "score+=" in top_dsl

    @staticmethod
    def _eligible_hand_scorers(sim: "HeadlessBattleSimulator", exclude_base_id: int = 440) -> List[Any]:
        """Return cards currently in `sim.hand` (excluding the caster family) that have direct `score += ...`."""
        return [
            c
            for c in sim.hand
            if c.cfg.base_id != exclude_base_id and bool(getattr(c.cfg, "_has_score_action", False))
        ]

    @classmethod
    def _is_core_repeatable_or_finisher_scorer(cls, cfg: Any) -> bool:
        if not bool(getattr(cfg, "_has_score_action", False)):
            return False
        if cfg.base_id in cls.TOP_FP_FINISHER_BASE_IDS and cfg.base_id not in (438, 510, 522, 638, 911, 917):
            return True
        return cfg.limit_count is None and str(getattr(cfg, "rarity", "") or "").upper() != "N"

    @classmethod
    def _is_full_power_or_preservation_archetype(cls, sim: "HeadlessBattleSimulator") -> bool:
        pid = int(getattr(sim.config, "p_idol_id", 0) or 0)
        if pid == 92:
            return False
        if pid in cls.FULL_POWER_AND_MISUZU_PIDS:
            return True
        try:
            from demo.core.idol_guides import get_p_idol_guide

            guide = get_p_idol_guide(pid)
            if guide is not None and guide.plan == "anomaly":
                return guide.recommended_effect in ("fullPower", "preservation")
        except Exception:
            pass
        fp_cards = sum(
            1 for c in getattr(sim, "_all_instances", {}).values() if "fullPowerCharge" in c.cfg._effect_names
        )
        return fp_cards >= 3

    @classmethod
    def is_early_auto_play_drink(cls, drink: Any) -> bool:
        if super().is_early_auto_play_drink(drink):
            return True
        if isinstance(drink, int):
            return int(drink) == 27
        did = int(getattr(drink, "drink_id", 0) or 0)
        if did == 27:
            return True
        dsl_l = str(getattr(drink, "dsl_actions", "") or "").lower().strip()
        return bool(re.fullmatch(r"at:endofturn\s*\{\s*fullpowercharge\s*\+=\s*\d+\s*;?\s*\}", dsl_l))

    @classmethod
    def should_auto_play_early_drink_now(
        cls,
        sim: "HeadlessBattleSimulator",
        drink: Any,
        *,
        rem_turns: Optional[int] = None,
    ) -> bool:
        did = int(drink) if isinstance(drink, int) else int(getattr(drink, "drink_id", 0) or 0)
        dsl_l = "" if isinstance(drink, int) else str(getattr(drink, "dsl_actions", "") or "").lower().strip()
        if did == 27 or bool(re.fullmatch(r"at:endofturn\s*\{\s*fullpowercharge\s*\+=\s*\d+\s*;?\s*\}", dsl_l)):
            eff_rem = int(rem_turns if rem_turns is not None else sim.effective_turns_remaining())
            return eff_rem >= 2 and cls._is_full_power_or_preservation_archetype(sim)
        return super().should_auto_play_early_drink_now(sim, drink, rem_turns=rem_turns)

    def is_resource_zeroing_finisher(self, cfg: Any) -> bool:
        """#787 グランドフィナーレ (`fixedStamina -= maxStamina`) burns 100% HP down to 0."""
        return cfg.base_id == 787 or "fixedStamina-=maxStamina" in (cfg.dsl_actions or "")

    def should_hold_action(
        self,
        sim: "HeadlessBattleSimulator",
        *,
        card_cfg: Optional["CardConfig"] = None,
        drink_cfg: Optional["DrinkConfig"] = None,
        fin_window: int = 0,
        has_813: Optional[bool] = None,
        has_zeroing: Optional[bool] = None,
        has_kimegao: Optional[bool] = None,
        has_senobi: Optional[bool] = None,
    ) -> bool:
        eff_rem = sim.effective_turns_remaining()
        is_fp_arch = self._is_full_power_or_preservation_archetype(sim)

        if card_cfg is not None:
            # 1) #787 グランドフィナーレ: never self-kill before final turn; on final turn play last among stamina-costing plays
            if self.is_resource_zeroing_finisher(card_cfg):
                if eff_rem > 1:
                    return True
                other_playable_non_787 = [
                    c for c in sim.hand
                    if c.cfg.base_id != 787 and sim.can_play_card(c)
                ]
                if other_playable_non_787:
                    if sim.card_uses_remaining >= 2:
                        return True
                    for oc in other_playable_non_787:
                        cvar, camt = sim._effective_cost(oc.cfg, owner=oc)
                        if (cvar in ("cost", "stamina") and camt > 0) or sim.is_free_action_card(oc):
                            return True
                return False

            # 2) #424/#425 切磋琢磨(+) (lockStanceTurns+=1): avoid locking ourselves out of entering Full Power next turn!
            if (
                is_fp_arch
                and card_cfg.base_id == 424
                and sim.stance != "fullPower"
                and eff_rem >= 2
                and int(sim.buffs.get("lockStanceTurns", 0) or 0) == 0
            ):
                base_gain = 3 if card_cfg.upgraded else 2
                proj_gain = int(round(float(base_gain) * (1.0 + max(0.0, sim.total_fp_charge_buff())) + 1e-6))
                proj_fp = int(sim.buffs.get("fullPowerCharge", 0) or 0) + proj_gain
                if proj_fp >= 10:
                    sched = sim.turn_schedule
                    max_mult = max((s.multiplier for s in sched), default=1.0) if sched else 1.0
                    next_idx = sim.turn  # 0-based index for next turn (turn+1)
                    next_is_top = (
                        bool(sched)
                        and 0 <= next_idx < len(sched)
                        and sched[next_idx].multiplier >= max_mult - 1e-6
                    )
                    if next_is_top or eff_rem == 2:
                        return True

            # 3) #84 (#522/#523 放課後おしゃべり(+)): delayed next-turn 300% hit is wasted on final turn
            if card_cfg.base_id == 522 and eff_rem == 1 and sim.card_uses_remaining <= 1:
                for oc in sim.hand:
                    if (
                        oc.cfg.base_id != 522
                        and self._has_immediate_score_card(oc.cfg)
                        and sim.can_play_card(oc)
                    ):
                        return True

            # 4) #74 (#212/#213 叶える覚悟(+)): hold #380/#381 until >=1 card is in held_pile
            pid = int(getattr(sim.config, "p_idol_id", 0) or 0)
            has_74_untriggered = (
                (pid == 74 or self._has_p_item(sim, (212, 213)))
                and self._p_item_triggers(sim, (212, 213)) < 1
            )
            if card_cfg.base_id == 380 and has_74_untriggered and len(sim.held_pile) == 0:
                has_playable_hold_enabler = any(
                    hc.cfg.base_id in self.HOLD_ENABLER_BASE_IDS and sim.can_play_card(hc)
                    for hc in sim.hand
                ) or any(
                    int(getattr(dr, "drink_id", 0) or 0) == 17
                    for dr in sim.available_drinks
                )
                if eff_rem >= 3 or has_playable_hold_enabler:
                    return True

            # 5) #71 (#480/#481 アイドルにしてくれた(+)): limit=1 card grows +1 scoreTimes per 全力 entry (up to 4x)
            if card_cfg.base_id == 480 and eff_rem > 3 and int(getattr(sim, "full_power_times", 0) or 0) < 2:
                return True

            # 5b) #172 (#943 未来に向かうために+): limit=1 with no usability gate — never burn during slump or outside 全力!
            if (
                card_cfg.base_id == 942
                and eff_rem >= 2
                and (sim.stance != "fullPower" or int(sim.buffs.get("poorConditionTurns", 0) or 0) > 0)
            ):
                return True

            # 6) #440/#441 アイドルになります(+): `target:hand { g.scoreTimes+=1 }` strictly affects cards currently in hand!
            if card_cfg.base_id == 440:
                hand_scorers = self._eligible_hand_scorers(sim, exclude_base_id=440)
                # 6a) Anti-whiff: never empty-fire #440 on 0 scoring cards in hand (burns 3 FP charge + limit=1 for 0 effect);
                #     on #441 (also grants genki+4 & 温存), hold on 0 scoring cards unless final-turn Misuzu preservation scores.
                if len(hand_scorers) == 0:
                    if not card_cfg.upgraded:
                        return True
                    misuzu_final_pres = (
                        eff_rem <= 1
                        and pid in (91, 93)
                        and sim._stance_family(sim.stance) != "preservation"
                    )
                    if not misuzu_final_pres:
                        return True
                # 6b) Draw-first ordering: when hand < 5 and another playable free draw card exists in hand,
                #     draw first so newly drawn scoring cards also receive `target:hand { g.scoreTimes+=1 }`.
                if len(sim.hand) < sim.MAX_HAND_SIZE:
                    for oc in sim.hand:
                        if oc.cfg.base_id == 440 or not sim.can_play_card(oc) or not sim.is_free_action_card(oc):
                            continue
                        if oc.cfg._has_exchange_hand:
                            continue
                        oc_dsl_l = (oc.cfg.dsl_actions or "").lower()
                        has_mem_draw = (
                            sim.has_unused_memory_extra_use(oc)
                            and int(getattr(oc.cfg, "memory_draw_on_play", 0) or 0) > 0
                        )
                        if "drawcard" in oc_dsl_l or has_mem_draw:
                            return True
                # 6c) Early-turn ceiling guard: avoid spending limit=1 #440/#441 on a single minor 1-use scorer
                #     when unbuffed core/repeatable finishers remain in deck/discard/held.
                if eff_rem >= 3 and len(hand_scorers) < 2:
                    has_core_in_hand = any(self._is_core_repeatable_or_finisher_scorer(c.cfg) for c in hand_scorers)
                    if not has_core_in_hand:
                        has_unbuffed_core_elsewhere = any(
                            self._is_core_repeatable_or_finisher_scorer(c.cfg)
                            and float(c.growth.get("g.scoreTimes", 0.0) or 0.0) < 1.0
                            for z in (sim.draw_pile, sim.discard_pile, sim.held_pile)
                            for c in z
                        )
                        if has_unbuffed_core_elsewhere:
                            return True

            # 7) #753/#754 本領発揮(+): if held_pile has an open slot (<2) and deck/discard lacks a 2nd scorer
            #    while hand has a playable free `holdThisCard` scorer (e.g. #550/#551 outside 全力), stash it first!
            if card_cfg.base_id == 753 and len(sim.held_pile) < 2:
                held_or_pool_scorers = [
                    c
                    for z in (sim.held_pile, sim.draw_pile, sim.discard_pile)
                    for c in z
                    if c.cfg._has_score_action and str(getattr(c.cfg, "rarity", "") or "").upper() != "N"
                ]
                if len(held_or_pool_scorers) < 2:
                    for oc in sim.hand:
                        if (
                            oc.cfg.base_id != 753
                            and oc.cfg._has_score_action
                            and "holdthiscard" in (oc.cfg.dsl_actions or "").lower()
                            and sim.can_play_card(oc)
                            and sim.is_free_action_card(oc)
                        ):
                            return True

        if drink_cfg is not None:
            # 3) #28 初星湯 (turnsRemaining+=1; doubleCostTurns+=1): avoid doubling early-turn hand costs unnecessarily
            if drink_cfg.drink_id == 28 and eff_rem > 3:
                if sim.stance not in ("preservation", "preservation2", "leisure"):
                    for hc in sim.hand:
                        if sim.can_play_card(hc):
                            cvar, camt = sim._effective_cost(hc.cfg, owner=hc)
                            if cvar in ("cost", "stamina") and camt > 0:
                                return True
            # 4) Score-buff drink #12 (3T): hold in Full Power archetype when eff_rem > 3 and not in Full Power
            if is_fp_arch and drink_cfg.drink_id == 12 and eff_rem > 3 and sim.stance != "fullPower":
                return True

        return False

    def apply_ismcts_priors(
        self,
        sim: "HeadlessBattleSimulator",
        legal_actions: List[int],
        action_map: Dict[int, Tuple[str, int]],
        priors: Any,
        cfg: Any,
        *,
        is_root: bool = False,
        root_action_bonus: Optional[Dict[int, float]] = None,
    ) -> bool:
        modified = False
        eff_rem = sim.effective_turns_remaining()
        is_fp_arch = self._is_full_power_or_preservation_archetype(sim)
        fp_chg = int(sim.buffs.get("fullPowerCharge", 0) or 0)
        pid = int(getattr(sim.config, "p_idol_id", 0) or 0)
        is_misuzu_pres = pid in (91, 93)
        has_71_untriggered = (
            (pid == 71 or self._has_p_item(sim, (206, 207)))
            and self._p_item_triggers(sim, (206, 207)) < 1
        )
        has_74_untriggered = (
            (pid == 74 or self._has_p_item(sim, (212, 213)))
            and self._p_item_triggers(sim, (212, 213)) < 1
        )
        is_82 = pid == 82 or self._has_p_item(sim, (234, 235))
        is_105 = pid == 105 or self._has_p_item(sim, (315, 316))
        has_played_582 = any(c.cfg.base_id == 582 for c in sim.exhaust_pile)

        for a in legal_actions:
            kind, idx = action_map.get(a, ("", -1))
            if kind == "card" and 0 <= idx < len(sim.hand):
                inst = sim.hand[idx]
                bid = inst.cfg.base_id
                dsl_l = (inst.cfg.dsl_actions or "").lower()
                top_dsl_l = _strip_at_blocks(inst.cfg.dsl_actions or "").lower()
                if sim.stance == "fullPower":
                    if bid == 787 and eff_rem == 1:
                        if float(priors[a]) < 0.45:
                            priors[a] = 0.45
                            modified = True
                    elif bid == 604:
                        # #109 (#329/#330 たこやきテクノドッグ(+)): play #604/#605 in 全力 so it sits in 除外 at release
                        if float(priors[a]) < 0.45:
                            priors[a] = 0.45
                            modified = True
                    elif bid == 942:
                        # #172 (#943 未来に向かうために+): play on first 全力 so it enters 除外 for 2x free 全力 再演
                        if float(priors[a]) < 0.45:
                            priors[a] = 0.45
                            modified = True
                    elif bid in self.TOP_FP_FINISHER_BASE_IDS and bid != 787:
                        if float(priors[a]) < 0.38:
                            priors[a] = 0.38
                            modified = True
                    if is_misuzu_pres and "preservation" in inst.cfg._effect_names:
                        if float(priors[a]) < 0.36:
                            priors[a] = 0.36
                            modified = True
                    if is_105 and int(getattr(sim, "turn_cards_used", 0) or 0) < 3 and (
                        sim.is_free_action_card(inst) or "cardusesremaining+=" in top_dsl_l
                    ):
                        if float(priors[a]) < 0.41:
                            priors[a] = 0.41
                            modified = True
                elif is_fp_arch:
                    if bid in self.FP_SETUP_CHARGE_BASE_IDS:
                        floor_v = 0.45 if bid == 944 else (0.40 if bid in (728, 727, 753, 718, 444) else 0.34)
                        if float(priors[a]) < floor_v:
                            priors[a] = floor_v
                            modified = True
                    if fp_chg >= 10 and len(sim.held_pile) < 2 and (
                        "holdselected" in dsl_l or "holdthiscard" in dsl_l
                    ):
                        if float(priors[a]) < 0.38:
                            priors[a] = 0.38
                            modified = True

                # #440/#441 アイドルになります(+): boost only when hand actually holds worthy scoring target(s)
                if bid == 440 and not self.should_hold_action(sim, card_cfg=inst.cfg):
                    hand_scorers_440 = self._eligible_hand_scorers(sim, exclude_base_id=440)
                    if (
                        any(self._is_core_repeatable_or_finisher_scorer(c.cfg) for c in hand_scorers_440)
                        or len(hand_scorers_440) >= 2
                    ):
                        if float(priors[a]) < 0.44:
                            priors[a] = 0.44
                            modified = True

                # Per-idol fullPower tactical boosts
                # #84 (#522/#523 放課後おしゃべり(+)): play on turn before 全力 so next-turn 300% hit lands inside 全力
                if (
                    bid == 522
                    and sim.stance != "fullPower"
                    and eff_rem >= 2
                    and int(sim.buffs.get("lockStanceTurns", 0) or 0) == 0
                ):
                    base_gain_522 = 5 if inst.cfg.upgraded else 2
                    proj_gain_522 = int(
                        math.ceil(float(base_gain_522) * (1.0 + max(0.0, sim.total_fp_charge_buff())) - 1e-9)
                    )
                    if fp_chg >= 10 or (fp_chg + proj_gain_522) >= 10:
                        if float(priors[a]) < 0.44:
                            priors[a] = 0.44
                            modified = True

                # #74 (#212/#213 叶える覚悟(+)): boost #380/#381 once >=1 card is held
                if bid == 380 and has_74_untriggered and len(sim.held_pile) >= 1:
                    if float(priors[a]) < 0.44:
                        priors[a] = 0.44
                        modified = True

                # #71 (#206/#207 きみが見つけた私(+)): boost #394/#395 to unlock +60%(2T) & +10/+15 FP charge
                if bid == 394 and has_71_untriggered and eff_rem >= 2:
                    if float(priors[a]) < 0.45:
                        priors[a] = 0.45
                        modified = True

                # #82 (#234/#235 まあるい春色(+)): ensure >=1 強気 entry before first 全力
                if is_82 and int(getattr(sim, "strength_times", 0) or 0) == 0 and sim.stance != "fullPower":
                    if bid == 510 or "strength" in inst.cfg._effect_names or "setstance(strength" in dsl_l:
                        if float(priors[a]) < 0.45:
                            priors[a] = 0.45
                            modified = True

                # #105 (#582/#583 待ち望んだ瞬間(+)): prioritize activating early when unplayed
                if bid == 582 and not has_played_582:
                    if float(priors[a]) < 0.45:
                        priors[a] = 0.45
                        modified = True

                # #147 (#847/#848 星を散らせ(+) & #935 恩に報いる一番星): build toward 20-charge overcharge
                if bid in (847, 935):
                    if float(priors[a]) < 0.45:
                        priors[a] = 0.45
                        modified = True

                # #162 (#915/#916 なにかを続ける尊さ(+) & #917/#918 わずかずつの歩み(+))
                if bid == 915:
                    if float(priors[a]) < 0.45:
                        priors[a] = 0.45
                        modified = True
                if bid == 917 and (
                    len(sim.held_pile) >= 1
                    or (sim.stance == "fullPower" and sim.card_uses_remaining <= 1)
                ):
                    if float(priors[a]) < 0.44:
                        priors[a] = 0.44
                        modified = True
            elif kind == "drink" and 0 <= idx < len(sim.available_drinks):
                dr = sim.available_drinks[idx]
                if (
                    is_fp_arch
                    and sim.stance != "fullPower"
                    and fp_chg >= 10
                    and len(sim.held_pile) < 2
                    and dr.drink_id == 17
                ):
                    if float(priors[a]) < 0.38:
                        priors[a] = 0.38
                        modified = True
        return modified


COMMON_RULES = BasePlanBattleRules()
SENSE_RULES = SenseBattleRules()
LOGIC_RULES = LogicBattleRules()
ANOMALY_RULES = AnomalyBattleRules()

_PLAN_RULES_MAP: Dict[str, BasePlanBattleRules] = {
    "sense": SENSE_RULES,
    "logic": LOGIC_RULES,
    "anomaly": ANOMALY_RULES,
}


def get_plan_rules(plan: Optional[str]) -> BasePlanBattleRules:
    """Return the independent rule implementation for the active produce plan."""
    return _PLAN_RULES_MAP.get(str(plan or "").strip().lower(), COMMON_RULES)
