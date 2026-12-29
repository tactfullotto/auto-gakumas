"""
Cross-turn game state tracker for Gakumas battle stage.
"""

from collections import Counter
import json
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from demo.core.rules import (
    _split_brace_block,
    _split_top_level_dsl_clauses,
    ceil_int,
    has_immediate_card_uses_gain,
    strip_phased_dsl_blocks,
)
from demo.schemas import ScreenObservation


_TURN_DECREMENT_BUFFS: Tuple[str, ...] = (
    "halfCostTurns",
    "doubleCostTurns",
    "doubleBuffCostTurns",
    "nullifyGenkiTurns",
    "uneaseTurns",
    "goodConditionTurns",
    "perfectConditionTurns",
    "goodImpressionTurns",
    "prideTurns",
    "lockStanceTurns",
)

_KNOWN_ANOMALY_STANCES: Tuple[str, ...] = (
    "none",
    "preservation",
    "preservation2",
    "leisure",
    "strength",
    "strength2",
    "fullPower",
)


class GameStateTracker:
    """
    Maintains cross-turn and cross-week state during a stage battle or produce run:
    - Persists produce_deck across produce weeks (adds/upgrades/removals + auto hand sync)
    - Tracks multi-copy single-use card exhaustion (limit_count=1) & battle-generated cards
    - Tracks turns, card uses, survival stats, and remaining draw pool
    """

    def __init__(self, plan: str = "sense", p_idol_id: Optional[int] = None, scenario_id: str = "hajime_regular"):
        self.plan: str = plan.lower()
        self.p_idol_id: Optional[int] = p_idol_id
        self.scenario_id: str = (scenario_id or "hajime_regular").lower()
        self.produce_deck: List[int] = []
        self.equipped_p_items: List[Dict[str, Any]] = []
        self.card_memory_hooks: Dict[int, Dict[str, Any]] = {}
        self.card_customizations: Dict[int, Dict[str, Any]] = {}
        self.memory_slots: List[Dict[str, Any]] = []
        self.memory_passives: List[Dict[str, Any]] = []
        self.recommended_effect: Optional[str] = None
        self.initial_loadout_captured: bool = False
        self.produce_library_log: List[str] = []

        self.used_limit_cards: Set[int] = set()
        self.battle_played_counts: Dict[int, int] = {}
        self.battle_exhausted_counts: Dict[int, int] = {}
        self.battle_generated_cards: List[int] = []
        self.battle_pending_random_hand_cards: int = 0
        self.pending_top_deck: List[int] = []
        self.signature_genki_trigger_active: bool = False
        self.signature_genki_counter: int = 0
        self.good_impression_effect_buff: float = 0.0
        self.good_impression_gain_buff: float = 0.0
        self.good_impression_gain_buff_turns: int = 0
        self.motivation_gain_buff: float = 0.0
        self.motivation_gain_buff_turns: int = 0
        self.score_debuff: float = 0.0
        self.score_debuff_turns: int = 0
        self.signature_gi_recast_counter: int = 0
        self.signature_gi_recasts_remaining: int = 2
        self.signature_gi_recast_used_turn: bool = False
        self.in_battle: bool = False

        self.turn: int = 1
        self.turns_remaining: int = 10
        self.card_uses_remaining: int = 1
        self.stamina: int = 30
        self.max_stamina: int = 30
        self.genki: int = 0
        self._last_card_zeroed_genki: bool = False
        self.score: int = 0
        self.p_points: int = 0
        self.idol_stats: Dict[str, int] = {}
        self.configured_idol_stats: Dict[str, int] = {}
        self.preferred_stat_order: Optional[Tuple[str, str, str]] = None
        self.buffs: Dict[str, int] = {}
        self.stance: str = "none"
        self.full_power_times: int = 0
        self.preservation_times: int = 0
        self.strength_times: int = 0
        self.cumulative_full_power_charge: int = 0
        self.cards_played_history: List[Dict[str, Any]] = []
        self.drinks_used_history: List[int] = []
        self.shield_history: List[str] = []

        # Per-battle four-zone deck state (Hand / Draw Pile / Discard Pile / Exhausted)
        self.battle_hand: List[int] = []
        self.battle_draw_pile: List[int] = []
        self.battle_discard_pile: List[int] = []
        self.battle_exhaust_pile: List[int] = []
        self.battle_reshuffle_count: int = 0
        self.battle_zone_events: List[str] = []
        self._battle_tracked_turn: Optional[int] = None
        self._battle_tracked_turns_remaining: Optional[int] = None
        self._battle_observed_unupgraded_ids: Set[int] = set()

        # Single-produce persistent LLM session sync registry
        self.session_bootstrapped: bool = False
        self.llm_synced_card_ids: Set[int] = set()
        self.llm_synced_drink_ids: Set[int] = set()
        self.llm_synced_p_items: Set[str] = set()
        self.llm_last_deck_snapshot: List[int] = []
        self.llm_last_week: Optional[int] = None
        self.llm_last_scene: Optional[str] = None
        self.llm_last_in_battle: bool = False
        self.llm_pending_events: List[str] = []

    def init_produce_deck(
        self,
        db: Optional[Any] = None,
        plan: Optional[str] = None,
        p_idol_id: Optional[int] = None,
        scenario_id: str = "hajime_regular",
    ) -> List[int]:
        """Initialize produce_deck from starter templates (or empty base in H.I.F 本戦 memory mode) & signature cards."""
        from demo.core.scenarios import (
            IDOL_EXTRA_SIGNATURE_CARDS,
            IDOL_SIGNATURE_START_CARD,
            STARTER_DECK_BY_PLAN,
        )

        active_plan = (plan or self.plan or "logic").lower()
        self.plan = active_plan
        self.scenario_id = (scenario_id or self.scenario_id or "hajime_regular").lower()
        if p_idol_id is not None:
            self.p_idol_id = p_idol_id

        is_hif = (scenario_id or "").lower() in ("hif_honsen", "hif")
        deck = [] if is_hif else list(STARTER_DECK_BY_PLAN.get(active_plan, STARTER_DECK_BY_PLAN["sense"]))

        sig_ids: List[int] = []
        if self.p_idol_id is not None:
            if self.p_idol_id in IDOL_EXTRA_SIGNATURE_CARDS:
                sig_ids.extend(IDOL_EXTRA_SIGNATURE_CARDS[self.p_idol_id])
            elif self.p_idol_id in IDOL_SIGNATURE_START_CARD:
                sig_ids.append(IDOL_SIGNATURE_START_CARD[self.p_idol_id])
            elif db is not None:
                try:
                    for c in db.get_cards_for_plan(active_plan):
                        if c.get("p_idol_id") == self.p_idol_id and c.get("is_signature") == 1 and c.get("upgraded") == 0:
                            sig_ids.append(int(c["id"]))
                except Exception:
                    pass
        elif active_plan == "logic" and not is_hif:
            sig_ids.append(IDOL_SIGNATURE_START_CARD[126])

        for sig_id in sig_ids:
            if sig_id not in deck:
                deck.append(sig_id)
        self.produce_deck = deck
        return list(self.produce_deck)

    def set_initial_loadout(
        self,
        *,
        deck_ids: List[int],
        p_items: List[Dict[str, Any]],
        p_idol_id: Optional[int] = None,
        plan: Optional[str] = None,
        recommended_effect: Optional[str] = None,
        card_memory_hooks: Optional[Dict[int, Dict[str, Any]]] = None,
        card_customizations: Optional[Dict[Any, Dict[str, Any]]] = None,
        memory_slots: Optional[List[Dict[str, Any]]] = None,
        memory_passives: Optional[List[Dict[str, Any]]] = None,
        db: Optional[Any] = None,
    ) -> None:
        """Persist scanned initial cards, P-items, and idol effect preferences for this produce run."""
        if plan:
            self.plan = str(plan).lower()
        if p_idol_id is not None:
            self.p_idol_id = int(p_idol_id)
        clean_deck = [int(cid) for cid in deck_ids if cid]
        if self.p_idol_id is not None and db is not None:
            clean_deck = [
                cid for cid in clean_deck
                if not self._is_foreign_idol_card(cid, db=db)
            ]
        clean_deck = self._deduplicate_unique_deck_cards(clean_deck, db=db)
        self.produce_deck = clean_deck
        self.equipped_p_items = [dict(it) for it in (p_items or [])]
        self.card_memory_hooks = {
            int(k): dict(v) for k, v in (card_memory_hooks or {}).items()
        }
        if card_customizations is not None:
            self.card_customizations = {
                int(k): dict(v)
                for k, v in card_customizations.items()
                if isinstance(v, dict)
            }
        if memory_slots is not None:
            self.memory_slots = [dict(s) for s in memory_slots if isinstance(s, dict)]
        if memory_passives is not None:
            self.memory_passives = [dict(p) for p in memory_passives if isinstance(p, dict)]
        resolved_rec: Optional[str] = None
        if self.p_idol_id is not None and db is not None:
            try:
                pid_row = (
                    db.get_p_idol_by_id(self.p_idol_id)
                    if hasattr(db, "get_p_idol_by_id")
                    else None
                )
                if pid_row and pid_row.get("recommended_effect"):
                    resolved_rec = str(pid_row["recommended_effect"])
            except Exception:
                pass
        if not resolved_rec and recommended_effect:
            resolved_rec = str(recommended_effect)
        self.recommended_effect = resolved_rec
        self.initial_loadout_captured = True
        self.produce_library_log.append(
            f"Captured loadout: p_idol={self.p_idol_id}, plan={self.plan}, "
            f"rec={self.recommended_effect}, deck={len(self.produce_deck)}, p_items={len(self.equipped_p_items)}"
        )

    def merge_manual_memory_hooks(
        self,
        hooks: Optional[Dict[Any, Dict[str, Any]]] = None,
        memory_slots: Optional[List[Dict[str, Any]]] = None,
        memory_passives: Optional[List[Dict[str, Any]]] = None,
        card_customizations: Optional[Dict[Any, Dict[str, Any]]] = None,
        db: Optional[Any] = None,
    ) -> None:
        """Merge user-entered memory hooks, customizations, and passive slots onto scanned initial loadout."""
        for k, v in (hooks or {}).items():
            if not isinstance(v, dict):
                continue
            try:
                cid = int(k)
            except (TypeError, ValueError):
                continue
            merged = dict(self.card_memory_hooks.get(cid) or {})
            merged.update(v)
            self.card_memory_hooks[cid] = merged
        for k, v in (card_customizations or {}).items():
            if not isinstance(v, dict):
                continue
            try:
                cid = int(k)
            except (TypeError, ValueError):
                continue
            if db is not None and hasattr(db, "get_card_by_id"):
                crow = db.get_card_by_id(cid)
                if crow:
                    for fk in ("base_id", "upgraded_id"):
                        sib = crow.get(fk)
                        if sib is not None:
                            try:
                                sib_id = int(sib)
                            except (TypeError, ValueError):
                                sib_id = 0
                            if sib_id > 0 and sib_id != cid:
                                self.card_customizations.pop(sib_id, None)
            merged_c = dict(self.card_customizations.get(cid) or {})
            merged_c.update(v)
            self.card_customizations[cid] = merged_c
        if memory_slots:
            self.memory_slots = [dict(s) for s in memory_slots if isinstance(s, dict)]
        if memory_passives:
            self.memory_passives = [dict(p) for p in memory_passives if isinstance(p, dict)]

    def export_produce_library(self, db: Optional[Any] = None) -> Dict[str, Any]:
        """Return a structured snapshot of this run's initial + current cards, P-items, and idol metadata."""
        from demo.core.idol_guides import resolve_card_family_meta

        card_entries: List[Dict[str, Any]] = []
        for cid in self.produce_deck:
            row = db.get_card_by_id(cid) if db is not None else None
            card_entries.append({
                "card_id": int(cid),
                "name": str(row["name"]) if row else f"Card#{cid}",
                "card_type": str(row.get("type") or "") if row else "",
                "rarity": str(row.get("rarity") or "") if row else "",
                "upgraded": bool(row.get("upgraded")) if row else False,
                "memory_hooks": resolve_card_family_meta(self.card_memory_hooks, cid, db=db, row=row),
                "customizations": resolve_card_family_meta(self.card_customizations, cid, db=db, row=row),
            })
        return {
            "p_idol_id": self.p_idol_id,
            "plan": self.plan,
            "scenario_id": self.scenario_id,
            "recommended_effect": self.recommended_effect,
            "initial_loadout_captured": self.initial_loadout_captured,
            "p_points": self.p_points,
            "idol_stats": dict(self.idol_stats),
            "deck_count": len(self.produce_deck),
            "deck_ids": list(self.produce_deck),
            "cards": card_entries,
            "p_items": [dict(it) for it in self.equipped_p_items],
            "card_memory_hooks": {str(k): dict(v) for k, v in self.card_memory_hooks.items()},
            "card_customizations": {str(k): dict(v) for k, v in self.card_customizations.items()},
            "memory_slots": [dict(s) for s in self.memory_slots],
            "memory_passives": [dict(p) for p in self.memory_passives],
            "log": list(self.produce_library_log),
        }

    @staticmethod
    def _deduplicate_unique_deck_cards(
        deck_ids: List[int],
        db: Optional[Any] = None,
    ) -> List[int]:
        """Enforce 重複不可 (`is_unique_in_deck` / `is_unique`) uniqueness by card family (`base_id`),
        preserving order and keeping the upgraded `+` variant if both base and `+` appear."""
        if not deck_ids or db is None or not hasattr(db, "get_card_by_id"):
            return list(deck_ids)
        out: List[int] = []
        unique_base_pos: Dict[int, Tuple[int, bool]] = {}
        for raw_cid in deck_ids:
            cid_i = int(raw_cid or 0)
            if cid_i <= 0:
                continue
            try:
                row = db.get_card_by_id(cid_i)
            except Exception:
                row = None
            is_u = bool(
                row is not None
                and (
                    row.get("is_unique_in_deck")
                    or row.get("is_unique")
                    or ("重複不可" in str(row.get("description") or ""))
                )
            )
            if not is_u:
                out.append(cid_i)
                continue
            base_i = int(row.get("base_id") or cid_i) if row else cid_i
            is_upg = bool(row.get("upgraded")) if row else False
            prev = unique_base_pos.get(base_i)
            if prev is None:
                unique_base_pos[base_i] = (len(out), is_upg)
                out.append(cid_i)
            elif is_upg and not prev[1]:
                out[prev[0]] = cid_i
                unique_base_pos[base_i] = (prev[0], True)
        return out

    def sanitize_produce_deck(self, db: Optional[Any] = None) -> None:
        """Remove temporary battle-generated token cards (e.g. #757/#758, #832/#833) and duplicate 重複不可 cards from persistent produce_deck."""
        if not self.produce_deck:
            return
        cleaned: List[int] = []
        for cid in self.produce_deck:
            cid_i = int(cid)
            if cid_i in (757, 758, 832, 833):
                continue
            if db is not None:
                try:
                    row = db.get_card_by_id(cid_i)
                    if row and row.get("base_id") in (757, 832):
                        continue
                except Exception:
                    pass
            cleaned.append(cid_i)
        self.produce_deck = self._deduplicate_unique_deck_cards(cleaned, db=db)

    def _is_foreign_idol_card(
        self,
        card_id: int,
        db: Optional[Any] = None,
        row: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Return True when `card_id` is exclusively owned by a different P-Idol (`p_idol_id` mismatch)."""
        if self.p_idol_id is None or not card_id:
            return False
        c_row = row
        if c_row is None and db is not None and hasattr(db, "get_card_by_id"):
            try:
                c_row = db.get_card_by_id(int(card_id))
            except Exception:
                c_row = None
        if not isinstance(c_row, dict):
            return False
        card_pid = c_row.get("p_idol_id")
        if card_pid is None:
            return False
        return int(card_pid) != int(self.p_idol_id)

    def has_card_family(self, card_id: int, db: Optional[Any] = None) -> bool:
        if not card_id:
            return False
        target_fam = self._family_id(int(card_id), db=db)
        return any(self._family_id(int(cid), db=db) == target_fam for cid in self.produce_deck)

    def add_card_to_deck(self, card_id: int, db: Optional[Any] = None) -> bool:
        if not card_id:
            return False
        cid_int = int(card_id)
        if db is not None:
            row = db.get_card_by_id(cid_int)
            if self._is_foreign_idol_card(cid_int, db=db, row=row):
                return False
            is_unique_card = bool(
                row is not None
                and (
                    row.get("is_unique_in_deck")
                    or row.get("is_unique")
                    or ("重複不可" in str(row.get("description") or ""))
                )
            )
            if is_unique_card and self.has_card_family(cid_int, db=db):
                return False
        self.produce_deck.append(cid_int)
        return True

    def remove_card_from_deck(self, card_id: int) -> bool:
        for i, cid in enumerate(self.produce_deck):
            if cid == card_id:
                del self.produce_deck[i]
                return True
        return False

    def upgrade_card_in_deck(self, old_card_id: int, new_card_id: int) -> bool:
        for i, cid in enumerate(self.produce_deck):
            if cid == old_card_id:
                self.produce_deck[i] = int(new_card_id)
                if int(old_card_id) in self.card_customizations and int(new_card_id) not in self.card_customizations:
                    self.card_customizations[int(new_card_id)] = dict(self.card_customizations[int(old_card_id)])
                return True
        return False

    def _family_id(self, card_id: int, base_id: Optional[int] = None, db: Optional[Any] = None) -> int:
        if base_id:
            return int(base_id)
        if db is not None:
            try:
                row = db.get_card_by_id(card_id)
                if row and row.get("base_id"):
                    return int(row["base_id"])
            except Exception:
                pass
        return int(card_id)

    def _total_battle_copies(self, card_id: int, base_id: Optional[int] = None, db: Optional[Any] = None) -> int:
        fam = self._family_id(card_id, base_id=base_id, db=db)
        total = 0
        for cid in self.produce_deck + self.battle_generated_cards:
            if cid == card_id or (base_id and cid == base_id) or self._family_id(cid, db=db) == fam:
                total += 1
        return total

    def _card_label(self, card_id: int, db: Optional[Any] = None) -> str:
        row = db.get_card_by_id(card_id) if db is not None else None
        name = (row.get("name") if row else None) or f"#{card_id}"
        return f"《{name}》(#{card_id})"

    def _record_zone_event(self, note: str) -> None:
        clean = (note or "").strip()
        if not clean:
            return
        if not self.battle_zone_events or self.battle_zone_events[-1] != clean:
            self.battle_zone_events.append(clean)
        if len(self.battle_zone_events) > 12:
            self.battle_zone_events = self.battle_zone_events[-12:]

    def _zones_empty(self) -> bool:
        return not (
            self.battle_hand
            or self.battle_draw_pile
            or self.battle_discard_pile
            or self.battle_exhaust_pile
        )

    def _remove_one_card(
        self,
        pile: List[int],
        card_id: int,
        base_id: Optional[int] = None,
        db: Optional[Any] = None,
    ) -> Optional[int]:
        """Remove and return 1 card from `pile` preferring exact ID, then base_id, then card family."""
        for idx, cid in enumerate(pile):
            if cid == card_id:
                return pile.pop(idx)
        if base_id is not None:
            for idx, cid in enumerate(pile):
                if cid == base_id:
                    return pile.pop(idx)
        target_fam = self._family_id(card_id, base_id=base_id, db=db)
        for idx, cid in enumerate(pile):
            if self._family_id(cid, db=db) == target_fam:
                return pile.pop(idx)
        return None

    @staticmethod
    def _replace_one_card(pile: List[int], old_id: int, new_id: int) -> bool:
        for idx, cid in enumerate(pile):
            if cid == old_id:
                pile[idx] = int(new_id)
                return True
        return False

    def _replace_in_battle_zones(self, old_id: int, new_id: int) -> bool:
        for zone in (self.battle_hand, self.battle_draw_pile, self.battle_discard_pile):
            if self._replace_one_card(zone, old_id, new_id):
                return True
        return False

    def _ensure_battle_zones_initialized(self, db: Optional[Any] = None) -> None:
        """Lazily initialize the 4 battle zones from produce_deck when empty."""
        if not self.produce_deck or not self._zones_empty():
            return
        draw = list(self.produce_deck)
        exhaust: List[int] = []
        if self.battle_exhausted_counts:
            for fam, ex_n in self.battle_exhausted_counts.items():
                for _ in range(max(0, int(ex_n))):
                    removed = self._remove_one_card(draw, fam, base_id=fam, db=db)
                    if removed is not None:
                        exhaust.append(removed)
        for gid in self.battle_generated_cards:
            if gid not in draw and gid not in exhaust:
                draw.insert(0, gid)
        self.battle_draw_pile = draw
        self.battle_exhaust_pile = exhaust
        self.battle_hand.clear()
        self.battle_discard_pile.clear()
        self.battle_reshuffle_count = 0

    def _reconcile_deck_additions_into_battle(self, db: Optional[Any] = None) -> None:
        """Ensure cards appended to produce_deck outside start_new_battle appear in battle_draw_pile."""
        if not self.produce_deck:
            return
        all_zone_cards = (
            list(self.battle_hand)
            + list(self.battle_draw_pile)
            + list(self.battle_discard_pile)
            + list(self.battle_exhaust_pile)
        )
        tracked_fams = Counter(self._family_id(cid, db=db) for cid in all_zone_cards)
        for gid in self.battle_generated_cards:
            gfam = self._family_id(gid, db=db)
            if tracked_fams.get(gfam, 0) > 0:
                tracked_fams[gfam] -= 1
        deck_fams = Counter(self._family_id(cid, db=db) for cid in self.produce_deck)
        missing_fams = deck_fams - tracked_fams
        if not missing_fams:
            return
        for cid in self.produce_deck:
            fam = self._family_id(cid, db=db)
            if missing_fams.get(fam, 0) > 0:
                self.battle_draw_pile.append(cid)
                missing_fams[fam] -= 1

    def _reshuffle_discard_into_draw(self) -> int:
        """Transfer all cards from Discard Pile into Draw Pile only after Draw Pile empties."""
        if not self.battle_discard_pile:
            return 0
        moved = len(self.battle_discard_pile)
        self.battle_draw_pile.extend(self.battle_discard_pile)
        self.battle_discard_pile.clear()
        self.battle_reshuffle_count += 1
        self._record_zone_event(
            f"【牌堆抽空触发重洗(第{self.battle_reshuffle_count}次)】将【弃牌】中 {moved} 张牌洗回【牌堆】"
        )
        return moved

    def _is_same_hand_with_upgrades(
        self,
        prev_hand: List[int],
        new_hand: List[int],
        db: Optional[Any] = None,
    ) -> bool:
        """Detect in-battle hand upgrades (e.g. フレッシュビネガー) without false turn transitions."""
        if not prev_hand or len(prev_hand) != len(new_hand) or prev_hand == new_hand:
            return False
        prev_fams = Counter(self._family_id(cid, db=db) for cid in prev_hand)
        new_fams = Counter(self._family_id(cid, db=db) for cid in new_hand)
        if prev_fams != new_fams:
            return False
        for cid in new_hand:
            if cid not in prev_hand and db is not None:
                row = db.get_card_by_id(cid)
                if row and row.get("upgraded") == 1:
                    return True
        return False

    def _sync_draw_cards(self, needed_cids: List[int], db: Optional[Any] = None) -> None:
        """Draw `needed_cids` from Draw Pile first; only reshuffle Discard -> Draw once Draw Pile empties."""
        if not needed_cids:
            return
        remaining: List[int] = []
        for cid in needed_cids:
            row = db.get_card_by_id(cid) if db is not None else None
            base_id = int(row["base_id"]) if (row and row.get("base_id")) else None
            if self._remove_one_card(self.battle_draw_pile, cid, base_id=base_id, db=db) is None:
                remaining.append(cid)

        if remaining and self.battle_discard_pile:
            discard_fams = {self._family_id(dcid, db=db) for dcid in self.battle_discard_pile}
            needs_discard_reshuffle = (len(self.battle_draw_pile) == 0) or any(
                self._family_id(rcid, db=db) in discard_fams for rcid in remaining
            )
            if needs_discard_reshuffle:
                if self.battle_draw_pile:
                    leftover_n = len(self.battle_draw_pile)
                    self.battle_discard_pile.extend(self.battle_draw_pile)
                    self.battle_draw_pile.clear()
                    self._record_zone_event(f"前序牌堆余牌({leftover_n}张)归入【弃牌】并抽空")
                self._reshuffle_discard_into_draw()

                still_missing: List[int] = []
                for cid in remaining:
                    row = db.get_card_by_id(cid) if db is not None else None
                    base_id = int(row["base_id"]) if (row and row.get("base_id")) else None
                    if self._remove_one_card(self.battle_draw_pile, cid, base_id=base_id, db=db) is None:
                        still_missing.append(cid)
                remaining = still_missing

        # Token cards inserted straight into battle_generated_cards in tests need no error

    def end_current_turn_hand(
        self,
        db: Optional[Any] = None,
        reason: str = "回合结束未打出",
    ) -> List[int]:
        """Move all remaining unplayed cards in Hand into Discard Pile."""
        if not self.battle_hand:
            return []
        moved = list(self.battle_hand)
        self.battle_discard_pile.extend(moved)
        self.battle_hand.clear()
        labels = "、".join(self._card_label(cid, db=db) for cid in moved)
        self._record_zone_event(f"{reason}：{labels} ({len(moved)}张) → 进入【弃牌】")
        return moved

    @property
    def stance_changed_times(self) -> int:
        return int(self.strength_times + self.preservation_times + self.full_power_times)

    @staticmethod
    def _stance_family(stance_name: str) -> str:
        st = str(stance_name or "none")
        if st in ("preservation", "preservation2", "leisure"):
            return "preservation"
        if st in ("strength", "strength2"):
            return "strength"
        if st == "fullPower":
            return "fullPower"
        return "none"

    def _apply_stance_transition(self, raw_stance: str, *, from_observation: bool = False) -> None:
        raw_s = str(raw_stance or "none")
        if raw_s not in _KNOWN_ANOMALY_STANCES:
            return
        if not from_observation:
            if self.stance == "fullPower" and raw_s != "none":
                return
            if raw_s != "none" and int(self.buffs.get("lockStanceTurns", 0) or 0) > 0:
                return
            if self.stance == "leisure" and raw_s in ("preservation", "preservation2"):
                return
            if raw_s == "preservation" and self.stance in ("preservation", "preservation2"):
                target = "preservation2"
            elif raw_s == "strength" and self.stance in ("strength", "strength2"):
                target = "strength2"
            else:
                target = raw_s
        else:
            target = raw_s
        if target == self.stance:
            return
        old = self.stance
        old_fam = self._stance_family(old)
        new_fam = self._stance_family(target)
        self.stance = target
        if new_fam != old_fam:
            if (not from_observation) and old_fam == "preservation" and target != "none":
                self.card_uses_remaining += 1
                if old in ("preservation2", "leisure"):
                    self.genki += 5
                    self._last_card_zeroed_genki = False
                if old == "preservation":
                    self.buffs["enthusiasm"] = int(self.buffs.get("enthusiasm", 0) or 0) + 5
                elif old == "preservation2":
                    self.buffs["enthusiasm"] = int(self.buffs.get("enthusiasm", 0) or 0) + 8
                elif old == "leisure" and target != "fullPower":
                    self.buffs["enthusiasm"] = int(self.buffs.get("enthusiasm", 0) or 0) + 10
            if target != "none":
                if new_fam == "preservation":
                    self.preservation_times += 1
                elif new_fam == "strength":
                    self.strength_times += 1
                elif new_fam == "fullPower":
                    self.full_power_times += 1

    def get_anomaly_condition_buffs(self) -> Dict[str, int]:
        """Return non-HUD Anomaly stage counters needed for card condition evaluation."""
        cur_fp = int(self.buffs.get("fullPowerCharge", 0) or 0)
        cum_fp = max(int(self.cumulative_full_power_charge or 0), int(self.full_power_times or 0) * 10 + cur_fp)
        return {
            "fullPowerTimes": int(self.full_power_times or 0),
            "preservationTimes": int(self.preservation_times or 0),
            "strengthTimes": int(self.strength_times or 0),
            "stanceChangedTimes": int(self.stance_changed_times),
            "cumulativeFullPowerCharge": cum_fp,
        }

    def sync_from_battle_simulator(self, sim: Any) -> None:
        """Overwrite Anomaly stance/counters from authoritative LiveBattlePlanner simulator (no double-counting)."""
        if sim is None:
            return
        sim_stance = str(getattr(sim, "stance", "none") or "none")
        if sim_stance in _KNOWN_ANOMALY_STANCES:
            self.stance = sim_stance
        self.full_power_times = max(0, int(getattr(sim, "full_power_times", 0) or 0))
        self.preservation_times = max(0, int(getattr(sim, "preservation_times", 0) or 0))
        self.strength_times = max(0, int(getattr(sim, "strength_times", 0) or 0))
        sim_buffs = getattr(sim, "buffs", None) or {}
        cur_fp = max(0, int(sim_buffs.get("fullPowerCharge", 0) or 0))
        self.cumulative_full_power_charge = max(
            max(0, int(getattr(sim, "cumulative_full_power_charge", 0) or 0)),
            self.full_power_times * 10 + cur_fp,
        )
        for bk in ("fullPowerCharge", "doubleBuffCostTurns", "lockStanceTurns"):
            val = max(0, int(sim_buffs.get(bk, 0) or 0))
            if val > 0 or bk in self.buffs:
                self.buffs[bk] = val

    def _decrement_turn_buffs(self) -> None:
        """Decrement turn-based buffs and debuffs at turn boundary."""
        for tk in _TURN_DECREMENT_BUFFS:
            if int(self.buffs.get(tk, 0) or 0) > 0:
                self.buffs[tk] = max(0, int(self.buffs[tk]) - 1)
        if self.good_impression_gain_buff_turns > 0:
            self.good_impression_gain_buff_turns -= 1
            if self.good_impression_gain_buff_turns <= 0:
                self.good_impression_gain_buff = 0.0
        if self.motivation_gain_buff_turns > 0:
            self.motivation_gain_buff_turns -= 1
            if self.motivation_gain_buff_turns <= 0:
                self.motivation_gain_buff = 0.0
        if self.score_debuff_turns > 0:
            self.score_debuff_turns -= 1
            if self.score_debuff_turns <= 0:
                self.score_debuff = 0.0

    def record_turn_end(self, db: Optional[Any] = None) -> List[int]:
        """Record an explicit End Turn / SKIP action, discarding remaining hand cards."""
        moved = self.end_current_turn_hand(db=db, reason="结束回合，手牌未打出")
        self.card_uses_remaining = 0
        self.signature_gi_recast_used_turn = False
        self._decrement_turn_buffs()
        return moved

    def _record_shield_event(self, note: str) -> None:
        clean = (note or "").strip()
        if not clean:
            return
        self.shield_history.append(clean)
        if len(self.shield_history) > 8:
            self.shield_history = self.shield_history[-8:]

    def _restore_limit_card_if_still_in_hand(
        self,
        obs_cards: List[Any],
        db: Optional[Any] = None,
    ) -> None:
        """Self-heal if a limit_count=1 card (e.g. #757) failed to register on device and stayed in hand."""
        obs_by_fam: Dict[int, List[Tuple[int, Optional[int]]]] = {}
        for c in obs_cards:
            cid = int(getattr(c, "card_id", 0) or 0)
            if not cid:
                continue
            row = db.get_card_by_id(cid) if db is not None else None
            limit_cnt = row.get("limit_count") if row else None
            if limit_cnt != 1:
                continue
            base_id = int(row["base_id"]) if (row and row.get("base_id")) else None
            fam = self._family_id(cid, base_id=base_id, db=db)
            obs_by_fam.setdefault(fam, []).append((cid, base_id))

        for fam, pairs in obs_by_fam.items():
            seen_fam_n = len(pairs)
            cid, base_id = pairs[0]
            cid_row = db.get_card_by_id(cid) if db is not None else None
            total_copies = self._total_battle_copies(cid, base_id=base_id, db=db) if (self.produce_deck or fam in (757, 758)) else 1
            ex_n = int(self.battle_exhausted_counts.get(fam, 0) or 0)
            available = max(0, total_copies - ex_n)
            while seen_fam_n > available and ex_n > 0:
                restored = self._remove_one_card(self.battle_exhaust_pile, cid, base_id=base_id, db=db)
                if restored is None:
                    break
                self.battle_draw_pile.insert(0, restored)
                ex_n -= 1
                self.battle_exhausted_counts[fam] = ex_n
                if self.battle_pending_random_hand_cards > 0 and (
                    restored in (246, 247)
                    or (
                        cid_row is not None
                        and "addrandomupgraded" in strip_phased_dsl_blocks(str(cid_row.get("dsl_actions") or "")).lower()
                    )
                ):
                    self.battle_pending_random_hand_cards = max(0, self.battle_pending_random_hand_cards - 1)
                if fam == 757 and restored in (757, 758):
                    self.used_limit_cards.discard(757)
                    self.used_limit_cards.discard(758)
                else:
                    self.used_limit_cards.discard(cid)
                    self.used_limit_cards.discard(restored)
                    if base_id is not None:
                        self.used_limit_cards.discard(base_id)
                    self.used_limit_cards.discard(fam)
                    if cid_row and cid_row.get("upgraded_id"):
                        self.used_limit_cards.discard(int(cid_row["upgraded_id"]))
                available = max(0, total_copies - ex_n)
                self._record_zone_event(
                    f"检测到{self._card_label(restored, db=db)}仍在手牌（上步未真正打出），已从【除外】恢复可用"
                )
            if seen_fam_n > 0 and ex_n == 0 and available >= seen_fam_n:
                self.used_limit_cards.discard(cid)
                if base_id is not None:
                    self.used_limit_cards.discard(base_id)
                self.used_limit_cards.discard(fam)
                if cid_row and cid_row.get("upgraded_id"):
                    self.used_limit_cards.discard(int(cid_row["upgraded_id"]))

    def sync_observed_hand(
        self,
        obs_cards: List[Any],
        db: Optional[Any] = None,
        turn: Optional[int] = None,
        turns_remaining: Optional[int] = None,
    ) -> None:
        """Keep produce_deck & per-battle four-zone state aligned with cards observed on screen."""
        self._ensure_battle_zones_initialized(db=db)
        if not obs_cards:
            return
        if db is not None and self.p_idol_id is not None:
            obs_cards = [
                c
                for c in obs_cards
                if not (
                    getattr(c, "card_id", None)
                    and self._is_foreign_idol_card(int(c.card_id), db=db)
                )
            ]
            if not obs_cards:
                return
        self._reconcile_deck_additions_into_battle(db=db)
        self._restore_limit_card_if_still_in_hand(obs_cards, db=db)

        obs_cids: List[int] = [int(c.card_id) for c in obs_cards if getattr(c, "card_id", None)]
        first_obs = (
            self._battle_tracked_turn is None
            and self._battle_tracked_turns_remaining is None
            and not self.battle_hand
        )
        turn_changed = False
        if not first_obs:
            if turn is not None and self._battle_tracked_turn is not None and int(turn) > self._battle_tracked_turn:
                turn_changed = True
            elif (
                turns_remaining is not None
                and self._battle_tracked_turns_remaining is not None
                and int(turns_remaining) < self._battle_tracked_turns_remaining
            ):
                turn_changed = True
            elif (
                turns_remaining is not None
                and self._battle_tracked_turns_remaining is not None
                and int(turns_remaining) > self._battle_tracked_turns_remaining
            ):
                # Extra-turn grant on the same turn (e.g. #170/#171 私がスター(+)): update remaining turns without discarding hand
                self._battle_tracked_turns_remaining = int(turns_remaining)
            elif (
                self.card_uses_remaining <= 0
                and Counter(obs_cids) != Counter(self.battle_hand)
                and not self._is_same_hand_with_upgrades(self.battle_hand, obs_cids, db)
            ):
                turn_changed = True

        # In-battle temporary hand upgrade (e.g. フレッシュビネガー): update battle_hand in place without altering produce_deck
        if (
            self.produce_deck
            and not first_obs
            and not turn_changed
            and self._is_same_hand_with_upgrades(self.battle_hand, obs_cids, db)
        ):
            self.battle_hand = list(obs_cids)
            self._record_zone_event("【手牌】触发局内强化（未消耗/未进弃牌）")
            if turn is not None:
                self._battle_tracked_turn = int(turn)
            if turns_remaining is not None:
                self._battle_tracked_turns_remaining = int(turns_remaining)
            return

        hand_counts = Counter(obs_cids)
        temp_upgraded_cids: Set[int] = {
            int(getattr(c, "card_id", 0) or 0)
            for c in obs_cards
            if getattr(c, "card_id", None) and bool(getattr(c, "temp_upgraded", False))
        }
        if db is not None:
            for cid_obs in hand_counts:
                obs_row = db.get_card_by_id(cid_obs)
                if obs_row and obs_row.get("upgraded") == 0:
                    self._battle_observed_unupgraded_ids.add(int(cid_obs))
        for cid, seen_n in hand_counts.items():
            # Ignore temporary battle-generated token cards (e.g. 757/758, 832/833) when checking produce_deck additions
            row = db.get_card_by_id(cid) if db is not None else None
            base_id = int(row["base_id"]) if (row and row.get("base_id")) else None
            if cid in (757, 758, 832, 833) or base_id in (757, 832):
                # Consume matching pending top-deck entries once drawn into hand
                while cid in self.pending_top_deck:
                    self.pending_top_deck.remove(cid)
                while base_id and base_id in self.pending_top_deck:
                    self.pending_top_deck.remove(base_id)
                exhausted_tokens = sum(1 for x in self.battle_exhaust_pile if x in (cid, base_id))
                available_tokens = max(0, sum(1 for x in self.battle_generated_cards if x in (cid, base_id)) - exhausted_tokens)
                if available_tokens < seen_n:
                    self.battle_generated_cards.append(cid)
                    self.battle_draw_pile.insert(0, cid)
                continue

            if not self.produce_deck:
                continue

            is_trouble_card = bool(
                cid == 23
                or base_id == 23
                or (row is not None and str(row.get("type") or "").lower() == "trouble")
            )
            zone_pool = Counter(self.battle_hand) + Counter(self.battle_draw_pile) + Counter(self.battle_discard_pile)
            if (
                self.battle_pending_random_hand_cards > 0
                and not is_trouble_card
                and zone_pool.get(cid, 0) < seen_n
            ):
                # Temporary card generated into hand mid-battle (e.g. #246/#247 花萌ゆ季節(+), Drink #19):
                # track battle-locally and NEVER append to persistent produce_deck.
                add_gen_n = min(self.battle_pending_random_hand_cards, seen_n - zone_pool.get(cid, 0))
                for _ in range(add_gen_n):
                    self.battle_pending_random_hand_cards -= 1
                    self.battle_generated_cards.append(cid)
                    self.battle_draw_pile.append(cid)
                self._record_zone_event(
                    f"局内随机生成临时卡{self._card_label(cid, db=db)} ×{add_gen_n} → 置入【手牌】(不写入整局卡库)"
                )
                zone_pool = Counter(self.battle_hand) + Counter(self.battle_draw_pile) + Counter(self.battle_discard_pile)
                if zone_pool.get(cid, 0) >= seen_n:
                    continue

            fam = self._family_id(cid, base_id=base_id, db=db)
            fam_total = sum(1 for d in self.produce_deck if self._family_id(d, db=db) == fam)
            fam_exhausted = int(self.battle_exhausted_counts.get(fam, 0) or 0)
            if fam_exhausted > 0 and (fam_total - fam_exhausted) < seen_n:
                recover_n = min(fam_exhausted, seen_n - max(0, fam_total - fam_exhausted))
                recovered = 0
                for _ in range(recover_n):
                    popped = self._remove_one_card(self.battle_exhaust_pile, cid, base_id=base_id, db=db)
                    if popped is not None:
                        self.battle_draw_pile.append(popped)
                    recovered += 1
                self.battle_exhausted_counts[fam] = max(0, fam_exhausted - recover_n)
                self.used_limit_cards.discard(cid)
                self.used_limit_cards.discard(fam)
                if base_id is not None:
                    self.used_limit_cards.discard(base_id)
                if row and row.get("upgraded_id"):
                    self.used_limit_cards.discard(int(row["upgraded_id"]))
                if recovered > 0:
                    self._record_zone_event(f"检测到{self._card_label(cid, db=db)}仍在手牌，撤销误判除外记录")

            zone_pool = Counter(self.battle_hand) + Counter(self.battle_draw_pile) + Counter(self.battle_discard_pile)
            if zone_pool.get(cid, 0) >= seen_n:
                continue

            # Keep unupgraded/upgraded variants aligned without ever downgrading upgraded cards from battle OCR,
            # and NEVER promote in-battle temporary '+' buffs (cyan '+' badge or cards already seen unupgraded
            # in this same battle) into permanent produce_deck upgrades.
            if row and row.get("upgraded") == 1 and base_id and cid not in self.produce_deck:
                is_temp_battle_upgrade = bool(
                    cid in temp_upgraded_cids or base_id in self._battle_observed_unupgraded_ids
                )
                if is_temp_battle_upgrade:
                    if base_id in self.produce_deck or fam_total >= seen_n:
                        continue
                elif self.upgrade_card_in_deck(base_id, cid):
                    self._replace_in_battle_zones(base_id, cid)
                    continue
            if row and row.get("upgraded") == 0 and row.get("upgraded_id"):
                upg_id_i = int(row["upgraded_id"])
                if zone_pool.get(cid, 0) + zone_pool.get(upg_id_i, 0) >= seen_n:
                    continue
                if upg_id_i in self.produce_deck and fam_total >= seen_n:
                    continue

            total_known = self._total_battle_copies(cid, base_id=base_id, db=db)
            exhausted_n = int(self.battle_exhausted_counts.get(fam, 0) or 0)
            available_known = max(0, total_known - exhausted_n)
            is_unique_card = bool(
                row is not None
                and (
                    row.get("is_unique_in_deck")
                    or row.get("is_unique")
                    or ("重複不可" in str(row.get("description") or ""))
                )
            )
            is_temp_basic_filler = bool(
                row is not None
                and str(row.get("rarity") or "").upper() == "N"
                and not row.get("upgraded")
                and "基本" in str(row.get("name") or "")
            )
            while seen_n > available_known:
                if is_trouble_card:
                    # Trouble cards generated mid-battle (e.g. #714/#715 -> #23 眠気) must stay battle-local.
                    self.battle_generated_cards.append(cid)
                    self.battle_draw_pile.append(cid)
                    available_known += 1
                    continue
                if self.battle_pending_random_hand_cards > 0:
                    self.battle_pending_random_hand_cards -= 1
                    self.battle_generated_cards.append(cid)
                    self.battle_draw_pile.append(cid)
                    available_known += 1
                    continue
                if is_unique_card and self.has_card_family(cid, db=db):
                    break
                if is_temp_basic_filler:
                    # Temporary basic card injected mid-battle (e.g. #429 H.I.F応援棒): track in battle_draw_pile only.
                    self.battle_draw_pile.append(cid)
                    available_known += 1
                    continue
                self.produce_deck.append(cid)
                self.battle_draw_pile.append(cid)
                available_known += 1

        if not self.produce_deck:
            self.battle_hand = list(obs_cids)
            if turn is not None:
                self._battle_tracked_turn = int(turn)
            if turns_remaining is not None:
                self._battle_tracked_turns_remaining = int(turns_remaining)
            return

        if first_obs:
            self._sync_draw_cards(obs_cids, db=db)
            self.battle_hand = list(obs_cids)
            drawn_lbl = "、".join(self._card_label(cid, db=db) for cid in obs_cids)
            self._record_zone_event(f"起手从【牌堆】抽取 {len(obs_cids)} 张至【手牌】：{drawn_lbl}")
        elif turn_changed:
            self.end_current_turn_hand(db=db, reason="上回合结束，未打出手牌")
            self._sync_draw_cards(obs_cids, db=db)
            self.battle_hand = list(obs_cids)
            drawn_lbl = "、".join(self._card_label(cid, db=db) for cid in obs_cids)
            self._record_zone_event(f"新回合从【牌堆】抽取 {len(obs_cids)} 张至【手牌】：{drawn_lbl}")
        else:
            if self._is_same_hand_with_upgrades(self.battle_hand, obs_cids, db):
                self.battle_hand = list(obs_cids)
                self._record_zone_event("【手牌】触发局内强化（未消耗/未进弃牌）")
            elif Counter(obs_cids) != Counter(self.battle_hand):
                cur_cnt = Counter(self.battle_hand)
                obs_cnt = Counter(obs_cids)
                gone_cids: List[int] = []
                for cid, cnt in (cur_cnt - obs_cnt).items():
                    gone_cids.extend([cid] * cnt)
                added_cids: List[int] = []
                for cid, cnt in (obs_cnt - cur_cnt).items():
                    added_cids.extend([cid] * cnt)
                if gone_cids:
                    if self.scenario_id in ("hif_honsen", "hif") and 23 in gone_cids:
                        ex_trouble: List[int] = []
                        other_gone: List[int] = []
                        for gcid in gone_cids:
                            if gcid == 23 and (sum(1 for x in self.battle_exhaust_pile if x == 23) + len(ex_trouble)) < self._total_battle_copies(23, base_id=23, db=db):
                                ex_trouble.append(gcid)
                            else:
                                other_gone.append(gcid)
                        if ex_trouble:
                            self.battle_exhaust_pile.extend(ex_trouble)
                            self.battle_exhausted_counts[23] = self.battle_exhausted_counts.get(23, 0) + len(ex_trouble)
                            self.used_limit_cards.add(23)
                            self._record_zone_event(
                                f"同回合メモリー効果将《眠気》(#23) ×{len(ex_trouble)} 移入【除外】"
                            )
                        if other_gone:
                            self.battle_discard_pile.extend(other_gone)
                            gone_lbl = "、".join(self._card_label(cid, db=db) for cid in other_gone)
                            self._record_zone_event(f"同回合置换手牌 {gone_lbl} ({len(other_gone)}张) → 进入【弃牌】")
                    else:
                        self.battle_discard_pile.extend(gone_cids)
                        gone_lbl = "、".join(self._card_label(cid, db=db) for cid in gone_cids)
                        self._record_zone_event(f"同回合置换手牌 {gone_lbl} ({len(gone_cids)}张) → 进入【弃牌】")
                if added_cids:
                    self._sync_draw_cards(added_cids, db=db)
                    add_lbl = "、".join(self._card_label(cid, db=db) for cid in added_cids)
                    self._record_zone_event(f"同回合从【牌堆】补抽 {len(added_cids)} 张至【手牌】：{add_lbl}")
                self.battle_hand = list(obs_cids)

        if turn is not None:
            self._battle_tracked_turn = int(turn)
        if turns_remaining is not None:
            self._battle_tracked_turns_remaining = int(turns_remaining)

    def _eval_tracker_cond(
        self,
        cond_expr: str,
        *,
        stamina: int,
        genki: int,
        buffs: Dict[str, int],
        exhaust_n: int,
    ) -> bool:
        """Evaluate a compact DSL `if:...` condition expression against tracker battle state."""
        expr = (cond_expr or "").strip()
        if expr.startswith("if:"):
            expr = expr[3:].strip()
        if not expr:
            return False

        def _lookup_val(tok: str) -> Optional[float]:
            t = tok.strip()
            if not t:
                return None
            m_ms = re.match(r"^maxStamina\s*\*\s*([\d\.]+)$", t)
            if m_ms:
                return float(self.max_stamina) * float(m_ms.group(1))
            if t == "maxStamina":
                return float(self.max_stamina)
            if t == "stamina":
                return float(stamina)
            if t == "genki":
                return float(genki)
            if t == "turnsRemaining":
                return float(self.turns_remaining)
            if t == "turnsElapsed":
                return float(max(0, self.turn - 1))
            if t == "cardsUsed":
                return float(len(self.cards_played_history))
            m_cc = re.match(r"^countCards\[([^\]]+)\]$", t)
            if m_cc:
                pool = m_cc.group(1)
                cnt = 0
                if "deck" in pool:
                    cnt += len(self.battle_draw_pile)
                if "discarded" in pool:
                    cnt += len(self.battle_discard_pile)
                if "hand" in pool:
                    cnt += len(self.battle_hand)
                if "removed" in pool and "!removed" not in pool:
                    cnt += exhaust_n
                return float(cnt)
            try:
                return float(t)
            except ValueError:
                pass
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", t):
                return float(int(buffs.get(t, 0) or 0))
            return None

        def _eval_atom(atom: str) -> bool:
            a = atom.strip()
            while a.startswith("(") and a.endswith(")"):
                a = a[1:-1].strip()
            m_cmp = re.match(r"^(.+?)\s*(<=|>=|!=|==|<|>)\s*(.+)$", a)
            if not m_cmp:
                return False
            lv = _lookup_val(m_cmp.group(1))
            rv = _lookup_val(m_cmp.group(3))
            if lv is None or rv is None:
                return False
            op = m_cmp.group(2)
            if op == ">=":
                return lv + 1e-9 >= rv
            if op == "<=":
                return lv <= rv + 1e-9
            if op == ">":
                return lv > rv + 1e-9
            if op == "<":
                return lv + 1e-9 < rv
            if op == "==":
                return abs(lv - rv) < 1e-6
            if op == "!=":
                return abs(lv - rv) >= 1e-6
            return False

        parts: List[str] = []
        buf: List[str] = []
        bdepth = 0
        for ch in expr:
            if ch == "[":
                bdepth += 1
            elif ch == "]" and bdepth > 0:
                bdepth -= 1
            elif ch == "&" and bdepth == 0:
                parts.append("".join(buf).strip())
                buf.clear()
                continue
            buf.append(ch)
        if buf:
            parts.append("".join(buf).strip())
        return bool(parts) and all(_eval_atom(p) for p in parts)

    def _immediate_card_uses_gain(
        self,
        dsl_actions: str,
        *,
        parsed_effects: Optional[Dict[str, Any]],
        stamina: int,
        genki: int,
        buffs: Dict[str, int],
        exhaust_n: int,
    ) -> int:
        """Return immediate `cardUsesRemaining+=` gain granted this play (excluding delayed `at:` & unmet `if:` blocks)."""
        if not has_immediate_card_uses_gain(dsl_actions or "", parsed_effects=parsed_effects):
            return 0
        imm_dsl = strip_phased_dsl_blocks(dsl_actions or "")
        total_gain = 0
        for raw_clause in _split_top_level_dsl_clauses(imm_dsl):
            clause = re.sub(r"^@[a-zA-Z0-9_]+\s+", "", raw_clause).strip()
            if not clause:
                continue
            m_imm = re.match(r"^cardUsesRemaining\+=(\d+)$", clause)
            if m_imm:
                total_gain += int(m_imm.group(1))
                continue
            if "{" in clause and "cardusesremaining+=" in clause.lower():
                blk = _split_brace_block(clause)
                if blk is not None:
                    hdr, body = blk
                    if hdr.startswith("if:") and self._eval_tracker_cond(
                        hdr[3:].strip(),
                        stamina=stamina,
                        genki=genki,
                        buffs=buffs,
                        exhaust_n=exhaust_n,
                    ):
                        for sub in _split_top_level_dsl_clauses(body):
                            sub_c = re.sub(r"^@[a-zA-Z0-9_]+\s+", "", sub).strip()
                            m_sub = re.match(r"^cardUsesRemaining\+=(\d+)$", sub_c)
                            if m_sub:
                                total_gain += int(m_sub.group(1))
        return total_gain

    def record_card_play(
        self,
        card_id: int,
        limit_count: Optional[int] = None,
        base_id: Optional[int] = None,
        dsl_actions: str = "",
        db: Optional[Any] = None,
        dsl_cost: Optional[str] = None,
    ) -> None:
        """
        Records a played card.
        Tracks per-family limit_count=1 exhaustion (Discard vs Exhausted zones),
        repeatable cards entering Discard Pile, backend Shield/HP ledger, and top-deck generation.
        """
        self._ensure_battle_zones_initialized(db=db)
        row = db.get_card_by_id(card_id) if db is not None else None
        if limit_count is None and row is not None:
            limit_count = row.get("limit_count")
        if base_id is None and row is not None:
            base_id = row.get("base_id")
        from demo.core.idol_guides import get_memory_card_custom_meta, resolve_card_family_meta

        cust_meta = resolve_card_family_meta(self.card_customizations, card_id, db=db, row=row)
        if isinstance(cust_meta, dict) and cust_meta:
            mods = cust_meta.get("modifiers") if isinstance(cust_meta.get("modifiers"), dict) else cust_meta
            lvls = cust_meta.get("levels") if isinstance(cust_meta.get("levels"), dict) else {}
            if bool(mods.get("remove_limit")) or int(lvls.get("37", lvls.get(37, 0)) or 0) > 0:
                limit_count = None
            elif lvls and db is not None and hasattr(db, "get_customization_by_id"):
                for ck, cv in lvls.items():
                    if int(cv or 0) > 0:
                        crow = db.get_customization_by_id(int(ck))
                        if crow is not None and crow.get("limit_count") == 0:
                            limit_count = None
                            break
        if not dsl_actions and row is not None:
            dsl_actions = row.get("dsl_actions") or ""
        if dsl_cost is None and row is not None:
            dsl_cost = row.get("dsl_cost") or ""
        dsl_cost = (dsl_cost or "").strip()

        fam = self._family_id(card_id, base_id=base_id, db=db)
        prev_fam_plays = self.battle_played_counts.get(fam, 0)
        custom_meta = get_memory_card_custom_meta(
            self.scenario_id,
            self.p_idol_id,
            card_id,
            battle_played_counts={fam: prev_fam_plays},
            card_memory_hooks=self.card_memory_hooks,
            db=db,
        )
        self.battle_played_counts[fam] = prev_fam_plays + 1

        # Move played card out of Hand (or Draw Pile fallback) into Exhausted (limit=1) or Discard (reusable)
        removed_cid = self._remove_one_card(self.battle_hand, card_id, base_id=base_id, db=db)
        if removed_cid is None and self.produce_deck:
            removed_cid = self._remove_one_card(self.battle_draw_pile, card_id, base_id=base_id, db=db)
        played_cid = removed_cid if removed_cid is not None else int(card_id)

        if limit_count == 1:
            if self.produce_deck or removed_cid is not None or self.in_battle:
                self.battle_exhaust_pile.append(played_cid)
                self._record_zone_event(f"打出 {self._card_label(played_cid, db=db)} [限1] → 进入【除外】(本场不可再用)")
        else:
            if self.produce_deck or removed_cid is not None or self.in_battle:
                self.battle_discard_pile.append(played_cid)
                self._record_zone_event(f"打出 {self._card_label(played_cid, db=db)} [可重复] → 进入【弃牌】")

        # H.I.F memory ability: free exile 1 Trouble (眠気 #23) BEFORE evaluating countCards[removed] thresholds!
        if custom_meta.get("exiles_trouble"):
            for zone_pile in (self.battle_hand, self.battle_draw_pile, self.battle_discard_pile):
                exiled_t = self._remove_one_card(zone_pile, 23, base_id=23, db=db)
                if exiled_t is not None:
                    self.battle_exhaust_pile.append(exiled_t)
                    self.battle_exhausted_counts[23] = self.battle_exhausted_counts.get(23, 0) + 1
                    self.used_limit_cards.add(23)
                    self._record_zone_event("触发メモリー効果：免费将《眠気》(#23)移动至【除外】")
                    break

        # Signature trigger: 私を超えて (#755/#756) spawns #757 every 2 Genki cards used (starts on 1st)
        if card_id in (755, 756) or fam == 755 or "addCardToTopOfDeck(757)" in (dsl_actions or ""):
            self.signature_genki_trigger_active = True
            self.signature_genki_counter = 0
        elif self.signature_genki_trigger_active and "genki+=" in (dsl_actions or "").lower():
            self.signature_genki_counter += 1
            if self.signature_genki_counter % 2 == 1:
                self.battle_generated_cards.append(757)
                self.pending_top_deck.append(757)
                self.battle_draw_pile.insert(0, 757)
                self._record_zone_event("衍生生成《私を超えて(翔)》(#757) → 置入【牌堆】顶")

        # Immediate battle-local deck generation (e.g. #714/#715 成長痛 -> addCardToDeck(23))
        top_dsl = dsl_actions or ""
        while "{" in top_dsl:
            stripped_dsl = re.sub(r"\{[^{}]*\}", "", top_dsl)
            if stripped_dsl == top_dsl:
                break
            top_dsl = stripped_dsl
        for m_gen in re.finditer(r"\baddCardTo(TopOf)?Deck\(\s*(\d+)\s*\)", top_dsl):
            gen_cid = int(m_gen.group(2))
            if gen_cid <= 0:
                continue
            self.battle_generated_cards.append(gen_cid)
            if m_gen.group(1):
                self.pending_top_deck.append(gen_cid)
                self.battle_draw_pile.insert(0, gen_cid)
                self._record_zone_event(f"衍生生成{self._card_label(gen_cid, db=db)} → 置入【牌堆】顶")
            else:
                self.battle_draw_pile.append(gen_cid)
                self._record_zone_event(f"衍生生成{self._card_label(gen_cid, db=db)} → 置入【牌堆】")

        non_phased_dsl = strip_phased_dsl_blocks(dsl_actions or "")
        rand_hand_adds = len(re.findall(r"\baddRandomUpgraded(?:SSR)?CardToHand\b", non_phased_dsl))
        if rand_hand_adds == 0 and not (dsl_actions or "").strip() and card_id in (246, 247):
            rand_hand_adds = 1
        if rand_hand_adds > 0:
            self.battle_pending_random_hand_cards += rand_hand_adds

        if card_id in self.pending_top_deck:
            self.pending_top_deck.remove(card_id)
        elif fam in self.pending_top_deck:
            self.pending_top_deck.remove(fam)

        if limit_count == 1:
            self.battle_exhausted_counts[fam] = self.battle_exhausted_counts.get(fam, 0) + 1
            total_copies = self._total_battle_copies(card_id, base_id=base_id, db=db) if self.produce_deck else 1
            if not self.produce_deck or self.battle_exhausted_counts[fam] >= max(1, total_copies):
                self.used_limit_cards.add(card_id)
                if base_id is not None:
                    self.used_limit_cards.add(base_id)

        # Simulate backend Shield (元気) / Green-HP / Red-HP & Motivation / Good Impression ledger
        shield_before = self.genki
        hp_before = self.stamina
        pre_stance = self.stance
        card_type = str(row.get("type") or "").lower() if row is not None else ""
        stance_cost_mult = (
            2.0
            if pre_stance in ("strength", "strength2")
            else 0.5
            if pre_stance == "preservation"
            else 0.25
            if pre_stance == "preservation2"
            else 0.0
            if pre_stance == "leisure"
            else 1.0
        )
        if dsl_cost:
            m_cost = re.match(r"^([a-zA-Z]+)-=(\d+)$", dsl_cost)
            if m_cost:
                cvar, camt = m_cost.group(1), int(m_cost.group(2))
                if cvar in ("cost", "stamina"):
                    if camt > 0 and int(self.buffs.get("nullifyCostCards", 0) or 0) > 0:
                        eff = 0
                        self.buffs["nullifyCostCards"] = max(0, int(self.buffs["nullifyCostCards"]) - 1)
                    elif (
                        camt > 0
                        and card_type == "active"
                        and int(self.buffs.get("nullifyCostActiveCards", 0) or 0) > 0
                    ):
                        eff = 0
                        self.buffs["nullifyCostActiveCards"] = max(0, int(self.buffs["nullifyCostActiveCards"]) - 1)
                    else:
                        eff_float = float(camt) * stance_cost_mult
                        if int(self.buffs.get("halfCostTurns", 0) or 0) > 0:
                            eff_float *= 0.5
                        if int(self.buffs.get("doubleCostTurns", 0) or 0) > 0:
                            eff_float *= 2.0
                        eff = ceil_int(eff_float)
                        eff = max(
                            0,
                            eff
                            - int(self.buffs.get("costReduction", 0) or 0)
                            + int(self.buffs.get("costIncrease", 0) or 0),
                        )
                    if cvar == "cost":
                        shield_used = min(self.genki, eff)
                        hp_used = max(0, eff - self.genki)
                        self.genki = max(0, self.genki - shield_used)
                        if hp_used > 0:
                            self.stamina = max(1, self.stamina - hp_used)
                    else:
                        if eff > 0:
                            self.stamina = max(1, self.stamina - eff)
                elif cvar in (
                    "motivation",
                    "goodImpressionTurns",
                    "goodConditionTurns",
                    "perfectConditionTurns",
                    "concentration",
                    "fullPowerCharge",
                ):
                    dbc_v = int(self.buffs.get("doubleBuffCostTurns", 0) or 0)
                    if dbc_v > 0:
                        eff_camt = (camt + dbc_v) if (cvar == "fullPowerCharge" or self.plan == "anomaly") else (camt * 2)
                    else:
                        eff_camt = camt
                    self.buffs[cvar] = max(0, int(self.buffs.get(cvar, 0) or 0) - eff_camt)
        if pre_stance == "strength2":
            self.stamina = max(0, self.stamina - 1)

        parsed_eff: Optional[Dict[str, Any]] = None
        if row is not None and (dsl_actions or "") == (row.get("dsl_actions") or ""):
            raw_pe = row.get("parsed_effects")
            if isinstance(raw_pe, dict):
                parsed_eff = raw_pe
            elif isinstance(raw_pe, str) and raw_pe.strip().startswith("{"):
                try:
                    parsed_eff = json.loads(raw_pe)
                except Exception:
                    parsed_eff = None

        if custom_meta.get("grant_extra_use_now"):
            self._record_zone_event("触发《やる気は満点》メモリー効果：首次打出免费再动(+1使用次数)")
        else:
            imm_uses = self._immediate_card_uses_gain(
                dsl_actions or "",
                parsed_effects=parsed_eff,
                stamina=self.stamina,
                genki=self.genki,
                buffs=self.buffs,
                exhaust_n=len(self.battle_exhaust_pile),
            )
            if imm_uses <= 0:
                self.card_uses_remaining = max(0, self.card_uses_remaining - 1)
            elif imm_uses > 1:
                self.card_uses_remaining = max(0, self.card_uses_remaining - 1 + imm_uses)

        # Apply instant action effects in sequence (top-level clauses & countCards[removed] bonuses)
        mot_now = int(self.buffs.get("motivation", 0) or 0)
        mot_mult = 1.0
        exhaust_n_now = len(self.battle_exhaust_pile)
        cards_used_before = len(self.cards_played_history)
        direct_gi_increases = 0

        def _add_good_impression(base_amt: int) -> None:
            nonlocal direct_gi_increases
            if base_amt <= 0:
                return
            mult = 1.0
            if self.good_impression_gain_buff_turns > 0 and self.good_impression_gain_buff > 0.0:
                mult += self.good_impression_gain_buff
            gain = ceil_int(base_amt * mult)
            self.buffs["goodImpressionTurns"] = int(self.buffs.get("goodImpressionTurns", 0) or 0) + max(base_amt, gain)
            direct_gi_increases += 1

        def _add_genki(base_g: int) -> None:
            if int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                g_gain = base_g + ceil_int(max(0, mot_now) * mot_mult)
                self.genki += g_gain
                if g_gain > 0:
                    self._last_card_zeroed_genki = False

        for raw_clause in _split_top_level_dsl_clauses(dsl_actions or ""):
            clause = re.sub(r"^@[a-zA-Z0-9_]+\s+", "", raw_clause).strip()
            m_rem_gi = re.match(r"^if:countCards\[removed\]>=(\d+)\s*\{\s*goodImpressionTurns\+=(\d+)\s*\}$", clause)
            if m_rem_gi:
                if exhaust_n_now >= int(m_rem_gi.group(1)):
                    _add_good_impression(int(m_rem_gi.group(2)))
                continue
            m_mot_gi_mul = re.match(
                r"^if:motivation<=(\d+)\s*\{\s*goodImpressionTurns\*=([\d\.]+)\s*\}$",
                clause,
            )
            if m_mot_gi_mul:
                if mot_now <= int(m_mot_gi_mul.group(1)):
                    cur_gi = int(self.buffs.get("goodImpressionTurns", 0) or 0)
                    self.buffs["goodImpressionTurns"] = ceil_int(cur_gi * float(m_mot_gi_mul.group(2)))
                continue
            m_mot_genki = re.match(r"^if:motivation>=(\d+)\s*\{\s*genki\+=(\d+)\s*\}$", clause)
            if m_mot_genki:
                if mot_now >= int(m_mot_genki.group(1)):
                    _add_genki(int(m_mot_genki.group(2)))
                continue
            m_mot_mot = re.match(r"^if:motivation>=(\d+)\s*\{\s*motivation\+=(\d+)\s*\}$", clause)
            if m_mot_mot:
                if mot_now >= int(m_mot_mot.group(1)):
                    mot_now += int(m_mot_mot.group(2))
                    self.buffs["motivation"] = mot_now
                continue
            if clause.startswith("at:") or "{" in clause:
                continue
            m_mmult = re.match(r"^motivationMultiplier=([\d\.]+)$", clause)
            if m_mmult:
                mot_mult = float(m_mmult.group(1))
            elif re.match(r"^genki=0\b", clause):
                self.genki = 0
                self._last_card_zeroed_genki = True
            elif re.match(r"^genki/=2\b", clause):
                self.genki = ceil_int(self.genki / 2.0)
            elif re.match(r"^genki\*=([\d\.]+)$", clause):
                fac_g = float(re.match(r"^genki\*=([\d\.]+)$", clause).group(1))
                self.genki = ceil_int(self.genki * fac_g)
            elif re.match(r"^genki\+=(\d+)\+cardsUsed\*(\d+)$", clause):
                m_gcu = re.match(r"^genki\+=(\d+)\+cardsUsed\*(\d+)$", clause)
                _add_genki(int(m_gcu.group(1)) + cards_used_before * int(m_gcu.group(2)))
            elif re.match(r"^genki\+=(\d+)$", clause):
                _add_genki(int(re.match(r"^genki\+=(\d+)$", clause).group(1)))
            elif re.match(r"^fixedGenki\+=(\d+)$", clause):
                fg_gain = int(re.match(r"^fixedGenki\+=(\d+)$", clause).group(1))
                self.genki += fg_gain
                if fg_gain > 0:
                    self._last_card_zeroed_genki = False
            elif re.match(r"^motivation\*=([\d\.]+)$", clause):
                fac_m = float(re.match(r"^motivation\*=([\d\.]+)$", clause).group(1))
                mot_now = ceil_int(max(0, mot_now) * fac_m)
                self.buffs["motivation"] = mot_now
            elif re.match(r"^motivation\+=(\d+)$", clause):
                base_m = int(re.match(r"^motivation\+=(\d+)$", clause).group(1))
                m_mult = 1.0 + (self.motivation_gain_buff if self.motivation_gain_buff_turns > 0 else 0.0)
                mot_now += ceil_int(base_m * m_mult)
                self.buffs["motivation"] = mot_now
            elif re.match(r"^concentration\+=goodConditionTurns\b", clause):
                cur_c = int(self.buffs.get("concentration", 0) or 0)
                cur_gc = int(self.buffs.get("goodConditionTurns", 0) or 0)
                self.buffs["concentration"] = cur_c + max(0, cur_gc)
            elif re.match(r"^concentration\*=([\d\.]+)", clause):
                cur_c = int(self.buffs.get("concentration", 0) or 0)
                fac_c = float(re.match(r"^concentration\*=([\d\.]+)", clause).group(1))
                self.buffs["concentration"] = ceil_int(cur_c * fac_c)
            elif re.match(r"^concentration\+=(\d+)", clause):
                self.buffs["concentration"] = int(self.buffs.get("concentration", 0) or 0) + int(
                    re.match(r"^concentration\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^goodConditionTurns=0\b", clause):
                self.buffs["goodConditionTurns"] = 0
            elif re.match(r"^goodConditionTurns\+=(\d+)", clause):
                self.buffs["goodConditionTurns"] = int(self.buffs.get("goodConditionTurns", 0) or 0) + int(
                    re.match(r"^goodConditionTurns\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^perfectConditionTurns\+=(\d+)", clause):
                self.buffs["perfectConditionTurns"] = int(self.buffs.get("perfectConditionTurns", 0) or 0) + int(
                    re.match(r"^perfectConditionTurns\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^goodImpressionTurns\+=(\d+)\*countCards\[([^\]]+)\]$", clause):
                m_gicc = re.match(r"^goodImpressionTurns\+=(\d+)\*countCards\[([^\]]+)\]$", clause)
                per_card_gi = int(m_gicc.group(1))
                pool_expr = m_gicc.group(2)
                cnt_cards = 0
                if "deck" in pool_expr:
                    cnt_cards += len(self.battle_draw_pile)
                if "discarded" in pool_expr:
                    cnt_cards += len(self.battle_discard_pile)
                if "removed" in pool_expr and "!removed" not in pool_expr:
                    cnt_cards += len(self.battle_exhaust_pile)
                if cnt_cards > 0:
                    _add_good_impression(per_card_gi * cnt_cards)
            elif re.match(r"^goodImpressionTurns\+=(\d+)$", clause):
                _add_good_impression(int(re.match(r"^goodImpressionTurns\+=(\d+)$", clause).group(1)))
            elif re.match(r"^goodImpressionTurns\*=([\d\.]+)", clause):
                cur_gi = int(self.buffs.get("goodImpressionTurns", 0) or 0)
                fac_gi = float(re.match(r"^goodImpressionTurns\*=([\d\.]+)", clause).group(1))
                self.buffs["goodImpressionTurns"] = ceil_int(cur_gi * fac_gi)
            elif re.match(r"^setGoodImpressionTurnsEffectBuff\(([\d\.]+)", clause):
                b_val = float(re.match(r"^setGoodImpressionTurnsEffectBuff\(([\d\.]+)", clause).group(1))
                self.good_impression_effect_buff += b_val
            elif re.match(r"^setGoodImpressionTurnsBuff\(([\d\.]+)(?:,(\d+))?\)", clause):
                m_gib = re.match(r"^setGoodImpressionTurnsBuff\(([\d\.]+)(?:,(\d+))?\)", clause)
                self.good_impression_gain_buff += float(m_gib.group(1))
                dur_gib = int(m_gib.group(2)) if m_gib.group(2) else 99
                self.good_impression_gain_buff_turns = max(self.good_impression_gain_buff_turns, dur_gib)
            elif re.match(r"^setMotivationBuff\(([\d\.]+)(?:,\s*(\d+))?\)", clause):
                m_mb = re.match(r"^setMotivationBuff\(([\d\.]+)(?:,\s*(\d+))?\)", clause)
                self.motivation_gain_buff += float(m_mb.group(1))
                dur_mb = int(m_mb.group(2)) if m_mb.group(2) else 99
                self.motivation_gain_buff_turns = max(self.motivation_gain_buff_turns, dur_mb)
            elif re.match(r"^setScoreDebuff\(([\d\.]+)(?:,\s*(\d+))?\)", clause):
                if int(self.buffs.get("nullifyDebuff", 0) or 0) > 0:
                    self.buffs["nullifyDebuff"] = max(0, int(self.buffs["nullifyDebuff"]) - 1)
                else:
                    m_sd = re.match(r"^setScoreDebuff\(([\d\.]+)(?:,\s*(\d+))?\)", clause)
                    self.score_debuff += float(m_sd.group(1))
                    dur_sd = int(m_sd.group(2)) if m_sd.group(2) else 99
                    self.score_debuff_turns = max(self.score_debuff_turns, dur_sd)
            elif re.match(r"^prideTurns\+=(\d+)", clause):
                self.buffs["prideTurns"] = int(self.buffs.get("prideTurns", 0) or 0) + int(
                    re.match(r"^prideTurns\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^costReduction\+=(\d+)", clause):
                self.buffs["costReduction"] = int(self.buffs.get("costReduction", 0) or 0) + int(
                    re.match(r"^costReduction\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^costIncrease\+=(\d+)", clause):
                self.buffs["costIncrease"] = int(self.buffs.get("costIncrease", 0) or 0) + int(
                    re.match(r"^costIncrease\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^nullifyDebuff\+=(\d+)", clause):
                self.buffs["nullifyDebuff"] = int(self.buffs.get("nullifyDebuff", 0) or 0) + int(
                    re.match(r"^nullifyDebuff\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^removeDebuffs\((\d+)\)", clause):
                rem_n = int(re.match(r"^removeDebuffs\((\d+)\)", clause).group(1))
                for dk in ("uneaseTurns", "doubleCostTurns", "doubleBuffCostTurns", "nullifyGenkiTurns"):
                    if rem_n <= 0:
                        break
                    if int(self.buffs.get(dk, 0) or 0) > 0:
                        self.buffs[dk] = 0
                        rem_n -= 1
            elif re.match(r"^halfCostTurns\+=(\d+)", clause):
                self.buffs["halfCostTurns"] = int(self.buffs.get("halfCostTurns", 0) or 0) + int(
                    re.match(r"^halfCostTurns\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^doubleCostTurns\+=(\d+)", clause):
                if int(self.buffs.get("nullifyDebuff", 0) or 0) > 0:
                    self.buffs["nullifyDebuff"] = max(0, int(self.buffs["nullifyDebuff"]) - 1)
                else:
                    self.buffs["doubleCostTurns"] = int(self.buffs.get("doubleCostTurns", 0) or 0) + int(
                        re.match(r"^doubleCostTurns\+=(\d+)", clause).group(1)
                    )
            elif re.match(r"^doubleBuffCostTurns\+=(\d+)", clause):
                if int(self.buffs.get("nullifyDebuff", 0) or 0) > 0:
                    self.buffs["nullifyDebuff"] = max(0, int(self.buffs["nullifyDebuff"]) - 1)
                else:
                    self.buffs["doubleBuffCostTurns"] = int(self.buffs.get("doubleBuffCostTurns", 0) or 0) + int(
                        re.match(r"^doubleBuffCostTurns\+=(\d+)", clause).group(1)
                    )
            elif re.match(r"^nullifyGenkiTurns\+=(\d+)", clause):
                if int(self.buffs.get("nullifyDebuff", 0) or 0) > 0:
                    self.buffs["nullifyDebuff"] = max(0, int(self.buffs["nullifyDebuff"]) - 1)
                else:
                    self.buffs["nullifyGenkiTurns"] = int(self.buffs.get("nullifyGenkiTurns", 0) or 0) + int(
                        re.match(r"^nullifyGenkiTurns\+=(\d+)", clause).group(1)
                    )
            elif re.match(r"^uneaseTurns\+=(\d+)", clause):
                if int(self.buffs.get("nullifyDebuff", 0) or 0) > 0:
                    self.buffs["nullifyDebuff"] = max(0, int(self.buffs["nullifyDebuff"]) - 1)
                else:
                    self.buffs["uneaseTurns"] = int(self.buffs.get("uneaseTurns", 0) or 0) + int(
                        re.match(r"^uneaseTurns\+=(\d+)", clause).group(1)
                    )
            elif re.match(r"^nullifyCostCards\+=(\d+)", clause):
                self.buffs["nullifyCostCards"] = int(self.buffs.get("nullifyCostCards", 0) or 0) + int(
                    re.match(r"^nullifyCostCards\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^nullifyCostActiveCards\+=(\d+)", clause):
                self.buffs["nullifyCostActiveCards"] = int(self.buffs.get("nullifyCostActiveCards", 0) or 0) + int(
                    re.match(r"^nullifyCostActiveCards\+=(\d+)", clause).group(1)
                )
            elif re.match(r"^turnsRemaining\+=(\d+)", clause):
                self.turns_remaining += int(re.match(r"^turnsRemaining\+=(\d+)", clause).group(1))
            elif re.match(r"^removeRandom\[([^\]]+)\](?:\((\d+)\))?$", clause):
                m_rt = re.match(r"^removeRandom\[([^\]]+)\](?:\((\d+)\))?$", clause)
                if m_rt and "trouble" in m_rt.group(1).lower():
                    rem_cnt = int(m_rt.group(2)) if m_rt.group(2) else 1
                    piles_to_check: List[List[int]] = [self.battle_draw_pile, self.battle_discard_pile]
                    if "hand" in m_rt.group(1).lower():
                        piles_to_check.insert(0, self.battle_hand)
                    for _ in range(rem_cnt):
                        exiled_t: Optional[int] = None
                        for zone_pile in piles_to_check:
                            exiled_t = self._remove_one_card(zone_pile, 23, base_id=23, db=db)
                            if exiled_t is None and db is not None:
                                for z_idx, z_cid in enumerate(zone_pile):
                                    z_row = db.get_card_by_id(z_cid)
                                    if z_row and str(z_row.get("type") or "").lower() == "trouble":
                                        exiled_t = zone_pile.pop(z_idx)
                                        break
                            if exiled_t is not None:
                                break
                        if exiled_t is not None:
                            self.battle_exhaust_pile.append(exiled_t)
                            ex_fam = self._family_id(exiled_t, base_id=23 if exiled_t == 23 else None, db=db)
                            self.battle_exhausted_counts[ex_fam] = self.battle_exhausted_counts.get(ex_fam, 0) + 1
                            tot_t = self._total_battle_copies(exiled_t, base_id=ex_fam, db=db) if self.produce_deck else 1
                            if not self.produce_deck or self.battle_exhausted_counts[ex_fam] >= max(1, tot_t):
                                self.used_limit_cards.add(exiled_t)
                            exhaust_n_now = len(self.battle_exhaust_pile)
                            self._record_zone_event(
                                f"触发移除干扰牌效果：将{self._card_label(exiled_t, db=db)}移动至【除外】"
                            )
            elif re.match(r"^fixedStamina\+=(\d+)", clause):
                self.stamina = min(self.max_stamina, self.stamina + int(re.match(r"^fixedStamina\+=(\d+)", clause).group(1)))
            elif re.match(r"^fixedStamina-=(\d+)", clause):
                self.stamina = max(1, self.stamina - int(re.match(r"^fixedStamina-=(\d+)", clause).group(1)))
            elif re.match(r"^fullPowerCharge\+=(\d+)$", clause):
                fp_gain = int(re.match(r"^fullPowerCharge\+=(\d+)$", clause).group(1))
                self.buffs["fullPowerCharge"] = int(self.buffs.get("fullPowerCharge", 0) or 0) + fp_gain
                self.cumulative_full_power_charge += fp_gain
            elif re.match(r"^setStance\(([a-zA-Z0-9_]+)\)$", clause):
                st_arg = re.match(r"^setStance\(([a-zA-Z0-9_]+)\)$", clause).group(1)
                self._apply_stance_transition(st_arg, from_observation=False)
            elif re.match(r"^enthusiasm\+=(\d+)$", clause):
                ent_g = int(re.match(r"^enthusiasm\+=(\d+)$", clause).group(1))
                self.buffs["enthusiasm"] = int(self.buffs.get("enthusiasm", 0) or 0) + ent_g
            elif re.match(r"^lockStanceTurns\+=(\d+)$", clause):
                ls_g = int(re.match(r"^lockStanceTurns\+=(\d+)$", clause).group(1))
                self.buffs["lockStanceTurns"] = int(self.buffs.get("lockStanceTurns", 0) or 0) + ls_g

        if direct_gi_increases > 0 and any(eid in (919, 920) for eid in self.battle_exhaust_pile):
            for _ in range(direct_gi_increases):
                self.signature_gi_recast_counter += 1
                if (
                    self.signature_gi_recast_counter % 3 == 0
                    and self.signature_gi_recasts_remaining > 0
                    and not self.signature_gi_recast_used_turn
                ):
                    self.signature_gi_recasts_remaining -= 1
                    self.signature_gi_recast_used_turn = True
                    self.good_impression_effect_buff += 0.5
                    recast_g = 4 if 920 in self.battle_exhaust_pile else 3
                    if int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                        self.genki += recast_g + max(0, mot_now)
                    self._record_zone_event("触发《ありのままのわたし》【再演】：免费再放(好印象强化+50%)")

        if self.genki != shield_before or self.stamina != hp_before or "genki" in (dsl_actions or "") or dsl_cost:
            cname = (row.get("name") if row else None) or f"#{card_id}"
            self._record_shield_event(
                f"打出《{cname}》: 盾 {shield_before}->{self.genki}, 血 {hp_before}->{self.stamina}"
            )

        self.cards_played_history.append(
            {
                "turn": self.turn,
                "card_id": card_id,
                "base_id": base_id,
                "limit_count": limit_count,
            }
        )

    def record_drink_use(
        self,
        drink_id: int,
        dsl_actions: str = "",
        db: Optional[Any] = None,
    ) -> None:
        """Records drink consumption in the current stage, including exchangeHand discards and shield/HP buffs."""
        self.drinks_used_history.append(drink_id)
        dsl = dsl_actions or ""
        d_row = db.get_drink_by_id(drink_id) if db is not None else None
        if not dsl and d_row:
            dsl = d_row.get("dsl_actions") or ""
        rand_hand_adds = len(re.findall(r"\baddRandomUpgraded(?:SSR)?CardToHand\b", strip_phased_dsl_blocks(dsl)))
        if rand_hand_adds == 0 and not dsl.strip() and drink_id == 19:
            rand_hand_adds = 1
        if rand_hand_adds > 0:
            self.battle_pending_random_hand_cards += rand_hand_adds
        shield_before = self.genki
        hp_before = self.stamina
        for clause in _split_top_level_dsl_clauses(dsl):
            if clause.startswith("at:") or "{" in clause:
                continue
            m_fg = re.match(r"^fixedGenki\+=(\d+)", clause)
            if m_fg:
                fg_v = int(m_fg.group(1))
                self.genki += fg_v
                if fg_v > 0:
                    self._last_card_zeroed_genki = False
                continue
            m_g = re.match(r"^genki\+=(\d+)", clause)
            if m_g:
                if int(self.buffs.get("nullifyGenkiTurns", 0) or 0) <= 0:
                    g_v = int(m_g.group(1))
                    self.genki += g_v
                    if g_v > 0:
                        self._last_card_zeroed_genki = False
                continue
            m_m = re.match(r"^motivation\+=(\d+)", clause)
            if m_m:
                self.buffs["motivation"] = int(self.buffs.get("motivation", 0) or 0) + int(m_m.group(1))
                continue
            m_c = re.match(r"^concentration\+=(\d+)", clause)
            if m_c:
                self.buffs["concentration"] = int(self.buffs.get("concentration", 0) or 0) + int(m_c.group(1))
                continue
            m_gc = re.match(r"^goodConditionTurns\+=(\d+)", clause)
            if m_gc:
                self.buffs["goodConditionTurns"] = int(self.buffs.get("goodConditionTurns", 0) or 0) + int(m_gc.group(1))
                continue
            m_pc = re.match(r"^perfectConditionTurns\+=(\d+)", clause)
            if m_pc:
                self.buffs["perfectConditionTurns"] = int(self.buffs.get("perfectConditionTurns", 0) or 0) + int(m_pc.group(1))
                continue
            m_gi = re.match(r"^goodImpressionTurns\+=(\d+)", clause)
            if m_gi:
                base_gi = int(m_gi.group(1))
                mult = 1.0
                if self.good_impression_gain_buff_turns > 0 and self.good_impression_gain_buff > 0.0:
                    mult += self.good_impression_gain_buff
                gain = ceil_int(base_gi * mult)
                self.buffs["goodImpressionTurns"] = int(self.buffs.get("goodImpressionTurns", 0) or 0) + max(base_gi, gain)
                continue
            m_nc = re.match(r"^nullifyCostCards\+=(\d+)", clause)
            if m_nc:
                self.buffs["nullifyCostCards"] = int(self.buffs.get("nullifyCostCards", 0) or 0) + int(m_nc.group(1))
                continue
            m_nca = re.match(r"^nullifyCostActiveCards\+=(\d+)", clause)
            if m_nca:
                self.buffs["nullifyCostActiveCards"] = int(self.buffs.get("nullifyCostActiveCards", 0) or 0) + int(m_nca.group(1))
                continue
            m_dc = re.match(r"^doubleCostTurns\+=(\d+)", clause)
            if m_dc:
                self.buffs["doubleCostTurns"] = int(self.buffs.get("doubleCostTurns", 0) or 0) + int(m_dc.group(1))
                continue
            m_dbc = re.match(r"^doubleBuffCostTurns\+=(\d+)", clause)
            if m_dbc:
                self.buffs["doubleBuffCostTurns"] = int(self.buffs.get("doubleBuffCostTurns", 0) or 0) + int(m_dbc.group(1))
                continue
            m_ng = re.match(r"^nullifyGenkiTurns\+=(\d+)", clause)
            if m_ng:
                self.buffs["nullifyGenkiTurns"] = int(self.buffs.get("nullifyGenkiTurns", 0) or 0) + int(m_ng.group(1))
                continue
            m_hc = re.match(r"^halfCostTurns\+=(\d+)", clause)
            if m_hc:
                self.buffs["halfCostTurns"] = int(self.buffs.get("halfCostTurns", 0) or 0) + int(m_hc.group(1))
                continue
            m_s = re.match(r"^fixedStamina\+=(\d+)", clause)
            if m_s:
                self.stamina = min(self.max_stamina, self.stamina + int(m_s.group(1)))
                continue
            m_s_sub = re.match(r"^fixedStamina-=(\d+)", clause)
            if m_s_sub:
                self.stamina = max(1, self.stamina - int(m_s_sub.group(1)))
                continue
            m_fpc = re.match(r"^fullPowerCharge\+=(\d+)$", clause)
            if m_fpc:
                fp_g = int(m_fpc.group(1))
                self.buffs["fullPowerCharge"] = int(self.buffs.get("fullPowerCharge", 0) or 0) + fp_g
                self.cumulative_full_power_charge += fp_g
                continue
            m_st = re.match(r"^setStance\(([a-zA-Z0-9_]+)\)$", clause)
            if m_st:
                self._apply_stance_transition(m_st.group(1), from_observation=False)
                continue
            m_ent = re.match(r"^enthusiasm\+=(\d+)$", clause)
            if m_ent:
                self.buffs["enthusiasm"] = int(self.buffs.get("enthusiasm", 0) or 0) + int(m_ent.group(1))
                continue
            m_ls = re.match(r"^lockStanceTurns\+=(\d+)$", clause)
            if m_ls:
                self.buffs["lockStanceTurns"] = int(self.buffs.get("lockStanceTurns", 0) or 0) + int(m_ls.group(1))
        if self.genki != shield_before or self.stamina != hp_before:
            dname = (d_row.get("name") if d_row else None) or f"#{drink_id}"
            self._record_shield_event(f"喝《{dname}》: 盾 {shield_before}->{self.genki}, 血 {hp_before}->{self.stamina}")
        if "exchangehand" in dsl.lower():
            self.end_current_turn_hand(db=db, reason="使用换牌饮料，原手牌弃置")

    def start_new_battle(self, db: Optional[Any] = None) -> None:
        """Resets battle-local state for a new stage and places produce_deck into Draw Pile."""
        self.sanitize_produce_deck(db=db)
        self.used_limit_cards.clear()
        self.battle_played_counts.clear()
        self.battle_exhausted_counts.clear()
        self.battle_generated_cards.clear()
        self.battle_pending_random_hand_cards = 0
        self.pending_top_deck.clear()
        self.cards_played_history.clear()
        self.drinks_used_history.clear()
        self.signature_genki_trigger_active = False
        self.signature_genki_counter = 0
        self.good_impression_effect_buff = 0.0
        self.good_impression_gain_buff = 0.0
        self.good_impression_gain_buff_turns = 0
        self.motivation_gain_buff = 0.0
        self.motivation_gain_buff_turns = 0
        self.score_debuff = 0.0
        self.score_debuff_turns = 0
        self.signature_gi_recast_counter = 0
        self.signature_gi_recasts_remaining = 2
        self.signature_gi_recast_used_turn = False
        self.in_battle = True
        self.turn = 1
        self.turns_remaining = 10
        self.card_uses_remaining = 1
        self.genki = 0
        self._last_card_zeroed_genki = False
        self.stance = "none"
        self.full_power_times = 0
        self.preservation_times = 0
        self.strength_times = 0
        self.cumulative_full_power_charge = 0
        self.shield_history.clear()

        self.battle_hand.clear()
        self.battle_draw_pile = list(self.produce_deck)
        self.battle_discard_pile.clear()
        self.battle_exhaust_pile.clear()
        self.battle_reshuffle_count = 0
        self.battle_zone_events.clear()
        self._battle_tracked_turn = None
        self._battle_tracked_turns_remaining = None
        self._battle_observed_unupgraded_ids.clear()
        if self.battle_draw_pile:
            self._record_zone_event(
                f"【课程/考试开局建库】整局卡库 {len(self.battle_draw_pile)} 张全部置入【牌堆】，弃牌/除外区为空"
            )

    def start_new_turn(self, turns_remaining: int, db: Optional[Any] = None) -> None:
        """Advances the turn counter, discards unplayed hand cards, and resets per-turn card usage."""
        self.end_current_turn_hand(db=db, reason="回合推进，未打出手牌")
        self.turn += 1
        self.turns_remaining = turns_remaining
        self.card_uses_remaining = 1
        self.signature_gi_recast_used_turn = False
        self.buffs.pop("enthusiasm", None)
        self._decrement_turn_buffs()
        if self.stance == "fullPower":
            self._apply_stance_transition("none", from_observation=False)
        if (
            int(self.buffs.get("fullPowerCharge", 0) or 0) >= 10
            and int(self.buffs.get("lockStanceTurns", 0) or 0) <= 0
        ):
            self.buffs["fullPowerCharge"] = max(0, int(self.buffs.get("fullPowerCharge", 0) or 0) - 10)
            self._apply_stance_transition("fullPower", from_observation=False)

    def reconcile_live_battle_state(self, obs: ScreenObservation, db: Optional[Any] = None) -> None:
        """Backstop transient OCR dropouts in live battle frames using backend shield/motivation/goodImpression ledger."""
        if getattr(obs, "p_points", 0) > 0 or obs.scene_type == "shop":
            self.p_points = int(getattr(obs, "p_points", 0) or 0)
        if obs.scene_type != "battle_turn":
            return
        # Canonicalize battle hand cards whose '+' upgrade badge flickered off in OCR
        # when produce_deck exclusively owns the upgraded copy of that card family.
        if db is not None and obs.cards and self.produce_deck:
            owned_ids = {int(x) for x in self.produce_deck if int(x or 0) > 0}
            for c in obs.cards:
                cid_c = int(getattr(c, "card_id", 0) or 0)
                if cid_c <= 0 or cid_c in owned_ids:
                    continue
                crow = db.get_card_by_id(cid_c)
                if crow and not crow.get("upgraded") and crow.get("upgraded_id"):
                    up_id = int(crow["upgraded_id"])
                    if up_id in owned_ids:
                        up_row = db.get_card_by_id(up_id)
                        if up_row:
                            c.card_id = up_id
                            c.name = str(up_row.get("name") or c.name)
                            c.upgraded = True
                            c.dsl_summary = str(up_row.get("description") or c.dsl_summary)
        if obs.genki > 0:
            obs_g = int(obs.genki)
            prev_g = int(self.genki or 0)
            is_trunc_drop = (
                (not self._last_card_zeroed_genki)
                and prev_g >= 20
                and obs_g < prev_g
                and (
                    obs_g < min(prev_g - 45, int(prev_g * 0.65))
                    or (str(prev_g).startswith(str(obs_g)) and obs_g < min(prev_g - 8, int(prev_g * 0.65)))
                )
            )
            if is_trunc_drop:
                obs.genki = prev_g
            else:
                self.genki = obs_g
            self._last_card_zeroed_genki = False
        elif self._last_card_zeroed_genki:
            self.genki = 0
            obs.genki = 0
        elif self.genki > 0:
            obs.genki = int(self.genki)

        # Guard 3-digit motivation / goodImpressionTurns against single-frame label-overlap truncation (e.g. 107 -> 1, 117 -> 12).
        for bk, max_legit_drop in (("motivation", 8), ("goodImpressionTurns", 5)):
            prev_b = int(self.buffs.get(bk, 0) or 0)
            if bk in obs.buffs and obs.buffs[bk] is not None:
                obs_b = max(0, int(obs.buffs[bk]))
                if (
                    prev_b >= 15
                    and obs_b < prev_b
                    and (
                        obs_b < prev_b - max_legit_drop
                        or (obs_b > 0 and str(prev_b).startswith(str(obs_b)) and obs_b < prev_b - 6)
                    )
                ):
                    obs.buffs[bk] = prev_b
                else:
                    self.buffs[bk] = obs_b
            elif prev_b > 0:
                obs.buffs[bk] = prev_b

        if self.p_idol_id == 163:
            prev_gi = int(self.buffs.get("goodImpressionTurns", 0) or 0)
            obs_gi = int(obs.buffs.get("goodImpressionTurns", 0) or 0)
            obs_mot = int(obs.buffs.get("motivation", 0) or 0)
            if prev_gi >= 20 and obs_gi == 0 and obs_mot >= prev_gi - 3:
                obs.buffs["goodImpressionTurns"] = obs_mot
                prev_mot = int(self.buffs.get("motivation", 0) or 0)
                if prev_mot > 0:
                    obs.buffs["motivation"] = prev_mot
                else:
                    obs.buffs.pop("motivation", None)

        for bk in (
            "motivation",
            "goodImpressionTurns",
            "concentration",
            "goodConditionTurns",
            "perfectConditionTurns",
            "halfCostTurns",
            "doubleCostTurns",
            "doubleBuffCostTurns",
            "nullifyGenkiTurns",
            "uneaseTurns",
            "nullifyDebuff",
            "nullifyCostCards",
            "nullifyCostActiveCards",
            "costReduction",
            "costIncrease",
            "prideTurns",
            "lockStanceTurns",
        ):
            val = int(obs.buffs.get(bk, 0) or 0)
            if val > 0:
                self.buffs[bk] = val
            elif int(self.buffs.get(bk, 0) or 0) > 0:
                obs.buffs[bk] = int(self.buffs[bk])

        self._reconcile_anomaly_obs(obs)

    def _reconcile_anomaly_obs(self, obs: ScreenObservation) -> None:
        """Synchronize Anomaly stance and fullPowerCharge / cumulative counter from a battle observation."""
        if obs.scene_type != "battle_turn":
            return
        prev_stance = self.stance
        prev_fp = int(self.buffs.get("fullPowerCharge", 0) or 0)
        obs_stance = getattr(obs, "stance", None)
        if isinstance(obs_stance, str) and obs_stance in _KNOWN_ANOMALY_STANCES:
            self._apply_stance_transition(obs_stance, from_observation=True)
        elif (
            obs_stance is None
            and str(obs.plan or self.plan or "").strip().lower() == "anomaly"
            and self.stance != "none"
        ):
            obs.stance = self.stance
        if "fullPowerCharge" in obs.buffs and obs.buffs["fullPowerCharge"] is not None:
            obs_fp = max(0, int(obs.buffs["fullPowerCharge"]))
            expected_fp = (
                max(0, prev_fp - 10)
                if (prev_stance != "fullPower" and self.stance == "fullPower")
                else prev_fp
            )
            if obs_fp > expected_fp:
                self.cumulative_full_power_charge += obs_fp - expected_fp
            self.buffs["fullPowerCharge"] = obs_fp
        cur_fp = int(self.buffs.get("fullPowerCharge", 0) or 0)
        self.cumulative_full_power_charge = max(
            int(self.cumulative_full_power_charge or 0),
            int(self.full_power_times or 0) * 10 + cur_fp,
        )

    def get_shield_prompt_summary(self) -> str:
        """Format live backend Shield (盾/元气), HP, Good Impression, Motivation, Exhaust count and ledger."""
        mot = int(self.buffs.get("motivation", 0) or 0)
        gi = int(self.buffs.get("goodImpressionTurns", 0) or 0)
        half_t = int(self.buffs.get("halfCostTurns", 0) or 0)
        pride_t = int(self.buffs.get("prideTurns", 0) or 0)
        cr_v = int(self.buffs.get("costReduction", 0) or 0)
        dbc_t = int(self.buffs.get("doubleBuffCostTurns", 0) or 0)
        ng_t = int(self.buffs.get("nullifyGenkiTurns", 0) or 0)
        un_t = int(self.buffs.get("uneaseTurns", 0) or 0)
        ex_n = len(self.battle_exhaust_pile)
        gi_buff_pct = int(round(self.good_impression_effect_buff * 100))
        gi_extra = f"(强化+{gi_buff_pct}%)" if gi_buff_pct > 0 else ""
        pride_seg = f" | 👑プライド: {pride_t}回合" if pride_t > 0 else ""
        cr_seg = f" | 📉减耗: -{cr_v}" if cr_v > 0 else ""
        debuff_segs = ""
        if dbc_t > 0:
            debuff_segs += f" | ⚠️Buff消耗×2:{dbc_t}T"
        if ng_t > 0:
            debuff_segs += f" | 🚫禁元气:{ng_t}T"
        if un_t > 0:
            debuff_segs += f" | 😰不安:{un_t}T"
        base = (
            f"🛡️当前护盾(元気): {self.genki} | ❤️真实体力: {self.stamina}/{self.max_stamina} "
            f"| 👍好印象: {gi}层{gi_extra} | 🔥干劲(やる気): {mot}{pride_seg}{cr_seg}{debuff_segs} | 🚫除外区: {ex_n}张 | 🪶绿血减半: {half_t}回合"
        )
        if self.shield_history:
            return f"{base}\n  - 盾血流水账: " + " | ".join(self.shield_history[-3:])
        return base

    def set_configured_idol_stats(
        self,
        idol_stats: Optional[Dict[str, Any]],
        *,
        p_idol_id: Optional[int] = None,
        db: Optional[Any] = None,
    ) -> None:
        """Store manually entered Vo/Da/Vi stats and derive custom stat priority if it differs from idol default."""
        if not isinstance(idol_stats, dict) or not idol_stats:
            return
        clean: Dict[str, int] = {}
        for k in ("vocal", "dance", "visual"):
            if k in idol_stats and idol_stats[k] is not None:
                try:
                    clean[k] = max(0, min(5000, int(idol_stats[k])))
                except (TypeError, ValueError):
                    pass
        if not clean or max(clean.values(), default=0) <= 0:
            return
        self.configured_idol_stats = dict(clean)
        if max(clean.values(), default=0) > 300 and max((int(v or 0) for v in self.idol_stats.values()), default=0) <= 300:
            self.idol_stats = dict(clean)
        from demo.core.idol_guides import derive_stat_order_from_stats, get_idol_stat_order

        eff_pid = p_idol_id if p_idol_id is not None else self.p_idol_id
        eff_order = derive_stat_order_from_stats(clean, p_idol_id=eff_pid, db=db)
        dflt_order = get_idol_stat_order(eff_pid, db=db)
        self.preferred_stat_order = eff_order if eff_order != dflt_order else None

    def update_observation(self, obs: ScreenObservation) -> None:
        """Synchronizes internal state with perception observation."""
        self.turn = obs.turn
        self.turns_remaining = obs.turns_remaining
        self.stamina = obs.stamina
        self.max_stamina = obs.max_stamina
        self.genki = obs.genki
        if obs.genki > 0:
            self._last_card_zeroed_genki = False
        self.score = obs.score
        if getattr(obs, "p_points", 0) > 0 or obs.scene_type == "shop":
            self.p_points = int(getattr(obs, "p_points", 0) or 0)
        obs_stats = getattr(obs, "idol_stats", None) or {}
        if obs_stats and max((int(v or 0) for v in obs_stats.values()), default=0) > 300:
            self.idol_stats = {str(k): int(v or 0) for k, v in obs_stats.items()}
        self.card_uses_remaining = obs.card_uses_remaining
        self._reconcile_anomaly_obs(obs)
        self.buffs = dict(obs.buffs)
        if obs.plan:
            self.plan = obs.plan.lower()
        if getattr(obs, "scenario_id", None):
            self.scenario_id = str(obs.scenario_id).lower()

    def is_card_exhausted(self, card_id: int, base_id: Optional[int] = None) -> bool:
        """Checks if all known copies of a limit_count=1 card have already been exhausted in this battle."""
        return card_id in self.used_limit_cards or (
            base_id is not None and base_id in self.used_limit_cards
        )

    def _format_zone_card_list(
        self,
        card_ids: List[int],
        db: Optional[Any] = None,
        show_limit_tag: bool = False,
        unplayed_limit_note: bool = False,
    ) -> str:
        if not card_ids:
            return "空"
        counts = Counter(card_ids)
        parts: List[str] = []
        for cid, cnt in counts.items():
            row = db.get_card_by_id(cid) if db is not None else None
            cname = (row.get("name") if row else None) or f"#{cid}"
            is_limit = bool(row and row.get("limit_count") == 1)
            if show_limit_tag:
                suffix = "[限1]" if is_limit else "[可重复]"
            elif unplayed_limit_note and is_limit:
                suffix = "[限1·未打出仍可再用]"
            else:
                suffix = ""
            parts.append(f"《{cname}》{suffix}×{cnt}")
        return "、".join(parts)

    def get_deck_prompt_summary(
        self,
        db: Optional[Any] = None,
        hand_cards: Optional[List[Any]] = None,
    ) -> str:
        """Format full produce_deck + live per-battle 4-zone piles (Hand/Draw/Discard/Exhausted)."""
        if not self.produce_deck:
            return "  - 尚未初始化卡库记录"

        deck_counts = Counter(self.produce_deck)
        active_n, mental_n, trouble_n = 0, 0, 0
        deck_items: List[str] = []
        for cid, cnt in deck_counts.items():
            row = db.get_card_by_id(cid) if db is not None else None
            name = (row.get("name") if row else None) or f"#{cid}"
            ctype = (row.get("type") if row else "active") or "active"
            is_sig = bool(row and row.get("is_signature") == 1)
            is_limit = bool(row and row.get("limit_count") == 1)
            if ctype == "active":
                active_n += cnt
            elif ctype == "mental":
                mental_n += cnt
            else:
                trouble_n += cnt
            role_tag = "[固有⭐]" if is_sig else f"[{ctype[0].upper()}]"
            reuse_tag = "[限1]" if is_limit else "[可重复]"
            deck_items.append(f"《{name}》(#{cid}){role_tag}{reuse_tag}×{cnt}")

        lines = [
            f"  - 整局卡库总计 {len(self.produce_deck)} 张 (主动A:{active_n}张 / 精神M:{mental_n}张 / 干扰:{trouble_n}张): "
            + "、".join(deck_items)
        ]

        if hand_cards is not None:
            self._ensure_battle_zones_initialized(db=db)
            hand_ids = list(self.battle_hand)
            draw_ids = list(self.battle_draw_pile)
            discard_ids = list(self.battle_discard_pile)
            exhaust_ids = list(self.battle_exhaust_pile)

            # Read-only fallback if called directly without prior sync_observed_hand()
            obs_ids = [int(c.card_id) for c in hand_cards if getattr(c, "card_id", None)]
            if not hand_ids and obs_ids:
                hand_ids = obs_ids
                for hcid in obs_ids:
                    hrow = db.get_card_by_id(hcid) if db is not None else None
                    hbase = int(hrow["base_id"]) if (hrow and hrow.get("base_id")) else None
                    self._remove_one_card(draw_ids, hcid, base_id=hbase, db=db)

            hand_txt = self._format_zone_card_list(hand_ids, db=db, show_limit_tag=True)
            draw_txt = self._format_zone_card_list(draw_ids, db=db, show_limit_tag=True)
            discard_txt = self._format_zone_card_list(discard_ids, db=db, unplayed_limit_note=True)
            exhaust_txt = self._format_zone_card_list(exhaust_ids, db=db, show_limit_tag=False)

            reshuffle_note = f" | 本场已触发弃牌→牌堆重洗 {self.battle_reshuffle_count} 次" if self.battle_reshuffle_count > 0 else ""
            if len(draw_ids) == 0:
                draw_hint = "空（⚠️ 下次抽牌将立即把【弃牌】全部洗回【牌堆】）"
            elif len(draw_ids) <= 3:
                draw_hint = f"{draw_txt}（即将见底：只有这 {len(draw_ids)} 张出完后【弃牌】才会洗回【牌堆】）"
            else:
                draw_hint = f"{draw_txt}（{len(draw_ids)}张出完前【弃牌】不会被抽到）"

            lines.append(f"  - 【本场四区牌库实时分布】{reshuffle_note.lstrip(' |')}")
            lines.append(f"    1) 🖐️ 【手牌】({len(hand_ids)}张): {hand_txt}")
            if self.pending_top_deck:
                gen_names = []
                for gid in self.pending_top_deck:
                    grow = db.get_card_by_id(gid) if db is not None else None
                    gen_names.append(f"《{(grow.get('name') if grow else None) or f'#{gid}'}》(#{gid})")
                lines.append("    * ⚡ 【牌库顶待抽生成卡】(下次最先上手): " + "、".join(gen_names))
            lines.append(f"    2) 🎴 【牌堆/待抽】({len(draw_ids)}张): {draw_hint}")
            lines.append(
                f"    3) ♻️ 【弃牌】({len(discard_ids)}张，未打出的手牌 & 已打出可重复牌；等牌堆出完才洗回牌堆): {discard_txt}"
            )
            lines.append(
                f"    4) 🚫 【除外】({len(exhaust_ids)}张，已打出限1牌，本场不可再使用): {exhaust_txt if exhaust_ids else '空'}"
            )

            non_hand_pool = draw_ids + discard_ids
            lines.append(
                "  - 📦 牌库中除手牌外的其余循环/待抽牌: "
                + self._format_zone_card_list(non_hand_pool, db=db)
            )
            if exhaust_ids:
                lines.append("  - 🚫 本局已消耗进除外区(限1不可再用): " + exhaust_txt)
            if self.battle_zone_events:
                lines.append("  - 🔄 【本步牌库四区变动记录】: " + " | ".join(self.battle_zone_events[-4:]))

        return "\n".join(lines)

    def reset_llm_session(self) -> None:
        """Reset incremental LLM knowledge registry for a new Produce session."""
        self.session_bootstrapped = False
        self.llm_synced_card_ids.clear()
        self.llm_synced_drink_ids.clear()
        self.llm_synced_p_items.clear()
        self.llm_last_deck_snapshot.clear()
        self.llm_last_week = None
        self.llm_last_scene = None
        self.llm_last_in_battle = False
        self.llm_pending_events.clear()

    def record_session_event(self, note: str) -> None:
        """Queue an event receipt (e.g. executed card, auto-skip, deck pickup) for next LLM delta."""
        clean = (note or "").strip()
        if not clean:
            return
        if not self.llm_pending_events or self.llm_pending_events[-1] != clean:
            self.llm_pending_events.append(clean)
        if len(self.llm_pending_events) > 20:
            self.llm_pending_events = self.llm_pending_events[-20:]

    def compute_deck_diff(self) -> Tuple[List[int], List[int]]:
        """Return (added_card_ids, removed_card_ids) since last committed LLM sync."""
        cur = Counter(self.produce_deck)
        prev = Counter(self.llm_last_deck_snapshot)
        added: List[int] = []
        removed: List[int] = []
        for cid, cnt in (cur - prev).items():
            added.extend([cid] * cnt)
        for cid, cnt in (prev - cur).items():
            removed.extend([cid] * cnt)
        return added, removed

    def commit_llm_sync(
        self,
        *,
        card_ids: Optional[Set[int]] = None,
        drink_ids: Optional[Set[int]] = None,
        p_item_keys: Optional[Set[str]] = None,
        week: Optional[int] = None,
        scene_type: Optional[str] = None,
        in_battle: Optional[bool] = None,
    ) -> None:
        """Mark the current state & newly described cards/items as committed to LLM session memory."""
        self.session_bootstrapped = True
        if card_ids:
            self.llm_synced_card_ids.update(int(c) for c in card_ids)
        if drink_ids:
            self.llm_synced_drink_ids.update(int(d) for d in drink_ids)
        if p_item_keys:
            self.llm_synced_p_items.update(p_item_keys)
        self.llm_last_deck_snapshot = list(self.produce_deck)
        if week is not None:
            self.llm_last_week = int(week)
        if scene_type is not None:
            self.llm_last_scene = scene_type
        if in_battle is not None:
            self.llm_last_in_battle = bool(in_battle)
        self.llm_pending_events.clear()

    def export_checkpoint(self) -> Dict[str, Any]:
        """Serialize persistent produce & LLM incremental session state for crash/interrupt recovery."""
        return {
            "plan": self.plan,
            "p_idol_id": self.p_idol_id,
            "scenario_id": self.scenario_id,
            "produce_deck": list(self.produce_deck),
            "equipped_p_items": [dict(it) for it in self.equipped_p_items],
            "card_memory_hooks": {str(k): dict(v) for k, v in self.card_memory_hooks.items()},
            "card_customizations": {str(k): dict(v) for k, v in self.card_customizations.items()},
            "memory_slots": [dict(s) for s in self.memory_slots],
            "memory_passives": [dict(p) for p in self.memory_passives],
            "recommended_effect": self.recommended_effect,
            "initial_loadout_captured": self.initial_loadout_captured,
            "produce_library_log": list(self.produce_library_log),
            "turn": self.turn,
            "turns_remaining": self.turns_remaining,
            "card_uses_remaining": self.card_uses_remaining,
            "stamina": self.stamina,
            "max_stamina": self.max_stamina,
            "genki": self.genki,
            "score": self.score,
            "p_points": self.p_points,
            "idol_stats": dict(self.idol_stats),
            "buffs": dict(self.buffs),
            "stance": self.stance,
            "full_power_times": self.full_power_times,
            "preservation_times": self.preservation_times,
            "strength_times": self.strength_times,
            "cumulative_full_power_charge": self.cumulative_full_power_charge,
            "in_battle": self.in_battle,
            "used_limit_cards": sorted(self.used_limit_cards),
            "battle_played_counts": {str(k): int(v) for k, v in self.battle_played_counts.items()},
            "battle_exhausted_counts": {str(k): int(v) for k, v in self.battle_exhausted_counts.items()},
            "battle_generated_cards": list(self.battle_generated_cards),
            "battle_pending_random_hand_cards": self.battle_pending_random_hand_cards,
            "last_card_zeroed_genki": self._last_card_zeroed_genki,
            "pending_top_deck": list(self.pending_top_deck),
            "signature_genki_trigger_active": self.signature_genki_trigger_active,
            "signature_genki_counter": self.signature_genki_counter,
            "good_impression_effect_buff": self.good_impression_effect_buff,
            "good_impression_gain_buff": self.good_impression_gain_buff,
            "good_impression_gain_buff_turns": self.good_impression_gain_buff_turns,
            "motivation_gain_buff": self.motivation_gain_buff,
            "motivation_gain_buff_turns": self.motivation_gain_buff_turns,
            "score_debuff": self.score_debuff,
            "score_debuff_turns": self.score_debuff_turns,
            "signature_gi_recast_counter": self.signature_gi_recast_counter,
            "signature_gi_recasts_remaining": self.signature_gi_recasts_remaining,
            "signature_gi_recast_used_turn": self.signature_gi_recast_used_turn,
            "cards_played_history": list(self.cards_played_history),
            "drinks_used_history": list(self.drinks_used_history),
            "shield_history": list(self.shield_history),
            "battle_hand": list(self.battle_hand),
            "battle_draw_pile": list(self.battle_draw_pile),
            "battle_discard_pile": list(self.battle_discard_pile),
            "battle_exhaust_pile": list(self.battle_exhaust_pile),
            "battle_reshuffle_count": self.battle_reshuffle_count,
            "battle_zone_events": list(self.battle_zone_events),
            "battle_tracked_turn": self._battle_tracked_turn,
            "battle_tracked_turns_remaining": self._battle_tracked_turns_remaining,
            "session_bootstrapped": self.session_bootstrapped,
            "llm_synced_card_ids": sorted(self.llm_synced_card_ids),
            "llm_synced_drink_ids": sorted(self.llm_synced_drink_ids),
            "llm_synced_p_items": sorted(self.llm_synced_p_items),
            "llm_last_deck_snapshot": list(self.llm_last_deck_snapshot),
            "llm_last_week": self.llm_last_week,
            "llm_last_scene": self.llm_last_scene,
            "llm_last_in_battle": self.llm_last_in_battle,
            "llm_pending_events": list(self.llm_pending_events),
        }

    def load_checkpoint(self, data: Dict[str, Any], db: Optional[Any] = None) -> None:
        """Restore produce & battle tracker state from an exported checkpoint dict."""
        if not isinstance(data, dict):
            return
        if data.get("plan"):
            self.plan = str(data["plan"]).lower()
        if "p_idol_id" in data:
            self.p_idol_id = int(data["p_idol_id"]) if data["p_idol_id"] is not None else None
        if data.get("scenario_id"):
            self.scenario_id = str(data["scenario_id"]).lower()
        self.produce_deck = self._deduplicate_unique_deck_cards(
            [int(x) for x in (data.get("produce_deck") or [])],
            db=db,
        )
        self.equipped_p_items = [dict(it) for it in (data.get("equipped_p_items") or [])]
        self.card_memory_hooks = {
            int(k): dict(v) for k, v in (data.get("card_memory_hooks") or {}).items()
        }
        self.card_customizations = {
            int(k): dict(v)
            for k, v in (data.get("card_customizations") or {}).items()
            if isinstance(v, dict)
        }
        self.memory_slots = [dict(s) for s in (data.get("memory_slots") or []) if isinstance(s, dict)]
        self.memory_passives = [dict(p) for p in (data.get("memory_passives") or []) if isinstance(p, dict)]
        self.recommended_effect = (
            str(data["recommended_effect"]) if data.get("recommended_effect") is not None else None
        )
        self.initial_loadout_captured = bool(data.get("initial_loadout_captured", False))
        self.produce_library_log = [str(x) for x in (data.get("produce_library_log") or [])][-20:]
        self.sanitize_produce_deck(db=db)
        self.turn = int(data.get("turn", 1))
        self.turns_remaining = int(data.get("turns_remaining", 10))
        self.card_uses_remaining = int(data.get("card_uses_remaining", 1))
        self.stamina = int(data.get("stamina", 30))
        self.max_stamina = int(data.get("max_stamina", 30))
        self.genki = int(data.get("genki", 0))
        self.score = int(data.get("score", 0))
        self.p_points = int(data.get("p_points", 0))
        if isinstance(data.get("idol_stats"), dict):
            self.idol_stats = {str(k): int(v or 0) for k, v in data["idol_stats"].items()}
        self.buffs = {str(k): int(v) for k, v in (data.get("buffs") or {}).items()}
        raw_st_ck = str(data.get("stance") or "none")
        self.stance = raw_st_ck if raw_st_ck in _KNOWN_ANOMALY_STANCES else "none"
        self.full_power_times = max(0, int(data.get("full_power_times", 0) or 0))
        self.preservation_times = max(0, int(data.get("preservation_times", 0) or 0))
        self.strength_times = max(0, int(data.get("strength_times", 0) or 0))
        self.cumulative_full_power_charge = max(0, int(data.get("cumulative_full_power_charge", 0) or 0))
        self.in_battle = bool(data.get("in_battle", False))
        self.used_limit_cards = {int(x) for x in (data.get("used_limit_cards") or [])}
        self.battle_played_counts = {int(k): int(v) for k, v in (data.get("battle_played_counts") or {}).items()}
        self.battle_exhausted_counts = {int(k): int(v) for k, v in (data.get("battle_exhausted_counts") or {}).items()}
        self.battle_generated_cards = [int(x) for x in (data.get("battle_generated_cards") or [])]
        self.battle_pending_random_hand_cards = int(data.get("battle_pending_random_hand_cards", 0) or 0)
        self._last_card_zeroed_genki = bool(data.get("last_card_zeroed_genki", False))
        self.pending_top_deck = [int(x) for x in (data.get("pending_top_deck") or [])]
        self.signature_genki_trigger_active = bool(data.get("signature_genki_trigger_active", False))
        self.signature_genki_counter = int(data.get("signature_genki_counter", 0))
        self.good_impression_effect_buff = float(data.get("good_impression_effect_buff", 0.0))
        self.good_impression_gain_buff = float(data.get("good_impression_gain_buff", 0.0))
        self.good_impression_gain_buff_turns = int(data.get("good_impression_gain_buff_turns", 0))
        self.motivation_gain_buff = float(data.get("motivation_gain_buff", 0.0))
        self.motivation_gain_buff_turns = int(data.get("motivation_gain_buff_turns", 0))
        self.score_debuff = float(data.get("score_debuff", 0.0))
        self.score_debuff_turns = int(data.get("score_debuff_turns", 0))
        self.signature_gi_recast_counter = int(data.get("signature_gi_recast_counter", 0))
        self.signature_gi_recasts_remaining = int(data.get("signature_gi_recasts_remaining", 2))
        self.signature_gi_recast_used_turn = bool(data.get("signature_gi_recast_used_turn", False))
        self.cards_played_history = list(data.get("cards_played_history") or [])
        self.drinks_used_history = [int(x) for x in (data.get("drinks_used_history") or [])]
        self.shield_history = [str(x) for x in (data.get("shield_history") or [])][-8:]
        self.battle_hand = [int(x) for x in (data.get("battle_hand") or [])]
        self.battle_draw_pile = [int(x) for x in (data.get("battle_draw_pile") or [])]
        self.battle_discard_pile = [int(x) for x in (data.get("battle_discard_pile") or [])]
        self.battle_exhaust_pile = [int(x) for x in (data.get("battle_exhaust_pile") or [])]
        self.battle_reshuffle_count = int(data.get("battle_reshuffle_count", 0))
        self.battle_zone_events = [str(x) for x in (data.get("battle_zone_events") or [])][-12:]
        self._battle_tracked_turn = (
            int(data["battle_tracked_turn"]) if data.get("battle_tracked_turn") is not None else None
        )
        self._battle_tracked_turns_remaining = (
            int(data["battle_tracked_turns_remaining"])
            if data.get("battle_tracked_turns_remaining") is not None
            else None
        )
        if self.in_battle and self.produce_deck and self._zones_empty():
            self._ensure_battle_zones_initialized(db=db)
        self.session_bootstrapped = bool(data.get("session_bootstrapped", False))
        self.llm_synced_card_ids = {int(x) for x in (data.get("llm_synced_card_ids") or [])}
        self.llm_synced_drink_ids = {int(x) for x in (data.get("llm_synced_drink_ids") or [])}
        self.llm_synced_p_items = {str(x) for x in (data.get("llm_synced_p_items") or [])}
        self.llm_last_deck_snapshot = [int(x) for x in (data.get("llm_last_deck_snapshot") or [])]
        self.llm_last_week = int(data["llm_last_week"]) if data.get("llm_last_week") is not None else None
        self.llm_last_scene = data.get("llm_last_scene")
        self.llm_last_in_battle = bool(data.get("llm_last_in_battle", False))
        self.llm_pending_events = [str(x) for x in (data.get("llm_pending_events") or [])][-20:]

    def reset(self, keep_deck: bool = True) -> None:
        """Resets battle tracker state for a fresh stage; preserves produce_deck by default."""
        if not keep_deck:
            self.produce_deck.clear()
            self.equipped_p_items.clear()
            self.card_memory_hooks.clear()
            self.card_customizations.clear()
            self.memory_slots.clear()
            self.memory_passives.clear()
            self.recommended_effect = None
            self.initial_loadout_captured = False
            self.produce_library_log.clear()
            self.p_points = 0
            self.reset_llm_session()
        self.used_limit_cards.clear()
        self.battle_played_counts.clear()
        self.battle_exhausted_counts.clear()
        self.battle_generated_cards.clear()
        self.battle_pending_random_hand_cards = 0
        self.pending_top_deck.clear()
        self.cards_played_history.clear()
        self.drinks_used_history.clear()
        self.shield_history.clear()
        self.battle_hand.clear()
        self.battle_draw_pile.clear()
        self.battle_discard_pile.clear()
        self.battle_exhaust_pile.clear()
        self.battle_reshuffle_count = 0
        self.battle_zone_events.clear()
        self._battle_tracked_turn = None
        self._battle_tracked_turns_remaining = None
        self._battle_observed_unupgraded_ids.clear()
        self.signature_genki_trigger_active = False
        self.signature_genki_counter = 0
        self.good_impression_effect_buff = 0.0
        self.good_impression_gain_buff = 0.0
        self.good_impression_gain_buff_turns = 0
        self.motivation_gain_buff = 0.0
        self.motivation_gain_buff_turns = 0
        self.score_debuff = 0.0
        self.score_debuff_turns = 0
        self.signature_gi_recast_counter = 0
        self.signature_gi_recasts_remaining = 2
        self.signature_gi_recast_used_turn = False
        self.in_battle = False
        self.turn = 1
        self.turns_remaining = 10
        self.card_uses_remaining = 1
        self.stamina = 30
        self.max_stamina = 30
        self.genki = 0
        self._last_card_zeroed_genki = False
        self.score = 0
        self.buffs.clear()
        self.stance = "none"
        self.full_power_times = 0
        self.preservation_times = 0
        self.strength_times = 0
        self.cumulative_full_power_charge = 0
