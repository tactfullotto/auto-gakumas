"""Canonical action codec, information-set feature encoder, and RL environment."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from demo.core.db import GakumasDB
from demo.sim.battle_simulator import BattleConfig, CardConfig, HeadlessBattleSimulator


CardKey = Tuple[int, bool, bool]


@dataclass(frozen=True)
class ActionSpec:
    """Canonical discrete action descriptor."""

    action_id: int
    kind: str  # "card" | "drink" | "end_turn"
    card_key: Optional[CardKey] = None
    drink_id: Optional[int] = None
    label: str = ""


class GakumasActionCodec:
    """Bijective mapping between canonical discrete IDs and simulator actions."""

    def __init__(
        self,
        config: BattleConfig,
        db: Optional[GakumasDB] = None,
        *,
        finisher_play_max_turns_remaining: int = 2,
        include_basic_padding: Optional[bool] = None,
    ):
        self.config = config
        self.finisher_play_max_turns_remaining = max(0, int(finisher_play_max_turns_remaining))
        self.include_basic_padding = include_basic_padding
        self.specs: List[ActionSpec] = []
        self.card_slots: List[CardKey] = []
        self.card_key_to_action: Dict[CardKey, int] = {}
        self.card_id_to_fallback_action: Dict[int, int] = {}
        self.dynamic_card_slots: List[int] = []
        self._dynamic_card_slot_set: set[int] = set()
        self.drink_slots: List[int] = []
        self.drink_id_to_action: Dict[int, int] = {}
        self.end_turn_action_id: int = -1

        self._build_slots(config, db, include_basic_padding=include_basic_padding)

    @staticmethod
    def card_key_for_cfg(cfg: CardConfig) -> CardKey:
        return (cfg.card_id, bool(cfg.free_extra_use_first_play), bool(cfg.exiles_trouble_on_play))

    def _register_card_slot(self, key: CardKey, label: str) -> int:
        if key in self.card_key_to_action:
            return self.card_key_to_action[key]
        aid = len(self.specs)
        self.specs.append(ActionSpec(action_id=aid, kind="card", card_key=key, label=label))
        self.card_slots.append(key)
        self.card_key_to_action[key] = aid
        self.card_id_to_fallback_action.setdefault(key[0], aid)
        return aid

    def _build_slots(
        self,
        config: BattleConfig,
        db: Optional[GakumasDB],
        *,
        include_basic_padding: Optional[bool] = None,
    ) -> None:
        for cfg in config.deck:
            key = self.card_key_for_cfg(cfg)
            suffix = ""
            if cfg.free_extra_use_first_play:
                suffix += "[mem:+1use]"
            if cfg.exiles_trouble_on_play:
                suffix += "[mem:exile]"
            aid = self._register_card_slot(key, f"#{cfg.card_id} {cfg.name}{suffix}")
            if cfg.base_id and cfg.base_id != cfg.card_id:
                self.card_id_to_fallback_action.setdefault(cfg.base_id, aid)

        # Ensure potential mid-battle generated #23 (眠気), core logic #170/#171 (私がスター),
        # and upgraded deck targets always have canonical slots.
        extra_keys: List[Tuple[CardKey, str]] = [((23, False, False), "#23 眠気")]
        for cfg in config.deck:
            if cfg.upgraded_id:
                ekey = (
                    cfg.upgraded_id,
                    bool(cfg.free_extra_use_first_play),
                    bool(cfg.exiles_trouble_on_play),
                )
                extra_name = f"#{cfg.upgraded_id}"
                if db is not None:
                    row = db.get_card_by_id(cfg.upgraded_id)
                    if row:
                        extra_name = f"#{cfg.upgraded_id} {row['name']}"
                extra_keys.append((ekey, extra_name))

        plan_l = str(getattr(config, "plan", "logic") or "logic").lower()
        # Register cards dynamically spawned by deck cards or stage P-items (e.g. #755/#756 -> #757 私を超えて（翔）, #286/#287 -> addCardToHand(N), Anomaly holdCard(N))
        gen_re = re.compile(r"(?:addCardTo(?:Hand|Deck|TopOfDeck|DeckAtRandom)|holdCard)\(\s*(\d+)")
        gen_ids: set[int] = set()
        for cfg in config.deck:
            for dsl_s in (cfg.dsl_actions or "", cfg.dsl_effects or ""):
                for m_g in gen_re.finditer(dsl_s):
                    gen_ids.add(int(m_g.group(1)))
        for it in (getattr(config, "p_items", None) or ()):
            for m_g in gen_re.finditer(str(getattr(it, "dsl_effects", "") or "")):
                gen_ids.add(int(m_g.group(1)))
        for gcid in sorted(gen_ids):
            g_name = f"#{gcid}"
            g_up_id: Optional[int] = None
            if db is not None:
                grow = db.get_card_by_id(gcid)
                if grow:
                    g_name = f"#{gcid} {grow['name']}"
                    if not grow.get("upgraded"):
                        u_row = db.get_card_by_id(gcid + 1)
                        if u_row and int(u_row.get("base_id") or 0) == int(grow.get("base_id") or gcid):
                            g_up_id = int(u_row["id"])
            extra_keys.append(((gcid, False, False), g_name))
            if g_up_id is not None:
                u_row = db.get_card_by_id(g_up_id) if db is not None else None
                u_name = f"#{g_up_id} {u_row['name']}" if u_row else f"#{g_up_id}"
                extra_keys.append(((g_up_id, False, False), u_name))

        has_basic_padding_pitem = any(
            int(getattr(it, "item_id", 0) or 0) in (427, 428, 429, 430, 440, 441)
            or "addrandombasiccard" in str(getattr(it, "dsl_effects", "") or "").lower()
            for it in (getattr(config, "p_items", None) or ())
        )
        want_basic_padding = (
            bool(include_basic_padding)
            if include_basic_padding is not None
            else (len(config.deck) < 22)
        )
        if has_basic_padding_pitem and want_basic_padding:
            basic_rows: List[Tuple[int, str]] = []
            if db is not None and hasattr(db, "connection"):
                try:
                    q_rows = db.connection.execute(
                        "SELECT id, name FROM cards WHERE rarity='N' AND upgraded=0 AND plan IN (?, 'free') AND name LIKE '%基本%' ORDER BY id",
                        (plan_l,),
                    ).fetchall()
                    basic_rows = [(int(r["id"]), str(r["name"])) for r in q_rows]
                except Exception:
                    basic_rows = []
            if not basic_rows:
                basic_rows = [(cid, f"基本カード#{cid}") for cid in (1, 3, 13, 19, 21)]
            for b_cid, b_name in basic_rows:
                extra_keys.append(((b_cid, False, False), f"#{b_cid} {b_name}"))

        for key, label in extra_keys:
            if key not in self.card_key_to_action:
                self._register_card_slot(key, label)

        present_bases = {cfg.base_id or cfg.card_id for cfg in config.deck} | {cfg.card_id for cfg in config.deck}
        if plan_l in ("logic", "all", "") and 170 not in present_bases and 171 not in present_bases:
            star_row = db.get_card_by_id(171) if db is not None else None
            if db is None or star_row is not None:
                star_nm = str(star_row["name"]) if star_row else "私がスター+"
                aid_star = self._register_card_slot((171, False, False), f"#171 {star_nm}")
                self.card_id_to_fallback_action.setdefault(170, aid_star)

        # Reserve 5 semantic dynamic card slots ONLY when a deck card, drink, or P-item can spawn
        # arbitrary random upgraded cards into hand (e.g. #246/#247 花萌ゆ季節(+), Drink#19 青汁).
        has_random_upgraded_gen = (
            any(
                "addrandomupgraded" in f"{cfg.dsl_actions or ''}\n{cfg.dsl_effects or ''}".lower()
                for cfg in config.deck
            )
            or any(
                "addrandomupgraded" in (dr.dsl_actions or "").lower()
                for dr in (config.drinks or ())
            )
            or any(
                "addrandomupgraded" in str(getattr(it, "dsl_effects", "") or "").lower()
                for it in (getattr(config, "p_items", None) or ())
            )
        )
        if has_random_upgraded_gen:
            dyn_specs = (
                ((-101, False, False), "#GEN_FREE 生成カード(再動)"),
                ((-102, False, False), "#GEN_MENTAL 生成カード(M)"),
                ((-103, False, False), "#GEN_ACTIVE 生成カード(A)"),
                ((-104, False, False), "#GEN_ACTIVE_LIM1 生成カード(A限1)"),
                ((-105, False, False), "#GEN_EXTRA 生成カード(予備)"),
            )
            for dkey, dlabel in dyn_specs:
                daid = self._register_card_slot(dkey, dlabel)
                self.dynamic_card_slots.append(daid)
            self._dynamic_card_slot_set = set(self.dynamic_card_slots)

        for dr in config.drinks:
            if dr.drink_id in self.drink_id_to_action:
                continue
            aid = len(self.specs)
            self.specs.append(
                ActionSpec(
                    action_id=aid,
                    kind="drink",
                    drink_id=dr.drink_id,
                    label=f"Drink#{dr.drink_id} {dr.name}",
                )
            )
            self.drink_slots.append(dr.drink_id)
            self.drink_id_to_action[dr.drink_id] = aid

        self.end_turn_action_id = len(self.specs)
        self.specs.append(ActionSpec(action_id=self.end_turn_action_id, kind="end_turn", label="END_TURN"))

    @property
    def num_actions(self) -> int:
        return len(self.specs)

    @property
    def num_card_slots(self) -> int:
        return len(self.card_slots)

    @property
    def num_drink_slots(self) -> int:
        return len(self.drink_slots)

    def action_name(self, action_id: int) -> str:
        return self.specs[action_id].label

    def card_slot_index(self, cfg: CardConfig) -> int:
        aid = self.card_key_to_action.get(
            (cfg.card_id, cfg.free_extra_use_first_play, cfg.exiles_trouble_on_play)
        )
        if aid is not None:
            return aid
        aid = self.card_id_to_fallback_action.get(cfg.card_id)
        if aid is not None:
            return aid
        if cfg.base_id:
            aid = self.card_id_to_fallback_action.get(cfg.base_id)
            if aid is not None:
                return aid
        if self.dynamic_card_slots:
            if cfg._has_card_uses_gain or cfg.free_extra_use_first_play:
                return self.dynamic_card_slots[0]
            if cfg.card_type == "mental":
                return self.dynamic_card_slots[1]
            if cfg.card_type == "active":
                return self.dynamic_card_slots[3] if cfg.limit_count == 1 else self.dynamic_card_slots[2]
            return self.dynamic_card_slots[4]
        return -1

    def legal_mask_and_map(
        self,
        sim: HeadlessBattleSimulator,
        *,
        prune_dominated: bool = False,
        hand_playable: Optional[List[bool]] = None,
    ) -> Tuple[np.ndarray, Dict[int, Tuple[str, int]]]:
        mask = np.zeros(self.num_actions, dtype=bool)
        action_map: Dict[int, Tuple[str, int]] = {}

        if sim.turns_remaining <= 0:
            return mask, action_map

        for h_idx, inst in enumerate(sim.hand):
            if hand_playable is not None:
                if not hand_playable[h_idx]:
                    continue
            elif not sim.can_play_card(inst):
                continue
            aid = self.card_slot_index(inst.cfg)
            if (
                0 <= aid < self.num_card_slots
                and aid in action_map
                and aid in self._dynamic_card_slot_set
                and sim.hand[action_map[aid][1]].cfg.card_id != inst.cfg.card_id
            ):
                for cand_aid in (self.dynamic_card_slots[4], *self.dynamic_card_slots[:4]):
                    if cand_aid not in action_map:
                        aid = cand_aid
                        break
            if 0 <= aid < self.num_card_slots and aid not in action_map:
                mask[aid] = True
                action_map[aid] = ("card", h_idx)

        has_813_for_drink: Optional[bool] = None
        for d_idx, dr in enumerate(sim.available_drinks):
            # Core engine legality rule (always active, even when prune_dominated=False):
            # never allow wasting tutor (#22)/pure-draw drinks at 5-card hand cap or #18/#21 on empty hand.
            if not sim.can_use_drink(dr):
                continue
            if prune_dominated:
                if has_813_for_drink is None:
                    has_813_for_drink = (
                        self.finisher_play_max_turns_remaining > 0
                        and sim.double_card_effect_cards == 0
                        and sim.has_unexhausted_card_family(813)
                    )
                if not sim.can_use_active_retrigger_drink_now(dr) or sim.should_defer_drink_now(
                    dr,
                    fin_window=self.finisher_play_max_turns_remaining,
                    has_813=has_813_for_drink,
                ):
                    continue
            aid = self.drink_id_to_action.get(dr.drink_id)
            if aid is not None and aid not in action_map:
                mask[aid] = True
                action_map[aid] = ("drink", d_idx)

        # Core engine legality rule (always active, even when prune_dominated=False):
        # if a playable trouble card (#23 眠気) is in hand on a non-final turn without 2x/retrigger armed,
        # blank END_TURN (SKIP) is illegal — exile the trouble card instead of skipping!
        has_playable_trouble_card = any(
            k == "card" and sim.is_trouble_card(sim.hand[idx].cfg)
            for k, idx in action_map.values()
        )
        if not (has_playable_trouble_card and sim.is_trouble_exile_mandatory()):
            mask[self.end_turn_action_id] = True
            action_map[self.end_turn_action_id] = ("end_turn", -1)

        if prune_dominated:
            rules = sim.plan_rules
            early_drink_aids = [
                aid
                for aid, (kind, idx) in action_map.items()
                if kind == "drink"
                and rules.should_auto_play_early_drink_now(sim, sim.available_drinks[idx])
            ]
            if early_drink_aids:
                only_aid = min(early_drink_aids)
                action_map = {only_aid: action_map[only_aid]}
                mask.fill(False)
                mask[only_aid] = True
                return mask, action_map

            has_813 = sim.has_unexhausted_card_family(813) if rules.plan_name == "sense" else False
            has_zeroing = sim.has_unexhausted_zeroing_finisher()
            has_kimegao = sim.has_unexhausted_kimegao_card()
            held_aids = {
                aid
                for aid, (kind, idx) in action_map.items()
                if sim.should_hold_for_finisher(
                    card_cfg=sim.hand[idx].cfg if kind == "card" else None,
                    drink_cfg=sim.available_drinks[idx] if kind == "drink" else None,
                    fin_window=self.finisher_play_max_turns_remaining,
                    has_813=has_813,
                    has_zeroing=has_zeroing,
                    has_kimegao=has_kimegao,
                )
            }
            if held_aids and len(held_aids) < len(action_map):
                action_map = {aid: v for aid, v in action_map.items() if aid not in held_aids}
                for aid in held_aids:
                    mask[aid] = False

            if sim.double_card_effect_cards > 0 or sim.has_armed_active_retrigger(same_turn_only=True):
                other_2x_targets = any(
                    kind == "card"
                    and not rules.is_trouble_card(sim.hand[idx].cfg)
                    and not rules.is_resource_zeroing_finisher(sim.hand[idx].cfg)
                    and sim.hand[idx].cfg.rarity != "L"
                    and (sim.double_card_effect_cards > 0 or sim.hand[idx].cfg.card_type == "active")
                    for kind, idx in action_map.values()
                )
                forbid_2x_aids = {
                    aid
                    for aid, (kind, idx) in action_map.items()
                    if kind == "card"
                    and sim.should_forbid_double_on_card(
                        sim.hand[idx].cfg,
                        has_other_double_target=other_2x_targets,
                    )
                }
                if forbid_2x_aids and len(forbid_2x_aids) < len(action_map):
                    action_map = {aid: v for aid, v in action_map.items() if aid not in forbid_2x_aids}
                    for aid in forbid_2x_aids:
                        mask[aid] = False

            narrowed_map, early_ret = rules.narrow_armed_or_combo_action_map(
                sim,
                action_map,
                fin_window=self.finisher_play_max_turns_remaining,
                end_turn_action_id=self.end_turn_action_id,
            )
            if narrowed_map is not None:
                action_map = narrowed_map
                mask.fill(False)
                for aid in action_map:
                    mask[aid] = True
                if early_ret:
                    return mask, action_map

            legal_h_indices = {
                idx for kind, idx in action_map.values() if kind == "card"
            }
            deferred_exiler_aids = {
                aid
                for aid, (kind, idx) in action_map.items()
                if kind == "card"
                and sim.should_defer_exiler_for_free_trouble_generator(
                    sim.hand[idx],
                    candidate_hand_indices=legal_h_indices,
                )
            }
            if deferred_exiler_aids and len(deferred_exiler_aids) < len(action_map):
                action_map = {aid: v for aid, v in action_map.items() if aid not in deferred_exiler_aids}
                for aid in deferred_exiler_aids:
                    mask[aid] = False

            if sim.card_uses_remaining == 1:
                dom_aids = {
                    aid
                    for aid, (kind, idx) in action_map.items()
                    if kind == "card" and sim.is_safe_dominating_free_card(sim.hand[idx], playable=True)
                }
            else:
                dom_aids = {
                    aid
                    for aid, (kind, idx) in action_map.items()
                    if kind == "card"
                    and (
                        sim.has_unused_memory_extra_use(sim.hand[idx])
                        or sim.is_free_trouble_gen_paired_with_free_exiler(sim.hand[idx])
                        or (
                            not sim.should_preserve_active_troubles()
                            and sim.can_exile_deck_or_discard_trouble_on_play(sim.hand[idx])
                        )
                    )
                    and sim.is_safe_dominating_free_card(sim.hand[idx], playable=True)
                }
                if dom_aids:
                    dom_aids |= {
                        aid
                        for aid, (kind, idx) in action_map.items()
                        if kind == "card" and sim.is_safe_dominating_free_card(sim.hand[idx], playable=True)
                    }
            if dom_aids:
                action_map = {
                    aid: v
                    for aid, v in action_map.items()
                    if aid in dom_aids or v[0] == "drink"
                }
                mask.fill(False)
                for aid in action_map:
                    mask[aid] = True

            if (
                self.end_turn_action_id in action_map
                and len(action_map) > 1
            ):
                has_non_trouble_card = any(
                    k == "card" and not sim.is_trouble_card(sim.hand[idx].cfg)
                    for k, idx in action_map.values()
                )
                has_trouble_card = any(
                    k == "card" and sim.is_trouble_card(sim.hand[idx].cfg)
                    for k, idx in action_map.values()
                )
                if sim.should_prune_blank_end_turn(
                    has_non_trouble_card=has_non_trouble_card,
                    has_trouble_card=has_trouble_card,
                ):
                    action_map.pop(self.end_turn_action_id, None)
                    mask[self.end_turn_action_id] = False

        return mask, action_map

    def action_mask(self, sim: HeadlessBattleSimulator, *, prune_dominated: bool = False) -> np.ndarray:
        mask, _ = self.legal_mask_and_map(sim, prune_dominated=prune_dominated)
        return mask

    def resolve_action(self, sim: HeadlessBattleSimulator, action_id: int) -> Tuple[str, int]:
        mask, action_map = self.legal_mask_and_map(sim, prune_dominated=False)
        if action_id < 0 or action_id >= self.num_actions or not mask[action_id]:
            raise ValueError(f"Illegal canonical action_id={action_id} ({self.action_name(action_id)})")
        return action_map[action_id]


class GakumasFeatureEncoder:
    """Strictly information-set-safe state encoder (invariant to draw_pile order)."""

    SCALAR_DIMS = 17 + 22 + 29 + 8 + 7 + 7 + 5 + 5 + 3 + 3 + 6 + 6 + 3 + 2 + 3 + 3 + 4 + 6 + 6 + 6 + 7 + 4
    ANOMALY_EXTRA_SCALAR_DIMS = 24

    def __init__(self, codec: GakumasActionCodec):
        self.codec = codec
        self._num_cards = codec.num_card_slots
        self._num_drinks = codec.num_drink_slots
        self._drink_idx = {did: i for i, did in enumerate(codec.drink_slots)}
        self._is_anomaly = str(getattr(codec.config, "plan", "") or "").strip().lower() == "anomaly"
        if self._is_anomaly:
            self._obs_dim = self.SCALAR_DIMS + self.ANOMALY_EXTRA_SCALAR_DIMS + self._num_drinks + 6 * self._num_cards
        else:
            self._obs_dim = self.SCALAR_DIMS + self._num_drinks + 5 * self._num_cards

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    def encode(
        self,
        sim: HeadlessBattleSimulator,
        *,
        hand_playable: Optional[List[bool]] = None,
        mot_econ: Optional[Dict[str, int]] = None,
    ) -> np.ndarray:
        obs = np.zeros(self._obs_dim, dtype=np.float64)
        idx = 0

        # 1. Turn & schedule lookahead (17 dims)
        cur_spec = sim.current_turn_spec()
        attr = cur_spec.attribute.lower()
        sched = sim.turn_schedule
        sched_len = len(sched)
        cur_t_idx = sim.turn - 1
        max_mult = max((s.multiplier for s in sched), default=40.0)
        if max_mult <= 0.0:
            max_mult = 1.0

        obs[idx] = sim.turn / 13.0
        obs[idx + 1] = sim.turns_remaining / 13.0
        obs[idx + 2] = sim.turns_elapsed / 13.0
        obs[idx + 3] = 1.0 if sim.turns_remaining <= 1 else 0.0
        obs[idx + 4] = cur_spec.multiplier / max_mult
        obs[idx + 5] = 1.0 if attr.startswith("vo") else 0.0
        obs[idx + 6] = 1.0 if attr.startswith("da") else 0.0
        obs[idx + 7] = 1.0 if attr.startswith("vi") else 0.0
        for offset in range(1, 4):
            if offset < sim.turns_remaining and sched_len > 0:
                s_idx = min(sched_len - 1, max(0, cur_t_idx + offset))
                obs[idx + 7 + offset] = sched[s_idx].multiplier / max_mult
        obs[idx + 11] = sim.card_uses_remaining / 4.0
        obs[idx + 12] = sim.turn_cards_used / 6.0
        obs[idx + 13] = sim.cards_used / 30.0

        rem_vo = 0
        rem_vi = 0
        rem_da = 0
        if sched_len > 0:
            for offset in range(1, max(1, sim.turns_remaining)):
                s_idx = min(sched_len - 1, max(0, cur_t_idx + offset))
                r_attr = sched[s_idx].attribute.lower()
                if r_attr.startswith("vo"):
                    rem_vo += 1
                elif r_attr.startswith("vi"):
                    rem_vi += 1
                elif r_attr.startswith("da"):
                    rem_da += 1
        obs[idx + 14] = rem_vo / 6.0
        obs[idx + 15] = rem_vi / 3.0
        obs[idx + 16] = rem_da / 3.0
        idx += 17

        # 2. Resources, score & core buffs (22 dims)
        buffs = sim.buffs
        gi = int(buffs.get("goodImpressionTurns", 0) or 0)
        mot = int(buffs.get("motivation", 0) or 0)
        ex_cnt = len(sim.exhaust_pile)
        max_stam = max(1, sim.max_stamina)

        obs[idx] = sim.stamina / max_stam
        obs[idx + 1] = sim.genki / 60.0
        obs[idx + 2] = math.log1p(max(0, sim.score)) / 15.0
        obs[idx + 3] = sim.score / 1_000_000.0
        obs[idx + 4] = gi / 150.0
        obs[idx + 5] = 1.0 if gi >= 10 else 0.0
        obs[idx + 6] = 1.0 if gi >= 15 else 0.0
        obs[idx + 7] = mot / 40.0
        obs[idx + 8] = 1.0 if mot >= 3 else 0.0
        obs[idx + 9] = 1.0 if mot >= 4 else 0.0
        obs[idx + 10] = float(buffs.get("halfCostTurns", 0) or 0) / 5.0
        obs[idx + 11] = float(buffs.get("doubleCostTurns", 0) or 0) / 3.0
        obs[idx + 12] = float(buffs.get("nullifyDebuff", 0) or 0) / 2.0
        obs[idx + 13] = sim.total_gi_effect_buff() / 5.0
        obs[idx + 14] = sim.perm_gi_effect_buff / 3.0
        obs[idx + 15] = sim.total_gi_gain_buff()
        obs[idx + 16] = sim.total_score_buff()
        obs[idx + 17] = sim.extra_gi_eot_triggers() / 3.0
        obs[idx + 18] = sim.double_card_effect_cards / 2.0
        obs[idx + 19] = ex_cnt / 22.0
        obs[idx + 20] = 1.0 if ex_cnt >= 7 else 0.0
        obs[idx + 21] = 1.0 if ex_cnt >= 11 else 0.0
        idx += 22

        # 3. P-items, #920 再演, active triggers & memory-once state (22 dims)
        cnt_509 = sim.p_item_gi_counters.get(509, 0)
        has_404 = 404 in sim.p_item_trigger_counts
        trig_404 = sim.p_item_trigger_counts.get(404, 0)

        obs[idx] = (cnt_509 % 4) / 3.0
        obs[idx + 1] = 1.0 if (509 in sim.p_item_gi_counters and (cnt_509 % 4) == 3) else 0.0
        obs[idx + 2] = 1.0 if (has_404 and trig_404 == 0) else 0.0
        obs[idx + 3] = 1.0 if (has_404 and trig_404 == 0 and sim.turn_cards_used == 1) else 0.0

        c920_in_exhaust = 0.0
        c920_uid: Optional[int] = None
        for c in sim.exhaust_pile:
            if c.cfg.base_id == 919:
                c920_in_exhaust = 1.0
                c920_uid = c.uid
                break
        if c920_uid is not None:
            c920_eff_mod = (sim.card_effect_counters.get(c920_uid, 0) % 3) / 2.0
            c920_turn_used = 1.0 if sim.card_turn_counters.get(c920_uid, 0) > 0 else 0.0
        else:
            c920_eff_mod = 0.0
            c920_turn_used = 0.0

        c920_recasts_left = 0.0
        t127_active = 0.0
        t129_active = 0.0
        t181_active = 0.0
        t305_count = 0.0
        t778_count = 0.0
        t778_max_ttl = 0.0
        t521_left = 0.0
        t617_left = 0.0
        d25_count = 0.0
        d25_max_ttl = 0.0

        all_inst = sim._all_instances
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            if tr.owner_uid == -25 and tr.phase == "activeCardUsed":
                d25_count += 1.0
                ttl_rem = float(tr.ttl + 1) if tr.ttl is not None else 1.0
                if ttl_rem > d25_max_ttl:
                    d25_max_ttl = ttl_rem
                continue

            owner = all_inst.get(tr.owner_uid)
            if owner is None:
                continue
            bid = owner.cfg.base_id
            phase = tr.phase
            if bid == 919 and phase == "goodImpressionTurnsIncreased" and tr.limit is not None:
                c920_recasts_left = max(c920_recasts_left, float(tr.limit - tr.triggers_count))
            elif bid == 126 and phase == "mentalCardUsed":
                t127_active = 1.0
            elif bid == 128 and phase == "mentalCardUsed":
                t129_active = 1.0
            elif bid == 180 and phase == "endOfTurn":
                t181_active = 1.0
            elif bid == 304 and phase == "cardUsed":
                t305_count += 1.0
            elif bid == 777 and phase == "goodImpressionTurnsIncreased":
                t778_count += 1.0
                ttl_rem = float(tr.ttl + 1) if tr.ttl is not None else 5.0
                if ttl_rem > t778_max_ttl:
                    t778_max_ttl = ttl_rem
            elif bid == 520 and phase == "startOfTurn":
                lim = tr.limit if tr.limit is not None else 4
                t521_left = max(t521_left, float(lim - tr.triggers_count))
            elif bid == 616 and phase == "afterStartOfTurn":
                lim = tr.limit if tr.limit is not None else 3
                t617_left = max(t617_left, float(lim - tr.triggers_count))

        obs[idx + 4] = c920_in_exhaust
        obs[idx + 5] = c920_eff_mod
        obs[idx + 6] = c920_turn_used
        obs[idx + 7] = c920_recasts_left / 2.0
        obs[idx + 8] = t127_active
        obs[idx + 9] = t129_active
        obs[idx + 10] = t181_active
        obs[idx + 11] = t305_count / 2.0
        obs[idx + 12] = t778_count / 2.0
        obs[idx + 13] = t778_max_ttl / 5.0
        obs[idx + 14] = t521_left / 4.0
        obs[idx + 15] = t617_left / 3.0
        obs[idx + 16] = d25_count / 3.0
        obs[idx + 17] = d25_max_ttl / 2.0
        obs[idx + 18] = sum(v * (t + (1 if f else 0)) for v, t, f in sim.timed_gi_effect_buffs) / 15.0

        seen_extra_bids: set[int] = set()
        total_rem_extra = 0
        mem_exiles_avail = 0
        troubles_in_active = 0
        for zone in (sim.hand, sim.draw_pile, sim.discard_pile):
            for c in zone:
                if sim.has_unused_memory_extra_use(c):
                    bid = c.cfg.base_id
                    if bid not in seen_extra_bids:
                        seen_extra_bids.add(bid)
                        lim = int(
                            getattr(c.cfg, "memory_extra_use_limit", 0)
                            or (1 if c.cfg.free_extra_use_first_play else 0)
                        )
                        total_rem_extra += max(0, lim - int(sim.memory_extra_use_counts.get(bid, 0) or 0))
                if sim.has_unused_memory_exile(c):
                    mem_exiles_avail += 1
                if c.cfg.card_type == "trouble" or c.cfg.base_id == 23:
                    troubles_in_active += 1

        hp = hand_playable if hand_playable is not None else [sim.can_play_card(c) for c in sim.hand]
        has_dom_free_in_hand = (
            1.0
            if any(sim.is_safe_dominating_free_card(c, playable=hp[i]) for i, c in enumerate(sim.hand))
            else 0.0
        )
        has_exile_ready_in_hand = (
            1.0
            if (
                sim.has_active_troubles()
                and any(hp[i] and sim.has_unused_memory_exile(c) for i, c in enumerate(sim.hand))
            )
            else 0.0
        )
        has_mem_extra_ready_in_hand = (
            1.0 if any(hp[i] and sim.has_unused_memory_extra_use(c) for i, c in enumerate(sim.hand)) else 0.0
        )

        obs[idx + 19] = min(1.0, total_rem_extra / 4.0)
        obs[idx + 20] = mem_exiles_avail / 3.0
        obs[idx + 21] = troubles_in_active / 2.0
        obs[idx + 22] = has_dom_free_in_hand
        obs[idx + 23] = has_exile_ready_in_hand
        obs[idx + 24] = has_mem_extra_ready_in_hand
        econ = mot_econ if mot_econ is not None else sim.active_motivation_economy()
        obs[idx + 25] = econ["spenders_total_cost"] / 15.0
        obs[idx + 26] = econ["gainers_count"] / 6.0
        obs[idx + 27] = econ["unplayable_mot_in_hand"] / 4.0
        obs[idx + 28] = min(
            1.5,
            (mot + (sim.effective_turns_remaining() * 1.2 if t129_active > 0.5 else 0.0))
            / max(1.0, float(econ["spenders_total_cost"])),
        )
        idx += 29

        # 3b. Sense core buffs (8 dims: goodConditionTurns / perfectConditionTurns / concentration)
        gc = int(buffs.get("goodConditionTurns", 0) or 0)
        pc = int(buffs.get("perfectConditionTurns", 0) or 0)
        conc = int(buffs.get("concentration", 0) or 0)
        obs[idx] = gc / 30.0
        obs[idx + 1] = 1.0 if gc >= 4 else 0.0
        obs[idx + 2] = 1.0 if gc >= 8 else 0.0
        obs[idx + 3] = 1.0 if gc >= 12 else 0.0
        obs[idx + 4] = pc / 10.0
        obs[idx + 5] = 1.0 if pc >= 1 else 0.0
        obs[idx + 6] = conc / 40.0
        obs[idx + 7] = 1.0 if conc >= 5 else 0.0
        idx += 8

        # 3c. Motivation / ConsumedGenki / Top-Deck (e.g. #136 花海佑芽: #799/#800, #854, #9136 夢を創るステッキ) (7 dims)
        ume_stick_rem = 0
        for it in (sim.config.p_items or ()):
            if it.mode == "stage" and getattr(it, "trigger_every_n_turns_eot", 0) > 0:
                lim = it.max_triggers if it.max_triggers is not None else 3
                ume_stick_rem += max(0, lim - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
        c799_rem = 0
        c854_ttl = 0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is None:
                continue
            bid = owner.cfg.base_id
            if bid == 799 and tr.phase == "startOfTurn":
                lim = tr.limit if tr.limit is not None else 3
                c799_rem = max(c799_rem, lim - tr.triggers_count)
            elif bid == 854 and tr.phase == "motivationIncreased":
                ttl_rem = (tr.ttl + 1) if tr.ttl is not None else 5
                c854_ttl = max(c854_ttl, ttl_rem)

        t_mod3 = sim.turn % 3
        obs[idx] = float(getattr(sim, "consumed_genki", 0) or 0) / 120.0
        obs[idx + 1] = 1.0 if t_mod3 == 0 else 0.0
        obs[idx + 2] = ((3 - t_mod3) % 3) / 2.0
        obs[idx + 3] = min(3.0, float(ume_stick_rem)) / 3.0
        obs[idx + 4] = min(3.0, float(c799_rem)) / 3.0
        obs[idx + 5] = min(5.0, float(c854_ttl)) / 5.0
        obs[idx + 6] = min(3.0, float(getattr(sim, "pinned_top_deck_count", 0) or 0)) / 3.0
        idx += 7

        # 3d. Direct Motivation Engine & #141 葛城リーリヤ (#445/#446 強い意志の輝き, #819/#820 わたしを支える言葉) (7 dims)
        mot_item_rem = 0
        mot_item_cnt = 0
        mot_item_n = 5
        for it in (sim.config.p_items or ()):
            tr_n = int(getattr(it, "trigger_every_n_direct_mot", 0) or 0)
            if it.mode == "stage" and tr_n > 0:
                lim = it.max_triggers if it.max_triggers is not None else 2
                rem_tr = max(0, lim - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
                if rem_tr > 0 and mot_item_rem == 0:
                    mot_item_rem = rem_tr
                    mot_item_n = tr_n
                    mot_item_cnt = int(sim.p_item_mot_counters.get(it.item_id, 0) or 0)
                elif rem_tr > 0:
                    mot_item_rem += rem_tr
        c819_in_exhaust = 0.0
        c819_uid: Optional[int] = None
        for c in sim.exhaust_pile:
            if c.cfg.base_id == 819:
                c819_in_exhaust = 1.0
                c819_uid = c.uid
                break
        c819_eff_mod = (
            float(sim.card_effect_counters.get(c819_uid, 0) % 5) / 4.0
            if c819_uid is not None
            else 0.0
        )
        c819_recasts_left = 0.0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is None:
                continue
            if owner.cfg.base_id == 819 and tr.phase == "motivationIncreased" and tr.limit is not None:
                c819_recasts_left = max(c819_recasts_left, float(tr.limit - tr.triggers_count))

        obs[idx] = min(4.0, float(sim.total_mot_addition_buff())) / 4.0
        obs[idx + 1] = float(mot_item_cnt % mot_item_n) / float(max(1, mot_item_n - 1)) if mot_item_rem > 0 else 0.0
        obs[idx + 2] = 1.0 if (mot_item_rem > 0 and (mot_item_cnt % mot_item_n) == (mot_item_n - 1)) else 0.0
        obs[idx + 3] = min(2.0, float(mot_item_rem)) / 2.0
        obs[idx + 4] = c819_in_exhaust
        obs[idx + 5] = c819_eff_mod
        obs[idx + 6] = min(2.0, float(c819_recasts_left)) / 2.0
        idx += 7

        # 3e. #138 月村手毬 (#422/#423 太陽を超える輝き, #807/#808 クールすぎるアイドル, #809/#810 燃え盛る青い炎) (5 dims)
        temari_item_rem = 0.0
        for it in (sim.config.p_items or ()):
            if it.mode == "stage" and int(getattr(it, "trigger_start_of_turn_rem_eq", 0) or 0) > 0:
                lim = it.max_triggers if it.max_triggers is not None else 1
                if int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0) < lim:
                    temari_item_rem = 1.0
                    break
        c807_in_exhaust = 0.0
        c807_uid: Optional[int] = None
        for c in sim.exhaust_pile:
            if c.cfg.base_id == 807:
                c807_in_exhaust = 1.0
                c807_uid = c.uid
                break
        c807_turn_used = (
            1.0 if (c807_uid is not None and int(sim.card_effect_counters.get(c807_uid, 0) or 0) > 0) else 0.0
        )
        c807_recasts_left = 0.0
        c809_eot_stacks = 0.0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is None:
                continue
            bid = owner.cfg.base_id
            if bid == 807 and tr.phase == "afterCardUsed" and tr.limit is not None:
                c807_recasts_left = max(c807_recasts_left, float(tr.limit - tr.triggers_count))
            elif bid == 809 and tr.phase == "endOfTurn":
                c809_eot_stacks += 1.0

        obs[idx] = temari_item_rem
        obs[idx + 1] = c807_in_exhaust
        obs[idx + 2] = min(2.0, float(c807_recasts_left)) / 2.0
        obs[idx + 3] = c807_turn_used
        obs[idx + 4] = min(4.0, float(c809_eot_stacks)) / 4.0
        idx += 5

        # 3f. ConsumedGoodImpression & #155 十王星南 (#485/#486 頂点の輝き, #871/#872 光り輝く道しるべ) (5 dims)
        extra_turn_rem = 0
        for it in (sim.config.p_items or ()):
            if it.mode == "stage" and int(getattr(it, "grant_extra_turns", 0) or 0) > 0:
                lim = it.max_triggers if it.max_triggers is not None else 2
                extra_turn_rem += max(0, lim - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
        c871_in_exhaust = 1.0 if any(c.cfg.base_id == 871 for c in sim.exhaust_pile) else 0.0
        c871_recasts_left = 0.0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is not None and owner.cfg.base_id == 871 and tr.phase == "startOfTurn" and tr.limit is not None:
                c871_recasts_left = max(c871_recasts_left, float(tr.limit - tr.triggers_count))

        obs[idx] = float(getattr(sim, "consumed_good_impression_turns", 0) or 0) / 50.0
        obs[idx + 1] = min(2.0, float(extra_turn_rem)) / 2.0
        obs[idx + 2] = c871_in_exhaust
        obs[idx + 3] = min(3.0, float(c871_recasts_left)) / 3.0
        obs[idx + 4] = min(2.0, float(getattr(sim, "extra_turns_granted", 0) or 0)) / 2.0
        idx += 5

        # 3g. #146 花海佑芽 (#459/#460 アイドル博士の必需品, #845/#846 これぞアイドル！) (3 dims)
        ume146_item_rem = 0
        ume146_active_parity = 0.0
        active_gi_counters = getattr(sim, "p_item_active_gi_counters", None) or {}
        for it in (sim.config.p_items or ()):
            n_act = int(getattr(it, "trigger_every_n_active_cards", 0) or 0)
            if (
                it.mode == "stage"
                and n_act > 0
                and (int(getattr(it, "require_min_gi", 0) or 0) > 0 or int(getattr(it, "grant_indirect_gi", 0) or 0) > 0)
            ):
                lim = it.max_triggers if it.max_triggers is not None else 2
                rem_u = max(0, lim - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
                ume146_item_rem += rem_u
                if rem_u > 0 and (int(active_gi_counters.get(it.item_id, 0) or 0) % n_act) == (n_act - 1):
                    ume146_active_parity = 1.0
        c845_pending_bursts = 0.0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is not None and owner.cfg.base_id == 845 and tr.phase == "turn":
                c845_pending_bursts += 1.0

        obs[idx] = min(3.0, float(ume146_item_rem)) / 3.0
        obs[idx + 1] = ume146_active_parity
        obs[idx + 2] = min(4.0, float(c845_pending_bursts)) / 4.0
        idx += 3

        # 3h. #125 篠澤広 (#386/#387 みちなるシグナル, #741/#742 心が跳ねるままに) (3 dims)
        buff_cost_procs = sum(
            int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0)
            for it in (sim.config.p_items or ())
            if it.mode == "stage" and bool(getattr(it, "trigger_on_buff_cost_consumed", False))
        )
        obs[idx] = 1.0 if sim.stamina >= max_stam else 0.0
        obs[idx + 1] = (
            1.0
            if float(sim.stamina) >= float(max_stam) * 0.8
            else (0.5 if float(sim.stamina) >= float(max_stam) * 0.5 else 0.0)
        )
        obs[idx + 2] = min(10.0, float(buff_cost_procs)) / 10.0
        idx += 3

        # 3i. New Sense idols (#164/#166/#167 氷渡香名江・雨夜燕: Metamorphosis, ScoreDebuff, #520/#521, #929/#930) (6 dims)
        tsubame167_item_rem = 0
        tsubame167_parity = 0.0
        mc_counters = getattr(sim, "p_item_mental_conc_counters", None) or {}
        for it in (sim.config.p_items or ()):
            n_mc = int(getattr(it, "trigger_every_n_mental_cards", 0) or 0)
            if it.mode == "stage" and n_mc > 0:
                lim = it.max_triggers if it.max_triggers is not None else 3
                rem_t = max(0, lim - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
                tsubame167_item_rem += rem_t
                if rem_t > 0:
                    cur_mc = int(mc_counters.get(it.item_id, 0) or 0) % n_mc
                    tsubame167_parity = max(tsubame167_parity, float(cur_mc) / float(max(1, n_mc - 1)))
        c929_recasts_left = 0.0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is not None and owner.cfg.base_id == 929 and tr.phase == "goodConditionTurnsIncreased" and tr.limit is not None:
                c929_recasts_left = max(c929_recasts_left, float(tr.limit - tr.triggers_count))

        meta_state = getattr(sim, "metamorphosis", "none")
        obs[idx] = 1.0 if meta_state == "metamorphosisPreparation" else 0.0
        obs[idx + 1] = 1.0 if meta_state == "metamorphosisPerformance" else 0.0
        obs[idx + 2] = min(1.0, float(sim.total_score_debuff()))
        obs[idx + 3] = min(3.0, float(tsubame167_item_rem)) / 3.0
        obs[idx + 4] = tsubame167_parity
        obs[idx + 5] = min(2.0, float(c929_recasts_left)) / 2.0
        idx += 6

        # 3j. #140 篠澤広 (#442/#443 すべてを賭けた輝き, #815/#816 わたしだけの思い出, setConcentrationAdditionBuff) (6 dims)
        hiro140_item_rem = 0
        for it in (sim.config.p_items or ()):
            if it.mode == "stage" and float(getattr(it, "trigger_on_pidol_card_min_stamina_pct", 0.0) or 0.0) > 0.0:
                lim = it.max_triggers if it.max_triggers is not None else 3
                hiro140_item_rem += max(0, lim - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
        c815_in_exhaust = 0.0
        c815_uid: Optional[int] = None
        for c in sim.exhaust_pile:
            if c.cfg.base_id == 815:
                c815_in_exhaust = 1.0
                c815_uid = c.uid
                break
        c815_eff_mod = (
            float(sim.card_effect_counters.get(c815_uid, 0) % 2)
            if c815_uid is not None
            else 0.0
        )
        c815_recasts_left = 0.0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is not None and owner.cfg.base_id == 815 and tr.phase == "everyTurn" and tr.limit is not None:
                c815_recasts_left = max(c815_recasts_left, float(tr.limit - tr.triggers_count))

        obs[idx] = min(4.0, float(sim.total_conc_addition_buff())) / 4.0
        obs[idx + 1] = min(5.0, float(sim.buffs.get("costReduction", 0) or 0)) / 5.0
        obs[idx + 2] = min(3.0, float(hiro140_item_rem)) / 3.0
        obs[idx + 3] = c815_in_exhaust
        obs[idx + 4] = c815_eff_mod
        obs[idx + 5] = min(2.0, float(c815_recasts_left)) / 2.0
        idx += 6

        # 3k. #151 秦谷 美鈴 (#475/#476 夏の足音(+)) & concentration effect buff (3 dims)
        has_misuzu151_item = any(
            it.mode == "stage"
            and bool(getattr(it, "trigger_on_buff_cost_consumed", False))
            and int(getattr(it, "require_min_conc", 0) or 0) >= 13
            for it in (sim.config.p_items or ())
        )
        obs[idx] = 1.0 if conc >= 13 else 0.0
        obs[idx + 1] = min(1.0, float(sim.total_conc_effect_buff()))
        obs[idx + 2] = 1.0 if has_misuzu151_item else 0.0
        idx += 3

        # 3l. #114 倉本 千奈 (#346/#347/#27092 届けたい想い(+), #618/#619 世界一の勇気(+)) (2 dims)
        china114_item_rem = 0
        for it in (sim.config.p_items or ()):
            if it.mode == "stage" and int(getattr(it, "trigger_turns_remaining_lte", 0) or 0) > 0:
                lim = it.max_triggers if it.max_triggers is not None else 3
                china114_item_rem += max(0, lim - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
        has_618_unexhausted = 1.0 if any(
            c.cfg.base_id == 618
            for z in (sim.hand, sim.draw_pile, sim.discard_pile)
            for c in z
        ) else 0.0
        obs[idx] = min(3.0, float(china114_item_rem)) / 3.0
        obs[idx + 1] = has_618_unexhausted
        idx += 2

        # 3m. #106 藤田 ことね (#319/#320 しゅきしゅきはーと(+), #588/#589 自己肯定感爆上げ↑↑(+)) (3 dims)
        kotone106_item_rem = sum(
            max(0, (it.max_triggers if it.max_triggers is not None else 1) - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
            for it in (sim.config.p_items or ())
            if (
                it.mode == "stage"
                and bool(getattr(it, "trigger_after_mental_card", False))
                and int(getattr(it, "grant_mental_double_card_effect_ttl", 0) or 0) > 0
            )
        )
        c588_passive_active = 1.0 if any(
            tr.phase == "mentalCardUsed"
            and (tr.limit is None or tr.triggers_count < tr.limit)
            and (tr.ttl is None or tr.ttl >= 0)
            and all_inst.get(tr.owner_uid) is not None
            and all_inst[tr.owner_uid].cfg.base_id == 588
            for tr in sim.triggers
        ) else 0.0
        obs[idx] = 1.0 if kotone106_item_rem > 0 else 0.0
        obs[idx + 1] = 1.0 if sim.has_armed_mental_retrigger() else 0.0
        obs[idx + 2] = c588_passive_active
        idx += 3

        # 3n. #130 花海 咲季 (#402/#403 すべてを超えた先へ(+), #783/#784 鮮やかに咲く花(+)) (3 dims)
        c783_active = 0.0
        c783_uid: Optional[int] = None
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is not None and owner.cfg.base_id == 783 and tr.phase == "cardUsed":
                c783_active = 1.0
                c783_uid = owner.uid
                break
        c783_counter = int(sim.card_effect_counters.get(c783_uid, 0) or 0) if c783_uid is not None else 0
        fired_ms = getattr(sim, "p_item_milestones_fired", ()) or ()
        saki130_milestones_rem = sum(
            sum(
                1
                for t_el, _m, _g, _c in (getattr(it, "turn_milestone_triggers", ()) or ())
                if (it.item_id, int(t_el)) not in fired_ms
            )
            for it in (sim.config.p_items or ())
            if it.mode == "stage" and (getattr(it, "turn_milestone_triggers", ()) or ())
        )
        obs[idx] = c783_active
        obs[idx + 1] = float(c783_counter % 3) / 2.0
        obs[idx + 2] = min(2.0, float(saki130_milestones_rem)) / 2.0
        idx += 3

        # 3o. #127 (#393/#394), #134 (#409/#410, #795/#796), #124 (#384/#385) (4 dims)
        ume127_item_cnt = 0
        has_lilja134_item = False
        has_china124_item = False
        for it in (sim.config.p_items or ()):
            if it.mode != "stage":
                continue
            if int(getattr(it, "trigger_every_n_effect_cards", 0) or 0) > 0:
                ume127_item_cnt = int(sim.p_item_effect_card_counters.get(it.item_id, 0) or 0)
            if int(getattr(it, "trigger_on_direct_gc_delta_min", 0) or 0) > 0:
                has_lilja134_item = True
            if bool(getattr(it, "trigger_on_buff_cost_consumed", False)) and int(getattr(it, "require_min_gc", 0) or 0) >= 3:
                has_china124_item = True
        gc_cur = int(buffs.get("goodConditionTurns", 0) or 0)
        c795_turn_pending = 1.0 if any(
            tr.phase == "turn"
            and (tr.limit is None or tr.triggers_count < tr.limit)
            and (tr.ttl is None or tr.ttl >= 0)
            and all_inst.get(tr.owner_uid) is not None
            and all_inst[tr.owner_uid].cfg.base_id == 795
            for tr in sim.triggers
        ) else 0.0
        obs[idx] = float(ume127_item_cnt % 3) / 2.0
        obs[idx + 1] = 1.0 if (has_lilja134_item and conc >= 13) else 0.0
        obs[idx + 2] = c795_turn_pending
        obs[idx + 3] = 1.0 if (has_china124_item and gc_cur >= 3) else 0.0
        idx += 4

        # 3p. #31 (#87/#88), #64 (#180/#181), #79 (#226/#227, #500/#501), #57 (#158/#159) (6 dims)
        ume31_ready = 0.0
        lilja64_rem = 0
        sena79_item_rem = 0
        rinami57_unused = False
        rinami57_max_pct = 0.0
        mot_cur = int(buffs.get("motivation", 0) or 0)
        for it in (sim.config.p_items or ()):
            if it.mode != "stage":
                continue
            lim = it.max_triggers if it.max_triggers is not None else 1
            rem_trig = max(0, lim - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
            if (
                bool(getattr(it, "trigger_after_mental_card", False))
                and int(getattr(it, "require_min_mot", 0) or 0) > 0
                and rem_trig > 0
            ):
                min_m = int(getattr(it, "require_min_mot", 0) or 0)
                ume31_ready = max(ume31_ready, 1.0 if mot_cur >= min_m else 0.5)
            if int(getattr(it, "trigger_after_start_of_turn_min_mot", 0) or 0) > 0:
                lilja64_rem += rem_trig
            if (
                int(getattr(it, "trigger_every_n_active_cards", 0) or 0) > 0
                and int(getattr(it, "require_min_mot", 0) or 0) > 0
            ):
                sena79_item_rem += rem_trig
            if (
                str(getattr(it, "trigger_after_effect_card_name", "") or "").strip() == "fixedStamina"
                and rem_trig > 0
            ):
                rinami57_unused = True
                rinami57_max_pct = max(
                    rinami57_max_pct,
                    float(getattr(it, "grant_gi_pct_of_genki", 0.0) or 0.0),
                )
        c500_eot_ticks = 0.0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is not None and owner.cfg.base_id == 500 and tr.phase == "endOfTurn":
                if tr.limit is not None:
                    c500_eot_ticks += float(max(0, tr.limit - tr.triggers_count))
                else:
                    c500_eot_ticks += 1.0
        obs[idx] = ume31_ready
        obs[idx + 1] = min(3.0, float(lilja64_rem)) / 3.0
        obs[idx + 2] = min(2.0, float(sena79_item_rem)) / 2.0
        obs[idx + 3] = min(8.0, float(c500_eot_ticks)) / 8.0
        obs[idx + 4] = 1.0 if rinami57_unused else 0.0
        obs[idx + 5] = (
            min(100.0, float(sim.genki) * rinami57_max_pct) / 100.0 if rinami57_unused else 0.0
        )
        idx += 6

        # 3q. #118 (#356/#357, prideTurns), #122 (#378/#379), #113 (#343/#344) (6 dims)
        pride_turns = max(0, int(buffs.get("prideTurns", 0) or 0))
        tsubame118_rem = 0
        misuzu122_ready = 0.0
        temari113_rem = 0
        for it in (sim.config.p_items or ()):
            if it.mode != "stage":
                continue
            lim = it.max_triggers if it.max_triggers is not None else 1
            rem_trig = max(0, lim - int(sim.p_item_trigger_counts.get(it.item_id, 0) or 0))
            if int(getattr(it, "trigger_on_direct_mot_min_genki", 0) or 0) > 0:
                tsubame118_rem += rem_trig
            min_gi_sot = int(getattr(it, "trigger_start_of_turn_min_gi", 0) or 0)
            if min_gi_sot > 0 and rem_trig > 0:
                misuzu122_ready = max(misuzu122_ready, 1.0 if gi >= min_gi_sot else 0.5)
            if (
                int(getattr(it, "trigger_on_nth_card_in_turn", 0) or 0) == 2
                and float(getattr(it, "grant_gi_gain_buff", 0.0) or 0.0) > 0.0
            ):
                temari113_rem += rem_trig
        misuzu122_mental_mot_rem = 0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            if tr.owner_uid in (-378, -379) and tr.phase == "mentalCardUsed":
                lim_tr = tr.limit if tr.limit is not None else 5
                misuzu122_mental_mot_rem += max(0, lim_tr - int(tr.triggers_count or 0))
        obs[idx] = min(6.0, float(pride_turns)) / 6.0
        obs[idx + 1] = (min(min(max(0, gi), max(0, mot_cur)) * 0.02, 0.5) / 0.5) if pride_turns > 0 else 0.0
        obs[idx + 2] = min(2.0, float(tsubame118_rem)) / 2.0
        obs[idx + 3] = misuzu122_ready
        obs[idx + 4] = min(5.0, float(misuzu122_mental_mot_rem)) / 5.0
        obs[idx + 5] = min(2.0, float(temari113_rem)) / 2.0
        idx += 6

        # 3r. Universal Sense P-item & state features (6 dims)
        dsl_p_item_rem_triggers = 0
        for tr in sim.triggers:
            if tr.p_item_id is not None and tr.limit is not None:
                if tr.ttl is not None and tr.ttl < 0:
                    continue
                dsl_p_item_rem_triggers += max(0, int(tr.limit) - int(tr.triggers_count or 0))
        obs[idx] = min(
            1.0,
            float(getattr(sim, "consumed_stamina", 0) or 0) / float(max(1, int(sim.max_stamina or 1))),
        )
        obs[idx + 1] = 1.0 if float(sim.stamina) <= float(sim.max_stamina) * 0.5 else 0.0
        obs[idx + 2] = min(3.0, float(int(buffs.get("doubleBuffCostTurns", 0) or 0))) / 3.0
        obs[idx + 3] = min(3.0, float(int(buffs.get("nullifyGenkiTurns", 0) or 0))) / 3.0
        obs[idx + 4] = min(5.0, float(dsl_p_item_rem_triggers)) / 5.0
        obs[idx + 5] = min(4.0, float(sim.pending_extra_turns())) / 4.0
        idx += 6

        # 3s. Debuffs, play-lock & motivation gain buff state (7 dims)
        obs[idx] = min(5.0, float(int(buffs.get("poorConditionTurns", 0) or 0))) / 5.0
        obs[idx + 1] = min(5.0, float(int(buffs.get("uneaseTurns", 0) or 0))) / 5.0
        obs[idx + 2] = min(3.0, float(int(buffs.get("noActiveTurns", 0) or 0))) / 3.0
        obs[idx + 3] = min(3.0, float(int(buffs.get("noMentalTurns", 0) or 0))) / 3.0
        obs[idx + 4] = min(3.0, float(int(buffs.get("noCardUseTurns", 0) or 0))) / 3.0
        obs[idx + 5] = min(5.0, float(int(buffs.get("costIncrease", 0) or 0))) / 5.0
        obs[idx + 6] = min(2.0, max(0.0, float(sim.total_mot_gain_buff()))) / 2.0
        idx += 7

        # 3t. Delayed genki burst & startOfTurn genki-score triggers (#771/#772 せのびの魔法 & #516/#517 デイドリーミング) (4 dims)
        eff_rem_3t = max(1, int(sim.effective_turns_remaining()))
        rem_future_turns = max(0, eff_rem_3t - 1)
        senobi_genki_ticks_eff = 0.0
        senobi_live_burst_mult = 0.0
        senobi_live_burst_eta = 0.0
        daydream_eff_ticks = 0.0
        for tr in sim.triggers:
            if tr.limit is not None and tr.triggers_count >= tr.limit:
                continue
            if tr.ttl is not None and tr.ttl < 0:
                continue
            owner = all_inst.get(tr.owner_uid)
            if owner is None:
                continue
            bid = owner.cfg.base_id
            if bid == 771:
                if tr.phase == "startOfTurn":
                    lim_s = int(tr.limit) if tr.limit is not None else 3
                    left_s = max(0, lim_s - int(tr.triggers_count or 0))
                    senobi_genki_ticks_eff += float(min(left_s, rem_future_turns))
                elif tr.phase == "turn":
                    # delay:3 fires 4 turns after play (`(delay + 2) <= eff_rem` both on play turn and subsequent turns)
                    d_rem = int(tr.delay) if tr.delay is not None else -1
                    turns_to_fire = max(1, d_rem + 2) if d_rem >= 0 else 1
                    if turns_to_fire <= eff_rem_3t:
                        mult_val = 2.8 if owner.cfg.card_id == 772 or owner.cfg.upgraded else 1.8
                        senobi_live_burst_mult += mult_val
                        eta_val = float(max(0, d_rem + 1))
                        if senobi_live_burst_eta <= 0.0 or eta_val < senobi_live_burst_eta:
                            senobi_live_burst_eta = eta_val
            elif bid == 516 and tr.phase == "startOfTurn":
                lim_dd = int(tr.limit) if tr.limit is not None else (4 if owner.cfg.upgraded else 3)
                left_dd = max(0, lim_dd - int(tr.triggers_count or 0))
                daydream_eff_ticks += float(min(left_dd, rem_future_turns))
        obs[idx] = min(6.0, senobi_genki_ticks_eff) / 6.0
        obs[idx + 1] = min(5.6, senobi_live_burst_mult) / 5.6
        obs[idx + 2] = min(4.0, senobi_live_burst_eta) / 4.0
        obs[idx + 3] = min(4.0, daydream_eff_ticks) / 4.0
        idx += 4
        assert idx == self.SCALAR_DIMS == 162

        # 4. Drink counts
        for dr in sim.available_drinks:
            d_pos = self._drink_idx.get(dr.drink_id)
            if d_pos is not None:
                obs[idx + d_pos] += 1.0 / 3.0
        idx += self._num_drinks

        # 5. Card zone multisets (hand_playable, hand_unplayable, draw, discard, exhaust)
        # Iterate sequentially without encoding draw_pile permutation order.
        nc = self._num_cards
        hp_off = idx
        hu_off = idx + nc
        dr_off = idx + 2 * nc
        di_off = idx + 3 * nc
        ex_off = idx + 4 * nc

        for i, c in enumerate(sim.hand):
            slot = self.codec.card_slot_index(c.cfg)
            if 0 <= slot < nc:
                if hp[i]:
                    obs[hp_off + slot] += 1.0
                else:
                    obs[hu_off + slot] += 1.0

        for c in sim.draw_pile:
            slot = self.codec.card_slot_index(c.cfg)
            if 0 <= slot < nc:
                obs[dr_off + slot] += 1.0

        for c in sim.discard_pile:
            slot = self.codec.card_slot_index(c.cfg)
            if 0 <= slot < nc:
                obs[di_off + slot] += 1.0

        for c in sim.exhaust_pile:
            slot = self.codec.card_slot_index(c.cfg)
            if 0 <= slot < nc:
                obs[ex_off + slot] += 1.0

        if self._is_anomaly:
            he_off = idx + 5 * nc
            for c in sim.held_pile:
                slot = self.codec.card_slot_index(c.cfg)
                if 0 <= slot < nc:
                    obs[he_off + slot] += 1.0

            a_off = idx + 6 * nc
            st = str(getattr(sim, "stance", "none") or "none")
            for s_i, s_nm in enumerate(
                ("none", "preservation", "preservation2", "leisure", "strength", "strength2", "fullPower")
            ):
                obs[a_off + s_i] = 1.0 if st == s_nm else 0.0
            obs[a_off + 7] = 1.0 if getattr(sim, "prev_stance", "none") == "fullPower" else 0.0
            fp_chg = int(buffs.get("fullPowerCharge", 0) or 0)
            obs[a_off + 8] = fp_chg / 25.0
            obs[a_off + 9] = 1.0 if fp_chg >= 10 else 0.0
            obs[a_off + 10] = float(fp_chg % 10) / 10.0
            obs[a_off + 11] = float(getattr(sim, "cumulative_full_power_charge", 0) or 0) / 60.0
            obs[a_off + 12] = float(getattr(sim, "enthusiasm", 0) or 0) / 40.0
            obs[a_off + 13] = float(sim.total_enthusiasm_bonus()) / 20.0
            obs[a_off + 14] = float(sim.total_enthusiasm_buff())
            obs[a_off + 15] = 1.0 if int(getattr(sim, "enthusiasm_extension_turns", 0) or 0) > 0 else 0.0
            obs[a_off + 16] = float(sim.total_fp_charge_buff())
            obs[a_off + 17] = float(sim.total_fp_effect_buff())
            obs[a_off + 18] = float(sim.total_strength_effect_buff())
            obs[a_off + 19] = float(int(buffs.get("lockStanceTurns", 0) or 0)) / 3.0
            obs[a_off + 20] = float(len(sim.held_pile)) / 2.0
            obs[a_off + 21] = float(getattr(sim, "preservation_times", 0) or 0) / 8.0
            obs[a_off + 22] = float(getattr(sim, "strength_times", 0) or 0) / 8.0
            obs[a_off + 23] = float(getattr(sim, "full_power_times", 0) or 0) / 6.0

        return obs


class GakumasBattleEnv:
    """Gym-style headless battle environment with canonical action masking."""

    def __init__(
        self,
        config: BattleConfig,
        db: Optional[GakumasDB] = None,
        *,
        score_scale: float = 1_000_000.0,
        record_logs: bool = False,
        prune_dominated_free_actions: bool = True,
        motivation_cost_weight: float = 0.0,
        finisher_play_max_turns_remaining: int = 2,
        include_basic_padding: Optional[bool] = None,
    ):
        self.config = config
        self._owns_db = db is None
        self.db = db or GakumasDB("gakumas_library.db")
        self.score_scale = float(score_scale)
        self.record_logs = record_logs
        self.prune_dominated_free_actions = bool(prune_dominated_free_actions)
        self.motivation_cost_weight = float(motivation_cost_weight)
        self.finisher_play_max_turns_remaining = max(0, int(finisher_play_max_turns_remaining))
        self._prev_mot_potential: float = 0.0
        self._card_cfg_cache: Dict[Tuple[int, Optional[bool], bool, bool], CardConfig] = {}

        self.codec = GakumasActionCodec(
            config,
            db=self.db,
            finisher_play_max_turns_remaining=self.finisher_play_max_turns_remaining,
            include_basic_padding=include_basic_padding,
        )
        self.encoder = GakumasFeatureEncoder(self.codec)
        self.sim: Optional[HeadlessBattleSimulator] = None
        self._last_action_map: Optional[Dict[int, Tuple[str, int]]] = None

    def _motivation_potential(
        self,
        sim: HeadlessBattleSimulator,
        *,
        econ: Optional[Dict[str, int]] = None,
    ) -> float:
        """Zero-terminal PBRS potential encoding Motivation economy health across turns."""
        if self.motivation_cost_weight <= 0.0 or sim.turns_remaining <= 0:
            return 0.0
        econ_d = econ if econ is not None else sim.active_motivation_economy()
        if econ_d["spenders_total_cost"] <= 0:
            return 0.0
        rem_t = min(float(sim.turns_remaining), 8.0)
        target_mot = min(10.0, 2.5 + 0.75 * rem_t)
        mot_eff = float(sim.buffs.get("motivation", 0) or 0) + (4.0 if sim.has_motivation_engine() else 0.0)
        deficit_frac = min(1.0, mot_eff / max(1.0, target_mot)) - 1.0
        brick_pen = -0.25 * min(2, econ_d["unplayable_mot_in_hand"])
        return self.motivation_cost_weight * (rem_t / 8.0) * (deficit_frac + brick_pen)

    @property
    def obs_dim(self) -> int:
        return self.encoder.obs_dim

    @property
    def num_actions(self) -> int:
        return self.codec.num_actions

    def close(self) -> None:
        if self._owns_db:
            self.db.close()

    def __enter__(self) -> "GakumasBattleEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset(self, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        self.sim = HeadlessBattleSimulator(
            self.config,
            db=self.db,
            seed=seed,
            record_logs=self.record_logs,
            card_cfg_cache=self._card_cfg_cache,
        )
        hp = [self.sim.can_play_card(c) for c in self.sim.hand]
        econ = self.sim.active_motivation_economy()
        self._prev_mot_potential = self._motivation_potential(self.sim, econ=econ)
        obs = self.encoder.encode(self.sim, hand_playable=hp, mot_econ=econ)
        mask, action_map = self.codec.legal_mask_and_map(
            self.sim,
            prune_dominated=self.prune_dominated_free_actions,
            hand_playable=hp,
        )
        self._last_action_map = action_map
        return obs, mask

    def step(self, action_id: int) -> Tuple[np.ndarray, np.ndarray, float, bool, Dict[str, Any]]:
        if self.sim is None:
            raise RuntimeError("Environment must be reset() before step()")
        prev_score = self.sim.score
        cached_map = self._last_action_map
        self._last_action_map = None
        if cached_map is not None and action_id in cached_map:
            kind, act_idx = cached_map[action_id]
        else:
            kind, act_idx = self.codec.resolve_action(self.sim, action_id)
        self.sim.step(kind, act_idx)
        done = self.sim.turns_remaining <= 0
        hp = [self.sim.can_play_card(c) for c in self.sim.hand]
        econ = self.sim.active_motivation_economy()
        new_pot = self._motivation_potential(self.sim, econ=econ)
        mot_shaping = new_pot - self._prev_mot_potential
        self._prev_mot_potential = new_pot
        reward = (self.sim.score - prev_score) / self.score_scale + mot_shaping
        obs = self.encoder.encode(self.sim, hand_playable=hp, mot_econ=econ)
        if done:
            mask = np.zeros(self.num_actions, dtype=bool)
            self._last_action_map = {}
        else:
            mask, action_map = self.codec.legal_mask_and_map(
                self.sim,
                prune_dominated=self.prune_dominated_free_actions,
                hand_playable=hp,
            )
            self._last_action_map = action_map
        info = {
            "score": self.sim.score,
            "turn": self.sim.turn,
            "mot_shaping": mot_shaping,
            "motivation": int(self.sim.buffs.get("motivation", 0) or 0),
            "unplayable_mot_in_hand": econ["unplayable_mot_in_hand"],
        }
        return obs, mask, reward, done, info
