"""Local zero-LLM Hybrid Decision Agent (Rule-based produce + PPO+ISMCTS battle)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from demo.core.db import GakumasDB
from demo.core.hif_catalog import ProducePreferences
from demo.core.idol_guides import PIdolGuide, get_p_idol_guide, resolve_p_idol_id
from demo.core.rules import strip_phased_dsl_blocks
from demo.core.tracker import GameStateTracker
from demo.schemas import DecisionResult, LegalAction, ScreenObservation
from demo.sim.battle_simulator import _count_direct_action_lhs
from demo.sim.live_battle_planner import (
    LiveBattlePlanner,
    LiveBattlePlannerConfig,
    normalize_ismcts_backend,
    normalize_ppo_backend,
)

logger = logging.getLogger(__name__)


def _count_direct_score_hits(row: Optional[Dict[str, Any]], dsl_text: str = "") -> int:
    """Count direct (non-`at:` phase, non-`g.score+=` growth) `score += ...` hits on a card."""
    if isinstance(row, dict):
        raw_pe = row.get("parsed_effects_json")
        if raw_pe:
            try:
                pe = json.loads(raw_pe) if isinstance(raw_pe, str) else raw_pe
                if isinstance(pe, dict):
                    return _count_direct_action_lhs(pe.get("actions"), "score")
            except Exception:
                pass
    top_before_at = (dsl_text or "").split("at:", 1)[0]
    return len(re.findall(r"(?<![a-zA-Z.])score\s*\+=", top_before_at, flags=re.IGNORECASE))


_EFFECT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "goodImpressionTurns": (
        "goodimpressionturns",
        "goodimpression",
        "好印象",
        "効果増加",
        "毎ターン",
    ),
    "motivation": (
        "motivation",
        "やる気",
        "干劲",
        "元気",
        "元气",
    ),
    "goodConditionTurns": (
        "goodconditionturns",
        "perfectcondition",
        "好調",
        "絶好調",
        "绝好调",
        "好调",
    ),
    "concentration": (
        "concentration",
        "集中",
    ),
    "fullPower": (
        "fullpower",
        "fullpowerpoint",
        "fullpowercharge",
        "全力",
        "強気",
        "温存",
    ),
    "fullPowerPoint": (
        "fullpower",
        "fullpowerpoint",
        "fullpowercharge",
        "全力",
        "強気",
        "温存",
    ),
    "fullPowerCharge": (
        "fullpowercharge",
        "fullpower",
        "全力",
        "強気",
        "温存",
    ),
    "strength": (
        "strength",
        "強気",
        "全力",
    ),
    "preservation": (
        "preservation",
        "温存",
        "全力",
    ),
}

_SECONDARY_EFFECT_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "goodImpressionTurns": ("やる気", "motivation", "元気", "使用数", "cardusesremaining", "draw"),
    "motivation": ("元気", "ブロック", "使用数", "draw"),
    "goodConditionTurns": ("集中", "使用数", "draw"),
    "concentration": ("好調", "絶好調", "使用数", "draw"),
    "fullPower": ("強気", "温存", "使用数", "draw"),
    "fullPowerPoint": ("強気", "温存", "使用数", "draw"),
    "fullPowerCharge": ("強気", "温存", "使用数", "draw"),
    "strength": ("全力", "温存", "使用数", "draw"),
    "preservation": ("全力", "強気", "使用数", "draw"),
}


STAT_CAP = 3200
STAT_NEAR_CAP = 3050

_CORE_KEEP_CARD_IDS = frozenset({
    272, 273, 360, 361, 464, 465, 500, 501, 614, 615, 632, 633, 729, 730,
    919, 920, 921, 922, 923, 924, 925, 926, 927, 928, 929, 930, 933, 934,
    807, 808, 809, 810, 815, 816, 817, 818, 819, 820, 821, 822, 835, 845, 846, 853, 861, 862, 871, 872, 873, 874, 875, 741, 742, 158, 159, 126, 127, 128, 129, 296, 297, 298, 299,
    170, 171, 172, 173, 174, 175, 178, 179, 304, 305, 520, 521, 588, 589, 616, 617, 618, 619,
    162, 163, 584, 585, 743, 744, 771, 772,
    728, 777, 778, 136, 137, 710, 711, 98, 99, 130, 131, 138, 139,
    180, 181, 724, 725, 739, 740, 755, 756, 763, 764, 781, 783, 784, 795, 796, 799, 800, 854, 876,
    # Sense signature cards (SSR/SR/R + Legend #830/#837, excluding trouble #23 眠気)
    182, 183, 184, 185, 188, 189, 194, 195, 198, 199,
    200, 201, 202, 203, 206, 207, 212, 213, 216, 217, 218, 219,
    220, 221, 224, 225, 230, 231, 234, 235, 278, 279, 284, 285,
    308, 309, 312, 313, 316, 317, 326, 327, 328, 329, 330, 331, 332, 333, 342, 343, 346, 347, 350, 351, 358, 359, 362, 363,
    460, 461, 468, 469, 470, 471, 478, 479, 488, 489,
    524, 525, 536, 537, 562, 563, 566, 567, 574, 575, 580, 581,
    610, 611, 622, 623, 640, 641,
    811, 812, 813, 814, 825, 826, 830, 837, 843, 844, 859, 860, 865, 866, 869, 870, 883, 884, 909, 910,
    936, 937, 938, 939, 946, 947, 948, 949, 950, 951,
    # Logic signature cards (SSR/SR/R + Legend #831/#832/#833 + #126 extra #757/#758, excluding April Fools #132)
    186, 187, 190, 191, 192, 193, 196, 197,
    204, 205, 208, 209, 210, 211, 214, 215, 222, 223, 226, 227, 228, 229, 232, 233, 264, 265, 268, 269, 270, 271, 280, 281, 286, 287,
    314, 315, 320, 321, 322, 323, 324, 325, 334, 335, 336, 337, 344, 345, 348, 349, 354, 355, 356, 357,
    458, 459, 472, 473, 482, 483, 484, 485, 490, 491,
    506, 507, 532, 533, 534, 535, 564, 565, 568, 569, 570, 571, 572, 573, 578, 579,
    600, 601, 602, 603, 606, 607, 630, 631,
    757, 758, 765, 766, 831, 832, 833, 867, 868, 887, 888, 940, 941, 952, 953, 954, 955, 956, 957, 958, 959,
    # Anomaly signature cards (all 97 across 42 P-idols, incl. Legends #829/#834/#836/#838/#935)
    446, 447, 448, 449, 450, 451, 466, 467, 476, 477, 480, 481, 486, 487, 492, 493, 494, 495,
    504, 505, 510, 511, 514, 515, 522, 523, 526, 527, 538, 539, 540, 541, 542, 543, 544, 545,
    560, 561, 576, 577, 582, 583, 604, 605, 612, 613, 628, 629, 634, 635, 638, 639,
    735, 736, 767, 768, 793, 794, 797, 798, 803, 804, 827, 828, 829, 834, 836, 838, 839, 840,
    847, 848, 849, 850, 851, 852, 857, 858, 877, 878, 881, 882, 911, 912, 913, 914, 915, 916, 917, 918, 931, 932, 935,
    942, 943, 944, 945,
    # Core Anomaly Full-Power & Engine Legends/SSRs/SRs
    721, 727, 787, 788,
    388, 389, 414, 415, 424, 425, 428, 429, 434, 435, 438, 439, 440, 441, 444, 445,
    546, 547, 550, 551, 552, 553, 590, 591, 594, 595, 702, 703, 716, 717, 718, 719,
    753, 754, 779, 780, 841, 842, 879, 880, 905, 906,
})
_CORE_KEEP_BASE_IDS = frozenset({
    272, 360, 464, 500, 614, 632, 729,
    919, 921, 923, 925, 927, 929, 933, 807, 809, 815, 817, 819, 821, 835, 845, 853, 861, 871, 873, 875, 741, 158, 126, 128, 296, 298, 170, 172, 174, 178, 304, 520, 588, 616, 618,
    728, 777, 136, 710, 98, 130, 138, 180, 724, 725, 739, 755, 763, 781, 783, 795, 799, 854, 876,
    162, 584, 743, 771,
    # Sense signature base IDs (SSR/SR/R + Legend #830/#837, excluding trouble #23 眠気)
    182, 184, 188, 194, 198, 200, 202, 206, 212, 216, 218, 220, 224, 230, 234, 278, 284,
    308, 312, 316, 326, 328, 330, 332, 342, 346, 350, 358, 362,
    460, 468, 470, 478, 488, 524, 536, 562, 566, 574, 580, 610, 622, 640,
    811, 813, 825, 830, 837, 843, 859, 865, 869, 883, 909, 936, 938, 946, 948, 950,
    # Logic signature base IDs (SSR/SR/R + Legend #831/#832 + #126 extra #757, excluding April Fools #132)
    186, 190, 192, 196, 204, 208, 210, 214, 222, 226, 228, 232, 264, 268, 270, 280, 286,
    314, 320, 322, 324, 334, 336, 344, 348, 354, 356,
    458, 472, 482, 484, 490, 506, 532, 534, 564, 568, 570, 572, 578, 600, 602, 606, 630,
    757, 765, 831, 832, 867, 887, 940, 952, 954, 956, 958,
    # Anomaly signature & Full-Power core base IDs
    446, 448, 450, 466, 476, 480, 486, 492, 494, 504, 510, 514, 522, 526, 538, 540, 542, 544,
    560, 576, 582, 604, 612, 628, 634, 638, 735, 767, 793, 797, 803, 827, 829, 834, 836, 838, 839,
    847, 849, 851, 857, 877, 881, 911, 913, 915, 917, 931, 935, 942, 944,
    721, 727, 787, 788,
    388, 414, 424, 428, 434, 438, 440, 444, 546, 550, 552, 590, 594, 702, 716, 718, 753, 779, 841, 879, 905,
})
_ELITE_LOGIC_ACTIVE_BASE_IDS = frozenset({
    729, 921, 809, 845, 873, 741, 777, 304, 781, 584, 743, 771, 940, 958,
})
_FORBIDDEN_BASE_IDS_BY_P_IDOL: Dict[int, frozenset] = {
    # [ガラクタロード] 秦谷 美鈴 (logic / GI): #152/#153 届いて！ (clears shield) and #426/#427 キセキの魔法 (HP cost & 眠気 synergy)
    163: frozenset({152, 426}),
}
_FORBIDDEN_NAME_TOKENS_BY_P_IDOL: Dict[int, Tuple[str, ...]] = {
    163: ("届いて", "キセキの魔法"),
}
_BANNED_DRINK_IDS = frozenset({19})  # #19 初星スペシャル青汁 (random SSR generation banned)
_FORBID_REMOVE_LIMIT_CUSTOMIZE_BASE_IDS = frozenset({604, 915, 917, 942, 946, 952, 956})
_FORBID_REMOVE_LIMIT_CUSTOMIZE_NAMES: Tuple[str, ...] = (
    "でこれーとまじっく",
    "なにかを続ける尊さ",
    "わずかずつの歩み",
    "未来に向かうために",
    "叶えた夢は、いまも",
    "夢みたいな現実",
    "ぜんぶを掴み取って",
)
_BATTLE_SELECT_CONFIRM_NAMES: Tuple[str, ...] = ("移動する", "使用する", "決定", "選択する")
_BATTLE_SELECT_TARGETS: Tuple[str, ...] = ("hand", "held", "use_selected", "buff_selected")


class LocalHybridDecisionAgent:
    """
    100% local, zero-LLM offline hybrid decision agent (PPO+SO-ISMCTS & domain heuristics).
    - Home -> Produce -> Home termination guard
    - Setup (`H.I.F 本戦`, `1.アイドル選択`, `2.開始確認`) without spending Jewels or retiring
    - Produce Schedule: unconditionally prioritizes SP courses (`is_sp` / `SP`), balanced by idol stats
    - Card Rewards & Events: aligns with P-Idol `recommended_effect` (e.g. `goodImpressionTurns`) + PIdolGuide
    - Shop (`相談` / `インターバル`): strictly forbids buying/adding new skill cards
    - Battle Turn: Maskable PPO + Online SO-ISMCTS via `LiveBattlePlanner`
    """

    MIN_STAT_FLOOR: int = 1150

    def __init__(
        self,
        db: Optional[GakumasDB] = None,
        planner_cfg: Optional[LiveBattlePlannerConfig] = None,
        library_out_path: Optional[Union[str, Path]] = None,
        preferences: Optional[Union[ProducePreferences, Dict[str, Any]]] = None,
        ppo_backend: Optional[str] = None,
        ismcts_backend: Optional[str] = None,
        configured_idol_stats: Optional[Dict[str, int]] = None,
    ):
        self._owns_db = db is None
        self.db = db or GakumasDB("gakumas_library.db")
        self.is_client_available = True
        self.tracker: Optional[GameStateTracker] = None
        self.library_out_path = Path(library_out_path) if library_out_path else None
        effective_planner_cfg = planner_cfg
        if ppo_backend is not None:
            if effective_planner_cfg is None:
                effective_planner_cfg = LiveBattlePlannerConfig(ppo_backend=normalize_ppo_backend(ppo_backend))
            else:
                effective_planner_cfg.ppo_backend = normalize_ppo_backend(ppo_backend)
        if ismcts_backend is not None:
            if effective_planner_cfg is None:
                effective_planner_cfg = LiveBattlePlannerConfig(
                    ismcts_backend=normalize_ismcts_backend(ismcts_backend)
                )
            else:
                effective_planner_cfg.ismcts_backend = normalize_ismcts_backend(ismcts_backend)
        self.battle_planner = LiveBattlePlanner(db=self.db, cfg=effective_planner_cfg)

        self.preferences: ProducePreferences = ProducePreferences()
        self._priority_card_ids: Set[int] = set()
        self._priority_card_base_ids: Set[int] = set()
        self._avoid_card_ids: Set[int] = set()
        self._avoid_card_base_ids: Set[int] = set()
        self._keep_card_ids: Set[int] = set()
        self._keep_card_base_ids: Set[int] = set()
        self._card_score_overrides_exact: Dict[int, int] = {}
        self._card_score_overrides_by_base: Dict[int, int] = {}
        self._preferred_drink_ids: Set[int] = set()
        self._banned_drink_ids: Set[int] = {19}
        self._banned_drink_names: Tuple[str, ...] = ("初星スペシャル青汁", "青汁")

        self._has_entered_produce: bool = False
        self._has_seen_produce_setup: bool = False
        self._produce_event_seen_count: int = 0
        self._last_schedule_activity: str = ""
        self._last_schedule_sp_attr: Optional[Tuple[int, str]] = None
        self._last_event_previewed_slot: Optional[int] = None
        self._event_recent_preview_slots: List[int] = []
        self._configured_idol_stats: Optional[Dict[str, int]] = None
        self._explicit_stat_order: Optional[Tuple[str, str, str]] = None
        if isinstance(configured_idol_stats, dict) and configured_idol_stats:
            self.set_configured_idol_stats(configured_idol_stats)
        self._reward_preview_count: int = 0
        self._last_reward_sig: Optional[Tuple[Any, ...]] = None
        self._reward_seen_slots: Dict[int, Tuple[int, Optional[int], str]] = {}
        self._reward_slot_attempts: Dict[int, int] = {}
        self._reward_visited_grid_slots: Set[int] = set()
        self._reward_cancel_attempts: int = 0
        self._reward_grid_scores: Dict[int, int] = {}
        self._last_clicked_grid_slot: Optional[int] = None
        self._reward_grid_request_scroll: Optional[str] = None
        self._reward_grid_can_flip_scroll: bool = False
        self._reward_reroll_attempts: int = 0
        self._came_from_change_pickup: bool = False
        self._pending_change_gain_card_id: Optional[int] = None
        self._pending_change_gain_base_id: Optional[int] = None
        self._customize_clicked_tiles: Set[str] = set()
        self._customize_cards_tried: int = 0
        self._customize_done_count: int = 0
        self._customize_target_card_id: Optional[int] = None
        self._customize_target_card_name: str = ""
        self._shop_customize_authorized: bool = False
        self._shop_card_popup_guard: bool = False
        self._shop_expecting_drink_confirm: bool = False
        self._shop_pending_drink_id: Optional[int] = None
        self._shop_bought_drink_ids: List[int] = []
        self._shop_expecting_priority_card_confirm: Optional[int] = None
        self._shop_expecting_priority_card_is_change: bool = False
        self._shop_attempted_drink_ids: Set[int] = set()
        self._shop_attempted_card_ids: Set[int] = set()
        self._shop_clicked_slots: Set[str] = set()
        self._shop_drink_slot_retry_counts: Dict[str, int] = {}
        self._shop_noop_features: Set[str] = set()
        self._shop_last_clicked_feature: Optional[str] = None
        self._shop_last_points: Optional[int] = None
        self._shop_refresh_count: int = 0
        self._shop_refresh_noop_streak: int = 0
        self._shop_last_week: Optional[int] = None
        self._shop_visit_count: int = 0
        self._in_shop_visit: bool = False
        self._first_shop_delete_done: bool = False
        self._expecting_drink_discard: bool = False
        self._drink_keep_toggle_attempts: Dict[int, int] = {}
        self._banned_drink_discard_attempts: int = 0
        self._banned_drink_discard_ctx: Optional[Tuple[str, int]] = None
        self._pending_rest_hp_recheck: bool = False
        self._rest_hp_recheck_confirmed: bool = False
        self._rest_hp_recheck_week: Optional[int] = None
        self._rest_hp_recheck_cancels: int = 0
        self._w6_rest_cancel_count: int = 0
        self._last_battle_played_card_id: int = 0
        self._last_battle_played_base_id: int = 0
        self._pre_play_held_card_ids: List[int] = []
        self._active_battle_multi_select_max: int = 0
        self.set_preferences(preferences)

    def _resolve_card_base_id(self, card_id: Optional[int], base_id: int = 0) -> int:
        if base_id and int(base_id) > 0:
            return int(base_id)
        cid_i = int(card_id or 0)
        if cid_i <= 0:
            return 0
        row = self.db.get_card_by_id(cid_i)
        return int(row.get("base_id") or cid_i) if row else cid_i

    def _expand_card_ids_and_bases(self, card_ids: Sequence[int]) -> Tuple[Set[int], Set[int]]:
        cids: Set[int] = set()
        bases: Set[int] = set()
        for raw_cid in card_ids or ():
            try:
                cid = int(raw_cid)
            except (TypeError, ValueError):
                continue
            if cid <= 0:
                continue
            cids.add(cid)
            row = self.db.get_card_by_id(cid)
            if row:
                base_id = int(row.get("base_id") or cid)
                bases.add(base_id)
                cids.add(base_id)
                if row.get("upgraded_id"):
                    cids.add(int(row["upgraded_id"]))
                if base_id != cid:
                    base_row = self.db.get_card_by_id(base_id)
                    if base_row and base_row.get("upgraded_id"):
                        cids.add(int(base_row["upgraded_id"]))
            else:
                bases.add(cid)
        return cids, bases

    def set_preferences(
        self,
        preferences: Optional[Union[ProducePreferences, Dict[str, Any]]],
    ) -> None:
        """Apply user card/drink preferences cleanly to agent & battle planner."""
        prefs = (
            preferences
            if isinstance(preferences, ProducePreferences)
            else ProducePreferences.from_dict(preferences)
        )
        self.preferences = prefs
        self._priority_card_ids, self._priority_card_base_ids = self._expand_card_ids_and_bases(
            prefs.priority_card_ids
        )
        self._avoid_card_ids, self._avoid_card_base_ids = self._expand_card_ids_and_bases(
            prefs.avoid_card_ids
        )
        self._keep_card_ids, self._keep_card_base_ids = self._expand_card_ids_and_bases(
            prefs.keep_card_ids
        )
        self._card_score_overrides_exact = {
            int(k): int(v) for k, v in (prefs.card_score_overrides or {}).items() if int(k) > 0
        }
        self._card_score_overrides_by_base = {}
        for raw_k, raw_v in self._card_score_overrides_exact.items():
            b_id = self._resolve_card_base_id(raw_k)
            if b_id > 0:
                self._card_score_overrides_by_base[b_id] = int(raw_v)
        for raw_k, raw_v in self._card_score_overrides_exact.items():
            b_id = self._resolve_card_base_id(raw_k)
            if b_id > 0 and raw_k == b_id:
                self._card_score_overrides_by_base[b_id] = int(raw_v)
        self._preferred_drink_ids = {int(d) for d in prefs.preferred_drink_ids}
        self._banned_drink_ids = {int(d) for d in prefs.banned_drink_ids}
        bnames: List[str] = []
        if 19 in self._banned_drink_ids:
            bnames.extend(["初星スペシャル青汁", "青汁"])
        for did in sorted(self._banned_drink_ids):
            try:
                drow = self.db.get_drink_by_id(did)
                if drow and drow.get("name"):
                    nm = str(drow["name"]).strip()
                    if nm and nm not in bnames:
                        bnames.append(nm)
            except Exception:
                pass
        self._banned_drink_names = tuple(bnames)
        if hasattr(self.battle_planner, "set_banned_drink_ids"):
            self.battle_planner.set_banned_drink_ids(prefs.banned_drink_ids)

    def _is_priority_card(self, card_id: Optional[int], base_id: int = 0) -> bool:
        cid_i = int(card_id or 0)
        b_i = self._resolve_card_base_id(cid_i, base_id=base_id)
        return (cid_i > 0 and cid_i in self._priority_card_ids) or (
            b_i > 0 and b_i in self._priority_card_base_ids
        )

    def _is_avoid_card(self, card_id: Optional[int], base_id: int = 0) -> bool:
        cid_i = int(card_id or 0)
        b_i = self._resolve_card_base_id(cid_i, base_id=base_id)
        return (cid_i > 0 and cid_i in self._avoid_card_ids) or (
            b_i > 0 and b_i in self._avoid_card_base_ids
        )

    def _is_keep_card(self, card_id: Optional[int], base_id: int = 0) -> bool:
        cid_i = int(card_id or 0)
        b_i = self._resolve_card_base_id(cid_i, base_id=base_id)
        return (cid_i > 0 and cid_i in self._keep_card_ids) or (
            b_i > 0 and b_i in self._keep_card_base_ids
        )

    def is_protected_from_removal(
        self,
        card_id: Optional[int],
        *,
        is_customized: bool = False,
        desc: str = "",
        p_idol_id: Optional[int] = None,
        plan: str = "",
    ) -> bool:
        """Return True when a card is locked/customized/signature/memory-hook/core-protected from チェンジ/削除."""
        if is_customized or ("已加点强化" in desc) or ("カスタマイズ済" in desc):
            return True
        cid = int(card_id or 0)
        if cid <= 0:
            return False
        row = self.db.get_card_by_id(cid)
        base_id = int(row.get("base_id") or cid) if row else cid
        if row and (
            row.get("is_signature")
            or str(row.get("rarity") or "").upper() in ("L", "LEGEND")
        ):
            return True
        if (
            self._is_keep_card(cid, base_id=base_id)
            or self._is_priority_card(cid, base_id=base_id)
            or self._get_card_score_override(cid, base_id=base_id) >= 500
        ):
            return True

        family_ids: Set[int] = {cid}
        if base_id > 0:
            family_ids.add(base_id)
        if row and row.get("upgraded_id"):
            family_ids.add(int(row["upgraded_id"]))
        elif base_id > 0 and base_id != cid:
            b_row = self.db.get_card_by_id(base_id)
            if b_row and b_row.get("upgraded_id"):
                family_ids.add(int(b_row["upgraded_id"]))

        tr_custs = (getattr(self.tracker, "card_customizations", None) or {}) if self.tracker is not None else {}
        for fid in family_ids:
            cm = tr_custs.get(fid) or tr_custs.get(str(fid))
            if isinstance(cm, dict) and (cm.get("levels") or cm.get("custom_ids") or cm.get("modifiers")):
                return True

        from demo.core.idol_guides import resolve_card_family_meta

        tracker_hooks = (getattr(self.tracker, "card_memory_hooks", None) or {}) if self.tracker is not None else {}
        hook_meta = resolve_card_family_meta(tracker_hooks, cid, db=self.db)
        if hook_meta.get("has_customization_marker"):
            return True
        eff_pid = p_idol_id if p_idol_id is not None else (
            getattr(self.tracker, "p_idol_id", None) if self.tracker is not None else None
        )
        eff_plan = str(
            plan or (getattr(self.tracker, "plan", "") if self.tracker is not None else "") or ""
        ).strip().lower()
        is_misuzu_logic = (eff_pid in (None, 163)) and (eff_plan == "logic")
        has_real_hook = bool(
            hook_meta.get("force_initial_hand")
            or hook_meta.get("free_extra_use_first_play")
            or int(hook_meta.get("extra_use_limit") or 0) > 0
            or int(hook_meta.get("draw_on_play") or 0) > 0
            or (hook_meta.get("exiles_trouble_on_play") and base_id != 426)
            or (is_misuzu_logic and base_id in (126, 128, 136, 296, 298))
        )
        if has_real_hook:
            deck_count = 0
            if self.tracker is not None and self.tracker.produce_deck:
                for cid_d in self.tracker.produce_deck:
                    cid_di = int(cid_d)
                    if cid_di in family_ids:
                        deck_count += 1
                        continue
                    r_d = self.db.get_card_by_id(cid_di)
                    if r_d and int(r_d.get("base_id") or cid_di) == base_id:
                        deck_count += 1
            if deck_count < 2:
                return True

        if (cid in _CORE_KEEP_CARD_IDS) or (base_id in _CORE_KEEP_BASE_IDS):
            return True

        if eff_pid is not None and base_id > 0:
            from demo.sim.p_item_dsl import get_required_trigger_card_base_ids

            if base_id in get_required_trigger_card_base_ids(eff_pid):
                deck_count_req = 0
                if self.tracker is not None and self.tracker.produce_deck:
                    for cid_d in self.tracker.produce_deck:
                        cid_di = int(cid_d)
                        if cid_di in family_ids:
                            deck_count_req += 1
                            continue
                        r_d = self.db.get_card_by_id(cid_di)
                        if r_d and int(r_d.get("base_id") or cid_di) == base_id:
                            deck_count_req += 1
                if deck_count_req < 2:
                    return True
        return False

    def _get_card_score_override(self, card_id: Optional[int], base_id: int = 0) -> int:
        cid_i = int(card_id or 0)
        if cid_i > 0 and cid_i in self._card_score_overrides_exact:
            return int(self._card_score_overrides_exact[cid_i])
        b_i = self._resolve_card_base_id(cid_i, base_id=base_id)
        if b_i > 0 and b_i in self._card_score_overrides_by_base:
            return int(self._card_score_overrides_by_base[b_i])
        return 0

    def close(self) -> None:
        self.battle_planner.close()
        if self._owns_db:
            self.db.close()

    def bind_tracker(self, tracker: GameStateTracker) -> None:
        """Bind runner's GameStateTracker so produce deck, P-idol, and library are live-accessible."""
        self.tracker = tracker

    def set_configured_idol_stats(
        self,
        idol_stats: Optional[Dict[str, Any]],
        *,
        p_idol_id: Optional[int] = None,
    ) -> None:
        """Store manually configured Vo/Da/Vi target stats to override default character training stat priority."""
        if not isinstance(idol_stats, dict) or not idol_stats:
            self._configured_idol_stats = None
            self._explicit_stat_order = None
            return
        clean: Dict[str, int] = {}
        for k in ("vocal", "dance", "visual"):
            if k in idol_stats and idol_stats[k] is not None:
                try:
                    clean[k] = max(0, min(5000, int(idol_stats[k])))
                except (TypeError, ValueError):
                    pass
        if not clean or max(clean.values(), default=0) <= 0:
            self._configured_idol_stats = None
            self._explicit_stat_order = None
            return
        self._configured_idol_stats = clean
        if p_idol_id is not None:
            from demo.core.idol_guides import derive_stat_order_from_stats, get_idol_stat_order

            eff = derive_stat_order_from_stats(clean, p_idol_id=p_idol_id, db=self.db)
            dflt = get_idol_stat_order(p_idol_id, db=self.db)
            self._explicit_stat_order = eff if eff != dflt else None
        else:
            self._explicit_stat_order = None

    def _get_configured_idol_stats(self) -> Optional[Dict[str, int]]:
        if self._configured_idol_stats:
            return self._configured_idol_stats
        tr_cfg = getattr(self.tracker, "configured_idol_stats", None) if self.tracker is not None else None
        if isinstance(tr_cfg, dict) and tr_cfg:
            return tr_cfg
        return None

    def _get_custom_stat_order(self, p_idol_id: Optional[int]) -> Optional[Tuple[str, str, str]]:
        if self._explicit_stat_order is not None:
            return self._explicit_stat_order
        tr_ord = getattr(self.tracker, "preferred_stat_order", None) if self.tracker is not None else None
        if isinstance(tr_ord, (tuple, list)) and len(tr_ord) == 3:
            return (str(tr_ord[0]), str(tr_ord[1]), str(tr_ord[2]))
        cfg_stats = self._get_configured_idol_stats()
        if cfg_stats:
            from demo.core.idol_guides import derive_stat_order_from_stats, get_idol_stat_order

            eff = derive_stat_order_from_stats(cfg_stats, p_idol_id=p_idol_id, db=self.db)
            dflt = get_idol_stat_order(p_idol_id, db=self.db)
            if eff != dflt:
                return eff
        return None

    def reset_session(self) -> None:
        self._has_entered_produce = False
        self._has_seen_produce_setup = False
        self._produce_event_seen_count = 0
        self._last_schedule_activity = ""
        self._last_schedule_sp_attr = None
        self._last_event_previewed_slot = None
        self._event_recent_preview_slots.clear()
        self._reward_preview_count = 0
        self._last_reward_sig = None
        self._reward_seen_slots.clear()
        self._reward_slot_attempts.clear()
        self._reward_visited_grid_slots.clear()
        self._reward_cancel_attempts = 0
        self._reward_grid_scores.clear()
        self._last_clicked_grid_slot = None
        self._reward_grid_request_scroll = None
        self._active_battle_multi_select_max = 0
        self._reward_grid_can_flip_scroll = False
        self._reward_reroll_attempts = 0
        self._came_from_change_pickup = False
        self._pending_change_gain_card_id = None
        self._pending_change_gain_base_id = None
        self._customize_clicked_tiles.clear()
        self._customize_cards_tried = 0
        self._customize_done_count = 0
        self._customize_target_card_id = None
        self._customize_target_card_name = ""
        self._shop_customize_authorized = False
        self._shop_card_popup_guard = False
        self._shop_expecting_drink_confirm = False
        self._shop_pending_drink_id = None
        self._shop_bought_drink_ids.clear()
        self._shop_expecting_priority_card_confirm = None
        self._shop_expecting_priority_card_is_change = False
        self._shop_attempted_drink_ids.clear()
        self._shop_attempted_card_ids.clear()
        self._shop_clicked_slots.clear()
        self._shop_drink_slot_retry_counts.clear()
        self._shop_noop_features.clear()
        self._shop_last_clicked_feature = None
        self._shop_last_points = None
        self._shop_refresh_count = 0
        self._shop_refresh_noop_streak = 0
        self._shop_refresh_since_purchase = 0
        self._shop_visit_count = 0
        self._in_shop_visit = False
        self._first_shop_delete_done = False
        self._expecting_drink_discard = False
        self._drink_keep_toggle_attempts.clear()
        self._banned_drink_discard_attempts = 0
        self._banned_drink_discard_ctx = None
        self._pending_rest_hp_recheck = False
        self._rest_hp_recheck_confirmed = False
        self._rest_hp_recheck_week = None
        self._rest_hp_recheck_cancels = 0
        self._w6_rest_cancel_count = 0
        self._last_battle_played_card_id = 0
        self._last_battle_played_base_id = 0
        self._pre_play_held_card_ids.clear()
        self._active_battle_multi_select_max = 0
        self.battle_planner.reset_session()

    def cancel_pretrain(self, reason: str = "") -> bool:
        return self.battle_planner.cancel_pretrain(reason)

    def reset_battle(self) -> None:
        self._last_battle_played_card_id = 0
        self._last_battle_played_base_id = 0
        self._pre_play_held_card_ids.clear()
        self._active_battle_multi_select_max = 0
        self.battle_planner.reset_battle()

    def notify_battle_action(self, action: Optional[LegalAction]) -> None:
        if action is not None and action.action_type == "play_card":
            p = action.payload or {}
            cid = int(p.get("card_id") or 0)
            bid = int(p.get("base_id") or 0) or (self._resolve_card_base_id(cid) if cid > 0 else 0)
            sim = getattr(self.battle_planner, "_sim", None)
            self._last_battle_played_card_id = cid
            self._last_battle_played_base_id = bid
            self._pre_play_held_card_ids = [
                int(c.cfg.card_id)
                for c in (getattr(sim, "held_pile", None) or ())
                if getattr(c, "cfg", None) is not None and int(getattr(c.cfg, "card_id", 0) or 0) > 0
            ]
            self._active_battle_multi_select_max = 2 if bid in (753, 935) else 0
        elif action is not None:
            self._last_battle_played_card_id = 0
            self._last_battle_played_base_id = 0
            self._pre_play_held_card_ids.clear()
            self._active_battle_multi_select_max = 0
        self.battle_planner.notify_action_executed(action)

    def export_session(self) -> Dict[str, Any]:
        return {
            "has_entered_produce": self._has_entered_produce,
            "reward_preview_count": self._reward_preview_count,
        }

    def load_session(self, state: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(state, dict):
            return False
        self._has_entered_produce = bool(state.get("has_entered_produce", False))
        self._reward_preview_count = int(state.get("reward_preview_count", 0) or 0)
        return True

    def get_session_stats(self) -> Dict[str, Any]:
        return {"engine": "hybrid_ppo_ismcts", "turns": 0}

    def _resolve_idol_and_effect(
        self,
        obs: Optional[ScreenObservation],
        p_idol_id: Optional[int] = None,
    ) -> Tuple[Optional[int], Optional[str], Optional[PIdolGuide]]:
        pid = p_idol_id
        if pid is None and self.tracker is not None:
            pid = self.tracker.p_idol_id
        if pid is None:
            pid = resolve_p_idol_id(
                plan=(obs.plan if obs else "logic"),
                p_idol_id=None,
                deck_ids=getattr(self.tracker, "produce_deck", None),
                hand_cards=(obs.cards if obs else None),
                default_logic_to_sekirara=False,
            )

        rec_eff: Optional[str] = None
        if pid is not None:
            if int(pid) == 92:
                # #92 [ゆっくり、一歩ずつ] 秦谷 美鈴 (SR) is a 強気 (strength) axis idol (override DB preservation).
                rec_eff = "strength"
            else:
                p_row = self.db.get_p_idol_by_id(int(pid))
                if p_row and p_row.get("recommended_effect"):
                    rec_eff = str(p_row["recommended_effect"])

        guide = get_p_idol_guide(pid)
        if not rec_eff and guide is not None:
            rec_eff = guide.recommended_effect
        if not rec_eff and self.tracker is not None and getattr(self.tracker, "recommended_effect", None):
            rec_eff = str(self.tracker.recommended_effect)
        if not rec_eff and self.tracker is not None and getattr(self.tracker, "produce_deck", None):
            # Fallback: infer dominant sub-plan from known deck cards when p_idol_id is unknown
            eff_votes: Dict[str, int] = {}
            for cid_d in self.tracker.produce_deck:
                c_row = self.db.get_card_by_id(int(cid_d))
                if not c_row:
                    continue
                c_effs = " ".join(str(x) for x in (c_row.get("effects") or []))
                c_dsl = str(c_row.get("actions_dsl") or "")
                c_blob = f"{c_effs} {c_dsl}"
                for eff_key in (
                    "goodImpressionTurns",
                    "motivation",
                    "goodConditionTurns",
                    "concentration",
                    "strength",
                    "preservation",
                    "fullPower",
                ):
                    if eff_key in c_blob:
                        eff_votes[eff_key] = eff_votes.get(eff_key, 0) + 1
            if eff_votes:
                rec_eff = max(eff_votes.items(), key=lambda kv: kv[1])[0]
        return pid, rec_eff, guide

    def _effective_p_idol_id(
        self,
        p_idol_id: Optional[int] = None,
        guide: Optional[PIdolGuide] = None,
    ) -> Optional[int]:
        if p_idol_id is not None:
            return int(p_idol_id)
        if guide is not None and getattr(guide, "p_idol_id", None) is not None:
            return int(guide.p_idol_id)
        if self.tracker is not None and getattr(self.tracker, "p_idol_id", None) is not None:
            return int(self.tracker.p_idol_id)
        return None

    def _is_forbidden_card(
        self,
        *,
        card_id: Optional[int],
        base_id: int = 0,
        cname: str = "",
        title: str = "",
        p_idol_id: Optional[int] = None,
        guide: Optional[PIdolGuide] = None,
    ) -> bool:
        cid_i = int(card_id) if card_id else 0
        b_i = self._resolve_card_base_id(cid_i, base_id=base_id)
        if self._is_avoid_card(cid_i, base_id=b_i):
            return True
        pid = self._effective_p_idol_id(p_idol_id=p_idol_id, guide=guide)
        if pid is None:
            return False
        forb_bases = _FORBIDDEN_BASE_IDS_BY_P_IDOL.get(pid)
        if forb_bases:
            if b_i in forb_bases or cid_i in forb_bases or (pid == 163 and cid_i in (152, 153, 426, 427)):
                return True
        forb_names = _FORBIDDEN_NAME_TOKENS_BY_P_IDOL.get(pid, ())
        nm_chk = f"{cname} {title}"
        return any(tok in nm_chk for tok in forb_names)

    def _is_trouble_card_id(self, card_id: Optional[int]) -> bool:
        if not card_id:
            return False
        cid_i = int(card_id)
        if cid_i == 23:
            return True
        row = self.db.get_card_by_id(cid_i)
        if not row:
            return False
        return (
            str(row.get("type") or "").lower() == "trouble"
            or str(row.get("rarity") or "").upper() == "T"
        )

    def _deck_has_trouble_card(self) -> bool:
        deck_ids = list(getattr(self.tracker, "produce_deck", []) or []) if self.tracker is not None else []
        return any(self._is_trouble_card_id(cid_d) for cid_d in deck_ids)

    def _count_memory_trouble_exiles(self, deck_ids: Sequence[int]) -> int:
        """Count distinct memory abilities with `exiles_trouble_on_play` (each exiles 1 trouble per battle)."""
        tracker_hooks = (getattr(self.tracker, "card_memory_hooks", None) or {}) if self.tracker is not None else {}
        if not isinstance(tracker_hooks, dict) or not tracker_hooks:
            return 0
        deck_exact_ids: Set[int] = set()
        deck_base_ids: Set[int] = set()
        non_trouble_cnt = 0
        for cid_d in deck_ids or ():
            try:
                ci = int(cid_d)
            except (TypeError, ValueError):
                continue
            if ci <= 0:
                continue
            deck_exact_ids.add(ci)
            if not self._is_trouble_card_id(ci):
                non_trouble_cnt += 1
            row_d = self.db.get_card_by_id(ci)
            deck_base_ids.add(int(row_d.get("base_id") or ci) if row_d else ci)
        # If the full starting deck has been scanned (>=4 non-trouble cards), ensure each hooked card family
        # is still present in the player's deck (so swapped/deleted memory cards don't over-count).
        deck_populated = non_trouble_cnt >= 4
        counted_families: Set[int] = set()
        total = 0
        for raw_k, meta in tracker_hooks.items():
            if not isinstance(meta, dict) or not meta.get("exiles_trouble_on_play"):
                continue
            try:
                hk_id = int(raw_k)
            except (TypeError, ValueError):
                continue
            if hk_id <= 0:
                continue
            row_h = self.db.get_card_by_id(hk_id)
            base_h = int(row_h.get("base_id") or hk_id) if row_h else hk_id
            if base_h in counted_families:
                continue
            if deck_populated and (hk_id not in deck_exact_ids and base_h not in deck_base_ids):
                continue
            counted_families.add(base_h)
            cnt = int(meta.get("exile_trouble_limit") or meta.get("exiles_trouble_count") or 1)
            total += max(1, cnt)
        return total

    def _deck_has_removable_unwanted_card(
        self,
        *,
        target_effect: Optional[str],
        guide: Optional[PIdolGuide],
        plan: str,
        p_idol_id: Optional[int] = None,
        ignore_upgrade: bool = False,
    ) -> Optional[bool]:
        """Return True if any non-trouble card in produce_deck scores as unwanted for swap/removal."""
        deck_ids = list(getattr(self.tracker, "produce_deck", []) or []) if self.tracker is not None else []
        if not deck_ids:
            return None
        for cid_d in deck_ids:
            cid_i = int(cid_d)
            crow = self.db.get_card_by_id(cid_i)
            ctype = str(crow.get("type") or "") if crow else ""
            if cid_i == 23 or ctype == "trouble":
                continue
            rem_score = self._score_skill_card(
                card_id=cid_i,
                title=str(crow.get("name") or "") if crow else "",
                desc=str(crow.get("description") or "") if crow else "",
                target_effect=target_effect,
                guide=guide,
                plan=plan,
                for_removal=True,
                p_idol_id=p_idol_id,
                check_same_card=False,
                ignore_upgrade=ignore_upgrade,
            )
            if rem_score >= 100:
                return True
        return False

    @staticmethod
    def _stat_values(
        obs: Optional[ScreenObservation],
        *,
        p_idol_id: Optional[int] = None,
        db: Optional[Any] = None,
        configured_stats: Optional[Dict[str, int]] = None,
    ) -> Dict[str, int]:
        from demo.core.idol_guides import get_default_idol_stats

        dflt = get_default_idol_stats(p_idol_id, db=db)
        fallback = configured_stats if (isinstance(configured_stats, dict) and configured_stats) else dflt
        stats = (obs.idol_stats if obs and obs.idol_stats else None) or fallback
        return {
            "vo": min(STAT_CAP, max(0, int(stats.get("vocal", fallback.get("vocal", dflt["vocal"])) or fallback.get("vocal", dflt["vocal"])))),
            "da": min(STAT_CAP, max(0, int(stats.get("dance", fallback.get("dance", dflt["dance"])) or fallback.get("dance", dflt["dance"])))),
            "vi": min(STAT_CAP, max(0, int(stats.get("visual", fallback.get("visual", dflt["visual"])) or fallback.get("visual", dflt["visual"])))),
        }

    @classmethod
    def _stat_rank_map(
        cls,
        obs: Optional[ScreenObservation],
        *,
        p_idol_id: Optional[int] = None,
        db: Optional[Any] = None,
        custom_stat_order: Optional[Tuple[str, str, str]] = None,
        configured_stats: Optional[Dict[str, int]] = None,
    ) -> Dict[str, int]:
        from demo.core.idol_guides import get_idol_stat_order

        key_short = {"vocal": "vo", "dance": "da", "visual": "vi"}
        if custom_stat_order is not None and len(custom_stat_order) == 3:
            return {key_short[k]: (3 - idx) for idx, k in enumerate(custom_stat_order) if k in key_short}
        vals = cls._stat_values(obs, p_idol_id=p_idol_id, db=db, configured_stats=configured_stats)
        order = get_idol_stat_order(p_idol_id, db=db)
        tie_rank = {key_short[k]: (3 - idx) for idx, k in enumerate(order)}
        ordered = sorted(
            vals.items(),
            key=lambda kv: (kv[1], tie_rank.get(kv[0], 0)),
            reverse=True,
        )
        return {k: (3 - idx) for idx, (k, _) in enumerate(ordered)}

    @staticmethod
    def _estimate_schedule_gain(text_l: str, is_sp: bool) -> int:
        if is_sp:
            return 420
        if any(k in text_l for k in ("公開レッスン", "追い込み", "レッスン")):
            return 280
        if "授業" in text_l:
            return 220
        return 80

    @classmethod
    def _stat_attr_bonus(
        cls,
        obs: Optional[ScreenObservation],
        text_l: str,
        *,
        est_gain: int = 240,
        is_sp: bool = False,
        prefer_non_highest: bool = False,
        enforce_floor: bool = False,
        p_idol_id: Optional[int] = None,
        db: Optional[Any] = None,
        custom_stat_order: Optional[Tuple[str, str, str]] = None,
        configured_stats: Optional[Dict[str, int]] = None,
    ) -> int:
        attr: Optional[str] = None
        if "vo" in text_l or "ボーカル" in text_l:
            attr = "vo"
        elif "vi" in text_l or "ビジュアル" in text_l:
            attr = "vi"
        elif "da" in text_l or "ダンス" in text_l:
            attr = "da"
        if attr is None:
            return 0
        vals = cls._stat_values(obs, p_idol_id=p_idol_id, db=db, configured_stats=configured_stats)
        ranks = cls._stat_rank_map(
            obs,
            p_idol_id=p_idol_id,
            db=db,
            custom_stat_order=custom_stat_order,
            configured_stats=configured_stats,
        )
        week = int(getattr(obs, "week", 1) or 1)
        reserve = 140 if (ranks.get(attr, 0) == 3 and week <= 6) else 60
        soft_cap = STAT_CAP - reserve
        val = vals[attr]
        headroom = max(0, soft_cap - val)
        useful_gain = min(est_gain, headroom)
        overflow = max(0, est_gain - headroom)
        if val >= STAT_CAP or headroom <= 30:
            return -9_500
        if overflow > 0:
            if useful_gain < 120:
                return -8_800
            if useful_gain < int(est_gain * 0.55):
                return -3_200 - overflow * 6
            return -1_200 - overflow * 4
        if enforce_floor:
            below_floor = [(k, v) for k, v in vals.items() if v < cls.MIN_STAT_FLOOR]
            if below_floor and val < cls.MIN_STAT_FLOOR:
                min_below = min(v for _, v in below_floor)
                deficit = min(cls.MIN_STAT_FLOOR, cls.MIN_STAT_FLOOR - val)
                if val == min_below:
                    return 1_500 + deficit
                return 900 + deficit
        if prefer_non_highest:
            return {3: 0, 2: 120, 1: 80}.get(ranks.get(attr, 0), 0)
        return ranks.get(attr, 0) * 40

    def _score_skill_card(
        self,
        *,
        card_id: Optional[int],
        title: str,
        desc: str,
        target_effect: Optional[str],
        guide: Optional[PIdolGuide],
        plan: str,
        for_removal: bool = False,
        p_idol_id: Optional[int] = None,
        in_change_pickup: bool = False,
        has_removable_unwanted: Optional[bool] = None,
        check_same_card: bool = True,
        ignore_upgrade: bool = False,
        is_customized: bool = False,
        for_upgrade: bool = False,
    ) -> int:
        """Score a skill card by idol `recommended_effect`, PIdolGuide, rarity, and deck quality."""
        row = self.db.get_card_by_id(int(card_id)) if card_id else None
        cname = str(row["name"]) if row else str(title or "")
        ctype = str(row.get("type") or "") if row else ""
        rarity = str(row.get("rarity") or "").upper() if row else ""
        dsl = f"{row.get('dsl_actions', '')} {row.get('dsl_effects', '')}".lower() if row else ""
        dsl_cond = str(row.get("dsl_conditions") or "").lower() if row else ""
        c_rec = str(row.get("recommended_effect") or "") if row else ""
        text_l = f"{cname} {title} {desc} {dsl}".lower()
        upgraded = (
            False
            if ignore_upgrade
            else bool((row and row.get("upgraded")) or "+" in cname or "+" in title)
        )
        base_id = int(row.get("base_id") or card_id) if (row is not None and card_id) else (int(card_id) if card_id else 0)
        family_ids: Set[int] = set()
        if card_id:
            family_ids.add(int(card_id))
        if base_id:
            family_ids.add(base_id)
        if row and row.get("upgraded_id"):
            family_ids.add(int(row["upgraded_id"]))
        elif base_id and base_id != (int(card_id) if card_id else 0):
            b_row = self.db.get_card_by_id(base_id)
            if b_row and b_row.get("upgraded_id"):
                family_ids.add(int(b_row["upgraded_id"]))

        # Check whether this card has customizations (加点强化 / カスタマイズ済) from vision badge OR tracker metadata
        card_has_custom = bool(is_customized) or ("已加点强化" in desc) or ("カスタマイズ済" in desc)
        if (not card_has_custom) and self.tracker is not None and card_id:
            tr_custs = getattr(self.tracker, "card_customizations", None) or {}
            for fid in family_ids:
                cm = tr_custs.get(fid) or tr_custs.get(str(fid))
                if isinstance(cm, dict) and (cm.get("levels") or cm.get("modifiers")):
                    card_has_custom = True
                    break
        if (not card_has_custom) and self.tracker is not None and card_id:
            from demo.core.idol_guides import resolve_card_family_meta as _rcfm_cust

            tr_hooks_c = getattr(self.tracker, "card_memory_hooks", None) or {}
            if _rcfm_cust(tr_hooks_c, card_id, db=self.db).get("has_customization_marker"):
                card_has_custom = True

        # Trouble cards (`眠気` / `トラブル`): terrible to pick, top priority to remove
        if card_id == 23 or ctype == "trouble" or "眠気" in cname or "トラブル" in cname:
            return 5000 if for_removal else -10_000

        # Customized cards (加点强化済): NEVER swap out (チェンジ does NOT inherit customizations!) or delete!
        if for_removal and card_has_custom:
            return -18_000

        # Extra-turn cards (e.g. #170/#171 私がスター, #728 レジェンドスター): must NEVER be deleted/swapped away
        is_extra_turn_card = (
            (card_id in (170, 171, 728))
            or ("turnsremaining+=" in dsl)
            or ("ターン追加" in text_l)
            or ("私がスター" in cname)
            or ("私がスター" in title)
        )
        is_same_change_target = bool(
            for_removal
            and check_same_card
            and self._came_from_change_pickup
            and self._pending_change_gain_base_id
            and base_id == self._pending_change_gain_base_id
        )
        if is_extra_turn_card:
            if for_removal and not (is_same_change_target and has_removable_unwanted is False):
                return -8_000

        # User-configured avoided cards: hard penalize pickup and prioritize removal/swap
        if self._is_avoid_card(card_id, base_id=base_id):
            return 5_000 if for_removal else -20_000

        # Idol-specific forbidden cards (e.g., #152/#153 届いて！ and #426/#427 キセキの魔法 for p_idol_id=163)
        if self._is_forbidden_card(
            card_id=card_id,
            base_id=base_id,
            cname=cname,
            title=title,
            p_idol_id=p_idol_id,
            guide=guide,
        ):
            return 2_500 if for_removal else -6_000

        # Avoid picking `成長痛` (#714/#715) and unlimited in-battle `眠気`-generating cards
        # (Exempt Anomaly power staples #718/#719 リスキーチャンス, #702/#703 オーバードライブ, #716/#717 フルスロットル)
        is_anomaly_nemuki_exempt = (plan.lower() == "anomaly") and (
            base_id in (718, 702, 716)
            or any(nm in f"{cname} {title}" for nm in ("リスキーチャンス", "オーバードライブ", "フルスロットル"))
        )
        is_seichoutsu = (card_id in (714, 715)) or ("成長痛" in cname) or ("成長痛" in title)
        generates_nemuki = (not is_anomaly_nemuki_exempt) and (
            ("addcardtodeck(23" in dsl)
            or ("addcardtotopofdeck(23" in dsl)
            or ("眠気を山札" in text_l)
        )
        is_unlimited_nemuki = generates_nemuki and (
            row is None or (row.get("limit_count") is None and "レッスン中1回" not in text_l)
        )
        if is_seichoutsu:
            if for_removal:
                return 900 if not upgraded else 650
            return -3_500
        if is_unlimited_nemuki:
            if for_removal:
                return 700 if not upgraded else 450

        score = 0
        if is_extra_turn_card:
            score += 4_500
        elif is_unlimited_nemuki:
            score -= 2_200
        elif generates_nemuki and not for_removal:
            score -= 350

        is_plan_matched = True
        if row is not None:
            c_plan = str(row.get("plan") or "all").lower()
            if c_plan not in ("all", "free", "", plan.lower()):
                score -= 800
                is_plan_matched = False

        # Primary `recommended_effect` alignment (guard against anti-synergy cap conditions like `if:goodConditionTurns<=15` on #751 精神統一!)
        is_anti_good_cond_conc_card = bool(
            target_effect == "goodConditionTurns"
            and (
                "goodconditionturns<=" in dsl
                or "goodconditionturns<=" in dsl_cond
                or bool(re.search(r"好調が\d+ターン以下", text_l))
            )
            and "goodconditionturns+=" not in dsl
            and "perfectconditionturns+=" not in dsl
        )
        if is_anti_good_cond_conc_card:
            if for_removal:
                return 900 if not upgraded else 750
            score -= 1_800
        elif target_effect:
            te_l = target_effect.lower()
            has_pos_dsl_gain = (
                f"{te_l}+=" in dsl
                or f"{te_l}*=" in dsl
                or f"set{te_l}" in dsl
                or (target_effect == "goodConditionTurns" and "perfectconditionturns+=" in dsl)
            )
            if c_rec == target_effect:
                score += 650
            elif has_pos_dsl_gain:
                score += 500
            prim_kws = _EFFECT_KEYWORDS.get(target_effect, ())
            # Strip negative cap clauses ("好調が15ターン以下") before checking positive primary keyword alignment
            cleaned_text_for_prim = re.sub(r"好調が\d+ターン以下", "", text_l)
            if any(kw in cleaned_text_for_prim for kw in prim_kws):
                score += 380
            sec_kws = _SECONDARY_EFFECT_KEYWORDS.get(target_effect, ())
            if any(kw in text_l for kw in sec_kws):
                is_pure_conc_on_gc = (
                    target_effect == "goodConditionTurns"
                    and "concentration+=" in dsl
                    and not has_pos_dsl_gain
                    and "cardusesremaining+=" not in dsl
                    and "doublecardeffectcards+=" not in dsl
                )
                score += 30 if is_pure_conc_on_gc else 120

        # PIdolGuide affinity / anti-synergy
        if guide is not None:
            rec_hit = (
                any(fid in guide.recommended_cards for fid in family_ids)
                if ignore_upgrade
                else bool(card_id and int(card_id) in guide.recommended_cards)
            )
            caut_hit = (
                any(fid in guide.caution_cards for fid in family_ids)
                if ignore_upgrade
                else bool(card_id and int(card_id) in guide.caution_cards)
            )
            if rec_hit:
                score += 420
            elif any(k in cname for k in guide.recommended_card_names):
                score += 360
            if caut_hit:
                score -= 350
            elif any(k in cname for k in guide.caution_card_names):
                score -= 280

        if row is not None and row.get("is_signature"):
            score += 350
        if upgraded:
            score += 90
        is_free_action_card = bool("cardusesremaining+=" in dsl or "使用数追加" in text_l)
        if is_free_action_card:
            score += 140

        # Protect multiplicative 好印象 scaling (#521 夢色リップ+) & GI effect-buff engines (#920/#617/#778)
        if "goodimpressionturns*=" in dsl or "setgoodimpressionturnseffectbuff" in dsl:
            score += 2_200

        # Strong draft/keep bonus for top-level doubleCardEffectCards+= (#162/#163 国民的アイドル(+))
        top_level_dsl = strip_phased_dsl_blocks(str(row.get("dsl_actions") or "")).lower() if row is not None else ""
        if "doublecardeffectcards+=" in top_level_dsl:
            score += 1_600

        eff_pid_score = p_idol_id if p_idol_id is not None else (
            getattr(self.tracker, "p_idol_id", None) if self.tracker is not None else None
        )
        is_excluded_strength_pid = eff_pid_score in (92, 129, 135, 161, 168)
        # Anomaly Full-Power & Preservation (Misuzu #91/#93) archetype drafting bonuses / anti-synergy guards
        if (
            plan.lower() == "anomaly"
            and (not is_excluded_strength_pid)
            and target_effect in ("fullPower", "fullPowerPoint", "fullPowerCharge", "preservation")
        ):
            m_fpc = re.findall(r"fullpowercharge\s*\+=\s*(\d+)", dsl)
            max_fpc_gain = max((int(x) for x in m_fpc), default=0)
            if (
                max_fpc_gain >= 4
                or "setfullpowerchargebuff" in dsl
                or "setfullpowereffectbuff" in dsl
            ):
                score += 900 if ("setfullpowerchargebuff" in dsl or "setfullpowereffectbuff" in dsl) else 650
            if (
                base_id in (753, 779, 550, 787, 440, 444, 424, 434, 428, 718, 526, 728, 727)
                or "holdselected" in dsl
                or "holdthiscard" in dsl
                or "cumulativefullpowercharge" in dsl
                or (ctype == "active" and "isfullpower" in dsl and _count_direct_score_hits(row, dsl) >= 2)
            ):
                score += 1_500 if base_id in (787, 753, 728, 727, 779, 718) else 850
            if base_id in (546, 590, 486, 414, 552, 594) or (
                "setstance(preservation" in dsl
                and ("cardusesremaining+=" in dsl or "fullpowercharge+=" in dsl)
            ):
                score += 450
            if (eff_pid_score in (91, 93) or target_effect == "preservation") and (
                "setstance(leisure" in dsl or "setstance(preservation" in dsl
            ):
                score += 650
            if "stance==strength2" in dsl_cond.replace(" ", "") or "強気2段階目の場合" in text_l:
                score -= 1_400

        # Per-idol Anomaly Full-Power synergies (strictly scoped to the 19 Full-Power P-idols: 17 fullPower + #91/#93)
        if plan.lower() == "anomaly" and eff_pid_score is not None and not is_excluded_strength_pid:
            dsl_nospace = dsl.replace(" ", "")
            dsl_cond_nospace = dsl_cond.replace(" ", "")
            # Confirmed Ruling #4: 全力効果 includes 全力値+, 全力の場合使用可 (dsl_cond),
            # 累積全力値增伤 (dsl actions/effects only, NOT dsl_cond like #911), and 全力強化/全力値増加量バフ.
            is_fp_effect_card = bool(
                "fullpowercharge+=" in dsl_nospace
                or "isfullpower" in dsl_cond_nospace
                or "stance==fullpower" in dsl_cond_nospace
                or "cumulativefullpowercharge" in dsl_nospace
                or "setfullpowereffectbuff" in dsl_nospace
                or "setfullpowerchargebuff" in dsl_nospace
            )
            if eff_pid_score == 82:
                # #82 雪解けに 麻央: boost 全力効果 Active cards & light +1使用数/強気 bridge if deck has <= 1 強気 card
                if ctype == "active" and is_fp_effect_card:
                    score += 550
                if base_id in (702, 438, 432):
                    strength_in_deck = 0
                    if self.tracker is not None and self.tracker.produce_deck:
                        for _cid_str in self.tracker.produce_deck:
                            _r_str = self.db.get_card_by_id(int(_cid_str))
                            if _r_str is None:
                                continue
                            _dsl_str = f"{_r_str.get('dsl_actions') or ''} {_r_str.get('dsl_effects') or ''}".lower().replace(" ", "")
                            if "setstance(strength" in _dsl_str or str(_r_str.get("recommended_effect") or "") == "strength":
                                strength_in_deck += 1
                    if strength_in_deck <= 1:
                        score += 900
            elif eff_pid_score in (93, 123, 157):
                # #93/#123/#157: scale #544/#545, #735/#736, #881/#882 via 全力効果 cards
                if is_fp_effect_card:
                    score += 500
            elif eff_pid_score == 105:
                # #105 Star-mine 星南: cards combining 温存 + fullpowercharge+= and +1使用数 engines
                has_pres_fpc = (
                    ("setstance(preservation" in dsl_nospace or "setstance(leisure" in dsl_nospace or "温存" in text_l)
                    and ("fullpowercharge+=" in dsl_nospace)
                )
                if has_pres_fpc or is_free_action_card:
                    score += 550

        deck_count = 0
        family_in_deck = False
        if self.tracker is not None and card_id:
            deck_ids_tr = self.tracker.produce_deck or []
            if ignore_upgrade:
                for cid_d in deck_ids_tr:
                    cid_di = int(cid_d)
                    if cid_di in family_ids:
                        deck_count += 1
                        family_in_deck = True
                        continue
                    r_d = self.db.get_card_by_id(cid_di)
                    if r_d and int(r_d.get("base_id") or cid_di) == base_id:
                        deck_count += 1
                        family_in_deck = True
            else:
                deck_count = sum(1 for cid_d in deck_ids_tr if int(cid_d) == int(card_id))
                if base_id:
                    for cid_d in deck_ids_tr:
                        cid_di = int(cid_d)
                        if cid_di == int(card_id) or cid_di == base_id:
                            family_in_deck = True
                            break
                        r_d = self.db.get_card_by_id(cid_di)
                        if r_d and int(r_d.get("base_id") or cid_di) == base_id:
                            family_in_deck = True
                            break

        is_core_keep = bool(
            (card_id and int(card_id) in _CORE_KEEP_CARD_IDS)
            or (base_id and base_id in _CORE_KEEP_BASE_IDS)
        )
        is_unique_card = bool(
            row is not None
            and (
                row.get("is_unique_in_deck")
                or row.get("is_unique")
                or ("重複不可" in str(row.get("description") or ""))
            )
        )
        is_logic_gi_build = (target_effect == "goodImpressionTurns") or (
            plan.lower() == "logic" and target_effect != "motivation"
        )
        is_logic_mot_build = (plan.lower() == "logic" and target_effect == "motivation")
        is_genki_scaling_active = bool(
            is_logic_mot_build
            and ctype == "active"
            and rarity != "N"
            and (
                "score+=genki" in dsl.replace(" ", "")
                or bool(re.search(r"元気の\d+%分パラメータ上昇", text_l))
            )
        )
        is_elite_active = bool(
            ctype == "active"
            and (
                (base_id and base_id in _ELITE_LOGIC_ACTIVE_BASE_IDS)
                or (row is not None and row.get("is_signature"))
                or rarity in ("L", "LEGEND")
                or is_genki_scaling_active
                or "setgoodimpressionturnseffectbuff" in dsl
                or "goodimpressionturns*=" in dsl
            )
        )

        # Strongly prefer Mental (M) cards over ordinary Active (A) cards for Logic / GI builds,
        # and protect Genki-scaling Active finishers/tickers (#152/#517/#307/#399/#772) in Motivation builds.
        if is_genki_scaling_active:
            score += 2_200 if rarity == "SSR" else 1_400
        if is_logic_gi_build:
            if ctype == "mental":
                score += 850
                if row is not None and row.get("limit_count") == 1:
                    score += 200
            elif ctype == "active" and not is_elite_active:
                score -= 1_100

        # Avoid picking dead duplicates of 重複不可 / unique-in-deck cards already in deck
        if (not for_removal) and is_unique_card and family_in_deck and not in_change_pickup:
            score -= 4_000

        # Same-card swap bonus on Page 1 (`チェンジで獲得`) when no unwanted cards remain:
        # prefer an already-owned UNCUSTOMIZED family so Page 2 can swap X -> X cleanly without losing customizations or core cards.
        if (not for_removal) and in_change_pickup and family_in_deck and (not card_has_custom) and (has_removable_unwanted is False):
            score += 4_000 if upgraded else 3_500
            if not is_unique_card:
                score += 400

        from demo.core.idol_guides import resolve_card_family_meta

        tracker_hooks = (getattr(self.tracker, "card_memory_hooks", None) or {}) if self.tracker is not None else {}
        hook_meta = resolve_card_family_meta(tracker_hooks, card_id, db=self.db)
        is_misuzu_logic = (p_idol_id in (None, 163)) and (plan.lower() == "logic")
        has_real_hook = bool(
            hook_meta.get("force_initial_hand")
            or hook_meta.get("free_extra_use_first_play")
            or int(hook_meta.get("extra_use_limit") or 0) > 0
            or int(hook_meta.get("draw_on_play") or 0) > 0
            or (hook_meta.get("exiles_trouble_on_play") and base_id != 426)
            or (is_misuzu_logic and base_id in (126, 128, 136, 296, 298))
        )
        has_memory_protection = bool(has_real_hook and not (for_removal and deck_count >= 2))
        if has_memory_protection:
            score += 2_500 if for_removal else 1_600

        is_legend_card = rarity in ("L", "LEGEND")
        rarity_pts = {"L": 240, "LEGEND": 240, "SSR": 200, "SR": 120, "R": 60, "N": 10}
        score += rarity_pts.get(rarity, 30)

        # Protect core Logic/H.I.F loop, finisher, and Legend cards from swaps/removals
        if is_core_keep:
            score += 2_000
        elif is_legend_card:
            if for_removal:
                score += 2_500
            elif is_plan_matched:
                score += 1_800

        # Protect & prioritize mandatory trigger cards required by this idol's unique P-item (`usedCardBaseId==N`)
        is_idol_required_trigger = False
        if eff_pid_score is not None and base_id:
            from demo.sim.p_item_dsl import get_required_trigger_card_base_ids

            is_idol_required_trigger = base_id in get_required_trigger_card_base_ids(eff_pid_score)
        has_idol_trigger_protection = bool(is_idol_required_trigger and (not for_removal or deck_count <= 1))
        if is_idol_required_trigger:
            if for_removal:
                if deck_count <= 1:
                    score += 15_000
            elif deck_count == 0 or not family_in_deck:
                score += 3_500
            elif for_upgrade and not upgraded:
                score += 3_500
            elif not upgraded:
                score += 1_200

        # Apply user-configured card priorities, locks, and manual numeric score overrides
        user_priority = self._is_priority_card(card_id, base_id=base_id)
        user_keep = self._is_keep_card(card_id, base_id=base_id)
        override_delta = self._get_card_score_override(card_id, base_id=base_id)

        if user_priority:
            score += 20_000
        elif user_keep and for_removal:
            score += 15_000
        if override_delta:
            score += override_delta

        has_strong_user_protection = (
            user_priority
            or (for_removal and is_legend_card)
            or (for_removal and has_memory_protection)
            or (for_removal and has_idol_trigger_protection)
            or (for_removal and user_keep)
            or (for_removal and override_delta >= 500)
        )

        protect_free_action_active = is_free_action_card and not is_logic_gi_build
        if for_removal and protect_free_action_active:
            score += 760
        is_ordinary_unupgraded_active = (
            ctype == "active"
            and not upgraded
            and not is_elite_active
            and not protect_free_action_active
            and not is_core_keep
            and not has_strong_user_protection
        )
        is_non_elite_active = (
            ctype == "active"
            and not is_elite_active
            and not protect_free_action_active
            and not is_core_keep
            and not has_strong_user_protection
        )

        # Basic starter N cards & non-elite Active cards are top removal/swap candidates (ahead of M cards)
        if rarity == "N" and not upgraded and not has_strong_user_protection:
            if for_removal:
                return 1_500 - override_delta
            score -= 120
        elif is_ordinary_unupgraded_active and rarity in ("R", "SR"):
            if for_removal:
                return (1_100 if rarity == "R" else 900) - override_delta
            score -= 350
        elif is_logic_gi_build and is_non_elite_active:
            if for_removal:
                return (650 if not upgraded else 550) - override_delta
            if not upgraded:
                score -= 350
        elif (not is_core_keep and not is_elite_active and not has_strong_user_protection) and (
            (rarity == "R" and not upgraded)
            or ((card_id in (68, 69, 94) or (ignore_upgrade and base_id in (68, 94))) and not upgraded)
        ):
            score -= 600
            if for_removal:
                return max(450, -score)
        elif rarity == "SR" and not upgraded and not is_core_keep and not protect_free_action_active and not has_strong_user_protection and ctype != "mental":
            if for_removal:
                return 250 - override_delta

        # Same-card swap preference: on Page 2 of チェンジ, if Page 1 picked a family matching this card,
        # swapping X -> X preserves deck composition when no unwanted cards remain.
        if is_same_change_target and not (user_priority or user_keep or is_legend_card or has_idol_trigger_protection):
            if has_removable_unwanted is False:
                return 500 if not upgraded else 300
            return -100

        # Duplicate-copy relief: prefer swapping/deleting a duplicate over a unique core card
        if for_removal and deck_count >= 2:
            score -= 1_200

        if for_removal and has_idol_trigger_protection:
            return min(-15_000, -score)
        return -score if for_removal else score

    def _decide_home(self, legal_actions: List[LegalAction]) -> DecisionResult:
        if self._has_entered_produce:
            first = legal_actions[0]
            return DecisionResult(
                choice_id=first.choice_id,
                reason="LocalAgent: Produce cycle completed and returned to Home; holding without re-entry.",
                source="local_hybrid",
            )
        prod_act = next(
            (
                a for a in legal_actions
                if "プロデュース" in str((a.payload or {}).get("name") or a.description)
            ),
            legal_actions[0],
        )
        return DecisionResult(
            choice_id=prod_act.choice_id,
            reason=f"LocalAgent(home): Entering Produce via {prod_act.description}",
            source="local_hybrid",
        )

    def _decide_produce_setup(self, legal_actions: List[LegalAction]) -> DecisionResult:
        if self._has_entered_produce:
            first = legal_actions[0]
            return DecisionResult(
                choice_id=first.choice_id,
                reason="LocalAgent: Produce cycle completed and returned to setup; holding without re-entry.",
                source="local_hybrid",
            )
        self._has_seen_produce_setup = True
        candidates = [
            a for a in legal_actions
            if not (a.payload or {}).get("is_loadout_target")
            and not any(bad in str((a.payload or {}).get("name") or a.description) for bad in ("ジュエル", "リタイア"))
        ]
        if not candidates:
            candidates = [a for a in legal_actions if not (a.payload or {}).get("is_loadout_target")] or legal_actions

        def _setup_rank(act: LegalAction) -> int:
            nm = str((act.payload or {}).get("name") or act.description)
            if "本戦" in nm:
                return 1000
            if "プロデュース開始" in nm or "開始する" in nm:
                return 900
            if "決定" in nm:
                return 800
            if "次へ" in nm:
                return 700
            if "選抜試験" in nm:
                return 100
            return 300

        best = max(candidates, key=_setup_rank)
        return DecisionResult(
            choice_id=best.choice_id,
            reason=f"LocalAgent(setup): Selected {best.description}",
            source="local_hybrid",
        )

    def _decide_produce_schedule(
        self,
        legal_actions: List[LegalAction],
        obs: Optional[ScreenObservation],
        p_idol_id: Optional[int] = None,
    ) -> DecisionResult:
        self._has_entered_produce = True
        self._reward_preview_count = 0
        self._last_reward_sig = None
        resolved_pid, _, _ = self._resolve_idol_and_effect(obs, p_idol_id=p_idol_id)

        maybe_discard = self._maybe_pick_banned_drink_discard(
            legal_actions,
            "produce_schedule",
            int(getattr(obs, "week", 0) or 0) if obs is not None else 0,
        )
        if maybe_discard is not None:
            return maybe_discard

        stamina = int(getattr(obs, "stamina", 30) or 30)
        max_stam = max(1, int(getattr(obs, "max_stamina", 44) or 44))
        low_hp = stamina < 15
        deck_ids_sched = list(getattr(self.tracker, "produce_deck", []) or [])
        has_trouble_sched = any(self._is_trouble_card_id(cid_s) for cid_s in deck_ids_sched)
        p_pts_sched = int(getattr(obs, "p_points", 0) or 0) if obs is not None else 0
        wk_sched = int(getattr(obs, "week", 0) or 0) if obs is not None else 0

        if self._pending_rest_hp_recheck:
            self._pending_rest_hp_recheck = False
            if stamina < 15:
                rest_act = next(
                    (
                        a for a in legal_actions
                        if any(
                            k in f"{(a.payload or {}).get('title') or (a.payload or {}).get('name') or ''} {a.description or ''}".lower()
                            for k in ("休む", "休息", "rest")
                        )
                    ),
                    None,
                )
                is_hif_w6 = bool(
                    obs is not None
                    and obs.scenario_id in ("hif_honsen", "hif")
                    and wk_sched == 6
                )
                min_soudan_hp = 0 if is_hif_w6 else 6
                has_w6_soudan_override = bool(
                    stamina >= min_soudan_hp
                    and (has_trouble_sched or (wk_sched >= 5 and p_pts_sched >= (100 if is_hif_w6 else 125)))
                    and any(
                        any(
                            k in f"{(a.payload or {}).get('title') or (a.payload or {}).get('name') or ''} {a.description or ''}".lower()
                            for k in ("特別指導", "相談")
                        )
                        for a in legal_actions
                    )
                )
                if rest_act is not None and not has_w6_soudan_override:
                    self._rest_hp_recheck_confirmed = True
                    self._rest_hp_recheck_week = wk_sched
                    return DecisionResult(
                        choice_id=rest_act.choice_id,
                        reason=f"LocalAgent(schedule): Re-verified HP={stamina}/{max_stam} < 15; confirming rest via {rest_act.description}",
                        source="local_hybrid",
                    )
            else:
                self._rest_hp_recheck_confirmed = False
                self._rest_hp_recheck_week = None

        def _sched_attr_key(text_l: str) -> Optional[str]:
            if "vo" in text_l or "ボーカル" in text_l:
                return "vo"
            if "vi" in text_l or "ビジュアル" in text_l:
                return "vi"
            if "da" in text_l or "ダンス" in text_l:
                return "da"
            return None

        def _is_sp_action(act: LegalAction) -> bool:
            p = act.payload or {}
            nm = str(p.get("title") or p.get("name") or "")
            combined = f"{nm} {act.description}".lower()
            return bool(
                p.get("is_sp")
                or "spレッスン" in combined
                or "sp授業" in combined
                or "sp発生" in combined
                or "sp公開" in combined
                or ("sp" in nm.lower() and "skip" not in nm.lower())
            )

        any_explicit_sp = any(_is_sp_action(a) for a in legal_actions)
        sp_carry_attr: Optional[str] = None
        if (
            not any_explicit_sp
            and self._last_schedule_sp_attr is not None
            and self._last_schedule_sp_attr[0] == wk_sched
        ):
            sp_carry_attr = self._last_schedule_sp_attr[1]

        def _is_effective_sp(act: LegalAction) -> bool:
            if _is_sp_action(act):
                return True
            if sp_carry_attr is None:
                return False
            p = act.payload or {}
            nm = str(p.get("title") or p.get("name") or "")
            combined = f"{nm} {act.description}".lower()
            is_lesson_tile = any(k in combined for k in ("公開レッスン", "レッスン")) and ("授業" not in combined)
            return is_lesson_tile and _sched_attr_key(combined) == sp_carry_attr

        custom_ord_sc = self._get_custom_stat_order(resolved_pid)
        cfg_stats_sc = self._get_configured_idol_stats()

        def _score_sched(act: LegalAction) -> int:
            p = act.payload or {}
            nm = str(p.get("title") or p.get("name") or "")
            desc = str(act.description or "")
            combined = f"{nm} {desc}".lower()
            if any(bad in combined for bad in ("ジュエル", "リタイア")):
                return -10_000
            if "トラブル" in combined:
                return -2_000

            is_sp = _is_effective_sp(act)
            is_jugyo = ("授業" in combined) and ("レッスン" not in combined)
            attr_bonus = self._stat_attr_bonus(
                obs,
                combined,
                est_gain=self._estimate_schedule_gain(combined, is_sp),
                is_sp=is_sp,
                prefer_non_highest=is_jugyo,
                enforce_floor=is_jugyo,
                p_idol_id=resolved_pid,
                db=self.db,
                custom_stat_order=custom_ord_sc,
                configured_stats=cfg_stats_sc,
            )
            if is_sp:
                return 10_000 + attr_bonus

            is_rest = any(k in combined for k in ("休む", "休息", "rest"))
            is_soudan = any(k in combined for k in ("特別指導", "相談"))
            is_hif_w6_sc = bool(
                obs is not None
                and obs.scenario_id in ("hif_honsen", "hif")
                and wk_sched == 6
            )
            min_soudan_hp_sc = 0 if is_hif_w6_sc else 6
            if is_soudan and stamina >= min_soudan_hp_sc and (has_trouble_sched or (wk_sched >= 5 and p_pts_sched >= (100 if is_hif_w6_sc else 125))):
                # W6 相談 costs 0 stamina and is the critical pre-Battle-1 shop to delete #23 眠気 / trouble cards
                return 6_000 + attr_bonus
            if low_hp and is_rest:
                return 5_000

            base = 300
            if any(k in combined for k in ("追い込み", "公開レッスン", "授業", "ボーカル", "ダンス", "ビジュアル", "レッスン")):
                base = 2_000
            elif is_soudan:
                base = 1_800
            elif any(k in combined for k in ("差し入れ", "活動支給")):
                base = 1_500
            elif is_rest:
                base = 900
            elif "おでかけ" in combined:
                base = 200
            return base + attr_bonus

        best = max(legal_actions, key=_score_sched)
        best_combined = f"{(best.payload or {}).get('title') or (best.payload or {}).get('name') or ''} {best.description}".lower()
        if "授業" in best_combined:
            self._last_schedule_activity = "授業"
        elif "営業" in best_combined:
            self._last_schedule_activity = "営業"
        elif "おでかけ" in best_combined:
            self._last_schedule_activity = "おでかけ"
        elif any(k in best_combined for k in ("相談", "特別指導", "インターバル")):
            self._last_schedule_activity = "相談"
        elif any(k in best_combined for k in ("休む", "休息", "rest")):
            self._last_schedule_activity = "休む"
        elif any(k in best_combined for k in ("レッスン", "公開レッスン", "追い込み")):
            self._last_schedule_activity = "レッスン"
        else:
            self._last_schedule_activity = ""
        if not any(k in best_combined for k in ("休む", "休息", "rest")):
            self._rest_hp_recheck_confirmed = False
            self._rest_hp_recheck_cancels = 0
            self._w6_rest_cancel_count = 0

        best_eff_sp = _is_effective_sp(best)
        best_attr = _sched_attr_key(best_combined)
        if best_eff_sp and best_attr is not None:
            self._last_schedule_sp_attr = (wk_sched, best_attr)
        else:
            self._last_schedule_sp_attr = None

        ranks_dbg = self._stat_rank_map(
            obs,
            p_idol_id=resolved_pid,
            db=self.db,
            custom_stat_order=custom_ord_sc,
            configured_stats=cfg_stats_sc,
        )
        lbl_map = {"vo": "Vo", "da": "Da", "vi": "Vi"}
        order_dbg = ">".join(lbl_map[k] for k, _ in sorted(ranks_dbg.items(), key=lambda kv: kv[1], reverse=True))
        if custom_ord_sc is not None:
            order_dbg += "(custom)"
        opts_dbg = ",".join(
            str((a.payload or {}).get("title") or (a.payload or {}).get("name") or a.description)[:18]
            for a in legal_actions[:5]
        )

        if best_eff_sp and self._stat_attr_bonus(
            obs,
            best_combined,
            est_gain=420,
            is_sp=True,
            p_idol_id=resolved_pid,
            db=self.db,
            custom_stat_order=custom_ord_sc,
            configured_stats=cfg_stats_sc,
        ) > -5_000:
            sp_note = "Prioritizing SP course (confirmed 2nd tap)" if (not _is_sp_action(best) and sp_carry_attr) else "Prioritizing SP course"
            return DecisionResult(
                choice_id=best.choice_id,
                reason=f"LocalAgent(schedule): {sp_note} -> {best.description} [order={order_dbg}, opts={opts_dbg}]",
                source="local_hybrid",
            )
        return DecisionResult(
            choice_id=best.choice_id,
            reason=f"LocalAgent(schedule): Chosen {best.description} (HP={stamina}/{max_stam}, order={order_dbg}, opts={opts_dbg})",
            source="local_hybrid",
        )

    def _decide_produce_event(
        self,
        legal_actions: List[LegalAction],
        obs: Optional[ScreenObservation],
        p_idol_id: Optional[int],
    ) -> DecisionResult:
        self._produce_event_seen_count += 1
        if (
            self._has_seen_produce_setup
            or (obs is not None and int(obs.week or 1) >= 2)
            or self._produce_event_seen_count >= 2
            or bool(self.tracker is not None and self.tracker.produce_deck)
        ):
            self._has_entered_produce = True
        resolved_pid_ev, target_eff, guide = self._resolve_idol_and_effect(obs, p_idol_id=p_idol_id)
        eff_kws = _EFFECT_KEYWORDS.get(target_eff or "goodImpressionTurns", ("好印象",))
        sec_kws = _SECONDARY_EFFECT_KEYWORDS.get(target_eff or "goodImpressionTurns", ("やる気", "元気"))
        branch_map = {
            "goodImpressionTurns": (("好印象",), ("やる気",)),
            "motivation": (("やる気",), ("好印象",)),
            "genki": (("やる気", "元気"), ("好印象",)),
            "goodConditionTurns": (("好調", "絶好調"), ("集中",)),
            "perfectConditionTurns": (("好調", "絶好調"), ("集中",)),
            "concentration": (("集中",), ("好調", "絶好調")),
            "strength": (("強気",), ("温存", "全力")),
            "preservation": (("温存",), ("強気", "全力")),
            "fullPower": (("全力",), ("強気", "温存")),
            "fullPowerPoint": (("全力",), ("強気", "温存")),
            "fullPowerCharge": (("全力",), ("強気", "温存")),
        }
        preferred_slot_map = {
            "goodImpressionTurns": 0,
            "goodConditionTurns": 0,
            "perfectConditionTurns": 0,
            "strength": 0,
            "motivation": 1,
            "genki": 1,
            "concentration": 1,
            "preservation": 1,
            "fullPower": 1,
            "fullPowerPoint": 1,
            "fullPowerCharge": 1,
        }
        target_branch_kws, opp_branch_kws = branch_map.get(target_eff or "", ((), ()))
        preferred_slot = preferred_slot_map.get(target_eff or "")
        wk_act_ev = (obs.week_activity or "") if obs is not None else ""
        raw_ev_txt = (obs.raw_text or "") if obs is not None else ""
        ev_ctx_blob = f"{wk_act_ev} {raw_ev_txt}"
        explicit_non_jugyo_ctx = any(
            tok in ev_ctx_blob
            for tok in ("おでかけ", "差し入れ", "活動支給", "特別指導", "相談", "インターバル", "休む")
        )
        from_recent_jugyo = (self._last_schedule_activity == "授業") and (not explicit_non_jugyo_ctx)
        jugyo_drill_tokens = (
            "自信の方はどうですか",
            "セレクトチェンジ",
            "余裕です",
            "不安です",
            "勝ってきます",
            "授業选项",
            "レッスンは適度に",
            "入念にストレッチ",
            "基礎の確認",
            "パフォーマンスの最終チェック",
            "トレーナー",
        )
        is_jugyo_event = bool(
            from_recent_jugyo
            or (obs and ("授業" in wk_act_ev or "授只" in wk_act_ev or "授業" in raw_ev_txt))
        )
        is_jugyo_branch_event = is_jugyo_event or (
            (not explicit_non_jugyo_ctx)
            and (
                any(tok in raw_ev_txt for tok in jugyo_drill_tokens)
                or any(
                    any(
                        tok in f"{(a.payload or {}).get('name') or ''} {a.description or ''}"
                        for tok in jugyo_drill_tokens
                    )
                    for a in legal_actions
                )
            )
        )

        def _strip_safe_trouble_phrase(text: str) -> str:
            return (
                text.replace("トラブルカード以外", "")
                .replace("トラプルカード以外", "")
                .replace("トラブルカードをのぞく", "")
            )

        def _has_trouble_penalty(act: LegalAction) -> bool:
            p = act.payload or {}
            t_raw = f"{p.get('title') or p.get('name') or ''} {act.description or ''}".lower()
            t_clean = _strip_safe_trouble_phrase(t_raw)
            return any(tk in t_clean for tk in ("トラブル", "トラプル", "眠気", "睡眠", "干扰卡", "ル追加", "ブル追加"))

        non_trouble_pos: Dict[int, int] = {}
        nt_counter = 0
        distinct_option_attrs: Set[str] = set()
        any_explicit_branch_label = False
        for a in legal_actions:
            p_a = a.payload or {}
            a_own = f"{p_a.get('title') or p_a.get('name') or ''} {a.description or ''}".lower()
            if (target_branch_kws and any(k in a_own for k in target_branch_kws)) or (
                opp_branch_kws and any(k in a_own for k in opp_branch_kws)
            ):
                any_explicit_branch_label = True
            a_blob = f"{a_own} {p_a.get('preview_text') or ''}".lower()
            if "vo" in a_blob or "ボーカル" in a_blob:
                distinct_option_attrs.add("vo")
            elif "vi" in a_blob or "ビジュアル" in a_blob:
                distinct_option_attrs.add("vi")
            elif "da" in a_blob or "ダンス" in a_blob:
                distinct_option_attrs.add("da")
            if not _has_trouble_penalty(a):
                opt_i = p_a.get("option_index")
                non_trouble_pos[a.choice_id] = int(opt_i) if opt_i is not None else nt_counter
                nt_counter += 1

        def _score_event(act: LegalAction) -> int:
            p = act.payload or {}
            cid = p.get("card_id")
            title = str(p.get("title") or p.get("name") or "")
            desc = str(act.description or "")
            pv_text = str(p.get("preview_text") or "").lower()
            combined = f"{title} {desc} {pv_text}".lower()
            combined_no_safe_trouble = _strip_safe_trouble_phrase(combined)

            if any(bad in combined for bad in ("ジュエル", "リタイア")):
                return -10_000
            if cid:
                return 2_000 + self._score_skill_card(
                    card_id=int(cid),
                    title=title,
                    desc=desc,
                    target_effect=target_eff,
                    guide=guide,
                    plan=(obs.plan if obs else "logic"),
                )
            score = 0
            if any(tk in combined_no_safe_trouble for tk in ("トラブル", "トラプル", "眠気", "睡眠", "干扰卡", "ル追加", "ブル追加")):
                score -= 4_500
            if any(k in combined for k in eff_kws):
                score += 1_200 if target_eff == "goodConditionTurns" else 900
            elif target_eff == "goodConditionTurns" and "集中" in combined:
                # On 好調 idols (e.g. #139 姫崎莉波), avoid picking pure 集中 lesson/event paths over 好調!
                score -= 700
            elif any(k in combined for k in sec_kws):
                score += 400
            pv_matches_target = bool(
                pv_text and target_branch_kws and any(k in pv_text for k in target_branch_kws)
            )
            pv_matches_opp = bool(
                pv_text and opp_branch_kws and any(k in pv_text for k in opp_branch_kws)
            )
            if pv_matches_target:
                score += 3_500
            elif pv_matches_opp:
                score -= 4_500
            elif (
                is_jugyo_branch_event
                and (not any_explicit_branch_label)
                and preferred_slot is not None
                and nt_counter >= 2
                and act.choice_id in non_trouble_pos
            ):
                pos_idx = non_trouble_pos[act.choice_id]
                # 授業 events systematically place 好印象/好調/強気 on option #1 (idx 0)
                # and やる気/集中/温存/全力 on option #2 (idx 1).
                if pos_idx == preferred_slot:
                    score += 1_800
                elif pos_idx == (1 - preferred_slot):
                    score -= 600
            attr_bonus = self._stat_attr_bonus(
                obs,
                combined,
                est_gain=80,
                is_sp=False,
                prefer_non_highest=is_jugyo_event,
                enforce_floor=is_jugyo_event,
                p_idol_id=resolved_pid_ev,
                db=self.db,
                custom_stat_order=self._get_custom_stat_order(resolved_pid_ev),
                configured_stats=self._get_configured_idol_stats(),
            )
            if attr_bonus < 0:
                score += attr_bonus
            elif is_jugyo_event:
                if is_jugyo_branch_event and preferred_slot is not None and len(distinct_option_attrs) <= 1:
                    # Single-subject 授業 (e.g. Da.授業): noisy icon color on one pill must NEVER outweigh sub-plan slot alignment
                    score += min(attr_bonus, 250)
                elif attr_bonus >= 900:
                    score += attr_bonus
                else:
                    score += 180 if attr_bonus >= 120 else (120 if attr_bonus > 0 else 0)
            else:
                score += (attr_bonus // 40) * 60
            if "削除" in combined or "強化" in combined:
                score += 250
            if "スキップ" in combined or "何もしない" in combined:
                score -= 200
            return score

        best = max(legal_actions, key=_score_event)
        best_p = best.payload or {}
        is_sel = bool(best_p.get("is_selected"))
        pv_best = str(best_p.get("preview_text") or "")
        has_any_selected = any(bool((a.payload or {}).get("is_selected")) for a in legal_actions)
        best_slot = non_trouble_pos.get(
            best.choice_id,
            int(best_p["option_index"]) if best_p.get("option_index") is not None else best.choice_id,
        )
        if is_jugyo_branch_event and not is_sel:
            if not any(k in f"{best_p.get('title') or best_p.get('name') or ''} {best.description or ''}" for k in target_branch_kws):
                if (
                    ((not has_any_selected) and self._last_event_previewed_slot == best_slot)
                    or (best_slot in self._event_recent_preview_slots)
                    or len(self._event_recent_preview_slots) >= 2
                ):
                    # 2nd tap on the same slot (missed is_selected), A->B->A oscillation, or exhausted 2 previews:
                    # confirm cleanly instead of looping forever.
                    self._last_event_previewed_slot = None
                    self._event_recent_preview_slots.clear()
                else:
                    if best.payload is None:
                        best.payload = {}
                    best.payload["preview_only"] = True
                    self._last_event_previewed_slot = best_slot
                    self._event_recent_preview_slots.append(best_slot)
            else:
                self._last_event_previewed_slot = None
                self._event_recent_preview_slots.clear()
        else:
            self._last_event_previewed_slot = None
            self._event_recent_preview_slots.clear()
        if is_sel and pv_best and any(k in pv_best for k in target_branch_kws):
            ev_reason = f"LocalAgent(event): Confirming matched {target_eff or 'plan'} preview -> {best.description}"
        elif any(
            bool((a.payload or {}).get("is_selected"))
            and any(k in str((a.payload or {}).get("preview_text") or "") for k in opp_branch_kws)
            for a in legal_actions
        ):
            ev_reason = f"LocalAgent(event): Switching away from opposite branch preview -> {best.description}"
        elif best_p.get("preview_only"):
            ev_reason = f"LocalAgent(event): Previewing aligned {target_eff or 'plan'} slot -> {best.description}"
        else:
            ev_reason = f"LocalAgent(event): Matching {target_eff or 'plan'} -> {best.description}"
        return DecisionResult(
            choice_id=best.choice_id,
            reason=ev_reason,
            source="local_hybrid",
        )

    def _is_banned_drink(
        self,
        drink_id: Optional[int],
        title: str = "",
        desc: str = "",
    ) -> bool:
        """Return True for user-banned P-drinks (default #19 初星スペシャル青汁)."""
        if drink_id is not None and int(drink_id) in self._banned_drink_ids:
            return True
        combined = f"{title or ''} {desc or ''}"
        low = combined.lower()
        if 19 in self._banned_drink_ids and (
            "青汁" in combined
            or "ランダムな強化済みスキルカード" in combined
            or "addrandomupgradedssrcardtohand" in low
        ):
            return True
        for bnm in self._banned_drink_names:
            if bnm and bnm in combined:
                return True
        return False

    def _find_banned_drink_discard_action(
        self, legal_actions: Sequence[LegalAction]
    ) -> Optional[LegalAction]:
        for a in legal_actions:
            p = a.payload or {}
            nm = str(p.get("name") or "")
            if not nm.startswith("破棄候補_"):
                continue
            did = p.get("drink_id")
            if did is None:
                m_did = re.match(r"^破棄候補_(\d+)$", nm)
                if m_did:
                    did = int(m_did.group(1))
            # Check only the held slot's drink_id & title; a.description lists reward candidates.
            if self._is_banned_drink(did, str(p.get("title") or nm), ""):
                return a
        return None

    def _maybe_pick_banned_drink_discard(
        self,
        legal_actions: Sequence[LegalAction],
        scene: str,
        week: int,
    ) -> Optional[DecisionResult]:
        discard_act = self._find_banned_drink_discard_action(legal_actions)
        if discard_act is None:
            return None
        ctx = (scene, int(week or 0))
        if self._banned_drink_discard_ctx != ctx:
            self._banned_drink_discard_ctx = ctx
            self._banned_drink_discard_attempts = 0
        if self._banned_drink_discard_attempts >= 2:
            return None
        self._banned_drink_discard_attempts += 1
        self._expecting_drink_discard = True
        return DecisionResult(
            choice_id=discard_act.choice_id,
            reason=f"LocalAgent({scene}): Discarding banned 青汁 via {discard_act.description}",
            source="local_hybrid",
        )

    def _score_drink(
        self,
        *,
        drink_id: Optional[int],
        title: str,
        desc: str,
        target_effect: Optional[str],
        plan: str,
        p_idol_id: Optional[int] = None,
    ) -> int:
        """Score a candidate P-drink by HIF utility, extra-use/retrigger power, and idol recommended_effect."""
        row = self.db.get_drink_by_id(int(drink_id)) if drink_id else None
        if row is None and (title or desc):
            for dr in self.db.get_drinks_for_plan(plan):
                if dr.get("name") and str(dr["name"]) in f"{title} {desc}":
                    row = dr
                    drink_id = int(dr["id"])
                    break
        dname = str(row["name"]) if row else str(title or "")
        ddesc = str(row.get("description") or "") if row else ""
        dsl = f"{row.get('dsl_actions', '')} {row.get('dsl_effects', '')}".lower() if row else ""
        if self._is_banned_drink(drink_id, f"{dname} {title}", f"{ddesc} {desc} {dsl}"):
            return -100_000
        text_l = f"{dname} {title} {ddesc} {desc} {dsl}".lower()

        score = 100
        # Top-tier action-economy & retrigger drinks
        eff_pid_dr = p_idol_id if p_idol_id is not None else (
            getattr(self.tracker, "p_idol_id", None) if self.tracker is not None else None
        )
        eff_target_dr = "strength" if eff_pid_dr in (92, 129, 135, 161, 168) else target_effect
        is_anomaly_plan_dr = str(plan or "").strip().lower() == "anomaly"
        is_fp_or_pres_eff = eff_target_dr in ("fullPower", "fullPowerPoint", "fullPowerCharge", "preservation")
        if is_anomaly_plan_dr and ((drink_id == 28) or ("初星湯" in text_l) or ("turnsremaining+=" in dsl)):
            score += 2150
        elif is_anomaly_plan_dr and ((drink_id == 27) or ("厳選初星チャイ" in text_l)):
            score += -400 if eff_target_dr == "strength" else 1250
        elif is_anomaly_plan_dr and ((drink_id == 26) or ("初星スーパーソーダ" in text_l)):
            score += 1100 if eff_target_dr == "strength" else 450
        elif is_anomaly_plan_dr and ((drink_id == 17) or ("ほっと緑茶" in text_l)):
            score += 950 if is_fp_or_pres_eff else 550
        elif is_anomaly_plan_dr and ((drink_id == 8) or ("ほうじ茶" in text_l)):
            score += 650 if is_fp_or_pres_eff else 400
        elif (drink_id == 25) or ("特製ハツボシエキス" in text_l) or ("再発動" in text_l):
            score += 1350
        elif (drink_id in (18, 23)) or ("ホエイプロテイン" in text_l) or ("パワフル漢方" in text_l) or ("使用数追加" in text_l) or ("cardusesremaining" in text_l):
            score += 1200
        elif (drink_id == 21) or ("厳選初星ティー" in text_l):
            score += 950 if target_effect == "goodImpressionTurns" else 550
        elif (drink_id == 22) or ("初星黒酢" in text_l) or ("手札に移動" in text_l):
            score += 750
        elif (drink_id == 12) or ("ブーストエキス" in text_l):
            score += 700
        elif (drink_id == 14) or ("センブリソーダ" in text_l):
            score += 650

        # Effect alignment
        if eff_target_dr:
            prim_kws = _EFFECT_KEYWORDS.get(eff_target_dr, ())
            if any(kw in text_l for kw in prim_kws):
                score += 600
            sec_kws = _SECONDARY_EFFECT_KEYWORDS.get(eff_target_dr, ())
            if any(kw in text_l for kw in sec_kws):
                score += 240

        if any(k in text_l for k in ("カードを引く", "手札", "コスト", "体力回復", "パラメータ上昇量")):
            score += 220
        if "ホットコーヒー" in text_l or "ミックススムージー" in text_l or "センブリ" in text_l:
            score += 260
        if "元気+" in text_l or "烏龍茶" in text_l or "初星水" in text_l:
            score += 140
        rarity = str(row.get("rarity") or "").upper() if row else ""
        score += {"SSR": 140, "SR": 90, "R": 40}.get(rarity, 0)
        if drink_id is not None:
            did_i = int(drink_id)
            if did_i in self._preferred_drink_ids:
                score += 2_500
            score += int((self.preferences.drink_score_overrides or {}).get(did_i, 0))
        return score

    @staticmethod
    def _extract_reward_slot_idx(act: LegalAction) -> Optional[int]:
        p = act.payload or {}
        if p.get("slot_idx") is not None:
            try:
                return int(p["slot_idx"])
            except Exception:
                pass
        nm = str(p.get("name") or p.get("title") or "")
        m = re.search(r"(\d+)", nm)
        return (int(m.group(1)) - 1) if m else None

    @classmethod
    def _infer_current_reward_slot(cls, preview_acts: List[LegalAction]) -> int:
        prev_slots = [s for s in (cls._extract_reward_slot_idx(p) for p in preview_acts) if s is not None]
        total_slots = max(len(preview_acts) + 1, (max(prev_slots) + 1) if prev_slots else 1)
        missing_slots = sorted(set(range(total_slots)) - set(prev_slots))
        return missing_slots[0] if missing_slots else 0

    def _score_battle_tutor_card(
        self,
        *,
        card_id: Optional[int],
        title: str,
        desc: str,
        obs: Optional[ScreenObservation],
        target_effect: Optional[str],
        guide: Optional[PIdolGuide],
        plan: str,
        p_idol_id: Optional[int],
        move_target: str = "hand",
        move_source: str = "deck_or_discard",
    ) -> int:
        """Score a candidate in #22 move-to-hand or Anomaly 保留へ移動 modal (1-2 cards), strictly avoiding trouble."""
        cid_i = int(card_id or 0)
        row = self.db.get_card_by_id(cid_i) if cid_i > 0 else None
        cname = str(row.get("name") or "") if row else ""
        ctype = str(row.get("type") or "").lower() if row else ""
        text_all = f"{cname} {title} {desc}".lower()
        if ctype == "trouble" or cid_i == 23 or any(tk in text_all for tk in ("眠気", "トラブル", "トラプル")):
            return -100_000
        base_id = int(row.get("base_id") or cid_i) if row else cid_i
        planner = getattr(self, "battle_planner", None)
        sim = getattr(planner, "_sim", None) if planner is not None else None
        planner_week = getattr(planner, "_last_week", None) if planner is not None else None
        obs_week = int(getattr(obs, "week", 0) or 0) if obs is not None else 0
        same_battle_sim = sim is not None and (planner_week is None or obs_week <= 0 or int(planner_week) == obs_week)
        double_armed = bool(same_battle_sim and getattr(sim, "double_card_effect_cards", 0) > 0)
        rem_turns = int(getattr(obs, "turns_remaining", 10) or 10) if obs is not None else 10
        if same_battle_sim and getattr(sim, "turns_remaining", None) is not None:
            rem_turns = min(rem_turns, int(sim.turns_remaining))
        row_dsl_l = str(row.get("dsl_actions") or "").lower() if row else ""
        row_cost_l = str(row.get("dsl_cost") or "").lower().replace(" ", "") if row else ""
        row_rarity = str(row.get("rarity") or "").upper() if row else ""
        row_upgraded = bool((row and row.get("upgraded")) or "+" in cname or "+" in title)

        # #123 #829 高みへ羽ばたく一番星 (`use_selected` 1-card in-battle play selection)
        if move_target == "use_selected":
            if base_id == 787 or "グランドフィナーレ" in text_all:
                if rem_turns > 1:
                    return -50_000
                use_score = 25_000
            elif base_id == 838 or "勇気を届ける一番星" in text_all:
                use_score = 23_500
            elif base_id in (779, 466, 877, 480, 604, 550, 942):
                use_score = 22_000
            elif base_id in (797, 881, 428, 406, 911, 849, 434):
                use_score = 20_500
            elif ctype == "active" and (
                "isfullpower" in row_dsl_l
                or "cumulativefullpowercharge" in row_dsl_l
                or row_dsl_l.count("score+=") >= 2
            ):
                use_score = 19_500
            elif (
                "cardusesremaining+=" in row_dsl_l
                or "使用数追加" in text_all
                or base_id in (438, 718, 702, 915, 917)
            ):
                use_score = 20_000 if ctype == "active" else 18_500
            elif row_rarity == "N":
                use_score = -1_500
            elif ctype == "active":
                use_score = 12_500
            else:
                use_score = 8_500
            if row_upgraded and use_score > 0:
                use_score += 300

            # Affordability check against live/sim stamina + genki / stamina / fullPowerCharge
            cur_stamina: Optional[int] = None
            cur_genki: Optional[int] = None
            cur_fpc: Optional[int] = None
            buff_cost_inc: int = 0
            if same_battle_sim:
                cur_stamina = int(getattr(sim, "stamina", 0) or 0)
                cur_genki = int(getattr(sim, "genki", 0) or 0)
                sim_buffs = getattr(sim, "buffs", None) or {}
                cur_fpc = int(sim_buffs.get("fullPowerCharge", 0) or 0)
                buff_cost_inc = int(sim_buffs.get("doubleBuffCostTurns", 0) or 0)
            elif obs is not None:
                cur_stamina = int(obs.stamina) if getattr(obs, "stamina", None) is not None else 30
                cur_genki = int(obs.genki) if getattr(obs, "genki", None) is not None else 0
                obs_buffs = getattr(obs, "buffs", None) or {}
                cur_fpc = int(
                    obs_buffs.get("fullPowerCharge", obs_buffs.get("fullPowerPoint", 0)) or 0
                )
                buff_cost_inc = int(obs_buffs.get("doubleBuffCostTurns", 0) or 0)
            affordable = True
            if row_cost_l:
                if cur_stamina is not None:
                    m_cost = re.search(r"cost-=(\d+)", row_cost_l)
                    if m_cost and int(m_cost.group(1)) > (cur_stamina + (cur_genki or 0)):
                        affordable = False
                    m_stam = re.search(r"stamina-=(\d+)", row_cost_l)
                    if m_stam and int(m_stam.group(1)) > cur_stamina:
                        affordable = False
                if cur_fpc is not None:
                    m_fpc = re.search(r"fullpowercharge-=(\d+)", row_cost_l)
                    # Confirmed Ruling #7: 強化状態コスト増加 adds +1 on T1 and stacks to steady-state +2 on T2+
                    # (tracked additively in buffs["doubleBuffCostTurns"]), NOT * 2!
                    if m_fpc and (int(m_fpc.group(1)) + max(0, buff_cost_inc)) > cur_fpc:
                        affordable = False
            if not affordable:
                use_score -= 20_000
            return use_score

        # #147 #935 恩に報いる一番星 (`buff_selected` 2-card multi-select: 打分回数+1・参数+10・体力消費コスト+5)
        if move_target == "buff_selected":
            if row_rarity == "N":
                return -5_000
            direct_score_hits = _count_direct_score_hits(row, row_dsl_l)
            if direct_score_hits <= 0:
                return -6_000
            has_stamina_cost = "stamina-=" in row_cost_l
            if base_id in (787, 779, 466, 838, 877, 942):
                buff_score = 17_000 if has_stamina_cost else 24_000
            elif base_id in (428, 550, 905, 406, 480, 881):
                buff_score = 16_000 if has_stamina_cost else 22_000
            elif ctype == "active" and (
                direct_score_hits >= 2
                or "cumulativefullpowercharge" in row_dsl_l
                or "isfullpower" in row_dsl_l
            ):
                buff_score = (15_000 if has_stamina_cost else 19_500)
            elif ctype == "active" and direct_score_hits >= 1:
                buff_score = (10_500 if has_stamina_cost else 15_000)
            elif direct_score_hits >= 1:
                buff_score = (2_000 if has_stamina_cost else 6_000)
            else:
                buff_score = -6_000
            if row_upgraded and buff_score > 0:
                buff_score += 200
            return buff_score

        late_window = rem_turns <= 3 or double_armed
        hand_bases: set[int] = set()
        if obs is not None and getattr(obs, "cards", None):
            for hc in obs.cards:
                hcid = int(getattr(hc, "card_id", 0) or 0)
                if hcid > 0:
                    hrow = self.db.get_card_by_id(hcid)
                    hand_bases.add(int(hrow.get("base_id") or hcid) if hrow else hcid)
        elif same_battle_sim and getattr(sim, "hand", None):
            for hc in sim.hand:
                cfg_h = getattr(hc, "cfg", None)
                if cfg_h is not None:
                    hb = int(getattr(cfg_h, "base_id", 0) or getattr(cfg_h, "card_id", 0) or 0)
                    if hb > 0:
                        hand_bases.add(hb)
        plan_l = str(plan or getattr(self.tracker, "plan", "") or (row or {}).get("plan") or "").strip().lower()
        is_sense_plan = plan_l in ("", "sense")
        is_logic_plan = plan_l == "logic"
        has_813_in_hand = is_sense_plan and (813 in hand_bases)
        has_162_in_hand = is_sense_plan and (162 in hand_bases)
        has_813_in_deck = is_sense_plan and (
            has_813_in_hand or bool(same_battle_sim and sim.has_unexhausted_card_family(813))
        )
        has_zeroing_in_hand = (
            any((b == 618 if is_sense_plan else (b == 152 if is_logic_plan else False)) for b in hand_bases)
            or bool(
                same_battle_sim
                and any(sim.plan_rules.is_resource_zeroing_finisher(hc.cfg) for hc in (getattr(sim, "hand", None) or ()))
            )
        )
        row_dsl = str(row.get("dsl_actions") or "") if row else ""
        if is_sense_plan:
            is_zeroing_fin = (
                base_id == 618
                or "世界一の勇気" in text_all
                or (
                    "score+=" in row_dsl
                    and bool(re.search(r"\b(goodConditionTurns|concentration)\s*=\s*0\b", row_dsl))
                )
            )
        elif is_logic_plan:
            is_zeroing_fin = (
                base_id == 152
                or "届いて" in text_all
                or (
                    "score+=" in row_dsl
                    and bool(re.search(r"\b(genki|goodImpressionTurns)\s*=\s*0\b", row_dsl))
                )
            )
        else:
            is_zeroing_fin = False
        if is_zeroing_fin:
            # Resource-zeroing solo finisher (Sense #618/#619, Logic #152/#153):
            # top priority ONLY on final turn when missing from hand; never tutor early!
            if rem_turns <= 1 and not has_zeroing_in_hand:
                return 22_000
            return -2_500
        if is_sense_plan:
            if base_id == 813 or "自然体の魅力" in text_all:
                if has_813_in_hand and not double_armed and not has_162_in_hand:
                    return 15_500 if late_window else 8_000
                if double_armed or has_162_in_hand:
                    return 22_000 if (late_window or double_armed) else 12_000
                return 20_000 if late_window else 9_000
            if base_id == 162 or "国民的アイドル" in text_all:
                if has_813_in_hand and not double_armed and not has_162_in_hand:
                    return 22_000 if late_window else 12_500
                if has_813_in_deck and not double_armed and not has_162_in_hand:
                    return 18_500 if late_window else 8_500
                if rem_turns <= 1 and has_zeroing_in_hand:
                    return -1_000
            if base_id == 775 or "話題沸騰" in text_all:
                return 14_000
            if base_id == 811 or "お姉さんの感覚" in text_all:
                return 11_500
        elif is_logic_plan:
            if (base_id == 777 or "びしっとキメ顔" in text_all) and rem_turns <= 5:
                return 18_000
        elif (
            (plan_l == "anomaly" or move_target == "held" or "保留" in text_all)
            and not (
                move_target == "hand"
                and (
                    p_idol_id
                    if p_idol_id is not None
                    else (getattr(self.tracker, "p_idol_id", None) if self.tracker is not None else None)
                )
                in (92, 129, 135, 161, 168)
            )
        ):
            # Anomaly mid-battle `保留へ移動` / tutor modal priority
            cur_stance = str(
                getattr(obs, "stance", None)
                or (getattr(sim, "stance", None) if same_battle_sim else None)
                or "none"
            )
            in_full_power = cur_stance == "fullPower"
            if base_id == 787 or "グランドフィナーレ" in text_all:
                return 24_000
            if base_id in (838, 466, 406, 604, 797, 550, 779, 388, 849, 434, 428, 480, 877, 881, 942):
                return 21_500 if base_id in (838, 779, 550, 604, 466, 480, 877, 881, 942) else 19_000
            if base_id == 522 or "放課後おしゃべり" in text_all:
                # Next-turn delayed hit: keep ranked strictly below immediate 全力-turn finishers
                return 15_500
            if row:
                rarity_a = str(row.get("rarity") or "").upper()
                dsl_a_l = str(row.get("dsl_actions") or "").lower()
                if move_source == "hand":
                    # When stashing a card from Hand -> Held (#688/#416/#700):
                    # Avoid stashing immediate +1 card-use setup cards we want to play right now,
                    # and prefer stashing Full-Power payoff / burst actives when not yet in Full Power.
                    if "cardusesremaining+=" in dsl_a_l and "isfullpower" not in dsl_a_l and not in_full_power:
                        return 2_000
                    if ctype == "active" and (
                        "isfullpower" in dsl_a_l
                        or "cumulativefullpowercharge" in dsl_a_l
                        or dsl_a_l.count("score+=") >= 2
                    ):
                        return 19_500 if not in_full_power else 14_000
                    if rarity_a == "N":
                        return -1_500
                else:
                    if rarity_a == "N":
                        return -1_500
                    if ctype == "active" and (
                        "isfullpower" in dsl_a_l
                        or "cumulativefullpowercharge" in dsl_a_l
                        or dsl_a_l.count("score+=") >= 2
                    ):
                        return 18_500
                if p_idol_id in (91, 93) and (
                    "setstance(preservation" in dsl_a_l or "setstance(leisure" in dsl_a_l
                ):
                    return 16_000
        base_s = self._score_skill_card(
            card_id=cid_i if cid_i > 0 else None,
            title=title,
            desc=desc,
            target_effect=target_effect,
            guide=guide,
            plan=plan,
            for_removal=False,
            p_idol_id=p_idol_id,
            check_same_card=False,
        )
        if row:
            dsl_l = str(row.get("dsl_actions") or "").lower()
            rarity = str(row.get("rarity") or "").upper()
            if "cardusesremaining+=" in dsl_l or rarity == "SSR":
                base_s += 1_500
        return base_s

    def _is_non_exhaust_mental_card(
        self,
        card_id: Optional[int],
        title: str = "",
        desc: str = "",
        p_idol_id: Optional[int] = None,
    ) -> bool:
        """Return True for ordinary non-exhaust Mental (M) cards worth rerolling in early pickup/change."""
        row = self.db.get_card_by_id(int(card_id)) if card_id else None
        if row is None:
            return False
        if str(row.get("type") or "").lower() != "mental":
            return False
        text_all = f"{row.get('description') or ''} {title or ''} {desc or ''}"
        if row.get("limit_count") is not None or "レッスン中1回" in text_all:
            return False
        cid_i = int(card_id)
        if self._is_priority_card(cid_i):
            return False
        base_id = int(row.get("base_id") or cid_i)
        eff_pid = p_idol_id if p_idol_id is not None else (
            getattr(self.tracker, "p_idol_id", None) if self.tracker is not None else None
        )
        if eff_pid is not None and base_id > 0:
            from demo.sim.p_item_dsl import get_required_trigger_card_base_ids

            if base_id in get_required_trigger_card_base_ids(eff_pid):
                return False
        dsl = f"{row.get('dsl_actions') or ''} {row.get('dsl_effects') or ''}".lower()
        if (
            cid_i in _CORE_KEEP_CARD_IDS
            or base_id in _CORE_KEEP_BASE_IDS
            or row.get("is_signature")
            or "extra_turn" in dsl
            or "turnsremaining+=" in dsl
            or "追加ターン" in text_all
            or "cardusesremaining+=" in dsl
            or "使用数追加" in text_all
        ):
            return False
        return True

    def _avoided_card_fallback_key(
        self,
        card_id: Optional[int],
        title: str = "",
        desc: str = "",
    ) -> Tuple[int, int, int, int]:
        """Fallback priority when all reward candidates are excluded and no reroll/skip remains:
        1-use exhaustible (`limit_count == 1` / `レッスン中1回`) > Rarity (SSR > SR > R) > Type (M > A) > upgraded.
        """
        row = self.db.get_card_by_id(int(card_id)) if card_id else None
        text_all = f"{(row or {}).get('description') or ''} {title or ''} {desc or ''}"
        is_single_use_exhaust = (
            1
            if ((row is not None and row.get("limit_count") == 1) or ("レッスン中1回" in text_all))
            else 0
        )
        rarity = str((row or {}).get("rarity") or "").strip().upper()
        rarity_rank = {"LEGEND": 5, "L": 5, "SSR": 4, "SR": 3, "R": 2, "N": 1}.get(rarity, 0)
        ctype = str((row or {}).get("type") or "").strip().lower()
        type_rank = 2 if ctype == "mental" else (1 if ctype == "active" else 0)
        upgraded_rank = (
            1
            if ((row is not None and bool(row.get("upgraded"))) or ("+" in (title or "")))
            else 0
        )
        return (is_single_use_exhaust, rarity_rank, type_rank, upgraded_rank)

    def _commit_change_to_tracker(self, removed_cid: Optional[int], removed_title: str = "") -> None:
        """Sync H.I.F / shop チェンジ card swap into tracker.produce_deck (inheriting '+' when swapping out an upgraded card)."""
        gain_cid = self._pending_change_gain_card_id
        if self.tracker is None or not gain_cid:
            return
        gain_cid_i = int(gain_cid)
        removed_is_upgraded = "+" in str(removed_title or "") or "＋" in str(removed_title or "")
        if removed_cid:
            r_row = self.db.get_card_by_id(int(removed_cid))
            if r_row and r_row.get("upgraded"):
                removed_is_upgraded = True
            try:
                self.tracker.produce_deck.remove(int(removed_cid))
            except ValueError:
                pass
        if removed_is_upgraded:
            g_row = self.db.get_card_by_id(gain_cid_i)
            if g_row and not g_row.get("upgraded") and g_row.get("upgraded_id"):
                gain_cid_i = int(g_row["upgraded_id"])
        if gain_cid_i not in self.tracker.produce_deck:
            self.tracker.produce_deck.append(gain_cid_i)

    def _clear_reward_scan_state(self) -> None:
        self._reward_preview_count = 0
        self._reward_seen_slots.clear()
        self._reward_slot_attempts.clear()
        self._reward_visited_grid_slots.clear()
        self._reward_grid_scores.clear()
        self._last_clicked_grid_slot = None
        self._reward_grid_request_scroll = None
        self._active_battle_multi_select_max = 0

    def _decide_card_reward(
        self,
        legal_actions: List[LegalAction],
        obs: Optional[ScreenObservation],
        p_idol_id: Optional[int],
    ) -> DecisionResult:
        self._has_entered_produce = True
        resolved_pid, target_eff, guide = self._resolve_idol_and_effect(obs, p_idol_id=p_idol_id)
        plan = (obs.plan if obs else "logic").lower()
        raw_txt = (obs.raw_text or "") if obs else ""

        # Handle Customize Menu sub-screen (実行する / menu tiles / 一覧に戻る)
        # If an accidental tap entered the カスタマイズ card-selection grid during a final-shop visit
        # before filling drinks (i.e. `_decide_shop` never authorized `カスタマイズ`), immediately back
        # out via `もどる` on the grid before touching any card or entering the perk menu!
        unauthorized_final_shop_customize = bool(
            self._in_shop_visit
            and self.preferences.fill_drinks_before_customize_final_shop
            and not self._shop_customize_authorized
            and (
                (self._shop_last_week is not None and self._shop_last_week >= 8)
                or self._shop_visit_count >= 2
                or (obs is not None and int(getattr(obs, "week", 0) or 0) >= 8)
            )
        )
        exec_cust = next((a for a in legal_actions if str((a.payload or {}).get("name") or "") == "カスタマイズ実行"), None)
        if exec_cust is not None:
            self._customize_done_count += 1
            self._customize_clicked_tiles.clear()
            return DecisionResult(
                choice_id=exec_cust.choice_id,
                reason=f"LocalAgent(customize): Executing -> {exec_cust.description}",
                source="local_hybrid",
            )
        cust_tiles = [a for a in legal_actions if (a.payload or {}).get("is_customize_tile")]
        in_cust_menu = bool(cust_tiles) or any(str((a.payload or {}).get("name") or "") == "一覧に戻る" for a in legal_actions)
        if in_cust_menu:
            cust_exit = next(
                (a for a in legal_actions if str((a.payload or {}).get("name") or "") in ("一覧に戻る", "終了", "戻る", "もどる", "キャンセル")),
                None,
            )
            if cust_tiles:
                # Detect target card being customized to guard against #37 レッスン中1回の制限削除 anti-synergy
                # on cards whose P-item / 再演 requires entering 除外 (removed): #604/#605, #915/#916, #917/#918.
                forbid_remove_limit = False
                if any(nm in raw_txt for nm in _FORBID_REMOVE_LIMIT_CUSTOMIZE_NAMES):
                    forbid_remove_limit = True
                if not forbid_remove_limit and self._customize_target_card_id:
                    if self._resolve_card_base_id(self._customize_target_card_id) in _FORBID_REMOVE_LIMIT_CUSTOMIZE_BASE_IDS:
                        forbid_remove_limit = True
                if not forbid_remove_limit and self._customize_target_card_name:
                    if any(nm in self._customize_target_card_name for nm in _FORBID_REMOVE_LIMIT_CUSTOMIZE_NAMES):
                        forbid_remove_limit = True
                if not forbid_remove_limit:
                    for _ca in legal_actions:
                        _cp = _ca.payload or {}
                        for _cid_key in ("card_id", "target_card_id", "base_id"):
                            _raw_cid = _cp.get(_cid_key)
                            if _raw_cid:
                                try:
                                    if self._resolve_card_base_id(int(_raw_cid)) in _FORBID_REMOVE_LIMIT_CUSTOMIZE_BASE_IDS:
                                        forbid_remove_limit = True
                                        break
                                except (TypeError, ValueError):
                                    pass
                        if forbid_remove_limit:
                            break
                        _ctext = " ".join(
                            str(_cp.get(k) or "") for k in ("card_name", "target_card_name", "title")
                        ) + f" {_ca.description or ''}"
                        if any(nm in _ctext for nm in _FORBID_REMOVE_LIMIT_CUSTOMIZE_NAMES):
                            forbid_remove_limit = True
                            break

                unvisited_tiles = [
                    a for a in cust_tiles
                    if str((a.payload or {}).get("customize_tile_key") or (a.payload or {}).get("name") or "") not in self._customize_clicked_tiles
                ]
                if unvisited_tiles:
                    def _cust_tile_rank(a: LegalAction) -> int:
                        nm = str((a.payload or {}).get("customize_tile_key") or (a.payload or {}).get("name") or "")
                        nm_all = f"{nm} {a.description or ''}"
                        if forbid_remove_limit and any(k in nm_all for k in ("制限削除", "レッスン中1回")):
                            return -25_000
                        if any(k in nm for k in ("制限削除", "制限")):
                            return 110
                        if any(k in nm for k in ("使用数", "回数", "ターン")):
                            return 100
                        if "保留" in nm:
                            return 95
                        if any(k in nm for k in ("条件変更", "条件", "コスト", "消費")):
                            return 90
                        if any(k in nm for k in ("全力値", "熱意", "温存+", "温存＋", "強気+", "強気＋")):
                            return 88
                        if "成長" in nm:
                            return 85
                        if any(k in nm for k in ("好印象", "好調", "集中", "全力")):
                            return 85 if "+" in nm or "＋" in nm else 80
                        if any(k in nm for k in ("パラメータ", "スコア", "持続", "ドロー", "引く")):
                            return 70
                        if "やる気" in nm:
                            return 50
                        if "元気" in nm:
                            return 30
                        return 40

                    chosen_tile = max(unvisited_tiles, key=_cust_tile_rank)
                    chosen_rank = _cust_tile_rank(chosen_tile)
                    if chosen_rank < 0 and cust_exit is not None:
                        self._customize_clicked_tiles.clear()
                        self._customize_target_card_id = None
                        self._customize_target_card_name = ""
                        return DecisionResult(
                            choice_id=cust_exit.choice_id,
                            reason=f"LocalAgent(customize): Avoiding anti-synergy 制限削除 tile; exiting -> {cust_exit.description}",
                            source="local_hybrid",
                        )
                    tkey = str((chosen_tile.payload or {}).get("customize_tile_key") or (chosen_tile.payload or {}).get("name") or "")
                    self._customize_clicked_tiles.add(tkey)
                    return DecisionResult(
                        choice_id=chosen_tile.choice_id,
                        reason=f"LocalAgent(customize): Trying option -> {chosen_tile.description}",
                        source="local_hybrid",
                    )
            if cust_exit is not None:
                self._customize_clicked_tiles.clear()
                self._customize_target_card_id = None
                self._customize_target_card_name = ""
                return DecisionResult(
                    choice_id=cust_exit.choice_id,
                    reason=f"LocalAgent(customize): Exiting menu -> {cust_exit.description}",
                    source="local_hybrid",
                )

        # Handle Customize card-selection grid: pick a card before clicking カスタマイズする (only exit if exhausted/done).
        # Explicitly exclude 強化/削除/チェンジ grids so a card badge containing 'カスタマイズ済' inside 強化
        # never hijacks 強化 into `LocalAgent(customize): Finished/limit reached -> キャンセル`!
        has_upgrade_or_delete_grid = (
            any(k in raw_txt for k in ("強化するスキルカード", "削除するスキルカード", "手放すスキルカード"))
            or any(
                str((a.payload or {}).get("name") or "") in ("強化する", "削除する", "チェンジする")
                for a in legal_actions
            )
        )
        is_customize_grid = (not has_upgrade_or_delete_grid) and (
            any(
                k in raw_txt
                for k in ("カスタマイズするスキルカード", "カスタマイズ可能スキルカード", "カスタマイズを選", "カスタマイズ内容")
            )
            or any(str((a.payload or {}).get("name") or "") in ("カスタマイズする", "もどる") for a in legal_actions)
            or ("カスタマイズ" in raw_txt and not any(k in raw_txt for k in ("強化", "削除", "チェンジ")))
        )
        cust_limit_hit = (
            unauthorized_final_shop_customize
            or ("あと0回" in raw_txt)
            or ("あと0枚" in raw_txt)
            or ("あと0教" in raw_txt)
            or (self._customize_done_count >= 2)
            or (self._customize_cards_tried >= 3)
        )
        if is_customize_grid and cust_limit_hit:
            cust_back = next(
                (a for a in legal_actions if str((a.payload or {}).get("name") or "") in ("もどる", "終了", "戻る", "キャンセル")),
                None,
            )
            if cust_back is not None:
                self._customize_clicked_tiles.clear()
                return DecisionResult(
                    choice_id=cust_back.choice_id,
                    reason=f"LocalAgent(customize): Finished/limit reached -> {cust_back.description}",
                    source="local_hybrid",
                )

        sig = tuple((a.choice_id, str((a.payload or {}).get("name") or ""), (a.payload or {}).get("card_id"), (a.payload or {}).get("drink_id")) for a in legal_actions)
        is_preview_tok = lambda nm: any(tok in nm for tok in ("预览", "候选", "待选"))
        is_drink_opt = lambda a: bool(
            (a.payload or {}).get("drink_id") is not None
            or "饮料" in str((a.payload or {}).get("name") or "")
            or "饮料" in str((a.payload or {}).get("title") or "")
            or "ドリンク" in str((a.payload or {}).get("title") or "")
        )
        if sig != self._last_reward_sig:
            if not any(is_preview_tok(str((a.payload or {}).get("name") or "")) for a in legal_actions):
                self._clear_reward_scan_state()
                self._reward_reroll_attempts = 0
        self._last_reward_sig = sig

        has_battle_select_modal = any(
            str((a.payload or {}).get("move_target") or "") in _BATTLE_SELECT_TARGETS
            or str((a.payload or {}).get("name") or "") in ("移動する", "使用する", "選択する")
            for a in legal_actions
        )
        # Handle drink cap or already-confirmed "決定" (never bypass in-battle card-selection modals!)
        if not has_battle_select_modal:
            for a in legal_actions:
                nm = str((a.payload or {}).get("name") or "")
                if nm == "決定" or "已勾选『受け取らない』" in str((a.payload or {}).get("title") or ""):
                    self._reward_seen_slots.clear()
                    self._reward_slot_attempts.clear()
                    return DecisionResult(choice_id=a.choice_id, reason="LocalAgent(reward): Confirming 決定", source="local_hybrid")

        if not has_battle_select_modal and not bool(getattr(self.tracker, "in_battle", False)):
            maybe_discard = self._maybe_pick_banned_drink_discard(
                legal_actions,
                "card_reward",
                int(getattr(obs, "week", 0) or 0) if obs is not None else 0,
            )
            if maybe_discard is not None:
                self._reward_seen_slots.clear()
                self._reward_slot_attempts.clear()
                return maybe_discard

        keep_rows = [
            a for a in legal_actions
            if (a.payload or {}).get("is_drink_keep_checklist") and not (a.payload or {}).get("is_keep_confirm")
        ]
        keep_confirm = next(
            (
                a for a in legal_actions
                if (a.payload or {}).get("is_drink_keep_checklist") and (a.payload or {}).get("is_keep_confirm")
            ),
            None,
        )
        if keep_rows:
            p0 = keep_rows[0].payload or {}
            default_cap = 4 if (obs is not None and obs.scenario_id in ("hif_honsen", "hif")) else 3
            keep_cap = max(1, int(p0.get("keep_cap") or default_cap))
            rem_sel = max(0, int(p0.get("remaining_to_select") or 0))
            confirm_ready = bool(
                keep_confirm is not None
                and ((keep_confirm.payload or {}).get("confirm_active") or rem_sel == 0)
            )
            row_scores: Dict[int, int] = {}
            for a in keep_rows:
                ap = a.payload or {}
                row_scores[a.choice_id] = self._score_drink(
                    drink_id=ap.get("drink_id"),
                    title=str(ap.get("title") or ap.get("name") or ""),
                    desc=str(a.description or ""),
                    target_effect=target_eff,
                    plan=plan,
                    p_idol_id=resolved_pid,
                )
            ranked_rows = sorted(
                keep_rows,
                key=lambda a: (
                    row_scores[a.choice_id],
                    1 if (a.payload or {}).get("is_checked") else 0,
                    1 if (a.payload or {}).get("drink_section") == "held" else 0,
                    -int((a.payload or {}).get("slot_idx", a.choice_id)),
                ),
                reverse=True,
            )
            target_count = min(keep_cap, len(ranked_rows))
            target_ids = {a.choice_id for a in ranked_rows[:target_count]}
            checked_rows = [a for a in keep_rows if (a.payload or {}).get("is_checked")]

            # 1. Always uncheck any currently-checked row outside our top-N keep targets first
            unwanted_checked = [
                a for a in checked_rows
                if a.choice_id not in target_ids
                and self._drink_keep_toggle_attempts.get(int((a.payload or {}).get("slot_idx", a.choice_id)), 0) < 3
            ]
            if unwanted_checked:
                # Uncheck the lowest-scoring unwanted checked drink first
                unwanted_checked.sort(key=lambda a: row_scores[a.choice_id])
                drop_a = unwanted_checked[0]
                slot_k = int((drop_a.payload or {}).get("slot_idx", drop_a.choice_id))
                self._drink_keep_toggle_attempts[slot_k] = self._drink_keep_toggle_attempts.get(slot_k, 0) + 1
                return DecisionResult(
                    choice_id=drop_a.choice_id,
                    reason=(
                        f"LocalAgent(drink-keep): Unchecking lower-value drink "
                        f"(score={row_scores[drop_a.choice_id]}) -> {drop_a.description}"
                    ),
                    source="local_hybrid",
                )

            # 2. Check the highest-scoring desired row not yet checked
            wanted_unchecked = [
                a for a in ranked_rows[:target_count]
                if not (a.payload or {}).get("is_checked")
                and self._drink_keep_toggle_attempts.get(int((a.payload or {}).get("slot_idx", a.choice_id)), 0) < 3
            ]
            if wanted_unchecked and (rem_sel > 0 or len(checked_rows) < target_count):
                pick_a = wanted_unchecked[0]
                slot_k = int((pick_a.payload or {}).get("slot_idx", pick_a.choice_id))
                self._drink_keep_toggle_attempts[slot_k] = self._drink_keep_toggle_attempts.get(slot_k, 0) + 1
                return DecisionResult(
                    choice_id=pick_a.choice_id,
                    reason=(
                        f"LocalAgent(drink-keep): Checking target drink "
                        f"(score={row_scores[pick_a.choice_id]}, rem={rem_sel}) -> {pick_a.description}"
                    ),
                    source="local_hybrid",
                )

            # 3. All desired drinks checked (or remaining == 0): confirm via bottom 残す button
            if keep_confirm is not None and (confirm_ready or len(checked_rows) >= target_count):
                self._drink_keep_toggle_attempts.clear()
                self._expecting_drink_discard = True
                self._clear_reward_scan_state()
                return DecisionResult(
                    choice_id=keep_confirm.choice_id,
                    reason=(
                        f"LocalAgent(drink-keep): Confirming {len(checked_rows)}/{keep_cap} kept drinks -> "
                        f"{keep_confirm.description}"
                    ),
                    source="local_hybrid",
                )
            # Fallback if rem_sel > 0 and all wanted rows exhausted retries: pick any unchecked row
            any_unchecked = [a for a in ranked_rows if not (a.payload or {}).get("is_checked")]
            if any_unchecked:
                return DecisionResult(
                    choice_id=any_unchecked[0].choice_id,
                    reason=f"LocalAgent(drink-keep): Filling remaining slot -> {any_unchecked[0].description}",
                    source="local_hybrid",
                )
            if keep_confirm is not None:
                self._drink_keep_toggle_attempts.clear()
                self._expecting_drink_discard = True
                return DecisionResult(
                    choice_id=keep_confirm.choice_id,
                    reason=f"LocalAgent(drink-keep): Fallback confirm -> {keep_confirm.description}",
                    source="local_hybrid",
                )

        has_drink_cap = any(str((a.payload or {}).get("name") or "").startswith("破棄候補_") for a in legal_actions)
        if has_drink_cap:
            dont_take = next((a for a in legal_actions if (a.payload or {}).get("name") == "受け取らない"), None)
            if dont_take is not None:
                self._reward_seen_slots.clear()
                self._reward_slot_attempts.clear()
                return DecisionResult(
                    choice_id=dont_take.choice_id,
                    reason="LocalAgent(reward): Drink tray full, choosing 受け取らない",
                    source="local_hybrid",
                )

        claim_act = next(
            (
                a for a in legal_actions
                if str((a.payload or {}).get("name") or "")
                in ("受け取る", "強化する", "削除する", "チェンジする", "カスタマイズする", "移動する", "使用する", "決定", "選択する", "次へ", "スキップ")
            ),
            None,
        )
        preview_acts = [
            a for a in legal_actions
            if is_preview_tok(str((a.payload or {}).get("name") or ""))
        ]
        cancel_act = next(
            (a for a in legal_actions if str((a.payload or {}).get("name") or "") in ("キャンセル", "戻る", "もどる")),
            None,
        )
        claim_name_peek = str((claim_act.payload or {}).get("name") or "") if claim_act is not None else ""
        is_battle_select_claim = bool(
            claim_act is not None
            and (
                claim_name_peek in ("移動する", "使用する", "選択する")
                or (claim_name_peek == "決定" and has_battle_select_modal)
                or str((claim_act.payload or {}).get("move_target") or "") in _BATTLE_SELECT_TARGETS
            )
        )
        has_grid_previews = any(
            tok in str((a.payload or {}).get("name") or "")
            for a in preview_acts
            for tok in ("待选卡", "换出候选卡")
        )
        has_3choice_previews = any(
            "候选卡" in str((a.payload or {}).get("name") or "")
            and "换出候选卡" not in str((a.payload or {}).get("name") or "")
            for a in preview_acts
        )
        is_removal = (not has_battle_select_modal) and (
            claim_name_peek in ("削除する", "チェンジする")
            or (
                has_grid_previews
                and not has_3choice_previews
                and any(k in raw_txt for k in ("削除", "手放す", "チェンジ"))
            )
            or (
                not has_3choice_previews
                and "チェンジで獲得" not in raw_txt
                and claim_name_peek not in ("受け取る", "強化する", "カスタマイズする", "移動する", "使用する", "決定", "選択する", "次へ")
                and any(k in raw_txt for k in ("削除", "手放す", "チェンジ"))
            )
        )
        is_drink_flow = (not has_battle_select_modal) and (
            ("ドリンク" in raw_txt and "スキルカード" not in raw_txt) or any(is_drink_opt(a) for a in legal_actions)
        )
        is_delete_removal = bool(
            claim_name_peek == "削除する"
            or (is_removal and any(k in raw_txt for k in ("削除", "手放す")) and "チェンジ" not in raw_txt)
        )
        is_change_swap = bool(is_removal and not is_delete_removal)
        is_change_pickup = (not is_removal) and (not is_drink_flow) and (not has_battle_select_modal) and (
            ("チェンジで獲得" in raw_txt) or (claim_name_peek == "次へ")
        )

        # Unified 2-tap multi-select handler for Anomaly `◆保留へ移動` (#753/#754) & #935 `buff_selected` (0/2 -> 1/2 -> 2/2):
        # 1st tap on an uncommitted card only focuses/previews ('再タップで選択'); 2nd tap commits it (①/②).
        multi_meta_src = (
            (claim_act.payload or {})
            if (
                claim_act is not None
                and is_battle_select_claim
                and int((claim_act.payload or {}).get("max_select_count") or 1) >= 2
            )
            else next(
                (
                    (p.payload or {})
                    for p in preview_acts
                    if int((p.payload or {}).get("max_select_count") or 1) >= 2
                ),
                None,
            )
        )
        # Sticky multi-select guard: once a 2-select modal is open (or #753/#754/#935 was just played),
        # never fall back to 1-card single-select even if a single frame's OCR misses '1/2' or 'キャンセル'.
        # Scope strictly to 'held'/'buff_selected' so #22 move_target='hand' is never coerced into multi-select.
        fb_src_cand = (
            (claim_act.payload or {})
            if (claim_act is not None and is_battle_select_claim)
            else ((preview_acts[0].payload or {}) if preview_acts else {})
        )
        fb_target = str(fb_src_cand.get("move_target") or "")
        if (
            multi_meta_src is None
            and has_battle_select_modal
            and preview_acts
            and fb_target in ("held", "buff_selected")
            and (
                self._active_battle_multi_select_max >= 2
                or (fb_target == "held" and self._last_battle_played_base_id == 753)
                or (fb_target == "buff_selected" and self._last_battle_played_base_id == 935)
            )
        ):
            multi_meta_src = dict(fb_src_cand)
            multi_meta_src["max_select_count"] = max(2, int(self._active_battle_multi_select_max or 2))
        if multi_meta_src is not None and preview_acts:
            m_max_sel = max(2, int(multi_meta_src.get("max_select_count") or 2))
            self._active_battle_multi_select_max = max(self._active_battle_multi_select_max, m_max_sel)
            m_target = str(multi_meta_src.get("move_target") or "held")
            m_source = str(multi_meta_src.get("move_source") or "deck_or_discard")
            m_committed = [
                int(s)
                for s in (
                    multi_meta_src.get("committed_slots")
                    if multi_meta_src.get("committed_slots") is not None
                    else (multi_meta_src.get("selected_slots") or ())
                )
            ]
            m_focused_raw = multi_meta_src.get("focused_slot")
            m_focused = int(m_focused_raw) if m_focused_raw is not None else None
            m_sel_cnt = int(
                multi_meta_src.get("selected_count")
                if multi_meta_src.get("selected_count") is not None
                else len(m_committed)
            )
            m_pv_cid_raw = multi_meta_src.get("preview_card_id") or (
                (claim_act.payload or {}).get("card_id") if claim_act is not None else None
            )
            m_pv_cid = int(m_pv_cid_raw) if m_pv_cid_raw else None
            m_pv_name = str(
                multi_meta_src.get("preview_card_name")
                or ((claim_act.payload or {}).get("title") if claim_act is not None else "")
                or ""
            )
            m_pv_eff = str(
                multi_meta_src.get("preview_effect")
                or (claim_act.description if claim_act is not None else "")
                or ""
            )
            preview_by_slot_m = {
                s: p
                for p in preview_acts
                if (s := self._extract_reward_slot_idx(p)) is not None
            }
            # Record currently previewed slot score (even at 0/2 before claim_act activates!)
            shown_slot_m = (
                m_focused
                if m_focused is not None
                else (int(self._last_clicked_grid_slot) if self._last_clicked_grid_slot is not None else None)
            )
            if shown_slot_m is not None and (m_pv_cid is not None or m_pv_name):
                m_sc = self._score_battle_tutor_card(
                    card_id=m_pv_cid,
                    title=m_pv_name,
                    desc=m_pv_eff,
                    obs=obs,
                    target_effect=target_eff,
                    guide=guide,
                    plan=plan,
                    p_idol_id=resolved_pid,
                    move_target=m_target,
                    move_source=m_source,
                )
                self._reward_seen_slots[shown_slot_m] = (m_sc, m_pv_cid, m_pv_name)

            # #753/#754 本領発揮(+): `holdSelectedUpto(2)` + `target:held { g.scoreTimes+=1; g.cost-=6/-2 }`.
            # Cards ALREADY in 保留 before playing #753/#754 still receive the buff when we skip (✕ キャンセル) or pick fewer!
            # IMPORTANT: Restrict 753-specific skip/scorer-only filtering strictly to `_last_battle_played_base_id == 753`
            # so non-#753 `holdSelectedUpto(2)` modals (e.g. #172 P-item #533 Turn 1 EOT) can still hold setup cards cleanly.
            skip_hold_act = next(
                (
                    a for a in legal_actions
                    if str((a.payload or {}).get("name") or "") in ("スキップ", "移動しない", "選択しない", "キャンセル")
                ),
                cancel_act,
            )
            is_753_upto_hold = bool(
                m_target == "held"
                and self._last_battle_played_base_id == 753
            )

            def _is_worthy_753_card(cid_opt: Optional[int], ttl_opt: str, dsc_opt: str, sc_val: int) -> bool:
                if sc_val <= 4_000:
                    return False
                if cid_opt:
                    r_753 = self.db.get_card_by_id(int(cid_opt))
                    if r_753 is not None:
                        if str(r_753.get("rarity") or "").upper() == "N":
                            return False
                        return _count_direct_score_hits(r_753, str(r_753.get("dsl_actions") or "").lower()) > 0
                txt_753 = f"{ttl_opt} {dsc_opt}"
                return ("基本" not in ttl_opt) and any(k in txt_753 for k in ("スコア+", "パラメータ+"))

            worthy_pre_held: List[int] = []
            if is_753_upto_hold and self._last_battle_played_base_id == 753 and self._pre_play_held_card_ids:
                for hcid in self._pre_play_held_card_ids:
                    h_sc = self._score_battle_tutor_card(
                        card_id=hcid,
                        title="",
                        desc="",
                        obs=obs,
                        target_effect=target_eff,
                        guide=guide,
                        plan=plan,
                        p_idol_id=resolved_pid,
                        move_target="held",
                        move_source="deck_or_discard",
                    )
                    if _is_worthy_753_card(hcid, "", "", h_sc):
                        worthy_pre_held.append(int(hcid))

            deck_has_unheld_787 = bool(
                any(self._resolve_card_base_id(dcid) == 787 for dcid in (getattr(self.tracker, "produce_deck", None) or ()))
                and not any(self._resolve_card_base_id(hcid) == 787 for hcid in worthy_pre_held)
            )

            # Fast-skip when 2 worthy scoring cards are ALREADY in 保留 (moving new cards would evict them!)
            if (
                is_753_upto_hold
                and len(worthy_pre_held) >= 2
                and not deck_has_unheld_787
                and skip_hold_act is not None
            ):
                if m_committed:
                    ds_pre = m_committed[0]
                    d_pre_act = preview_by_slot_m.get(ds_pre)
                    if d_pre_act is not None and self._reward_slot_attempts.get(ds_pre, 0) < 6:
                        self._reward_slot_attempts[ds_pre] = self._reward_slot_attempts.get(ds_pre, 0) + 1
                        self._last_clicked_grid_slot = ds_pre
                        return DecisionResult(
                            choice_id=d_pre_act.choice_id,
                            reason=f"LocalAgent(multi-held): Deselecting slot #{ds_pre + 1} before skipping (2 pre-held targets {worthy_pre_held})",
                            source="local_hybrid",
                        )
                if hasattr(self.battle_planner, "reconcile_hold_upto_selection"):
                    self.battle_planner.reconcile_hold_upto_selection(
                        pre_held_card_ids=self._pre_play_held_card_ids,
                        newly_moved_card_ids=[],
                        source_card_id=self._last_battle_played_card_id,
                        source_base_id=self._last_battle_played_base_id,
                    )
                self._last_battle_played_card_id = 0
                self._last_battle_played_base_id = 0
                self._pre_play_held_card_ids.clear()
                self._clear_reward_scan_state()
                return DecisionResult(
                    choice_id=skip_hold_act.choice_id,
                    reason=f"LocalAgent(multi-held): 2 target cards {worthy_pre_held} already in 保留; skipping hold selection via {skip_hold_act.description}",
                    source="local_hybrid",
                )

            # If resumed directly onto an already-full (e.g. 2/2) committed modal with no prior scan, confirm cleanly
            if (
                claim_act is not None
                and is_battle_select_claim
                and m_sel_cnt >= m_max_sel
                and len(self._reward_seen_slots) <= 1
                and self._last_clicked_grid_slot is None
            ):
                if m_target in ("hand", "held") and m_pv_cid and hasattr(self.battle_planner, "notify_cards_moved"):
                    self.battle_planner.notify_cards_moved([m_pv_cid], destination=m_target, source=m_source)
                self._clear_reward_scan_state()
                return DecisionResult(
                    choice_id=claim_act.choice_id,
                    reason=f"LocalAgent(multi-{m_target}): Confirming pre-committed {m_sel_cnt}/{m_max_sel} cards -> {claim_act.description}",
                    source="local_hybrid",
                )

            # Determine how many NEW cards we want to move into 保留 without evicting existing pre-held targets
            desired_new_holds = 1 if (is_753_upto_hold and len(worthy_pre_held) == 1 and not deck_has_unheld_787) else m_max_sel

            # Phase 1: Free 1-tap scanning (1 tap only previews '再タップで選択' without changing 0/2!)
            high_prio_m = [
                s
                for s, v in self._reward_seen_slots.items()
                if v[0] >= 18_000 and (not is_753_upto_hold or _is_worthy_753_card(v[1], v[2], "", v[0]))
            ]
            scan_cap_m = min(16, len(preview_by_slot_m))
            unvisited_m = [
                p
                for p in preview_acts
                if (s := self._extract_reward_slot_idx(p)) is not None
                and s not in self._reward_seen_slots
                and s not in m_committed
                and self._reward_slot_attempts.get(s, 0) < 2
            ]
            if len(high_prio_m) >= desired_new_holds or len(self._reward_seen_slots) >= scan_cap_m:
                unvisited_m = []
            if unvisited_m:
                nxt_m = unvisited_m[0]
                nslot_m = self._extract_reward_slot_idx(nxt_m)
                if nslot_m is not None:
                    self._reward_slot_attempts[nslot_m] = self._reward_slot_attempts.get(nslot_m, 0) + 1
                    self._last_clicked_grid_slot = nslot_m
                return DecisionResult(
                    choice_id=nxt_m.choice_id,
                    reason=f"LocalAgent(multi-hold): 1-tap scanning unseen slot #{(nslot_m or 0) + 1} (seen={sorted(self._reward_seen_slots)}, comm={m_committed}, cnt={m_sel_cnt}/{m_max_sel})",
                    source="local_hybrid",
                )

            # Phase 2: Rank seen non-trouble candidates (0 to desired_new_holds) and order #787 SECOND when paired in held
            min_valid_score_m = -4_000 if m_target == "buff_selected" else -50_000
            if is_753_upto_hold:
                valid_ranked_m = sorted(
                    [
                        (s, v)
                        for s, v in self._reward_seen_slots.items()
                        if _is_worthy_753_card(v[1], v[2], "", v[0])
                    ],
                    key=lambda kv: kv[1][0],
                    reverse=True,
                )
                # If 1 pre-held target exists, only pick 2 new cards if BOTH strictly outscore the pre-held target by >=3000 (or #787)
                eff_cap_m = desired_new_holds
                if len(worthy_pre_held) == 1 and len(valid_ranked_m) >= 2:
                    pre0_sc = self._score_battle_tutor_card(
                        card_id=worthy_pre_held[0],
                        title="",
                        desc="",
                        obs=obs,
                        target_effect=target_eff,
                        guide=guide,
                        plan=plan,
                        p_idol_id=resolved_pid,
                        move_target="held",
                        move_source="deck_or_discard",
                    )
                    if all(kv[1][0] >= pre0_sc + 3_000 for kv in valid_ranked_m[:2]):
                        eff_cap_m = m_max_sel
                if valid_ranked_m:
                    target_order_m = [s for s, _ in valid_ranked_m[:eff_cap_m]]
                elif skip_hold_act is not None:
                    # 0 worthy scoring cards in deck/discard -> skip via ✕ キャンセル (buffs pre-held cards without polluting 保留!)
                    target_order_m = []
                else:
                    fallback_non_trouble = sorted(
                        [(s, v) for s, v in self._reward_seen_slots.items() if v[0] > -50_000],
                        key=lambda kv: kv[1][0],
                        reverse=True,
                    )
                    target_order_m = [s for s, _ in fallback_non_trouble[:1]]
            else:
                valid_ranked_m = sorted(
                    [(s, v) for s, v in self._reward_seen_slots.items() if v[0] > min_valid_score_m],
                    key=lambda kv: kv[1][0],
                    reverse=True,
                )
                if not valid_ranked_m and self._reward_seen_slots:
                    if m_target == "held" and skip_hold_act is not None:
                        target_order_m = []
                    else:
                        valid_ranked_m = sorted(
                            [(s, v) for s, v in self._reward_seen_slots.items() if v[0] > -50_000],
                            key=lambda kv: kv[1][0],
                            reverse=True,
                        )[:1] or sorted(list(self._reward_seen_slots.items()), key=lambda kv: kv[1][0], reverse=True)[:1]
                        target_order_m = [s for s, _ in valid_ranked_m[:m_max_sel]]
                else:
                    target_order_m = [s for s, _ in valid_ranked_m[:m_max_sel]]

            def _is_787_m(slot_k: int) -> bool:
                _sc, _cid, _ttl = self._reward_seen_slots.get(slot_k, (0, None, ""))
                if _cid and int(_cid) == 787:
                    return True
                if _cid:
                    _r = self.db.get_card_by_id(int(_cid))
                    if _r and int(_r.get("base_id") or _cid) == 787:
                        return True
                return "グランドフィナーレ" in str(_ttl or "")

            if m_target == "held" and len(target_order_m) == 2 and _is_787_m(target_order_m[0]) and not _is_787_m(target_order_m[1]):
                target_order_m = [target_order_m[1], target_order_m[0]]

            target_set_m = set(target_order_m)
            # 2a. Deselect any committed slot outside target_set_m
            extra_comm = [s for s in m_committed if s not in target_set_m]
            if extra_comm:
                ds = extra_comm[0]
                d_act = preview_by_slot_m.get(ds)
                if d_act is not None and self._reward_slot_attempts.get(ds, 0) < 8:
                    self._reward_slot_attempts[ds] = self._reward_slot_attempts.get(ds, 0) + 1
                    self._last_clicked_grid_slot = ds
                    return DecisionResult(
                        choice_id=d_act.choice_id,
                        reason=f"LocalAgent(multi-{m_target}): Deselecting non-target committed slot #{ds + 1} (target={target_order_m})",
                        source="local_hybrid",
                    )
            # 2a-skip. If target_order_m is empty (0 worthy new holds) and nothing is committed -> skip via ✕ キャンセル!
            if not target_order_m and skip_hold_act is not None:
                if self._last_battle_played_base_id == 753 and hasattr(self.battle_planner, "reconcile_hold_upto_selection"):
                    self.battle_planner.reconcile_hold_upto_selection(
                        pre_held_card_ids=self._pre_play_held_card_ids,
                        newly_moved_card_ids=[],
                        source_card_id=self._last_battle_played_card_id,
                        source_base_id=self._last_battle_played_base_id,
                    )
                self._last_battle_played_card_id = 0
                self._last_battle_played_base_id = 0
                self._pre_play_held_card_ids.clear()
                self._clear_reward_scan_state()
                return DecisionResult(
                    choice_id=skip_hold_act.choice_id,
                    reason=f"LocalAgent(multi-held): No worthy scoring cards in deck/discard (pre_held={worthy_pre_held}); skipping via {skip_hold_act.description}",
                    source="local_hybrid",
                )
            # 2b. If #787 was committed first ahead of its partner (held only), deselect #787 once to preserve partner -> #787 order
            if (
                m_target == "held"
                and len(target_order_m) == 2
                and _is_787_m(target_order_m[1])
                and not _is_787_m(target_order_m[0])
                and (
                    (m_committed == [target_order_m[1]] and target_order_m[0] not in m_committed)
                    or m_committed == [target_order_m[1], target_order_m[0]]
                )
                and self._reward_slot_attempts.get(target_order_m[1], 0) < 8
            ):
                r_act = preview_by_slot_m.get(target_order_m[1])
                if r_act is not None:
                    self._reward_slot_attempts[target_order_m[1]] = self._reward_slot_attempts.get(target_order_m[1], 0) + 1
                    self._last_clicked_grid_slot = target_order_m[1]
                    return DecisionResult(
                        choice_id=r_act.choice_id,
                        reason=f"LocalAgent(multi-hold): Reordering #787 slot #{target_order_m[1] + 1} behind partner #{target_order_m[0] + 1}",
                        source="local_hybrid",
                    )
            # 2c. Focus (1st tap) or Commit (2nd tap on already-focused slot) each missing target in target_order_m.
            # NEVER fall through to 移動する while any target slot is still uncommitted (including focused '再タップで選択')!
            for tgt_s in target_order_m:
                if tgt_s not in m_committed:
                    t_act = preview_by_slot_m.get(tgt_s)
                    if t_act is not None and self._reward_slot_attempts.get(tgt_s, 0) < 8:
                        self._reward_slot_attempts[tgt_s] = self._reward_slot_attempts.get(tgt_s, 0) + 1
                        self._last_clicked_grid_slot = tgt_s
                        act_lbl = "Re-tapping to commit" if (m_focused == tgt_s) else "Focusing"
                        return DecisionResult(
                            choice_id=t_act.choice_id,
                            reason=f"LocalAgent(multi-{m_target}): {act_lbl} target slot #{tgt_s + 1} (target={target_order_m}, comm={m_committed})",
                            source="local_hybrid",
                        )
            # 2d. All target slots committed -> sync battle_planner (when moving) & confirm!
            if claim_act is not None and is_battle_select_claim:
                moved_cids_m = [
                    int(self._reward_seen_slots[s][1])
                    for s in target_order_m
                    if s in self._reward_seen_slots and self._reward_seen_slots[s][1]
                ]
                if m_target in ("hand", "held") and moved_cids_m and hasattr(self.battle_planner, "notify_cards_moved"):
                    self.battle_planner.notify_cards_moved(moved_cids_m, destination=m_target, source=m_source)
                if (
                    m_target == "held"
                    and self._last_battle_played_base_id == 753
                    and hasattr(self.battle_planner, "reconcile_hold_upto_selection")
                ):
                    self.battle_planner.reconcile_hold_upto_selection(
                        pre_held_card_ids=self._pre_play_held_card_ids,
                        newly_moved_card_ids=moved_cids_m,
                        source_card_id=self._last_battle_played_card_id,
                        source_base_id=753,
                    )
                self._last_battle_played_card_id = 0
                self._last_battle_played_base_id = 0
                self._pre_play_held_card_ids.clear()
                self._clear_reward_scan_state()
                return DecisionResult(
                    choice_id=claim_act.choice_id,
                    reason=f"LocalAgent(multi-{m_target}): Confirming {len(target_order_m)}/{m_max_sel} cards {moved_cids_m} -> {claim_act.description}",
                    source="local_hybrid",
                )
        ignore_change_upgrade = bool(is_change_pickup or is_change_swap)
        deck_has_trouble = self._deck_has_trouble_card()
        has_removable_unwanted: Optional[bool] = None
        if (is_removal or is_change_pickup) and not is_drink_flow:
            has_removable_unwanted = self._deck_has_removable_unwanted_card(
                target_effect=target_eff,
                guide=guide,
                plan=plan,
                p_idol_id=resolved_pid,
                ignore_upgrade=ignore_change_upgrade,
            )

        reroll_act = next(
            (
                a for a in legal_actions
                if str((a.payload or {}).get("name") or "") == "再抽選"
                and "ジュエル" not in str((a.payload or {}).get("title") or a.description)
            ),
            None,
        )
        avoid_reroll_ok = bool(
            reroll_act is not None
            and self._reward_reroll_attempts < 3
            and (not is_removal)
            and (not is_drink_flow)
        )
        early_reroll_ok = bool(
            self.preferences.reroll_early_non_exhaust_mental
            and reroll_act is not None
            and self._reward_reroll_attempts < 3
            and (not is_removal)
            and (not is_drink_flow)
            and int(getattr(obs, "week", 0) or 0) <= 6
        )

        # Direct selectable card options (not preview buttons)
        direct_card_opts = [
            a for a in legal_actions
            if (a.payload or {}).get("card_id") is not None and not is_preview_tok(str((a.payload or {}).get("name") or ""))
            and str((a.payload or {}).get("name") or "") not in ("受け取る", "強化する", "削除する", "チェンジする", "カスタマイズする", "移動する", "使用する", "決定", "選択する", "次へ")
        ]
        if direct_card_opts:
            if has_battle_select_modal:
                scored_direct_b = [
                    (
                        self._score_battle_tutor_card(
                            card_id=(a.payload or {}).get("card_id"),
                            title=str((a.payload or {}).get("title") or (a.payload or {}).get("name") or ""),
                            desc=str(a.description or ""),
                            obs=obs,
                            target_effect=target_eff,
                            guide=guide,
                            plan=plan,
                            p_idol_id=resolved_pid,
                            move_target=str((a.payload or {}).get("move_target") or "hand"),
                            move_source=str((a.payload or {}).get("move_source") or "deck_or_discard"),
                        ),
                        a,
                    )
                    for a in direct_card_opts
                ]
                best_b_score, best_b = max(scored_direct_b, key=lambda pair: pair[0])
                self._clear_reward_scan_state()
                return DecisionResult(
                    choice_id=best_b.choice_id,
                    reason=f"LocalAgent(battle-select): Direct pick (score={best_b_score}) -> {best_b.description}",
                    source="local_hybrid",
                )
            scored_direct = [
                (
                    self._score_skill_card(
                        card_id=(a.payload or {}).get("card_id"),
                        title=str((a.payload or {}).get("title") or (a.payload or {}).get("name") or ""),
                        desc=str(a.description or ""),
                        target_effect=target_eff,
                        guide=guide,
                        plan=plan,
                        for_removal=is_removal,
                        p_idol_id=resolved_pid,
                        in_change_pickup=is_change_pickup,
                        has_removable_unwanted=has_removable_unwanted,
                        check_same_card=(not is_delete_removal),
                        ignore_upgrade=ignore_change_upgrade,
                    ),
                    a,
                )
                for a in direct_card_opts
            ]
            best_direct_score, best_direct = max(scored_direct, key=lambda pair: pair[0])
            best_cid = (best_direct.payload or {}).get("card_id")
            used_direct_avoid_fallback = False
            if (
                (not is_removal)
                and (not is_drink_flow)
                and claim_name_peek not in ("強化する", "移動する")
                and best_direct_score <= -3_000
            ):
                if avoid_reroll_ok:
                    self._reward_reroll_attempts += 1
                    self._clear_reward_scan_state()
                    return DecisionResult(
                        choice_id=reroll_act.choice_id,
                        reason=(
                            f"LocalAgent(reward): All direct reward candidates avoided/forbidden "
                            f"(best=#{best_cid}, score={best_direct_score}); rerolling via 再抽選"
                        ),
                        source="local_hybrid",
                    )
                if not is_change_pickup:
                    skip_or_reject = next(
                        (
                            a for a in legal_actions
                            if str((a.payload or {}).get("name") or "") in ("スキップ", "受け取らない", "もらわない", "見送る", "キャンセル")
                        ),
                        None,
                    )
                    if skip_or_reject is not None:
                        self._clear_reward_scan_state()
                        self._reward_reroll_attempts = 0
                        return DecisionResult(
                            choice_id=skip_or_reject.choice_id,
                            reason=f"LocalAgent(reward): All direct reward candidates avoided/forbidden (best score={best_direct_score}); skipping",
                            source="local_hybrid",
                        )
                best_direct = max(
                    direct_card_opts,
                    key=lambda a: self._avoided_card_fallback_key(
                        (a.payload or {}).get("card_id"),
                        str((a.payload or {}).get("title") or (a.payload or {}).get("name") or ""),
                        str(a.description or ""),
                    ),
                )
                best_cid = (best_direct.payload or {}).get("card_id")
                used_direct_avoid_fallback = True
            if (not used_direct_avoid_fallback) and early_reroll_ok and self._is_non_exhaust_mental_card(
                best_cid,
                str((best_direct.payload or {}).get("title") or (best_direct.payload or {}).get("name") or ""),
                str(best_direct.description or ""),
                p_idol_id=resolved_pid,
            ):
                self._reward_reroll_attempts += 1
                self._clear_reward_scan_state()
                return DecisionResult(
                    choice_id=reroll_act.choice_id,
                    reason=f"LocalAgent(reward): Early card pickup/change best candidate #{best_cid} is non-exhaust M-card; rerolling via 再抽選",
                    source="local_hybrid",
                )
            if is_change_pickup:
                self._came_from_change_pickup = True
                self._pending_change_gain_card_id = int(best_cid) if best_cid else None
                if best_cid:
                    brow = self.db.get_card_by_id(int(best_cid))
                    self._pending_change_gain_base_id = (
                        int(brow.get("base_id") or best_cid) if brow else int(best_cid)
                    )
                else:
                    self._pending_change_gain_base_id = None
            elif is_removal:
                self._came_from_change_pickup = False
                self._pending_change_gain_card_id = None
                self._pending_change_gain_base_id = None
            self._reward_reroll_attempts = 0
            direct_reason = (
                f"LocalAgent(reward): All avoided & no reroll -> fallback 1-use-exhaust>SSR>SR>R>M>A -> {best_direct.description}"
                if used_direct_avoid_fallback
                else f"LocalAgent(reward): Direct card pick ({target_eff}) -> {best_direct.description}"
            )
            return DecisionResult(
                choice_id=best_direct.choice_id,
                reason=direct_reason,
                source="local_hybrid",
            )

        # Direct or multi-slot Drink Reward evaluation: pick globally best drink across all visible slots!
        if is_drink_flow and preview_acts and all(is_drink_opt(p) for p in preview_acts):
            drink_skip_act = next(
                (
                    a for a in legal_actions
                    if str((a.payload or {}).get("name") or "") in ("受け取らない", "スキップ", "見送る", "キャンセル")
                ),
                None,
            )
            if claim_act is None:
                best_drink_prev = max(
                    preview_acts,
                    key=lambda p: self._score_drink(
                        drink_id=(p.payload or {}).get("drink_id"),
                        title=str((p.payload or {}).get("title") or (p.payload or {}).get("name") or ""),
                        desc=str(p.description or ""),
                        target_effect=target_eff,
                        plan=plan,
                        p_idol_id=resolved_pid,
                    ),
                )
                best_prev_score = self._score_drink(
                    drink_id=(best_drink_prev.payload or {}).get("drink_id"),
                    title=str((best_drink_prev.payload or {}).get("title") or (best_drink_prev.payload or {}).get("name") or ""),
                    desc=str(best_drink_prev.description or ""),
                    target_effect=target_eff,
                    plan=plan,
                    p_idol_id=resolved_pid,
                )
                if best_prev_score <= -50_000 and drink_skip_act is not None:
                    self._reward_seen_slots.clear()
                    self._reward_slot_attempts.clear()
                    return DecisionResult(
                        choice_id=drink_skip_act.choice_id,
                        reason="LocalAgent(drink reward): All visible candidate drinks banned (青汁); skipping",
                        source="local_hybrid",
                    )
                return DecisionResult(
                    choice_id=best_drink_prev.choice_id,
                    reason=f"LocalAgent(drink reward): Choosing best drink -> {best_drink_prev.description}",
                    source="local_hybrid",
                )
            cur_did = (claim_act.payload or {}).get("drink_id")
            cur_dscore = self._score_drink(
                drink_id=cur_did,
                title=str((claim_act.payload or {}).get("title") or ""),
                desc=str(claim_act.description or ""),
                target_effect=target_eff,
                plan=plan,
                p_idol_id=resolved_pid,
            )
            prev_slots = [s for s in (self._extract_reward_slot_idx(p) for p in preview_acts) if s is not None]
            total_slots = max(len(preview_acts) + 1, (max(prev_slots) + 1) if prev_slots else 1)
            missing_slots = sorted(set(range(total_slots)) - set(prev_slots))
            cur_slot = missing_slots[0] if missing_slots else 0
            self._reward_seen_slots[cur_slot] = (cur_dscore, cur_did, str((claim_act.payload or {}).get("title") or ""))

            # Real Gakumas drink pickers have at most 3 candidates; >=4 indicates a single-drink popup banner split.
            if len(preview_acts) >= 4:
                self._reward_seen_slots.clear()
                self._reward_slot_attempts.clear()
                if cur_dscore <= -50_000 and drink_skip_act is not None:
                    return DecisionResult(
                        choice_id=drink_skip_act.choice_id,
                        reason=f"LocalAgent(drink reward): Single drink banned (青汁); choosing {drink_skip_act.description}",
                        source="local_hybrid",
                    )
                return DecisionResult(
                    choice_id=claim_act.choice_id,
                    reason=f"LocalAgent(drink reward): Claiming single-drink banner directly (score={cur_dscore}) -> {claim_act.description}",
                    source="local_hybrid",
                )

            # If any alternative drink thumbnail lacked a template drink_id, inspect unseen slots first
            unseen_unknown = [
                p for p in preview_acts
                if (p.payload or {}).get("drink_id") is None
                and (s := self._extract_reward_slot_idx(p)) is not None
                and s not in self._reward_seen_slots
                and self._reward_slot_attempts.get(s, 0) < 2
            ]
            if unseen_unknown:
                nxt_d = unseen_unknown[0]
                dslot = self._extract_reward_slot_idx(nxt_d)
                if dslot is not None:
                    self._reward_slot_attempts[dslot] = self._reward_slot_attempts.get(dslot, 0) + 1
                return DecisionResult(
                    choice_id=nxt_d.choice_id,
                    reason=f"LocalAgent(drink reward): Inspecting unidentified drink slot -> {nxt_d.description}",
                    source="local_hybrid",
                )

            best_other_prev = max(
                preview_acts,
                key=lambda p: self._score_drink(
                    drink_id=(p.payload or {}).get("drink_id"),
                    title=str((p.payload or {}).get("title") or (p.payload or {}).get("name") or ""),
                    desc=str(p.description or ""),
                    target_effect=target_eff,
                    plan=plan,
                    p_idol_id=resolved_pid,
                ),
            )
            best_other_score = self._score_drink(
                drink_id=(best_other_prev.payload or {}).get("drink_id"),
                title=str((best_other_prev.payload or {}).get("title") or (best_other_prev.payload or {}).get("name") or ""),
                desc=str(best_other_prev.description or ""),
                target_effect=target_eff,
                plan=plan,
                p_idol_id=resolved_pid,
            )
            best_other_slot = self._extract_reward_slot_idx(best_other_prev)
            best_seen_slot = max(self._reward_seen_slots, key=lambda k: self._reward_seen_slots[k][0])
            if (
                best_other_score > cur_dscore
                and best_other_slot not in self._reward_seen_slots
                and (best_other_slot is None or self._reward_slot_attempts.get(best_other_slot, 0) < 2)
            ):
                if best_other_slot is not None:
                    self._reward_slot_attempts[best_other_slot] = self._reward_slot_attempts.get(best_other_slot, 0) + 1
                return DecisionResult(
                    choice_id=best_other_prev.choice_id,
                    reason=f"LocalAgent(drink reward): Switching to higher-value drink ({best_other_score} > {cur_dscore}) -> {best_other_prev.description}",
                    source="local_hybrid",
                )
            if cur_slot != best_seen_slot and self._reward_slot_attempts.get(best_seen_slot, 0) < 3:
                best_prev = next(
                    (p for p in preview_acts if self._extract_reward_slot_idx(p) == best_seen_slot),
                    None,
                )
                if best_prev is not None:
                    self._reward_slot_attempts[best_seen_slot] = self._reward_slot_attempts.get(best_seen_slot, 0) + 1
                    return DecisionResult(
                        choice_id=best_prev.choice_id,
                        reason=f"LocalAgent(drink reward): Returning to best drink slot #{best_seen_slot + 1} (score={self._reward_seen_slots[best_seen_slot][0]})",
                        source="local_hybrid",
                    )
            best_seen_score = self._reward_seen_slots[best_seen_slot][0]
            self._reward_seen_slots.clear()
            self._reward_slot_attempts.clear()
            if cur_dscore <= -50_000 and best_seen_score <= -50_000 and drink_skip_act is not None:
                return DecisionResult(
                    choice_id=drink_skip_act.choice_id,
                    reason=f"LocalAgent(drink reward): Refusing banned drink (青汁); choosing {drink_skip_act.description}",
                    source="local_hybrid",
                )
            return DecisionResult(
                choice_id=claim_act.choice_id,
                reason=f"LocalAgent(drink reward): Claiming best drink (score={cur_dscore}) -> {claim_act.description}",
                source="local_hybrid",
            )

        if claim_act is not None:
            claim_name = str((claim_act.payload or {}).get("name") or "")
            claim_cid = (claim_act.payload or {}).get("card_id")
            claim_title = str((claim_act.payload or {}).get("title") or "")

            if claim_name == "カスタマイズする":
                self._customize_cards_tried += 1
                self._customize_clicked_tiles.clear()
                self._customize_target_card_id = int(claim_cid) if claim_cid else None
                self._customize_target_card_name = str(claim_title or "")
                return DecisionResult(
                    choice_id=claim_act.choice_id,
                    reason=f"LocalAgent(customize): Opening customize menu -> {claim_act.description}",
                    source="local_hybrid",
                )

            if is_removal and preview_acts:
                claim_slot = (claim_act.payload or {}).get("slot_idx")
                cur_slot = (
                    int(claim_slot)
                    if claim_slot is not None
                    else (
                        int(self._last_clicked_grid_slot)
                        if self._last_clicked_grid_slot is not None
                        else self._infer_current_reward_slot(preview_acts)
                    )
                )
                claim_is_custom = bool((claim_act.payload or {}).get("is_customized"))
                cur_score = (
                    self._score_skill_card(
                        card_id=int(claim_cid),
                        title=claim_title,
                        desc=str(claim_act.description or ""),
                        target_effect=target_eff,
                        guide=guide,
                        plan=plan,
                        for_removal=True,
                        p_idol_id=resolved_pid,
                        has_removable_unwanted=has_removable_unwanted,
                        check_same_card=(not is_delete_removal),
                        ignore_upgrade=is_change_swap,
                        is_customized=claim_is_custom,
                    )
                    if claim_cid
                    else (-18_000 if claim_is_custom else -500)
                )
                self._reward_grid_scores[cur_slot] = cur_score
                self._reward_visited_grid_slots.add(cur_slot)
                unvisited_grid = [
                    p for p in preview_acts
                    if (
                        (s := self._extract_reward_slot_idx(p)) is None
                        or (s != cur_slot and s not in self._reward_visited_grid_slots)
                    )
                ]
                # When deleting in shop with a Trouble (T) card in deck (or on first shop probe where W1-W5
                # events may have injected an untracked #23 眠気), keep scanning until we locate the T card (>=4000).
                # Similarly, during チェンジ/削除, if the deck contains user-configured avoid_card_ids or forbidden cards,
                # keep scanning the visible deck grid so we ALWAYS swap/delete those avoided cards first!
                deck_has_avoid_or_forbidden = False
                if self.tracker is not None and self.tracker.produce_deck:
                    for _dcid in self.tracker.produce_deck:
                        _drow = self.db.get_card_by_id(int(_dcid))
                        _dbase = int(_drow.get("base_id") or _dcid) if _drow else int(_dcid)
                        if (
                            self._is_avoid_card(int(_dcid), base_id=_dbase)
                            or self._is_forbidden_card(
                                card_id=int(_dcid),
                                base_id=_dbase,
                                cname=str((_drow or {}).get("name") or ""),
                                p_idol_id=resolved_pid,
                                guide=guide,
                            )
                        ):
                            deck_has_avoid_or_forbidden = True
                            break
                prefer_trouble_scan = bool(
                    is_delete_removal
                    and (deck_has_trouble or (self._in_shop_visit and not self._first_shop_delete_done))
                    and cur_score < 4000
                    and unvisited_grid
                    and self._reward_preview_count < 16
                )
                prefer_avoid_scan = bool(
                    is_removal
                    and deck_has_avoid_or_forbidden
                    and cur_score < 2500
                    and unvisited_grid
                    and self._reward_preview_count < 14
                )
                prefer_high_removal_scan = prefer_trouble_scan or prefer_avoid_scan
                if (
                    cur_score >= 4000
                    or (cur_score >= 2500 and not prefer_trouble_scan)
                    or (cur_score > 0 and not prefer_high_removal_scan)
                ):
                    if is_delete_removal and self._shop_visit_count <= 1:
                        self._first_shop_delete_done = True
                    if claim_name == "チェンジする":
                        self._commit_change_to_tracker(claim_cid, claim_title)
                    self._came_from_change_pickup = False
                    self._pending_change_gain_card_id = None
                    self._pending_change_gain_base_id = None
                    self._clear_reward_scan_state()
                    return DecisionResult(
                        choice_id=claim_act.choice_id,
                        reason=f"LocalAgent(removal): Confirming weak/trouble card (score={cur_score}) -> {claim_act.description}",
                        source="local_hybrid",
                    )
                max_grid_scans = 14 if prefer_high_removal_scan else (12 if cur_score <= -1500 else 6)
                non_custom_unvisited = [
                    p for p in unvisited_grid
                    if not (p.payload or {}).get("is_customized")
                ]
                scan_pool = non_custom_unvisited or unvisited_grid
                if scan_pool and self._reward_preview_count < max_grid_scans:
                    self._reward_preview_count += 1
                    nxt = max(
                        scan_pool,
                        key=lambda a: (
                            -1 if (a.payload or {}).get("is_customized") else (
                                1 if ("暗灰" in a.description or "基本" in a.description or "暗灰" in str((a.payload or {}).get("title") or "")) else 0
                            ),
                            self._extract_reward_slot_idx(a) or 0,
                        ),
                    )
                    nslot = self._extract_reward_slot_idx(nxt)
                    if nslot is not None:
                        self._reward_visited_grid_slots.add(nslot)
                        self._last_clicked_grid_slot = nslot
                    return DecisionResult(
                        choice_id=nxt.choice_id,
                        reason=f"LocalAgent(removal): Inspecting deck slot (cur_score={cur_score}) -> {nxt.description}",
                        source="local_hybrid",
                    )
                if (
                    self._reward_grid_scores
                    and max(self._reward_grid_scores.values()) < 0
                    and getattr(self, "_reward_grid_can_flip_scroll", False)
                ):
                    self._reward_grid_request_scroll = "flip"
                    return DecisionResult(
                        choice_id=claim_act.choice_id,
                        reason="LocalAgent(removal): Requesting scroll to opposite end of deck to find weaker card",
                        source="local_hybrid",
                    )
                if claim_is_custom and claim_name == "チェンジする":
                    # On mandatory H.I.F チェンジ, cancelling only loops back to Page 1 (which has no skip);
                    # immediately switch to the best non-customized deck slot instead!
                    non_cust_alts = [
                        p for p in preview_acts
                        if not (p.payload or {}).get("is_customized")
                        and self._extract_reward_slot_idx(p) != cur_slot
                    ]
                    if non_cust_alts:
                        best_nc = max(
                            non_cust_alts,
                            key=lambda p: self._reward_grid_scores.get(self._extract_reward_slot_idx(p) or -1, -99_999),
                        )
                        nc_slot = self._extract_reward_slot_idx(best_nc)
                        if nc_slot is not None:
                            self._last_clicked_grid_slot = nc_slot
                        return DecisionResult(
                            choice_id=best_nc.choice_id,
                            reason=f"LocalAgent(removal): Protecting customized slot #{cur_slot + 1}; switching to non-customized slot -> {best_nc.description}",
                            source="local_hybrid",
                        )
                if (
                    cancel_act is not None
                    and (
                        (
                            claim_name == "チェンジする"
                            and (not self._came_from_change_pickup)
                            and self._reward_cancel_attempts == 0
                            and cur_score < -250
                        )
                        or (
                            claim_name == "削除する"
                            and (
                                (cur_score < -250 and (not self._came_from_change_pickup) and self._reward_cancel_attempts == 0)
                                or (claim_is_custom and self._reward_cancel_attempts < 2)
                            )
                        )
                    )
                ):
                    self._reward_cancel_attempts += 1
                    self._pending_change_gain_card_id = None
                    self._pending_change_gain_base_id = None
                    self._clear_reward_scan_state()
                    return DecisionResult(
                        choice_id=cancel_act.choice_id,
                        reason=f"LocalAgent(removal): Cancelling {claim_name} to protect {'customized' if claim_is_custom else 'strong'} card (score={cur_score})",
                        source="local_hybrid",
                    )
                if self._reward_grid_scores:
                    best_grid_slot = max(self._reward_grid_scores, key=lambda k: self._reward_grid_scores[k])
                    if best_grid_slot != cur_slot and self._reward_grid_scores[best_grid_slot] > cur_score:
                        best_prev = next(
                            (p for p in preview_acts if self._extract_reward_slot_idx(p) == best_grid_slot),
                            None,
                        )
                        if best_prev is not None:
                            self._last_clicked_grid_slot = best_grid_slot
                            return DecisionResult(
                                choice_id=best_prev.choice_id,
                                reason=f"LocalAgent(removal): Returning to least-costly swap slot #{best_grid_slot + 1} (score={self._reward_grid_scores[best_grid_slot]} > {cur_score})",
                                source="local_hybrid",
                            )
                if is_delete_removal and self._shop_visit_count <= 1:
                    self._first_shop_delete_done = True
                if claim_name == "チェンジする":
                    self._commit_change_to_tracker(claim_cid, claim_title)
                self._came_from_change_pickup = False
                self._pending_change_gain_card_id = None
                self._pending_change_gain_base_id = None
                self._clear_reward_scan_state()
                return DecisionResult(
                    choice_id=claim_act.choice_id,
                    reason=f"LocalAgent(reward): Claiming/confirming {claim_name} ({claim_act.description})",
                    source="local_hybrid",
                )

            # Skill card 3-choice reward / Upgrade / #22 Tutor / #829 use_selected / #935 buff_selected: inspect candidates cleanly
            if preview_acts and not is_removal:
                if (
                    obs is not None
                    and int(obs.week or 0) >= 9
                    and not is_battle_select_claim
                    and claim_name not in ("強化する", "移動する", "使用する", "選択する", "チェンジする", "削除する")
                    and "次へ" in str(claim_act.description or "")
                    and len(preview_acts) >= 3
                ):
                    self._clear_reward_scan_state()
                    return DecisionResult(
                        choice_id=claim_act.choice_id,
                        reason=f"LocalAgent(post-exam): Skipping memory showcase card scan -> {claim_act.description}",
                        source="local_hybrid",
                    )
                parsed_cid = int(claim_cid) if claim_cid else None
                in_chg_pick = is_change_pickup and (not is_battle_select_claim) and (claim_name not in ("強化する", "移動する"))
                claim_payload = claim_act.payload or {}
                move_target = str(
                    claim_payload.get("move_target")
                    or (
                        "use_selected"
                        if claim_name == "使用する"
                        else (
                            "buff_selected"
                            if claim_name == "選択する"
                            else ("held" if ("保留" in str(claim_title or "") or "保留" in str(claim_act.description or "") or "保留" in raw_txt) else "hand")
                        )
                    )
                )
                move_source = str(claim_payload.get("move_source") or "deck_or_discard")
                max_select_count = max(1, int(claim_payload.get("max_select_count") or 1)) if is_battle_select_claim else 1
                selected_slots_live: List[int] = [
                    int(s) for s in (claim_payload.get("selected_slots") or ())
                ]
                if is_battle_select_claim:
                    cur_score = self._score_battle_tutor_card(
                        card_id=parsed_cid,
                        title=claim_title,
                        desc=str(claim_act.description or ""),
                        obs=obs,
                        target_effect=target_eff,
                        guide=guide,
                        plan=plan,
                        p_idol_id=resolved_pid,
                        move_target=move_target,
                        move_source=move_source,
                    )
                else:
                    cur_score = self._score_skill_card(
                        card_id=parsed_cid,
                        title=claim_title,
                        desc=str(claim_act.description or ""),
                        target_effect=target_eff,
                        guide=guide,
                        plan=plan,
                        for_removal=False,
                        p_idol_id=resolved_pid,
                        in_change_pickup=in_chg_pick,
                        has_removable_unwanted=has_removable_unwanted if in_chg_pick else None,
                        ignore_upgrade=in_chg_pick,
                        for_upgrade=(claim_name == "強化する"),
                    )
                claim_slot = claim_payload.get("slot_idx")
                prev_slots = [s for s in (self._extract_reward_slot_idx(p) for p in preview_acts) if s is not None]
                is_full_grid_previews = has_grid_previews or (
                    len(prev_slots) >= 4 and set(prev_slots) == set(range(len(prev_slots)))
                )
                if max_select_count >= 2 and self._last_clicked_grid_slot is not None and (
                    not selected_slots_live or int(self._last_clicked_grid_slot) in selected_slots_live
                ):
                    cur_slot = int(self._last_clicked_grid_slot)
                elif claim_slot is not None:
                    cur_slot = int(claim_slot)
                elif selected_slots_live:
                    cur_slot = int(selected_slots_live[-1])
                elif is_full_grid_previews:
                    cur_slot = int(self._last_clicked_grid_slot) if self._last_clicked_grid_slot is not None else 0
                else:
                    cur_slot = self._infer_current_reward_slot(preview_acts)
                if not selected_slots_live and is_battle_select_claim:
                    selected_slots_live = [cur_slot]
                self._reward_seen_slots[cur_slot] = (cur_score, parsed_cid, claim_title)

                early_tutor_thresh = 23_500 if move_target == "use_selected" else 18_000
                if is_battle_select_claim and max_select_count == 1 and cur_score >= early_tutor_thresh:
                    if move_target in ("hand", "held") and parsed_cid and hasattr(self.battle_planner, "notify_cards_moved"):
                        self.battle_planner.notify_cards_moved(
                            [parsed_cid],
                            destination=move_target,
                            source=move_source,
                        )
                    self._clear_reward_scan_state()
                    return DecisionResult(
                        choice_id=claim_act.choice_id,
                        reason=f"LocalAgent(tutor-{move_target}): Found priority combo card (score={cur_score}) -> {claim_act.description}",
                        source="local_hybrid",
                    )

                unvisited_prevs = [
                    p for p in preview_acts
                    if (s := self._extract_reward_slot_idx(p)) is not None
                    and s not in self._reward_seen_slots
                    and self._reward_slot_attempts.get(s, 0) < 2
                ]
                if claim_name == "強化する" and len(self._reward_seen_slots) >= 4:
                    unvisited_prevs = []
                elif is_battle_select_claim:
                    max_seen_score = max(v[0] for v in self._reward_seen_slots.values())
                    max_tutor_scans = 16 if max_seen_score < early_tutor_thresh else 8
                    if len(self._reward_seen_slots) >= max_tutor_scans:
                        unvisited_prevs = []
                if unvisited_prevs:
                    nxt = unvisited_prevs[0]
                    nslot = self._extract_reward_slot_idx(nxt)
                    if nslot is not None:
                        self._reward_slot_attempts[nslot] = self._reward_slot_attempts.get(nslot, 0) + 1
                        self._last_clicked_grid_slot = nslot
                    return DecisionResult(
                        choice_id=nxt.choice_id,
                        reason=f"LocalAgent(reward): Scanning unseen card slot (cur={cur_slot}, score={cur_score}, seen={sorted(self._reward_seen_slots)})",
                        source="local_hybrid",
                    )

                used_avoid_fallback = False
                if self._reward_seen_slots:
                    best_slot = max(self._reward_seen_slots, key=lambda k: self._reward_seen_slots[k][0])
                    best_seen_score, best_seen_cid, best_seen_title = self._reward_seen_slots[best_slot]
                    if (not is_battle_select_claim) and claim_name not in ("強化する", "移動する") and best_seen_score <= -3_000:
                        if avoid_reroll_ok and claim_name in ("受け取る", "次へ"):
                            self._reward_reroll_attempts += 1
                            self._clear_reward_scan_state()
                            return DecisionResult(
                                choice_id=reroll_act.choice_id,
                                reason=(
                                    f"LocalAgent(reward): All scanned cards avoided/forbidden "
                                    f"(best score={best_seen_score}); rerolling via 再抽選"
                                ),
                                source="local_hybrid",
                            )
                        if not in_chg_pick:
                            skip_or_reject = next(
                                (
                                    a for a in legal_actions
                                    if a is not claim_act
                                    and str((a.payload or {}).get("name") or "") in ("スキップ", "受け取らない", "もらわない", "見送る", "キャンセル")
                                ),
                                None,
                            )
                            if skip_or_reject is not None:
                                self._clear_reward_scan_state()
                                self._reward_reroll_attempts = 0
                                return DecisionResult(
                                    choice_id=skip_or_reject.choice_id,
                                    reason=f"LocalAgent(reward): All scanned cards harmful/forbidden (best score={best_seen_score}); skipping",
                                    source="local_hybrid",
                                )
                        best_slot = max(
                            self._reward_seen_slots,
                            key=lambda k: self._avoided_card_fallback_key(
                                self._reward_seen_slots[k][1],
                                self._reward_seen_slots[k][2],
                            ),
                        )
                        best_seen_score, best_seen_cid, best_seen_title = self._reward_seen_slots[best_slot]
                        used_avoid_fallback = True
                    if (
                        (not used_avoid_fallback)
                        and early_reroll_ok
                        and claim_name in ("受け取る", "次へ")
                        and self._is_non_exhaust_mental_card(best_seen_cid, best_seen_title, "", p_idol_id=resolved_pid)
                    ):
                        self._reward_reroll_attempts += 1
                        self._clear_reward_scan_state()
                        return DecisionResult(
                            choice_id=reroll_act.choice_id,
                            reason=(
                                f"LocalAgent(reward): Early pickup/change best candidate #{best_seen_cid} "
                                f"({best_seen_title}) is non-exhaust M-card; rerolling via 再抽選"
                            ),
                            source="local_hybrid",
                        )
                    if cur_slot != best_slot and self._reward_slot_attempts.get(best_slot, 0) < 3:
                        best_prev = next(
                            (p for p in preview_acts if self._extract_reward_slot_idx(p) == best_slot),
                            None,
                        )
                        if best_prev is not None:
                            self._reward_slot_attempts[best_slot] = self._reward_slot_attempts.get(best_slot, 0) + 1
                            self._last_clicked_grid_slot = best_slot
                            sw_reason = (
                                (
                                    f"LocalAgent(reward): All avoided & no reroll -> switching to fallback slot #{best_slot + 1} "
                                    f"(#{best_seen_cid} {best_seen_title}, 1-use-exhaust>SSR>SR>R>M>A)"
                                )
                                if used_avoid_fallback
                                else (
                                    f"LocalAgent(reward): Switching to best card slot #{best_slot + 1} "
                                    f"(score={self._reward_seen_slots[best_slot][0]} >= {cur_score})"
                                )
                            )
                            return DecisionResult(
                                choice_id=best_prev.choice_id,
                                reason=sw_reason,
                                source="local_hybrid",
                            )
                if (not used_avoid_fallback) and (not in_chg_pick) and (not is_battle_select_claim) and claim_name not in ("強化する", "移動する") and cur_score <= -3_000:
                    if avoid_reroll_ok and claim_name in ("受け取る", "次へ"):
                        self._reward_reroll_attempts += 1
                        self._clear_reward_scan_state()
                        return DecisionResult(
                            choice_id=reroll_act.choice_id,
                            reason=(
                                f"LocalAgent(reward): All scanned cards avoided/forbidden "
                                f"(best score={cur_score}); rerolling via 再抽選"
                            ),
                            source="local_hybrid",
                        )
                    skip_or_reject = next(
                        (
                            a for a in legal_actions
                            if a is not claim_act
                            and str((a.payload or {}).get("name") or "") in ("スキップ", "受け取らない", "もらわない", "見送る", "キャンセル")
                        ),
                        None,
                    )
                    if skip_or_reject is not None:
                        self._clear_reward_scan_state()
                        self._reward_reroll_attempts = 0
                        return DecisionResult(
                            choice_id=skip_or_reject.choice_id,
                            reason=f"LocalAgent(reward): All scanned cards harmful/forbidden (best score={cur_score}); skipping",
                            source="local_hybrid",
                        )
                if in_chg_pick or ("チェンジで獲得" in raw_txt) or (claim_name == "次へ"):
                    self._came_from_change_pickup = True
                    self._pending_change_gain_card_id = parsed_cid
                    if parsed_cid:
                        crow_pg = self.db.get_card_by_id(parsed_cid)
                        self._pending_change_gain_base_id = (
                            int(crow_pg.get("base_id") or parsed_cid) if crow_pg else parsed_cid
                        )
                    else:
                        self._pending_change_gain_base_id = None
                if is_battle_select_claim and move_target in ("hand", "held") and parsed_cid and hasattr(self.battle_planner, "notify_cards_moved"):
                    self.battle_planner.notify_cards_moved(
                        [parsed_cid],
                        destination=move_target,
                        source=move_source,
                    )
                self._clear_reward_scan_state()
                self._reward_reroll_attempts = 0
                claim_reason = (
                    f"LocalAgent(reward): All avoided & no reroll -> fallback 1-use-exhaust>SSR>SR>R>M>A (score={cur_score}) -> {claim_act.description}"
                    if used_avoid_fallback
                    else f"LocalAgent(reward): Claiming best evaluated card (score={cur_score}) -> {claim_act.description}"
                )
                return DecisionResult(
                    choice_id=claim_act.choice_id,
                    reason=claim_reason,
                    source="local_hybrid",
                )

            claim_did = (claim_act.payload or {}).get("drink_id")
            if (not is_removal) and claim_name == "受け取る" and self._is_banned_drink(
                claim_did,
                claim_title,
                str(claim_act.description or ""),
            ):
                skip_banned_drink = next(
                    (
                        a for a in legal_actions
                        if a is not claim_act
                        and str((a.payload or {}).get("name") or "") in ("受け取らない", "スキップ", "見送る", "キャンセル")
                    ),
                    None,
                )
                if skip_banned_drink is not None:
                    self._clear_reward_scan_state()
                    self._reward_reroll_attempts = 0
                    return DecisionResult(
                        choice_id=skip_banned_drink.choice_id,
                        reason=f"LocalAgent(drink reward): Refusing banned drink (青汁); choosing {skip_banned_drink.description}",
                        source="local_hybrid",
                    )

            if (not is_removal) and (not is_change_pickup) and claim_cid and claim_name == "受け取る":
                single_score = self._score_skill_card(
                    card_id=int(claim_cid),
                    title=claim_title,
                    desc=str(claim_act.description or ""),
                    target_effect=target_eff,
                    guide=guide,
                    plan=plan,
                    for_removal=False,
                    p_idol_id=resolved_pid,
                )
                if single_score <= -3_000:
                    if avoid_reroll_ok and claim_name in ("受け取る", "次へ"):
                        self._reward_reroll_attempts += 1
                        self._clear_reward_scan_state()
                        return DecisionResult(
                            choice_id=reroll_act.choice_id,
                            reason=(
                                f"LocalAgent(reward): Single card avoided/forbidden "
                                f"(score={single_score}); rerolling via 再抽選"
                            ),
                            source="local_hybrid",
                        )
                    skip_or_reject = next(
                        (
                            a for a in legal_actions
                            if a is not claim_act
                            and str((a.payload or {}).get("name") or "") in ("スキップ", "受け取らない", "もらわない", "見送る", "キャンセル")
                        ),
                        None,
                    )
                    if skip_or_reject is not None:
                        self._clear_reward_scan_state()
                        self._reward_reroll_attempts = 0
                        return DecisionResult(
                            choice_id=skip_or_reject.choice_id,
                            reason=f"LocalAgent(reward): Single card harmful/forbidden (score={single_score}); skipping",
                            source="local_hybrid",
                        )

            if (
                early_reroll_ok
                and claim_name in ("受け取る", "次へ")
                and claim_cid
                and self._is_non_exhaust_mental_card(
                    int(claim_cid), claim_title, str(claim_act.description or ""), p_idol_id=resolved_pid
                )
            ):
                self._reward_reroll_attempts += 1
                self._clear_reward_scan_state()
                return DecisionResult(
                    choice_id=reroll_act.choice_id,
                    reason=(
                        f"LocalAgent(reward): Early pickup/change card #{claim_cid} "
                        f"({claim_title}) is non-exhaust M-card; rerolling via 再抽選"
                    ),
                    source="local_hybrid",
                )

            if is_removal:
                if is_delete_removal and self._shop_visit_count <= 1:
                    self._first_shop_delete_done = True
                if claim_name == "チェンジする":
                    self._commit_change_to_tracker(claim_cid, claim_title)
                self._came_from_change_pickup = False
                self._pending_change_gain_card_id = None
                self._pending_change_gain_base_id = None
            elif is_change_pickup or ("チェンジで獲得" in raw_txt) or (claim_name == "次へ"):
                self._came_from_change_pickup = True
                parsed_cid = int(claim_cid) if claim_cid else None
                self._pending_change_gain_card_id = parsed_cid
                if parsed_cid:
                    crow_pg = self.db.get_card_by_id(parsed_cid)
                    self._pending_change_gain_base_id = (
                        int(crow_pg.get("base_id") or parsed_cid) if crow_pg else parsed_cid
                    )
                else:
                    self._pending_change_gain_base_id = None
            self._clear_reward_scan_state()
            self._reward_reroll_attempts = 0
            return DecisionResult(
                choice_id=claim_act.choice_id,
                reason=f"LocalAgent(reward): Claiming/confirming {claim_name} ({claim_act.description})",
                source="local_hybrid",
            )

        if preview_acts:
            unvisited_prev = [
                p
                for p in preview_acts
                if (self._extract_reward_slot_idx(p) is None)
                or (self._extract_reward_slot_idx(p) not in self._reward_visited_grid_slots)
            ]
            if not unvisited_prev:
                if (
                    is_removal
                    and cancel_act is not None
                    and (not self._came_from_change_pickup)
                    and self._reward_cancel_attempts == 0
                ):
                    self._reward_cancel_attempts += 1
                    self._clear_reward_scan_state()
                    return DecisionResult(
                        choice_id=cancel_act.choice_id,
                        reason="LocalAgent(reward): All visible slots failed to select; cancelling once",
                        source="local_hybrid",
                    )
                slot_idx = self._reward_preview_count % len(preview_acts)
                self._reward_preview_count += 1
                chosen_prev = preview_acts[slot_idx]
            else:
                pool_acts = unvisited_prev
                if is_removal and any(("暗灰" in a.description or "基本" in a.description or "暗灰" in str((a.payload or {}).get("title") or "")) for a in pool_acts):
                    chosen_prev = max(
                        pool_acts,
                        key=lambda a: 500 if ("暗灰" in a.description or "基本" in a.description or "暗灰" in str((a.payload or {}).get("title") or "")) else 0,
                    )
                elif is_drink_flow:
                    chosen_prev = max(
                        pool_acts,
                        key=lambda p: self._score_drink(
                            drink_id=(p.payload or {}).get("drink_id"),
                            title=str((p.payload or {}).get("title") or (p.payload or {}).get("name") or ""),
                            desc=str(p.description or ""),
                            target_effect=target_eff,
                            plan=plan,
                            p_idol_id=resolved_pid,
                        ),
                    )
                else:
                    slot_idx = self._reward_preview_count % len(pool_acts)
                    self._reward_preview_count += 1
                    chosen_prev = pool_acts[slot_idx]
            chosen_slot = self._extract_reward_slot_idx(chosen_prev)
            if chosen_slot is not None:
                self._reward_visited_grid_slots.add(chosen_slot)
                self._last_clicked_grid_slot = chosen_slot
            return DecisionResult(
                choice_id=chosen_prev.choice_id,
                reason=f"LocalAgent(reward): Selecting slot {chosen_prev.description}",
                source="local_hybrid",
            )

        # Fallback: score all options
        best = max(
            legal_actions,
            key=lambda a: (
                -100_000
                if self._is_banned_drink(
                    (a.payload or {}).get("drink_id"),
                    str((a.payload or {}).get("title") or (a.payload or {}).get("name") or ""),
                    str(a.description or ""),
                )
                else (
                    -10_000
                    if any(bad in str((a.payload or {}).get("name") or a.description) for bad in ("ジュエル", "再抽選"))
                    else self._score_skill_card(
                        card_id=(a.payload or {}).get("card_id"),
                        title=str((a.payload or {}).get("title") or (a.payload or {}).get("name") or ""),
                        desc=str(a.description or ""),
                        target_effect=target_eff,
                        guide=guide,
                        plan=plan,
                        for_removal=is_removal,
                        ignore_upgrade=ignore_change_upgrade,
                    )
                )
            ),
        )
        return DecisionResult(
            choice_id=best.choice_id,
            reason=f"LocalAgent(reward): Fallback pick -> {best.description}",
            source="local_hybrid",
        )

    def _deck_has_card_family(self, card_id: Optional[int]) -> bool:
        """Return True if tracker.produce_deck already owns any copy (base or +) of `card_id`."""
        if not card_id or self.tracker is None:
            return False
        deck_ids = list(getattr(self.tracker, "produce_deck", []) or [])
        if not deck_ids:
            return False
        cid_i = int(card_id)
        row = self.db.get_card_by_id(cid_i)
        target_base = int(row.get("base_id") or cid_i) if row else cid_i
        target_upg = int(row["upgraded_id"]) if (row and row.get("upgraded_id")) else 0
        for dcid in deck_ids:
            di = int(dcid)
            if di == cid_i or di == target_base or (target_upg and di == target_upg):
                return True
            drow = self.db.get_card_by_id(di)
            if drow and int(drow.get("base_id") or di) == target_base:
                return True
        return False

    def _is_shop_buyable_priority_card(
        self, act: LegalAction, p_pts: int, p_idol_id: Optional[int] = None
    ) -> bool:
        """Return True iff `act` previews/exchanges a user priority OR idol-required P-item trigger card not yet in deck and affordable."""
        eff_pid = p_idol_id if p_idol_id is not None else (
            getattr(self.tracker, "p_idol_id", None) if self.tracker is not None else None
        )
        req_bases: frozenset[int] = frozenset()
        if eff_pid is not None:
            from demo.sim.p_item_dsl import get_required_trigger_card_base_ids

            req_bases = get_required_trigger_card_base_ids(eff_pid)
        if not self._priority_card_ids and not self._priority_card_base_ids and not req_bases:
            return False
        p = act.payload or {}
        cid = p.get("card_id")
        if cid is None:
            return False
        try:
            cid_i = int(cid)
        except (TypeError, ValueError):
            return False
        if cid_i <= 0:
            return False
        row = self.db.get_card_by_id(cid_i)
        base_id = int(row.get("base_id") or cid_i) if row else cid_i
        if not self._is_priority_card(cid_i, base_id=base_id) and base_id not in req_bases:
            return False
        if cid_i in self._shop_attempted_card_ids or base_id in self._shop_attempted_card_ids:
            return False
        if self._deck_has_card_family(cid_i):
            return False
        price = int(p.get("price") or 0)
        if price > p_pts:
            return False
        return True

    @staticmethod
    def _is_shop_skill_card_action(act: LegalAction) -> bool:
        """Strictly return True if selecting/clicking this shop action would inspect or buy a new skill card."""
        p = act.payload or {}
        slot_key = str(p.get("shop_slot_key") or "")
        nm = str(p.get("name") or "")
        title = str(p.get("title") or "")
        if slot_key.startswith("スキルカード:") or nm.startswith("スキルカード"):
            return True
        if nm in ("交換する", "チェンジする", "チェンジ") and (p.get("card_id") is not None or (p.get("drink_id") is None and "スキルカード" in title)):
            return True
        return False

    def _is_shop_banned_drink_action(self, act: LegalAction) -> bool:
        """Return True if a shop preview or exchange option targets any user-banned drink."""
        p = act.payload or {}
        nm = str(p.get("name") or "")
        if nm.startswith("破棄候補_"):
            return False
        slot_key = str(p.get("shop_slot_key") or "")
        is_drink_shop_opt = (
            p.get("drink_id") is not None
            or nm.startswith("Pドリンク")
            or slot_key.startswith("Pドリンク:")
            or "ドリンク" in str(p.get("title") or "")
        )
        if not is_drink_shop_opt:
            return False
        return self._is_banned_drink(
            p.get("drink_id"),
            str(p.get("title") or nm),
            str(act.description or ""),
        )

    def _decide_shop(
        self,
        legal_actions: List[LegalAction],
        obs: Optional[ScreenObservation],
        p_idol_id: Optional[int] = None,
    ) -> DecisionResult:
        """
        Shop policy:
        STRICTLY NEVER buy or add new skill cards (`_is_shop_skill_card_action`) or banned drinks (青汁).
        Allowed: upgrade (`強化`/`カスタマイズ`), delete weak/trouble card (`削除`),
        1-for-1 trade (`セレクトチェンジ`) when trouble card exists, affordable non-banned P-drinks
        when tray isn't full, else exit (`終了`/`次へ`).
        """
        self._has_entered_produce = True
        self._shop_customize_authorized = False
        if not self._in_shop_visit:
            self._in_shop_visit = True
            self._shop_visit_count += 1
        p_pts = int(getattr(obs, "p_points", 0) or 0) if obs is not None else 0
        wk = int(getattr(obs, "week", 0) or 0) if obs is not None else 0
        if wk > 0 and self._shop_last_week is not None and wk != self._shop_last_week:
            self._shop_noop_features.clear()
            self._shop_clicked_slots.clear()
            self._shop_drink_slot_retry_counts.clear()
            self._shop_refresh_noop_streak = 0
            self._shop_refresh_since_purchase = 0
            self._shop_last_clicked_feature = None
        if wk > 0:
            self._shop_last_week = wk
        maybe_discard = self._maybe_pick_banned_drink_discard(legal_actions, "shop", wk)
        if maybe_discard is not None:
            self._shop_card_popup_guard = False
            self._shop_expecting_drink_confirm = False
            return maybe_discard
        tot_wk = int(getattr(obs, "total_weeks", 0) or 0) if obs is not None else 0
        scen = str(getattr(obs, "scenario_id", "") or "") if obs is not None else ""
        blob_shop = (
            f"{getattr(obs, 'week_activity', '') or ''} {getattr(obs, 'raw_text', '') or ''}"
            if obs is not None
            else ""
        )
        has_interval_marker = bool(
            "インターバル" in blob_shop
            or (
                scen in ("hif_honsen", "hif")
                and (wk == 0 or wk >= 8)
                and any(
                    str((a.payload or {}).get("name") or "") in ("カスタマイズ", "リフレッシュ")
                    or str((a.payload or {}).get("shop_slot_key") or "") in ("カスタマイズ", "リフレッシュ")
                    for a in legal_actions
                )
            )
        )
        is_final_shop = bool(
            (scen in ("hif_honsen", "hif") and (wk >= 8 or (wk == 0 and self._shop_visit_count >= 2)))
            or (tot_wk >= 2 and wk >= tot_wk - 1)
            or has_interval_marker
        )
        is_first_shop = (not is_final_shop) and self._shop_visit_count <= 1
        if (
            self._shop_last_clicked_feature in ("強化", "削除", "カスタマイズ", "セレクトチェンジ")
            and self._shop_last_points is not None
            and p_pts == self._shop_last_points
        ):
            self._shop_noop_features.add(self._shop_last_clicked_feature)
        elif self._shop_last_clicked_feature == "リフレッシュ" and self._shop_last_points is not None:
            if p_pts < self._shop_last_points:
                # Refresh succeeded and actually spent P-points -> unlock refreshed shop actions
                self._shop_refresh_noop_streak = 0
                self._shop_clicked_slots.clear()
                self._shop_drink_slot_retry_counts.clear()
                self._shop_noop_features.clear()
                self._shop_attempted_drink_ids.clear()
                self._shop_attempted_card_ids.clear()
                self._shop_expecting_priority_card_confirm = None
                self._shop_expecting_priority_card_is_change = False
                self._customize_done_count = 0
                self._customize_cards_tried = 0
            elif p_pts == self._shop_last_points:
                self._shop_refresh_noop_streak += 1
                if self._shop_refresh_noop_streak >= 3:
                    self._shop_noop_features.add("リフレッシュ")
        self._shop_last_clicked_feature = None
        if self._shop_last_points is not None and p_pts != self._shop_last_points:
            self._shop_clicked_slots.clear()
            self._shop_drink_slot_retry_counts.clear()
        held_drinks = list(getattr(obs, "drinks", []) or [])
        cap_drinks = 4 if (obs and obs.scenario_id in ("hif_honsen", "hif")) else 3
        deck_ids = list(getattr(self.tracker, "produce_deck", []) or [])
        trouble_count = sum(1 for cid_d in deck_ids if self._is_trouble_card_id(cid_d))
        has_trouble = trouble_count > 0
        mem_exile_trouble_count = self._count_memory_trouble_exiles(deck_ids)
        trouble_covered_by_memory = bool(
            self.preferences.skip_first_shop_delete_when_memory_covers_trouble
            and mem_exile_trouble_count > 0
            and mem_exile_trouble_count >= trouble_count
        )
        resolved_pid, _, _ = self._resolve_idol_and_effect(obs, p_idol_id=p_idol_id)
        forb_bases = _FORBIDDEN_BASE_IDS_BY_P_IDOL.get(int(resolved_pid or 0), frozenset())
        has_forbidden_in_deck = False
        has_basic_n_or_avoided = False
        if deck_ids:
            for cid_d in deck_ids:
                cid_di = int(cid_d)
                drow = self.db.get_card_by_id(cid_di)
                dbase = int(drow.get("base_id") or cid_di) if drow else cid_di
                if forb_bases and (
                    cid_di in forb_bases
                    or dbase in forb_bases
                    or (resolved_pid == 163 and cid_di in (152, 153, 426, 427))
                ):
                    has_forbidden_in_deck = True
                if (
                    self._is_avoid_card(cid_di, base_id=dbase)
                    or (drow is not None and str(drow.get("rarity") or "").upper() == "N")
                ):
                    has_basic_n_or_avoided = True
        has_upgradable_card = True
        if deck_ids:
            has_upgradable_card = False
            for cid_d in deck_ids:
                crow = self.db.get_card_by_id(int(cid_d))
                if crow and not crow.get("upgraded") and str(crow.get("type") or "") != "trouble" and crow.get("upgraded_id"):
                    has_upgradable_card = True
                    break

        # Filter out non-priority skill cards unconditionally; allow user `priority_card_ids` if not yet owned & affordable!
        def _slot_id(act: LegalAction) -> str:
            p = act.payload or {}
            return str(p.get("shop_slot_key") or p.get("name") or "")

        allowed = [
            a for a in legal_actions
            if (not self._is_shop_skill_card_action(a) or self._is_shop_buyable_priority_card(a, p_pts, p_idol_id=resolved_pid))
            and not self._is_shop_banned_drink_action(a)
            and not str((a.payload or {}).get("name") or "").startswith("破棄候補_")
            and (
                _slot_id(a) not in self._shop_clicked_slots
                or str((a.payload or {}).get("name") or "") in ("終了", "次へ", "交換する", "チェンジする", "チェンジ", "リフレッシュ")
            )
            and _slot_id(a) not in self._shop_noop_features
        ]
        if not allowed:
            exit_fallback = [
                a for a in legal_actions
                if str((a.payload or {}).get("name") or "") in ("終了", "次へ", "スキップ", "閉じる")
            ]
            allowed = [
                a for a in legal_actions
                if (not self._is_shop_skill_card_action(a) or self._is_shop_buyable_priority_card(a, p_pts, p_idol_id=resolved_pid))
                and not self._is_shop_banned_drink_action(a)
                and not str((a.payload or {}).get("name") or "").startswith("破棄候補_")
            ] or exit_fallback or [
                a for a in legal_actions
                if not self._is_shop_banned_drink_action(a)
            ] or legal_actions

        exit_act = next(
            (
                a for a in allowed
                if str((a.payload or {}).get("name") or "") in ("終了", "次へ", "スキップ", "閉じる")
                or any(k in str((a.payload or {}).get("title") or a.description) for k in ("离开商店", "終了", "次へ"))
            ),
            None,
        )

        # Top priority: if an active `交換する` or `チェンジする` matches an unowned user `priority_card_ids` or idol-required trigger card, buy/exchange it BEFORE drinks!
        priority_card_exchange = next(
            (
                a for a in allowed
                if str((a.payload or {}).get("name") or "") in ("交換する", "チェンジする", "チェンジ")
                and (a.payload or {}).get("card_id") is not None
                and self._is_shop_buyable_priority_card(a, p_pts, p_idol_id=resolved_pid)
            ),
            None,
        )
        if priority_card_exchange is not None:
            pcid = int((priority_card_exchange.payload or {}).get("card_id") or 0)
            prow = self.db.get_card_by_id(pcid)
            pbase = int(prow.get("base_id") or pcid) if prow else pcid
            ppay = priority_card_exchange.payload or {}
            is_chg_prio = bool(
                ppay.get("is_shop_change_card")
                or ppay.get("shop_action_type") == "change"
                or str(ppay.get("name") or "") in ("チェンジする", "チェンジ")
            )
            self._shop_card_popup_guard = False
            self._shop_expecting_drink_confirm = False
            self._shop_expecting_priority_card_confirm = pcid
            self._shop_expecting_priority_card_is_change = is_chg_prio
            if is_chg_prio:
                self._came_from_change_pickup = True
                self._pending_change_gain_card_id = pcid
                self._pending_change_gain_base_id = pbase
            self._shop_attempted_card_ids.add(pcid)
            self._shop_attempted_card_ids.add(pbase)
            self._shop_refresh_since_purchase = 0
            verb_cn = "Exchanging (チェンジ)" if is_chg_prio else "Purchasing"
            return DecisionResult(
                choice_id=priority_card_exchange.choice_id,
                reason=f"LocalAgent(shop): {verb_cn} priority skill card #{pcid} -> {priority_card_exchange.description}",
                source="local_hybrid",
            )
        self._shop_expecting_priority_card_confirm = None
        self._shop_expecting_priority_card_is_change = False

        has_buyable_priority_card_slot = any(
            self._is_shop_buyable_priority_card(a, p_pts, p_idol_id=resolved_pid) for a in allowed
        )
        # Next: if an active non-banned drink exchange ("交換する" with drink_id or Pドリンク slot) is ready and affordable, buy it,
        # unless an unowned affordable ★ priority skill card is waiting in the shop!
        drink_exchange = (
            None
            if has_buyable_priority_card_slot
            else next(
                (
                    a for a in allowed
                    if str((a.payload or {}).get("name") or "") == "交換する"
                    and (
                        (a.payload or {}).get("drink_id") is not None
                        or str((a.payload or {}).get("shop_slot_key") or "").startswith("Pドリンク:")
                    )
                    and not self._is_shop_banned_drink_action(a)
                    and (
                        int((a.payload or {}).get("drink_id") or 0) <= 0
                        or int((a.payload or {}).get("drink_id") or 0) not in self._shop_attempted_drink_ids
                    )
                    and len(held_drinks) < cap_drinks
                    and int((a.payload or {}).get("price") or 0) <= p_pts
                ),
                None,
            )
        )
        if drink_exchange is not None:
            self._shop_card_popup_guard = False
            self._shop_expecting_drink_confirm = True
            ex_did = int((drink_exchange.payload or {}).get("drink_id") or 0)
            self._shop_pending_drink_id = ex_did if ex_did > 0 else None
            if ex_did > 0:
                self._shop_attempted_drink_ids.add(ex_did)
            self._shop_refresh_since_purchase = 0
            return DecisionResult(
                choice_id=drink_exchange.choice_id,
                reason=f"LocalAgent(shop): Purchasing P-drink -> {drink_exchange.description}",
                source="local_hybrid",
            )
        self._shop_expecting_drink_confirm = False
        self._shop_pending_drink_id = None

        def _is_affordable_unbanned_drink_slot(act: LegalAction) -> bool:
            p = act.payload or {}
            nm_d = str(p.get("name") or "")
            skey_d = str(p.get("shop_slot_key") or "")
            if not (nm_d.startswith("Pドリンク") or skey_d.startswith("Pドリンク:")):
                return False
            if self._is_shop_banned_drink_action(act):
                return False
            if int(p.get("price") or 0) > p_pts:
                return False
            did_d = int(p.get("drink_id") or 0)
            if did_d > 0 and did_d in self._shop_attempted_drink_ids:
                return False
            return True

        has_affordable_drink_opt = any(_is_affordable_unbanned_drink_slot(a) for a in allowed)
        has_any_unbanned_drink_in_legal = any(_is_affordable_unbanned_drink_slot(a) for a in legal_actions)
        refresh_since_purchase = int(getattr(self, "_shop_refresh_since_purchase", 0) or 0)

        def _final_shop_max_fruitless(r_price: int) -> int:
            if (
                len(held_drinks) < cap_drinks
                and self.preferences.fill_drinks_before_customize_final_shop
                and not has_any_unbanned_drink_in_legal
            ):
                # H.I.F W8 インターバル refresh prices escalate 10 -> 10 -> 20 -> 30 -> 40 -> 50 -> ...
                # Keep rolling while we can still afford refresh + a drink (price + 60P floor)
                # so we fill all 4 drinks before touching カスタマイズ!
                if r_price <= 60 and p_pts >= r_price + 60:
                    return 5
                if r_price <= 100 and p_pts >= r_price + 60:
                    return 4
            if not has_any_unbanned_drink_in_legal and p_pts >= max(180, r_price + 100) and r_price <= 60:
                return 3
            return 2

        def _can_refresh_drink_act(act: LegalAction) -> bool:
            p = act.payload or {}
            nm_r = str(p.get("name") or "")
            skey_r = str(p.get("shop_slot_key") or "")
            if not (nm_r == "リフレッシュ" or skey_r == "リフレッシュ"):
                return False
            if "リフレッシュ" in self._shop_noop_features:
                return False
            if not self.preferences.spend_all_final_shop:
                return False
            if self._shop_refresh_count >= 12:
                return False
            r_price = int(p.get("price") or 0)
            if refresh_since_purchase >= _final_shop_max_fruitless(r_price):
                return False
            return r_price <= 100 and p_pts >= r_price + 60

        can_refresh_for_drinks = any(_can_refresh_drink_act(a) for a in allowed)
        has_refresh_in_legal = any(
            str((a.payload or {}).get("name") or "") == "リフレッシュ"
            or str((a.payload or {}).get("shop_slot_key") or "") == "リフレッシュ"
            for a in legal_actions
        )
        if (
            is_final_shop
            and self.preferences.fill_drinks_before_customize_final_shop
            and len(held_drinks) < cap_drinks
            and not has_affordable_drink_opt
            and not can_refresh_for_drinks
            and not has_refresh_in_legal
            and refresh_since_purchase == 0
        ):
            # Only on transient frames with no リフレッシュ button: if a clicked Pドリンク preview lagged
            # before showing 交換する, allow 1 retry instead of falling through into カスタマイズ.
            re_admitted_drinks = [
                a for a in legal_actions
                if _is_affordable_unbanned_drink_slot(a)
                and _slot_id(a) not in self._shop_noop_features
                and self._shop_drink_slot_retry_counts.get(_slot_id(a), 0) < 2
            ]
            if re_admitted_drinks:
                existing_ids = {a.choice_id for a in allowed}
                for rd in re_admitted_drinks:
                    if rd.choice_id not in existing_ids:
                        allowed.append(rd)
                        existing_ids.add(rd.choice_id)
                has_affordable_drink_opt = True
        # Iron rule in W8 インターバル: aside from priority cards, strictly fill all drink slots
        # BEFORE allowing any card customization (加点/カスタマイズ) or upgrade (強化)!
        need_fill_drinks_first = bool(
            is_final_shop
            and self.preferences.fill_drinks_before_customize_final_shop
            and len(held_drinks) < cap_drinks
            and (has_affordable_drink_opt or can_refresh_for_drinks)
        )

        def _score_shop_allowed(act: LegalAction) -> int:
            p = act.payload or {}
            nm = str(p.get("name") or "")
            slot_key = str(p.get("shop_slot_key") or "")
            price = int(p.get("price") or 0)
            if nm in self._shop_noop_features or slot_key in self._shop_noop_features:
                return -5_000
            if price > p_pts and nm not in ("終了", "次へ"):
                return -5_000
            if self._is_shop_buyable_priority_card(act, p_pts, p_idol_id=resolved_pid):
                # User-configured ★ 高优先必选卡 or idol-required P-item trigger card (not yet in deck): top priority in shop, ABOVE drinks!
                return 2_600
            if nm == "削除" or slot_key == "削除":
                if has_forbidden_in_deck:
                    return 2_400
                if is_first_shop and trouble_covered_by_memory:
                    return -5_000
                if is_first_shop and not self._first_shop_delete_done:
                    # First shop (W6 相談): always inspect 削除 once to clear any W1-W5 Trouble (T / #23 眠気)
                    # card even if it was injected by an event/授業 without updating tracker.produce_deck.
                    # Inspecting 削除 costs 0P (cancels cleanly if no T/weak card is present).
                    return 2_400
                if self._first_shop_delete_done:
                    return -5_000
                if has_trouble and not trouble_covered_by_memory:
                    return 2_400
                return 1_200 if ((not deck_ids) or has_basic_n_or_avoided) else -5_000
            if nm == "強化" or slot_key == "強化":
                if is_first_shop and self.preferences.forbid_first_shop_upgrade:
                    return -5_000
                if not has_upgradable_card:
                    return -5_000
                if need_fill_drinks_first:
                    return -5_000
                # Post-Battle-1 final shop (W8 インターバル): low priority for 強化; prefer Pドリンク (full 4) -> カスタマイズ first!
                return 950 if is_final_shop else 2_100
            if (nm.startswith("Pドリンク") or slot_key.startswith("Pドリンク:")) and len(held_drinks) < cap_drinks:
                base_d_score = 2_400 if is_final_shop else 1_950
                did_s = int(p.get("drink_id") or 0)
                if did_s > 0:
                    if did_s in self._preferred_drink_ids:
                        base_d_score += 80
                    ov_d = int((self.preferences.drink_score_overrides or {}).get(did_s, 0) or 0)
                    if ov_d:
                        base_d_score += max(-60, min(60, ov_d // 100))
                return base_d_score
            if nm == "カスタマイズ" or slot_key == "カスタマイズ":
                # Iron rule in W8 インターバル: MUST fill all 4 drink slots before any card customization (加点)!
                if need_fill_drinks_first:
                    return -5_000
                if is_final_shop and self._customize_done_count < 3 and p_pts >= max(70, price):
                    return 2_250
                if self._customize_done_count < 2 and p_pts >= 70:
                    return 1_800
            if (nm == "セレクトチェンジ" or slot_key == "セレクトチェンジ"):
                if has_forbidden_in_deck:
                    return 1_900
                if has_trouble and not trouble_covered_by_memory:
                    return 1_100
            if nm == "リフレッシュ" or slot_key == "リフレッシュ":
                noop_probe = self._shop_refresh_noop_streak > 0
                if is_final_shop:
                    max_fruitless_r = _final_shop_max_fruitless(price)
                    if (
                        self.preferences.spend_all_final_shop
                        and self._shop_refresh_count < 12
                        and (refresh_since_purchase < max_fruitless_r or noop_probe)
                        and price <= 200
                        and ((len(held_drinks) < cap_drinks and p_pts >= price + 60) or p_pts >= price + 70)
                    ):
                        # When <4 drinks and no affordable drink is on shelf, refresh aggressively to fill 4 drinks!
                        return 2_100 if need_fill_drinks_first else 1_350
                elif (
                    self._shop_refresh_count < 2
                    and (refresh_since_purchase < 2 or noop_probe)
                    and price <= 30
                    and p_pts >= price + 100
                    and len(held_drinks) < cap_drinks
                ):
                    return 1_050
            if act is exit_act or nm in ("終了", "次へ"):
                return 800
            return -100

        best = max(allowed, key=_score_shop_allowed)
        if _score_shop_allowed(best) < 0 and exit_act is not None:
            best = exit_act
        self._shop_last_points = p_pts
        best_key = _slot_id(best)
        best_name = str((best.payload or {}).get("name") or "")
        if best_key == "リフレッシュ":
            self._shop_refresh_count += 1
            self._shop_refresh_since_purchase = int(getattr(self, "_shop_refresh_since_purchase", 0) or 0) + 1
            self._shop_last_clicked_feature = "リフレッシュ"
        elif best is not exit_act and best_key and best_name not in ("終了", "次へ", "交換する", "チェンジする", "チェンジ"):
            self._shop_clicked_slots.add(best_key)
            if best_name.startswith("Pドリンク") or best_key.startswith("Pドリンク:"):
                self._shop_drink_slot_retry_counts[best_key] = (
                    self._shop_drink_slot_retry_counts.get(best_key, 0) + 1
                )
            if best_key in ("強化", "削除", "カスタマイズ", "セレクトチェンジ"):
                self._shop_last_clicked_feature = best_key
            if best_key == "カスタマイズ" or best_name == "カスタマイズ":
                self._shop_customize_authorized = True

        is_exiting_shop = bool(
            best is exit_act
            or best_name in ("終了", "次へ")
            or any(k in str((best.payload or {}).get("title") or best.description) for k in ("离开商店", "終了", "次へ"))
        )
        if (
            is_exiting_shop
            and obs is not None
            and self.tracker is not None
            and getattr(self.battle_planner.cfg, "async_pretrain_after_shop", False)
        ):
            target = self._infer_post_shop_battle_target(obs, is_final_shop=is_final_shop)
            if target is not None:
                t_week, t_turns, t_stage = target
                try:
                    self.battle_planner.start_async_pretrain(
                        obs,
                        self.tracker,
                        target_week=t_week,
                        target_turns=t_turns,
                        stage_name=t_stage,
                        extra_drink_ids=list(self._shop_bought_drink_ids),
                    )
                except Exception as pre_err:
                    logger.warning("Failed starting post-shop async PPO pretrain: %s", pre_err)

        return DecisionResult(
            choice_id=best.choice_id,
            reason=(
                f"LocalAgent(shop no-new-card): Chosen {best.description} "
                f"[P={p_pts}, drinks={len(held_drinks)}/{cap_drinks}, ref={self._shop_refresh_count}/{refresh_since_purchase}]"
            ),
            source="local_hybrid",
        )

    @staticmethod
    def _infer_post_shop_battle_target(
        obs: ScreenObservation,
        *,
        is_final_shop: bool = False,
    ) -> Optional[Tuple[int, int, str]]:
        """Map a pre-battle shop observation (e.g. H.I.F W6 相談 / W8 インターバル) to (target_week, total_turns, label)."""
        scen = str(obs.scenario_id or "").strip().lower()
        wk = int(obs.week or 0)
        blob = f"{obs.week_activity or ''} {obs.raw_text or ''}"
        if scen in ("hif_honsen", "hif"):
            if is_final_shop or wk >= 8 or "インターバル" in blob:
                return (9, 12, "H.I.F 本戦 Round 2 (Async Pretrain)")
            if wk in (0, 5, 6) or "相談" in blob:
                return (7, 9, "H.I.F 本戦 Round 1 (Async Pretrain)")
            return None
        from demo.core.scenarios import SCENARIO_REGISTRY

        spec = SCENARIO_REGISTRY.get(scen)
        if spec is not None and wk > 0:
            nxt = spec.weeks.get(wk + 1)
            if nxt is not None and nxt.scene_type == "battle_turn":
                return (wk + 1, max(1, int(nxt.battle_turns or 8)), f"{nxt.title} (Async Pretrain)")
        return None

    def _decide_popup(
        self,
        legal_actions: List[LegalAction],
        obs: Optional[ScreenObservation],
    ) -> DecisionResult:
        raw_l = (obs.raw_text or "") if obs is not None else ""
        # Never confirm buying a skill card or spending Jewels / retiring!
        forbid_tokens = ("ジュエル", "リタイア", "プロデュース終了", "ジュエル消耗停止")
        safe_acts = [
            a for a in legal_actions
            if not any(fk in str((a.payload or {}).get("name") or a.description) for fk in forbid_tokens)
        ] or legal_actions

        has_ap_drink_tab = any(
            str((a.payload or {}).get("name") or "") == "APドリンクタブ"
            or "APドリンクタブ" in str(a.description or "")
            for a in safe_acts
        )
        is_jewel_consume_modal = (
            ("回復しました" not in raw_l)
            and (
                any(k in raw_l for k in ("ジュエルを消費", "ジュエルで回復"))
                or (
                    any(k in raw_l for k in ("AP回復", "APが不足", "APを回復", "APドリンク"))
                    and (
                        any(k in raw_l for k in ("有償", "無償"))
                        or ("ジュエル" in raw_l and "APドリンク" not in raw_l and "ドリンク" not in raw_l)
                    )
                )
            )
        )
        if is_jewel_consume_modal and not has_ap_drink_tab:
            cancel_jewel = next(
                (
                    a for a in legal_actions
                    if any(
                        k in f"{(a.payload or {}).get('name') or ''} {a.description or ''}"
                        for k in ("キャンセル", "いいえ", "閉じる", "とじる")
                    )
                    and not any(
                        bad in f"{(a.payload or {}).get('name') or ''} {a.description or ''}"
                        for bad in ("回復する", "回復", "決定", "はい", "OK", "確認")
                    )
                ),
                None,
            )
            if cancel_jewel is not None:
                return DecisionResult(
                    choice_id=cancel_jewel.choice_id,
                    reason=f"LocalAgent(popup): Refusing Jewel consumption via {cancel_jewel.description}",
                    source="local_hybrid",
                )
            stop_jewel = next(
                (
                    a for a in legal_actions
                    if "ジュエル消耗停止" in f"{(a.payload or {}).get('name') or ''} {a.description or ''}"
                ),
                None,
            )
            if stop_jewel is not None:
                return DecisionResult(
                    choice_id=stop_jewel.choice_id,
                    reason="LocalAgent(popup): Stopping safely to avoid Jewel consumption",
                    source="local_hybrid",
                )
            non_confirm_jewel = next(
                (
                    a for a in legal_actions
                    if not any(
                        bad in f"{(a.payload or {}).get('name') or ''} {a.description or ''}"
                        for bad in ("回復する", "回復", "決定", "はい", "OK", "確認", "交換", "使う", "使用する")
                    )
                ),
                None,
            )
            if non_confirm_jewel is not None:
                return DecisionResult(
                    choice_id=non_confirm_jewel.choice_id,
                    reason=f"LocalAgent(popup): Refusing Jewel confirmation via {non_confirm_jewel.description}",
                    source="local_hybrid",
                )

        is_retire_or_quit = any(
            k in raw_l for k in ("リタイア", "中断", "あきらめる", "プロデュース終了", "プロデュースを", "データ削除")
        )
        has_banned_name_in_raw = any(bnm and bnm in raw_l for bnm in self._banned_drink_names)
        is_discard_confirm = any(
            k in raw_l for k in ("捨てますか", "廃棄確認", "破棄確認", "破棄しますか", "破棄して", "破棄されます", "残しますか")
        )
        if (not is_retire_or_quit) and is_discard_confirm:
            confirm_del = next(
                (a for a in safe_acts if str((a.payload or {}).get("name") or "") in ("決定", "はい", "OK", "確認")),
                None,
            )
            cancel_del = next(
                (
                    a for a in safe_acts
                    if str((a.payload or {}).get("name") or "") in ("いいえ", "キャンセル", "閉じる", "とじる")
                ),
                None,
            )
            if self._expecting_drink_discard or has_banned_name_in_raw:
                if confirm_del is not None:
                    self._expecting_drink_discard = False
                    return DecisionResult(
                        choice_id=confirm_del.choice_id,
                        reason=f"LocalAgent(popup): Confirming P-drink discard via {confirm_del.description}",
                        source="local_hybrid",
                    )
            elif cancel_del is not None:
                return DecisionResult(
                    choice_id=cancel_del.choice_id,
                    reason=f"LocalAgent(popup): Cancelling unintended drink discard via {cancel_del.description}",
                    source="local_hybrid",
                )

        if (not is_retire_or_quit) and (not is_discard_confirm) and (
            self._expecting_drink_discard or has_banned_name_in_raw
        ):
            discard_btn = next(
                (a for a in safe_acts if str((a.payload or {}).get("name") or "") in ("捨てる", "破棄する", "破棄")),
                None,
            )
            if discard_btn is not None:
                return DecisionResult(
                    choice_id=discard_btn.choice_id,
                    reason=f"LocalAgent(popup): Discarding P-drink via {discard_btn.description}",
                    source="local_hybrid",
                )
            has_use_or_buy = any(
                str((a.payload or {}).get("name") or "") in ("使う", "使用する", "交換", "交換する")
                for a in safe_acts
            )
            if has_use_or_buy:
                close_or_cancel = next(
                    (
                        a for a in safe_acts
                        if any(
                            k in str((a.payload or {}).get("name") or a.description)
                            for k in ("キャンセル", "いいえ", "閉じる", "とじる")
                        )
                    ),
                    None,
                )
                if close_or_cancel is not None:
                    self._expecting_drink_discard = False
                    return DecisionResult(
                        choice_id=close_or_cancel.choice_id,
                        reason=f"LocalAgent(popup): Refusing banned drink action via {close_or_cancel.description}",
                        source="local_hybrid",
                    )

        expecting_any_shop_confirm = bool(
            self._shop_expecting_drink_confirm or self._shop_expecting_priority_card_confirm
        )
        if ("交換しますか" in raw_l or "交換確認" in raw_l) and ("ドリンク" not in raw_l) and (not expecting_any_shop_confirm):
            cancel = next(
                (a for a in safe_acts if any(k in str((a.payload or {}).get("name") or a.description) for k in ("キャンセル", "いいえ", "閉じる"))),
                None,
            )
            if cancel is not None:
                return DecisionResult(
                    choice_id=cancel.choice_id,
                    reason="LocalAgent(popup): Cancelling unexpected card exchange confirmation",
                    source="local_hybrid",
                )
        cancel_rest = next(
            (
                a for a in safe_acts
                if any(k in str((a.payload or {}).get("name") or a.description) for k in ("キャンセル", "いいえ", "閉じる", "とじる"))
            ),
            None,
        )
        is_rest_confirm_modal = bool(
            ("休み確認" in raw_l)
            or ("休みますか" in raw_l)
            or (
                cancel_rest is not None
                and any(
                    "休む" in f"{(a.payload or {}).get('name') or ''} {a.description or ''}"
                    for a in safe_acts
                )
            )
        )
        if is_rest_confirm_modal and cancel_rest is not None:
            if (
                obs is not None
                and obs.scenario_id in ("hif_honsen", "hif")
                and int(obs.week or 0) == 6
                and self._w6_rest_cancel_count < 2
            ):
                self._w6_rest_cancel_count += 1
                return DecisionResult(
                    choice_id=cancel_rest.choice_id,
                    reason="LocalAgent(popup): Cancelling W6 rest modal to inspect 相談",
                    source="local_hybrid",
                )
            cur_wk = int(getattr(obs, "week", 0) or 0) if obs is not None else 0
            if self._rest_hp_recheck_week != cur_wk:
                self._rest_hp_recheck_confirmed = False
                self._rest_hp_recheck_cancels = 0
                self._rest_hp_recheck_week = cur_wk
            if self._rest_hp_recheck_confirmed:
                self._rest_hp_recheck_confirmed = False
                self._pending_rest_hp_recheck = False
            elif self._rest_hp_recheck_cancels < 2:
                self._pending_rest_hp_recheck = True
                self._rest_hp_recheck_week = cur_wk
                self._rest_hp_recheck_cancels += 1
                return DecisionResult(
                    choice_id=cancel_rest.choice_id,
                    reason="LocalAgent(popup): Exiting rest modal once to re-verify true HP on schedule",
                    source="local_hybrid",
                )
        elif not is_rest_confirm_modal:
            self._pending_rest_hp_recheck = False
            self._rest_hp_recheck_confirmed = False
        if self._shop_expecting_priority_card_confirm and (
            "交換しますか" in raw_l
            or "交換確認" in raw_l
            or "チェンジしますか" in raw_l
            or "チェンジ確認" in raw_l
            or any(
                k in str((a.payload or {}).get("name") or a.description)
                for a in safe_acts
                for k in ("交換", "チェンジ")
            )
        ):
            bought_cid = int(self._shop_expecting_priority_card_confirm)
            is_chg_prio = bool(self._shop_expecting_priority_card_is_change)
            self._shop_expecting_priority_card_confirm = None
            self._shop_expecting_priority_card_is_change = False
            if is_chg_prio:
                crow_b = self.db.get_card_by_id(bought_cid)
                self._came_from_change_pickup = True
                self._pending_change_gain_card_id = bought_cid
                self._pending_change_gain_base_id = (
                    int(crow_b.get("base_id") or bought_cid) if crow_b else bought_cid
                )
            elif self.tracker is not None and not self._deck_has_card_family(bought_cid):
                self.tracker.produce_deck.append(bought_cid)
        if self._shop_expecting_drink_confirm and ("交換しますか" in raw_l or "交換確認" in raw_l or any("交換" in str((a.payload or {}).get("name") or a.description) for a in safe_acts)):
            self._shop_expecting_drink_confirm = False
            if self._shop_pending_drink_id and self._shop_pending_drink_id not in self._shop_bought_drink_ids:
                self._shop_bought_drink_ids.append(int(self._shop_pending_drink_id))
            self._shop_pending_drink_id = None

        # In H.I.F retry modal, pick 再挑戦 only when explicitly offered safely
        pre_produce_tokens: Tuple[str, ...] = ("ホームへ戻る",) if not self._has_entered_produce else ()
        confirm_order = (
            *pre_produce_tokens,
            "APドリンクタブ",
            "APドリンク+",
            "回復する",
            "回復",
            "再開する",
            "再開",
            "続きから",
            "決定",
            "交換する",
            "交換",
            "強化する",
            "削除する",
            "カスタマイズする",
            "強化",
            "削除",
            "チェンジする",
            "チェンジ",
            "はい",
            "確認",
            "OK",
            "使う",
            "使用する",
            "次へ",
            "閉じる",
            "とじる",
            "再挑戦",
        )

        def _score_popup(act: LegalAction) -> int:
            nm = str((act.payload or {}).get("name") or "")
            desc = str(act.description or "")
            combined = f"{nm} {desc}"
            if any(bad in combined for bad in forbid_tokens):
                return -10_000
            if nm in ("捨てる", "破棄する", "破棄") or "捨てる" in combined or "破棄" in combined:
                return -5_000
            if self._has_entered_produce and (nm == "ホームへ戻る" or "ホームへ戻る" in combined):
                return -1_000
            if nm in ("キャンセル", "いいえ"):
                return 200
            for idx, tok in enumerate(confirm_order):
                if tok in nm or tok in desc:
                    return 2_000 - idx * 25
            if "キャンセル" in combined or "いいえ" in combined:
                return 200
            return 500

        best = max(safe_acts, key=_score_popup)
        return DecisionResult(
            choice_id=best.choice_id,
            reason=f"LocalAgent(popup): Selected {best.description}",
            source="local_hybrid",
        )

    def decide(
        self,
        prompt: str,
        legal_actions: List[LegalAction],
        obs: Optional[ScreenObservation] = None,
        use_session: bool = False,
        scenario_id: Optional[str] = None,
        p_idol_id: Optional[int] = None,
        **_: Any,
    ) -> DecisionResult:
        """Select a legal action locally across every Gakumas scene with zero LLM calls."""
        if not legal_actions:
            return DecisionResult(
                choice_id=0,
                reason="LocalAgent: No legal actions provided; waiting.",
                source="local_hybrid",
            )

        scene = obs.scene_type if obs is not None else "unknown"
        if scene != "produce_event":
            self._last_event_previewed_slot = None
            self._event_recent_preview_slots.clear()
        if scene in ("shop", "battle_turn", "home", "produce_setup"):
            self._last_schedule_activity = ""
        if scene != "produce_schedule":
            self._last_schedule_sp_attr = None
        if scene != "card_reward":
            self._drink_keep_toggle_attempts.clear()
        if scene not in ("popup", "loading", "skip"):
            self._expecting_drink_discard = False
            if obs is not None and not any(
                self._is_banned_drink(
                    getattr(d, "drink_id", None),
                    getattr(d, "name", ""),
                    getattr(d, "dsl_summary", ""),
                )
                for d in (obs.drinks or ())
            ):
                self._banned_drink_discard_attempts = 0
                self._banned_drink_discard_ctx = None
        if scene != "battle_turn":
            # Reset battle-specific caches once out of battle scenes (NEVER on transient popups OR mid-battle #22 移動 modal!)
            raw_obs_txt = (obs.raw_text or "") if obs is not None else ""
            is_mid_battle_move_modal = (
                scene == "card_reward"
                and (
                    any(
                        str((a.payload or {}).get("name") or "") in ("移動する", "使用する", "選択する")
                        or "手札に移動" in str(a.description or "")
                        or "加入手牌" in str(a.description or "")
                        or "保留" in str(a.description or "")
                        or str((a.payload or {}).get("move_target") or "") in _BATTLE_SELECT_TARGETS
                        for a in legal_actions
                    )
                    or (
                        (
                            "移動" in raw_obs_txt
                            or "手札" in raw_obs_txt
                            or "保留" in raw_obs_txt
                            or "再タップで選択" in raw_obs_txt
                            or "使用するスキルカード" in raw_obs_txt
                        )
                        and not any(k in raw_obs_txt for k in ("受け取る", "チェンジ", "削除", "強化", "カスタマイズ"))
                    )
                )
            )
            _act_blob = " ".join(
                f"{(a.payload or {}).get('name') or ''} {a.description or ''}" for a in legal_actions
            )
            has_post_battle_reward_cue = any(
                k in raw_obs_txt or k in _act_blob
                for k in (
                    "受け取る",
                    "受け取らない",
                    "再抽選",
                    "獲得",
                    "報酬",
                    "CLEAR",
                    "PERFECT",
                    "削除",
                    "強化",
                    "カスタマイズ",
                    "セレクトチェンジ",
                    "特別指導",
                )
            )
            in_active_battle = bool(self.tracker is not None and getattr(self.tracker, "in_battle", False))
            should_reset_on_reward = (
                scene == "card_reward"
                and not is_mid_battle_move_modal
                and (not in_active_battle or has_post_battle_reward_cue)
            )
            if scene in ("home", "produce_setup"):
                self.battle_planner.cancel_pretrain(f"scene={scene}")
            if scene in ("produce_schedule", "shop", "home", "produce_setup") or should_reset_on_reward:
                self.battle_planner.reset_battle()
        if scene in ("produce_schedule", "battle_turn", "home", "produce_setup"):
            self._in_shop_visit = False
            self._shop_clicked_slots.clear()
            self._shop_drink_slot_retry_counts.clear()
            self._shop_noop_features.clear()
            self._shop_last_clicked_feature = None
            self._shop_last_points = None
            self._shop_refresh_count = 0
            self._shop_refresh_noop_streak = 0
            self._shop_expecting_drink_confirm = False
            self._shop_pending_drink_id = None
            self._shop_bought_drink_ids.clear()
            self._shop_expecting_priority_card_confirm = None
            self._shop_expecting_priority_card_is_change = False
            self._shop_attempted_drink_ids.clear()
            self._shop_attempted_card_ids.clear()
            self._reward_seen_slots.clear()
            self._reward_slot_attempts.clear()
            self._reward_visited_grid_slots.clear()
            self._reward_cancel_attempts = 0
            self._reward_grid_scores.clear()
            self._came_from_change_pickup = False
            self._pending_change_gain_card_id = None
            self._pending_change_gain_base_id = None
            self._customize_clicked_tiles.clear()
            self._customize_cards_tried = 0
            self._customize_done_count = 0
            self._customize_target_card_id = None
            self._customize_target_card_name = ""
        elif scene in ("produce_event", "shop"):
            self._reward_seen_slots.clear()
            self._reward_slot_attempts.clear()
            self._reward_visited_grid_slots.clear()
            self._reward_cancel_attempts = 0
            self._reward_grid_scores.clear()
            if scene == "produce_event" or not self._shop_expecting_priority_card_confirm:
                self._came_from_change_pickup = False
                self._pending_change_gain_card_id = None
                self._pending_change_gain_base_id = None
            if scene == "produce_event":
                self._shop_clicked_slots.clear()
                self._shop_last_clicked_feature = None
                self._shop_last_points = None
                self._shop_attempted_drink_ids.clear()
                self._shop_attempted_card_ids.clear()
                self._shop_expecting_priority_card_confirm = None
                self._shop_expecting_priority_card_is_change = False
                self._shop_refresh_count = 0
                self._shop_refresh_noop_streak = 0
                self._customize_clicked_tiles.clear()
                self._customize_cards_tried = 0
                self._customize_done_count = 0
                self._customize_target_card_id = None
                self._customize_target_card_name = ""
        elif scene in ("card_reward", "popup"):
            self._shop_last_clicked_feature = None

        if scene == "battle_turn" and obs is not None:
            self._has_entered_produce = True
            cid, reason, _stats = self.battle_planner.decide_battle_action(obs, legal_actions, tracker=self.tracker)
            return DecisionResult(choice_id=cid, reason=reason, source="local_hybrid")

        if scene == "home":
            return self._decide_home(legal_actions)
        if scene == "produce_setup":
            return self._decide_produce_setup(legal_actions)
        if scene == "produce_schedule":
            return self._decide_produce_schedule(legal_actions, obs, p_idol_id=p_idol_id)
        if scene == "produce_event":
            return self._decide_produce_event(legal_actions, obs, p_idol_id=p_idol_id)
        if scene == "card_reward":
            return self._decide_card_reward(legal_actions, obs, p_idol_id=p_idol_id)
        if scene == "shop":
            return self._decide_shop(legal_actions, obs, p_idol_id=p_idol_id)
        if scene == "popup":
            return self._decide_popup(legal_actions, obs)
        if scene == "loading":
            return DecisionResult(
                choice_id=legal_actions[0].choice_id,
                reason="LocalAgent(loading): Waiting for transition",
                source="rule_skip",
            )

        # "skip" or unknown generic continuation
        raw_skip = (obs.raw_text or "") if obs is not None else ""
        is_pre_produce_setup_text = any(
            sk in raw_skip
            for sk in (
                "開始確認",
                "獲得量上昇",
                "選抜試験メモリー",
                "プロデュース開始",
                "ース開始",
                "育成情報",
                "Pアイドル",
                "アイドル選択",
                "TrueEnd条件:達成",
                "TrueEnd条件：達成",
                "True End条件:達成",
                "True End条件：達成",
            )
        )
        has_true_end_result = (
            ("TrueEnd" in raw_skip or "True End" in raw_skip)
            and ("TrueEnd条件" not in raw_skip)
            and ("True End条件" not in raw_skip)
        )
        if scene == "skip" and obs is not None and not is_pre_produce_setup_text and (
            has_true_end_result
            or any(tok in raw_skip for tok in ("最終評価", "総合評価", "プロデュース完了"))
        ):
            self._has_entered_produce = True
        first = legal_actions[0]
        return DecisionResult(
            choice_id=first.choice_id,
            reason=f"LocalAgent({scene}): Proceeding via {first.description}",
            source="local_hybrid",
        )
