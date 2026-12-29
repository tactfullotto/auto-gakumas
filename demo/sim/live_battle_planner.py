"""Live battle planner wrapping Maskable PPO + SO-ISMCTS for H.I.F Round 1 & Round 2."""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid
import weakref

import numpy as np

logger = logging.getLogger(__name__)

from demo.core.db import GakumasDB
from demo.core.idol_guides import resolve_card_family_meta
from demo.core.rules import strip_phased_dsl_blocks
from demo.schemas import LegalAction, RecognizedCard, RecognizedDrink, ScreenObservation
from demo.sim.battle_simulator import (
    BattleConfig,
    CardConfig,
    CardInstance,
    DrinkConfig,
    HeadlessBattleSimulator,
    PItemConfig,
    TurnMultiplierSpec,
    _build_hif_p_items,
    _build_china_114_hif_p_items,
    _build_china_124_hif_p_items,
    _build_hiro_125_hif_p_items,
    _build_hiro_140_hif_p_items,
    _build_kanae_164_hif_p_items,
    _build_kanae_165_hif_p_items,
    _build_kanae_166_hif_p_items,
    _build_kotone_106_hif_p_items,
    _build_lilja_64_hif_p_items,
    _build_lilja_134_hif_p_items,
    _build_lilja_141_hif_p_items,
    _build_misuzu_122_hif_p_items,
    _build_misuzu_151_hif_p_items,
    _build_misuzu_163_unupgraded_p_item,
    _build_rinami_57_hif_p_items,
    _build_saki_130_hif_p_items,
    _build_sena_79_hif_p_items,
    _build_sena_126_hif_p_items,
    _build_sena_155_hif_p_items,
    _build_sense_hif_p_items,
    _build_temari_113_hif_p_items,
    _build_temari_138_hif_p_items,
    _build_tsubame_118_hif_p_items,
    _build_tsubame_167_hif_p_items,
    _build_ume_31_hif_p_items,
    _build_ume_127_hif_p_items,
    _build_ume_136_hif_p_items,
    _build_ume_146_hif_p_items,
    _make_card_config,
    _make_drink_config,
    generate_stage_turn_schedule,
    KNOWN_STANCE_NAMES,
)
from demo.sim.ismcts import ISMCTSAgent, ISMCTSConfig
from demo.sim.maskable_ppo import MaskablePPOConfig, MaskablePPOTrainer, PolicyValueNet
from demo.sim.rust_bridge import (
    RustISMCTSAgent,
    get_rust_import_error,
    is_rust_available,
    is_rust_ismcts_available,
    train_ppo_with_rust,
)
from demo.sim.p_item_dsl import (
    ANOMALY_DEFAULT_P_ITEM_BY_PID,
    LOGIC_DEFAULT_P_ITEM_BY_PID,
    SENSE_DEFAULT_P_ITEM_BY_PID,
    build_anomaly_dsl_p_item_configs,
    build_logic_dsl_p_item_configs,
    build_non_pidol_stage_p_item_configs,
    build_sense_dsl_p_item_configs,
)
from demo.sim.rl_env import GakumasActionCodec, GakumasBattleEnv, GakumasFeatureEncoder


_HIF_CHEERING_STICK_IDS = frozenset({427, 428, 429, 430, 440, 441})
_HIF_POUCH_ITEM_IDS = frozenset({431, 432, 433, 434, 435, 436, 437, 438, 439, 568, 628, 688})


def _default_hif_cheering_stick_id(plan: str) -> int:
    pl = str(plan or "logic").strip().lower()
    if pl == "sense":
        return 427
    if pl == "anomaly":
        return 440
    return 429


def _is_hif_pouch_or_flower_robo(item: Dict[str, Any]) -> bool:
    iid = int(item.get("item_id") or 0)
    if iid in _HIF_POUCH_ITEM_IDS:
        return True
    if iid in (23, 24) or str(item.get("source_type") or "").strip().lower() == "pidol":
        return False
    cname = str(item.get("canonical_name") or item.get("name") or "").strip()
    if not cname:
        return False
    return (
        "花ロボ" in cname
        or cname == "ポーチ"
        or cname.startswith(("ポーチ（", "ポーチ("))
    )


_KNOWN_STAGE_P_ITEMS: Dict[int, PItemConfig] = {
    it.item_id: it
    for it in (
        _build_hif_p_items(include_cheering_stick=True)
        + [_build_misuzu_163_unupgraded_p_item()]
        + _build_china_114_hif_p_items(include_upgraded=True)
        + _build_sense_hif_p_items()
        + _build_china_124_hif_p_items(include_upgraded=True)
        + _build_hiro_125_hif_p_items(include_upgraded=True)
        + _build_sena_126_hif_p_items(include_upgraded=True)
        + _build_ume_127_hif_p_items(include_upgraded=True)
        + _build_lilja_134_hif_p_items(include_upgraded=True)
        + _build_ume_136_hif_p_items(include_upgraded=True)
        + _build_lilja_141_hif_p_items(include_upgraded=True)
        + _build_temari_138_hif_p_items(include_upgraded=True)
        + _build_sena_155_hif_p_items(include_upgraded=True)
        + _build_ume_146_hif_p_items(include_upgraded=True)
        + _build_kanae_164_hif_p_items(include_upgraded=True)
        + _build_kanae_165_hif_p_items(include_upgraded=True)
        + _build_kanae_166_hif_p_items(include_upgraded=True)
        + _build_tsubame_167_hif_p_items(include_upgraded=True)
        + _build_hiro_140_hif_p_items(include_upgraded=True)
        + _build_misuzu_151_hif_p_items(include_upgraded=True)
        + _build_kotone_106_hif_p_items(include_upgraded=True)
        + _build_saki_130_hif_p_items(include_upgraded=True)
        + _build_ume_31_hif_p_items(include_upgraded=True)
        + _build_lilja_64_hif_p_items(include_upgraded=True)
        + _build_sena_79_hif_p_items(include_upgraded=True)
        + _build_rinami_57_hif_p_items(include_upgraded=True)
        + _build_tsubame_118_hif_p_items(include_upgraded=True)
        + _build_misuzu_122_hif_p_items(include_upgraded=True)
        + _build_temari_113_hif_p_items(include_upgraded=True)
    )
}
_SENSE_DSL_STAGE_P_ITEMS = build_sense_dsl_p_item_configs()
assert not (set(_KNOWN_STAGE_P_ITEMS) & set(_SENSE_DSL_STAGE_P_ITEMS)), (
    f"Overlapping P-item IDs: {sorted(set(_KNOWN_STAGE_P_ITEMS) & set(_SENSE_DSL_STAGE_P_ITEMS))}"
)
_KNOWN_STAGE_P_ITEMS.update(_SENSE_DSL_STAGE_P_ITEMS)
_LOGIC_DSL_STAGE_P_ITEMS = build_logic_dsl_p_item_configs()
assert not (set(_KNOWN_STAGE_P_ITEMS) & set(_LOGIC_DSL_STAGE_P_ITEMS)), (
    f"Overlapping P-item IDs: {sorted(set(_KNOWN_STAGE_P_ITEMS) & set(_LOGIC_DSL_STAGE_P_ITEMS))}"
)
_KNOWN_STAGE_P_ITEMS.update(_LOGIC_DSL_STAGE_P_ITEMS)
_ANOMALY_DSL_STAGE_P_ITEMS = build_anomaly_dsl_p_item_configs()
assert not (set(_KNOWN_STAGE_P_ITEMS) & set(_ANOMALY_DSL_STAGE_P_ITEMS)), (
    f"Overlapping P-item IDs: {sorted(set(_KNOWN_STAGE_P_ITEMS) & set(_ANOMALY_DSL_STAGE_P_ITEMS))}"
)
_KNOWN_STAGE_P_ITEMS.update(_ANOMALY_DSL_STAGE_P_ITEMS)
for _np_id, _np_cfg in build_non_pidol_stage_p_item_configs().items():
    _KNOWN_STAGE_P_ITEMS.setdefault(_np_id, _np_cfg)

_ANOMALY_FULL_POWER_OR_PRES_PIDS: frozenset[int] = frozenset({
    60, 65, 71, 74, 77, 82, 84, 86, 91, 93, 105, 109, 120, 123, 144, 147, 156, 157, 162, 172,
})
_ANOMALY_DSL_FALLBACK_SIGS_BY_PID: Dict[int, Tuple[int, ...]] = {
    59: (447,),
    60: (449,),
    61: (451,),
    65: (467,),
    69: (477,),
    71: (481,),
    74: (487,),
    77: (493,),
    78: (495,),
    80: (505,),
    82: (511,),
    83: (515,),
    84: (523,),
    86: (527,),
    90: (539,),
    91: (541,),
    92: (543,),
    93: (545,),
    94: (561,),
    102: (577, 836),
    105: (583,),
    109: (605,),
    112: (613,),
    116: (629,),
    119: (635,),
    120: (639, 838),
    123: (736, 829),
    129: (768,),
    133: (794,),
    135: (798,),
    137: (804, 834),
    143: (828,),
    144: (840,),
    147: (848, 935),
    148: (850, 852),
    149: (858,),
    156: (878,),
    157: (882,),
    161: (912, 914),
    162: (916, 918),
    168: (932,),
    172: (943, 945),
}

_SENSE_DSL_FALLBACK_SIGS_BY_PID: Dict[int, Tuple[int, ...]] = {
    1: (183,),
    2: (185,),
    4: (189,),
    7: (195,),
    9: (199,),
    10: (201,),
    11: (203,),
    13: (207,),
    16: (213,),
    18: (217,),
    19: (219,),
    20: (221,),
    22: (225,),
    25: (231,),
    27: (235,),
    32: (279,),
    34: (285,),
    36: (309,),
    37: (313,),
    39: (317,),
    43: (327,),
    44: (329,),
    45: (331,),
    46: (333,),
    49: (343,),
    51: (347,),
    53: (351,),
    56: (359,),
    58: (363,),
    63: (461,),
    66: (469,),
    67: (471,),
    70: (479,),
    75: (489,),
    85: (525,),
    89: (537,),
    95: (563,),
    97: (567, 837),
    101: (575,),
    104: (581,),
    111: (611,),
    115: (623, 830),
    121: (641,),
    139: (812, 814),
    142: (826,),
    145: (844,),
    150: (860,),
    152: (866,),
    154: (870,),
    158: (884,),
    160: (910,),
    169: (937,),
    170: (939,),
    173: (947, 949),
}
_LOGIC_DSL_FALLBACK_SIGS_BY_PID: Dict[int, Tuple[int, ...]] = {
    3: (187,),
    5: (191,),
    6: (193,),
    8: (197,),
    12: (205,),
    14: (209,),
    15: (211,),
    17: (215,),
    21: (223,),
    23: (227,),
    24: (229,),
    26: (233,),
    28: (265,),
    29: (269,),
    30: (271,),
    33: (281,),
    35: (287,),
    38: (315,),
    40: (321,),
    41: (323,),
    42: (325,),
    47: (335,),
    48: (337,),
    50: (345,),
    52: (349,),
    54: (355,),
    55: (357,),
    62: (459,),
    68: (473, 65),
    72: (483, 41),
    73: (485, 61),
    76: (491, 59),
    81: (507,),
    87: (533,),
    88: (535,),
    96: (565,),
    98: (569, 133),
    99: (571,),
    100: (573,),
    103: (579,),
    107: (601,),
    108: (603,),
    110: (607, 831),
    117: (631,),
    128: (766,),
    153: (868,),
    159: (888,),
    171: (941,),
    174: (953, 955),
    175: (957, 959),
}
_LOGIC_DSL_MOTIVATION_PIDS: frozenset[int] = frozenset({
    6,
    8,
    15,
    17,
    24,
    26,
    29,
    30,
    35,
    40,
    47,
    48,
    52,
    55,
    62,
    72,
    73,
    88,
    98,
    99,
    100,
    107,
    117,
    153,
    159,
    171,
    174,
})
_BANNED_DRINK_IDS = frozenset({19})  # #19 初星スペシャル青汁 (banned)


def _is_banned_drink(
    drink_id: Optional[int],
    name: str = "",
    desc: str = "",
    banned_ids: Optional[Sequence[int]] = None,
) -> bool:
    eff_banned = _BANNED_DRINK_IDS if banned_ids is None else {int(x) for x in banned_ids}
    if drink_id is not None and int(drink_id) in eff_banned:
        return True
    if 19 in eff_banned:
        combined = f"{name or ''} {desc or ''}"
        if (
            "青汁" in combined
            or "ランダムな強化済みスキルカード" in combined
            or "addrandomupgradedssrcardtohand" in combined.lower()
        ):
            return True
    return False

_ATTR_NAME_TO_CODE: Dict[str, str] = {
    "ボーカル": "Vo",
    "ポーカル": "Vo",
    "ホーカル": "Vo",
    "オーカル": "Vo",
    "ーカル": "Vo",
    "ダンス": "Da",
    "タンス": "Da",
    "ビジュアル": "Vi",
    "ビシュアル": "Vi",
    "ヒジュアル": "Vi",
    "ピジュアル": "Vi",
    "ジュアル": "Vi",
}


def _parse_live_turn_multiplier(obs: ScreenObservation) -> Optional[Tuple[str, float]]:
    """Parse live turn attribute and percentage multiplier (e.g. ポーカル4887 / ダンスろ947 -> ('Da', 69.47))."""
    text = f"{obs.week_activity or ''} {obs.raw_text or ''}"
    m = re.search(
        r"(ボーカル|ポーカル|ホーカル|オーカル|ーカル|ダンス|タンス|ビジュアル|ビシュアル|ヒジュアル|ピジュアル|ジュアル)[^0-9ろロ]{0,5}([0-9ろロ]{3,4})\s*%?",
        text,
    )
    if not m:
        return None
    attr = _ATTR_NAME_TO_CODE.get(m.group(1))
    if not attr:
        return None
    digits = m.group(2).replace("ろ", "6").replace("ロ", "6")
    if not digits.isdigit():
        return None
    mult = float(int(digits)) / 100.0
    if 10.0 <= mult <= 80.0:
        return (attr, round(mult, 2))
    return None


def compute_dynamic_turn_counts(total_turns: int) -> Tuple[int, int, int]:
    """Split arbitrary battle turn count T into (top_attr, mid_attr, low_attr) counts."""
    t = max(1, int(total_turns))
    if t == 12:
        return (6, 3, 3)
    if t == 9:
        return (5, 2, 2)
    top_c = max(1, int(round(t * 0.5)))
    rem = max(0, t - top_c)
    mid_c = (rem + 1) // 2
    low_c = max(0, rem - mid_c)
    return (top_c, mid_c, low_c)


def build_p_items_from_loadout(
    equipped_p_items: Optional[Sequence[Dict[str, Any]]],
    *,
    scenario_id: str = "hif_honsen",
    total_turns: int = 12,
    week: int = 0,
    plan: str = "logic",
    p_idol_id: Optional[int] = None,
) -> List[PItemConfig]:
    """Convert scanned produce library P-items into battle simulator PItemConfig objects."""
    is_r2 = total_turns >= 11 or int(week or 0) >= 8
    plan_l = (plan or "logic").lower()
    if not equipped_p_items:
        if scenario_id in ("hif_honsen", "hif"):
            _logic_default_item_by_pid = {
                **LOGIC_DEFAULT_P_ITEM_BY_PID,
                31: 87,
                64: 180,
                79: 226,
                57: 158,
                118: 356,
                122: 378,
                113: 343,
                126: 390,
            }
            if p_idol_id is not None and int(p_idol_id) in _logic_default_item_by_pid:
                res = [_KNOWN_STAGE_P_ITEMS[_logic_default_item_by_pid[int(p_idol_id)]]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[429])
                return res
            if p_idol_id is not None and int(p_idol_id) == 106:
                res = [_KNOWN_STAGE_P_ITEMS[319]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[427])
                return res
            if p_idol_id is not None and int(p_idol_id) == 114:
                res = [_KNOWN_STAGE_P_ITEMS[346]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[427])
                return res
            _sense_default_item_by_pid = {
                **SENSE_DEFAULT_P_ITEM_BY_PID,
                124: 384,
                127: 393,
                134: 409,
            }
            if p_idol_id is not None and int(p_idol_id) in _sense_default_item_by_pid:
                res = [_KNOWN_STAGE_P_ITEMS[_sense_default_item_by_pid[int(p_idol_id)]]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[427])
                return res
            if p_idol_id is not None and int(p_idol_id) in ANOMALY_DEFAULT_P_ITEM_BY_PID:
                res = [_KNOWN_STAGE_P_ITEMS[ANOMALY_DEFAULT_P_ITEM_BY_PID[int(p_idol_id)]]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[440])
                return res
            if p_idol_id is not None and int(p_idol_id) == 125:
                res = [_KNOWN_STAGE_P_ITEMS[386]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[429])
                return res
            if p_idol_id is not None and int(p_idol_id) == 130:
                res = [_KNOWN_STAGE_P_ITEMS[402]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[429])
                return res
            if p_idol_id is not None and int(p_idol_id) == 136:
                res = [_KNOWN_STAGE_P_ITEMS[9136]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[429])
                return res
            if p_idol_id is not None and int(p_idol_id) == 141:
                res = [_KNOWN_STAGE_P_ITEMS[445]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[429])
                return res
            if p_idol_id is not None and int(p_idol_id) == 138:
                res = [_KNOWN_STAGE_P_ITEMS[422]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[429])
                return res
            if p_idol_id is not None and int(p_idol_id) == 140:
                res = [_KNOWN_STAGE_P_ITEMS[442]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[427])
                return res
            if p_idol_id is not None and int(p_idol_id) == 146:
                res = [_KNOWN_STAGE_P_ITEMS[459]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[429])
                return res
            if p_idol_id is not None and int(p_idol_id) == 151:
                res = [_KNOWN_STAGE_P_ITEMS[475]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[427])
                return res
            if p_idol_id is not None and int(p_idol_id) == 155:
                res = [_KNOWN_STAGE_P_ITEMS[485]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[429])
                return res
            if p_idol_id is not None and int(p_idol_id) == 164:
                res = [_KNOWN_STAGE_P_ITEMS[512]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[427])
                return res
            if p_idol_id is not None and int(p_idol_id) == 165:
                res = [_KNOWN_STAGE_P_ITEMS[514]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[427])
                return res
            if p_idol_id is not None and int(p_idol_id) == 166:
                res = [_KNOWN_STAGE_P_ITEMS[518]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[427])
                return res
            if p_idol_id is not None and int(p_idol_id) == 167:
                res = [_KNOWN_STAGE_P_ITEMS[520]]
                if is_r2:
                    res.append(_KNOWN_STAGE_P_ITEMS[427])
                return res
            if plan_l == "logic" and p_idol_id in (None, 163):
                return _build_hif_p_items(include_cheering_stick=is_r2)
            stick_id = _default_hif_cheering_stick_id(plan_l)
            return [_KNOWN_STAGE_P_ITEMS[stick_id]] if is_r2 else []
        return []

    out: List[PItemConfig] = []
    seen_ids: set[int] = set()
    for raw in equipped_p_items:
        iid = int(raw.get("item_id") or 0)
        cname = str(raw.get("canonical_name") or raw.get("name") or "")
        norm_c = cname.replace("＋", "+").strip()
        if iid in _KNOWN_STAGE_P_ITEMS:
            base = _KNOWN_STAGE_P_ITEMS[iid]
            out.append(base)
            seen_ids.add(base.item_id)
            continue

        matched_known = next(
            (it for it in _KNOWN_STAGE_P_ITEMS.values() if it.item_id != 27092 and norm_c and it.name == norm_c),
            None,
        ) or next(
            (
                it for it in _KNOWN_STAGE_P_ITEMS.values()
                if it.item_id != 27092 and norm_c and (it.name in norm_c or norm_c in it.name) and (it.name.endswith("+") == norm_c.endswith("+"))
            ),
            None,
        ) or next(
            (it for it in _KNOWN_STAGE_P_ITEMS.values() if it.item_id != 27092 and cname and cname in it.name),
            None,
        )
        if matched_known is not None:
            if matched_known.item_id not in seen_ids:
                out.append(matched_known)
                seen_ids.add(matched_known.item_id)
            continue

        out.append(
            PItemConfig(
                item_id=iid or (abs(hash(cname)) % 90000 + 10000),
                name=cname or "未知Pアイテム",
                rarity=str(raw.get("rarity") or "SSR"),
                mode=str(raw.get("mode") or "produce"),
                source_type=str(raw.get("source_type") or "support"),
                description=str(raw.get("description") or ""),
            )
        )
        seen_ids.add(out[-1].item_id)

    # In H.I.F 本戦 Round 2 (when 応援棒 has joined after R1 or >=11T), ensure one plan-matched cheering stick is modeled
    if scenario_id in ("hif_honsen", "hif") and is_r2 and not (seen_ids & _HIF_CHEERING_STICK_IDS):
        out.append(_KNOWN_STAGE_P_ITEMS[_default_hif_cheering_stick_id(plan_l)])
    return out


def _build_card_config_with_hooks(
    db: GakumasDB,
    card_id: int,
    *,
    hooks: Optional[Dict[Any, Dict[str, Any]]] = None,
    custs: Optional[Dict[Any, Dict[str, Any]]] = None,
    use_misuzu_legacy: bool = False,
) -> Optional[CardConfig]:
    """Construct a CardConfig with family-resolved memory hooks and customizations."""
    row = db.get_card_by_id(int(card_id))
    if row is None:
        return None
    cid_int = int(card_id)
    base_id = int(row.get("base_id") or cid_int)
    h_meta = resolve_card_family_meta(hooks, cid_int, db=db, row=row)
    if "force_initial_hand" in h_meta:
        force_init: Optional[bool] = bool(h_meta.get("force_initial_hand"))
    elif use_misuzu_legacy and cid_int in (127, 129, 159):
        force_init = True
    else:
        force_init = None

    # Only genuine trouble-exile memories trigger exiles_trouble_on_play (ignore #426/#427 キセキの魔法 condition text).
    if base_id == 426:
        exile_once = False
    elif "exiles_trouble_on_play" in h_meta:
        exile_once = bool(h_meta.get("exiles_trouble_on_play"))
    else:
        exile_once = bool(use_misuzu_legacy and base_id in (128, 296, 298))

    if "free_extra_use_first_play" in h_meta:
        extra_once = bool(h_meta.get("free_extra_use_first_play"))
    elif "extra_use_limit" in h_meta:
        extra_once = int(h_meta.get("extra_use_limit") or 0) > 0
    else:
        extra_once = bool(use_misuzu_legacy and base_id == 136)

    extra_limit = int(h_meta.get("extra_use_limit") or (1 if extra_once else 0))
    if extra_limit > 0:
        extra_once = True
    draw_on_play = max(0, int(h_meta.get("draw_on_play") or 0))

    c_meta = resolve_card_family_meta(custs, cid_int, db=db, row=row)
    cust_levels = c_meta.get("levels") if isinstance(c_meta, dict) else None
    cust_mods = c_meta.get("modifiers") if isinstance(c_meta, dict) else None

    return _make_card_config(
        db,
        cid_int,
        force_initial_hand_override=force_init,
        exiles_trouble_on_play=exile_once,
        free_extra_use_first_play=extra_once,
        memory_extra_use_limit=extra_limit,
        memory_draw_on_play=draw_on_play,
        customizations=cust_levels,
        custom_modifiers=cust_mods,
    )


_MEMORY_PASSIVE_KEY_TO_BUFF = {
    "start_good_impression": "goodImpressionTurns",
    "start_motivation": "motivation",
    "start_genki": "genki",
    "start_good_condition": "goodConditionTurns",
    "start_concentration": "concentration",
    "start_full_power_charge": "fullPowerCharge",
    "start_card_score_growth": "allCardsScoreGrowth",
}


def _aggregate_memory_passives(
    memory_passives: Optional[Sequence[Dict[str, Any]]],
) -> Dict[str, int]:
    """Sum configured start-of-stage memory_passives by simulator buff key."""
    totals: Dict[str, int] = {k: 0 for k in _MEMORY_PASSIVE_KEY_TO_BUFF.values()}
    for mp in memory_passives or ():
        if not isinstance(mp, dict):
            continue
        buff_key = _MEMORY_PASSIVE_KEY_TO_BUFF.get(str(mp.get("key") or "").strip())
        if not buff_key:
            continue
        try:
            val = max(0, int(mp.get("value") or 0))
        except (TypeError, ValueError):
            val = 0
        if val > 0:
            totals[buff_key] += val
    return totals


def build_live_battle_config(
    *,
    db: GakumasDB,
    deck_card_ids: Sequence[int],
    equipped_p_items: Optional[Sequence[Dict[str, Any]]] = None,
    drinks: Optional[Sequence[Any]] = None,
    idol_stats: Optional[Dict[str, int]] = None,
    stamina: int = 33,
    max_stamina: int = 44,
    total_turns: int = 12,
    week: int = 0,
    buffs: Optional[Dict[str, int]] = None,
    p_idol_id: Optional[int] = None,
    idol_name: str = "[ガラクタロード] 秦谷 美鈴",
    plan: str = "logic",
    card_memory_hooks: Optional[Dict[Any, Dict[str, Any]]] = None,
    card_customizations: Optional[Dict[Any, Dict[str, Any]]] = None,
    memory_passives: Optional[Sequence[Dict[str, Any]]] = None,
    stage_name: str = "H.I.F 本戦",
    scenario_id: str = "hif_honsen",
    initial_genki: int = 0,
    live_top_multiplier: Optional[float] = None,
    skip_start_of_stage_stat_items: bool = False,
) -> BattleConfig:
    """Construct a BattleConfig aligned to current produce deck, P-items, stats, and live turn count."""
    from demo.core.idol_guides import get_default_idol_stats

    dflt_stats = get_default_idol_stats(p_idol_id, db=db)
    raw_stats = dict(idol_stats or dflt_stats)
    stats = {
        k: min(3200, max(0, int(v or 0)))
        for k, v in raw_stats.items()
    }
    for req_k in ("vocal", "dance", "visual"):
        if req_k not in stats or stats[req_k] <= 0:
            stats[req_k] = dflt_stats[req_k]
    hooks = card_memory_hooks or {}
    custs = card_customizations or {}

    use_misuzu_legacy = p_idol_id in (None, 163) and str(plan or "").lower() == "logic"
    deck_cfgs: List[CardConfig] = []
    for cid in deck_card_ids:
        cid_int = int(cid)
        if p_idol_id is not None:
            row = db.get_card_by_id(cid_int)
            if row is not None and row.get("p_idol_id") is not None and int(row["p_idol_id"]) != int(p_idol_id):
                continue
        cfg_item = _build_card_config_with_hooks(
            db,
            cid_int,
            hooks=hooks,
            custs=custs,
            use_misuzu_legacy=use_misuzu_legacy,
        )
        if cfg_item is not None:
            deck_cfgs.append(cfg_item)

    plan_l = (plan or "logic").lower()
    if not deck_cfgs:
        # Fallback starter deck if scan wasn't available
        if p_idol_id is not None and int(p_idol_id) in (31, 64, 79, 57, 118, 122, 113):
            fallback_ids = {
                31: (273, 159, 137, 139, 97, 23),
                64: (465, 159, 137, 139, 97, 23),
                79: (501, 159, 137, 139, 97, 23),
                57: (361, 159, 137, 129, 299, 23),
                118: (633, 159, 137, 139, 97, 23),
                122: (730, 159, 137, 129, 299, 23),
                113: (615, 159, 137, 129, 299, 23),
            }[int(p_idol_id)]
        elif p_idol_id is not None and int(p_idol_id) == 106:
            fallback_ids = (589, 875, 159, 105, 113, 75, 23)
        elif p_idol_id is not None and int(p_idol_id) == 114:
            fallback_ids = (619, 835, 159, 105, 113, 75, 23)
        elif p_idol_id is not None and int(p_idol_id) in (124, 127, 134):
            fallback_ids = {
                124: (740, 159, 105, 113, 75, 23),
                127: (764, 159, 105, 113, 75, 23),
                134: (796, 159, 105, 113, 75, 23),
            }[int(p_idol_id)]
        elif p_idol_id is not None and int(p_idol_id) == 125:
            fallback_ids = (742, 159, 137, 139, 97, 23)
        elif p_idol_id is not None and int(p_idol_id) == 126:
            fallback_ids = (756, 876, 159, 137, 139, 97, 23)
        elif p_idol_id is not None and int(p_idol_id) == 130:
            fallback_ids = (784, 853, 159, 137, 129, 23)
        elif p_idol_id is not None and int(p_idol_id) == 136:
            fallback_ids = (799, 854, 159, 137, 23)
        elif p_idol_id is not None and int(p_idol_id) == 141:
            fallback_ids = (820, 822, 159, 137, 23)
        elif p_idol_id is not None and int(p_idol_id) == 138:
            fallback_ids = (808, 810, 159, 137, 23)
        elif p_idol_id is not None and int(p_idol_id) == 140:
            fallback_ids = (816, 818, 159, 105, 113, 75, 23)
        elif p_idol_id is not None and int(p_idol_id) == 146:
            fallback_ids = (846, 159, 137, 129, 23)
        elif p_idol_id is not None and int(p_idol_id) == 151:
            fallback_ids = (862, 159, 105, 113, 75, 23)
        elif p_idol_id is not None and int(p_idol_id) == 155:
            fallback_ids = (872, 874, 159, 137, 23)
        elif p_idol_id is not None and int(p_idol_id) == 164:
            fallback_ids = (924, 159, 105, 113, 75, 23)
        elif p_idol_id is not None and int(p_idol_id) == 165:
            fallback_ids = (926, 159, 105, 113, 75, 23)
        elif p_idol_id is not None and int(p_idol_id) == 166:
            fallback_ids = (928, 159, 105, 113, 75, 23)
        elif p_idol_id is not None and int(p_idol_id) == 167:
            fallback_ids = (930, 159, 105, 113, 75, 23)
        elif p_idol_id is not None and int(p_idol_id) in _SENSE_DSL_FALLBACK_SIGS_BY_PID:
            fallback_ids = (*_SENSE_DSL_FALLBACK_SIGS_BY_PID[int(p_idol_id)], 159, 105, 113, 75, 23)
        elif p_idol_id is not None and int(p_idol_id) in _LOGIC_DSL_FALLBACK_SIGS_BY_PID:
            _pid_int = int(p_idol_id)
            _logic_core = (
                (159, 137, 139, 97, 23)
                if _pid_int in _LOGIC_DSL_MOTIVATION_PIDS
                else (159, 137, 129, 299, 23)
            )
            fallback_ids = (*_LOGIC_DSL_FALLBACK_SIGS_BY_PID[_pid_int], *_logic_core)
        elif p_idol_id is not None and int(p_idol_id) in _ANOMALY_DSL_FALLBACK_SIGS_BY_PID:
            _pid_int = int(p_idol_id)
            _anom_core = (
                (159, 441, 445, 389, 23)
                if _pid_int in _ANOMALY_FULL_POWER_OR_PRES_PIDS
                else (159, 547, 591, 451, 23)
            )
            fallback_ids = (*_ANOMALY_DSL_FALLBACK_SIGS_BY_PID[_pid_int], *_anom_core)
        elif plan_l == "anomaly":
            fallback_ids = (605, 159, 441, 445, 389, 23)
        else:
            fallback_ids = (812, 814, 159, 105, 113, 75, 23) if plan_l == "sense" else (920, 922, 159, 129, 127, 137, 23)
        for fallback_cid in fallback_ids:
            if db.get_card_by_id(fallback_cid) is not None:
                deck_cfgs.append(_make_card_config(db, fallback_cid))

    # S3 idols (e.g. #136 花海佑芽 -> #854 証明し続ける一番星) omit their H.I.F Legend card
    # during pre-produce loadout scans and receive it automatically once H.I.F begins.
    if scenario_id in ("hif_honsen", "hif") and p_idol_id is not None:
        try:
            lg_row = db.connection.execute(
                "SELECT id, base_id FROM cards WHERE rarity = 'L' AND p_idol_id = ? AND is_signature = 1 ORDER BY id LIMIT 1",
                (int(p_idol_id),),
            ).fetchone()
            if lg_row is not None:
                lg_id = int(lg_row["id"])
                lg_base = int(lg_row["base_id"] or lg_id)
                existing_card_ids = {c.card_id for c in deck_cfgs}
                existing_base_ids = {c.base_id for c in deck_cfgs}
                if lg_id not in existing_card_ids and lg_base not in existing_base_ids:
                    lg_cfg = _build_card_config_with_hooks(
                        db,
                        lg_id,
                        hooks=hooks,
                        custs=custs,
                        use_misuzu_legacy=use_misuzu_legacy,
                    )
                    if lg_cfg is not None:
                        deck_cfgs.append(lg_cfg)
        except Exception:
            pass

    drink_cfgs: List[DrinkConfig] = []
    for d in drinks or ():
        did = int(getattr(d, "drink_id", d) or 0)
        if did > 0 and db.get_drink_by_id(did) is not None:
            drink_cfgs.append(_make_drink_config(db, did))

    ranked = sorted(
        (
            ("Vo", int(stats.get("vocal", 180) or 180)),
            ("Da", int(stats.get("dance", 160) or 160)),
            ("Vi", int(stats.get("visual", 150) or 150)),
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    top_m = float(live_top_multiplier) if (live_top_multiplier is not None and 25.0 <= float(live_top_multiplier) <= 80.0) else 40.0
    if ranked[0][1] > 500:
        r1 = max(0.50, min(0.92, ranked[1][1] / max(1, ranked[0][1])))
        r2 = max(0.38, min(0.75, ranked[2][1] / max(1, ranked[0][1])))
    else:
        r1, r2 = 0.875, 0.50
    sched_attr_mults = (
        (ranked[0][0], round(top_m, 2)),
        (ranked[1][0], round(top_m * r1, 2)),
        (ranked[2][0], round(top_m * r2, 2)),
    )
    t_total = max(1, int(total_turns))
    sched_counts = compute_dynamic_turn_counts(t_total)
    schedule = generate_stage_turn_schedule(
        random.Random(0),
        attr_multipliers=sched_attr_mults,
        counts=sched_counts,
    )

    live_buffs = buffs or {}
    init_gi = max(0, int(live_buffs.get("goodImpressionTurns", 0) or 0))
    init_mot = max(0, int(live_buffs.get("motivation", 0) or 0))
    init_gc = max(0, int(live_buffs.get("goodConditionTurns", 0) or 0))
    init_pc = max(0, int(live_buffs.get("perfectConditionTurns", 0) or 0))
    init_conc = max(0, int(live_buffs.get("concentration", 0) or 0))
    init_fpc = max(0, int(live_buffs.get("fullPowerCharge", 0) or 0))
    eff_init_genki = max(0, int(initial_genki))

    mp_totals = _aggregate_memory_passives(memory_passives)
    init_card_score_growth = max(0, int(mp_totals.get("allCardsScoreGrowth", 0) or 0))
    if any(mp_totals.values()):
        if not live_buffs:
            init_gi += mp_totals["goodImpressionTurns"]
            init_mot += mp_totals["motivation"]
            eff_init_genki += mp_totals["genki"]
            init_gc += mp_totals["goodConditionTurns"]
            init_conc += mp_totals["concentration"]
            init_fpc += mp_totals["fullPowerCharge"]
        else:
            init_gi = max(init_gi, mp_totals["goodImpressionTurns"])
            init_mot = max(init_mot, mp_totals["motivation"])
            eff_init_genki = max(eff_init_genki, mp_totals["genki"])
            init_gc = max(init_gc, mp_totals["goodConditionTurns"])
            init_conc = max(init_conc, mp_totals["concentration"])
            init_fpc = max(init_fpc, mp_totals["fullPowerCharge"])

    if scenario_id in ("hif_honsen", "hif") and any(
        _is_hif_pouch_or_flower_robo(it)
        for it in (equipped_p_items or ())
    ):
        if plan_l == "sense":
            if not live_buffs:
                init_gc = max(init_gc, 6)
                init_conc = max(init_conc, 6)
            else:
                raw_gc, raw_conc = init_gc, init_conc
                init_gc = max(init_gc, 3)
                init_conc = max(init_conc, 3)
                if raw_conc >= 6 and raw_gc < 3:
                    init_gc = 6
                if raw_gc >= 6 and raw_conc < 3:
                    init_conc = 6
        elif plan_l == "logic":
            if not live_buffs:
                init_gi = max(init_gi, 6)
                init_mot = max(init_mot, 6)
            else:
                raw_gi, raw_mot = init_gi, init_mot
                init_gi = max(init_gi, 3)
                init_mot = max(init_mot, 3)
                if raw_mot >= 6 and raw_gi < 3:
                    init_gi = 6
                if raw_gi >= 6 and raw_mot < 3:
                    init_mot = 6
        elif plan_l == "anomaly":
            # Non-stage Anomaly pouches (#437/#438/#439) grant +8 card score growth on R1;
            # #688 花ロボ（黄） is already modeled as a pure card-growth startOfStage stage P-item.
            has_anom_pouch = any(
                (
                    int(it.get("item_id") or 0) in (437, 438, 439)
                    or (
                        int(it.get("item_id") or 0) != 688
                        and "花ロボ" not in str(it.get("canonical_name") or it.get("name") or "")
                        and "ポーチ" in str(it.get("canonical_name") or it.get("name") or "")
                    )
                )
                for it in (equipped_p_items or ())
                if isinstance(it, dict)
            )
            if has_anom_pouch and t_total < 11 and int(week or 0) < 8:
                init_card_score_growth = max(init_card_score_growth, 8)

    eff_idol_name = idol_name
    if plan_l == "sense" and eff_idol_name == "[ガラクタロード] 秦谷 美鈴":
        eff_idol_name = "[ガラクタロード] 姫崎 莉波"

    return BattleConfig(
        scenario_id=scenario_id,
        stage_name=stage_name,
        p_idol_id=int(p_idol_id) if p_idol_id is not None else (139 if plan_l == "sense" else (109 if plan_l == "anomaly" else 163)),
        idol_name=eff_idol_name or ("姫崎 莉波" if plan_l == "sense" else ("篠澤 広" if plan_l == "anomaly" else "秦谷 美鈴")),
        plan=plan_l,
        idol_stats=stats,
        initial_stamina=max(1, int(stamina)),
        max_stamina=max(1, int(max_stamina)),
        initial_genki=eff_init_genki,
        initial_good_impression=init_gi,
        initial_motivation=init_mot,
        initial_good_condition=init_gc,
        initial_perfect_condition=init_pc,
        initial_concentration=init_conc,
        initial_full_power_charge=init_fpc,
        initial_card_score_growth=init_card_score_growth,
        total_turns=t_total,
        turn_schedule=schedule,
        randomize_turn_schedule=(t_total >= 4),
        turn_schedule_attr_multipliers=sched_attr_mults,
        turn_schedule_counts=sched_counts,
        deck=deck_cfgs,
        drinks=drink_cfgs,
        p_items=build_p_items_from_loadout(
            equipped_p_items,
            scenario_id=scenario_id,
            total_turns=t_total,
            week=week,
            plan=plan_l,
            p_idol_id=p_idol_id,
        ),
        skip_start_of_stage_stat_items=bool(skip_start_of_stage_stat_items),
    )


_POLICY_DISK_CACHE_VERSION = "v14"
_MAX_POLICY_DISK_CACHE_FILES = 64

VALID_PPO_BACKENDS: Tuple[str, ...] = ("auto", "rust", "python")
VALID_ISMCTS_BACKENDS: Tuple[str, ...] = ("auto", "rust", "python")


def normalize_ppo_backend(val: Any) -> str:
    """Normalize a PPO training backend selector to one of ``('auto', 'rust', 'python')``."""
    s = str(val or "").strip().lower()
    return s if s in VALID_PPO_BACKENDS else "auto"


def normalize_ismcts_backend(val: Any) -> str:
    """Normalize an SO-ISMCTS search backend selector to one of ``('auto', 'rust', 'python')``."""
    s = str(val or "").strip().lower()
    return s if s in VALID_ISMCTS_BACKENDS else "auto"


def get_default_ppo_backend_status(
    configured_backend: str = "auto",
    *,
    last_train_backend: Optional[str] = None,
    last_train_summary: Optional[Dict[str, Any]] = None,
    pretrain_status: Optional[Dict[str, Any]] = None,
    ismcts_configured_backend: str = "auto",
    last_ismcts_backend: Optional[str] = None,
    last_ismcts_elapsed_ms: Optional[float] = None,
    last_ismcts_fallback_reasons: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build the standardized PPO + SO-ISMCTS engine status dictionary shared by planner and WebUI APIs."""
    summ = last_train_summary or {}
    rust_ok = bool(is_rust_available())
    rust_ismcts_ok = bool(is_rust_ismcts_available())
    rust_err = None if rust_ok else get_rust_import_error()
    raw_elapsed = summ.get("elapsed_s", summ.get("async_pretrain_elapsed_s"))
    raw_eps = summ.get("episodes_trained")
    raw_best = summ.get("best_val_mean")
    return {
        "configured_backend": normalize_ppo_backend(configured_backend),
        "rust_available": rust_ok,
        "rust_import_error": str(rust_err) if rust_err else None,
        "last_train_backend": str(last_train_backend) if last_train_backend else None,
        "last_train_elapsed_s": float(raw_elapsed) if raw_elapsed is not None else None,
        "last_train_episodes": int(raw_eps) if raw_eps is not None else None,
        "last_train_best_val": float(raw_best) if raw_best is not None else None,
        "last_fallback_reasons": list(summ.get("fallback_reasons") or ()),
        "pretrain_status": dict(pretrain_status) if isinstance(pretrain_status, dict) else None,
        "ismcts_configured_backend": normalize_ismcts_backend(ismcts_configured_backend),
        "rust_ismcts_available": rust_ismcts_ok,
        "last_ismcts_backend": str(last_ismcts_backend) if last_ismcts_backend else None,
        "last_ismcts_elapsed_ms": float(last_ismcts_elapsed_ms) if last_ismcts_elapsed_ms is not None else None,
        "last_ismcts_fallback_reasons": list(last_ismcts_fallback_reasons or ()),
    }


def _train_ppo_for_backend(
    env: GakumasBattleEnv,
    ppo_cfg: MaskablePPOConfig,
    ppo_backend: str = "auto",
) -> Tuple[PolicyValueNet, Dict[str, Any]]:
    """Train PPO using ``auto`` (Rust w/ fallback), ``rust`` (forced Rust), or ``python`` (forced NumPy)."""
    mode = normalize_ppo_backend(ppo_backend)
    if mode == "python":
        t0 = time.perf_counter()
        trainer = MaskablePPOTrainer(env, ppo_cfg)
        net, summary = trainer.train()
        out_summary = dict(summary)
        out_summary["backend"] = "python"
        out_summary["configured_backend"] = "python"
        out_summary["forced_python"] = True
        out_summary["fallback_reasons"] = []
        out_summary["elapsed_s"] = float(time.perf_counter() - t0)
        return net, out_summary
    if mode == "rust":
        try:
            net, summary = train_ppo_with_rust(
                env,
                ppo_cfg,
                require_rust=True,
                allow_fallback=False,
                respect_python_monkeypatch=False,
            )
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Forced Rust PPO backend unavailable or unsupported: {exc}") from exc
        out_summary = dict(summary)
        out_summary["configured_backend"] = "rust"
        return net, out_summary
    net, summary = train_ppo_with_rust(env, ppo_cfg, require_rust=False)
    out_summary = dict(summary)
    out_summary["configured_backend"] = "auto"
    return net, out_summary


def _build_policy_disk_cache_path(
    policy_cache_dir: Optional[str],
    cache_key: Tuple[Any, ...],
    *,
    eff_ppo_episodes: int,
    use_early_stop: bool,
    early_stop_patience: int,
    early_stop_min_episodes: int,
    ppo_backend: str = "auto",
) -> Optional[Path]:
    if not policy_cache_dir or eff_ppo_episodes < 256:
        return None
    backend_norm = normalize_ppo_backend(ppo_backend)
    payload_obj: Dict[str, Any] = {
        "v": _POLICY_DISK_CACHE_VERSION,
        "key": cache_key,
        "patience": int(early_stop_patience) if use_early_stop else 0,
        "min_ep": int(early_stop_min_episodes) if use_early_stop else 0,
    }
    # Separate forced-Python disk cache from Rust/auto so switching engines never cross-serves stale weights,
    # while keeping 'auto' and 'rust' sharing the existing warm Rust cache.
    if backend_norm == "python":
        payload_obj["ppo_backend"] = "python"
    disk_payload = json.dumps(
        payload_obj,
        sort_keys=True,
        default=str,
    )
    cache_hash = hashlib.sha256(disk_payload.encode("utf-8")).hexdigest()[:24]
    return Path(policy_cache_dir) / f"{cache_hash}.npz"


def _save_policy_to_disk_cache(net: PolicyValueNet, disk_cache_path: Path) -> None:
    disk_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = disk_cache_path.with_name(
        f"{disk_cache_path.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}.npz"
    )
    net.save_npz(tmp_path)
    os.replace(tmp_path, disk_cache_path)
    npz_files = sorted(
        (p for p in disk_cache_path.parent.glob("*.npz") if ".tmp." not in p.name),
        key=lambda p: p.stat().st_mtime,
    )
    while len(npz_files) > _MAX_POLICY_DISK_CACHE_FILES:
        oldest = npz_files.pop(0)
        try:
            oldest.unlink()
        except OSError:
            break


def _ppo_pretrain_worker(job_spec: Dict[str, Any]) -> None:
    """Spawn-safe background subprocess entrypoint for post-shop PPO pretraining."""
    t0 = time.perf_counter()
    out_weights = Path(str(job_spec["out_weights_path"]))
    out_meta = Path(str(job_spec["out_meta_path"]))
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    db: Optional[GakumasDB] = None
    try:
        db = GakumasDB(str(job_spec["db_path"]))
        battle_cfg = build_live_battle_config(
            db=db,
            deck_card_ids=list(job_spec["deck_ids"]),
            equipped_p_items=job_spec.get("equipped_p_items"),
            drinks=list(job_spec.get("drink_ids") or ()),
            idol_stats=job_spec.get("idol_stats"),
            stamina=int(job_spec["stamina"]),
            max_stamina=int(job_spec["max_stamina"]),
            total_turns=int(job_spec["total_turns"]),
            week=int(job_spec["week"]),
            buffs=None,
            p_idol_id=job_spec.get("p_idol_id"),
            idol_name=str(job_spec.get("idol_name") or ""),
            plan=str(job_spec.get("plan") or "logic"),
            card_memory_hooks=job_spec.get("card_memory_hooks"),
            card_customizations=job_spec.get("card_customizations"),
            memory_passives=job_spec.get("memory_passives"),
            stage_name=str(job_spec.get("stage_name") or f"Week {job_spec['week']}"),
            scenario_id=str(job_spec.get("scenario_id") or "hif_honsen"),
            initial_genki=0,
            live_top_multiplier=None,
            skip_start_of_stage_stat_items=False,
        )
        finisher_window = int(job_spec["finisher_window"])
        eff_ppo_episodes = int(job_spec["ppo_episodes"])
        hidden_dim = int(job_spec["ppo_hidden_dim"])
        ep_per_upd = min(int(job_spec["ppo_episodes_per_update"]), max(1, eff_ppo_episodes))
        use_early_stop = bool(job_spec["use_early_stop"])
        early_stop_patience = int(job_spec["early_stop_patience"])
        early_stop_min_episodes = int(job_spec["early_stop_min_episodes"])
        seed = int(job_spec["seed"])
        ppo_backend = normalize_ppo_backend(job_spec.get("ppo_backend", "auto"))

        env = GakumasBattleEnv(
            battle_cfg,
            db=db,
            score_scale=1_000_000.0,
            finisher_play_max_turns_remaining=finisher_window,
            include_basic_padding=True,
        )

        disk_cache_raw = job_spec.get("disk_cache_path")
        disk_cache_path = Path(str(disk_cache_raw)) if disk_cache_raw else None
        net: Optional[PolicyValueNet] = None
        summary: Dict[str, Any] = {}
        if disk_cache_path is not None and disk_cache_path.is_file():
            try:
                cand = PolicyValueNet.load_npz(disk_cache_path)
                if (
                    cand.obs_dim == env.obs_dim
                    and cand.num_actions == env.num_actions
                    and cand.hidden_dim == hidden_dim
                ):
                    net = cand
                    summary = {
                        "episodes_trained": eff_ppo_episodes,
                        "best_val_mean": 0.0,
                        "final_val_mean": 0.0,
                        "disk_cache_hit": True,
                        "backend": "disk_cache",
                        "elapsed_s": 0.0,
                        "fallback_reasons": [],
                    }
            except Exception:
                net = None

        if net is None:
            val_interval = max(2, min(8, max(1, eff_ppo_episodes // max(1, ep_per_upd))))
            ppo_cfg = MaskablePPOConfig(
                hidden_dim=hidden_dim,
                total_episodes=eff_ppo_episodes,
                episodes_per_update=ep_per_upd,
                minibatch_size=256,
                val_interval_updates=val_interval,
                val_episodes=min(16, max(4, eff_ppo_episodes // 8)),
                early_stop_patience=early_stop_patience if use_early_stop else 0,
                early_stop_min_episodes=early_stop_min_episodes if use_early_stop else 0,
                seed=seed,
            )
            net, summary = _train_ppo_for_backend(env, ppo_cfg, ppo_backend)
            if disk_cache_path is not None:
                try:
                    _save_policy_to_disk_cache(net, disk_cache_path)
                except Exception:
                    pass

        tmp_w = out_weights.with_name(f"{out_weights.stem}.tmp.{os.getpid()}.npz")
        net.save_npz(tmp_w)
        os.replace(tmp_w, out_weights)

        total_elapsed_s = round(time.perf_counter() - t0, 3)
        meta_payload = {
            "ok": True,
            "elapsed_s": total_elapsed_s,
            "obs_dim": int(env.obs_dim),
            "num_actions": int(env.num_actions),
            "hidden_dim": int(hidden_dim),
            "summary": {
                "episodes_trained": int(summary.get("episodes_trained", eff_ppo_episodes)),
                "best_val_mean": float(summary.get("best_val_mean", 0.0)),
                "final_val_mean": float(summary.get("final_val_mean", 0.0)),
                "disk_cache_hit": bool(summary.get("disk_cache_hit", False)),
                "stopped_early": bool(summary.get("stopped_early", False)),
                "backend": str(summary.get("backend", "python")),
                "configured_backend": ppo_backend,
                "elapsed_s": float(summary.get("elapsed_s", total_elapsed_s)),
                "fallback_reasons": list(summary.get("fallback_reasons") or ()),
            },
        }
        tmp_m = out_meta.with_name(f"{out_meta.stem}.tmp.{os.getpid()}.json")
        tmp_m.write_text(json.dumps(meta_payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_m, out_meta)
    except Exception as exc:
        try:
            err_payload = {
                "ok": False,
                "error": str(exc),
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
            tmp_m = out_meta.with_name(f"{out_meta.stem}.tmp.{os.getpid()}.json")
            tmp_m.write_text(json.dumps(err_payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_m, out_meta)
        except Exception:
            pass
    finally:
        if db is not None:
            try:
                db.close()
            except Exception:
                pass


@dataclass
class _AsyncPretrainJob:
    """Handle for an in-flight or finished post-shop background PPO pretraining subprocess."""

    job_id: str
    signature: Tuple[Any, ...]
    scenario_id: str
    plan: str
    p_idol_id: Optional[int]
    target_week: int
    target_turns: int
    deck_ids: Tuple[int, ...]
    hooks_sig: Tuple[Any, ...]
    custs_sig: Tuple[Any, ...]
    p_item_ids: Tuple[int, ...]
    drink_ids: Tuple[int, ...]
    ppo_episodes: int
    ppo_hidden_dim: int
    finisher_window: int
    codec: GakumasActionCodec
    encoder: GakumasFeatureEncoder
    out_weights_path: Path
    out_meta_path: Path
    proc: Any
    started_at: float
    ppo_backend: str = "auto"


_LIVE_PLANNERS: "weakref.WeakSet[LiveBattlePlanner]" = weakref.WeakSet()


@atexit.register
def _cleanup_all_live_planner_pretrain_jobs() -> None:
    for planner in list(_LIVE_PLANNERS):
        try:
            planner.cancel_pretrain("atexit")
        except Exception:
            pass


@dataclass
class LiveBattlePlannerConfig:
    """Hyperparameters for online per-stage PPO training + SO-ISMCTS action selection."""

    ppo_hidden_dim: int = 128
    ppo_episodes: int = 2000
    ppo_episodes_per_update: int = 32
    ppo_backend: str = "auto"  # 'auto' | 'rust' | 'python'
    ismcts_backend: str = "auto"  # 'auto' | 'rust' | 'python'
    ismcts_simulations: int = 64
    seed: int = 2026
    finisher_hold_min_turns_remaining: int = 3
    prefer_double_effect_before_finisher: bool = True
    early_stop_patience: int = 3
    early_stop_min_episodes: int = 800
    policy_cache_dir: Optional[str] = "demo/cache/battle_policies"
    async_pretrain_after_shop: bool = False
    pretrain_join_timeout_s: float = 120.0
    reserve_drink25_for_second_exam: bool = True
    reserve_drink25_min_held: int = 2
    reserve_drink25_keep_count: int = 1

    def __post_init__(self) -> None:
        self.ppo_backend = normalize_ppo_backend(self.ppo_backend)
        self.ismcts_backend = normalize_ismcts_backend(self.ismcts_backend)


class LiveBattlePlanner:
    """Maintains battle-level Maskable PPO + SO-ISMCTS policies synced to live ScreenObservation."""

    def __init__(
        self,
        db: Optional[GakumasDB] = None,
        cfg: Optional[LiveBattlePlannerConfig] = None,
    ):
        self._owns_db = db is None
        self.db = db or GakumasDB("gakumas_library.db")
        self.cfg = cfg or LiveBattlePlannerConfig()
        self._rng = random.Random(self.cfg.seed)

        self._active_signature: Optional[Tuple[Any, ...]] = None
        self._battle_initial_turns: Optional[int] = None
        self._last_turns_remaining: Optional[int] = None
        self._last_raw_obs_turns_remaining: Optional[int] = None
        self._pending_step_feedback: Optional[Dict[str, Any]] = None
        self._last_week: Optional[int] = None
        self._last_trusted_obs_score: int = 0
        self._pending_buff_spikes: Dict[str, Tuple[int, int]] = {}
        self._last_live_turn_attr: Optional[str] = None
        self._neg1_rem_offset_streak: int = 0
        self._neg1_last_raw_rem: Optional[int] = None

        self._battle_cfg: Optional[BattleConfig] = None
        self._codec: Optional[GakumasActionCodec] = None
        self._encoder: Optional[GakumasFeatureEncoder] = None
        self._net: Optional[PolicyValueNet] = None
        self._ismcts: Optional[Any] = None
        self._sim: Optional[HeadlessBattleSimulator] = None
        self._active_tracker: Optional[Any] = None
        self._card_memory_hooks: Dict[Any, Dict[str, Any]] = {}
        self._card_customizations: Dict[Any, Dict[str, Any]] = {}
        self._configured_start_buffs: Dict[str, int] = {}
        self._trained_policy_cache: Dict[
            Tuple[Any, ...],
            Tuple[GakumasActionCodec, GakumasFeatureEncoder, PolicyValueNet, Dict[str, Any]],
        ] = {}
        self._week_policy_cache: Dict[
            Tuple[str, str, Optional[int], int],
            Tuple[int, Tuple[int, ...], GakumasActionCodec, GakumasFeatureEncoder, PolicyValueNet, Dict[str, Any]],
        ] = {}
        self.banned_drink_ids: set[int] = set(_BANNED_DRINK_IDS)
        self._pretrain_job: Optional[_AsyncPretrainJob] = None
        self._last_train_cache_hit: Any = None
        self._last_train_backend: Optional[str] = None
        self._last_train_summary: Optional[Dict[str, Any]] = None
        self._last_ismcts_backend: Optional[str] = None
        self._last_ismcts_elapsed_ms: Optional[float] = None
        self._last_ismcts_fallback_reasons: List[str] = []
        self._battle_is_first_exam: bool = False
        self._battle_reserve_drink25_count: int = 0
        self._reserved_drink25_weeks: set[int] = set()
        _LIVE_PLANNERS.add(self)

    def get_ppo_backend_status(self) -> Dict[str, Any]:
        """Return live PPO & SO-ISMCTS backend configuration, Rust availability, and last stats."""
        pre_st = self.get_pretrain_status() if self._pretrain_job is not None else None
        return get_default_ppo_backend_status(
            self.cfg.ppo_backend,
            last_train_backend=self._last_train_backend,
            last_train_summary=self._last_train_summary,
            pretrain_status=pre_st,
            ismcts_configured_backend=self.cfg.ismcts_backend,
            last_ismcts_backend=self._last_ismcts_backend,
            last_ismcts_elapsed_ms=self._last_ismcts_elapsed_ms,
            last_ismcts_fallback_reasons=self._last_ismcts_fallback_reasons,
        )

    def set_banned_drink_ids(self, drink_ids: Optional[Sequence[int]]) -> None:
        self.banned_drink_ids = {int(x) for x in (drink_ids or ())}

    def _is_first_exam_reserve_stage(
        self,
        scenario_id: Optional[str],
        week: int,
        total_turns: int,
    ) -> bool:
        """Return True when this battle is Exam 1 (e.g. H.I.F W7/9T or midterm) with a later Exam 2 ahead."""
        if not self.cfg.reserve_drink25_for_second_exam:
            return False
        if int(self.cfg.reserve_drink25_keep_count or 0) <= 0:
            return False
        scen = str(scenario_id or "").strip().lower()
        wk = int(week or 0)
        turns = int(total_turns or 0)
        if scen in ("hif_honsen", "hif"):
            if wk >= 8 or turns >= 11:
                return False
            return wk == 7 or (wk <= 0 and 1 <= turns <= 10)
        from demo.core.scenarios import SCENARIO_REGISTRY

        spec = SCENARIO_REGISTRY.get(scen)
        if spec is not None and spec.midterm_week > 0 and spec.midterm_week < spec.final_week:
            if wk >= spec.final_week:
                return False
            return 0 < wk < spec.final_week
        return False

    def _resolve_battle_drink25_reserve(
        self,
        scenario_id: Optional[str],
        week: int,
        total_turns: int,
        d25_count: int,
        *,
        remember_week: bool = True,
    ) -> Tuple[bool, int]:
        """Return `(is_first_exam, reserve_count)` for Drink #25 (特製ハツボシエキス) carry-over to Exam 2."""
        is_first = self._is_first_exam_reserve_stage(scenario_id, week, total_turns)
        if not is_first:
            return False, 0
        min_held = max(2, int(self.cfg.reserve_drink25_min_held or 2))
        keep_cnt = max(0, int(self.cfg.reserve_drink25_keep_count or 1))
        wk = int(week or 0)
        if d25_count >= min_held:
            if remember_week and wk > 0:
                self._reserved_drink25_weeks.add(wk)
            return True, keep_cnt
        if wk > 0 and wk in self._reserved_drink25_weeks:
            return True, keep_cnt
        return True, 0

    @staticmethod
    def _is_exam2_reservable_drink(drink_id: int, plan: Optional[str] = None) -> bool:
        did = int(drink_id or 0)
        if did == 25:
            return True
        return str(plan or "").strip().lower() == "anomaly" and did == 28

    def _filter_reserved_drink25_list(
        self,
        items: Sequence[Any],
        *,
        reserve_count: int,
        get_id: Callable[[Any], int],
        plan: Optional[str] = None,
    ) -> List[Any]:
        """Remove up to `reserve_count` trailing Exam-2-reservable drink entries (#25, or #28 on Anomaly)."""
        out = list(items)
        rem = max(0, int(reserve_count or 0))
        if rem <= 0 or not out:
            return out
        eff_plan = plan if plan is not None else (self._battle_cfg.plan if self._battle_cfg is not None else "")
        drop_indices: set[int] = set()
        for idx in range(len(out) - 1, -1, -1):
            if rem <= 0:
                break
            if self._is_exam2_reservable_drink(int(get_id(out[idx]) or 0), eff_plan):
                drop_indices.add(idx)
                rem -= 1
        if not drop_indices:
            return out
        return [item for i, item in enumerate(out) if i not in drop_indices]

    def _is_drink25_blocked_by_reserve(self, obs: Optional[ScreenObservation] = None) -> bool:
        """Return True when all remaining reservable drinks (#25, or #28 on Anomaly) are reserved for Exam 2."""
        if not self._battle_is_first_exam or self._battle_reserve_drink25_count <= 0:
            return False
        eff_plan = str(
            (self._battle_cfg.plan if self._battle_cfg is not None else None)
            or (obs.plan if obs is not None else "")
            or ""
        ).strip().lower()
        if obs is not None and obs.drinks is not None:
            cur_d25 = sum(
                1
                for d in obs.drinks
                if getattr(d, "playable", True)
                and self._is_exam2_reservable_drink(int(getattr(d, "drink_id", 0) or 0), eff_plan)
                and not _is_banned_drink(
                    getattr(d, "drink_id", None),
                    getattr(d, "name", ""),
                    getattr(d, "dsl_summary", ""),
                    banned_ids=self.banned_drink_ids,
                )
            )
            return cur_d25 <= self._battle_reserve_drink25_count
        if self._sim is not None:
            usable_res = sum(
                1
                for dr in self._sim.available_drinks
                if self._is_exam2_reservable_drink(dr.drink_id, eff_plan)
            )
            return usable_res <= 0
        return True

    def close(self) -> None:
        self.cancel_pretrain("close")
        if self._owns_db:
            self.db.close()

    def _cleanup_pretrain_files(self, job: _AsyncPretrainJob) -> None:
        for p in (job.out_weights_path, job.out_meta_path):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
            try:
                for tmp_p in p.parent.glob(f"{p.stem}.tmp.*"):
                    tmp_p.unlink()
            except OSError:
                pass

    def cancel_pretrain(self, reason: str = "") -> bool:
        """Terminate any active/finished background pretrain subprocess and remove temp IPC files."""
        job = self._pretrain_job
        if job is None:
            return False
        self._pretrain_job = None
        proc = job.proc
        was_alive = False
        if proc is not None:
            try:
                was_alive = bool(proc.is_alive())
                if was_alive:
                    proc.terminate()
                    proc.join(timeout=2.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=1.0)
                else:
                    proc.join(timeout=0.5)
            except Exception as exc:
                logger.debug("Ignoring error stopping pretrain subprocess: %s", exc)
        self._cleanup_pretrain_files(job)
        if was_alive or reason:
            logger.info(
                "Cancelled async PPO pretrain (job=%s, target=W%d/%dT, alive=%s, reason=%s).",
                job.job_id,
                job.target_week,
                job.target_turns,
                was_alive,
                reason or "manual",
            )
        return True

    def get_pretrain_status(self) -> Dict[str, Any]:
        """Return non-blocking status snapshot of the post-shop async pretrain job."""
        job = self._pretrain_job
        if job is None:
            return {"status": "idle"}
        elapsed = round(max(0.0, time.perf_counter() - job.started_at), 2)
        alive = False
        pid = None
        try:
            pid = job.proc.pid if job.proc is not None else None
            alive = bool(job.proc is not None and job.proc.is_alive())
        except Exception:
            alive = False
        meta_summary: Dict[str, Any] = {}
        meta_error: Optional[str] = None
        if alive:
            status = "running"
        elif job.out_meta_path.is_file():
            try:
                meta = json.loads(job.out_meta_path.read_text(encoding="utf-8"))
                status = "ready" if (meta.get("ok") and job.out_weights_path.is_file()) else "failed"
                if isinstance(meta.get("summary"), dict):
                    meta_summary = meta["summary"]
                if not meta.get("ok") and meta.get("error"):
                    meta_error = str(meta["error"])
            except Exception:
                status = "failed"
        else:
            status = "failed"
        res_status: Dict[str, Any] = {
            "status": status,
            "job_id": job.job_id,
            "pid": pid,
            "target_week": job.target_week,
            "target_turns": job.target_turns,
            "deck_count": len(job.deck_ids),
            "drink_ids": list(job.drink_ids),
            "ppo_episodes": job.ppo_episodes,
            "ppo_backend": job.ppo_backend,
            "elapsed_s": elapsed,
        }
        if meta_error:
            res_status["error"] = meta_error
        if meta_summary:
            if "backend" in meta_summary:
                res_status["backend"] = meta_summary["backend"]
            if "fallback_reasons" in meta_summary:
                res_status["fallback_reasons"] = list(meta_summary["fallback_reasons"] or ())
        return res_status

    def start_async_pretrain(
        self,
        obs: ScreenObservation,
        tracker: Any,
        *,
        target_week: int,
        target_turns: int,
        stage_name: Optional[str] = None,
        extra_drink_ids: Optional[Sequence[int]] = None,
    ) -> bool:
        """Spawn an independent background subprocess to pretrain PPO right after exiting a pre-battle shop."""
        if not self.cfg.async_pretrain_after_shop:
            return False

        raw_deck_ids = [int(cid) for cid in (getattr(tracker, "produce_deck", []) or []) if int(cid or 0) > 0]
        deck_ids = self._deduplicate_unique_deck_ids(raw_deck_ids)
        p_idol_id = getattr(tracker, "p_idol_id", None)
        if not deck_ids and p_idol_id is None:
            return False

        t_turns = max(1, int(target_turns))
        t_week = max(1, int(target_week))
        plan_l = str(obs.plan or getattr(tracker, "plan", "") or "logic").strip().lower()
        scenario_id = str(obs.scenario_id or getattr(tracker, "scenario_id", "") or "hif_honsen")

        p_row = self.db.get_p_idol_by_id(p_idol_id) if p_idol_id else None
        idol_name = f"[{p_row['title']}] {p_row['idol_name']}" if p_row else "秦谷 美鈴"

        from demo.core.idol_guides import get_default_idol_stats

        dflt_battle_stats = get_default_idol_stats(p_idol_id, db=self.db, high=2600, mid=1900, low=1400)
        obs_stats = obs.idol_stats or {}
        tr_stats = getattr(tracker, "idol_stats", None) or {}
        if max((int(v or 0) for v in obs_stats.values()), default=0) > 300:
            raw_s = obs_stats
        elif max((int(v or 0) for v in tr_stats.values()), default=0) > 300:
            raw_s = tr_stats
        elif scenario_id in ("hif_honsen", "hif"):
            raw_s = dflt_battle_stats
        else:
            raw_s = obs_stats
        clamped_stats = {
            k: min(3200, max(0, int(v or 0)))
            for k, v in raw_s.items()
        } or None

        # Collect held drinks visible on shop tray + any just-confirmed shop purchases (filtered for banned drinks).
        cap_drinks = 4 if scenario_id in ("hif_honsen", "hif") else 3
        drink_ids: List[int] = []
        for d in (obs.drinks or ()):
            did = int(getattr(d, "drink_id", 0) or 0)
            if did <= 0:
                continue
            if _is_banned_drink(
                did,
                getattr(d, "name", ""),
                getattr(d, "dsl_summary", ""),
                banned_ids=self.banned_drink_ids,
            ):
                continue
            if self.db.get_drink_by_id(did) is not None and len(drink_ids) < cap_drinks:
                drink_ids.append(did)
        if extra_drink_ids:
            existing_set = set(drink_ids)
            for raw_did in extra_drink_ids:
                did = int(raw_did or 0)
                if did <= 0 or did in existing_set or len(drink_ids) >= cap_drinks:
                    continue
                d_row = self.db.get_drink_by_id(did)
                if d_row is None:
                    continue
                if _is_banned_drink(
                    did,
                    str(d_row.get("name") or ""),
                    str(d_row.get("description") or ""),
                    banned_ids=self.banned_drink_ids,
                ):
                    continue
                drink_ids.append(did)
                existing_set.add(did)

        pre_d25_cnt = sum(1 for did in drink_ids if self._is_exam2_reservable_drink(did, plan_l))
        _pre_is_first, pre_d25_reserve = self._resolve_battle_drink25_reserve(
            scenario_id,
            t_week,
            t_turns,
            pre_d25_cnt,
            remember_week=True,
        )
        if pre_d25_reserve > 0 and pre_d25_cnt > 0:
            drink_ids = self._filter_reserved_drink25_list(
                drink_ids,
                reserve_count=pre_d25_reserve,
                get_id=lambda did: int(did),
                plan=plan_l,
            )
            logger.info(
                "Async pretrain reserving %dx Drink #25 for Exam 2 (target=W%d/%dT, held=%d -> usable=%d).",
                pre_d25_reserve,
                t_week,
                t_turns,
                pre_d25_cnt,
                max(0, pre_d25_cnt - pre_d25_reserve),
            )

        max_stam = max(1, int(obs.max_stamina or getattr(tracker, "max_stamina", 0) or 44))
        # H.I.F R1 & R2 start at full HP (or current stamina if higher)
        start_stam = max_stam if scenario_id in ("hif_honsen", "hif") else max(1, int(obs.stamina or max_stam))

        equipped_p_items = [dict(it) for it in (getattr(tracker, "equipped_p_items", None) or ()) if isinstance(it, dict)]
        card_hooks = {
            int(k): dict(v)
            for k, v in (getattr(tracker, "card_memory_hooks", None) or {}).items()
            if isinstance(v, dict)
        }
        card_custs = {
            int(k): dict(v)
            for k, v in (getattr(tracker, "card_customizations", None) or {}).items()
            if isinstance(v, dict)
        }
        mem_passives = [dict(p) for p in (getattr(tracker, "memory_passives", None) or ()) if isinstance(p, dict)]

        pre_stage_name = stage_name or f"Week {t_week} (Async Pretrain)"
        pre_battle_cfg = build_live_battle_config(
            db=self.db,
            deck_card_ids=deck_ids,
            equipped_p_items=equipped_p_items or None,
            drinks=drink_ids,
            idol_stats=clamped_stats,
            stamina=start_stam,
            max_stamina=max_stam,
            total_turns=t_turns,
            week=t_week,
            buffs=None,
            p_idol_id=p_idol_id,
            idol_name=idol_name,
            plan=plan_l,
            card_memory_hooks=card_hooks,
            card_customizations=card_custs,
            memory_passives=mem_passives,
            stage_name=pre_stage_name,
            scenario_id=scenario_id,
            initial_genki=0,
            live_top_multiplier=None,
            skip_start_of_stage_stat_items=False,
        )

        finisher_window = (
            max(1, int(self.cfg.finisher_hold_min_turns_remaining) - 1)
            if self.cfg.prefer_double_effect_before_finisher
            else 0
        )
        eff_ppo_episodes = int(self.cfg.ppo_episodes)
        if t_turns <= 2:
            eff_ppo_episodes = min(eff_ppo_episodes, 256 if t_turns == 1 else 512)
        hooks_sig = tuple(
            sorted((str(k), tuple(sorted(v.items()))) for k, v in card_hooks.items())
        )
        custs_sig = tuple(
            sorted((str(k), json.dumps(v, sort_keys=True)) for k, v in card_custs.items())
        )
        p_item_ids = tuple(it.item_id for it in pre_battle_cfg.p_items)
        pre_drink_ids = tuple(d.drink_id for d in pre_battle_cfg.drinks)
        ppo_backend = normalize_ppo_backend(self.cfg.ppo_backend)
        pretrain_sig = (
            scenario_id,
            plan_l,
            p_idol_id,
            t_week,
            t_turns,
            tuple(deck_ids),
            hooks_sig,
            custs_sig,
            p_item_ids,
            pre_drink_ids,
            int(pre_battle_cfg.initial_card_score_growth or 0),
            eff_ppo_episodes,
            int(self.cfg.ppo_hidden_dim),
            int(self.cfg.finisher_hold_min_turns_remaining),
            bool(self.cfg.prefer_double_effect_before_finisher),
            ppo_backend,
        )

        # Idempotent guard: if an identical pretrain job is already running or ready, keep it untouched.
        existing = self._pretrain_job
        if existing is not None and existing.signature == pretrain_sig:
            st = self.get_pretrain_status().get("status")
            if st in ("running", "ready"):
                return False

        self.cancel_pretrain("superseded")

        pre_codec = GakumasActionCodec(
            pre_battle_cfg,
            db=self.db,
            finisher_play_max_turns_remaining=finisher_window,
            include_basic_padding=True,
        )
        pre_encoder = GakumasFeatureEncoder(pre_codec)

        use_early_stop = (
            self.cfg.early_stop_patience > 0
            and self.cfg.early_stop_min_episodes > 0
            and eff_ppo_episodes >= self.cfg.early_stop_min_episodes
        )
        pre_cache_key = (
            scenario_id,
            plan_l,
            p_idol_id,
            t_week,
            t_turns,
            tuple(deck_ids),
            hooks_sig,
            custs_sig,
            p_item_ids,
            (
                (
                    pre_battle_cfg.initial_good_impression,
                    pre_battle_cfg.initial_motivation,
                    pre_battle_cfg.initial_good_condition,
                    pre_battle_cfg.initial_concentration,
                    pre_battle_cfg.initial_full_power_charge,
                )
                if plan_l == "anomaly"
                else (
                    pre_battle_cfg.initial_good_impression,
                    pre_battle_cfg.initial_motivation,
                    pre_battle_cfg.initial_good_condition,
                    pre_battle_cfg.initial_concentration,
                )
            ),
            pre_drink_ids,
            tuple(sorted(pre_battle_cfg.idol_stats.items())),
            eff_ppo_episodes,
            int(self.cfg.ppo_hidden_dim),
            int(self.cfg.finisher_hold_min_turns_remaining),
            bool(self.cfg.prefer_double_effect_before_finisher),
        )
        disk_cache_path = _build_policy_disk_cache_path(
            self.cfg.policy_cache_dir,
            pre_cache_key,
            eff_ppo_episodes=eff_ppo_episodes,
            use_early_stop=use_early_stop,
            early_stop_patience=int(self.cfg.early_stop_patience),
            early_stop_min_episodes=int(self.cfg.early_stop_min_episodes),
            ppo_backend=ppo_backend,
        )

        job_id = f"w{t_week}_{t_turns}t_{uuid.uuid4().hex[:8]}"
        tmp_dir = (
            Path(self.cfg.policy_cache_dir) / "_pretrain_tmp"
            if self.cfg.policy_cache_dir
            else Path(tempfile.gettempdir()) / "gakumas_pretrain"
        )
        tmp_dir.mkdir(parents=True, exist_ok=True)
        out_weights_path = tmp_dir / f"{job_id}.npz"
        out_meta_path = tmp_dir / f"{job_id}.json"

        raw_db_path = getattr(self.db, "raw_path", "gakumas_library.db")
        db_path_str = (
            str(raw_db_path)
            if str(raw_db_path).startswith("file:")
            else str(Path(str(raw_db_path)).resolve())
        )

        job_spec: Dict[str, Any] = {
            "db_path": db_path_str,
            "out_weights_path": str(out_weights_path),
            "out_meta_path": str(out_meta_path),
            "disk_cache_path": str(disk_cache_path) if disk_cache_path is not None else None,
            "deck_ids": list(deck_ids),
            "equipped_p_items": equipped_p_items or None,
            "drink_ids": list(pre_drink_ids),
            "idol_stats": clamped_stats,
            "stamina": int(start_stam),
            "max_stamina": int(max_stam),
            "total_turns": int(t_turns),
            "week": int(t_week),
            "p_idol_id": p_idol_id,
            "idol_name": idol_name,
            "plan": plan_l,
            "card_memory_hooks": card_hooks,
            "card_customizations": card_custs,
            "memory_passives": mem_passives,
            "stage_name": pre_stage_name,
            "scenario_id": scenario_id,
            "finisher_window": int(finisher_window),
            "ppo_episodes": int(eff_ppo_episodes),
            "ppo_hidden_dim": int(self.cfg.ppo_hidden_dim),
            "ppo_episodes_per_update": int(self.cfg.ppo_episodes_per_update),
            "ppo_backend": ppo_backend,
            "use_early_stop": bool(use_early_stop),
            "early_stop_patience": int(self.cfg.early_stop_patience),
            "early_stop_min_episodes": int(self.cfg.early_stop_min_episodes),
            "seed": int(self.cfg.seed),
        }

        ctx = multiprocessing.get_context("spawn")
        proc = ctx.Process(
            target=_ppo_pretrain_worker,
            args=(job_spec,),
            name=f"gakumas-ppo-pretrain-W{t_week}",
            daemon=True,
        )
        started_at = time.perf_counter()
        proc.start()

        self._pretrain_job = _AsyncPretrainJob(
            job_id=job_id,
            signature=pretrain_sig,
            scenario_id=scenario_id,
            plan=plan_l,
            p_idol_id=p_idol_id,
            target_week=t_week,
            target_turns=t_turns,
            deck_ids=tuple(deck_ids),
            hooks_sig=hooks_sig,
            custs_sig=custs_sig,
            p_item_ids=p_item_ids,
            drink_ids=pre_drink_ids,
            ppo_episodes=eff_ppo_episodes,
            ppo_hidden_dim=int(self.cfg.ppo_hidden_dim),
            finisher_window=int(finisher_window),
            codec=pre_codec,
            encoder=pre_encoder,
            out_weights_path=out_weights_path,
            out_meta_path=out_meta_path,
            proc=proc,
            started_at=started_at,
            ppo_backend=ppo_backend,
        )
        logger.info(
            "Started async PPO pretrain subprocess (job=%s, pid=%s, target=W%d/%dT, deckN=%d, drinks=%s, eps=%d, backendMode=%s).",
            job_id,
            proc.pid,
            t_week,
            t_turns,
            len(deck_ids),
            list(pre_drink_ids),
            eff_ppo_episodes,
            ppo_backend,
        )
        return True

    def _is_pretrain_compatible(
        self,
        job: _AsyncPretrainJob,
        *,
        scenario_id: str,
        plan: str,
        p_idol_id: Optional[int],
        total_turns: int,
        deck_ids: Sequence[int],
        hooks_sig: Tuple[Any, ...],
        custs_sig: Tuple[Any, ...],
        live_codec: GakumasActionCodec,
        eff_ppo_episodes: int,
        finisher_window: int,
    ) -> Tuple[bool, str]:
        """Relaxed compatibility check allowing minor buff/stat/multiplier/drink-order differences."""
        if job.scenario_id != scenario_id or job.plan != plan or job.p_idol_id != p_idol_id:
            return False, f"context_mismatch({job.scenario_id}/{job.plan}/{job.p_idol_id}!={scenario_id}/{plan}/{p_idol_id})"
        if total_turns > job.target_turns or (job.target_turns - total_turns) > 1:
            return False, f"turns_mismatch(pre={job.target_turns},live={total_turns})"
        if job.ppo_hidden_dim != int(self.cfg.ppo_hidden_dim) or job.finisher_window != int(finisher_window):
            return False, "hyperparam_mismatch"
        live_backend = normalize_ppo_backend(self.cfg.ppo_backend)
        job_backend = normalize_ppo_backend(getattr(job, "ppo_backend", "auto"))
        if job_backend != live_backend:
            return False, f"backend_mismatch(pre={job_backend},live={live_backend})"
        if job.ppo_episodes < eff_ppo_episodes:
            return False, f"episodes_short(pre={job.ppo_episodes}<live={eff_ppo_episodes})"
        if job.hooks_sig != hooks_sig or job.custs_sig != custs_sig:
            return False, "hooks_or_customizations_changed"

        pre_card_set = set(job.codec.card_slots)
        live_card_set = set(live_codec.card_slots)
        missing_cards = live_card_set - pre_card_set
        pre_base_ids: set[int] = set()
        for pc in pre_card_set:
            pcid = int(pc[0])
            if pcid > 0:
                prow = self.db.get_card_by_id(pcid)
                pre_base_ids.add(int(prow.get("base_id") or pcid) if prow else pcid)
                pre_base_ids.add(pcid)
        non_tolerated_missing = []
        for c in missing_cards:
            mcid = int(c[0])
            row_m = self.db.get_card_by_id(mcid)
            if row_m is not None and str(row_m.get("rarity") or "").upper() == "N":
                continue
            m_base = int(row_m.get("base_id") or mcid) if row_m else mcid
            # Tolerate base->upgraded promotion (e.g. #98 -> #99 after shop チェンジ) when pretrain codec
            # already covers that card family via card_id_to_fallback_action.
            if (
                m_base in pre_base_ids
                and (
                    mcid in job.codec.card_id_to_fallback_action
                    or m_base in job.codec.card_id_to_fallback_action
                )
            ):
                continue
            non_tolerated_missing.append(c)
        if non_tolerated_missing or len(missing_cards) > 2:
            return False, f"missing_cards={sorted(c[0] for c in missing_cards)}"
        if abs(len(job.deck_ids) - len(deck_ids)) > (2 if missing_cards else 1):
            return False, f"deck_size_changed(pre={len(job.deck_ids)},live={len(deck_ids)})"

        pre_drink_set = set(job.codec.drink_slots)
        live_drink_set = set(live_codec.drink_slots)
        missing_drinks = live_drink_set - pre_drink_set
        if missing_drinks:
            return False, f"missing_drinks={sorted(missing_drinks)}"

        if job.codec.card_slots == live_codec.card_slots and job.codec.drink_slots == live_codec.drink_slots:
            return True, "exact"
        if missing_cards:
            return True, f"basic_fallback({sorted(c[0] for c in missing_cards)})"
        return True, "superset"

    def _try_consume_pretrain(
        self,
        *,
        scenario_id: str,
        plan: str,
        p_idol_id: Optional[int],
        total_turns: int,
        deck_ids: Sequence[int],
        hooks_sig: Tuple[Any, ...],
        custs_sig: Tuple[Any, ...],
        live_codec: GakumasActionCodec,
        eff_ppo_episodes: int,
        finisher_window: int,
    ) -> Optional[Tuple[GakumasActionCodec, GakumasFeatureEncoder, PolicyValueNet, Dict[str, Any], str]]:
        """Consume a compatible background pretrain policy (waiting if still in-flight, or cancelling if incompatible)."""
        job = self._pretrain_job
        if job is None:
            return None

        ok, compat_reason = self._is_pretrain_compatible(
            job,
            scenario_id=scenario_id,
            plan=plan,
            p_idol_id=p_idol_id,
            total_turns=total_turns,
            deck_ids=deck_ids,
            hooks_sig=hooks_sig,
            custs_sig=custs_sig,
            live_codec=live_codec,
            eff_ppo_episodes=eff_ppo_episodes,
            finisher_window=finisher_window,
        )
        if not ok:
            logger.info(
                "Async PPO pretrain (job=%s) incompatible with live Turn 1 (%s); cancelling and retraining synchronously.",
                job.job_id,
                compat_reason,
            )
            self.cancel_pretrain(f"incompatible:{compat_reason}")
            return None

        wait_s = 0.0
        if job.proc is not None and job.proc.is_alive():
            t_wait = time.perf_counter()
            logger.info(
                "Waiting for in-flight async PPO pretrain (job=%s, pid=%s, elapsed=%.1fs, compat=%s)...",
                job.job_id,
                job.proc.pid,
                t_wait - job.started_at,
                compat_reason,
            )
            job.proc.join(timeout=max(1.0, float(self.cfg.pretrain_join_timeout_s)))
            wait_s = time.perf_counter() - t_wait
            if job.proc.is_alive():
                logger.warning(
                    "Async PPO pretrain (job=%s) timed out after %.1fs wait; terminating and falling back to sync train.",
                    job.job_id,
                    wait_s,
                )
                self.cancel_pretrain("join_timeout")
                return None
        elif job.proc is not None:
            try:
                job.proc.join(timeout=0.5)
            except Exception:
                pass

        loaded_res: Optional[Tuple[GakumasActionCodec, GakumasFeatureEncoder, PolicyValueNet, Dict[str, Any], str]] = None
        try:
            if job.out_meta_path.is_file() and job.out_weights_path.is_file():
                meta = json.loads(job.out_meta_path.read_text(encoding="utf-8"))
                if meta.get("ok"):
                    cand_net = PolicyValueNet.load_npz(job.out_weights_path)
                    if (
                        cand_net.obs_dim == job.encoder.obs_dim
                        and cand_net.num_actions == job.codec.num_actions
                        and cand_net.hidden_dim == job.ppo_hidden_dim
                    ):
                        summary = dict(meta.get("summary") or {})
                        summary["async_pretrain"] = True
                        summary["async_pretrain_compat"] = compat_reason
                        summary["async_pretrain_wait_s"] = round(wait_s, 3)
                        summary["async_pretrain_elapsed_s"] = float(meta.get("elapsed_s", 0.0))
                        pre_backend = str(summary.get("backend", "unknown"))
                        pre_fb = list(summary.get("fallback_reasons") or ())
                        fb_note = f", fallback={pre_fb}" if pre_fb else ""
                        tag = "async_pretrain_wait" if wait_s > 0.1 else "async_pretrain"
                        logger.info(
                            "Reusing async pre-trained PPO policy (job=%s, backend=%s, compat=%s, wait=%.2fs, trainElapsed=%.2fs, eps=%d, bestVal=%.0f%s).",
                            job.job_id,
                            pre_backend,
                            compat_reason,
                            wait_s,
                            float(meta.get("elapsed_s", 0.0)),
                            int(summary.get("episodes_trained", job.ppo_episodes)),
                            float(summary.get("best_val_mean", 0.0)),
                            fb_note,
                        )
                        loaded_res = (job.codec, job.encoder, cand_net, summary, tag)
                else:
                    logger.warning(
                        "Async PPO pretrain (job=%s) failed in worker: %s",
                        job.job_id,
                        meta.get("error", "unknown"),
                    )
        except Exception as exc:
            logger.warning("Failed loading async PPO pretrain result (job=%s): %s", job.job_id, exc)
        finally:
            self._pretrain_job = None
            self._cleanup_pretrain_files(job)

        return loaded_res

    def reset_battle(self, *, clear_reserved_weeks: bool = False) -> None:
        """Clear cached per-stage battle simulator/model when exiting battle."""
        self._active_signature = None
        self._battle_initial_turns = None
        self._last_turns_remaining = None
        self._last_raw_obs_turns_remaining = None
        self._pending_step_feedback = None
        self._last_week = None
        self._last_trusted_obs_score = 0
        self._pending_buff_spikes.clear()
        self._last_live_turn_attr = None
        self._neg1_rem_offset_streak = 0
        self._neg1_last_raw_rem = None
        self._battle_cfg = None
        self._codec = None
        self._encoder = None
        self._net = None
        self._ismcts = None
        self._sim = None
        self._active_tracker = None
        self._card_memory_hooks = {}
        self._card_customizations = {}
        self._configured_start_buffs = {}
        self._battle_is_first_exam = False
        self._battle_reserve_drink25_count = 0
        if clear_reserved_weeks:
            self._reserved_drink25_weeks.clear()

    def reset_session(self) -> None:
        """Clear cross-battle session state (including Exam 1 -> Exam 2 drink reservation memory)."""
        self.cancel_pretrain("reset_session")
        self.reset_battle(clear_reserved_weeks=True)

    def _is_new_battle(self, obs: ScreenObservation, tracker: Any) -> bool:
        if self._sim is None or self._battle_initial_turns is None:
            return True
        if self._last_week is not None and obs.week != self._last_week:
            return True
        # Distinguish genuine new round/battle (large reset jump in raw HUD turns) from extra-turn cards/drinks
        # (#171/#955/#728/#28) or a "+2/+3" extra-turn badge recovering after 1 frame of OCR under-read.
        sim_extra_g = int(getattr(self._sim, "extra_turns_granted", 0) or 0)
        ref_rem = (
            max(int(self._last_raw_obs_turns_remaining), int(self._last_turns_remaining or 0))
            if self._last_raw_obs_turns_remaining is not None
            else self._last_turns_remaining
        )
        max_et_jump = max(
            3 if (self._pending_step_feedback and self._pending_step_feedback.get("is_extra_turn")) else 2,
            sim_extra_g,
        )
        if ref_rem is not None and obs.turns_remaining > ref_rem + max_et_jump:
            return True
        return False

    def _deduplicate_unique_deck_ids(self, deck_ids: Sequence[int]) -> List[int]:
        """Deduplicate 重複不可 (`is_unique_in_deck` / `is_unique`) cards by family (`base_id`),
        preventing phantom extra copies (e.g. 3x #171 私がスター+) from inflating pending_extra_turns()."""
        out: List[int] = []
        unique_base_pos: Dict[int, Tuple[int, bool]] = {}
        for raw_cid in deck_ids:
            cid_i = int(raw_cid or 0)
            if cid_i <= 0:
                continue
            row = self.db.get_card_by_id(cid_i)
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

    def _train_for_battle(self, obs: ScreenObservation, tracker: Any) -> None:
        deck_ids = self._deduplicate_unique_deck_ids(list(getattr(tracker, "produce_deck", []) or []))
        if not deck_ids and obs.cards:
            deck_ids = self._deduplicate_unique_deck_ids([int(c.card_id) for c in obs.cards])
        else:
            seen_ids = set(deck_ids)
            seen_bases: set[int] = set()
            for d_cid in deck_ids:
                d_row = self.db.get_card_by_id(int(d_cid))
                seen_bases.add(int(d_row.get("base_id") or d_cid) if d_row else int(d_cid))
            for c in obs.cards or ():
                cid_i = int(c.card_id)
                if cid_i <= 0 or cid_i in seen_ids:
                    continue
                c_row = self.db.get_card_by_id(cid_i)
                c_base = int(c_row.get("base_id") or cid_i) if c_row else cid_i
                if c_base in seen_bases:
                    continue
                deck_ids.append(cid_i)
                seen_ids.add(cid_i)
                seen_bases.add(c_base)
        total_turns = max(1, int(obs.turns_remaining or obs.total_weeks or 10))
        prev_week_before_train = self._last_week
        obs_week_int = int(obs.week or 0)
        if prev_week_before_train is not None and obs_week_int > 0 and obs_week_int < prev_week_before_train:
            self._reserved_drink25_weeks.clear()
        self._battle_initial_turns = total_turns
        self._last_week = obs_week_int
        self._last_turns_remaining = total_turns
        self._last_raw_obs_turns_remaining = total_turns
        self._pending_step_feedback = None
        self._last_trusted_obs_score = 0
        self._last_live_turn_attr = None
        self._neg1_rem_offset_streak = 0
        self._neg1_last_raw_rem = None

        p_idol_id = getattr(tracker, "p_idol_id", None)
        p_row = self.db.get_p_idol_by_id(p_idol_id) if p_idol_id else None
        idol_name = f"[{p_row['title']}] {p_row['idol_name']}" if p_row else "秦谷 美鈴"

        from demo.core.idol_guides import get_default_idol_stats

        dflt_battle_stats = get_default_idol_stats(p_idol_id, db=self.db, high=2600, mid=1900, low=1400)
        obs_stats = obs.idol_stats or {}
        tr_stats = getattr(tracker, "idol_stats", None) or {}
        if max((int(v or 0) for v in obs_stats.values()), default=0) > 300:
            raw_s = obs_stats
        elif max((int(v or 0) for v in tr_stats.values()), default=0) > 300:
            raw_s = tr_stats
        elif obs.scenario_id in ("hif_honsen", "hif"):
            raw_s = dflt_battle_stats
        else:
            raw_s = obs_stats
        clamped_stats = {
            k: min(3200, max(0, int(v or 0)))
            for k, v in raw_s.items()
        } or None

        top_attr = max(
            (
                ("Vo", (clamped_stats or {}).get("vocal", dflt_battle_stats["vocal"])),
                ("Da", (clamped_stats or {}).get("dance", dflt_battle_stats["dance"])),
                ("Vi", (clamped_stats or {}).get("visual", dflt_battle_stats["visual"])),
            ),
            key=lambda kv: kv[1],
        )[0]
        live_mult_pair = _parse_live_turn_multiplier(obs)
        live_top_mult = float(live_mult_pair[1]) if (live_mult_pair and live_mult_pair[0] == top_attr) else None

        train_stamina = int(obs.stamina or 0)
        if train_stamina <= 0 and any(getattr(c, "visual_playable", None) is True for c in (obs.cards or ())):
            train_stamina = max(1, int(getattr(tracker, "stamina", 0) or obs.max_stamina or 44))

        safe_obs_drinks = [
            d for d in (obs.drinks or ())
            if not _is_banned_drink(
                getattr(d, "drink_id", None),
                getattr(d, "name", ""),
                getattr(d, "dsl_summary", ""),
                banned_ids=self.banned_drink_ids,
            )
        ]
        obs_plan_l = str(obs.plan or "").strip().lower()
        init_d25_cnt = sum(
            1
            for d in safe_obs_drinks
            if getattr(d, "playable", True)
            and self._is_exam2_reservable_drink(int(getattr(d, "drink_id", 0) or 0), obs_plan_l)
        )
        self._battle_is_first_exam, self._battle_reserve_drink25_count = self._resolve_battle_drink25_reserve(
            obs.scenario_id,
            obs_week_int,
            total_turns,
            init_d25_cnt,
            remember_week=True,
        )
        if self._battle_reserve_drink25_count > 0 and init_d25_cnt > 0:
            safe_obs_drinks = self._filter_reserved_drink25_list(
                safe_obs_drinks,
                reserve_count=self._battle_reserve_drink25_count,
                get_id=lambda d: int(getattr(d, "drink_id", 0) or 0),
                plan=obs_plan_l,
            )
            logger.info(
                "Reserving %dx Drink #25 (特製ハツボシエキス) for Exam 2 (W%d/%dT, held=%d -> usable=%d).",
                self._battle_reserve_drink25_count,
                obs_week_int,
                total_turns,
                init_d25_cnt,
                max(0, init_d25_cnt - self._battle_reserve_drink25_count),
            )
        card_hooks = getattr(tracker, "card_memory_hooks", None)
        card_custs = getattr(tracker, "card_customizations", None)
        self._card_memory_hooks = {k: dict(v) for k, v in (card_hooks or {}).items() if isinstance(v, dict)}
        self._card_customizations = {k: dict(v) for k, v in (card_custs or {}).items() if isinstance(v, dict)}
        mem_passives = getattr(tracker, "memory_passives", None)
        self._configured_start_buffs = _aggregate_memory_passives(mem_passives)
        self._battle_cfg = build_live_battle_config(
            db=self.db,
            deck_card_ids=deck_ids,
            equipped_p_items=getattr(tracker, "equipped_p_items", None),
            drinks=safe_obs_drinks,
            idol_stats=clamped_stats,
            stamina=train_stamina,
            max_stamina=obs.max_stamina,
            total_turns=total_turns,
            week=int(obs.week or 0),
            buffs=obs.buffs,
            p_idol_id=p_idol_id,
            idol_name=idol_name,
            plan=obs.plan,
            card_memory_hooks=card_hooks,
            card_customizations=card_custs,
            memory_passives=mem_passives,
            stage_name=obs.week_activity or f"Week {obs.week}",
            scenario_id=obs.scenario_id,
            initial_genki=obs.genki,
            live_top_multiplier=live_top_mult,
            skip_start_of_stage_stat_items=True,
        )

        finisher_window = (
            max(1, int(self.cfg.finisher_hold_min_turns_remaining) - 1)
            if self.cfg.prefer_double_effect_before_finisher
            else 0
        )
        eff_ppo_episodes = int(self.cfg.ppo_episodes)
        if total_turns <= 2:
            eff_ppo_episodes = min(eff_ppo_episodes, 256 if total_turns == 1 else 512)
        hooks_sig = tuple(
            sorted((str(k), tuple(sorted(v.items()))) for k, v in (card_hooks or {}).items())
        )
        custs_sig = tuple(
            sorted((str(k), json.dumps(v, sort_keys=True)) for k, v in (card_custs or {}).items())
        )
        ppo_backend = normalize_ppo_backend(self.cfg.ppo_backend)
        backend_cache_tag = "python" if ppo_backend == "python" else "rust_auto"
        cache_key = (
            obs.scenario_id,
            str(obs.plan or "").lower(),
            p_idol_id,
            int(obs.week),
            total_turns,
            tuple(deck_ids),
            hooks_sig,
            custs_sig,
            tuple(it.item_id for it in self._battle_cfg.p_items),
            (
                (
                    self._battle_cfg.initial_good_impression,
                    self._battle_cfg.initial_motivation,
                    self._battle_cfg.initial_good_condition,
                    self._battle_cfg.initial_concentration,
                    self._battle_cfg.initial_full_power_charge,
                    self._battle_cfg.initial_card_score_growth,
                )
                if str(obs.plan or "").strip().lower() == "anomaly"
                else (
                    self._battle_cfg.initial_good_impression,
                    self._battle_cfg.initial_motivation,
                    self._battle_cfg.initial_good_condition,
                    self._battle_cfg.initial_concentration,
                )
            ),
            tuple(d.drink_id for d in self._battle_cfg.drinks),
            tuple(sorted(self._battle_cfg.idol_stats.items())),
            eff_ppo_episodes,
            int(self.cfg.ppo_hidden_dim),
            int(self.cfg.finisher_hold_min_turns_remaining),
            bool(self.cfg.prefer_double_effect_before_finisher),
        )
        mem_cache_key = (*cache_key, backend_cache_tag)
        week_int = int(obs.week or 0)
        week_key = (obs.scenario_id, str(obs.plan or "").lower(), p_idol_id, week_int, backend_cache_tag)
        cached_policy = self._trained_policy_cache.get(mem_cache_key)
        cache_hit: Any = cached_policy is not None
        if cached_policy is None and week_int > 0:
            prev_week = self._week_policy_cache.get(week_key)
            if prev_week is not None:
                prev_turns, prev_deck_ids, prev_codec, prev_encoder, prev_net, prev_summary = prev_week
                prev_set = set(prev_deck_ids)
                overlap = sum(1 for cid in deck_ids if cid in prev_set) / float(max(1, len(deck_ids)))
                cur_drink_ids = {int(d.drink_id) for d in self._battle_cfg.drinks}
                drinks_ok = cur_drink_ids.issubset(set(prev_codec.drink_slots))
                if total_turns <= prev_turns and overlap >= 0.70 and (total_turns < prev_turns or drinks_ok):
                    cached_policy = (prev_codec, prev_encoder, prev_net, prev_summary)
                    cache_hit = "week_retry" if total_turns == prev_turns else "week"
                    logger.info(
                        "Reusing active week policy (W%s, mode=%s, prev_turns=%d -> cur_rem=%d, deckOverlap=%.0f%%) to avoid retrain.",
                        obs.week,
                        cache_hit,
                        prev_turns,
                        total_turns,
                        overlap * 100.0,
                    )

        if cached_policy is not None:
            codec, encoder, net, summary = cached_policy
            if self._pretrain_job is not None:
                self.cancel_pretrain("memory_cache_hit")
        else:
            env = GakumasBattleEnv(
                self._battle_cfg,
                db=self.db,
                score_scale=1_000_000.0,
                finisher_play_max_turns_remaining=finisher_window,
                include_basic_padding=True,
            )
            codec = env.codec
            encoder = env.encoder
            use_early_stop = (
                self.cfg.early_stop_patience > 0
                and self.cfg.early_stop_min_episodes > 0
                and eff_ppo_episodes >= self.cfg.early_stop_min_episodes
            )
            disk_cache_path = _build_policy_disk_cache_path(
                self.cfg.policy_cache_dir,
                cache_key,
                eff_ppo_episodes=eff_ppo_episodes,
                use_early_stop=use_early_stop,
                early_stop_patience=int(self.cfg.early_stop_patience),
                early_stop_min_episodes=int(self.cfg.early_stop_min_episodes),
                ppo_backend=ppo_backend,
            )
            pre_consumed = (
                self._try_consume_pretrain(
                    scenario_id=str(obs.scenario_id or ""),
                    plan=str(obs.plan or "").lower(),
                    p_idol_id=p_idol_id,
                    total_turns=total_turns,
                    deck_ids=deck_ids,
                    hooks_sig=hooks_sig,
                    custs_sig=custs_sig,
                    live_codec=codec,
                    eff_ppo_episodes=eff_ppo_episodes,
                    finisher_window=finisher_window,
                )
                if self._pretrain_job is not None
                else None
            )
            if pre_consumed is not None:
                codec, encoder, net, summary, cache_hit = pre_consumed
            else:
                loaded_net: Optional[PolicyValueNet] = None
                if disk_cache_path is not None and disk_cache_path.is_file():
                    try:
                        cand_net = PolicyValueNet.load_npz(disk_cache_path)
                        if (
                            cand_net.obs_dim == env.obs_dim
                            and cand_net.num_actions == env.num_actions
                            and cand_net.hidden_dim == self.cfg.ppo_hidden_dim
                        ):
                            loaded_net = cand_net
                    except Exception:
                        loaded_net = None

                if loaded_net is not None:
                    net = loaded_net
                    summary = {
                        "episodes_trained": eff_ppo_episodes,
                        "best_val_mean": 0.0,
                        "final_val_mean": 0.0,
                        "disk_cache_hit": True,
                        "backend": "disk_cache",
                        "elapsed_s": 0.0,
                        "fallback_reasons": [],
                    }
                    cache_hit = "disk"
                    if self._pretrain_job is not None:
                        self.cancel_pretrain("disk_cache_hit")
                else:
                    ep_per_upd = min(self.cfg.ppo_episodes_per_update, max(1, eff_ppo_episodes))
                    val_interval = max(2, min(8, max(1, eff_ppo_episodes // max(1, ep_per_upd))))
                    ppo_cfg = MaskablePPOConfig(
                        hidden_dim=self.cfg.ppo_hidden_dim,
                        total_episodes=eff_ppo_episodes,
                        episodes_per_update=ep_per_upd,
                        minibatch_size=256,
                        val_interval_updates=val_interval,
                        val_episodes=min(16, max(4, eff_ppo_episodes // 8)),
                        early_stop_patience=int(self.cfg.early_stop_patience) if use_early_stop else 0,
                        early_stop_min_episodes=int(self.cfg.early_stop_min_episodes) if use_early_stop else 0,
                        seed=self.cfg.seed,
                    )
                    net, summary = _train_ppo_for_backend(env, ppo_cfg, ppo_backend)
                    if disk_cache_path is not None:
                        try:
                            _save_policy_to_disk_cache(net, disk_cache_path)
                        except Exception as cache_err:
                            logger.debug("Failed saving battle policy cache %s: %s", disk_cache_path, cache_err)

            self._trained_policy_cache[mem_cache_key] = (codec, encoder, net, summary)

        if week_int > 0:
            prev_w_entry = self._week_policy_cache.get(week_key)
            if prev_w_entry is None or total_turns >= prev_w_entry[0]:
                self._week_policy_cache[week_key] = (
                    total_turns,
                    tuple(deck_ids),
                    codec,
                    encoder,
                    net,
                    summary,
                )

        self._last_train_cache_hit = cache_hit
        train_backend = str(summary.get("backend", "disk_cache" if cache_hit == "disk" else "python"))
        train_elapsed = float(summary.get("elapsed_s", summary.get("async_pretrain_elapsed_s", 0.0)) or 0.0)
        train_fb = list(summary.get("fallback_reasons") or ())
        fb_note = f", fallback={train_fb}" if train_fb else ""
        backend_disp = (
            "python (forced)"
            if (train_backend == "python" and not train_fb and ppo_backend == "python")
            else train_backend
        )
        self._last_train_backend = train_backend
        self._last_train_summary = dict(summary)
        logger.info(
            "Trained battle PPO+ISMCTS policy (W%s, turns=%d, deckN=%d, p_items=%d, stats=%s, backend=%s, elapsed=%.2fs, eps=%d, bestVal=%.0f, finalVal=%.0f, cacheHit=%s%s).",
            obs.week,
            total_turns,
            len(self._battle_cfg.deck),
            len(self._battle_cfg.p_items),
            self._battle_cfg.idol_stats,
            backend_disp,
            train_elapsed,
            int(summary.get("episodes_trained", eff_ppo_episodes)),
            float(summary.get("best_val_mean", 0.0)),
            float(summary.get("final_val_mean", 0.0)),
            cache_hit,
            fb_note,
        )

        self._codec = codec
        self._encoder = encoder
        self._net = net
        self._ismcts = RustISMCTSAgent(
            codec=self._codec,
            encoder=self._encoder,
            net=self._net,
            cfg=ISMCTSConfig(num_simulations=self.cfg.ismcts_simulations, value_weight=0.35),
            backend=self.cfg.ismcts_backend,
        )
        self._sim = HeadlessBattleSimulator(self._battle_cfg, db=self.db, seed=self.cfg.seed, record_logs=False)
        self._active_signature = (obs.scenario_id, obs.week, total_turns, tuple(deck_ids))

    def _find_or_create_card_instance(self, card: RecognizedCard, taken_uids: set[int]) -> CardInstance:
        assert self._sim is not None
        cid = int(card.card_id)
        row = self.db.get_card_by_id(cid)
        base_id = int(row.get("base_id") or cid) if row else cid

        def _has_unused_mem(inst: CardInstance) -> bool:
            assert self._sim is not None
            return self._sim.has_unused_memory_extra_use(inst) or self._sim.has_unused_memory_exile(inst)

        for prefer_mem in (True, False):
            for pile in (self._sim.hand, self._sim.draw_pile, self._sim.discard_pile, self._sim.exhaust_pile, self._sim.held_pile):
                for idx, inst in enumerate(pile):
                    if inst.uid not in taken_uids and inst.cfg.card_id == cid:
                        if prefer_mem and not _has_unused_mem(inst):
                            continue
                        pile.pop(idx)
                        return inst

        for prefer_mem in (True, False):
            for pile in (self._sim.hand, self._sim.draw_pile, self._sim.discard_pile, self._sim.exhaust_pile, self._sim.held_pile):
                for idx, inst in enumerate(pile):
                    if inst.uid not in taken_uids and inst.cfg.base_id == base_id:
                        if prefer_mem and not _has_unused_mem(inst):
                            continue
                        pile.pop(idx)
                        if row and row.get("upgraded") and not inst.cfg.upgraded:
                            inst.cfg = self._sim._get_card_config_cached(
                                cid,
                                force_initial_hand_override=inst.cfg.force_initial_hand,
                                exiles_trouble_on_play=inst.cfg.exiles_trouble_on_play,
                                free_extra_use_first_play=inst.cfg.free_extra_use_first_play,
                                memory_extra_use_limit=inst.cfg.memory_extra_use_limit,
                                memory_draw_on_play=inst.cfg.memory_draw_on_play,
                                customizations=inst.cfg.customizations,
                                custom_modifiers=inst.cfg.custom_modifiers,
                            )
                        return inst

        # Mid-battle generated card (e.g. #23 眠気) or unseen reward card
        new_uid = self._sim.next_uid
        self._sim.next_uid += 1
        use_legacy = (
            self._battle_cfg is not None
            and self._battle_cfg.p_idol_id in (None, 163)
            and str(self._battle_cfg.plan or "").lower() == "logic"
        )
        cfg_new = _build_card_config_with_hooks(
            self.db,
            cid,
            hooks=self._card_memory_hooks,
            custs=self._card_customizations,
            use_misuzu_legacy=use_legacy,
        ) or _make_card_config(self.db, cid)
        inst = CardInstance(uid=new_uid, cfg=cfg_new)
        if inst.cfg._has_score_action and self._battle_cfg is not None:
            init_g = int(getattr(self._battle_cfg, "initial_card_score_growth", 0) or 0)
            if init_g > 0:
                inst.growth["g.score"] = float(inst.growth.get("g.score", 0.0) or 0.0) + float(init_g)
        self._sim._all_instances[new_uid] = inst
        return inst

    def _sync_sim_to_observation(self, obs: ScreenObservation, legal_actions: Sequence[LegalAction]) -> None:
        assert self._sim is not None and self._battle_initial_turns is not None
        sim = self._sim
        from collections import Counter

        fb = self._pending_step_feedback
        self._pending_step_feedback = None

        raw_obs_rem = max(1, int(obs.turns_remaining or 1))
        self._last_raw_obs_turns_remaining = raw_obs_rem

        obs_card_bases: List[int] = []
        for c in (obs.cards or ()):
            cid_c = int(getattr(c, "card_id", 0) or 0)
            if cid_c > 0:
                crow_c = self.db.get_card_by_id(cid_c)
                obs_card_bases.append(int(crow_c.get("base_id") or cid_c) if crow_c else cid_c)

        # Self-heal if previous play_card on a limit_count=1 card (e.g. #162/#163) failed to fire on device
        # and stayed in hand: roll back phantom double_card_effect_cards / cards_used / premature turn advance.
        if fb is not None and fb.get("action_type") == "play_card" and fb.get("limit_count") == 1 and obs_card_bases:
            b_id_fb = int(fb.get("base_id") or 0)
            seen_base_now = obs_card_bases.count(b_id_fb)
            max_after_exhaust = max(0, int(fb.get("total_base_copies") or 1) - 1)
            unfired_same_turn = (
                not fb.get("has_draw")
                and not fb.get("sim_advanced_turn")
                and seen_base_now >= int(fb.get("pre_base_in_hand") or 1)
            )
            if b_id_fb > 0 and (seen_base_now > max_after_exhaust or unfired_same_turn):
                logger.warning(
                    "Detected unfired limit=1 card #%s still in hand (%d > %d); rolling back phantom sim state (2x %d->%d).",
                    fb.get("card_id"),
                    seen_base_now,
                    max_after_exhaust,
                    sim.double_card_effect_cards,
                    int(fb.get("pre_double", 0)),
                )
                sim.double_card_effect_cards = int(fb.get("pre_double", 0))
                sim.cards_used = int(fb.get("pre_cards_used", sim.cards_used))
                sim.active_cards_used = int(fb.get("pre_active_used", sim.active_cards_used))
                sim.extra_turns_granted = int(fb.get("pre_extra_turns", sim.extra_turns_granted))
                if fb.get("sim_advanced_turn") or fb.get("is_extra_turn"):
                    sim.turn = int(fb.get("pre_turn", sim.turn))
                    sim.turns_elapsed = max(0, sim.turn - 1)
                    sim.turns_remaining = max(1, int(fb.get("pre_rem", sim.turns_remaining)))
                    fb["sim_advanced_turn"] = False
                sim.card_uses_remaining = max(1, int(fb.get("pre_uses", 1)))
                fb = None

        live_rem = raw_obs_rem
        if fb is not None and fb.get("is_extra_turn"):
            cur_bases_et = Counter(obs_card_bases)
            pre_bases_et = Counter(fb.get("pre_hand_bases") or [])
            rem_after_et = Counter(pre_bases_et)
            if fb.get("action_type") == "play_card":
                played_b_et = int(fb.get("base_id") or 0)
                if rem_after_et.get(played_b_et, 0) > 0:
                    rem_after_et[played_b_et] -= 1
                    if rem_after_et[played_b_et] <= 0:
                        rem_after_et.pop(played_b_et, None)
            pre_rem_et = int(fb.get("pre_rem", 0) or 0)
            sim_extra_delta = max(
                1,
                int(getattr(sim, "extra_turns_granted", 0) or 0) - int(fb.get("pre_extra_turns", 0) or 0),
            )
            same_turn_et = bool(rem_after_et & cur_bases_et) or len(rem_after_et) == 0
            if (
                not fb.get("sim_advanced_turn")
                and pre_rem_et > 0
                and raw_obs_rem < pre_rem_et + sim_extra_delta
                and same_turn_et
            ):
                # HUD turns_remaining hasn't refreshed (or '+2'/'+'3 badge fell back to '+1') after playing
                # an extra-turn card/drink on the same turn: trust exact sim extra-turn delta!
                live_rem = pre_rem_et + sim_extra_delta
                obs.turns_remaining = live_rem
            elif (
                fb.get("sim_advanced_turn")
                and pre_rem_et > 0
                and raw_obs_rem < max(1, pre_rem_et + sim_extra_delta - 1)
            ):
                live_rem = max(1, pre_rem_et + sim_extra_delta - 1)
                obs.turns_remaining = live_rem
        if fb is not None and not fb.get("is_extra_turn"):
            cur_bases = Counter(obs_card_bases)
            pre_bases_list = list(fb.get("pre_hand_bases") or [])
            pre_bases = Counter(pre_bases_list)
            rem_after_play = Counter(pre_bases)
            rem_seq_after_play = list(pre_bases_list)
            if fb.get("action_type") == "play_card":
                played_b = int(fb.get("base_id") or 0)
                if rem_after_play.get(played_b, 0) > 0:
                    rem_after_play[played_b] -= 1
                    if rem_after_play[played_b] <= 0:
                        rem_after_play.pop(played_b, None)
                if played_b in rem_seq_after_play:
                    rem_seq_after_play.remove(played_b)

            sim_extra_granted = int(getattr(sim, "extra_turns_granted", 0) or 0)
            unplayed_discarded = bool(rem_after_play - cur_bases)
            fresh_drawn_without_draw_eff = bool((not fb.get("has_draw")) and (cur_bases - rem_after_play))
            if fb.get("sim_advanced_turn"):
                granted_extra_now = sim_extra_granted > int(fb.get("pre_extra_turns", 0) or 0)
                pre_rem_fb = max(1, int(fb.get("pre_rem", raw_obs_rem) or raw_obs_rem))
                cur_mult_pair_fb = _parse_live_turn_multiplier(obs)
                cur_attr_fb = cur_mult_pair_fb[0] if cur_mult_pair_fb is not None else None
                pre_attr_fb = fb.get("pre_turn_attr")
                turn_attr_changed = bool(pre_attr_fb and cur_attr_fb and cur_attr_fb != pre_attr_fb)
                hand_reordered = (
                    (not fb.get("has_draw"))
                    and len(obs_card_bases) >= 2
                    and len(rem_seq_after_play) == len(obs_card_bases)
                    and list(obs_card_bases) != rem_seq_after_play
                )
                obs_gi_fb = obs.buffs.get("goodImpressionTurns") if isinstance(obs.buffs, dict) else None
                pre_gi_fb = int(fb.get("pre_gi", 0) or 0)
                obs_sc_fb = max(0, int(obs.score or 0))
                pre_sc_fb = max(0, int(fb.get("pre_score", 0) or 0))
                obs_g_fb = max(0, int(obs.genki or 0))
                pre_g_fb = max(0, int(fb.get("pre_genki", 0) or 0))
                obs_st_fb = max(0, int(obs.stamina or 0))
                pre_st_fb = max(0, int(fb.get("pre_stamina", 0) or 0))
                pre_raw_rem_fb = fb.get("pre_raw_rem")
                hud_dec_1_fb = bool(
                    raw_obs_rem == pre_rem_fb - 1
                    or (pre_raw_rem_fb is not None and raw_obs_rem == int(pre_raw_rem_fb) - 1)
                )
                # Late-game 3-4 card decks can redraw the exact same unplayed card multiset on the next turn
                # (e.g. playing #23 眠気 from [#772,#23,#153,#399] and redrawing [#153,#399,#772]).
                # Detect true turn boundaries via attribute change, reshuffled hand order, or EOT/SOT HUD ticks
                # when HUD also decremented by 1.
                eot_hud_ticked = bool(
                    hud_dec_1_fb
                    and (
                        hand_reordered
                        or (obs_sc_fb > pre_sc_fb and not fb.get("card_has_score"))
                        or (obs_g_fb > pre_g_fb + 5 and not fb.get("card_has_genki"))
                        or (obs_st_fb > pre_st_fb and not fb.get("card_has_heal"))
                        or (obs_gi_fb is not None and pre_gi_fb > 0 and int(obs_gi_fb) < pre_gi_fb and not fb.get("card_spends_gi"))
                    )
                )
                if fb.get("action_type") == "end_turn":
                    real_turn_advanced = bool(
                        (not obs_card_bases)
                        or (cur_bases != pre_bases)
                        or granted_extra_now
                        or turn_attr_changed
                        or hand_reordered
                        or hud_dec_1_fb
                        or eot_hud_ticked
                    )
                else:
                    real_turn_advanced = bool(
                        unplayed_discarded
                        or fresh_drawn_without_draw_eff
                        or granted_extra_now
                        or turn_attr_changed
                        or eot_hud_ticked
                    )

                if not real_turn_advanced and (
                    raw_obs_rem >= pre_rem_fb
                    or (len(rem_after_play) >= 1 and not unplayed_discarded)
                    or (sim_extra_granted > 0 and 0 < (pre_rem_fb - raw_obs_rem) <= sim_extra_granted)
                ):
                    # Real game is still on the previous turn (e.g. unmodeled +1 card use or missed +N badge);
                    # restore pre-turn counter so we never prematurely decrement turns_remaining!
                    sim.turn = int(fb.get("pre_turn", sim.turn))
                    sim.turns_elapsed = max(0, sim.turn - 1)
                    sim.turns_remaining = pre_rem_fb
                    sim.card_uses_remaining = max(1, int(obs.card_uses_remaining or 1))
                    live_rem = sim.turns_remaining
                    obs.turns_remaining = live_rem
                elif real_turn_advanced and raw_obs_rem > max(1, sim.turns_remaining):
                    # HUD turn OCR is stuck on an earlier turn; trust simulator's decremented turns_remaining
                    live_rem = max(1, sim.turns_remaining)
                    obs.turns_remaining = live_rem
                    self._neg1_rem_offset_streak = 0
                    self._neg1_last_raw_rem = None
                elif (
                    real_turn_advanced
                    and sim_extra_granted > 0
                    and 0 < (max(1, sim.turns_remaining) - raw_obs_rem) <= sim_extra_granted
                ):
                    # Extra-turn "+N" badge was missed or under-read; preserve exact single-turn decrement,
                    # UNLESS 3 consecutive turns show HUD smoothly counting down by 1 strictly at sim.rem - 1
                    # (proving sim itself drifted +1 turn ahead rather than a missed "+N" badge!).
                    if (max(1, sim.turns_remaining) - raw_obs_rem) == 1:
                        if self._neg1_last_raw_rem is not None and raw_obs_rem == self._neg1_last_raw_rem - 1:
                            self._neg1_rem_offset_streak += 1
                        else:
                            self._neg1_rem_offset_streak = 1
                        self._neg1_last_raw_rem = raw_obs_rem
                        if self._neg1_rem_offset_streak >= 3:
                            live_rem = raw_obs_rem
                            obs.turns_remaining = live_rem
                            self._neg1_rem_offset_streak = 0
                            self._neg1_last_raw_rem = None
                        else:
                            live_rem = max(1, sim.turns_remaining)
                            obs.turns_remaining = live_rem
                    else:
                        self._neg1_rem_offset_streak = 0
                        self._neg1_last_raw_rem = None
                        live_rem = max(1, sim.turns_remaining)
                        obs.turns_remaining = live_rem
                elif real_turn_advanced and raw_obs_rem == max(1, sim.turns_remaining):
                    self._neg1_rem_offset_streak = 0
                    self._neg1_last_raw_rem = None
            else:
                if raw_obs_rem > max(1, sim.turns_remaining):
                    has_pending_extra_turn_item = any(
                        it.mode == "stage"
                        and int(getattr(it, "grant_extra_turns", 0) or 0) > 0
                        and (it.max_triggers is None or sim.p_item_trigger_counts.get(it.item_id, 0) < it.max_triggers)
                        for it in (sim.config.p_items or ())
                    )
                    if not (has_pending_extra_turn_item and sim.turns_remaining == 1 and raw_obs_rem <= 2):
                        # Within an active battle without extra-turn cards, turns_remaining can never increase
                        live_rem = max(1, sim.turns_remaining)
                        obs.turns_remaining = live_rem
                elif (
                    fb.get("action_type") == "play_card"
                    and raw_obs_rem <= sim.turns_remaining
                    and sim.turns_remaining > 1
                    and len(rem_after_play) >= 1
                    and not (rem_after_play & cur_bases)
                    and len(obs_card_bases) >= 3
                    and not fb.get("has_draw")
                ):
                    # Sim thought extra uses remained, but all unplayed cards vanished & a fresh hand was drawn:
                    # advance by exactly 1 turn (never drop by 2..3 if '+N' extra-turn badge was under-read!).
                    live_rem = max(1, sim.turns_remaining - 1)
                    obs.turns_remaining = live_rem
                elif (
                    sim_extra_granted > 0
                    and 0 < (max(1, sim.turns_remaining) - raw_obs_rem) <= sim_extra_granted
                ):
                    # Still on the same turn (unplayed cards remain / drink / draw card played), but HUD '+N'
                    # badge was under-read on this frame: preserve sim.turns_remaining & sim.card_uses_remaining!
                    live_rem = max(1, sim.turns_remaining)
                    obs.turns_remaining = live_rem

        if live_rem > sim.turns_remaining:
            extra_t = live_rem - sim.turns_remaining
            top_spec = sim.turn_schedule[-1] if sim.turn_schedule else TurnMultiplierSpec("Vo", 40.0)
            sim.turn_schedule.extend(TurnMultiplierSpec(top_spec.attribute, top_spec.multiplier) for _ in range(extra_t))
        eff_total_turns = self._battle_initial_turns + int(getattr(sim, "extra_turns_granted", 0) or 0)
        if live_rem > eff_total_turns:
            self._battle_initial_turns += live_rem - eff_total_turns
            eff_total_turns = live_rem
        actual_turn = max(1, eff_total_turns - live_rem + 1)
        obs.turn = actual_turn
        is_new_turn = actual_turn != sim.turn
        if is_new_turn:
            if actual_turn > sim.turn:
                enthusiasm_extended = False
                for _ in range(actual_turn - sim.turn):
                    sim.timed_gi_effect_buffs = sim._step_timed_buffs(sim.timed_gi_effect_buffs)
                    sim.timed_gi_gain_buffs = sim._step_timed_buffs(sim.timed_gi_gain_buffs)
                    sim.timed_score_buffs = sim._step_timed_buffs(sim.timed_score_buffs)
                    sim.timed_extra_gi_eot = sim._step_timed_buffs(sim.timed_extra_gi_eot)
                    sim.timed_conc_effect_buffs = sim._step_timed_buffs(sim.timed_conc_effect_buffs)
                    sim.timed_gc_gain_buffs = sim._step_timed_buffs(sim.timed_gc_gain_buffs)
                    sim.timed_gc_addition_buffs = sim._step_timed_buffs(sim.timed_gc_addition_buffs)
                    sim.timed_conc_gain_buffs = sim._step_timed_buffs(sim.timed_conc_gain_buffs)
                    sim.timed_conc_addition_buffs = sim._step_timed_buffs(sim.timed_conc_addition_buffs)
                    sim.timed_mot_addition_buffs = sim._step_timed_buffs(sim.timed_mot_addition_buffs)
                    sim.timed_mot_gain_buffs = sim._step_timed_buffs(sim.timed_mot_gain_buffs)
                    sim.timed_score_debuffs = sim._step_timed_buffs(sim.timed_score_debuffs)
                    sim.timed_enthusiasm_bonus = sim._step_timed_buffs(sim.timed_enthusiasm_bonus)
                    sim.timed_enthusiasm_buff = sim._step_timed_buffs(sim.timed_enthusiasm_buff)
                    sim.timed_fp_charge_buff = sim._step_timed_buffs(sim.timed_fp_charge_buff)
                    sim.timed_fp_effect_buff = sim._step_timed_buffs(sim.timed_fp_effect_buff)
                    sim.timed_strength_effect_buff = sim._step_timed_buffs(sim.timed_strength_effect_buff)
                    if getattr(sim, "_is_anomaly_plan", False) and getattr(sim, "timed_buff_cost_increase", None):
                        sim.timed_buff_cost_increase = sim._step_timed_buffs(sim.timed_buff_cost_increase)
                        sim.buffs["doubleBuffCostTurns"] = sum(
                            int(v) for v, _t, _f in sim.timed_buff_cost_increase
                        )
                    if sim.enthusiasm_extension_turns > 0:
                        sim.enthusiasm_extension_turns -= 1
                        enthusiasm_extended = True
                    else:
                        sim.enthusiasm = 0
                        sim._enthusiasm_active_turn = -1
                        enthusiasm_extended = False
                    # Step trigger ttl/delay when real game advanced a turn without sim.end_turn() running,
                    # and consume already-realized unconditional startOfTurn/afterStartOfTurn/turn triggers
                    # (e.g. #771/#772 genki+2 & delay:3 burst, #516/#517 ticks, #399 drawCard) whose effects
                    # are already reflected in the new live HUD/hand so they don't double-fire later.
                    surviving_tr = []
                    for tr in sim.triggers:
                        if tr.ttl is not None and tr.ttl != -1:
                            tr.ttl -= 1
                        if tr.delay is not None and tr.delay != -1:
                            tr.delay -= 1
                        if (
                            tr.phase in ("startOfTurn", "afterStartOfTurn", "turn")
                            and not tr.conditions
                            and (tr.delay is None or tr.delay < 0)
                            and (tr.limit is None or tr.triggers_count < tr.limit)
                        ):
                            tr.triggers_count += 1
                        if tr.limit is not None and tr.triggers_count >= tr.limit:
                            continue
                        if tr.ttl is not None and tr.ttl < 0:
                            continue
                        surviving_tr.append(tr)
                    sim.triggers = surviving_tr
                if enthusiasm_extended:
                    sim._enthusiasm_active_turn = actual_turn
            sim.turn_cards_used = 0
            sim.fresh_turn_stat_buffs.clear()
        sim.in_unfresh_phase = False
        sim.turn = actual_turn
        sim.turns_elapsed = max(0, actual_turn - 1)
        sim.turns_remaining = live_rem
        if sim.config is not None and any(
            it.mode == "stage" and bool(getattr(it, "after_start_of_stage_metamorphosis", False))
            for it in (sim.config.p_items or ())
        ):
            half_t = max(1, int(sim.config.total_turns or self._battle_initial_turns or 12) // 2)
            sim.metamorphosis = (
                "metamorphosisPerformance"
                if sim.turns_elapsed >= half_t
                else "metamorphosisPreparation"
            )
        sim.stamina = max(0, int(obs.stamina))
        sim.max_stamina = max(1, int(obs.max_stamina))
        live_g = max(0, int(obs.genki))
        last_zeroed_genki = bool(fb and fb.get("zeroes_genki"))
        is_genki_ocr_truncation = (
            (not last_zeroed_genki)
            and sim.genki >= 20
            and live_g < sim.genki
            and (
                live_g == 0
                or live_g < min(sim.genki - 45, int(sim.genki * 0.65))
                or (live_g > 0 and str(sim.genki).startswith(str(live_g)) and live_g < min(sim.genki - 8, int(sim.genki * 0.65)))
            )
        )
        if is_genki_ocr_truncation:
            logger.warning(
                "Ignoring implausible genki OCR drop %d (sim=%d, T%d).",
                live_g,
                sim.genki,
                sim.turn,
            )
        else:
            if live_g < sim.genki:
                sim.consumed_genki += sim.genki - live_g
            sim.genki = live_g
        obs_sc = max(0, int(obs.score or 0))
        if obs_sc > 0:
            base_trusted = max(0, int(self._last_trusted_obs_score or 0))
            in_late_finisher = (
                sim.turns_remaining <= 2
                or getattr(sim, "double_card_effect_cards", 0) > 0
            )
            max_plausible = max(
                base_trusted * (12 if in_late_finisher else 4) + (300_000 if in_late_finisher else 150_000),
                1_500_000 if in_late_finisher else (350_000 if sim.turn <= 4 else 600_000),
            )
            if obs_sc <= max_plausible:
                if obs_sc >= self._last_trusted_obs_score:
                    self._last_trusted_obs_score = obs_sc
                    sim.score = obs_sc
            else:
                logger.warning(
                    "Ignoring implausible battle score OCR spike %d (sim=%d, last_trusted=%d, T%d).",
                    obs_sc,
                    sim.score,
                    self._last_trusted_obs_score,
                    sim.turn,
                )
        if is_new_turn:
            sim.card_uses_remaining = max(1, int(obs.card_uses_remaining or 1))
        else:
            sim.card_uses_remaining = max(1, sim.card_uses_remaining, int(obs.card_uses_remaining or 1))
        live_mult_pair = _parse_live_turn_multiplier(obs)
        if live_mult_pair is not None and sim.turn >= 1:
            self._last_live_turn_attr = live_mult_pair[0]
            while len(sim.turn_schedule) < sim.turn:
                tail_spec = (
                    sim.turn_schedule[-1]
                    if sim.turn_schedule
                    else TurnMultiplierSpec(live_mult_pair[0], live_mult_pair[1])
                )
                sim.turn_schedule.append(TurnMultiplierSpec(tail_spec.attribute, tail_spec.multiplier))
            sim.turn_schedule[sim.turn - 1] = TurnMultiplierSpec(live_mult_pair[0], live_mult_pair[1])
        self._last_turns_remaining = live_rem

        has_grey_mot_card = False
        has_grey_conc_card = False
        has_grey_gc_card = False
        for c in (obs.cards or ()):
            if getattr(c, "visual_playable", None) is False and int(getattr(c, "card_id", 0) or 0) > 0:
                crow = self.db.get_card_by_id(int(c.card_id))
                if crow:
                    c_cost_s = str(crow.get("dsl_cost") or "")
                    c_cond_s = str(crow.get("dsl_conditions") or "")
                    if "motivation-=" in c_cost_s:
                        has_grey_mot_card = True
                    if "concentration-=" in c_cost_s:
                        has_grey_conc_card = True
                    if "goodConditionTurns-=" in c_cost_s or "goodConditionTurns>=" in c_cond_s:
                        has_grey_gc_card = True

        prev_sim_stance = sim.stance
        prev_sim_fp = int(sim.buffs.get("fullPowerCharge", 0) or 0)

        for k in (
            "goodImpressionTurns",
            "motivation",
            "goodConditionTurns",
            "perfectConditionTurns",
            "concentration",
            "halfCostTurns",
            "doubleCostTurns",
            "nullifyDebuff",
            "fullPowerCharge",
            "lockStanceTurns",
        ):
            if k in obs.buffs and obs.buffs[k] is not None:
                obs_val = max(0, int(obs.buffs[k]))
                prev_val = int(sim.buffs.get(k, 0) or 0)
                if (
                    k in ("goodConditionTurns", "perfectConditionTurns", "concentration", "goodImpressionTurns", "motivation")
                    and prev_val >= 3
                    and obs_val > max(prev_val * 2 + 30, prev_val + 60)
                ):
                    # Block 1-frame transient OCR spikes, but accept after 2 consecutive consistent readings
                    # so a mid-battle resync can never stay permanently locked out of real high buffs (e.g. mot=140+).
                    pend_val, pend_cnt = self._pending_buff_spikes.get(k, (-1, 0))
                    if pend_val >= 0 and abs(obs_val - pend_val) <= max(20, int(pend_val * 0.25)):
                        pend_cnt += 1
                    else:
                        pend_cnt = 1
                    if pend_cnt < 2:
                        self._pending_buff_spikes[k] = (obs_val, pend_cnt)
                        logger.warning(
                            "Ignoring implausible %s OCR spike %d (prev=%d, T%d).",
                            k,
                            obs_val,
                            prev_val,
                            sim.turn,
                        )
                        continue
                    self._pending_buff_spikes.pop(k, None)
                else:
                    self._pending_buff_spikes.pop(k, None)
                if k == "goodImpressionTurns" and prev_val >= 3 and obs_val < prev_val - 2:
                    # GI decays by at most 1 per turn; guard against 12 -> 1 or 109 -> 1 OCR truncation
                    continue
                if k == "motivation" and (not has_grey_mot_card) and prev_val >= 4 and obs_val < prev_val - 4:
                    # Single-digit OCR truncation (e.g. 14 -> 1) should not overwrite higher tracked buff value
                    continue
                if k == "concentration" and (not has_grey_conc_card) and prev_val >= 4 and obs_val < prev_val - 4:
                    continue
                if k == "goodConditionTurns" and (not has_grey_gc_card) and prev_val >= 3 and obs_val < prev_val - 2:
                    continue
                sim.buffs[k] = obs_val

        if "enthusiasm" in obs.buffs and obs.buffs["enthusiasm"] is not None:
            sim.enthusiasm = max(0, int(obs.buffs["enthusiasm"]))
            sim._enthusiasm_active_turn = actual_turn if sim.enthusiasm > 0 else -1
        elif (
            (is_new_turn or sim.turn_cards_used == 0)
            and int(getattr(sim, "enthusiasm_extension_turns", 0) or 0) <= 0
            and int(getattr(sim, "_enthusiasm_active_turn", -1) or -1) != actual_turn
        ):
            sim.enthusiasm = 0
            sim._enthusiasm_active_turn = -1
        raw_obs_stance = getattr(obs, "stance", None) or obs.buffs.get("stance")
        if isinstance(raw_obs_stance, str) and raw_obs_stance in KNOWN_STANCE_NAMES:
            if sim._stance_family(raw_obs_stance) != sim._stance_family(prev_sim_stance) and raw_obs_stance != "none":
                new_fam = sim._stance_family(raw_obs_stance)
                if new_fam == "preservation":
                    sim.preservation_times += 1
                elif new_fam == "strength":
                    sim.strength_times += 1
                elif new_fam == "fullPower":
                    sim.full_power_times += 1
            sim.stance = raw_obs_stance
        cur_sim_fp = int(sim.buffs.get("fullPowerCharge", 0) or 0)
        expected_sim_fp = (
            max(0, prev_sim_fp - 10)
            if (prev_sim_stance != "fullPower" and sim.stance == "fullPower")
            else prev_sim_fp
        )
        if cur_sim_fp > expected_sim_fp:
            sim.cumulative_full_power_charge += cur_sim_fp - expected_sim_fp
        sim.cumulative_full_power_charge = max(
            int(sim.cumulative_full_power_charge or 0),
            int(sim.full_power_times or 0) * 10 + cur_sim_fp,
        )
        obs_held_cnt = getattr(obs, "held_count", None)
        if obs_held_cnt is not None and int(obs_held_cnt) == 0 and sim.held_pile:
            # Live HUD confirms '保留0/2': return any stale speculative held cards back to discard/draw
            sim.discard_pile.extend(sim.held_pile)
            sim.held_pile.clear()

        if (
            actual_turn == 1
            and sim.cards_used == 0
            and len(sim.drinks_used_log) == 0
            and self._configured_start_buffs
        ):
            for bk in (
                "goodImpressionTurns",
                "motivation",
                "goodConditionTurns",
                "concentration",
                "fullPowerCharge",
            ):
                floor_v = int(self._configured_start_buffs.get(bk, 0) or 0)
                if floor_v > 0 and int(sim.buffs.get(bk, 0) or 0) < floor_v:
                    sim.buffs[bk] = floor_v
            floor_g = int(self._configured_start_buffs.get("genki", 0) or 0)
            if floor_g > 0 and sim.genki < floor_g:
                sim.genki = floor_g

        obs_p_rem = getattr(obs, "p_item_remaining_counts", None) or {}
        if obs_p_rem and sim.config is not None:
            stage_gc_item = None
            stage_mot_item = None
            stage_mental_conc_item = None
            if 0 in obs_p_rem:
                rem_cnt = int(obs_p_rem[0])
                stage_gc_item = next(
                    (
                        it for it in (sim.config.p_items or ())
                        if it.mode == "stage"
                        and (
                            int(getattr(it, "trigger_every_n_gc_cards", 0) or 0) > 0
                            or it.item_id in (9139, 424, 425)
                        )
                    ),
                    None,
                )
                if stage_gc_item is not None:
                    n_req = int(getattr(stage_gc_item, "trigger_every_n_gc_cards", 0) or 4)
                    if 1 <= rem_cnt <= n_req:
                        iid = int(stage_gc_item.item_id)
                        cur_c = int(sim.card_effect_counters.get(-iid, sim.p_item_sense_gc_counters.get(iid, 0)) or 0)
                        synced_c = (cur_c // n_req) * n_req + (n_req - rem_cnt)
                        sim.p_item_sense_gc_counters[iid] = synced_c
                        if -iid in sim.card_effect_counters or iid in (9139, 424, 425):
                            sim.card_effect_counters[-iid] = synced_c
                stage_mot_item = next(
                    (
                        it for it in (sim.config.p_items or ())
                        if it.mode == "stage" and int(getattr(it, "trigger_every_n_direct_mot", 0) or 0) > 0
                    ),
                    None,
                )
                if stage_mot_item is not None:
                    n_req_m = int(stage_mot_item.trigger_every_n_direct_mot)
                    if 1 <= rem_cnt <= n_req_m:
                        cur_m = int(sim.p_item_mot_counters.get(stage_mot_item.item_id, 0) or 0)
                        sim.p_item_mot_counters[stage_mot_item.item_id] = (cur_m // n_req_m) * n_req_m + (n_req_m - rem_cnt)
                stage_mental_conc_item = next(
                    (
                        it for it in (sim.config.p_items or ())
                        if it.mode == "stage" and int(getattr(it, "trigger_every_n_mental_cards", 0) or 0) > 0
                    ),
                    None,
                )
                if stage_mental_conc_item is not None:
                    n_req_mc = int(stage_mental_conc_item.trigger_every_n_mental_cards)
                    if 1 <= rem_cnt <= n_req_mc:
                        cur_mc = int(sim.p_item_mental_conc_counters.get(stage_mental_conc_item.item_id, 0) or 0)
                        sim.p_item_mental_conc_counters[stage_mental_conc_item.item_id] = (cur_mc // n_req_mc) * n_req_mc + (n_req_mc - rem_cnt)

            # Generic DSL P-item HUD counter / remaining-limit synchronization (all Logic & Sense DSL P-items)
            handled_legacy_ids = {
                int(it.item_id)
                for it in (stage_gc_item, stage_mot_item, stage_mental_conc_item)
                if it is not None
            }
            stage_dsl_items = [
                it for it in (sim.config.p_items or ())
                if it.mode == "stage" and bool(getattr(it, "dsl_effects", ""))
            ]
            # Primary pIdol stage item corresponds to HUD slot 0; other slots map by order if present.
            primary_dsl_item = next(
                (it for it in stage_dsl_items if str(getattr(it, "source_type", "")) == "pIdol"),
                stage_dsl_items[0] if stage_dsl_items else None,
            )
            slot_items_to_sync: List[Tuple[int, Any]] = []
            if primary_dsl_item is not None:
                slot_items_to_sync.append((0, primary_dsl_item))
            extra_idx = 1
            for it in stage_dsl_items:
                if primary_dsl_item is not None and it is primary_dsl_item:
                    continue
                slot_items_to_sync.append((extra_idx, it))
                extra_idx += 1

            for slot_idx, dsl_it in slot_items_to_sync:
                if slot_idx not in obs_p_rem:
                    continue
                iid = int(dsl_it.item_id)
                if iid in handled_legacy_ids:
                    continue
                s_rem = int(obs_p_rem[slot_idx])
                dsl_txt_it = str(getattr(dsl_it, "dsl_effects", "") or "")
                own_trigs = [
                    tr for tr in sim.triggers
                    if tr.owner_uid == -iid and tr.delay is None
                ]
                m_ec = re.search(r"\beffectCounter\s*%\s*(\d+)\s*==\s*(\d+)", dsl_txt_it)
                if m_ec is not None:
                    period = int(m_ec.group(1))
                    if period > 0 and 1 <= s_rem <= period:
                        for tr in own_trigs:
                            ckey = sim._trig_counter_key(tr)
                            cur_c = int(sim.card_effect_counters.get(ckey, 0) or 0)
                            sim.card_effect_counters[ckey] = (cur_c // period) * period + (period - s_rem)
                else:
                    lim_trigs = [
                        tr for tr in own_trigs
                        if tr.limit is not None and tr.p_item_id == iid
                    ]
                    if len(lim_trigs) == 1:
                        tr0 = lim_trigs[0]
                        lim_v = int(tr0.limit)
                        if 0 <= s_rem <= lim_v:
                            synced_used = lim_v - s_rem
                            tr0.triggers_count = synced_used
                            sim.p_item_trigger_counts[iid] = synced_used

        # Strictly conserve existing CardInstances while matching live hand to obs.cards
        if obs.cards:
            taken_uids: set[int] = set()
            new_hand: List[CardInstance] = []
            for card in obs.cards:
                inst = self._find_or_create_card_instance(card, taken_uids)
                taken_uids.add(inst.uid)
                new_hand.append(inst)
            leftovers = [c for c in sim.hand if c.uid not in taken_uids]
            if leftovers:
                # When sim speculatively drew a fresh hand (Turn 1 init or sim.end_turn() in notify_action_executed),
                # unmatched speculative cards belong back in draw_pile rather than discard_pile so drawCard(N)
                # rollouts preserve exact draw_pile vs discard_pile partitioning!
                if (actual_turn == 1 and sim.turns_elapsed == 0) or bool(fb and fb.get("sim_advanced_turn")):
                    sim.draw_pile.extend(leftovers)
                else:
                    sim.discard_pile.extend(leftovers)
            sim.hand = new_hand

            # Live UI playability reconciliation: if HUD marks a card playable, guarantee sim buff prerequisites match
            for card, inst in zip(obs.cards, sim.hand):
                if getattr(card, "playable", True) and not sim.can_play_card(inst):
                    cost_var, eff_amt = sim._effective_cost(inst.cfg, owner=inst)
                    vis_play = getattr(card, "visual_playable", None)
                    if cost_var not in ("cost", "stamina") and int(sim.buffs.get(cost_var, 0) or 0) < eff_amt:
                        if cost_var in ("motivation", "concentration", "goodConditionTurns", "fullPowerCharge") and vis_play is not True:
                            continue
                        sim.buffs[cost_var] = int(eff_amt)
                        if cost_var == "fullPowerCharge":
                            sim.cumulative_full_power_charge = max(
                                int(sim.cumulative_full_power_charge or 0),
                                int(sim.full_power_times or 0) * 10 + int(eff_amt),
                            )
                    elif (
                        vis_play is True
                        and cost_var in ("cost", "stamina")
                        and int(obs.stamina or 0) <= 0
                        and (sim.stamina + (sim.genki if cost_var == "cost" else 0)) < eff_amt
                    ):
                        sim.stamina = max(sim.stamina, int(eff_amt))
                    row = self.db.get_card_by_id(inst.cfg.card_id)
                    if row:
                        cond_txt = (
                            f"{row.get('dsl_conditions', '')} "
                            f"{row.get('dsl_actions', '')} "
                            f"{row.get('dsl_effects', '')}"
                        )
                        for bk, req_s in re.findall(
                            r"(goodImpressionTurns|motivation|goodConditionTurns|concentration)\s*>=\s*(\d+)",
                            cond_txt,
                        ):
                            if bk in ("goodConditionTurns", "concentration") and vis_play is not True:
                                continue
                            if int(sim.buffs.get(bk, 0) or 0) < int(req_s):
                                sim.buffs[bk] = int(req_s)
                        if vis_play is True:
                            dsl_cond_only = str(row.get("dsl_conditions") or "")
                            if dsl_cond_only:
                                for ak, req_s in re.findall(
                                    r"(fullPowerCharge|cumulativeFullPowerCharge|fullPowerTimes|preservationTimes|stanceChangedTimes)\s*>=\s*(\d+)",
                                    dsl_cond_only,
                                ):
                                    req_v = int(req_s)
                                    if ak == "fullPowerCharge":
                                        if int(sim.buffs.get("fullPowerCharge", 0) or 0) < req_v:
                                            sim.buffs["fullPowerCharge"] = req_v
                                            sim.cumulative_full_power_charge = max(
                                                int(sim.cumulative_full_power_charge or 0),
                                                int(sim.full_power_times or 0) * 10 + req_v,
                                            )
                                    elif ak == "cumulativeFullPowerCharge":
                                        if int(sim.cumulative_full_power_charge or 0) < req_v:
                                            sim.cumulative_full_power_charge = req_v
                                    elif ak == "fullPowerTimes":
                                        if int(sim.full_power_times or 0) < req_v:
                                            sim.full_power_times = req_v
                                            sim.cumulative_full_power_charge = max(
                                                int(sim.cumulative_full_power_charge or 0),
                                                sim.full_power_times * 10 + int(sim.buffs.get("fullPowerCharge", 0) or 0),
                                            )
                                    elif ak == "preservationTimes":
                                        if int(sim.preservation_times or 0) < req_v:
                                            sim.preservation_times = req_v
                                    elif ak == "stanceChangedTimes":
                                        if sim.stance_changed_times < req_v:
                                            deficit = req_v - sim.stance_changed_times
                                            if sim.stance in ("strength", "strength2"):
                                                sim.strength_times += deficit
                                            else:
                                                sim.preservation_times += deficit
                                if raw_obs_stance in (None, "none"):
                                    if "isFullPower" in dsl_cond_only and sim.stance != "fullPower":
                                        sim.stance = "fullPower"
                                        sim.full_power_times = max(1, int(sim.full_power_times or 0))
                                    elif "stance==strength2" in dsl_cond_only and sim.stance != "strength2":
                                        sim.stance = "strength2"
                                        sim.strength_times = max(1, int(sim.strength_times or 0))
                                    elif "isPreservation" in dsl_cond_only and sim.stance not in ("preservation", "preservation2", "leisure"):
                                        sim.stance = "preservation"
                                        sim.preservation_times = max(1, int(sim.preservation_times or 0))
                                    elif "isStrength" in dsl_cond_only and sim.stance not in ("strength", "strength2"):
                                        sim.stance = "strength"
                                        sim.strength_times = max(1, int(sim.strength_times or 0))
                                    elif "stance!=none" in dsl_cond_only and sim.stance == "none":
                                        sim.stance = "preservation"
                                        sim.preservation_times = max(1, int(sim.preservation_times or 0))
                    if (
                        vis_play is True
                        and getattr(sim, "_is_anomaly_plan", False)
                        and int(obs.stamina or 0) > 1
                        and not sim.can_play_card(inst)
                    ):
                        c_var_chk, eff_chk, _ = sim._effective_cost_with_nullify(
                            inst.cfg, owner=inst, ignore_nullify=True
                        )
                        if c_var_chk in ("cost", "stamina"):
                            avail_hp = (sim.genki + sim.stamina) if c_var_chk == "cost" else sim.stamina
                            if eff_chk > avail_hp:
                                g_key = "g.cost" if c_var_chk == "cost" else "g.staminaCost"
                                mult_st = max(0.25, float(sim._stance_cost_multiplier() or 1.0))
                                for _ in range(3):
                                    _, eff_now, _ = sim._effective_cost_with_nullify(
                                        inst.cfg, owner=inst, ignore_nullify=True
                                    )
                                    if eff_now <= avail_hp:
                                        break
                                    bump = max(1, int(math.ceil(float(eff_now - avail_hp) / mult_st)))
                                    inst.growth[g_key] = float(inst.growth.get(g_key, 0.0) or 0.0) + float(bump)
        elif not any(a.action_type == "play_card" for a in legal_actions):
            if sim.hand:
                sim.discard_pile.extend(sim.hand)
                sim.hand = []

        # Sync available drinks from live HUD
        live_drinks: List[DrinkConfig] = []
        for d in obs.drinks or ():
            if not getattr(d, "playable", True):
                continue
            if _is_banned_drink(
                getattr(d, "drink_id", None),
                getattr(d, "name", ""),
                getattr(d, "dsl_summary", ""),
                banned_ids=self.banned_drink_ids,
            ):
                continue
            did = int(d.drink_id)
            if did > 0 and self.db.get_drink_by_id(did) is not None:
                live_drinks.append(_make_drink_config(self.db, did))
        if self._battle_is_first_exam and self.cfg.reserve_drink25_for_second_exam:
            eff_sync_plan = str(
                (self._battle_cfg.plan if self._battle_cfg is not None else None) or obs.plan or ""
            ).strip().lower()
            cur_d25_cnt = sum(
                1 for dr in live_drinks if self._is_exam2_reservable_drink(dr.drink_id, eff_sync_plan)
            )
            min_held = max(2, int(self.cfg.reserve_drink25_min_held or 2))
            keep_cnt = max(0, int(self.cfg.reserve_drink25_keep_count or 1))
            if cur_d25_cnt >= min_held and self._battle_reserve_drink25_count < keep_cnt:
                self._battle_reserve_drink25_count = keep_cnt
                if int(obs.week or 0) > 0:
                    self._reserved_drink25_weeks.add(int(obs.week or 0))
                logger.info(
                    "Activated Exam 2 Drink reservation mid-battle (W%s, plan=%s, held=%d -> keep=%d).",
                    obs.week,
                    eff_sync_plan,
                    cur_d25_cnt,
                    keep_cnt,
                )
            if self._battle_reserve_drink25_count > 0 and cur_d25_cnt > 0:
                live_drinks = self._filter_reserved_drink25_list(
                    live_drinks,
                    reserve_count=self._battle_reserve_drink25_count,
                    get_id=lambda dr: dr.drink_id,
                    plan=eff_sync_plan,
                )
        sim.available_drinks = live_drinks
        if self._active_tracker is not None and hasattr(self._active_tracker, "sync_from_battle_simulator"):
            self._active_tracker.sync_from_battle_simulator(sim)

    @staticmethod
    def _play_card_dup_priority(act: LegalAction) -> Tuple[int, int, int, int]:
        p = act.payload or {}
        cust_cnt = int(p.get("customization_count") or (1 if p.get("customized") else 0))
        return (
            cust_cnt,
            1 if p.get("customized") else 0,
            1 if int(p.get("memory_extra_use_remaining") or 0) > 0 else 0,
            1 if p.get("upgraded") else 0,
        )

    def _map_legal_actions_to_canonical(
        self, legal_actions: Sequence[LegalAction]
    ) -> Dict[int, LegalAction]:
        assert self._sim is not None and self._codec is not None
        aid_to_action: Dict[int, LegalAction] = {}
        ordered_acts = sorted(
            legal_actions,
            key=lambda a: self._play_card_dup_priority(a) if a.action_type == "play_card" else (0, 0, 0, 0),
            reverse=True,
        )
        for act in ordered_acts:
            if act.action_type == "play_card":
                cid = int((act.payload or {}).get("card_id") or 0)
                matched_inst = next((inst for inst in self._sim.hand if inst.cfg.card_id == cid), None)
                if matched_inst is None:
                    matched_inst = next((inst for inst in self._sim.hand if inst.cfg.base_id == cid), None)
                if matched_inst is not None:
                    aid = self._codec.card_slot_index(matched_inst.cfg)
                    if aid >= 0:
                        aid_to_action.setdefault(aid, act)
                elif cid in self._codec.card_id_to_fallback_action:
                    aid = self._codec.card_id_to_fallback_action[cid]
                    aid_to_action.setdefault(aid, act)
            elif act.action_type == "use_drink":
                did = int((act.payload or {}).get("drink_id") or 0)
                if _is_banned_drink(
                    did,
                    str((act.payload or {}).get("name") or ""),
                    str(act.description or ""),
                    banned_ids=self.banned_drink_ids,
                ):
                    continue
                dr_cfg_map = next(
                    (d for d in self._sim.available_drinks if d.drink_id == did),
                    None,
                )
                if (
                    self._is_exam2_reservable_drink(
                        did,
                        self._battle_cfg.plan if self._battle_cfg is not None else "",
                    )
                    and self._battle_is_first_exam
                    and self._battle_reserve_drink25_count > 0
                    and dr_cfg_map is None
                ):
                    continue
                if dr_cfg_map is not None and not self._sim.can_use_drink(dr_cfg_map):
                    continue
                aid = self._codec.drink_id_to_action.get(did)
                if aid is not None:
                    aid_to_action.setdefault(aid, act)
            elif act.action_type == "end_turn":
                aid_to_action.setdefault(self._codec.end_turn_action_id, act)
        return aid_to_action

    def _is_non_l_active_card_id(self, card_id: int) -> bool:
        """Return True if `card_id` resolves to a non-L-rarity Active skill card."""
        if int(card_id or 0) <= 0:
            return False
        crow = self.db.get_card_by_id(int(card_id))
        return bool(
            crow
            and str(crow.get("type") or "").lower() == "active"
            and str(crow.get("rarity") or "").upper() != "L"
        )

    def _is_late_scaling_finisher_card(self, card_id: int) -> bool:
        """Return True for limit=1 finishers whose score scales with total cardsUsed (e.g. #813/#814)."""
        if int(card_id or 0) <= 0:
            return False
        crow = self.db.get_card_by_id(int(card_id))
        if not crow:
            return False
        base_id = int(crow.get("base_id") or card_id)
        return crow.get("limit_count") == 1 and (
            base_id == 813 or "cardsUsed" in str(crow.get("dsl_actions") or "")
        )

    def _is_resource_zeroing_finisher_card(self, card_id: int, *, plan: Optional[str] = None) -> bool:
        """Return True for limit=1 finishers that scale on a stat and zero it out (Sense #618/#619, Logic #152/#153)."""
        if int(card_id or 0) <= 0:
            return False
        eff_plan = str(
            plan if plan is not None else (self._battle_cfg.plan if self._battle_cfg is not None else "")
        ).strip().lower()
        crow = self.db.get_card_by_id(int(card_id))
        if not crow:
            if eff_plan == "sense":
                return int(card_id) in (618, 619)
            if eff_plan == "logic":
                return int(card_id) in (152, 153)
            if eff_plan == "anomaly":
                return int(card_id) == 787
            return int(card_id) in (618, 619, 152, 153, 787)
        base_id = int(crow.get("base_id") or card_id)
        dsl = str(crow.get("dsl_actions") or "")
        if eff_plan == "sense":
            if base_id == 618:
                return True
            if crow.get("limit_count") != 1 or "score+=" not in dsl:
                return False
            return bool(re.search(r"\b(goodConditionTurns|concentration)\s*=\s*0\b", dsl))
        if eff_plan == "logic":
            if base_id == 152:
                return True
            if crow.get("limit_count") != 1 or "score+=" not in dsl:
                return False
            return bool(re.search(r"\b(genki|goodImpressionTurns)\s*=\s*0\b", dsl))
        if eff_plan == "anomaly":
            return base_id == 787 or "fixedStamina-=maxStamina" in dsl
        if base_id in (618, 152, 787):
            return True
        if crow.get("limit_count") != 1 or "score+=" not in dsl:
            return False
        return bool(
            re.search(r"\b(goodConditionTurns|genki|goodImpressionTurns|concentration)\s*=\s*0\b", dsl)
        )

    def _is_double_effect_enabler_card(self, card_id: int) -> bool:
        """Return True for unconditional untimed double-effect enablers (e.g. #162/#163),
        excluding 1-turn active-only trigger cards like #308/#309 入道雲と、きみ(+)."""
        if int(card_id or 0) <= 0:
            return False
        crow = self.db.get_card_by_id(int(card_id))
        if not crow:
            return False
        base_id = int(crow.get("base_id") or card_id)
        if base_id == 162:
            return True
        if base_id == 308:
            return False
        dsl = str(crow.get("dsl_actions") or "")
        top_part = re.split(r"\bat\s*:", re.sub(r"\{[^}]*\}", "", dsl), maxsplit=1)[0]
        return "doubleCardEffectCards+=" in top_part

    def _has_active_turn_skip_trigger(self) -> bool:
        """Return True when sim has an active non-exhausted `turnSkipped` trigger (e.g. #723) with >=2 turns left."""
        sim = self._sim
        if sim is None or int(getattr(sim, "turns_remaining", 0) or 0) < 2:
            return False
        return any(
            tr.phase == "turnSkipped"
            and (tr.limit is None or tr.triggers_count < tr.limit)
            and (tr.ttl is None or tr.ttl >= 0)
            and (tr.delay is None or tr.delay < 0)
            for tr in (getattr(sim, "triggers", None) or ())
        )

    @staticmethod
    def _is_kimegao_burst_card_id(card_id: int) -> bool:
        """Return True for #777/#778 びしっとキメ顔(+)."""
        return int(card_id or 0) in (777, 778)

    def _is_senobi_delayed_burst_card_id(self, card_id: int) -> bool:
        """Return True for #771/#772 せのびの魔法(+)."""
        cid_i = int(card_id or 0)
        if cid_i in (771, 772):
            return True
        if cid_i > 0:
            crow = self.db.get_card_by_id(cid_i)
            if crow and int(crow.get("base_id") or cid_i) == 771:
                return True
        return False

    def _is_basic_filler_card_id(self, card_id: int) -> bool:
        """Return True for N-rarity basic padding cards (e.g. #652 アイコンタクトの基本 injected by #429)."""
        cid_i = int(card_id or 0)
        if cid_i <= 0 or cid_i == 23:
            return False
        crow = self.db.get_card_by_id(cid_i)
        if not crow:
            return False
        rarity = str(crow.get("rarity") or "").upper()
        name = str(crow.get("name") or "")
        return rarity == "N" or ("基本" in name and rarity in ("", "N"))

    def _is_active_retrigger_drink(self, drink_id: int) -> bool:
        """Return True if drink grants a same-turn Active-only card effect retrigger (e.g. #25 特製ハツボシエキス)."""
        if int(drink_id or 0) == 25:
            return True
        if int(drink_id or 0) > 0:
            drow = self.db.get_drink_by_id(int(drink_id))
            if drow and "doublecardeffectcards" in str(drow.get("dsl_actions") or "").lower():
                return True
        return False

    def _is_timed_score_buff_card_id(self, card_id: int) -> bool:
        """Return True for cards granting timed `setScoreBuff` burst (e.g. #775/#776 話題沸騰)."""
        if int(card_id or 0) <= 0:
            return False
        crow = self.db.get_card_by_id(int(card_id))
        if not crow:
            return False
        base_id = int(crow.get("base_id") or card_id)
        if base_id == 775:
            return True
        non_phased_dsl = strip_phased_dsl_blocks(str(crow.get("dsl_actions") or "")).lower()
        return crow.get("limit_count") == 1 and bool(
            re.search(r"setscorebuff\([^,]+,\s*(\d+)\)", non_phased_dsl)
        )

    def _score_buff_drink_info(self, drink_id: int) -> Tuple[bool, int, float]:
        """Return `(is_score_buff, duration_turns, amount)` for drinks such as #12 and #14."""
        did = int(drink_id or 0)
        if did <= 0:
            return False, 0, 0.0
        drow = self.db.get_drink_by_id(did)
        dsl_l = str(drow.get("dsl_actions") or "").lower() if drow else ""
        m = re.search(r"setscorebuff\(\s*([0-9.]+)\s*(?:,\s*(\d+))?\s*\)", dsl_l)
        if m:
            amt = float(m.group(1))
            dur = int(m.group(2)) if m.group(2) else 999
            return True, dur, amt
        if did == 12:
            return True, 3, 0.3
        if did == 14:
            return True, 5, 0.1
        return False, 0, 0.0

    def _is_tutor_drink(self, drink_id: int) -> bool:
        """Return True for drinks that move a chosen card from draw/discard to hand (e.g. #22 初星黒酢)."""
        did = int(drink_id or 0)
        if did == 22:
            return True
        if did > 0:
            drow = self.db.get_drink_by_id(did)
            if drow and "moveselectedtohand" in str(drow.get("dsl_actions") or "").lower():
                return True
        return False

    def _early_card_priority_tier(self, act: LegalAction) -> int:
        """Return fallback card priority tier: 2=再动, 1=turn<=5 exiles deck/discard trouble, 0=normal."""
        if act.action_type != "play_card":
            return 0
        desc = str(act.description or "")
        is_desc_free = ("不耗行动点" in desc) or ("🟢0消耗" in desc)
        sim = self._sim
        cid = int((act.payload or {}).get("card_id") or 0)
        inst = None
        if sim is not None and cid > 0:
            inst = next((c for c in sim.hand if c.cfg.card_id == cid), None)
            if inst is None:
                inst = next((c for c in sim.hand if c.cfg.base_id == cid), None)
        if inst is not None and sim is not None and sim.should_defer_exiler_for_free_trouble_generator(inst):
            return 0
        if is_desc_free or (inst is not None and sim is not None and sim.is_free_action_card(inst)):
            return 2
        if sim is None or inst is None:
            return 0
        max_early_turn = int(
            getattr(self._ismcts.cfg, "early_trouble_exile_max_turn", 5)
            if self._ismcts is not None
            else 5
        )
        if (
            sim.turn <= max_early_turn
            and sim.double_card_effect_cards == 0
            and not sim.has_armed_active_retrigger(same_turn_only=True)
            and sim.can_exile_deck_or_discard_trouble_on_play(inst)
        ):
            return 1
        return 0

    def decide_battle_action(
        self,
        obs: ScreenObservation,
        legal_actions: Sequence[LegalAction],
        tracker: Any = None,
    ) -> Tuple[int, str, Dict[str, Any]]:
        """Run PPO+SO-ISMCTS for the current battle frame and return (choice_id, reason, debug)."""
        if not legal_actions:
            return 0, "No legal actions available", {}

        if tracker is not None:
            self._active_tracker = tracker

        if self._is_new_battle(obs, tracker):
            self._train_for_battle(obs, tracker)
        elif tracker is not None:
            tr_hooks = getattr(tracker, "card_memory_hooks", None)
            tr_custs = getattr(tracker, "card_customizations", None)
            tr_mp = getattr(tracker, "memory_passives", None)
            if tr_hooks:
                self._card_memory_hooks = {k: dict(v) for k, v in tr_hooks.items() if isinstance(v, dict)}
            if tr_custs:
                self._card_customizations = {k: dict(v) for k, v in tr_custs.items() if isinstance(v, dict)}
            if tr_mp is not None:
                self._configured_start_buffs = _aggregate_memory_passives(tr_mp)

        assert self._sim is not None and self._codec is not None
        assert self._encoder is not None and self._net is not None and self._ismcts is not None

        self._sync_sim_to_observation(obs, legal_actions)
        aid_to_ui = self._map_legal_actions_to_canonical(legal_actions)
        mapped_choice_ids = {act.choice_id for act in aid_to_ui.values()}
        mapped_card_ids = {
            int((act.payload or {}).get("card_id") or 0)
            for act in aid_to_ui.values()
            if act.action_type == "play_card" and int((act.payload or {}).get("card_id") or 0) > 0
        }
        unmapped_play_acts = [
            act for act in legal_actions
            if act.action_type == "play_card"
            and act.choice_id not in mapped_choice_ids
            and int((act.payload or {}).get("card_id") or 0) not in mapped_card_ids
        ]

        def _match_unmapped_hand(u_act: LegalAction) -> Optional[Tuple[int, CardInstance]]:
            cid = int((u_act.payload or {}).get("card_id") or 0)
            if cid <= 0:
                return None
            h_idx = next((i for i, inst in enumerate(self._sim.hand) if inst.cfg.card_id == cid), None)
            if h_idx is None:
                h_idx = next((i for i, inst in enumerate(self._sim.hand) if inst.cfg.base_id == cid), None)
            if h_idx is None:
                return None
            inst = self._sim.hand[h_idx]
            if not self._sim.can_play_card(inst):
                return None
            return h_idx, inst

        for u_act in unmapped_play_acts:
            matched_u = _match_unmapped_hand(u_act)
            if matched_u is None:
                continue
            _u_idx, u_inst = matched_u
            u_cid = int((u_act.payload or {}).get("card_id") or 0)
            dsl_u = str(u_inst.cfg.dsl_actions or "").lower()
            if u_cid in (170, 171) or ("turnsremaining+=" in dsl_u and self._sim.is_free_action_card(u_inst)):
                reason_u = (
                    f"PPO+ISMCTS(T{self._sim.turn}/rem={self._sim.turns_remaining}, "
                    f"unmapped extra-turn priority -> {u_act.description})"
                )
                return u_act.choice_id, reason_u, {"best_q_score": float(self._sim.score), "unmapped_override": True}

        active_plan = str(
            (self._battle_cfg.plan if self._battle_cfg is not None else None) or obs.plan or ""
        ).strip().lower()
        is_sense_plan = active_plan == "sense"
        is_logic_plan = active_plan == "logic"
        drink25_reserved_locked = self._is_drink25_blocked_by_reserve(obs)
        live_rem_turns = max(
            1,
            int(
                self._sim.effective_turns_remaining()
                if self._sim is not None and self._sim.turns_remaining > 0
                else (obs.turns_remaining or 1)
            ),
        )
        # Deterministic fast-path (ZERO ISMCTS search): immediately use 0-cost, 0-downside permanent
        # per-turn passive drinks (#20 厳選初星マキアート / #23 厳選初星ティー / #24 厳選初星ブレンド)
        # that strictly dominate being played as early as possible.
        live_hand_size_fast = max(
            len(obs.cards),
            int(getattr(obs, "hand_slot_count", 0) or 0),
            len(self._sim.hand) if self._sim is not None else 0,
        )
        early_auto_drinks: List[Tuple[int, int, LegalAction]] = []
        for act_ed in legal_actions:
            if act_ed.action_type != "use_drink":
                continue
            p_ed = act_ed.payload or {}
            did_ed = int(p_ed.get("drink_id") or 0)
            if _is_banned_drink(
                did_ed,
                str(p_ed.get("name") or ""),
                str(act_ed.description or ""),
                banned_ids=self.banned_drink_ids,
            ):
                continue
            dr_cfg_ed = (
                next((d for d in self._sim.available_drinks if d.drink_id == did_ed), None)
                if did_ed > 0
                else None
            )
            if dr_cfg_ed is not None and not self._sim.can_use_drink(dr_cfg_ed, hand_size=live_hand_size_fast):
                continue
            probe_ed = dr_cfg_ed if dr_cfg_ed is not None else did_ed
            if self._sim.plan_rules.should_auto_play_early_drink_now(
                self._sim,
                probe_ed,
                rem_turns=live_rem_turns,
            ):
                order_key = 0 if did_ed == 24 else (1 if did_ed == 23 else 2)
                early_auto_drinks.append((order_key, act_ed.choice_id, act_ed))
        if early_auto_drinks:
            early_auto_drinks.sort(key=lambda item: (item[0], item[1]))
            chosen_ed = early_auto_drinks[0][2]
            chosen_did_ed = int((chosen_ed.payload or {}).get("drink_id") or 0)
            reason_ed = (
                f"FastPath(T{self._sim.turn}/rem={live_rem_turns}, "
                f"early_passive_drink=#{chosen_did_ed}, skipped_ismcts=True, act={chosen_ed.description})"
            )
            return chosen_ed.choice_id, reason_ed, {
                "best_q_score": float(self._sim.score),
                "visits": 0,
                "fast_path": "early_passive_drink",
                "skipped_search": True,
                "drink_id": chosen_did_ed,
            }
        has_active_turn_skip_trigger = self._has_active_turn_skip_trigger()
        has_unexhausted_813 = is_sense_plan and (
            self._sim.has_unexhausted_card_family(813)
            or any(
                self._is_late_scaling_finisher_card(int((a.payload or {}).get("card_id") or 0))
                for a in legal_actions
                if a.action_type == "play_card"
            )
        )
        has_unexhausted_zeroing = self._sim.has_unexhausted_zeroing_finisher() or any(
            self._is_resource_zeroing_finisher_card(int((a.payload or {}).get("card_id") or 0), plan=active_plan)
            for a in legal_actions
            if a.action_type == "play_card"
        )
        has_any_late_fin = has_unexhausted_813 or has_unexhausted_zeroing
        has_unexhausted_kimegao = is_logic_plan and (
            self._sim.has_unexhausted_kimegao_card()
            or any(
                self._is_kimegao_burst_card_id(int((a.payload or {}).get("card_id") or 0))
                for a in legal_actions
                if a.action_type == "play_card"
            )
        )
        kimegao_hold_now = is_logic_plan and (live_rem_turns > self._sim.KIMEGAO_PLAY_MAX_TURNS_REMAINING)
        kimegao_in_live_hand = is_logic_plan and (
            any(
                a.action_type == "play_card"
                and self._is_kimegao_burst_card_id(int((a.payload or {}).get("card_id") or 0))
                for a in legal_actions
            )
            or any(self._sim.plan_rules.is_kimegao_burst_card(c.cfg) for c in self._sim.hand)
        )
        has_unexhausted_senobi = is_logic_plan and (
            self._sim.has_unexhausted_senobi_card()
            or any(
                self._is_senobi_delayed_burst_card_id(int((a.payload or {}).get("card_id") or 0))
                for a in legal_actions
                if a.action_type == "play_card"
            )
        )
        senobi_hold_now = is_logic_plan and self._sim.plan_rules.should_hold_senobi_now(self._sim)
        senobi_in_window_now = is_logic_plan and (
            live_rem_turns >= self._sim.SENOBI_PLAY_MIN_TURNS_REMAINING
            and not senobi_hold_now
        )
        senobi_in_live_hand = is_logic_plan and (
            any(
                a.action_type == "play_card"
                and self._is_senobi_delayed_burst_card_id(int((a.payload or {}).get("card_id") or 0))
                for a in legal_actions
            )
            or any(self._sim.plan_rules.is_senobi_delayed_burst_card(c.cfg) for c in self._sim.hand)
        )
        has_ready_senobi_combo = bool(
            senobi_in_window_now
            and senobi_in_live_hand
            and any(
                a.action_type == "use_drink"
                and self._is_active_retrigger_drink(int((a.payload or {}).get("drink_id") or 0))
                and (
                    dr_s := next(
                        (d for d in self._sim.available_drinks if d.drink_id == int((a.payload or {}).get("drink_id") or 0)),
                        None,
                    )
                ) is not None
                and self._sim.can_drink25_combo_senobi_now(dr_s)
                for a in legal_actions
            )
        )
        fin_window = (
            max(1, int(self.cfg.finisher_hold_min_turns_remaining) - 1)
            if (is_sense_plan and self.cfg.prefer_double_effect_before_finisher)
            else 0
        )
        hold_for_final_turns = (
            is_sense_plan
            and self.cfg.prefer_double_effect_before_finisher
            and live_rem_turns >= self.cfg.finisher_hold_min_turns_remaining
            and self._sim.double_card_effect_cards == 0
        )

        has_playable_non_l_active = any(
            act.action_type == "play_card"
            and self._is_non_l_active_card_id(int((act.payload or {}).get("card_id") or 0))
            and not self._is_resource_zeroing_finisher_card(int((act.payload or {}).get("card_id") or 0), plan=active_plan)
            for act in legal_actions
        )

        live_hand_size = max(
            len(obs.cards),
            int(getattr(obs, "hand_slot_count", 0) or 0),
            len(self._sim.hand) if self._sim is not None else 0,
        )
        has_playable_non_senobi_live = any(
            a.action_type == "play_card"
            and not (is_sense_plan and self._is_late_scaling_finisher_card(int((a.payload or {}).get("card_id") or 0)))
            and not (live_rem_turns > 1 and self._is_resource_zeroing_finisher_card(int((a.payload or {}).get("card_id") or 0), plan=active_plan))
            and not (kimegao_hold_now and self._is_kimegao_burst_card_id(int((a.payload or {}).get("card_id") or 0)))
            and not self._is_senobi_delayed_burst_card_id(int((a.payload or {}).get("card_id") or 0))
            and int((a.payload or {}).get("card_id") or 0) != 23
            for a in legal_actions
        )
        has_playable_non_fin = any(
            a.action_type == "play_card"
            and not (is_sense_plan and self._is_late_scaling_finisher_card(int((a.payload or {}).get("card_id") or 0)))
            and not (live_rem_turns > 1 and self._is_resource_zeroing_finisher_card(int((a.payload or {}).get("card_id") or 0), plan=active_plan))
            and not (kimegao_hold_now and self._is_kimegao_burst_card_id(int((a.payload or {}).get("card_id") or 0)))
            and not (senobi_hold_now and self._is_senobi_delayed_burst_card_id(int((a.payload or {}).get("card_id") or 0)))
            and int((a.payload or {}).get("card_id") or 0) != 23
            for a in legal_actions
        )
        live_playable_non_free = 0
        matched_nf_uids: set[int] = set()
        for act in legal_actions:
            if act.action_type != "play_card":
                continue
            cid_nf = int((act.payload or {}).get("card_id") or 0)
            if cid_nf == 23:
                continue
            if live_rem_turns > 1 and self._is_resource_zeroing_finisher_card(cid_nf, plan=active_plan):
                continue
            if kimegao_hold_now and self._is_kimegao_burst_card_id(cid_nf):
                continue
            if senobi_hold_now and self._is_senobi_delayed_burst_card_id(cid_nf):
                continue
            if (
                is_sense_plan
                and fin_window > 0
                and self._sim.double_card_effect_cards == 0
                and hold_for_final_turns
                and (
                    self._is_late_scaling_finisher_card(cid_nf)
                    or (self._is_double_effect_enabler_card(cid_nf) and has_unexhausted_813)
                )
            ):
                continue
            if "不耗行动点" in str(act.description or ""):
                continue
            inst_nf = None
            if cid_nf > 0:
                inst_nf = next(
                    (
                        c for c in self._sim.hand
                        if c.uid not in matched_nf_uids and (c.cfg.card_id == cid_nf or c.cfg.base_id == cid_nf)
                    ),
                    None,
                )
                if inst_nf is None:
                    inst_nf = next(
                        (c for c in self._sim.hand if c.cfg.card_id == cid_nf or c.cfg.base_id == cid_nf),
                        None,
                    )
                if inst_nf is not None:
                    matched_nf_uids.add(inst_nf.uid)
            if inst_nf is not None and self._sim.is_free_action_card(inst_nf):
                continue
            live_playable_non_free += 1

        allowed_root: Optional[set[int]] = set(aid_to_ui.keys()) if aid_to_ui else None
        if aid_to_ui:
            def _allow_root_aid(act: LegalAction) -> bool:
                if act.action_type == "use_drink":
                    did = int((act.payload or {}).get("drink_id") or 0)
                    dr_cfg = next((d for d in self._sim.available_drinks if d.drink_id == did), None)
                    if dr_cfg is not None and not self._sim.can_use_drink(dr_cfg, hand_size=live_hand_size):
                        return False
                    if is_sense_plan and self._is_tutor_drink(did) and live_hand_size >= self._sim.MAX_HAND_SIZE:
                        return False
                    if dr_cfg is not None and self._sim.should_defer_drink_now(
                        dr_cfg,
                        hand_size=live_hand_size,
                        has_playable_non_finisher=has_playable_non_fin,
                        playable_non_free_cards=live_playable_non_free,
                        card_uses_remaining=max(1, int(self._sim.card_uses_remaining)),
                    ):
                        return False
                    if self._is_active_retrigger_drink(did):
                        if drink25_reserved_locked:
                            return False
                        if not is_logic_plan or not has_playable_non_l_active:
                            return False
                        if dr_cfg is not None and not self._sim.can_use_active_retrigger_drink_now(dr_cfg):
                            return False
                        if has_unexhausted_senobi:
                            if senobi_hold_now:
                                return False
                            if (
                                live_rem_turns == self._sim.SENOBI_PLAY_MAX_TURNS_REMAINING
                                and self._sim.count_active_retrigger_drinks() <= 1
                                and not senobi_in_live_hand
                            ):
                                return False
                        if has_unexhausted_kimegao:
                            if kimegao_hold_now:
                                if not has_ready_senobi_combo:
                                    return False
                            elif (
                                live_rem_turns >= 3
                                and self._sim.count_active_retrigger_drinks() <= 1
                                and not kimegao_in_live_hand
                                and not has_ready_senobi_combo
                            ):
                                return False
                    logic_fin_window = (
                        int(getattr(self._codec, "finisher_play_max_turns_remaining", 0) or 0)
                        if self._codec is not None
                        else (1 if self.cfg.prefer_double_effect_before_finisher else 0)
                    )
                    hold_drinks_now = (
                        has_any_late_fin
                        and is_sense_plan
                        and fin_window > 0
                        and (
                            self._sim.double_card_effect_cards == 0
                            or (has_unexhausted_zeroing and not has_unexhausted_813)
                        )
                    ) or (
                        is_logic_plan
                        and self.cfg.prefer_double_effect_before_finisher
                        and logic_fin_window > 0
                    )
                    if hold_drinks_now:
                        if is_sense_plan and self._is_tutor_drink(did) and live_rem_turns >= self.cfg.finisher_hold_min_turns_remaining:
                            return False
                        is_sb, sb_dur, _amt = self._score_buff_drink_info(did)
                        if is_sb and 0 < sb_dur < 999 and live_rem_turns > sb_dur:
                            return False
                elif act.action_type == "play_card":
                    cid = int((act.payload or {}).get("card_id") or 0)
                    # Core engine rule: hold this plan's resource-zeroing solo finisher until final turn,
                    # and on the final turn hold behind safe beneficial cards while card_uses_remaining >= 2.
                    if self._is_resource_zeroing_finisher_card(cid, plan=active_plan):
                        if live_rem_turns > 1:
                            return False
                        inst_z_root = next(
                            (c for c in self._sim.hand if c.cfg.card_id == cid or c.cfg.base_id == cid),
                            None,
                        )
                        if (
                            inst_z_root is not None
                            and self._sim.plan_rules.should_hold_zeroing_for_same_turn_uses(self._sim, inst_z_root.cfg)
                        ):
                            return False
                    if kimegao_hold_now and self._is_kimegao_burst_card_id(cid):
                        return False
                    if senobi_hold_now and self._is_senobi_delayed_burst_card_id(cid):
                        return False
                    if (
                        live_rem_turns < self._sim.SENOBI_PLAY_MIN_TURNS_REMAINING
                        and self._is_senobi_delayed_burst_card_id(cid)
                        and (live_rem_turns <= 1 or has_playable_non_senobi_live)
                    ):
                        return False
                    if is_sense_plan and fin_window > 0 and self._sim.double_card_effect_cards == 0:
                        if hold_for_final_turns and (
                            self._is_late_scaling_finisher_card(cid)
                            or (self._is_double_effect_enabler_card(cid) and has_unexhausted_813)
                        ):
                            return False
                    if (
                        is_sense_plan
                        and fin_window > 0
                        and has_any_late_fin
                        and (self._sim.double_card_effect_cards == 0 or (has_unexhausted_zeroing and not has_unexhausted_813))
                        and self._is_timed_score_buff_card_id(cid)
                        and live_rem_turns > max(3, self.cfg.finisher_hold_min_turns_remaining)
                    ):
                        return False
                return True

            filtered_aids = {aid for aid, act in aid_to_ui.items() if _allow_root_aid(act)}
            if filtered_aids:
                allowed_root = filtered_aids
            if allowed_root and len(allowed_root) > 1 and self._codec.end_turn_action_id in allowed_root:
                has_root_non_trouble = any(
                    aid != self._codec.end_turn_action_id
                    and aid_to_ui[aid].action_type == "play_card"
                    and int((aid_to_ui[aid].payload or {}).get("card_id") or 0) != 23
                    for aid in allowed_root
                )
                has_root_trouble = any(
                    aid != self._codec.end_turn_action_id
                    and aid_to_ui[aid].action_type == "play_card"
                    and int((aid_to_ui[aid].payload or {}).get("card_id") or 0) == 23
                    for aid in allowed_root
                )
                if (
                    not has_active_turn_skip_trigger
                    and self._sim.should_prune_blank_end_turn(
                        has_non_trouble_card=has_root_non_trouble,
                        has_trouble_card=has_root_trouble,
                        stamina=int(obs.stamina or 0),
                        turns_remaining=live_rem_turns,
                    )
                ):
                    allowed_root.discard(self._codec.end_turn_action_id)

            locked_fin_2x = False
            if is_sense_plan and self._sim.double_card_effect_cards > 0 and allowed_root:
                fin_root_aids = {
                    aid
                    for aid in allowed_root
                    if aid_to_ui[aid].action_type == "play_card"
                    and self._is_late_scaling_finisher_card(int((aid_to_ui[aid].payload or {}).get("card_id") or 0))
                }
                if fin_root_aids:
                    fin_pool = {
                        aid
                        for aid in allowed_root
                        if aid in fin_root_aids
                        or (
                            aid_to_ui[aid].action_type == "use_drink"
                            and not self._is_active_retrigger_drink(int((aid_to_ui[aid].payload or {}).get("drink_id") or 0))
                        )
                    }
                    if fin_pool:
                        allowed_root = fin_pool
                        locked_fin_2x = True

            if (
                not locked_fin_2x
                and allowed_root
                and (self._sim.double_card_effect_cards > 0 or self._sim.has_armed_active_retrigger(same_turn_only=True))
            ):
                other_root_2x_target = any(
                    aid_to_ui[aid].action_type == "play_card"
                    and int((aid_to_ui[aid].payload or {}).get("card_id") or 0) != 23
                    and not self._is_resource_zeroing_finisher_card(int((aid_to_ui[aid].payload or {}).get("card_id") or 0), plan=active_plan)
                    and (
                        self._sim.double_card_effect_cards > 0
                        or self._is_non_l_active_card_id(int((aid_to_ui[aid].payload or {}).get("card_id") or 0))
                    )
                    for aid in allowed_root
                )
                forbid_root_2x: set[int] = set()
                for aid in allowed_root:
                    if aid_to_ui[aid].action_type != "play_card":
                        continue
                    cid_2x = int((aid_to_ui[aid].payload or {}).get("card_id") or 0)
                    if not self._is_resource_zeroing_finisher_card(cid_2x, plan=active_plan):
                        continue
                    inst_2x = next(
                        (c for c in self._sim.hand if c.cfg.card_id == cid_2x or c.cfg.base_id == cid_2x),
                        None,
                    )
                    if inst_2x is not None and self._sim.should_forbid_double_on_card(
                        inst_2x.cfg,
                        has_other_double_target=other_root_2x_target,
                    ):
                        forbid_root_2x.add(aid)
                if forbid_root_2x and len(forbid_root_2x) < len(allowed_root):
                    allowed_root = {aid for aid in allowed_root if aid not in forbid_root_2x}

            if (
                is_logic_plan
                and (not locked_fin_2x)
                and self._sim.has_armed_active_retrigger(same_turn_only=True)
                and allowed_root
            ):
                active_root_aids = {
                    aid
                    for aid in allowed_root
                    if aid_to_ui[aid].action_type == "play_card"
                    and self._is_non_l_active_card_id(int((aid_to_ui[aid].payload or {}).get("card_id") or 0))
                    and not self._is_resource_zeroing_finisher_card(int((aid_to_ui[aid].payload or {}).get("card_id") or 0), plan=active_plan)
                }
                if active_root_aids:
                    if live_rem_turns < self._sim.SENOBI_PLAY_MIN_TURNS_REMAINING:
                        non_dead_root = {
                            aid
                            for aid in active_root_aids
                            if not self._is_senobi_delayed_burst_card_id(int((aid_to_ui[aid].payload or {}).get("card_id") or 0))
                        }
                        if non_dead_root:
                            active_root_aids = non_dead_root
                    burst_root_aids = {
                        aid
                        for aid in active_root_aids
                        if (
                            not kimegao_hold_now
                            and self._is_kimegao_burst_card_id(int((aid_to_ui[aid].payload or {}).get("card_id") or 0))
                        )
                        or (
                            senobi_in_window_now
                            and self._is_senobi_delayed_burst_card_id(int((aid_to_ui[aid].payload or {}).get("card_id") or 0))
                        )
                    }
                    if burst_root_aids:
                        active_root_aids = burst_root_aids
                    def _find_hand_inst_for_aid(target_aid: int) -> Optional[CardInstance]:
                        cid_t = int((aid_to_ui[target_aid].payload or {}).get("card_id") or 0)
                        if cid_t > 0:
                            inst_t = next((c for c in self._sim.hand if c.cfg.card_id == cid_t), None)
                            if inst_t is not None:
                                return inst_t
                            inst_t = next((c for c in self._sim.hand if c.cfg.base_id == cid_t), None)
                            if inst_t is not None:
                                return inst_t
                        return next(
                            (c for c in self._sim.hand if self._codec.card_slot_index(c.cfg) == target_aid),
                            None,
                        )
                    active_target_insts = [
                        inst_t
                        for aid_t in active_root_aids
                        if (inst_t := _find_hand_inst_for_aid(aid_t)) is not None
                    ]
                    safe_mental_aids: set[int] = set()
                    safe_mental_insts: Dict[int, CardInstance] = {}
                    if active_target_insts and hasattr(self._sim.plan_rules, "can_play_free_mental_before_armed_active"):
                        for aid_m in allowed_root:
                            if aid_to_ui[aid_m].action_type != "play_card":
                                continue
                            inst_m = _find_hand_inst_for_aid(aid_m)
                            if inst_m is not None and self._sim.plan_rules.can_play_free_mental_before_armed_active(
                                self._sim, inst_m, active_target_insts
                            ):
                                safe_mental_aids.add(aid_m)
                                safe_mental_insts[aid_m] = inst_m
                    if safe_mental_aids:
                        if self._sim.card_uses_remaining == 1 or any(
                            self._sim.has_unused_memory_extra_use(safe_mental_insts[a])
                            for a in safe_mental_aids
                        ):
                            chosen_root_cards = safe_mental_aids
                        else:
                            chosen_root_cards = active_root_aids | safe_mental_aids
                    else:
                        chosen_root_cards = active_root_aids
                    armed_pool = {
                        aid
                        for aid in allowed_root
                        if aid in chosen_root_cards
                        or (
                            aid_to_ui[aid].action_type == "use_drink"
                            and not self._is_active_retrigger_drink(int((aid_to_ui[aid].payload or {}).get("drink_id") or 0))
                        )
                    }
                    if armed_pool:
                        allowed_root = armed_pool

            if (
                is_logic_plan
                and not locked_fin_2x
                and not self._sim.has_armed_active_retrigger(same_turn_only=True)
                and self._sim.double_card_effect_cards == 0
                and allowed_root
                and (
                    (not kimegao_hold_now and kimegao_in_live_hand)
                    or (senobi_in_window_now and senobi_in_live_hand)
                )
            ):
                d25_combo_root_aids = {
                    aid
                    for aid in allowed_root
                    if aid_to_ui[aid].action_type == "use_drink"
                    and self._is_active_retrigger_drink(int((aid_to_ui[aid].payload or {}).get("drink_id") or 0))
                    and (
                        dr_cfg_km := next(
                            (
                                d
                                for d in self._sim.available_drinks
                                if d.drink_id == int((aid_to_ui[aid].payload or {}).get("drink_id") or 0)
                            ),
                            None,
                        )
                    )
                    is not None
                    and (
                        self._sim.can_drink25_combo_kimegao_now(dr_cfg_km)
                        or self._sim.can_drink25_combo_senobi_now(dr_cfg_km)
                    )
                }
                if d25_combo_root_aids:
                    km_ready_root = any(
                        (
                            dr_chk := next(
                                (d for d in self._sim.available_drinks if d.drink_id == int((aid_to_ui[aid].payload or {}).get("drink_id") or 0)),
                                None,
                            )
                        ) is not None
                        and self._sim.can_drink25_combo_kimegao_now(dr_chk)
                        for aid in d25_combo_root_aids
                    )
                    sn_ready_root = any(
                        (
                            dr_chk := next(
                                (d for d in self._sim.available_drinks if d.drink_id == int((aid_to_ui[aid].payload or {}).get("drink_id") or 0)),
                                None,
                            )
                        ) is not None
                        and self._sim.can_drink25_combo_senobi_now(dr_chk)
                        for aid in d25_combo_root_aids
                    )
                    naked_burst_aids = {
                        aid
                        for aid in allowed_root
                        if aid_to_ui[aid].action_type == "play_card"
                        and (
                            (km_ready_root and self._is_kimegao_burst_card_id(int((aid_to_ui[aid].payload or {}).get("card_id") or 0)))
                            or (sn_ready_root and self._is_senobi_delayed_burst_card_id(int((aid_to_ui[aid].payload or {}).get("card_id") or 0)))
                        )
                    }
                    if naked_burst_aids and len(naked_burst_aids) < len(allowed_root):
                        allowed_root = {aid for aid in allowed_root if aid not in naked_burst_aids}
                    force_combo_narrow = bool(
                        km_ready_root
                        or (
                            sn_ready_root
                            and hasattr(self._sim.plan_rules, "should_force_drink25_senobi_combo_now")
                            and self._sim.plan_rules.should_force_drink25_senobi_combo_now(self._sim)
                        )
                    )
                    if live_rem_turns >= 2 and force_combo_narrow:
                        combo_root_pool = set(d25_combo_root_aids)
                        for aid in allowed_root:
                            act_c = aid_to_ui[aid]
                            if act_c.action_type == "use_drink":
                                if not self._is_active_retrigger_drink(int((act_c.payload or {}).get("drink_id") or 0)):
                                    combo_root_pool.add(aid)
                            elif act_c.action_type == "play_card":
                                cid_c = int((act_c.payload or {}).get("card_id") or 0)
                                inst_c = next(
                                    (c for c in self._sim.hand if c.cfg.card_id == cid_c or c.cfg.base_id == cid_c),
                                    None,
                                )
                                if inst_c is not None and self._sim.is_safe_dominating_free_card(inst_c):
                                    combo_root_pool.add(aid)
                        if combo_root_pool:
                            allowed_root = combo_root_pool

        # Defer deck/discard trouble-exilers (#297[mem:exile], #585, etc.) behind ready free trouble-generators
        # (#711/#713/etc.) at root whenever draw/discard have 0 troubles, keeping Python & prebuilt Rust wheels aligned.
        if aid_to_ui and self._sim is not None and not self._sim.has_trouble_in_deck_or_discard() and not self._sim.should_preserve_active_troubles():
            root_cand_aids = set(allowed_root) if allowed_root is not None else set(aid_to_ui.keys())
            if len(root_cand_aids) > 1:
                aid_to_hand_idx: Dict[int, int] = {}
                for aid_c in root_cand_aids:
                    act_c = aid_to_ui.get(aid_c)
                    if act_c is None or act_c.action_type != "play_card":
                        continue
                    cid_c = int((act_c.payload or {}).get("card_id") or 0)
                    h_idx_c = next(
                        (
                            hi
                            for hi, c in enumerate(self._sim.hand)
                            if self._codec.card_slot_index(c.cfg) == aid_c
                        ),
                        None,
                    )
                    if h_idx_c is None and cid_c > 0:
                        h_idx_c = next(
                            (
                                hi
                                for hi, c in enumerate(self._sim.hand)
                                if c.cfg.card_id == cid_c or c.cfg.base_id == cid_c
                            ),
                            None,
                        )
                    if h_idx_c is not None:
                        aid_to_hand_idx[aid_c] = h_idx_c
                cand_h_indices = set(aid_to_hand_idx.values())
                deferred_root_aids = {
                    aid_c
                    for aid_c, h_idx_c in aid_to_hand_idx.items()
                    if self._sim.should_defer_exiler_for_free_trouble_generator(
                        self._sim.hand[h_idx_c],
                        candidate_hand_indices=cand_h_indices,
                    )
                }
                if deferred_root_aids and len(deferred_root_aids) < len(root_cand_aids):
                    narrowed_gen_root = {aid_c for aid_c in root_cand_aids if aid_c not in deferred_root_aids}
                    paired_dom_root = {
                        aid_c
                        for aid_c in narrowed_gen_root
                        if aid_c in aid_to_hand_idx
                        and self._sim.is_free_trouble_gen_paired_with_free_exiler(
                            self._sim.hand[aid_to_hand_idx[aid_c]]
                        )
                        and self._sim.is_safe_dominating_free_card(self._sim.hand[aid_to_hand_idx[aid_c]])
                    }
                    if paired_dom_root:
                        all_dom_root = {
                            aid_c
                            for aid_c in narrowed_gen_root
                            if aid_c in aid_to_hand_idx
                            and self._sim.is_safe_dominating_free_card(self._sim.hand[aid_to_hand_idx[aid_c]])
                        }
                        dom_filtered = {
                            aid_c
                            for aid_c in narrowed_gen_root
                            if aid_c in all_dom_root
                            or (aid_to_ui.get(aid_c) is not None and aid_to_ui[aid_c].action_type == "use_drink")
                        }
                        if dom_filtered:
                            narrowed_gen_root = dom_filtered
                    allowed_root = narrowed_gen_root

        best_aid, mcts_stats = self._ismcts.select_action(self._sim, self._rng, allowed_root_actions=allowed_root)
        if isinstance(mcts_stats, dict):
            be_used = mcts_stats.get("backend") or getattr(self._ismcts, "last_backend", None)
            if be_used:
                self._last_ismcts_backend = str(be_used)
            el_ms = mcts_stats.get("elapsed_ms", getattr(self._ismcts, "last_elapsed_ms", None))
            if el_ms is not None:
                self._last_ismcts_elapsed_ms = float(el_ms)
            fb_r = mcts_stats.get("fallback_reasons")
            if fb_r is not None:
                self._last_ismcts_fallback_reasons = list(fb_r)
            elif hasattr(self._ismcts, "last_fallback_reasons"):
                self._last_ismcts_fallback_reasons = list(getattr(self._ismcts, "last_fallback_reasons") or ())
        chosen_ui = aid_to_ui.get(best_aid)

        if chosen_ui is None and aid_to_ui:
            # Restrict policy-value network distribution directly to UI-legal canonical actions
            enc_obs = self._encoder.encode(self._sim)
            ui_mask = np.zeros(self._codec.num_actions, dtype=bool)
            cand_pool = allowed_root if allowed_root is not None else set(aid_to_ui.keys())
            cand_h_map = {
                aid: hi
                for aid in cand_pool
                if aid_to_ui[aid].action_type == "play_card"
                for hi, c in enumerate(self._sim.hand)
                if self._codec.card_slot_index(c.cfg) == aid
            }
            cand_h_set = set(cand_h_map.values())
            deferred_cand = {
                aid
                for aid, hi in cand_h_map.items()
                if self._sim.should_defer_exiler_for_free_trouble_generator(
                    self._sim.hand[hi],
                    candidate_hand_indices=cand_h_set,
                )
            }
            if deferred_cand and len(deferred_cand) < len(cand_pool):
                cand_pool = {aid for aid in cand_pool if aid not in deferred_cand}
            if self._sim.card_uses_remaining == 1:
                dom_cand_aids = {
                    aid
                    for aid in cand_pool
                    if (
                        aid_to_ui[aid].action_type == "play_card"
                        and (
                            inst := next(
                                (
                                    c for c in self._sim.hand
                                    if self._codec.card_slot_index(c.cfg) == aid
                                ),
                                None,
                            )
                        ) is not None
                        and self._sim.is_safe_dominating_free_card(inst)
                    )
                }
                if dom_cand_aids:
                    pruned_pool = {
                        aid
                        for aid in cand_pool
                        if aid in dom_cand_aids or aid_to_ui[aid].action_type == "use_drink"
                    }
                    if pruned_pool:
                        cand_pool = pruned_pool
            for aid in cand_pool:
                ui_mask[aid] = True
            probs, _ = self._net.predict_single(enc_obs, ui_mask)
            ranked_aids = sorted(cand_pool, key=lambda a: float(probs[a]), reverse=True)
            for cand_aid in ranked_aids:
                cand_act = aid_to_ui[cand_aid]
                if cand_act.action_type != "end_turn" or len(aid_to_ui) == 1 or has_active_turn_skip_trigger:
                    chosen_ui = cand_act
                    best_aid = cand_aid
                    break
            if chosen_ui is None:
                chosen_ui = aid_to_ui[ranked_aids[0]]
                best_aid = ranked_aids[0]

        if chosen_ui is None:
            play_or_drink = [
                a for a in legal_actions
                if a.action_type == "play_card"
                or (
                    a.action_type == "use_drink"
                    and not (
                        drink25_reserved_locked
                        and self._is_active_retrigger_drink(int((a.payload or {}).get("drink_id") or 0))
                    )
                    and not (
                        self._is_tutor_drink(int((a.payload or {}).get("drink_id") or 0))
                        and live_hand_size >= self._sim.MAX_HAND_SIZE
                    )
                    and not _is_banned_drink(
                        (a.payload or {}).get("drink_id"),
                        str((a.payload or {}).get("name") or ""),
                        str(a.description or ""),
                        banned_ids=self.banned_drink_ids,
                    )
                )
            ]
            chosen_ui = play_or_drink[0] if play_or_drink else legal_actions[0]

        override_note = ""
        if unmapped_play_acts:
            best_q = float(mcts_stats.get("best_q_score", 0.0))
            best_u_eval: Optional[Tuple[float, float, LegalAction, CardInstance]] = None
            chosen_cid_u = int((chosen_ui.payload or {}).get("card_id") or 0) if chosen_ui.action_type == "play_card" else 0
            chosen_inst_u = (
                next((c for c in self._sim.hand if c.cfg.card_id == chosen_cid_u or c.cfg.base_id == chosen_cid_u), None)
                if chosen_cid_u > 0
                else None
            )
            chosen_is_dom_free = bool(
                chosen_inst_u is not None and self._sim.is_safe_dominating_free_card(chosen_inst_u)
            )
            chosen_is_in_window_burst = bool(
                is_logic_plan
                and chosen_ui.action_type == "play_card"
                and (
                    (not kimegao_hold_now and self._is_kimegao_burst_card_id(chosen_cid_u))
                    or (senobi_in_window_now and self._is_senobi_delayed_burst_card_id(chosen_cid_u))
                )
            )
            require_armed_active = (
                self._sim.has_armed_active_retrigger(same_turn_only=True)
                and chosen_ui.action_type == "play_card"
                and self._is_non_l_active_card_id(chosen_cid_u)
            )

            # Resolve chosen_ui into a simulator step for fair paired common-random-numbers comparison.
            chosen_sim_step: Optional[Tuple[str, int]] = None
            if chosen_ui.action_type == "end_turn":
                chosen_sim_step = ("end_turn", 0)
            elif chosen_ui.action_type == "use_drink":
                chosen_did_u = int((chosen_ui.payload or {}).get("drink_id") or 0)
                d_idx_u = next(
                    (i for i, d in enumerate(self._sim.available_drinks) if d.drink_id == chosen_did_u),
                    None,
                )
                if d_idx_u is not None:
                    chosen_sim_step = ("drink", d_idx_u)
            elif chosen_ui.action_type == "play_card" and chosen_inst_u is not None:
                c_idx_u = next(
                    (i for i, c in enumerate(self._sim.hand) if c is chosen_inst_u),
                    None,
                )
                if c_idx_u is not None:
                    chosen_sim_step = ("card", c_idx_u)

            unmapped_eval_cands: List[Tuple[LegalAction, int, CardInstance]] = []
            for u_act in unmapped_play_acts:
                u_cid = int((u_act.payload or {}).get("card_id") or 0)
                if u_cid == 23:
                    continue
                if (
                    (kimegao_hold_now and self._is_kimegao_burst_card_id(u_cid))
                    or (senobi_hold_now and self._is_senobi_delayed_burst_card_id(u_cid))
                    or (live_rem_turns > 1 and self._is_resource_zeroing_finisher_card(u_cid, plan=active_plan))
                ):
                    continue
                if hold_for_final_turns and (
                    self._is_late_scaling_finisher_card(u_cid)
                    or (self._is_double_effect_enabler_card(u_cid) and has_unexhausted_813)
                ):
                    continue
                if require_armed_active and not self._is_non_l_active_card_id(u_cid):
                    continue
                if (
                    require_armed_active
                    and is_logic_plan
                    and live_rem_turns < self._sim.SENOBI_PLAY_MIN_TURNS_REMAINING
                    and self._is_senobi_delayed_burst_card_id(u_cid)
                    and not self._is_senobi_delayed_burst_card_id(chosen_cid_u)
                ):
                    continue
                if chosen_is_in_window_burst and not (
                    (not kimegao_hold_now and self._is_kimegao_burst_card_id(u_cid))
                    or (senobi_in_window_now and self._is_senobi_delayed_burst_card_id(u_cid))
                ):
                    continue
                # Never hijack a real card or drink with an unmapped N-rarity basic padding card (#429)!
                if (
                    self._is_basic_filler_card_id(u_cid)
                    and chosen_ui.action_type in ("play_card", "use_drink")
                    and chosen_cid_u != 23
                ):
                    continue
                matched_u = _match_unmapped_hand(u_act)
                if matched_u is None:
                    continue
                u_idx, u_inst = matched_u
                if chosen_is_dom_free and not self._sim.is_safe_dominating_free_card(u_inst):
                    continue
                unmapped_eval_cands.append((u_act, u_idx, u_inst))

            if unmapped_eval_cands:
                if hasattr(self._ismcts, "evaluate_unmapped_candidates"):
                    cand_steps_u = [("card", u_idx) for _, u_idx, _ in unmapped_eval_cands]
                    cand_means_u, base_means_u = self._ismcts.evaluate_unmapped_candidates(
                        self._sim,
                        self._rng,
                        cand_steps_u,
                        baseline_step=chosen_sim_step,
                        num_dets=10,
                    )
                    for idx_u, (u_act, _u_idx, u_inst) in enumerate(unmapped_eval_cands):
                        avg_u_q = float(cand_means_u[idx_u])
                        avg_c_q = (
                            float(base_means_u[idx_u])
                            if (chosen_sim_step is not None and idx_u < len(base_means_u))
                            else best_q
                        )
                        if best_u_eval is None or avg_u_q > best_u_eval[0]:
                            best_u_eval = (avg_u_q, avg_c_q, u_act, u_inst)
                else:
                    for u_act, u_idx, u_inst in unmapped_eval_cands:
                        u_eval_vals: List[float] = []
                        c_eval_vals: List[float] = []
                        for _det in range(10):
                            det_seed = self._rng.randrange(1 << 63)
                            d_clone_u = self._sim.clone()
                            d_clone_u.rng = random.Random(det_seed)
                            d_clone_u.rng.shuffle(d_clone_u.draw_pile)
                            d_clone_u.step("card", u_idx)
                            u_leaf = self._ismcts._evaluate_leaf(d_clone_u, d_clone_u.rng) * self._ismcts.cfg.score_scale
                            u_eval_vals.append(float(u_leaf))
                            if chosen_sim_step is not None:
                                d_clone_c = self._sim.clone()
                                d_clone_c.rng = random.Random(det_seed)
                                d_clone_c.rng.shuffle(d_clone_c.draw_pile)
                                d_clone_c.step(chosen_sim_step[0], chosen_sim_step[1])
                                c_leaf = self._ismcts._evaluate_leaf(d_clone_c, d_clone_c.rng) * self._ismcts.cfg.score_scale
                                c_eval_vals.append(float(c_leaf))
                        if u_eval_vals:
                            avg_u_q = sum(u_eval_vals) / len(u_eval_vals)
                            avg_c_q = (sum(c_eval_vals) / len(c_eval_vals)) if c_eval_vals else best_q
                            if best_u_eval is None or avg_u_q > best_u_eval[0]:
                                best_u_eval = (avg_u_q, avg_c_q, u_act, u_inst)
            if best_u_eval is not None:
                best_u_q, paired_c_q, best_u_act, best_u_inst = best_u_eval
                u_cid_best = int((best_u_act.payload or {}).get("card_id") or 0)
                hold_unmapped_for_late = (
                    chosen_ui.action_type == "end_turn"
                    and live_rem_turns >= self.cfg.finisher_hold_min_turns_remaining
                    and (
                        self._is_late_scaling_finisher_card(u_cid_best)
                        or self._is_double_effect_enabler_card(u_cid_best)
                    )
                    and best_u_q <= best_q
                )
                u_is_dom_free = self._sim.is_safe_dominating_free_card(best_u_inst)
                should_override = (
                    (chosen_ui.action_type == "end_turn" and not has_active_turn_skip_trigger)
                    or chosen_cid_u == 23
                    or (u_is_dom_free and best_u_q >= paired_c_q * 0.98)
                    or best_u_q > paired_c_q * 1.03
                )
                if (not hold_unmapped_for_late) and should_override:
                    chosen_ui = best_u_act
                    mcts_stats["best_q_score"] = max(best_q, best_u_q)
                    override_note += f" [Unmapped fallback simQ={best_u_q:,.0f}]"
        if chosen_ui.action_type == "end_turn" and obs.stamina >= 4 and not has_active_turn_skip_trigger:
            def _is_sim_held_card_id(cid_chk_s: int) -> bool:
                if self._sim is None or cid_chk_s <= 0:
                    return False
                inst_s = next(
                    (c for c in self._sim.hand if c.cfg.card_id == cid_chk_s or c.cfg.base_id == cid_chk_s),
                    None,
                )
                return bool(
                    inst_s is not None
                    and self._sim.should_hold_for_finisher(card_cfg=inst_s.cfg, fin_window=fin_window)
                )

            non_trouble_cards = [
                a for a in legal_actions
                if a.action_type == "play_card"
                and int((a.payload or {}).get("card_id") or 0) != 23
                and not (kimegao_hold_now and self._is_kimegao_burst_card_id(int((a.payload or {}).get("card_id") or 0)))
                and not (senobi_hold_now and self._is_senobi_delayed_burst_card_id(int((a.payload or {}).get("card_id") or 0)))
                and not (live_rem_turns > 1 and self._is_resource_zeroing_finisher_card(int((a.payload or {}).get("card_id") or 0), plan=active_plan))
                and not _is_sim_held_card_id(int((a.payload or {}).get("card_id") or 0))
            ]
            if is_sense_plan and self._sim.double_card_effect_cards > 0 and live_rem_turns > 1 and has_unexhausted_813:
                non_trouble_cards = [
                    a for a in non_trouble_cards
                    if self._is_late_scaling_finisher_card(int((a.payload or {}).get("card_id") or 0))
                ]
            elif is_sense_plan and live_rem_turns >= self.cfg.finisher_hold_min_turns_remaining:
                filtered_non_hold = []
                for a in non_trouble_cards:
                    a_cid = int((a.payload or {}).get("card_id") or 0)
                    if self._is_double_effect_enabler_card(a_cid):
                        continue
                    if self._is_late_scaling_finisher_card(a_cid) and self._sim.double_card_effect_cards <= 0:
                        continue
                    if (
                        has_unexhausted_813
                        and self._is_timed_score_buff_card_id(a_cid)
                        and live_rem_turns > max(3, self.cfg.finisher_hold_min_turns_remaining)
                    ):
                        continue
                    filtered_non_hold.append(a)
                non_trouble_cards = filtered_non_hold
            if non_trouble_cards:
                aid_scores: Dict[int, float] = {}
                try:
                    enc_obs = self._encoder.encode(self._sim)
                    ui_mask = np.zeros(self._codec.num_actions, dtype=bool)
                    for aid in aid_to_ui:
                        ui_mask[aid] = True
                    probs, _ = self._net.predict_single(enc_obs, ui_mask)
                    for aid in aid_to_ui:
                        aid_scores[aid] = float(probs[aid])
                except Exception:
                    probs = None
                top_q_by_name = {str(nm): float(qv) for nm, _cnt, qv in (mcts_stats.get("top_actions") or [])}
                ui_to_aid = {act.choice_id: aid for aid, act in aid_to_ui.items()}

                def _non_skip_rank(act: LegalAction) -> Tuple[int, float, float]:
                    aid = ui_to_aid.get(act.choice_id)
                    aname = self._codec.action_name(aid) if aid is not None else ""
                    q_val = top_q_by_name.get(aname, -1e9)
                    p_val = aid_scores.get(aid, 0.0) if aid is not None else 0.0
                    return (self._early_card_priority_tier(act), q_val, p_val)

                has_unmapped = any(act.choice_id not in ui_to_aid for act in non_trouble_cards)
                has_free_or_final = (
                    obs.stamina >= 6
                    or live_rem_turns <= 1
                    or any("不耗行动点" in a.description or "🟢0消耗" in a.description for a in non_trouble_cards)
                )
                if has_unmapped or has_free_or_final:
                    chosen_ui = max(non_trouble_cards, key=_non_skip_rank)
                    override_note = " [Anti-SKIP override]"
            if (
                chosen_ui.action_type == "end_turn"
                and self._sim.double_card_effect_cards == 0
                and not self._sim.has_armed_active_retrigger(same_turn_only=True)
                and live_rem_turns >= 2
            ):
                trouble_cards = [
                    a for a in legal_actions
                    if a.action_type == "play_card" and int((a.payload or {}).get("card_id") or 0) == 23
                ]
                if trouble_cards:
                    chosen_ui = trouble_cards[0]
                    override_note = " [Exile #23 眠気 instead of blank SKIP]"

        if is_sense_plan and self.cfg.prefer_double_effect_before_finisher and chosen_ui is not None:
            chosen_cid = int((chosen_ui.payload or {}).get("card_id") or 0)
            playable_cards = [
                a for a in legal_actions
                if a.action_type == "play_card" and int((a.payload or {}).get("card_id") or 0) != 23
            ]
            top_q_map = {str(nm): float(qv) for nm, _cnt, qv in (mcts_stats.get("top_actions") or [])}
            ui_to_aid_hold = {act.choice_id: aid for aid, act in aid_to_ui.items()}
            end_act = aid_to_ui.get(self._codec.end_turn_action_id) or next(
                (a for a in legal_actions if a.action_type == "end_turn"), None
            )

            if (
                hold_for_final_turns
                and chosen_ui.action_type == "play_card"
                and (
                    self._is_late_scaling_finisher_card(chosen_cid)
                    or (self._is_double_effect_enabler_card(chosen_cid) and has_unexhausted_813)
                )
            ):
                alt_cards = [
                    a for a in playable_cards
                    if not self._is_late_scaling_finisher_card(int((a.payload or {}).get("card_id") or 0))
                    and not (
                        self._is_double_effect_enabler_card(int((a.payload or {}).get("card_id") or 0))
                        and has_unexhausted_813
                    )
                ]
                if alt_cards:
                    best_alt = max(
                        alt_cards,
                        key=lambda a: (
                            self._early_card_priority_tier(a),
                            top_q_map.get(
                                self._codec.action_name(ui_to_aid_hold[a.choice_id]), -1e9
                            )
                            if a.choice_id in ui_to_aid_hold
                            else -1e9,
                        ),
                    )
                    chosen_ui = best_alt
                    override_note += " [Hold #814/#163 for last 2 turns]"
                else:
                    trouble_alt = next(
                        (
                            a for a in legal_actions
                            if a.action_type == "play_card" and int((a.payload or {}).get("card_id") or 0) == 23
                        ),
                        None,
                    )
                    if (
                        trouble_alt is not None
                        and live_rem_turns >= 2
                        and obs.stamina >= 4
                        and self._sim.double_card_effect_cards == 0
                        and not self._sim.has_armed_active_retrigger(same_turn_only=True)
                    ):
                        chosen_ui = trouble_alt
                        override_note += " [Hold #814/#163 -> Exile #23 眠気]"
                    elif end_act is not None:
                        chosen_ui = end_act
                        override_note += " [Hold #814/#163 for last 2 turns]"
            elif self._sim.double_card_effect_cards == 0:
                combo_163 = next(
                    (
                        a for a in playable_cards
                        if self._is_double_effect_enabler_card(int((a.payload or {}).get("card_id") or 0))
                    ),
                    None,
                )
                finisher_in_hand = next(
                    (
                        a for a in playable_cards
                        if self._is_late_scaling_finisher_card(int((a.payload or {}).get("card_id") or 0))
                    ),
                    None,
                )
                sim_gc = int(self._sim.buffs.get("goodConditionTurns", 0) or 0)
                obs_gc = (obs.buffs or {}).get("goodConditionTurns")
                # Allow #162/#163 -> #813/#814 whenever tracked goodConditionTurns >= 13, OR when HUD OCR was
                # occluded/blank in late turns (turns_remaining <= 2) while #814 itself is visually playable (>=12 好調).
                gc_ok_for_combo = (
                    sim_gc >= 13
                    or (
                        obs_gc is None
                        and live_rem_turns <= max(2, fin_window)
                        and finisher_in_hand is not None
                    )
                )
                chosen_is_finisher = (
                    chosen_ui.action_type == "play_card"
                    and self._is_late_scaling_finisher_card(chosen_cid)
                )
                chosen_is_free_play = (
                    chosen_ui.action_type == "play_card"
                    and (
                        "不耗行动点" in str(chosen_ui.description or "")
                        or any(
                            c.cfg.card_id == chosen_cid and self._sim.is_free_action_card(c)
                            for c in self._sim.hand
                        )
                    )
                )
                chosen_is_sb_drink = (
                    chosen_ui.action_type == "use_drink"
                    and self._score_buff_drink_info(int((chosen_ui.payload or {}).get("drink_id") or 0))[0]
                )
                if combo_163 is not None and gc_ok_for_combo:
                    if chosen_is_finisher:
                        chosen_ui = combo_163
                        override_note += " [Combo #162/#163->#814 2x]"
                    elif (
                        finisher_in_hand is not None
                        and live_rem_turns <= max(2, fin_window)
                        and not chosen_is_free_play
                        and not chosen_is_sb_drink
                        and not self._is_double_effect_enabler_card(chosen_cid)
                    ):
                        # Both #162/#163 and #813/#814 are playable together in final turns: fire #163->#814 now
                        # instead of spending the last action on a normal card and discarding #163!
                        chosen_ui = combo_163
                        override_note += " [Combo #162/#163->#814 2x]"
                elif (
                    combo_163 is None
                    and chosen_is_finisher
                    and finisher_in_hand is not None
                    and live_rem_turns <= 2
                    and gc_ok_for_combo
                    and live_hand_size < self._sim.MAX_HAND_SIZE
                    and len(self._sim.hand) < self._sim.MAX_HAND_SIZE
                    and any(c.cfg.base_id == 162 for z in (self._sim.draw_pile, self._sim.discard_pile) for c in z)
                ):
                    tutor_163_act = next(
                        (
                            a for a in legal_actions
                            if a.action_type == "use_drink"
                            and self._is_tutor_drink(int((a.payload or {}).get("drink_id") or 0))
                            and not _is_banned_drink(
                                (a.payload or {}).get("drink_id"),
                                str((a.payload or {}).get("name") or ""),
                                str(a.description or ""),
                                banned_ids=self.banned_drink_ids,
                            )
                        ),
                        None,
                    )
                    if tutor_163_act is not None:
                        chosen_ui = tutor_163_act
                        override_note += " [Combo #22->Tutor #163 before #814]"
            elif self._sim.double_card_effect_cards > 0:
                already_finisher = (
                    chosen_ui.action_type == "play_card"
                    and self._is_late_scaling_finisher_card(chosen_cid)
                )
                finisher_act = next(
                    (
                        a for a in playable_cards
                        if self._is_late_scaling_finisher_card(int((a.payload or {}).get("card_id") or 0))
                    ),
                    None,
                )
                chosen_did = int((chosen_ui.payload or {}).get("drink_id") or 0) if chosen_ui.action_type == "use_drink" else 0
                chosen_is_safe_drink = (
                    chosen_ui.action_type == "use_drink"
                    and not self._is_active_retrigger_drink(chosen_did)
                    and not _is_banned_drink(chosen_did, str(chosen_ui.description or ""), banned_ids=self.banned_drink_ids)
                )
                if not already_finisher and not chosen_is_safe_drink:
                    if finisher_act is not None:
                        chosen_ui = finisher_act
                        override_note += " [Armed 2x->#814]"
                    else:
                        tutor_act = next(
                            (
                                a for a in legal_actions
                                if a.action_type == "use_drink"
                                and self._is_tutor_drink(int((a.payload or {}).get("drink_id") or 0))
                                and not _is_banned_drink(
                                    (a.payload or {}).get("drink_id"),
                                    str((a.payload or {}).get("name") or ""),
                                    str(a.description or ""),
                                    banned_ids=self.banned_drink_ids,
                                )
                            ),
                            None,
                        )
                        if (
                            tutor_act is not None
                            and live_hand_size < self._sim.MAX_HAND_SIZE
                            and len(self._sim.hand) < self._sim.MAX_HAND_SIZE
                            and any(c.cfg.base_id == 813 for z in (self._sim.draw_pile, self._sim.discard_pile) for c in z)
                        ):
                            chosen_ui = tutor_act
                            override_note += " [Armed 2x->Tutor #814 via #22]"
                        elif (
                            live_rem_turns > 1
                            and len(self._sim.draw_pile) <= 3
                            and any(c.cfg.base_id == 813 for c in self._sim.draw_pile)
                            and chosen_ui.action_type == "play_card"
                            and end_act is not None
                        ):
                            crow_chosen = self.db.get_card_by_id(chosen_cid) if chosen_cid > 0 else None
                            chosen_rarity = str(crow_chosen.get("rarity") or "") if crow_chosen else ""
                            if chosen_rarity != "L":
                                chosen_ui = end_act
                                override_note += " [Carry 2x->rem1 #814]"

            final_chosen_cid = int((chosen_ui.payload or {}).get("card_id") or 0) if chosen_ui.action_type == "play_card" else 0
            if (
                chosen_ui.action_type == "play_card"
                and self._is_late_scaling_finisher_card(final_chosen_cid)
            ):
                sb_drinks = []
                for a in legal_actions:
                    if a.action_type != "use_drink":
                        continue
                    did = int((a.payload or {}).get("drink_id") or 0)
                    if _is_banned_drink(
                        did,
                        str((a.payload or {}).get("name") or ""),
                        str(a.description or ""),
                        banned_ids=self.banned_drink_ids,
                    ):
                        continue
                    is_sb, _dur, amt = self._score_buff_drink_info(did)
                    if is_sb:
                        dr_cfg_sb = next((d for d in self._sim.available_drinks if d.drink_id == did), None)
                        if (
                            dr_cfg_sb is not None
                            and live_rem_turns > 1
                            and self._sim.should_defer_drink_for_hand_cap(
                                dr_cfg_sb,
                                hand_size=live_hand_size,
                                has_playable_non_finisher=has_playable_non_fin,
                            )
                        ):
                            continue
                        sb_drinks.append((amt, did, a))
                if sb_drinks:
                    sb_drinks.sort(key=lambda item: (item[0], -item[1]), reverse=True)
                    _, sb_did, sb_act = sb_drinks[0]
                    chosen_ui = sb_act
                    override_note += f" [Pre-#814 ScoreBuff Drink #{sb_did}]"

        # Hard guard: never leave an unused free-action memory hook card (free_extra_use_first_play) unplayed
        # when about to spend the action on a non-free card or end_turn (and 2x / active retrigger is not armed).
        if (
            chosen_ui is not None
            and self._sim.double_card_effect_cards == 0
            and not self._sim.has_armed_active_retrigger(same_turn_only=True)
            and chosen_ui.action_type != "use_drink"
        ):
            chosen_cid_mem = int((chosen_ui.payload or {}).get("card_id") or 0) if chosen_ui.action_type == "play_card" else 0
            chosen_inst_mem = (
                next((c for c in self._sim.hand if c.cfg.card_id == chosen_cid_mem or c.cfg.base_id == chosen_cid_mem), None)
                if chosen_cid_mem > 0
                else None
            )
            chosen_already_free = bool(
                chosen_ui.action_type == "play_card"
                and (
                    (is_sense_plan and self._is_double_effect_enabler_card(chosen_cid_mem))
                    or (chosen_inst_mem is not None and self._sim.is_free_action_card(chosen_inst_mem))
                    or "不耗行动点" in str(chosen_ui.description or "")
                )
            )
            if not chosen_already_free:
                mem_free_act = None
                for a in legal_actions:
                    if a.action_type != "play_card":
                        continue
                    acid = int((a.payload or {}).get("card_id") or 0)
                    if acid <= 0 or acid == 23:
                        continue
                    inst_m = next((c for c in self._sim.hand if c.cfg.card_id == acid or c.cfg.base_id == acid), None)
                    if (
                        inst_m is not None
                        and self._sim.has_unused_memory_extra_use(inst_m)
                        and self._sim.is_safe_dominating_free_card(inst_m)
                    ):
                        mem_free_act = a
                        break
                if mem_free_act is not None:
                    chosen_ui = mem_free_act
                    override_note += " [Memory Free+1 Action]"

        def _is_card_held_now(card_id_chk: int) -> bool:
            if live_rem_turns > 1 and self._is_resource_zeroing_finisher_card(card_id_chk, plan=active_plan):
                return True
            if kimegao_hold_now and self._is_kimegao_burst_card_id(card_id_chk):
                return True
            if senobi_hold_now and self._is_senobi_delayed_burst_card_id(card_id_chk):
                return True
            if is_sense_plan and hold_for_final_turns and (
                self._is_late_scaling_finisher_card(card_id_chk)
                or (self._is_double_effect_enabler_card(card_id_chk) and has_unexhausted_813)
            ):
                return True
            if self._sim is not None and card_id_chk > 0:
                inst_h_chk = next(
                    (c for c in self._sim.hand if c.cfg.card_id == card_id_chk or c.cfg.base_id == card_id_chk),
                    None,
                )
                if inst_h_chk is not None and self._sim.should_hold_for_finisher(
                    card_cfg=inst_h_chk.cfg,
                    fin_window=fin_window,
                ):
                    return True
            return False

        def _rank_non_held_card(act_c: LegalAction) -> Tuple[int, float]:
            top_q_g = {str(nm): float(qv) for nm, _cnt, qv in (mcts_stats.get("top_actions") or [])}
            aid_c = next((aid for aid, a in aid_to_ui.items() if a.choice_id == act_c.choice_id), None)
            qv_c = top_q_g.get(self._codec.action_name(aid_c), -1e9) if aid_c is not None else -1e9
            return (self._early_card_priority_tier(act_c), qv_c)

        # Hard guard: hold #777/#778 for the last 5 turns (turns_remaining <= 5)
        # and #771/#772 for rem <= 6 so its 4-turn delayed burst lands before battle ends.
        if (
            chosen_ui is not None
            and chosen_ui.action_type == "play_card"
            and (
                (kimegao_hold_now and self._is_kimegao_burst_card_id(int((chosen_ui.payload or {}).get("card_id") or 0)))
                or (senobi_hold_now and self._is_senobi_delayed_burst_card_id(int((chosen_ui.payload or {}).get("card_id") or 0)))
            )
        ):
            non_held_cards_km = [
                a for a in legal_actions
                if a.action_type == "play_card"
                and int((a.payload or {}).get("card_id") or 0) != 23
                and not _is_card_held_now(int((a.payload or {}).get("card_id") or 0))
            ]
            trouble_alt_km = next(
                (a for a in legal_actions if a.action_type == "play_card" and int((a.payload or {}).get("card_id") or 0) == 23),
                None,
            )
            end_alt_km = next((a for a in legal_actions if a.action_type == "end_turn"), None)
            if non_held_cards_km:
                chosen_ui = max(non_held_cards_km, key=_rank_non_held_card)
            elif trouble_alt_km is not None and self._sim.is_trouble_exile_mandatory(turns_remaining=live_rem_turns):
                chosen_ui = trouble_alt_km
            elif end_alt_km is not None:
                chosen_ui = end_alt_km
            override_note += " [Hold Logic burst for late window]"

        # Hard guard: on Anomaly, respect plan_rules.should_hold_action (e.g. #440/#441 empty-hand anti-whiff,
        # draw-first ordering, #753/#754 hold-first ordering) even if unmapped fallback or policy selected it.
        if (
            active_plan == "anomaly"
            and chosen_ui is not None
            and chosen_ui.action_type == "play_card"
            and _is_card_held_now(int((chosen_ui.payload or {}).get("card_id") or 0))
        ):
            non_held_cards_ah = [
                a for a in legal_actions
                if a.action_type == "play_card"
                and int((a.payload or {}).get("card_id") or 0) != 23
                and not _is_card_held_now(int((a.payload or {}).get("card_id") or 0))
            ]
            trouble_alt_ah = next(
                (a for a in legal_actions if a.action_type == "play_card" and int((a.payload or {}).get("card_id") or 0) == 23),
                None,
            )
            end_alt_ah = next((a for a in legal_actions if a.action_type == "end_turn"), None)
            if non_held_cards_ah:
                chosen_ui = max(non_held_cards_ah, key=_rank_non_held_card)
            elif trouble_alt_ah is not None and self._sim.is_trouble_exile_mandatory(turns_remaining=live_rem_turns):
                chosen_ui = trouble_alt_ah
            elif end_alt_ah is not None:
                chosen_ui = end_alt_ah
            override_note += " [Hold card until valid target scope]"

        # Hard guard: hold #25 for #777/#778 (rem<=5) and #771/#772 (rem 5..6) while unexhausted.
        hold_d25_for_burst = bool(
            (has_unexhausted_senobi and (senobi_hold_now or (live_rem_turns == self._sim.SENOBI_PLAY_MAX_TURNS_REMAINING and self._sim.count_active_retrigger_drinks() <= 1 and not senobi_in_live_hand)))
            or (has_unexhausted_kimegao and kimegao_hold_now and not has_ready_senobi_combo)
        )
        if (
            chosen_ui is not None
            and hold_d25_for_burst
            and chosen_ui.action_type == "use_drink"
            and self._is_active_retrigger_drink(int((chosen_ui.payload or {}).get("drink_id") or 0))
        ):
            cur_uses_km = max(1, int(self._sim.card_uses_remaining))
            non_held_cards_d25 = [
                a for a in legal_actions
                if a.action_type == "play_card"
                and int((a.payload or {}).get("card_id") or 0) != 23
                and not _is_card_held_now(int((a.payload or {}).get("card_id") or 0))
            ]
            trouble_alt_d25 = next(
                (a for a in legal_actions if a.action_type == "play_card" and int((a.payload or {}).get("card_id") or 0) == 23),
                None,
            )
            safe_drinks_d25 = [
                a for a in legal_actions
                if a.action_type == "use_drink"
                and not self._is_active_retrigger_drink(int((a.payload or {}).get("drink_id") or 0))
                and not self._is_tutor_drink(int((a.payload or {}).get("drink_id") or 0))
                and not (int((a.payload or {}).get("drink_id") or 0) == 18 and live_playable_non_free <= cur_uses_km)
                and not (int((a.payload or {}).get("drink_id") or 0) == 21 and live_hand_size <= 0)
                and not (
                    self.cfg.prefer_double_effect_before_finisher
                    and (sb_info_d25 := self._score_buff_drink_info(int((a.payload or {}).get("drink_id") or 0)))[0]
                    and 0 < sb_info_d25[1] < 999
                    and live_rem_turns > sb_info_d25[1]
                )
                and not _is_banned_drink(
                    (a.payload or {}).get("drink_id"),
                    str((a.payload or {}).get("name") or ""),
                    str(a.description or ""),
                    banned_ids=self.banned_drink_ids,
                )
            ]
            end_alt_d25 = next((a for a in legal_actions if a.action_type == "end_turn"), None)
            if non_held_cards_d25:
                chosen_ui = max(non_held_cards_d25, key=_rank_non_held_card)
            elif trouble_alt_d25 is not None and self._sim.is_trouble_exile_mandatory(turns_remaining=live_rem_turns):
                chosen_ui = trouble_alt_d25
            elif safe_drinks_d25:
                chosen_ui = safe_drinks_d25[0]
            elif end_alt_d25 is not None:
                chosen_ui = end_alt_d25
            override_note += " [Hold #25 for Logic late burst]"

        # Hard guard: on Logic inside window, combo #25 -> #777/#778 (rem<=5) or #771/#772 (rem 5..6)
        # and avoid burning armed #25 on dead #771/#772 (rem<=4) if another active card exists.
        kimegao_act_guard = (
            next(
                (
                    a for a in legal_actions
                    if a.action_type == "play_card"
                    and self._is_kimegao_burst_card_id(int((a.payload or {}).get("card_id") or 0))
                ),
                None,
            )
            if (is_logic_plan and not kimegao_hold_now)
            else None
        )
        senobi_act_guard = (
            next(
                (
                    a for a in legal_actions
                    if a.action_type == "play_card"
                    and self._is_senobi_delayed_burst_card_id(int((a.payload or {}).get("card_id") or 0))
                ),
                None,
            )
            if (is_logic_plan and senobi_in_window_now)
            else None
        )
        burst_act_guard = kimegao_act_guard or senobi_act_guard
        if is_logic_plan and chosen_ui is not None:
            chosen_cid_g3 = int((chosen_ui.payload or {}).get("card_id") or 0) if chosen_ui.action_type == "play_card" else 0
            if self._sim.has_armed_active_retrigger(same_turn_only=True):
                if burst_act_guard is not None:
                    is_chosen_in_window_burst = (
                        chosen_ui.action_type == "play_card"
                        and (
                            (not kimegao_hold_now and self._is_kimegao_burst_card_id(chosen_cid_g3))
                            or (senobi_in_window_now and self._is_senobi_delayed_burst_card_id(chosen_cid_g3))
                        )
                    )
                    chosen_is_safe_pre_active_mental = False
                    if (
                        chosen_ui.action_type == "play_card"
                        and not is_chosen_in_window_burst
                        and chosen_cid_g3 > 0
                        and hasattr(self._sim.plan_rules, "can_play_free_mental_before_armed_active")
                    ):
                        chosen_inst_g3 = next(
                            (c for c in self._sim.hand if c.cfg.card_id == chosen_cid_g3 or c.cfg.base_id == chosen_cid_g3),
                            None,
                        )
                        burst_cid_g3 = int((burst_act_guard.payload or {}).get("card_id") or 0)
                        burst_inst_g3 = next(
                            (c for c in self._sim.hand if c.cfg.card_id == burst_cid_g3 or c.cfg.base_id == burst_cid_g3),
                            None,
                        )
                        if (
                            chosen_inst_g3 is not None
                            and burst_inst_g3 is not None
                            and self._sim.plan_rules.can_play_free_mental_before_armed_active(
                                self._sim, chosen_inst_g3, [burst_inst_g3]
                            )
                        ):
                            chosen_is_safe_pre_active_mental = True
                    if chosen_ui.action_type == "end_turn" or (
                        chosen_ui.action_type == "play_card"
                        and not is_chosen_in_window_burst
                        and not chosen_is_safe_pre_active_mental
                    ):
                        chosen_ui = burst_act_guard
                        override_note += " [Armed #25->Burst]"
                elif (
                    live_rem_turns < self._sim.SENOBI_PLAY_MIN_TURNS_REMAINING
                    and chosen_ui.action_type == "play_card"
                    and self._is_senobi_delayed_burst_card_id(chosen_cid_g3)
                ):
                    alt_active_g3 = [
                        a for a in legal_actions
                        if a.action_type == "play_card"
                        and self._is_non_l_active_card_id(int((a.payload or {}).get("card_id") or 0))
                        and not self._is_resource_zeroing_finisher_card(int((a.payload or {}).get("card_id") or 0), plan=active_plan)
                        and not self._is_senobi_delayed_burst_card_id(int((a.payload or {}).get("card_id") or 0))
                    ]
                    if alt_active_g3:
                        chosen_ui = alt_active_g3[0]
                        override_note += " [Avoid dead #771/#772 on armed #25]"
            elif self._sim.double_card_effect_cards == 0 and burst_act_guard is not None:
                d25_combo_act = None
                for a in legal_actions:
                    if a.action_type != "use_drink":
                        continue
                    did_g3 = int((a.payload or {}).get("drink_id") or 0)
                    if not self._is_active_retrigger_drink(did_g3):
                        continue
                    if drink25_reserved_locked:
                        continue
                    if _is_banned_drink(
                        did_g3,
                        str((a.payload or {}).get("name") or ""),
                        str(a.description or ""),
                        banned_ids=self.banned_drink_ids,
                    ):
                        continue
                    dr_cfg_g3 = next((d for d in self._sim.available_drinks if d.drink_id == did_g3), None)
                    if dr_cfg_g3 is not None and (
                        self._sim.can_drink25_combo_kimegao_now(dr_cfg_g3)
                        or self._sim.can_drink25_combo_senobi_now(dr_cfg_g3)
                    ):
                        d25_combo_act = a
                        break
                if d25_combo_act is not None:
                    chosen_inst_g3 = (
                        next((c for c in self._sim.hand if c.cfg.card_id == chosen_cid_g3 or c.cfg.base_id == chosen_cid_g3), None)
                        if chosen_cid_g3 > 0
                        else None
                    )
                    chosen_is_free_action = bool(
                        chosen_ui.action_type == "play_card"
                        and (
                            "不耗行动点" in str(chosen_ui.description or "")
                            or (chosen_inst_g3 is not None and self._sim.is_free_action_card(chosen_inst_g3))
                        )
                    )
                    is_naked_burst_play = (
                        chosen_ui.action_type == "play_card"
                        and (
                            (not kimegao_hold_now and self._is_kimegao_burst_card_id(chosen_cid_g3))
                            or (senobi_in_window_now and self._is_senobi_delayed_burst_card_id(chosen_cid_g3))
                        )
                    )
                    if is_naked_burst_play:
                        chosen_ui = d25_combo_act
                        override_note += " [Combo #25->Burst]"
                    elif (
                        live_rem_turns >= 2
                        and chosen_ui.action_type != "use_drink"
                        and not chosen_is_free_action
                        and (
                            kimegao_act_guard is not None
                            or self._sim.plan_rules.should_force_drink25_senobi_combo_now(self._sim)
                        )
                    ):
                        chosen_ui = d25_combo_act
                        override_note += " [Priority Combo #25->Burst]"

        # Final hard engine-rule guards:
        # 1. NEVER drink a tutor (#22 初星黒酢) or pure-draw drink when hand is already at 5-card cap.
        # 2. NEVER waste pure +1 use drink (#18) when playable non-free cards <= card_uses_remaining,
        #    or hand-upgrade drink (#21) on an empty hand.
        # 3. NEVER blank-SKIP (end_turn) when a playable trouble card (#23 眠気) can be exiled on rem>=2.
        if chosen_ui is not None and chosen_ui.action_type == "use_drink":
            chosen_did_cap = int((chosen_ui.payload or {}).get("drink_id") or 0)
            dr_cfg_cap = next((d for d in self._sim.available_drinks if d.drink_id == chosen_did_cap), None)
            rules_cap = self._sim.plan_rules
            forbidden_by_cap = (
                live_hand_size >= self._sim.MAX_HAND_SIZE
                and (
                    (is_sense_plan and self._is_tutor_drink(chosen_did_cap))
                    or (dr_cfg_cap is not None and not self._sim.can_use_drink(dr_cfg_cap, hand_size=live_hand_size))
                )
            )
            cur_uses_live = max(1, int(self._sim.card_uses_remaining))
            forbidden_by_waste = (
                (
                    dr_cfg_cap is not None
                    and (
                        not self._sim.can_use_drink(dr_cfg_cap, hand_size=live_hand_size)
                        or (rules_cap.is_pure_extra_use_drink(dr_cfg_cap) and live_playable_non_free <= cur_uses_live)
                        or (rules_cap.is_hand_upgrade_drink(dr_cfg_cap) and live_hand_size <= 0)
                    )
                )
                or (chosen_did_cap == 18 and live_playable_non_free <= cur_uses_live)
                or (is_sense_plan and chosen_did_cap == 21 and live_hand_size <= 0)
            )
            if forbidden_by_cap or forbidden_by_waste or (
                drink25_reserved_locked and self._is_active_retrigger_drink(chosen_did_cap)
            ):
                safe_alt_cards = [
                    a for a in legal_actions
                    if a.action_type == "play_card"
                    and int((a.payload or {}).get("card_id") or 0) != 23
                    and not _is_card_held_now(int((a.payload or {}).get("card_id") or 0))
                ]
                trouble_alt_cap = [
                    a for a in legal_actions
                    if a.action_type == "play_card" and int((a.payload or {}).get("card_id") or 0) == 23
                ]
                safe_alt_drinks = [
                    a for a in legal_actions
                    if a.action_type == "use_drink"
                    and int((a.payload or {}).get("drink_id") or 0) != chosen_did_cap
                    and not (int((a.payload or {}).get("drink_id") or 0) == 18 and live_playable_non_free <= cur_uses_live)
                    and not (is_sense_plan and int((a.payload or {}).get("drink_id") or 0) == 21 and live_hand_size <= 0)
                    and not (is_sense_plan and self._is_tutor_drink(int((a.payload or {}).get("drink_id") or 0)))
                    and not self._is_active_retrigger_drink(int((a.payload or {}).get("drink_id") or 0))
                    and not _is_banned_drink(
                        (a.payload or {}).get("drink_id"),
                        str((a.payload or {}).get("name") or ""),
                        str(a.description or ""),
                        banned_ids=self.banned_drink_ids,
                    )
                    and not any(
                        d.drink_id == int((a.payload or {}).get("drink_id") or 0)
                        and (
                            not self._sim.can_use_drink(d, hand_size=live_hand_size)
                            or (rules_cap.is_pure_extra_use_drink(d) and live_playable_non_free <= cur_uses_live)
                            or (rules_cap.is_hand_upgrade_drink(d) and live_hand_size <= 0)
                        )
                        for d in self._sim.available_drinks
                    )
                ]
                alt_end = next((a for a in legal_actions if a.action_type == "end_turn"), None)
                rule_lbl = (
                    "Reserved Drink #25 for Exam 2"
                    if (drink25_reserved_locked and self._is_active_retrigger_drink(chosen_did_cap))
                    else ("Blocked draw/tutor drink at 5-card cap" if forbidden_by_cap else f"Blocked wasteful drink #{chosen_did_cap}")
                )
                if safe_alt_cards:
                    chosen_ui = safe_alt_cards[0]
                    override_note += f" [Engine Rule: {rule_lbl}->Play card]"
                elif trouble_alt_cap and self._sim.is_trouble_exile_mandatory(turns_remaining=live_rem_turns):
                    chosen_ui = trouble_alt_cap[0]
                    override_note += f" [Engine Rule: {rule_lbl}->Exile #23]"
                elif safe_alt_drinks:
                    chosen_ui = safe_alt_drinks[0]
                    override_note += f" [Engine Rule: {rule_lbl}->Other drink]"
                elif alt_end is not None:
                    chosen_ui = alt_end
                    override_note += f" [Engine Rule: {rule_lbl}->End turn]"

        if (
            chosen_ui is not None
            and chosen_ui.action_type == "end_turn"
            and not has_active_turn_skip_trigger
            and self._sim.is_trouble_exile_mandatory(turns_remaining=live_rem_turns)
        ):
            trouble_exile_act = next(
                (
                    a for a in legal_actions
                    if a.action_type == "play_card" and int((a.payload or {}).get("card_id") or 0) == 23
                ),
                None,
            )
            if trouble_exile_act is not None:
                chosen_ui = trouble_exile_act
                override_note += " [Engine Rule: Exile #23 眠気 instead of SKIP]"

        if chosen_ui is not None and chosen_ui.action_type == "play_card":
            chosen_p = chosen_ui.payload or {}
            chosen_cid_f = int(chosen_p.get("card_id") or 0)
            chosen_base_f = int(chosen_p.get("base_id") or 0)
            same_name_cands = [
                a for a in legal_actions
                if a.action_type == "play_card"
                and (
                    (chosen_cid_f > 0 and int((a.payload or {}).get("card_id") or 0) == chosen_cid_f)
                    or (chosen_base_f > 0 and int((a.payload or {}).get("base_id") or 0) == chosen_base_f)
                )
            ]
            if len(same_name_cands) > 1:
                best_dup = max(same_name_cands, key=self._play_card_dup_priority)
                if self._play_card_dup_priority(best_dup) > self._play_card_dup_priority(chosen_ui):
                    chosen_ui = best_dup
                    override_note += " [Prefer Customized Same-Name Card]"

        q_best = float(mcts_stats.get("best_q_score", 0.0))
        ismcts_be = str(
            mcts_stats.get("backend")
            or self._last_ismcts_backend
            or self.cfg.ismcts_backend
        )
        ismcts_ms = mcts_stats.get("elapsed_ms", self._last_ismcts_elapsed_ms)
        ismcts_ms_str = f"{float(ismcts_ms):.1f}" if ismcts_ms is not None else "?"
        reason = (
            f"PPO+ISMCTS(T{self._sim.turn}/rem={self._sim.turns_remaining}, "
            f"simQ={q_best:,.0f}, ismctsBackend={ismcts_be}, ismctsMs={ismcts_ms_str}, "
            f"act={chosen_ui.description}){override_note}"
        )
        logger.info(
            "[LiveBattlePlanner] T%d/rem=%d act=%s simQ=%.0f ismctsBackend=%s ismctsMs=%s%s",
            self._sim.turn,
            self._sim.turns_remaining,
            chosen_ui.description,
            q_best,
            ismcts_be,
            ismcts_ms_str,
            override_note,
        )
        return chosen_ui.choice_id, reason, mcts_stats

    def notify_action_executed(self, action: Optional[LegalAction]) -> None:
        """Advance internal simulator state to preserve trigger counters and memory limits across live steps."""
        if action is None or self._sim is None or self._sim.turns_remaining <= 0:
            return
        try:
            sim = self._sim
            pre_turn = sim.turn
            pre_rem = sim.turns_remaining
            pre_raw_rem = self._last_raw_obs_turns_remaining
            pre_uses = sim.card_uses_remaining
            pre_double = sim.double_card_effect_cards
            pre_cards_used = sim.cards_used
            pre_active_used = sim.active_cards_used
            pre_extra_turns = int(getattr(sim, "extra_turns_granted", 0) or 0)
            pre_hand_bases = [c.cfg.base_id for c in sim.hand]
            pre_score = int(sim.score or 0)
            pre_genki = int(sim.genki or 0)
            pre_stamina = int(sim.stamina or 0)
            pre_gi = int(sim.buffs.get("goodImpressionTurns", 0) or 0)
            pre_turn_attr = self._last_live_turn_attr

            if action.action_type == "play_card":
                cid = int((action.payload or {}).get("card_id") or 0)
                idx = next((i for i, inst in enumerate(sim.hand) if inst.cfg.card_id == cid), None)
                if idx is None:
                    idx = next((i for i, inst in enumerate(sim.hand) if inst.cfg.base_id == cid), None)
                if idx is not None and sim.can_play_card(sim.hand[idx]):
                    inst = sim.hand[idx]
                    dsl_l = (inst.cfg.dsl_actions or "").lower()
                    is_extra_turn = (
                        "turnsremaining+=" in dsl_l
                        or inst.cfg.card_id in (170, 171, 728, 954, 955)
                    )
                    non_phased_dsl = strip_phased_dsl_blocks(dsl_l)
                    pre_base_in_hand = pre_hand_bases.count(inst.cfg.base_id)
                    total_base_copies = sum(
                        1
                        for zone in (sim.hand, sim.draw_pile, sim.discard_pile, sim.exhaust_pile)
                        for zc in zone
                        if zc.cfg.base_id == inst.cfg.base_id
                    )
                    pre_p_trig = dict(sim.p_item_trigger_counts)
                    sim.step("card", idx)
                    p_item_drew = any(
                        it.mode == "stage"
                        and sim.p_item_trigger_counts.get(it.item_id, 0) > pre_p_trig.get(it.item_id, 0)
                        and (
                            int(getattr(it, "grant_draw_cards", 0) or 0) > 0
                            or any(
                                tok in str(getattr(it, "dsl_effects", "") or "").lower()
                                for tok in ("drawcard", "exchangehand", "addrandomupgraded", "moverandomtohand")
                            )
                        )
                        for it in (sim.config.p_items or ())
                    )
                    has_draw = (
                        any(
                            tok in non_phased_dsl
                            for tok in (
                                "drawcard",
                                "exchangehand",
                                "addrandomupgraded",
                                "moverandomtohand",
                            )
                        )
                        or int(getattr(inst.cfg, "memory_draw_on_play", 0) or 0) > 0
                        or p_item_drew
                    )
                    p_item_cleared_genki = any(
                        it.mode == "stage"
                        and sim.p_item_trigger_counts.get(it.item_id, 0) > pre_p_trig.get(it.item_id, 0)
                        and bool(getattr(it, "clear_genki_on_trigger", False))
                        for it in (sim.config.p_items or ())
                    )
                    zeroes_genki = bool(
                        "genki=0" in non_phased_dsl.replace(" ", "")
                        or inst.cfg.base_id == 152
                        or p_item_cleared_genki
                    )
                    dsl_cost_l = (inst.cfg.dsl_cost or "").lower()
                    card_has_score = bool("score+=" in non_phased_dsl or inst.cfg.card_type == "active")
                    card_has_genki = bool("genki+=" in non_phased_dsl)
                    card_has_heal = bool("stamina+=" in non_phased_dsl or "fixedstamina+=" in non_phased_dsl)
                    card_spends_gi = bool("goodimpressionturns-=" in dsl_cost_l or "goodimpressionturns-=" in non_phased_dsl)
                    self._pending_step_feedback = {
                        "action_type": "play_card",
                        "card_id": inst.cfg.card_id,
                        "base_id": inst.cfg.base_id,
                        "limit_count": inst.cfg.limit_count,
                        "is_double_enabler": self._is_double_effect_enabler_card(inst.cfg.card_id),
                        "is_extra_turn": is_extra_turn,
                        "zeroes_genki": zeroes_genki,
                        "has_draw": has_draw,
                        "card_has_score": card_has_score,
                        "card_has_genki": card_has_genki,
                        "card_has_heal": card_has_heal,
                        "card_spends_gi": card_spends_gi,
                        "pre_base_in_hand": max(1, pre_base_in_hand),
                        "total_base_copies": max(1, total_base_copies),
                        "pre_turn": pre_turn,
                        "pre_rem": pre_rem,
                        "pre_raw_rem": pre_raw_rem,
                        "pre_uses": pre_uses,
                        "pre_double": pre_double,
                        "pre_cards_used": pre_cards_used,
                        "pre_active_used": pre_active_used,
                        "pre_extra_turns": pre_extra_turns,
                        "pre_hand_bases": pre_hand_bases,
                        "pre_score": pre_score,
                        "pre_genki": pre_genki,
                        "pre_stamina": pre_stamina,
                        "pre_gi": pre_gi,
                        "pre_turn_attr": pre_turn_attr,
                        "sim_advanced_turn": bool(sim.turn > pre_turn),
                    }
            elif action.action_type == "use_drink":
                did = int((action.payload or {}).get("drink_id") or 0)
                idx = next((i for i, dr in enumerate(sim.available_drinks) if dr.drink_id == did), None)
                if idx is not None:
                    dr_dsl_l = (sim.available_drinks[idx].dsl_actions or "").lower()
                    drink_is_extra_turn = did == 28 or "turnsremaining+=" in dr_dsl_l
                    sim.step("drink", idx)
                    self._pending_step_feedback = {
                        "action_type": "use_drink",
                        "is_extra_turn": drink_is_extra_turn,
                        "pre_turn": pre_turn,
                        "pre_rem": pre_rem,
                        "pre_raw_rem": pre_raw_rem,
                        "pre_extra_turns": pre_extra_turns,
                        "pre_hand_bases": pre_hand_bases,
                        "sim_advanced_turn": False,
                    }
            elif action.action_type == "end_turn":
                sim.step("end_turn", -1)
                self._pending_step_feedback = {
                    "action_type": "end_turn",
                    "is_extra_turn": False,
                    "pre_turn": pre_turn,
                    "pre_rem": pre_rem,
                    "pre_raw_rem": pre_raw_rem,
                    "pre_extra_turns": pre_extra_turns,
                    "pre_hand_bases": pre_hand_bases,
                    "pre_turn_attr": pre_turn_attr,
                    "sim_advanced_turn": bool(sim.turn > pre_turn),
                }
            if self._active_tracker is not None and hasattr(self._active_tracker, "sync_from_battle_simulator"):
                self._active_tracker.sync_from_battle_simulator(sim)
        except Exception:
            # Keep live runner resilient even if UI execution differed slightly
            pass

    def notify_cards_moved(
        self,
        card_ids: Sequence[int],
        *,
        destination: str = "hand",
        source: str = "deck_or_discard",
    ) -> None:
        """Synchronize internal simulator held_pile when live UI confirms 移動する / 保留へ移動.

        Safely handles all in-battle selection destinations:
        - `"held"`: moves confirmed cards into `sim.held_pile` (cap 2 FIFO -> discard_pile).
        - `"hand"`, `"use_selected"`, `"buff_selected"`: safe no-op (hand/play/buff state resyncs
          directly from live HUD without polluting `held_pile`).
        """
        if self._sim is None or not card_ids:
            return
        try:
            sim = self._sim
            dest_l = str(destination or "hand").strip().lower()
            src_l = str(source or "deck_or_discard").strip().lower()
            if dest_l in ("hand", "use_selected", "buff_selected") or dest_l != "held":
                return
            search_piles = (
                (sim.hand, sim.draw_pile, sim.discard_pile)
                if src_l == "hand"
                else (sim.draw_pile, sim.discard_pile, sim.hand)
            )
            for raw_cid in card_ids:
                cid = int(raw_cid or 0)
                if cid <= 0:
                    continue
                if any(hc.cfg.card_id == cid for hc in sim.held_pile):
                    continue
                row = self.db.get_card_by_id(cid)
                base_id = int(row.get("base_id") or cid) if row else cid
                moved_inst: Optional[CardInstance] = None
                for pile in search_piles:
                    idx = next((i for i, c in enumerate(pile) if c.cfg.card_id == cid), None)
                    if idx is None:
                        idx = next((i for i, c in enumerate(pile) if c.cfg.base_id == base_id), None)
                    if idx is not None:
                        moved_inst = pile[idx]
                        sim._remove_from_zone(pile, moved_inst)
                        break
                if moved_inst is None:
                    cfg_new = _make_card_config(self.db, cid)
                    new_uid = sim.next_uid
                    sim.next_uid += 1
                    moved_inst = CardInstance(uid=new_uid, cfg=cfg_new)
                    sim._all_instances[new_uid] = moved_inst
                sim.held_pile.append(moved_inst)
                while len(sim.held_pile) > 2:
                    evicted = sim.held_pile.pop(0)
                    sim.discard_pile.append(evicted)
        except Exception:
            pass

    def reconcile_hold_upto_selection(
        self,
        *,
        pre_held_card_ids: Sequence[int],
        newly_moved_card_ids: Sequence[int],
        source_card_id: int = 0,
        source_base_id: int = 0,
    ) -> None:
        """Reconcile `sim.held_pile` and #753/#754 `target:held` growth with the actual live UI selection.

        Called after live UI either skips (`✕ キャンセル`, `newly_moved_card_ids=[]`) or confirms
        1-2 cards on `holdSelectedUpto` (#753/#754), ensuring `sim.held_pile` matches
        `(pre_held_card_ids + newly_moved_card_ids)[-2:]` and `g.scoreTimes`/`g.cost` reflect
        the cards actually buffed in the real game.
        """
        if self._sim is None:
            return
        try:
            sim = self._sim
            expected_cids = [int(c) for c in list(pre_held_card_ids) + list(newly_moved_card_ids) if int(c or 0) > 0][-2:]
            current_cids = [int(c.cfg.card_id) for c in sim.held_pile]
            if current_cids == expected_cids:
                return
            is_753 = int(source_base_id or 0) == 753 or int(source_card_id or 0) in (753, 754)
            cost_delta = -6.0 if int(source_card_id or 0) == 753 else -2.0

            # Identify currently held instances that shouldn't be in expected_cids
            kept_uids: set[int] = set()
            final_held: List[CardInstance] = []
            # First match instances already in sim.held_pile in expected order
            pool_held = list(sim.held_pile)
            for cid in expected_cids:
                hit = next((c for c in pool_held if c.cfg.card_id == cid and c.uid not in kept_uids), None)
                if hit is None:
                    row = self.db.get_card_by_id(cid)
                    bid = int(row.get("base_id") or cid) if row else cid
                    hit = next((c for c in pool_held if c.cfg.base_id == bid and c.uid not in kept_uids), None)
                if hit is not None:
                    kept_uids.add(hit.uid)
                    final_held.append(hit)
                else:
                    # Pull from discard/draw/hand (or construct if missing)
                    row = self.db.get_card_by_id(cid)
                    bid = int(row.get("base_id") or cid) if row else cid
                    found: Optional[CardInstance] = None
                    for pile in (sim.discard_pile, sim.draw_pile, sim.hand):
                        idx = next((i for i, c in enumerate(pile) if c.cfg.card_id == cid), None)
                        if idx is None:
                            idx = next((i for i, c in enumerate(pile) if c.cfg.base_id == bid), None)
                        if idx is not None:
                            found = pile[idx]
                            sim._remove_from_zone(pile, found)
                            break
                    if found is None:
                        cfg_new = _make_card_config(self.db, cid)
                        new_uid = sim.next_uid
                        sim.next_uid += 1
                        found = CardInstance(uid=new_uid, cfg=cfg_new)
                        sim._all_instances[new_uid] = found
                    if is_753:
                        if found.cfg._has_score_action:
                            found.growth["g.scoreTimes"] = float(found.growth.get("g.scoreTimes", 0.0) or 0.0) + 1.0
                        found.growth["g.cost"] = float(found.growth.get("g.cost", 0.0) or 0.0) + cost_delta
                    kept_uids.add(found.uid)
                    final_held.append(found)

            # Roll back predicted #753/#754 buff on displaced cards that were NOT actually moved in live UI
            for old_c in pool_held:
                if old_c.uid not in kept_uids:
                    if is_753:
                        if old_c.cfg._has_score_action:
                            old_c.growth["g.scoreTimes"] = max(
                                0.0, float(old_c.growth.get("g.scoreTimes", 0.0) or 0.0) - 1.0
                            )
                        old_c.growth["g.cost"] = float(old_c.growth.get("g.cost", 0.0) or 0.0) - cost_delta
                    sim.discard_pile.append(old_c)

            sim.held_pile = final_held[-2:]
        except Exception:
            pass
