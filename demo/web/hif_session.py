"""
H.I.F Workbench Backend Session Manager for the Gakumas Web UI.

Manages:
- 3-profession (sense / logic / anomaly) P-Idol selection & full catalog queries
- Auto / Manual / Hybrid loadout configuration (skills, P-items, stats)
- Manual H.I.F Memory hooks + 4-slot memory cards & passive bonuses + wiki presets
- Produce preferences (priority / avoid / keep cards, score deltas, preferred / banned drinks)
- Live ADB preview, library JSON import/export, and background H.I.F automation runner + SSE updates
"""

from __future__ import annotations

from datetime import datetime
import io
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from demo.core.db import GakumasDB
from demo.core.hif_catalog import (
    HIF_MEMORY_ABILITY_TEMPLATES,
    PLAN_METADATA,
    ProducePreferences,
    build_hif_memory_catalog,
)
from demo.core.idol_guides import (
    P_IDOL_GUIDE_REGISTRY,
    derive_stat_order_from_stats,
    get_default_idol_stats,
    get_idol_stat_order,
    get_p_idol_guide,
)
from demo.core.scenarios import SCENARIO_REGISTRY
from demo.env_bootstrap import get_configs_dir, get_logs_dir
from demo.maa_bridge.adb_controller import AdbConfig, AdbController
from demo.maa_bridge.mumu_ipc_controller import (
    MuMuIpcConfig,
    MuMuIpcController,
    discover_mumu_instances,
)
from demo.maa_bridge.runner import StepResult
from demo.run_hif_local import build_local_hif_runner, close_runner_outputs
from demo.sim.live_battle_planner import (
    VALID_ISMCTS_BACKENDS,
    VALID_PPO_BACKENDS,
    get_default_ppo_backend_status,
    normalize_ismcts_backend,
    normalize_ppo_backend,
)
from demo.vision.loadout_scanner import KNOWN_P_ITEM_DEFS

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_ASSET_ROOTS = (
    (PROJECT_ROOT / "cards").resolve(),
    (PROJECT_ROOT / "drinks").resolve(),
    (PROJECT_ROOT / "p_items").resolve(),
)

_LEGACY_P_ITEM_ICON_ID_MAP: Dict[int, int] = {
    9136: 416,
    91361: 417,
    9139: 424,
    9140: 295,
    9141: 239,
    9142: 124,
    27092: 346,
}

_P_ITEM_NAME_TO_ICON_ID: Dict[str, int] = {
    "最初の鳥": 390,
    "最初の鳥+": 391,
    "星々を統べる輝き": 508,
    "ほっこりまんぷく": 124,
    "ほっこりまんぶく": 124,
}
_KNOWN_P_ITEM_BY_ID: Dict[int, Dict[str, Any]] = {
    int(d["item_id"]): d for d in KNOWN_P_ITEM_DEFS
}
for _pdef in KNOWN_P_ITEM_DEFS:
    _pname = str(_pdef.get("name") or "").strip()
    if _pname and _pname not in _P_ITEM_NAME_TO_ICON_ID:
        _raw_pid = int(_pdef["item_id"])
        _icon_id = int(_pdef.get("icon_item_id") or _LEGACY_P_ITEM_ICON_ID_MAP.get(_raw_pid, _raw_pid))
        _P_ITEM_NAME_TO_ICON_ID[_pname] = _icon_id


def _resolve_p_item_icon_url(item_id: Optional[int], canonical_name: str = "") -> Optional[str]:
    cand_id: Optional[int] = None
    if item_id is not None:
        raw_id = int(item_id)
        pdef = _KNOWN_P_ITEM_BY_ID.get(raw_id)
        if pdef is not None and pdef.get("icon_item_id") is not None:
            cand_id = int(pdef["icon_item_id"])
        elif raw_id in _LEGACY_P_ITEM_ICON_ID_MAP:
            cand_id = _LEGACY_P_ITEM_ICON_ID_MAP[raw_id]
        else:
            cand_id = raw_id
    if cand_id is not None:
        url = to_asset_url(f"p_items/icons/{cand_id}.png")
        if url:
            return url
    nm = str(canonical_name or "").strip()
    if nm and nm in _P_ITEM_NAME_TO_ICON_ID:
        return to_asset_url(f"p_items/icons/{_P_ITEM_NAME_TO_ICON_ID[nm]}.png")
    return None


def now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def to_asset_url(raw_path: Optional[str]) -> Optional[str]:
    """Convert a card/drink local path into a safe read-only /assets/... URL."""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    for root in ALLOWED_ASSET_ROOTS:
        if resolved.is_relative_to(root) and resolved.is_file():
            rel = resolved.relative_to(PROJECT_ROOT.resolve())
            return f"/assets/{rel.as_posix()}"
    return None


def encode_png(frame_rgb: np.ndarray) -> Tuple[bytes, int, int]:
    """Encode an RGB uint8 numpy frame as PNG bytes and return (bytes, width, height)."""
    if frame_rgb.ndim == 2:
        img = Image.fromarray(frame_rgb, mode="L").convert("RGB")
    else:
        img = Image.fromarray(frame_rgb[:, :, :3].astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    w, h = img.size
    return buf.getvalue(), w, h


def _load_placeholder_font(size: int, bold: bool = False):
    """Best-effort CJK-capable font for the idle preview; falls back to PIL's default."""
    candidates = (
        ["msyhbd.ttc", "msyh.ttc"] if bold else ["msyh.ttc"]
    ) + ["NotoSansCJK-Regular.ttc", "PingFang.ttc", "arial.ttf"]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except (OSError, IOError):
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _default_placeholder_png() -> Tuple[bytes, int, int]:
    w, h = 540, 960
    img = Image.new("RGB", (w, h), (18, 20, 26))
    draw = ImageDraw.Draw(img)
    # soft phone-screen frame
    draw.rounded_rectangle([24, 24, w - 24, h - 24], radius=28, outline=(46, 52, 64), width=2)
    # play glyph inside a circle (brand orange)
    cx, cy, r = w // 2, h // 2 - 70, 54
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(251, 146, 60), width=4)
    draw.polygon([(cx - 16, cy - 26), (cx - 16, cy + 26), (cx + 28, cy)], fill=(251, 146, 60))

    title_font = _load_placeholder_font(30, bold=True)
    sub_font = _load_placeholder_font(20)
    lines = [
        ("等待实机画面", title_font, (232, 234, 239), cy + r + 44),
        ("点击「抓取实机画面预览」或启动 H.I.F 自动化", sub_font, (154, 163, 178), cy + r + 96),
    ]
    for text, font, fill, y in lines:
        try:
            tw = draw.textlength(text, font=font)
        except Exception:
            tw = len(text) * 10
        draw.text(((w - tw) / 2, y), text, fill=fill, font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), w, h


def _empty_memory_slots() -> List[Dict[str, Any]]:
    return [
        {"slot": idx, "label": f"メモリー #{idx}", "owner_name": "", "passives": []}
        for idx in range(1, 5)
    ]


_DSL_VAR_LABELS = {
    "g.score": "パラメータ",
    "score": "パラメータ",
    "g.scoreTimes": "打点段数",
    "g.cost": "コスト軽減",
    "g.typedCost": "タイプ消費軽減",
    "g.goodImpressionTurns": "好印象",
    "goodImpressionTurns": "好印象",
    "g.motivation": "やる気",
    "motivation": "やる気",
    "g.genki": "元気",
    "genki": "元気",
    "fixedGenki": "固定元気",
    "g.goodConditionTurns": "好調",
    "goodConditionTurns": "好調",
    "g.perfectConditionTurns": "絶好調",
    "perfectConditionTurns": "絶好調",
    "g.concentration": "集中",
    "concentration": "集中",
    "g.fullPowerCharge": "全力値",
    "fullPowerCharge": "全力値",
    "cardUsesRemaining": "スキル使用数",
}


def _humanize_dsl_clause(clause: str) -> str:
    txt = str(clause or "").strip()
    if not txt:
        return ""
    txt = re.sub(r"^at:[a-zA-Z0-9_]+\{(.+)\}$", r"\1", txt)
    txt = re.sub(r"^if:[^\{]+\{(.+)\}$", r"\1", txt)
    parts: List[str] = []
    for sub in [s.strip() for s in txt.split(";") if s.strip()]:
        m_cost = re.match(r"^(g\.cost|g\.typedCost)\+=(\d+)$", sub)
        if m_cost:
            lbl = "コスト" if m_cost.group(1) == "g.cost" else "固有消費"
            parts.append(f"{lbl}-{m_cost.group(2)}")
            continue
        m_op = re.match(r"^([a-zA-Z0-9_\.]+)(\+=|-=|\*=|=)([\d\.]+)$", sub)
        if m_op:
            var_k, op_s, val_s = m_op.group(1), m_op.group(2), m_op.group(3)
            lbl = _DSL_VAR_LABELS.get(var_k, var_k.replace("g.", ""))
            sign = "+" if op_s == "+=" else ("-" if op_s == "-=" else ("×" if op_s == "*=" else "="))
            parts.append(f"{lbl}{sign}{val_s}")
            continue
        if sub == "drawCard":
            parts.append("カード+1枚引く")
            continue
        m_ps = re.match(r"^preserveSwitch\((\d+)\)$", sub)
        if m_ps:
            parts.append(f"温存切替({m_ps.group(1)}段階)")
            continue
        parts.append(sub)
    return " / ".join(parts)


def _summarize_customization(crow: Dict[str, Any]) -> str:
    if int(crow.get("force_initial_hand") or 0) == 1:
        return "開始時手札に入る（开局固定上手）"
    if crow.get("limit_count") is not None and int(crow["limit_count"]) == 0:
        return "レッスン中1回の制限削除（解除本场限1）"

    raw_patches = crow.get("parsed_patches_json")
    try:
        patches = json.loads(raw_patches) if isinstance(raw_patches, str) else (raw_patches or [])
    except Exception:
        patches = []

    max_lvl = max(1, int(crow.get("max_level") or 1))
    if max_lvl > 1 and isinstance(patches, list) and patches:
        by_lvl: Dict[int, List[str]] = {}
        for p in patches:
            if not isinstance(p, dict):
                continue
            lv = int(p.get("level") or 1)
            acts = p.get("actions") or []
            for a in acts:
                if isinstance(a, dict) and a.get("lhs") and a.get("rhs"):
                    rhs_v = a["rhs"].get("value") if isinstance(a["rhs"], dict) else None
                    if rhs_v is not None:
                        clause = f"{a['lhs']}{a.get('op', '+=')}{rhs_v}"
                        by_lvl.setdefault(lv, []).append(_humanize_dsl_clause(clause))
        if by_lvl:
            segs = [f"Lv{lv}: {'・'.join(txts)}" for lv, txts in sorted(by_lvl.items())]
            return " ｜ ".join(segs)

    dsl_eff = str(crow.get("dsl_effects") or "").strip()
    dsl_act = str(crow.get("dsl_actions") or "").strip()
    dsl_cond = str(crow.get("dsl_conditions") or "").strip()
    pieces: List[str] = []
    if dsl_act:
        pieces.append(_humanize_dsl_clause(dsl_act))
    if dsl_eff:
        pieces.append(_humanize_dsl_clause(dsl_eff))
    if dsl_cond and not pieces:
        pieces.append(f"条件変更: {dsl_cond}")
    return " / ".join(p for p in pieces if p) or str(crow.get("name") or "")


class HifWorkbenchSession:
    """Thread-safe configuration, manual memory/preference state, and live runner manager."""

    def __init__(
        self,
        db: GakumasDB,
        broadcast_fn: Callable[[str, Optional[Dict[str, Any]]], None],
        *,
        logs_dir: Optional[str | Path] = None,
        configs_dir: Optional[str | Path] = None,
        persist_settings: bool = False,
    ):
        self.db = db
        self._broadcast = broadcast_fn
        self.lock = threading.RLock()
        self.logs_dir: Path = get_logs_dir(logs_dir, app_root=PROJECT_ROOT, create=False)
        self.configs_dir: Path = get_configs_dir(configs_dir, app_root=PROJECT_ROOT, create=False)
        self.persist_settings: bool = bool(persist_settings)

        self.selected_plan: str = "logic"
        self.selected_p_idol_id: Optional[int] = None
        self.loadout_mode: str = "hybrid"  # 'auto' | 'manual' | 'hybrid'

        self.run_config: Dict[str, Any] = {
            "controller_mode": "mumu_ipc",  # 'mumu_ipc' | 'adb'
            "mumu_path": "",
            "mumu_instance_index": 0,
            "mumu_display_id": 0,
            "humanize_input": True,
            "adb_host": "127.0.0.1",
            "adb_port": 16384,
            "scenario_id": "hif_honsen",
            "max_steps": 450,
            "delay": 0.5,
            "ppo_episodes": 2000,
            "ppo_backend": "auto",  # 'auto' | 'rust' | 'python'
            "ismcts_backend": "auto",  # 'auto' | 'rust' | 'python'
            "ismcts_sims": 64,
            "stop_on_home_return": True,
            "async_pretrain_after_shop": True,
            "library_out": "",
            "csv_out": "",
            "debug_dir": "",
        }

        self.deck_ids: List[int] = []
        self.p_items: List[Dict[str, Any]] = []
        self.idol_stats: Dict[str, int] = {"vocal": 2400, "dance": 1400, "visual": 1800}

        self.card_memory_hooks: Dict[int, Dict[str, Any]] = {}
        self.card_customizations: Dict[int, Dict[str, Any]] = {}
        self.memory_slots: List[Dict[str, Any]] = _empty_memory_slots()
        self.memory_passives: List[Dict[str, Any]] = []
        self.preferences: ProducePreferences = ProducePreferences()

        # Runtime state
        self.running: bool = False
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._active_runner: Optional[Any] = None
        self._last_ppo_engine_snapshot: Optional[Dict[str, Any]] = None
        self.step_count: int = 0
        self.frame_seq: int = 0
        self._frame_png_bytes, self.frame_width, self.frame_height = _default_placeholder_png()
        self.frame_source: str = "idle"
        self.last_error: str = ""
        self.runtime_kpi: Dict[str, Any] = {
            "scene_type": "idle",
            "week": 0,
            "turn": 0,
            "turns_remaining": 0,
            "stamina": 0,
            "max_stamina": 0,
            "genki": 0,
            "score": 0,
            "target_score": 0,
            "p_points": 0,
            "deck_count": 0,
            "last_action": "",
            "last_reason": "",
            "last_source": "",
        }
        self.logs: List[Dict[str, Any]] = []

        self._catalog_cache: Optional[Dict[str, Any]] = None
        if self.persist_settings:
            self._load_autosave_locked()

    def _autosave_path(self) -> Path:
        return self.configs_dir / "hif_autosave.json"

    def _persist_autosave_locked(self) -> None:
        if not self.persist_settings:
            return
        try:
            self.configs_dir.mkdir(parents=True, exist_ok=True)
            payload = self.build_library_payload()
            payload["loadout_mode"] = self.loadout_mode
            payload["run_config"] = dict(self.run_config)
            target = self._autosave_path()
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(target)
        except Exception as exc:
            logger.debug("H.I.F autosave skipped: %s", exc)

    def _load_autosave_locked(self) -> None:
        target = self._autosave_path()
        if not target.is_file():
            return
        try:
            raw = json.loads(target.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict):
                return
            if raw.get("loadout_mode") in ("auto", "manual", "hybrid"):
                self.loadout_mode = str(raw["loadout_mode"])
            saved_rc = raw.get("run_config")
            if isinstance(saved_rc, dict):
                for key in list(self.run_config.keys()):
                    if key in saved_rc and saved_rc[key] is not None:
                        if key == "ppo_backend":
                            self.run_config[key] = normalize_ppo_backend(saved_rc[key])
                        elif key == "ismcts_backend":
                            self.run_config[key] = normalize_ismcts_backend(saved_rc[key])
                        elif key == "scenario_id":
                            if saved_rc[key] in SCENARIO_REGISTRY:
                                self.run_config[key] = str(saved_rc[key])
                        else:
                            self.run_config[key] = saved_rc[key]
            self._apply_imported_library_locked(raw)
        except Exception as exc:
            logger.warning("Failed to restore hif_autosave.json: %s", exc)

    def add_log(self, level: str, message: str) -> None:
        with self.lock:
            self.logs.append({
                "id": f"hif-{int(time.time() * 1000)}-{len(self.logs)}",
                "time": now_hms(),
                "level": level,
                "message": message,
            })
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]

    def clear_logs(self) -> Dict[str, Any]:
        with self.lock:
            self.logs.clear()
        self._broadcast("hif_state", {"ts": time.time()})
        return {"ok": True}

    def get_frame_png(self) -> bytes:
        with self.lock:
            return self._frame_png_bytes

    def _generated_token_base_ids(self) -> set[int]:
        """Return base_ids of battle-generated token cards spawned only via `addCard*(N)` (e.g. #832/#757/#950)."""
        cached = getattr(self, "_generated_token_base_ids_cache", None)
        if cached is not None:
            return cached
        cur = self.db.connection.cursor()
        spawners = cur.execute(
            """
            SELECT dsl_actions, dsl_effects
            FROM cards
            WHERE dsl_actions LIKE '%addCard%' OR dsl_effects LIKE '%addCard%'
            """
        ).fetchall()
        spawned_ids: set[int] = set()
        for row in spawners:
            txt = f"{row['dsl_actions'] or ''} {row['dsl_effects'] or ''}"
            for m in re.finditer(r"\baddCard\w*\(\s*(\d+)\s*\)", txt):
                cid_i = int(m.group(1))
                if cid_i != 23:  # exclude trouble card #23 眠気
                    spawned_ids.add(cid_i)
        # Also scan P-item DSLs (e.g., #173 #534/#535 `addCardToTopOfDeck(950)`)
        try:
            from demo.sim.p_item_dsl import (
                ANOMALY_DSL_P_ITEM_SPECS,
                LOGIC_DSL_P_ITEM_SPECS,
                SENSE_DSL_P_ITEM_SPECS,
            )

            for group in (SENSE_DSL_P_ITEM_SPECS, LOGIC_DSL_P_ITEM_SPECS, ANOMALY_DSL_P_ITEM_SPECS):
                for sp in group:
                    dsl_txt = str(sp.get("effects_dsl") or "")
                    if "addCard" not in dsl_txt:
                        continue
                    for m in re.finditer(r"\baddCard\w*\(\s*(\d+)\s*\)", dsl_txt):
                        cid_i = int(m.group(1))
                        if cid_i != 23:
                            spawned_ids.add(cid_i)
        except Exception:
            pass
        token_bases: set[int] = set()
        for cid_i in spawned_ids:
            crow = self.db.get_card_by_id(cid_i)
            if crow is not None and bool(crow.get("is_signature")):
                token_bases.add(int(crow.get("base_id") or cid_i))
        self._generated_token_base_ids_cache = token_bases
        return token_bases

    def _signature_card_rows(self, p_idol_id: int) -> List[Dict[str, Any]]:
        token_bases = self._generated_token_base_ids()
        cur = self.db.connection.cursor()
        rows = cur.execute(
            """
            SELECT c.id, c.base_id, c.name, c.rarity, c.type, c.upgraded, pc.icon_path
            FROM cards c
            LEFT JOIN plan_cards pc ON pc.card_id = c.id
            WHERE c.p_idol_id = ? AND c.is_signature = 1 AND c.hidden = 0
            ORDER BY c.upgraded DESC, c.id ASC
            """,
            (int(p_idol_id),),
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            bid = int(d.get("base_id") or d["id"])
            if bid in token_bases:
                continue
            out.append(d)
        return out

    def build_catalog(self) -> Dict[str, Any]:
        if self._catalog_cache is None:
            token_bases = self._generated_token_base_ids()
            cur = self.db.connection.cursor()
            sig_rows = cur.execute(
                """
                SELECT c.p_idol_id, c.id, c.base_id, c.name, c.upgraded, c.rarity, pc.icon_path
                FROM cards c
                LEFT JOIN plan_cards pc ON pc.card_id = c.id
                WHERE c.is_signature = 1 AND c.p_idol_id IS NOT NULL AND c.hidden = 0
                ORDER BY c.upgraded ASC, c.id ASC
                """
            ).fetchall()
            sig_by_pid: Dict[int, List[Dict[str, Any]]] = {}
            for r in sig_rows:
                d = dict(r)
                bid = int(d.get("base_id") or d["id"])
                if bid in token_bases:
                    continue
                sig_by_pid.setdefault(int(d["p_idol_id"]), []).append(d)

            pidols_out: List[Dict[str, Any]] = []
            for p_row in self.db.get_p_idols():
                pid = int(p_row["id"])
                guide = get_p_idol_guide(pid)
                sigs = sig_by_pid.get(pid, [])
                icon_row = next((s for s in sigs if s.get("icon_path")), None)
                item = dict(p_row)
                if guide is not None and getattr(guide, "recommended_effect", None):
                    item["recommended_effect"] = str(guide.recommended_effect)
                item["icon_url"] = to_asset_url(icon_row.get("icon_path")) if icon_row else None
                item["signature_card_ids"] = [int(s["id"]) for s in sigs]
                item["stat_order"] = list(get_idol_stat_order(pid, db=self.db))
                item["has_guide"] = guide is not None
                item["guide_summary"] = (
                    list(guide.core_mechanics[:2]) if guide is not None else []
                )
                item["unique_p_item"] = (
                    dict(guide.unique_p_item) if guide is not None else None
                )
                pidols_out.append(item)

            mem_cat = build_hif_memory_catalog(self.db)
            for _plan, groups in mem_cat.get("plans", {}).items():
                for _gkey, items in groups.items():
                    for entry in items:
                        entry["icon_url"] = to_asset_url(entry.get("icon_path"))
                        entry["upgraded_icon_url"] = to_asset_url(entry.get("upgraded_icon_path"))

            pidol_plan_by_id: Dict[int, str] = {
                int(p["id"]): str(p.get("plan") or "free").strip().lower() for p in pidols_out
            }

            p_items_catalog: List[Dict[str, Any]] = []
            for d in KNOWN_P_ITEM_DEFS:
                raw_iid = int(d["item_id"])
                resolved_pid = (
                    int(d["p_idol_id"])
                    if d.get("p_idol_id") is not None
                    else (
                        163
                        if raw_iid == 509
                        else (139 if raw_iid == 9139 else None)
                    )
                )
                resolved_plan = str(
                    d.get("plan")
                    or (pidol_plan_by_id.get(resolved_pid) if resolved_pid is not None else None)
                    or "free"
                ).strip().lower()
                nm = str(d["name"])
                p_items_catalog.append(
                    {
                        "item_id": raw_iid,
                        "name": nm,
                        "canonical_name": nm,
                        "mode": str(d.get("mode") or "produce"),
                        "source_type": str(d.get("source_type") or "support"),
                        "rarity": str(d.get("rarity") or "SSR"),
                        "description": str(d.get("description") or ""),
                        "p_idol_id": resolved_pid,
                        "plan": resolved_plan,
                        "icon_url": _resolve_p_item_icon_url(raw_iid, nm),
                        "upgraded": bool(d["upgraded"]) if "upgraded" in d else None,
                        "upgrade_pair_id": int(d["upgrade_pair_id"]) if d.get("upgrade_pair_id") is not None else None,
                    }
                )
            seen_item_names = {it["canonical_name"] for it in p_items_catalog}
            for g in P_IDOL_GUIDE_REGISTRY.values():
                up = g.unique_p_item or {}
                nm = str(up.get("name") or "").strip()
                if nm and nm not in seen_item_names:
                    seen_item_names.add(nm)
                    g_plan = str(pidol_plan_by_id.get(g.p_idol_id) or getattr(g, "plan", "") or "free").strip().lower()
                    p_items_catalog.append({
                        "item_id": abs(hash((g.p_idol_id, nm))) % 90000 + 10000,
                        "name": nm,
                        "canonical_name": nm,
                        "mode": "stage",
                        "source_type": "pIdol",
                        "rarity": g.rarity,
                        "description": f"{up.get('trigger', '')}: {up.get('effect', '')}".strip(": "),
                        "p_idol_id": g.p_idol_id,
                        "plan": g_plan,
                        "icon_url": _resolve_p_item_icon_url(None, nm),
                    })

            customizations_map: Dict[str, Dict[str, Any]] = {}
            for crow in self.db.get_all_customizations():
                cid_i = int(crow["id"])
                try:
                    prices = json.loads(crow.get("prices_json") or "[]")
                except Exception:
                    prices = []
                customizations_map[str(cid_i)] = {
                    "id": cid_i,
                    "alias": str(crow.get("alias") or ""),
                    "name": str(crow.get("name") or f"強化#{cid_i}"),
                    "type": str(crow.get("type") or ""),
                    "max_level": max(1, int(crow.get("max_level") or 1)),
                    "prices": prices if isinstance(prices, list) else [],
                    "force_initial_hand": int(crow.get("force_initial_hand") or 0) == 1,
                    "limit_count": crow.get("limit_count"),
                    "summary": _summarize_customization(crow),
                }

            self._catalog_cache = {
                "plans": PLAN_METADATA,
                "p_idols": pidols_out,
                "p_items": p_items_catalog,
                "memory_catalog": mem_cat,
                "customizations": customizations_map,
                "scenarios": [
                    {
                        "scenario_id": sid,
                        "name": spec.name,
                        "short_name": spec.short_name,
                        "total_weeks": spec.total_weeks,
                    }
                    for sid, spec in SCENARIO_REGISTRY.items()
                ],
            }

        internal_cfg_names = {"app_settings.json", "window.json", "hif_autosave.json"}
        cfg_entries: List[Tuple[float, str]] = []
        seen_names: set[str] = set()
        if self.configs_dir.is_dir():
            for p in self.configs_dir.glob("*.json"):
                if not p.is_file() or p.name.lower() in internal_cfg_names:
                    continue
                try:
                    mtime = p.stat().st_mtime
                except OSError:
                    mtime = 0.0
                cfg_entries.append((mtime, p.name))
                seen_names.add(p.name)
        cfg_entries.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        libs = [name for _, name in cfg_entries]

        legacy_libs = sorted(
            [
                p.name
                for p in PROJECT_ROOT.glob("produce_library*.json")
                if p.is_file() and p.name not in seen_names
            ],
            reverse=True,
        )
        libs.extend(legacy_libs)
        res = dict(self._catalog_cache)
        res["existing_libraries"] = libs
        res["configs_dir"] = str(self.configs_dir)
        res["logs_dir"] = str(self.logs_dir)
        return res

    @staticmethod
    def _is_unique_card_row(row: Optional[Dict[str, Any]]) -> bool:
        if not row:
            return False
        return bool(
            row.get("is_unique_in_deck")
            or row.get("is_unique")
            or ("重複不可" in str(row.get("description") or ""))
        )

    def _dedup_unique_deck_ids(
        self,
        deck_ids: List[int],
        *,
        prefer_latest_variant: bool = False,
    ) -> Tuple[List[int], int]:
        """Enforce 重複不可 (`is_unique`) uniqueness by `base_id`.

        - Non-unique cards are preserved verbatim in order.
        - Unique cards are capped at 1 copy per `base_id`:
          - When `prefer_latest_variant=True` (interactive WebUI edit), a different variant of the
            same `base_id` (e.g. base <-> '+') replaces the existing slot in place, while an exact
            duplicate ID is dropped.
          - When `prefer_latest_variant=False` (file import), the upgraded '+' variant is preferred.
        """
        out: List[int] = []
        unique_base_pos: Dict[int, Tuple[int, int, bool]] = {}  # base_id -> (idx, cid, is_upgraded)
        dropped = 0
        for raw_cid in deck_ids:
            cid = int(raw_cid or 0)
            if cid <= 0:
                continue
            row = self.db.get_card_by_id(cid)
            if row is None:
                continue
            if not self._is_unique_card_row(row):
                out.append(cid)
                continue
            base_id = int(row.get("base_id") or cid)
            is_upg = bool(row.get("upgraded"))
            prev = unique_base_pos.get(base_id)
            if prev is None:
                unique_base_pos[base_id] = (len(out), cid, is_upg)
                out.append(cid)
            else:
                dropped += 1
                prev_idx, prev_cid, prev_upg = prev
                if prefer_latest_variant:
                    if cid != prev_cid:
                        out[prev_idx] = cid
                        unique_base_pos[base_id] = (prev_idx, cid, is_upg)
                elif is_upg and not prev_upg:
                    out[prev_idx] = cid
                    unique_base_pos[base_id] = (prev_idx, cid, True)
        return out, dropped

    def _enrich_card_summary(self, cid: int) -> Dict[str, Any]:
        from demo.core.idol_guides import resolve_card_family_meta

        row = self.db.get_card_by_id(int(cid))
        hooks = resolve_card_family_meta(self.card_memory_hooks, cid, db=self.db, row=row)
        custs = resolve_card_family_meta(self.card_customizations, cid, db=self.db, row=row)
        avail_cust_ids: List[int] = []
        if row and row.get("available_customization_ids_json"):
            try:
                parsed_ids = json.loads(row["available_customization_ids_json"])
                if isinstance(parsed_ids, list):
                    avail_cust_ids = [int(x) for x in parsed_ids if x is not None]
            except Exception:
                avail_cust_ids = []
        return {
            "card_id": int(cid),
            "base_id": int(row.get("base_id") or cid) if row else int(cid),
            "name": str(row["name"]) if row else f"Card#{cid}",
            "card_type": str(row.get("type") or "") if row else "",
            "rarity": str(row.get("rarity") or "") if row else "",
            "upgraded": bool(row.get("upgraded")) if row else False,
            "is_unique": self._is_unique_card_row(row),
            "limit_count": row.get("limit_count") if row else None,
            "description": str(row.get("description") or "") if row else "",
            "icon_url": to_asset_url(row.get("icon_path")) if row else None,
            "details_url": to_asset_url(row.get("details_path")) if row else None,
            "available_customization_ids": avail_cust_ids,
            "memory_hooks": hooks,
            "customizations": custs,
        }

    def _enrich_drink_summary(self, did: int) -> Dict[str, Any]:
        row = self.db.get_drink_by_id(int(did))
        return {
            "drink_id": int(did),
            "name": str(row["name"]) if row else f"Drink#{did}",
            "rarity": str(row.get("rarity") or "") if row else "",
            "plan": str(row.get("plan") or "") if row else "",
            "description": str(row.get("description") or "") if row else "",
            "icon_url": to_asset_url(row.get("icon_path")) if row else None,
        }

    def _seed_idol_defaults(self, pid: int) -> None:
        self.idol_stats = get_default_idol_stats(pid, db=self.db)
        sig_rows = self._signature_card_rows(pid)
        non_l = [r for r in sig_rows if str(r.get("rarity") or "").upper() != "L"]
        by_base: Dict[int, Dict[str, Any]] = {}
        for r in non_l:
            bid = int(r.get("base_id") or r["id"])
            if bid not in by_base or (bool(r.get("upgraded")) and not bool(by_base[bid].get("upgraded"))):
                by_base[bid] = r
        self.deck_ids = [int(r["id"]) for r in by_base.values()]

        guide = get_p_idol_guide(pid)
        if guide is not None:
            up = guide.unique_p_item or {}
            nm = str(up.get("name") or "").strip()
            known = next(
                (d for d in KNOWN_P_ITEM_DEFS if nm and d["name"] == nm),
                None,
            ) or next(
                (d for d in KNOWN_P_ITEM_DEFS if nm and (nm in d["name"] or d["name"] in nm)),
                None,
            )
            if known is not None:
                k_iid = int(known["item_id"])
                k_nm = str(known["name"])
                entry_it: Dict[str, Any] = {
                    "item_id": k_iid,
                    "name": k_nm,
                    "canonical_name": k_nm,
                    "mode": str(known.get("mode") or "stage"),
                    "source_type": str(known.get("source_type") or "pIdol"),
                    "rarity": str(known.get("rarity") or "SSR"),
                    "description": str(known.get("description") or ""),
                    "plan": str(known.get("plan") or self.selected_plan or "free").strip().lower(),
                    "icon_url": _resolve_p_item_icon_url(k_iid, k_nm),
                }
                if known.get("p_idol_id") is not None:
                    entry_it["p_idol_id"] = int(known["p_idol_id"])
                if "upgraded" in known:
                    entry_it["upgraded"] = bool(known["upgraded"])
                if known.get("upgrade_pair_id") is not None:
                    entry_it["upgrade_pair_id"] = int(known["upgrade_pair_id"])
                self.p_items = [entry_it]
            elif nm:
                self.p_items = [{
                    "item_id": abs(hash((pid, nm))) % 90000 + 10000,
                    "name": nm,
                    "canonical_name": nm,
                    "mode": "stage",
                    "source_type": "pIdol",
                    "rarity": guide.rarity,
                    "description": f"{up.get('trigger', '')}: {up.get('effect', '')}".strip(": "),
                    "p_idol_id": pid,
                    "plan": str(self.selected_plan or "free").strip().lower(),
                    "icon_url": _resolve_p_item_icon_url(None, nm),
                }]
        else:
            self.p_items = []

    def select_idol(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        plan_in = payload.get("plan")
        raw_pid = payload.get("p_idol_id")
        auto_seed = bool(payload.get("auto_seed_signature", True))

        pid_val: Optional[int] = None
        p_row: Optional[Dict[str, Any]] = None
        if raw_pid not in (None, "", 0):
            pid_val = int(raw_pid)
            p_row = self.db.get_p_idol_by_id(pid_val)
            if p_row is None:
                raise KeyError(f"Unknown p_idol_id: {pid_val}")

        if plan_in is not None:
            plan_str = str(plan_in).strip().lower()
            if plan_str not in PLAN_METADATA:
                raise ValueError(f"Invalid plan: {plan_str!r}")
        elif p_row is not None:
            plan_str = str(p_row["plan"]).lower()
        else:
            plan_str = self.selected_plan

        with self.lock:
            prev_pid = self.selected_p_idol_id
            self.selected_plan = plan_str
            if pid_val is not None:
                self.selected_p_idol_id = pid_val
                if p_row and p_row.get("plan"):
                    self.selected_plan = str(p_row["plan"]).lower()
                if auto_seed and (prev_pid != pid_val or not self.deck_ids):
                    self._seed_idol_defaults(pid_val)
            elif "p_idol_id" in payload and raw_pid is None:
                self.selected_p_idol_id = None

            label = f"[{p_row['title']}] {p_row['idol_name']}" if p_row else self.selected_plan
            self.add_log("info", f"已切换培养角色 -> {label} ({self.selected_plan.upper()})")
            self._persist_autosave_locked()

        self._broadcast("hif_state", {"ts": time.time()})
        return {"ok": True, "state": self.get_state()}

    def update_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if "loadout_mode" in payload and payload["loadout_mode"] is not None:
                lm = str(payload["loadout_mode"]).strip().lower()
                if lm not in ("auto", "manual", "hybrid"):
                    raise ValueError(f"Invalid loadout_mode: {lm!r}")
                self.loadout_mode = lm

            if "controller_mode" in payload and payload["controller_mode"] is not None:
                cm = str(payload["controller_mode"]).strip().lower()
                if cm not in ("mumu_ipc", "adb"):
                    raise ValueError(f"Invalid controller_mode: {cm!r}")
                self.run_config["controller_mode"] = cm
            if "mumu_path" in payload and payload["mumu_path"] is not None:
                self.run_config["mumu_path"] = str(payload["mumu_path"]).strip()
            if "mumu_instance_index" in payload and payload["mumu_instance_index"] is not None:
                self.run_config["mumu_instance_index"] = max(0, min(64, int(payload["mumu_instance_index"])))
            if "mumu_display_id" in payload and payload["mumu_display_id"] is not None:
                self.run_config["mumu_display_id"] = max(0, min(16, int(payload["mumu_display_id"])))
            if "humanize_input" in payload and payload["humanize_input"] is not None:
                self.run_config["humanize_input"] = bool(payload["humanize_input"])

            if "adb_host" in payload and payload["adb_host"] is not None:
                self.run_config["adb_host"] = str(payload["adb_host"]).strip() or "127.0.0.1"
            if "adb_port" in payload and payload["adb_port"] is not None:
                self.run_config["adb_port"] = max(1, min(65535, int(payload["adb_port"])))
            if "scenario_id" in payload and payload["scenario_id"] is not None:
                sid = str(payload["scenario_id"]).strip()
                if sid not in SCENARIO_REGISTRY:
                    raise ValueError(f"Invalid scenario_id: {sid!r}")
                self.run_config["scenario_id"] = sid
            if "max_steps" in payload and payload["max_steps"] is not None:
                self.run_config["max_steps"] = max(1, min(2000, int(payload["max_steps"])))
            if "delay" in payload and payload["delay"] is not None:
                self.run_config["delay"] = max(0.0, min(10.0, float(payload["delay"])))
            if "ppo_episodes" in payload and payload["ppo_episodes"] is not None:
                self.run_config["ppo_episodes"] = max(100, min(10000, int(payload["ppo_episodes"])))
            if "ppo_backend" in payload and payload["ppo_backend"] is not None:
                pb = str(payload["ppo_backend"]).strip().lower()
                if pb not in VALID_PPO_BACKENDS:
                    raise ValueError(f"Invalid ppo_backend: {pb!r} (expected one of {VALID_PPO_BACKENDS})")
                self.run_config["ppo_backend"] = pb
            if "ismcts_backend" in payload and payload["ismcts_backend"] is not None:
                ib = str(payload["ismcts_backend"]).strip().lower()
                if ib not in VALID_ISMCTS_BACKENDS:
                    raise ValueError(f"Invalid ismcts_backend: {ib!r} (expected one of {VALID_ISMCTS_BACKENDS})")
                self.run_config["ismcts_backend"] = ib
            if "ismcts_sims" in payload and payload["ismcts_sims"] is not None:
                self.run_config["ismcts_sims"] = max(8, min(512, int(payload["ismcts_sims"])))
            if "stop_on_home_return" in payload and payload["stop_on_home_return"] is not None:
                self.run_config["stop_on_home_return"] = bool(payload["stop_on_home_return"])
            if "async_pretrain_after_shop" in payload and payload["async_pretrain_after_shop"] is not None:
                self.run_config["async_pretrain_after_shop"] = bool(payload["async_pretrain_after_shop"])
            for txt_k in ("library_out", "csv_out", "debug_dir"):
                if txt_k in payload and payload[txt_k] is not None:
                    self.run_config[txt_k] = str(payload[txt_k]).strip()

            ctrl_desc = (
                f"mumu_ipc(idx={self.run_config['mumu_instance_index']}, display={self.run_config['mumu_display_id']}, "
                f"humanize={self.run_config['humanize_input']})"
                if self.run_config["controller_mode"] == "mumu_ipc"
                else f"adb({self.run_config['adb_host']}:{self.run_config['adb_port']})"
            )
            self.add_log(
                "info",
                f"已更新 H.I.F 运行配置 (loadout={self.loadout_mode}, ppo={self.run_config['ppo_backend']}, "
                f"ismcts={self.run_config['ismcts_backend']}, input={ctrl_desc})",
            )
            self._persist_autosave_locked()
        self._broadcast("hif_state", {"ts": time.time()})
        return {"ok": True, "state": self.get_state()}

    def _normalize_card_customization_entry(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        levels_out: Dict[str, int] = {}
        raw_lvls = raw.get("levels") if isinstance(raw.get("levels"), dict) else {}
        for rk, rv in raw_lvls.items():
            try:
                cust_id = int(rk)
                lvl = int(rv or 0)
            except (TypeError, ValueError):
                continue
            if lvl <= 0:
                continue
            crow = self.db.get_customization_by_id(cust_id)
            if crow is None:
                continue
            max_l = max(1, int(crow.get("max_level") or 1))
            levels_out[str(cust_id)] = min(max_l, lvl)

        mods_src = raw.get("modifiers") if isinstance(raw.get("modifiers"), dict) else {}
        mods_out: Dict[str, Any] = {}
        if bool(mods_src.get("force_initial_hand")):
            mods_out["force_initial_hand"] = True
        if bool(mods_src.get("remove_limit")):
            mods_out["remove_limit"] = True
        for nk in (
            "cost_reduction",
            "score_delta",
            "good_impression_delta",
            "motivation_delta",
            "genki_delta",
            "good_condition_delta",
            "concentration_delta",
            "full_power_charge_delta",
        ):
            if nk in mods_src and mods_src[nk] not in (None, "", 0, "0"):
                try:
                    iv = max(-50, min(200, int(mods_src[nk])))
                    if iv != 0:
                        mods_out[nk] = iv
                except (TypeError, ValueError):
                    pass

        out: Dict[str, Any] = {}
        if levels_out:
            out["levels"] = levels_out
        if mods_out:
            out["modifiers"] = mods_out
        return out

    def update_loadout(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        dedup_unique_removed = 0
        with self.lock:
            if "seed_signature" in payload and payload["seed_signature"] and self.selected_p_idol_id:
                self._seed_idol_defaults(self.selected_p_idol_id)
            if "deck_ids" in payload and payload["deck_ids"] is not None:
                raw_ids = [int(raw_cid) for raw_cid in payload["deck_ids"] if raw_cid]
                self.deck_ids, dedup_unique_removed = self._dedup_unique_deck_ids(
                    raw_ids,
                    prefer_latest_variant=True,
                )
                if dedup_unique_removed > 0:
                    self.add_log(
                        "info",
                        f"已自动过滤 {dedup_unique_removed} 张『重複不可』重复技能卡（按同系列限 1 张）",
                    )
            if "p_items" in payload and payload["p_items"] is not None:
                cleaned_items: List[Dict[str, Any]] = []
                for raw_it in payload["p_items"]:
                    if not isinstance(raw_it, dict):
                        continue
                    nm = str(raw_it.get("canonical_name") or raw_it.get("name") or "").strip()
                    if not nm:
                        continue
                    iid = int(raw_it.get("item_id") or (abs(hash(nm)) % 90000 + 10000))
                    known_meta = _KNOWN_P_ITEM_BY_ID.get(iid)
                    raw_plan = raw_it.get("plan") or (known_meta.get("plan") if known_meta else None)
                    item_clean: Dict[str, Any] = {
                        "item_id": iid,
                        "name": str(raw_it.get("name") or nm),
                        "canonical_name": nm,
                        "mode": str(raw_it.get("mode") or "stage"),
                        "source_type": str(raw_it.get("source_type") or "support"),
                        "rarity": str(raw_it.get("rarity") or "SSR"),
                        "description": str(raw_it.get("description") or ""),
                        "icon_url": raw_it.get("icon_url") or _resolve_p_item_icon_url(iid, nm),
                    }
                    if raw_plan:
                        item_clean["plan"] = str(raw_plan).strip().lower()
                    if raw_it.get("p_idol_id") is not None or (known_meta and known_meta.get("p_idol_id") is not None):
                        item_clean["p_idol_id"] = int(
                            raw_it["p_idol_id"] if raw_it.get("p_idol_id") is not None else known_meta["p_idol_id"]
                        )
                    if "upgraded" in raw_it and raw_it["upgraded"] is not None:
                        item_clean["upgraded"] = bool(raw_it["upgraded"])
                    if raw_it.get("upgrade_pair_id") is not None:
                        item_clean["upgrade_pair_id"] = int(raw_it["upgrade_pair_id"])
                    cleaned_items.append(item_clean)
                self.p_items = cleaned_items
            if isinstance(payload.get("idol_stats"), dict):
                st = payload["idol_stats"]
                for sk in ("vocal", "dance", "visual"):
                    if sk in st and st[sk] is not None:
                        self.idol_stats[sk] = max(0, min(5000, int(st[sk])))
            if "card_customizations" in payload and isinstance(payload["card_customizations"], dict):
                cleaned_custs: Dict[int, Dict[str, Any]] = {}
                for raw_cid, raw_entry in payload["card_customizations"].items():
                    if not isinstance(raw_entry, dict):
                        continue
                    try:
                        cid_i = int(raw_cid)
                    except (TypeError, ValueError):
                        continue
                    if self.db.get_card_by_id(cid_i) is None:
                        continue
                    norm_c = self._normalize_card_customization_entry(raw_entry)
                    if norm_c:
                        cleaned_custs[cid_i] = norm_c
                self.card_customizations = cleaned_custs
            eff_order = derive_stat_order_from_stats(
                self.idol_stats, p_idol_id=self.selected_p_idol_id, db=self.db
            )
            dflt_order = get_idol_stat_order(self.selected_p_idol_id, db=self.db)
            ord_lbl = {"vocal": "Vo", "dance": "Da", "visual": "Vi"}
            ord_str = ">".join(ord_lbl[k] for k in eff_order)
            ord_note = f", 属性优先级 {ord_str}(自定义覆盖)" if eff_order != dflt_order else ""
            self.add_log(
                "info",
                f"已保存技能卡/道具录入 (卡组 {len(self.deck_ids)} 张, P道具 {len(self.p_items)} 件, 自定义强化 {len(self.card_customizations)} 张{ord_note})",
            )
            self._persist_autosave_locked()
        self._broadcast("hif_state", {"ts": time.time()})
        return {
            "ok": True,
            "dedup_unique_removed": dedup_unique_removed,
            "state": self.get_state(),
        }

    @staticmethod
    def _normalize_hook_entry(raw: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if "force_initial_hand" in raw:
            out["force_initial_hand"] = bool(raw["force_initial_hand"])
        if "exiles_trouble_on_play" in raw:
            out["exiles_trouble_on_play"] = bool(raw["exiles_trouble_on_play"])
        extra_lim = int(raw.get("extra_use_limit") or 0)
        free_extra = bool(raw.get("free_extra_use_first_play", extra_lim > 0))
        if free_extra and extra_lim <= 0:
            extra_lim = 1
        if "free_extra_use_first_play" in raw or "extra_use_limit" in raw:
            out["free_extra_use_first_play"] = bool(free_extra)
            out["extra_use_limit"] = max(0, min(5, extra_lim if free_extra else 0))
        if "draw_on_play" in raw:
            out["draw_on_play"] = max(0, min(3, int(raw.get("draw_on_play") or 0)))
        if raw.get("note"):
            out["note"] = str(raw["note"])[:120]
        return out

    def _apply_memories_locked(self, payload: Dict[str, Any]) -> None:
        if "card_memory_hooks" in payload and isinstance(payload["card_memory_hooks"], dict):
            cleaned_hooks: Dict[int, Dict[str, Any]] = {}
            for raw_k, raw_v in payload["card_memory_hooks"].items():
                if not isinstance(raw_v, dict):
                    continue
                cid = int(raw_k)
                if self.db.get_card_by_id(cid) is None:
                    continue
                norm = self._normalize_hook_entry(raw_v)
                if any(
                    bool(norm.get(k))
                    for k in ("force_initial_hand", "exiles_trouble_on_play", "free_extra_use_first_play", "draw_on_play")
                ) or "force_initial_hand" in norm:
                    cleaned_hooks[cid] = norm
            self.card_memory_hooks = cleaned_hooks

        if "memory_slots" in payload and isinstance(payload["memory_slots"], list):
            slots_out: List[Dict[str, Any]] = []
            derived_passives: List[Dict[str, Any]] = []
            for idx in range(1, 5):
                src = (
                    payload["memory_slots"][idx - 1]
                    if (idx - 1) < len(payload["memory_slots"]) and isinstance(payload["memory_slots"][idx - 1], dict)
                    else {}
                )
                passives_clean: List[Dict[str, Any]] = []
                for mp in src.get("passives") or ():
                    if not isinstance(mp, dict):
                        continue
                    key = str(mp.get("key") or "").strip()
                    if not key:
                        continue
                    entry = {
                        "key": key,
                        "label": str(mp.get("label") or key),
                        "value": int(mp.get("value") or 0),
                        "note": str(mp.get("note") or "").strip(),
                    }
                    passives_clean.append(entry)
                    derived_passives.append(entry)
                slots_out.append({
                    "slot": idx,
                    "label": str(src.get("label") or f"メモリー #{idx}"),
                    "owner_name": str(src.get("owner_name") or ""),
                    "passives": passives_clean,
                })
            self.memory_slots = slots_out
            if "memory_passives" not in payload:
                self.memory_passives = derived_passives

        if "memory_passives" in payload and isinstance(payload["memory_passives"], list):
            self.memory_passives = [
                {
                    "key": str(mp.get("key") or ""),
                    "label": str(mp.get("label") or mp.get("key") or ""),
                    "value": int(mp.get("value") or 0),
                    "note": str(mp.get("note") or "").strip(),
                }
                for mp in payload["memory_passives"]
                if isinstance(mp, dict) and mp.get("key")
            ]

    def update_memories(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            self._apply_memories_locked(payload)
            self.add_log(
                "info",
                f"已保存手动回忆设置 ({len(self.card_memory_hooks)} 条技能回忆效果, {len(self.memory_passives)} 条数值词条)",
            )
            self._persist_autosave_locked()
        self._broadcast("hif_state", {"ts": time.time()})
        return {"ok": True, "state": self.get_state()}

    def update_preferences(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        prefs = ProducePreferences.from_dict(payload)
        prefs.priority_card_ids = [cid for cid in prefs.priority_card_ids if self.db.get_card_by_id(cid) is not None]
        prefs.avoid_card_ids = [cid for cid in prefs.avoid_card_ids if self.db.get_card_by_id(cid) is not None]
        prefs.keep_card_ids = [cid for cid in prefs.keep_card_ids if self.db.get_card_by_id(cid) is not None]
        prefs.preferred_drink_ids = [did for did in prefs.preferred_drink_ids if self.db.get_drink_by_id(did) is not None]
        prefs.banned_drink_ids = [did for did in prefs.banned_drink_ids if self.db.get_drink_by_id(did) is not None]

        with self.lock:
            self.preferences = prefs
            self.add_log(
                "info",
                f"已保存培育偏好 (高优卡 {len(prefs.priority_card_ids)} / 避坑卡 {len(prefs.avoid_card_ids)} / "
                f"优先饮料 {len(prefs.preferred_drink_ids)} / 禁用饮料 {len(prefs.banned_drink_ids)})",
            )
            self._persist_autosave_locked()
        self._broadcast("hif_state", {"ts": time.time()})
        return {"ok": True, "state": self.get_state()}

    def build_library_payload(self) -> Dict[str, Any]:
        with self.lock:
            pid = self.selected_p_idol_id
            p_row = self.db.get_p_idol_by_id(pid) if pid else None
            rec_eff = str(p_row["recommended_effect"]) if (p_row and p_row.get("recommended_effect")) else None
            card_entries = [self._enrich_card_summary(cid) for cid in self.deck_ids]
            eff_order_lib = derive_stat_order_from_stats(self.idol_stats, p_idol_id=pid, db=self.db)
            dflt_order_lib = get_idol_stat_order(pid, db=self.db)
            return {
                "p_idol_id": pid,
                "plan": self.selected_plan,
                "scenario_id": self.run_config.get("scenario_id", "hif_honsen"),
                "recommended_effect": rec_eff,
                "initial_loadout_captured": self.loadout_mode == "manual",
                "idol_stats": dict(self.idol_stats),
                "effective_stat_order": list(eff_order_lib),
                "is_custom_stat_order": bool(eff_order_lib != dflt_order_lib),
                "deck_count": len(self.deck_ids),
                "deck_ids": list(self.deck_ids),
                "cards": card_entries,
                "p_items": [dict(it) for it in self.p_items],
                "card_memory_hooks": {str(k): dict(v) for k, v in self.card_memory_hooks.items()},
                "card_customizations": {str(k): dict(v) for k, v in self.card_customizations.items()},
                "memory_slots": [dict(s) for s in self.memory_slots],
                "memory_passives": [dict(p) for p in self.memory_passives],
                "preferences": self.preferences.to_dict(),
            }

    def _apply_imported_library_locked(self, raw_data: Dict[str, Any]) -> None:
        imp_pid = raw_data.get("p_idol_id")
        if imp_pid is not None:
            p_row = self.db.get_p_idol_by_id(int(imp_pid))
            if p_row is not None:
                self.selected_p_idol_id = int(imp_pid)
                self.selected_plan = str(p_row.get("plan") or raw_data.get("plan") or self.selected_plan).lower()
        elif raw_data.get("plan") in PLAN_METADATA:
            self.selected_plan = str(raw_data["plan"]).lower()

        if raw_data.get("scenario_id") in SCENARIO_REGISTRY:
            self.run_config["scenario_id"] = str(raw_data["scenario_id"])
        if isinstance(raw_data.get("idol_stats"), dict):
            for sk in ("vocal", "dance", "visual"):
                if sk in raw_data["idol_stats"] and raw_data["idol_stats"][sk] is not None:
                    self.idol_stats[sk] = max(0, min(5000, int(raw_data["idol_stats"][sk])))

        deck_raw = raw_data.get("deck_ids") or [
            c.get("card_id") for c in (raw_data.get("cards") or ()) if isinstance(c, dict)
        ]
        self.deck_ids, _imp_dedup = self._dedup_unique_deck_ids(
            [int(cid) for cid in (deck_raw or ()) if cid],
            prefer_latest_variant=False,
        )
        self.p_items = [
            dict(it) for it in (raw_data.get("p_items") or ()) if isinstance(it, dict)
        ]
        hooks_raw = raw_data.get("card_memory_hooks") or {}
        self.card_memory_hooks = {
            int(k): self._normalize_hook_entry(v)
            for k, v in hooks_raw.items()
            if isinstance(v, dict) and self.db.get_card_by_id(int(k)) is not None
        }
        custs_raw = raw_data.get("card_customizations") or {}
        cleaned_imp_custs: Dict[int, Dict[str, Any]] = {}
        if isinstance(custs_raw, dict):
            for raw_k, raw_v in custs_raw.items():
                if not isinstance(raw_v, dict):
                    continue
                try:
                    cid_k = int(raw_k)
                except (TypeError, ValueError):
                    continue
                if self.db.get_card_by_id(cid_k) is None:
                    continue
                norm_c = self._normalize_card_customization_entry(raw_v)
                if norm_c:
                    cleaned_imp_custs[cid_k] = norm_c
        self.card_customizations = cleaned_imp_custs
        imp_slots = raw_data.get("memory_slots")
        imp_passives = raw_data.get("memory_passives")
        if isinstance(imp_slots, list):
            self._apply_memories_locked({"memory_slots": imp_slots})
        if isinstance(imp_passives, list):
            if imp_passives or not self.memory_passives:
                self._apply_memories_locked({"memory_passives": imp_passives})
            if imp_passives and not any(s.get("passives") for s in self.memory_slots):
                if not self.memory_slots:
                    self.memory_slots = _empty_memory_slots()
                self.memory_slots[0]["passives"] = [dict(p) for p in self.memory_passives]
        if isinstance(raw_data.get("preferences"), dict):
            self.preferences = ProducePreferences.from_dict(raw_data["preferences"])

    @staticmethod
    def _validate_config_filename(raw_name: str) -> str:
        fname = str(raw_name or "").strip()
        if (
            not fname
            or "\x00" in fname
            or ".." in fname
            or "/" in fname
            or "\\" in fname
            or not fname.lower().endswith(".json")
        ):
            raise PermissionError(f"Invalid library filename: {fname!r}")
        return fname

    def save_library_to_configs(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Save the current (or supplied) H.I.F config JSON directly into `<configs_dir>/`."""
        data = payload.get("data")
        if data is None:
            data = self.build_library_payload()
        if not isinstance(data, dict):
            raise ValueError("Config payload 'data' must be a JSON object")

        raw_name = str(payload.get("filename") or "").strip()
        if not raw_name:
            plan_name = str(data.get("plan") or self.selected_plan or "logic").strip() or "logic"
            pid_part = data.get("p_idol_id") or self.selected_p_idol_id or "custom"
            raw_name = f"hif_config_{plan_name}_{pid_part}.json"
        if not raw_name.lower().endswith(".json"):
            raw_name += ".json"

        safe_name = self._validate_config_filename(raw_name)
        self.configs_dir.mkdir(parents=True, exist_ok=True)
        cfg_root = self.configs_dir.resolve()
        target = (cfg_root / safe_name).resolve()
        if target.parent != cfg_root:
            raise PermissionError(f"Path outside configs directory denied: {safe_name!r}")

        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.lock:
            self.add_log("info", f"已保存配置至 configs/{safe_name}")
        self._broadcast("hif_state", {"ts": time.time()})
        return {
            "ok": True,
            "filename": safe_name,
            "path": str(target),
            "configs_dir": str(cfg_root),
        }

    def import_library(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raw_data: Optional[Dict[str, Any]] = None
        if isinstance(payload.get("data"), dict):
            raw_data = payload["data"]
        elif payload.get("filename"):
            fname = self._validate_config_filename(str(payload["filename"]))
            cfg_root = self.configs_dir.resolve()
            cfg_target = (cfg_root / fname).resolve()
            root_target = (PROJECT_ROOT.resolve() / fname).resolve()
            if cfg_target.parent == cfg_root and cfg_target.is_file():
                target = cfg_target
            elif root_target.parent == PROJECT_ROOT.resolve() and root_target.is_file():
                target = root_target
            else:
                raise KeyError(f"Library file not found in configs/ or root: {fname}")
            raw_data = json.loads(target.read_text(encoding="utf-8-sig"))
        else:
            raise ValueError("Provide either 'filename' or 'data' to import")

        if not isinstance(raw_data, dict):
            raise ValueError("Imported library payload must be a JSON object")

        with self.lock:
            self._apply_imported_library_locked(raw_data)
            src_name = payload.get("filename") or "JSON"
            self.add_log(
                "info",
                f"已导入配置 ({src_name}): p_idol={self.selected_p_idol_id}, 卡组 {len(self.deck_ids)} 张, "
                f"P道具 {len(self.p_items)} 件, 回忆 {len(self.card_memory_hooks)} 条",
            )
            self._persist_autosave_locked()
        self._broadcast("hif_state", {"ts": time.time()})
        return {"ok": True, "state": self.get_state()}

    def discover_mumu(self, mumu_path: Optional[str] = None) -> Dict[str, Any]:
        with self.lock:
            eff_path = mumu_path if mumu_path is not None else str(self.run_config.get("mumu_path") or "")
        info = discover_mumu_instances(eff_path or None)
        return info

    def _current_frame_source_label(self) -> str:
        cm = str(self.run_config.get("controller_mode") or "mumu_ipc").lower()
        if cm == "mumu_ipc":
            runner = getattr(self, "_active_runner", None)
            ctrl = getattr(runner, "controller", None) if runner is not None else None
            target_lbl = getattr(ctrl, "target_label", "") if ctrl is not None else ""
            if target_lbl:
                return str(target_lbl)
            idx = int(self.run_config.get("mumu_instance_index") or 0)
            did = int(self.run_config.get("mumu_display_id") or 0)
            return f"mumu-ipc://instance-{idx}/display-{did}"
        return f"adb://{self.run_config['adb_host']}:{self.run_config['adb_port']}"

    def capture_preview(self) -> Dict[str, Any]:
        with self.lock:
            cfg = dict(self.run_config)
        cm = str(cfg.get("controller_mode") or "mumu_ipc").strip().lower()
        if cm == "mumu_ipc":
            idx = int(cfg.get("mumu_instance_index") or 0)
            did = int(cfg.get("mumu_display_id") or 0)
            mumu_path = str(cfg.get("mumu_path") or "").strip() or None
            ctrl: Any = MuMuIpcController(
                MuMuIpcConfig(
                    mumu_path=mumu_path,
                    instance_index=idx,
                    display_id=did,
                    humanize=bool(cfg.get("humanize_input", True)),
                    fallback_to_mock=False,
                )
            )
            mode_label = f"MuMu IPC (实例 #{idx})"
            src_label = f"mumu-ipc://instance-{idx}/display-{did}"
        else:
            host = str(cfg["adb_host"])
            port = int(cfg["adb_port"])
            default_sdk_adb = Path(r"C:\Users\josha\AppData\Local\Android\Sdk\platform-tools\adb.exe")
            resolved_adb_path = str(default_sdk_adb) if default_sdk_adb.exists() else None
            ctrl = AdbController(
                AdbConfig(
                    host=host,
                    port=port,
                    adb_path=resolved_adb_path,
                    prefer_maa=True,
                    connect_timeout=3.0,
                    command_timeout=4.0,
                    fallback_to_mock=False,
                )
            )
            mode_label = f"ADB ({host}:{port})"
            src_label = f"adb://{host}:{port}"

        try:
            if not ctrl.connect():
                detail = getattr(ctrl, "last_error", "") or f"无法连接 {mode_label}"
                with self.lock:
                    self.last_error = detail
                self.add_log("error", detail)
                self._broadcast("hif_state", {"ts": time.time()})
                return {"ok": False, "message": detail}
            frame = ctrl.screencap()
            png, w, h = encode_png(frame)
            if cm == "mumu_ipc":
                resolved_did = int(getattr(ctrl, "display_id", did))
                src_label = str(getattr(ctrl, "target_label", "") or f"mumu-ipc://instance-{idx}/display-{resolved_did}")
                auto_tag = " · 多标签保活已自动定位游戏画面" if (did == 0 and resolved_did > 0) else ""
                mode_label = f"MuMu IPC (实例 #{idx}, display #{resolved_did}{auto_tag})"
            with self.lock:
                self._frame_png_bytes = png
                self.frame_width = w
                self.frame_height = h
                self.frame_seq += 1
                self.frame_source = src_label
                self.last_error = ""
            self.add_log("info", f"{mode_label} 实机画面抓取成功 ({w}x{h})")
            self._broadcast("hif_state", {"ts": time.time()})
            return {
                "ok": True,
                "width": w,
                "height": h,
                "source": src_label,
                "message": f"{mode_label} 截图成功 ({w}x{h})",
                **(
                    {
                        "display_id": int(getattr(ctrl, "display_id", 0)),
                        "display_source": str(getattr(ctrl, "display_source", "")),
                    }
                    if cm == "mumu_ipc"
                    else {}
                ),
            }
        except Exception as exc:
            with self.lock:
                self.last_error = str(exc)
            self.add_log("error", f"{mode_label} 预览抓取异常: {exc}")
            self._broadcast("hif_state", {"ts": time.time()})
            return {"ok": False, "message": f"{mode_label} 抓取失败: {exc}"}
        finally:
            try:
                ctrl.disconnect()
            except Exception:
                pass

    def _on_runner_frame(self, frame: np.ndarray) -> None:
        try:
            png, w, h = encode_png(frame)
            with self.lock:
                self._frame_png_bytes = png
                self.frame_width = w
                self.frame_height = h
                self.frame_seq += 1
                self.frame_source = self._current_frame_source_label()
        except Exception:
            pass

    def _on_runner_step(self, res: StepResult) -> None:
        obs = res.observation
        act = res.action_taken
        dec = res.decision
        with self.lock:
            self.step_count = int(res.step_idx)
            runner = self._active_runner
            deck_len = len(getattr(runner.tracker, "produce_deck", []) or []) if runner else len(self.deck_ids)
            if obs is not None:
                self.runtime_kpi = {
                    "scene_type": obs.scene_type,
                    "week": int(obs.week or 0),
                    "turn": int(obs.turn or 0),
                    "turns_remaining": int(obs.turns_remaining or 0),
                    "stamina": int(obs.stamina or 0),
                    "max_stamina": int(obs.max_stamina or 0),
                    "genki": int(obs.genki or 0),
                    "score": int(obs.score or 0),
                    "target_score": int(obs.target_score or 0),
                    "p_points": int(obs.p_points or 0),
                    "deck_count": deck_len,
                    "last_action": act.description if act else "WAIT",
                    "last_reason": dec.reason if dec else "",
                    "last_source": dec.source if dec else "",
                }
            log_lvl = "error" if not res.success else (dec.source if dec else "info")
            msg = (
                f"Step #{res.step_idx:03d} [{res.scene_type}] "
                f"W{obs.week if obs else '?'} T{obs.turn if obs else '?'}/rem={obs.turns_remaining if obs else '?'} "
                f"-> {act.description if act else 'WAIT'} | {dec.reason if dec else (res.error or '')}"
            )
            self.logs.append({
                "id": f"hif-step-{res.step_idx}-{int(time.time() * 1000)}",
                "time": now_hms(),
                "level": log_lvl,
                "message": msg,
            })
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]
        self._broadcast("hif_state", {"ts": time.time()})

    def start(self) -> Dict[str, Any]:
        with self.lock:
            if self.running:
                return {"ok": True, "already_running": True}
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return {"ok": True, "already_running": True}

            cfg = dict(self.run_config)
            loadout_mode = self.loadout_mode
            plan = self.selected_plan
            p_idol_id = self.selected_p_idol_id
            loadout_dict = self.build_library_payload()
            prefs_dict = self.preferences.to_dict()

            ts_tag = time.strftime("%Y%m%d_%H%M%S")
            pid_tag = str(p_idol_id or "auto")
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            self.configs_dir.mkdir(parents=True, exist_ok=True)

            raw_csv = str(cfg.get("csv_out") or "").strip()
            if not raw_csv:
                cfg["csv_out"] = str((self.logs_dir / f"hif_run_{plan}_{pid_tag}_{ts_tag}.csv").resolve())
            else:
                p_csv = Path(raw_csv)
                if not p_csv.is_absolute() and p_csv.parent == Path("."):
                    cfg["csv_out"] = str((self.logs_dir / p_csv.name).resolve())

            raw_log = str(cfg.get("log_out") or "").strip()
            if not raw_log:
                cfg["log_out"] = str((self.logs_dir / f"hif_run_{plan}_{pid_tag}_{ts_tag}.log").resolve())
            else:
                p_log = Path(raw_log)
                if not p_log.is_absolute() and p_log.parent == Path("."):
                    cfg["log_out"] = str((self.logs_dir / p_log.name).resolve())

            raw_lib = str(cfg.get("library_out") or "").strip()
            if not raw_lib:
                cfg["library_out"] = str((self.configs_dir / f"produce_library_{plan}_{pid_tag}_{ts_tag}.json").resolve())
            else:
                p_lib = Path(raw_lib)
                if not p_lib.is_absolute() and p_lib.parent == Path("."):
                    cfg["library_out"] = str((self.configs_dir / p_lib.name).resolve())

            self.running = True
            self._stop_event.clear()
            self.last_error = ""
            self.step_count = 0
            ctrl_mode = str(cfg.get("controller_mode") or "mumu_ipc").strip().lower()
            ctrl_summary = (
                f"mumu_ipc(idx={int(cfg.get('mumu_instance_index') or 0)}, humanize={bool(cfg.get('humanize_input', True))})"
                if ctrl_mode == "mumu_ipc"
                else f"adb({cfg['adb_host']}:{cfg['adb_port']})"
            )
            eff_ord_run = derive_stat_order_from_stats(self.idol_stats, p_idol_id=p_idol_id, db=self.db)
            dflt_ord_run = get_idol_stat_order(p_idol_id, db=self.db)
            ord_lbl_run = {"vocal": "Vo", "dance": "Da", "visual": "Vi"}
            ord_tag_run = (
                f" [自定义主练 {'>'.join(ord_lbl_run[k] for k in eff_ord_run)}]"
                if eff_ord_run != dflt_ord_run
                else ""
            )
            self.add_log(
                "info",
                f"启动 H.I.F 自动化: plan={plan}, p_idol={p_idol_id}, mode={loadout_mode}, "
                f"input={ctrl_summary} | 回忆钩子 {len(self.card_memory_hooks)} 条, "
                f"开局词条 {len(self.memory_passives)} 条, "
                f"单卡强化 {len(self.card_customizations)} 张, 三维 Vo={self.idol_stats.get('vocal')}/Da={self.idol_stats.get('dance')}/Vi={self.idol_stats.get('visual')}{ord_tag_run} | "
                f"日志: {Path(cfg['csv_out']).name}",
            )

        def _worker() -> None:
            runner = None
            try:
                runner = build_local_hif_runner(
                    controller_mode=ctrl_mode,
                    mumu_path=str(cfg.get("mumu_path") or "").strip() or None,
                    mumu_instance_index=int(cfg.get("mumu_instance_index") or 0),
                    mumu_display_id=int(cfg.get("mumu_display_id") or 0),
                    humanize_input=bool(cfg.get("humanize_input", True)),
                    adb_addr=f"{cfg['adb_host']}:{cfg['adb_port']}",
                    plan=plan,
                    scenario_id=str(cfg["scenario_id"]),
                    p_idol_id=p_idol_id,
                    loadout_mode=loadout_mode,
                    ppo_episodes=int(cfg["ppo_episodes"]),
                    ppo_backend=normalize_ppo_backend(cfg.get("ppo_backend", "auto")),
                    ismcts_backend=normalize_ismcts_backend(cfg.get("ismcts_backend", "auto")),
                    ismcts_sims=int(cfg["ismcts_sims"]),
                    async_pretrain_after_shop=bool(cfg.get("async_pretrain_after_shop", True)),
                    initial_loadout_dict=loadout_dict,
                    preferences=prefs_dict,
                    library_out=cfg["library_out"] or None,
                    debug_dir=cfg["debug_dir"] or None,
                    csv_out=cfg["csv_out"] or None,
                    log_out=cfg.get("log_out") or None,
                    on_step_callback=self._on_runner_step,
                    on_frame_callback=self._on_runner_frame,
                )
                with self.lock:
                    self._active_runner = runner
                runner.run_loop(
                    max_steps=int(cfg["max_steps"]),
                    delay_between_steps=float(cfg["delay"]),
                    stop_on_home_return=bool(cfg["stop_on_home_return"]),
                )
                self.add_log("info", "H.I.F 自动化运行已结束")
            except Exception as exc:
                logger.exception("H.I.F workbench worker failed")
                with self.lock:
                    self.last_error = str(exc)
                self.add_log("error", f"H.I.F 自动化异常中止: {exc}")
            finally:
                if runner is not None:
                    try:
                        bp = getattr(getattr(runner, "agent", None), "battle_planner", None)
                        if bp is not None and hasattr(bp, "get_ppo_backend_status"):
                            snap = bp.get_ppo_backend_status()
                            with self.lock:
                                self._last_ppo_engine_snapshot = dict(snap)
                    except Exception:
                        pass
                    try:
                        runner.stop()
                    except Exception:
                        pass
                    close_runner_outputs(runner)
                    if hasattr(runner.agent, "close"):
                        try:
                            runner.agent.close()
                        except Exception:
                            pass
                    if runner.loadout_scanner is not None and hasattr(runner.loadout_scanner, "close"):
                        try:
                            runner.loadout_scanner.close()
                        except Exception:
                            pass
                    try:
                        runner.db.close()
                    except Exception:
                        pass
                with self.lock:
                    self._active_runner = None
                    self.running = False
                self._broadcast("hif_state", {"ts": time.time()})

        t = threading.Thread(target=_worker, name="gakumas-hif-worker", daemon=True)
        with self.lock:
            self._worker_thread = t
        t.start()
        self._broadcast("hif_state", {"ts": time.time()})
        return {"ok": True}

    def stop(self) -> Dict[str, Any]:
        with self.lock:
            self._stop_event.set()
            runner = self._active_runner
            was_running = self.running
            self.running = False
        if runner is not None:
            try:
                runner.stop()
            except Exception:
                pass
        if was_running:
            self.add_log("info", "已请求停止 H.I.F 自动化")
        self._broadcast("hif_state", {"ts": time.time()})
        return {"ok": True}

    def get_ppo_engine_status(self) -> Dict[str, Any]:
        """Return live PPO & SO-ISMCTS engine availability, configured backends, and last stats."""
        with self.lock:
            configured = normalize_ppo_backend(self.run_config.get("ppo_backend", "auto"))
            ismcts_configured = normalize_ismcts_backend(self.run_config.get("ismcts_backend", "auto"))
            runner = self._active_runner
            last_snap = dict(self._last_ppo_engine_snapshot) if self._last_ppo_engine_snapshot else None

        if runner is not None:
            bp = getattr(getattr(runner, "agent", None), "battle_planner", None)
            if bp is not None and hasattr(bp, "get_ppo_backend_status"):
                try:
                    st = bp.get_ppo_backend_status()
                    st["configured_backend"] = configured
                    st["ismcts_configured_backend"] = ismcts_configured
                    return st
                except Exception:
                    pass

        base = get_default_ppo_backend_status(
            configured,
            ismcts_configured_backend=ismcts_configured,
        )
        if last_snap:
            for k in (
                "last_train_backend",
                "last_train_elapsed_s",
                "last_train_episodes",
                "last_train_best_val",
                "last_fallback_reasons",
                "last_ismcts_backend",
                "last_ismcts_elapsed_ms",
                "last_ismcts_fallback_reasons",
            ):
                if last_snap.get(k) is not None:
                    base[k] = (
                        list(last_snap[k])
                        if k in ("last_fallback_reasons", "last_ismcts_fallback_reasons")
                        else last_snap[k]
                    )
        return base

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            p_row = self.db.get_p_idol_by_id(self.selected_p_idol_id) if self.selected_p_idol_id else None
            p_idol_info: Optional[Dict[str, Any]] = None
            if p_row is not None:
                guide = get_p_idol_guide(int(p_row["id"]))
                sigs = self._signature_card_rows(int(p_row["id"]))
                icon_row = next((s for s in sigs if s.get("icon_path")), None)
                p_idol_info = {
                    **dict(p_row),
                    "icon_url": to_asset_url(icon_row.get("icon_path")) if icon_row else None,
                    "has_guide": guide is not None,
                    "unique_p_item": dict(guide.unique_p_item) if guide is not None else None,
                    "guide_mechanics": list(guide.core_mechanics) if guide is not None else [],
                    "guide_drinks": list(guide.drink_synergies) if guide is not None else [],
                    "guide_avoids": list(guide.anti_synergies) if guide is not None else [],
                }

            deck_entries = [self._enrich_card_summary(cid) for cid in self.deck_ids]
            hooks_enriched: Dict[str, Dict[str, Any]] = {}
            for cid, meta in self.card_memory_hooks.items():
                summary = self._enrich_card_summary(cid)
                hooks_enriched[str(cid)] = {
                    **summary,
                    "hooks": dict(meta),
                }

            prefs_dict = self.preferences.to_dict()
            prefs_enriched = {
                **prefs_dict,
                "priority_cards": [self._enrich_card_summary(cid) for cid in self.preferences.priority_card_ids],
                "avoid_cards": [self._enrich_card_summary(cid) for cid in self.preferences.avoid_card_ids],
                "keep_cards": [self._enrich_card_summary(cid) for cid in self.preferences.keep_card_ids],
                "preferred_drinks": [self._enrich_drink_summary(did) for did in self.preferences.preferred_drink_ids],
                "banned_drinks": [self._enrich_drink_summary(did) for did in self.preferences.banned_drink_ids],
            }

            p_items_out: List[Dict[str, Any]] = []
            for raw_it in self.p_items:
                it_copy = dict(raw_it)
                iid_it = it_copy.get("item_id")
                nm_it = str(it_copy.get("canonical_name") or it_copy.get("name") or "")
                if not it_copy.get("icon_url"):
                    it_copy["icon_url"] = _resolve_p_item_icon_url(
                        int(iid_it) if iid_it is not None else None,
                        nm_it,
                    )
                if not it_copy.get("plan") and iid_it is not None:
                    km = _KNOWN_P_ITEM_BY_ID.get(int(iid_it))
                    if km and km.get("plan"):
                        it_copy["plan"] = str(km["plan"]).strip().lower()
                p_items_out.append(it_copy)

            dflt_stat_ord = get_idol_stat_order(self.selected_p_idol_id, db=self.db)
            eff_stat_ord = derive_stat_order_from_stats(
                self.idol_stats, p_idol_id=self.selected_p_idol_id, db=self.db
            )
            return {
                "selected_plan": self.selected_plan,
                "selected_p_idol_id": self.selected_p_idol_id,
                "p_idol": p_idol_info,
                "loadout_mode": self.loadout_mode,
                "run_config": dict(self.run_config),
                "ppo_engine": self.get_ppo_engine_status(),
                "idol_stats": dict(self.idol_stats),
                "default_stat_order": list(dflt_stat_ord),
                "effective_stat_order": list(eff_stat_ord),
                "is_custom_stat_order": bool(eff_stat_ord != dflt_stat_ord),
                "deck_ids": list(self.deck_ids),
                "deck_cards": deck_entries,
                "p_items": p_items_out,
                "card_memory_hooks": {str(k): dict(v) for k, v in self.card_memory_hooks.items()},
                "card_customizations": {str(k): dict(v) for k, v in self.card_customizations.items()},
                "hooks_enriched": hooks_enriched,
                "memory_slots": [dict(s) for s in self.memory_slots],
                "memory_passives": [dict(p) for p in self.memory_passives],
                "preferences": prefs_enriched,
                "running": self.running,
                "step_count": self.step_count,
                "frame_seq": self.frame_seq,
                "frame_meta": {"width": self.frame_width, "height": self.frame_height},
                "frame_source": self.frame_source,
                "last_error": self.last_error,
                "runtime_kpi": dict(self.runtime_kpi),
                "logs": list(self.logs[-80:]),
            }
