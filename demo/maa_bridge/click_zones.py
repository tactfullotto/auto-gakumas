"""
Calibrated Safe Click-Zones & Humanized BBox Sampling for Gakumas Automation.

Provides real-screen-calibrated clickable bounding boxes (verified on 720x1600 live frames)
and Fitts's-Law-inspired truncated 2D Gaussian sampling inside safe interior regions
(supporting rect, pill, circle, and card shapes + natural double-tap anchor coherence).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Optional, Tuple

from demo.schemas import BoundingBox, LegalAction, ScreenObservation


@dataclass(frozen=True)
class NormalizedClickZone:
    """Resolution-independent clickable rectangle expressed in [0.0, 1.0] fractions."""

    x1: float
    y1: float
    x2: float
    y2: float
    shape: str = "rect"  # 'rect' | 'pill' | 'circle' | 'card'
    label: str = ""

    def to_bbox(self, w: int, h: int) -> BoundingBox:
        xmin = max(0, min(w - 1, int(round(w * self.x1))))
        ymin = max(0, min(h - 1, int(round(h * self.y1))))
        xmax = max(xmin + 1, min(w, int(round(w * self.x2))))
        ymax = max(ymin + 1, min(h, int(round(h * self.y2))))
        return BoundingBox(xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax)


# ==============================================================================
# Calibrated Hitboxes (measured directly from live 720x1600 MuMu NX screenshots)
# ==============================================================================
CALIBRATED_ZONES = {
    # Home screen
    "home_produce": NormalizedClickZone(218 / 720, 1276 / 1600, 502 / 720, 1364 / 1600, "pill", "プロデュース"),
    # Produce setup screens
    "setup_honsen": NormalizedClickZone(430 / 720, 1172 / 1600, 644 / 720, 1256 / 1600, "pill", "本戦"),
    "setup_senbatsu": NormalizedClickZone(76 / 720, 1172 / 1600, 290 / 720, 1256 / 1600, "pill", "選抜試験"),
    "setup_next": NormalizedClickZone(236 / 720, 1372 / 1600, 484 / 720, 1446 / 1600, "pill", "次へ"),
    "setup_start_produce": NormalizedClickZone(236 / 720, 1370 / 1600, 484 / 720, 1448 / 1600, "pill", "プロデュース開始"),
    "setup_detail": NormalizedClickZone(452 / 720, 876 / 1600, 564 / 720, 924 / 1600, "pill", "詳細"),
    "setup_idol_longpress": NormalizedClickZone(176 / 720, 1112 / 1600, 304 / 720, 1260 / 1600, "card", "アイドル詳細(長押し)"),
    "setup_return_home": NormalizedClickZone(56 / 720, 1506 / 1600, 114 / 720, 1558 / 1600, "circle", "ホーム"),
    # Loadout detail modal
    "modal_list_toggle": NormalizedClickZone(614 / 720, 1292 / 1600, 684 / 720, 1332 / 1600, "pill", "リスト切替"),
    "modal_scroll_area": NormalizedClickZone(200 / 720, 620 / 1600, 520 / 720, 1160 / 1600, "rect", "リストスクロール"),
    # Battle HUD
    "battle_skip": NormalizedClickZone(628 / 720, 1064 / 1600, 702 / 720, 1136 / 1600, "rect", "SKIP"),
    # Shop exit pill (W6 相談 & W8 インターバル)
    "shop_exit": NormalizedClickZone(568 / 720, 1214 / 1600, 712 / 720, 1278 / 1600, "pill", "終了"),
    # Cutscene / continue tap safe center-lower zone
    "continue_tap": NormalizedClickZone(190 / 720, 1080 / 1600, 530 / 720, 1370 / 1600, "rect", "点击屏幕继续"),
    # Watchdog blank HUD-free tap zone (upper-right sky/wall, avoids top HUD & right P-items)
    "watchdog_blank": NormalizedClickZone(618 / 720, 336 / 1600, 694 / 720, 528 / 1600, "rect", "安全空白区"),
}


_SHAPE_DEFAULT_INSETS = {
    "rect": (0.14, 0.16),
    "pill": (0.15, 0.22),
    "circle": (0.18, 0.18),
    "card": (0.16, 0.16),
}

_PILL_NAME_KEYWORDS = (
    "プロデュース",
    "本戦",
    "選抜試験",
    "次へ",
    "開始",
    "詳細",
    "強化",
    "削除",
    "カスタマイズ",
    "交換",
    "チェンジする",
    "リフレッシュ",
    "終了",
    "決定",
    "受け取る",
    "受け取らない",
    "残す",
    "キャンセル",
    "再抽選",
    "捨てる",
    "はい",
    "いいえ",
    "使う",
    "OK",
    "閉じる",
    "再挑戦",
    "スキップ",
    "回復",
)

_CARD_NAME_KEYWORDS = (
    "スキルカード",
    "Pドリンク",
    "候选卡",
    "候选饮料",
    "换出候选卡",
    "待选卡",
    "预览",
    "授業",
    "相談",
    "レッスン",
    "おでかけ",
    "活動支給",
    "特別指導",
    "インターバル",
    "長押し",
)


def infer_click_shape(action: Optional[LegalAction], obs: Optional[ScreenObservation]) -> str:
    """Infer optimal safe-region geometry ('circle' | 'pill' | 'card' | 'rect') for an action."""
    if action is None:
        return "rect"
    atype = str(action.action_type or "").lower()
    payload = action.payload or {}
    name = str(payload.get("name") or action.description or "")
    scene = str(getattr(obs, "scene_type", "") or "").lower()

    if atype == "use_drink" or name.startswith("破棄候補_") or name in ("ホーム", "休む", "<<"):
        return "circle"
    if atype == "play_card":
        return "card"
    if atype == "end_turn" or name == "SKIP":
        return "rect"
    if scene == "produce_event":
        return "pill"
    if any(tok in name for tok in _CARD_NAME_KEYWORDS):
        return "card"
    if any(tok in name for tok in _PILL_NAME_KEYWORDS):
        return "pill"
    return "rect"


def shrink_bbox_to_safe_zone(
    bbox: BoundingBox,
    *,
    shape: str = "rect",
    inset_x: Optional[float] = None,
    inset_y: Optional[float] = None,
    max_inset_px: int = 24,
    frame_size: Optional[Tuple[int, int]] = None,
) -> BoundingBox:
    """
    Inset a raw visual bounding box inward so randomized taps never land on outer border edges,
    rounded pill corners, or adjacent card/button overlap zones.
    """
    x1, y1, x2, y2 = int(bbox.xmin), int(bbox.ymin), int(bbox.xmax), int(bbox.ymax)
    if frame_size is not None:
        fw, fh = int(frame_size[0]), int(frame_size[1])
        x1 = max(0, min(fw - 1, x1))
        y1 = max(0, min(fh - 1, y1))
        x2 = max(x1 + 1, min(fw, x2))
        y2 = max(y1 + 1, min(fh, y2))

    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    def_ix, def_iy = _SHAPE_DEFAULT_INSETS.get(shape, (0.14, 0.16))
    rx = def_ix if inset_x is None else float(inset_x)
    ry = def_iy if inset_y is None else float(inset_y)

    pad_x = min(max_inset_px, int(round(w * rx)))
    pad_y = min(max_inset_px, int(round(h * ry)))
    if w >= 14:
        pad_x = max(2, pad_x)
    if h >= 14:
        pad_y = max(2, pad_y)

    # Guarantee at least a 4px interior span if the original box is >= 4px
    if w - 2 * pad_x < 4:
        pad_x = max(0, (w - 4) // 2)
    if h - 2 * pad_y < 4:
        pad_y = max(0, (h - 4) // 2)

    sx1 = x1 + pad_x
    sy1 = y1 + pad_y
    sx2 = max(sx1 + 1, x2 - pad_x)
    sy2 = max(sy1 + 1, y2 - pad_y)
    return BoundingBox(xmin=sx1, ymin=sy1, xmax=sx2, ymax=sy2)


def refine_action_click_box(
    action: Optional[LegalAction],
    obs: Optional[ScreenObservation],
    frame_size: Optional[Tuple[int, int]],
    *,
    for_confirm_tap: bool = False,
    already_selected: bool = False,
) -> Tuple[Optional[BoundingBox], str]:
    """
    Produce a calibrated, collision-free clickable BoundingBox and shape for `action`.
    Handles 5-card fanned battle hands, lifted selected cards, and wide continue zones.
    """
    if action is None or action.bbox is None:
        return None, "rect"

    shape = infer_click_shape(action, obs)
    b = action.bbox
    x1, y1, x2, y2 = int(b.xmin), int(b.ymin), int(b.xmax), int(b.ymax)
    scene = str(getattr(obs, "scene_type", "") or "").lower()
    payload = action.payload or {}
    name = str(payload.get("name") or "")

    if frame_size is not None:
        fw, fh = int(frame_size[0]), int(frame_size[1])
    else:
        fw, fh = 720, 1600

    # 1. Battle play_card: protect 5-card fanned outer/overlap edges & lifted-card shift
    if action.action_type == "play_card":
        n_hand_slots = max(
            len(getattr(obs, "cards", None) or []),
            int(getattr(obs, "hand_slot_count", 0) or 0),
        )
        if n_hand_slots >= 5:
            # Clamp outer screen edges inward away from border & fan overlap
            min_edge_x = int(round(fw * 0.075))
            max_edge_x = int(round(fw * 0.925))
            x1 = max(min_edge_x, x1)
            x2 = min(max_edge_x, x2)
            if x2 <= x1 + 16:
                cx = max(int(round(fw * 0.135)), min(int(round(fw * 0.865)), (b.xmin + b.xmax) // 2))
                x1, x2 = cx - 28, cx + 28
        # Avoid card bottom title bar / cost badge (top-right) by focusing on central card art body
        card_h = max(1, y2 - y1)
        body_y1 = y1 + int(round(card_h * 0.16))
        body_y2 = y2 - int(round(card_h * 0.22))
        if body_y2 > body_y1 + 20:
            y1, y2 = body_y1, body_y2
        if for_confirm_tap or already_selected:
            lift_px = int(round(fh * 0.022))
            y1 = max(int(round(fh * 0.72)), y1 - lift_px)
            y2 = max(y1 + 24, y2 - lift_px)
        box_raw = BoundingBox(xmin=x1, ymin=y1, xmax=x2, ymax=y2)
        if n_hand_slots >= 5:
            return shrink_bbox_to_safe_zone(
                box_raw,
                shape="card",
                inset_x=0.30,
                inset_y=0.14,
                max_inset_px=42,
                frame_size=frame_size,
            ), "card"
        return shrink_bbox_to_safe_zone(box_raw, shape="card", inset_x=0.18, inset_y=0.12, frame_size=frame_size), "card"

    # 2. Cutscene / skip generic screen-continue tap: widen safely across comfortable mid-lower band
    if scene == "skip" and name == "点击屏幕继续" and len(getattr(obs, "options", None) or []) <= 1:
        wide_box = CALIBRATED_ZONES["continue_tap"].to_bbox(fw, fh)
        return shrink_bbox_to_safe_zone(wide_box, shape="rect", inset_x=0.08, inset_y=0.08, frame_size=frame_size), "rect"

    # 3. Battle SKIP button: ensure strict alignment inside the white rounded square
    if scene == "battle_turn" and (action.action_type == "end_turn" or name == "SKIP"):
        cal = CALIBRATED_ZONES["battle_skip"].to_bbox(fw, fh)
        # Intersect with recognized box if they overlap meaningfully, else trust calibrated box
        ix1, iy1 = max(x1, cal.xmin), max(y1, cal.ymin)
        ix2, iy2 = min(x2, cal.xmax), min(y2, cal.ymax)
        use_box = BoundingBox(xmin=ix1, ymin=iy1, xmax=ix2, ymax=iy2) if (ix2 - ix1 >= 36 and iy2 - iy1 >= 36) else cal
        return shrink_bbox_to_safe_zone(use_box, shape="rect", inset_x=0.16, inset_y=0.16, frame_size=frame_size), "rect"

    box_raw = BoundingBox(xmin=x1, ymin=y1, xmax=x2, ymax=y2)
    return shrink_bbox_to_safe_zone(box_raw, shape=shape, frame_size=frame_size), shape


def sample_point_in_bbox(
    bbox: BoundingBox,
    *,
    shape: str = "rect",
    apply_inset: bool = False,
    frame_size: Optional[Tuple[int, int]] = None,
    rng: Optional[random.Random] = None,
    anchor: Optional[Tuple[int, int]] = None,
    anchor_sigma_px: float = 6.0,
) -> Tuple[int, int]:
    """
    Sample a human-like randomized (x, y) point strictly inside `bbox`.

    - Uses a truncated 2D Gaussian (Fitts's-Law bivariate normal) concentrated naturally
      in the interior of the clickable zone.
    - When `shape == 'circle'`, enforces elliptic boundary rejection so clicks never hit
      dead rectangular corners outside circular buttons/drink icons.
    - When `anchor=(ax, ay)` is supplied (e.g., Tap 2 of a card/schedule double-tap),
      samples coherently near `anchor` while remaining strictly inside `bbox`.
    """
    gen = rng if rng is not None else random
    target = shrink_bbox_to_safe_zone(bbox, shape=shape, frame_size=frame_size) if apply_inset else bbox

    x1, y1, x2, y2 = int(target.xmin), int(target.ymin), int(target.xmax), int(target.ymax)
    if x2 <= x1:
        x2 = x1
    if y2 <= y1:
        y2 = y1

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rx = max(0.5, 0.5 * (x2 - x1))
    ry = max(0.5, 0.5 * (y2 - y1))

    if anchor is not None:
        mu_x = max(float(x1), min(float(x2), float(anchor[0])))
        mu_y = max(float(y1), min(float(y2), float(anchor[1])))
        sig_x = min(float(anchor_sigma_px), max(1.0, rx * 0.45))
        sig_y = min(float(anchor_sigma_px), max(1.0, ry * 0.45))
    else:
        mu_x, mu_y = cx, cy
        # Sigma = 0.50 * half-width => ~95% of draws fall organically inside [-r, +r]
        sig_x = max(0.8, rx * 0.50)
        sig_y = max(0.8, ry * 0.50)

    for _ in range(12):
        px = gen.gauss(mu_x, sig_x)
        py = gen.gauss(mu_y, sig_y)
        if not (x1 <= px <= x2 and y1 <= py <= y2):
            continue
        if shape == "circle":
            nx = (px - cx) / rx
            ny = (py - cy) / ry
            if (nx * nx + ny * ny) > 1.0:
                continue
        ix, iy = int(round(px)), int(round(py))
        if frame_size is not None:
            ix = max(0, min(int(frame_size[0]) - 1, ix))
            iy = max(0, min(int(frame_size[1]) - 1, iy))
        return ix, iy

    # Deterministic clamped fallback if 12 draws all fell outside bounds
    px = max(float(x1), min(float(x2), gen.gauss(mu_x, sig_x * 0.5)))
    py = max(float(y1), min(float(y2), gen.gauss(mu_y, sig_y * 0.5)))
    if shape == "circle":
        nx = (px - cx) / rx
        ny = (py - cy) / ry
        mag = math.hypot(nx, ny)
        if mag > 1.0:
            px = cx + (nx / mag) * rx * 0.92
            py = cy + (ny / mag) * ry * 0.92
    ix, iy = int(round(px)), int(round(py))
    if frame_size is not None:
        ix = max(0, min(int(frame_size[0]) - 1, ix))
        iy = max(0, min(int(frame_size[1]) - 1, iy))
    return ix, iy
