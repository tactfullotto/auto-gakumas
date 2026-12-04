"""Unit & statistical tests for calibrated safe click zones and humanized bbox sampling."""

from __future__ import annotations

import math
from pathlib import Path
import random

import cv2
import numpy as np
import pytest

from demo.core.db import GakumasDB
from demo.maa_bridge.click_zones import (
    CALIBRATED_ZONES,
    infer_click_shape,
    refine_action_click_box,
    sample_point_in_bbox,
    shrink_bbox_to_safe_zone,
)
from demo.maa_bridge.mumu_ipc_controller import MuMuIpcConfig, MuMuIpcController
from demo.maa_bridge.runner import GakumasRunner
from demo.schemas import BoundingBox, DecisionResult, LegalAction, RecognizedCard, ScreenObservation
from demo.vision.live_adb_recognizer import LiveScreenRecognizer


def test_shrink_and_sample_rect_pill_card_circle_invariants():
    rng = random.Random(2026)

    # 1. Pill button (e.g., home プロデュース)
    pill_box = CALIBRATED_ZONES["home_produce"].to_bbox(720, 1600)
    safe_pill = shrink_bbox_to_safe_zone(pill_box, shape="pill", frame_size=(720, 1600))
    assert safe_pill.xmin > pill_box.xmin and safe_pill.xmax < pill_box.xmax
    assert safe_pill.ymin > pill_box.ymin and safe_pill.ymax < pill_box.ymax

    pts_pill = [sample_point_in_bbox(safe_pill, shape="pill", frame_size=(720, 1600), rng=rng) for _ in range(400)]
    for x, y in pts_pill:
        assert safe_pill.xmin <= x <= safe_pill.xmax
        assert safe_pill.ymin <= y <= safe_pill.ymax
    assert len(set(pts_pill)) >= 120  # natural spread, not fixed center

    # 2. Circular drink icon (66x66) — every sampled point must lie strictly inside inscribed ellipse
    drink_box = BoundingBox(xmin=27, ymin=1488, xmax=93, ymax=1554)
    safe_circle = shrink_bbox_to_safe_zone(drink_box, shape="circle", frame_size=(720, 1600))
    cx = 0.5 * (safe_circle.xmin + safe_circle.xmax)
    cy = 0.5 * (safe_circle.ymin + safe_circle.ymax)
    rx = 0.5 * (safe_circle.xmax - safe_circle.xmin)
    ry = 0.5 * (safe_circle.ymax - safe_circle.ymin)
    pts_circle = [sample_point_in_bbox(safe_circle, shape="circle", frame_size=(720, 1600), rng=rng) for _ in range(400)]
    for x, y in pts_circle:
        assert safe_circle.xmin <= x <= safe_circle.xmax
        assert safe_circle.ymin <= y <= safe_circle.ymax
        # Allow rounding tolerance of 0.5px on integer grid
        norm_dist = math.hypot((x - cx) / (rx + 0.75), (y - cy) / (ry + 0.75))
        assert norm_dist <= 1.05
    assert len(set(pts_circle)) >= 80

    # 3. Coherent double-tap anchor stays close to Tap 1 and strictly inside confirm box
    tap1 = (320, 1310)
    confirm_box = BoundingBox(xmin=280, ymin=1210, xmax=420, ymax=1340)
    tap2_pts = [
        sample_point_in_bbox(confirm_box, shape="card", frame_size=(720, 1600), rng=rng, anchor=tap1, anchor_sigma_px=6.0)
        for _ in range(200)
    ]
    mean_dist = sum(math.hypot(x - tap1[0], y - tap1[1]) for x, y in tap2_pts) / len(tap2_pts)
    assert mean_dist < 14.0
    for x, y in tap2_pts:
        assert confirm_box.xmin <= x <= confirm_box.xmax
        assert confirm_box.ymin <= y <= confirm_box.ymax


def test_refine_action_click_box_battle_5card_skip_and_continue():
    # 1. 5-card fanned outer card gets clamped inward & lifted on confirm tap
    outer_card = RecognizedCard(
        card_id=129,
        name="ワクワクが止まらない+",
        bbox=BoundingBox(xmin=10, ymin=1184, xmax=160, ymax=1456),
    )
    obs_5 = ScreenObservation(scene_type="battle_turn", cards=[outer_card], hand_slot_count=5)
    act_card = LegalAction(
        choice_id=0,
        action_type="play_card",
        description="play",
        bbox=outer_card.bbox,
        payload={"name": outer_card.name},
    )
    tap1_box, shape1 = refine_action_click_box(act_card, obs_5, (720, 1600), for_confirm_tap=False)
    tap2_box, _ = refine_action_click_box(act_card, obs_5, (720, 1600), for_confirm_tap=True)
    assert shape1 == "card"
    assert tap1_box is not None and tap2_box is not None
    assert tap1_box.xmin >= int(round(720 * 0.075))
    assert tap2_box.ymin < tap1_box.ymin  # lifted upward for confirm tap

    # 2. Battle SKIP aligns strictly inside white button (628..702, 1064..1136)
    act_skip = LegalAction(
        choice_id=1,
        action_type="end_turn",
        description="SKIP",
        bbox=BoundingBox(xmin=630, ymin=1080, xmax=709, ymax=1164),  # intentionally shifted low
        payload={"name": "SKIP"},
    )
    skip_box, _ = refine_action_click_box(act_skip, obs_5, (720, 1600))
    assert skip_box is not None
    assert skip_box.ymin >= 1064 and skip_box.ymax <= 1136

    # 3. Skip cutscene continue widens naturally
    obs_skip = ScreenObservation(
        scene_type="skip",
        options=[{"choice_id": 0, "name": "点击屏幕继续", "bbox": BoundingBox(xmin=260, ymin=1246, xmax=460, ymax=1406).model_dump()}],
    )
    act_cont = LegalAction(
        choice_id=0,
        action_type="pick_option",
        description="继续",
        bbox=BoundingBox(xmin=260, ymin=1246, xmax=460, ymax=1406),
        payload={"name": "点击屏幕继续"},
    )
    cont_box, _ = refine_action_click_box(act_cont, obs_skip, (720, 1600))
    assert cont_box is not None
    assert (cont_box.xmax - cont_box.xmin) >= 260


def test_calibrated_recognizer_boxes_on_real_live4_frames():
    """Verify battle SKIP & shop exit hitboxes stay strictly inside real UI buttons on Run 4 frames."""
    battle_p = Path("debug_frames_logic_31_live4/battle_W9_rem12_step252.png")
    shop_p = Path("debug_frames_logic_31_live4/shop_W6_step138.png")
    if not (battle_p.exists() and shop_p.exists()):
        pytest.skip("Run 4 debug frames not present on disk")

    db = GakumasDB("gakumas_library.db")
    try:
        rec = LiveScreenRecognizer(db=db, plan="logic", p_idol_id=31)
        b_rgb = cv2.cvtColor(cv2.imread(str(battle_p)), cv2.COLOR_BGR2RGB)
        b_obs = rec.recognize(b_rgb)
        skip_opt = next((o for o in (b_obs.options or []) if o.get("name") == "SKIP"), None)
        assert skip_opt is not None
        sb = skip_opt["bbox"]
        assert 620 <= sb["xmin"] <= 635 and 695 <= sb["xmax"] <= 712
        assert 1055 <= sb["ymin"] <= 1070 and 1130 <= sb["ymax"] <= 1145

        s_rgb = cv2.cvtColor(cv2.imread(str(shop_p)), cv2.COLOR_BGR2RGB)
        s_obs = rec.recognize(s_rgb)
        exit_opt = next((o for o in (s_obs.options or []) if o.get("name") == "終了"), None)
        assert exit_opt is not None
        eb = exit_opt["bbox"]
        assert eb["xmin"] >= 565  # never overhangs left into desk background
        assert eb["xmax"] <= 716
        assert 1208 <= eb["ymin"] <= 1225 and 1272 <= eb["ymax"] <= 1290
    finally:
        db.close()


def test_runner_humanized_bbox_clicking_respects_toggle(tmp_path: Path):
    """Live MuMuIpcController samples randomized points inside safe_box when humanize=True, exact center when False."""
    from demo.tests.test_mumu_ipc_controller import _FakeNemuDll

    dll_file = tmp_path / "MuMu" / "nx_main" / "sdk" / "external_renderer_ipc.dll"
    dll_file.parent.mkdir(parents=True)
    dll_file.write_bytes(b"MZ")

    class _StubAgent:
        def decide(self, prompt, legal_actions, **kwargs):
            return DecisionResult(choice_id=0, reason="stub", source="local")

    pill = BoundingBox(xmin=218, ymin=1276, xmax=502, ymax=1364)
    obs_home = ScreenObservation(
        scene_type="home",
        options=[{"choice_id": 0, "name": "プロデュース", "title": "プロデュース", "bbox": pill.model_dump()}],
    )

    # Case A: humanize=True -> varied clicks strictly inside safe interior of pill
    fake_a = _FakeNemuDll(width=720, height=1600)
    ctrl_a = MuMuIpcController(
        config=MuMuIpcConfig(mumu_path=str(tmp_path / "MuMu"), humanize=True),
        dll_loader=lambda _p: fake_a,
        sleep_fn=lambda _s: None,
    )
    ctrl_a.connect()
    runner_a = GakumasRunner(mode="mumu_ipc", controller=ctrl_a, agent=_StubAgent(), idle_blank_tap_seconds=0)
    runner_a._click_rng = random.Random(7)
    runner_a.scene_routing_reco.recognize = lambda _f: obs_home  # type: ignore[method-assign]
    safe_pill = shrink_bbox_to_safe_zone(pill, shape="pill", frame_size=(720, 1600))
    clicks_a = []
    for _ in range(12):
        res = runner_a.run_once()
        assert res.success and res.click_coords is not None and res.click_bbox is not None
        x, y = res.click_coords
        assert safe_pill.xmin <= x <= safe_pill.xmax
        assert safe_pill.ymin <= y <= safe_pill.ymax
        clicks_a.append((x, y))
    assert len(set(clicks_a)) >= 8
    runner_a.stop()

    # Case B: humanize=False -> deterministic exact center
    fake_b = _FakeNemuDll(width=720, height=1600)
    ctrl_b = MuMuIpcController(
        config=MuMuIpcConfig(mumu_path=str(tmp_path / "MuMu"), humanize=False),
        dll_loader=lambda _p: fake_b,
        sleep_fn=lambda _s: None,
    )
    ctrl_b.connect()
    runner_b = GakumasRunner(mode="mumu_ipc", controller=ctrl_b, agent=_StubAgent(), idle_blank_tap_seconds=0)
    runner_b.scene_routing_reco.recognize = lambda _f: obs_home  # type: ignore[method-assign]
    res_b = runner_b.run_once()
    assert res_b.click_coords == pill.center()
    runner_b.stop()
