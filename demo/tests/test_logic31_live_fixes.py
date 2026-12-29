"""Regression tests for live ADB run (p_idol=#31 Logic Motivation) P0 & P1 fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.tracker import GameStateTracker
from demo.schemas import BoundingBox, LegalAction, RecognizedCard, RecognizedDrink, ScreenObservation
from demo.sim.battle_simulator import (
    BattleConfig,
    HeadlessBattleSimulator,
    _make_card_config,
    _make_drink_config,
)
from demo.sim.live_battle_planner import (
    LiveBattlePlanner,
    LiveBattlePlannerConfig,
    build_live_battle_config,
)
from demo.sim.rl_env import GakumasActionCodec
from demo.vision.live_adb_recognizer import LiveScreenRecognizer

DB_PATH = Path(__file__).resolve().parents[2] / "gakumas_library.db"
BB = BoundingBox(xmin=0, ymin=0, xmax=100, ymax=100)


@pytest.fixture(scope="module")
def db() -> GakumasDB:
    return GakumasDB(str(DB_PATH))


def _make_battle_obs(
    *,
    plan: str = "logic",
    week: int = 9,
    turn: int = 8,
    turns_remaining: int = 6,
    stamina: int = 26,
    max_stamina: int = 44,
    genki: int = 548,
    score: int = 100_000,
    cards: list[RecognizedCard] | None = None,
    drinks: list[RecognizedDrink] | None = None,
    buffs: dict[str, int] | None = None,
) -> ScreenObservation:
    return ScreenObservation(
        scene_type="battle_turn",
        plan=plan,
        scenario_id="hif_honsen",
        week=week,
        total_weeks=9,
        turn=turn,
        turns_remaining=turns_remaining,
        stamina=stamina,
        max_stamina=max_stamina,
        genki=genki,
        score=score,
        buffs=dict(buffs or {"goodImpressionTurns": 55, "motivation": 86}),
        cards=list(cards or []),
        drinks=list(drinks or []),
    )


def test_p0_1_tracker_genki_truncation_guard_and_zeroing(db: GakumasDB) -> None:
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr.genki = 548
    obs_trunc = _make_battle_obs(genki=5)
    tr.reconcile_live_battle_state(obs_trunc, db=db)
    assert obs_trunc.genki == 548
    assert tr.genki == 548

    obs_prefix = _make_battle_obs(genki=54)
    tr.reconcile_live_battle_state(obs_prefix, db=db)
    assert obs_prefix.genki == 548

    # Legitimate small cost drop (e.g. -18) is accepted
    tr.genki = 24
    obs_cost = _make_battle_obs(genki=6)
    tr.reconcile_live_battle_state(obs_cost, db=db)
    assert obs_cost.genki == 6
    assert tr.genki == 6

    # Explicit genki=0 card (#152 届いて！) zeroes genki cleanly
    tr.genki = 800
    tr._last_card_zeroed_genki = True
    obs_zero = _make_battle_obs(genki=0)
    tr.reconcile_live_battle_state(obs_zero, db=db)
    assert obs_zero.genki == 0
    assert tr.genki == 0


def test_p0_1_planner_sim_genki_truncation_guard(db: GakumasDB) -> None:
    planner = LiveBattlePlanner(db, LiveBattlePlannerConfig(ppo_episodes=10))
    cfg = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=31,
        deck_card_ids=[273, 517, 171, 251, 399, 521, 132, 139, 129, 713, 297, 135],
        total_turns=12,
    )
    sim = HeadlessBattleSimulator(cfg)
    sim.genki = 1260
    sim.consumed_genki = 10
    planner._sim = sim
    planner._battle_cfg = cfg
    planner._battle_initial_turns = 12
    planner._pending_step_feedback = {
        "action_type": "play_card",
        "base_id": 138,
        "zeroes_genki": False,
        "is_extra_turn": False,
        "sim_advanced_turn": False,
    }

    obs_bad = _make_battle_obs(turns_remaining=5, genki=126)
    planner._sync_sim_to_observation(obs_bad, [])
    assert sim.genki == 1260
    assert sim.consumed_genki == 10

    # When zeroes_genki=True (#152), live_g=0 is accepted
    planner._pending_step_feedback = {
        "action_type": "play_card",
        "base_id": 152,
        "zeroes_genki": True,
        "is_extra_turn": False,
        "sim_advanced_turn": False,
    }
    obs_zero = _make_battle_obs(turns_remaining=5, genki=0)
    planner._sync_sim_to_observation(obs_zero, [])
    assert sim.genki == 0


def test_p0_2_motivation_removal_scoring_and_customization_marker(db: GakumasDB) -> None:
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr.p_idol_id = 31
    tr.card_memory_hooks = {152: {"has_customization_marker": True}}
    ag = LocalHybridDecisionAgent(db)
    ag.tracker = tr

    # has_customization_marker protects #152 from removal (-18000)
    assert ag.is_protected_from_removal(152, p_idol_id=31, plan="logic") is True
    c152 = db.get_card_by_id(152)
    sc152_cust = ag._score_skill_card(
        card_id=152,
        title=c152["name"],
        desc=c152["description"],
        target_effect="motivation",
        guide=None,
        plan="logic",
        for_removal=True,
        p_idol_id=31,
        ignore_upgrade=True,
    )
    assert sc152_cust == -18_000

    # Even without customization marker, Motivation build protects #152 & #517, while N basics remain removable
    tr.card_memory_hooks = {}
    for cid in (152, 517):
        row = db.get_card_by_id(cid)
        sc = ag._score_skill_card(
            card_id=cid,
            title=row["name"],
            desc=row["description"],
            target_effect="motivation",
            guide=None,
            plan="logic",
            for_removal=True,
            p_idol_id=31,
            ignore_upgrade=True,
        )
        assert sc <= -1_500, f"Expected #{cid} {row['name']} protected in motivation build, got {sc}"

    for n_cid in (652, 679):
        row = db.get_card_by_id(n_cid)
        sc = ag._score_skill_card(
            card_id=n_cid,
            title=row["name"],
            desc=row["description"],
            target_effect="motivation",
            guide=None,
            plan="logic",
            for_removal=True,
            p_idol_id=31,
            ignore_upgrade=True,
        )
        assert sc == 1_500, f"Expected N basic card #{n_cid} removable (+1500), got {sc}"


def test_p0_3_w6_low_hp_chooses_soudan_and_popup_cancel_bounded(db: GakumasDB) -> None:
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr.produce_deck = [273, 23]
    ag = LocalHybridDecisionAgent(db)
    ag.tracker = tr

    obs_sched = ScreenObservation(
        scene_type="produce_schedule",
        plan="logic",
        scenario_id="hif_honsen",
        week=6,
        stamina=2,
        max_stamina=44,
        p_points=380,
    )
    acts_sched = [
        LegalAction(choice_id=0, action_type="pick_option", description="休む (休息恢复体力)", bbox=BB, payload={"name": "休む"}),
        LegalAction(choice_id=1, action_type="pick_option", description="相談 (商店与削除)", bbox=BB, payload={"name": "相談"}),
    ]
    res = ag.decide(prompt="", legal_actions=acts_sched, obs=obs_sched, p_idol_id=31)
    assert res.choice_id == 1

    # Circuit-breaker on W6 rest modal cancel: max 2 cancels, then does not loop forever
    obs_pop = ScreenObservation(
        scene_type="popup",
        plan="logic",
        scenario_id="hif_honsen",
        week=6,
        stamina=2,
        max_stamina=44,
        raw_text="休み確認 休みますか",
    )
    acts_pop = [
        LegalAction(choice_id=0, action_type="pick_option", description="休む确认", bbox=BB, payload={"name": "休む"}),
        LegalAction(choice_id=1, action_type="pick_option", description="キャンセル", bbox=BB, payload={"name": "キャンセル"}),
    ]
    r1 = ag._decide_popup(acts_pop, obs_pop)
    r2 = ag._decide_popup(acts_pop, obs_pop)
    assert r1.choice_id == 1 and "相談" in r1.reason
    assert r2.choice_id == 1 and "相談" in r2.reason
    # General HP recheck cancels at most 2 more times, then confirms rest (never infinite!)
    _ = ag._decide_popup(acts_pop, obs_pop)
    _ = ag._decide_popup(acts_pop, obs_pop)
    r5 = ag._decide_popup(acts_pop, obs_pop)
    assert r5.choice_id == 0


def test_p0_4_empty_hand_forbids_exchange_and_upgrade_drinks(db: GakumasDB) -> None:
    cfg = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=31,
        deck_card_ids=[273, 517, 171, 251, 399, 521],
        total_turns=10,
    )
    sim = HeadlessBattleSimulator(cfg)
    d9 = _make_drink_config(db, 9)   # ミックススムージー (exchangeHand)
    d11 = _make_drink_config(db, 11) # フレッシュビネガー (upgradeHand)
    d18 = _make_drink_config(db, 18) # 初星ホエイプロテイン (+1 use)
    d25 = _make_drink_config(db, 25) # 特製ハツボシエキス (active retrigger)
    d23 = _make_drink_config(db, 23) # 厳選初星ティー (EOT GI+1 — still valid on empty hand)

    assert sim.can_use_drink(d9, hand_size=0) is False
    assert sim.can_use_drink(d11, hand_size=0) is False
    assert sim.can_use_drink(d18, hand_size=0) is False
    assert sim.can_use_drink(d25, hand_size=0) is False
    assert sim.can_use_drink(d23, hand_size=0) is True

    assert sim.can_use_drink(d9, hand_size=3) is True
    assert sim.can_use_drink(d11, hand_size=3) is True


def test_p1_5_pretrain_compat_tolerates_missing_basic_n_card(db: GakumasDB) -> None:
    planner = LiveBattlePlanner(db, LiveBattlePlannerConfig(ppo_episodes=200))
    base_deck = [273, 517, 171, 251, 399, 521, 132, 139, 129, 713]
    pre_cfg = build_live_battle_config(db=db, plan="logic", p_idol_id=31, deck_card_ids=base_deck, total_turns=12)
    live_cfg_basic = build_live_battle_config(db=db, plan="logic", p_idol_id=31, deck_card_ids=base_deck + [652], total_turns=12)
    live_cfg_ssr = build_live_battle_config(db=db, plan="logic", p_idol_id=31, deck_card_ids=base_deck + [152], total_turns=12)

    pre_codec = GakumasActionCodec(pre_cfg)
    live_codec_basic = GakumasActionCodec(live_cfg_basic)
    live_codec_ssr = GakumasActionCodec(live_cfg_ssr)

    fake_job = SimpleNamespace(
        scenario_id="hif_honsen",
        plan="logic",
        p_idol_id=31,
        target_turns=12,
        ppo_hidden_dim=planner.cfg.ppo_hidden_dim,
        finisher_window=2,
        ppo_episodes=200,
        hooks_sig=(),
        custs_sig=(),
        codec=pre_codec,
        deck_ids=tuple(base_deck),
    )

    ok_basic, reason_basic = planner._is_pretrain_compatible(
        fake_job,
        scenario_id="hif_honsen",
        plan="logic",
        p_idol_id=31,
        total_turns=12,
        deck_ids=base_deck + [652],
        hooks_sig=(),
        custs_sig=(),
        live_codec=live_codec_basic,
        eff_ppo_episodes=200,
        finisher_window=2,
    )
    assert ok_basic is True
    assert "basic_fallback" in reason_basic

    ok_ssr, _ = planner._is_pretrain_compatible(
        fake_job,
        scenario_id="hif_honsen",
        plan="logic",
        p_idol_id=31,
        total_turns=12,
        deck_ids=base_deck + [152],
        hooks_sig=(),
        custs_sig=(),
        live_codec=live_codec_ssr,
        eff_ppo_episodes=200,
        finisher_window=2,
    )
    assert ok_ssr is False


def test_p1_6_tracker_snaps_flickered_base_hand_card_to_owned_upgraded(db: GakumasDB) -> None:
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr.produce_deck = [139, 399, 298, 299]
    obs = _make_battle_obs(
        cards=[
            RecognizedCard(card_id=138, name="ゆめみごこち", upgraded=False, bbox=BB),
            RecognizedCard(card_id=398, name="きらきら紙吹雪", upgraded=False, bbox=BB),
            RecognizedCard(card_id=298, name="オトメゴコロ", upgraded=False, bbox=BB),
        ]
    )
    tr.reconcile_live_battle_state(obs, db=db)
    assert obs.cards[0].card_id == 139 and obs.cards[0].upgraded is True
    assert obs.cards[1].card_id == 399 and obs.cards[1].upgraded is True
    assert obs.cards[2].card_id == 298 and obs.cards[2].upgraded is False


def test_p1_7_extra_turn_card_lag_does_not_falsely_advance_turn(db: GakumasDB) -> None:
    planner = LiveBattlePlanner(db, LiveBattlePlannerConfig(ppo_episodes=10))
    cfg = build_live_battle_config(
        db=db,
        plan="logic",
        p_idol_id=31,
        deck_card_ids=[171, 713, 399, 273, 517, 521],
        total_turns=10,
    )
    sim = HeadlessBattleSimulator(cfg)
    sim.turn = 2
    sim.turns_elapsed = 1
    sim.turns_remaining = 9
    sim.extra_turns_granted = 1
    sim.timed_score_buffs.append([0.5, 2, False])

    planner._sim = sim
    planner._battle_cfg = cfg
    planner._battle_initial_turns = 9
    planner._pending_step_feedback = {
        "action_type": "play_card",
        "card_id": 171,
        "base_id": 170,
        "is_extra_turn": True,
        "zeroes_genki": False,
        "sim_advanced_turn": False,
        "pre_turn": 2,
        "pre_rem": 8,
        "pre_hand_bases": [712, 170],
    }

    obs_lag = _make_battle_obs(
        turns_remaining=8,
        cards=[RecognizedCard(card_id=713, name="気まぐれハート+", upgraded=True, bbox=BB)],
    )
    planner._sync_sim_to_observation(obs_lag, [])
    assert sim.turn == 2
    assert sim.turns_remaining == 9
    assert sim.timed_score_buffs[0][1] == 2


def test_p1_8_post_w9_memory_showcase_skips_card_scan(db: GakumasDB) -> None:
    ag = LocalHybridDecisionAgent(db)
    obs_w9 = ScreenObservation(
        scene_type="card_reward",
        plan="logic",
        scenario_id="hif_honsen",
        week=9,
        raw_text="メモリー獲得 次へ",
    )
    acts = [
        LegalAction(choice_id=0, action_type="pick_option", description="确认领取当前选中卡: 光のステージ (点击次へ确认)", bbox=BB, payload={"name": "受け取る", "card_id": 254, "title": "光のステージ", "slot_idx": 0}),
        LegalAction(choice_id=1, action_type="pick_option", description="预览第2张候选卡", bbox=BB, payload={"name": "预览第2张候选卡", "slot_idx": 1}),
        LegalAction(choice_id=2, action_type="pick_option", description="预览第3张候选卡", bbox=BB, payload={"name": "预览第3张候选卡", "slot_idx": 2}),
        LegalAction(choice_id=3, action_type="pick_option", description="预览第4张候选卡", bbox=BB, payload={"name": "预览第4张候选卡", "slot_idx": 3}),
    ]
    res = ag._decide_card_reward(acts, obs_w9, p_idol_id=31)
    assert res.choice_id == 0
    assert "post-exam" in res.reason


def test_run2_p0_no_rogue_retry_on_passed_result_and_retry_confirm_cancel(db: GakumasDB, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
    h, w = 1600, 720
    bright = np.full((h, w, 3), 245, dtype=np.uint8)

    # 1. Bottom-left white 再挑戦 on passed H.I.F result screen (even if orange 次へ wasn't OCR'd yet) must NOT be exposed.
    lines_result = [
        {"text": "現在順位 1,381,160+991,836=2,372,996", "bbox": [120, 700, 600, 740]},
        {"text": "再挑戦", "bbox": [90, 1435, 195, 1475]},
    ]
    monkeypatch.setattr(rec, "_ocr_bottom_orange_button", lambda _f, _w, _h: None)
    opts = rec._extract_bottom_and_list_options(lines_result, w, h, frame=bright)
    assert all("再挑戦" not in str(o.get("name") or "") for o in opts)

    # 2. Truncated "再挑戦確" voluntary-retry popup (キャンセル + 決定, no exam-failure cue) routes to popup -> キャンセル!
    dim = np.full((h, w, 3), 240, dtype=np.uint8)
    dim[10:120, 10:120] = (30, 30, 35)
    lines_vol_modal = [
        {"text": "再挑戦確", "bbox": [260, 560, 460, 600]},
        {"text": "再挑戦を行いますか？", "bbox": [180, 680, 540, 720]},
        {"text": "キャンセル", "bbox": [110, 1450, 290, 1495]},
        {"text": "決定", "bbox": [450, 1450, 560, 1495]},
    ]
    monkeypatch.setattr(rec.ocr, "recognize_array", lambda _a, *_args, **_kw: {"text": " ".join(l["text"] for l in lines_vol_modal), "lines": lines_vol_modal})
    obs_vol = rec.recognize(dim, plan="logic")
    assert obs_vol.scene_type == "popup"
    assert [o.get("name") for o in obs_vol.options] == ["キャンセル"]

    # 3. Genuine failed-exam retry modal still routes to popup -> 再挑戦.
    lines_fail_modal = [
        {"text": "再挑戦が可能ですが本当に終了しますか?", "bbox": [59, 1270, 508, 1292]},
        {"text": "プロデュース終了を選択した場合は失敗となります", "bbox": [61, 1306, 608, 1328]},
        {"text": "〇再挑戦", "bbox": [389, 1456, 564, 1503]},
    ]
    monkeypatch.setattr(rec.ocr, "recognize_array", lambda _a, *_args, **_kw: {"text": " ".join(l["text"] for l in lines_fail_modal), "lines": lines_fail_modal})
    obs_fail = rec.recognize(dim, plan="logic")
    assert obs_fail.scene_type == "popup"
    assert [o.get("name") for o in obs_fail.options] == ["再挑戦"]


def test_run2_p1_w8_change_grid_short_card_nemuke(db: GakumasDB) -> None:
    import pathlib
    p = pathlib.Path("debug_frames_logic_31_live2/card_reward_W8_step218.png")
    if not p.exists():
        pytest.skip("W8 step 218 debug frame not present")
    import cv2
    rec = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    obs = rec.recognize(img, plan="logic")
    assert obs.scene_type == "card_reward"
    assert obs.options and obs.options[0].get("name") == "チェンジする"
    assert obs.options[0].get("card_id") == 23


def test_run2_p1_shop_change_commits_deck_and_upgraded_pretrain_compat(db: GakumasDB) -> None:
    ag = LocalHybridDecisionAgent(db)
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr.produce_deck = [273, 153, 171, 23, 135]
    ag.tracker = tr
    # 1. Swapping out un-upgraded #23 眠気 adds #98 アイドル宣言 as un-upgraded
    ag._pending_change_gain_card_id = 98
    ag._commit_change_to_tracker(23, "眠気")
    assert 23 not in tr.produce_deck and 98 in tr.produce_deck

    # 2. Swapping out upgraded #135 イメトレ+ promotes incoming #98 -> #99 アイドル宣言+
    tr.produce_deck = [273, 153, 171, 135]
    ag._pending_change_gain_card_id = 98
    ag._commit_change_to_tracker(135, "イメトレ+")
    assert 135 not in tr.produce_deck and 99 in tr.produce_deck

    # 3. _is_pretrain_compatible tolerates base->upgraded promotion (#98 -> #99)
    planner = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig(ppo_episodes=8, ismcts_simulations=4))
    base_deck = [273, 517, 171, 251, 399, 521, 153, 139, 129, 98]
    live_deck = [273, 517, 171, 251, 399, 521, 153, 139, 129, 99]
    cfg_pre = BattleConfig(
        scenario_id="hif_honsen", stage_name="W9", p_idol_id=31, idol_name="花海佑芽", plan="logic",
        idol_stats={"vocal": 2000, "dance": 2500, "visual": 1400}, initial_stamina=30, max_stamina=44,
        total_turns=12, deck=[_make_card_config(db, cid) for cid in base_deck],
    )
    cfg_live = BattleConfig(
        scenario_id="hif_honsen", stage_name="W9", p_idol_id=31, idol_name="花海佑芽", plan="logic",
        idol_stats={"vocal": 2000, "dance": 2500, "visual": 1400}, initial_stamina=30, max_stamina=44,
        total_turns=12, deck=[_make_card_config(db, cid) for cid in live_deck],
    )
    codec_pre = GakumasActionCodec(cfg_pre, db=db)
    codec_live = GakumasActionCodec(cfg_live, db=db)
    from types import SimpleNamespace
    job = SimpleNamespace(
        scenario_id="hif_honsen", plan="logic", p_idol_id=31, target_turns=12,
        ppo_hidden_dim=planner.cfg.ppo_hidden_dim, finisher_window=0, ppo_episodes=8,
        hooks_sig=(), custs_sig=(), codec=codec_pre, deck_ids=tuple(base_deck),
    )
    ok, reason = planner._is_pretrain_compatible(
        job,
        scenario_id="hif_honsen", plan="logic", p_idol_id=31, total_turns=12,
        deck_ids=live_deck, hooks_sig=(), custs_sig=(), live_codec=codec_live,
        eff_ppo_episodes=8, finisher_window=0,
    )
    assert ok, f"Expected base->upgraded pretrain compatibility, got {reason}"


def test_run2_p2_motivation_truncation_and_4digit_genki_tolerance(db: GakumasDB) -> None:
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    # 1. Motivation 107 -> 1 / 12 single-frame drop is rejected in tracker.reconcile_live_battle_state
    obs_m1 = _make_battle_obs(genki=1275, buffs={"motivation": 107, "goodImpressionTurns": 26})
    tr.reconcile_live_battle_state(obs_m1, db=db)
    assert tr.buffs["motivation"] == 107

    obs_m2 = _make_battle_obs(genki=1148, buffs={"motivation": 1, "goodImpressionTurns": 26})
    tr.reconcile_live_battle_state(obs_m2, db=db)
    assert obs_m2.buffs["motivation"] == 107
    # 4-digit genki drift (1275 -> 1148, only 10% below) is accepted as genuine HUD sync
    assert obs_m2.genki == 1148 and tr.genki == 1148

    # Real genki truncation (1148 -> 269, >35% drop) is still rejected
    obs_m3 = _make_battle_obs(genki=269, buffs={"motivation": 117, "goodImpressionTurns": 26})
    tr.reconcile_live_battle_state(obs_m3, db=db)
    assert obs_m3.genki == 1148 and tr.genki == 1148
    assert obs_m3.buffs["motivation"] == 117


def test_run2_extra_turn_pill_and_penultimate_399_draw_cap5(db: GakumasDB) -> None:
    import pathlib, random
    from demo.sim.battle_simulator import TurnMultiplierSpec
    from demo.sim.ismcts import ISMCTSAgent, ISMCTSConfig
    from demo.sim.rl_env import GakumasFeatureEncoder

    # 1. Real battle frames with +1 pill return base+1; frame without pill returns base
    p_no_pill = pathlib.Path("debug_frames_logic_31_live2/battle_W9_rem7_step262.png")
    p_with_pill = pathlib.Path("debug_frames_logic_31_live2/battle_W9_rem1_step276.png")
    if p_no_pill.exists() and p_with_pill.exists():
        import cv2
        rec_a = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
        obs_a = rec_a.recognize(cv2.cvtColor(cv2.imread(str(p_no_pill)), cv2.COLOR_BGR2RGB), plan="logic")
        assert obs_a.turns_remaining == 7
        rec_b = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
        obs_b = rec_b.recognize(cv2.cvtColor(cv2.imread(str(p_with_pill)), cv2.COLOR_BGR2RGB), plan="logic")
        assert obs_b.turns_remaining == 2

    # 2. #399 きらきら紙吹雪+ next-turn drawCard(2) caps at MAX_HAND_SIZE=5 (even with extra #251 draw)
    #    and guarantees drawing #153 届いて！+ when active deck <= 5 cards.
    deck_5 = [399, 153, 139, 679, 23]
    cfg5 = BattleConfig(
        scenario_id="hif_honsen", stage_name="W9", p_idol_id=31, idol_name="花海佑芽", plan="logic",
        idol_stats={"vocal": 2114, "dance": 2734, "visual": 1381},
        initial_stamina=23, max_stamina=44, initial_genki=2021, initial_good_impression=26, initial_motivation=123,
        total_turns=2,
        turn_schedule=[TurnMultiplierSpec("Da", 40.47), TurnMultiplierSpec("Da", 40.47)],
        deck=[_make_card_config(db, cid) for cid in deck_5],
    )
    sim5 = HeadlessBattleSimulator(cfg5, db=db, seed=11)
    all5 = sim5.hand + sim5.draw_pile + sim5.discard_pile
    by_id = {c.cfg.card_id: c for c in all5}
    sim5.hand = [by_id[153], by_id[399]]
    sim5.draw_pile = [by_id[679], by_id[23]]
    sim5.discard_pile = [by_id[139]]
    sim5.play_card(1)  # Play #399 on penultimate turn -> ends turn -> next turn draws 3+2=5 (cap=5)
    assert len(sim5.hand) == 5 == sim5.MAX_HAND_SIZE
    assert any(c.cfg.card_id == 153 for c in sim5.hand)

    # Even with 8 cards + both #399 (+2) and #251 (+1), hand size stays strictly <= 5!
    deck_8 = [399, 251, 153, 139, 679, 23, 307, 174]
    cfg8 = BattleConfig(
        scenario_id="hif_honsen", stage_name="W9", p_idol_id=31, idol_name="花海佑芽", plan="logic",
        idol_stats={"vocal": 2114, "dance": 2734, "visual": 1381},
        initial_stamina=30, max_stamina=44, initial_genki=500, initial_good_impression=20, initial_motivation=80,
        total_turns=3, deck=[_make_card_config(db, cid) for cid in deck_8],
    )
    sim8 = HeadlessBattleSimulator(cfg8, db=db, seed=7)
    all8 = sim8.hand + sim8.draw_pile + sim8.discard_pile
    b8 = {c.cfg.card_id: c for c in all8}
    sim8.hand = [b8[251], b8[399], b8[153]]
    sim8.draw_pile = [b8[139], b8[679], b8[23], b8[307], b8[174]]
    sim8.discard_pile = []
    sim8.card_uses_remaining = 2
    sim8.play_card(0)  # #251 (next turn +1)
    sim8.play_card(0)  # #399 (next turn +2) -> total 3+1+2=6 attempted draws, strictly capped at 5
    assert len(sim8.hand) == 5 == sim8.MAX_HAND_SIZE

    # 3. At rem=2 with hand=[#399, #153, #307], ISMCTS chooses #399 きらきら紙吹雪+ over #307 and holds #153!
    deck_6 = [399, 153, 307, 139, 679, 23]
    cfg6 = BattleConfig(
        scenario_id="hif_honsen", stage_name="W9", p_idol_id=31, idol_name="花海佑芽", plan="logic",
        idol_stats={"vocal": 2114, "dance": 2734, "visual": 1381},
        initial_stamina=23, max_stamina=44, initial_genki=1296, initial_good_impression=26, initial_motivation=117,
        total_turns=2,
        turn_schedule=[TurnMultiplierSpec("Da", 40.47), TurnMultiplierSpec("Da", 40.47)],
        deck=[_make_card_config(db, cid) for cid in deck_6],
    )
    sim6 = HeadlessBattleSimulator(cfg6, db=db, seed=42)
    all6 = sim6.hand + sim6.draw_pile + sim6.discard_pile
    b6 = {c.cfg.card_id: c for c in all6}
    sim6.hand = [b6[399], b6[153], b6[307]]
    sim6.draw_pile = [b6[139], b6[23]]
    sim6.discard_pile = [b6[679]]
    codec6 = GakumasActionCodec(cfg6, db=db)
    agent6 = ISMCTSAgent(codec6, GakumasFeatureEncoder(codec6), net=None, cfg=ISMCTSConfig(num_simulations=96))
    best_a, _ = agent6.select_action(sim6, random.Random(42))
    assert "#399" in codec6.action_name(best_a)

    # 4. Speculative-draw leftovers after sim_advanced_turn return to sim.draw_pile (not discard_pile)
    planner = LiveBattlePlanner(db=db, cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4))
    sim_sp = HeadlessBattleSimulator(cfg6, db=db, seed=5)
    all_sp = sim_sp.hand + sim_sp.draw_pile + sim_sp.discard_pile
    bsp = {c.cfg.card_id: c for c in all_sp}
    sim_sp.turn = 2
    sim_sp.turns_elapsed = 1
    sim_sp.turns_remaining = 1
    sim_sp.hand = [bsp[139], bsp[23], bsp[679]]
    sim_sp.draw_pile = []
    sim_sp.discard_pile = [bsp[399], bsp[153], bsp[307]]
    planner._sim = sim_sp
    planner._battle_cfg = cfg6
    planner._battle_initial_turns = 2
    planner._pending_step_feedback = {
        "action_type": "play_card",
        "card_id": 307,
        "base_id": 307,
        "is_extra_turn": False,
        "zeroes_genki": False,
        "has_draw": False,
        "sim_advanced_turn": True,
        "pre_turn": 1,
        "pre_rem": 2,
        "pre_hand_bases": [307, 153, 399],
    }
    obs_sp = _make_battle_obs(
        turns_remaining=1,
        cards=[
            RecognizedCard(card_id=139, name="ゆめみごこち+", upgraded=True, bbox=BB),
            RecognizedCard(card_id=153, name="届いて！+", upgraded=True, bbox=BB),
            RecognizedCard(card_id=399, name="きらきら紙吹雪+", upgraded=True, bbox=BB),
        ],
    )
    planner._sync_sim_to_observation(obs_sp, [])
    draw_ids = {c.cfg.card_id for c in sim_sp.draw_pile}
    assert {23, 679}.issubset(draw_ids), f"Expected speculative leftovers {{23, 679}} back in draw_pile, got {draw_ids}"


def test_run2_retry_reuses_week_ppo_cache_with_mutated_deck(db: GakumasDB, monkeypatch: pytest.MonkeyPatch) -> None:
    from demo.sim.maskable_ppo import MaskablePPOTrainer

    planner = LiveBattlePlanner(
        db=db,
        cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4, policy_cache_dir=""),
    )
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr.p_idol_id = 31
    tr.produce_deck = [273, 517, 171, 251, 399, 521, 153, 139, 129, 713]

    train_calls = 0
    orig_train = MaskablePPOTrainer.train

    def _counting_train(self_tr, *a, **kw):
        nonlocal train_calls
        train_calls += 1
        return orig_train(self_tr, *a, **kw)

    monkeypatch.setattr(MaskablePPOTrainer, "train", _counting_train)

    obs1 = _make_battle_obs(
        week=9,
        turns_remaining=12,
        cards=[
            RecognizedCard(card_id=129, name="ワクワクが止まらない+", upgraded=True, bbox=BB),
            RecognizedCard(card_id=139, name="ゆめみごこち+", upgraded=True, bbox=BB),
        ],
    )
    acts1 = [
        LegalAction(choice_id=0, action_type="play_card", description="#129", bbox=BB, payload={"card_id": 129, "base_id": 128}),
        LegalAction(choice_id=1, action_type="play_card", description="#139", bbox=BB, payload={"card_id": 139, "base_id": 138}),
        LegalAction(choice_id=2, action_type="end_turn", description="SKIP", bbox=BB, payload={}),
    ]
    planner.decide_battle_action(obs1, acts1, tr)
    assert train_calls == 1

    # Simulate 再挑戦 after 2 extra mid-battle cards mutated produce_deck (10 -> 12 cards, 83% overlap)
    planner.reset_battle()
    tr.produce_deck.extend([679, 654])
    planner.decide_battle_action(obs1, acts1, tr)
    assert train_calls == 1, "Retry (再挑戦) on same week must reuse cached PPO policy without retraining!"
    assert planner._last_train_cache_hit == "week_retry"


def test_first_shop_skips_delete_when_memory_exiles_cover_troubles_and_forbids_upgrade(db: GakumasDB) -> None:
    """First shop (W6 相談):
    1) Skip 削除 when active memory `exiles_trouble_on_play` count >= trouble count in deck (family-matched).
    2) Still delete when trouble count > active memory exile count (or when a hooked card left the deck).
    3) Never click 強化 on the first shop visit (saves P-points for W8).
    """
    from demo.core.hif_catalog import ProducePreferences

    four_drinks = [
        RecognizedDrink(drink_id=12, name="ブーストエキス", bbox=BB),
        RecognizedDrink(drink_id=18, name="初星ホエイプロテイン", bbox=BB),
        RecognizedDrink(drink_id=18, name="初星ホエイプロテイン", bbox=BB),
        RecognizedDrink(drink_id=14, name="センブリソーダ", bbox=BB),
    ]
    w6_obs = ScreenObservation(
        scene_type="shop",
        plan="logic",
        scenario_id="hif_honsen",
        week=6,
        total_weeks=9,
        p_points=380,
        drinks=four_drinks,
        raw_text="相談 強化 150 削除 100 終了",
    )
    w6_acts = [
        LegalAction(choice_id=0, action_type="pick_option", description="強化 (150P)", bbox=BB, payload={"name": "強化", "shop_slot_key": "強化", "price": 150}),
        LegalAction(choice_id=1, action_type="pick_option", description="削除 (100P)", bbox=BB, payload={"name": "削除", "shop_slot_key": "削除", "price": 100}),
        LegalAction(choice_id=2, action_type="pick_option", description="終了", bbox=BB, payload={"name": "終了", "shop_slot_key": "終了"}),
    ]

    # Case A: Run 3 W6 exact setup — 2 trouble cards (#23 x2) covered by 2 memory hooks (#129 and #133 matching #132 in deck)
    agent = LocalHybridDecisionAgent(
        db=db,
        planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        preferences=ProducePreferences(),
    )
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr.p_idol_id = 31
    tr.produce_deck = [273, 517, 171, 251, 399, 23, 521, 152, 132, 139, 129, 713, 296, 135, 23, 307, 772, 179]
    tr.card_memory_hooks = {
        "129": {"force_initial_hand": True, "exiles_trouble_on_play": True},
        "133": {"exiles_trouble_on_play": True},
        "399": {"free_extra_use_first_play": True, "extra_use_limit": 2},
    }
    agent.bind_tracker(tr)
    dec_a = agent.decide("", w6_acts, obs=w6_obs, p_idol_id=31)
    assert dec_a.choice_id == 2, f"Expected 終了 (skip 削除 & forbid 強化) when 2 exiles >= 2 troubles, got {dec_a}"

    # Case B: 3 trouble cards > 2 memory exiles -> must still pick 削除
    agent.reset_session()
    tr.produce_deck.append(23)
    agent.bind_tracker(tr)
    dec_b = agent.decide("", w6_acts, obs=w6_obs, p_idol_id=31)
    assert dec_b.choice_id == 1, f"Expected 削除 when 3 troubles > 2 memory exiles, got {dec_b}"

    # Case C: Hooked card #132 removed from deck -> only 1 active exile left vs 2 troubles -> must pick 削除
    agent.reset_session()
    tr.produce_deck = [273, 517, 171, 251, 399, 23, 521, 152, 139, 129, 713, 296, 135, 23, 307, 772, 179]
    agent.bind_tracker(tr)
    dec_c = agent.decide("", w6_acts, obs=w6_obs, p_idol_id=31)
    assert dec_c.choice_id == 1, f"Expected 削除 when only 1 active exile card remains in deck vs 2 troubles, got {dec_c}"

    # Case D: Only 強化 and 終了 available on first shop -> must forbid 強化 and exit
    agent.reset_session()
    agent.bind_tracker(tr)
    dec_d = agent.decide("", [w6_acts[0], w6_acts[2]], obs=w6_obs, p_idol_id=31)
    assert dec_d.choice_id == 2, f"First shop must forbid 強化 to avoid wasting P-points, got {dec_d}"


def test_second_shop_fills_drinks_before_customize_and_obtain_popup_guard(db: GakumasDB) -> None:
    """Second shop (W8 インターバル):
    1) Priority card > fill all 4 drink slots (preferring preferred_drink_ids, refreshing up to 4x at 10P
       when shelves roll only banned drinks) > カスタマイズ.
    2) Post-purchase dimmed obtain popup over W8 shop (Run 3 Step 220 reproduction) must classify as
       `popup` with safe center `次へ` (never `produce_event` double-tapping y=1090 onto カスタマイズ).
    """
    from demo.core.hif_catalog import ProducePreferences

    prefs = ProducePreferences(
        priority_card_ids=[99],
        preferred_drink_ids=[18, 25, 14, 12],
        banned_drink_ids=[19, 1, 2, 5, 6, 10, 16, 11],
        spend_all_final_shop=True,
    )
    agent = LocalHybridDecisionAgent(
        db=db,
        planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
        preferences=prefs,
    )
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr.p_idol_id = 31
    tr.produce_deck = [273, 517, 171, 251, 399, 153]
    agent.bind_tracker(tr)

    obs_1drink = ScreenObservation(
        scene_type="shop",
        plan="logic",
        scenario_id="hif_honsen",
        week=8,
        total_weeks=9,
        p_points=255,
        drinks=[RecognizedDrink(drink_id=14, name="センブリソーダ", bbox=BB)],
        raw_text="インターバル 強化 カスタマイズ リフレッシュ 終了",
    )
    # 1a: Unowned priority card #99 beats drinks and カスタマイズ
    acts_with_prio = [
        LegalAction(choice_id=0, action_type="pick_option", description="スキルカード1 #99", bbox=BB, payload={"name": "スキルカード1", "shop_slot_key": "スキルカード:0", "card_id": 99, "price": 80}),
        LegalAction(choice_id=1, action_type="pick_option", description="Pドリンク3 #25", bbox=BB, payload={"name": "Pドリンク3", "shop_slot_key": "Pドリンク:2", "drink_id": 25, "price": 100}),
        LegalAction(choice_id=2, action_type="pick_option", description="カスタマイズ", bbox=BB, payload={"name": "カスタマイズ", "shop_slot_key": "カスタマイズ"}),
        LegalAction(choice_id=3, action_type="pick_option", description="終了", bbox=BB, payload={"name": "終了"}),
    ]
    assert agent.decide("", acts_with_prio, obs=obs_1drink, p_idol_id=31).choice_id == 0

    # 1b: Without priority card, prefers preferred_drink_ids (#25) over non-preferred (#13), blocking カスタマイズ
    agent.reset_session()
    agent.bind_tracker(tr)
    acts_drinks_vs_cust = [
        LegalAction(choice_id=0, action_type="pick_option", description="Pドリンク3 #13", bbox=BB, payload={"name": "Pドリンク3", "shop_slot_key": "Pドリンク:2", "drink_id": 13, "price": 75}),
        LegalAction(choice_id=1, action_type="pick_option", description="Pドリンク4 #25", bbox=BB, payload={"name": "Pドリンク4", "shop_slot_key": "Pドリンク:3", "drink_id": 25, "price": 100}),
        LegalAction(choice_id=2, action_type="pick_option", description="カスタマイズ", bbox=BB, payload={"name": "カスタマイズ", "shop_slot_key": "カスタマイズ"}),
        LegalAction(choice_id=3, action_type="pick_option", description="リフレッシュ (10P)", bbox=BB, payload={"name": "リフレッシュ", "shop_slot_key": "リフレッシュ", "price": 10}),
        LegalAction(choice_id=4, action_type="pick_option", description="終了", bbox=BB, payload={"name": "終了"}),
    ]
    assert agent.decide("", acts_drinks_vs_cust, obs=obs_1drink, p_idol_id=31).choice_id == 1

    # 1c: Shelf with ONLY banned drinks (#1, #5) keeps refreshing at 10P even on 3rd roll instead of jumping to カスタマイズ
    agent.reset_session()
    agent.bind_tracker(tr)
    agent._shop_refresh_since_purchase = 2
    acts_only_banned_drinks = [
        LegalAction(choice_id=0, action_type="pick_option", description="Pドリンク3 #1 初星水", bbox=BB, payload={"name": "Pドリンク3", "shop_slot_key": "Pドリンク:2", "drink_id": 1, "price": 50}),
        LegalAction(choice_id=1, action_type="pick_option", description="Pドリンク4 #5 ルイボスティー", bbox=BB, payload={"name": "Pドリンク4", "shop_slot_key": "Pドリンク:3", "drink_id": 5, "price": 50}),
        LegalAction(choice_id=2, action_type="pick_option", description="カスタマイズ", bbox=BB, payload={"name": "カスタマイズ", "shop_slot_key": "カスタマイズ"}),
        LegalAction(choice_id=3, action_type="pick_option", description="リフレッシュ (10P)", bbox=BB, payload={"name": "リフレッシュ", "shop_slot_key": "リフレッシュ", "price": 10}),
        LegalAction(choice_id=4, action_type="pick_option", description="終了", bbox=BB, payload={"name": "終了"}),
    ]
    assert agent.decide("", acts_only_banned_drinks, obs=obs_1drink, p_idol_id=31).choice_id == 3

    # 1d: Once all 4 drinks are full, enters カスタマイズ cleanly
    four_drinks = [
        RecognizedDrink(drink_id=14, name="センブリソーダ", bbox=BB),
        RecognizedDrink(drink_id=25, name="特製ハツボシエキス", bbox=BB),
        RecognizedDrink(drink_id=24, name="厳選初星ブレンド", bbox=BB),
        RecognizedDrink(drink_id=18, name="初星ホエイプロテイン", bbox=BB),
    ]
    obs_4drinks = obs_1drink.model_copy(update={"drinks": four_drinks})
    assert agent.decide("", acts_only_banned_drinks, obs=obs_4drinks, p_idol_id=31).choice_id == 2

    # 2: Run 3 Step 220 reproduction — dimmed W8 drink obtain popup must classify as `popup` (never `produce_event`)
    rec = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen")
    frame = np.full((1600, 720, 3), 45, dtype=np.uint8)  # dimmed shop backdrop
    frame[1045:1135, 80:640] = (242, 242, 242)  # white obtain description strip around y=1090
    fake_ocr = {
        "text": "インターバル\n審査基準\nセンブリソーダ\n◇・パラメータ上昇量増加10%(5ターン)\nスキルカードを2枚引く",
        "lines": [
            {"text": "インターバル", "bbox": [45, 30, 180, 62]},
            {"text": "審査基準", "bbox": [520, 30, 650, 62]},
            {"text": "センブリソーダ", "bbox": [240, 1020, 480, 1052]},
            {"text": "◇・パラメータ上昇量増加10%(5ターン)", "bbox": [110, 1072, 610, 1108]},
            {"text": "スキルカードを2枚引く", "bbox": [110, 1110, 420, 1140]},
        ],
    }
    rec.ocr = SimpleNamespace(
        recognize_array=lambda _fr: fake_ocr if _fr.shape[:2] == (1600, 720) else {"text": "", "lines": []}
    )
    obs_pop = rec.recognize(frame)
    assert obs_pop.scene_type == "popup", f"Dimmed W8 obtain popup misclassified as {obs_pop.scene_type}!"
    assert obs_pop.options and obs_pop.options[0]["name"] == "次へ"
    tap_cy = (obs_pop.options[0]["bbox"]["ymin"] + obs_pop.options[0]["bbox"]["ymax"]) // 2
    assert tap_cy < 1000, f"Obtain popup tap y={tap_cy} must stay safely above カスタマイズ row (y>=1052)!"


def test_early_optimal_passive_drinks_autoplay_without_ismcts(db: GakumasDB, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drinks #20, #23, #24 (0-cost permanent EOT passives) must fire immediately via fast-path
    with ZERO ISMCTS search calls, and also collapse immediately in RL/ISMCTS action pruning."""
    from demo.sim.ismcts import ISMCTSAgent

    def _forbid_ismcts(*_args, **_kwargs):
        raise AssertionError("ISMCTS.select_action must NOT be invoked when early passive drink #20/#23/#24 is ready!")

    planner = LiveBattlePlanner(
        db=db,
        cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=8, policy_cache_dir=""),
    )
    tr = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr.p_idol_id = 31
    tr.produce_deck = [273, 517, 171, 251, 399, 521, 153, 139, 129, 713]

    # Case 1: Drink #24 厳選初星ブレンド on Turn 1 (rem=12) fires immediately without ISMCTS
    obs_d24 = _make_battle_obs(
        week=9,
        turns_remaining=12,
        cards=[
            RecognizedCard(card_id=129, name="ワクワクが止まらない+", upgraded=True, bbox=BB),
            RecognizedCard(card_id=139, name="ゆめみごこち+", upgraded=True, bbox=BB),
        ],
        drinks=[RecognizedDrink(drink_id=24, name="厳選初星ブレンド", playable=True, bbox=BB)],
    )
    acts_d24 = [
        LegalAction(choice_id=0, action_type="play_card", description="#129", bbox=BB, payload={"card_id": 129, "base_id": 128}),
        LegalAction(choice_id=1, action_type="play_card", description="#139", bbox=BB, payload={"card_id": 139, "base_id": 138}),
        LegalAction(choice_id=2, action_type="use_drink", description="厳選初星ブレンド", bbox=BB, payload={"drink_id": 24, "name": "厳選初星ブレンド"}),
        LegalAction(choice_id=3, action_type="end_turn", description="SKIP", bbox=BB, payload={}),
    ]
    monkeypatch.setattr(ISMCTSAgent, "select_action", _forbid_ismcts)
    cid24, reason24, dbg24 = planner.decide_battle_action(obs_d24, acts_d24, tr)
    assert cid24 == 2, f"Expected immediate fast-path for #24, got choice={cid24} ({reason24})"
    assert dbg24.get("skipped_search") is True and dbg24.get("fast_path") == "early_passive_drink"

    # Case 2: Drink #23 厳選初星ティー fires immediately on BOTH early turn (rem=12) and final turn (rem=1)
    planner.reset_battle()
    obs_d23 = _make_battle_obs(
        week=9,
        turns_remaining=1,
        cards=[RecognizedCard(card_id=129, name="ワクワクが止まらない+", upgraded=True, bbox=BB)],
        drinks=[RecognizedDrink(drink_id=23, name="厳選初星ティー", playable=True, bbox=BB)],
    )
    acts_d23 = [
        LegalAction(choice_id=0, action_type="play_card", description="#129", bbox=BB, payload={"card_id": 129, "base_id": 128}),
        LegalAction(choice_id=1, action_type="use_drink", description="厳選初星ティー", bbox=BB, payload={"drink_id": 23, "name": "厳選初星ティー"}),
        LegalAction(choice_id=2, action_type="end_turn", description="SKIP", bbox=BB, payload={}),
    ]
    cid23, reason23, dbg23 = planner.decide_battle_action(obs_d23, acts_d23, tr)
    assert cid23 == 1, f"Expected immediate fast-path for #23 on rem=1 (EOT fires before GI tick), got {cid23} ({reason23})"
    assert dbg23.get("skipped_search") is True

    # Case 3: Drink #20 厳選初星マキアート (Sense) on rem=10 fires immediately without ISMCTS
    planner_s = LiveBattlePlanner(
        db=db,
        cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=8, policy_cache_dir=""),
    )
    tr_s = GameStateTracker(plan="sense", scenario_id="hif_honsen")
    tr_s.produce_deck = [86, 162, 294, 814]
    obs_d20 = _make_battle_obs(
        plan="sense",
        week=9,
        turns_remaining=10,
        cards=[RecognizedCard(card_id=86, name="シュプレヒコール", bbox=BB)],
        drinks=[RecognizedDrink(drink_id=20, name="厳選初星マキアート", playable=True, bbox=BB)],
    )
    acts_d20 = [
        LegalAction(choice_id=0, action_type="play_card", description="#86", bbox=BB, payload={"card_id": 86, "base_id": 86}),
        LegalAction(choice_id=1, action_type="use_drink", description="厳選初星マキアート", bbox=BB, payload={"drink_id": 20, "name": "厳選初星マキアート"}),
        LegalAction(choice_id=2, action_type="end_turn", description="SKIP", bbox=BB, payload={}),
    ]
    cid20, reason20, dbg20 = planner_s.decide_battle_action(obs_d20, acts_d20, tr_s)
    assert cid20 == 1, f"Expected immediate fast-path for #20, got {cid20} ({reason20})"
    assert dbg20.get("skipped_search") is True

    # Case 4: Verify RL legal_mask_and_map(prune_dominated=True) also collapses to #24 on rem>=2,
    # while on rem==1 #24 does NOT auto-force (EOT motivation after final turn has 0 value).
    sim_chk = planner._sim
    assert sim_chk is not None and planner._codec is not None
    sim_chk.available_drinks = [_make_drink_config(db, 24)]
    sim_chk.turns_remaining = 8
    # Rebuild codec with drink #24
    from demo.sim.rl_env import GakumasActionCodec

    cfg_chk = planner._battle_cfg
    assert cfg_chk is not None
    cfg_chk.drinks = [_make_drink_config(db, 24)]
    codec_chk = GakumasActionCodec(cfg_chk)
    _m_early, amap_early = codec_chk.legal_mask_and_map(sim_chk, prune_dominated=True)
    assert len(amap_early) == 1 and next(iter(amap_early.values()))[0] == "drink"

    sim_chk.turns_remaining = 1
    _m_last, amap_last = codec_chk.legal_mask_and_map(sim_chk, prune_dominated=True)
    assert any(k == "card" for k, _ in amap_last.values()), "On rem=1, #24 must not block playing cards!"


def test_senobi_772_3_turns_genki_4th_turn_burst_features_and_rules(db: GakumasDB) -> None:
    """Align #772 せのびの魔法+:
    - 3 subsequent turns of startOfTurn Genki+2 (t+1, t+2, t+3), then 280% Genki score jump on t+4.
    - Playing at rem=5 lands 280% burst on rem=1 (560% with #25); playing at rem=4 yields 0 burst score.
    - RL encoder section 3t distinguishes live vs dead #772 burst and encodes #517 ticks.
    - LogicBattleRules unlocks rem=7 when draw_pile>=6 (un-redrawable before rem=5), suppresses stale #772
      prior at rem<=4 while probing #517, and blocks dead #772 at rem=1 without holding #25 at rem=1.
    - Missed-turn sync consumes realized delay:3 bursts and startOfTurn ticks so they never double-fire.
    """
    from demo.sim.battle_simulator import TurnMultiplierSpec
    from demo.sim.plan_rules import LogicBattleRules
    from demo.sim.rl_env import GakumasFeatureEncoder

    # 1. Exact turn-by-turn timing: rem=5 fires on rem=1; rem=4 fires 3 Genki ticks and 0 burst
    def _run_senobi(start_rem: int, *, use_drink25: bool = False) -> tuple[list[int], float]:
        cfg = BattleConfig(
            scenario_id="hif_honsen",
            stage_name=f"senobi_rem{start_rem}",
            p_idol_id=31,
            idol_name="花海 佑芽",
            plan="logic",
            idol_stats={"vocal": 1934, "dance": 2912, "visual": 1341},
            initial_stamina=35,
            max_stamina=44,
            total_turns=start_rem,
            turn_schedule=[TurnMultiplierSpec("Da", 10.0)] * start_rem,
            deck=[_make_card_config(db, cid) for cid in (772, 517, 129, 139, 678, 678, 678, 678, 678)],
            drinks=[_make_drink_config(db, 25)] if use_drink25 else [],
            p_items=[],
        )
        sim = HeadlessBattleSimulator(cfg, db=db, seed=1)
        c772 = next(c for c in sim._all_instances.values() if c.cfg.card_id == 772)
        sim.hand = [c772]
        sim.genki = 200
        sim.buffs["motivation"] = 100
        sim.score = 0.0
        if use_drink25:
            sim.use_drink(0)
        sim.play_card(0)
        genki_trace = [sim.genki]
        while sim.turns_remaining > 1:
            sim.end_turn()
            genki_trace.append(sim.genki)
        return genki_trace, float(sim.score)

    g5, s5 = _run_senobi(5, use_drink25=False)
    # T1 play (200) -> T2 (+102=302) -> T3 (+102=404) -> T4 (+102=506) -> T5 (no more genki tick=506, burst fires!)
    assert g5 == [302, 404, 506, 506], f"Expected 3 genki ticks then flat on 4th turn, got {g5}"
    assert s5 == pytest.approx(506 * 2.8 * 10.0, rel=1e-2), f"Expected 280% genki burst on rem=1, got {s5}"

    g4, s4 = _run_senobi(4, use_drink25=False)
    assert g4 == [302, 404, 506], f"Expected 3 genki ticks across rem=3,2,1, got {g4}"
    assert s4 == 0.0, f"Playing #772 at rem=4 must NOT fire 4-turn burst, got score={s4}"

    g5_2x, s5_2x = _run_senobi(5, use_drink25=True)
    assert g5_2x == [404, 608, 812, 812], f"Expected 2x genki ticks (+204/turn x3), got {g5_2x}"
    assert s5_2x == pytest.approx(812 * 5.6 * 10.0, rel=1e-2), f"Expected 560% genki burst with #25, got {s5_2x}"

    # 2. RL encoder section 3t distinguishes live (rem=5) vs dead (rem=4) #772 burst and encodes #517 ticks
    cfg_enc = BattleConfig(
        scenario_id="hif_honsen",
        stage_name="senobi_enc",
        p_idol_id=31,
        idol_name="花海 佑芽",
        plan="logic",
        idol_stats={"vocal": 1934, "dance": 2912, "visual": 1341},
        initial_stamina=35,
        max_stamina=44,
        total_turns=12,
        turn_schedule=[TurnMultiplierSpec("Da", 10.0)] * 12,
        deck=[_make_card_config(db, cid) for cid in (772, 517, 129, 139, 678, 678, 678, 678, 678, 678)],
        drinks=[_make_drink_config(db, 25)],
        p_items=[],
    )
    codec = GakumasActionCodec(cfg_enc)
    enc = GakumasFeatureEncoder(codec)
    assert GakumasFeatureEncoder.SCALAR_DIMS == 162

    sim_live = HeadlessBattleSimulator(cfg_enc, db=db, seed=2)
    sim_live.turns_remaining = 5
    c772_l = next(c for c in sim_live._all_instances.values() if c.cfg.card_id == 772)
    sim_live.hand = [c772_l]
    sim_live.card_uses_remaining = 2  # keep on same turn after play to inspect live delay:3 trigger
    sim_live.play_card(0)
    f_live = enc.encode(sim_live)
    assert f_live[158] == pytest.approx(3.0 / 6.0)
    assert f_live[159] == pytest.approx(2.8 / 5.6)
    assert f_live[160] > 0.0

    # Same trigger at rem=4 -> burst is DEAD (delay=3 needs 5 turns remaining!)
    sim_live.turns_remaining = 4
    f_dead = enc.encode(sim_live)
    assert f_dead[159] == 0.0, f"Dead #772 burst at rem=4 must encode 0.0, got {f_dead[159]}"
    assert f_dead[160] == 0.0

    # #517 デイドリーミング+ at rem=4 -> 3 effective future score ticks (3/4 = 0.75)
    sim_dd = HeadlessBattleSimulator(cfg_enc, db=db, seed=3)
    sim_dd.turns_remaining = 4
    sim_dd.genki = 600
    c517_d = next(c for c in sim_dd._all_instances.values() if c.cfg.card_id == 517)
    sim_dd.hand = [c517_d]
    sim_dd.card_uses_remaining = 2
    sim_dd.play_card(0)
    f_dd = enc.encode(sim_dd)
    assert f_dd[161] == pytest.approx(3.0 / 4.0)

    # 3. LogicBattleRules cycle-aware rem=7 unlock, dead-window prior suppression, and rem=1 guard
    rules = LogicBattleRules()
    sim_r = HeadlessBattleSimulator(cfg_enc, db=db, seed=4)
    c772_r = next(c for c in sim_r._all_instances.values() if c.cfg.card_id == 772)
    c517_r = next(c for c in sim_r._all_instances.values() if c.cfg.card_id == 517)
    fillers = [c for c in sim_r._all_instances.values() if c.cfg.card_id not in (772, 517)]
    sim_r.turns_remaining = 7
    sim_r.hand = [c772_r, c517_r]
    sim_r.draw_pile = fillers[:4]
    assert rules.should_hold_senobi_now(sim_r) is True, "Shallow draw_pile (<6) at rem=7 should still hold #772"
    sim_r.draw_pile = fillers[:6]
    assert rules.should_hold_senobi_now(sim_r) is False, "Deep draw_pile (>=6) at rem=7 must unlock #772"

    # At rem=4, stale PPO prior (0.85) on dead #772 is capped to <=0.05 while #517 gets >=0.32
    sim_r.turns_remaining = 4
    sim_r.genki = 800
    priors = np.array([0.85, 0.15], dtype=np.float32)
    amap = {0: ("card", 0), 1: ("card", 1)}
    changed = rules.apply_ismcts_priors(sim_r, [0, 1], amap, priors, SimpleNamespace(kimegao_combo_prior_floor=0.45))
    assert changed is True
    assert float(priors[0]) <= 0.051 and float(priors[1]) >= 0.319

    # At rem=1, #772 is held (0 ticks, 0 burst) while #25 drink is NOT held
    sim_r.turns_remaining = 1
    assert rules.should_hold_action(sim_r, card_cfg=c772_r.cfg) is True
    assert rules.should_hold_action(sim_r, drink_cfg=sim_r.available_drinks[0]) is False

    # 4. Missed-turn sync consumes realized delay:3 burst and startOfTurn ticks
    planner = LiveBattlePlanner(
        db=db,
        cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4, policy_cache_dir=""),
    )
    tr_s = GameStateTracker(plan="logic", scenario_id="hif_honsen")
    tr_s.p_idol_id = 31
    tr_s.produce_deck = [772, 517, 129, 139, 678, 678, 678]
    obs_init = _make_battle_obs(week=9, turn=1, turns_remaining=12, cards=[RecognizedCard(card_id=772, name="せのびの魔法+", upgraded=True, bbox=BB)])
    planner._train_for_battle(obs_init, tr_s)
    sim_sync = planner._sim
    assert sim_sync is not None
    c772_s = next(c for c in sim_sync._all_instances.values() if c.cfg.card_id == 772)
    sim_sync.hand = [c772_s]
    sim_sync.turn = 8
    sim_sync.turns_remaining = 5
    sim_sync.card_uses_remaining = 2
    sim_sync.play_card(0)
    # Fast-forward 4 missed turns (T8/rem=5 -> T12/rem=1): all 3 genki ticks & delay:3 burst must be consumed
    obs_after4 = _make_battle_obs(week=9, turn=12, turns_remaining=1, cards=[RecognizedCard(card_id=129, name="ワクワクが止まらない+", upgraded=True, bbox=BB)])
    planner._sync_sim_to_observation(obs_after4, [])
    remaining_772_trigs = [
        t for t in sim_sync.triggers
        if sim_sync._all_instances.get(t.owner_uid) is c772_s
    ]
    assert not remaining_772_trigs, f"Expected all #772 triggers consumed after 4 missed turns, got {remaining_772_trigs}"


def test_exam_score_zero_with_tall_player_digit_does_not_bleed_rival_score(db: GakumasDB) -> None:
    """Run 4 Step 252 regression: on Turn 1 in 3rd place, a player-height '0' digit confirmed
    by the primary scoreboard extractor must keep score=0 instead of falling through to the
    wider rival scoreboard fallback crop (which previously bled rival 2nd-place digits '55739')."""
    rec = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen", p_idol_id=31)
    frame = np.full((1600, 720, 3), 24, dtype=np.uint8)

    # Render a dark-outlined player-height '0' inside the scoreboard band y=[0.080..0.106] (128..169), x>=208
    # Draw crisp white '0' ring (~20x28px) at x=370..390, y=134..162 surrounded by dark border
    cv2.rectangle(frame, (366, 130), (394, 166), (20, 20, 20), -1)
    cv2.ellipse(frame, (380, 148), (8, 12), 0, 0, 360, (248, 248, 248), 3)
    # Render a smaller rival digit cluster to the left (x=300..355, height ~11px)
    cv2.rectangle(frame, (295, 142), (355, 155), (235, 235, 235), 1)

    orig_ocr_crop = rec._ocr_crop_upscaled

    def _mock_ocr_crop(img, box, *args, **kwargs):
        # Simulate fallback sc_exam crop (x=0.29..0.52, y=0.072..0.106) leaking rival '55739'
        if box == (int(720 * 0.29), int(1600 * 0.072), int(720 * 0.52), int(1600 * 0.106)):
            return "{55739("
        return orig_ocr_crop(img, box, *args, **kwargs)

    rec._ocr_crop_upscaled = _mock_ocr_crop  # type: ignore[method-assign]
    rec._ocr_bw_banner_number = lambda *a, **kw: 0  # type: ignore[method-assign]
    fake_full_ocr = {
        "text": "残りターン\n12 ダンス 4212%\n1st 2nd 3rd\nSKIP",
        "lines": [
            {"text": "残りターン", "bbox": [18, 8, 110, 28]},
            {"text": "12", "bbox": [30, 50, 88, 92]},
            {"text": "ダンス 4212%", "bbox": [110, 50, 220, 92]},
            {"text": "1st", "bbox": [225, 10, 275, 42]},
            {"text": "2nd", "bbox": [295, 10, 345, 42]},
            {"text": "3rd", "bbox": [365, 10, 415, 42]},
            {"text": "SKIP", "bbox": [620, 1060, 695, 1110]},
        ],
    }
    rec.ocr = SimpleNamespace(
        recognize_array=lambda fr: fake_full_ocr if fr.shape[:2] == (1600, 720) else {"text": "", "lines": []}
    )
    rec.en_ocr = SimpleNamespace(recognize_array=lambda _fr: {"text": "12", "lines": []})
    obs = rec.recognize(frame)
    assert obs.scene_type == "battle_turn"
    assert obs.score == 0, f"Confirmed 0 score must not be overwritten by rival fallback, got {obs.score}"


def test_temp_in_battle_upgrade_never_mutates_produce_deck(db: GakumasDB) -> None:
    """Run 4 Step 281-290 regression:
    1) _build_recognized_card marks cyan '+' / '++' cards as temp_upgraded=True (and normal dark '+' as False).
    2) GameStateTracker.sync_observed_hand must NOT promote temp_upgraded cards or cards already observed
       unupgraded in the same battle into permanent produce_deck upgrades, so reconcile_live_battle_state
       does not overwrite #152 back into #153 once the temporary in-battle buff expires.
    """
    rec = LiveScreenRecognizer(db=db, plan="logic", scenario_id="hif_honsen", p_idol_id=31)
    row_152 = db.get_card_by_id(152)
    row_399 = db.get_card_by_id(399)
    assert row_152 is not None and row_399 is not None

    # 1a. Cyan '+' patch (RGB: R<115, G>135, B>195) on #152 -> #153 with temp_upgraded=True
    cyan_patch = np.zeros((22, 40, 3), dtype=np.uint8)
    cyan_patch[5:12, 10:15] = (40, 175, 240)  # 35 cyan pixels
    c_temp = rec._build_recognized_card(row_152, "届いて!+", cyan_patch, BB, selected=False, playable=True)
    assert c_temp.card_id == 153 and c_temp.upgraded is True and c_temp.temp_upgraded is True

    # 1b. Normal dark '+' patch (0 cyan pixels) on permanent #399 -> temp_upgraded=False
    dark_patch = np.full((22, 40, 3), 245, dtype=np.uint8)
    dark_patch[5:12, 10:15] = (50, 50, 50)
    c_perm = rec._build_recognized_card(row_399, "きらきら紙吹雪+", dark_patch, BB, selected=False, playable=True)
    assert c_perm.card_id == 399 and c_perm.upgraded is True and c_perm.temp_upgraded is False

    # 2a. First-draw temp_upgraded=True (#153) must leave #152 intact in produce_deck
    tr_a = GameStateTracker(plan="logic", p_idol_id=31, scenario_id="hif_honsen")
    tr_a.set_initial_loadout(
        p_idol_id=31,
        plan="logic",
        recommended_effect="motivation",
        deck_ids=[273, 152, 399, 139, 129],
        p_items=[],
        db=db,
    )
    tr_a.start_new_battle(db=db)
    tr_a.sync_observed_hand(
        [
            RecognizedCard(card_id=153, name="届いて！+", upgraded=True, temp_upgraded=True, bbox=BB),
            RecognizedCard(card_id=399, name="きらきら紙吹雪+", upgraded=True, bbox=BB),
        ],
        db=db,
        turn=1,
        turns_remaining=12,
    )
    assert 152 in tr_a.produce_deck and 153 not in tr_a.produce_deck

    # After temp buff expires on Turn 2, reconcile_live_battle_state must keep #152 as #152
    obs_t2 = _make_battle_obs(
        week=9,
        turn=2,
        turns_remaining=11,
        cards=[
            RecognizedCard(card_id=152, name="届いて！", upgraded=False, bbox=BB),
            RecognizedCard(card_id=399, name="きらきら紙吹雪+", upgraded=True, bbox=BB),
        ],
    )
    tr_a.reconcile_live_battle_state(obs_t2, db=db)
    tr_a.sync_observed_hand(obs_t2.cards, db=db, turn=2, turns_remaining=11)
    assert obs_t2.cards[0].card_id == 152
    assert 152 in tr_a.produce_deck and 153 not in tr_a.produce_deck

    # 2b. Even if temp_upgraded=False, once #152 was observed unupgraded in the same battle (T7),
    # seeing #153 on T9 must NOT mutate produce_deck
    tr_b = GameStateTracker(plan="logic", p_idol_id=31, scenario_id="hif_honsen")
    tr_b.set_initial_loadout(
        p_idol_id=31,
        plan="logic",
        recommended_effect="motivation",
        deck_ids=[273, 152, 399, 139, 129],
        p_items=[],
        db=db,
    )
    tr_b.start_new_battle(db=db)
    tr_b.sync_observed_hand(
        [RecognizedCard(card_id=152, name="届いて！", upgraded=False, bbox=BB)],
        db=db,
        turn=7,
        turns_remaining=7,
    )
    tr_b.sync_observed_hand(
        [RecognizedCard(card_id=153, name="届いて！+", upgraded=True, temp_upgraded=False, bbox=BB)],
        db=db,
        turn=9,
        turns_remaining=5,
    )
    assert 152 in tr_b.produce_deck and 153 not in tr_b.produce_deck

    # 2c. Control: genuine pre-battle permanent upgrade (never seen unupgraded, temp_upgraded=False) still aligns
    tr_c = GameStateTracker(plan="logic", p_idol_id=31, scenario_id="hif_honsen")
    tr_c.set_initial_loadout(
        p_idol_id=31,
        plan="logic",
        recommended_effect="motivation",
        deck_ids=[273, 152, 399, 139, 129],
        p_items=[],
        db=db,
    )
    tr_c.start_new_battle(db=db)
    tr_c.sync_observed_hand(
        [RecognizedCard(card_id=153, name="届いて！+", upgraded=True, temp_upgraded=False, bbox=BB)],
        db=db,
        turn=1,
        turns_remaining=12,
    )
    assert 153 in tr_c.produce_deck and 152 not in tr_c.produce_deck


def test_w8_shop_fills_4th_drink_at_110p_and_bails_out_of_unauthorized_customize():
    """Regression for Run #3 W8 shop:
    1) With P=110, drinks=3/4, refresh=50P (110 >= 50+50), shop MUST refresh to fill Drink #4
       instead of abandoning 4/4 drinks to enter カスタマイズ.
    2) If an accidental tap enters the カスタマイズ card-selection grid during a W8 shop visit
       when `_decide_shop` never authorized `カスタマイズ`, `_decide_card_reward` must immediately
       back out via `もどる` without spending P-points."""
    db = GakumasDB("gakumas_library.db")
    agent = LocalHybridDecisionAgent(
        db=db,
        planner_cfg=LiveBattlePlannerConfig(ppo_episodes=4, ismcts_simulations=4),
    )
    tr = GameStateTracker(plan="logic", p_idol_id=174, scenario_id="hif_honsen")
    tr.produce_deck = [953, 955, 171, 772, 153, 399, 137]
    agent.bind_tracker(tr)

    # 1) P=110, drinks=3/4, no unbanned drink on shelf, refresh=50P -> MUST refresh (not customize!)
    obs_shop_110 = ScreenObservation(
        scene_type="shop",
        plan="logic",
        scenario_id="hif_honsen",
        week=8,
        total_weeks=9,
        week_activity="インターバル",
        p_points=110,
        drinks=[
            RecognizedDrink(drink_id=14, name="センブリソーダ", bbox=BB),
            RecognizedDrink(drink_id=24, name="厳選初星ブレンド", bbox=BB),
            RecognizedDrink(drink_id=9, name="ミックススムージー", bbox=BB),
        ],
        raw_text="インターバル Pポイント 110",
    )
    shop_acts = [
        LegalAction(
            choice_id=0,
            action_type="pick_option",
            description="リフレッシュ (50P)",
            bbox=BB,
            payload={"name": "リフレッシュ", "shop_slot_key": "リフレッシュ", "price": 50},
        ),
        LegalAction(
            choice_id=1,
            action_type="pick_option",
            description="スキルカードカスタマイズ",
            bbox=BB,
            payload={"name": "カスタマイズ", "shop_slot_key": "カスタマイズ", "price": 40},
        ),
        LegalAction(
            choice_id=2,
            action_type="pick_option",
            description="終了",
            bbox=BB,
            payload={"name": "終了", "shop_slot_key": "終了", "price": 0},
        ),
    ]
    dec_shop = agent._decide_shop(shop_acts, obs_shop_110, p_idol_id=174)
    assert dec_shop.choice_id == 0, f"Expected リフレッシュ(50P) to fill 4th drink at 110P, got {dec_shop}"
    assert agent._shop_customize_authorized is False

    # 2) Accidental entry into カスタマイズ grid while unauthorized -> MUST click もどる immediately!
    obs_accidental_cust = ScreenObservation(
        scene_type="card_reward",
        plan="logic",
        scenario_id="hif_honsen",
        week=8,
        total_weeks=9,
        p_points=495,
        drinks=[RecognizedDrink(drink_id=14, name="センブリソーダ", bbox=BB)],
        raw_text="カスタマイズ カスタマイズ可能スキルカード あと2枚 イメトレ+",
    )
    cust_grid_acts = [
        LegalAction(
            choice_id=0,
            action_type="pick_option",
            description="カスタマイズする",
            bbox=BB,
            payload={"name": "カスタマイズする", "card_id": 135},
        ),
        LegalAction(
            choice_id=1,
            action_type="pick_option",
            description="もどる",
            bbox=BB,
            payload={"name": "もどる"},
        ),
    ]
    dec_bail = agent._decide_card_reward(cust_grid_acts, obs_accidental_cust, p_idol_id=174)
    assert dec_bail.choice_id == 1, f"Expected immediate もどる bailout on unauthorized customize, got {dec_bail}"

    # 3) Control: once drinks are 4/4 and _decide_shop authorizes カスタマイズ, customize grid proceeds normally!
    obs_shop_4 = ScreenObservation(
        scene_type="shop",
        plan="logic",
        scenario_id="hif_honsen",
        week=8,
        total_weeks=9,
        week_activity="インターバル",
        p_points=200,
        drinks=[
            RecognizedDrink(drink_id=14, name="センブリソーダ", bbox=BB),
            RecognizedDrink(drink_id=24, name="厳選初星ブレンド", bbox=BB),
            RecognizedDrink(drink_id=9, name="ミックススムージー", bbox=BB),
            RecognizedDrink(drink_id=25, name="特製ハツボシエキス", bbox=BB),
        ],
        raw_text="インターバル Pポイント 200",
    )
    dec_auth = agent._decide_shop(shop_acts, obs_shop_4, p_idol_id=174)
    assert dec_auth.choice_id == 1
    assert agent._shop_customize_authorized is True
    dec_ok = agent._decide_card_reward(cust_grid_acts, obs_accidental_cust, p_idol_id=174)
    assert dec_ok.choice_id == 0, f"Authorized customize should proceed, got {dec_ok}"


def test_shop_obtain_pill_never_routes_to_produce_event():
    """Regression for Run #3 W8 S231: dimmed post-purchase drink obtain popup whose pill OCR reads
    `◇・パラメータ上昇量増加10%(5ターン)` over インターバル must return single-tap upper-center
    `popup: 次へ`, NEVER `produce_event` (whose double-tap lands on スキルカードカスタマイズ)."""
    import numpy as np
    from demo.vision.live_adb_recognizer import LiveScreenRecognizer

    db = GakumasDB("gakumas_library.db")
    reco = LiveScreenRecognizer(db=db, scenario_id="hif_honsen")
    frame = np.full((1600, 720, 3), 80, dtype=np.uint8)
    def _fake_ocr_rec(img):
        h_i, w_i = img.shape[:2]
        if h_i >= 1500:
            return {
                "text": "インターバル 495",
                "lines": [
                    {"text": "インターバル", "bbox": [40, 30, 200, 70]},
                    {"text": "495", "bbox": [340, 95, 420, 125]},
                ],
            }
        # Header badge crop (top-left) returns インターバル; bottom dock crops return empty
        if h_i <= 160 and w_i <= 360:
            return {"text": "インターバル", "lines": [{"text": "インターバル", "bbox": [10, 10, 160, 50]}]}
        return {"text": "", "lines": []}

    reco.ocr = type("FakeOcr", (), {"recognize_array": staticmethod(_fake_ocr_rec)})()
    reco.en_ocr = reco.ocr
    reco._find_event_choice_pills = lambda _f, _l, _w, _h: [  # type: ignore[method-assign]
        {"text": "◇・パラメータ上昇量増加10%(5ターン)", "bbox": [120, 1060, 600, 1130], "is_selected": False},
        {"text": "スキルカードを2枚引く", "bbox": [120, 1150, 600, 1210], "is_selected": False},
    ]
    reco._ocr_bottom_orange_button = lambda _f, _w, _h: None  # type: ignore[method-assign]

    obs = reco.recognize(frame, plan="logic")
    assert obs.scene_type == "popup", f"Expected safe single-tap popup, got {obs.scene_type}"
    assert obs.options and obs.options[0]["name"] == "次へ"
    opt_bb = obs.options[0]["bbox"]
    assert opt_bb["ymax"] < int(1600 * 0.62), f"Obtain popup tap must stay above カスタマイズ (y~1095), got {opt_bb}"
