"""Tests for post-shop asynchronous subprocess PPO pretraining, relaxed reuse, and process cleanup."""

from __future__ import annotations

from pathlib import Path
import time

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.prompt import PromptBuilder
from demo.core.tracker import GameStateTracker
from demo.run_hif_local import build_local_hif_runner
from demo.schemas import BoundingBox, LegalAction, RecognizedCard, RecognizedDrink, ScreenObservation
from demo.sim.live_battle_planner import LiveBattlePlannerConfig
from demo.web.hif_session import HifWorkbenchSession


def _box(x: int = 100, y: int = 900) -> BoundingBox:
    return BoundingBox(xmin=x, ymin=y, xmax=x + 120, ymax=y + 180)


def _act(cid: int, desc: str, payload: dict) -> LegalAction:
    return LegalAction(choice_id=cid, action_type="select_option", description=desc, bbox=_box(), payload=payload)


def _make_agent_and_tracker(db: GakumasDB, tmp_path: Path, *, ppo_episodes: int = 16) -> tuple[LocalHybridDecisionAgent, GameStateTracker]:
    agent = LocalHybridDecisionAgent(
        db=db,
        planner_cfg=LiveBattlePlannerConfig(
            ppo_hidden_dim=32,
            ppo_episodes=ppo_episodes,
            ppo_episodes_per_update=min(8, ppo_episodes),
            ismcts_simulations=4,
            early_stop_patience=0,
            policy_cache_dir=str(tmp_path / "policy_cache"),
            async_pretrain_after_shop=True,
            pretrain_join_timeout_s=60.0,
        ),
    )
    tracker = GameStateTracker(plan="logic", p_idol_id=163, scenario_id="hif_honsen")
    tracker.set_initial_loadout(
        p_idol_id=163,
        plan="logic",
        recommended_effect="goodImpressionTurns",
        deck_ids=[920, 922, 159, 127, 129, 137, 299],
        p_items=[{"item_id": 509, "canonical_name": "星々を統べる輝き+", "mode": "stage"}],
        db=db,
    )
    tracker.idol_stats = {"vocal": 2500, "dance": 1300, "visual": 2000}
    tracker.max_stamina = 44
    tracker.stamina = 44
    agent.tracker = tracker
    return agent, tracker


def test_async_pretrain_w6_shop_exit_reused_in_r1_with_relaxed_buff_stat_and_drink_order(tmp_path: Path):
    """Exiting W6 相談 starts a real spawn subprocess (incl. bought drinks); W7 R1 Turn 1 reuses it despite buff/stat/drink-order drift."""
    db = GakumasDB("gakumas_library.db")
    agent, tracker = _make_agent_and_tracker(db, tmp_path, ppo_episodes=16)
    pb = PromptBuilder(db)
    try:
        # 1) Buy drink #25 in W6 shop and confirm popup -> recorded in _shop_bought_drink_ids
        obs_buy = ScreenObservation(
            scene_type="shop",
            plan="logic",
            scenario_id="hif_honsen",
            week=6,
            total_weeks=9,
            week_activity="6日目 · 相談",
            p_points=200,
            stamina=40,
            max_stamina=44,
            idol_stats={"vocal": 2500, "dance": 1300, "visual": 2000},
            drinks=[
                RecognizedDrink(drink_id=13, name="パワフル漢方ドリンク", playable=True, bbox=_box(20, 80)),
                RecognizedDrink(drink_id=14, name="初星ブーストエキス", playable=True, bbox=_box(100, 80)),
            ],
            options=[
                {"choice_id": 0, "name": "交換する", "drink_id": 25, "shop_slot_key": "Pドリンク:0", "price": 60, "title": "交換する"},
                {"choice_id": 1, "name": "終了", "title": "終了 (离开商店)"},
            ],
        )
        acts_buy = [
            _act(0, "交換する", {"name": "交換する", "drink_id": 25, "shop_slot_key": "Pドリンク:0", "price": 60}),
            _act(1, "終了 (离开商店)", {"name": "終了", "title": "終了 (离开商店)"}),
        ]
        dec_buy = agent.decide("", acts_buy, obs=obs_buy)
        assert dec_buy.choice_id == 0

        obs_confirm = ScreenObservation(
            scene_type="popup",
            plan="logic",
            scenario_id="hif_honsen",
            week=6,
            raw_text="交換確認 ドリンクを交換しますか",
            options=[{"choice_id": 0, "name": "交換する"}],
        )
        acts_confirm = [_act(0, "交換する", {"name": "交換する"})]
        agent.decide("", acts_confirm, obs=obs_confirm)
        assert 25 in agent._shop_bought_drink_ids

        # 2) Exit W6 相談 (even if top drink tray hasn't refreshed #25 yet!) -> spawns subprocess for W7/9T
        obs_exit = ScreenObservation(
            scene_type="shop",
            plan="logic",
            scenario_id="hif_honsen",
            week=6,
            total_weeks=9,
            week_activity="6日目 · 相談",
            p_points=10,
            stamina=40,
            max_stamina=44,
            idol_stats={"vocal": 2500, "dance": 1300, "visual": 2000},
            drinks=[
                RecognizedDrink(drink_id=13, name="パワフル漢方ドリンク", playable=True, bbox=_box(20, 80)),
                RecognizedDrink(drink_id=14, name="初星ブーストエキス", playable=True, bbox=_box(100, 80)),
            ],
            options=[{"choice_id": 0, "name": "終了", "title": "終了 (离开商店)"}],
        )
        acts_exit = [_act(0, "終了 (离开商店)", {"name": "終了", "title": "終了 (离开商店)"})]
        dec_exit = agent.decide("", acts_exit, obs=obs_exit)
        assert dec_exit.choice_id == 0

        st1 = agent.battle_planner.get_pretrain_status()
        assert st1["status"] in ("running", "ready")
        assert st1["target_week"] == 7
        assert st1["target_turns"] == 9
        assert st1["drink_ids"] == [13, 14, 25]
        first_job_id = st1["job_id"]
        first_pid = st1["pid"]
        assert first_pid is not None and first_pid > 0

        # 3) Idempotency: repeated shop exit click with same state does NOT respawn
        agent.decide("", acts_exit, obs=obs_exit)
        st2 = agent.battle_planner.get_pretrain_status()
        assert st2["job_id"] == first_job_id
        assert st2["pid"] == first_pid

        # 4) Passing through produce_schedule (W7 intro) must NOT cancel the pretrain job
        obs_sched = ScreenObservation(
            scene_type="produce_schedule",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            total_weeks=9,
            options=[{"choice_id": 0, "name": "本戦ラウンド1"}],
        )
        agent.decide(
            "",
            [_act(0, "本戦ラウンド1", {"name": "本戦ラウンド1"})],
            obs=obs_sched,
        )
        assert agent.battle_planner._pretrain_job is not None
        assert agent.battle_planner._pretrain_job.job_id == first_job_id

        # Wait briefly so pretrain finishes before Turn 1 (testing 0-wait reuse path)
        deadline = time.perf_counter() + 30.0
        while time.perf_counter() < deadline:
            if agent.battle_planner.get_pretrain_status()["status"] == "ready":
                break
            time.sleep(0.05)
        assert agent.battle_planner.get_pretrain_status()["status"] == "ready"
        tmp_w = agent.battle_planner._pretrain_job.out_weights_path
        tmp_m = agent.battle_planner._pretrain_job.out_meta_path

        # 5) Enter W7 R1 Turn 1 with DIFFERENT buffs, DIFFERENT stats, and REORDERED drinks [25, 14, 13]
        obs_t1 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            turn=1,
            turns_remaining=9,
            stamina=44,
            max_stamina=44,
            genki=4,
            score=0,
            idol_stats={"vocal": 2560, "dance": 1310, "visual": 2020},
            buffs={"goodImpressionTurns": 10, "motivation": 6},
            cards=[
                RecognizedCard(card_id=920, name="ありのままのわたし+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_box(10, 1000)),
                RecognizedCard(card_id=159, name="みんな大好き+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_box(160, 1000)),
            ],
            drinks=[
                RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_box(20, 1480)),
                RecognizedDrink(drink_id=14, name="初星ブーストエキス", playable=True, bbox=_box(100, 1480)),
                RecognizedDrink(drink_id=13, name="パワフル漢方ドリンク", playable=True, bbox=_box(180, 1480)),
            ],
            options=[{"choice_id": 0, "name": "SKIP"}],
        )
        _, acts_t1 = pb.build_prompt(obs_t1, tracker)
        t_dec0 = time.perf_counter()
        dec_t1 = agent.decide("", acts_t1, obs=obs_t1)
        t_dec_dt = time.perf_counter() - t_dec0
        assert dec_t1.choice_id in {a.choice_id for a in acts_t1}
        assert agent.battle_planner._last_train_cache_hit == "async_pretrain"
        assert agent.battle_planner._pretrain_job is None
        assert not tmp_w.exists() and not tmp_m.exists()
        assert t_dec_dt < 10.0  # instant reuse (no retrain)
    finally:
        agent.close()
        db.close()


def test_async_pretrain_w8_interval_to_r2_and_drink_subset_reuse(tmp_path: Path):
    """W8 インターバル exit pretrains W9 R2 (12T + #429), and Turn 1 with a subset of drinks reuses the superset codec."""
    db = GakumasDB("gakumas_library.db")
    agent, tracker = _make_agent_and_tracker(db, tmp_path, ppo_episodes=16)
    pb = PromptBuilder(db)
    try:
        obs_w8 = ScreenObservation(
            scene_type="shop",
            plan="logic",
            scenario_id="hif_honsen",
            week=8,
            total_weeks=9,
            week_activity="当日② · インターバル",
            p_points=0,
            stamina=44,
            max_stamina=44,
            idol_stats={"vocal": 2800, "dance": 1400, "visual": 2100},
            drinks=[
                RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_box(20, 80)),
                RecognizedDrink(drink_id=13, name="パワフル漢方ドリンク", playable=True, bbox=_box(90, 80)),
                RecognizedDrink(drink_id=14, name="初星ブーストエキス", playable=True, bbox=_box(160, 80)),
                RecognizedDrink(drink_id=18, name="初星ホエイプロテイン", playable=True, bbox=_box(230, 80)),
            ],
            options=[{"choice_id": 0, "name": "次へ", "title": "次へ (离开商店)"}],
        )
        acts_w8 = [_act(0, "次へ (离开商店)", {"name": "次へ", "title": "次へ (离开商店)"})]
        agent.decide("", acts_w8, obs=obs_w8)

        st = agent.battle_planner.get_pretrain_status()
        assert st["status"] in ("running", "ready")
        assert st["target_week"] == 9
        assert st["target_turns"] == 12
        assert st["drink_ids"] == [25, 13, 14, 18]
        assert agent.battle_planner._pretrain_job is not None
        assert 429 in agent.battle_planner._pretrain_job.p_item_ids

        # Enter W9 R2 Turn 1 immediately (even while still running -> tests in-flight join!) with only 2 of 4 drinks visible
        obs_r2_t1 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=9,
            turn=1,
            turns_remaining=12,
            stamina=44,
            max_stamina=44,
            genki=0,
            score=0,
            idol_stats={"vocal": 2800, "dance": 1400, "visual": 2100},
            buffs={"goodImpressionTurns": 6, "motivation": 6},
            cards=[
                RecognizedCard(card_id=920, name="ありのままのわたし+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_box(10, 1000)),
            ],
            drinks=[
                RecognizedDrink(drink_id=14, name="初星ブーストエキス", playable=True, bbox=_box(100, 1480)),
                RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_box(20, 1480)),
            ],
            options=[{"choice_id": 0, "name": "SKIP"}],
        )
        _, acts_r2 = pb.build_prompt(obs_r2_t1, tracker)
        dec = agent.decide("", acts_r2, obs=obs_r2_t1)
        assert dec.choice_id in {a.choice_id for a in acts_r2}
        assert agent.battle_planner._last_train_cache_hit in ("async_pretrain", "async_pretrain_wait")
        assert agent.battle_planner._codec is not None
        assert set(agent.battle_planner._codec.drink_slots) == {25, 13, 14, 18}
    finally:
        agent.close()
        db.close()


def test_async_pretrain_incompatible_new_drink_cancels_and_retrains(tmp_path: Path):
    """If Turn 1 has an unknown drink missing from pretrain codec, planner immediately cancels pretrain and trains synchronously."""
    db = GakumasDB("gakumas_library.db")
    agent, tracker = _make_agent_and_tracker(db, tmp_path, ppo_episodes=16)
    pb = PromptBuilder(db)
    try:
        obs_w6 = ScreenObservation(
            scene_type="shop",
            plan="logic",
            scenario_id="hif_honsen",
            week=6,
            total_weeks=9,
            week_activity="6日目 · 相談",
            p_points=0,
            stamina=44,
            max_stamina=44,
            drinks=[RecognizedDrink(drink_id=13, name="パワフル漢方ドリンク", playable=True, bbox=_box(20, 80))],
            options=[{"choice_id": 0, "name": "終了", "title": "終了 (离开商店)"}],
        )
        acts_w6 = [_act(0, "終了", {"name": "終了"})]
        agent.decide("", acts_w6, obs=obs_w6)
        assert agent.battle_planner._pretrain_job is not None
        proc_ref = agent.battle_planner._pretrain_job.proc

        # Turn 1 arrives with an extra drink #25 that was NOT in pretrain
        obs_t1 = ScreenObservation(
            scene_type="battle_turn",
            plan="logic",
            scenario_id="hif_honsen",
            week=7,
            turn=1,
            turns_remaining=9,
            stamina=44,
            max_stamina=44,
            cards=[
                RecognizedCard(card_id=920, name="ありのままのわたし+", type="mental", upgraded=True, playable=True, visual_playable=True, bbox=_box(10, 1000)),
            ],
            drinks=[
                RecognizedDrink(drink_id=13, name="パワフル漢方ドリンク", playable=True, bbox=_box(20, 1480)),
                RecognizedDrink(drink_id=25, name="特製ハツボシエキス", playable=True, bbox=_box(100, 1480)),
            ],
            options=[{"choice_id": 0, "name": "SKIP"}],
        )
        _, acts_t1 = pb.build_prompt(obs_t1, tracker)
        agent.decide("", acts_t1, obs=obs_t1)
        assert agent.battle_planner._last_train_cache_hit is False
        assert agent.battle_planner._pretrain_job is None
        assert not proc_ref.is_alive()
        assert agent.battle_planner._codec is not None
        assert {13, 25}.issubset(set(agent.battle_planner._codec.drink_slots))
    finally:
        agent.close()
        db.close()


def test_async_pretrain_lifecycle_cleanup_on_home_reset_stop_and_close(tmp_path: Path):
    """Returning home, resetting session, stopping runner, or closing agent immediately terminates the child process."""
    db = GakumasDB("gakumas_library.db")
    obs_w6 = ScreenObservation(
        scene_type="shop",
        plan="logic",
        scenario_id="hif_honsen",
        week=6,
        total_weeks=9,
        week_activity="6日目 · 相談",
        p_points=0,
        stamina=44,
        max_stamina=44,
        drinks=[],
        options=[{"choice_id": 0, "name": "終了", "title": "終了 (离开商店)"}],
    )
    acts_w6 = [_act(0, "終了", {"name": "終了"})]

    try:
        # (a) Returning to home terminates background worker
        agent, _ = _make_agent_and_tracker(db, tmp_path / "a", ppo_episodes=4000)
        try:
            agent.decide("", acts_w6, obs=obs_w6)
            job = agent.battle_planner._pretrain_job
            assert job is not None
            proc = job.proc
            obs_home = ScreenObservation(scene_type="home", plan="logic", scenario_id="hif_honsen", options=[{"choice_id": 0, "name": "プロデュース"}])
            agent.decide("", [_act(0, "プロデュース", {"name": "プロデュース"})], obs=obs_home)
            assert agent.battle_planner._pretrain_job is None
            assert not proc.is_alive()
        finally:
            agent.close()

        # (b) reset_session() terminates background worker
        agent_b, _ = _make_agent_and_tracker(db, tmp_path / "b", ppo_episodes=4000)
        try:
            agent_b.decide("", acts_w6, obs=obs_w6)
            proc_b = agent_b.battle_planner._pretrain_job.proc
            agent_b.reset_session()
            assert agent_b.battle_planner._pretrain_job is None
            assert not proc_b.is_alive()
        finally:
            agent_b.close()

        # (c) runner.stop() and agent.close() terminate background worker
        runner = build_local_hif_runner(
            adb_addr="127.0.0.1:16384",
            plan="logic",
            scenario_id="hif_honsen",
            p_idol_id=163,
            loadout_mode="manual",
            ppo_episodes=4000,
            ismcts_sims=8,
            async_pretrain_after_shop=True,
        )
        try:
            assert runner.agent.battle_planner.cfg.async_pretrain_after_shop is True
            runner.tracker.set_initial_loadout(
                p_idol_id=163,
                plan="logic",
                deck_ids=[920, 922, 159, 127, 137],
                p_items=[{"item_id": 509, "canonical_name": "星々を統べる輝き+", "mode": "stage"}],
                db=runner.db,
            )
            runner.agent.tracker = runner.tracker
            runner.agent.decide("", acts_w6, obs=obs_w6)
            proc_c = runner.agent.battle_planner._pretrain_job.proc
            runner.stop()
            assert runner.agent.battle_planner._pretrain_job is None
            assert not proc_c.is_alive()
        finally:
            runner.agent.close()
            runner.db.close()
    finally:
        db.close()


def test_async_pretrain_cli_and_webui_config_defaults_and_toggle():
    """CLI builder and WebUI session default async_pretrain_after_shop=True and allow toggling it."""
    db = GakumasDB("gakumas_library.db")
    try:
        runner_off = build_local_hif_runner(
            adb_addr="127.0.0.1:16384",
            plan="sense",
            loadout_mode="manual",
            async_pretrain_after_shop=False,
        )
        try:
            assert runner_off.agent.battle_planner.cfg.async_pretrain_after_shop is False
        finally:
            runner_off.agent.close()
            runner_off.db.close()

        sess = HifWorkbenchSession(db=db, broadcast_fn=lambda _ev, _d=None: None)
        assert sess.run_config["async_pretrain_after_shop"] is True
        res = sess.update_config({"async_pretrain_after_shop": False})
        assert res["ok"] is True
        assert res["state"]["run_config"]["async_pretrain_after_shop"] is False
    finally:
        db.close()
