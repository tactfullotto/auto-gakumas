"""
Unit & Integration Tests for Produce Session State Tracking, 4-Zone Deck Cycling, and Checkpoint Resume.
"""

import numpy as np
import pytest

from demo.agent.fallback import LocalDecisionAgent
from demo.core.db import GakumasDB
from demo.core.prompt import PromptBuilder
from demo.core.tracker import GameStateTracker
from demo.maa_bridge.base_controller import BaseController
from demo.maa_bridge.runner import GakumasRunner
from demo.schemas import BoundingBox, RecognizedCard, RecognizedDrink, ScreenObservation


@pytest.fixture
def shared_db():
    db = GakumasDB("gakumas_library.db")
    yield db
    db.close()


class _StubLiveController(BaseController):
    def __init__(self):
        self._connected = True
        self.clicks = []

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def screencap(self):
        return np.zeros((1600, 720, 3), dtype=np.uint8)

    def click(self, x: int, y: int) -> bool:
        self.clicks.append((x, y))
        return True

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> bool:
        return True


def test_prompt_builder_session_bootstrap_then_incremental_delta(shared_db):
    tracker = GameStateTracker(plan="logic", p_idol_id=126)
    tracker.init_produce_deck(db=shared_db, plan="logic", p_idol_id=126)
    builder = PromptBuilder(db=shared_db, compact=False)
    bbox = BoundingBox(xmin=100, ymin=1100, xmax=260, ymax=1350)

    # Step 1: Bootstrap (Week 1 battle Turn 1 with starter signature #756 + #13)
    obs1 = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        scenario_id="hajime_regular",
        week=1,
        week_activity="Vo.通常レッスン (CLEARまで 25)",
        turn=1,
        turns_remaining=8,
        stamina=31,
        max_stamina=31,
        genki=0,
        score=0,
        target_score=25,
        cards=[
            RecognizedCard(card_id=756, name="私を超えて+", upgraded=True, bbox=bbox),
            RecognizedCard(card_id=13, name="表現の基本", bbox=bbox),
        ],
        drinks=[],
    )
    boot_prompt, boot_actions, boot_meta = builder.build_session_prompt(obs1, tracker, commit=True)
    assert boot_meta["is_bootstrap"] is True
    assert tracker.session_bootstrapped is True
    assert "唯一开局建档" in boot_prompt
    assert "剧本全周目路线表" in boot_prompt
    assert "初始卡库及衍生卡详细效果" in boot_prompt
    # Both #756 and its derived #758 token + starter #13 should be pre-archived once
    assert 756 in tracker.llm_synced_card_ids
    assert 758 in tracker.llm_synced_card_ids
    assert 13 in tracker.llm_synced_card_ids
    assert any("私を超えて+" in a.description for a in boot_actions)

    # Simulate playing #756 and earning new card #124 + new drink #9 in Week 2
    tracker.record_session_event("上步AI打出《私を超えて+》(#756)")
    tracker.add_card_to_deck(124)

    obs2 = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        scenario_id="hajime_regular",
        week=3,
        week_activity="Vo.通常レッスン (CLEARまで 80)",
        turn=2,
        turns_remaining=7,
        stamina=24,
        max_stamina=31,
        genki=9,
        score=10,
        target_score=70,
        cards=[
            RecognizedCard(card_id=124, name="幸せな時間", bbox=bbox),
            RecognizedCard(card_id=13, name="表現の基本", bbox=bbox),
        ],
        drinks=[RecognizedDrink(drink_id=9, name="ミックススムージー", bbox=bbox)],
    )
    delta_prompt, _, _ = builder.build_session_prompt(obs2, tracker, commit=True)
    assert "增量状态同步" in delta_prompt
    # Static roadmap & already-archived #13 full effect must NOT repeat
    assert "剧本全周目路线表" not in delta_prompt
    assert "消耗DSL:" in delta_prompt  # Only for newly added card #124!
    assert "幸せな時間" in delta_prompt
    assert "新卡牌档案收录" in delta_prompt
    assert "新P饮料档案收录" in delta_prompt
    assert "ミックススムージー" in delta_prompt
    assert "卡库变动" in delta_prompt
    assert 124 in tracker.llm_synced_card_ids
    assert 9 in tracker.llm_synced_drink_ids

    # Step 3: Next turn in same battle with same known card #124 and drink #9 -> no new archives!
    obs3 = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        scenario_id="hajime_regular",
        week=3,
        week_activity="Vo.通常レッスン (CLEARまで 70)",
        turn=3,
        turns_remaining=6,
        stamina=19,
        max_stamina=31,
        genki=9,
        score=20,
        target_score=60,
        cards=[RecognizedCard(card_id=124, name="幸せな時間", bbox=bbox)],
        drinks=[RecognizedDrink(drink_id=9, name="ミックススムージー", bbox=bbox)],
    )
    delta_prompt2, _, meta3 = builder.build_session_prompt(obs3, tracker, commit=True)
    assert meta3["is_bootstrap"] is False
    assert "新卡牌档案收录" not in delta_prompt2
    assert "新P饮料档案收录" not in delta_prompt2
    assert "完整效果见前序建档" in delta_prompt2


def test_checkpoint_interrupt_and_resume_restores_session_and_strips_temp_cards(shared_db, tmp_path, monkeypatch):
    """Verify GakumasRunner persists & recovers tracker/recognizer state across process restarts offline."""
    import numpy as np
    from demo.core.prompt import PromptBuilder
    from demo.core.tracker import GameStateTracker
    from demo.maa_bridge.runner import GakumasRunner
    from demo.schemas import BoundingBox, RecognizedCard, ScreenObservation

    monkeypatch.setattr("demo.maa_bridge.runner.time.sleep", lambda *_a, **_kw: None)

    class _StubCtrl:
        def __init__(self):
            self.is_connected = True
            self.clicks = []

        def connect(self):
            self.is_connected = True
            return True

        def disconnect(self):
            self.is_connected = False

        def screencap(self):
            return np.zeros((100, 100, 3), dtype=np.uint8)

        def click(self, x, y):
            self.clicks.append((x, y))
            return True

    ckpt_file = tmp_path / "produce_logic.json"
    bbox = BoundingBox(xmin=100, ymin=1100, xmax=240, ymax=1350)

    # Phase 1: Run until mid-W13 battle, accidentally pollute produce_deck with temp #757, then save checkpoint
    ctrl1 = _StubCtrl()
    agent1 = LocalDecisionAgent()
    tracker1 = GameStateTracker(plan="logic", p_idol_id=126)
    runner1 = GakumasRunner(
        mode="adb",
        controller=ctrl1,
        agent=agent1,
        db=shared_db,
        tracker=tracker1,
        prompt_builder=PromptBuilder(db=shared_db),
        plan="logic",
        scenario_id="hajime_regular",
        session_mode=True,
        checkpoint_path=ckpt_file,
    )
    runner1.scene_routing_reco.load_state({"last_week": 13, "last_stamina": [7, 31], "last_turns_remaining": 9})

    obs1 = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=13,
        turn=3,
        turns_remaining=9,
        stamina=7,
        max_stamina=31,
        genki=12,
        score=75,
        target_score=4000,
        cards=[
            RecognizedCard(card_id=58, name="リスタート", bbox=bbox),
            RecognizedCard(card_id=757, name="私を超えて(翔)", bbox=bbox),
        ],
    )
    monkeypatch.setattr(runner1.scene_routing_reco, "recognize", lambda _f: obs1)
    res1 = runner1.run_once()
    assert res1.decision.source in ("fallback", "rule_skip")
    assert ckpt_file.exists()

    # Simulate temp card leaking into produce_deck before crash/save
    tracker1.produce_deck.append(757)
    runner1.save_checkpoint()

    # Phase 2: Fresh process instances resume from checkpoint via start()
    ctrl2 = _StubCtrl()
    agent2 = LocalDecisionAgent()
    tracker2 = GameStateTracker(plan="logic")
    prompts_resumed = []
    runner2 = GakumasRunner(
        mode="adb",
        controller=ctrl2,
        agent=agent2,
        db=shared_db,
        tracker=tracker2,
        prompt_builder=PromptBuilder(db=shared_db),
        plan="logic",
        scenario_id="hajime_regular",
        session_mode=True,
        checkpoint_path=ckpt_file,
        auto_resume=True,
        on_prompt_built=lambda p, _a: prompts_resumed.append(p),
    )
    assert runner2.start() is True
    assert 757 not in tracker2.produce_deck
    assert runner2.scene_routing_reco.export_state()["last_week"] == 13
    assert runner2.scene_routing_reco.export_state()["last_stamina"] == [7, 31]

    obs2 = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=13,
        turn=4,
        turns_remaining=8,
        stamina=7,
        max_stamina=31,
        genki=18,
        score=145,
        target_score=4000,
        cards=[
            RecognizedCard(card_id=125, name="幸せな時間+", upgraded=True, bbox=bbox),
            RecognizedCard(card_id=2, name="アピールの基本+", upgraded=True, bbox=bbox),
        ],
    )
    monkeypatch.setattr(runner2.scene_routing_reco, "recognize", lambda _f: obs2)
    res2 = runner2.run_once()
    assert res2.decision.source in ("fallback", "rule_skip")
    assert "【程序中断恢复】" in prompts_resumed[-1]
    assert "考试前中盘·M卡叠Buff蓄力期" in prompts_resumed[-1]
    assert "[M卡·叠Buff/引擎]" in prompts_resumed[-1]
    assert "[A卡·主动得分]" in prompts_resumed[-1]

    # Phase 3: Reset clears saved checkpoint file
    runner2.reset_produce_session(clear_checkpoint=True)
    assert not ckpt_file.exists()


def test_session_drink_rationing_and_exam_m_before_a_tags(shared_db):
    """Verify prompt rules and dynamic tags guide drink rationing & exam M->A phasing."""
    from demo.core.prompt import PromptBuilder
    from demo.core.tracker import GameStateTracker
    from demo.schemas import BoundingBox, RecognizedCard, RecognizedDrink, ScreenObservation

    builder = PromptBuilder(db=shared_db)
    tracker = GameStateTracker(plan="logic", p_idol_id=126)
    tracker.init_produce_deck(db=shared_db, plan="logic", p_idol_id=126)
    bbox = BoundingBox(xmin=50, ymin=1000, xmax=200, ymax=1300)

    # Regular lesson with herbal tea + coffee -> prompts reserve warning
    obs_reg = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=12,
        turn=1,
        turns_remaining=9,
        stamina=18,
        max_stamina=31,
        cards=[RecognizedCard(card_id=125, name="幸せな時間+", upgraded=True, bbox=bbox)],
        drinks=[
            RecognizedDrink(drink_id=16, name="おしゃれハーブティー", bbox=bbox),
            RecognizedDrink(drink_id=6, name="ホットコーヒー", bbox=bbox),
        ],
    )
    p_reg, _, _ = builder.build_session_prompt(obs_reg, tracker, commit=False)
    assert "好印象转化爆发" in p_reg
    assert "日常速通期" in p_reg
    assert "M卡·叠Buff/引擎" in p_reg

    # Late exam turn -> urges flushing A cards & drinks (incl. upgrade drinks like フレッシュビネガー)
    obs_exam_late = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=13,
        week_activity="最終試験",
        turn=10,
        turns_remaining=2,
        stamina=7,
        max_stamina=31,
        genki=54,
        score=648,
        target_score=4000,
        cards=[RecognizedCard(card_id=11, name="気分転換", bbox=bbox)],
        drinks=[
            RecognizedDrink(drink_id=2, name="烏龍茶", bbox=bbox),
            RecognizedDrink(drink_id=11, name="フレッシュビネガー", bbox=bbox),
        ],
    )
    p_late, _, _ = builder.build_session_prompt(obs_exam_late, tracker, commit=False)
    assert "后期A卡集中收割期" in p_late
    assert "A卡·限1爆发" in p_late
    assert "终盘必喝" in p_late

    # Early/mid battle with 2+ un-upgraded playable cards urges drinking フレッシュビネガー now
    obs_two_unupg = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=13,
        week_activity="最終試験",
        turn=3,
        turns_remaining=7,
        stamina=24,
        max_stamina=31,
        genki=12,
        cards=[
            RecognizedCard(card_id=60, name="えいえいおー", upgraded=False, bbox=bbox),
            RecognizedCard(card_id=120, name="あふれる思い出", upgraded=False, bbox=bbox),
        ],
        drinks=[RecognizedDrink(drink_id=11, name="フレッシュビネガー", bbox=bbox)],
    )
    p_upg, _, _ = builder.build_session_prompt(obs_two_unupg, tracker, commit=False)
    assert "手牌≥2张未强化" in p_upg


def test_sekirara_sena_p_idol_guide_injected_into_session_and_detailed_prompts(shared_db):
    """Verify [赤裸々] 十王星南 (#126) crawled guide feeds summary, card rewards, and turn nudges."""
    from demo.core.idol_guides import get_p_idol_guide, resolve_p_idol_id

    assert resolve_p_idol_id(plan="sense", p_idol_id=None, deck_ids=[755, 1]) == 126
    guide = get_p_idol_guide(126)
    assert guide is not None
    assert guide.unique_p_item["name"] == "最初の鳥"
    assert len(guide.source_urls) >= 3

    builder = PromptBuilder(db=shared_db)
    tracker = GameStateTracker(plan="logic", p_idol_id=126)
    tracker.init_produce_deck(db=shared_db, plan="logic", p_idol_id=126)
    bbox = BoundingBox(xmin=60, ymin=1050, xmax=240, ymax=1350)

    # 1. Session bootstrap includes full P-Idol guide block + real P-Item '最初の鳥'
    obs_boot = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=1,
        turn=1,
        turns_remaining=10,
        stamina=31,
        max_stamina=31,
        cards=[RecognizedCard(card_id=756, name="私を超えて+", upgraded=True, bbox=bbox)],
        drinks=[],
    )
    boot_prompt, _, boot_meta = builder.build_session_prompt(obs_boot, tracker, commit=False)
    assert "P卡角色专属攻略指导" in boot_prompt
    assert "最初の鳥" in boot_prompt
    assert "偶数回合开始时" in boot_prompt
    assert "さっぱりひといき" in boot_prompt
    assert "最強パフォーマー" in boot_prompt
    builder.commit_session_sync(tracker, boot_meta)

    # 2. Incremental card_reward annotates T0 recommended & anti-synergy cards
    obs_reward = ScreenObservation(
        scene_type="card_reward",
        plan="logic",
        week=4,
        stamina=24,
        max_stamina=31,
        options=[
            {"title": "本番前夜", "card_id": 130, "bbox": bbox},
            {"title": "さっぱりひといき", "card_id": 336, "bbox": bbox},
            {"title": "跳过", "bbox": bbox},
        ],
    )
    rew_prompt, rew_actions, _ = builder.build_session_prompt(obs_reward, tracker, commit=False)
    assert "★T0干劲引擎" in rew_prompt
    assert "⚠️注意反协同" in rew_prompt
    assert any("★T0干劲引擎" in a.description for a in rew_actions)

    # 3. Incremental battle nudge surfaces 15-genki unlock & 30-genki P-item threshold cleanly
    obs_nudge = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=6,
        week_activity="中間試験",
        turn=3,
        turns_remaining=6,
        stamina=20,
        max_stamina=31,
        genki=12,
        cards=[RecognizedCard(card_id=757, name="私を超えて(翔)", bbox=bbox)],
        drinks=[RecognizedDrink(drink_id=25, name="特製ハツボシエキス", bbox=bbox)],
    )
    inc_prompt, _, _ = builder.build_session_prompt(obs_nudge, tracker, commit=False)
    assert "[赤裸々星南提示]" in inc_prompt
    assert "元气12<15不可打" in inc_prompt

    # 4. Non-session detailed prompt also preserves p_idol_id=126
    detailed_prompt, _ = builder.build_prompt(obs_boot, tracker, compact=False)
    assert "最初の鳥" in detailed_prompt
    assert "P卡角色专属攻略指导" in detailed_prompt


def test_session_and_system_prompts_explain_four_zone_draw_rules_and_track_battle_piles(shared_db, monkeypatch):
    """Verify 4-zone draw/discard/reshuffle/exhaust rules track battle piles & survive mid-battle popups + checkpoints."""
    monkeypatch.setattr("demo.maa_bridge.runner.time.sleep", lambda *_a, **_kw: None)

    builder = PromptBuilder(db=shared_db, compact=False)
    tracker = GameStateTracker(plan="logic", p_idol_id=126)
    tracker.produce_deck = [756, 13, 1, 21, 60]  # #756 & #13 limit=1; #1, #21, #60 repeatable
    tracker.start_new_battle(db=shared_db)
    bbox = BoundingBox(xmin=60, ymin=1050, xmax=240, ymax=1350)

    # Turn 1: draw [756, 13, 1] -> Draw Pile still has [21, 60]
    obs_t1 = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=5,
        turn=1,
        turns_remaining=6,
        stamina=25,
        max_stamina=31,
        genki=4,
        cards=[
            RecognizedCard(card_id=756, name="私を超えて+", upgraded=True, bbox=bbox),
            RecognizedCard(card_id=13, name="表現の基本", bbox=bbox),
            RecognizedCard(card_id=1, name="アピールの基本", bbox=bbox),
        ],
    )
    boot_prompt, _, boot_meta = builder.build_session_prompt(obs_t1, tracker, commit=True)
    assert "打牌抽卡与四区牌库循环规则" in boot_prompt
    assert "【本场四区牌库实时分布】" in boot_prompt
    assert "1) 🖐️ 【手牌】(3张)" in boot_prompt
    assert "2) 🎴 【牌堆/待抽】(2张)" in boot_prompt
    assert "3) ♻️ 【弃牌】(0张" in boot_prompt
    assert "4) 🚫 【除外】(0张" in boot_prompt
    assert meta_has_four_zones(boot_meta, tracker) is True

    # Play #756 (limit=1 -> Exhaust) and #1 (repeatable -> Discard); leave #13 (limit=1) unplayed in hand
    c756 = shared_db.get_card_by_id(756)
    tracker.record_card_play(756, limit_count=1, base_id=755, dsl_actions=c756["dsl_actions"], db=shared_db)
    c1 = shared_db.get_card_by_id(1)
    tracker.record_card_play(1, limit_count=c1.get("limit_count"), base_id=1, dsl_actions=c1["dsl_actions"], db=shared_db)
    assert tracker.battle_exhaust_pile == [756]
    assert tracker.battle_discard_pile == [1]

    # Turn 2: Draw Pile had [21, 60] (2 cards), turn 2 draws 3 -> draws 21 & 60 (Draw empties!) then reshuffles Discard [1, 13] -> Draw and draws 1!
    obs_t2 = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=5,
        turn=2,
        turns_remaining=5,
        stamina=22,
        max_stamina=31,
        genki=8,
        cards=[
            RecognizedCard(card_id=21, name="意識の基本", bbox=bbox),
            RecognizedCard(card_id=60, name="えいえいおー", bbox=bbox),
            RecognizedCard(card_id=1, name="アピールの基本", bbox=bbox),
        ],
    )
    delta_prompt, _, _ = builder.build_session_prompt(obs_t2, tracker, commit=True)
    assert tracker.battle_reshuffle_count == 1
    assert tracker.battle_draw_pile == [13]  # Unplayed #13 went Discard -> Draw! Exhausted #756 never returns!
    assert tracker.battle_exhaust_pile == [756]
    assert 756 not in tracker.battle_draw_pile and 756 not in tracker.battle_discard_pile
    assert "牌堆抽空触发重洗(第1次)" in delta_prompt
    assert "4) 🚫 【除外】(1张，已打出限1牌，本场不可再使用): 《私を超えて+》×1" in delta_prompt

    # Mid-battle drink confirm popup in GakumasRunner must preserve battle zones
    stub = _StubLiveController()
    agent = LocalDecisionAgent()
    runner = GakumasRunner(mode="adb", controller=stub, agent=agent, db=shared_db, tracker=tracker, plan="logic", session_mode=False)
    pop_obs = ScreenObservation(
        scene_type="popup",
        plan="logic",
        week=5,
        options=[{"choice_id": 0, "name": "使う", "title": "使う", "bbox": bbox}],
    )
    monkeypatch.setattr(runner.scene_routing_reco, "recognize", lambda _f: pop_obs)
    runner.run_once()
    assert tracker.in_battle is True
    assert tracker.battle_exhaust_pile == [756]
    assert tracker.battle_draw_pile == [13]

    # Checkpoint preserves 4-zone piles accurately
    ckpt = tracker.export_checkpoint()
    restored = GameStateTracker(plan="logic", p_idol_id=126)
    restored.load_checkpoint(ckpt, db=shared_db)
    assert restored.battle_hand == [21, 60, 1]
    assert restored.battle_draw_pile == [13]
    assert restored.battle_exhaust_pile == [756]
    assert restored.battle_reshuffle_count == 1


def meta_has_four_zones(_meta, tracker: GameStateTracker) -> bool:
    return (
        len(tracker.battle_hand) == 3
        and len(tracker.battle_draw_pile) == 2
        and len(tracker.battle_discard_pile) == 0
        and len(tracker.battle_exhaust_pile) == 0
    )


def test_action_order_rule_perfect_countdown_and_popup_preserves_in_battle(shared_db, monkeypatch):
    """Verify +1 use ordering warnings, PERFECT countdown formatting, mid-battle popup in_battle preservation, and card_reward dedup."""
    from demo.core.idol_guides import format_idol_turn_nudge, get_p_idol_guide

    monkeypatch.setattr("demo.maa_bridge.runner.time.sleep", lambda *_a, **_kw: None)

    guide = get_p_idol_guide(126)
    assert guide is not None
    pacing_txt = " ".join(guide.battle_pacing_rules)
    assert "剩余出牌" in pacing_txt
    assert "先打" in pacing_txt

    bbox = BoundingBox(xmin=60, ymin=1050, xmax=240, ymax=1350)
    obs_perf = ScreenObservation(
        scene_type="battle_turn",
        plan="logic",
        week=5,
        week_activity="中間まで 1週 (PERFE@T*で)",
        turn=7,
        turns_remaining=2,
        stamina=18,
        max_stamina=31,
        genki=25,
        score=0,
        target_score=201,
        cards=[
            RecognizedCard(card_id=758, name="私を超えて(翔)+", upgraded=True, bbox=bbox),
            RecognizedCard(card_id=14, name="表現の基本+", upgraded=True, bbox=bbox),
        ],
    )
    nudge = format_idol_turn_nudge(guide, obs_perf)
    assert "必须【先打(翔)】" in nudge

    builder = PromptBuilder(db=shared_db, compact=False)
    tracker = GameStateTracker(plan="logic", p_idol_id=126)
    tracker.init_produce_deck(db=shared_db, plan="logic", p_idol_id=126)
    tracker.start_new_battle(db=shared_db)

    p_perf, _, meta_b = builder.build_session_prompt(obs_perf, tracker, commit=True)
    assert "距离达成 CLEAR/PERFECT 还需 201 分" in p_perf
    assert "已过CLEAR、正冲击满额PERFECT" in p_perf
    assert "🚨 【课程末盘清分死令】" in p_perf
    assert "必须【先打】『+1使用次数』免费A卡" in p_perf
    assert meta_b["in_battle"] is True

    # Mid-battle drink confirm popup keeps sync_meta["in_battle"] True and suppresses false 新战斗 banner
    obs_popup = ScreenObservation(
        scene_type="popup",
        plan="logic",
        week=5,
        stamina=18,
        max_stamina=31,
        options=[{"choice_id": 0, "name": "使う", "title": "使う", "bbox": bbox}],
    )
    _, _, meta_pop = builder.build_session_prompt(obs_popup, tracker, commit=True)
    assert meta_pop["in_battle"] is True
    assert tracker.llm_last_in_battle is True

    p_after_pop, _, _ = builder.build_session_prompt(obs_perf, tracker, commit=True)
    assert "进入新战斗" not in p_after_pop

    # Two consecutive card_reward '受け取る' frames for the same card add it once only
    stub = _StubLiveController()
    runner = GakumasRunner(
        mode="adb",
        controller=stub,
        agent=LocalDecisionAgent(),
        db=shared_db,
        tracker=GameStateTracker(plan="logic", p_idol_id=126),
        plan="logic",
        session_mode=False,
    )
    runner.tracker.init_produce_deck(db=shared_db, plan="logic", p_idol_id=126)
    deck_before = len(runner.tracker.produce_deck)
    rew_obs_1 = ScreenObservation(
        scene_type="card_reward",
        plan="logic",
        week=5,
        options=[{"choice_id": 0, "card_id": 154, "name": "受け取る", "title": "受け取る", "bbox": bbox}],
    )
    rew_obs_2 = ScreenObservation(
        scene_type="card_reward",
        plan="logic",
        week=5,
        options=[{"choice_id": 0, "card_id": 154, "name": "受け取る", "title": "受け取る", "bbox": bbox}],
    )
    skip_obs = ScreenObservation(
        scene_type="skip",
        plan="logic",
        week=5,
        options=[{"choice_id": 0, "name": "点击屏幕继续", "title": "点击屏幕继续", "bbox": bbox}],
    )
    q = [rew_obs_1, rew_obs_2, skip_obs]
    monkeypatch.setattr(runner.scene_routing_reco, "recognize", lambda _f: q.pop(0))
    runner.run_once()
    runner.run_once()
    assert runner.tracker.produce_deck.count(154) == 1
    assert len(runner.tracker.produce_deck) == deck_before + 1
    runner.run_once()
    assert runner._claimed_card_in_reward_scene is False



