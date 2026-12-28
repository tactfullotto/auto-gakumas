"""Comprehensive regression suite for newly synced P-Idols #169-#175 (upstream 802106d1).

Covers:
- DB/catalog/guide/scenario/OCR/agent protection completeness for #169-#175 and non-TOPS P-items #124/#239/#295/#540/#541
- #169 月村 手毬 [標] (Sense / concentration): #936/#937 + #526/#527 + Rust IR support
- #170 姫崎 莉波 [標] (Sense / concentration): #938/#939 2x-conc 3rd hit + #528/#529 + hold rule + Rust IR support
- #171 秦谷 美鈴 [海奏ララバイ] (Logic / motivation): #940/#941 delay:3 nuke + #530/#531 tutor + hold/non-dominating + Rust IR support
- #172 紫雲 清夏 [ガラクタロード] (Anomaly / fullPower): #533 full 6 effects (noFullPowerTurns, +5 fpAdd, slump, T1 EOT 2-hold),
  #945, #943 2x 再演 + g.scoreTimes growth, clone() parity, & #533 multi-hold agent handling
- #173 花海 佑芽 [ガラクタロード] (Sense / goodConditionTurns): #534/#535 spawn #950, #948/#949 +3 GC buff,
  #950 scaling, #946/#947 3x final-3-turn 再演, hold ordering, & Rust IR support
- #174 藤田 ことね [ガラクタロード] (Logic / motivation): #536/#537 double #954/#955 (+2 turns), #952/#953 every-2T 再演, & Rust IR support
- #175 有村 麻央 [ガラクタロード] (Logic / goodImpressionTurns): #539 giAdd+1 buff + clone() + EOT expiry,
  #957 5x direct-GI 再演, #959 240% GI>=7 nuke (incl. 6+1 crossing threshold), & safe Rust IR fallback
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from demo.agent.local_agent import (
    _CORE_KEEP_BASE_IDS,
    _CORE_KEEP_CARD_IDS,
    LocalHybridDecisionAgent,
)
from demo.core.db import GakumasDB
from demo.core.idol_guides import get_p_idol_guide, resolve_p_idol_id
from demo.core.rules import summarize_dsl_actions
from demo.core.scenarios import IDOL_EXTRA_SIGNATURE_CARDS, IDOL_SIGNATURE_START_CARD
from demo.schemas import BoundingBox, LegalAction, ScreenObservation
from demo.sim.battle_simulator import (
    BattleConfig,
    CardConfig,
    HeadlessBattleSimulator,
    PItemConfig,
    TurnMultiplierSpec,
    _make_card_config,
    _make_drink_config,
)
from demo.sim.live_battle_planner import (
    _KNOWN_STAGE_P_ITEMS,
    build_live_battle_config,
    build_p_items_from_loadout,
)
from demo.sim.plan_rules import ANOMALY_RULES, LOGIC_RULES, SENSE_RULES
from demo.sim.rl_env import GakumasBattleEnv
from demo.sim.rust_ir import check_rust_support
from demo.vision.loadout_scanner import KNOWN_P_ITEM_DEFS, match_p_item_by_text


def _place_hand(sim: HeadlessBattleSimulator, card_ids: Sequence[int]) -> List[Any]:
    """Deterministically place exact card_ids into hand from any pile."""
    chosen: List[Any] = []
    used_uids = set()
    for cid in card_ids:
        inst = next(
            c
            for c in sim._all_instances.values()
            if c.cfg.card_id == cid and c.uid not in used_uids
        )
        used_uids.add(inst.uid)
        chosen.append(inst)
    for z in (sim.hand, sim.draw_pile, sim.discard_pile, sim.exhaust_pile, sim.held_pile):
        z[:] = [c for c in z if c.uid not in used_uids]
    leftover = list(sim.hand)
    sim.hand = chosen
    sim.draw_pile.extend(leftover)
    return chosen


def _make_sim(
    db: GakumasDB,
    *,
    p_idol_id: int,
    plan: str,
    deck_ids: Sequence[int],
    p_item_ids: Sequence[int] = (),
    total_turns: int = 8,
    stamina: int = 40,
    max_stamina: int = 40,
    genki: int = 20,
    initial_fp_charge: int = 0,
    buffs: Optional[Dict[str, int]] = None,
    skip_start_of_stage_stat_items: bool = False,
    seed: int = 1,
) -> HeadlessBattleSimulator:
    cfg = build_live_battle_config(
        db=db,
        scenario_id="hif_honsen",
        p_idol_id=p_idol_id,
        plan=plan,
        deck_card_ids=list(deck_ids),
        equipped_p_items=[{"item_id": iid, "mode": "stage"} for iid in p_item_ids],
        total_turns=total_turns,
        stamina=stamina,
        max_stamina=max_stamina,
        initial_genki=genki,
        buffs=buffs or {},
        skip_start_of_stage_stat_items=skip_start_of_stage_stat_items,
    )
    cfg.initial_full_power_charge = initial_fp_charge
    cfg.turn_schedule = [TurnMultiplierSpec("Vo", 1.0)] * total_turns
    cfg.randomize_turn_schedule = False
    return HeadlessBattleSimulator(cfg, db=db, seed=seed, record_logs=True)


def test_new_pidols_169_175_registry_ocr_and_agent_protection():
    """Verify DB entries, guides, scenario maps, non-TOPS P-items, OCR roundtrip, and card protection."""
    with GakumasDB("gakumas_library.db") as db:
        expected = {
            169: ("sense", 937, (936, 937), (526, 527)),
            170: ("sense", 939, (938, 939), (528, 529)),
            171: ("logic", 941, (940, 941), (530, 531)),
            172: ("anomaly", 943, (943, 945), (533,)),
            173: ("sense", 947, (946, 947, 948, 949), (534, 535)),
            174: ("logic", 953, (952, 953, 954, 955), (536, 537)),
            175: ("logic", 957, (957, 959), (539,)),
        }
        agent = LocalHybridDecisionAgent(db=db)
        by_id = {int(d["item_id"]): d for d in KNOWN_P_ITEM_DEFS}

        for pid, (plan, start_cid, visible_sigs, item_ids) in expected.items():
            g = get_p_idol_guide(pid)
            assert g is not None and g.plan == plan
            assert IDOL_SIGNATURE_START_CARD[pid] == start_cid
            assert pid in IDOL_EXTRA_SIGNATURE_CARDS
            for cid in visible_sigs:
                row = db.get_card_by_id(cid)
                assert row is not None and row["hidden"] == 0
                assert cid in _CORE_KEEP_CARD_IDS
                assert int(row["base_id"]) in _CORE_KEEP_BASE_IDS
                assert agent.is_protected_from_removal(cid)
                assert resolve_p_idol_id(plan=plan, deck_ids=[cid]) == pid
                summ = summarize_dsl_actions(row["dsl_actions"] or "")
                assert summ and "usedCardBaseId" not in summ and "countCards" not in summ
            for iid in item_ids:
                assert iid in by_id
                assert iid in _KNOWN_STAGE_P_ITEMS
                d = by_id[iid]
                m1 = match_p_item_by_text(d["name"], "")
                m2 = match_p_item_by_text("", d["description"])
                assert m1 is not None and int(m1["item_id"]) == iid
                assert m2 is not None and int(m2["item_id"]) == iid

        # Newly synced non-TOPS P-items (#124, #239, #295, #540, #541)
        for iid in (124, 239, 295, 540, 541):
            assert iid in by_id
        for stage_iid in (239, 295):
            assert stage_iid in _KNOWN_STAGE_P_ITEMS


def test_pidol_169_temari_shiori_sense_mechanics_and_rust_support():
    """#169 [標] 月村 手毬: #936/#937 (conc>=6 -> +5/+7 conc & +7 HP) and #526/#527 (rem<=2/3 score+=9)."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_sim(
            db,
            p_idol_id=169,
            plan="sense",
            deck_ids=[937, 14, 14, 14, 14, 14],
            p_item_ids=[527],  # #527 飛翔の標+: rem<=3 afterStartOfTurn score+=9, fixedStamina-=1 (limit 3)
            total_turns=5,
            stamina=30,
            max_stamina=40,
            genki=20,
            buffs={"concentration": 5},
        )
        c937 = _place_hand(sim, [937])[0]
        assert not sim.can_play_card(c937), "#937 requires concentration >= 6"

        sim.buffs["concentration"] = 6
        assert sim.can_play_card(c937)
        sim.card_uses_remaining = 2  # Prevent play_card from auto-ending Turn 1
        stam_before = sim.stamina
        sim.play_card(0)
        assert sim.buffs["concentration"] == 13  # 6 + 7
        assert sim.stamina == stam_before + 7    # fixedStamina+=7 (cost paid from genki)
        assert c937 in sim.exhaust_pile

        # Turns 1 & 2: rem=5, 4 -> #527 must NOT fire yet
        assert sim.p_item_trigger_counts.get(527, 0) == 0
        sim.end_turn()  # Turn 2 (rem=4)
        assert sim.p_item_trigger_counts.get(527, 0) == 0
        # Turn 3 (rem=3), Turn 4 (rem=2), Turn 5 (rem=1): #527 fires 3 times with conc=13 -> (9+13)=22 each!
        # Note: skipping a turn without playing a card heals +2 HP (`turnSkipped`), so net HP change on Turn 3 is +2 - 1 = +1.
        sc_before = sim.score
        hp_before = sim.stamina
        sim.end_turn()  # Turn 3 (rem=3)
        assert sim.p_item_trigger_counts.get(527, 0) == 1
        assert sim.score - sc_before == 22
        assert sim.stamina == min(sim.max_stamina, hp_before + 2) - 1
        sim.end_turn()  # Turn 4 (rem=2)
        sim.end_turn()  # Turn 5 (rem=1)
        assert sim.p_item_trigger_counts.get(527, 0) == 3
        assert sim.score - sc_before == 66

        # Rust IR support check
        env = GakumasBattleEnv(sim.config, db=db)
        supported, reasons = check_rust_support(env)
        assert supported, f"#169 should be Rust-supported, got: {reasons}"


def test_pidol_170_rinami_shiori_sense_mechanics_hold_and_rust_support():
    """#170 [標] 姫崎 莉波: #528/#529 (conc>=8 -> +7/+9 conc), #938/#939 3rd 2x-conc hit & hold rule."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_sim(
            db,
            p_idol_id=170,
            plan="sense",
            deck_ids=[939, 14, 14, 14, 14, 14],
            p_item_ids=[529],  # #529 幸せの標+: startOfTurn conc>=8 -> conc+=9, fixedStamina-=1 (limit 1)
            total_turns=6,
            stamina=35,
            max_stamina=40,
            genki=20,
            buffs={"concentration": 7},
        )
        c939 = _place_hand(sim, [939])[0]
        assert sim.p_item_trigger_counts.get(529, 0) == 0
        # Below conc=10 on rem>=2 -> SenseBattleRules holds #939
        assert SENSE_RULES.should_hold_action(sim, card_cfg=c939.cfg) is True

        # Raise conc to 8 -> Turn 2 startOfTurn triggers #529 (+9 -> 17 conc, -1 HP; skipping T1 heals +2 -> net +1)
        sim.buffs["concentration"] = 8
        hp_before = sim.stamina
        sim.end_turn()
        assert sim.p_item_trigger_counts.get(529, 0) == 1
        assert sim.buffs["concentration"] == 17
        assert sim.stamina == min(sim.max_stamina, hp_before + 2) - 1

        c939 = _place_hand(sim, [939])[0]
        assert SENSE_RULES.should_hold_action(sim, card_cfg=c939.cfg) is False
        sc_before = sim.score
        sim.play_card(0)
        # Hit 1: 10 + 17 = 27; Hit 2: 10 + 17 = 27; Hit 3 (2x conc): 6 + 34 = 40 -> total = 94!
        assert sim.score - sc_before == 94, f"Expected 27+27+40=94, got {sim.score - sc_before}"

        env = GakumasBattleEnv(sim.config, db=db)
        supported, reasons = check_rust_support(env)
        assert supported, f"#170 should be Rust-supported, got: {reasons}"


def test_pidol_171_misuzu_kaisou_logic_mechanics_hold_and_rust_support():
    """#171 [海奏ララバイ] 秦谷 美鈴: #530/#531 2-active tutor, #940/#941 delay:3 4-turn genki*1.3 nuke & hold."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_sim(
            db,
            p_idol_id=171,
            plan="logic",
            deck_ids=[941, 88, 96, 14, 14, 14, 14],  # 88 & 96 are Active cards in draw pile
            p_item_ids=[531],  # #531 零れ落ちるメロディ+: 1st Active -> move 2 Actives to hand, +1 use, genki+=2
            total_turns=8,
            stamina=40,
            max_stamina=40,
            genki=20,
        )
        c941 = _place_hand(sim, [941])[0]
        # On Turn 1 (eff_rem=8 > 6): #941 must be held & NOT treated as a blind dominating free card
        assert LOGIC_RULES.should_hold_action(sim, card_cfg=c941.cfg) is True
        assert sim.is_safe_dominating_free_card(c941) is False

        # Advance to Turn 4 (eff_rem = 5): exact window where delay:3 lands on Turn 8 (final turn)!
        sim.end_turn()  # T2 (rem=7)
        sim.end_turn()  # T3 (rem=6)
        sim.end_turn()  # T4 (rem=5)
        c941 = _place_hand(sim, [941])[0]
        assert LOGIC_RULES.should_hold_action(sim, card_cfg=c941.cfg) is False

        uses_before = sim.card_uses_remaining
        sim.play_card(0)
        # #531 fired on 1st Active (#941): +1 use (#941) + 1 use (#531) - 1 spent = +1 net; 2 Actives (#88, #96) moved to hand!
        assert sim.p_item_trigger_counts.get(531, 0) == 1
        assert sim.card_uses_remaining == uses_before + 1
        hand_cids = {c.cfg.card_id for c in sim.hand}
        assert 88 in hand_cids and 96 in hand_cids

        # Turns 5, 6, 7: delay:3 has NOT fired yet
        sc_before = sim.score
        sim.end_turn()  # T5 (delay 3->2)
        sim.end_turn()  # T6 (delay 2->1)
        sim.end_turn()  # T7 (delay 1->0)
        assert sim.score == sc_before
        sim.genki = 100
        sim.end_turn()  # T8 (final turn, rem=1): delay:3 FIRES -> ceil(100 * 1.3) = 130!
        assert sim.score - sc_before == 130, f"Expected 130 from #941 delay:3 on T8, got {sim.score - sc_before}"

        env = GakumasBattleEnv(sim.config, db=db)
        supported, reasons = check_rust_support(env)
        assert supported, f"#171 should be Rust-supported, got: {reasons}"


def test_pidol_172_sumika_garakuta_anomaly_533_943_945_clone_and_agent_modal():
    """#172 [ガラクタロード] 紫雲 清夏: #533 full 6 effects, #945 +5 fpAdd, #943 2x 再演 + g.scoreTimes growth, clone & modal."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_sim(
            db,
            p_idol_id=172,
            plan="anomaly",
            deck_ids=[943, 945, 787, 551, 780, 449, 449],
            p_item_ids=[533],
            total_turns=8,
            stamina=40,
            max_stamina=40,
            genki=0,
        )
        # 1) Turn 1 startOfStage effects of #533: preservation, genki+10, noFullPowerTurns=2, poorConditionTurns=2, fpAdd(+5, 2T)
        assert sim.stance == "preservation"
        assert sim.genki == 10
        assert sim.buffs.get("noFullPowerTurns", 0) == 2
        assert sim.buffs.get("poorConditionTurns", 0) == 2
        assert any(amt == 5 and ttl == 2 for amt, ttl, _ in sim.timed_fp_charge_addition_buffs)

        # #943 must be held during slump / outside Full Power
        c943, c945 = _place_hand(sim, [943, 945])
        assert ANOMALY_RULES.should_hold_action(sim, card_cfg=c943.cfg) is True

        # Deep clone parity while noFullPowerTurns & timed_fp_charge_addition_buffs are active
        cloned = sim.clone()
        assert cloned.buffs.get("noFullPowerTurns") == 2
        assert cloned.timed_fp_charge_addition_buffs == sim.timed_fp_charge_addition_buffs

        # Play #945 on T1 -> fullPowerCharge += (1 + 5) = 6 + draw + +1 use!
        sim.play_card(sim.hand.index(c945))
        assert sim.buffs["fullPowerCharge"] == 6
        assert sim.cumulative_full_power_charge == 6

        # End Turn 1: #533 sibling at:endOfTurn holds up to 2 cards from deck/discard (e.g. #787 & #551)
        # AND Turn 2 #945 delayed at:turn adds ANOTHER (1 + 5) = 6 -> total 12 FP charge,
        # YET noFullPowerTurns (now 1) MUST block entering Full Power on Turn 2!
        sim.end_turn()
        assert len(sim.held_pile) == 2, f"Expected #533 T1 EOT to hold 2 cards, got {len(sim.held_pile)}"
        assert sim.buffs["fullPowerCharge"] == 12
        assert sim.buffs.get("noFullPowerTurns", 0) == 1
        assert sim.buffs.get("poorConditionTurns", 0) == 1
        assert sim.stance != "fullPower", "noFullPowerTurns must block Full Power entry on Turn 2"

        # End Turn 2: noFullPowerTurns & poorConditionTurns expire -> Turn 3 enters Full Power #1 cleanly!
        sim.end_turn()
        assert sim.buffs.get("noFullPowerTurns", 0) == 0
        assert sim.buffs.get("poorConditionTurns", 0) == 0
        assert sim.stance == "fullPower"
        assert sim.full_power_times == 1

        # Play #943 on Full Power #1 (cumFP=12, +5 enthusiasm from leaving preservation):
        # 1 hit = (ceil(12*1.2)=15 + 5) * 3.0 = 60; fullPowerTimes==1 so no growth yet
        c943 = _place_hand(sim, [943])[0]
        assert ANOMALY_RULES.should_hold_action(sim, card_cfg=c943.cfg) is False
        sc1 = sim.score
        sim.play_card(0)
        assert sim.score - sc1 == 60
        assert c943 in sim.exhaust_pile
        assert float(c943.growth.get("g.scoreTimes", 0.0)) == 0.0

        # Prepare Full Power #2 on Turn 4 -> #943 auto-replays free (Replay #1, 1 hit=45) AND grows g.scoreTimes += 1!
        sim.buffs["fullPowerCharge"] = 10
        sc2 = sim.score
        sim.end_turn()
        assert sim.stance == "fullPower" and sim.full_power_times == 2
        assert sim.score - sc2 == 45
        assert float(c943.growth.get("g.scoreTimes", 0.0)) == 1.0

        # Prepare Full Power #3 on Turn 5 -> #943 auto-replays free (Replay #2) with 2 HITS = 90, then grows g.scoreTimes -> 2.0!
        sim.buffs["fullPowerCharge"] = 10
        sc3 = sim.score
        sim.end_turn()
        assert sim.stance == "fullPower" and sim.full_power_times == 3
        assert sim.score - sc3 == 90, f"Expected 2 hits (90) on FP#3 replay, got {sim.score - sc3}"
        assert float(c943.growth.get("g.scoreTimes", 0.0)) == 2.0

        # Prepare Full Power #4 on Turn 6 -> limit:2 exhausted, #943 does NOT replay a 3rd time!
        sim.buffs["fullPowerCharge"] = 10
        sc4 = sim.score
        sim.end_turn()
        assert sim.stance == "fullPower" and sim.full_power_times == 4
        assert sim.score == sc4, "Expected #943 limit:2 exhausted on FP#4"

        # Verify skip_start_of_stage_stat_items=True STILL retains #533's T1 EOT 2-card hold
        sim_live = _make_sim(
            db,
            p_idol_id=172,
            plan="anomaly",
            deck_ids=[943, 945, 787, 551, 780, 449],
            p_item_ids=[533],
            total_turns=6,
            skip_start_of_stage_stat_items=True,
        )
        assert sim_live.stance == "none"  # startOfStage skipped in live mid-battle sync
        _place_hand(sim_live, [943, 945])
        sim_live.end_turn()
        assert len(sim_live.held_pile) == 2

        # Verify LocalHybridDecisionAgent handles #533 T1 EOT holdSelectedUpto(2) WITHOUT misapplying #753 scorer-only skip!
        agent = LocalHybridDecisionAgent(db=db)
        agent._last_battle_played_base_id = 944  # NOT 753!
        agent._active_battle_multi_select_max = 2
        bb = BoundingBox(xmin=10, ymin=10, xmax=50, ymax=50)
        obs_533 = ScreenObservation(scene_type="card_reward", scenario_id="hif_honsen", plan="anomaly", raw_text="◆保留へ移動 2枚まで")
        slot_cards = {0: (728, "輝くキミへ+"), 1: (945, "楽しさをみんなにも！+")}  # Non-scoring setup cards!
        focused = None
        committed: List[int] = []
        confirmed_533 = False
        skipped_533 = False
        for _ in range(12):
            pv_cid, pv_nm = slot_cards[focused] if focused is not None else (None, "")
            meta = {
                "move_target": "held",
                "move_source": "deck_or_discard",
                "max_select_count": 2,
                "selected_count": len(committed),
                "committed_slots": list(committed),
                "focused_slot": focused,
                "preview_card_id": pv_cid,
                "preview_card_name": pv_nm,
            }
            acts: List[LegalAction] = []
            if committed:
                acts.append(
                    LegalAction(
                        choice_id=0, action_type="pick_option", description="移動する", bbox=bb,
                        payload={"name": "移動する", "title": pv_nm, "card_id": pv_cid, **meta},
                    )
                )
            for s_i in range(2):
                acts.append(
                    LegalAction(
                        choice_id=s_i + 1, action_type="pick_option", description="preview", bbox=bb,
                        payload={"name": f"预览第{s_i + 1}张待选卡", "slot_idx": s_i, "is_selected": s_i in committed, **meta},
                    )
                )
            acts.append(
                LegalAction(
                    choice_id=9, action_type="pick_option", description="キャンセル", bbox=bb,
                    payload={"name": "キャンセル", "title": "キャンセル"},
                )
            )
            dec = agent._decide_card_reward(acts, obs_533, p_idol_id=172)
            if dec.choice_id == 9:
                skipped_533 = True
                break
            if dec.choice_id == 0:
                confirmed_533 = True
                break
            tapped = dec.choice_id - 1
            if focused == tapped and tapped not in committed:
                committed.append(tapped)
            else:
                focused = tapped
        assert not skipped_533, "#533 hold modal must NOT skip setup cards via #753 logic"
        assert confirmed_533 and len(committed) == 2


def test_pidol_173_ume_garakuta_sense_token_spawn_scaling_replay_and_rust_support():
    """#173 [ガラクタロード] 花海 佑芽: #534/#535 spawn #950, #948/#949 +3 GC, #950 scaling, #946/#947 3x 再演."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_sim(
            db,
            p_idol_id=173,
            plan="sense",
            deck_ids=[947, 949, 25, 25, 14, 14],  # #25 軽い足取り+ has goodConditionTurns effect
            p_item_ids=[535],
            total_turns=6,
            stamina=40,
            max_stamina=40,
            genki=30,
            buffs={"goodConditionTurns": 12, "concentration": 5},
        )
        c949, c25_a, c25_b = _place_hand(sim, [949, 25, 25])
        sim.card_uses_remaining = 5
        sim.play_card(sim.hand.index(c949))  # +1 use; installs +3 GC on next 5 #950 plays
        sim.play_card(sim.hand.index(c25_a))  # gc-card #1 (counter 0 -> 1)
        sim.play_card(sim.hand.index(c25_b))  # gc-card #2 (counter 1%2==1 -> #535 spawns #950 on top of draw_pile!)
        assert sim.p_item_trigger_counts.get(535, 0) == 1
        assert sim.draw_pile and sim.draw_pile[0].cfg.card_id == 950

        # Draw #950 from top of draw_pile (index 0) into hand; check hold rule when #949 is NOT in hand vs when #949 IS in hand
        c950 = sim.draw_pile.pop(0)
        sim.hand.append(c950)
        assert SENSE_RULES.should_hold_action(sim, card_cfg=c950.cfg) is False

        gc_before = sim.buffs["goodConditionTurns"]
        sc_before = sim.score
        sim.play_card(sim.hand.index(c950))
        # #950 costs conc 1 (5->4), #949 trigger adds +3 GC, score+=1 (with conc=4 & GC -> ceil((1+4)*1.5)=8; 2nd hit 0 -> 0)
        assert sim.buffs["concentration"] == 4
        assert sim.buffs["goodConditionTurns"] == gc_before + 3
        assert sim.score - sc_before == 8
        assert c950 in sim.exhaust_pile

        # Spawn a 2nd #950, upgrade it mid-battle in hand -> #951 皆さんを夢中に（輝）+ (+8 per removed #950 instead of +4!)
        sim.buffs["concentration"] = 5
        c950_2 = sim._new_instance(sim._get_card_config_cached(950))
        sim.hand.append(c950_2)
        sim._upgrade_hand_cards(random_limit=None)
        assert c950_2.cfg.card_id == 951
        assert c950_2.cfg.base_id == 950
        assert c950_2.cfg.limit_count == 1
        gc_before_951 = sim.buffs["goodConditionTurns"]
        sc_before_951 = sim.score
        sim.play_card(sim.hand.index(c950_2))
        # #951 costs conc 1 (5->4), triggers #949 (+3 GC), and with 1 removed #950 scores:
        # Hit 1: ceil((1 + 4) * 1.5) = 8; Hit 2: ceil((1*8 + 4) * 1.5) = ceil(18.0) = 18 -> total +26!
        assert sim.buffs["concentration"] == 4
        assert sim.buffs["goodConditionTurns"] == gc_before_951 + 3
        assert sim.score - sc_before_951 == 26, f"Expected 8 + 18 = 26 from upgraded #951, got {sim.score - sc_before_951}"
        assert c950_2 in sim.exhaust_pile

        # Play #947 once goodConditionTurns >= 20 -> gets +2 GC (counts BOTH removed #950 and #951!), enters exhaust_pile
        # Keep GC >= 25 so GC stays >= 20 across Turns 4, 5, 6 (free-use replays still check #947's `goodConditionTurns>=20` condition!)
        sim.buffs["goodConditionTurns"] = 25
        c947 = _place_hand(sim, [947])[0]
        sim.card_uses_remaining = 2  # Prevent play_card from auto-ending Turn 1
        sim.play_card(0)
        assert c947 in sim.exhaust_pile
        assert sim.buffs["goodConditionTurns"] == 27  # 25 + 2 removed baseId(950) (#950 + #951)
        assert sim.buffs["perfectConditionTurns"] == 2

        # Final 3 turns (rem=3, 2, 1): #947 auto-replays free 3 times!
        sim.end_turn()  # T2 (rem=5) - no replay
        sim.end_turn()  # T3 (rem=4) - no replay
        pc_t3 = sim.buffs["perfectConditionTurns"]
        conc_t3 = sim.buffs["concentration"]
        sim.end_turn()  # T4 (rem=3) -> Replay #1 (+2 perfectConditionTurns, +2 concentration)
        assert sim.buffs["perfectConditionTurns"] == max(0, pc_t3 - 1) + 2
        assert sim.buffs["concentration"] == conc_t3 + 2
        sim.end_turn()  # T5 (rem=2) -> Replay #2 (+2 concentration)
        assert sim.buffs["concentration"] == conc_t3 + 4
        sim.end_turn()  # T6 (rem=1) -> Replay #3 (+2 concentration)
        assert sim.buffs["concentration"] == conc_t3 + 6

        env = GakumasBattleEnv(sim.config, db=db)
        supported, reasons = check_rust_support(env)
        assert supported, f"#173 should be Rust-supported, got: {reasons}"


def test_pidol_174_kotone_garakuta_logic_double_955_replay_953_and_rust_support():
    """#174 [ガラクタロード] 藤田 ことね: #536/#537 doubles #954/#955 (+2 turns), #952/#953 every-2T mot>=12 再演."""
    with GakumasDB("gakumas_library.db") as db:
        sim = _make_sim(
            db,
            p_idol_id=174,
            plan="logic",
            deck_ids=[953, 955, 14, 14, 14, 14, 14],
            p_item_ids=[537],  # #537 夢中にさせる輝き+: startOfStage mot+=1; beforeCardUsed #954 -> doubleCardEffectCards+=1
            total_turns=6,
            stamina=30,
            max_stamina=40,
            genki=20,
            buffs={"motivation": 11},  # +1 from #537 -> 12
        )
        assert sim.buffs["motivation"] == 12

        # Play #955 -> doubled by #537 -> +2 turnsRemaining (6 -> 8), +4 motivation (12 -> 16), +2 uses, 2 draws!
        c953, c955 = _place_hand(sim, [953, 955])
        turns_before = sim.turns_remaining
        sim.play_card(sim.hand.index(c955))
        assert sim.p_item_trigger_counts.get(537, 0) >= 2  # startOfStage + beforeCardUsed
        assert sim.turns_remaining == turns_before + 2, f"Expected +2 turns from doubled #955, got {sim.turns_remaining - turns_before}"
        assert sim.buffs["motivation"] == 16
        assert len(sim.hand) == 3  # c953 + 2 drawn cards

        # Play #953 (cost 4 from genki, mot=16, 1.6x mot -> 4 + ceil(16*1.6)=4+26=30 genki, +2 fixed HP)
        hp_before = sim.stamina
        genki_before = sim.genki
        sim.play_card(sim.hand.index(c953))
        assert c953 in sim.exhaust_pile
        assert sim.stamina == hp_before + 2
        assert sim.genki == (genki_before - 4) + 30

        # Every 2 turns while mot>=12 (gakumas-engine pre-increment effectCounter%2==1 -> T3 & T5, limit:2!)
        g_t1 = sim.genki
        sim.end_turn()  # T2 (1 turn later): sees counter=0 -> no replay yet (counter 0->1)
        assert sim.genki == g_t1
        sim.end_turn()  # T3 (2 turns later): sees counter=1 (1%2==1) -> Replay #1 (+30 genki)!
        assert sim.genki == g_t1 + 30
        g_t3 = sim.genki
        sim.end_turn()  # T4 (3 turns later): sees counter=2 -> no replay (counter 2->3)
        assert sim.genki == g_t3
        sim.end_turn()  # T5 (4 turns later): sees counter=3 (3%2==1) -> Replay #2 (+30 genki)!
        assert sim.genki == g_t3 + 30
        g_t5 = sim.genki
        sim.end_turn()  # T6: no replay
        sim.end_turn()  # T7: limit:2 exhausted -> no 3rd replay
        assert sim.genki == g_t5

        env = GakumasBattleEnv(sim.config, db=db)
        supported, reasons = check_rust_support(env)
        assert supported, f"#174 should be Rust-supported, got: {reasons}"


def test_pidol_175_mao_garakuta_logic_539_giadd_957_replay_959_nuke_and_fallback():
    """#175 [ガラクタロード] 有村 麻央: #539 giAdd+1 (clone & EOT expiry), #957 5x 再演, #959 240% GI>=7 nuke."""
    with GakumasDB("gakumas_library.db") as db:
        # #21 意識の基本 (`genki+=1; motivation+=2`) + #124 幸せな時間 (`goodImpressionTurns+=6`)
        sim = _make_sim(
            db,
            p_idol_id=175,
            plan="logic",
            deck_ids=[957, 959, 21, 124, 124, 124, 14],
            p_item_ids=[539],
            total_turns=8,
            stamina=30,
            max_stamina=40,
            genki=30,
            buffs={"goodImpressionTurns": 10, "motivation": 5},
        )
        # 1) Play #957 (+2 direct mot -> mot count #1; enters exhaust_pile) & #959 (requires GI>=10, +1 use, installs GI>=7 nuke)
        c957, c959, c21, c124_a, c124_b = _place_hand(sim, [957, 959, 21, 124, 124])
        sim.card_uses_remaining = 6
        sim.play_card(sim.hand.index(c957))
        assert c957 in sim.exhaust_pile
        assert sim.p_item_trigger_counts.get(539, 0) == 0  # Only 1st direct mot increase
        sim.play_card(sim.hand.index(c959))
        assert c959 in sim.exhaust_pile

        # 2) Play #21 (`motivation+=2`) -> 2nd direct mot increase triggers #539!
        #    Grants giAdd(+1, 1T), +1 HP, +3 fixedGenki, motivation-=1!
        hp_before = sim.stamina
        mot_before = sim.buffs["motivation"]
        sim.play_card(sim.hand.index(c21))
        assert sim.p_item_trigger_counts.get(539, 0) == 1
        assert sim.stamina == hp_before + 1
        assert sim.buffs["motivation"] == mot_before + 2 - 1
        assert any(amt == 1 and ttl == 1 for amt, ttl, _ in sim.timed_gi_addition_buffs)

        # Deep clone parity preserves timed_gi_addition_buffs
        cloned = sim.clone()
        assert cloned.timed_gi_addition_buffs == sim.timed_gi_addition_buffs

        # 3) Play #124 (`goodImpressionTurns+=6`): +1 from #539 giAdd -> +7 delta!
        #    Crosses #959's `goodImpressionTurnsDelta >= 7` -> triggers score += ceil(17 * 2.4) = 41
        #    AND triggers #957 再演 (once per turn -> mot+=2, +30% GI effect buff)!
        sc_before = sim.score
        mot_pre_gi = sim.buffs["motivation"]
        sim.play_card(sim.hand.index(c124_a))
        assert sim.buffs["goodImpressionTurns"] == 17  # 10 + (6 + 1)
        assert sim.score - sc_before == 41, f"Expected ceil(17*2.4)=41 from #959 nuke, got {sim.score - sc_before}"
        assert sim.buffs["motivation"] == mot_pre_gi + 2, "Expected #957 再演 to grant +2 motivation"

        # Same-turn 2nd #124 must NOT re-trigger #957 (per-turn effectCounter(turn)==0 guard)
        mot_mid = sim.buffs["motivation"]
        sim.play_card(sim.hand.index(c124_b))
        assert sim.buffs["motivation"] == mot_mid

        # End Turn 1: fresh=True flips to False (lasts through Turn 2 per gakumas-engine timed buff semantics)
        sim.end_turn()
        assert sim.timed_gi_addition_buffs == [(1, 1, False)]
        # End Turn 2: #539's 1-turn giAdd expires & #957's per-turn counter resets!
        sim.end_turn()
        assert not sim.timed_gi_addition_buffs
        # Turn 3 without giAdd: playing #124 gives delta=6 (<7) -> #959 must NOT fire, while #957 Replay #2 DOES fire!
        # Furthermore, #957 Replay #2 grants +2 direct motivation (4th direct mot increase total!) -> triggers #539 a 2nd time (mot-=1, giAdd+1)!
        c124_c = _place_hand(sim, [124])[0]
        sim.card_uses_remaining = 2
        sc_t3 = sim.score
        mot_t3 = sim.buffs["motivation"]
        sim.play_card(0)
        assert sim.score == sc_t3, "#959 must NOT fire on delta=6 without #539 giAdd+1"
        assert sim.p_item_trigger_counts.get(539, 0) == 2
        assert sim.buffs["motivation"] == mot_t3 + 2 - 1  # +2 (#957 Replay #2) - 1 (#539 2nd trigger)
        assert any(amt == 1 and ttl == 1 for amt, ttl, _ in sim.timed_gi_addition_buffs)

        # Safe Rust IR fallback for #539 (setGoodImpressionTurnsAdditionBuff not yet in Rust bytecode)
        env = GakumasBattleEnv(sim.config, db=db)
        supported, reasons = check_rust_support(env)
        assert not supported
        assert any("setGoodImpressionTurnsAdditionBuff" in r for r in reasons)

    assert not Path("demo/state").exists()
