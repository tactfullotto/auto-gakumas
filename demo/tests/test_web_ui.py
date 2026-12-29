"""
Integration & API tests for the MFAAvalonia-style Gakumas Web UI server (demo/web/).
"""

from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

import pytest

from demo.app import build_arg_parser
from demo.web.server import create_web_server


@pytest.fixture(scope="module")
def web_server():
    httpd, manager = create_web_server(host="127.0.0.1", port=0, auto_preview=True)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        yield base_url, manager
    finally:
        manager.stop_all()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)


def _get_bytes(url: str):
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return resp.status, dict(resp.headers), resp.read()


def _post_json(url: str, payload: dict):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_app_parser_supports_ui_mode():
    parser = build_arg_parser()
    args = parser.parse_args(["--mode", "ui", "--ui-port", "9001"])
    assert args.mode == "ui"
    assert args.ui_port == 9001


def test_static_pages_served(web_server):
    base_url, _ = web_server

    status, headers, html = _get_bytes(f"{base_url}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    assert b"GakumasMAA" in html
    assert b"cfg-engine-mode" in html
    assert b"header-engine-pill" in html
    assert b"set-llm-" not in html
    assert b"API Key" not in html

    status_css, _, css = _get_bytes(f"{base_url}/static/styles.css")
    assert status_css == 200
    assert b"color-scheme" in css

    status_js, _, js = _get_bytes(f"{base_url}/static/app.js")
    assert status_js == 200
    assert b"/api/state" in js
    assert b"/api/test-engine" in js


def test_initial_state_and_png_frame(web_server):
    base_url, _ = web_server

    status, _, raw = _get_bytes(f"{base_url}/api/state")
    assert status == 200
    data = json.loads(raw.decode("utf-8"))
    assert data["active_id"] == "default"
    assert len(data["instances"]) >= 3
    active = data["active"]
    assert active["observation"] is not None
    assert "est_tokens" not in active
    assert "一、剧本流程" in active["prompt_text"]
    assert "scenario_roadmap" in active
    assert len(active["scenario_roadmap"]["weeks"]) == 13
    assert active["config"]["offline_only"] is True
    assert active["config"]["engine_mode"] == "heuristic"
    assert "llm_api_key" not in active["config"]
    assert "llm_mode" not in active["config"]

    sc_status, _, sc_raw = _get_bytes(f"{base_url}/api/scenarios")
    assert sc_status == 200
    sc_catalog = json.loads(sc_raw.decode("utf-8"))
    assert "hajime_regular" in sc_catalog
    assert sc_catalog["hajime_regular"]["total_weeks"] == 13

    f_status, f_headers, f_bytes = _get_bytes(f"{base_url}/api/frame?instance_id=default")
    assert f_status == 200
    assert f_headers.get("Content-Type") == "image/png"
    assert f_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_library_endpoints_and_asset_guard(web_server):
    base_url, _ = web_server

    status, _, raw_cards = _get_bytes(f"{base_url}/api/library/cards?plan=sense&limit=5")
    assert status == 200
    cards_data = json.loads(raw_cards.decode("utf-8"))
    assert cards_data["total"] > 0
    assert len(cards_data["items"]) <= 5

    first_icon = next((c["icon_url"] for c in cards_data["items"] if c.get("icon_url")), None)
    assert first_icon is not None
    icon_status, icon_headers, icon_bytes = _get_bytes(f"{base_url}{first_icon}")
    assert icon_status == 200
    assert "image/" in icon_headers.get("Content-Type", "")
    assert len(icon_bytes) > 100

    d_status, _, raw_drinks = _get_bytes(f"{base_url}/api/library/drinks?plan=logic&limit=5")
    assert d_status == 200
    drinks_data = json.loads(raw_drinks.decode("utf-8"))
    assert drinks_data["total"] > 0

    for blocked in (
        "/assets/manifest.json",
        "/assets/../manifest.json",
        "/assets/cards/../../demo/schemas.py",
        "/static/../server.py",
    ):
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _get_bytes(f"{base_url}{blocked}")
        assert exc_info.value.code in (403, 404)


def test_scenario_injection_offline_step_and_loop(web_server):
    base_url, _ = web_server

    # Create a dedicated instance for test mutations so default stays predictable
    c_status, created = _post_json(f"{base_url}/api/instance/create", {"name": "TestRunner", "plan": "logic"})
    assert c_status == 200
    assert created["ok"] is True
    inst_id = created["id"]

    # Configure local heuristic engine + zero delay + verify /api/test-engine and removed /api/test-llm
    cfg_status, cfg_res = _post_json(
        f"{base_url}/api/config",
        {
            "instance_id": inst_id,
            "engine_mode": "heuristic",
            "steps": 2,
            "delay": 0.0,
        },
    )
    assert cfg_status == 200
    assert cfg_res["ok"] is True

    eng_status, eng_res = _post_json(f"{base_url}/api/test-engine", {"instance_id": inst_id})
    assert eng_status == 200
    assert eng_res["ok"] is True
    assert eng_res["engine_mode"] == "heuristic"
    assert eng_res["source"] in ("rule_skip", "fallback")

    with pytest.raises(urllib.error.HTTPError) as exc_removed:
        _post_json(f"{base_url}/api/test-llm", {"instance_id": inst_id})
    assert exc_removed.value.code == 404

    # Inject a custom battle scenario
    sc_status, sc_res = _post_json(
        f"{base_url}/api/scenario",
        {
            "instance_id": inst_id,
            "plan": "logic",
            "scenario_preset": "battle_turn",
            "battle_overrides": {"stamina": 19, "genki": 5, "score": 880},
        },
    )
    assert sc_status == 200
    assert sc_res["scene_type"] == "battle_turn"

    # Execute 1 decision step offline
    st_status, st_res = _post_json(f"{base_url}/api/step", {"instance_id": inst_id})
    assert st_status == 200
    assert st_res["ok"] is True
    assert st_res["source"] in ("rule_skip", "fallback")
    assert "LLM异常" not in st_res["reason"]
    assert st_res["step"] == 1

    # Start and stop background loop cleanly
    loop_status, loop_res = _post_json(f"{base_url}/api/start", {"instance_id": inst_id})
    assert loop_status == 200
    assert loop_res["ok"] is True

    deadline = time.time() + 4.0
    while time.time() < deadline:
        _, _, raw_s = _get_bytes(f"{base_url}/api/state")
        s = json.loads(raw_s.decode("utf-8"))
        if not s["active"]["running"] and s["active"]["step_count"] >= 2:
            break
        time.sleep(0.05)

    _, _, raw_s = _get_bytes(f"{base_url}/api/state")
    final_s = json.loads(raw_s.decode("utf-8"))
    assert final_s["active"]["id"] == inst_id
    assert final_s["active"]["step_count"] >= 2
    assert len(final_s["active"]["logs"]) >= 2

    # Switch back to default instance
    _post_json(f"{base_url}/api/instance/select", {"instance_id": "default"})


def test_config_validation_and_sequence_progression(web_server):
    base_url, _ = web_server

    # Invalid enums must return HTTP 400 and leave config untouched
    for bad_payload in (
        {"plan": "invalid_plan"},
        {"mode": "invalid_mode"},
        {"scenario_preset": "invalid_preset"},
        {"engine_mode": "invalid_engine"},
    ):
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _post_json(f"{base_url}/api/config", bad_payload)
        assert exc_info.value.code == 400

    # Non-numeric limit on library endpoint returns HTTP 400
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _get_bytes(f"{base_url}/api/library/cards?limit=abc")
    assert exc_info.value.code == 400

    # Sequence preset walks produce_schedule -> card_reward -> shop -> popup -> battle_turn
    _post_json(f"{base_url}/api/config", {"engine_mode": "heuristic", "auto_progress": True})
    sc_status, sc_res = _post_json(f"{base_url}/api/scenario", {"scenario_preset": "sequence", "plan": "sense"})
    assert sc_status == 200
    assert sc_res["scene_type"] == "produce_schedule"

    expected_scenes = ["produce_schedule", "card_reward", "shop", "popup"]
    observed_scenes = []
    for _ in expected_scenes:
        _post_json(f"{base_url}/api/step", {})
        _, _, raw_s = _get_bytes(f"{base_url}/api/state")
        s = json.loads(raw_s.decode("utf-8"))
        observed_scenes.append(s["active"]["observation"]["scene_type"])
    assert observed_scenes == expected_scenes

    # Refresh all mock instances
    p_status, p_res = _post_json(f"{base_url}/api/preview", {"all": True})
    assert p_status == 200
    assert p_res["ok"] is True
    assert "default" in p_res["refreshed"]


def test_hif_catalog_and_idol_selection(web_server):
    base_url, _ = web_server

    # Static JS workbench asset served cleanly
    js_status, _, js_bytes = _get_bytes(f"{base_url}/static/hif_workbench.js")
    assert js_status == 200
    assert b"/api/hif/catalog" in js_bytes

    # H.I.F catalog exposes 3 professions, 175 P-Idols, P-items, and memory catalog
    c_status, _, c_raw = _get_bytes(f"{base_url}/api/hif/catalog")
    assert c_status == 200
    cat = json.loads(c_raw.decode("utf-8"))
    assert set(cat["plans"].keys()) == {"sense", "logic", "anomaly"}
    assert len(cat["p_idols"]) == 175
    assert any(p["icon_url"] for p in cat["p_idols"])
    assert len(cat["p_items"]) >= 8
    mem_cat = cat["memory_catalog"]
    assert "logic" in mem_cat["plans"]
    assert len(mem_cat["plans"]["logic"]["extra_use_draw_1"]) > 5

    # Default PNG placeholder served on /api/hif/frame
    f_status, f_headers, f_bytes = _get_bytes(f"{base_url}/api/hif/frame")
    assert f_status == 200
    assert f_headers.get("Content-Type") == "image/png"
    assert f_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    # Select Misuzu (#163 logic) and auto-seed signature cards + unique P-item
    s_status, s_res = _post_json(
        f"{base_url}/api/hif/select-idol",
        {"plan": "logic", "p_idol_id": 163, "auto_seed_signature": True},
    )
    assert s_status == 200
    assert s_res["ok"] is True
    st = s_res["state"]
    assert st["selected_plan"] == "logic"
    assert st["selected_p_idol_id"] == 163
    assert any(cid in st["deck_ids"] for cid in (919, 920, 921, 922))
    assert any(it.get("item_id") == 508 and it.get("upgrade_pair_id") == 509 for it in st["p_items"])

    # Switch to Sense idol (#158 Agitato 葛城リーリヤ)
    s2_status, s2_res = _post_json(
        f"{base_url}/api/hif/select-idol",
        {"plan": "sense", "p_idol_id": 158, "auto_seed_signature": True},
    )
    assert s2_status == 200
    assert s2_res["state"]["selected_plan"] == "sense"
    assert 884 in s2_res["state"]["deck_ids"] or 883 in s2_res["state"]["deck_ids"]


def test_hif_manual_loadout_memories_and_preferences_roundtrip(web_server):
    base_url, _ = web_server

    # Update run config + manual loadout mode
    cfg_st, cfg_res = _post_json(
        f"{base_url}/api/hif/config",
        {
            "loadout_mode": "manual",
            "adb_host": "127.0.0.1",
            "adb_port": 16384,
            "scenario_id": "hif_honsen",
            "max_steps": 300,
        },
    )
    assert cfg_st == 200
    assert cfg_res["state"]["loadout_mode"] == "manual"
    assert cfg_res["state"]["run_config"]["adb_port"] == 16384

    # Save manual skill cards, P-items, stats
    lo_st, lo_res = _post_json(
        f"{base_url}/api/hif/loadout",
        {
            "deck_ids": [920, 922, 137, 299],
            "idol_stats": {"vocal": 2550, "dance": 1300, "visual": 2050},
            "p_items": [
                {
                    "item_id": 509,
                    "name": "星々を統べる輝き+",
                    "canonical_name": "星々を統べる輝き+",
                    "mode": "stage",
                    "source_type": "pIdol",
                    "rarity": "SSR",
                }
            ],
        },
    )
    assert lo_st == 200
    assert lo_res["state"]["deck_ids"] == [920, 922, 137, 299]
    assert lo_res["state"]["idol_stats"]["vocal"] == 2550

    # Save manual H.I.F card hooks + 4 memory slots
    mem_st, mem_res = _post_json(
        f"{base_url}/api/hif/memories",
        {
            "card_memory_hooks": {
                "299": {"free_extra_use_first_play": True, "extra_use_limit": 2, "draw_on_play": 1}
            },
            "memory_slots": [
                {
                    "slot": 1,
                    "label": "メモリー #1",
                    "owner_name": "美鈴 S+ メモリー",
                    "passives": [
                        {"key": "start_good_impression", "label": "試験開始時 好印象+X", "value": 4},
                    ],
                },
                {"slot": 2, "label": "メモリー #2", "owner_name": "", "passives": []},
                {"slot": 3, "label": "メモリー #3", "owner_name": "", "passives": []},
                {"slot": 4, "label": "メモリー #4", "owner_name": "", "passives": []},
            ],
        },
    )
    assert mem_st == 200
    assert mem_res["state"]["card_memory_hooks"]["299"]["extra_use_limit"] == 2
    assert mem_res["state"]["card_memory_hooks"]["299"]["draw_on_play"] == 1
    assert mem_res["state"]["memory_passives"][0]["key"] == "start_good_impression"

    # Save preferences (prioritize #171, avoid #152, ban #19 + #2, prefer #25)
    pref_st, pref_res = _post_json(
        f"{base_url}/api/hif/preferences",
        {
            "priority_card_ids": [171],
            "keep_card_ids": [922],
            "avoid_card_ids": [152],
            "card_score_overrides": {"299": 750},
            "preferred_drink_ids": [25],
            "banned_drink_ids": [19, 2],
            "spend_all_final_shop": True,
            "reroll_early_non_exhaust_mental": False,
        },
    )
    assert pref_st == 200
    prefs = pref_res["state"]["preferences"]
    assert prefs["priority_card_ids"] == [171]
    assert prefs["banned_drink_ids"] == [19, 2]
    assert prefs["reroll_early_non_exhaust_mental"] is False

    # Export JSON and re-import via {data}
    ex_st, _, ex_raw = _get_bytes(f"{base_url}/api/hif/export-library")
    assert ex_st == 200
    exported = json.loads(ex_raw.decode("utf-8"))
    assert exported["deck_ids"] == [920, 922, 137, 299]
    assert exported["preferences"]["preferred_drink_ids"] == [25]

    imp_st, imp_res = _post_json(f"{base_url}/api/hif/import-library", {"data": exported})
    assert imp_st == 200
    assert imp_res["state"]["deck_ids"] == [920, 922, 137, 299]
    assert len(imp_res["state"]["memory_passives"]) == 1

    # Regression: importing JSON where memory_slots has passives (+6 好調/+6 集中) and stale memory_passives: []
    # must preserve slot-derived passives rather than overwriting them with [].
    stale_payload = dict(exported)
    stale_payload["memory_slots"] = [
        {
            "slot": 1,
            "label": "メモリー #1",
            "owner_name": "好调+6",
            "passives": [
                {"key": "start_good_condition", "label": "試験開始時 好調+Xターン", "value": 6},
            ],
        },
        {
            "slot": 2,
            "label": "メモリー #2",
            "owner_name": "集中+6",
            "passives": [
                {"key": "start_concentration", "label": "試験開始時 集中+X", "value": 6},
            ],
        },
        {"slot": 3, "label": "メモリー #3", "owner_name": "", "passives": []},
        {"slot": 4, "label": "メモリー #4", "owner_name": "", "passives": []},
    ]
    stale_payload["memory_passives"] = []
    imp2_st, imp2_res = _post_json(f"{base_url}/api/hif/import-library", {"data": stale_payload})
    assert imp2_st == 200
    assert [
        (p["key"], p["value"]) for p in imp2_res["state"]["memory_passives"]
    ] == [("start_good_condition", 6), ("start_concentration", 6)]

    # Standalone memory_passives with empty slot passives should mirror into slot 1 for editing
    standalone_payload = dict(exported)
    standalone_payload["memory_slots"] = [
        {"slot": idx, "label": f"メモリー #{idx}", "owner_name": "", "passives": []}
        for idx in range(1, 5)
    ]
    standalone_payload["memory_passives"] = [
        {"key": "start_good_condition", "label": "試験開始時 好調+Xターン", "value": 6},
        {"key": "start_concentration", "label": "試験開始時 集中+X", "value": 6},
    ]
    imp3_st, imp3_res = _post_json(f"{base_url}/api/hif/import-library", {"data": standalone_payload})
    assert imp3_st == 200
    assert len(imp3_res["state"]["memory_passives"]) == 2
    assert len(imp3_res["state"]["memory_slots"][0]["passives"]) == 2

    # Security: path traversal in import filename must return HTTP 400/403
    for bad_name in ("../manifest.json", "demo/schemas.py", "..\\gakumas_library.db"):
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _post_json(f"{base_url}/api/hif/import-library", {"filename": bad_name})
        assert exc_info.value.code in (400, 403)


def test_full_library_card_pool_and_card_customizations_roundtrip(web_server):
    base_url, _ = web_server

    # 1. Full plan card pool without truncation (#299 オトメゴコロ+ must be returned when browsing logic)
    st_logic, _, raw_logic = _get_bytes(f"{base_url}/api/library/cards?plan=logic&limit=1000")
    assert st_logic == 200
    logic_data = json.loads(raw_logic.decode("utf-8"))
    assert logic_data["total"] >= 380
    assert len(logic_data["items"]) == logic_data["total"]
    card_299 = next((c for c in logic_data["items"] if c["id"] == 299), None)
    assert card_299 is not None
    assert "オトメゴコロ" in card_299["name"]
    assert card_299["available_customization_ids"] == [34, 80]

    # Full cross-plan library explorer query
    st_all, _, raw_all = _get_bytes(f"{base_url}/api/library/cards?plan=all&limit=1200")
    assert st_all == 200
    all_data = json.loads(raw_all.decode("utf-8"))
    assert all_data["total"] >= 900
    assert len(all_data["items"]) == all_data["total"]

    # 2. Catalog exposes all 111 official customizations
    st_cat, _, raw_cat = _get_bytes(f"{base_url}/api/hif/catalog")
    assert st_cat == 200
    cat = json.loads(raw_cat.decode("utf-8"))
    cust_cat = cat.get("customizations") or {}
    assert len(cust_cat) == 111
    assert cust_cat["36"]["force_initial_hand"] is True
    assert cust_cat["55"]["max_level"] == 2

    # 3. Save per-card official customizations + generic modifiers & roundtrip via export/import
    lo_st, lo_res = _post_json(
        f"{base_url}/api/hif/loadout",
        {
            "deck_ids": [127, 299, 920],
            "card_customizations": {
                "127": {"levels": {"36": 1, "55": 2}},
                "299": {"levels": {"34": 1, "80": 1}, "modifiers": {"score_delta": 15}},
                "920": {"modifiers": {"force_initial_hand": True, "good_impression_delta": 3}},
            },
        },
    )
    assert lo_st == 200
    saved_custs = lo_res["state"]["card_customizations"]
    assert saved_custs["127"]["levels"] == {"36": 1, "55": 2}
    assert saved_custs["299"]["levels"] == {"34": 1, "80": 1}
    assert saved_custs["299"]["modifiers"]["score_delta"] == 15
    assert saved_custs["920"]["modifiers"]["force_initial_hand"] is True

    deck_127 = next(c for c in lo_res["state"]["deck_cards"] if c["card_id"] == 127)
    assert deck_127["available_customization_ids"] == [36, 29, 55]
    assert deck_127["customizations"]["levels"] == {"36": 1, "55": 2}

    ex_st, _, ex_raw = _get_bytes(f"{base_url}/api/hif/export-library")
    assert ex_st == 200
    exported = json.loads(ex_raw.decode("utf-8"))
    assert exported["card_customizations"]["299"]["modifiers"]["score_delta"] == 15

    # Clear then re-import
    _post_json(f"{base_url}/api/hif/loadout", {"card_customizations": {}})
    imp_st, imp_res = _post_json(f"{base_url}/api/hif/import-library", {"data": exported})
    assert imp_st == 200
    assert imp_res["state"]["card_customizations"]["127"]["levels"] == {"36": 1, "55": 2}
    assert imp_res["state"]["card_customizations"]["299"]["modifiers"]["score_delta"] == 15

    # 4. Selecting 莉波 (#139) seeds Vi > Da > Vo default stats; selecting 美鈴 (#163) seeds Vo > Vi > Da
    rin_st, rin_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 139, "auto_seed_signature": True})
    assert rin_st == 200
    r_stats = rin_res["state"]["idol_stats"]
    assert r_stats["visual"] > r_stats["dance"] > r_stats["vocal"]

    mis_st, mis_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 163, "auto_seed_signature": True})
    assert mis_st == 200
    m_stats = mis_res["state"]["idol_stats"]
    assert m_stats["vocal"] > m_stats["visual"] > m_stats["dance"]

    # 5. Selecting #136 花海佑芽 seeds unupgraded 夢を創るステッキ (9136, 110%) by default,
    #    with 91361 (夢を創るステッキ+, 130%) paired in catalog for manual UI toggle
    cat_st, _, cat_raw = _get_bytes(f"{base_url}/api/hif/catalog")
    assert cat_st == 200
    p_items_cat = {int(it["item_id"]): it for it in json.loads(cat_raw.decode("utf-8"))["p_items"]}
    assert 9136 in p_items_cat and 91361 in p_items_cat
    assert p_items_cat[9136]["upgrade_pair_id"] == 91361 and p_items_cat[9136]["upgraded"] is False
    assert p_items_cat[91361]["upgrade_pair_id"] == 9136 and p_items_cat[91361]["upgraded"] is True

    ume_st, ume_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 136, "auto_seed_signature": True})
    assert ume_st == 200
    u_items = ume_res["state"]["p_items"]
    assert len(u_items) >= 1 and int(u_items[0]["item_id"]) == 9136
    assert u_items[0]["canonical_name"] == "夢を創るステッキ"
    assert u_items[0].get("upgrade_pair_id") == 91361
    # Verify loadout save accepts manual switch to 91361 (夢を創るステッキ+) and preserves pair fields
    sw_st, sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[91361]]})
    assert sw_st == 200
    assert int(sw_res["state"]["p_items"][0]["item_id"]) == 91361
    assert sw_res["state"]["p_items"][0]["canonical_name"] == "夢を創るステッキ+"
    assert sw_res["state"]["p_items"][0].get("upgraded") is True

    # 6. Selecting #141 [ガラクタロード] 葛城リーリヤ seeds Vi > Da > Vo stats, #820 & #822 signature cards,
    #    and un-upgraded 強い意志の輝き (445) paired with 強い意志の輝き+ (446) in catalog for manual toggle
    assert 445 in p_items_cat and 446 in p_items_cat
    assert p_items_cat[445]["upgrade_pair_id"] == 446 and p_items_cat[445]["upgraded"] is False
    assert p_items_cat[446]["upgrade_pair_id"] == 445 and p_items_cat[446]["upgraded"] is True

    lil_st, lil_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 141, "auto_seed_signature": True})
    assert lil_st == 200
    l_stats = lil_res["state"]["idol_stats"]
    assert l_stats["visual"] > l_stats["dance"] > l_stats["vocal"]
    l_deck = set(int(c) for c in lil_res["state"]["deck_ids"])
    assert {820, 822}.issubset(l_deck)
    l_items = lil_res["state"]["p_items"]
    assert len(l_items) >= 1 and int(l_items[0]["item_id"]) == 445
    assert l_items[0]["canonical_name"] == "強い意志の輝き"
    assert l_items[0].get("upgrade_pair_id") == 446

    l_sw_st, l_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[446]]})
    assert l_sw_st == 200
    assert int(l_sw_res["state"]["p_items"][0]["item_id"]) == 446
    assert l_sw_res["state"]["p_items"][0]["canonical_name"] == "強い意志の輝き+"
    assert l_sw_res["state"]["p_items"][0].get("upgraded") is True

    # 7. Selecting #138 [ガラクタロード] 月村手毬 seeds Vo > Da > Vi stats, #808 & #810 signature cards,
    #    and un-upgraded 太陽を超える輝き (422) paired with 太陽を超える輝き+ (423) in catalog for manual toggle
    assert 422 in p_items_cat and 423 in p_items_cat
    assert p_items_cat[422]["upgrade_pair_id"] == 423 and p_items_cat[422]["upgraded"] is False
    assert p_items_cat[423]["upgrade_pair_id"] == 422 and p_items_cat[423]["upgraded"] is True

    tem_st, tem_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 138, "auto_seed_signature": True})
    assert tem_st == 200
    t_stats = tem_res["state"]["idol_stats"]
    assert t_stats["vocal"] > t_stats["dance"] > t_stats["visual"]
    t_deck = set(int(c) for c in tem_res["state"]["deck_ids"])
    assert {808, 810}.issubset(t_deck)
    t_items = tem_res["state"]["p_items"]
    assert len(t_items) >= 1 and int(t_items[0]["item_id"]) == 422
    assert t_items[0]["canonical_name"] == "太陽を超える輝き"
    assert t_items[0].get("upgrade_pair_id") == 423

    t_sw_st, t_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[423]]})
    assert t_sw_st == 200
    assert int(t_sw_res["state"]["p_items"][0]["item_id"]) == 423
    assert t_sw_res["state"]["p_items"][0]["canonical_name"] == "太陽を超える輝き+"
    assert t_sw_res["state"]["p_items"][0].get("upgraded") is True

    # 8. Selecting #155 [ガラクタロード] 十王星南 seeds Vi > Vo > Da stats, #872 & #874 signature cards,
    #    and un-upgraded 頂点の輝き (485) paired with 頂点の輝き+ (486) in catalog for manual toggle
    assert 485 in p_items_cat and 486 in p_items_cat
    assert p_items_cat[485]["upgrade_pair_id"] == 486 and p_items_cat[485]["upgraded"] is False
    assert p_items_cat[486]["upgrade_pair_id"] == 485 and p_items_cat[486]["upgraded"] is True

    sena2_st, sena2_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 155, "auto_seed_signature": True})
    assert sena2_st == 200
    s2_stats = sena2_res["state"]["idol_stats"]
    assert s2_stats["visual"] > s2_stats["vocal"] > s2_stats["dance"]
    s2_deck = set(int(c) for c in sena2_res["state"]["deck_ids"])
    assert {872, 874}.issubset(s2_deck)
    s2_items = sena2_res["state"]["p_items"]
    assert len(s2_items) >= 1 and int(s2_items[0]["item_id"]) == 485
    assert s2_items[0]["canonical_name"] == "頂点の輝き"
    assert s2_items[0].get("upgrade_pair_id") == 486

    s2_sw_st, s2_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[486]]})
    assert s2_sw_st == 200
    assert int(s2_sw_res["state"]["p_items"][0]["item_id"]) == 486
    assert s2_sw_res["state"]["p_items"][0]["canonical_name"] == "頂点の輝き+"
    assert s2_sw_res["state"]["p_items"][0].get("upgraded") is True

    # 9. Selecting #146 [GO MY WAY!!] 花海佑芽 seeds Da > Vo > Vi stats, #846 signature card,
    #    and un-upgraded アイドル博士の必需品 (459) paired with アイドル博士の必需品+ (460) in catalog for manual toggle
    assert 459 in p_items_cat and 460 in p_items_cat
    assert p_items_cat[459]["upgrade_pair_id"] == 460 and p_items_cat[459]["upgraded"] is False
    assert p_items_cat[460]["upgrade_pair_id"] == 459 and p_items_cat[460]["upgraded"] is True

    ume2_st, ume2_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 146, "auto_seed_signature": True})
    assert ume2_st == 200
    u2_stats = ume2_res["state"]["idol_stats"]
    assert u2_stats["dance"] > u2_stats["vocal"] > u2_stats["visual"]
    u2_deck = set(int(c) for c in ume2_res["state"]["deck_ids"])
    assert 846 in u2_deck
    u2_items = ume2_res["state"]["p_items"]
    assert len(u2_items) >= 1 and int(u2_items[0]["item_id"]) == 459
    assert u2_items[0]["canonical_name"] == "アイドル博士の必需品"
    assert u2_items[0].get("upgrade_pair_id") == 460

    u2_sw_st, u2_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[460]]})
    assert u2_sw_st == 200
    assert int(u2_sw_res["state"]["p_items"][0]["item_id"]) == 460
    assert u2_sw_res["state"]["p_items"][0]["canonical_name"] == "アイドル博士の必需品+"
    assert u2_sw_res["state"]["p_items"][0].get("upgraded") is True

    # 10. Selecting #125 [みちなるひろがる] 篠澤広 seeds Vo > Da > Vi stats, #742 signature card,
    #     and un-upgraded みちなるシグナル (386) paired with みちなるシグナル+ (387) in catalog for manual toggle
    assert 386 in p_items_cat and 387 in p_items_cat
    assert p_items_cat[386]["upgrade_pair_id"] == 387 and p_items_cat[386]["upgraded"] is False
    assert p_items_cat[387]["upgrade_pair_id"] == 386 and p_items_cat[387]["upgraded"] is True

    hiro_st, hiro_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 125, "auto_seed_signature": True})
    assert hiro_st == 200
    h_stats = hiro_res["state"]["idol_stats"]
    assert h_stats["vocal"] > h_stats["dance"] > h_stats["visual"]
    h_deck = set(int(c) for c in hiro_res["state"]["deck_ids"])
    assert 742 in h_deck
    h_items = hiro_res["state"]["p_items"]
    assert len(h_items) >= 1 and int(h_items[0]["item_id"]) == 386
    assert h_items[0]["canonical_name"] == "みちなるシグナル"
    assert h_items[0].get("upgrade_pair_id") == 387

    h_sw_st, h_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[387]]})
    assert h_sw_st == 200
    assert int(h_sw_res["state"]["p_items"][0]["item_id"]) == 387
    assert h_sw_res["state"]["p_items"][0]["canonical_name"] == "みちなるシグナル+"
    assert h_sw_res["state"]["p_items"][0].get("upgraded") is True

    # 11. Selecting new Sense P-Idols #164/#165/#166 (氷渡 香名江: Vi > Vo > Da) & #167 (雨夜 燕: Da > Vo > Vi)
    #     and toggling their P-item upgrade pairs (#512<->#513, #514<->#515, #518<->#519, #520<->#521)
    for base_iid, plus_iid, pid, expected_sig, is_kanae in (
        (512, 513, 164, 924, True),
        (514, 515, 165, 926, True),
        (518, 519, 166, 928, True),
        (520, 521, 167, 930, False),
    ):
        assert base_iid in p_items_cat and plus_iid in p_items_cat
        assert p_items_cat[base_iid]["upgrade_pair_id"] == plus_iid and p_items_cat[base_iid]["upgraded"] is False
        assert p_items_cat[plus_iid]["upgrade_pair_id"] == base_iid and p_items_cat[plus_iid]["upgraded"] is True

        st_s, res_s = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": pid, "auto_seed_signature": True})
        assert st_s == 200
        s_stats = res_s["state"]["idol_stats"]
        if is_kanae:
            assert s_stats["visual"] > s_stats["vocal"] > s_stats["dance"]
        else:
            assert s_stats["dance"] > s_stats["vocal"] > s_stats["visual"]
        assert expected_sig in {int(c) for c in res_s["state"]["deck_ids"]}
        assert int(res_s["state"]["p_items"][0]["item_id"]) == base_iid

        sw_st, sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[plus_iid]]})
        assert sw_st == 200
        assert int(sw_res["state"]["p_items"][0]["item_id"]) == plus_iid
        assert sw_res["state"]["p_items"][0].get("upgraded") is True

    # 12. Selecting #140 [ガラクタロード] 篠澤 広 seeds Vo > Da > Vi stats, #816 & #818 signature cards,
    #     and un-upgraded すべてを賭けた輝き (442) paired with すべてを賭けた輝き+ (443) in catalog for manual toggle
    assert 442 in p_items_cat and 443 in p_items_cat
    assert p_items_cat[442]["upgrade_pair_id"] == 443 and p_items_cat[442]["upgraded"] is False
    assert p_items_cat[443]["upgrade_pair_id"] == 442 and p_items_cat[443]["upgraded"] is True

    h140_st, h140_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 140, "auto_seed_signature": True})
    assert h140_st == 200
    h140_stats = h140_res["state"]["idol_stats"]
    assert h140_stats["vocal"] > h140_stats["dance"] > h140_stats["visual"]
    h140_deck = set(int(c) for c in h140_res["state"]["deck_ids"])
    assert {816, 818}.issubset(h140_deck)
    h140_items = h140_res["state"]["p_items"]
    assert len(h140_items) >= 1 and int(h140_items[0]["item_id"]) == 442
    assert h140_items[0]["canonical_name"] == "すべてを賭けた輝き"
    assert h140_items[0].get("upgrade_pair_id") == 443

    h140_sw_st, h140_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[443]]})
    assert h140_sw_st == 200
    assert int(h140_sw_res["state"]["p_items"][0]["item_id"]) == 443
    assert h140_sw_res["state"]["p_items"][0]["canonical_name"] == "すべてを賭けた輝き+"
    assert h140_sw_res["state"]["p_items"][0].get("upgraded") is True

    # 13. Selecting #151 [「ねえ、言っちゃうよ。」] 秦谷 美鈴 seeds Vo > Vi > Da stats, #862 signature card,
    #     and un-upgraded 夏の足音 (475) paired with 夏の足音+ (476) in catalog for manual toggle
    assert 475 in p_items_cat and 476 in p_items_cat
    assert p_items_cat[475]["upgrade_pair_id"] == 476 and p_items_cat[475]["upgraded"] is False
    assert p_items_cat[476]["upgrade_pair_id"] == 475 and p_items_cat[476]["upgraded"] is True

    m151_st, m151_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 151, "auto_seed_signature": True})
    assert m151_st == 200
    m151_stats = m151_res["state"]["idol_stats"]
    assert m151_stats["vocal"] > m151_stats["visual"] > m151_stats["dance"]
    m151_deck = set(int(c) for c in m151_res["state"]["deck_ids"])
    assert 862 in m151_deck
    m151_items = m151_res["state"]["p_items"]
    assert len(m151_items) >= 1 and int(m151_items[0]["item_id"]) == 475
    assert m151_items[0]["canonical_name"] == "夏の足音"
    assert m151_items[0].get("upgrade_pair_id") == 476

    m151_sw_st, m151_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[476]]})
    assert m151_sw_st == 200
    assert int(m151_sw_res["state"]["p_items"][0]["item_id"]) == 476
    assert m151_sw_res["state"]["p_items"][0]["canonical_name"] == "夏の足音+"
    assert m151_sw_res["state"]["p_items"][0].get("upgraded") is True

    # 14. Selecting #114 [空と約束] 倉本 千奈 seeds Da > Vi > Vo stats, #619 signature card,
    #     and un-upgraded 届けたい想い (346) paired with 届けたい想い+ (347) in catalog for manual toggle
    assert 346 in p_items_cat and 347 in p_items_cat
    assert p_items_cat[346]["upgrade_pair_id"] == 347 and p_items_cat[346]["upgraded"] is False
    assert p_items_cat[347]["upgrade_pair_id"] == 346 and p_items_cat[347]["upgraded"] is True

    c114_st, c114_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 114, "auto_seed_signature": True})
    assert c114_st == 200
    c114_stats = c114_res["state"]["idol_stats"]
    assert c114_stats["dance"] > c114_stats["visual"] > c114_stats["vocal"]
    c114_deck = set(int(c) for c in c114_res["state"]["deck_ids"])
    assert 619 in c114_deck
    c114_items = c114_res["state"]["p_items"]
    assert len(c114_items) >= 1 and int(c114_items[0]["item_id"]) == 346
    assert c114_items[0]["canonical_name"] == "届けたい想い"
    assert c114_items[0].get("upgrade_pair_id") == 347

    c114_sw_st, c114_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[347]]})
    assert c114_sw_st == 200
    assert int(c114_sw_res["state"]["p_items"][0]["item_id"]) == 347
    assert c114_sw_res["state"]["p_items"][0]["canonical_name"] == "届けたい想い+"
    assert c114_sw_res["state"]["p_items"][0].get("upgraded") is True

    # 15. Selecting #106 [自己肯定感爆上げ↑↑しゅきしゅきソング] 藤田 ことね seeds Da > Vi > Vo stats,
    #     #589 signature card, and un-upgraded しゅきしゅきはーと (319) paired with しゅきしゅきはーと+ (320)
    assert 319 in p_items_cat and 320 in p_items_cat
    assert p_items_cat[319]["upgrade_pair_id"] == 320 and p_items_cat[319]["upgraded"] is False
    assert p_items_cat[320]["upgrade_pair_id"] == 319 and p_items_cat[320]["upgraded"] is True

    k106_st, k106_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 106, "auto_seed_signature": True})
    assert k106_st == 200
    k106_stats = k106_res["state"]["idol_stats"]
    assert k106_stats["dance"] > k106_stats["visual"] > k106_stats["vocal"]
    k106_deck = set(int(c) for c in k106_res["state"]["deck_ids"])
    assert 589 in k106_deck
    k106_items = k106_res["state"]["p_items"]
    assert len(k106_items) >= 1 and int(k106_items[0]["item_id"]) == 319
    assert k106_items[0]["canonical_name"] == "しゅきしゅきはーと"
    assert k106_items[0].get("upgrade_pair_id") == 320

    k106_sw_st, k106_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[320]]})
    assert k106_sw_st == 200
    assert int(k106_sw_res["state"]["p_items"][0]["item_id"]) == 320
    assert k106_sw_res["state"]["p_items"][0]["canonical_name"] == "しゅきしゅきはーと+"
    assert k106_sw_res["state"]["p_items"][0].get("upgraded") is True

    # 14. Selecting #130 [Wildest Flower] 花海 咲季 seeds Vi > Da > Vo stats, #784 signature card,
    #     and un-upgraded すべてを超えた先へ (402) paired with すべてを超えた先へ+ (403) in catalog for manual toggle;
    #     and Web UI badge uses "★ 已适配" instead of "★ 专属攻略".
    assert 402 in p_items_cat and 403 in p_items_cat
    assert p_items_cat[402]["upgrade_pair_id"] == 403 and p_items_cat[402]["upgraded"] is False
    assert p_items_cat[403]["upgrade_pair_id"] == 402 and p_items_cat[403]["upgraded"] is True

    saki130_st, saki130_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": 130, "auto_seed_signature": True})
    assert saki130_st == 200
    sk_stats = saki130_res["state"]["idol_stats"]
    assert sk_stats["visual"] > sk_stats["dance"] > sk_stats["vocal"]
    sk_deck = set(int(c) for c in saki130_res["state"]["deck_ids"])
    assert 784 in sk_deck
    sk_items = saki130_res["state"]["p_items"]
    assert len(sk_items) >= 1 and int(sk_items[0]["item_id"]) == 402
    assert sk_items[0]["canonical_name"] == "すべてを超えた先へ"
    assert sk_items[0].get("upgrade_pair_id") == 403

    sk_sw_st, sk_sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[403]]})
    assert sk_sw_st == 200
    assert int(sk_sw_res["state"]["p_items"][0]["item_id"]) == 403
    assert sk_sw_res["state"]["p_items"][0]["canonical_name"] == "すべてを超えた先へ+"
    assert sk_sw_res["state"]["p_items"][0].get("upgraded") is True

    js_st, _, js_raw = _get_bytes(f"{base_url}/static/hif_workbench.js")
    assert js_st == 200
    js_text = js_raw.decode("utf-8")
    assert "★ 已适配" in js_text
    assert "★ 专属攻略" not in js_text

    # 15. Selecting Sense P-Idols #127 (花海 佑芽 Da>Vo>Vi, #764, #393/#394),
    #     #134 (葛城 リーリヤ Vi>Da>Vo, #796, #409/#410), and #124 (倉本 千奈 Da>Vi>Vo, #740, #384/#385)
    for pid, expected_sig, base_iid, base_name, plus_iid, plus_name, stat_order in (
        (127, 764, 393, "知らない世界へ", 394, "知らない世界へ+", ("dance", "vocal", "visual")),
        (134, 796, 409, "わたしたちの約束", 410, "わたしたちの約束+", ("visual", "dance", "vocal")),
        (124, 740, 384, "ひろがる未来へ", 385, "ひろがる未来へ+", ("dance", "visual", "vocal")),
    ):
        assert base_iid in p_items_cat and plus_iid in p_items_cat
        assert p_items_cat[base_iid]["upgrade_pair_id"] == plus_iid and p_items_cat[base_iid]["upgraded"] is False
        assert p_items_cat[plus_iid]["upgrade_pair_id"] == base_iid and p_items_cat[plus_iid]["upgraded"] is True

        st_p, res_p = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": pid, "auto_seed_signature": True})
        assert st_p == 200
        p_stats = res_p["state"]["idol_stats"]
        assert p_stats[stat_order[0]] > p_stats[stat_order[1]] > p_stats[stat_order[2]]
        p_deck = set(int(c) for c in res_p["state"]["deck_ids"])
        assert expected_sig in p_deck
        p_items = res_p["state"]["p_items"]
        assert len(p_items) >= 1 and int(p_items[0]["item_id"]) == base_iid
        assert p_items[0]["canonical_name"] == base_name
        assert p_items[0].get("upgrade_pair_id") == plus_iid

        sw_st, sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[plus_iid]]})
        assert sw_st == 200
        assert int(sw_res["state"]["p_items"][0]["item_id"]) == plus_iid
        assert sw_res["state"]["p_items"][0]["canonical_name"] == plus_name
        assert sw_res["state"]["p_items"][0].get("upgraded") is True

    # 16. Selecting Logic P-Idols #31 (花海 佑芽 Da>Vo>Vi, #273, #87/#88),
    #     #64 (葛城 リーリヤ Vi>Da>Vo, #465, #180/#181),
    #     #79 (十王 星南 Vi>Vo>Da, #501, #226/#227),
    #     and #57 (姫崎 莉波 Vi>Da>Vo, #361, #158/#159)
    for pid, expected_sig, base_iid, base_name, plus_iid, plus_name, stat_order in (
        (31, 273, 87, "転がり続ける元気の源", 88, "転がり続ける元気の源+", ("dance", "vocal", "visual")),
        (64, 465, 180, "海の向こうまで", 181, "海の向こうまで+", ("visual", "dance", "vocal")),
        (79, 501, 226, "相手への深い愛", 227, "相手への深い愛+", ("visual", "vocal", "dance")),
        (57, 361, 158, "これでばっちり", 159, "これでばっちり+", ("visual", "dance", "vocal")),
    ):
        assert base_iid in p_items_cat and plus_iid in p_items_cat
        assert p_items_cat[base_iid]["upgrade_pair_id"] == plus_iid and p_items_cat[base_iid]["upgraded"] is False
        assert p_items_cat[plus_iid]["upgrade_pair_id"] == base_iid and p_items_cat[plus_iid]["upgraded"] is True

        st_p, res_p = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": pid, "auto_seed_signature": True})
        assert st_p == 200
        p_stats = res_p["state"]["idol_stats"]
        assert p_stats[stat_order[0]] > p_stats[stat_order[1]] > p_stats[stat_order[2]]
        p_deck = set(int(c) for c in res_p["state"]["deck_ids"])
        assert expected_sig in p_deck
        p_items = res_p["state"]["p_items"]
        assert len(p_items) >= 1 and int(p_items[0]["item_id"]) == base_iid
        assert p_items[0]["canonical_name"] == base_name
        assert p_items[0].get("upgrade_pair_id") == plus_iid

        sw_st, sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[plus_iid]]})
        assert sw_st == 200
        assert int(sw_res["state"]["p_items"][0]["item_id"]) == plus_iid
        assert sw_res["state"]["p_items"][0]["canonical_name"] == plus_name
        assert sw_res["state"]["p_items"][0].get("upgraded") is True

    # 17. Selecting Logic P-Idols #118 (雨夜 燕 Da>Vo>Vi, #633, #356/#357),
    #     #122 (秦谷 美鈴 Vo>Vi>Da, #730, #378/#379),
    #     and #113 (月村 手毬 Vo>Da>Vi, #615, #343/#344), verifying has_guide=True & "★ 已适配"
    p_idols_cat = {int(p["id"]): p for p in json.loads(cat_raw.decode("utf-8"))["p_idols"]}
    assert "★ 已适配" in js_text
    for pid, expected_sig, base_iid, base_name, plus_iid, plus_name, stat_order in (
        (118, 633, 356, "ふさわしい、私", 357, "ふさわしい、私+", ("dance", "vocal", "visual")),
        (122, 730, 378, "だから、おいで", 379, "だから、おいで+", ("vocal", "visual", "dance")),
        (113, 615, 343, "高くジャンプ！", 344, "高くジャンプ！+", ("vocal", "dance", "visual")),
    ):
        assert pid in p_idols_cat and p_idols_cat[pid]["has_guide"] is True
        assert base_iid in p_items_cat and plus_iid in p_items_cat
        assert p_items_cat[base_iid]["upgrade_pair_id"] == plus_iid and p_items_cat[base_iid]["upgraded"] is False
        assert p_items_cat[plus_iid]["upgrade_pair_id"] == base_iid and p_items_cat[plus_iid]["upgraded"] is True

        st_p, res_p = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": pid, "auto_seed_signature": True})
        assert st_p == 200
        assert res_p["state"]["p_idol"]["has_guide"] is True
        p_stats = res_p["state"]["idol_stats"]
        assert p_stats[stat_order[0]] > p_stats[stat_order[1]] > p_stats[stat_order[2]]
        p_deck = set(int(c) for c in res_p["state"]["deck_ids"])
        assert expected_sig in p_deck
        p_items = res_p["state"]["p_items"]
        assert len(p_items) >= 1 and int(p_items[0]["item_id"]) == base_iid
        assert p_items[0]["canonical_name"] == base_name
        assert p_items[0].get("upgrade_pair_id") == plus_iid

        sw_st, sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[plus_iid]]})
        assert sw_st == 200
        assert int(sw_res["state"]["p_items"][0]["item_id"]) == plus_iid
        assert sw_res["state"]["p_items"][0]["canonical_name"] == plus_name
        assert sw_res["state"]["p_items"][0].get("upgraded") is True

    # 18. Full Sense coverage in /api/hif/catalog & /api/hif/select-idol:
    #     ALL 62 non-#131 Sense P-idols (incl. #139) have has_guide=True, #131 has has_guide=False,
    #     #139 pairs 9139 <-> 425 without duplicate hash-ID 憧れ続けた輝き item, and select-idol works across key archetypes.
    sense_catalog_pidols = [p for p in p_idols_cat.values() if str(p.get("plan") or "").lower() == "sense"]
    assert len(sense_catalog_pidols) == 66
    assert p_idols_cat[131]["has_guide"] is False
    for sp in sense_catalog_pidols:
        if int(sp["id"]) != 131:
            assert sp["has_guide"] is True, f"Expected has_guide=True for Sense P-idol #{sp['id']}"

    assert 9139 in p_items_cat and 425 in p_items_cat and 424 not in p_items_cat
    assert p_items_cat[9139]["upgrade_pair_id"] == 425 and p_items_cat[9139]["upgraded"] is False
    assert p_items_cat[425]["upgrade_pair_id"] == 9139 and p_items_cat[425]["upgraded"] is True
    akogare_items = [it for it in p_items_cat.values() if str(it.get("canonical_name") or "").startswith("憧れ続けた輝き")]
    assert {int(it["item_id"]) for it in akogare_items} == {9139, 425}

    for pid, expected_sig, base_iid, base_name, plus_iid, plus_name, stat_order in (
        (139, 812, 9139, "憧れ続けた輝き", 425, "憧れ続けた輝き+", ("visual", "dance", "vocal")),
        (160, 910, 500, "世界を魅了する姿", 501, "世界を魅了する姿+", ("visual", "vocal", "dance")),
        (158, 884, 493, "天性の才能", 494, "天性の才能+", ("visual", "dance", "vocal")),
        (142, 826, 448, "溢れ出る想い", 449, "溢れ出る想い+", ("vocal", "visual", "dance")),
        (97, 567, 293, "あの日の約束", 294, "あの日の約束+", ("dance", "visual", "vocal")),
        (53, 351, 149, "いたずらパペット", 150, "いたずらパペット+", ("vocal", "dance", "visual")),
        (11, 203, 27, "私の「初」の楽譜", 28, "私の「初」の楽譜+", ("vocal", "dance", "visual")),
        (1, 183, 7, "ばくおんライオン", 8, "ばくおんライオン+", ("visual", "dance", "vocal")),
    ):
        assert base_iid in p_items_cat and plus_iid in p_items_cat
        assert p_items_cat[base_iid]["upgrade_pair_id"] == plus_iid and p_items_cat[base_iid]["upgraded"] is False
        assert p_items_cat[plus_iid]["upgrade_pair_id"] == base_iid and p_items_cat[plus_iid]["upgraded"] is True

        st_s, res_s = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": pid, "auto_seed_signature": True})
        assert st_s == 200
        assert res_s["state"]["p_idol"]["has_guide"] is True
        s_stats = res_s["state"]["idol_stats"]
        assert s_stats[stat_order[0]] > s_stats[stat_order[1]] > s_stats[stat_order[2]]
        s_deck = set(int(c) for c in res_s["state"]["deck_ids"])
        assert expected_sig in s_deck
        s_items = res_s["state"]["p_items"]
        assert len(s_items) >= 1 and int(s_items[0]["item_id"]) == base_iid
        assert s_items[0]["canonical_name"] == base_name
        assert s_items[0].get("upgrade_pair_id") == plus_iid

        sw_st, sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[plus_iid]]})
        assert sw_st == 200
        assert int(sw_res["state"]["p_items"][0]["item_id"]) == plus_iid
        assert sw_res["state"]["p_items"][0]["canonical_name"] == plus_name
        assert sw_res["state"]["p_items"][0].get("upgraded") is True

    # 18b. Full Logic coverage in /api/hif/catalog & /api/hif/select-idol:
    #      ALL 63 playable Logic P-idols (45 SSR + 6 SR + 12 R) have has_guide=True, April Fools #132 has has_guide=False,
    #      ZERO synthetic hash-ID duplicate P-items on Logic idols (legacy #136 keeps 9136 <-> 91361; #407/#416/#417 absent),
    #      and select-idol + upgrade toggle succeed across newly adapted Logic SSR/SR/R idols.
    logic_catalog_pidols = [p for p in p_idols_cat.values() if str(p.get("plan") or "").lower() == "logic"]
    assert len(logic_catalog_pidols) == 67
    assert p_idols_cat[132]["has_guide"] is False
    playable_logic_pids = {int(lp["id"]) for lp in logic_catalog_pidols if int(lp["id"]) != 132}
    assert len(playable_logic_pids) == 66
    for lp in logic_catalog_pidols:
        if int(lp["id"]) != 132:
            assert lp["has_guide"] is True, f"Expected has_guide=True for Logic P-idol #{lp['id']}"

    assert 407 not in p_items_cat and 416 not in p_items_cat and 417 not in p_items_cat
    assert 9136 in p_items_cat and 91361 in p_items_cat
    assert p_items_cat[9136]["upgrade_pair_id"] == 91361 and p_items_cat[9136]["upgraded"] is False
    assert p_items_cat[91361]["upgrade_pair_id"] == 9136 and p_items_cat[91361]["upgraded"] is True

    # Verify zero duplicate/hash-ID P-items across all 63 playable Logic P-idols (exact 126 Logic pIdol items)
    logic_pidol_items_by_pid = {}
    for it in p_items_cat.values():
        if str(it.get("source_type") or "") == "pIdol" and it.get("p_idol_id") in playable_logic_pids:
            iid = int(it["item_id"])
            assert iid < 10000 or iid == 91361, f"Unexpected synthetic hash-ID P-item on Logic idol: {it}"
            logic_pidol_items_by_pid.setdefault(int(it["p_idol_id"]), []).append(it)
    assert set(logic_pidol_items_by_pid.keys()) == playable_logic_pids
    for pid, its in logic_pidol_items_by_pid.items():
        expected_cnt = 1 if pid == 175 else 2
        assert len(its) == expected_cnt, f"Expected {expected_cnt} items for Logic #{pid}, got {len(its)}: {its}"

    for pid, expected_sigs, base_iid, base_name, plus_iid, plus_name, stat_order in (
        (159, {888}, 496, "規格外の魅力", 497, "規格外の魅力+", ("visual", "dance", "vocal")),
        (110, {607}, 333, "アイドルになりたい", 334, "アイドルになりたい+", ("visual", "dance", "vocal")),
        (107, {601}, 323, "ミラクルヘッド", 324, "ミラクルヘッド+", ("vocal", "visual", "dance")),
        (98, {569}, 297, "太陽を追い越す歌声", 298, "太陽を追い越す歌声+", ("vocal", "visual", "dance")),
        (72, {483}, 208, "描いた夢へのあゆみ", 209, "描いた夢へのあゆみ+", ("dance", "visual", "vocal")),
        (136, {800}, 9136, "夢を創るステッキ", 91361, "夢を創るステッキ+", ("dance", "vocal", "visual")),
        (117, {631}, 354, "一筆入魂", 355, "一筆入魂+", ("dance", "vocal", "visual")),
        (12, {205}, 29, "お気にのスニーカー", 30, "お気にのスニーカー+", ("dance", "visual", "vocal")),
        (100, {573}, 302, "初陣の証・美鈴", 303, "初陣の証・美鈴+", ("vocal", "visual", "dance")),
        (41, {323}, 116, "初声の証・咲季", 117, "初声の証・咲季+", ("visual", "dance", "vocal")),
        (3, {187}, 11, "ちびども手作りメダル", 12, "ちびども手作りメダル+", ("dance", "visual", "vocal")),
    ):
        assert base_iid in p_items_cat and plus_iid in p_items_cat
        assert p_items_cat[base_iid]["upgrade_pair_id"] == plus_iid and p_items_cat[base_iid]["upgraded"] is False
        assert p_items_cat[plus_iid]["upgrade_pair_id"] == base_iid and p_items_cat[plus_iid]["upgraded"] is True

        st_l, res_l = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": pid, "auto_seed_signature": True})
        assert st_l == 200
        assert res_l["state"]["p_idol"]["has_guide"] is True
        l_stats = res_l["state"]["idol_stats"]
        assert l_stats[stat_order[0]] > l_stats[stat_order[1]] > l_stats[stat_order[2]]
        l_deck = set(int(c) for c in res_l["state"]["deck_ids"])
        assert expected_sigs.issubset(l_deck), f"Expected {expected_sigs} in deck for Logic #{pid}, got {l_deck}"
        l_items = res_l["state"]["p_items"]
        assert len(l_items) >= 1 and int(l_items[0]["item_id"]) == base_iid
        assert l_items[0]["canonical_name"] == base_name
        assert l_items[0].get("upgrade_pair_id") == plus_iid

        sw_st, sw_res = _post_json(f"{base_url}/api/hif/loadout", {"p_items": [p_items_cat[plus_iid]]})
        assert sw_st == 200
        assert int(sw_res["state"]["p_items"][0]["item_id"]) == plus_iid
        assert sw_res["state"]["p_items"][0]["canonical_name"] == plus_name
        assert sw_res["state"]["p_items"][0].get("upgraded") is True

    # 18c. Newly synced P-idols #169-#175 select-idol verification (incl. #173 excluding generated token #950)
    for pid, expected_sigs, excluded_sigs, expected_iid in (
        (169, {937}, set(), 526),
        (170, {939}, set(), 528),
        (171, {941}, set(), 530),
        (172, {943, 945}, set(), 533),
        (173, {947, 949}, {950, 951}, 534),
        (174, {953, 955}, set(), 536),
        (175, {957, 959}, set(), 539),
    ):
        st_n, res_n = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": pid, "auto_seed_signature": True})
        assert st_n == 200
        assert res_n["state"]["p_idol"]["has_guide"] is True
        deck_n = set(int(c) for c in res_n["state"]["deck_ids"])
        assert expected_sigs.issubset(deck_n), f"PID #{pid}: expected {expected_sigs} in {deck_n}"
        assert deck_n.isdisjoint(excluded_sigs), f"PID #{pid}: generated tokens {excluded_sigs} leaked into {deck_n}"
        items_n = res_n["state"]["p_items"]
        assert len(items_n) >= 1 and int(items_n[0]["item_id"]) == expected_iid


def test_unlimited_preferences_and_pref_search_filters(web_server):
    """Preferences must support >15 cards (e.g. 40+ avoid cards) without cap, and index.html exposes multi-filters."""
    base_url, _ = web_server

    # Fetch real Sense card IDs (>40)
    st_s, _, raw_s = _get_bytes(f"{base_url}/api/library/cards?plan=sense&limit=500")
    assert st_s == 200
    sense_ids = [int(c["id"]) for c in json.loads(raw_s.decode("utf-8"))["items"] if (c.get("type") or "") != "trouble"]
    assert len(sense_ids) >= 60

    avoid_40 = sense_ids[:40]
    pri_20 = sense_ids[40:60]
    keep_18 = sense_ids[60:78]
    weights_20 = {str(cid): 200 for cid in sense_ids[:20]}

    p_st, p_res = _post_json(
        f"{base_url}/api/hif/preferences",
        {
            "priority_card_ids": pri_20,
            "keep_card_ids": keep_18,
            "avoid_card_ids": avoid_40,
            "card_score_overrides": weights_20,
            "preferred_drink_ids": [22, 18, 14],
            "banned_drink_ids": [19],
        },
    )
    assert p_st == 200
    prefs = p_res["state"]["preferences"]
    assert len(prefs["avoid_card_ids"]) == 40
    assert len(prefs["priority_card_ids"]) == 20
    assert len(prefs["keep_card_ids"]) == 18
    assert len(prefs["card_score_overrides"]) == 20

    # Verify index.html contains all preference search filter controls
    h_st, _, h_raw = _get_bytes(f"{base_url}/")
    assert h_st == 200
    html = h_raw.decode("utf-8")
    for elem_id in (
        "hif-pref-card-q",
        "hif-pref-card-type",
        "hif-pref-card-cat",
        "hif-pref-card-rarity",
        "hif-pref-card-up",
        "hif-pref-card-effect",
        "hif-pref-card-status",
        "hif-pref-card-sort",
        "btn-hif-pref-bulk-avoid",
        "btn-hif-pref-reset-filter",
    ):
        assert elem_id in html, f"Missing filter control {elem_id} in index.html"


def test_hif_memory_catalog_aligned_with_wikiwiki(web_server):
    """Verify H.I.F memory catalog matches wikiwiki.jp/gakumas/HIF/メモリーアビリティ across all 3 plans."""
    base_url, _ = web_server

    c_status, _, c_raw = _get_bytes(f"{base_url}/api/hif/catalog")
    assert c_status == 200
    cat = json.loads(c_raw.decode("utf-8"))
    mem_cat = cat["memory_catalog"]
    assert "wikiwiki.jp/gakumas/HIF/" in mem_cat["rule_note"]

    expected_counts = {
        "sense": {"exile_trouble_1": 12, "extra_use_draw_1": 16, "extra_use_2": 10},
        "logic": {"exile_trouble_1": 10, "extra_use_draw_1": 15, "extra_use_2": 12},
        "anomaly": {"exile_trouble_1": 12, "extra_use_draw_1": 19, "extra_use_2": 4},
    }
    expected_spot_checks = {
        ("sense", "exile_trouble_1"): {
            "シュプレヒコール", "存在感", "精神統一", "スタートダッシュ", "ひと呼吸",
        },
        ("sense", "extra_use_draw_1"): {
            "決めポーズ", "飛躍", "立ち位置チェック", "再始動", "衝動", "ハイタッチ",
        },
        ("sense", "extra_use_2"): {
            "アドリブ", "情熱ターン", "軽い足取り", "深呼吸",
        },
        ("logic", "exile_trouble_1"): {
            "デイドリーミング", "キラメキ", "みんな大好き",
            "ワクワクが止まらない", "止められない想い", "オトメゴコロ",
        },
        ("logic", "extra_use_draw_1"): {
            "やる気は満点", "メイクアップ", "ロマンチック", "天使の微笑み", "手拍子",
        },
        ("logic", "extra_use_2"): {
            "きらきら紙吹雪", "ラブリーウインク", "今日もおはよう",
        },
        ("anomaly", "exile_trouble_1"): {
            "形勢逆転", "第一印象", "トレンドリーダー", "切磋琢磨", "達成感",
        },
        ("anomaly", "extra_use_draw_1"): {
            "ジャストアピール", "はじけるパッション", "トレーニングの成果", "忍耐力",
        },
        ("anomaly", "extra_use_2"): {
            "スターライト", "積み重ね", "せーのっ！", "アッチェレランド",
        },
    }

    plans_map = mem_cat["plans"]
    assert set(plans_map.keys()) == {"sense", "logic", "anomaly"}

    for plan, exp_group_counts in expected_counts.items():
        groups = plans_map[plan]
        assert set(groups.keys()) == {"exile_trouble_1", "extra_use_draw_1", "extra_use_2"}
        assert "extra_use_1" not in groups
        seen_names = set()
        for gkey, exp_n in exp_group_counts.items():
            entries = groups[gkey]
            assert len(entries) == exp_n, f"{plan}.{gkey}: expected {exp_n}, got {len(entries)}"
            names_here = {e["name"] for e in entries}
            assert len(names_here) == len(entries), f"Duplicate card within {plan}.{gkey}"
            overlap = seen_names & names_here
            assert not overlap, f"Duplicate card across groups in {plan}: {overlap}"
            seen_names.update(names_here)
            for e in entries:
                assert int(e["card_id"]) > 0
                assert int(e["upgraded_card_id"]) > 0
            spot = expected_spot_checks[(plan, gkey)]
            assert spot.issubset(names_here), f"Missing spot check in {plan}.{gkey}: {spot - names_here}"
        assert len(seen_names) == sum(exp_group_counts.values())

    expected_unimpl = {
        "sense": ["一発勝負", "スリリング", "大胆不敵"],
        "logic": ["冒険心", "気まぐれハート", "成長痛"],
        "anomaly": ["フルスロットル", "リスキーチャンス", "オーバードライブ"],
    }
    assert mem_cat["unimplemented_sr"].keys() == {"sense", "logic", "anomaly"}
    for plan, exp_names in expected_unimpl.items():
        actual_names = [e["name"] for e in mem_cat["unimplemented_sr"][plan]]
        assert actual_names == exp_names
        assert all(int(e["card_id"]) > 0 for e in mem_cat["unimplemented_sr"][plan])

    js_status, _, js_raw = _get_bytes(f"{base_url}/static/hif_workbench.js")
    assert js_status == 200
    js_text = js_raw.decode("utf-8")
    assert "unimplemented_sr" in js_text
    assert "hif-wiki-unimpl-note" in js_text

    html_status, _, html_raw = _get_bytes(f"{base_url}/")
    assert html_status == 200
    html_text = html_raw.decode("utf-8")
    assert "wikiwiki.jp/gakumas/HIF/" in html_text


def test_p_item_non_pidol_alignment_filtering_and_icons(web_server):
    """19. Non-pIdol P-items align with profession plans, icons serve cleanly, and UI filters hide other idols."""
    base_url, _ = web_server

    c_st, _, c_raw = _get_bytes(f"{base_url}/api/hif/catalog")
    assert c_st == 200
    cat = json.loads(c_raw.decode("utf-8"))
    p_items = cat["p_items"]
    by_id = {int(it["item_id"]): it for it in p_items}

    # Every catalog P-item must carry an explicit plan
    missing_plans = [it["item_id"] for it in p_items if str(it.get("plan") or "") not in ("free", "sense", "logic", "anomaly")]
    assert not missing_plans, f"P-items missing plan: {missing_plans}"

    # All 209 upstream non-TOPS non-pIdol P-items must be registered (support + produce)
    non_pidol = [it for it in p_items if str(it.get("source_type") or "") != "pIdol"]
    assert len(non_pidol) == 209

    expected_plans = {
        404: "logic",
        429: "logic",
        436: "logic",
        447: "free",
        61: "free",
        510: "logic",
        487: "free",
        9140: "sense",
        9141: "free",
        9142: "sense",
        427: "sense",
        440: "anomaly",
        695: "anomaly",
        3: "sense",
        5: "logic",
    }
    for iid, exp_plan in expected_plans.items():
        assert iid in by_id, f"Missing non-pIdol P-item #{iid} from catalog"
        assert by_id[iid]["plan"] == exp_plan

    # Icon URLs must resolve to valid PNGs over /assets/p_items/icons/
    expected_icons = {
        9139: "/assets/p_items/icons/424.png",
        425: "/assets/p_items/icons/425.png",
        9136: "/assets/p_items/icons/416.png",
        404: "/assets/p_items/icons/404.png",
        429: "/assets/p_items/icons/429.png",
        9140: "/assets/p_items/icons/295.png",
        9141: "/assets/p_items/icons/239.png",
        9142: "/assets/p_items/icons/124.png",
        3: "/assets/p_items/icons/3.png",
        427: "/assets/p_items/icons/427.png",
        695: "/assets/p_items/icons/695.png",
    }
    for iid, exp_url in expected_icons.items():
        assert by_id[iid].get("icon_url") == exp_url
        i_st, i_hdrs, i_bytes = _get_bytes(f"{base_url}{exp_url}")
        assert i_st == 200
        ctype = i_hdrs.get("Content-Type") or i_hdrs.get("content-type") or ""
        assert ctype.startswith("image/png")
        assert i_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    # select-idol & manual loadout preserve icon_url & plan on equipped p_items
    for pid, exp_pid_plan, exp_iid, exp_icon in (
        (139, "sense", 9139, "/assets/p_items/icons/424.png"),
        (118, "logic", 356, "/assets/p_items/icons/356.png"),
    ):
        s_st, s_res = _post_json(f"{base_url}/api/hif/select-idol", {"p_idol_id": pid, "auto_seed_signature": True})
        assert s_st == 200
        eq = s_res["state"]["p_items"]
        assert len(eq) >= 1 and int(eq[0]["item_id"]) == exp_iid
        assert eq[0]["plan"] == exp_pid_plan
        assert eq[0]["icon_url"] == exp_icon

    ld_st, ld_res = _post_json(
        f"{base_url}/api/hif/loadout",
        {"p_items": [{"item_id": 404, "name": "咲季の完全食・改", "canonical_name": "咲季の完全食・改", "mode": "stage", "source_type": "support"}]},
    )
    assert ld_st == 200
    assert ld_res["state"]["p_items"][0]["plan"] == "logic"
    assert ld_res["state"]["p_items"][0]["icon_url"] == "/assets/p_items/icons/404.png"

    # Frontend HTML/JS/CSS enforce strict scoping & icons
    _, _, h_raw = _get_bytes(f"{base_url}/")
    html_t = h_raw.decode("utf-8")
    assert "hif-pitem-filter-q" in html_t
    assert "hif-pitem-filter-source" in html_t

    _, _, j_raw = _get_bytes(f"{base_url}/static/hif_workbench.js")
    js_t = j_raw.decode("utf-8")
    assert 'preset.source_type === "pIdol"' in js_t
    assert 'pPlan !== "free" && pPlan !== activePlan' in js_t
    assert "hif-pitem-chip-icon" in js_t
    assert "hif-pitem-icon" in js_t

    _, _, css_raw = _get_bytes(f"{base_url}/static/styles.css")
    css_t = css_raw.decode("utf-8")
    assert "@property --icon-start" in css_t
    assert ".hif-pitem-chip-icon" in css_t
    assert ".hif-pitem-icon" in css_t

    # Target skill card select in Memory tab exposes rich option icons + non-base-select preview icon fallback
    assert 'id="hif-hook-card-select"' in html_t
    assert 'class="hif-rich-card-select"' in html_t
    assert "<selectedcontent></selectedcontent>" in html_t
    assert 'id="hif-hook-card-preview-icon"' in html_t
    assert "buildHookCardOption" in js_t
    assert "syncHookCardPreviewIcon" in js_t
    assert "hif-hook-opt-icon" in js_t
    assert 'createElement("selectedcontent")' in js_t
    assert "@supports (appearance: base-select)" in css_t
    assert "select.hif-rich-card-select::picker(select)" in css_t
    assert "appearance: base-select;" in css_t
    assert ".hif-hook-opt-icon" in css_t


def _assert_ppo_engine_contract(eng: dict, expected_backend: str) -> None:
    expected_keys = {
        "configured_backend",
        "rust_available",
        "rust_import_error",
        "last_train_backend",
        "last_train_elapsed_s",
        "last_train_episodes",
        "last_train_best_val",
        "last_fallback_reasons",
        "pretrain_status",
    }
    assert expected_keys.issubset(set(eng.keys())), f"Missing ppo_engine keys: {expected_keys - set(eng.keys())}"
    assert eng["configured_backend"] == expected_backend
    assert eng["rust_available"] is True
    assert eng["rust_import_error"] is None
    assert isinstance(eng["last_fallback_reasons"], list)


def test_hif_workbench_ppo_backend_api_status_and_start_forwarding(web_server, monkeypatch):
    """Verify H.I.F Workbench /api/hif/state, /api/hif/config, HTTP 400 validation, and start() ppo_backend forwarding."""
    from demo.web import hif_session

    base_url, manager = web_server
    orig_backend = manager.hif.run_config.get("ppo_backend", "auto")

    try:
        # 1) Default state exposes run_config.ppo_backend == "auto" and live ppo_engine status
        st, _, raw = _get_bytes(f"{base_url}/api/hif/state")
        assert st == 200
        state0 = json.loads(raw.decode("utf-8"))
        assert state0["run_config"]["ppo_backend"] == "auto"
        _assert_ppo_engine_contract(state0["ppo_engine"], "auto")

        # 2) Round-trip valid values via POST /api/hif/config
        for req_val, norm_val in (("python", "python"), ("rust", "rust"), (" PYTHON ", "python"), ("auto", "auto")):
            c_st, c_res = _post_json(f"{base_url}/api/hif/config", {"ppo_backend": req_val})
            assert c_st == 200 and c_res["ok"] is True
            assert c_res["state"]["run_config"]["ppo_backend"] == norm_val
            _assert_ppo_engine_contract(c_res["state"]["ppo_engine"], norm_val)

            g_st, _, g_raw = _get_bytes(f"{base_url}/api/hif/state")
            assert g_st == 200
            g_state = json.loads(g_raw.decode("utf-8"))
            assert g_state["run_config"]["ppo_backend"] == norm_val
            assert g_state["ppo_engine"]["configured_backend"] == norm_val

        # 3) Invalid ppo_backend returns HTTP 400 and does not overwrite valid config
        for bad_val in ("cuda", "", "numpy"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _post_json(f"{base_url}/api/hif/config", {"ppo_backend": bad_val})
            assert exc_info.value.code == 400
            err_body = json.loads(exc_info.value.read().decode("utf-8"))
            assert err_body.get("ok") is False
            assert "ppo_backend" in str(err_body.get("error") or "")

        _, _, after_bad_raw = _get_bytes(f"{base_url}/api/hif/state")
        assert json.loads(after_bad_raw.decode("utf-8"))["run_config"]["ppo_backend"] == "auto"

        # 4) HifWorkbenchSession.start() forwards ppo_backend to build_local_hif_runner & captures post-run snapshot
        captured_start_kwargs = {}

        class _FakePlanner:
            def get_ppo_backend_status(self):
                return {
                    "configured_backend": "python",
                    "rust_available": True,
                    "rust_import_error": None,
                    "last_train_backend": "python",
                    "last_train_elapsed_s": 1.25,
                    "last_train_episodes": 256,
                    "last_train_best_val": 1234567.0,
                    "last_fallback_reasons": [],
                    "pretrain_status": None,
                }

        class _FakeAgent:
            def __init__(self):
                self.battle_planner = _FakePlanner()

        class _FakeDB:
            def close(self):
                pass

        class _FakeRunner:
            _csv_file_handle = None
            loadout_scanner = None

            def __init__(self):
                self.agent = _FakeAgent()
                self.db = _FakeDB()
                self.stopped = False

            def run_loop(self, **kwargs):
                return []

            def stop(self):
                self.stopped = True

        def _fake_build_local_hif_runner(**kwargs):
            captured_start_kwargs.update(kwargs)
            return _FakeRunner()

        monkeypatch.setattr(hif_session, "build_local_hif_runner", _fake_build_local_hif_runner)

        c_st, _ = _post_json(f"{base_url}/api/hif/config", {"ppo_backend": "python"})
        assert c_st == 200

        s_st, s_res = _post_json(f"{base_url}/api/hif/start", {})
        assert s_st == 200 and s_res["ok"] is True

        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            _, _, poll_raw = _get_bytes(f"{base_url}/api/hif/state")
            poll_st = json.loads(poll_raw.decode("utf-8"))
            if not poll_st.get("running"):
                break
            time.sleep(0.05)

        assert captured_start_kwargs.get("ppo_backend") == "python"
        _, _, final_raw = _get_bytes(f"{base_url}/api/hif/state")
        final_st = json.loads(final_raw.decode("utf-8"))
        assert final_st["running"] is False
        eng = final_st["ppo_engine"]
        _assert_ppo_engine_contract(eng, "python")
        assert eng["last_train_backend"] == "python"
        assert eng["last_train_elapsed_s"] == 1.25
        assert eng["last_train_episodes"] == 256
        assert eng["last_train_best_val"] == 1234567.0
    finally:
        with manager.hif.lock:
            manager.hif.run_config["ppo_backend"] = orig_backend
            manager.hif._last_ppo_engine_snapshot = None


def test_server_config_and_state_ppo_backend_api_and_planner_rebuild(web_server):
    """Verify /api/config, /api/state ppo_backend round-trip, HTTP 400 validation, and LiveBattlePlanner rebuild."""
    base_url, manager = web_server
    prev_active_id = manager.active_id

    c_st, c_res = _post_json(f"{base_url}/api/instance/create", {"name": "PPO Backend Verify", "plan": "logic"})
    assert c_st == 200 and c_res["ok"] is True
    inst_id = c_res["id"]

    try:
        # 1) GET /api/config & GET /api/state expose default ppo_backend="auto" & ppo_engine
        g_st, _, g_raw = _get_bytes(f"{base_url}/api/config?instance_id={inst_id}")
        assert g_st == 200
        g_data = json.loads(g_raw.decode("utf-8"))
        assert g_data["config"]["ppo_backend"] == "auto"
        _assert_ppo_engine_contract(g_data["ppo_engine"], "auto")

        s_st, _, s_raw = _get_bytes(f"{base_url}/api/state")
        assert s_st == 200
        s_data = json.loads(s_raw.decode("utf-8"))
        assert s_data["active_id"] == inst_id
        assert s_data["active"]["config"]["ppo_backend"] == "auto"
        _assert_ppo_engine_contract(s_data["active"]["ppo_engine"], "auto")
        assert s_data["ppo_engine"] == s_data["active"]["ppo_engine"]

        # Unknown instance_id on GET /api/config -> HTTP 404
        with pytest.raises(urllib.error.HTTPError) as nf_exc:
            _get_bytes(f"{base_url}/api/config?instance_id=does-not-exist")
        assert nf_exc.value.code == 404

        # 2) Switch to hybrid + rust, build runner, verify planner config & sig
        p_st, p_res = _post_json(
            f"{base_url}/api/config",
            {"instance_id": inst_id, "engine_mode": "hybrid", "ppo_episodes": 128, "ismcts_sims": 8, "ppo_backend": "rust"},
        )
        assert p_st == 200 and p_res["ok"] is True
        assert p_res["config"]["engine_mode"] == "hybrid"
        assert p_res["config"]["ppo_backend"] == "rust"
        _assert_ppo_engine_contract(p_res["ppo_engine"], "rust")

        inst = manager.get_instance(inst_id)
        with inst.lock:
            inst.ensure_runner()
            planner_rust = inst._agent.battle_planner
            assert planner_rust.cfg.ppo_backend == "rust"
            assert inst._agent_sig[-1] == "rust"

        # 3) Switching ppo_backend -> "python" invalidates old agent & rebuilds LiveBattlePlanner
        p2_st, p2_res = _post_json(f"{base_url}/api/config", {"instance_id": inst_id, "ppo_backend": "python"})
        assert p2_st == 200 and p2_res["ok"] is True
        assert p2_res["config"]["ppo_backend"] == "python"
        _assert_ppo_engine_contract(p2_res["ppo_engine"], "python")

        with inst.lock:
            assert inst._agent is None, "Changing ppo_backend must invalidate cached hybrid agent immediately"
            inst.ensure_runner()
            planner_py = inst._agent.battle_planner
            assert planner_py is not planner_rust
            assert planner_py.cfg.ppo_backend == "python"
            assert inst._agent_sig[-1] == "python"

        # GET /api/config & GET /api/state reflect rebuilt planner status
        _, _, g2_raw = _get_bytes(f"{base_url}/api/config?instance_id={inst_id}")
        g2_data = json.loads(g2_raw.decode("utf-8"))
        assert g2_data["config"]["ppo_backend"] == "python"
        _assert_ppo_engine_contract(g2_data["ppo_engine"], "python")

        _, _, s2_raw = _get_bytes(f"{base_url}/api/state")
        s2_data = json.loads(s2_raw.decode("utf-8"))
        assert s2_data["active"]["config"]["ppo_backend"] == "python"
        assert s2_data["ppo_engine"]["configured_backend"] == "python"

        # 4) Switching back to "auto" rebuilds planner again
        p3_st, p3_res = _post_json(f"{base_url}/api/config", {"instance_id": inst_id, "ppo_backend": "auto"})
        assert p3_st == 200 and p3_res["config"]["ppo_backend"] == "auto"
        with inst.lock:
            inst.ensure_runner()
            planner_auto = inst._agent.battle_planner
            assert planner_auto is not planner_py
            assert planner_auto.cfg.ppo_backend == "auto"
            assert inst._agent_sig[-1] == "auto"

        # 5) Invalid ppo_backend rejected with HTTP 400
        with pytest.raises(urllib.error.HTTPError) as bad_exc:
            _post_json(f"{base_url}/api/config", {"instance_id": inst_id, "ppo_backend": "invalid_mode"})
        assert bad_exc.value.code == 400
        err_json = json.loads(bad_exc.value.read().decode("utf-8"))
        assert err_json.get("ok") is False
        assert "ppo_backend" in str(err_json.get("error") or "")
    finally:
        inst = manager.get_instance(inst_id)
        with inst.lock:
            if inst._agent is not None and hasattr(inst._agent, "close"):
                inst._agent.close()
        _post_json(f"{base_url}/api/instance/select", {"instance_id": prev_active_id})


def test_webui_frontend_ppo_backend_dom_js_css_and_api_contract(web_server):
    """Verify index.html DOM IDs/options, hif_workbench.js & app.js 1:1 API field parity, styles.css, and JS syntax."""
    base_url, _ = web_server

    h_st, _, h_raw = _get_bytes(f"{base_url}/")
    assert h_st == 200
    html_text = h_raw.decode("utf-8")

    class _SelectAndBadgeParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self._cur_select_id = None
            self.select_attrs = {}
            self.select_options = {}
            self.elements_by_id = {}

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            el_id = attr_map.get("id")
            if el_id:
                self.elements_by_id[el_id] = (tag, attr_map)
            if tag == "select" and el_id:
                self._cur_select_id = el_id
                self.select_attrs[el_id] = attr_map
                self.select_options[el_id] = []
            elif tag == "option" and self._cur_select_id:
                self.select_options[self._cur_select_id].append(attr_map.get("value"))

        def handle_endtag(self, tag):
            if tag == "select":
                self._cur_select_id = None

    parser = _SelectAndBadgeParser()
    parser.feed(html_text)

    # Both H.I.F Workbench and General Settings dropdowns & status badges exist with exact options
    for sel_id, badge_id in (
        ("hif-ppo-backend", "hif-ppo-backend-status"),
        ("set-ppo-backend", "set-ppo-backend-status"),
    ):
        assert sel_id in parser.select_options, f"Missing <select id={sel_id!r}> in index.html"
        assert parser.select_attrs[sel_id].get("name") == "ppo_backend"
        assert parser.select_options[sel_id] == ["auto", "rust", "python"], (
            f"Unexpected options for #{sel_id}: {parser.select_options[sel_id]}"
        )
        assert badge_id in parser.elements_by_id, f"Missing status badge #{badge_id} in index.html"
        b_tag, b_attrs = parser.elements_by_id[badge_id]
        assert b_tag == "span"
        assert "ppo-status-pill" in (b_attrs.get("class") or "")

    # Inspect hif_workbench.js, app.js, and styles.css against frozen API contract (#43)
    w_st, _, w_raw = _get_bytes(f"{base_url}/static/hif_workbench.js")
    a_st, _, a_raw = _get_bytes(f"{base_url}/static/app.js")
    c_st, _, c_raw = _get_bytes(f"{base_url}/static/styles.css")
    assert w_st == 200 and a_st == 200 and c_st == 200

    wb_js = w_raw.decode("utf-8")
    app_js = a_raw.decode("utf-8")
    css_text = c_raw.decode("utf-8")

    # Every ppo_engine contract key must be wired in renderPpoEngineStatus (hif_workbench.js)
    for contract_field in (
        "configured_backend",
        "rust_available",
        "rust_import_error",
        "last_train_backend",
        "last_train_elapsed_s",
        "last_train_episodes",
        "last_train_best_val",
        "last_fallback_reasons",
        "pretrain_status",
    ):
        assert contract_field in wb_js, f"Missing API contract field {contract_field!r} in hif_workbench.js"

    for token in (
        "export const PPO_BACKEND_LABELS",
        "export function renderPpoEngineStatus",
        "hif-ppo-backend",
        "hif-ppo-backend-status",
        "rc.ppo_backend",
        "st.ppo_engine",
        "ppo_backend:",
        "Rust 就绪",
        "Rust 未安装",
        "disk_cache",
        "(回退)",
    ):
        assert token in wb_js, f"Missing expected wiring token {token!r} in hif_workbench.js"

    for token in (
        "PPO_BACKEND_LABELS",
        "renderPpoEngineStatus",
        "set-ppo-backend",
        "set-ppo-backend-status",
        "cfg.ppo_backend",
        "active.ppo_engine",
        "full.ppo_engine",
        "/api/config",
        "ppo_backend:",
        "res.ppo_engine",
    ):
        assert token in app_js, f"Missing expected wiring token {token!r} in app.js"

    for css_cls in (
        ".settings-grid--engine",
        ".ppo-label-row",
        ".ppo-status-pill",
        ".ppo-status-pill--ok",
        ".ppo-status-pill--warn",
        ".ppo-status-pill--danger",
        ".ppo-status-pill--muted",
    ):
        assert css_cls in css_text, f"Missing CSS rule {css_cls!r} in styles.css"

    # Optional Node.js syntax check when node is installed in the environment
    node_bin = shutil.which("node")
    if node_bin:
        static_dir = Path("demo/web/static")
        for js_name in ("hif_workbench.js", "app.js"):
            proc = subprocess.run(
                [node_bin, "--check", str(static_dir / js_name)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"node --check failed on {js_name}: {proc.stderr}"

    assert not Path("demo/state").exists()


def _assert_ismcts_engine_contract(
    eng: dict,
    expected_ismcts_backend: str,
    *,
    expected_ppo_backend: str = "auto",
    require_rust_ismcts: bool = True,
) -> None:
    _assert_ppo_engine_contract(eng, expected_ppo_backend)
    expected_ismcts_keys = {
        "ismcts_configured_backend",
        "rust_ismcts_available",
        "last_ismcts_backend",
        "last_ismcts_elapsed_ms",
        "last_ismcts_fallback_reasons",
    }
    assert expected_ismcts_keys.issubset(set(eng.keys())), (
        f"Missing ISMCTS ppo_engine keys: {expected_ismcts_keys - set(eng.keys())}"
    )
    assert eng["ismcts_configured_backend"] == expected_ismcts_backend
    assert isinstance(eng["rust_ismcts_available"], bool)
    if require_rust_ismcts:
        assert eng["rust_ismcts_available"] is True
    assert isinstance(eng["last_ismcts_fallback_reasons"], list)


def test_hif_workbench_ismcts_backend_api_status_and_start_forwarding(web_server, monkeypatch):
    """Verify H.I.F Workbench /api/hif/state, /api/hif/config, HTTP 400 validation, and start() ismcts_backend forwarding."""
    from demo.web import hif_session

    base_url, manager = web_server
    orig_backend = manager.hif.run_config.get("ismcts_backend", "auto")
    orig_ppo_backend = manager.hif.run_config.get("ppo_backend", "auto")

    try:
        # 1) Default state exposes run_config.ismcts_backend == "auto" and live ISMCTS status fields
        st, _, raw = _get_bytes(f"{base_url}/api/hif/state")
        assert st == 200
        state0 = json.loads(raw.decode("utf-8"))
        assert state0["run_config"]["ismcts_backend"] == "auto"
        _assert_ismcts_engine_contract(state0["ppo_engine"], "auto", expected_ppo_backend=orig_ppo_backend)

        # 2) Round-trip valid values via POST /api/hif/config
        for req_val, norm_val in (("python", "python"), ("rust", "rust"), (" RUST ", "rust"), ("auto", "auto")):
            c_st, c_res = _post_json(f"{base_url}/api/hif/config", {"ismcts_backend": req_val})
            assert c_st == 200 and c_res["ok"] is True
            assert c_res["state"]["run_config"]["ismcts_backend"] == norm_val
            _assert_ismcts_engine_contract(c_res["state"]["ppo_engine"], norm_val, expected_ppo_backend=orig_ppo_backend)

            g_st, _, g_raw = _get_bytes(f"{base_url}/api/hif/state")
            assert g_st == 200
            g_state = json.loads(g_raw.decode("utf-8"))
            assert g_state["run_config"]["ismcts_backend"] == norm_val
            assert g_state["ppo_engine"]["ismcts_configured_backend"] == norm_val

        # 3) Invalid ismcts_backend returns HTTP 400 and does not overwrite valid config
        for bad_val in ("cuda", "", "wasm"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _post_json(f"{base_url}/api/hif/config", {"ismcts_backend": bad_val})
            assert exc_info.value.code == 400
            err_body = json.loads(exc_info.value.read().decode("utf-8"))
            assert err_body.get("ok") is False
            assert "ismcts_backend" in str(err_body.get("error") or "")

        _, _, after_bad_raw = _get_bytes(f"{base_url}/api/hif/state")
        assert json.loads(after_bad_raw.decode("utf-8"))["run_config"]["ismcts_backend"] == "auto"

        # 4) HifWorkbenchSession.start() forwards ismcts_backend & captures post-run ISMCTS snapshot
        captured_start_kwargs = {}

        class _FakePlanner:
            def get_ppo_backend_status(self):
                return {
                    "configured_backend": orig_ppo_backend,
                    "rust_available": True,
                    "rust_import_error": None,
                    "last_train_backend": "rust",
                    "last_train_elapsed_s": 0.42,
                    "last_train_episodes": 256,
                    "last_train_best_val": 1234567.0,
                    "last_fallback_reasons": [],
                    "pretrain_status": None,
                    "ismcts_configured_backend": "rust",
                    "rust_ismcts_available": True,
                    "last_ismcts_backend": "rust",
                    "last_ismcts_elapsed_ms": 2.35,
                    "last_ismcts_fallback_reasons": [],
                }

        class _FakeAgent:
            def __init__(self):
                self.battle_planner = _FakePlanner()

        class _FakeDB:
            def close(self):
                pass

        class _FakeRunner:
            _csv_file_handle = None
            loadout_scanner = None

            def __init__(self):
                self.agent = _FakeAgent()
                self.db = _FakeDB()
                self.stopped = False

            def run_loop(self, **kwargs):
                return []

            def stop(self):
                self.stopped = True

        def _fake_build_local_hif_runner(**kwargs):
            captured_start_kwargs.update(kwargs)
            return _FakeRunner()

        monkeypatch.setattr(hif_session, "build_local_hif_runner", _fake_build_local_hif_runner)

        c_st, _ = _post_json(f"{base_url}/api/hif/config", {"ismcts_backend": "rust"})
        assert c_st == 200

        s_st, s_res = _post_json(f"{base_url}/api/hif/start", {})
        assert s_st == 200 and s_res["ok"] is True

        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            _, _, poll_raw = _get_bytes(f"{base_url}/api/hif/state")
            poll_st = json.loads(poll_raw.decode("utf-8"))
            if not poll_st.get("running"):
                break
            time.sleep(0.05)

        assert captured_start_kwargs.get("ismcts_backend") == "rust"
        _, _, final_raw = _get_bytes(f"{base_url}/api/hif/state")
        final_st = json.loads(final_raw.decode("utf-8"))
        assert final_st["running"] is False
        eng = final_st["ppo_engine"]
        _assert_ismcts_engine_contract(eng, "rust", expected_ppo_backend=orig_ppo_backend)
        assert eng["last_ismcts_backend"] == "rust"
        assert eng["last_ismcts_elapsed_ms"] == 2.35
        assert eng["last_ismcts_fallback_reasons"] == []
    finally:
        with manager.hif.lock:
            manager.hif.run_config["ismcts_backend"] = orig_backend
            manager.hif._last_ppo_engine_snapshot = None


def test_server_config_and_state_ismcts_backend_api_and_planner_rebuild(web_server):
    """Verify /api/config, /api/state ismcts_backend round-trip, HTTP 400 validation, and LiveBattlePlanner rebuild."""
    base_url, manager = web_server
    prev_active_id = manager.active_id

    c_st, c_res = _post_json(f"{base_url}/api/instance/create", {"name": "ISMCTS Backend Verify", "plan": "logic"})
    assert c_st == 200 and c_res["ok"] is True
    inst_id = c_res["id"]

    try:
        # 1) GET /api/config & GET /api/state expose default ismcts_backend="auto" & ISMCTS status
        g_st, _, g_raw = _get_bytes(f"{base_url}/api/config?instance_id={inst_id}")
        assert g_st == 200
        g_data = json.loads(g_raw.decode("utf-8"))
        assert g_data["config"]["ismcts_backend"] == "auto"
        _assert_ismcts_engine_contract(g_data["ppo_engine"], "auto")

        s_st, _, s_raw = _get_bytes(f"{base_url}/api/state")
        assert s_st == 200
        s_data = json.loads(s_raw.decode("utf-8"))
        assert s_data["active_id"] == inst_id
        assert s_data["active"]["config"]["ismcts_backend"] == "auto"
        _assert_ismcts_engine_contract(s_data["active"]["ppo_engine"], "auto")
        assert s_data["ppo_engine"] == s_data["active"]["ppo_engine"]

        # 2) Switch to hybrid + ismcts_backend="rust", build runner, verify planner config & sig
        p_st, p_res = _post_json(
            f"{base_url}/api/config",
            {
                "instance_id": inst_id,
                "engine_mode": "hybrid",
                "ppo_episodes": 128,
                "ismcts_sims": 8,
                "ismcts_backend": "rust",
            },
        )
        assert p_st == 200 and p_res["ok"] is True
        assert p_res["config"]["engine_mode"] == "hybrid"
        assert p_res["config"]["ismcts_backend"] == "rust"
        _assert_ismcts_engine_contract(p_res["ppo_engine"], "rust")

        inst = manager.get_instance(inst_id)
        with inst.lock:
            inst.ensure_runner()
            planner_rust = inst._agent.battle_planner
            assert planner_rust.cfg.ismcts_backend == "rust"
            assert inst._agent_sig[3] == "rust"

        # 3) Switching ismcts_backend -> "python" invalidates old agent & rebuilds LiveBattlePlanner
        p2_st, p2_res = _post_json(f"{base_url}/api/config", {"instance_id": inst_id, "ismcts_backend": "python"})
        assert p2_st == 200 and p2_res["ok"] is True
        assert p2_res["config"]["ismcts_backend"] == "python"
        _assert_ismcts_engine_contract(p2_res["ppo_engine"], "python")

        with inst.lock:
            assert inst._agent is None, "Changing ismcts_backend must invalidate cached hybrid agent immediately"
            inst.ensure_runner()
            planner_py = inst._agent.battle_planner
            assert planner_py is not planner_rust
            assert planner_py.cfg.ismcts_backend == "python"
            assert inst._agent_sig[3] == "python"

        _, _, s2_raw = _get_bytes(f"{base_url}/api/state")
        s2_data = json.loads(s2_raw.decode("utf-8"))
        assert s2_data["active"]["config"]["ismcts_backend"] == "python"
        assert s2_data["ppo_engine"]["ismcts_configured_backend"] == "python"

        # 4) Switching back to "auto" rebuilds planner again
        p3_st, p3_res = _post_json(f"{base_url}/api/config", {"instance_id": inst_id, "ismcts_backend": "auto"})
        assert p3_st == 200 and p3_res["config"]["ismcts_backend"] == "auto"
        with inst.lock:
            inst.ensure_runner()
            planner_auto = inst._agent.battle_planner
            assert planner_auto is not planner_py
            assert planner_auto.cfg.ismcts_backend == "auto"
            assert inst._agent_sig[3] == "auto"

        # 5) Invalid ismcts_backend rejected with HTTP 400
        with pytest.raises(urllib.error.HTTPError) as bad_exc:
            _post_json(f"{base_url}/api/config", {"instance_id": inst_id, "ismcts_backend": "invalid_mode"})
        assert bad_exc.value.code == 400
        err_json = json.loads(bad_exc.value.read().decode("utf-8"))
        assert err_json.get("ok") is False
        assert "ismcts_backend" in str(err_json.get("error") or "")
    finally:
        inst = manager.get_instance(inst_id)
        with inst.lock:
            if inst._agent is not None and hasattr(inst._agent, "close"):
                inst._agent.close()
        _post_json(f"{base_url}/api/instance/select", {"instance_id": prev_active_id})


def test_webui_frontend_ismcts_backend_dom_js_css_and_api_contract(web_server):
    """Verify index.html ISMCTS DOM IDs/options, hif_workbench.js & app.js API parity, and styles.css."""
    base_url, _ = web_server

    h_st, _, h_raw = _get_bytes(f"{base_url}/")
    assert h_st == 200
    html_text = h_raw.decode("utf-8")

    class _SelectAndBadgeParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self._cur_select_id = None
            self.select_attrs = {}
            self.select_options = {}
            self.elements_by_id = {}

        def handle_starttag(self, tag, attrs):
            attr_map = dict(attrs)
            el_id = attr_map.get("id")
            if el_id:
                self.elements_by_id[el_id] = (tag, attr_map)
            if tag == "select" and el_id:
                self._cur_select_id = el_id
                self.select_attrs[el_id] = attr_map
                self.select_options[el_id] = []
            elif tag == "option" and self._cur_select_id:
                self.select_options[self._cur_select_id].append(attr_map.get("value"))

        def handle_endtag(self, tag):
            if tag == "select":
                self._cur_select_id = None

    parser = _SelectAndBadgeParser()
    parser.feed(html_text)

    for sel_id, badge_id in (
        ("hif-ismcts-backend", "hif-ismcts-backend-status"),
        ("set-ismcts-backend", "set-ismcts-backend-status"),
    ):
        assert sel_id in parser.select_options, f"Missing <select id={sel_id!r}> in index.html"
        assert parser.select_attrs[sel_id].get("name") == "ismcts_backend"
        assert parser.select_options[sel_id] == ["auto", "rust", "python"], (
            f"Unexpected options for #{sel_id}: {parser.select_options[sel_id]}"
        )
        assert badge_id in parser.elements_by_id, f"Missing status badge #{badge_id} in index.html"
        b_tag, b_attrs = parser.elements_by_id[badge_id]
        assert b_tag == "span"
        assert "ppo-status-pill" in (b_attrs.get("class") or "")

    w_st, _, w_raw = _get_bytes(f"{base_url}/static/hif_workbench.js")
    a_st, _, a_raw = _get_bytes(f"{base_url}/static/app.js")
    c_st, _, c_raw = _get_bytes(f"{base_url}/static/styles.css")
    assert w_st == 200 and a_st == 200 and c_st == 200

    wb_js = w_raw.decode("utf-8")
    app_js = a_raw.decode("utf-8")
    css_text = c_raw.decode("utf-8")

    for contract_field in (
        "ismcts_configured_backend",
        "rust_ismcts_available",
        "last_ismcts_backend",
        "last_ismcts_elapsed_ms",
        "last_ismcts_fallback_reasons",
    ):
        assert contract_field in wb_js, f"Missing ISMCTS contract field {contract_field!r} in hif_workbench.js"

    for token in (
        "export const ISMCTS_BACKEND_LABELS",
        "export function renderIsmctsEngineStatus",
        "hif-ismcts-backend",
        "hif-ismcts-backend-status",
        "rc.ismcts_backend",
        "ismcts_backend:",
        "上次搜索:",
    ):
        assert token in wb_js, f"Missing expected ISMCTS wiring token {token!r} in hif_workbench.js"

    for token in (
        "ISMCTS_BACKEND_LABELS",
        "renderIsmctsEngineStatus",
        "set-ismcts-backend",
        "set-ismcts-backend-status",
        "cfg.ismcts_backend",
        "ismcts_backend:",
    ):
        assert token in app_js, f"Missing expected ISMCTS wiring token {token!r} in app.js"

    assert ".settings-row--full" in css_text
    assert not Path("demo/state").exists()


def test_hif_configs_subfolder_save_catalog_import_and_persistence(tmp_path):
    """Verify configs/ saving, catalog listing, filename import, and runtime settings persistence."""
    logs_dir = tmp_path / "logs"
    configs_dir = tmp_path / "configs"
    httpd, manager = create_web_server(
        host="127.0.0.1",
        port=0,
        auto_preview=False,
        logs_dir=logs_dir,
        configs_dir=configs_dir,
        persist_runtime_settings=True,
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        # Select idol and update settings -> persisted to configs/hif_autosave.json & configs/app_settings.json
        st_sel, _ = _post_json(
            f"{base_url}/api/hif/select-idol",
            {"plan": "logic", "p_idol_id": 163, "auto_seed_signature": True},
        )
        assert st_sel == 200
        assert (configs_dir / "hif_autosave.json").is_file()

        st_cfg, _ = _post_json(
            f"{base_url}/api/config",
            {"ppo_backend": "rust", "ismcts_backend": "rust", "ppo_episodes": 1200},
        )
        assert st_cfg == 200
        assert (configs_dir / "app_settings.json").is_file()

        # Save explicit config into configs/ subfolder via /api/hif/save-config-file
        st_save, save_res = _post_json(
            f"{base_url}/api/hif/save-config-file",
            {"filename": "my_misuzu_test.json"},
        )
        assert st_save == 200 and save_res["ok"] is True
        assert save_res["filename"] == "my_misuzu_test.json"
        saved_file = configs_dir / "my_misuzu_test.json"
        assert saved_file.is_file()

        # Catalog lists saved config in configs/ (excluding internal autosave/settings files)
        st_cat, _, raw_cat = _get_bytes(f"{base_url}/api/hif/catalog")
        assert st_cat == 200
        cat = json.loads(raw_cat.decode("utf-8"))
        assert "my_misuzu_test.json" in cat["existing_libraries"]
        assert "hif_autosave.json" not in cat["existing_libraries"]
        assert "app_settings.json" not in cat["existing_libraries"]

        # Re-import from configs/ by bare filename
        st_imp, imp_res = _post_json(
            f"{base_url}/api/hif/import-library",
            {"filename": "my_misuzu_test.json"},
        )
        assert st_imp == 200 and imp_res["ok"] is True
        assert imp_res["state"]["selected_p_idol_id"] == 163

        # Security: traversal in save-config-file must be rejected
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            _post_json(f"{base_url}/api/hif/save-config-file", {"filename": "../escape.json"})
        assert exc_bad.value.code in (400, 403)
    finally:
        manager.stop_all()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
        manager.close()

    # Restart a fresh server pointed at the same configs_dir -> restores persisted settings
    httpd2, manager2 = create_web_server(
        host="127.0.0.1",
        port=0,
        auto_preview=False,
        logs_dir=logs_dir,
        configs_dir=configs_dir,
        persist_runtime_settings=True,
    )
    try:
        assert manager2.hif.selected_p_idol_id == 163
        assert manager2.get_active().config.ppo_backend == "rust"
        assert manager2.get_active().config.ismcts_backend == "rust"
        assert manager2.get_active().config.ppo_episodes == 1200
    finally:
        manager2.close()
        httpd2.server_close()

    assert not Path("demo/state").exists()


def test_hif_workbench_hidden_tab_stats_not_overwritten_on_restart(tmp_path):
    """Regression: restarting on a Da-main idol (#174) and clicking Start/Export from Tab 1
    must never overwrite backend idol_stats with Tab 2's static HTML defaults (2400/1400/1800)."""
    js_src = (Path(__file__).resolve().parents[1] / "web" / "static" / "hif_workbench.js").read_text(
        encoding="utf-8"
    )
    # 1. refreshHifState must unconditionally sync Tab 2 stat inputs before checking activeTab === 'loadout'
    refresh_block = js_src.split("export async function refreshHifState", 1)[1].split(
        "export async function initHifWorkbench", 1
    )[0]
    sync_pos = refresh_block.find("syncIdolStatsDom(st")
    loadout_pos = refresh_block.find('if (hifState.activeTab === "loadout")')
    assert sync_pos != -1 and loadout_pos != -1 and sync_pos < loadout_pos

    # 2. Both exportHifConfigPayload and toggleRun must gate /api/hif/loadout stat pushes on idolStatsDirty
    export_block = js_src.split("export async function exportHifConfigPayload", 1)[1].split(
        "export async function importHifConfigData", 1
    )[0]
    assert "if (hifState.idolStatsDirty)" in export_block
    assert "hifState.memoryTabSynced" in export_block

    toggle_block = js_src.split("const toggleRun = async () =>", 1)[1].split(
        'byId("btn-hif-launch")', 1
    )[0]
    assert "if (hifState.idolStatsDirty)" in toggle_block
    assert "hifState.memoryTabSynced" in toggle_block

    # 3. Backend persistence round-trip for #174 (Da>Vi>Vo) keeps is_custom_stat_order=False across restart
    logs_dir = tmp_path / "logs"
    configs_dir = tmp_path / "configs"
    httpd, manager = create_web_server(
        host="127.0.0.1",
        port=0,
        auto_preview=False,
        logs_dir=logs_dir,
        configs_dir=configs_dir,
        persist_runtime_settings=True,
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        st_sel, sel_res = _post_json(
            f"{base_url}/api/hif/select-idol",
            {"plan": "logic", "p_idol_id": 174, "auto_seed_signature": True},
        )
        assert st_sel == 200
        assert sel_res["state"]["idol_stats"] == {"dance": 2400, "visual": 1800, "vocal": 1400}
        assert sel_res["state"]["effective_stat_order"] == ["dance", "visual", "vocal"]
        assert sel_res["state"]["is_custom_stat_order"] is False
    finally:
        manager.stop_all()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
        manager.close()

    httpd2, manager2 = create_web_server(
        host="127.0.0.1",
        port=0,
        auto_preview=False,
        logs_dir=logs_dir,
        configs_dir=configs_dir,
        persist_runtime_settings=True,
    )
    try:
        st2 = manager2.hif.get_state()
        assert st2["selected_p_idol_id"] == 174
        assert st2["idol_stats"] == {"dance": 2400, "visual": 1800, "vocal": 1400}
        assert st2["effective_stat_order"] == ["dance", "visual", "vocal"]
        assert st2["is_custom_stat_order"] is False
    finally:
        manager2.close()
        httpd2.server_close()


def test_static_and_asset_mime_types_ignore_polluted_windows_registry(monkeypatch):
    """Regression for GitHub issue #2: Windows HKCU\\Software\\Classes\\.js Content Type=text/plain
    must never make /static/app.js or other static/asset responses fail browser strict MIME checks."""
    import mimetypes
    from demo.web.server import _guess_static_content_type

    monkeypatch.setattr(mimetypes, "guess_type", lambda _path: ("text/plain", None))

    # Helper checks across common web types (including uppercase suffixes)
    assert _guess_static_content_type(Path("app.js")) == "text/javascript; charset=utf-8"
    assert _guess_static_content_type(Path("APP.JS")) == "text/javascript; charset=utf-8"
    assert _guess_static_content_type(Path("mod.mjs")) == "text/javascript; charset=utf-8"
    assert _guess_static_content_type(Path("styles.css")) == "text/css; charset=utf-8"
    assert _guess_static_content_type(Path("index.html")) == "text/html; charset=utf-8"
    assert _guess_static_content_type(Path("data.json")) == "application/json; charset=utf-8"
    assert _guess_static_content_type(Path("icon.svg")) == "image/svg+xml"
    assert _guess_static_content_type(Path("card.PNG")) == "image/png"
    assert _guess_static_content_type(Path("img.webp")) == "image/webp"
    assert _guess_static_content_type(Path("font.woff2")) == "font/woff2"
    assert _guess_static_content_type(Path("sim.wasm")) == "application/wasm"
    # Unknown extension falls back to mimetypes.guess_type / application/octet-stream
    assert _guess_static_content_type(Path("notes.customext")) == "text/plain"
    monkeypatch.setattr(mimetypes, "guess_type", lambda _path: (None, None))
    assert _guess_static_content_type(Path("blob.unknownbin")) == "application/octet-stream"

    # Re-poison mimetypes.guess_type and verify live HTTP responses
    monkeypatch.setattr(mimetypes, "guess_type", lambda _path: ("text/plain", None))

    httpd, manager = create_web_server(host="127.0.0.1", port=0, auto_preview=False)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        for path, expected_ctype in (
            ("/static/app.js", "text/javascript; charset=utf-8"),
            ("/static/hif_workbench.js", "text/javascript; charset=utf-8"),
            ("/static/styles.css", "text/css; charset=utf-8"),
            ("/static/index.html", "text/html; charset=utf-8"),
        ):
            status, headers, body = _get_bytes(f"{base_url}{path}")
            assert status == 200
            assert headers.get("Content-Type") == expected_ctype
            assert len(body) > 0

        # /assets/ PNG must also return image/png instead of text/plain
        cards_dir = Path(__file__).resolve().parents[2] / "cards"
        sample_png = next(cards_dir.glob("*.png"), None)
        if sample_png is not None:
            status_a, headers_a, body_a = _get_bytes(f"{base_url}/assets/cards/{sample_png.name}")
            assert status_a == 200
            assert headers_a.get("Content-Type") == "image/png"
            assert body_a.startswith(b"\x89PNG")

        # /favicon.ico returns cleanly without 404 console noise
        status_fav, _headers_fav, _body_fav = _get_bytes(f"{base_url}/favicon.ico")
        assert status_fav in (200, 204)
    finally:
        manager.stop_all()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
        manager.close()








