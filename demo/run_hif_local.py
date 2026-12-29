"""Local zero-LLM H.I.F 本戦 end-to-end automation CLI (MuMu IPC / ADB + Maskable PPO + SO-ISMCTS)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import logging
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Optional

import cv2

from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.hif_catalog import ProducePreferences
from demo.env_bootstrap import get_configs_dir, get_logs_dir
from demo.maa_bridge.adb_controller import AdbConfig, AdbController
from demo.maa_bridge.mumu_ipc_controller import MuMuIpcConfig, MuMuIpcController
from demo.maa_bridge.runner import GakumasRunner, StepResult
from demo.sim.live_battle_planner import (
    LiveBattlePlannerConfig,
    VALID_ISMCTS_BACKENDS,
    VALID_PPO_BACKENDS,
    normalize_ismcts_backend,
    normalize_ppo_backend,
)
from demo.vision.loadout_scanner import HifLoadoutScanner

logger = logging.getLogger(__name__)


def _parse_host_port(addr: str) -> tuple[str, int]:
    if ":" in addr:
        host, port_str = addr.rsplit(":", 1)
        return host.strip(), int(port_str.strip())
    return addr.strip(), 5555


def _resolve_output_path(raw: Optional[str], default_dir: Path, default_name: str) -> str:
    """Resolve an output path, placing bare filenames inside `default_dir`."""
    default_dir.mkdir(parents=True, exist_ok=True)
    cleaned = str(raw or "").strip()
    if not cleaned:
        return str((default_dir / default_name).resolve())
    p = Path(cleaned)
    if not p.is_absolute() and p.parent == Path("."):
        return str((default_dir / p.name).resolve())
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def close_runner_outputs(runner: Any) -> None:
    """Safely detach and close any per-run log handler and CSV file handle attached to `runner`."""
    run_log_handler = getattr(runner, "_run_log_handler", None)
    if run_log_handler is not None:
        try:
            logging.getLogger().removeHandler(run_log_handler)
        except Exception:
            pass
        try:
            run_log_handler.flush()
            run_log_handler.close()
        except Exception:
            pass
        try:
            runner._run_log_handler = None
        except Exception:
            pass

    csv_fh = getattr(runner, "_csv_file_handle", None)
    if csv_fh is not None:
        try:
            csv_fh.close()
        except Exception:
            pass
        try:
            runner._csv_file_handle = None
        except Exception:
            pass


def build_local_hif_runner(
    *,
    controller_mode: str = "mumu_ipc",  # 'mumu_ipc' | 'adb'
    mumu_path: Optional[str] = None,
    mumu_instance_index: int = 0,
    mumu_display_id: int = 0,
    humanize_input: bool = True,
    adb_addr: str = "192.168.0.115:5555",
    adb_path: Optional[str] = None,
    plan: str = "logic",
    scenario_id: str = "hif_honsen",
    p_idol_id: Optional[int] = None,
    loadout_mode: str = "auto",  # 'auto' | 'manual' | 'hybrid'
    ppo_episodes: int = 2000,
    ppo_backend: str = "auto",  # 'auto' | 'rust' | 'python'
    ismcts_backend: str = "auto",  # 'auto' | 'rust' | 'python'
    ismcts_sims: int = 64,
    async_pretrain_after_shop: bool = True,
    initial_library: Optional[str] = None,
    initial_loadout_dict: Optional[Dict[str, Any]] = None,
    preferences: Optional[Dict[str, Any]] = None,
    library_out: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    debug_dir: Optional[str] = None,
    csv_out: Optional[str] = None,
    log_out: Optional[str] = None,
    on_step_callback: Optional[Callable[[StepResult], None]] = None,
    on_frame_callback: Optional[Callable[[Any], None]] = None,
) -> GakumasRunner:
    """Construct a local zero-LLM GakumasRunner wired with HifLoadoutScanner and PPO+ISMCTS."""
    db = GakumasDB("gakumas_library.db")
    ctrl_mode = (controller_mode or "mumu_ipc").strip().lower()
    if ctrl_mode not in ("mumu_ipc", "adb"):
        raise ValueError(f"Unsupported controller_mode: {controller_mode!r} (expected 'mumu_ipc' or 'adb')")

    if ctrl_mode == "mumu_ipc":
        controller = MuMuIpcController(
            MuMuIpcConfig(
                mumu_path=str(mumu_path).strip() if mumu_path else None,
                instance_index=max(0, int(mumu_instance_index)),
                display_id=max(0, int(mumu_display_id)),
                humanize=bool(humanize_input),
            )
        )
    else:
        host, port = _parse_host_port(adb_addr)
        default_sdk_adb = Path(r"C:\Users\josha\AppData\Local\Android\Sdk\platform-tools\adb.exe")
        resolved_adb_path = adb_path or (str(default_sdk_adb) if default_sdk_adb.exists() else None)
        controller = AdbController(
            AdbConfig(
                host=host,
                port=port,
                adb_path=resolved_adb_path,
                prefer_maa=True,
            )
        )
    if on_frame_callback is not None:
        orig_screencap = controller.screencap

        def _wrapped_screencap():
            frame = orig_screencap()
            if frame is not None and frame.size > 0:
                try:
                    on_frame_callback(frame)
                except Exception:
                    pass
            return frame

        controller.screencap = _wrapped_screencap  # type: ignore[method-assign]

    seed_data: Optional[Dict[str, Any]] = None
    if initial_loadout_dict and isinstance(initial_loadout_dict, dict):
        seed_data = dict(initial_loadout_dict)
    elif initial_library:
        init_path = Path(initial_library)
        if not init_path.exists() and not init_path.is_absolute() and init_path.parent == Path("."):
            cfg_cand = get_configs_dir(create=False) / init_path.name
            if cfg_cand.is_file():
                init_path = cfg_cand
        if init_path.exists():
            seed_data = json.loads(init_path.read_text(encoding="utf-8"))

    mode_l = (loadout_mode or "auto").strip().lower()
    if mode_l not in ("auto", "manual", "hybrid"):
        mode_l = "auto"

    # Web-exported config JSONs have initial_loadout_captured=False (only signature cards + memories + preferences):
    # keep HifLoadoutScanner active in hybrid mode unless user explicitly forced manual mode.
    seed_is_unscanned_config = bool(
        seed_data is not None and seed_data.get("initial_loadout_captured") is False
    )
    if seed_is_unscanned_config and mode_l == "auto":
        mode_l = "hybrid"

    effective_prefs_raw = preferences
    if not effective_prefs_raw and seed_data and isinstance(seed_data.get("preferences"), dict):
        effective_prefs_raw = seed_data["preferences"]
    prefs_obj = ProducePreferences.from_dict(effective_prefs_raw)

    init_plan_hint = str(((seed_data or {}).get("plan")) or plan or "logic").lower()
    scanner = None if mode_l == "manual" else HifLoadoutScanner(db=db, plan=init_plan_hint)
    if scanner is not None and hasattr(scanner.reco, "set_banned_drink_ids"):
        scanner.reco.set_banned_drink_ids(prefs_obj.banned_drink_ids)

    agent = LocalHybridDecisionAgent(
        db=db,
        planner_cfg=LiveBattlePlannerConfig(
            ppo_episodes=ppo_episodes,
            ppo_backend=normalize_ppo_backend(ppo_backend),
            ismcts_backend=normalize_ismcts_backend(ismcts_backend),
            ismcts_simulations=ismcts_sims,
            async_pretrain_after_shop=bool(async_pretrain_after_shop),
        ),
        library_out_path=library_out,
        preferences=prefs_obj,
    )

    saved_seed_stats = (
        {str(k): int(v or 0) for k, v in seed_data["idol_stats"].items()}
        if (seed_data and isinstance(seed_data.get("idol_stats"), dict))
        else None
    )
    if saved_seed_stats and max(saved_seed_stats.values(), default=0) > 0:
        seed_pid_for_stats = (
            int(seed_data["p_idol_id"])
            if seed_data and seed_data.get("p_idol_id") is not None
            else p_idol_id
        )
        agent.set_configured_idol_stats(saved_seed_stats, p_idol_id=seed_pid_for_stats)

    dbg_path = Path(debug_dir) if debug_dir else None
    if dbg_path is not None:
        dbg_path.mkdir(parents=True, exist_ok=True)
    saved_battle_tags: set[str] = set()
    saved_ui_dbg_count = [0]
    last_captured_frame: list[Any] = [None]

    orig_screencap_for_dbg = controller.screencap

    def _capture_tracking_screencap():
        frame = orig_screencap_for_dbg()
        if frame is not None and getattr(frame, "size", 0) > 0:
            last_captured_frame[0] = frame
        return frame

    controller.screencap = _capture_tracking_screencap  # type: ignore[method-assign]

    run_log_handler: Optional[logging.FileHandler] = None
    if log_out:
        log_path = Path(log_out)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        run_log_handler = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
        run_log_handler.setLevel(logging.INFO)
        run_log_handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root_logger = logging.getLogger()
        if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)
        root_logger.addHandler(run_log_handler)

    step_logger = logging.getLogger("demo.run_hif_local")

    csv_fh = None
    csv_writer = None
    if csv_out:
        csv_path = Path(csv_out)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_fh = open(csv_path, "w", encoding="utf-8-sig", newline="")
        csv_writer = csv.writer(csv_fh)
        csv_writer.writerow([
            "step",
            "timestamp",
            "scene",
            "week",
            "turn",
            "turns_remaining",
            "stamina",
            "max_stamina",
            "genki",
            "score",
            "target_score",
            "good_impression",
            "motivation",
            "good_condition",
            "perfect_condition",
            "concentration",
            "buff_hud_occluded",
            "p_points",
            "vocal",
            "dance",
            "visual",
            "hand_cards",
            "drinks",
            "action_type",
            "action_name",
            "action_card_id",
            "action_desc",
            "decision_source",
            "decision_reason",
            "deck_count",
            "deck_ids",
            "week_activity",
            "click_coords",
        ])
        csv_fh.flush()

    def _on_step(res) -> None:
        obs = res.observation
        act = res.action_taken
        dec = res.decision
        wk_note = (
            f" | {obs.week_activity}"
            if obs is not None and obs.scene_type in ("skip", "popup") and obs.score > 0 and obs.week_activity
            else ""
        )
        step_line = (
            f"[Step {res.step_idx:03d}] scene={res.scene_type} W{obs.week if obs else '?'} "
            f"HP={obs.stamina if obs else '?'}/{obs.max_stamina if obs else '?'} "
            f"T={obs.turn if obs else '?'}/rem={obs.turns_remaining if obs else '?'} "
            f"S={obs.score if obs else 0} | {act.description if act else 'WAIT'} | "
            f"{dec.reason if dec else ''}{wk_note}"
        )
        print(step_line, flush=True)
        if run_log_handler is not None:
            step_logger.info("%s", step_line)
        if csv_writer is not None and csv_fh is not None:
            buffs = (obs.buffs or {}) if obs is not None else {}
            stats = (obs.idol_stats or {}) if obs is not None else {}
            act_payload = (act.payload or {}) if act is not None else {}
            hand_str = "; ".join(
                f"#{c.card_id} {c.name}(p={int(bool(c.playable))},vp={getattr(c, 'visual_playable', None)})"
                for c in ((obs.cards if obs is not None else None) or [])
            )
            drinks_str = "; ".join(
                f"#{d.drink_id} {d.name}"
                for d in ((obs.drinks if obs is not None else None) or [])
            )
            deck_list = list(getattr(runner.tracker, "produce_deck", []) or [])
            csv_writer.writerow([
                res.step_idx,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                res.scene_type,
                obs.week if obs is not None else "",
                obs.turn if obs is not None else "",
                obs.turns_remaining if obs is not None else "",
                obs.stamina if obs is not None else "",
                obs.max_stamina if obs is not None else "",
                obs.genki if obs is not None else "",
                obs.score if obs is not None else "",
                obs.target_score if obs is not None else "",
                buffs.get("goodImpressionTurns", ""),
                buffs.get("motivation", ""),
                buffs.get("goodConditionTurns", ""),
                buffs.get("perfectConditionTurns", ""),
                buffs.get("concentration", ""),
                bool(getattr(obs, "buff_hud_occluded", False)) if obs is not None else "",
                obs.p_points if obs is not None else "",
                stats.get("vocal", ""),
                stats.get("dance", ""),
                stats.get("visual", ""),
                hand_str,
                drinks_str,
                act.action_type if act is not None else "wait",
                act_payload.get("name", "") if act is not None else "",
                act_payload.get("card_id", "") if act is not None else "",
                act.description if act is not None else "WAIT",
                dec.source if dec is not None else "",
                dec.reason if dec is not None else "",
                len(deck_list),
                ",".join(str(x) for x in deck_list),
                obs.week_activity if obs is not None else "",
                f"{res.click_coords[0]},{res.click_coords[1]}" if res.click_coords else "",
            ])
            csv_fh.flush()
        if dbg_path is not None and obs is not None:
            if obs.scene_type == "battle_turn":
                tag = f"W{obs.week}_rem{obs.turns_remaining}"
                if tag not in saved_battle_tags:
                    saved_battle_tags.add(tag)
                    try:
                        raw = last_captured_frame[0] if last_captured_frame[0] is not None else controller.screencap()
                        if raw is not None and raw.size > 0:
                            cv2.imwrite(str(dbg_path / f"battle_{tag}_step{res.step_idx:03d}.png"), cv2.cvtColor(raw, cv2.COLOR_RGB2BGR))
                    except Exception:
                        pass
            elif obs.scene_type in ("card_reward", "shop") and saved_ui_dbg_count[0] < 60:
                saved_ui_dbg_count[0] += 1
                try:
                    raw = last_captured_frame[0]
                    if raw is not None and getattr(raw, "size", 0) > 0:
                        bgr = cv2.cvtColor(raw.copy(), cv2.COLOR_RGB2BGR)
                        if res.click_bbox is not None:
                            cb = res.click_bbox
                            cv2.rectangle(bgr, (cb.xmin, cb.ymin), (cb.xmax, cb.ymax), (0, 230, 120), 2)
                        if res.click_coords:
                            cx, cy = int(res.click_coords[0]), int(res.click_coords[1])
                            cv2.circle(bgr, (cx, cy), 14, (0, 0, 255), 3)
                            cv2.drawMarker(bgr, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
                        cv2.imwrite(str(dbg_path / f"{obs.scene_type}_W{obs.week}_step{res.step_idx:03d}.png"), bgr)
                except Exception:
                    pass
        if on_step_callback is not None:
            try:
                on_step_callback(res)
            except Exception:
                pass

    hooks_raw = (seed_data.get("card_memory_hooks") or {}) if seed_data else {}
    manual_hooks_int = {
        int(k): dict(v)
        for k, v in hooks_raw.items()
        if isinstance(v, dict)
    }
    custs_raw = (seed_data.get("card_customizations") or {}) if seed_data else {}
    manual_custs_int = {
        int(k): dict(v)
        for k, v in custs_raw.items()
        if isinstance(v, dict)
    }
    manual_slots = list(seed_data.get("memory_slots") or []) if seed_data else []
    manual_passives = list(seed_data.get("memory_passives") or []) if seed_data else []

    init_pid_arg = (
        int(seed_data["p_idol_id"])
        if seed_data and seed_data.get("p_idol_id") is not None
        else p_idol_id
    )
    init_plan_arg = str((seed_data.get("plan") if seed_data else None) or plan).lower()

    runner = GakumasRunner(
        mode=ctrl_mode,
        controller=controller,
        agent=agent,
        db=db,
        plan=init_plan_arg,
        scenario_id=scenario_id,
        p_idol_id=init_pid_arg,
        session_mode=False,
        checkpoint_path=checkpoint_path,
        loadout_scanner=scanner,
        loadout_library_path=library_out,
        manual_memory_hooks=manual_hooks_int,
        manual_card_customizations=manual_custs_int,
        manual_memory_slots=manual_slots,
        manual_memory_passives=manual_passives,
        idle_blank_tap_seconds=60.0,
        on_step_completed=_on_step,
    )
    runner._csv_file_handle = csv_fh
    runner._run_log_handler = run_log_handler
    if hasattr(runner.scene_routing_reco, "set_banned_drink_ids"):
        runner.scene_routing_reco.set_banned_drink_ids(prefs_obj.banned_drink_ids)

    if seed_data is not None:
        if mode_l == "manual" or (
            initial_library and Path(initial_library).exists() and not seed_is_unscanned_config and mode_l != "hybrid"
        ):
            runner.tracker.set_initial_loadout(
                p_idol_id=init_pid_arg,
                plan=init_plan_arg,
                recommended_effect=seed_data.get("recommended_effect"),
                deck_ids=[int(cid) for cid in (seed_data.get("deck_ids") or []) if cid],
                p_items=list(seed_data.get("p_items") or []),
                card_memory_hooks=manual_hooks_int,
                card_customizations=manual_custs_int,
                memory_slots=manual_slots,
                memory_passives=manual_passives,
                db=db,
            )
            runner.plan = init_plan_arg
            reco_inner = (
                getattr(runner.scene_routing_reco, "_live_recognizer", None)
                or getattr(runner.scene_routing_reco, "recognizer", None)
            )
            if reco_inner is not None and hasattr(reco_inner, "plan"):
                reco_inner.plan = init_plan_arg
            saved_stats = seed_data.get("idol_stats")
            if isinstance(saved_stats, dict) and max((int(v or 0) for v in saved_stats.values()), default=0) > 0:
                clean_stats = {str(k): int(v or 0) for k, v in saved_stats.items()}
                runner.tracker.set_configured_idol_stats(clean_stats, p_idol_id=init_pid_arg, db=db)
                agent.set_configured_idol_stats(clean_stats, p_idol_id=init_pid_arg)
                logger.info(
                    "Configured idol_stats (manual): p_idol=%s stats=%s custom_order=%s",
                    init_pid_arg,
                    clean_stats,
                    runner.tracker.preferred_stat_order,
                )
                if max(clean_stats.values(), default=0) > 300:
                    runner.tracker.idol_stats = dict(clean_stats)
                    if reco_inner is not None and hasattr(reco_inner, "_last_stats"):
                        reco_inner._last_stats = dict(clean_stats)
            if init_pid_arg is not None:
                runner.p_idol_id = int(init_pid_arg)
                if hasattr(runner.scene_routing_reco, "set_p_idol_id"):
                    runner.scene_routing_reco.set_p_idol_id(runner.p_idol_id)
            runner._flush_produce_library()
        elif mode_l in ("hybrid", "auto"):
            # Keep auto-scanner active at produce_setup, while ALWAYS seeding manual idol/memories/slots/passives/customizations
            if init_pid_arg is not None:
                runner.p_idol_id = int(init_pid_arg)
                runner.tracker.p_idol_id = int(init_pid_arg)
                if hasattr(runner.scene_routing_reco, "set_p_idol_id"):
                    runner.scene_routing_reco.set_p_idol_id(int(init_pid_arg))
                p_row_seed = db.get_p_idol_by_id(int(init_pid_arg)) if hasattr(db, "get_p_idol_by_id") else None
                if p_row_seed and p_row_seed.get("recommended_effect"):
                    runner.tracker.recommended_effect = str(p_row_seed["recommended_effect"])
                elif seed_data.get("recommended_effect"):
                    runner.tracker.recommended_effect = str(seed_data["recommended_effect"])
            elif seed_data.get("recommended_effect"):
                runner.tracker.recommended_effect = str(seed_data["recommended_effect"])
            runner.tracker.memory_slots = [dict(s) for s in manual_slots if isinstance(s, dict)]
            runner.tracker.memory_passives = [dict(p) for p in manual_passives if isinstance(p, dict)]
            if manual_hooks_int or manual_custs_int:
                runner.tracker.merge_manual_memory_hooks(
                    hooks=manual_hooks_int,
                    card_customizations=manual_custs_int,
                )
            saved_stats = seed_data.get("idol_stats")
            if isinstance(saved_stats, dict) and max((int(v or 0) for v in saved_stats.values()), default=0) > 0:
                clean_stats = {str(k): int(v or 0) for k, v in saved_stats.items()}
                runner.tracker.set_configured_idol_stats(clean_stats, p_idol_id=init_pid_arg, db=db)
                agent.set_configured_idol_stats(clean_stats, p_idol_id=init_pid_arg)
                logger.info(
                    "Configured idol_stats (%s): p_idol=%s stats=%s custom_order=%s",
                    mode_l,
                    init_pid_arg,
                    clean_stats,
                    runner.tracker.preferred_stat_order,
                )
                if max(clean_stats.values(), default=0) > 300:
                    runner.tracker.idol_stats = dict(clean_stats)

    return runner


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run zero-LLM local H.I.F 本戦 automation via MuMu IPC or ADB.")
    parser.add_argument(
        "--controller-mode",
        default="mumu_ipc",
        choices=("mumu_ipc", "adb"),
        help="Input/capture backend: mumu_ipc (default, zero-ADB host IPC) or adb",
    )
    parser.add_argument("--mumu-path", default=None, help="MuMu install root or external_renderer_ipc.dll path (auto-detected when omitted)")
    parser.add_argument("--mumu-index", type=int, default=0, help="MuMu multi-instance VM index (default: 0)")
    parser.add_argument("--mumu-display-id", type=int, default=0, help="MuMu display ID (default: 0)")
    parser.add_argument("--no-humanize", action="store_true", help="Disable humanized touch jitter/timing on MuMu IPC")
    parser.add_argument("--adb", default="192.168.0.115:5555", help="ADB host:port (used when --controller-mode adb)")
    parser.add_argument("--adb-path", default=None, help="Explicit adb.exe path")
    parser.add_argument("--plan", default="logic", help="Initial idol plan fallback (logic/sense/anomaly)")
    parser.add_argument("--scenario", default="hif_honsen", help="Produce scenario ID")
    parser.add_argument("--max-steps", type=int, default=400, help="Maximum loop steps")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between steps in seconds")
    parser.add_argument("--ppo-episodes", type=int, default=2000, help="PPO training episodes per battle")
    parser.add_argument(
        "--ppo-backend",
        default="auto",
        choices=VALID_PPO_BACKENDS,
        help="PPO training engine: auto (Rust preferred w/ Python fallback), rust (forced Rust), or python (pure NumPy)",
    )
    parser.add_argument(
        "--ismcts-backend",
        default="auto",
        choices=VALID_ISMCTS_BACKENDS,
        help="SO-ISMCTS search engine: auto (Rust preferred w/ Python fallback), rust (forced Rust), or python (pure Python)",
    )
    parser.add_argument("--ismcts-sims", type=int, default=64, help="SO-ISMCTS simulations per battle decision")
    parser.add_argument("--no-async-pretrain", action="store_true", help="Disable post-shop background subprocess PPO pretraining")
    parser.add_argument("--initial-library", default=None, help="Optional initial produce library or Web config JSON")
    parser.add_argument("--loadout-mode", default="auto", choices=("auto", "hybrid", "manual"), help="Loadout capture mode (auto/hybrid/manual)")
    parser.add_argument("--library-out", default=None, help="Optional JSON output path for scanned produce library (defaults to configs/produce_library_*.json)")
    parser.add_argument("--checkpoint", default=None, help="Optional runner checkpoint JSON path")
    parser.add_argument("--debug-dir", default=None, help="Optional directory to dump battle turn screenshots")
    parser.add_argument("--csv-out", default=None, help="Optional CSV output path for per-step structured execution log (defaults to logs/hif_run_*.csv)")
    parser.add_argument("--log-out", default=None, help="Optional text log output path (defaults to logs/hif_run_*.log)")
    parser.add_argument("--no-stop-home", action="store_true", help="Do not auto-stop upon returning to Home")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    logs_dir = get_logs_dir(create=True)
    configs_dir = get_configs_dir(create=True)
    resolved_csv_out = _resolve_output_path(args.csv_out, logs_dir, f"hif_run_{args.plan}_{ts_tag}.csv")
    resolved_log_out = _resolve_output_path(args.log_out, logs_dir, f"hif_run_{args.plan}_{ts_tag}.log")
    resolved_library_out = _resolve_output_path(args.library_out, configs_dir, f"produce_library_{args.plan}_{ts_tag}.json")

    runner = build_local_hif_runner(
        controller_mode=args.controller_mode,
        mumu_path=args.mumu_path,
        mumu_instance_index=args.mumu_index,
        mumu_display_id=args.mumu_display_id,
        humanize_input=(not args.no_humanize),
        adb_addr=args.adb,
        adb_path=args.adb_path,
        plan=args.plan,
        scenario_id=args.scenario,
        loadout_mode=args.loadout_mode,
        ppo_episodes=args.ppo_episodes,
        ppo_backend=args.ppo_backend,
        ismcts_backend=args.ismcts_backend,
        ismcts_sims=args.ismcts_sims,
        async_pretrain_after_shop=(not args.no_async_pretrain),
        initial_library=args.initial_library,
        library_out=resolved_library_out,
        checkpoint_path=args.checkpoint,
        debug_dir=args.debug_dir,
        csv_out=resolved_csv_out,
        log_out=resolved_log_out,
    )
    try:
        results = runner.run_loop(
            max_steps=args.max_steps,
            delay_between_steps=args.delay,
            stop_on_home_return=(not args.no_stop_home),
        )
        print(f"Completed {len(results)} step(s). Final scene={results[-1].scene_type if results else 'none'}.")
        return 0
    finally:
        runner.stop()
        close_runner_outputs(runner)
        if hasattr(runner.agent, "close"):
            runner.agent.close()
        if runner.loadout_scanner is not None and hasattr(runner.loadout_scanner, "close"):
            runner.loadout_scanner.close()
        runner.db.close()


if __name__ == "__main__":
    raise SystemExit(main())
