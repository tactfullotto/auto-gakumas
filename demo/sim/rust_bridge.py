"""Python-to-Rust bridge for ``gakumas_sim_rs`` with automatic fallback to pure Python.

Responsibilities:
- Detect and load the compiled PyO3 extension ``gakumas_sim_rs``.
- Run Rust multi-threaded Maskable PPO training via IR v1 and hydrate a standard
  ``PolicyValueNet`` + summary dict fully compatible with ``MaskablePPOTrainer.train()``.
- Automatically fall back to pure Python ``MaskablePPOTrainer`` whenever
  ``gakumas_sim_rs`` is unavailable or ``check_rust_support(env)`` detects unsupported
  cards, P-items, opcodes, or plan mechanics.
- Expose ``RustBattleEnvWrapper``, step-by-step parity tracing, and PPO forward/backward
  differential debugging helpers for verification.
"""

from __future__ import annotations

import importlib
import json
import random
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from demo.sim.battle_simulator import BattleResult, HeadlessBattleSimulator
from demo.sim.ismcts import ISMCTSAgent, ISMCTSConfig
from demo.sim.maskable_ppo import MaskablePPOConfig, MaskablePPOTrainer, PolicyValueNet
from demo.sim.rl_env import GakumasActionCodec, GakumasBattleEnv, GakumasFeatureEncoder
from demo.sim.rust_ir import (
    IR_VERSION,
    check_rust_support,
    compile_env_to_ir_dict,
    compile_env_to_ir_json,
    compile_sim_to_ir_dict,
    extract_deterministic_reset_args,
    serialize_ismcts_config,
    serialize_sim_state_snapshot,
)

_RUST_MODULE_NAME = "gakumas_sim_rs"
_ORIG_PYTHON_PPO_TRAIN = MaskablePPOTrainer.train
_cached_module: Optional[Any] = None
_cached_import_error: Optional[str] = None
_import_attempted: bool = False


def get_rust_module(*, force_reload: bool = False) -> Optional[Any]:
    """Return the imported ``gakumas_sim_rs`` module, or ``None`` if unavailable."""
    global _cached_module, _cached_import_error, _import_attempted
    if _import_attempted and not force_reload:
        return _cached_module
    _import_attempted = True
    try:
        mod = importlib.import_module(_RUST_MODULE_NAME)
        if force_reload:
            mod = importlib.reload(mod)
        _cached_module = mod
        _cached_import_error = None
    except Exception as exc:
        _cached_module = None
        _cached_import_error = f"{type(exc).__name__}: {exc}"
    return _cached_module


def is_rust_available(*, force_reload: bool = False) -> bool:
    """Return True if the compiled ``gakumas_sim_rs`` extension is importable."""
    return get_rust_module(force_reload=force_reload) is not None


def is_rust_ismcts_available(*, force_reload: bool = False) -> bool:
    """Return True if ``gakumas_sim_rs`` is importable AND exposes ``RustISMCTSSearcher``."""
    mod = get_rust_module(force_reload=force_reload)
    return mod is not None and hasattr(mod, "RustISMCTSSearcher")


def get_rust_import_error() -> Optional[str]:
    """Return the last import error string if ``gakumas_sim_rs`` failed to import."""
    if not _import_attempted:
        get_rust_module()
    return _cached_import_error


def expected_weight_shapes(obs_dim: int, num_actions: int, hidden_dim: int) -> Dict[str, Tuple[int, ...]]:
    """Return canonical NumPy shapes for all 12 ``PolicyValueNet`` parameter tensors."""
    od = int(obs_dim)
    na = int(num_actions)
    hd = int(hidden_dim)
    return {
        "W1": (od, hd),
        "b1": (hd,),
        "ln1_g": (hd,),
        "ln1_b": (hd,),
        "W2": (hd, hd),
        "b2": (hd,),
        "ln2_g": (hd,),
        "ln2_b": (hd,),
        "Wp": (hd, na),
        "bp": (na,),
        "Wv": (hd, 1),
        "bv": (1,),
    }


def weights_dict_to_numpy(
    raw_weights: Dict[str, Any],
    obs_dim: int,
    num_actions: int,
    hidden_dim: int,
) -> Dict[str, np.ndarray]:
    """Convert Rust flat (or nested) weight lists into shaped ``float64`` NumPy arrays."""
    shapes = expected_weight_shapes(obs_dim, num_actions, hidden_dim)
    out: Dict[str, np.ndarray] = {}
    for name in PolicyValueNet.PARAM_NAMES:
        if name not in raw_weights:
            raise KeyError(f"Missing parameter {name!r} in Rust weights dict")
        arr = np.asarray(raw_weights[name], dtype=np.float64)
        want_shape = shapes[name]
        if arr.shape != want_shape:
            arr = arr.reshape(want_shape)
        out[name] = arr.copy()
    return out


def numpy_weights_to_flat_dict(weights: Dict[str, np.ndarray]) -> Dict[str, List[float]]:
    """Serialize ``PolicyValueNet`` NumPy weights into flat row-major Python float lists for PyO3."""
    return {
        name: np.ascontiguousarray(weights[name], dtype=np.float64).ravel().tolist()
        for name in PolicyValueNet.PARAM_NAMES
    }


def _train_python_fallback(
    env: GakumasBattleEnv,
    cfg: MaskablePPOConfig,
    *,
    reasons: List[str],
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[PolicyValueNet, Dict[str, Any]]:
    t0 = time.perf_counter()
    trainer = MaskablePPOTrainer(env, cfg)
    net, summary = trainer.train(progress_callback=progress_callback)
    elapsed = time.perf_counter() - t0
    summary = dict(summary)
    summary.setdefault("elapsed_s", float(elapsed))
    summary["backend"] = "python"
    summary["fallback_reasons"] = list(reasons)
    summary["ir_version"] = IR_VERSION
    return net, summary


def train_ppo_with_rust(
    env: GakumasBattleEnv,
    cfg: MaskablePPOConfig,
    *,
    num_threads: Optional[int] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    allow_fallback: bool = True,
    require_rust: bool = False,
    allow_plans: Optional[Iterable[str]] = None,
    force_reload: bool = False,
    respect_python_monkeypatch: bool = True,
) -> Tuple[PolicyValueNet, Dict[str, Any]]:
    """Train Maskable PPO using ``gakumas_sim_rs`` if supported, else auto-fallback to Python.

    Returns ``(PolicyValueNet, summary_dict)`` compatible with ``MaskablePPOTrainer.train()``.
    ``summary_dict`` additionally records ``backend`` (``"rust"`` or ``"python"``),
    ``elapsed_s``, ``ir_version``, and ``fallback_reasons``.
    """
    can_fallback = bool(allow_fallback) and not bool(require_rust)

    if (
        respect_python_monkeypatch
        and can_fallback
        and MaskablePPOTrainer.train is not _ORIG_PYTHON_PPO_TRAIN
    ):
        return _train_python_fallback(
            env,
            cfg,
            reasons=["python_trainer_monkeypatched"],
            progress_callback=progress_callback,
        )

    rust_mod = get_rust_module(force_reload=force_reload)
    if rust_mod is None:
        reason = f"rust_module_unavailable:{get_rust_import_error() or 'import failed'}"
        if not can_fallback:
            raise RuntimeError(f"Rust backend required but unavailable ({reason})")
        return _train_python_fallback(env, cfg, reasons=[reason], progress_callback=progress_callback)

    ir_dict, reasons = compile_env_to_ir_dict(env, ppo_cfg=cfg, strict=False, allow_plans=allow_plans)
    if reasons:
        if not can_fallback:
            raise ValueError(f"Rust backend required but environment is unsupported: {', '.join(reasons)}")
        return _train_python_fallback(env, cfg, reasons=reasons, progress_callback=progress_callback)

    ir_json = json.dumps(ir_dict, separators=(",", ":"), ensure_ascii=False)
    t0 = time.perf_counter()
    try:
        result = rust_mod.train_ppo_from_ir(ir_json, num_threads)
    except Exception as exc:
        if not can_fallback:
            raise
        return _train_python_fallback(
            env,
            cfg,
            reasons=[f"rust_runtime_error:{type(exc).__name__}: {exc}"],
            progress_callback=progress_callback,
        )
    wall_elapsed = time.perf_counter() - t0

    if isinstance(result, dict) and "weights" in result and "summary" in result:
        raw_weights, raw_summary = result["weights"], result["summary"]
    elif isinstance(result, (tuple, list)) and len(result) == 2:
        raw_weights, raw_summary = result[0], result[1]
    else:
        raise TypeError(f"Unexpected return type from gakumas_sim_rs.train_ppo_from_ir: {type(result)!r}")

    net = PolicyValueNet(
        obs_dim=env.obs_dim,
        num_actions=env.num_actions,
        hidden_dim=cfg.hidden_dim,
        seed=cfg.seed,
    )
    np_weights = weights_dict_to_numpy(raw_weights, env.obs_dim, env.num_actions, cfg.hidden_dim)
    net.set_weights(np_weights)

    history = [dict(rec) for rec in (raw_summary.get("history") or ())]
    if progress_callback is not None:
        for rec in history:
            progress_callback(rec)

    summary: Dict[str, Any] = {
        "episodes_trained": int(raw_summary.get("episodes_trained", 0)),
        "best_val_mean": float(raw_summary.get("best_val_mean", 0.0)),
        "final_val_mean": float(raw_summary.get("final_val_mean", 0.0)),
        "stopped_early": bool(raw_summary.get("stopped_early", False)),
        "elapsed_s": float(raw_summary.get("elapsed_s", wall_elapsed)),
        "wall_elapsed_s": float(wall_elapsed),
        "history": history,
        "backend": "rust",
        "fallback_reasons": [],
        "ir_version": IR_VERSION,
    }
    return net, summary


# Alias for ergonomics
train_ppo_auto = train_ppo_with_rust


class RustMaskablePPOTrainer:
    """Drop-in replacement for ``MaskablePPOTrainer`` backed by Rust with automatic Python fallback."""

    def __init__(
        self,
        env: GakumasBattleEnv,
        cfg: MaskablePPOConfig,
        *,
        num_threads: Optional[int] = None,
        allow_fallback: bool = True,
        require_rust: bool = False,
        allow_plans: Optional[Iterable[str]] = None,
    ) -> None:
        self.env = env
        self.cfg = cfg
        self.num_threads = num_threads
        self.allow_fallback = allow_fallback
        self.require_rust = require_rust
        self.allow_plans = allow_plans
        self.net: Optional[PolicyValueNet] = None
        self.last_summary: Optional[Dict[str, Any]] = None

    def check_support(self) -> Tuple[bool, List[str]]:
        if not is_rust_available():
            return False, [f"rust_module_unavailable:{get_rust_import_error() or 'import failed'}"]
        return check_rust_support(self.env, allow_plans=self.allow_plans)

    def train(
        self,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[PolicyValueNet, Dict[str, Any]]:
        net, summary = train_ppo_with_rust(
            self.env,
            self.cfg,
            num_threads=self.num_threads,
            progress_callback=progress_callback,
            allow_fallback=self.allow_fallback,
            require_rust=self.require_rust,
            allow_plans=self.allow_plans,
        )
        self.net = net
        self.last_summary = summary
        return net, summary

    def evaluate_greedy(self, seeds: List[int]) -> Dict[str, float]:
        if self.net is None:
            raise RuntimeError("Trainer has no trained PolicyValueNet yet; call train() first")
        py_trainer = MaskablePPOTrainer(self.env, self.cfg)
        py_trainer.net.set_weights(self.net.get_weights())
        return py_trainer.evaluate_greedy(seeds)


class RustBattleEnvWrapper:
    """NumPy-compatible debug & parity wrapper around ``gakumas_sim_rs.RustBattleEnv``."""

    def __init__(self, ir_dict: Dict[str, Any], *, ir_json: Optional[str] = None) -> None:
        rust_mod = get_rust_module()
        if rust_mod is None:
            raise RuntimeError(f"gakumas_sim_rs is not available ({get_rust_import_error()})")
        self.ir_dict = ir_dict
        self.ir_json = ir_json if ir_json is not None else json.dumps(ir_dict, separators=(",", ":"), ensure_ascii=False)
        self._inner = rust_mod.RustBattleEnv(self.ir_json)

    @classmethod
    def from_python_env(
        cls,
        env: GakumasBattleEnv,
        *,
        allow_plans: Optional[Iterable[str]] = None,
    ) -> "RustBattleEnvWrapper":
        ir_dict, _ = compile_env_to_ir_dict(env, ppo_cfg=None, strict=True, allow_plans=allow_plans)
        ir_json = json.dumps(ir_dict, separators=(",", ":"), ensure_ascii=False)
        return cls(ir_dict, ir_json=ir_json)

    @property
    def obs_dim(self) -> int:
        return int(self._inner.obs_dim)

    @property
    def num_actions(self) -> int:
        return int(self._inner.num_actions)

    def reset(self, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        obs, mask = self._inner.reset(int(seed))
        return np.asarray(obs, dtype=np.float64), np.asarray(mask, dtype=bool)

    def reset_deterministic(
        self,
        seed: int,
        draw_pile_def_ids: Sequence[int],
        turn_schedule: Sequence[Tuple[str, float]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        sched = [(str(a), float(m)) for a, m in turn_schedule]
        obs, mask = self._inner.reset_deterministic(int(seed), [int(d) for d in draw_pile_def_ids], sched)
        return np.asarray(obs, dtype=np.float64), np.asarray(mask, dtype=bool)

    def reset_from_python_env(
        self,
        py_env: GakumasBattleEnv,
        *,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Synchronize this Rust env to the exact post-reset deck order and turn schedule of ``py_env``."""
        draw_def_ids, schedule = extract_deterministic_reset_args(py_env, self.ir_dict)
        return self.reset_deterministic(seed, draw_def_ids, schedule)

    def set_forced_random_card_def_ids(self, def_ids: Sequence[int]) -> None:
        """Queue deterministic ``def_id`` picks for upcoming ``add_random_upgraded_to_hand`` ops."""
        fn = getattr(self._inner, "set_forced_random_card_def_ids", None)
        if fn is None:
            raise AttributeError("Installed gakumas_sim_rs.RustBattleEnv does not expose set_forced_random_card_def_ids")
        fn([int(d) for d in def_ids])

    def step(self, action_id: int) -> Tuple[np.ndarray, np.ndarray, float, bool, Dict[str, Any]]:
        obs, mask, reward, done, info = self._inner.step(int(action_id))
        return (
            np.asarray(obs, dtype=np.float64),
            np.asarray(mask, dtype=bool),
            float(reward),
            bool(done),
            dict(info),
        )

    def get_obs(self) -> np.ndarray:
        return np.asarray(self._inner.get_obs(), dtype=np.float64)

    def get_mask(self) -> np.ndarray:
        return np.asarray(self._inner.get_mask(), dtype=bool)

    def get_state_json(self) -> str:
        return str(self._inner.get_state_json())

    def get_state(self) -> Dict[str, Any]:
        return json.loads(self.get_state_json())


def _normalize_metamorphosis_name(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s or s == "none":
        return "none"
    if "prep" in s:
        return "preparation"
    if "perf" in s:
        return "performance"
    return s


def _snapshot_python_state(py_env: GakumasBattleEnv) -> Dict[str, Any]:
    sim = py_env.sim
    assert sim is not None
    return {
        "turn": int(sim.turn),
        "turns_elapsed": int(sim.turns_elapsed),
        "turns_remaining": int(sim.turns_remaining),
        "extra_turns_granted": int(getattr(sim, "extra_turns_granted", 0) or 0),
        "score": int(sim.score),
        "stamina": int(sim.stamina),
        "max_stamina": int(sim.max_stamina),
        "genki": int(sim.genki),
        "consumed_genki": int(sim.consumed_genki),
        "consumed_stamina": int(sim.consumed_stamina),
        "card_uses_remaining": int(sim.card_uses_remaining),
        "turn_cards_used": int(sim.turn_cards_used),
        "cards_used": int(sim.cards_used),
        "active_cards_used": int(sim.active_cards_used),
        "double_card_effect_cards": int(sim.double_card_effect_cards),
        "metamorphosis": _normalize_metamorphosis_name(getattr(sim, "metamorphosis", None)),
        "goodImpressionTurns": int(sim.buffs.get("goodImpressionTurns", 0) or 0),
        "motivation": int(sim.buffs.get("motivation", 0) or 0),
        "halfCostTurns": int(sim.buffs.get("halfCostTurns", 0) or 0),
        "doubleCostTurns": int(sim.buffs.get("doubleCostTurns", 0) or 0),
        "doubleBuffCostTurns": int(sim.buffs.get("doubleBuffCostTurns", 0) or 0),
        "nullifyDebuff": int(sim.buffs.get("nullifyDebuff", 0) or 0),
        "nullifyGenkiTurns": int(sim.buffs.get("nullifyGenkiTurns", 0) or 0),
        "goodConditionTurns": int(sim.buffs.get("goodConditionTurns", 0) or 0),
        "perfectConditionTurns": int(sim.buffs.get("perfectConditionTurns", 0) or 0),
        "poorConditionTurns": int(sim.buffs.get("poorConditionTurns", 0) or 0),
        "concentration": int(sim.buffs.get("concentration", 0) or 0),
        "uneaseTurns": int(sim.buffs.get("uneaseTurns", 0) or 0),
        "nullifyCostCards": int(sim.buffs.get("nullifyCostCards", 0) or 0),
        "nullifyCostActiveCards": int(sim.buffs.get("nullifyCostActiveCards", 0) or 0),
        "prideTurns": int(sim.buffs.get("prideTurns", 0) or 0),
        "costReduction": int(sim.buffs.get("costReduction", 0) or 0),
        "costIncrease": int(sim.buffs.get("costIncrease", 0) or 0),
        "total_gi_effect_buff": float(sim.total_gi_effect_buff()),
        "total_gi_gain_buff": float(sim.total_gi_gain_buff()),
        "total_score_buff": float(sim.total_score_buff()),
        "total_score_debuff": float(sim.total_score_debuff()),
        "total_conc_effect_buff": float(sim.total_conc_effect_buff()),
        "total_conc_gain_buff": float(sim.total_conc_gain_buff()),
        "total_conc_addition_buff": int(sim.total_conc_addition_buff()),
        "total_gc_gain_buff": float(sim.total_gc_gain_buff()),
        "total_gc_addition_buff": int(sim.total_gc_addition_buff()),
        "extra_gi_eot_triggers": int(sim.extra_gi_eot_triggers()),
        "hand_card_ids": [int(c.cfg.card_id) for c in sim.hand],
        "exhaust_count": len(sim.exhaust_pile),
        "available_drink_ids": [int(d.drink_id) for d in sim.available_drinks],
    }


def _diff_step(
    step_idx: int,
    action_id: Optional[int],
    py_obs: np.ndarray,
    rs_obs: np.ndarray,
    py_mask: np.ndarray,
    rs_mask: np.ndarray,
    py_state: Dict[str, Any],
    rs_state: Dict[str, Any],
    *,
    py_reward: Optional[float] = None,
    rs_reward: Optional[float] = None,
    py_done: Optional[bool] = None,
    rs_done: Optional[bool] = None,
    obs_atol: float = 1e-6,
) -> Optional[Dict[str, Any]]:
    obs_diff = np.abs(py_obs - rs_obs)
    max_obs_diff = float(np.max(obs_diff)) if obs_diff.size > 0 else 0.0
    bad_obs_idx = [int(i) for i in np.flatnonzero(obs_diff > obs_atol)]

    py_only_mask = [int(i) for i in np.flatnonzero(py_mask & ~rs_mask)]
    rs_only_mask = [int(i) for i in np.flatnonzero(rs_mask & ~py_mask)]

    rs_buffs = rs_state.get("buffs") or {}
    field_diffs: Dict[str, Tuple[Any, Any]] = {}
    int_keys = (
        "turn",
        "turns_elapsed",
        "turns_remaining",
        "extra_turns_granted",
        "score",
        "stamina",
        "genki",
        "consumed_genki",
        "consumed_stamina",
        "card_uses_remaining",
        "turn_cards_used",
        "cards_used",
        "active_cards_used",
        "double_card_effect_cards",
        "extra_gi_eot_triggers",
        "total_conc_addition_buff",
        "total_gc_addition_buff",
    )
    for k in int_keys:
        if k in rs_state and int(py_state[k]) != int(rs_state[k]):
            field_diffs[k] = (py_state[k], rs_state[k])

    if "metamorphosis" in rs_state:
        rs_meta = _normalize_metamorphosis_name(rs_state["metamorphosis"])
        if py_state["metamorphosis"] != rs_meta:
            field_diffs["metamorphosis"] = (py_state["metamorphosis"], rs_meta)

    for bk in (
        "goodImpressionTurns",
        "motivation",
        "halfCostTurns",
        "doubleCostTurns",
        "doubleBuffCostTurns",
        "nullifyDebuff",
        "nullifyGenkiTurns",
        "goodConditionTurns",
        "perfectConditionTurns",
        "poorConditionTurns",
        "concentration",
        "uneaseTurns",
        "nullifyCostCards",
        "nullifyCostActiveCards",
        "prideTurns",
        "costReduction",
        "costIncrease",
    ):
        if bk in rs_buffs and int(py_state[bk]) != int(rs_buffs[bk]):
            field_diffs[f"buff.{bk}"] = (py_state[bk], rs_buffs[bk])

    for fk in (
        "total_gi_effect_buff",
        "total_gi_gain_buff",
        "total_score_buff",
        "total_score_debuff",
        "total_conc_effect_buff",
        "total_conc_gain_buff",
        "total_gc_gain_buff",
    ):
        if fk in rs_state and abs(float(py_state[fk]) - float(rs_state[fk])) > 1e-6:
            field_diffs[fk] = (py_state[fk], rs_state[fk])

    if "hand_card_ids" in rs_state and list(py_state["hand_card_ids"]) != list(rs_state["hand_card_ids"]):
        field_diffs["hand_card_ids"] = (py_state["hand_card_ids"], rs_state["hand_card_ids"])
    if "exhaust_card_ids" in rs_state and int(py_state["exhaust_count"]) != len(rs_state["exhaust_card_ids"]):
        field_diffs["exhaust_count"] = (py_state["exhaust_count"], len(rs_state["exhaust_card_ids"]))
    if "available_drink_ids" in rs_state and list(py_state["available_drink_ids"]) != list(rs_state["available_drink_ids"]):
        field_diffs["available_drink_ids"] = (py_state["available_drink_ids"], rs_state["available_drink_ids"])

    if py_reward is not None and rs_reward is not None and abs(py_reward - rs_reward) > 1e-6:
        field_diffs["reward"] = (py_reward, rs_reward)
    if py_done is not None and rs_done is not None and bool(py_done) != bool(rs_done):
        field_diffs["done"] = (py_done, rs_done)

    if bad_obs_idx or py_only_mask or rs_only_mask or field_diffs:
        return {
            "step": step_idx,
            "action_id": action_id,
            "max_obs_diff": max_obs_diff,
            "bad_obs_indices": bad_obs_idx[:20],
            "obs_samples": {i: (float(py_obs[i]), float(rs_obs[i])) for i in bad_obs_idx[:10]},
            "py_only_mask": py_only_mask,
            "rs_only_mask": rs_only_mask,
            "field_diffs": field_diffs,
        }
    return None


def run_step_parity_trace(
    py_env: GakumasBattleEnv,
    actions: Optional[Sequence[int]] = None,
    *,
    seed: int = 0,
    max_steps: int = 200,
    obs_atol: float = 1e-6,
    stop_on_first_diff: bool = False,
    allow_plans: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Run Python ``GakumasBattleEnv`` and Rust ``RustBattleEnv`` in lockstep and diff every step."""
    py_obs, py_mask = py_env.reset(seed=seed)
    rs_env = RustBattleEnvWrapper.from_python_env(py_env, allow_plans=allow_plans)
    rs_obs, rs_mask = rs_env.reset_from_python_env(py_env, seed=seed)

    diffs: List[Dict[str, Any]] = []
    d0 = _diff_step(
        0,
        None,
        py_obs,
        rs_obs,
        py_mask,
        rs_mask,
        _snapshot_python_state(py_env),
        rs_env.get_state(),
        obs_atol=obs_atol,
    )
    if d0 is not None:
        diffs.append(d0)
        if stop_on_first_diff:
            return {
                "ok": False,
                "steps_checked": 0,
                "first_diff": diffs[0],
                "diffs": diffs,
                "final_py_score": int(py_env.sim.score if py_env.sim else 0),
                "final_rs_score": int(rs_env.get_state().get("score", 0)),
            }

    done = False
    steps_checked = 0
    action_iter = list(actions) if actions is not None else None
    step_limit = len(action_iter) if action_iter is not None else int(max_steps)

    # Precompute plain pool card_id -> def_id lookup for lockstep random spawn parity (#246/#247, Drink #19)
    battle_ir = rs_env.ir_dict.get("battle") or {}
    card_defs_ir = battle_ir.get("card_defs") or []
    pool_cid_to_def_id: Dict[int, int] = {}
    for pool_key in ("random_upgraded_card_pool", "random_upgraded_ssr_pool"):
        for def_id in battle_ir.get(pool_key) or ():
            if 0 <= int(def_id) < len(card_defs_ir):
                pool_cid_to_def_id.setdefault(int(card_defs_ir[int(def_id)]["card_id"]), int(def_id))
    has_forced_spawn_hook = hasattr(rs_env._inner, "set_forced_random_card_def_ids") and bool(pool_cid_to_def_id)

    while not done and steps_checked < step_limit:
        if action_iter is not None:
            aid = int(action_iter[steps_checked])
        else:
            legal = np.flatnonzero(py_mask)
            if legal.size == 0:
                break
            aid = int(legal[0])

        prev_uids = set(py_env.sim._all_instances.keys()) if (has_forced_spawn_hook and py_env.sim is not None) else None
        py_obs, py_mask, py_rew, py_done, py_info = py_env.step(aid)
        if prev_uids is not None and py_env.sim is not None:
            new_uids = sorted(set(py_env.sim._all_instances.keys()) - prev_uids)
            if new_uids:
                forced_defs: List[int] = []
                for u in new_uids:
                    inst = py_env.sim._all_instances[u]
                    did = pool_cid_to_def_id.get(int(inst.cfg.card_id))
                    if did is not None:
                        forced_defs.append(did)
                if forced_defs:
                    rs_env.set_forced_random_card_def_ids(forced_defs)
        rs_obs, rs_mask, rs_rew, rs_done, rs_info = rs_env.step(aid)
        steps_checked += 1

        step_diff = _diff_step(
            steps_checked,
            aid,
            py_obs,
            rs_obs,
            py_mask,
            rs_mask,
            _snapshot_python_state(py_env),
            rs_env.get_state(),
            py_reward=py_rew,
            rs_reward=rs_rew,
            py_done=py_done,
            rs_done=rs_done,
            obs_atol=obs_atol,
        )
        if step_diff is not None:
            diffs.append(step_diff)
            if stop_on_first_diff:
                break
        done = py_done or rs_done

    return {
        "ok": len(diffs) == 0,
        "steps_checked": steps_checked,
        "first_diff": diffs[0] if diffs else None,
        "diffs": diffs,
        "final_py_score": int(py_env.sim.score if py_env.sim else 0),
        "final_rs_score": int(rs_env.get_state().get("score", 0)),
    }


def ppo_forward_backward_parity(
    net: PolicyValueNet,
    obs: np.ndarray,
    masks: np.ndarray,
    actions: np.ndarray,
    old_log_probs: np.ndarray,
    advantages: np.ndarray,
    returns: np.ndarray,
    *,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    huber_delta: float = 1.0,
) -> Dict[str, Any]:
    """Compare Python ``PolicyValueNet`` vs Rust ``ppo_forward_backward_debug`` on identical inputs."""
    rust_mod = get_rust_module()
    if rust_mod is None:
        raise RuntimeError(f"gakumas_sim_rs is not available ({get_rust_import_error()})")

    obs_2d = np.ascontiguousarray(obs, dtype=np.float64)
    masks_2d = np.ascontiguousarray(masks, dtype=bool)
    acts_1d = np.ascontiguousarray(actions, dtype=np.int64)
    old_lp_1d = np.ascontiguousarray(old_log_probs, dtype=np.float64)
    adv_1d = np.ascontiguousarray(advantages, dtype=np.float64)
    ret_1d = np.ascontiguousarray(returns, dtype=np.float64)

    py_logits, py_values, _ = net.forward_batch(obs_2d)
    py_stats, py_grads = net.compute_ppo_loss_and_grads(
        obs_2d,
        masks_2d,
        acts_1d,
        old_lp_1d,
        adv_1d,
        ret_1d,
        clip_eps=clip_eps,
        vf_coef=vf_coef,
        ent_coef=ent_coef,
        huber_delta=huber_delta,
    )

    flat_weights = numpy_weights_to_flat_dict(net.params)
    rs_stats, rs_grads_raw, rs_logits_flat, rs_values_list = rust_mod.ppo_forward_backward_debug(
        flat_weights,
        obs_2d.ravel().tolist(),
        masks_2d.ravel().tolist(),
        [int(a) for a in acts_1d.tolist()],
        old_lp_1d.tolist(),
        adv_1d.tolist(),
        ret_1d.tolist(),
        int(net.obs_dim),
        int(net.num_actions),
        int(net.hidden_dim),
        float(clip_eps),
        float(vf_coef),
        float(ent_coef),
        float(huber_delta),
    )

    rs_logits = np.asarray(rs_logits_flat, dtype=np.float64).reshape(py_logits.shape)
    rs_values = np.asarray(rs_values_list, dtype=np.float64).reshape(py_values.shape)
    rs_grads = weights_dict_to_numpy(rs_grads_raw, net.obs_dim, net.num_actions, net.hidden_dim)

    logits_max_diff = float(np.max(np.abs(py_logits - rs_logits)))
    values_max_diff = float(np.max(np.abs(py_values - rs_values)))
    stat_diffs = {
        k: abs(float(py_stats[k]) - float(rs_stats[k]))
        for k in py_stats
        if k in rs_stats
    }
    grad_max_diffs = {
        k: float(np.max(np.abs(py_grads[k] - rs_grads[k])))
        for k in PolicyValueNet.PARAM_NAMES
    }
    overall_max_diff = max(
        [logits_max_diff, values_max_diff, *stat_diffs.values(), *grad_max_diffs.values()],
        default=0.0,
    )
    return {
        "overall_max_diff": overall_max_diff,
        "logits_max_diff": logits_max_diff,
        "values_max_diff": values_max_diff,
        "stat_diffs": stat_diffs,
        "grad_max_diffs": grad_max_diffs,
        "py_stats": py_stats,
        "rs_stats": dict(rs_stats),
    }


_VALID_ISMCTS_BACKENDS: Tuple[str, ...] = ("auto", "rust", "python")


def _normalize_agent_backend(backend: str) -> str:
    s = str(backend or "auto").strip().lower()
    if s not in _VALID_ISMCTS_BACKENDS:
        raise ValueError(f"Invalid ismcts_backend: {backend!r} (expected one of {_VALID_ISMCTS_BACKENDS})")
    return s


def _net_weights_signature(net: Optional[PolicyValueNet]) -> Optional[Tuple[Any, ...]]:
    if net is None:
        return None
    w1 = net.params["W1"]
    bv = net.params["bv"]
    return (
        id(net),
        id(w1),
        int(w1.size),
        float(w1.flat[0]) if w1.size else 0.0,
        float(w1.flat[-1]) if w1.size else 0.0,
        float(bv.flat[0]) if bv.size else 0.0,
    )


class RustISMCTSAgent:
    """Drop-in replacement for ``ISMCTSAgent`` backed by ``gakumas_sim_rs.RustISMCTSSearcher``.

    Supports ``backend="auto"`` (Rust with automatic fallback to pure Python ``ISMCTSAgent``),
    ``backend="rust"`` (strict Rust — raises ``RuntimeError`` if unavailable or unsupported),
    and ``backend="python"`` (bypass Rust completely and run Python ``ISMCTSAgent``).
    """

    def __init__(
        self,
        codec: GakumasActionCodec,
        encoder: GakumasFeatureEncoder,
        net: Optional[PolicyValueNet] = None,
        cfg: Optional[ISMCTSConfig] = None,
        *,
        backend: str = "auto",
        allow_plans: Optional[Iterable[str]] = None,
    ) -> None:
        self.codec = codec
        self.encoder = encoder
        self.net = net
        self.cfg = cfg or ISMCTSConfig()
        self.backend = _normalize_agent_backend(backend)
        self.allow_plans = tuple(allow_plans) if allow_plans is not None else None

        self._py_agent = ISMCTSAgent(codec=codec, encoder=encoder, net=net, cfg=self.cfg)
        self._cached_battle_key: Optional[Tuple[Any, ...]] = None
        self._cached_ir_dict: Optional[Dict[str, Any]] = None
        self._cached_ir_reasons: List[str] = []
        self._cached_searcher: Optional[Any] = None
        self._cached_weights_sig: Optional[Tuple[Any, ...]] = None

        self.last_backend: Optional[str] = None
        self.last_elapsed_ms: Optional[float] = None
        self.last_fallback_reasons: List[str] = []

    def _sync_py_agent(self) -> ISMCTSAgent:
        self._py_agent.codec = self.codec
        self._py_agent.encoder = self.encoder
        self._py_agent.net = self.net
        self._py_agent.cfg = self.cfg
        return self._py_agent

    def invalidate_cache(self) -> None:
        self._cached_battle_key = None
        self._cached_ir_dict = None
        self._cached_ir_reasons = []
        self._cached_searcher = None
        self._cached_weights_sig = None

    def _battle_cache_key(self, sim: HeadlessBattleSimulator) -> Tuple[Any, ...]:
        bcfg = sim.config
        return (
            id(bcfg),
            str(bcfg.plan),
            int(bcfg.p_idol_id or 0),
            len(bcfg.deck),
            len(bcfg.drinks),
            len(bcfg.p_items),
            id(self.codec),
            id(self.encoder),
            int(self.codec.num_actions),
            int(self.encoder.obs_dim),
            float(self.cfg.score_scale),
            bool(self.cfg.prune_dominated_free_actions),
        )

    def _ensure_rust_searcher(
        self,
        sim: HeadlessBattleSimulator,
    ) -> Tuple[Optional[Any], Optional[Dict[str, Any]], List[str]]:
        if not is_rust_ismcts_available():
            err = get_rust_import_error()
            reason = (
                f"rust_module_unavailable:{err}"
                if err
                else "rust_ismcts_searcher_missing:RustISMCTSSearcher not exported by gakumas_sim_rs"
            )
            return None, None, [reason]

        bkey = self._battle_cache_key(sim)
        if self._cached_battle_key != bkey or self._cached_ir_dict is None:
            ir_dict, ir_reasons = compile_sim_to_ir_dict(
                sim,
                self.codec,
                self.encoder,
                score_scale=self.cfg.score_scale,
                prune_dominated_free_actions=self.cfg.prune_dominated_free_actions,
                strict=False,
                allow_plans=self.allow_plans,
            )
            self._cached_battle_key = bkey
            self._cached_ir_dict = ir_dict
            self._cached_ir_reasons = list(ir_reasons)
            self._cached_searcher = None
            self._cached_weights_sig = None
            if ir_reasons:
                return None, ir_dict, list(ir_reasons)

            rust_mod = get_rust_module()
            assert rust_mod is not None
            ir_json = json.dumps(ir_dict, separators=(",", ":"), ensure_ascii=False)
            flat_w = numpy_weights_to_flat_dict(self.net.params) if self.net is not None else None
            try:
                self._cached_searcher = rust_mod.RustISMCTSSearcher(ir_json, flat_w)
                self._cached_weights_sig = _net_weights_signature(self.net)
            except Exception as exc:
                self._cached_searcher = None
                return None, ir_dict, [f"rust_ismcts_init_error:{type(exc).__name__}: {exc}"]
            return self._cached_searcher, self._cached_ir_dict, []

        if self._cached_ir_reasons:
            return None, self._cached_ir_dict, list(self._cached_ir_reasons)

        if self._cached_searcher is None:
            rust_mod = get_rust_module()
            assert rust_mod is not None
            ir_json = json.dumps(self._cached_ir_dict, separators=(",", ":"), ensure_ascii=False)
            flat_w = numpy_weights_to_flat_dict(self.net.params) if self.net is not None else None
            try:
                self._cached_searcher = rust_mod.RustISMCTSSearcher(ir_json, flat_w)
                self._cached_weights_sig = _net_weights_signature(self.net)
            except Exception as exc:
                self._cached_searcher = None
                return None, self._cached_ir_dict, [f"rust_ismcts_init_error:{type(exc).__name__}: {exc}"]
            return self._cached_searcher, self._cached_ir_dict, []

        cur_sig = _net_weights_signature(self.net)
        if cur_sig != self._cached_weights_sig:
            flat_w = numpy_weights_to_flat_dict(self.net.params) if self.net is not None else None
            try:
                self._cached_searcher.set_weights(flat_w)
                self._cached_weights_sig = cur_sig
            except Exception as exc:
                return None, self._cached_ir_dict, [f"rust_ismcts_set_weights_error:{type(exc).__name__}: {exc}"]

        return self._cached_searcher, self._cached_ir_dict, []

    def _run_python_select(
        self,
        sim: HeadlessBattleSimulator,
        rng: random.Random,
        *,
        allowed_root_actions: Optional[Set[int]] = None,
        fallback_reasons: Optional[List[str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        py_agent = self._sync_py_agent()
        t0 = time.perf_counter()
        best_a, stats = py_agent.select_action(sim, rng, allowed_root_actions=allowed_root_actions)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        reasons = list(fallback_reasons or ())
        out_stats = dict(stats)
        out_stats["backend"] = "python"
        out_stats["elapsed_ms"] = float(elapsed_ms)
        out_stats["fallback_reasons"] = reasons
        self.last_backend = "python"
        self.last_elapsed_ms = float(elapsed_ms)
        self.last_fallback_reasons = reasons
        return int(best_a), out_stats

    def select_action(
        self,
        sim: HeadlessBattleSimulator,
        rng: random.Random,
        *,
        allowed_root_actions: Optional[Set[int]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """Run SO-ISMCTS from ``sim`` and return ``(best_action_id, search_stats)``."""
        if self.backend == "python":
            return self._run_python_select(sim, rng, allowed_root_actions=allowed_root_actions)

        t0 = time.perf_counter()
        searcher, ir_dict, reasons = self._ensure_rust_searcher(sim)
        if searcher is None or ir_dict is None or reasons:
            if self.backend == "rust":
                raise RuntimeError(
                    f"Rust ISMCTS backend required but unavailable/unsupported: {', '.join(reasons)}"
                )
            return self._run_python_select(
                sim,
                rng,
                allowed_root_actions=allowed_root_actions,
                fallback_reasons=reasons,
            )

        snap_dict, snap_reasons = serialize_sim_state_snapshot(
            sim,
            self.codec,
            ir_dict,
            allow_plans=self.allow_plans,
        )
        if snap_reasons:
            if self.backend == "rust":
                raise RuntimeError(
                    f"Rust ISMCTS backend required but runtime state is unsupported: {', '.join(snap_reasons)}"
                )
            return self._run_python_select(
                sim,
                rng,
                allowed_root_actions=allowed_root_actions,
                fallback_reasons=snap_reasons,
            )

        snap_json = json.dumps(snap_dict, separators=(",", ":"), ensure_ascii=False)
        cfg_json = json.dumps(serialize_ismcts_config(self.cfg), separators=(",", ":"), ensure_ascii=False)
        seed = int(rng.randrange(1 << 63))
        allowed_list = (
            sorted(int(a) for a in allowed_root_actions)
            if allowed_root_actions
            else None
        )
        try:
            best_a, raw_stats = searcher.select_action(snap_json, cfg_json, seed, allowed_list)
        except Exception as exc:
            if self.backend == "rust":
                raise RuntimeError(f"Rust ISMCTS search failed: {type(exc).__name__}: {exc}") from exc
            return self._run_python_select(
                sim,
                rng,
                allowed_root_actions=allowed_root_actions,
                fallback_reasons=[f"rust_ismcts_runtime_error:{type(exc).__name__}: {exc}"],
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_stats = dict(raw_stats)
        out_stats["backend"] = "rust"
        out_stats["elapsed_ms"] = float(elapsed_ms)
        out_stats["fallback_reasons"] = []
        self.last_backend = "rust"
        self.last_elapsed_ms = float(elapsed_ms)
        self.last_fallback_reasons = []
        return int(best_a), out_stats

    def _evaluate_leaf(
        self,
        d: HeadlessBattleSimulator,
        rng: random.Random,
        leaf_obs: Optional[np.ndarray] = None,
        leaf_mask: Optional[np.ndarray] = None,
    ) -> float:
        py_agent = self._sync_py_agent()
        return py_agent._evaluate_leaf(d, rng, leaf_obs=leaf_obs, leaf_mask=leaf_mask)

    def _evaluate_unmapped_python(
        self,
        sim: HeadlessBattleSimulator,
        rng: random.Random,
        candidate_steps: Sequence[Tuple[str, int]],
        baseline_step: Optional[Tuple[str, int]],
        num_dets: int,
    ) -> Tuple[List[float], List[float]]:
        py_agent = self._sync_py_agent()
        cand_means: List[float] = []
        base_means: List[float] = []
        n_dets = max(1, int(num_dets))
        scale = float(self.cfg.score_scale)
        for c_kind, c_idx in candidate_steps:
            c_vals: List[float] = []
            b_vals: List[float] = []
            for _ in range(n_dets):
                det_seed = rng.randrange(1 << 63)
                d_u = sim.determinize(random.Random(det_seed), keep_logs=False)
                d_u.step(str(c_kind), int(c_idx))
                c_vals.append(float(py_agent._evaluate_leaf(d_u, d_u.rng) * scale))
                if baseline_step is not None:
                    d_b = sim.determinize(random.Random(det_seed), keep_logs=False)
                    d_b.step(str(baseline_step[0]), int(baseline_step[1]))
                    b_vals.append(float(py_agent._evaluate_leaf(d_b, d_b.rng) * scale))
            cand_means.append(sum(c_vals) / len(c_vals))
            if baseline_step is not None:
                base_means.append(sum(b_vals) / len(b_vals))
        return cand_means, base_means

    def evaluate_unmapped_candidates(
        self,
        sim: HeadlessBattleSimulator,
        rng: random.Random,
        candidate_steps: Sequence[Tuple[str, int]],
        baseline_step: Optional[Tuple[str, int]] = None,
        *,
        num_dets: int = 10,
    ) -> Tuple[List[float], List[float]]:
        """Paired common-random-numbers leaf evaluation for unmapped card candidates."""
        steps_clean = [(str(k), int(i)) for k, i in candidate_steps]
        if not steps_clean:
            return [], []
        base_clean = (str(baseline_step[0]), int(baseline_step[1])) if baseline_step is not None else None

        if self.backend == "python":
            return self._evaluate_unmapped_python(sim, rng, steps_clean, base_clean, num_dets)

        searcher, ir_dict, reasons = self._ensure_rust_searcher(sim)
        if searcher is None or ir_dict is None or reasons:
            if self.backend == "rust":
                raise RuntimeError(
                    f"Rust ISMCTS backend required for CRN evaluation but unavailable/unsupported: {', '.join(reasons)}"
                )
            return self._evaluate_unmapped_python(sim, rng, steps_clean, base_clean, num_dets)

        snap_dict, snap_reasons = serialize_sim_state_snapshot(
            sim,
            self.codec,
            ir_dict,
            allow_plans=self.allow_plans,
        )
        if snap_reasons:
            if self.backend == "rust":
                raise RuntimeError(
                    f"Rust ISMCTS backend required for CRN evaluation but state unsupported: {', '.join(snap_reasons)}"
                )
            return self._evaluate_unmapped_python(sim, rng, steps_clean, base_clean, num_dets)

        snap_json = json.dumps(snap_dict, separators=(",", ":"), ensure_ascii=False)
        cfg_json = json.dumps(serialize_ismcts_config(self.cfg), separators=(",", ":"), ensure_ascii=False)
        seed = int(rng.randrange(1 << 63))
        try:
            c_means, b_means = searcher.evaluate_action_pairs(
                snap_json,
                cfg_json,
                steps_clean,
                base_clean,
                max(1, int(num_dets)),
                seed,
            )
            return [float(x) for x in c_means], [float(x) for x in b_means]
        except Exception as exc:
            if self.backend == "rust":
                raise RuntimeError(f"Rust ISMCTS evaluate_action_pairs failed: {type(exc).__name__}: {exc}") from exc
            return self._evaluate_unmapped_python(sim, rng, steps_clean, base_clean, num_dets)

    def inspect_root_and_priors(
        self,
        sim: HeadlessBattleSimulator,
        *,
        allowed_root_actions: Optional[Set[int]] = None,
    ) -> Dict[str, Any]:
        """Inspect Rust root legal set, fast-path, priors, value, and root action bonuses."""
        searcher, ir_dict, reasons = self._ensure_rust_searcher(sim)
        if searcher is None or ir_dict is None or reasons:
            raise RuntimeError(
                f"Rust ISMCTS inspect_root_and_priors unavailable/unsupported: {', '.join(reasons)}"
            )
        snap_dict, snap_reasons = serialize_sim_state_snapshot(
            sim,
            self.codec,
            ir_dict,
            allow_plans=self.allow_plans,
        )
        if snap_reasons:
            raise RuntimeError(
                f"Rust ISMCTS inspect_root_and_priors state unsupported: {', '.join(snap_reasons)}"
            )
        snap_json = json.dumps(snap_dict, separators=(",", ":"), ensure_ascii=False)
        cfg_json = json.dumps(serialize_ismcts_config(self.cfg), separators=(",", ":"), ensure_ascii=False)
        allowed_list = (
            sorted(int(a) for a in allowed_root_actions)
            if allowed_root_actions
            else None
        )
        res = searcher.inspect_root_and_priors(snap_json, cfg_json, allowed_list)
        return dict(res)

    def play_episode(
        self,
        sim: HeadlessBattleSimulator,
        rng: random.Random,
        *,
        max_steps: int = 200,
    ) -> Tuple[BattleResult, Dict[str, Any]]:
        """Play one complete battle using SO-ISMCTS action selection."""
        t0 = time.perf_counter()
        decisions = 0
        search_decisions = 0
        steps = 0

        while sim.turns_remaining > 0 and steps < max_steps:
            steps += 1
            _, action_map = self.codec.legal_mask_and_map(sim)
            if len(action_map) > 1:
                search_decisions += 1
            best_action, _ = self.select_action(sim, rng)
            decisions += 1
            kind, idx = self.codec.resolve_action(sim, best_action)
            sim.step(kind, idx)

        elapsed_sec = time.perf_counter() - t0
        result = sim.build_result()
        stats = {
            "elapsed_sec": elapsed_sec,
            "decisions": decisions,
            "search_decisions": search_decisions,
            "avg_ms_per_decision": (elapsed_sec * 1000.0 / max(1, decisions)),
            "backend": self.last_backend,
            "fallback_reasons": list(self.last_fallback_reasons),
        }
        return result, stats


__all__ = [
    "IR_VERSION",
    "RustBattleEnvWrapper",
    "RustISMCTSAgent",
    "RustMaskablePPOTrainer",
    "check_rust_support",
    "compile_env_to_ir_dict",
    "compile_env_to_ir_json",
    "compile_sim_to_ir_dict",
    "expected_weight_shapes",
    "get_rust_import_error",
    "get_rust_module",
    "is_rust_available",
    "is_rust_ismcts_available",
    "numpy_weights_to_flat_dict",
    "ppo_forward_backward_parity",
    "run_step_parity_trace",
    "serialize_ismcts_config",
    "serialize_sim_state_snapshot",
    "train_ppo_auto",
    "train_ppo_with_rust",
    "weights_dict_to_numpy",
]
