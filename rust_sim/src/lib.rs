//! `gakumas_sim_rs` — Rust battle simulator & Maskable PPO accelerator for Gakumas.

pub mod env;
pub mod ir;
pub mod ismcts;
pub mod math;
pub mod ppo;
pub mod sim;

#[cfg(feature = "extension-module")]
mod py_bindings {
    use std::sync::Arc;

    use pyo3::exceptions::{PyKeyError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyDict, PyList};

    use crate::env::RustBattleEnvCore;
    use crate::ir::{CompiledIR, ISMCTSConfigIR, SimStateSnapshotIR, TurnSpecIR};
    use crate::ismcts::ISMCTSSearcherCore;
    use crate::ppo::{train_ppo, MaskablePPOConfig, PolicyValueNet, PolicyValueWeights};
    use crate::sim::{BattleSim, SimAction};

    fn weights_to_pydict<'py>(
        py: Python<'py>,
        w: &PolicyValueWeights,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("W1", &w.w1)?;
        d.set_item("b1", &w.b1)?;
        d.set_item("ln1_g", &w.ln1_g)?;
        d.set_item("ln1_b", &w.ln1_b)?;
        d.set_item("W2", &w.w2)?;
        d.set_item("b2", &w.b2)?;
        d.set_item("ln2_g", &w.ln2_g)?;
        d.set_item("ln2_b", &w.ln2_b)?;
        d.set_item("Wp", &w.wp)?;
        d.set_item("bp", &w.bp)?;
        d.set_item("Wv", &w.wv)?;
        d.set_item("bv", w.bv.to_vec())?;
        Ok(d)
    }

    fn extract_vec_f64(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
        match dict.get_item(key)? {
            Some(v) => v.extract::<Vec<f64>>(),
            None => Err(PyKeyError::new_err(format!("Missing weight key: {key}"))),
        }
    }

    fn pydict_to_weights(
        dict: &Bound<'_, PyDict>,
        obs_dim: usize,
        num_actions: usize,
        hidden_dim: usize,
    ) -> PyResult<PolicyValueWeights> {
        let bv_vec = extract_vec_f64(dict, "bv")?;
        if bv_vec.len() != 1 {
            return Err(PyValueError::new_err(format!(
                "bv expected len 1, got {}",
                bv_vec.len()
            )));
        }
        let w = PolicyValueWeights {
            obs_dim,
            num_actions,
            hidden_dim,
            w1: extract_vec_f64(dict, "W1")?,
            b1: extract_vec_f64(dict, "b1")?,
            ln1_g: extract_vec_f64(dict, "ln1_g")?,
            ln1_b: extract_vec_f64(dict, "ln1_b")?,
            w2: extract_vec_f64(dict, "W2")?,
            b2: extract_vec_f64(dict, "b2")?,
            ln2_g: extract_vec_f64(dict, "ln2_g")?,
            ln2_b: extract_vec_f64(dict, "ln2_b")?,
            wp: extract_vec_f64(dict, "Wp")?,
            bp: extract_vec_f64(dict, "bp")?,
            wv: extract_vec_f64(dict, "Wv")?,
            bv: [bv_vec[0]],
        };
        w.validate_shapes().map_err(PyValueError::new_err)?;
        Ok(w)
    }

    /// Train Maskable PPO from a CompiledIR v1 JSON string using Rayon multi-threading
    /// (with the Python GIL released).
    #[pyfunction]
    #[pyo3(signature = (ir_json, num_threads=None))]
    fn train_ppo_from_ir<'py>(
        py: Python<'py>,
        ir_json: &str,
        num_threads: Option<usize>,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let compiled = CompiledIR::from_json_str(ir_json).map_err(PyValueError::new_err)?;
        let ppo_cfg: MaskablePPOConfig = compiled.ppo.clone().unwrap_or_default();
        let ir_arc = Arc::new(compiled);

        let (net, summary) = py.allow_threads(|| {
            let ir_for_workers = Arc::clone(&ir_arc);
            train_ppo(
                move || RustBattleEnvCore::new(Arc::clone(&ir_for_workers)),
                &ppo_cfg,
                num_threads,
            )
        });

        let weights_dict = weights_to_pydict(py, &net.params)?;
        let summary_dict = PyDict::new(py);
        summary_dict.set_item("episodes_trained", summary.episodes_trained)?;
        summary_dict.set_item("best_val_mean", summary.best_val_mean)?;
        summary_dict.set_item("final_val_mean", summary.final_val_mean)?;
        summary_dict.set_item("stopped_early", summary.stopped_early)?;
        summary_dict.set_item("elapsed_s", summary.elapsed_s)?;

        let hist_list = PyList::empty(py);
        for rec in &summary.history {
            let rd = PyDict::new(py);
            rd.set_item("update", rec.update)?;
            rd.set_item("episodes", rec.episodes)?;
            rd.set_item("train_mean", rec.train_mean)?;
            rd.set_item("train_max", rec.train_max)?;
            rd.set_item("policy_loss", rec.policy_loss)?;
            rd.set_item("value_loss", rec.value_loss)?;
            rd.set_item("entropy", rec.entropy)?;
            rd.set_item("approx_kl", rec.approx_kl)?;
            rd.set_item("val_mean", rec.val_mean)?;
            if let Some(vm) = rec.val_max {
                rd.set_item("val_max", vm)?;
            }
            hist_list.append(rd)?;
        }
        summary_dict.set_item("history", hist_list)?;

        Ok((weights_dict, summary_dict))
    }

    /// Stateful Rust battle environment wrapper for step-by-step parity & debugging.
    #[pyclass]
    struct RustBattleEnv {
        inner: RustBattleEnvCore,
    }

    #[pymethods]
    impl RustBattleEnv {
        #[new]
        fn new(ir_json: &str) -> PyResult<Self> {
            let compiled = CompiledIR::from_json_str(ir_json).map_err(PyValueError::new_err)?;
            Ok(Self {
                inner: RustBattleEnvCore::new(Arc::new(compiled)),
            })
        }

        #[getter]
        fn obs_dim(&self) -> usize {
            self.inner.obs_dim()
        }

        #[getter]
        fn num_actions(&self) -> usize {
            self.inner.num_actions()
        }

        #[pyo3(signature = (seed=0))]
        fn reset(&mut self, seed: i64) -> (Vec<f64>, Vec<bool>) {
            self.inner.reset_env(seed);
            (self.inner.last_obs.clone(), self.inner.last_mask.clone())
        }

        fn reset_deterministic(
            &mut self,
            seed: i64,
            draw_pile_def_ids: Vec<usize>,
            turn_schedule: Vec<(String, f64)>,
        ) -> PyResult<(Vec<f64>, Vec<bool>)> {
            let n_defs = self.inner.ir.battle.card_defs.len();
            for &did in &draw_pile_def_ids {
                if did >= n_defs {
                    return Err(PyValueError::new_err(format!(
                        "draw_pile def_id {did} out of range [0, {n_defs})"
                    )));
                }
            }
            let sched: Vec<TurnSpecIR> = turn_schedule
                .into_iter()
                .map(|(attribute, multiplier)| TurnSpecIR {
                    attribute,
                    multiplier,
                })
                .collect();
            self.inner
                .reset_env_deterministic(seed, &draw_pile_def_ids, sched);
            Ok((self.inner.last_obs.clone(), self.inner.last_mask.clone()))
        }

        fn set_forced_random_card_def_ids(&mut self, def_ids: Vec<usize>) -> PyResult<()> {
            let n_defs = self.inner.ir.battle.card_defs.len();
            for &did in &def_ids {
                if did >= n_defs {
                    return Err(PyValueError::new_err(format!(
                        "forced_random_card def_id {did} out of range [0, {n_defs})"
                    )));
                }
            }
            self.inner.set_forced_random_card_def_ids(def_ids);
            Ok(())
        }

        fn step<'py>(
            &mut self,
            py: Python<'py>,
            action_id: usize,
        ) -> PyResult<(Vec<f64>, Vec<bool>, f64, bool, Bound<'py, PyDict>)> {
            let (reward, done, info) = self
                .inner
                .step_env(action_id)
                .map_err(PyValueError::new_err)?;
            let info_dict = PyDict::new(py);
            info_dict.set_item("score", info.score)?;
            info_dict.set_item("turn", info.turn)?;
            info_dict.set_item("mot_shaping", info.mot_shaping)?;
            info_dict.set_item("motivation", info.motivation)?;
            info_dict.set_item("unplayable_mot_in_hand", info.unplayable_mot_in_hand)?;
            Ok((
                self.inner.last_obs.clone(),
                self.inner.last_mask.clone(),
                reward,
                done,
                info_dict,
            ))
        }

        fn get_obs(&self) -> Vec<f64> {
            self.inner.last_obs.clone()
        }

        fn get_mask(&self) -> Vec<bool> {
            self.inner.last_mask.clone()
        }

        fn get_state_json(&self) -> PyResult<String> {
            self.inner.state_json().map_err(PyValueError::new_err)
        }

        fn load_state_snapshot(&mut self, snapshot_json: &str) -> PyResult<(Vec<f64>, Vec<bool>)> {
            let snap =
                SimStateSnapshotIR::from_json_str(snapshot_json).map_err(PyValueError::new_err)?;
            self.inner
                .load_state_snapshot(&snap)
                .map_err(PyValueError::new_err)?;
            Ok((self.inner.last_obs.clone(), self.inner.last_mask.clone()))
        }

        fn determinize(&mut self, seed: i64) -> (Vec<f64>, Vec<bool>) {
            self.inner.determinize_in_place(seed);
            (self.inner.last_obs.clone(), self.inner.last_mask.clone())
        }
    }

    fn parse_sim_action_tuple(kind: &str, idx: usize) -> Result<SimAction, String> {
        match kind {
            "card" => Ok(SimAction::Card(idx)),
            "drink" => Ok(SimAction::Drink(idx)),
            "end_turn" => Ok(SimAction::EndTurn),
            other => Err(format!(
                "Invalid step kind '{other}' (expected 'card', 'drink', or 'end_turn')"
            )),
        }
    }

    fn pydict_to_net(
        dict: &Bound<'_, PyDict>,
        obs_dim: usize,
        num_actions: usize,
    ) -> PyResult<PolicyValueNet> {
        let b1 = extract_vec_f64(dict, "b1")?;
        let hidden_dim = b1.len();
        if hidden_dim == 0 {
            return Err(PyValueError::new_err("b1 cannot be empty"));
        }
        let weights = pydict_to_weights(dict, obs_dim, num_actions, hidden_dim)?;
        PolicyValueNet::from_weights(weights).map_err(PyValueError::new_err)
    }

    /// Online Single-Observer Determinized ISMCTS searcher backed by Rust `BattleSim` & `PolicyValueNet`.
    #[pyclass]
    struct RustISMCTSSearcher {
        inner: ISMCTSSearcherCore,
    }

    #[pymethods]
    impl RustISMCTSSearcher {
        #[new]
        #[pyo3(signature = (ir_json, weights_dict=None))]
        fn new(ir_json: &str, weights_dict: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            let compiled = CompiledIR::from_json_str(ir_json).map_err(PyValueError::new_err)?;
            let obs_dim = compiled.features.obs_dim;
            let num_actions = compiled.codec.num_actions;
            let net = match weights_dict {
                Some(d) => Some(pydict_to_net(d, obs_dim, num_actions)?),
                None => None,
            };
            Ok(Self {
                inner: ISMCTSSearcherCore::new(Arc::new(compiled), net),
            })
        }

        #[pyo3(signature = (weights_dict=None))]
        fn set_weights(&mut self, weights_dict: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
            let obs_dim = self.inner.ir.features.obs_dim;
            let num_actions = self.inner.ir.codec.num_actions;
            let net = match weights_dict {
                Some(d) => Some(pydict_to_net(d, obs_dim, num_actions)?),
                None => None,
            };
            self.inner.set_net(net);
            Ok(())
        }

        #[pyo3(signature = (snapshot_json, ismcts_cfg_json, seed, allowed_root_actions=None))]
        fn select_action<'py>(
            &self,
            py: Python<'py>,
            snapshot_json: &str,
            ismcts_cfg_json: &str,
            seed: i64,
            allowed_root_actions: Option<Vec<usize>>,
        ) -> PyResult<(usize, Bound<'py, PyDict>)> {
            let (best_action, stats) = py
                .allow_threads(|| {
                    let snap = SimStateSnapshotIR::from_json_str(snapshot_json)?;
                    let cfg = ISMCTSConfigIR::from_json_str(ismcts_cfg_json)?;
                    let mut sim = BattleSim::from_state_snapshot(Arc::clone(&self.inner.ir), &snap)?;
                    self.inner.select_action(
                        &mut sim,
                        &cfg,
                        seed,
                        allowed_root_actions.as_deref(),
                    )
                })
                .map_err(PyValueError::new_err)?;

            let d = PyDict::new(py);
            d.set_item("best_q_score", stats.best_q_score)?;
            d.set_item("visits", stats.visits)?;
            d.set_item("top_actions", stats.top_actions)?;
            d.set_item("elapsed_ms", stats.elapsed_ms)?;
            if let Some(fp) = stats.fast_path {
                d.set_item("fast_path", fp)?;
            }
            if stats.skipped_search {
                d.set_item("skipped_search", true)?;
            }
            Ok((best_action, d))
        }

        #[pyo3(signature = (snapshot_json, ismcts_cfg_json, allowed_root_actions=None))]
        fn inspect_root_and_priors<'py>(
            &self,
            py: Python<'py>,
            snapshot_json: &str,
            ismcts_cfg_json: &str,
            allowed_root_actions: Option<Vec<usize>>,
        ) -> PyResult<Bound<'py, PyDict>> {
            let res = py
                .allow_threads(|| {
                    let snap = SimStateSnapshotIR::from_json_str(snapshot_json)?;
                    let cfg = ISMCTSConfigIR::from_json_str(ismcts_cfg_json)?;
                    let mut sim = BattleSim::from_state_snapshot(Arc::clone(&self.inner.ir), &snap)?;
                    self.inner
                        .inspect_root_and_priors(&mut sim, &cfg, allowed_root_actions.as_deref())
                })
                .map_err(PyValueError::new_err)?;

            let d = PyDict::new(py);
            d.set_item("root_legal", res.root_legal)?;
            d.set_item("fast_path", res.fast_path)?;
            d.set_item("fast_path_action", res.fast_path_action)?;
            d.set_item("priors", res.priors)?;
            d.set_item("value", res.value)?;
            d.set_item("root_action_bonus", res.root_action_bonus)?;
            Ok(d)
        }

        #[pyo3(signature = (snapshot_json, ismcts_cfg_json, candidate_steps, baseline_step, num_dets, seed))]
        fn evaluate_action_pairs(
            &self,
            py: Python<'_>,
            snapshot_json: &str,
            ismcts_cfg_json: &str,
            candidate_steps: Vec<(String, usize)>,
            baseline_step: Option<(String, usize)>,
            num_dets: usize,
            seed: i64,
        ) -> PyResult<(Vec<f64>, Vec<f64>)> {
            let parsed_cands: Vec<SimAction> = candidate_steps
                .iter()
                .map(|(k, idx)| parse_sim_action_tuple(k, *idx))
                .collect::<Result<Vec<_>, _>>()
                .map_err(PyValueError::new_err)?;
            let parsed_base: Option<SimAction> = match baseline_step {
                Some((ref k, idx)) => {
                    Some(parse_sim_action_tuple(k, idx).map_err(PyValueError::new_err)?)
                }
                None => None,
            };

            py.allow_threads(|| {
                let snap = SimStateSnapshotIR::from_json_str(snapshot_json)?;
                let cfg = ISMCTSConfigIR::from_json_str(ismcts_cfg_json)?;
                let sim = BattleSim::from_state_snapshot(Arc::clone(&self.inner.ir), &snap)?;
                self.inner.evaluate_action_pairs(
                    &sim,
                    &cfg,
                    &parsed_cands,
                    parsed_base,
                    num_dets,
                    seed,
                )
            })
            .map_err(PyValueError::new_err)
        }
    }

    /// Exact PPO forward/backward parity debugging hook.
    /// Returns `(stats_dict, grads_dict, logits_flat, values)`.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn ppo_forward_backward_debug<'py>(
        py: Python<'py>,
        weights_dict: &Bound<'py, PyDict>,
        obs_flat: Vec<f64>,
        masks_flat: Vec<bool>,
        actions: Vec<usize>,
        old_log_probs: Vec<f64>,
        advantages: Vec<f64>,
        returns: Vec<f64>,
        obs_dim: usize,
        num_actions: usize,
        hidden_dim: usize,
        clip_eps: f64,
        vf_coef: f64,
        ent_coef: f64,
        huber_delta: f64,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>, Vec<f64>, Vec<f64>)> {
        let batch_size = actions.len();
        if batch_size == 0 {
            return Err(PyValueError::new_err("Empty batch"));
        }
        if obs_flat.len() != batch_size * obs_dim {
            return Err(PyValueError::new_err("obs_flat length mismatch"));
        }
        if masks_flat.len() != batch_size * num_actions {
            return Err(PyValueError::new_err("masks_flat length mismatch"));
        }
        if old_log_probs.len() != batch_size
            || advantages.len() != batch_size
            || returns.len() != batch_size
        {
            return Err(PyValueError::new_err("Batch vector length mismatch"));
        }

        let weights = pydict_to_weights(weights_dict, obs_dim, num_actions, hidden_dim)?;
        let net = PolicyValueNet::from_weights(weights).map_err(PyValueError::new_err)?;

        let (logits_flat, values) = net.forward_batch(&obs_flat, batch_size);
        let (stats, grads) = net.compute_ppo_loss_and_grads(
            &obs_flat,
            &masks_flat,
            &actions,
            &old_log_probs,
            &advantages,
            &returns,
            clip_eps,
            vf_coef,
            ent_coef,
            huber_delta,
        );

        let stats_dict = PyDict::new(py);
        stats_dict.set_item("total_loss", stats.total_loss)?;
        stats_dict.set_item("policy_loss", stats.policy_loss)?;
        stats_dict.set_item("value_loss", stats.value_loss)?;
        stats_dict.set_item("entropy", stats.entropy)?;
        stats_dict.set_item("approx_kl", stats.approx_kl)?;
        stats_dict.set_item("clip_frac", stats.clip_frac)?;

        let grads_dict = weights_to_pydict(py, &grads)?;
        Ok((stats_dict, grads_dict, logits_flat, values))
    }

    #[pymodule]
    fn gakumas_sim_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        m.add_function(wrap_pyfunction!(train_ppo_from_ir, m)?)?;
        m.add_function(wrap_pyfunction!(ppo_forward_backward_debug, m)?)?;
        m.add_class::<RustBattleEnv>()?;
        m.add_class::<RustISMCTSSearcher>()?;
        Ok(())
    }
}
