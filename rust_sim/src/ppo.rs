//! Pure-Rust Policy-Value Network, Adam optimizer, and Rayon-parallel Maskable PPO trainer.
//!
//! Designed for exact mathematical parity (`f64`) with `demo/sim/maskable_ppo.py`.

use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::math::FastRng;

const LN_EPS: f64 = 1e-5;

/// Orthogonal matrix initialization (rows x cols, row-major) via two-pass Modified Gram-Schmidt
/// with random diagonal sign normalization (Haar-distributed on O(n)).
pub fn orthogonal_init(rng: &mut FastRng, rows: usize, cols: usize, gain: f64) -> Vec<f64> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let transpose = rows < cols;
    let m = if transpose { cols } else { rows };
    let n = if transpose { rows } else { cols }; // m >= n

    // Store columns contiguously: col[c] has length m.
    let mut cols_mat: Vec<Vec<f64>> = (0..n)
        .map(|_| (0..m).map(|_| rng.normal()).collect())
        .collect();

    for c in 0..n {
        // Two-pass Modified Gram-Schmidt for machine-precision orthogonality (< 1e-15).
        for _pass in 0..2 {
            for prev in 0..c {
                let mut dot = 0.0;
                for r in 0..m {
                    dot += cols_mat[c][r] * cols_mat[prev][r];
                }
                for r in 0..m {
                    cols_mat[c][r] -= dot * cols_mat[prev][r];
                }
            }
        }
        let mut norm_sq = 0.0;
        for r in 0..m {
            norm_sq += cols_mat[c][r] * cols_mat[c][r];
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            // Random sign matching QR sign normalization; keep unit norm during Gram-Schmidt.
            let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            let inv = sign / norm;
            for r in 0..m {
                cols_mat[c][r] *= inv;
            }
        } else {
            // Extremely unlikely degenerate fallback: pick canonical basis vector
            for r in 0..m {
                cols_mat[c][r] = if r == c { 1.0 } else { 0.0 };
            }
        }
    }

    let mut out = vec![0.0; rows * cols];
    if !transpose {
        // out[r, c] = gain * cols_mat[c][r]
        for c in 0..cols {
            for r in 0..rows {
                out[r * cols + c] = gain * cols_mat[c][r];
            }
        }
    } else {
        // transpose: m = cols, n = rows -> out[r, c] = gain * cols_mat[r][c]
        for r in 0..rows {
            for c in 0..cols {
                out[r * cols + c] = gain * cols_mat[r][c];
            }
        }
    }
    out
}

/// Exact masked softmax, log-softmax, and entropy for a single logit row.
#[inline]
pub fn masked_log_softmax_row(
    logits: &[f64],
    mask: &[bool],
    probs_out: &mut [f64],
    log_probs_out: &mut [f64],
) -> f64 {
    let n = logits.len();
    debug_assert_eq!(mask.len(), n);
    debug_assert_eq!(probs_out.len(), n);
    debug_assert_eq!(log_probs_out.len(), n);

    let mut max_z = f64::NEG_INFINITY;
    for a in 0..n {
        if mask[a] && logits[a] > max_z {
            max_z = logits[a];
        }
    }
    if !max_z.is_finite() {
        probs_out.fill(0.0);
        log_probs_out.fill(0.0);
        return 0.0;
    }

    let mut sum_exp = 0.0;
    for a in 0..n {
        if mask[a] {
            let e = (logits[a] - max_z).exp();
            probs_out[a] = e;
            sum_exp += e;
        } else {
            probs_out[a] = 0.0;
        }
    }
    let sum_exp = sum_exp.max(1e-30);
    let inv_sum = 1.0 / sum_exp;
    let log_sum_exp = max_z + sum_exp.ln();

    let mut entropy = 0.0;
    for a in 0..n {
        if mask[a] {
            let p = probs_out[a] * inv_sum;
            let lp = logits[a] - log_sum_exp;
            probs_out[a] = p;
            log_probs_out[a] = lp;
            entropy -= p * lp;
        } else {
            probs_out[a] = 0.0;
            log_probs_out[a] = 0.0;
        }
    }
    entropy
}

/// All 12 parameter tensors of `PolicyValueNet`, matching Python `PolicyValueNet.PARAM_NAMES`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolicyValueWeights {
    pub obs_dim: usize,
    pub num_actions: usize,
    pub hidden_dim: usize,
    pub w1: Vec<f64>,    // (obs_dim, hidden_dim)
    pub b1: Vec<f64>,    // (hidden_dim,)
    pub ln1_g: Vec<f64>, // (hidden_dim,)
    pub ln1_b: Vec<f64>, // (hidden_dim,)
    pub w2: Vec<f64>,    // (hidden_dim, hidden_dim)
    pub b2: Vec<f64>,    // (hidden_dim,)
    pub ln2_g: Vec<f64>, // (hidden_dim,)
    pub ln2_b: Vec<f64>, // (hidden_dim,)
    pub wp: Vec<f64>,    // (hidden_dim, num_actions)
    pub bp: Vec<f64>,    // (num_actions,)
    pub wv: Vec<f64>,    // (hidden_dim, 1) flattened to hidden_dim
    pub bv: [f64; 1],    // (1,)
}

impl PolicyValueWeights {
    pub fn zeros(obs_dim: usize, num_actions: usize, hidden_dim: usize) -> Self {
        Self {
            obs_dim,
            num_actions,
            hidden_dim,
            w1: vec![0.0; obs_dim * hidden_dim],
            b1: vec![0.0; hidden_dim],
            ln1_g: vec![0.0; hidden_dim],
            ln1_b: vec![0.0; hidden_dim],
            w2: vec![0.0; hidden_dim * hidden_dim],
            b2: vec![0.0; hidden_dim],
            ln2_g: vec![0.0; hidden_dim],
            ln2_b: vec![0.0; hidden_dim],
            wp: vec![0.0; hidden_dim * num_actions],
            bp: vec![0.0; num_actions],
            wv: vec![0.0; hidden_dim],
            bv: [0.0],
        }
    }

    pub fn add_assign(&mut self, other: &Self) {
        for (a, &b) in self.w1.iter_mut().zip(other.w1.iter()) {
            *a += b;
        }
        for (a, &b) in self.b1.iter_mut().zip(other.b1.iter()) {
            *a += b;
        }
        for (a, &b) in self.ln1_g.iter_mut().zip(other.ln1_g.iter()) {
            *a += b;
        }
        for (a, &b) in self.ln1_b.iter_mut().zip(other.ln1_b.iter()) {
            *a += b;
        }
        for (a, &b) in self.w2.iter_mut().zip(other.w2.iter()) {
            *a += b;
        }
        for (a, &b) in self.b2.iter_mut().zip(other.b2.iter()) {
            *a += b;
        }
        for (a, &b) in self.ln2_g.iter_mut().zip(other.ln2_g.iter()) {
            *a += b;
        }
        for (a, &b) in self.ln2_b.iter_mut().zip(other.ln2_b.iter()) {
            *a += b;
        }
        for (a, &b) in self.wp.iter_mut().zip(other.wp.iter()) {
            *a += b;
        }
        for (a, &b) in self.bp.iter_mut().zip(other.bp.iter()) {
            *a += b;
        }
        for (a, &b) in self.wv.iter_mut().zip(other.wv.iter()) {
            *a += b;
        }
        self.bv[0] += other.bv[0];
    }

    pub fn sum_sq(&self) -> f64 {
        let mut s = 0.0;
        for &v in &self.w1 {
            s += v * v;
        }
        for &v in &self.b1 {
            s += v * v;
        }
        for &v in &self.ln1_g {
            s += v * v;
        }
        for &v in &self.ln1_b {
            s += v * v;
        }
        for &v in &self.w2 {
            s += v * v;
        }
        for &v in &self.b2 {
            s += v * v;
        }
        for &v in &self.ln2_g {
            s += v * v;
        }
        for &v in &self.ln2_b {
            s += v * v;
        }
        for &v in &self.wp {
            s += v * v;
        }
        for &v in &self.bp {
            s += v * v;
        }
        for &v in &self.wv {
            s += v * v;
        }
        s += self.bv[0] * self.bv[0];
        s
    }

    pub fn validate_shapes(&self) -> Result<(), String> {
        if self.w1.len() != self.obs_dim * self.hidden_dim {
            return Err(format!("W1 len {} != {}", self.w1.len(), self.obs_dim * self.hidden_dim));
        }
        if self.b1.len() != self.hidden_dim {
            return Err(format!("b1 len {} != {}", self.b1.len(), self.hidden_dim));
        }
        if self.ln1_g.len() != self.hidden_dim || self.ln1_b.len() != self.hidden_dim {
            return Err("ln1 shape mismatch".into());
        }
        if self.w2.len() != self.hidden_dim * self.hidden_dim {
            return Err("W2 shape mismatch".into());
        }
        if self.b2.len() != self.hidden_dim || self.ln2_g.len() != self.hidden_dim || self.ln2_b.len() != self.hidden_dim {
            return Err("b2/ln2 shape mismatch".into());
        }
        if self.wp.len() != self.hidden_dim * self.num_actions {
            return Err("Wp shape mismatch".into());
        }
        if self.bp.len() != self.num_actions {
            return Err("bp shape mismatch".into());
        }
        if self.wv.len() != self.hidden_dim {
            return Err("Wv shape mismatch".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PpoLossStats {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub value_loss: f64,
    pub entropy: f64,
    pub approx_kl: f64,
    pub clip_frac: f64,
}

/// Scratch buffers to avoid per-step heap allocations during rollouts.
pub struct InferenceScratch {
    pub z1: Vec<f64>,
    pub h1: Vec<f64>,
    pub z2: Vec<f64>,
    pub h2: Vec<f64>,
    pub logits: Vec<f64>,
    pub probs: Vec<f64>,
    pub log_probs: Vec<f64>,
    pub legal_indices: Vec<usize>,
}

impl InferenceScratch {
    pub fn new(hidden_dim: usize, num_actions: usize) -> Self {
        Self {
            z1: vec![0.0; hidden_dim],
            h1: vec![0.0; hidden_dim],
            z2: vec![0.0; hidden_dim],
            h2: vec![0.0; hidden_dim],
            logits: vec![0.0; num_actions],
            probs: vec![0.0; num_actions],
            log_probs: vec![0.0; num_actions],
            legal_indices: Vec::with_capacity(num_actions),
        }
    }
}

/// 2-hidden-layer LayerNorm+Tanh MLP matching `demo/sim/maskable_ppo.py:PolicyValueNet`.
#[derive(Clone, Debug)]
pub struct PolicyValueNet {
    pub params: PolicyValueWeights,
}

impl PolicyValueNet {
    pub fn new(obs_dim: usize, num_actions: usize, hidden_dim: usize, seed: i64) -> Self {
        let mut rng = FastRng::seed_from_i64(seed);
        let sqrt2 = std::f64::consts::SQRT_2;
        let params = PolicyValueWeights {
            obs_dim,
            num_actions,
            hidden_dim,
            w1: orthogonal_init(&mut rng, obs_dim, hidden_dim, sqrt2),
            b1: vec![0.0; hidden_dim],
            ln1_g: vec![1.0; hidden_dim],
            ln1_b: vec![0.0; hidden_dim],
            w2: orthogonal_init(&mut rng, hidden_dim, hidden_dim, sqrt2),
            b2: vec![0.0; hidden_dim],
            ln2_g: vec![1.0; hidden_dim],
            ln2_b: vec![0.0; hidden_dim],
            wp: orthogonal_init(&mut rng, hidden_dim, num_actions, 0.01),
            bp: vec![0.0; num_actions],
            wv: orthogonal_init(&mut rng, hidden_dim, 1, 1.0),
            bv: [0.0],
        };
        Self { params }
    }

    pub fn from_weights(weights: PolicyValueWeights) -> Result<Self, String> {
        weights.validate_shapes()?;
        Ok(Self { params: weights })
    }

    #[inline]
    pub fn obs_dim(&self) -> usize {
        self.params.obs_dim
    }

    #[inline]
    pub fn num_actions(&self) -> usize {
        self.params.num_actions
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.params.hidden_dim
    }

    /// Forward pass for a single observation into scratch buffers; returns scalar `value`.
    /// Raw logits are placed in `scratch.logits`.
    #[inline]
    pub fn forward_single_raw(&self, obs: &[f64], scratch: &mut InferenceScratch) -> f64 {
        let p = &self.params;
        let obs_dim = p.obs_dim;
        let h = p.hidden_dim;
        let a = p.num_actions;
        let inv_h = 1.0 / (h as f64);

        // Layer 1: z1 = obs @ W1 + b1 (exact sparse-skip on obs[i] == 0.0)
        scratch.z1.copy_from_slice(&p.b1);
        for i in 0..obs_dim {
            let xi = obs[i];
            if xi != 0.0 {
                let row = &p.w1[i * h..(i + 1) * h];
                for (z, &w) in scratch.z1.iter_mut().zip(row.iter()) {
                    *z += xi * w;
                }
            }
        }
        // LayerNorm1 + tanh
        let mean1: f64 = scratch.z1.iter().sum::<f64>() * inv_h;
        let mut var1 = 0.0;
        for &z in &scratch.z1 {
            let c = z - mean1;
            var1 += c * c;
        }
        let inv_std1 = 1.0 / (var1 * inv_h + LN_EPS).sqrt();
        for j in 0..h {
            let x_hat = (scratch.z1[j] - mean1) * inv_std1;
            scratch.h1[j] = (x_hat * p.ln1_g[j] + p.ln1_b[j]).tanh();
        }

        // Layer 2: z2 = h1 @ W2 + b2
        scratch.z2.copy_from_slice(&p.b2);
        for i in 0..h {
            let hi = scratch.h1[i];
            let row = &p.w2[i * h..(i + 1) * h];
            for (z, &w) in scratch.z2.iter_mut().zip(row.iter()) {
                *z += hi * w;
            }
        }
        // LayerNorm2 + tanh
        let mean2: f64 = scratch.z2.iter().sum::<f64>() * inv_h;
        let mut var2 = 0.0;
        for &z in &scratch.z2 {
            let c = z - mean2;
            var2 += c * c;
        }
        let inv_std2 = 1.0 / (var2 * inv_h + LN_EPS).sqrt();
        for j in 0..h {
            let x_hat = (scratch.z2[j] - mean2) * inv_std2;
            scratch.h2[j] = (x_hat * p.ln2_g[j] + p.ln2_b[j]).tanh();
        }

        // Policy head: logits = h2 @ Wp + bp
        scratch.logits.copy_from_slice(&p.bp);
        for i in 0..h {
            let hi = scratch.h2[i];
            let row = &p.wp[i * a..(i + 1) * a];
            for (l, &w) in scratch.logits.iter_mut().zip(row.iter()) {
                *l += hi * w;
            }
        }

        // Value head: value = dot(h2, Wv) + bv[0]
        let mut val = p.bv[0];
        for (&hi, &wv_i) in scratch.h2.iter().zip(p.wv.iter()) {
            val += hi * wv_i;
        }
        val
    }

    /// Forward pass on a batch of flattened observations `(B * obs_dim)`.
    /// Returns `(logits [B * A], values [B])`.
    pub fn forward_batch(&self, obs_flat: &[f64], batch_size: usize) -> (Vec<f64>, Vec<f64>) {
        let obs_dim = self.obs_dim();
        let a = self.num_actions();
        let mut logits_all = vec![0.0; batch_size * a];
        let mut values_all = vec![0.0; batch_size];
        let mut scratch = InferenceScratch::new(self.hidden_dim(), a);

        for b in 0..batch_size {
            let obs = &obs_flat[b * obs_dim..(b + 1) * obs_dim];
            let val = self.forward_single_raw(obs, &mut scratch);
            logits_all[b * a..(b + 1) * a].copy_from_slice(&scratch.logits);
            values_all[b] = val;
        }
        (logits_all, values_all)
    }

    /// Fast 1D masked inference into `scratch`: populates `scratch.probs` and returns scalar `value`.
    #[inline]
    pub fn predict_single(&self, obs: &[f64], mask: &[bool], scratch: &mut InferenceScratch) -> f64 {
        let value = self.forward_single_raw(obs, scratch);
        let _ent = masked_log_softmax_row(
            &scratch.logits,
            mask,
            &mut scratch.probs,
            &mut scratch.log_probs,
        );
        value
    }

    /// Sample or greedily select a masked legal action, returning `(action_id, log_prob, value)`.
    #[inline]
    pub fn select_action(
        &self,
        obs: &[f64],
        mask: &[bool],
        rng: Option<&mut FastRng>,
        greedy: bool,
        scratch: &mut InferenceScratch,
    ) -> (usize, f64, f64) {
        scratch.legal_indices.clear();
        for (idx, &is_legal) in mask.iter().enumerate() {
            if is_legal {
                scratch.legal_indices.push(idx);
            }
        }
        let n_legal = scratch.legal_indices.len();
        assert!(n_legal > 0, "Cannot select action when mask has no legal actions");

        let value = self.predict_single(obs, mask, scratch);
        if n_legal == 1 {
            return (scratch.legal_indices[0], 0.0, value);
        }

        if greedy {
            let mut best_aid = scratch.legal_indices[0];
            let mut best_p = scratch.probs[best_aid];
            for &aid in &scratch.legal_indices[1..] {
                let p = scratch.probs[aid];
                if p > best_p {
                    best_p = p;
                    best_aid = aid;
                }
            }
            let log_prob = best_p.max(1e-30).ln();
            return (best_aid, log_prob, value);
        }

        let mut p_sum = 0.0;
        for &aid in &scratch.legal_indices {
            p_sum += scratch.probs[aid];
        }
        let u = rng
            .expect("RNG required for stochastic action selection")
            .next_f64();
        let mut cum = 0.0;
        let mut chosen = *scratch.legal_indices.last().unwrap();
        if p_sum > 0.0 {
            let inv_sum = 1.0 / p_sum;
            for &aid in &scratch.legal_indices {
                cum += scratch.probs[aid] * inv_sum;
                if u < cum {
                    chosen = aid;
                    break;
                }
            }
        } else {
            let inv_n = 1.0 / (n_legal as f64);
            for &aid in &scratch.legal_indices {
                cum += inv_n;
                if u < cum {
                    chosen = aid;
                    break;
                }
            }
        }
        let log_prob = scratch.probs[chosen].max(1e-30).ln();
        (chosen, log_prob, value)
    }

    /// Accumulate exact analytical PPO loss & gradients for a subset of sample indices.
    /// Normalization factor `inv_b = 1.0 / total_batch_size` is applied per sample so chunk results
    /// sum identically to the full minibatch.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_ppo_chunk(
        &self,
        indices: &[usize],
        total_batch_size: usize,
        obs_all: &[f64],
        masks_all: &[bool],
        actions_all: &[usize],
        old_log_probs_all: &[f64],
        advantages_all: &[f64],
        returns_all: &[f64],
        clip_eps: f64,
        vf_coef: f64,
        ent_coef: f64,
        huber_delta: f64,
    ) -> (PpoLossStats, PolicyValueWeights) {
        let p = &self.params;
        let obs_dim = p.obs_dim;
        let h = p.hidden_dim;
        let a = p.num_actions;
        let inv_h = 1.0 / (h as f64);
        let inv_b = 1.0 / (total_batch_size as f64);

        let mut grads = PolicyValueWeights::zeros(obs_dim, a, h);
        let mut stats = PpoLossStats::default();

        // Reusable per-sample working buffers
        let mut z1 = vec![0.0; h];
        let mut x1_hat = vec![0.0; h];
        let mut h1 = vec![0.0; h];
        let mut z2 = vec![0.0; h];
        let mut x2_hat = vec![0.0; h];
        let mut h2 = vec![0.0; h];
        let mut logits = vec![0.0; a];
        let mut probs = vec![0.0; a];
        let mut log_probs = vec![0.0; a];
        let mut d_logits = vec![0.0; a];
        let mut d_h2 = vec![0.0; h];
        let mut d_ln2 = vec![0.0; h];
        let mut d_x2_hat = vec![0.0; h];
        let mut d_z2 = vec![0.0; h];
        let mut d_h1 = vec![0.0; h];
        let mut d_ln1 = vec![0.0; h];
        let mut d_x1_hat = vec![0.0; h];
        let mut d_z1 = vec![0.0; h];

        for &idx in indices {
            let obs = &obs_all[idx * obs_dim..(idx + 1) * obs_dim];
            let mask = &masks_all[idx * a..(idx + 1) * a];
            let act = actions_all[idx];
            let old_lp = old_log_probs_all[idx];
            let adv = advantages_all[idx];
            let ret = returns_all[idx];

            // --- Forward ---
            z1.copy_from_slice(&p.b1);
            for i in 0..obs_dim {
                let xi = obs[i];
                if xi != 0.0 {
                    let row = &p.w1[i * h..(i + 1) * h];
                    for (z, &w) in z1.iter_mut().zip(row.iter()) {
                        *z += xi * w;
                    }
                }
            }
            let mean1: f64 = z1.iter().sum::<f64>() * inv_h;
            let mut var1 = 0.0;
            for &v in &z1 {
                let c = v - mean1;
                var1 += c * c;
            }
            let inv_std1 = 1.0 / (var1 * inv_h + LN_EPS).sqrt();
            for j in 0..h {
                let xh = (z1[j] - mean1) * inv_std1;
                x1_hat[j] = xh;
                h1[j] = (xh * p.ln1_g[j] + p.ln1_b[j]).tanh();
            }

            z2.copy_from_slice(&p.b2);
            for i in 0..h {
                let hi = h1[i];
                let row = &p.w2[i * h..(i + 1) * h];
                for (z, &w) in z2.iter_mut().zip(row.iter()) {
                    *z += hi * w;
                }
            }
            let mean2: f64 = z2.iter().sum::<f64>() * inv_h;
            let mut var2 = 0.0;
            for &v in &z2 {
                let c = v - mean2;
                var2 += c * c;
            }
            let inv_std2 = 1.0 / (var2 * inv_h + LN_EPS).sqrt();
            for j in 0..h {
                let xh = (z2[j] - mean2) * inv_std2;
                x2_hat[j] = xh;
                h2[j] = (xh * p.ln2_g[j] + p.ln2_b[j]).tanh();
            }

            logits.copy_from_slice(&p.bp);
            for i in 0..h {
                let hi = h2[i];
                let row = &p.wp[i * a..(i + 1) * a];
                for (l, &w) in logits.iter_mut().zip(row.iter()) {
                    *l += hi * w;
                }
            }
            let mut value = p.bv[0];
            for (&hi, &wv_i) in h2.iter().zip(p.wv.iter()) {
                value += hi * wv_i;
            }

            // --- Masked log-softmax & PPO loss ---
            let ent = masked_log_softmax_row(&logits, mask, &mut probs, &mut log_probs);
            let new_lp = log_probs[act];
            let log_ratio = new_lp - old_lp;
            let ratio = log_ratio.clamp(-20.0, 20.0).exp();

            let surr1 = ratio * adv;
            let clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps);
            let surr2 = clipped_ratio * adv;
            let active = surr1 <= surr2;

            let p_loss_i = -surr1.min(surr2);
            let d_logp = if active { -inv_b * ratio * adv } else { 0.0 };

            let ent_scale = ent_coef * inv_b;
            for k in 0..a {
                if mask[k] {
                    let one_hot = if k == act { 1.0 } else { 0.0 };
                    let d_pol = d_logp * (one_hot - probs[k]);
                    let d_ent = ent_scale * probs[k] * (log_probs[k] + ent);
                    d_logits[k] = d_pol + d_ent;
                } else {
                    d_logits[k] = 0.0;
                }
            }

            let err = value - ret;
            let abs_err = err.abs();
            let (huber_i, d_val) = if abs_err <= huber_delta {
                (0.5 * err * err, (vf_coef * inv_b) * err)
            } else {
                let sgn = if err > 0.0 {
                    1.0
                } else if err < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                (
                    huber_delta * (abs_err - 0.5 * huber_delta),
                    (vf_coef * inv_b) * huber_delta * sgn,
                )
            };

            stats.policy_loss += p_loss_i * inv_b;
            stats.value_loss += vf_coef * huber_i * inv_b;
            stats.entropy += ent * inv_b;
            stats.approx_kl += (old_lp - new_lp) * inv_b;
            if (ratio - 1.0).abs() > clip_eps {
                stats.clip_frac += inv_b;
            }

            // --- Backward ---
            // Policy & Value heads
            for k in 0..a {
                grads.bp[k] += d_logits[k];
            }
            grads.bv[0] += d_val;

            for i in 0..h {
                let hi = h2[i];
                grads.wv[i] += hi * d_val;
                let wp_row = &p.wp[i * a..(i + 1) * a];
                let dwp_row = &mut grads.wp[i * a..(i + 1) * a];
                let mut acc = d_val * p.wv[i];
                for k in 0..a {
                    let dl = d_logits[k];
                    dwp_row[k] += hi * dl;
                    acc += dl * wp_row[k];
                }
                d_h2[i] = acc;
            }

            // Tanh2 + LayerNorm2 backward
            let mut sum_dx2_hat = 0.0;
            let mut sum_dx2_x2 = 0.0;
            for j in 0..h {
                let dln = d_h2[j] * (1.0 - h2[j] * h2[j]);
                d_ln2[j] = dln;
                grads.ln2_g[j] += dln * x2_hat[j];
                grads.ln2_b[j] += dln;
                let dxh = dln * p.ln2_g[j];
                d_x2_hat[j] = dxh;
                sum_dx2_hat += dxh;
                sum_dx2_x2 += dxh * x2_hat[j];
            }
            let mean_dx2_hat = sum_dx2_hat * inv_h;
            let mean_dx2_x2 = sum_dx2_x2 * inv_h;
            for j in 0..h {
                let dz = inv_std2 * (d_x2_hat[j] - mean_dx2_hat - x2_hat[j] * mean_dx2_x2);
                d_z2[j] = dz;
                grads.b2[j] += dz;
            }

            // Linear2 backward: d_W2 += h1^T @ d_z2, d_h1 = d_z2 @ W2^T
            for i in 0..h {
                let hi = h1[i];
                let w2_row = &p.w2[i * h..(i + 1) * h];
                let dw2_row = &mut grads.w2[i * h..(i + 1) * h];
                let mut acc = 0.0;
                for j in 0..h {
                    let dz = d_z2[j];
                    dw2_row[j] += hi * dz;
                    acc += dz * w2_row[j];
                }
                d_h1[i] = acc;
            }

            // Tanh1 + LayerNorm1 backward
            let mut sum_dx1_hat = 0.0;
            let mut sum_dx1_x1 = 0.0;
            for j in 0..h {
                let dln = d_h1[j] * (1.0 - h1[j] * h1[j]);
                d_ln1[j] = dln;
                grads.ln1_g[j] += dln * x1_hat[j];
                grads.ln1_b[j] += dln;
                let dxh = dln * p.ln1_g[j];
                d_x1_hat[j] = dxh;
                sum_dx1_hat += dxh;
                sum_dx1_x1 += dxh * x1_hat[j];
            }
            let mean_dx1_hat = sum_dx1_hat * inv_h;
            let mean_dx1_x1 = sum_dx1_x1 * inv_h;
            for j in 0..h {
                let dz = inv_std1 * (d_x1_hat[j] - mean_dx1_hat - x1_hat[j] * mean_dx1_x1);
                d_z1[j] = dz;
                grads.b1[j] += dz;
            }

            // Linear1 backward: d_W1 += x^T @ d_z1 (exact sparse-skip on x[i] == 0.0)
            for i in 0..obs_dim {
                let xi = obs[i];
                if xi != 0.0 {
                    let dw1_row = &mut grads.w1[i * h..(i + 1) * h];
                    for (dw, &dz) in dw1_row.iter_mut().zip(d_z1.iter()) {
                        *dw += xi * dz;
                    }
                }
            }
        }

        stats.total_loss = stats.policy_loss + stats.value_loss - ent_coef * stats.entropy;
        (stats, grads)
    }

    /// Exact analytical PPO forward/backward pass over `indices` (parallelized across Rayon chunks when large).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_ppo_loss_and_grads_indexed(
        &self,
        indices: &[usize],
        obs_all: &[f64],
        masks_all: &[bool],
        actions_all: &[usize],
        old_log_probs_all: &[f64],
        advantages_all: &[f64],
        returns_all: &[f64],
        clip_eps: f64,
        vf_coef: f64,
        ent_coef: f64,
        huber_delta: f64,
        parallel: bool,
    ) -> (PpoLossStats, PolicyValueWeights) {
        let b = indices.len();
        assert!(b > 0, "Empty minibatch");
        if !parallel || b < 64 {
            return self.accumulate_ppo_chunk(
                indices,
                b,
                obs_all,
                masks_all,
                actions_all,
                old_log_probs_all,
                advantages_all,
                returns_all,
                clip_eps,
                vf_coef,
                ent_coef,
                huber_delta,
            );
        }

        let chunk_size = 32usize;
        let parts: Vec<(PpoLossStats, PolicyValueWeights)> = indices
            .par_chunks(chunk_size)
            .map(|ch| {
                self.accumulate_ppo_chunk(
                    ch,
                    b,
                    obs_all,
                    masks_all,
                    actions_all,
                    old_log_probs_all,
                    advantages_all,
                    returns_all,
                    clip_eps,
                    vf_coef,
                    ent_coef,
                    huber_delta,
                )
            })
            .collect();

        let mut iter = parts.into_iter();
        let (mut stats, mut grads) = iter.next().unwrap();
        for (st, gr) in iter {
            stats.policy_loss += st.policy_loss;
            stats.value_loss += st.value_loss;
            stats.entropy += st.entropy;
            stats.approx_kl += st.approx_kl;
            stats.clip_frac += st.clip_frac;
            grads.add_assign(&gr);
        }
        stats.total_loss = stats.policy_loss + stats.value_loss - ent_coef * stats.entropy;
        (stats, grads)
    }

    /// Convenience dense-batch API matching Python `PolicyValueNet.compute_ppo_loss_and_grads`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_ppo_loss_and_grads(
        &self,
        obs_flat: &[f64],
        masks_flat: &[bool],
        actions: &[usize],
        old_log_probs: &[f64],
        advantages: &[f64],
        returns: &[f64],
        clip_eps: f64,
        vf_coef: f64,
        ent_coef: f64,
        huber_delta: f64,
    ) -> (PpoLossStats, PolicyValueWeights) {
        let b = actions.len();
        let indices: Vec<usize> = (0..b).collect();
        self.compute_ppo_loss_and_grads_indexed(
            &indices,
            obs_flat,
            masks_flat,
            actions,
            old_log_probs,
            advantages,
            returns,
            clip_eps,
            vf_coef,
            ent_coef,
            huber_delta,
            false,
        )
    }
}

/// Adam optimizer with global L2 gradient norm clipping, matching `demo/sim/maskable_ppo.py:AdamOptimizer`.
#[derive(Clone, Debug)]
pub struct AdamOptimizer {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub max_grad_norm: f64,
    pub t: u64,
    pub m: PolicyValueWeights,
    pub v: PolicyValueWeights,
}

impl AdamOptimizer {
    pub fn new(
        obs_dim: usize,
        num_actions: usize,
        hidden_dim: usize,
        lr: f64,
        max_grad_norm: f64,
    ) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            max_grad_norm,
            t: 0,
            m: PolicyValueWeights::zeros(obs_dim, num_actions, hidden_dim),
            v: PolicyValueWeights::zeros(obs_dim, num_actions, hidden_dim),
        }
    }

    #[inline]
    fn update_slice(
        params: &mut [f64],
        grads: &[f64],
        m: &mut [f64],
        v: &mut [f64],
        scale: f64,
        beta1: f64,
        beta2: f64,
        step_size: f64,
        eps: f64,
    ) {
        let one_m_b1 = 1.0 - beta1;
        let one_m_b2 = 1.0 - beta2;
        for i in 0..params.len() {
            let g = grads[i] * scale;
            let mi = m[i] * beta1 + one_m_b1 * g;
            let vi = v[i] * beta2 + one_m_b2 * (g * g);
            m[i] = mi;
            v[i] = vi;
            params[i] -= step_size * (mi / (vi.sqrt() + eps));
        }
    }

    pub fn step(
        &mut self,
        params: &mut PolicyValueWeights,
        grads: &PolicyValueWeights,
        lr_override: Option<f64>,
    ) -> f64 {
        let active_lr = lr_override.unwrap_or(self.lr);
        let grad_norm = grads.sum_sq().sqrt();
        let scale = if self.max_grad_norm > 0.0 && grad_norm > self.max_grad_norm {
            self.max_grad_norm / (grad_norm + 1e-12)
        } else {
            1.0
        };

        self.t += 1;
        let t_f = self.t as f64;
        let bc1 = 1.0 - self.beta1.powf(t_f);
        let bc2 = 1.0 - self.beta2.powf(t_f);
        let step_size = active_lr * bc2.sqrt() / bc1;

        let b1 = self.beta1;
        let b2 = self.beta2;
        let eps = self.eps;

        Self::update_slice(&mut params.w1, &grads.w1, &mut self.m.w1, &mut self.v.w1, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.b1, &grads.b1, &mut self.m.b1, &mut self.v.b1, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.ln1_g, &grads.ln1_g, &mut self.m.ln1_g, &mut self.v.ln1_g, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.ln1_b, &grads.ln1_b, &mut self.m.ln1_b, &mut self.v.ln1_b, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.w2, &grads.w2, &mut self.m.w2, &mut self.v.w2, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.b2, &grads.b2, &mut self.m.b2, &mut self.v.b2, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.ln2_g, &grads.ln2_g, &mut self.m.ln2_g, &mut self.v.ln2_g, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.ln2_b, &grads.ln2_b, &mut self.m.ln2_b, &mut self.v.ln2_b, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.wp, &grads.wp, &mut self.m.wp, &mut self.v.wp, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.bp, &grads.bp, &mut self.m.bp, &mut self.v.bp, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.wv, &grads.wv, &mut self.m.wv, &mut self.v.wv, scale, b1, b2, step_size, eps);
        Self::update_slice(&mut params.bv, &grads.bv, &mut self.m.bv, &mut self.v.bv, scale, b1, b2, step_size, eps);

        grad_norm
    }
}

/// Hyperparameters mirroring `demo/sim/maskable_ppo.py:MaskablePPOConfig`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MaskablePPOConfig {
    pub hidden_dim: usize,
    pub total_episodes: usize,
    pub episodes_per_update: usize,
    pub ppo_epochs: usize,
    pub minibatch_size: usize,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub clip_eps: f64,
    pub lr_start: f64,
    pub lr_end: f64,
    pub vf_coef: f64,
    pub ent_coef_start: f64,
    pub ent_coef_end: f64,
    pub max_grad_norm: f64,
    pub huber_delta: f64,
    pub val_interval_updates: usize,
    pub val_episodes: usize,
    pub val_seed_offset: i64,
    pub early_stop_patience: usize,
    pub early_stop_min_episodes: usize,
    pub early_stop_min_rel_delta: f64,
    pub seed: i64,
}

impl Default for MaskablePPOConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 128,
            total_episodes: 2400,
            episodes_per_update: 32,
            ppo_epochs: 4,
            minibatch_size: 256,
            gamma: 1.0,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            lr_start: 1.5e-3,
            lr_end: 2e-4,
            vf_coef: 0.5,
            ent_coef_start: 0.02,
            ent_coef_end: 0.003,
            max_grad_norm: 0.5,
            huber_delta: 1.0,
            val_interval_updates: 10,
            val_episodes: 16,
            val_seed_offset: 50000,
            early_stop_patience: 0,
            early_stop_min_episodes: 0,
            early_stop_min_rel_delta: 0.01,
            seed: 2026,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StepOutcome {
    pub reward: f64,
    pub done: bool,
    pub score: i64,
}

/// Abstract environment interface so PPO training & tests work cleanly over any battle environment.
pub trait PpoEnv: Send {
    fn obs_dim(&self) -> usize;
    fn num_actions(&self) -> usize;
    fn reset(&mut self, seed: i64, obs_out: &mut [f64], mask_out: &mut [bool]);
    fn step(&mut self, action_id: usize, obs_out: &mut [f64], mask_out: &mut [bool]) -> StepOutcome;
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalStats {
    pub mean: f64,
    pub median: f64,
    pub max: f64,
    pub min: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistoryRecord {
    pub update: usize,
    pub episodes: usize,
    pub train_mean: f64,
    pub train_max: f64,
    pub policy_loss: f64,
    pub value_loss: f64,
    pub entropy: f64,
    pub approx_kl: f64,
    pub val_mean: Option<f64>,
    pub val_max: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrainSummary {
    pub episodes_trained: usize,
    pub best_val_mean: f64,
    pub final_val_mean: f64,
    pub stopped_early: bool,
    pub elapsed_s: f64,
    pub history: Vec<HistoryRecord>,
}

struct EpisodeBuffer {
    obs: Vec<f64>,
    masks: Vec<bool>,
    acts: Vec<usize>,
    logps: Vec<f64>,
    advs: Vec<f64>,
    rets: Vec<f64>,
    final_score: i64,
}

fn collect_single_episode<E: PpoEnv>(
    env: &mut E,
    net: &PolicyValueNet,
    ep_seed: i64,
    gamma: f64,
    gae_lambda: f64,
    scratch: &mut InferenceScratch,
    obs_cur: &mut [f64],
    mask_cur: &mut [bool],
    obs_next: &mut [f64],
    mask_next: &mut [bool],
) -> EpisodeBuffer {
    let obs_dim = net.obs_dim();
    let num_actions = net.num_actions();

    // Deterministic per-episode action sampling RNG derived from ep_seed (thread-count invariant).
    let sample_seed = (ep_seed as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ 0x517C_C1B7_2722_0A95;
    let mut act_rng = FastRng::seed_from_u64(sample_seed);

    env.reset(ep_seed, obs_cur, mask_cur);

    let est_steps = 48;
    let mut ep_obs = Vec::with_capacity(est_steps * obs_dim);
    let mut ep_masks = Vec::with_capacity(est_steps * num_actions);
    let mut ep_acts = Vec::with_capacity(est_steps);
    let mut ep_logps = Vec::with_capacity(est_steps);
    let mut ep_vals = Vec::with_capacity(est_steps);
    let mut ep_rews = Vec::with_capacity(est_steps);

    let mut done = false;
    let mut final_score = 0i64;
    let mut guard = 0usize;
    while !done && guard < 1000 {
        guard += 1;
        let (action_id, logp, val) =
            net.select_action(obs_cur, mask_cur, Some(&mut act_rng), false, scratch);
        let outcome = env.step(action_id, obs_next, mask_next);
        ep_obs.extend_from_slice(obs_cur);
        ep_masks.extend_from_slice(mask_cur);
        ep_acts.push(action_id);
        ep_logps.push(logp);
        ep_vals.push(val);
        ep_rews.push(outcome.reward);
        obs_cur.copy_from_slice(obs_next);
        mask_cur.copy_from_slice(mask_next);
        done = outcome.done;
        final_score = outcome.score;
    }

    let t_len = ep_rews.len();
    let mut ep_adv = vec![0.0; t_len];
    let mut ep_ret = vec![0.0; t_len];
    let mut gae = 0.0;
    let mut next_val = 0.0;
    for t in (0..t_len).rev() {
        let delta = ep_rews[t] + gamma * next_val - ep_vals[t];
        gae = delta + gamma * gae_lambda * gae;
        ep_adv[t] = gae;
        ep_ret[t] = gae + ep_vals[t];
        next_val = ep_vals[t];
    }

    EpisodeBuffer {
        obs: ep_obs,
        masks: ep_masks,
        acts: ep_acts,
        logps: ep_logps,
        advs: ep_adv,
        rets: ep_ret,
        final_score,
    }
}

pub fn evaluate_greedy_parallel<E, F>(
    net: &PolicyValueNet,
    make_env: &F,
    seeds: &[i64],
) -> EvalStats
where
    E: PpoEnv,
    F: Fn() -> E + Sync,
{
    if seeds.is_empty() {
        return EvalStats {
            mean: 0.0,
            median: 0.0,
            max: 0.0,
            min: 0.0,
        };
    }
    let obs_dim = net.obs_dim();
    let num_actions = net.num_actions();
    let hidden_dim = net.hidden_dim();

    let mut scores: Vec<f64> = seeds
        .par_iter()
        .map_init(
            || {
                (
                    make_env(),
                    InferenceScratch::new(hidden_dim, num_actions),
                    vec![0.0; obs_dim],
                    vec![false; num_actions],
                    vec![0.0; obs_dim],
                    vec![false; num_actions],
                )
            },
            |(env, scratch, obs_cur, mask_cur, obs_next, mask_next), &s| {
                env.reset(s, obs_cur, mask_cur);
                let mut done = false;
                let mut final_score = 0i64;
                let mut guard = 0usize;
                while !done && guard < 1000 {
                    guard += 1;
                    // Fast single-legal shortcut matching Python evaluate_greedy
                    let mut single_legal = None;
                    let mut legal_cnt = 0usize;
                    for (idx, &is_leg) in mask_cur.iter().enumerate() {
                        if is_leg {
                            single_legal = Some(idx);
                            legal_cnt += 1;
                            if legal_cnt > 1 {
                                break;
                            }
                        }
                    }
                    let action_id = if legal_cnt == 1 {
                        single_legal.unwrap()
                    } else {
                        let (aid, _, _) = net.select_action(obs_cur, mask_cur, None, true, scratch);
                        aid
                    };
                    let out = env.step(action_id, obs_next, mask_next);
                    obs_cur.copy_from_slice(obs_next);
                    mask_cur.copy_from_slice(mask_next);
                    done = out.done;
                    final_score = out.score;
                }
                final_score as f64
            },
        )
        .collect();

    let n = scores.len() as f64;
    let sum: f64 = scores.iter().sum();
    let mean = sum / n;
    scores.sort_by(|a, b| a.total_cmp(b));
    let min = scores[0];
    let max = *scores.last().unwrap();
    let median = if scores.len() % 2 == 1 {
        scores[scores.len() / 2]
    } else {
        0.5 * (scores[scores.len() / 2 - 1] + scores[scores.len() / 2])
    };
    EvalStats {
        mean,
        median,
        max,
        min,
    }
}

/// Run full Maskable PPO training loop with Rayon multi-threaded rollout collection,
/// parallel greedy validation, and parallel minibatch gradient computation.
pub fn train_ppo<E, F>(
    make_env: F,
    cfg: &MaskablePPOConfig,
    num_threads: Option<usize>,
) -> (PolicyValueNet, TrainSummary)
where
    E: PpoEnv,
    F: Fn() -> E + Sync,
{
    let run_inner = || train_ppo_in_current_pool(&make_env, cfg);
    match num_threads {
        Some(n) if n > 0 => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .expect("Failed to create Rayon thread pool");
            pool.install(run_inner)
        }
        _ => run_inner(),
    }
}

fn train_ppo_in_current_pool<E, F>(
    make_env: &F,
    cfg: &MaskablePPOConfig,
) -> (PolicyValueNet, TrainSummary)
where
    E: PpoEnv,
    F: Fn() -> E + Sync,
{
    let t0 = Instant::now();
    let probe = make_env();
    let obs_dim = probe.obs_dim();
    let num_actions = probe.num_actions();
    drop(probe);

    let mut net = PolicyValueNet::new(obs_dim, num_actions, cfg.hidden_dim, cfg.seed);
    let mut opt = AdamOptimizer::new(
        obs_dim,
        num_actions,
        cfg.hidden_dim,
        cfg.lr_start,
        cfg.max_grad_norm,
    );
    let mut perm_rng = FastRng::seed_from_i64(cfg.seed);

    let ep_per_upd = cfg.episodes_per_update.max(1);
    let num_updates = ((cfg.total_episodes + ep_per_upd - 1) / ep_per_upd).max(1);
    let val_seeds: Vec<i64> = (0..cfg.val_episodes)
        .map(|i| cfg.seed + cfg.val_seed_offset + (i as i64))
        .collect();

    let mut best_val_mean = -1.0_f64;
    let mut best_weights = net.params.clone();
    let mut history: Vec<HistoryRecord> = Vec::with_capacity(num_updates);
    let mut episodes_done = 0usize;
    let mut last_val_stats: Option<EvalStats> = None;
    let mut last_val_upd = 0usize;
    let mut stale_vals = 0usize;
    let mut stopped_early = false;

    let mut b_obs: Vec<f64> = Vec::new();
    let mut b_masks: Vec<bool> = Vec::new();
    let mut b_acts: Vec<usize> = Vec::new();
    let mut b_old_logps: Vec<f64> = Vec::new();
    let mut b_adv: Vec<f64> = Vec::new();
    let mut b_ret: Vec<f64> = Vec::new();
    let mut perm: Vec<usize> = Vec::new();

    for upd in 1..=num_updates {
        let frac = ((upd - 1) as f64) / ((num_updates.saturating_sub(1).max(1)) as f64);
        let lr_now = cfg.lr_start + frac * (cfg.lr_end - cfg.lr_start);
        let ent_now = cfg.ent_coef_start + frac * (cfg.ent_coef_end - cfg.ent_coef_start);

        let ep_this_upd = ep_per_upd.min(cfg.total_episodes.saturating_sub(episodes_done));
        if ep_this_upd == 0 {
            break;
        }
        let base_ep = episodes_done;
        episodes_done += ep_this_upd;

        // Collect `ep_this_upd` rollouts in parallel with Rayon; order is deterministic (`0..ep_this_upd`).
        let episodes: Vec<EpisodeBuffer> = (0..ep_this_upd)
            .into_par_iter()
            .map_init(
                || {
                    (
                        make_env(),
                        InferenceScratch::new(cfg.hidden_dim, num_actions),
                        vec![0.0; obs_dim],
                        vec![false; num_actions],
                        vec![0.0; obs_dim],
                        vec![false; num_actions],
                    )
                },
                |(env, scratch, obs_cur, mask_cur, obs_next, mask_next), i| {
                    let ep_seed = cfg.seed + ((base_ep + i) as i64);
                    collect_single_episode(
                        env,
                        &net,
                        ep_seed,
                        cfg.gamma,
                        cfg.gae_lambda,
                        scratch,
                        obs_cur,
                        mask_cur,
                        obs_next,
                        mask_next,
                    )
                },
            )
            .collect();

        let total_steps: usize = episodes.iter().map(|e| e.acts.len()).sum();
        b_obs.clear();
        b_masks.clear();
        b_acts.clear();
        b_old_logps.clear();
        b_adv.clear();
        b_ret.clear();
        b_obs.reserve(total_steps * obs_dim);
        b_masks.reserve(total_steps * num_actions);
        b_acts.reserve(total_steps);
        b_old_logps.reserve(total_steps);
        b_adv.reserve(total_steps);
        b_ret.reserve(total_steps);

        let mut train_sum = 0.0_f64;
        let mut train_max = f64::NEG_INFINITY;
        for ep in &episodes {
            let sc = ep.final_score as f64;
            train_sum += sc;
            if sc > train_max {
                train_max = sc;
            }
            b_obs.extend_from_slice(&ep.obs);
            b_masks.extend_from_slice(&ep.masks);
            b_acts.extend_from_slice(&ep.acts);
            b_old_logps.extend_from_slice(&ep.logps);
            b_adv.extend_from_slice(&ep.advs);
            b_ret.extend_from_slice(&ep.rets);
        }
        let train_mean = train_sum / (ep_this_upd as f64);

        let n_samples = b_acts.len();
        let mut last_stats = PpoLossStats::default();
        if n_samples > 0 {
            let inv_n = 1.0 / (n_samples as f64);
            let adv_mean: f64 = b_adv.iter().sum::<f64>() * inv_n;
            let mut adv_var = 0.0;
            for &a in &b_adv {
                let d = a - adv_mean;
                adv_var += d * d;
            }
            let adv_std = (adv_var * inv_n).sqrt();
            let inv_std = 1.0 / (adv_std + 1e-8);
            for a in &mut b_adv {
                *a = (*a - adv_mean) * inv_std;
            }

            let mb_size = cfg.minibatch_size.max(1).min(n_samples);
            perm.clear();
            perm.extend(0..n_samples);

            for _ in 0..cfg.ppo_epochs {
                perm_rng.shuffle(&mut perm);
                let mut start = 0usize;
                while start < n_samples {
                    let end = (start + mb_size).min(n_samples);
                    let mb_idx = &perm[start..end];
                    let (stats, grads) = net.compute_ppo_loss_and_grads_indexed(
                        mb_idx,
                        &b_obs,
                        &b_masks,
                        &b_acts,
                        &b_old_logps,
                        &b_adv,
                        &b_ret,
                        cfg.clip_eps,
                        cfg.vf_coef,
                        ent_now,
                        cfg.huber_delta,
                        true,
                    );
                    opt.step(&mut net.params, &grads, Some(lr_now));
                    last_stats = stats;
                    start = end;
                }
            }
        }

        let mut rec = HistoryRecord {
            update: upd,
            episodes: episodes_done,
            train_mean,
            train_max: if train_max.is_finite() { train_max } else { 0.0 },
            policy_loss: last_stats.policy_loss,
            value_loss: last_stats.value_loss,
            entropy: last_stats.entropy,
            approx_kl: last_stats.approx_kl,
            val_mean: None,
            val_max: None,
        };

        let do_val = (cfg.val_interval_updates > 0 && upd % cfg.val_interval_updates == 0)
            || (upd == num_updates)
            || (episodes_done >= cfg.total_episodes);

        if do_val && !val_seeds.is_empty() {
            let val_stats = evaluate_greedy_parallel(&net, make_env, &val_seeds);
            let val_mean = val_stats.mean;
            rec.val_mean = Some(val_mean);
            rec.val_max = Some(val_stats.max);
            last_val_upd = upd;
            last_val_stats = Some(val_stats);

            let rel_base = best_val_mean.abs().max(1e-6);
            let rel_improved = (best_val_mean < 0.0)
                || ((val_mean - best_val_mean) / rel_base > cfg.early_stop_min_rel_delta);
            if val_mean > best_val_mean {
                best_val_mean = val_mean;
                best_weights = net.params.clone();
            }
            if cfg.early_stop_patience > 0 && episodes_done >= cfg.early_stop_min_episodes {
                if rel_improved {
                    stale_vals = 0;
                } else {
                    stale_vals += 1;
                    if stale_vals >= cfg.early_stop_patience {
                        stopped_early = true;
                    }
                }
            }
        }

        history.push(rec);
        if stopped_early {
            break;
        }
    }

    let final_val_stats = match (&last_val_stats, history.last()) {
        (Some(st), Some(last_rec)) if last_val_upd == last_rec.update => st.clone(),
        _ => evaluate_greedy_parallel(&net, make_env, &val_seeds),
    };
    if best_val_mean < 0.0 {
        best_val_mean = final_val_stats.mean;
        best_weights = net.params.clone();
    }
    net.params = best_weights;

    let summary = TrainSummary {
        episodes_trained: episodes_done,
        best_val_mean,
        final_val_mean: final_val_stats.mean,
        stopped_early,
        elapsed_s: t0.elapsed().as_secs_f64(),
        history,
    };
    (net, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_orthogonal_init_orthonormality() {
        let mut rng = FastRng::seed_from_i64(42);
        // Tall matrix: Q^T Q = gain^2 I
        let rows = 20;
        let cols = 8;
        let gain = 1.5;
        let q = orthogonal_init(&mut rng, rows, cols, gain);
        for c1 in 0..cols {
            for c2 in 0..cols {
                let mut dot = 0.0;
                for r in 0..rows {
                    dot += q[r * cols + c1] * q[r * cols + c2];
                }
                let expected = if c1 == c2 { gain * gain } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-12,
                    "tall ortho diff at ({c1},{c2}): {dot} vs {expected}"
                );
            }
        }
        // Wide matrix: Q Q^T = gain^2 I
        let rows = 6;
        let cols = 15;
        let q = orthogonal_init(&mut rng, rows, cols, gain);
        for r1 in 0..rows {
            for r2 in 0..rows {
                let mut dot = 0.0;
                for c in 0..cols {
                    dot += q[r1 * cols + c] * q[r2 * cols + c];
                }
                let expected = if r1 == r2 { gain * gain } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-12,
                    "wide ortho diff at ({r1},{r2}): {dot} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn test_ppo_gradients_finite_difference() {
        let obs_dim = 7;
        let num_actions = 5;
        let hidden_dim = 6;
        let batch_size = 4;

        let mut net = PolicyValueNet::new(obs_dim, num_actions, hidden_dim, 123);
        let mut rng = FastRng::seed_from_i64(999);

        // Give non-trivial ln weights/biases so all 12 param tensors are exercised.
        for v in &mut net.params.b1 {
            *v = rng.normal() * 0.2;
        }
        for v in &mut net.params.ln1_g {
            *v = 1.0 + rng.normal() * 0.1;
        }
        for v in &mut net.params.ln1_b {
            *v = rng.normal() * 0.1;
        }
        for v in &mut net.params.b2 {
            *v = rng.normal() * 0.2;
        }
        for v in &mut net.params.ln2_g {
            *v = 1.0 + rng.normal() * 0.1;
        }
        for v in &mut net.params.ln2_b {
            *v = rng.normal() * 0.1;
        }
        for v in &mut net.params.bp {
            *v = rng.normal() * 0.2;
        }
        net.params.bv[0] = 0.35;

        let mut obs = vec![0.0; batch_size * obs_dim];
        for (i, v) in obs.iter_mut().enumerate() {
            // Mix zeros and nonzeros to test exact sparse skip too
            *v = if i % 3 == 0 { 0.0 } else { rng.normal() };
        }
        let masks = vec![
            true, true, false, true, false,
            false, true, true, true, true,
            true, false, true, false, true,
            true, true, true, true, false,
        ];
        let actions = vec![1usize, 3, 2, 0];

        // Compute current log_probs as baseline and slightly perturb old_log_probs so ratio != 1
        // while staying cleanly away from the clipping kink.
        let (init_logits, _) = net.forward_batch(&obs, batch_size);
        let mut old_log_probs = vec![0.0; batch_size];
        let mut p_buf = vec![0.0; num_actions];
        let mut lp_buf = vec![0.0; num_actions];
        for b in 0..batch_size {
            masked_log_softmax_row(
                &init_logits[b * num_actions..(b + 1) * num_actions],
                &masks[b * num_actions..(b + 1) * num_actions],
                &mut p_buf,
                &mut lp_buf,
            );
            old_log_probs[b] = lp_buf[actions[b]] + (if b % 2 == 0 { 0.03 } else { -0.02 });
        }

        let advantages = vec![0.8, -0.5, 1.2, -0.3];
        // Mix Huber quadratic (|err| < delta) and linear (|err| > delta) regimes
        let returns = vec![0.4, -2.5, 3.0, 0.1];
        let clip_eps = 0.2;
        let vf_coef = 0.5;
        let ent_coef = 0.03;
        let huber_delta = 1.0;

        let (_stats, grads) = net.compute_ppo_loss_and_grads(
            &obs,
            &masks,
            &actions,
            &old_log_probs,
            &advantages,
            &returns,
            clip_eps,
            vf_coef,
            ent_coef,
            huber_delta,
        );

        let eps = 1e-6;
        let mut check_param = |name: &str,
                               get_mut: fn(&mut PolicyValueWeights) -> &mut [f64],
                               ana: &[f64]| {
            let n = ana.len();
            let mut max_err = 0.0_f64;
            for i in 0..n {
                let orig = get_mut(&mut net.params)[i];
                get_mut(&mut net.params)[i] = orig + eps;
                let (st_p, _) = net.compute_ppo_loss_and_grads(
                    &obs,
                    &masks,
                    &actions,
                    &old_log_probs,
                    &advantages,
                    &returns,
                    clip_eps,
                    vf_coef,
                    ent_coef,
                    huber_delta,
                );
                get_mut(&mut net.params)[i] = orig - eps;
                let (st_m, _) = net.compute_ppo_loss_and_grads(
                    &obs,
                    &masks,
                    &actions,
                    &old_log_probs,
                    &advantages,
                    &returns,
                    clip_eps,
                    vf_coef,
                    ent_coef,
                    huber_delta,
                );
                get_mut(&mut net.params)[i] = orig;

                let num_g = (st_p.total_loss - st_m.total_loss) / (2.0 * eps);
                let err = (ana[i] - num_g).abs();
                let denom = ana[i].abs().max(num_g.abs()).max(1.0);
                let rel_err = err / denom;
                if rel_err > max_err {
                    max_err = rel_err;
                }
                assert!(
                    rel_err < 1e-6,
                    "Grad mismatch for {name}[{i}]: analytical={} numerical={} rel_err={}",
                    ana[i],
                    num_g,
                    rel_err
                );
            }
            assert!(max_err < 1e-6, "max_err for {name} = {max_err}");
        };

        check_param("W1", |w| &mut w.w1, &grads.w1);
        check_param("b1", |w| &mut w.b1, &grads.b1);
        check_param("ln1_g", |w| &mut w.ln1_g, &grads.ln1_g);
        check_param("ln1_b", |w| &mut w.ln1_b, &grads.ln1_b);
        check_param("W2", |w| &mut w.w2, &grads.w2);
        check_param("b2", |w| &mut w.b2, &grads.b2);
        check_param("ln2_g", |w| &mut w.ln2_g, &grads.ln2_g);
        check_param("ln2_b", |w| &mut w.ln2_b, &grads.ln2_b);
        check_param("Wp", |w| &mut w.wp, &grads.wp);
        check_param("bp", |w| &mut w.bp, &grads.bp);
        check_param("Wv", |w| &mut w.wv, &grads.wv);
        check_param("bv", |w| &mut w.bv, &grads.bv);
    }

    struct ToyMaskedEnv {
        step_idx: usize,
        target: usize,
        score: i64,
        rng: FastRng,
    }

    impl ToyMaskedEnv {
        fn new() -> Self {
            Self {
                step_idx: 0,
                target: 0,
                score: 0,
                rng: FastRng::seed_from_i64(0),
            }
        }

        fn write_obs_mask(&self, obs: &mut [f64], mask: &mut [bool]) {
            obs.fill(0.0);
            obs[self.target] = 1.0;
            obs[4] = (self.step_idx as f64) / 3.0;
            mask.fill(true);
            // Mask out one distractor action
            mask[(self.target + 2) % 4] = false;
        }
    }

    impl PpoEnv for ToyMaskedEnv {
        fn obs_dim(&self) -> usize {
            5
        }
        fn num_actions(&self) -> usize {
            4
        }
        fn reset(&mut self, seed: i64, obs_out: &mut [f64], mask_out: &mut [bool]) {
            self.rng = FastRng::seed_from_i64(seed);
            self.step_idx = 0;
            self.score = 0;
            self.target = self.rng.gen_range_usize(4);
            self.write_obs_mask(obs_out, mask_out);
        }
        fn step(&mut self, action_id: usize, obs_out: &mut [f64], mask_out: &mut [bool]) -> StepOutcome {
            let hit = action_id == self.target;
            let rew = if hit { 1.0 } else { 0.0 };
            if hit {
                self.score += 100;
            }
            self.step_idx += 1;
            let done = self.step_idx >= 3;
            if !done {
                self.target = self.rng.gen_range_usize(4);
                self.write_obs_mask(obs_out, mask_out);
            } else {
                obs_out.fill(0.0);
                mask_out.fill(false);
            }
            StepOutcome {
                reward: rew,
                done,
                score: self.score,
            }
        }
    }

    #[test]
    fn test_parallel_ppo_learns_and_is_thread_deterministic() {
        let cfg = MaskablePPOConfig {
            hidden_dim: 16,
            total_episodes: 128,
            episodes_per_update: 16,
            ppo_epochs: 4,
            minibatch_size: 64,
            lr_start: 1e-2,
            lr_end: 5e-3,
            val_interval_updates: 4,
            val_episodes: 16,
            seed: 77,
            ..Default::default()
        };
        let (net1, sum1) = train_ppo(ToyMaskedEnv::new, &cfg, Some(1));
        let (net4, sum4) = train_ppo(ToyMaskedEnv::new, &cfg, Some(4));

        assert!(
            sum1.best_val_mean >= 250.0,
            "expected toy env mastery >= 250, got {}",
            sum1.best_val_mean
        );
        assert_eq!(sum1.episodes_trained, 128);
        assert_eq!(sum4.episodes_trained, 128);
        assert!((sum1.best_val_mean - sum4.best_val_mean).abs() < 1e-9);
        assert!((net1.params.bv[0] - net4.params.bv[0]).abs() < 1e-12);
        for (&a, &b) in net1.params.wp.iter().zip(net4.params.wp.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
