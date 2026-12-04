//! Core Gakumas arithmetic (`ceil_int`) and fast deterministic PRNG.

/// Global Gakumas round-up rule matching Python `demo/core/rules.py:ceil_int`:
/// any positive fractional remainder rounds up (e.g. 1.1 -> 2, 1.6 -> 2, 2.0 -> 2)
/// while suppressing IEEE-754 floating-point noise within 1e-9 of an integer.
#[inline]
pub fn ceil_int(value: f64) -> i64 {
    let rounded = value.round_ties_even();
    if (value - rounded).abs() < 1e-9 {
        rounded as i64
    } else {
        value.ceil() as i64
    }
}

/// Fast, deterministic Xoshiro256++ PRNG seeded via SplitMix64.
/// Platform-independent and zero-dependency.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastRng {
    s: [u64; 4],
}

impl FastRng {
    #[inline]
    fn splitmix64(x: &mut u64) -> u64 {
        *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn seed_from_u64(seed: u64) -> Self {
        let mut state = seed;
        let s0 = Self::splitmix64(&mut state);
        let s1 = Self::splitmix64(&mut state);
        let s2 = Self::splitmix64(&mut state);
        let s3 = Self::splitmix64(&mut state);
        Self {
            s: [s0, s1, s2, s3],
        }
    }

    #[inline]
    pub fn seed_from_i64(seed: i64) -> Self {
        Self::seed_from_u64(seed as u64)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Unbiased uniform integer in `[0, upper)`. Panics if `upper == 0`.
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        let bound = upper as u64;
        if bound <= 1 {
            return 0;
        }
        // Lemire's rejection-free-in-the-common-case unbiased bounded random.
        let mut m = (self.next_u64() as u128) * (bound as u128);
        let mut lo = m as u64;
        if lo < bound {
            let threshold = bound.wrapping_neg() % bound;
            while lo < threshold {
                m = (self.next_u64() as u128) * (bound as u128);
                lo = m as u64;
            }
        }
        (m >> 64) as usize
    }

    /// Inclusive integer in `[low, high]`.
    #[inline]
    pub fn gen_range_inclusive_usize(&mut self, low: usize, high: usize) -> usize {
        debug_assert!(low <= high);
        low + self.gen_range_usize(high - low + 1)
    }

    /// Fisher-Yates in-place shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        if len <= 1 {
            return;
        }
        for i in (1..len).rev() {
            let j = self.gen_range_usize(i + 1);
            slice.swap(i, j);
        }
    }

    /// Standard normal `N(0, 1)` sample via Box-Muller transform.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ceil_int_exact_parity() {
        assert_eq!(ceil_int(0.0), 0);
        assert_eq!(ceil_int(1.0), 1);
        assert_eq!(ceil_int(2.0), 2);
        assert_eq!(ceil_int(1.1), 2);
        assert_eq!(ceil_int(1.6), 2);
        assert_eq!(ceil_int(1.000001), 2);
        // IEEE-754 noise suppression (< 1e-9)
        assert_eq!(ceil_int(2.0 + 1e-12), 2);
        assert_eq!(ceil_int(2.0 - 1e-12), 2);
        assert_eq!(ceil_int(100.0 * 1.1), 110);
        assert_eq!(ceil_int(3.0 * 0.1 * 10.0), 3);
        assert_eq!(ceil_int(14.0 * 1.1), 16); // 15.4 -> 16
        assert_eq!(ceil_int(-1.1), -1);
        assert_eq!(ceil_int(-2.0 + 1e-12), -2);
    }

    #[test]
    fn test_fast_rng_determinism_and_bounds() {
        let mut r1 = FastRng::seed_from_i64(2026);
        let mut r2 = FastRng::seed_from_i64(2026);
        for _ in 0..1000 {
            assert_eq!(r1.next_u64(), r2.next_u64());
            let f = r1.next_f64();
            assert!((0.0..1.0).contains(&f));
            let _ = r2.next_f64();
            let k = r1.gen_range_usize(17);
            assert!(k < 17);
            assert_eq!(k, r2.gen_range_usize(17));
        }

        let mut arr1: Vec<usize> = (0..22).collect();
        let mut arr2: Vec<usize> = (0..22).collect();
        r1.shuffle(&mut arr1);
        r2.shuffle(&mut arr2);
        assert_eq!(arr1, arr2);
        assert_ne!(arr1, (0..22).collect::<Vec<_>>());
    }
}
