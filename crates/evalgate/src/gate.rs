//! Release rules. Each sees paired pass/fail results and says whether to block.
use ragcore::stats::binom_cdf;
/// Exact one-sided paired test: P(at least b losses among b + c changed questions | coin flip).
pub fn p_worse(b: u64, c: u64) -> f64 {
    if b == 0 {
        1.0
    } else {
        1.0 - binom_cdf(b - 1, b + c, 0.5)
    }
}
/// Sequential test by betting. Each step draws a random question and fresh answers from both versions.
/// If the update is not worse on average, wealth cannot be expected to grow, so reaching 1/alpha has
/// probability at most alpha however often we look (Ville's inequality).
pub struct Betting {
    w: Vec<f64>,
    pub steps: usize,
}
const BETS: [f64; 5] = [0.05, 0.1, 0.2, 0.4, 0.7];
impl Default for Betting {
    fn default() -> Self {
        Self { w: vec![1.0; BETS.len()], steps: 0 }
    }
}
impl Betting {
    pub fn push(&mut self, old: bool, new: bool) -> f64 {
        self.steps += 1;
        let x = old as i32 as f64 - new as i32 as f64;
        self.w.iter_mut().zip(BETS).for_each(|(w, l)| *w *= 1.0 + l * x);
        self.wealth()
    }
    pub fn wealth(&self) -> f64 {
        self.w.iter().sum::<f64>() / self.w.len() as f64
    }
}
/// Exact shuffle test for repeated runs. `k[q]` holds how often the old and the new version passed question q in `m` runs
/// each. If nothing changed, the passes of each question are split between the two versions at random, so the old
/// version's share is hypergeometric. Summed over questions by convolution. Returns P(old passes >= observed).
pub fn p_shuffle(k: &[(u32, u32)], m: u32) -> f64 {
    let choose = |n: u32, r: u32| (0..r).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64);
    let mut dist = vec![1.0f64];
    let (mut seen, mut base) = (0u32, 0u32);
    for &(a, b) in k {
        let t = a + b;
        if t == 0 || t == 2 * m {
            continue; // always right or always wrong in both: no information
        }
        let (lo, hi) = (t.saturating_sub(m), t.min(m));
        let z = choose(2 * m, t);
        let h: Vec<f64> = (lo..=hi).map(|x| choose(m, x) * choose(m, t - x) / z).collect();
        let mut next = vec![0.0; dist.len() + h.len() - 1];
        for (i, u) in dist.iter().enumerate() {
            for (j, v) in h.iter().enumerate() {
                next[i + j] += u * v;
            }
        }
        dist = next;
        seen += a;
        base += lo;
    }
    dist[(seen - base) as usize..].iter().sum::<f64>().min(1.0)
}
#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    #[test]
    fn shuffle_test() {
        assert_eq!(p_shuffle(&[(5, 5), (0, 0)], 5), 1.0);
        // one question, five passes before and none after: 1 way in C(10, 5)
        assert!((p_shuffle(&[(5, 0)], 5) - 1.0 / 252.0).abs() < 1e-12);
        // under no change it must reject at most 5% of the time
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(4);
        let rate = [0.1, 0.5, 0.9, 0.98, 0.7, 0.3];
        let hits = (0..4000)
            .filter(|_| {
                let k: Vec<_> = (0..60)
                    .map(|q| {
                        let mut d = || (0..5).filter(|_| r.random_bool(rate[q % 6])).count() as u32;
                        (d(), d())
                    })
                    .collect();
                p_shuffle(&k, 5) < 0.05
            })
            .count();
        assert!(hits <= 240, "{hits}");
    }
    #[test]
    fn exact_test() {
        assert!((p_worse(9, 1) - 0.0107421875).abs() < 1e-9);
        assert_eq!(p_worse(0, 5), 1.0);
    }
    #[test]
    fn betting_keeps_its_promise() {
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let mut bad = 0;
        for _ in 0..4000 {
            let mut b = Betting::default();
            if (0..1000).any(|_| b.push(r.random_bool(0.6), r.random_bool(0.6)) >= 20.0) {
                bad += 1;
            }
        }
        assert!(bad <= 230, "{bad} false blocks in 4000");
    }
    #[test]
    fn betting_finds_a_big_drop() {
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(2);
        let n = (0..500)
            .filter(|_| {
                let mut b = Betting::default();
                (0..1000).any(|_| b.push(r.random_bool(0.7), r.random_bool(0.5)) >= 20.0)
            })
            .count();
        assert!(n > 480, "{n}");
    }
}
