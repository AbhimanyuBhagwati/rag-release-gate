//! The docs bot under test. Everything that can regress is a field of `Config`.
use anyhow::Result;
use embed::Encoder;
use ragcore::{
    bm25::{rank, rrf, Bm25},
    simd::{binarize, dot_f32, hamming},
};
use serde::{Deserialize, Serialize};
use std::path::Path;
#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Config {
    pub name: String,
    pub chunk_words: usize,
    pub top_k: usize,
    pub hybrid: bool,
    pub one_bit: bool,
    /// Share of documentation files missing from the index, as after a failed sync
    pub missing: f64,
    pub prompt: String,
    pub temperature: f32,
}
impl Default for Config {
    fn default() -> Self {
        Self { name: "baseline".into(), chunk_words: 220, top_k: 4, hybrid: true, one_bit: false, missing: 0.0, prompt: "You answer questions about the vLLM documentation using only the excerpts. Answer in one short sentence and include the exact name, flag or value.".into(), temperature: 0.7 }
    }
}
pub fn files(dir: &Path) -> Result<Vec<(String, String)>> {
    fn go(d: &Path, o: &mut Vec<(String, String)>) -> Result<()> {
        let mut e: Vec<_> = std::fs::read_dir(d)?.collect::<std::io::Result<_>>()?;
        e.sort_by_key(|x| x.path());
        for x in e {
            let p = x.path();
            if p.is_dir() {
                go(&p, o)?;
            } else if p.extension().is_some_and(|e| e == "md") {
                o.push((p.to_string_lossy().into(), std::fs::read_to_string(&p)?));
            }
        }
        Ok(())
    }
    let mut o = vec![];
    go(dir, &mut o)?;
    Ok(o)
}
/// Split at headings, then by size, and keep the heading with each piece.
pub fn chunks(f: &[(String, String)], n: usize) -> Vec<(String, String)> {
    let mut o = vec![];
    for (name, t) in f {
        let (mut h, mut cur, mut k, mut code) = (String::new(), String::new(), 0, false);
        let mut out = |h: &str, c: &mut String, k: &mut usize| {
            if *k >= 8 {
                o.push((name.clone(), format!("{h}\n{}", c.trim())));
            }
            c.clear();
            *k = 0;
        };
        for l in t.lines() {
            if l.trim_start().starts_with("```") {
                code = !code;
            }
            if !code && l.starts_with('#') {
                out(&h, &mut cur, &mut k);
                h = l.trim_start_matches(['#', ' ']).to_string();
                continue;
            }
            let w = l.split_whitespace().count();
            if k > 0 && k + w > n {
                out(&h, &mut cur, &mut k);
            }
            cur.push_str(l);
            cur.push('\n');
            k += w;
        }
        out(&h, &mut cur, &mut k);
    }
    o
}
pub struct Bot<'a> {
    pub cfg: Config,
    chunks: Vec<(String, String)>,
    v: Vec<f32>,
    bits: Vec<Vec<u64>>,
    bm: Bm25,
    enc: &'a Encoder,
}
impl<'a> Bot<'a> {
    pub fn build(cfg: &Config, f: &[(String, String)], enc: &'a Encoder) -> Result<Self> {
        let keep: Vec<(String, String)> = f
            .iter()
            .filter(|x| {
                (x.0.bytes().fold(7u64, |h, b| h.wrapping_mul(1099511628211) ^ b as u64) >> 20) % 1000
                    >= (cfg.missing * 1000.0) as u64
            })
            .cloned()
            .collect();
        let c = chunks(&keep, cfg.chunk_words);
        let t: Vec<&str> = c.iter().map(|x| x.1.as_str()).collect();
        let v = enc.embed(&t, 8192)?;
        Ok(Self {
            bm: Bm25::build(&t),
            bits: v.chunks(enc.dim).map(binarize).collect(),
            v,
            chunks: c,
            cfg: cfg.clone(),
            enc,
        })
    }
    pub fn len(&self) -> usize {
        self.chunks.len()
    }
    pub fn prompts(&self, qs: &[String]) -> Result<Vec<(String, String)>> {
        let d = self.enc.dim;
        let q = self.enc.embed(
            &qs.iter()
                .map(|x| format!("Represent this sentence for searching relevant passages: {x}"))
                .collect::<Vec<_>>(),
            8192,
        )?;
        Ok(qs
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let x = &q[i * d..(i + 1) * d];
                let s: Vec<f32> = if self.cfg.one_bit {
                    let b = binarize(x);
                    self.bits.iter().map(|y| -(hamming(&b, y) as f32)).collect()
                } else {
                    self.v.chunks(d).map(|y| dot_f32(x, y)).collect()
                };
                let o = if self.cfg.hybrid {
                    rrf(&[rank(&s), rank(&self.bm.scores(t))], self.chunks.len())
                } else {
                    rank(&s)
                };
                let ctx = o[..self.cfg.top_k.min(o.len())]
                    .iter()
                    .enumerate()
                    .map(|(k, j)| format!("[{}]\n{}", k + 1, self.chunks[*j].1))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                (self.cfg.prompt.clone(), format!("{ctx}\n\nQuestion: {t}"))
            })
            .collect())
    }
}
fn norm(s: &str) -> String {
    let mut o = String::from(" ");
    for c in s.to_lowercase().chars() {
        if c.is_alphanumeric() {
            o.push(c);
        } else if !o.ends_with(' ') {
            o.push(' ');
        }
    }
    if !o.ends_with(' ') {
        o.push(' ');
    }
    o
}
/// Pass when the answer contains the key as whole words. No model is involved, so grading adds no noise.
pub fn pass(answer: &str, key: &str) -> bool {
    let k = norm(key);
    k.len() > 2 && norm(answer).contains(&k)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grading() {
        assert!(pass("Use `--max-num-seqs` to set it.", "--max-num-seqs"));
        assert!(!pass("It is 160 tokens.", "16"));
        assert!(pass("It's 16.", "16"));
        assert!(!pass("anything", "--"));
    }
}
