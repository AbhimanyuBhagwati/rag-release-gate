//! Project 5: run 100 questions before a release and block it when answers get worse.
mod bot;
mod gate;
use anyhow::Result;
use bot::*;
use clap::{Parser, Subcommand};
use embed::Encoder;
use gate::*;
use ragcore::{
    llm::{Llm, Opts},
    stats::*,
};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};
#[derive(Parser)]
struct A {
    #[command(subcommand)]
    c: C,
    #[arg(long, global = true, default_value = "http://127.0.0.1:8100")]
    base: String,
}
#[derive(Subcommand)]
enum C {
    /// Build and validate the 100-question test set
    Make,
    /// Sample every version many times to learn its true pass rate
    Pool {
        #[arg(long, default_value_t = 16)]
        samples: u32,
        /// Use this temperature for every version, and only the main updates
        #[arg(long)]
        temperature: Option<f32>,
        #[arg(long, default_value = "pool.json")]
        out: String,
    },
    /// Replay thousands of releases through each rule
    Simulate {
        #[arg(long, default_value_t = 4000)]
        reps: usize,
        #[arg(long, default_value = "pool.json")]
        pool: String,
        #[arg(long, default_value = "simulate.json")]
        out: String,
    },
    /// The real gate: exit code 1 blocks the release
    Gate {
        #[arg(long)]
        candidate: PathBuf,
        #[arg(long)]
        baseline: Option<PathBuf>,
        /// passes: ask all questions up to five times, look after each pass. betting: draw random questions.
        #[arg(long, default_value = "passes")]
        rule: String,
        /// Budget for the betting rule. 500 comparisons cost as much as five passes over 100 questions.
        #[arg(long, default_value_t = 500)]
        max_steps: usize,
        #[arg(long, default_value_t = 16)]
        conc: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
}
#[derive(Serialize, Deserialize, Clone)]
struct Q {
    question: String,
    key: String,
    file: String,
}
/// The gate asks every question at most this many times.
const PASSES: u32 = 5;
const R: &str = "results";
fn save<T: Serialize>(f: &str, x: &T) -> Result<()> {
    std::fs::create_dir_all(R)?;
    Ok(std::fs::write(format!("{R}/{f}"), serde_json::to_string_pretty(x)?)?)
}
fn read<T: serde::de::DeserializeOwned>(p: impl AsRef<Path>) -> Result<T> {
    Ok(serde_json::from_str(&std::fs::read_to_string(p)?)?)
}
fn versions() -> Vec<Config> {
    let b = Config::default();
    let v = |n: &str, f: &dyn Fn(&mut Config)| {
        let mut c = b.clone();
        c.name = n.into();
        f(&mut c);
        c
    };
    vec![
        b.clone(),
        v("same version again", &|_| {}),
        v("1-bit vectors", &|c| c.one_bit = true),
        v("keyword search removed", &|c| c.hybrid = false),
        v("10% of docs missing", &|c| c.missing = 0.10),
        v("25% of docs missing", &|c| c.missing = 0.25),
        v("top 4 to top 2", &|c| c.top_k = 2),
        v("top 4 to top 1", &|c| c.top_k = 1),
        v("tiny chunks", &|c| c.chunk_words = 60),
        v("prompt loses its rules", &|c| c.prompt = "You are a friendly assistant.".into()),
        v("top 4 to top 8", &|c| c.top_k = 8),
    ]
}
fn main() -> Result<()> {
    let a = A::parse();
    let rt = tokio::runtime::Runtime::new()?;
    let llm = Llm::new(&a.base, "llm");
    let docs = files(Path::new("data/docs/vllm"))?;
    let enc = || Encoder::load(Path::new("models/bge-small-en-v1.5"), embed::device(false)?, 512, true);
    match a.c {
        C::Make => {
            let llm = llm.with_cache(Path::new("data/cache/p5.jsonl"))?;
            let mut c = chunks(&docs, 220);
            c.retain(|x| x.1.split_whitespace().count() > 60);
            let mut r = ChaCha8Rng::seed_from_u64(3);
            c.shuffle(&mut r);
            let mut per: std::collections::HashMap<String, usize> = Default::default();
            c.retain(|x| {
                let n = per.entry(x.0.clone()).or_default();
                *n += 1;
                *n <= 2
            });
            c.truncate(420);
            let schema = serde_json::json!({"type":"object","properties":{"question":{"type":"string","maxLength":220},"key":{"type":"string","maxLength":60}},"required":["question","key"],"additionalProperties":false});
            let sys = "Write one question a developer would ask that this documentation excerpt answers. The question must make sense without seeing the excerpt, so name the feature it is about. \"key\" is the short exact answer copied from the excerpt: a flag, name, number, file or command of 1 to 5 words. The key must not appear in the question.";
            let g = rt.block_on(llm.many(
                &c.iter().map(|x| (sys.into(), format!("File: {}\n\n{}", x.0, x.1))).collect::<Vec<_>>(),
                16,
                &Opts { max_tokens: 130, schema: Some(schema), ..Default::default() },
            ))?;
            let all = chunks(&docs, 220);
            #[derive(Deserialize)]
            struct G {
                question: String,
                key: String,
            }
            let mut k: Vec<(Q, String)> = vec![];
            for (x, g) in c.iter().zip(g) {
                if let Ok(g) = serde_json::from_str::<G>(&g.text) {
                    let w = g.key.split_whitespace().count();
                    if (1..=5).contains(&w)
                        && g.key.len() >= 2
                        && pass(&x.1, &g.key)
                        && !pass(&g.question, &g.key)
                        && all.iter().filter(|y| pass(&y.1, &g.key)).count() <= 25
                    {
                        k.push((Q { question: g.question, key: g.key, file: x.0.clone() }, x.1.clone()));
                    }
                }
            }
            let made = k.len();
            let s = Config::default().prompt;
            let o = Opts { max_tokens: 60, ..Default::default() };
            let open = rt.block_on(llm.many(
                &k.iter().map(|x| (s.clone(), format!("{}\n\nQuestion: {}", x.1, x.0.question))).collect::<Vec<_>>(),
                16,
                &o,
            ))?;
            let closed = rt.block_on(
                llm.many(
                    &k.iter()
                        .map(|x| {
                            (
                                "Answer in one short sentence with the exact name, flag or value.".into(),
                                x.0.question.clone(),
                            )
                        })
                        .collect::<Vec<_>>(),
                    16,
                    &o,
                ),
            )?;
            let mut n = [0; 2];
            let good: Vec<Q> = k
                .into_iter()
                .zip(open.iter().zip(&closed))
                .filter(|(x, (o, c))| {
                    let (a, b) = (pass(&o.text, &x.0.key), pass(&c.text, &x.0.key));
                    n[0] += !a as usize;
                    n[1] += (a && b) as usize;
                    a && !b
                })
                .map(|x| x.0 .0)
                .take(100)
                .collect();
            println!("{made} well-formed; dropped {} the model fails even with the source, {} it knows without the docs; kept {}", n[0], n[1], good.len());
            for q in good.iter().take(8) {
                println!("  {}  =>  {}", q.question, q.key);
            }
            save("questions.json", &good)?;
        }
        C::Pool { samples, temperature, out: file } => {
            let llm = llm.with_cache(Path::new("data/cache/p5.jsonl"))?;
            let qs: Vec<Q> = read(format!("{R}/questions.json"))?;
            let e = enc()?;
            let t: Vec<String> = qs.iter().map(|q| q.question.clone()).collect();
            let mut out = vec![];
            let main = [
                "baseline",
                "same version again",
                "keyword search removed",
                "10% of docs missing",
                "25% of docs missing",
                "top 4 to top 2",
                "top 4 to top 8",
            ];
            for (i, mut c) in versions().into_iter().enumerate() {
                if let Some(t) = temperature {
                    if !main.contains(&c.name.as_str()) {
                        continue;
                    }
                    c.temperature = t;
                }
                let b = Bot::build(&c, &docs, &e)?;
                // vLLM numbers the samples of one request seed, seed + 1, ..., so every request gets its own block of seeds
                let r = rt.block_on(llm.many_n(
                    &b.prompts(&t)?,
                    8,
                    samples,
                    60,
                    c.temperature,
                    1_000_000 * (i as u64 + 1),
                ))?;
                let p: Vec<Vec<bool>> =
                    r.iter().zip(&qs).map(|(x, q)| x.iter().map(|y| pass(y, &q.key)).collect()).collect();
                let rate: Vec<f64> =
                    p.iter().map(|x| x.iter().filter(|y| **y).count() as f64 / x.len() as f64).collect();
                println!(
                    "{:26} {:5} chunks  pass rate {:.1}%  questions that flip between runs {}",
                    c.name,
                    b.len(),
                    100.0 * mean(&rate),
                    rate.iter().filter(|r| **r > 0.0 && **r < 1.0).count()
                );
                out.push(serde_json::json!({"config":c,"pass_rate":mean(&rate),"pass":p}));
                save(&file, &out)?;
            }
        }
        C::Simulate { reps, pool, out: file } => {
            #[derive(Deserialize)]
            struct P {
                config: Config,
                pass: Vec<Vec<bool>>,
            }
            let pool: Vec<P> = read(format!("{R}/{pool}"))?;
            let rate = |p: &[Vec<bool>], q: usize| p[q].iter().filter(|x| **x).count() as f64 / p[q].len() as f64;
            let n = pool[0].pass.len();
            let base: Vec<f64> = (0..n).map(|q| rate(&pool[0].pass, q)).collect();
            let mut rows = vec![];
            println!("{:26} {:>6} | block rate %: any drop, drop>2, drop>5, paired test, five passes, betting, passes with early stop | mean calls: betting, passes", "update", "drop");
            let first = base;
            let all = |v: &P| (0..n).map(|q| rate(&v.pass, q)).collect::<Vec<f64>>();
            // last row: the version whose answers vary most, compared with itself
            let loose =
                (0..pool.len()).max_by_key(|i| all(&pool[*i]).iter().filter(|x| **x > 0.0 && **x < 1.0).count());
            let cases = pool.iter().enumerate().skip(1).map(|(i, v)| (i, v, v.config.name.clone()));
            let loose = loose.map(|i| (pool.len(), &pool[i], format!("{}, same version again", pool[i].config.name)));
            for (i, v, name) in cases.chain(loose) {
                // the same-version rows reuse identical rates, so their true drop is exactly zero
                let base = if i == pool.len() { all(v) } else { first.clone() };
                let cand: Vec<f64> = if i == 1 { base.clone() } else { all(v) };
                let drop = 100.0 * (mean(&base) - mean(&cand));
                let res: Vec<([bool; 7], usize, usize)> = (0..reps)
                    .into_par_iter()
                    .map(|s| {
                        let mut r = ChaCha8Rng::seed_from_u64(s as u64 * 31 + i as u64);
                        let d = |p: f64, r: &mut ChaCha8Rng| r.random::<f64>() < p;
                        let (mut b, mut c) = (0, 0);
                        for q in 0..n {
                            let (x, y) = (d(base[q], &mut r), d(cand[q], &mut r));
                            b += (x && !y) as u64;
                            c += (y && !x) as u64;
                        }
                        let net = b as i64 - c as i64;
                        let mut k = vec![(0u32, 0u32); n];
                        let (mut early, mut passes) = (false, 5);
                        for m in 1..=PASSES {
                            for q in 0..n {
                                k[q].0 += d(base[q], &mut r) as u32;
                                k[q].1 += d(cand[q], &mut r) as u32;
                            }
                            if !early && p_shuffle(&k, m) < 0.05 / PASSES as f64 {
                                (early, passes) = (true, m as usize);
                            }
                        }
                        let mut w = Betting::default();
                        let mut hit = false;
                        for _ in 0..500 {
                            let q = r.random_range(0..n);
                            if w.push(d(base[q], &mut r), d(cand[q], &mut r)) >= 20.0 {
                                hit = true;
                                break;
                            }
                        }
                        (
                            [net > 0, net > 2, net > 5, p_worse(b, c) < 0.05, p_shuffle(&k, PASSES) < 0.05, hit, early],
                            w.steps,
                            passes,
                        )
                    })
                    .collect();
                let f = |k: usize| 100.0 * res.iter().filter(|x| x.0[k]).count() as f64 / reps as f64;
                let st = percentile(&res.iter().map(|x| x.1 as f64).collect::<Vec<_>>(), 50.0);
                let calls = |f: &dyn Fn(&([bool; 7], usize, usize)) -> usize| {
                    res.iter().map(f).sum::<usize>() as f64 / reps as f64
                };
                let (cb, cp) = (calls(&|x| 2 * x.1), calls(&|x| 2 * n * x.2));
                println!(
                    "{:26} {drop:+6.1} | {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} {:6.1} | {cb:.0} {cp:.0}",
                    name,
                    f(0),
                    f(1),
                    f(2),
                    f(3),
                    f(4),
                    f(5),
                    f(6)
                );
                rows.push(serde_json::json!({"update":name,"drop":drop,"any":f(0),"drop2":f(1),"drop5":f(2),"paired":f(3),"repeat5":f(4),"betting":f(5),"early":f(6),"betting_steps":st,"betting_calls":cb,"early_calls":cp}));
            }
            save(&file, &rows)?;
        }
        C::Gate { candidate, baseline, rule, max_steps, conc, seed } => {
            let qs: Vec<Q> = read(format!("{R}/questions.json"))?;
            let e = enc()?;
            let old: Config = baseline.map(read).transpose()?.unwrap_or_default();
            let new: Config = read(&candidate)?;
            let t: Vec<String> = qs.iter().map(|q| q.question.clone()).collect();
            let (po, pn) = (Bot::build(&old, &docs, &e)?.prompts(&t)?, Bot::build(&new, &docs, &e)?.prompts(&t)?);
            let mut r = ChaCha8Rng::seed_from_u64(seed);
            let mut w = Betting::default();
            let (mut lost, mut won) = (vec![], 0);
            let start = Instant::now();
            let mut blocked = false;
            let mut calls = 0;
            let (mut k, mut passes) = (vec![(0u32, 0u32); qs.len()], 0u32);
            let by_pass = rule == "passes";
            anyhow::ensure!(by_pass || rule == "betting", "unknown rule {rule}");
            'run: while if by_pass { passes < PASSES } else { w.steps < max_steps } {
                let ix: Vec<usize> = if by_pass {
                    (0..qs.len()).collect()
                } else {
                    (0..conc).map(|_| r.random_range(0..qs.len())).collect()
                };
                let o = Opts { max_tokens: 60, temperature: old.temperature, seed: None, ..Default::default() };
                let on = Opts { temperature: new.temperature, ..o.clone() }; // no seed: every draw must be fresh
                let (qo, qn): (Vec<_>, Vec<_>) = ix.iter().map(|i| (po[*i].clone(), pn[*i].clone())).unzip();
                let (x, y) = rt.block_on(async { tokio::join!(llm.many(&qo, conc, &o), llm.many(&qn, conc, &on)) });
                let (x, y) = (x?, y?);
                calls += 2 * ix.len();
                for ((i, a), b) in ix.iter().zip(&x).zip(&y) {
                    let (a, b) = (pass(&a.text, &qs[*i].key), pass(&b.text, &qs[*i].key));
                    if a && !b {
                        lost.push(qs[*i].question.clone());
                    }
                    won += (b && !a) as usize;
                    k[*i].0 += a as u32;
                    k[*i].1 += b as u32;
                    if w.push(a, b) >= 20.0 && !by_pass {
                        blocked = true;
                        break 'run;
                    }
                }
                if by_pass {
                    passes += 1;
                    if p_shuffle(&k, passes) < 0.05 / PASSES as f64 {
                        blocked = true;
                        break;
                    }
                }
            }
            if by_pass {
                // with repeats we can tell a broken question from one that flips: list those that lost most passes
                let mut ix: Vec<usize> =
                    (0..qs.len()).filter(|i| 2 * (k[*i].0 - k[*i].1.min(k[*i].0)) > passes).collect();
                ix.sort_by_key(|i| k[*i].1 as i64 - k[*i].0 as i64);
                lost = ix.iter().map(|i| qs[*i].question.clone()).collect();
            } else {
                lost.sort();
                lost.dedup();
            }
            let evidence = if by_pass { p_shuffle(&k, passes) } else { w.wealth() };
            let needed = if by_pass { 0.05 / PASSES as f64 } else { 20.0 };
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &serde_json::json!({"update":new.name,"decision":if blocked {"BLOCK"} else {"SHIP"},"rule":rule,"passes":passes,"evidence":evidence,"needed":needed,"comparisons":w.steps,"model_calls":calls,"seconds":start.elapsed().as_secs_f64(),"newly_wrong_questions":lost.len(),"newly_right_answers":won,"examples":lost.iter().take(5).collect::<Vec<_>>()})
                )?
            );
            if blocked {
                std::process::exit(1);
            }
        }
    }
    Ok(())
}
