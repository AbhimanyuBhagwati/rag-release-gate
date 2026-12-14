//! One simulated release decision, pass by pass and bet by bet, from the measured pass rates.
#[path = "../src/gate.rs"]
#[allow(dead_code)]
mod gate;
use gate::*;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};
fn main() -> anyhow::Result<()> {
    let pool: Vec<Value> = serde_json::from_str(&std::fs::read_to_string("results/pool.json")?)?;
    let rate = |v: &Value| -> Vec<f64> { v["pass"].as_array().unwrap().iter().map(|q| { let a = q.as_array().unwrap(); a.iter().filter(|x| x.as_bool().unwrap()).count() as f64 / a.len() as f64 }).collect() };
    let old = rate(&pool[0]);
    let mut out = vec![];
    for (name, i) in [("same", 0usize), ("missing", pool.iter().position(|v| v["config"]["name"].as_str().unwrap().contains("10%")).unwrap_or(5))] {
        let new = rate(&pool[i]);
        let n = old.len();
        let mut runs = vec![];
        for seed in 0..6u64 {
            let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let mut k = vec![(0u32, 0u32); n];
            let mut ps = vec![];
            for m in 1..=5 {
                for q in 0..n { k[q].0 += (r.random::<f64>() < old[q]) as u32; k[q].1 += (r.random::<f64>() < new[q]) as u32; }
                let info = k.iter().filter(|x| x.0 + x.1 > 0 && x.0 + x.1 < 2 * m).count();
                ps.push(json!({"m":m,"old":k.iter().map(|x| x.0).sum::<u32>(),"new":k.iter().map(|x| x.1).sum::<u32>(),"informative":info,"p":p_shuffle(&k, m)}));
            }
            let mut w = Betting::default();
            let mut path = vec![1.0];
            for _ in 0..500 { let q = r.random_range(0..n); path.push(w.push(r.random::<f64>() < old[q], r.random::<f64>() < new[q])); }
            runs.push(json!({"passes":ps,"wealth":path,"k":k}));
        }
        out.push(json!({"name":name,"config":pool[i]["config"]["name"],"old":old.iter().sum::<f64>()/n as f64,"new":new.iter().sum::<f64>()/n as f64,"changed":(0..n).filter(|q| (old[*q]-new[*q]).abs()>0.3).count(),"runs":runs}));
    }
    // the exact distribution for three questions, five passes: (5,3) (4,1) (2,2)
    let small = [(5u32, 3u32), (4, 1), (2, 2)];
    println!("{}", json!({"versions":out,"small_p":p_shuffle(&small, 5),"small":small}));
    Ok(())
}
