//! One question through the whole docs bot, with the time and size of every step. Args: question index (default 58, or "prompts" to print all 100 prompts).
#[path = "../src/bot.rs"]
#[allow(dead_code)]
mod bot;
use bot::*;
use ragcore::{bm25::*, simd::dot_f32};
use serde_json::{json, Value};
use std::{path::Path, time::Instant};
fn ms(t: Instant) -> f64 { t.elapsed().as_secs_f64() * 1e3 }
fn main() -> anyhow::Result<()> {
    if std::env::args().nth(1).as_deref() == Some("prompts") {
        let qs: Vec<Value> = serde_json::from_str(&std::fs::read_to_string("results/questions.json")?)?;
        let q: Vec<String> = qs.iter().map(|x| x["question"].as_str().unwrap().into()).collect();
        let enc = embed::Encoder::load(Path::new("models/bge-small-en-v1.5"), embed::device(false)?, 512, true)?;
        println!("{}", json!(Bot::build(&Config::default(), &files(Path::new("data/docs/vllm"))?, &enc)?.prompts(&q)?));
        return Ok(());
    }
    let i: usize = std::env::args().nth(1).and_then(|x| x.parse().ok()).unwrap_or(58);
    let qs: Vec<Value> = serde_json::from_str(&std::fs::read_to_string("results/questions.json")?)?;
    let (q, key) = (qs[i]["question"].as_str().unwrap(), qs[i]["key"].as_str().unwrap());
    let t = Instant::now();
    let f = files(Path::new("data/docs/vllm"))?;
    let read = ms(t);
    let bytes: usize = f.iter().map(|x| x.1.len()).sum();
    let t = Instant::now();
    let c = chunks(&f, 220);
    let cut = ms(t);
    let tx: Vec<&str> = c.iter().map(|x| x.1.as_str()).collect();
    let t = Instant::now();
    let enc = embed::Encoder::load(Path::new("models/bge-small-en-v1.5"), embed::device(false)?, 512, true)?;
    let load = ms(t);
    let t = Instant::now();
    let v = enc.embed(&tx, 8192)?;
    let emb = ms(t);
    let t = Instant::now();
    let bm = Bm25::build(&tx);
    let build = ms(t);
    let full = format!("Represent this sentence for searching relevant passages: {q}");
    let med = |f: &mut dyn FnMut()| { let mut a: Vec<f64> = (0..21).map(|_| { let t = Instant::now(); f(); ms(t) }).collect(); a.sort_by(f64::total_cmp); a[10] };
    let x = enc.embed(&[&full], 8192)?;
    let embq = med(&mut || { std::hint::black_box(enc.embed(&[&full], 8192).unwrap()); });
    let d = enc.dim;
    let dense: Vec<f32> = v.chunks(d).map(|y| dot_f32(&x, y)).collect();
    let scan = med(&mut || { std::hint::black_box(rank(&v.chunks(d).map(|y| dot_f32(&x, y)).collect::<Vec<f32>>())); });
    let kw = bm.scores(q);
    let kwt = med(&mut || { std::hint::black_box(rank(&bm.scores(q))); });
    let (a, b) = (rank(&dense), rank(&kw));
    let fuse = med(&mut || { std::hint::black_box(rrf(&[a.clone(), b.clone()], tx.len())); });
    let o = rrf(&[a.clone(), b.clone()], tx.len());
    let pos = |r: &[usize], j: usize| r.iter().position(|z| *z == j).unwrap() + 1;
    let top: Vec<Value> = o[..8].iter().map(|&j| { let (p, k) = (pos(&a, j), pos(&b, j)); json!({"id":j,"file":c[j].0,"head":c[j].1.lines().next(),"dense":dense[j],"bm25":kw[j],"rank_dense":p,"rank_bm25":k,"rrf":1.0/(60+p) as f64+1.0/(60+k) as f64,"has_key":pass(&c[j].1, key),"words":c[j].1.split_whitespace().count()}) }).collect();
    let ctx = o[..4].iter().enumerate().map(|(k, j)| format!("[{}]\n{}", k + 1, c[*j].1)).collect::<Vec<_>>().join("\n\n");
    println!("{}", json!({"i":i,"question":q,"key":key,"system":Config::default().prompt,"user":format!("{ctx}\n\nQuestion: {q}"),"files":f.len(),"bytes":bytes,"chunks":tx.len(),
        "ms":{"read":read,"cut":cut,"load_encoder":load,"embed_all":emb,"build_bm25":build,"embed_question":embq,"dense":scan,"bm25":kwt,"fuse":fuse},
        "vector":&x[..8],"vector_bytes":v.len()*4,"top":top,"first_dense":a[..3].to_vec(),"first_bm25":b[..3].to_vec(),"terms":terms(q).collect::<Vec<_>>()}));
    Ok(())
}
