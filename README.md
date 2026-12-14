# RAG release gate

**One command that blocks a chatbot update if it makes answers worse.** It asks 100 test questions, and it knows the difference between bad luck and a real drop.

[![Block on any drop: 36% of identical versions are blocked by chance](films/poster.jpg)](films/5a-test-the-bot-before-release.mp4)

A chatbot does not answer the same way every time. If you block every release whose score drops, you block more than a third of the releases in which *nothing changed*.

## Results

4,000 simulated releases per case, based on measured answers of a real documentation bot:

| Rule | Nothing changed: blocked by mistake | 10% of the documents missing: caught |
|---|---|---|
| Block on any drop | 36% | 99% |
| Allow a drop of two | 2% (18% for a less steady bot) | 72% |
| One careful pass | 0% | 2% |
| **This gate: up to five passes** | **0.8%** (1.6%) | **95%** |

Large failures are stopped after the first pass, which is 200 model calls. A good release costs 1,000.

![False alarms on the left, worse versions caught on the right](paper/figs/rules.png)

## How it works

```mermaid
flowchart LR
  N[New version] --> A[Ask 100 questions to both versions]
  O[Old version] --> A
  A --> T{Exact shuffle test: clearly worse?}
  T -- yes --> B[Block: exit code 1, list of broken questions]
  T -- "no, fewer than 5 passes" --> A
  T -- "no, after 5 passes" --> S[Ship]
```

| File | Contents |
|---|---|
| [`gate.rs`](crates/evalgate/src/gate.rs) | The statistics: exact shuffle test, early stopping, betting |
| [`main.rs`](crates/evalgate/src/main.rs) | The bot, the simulation and the gate |
| [`configs/`](configs) | Five example updates, from harmless to broken |
| [`ci-example.yml`](ci-example.yml) | A GitHub Actions job to copy |

## Quick start

You need an Apple Silicon Mac and [Rust](https://rustup.rs) 1.88 or newer. The simulation needs no model and no download:

```bash
cargo build --release
```
```bash
target/release/evalgate simulate
```

To run the real gate, download the embedding model (130 MB) and start a language model:

```bash
./setup.sh
```

```bash
./serve.sh
```
This starts the language model with [vLLM](https://github.com/vllm-project/vllm) on port 8100. On a Mac it needs the [vllm-metal](https://github.com/vllm-project/vllm-metal) plugin. Keep it running and use a second terminal.

```bash
target/release/evalgate gate --candidate configs/missing-10.json
```

This compares a version that lost 10% of its documents with the current one. Exit code 1 means "do not release". For a quick test use `configs/missing-25.json`, which is normally blocked after the first 200 calls.

## Use it for your own bot

The bot in this repository answers questions about the vLLM documentation. For your own, replace the documents in `data/docs`, rebuild the questions with `evalgate make`, and describe your versions in JSON files like those in `configs/`.

## Good to know

- "Ship" means that no decline was found. The gate knows only about the questions in the set.
- The questions were written by a language model and checked by the program, not by a person.

## Learn more

- **Paper:** [paper/paper.pdf](paper/paper.pdf)
- **Short films** (2 to 3 minutes): [the idea](films/5a-test-the-bot-before-release.mp4), [choosing a release rule](films/5b-choosing-a-release-rule.mp4)
- **Lessons:** [5. Is the difference real?](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/05-is-the-difference-real.mp4) · [13. A release gate for a chatbot](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/13-a-release-gate.mp4) · [26. The shuffle test, by hand](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/26-the-shuffle-test-by-hand.mp4) · [27. Asking a model 16,000 times](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/27-asking-a-model-sixteen-thousand-times.mp4)

## The whole series

| Repository | What it is |
|---|---|
| [table-aware-chunker](https://github.com/AbhimanyuBhagwati/table-aware-chunker) | Cut documents without separating a number from its meaning |
| [insurance-clause-search](https://github.com/AbhimanyuBhagwati/insurance-clause-search) | Find the right clause from everyday words |
| [permission-aware-vector-search](https://github.com/AbhimanyuBhagwati/permission-aware-vector-search) | Search a million documents, return only what the user may read |
| [resume-ranker-audit](https://github.com/AbhimanyuBhagwati/resume-ranker-audit) | Does a ranker judge fit, or only recognize resumes? |
| [rag-release-gate](https://github.com/AbhimanyuBhagwati/rag-release-gate) | Stop chatbot updates that make answers worse |
| [rust-next-to-python](https://github.com/AbhimanyuBhagwati/rust-next-to-python) | The same programs in both languages, measured |
| [rag-in-rust-course](https://github.com/AbhimanyuBhagwati/rag-in-rust-course) | 46 videos and a handbook that explain all of it |

## About this project

Built by Abhimanyu Bhagwati with an AI coding agent (Claude Code). The paper is not peer reviewed. All timings are from one laptop, an Apple M3 Max with 36 GB; yours will differ.

Code: [MIT](LICENSE). The pages in `data/docs/vllm` are from the [vLLM](https://github.com/vllm-project/vllm) project and keep their [Apache 2.0 licence](data/docs/LICENSE).
