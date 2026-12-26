mod buf;
mod cache;
mod engine;
mod gguf;
mod mem;
mod model;
mod pool;
mod quant;
mod server;
mod tokenizer;
mod tools;

use anyhow::{ensure, Result};
use clap::{Args, Parser, Subcommand};
use engine::{Engine, Job, Params, Update};
use model::{Model, Options};
use std::io::{IsTerminal, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tokenizer::{Format, Tokenizer};
use tools::Piece;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args)]
struct ModelArgs {
    /// Path to a Qwen3 or Qwen3-MoE GGUF file
    #[arg(short, long, env = "LLMFI_MODEL")]
    model: PathBuf,
    /// Hard limit for the whole process, in GB (10^9 bytes)
    #[arg(long, default_value_t = 5.0)]
    ram_gb: f64,
    /// Context length in tokens; the KV cache for it comes out of the RAM limit
    #[arg(long, default_value_t = 4096)]
    ctx: usize,
    /// Compute threads [default: all cores]
    #[arg(long)]
    threads: Option<usize>,
    /// Parallel SSD reads
    #[arg(long, default_value_t = 8)]
    io_threads: usize,
    /// Tokens after which a past use of an expert counts half
    #[arg(long, default_value_t = 8.0)]
    half_life: f32,
    /// Write faster but less exactly: skip experts that are not in RAM and that the router gives
    /// less than WEIGHT (0.1 if left out). Use = to set it, as in --fast=0.05
    #[arg(long, value_name = "WEIGHT", num_args = 0..=1, require_equals = true, default_missing_value = "0.1", default_value = "0", hide_default_value = true)]
    fast: f32,
    /// Process prompts on the CPU too
    #[arg(long)]
    no_gpu: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the OpenAI-compatible HTTP server
    Serve {
        #[command(flatten)]
        m: ModelArgs,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: SocketAddr,
        /// Require this bearer token
        #[arg(long, env = "LLMFI_API_KEY", hide_env_values = true)]
        api_key: Option<String>,
        /// Conversations kept in RAM and requests answered at the same time. RAM may allow fewer
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(1..=16))]
        sessions: u8,
    },
    /// Answer one prompt in the terminal
    Run {
        #[command(flatten)]
        m: ModelArgs,
        prompt: String,
        #[arg(short, long, default_value_t = 512)]
        n: usize,
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Continue the text as is, without the chat template
        #[arg(long)]
        raw: bool,
    },
    /// Print token ids and the ten most likely next tokens as JSON (for checking against other engines)
    Inspect {
        #[command(flatten)]
        m: ModelArgs,
        /// Raw prompts, processed one after another
        prompts: Vec<String>,
        /// The prompts are chat requests in JSON
        #[arg(long)]
        chat: bool,
    },
    /// Read a text token by token and print, for each, how unexpected it was (negative log-probability)
    /// and which token was expected most (used by scripts/quality.py)
    Score {
        #[command(flatten)]
        m: ModelArgs,
        file: PathBuf,
    },
}

fn load(a: &ModelArgs, sessions: usize) -> Result<Engine> {
    ensure!(a.ram_gb.is_finite() && a.ram_gb > 0.0, "--ram-gb must be positive");
    ensure!(a.half_life > 0.0, "--half-life must be positive");
    ensure!((0.0..=1.0).contains(&a.fast), "--fast takes a weight between 0 and 1");
    let mut g = gguf::Gguf::open(&a.model)?;
    model::check(&g)?;
    let tok = Arc::new(Tokenizer::from_gguf(&g)?);
    g.meta.retain(|k, _| !k.starts_with("tokenizer."));
    let opt = Options {
        ram_bytes: (a.ram_gb * 1e9) as usize,
        ctx: a.ctx,
        sessions,
        threads: a.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get())),
        io_threads: a.io_threads,
        half_life: a.half_life,
        skip_below: a.fast,
        gpu: !a.no_gpu && !cfg!(feature = "exact"),
    };
    let model = Model::load(g, &opt)?;
    ensure!(tok.vocab() <= model.vocab, "tokenizer is larger than the embedding table");
    let gb = |b: usize| b as f64 / 1e9;
    let p = model.plan;
    eprintln!(
        "{:.1}B parameters, limit {:.2} GB = weights {:.2} + working {:.2} + experts and KV cache {:.2} ({:.2} GB of experts on SSD, KV cache up to {:.2})",
        model.parameters as f64 / 1e9,
        gb(p.limit), gb(p.weights), gb(p.scratch + p.reserve), gb(p.limit - p.weights - p.scratch - p.reserve), gb(p.experts_on_disk), gb(p.kv_cache)
    );
    eprintln!("prompts run on the {}", if model.uses_gpu() { "GPU" } else { "CPU" });
    Ok(Engine::new(model, tok))
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Serve { m, addr, api_key, sessions } => {
            ensure!(api_key.as_deref() != Some(""), "the API key must not be empty");
            if !addr.ip().is_loopback() && api_key.is_none() {
                eprintln!("warning: listening on {addr} without --api-key; anyone on the network can use it");
            }
            let engine = load(&m, sessions as usize)?;
            let model_id = m.model.file_stem().map_or("model".into(), |s| s.to_string_lossy().into_owned());
            server::serve(engine, server::Config { addr, model_id, api_key })
        }
        Cmd::Run { m, prompt, n, temperature, seed, raw } => {
            let mut e = load(&m, 1)?;
            let ids = if raw {
                e.tok.prompt(&prompt)
            } else {
                e.tok.chat(&[serde_json::json!({"role": "user", "content": prompt})], &[], Default::default())?
            };
            let mut parser = (!raw && e.tok.format == Format::Harmony).then(|| tools::Parser::new(Format::Harmony, ""));
            // Thoughts go to stderr, apart from the answer, and dimmed if someone is watching.
            let (dim, normal) = if std::io::stderr().is_terminal() { ("\x1b[2m", "\x1b[0m") } else { ("", "") };
            let mut thinking = false;
            let mut show = |p: Vec<Piece>| {
                for p in p {
                    if thinking && !matches!(p, Piece::Thought(_)) {
                        eprint!("\n\n");
                        thinking = false;
                    }
                    match p {
                        Piece::Text(s) => print!("{s}"),
                        Piece::Thought(s) => {
                            eprint!("{dim}{s}{normal}");
                            thinking = true;
                        }
                        Piece::Call { name, arguments } => print!("{name}({arguments})"),
                    }
                }
                std::io::stdout().flush()
            };
            let p = Params {
                max_tokens: n, temperature, top_p: 0.8, top_k: 20,
                presence_penalty: 0.0, frequency_penalty: 0.0, seed, stop: vec![],
            };
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            e.submit(Job { prompt: ids, params: p, tx });
            let t = 'done: loop {
                e.step();
                while let Ok(u) = rx.try_recv() {
                    match u {
                        Update::Text(s) => show(match &mut parser {
                            Some(p) => p.push(&s),
                            None => vec![Piece::Text(s)],
                        })?,
                        Update::Done(_, t) => {
                            show(parser.as_mut().map(|p| p.finish()).unwrap_or_default())?;
                            break 'done t;
                        }
                        Update::Failed(m) => anyhow::bail!(m),
                    }
                }
            };
            println!();
            let (now, peak) = mem::usage();
            eprintln!(
                "prompt {} tokens in {:.2}s | {} tokens at {:.1} tok/s | expert hits {:.0}%, skipped {:.0}% | read {:.1} GB | memory {:.2} GB, peak {:.2} GB",
                t.prompt_tokens, t.prompt_seconds, t.completion_tokens, t.tokens_per_second,
                t.expert_hit_rate * 100.0, t.experts_skipped * 100.0, t.gb_read, now as f64 / 1e9, peak as f64 / 1e9
            );
            Ok(())
        }
        Cmd::Inspect { m, prompts, chat } => {
            let mut e = load(&m, 1)?;
            for p in prompts {
                let ids = match server::inspect_chat(&e.tok, &p) {
                    _ if !chat => e.tok.prompt(&p),
                    Ok(ids) => ids,
                    Err(e) => {
                        println!("{}", serde_json::json!({"error": e.to_string()}));
                        continue;
                    }
                };
                let l = e.logits(&ids)?;
                let max = l.iter().copied().fold(f32::MIN, f32::max);
                let norm = max + l.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
                let mut top: Vec<usize> = (0..l.len()).collect();
                top.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
                let top: Vec<_> = top[..10].iter().map(|&i| (i, l[i] - norm)).collect();
                println!("{}", serde_json::json!({"tokens": ids, "top": top}));
            }
            Ok(())
        }
        Cmd::Score { m, file } => {
            let mut e = load(&m, 1)?;
            let mut ids = e.tok.prompt(&std::fs::read_to_string(file)?);
            ids.truncate(e.model.ctx());
            const START: usize = 32;
            ensure!(ids.len() > START, "the text is too short");
            let mut l = e.logits(&ids[..START])?;
            for n in START..ids.len() {
                if n > START {
                    l = e.model.forward_each(&[(0, ids[n - 1], n - 1)])?;
                }
                let max = l.iter().copied().fold(f32::MIN, f32::max);
                let norm = max + l.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
                println!("{} {}", norm - l[ids[n] as usize], l.iter().position(|v| *v == max).unwrap_or(0));
            }
            let s = e.model.cache.stats;
            eprintln!("skipped {} of {} experts", e.model.skipped, e.model.skipped + s.hits + s.misses);
            Ok(())
        }
    }
}
