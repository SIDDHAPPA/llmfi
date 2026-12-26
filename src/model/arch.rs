//! What distinguishes the supported model families, read from the GGUF metadata.

use crate::gguf::Gguf;
use anyhow::{bail, ensure, Result};

/// `llama` includes Mistral and Mixtral.
pub const FAMILIES: [&str; 9] =
    ["qwen3moe", "qwen3", "qwen2", "gpt-oss", "granitemoe", "granite", "llama", "gemma3", "olmoe"];

/// How gated layers combine their two inputs `a` and `b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gate {
    /// silu(a) * b
    Silu,
    /// gelu(a) * b
    Gelu,
    /// The clipped variant of gpt-oss.
    OpenAi,
}

#[derive(Clone, Copy, Debug)]
pub struct Arch {
    /// Rotary embeddings turn neighbouring values instead of the two halves.
    pub pairs: bool,
    pub gate: Gate,
    /// Expert weights sum to one over the chosen experts, not over all of them.
    pub renormalize: bool,
    /// Tokens that sliding-window layers look back on, themselves included. Zero: no such layers.
    window: usize,
    /// Every `pattern`-th layer sees everything.
    pattern: usize,
    pub embed_scale: f32,
    pub residual_scale: f32,
    pub logit_scale: f32,
    /// Factor on queries, for families that do not scale attention scores by 1/sqrt(head size).
    pub query_scale: f32,
    /// The norm before the feed-forward part carries the name of a norm after attention.
    pub ffn_norm: &'static str,
}

impl Arch {
    pub fn read(g: &Gguf, name: &str, dim: usize, head_dim: usize) -> Result<Self> {
        let float = |k: &str, or: f32| g.float(&format!("{name}.{k}")).unwrap_or(or);
        let int = |k: &str, or: usize| g.int(&format!("{name}.{k}")).unwrap_or(or);
        let mut a = Self {
            pairs: false,
            gate: Gate::Silu,
            renormalize: true,
            window: 0,
            pattern: 1,
            embed_scale: 1.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            query_scale: 1.0,
            ffn_norm: "ffn_norm",
        };
        match name {
            "qwen2" | "qwen3" | "qwen3moe" => {}
            "llama" => a.pairs = true,
            "olmoe" => a.renormalize = false,
            "granite" | "granitemoe" => {
                a.pairs = true;
                a.embed_scale = float("embedding_scale", 1.0);
                a.residual_scale = float("residual_scale", 1.0);
                a.logit_scale = 1.0 / float("logit_scale", 1.0);
                a.query_scale = float("attention.scale", 1.0 / (head_dim as f32).sqrt()) * (head_dim as f32).sqrt();
            }
            "gemma3" => {
                a.gate = Gate::Gelu;
                a.window = int("attention.sliding_window", 0);
                a.pattern = 6;
                a.embed_scale = (dim as f32).sqrt();
                // The 27B model scales by its width per head instead of the head size.
                if int("block_count", 0) == 62 {
                    let heads = int("attention.head_count", 1);
                    a.query_scale = (head_dim as f32 / (dim / heads) as f32).sqrt();
                }
            }
            "gpt-oss" => {
                a.gate = Gate::OpenAi;
                a.window = int("attention.sliding_window", 0);
                a.pattern = 2;
                a.ffn_norm = "post_attention_norm";
            }
            _ => bail!("unsupported architecture {name}"),
        }
        Ok(a)
    }

    /// How far back layer `l` looks.
    pub fn window(&self, l: usize) -> usize {
        if self.window == 0 || l % self.pattern == self.pattern - 1 { usize::MAX } else { self.window }
    }
}

/// Rotary embedding of one kind of layer.
pub struct Rope {
    /// Angle per position of each rotated pair.
    pub freq: Vec<f32>,
    /// Factor on the rotated values.
    pub scale: f32,
}

impl Rope {
    /// For layers that see everything, and for sliding-window layers.
    pub fn read(g: &Gguf, name: &str, head_dim: usize, factors: Option<Vec<f32>>) -> Result<[Self; 2]> {
        let key = |k: &str| format!("{name}.rope.{k}");
        let base = g.float(&key("freq_base")).unwrap_or(10000.0);
        let turned = g.int(&key("dimension_count")).unwrap_or(head_dim);
        ensure!(turned == head_dim, "rotary embeddings of only a part of each head are not supported");
        let plain = |base: f32| Self {
            freq: (0..head_dim / 2).map(|i| base.powf(-2.0 * i as f32 / head_dim as f32)).collect(),
            scale: 1.0,
        };
        let mut all = plain(base);
        if let Some(f) = factors {
            all.freq.iter_mut().zip(f).for_each(|(a, f)| *a /= f);
        }
        let factor = g.float(&key("scaling.factor")).unwrap_or(1.0);
        match g.str(&key("scaling.type")).as_deref() {
            Err(_) | Ok("none") => {}
            Ok("linear") => all.freq.iter_mut().for_each(|f| *f /= factor),
            Ok("yarn") => {
                let original = g.int(&key("scaling.original_context_length"))? as f32;
                let d = head_dim as f32;
                let at = |beta: f32| d * (original / (beta * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln());
                let float = |k: &str, or: f32| g.float(&key(k)).unwrap_or(or);
                let low = at(float("scaling.yarn_beta_fast", 32.0)).floor().max(0.0);
                let high = at(float("scaling.yarn_beta_slow", 1.0)).ceil().min(d - 1.0);
                for (i, f) in all.freq.iter_mut().enumerate() {
                    // Fast turning pairs stay as they are, slow ones are stretched.
                    let keep = 1.0 - ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
                    *f = *f / factor * (1.0 - keep) + *f * keep;
                }
                all.scale = float("scaling.attn_factor", 1.0) * (1.0 + 0.1 * factor.ln());
            }
            Ok(t) => bail!("rope scaling {t} is not supported"),
        }
        let near = if name == "gemma3" {
            plain(g.float(&key("freq_base_swa")).unwrap_or(10000.0))
        } else {
            Self { freq: all.freq.clone(), scale: all.scale }
        };
        Ok([all, near])
    }
}
