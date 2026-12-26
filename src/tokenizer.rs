//! Tokenizers stored in GGUF files: byte-level BPE (`gpt2`) with the splitting rules of several
//! families, and SentencePiece (`llama`). Chats are laid out by the template in the file.

use crate::gguf::{Gguf, Value};
use crate::tools::to_json;
use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{anyhow, bail, ensure, Context, Result};
use fancy_regex::Regex;
use minijinja::value::{Kwargs, Value as Jinja};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::{json, Map, Value as Json};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// Not a token.
const DEAD: u32 = u32::MAX;

/// (left, right) -> (priority, merged id)
type Merges = HashMap<(u32, u32), (u32, u32)>;

enum Method {
    Bpe { merges: Merges, split: Split, /** Words that are a token stay whole. */ words: Option<HashMap<Box<[u8]>, u32>> },
    /// Merges whatever gives the token with the best score.
    Pieces { ids: HashMap<Box<[u8]>, u32>, scores: Vec<f32>, space_first: bool },
}

enum Split {
    Qwen,
    /// Applied one after another to what the previous one produced.
    Patterns(Vec<Regex>),
}

/// How the model writes calls and thoughts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Format {
    /// `<tool_call>{"name": ..., "arguments": ...}</tool_call>`
    Hermes,
    /// Channels of gpt-oss.
    Harmony,
    /// Text only; tools are refused.
    Plain,
}

pub struct Tokenizer {
    method: Method,
    /// Raw bytes of every token.
    pieces: Vec<Box<[u8]>>,
    hidden: Vec<bool>,
    byte_id: [u32; 256],
    /// All special tokens, those that control the model, and those that also count in ordinary text.
    special: Matcher,
    control: Matcher,
    literal: Matcher,
    /// Put in front of every prompt.
    first: Option<u32>,
    pub stop_ids: Vec<u32>,
    env: Option<Environment<'static>>,
    names: [String; 2],
    pub format: Format,
}

struct Matcher {
    find: AhoCorasick,
    ids: Vec<u32>,
}

impl Matcher {
    fn new(tokens: Vec<(String, u32)>) -> Result<Self> {
        let find = AhoCorasick::builder().match_kind(MatchKind::LeftmostLongest).build(tokens.iter().map(|t| &t.0))?;
        Ok(Self { find, ids: tokens.into_iter().map(|t| t.1).collect() })
    }
}

/// Put inside spellings of special tokens in messages, so that they stay ordinary text. Removed before encoding.
const BREAK: char = '\u{F8F5}';

/// GPT-2's printable stand-ins for raw bytes.
fn byte_chars() -> [char; 256] {
    let mut t = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        t[b as usize] = char::from_u32(if printable { b } else { next }).unwrap();
        next += !printable as u32;
    }
    t
}


/// Splitting rules by the name in the file, as llama.cpp knows them.
fn split_rules(name: &str) -> Result<Split> {
    const CONTRACTIONS: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])";
    const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";
    let patterns: Vec<String> = match name {
        "qwen2" | "deepseek-r1-qwen" => return Ok(Split::Qwen),
        "llama-bpe" | "llama3" | "llama-v3" | "smaug-bpe" => vec![format!(
            r"{CONTRACTIONS}|[^\r\n\p{{L}}\p{{N}}]?\p{{L}}+|\p{{N}}{{1,3}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )],
        "gpt-4o" | "llama4" => vec![format!(
            r"[^\r\n\p{{L}}\p{{N}}]?((?=[\p{{L}}\p{{M}}])([^a-z]))*((?=[\p{{L}}\p{{M}}])([^A-Z]))+{CONTRACTIONS}?|[^\r\n\p{{L}}\p{{N}}]?((?=[\p{{L}}\p{{M}}])([^a-z]))+((?=[\p{{L}}\p{{M}}])([^A-Z]))*{CONTRACTIONS}?|\p{{N}}{{1,3}}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )],
        "gpt-2" | "olmo" | "dbrx-gpt2" | "phi-2" => vec![GPT2.into()],
        "refact" | "starcoder" | "smollm" | "command-r" => vec![r"\p{N}".into(), GPT2.into()],
        _ => bail!("the text splitting rules {name:?} of this model's tokenizer are not supported yet"),
    };
    Ok(Split::Patterns(patterns.iter().map(|p| Regex::new(p)).collect::<Result<_, _>>()?))
}

/// `%Y-%m-%d` and the like for the current local time.
fn now(format: &str) -> String {
    let Ok(format) = std::ffi::CString::new(format) else { return String::new() };
    let mut out = [0u8; 128];
    let n = unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        libc::strftime(out.as_mut_ptr().cast(), out.len(), format.as_ptr(), &tm)
    };
    String::from_utf8_lossy(&out[..n]).into_owned()
}

/// Jinja set up the way Hugging Face runs chat templates.
fn environment(template: String) -> Result<Environment<'static>> {
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_fuel(Some(10_000_000));
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter("tojson", |v: Jinja, args: Kwargs| -> Result<String, Error> {
        let bad = |e: serde_json::Error| Error::new(ErrorKind::BadSerialization, e.to_string());
        let indent: Option<usize> = args.get("indent")?;
        let _: Option<Jinja> = args.get("ensure_ascii")?;
        args.assert_all_used()?;
        let v = serde_json::to_value(&v).map_err(bad)?;
        let Some(n) = indent else { return Ok(to_json(&v)) };
        let (mut out, spaces) = (vec![], " ".repeat(n));
        let pretty = serde_json::ser::PrettyFormatter::with_indent(spaces.as_bytes());
        serde::Serialize::serialize(&v, &mut serde_json::Serializer::with_formatter(&mut out, pretty)).map_err(bad)?;
        Ok(String::from_utf8_lossy(&out).into_owned())
    });
    env.add_function("raise_exception", |m: String| -> Result<String, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, m))
    });
    env.add_function("strftime_now", |f: String| now(&f));
    env.add_template_owned("chat", template).map_err(|e| anyhow!("the model's chat template cannot be read: {e:#}"))?;
    Ok(env)
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let model = g.str("tokenizer.ggml.model")?;
        let Some(Value::Arr(tokens)) = g.meta.get("tokenizer.ggml.tokens") else { bail!("no token list") };
        let Some(Value::Arr(types)) = g.meta.get("tokenizer.ggml.token_type") else { bail!("no token types") };
        ensure!(tokens.len() == types.len(), "corrupt GGUF: token list and types differ in length");
        let sentence = match model.as_str() {
            "gpt2" => false,
            "llama" => true,
            m => bail!("tokenizers of type {m} are not supported yet"),
        };
        let template = g.str("tokenizer.chat_template").ok();
        let text = template.as_deref().unwrap_or_default();
        let format = if text.contains("<|channel|>") {
            Format::Harmony
        } else if text.contains("<tool_call>\\n{\\\"name\\\": <function-name>") {
            Format::Hermes
        } else {
            Format::Plain
        };

        let chars = byte_chars();
        let to_byte: HashMap<char, u8> = chars.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let mut by_text: HashMap<&[u8], u32> = HashMap::with_capacity(tokens.len());
        let (mut pieces, mut special, mut control, mut literal, mut hidden) = (vec![], vec![], vec![], vec![], vec![]);
        for (i, (t, ty)) in tokens.iter().zip(types).enumerate() {
            let Value::Str(raw) = t else { bail!("corrupt GGUF: token {i}") };
            by_text.entry(raw).or_insert(i as u32);
            let name = String::from_utf8_lossy(raw);
            let ty = match ty {
                Value::I(v) => *v,
                Value::U(v) => *v as i64,
                _ => 1,
            };
            // Types 3 (control) and 4 (user defined) are matched literally, not byte-encoded.
            let sp = matches!(ty, 3 | 4) && !name.is_empty();
            let shown = ["<tool_call>", "</tool_call>", "<think>", "</think>"].contains(&&*name);
            hidden.push(sp && !shown && format != Format::Harmony && (ty == 3 || name.starts_with("<|")));
            if sp {
                special.push((name.to_string(), i as u32));
                let blank = name.trim().is_empty();
                let ordinary = ty == 4 && (blank || !text.contains(&*name) && !name.starts_with("<|"));
                if ordinary { &mut literal } else { &mut control }.push((name.to_string(), i as u32));
            }
            pieces.push(if sentence {
                let byte = name.strip_prefix("<0x").and_then(|h| u8::from_str_radix(h.strip_suffix('>')?, 16).ok());
                match byte {
                    Some(b) if ty == 6 => vec![b],
                    _ => name.replace('\u{2581}', " ").into_bytes(),
                }
            } else if sp {
                raw.clone()
            } else {
                name.chars().map(|c| to_byte.get(&c).copied()).collect::<Option<Vec<u8>>>().unwrap_or_else(|| raw.clone())
            }
            .into_boxed_slice());
        }

        let mut byte_id = [DEAD; 256];
        for (b, id) in byte_id.iter_mut().enumerate() {
            let name = if sentence { format!("<0x{b:02X}>") } else { chars[b].to_string() };
            // Some vocabularies leave out bytes of characters that hardly exist; those are dropped.
            *id = by_text.get(name.as_bytes()).copied().unwrap_or(DEAD);
        }
        ensure!((b' '..=b'~').all(|b| byte_id[b as usize] != DEAD), "the vocabulary lacks ordinary characters");
        let flag = |k: &str| match g.meta.get(k) {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        };
        let pre = g.str("tokenizer.ggml.pre").unwrap_or_default();
        let llama3 = ["llama-bpe", "llama3", "llama-v3"].contains(&&*pre);
        let method = if sentence {
            let Some(Value::Arr(scores)) = g.meta.get("tokenizer.ggml.scores") else { bail!("no token scores") };
            ensure!(scores.len() == tokens.len(), "corrupt GGUF: token list and scores differ in length");
            Method::Pieces {
                ids: by_text.iter().map(|(t, &id)| ((*t).into(), id)).collect(),
                scores: scores.iter().map(|s| if let Value::F(f) = s { *f as f32 } else { 0.0 }).collect(),
                space_first: flag("tokenizer.ggml.add_space_prefix").unwrap_or(true),
            }
        } else {
            let split = split_rules(&pre)?;
            let Some(Value::Arr(merge_list)) = g.meta.get("tokenizer.ggml.merges") else { bail!("no merges") };
            let mut merges = HashMap::with_capacity(merge_list.len());
            for (rank, m) in merge_list.iter().enumerate() {
                let Value::Str(m) = m else { bail!("corrupt GGUF: merge {rank}") };
                let cut = m.iter().skip(1).position(|&b| b == b' ').context("corrupt GGUF: merge")? + 1;
                let (l, r) = (&m[..cut], &m[cut + 1..]);
                let joined = [l, r].concat();
                if let (Some(&l), Some(&r), Some(&j)) = (by_text.get(l), by_text.get(r), by_text.get(&joined[..])) {
                    merges.entry((l, r)).or_insert((rank as u32, j));
                }
            }
            let words = llama3.then(|| pieces.iter().enumerate().map(|(i, p)| (p.clone(), i as u32)).collect());
            Method::Bpe { merges, split, words }
        };

        let id = |k: &str| g.int(&format!("tokenizer.ggml.{k}_token_id")).ok().map(|i| i as u32);
        let mut stop_ids: Vec<u32> = ["eos", "eot", "eom"].iter().filter_map(|k| id(k)).collect();
        let mut ends = vec![
            "<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>", "<|return|>",
            "<|call|>",
        ];
        if format != Format::Harmony {
            ends.push("<|end|>");
        }
        stop_ids.extend(special.iter().filter(|(s, _)| ends.contains(&s.as_str())).map(|(_, id)| *id));
        stop_ids.sort_unstable();
        stop_ids.dedup();
        ensure!(!stop_ids.is_empty(), "the model does not say which token ends an answer");
        let bos = id("bos");
        let first = bos.filter(|_| flag("tokenizer.ggml.add_bos_token").unwrap_or(sentence || llama3));
        let name = |id: Option<u32>| match id.and_then(|i| tokens.get(i as usize)) {
            Some(Value::Str(s)) => String::from_utf8_lossy(s).into_owned(),
            _ => String::new(),
        };
        let names = [name(bos), name(id("eos"))];
        Ok(Self {
            method,
            pieces,
            hidden,
            byte_id,
            special: Matcher::new(special)?,
            control: Matcher::new(control)?,
            literal: Matcher::new(literal)?,
            first,
            stop_ids,
            env: template.map(environment).transpose()?,
            names,
            format,
        })
    }

    pub fn vocab(&self) -> usize {
        self.pieces.len()
    }

    /// Bytes to show for a token; control tokens are invisible.
    pub fn bytes(&self, id: u32) -> &[u8] {
        match self.pieces.get(id as usize) {
            Some(p) if !self.hidden[id as usize] => p,
            _ => b"",
        }
    }

    /// Encode text in which the spellings of special tokens count.
    pub fn encode_with_special(&self, text: &str, out: &mut Vec<u32>) {
        self.parts(&self.special, text, out);
    }

    /// Encode a raw prompt, with the token that this model expects at the start.
    pub fn prompt(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        self.encode_with_special(text, &mut out);
        if let Some(b) = self.first.filter(|b| out.first() != Some(b)) {
            out.insert(0, b);
        }
        out
    }

    fn parts(&self, tokens: &Matcher, text: &str, out: &mut Vec<u32>) {
        let (mut from, mut start) = (0, true);
        for m in tokens.find.find_iter(text) {
            self.ordinary(&text[from..m.start()], start, out);
            out.push(tokens.ids[m.pattern().as_usize()]);
            (from, start) = (m.end(), true);
        }
        self.ordinary(&text[from..], start, out);
    }

    /// Text without special tokens. `start`: it comes first or follows one.
    fn ordinary(&self, text: &str, start: bool, out: &mut Vec<u32>) {
        if text.contains(BREAK) {
            let text: String = text.chars().filter(|&c| c != BREAK).collect();
            return self.ordinary(&text, start, out);
        }
        let mut from = 0;
        for m in self.literal.find.find_iter(text) {
            self.plain(&text[from..m.start()], start && from == 0, out);
            out.push(self.literal.ids[m.pattern().as_usize()]);
            from = m.end();
        }
        self.plain(&text[from..], start && from == 0, out);
    }

    fn plain(&self, text: &str, start: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        match &self.method {
            Method::Pieces { ids, scores, space_first } => {
                let space = if *space_first && start { "\u{2581}" } else { "" };
                self.join(ids, scores, &format!("{space}{}", text.replace(' ', "\u{2581}")), out);
            }
            Method::Bpe { merges, split: Split::Qwen, .. } => {
                let mut rest = text;
                while !rest.is_empty() {
                    let n = next_piece(rest);
                    self.bpe(merges, &rest.as_bytes()[..n], out);
                    rest = &rest[n..];
                }
            }
            Method::Bpe { merges, split: Split::Patterns(p), words } => {
                let mut pieces = vec![text];
                for p in p {
                    pieces = pieces.into_iter().flat_map(|s| cut(p, s)).collect();
                }
                for s in pieces {
                    match words.as_ref().and_then(|w| w.get(s.as_bytes())) {
                        Some(&id) => out.push(id),
                        None => self.bpe(merges, s.as_bytes(), out),
                    }
                }
            }
        }
    }

    /// The prompt for a chat, laid out by the model's own template. Text from messages and tools
    /// cannot inject control tokens.
    pub fn chat(&self, messages: &[Json], tools: &[Json], more: Map<String, Json>) -> Result<Vec<u32>> {
        let env = self.env.as_ref().context("this model has no chat template; use /v1/completions")?;
        let mut context = Json::Object(more);
        let ours = json!({
            "messages": messages.iter().map(|m| self.tame(m)).collect::<Vec<_>>(),
            "tools": if tools.is_empty() { Json::Null } else { tools.iter().map(|t| self.tame(t)).collect() },
            "add_generation_prompt": true, "bos_token": self.names[0], "eos_token": self.names[1],
        });
        context.as_object_mut().unwrap().extend(ours.as_object().unwrap().clone());
        let text = env.get_template("chat").and_then(|t| t.render(Jinja::from_serialize(&context)));
        Ok(self.prompt(&text.map_err(|e| anyhow!("the model's chat template refused this chat: {e}"))?))
    }

    /// Break up the spellings of control tokens in all strings. Templates look for thoughts themselves.
    fn tame(&self, v: &Json) -> Json {
        match v {
            Json::String(s) => {
                let mut out = String::with_capacity(s.len());
                let mut from = 0;
                for m in self.control.find.find_iter(s) {
                    if !["<think>", "</think>"].contains(&&s[m.range()]) {
                        let second = m.start() + s[m.start()..].chars().next().map_or(0, char::len_utf8);
                        out.push_str(&s[from..second]);
                        out.push(BREAK);
                        from = second;
                    }
                }
                out.push_str(&s[from..]);
                Json::String(out)
            }
            Json::Array(a) => a.iter().map(|v| self.tame(v)).collect(),
            Json::Object(o) => Json::Object(o.iter().map(|(k, v)| (k.clone(), self.tame(v))).collect()),
            v => v.clone(),
        }
    }

    /// SentencePiece: join neighbours as long as that gives a token, the best score first.
    fn join(&self, ids: &HashMap<Box<[u8]>, u32>, scores: &[f32], text: &str, out: &mut Vec<u32>) {
        // Start of each piece and of the one after it; joined pieces become empty.
        let mut at: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        let n = at.len();
        at.push(text.len());
        let mut end: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        // Scores are ordered through their bits; ties go to the left.
        let order = |s: f32| (s.to_bits() as i32) ^ (((s.to_bits() as i32) >> 31) as u32 >> 1) as i32;
        let push = |heap: &mut BinaryHeap<_>, end: &[usize], l: usize| {
            let r = end[l];
            if r < n {
                let to = end[r];
                if let Some(&id) = ids.get(&text.as_bytes()[at[l]..at[to]]) {
                    heap.push((order(scores[id as usize]), Reverse(l), r, to));
                }
            }
        };
        (0..n).for_each(|i| push(&mut heap, &end, i));
        let mut gone = vec![false; n];
        while let Some((_, Reverse(l), r, to)) = heap.pop() {
            if gone[l] || gone[r] || end[l] != r || end[r] != to {
                continue;
            }
            gone[r] = true;
            end[l] = to;
            if to < n {
                prev[to] = l;
            }
            push(&mut heap, &end, l);
            if prev[l] < n {
                push(&mut heap, &end, prev[l]);
            }
        }
        let mut i = 0;
        while i < n {
            let piece = &text.as_bytes()[at[i]..at[end[i]]];
            match ids.get(piece) {
                Some(&id) => out.push(id),
                None => out.extend(piece.iter().map(|&b| self.byte_id[b as usize]).filter(|&t| t != DEAD)),
            }
            i = end[i];
        }
    }

    /// Merge the best-ranked pair first; heap plus linked list keeps this O(n log n).
    fn bpe(&self, merges: &Merges, bytes: &[u8], out: &mut Vec<u32>) {
        let n = bytes.len();
        let mut id: Vec<u32> = bytes.iter().map(|&b| self.byte_id[b as usize]).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, id: &[u32], l: usize, r: usize| {
            if let Some(&(rank, to)) = merges.get(&(id[l], id[r])) {
                heap.push(Reverse((rank, l, r, id[l], id[r], to)));
            }
        };
        for i in 1..n {
            push(&mut heap, &id, i - 1, i);
        }
        while let Some(Reverse((_, l, r, a, b, to))) = heap.pop() {
            if id[l] != a || id[r] != b || next[l] != r {
                continue; // one side was merged into something else
            }
            id[l] = to;
            id[r] = DEAD;
            next[l] = next[r];
            if next[l] < n {
                prev[next[l]] = l;
                push(&mut heap, &id, l, next[l]);
            }
            if prev[l] < n {
                push(&mut heap, &id, prev[l], l);
            }
        }
        out.extend(id.into_iter().filter(|&t| t != DEAD));
    }
}


/// The matches of a pattern and whatever lies between them.
fn cut<'a>(p: &Regex, s: &'a str) -> Vec<&'a str> {
    let (mut out, mut from) = (vec![], 0);
    // Only absurdly long input exceeds the pattern's limits; the rest is then kept whole.
    for m in p.find_iter(s).map_while(|m| m.ok()) {
        out.extend([&s[from..m.start()], m.as_str()]);
        from = m.end();
    }
    out.push(&s[from..]);
    out.retain(|s| !s.is_empty());
    out
}

fn letter(c: char) -> bool {
    c.is_ascii_alphabetic() || (!c.is_ascii() && c.general_category_group() == GeneralCategoryGroup::Letter)
}

/// Length in bytes of the next pre-token. Hand-written equivalent of Qwen's pattern:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn next_piece(s: &str) -> usize {
    let run = |from: usize, f: &dyn Fn(char) -> bool| {
        s[from..].char_indices().find(|&(_, c)| !f(c)).map_or(s.len(), |(i, _)| from + i)
    };
    let symbol = |c: char| !c.is_whitespace() && !letter(c) && !c.is_numeric();
    let newline = |c: char| c == '\r' || c == '\n';
    let c = s.chars().next().unwrap();
    let after = c.len_utf8();
    let second = s[after..].chars().next();

    if c == '\'' {
        for suffix in ["re", "ve", "ll", "s", "t", "m", "d"] {
            if s.as_bytes()[1..].get(..suffix.len()).is_some_and(|b| b.eq_ignore_ascii_case(suffix.as_bytes())) {
                return 1 + suffix.len();
            }
        }
    }
    if letter(c) || (!newline(c) && !c.is_numeric() && second.is_some_and(letter)) {
        return run(after, &letter);
    }
    if c.is_numeric() {
        return after;
    }
    if symbol(c) || (c == ' ' && second.is_some_and(symbol)) {
        return run(run(after, &symbol), &newline);
    }
    let end = run(0, &char::is_whitespace);
    if let Some(i) = s[..end].rfind(newline) {
        return i + 1;
    }
    if end == s.len() {
        return end;
    }
    // Leave the last space to be joined with the following word.
    let last = s[..end].chars().next_back().unwrap().len_utf8();
    if end > last { end - last } else { end }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn split(mut s: &str) -> Vec<&str> {
        let mut v = vec![];
        while !s.is_empty() {
            let (a, b) = s.split_at(next_piece(s));
            v.push(a);
            s = b;
        }
        v
    }
    #[test]
    fn pre_tokenizer_splits_like_qwen() {
        assert_eq!(split("I'm here, 42!"), ["I", "'m", " here", ",", " ", "4", "2", "!"]);
        assert_eq!(split("a  b\n\n  c  "), ["a", " ", " b", "\n\n", " ", " c", "  "]);
        assert_eq!(split("x = {};\n\ny"), ["x", " =", " {};\n\n", "y"]);
        assert_eq!(split("(foo) \t\n z"), ["(foo", ")", " \t\n", " z"]);
        // Devanagari vowel signs are marks, not letters.
        assert_eq!(split("हि"), ["ह", "ि"]);
    }
    #[test]
    fn patterns_split_like_their_families() {
        let split = |name: &str, s: &'static str| match split_rules(name).unwrap() {
            Split::Patterns(p) => p.iter().fold(vec![s], |v, p| v.into_iter().flat_map(|s| cut(p, s)).collect()),
            _ => unreachable!(),
        };
        assert_eq!(split("llama-bpe", "I'm 12345  x"), ["I", "'m", " ", "123", "45", " ", " x"]);
        assert_eq!(split("gpt-4o", "HelloWorld's /\n"), ["Hello", "World's", " /\n"]);
        assert_eq!(split("refact", "a 42"), ["a", " ", "4", "2"]);
        assert!(split_rules("unheard-of").is_err());
    }

    /// cargo test --release llama_cpp -- --ignored --nocapture    (needs llama-tokenize and files in models/)
    #[test]
    #[ignore]
    fn odd_text_gets_the_same_tokens_as_in_llama_cpp() {
        const ODD: &str = "aZéß ñ 09١٢½Ⅷ\t\n\r .,!?'’\"-_/\\{}()<>|@#$%&*+=~`^[]:;…—मि் ಕ್ಕ 你好。、日本語カナ한국어Привет\
            עברית العربية🙂👩‍👩‍👧🇮🇳\u{200b}\u{a0}\u{3000}ǅʼn̈A\u{301}";
        const WORDS: [&str; 15] = [
            "'S", "'ll", "DON'T", "we'Re", "x1234567", "HTTPServer", "ÉCOLE", "école", "12,345.678", "foo_bar", "  ",
            "\n\n\n", " \n ", "iPhone15Pro", "ὈΔΥΣΣΕΎΣ",
        ];
        let odd: Vec<char> = ODD.chars().collect();
        let mut seed = 3u32;
        let mut pick = |n: usize| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize % n
        };
        let mut text = [include_str!("../README.md"), include_str!("tokenizer.rs"), include_str!("chat.html")].concat();
        for _ in 0..500 {
            text.extend((0..pick(60)).map(|_| odd[pick(odd.len())]).collect::<Vec<_>>());
            text.push('\n');
            (0..pick(5)).for_each(|_| text.push_str(&format!(" {}", WORDS[pick(WORDS.len())])));
        }
        let file = std::env::temp_dir().join(format!("llmfi-odd-{}.txt", std::process::id()));
        std::fs::write(&file, &text).unwrap();
        let mut bad = 0;
        for model in std::fs::read_dir("models").unwrap().map(|e| e.unwrap().path()) {
            // Big files take long and have the tokenizer of a small one.
            if std::fs::metadata(&model).unwrap().len() > 13 << 30 {
                continue;
            }
            let Ok(g) = Gguf::open(&model) else { continue };
            let tok = Tokenizer::from_gguf(&g).unwrap();
            let ours = tok.prompt(&text);
            let run = std::process::Command::new("llama-tokenize")
                .args(["--ids", "--log-disable", "--no-escape", "-m"]).arg(&model).arg("-f").arg(&file).output().unwrap();
            let theirs: Vec<u32> = serde_json::from_slice(&run.stdout).unwrap();
            let same = ours.iter().zip(&theirs).take_while(|(a, b)| a == b).count();
            println!("{}: {same} of {} tokens are the same", model.display(), ours.len());
            let show = |ids: &[u32]| -> Vec<String> {
                let near = ids[same.saturating_sub(3)..].iter().take(12);
                near.map(|&t| String::from_utf8_lossy(&tok.pieces[t as usize]).into_owned()).collect()
            };
            if ours != theirs {
                println!("ours:   {:?}\ntheirs: {:?}", show(&ours), show(&theirs));
                bad += 1;
            }
        }
        std::fs::remove_file(file).unwrap();
        assert_eq!(bad, 0);
    }
}
