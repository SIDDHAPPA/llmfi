//! Byte-level BPE as used by Qwen2/Qwen3 (GGUF `gpt2` model with the `qwen2` pre-tokenizer).

use crate::gguf::{Gguf, Value};
use anyhow::{bail, ensure, Context, Result};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

pub struct Tokenizer {
    /// Raw bytes of every token.
    pieces: Vec<Box<[u8]>>,
    special: Vec<(String, u32)>,
    is_special: Vec<bool>,
    byte_id: [u32; 256],
    /// (left, right) -> (priority, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    pub stop_ids: Vec<u32>,
    /// The model was trained on the tool call format that [`chat`](Self::chat) writes.
    pub tools: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// Name and JSON arguments of the functions that an assistant message calls.
    pub calls: Vec<(String, String)>,
}

/// Builds a prompt from ordinary text, which is encoded in one go up to the next marker, and markers.
struct Prompt<'a> {
    tok: &'a Tokenizer,
    text: String,
    out: Vec<u32>,
}

impl Prompt<'_> {
    fn text(&mut self, s: &str) -> &mut Self {
        self.text.push_str(s);
        self
    }
    fn mark(&mut self, s: &str) -> &mut Self {
        self.flush();
        self.tok.encode_with_special(s, &mut self.out);
        self
    }
    fn flush(&mut self) {
        self.tok.encode(&std::mem::take(&mut self.text), &mut self.out);
    }
    fn finish(&mut self) -> Vec<u32> {
        self.flush();
        std::mem::take(&mut self.out)
    }
}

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

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let (model, pre) = (g.str("tokenizer.ggml.model")?, g.str("tokenizer.ggml.pre")?);
        ensure!(model == "gpt2" && pre == "qwen2", "unsupported tokenizer {model}/{pre}");
        let Some(Value::Arr(tokens)) = g.meta.get("tokenizer.ggml.tokens") else { bail!("no token list") };
        let Some(Value::Arr(types)) = g.meta.get("tokenizer.ggml.token_type") else { bail!("no token types") };
        let Some(Value::Arr(merge_list)) = g.meta.get("tokenizer.ggml.merges") else { bail!("no merges") };
        ensure!(tokens.len() == types.len(), "corrupt GGUF: token list and types differ in length");

        let chars = byte_chars();
        let to_byte: HashMap<char, u8> = chars.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let mut by_text: HashMap<&[u8], u32> = HashMap::with_capacity(tokens.len());
        let (mut pieces, mut special, mut is_special) = (vec![], vec![], vec![]);
        for (i, (t, ty)) in tokens.iter().zip(types).enumerate() {
            let Value::Str(raw) = t else { bail!("corrupt GGUF: token {i}") };
            by_text.insert(raw, i as u32);
            let text = String::from_utf8_lossy(raw);
            // Types 3 (control) and 4 (user defined) are matched literally, not byte-encoded.
            let sp = matches!(ty, Value::I(3 | 4) | Value::U(3 | 4));
            is_special.push(sp);
            if sp {
                special.push((text.to_string(), i as u32));
                pieces.push(raw.clone().into_boxed_slice());
            } else {
                let b: Option<Vec<u8>> = text.chars().map(|c| to_byte.get(&c).copied()).collect();
                pieces.push(b.unwrap_or_else(|| raw.clone()).into_boxed_slice());
            }
        }
        special.sort_by_key(|(s, _)| Reverse(s.len()));

        let mut byte_id = [0; 256];
        for (b, id) in byte_id.iter_mut().enumerate() {
            let c = chars[b].to_string();
            *id = *by_text.get(c.as_bytes()).with_context(|| format!("vocabulary lacks byte {b}"))?;
        }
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
        let mut stop_ids = vec![g.int("tokenizer.ggml.eos_token_id")? as u32];
        for name in ["<|im_end|>", "<|endoftext|>"] {
            if let Some((_, id)) = special.iter().find(|(s, _)| s == name) {
                if !stop_ids.contains(id) {
                    stop_ids.push(*id);
                }
            }
        }
        let template = g.str("tokenizer.chat_template").unwrap_or_default();
        let tools = template.contains("<tool_call>\\n{\\\"name\\\": <function-name>");
        Ok(Self { tools, pieces, special, is_special, byte_id, merges, stop_ids })
    }

    pub fn vocab(&self) -> usize {
        self.pieces.len()
    }

    /// Bytes to show for a token; control tokens are invisible.
    pub fn bytes(&self, id: u32) -> &[u8] {
        match self.pieces.get(id as usize) {
            Some(p) if !self.is_special[id as usize] || !p.starts_with(b"<|") => p,
            _ => b"",
        }
    }

    /// Encode plain text. Special-token spellings are treated as ordinary characters.
    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        let mut rest = text;
        while !rest.is_empty() {
            let n = next_piece(rest);
            self.bpe(&rest.as_bytes()[..n], out);
            rest = &rest[n..];
        }
    }

    /// Encode text in which special-token spellings do count (raw completion prompts).
    pub fn encode_with_special(&self, mut text: &str, out: &mut Vec<u32>) {
        while !text.is_empty() {
            let hit = self
                .special
                .iter()
                .filter_map(|(s, id)| text.find(s.as_str()).map(|at| (at, Reverse(s.len()), *id)))
                .min();
            let Some((at, Reverse(len), id)) = hit else { return self.encode(text, out) };
            self.encode(&text[..at], out);
            out.push(id);
            text = &text[at + len..];
        }
    }

    /// ChatML prompt in the layout of Qwen3's own template. `tools` holds one JSON object each.
    /// Text from messages and tools cannot inject control tokens.
    pub fn chat(&self, messages: &[Message], tools: &[String]) -> Vec<u32> {
        let mut p = Prompt { tok: self, text: String::new(), out: vec![] };
        let mut rest = messages;
        if !tools.is_empty() {
            p.mark("<|im_start|>").text("system\n");
            if let Some((first, others)) = messages.split_first().filter(|(m, _)| m.role == "system") {
                p.text(&first.content).text("\n\n");
                rest = others;
            }
            p.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                    You are provided with function signatures within <tools></tools> XML tags:\n<tools>");
            tools.iter().for_each(|t| _ = p.text("\n").text(t));
            p.text("\n</tools>\n\nFor each function call, return a json object with function name and arguments within ")
                .mark("<tool_call>").mark("</tool_call>").text(" XML tags:\n").mark("<tool_call>")
                .text("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n").mark("</tool_call>")
                .mark("<|im_end|>").text("\n");
        }
        for (i, m) in rest.iter().enumerate() {
            let tool = |m: Option<&Message>| m.is_some_and(|m| m.role == "tool");
            if m.role == "tool" {
                // Results that follow each other share one message.
                if i == 0 || !tool(rest.get(i - 1)) {
                    p.mark("<|im_start|>").text("user");
                }
                p.text("\n").mark("<tool_response>").text("\n").text(&m.content).text("\n").mark("</tool_response>");
                if tool(rest.get(i + 1)) {
                    continue;
                }
            } else {
                p.mark("<|im_start|>").text(&m.role).text("\n").text(&m.content);
                for (k, (name, arguments)) in m.calls.iter().enumerate() {
                    if k > 0 || !m.content.is_empty() {
                        p.text("\n");
                    }
                    p.mark("<tool_call>").text("\n{\"name\": \"").text(name).text("\", \"arguments\": ").text(arguments);
                    p.text("}\n").mark("</tool_call>");
                }
            }
            p.mark("<|im_end|>").text("\n");
        }
        p.mark("<|im_start|>").text("assistant\n");
        p.finish()
    }

    /// Merge the best-ranked pair first; heap plus linked list keeps this O(n log n).
    fn bpe(&self, bytes: &[u8], out: &mut Vec<u32>) {
        const DEAD: u32 = u32::MAX;
        let n = bytes.len();
        let mut id: Vec<u32> = bytes.iter().map(|&b| self.byte_id[b as usize]).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, id: &[u32], l: usize, r: usize| {
            if let Some(&(rank, to)) = self.merges.get(&(id[l], id[r])) {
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
    use super::next_piece;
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
}
