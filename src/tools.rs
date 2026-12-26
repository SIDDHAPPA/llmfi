//! Tool calls: checking the tools of a request and finding calls in the model's text.

use serde::Serialize;
use serde_json::Value;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

/// JSON as Python's `json.dumps` spaces it, which is what the model saw in training.
pub fn to_json(v: &Value) -> String {
    struct Spaced;
    impl serde_json::ser::Formatter for Spaced {
        fn begin_array_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
            w.write_all(if first { b"" } else { b", " })
        }
        fn begin_object_key<W: ?Sized + std::io::Write>(&mut self, w: &mut W, first: bool) -> std::io::Result<()> {
            w.write_all(if first { b"" } else { b", " })
        }
        fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
            w.write_all(b": ")
        }
    }
    let mut out = vec![];
    v.serialize(&mut serde_json::Serializer::with_formatter(&mut out, Spaced)).expect("a JSON value");
    String::from_utf8(out).expect("JSON is UTF-8")
}

#[derive(Debug, PartialEq)]
pub enum Piece {
    Text(String),
    Call { name: String, arguments: String },
}

/// Splits streamed text into plain text and calls. Text that is not a valid call is passed on as it is.
#[derive(Default)]
pub struct Parser {
    buf: String,
    /// Something was a call, so blank text around it is only layout.
    any: bool,
}

impl Parser {
    /// `start` is what the prompt already made the model begin with.
    pub fn new(start: &str) -> Self {
        Self { buf: start.into(), any: false }
    }

    pub fn push(&mut self, s: &str) -> Vec<Piece> {
        self.buf.push_str(s);
        let mut out = vec![];
        loop {
            let Some(at) = self.buf.find(OPEN) else {
                // Hold back what may turn out to be the start of a call, and blanks before it.
                let held = (1..OPEN.len()).rev().find(|&n| self.buf.ends_with(&OPEN[..n])).unwrap_or(0);
                let ready = self.buf[..self.buf.len() - held].trim_end().len();
                let text = self.buf.drain(..ready).collect();
                self.text(text, &mut out);
                return out;
            };
            let Some(len) = self.buf[at..].find(CLOSE) else {
                let ready = self.buf[..at].trim_end().len();
                let text = self.buf.drain(..ready).collect();
                self.text(text, &mut out);
                return out;
            };
            let end = at + len + CLOSE.len();
            let all: String = self.buf.drain(..end).collect();
            self.call(&all, at, &mut out);
        }
    }

    /// What is left when the text ends, perhaps in the middle of a call.
    pub fn finish(&mut self) -> Vec<Piece> {
        let mut out = vec![];
        let all = std::mem::take(&mut self.buf);
        match all.find(OPEN) {
            Some(at) => self.call(&all, at, &mut out),
            None => self.text(all, &mut out),
        }
        out
    }

    fn call(&mut self, all: &str, at: usize, out: &mut Vec<Piece>) {
        let body = all[at + OPEN.len()..].trim_end().trim_end_matches(CLOSE);
        match parse(body) {
            Some(call) => {
                self.text(all[..at].trim_end().into(), out);
                self.any = true;
                out.push(call);
            }
            None => self.text(all.into(), out),
        }
    }

    fn text(&self, s: String, out: &mut Vec<Piece>) {
        if !s.is_empty() && !(self.any && s.trim().is_empty()) {
            out.push(Piece::Text(s));
        }
    }
}

fn parse(body: &str) -> Option<Piece> {
    let v: Value = serde_json::from_str(body.trim()).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let arguments = match v.get("arguments") {
        None | Some(Value::Null) => "{}".into(),
        // Spaced as the model wrote it, so that its answer stays cached when it is sent back.
        Some(a @ Value::Object(_)) => to_json(a),
        Some(Value::String(s)) if serde_json::from_str::<Value>(s).is_ok_and(|v| v.is_object()) => s.clone(),
        _ => return None,
    };
    Some(Piece::Call { name, arguments })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(name: &str, arguments: &str) -> Piece {
        Piece::Call { name: name.into(), arguments: arguments.into() }
    }

    /// Feed one character at a time and join neighbouring text.
    fn all(start: &str, s: &str) -> Vec<Piece> {
        let mut p = Parser::new(start);
        let mut out: Vec<Piece> = vec![];
        let mut add = |new: Vec<Piece>| {
            for n in new {
                match (out.last_mut(), n) {
                    (Some(Piece::Text(a)), Piece::Text(b)) => a.push_str(&b),
                    (_, n) => out.push(n),
                }
            }
        };
        s.chars().for_each(|c| add(p.push(&c.to_string())));
        add(p.finish());
        out
    }

    #[test]
    fn finds_calls_in_streamed_text() {
        let one = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"b\": 1, \"a\": \"é\"}}\n</tool_call>";
        assert_eq!(all("", one), [call("f", r#"{"b": 1, "a": "é"}"#)]);
        let two = format!("Let me look.\n{one}\n{one}\n");
        assert_eq!(all("", &two), [Piece::Text("Let me look.".into()), call("f", r#"{"b": 1, "a": "é"}"#), call("f", r#"{"b": 1, "a": "é"}"#)]);
        assert_eq!(all("", "a <b> c\n\nd <tool"), [Piece::Text("a <b> c\n\nd <tool".into())]);
        // Cut off by a stop string, and begun by the prompt.
        assert_eq!(all("<tool_call>\n{\"name\": \"g\", \"arguments\": ", "{}}\n"), [call("g", "{}")]);
        // Not valid: shown as it is.
        let bad = "x <tool_call>\n{oops}\n</tool_call> y";
        assert_eq!(all("", bad), [Piece::Text(bad.into())]);
    }

    #[test]
    fn json_is_spaced_like_python_and_keeps_its_order() {
        assert_eq!(to_json(&json!({"b": [1, 2], "a": {"x": "é"}, "c": []})), r#"{"b": [1, 2], "a": {"x": "é"}, "c": []}"#);
    }
}
