#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::io::{self, BufRead, Write};

use causal_do_core::{dag_hash, graph_surgery, is_d_separated, topo_sort};

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(c) => Err(format!("unexpected JSON token '{}'", c as char)),
            None => Err("unexpected end of JSON".to_string()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err("invalid JSON literal".to_string())
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("expected '\"'".to_string());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => return Err(format!("unsupported escape '\\{}'", esc as char)),
                }
            } else {
                out.push(b as char);
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err("expected ',' or ']'".to_string()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let key = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err("expected ':'".to_string());
            }
            self.pos += 1;
            let val = self.parse_val()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err("expected ',' or '}'".to_string()),
            }
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn extract_str_list(obj: &BTreeMap<String, JsonVal>, key: &str) -> Vec<String> {
    match obj.get(key) {
        Some(JsonVal::Arr(items)) => items
            .iter()
            .filter_map(|v| match v {
                JsonVal::Str(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn extract_edges(obj: &BTreeMap<String, JsonVal>) -> Vec<(String, String)> {
    match obj.get("edges") {
        Some(JsonVal::Arr(items)) => items
            .iter()
            .filter_map(|v| match v {
                JsonVal::Arr(pair) if pair.len() == 2 => match (&pair[0], &pair[1]) {
                    (JsonVal::Str(u), JsonVal::Str(w)) => Some((u.clone(), w.clone())),
                    _ => None,
                },
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn format_str_array(items: &[String]) -> String {
    let joined: Vec<String> = items.iter().map(|s| json_escape(s)).collect();
    format!("[{}]", joined.join(","))
}

fn format_edges(edges: &[(String, String)]) -> String {
    let joined: Vec<String> = edges
        .iter()
        .map(|(u, v)| format!("[{},{}]", json_escape(u), json_escape(v)))
        .collect();
    format!("[{}]", joined.join(","))
}

fn handle_request(line: &str) -> String {
    let mut parser = JsonParser::new(line);
    let Ok(JsonVal::Obj(obj)) = parser.parse_val() else {
        return r#"{"ok":false,"error":"invalid JSON object"}"#.to_string();
    };
    let op = match obj.get("op") {
        Some(JsonVal::Str(s)) => s.as_str(),
        _ => return r#"{"ok":false,"error":"missing 'op' field"}"#.to_string(),
    };

    let nodes = extract_str_list(&obj, "nodes");
    let edges = extract_edges(&obj);

    match op {
        "ping" => r#"{"ok":true,"worker":"causal-do-worker","version":"0.1.0"}"#.to_string(),
        "topo_sort" => match topo_sort(&nodes, &edges) {
            Ok(order) => format!(
                r#"{{"ok":true,"topo_order":{},"dag_hash":{}}}"#,
                format_str_array(&order),
                json_escape(&dag_hash(&nodes, &edges))
            ),
            Err(e) => format!(r#"{{"ok":false,"error":{}}}"#, json_escape(&e)),
        },
        "surgery" => {
            let intervened = extract_str_list(&obj, "intervened");
            match graph_surgery(&nodes, &edges, &intervened) {
                Ok(res) => format!(
                    r#"{{"ok":true,"edges":{},"topo_order":{},"dag_hash":{}}}"#,
                    format_edges(&res.edges),
                    format_str_array(&res.topo_order),
                    json_escape(&res.dag_hash)
                ),
                Err(e) => format!(r#"{{"ok":false,"error":{}}}"#, json_escape(&e)),
            }
        }
        "d_sep" => {
            let x = match obj.get("x") {
                Some(JsonVal::Str(s)) => s.as_str(),
                _ => return r#"{"ok":false,"error":"missing 'x' field"}"#.to_string(),
            };
            let y = match obj.get("y") {
                Some(JsonVal::Str(s)) => s.as_str(),
                _ => return r#"{"ok":false,"error":"missing 'y' field"}"#.to_string(),
            };
            let z = extract_str_list(&obj, "z");
            match is_d_separated(&nodes, &edges, x, y, &z) {
                Ok(sep) => format!(r#"{{"ok":true,"d_separated":{sep}}}"#),
                Err(e) => format!(r#"{{"ok":false,"error":{}}}"#, json_escape(&e)),
            }
        }
        _ => format!(r#"{{"ok":false,"error":"unknown op '{}'"}}"#, op),
    }
}

fn run_worker() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "__QUIT__" {
            break;
        }
        let resp = handle_request(trimmed);
        if writeln!(out, "{resp}").is_err() || out.flush().is_err() {
            break;
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--worker") {
        run_worker();
    } else {
        println!(
            "{}",
            handle_request(r#"{"op":"ping"}"#)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_handle_request_ping_and_surgery() {
        let ping = handle_request(r#"{"op":"ping"}"#);
        assert!(ping.contains(r#""ok":true"#));

        let surg = handle_request(
            r#"{"op":"surgery","nodes":["Z","X","Y"],"edges":[["Z","X"],["Z","Y"],["X","Y"]],"intervened":["X"]}"#,
        );
        assert!(surg.contains(r#""ok":true"#));
        assert!(surg.contains(r#"["X","Y"]"#));
    }
}
