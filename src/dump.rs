// SPDX-License-Identifier: AGPL-3.0-only

//! TOBY2_DUMP writer, same JSON lines as the Python engine (lot 5).
//!
//! With `TOBY2_DUMP` set to a file (read once, by `Searcher::new`), each
//! search appends the line
//! `toby_uci._search_t2_answer` writes and Deepening the `deepened` line of
//! `toby_uci.deepen`: the same keys in the same order, Python's `json.dumps`
//! separators, numbers to the shortest round trip (an exponent may be written
//! differently from Python's: compare numbers, not text).

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use crate::search::{to_wdl, Answer, Deepened};

/// Environment variable naming the dump file.
pub const DUMP_ENV: &str = "TOBY2_DUMP";

/// A JSON value whose objects keep their order.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Num(f64),
    Int(i64),
    Str(String),
    List(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Num(v) if v.is_nan() => out.push_str("NaN"),
            Json::Num(v) if v.is_infinite() => {
                out.push_str(if *v > 0.0 { "Infinity" } else { "-Infinity" })
            }
            Json::Num(v) => {
                let _ = write!(out, "{v:?}");
            }
            Json::Int(v) => {
                let _ = write!(out, "{v}");
            }
            Json::Str(s) => write_str(out, s),
            Json::List(items) => {
                out.push('[');
                for (k, it) in items.iter().enumerate() {
                    if k > 0 {
                        out.push_str(", ");
                    }
                    it.write(out);
                }
                out.push(']');
            }
            Json::Obj(items) => {
                out.push('{');
                for (k, (key, it)) in items.iter().enumerate() {
                    if k > 0 {
                        out.push_str(", ");
                    }
                    write_str(out, key);
                    out.push_str(": ");
                    it.write(out);
                }
                out.push('}');
            }
        }
    }

    pub fn text(&self) -> String {
        let mut s = String::new();
        self.write(&mut s);
        s
    }
}

/// A JSON string as `json.dumps` writes it (`ensure_ascii`).
fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            c => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

fn strs(v: &[String]) -> Json {
    Json::List(v.iter().map(|s| Json::Str(s.clone())).collect())
}

fn nums(v: impl IntoIterator<Item = f64>) -> Json {
    Json::List(v.into_iter().map(Json::Num).collect())
}

fn triple(w: [f64; 3]) -> Json {
    nums(w)
}

fn obj<T>(items: impl IntoIterator<Item = (String, T)>, f: impl Fn(T) -> Json) -> Json {
    Json::Obj(items.into_iter().map(|(k, v)| (k, f(v))).collect())
}

fn key(k: &str, v: Json) -> (String, Json) {
    (k.to_string(), v)
}

/// The `TOBY2_DUMP` line of a search (`_search_t2_answer`).
pub fn search_line(ans: &Answer) -> Json {
    let mut d = vec![
        key("fen", Json::Str(ans.fen.clone())),
        key("moves", strs(&ans.moves)),
        key("E", Json::Num(ans.elo)),
        key("Eo", Json::Num(ans.elo_opp)),
        key("legal", strs(&ans.legal)),
        key("logp", nums(ans.logp.iter().map(|&v| f64::from(v)))),
        key("wdl", nums(ans.wdl.map(f64::from))),
        key("path", obj(ans.path.iter().cloned(), Json::Str)),
        key(
            "values",
            ans.values.as_ref().map_or(Json::Null, |v| {
                obj(v.iter().cloned(), |cp| Json::Int(i64::from(cp)))
            }),
        ),
        key(
            "candidates",
            ans.candidates.as_deref().map_or(Json::Null, strs),
        ),
        key(
            "timings",
            obj(
                ans.timings.iter().map(|(k, v)| (k.to_string(), *v)),
                Json::Num,
            ),
        ),
        key("lfeat", Json::Null),
    ];
    if let Some(c) = &ans.children {
        let per_move =
            |rows: &[[f64; 3]]| obj(c.moves.iter().cloned().zip(rows.iter().copied()), triple);
        let (wl, dr) = c.eval();
        d.push(key(
            "evals2",
            Json::Obj(vec![
                key("moves", strs(&c.moves)),
                key("wdl", per_move(&c.raw)),
                key("covered", Json::Num(c.covered)),
                key("wdl_y60", c.y60.as_deref().map_or(Json::Null, per_move)),
                key("position", nums(to_wdl(wl, dr))),
            ]),
        ));
    }
    Json::Obj(d)
}

/// The `deepened` line of `deepen`.
pub fn deepened_line(d: &Deepened) -> Json {
    let pair = |(a, b): (f64, f64)| nums([a, b]);
    Json::Obj(vec![key(
        "deepened",
        Json::Obj(vec![
            key("fen", Json::Str(d.fen.clone())),
            key("listed", strs(&d.listed)),
            key(
                "p",
                obj(d.listed.iter().cloned().zip(d.p.iter().copied()), Json::Num),
            ),
            key(
                "views",
                obj(d.listed.iter().cloned().zip(d.views.iter().copied()), pair),
            ),
            key("chosen", strs(&d.chosen)),
            key("inputs", obj(d.inputs.iter().cloned(), triple)),
            key("nested", obj(d.nested.iter().cloned(), pair)),
            key("upd", obj(d.upd.iter().cloned(), pair)),
            key("position", nums(d.position)),
            key("w", Json::Num(d.w)),
        ]),
    )])
}

/// The dump file named by `TOBY2_DUMP`, if any.
pub fn path_from_env() -> Option<PathBuf> {
    std::env::var_os(DUMP_ENV).map(PathBuf::from)
}

/// Appends a line to the dump file; a failure is said on stderr (the
/// reference says it and goes on).
pub fn append(path: &Path, line: &Json) {
    let written = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| writeln!(f, "{}", line.text()));
    if let Err(e) = written {
        eprintln!("Toby 2: dump failed ({e})");
    }
}
