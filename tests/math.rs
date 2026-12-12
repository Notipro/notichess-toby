// SPDX-License-Identifier: AGPL-3.0-only

//! `math.json` (docs/CONTRACT.md): every formula of `src/math.rs`, and the
//! pure steps of `src/search.rs` the reference computed on grids, at 1e-12.

use notichess_toby::board::{Color, Game, Position};
use notichess_toby::encoding::Cadence;
use notichess_toby::math::{self, Y60Form, Y60Rule};
use notichess_toby::search::{self, Y60Raw};
use serde_json::Value;
use std::ops::ControlFlow;
use std::path::PathBuf;

const TOL: f64 = 1e-12;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/math.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("math.json")
}

fn rows<'a>(m: &'a Value, key: &str) -> &'a Vec<Value> {
    m[key]
        .as_array()
        .unwrap_or_else(|| panic!("math.json: no {key}"))
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn fs(v: &Value) -> Vec<f64> {
    v.as_array().expect("array").iter().map(f).collect()
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|s| s.as_str().expect("string").to_string())
        .collect()
}

fn cadence(name: &str) -> Cadence {
    match name {
        "classical" => Cadence::Classical,
        "rapid" => Cadence::Rapid,
        "blitz" => Cadence::Blitz,
        "bullet" => Cadence::Bullet,
        other => panic!("cadence {other}"),
    }
}

fn rule_of(v: &Value) -> Y60Rule {
    let form = match v["form"].as_str() {
        Some("sf_blend_gap") => Y60Form::BlendGap,
        Some("sf_blend") => Y60Form::Blend,
        other => panic!("form {other:?}"),
    };
    let opt = |k: &str| v[k].as_f64().unwrap_or(0.0);
    Y60Rule {
        form,
        g0: f(&v["g0"]),
        tau: f(&v["tau"]),
        deepened_scale: f(&v["deepened_scale"]),
        a: opt("a"),
        b: opt("b"),
        c: opt("c"),
    }
}

/// Largest gap over the pairs, checked against `tol`.
struct Gap {
    what: &'static str,
    max: f64,
    tol: f64,
    n: usize,
}

impl Gap {
    fn new(what: &'static str, tol: f64) -> Gap {
        Gap {
            what,
            max: 0.0,
            tol,
            n: 0,
        }
    }

    fn add(&mut self, got: f64, want: f64, ctx: &dyn Fn() -> String) {
        let d = if got == want { 0.0 } else { (got - want).abs() };
        assert!(
            d <= self.tol || (got.is_nan() && want.is_nan()),
            "{}: {} gives {got}, the reference {want} ({d:e})",
            self.what,
            ctx()
        );
        self.max = self.max.max(d);
        self.n += 1;
    }
}

impl Drop for Gap {
    fn drop(&mut self) {
        eprintln!(
            "{}: {} values, largest gap {:e}",
            self.what, self.n, self.max
        );
    }
}

#[test]
fn product_constants_match_the_product_file() {
    let m = fixture();
    let spec = &m["blunder_penalty_spec"]["classical"];
    assert_eq!(spec["form"], "knots");
    assert_eq!(spec["g"], 1);
    assert_eq!(fs(&spec["knots_E"]), math::PENALTY_KNOTS_E);
    assert_eq!(fs(&spec["knots_beta"]), math::PENALTY_KNOTS_BETA);
    assert_eq!(rule_of(&m["y60_rules"]["classical"]), math::Y60_CLASSICAL);
    assert_eq!(f(&m["deepen_w"]), search::DEEPEN_W);
    assert_eq!(f(&m["child_set"]["mass"]), search::CHILD_MASS);
    assert_eq!(
        m["child_set"]["kmin"].as_u64(),
        Some(search::CHILD_MIN as u64)
    );
}

#[test]
fn expected_score() {
    let m = fixture();
    let mut gap = Gap::new("expected_score", TOL);
    for r in rows(&m, "expected_score") {
        let (rr, x) = (f(&r["R"]), f(&r["x"]));
        gap.add(math::expected_score(rr, x), f(&r["y"]), &|| {
            format!("R {rr} x {x}")
        });
    }
}

#[test]
fn pchip() {
    let m = fixture();
    let mut slopes = Gap::new("pchip slopes", TOL);
    let mut beta = Gap::new("pchip_flat", TOL);
    for r in rows(&m, "pchip") {
        let (kx, ky) = (fs(&r["knots_E"]), fs(&r["knots_beta"]));
        for (got, want) in math::pchip_slopes(&kx, &ky)
            .into_iter()
            .zip(fs(&r["slopes"]))
        {
            slopes.add(got, want, &|| format!("{kx:?} {ky:?}"));
        }
        for (e, want) in fs(&r["E"]).into_iter().zip(fs(&r["beta"])) {
            beta.add(math::pchip_flat(&kx, &ky, e), want, &|| {
                format!("{kx:?} {ky:?} E {e}")
            });
        }
    }
}

#[test]
fn penalty_beta() {
    let m = fixture();
    let mut gap = Gap::new("penalty_beta", TOL);
    for r in rows(&m, "penalty_beta") {
        let (e, c) = (f(&r["E"]), r["cadence"].as_str().expect("cadence"));
        gap.add(math::penalty_beta(e, cadence(c)), f(&r["beta"]), &|| {
            format!("E {e} {c}")
        });
    }
}

#[test]
fn blunder_penalty() {
    let m = fixture();
    let mut lq = Gap::new("blunder_penalty logp", TOL);
    let mut beta = Gap::new("blunder_penalty beta", TOL);
    for (k, r) in rows(&m, "blunder_penalty").iter().enumerate() {
        let legal = strs(&r["legal"]);
        let logp: Vec<f32> = fs(&r["logp"]).into_iter().map(|v| v as f32).collect();
        let pairs = r["values"].as_array().expect("values");
        let values: Vec<i32> = legal
            .iter()
            .filter_map(|u| pairs.iter().find(|p| p[0] == u.as_str()))
            .map(|p| p[1].as_i64().expect("cp") as i32)
            .collect();
        assert!(
            values.is_empty() || values.len() == legal.len(),
            "case {k}: values"
        );
        let (e, c) = (f(&r["E"]), cadence(r["cadence"].as_str().expect("cadence")));
        let (got, b) = math::blunder_penalty(&logp, &values, e, c);
        beta.add(b, f(&r["beta"]), &|| format!("case {k}"));
        for (j, (g, w)) in got.iter().zip(fs(&r["lq"])).enumerate() {
            lq.add(f64::from(*g), w, &|| format!("case {k} move {j}"));
        }
    }
}

#[test]
fn y60() {
    let m = fixture();
    let rules = &m["y60_rules"];
    let mut share = Gap::new("y60_share", TOL);
    for r in rows(&m, "y60_share") {
        let rule = rule_of(&rules[r["rule"].as_str().expect("rule")]);
        let (v, ec, eo) = (f(&r["v_m"]), f(&r["E_child"]), f(&r["E_opp"]));
        share.add(math::y60_share(v, ec, eo, &rule), f(&r["s"]), &|| {
            format!("{r}")
        });
    }
    let mut correct = Gap::new("y60_correct", TOL);
    for r in rows(&m, "y60_correct") {
        let rule = rule_of(&rules[r["rule"].as_str().expect("rule")]);
        let c = fs(&r["c"]);
        let got = math::y60_correct(
            [c[0], c[1], c[2]],
            f(&r["v_m"]),
            f(&r["E_child"]),
            f(&r["E_opp"]),
            &rule,
            f(&r["scale"]),
        );
        for (g, w) in got.into_iter().zip(fs(&r["out"])) {
            correct.add(g, w, &|| format!("{r}"));
        }
    }
}

#[test]
fn display_formulas() {
    let m = fixture();
    for r in rows(&m, "q_to_cp") {
        assert_eq!(
            Some(math::q_to_cp(f(&r["q"]))),
            r["cp"].as_i64(),
            "q_to_cp {r}"
        );
    }
    for r in rows(&m, "round") {
        assert_eq!(
            Some(math::round_half_even(f(&r["x"]))),
            r["r"].as_i64(),
            "round {r}"
        );
    }
    let mut gap = Gap::new("sf_pseudo_leela", TOL);
    for r in rows(&m, "sf_pseudo_leela") {
        let sf: Vec<(String, i32)> = r["sf"]
            .as_array()
            .expect("sf")
            .iter()
            .map(|p| {
                (
                    p[0].as_str().expect("move").to_string(),
                    p[1].as_i64().expect("cp") as i32,
                )
            })
            .collect();
        let (lee, root) = math::sf_pseudo_leela(&sf);
        let want = r["lee"].as_array().expect("lee");
        assert_eq!(lee.len(), want.len());
        for ((u, (n, wl, d, q)), w) in lee.iter().zip(want) {
            assert_eq!(w[0], u.as_str());
            assert_eq!(w[1][0].as_u64(), Some(u64::from(*n)));
            for (g, x) in [*wl, *d, *q].into_iter().zip(fs(&w[1]).into_iter().skip(1)) {
                gap.add(g, x, &|| format!("{r}"));
            }
        }
        match (root, r["root"].as_array()) {
            (Some((q, d)), Some(w)) => {
                gap.add(q, f(&w[0]), &|| format!("root {r}"));
                gap.add(d, f(&w[1]), &|| format!("root {r}"));
            }
            (None, None) => {}
            (got, _) => panic!("root {got:?} for {r}"),
        }
    }
}

#[test]
fn child_set_and_top_moves() {
    let m = fixture();
    for (k, r) in rows(&m["child_set"], "cases").iter().enumerate() {
        let legal = strs(&r["legal"]);
        let logp: Vec<f32> = fs(&r["logp"]).into_iter().map(|v| v as f32).collect();
        let extra = strs(&r["extra"]);
        let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
        assert_eq!(
            search::child_set(&legal, &logp, &extra),
            strs(&r["child_set"]),
            "child_set case {k}"
        );
        assert_eq!(
            search::top_moves(&legal, &logp, 3),
            strs(&r["top_moves"]),
            "top_moves case {k}"
        );
    }
}

#[test]
fn v2_candidates() {
    let m = fixture();
    for (k, r) in rows(&m, "v2_candidates").iter().enumerate() {
        let base: Vec<(String, i32)> = r["base"]
            .as_array()
            .expect("base")
            .iter()
            .map(|p| {
                (
                    p[0].as_str().expect("move").to_string(),
                    p[1].as_i64().expect("cp") as i32,
                )
            })
            .collect();
        assert_eq!(
            search::v2_candidates(&strs(&r["top3"]), &base),
            strs(&r["candidates"]),
            "case {k}"
        );
    }
}

#[test]
fn time_budget() {
    let m = fixture();
    let mut gap = Gap::new("time_budget", TOL);
    for r in rows(&m, "time_budget") {
        let line = format!("go {}", r["go"].as_str().expect("go"));
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let turn = if r["turn"] == "w" {
            Color::White
        } else {
            Color::Black
        };
        match (search::time_budget(&tokens, turn), &r["budget"]) {
            (Ok(None), Value::Null) => {}
            (Ok(Some(b)), w) if w.is_number() => gap.add(b, f(w), &|| line.clone()),
            (Err(_), Value::String(s)) if s.starts_with("error") => {}
            (got, want) => panic!("{line} ({turn:?}): {got:?}, the reference {want}"),
        }
        let clock = search::go_clock(&tokens, turn).map(|(a, b)| vec![a, b]);
        let want_clock = r["clock"].as_array().map(|_| fs(&r["clock"]));
        assert_eq!(clock, want_clock, "go_clock {line} {turn:?}");
        assert_eq!(
            search::go_inc(&tokens, turn),
            r["inc"].as_f64(),
            "go_inc {line} {turn:?}"
        );
    }
}

#[test]
fn deepen_blend() {
    let m = fixture();
    let mut gap = Gap::new("deepen", TOL);
    for (k, r) in rows(&m, "deepen").iter().enumerate() {
        let fen = r["fen"].as_str().expect("fen");
        let position = Position::from_fen(fen).expect("fen");
        let pairs = |v: &Value| -> Vec<(String, (f64, f64))> {
            v.as_object()
                .expect("object")
                .iter()
                .filter(|(_, x)| !x.is_null())
                .map(|(u, x)| (u.clone(), (f(&x[0]), f(&x[1]))))
                .collect()
        };
        let dist: Vec<(String, f64)> = r["dist"]
            .as_array()
            .expect("dist")
            .iter()
            .map(|p| (p[0].as_str().expect("move").to_string(), f(&p[1])))
            .collect();
        let views = pairs(&r["views"]);
        let nested = pairs(&r["nested"]);
        let raw: Vec<(String, Y60Raw)> = r["raw"]
            .as_object()
            .expect("raw")
            .iter()
            .map(|(u, x)| {
                let w = fs(&x[0]);
                let y = Y60Raw {
                    wdl: [w[0], w[1], w[2]],
                    value: x[1].as_f64(),
                    e_child: f(&x[2]),
                    e_opp: f(&x[3]),
                };
                (u.clone(), y)
            })
            .collect();
        let rule = (r["y60"] == true).then_some(&math::Y60_CLASSICAL);
        let mut evaluate = |u: &str| {
            let mut c = Game::new(position.clone());
            c.push_uci(u).expect("legal");
            if c.is_game_over() {
                return ControlFlow::Continue(None);
            }
            ControlFlow::Continue(nested.iter().find(|(v, _)| v == u).map(|(_, e)| *e))
        };
        let got = search::deepen_blend(fen, &dist, &views, &raw, rule, &mut evaluate);
        let want_upd = pairs(&r["upd"]);
        match (got, r["root_eval"].as_array()) {
            (Some(d), Some(root)) => {
                assert_eq!(d.upd.len(), want_upd.len(), "case {k}: deepened moves");
                for (u, (wl, dr)) in &want_upd {
                    let (_, (gwl, gd)) = d
                        .upd
                        .iter()
                        .find(|(v, _)| v == u)
                        .unwrap_or_else(|| panic!("case {k}: {u} not deepened"));
                    gap.add(*gwl, *wl, &|| format!("case {k} {u}"));
                    gap.add(*gd, *dr, &|| format!("case {k} {u}"));
                }
                let (wl, dr) = d.eval();
                gap.add(wl, f(&root[0]), &|| format!("case {k} position"));
                gap.add(dr, f(&root[1]), &|| format!("case {k} position"));
            }
            (None, None) => {}
            (got, _) => panic!("case {k}: {got:?}, the reference {}", r["root_eval"]),
        }
    }
}
