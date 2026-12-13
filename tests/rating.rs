// SPDX-License-Identifier: AGPL-3.0-only

//! Ratings: parity with the reference conversions (`rating.json`) and
//! hand-checked cases of every branch of `toby_rating_convert` (v2) and
//! `toby_uci.side_ratings`.

use notichess_toby::board::Color;
use notichess_toby::encoding::{Cadence, Venue};
use notichess_toby::rating::{
    from_fide, side_ratings, strength, to_fide, venue, Platform, RatingError, RatingSource,
};
use serde_json::Value;
use std::path::PathBuf;

/// `rating.json` of the committed subset and of `$TOBY_FIXTURES`.
fn rating_files() -> Vec<Value> {
    let require = std::env::var("TOBY_REQUIRE_FIXTURES").as_deref() == Ok("1");
    let mut roots = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")];
    match std::env::var_os("TOBY_FIXTURES") {
        Some(dir) => roots.push(dir.into()),
        None if require => panic!("TOBY_FIXTURES is not set"),
        None => eprintln!("skipped: TOBY_FIXTURES not set, full rating.json not checked"),
    }
    let mut out = Vec::new();
    for (i, root) in roots.iter().enumerate() {
        let path = root.join("rating.json");
        match std::fs::read_to_string(&path) {
            Ok(text) => out.push(
                serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
            ),
            Err(_) if i > 0 && require => panic!("no {}", path.display()),
            Err(_) => eprintln!("skipped: no {}", path.display()),
        }
    }
    out
}

fn f(v: &Value) -> f64 {
    v.as_f64().expect("number")
}

fn s(v: &Value) -> &str {
    v.as_str().expect("string")
}

fn source(v: &Value) -> RatingSource {
    RatingSource::from_name(s(v)).unwrap_or_else(|| panic!("source {v}"))
}

/// `golden.rating_fixtures`: `strength_E` per source and rating, and
/// `side_ratings` (E, the opponent's E or null, the venue) per option set.
#[test]
fn parity_with_the_reference_conversions() {
    let mut n = 0;
    for file in rating_files() {
        for x in file["to_fide"].as_array().into_iter().flatten() {
            assert_eq!(
                strength(f(&x["rating"]), source(&x["source"])),
                Ok(f(&x["E"])),
                "strength_E {x}"
            );
            n += 1;
        }
        for x in file["side_ratings"].as_array().into_iter().flatten() {
            let turn = if s(&x["turn"]) == "w" {
                Color::White
            } else {
                Color::Black
            };
            let white = x["white"].as_u64().expect("white") as u32;
            let black = x["black"].as_u64().expect("black") as u32;
            let src = source(&x["source"]);
            let got = side_ratings(white, black, src, turn);
            assert_eq!(got, (f(&x["E"]), x["Eo"].as_f64()), "side_ratings {x}");
            let cadence = match s(&x["time_control"]) {
                "Classical" => Cadence::Classical,
                "Rapid" => Cadence::Rapid,
                "Blitz" => Cadence::Blitz,
                other => panic!("time control {other}"),
            };
            let want = if s(&x["venue"]) == "online" {
                Venue::Online
            } else {
                Venue::Otb
            };
            assert_eq!(venue(src, cadence), want, "venue {x}");
            n += 1;
        }
    }
    eprintln!("rating parity: {n} cases");
}

#[test]
fn lichess_table_branches() {
    let li = |r: f64, c| to_fide(r, Platform::Lichess, c).expect("table");
    // On a table point, between two points, above, below the lowest FIDE point.
    assert_eq!(li(2610.0, Cadence::Blitz), 2400.0);
    assert_eq!(li(1800.0, Cadence::Blitz), 1760.0 + (20.0 / 35.0) * 15.0);
    assert_eq!(li(2800.0, Cadence::Blitz), 2485.0 + (40.0 / 70.0) * 55.0);
    assert_eq!(li(1400.0, Cadence::Blitz), 1570.0);
    assert_eq!(li(1730.0, Cadence::Classical), 1660.0);
    assert_eq!(li(1700.0, Cadence::Classical), 1630.0);
    assert_eq!(
        from_fide(1500.0, Platform::Lichess, Cadence::Rapid),
        Ok(1520.0)
    );
    assert_eq!(
        from_fide(2400.0, Platform::Lichess, Cadence::Blitz),
        Ok(2610.0)
    );
}

#[test]
fn chess_com_table_branches() {
    let cc = |r: f64| to_fide(r, Platform::ChessCom, Cadence::Blitz).expect("table");
    assert_eq!(cc(1100.0), 1660.0);
    assert_eq!(cc(2000.0), 1965.0);
    // Below its lowest FIDE point: Chess.com 1000 = USCF 1285 = Lichess 1425,
    // 65 points under Lichess's lowest FIDE point 1490 (FIDE 1660).
    assert_eq!(cc(1000.0), 1595.0);
    assert_eq!(
        from_fide(1595.0, Platform::ChessCom, Cadence::Blitz),
        Ok(1000.0)
    );
    assert_eq!(
        to_fide(1500.0, Platform::ChessCom, Cadence::Classical),
        Err(RatingError::NoTable)
    );
    assert_eq!(
        from_fide(1500.0, Platform::ChessCom, Cadence::Classical),
        Err(RatingError::NoTable)
    );
    assert_eq!(
        to_fide(1234.0, Platform::Fide, Cadence::Classical),
        Ok(1234.0)
    );
}

#[test]
fn nan_is_an_error_not_a_panic() {
    for p in [Platform::Fide, Platform::ChessCom, Platform::Lichess] {
        for c in [Cadence::Blitz, Cadence::Rapid] {
            assert_eq!(to_fide(f64::NAN, p, c), Err(RatingError::NotANumber));
            assert_eq!(from_fide(f64::NAN, p, c), Err(RatingError::NotANumber));
        }
    }
    for source in RatingSource::ALL {
        assert_eq!(strength(f64::NAN, source), Err(RatingError::NotANumber));
    }
    // Infinities go through the end segments, as in the reference.
    assert_eq!(
        to_fide(f64::INFINITY, Platform::Lichess, Cadence::Blitz),
        Ok(f64::INFINITY)
    );
    assert_eq!(
        to_fide(f64::NEG_INFINITY, Platform::ChessCom, Cadence::Blitz),
        Ok(f64::NEG_INFINITY)
    );
    assert_eq!(
        side_ratings(u32::MAX, 1, RatingSource::LichessBlitz, Color::Black).0,
        1660.0 - (1490.0 - 1.0)
    );
}

#[test]
fn from_fide_inverts_to_fide() {
    for (p, c) in [
        (Platform::Lichess, Cadence::Blitz),
        (Platform::Lichess, Cadence::Bullet),
        (Platform::Lichess, Cadence::Rapid),
        (Platform::Lichess, Cadence::Classical),
        (Platform::ChessCom, Cadence::Blitz),
        (Platform::ChessCom, Cadence::Bullet),
        (Platform::ChessCom, Cadence::Rapid),
    ] {
        let mut r = 300.0;
        while r < 3400.0 {
            let back = from_fide(to_fide(r, p, c).expect("table"), p, c).expect("table");
            assert!((back - r).abs() < 1e-9, "{p:?} {c:?} {r}: {back}");
            r += 7.0;
        }
    }
}

#[test]
fn sources_and_side_ratings() {
    for source in RatingSource::ALL {
        assert_eq!(RatingSource::from_name(source.name()), Some(source));
    }
    assert_eq!(RatingSource::from_name("Lichess rapide"), None);
    assert_eq!(strength(1800.0, RatingSource::Fide), Ok(1800.0));
    assert_eq!(
        strength(1800.0, RatingSource::LichessBlitz),
        Ok(1760.0 + (20.0 / 35.0) * 15.0)
    );

    let fide = RatingSource::Fide;
    assert_eq!(side_ratings(0, 0, fide, Color::White), (2000.0, None));
    assert_eq!(
        side_ratings(1800, 0, fide, Color::Black),
        (1800.0, None),
        "one rating: both sides"
    );
    assert_eq!(side_ratings(0, 1700, fide, Color::White), (1700.0, None));
    assert_eq!(
        side_ratings(2400, 1500, fide, Color::White),
        (2400.0, Some(1900.0)),
        "kept within 500"
    );
    assert_eq!(
        side_ratings(2400, 1500, fide, Color::Black),
        (1500.0, Some(2000.0))
    );
    assert_eq!(
        side_ratings(2100, 1900, fide, Color::White),
        (2100.0, Some(1900.0))
    );
    let (e, eo) = side_ratings(2610, 1800, RatingSource::LichessBlitz, Color::White);
    assert_eq!((e, eo), (2400.0, Some(1900.0)));
}

#[test]
fn venue_rule() {
    assert_eq!(venue(RatingSource::Fide, Cadence::Blitz), Venue::Otb);
    assert_eq!(
        venue(RatingSource::LichessBlitz, Cadence::Blitz),
        Venue::Online
    );
    assert_eq!(
        venue(RatingSource::ChessComRapid, Cadence::Rapid),
        Venue::Online
    );
    assert_eq!(
        venue(RatingSource::LichessClassical, Cadence::Classical),
        Venue::Otb
    );
}
