// SPDX-License-Identifier: AGPL-3.0-only

//! ChessGoals rating conversions and side_ratings (lot 2).
//!
//! Port of `toby_rating_convert.py` (conversion v2, the engine's default) and
//! of `toby_uci.strength_E`, `side_ratings`, `venue`. Data: ChessGoals,
//! "Rating Comparison" (https://chessgoals.com/rating-comparison/), copied by
//! the reference. Every operation is the reference's, in f64, in its order.

use crate::board::Color;
use crate::encoding::{Cadence, Venue};

/// Table 1: Chess.com blitz, bullet, rapid, USCF, FIDE (0 = no FIDE data).
const CC: [[i32; 5]; 35] = [
    [500, 550, 815, 925, 0],
    [600, 615, 905, 1000, 0],
    [700, 685, 995, 1075, 0],
    [800, 760, 1085, 1150, 0],
    [900, 840, 1170, 1220, 0],
    [1000, 920, 1255, 1285, 0],
    [1100, 1010, 1340, 1350, 1660],
    [1150, 1055, 1380, 1385, 1665],
    [1200, 1100, 1420, 1415, 1670],
    [1250, 1145, 1460, 1445, 1675],
    [1300, 1195, 1500, 1475, 1685],
    [1350, 1240, 1540, 1510, 1700],
    [1400, 1290, 1580, 1540, 1710],
    [1450, 1340, 1620, 1570, 1725],
    [1500, 1385, 1655, 1600, 1740],
    [1550, 1435, 1690, 1630, 1760],
    [1600, 1485, 1730, 1655, 1780],
    [1650, 1540, 1765, 1685, 1800],
    [1700, 1590, 1800, 1715, 1820],
    [1750, 1640, 1835, 1745, 1840],
    [1800, 1690, 1870, 1775, 1865],
    [1850, 1745, 1900, 1805, 1890],
    [1900, 1795, 1935, 1835, 1915],
    [1950, 1850, 1965, 1860, 1940],
    [2000, 1900, 1995, 1890, 1965],
    [2100, 2005, 2055, 1950, 2020],
    [2200, 2110, 2110, 2010, 2075],
    [2300, 2215, 2165, 2070, 2135],
    [2400, 2320, 2215, 2130, 2190],
    [2500, 2425, 2260, 2195, 2245],
    [2600, 2530, 2300, 2255, 2300],
    [2700, 2630, 2340, 2325, 2350],
    [2800, 2725, 2375, 2390, 2400],
    [2900, 2825, 2405, 2460, 2445],
    [3000, 2915, 2430, 2535, 2485],
];
const CC_USCF: usize = 3;

/// Table 3: Lichess blitz, bullet, rapid, classical, USCF, FIDE (0 = none).
const LI: [[i32; 6]; 35] = [
    [1090, 1060, 1290, 1505, 925, 0],
    [1160, 1120, 1360, 1540, 1000, 0],
    [1225, 1180, 1425, 1575, 1075, 0],
    [1290, 1240, 1490, 1610, 1150, 0],
    [1360, 1305, 1555, 1650, 1220, 0],
    [1425, 1375, 1615, 1690, 1285, 0],
    [1490, 1445, 1680, 1730, 1350, 1660],
    [1525, 1480, 1710, 1750, 1385, 1665],
    [1555, 1515, 1740, 1770, 1415, 1670],
    [1590, 1550, 1765, 1795, 1445, 1675],
    [1620, 1585, 1795, 1815, 1475, 1685],
    [1655, 1625, 1825, 1835, 1510, 1700],
    [1685, 1660, 1850, 1860, 1540, 1710],
    [1720, 1700, 1880, 1880, 1570, 1725],
    [1755, 1735, 1905, 1900, 1600, 1740],
    [1785, 1775, 1935, 1925, 1630, 1760],
    [1820, 1815, 1960, 1945, 1655, 1780],
    [1850, 1855, 1990, 1970, 1685, 1800],
    [1885, 1890, 2015, 1990, 1715, 1820],
    [1915, 1930, 2040, 2015, 1745, 1840],
    [1950, 1970, 2065, 2035, 1775, 1865],
    [1980, 2010, 2090, 2055, 1805, 1890],
    [2015, 2050, 2115, 2080, 1835, 1915],
    [2045, 2095, 2140, 2100, 1860, 1940],
    [2080, 2135, 2165, 2120, 1890, 1965],
    [2145, 2215, 2215, 2165, 1950, 2020],
    [2210, 2300, 2260, 2205, 2010, 2075],
    [2275, 2380, 2310, 2245, 2070, 2135],
    [2340, 2465, 2355, 2280, 2130, 2190],
    [2410, 2550, 2400, 2320, 2195, 2245],
    [2475, 2635, 2445, 2350, 2255, 2300],
    [2540, 2715, 2490, 2385, 2325, 2350],
    [2610, 2800, 2530, 2415, 2390, 2400],
    [2675, 2885, 2575, 2440, 2460, 2445],
    [2745, 2970, 2615, 2465, 2535, 2485],
];
const LI_USCF: usize = 4;

/// `toby_uci.DEFAULT_RATING`: both sides when no rating is set.
pub const DEFAULT_RATING: u32 = 2000;
/// `toby_uci.MAX_ELO_GAP`: the opponent's strength is kept within this of E.
pub const MAX_ELO_GAP: f64 = 500.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    Fide,
    ChessCom,
    Lichess,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RatingError {
    /// Chess.com has no classical table (the reference raises).
    NoTable,
    /// A NaN rating: the reference raises (its UCI loop catches it).
    NotANumber,
}

impl std::fmt::Display for RatingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RatingError::NoTable => "no conversion table for this platform and time control",
            RatingError::NotANumber => "the rating is not a number",
        })
    }
}

impl std::error::Error for RatingError {}

/// Points of a piecewise-linear map, sorted as the reference sorts them.
struct Curve {
    xs: Vec<f64>,
    ys: Vec<f64>,
}

impl Curve {
    fn new(mut points: Vec<(i32, i32)>) -> Curve {
        points.sort_unstable();
        Curve {
            xs: points.iter().map(|p| f64::from(p.0)).collect(),
            ys: points.iter().map(|p| f64::from(p.1)).collect(),
        }
    }

    fn inverse(&self) -> Curve {
        Curve {
            xs: self.ys.clone(),
            ys: self.xs.clone(),
        }
    }
}

/// `_pairs`: rating column to FIDE, rows with FIDE data.
fn fide_curve<const N: usize>(table: &[[i32; N]], col: usize) -> Curve {
    Curve::new(
        table
            .iter()
            .filter(|r| r[N - 1] != 0)
            .map(|r| (r[col], r[N - 1]))
            .collect(),
    )
}

/// `_us_pairs`: rating column to USCF, every row.
fn uscf_curve<const N: usize>(table: &[[i32; N]], col: usize, uscf: usize) -> Curve {
    Curve::new(table.iter().map(|r| (r[col], r[uscf])).collect())
}

/// `_interp`: linear between the points, the end segments' slopes outside.
fn interp(x: f64, c: &Curve) -> f64 {
    let (xs, ys) = (&c.xs, &c.ys);
    let n = xs.len();
    let (k, base) = if x <= xs[0] {
        (1, 0)
    } else if x >= xs[n - 1] {
        (n - 1, n - 1)
    } else {
        let k = xs.partition_point(|&v| v <= x);
        (k, k - 1)
    };
    let s = (ys[k] - ys[k - 1]) / (xs[k] - xs[k - 1]);
    ys[base] + s * (x - xs[base])
}

/// `_lin`: `interp`, slope 1 below the lowest point.
fn lin(x: f64, c: &Curve) -> f64 {
    if x < c.xs[0] {
        return c.ys[0] - (c.xs[0] - x);
    }
    interp(x, c)
}

/// `_lin_inv`: the exact inverse of `lin`.
fn lin_inv(y: f64, c: &Curve) -> f64 {
    lin(y, &c.inverse())
}

/// A rating scale: FIDE, or the column of a platform's table.
#[derive(Clone, Copy)]
enum Scale {
    Fide,
    ChessCom(usize),
    Lichess(usize),
}

fn scale(platform: Platform, cadence: Cadence) -> Result<Scale, RatingError> {
    let col = match cadence {
        Cadence::Blitz => 0,
        Cadence::Bullet => 1,
        Cadence::Rapid => 2,
        Cadence::Classical => 3,
    };
    Ok(match platform {
        Platform::Fide => Scale::Fide,
        Platform::ChessCom if col == 3 => return Err(RatingError::NoTable),
        Platform::ChessCom => Scale::ChessCom(col),
        Platform::Lichess => Scale::Lichess(col),
    })
}

/// A NaN would index the tables out of bounds (`interp`).
fn check(x: f64) -> Result<f64, RatingError> {
    if x.is_nan() {
        Err(RatingError::NotANumber)
    } else {
        Ok(x)
    }
}

/// `_cc_to_li`: Chess.com to Lichess through their shared USCF column.
fn cc_to_li(r: f64, col: usize) -> f64 {
    lin_inv(
        lin(r, &uscf_curve(&CC, col, CC_USCF)),
        &uscf_curve(&LI, col, LI_USCF),
    )
}

fn li_to_cc(r: f64, col: usize) -> f64 {
    lin_inv(
        lin(r, &uscf_curve(&LI, col, LI_USCF)),
        &uscf_curve(&CC, col, CC_USCF),
    )
}

/// `to_fide` on a rating that is not NaN.
fn scale_to_fide(rating: f64, scale: Scale) -> f64 {
    match scale {
        Scale::Fide => rating,
        Scale::ChessCom(col) => {
            let c = fide_curve(&CC, col);
            if rating >= c.xs[0] {
                interp(rating, &c)
            } else {
                lin(cc_to_li(rating, col), &fide_curve(&LI, col))
            }
        }
        Scale::Lichess(col) => lin(rating, &fide_curve(&LI, col)),
    }
}

/// `from_fide` on a strength that is not NaN.
fn scale_from_fide(fide: f64, scale: Scale) -> f64 {
    match scale {
        Scale::Fide => fide,
        Scale::ChessCom(col) => {
            let c = fide_curve(&CC, col);
            if fide >= c.ys[0] {
                interp(fide, &c.inverse())
            } else {
                li_to_cc(lin_inv(fide, &fide_curve(&LI, col)), col)
            }
        }
        Scale::Lichess(col) => lin_inv(fide, &fide_curve(&LI, col)),
    }
}

/// `toby_rating_convert.to_fide`: FIDE equivalent of a rating. Lichess: the
/// table, one FIDE point per point below its lowest FIDE point. Chess.com:
/// the table down to its lowest FIDE point, below through the Lichess rating.
pub fn to_fide(rating: f64, platform: Platform, cadence: Cadence) -> Result<f64, RatingError> {
    Ok(scale_to_fide(check(rating)?, scale(platform, cadence)?))
}

/// `toby_rating_convert.from_fide`: the exact inverse of `to_fide`.
pub fn from_fide(fide: f64, platform: Platform, cadence: Cadence) -> Result<f64, RatingError> {
    Ok(scale_from_fide(check(fide)?, scale(platform, cadence)?))
}

/// The UCI option Rating Source (`toby_uci.SOURCES`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RatingSource {
    Fide,
    LichessClassical,
    LichessRapid,
    LichessBlitz,
    ChessComRapid,
    ChessComBlitz,
}

impl RatingSource {
    pub const ALL: [RatingSource; 6] = [
        RatingSource::Fide,
        RatingSource::LichessClassical,
        RatingSource::LichessRapid,
        RatingSource::LichessBlitz,
        RatingSource::ChessComRapid,
        RatingSource::ChessComBlitz,
    ];

    /// The option value, as the reference lists it.
    pub fn name(self) -> &'static str {
        match self {
            RatingSource::Fide => "FIDE",
            RatingSource::LichessClassical => "Lichess Classical",
            RatingSource::LichessRapid => "Lichess Rapid",
            RatingSource::LichessBlitz => "Lichess Blitz",
            RatingSource::ChessComRapid => "Chess.com Rapid",
            RatingSource::ChessComBlitz => "Chess.com Blitz",
        }
    }

    pub fn from_name(name: &str) -> Option<RatingSource> {
        RatingSource::ALL.into_iter().find(|s| s.name() == name)
    }

    /// Its scale; every source has a table (there is no Chess.com classical).
    fn scale(self) -> Scale {
        match self {
            RatingSource::Fide => Scale::Fide,
            RatingSource::LichessClassical => Scale::Lichess(3),
            RatingSource::LichessRapid => Scale::Lichess(2),
            RatingSource::LichessBlitz => Scale::Lichess(0),
            RatingSource::ChessComRapid => Scale::ChessCom(2),
            RatingSource::ChessComBlitz => Scale::ChessCom(0),
        }
    }
}

/// `toby_uci.strength_E`: FIDE-equivalent strength of a rating entered in
/// `source`.
pub fn strength(rating: f64, source: RatingSource) -> Result<f64, RatingError> {
    Ok(scale_to_fide(check(rating)?, source.scale()))
}

/// `toby_uci.side_ratings` without the Maia input: the White Rating and Black
/// Rating options (0 = not set) give E, the strength of the side to move, and
/// the opponent's strength kept within `MAX_ELO_GAP` of E when both ratings
/// are set. One rating set: both sides get it, None returned (Toby 2 then
/// uses E for both); none set: both get `DEFAULT_RATING`.
///
/// The reference reads the options as unbounded integers (`max(0,
/// int(float(v)))`): the caller saturates them to `u32::MAX`, which changes E
/// only for ratings above four billion.
pub fn side_ratings(
    white: u32,
    black: u32,
    source: RatingSource,
    turn: Color,
) -> (f64, Option<f64>) {
    let given = white > 0 && black > 0;
    let (rw, rb) = if given {
        (white, black)
    } else {
        let r = [white, black, DEFAULT_RATING]
            .into_iter()
            .find(|&r| r > 0)
            .unwrap_or(DEFAULT_RATING);
        (r, r)
    };
    let (mine, theirs) = match turn {
        Color::White => (rw, rb),
        Color::Black => (rb, rw),
    };
    // A u32 is never NaN: the conversion cannot fail.
    let e = scale_to_fide(f64::from(mine), source.scale());
    if !given {
        return (e, None);
    }
    let mut eo = scale_to_fide(f64::from(theirs), source.scale());
    if e - MAX_ELO_GAP > eo {
        eo = e - MAX_ELO_GAP;
    }
    if e + MAX_ELO_GAP < eo {
        eo = e + MAX_ELO_GAP;
    }
    (e, Some(eo))
}

/// `toby_uci.venue`: online for a platform rating outside Classical, else
/// over the board.
pub fn venue(source: RatingSource, cadence: Cadence) -> Venue {
    if source != RatingSource::Fide && cadence != Cadence::Classical {
        Venue::Online
    } else {
        Venue::Otb
    }
}
