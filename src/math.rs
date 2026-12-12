// SPDX-License-Identifier: AGPL-3.0-only

//! Expected score, PCHIP, blunder penalty, Y60 correction, display formulas (lot 5).
//!
//! Ports of `toby2.expected_score`, `_pchip_slopes`, `pchip_flat`,
//! `penalty_beta`, `blunder_penalty` and of `toby_uci.y60_share`,
//! `y60_correct`, `q_to_cp`, `_sf_pseudo_leela`, in f64 with the reference's
//! order of operations (docs/CONTRACT.md: 1e-12 against `math.json`). The
//! fields of the product file the Standard engine reads (`toby2_standard.json`)
//! are the constants below.

use crate::encoding::Cadence;

/// `product` of the product file.
pub const PRODUCT: &str = "Toby 2 Standard";
/// First 16 hex digits of the product file's sha256 (`config_sha256` of the path line).
pub const CONFIG_SHA256: &str = "395670f85615c0f6";

/// `blunder_penalty.classical.knots_E`.
pub const PENALTY_KNOTS_E: [f64; 5] = [1550.0, 1850.0, 2125.0, 2400.0, 2650.0];
/// `blunder_penalty.classical.knots_beta`.
pub const PENALTY_KNOTS_BETA: [f64; 5] = [
    0.007242599990197978,
    0.012731208537117605,
    0.012731208537442229,
    0.019700399271486174,
    0.058733091254022776,
];
/// `blunder_penalty` `l0` (absent from the product file: the reference's default).
pub const PENALTY_L0: f64 = 0.0;

/// Values beyond this (in absolute value) are mates and are not capped.
const MATE_THRESHOLD: f64 = 9000.0;
/// Cap of the other values, in centipawns.
const CP_CAP: f64 = 2000.0;
/// `expected_score`: `k = R * ES_SLOPE + ES_INTERCEPT`.
pub const ES_SLOPE: f64 = -0.00000274;
pub const ES_INTERCEPT: f64 = 0.00048;
/// Y60: the share is kept within this of 0 and 1 before its logit.
const Y60_SHARE_EPS: f64 = 1e-6;
/// Y60: probabilities are floored at this before their log.
const Y60_LOG_FLOOR: f64 = 1e-9;
/// Y60: below this logit the blend weight is 0 (no exp overflow).
const Y60_Z_MIN: f64 = -700.0;
/// `q_to_cp`: `cp = Q_SCALE * tan(Q_ANGLE * q)`, q within ±`Q_CLAMP`.
const Q_SCALE: f64 = 111.714640912;
const Q_ANGLE: f64 = 1.5620688421;
const Q_CLAMP: f64 = 0.99;
/// `_sf_pseudo_leela`: q within ±`LEE_CLAMP`; every move counts as visited `LEE_VISITS` times.
const LEE_CLAMP: f64 = 0.999;
const LEE_VISITS: u32 = 100;
/// numpy's `PW_BLOCKSIZE` (pairwise summation).
const PW_BLOCKSIZE: usize = 128;

/// `toby2.expected_score`: expected score (0-100) of a value `x` (centipawns,
/// mover's view; mates ±10000 uncapped, others capped at ±2000) at rating `r`.
pub fn expected_score(r: f64, x: f64) -> f64 {
    let x = if x.abs() < MATE_THRESHOLD {
        (-CP_CAP).max(CP_CAP.min(x))
    } else {
        x
    };
    100.0 * (0.5 + 0.5 * (2.0 / (1.0 + ((r * ES_SLOPE + ES_INTERCEPT) * x).exp()) - 1.0))
}

/// `np.sign` as the reference compares it (0 for 0).
fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// `toby2._pchip_slopes`: node derivatives of the monotone cubic Hermite
/// interpolant (Fritsch-Carlson, scipy's `PchipInterpolator` rule). At least
/// two knots, strictly increasing.
pub fn pchip_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let m: Vec<f64> = y
        .windows(2)
        .zip(&h)
        .map(|(w, hk)| (w[1] - w[0]) / hk)
        .collect();
    let mut d = vec![0.0; n];
    if n == 2 {
        d.fill(m[0]);
        return d;
    }
    for (k, dk) in d.iter_mut().enumerate().take(n - 1).skip(1) {
        if m[k - 1] * m[k] > 0.0 {
            let w1 = 2.0 * h[k] + h[k - 1];
            let w2 = h[k] + 2.0 * h[k - 1];
            *dk = (w1 + w2) / (w1 / m[k - 1] + w2 / m[k]);
        }
    }
    let ends = [
        (0, h[0], h[1], m[0], m[1]),
        (n - 1, h[n - 2], h[n - 3], m[n - 2], m[n - 3]),
    ];
    for (k, h0, h1, m0, m1) in ends {
        let mut e = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
        if sign(e) != sign(m0) {
            e = 0.0;
        } else if sign(m0) != sign(m1) && e.abs() > (3.0 * m0).abs() {
            e = 3.0 * m0;
        }
        d[k] = e;
    }
    d
}

/// `toby2.pchip_flat`: the monotone PCHIP through the knots at `e`, flat
/// beyond the first and the last knot, at least 0.
pub fn pchip_flat(kx: &[f64], ky: &[f64], e: f64) -> f64 {
    let n = kx.len();
    let e = e.max(kx[0]).min(kx[n - 1]);
    // np.searchsorted(x, e, side="right") - 1, kept within the last interval.
    let k = kx.partition_point(|&v| v <= e).saturating_sub(1).min(n - 2);
    let d = pchip_slopes(kx, ky);
    let h = kx[k + 1] - kx[k];
    let t = (e - kx[k]) / h;
    // Python's `t ** 3` is C's pow: powf, not repeated products.
    let (t2, t3) = (t.powf(2.0), t.powf(3.0));
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    0.0f64.max(h00 * ky[k] + h10 * h * d[k] + h01 * ky[k + 1] + h11 * h * d[k + 1])
}

/// `toby2.penalty_beta` with the product's `blunder_penalty`: the knots
/// (form `knots`, g = 1) in classical, no penalty in the other cadences.
pub fn penalty_beta(e: f64, cadence: Cadence) -> f64 {
    match cadence {
        Cadence::Classical => pchip_flat(&PENALTY_KNOTS_E, &PENALTY_KNOTS_BETA, e),
        Cadence::Rapid | Cadence::Blitz | Cadence::Bullet => 0.0,
    }
}

/// numpy's `ndarray.sum` of a contiguous f64 array (`pairwise_sum`): the
/// additions in numpy's order, so the result is numpy's to the bit.
pub fn numpy_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |acc, &v| acc + v);
    }
    if n <= PW_BLOCKSIZE {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for (j, rj) in r.iter_mut().enumerate() {
                *rj += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[i..] {
            res += v;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    numpy_sum(&a[..n2]) + numpy_sum(&a[n2..])
}

/// `toby2.blunder_penalty`: `log p'(m) = log p(m) - beta * max(0, ES(best) -
/// ES(m) - l0)`, renormalised, in f64 and back to f32. `values`: centipawns
/// of the moves of `logp`, in its order, or empty (no values). Returns the
/// new log-probabilities and beta; beta 0 or no values: `logp` unchanged and 0.
pub fn blunder_penalty(logp: &[f32], values: &[i32], e: f64, cadence: Cadence) -> (Vec<f32>, f64) {
    let beta = penalty_beta(e, cadence);
    if beta <= 0.0 || values.is_empty() {
        return (logp.to_vec(), 0.0);
    }
    let es: Vec<f64> = values
        .iter()
        .map(|&v| expected_score(e, f64::from(v)))
        .collect();
    let es_max = es.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lq: Vec<f64> = logp
        .iter()
        .zip(&es)
        .map(|(&lp, &s)| f64::from(lp) - beta * 0.0f64.max(es_max - s - PENALTY_L0))
        .collect();
    let lq_max = lq.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    lq.iter_mut().for_each(|v| *v -= lq_max);
    let exps: Vec<f64> = lq.iter().map(|v| v.exp()).collect();
    let log_total = numpy_sum(&exps).ln();
    (lq.iter().map(|v| (v - log_total) as f32).collect(), beta)
}

/// Form of a `wdl_correction` rule (`toby_uci.Y60_FORMS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Y60Form {
    /// `sf_blend_gap`: the share from the value and both ratings.
    BlendGap,
    /// `sf_blend`: the share from the value alone (the earlier Y60).
    Blend,
}

/// A `wdl_correction` rule (`a`, `b`, `c` are read by `BlendGap` only).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Y60Rule {
    pub form: Y60Form,
    pub g0: f64,
    pub tau: f64,
    pub deepened_scale: f64,
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

/// `wdl_correction.classical` of the product file.
pub const Y60_CLASSICAL: Y60Rule = Y60Rule {
    form: Y60Form::BlendGap,
    g0: 50.0,
    tau: 10.0,
    deepened_scale: 0.5,
    a: 0.939728760231548,
    b: 1.46765035774734,
    c: -0.050492271493576324,
};

/// `toby_uci.y60_spec`: the product's rule for a cadence (classical only).
pub fn y60_rule(cadence: Cadence) -> Option<&'static Y60Rule> {
    (cadence == Cadence::Classical).then_some(&Y60_CLASSICAL)
}

/// `toby_uci.y60_share`: the root mover's share (0-1) from move m's root value
/// `v_m` (root mover's view); `e_child` is the child mover's strength.
pub fn y60_share(v_m: f64, e_child: f64, e_opp: f64, rule: &Y60Rule) -> f64 {
    let e = expected_score(e_child, -v_m) / 100.0;
    if rule.form == Y60Form::Blend {
        return 1.0 - e;
    }
    let e = e.clamp(Y60_SHARE_EPS, 1.0 - Y60_SHARE_EPS);
    let z = rule.a * (e / (1.0 - e)).ln() + rule.b * (e_child - e_opp) / 400.0 + rule.c;
    1.0 - 1.0 / (1.0 + (-z).exp())
}

/// `toby_uci.y60_correct`: the root mover's (W, D, L) `c` blended with the
/// Stockfish W/D/L of the move's value `v_m`; `e_child` is the root's
/// opponent, `e_opp` the root mover; `scale` 1, or `deepened_scale` for a
/// deepened move's view.
pub fn y60_correct(
    c: [f64; 3],
    v_m: f64,
    e_child: f64,
    e_opp: f64,
    rule: &Y60Rule,
    scale: f64,
) -> [f64; 3] {
    let [w, d, _] = c;
    let s = y60_share(v_m, e_child, e_opp, rule);
    let dd = d.min(2.0 * s.min(1.0 - s));
    let sf = [s - dd / 2.0, dd, 1.0 - s - dd / 2.0];
    let gap = (100.0 * (w + d / 2.0) - 100.0 * (sf[0] + sf[1] / 2.0)).abs();
    let z = (gap - rule.g0) / rule.tau;
    let v = scale
        * if z > Y60_Z_MIN {
            1.0 / (1.0 + (-z).exp())
        } else {
            0.0
        };
    let lg: [f64; 3] = std::array::from_fn(|k| {
        (1.0 - v) * c[k].max(Y60_LOG_FLOOR).ln() + v * sf[k].max(Y60_LOG_FLOOR).ln()
    });
    let m = lg.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e = lg.map(|x| (x - m).exp());
    let t = e[0] + e[1] + e[2];
    e.map(|x| x / t)
}

/// Python's `round(x)` on a float: the nearest integer, ties to even.
pub fn round_half_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// `toby_uci.q_to_cp`: a Leela-style Q (W - L) as centipawns.
pub fn q_to_cp(q: f64) -> i64 {
    round_half_even(Q_SCALE * (Q_ANGLE * (-Q_CLAMP).max(Q_CLAMP.min(q))).tan())
}

/// One move of `sf_pseudo_leela`: (visits, WL, D, Q).
pub type PseudoLeela = (u32, f64, f64, f64);
/// The moves of `sf_pseudo_leela`, in Stockfish's order.
pub type PseudoLeelaMoves = Vec<(String, PseudoLeela)>;

/// `toby_uci._sf_pseudo_leela`: Stockfish values as Leela-like numbers per
/// move, and the root (Q, D) of the best move (first maximum), None without
/// moves.
pub fn sf_pseudo_leela(values: &[(String, i32)]) -> (PseudoLeelaMoves, Option<(f64, f64)>) {
    let lee: PseudoLeelaMoves = values
        .iter()
        .map(|(u, cp)| {
            let q = (-LEE_CLAMP).max(LEE_CLAMP.min((f64::from(*cp) / Q_SCALE).atan() / Q_ANGLE));
            (u.clone(), (LEE_VISITS, q, 0.0, q))
        })
        .collect();
    let mut root: Option<(f64, f64)> = None;
    for (_, (_, _, d, q)) in &lee {
        if root.is_none_or(|(best, _)| *q > best) {
            root = Some((*q, *d));
        }
    }
    (lee, root)
}
