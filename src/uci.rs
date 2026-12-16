// SPDX-License-Identifier: AGPL-3.0-only

//! UCI front end: options and aliases, commands, provisional block, batch.
//!
//! Port of `toby_uci.main`, `set_option`, `uci_options`, `_search` (the Toby 2
//! path), `_search_t2`, `_search_t2_answer`, `t2_provisional`,
//! `t2_fallback_answer` and the `toby level` / `toby batch` commands. The
//! search itself is `search.rs`, the lines of a block are `display.rs`; this
//! file reads stdin, keeps the options, runs each search on a thread of its
//! own (stdin is still read meanwhile: `stop`, a new `go`) and writes stdout.
//!
//! Not ported: Toby 1.0, Maia, lc0 (Accurate), the Windows detection of the
//! parent interface, job objects, the Nibbler scripts. `toby likelihood`
//! answers that it is unavailable, as the reference does without Toby 1.0.
//!
//! Folders never appear in a message: they end up in the interface's logs, and
//! a path holds the user's name ([`hide_paths`]).

use std::collections::HashSet;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::board::{Color, Game, Position};
use crate::display::{self, Block, Display, DisplayOptions, Shown};
use crate::dump::Json;
use crate::encoding::Cadence;
use crate::level::{self, LevelRequest, LevelService};
use crate::net::{Device, Net, NetError};
use crate::rating::{self, RatingSource};
use crate::search::{
    self, Answer, Engines, FallbackKind, Go, PositionEval, Searcher, Settings, VALUES_MIN_SECONDS,
};
use crate::stockfish::PASS1_NODES;

/// `toby_uci.VERSION`: the Toby this port answers like.
pub const TOBY_VERSION: &str = "2.0";
const AUTHOR: &str = "Toby © Yosha Iglesias, toby.tribychess.org";
/// `FIDE_LOWEST` and `CONVERSION_FLOOR` of the reference (strength text).
const FIDE_LOWEST: f64 = 1400.0;
const CONVERSION_FLOOR: f64 = 1660.0;
/// `toby_uci.T1_ANSWERS` without Toby 1.0.
const FALLBACK_NOTE: &str = "fallback answer below (no Toby 1.0 in this Toby)";
const LIKELIHOOD_UNAVAILABLE: &str =
    "Toby 1.0 is not shipped with this Toby (Maia-3 left out): use 'toby level'";
/// Silence before the heartbeat speaks (`heartbeat_loop`).
const HEARTBEAT_AFTER: Duration = Duration::from_secs(1);
const HEARTBEAT_POLL: Duration = Duration::from_millis(100);
const STOP_POLL: Duration = Duration::from_millis(20);
const MAX_THREADS: usize = 64;
/// Longest wait for a search that was told to stop before the engine goes on
/// without it (`join(timeout=3)` in the reference, plus the engine's own grace).
const JOIN_GRACE: Duration = Duration::from_secs(5);
/// Human Lines: replies computed beyond the lines shown (MultiPV).
const SPARE_REPLIES: usize = 2;
/// Human Lines: the longest line, in moves, its first move included.
const HUMAN_LINE_MOVES: usize = 10;
/// Human Lines: said once no line can grow any more (no round comes after).
const HUMAN_LINES_DONE: &str = "info string toby human lines done";
static VERSION_WARNED: AtomicBool = AtomicBool::new(false);

/// The frozen calibration and display lines of the level model, printed once
/// after `uciok` (`level_calibration_lines`, `level_display_lines`): the
/// reference reads them from its calibration file, whose content is fixed by
/// the model name `toby2-level-v1`.
const LEVEL_HANDSHAKE: [&str; 4] = [
    "info string toby level calibration model toby2-level-v1 group classical grid 1200 3000 25 ea_tau 1.5 ea_mean 2084.96 ea_sd 341.99 ea_corr spl ea_coef 708.2080714 0.5360232585 0.6336544482 -0.1885130696 -0.4880373407 knots 1800 2200 2500 bounds 1400 2800 er_tau 8 er_s 1500 er_drift 456.1687916 -0.1157251573 -0.2352535449 -0.2076595151 -0.2442514565 c_er 300 c_ea 300 sd_scale 1.4584 use_ea level use_er level",
    "info string toby level calibration model toby2-level-v1 group rapidblitz grid 1200 3000 25 ea_tau 1 ea_mean 2201.09 ea_sd 291.63 ea_corr spl ea_coef 479.1343953 0.730063743 0.2597351971 -0.3009581909 -0.06886571788 knots 1800 2200 2500 bounds 1400 2800 er_tau 4 er_s 1500 er_drift 138.955799 -0.002090554547 -0.0219050748 -0.3449704078 -0.3641890369 c_er 400 c_ea 250 sd_scale 1.5989 use_ea level use_er level",
    "info string toby level display model toby2-level-v1 group classical ea_stretch 1.15 ea_coef_review 768.8276841 0.4941874413 0.8551816869 -0.4611398083 -0.6026011856 ea_stretch_review 1.2 ea_cap_high 2500 ea_cap_low 1600",
    "info string toby level display model toby2-level-v1 group rapidblitz ea_stretch 1.15 ea_coef_review 641.7567982 0.6269408701 0.4599742437 -0.3181863975 -0.3594497763 ea_stretch_review 1.2 ea_cap_high 2500 ea_cap_low 1600",
];

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

struct Heart {
    /// Start of the search the heartbeat follows, None between searches.
    since: Option<Instant>,
    /// Time of the last line sent.
    last: Instant,
}

/// The UCI channel: one line at a time, flushed, with the heartbeat's clock.
pub struct Out {
    sink: Mutex<Box<dyn Write + Send>>,
    heart: Mutex<Heart>,
}

impl Out {
    pub fn new(sink: Box<dyn Write + Send>) -> Out {
        Out {
            sink: Mutex::new(sink),
            heart: Mutex::new(Heart {
                since: None,
                last: Instant::now(),
            }),
        }
    }

    /// Writes one line (a line break inside a message becomes a space). A
    /// closed stdout means the interface is gone: nothing left to tell it.
    pub fn line(&self, text: &str) {
        let text = text.replace(['\r', '\n'], " ");
        {
            let mut sink = lock(&self.sink);
            let _ = writeln!(sink, "{text}").and_then(|()| sink.flush());
        }
        let mut heart = lock(&self.heart);
        heart.last = Instant::now();
        if text.starts_with("bestmove") {
            heart.since = None;
        }
    }

    fn lines(&self, lines: &[String]) {
        for l in lines {
            self.line(l);
        }
    }

    fn heart_start(&self) {
        let mut heart = lock(&self.heart);
        heart.since = Some(Instant::now());
        heart.last = Instant::now();
    }

    /// The search's answer is complete: no heartbeat while a `go infinite` waits for `stop`.
    fn heart_stop(&self) {
        lock(&self.heart).since = None;
    }

    /// `info string toby alive <ms>` after a second without any line.
    fn beat(&self) {
        let ms = {
            let heart = lock(&self.heart);
            match heart.since {
                Some(t0) if heart.last.elapsed() >= HEARTBEAT_AFTER => t0.elapsed().as_millis(),
                _ => return,
            }
        };
        self.line(&format!("info string toby alive {ms}"));
    }
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Option Network Device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceChoice {
    Auto,
    Cpu,
    Metal,
    Gpu,
}

impl DeviceChoice {
    fn from_name(name: &str) -> Option<DeviceChoice> {
        match name {
            "Auto" => Some(DeviceChoice::Auto),
            "CPU" => Some(DeviceChoice::Cpu),
            "Metal" if cfg!(target_os = "macos") => Some(DeviceChoice::Metal),
            "GPU" => Some(DeviceChoice::Gpu),
            _ => None,
        }
    }
}

const TIME_CONTROLS: [(&str, Cadence); 3] = [
    ("Classical", Cadence::Classical),
    ("Rapid", Cadence::Rapid),
    ("Blitz", Cadence::Blitz),
];

fn time_control_name(c: Cadence) -> &'static str {
    TIME_CONTROLS
        .iter()
        .find(|(_, k)| *k == c)
        .map_or("Classical", |(n, _)| n)
}

/// The UCI options, as the reference keeps them in `opts`.
#[derive(Clone, Debug)]
struct Options {
    white_rating: u32,
    black_rating: u32,
    source: RatingSource,
    cadence: Cadence,
    display: Display,
    multipv: i64,
    show_wdl: bool,
    provisional: bool,
    deepening: bool,
    device: DeviceChoice,
    threads: usize,
    move_evals: bool,
    position_eval: PositionEval,
    /// Human Lines (the port's own option, off: the reference's output).
    human_lines: bool,
    /// Fast Search (the port's own option, off: the reference's search). It
    /// acts with the network on a graphics card only: on the processor, the
    /// network takes the cores Stockfish would share.
    fast: bool,
    base: u32,
    increment: i32,
    /// Folder of the converted models (`WeightsFile`), empty: `TOBY_MODELS`.
    weights: String,
    /// `Stockfish Path`, empty: `STOCKFISH`.
    stockfish: String,
}

/// What a `setoption` asks of the engine besides storing the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Applied {
    Nothing,
    /// The network, the models or Stockfish must be loaded again.
    Reload,
    /// The removed option Rating: said, not stored.
    RatingRemoved,
}

/// `OPTION_ALIASES`: old and French names.
fn canonical_name(name: &str) -> &str {
    match name {
        "Elo" => "Rating",
        "Source du Elo" => "Rating Source",
        "Mode de jeu" => "Time Control",
        "Affichage" => "Display",
        "Coup joue" | "Move Choice" => "Mode",
        "Temps" => "Thinking Time",
        other => other,
    }
}

/// `VALUE_ALIASES`.
fn canonical_value(value: &str) -> &str {
    match value {
        "Lichess classique" => "Lichess Classical",
        "Lichess rapide" => "Lichess Rapid",
        "Lichess blitz" => "Lichess Blitz",
        "chess.com rapide" => "Chess.com Rapid",
        "chess.com blitz" => "Chess.com Blitz",
        "Classique" => "Classical",
        "Rapide" => "Rapid",
        "Rapide et Blitz" => "Blitz",
        other => other,
    }
}

/// Python's `int(float(text))`: None where Python raises.
fn py_int(text: &str) -> Option<i64> {
    let v: f64 = text.trim().parse().ok()?;
    v.is_finite().then(|| v.trunc() as i64)
}

fn is_true(value: &str) -> bool {
    value.eq_ignore_ascii_case("true")
}

fn env_or(value: &str, var: &str) -> String {
    if value.is_empty() {
        std::env::var(var).unwrap_or_default()
    } else {
        value.to_string()
    }
}

impl Options {
    fn new(default_display: Display) -> Options {
        Options {
            white_rating: 0,
            black_rating: 0,
            source: RatingSource::Fide,
            cadence: Cadence::Classical,
            display: default_display,
            multipv: 500,
            show_wdl: true,
            provisional: true,
            deepening: true,
            device: DeviceChoice::Auto,
            threads: 0,
            move_evals: true,
            position_eval: PositionEval::Toby2,
            human_lines: false,
            fast: false,
            base: 0,
            increment: -1,
            weights: String::new(),
            stockfish: String::new(),
        }
    }

    /// `set_option`. `value`: the words joined by single spaces (the
    /// reference's); `raw`: as sent (a path keeps its spaces). A value the
    /// option does not take, and an option the port does not have (Toby 1.0's,
    /// Leela Head, Stockfish Threads, ...), change nothing, silently.
    fn set(&mut self, name: &str, value: &str, raw: &str) -> Applied {
        let name = canonical_name(name);
        let value = canonical_value(value);
        match name {
            "Rating" => return Applied::RatingRemoved,
            "MultiPV" => {
                if let Some(v) = py_int(value) {
                    self.multipv = v;
                }
            }
            "White Rating" => {
                if let Some(v) = py_int(value) {
                    self.white_rating = u32::try_from(v.max(0)).unwrap_or(u32::MAX);
                }
            }
            "Black Rating" => {
                if let Some(v) = py_int(value) {
                    self.black_rating = u32::try_from(v.max(0)).unwrap_or(u32::MAX);
                }
            }
            "Provisional Lines" => self.provisional = is_true(value),
            "Deepening" => self.deepening = is_true(value),
            "Human Lines" => self.human_lines = is_true(value),
            "Fast Search" if is_true(value) != self.fast => {
                self.fast = !self.fast;
                return Applied::Reload;
            }
            "UCI_ShowWDL" => self.show_wdl = is_true(value),
            "Rating Source" => {
                if let Some(s) = RatingSource::from_name(value) {
                    self.source = s;
                }
            }
            "Time Control" => {
                if let Some((_, c)) = TIME_CONTROLS.iter().find(|(n, _)| *n == value) {
                    self.cadence = *c;
                }
            }
            "Display" => {
                if let Some(d) = Display::from_name(value) {
                    self.display = d;
                }
            }
            "Network Device" => {
                if let Some(d) = DeviceChoice::from_name(value) {
                    if d != self.device {
                        self.device = d;
                        return Applied::Reload;
                    }
                }
            }
            "Network Threads" => {
                if let Some(v) = py_int(value) {
                    let v = usize::try_from(v.max(0))
                        .unwrap_or(MAX_THREADS)
                        .min(MAX_THREADS);
                    if v != self.threads {
                        self.threads = v;
                        return Applied::Reload;
                    }
                }
            }
            // The reference compares the names as they are; only the 2.0.1 check
            // values `true` and `false` ignore the case.
            "Move Evaluations" => match (value, value.to_ascii_lowercase().as_str()) {
                ("Toby 2", _) | (_, "true") => self.move_evals = true,
                ("Off", _) | (_, "false") => self.move_evals = false,
                _ => {}
            },
            "Position Evaluation" => match value {
                "Toby 2" => self.position_eval = PositionEval::Toby2,
                "Network" => self.position_eval = PositionEval::Network,
                _ => {}
            },
            "Base Time" => {
                if let Some(v) = py_int(value) {
                    self.base = u32::try_from(v.max(0)).unwrap_or(u32::MAX);
                }
            }
            "Increment" => {
                if let Some(v) = py_int(value) {
                    self.increment = i32::try_from(v.max(-1)).unwrap_or(i32::MAX);
                }
            }
            "WeightsFile" => {
                let v = if raw == "<empty>" { "" } else { raw };
                if v != self.weights {
                    self.weights = v.to_string();
                    return Applied::Reload;
                }
            }
            "Stockfish Path" => {
                let v = if raw == "<empty>" { "" } else { raw };
                if v != self.stockfish {
                    self.stockfish = v.to_string();
                    return Applied::Reload;
                }
            }
            // Mode, Thinking Time, Toby 2 Product, Human Blunder Check: accepted,
            // nothing to do (the port always predicts, and has one product).
            _ => {}
        }
        Applied::Nothing
    }

    fn settings(&self) -> Settings {
        Settings {
            white_rating: self.white_rating,
            black_rating: self.black_rating,
            source: self.source,
            cadence: self.cadence,
            base: (self.base > 0).then_some(f64::from(self.base)),
            increment: (self.increment >= 0).then_some(f64::from(self.increment)),
            move_evals: self.move_evals,
            position_eval: self.position_eval,
            deepening: self.deepening,
            human_lines: self.human_lines,
            human_replies: usize::try_from(self.multipv)
                .unwrap_or(1)
                .saturating_add(SPARE_REPLIES),
        }
    }

    fn display_options(&self) -> DisplayOptions {
        DisplayOptions {
            display: self.display,
            multipv: self.multipv,
            show_wdl: self.show_wdl,
        }
    }

    /// `own_rating`: the rating entered for the side to move.
    fn own_rating(&self, game: &Game) -> u32 {
        let (w, b) = (self.white_rating, self.black_rating);
        if w > 0 && b > 0 {
            return match game.position().turn() {
                Color::White => w,
                Color::Black => b,
            };
        }
        [w, b, rating::DEFAULT_RATING]
            .into_iter()
            .find(|&r| r > 0)
            .unwrap_or(rating::DEFAULT_RATING)
    }
}

/// The words of `setoption`: the name (words before `value`, joined by single
/// spaces), the value the same way, and the value as sent.
fn parse_setoption(line: &str) -> Option<(String, String, String)> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let i = tokens.iter().position(|&t| t == "name")?;
    let j = tokens.iter().position(|&t| t == "value");
    let name = tokens[i + 1..j.unwrap_or(tokens.len()).max(i + 1)].join(" ");
    let value = j.map_or_else(String::new, |j| tokens[j + 1..].join(" "));
    let raw = line
        .split_once(" value ")
        .map_or("", |(_, v)| v)
        .trim()
        .to_string();
    Some((name, value, raw))
}

fn option_lines(default_display: Display) -> Vec<String> {
    let combo = |name: &str, default: &str, vars: &[&str]| {
        let vars: String = vars.iter().map(|v| format!(" var {v}")).collect();
        format!("option name {name} type combo default {default}{vars}")
    };
    let sources: Vec<&str> = RatingSource::ALL.iter().map(|s| s.name()).collect();
    let displays: Vec<&str> = Display::ALL.iter().map(|d| d.name()).collect();
    let devices: Vec<&str> = ["Auto", "CPU", "Metal", "GPU"]
        .into_iter()
        .filter(|n| DeviceChoice::from_name(n).is_some())
        .collect();
    vec![
        "option name White Rating type spin default 0 min 0 max 3600".to_string(),
        "option name Black Rating type spin default 0 min 0 max 3600".to_string(),
        combo("Rating Source", "FIDE", &sources),
        combo(
            "Time Control",
            "Classical",
            &["Classical", "Rapid", "Blitz"],
        ),
        combo("Display", default_display.name(), &displays),
        "option name MultiPV type spin default 500 min 1 max 500".to_string(),
        "option name UCI_ShowWDL type check default true".to_string(),
        "option name Provisional Lines type check default true".to_string(),
        "option name Deepening type check default true".to_string(),
        combo("Toby 2 Product", "Standard", &["Standard"]),
        combo("Network Device", "Auto", &devices),
        format!("option name Network Threads type spin default 0 min 0 max {MAX_THREADS}"),
        combo("Move Evaluations", "Toby 2", &["Toby 2", "Off"]),
        combo("Position Evaluation", "Toby 2", &["Toby 2", "Network"]),
        "option name Human Lines type check default false".to_string(),
        "option name Fast Search type check default false".to_string(),
        "option name Human Blunder Check type check default true".to_string(),
        "option name Base Time type spin default 0 min 0 max 36000".to_string(),
        "option name Increment type spin default -1 min -1 max 600".to_string(),
        "option name WeightsFile type string default <empty>".to_string(),
        "option name Stockfish Path type string default <empty>".to_string(),
    ]
}

// ---------------------------------------------------------------------------
// Messages without paths
// ---------------------------------------------------------------------------

/// `text` with each path and its folder replaced by the file name: a message
/// ends up in the interface's logs, and a full path holds the user's name.
/// Errors quote paths raw or escaped (`{:?}`, `\\` on Windows).
pub fn hide_paths(text: &str, paths: &[&str]) -> String {
    let mut text = text.to_string();
    for path in paths.iter().filter(|p| !p.is_empty()) {
        let name = Path::new(path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        // A root folder (`/`, `C:\`) names nobody and would match everywhere.
        let folder = Path::new(path)
            .parent()
            .filter(|p| p.file_name().is_some())
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        for (secret, by) in [(*path, name.as_str()), (folder.as_str(), "")] {
            if secret.is_empty() {
                continue;
            }
            let escaped = format!("{secret:?}");
            text = text
                .replace(&escaped[1..escaped.len() - 1], by)
                .replace(secret, by);
        }
    }
    text
}

// ---------------------------------------------------------------------------
// What isready loads
// ---------------------------------------------------------------------------

/// Network B, the Stockfish engines and what said no. Built at `isready` (or
/// at the first `go`), dropped when an option it depends on changes.
struct Loaded {
    searcher: Option<Arc<Searcher>>,
    /// The same engines as the searcher's (Stockfish alone answers without B).
    engines: Option<Engines>,
    net_error: Option<String>,
    sf_name: Option<String>,
    /// Lines to say once, at the load.
    notes: Vec<String>,
    models: PathBuf,
    device: Device,
    paths: Vec<String>,
    level: Mutex<Option<Result<Arc<LevelService>, String>>>,
}

fn copy_engines(e: &Engines) -> Engines {
    Engines {
        main: Arc::clone(&e.main),
        spec: e.spec.clone(),
        spec3: e.spec3.clone(),
        fast: e.fast.clone(),
    }
}

/// The network on the asked device; an absent GPU runtime gives the processor, said.
fn load_net(
    dir: &Path,
    choice: DeviceChoice,
    threads: usize,
    fast: bool,
    notes: &mut Vec<String>,
) -> (Result<Net, NetError>, Device) {
    let device = match choice {
        DeviceChoice::Auto | DeviceChoice::Cpu => Device::Cpu,
        DeviceChoice::Metal => Device::Metal,
        DeviceChoice::Gpu if cfg!(target_os = "macos") => Device::Metal,
        DeviceChoice::Gpu => Device::Cuda,
    };
    // Half precision is measured on Metal only.
    let half = fast && device == Device::Metal;
    let net = match Net::load_with(dir, device, threads, half) {
        Err(e) if half && !matches!(e, NetError::Runtime { .. }) => {
            notes.push(format!(
                "Toby 2: no half precision on this machine ({}), full precision",
                hide_paths(&e.to_string(), &[&dir.to_string_lossy()])
            ));
            Net::load(dir, device, threads)
        }
        r => r,
    };
    match net {
        Err(NetError::Runtime { .. }) if choice == DeviceChoice::Gpu => {
            let what = if cfg!(target_os = "macos") {
                "supported GPU"
            } else {
                "NVIDIA GPU"
            };
            notes.push(format!(
                "Toby 2: no {what} answered, network on the processor"
            ));
            (Net::load(dir, Device::Cpu, threads), Device::Cpu)
        }
        r => (r, device),
    }
}

/// `source_model` of the network's meta (the reference's path label).
fn source_model(dir: &Path) -> String {
    std::fs::read_to_string(dir.join(crate::net::META_FILE))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v["source_model"].as_str().map(str::to_string))
        .unwrap_or_default()
}

/// `Toby2Net.label`: what the path line starts with.
fn path_label(net: &Net, dir: &Path, device: Device) -> Vec<(String, String)> {
    let meta = net.meta();
    let sha: String = meta.source_sha256.chars().take(16).collect();
    [
        ("network", meta.source_file.clone()),
        ("sha256", sha),
        ("source_model", source_model(dir)),
        ("runtime", "tract".to_string()),
        ("device", device.to_string()),
        (
            "dtype",
            if net.half() { "fp16" } else { "fp32" }.to_string(),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

impl Loaded {
    fn load(opts: &Options) -> Loaded {
        let models = env_or(&opts.weights, "TOBY_MODELS");
        let sf_path = env_or(&opts.stockfish, "STOCKFISH");
        let hide = |t: String| hide_paths(&t, &[&models, &sf_path]);
        let mut notes = Vec::new();
        let threads = search::network_threads(opts.threads);
        let (net, device) = if models.is_empty() {
            (
                Err(NetError::File {
                    file: "WeightsFile".to_string(),
                    reason: "not set (folder of the converted models)".to_string(),
                }),
                Device::Cpu,
            )
        } else {
            let cpu = search::cpu_threads(opts.threads);
            load_net(Path::new(&models), opts.device, cpu, opts.fast, &mut notes)
        };
        // The device that answered, not the one asked for.
        let fast = opts.fast && device != Device::Cpu;
        let engines = if sf_path.is_empty() {
            None
        } else {
            match Engines::launch_with(Path::new(&sf_path), threads, fast) {
                Ok(e) => {
                    // Said once per process, not at each reload.
                    if let Some(w) = e.main.version_warning() {
                        if !VERSION_WARNED.swap(true, Ordering::SeqCst) {
                            notes.push(hide(w));
                        }
                    }
                    Some(e)
                }
                Err(e) => {
                    notes.push(format!(
                        "Toby 2: Stockfish unavailable ({})",
                        hide(e.to_string())
                    ));
                    None
                }
            }
        };
        let sf_name = engines.as_ref().map(|e| e.main.name().to_string());
        let (searcher, net_error) = match net {
            Ok(net) => {
                let label = path_label(&net, Path::new(&models), device);
                let own = engines.as_ref().map(copy_engines);
                let mut searcher = Searcher::new(Arc::new(net), own, label);
                if opts.threads > 0 {
                    searcher = searcher.with_child_threads(opts.threads);
                }
                (Some(Arc::new(searcher)), None)
            }
            Err(e) => (None, Some(hide(e.to_string()))),
        };
        let paths = vec![models.clone(), sf_path];
        Loaded {
            searcher,
            engines,
            net_error,
            sf_name,
            notes,
            models: PathBuf::from(models),
            device,
            paths,
            level: Mutex::new(None),
        }
    }

    fn path_refs(&self) -> Vec<&str> {
        self.paths.iter().map(String::as_str).collect()
    }

    /// The level service, loaded at the first `toby level`.
    fn level(&self) -> Result<Arc<LevelService>, String> {
        let mut slot = lock(&self.level);
        slot.get_or_insert_with(|| {
            let searcher = self.searcher.as_ref().ok_or_else(|| {
                self.net_error
                    .clone()
                    .unwrap_or_else(|| "network unavailable".to_string())
            })?;
            LevelService::load(Arc::clone(searcher.net()), &self.models, self.device)
                .map(Arc::new)
                .map_err(|e| hide_paths(&e.to_string(), &self.path_refs()))
        })
        .clone()
    }
}

// ---------------------------------------------------------------------------
// A search
// ---------------------------------------------------------------------------

/// Everything a `go` needs, owned: the thread outlives the command.
struct Job {
    out: Arc<Out>,
    loaded: Arc<Loaded>,
    opts: Options,
    game: Game,
    go: Go,
    stop: Arc<AtomicBool>,
    started: Instant,
}

fn pairs(moves: &[String], p: Vec<f64>) -> Vec<(String, f64)> {
    moves.iter().cloned().zip(p).collect()
}

/// `info string toby path {...}`: compact JSON (`separators=(",", ":")`).
fn path_line(path: &[(String, String)]) -> String {
    let items: Vec<String> = path
        .iter()
        .map(|(k, v)| {
            format!(
                "{}:{}",
                Json::Str(k.clone()).text(),
                Json::Str(v.clone()).text()
            )
        })
        .collect();
    format!("info string toby path {{{}}}", items.join(","))
}

fn timing_line(a: &Answer) -> String {
    let parts: Vec<String> = a
        .timings
        .iter()
        .map(|(k, v)| format!("{k} {v:.3}s"))
        .collect();
    format!("info string toby timing toby2 {}", parts.join(" "))
}

fn timing(a: &Answer, key: &str) -> f64 {
    a.timings
        .iter()
        .find(|(k, _)| *k == key)
        .map_or(0.0, |(_, v)| *v)
}

fn children_timing_line(a: &Answer, prefetched: usize, after: usize) -> String {
    format!(
        "info string toby timing toby2 children {:.3}s prefetched {prefetched} after {after} wait {:.3}s",
        timing(a, "children_finish"),
        timing(a, "children_wait"),
    )
}

/// `strength_text`: E as shown to the user.
fn strength_text(e: f64, source: RatingSource) -> String {
    if source == RatingSource::Fide || e >= CONVERSION_FLOOR {
        format!("E = {e:.0}")
    } else if e <= FIDE_LOWEST {
        format!(
            "E <= {FIDE_LOWEST:.0} (FIDE-equivalent; no conversion data below {CONVERSION_FLOOR:.0})"
        )
    } else {
        format!("E = {e:.0} (by convention: no conversion data below {CONVERSION_FLOOR:.0})")
    }
}

impl Job {
    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    /// `go infinite`: the answer waits for the interface's `stop` (UCI).
    fn await_stop(&self) {
        while self.go.infinite && !self.stopped() {
            thread::sleep(STOP_POLL);
        }
    }

    /// `info string Toby 2: rating ...`.
    fn rating_line(&self) -> String {
        let o = &self.opts;
        let (e, opp) = rating::side_ratings(
            o.white_rating,
            o.black_rating,
            o.source,
            self.game.position().turn(),
        );
        let opponent = match opp {
            Some(eo) => format!("; opponent strength {}", strength_text(eo, o.source)),
            None => "; opponent: same rating".to_string(),
        };
        let version = self
            .loaded
            .sf_name
            .as_ref()
            .map(|n| format!("; {n}"))
            .unwrap_or_default();
        format!(
            "info string Toby 2: rating {} ({}) -> strength {}; time control {}; candidates Network{opponent}{version}",
            o.own_rating(&self.game),
            o.source.name(),
            strength_text(e, o.source),
            time_control_name(o.cadence),
        )
    }

    /// Prints one block of `shown`.
    fn emit(&self, shown: &mut Shown, block: &Block<'_>) {
        let lines = shown.emit(self.game.position(), &self.opts.display_options(), block);
        self.out.lines(&lines);
    }

    /// `_search` for Toby 2: the move to play, everything else printed.
    fn play(&self) -> String {
        let legal = self.game.position().legal_moves();
        let Some(first) = legal.first() else {
            return "0000".to_string();
        };
        let Some(searcher) = self.loaded.searcher.as_ref() else {
            self.out.line(&self.rating_line());
            return self.stockfish_only(&first.uci());
        };
        self.out.line(&self.rating_line());
        let settings = self.opts.settings();
        if searcher.engines().is_none() {
            self.out.line(
                "info string Toby 2: Stockfish not found, network alone (value inputs masked)",
            );
        }
        let mut shown = Shown::default();
        if self.valued() {
            searcher.warm(&self.game, &self.stop);
        }
        let provisional = self.provisional(searcher, &settings, &mut shown);
        match searcher.search(&self.game, &settings, &self.go, &self.stop) {
            Ok(Some(ans)) => self.answer(searcher, &settings, &mut shown, &ans),
            Ok(None) => self.fallback(searcher, &settings, provisional.as_ref(), false),
            Err(e) => {
                self.out.line(&format!(
                    "info string Toby 2 failed ({}): {FALLBACK_NOTE}",
                    hide_paths(&e.to_string(), &self.loaded.path_refs())
                ));
                self.fallback(searcher, &settings, provisional.as_ref(), true)
            }
        }
    }

    /// The time allows Stockfish's values.
    fn valued(&self) -> bool {
        self.go.budget.is_none_or(|b| b >= VALUES_MIN_SECONDS)
    }

    /// `t2_provisional`: B alone, shown at once (stage 1, final 0), only for a
    /// search with values, no clocks, Provisional Lines on. The display state
    /// the final block reads is left as it was.
    fn provisional(
        &self,
        searcher: &Searcher,
        settings: &Settings,
        shown: &mut Shown,
    ) -> Option<Answer> {
        if !(self.valued()
            && searcher.engines().is_some()
            && self.opts.provisional
            && self.go.clock.is_none()
            && !self.stopped())
        {
            return None;
        }
        match searcher.network_alone(&self.game, settings, &self.go) {
            Ok(a) => {
                let dist = pairs(&a.legal, a.probabilities());
                let block = Block {
                    stage: 1,
                    provisional: true,
                    dist: &dist,
                    prior: &dist,
                    evals: &[],
                    root_eval: Some(a.head_eval()),
                    nodes: 1,
                    elapsed_ms: self.elapsed_ms(),
                };
                let options = self.opts.display_options();
                let lines = shown.without_trace(|s| s.emit(self.game.position(), &options, &block));
                self.out.lines(&lines);
                Some(a)
            }
            Err(e) => {
                self.out.line(&format!(
                    "info string Toby 2: provisional answer unavailable ({})",
                    hide_paths(&e.to_string(), &self.loaded.path_refs())
                ));
                None
            }
        }
    }

    /// The end of `_search_t2_answer`, Deepening and the wait of `go infinite`.
    fn answer(
        &self,
        searcher: &Searcher,
        settings: &Settings,
        shown: &mut Shown,
        ans: &Answer,
    ) -> String {
        let best = ans.best_move().to_string();
        let dist = pairs(&ans.legal, ans.probabilities());
        let prior = pairs(&ans.legal, ans.prior_probabilities());
        let wants = search::wants_children(settings, &self.go);
        if let (true, Some(_), None, Some(e)) = (
            wants && !self.stopped(),
            &ans.values,
            &ans.children,
            &ans.children_error,
        ) {
            self.out.line(&format!(
                "info string Toby 2: per-move W/D/L unavailable ({}): Move Evaluations Off for this move, the position's W/D/L from network B's head",
                hide_paths(e, &self.loaded.path_refs())
            ));
        }
        self.out.line(&path_line(&ans.path));
        self.out.line(&timing_line(ans));
        if ans.values.is_none() {
            // Network alone: no Stockfish line, the position's W/D/L from the network.
            if wants {
                self.out.line("info string toby evaluation position head (network alone, no Stockfish values: no per-move W/D/L)");
            }
            let block = Block {
                stage: 3,
                provisional: false,
                dist: &dist,
                prior: &prior,
                evals: &[],
                root_eval: Some(ans.head_eval()),
                nodes: 1,
                elapsed_ms: self.elapsed_ms(),
            };
            self.emit(shown, &block);
            self.out.heart_stop();
            self.extend_lines(searcher, settings, shown, &block);
            self.await_stop();
            return best;
        }
        let mut evals: Vec<(String, (f64, f64))> = Vec::new();
        if wants && !self.stopped() {
            // (without children, the unavailable line came before the path line)
            if let Some(c) = &ans.children {
                if settings.move_evals && self.go.budget.is_none() {
                    evals = c
                        .moves
                        .iter()
                        .cloned()
                        .zip(c.evals.iter().copied())
                        .collect();
                    shown.show_all(c.moves.iter());
                }
                self.out
                    .line(&children_timing_line(ans, c.prefetched, c.computed_after));
                self.out.line(&self.evaluation_line(settings, ans));
            }
        }
        // Human Lines: each move computed, then B's reply.
        if let Some(c) = &ans.children {
            shown.set_lines(
                c.replies
                    .iter()
                    .map(|(u, r)| (u.clone(), vec![u.clone(), r.clone()])),
            );
        }
        if self.stopped() {
            // Stopped while the children ran: the answer is played without its final block.
            self.await_stop();
            return best;
        }
        let mut block = Block {
            stage: 3,
            provisional: false,
            dist: &dist,
            prior: &prior,
            evals: &evals,
            root_eval: Some(ans.position_eval(settings.position_eval)),
            nodes: PASS1_NODES,
            elapsed_ms: self.elapsed_ms(),
        };
        self.emit(shown, &block);
        self.out.heart_stop();
        let deepened = if self.go.infinite && !self.stopped() {
            searcher.deepen(&self.game, settings, &self.go, ans, &self.stop)
        } else {
            None
        };
        if let Some(d) = &deepened {
            shown.set_lines(d.lines.iter().cloned());
            block = Block {
                evals: &d.upd,
                root_eval: Some(d.eval()),
                nodes: 1,
                elapsed_ms: self.elapsed_ms(),
                ..block
            };
            self.emit(shown, &block);
            self.out.line("info string toby deepened");
        }
        self.extend_lines(searcher, settings, shown, &block);
        self.await_stop();
        best
    }

    /// Human Lines in `go infinite`: each line of the last block grows by
    /// network B's own move after it (`Searcher::human_moves`, every line in
    /// one batch), one move per line and per round, each round shown as
    /// `block` again (evaluations unchanged), up to `HUMAN_LINE_MOVES` or the
    /// game's end, then `HUMAN_LINES_DONE`. `stop` is read between two rounds.
    fn extend_lines(
        &self,
        searcher: &Searcher,
        settings: &Settings,
        shown: &mut Shown,
        block: &Block<'_>,
    ) {
        if !(settings.human_lines && self.go.infinite) {
            return;
        }
        // Lines B gave no move after (the game's end, a move outside the vocabulary).
        let mut ended: HashSet<String> = HashSet::new();
        while !self.stopped() {
            let heads: Vec<String> = shown
                .last_moves()
                .iter()
                .filter(|u| !ended.contains(*u) && shown.line(u).len() < HUMAN_LINE_MOVES)
                .cloned()
                .collect();
            if heads.is_empty() {
                self.out.line(HUMAN_LINES_DONE);
                return;
            }
            let lines: Vec<Vec<String>> = heads.iter().map(|u| shown.line(u)).collect();
            let Ok(next) = searcher.human_moves(&self.game, settings, &self.go, &lines) else {
                return;
            };
            if self.stopped() {
                return;
            }
            let mut grown = false;
            for ((u, mut line), m) in heads.into_iter().zip(lines).zip(next) {
                match m {
                    Some(m) => {
                        line.push(m);
                        shown.set_lines([(u, line)]);
                        grown = true;
                    }
                    None => {
                        ended.insert(u);
                    }
                }
            }
            if grown {
                let again = Block {
                    evals: &[],
                    elapsed_ms: self.elapsed_ms(),
                    ..*block
                };
                self.emit(shown, &again);
            }
        }
    }

    /// `info string toby evaluation moves ... position ...` (children computed).
    fn evaluation_line(&self, settings: &Settings, ans: &Answer) -> String {
        let Some(c) = &ans.children else {
            return String::new();
        };
        let (wl, d) = c.eval();
        let (hwl, hd) = ans.head_eval();
        let (es, hes) = (search::expected(wl, d), search::expected(hwl, hd));
        format!(
            "info string toby evaluation moves {} position {} evaluated {} covered {:.4} sum wdl {} es {es:.4} head wdl {} es {hes:.4} gap {:+.4}",
            if settings.move_evals { "Toby 2" } else { "Off" },
            if settings.position_eval == PositionEval::Toby2 {
                "Toby 2"
            } else {
                "Network"
            },
            c.moves.len(),
            c.covered,
            display::wdl_text(wl, d),
            display::wdl_text(hwl, hd),
            es - hes,
        )
    }

    /// `t2_fallback_answer`: the move when the full answer is not there.
    fn fallback(
        &self,
        searcher: &Searcher,
        settings: &Settings,
        provisional: Option<&Answer>,
        failed: bool,
    ) -> String {
        let fb = searcher.fallback(&self.game, settings, &self.go, provisional, &self.stop);
        let secs = self.started.elapsed().as_secs_f64();
        match fb.kind {
            FallbackKind::Provisional => self.out.line(
                "info string Toby 2: stopped before the full answer: the provisional answer (network B alone) is the move",
            ),
            FallbackKind::Network => {
                let why = if self.stopped() {
                    "the time ran out before the full answer: network B alone"
                } else if failed {
                    "network B alone"
                } else {
                    "Stockfish gave no complete set of values: network B alone"
                };
                self.out.line(&format!(
                    "info string Toby 2: {why} answers (value inputs masked, no blunder penalty) ({secs:.2}s)"
                ));
                if let Some(a) = &fb.answer {
                    self.out.line(&path_line(&a.path));
                }
            }
            FallbackKind::Stockfish | FallbackKind::FirstLegal => {
                let why = hide_paths(&fb.error.unwrap_or_default(), &self.loaded.path_refs());
                self.out.line(&format!(
                    "info string Toby 2 unavailable ({why}): Stockfish's move answers (no Toby 1.0 in this Toby)"
                ));
            }
        }
        self.out.heart_stop();
        self.await_stop();
        fb.best_move
    }

    /// Network B did not load: Stockfish's move at the base budget, else the first legal move.
    fn stockfish_only(&self, first_legal: &str) -> String {
        let mut best = first_legal.to_string();
        if let Some(e) = &self.loaded.engines {
            if let Ok(Some(values)) = level::search_values(&e.main, &self.game, &self.stop) {
                if let Some(u) = search::best_valued(&values) {
                    best = u.to_string();
                }
            }
        }
        let why = self
            .loaded
            .net_error
            .as_deref()
            .unwrap_or("network B unavailable");
        self.out.line(&format!(
            "info string Toby 2 unavailable ({why}): {FALLBACK_NOTE}"
        ));
        self.out.line(&format!(
            "info string Toby 2 unavailable ({why}): Stockfish's move answers (no Toby 1.0 in this Toby)"
        ));
        self.out.heart_stop();
        self.await_stop();
        best
    }

    fn run(&self) {
        let timer = search::start_timer(self.go.budget, Arc::clone(&self.stop));
        let best = self.play();
        drop(timer);
        self.out.line(&format!("bestmove {best}"));
    }
}

// ---------------------------------------------------------------------------
// toby level, toby batch
// ---------------------------------------------------------------------------

/// A command queued by `toby batch begin`.
enum BatchItem {
    Level(LevelRequest, Game),
    /// `toby likelihood ...`: needs Toby 1.0, answered as unavailable.
    Likelihood,
}

fn likelihood_lines(error: &str) -> Vec<String> {
    vec![
        format!("info string toby likelihood error {error}"),
        "info string toby likelihood end model T5".to_string(),
    ]
}

/// The lines of one `toby level move`.
fn level_lines(
    loaded: &Loaded,
    game: &Game,
    req: &LevelRequest,
    cadence: Cadence,
    stop: &AtomicBool,
) -> Vec<String> {
    let service = match loaded.level() {
        Ok(s) => s,
        Err(e) => return level::error_lines(&e),
    };
    let cad = level::default_cadence(cadence);
    match &loaded.engines {
        Some(e) => {
            let values = |g: &Game| level::search_values(&e.main, g, stop);
            service.answer(game, req, cad, Some(&values))
        }
        None => service.answer(game, req, cad, None),
    }
}

// ---------------------------------------------------------------------------
// The command loop
// ---------------------------------------------------------------------------

struct Running {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<()>,
    /// Set when the thread ends, however it ends.
    done: Arc<AtomicBool>,
}

/// Raises its flag when dropped: the thread is over, even after a panic.
struct DoneGuard(Arc<AtomicBool>);

impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

struct Uci {
    out: Arc<Out>,
    opts: Options,
    game: Game,
    loaded: Option<Arc<Loaded>>,
    running: Option<Running>,
    batch: Option<Vec<BatchItem>>,
    started: Instant,
    ready_said: bool,
    default_display: Display,
}

impl Uci {
    fn new(out: Arc<Out>) -> Uci {
        let default_display = std::env::var("TOBY_DEFAULT_DISPLAY")
            .ok()
            .and_then(|n| Display::from_name(&n))
            .unwrap_or(Display::Standard);
        Uci {
            out,
            opts: Options::new(default_display),
            game: Game::new(Position::startpos()),
            loaded: None,
            running: None,
            batch: None,
            started: Instant::now(),
            ready_said: false,
            default_display,
        }
    }

    fn say(&self, text: &str) {
        self.out.line(text);
    }

    fn signal_stop(&self) {
        if let Some(r) = &self.running {
            r.stop.store(true, Ordering::SeqCst);
        }
    }

    /// Stops the running search or level answer and waits for it: a new one
    /// never starts while the previous one runs.
    /// The wait is bounded (`JOIN_GRACE`). A search that still runs then is
    /// left behind with the engines it holds (a Stockfish that ignores `stop`
    /// is killed by its own driver), and the next one loads engines again.
    fn stop_and_join(&mut self) {
        let Some(r) = self.running.take() else { return };
        r.stop.store(true, Ordering::SeqCst);
        let end = Instant::now() + JOIN_GRACE;
        while !r.done.load(Ordering::SeqCst) && Instant::now() < end {
            thread::sleep(STOP_POLL);
        }
        if r.done.load(Ordering::SeqCst) {
            let _ = r.handle.join();
        } else {
            eprintln!("a search ignored stop: left behind");
            self.loaded = None;
        }
    }

    /// False: the thread could not start.
    fn spawn(&mut self, work: impl FnOnce(Arc<AtomicBool>) + Send + 'static) -> bool {
        self.stop_and_join();
        let stop = Arc::new(AtomicBool::new(false));
        let own = Arc::clone(&stop);
        let done = Arc::new(AtomicBool::new(false));
        let guard = DoneGuard(Arc::clone(&done));
        match thread::Builder::new()
            .name("toby-search".to_string())
            .spawn(move || {
                let _guard = guard;
                work(own);
            }) {
            Ok(handle) => {
                self.running = Some(Running { stop, handle, done });
                true
            }
            Err(e) => {
                eprintln!("cannot start the search thread: {e}");
                false
            }
        }
    }

    fn ensure_loaded(&mut self) -> Arc<Loaded> {
        if let Some(l) = &self.loaded {
            return Arc::clone(l);
        }
        let l = Arc::new(Loaded::load(&self.opts));
        for note in &l.notes {
            self.say(&format!("info string {note}"));
        }
        if let Some(e) = &l.net_error {
            self.say(&format!(
                "info string Toby 2 unavailable ({e}): {FALLBACK_NOTE}"
            ));
        }
        self.loaded = Some(Arc::clone(&l));
        l
    }

    fn level_unavailable(&self) -> Option<String> {
        let dir = env_or(&self.opts.weights, "TOBY_MODELS");
        // The folder is usually set after `uci`: unknown then, so offered.
        if dir.is_empty() || Path::new(&dir).join(level::LEVEL_FILE).is_file() {
            None
        } else {
            Some(format!("level head missing ({})", level::LEVEL_FILE))
        }
    }

    fn handshake(&self) {
        let lc0 = if self.default_display == Display::Nibbler {
            " (Lc0-compatible)"
        } else {
            ""
        };
        self.say(&format!(
            "id name Toby 2 (notichess-toby {}){lc0}",
            env!("CARGO_PKG_VERSION")
        ));
        self.say(&format!("id author {AUTHOR}"));
        self.say(&format!("info string toby version {TOBY_VERSION}"));
        self.out.lines(&option_lines(self.default_display));
        // A capabilities line without the likelihood word: Siby turns its
        // level estimate off at once instead of waiting.
        self.say("info string toby capabilities");
        self.say(&format!(
            "info string toby likelihood unavailable ({LIKELIHOOD_UNAVAILABLE})"
        ));
        let unavailable = self.level_unavailable();
        match &unavailable {
            None => self.say("info string toby capabilities level"),
            Some(why) => self.say(&format!("info string toby level unavailable ({why})")),
        }
        self.say("uciok");
        if unavailable.is_none() {
            for line in LEVEL_HANDSHAKE {
                self.say(line);
            }
        }
    }

    fn isready(&mut self) {
        let first = self.loaded.is_none();
        let t = Instant::now();
        self.ensure_loaded();
        if first && !self.ready_said {
            self.ready_said = true;
            self.say(&format!(
                "info string toby timing since launch: {:.2}s at the first readyok (toby2 {:.2}s)",
                self.started.elapsed().as_secs_f64(),
                t.elapsed().as_secs_f64()
            ));
        }
        self.say("readyok");
    }

    fn setoption(&mut self, line: &str) {
        let Some((name, value, raw)) = parse_setoption(line) else {
            return;
        };
        match self.opts.set(&name, &value, &raw) {
            Applied::Nothing => {}
            Applied::Reload => self.loaded = None,
            Applied::RatingRemoved => self.say(
                "info string Toby: the option Rating no longer exists, use White Rating and Black Rating (one filled = both sides get it)",
            ),
        }
    }

    fn position(&mut self, args: &str) {
        match Game::from_position_command(args) {
            Ok(g) => self.game = g,
            Err(e) => eprintln!("position refused: {e}"),
        }
    }

    fn go(&mut self, tokens: &[&str]) {
        self.stop_and_join();
        let go = match Go::parse(&tokens[1..], self.game.position().turn()) {
            Ok(go) => go,
            Err(e) => {
                // The reference dies on a `go` value that is not a number; a
                // search without limits answers instead.
                self.say(&format!("info string Toby ERROR: {e}"));
                Go::default()
            }
        };
        let loaded = self.ensure_loaded();
        self.out.heart_start();
        let first = self
            .game
            .position()
            .legal_moves()
            .first()
            .map_or_else(|| "0000".to_string(), |m| m.uci());
        let job = Job {
            out: Arc::clone(&self.out),
            loaded,
            opts: self.opts.clone(),
            game: self.game.clone(),
            go,
            stop: Arc::new(AtomicBool::new(false)),
            started: Instant::now(),
        };
        let spawned = self.spawn(move |stop| {
            let job = Job { stop, ..job };
            job.run();
        });
        if !spawned {
            // An interface never waits for ever: a move, and no more heartbeat.
            self.out.line(&format!("bestmove {first}"));
        }
    }

    fn level(&mut self, tokens: &[&str]) {
        let req = match level::parse_command(tokens) {
            Ok(r) => r,
            Err(text) => {
                self.out.lines(&level::error_lines(&text));
                return;
            }
        };
        if let Some(batch) = &mut self.batch {
            batch.push(BatchItem::Level(req, self.game.clone()));
            return;
        }
        let loaded = self.ensure_loaded();
        let (out, game, cadence) = (Arc::clone(&self.out), self.game.clone(), self.opts.cadence);
        let spawned = {
            let out = Arc::clone(&out);
            self.spawn(move |stop| {
                out.lines(&level_lines(&loaded, &game, &req, cadence, &stop));
            })
        };
        if !spawned {
            out.lines(&level::error_lines("could not start"));
        }
    }

    fn batch_end(&mut self) {
        let items = self.batch.take().unwrap_or_default();
        let loaded = self.ensure_loaded();
        let (out, cadence) = (Arc::clone(&self.out), self.opts.cadence);
        let ended = Arc::clone(&out);
        let spawned = self.spawn(move |stop| {
            // Answers come in the order of the commands; once stopped, the
            // rest say so.
            for item in &items {
                let stopped = stop.load(Ordering::SeqCst);
                let lines = match item {
                    BatchItem::Level(..) if stopped => level::error_lines("stopped"),
                    BatchItem::Likelihood if stopped => likelihood_lines("stopped"),
                    BatchItem::Level(req, game) => level_lines(&loaded, game, req, cadence, &stop),
                    BatchItem::Likelihood => likelihood_lines(LIKELIHOOD_UNAVAILABLE),
                };
                out.lines(&lines);
            }
            out.line("info string toby batch end");
        });
        if !spawned {
            ended.line("info string toby batch end");
        }
    }

    /// One line. False: `quit`.
    fn command(&mut self, line: &str) -> bool {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&head) = tokens.first() else {
            return true;
        };
        match (head, tokens.get(1).copied(), tokens.get(2).copied()) {
            ("uci", ..) => self.handshake(),
            ("isready", ..) => self.isready(),
            ("setoption", ..) => self.setoption(line),
            ("ucinewgame", ..) | ("stop", ..) => self.signal_stop(),
            ("position", ..) => self.position(&tokens[1..].join(" ")),
            ("go", ..) => self.go(&tokens),
            ("toby", Some("batch"), Some("begin")) => self.batch = Some(Vec::new()),
            ("toby", Some("batch"), Some("end")) => self.batch_end(),
            ("toby", Some("level"), _) => self.level(&tokens),
            ("toby", Some("likelihood"), _) if tokens.len() >= 4 => {
                if let Some(batch) = &mut self.batch {
                    batch.push(BatchItem::Likelihood);
                } else {
                    self.stop_and_join();
                    self.out.lines(&likelihood_lines(LIKELIHOOD_UNAVAILABLE));
                }
            }
            ("quit", ..) => return false,
            _ => eprintln!("ignored command: {line}"),
        }
        true
    }

    /// End of the session (`quit`, or stdin closed by the interface).
    fn finish(&mut self) {
        self.stop_and_join();
    }
}

/// Reads commands until `quit` or the end of `input`, answers on `out`.
pub fn run(mut input: impl BufRead, out: Arc<Out>) {
    let done = Arc::new(AtomicBool::new(false));
    let beat = {
        let (out, done) = (Arc::clone(&out), Arc::clone(&done));
        thread::Builder::new()
            .name("toby-alive".to_string())
            .spawn(move || {
                while !done.load(Ordering::SeqCst) {
                    thread::sleep(HEARTBEAT_POLL);
                    out.beat();
                }
            })
    };
    let mut uci = Uci::new(out);
    let mut raw = Vec::new();
    loop {
        raw.clear();
        // End of input or a broken pipe: the interface is gone.
        match input.read_until(b'\n', &mut raw) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        // A line that is not UTF-8 is read lossily, not fatal.
        let line = String::from_utf8_lossy(&raw);
        if !uci.command(line.trim()) {
            break;
        }
    }
    uci.finish();
    done.store(true, Ordering::SeqCst);
    if let Ok(h) = beat {
        let _ = h.join();
    }
}

/// The process's entry: stdin to stdout.
pub fn run_stdio() {
    let out = Arc::new(Out::new(Box::new(io::stdout())));
    run(io::stdin().lock(), out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setoption_words_and_aliases() {
        let (n, v, raw) =
            parse_setoption("setoption name Rating Source value Lichess  Blitz ").unwrap();
        assert_eq!(
            (n.as_str(), v.as_str(), raw.as_str()),
            ("Rating Source", "Lichess Blitz", "Lichess  Blitz")
        );
        assert_eq!(canonical_name("Elo"), "Rating");
        assert_eq!(canonical_value("Rapide et Blitz"), "Blitz");
    }

    #[test]
    fn python_int_of_float() {
        assert_eq!(py_int("1e3"), Some(1000));
        assert_eq!(py_int("-2.9"), Some(-2));
        assert_eq!(py_int("nan"), None);
        assert_eq!(py_int("inf"), None);
        assert_eq!(py_int("x"), None);
    }

    #[test]
    fn strength_texts() {
        assert_eq!(strength_text(1500.0, RatingSource::Fide), "E = 1500");
        assert_eq!(
            strength_text(1500.0, RatingSource::LichessBlitz),
            "E = 1500 (by convention: no conversion data below 1660)"
        );
        assert!(strength_text(1400.0, RatingSource::LichessBlitz).starts_with("E <= 1400"));
    }

    #[test]
    fn folders_are_hidden() {
        let t = hide_paths(
            "cannot open /home/anna/models/x.onnx in /home/anna/models",
            &["/home/anna/models"],
        );
        assert!(!t.contains("anna"));
    }
}
