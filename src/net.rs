// SPDX-License-Identifier: AGPL-3.0-only

//! Network B through tract: body, policy heads, value head; CPU, Metal, CUDA (lot 3).
//!
//! The signatures follow docs/CONTRACT.md ("`src/net.rs` API"). Until lot 3
//! fills the bodies, every call returns `NetError::Unavailable`, so the
//! search (lot 5) and the level (lot 7) can be written against them.

use std::fmt;
use std::path::Path;

/// Where the graphs run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Metal,
    Cuda,
}

/// Fields of `toby2_b.meta.json` that the host needs.
#[derive(Clone, Debug, PartialEq)]
pub struct NetMeta {
    /// lc0 input format of the planes (`meta.lc0_input_format`).
    pub lc0_input_format: u32,
    /// Width of a token (E).
    pub embedding: usize,
}

/// Body output, `[batch, 64, E]`.
#[derive(Clone, Debug)]
pub struct Tokens {
    batch: usize,
    embedding: usize,
    data: Vec<f32>,
}

impl Tokens {
    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn embedding(&self) -> usize {
        self.embedding
    }

    /// Row-major `[batch, 64, E]` values.
    pub fn data(&self) -> &[f32] {
        &self.data
    }
}

/// Outputs of the policy graph for one position, in the reference order.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyOut {
    pub logits: Vec<f32>,
    pub wdl: [f32; 3],
}

#[derive(Debug)]
pub enum NetError {
    /// The network code is not written yet (lot 3).
    Unavailable,
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NetError::Unavailable => write!(f, "network not available"),
        }
    }
}

impl std::error::Error for NetError {}

/// Network B, shared between threads (`Send + Sync`).
#[derive(Debug)]
pub struct Net {
    meta: NetMeta,
}

impl Net {
    /// Reads the three graphs and the meta from `dir`, checks their sha256.
    pub fn load(_dir: &Path, _device: Device, _threads: usize) -> Result<Net, NetError> {
        Err(NetError::Unavailable)
    }

    pub fn meta(&self) -> &NetMeta {
        &self.meta
    }

    /// `planes`: batch * 112 * 64, `extra`: batch * 36.
    pub fn body(&self, _planes: &[f32], _extra: &[f32], _batch: usize) -> Result<Tokens, NetError> {
        Err(NetError::Unavailable)
    }

    /// Heads of position `index` of `tokens`; `fr`: idx.len() * 31.
    #[allow(clippy::too_many_arguments)]
    pub fn policy(
        &self,
        _tokens: &Tokens,
        _index: usize,
        _idx: &[i64],
        _sqf: &[i64],
        _sqt: &[i64],
        _fr: &[f32],
        _summ: &[f32; 6],
    ) -> Result<PolicyOut, NetError> {
        Err(NetError::Unavailable)
    }

    /// Value head on every position of `tokens`; `summ`: batch * 6.
    pub fn value(&self, _tokens: &Tokens, _summ: &[f32]) -> Result<Vec<[f32; 3]>, NetError> {
        Err(NetError::Unavailable)
    }
}
