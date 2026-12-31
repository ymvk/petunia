// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tag tree (Annex B.10.2).
//!
//! A tag tree is a quad-tree-like structure used inside packet
//! headers to code values that are monotonically non-decreasing
//! across levels. Each code-block in a precinct has two tag trees
//! associated with it.
//!
//! - **Inclusion** encodes the layer number at which a code-block first
//!   appears, meaning the layer where it enters a packet.
//! - **Zero-bit-plane** encodes the number of most-significant bit-planes
//!   that are identically zero for the first layer a code-block appears in.
//!
//! Values are decoded against a rising threshold. The packet header reader
//! asks whether a leaf's value is at most `t` for increasing `t` until the
//! answer is yes. A later query for the same leaf resumes where the last one
//! stopped, so the total bits read is bounded by the true value plus the tree
//! depth.

x86_v3_items! {
use smallvec::SmallVec;

use crate::bit_reader::BitReader;
use crate::error::Result;

/// Bit 31 of a node entry marks that its true value has been decoded.
const COMPLETED: u32 = 1 << 31;
const VALUE_MASK: u32 = !COMPLETED;

/// Maximum tree depth supported inline (16 levels covers up to 32768 x 32768
/// code-blocks in one precinct).
const MAX_DEPTH: usize = 16;

/// An empty tree with no nodes, which allocates nothing; a placeholder while
/// a real tree is moved out.
pub struct TagTree {
    /// Node values of every level in one buffer, root level first, each level
    /// row-major. Bit 31 is the completion flag; bits 0..31 hold the value.
    nodes: SmallVec<[u32; 16]>,
    /// `(offset into nodes, width)` of each level, root (1 node) first and
    /// leaves (`leaf_w x leaf_h` nodes) last. Only `0..depth` are valid.
    levels: [(usize, u32); MAX_DEPTH],
    depth: u8,
    leaf_w: u32,
    leaf_h: u32,
}

impl Default for TagTree {
    fn default() -> Self {
        Self {
            nodes: SmallVec::new(),
            levels: [(0, 0); MAX_DEPTH],
            depth: 0,
            leaf_w: 0,
            leaf_h: 0,
        }
    }
}

impl TagTree {
    /// Whether this is the empty tree of [`TagTree::default`], which stands
    /// in a precinct until a packet has data for it.
    pub(crate) fn is_unbuilt(&self) -> bool {
        self.depth == 0
    }

    pub fn new(leaf_w: u32, leaf_h: u32) -> Self {
        // Level sizes leaves first, then flipped so index 0 is the root.
        let mut dims = [(0u32, 0u32); MAX_DEPTH];
        let mut depth = 0usize;
        let mut w = leaf_w.max(1);
        let mut h = leaf_h.max(1);
        loop {
            dims[depth] = (w, h);
            depth += 1;
            if w == 1 && h == 1 {
                break;
            }
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        let mut levels = [(0usize, 0u32); MAX_DEPTH];
        let mut total = 0usize;
        for lvl in 0..depth {
            let (lw, lh) = dims[depth - 1 - lvl];
            levels[lvl] = (total, lw);
            total += lw as usize * lh as usize;
        }
        let mut nodes = SmallVec::with_capacity(total);
        nodes.resize(total, 0);
        Self {
            nodes,
            levels,
            depth: depth as u8,
            leaf_w,
            leaf_h,
        }
    }

    /// The value of leaf `(x, y)`: the first `v` for which [`Self::decode`] at `v + 1` says yes when asked with 1, 2 and so
    /// on, with the same bits read in the same order.
    pub fn value(&mut self, br: &mut BitReader, x: u32, y: u32) -> Result<u32> {
        debug_assert!(x < self.leaf_w && y < self.leaf_h);
        let depth = self.depth as usize;
        let mut low = 0;
        for (lvl, &(offset, w)) in self.levels[..depth].iter().enumerate() {
            let shift = depth - 1 - lvl;
            let node = &mut self.nodes[offset + ((y >> shift) * w + (x >> shift)) as usize];
            low = (*node & VALUE_MASK).max(low);
            if *node & COMPLETED == 0 {
                low += br.zeros_before_one()?;
            }
            *node = low | COMPLETED;
        }
        Ok(low)
    }

    /// Decode the tree for leaf `(x, y)` against threshold `t`.
    ///
    /// Returns `true` iff the leaf's value is <= `t - 1` (i.e. `< t`),
    /// following the spec's "value is less than threshold" interrogation.
    pub fn decode(
        &mut self,
        br: &mut BitReader,
        x: u32,
        y: u32,
        t: u32,
    ) -> Result<bool> {
        debug_assert!(x < self.leaf_w);
        debug_assert!(y < self.leaf_h);
        let depth = self.depth as usize;
        // Walk from root to leaf, coding increments into each node's running
        // value until we either hit the leaf or exceed `t`. The parent value
        // is an inherited lower bound.
        let mut min_val: u32 = 0;
        for lvl in 0..depth {
            let (offset, w) = self.levels[lvl];
            let shift = depth - 1 - lvl;
            let idx = offset + ((y >> shift) * w + (x >> shift)) as usize;
            let entry = self.nodes[idx];
            let mut done = (entry & COMPLETED) != 0;
            let mut v = (entry & VALUE_MASK).max(min_val);
            while !done && v < t {
                let bit = br.read_bit()?;
                if bit == 0 {
                    // Value increments - not yet reached actual.
                    v += 1;
                } else {
                    // Value equals the accumulated threshold.
                    done = true;
                }
            }
            self.nodes[idx] = v | if done { COMPLETED } else { 0 };
            min_val = v;
            if min_val >= t {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_tree_with_right_levels() {
        // 8x8 leaves -> levels of size 8x8, 4x4, 2x2, 1x1.
        let tt = TagTree::new(8, 8);
        assert_eq!(&tt.levels[..tt.depth as usize], &[(0, 1), (1, 2), (5, 4), (21, 8)]);
        assert_eq!(tt.nodes.len(), 1 + 4 + 16 + 64);
    }

    #[test]
    fn single_leaf_tree_is_one_level() {
        let tt = TagTree::new(1, 1);
        assert_eq!(&tt.levels[..tt.depth as usize], &[(0, 1)]);
        assert_eq!(tt.nodes.len(), 1);
    }
}
}
