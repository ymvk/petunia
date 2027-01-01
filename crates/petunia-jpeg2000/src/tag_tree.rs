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
use crate::bit_reader::BitReader;
use crate::error::Result;
use crate::sparse::Sparse;

/// Bit 31 of a node entry marks that its true value has been decoded.
const COMPLETED: u32 = 1 << 31;
const VALUE_MASK: u32 = !COMPLETED;

const MAX_DEPTH: usize = 16;

/// Where the levels of a tag tree lie in its nodes, the same for every tree of
/// one size.
#[derive(Clone, Copy)]
pub(crate) struct Levels {
    /// `(offset into the nodes, width)` of each level, root (1 node) first and
    /// leaves (`leaf_w x leaf_h` nodes) last. Only `0..depth` are valid.
    at: [(u32, u32); MAX_DEPTH],
    depth: usize,
    /// The nodes of all levels.
    nodes: usize,
}

impl Levels {
    pub(crate) fn of(leaf_w: u32, leaf_h: u32) -> Self {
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
        let mut at = [(0u32, 0u32); MAX_DEPTH];
        let mut total = 0u32;
        for lvl in 0..depth {
            let (lw, lh) = dims[depth - 1 - lvl];
            at[lvl] = (total, lw);
            total += lw * lh;
        }
        Self { at, depth, nodes: total as usize }
    }
}

/// A tag tree over a grid of leaves. Its nodes take memory once one near them
/// has been read.
pub struct TagTree {
    /// Node values of every level in one buffer, root level first, each level
    /// row-major. Bit 31 is the completion flag; bits 0..31 hold the value.
    nodes: Sparse,
    leaf_w: u32,
    leaf_h: u32,
}

impl TagTree {
    /// A tree of `leaf_w x leaf_h` leaves, whose levels are `levels`.
    pub(crate) fn with_levels(levels: &Levels, leaf_w: u32, leaf_h: u32) -> Self {
        Self { nodes: Sparse::new(levels.nodes), leaf_w, leaf_h }
    }

    /// The value of leaf `(x, y)` in a tree whose levels are `levels`. It is the
    /// first `v` for which [`Self::ruled_out`] at `v + 1` says no when asked with
    /// 1, 2 and so on, with the same bits read in the same order.
    pub(crate) fn value_in(&mut self, levels: &Levels, br: &mut BitReader, x: u32, y: u32) -> Result<u32> {
        debug_assert!(x < self.leaf_w && y < self.leaf_h);
        let depth = levels.depth;
        let mut low = 0;
        for (lvl, &(offset, w)) in levels.at[..depth].iter().enumerate() {
            let shift = depth - 1 - lvl;
            let node = self.nodes.entry((offset + (y >> shift) * w + (x >> shift)) as usize);
            low = (*node & VALUE_MASK).max(low);
            if *node & COMPLETED == 0 {
                low += br.zeros_before_one()?;
            }
            *node = low | COMPLETED;
        }
        Ok(low)
    }

    /// Ask whether the value of leaf `(x, y)` is below `t`, in a tree whose levels
    /// are `levels`. `None` when it is. When it is not, how many levels above the
    /// leaf the node stands that says so. No leaf under that node is below `t`,
    /// and asking for one reads no bits and changes nothing.
    #[inline(never)] // see the crate root
    pub(crate) fn ruled_out(
        &mut self,
        levels: &Levels,
        br: &mut BitReader,
        x: u32,
        y: u32,
        t: u32,
    ) -> Result<Option<u32>> {
        debug_assert!(x < self.leaf_w);
        debug_assert!(y < self.leaf_h);
        #[cfg(test)]
        crate::recycle::ASKED.set(crate::recycle::ASKED.get() + 1);
        let depth = levels.depth;
        // Walk from root to leaf, coding increments into each node's running
        // value until we either hit the leaf or exceed `t`. The parent value
        // is an inherited lower bound.
        let mut min_val: u32 = 0;
        for lvl in 0..depth {
            let (offset, w) = levels.at[lvl];
            let shift = depth - 1 - lvl;
            let node = self.nodes.entry((offset + (y >> shift) * w + (x >> shift)) as usize);
            let mut done = (*node & COMPLETED) != 0;
            let mut v = (*node & VALUE_MASK).max(min_val);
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
            *node = v | if done { COMPLETED } else { 0 };
            min_val = v;
            if min_val >= t {
                return Ok(Some(shift as u32));
            }
        }
        Ok(None)
    }
}

/// The questions the packet header reader's twin puts to a tree, which holds
/// no levels for it.
#[cfg(test)]
impl TagTree {
    pub(crate) fn new(leaf_w: u32, leaf_h: u32) -> Self {
        Self::with_levels(&Levels::of(leaf_w, leaf_h), leaf_w, leaf_h)
    }

    /// Whether the value of leaf `(x, y)` is below `t`, the standard's "value is
    /// less than threshold".
    pub(crate) fn decode(&mut self, br: &mut BitReader, x: u32, y: u32, t: u32) -> Result<bool> {
        Ok(self.ruled_out(&Levels::of(self.leaf_w, self.leaf_h), br, x, y, t)?.is_none())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_tree_with_right_levels() {
        // 8x8 leaves -> levels of size 8x8, 4x4, 2x2, 1x1.
        let levels = Levels::of(8, 8);
        assert_eq!(&levels.at[..levels.depth], &[(0, 1), (1, 2), (5, 4), (21, 8)]);
        assert_eq!(TagTree::new(8, 8).nodes.len(), 1 + 4 + 16 + 64);
    }

    #[test]
    fn single_leaf_tree_is_one_level() {
        let levels = Levels::of(1, 1);
        assert_eq!(&levels.at[..levels.depth], &[(0, 1)]);
        assert_eq!(TagTree::new(1, 1).nodes.len(), 1);
    }
}
}
