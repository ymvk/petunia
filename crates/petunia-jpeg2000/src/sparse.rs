// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A table of zeros that takes memory for the parts written to.
//!
//! How many code-blocks a tile has is its header's word, and a header of a
//! hundred bytes can count millions. The tables with an entry for each are
//! kept in parts, and a part is made when an entry in it is first written, so
//! their memory grows with what the packets name.

/// The entries of a part.
const PART: usize = 1 << 10;

/// The entries a table holds in place. A precinct of two code-blocks a side
/// has a tag tree of five nodes, and an image has thousands of precincts.
const IN_PLACE: usize = 6;

/// Numbers that are all zero until written.
pub(crate) enum Sparse {
    /// A table small enough to be held in place, and its length.
    Small([u32; IN_PLACE], usize),
    /// The parts of a longer table, each empty until an entry in it is
    /// written, and the length of the table.
    Parts(Vec<Box<[u32]>>, usize),
}

impl Sparse {
    /// A table of `len` zeros.
    pub(crate) fn new(len: usize) -> Self {
        if len <= IN_PLACE {
            return Self::Small([0; IN_PLACE], len);
        }
        let mut parts = Vec::new();
        parts.resize_with(len.div_ceil(PART), Box::default);
        Self::Parts(parts, len)
    }

    pub(crate) fn len(&self) -> usize {
        let (Self::Small(_, len) | Self::Parts(_, len)) = self;
        *len
    }

    /// Entry `at`, or zero past the end of the table.
    #[inline]
    pub(crate) fn get(&self, at: usize) -> u32 {
        let entry = match self {
            Self::Small(all, _) => all.get(at),
            Self::Parts(parts, _) => parts.get(at / PART).and_then(|p| p.get(at % PART)),
        };
        entry.copied().unwrap_or(0)
    }

    /// Entry `at` for writing.
    ///
    /// # Panics
    ///
    /// When `at` is past the end of the table.
    #[inline]
    pub(crate) fn entry(&mut self, at: usize) -> &mut u32 {
        match self {
            Self::Small(all, len) => &mut all[..*len][at],
            Self::Parts(parts, len) => {
                let part = &mut parts[at / PART];
                if part.is_empty() {
                    *part = vec![0; (*len - at / PART * PART).min(PART)].into();
                }
                &mut part[at % PART]
            }
        }
    }

    /// The parts that take memory of their own.
    #[cfg(test)]
    pub(crate) fn made(&self) -> usize {
        match self {
            Self::Small(..) => 0,
            Self::Parts(parts, _) => parts.iter().filter(|p| !p.is_empty()).count(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_made_where_entries_are_written() {
        for (len, most) in [(0, 0), (1, 0), (IN_PLACE, 0), (IN_PLACE + 1, 1), (PART, 1), (PART + 1, 2), (5 * PART + 7, 3)] {
            let mut table = Sparse::new(len);
            assert_eq!((table.len(), table.made()), (len, 0));
            assert!((0..len + 3).all(|at| table.get(at) == 0));
            let written = [0, len / 2, len.saturating_sub(1)];
            for &at in written.iter().filter(|&&at| at < len) {
                *table.entry(at) += at as u32 + 1;
            }
            for at in 0..len + 3 {
                let times = written.iter().filter(|&&w| w == at && at < len).count() as u32;
                assert_eq!(table.get(at), times * (at as u32 + 1), "entry {at} of {len}");
            }
            assert_eq!(table.made(), most, "a table of {len}");
            let past = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| *table.entry(len)));
            assert!(past.is_err(), "an entry past the end of {len}");
        }
    }
}
