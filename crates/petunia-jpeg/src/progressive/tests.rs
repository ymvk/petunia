// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

use super::*;
use crate::markers::ScanComp;

#[test]
fn a_refinement_adds_one_bit_to_those_before() {
    let scan = |ss, ah, al| Scan { comps: vec![ScanComp { comp: 0, td: 0, ta: 0 }], ss, se: if ss == 0 { 0 } else { 63 }, ah, al };
    let order = |scans: &[Scan]| {
        let mut reached = vec![[-1i8; 64]; 1];
        scans.iter().all(|s| in_order(s, &mut reached))
    };
    assert!(order(&[scan(0, 0, 2), scan(1, 0, 2), scan(1, 2, 1), scan(0, 2, 1), scan(1, 1, 0), scan(0, 1, 0)]));
    // A bit left out, none added, and one taken back.
    for al in [0, 2, 3] {
        assert!(!order(&[scan(0, 0, 2), scan(0, 2, al)]), "from 2 to {al}");
    }
}

#[test]
fn a_refinement_codes_a_new_coefficient_with_one_bit() {
    // The codes 0, 10 and 110, for a size of 1, a size of 2 and the end of
    // the block.
    let mut counts = [0u8; 16];
    counts[..3].fill(1);
    let table = HuffTable::shared(&counts, &[0x01, 0x02, 0x00], true).unwrap();
    // One coefficient, its sign bit, the end of the block and padding.
    for (data, broken) in [([0b0111_0111u8, 0xFE], false), ([0b1011_1011, 0xFE], true)] {
        let mut bits = Bits::new(&data, 0);
        let (mut blk, mut fill, mut eobrun) = ([0i16; 64], 0u64, 0u32);
        ac_refine(&mut bits, &table, &mut blk, &mut fill, 1, 63, 0, &mut eobrun).unwrap();
        assert_eq!((blk[UNZIGZAG[1]], fill, eobrun), (1, 2, 0));
        assert_eq!(bits.faulted(), broken);
    }
}
