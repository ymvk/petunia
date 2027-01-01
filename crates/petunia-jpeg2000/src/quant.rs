// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Inverse quantization (Annex E).
//!
//! The entropy decoder emits sign-magnitude integers in the range
//! implied by the number of bit-planes coded. Before the inverse
//! wavelet transform, each subband coefficient is mapped back to
//! either an integer (reversible / 5-3 path) or a real number
//! approximated in fixed-point form (irreversible / 9-7 path).
//!
//! # The two quantization styles
//!
//! - **`QuantStyle::None`** is the reversible path. Step size is exactly 1
//!   in every subband, so the decoded magnitude is the coefficient itself.
//! - **`QuantStyle::ScalarDerived` and `ScalarExpounded`** are the
//!   irreversible 9-7 path. Each subband has a scalar step `Δb` decoded
//!   from an (ε, μ) exponent and mantissa pair packed in the QCD and QCC
//!   segments. The dequantized value is
//!   `q' = sign(q) * (|q| + 2^-Mb * r) * Δb * 2^(R_b - ε_b)`, where `r` is
//!   the reconstruction parameter, simplified here to its common 0.5
//!   default. Parameters beyond the codestream header, specifically the
//!   bit-depth R_b of the original samples, must be passed in.
//!
//! This module handles the ScalarDerived and ScalarExpounded cases by
//! computing the per-subband step in f32 from (ε, μ). The wavelet multiplies
//! each coefficient by it as it takes the coefficient in. The reversible path
//! has no step.

x86_v3_items! {
/// Irreversible step parameters for one subband, extracted from the
/// 16-bit `SPqcd` entry (ε in the high 5 bits, μ in the low 11).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepParams {
    pub epsilon: u8,
    pub mantissa: u16,
}

impl StepParams {
    /// Decode from the packed 16-bit `SPqcd_i` / `SPqcc_i` value as
    /// stored in QCD / QCC segments.
    pub fn from_packed(v: u16) -> Self {
        Self {
            epsilon: ((v >> 11) & 0x1F) as u8,
            mantissa: v & 0x7FF,
        }
    }

    /// Continuous step size for the irreversible 9-7 path,
    /// `Δ = 2^(R_b - ε) * (1 + μ / 2048)`, where `r_b` is the component
    /// bit-depth plus 1 for signed subband samples (Annex E.1.1 gives
    /// R_b = bit-depth for guard-free components).
    ///
    /// Callers typically pass `r_b = input_bit_depth + gain(subband)` where the
    /// gain is 0 / 1 / 2 for LL / (LH, HL) / HH at each DWT level.
    pub fn step_size(self, r_b: i32) -> f32 {
        let exp = r_b - self.epsilon as i32;
        let base = 1.0f32 + self.mantissa as f32 / 2048.0;
        base * exp2f(exp)
    }
}

/// `2^x` for integer x as f32, which avoids pulling in `libm`.
///
/// Works for any x that fits a finite f32 (about -126..=127).
fn exp2f(x: i32) -> f32 {
    if x >= 128 {
        f32::INFINITY
    } else if x <= -127 {
        0.0
    } else {
        f32::from_bits(((x + 127) as u32) << 23)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_params_round_trip() {
        // ε=5 -> 0b00101, μ=0x200 -> 0b001 0000 0000. Packed: 0x2A00.
        let packed = (5u16 << 11) | 0x200;
        let sp = StepParams::from_packed(packed);
        assert_eq!(sp.epsilon, 5);
        assert_eq!(sp.mantissa, 0x200);
    }

    #[test]
    fn step_size_base_at_zero_epsilon() {
        // ε=0, μ=0 -> Δ = 2^R_b * 1.0
        let sp = StepParams::from_packed(0);
        assert!((sp.step_size(0) - 1.0).abs() < 1e-6);
        assert!((sp.step_size(3) - 8.0).abs() < 1e-6);
    }

    #[test]
    fn step_size_mantissa_effect() {
        // ε=0, μ=1024 -> (1 + 0.5) * 2^0 = 1.5
        let packed = 1024u16;
        let sp = StepParams::from_packed(packed);
        assert!((sp.step_size(0) - 1.5).abs() < 1e-6);
    }
}
}
