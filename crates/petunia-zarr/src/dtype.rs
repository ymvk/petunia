// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Element types and fill values.

use petunia_core::{Error, Result};
use serde_json::Value;

/// The type of an array's elements. Decoded chunk bytes hold them in
/// little-endian order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    Bool,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float16,
    Float32,
    Float64,
}

/// The byte order of stored elements wider than one byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Endian {
    Little,
    Big,
}

impl DataType {
    /// The bytes one element takes.
    pub fn size(self) -> usize {
        match self {
            DataType::Bool | DataType::Int8 | DataType::UInt8 => 1,
            DataType::Int16 | DataType::UInt16 | DataType::Float16 => 2,
            DataType::Int32 | DataType::UInt32 | DataType::Float32 => 4,
            DataType::Int64 | DataType::UInt64 | DataType::Float64 => 8,
        }
    }

    /// The Zarr v3 name, as `data_type` gives it.
    pub fn v3_name(self) -> &'static str {
        match self {
            DataType::Bool => "bool",
            DataType::Int8 => "int8",
            DataType::Int16 => "int16",
            DataType::Int32 => "int32",
            DataType::Int64 => "int64",
            DataType::UInt8 => "uint8",
            DataType::UInt16 => "uint16",
            DataType::UInt32 => "uint32",
            DataType::UInt64 => "uint64",
            DataType::Float16 => "float16",
            DataType::Float32 => "float32",
            DataType::Float64 => "float64",
        }
    }

    /// The type a Zarr v3 `data_type` names.
    ///
    /// # Errors
    ///
    /// A name of a type this crate does not read, such as a complex or raw
    /// one.
    pub fn from_v3(name: &str) -> Result<Self> {
        Ok(match name {
            "bool" => DataType::Bool,
            "int8" => DataType::Int8,
            "int16" => DataType::Int16,
            "int32" => DataType::Int32,
            "int64" => DataType::Int64,
            "uint8" => DataType::UInt8,
            "uint16" => DataType::UInt16,
            "uint32" => DataType::UInt32,
            "uint64" => DataType::UInt64,
            "float16" => DataType::Float16,
            "float32" => DataType::Float32,
            "float64" => DataType::Float64,
            _ => return Err(Error::UnsupportedFormat(format!("zarr data type {name:?}"))),
        })
    }

    /// The type and byte order a Zarr v2 `dtype` such as `"<u2"` names. A
    /// one-byte type reads in either order.
    ///
    /// # Errors
    ///
    /// A structured type, a string type, or a kind or width this crate does
    /// not read.
    pub fn from_v2(dtype: &str) -> Result<(Self, Endian)> {
        let bad = || Error::UnsupportedFormat(format!("zarr v2 dtype {dtype:?}"));
        let mut chars = dtype.chars();
        let endian = match chars.next() {
            Some('<' | '|') => Endian::Little,
            Some('>') => Endian::Big,
            _ => return Err(bad()),
        };
        let rest = chars.as_str();
        let t = match rest {
            "b1" => DataType::Bool,
            "i1" => DataType::Int8,
            "i2" => DataType::Int16,
            "i4" => DataType::Int32,
            "i8" => DataType::Int64,
            "u1" => DataType::UInt8,
            "u2" => DataType::UInt16,
            "u4" => DataType::UInt32,
            "u8" => DataType::UInt64,
            "f2" => DataType::Float16,
            "f4" => DataType::Float32,
            "f8" => DataType::Float64,
            _ => return Err(bad()),
        };
        Ok((t, endian))
    }

    fn is_float(self) -> bool {
        matches!(self, DataType::Float16 | DataType::Float32 | DataType::Float64)
    }

    /// The little-endian bytes of one element of the fill value `v`. A v2
    /// `null` fill reads as zero.
    ///
    /// # Errors
    ///
    /// A value that is not one of this type, such as a number out of range,
    /// a fraction for an integer type, or a string other than the special
    /// float names and `0x` bit patterns.
    pub fn fill_bytes(self, v: &Value) -> Result<Vec<u8>> {
        let bad = || Error::InvalidFormat(format!("zarr fill value {v} for {}", self.v3_name()));
        let n = self.size();
        if v.is_null() {
            return Ok(vec![0; n]);
        }
        if let Value::Bool(b) = v {
            return match self {
                DataType::Bool => Ok(vec![u8::from(*b)]),
                _ => Err(bad()),
            };
        }
        if let Value::String(s) = v {
            if let Some(hex) = s.strip_prefix("0x") {
                let bits = u64::from_str_radix(hex, 16).map_err(|_| bad())?;
                if !self.is_float() || (n < 8 && bits >> (8 * n) != 0) {
                    return Err(bad());
                }
                return Ok(bits.to_le_bytes()[..n].to_vec());
            }
            let f = match s.as_str() {
                "NaN" => f64::NAN,
                "Infinity" => f64::INFINITY,
                "-Infinity" => f64::NEG_INFINITY,
                _ => return Err(bad()),
            };
            return match self {
                // The format names one bit pattern, and a cast may hand back a
                // NaN of either sign.
                DataType::Float32 if f.is_nan() => Ok(f32::NAN.to_le_bytes().to_vec()),
                DataType::Float32 => Ok((f as f32).to_le_bytes().to_vec()),
                DataType::Float64 => Ok(f.to_le_bytes().to_vec()),
                DataType::Float16 => Ok(f16_bits(f).to_le_bytes().to_vec()),
                _ => Err(bad()),
            };
        }
        let Value::Number(num) = v else {
            return Err(bad());
        };
        if self.is_float() {
            let f = num.as_f64().ok_or_else(bad)?;
            return Ok(match self {
                DataType::Float32 => (f as f32).to_le_bytes().to_vec(),
                DataType::Float64 => f.to_le_bytes().to_vec(),
                _ => f16_bits(f).to_le_bytes().to_vec(),
            });
        }
        if self == DataType::Bool {
            return match num.as_u64() {
                Some(b @ (0 | 1)) => Ok(vec![b as u8]),
                _ => Err(bad()),
            };
        }
        let signed = matches!(self, DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64);
        let bits = if signed {
            let i = num.as_i64().ok_or_else(bad)?;
            let lo = -(1i128 << (8 * n - 1));
            if i128::from(i) < lo || i128::from(i) >= -lo {
                return Err(bad());
            }
            i as u64
        } else {
            let u = num.as_u64().ok_or_else(bad)?;
            if n < 8 && u >> (8 * n) != 0 {
                return Err(bad());
            }
            u
        };
        Ok(bits.to_le_bytes()[..n].to_vec())
    }
}

impl DataType {
    /// The fill value whose little-endian bytes are `fill`, as `fill_value`
    /// gives it in v3 metadata.
    pub fn fill_json(self, fill: &[u8]) -> Value {
        let mut b = [0u8; 8];
        b[..fill.len().min(8)].copy_from_slice(&fill[..fill.len().min(8)]);
        let u = u64::from_le_bytes(b);
        let float = |f: f64| {
            if f.is_nan() {
                Value::from("NaN")
            } else if f.is_infinite() {
                Value::from(if f > 0.0 { "Infinity" } else { "-Infinity" })
            } else {
                Value::from(f)
            }
        };
        match self {
            DataType::Bool => Value::Bool(u != 0),
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => Value::from(u),
            DataType::Int8 => Value::from(u as u8 as i8),
            DataType::Int16 => Value::from(u as u16 as i16),
            DataType::Int32 => Value::from(u as u32 as i32),
            DataType::Int64 => Value::from(u as i64),
            DataType::Float32 => float(f64::from(f32::from_bits(u as u32))),
            DataType::Float64 => float(f64::from_bits(u)),
            DataType::Float16 => Value::from(format!("0x{:04x}", u as u16)),
        }
    }
}

/// The IEEE half-precision bits nearest `f`, rounding to even.
fn f16_bits(f: f64) -> u16 {
    let x = f as f32;
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    let rounded = man + 0xfff + ((man >> 13) & 1);
    let (e, m) = if rounded & 0x80_0000 != 0 { (e + 1, 0) } else { (e, rounded >> 13) };
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    sign | ((e as u16) << 10) | m as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn v2_names_carry_their_byte_order() {
        assert_eq!(DataType::from_v2("<u2").unwrap(), (DataType::UInt16, Endian::Little));
        assert_eq!(DataType::from_v2(">i4").unwrap(), (DataType::Int32, Endian::Big));
        assert_eq!(DataType::from_v2("|u1").unwrap(), (DataType::UInt8, Endian::Little));
        assert_eq!(DataType::from_v2(">u1").unwrap(), (DataType::UInt8, Endian::Big));
        assert!(DataType::from_v2("<c8").is_err());
        assert!(DataType::from_v2("u2").is_err());
    }

    #[test]
    fn fill_values_take_every_spelling() {
        assert_eq!(DataType::UInt16.fill_bytes(&json!(258)).unwrap(), [2, 1]);
        assert_eq!(DataType::Int8.fill_bytes(&json!(-1)).unwrap(), [0xff]);
        assert!(DataType::Int8.fill_bytes(&json!(128)).is_err());
        assert!(DataType::UInt8.fill_bytes(&json!(256)).is_err());
        assert_eq!(DataType::Float32.fill_bytes(&json!("NaN")).unwrap(), f32::NAN.to_le_bytes());
        assert_eq!(DataType::Float64.fill_bytes(&json!(0.5)).unwrap(), 0.5f64.to_le_bytes());
        assert_eq!(DataType::Float32.fill_bytes(&json!("0x7fc00001")).unwrap(), 0x7fc0_0001u32.to_le_bytes());
        assert_eq!(DataType::Bool.fill_bytes(&json!(true)).unwrap(), [1]);
        assert_eq!(DataType::UInt32.fill_bytes(&Value::Null).unwrap(), [0; 4]);
        assert_eq!(DataType::Float16.fill_bytes(&json!(1.0)).unwrap(), 0x3c00u16.to_le_bytes());
        assert_eq!(DataType::Float16.fill_bytes(&json!(-2.5)).unwrap(), 0xc100u16.to_le_bytes());
        assert_eq!(DataType::Float16.fill_bytes(&json!("Infinity")).unwrap(), 0x7c00u16.to_le_bytes());
    }
}
