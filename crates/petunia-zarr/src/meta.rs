// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Array metadata, from a Zarr v3 `zarr.json` or a Zarr v2 `.zarray`, and
//! chunk keys.

use petunia_core::{Error, Result};
use serde_json::Value;

use crate::codec::CodecChain;
use crate::dtype::DataType;

/// How a chunk's grid position becomes its key under the array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkKeys {
    /// `c`, then the indices, each after `sep`, as in `c/1/2`.
    Default { sep: char },
    /// The indices joined by `sep`, as in `1.2`, and `0` for an array of rank 0.
    V2 { sep: char },
}

impl ChunkKeys {
    /// The key of the chunk at grid position `idx`.
    pub fn key(&self, idx: &[u64]) -> String {
        use std::fmt::Write;
        let mut k = String::new();
        match *self {
            ChunkKeys::Default { sep } => {
                k.push('c');
                for i in idx {
                    k.push(sep);
                    let _ = write!(k, "{i}");
                }
            }
            ChunkKeys::V2 { sep } => {
                if idx.is_empty() {
                    k.push('0');
                }
                for (n, i) in idx.iter().enumerate() {
                    if n > 0 {
                        k.push(sep);
                    }
                    let _ = write!(k, "{i}");
                }
            }
        }
        k
    }
}

/// What a reader needs of an array's metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrayMeta {
    /// 2 or 3.
    pub zarr_format: u8,
    pub shape: Vec<u64>,
    /// The shape of the grid's chunks, which for a sharded array are shards.
    pub chunk_shape: Vec<u64>,
    pub data_type: DataType,
    /// One element of the fill value, in little-endian bytes.
    pub fill: Vec<u8>,
    pub keys: ChunkKeys,
    pub codecs: CodecChain,
    /// The v3 `dimension_names`, when given.
    pub dimension_names: Option<Vec<Option<String>>>,
}

fn bad(what: impl std::fmt::Display) -> Error {
    Error::InvalidFormat(format!("zarr array metadata: {what}"))
}

fn u64_list(v: Option<&Value>, what: &str) -> Result<Vec<u64>> {
    v.and_then(Value::as_array)
        .and_then(|a| a.iter().map(Value::as_u64).collect())
        .ok_or_else(|| bad(format!("{what} is not a list of whole numbers")))
}

fn separator(c: Option<&Value>, default: char) -> Result<char> {
    match c.and_then(|c| c.get("separator")).and_then(Value::as_str) {
        None => Ok(default),
        Some("/") => Ok('/'),
        Some(".") => Ok('.'),
        Some(s) => Err(bad(format!("chunk key separator {s:?}"))),
    }
}

impl ArrayMeta {
    /// The metadata of a v3 `zarr.json` document.
    ///
    /// # Errors
    ///
    /// A document that is not an array's, a grid other than the regular one,
    /// storage transformers, and the errors of the data type, the fill value
    /// and the codecs.
    pub fn from_v3(doc: &Value) -> Result<Self> {
        if doc.get("zarr_format").and_then(Value::as_u64) != Some(3) {
            return Err(bad("zarr_format is not 3"));
        }
        if doc.get("node_type").and_then(Value::as_str) != Some("array") {
            return Err(bad("node_type is not array"));
        }
        let shape = u64_list(doc.get("shape"), "shape")?;
        let name = doc
            .get("data_type")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::UnsupportedFormat(format!("zarr data type {}", doc.get("data_type").unwrap_or(&Value::Null))))?;
        let data_type = DataType::from_v3(name)?;
        let grid = doc.get("chunk_grid").ok_or_else(|| bad("no chunk_grid"))?;
        if grid.get("name").and_then(Value::as_str) != Some("regular") {
            return Err(Error::UnsupportedFormat(format!("zarr chunk grid {}", grid.get("name").unwrap_or(&Value::Null))));
        }
        let chunk_shape = u64_list(grid.get("configuration").and_then(|c| c.get("chunk_shape")), "chunk_shape")?;
        let keys = match doc.get("chunk_key_encoding") {
            None => ChunkKeys::Default { sep: '/' },
            Some(k) => {
                let c = k.get("configuration");
                match k.get("name").and_then(Value::as_str) {
                    Some("default") => ChunkKeys::Default { sep: separator(c, '/')? },
                    Some("v2") => ChunkKeys::V2 { sep: separator(c, '.')? },
                    _ => return Err(Error::UnsupportedFormat(format!("zarr chunk key encoding {k}"))),
                }
            }
        };
        if doc.get("storage_transformers").and_then(Value::as_array).is_some_and(|a| !a.is_empty()) {
            return Err(Error::UnsupportedFormat("zarr storage transformers".into()));
        }
        let fill = data_type.fill_bytes(doc.get("fill_value").unwrap_or(&Value::Null))?;
        let codecs = CodecChain::from_v3(doc.get("codecs").ok_or_else(|| bad("no codecs"))?)?;
        let dimension_names = doc.get("dimension_names").and_then(Value::as_array).map(|a| {
            a.iter().map(|v| v.as_str().map(str::to_string)).collect()
        });
        let meta = ArrayMeta { zarr_format: 3, shape, chunk_shape, data_type, fill, keys, codecs, dimension_names };
        meta.check()?;
        Ok(meta)
    }

    /// The metadata of a v2 `.zarray` document.
    ///
    /// # Errors
    ///
    /// A document without the v2 fields, filters, and the errors of the data
    /// type, the fill value and the compressor.
    pub fn from_v2(doc: &Value) -> Result<Self> {
        if doc.get("zarr_format").and_then(Value::as_u64) != Some(2) {
            return Err(bad("zarr_format is not 2"));
        }
        let shape = u64_list(doc.get("shape"), "shape")?;
        let chunk_shape = u64_list(doc.get("chunks"), "chunks")?;
        let dtype = doc.get("dtype").and_then(Value::as_str).ok_or_else(|| {
            Error::UnsupportedFormat(format!("zarr v2 dtype {}", doc.get("dtype").unwrap_or(&Value::Null)))
        })?;
        let (data_type, endian) = DataType::from_v2(dtype)?;
        let order = doc.get("order").and_then(Value::as_str).unwrap_or("C");
        let codecs = CodecChain::from_v2(
            shape.len(),
            order,
            doc.get("filters").unwrap_or(&Value::Null),
            doc.get("compressor").unwrap_or(&Value::Null),
            endian,
            data_type.size(),
        )?;
        let sep = match doc.get("dimension_separator").and_then(Value::as_str) {
            None | Some(".") => '.',
            Some("/") => '/',
            Some(s) => return Err(bad(format!("dimension_separator {s:?}"))),
        };
        let fill = data_type.fill_bytes(doc.get("fill_value").unwrap_or(&Value::Null))?;
        let meta = ArrayMeta {
            zarr_format: 2,
            shape,
            chunk_shape,
            data_type,
            fill,
            keys: ChunkKeys::V2 { sep },
            codecs,
            dimension_names: None,
        };
        meta.check()?;
        Ok(meta)
    }

    fn check(&self) -> Result<()> {
        let rank = self.shape.len();
        if self.chunk_shape.len() != rank {
            return Err(bad(format!("chunk shape {:?} for an array of rank {rank}", self.chunk_shape)));
        }
        if self.chunk_shape.contains(&0) {
            return Err(bad("a chunk of no elements"));
        }
        // Past this, the products of the shapes below are taken unchecked.
        let bytes_of = |shape: &[u64], each: usize| {
            shape.iter().try_fold(each as u64, |n, &s| n.checked_mul(s)).filter(|&n| n <= isize::MAX as u64)
        };
        if bytes_of(&self.chunk_shape, self.element_size()).is_none() {
            return Err(bad(format!("a chunk of shape {:?} is too large", self.chunk_shape)));
        }
        if let Some(order) = &self.codecs.transpose
            && order.len() != rank
        {
            return Err(bad(format!("transpose order {order:?} for rank {rank}")));
        }
        if let Some(s) = self.codecs.sharding() {
            if s.chunk_shape.len() != rank || s.chunk_shape.contains(&0) {
                return Err(bad(format!("inner chunk shape {:?}", s.chunk_shape)));
            }
            if s.chunk_shape.iter().zip(&self.chunk_shape).any(|(i, o)| o % i != 0) {
                return Err(bad(format!("inner chunks {:?} do not divide shards {:?}", s.chunk_shape, self.chunk_shape)));
            }
            let per: Vec<u64> = self.chunk_shape.iter().zip(&s.chunk_shape).map(|(o, i)| o / i).collect();
            if bytes_of(&per, 16).is_none() {
                return Err(bad(format!("a shard of {per:?} inner chunks is too large")));
            }
            if s.codecs.sharding().is_some() {
                return Err(Error::UnsupportedFormat("zarr shards inside shards".into()));
            }
        }
        if let Some(names) = &self.dimension_names
            && names.len() != rank
        {
            return Err(bad(format!("{} dimension names for rank {rank}", names.len())));
        }
        Ok(())
    }

    /// A v3 array of `shape` in chunks of `chunk_shape`, with chunk keys
    /// `c/0/1`, its fill value zero.
    pub fn new_v3(
        shape: Vec<u64>,
        chunk_shape: Vec<u64>,
        data_type: DataType,
        codecs: CodecChain,
        dimension_names: Option<Vec<Option<String>>>,
    ) -> Result<Self> {
        let meta = ArrayMeta {
            zarr_format: 3,
            fill: vec![0; data_type.size()],
            shape,
            chunk_shape,
            data_type,
            keys: ChunkKeys::Default { sep: '/' },
            codecs,
            dimension_names,
        };
        meta.check()?;
        Ok(meta)
    }

    /// The metadata as a v3 `zarr.json` document, with `attributes` when
    /// given.
    ///
    /// # Errors
    ///
    /// Metadata read from a v2 `.zarray`, which this writes only as v3.
    pub fn to_v3(&self, attributes: Option<&serde_json::Map<String, Value>>) -> Result<Value> {
        use serde_json::json;
        let keys = match self.keys {
            ChunkKeys::Default { sep } => json!({"name": "default", "configuration": {"separator": sep.to_string()}}),
            ChunkKeys::V2 { sep } => json!({"name": "v2", "configuration": {"separator": sep.to_string()}}),
        };
        let mut doc = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": self.shape,
            "data_type": self.data_type.v3_name(),
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": self.chunk_shape}},
            "chunk_key_encoding": keys,
            "fill_value": self.data_type.fill_json(&self.fill),
            "codecs": self.codecs.to_v3(),
        });
        if let Some(attrs) = attributes {
            doc["attributes"] = Value::Object(attrs.clone());
        }
        if let Some(names) = &self.dimension_names {
            doc["dimension_names"] = json!(names);
        }
        Ok(doc)
    }

    /// The shape of the unit one decode yields, the inner chunk of a sharded
    /// array and the chunk of any other.
    pub fn read_chunk_shape(&self) -> &[u64] {
        match self.codecs.sharding() {
            Some(s) => &s.chunk_shape,
            None => &self.chunk_shape,
        }
    }

    /// The decoded bytes of one element.
    pub fn element_size(&self) -> usize {
        self.data_type.size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{BytesCodec, ToBytes};
    use crate::dtype::Endian;
    use serde_json::json;

    #[test]
    fn keys_follow_their_encoding() {
        assert_eq!(ChunkKeys::Default { sep: '/' }.key(&[0, 1, 2]), "c/0/1/2");
        assert_eq!(ChunkKeys::Default { sep: '.' }.key(&[3]), "c.3");
        assert_eq!(ChunkKeys::Default { sep: '/' }.key(&[]), "c");
        assert_eq!(ChunkKeys::V2 { sep: '.' }.key(&[1, 2]), "1.2");
        assert_eq!(ChunkKeys::V2 { sep: '/' }.key(&[1, 2]), "1/2");
        assert_eq!(ChunkKeys::V2 { sep: '.' }.key(&[]), "0");
    }

    #[test]
    fn v3_and_v2_documents_parse() {
        let v3 = ArrayMeta::from_v3(&json!({
            "zarr_format": 3, "node_type": "array", "shape": [10, 20], "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4, 8]}},
            "chunk_key_encoding": {"name": "default"}, "fill_value": 7,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "zstd", "configuration": {"level": 0}}],
            "dimension_names": ["y", "x"]
        }))
        .unwrap();
        assert_eq!(v3.chunk_shape, [4, 8]);
        assert_eq!(v3.fill, [7, 0]);
        assert_eq!(v3.keys, ChunkKeys::Default { sep: '/' });
        assert_eq!(v3.dimension_names, Some(vec![Some("y".into()), Some("x".into())]));
        let v2 = ArrayMeta::from_v2(&json!({
            "zarr_format": 2, "shape": [1, 3, 1, 100, 200], "chunks": [1, 1, 1, 64, 64], "dtype": ">u2",
            "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0},
            "fill_value": 0, "filters": null, "order": "C", "dimension_separator": "/"
        }))
        .unwrap();
        assert_eq!(v2.keys, ChunkKeys::V2 { sep: '/' });
        assert_eq!(v2.codecs.to_bytes, ToBytes::Bytes(Some(Endian::Big)));
        assert!(matches!(v2.codecs.bytes[..], [BytesCodec::Blosc(_)]));
        let mut bad = json!({"zarr_format": 2, "shape": [4], "chunks": [2], "dtype": "<u1", "compressor": null,
            "fill_value": 0, "filters": [{"id": "delta"}], "order": "C"});
        assert!(ArrayMeta::from_v2(&bad).is_err());
        bad["filters"] = Value::Null;
        bad["chunks"] = json!([2, 2]);
        assert!(ArrayMeta::from_v2(&bad).is_err());
    }
}
