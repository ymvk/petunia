// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The `DPUfsImport` attribute tree.
//!
//! An iSyntax file opens with a plain-text XML header, terminated by a single
//! `0x04` byte, and everything after that is binary pixel data. The header is a
//! DICOM-keyed attribute tree.
//!
//! ```text
//! <DataObject ObjectType="DPUfsImport">
//!   <Attribute Name="PIM_DP_UFS_BARCODE" Group="0x301d" Element="0x1002"
//!              PMSVR="IString">RFAxOC0yMzIxQg==</Attribute>
//!   <Attribute Name="PIM_DP_SCANNED_IMAGES" PMSVR="IDataObjectArray">
//!     <Array>
//!       <DataObject ObjectType="DPScannedImage"> .. </DataObject>
//!     </Array>
//!   </Attribute>
//! </DataObject>
//! ```
//!
//! `PMSVR` is the value type, and `IDataObjectArray` is the only one that
//! nests.
//!
//! # Why this is hand-rolled
//!
//! `petunia-philips` already reads a `DPUfsImport` block, but only as a flat
//! scalar lookup, pulling three values by name and letting the TIFF IFDs
//! supply the structure. iSyntax has no IFDs, so *all* of its structure is in
//! this tree and the nesting has to be real. It is still a small parser,
//! because the input is machine-generated, uses no namespaces, entities, CDATA
//! or comments, and the only characters that need unescaping are the five
//! predefined ones.
//!
//! Values are kept as byte ranges into the caller's buffer rather than
//! copied. A v1 header is 11.5 MB and nearly all of it is one base64
//! attribute, which a copying parser would duplicate before anything decided
//! whether it was needed.

use std::borrow::Cow;

use petunia_core::{Error, Result};

/// Terminates the XML header; everything after it is pixel data.
pub const HEADER_TERMINATOR: u8 = 0x04;
/// A header beyond this is not one this reader will walk.
///
/// The largest in the corpus is 11.5 MB (a v1 block-header table); 256 MB is
/// far past any real file and bounds the work a corrupt length can cause.
pub const MAX_HEADER_BYTES: usize = 256 << 20;

/// The most levels of `DataObject` a header may nest, its root being the first.
///
/// The format's own objects go four deep: the import holds scanned images,
/// those hold general headers and templates, and those hold dimensions, ranges
/// and block headers. The parser calls itself once per level, so a header of
/// nothing but opening tags would otherwise run it out of stack.
const MAX_DEPTH: usize = 32;

/// One `<DataObject>`, holding its type and its attributes in document order.
#[derive(Debug, Clone, Default)]
pub struct Node {
    pub object_type: String,
    pub attrs: Vec<Attr>,
}

/// One `<Attribute>`, holding its name, its `PMSVR` type, and either a text
/// value or nested objects.
#[derive(Debug, Clone)]
pub struct Attr {
    pub name: String,
    pub pmsvr: String,
    pub value: Value,
}

#[derive(Debug, Clone)]
pub enum Value {
    /// Byte range of the raw (still escaped) text inside the element.
    Text { start: usize, end: usize },
    Children(Vec<Node>),
}

impl Node {
    /// The first attribute called `name`.
    pub fn attr(&self, name: &str) -> Option<&Attr> {
        self.attrs.iter().find(|a| a.name == name)
    }

    /// The first child-object array called `name`.
    pub fn children(&self, name: &str) -> &[Node] {
        match self.attr(name).map(|a| &a.value) {
            Some(Value::Children(c)) => c,
            _ => &[],
        }
    }

    /// Every descendant `DataObject` of `object_type`, depth-first.
    pub fn descendants<'a>(&'a self, object_type: &str, out: &mut Vec<&'a Node>) {
        for a in &self.attrs {
            if let Value::Children(kids) = &a.value {
                for k in kids {
                    if k.object_type == object_type {
                        out.push(k);
                    }
                    k.descendants(object_type, out);
                }
            }
        }
    }
}

/// The text of `name`, unescaped and trimmed.
pub fn text(node: &Node, xml: &[u8], name: &str) -> Option<String> {
    match node.attr(name).map(|a| &a.value) {
        Some(Value::Text { start, end }) => Some(unescape(&xml[*start..*end])),
        _ => None,
    }
}

/// The raw, still-escaped bytes of `name`, for a base64 payload where
/// unescaping would copy megabytes to no purpose. Base64's alphabet contains
/// none of the five escaped characters.
pub fn raw<'a>(node: &Node, xml: &'a [u8], name: &str) -> Option<&'a [u8]> {
    Some(&xml[span(node, name)?])
}

/// Where the text of attribute `name` lies in the document, as [`raw`]
/// returns it.
pub fn span(node: &Node, name: &str) -> Option<std::ops::Range<usize>> {
    match node.attr(name).map(|a| &a.value) {
        Some(Value::Text { start, end }) => Some(*start..*end),
        _ => None,
    }
}

/// A base64 payload decoded, ignoring whitespace, missing `=` padding and
/// nonzero bits after the last whole byte. Canonical base64 decodes exactly
/// as under the strict rules, so this only widens what is accepted.
pub fn base64(raw: &[u8]) -> Option<Vec<u8>> {
    use base64::Engine as _;
    use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
    const LENIENT: GeneralPurpose = GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::Indifferent)
            .with_decode_allow_trailing_bits(true),
    );
    LENIENT.decode(without_whitespace(raw)).ok()
}

/// [`base64()`] under the strict rules, for text that may or may not be base64
/// at all, where accepting a missing pad would decode plain words.
pub fn base64_strict(raw: &[u8]) -> Option<Vec<u8>> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.decode(without_whitespace(raw)).ok()
}

/// `raw` with its whitespace dropped, borrowed when it has none, which is the
/// v2 case. A v1 block table wraps its 11 MB of base64 every 60 or so
/// characters, so the copy goes in 16-byte chunks, most of which hold no
/// line break and copy whole.
fn without_whitespace(raw: &[u8]) -> Cow<'_, [u8]> {
    let spaced = |c: &[u8]| c.iter().fold(false, |any, b| any | b.is_ascii_whitespace());
    if !raw.chunks(64).any(spaced) {
        return Cow::Borrowed(raw);
    }
    let mut out = vec![0; raw.len()];
    let mut n = 0;
    for c in raw.chunks(16) {
        if spaced(c) {
            for &b in c {
                out[n] = b;
                n += usize::from(!b.is_ascii_whitespace());
            }
        } else {
            out[n..n + c.len()].copy_from_slice(c);
            n += c.len();
        }
    }
    out.truncate(n);
    Cow::Owned(out)
}

/// `name` parsed as whitespace-separated integers.
pub fn ints(node: &Node, xml: &[u8], name: &str) -> Vec<i64> {
    text(node, xml, name)
        .map(|s| s.split_whitespace().filter_map(|t| t.parse().ok()).collect())
        .unwrap_or_default()
}

/// `name` parsed as a single number.
pub fn number(node: &Node, xml: &[u8], name: &str) -> Option<f64> {
    text(node, xml, name)?.trim().parse().ok()
}

/// The five predefined XML entities, which is all a machine-generated
/// attribute tree uses.
fn unescape(raw: &[u8]) -> String {
    let s = String::from_utf8_lossy(raw);
    if !s.contains('&') {
        return s.trim().to_string();
    }
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        // `&amp;` last: doing it first would re-expand the others.
        .replace("&amp;", "&")
        .trim()
        .to_string()
}

/// The end of the XML header, being the offset of the `0x04` terminator.
pub fn header_len(bytes: &[u8]) -> Option<usize> {
    find_byte(&bytes[..bytes.len().min(MAX_HEADER_BYTES)], HEADER_TERMINATOR)
}

/// Parse the header into its root `DataObject`.
///
/// # Errors
///
/// [`Error::InvalidFormat`] for a header with no root object, or one whose
/// objects nest more than 32 deep, eight times what the format's own do.
pub fn parse(xml: &[u8]) -> Result<Node> {
    let mut p = Parser { xml, at: 0, depth: 0, too_deep: false };
    p.skip_prolog();
    let root = p.parse_object();
    if p.too_deep {
        return Err(Error::InvalidFormat(format!(
            "iSyntax: the header nests its objects more than {MAX_DEPTH} deep"
        )));
    }
    root.ok_or_else(|| Error::InvalidFormat("iSyntax: no root DataObject in the header".into()))
}

struct Parser<'a> {
    xml: &'a [u8],
    at: usize,
    /// How many objects the one being parsed sits inside.
    depth: usize,
    /// Set by an object past [`MAX_DEPTH`], which ends the parse.
    too_deep: bool,
}

/// One parsed start tag, holding its `key="value"` pairs, the offset just past
/// `>`, and whether it self-closed.
type Tag<'a> = (Vec<(&'a [u8], &'a [u8])>, usize, bool);

impl<'a> Parser<'a> {
    /// Skip `<?xml ... ?>`, which v1 writes and v2 does not.
    fn skip_prolog(&mut self) {
        let mut at = self.at;
        loop {
            while at < self.xml.len() && self.xml[at].is_ascii_whitespace() {
                at += 1;
            }
            if self.xml[at..].starts_with(b"<?") {
                match find(self.xml, at, b"?>") {
                    Some(e) => at = e + 2,
                    None => break,
                }
            } else {
                break;
            }
        }
        self.at = at;
    }

    /// Attributes of the tag starting at `<`, plus the offset just past `>`
    /// and whether it self-closed.
    fn tag(&self, start: usize) -> Option<Tag<'a>> {
        let end = find(self.xml, start, b">")?;
        let inner = &self.xml[start + 1..end];
        let self_closing = inner.last() == Some(&b'/');
        let mut pairs = Vec::new();
        let mut i = 0;
        while i < inner.len() {
            // key="value"
            let Some(eq) = inner[i..].iter().position(|&b| b == b'=') else { break };
            let key_end = i + eq;
            let key_start = inner[i..key_end]
                .iter()
                .rposition(|b| b.is_ascii_whitespace())
                .map(|k| i + k + 1)
                .unwrap_or(i);
            let Some(q) = inner[key_end + 1..].iter().position(|&b| b == b'"') else { break };
            let vs = key_end + 2 + q;
            let Some(ve) = inner[vs..].iter().position(|&b| b == b'"') else { break };
            pairs.push((&inner[key_start..key_end], &inner[vs..vs + ve]));
            i = vs + ve + 1;
        }
        Some((pairs, end + 1, self_closing))
    }

    fn parse_object(&mut self) -> Option<Node> {
        let start = find(self.xml, self.at, b"<DataObject")?;
        if self.depth == MAX_DEPTH {
            self.too_deep = true;
            return None;
        }
        let (pairs, mut at, self_closing) = self.tag(start)?;
        let object_type = pairs
            .iter()
            .find(|(k, _)| *k == b"ObjectType")
            .map(|(_, v)| String::from_utf8_lossy(v).to_string())
            .unwrap_or_default();
        let mut node = Node { object_type, attrs: Vec::new() };
        if self_closing {
            self.at = at;
            return Some(node);
        }
        while let Some(next) = find_any(self.xml, at, &[b"<Attribute", b"</DataObject"]) {
            if self.xml[next..].starts_with(b"</DataObject") {
                at = find(self.xml, next, b">").map(|e| e + 1).unwrap_or(next);
                break;
            }
            let (pairs, body, self_closing) = self.tag(next)?;
            let get = |k: &[u8]| {
                pairs
                    .iter()
                    .find(|(pk, _)| *pk == k)
                    .map(|(_, v)| String::from_utf8_lossy(v).to_string())
                    .unwrap_or_default()
            };
            let name = get(b"Name");
            let pmsvr = get(b"PMSVR");
            if self_closing {
                node.attrs.push(Attr {
                    name,
                    pmsvr,
                    value: Value::Text { start: body, end: body },
                });
                at = body;
                continue;
            }
            if pmsvr == "IDataObjectArray" {
                // <Array> of <DataObject>, ending at *this* attribute's close -
                // which is not the first `</Attribute>` after it, because every
                // child object contains attributes of its own.
                let close = matching_attribute_close(self.xml, body);
                let mut kids = Vec::new();
                self.at = body;
                self.depth += 1;
                while let Some(k) = self.next_object_before(close) {
                    kids.push(k);
                }
                self.depth -= 1;
                if self.too_deep {
                    return None;
                }
                node.attrs.push(Attr { name, pmsvr, value: Value::Children(kids) });
                at = close + b"</Attribute>".len();
            } else {
                let close = find(self.xml, body, b"</Attribute>").unwrap_or(self.xml.len());
                node.attrs
                    .push(Attr { name, pmsvr, value: Value::Text { start: body, end: close } });
                at = close + b"</Attribute>".len();
            }
        }
        self.at = at;
        Some(node)
    }

    /// The next `DataObject` beginning before `limit`, if any.
    ///
    /// The search stops at `limit`, since the next object past an array's
    /// end can lie megabytes further on.
    fn next_object_before(&mut self, limit: usize) -> Option<Node> {
        find(&self.xml[..limit.min(self.xml.len())], self.at, b"<DataObject")?;
        self.parse_object()
    }
}

/// The `</Attribute>` that closes an attribute whose body starts at `from`,
/// counting the nested attributes its child objects carry.
///
/// Taking the first `</Attribute>` instead truncates a `IDataObjectArray` at
/// its first grandchild, which silently yields one child where the file has
/// several. That surfaces as "this slide has one image".
fn matching_attribute_close(xml: &[u8], from: usize) -> usize {
    let mut depth = 1usize;
    let mut at = from;
    while let Some(next) = find_any(xml, at, &[b"<Attribute", b"</Attribute>"]) {
        if xml[next..].starts_with(b"</Attribute>") {
            depth -= 1;
            if depth == 0 {
                return next;
            }
            at = next + b"</Attribute>".len();
            continue;
        }
        // An opening tag only nests when it is not self-closing.
        let Some(end) = find(xml, next, b">") else { break };
        if xml[end - 1] != b'/' {
            depth += 1;
        }
        at = end + 1;
    }
    xml.len()
}

/// The first place at or after `from` where `needle` starts.
fn find(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    find_any(hay, from, &[needle])
}

/// The first place at or after `from` where any of `needles` starts, found in
/// one pass.
///
/// A header runs to megabytes, most of them base64 inside a few attributes.
/// Searching for each needle on its own scanned past the nearest match to
/// wherever the other one lay, for every tag the parser looked for, which made
/// a parse take half a second.
fn find_any(hay: &[u8], from: usize, needles: &[&[u8]]) -> Option<usize> {
    let first = *needles.first()?.first()?;
    let shared = needles.iter().all(|n| n.first() == Some(&first));
    let mut at = from;
    while at < hay.len() {
        let skip = if shared {
            find_byte(&hay[at..], first)?
        } else {
            hay[at..].iter().position(|b| needles.iter().any(|n| n.first() == Some(b)))?
        };
        let p = at + skip;
        if needles.iter().any(|n| hay[p..].starts_with(n)) {
            return Some(p);
        }
        at = p + 1;
    }
    None
}

/// The first `byte` in `hay`.
///
/// Each 64-byte chunk is tested whole, with a fold rather than an early exit,
/// which the compiler turns into vector compares. A header is mostly base64
/// that a parse crosses several times looking for the next `<`, and a
/// byte-at-a-time search crawls through it.
fn find_byte(hay: &[u8], byte: u8) -> Option<usize> {
    let mut at = 0;
    for c in hay.as_chunks::<64>().0 {
        if c.iter().fold(false, |any, &b| any | (b == byte)) {
            break;
        }
        at += 64;
    }
    hay[at..].iter().position(|&b| b == byte).map(|p| at + p)
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_accepts_what_strict_base64_does_and_a_missing_pad() {
        use base64::Engine as _;
        for n in 0..48usize {
            let data: Vec<u8> = (0..n).map(|i| (i * 37 + 11) as u8).collect();
            let padded = base64::engine::general_purpose::STANDARD.encode(&data);
            assert_eq!(base64(padded.as_bytes()).as_deref(), Some(&data[..]), "{n} bytes");
            assert_eq!(base64_strict(padded.as_bytes()).as_deref(), Some(&data[..]), "{n} bytes");
            let bare = padded.trim_end_matches('=');
            assert_eq!(base64(bare.as_bytes()).as_deref(), Some(&data[..]), "{n} bytes, unpadded");
            let wrapped: String =
                padded.as_bytes().chunks(10).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\n  ");
            assert_eq!(base64(wrapped.as_bytes()).as_deref(), Some(&data[..]), "{n} bytes, wrapped");
        }
        // `Zh==` sets bits after the last whole byte; `Zg==` is canonical.
        assert_eq!(base64(b"Zh==").as_deref(), Some(&b"f"[..]));
        assert_eq!(base64_strict(b"Zh=="), None);
        assert_eq!(base64_strict(b"Zm9vYg"), None, "the strict form still wants its pad");
        assert_eq!(base64(b"Zm9v!"), None, "a character outside the alphabet is still refused");
    }

    use super::*;

    const DOC: &[u8] = br#"<?xml version="1.0" encoding="UTF-8"?>
<DataObject ObjectType="DPUfsImport">
<Attribute Name="PIM_DP_UFS_INTERFACE_VERSION" Group="0x301D" PMSVR="IString">100.4</Attribute>
<Attribute Name="RANGE" PMSVR="IUInt32Array">0 1 52761</Attribute>
<Attribute Name="ESCAPED" PMSVR="IString">a &amp; b &quot;c&quot;</Attribute>
<Attribute Name="PIM_DP_SCANNED_IMAGES" PMSVR="IDataObjectArray">
<Array>
<DataObject ObjectType="DPScannedImage">
<Attribute Name="PIM_DP_IMAGE_TYPE" PMSVR="IString">WSI</Attribute>
</DataObject>
<DataObject ObjectType="DPScannedImage">
<Attribute Name="PIM_DP_IMAGE_TYPE" PMSVR="IString">LABELIMAGE</Attribute>
<Attribute Name="PIM_DP_IMAGE_DATA" PMSVR="IString">Zm9v</Attribute>
</DataObject>
</Array>
</Attribute>
</DataObject>"#;

    #[test]
    fn parses_scalars_and_nesting() {
        let root = parse(DOC).unwrap();
        assert_eq!(root.object_type, "DPUfsImport");
        assert_eq!(text(&root, DOC, "PIM_DP_UFS_INTERFACE_VERSION").as_deref(), Some("100.4"));
        assert_eq!(ints(&root, DOC, "RANGE"), vec![0, 1, 52761]);
        let imgs = root.children("PIM_DP_SCANNED_IMAGES");
        assert_eq!(imgs.len(), 2);
        assert_eq!(text(&imgs[0], DOC, "PIM_DP_IMAGE_TYPE").as_deref(), Some("WSI"));
        assert_eq!(text(&imgs[1], DOC, "PIM_DP_IMAGE_TYPE").as_deref(), Some("LABELIMAGE"));
        assert_eq!(raw(&imgs[1], DOC, "PIM_DP_IMAGE_DATA"), Some(&b"Zm9v"[..]));
    }

    /// A v2 header has no `<?xml?>` prolog and a v1 one does; both parse.
    #[test]
    fn the_prolog_is_optional() {
        let no_prolog = br#"<DataObject ObjectType="DPUfsImport">
<Attribute Name="A" PMSVR="IString">x</Attribute></DataObject>"#;
        let root = parse(no_prolog).unwrap();
        assert_eq!(text(&root, no_prolog, "A").as_deref(), Some("x"));
    }

    #[test]
    fn unescapes_the_five_predefined_entities() {
        let root = parse(DOC).unwrap();
        assert_eq!(text(&root, DOC, "ESCAPED").as_deref(), Some("a & b \"c\""));
    }

    /// `&amp;` has to be expanded last, or `&amp;lt;` becomes `<`.
    #[test]
    fn ampersand_is_expanded_last() {
        assert_eq!(unescape(b"&amp;lt;"), "&lt;");
    }

    #[test]
    fn header_len_finds_the_terminator() {
        let mut b = b"<DataObject/>".to_vec();
        b.push(HEADER_TERMINATOR);
        b.extend_from_slice(&[0xAB; 16]);
        assert_eq!(header_len(&b), Some(13));
        assert_eq!(header_len(b"no terminator"), None);
    }

    /// `depth` objects, each inside the one before, closed or left open.
    fn nested(depth: usize, closed: bool) -> Vec<u8> {
        let mut doc = br#"<DataObject ObjectType="a"><Attribute Name="n" PMSVR="IDataObjectArray">"#.repeat(depth);
        if closed {
            doc.extend(b"</Attribute></DataObject>".repeat(depth));
        }
        doc
    }

    /// The parser calls itself per level of nesting, so a header may nest as
    /// deep as the format's objects do and little deeper. One of ten thousand
    /// levels, under a megabyte, ended the process on a full stack.
    #[test]
    fn objects_nested_deeper_than_the_formats_are_refused() {
        for closed in [true, false] {
            let fits = nested(MAX_DEPTH, closed);
            let mut root = &parse(&fits).unwrap();
            let mut levels = 1;
            while let Some(kid) = root.children("n").first() {
                (root, levels) = (kid, levels + 1);
            }
            assert_eq!(levels, MAX_DEPTH);
            for depth in [MAX_DEPTH + 1, 2 * MAX_DEPTH, 10_000] {
                let why = parse(&nested(depth, closed)).expect_err("too deep").to_string();
                assert!(why.contains("deep"), "{depth}: {why}");
            }
        }
    }

    #[test]
    fn a_missing_root_is_an_error() {
        assert!(parse(b"<Attribute Name=\"x\"/>").is_err());
    }
}
