// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The test that tells an OME-TIFF from any other TIFF.
//!
//! An OME-TIFF holds an OME-XML document in the `ImageDescription` of its
//! first directory. The readers of this crate pass over it, and
//! `petunia-ome-tiff` reads it. A caller that chooses between the two asks
//! [`is_ome_tiff`], which needs the file's directories and no more than the
//! start of the description.

use crate::tiff::{Ifd, TiffReader, tags};

/// The bytes of a description that [`is_ome_tiff`] reads. A document has at
/// most a declaration and a comment ahead of its `OME` element, and a
/// description can be many megabytes long.
const HEAD: u64 = 4096;

/// Whether the TIFF is an OME-TIFF by what it holds, whatever its name.
///
/// `reader` and `ifds` are what [`TiffReader::from_source`] returned for the
/// file. The start of the description decides, as [`is_ome_document`] reads
/// it, so one that is damaged further on is an OME-TIFF all the same. A
/// description that cannot be read makes the answer no.
pub fn is_ome_tiff(reader: &TiffReader, ifds: &[Ifd]) -> bool {
    let Some(entry) = ifds.first().and_then(|ifd| ifd.get(tags::IMAGE_DESCRIPTION)) else { return false };
    // Only a value stored outside the directory is this long, so the shorter
    // entry still finds it there.
    let mut head = entry.clone();
    head.count = head.count.min(HEAD);
    reader.entry_ascii(&head).is_ok_and(|text| is_ome_document(&text))
}

/// Whether `text` starts an XML document that holds an `OME` element.
///
/// A byte order mark, white space, a declaration and comments may come ahead of
/// the element. Text that is not XML is no such document, even when it quotes
/// the element.
pub fn is_ome_document(text: &str) -> bool {
    let text = text.trim_start_matches('\u{feff}').trim_start();
    text.starts_with('<') && holds_ome_element(text)
}

/// Whether `text` holds the start of an element named `OME`, with or without a
/// namespace prefix.
///
/// The name in a comment, in an attribute, in a namespace declaration or in
/// text is no element, and neither is a longer name that starts with it.
pub fn holds_ome_element(text: &str) -> bool {
    let mut rest = text;
    let mut comments_end = true;
    while let Some(at) = rest.find('<') {
        rest = &rest[at + 1..];
        if comments_end && let Some(comment) = rest.strip_prefix("!--") {
            // A comment that never ends is damage, which whoever parses the
            // document reports. What it holds is looked at like the rest.
            match comment.find("-->") {
                Some(end) => rest = &comment[end..],
                None => comments_end = false,
            }
            continue;
        }
        if local_name(rest) == "OME" {
            return true;
        }
    }
    false
}

/// The name `tag` starts with, without its namespace prefix.
fn local_name(tag: &str) -> &str {
    let name = tag.split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))).next().unwrap_or_default();
    name.rsplit(':').next().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_core::{MemSource, Result, Source};
    use std::borrow::Cow;
    use std::ops::Range;
    use std::sync::{Arc, Mutex};

    const ROOT: &str = r#"<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0"/></OME>"#;

    #[test]
    fn a_document_is_told_by_its_element() {
        let declared = format!(r#"<?xml version="1.0" encoding="UTF-8"?>{ROOT}"#);
        let commented = format!("<?xml version=\"1.0\"?>\n<!-- This block holds the metadata; edit <it> with care. -->\n{ROOT}");
        for text in [
            ROOT,
            &declared,
            &commented,
            &format!("\u{feff}{declared}"),
            &format!("\r\n  {ROOT}"),
            &format!("<!DOCTYPE OME [<!ENTITY a \"b\">]>{ROOT}"),
            r#"<ome:OME xmlns:ome="http://www.openmicroscopy.org/Schemas/OME/2016-06"/>"#,
            r#"<OME UUID="urn:uuid:aa"><BinaryOnly MetadataFile="set.companion.ome"/></OME>"#,
            "<OME>",
            "<OME\n  xmlns",
            "<OME",
            // The name in a comment, and then the element.
            "<!-- <OME --><OME>",
            // A comment cut off where the head of a description ends.
            "<!-- <OME>",
        ] {
            assert!(is_ome_document(text), "{text}");
        }
    }

    #[test]
    fn a_mention_is_no_document() {
        for text in [
            "",
            "<",
            "OME",
            "Converted from OME-TIFF",
            "channel:OME, 20x",
            "converted from <OME>",
            "ImageJ=1.53t\nimages=3\nInfo=<OME>",
            "<OMERO server=\"a\"/>",
            "<OME-XML>",
            "<OME.tiff>",
            r#"<Slide software="from:OME"/>"#,
            r#"<Slide xmlns:OME="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Name>OME</Name></Slide>"#,
            r#"<Slide xmlns:x="http://example.org/OME/"><x:OMEN/></Slide>"#,
            "<!-- <OME> --><Slide/>",
            "<?xml version=\"1.0\"?><!-- a --><Slide><!-- <OME/> --></Slide>",
        ] {
            assert!(!is_ome_document(text), "{text}");
        }
    }

    /// Comments that never end cost one look for the end, not one each.
    #[test]
    fn a_description_of_open_comments_is_read_in_one_pass() {
        let text = "<!--".repeat(1 << 18);
        let start = std::time::Instant::now();
        assert!(!holds_ome_element(&text));
        assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
    }

    /// A source that says which ranges were read of it.
    struct Told {
        bytes: MemSource,
        read: Mutex<Vec<Range<u64>>>,
    }

    impl Source for Told {
        fn len(&self) -> u64 {
            self.bytes.len()
        }

        fn range(&self, offset: u64, len: usize) -> Result<Cow<'_, [u8]>> {
            self.read.lock().unwrap().push(offset..offset + len as u64);
            self.bytes.range(offset, len)
        }

        fn is_local(&self) -> bool {
            false
        }
    }

    /// A TIFF of one directory that holds a description alone.
    fn described(description: &[u8], count: u32) -> Arc<Told> {
        let mut bytes = b"II*\0\x08\0\0\0\x01\0\x0e\x01\x02\0".to_vec();
        bytes.extend(count.to_le_bytes());
        if count <= 4 {
            bytes.extend(description);
            bytes.resize(22, 0);
            bytes.extend([0; 4]);
        } else {
            bytes.extend([26, 0, 0, 0, 0, 0, 0, 0]);
            bytes.extend(description);
        }
        Arc::new(Told { bytes: MemSource::new(bytes), read: Mutex::default() })
    }

    fn is_ome(source: &Arc<Told>) -> bool {
        let (reader, ifds) = TiffReader::from_source(Arc::clone(source) as Arc<dyn Source>).unwrap();
        source.read.lock().unwrap().clear();
        is_ome_tiff(&reader, &ifds)
    }

    /// A large description is not read for the test, only its start.
    #[test]
    fn the_start_of_the_description_decides() {
        let long = [ROOT.as_bytes(), &vec![b' '; 1 << 20]].concat();
        let source = described(&long, long.len() as u32);
        assert!(is_ome(&source));
        assert_eq!(*source.read.lock().unwrap(), vec![26..26 + HEAD]);

        // The cut may fall inside a character.
        let split = ["<!-- ".as_bytes(), &"µ".repeat(4096).into_bytes()].concat();
        assert!(!is_ome(&described(&split, split.len() as u32)));
        // An element past the part that is read is not seen.
        let late = [&vec![b' '; HEAD as usize], ROOT.as_bytes()].concat();
        assert!(!is_ome(&described(&late, late.len() as u32)));
    }

    #[test]
    fn a_description_that_is_short_absent_or_outside_the_file_is_told() {
        assert!(!is_ome(&described(b"<OM", 3)));
        assert!(!is_ome(&described(b"", 0)));
        assert!(!is_ome(&described(b"<OME>", 4000)), "past the end of the file");
        // One that only its end is missing of is an OME-TIFF with damage.
        let cut = [ROOT.as_bytes(), &[b' '; 5000]].concat();
        assert!(is_ome(&described(&cut, 1 << 20)));
        // Nothing follows the value's terminator.
        assert!(!is_ome(&described(b"none\0<OME>", 10)));

        let none = MemSource::new(b"II*\0\x08\0\0\0\x01\0\0\x01\x03\0\x01\0\0\0\x01\0\0\0\0\0\0\0".to_vec());
        let (reader, ifds) = TiffReader::from_source(Arc::new(none)).unwrap();
        assert!(!is_ome_tiff(&reader, &ifds) && !is_ome_tiff(&reader, &[]));
    }
}
