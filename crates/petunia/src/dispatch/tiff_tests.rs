// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Which reader a TIFF goes to when its name does not say, and what becomes of
//! one whose OME metadata is of no use.

use super::*;
use petunia_core::{MemSource, Plane, Region};

/// The bits of a sample of a page that can be read.
const BYTE: u32 = 8;

/// Metadata of one image of 8 x 6 pixels and three focal planes, named in
/// `names` and stored in this file.
fn ome() -> String {
    document(&image(r#"SizeX="8" SizeY="6" SizeZ="3""#, "<TiffData/>"))
}

fn document(images: &str) -> String {
    format!(r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">{images}</OME>"#)
}

fn image(sizes: &str, tiff_data: &str) -> String {
    format!(
        r#"<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8" {sizes} SizeC="1" SizeT="1" PhysicalSizeX="0.5" PhysicalSizeY="0.5"><Channel ID="Channel:0" Name="DAPI"/>{tiff_data}</Pixels></Image>"#
    )
}

/// A TIFF of `pages` grey pages of 8 x 6 pixels, each of which is as bright as
/// its number says, in samples said to be of `bits` bits. The first has
/// `description`, when there is one.
fn tiff(description: &str, pages: u32, bits: u32) -> Vec<u8> {
    let mut bytes = b"II*\0\x08\0\0\0".to_vec();
    for page in 0..pages {
        let at = bytes.len() as u32;
        let text = if page == 0 { description } else { "" };
        let mut entries = vec![(256, 4, 1, 8), (257, 4, 1, 6), (258, 3, 1, bits), (259, 3, 1, 1), (262, 3, 1, 1)];
        let text_at = at + 2 + 12 * (8 + u32::from(!text.is_empty())) + 4;
        let pixels_at = text_at + text.len() as u32;
        if !text.is_empty() {
            assert!(text.len() > 4, "a value this short is stored in the directory");
            entries.push((270, 2, text.len() as u32, text_at));
        }
        entries.extend([(273, 4, 1, pixels_at), (278, 4, 1, 6), (279, 4, 1, 48)]);
        bytes.extend((entries.len() as u16).to_le_bytes());
        for (tag, ty, count, value) in entries {
            bytes.extend([u16::to_le_bytes(tag), u16::to_le_bytes(ty)].concat());
            bytes.extend([u32::to_le_bytes(count), u32::to_le_bytes(value)].concat());
        }
        bytes.extend(if page + 1 < pages { pixels_at + 48 } else { 0 }.to_le_bytes());
        bytes.extend(text.as_bytes());
        bytes.extend([page as u8; 48]);
    }
    bytes
}

/// A folder of its own, gone when it is let go of.
struct Folder(std::path::PathBuf);

impl Folder {
    fn new(tag: &str) -> Folder {
        let path = std::env::temp_dir().join(format!("petunia-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir(&path).unwrap();
        Folder(path)
    }

    /// The file `name` of `bytes`.
    fn file(&self, name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Open the TIFF over `source`, told by its first bytes.
fn open_bytes(source: Arc<dyn Source>) -> (Backend, Result<Scan>) {
    let (backend, parsed) = sniffed_tiff(&source).expect("a TIFF");
    let opened = open_tiff_family(backend, source, parsed, None);
    (backend, opened.unwrap_or_else(|_| panic!("{backend:?} reads no TIFF")))
}

/// Every way in that does not name the format, each with its name, the backend
/// it tells where it tells one, and the scan.
fn ways_in(folder: &Folder, bytes: &[u8]) -> Vec<(String, Option<Backend>, Result<Scan>)> {
    let mut ways = Vec::new();
    for name in ["plain.tif", "plain.tiff", "PLAIN.TIF", "plain", "plain.bin", "plain.ome"] {
        let path = folder.file(name, bytes);
        ways.push((name.to_owned(), Some(Backend::detect(&path).unwrap()), open(&path)));
        #[cfg(all(feature = "remote", unix))]
        if name.contains(".tif") {
            let url = format!("file://{}", path.display());
            ways.push((url.clone(), None, open(url)));
        }
    }
    let (backend, scan) = open_bytes(Arc::new(MemSource::new(bytes.to_vec())));
    ways.push(("memory".to_owned(), Some(backend), scan));
    ways
}

/// The images, the focal planes of the first and the first sample of each of
/// them, or of each image when they have one plane.
fn seen(scan: &Scan) -> (usize, u32, Vec<u8>) {
    let first = scan.image(0).unwrap();
    let planes = first.axes().z.size;
    let sample = |image: &petunia_core::Image, z| image.read(Region::all().level(0).plane(Plane { t: 0, z })).unwrap().as_slice()[0];
    let samples = if planes > 1 { (0..planes).map(|z| sample(first, z)).collect() } else { scan.images().iter().map(|image| sample(image, 0)).collect() };
    (scan.images().len(), planes, samples)
}

/// A file that the name does not call an OME-TIFF reads as one wherever it
/// comes from, like the same file under a name that does.
#[cfg(feature = "ome-tiff")]
#[test]
fn ome_xml_makes_a_tiff_an_ome_tiff() {
    let folder = Folder::new("ome-content");
    let plain = ome();
    let body = plain.split_once("?>").unwrap().1;
    for description in [
        plain.clone(),
        body.to_owned(),
        format!("\u{feff}{plain}"),
        format!("<?xml version=\"1.0\"?>\n<!-- Edit the OME metadata with care. -->\n{body}"),
        plain.replace("</", "</ome:").replace('<', "<ome:").replace("<ome:/ome:", "</ome:").replace("<ome:?", "<?").replace("xmlns=", "xmlns:ome="),
    ] {
        let bytes = tiff(&description, 3, BYTE);
        let named = open(folder.file("named.ome.tif", &bytes)).unwrap();
        assert_eq!(seen(&named), (1, 3, vec![0, 1, 2]), "{description}");
        for (way, backend, scan) in ways_in(&folder, &bytes) {
            assert!(backend.is_none_or(|backend| backend == Backend::OmeTiff), "{way}: {backend:?} for {description}");
            let scan = scan.unwrap_or_else(|e| panic!("{way}: {e}"));
            assert_eq!(seen(&scan), seen(&named), "{way}");
            assert!(scan.notes().is_empty(), "{way}: {:?}", scan.notes());
            assert_eq!(scan.metadata().iter().collect::<Vec<_>>(), named.metadata().iter().collect::<Vec<_>>(), "{way}");
            assert_eq!(scan.metadata().mpp_x(), Some(0.5), "{way}");
            assert_eq!(scan.image(0).unwrap().channel_info(), named.image(0).unwrap().channel_info(), "{way}");
        }
    }
}

/// A description that only mentions OME leaves the file to the plain reader,
/// without a word.
#[test]
fn a_mention_of_ome_leaves_a_tiff_plain() {
    let folder = Folder::new("ome-mention");
    for description in [
        "",
        "Converted from an OME-TIFF",
        "channel:OME 20x",
        "converted from <OME>",
        r#"<Slide xmlns:OME="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Name>OME</Name></Slide>"#,
        "<!-- <OME/> --><Slide/>",
    ] {
        for (way, backend, scan) in ways_in(&folder, &tiff(description, 3, BYTE)) {
            assert!(backend.is_none_or(|backend| backend == Backend::Tiff), "{way}: {backend:?} for {description}");
            let scan = scan.unwrap_or_else(|e| panic!("{way}: {e}"));
            assert_eq!(seen(&scan), (3, 1, vec![0, 1, 2]), "{way}: {description}");
            assert!(scan.notes().is_empty(), "{way}: {:?}", scan.notes());
        }
    }
}

/// Metadata that cannot be read, or that describes other pages, leaves the file
/// to the plain reader, and one note says why. Under the name of an OME-TIFF
/// the file is read as that, or not at all.
#[cfg(feature = "ome-tiff")]
#[test]
fn a_tiff_whose_ome_metadata_is_of_no_use_reads_as_a_plain_one() {
    let folder = Folder::new("ome-damaged");
    let whole = ome();
    let sized = |sizes: &str| document(&image(sizes, "<TiffData/>"));
    for (description, reason, named_opens) in [
        (whole.replace(r#"SizeX="8""#, "SizeX=8"), "could not be read (", false),
        (whole.replace("</Pixels>", ""), "could not be read (", false),
        (whole.split_once("SizeZ").unwrap().0.to_owned(), "could not be read (", false),
        (whole.split_once("<TiffData").unwrap().0.to_owned(), "does not fit its pages (it describes no image)", true),
        (whole.replace("</OME>", ""), "does not fit its pages (it is cut off)", true),
        (document(""), "does not fit its pages (it describes no image)", true),
        (sized(r#"SizeX="16" SizeY="12" SizeZ="3""#), "its image 0 is 16 x 12 pixels and the page 8 x 6", true),
        (sized(r#"SizeX="8" SizeY="6" SizeZ="5""#), "its image 0 has 5 planes and the file 3 pages for them", true),
    ] {
        let bytes = tiff(&description, 3, BYTE);
        for (way, backend, scan) in ways_in(&folder, &bytes) {
            // The start of the metadata tells the backend.
            assert!(backend.is_none_or(|backend| backend == Backend::OmeTiff), "{way}: {backend:?}");
            let scan = scan.unwrap_or_else(|e| panic!("{way}: {e}"));
            assert_eq!(seen(&scan), (3, 1, vec![0, 1, 2]), "{way}: {reason}");
            let [note] = scan.notes() else { panic!("{way}: {:?}", scan.notes()) };
            assert!(note.is_material() && note.message.starts_with("The file holds OME metadata that "), "{note:?}");
            assert!(note.message.contains(reason), "{way}: {note:?} does not say {reason}");
        }
        let named = open(folder.file("named.ome.tif", &bytes));
        assert_eq!(named.is_ok(), named_opens, "{reason}");
        assert!(named.is_err() || named.unwrap().notes().is_empty());
    }
}

/// What keeps the pixels from being read is the error, not what is wrong with
/// the metadata.
#[cfg(feature = "ome-tiff")]
#[test]
fn a_tiff_that_no_reader_takes_gives_the_plain_readers_error() {
    let folder = Folder::new("ome-neither");
    let plain = open(folder.file("none.tif", &tiff("", 1, 7))).unwrap_err().to_string();
    assert!(plain.contains("BitsPerSample=7"), "{plain}");
    for (way, _, scan) in ways_in(&folder, &tiff(&ome().replace(r#"SizeX="8""#, "SizeX=8"), 1, 7)) {
        assert_eq!(scan.unwrap_err().to_string(), plain, "{way}");
    }
}

/// A source whose reads past `good` fail as `kind`, and which counts those of
/// each place.
#[cfg(feature = "ome-tiff")]
struct Failing {
    bytes: MemSource,
    good: u64,
    kind: std::io::ErrorKind,
    read: std::sync::Mutex<Vec<u64>>,
}

#[cfg(feature = "ome-tiff")]
impl Failing {
    fn new(bytes: Vec<u8>, good: u64, kind: std::io::ErrorKind) -> Arc<Failing> {
        Arc::new(Failing { bytes: MemSource::new(bytes), good, kind, read: Default::default() })
    }
}

#[cfg(feature = "ome-tiff")]
impl Source for Failing {
    fn len(&self) -> u64 {
        self.bytes.len()
    }

    fn range(&self, offset: u64, len: usize) -> Result<std::borrow::Cow<'_, [u8]>> {
        self.read.lock().unwrap().push(offset);
        if offset + len as u64 > self.good {
            return Err(Error::Io(std::io::Error::new(self.kind, "the line went dead")));
        }
        self.bytes.range(offset, len)
    }

    fn is_local(&self) -> bool {
        false
    }
}

/// A read that fails says nothing about the metadata, so it is the error. One
/// past the end of the file is damage like any other.
#[cfg(feature = "ome-tiff")]
#[test]
fn a_failed_read_is_no_reason_to_read_a_file_as_a_plain_tiff() {
    use std::io::ErrorKind;
    // The start of the description is read, and the rest is not.
    let bytes = tiff(&format!("{}{}", ome(), " ".repeat(8000)), 1, BYTE);
    let good = 6000;
    for kind in [ErrorKind::ConnectionReset, ErrorKind::TimedOut, ErrorKind::PermissionDenied, ErrorKind::Other] {
        let (backend, opened) = open_bytes(Failing::new(bytes.clone(), good, kind));
        assert_eq!(backend, Backend::OmeTiff);
        assert!(matches!(&opened, Err(Error::Io(e)) if e.kind() == kind), "{kind}: {:?}", opened.map(|scan| scan.notes().to_vec()));
    }
    let scan = open_bytes(Failing::new(bytes, good, ErrorKind::UnexpectedEof)).1.unwrap();
    assert!(scan.notes()[0].message.contains("the line went dead"), "{:?}", scan.notes());
}

/// The directories are read once for the choice and the reader together.
#[cfg(feature = "ome-tiff")]
#[test]
fn a_tiffs_directories_are_walked_once() {
    for description in [String::new(), ome()] {
        let source = Failing::new(tiff(&description, 3, BYTE), u64::MAX, std::io::ErrorKind::Other);
        open_bytes(source.clone()).1.unwrap();
        assert_eq!(source.read.lock().unwrap().iter().filter(|&&at| at == 8).count(), 1, "{description}");
    }
}

/// The other files of a set cannot keep a file from being read that is there
/// and whole.
#[cfg(feature = "ome-tiff")]
#[test]
fn a_file_of_a_set_opens_whatever_became_of_the_others() {
    let folder = Folder::new("ome-set");
    let sizes = r#"SizeX="8" SizeY="6" SizeZ="2""#;
    let page = |file: &str, z: u32| format!(r#"<TiffData IFD="0" FirstZ="{z}" PlaneCount="1"><UUID FileName="{file}"/></TiffData>"#);
    // One image with a focal plane in each file, and one image a file.
    let shared = tiff(&document(&image(sizes, &(page("a.tif", 0) + &page("b.tif", 1)))), 1, BYTE);
    let one = |file| image(&sizes.replace('2', "1"), &page(file, 0));
    let apart = tiff(&document(&(one("a.tif") + &one("b.tif"))), 1, BYTE);
    let elsewhere = tiff(&document(&one("b.tif")), 1, BYTE);
    let open_a = |bytes: &[u8]| open(folder.file("a.tif", bytes)).unwrap();
    let says = |scan: &Scan, what: &str| assert!(scan.notes().iter().any(|note| note.is_material() && note.message.contains(what)), "{what}: {:?}", scan.notes());

    // Missing, it is left out.
    let scan = open_a(&shared);
    assert_eq!(seen(&scan), (1, 1, vec![0]));
    says(&scan, "1 of 2 focal planes");
    says(&scan, "b.tif");
    let scan = open_a(&apart);
    assert_eq!((seen(&scan), scan.metadata().mpp_x()), ((1, 1, vec![0]), Some(0.5)));
    says(&scan, "Image 1 is left out");
    let scan = open_a(&elsewhere);
    assert_eq!(seen(&scan), (1, 1, vec![0]));

    // There, its planes are read too, and those of the file opened never make
    // way for them.
    let b = folder.file("b.tif", &[tiff("", 1, BYTE)].concat());
    let scan = open_a(&shared);
    assert_eq!((seen(&scan), scan.notes()), ((1, 2, vec![0, 0]), &[][..]));
    assert_eq!(open_a(&apart).images().len(), 2);
    let scan = open_a(&elsewhere);
    assert_eq!(seen(&scan), (1, 1, vec![0]));
    says(&scan, "describes no page of this file");

    // Damaged, or not to be read, an image of its own cannot be opened.
    std::fs::write(&b, b"no TIFF at all").unwrap();
    assert_eq!(open_a(&shared).image(0).unwrap().read(Region::all().level(0)).unwrap().as_slice()[0], 0);
    let damaged = open_a(&apart);
    assert_eq!(seen(&damaged), (1, 1, vec![0]));
    says(&damaged, "could not be read (");
    says(&damaged, "b.tif");
    assert!(open(folder.file("a.ome.tif", &apart)).is_err());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&b, std::fs::Permissions::from_mode(0o000)).unwrap();
        let locked = open_a(&apart);
        assert_eq!(seen(&locked), (1, 1, vec![0]));
        says(&locked, "b.tif");
    }
}

/// The plain reader's own notes follow the one on the metadata.
#[test]
fn the_notes_of_the_plain_reader_are_kept() {
    // A stack that says it has more pages than there are.
    let scan = open_bytes(Arc::new(MemSource::new(tiff("ImageJ=1.53t\nimages=5\nslices=5\n", 3, BYTE)))).1.unwrap();
    let [own] = scan.notes() else { panic!("{:?}", scan.notes()) };
    let own = own.clone();
    let scan = with_note_first(scan, Note::material("first"));
    assert_eq!(scan.notes(), [Note::material("first"), own]);
}

/// A build without the OME-TIFF reader reads the file as it always did, and
/// says what it leaves out.
#[cfg(not(feature = "ome-tiff"))]
#[test]
fn a_build_without_ome_tiff_says_what_it_leaves_out() {
    let folder = Folder::new("ome-left-out");
    for (way, backend, scan) in ways_in(&folder, &tiff(&ome(), 3, BYTE)) {
        assert!(backend.is_none_or(|backend| backend == Backend::Tiff), "{way}: {backend:?}");
        let scan = scan.unwrap();
        assert_eq!(seen(&scan), (3, 1, vec![0, 1, 2]), "{way}");
        let [note] = scan.notes() else { panic!("{way}: {:?}", scan.notes()) };
        assert!(note.is_material() && note.message.contains("`ome-tiff`"), "{note:?}");
    }
    assert!(matches!(open(folder.file("a.ome.tif", &tiff(&ome(), 3, BYTE))), Err(Error::UnsupportedFormat(why)) if why.contains("`ome-tiff`")));
}
