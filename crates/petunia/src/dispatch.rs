// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Picks a reader from a path.
//!
//! File name first, with composite extensions such as `.ome.tiff` matched ahead
//! of plain `.tiff`, then a magic-byte sniff when the extension is ambiguous or
//! absent. A path whose backend is behind a disabled feature returns
//! [`Error::UnsupportedFormat`] naming that feature, so nothing fails silently.
//!
//! # TIFF
//!
//! A `.tif` or `.tiff` name covers many formats, and so does a file whose first
//! bytes alone say TIFF. The tags of its first directory tell them apart. The
//! vendors' formats come first, then OME-TIFF, by the OME-XML in the
//! description, and the generic reader takes what is left.
//!
//! A file that only its content makes an OME-TIFF still opens when its OME
//! metadata is damaged or describes other pages than the file holds. The
//! generic reader then reads it, and a [`Note`] on the scan gives the reason.
//! A name such as `.ome.tif` asks for the metadata, so there the damage is the
//! error.

use std::path::Path;
use std::sync::Arc;

#[cfg(feature = "tiff")]
use petunia_core::Note;
use petunia_core::{Error, Result, Scan, Source};

/// The URL schemes a remote open dispatches.
///
/// Named in every build, so one without the `remote` feature can still
/// recognise a URL and say what is missing.
pub const REMOTE_SCHEMES: [&str; 8] = ["file", "http", "https", "s3", "gs", "azure", "webdav", "webdavs"];

/// Whether `input` names a remote object rather than a local path.
///
/// Matches on `<scheme>://` specifically, because a Windows path such as
/// `C:\slides\a.svs` has a colon but no `//`. A scheme may be in capitals, as
/// in any URL. An unknown scheme is left to the filesystem, so the error says
/// "no such file" where a remote failure would be an invention.
pub fn looks_like_url(input: &str) -> bool {
    match input.split_once("://") {
        Some((scheme, rest)) => !rest.is_empty() && REMOTE_SCHEMES.iter().any(|known| known.eq_ignore_ascii_case(scheme)),
        None => false,
    }
}

/// Which backend a path resolves to.
///
/// Returned by [`Backend::detect`], for callers that want to know which reader
/// will run before opening.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    Svs,
    Ndpi,
    OmeTiff,
    Tiff,
    Philips,
    Trestle,
    Huron,
    Ventana,
    Qptiff,
    Czi,
    OmeZarr,
    Dicom,
    Vms,
    Scn,
    Mrxs,
    Zvi,
    Vsi,
    Kfbio,
    Isyntax,
    Jpeg,
    Png,
}

impl Backend {
    /// Detect the backend from a path, without opening it for read.
    ///
    /// A `.tif` or `.tiff` is told by what it holds, so one with OME-XML is
    /// [`Backend::OmeTiff`]. That takes the start of the metadata and not the
    /// rest. Where the rest turns out to be damaged, or to describe other
    /// pages, [`open`] reads the file as a [`Backend::Tiff`] with a
    /// [`Note`] that says why.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFormat`] when nothing matches the path.
    pub fn detect(path: impl AsRef<Path>) -> Result<Backend> {
        detect_backend(path.as_ref())
    }

    /// Name of the Cargo feature that enables this backend.
    pub fn feature_name(self) -> &'static str {
        match self {
            Backend::Svs => "svs",
            Backend::Ndpi => "ndpi",
            Backend::OmeTiff => "ome-tiff",
            Backend::Tiff => "tiff",
            Backend::Philips => "philips",
            Backend::Trestle => "trestle",
            Backend::Huron => "huron",
            Backend::Ventana => "ventana",
            Backend::Qptiff => "qptiff",
            Backend::Czi => "czi",
            Backend::OmeZarr => "ome-zarr",
            Backend::Dicom => "dicom",
            Backend::Vms => "vms",
            Backend::Scn => "scn",
            Backend::Mrxs => "mrxs",
            Backend::Zvi => "zvi",
            Backend::Vsi => "vsi",
            Backend::Kfbio => "kfbio",
            Backend::Isyntax => "isyntax",
            Backend::Jpeg => "jpeg",
            Backend::Png => "png",
        }
    }
}

/// Open any supported slide as a [`Scan`], from a local path or a URL.
///
/// The scan holds one or more addressable images; [`Scan::default_image`] and
/// [`Scan::image`] pick one.
///
/// An input [`looks_like_url`] accepts opens remotely, as `open_remote` does,
/// in a build with the `remote` feature. A build without it refuses the URL
/// and names the feature, where reading it as a path would report a file that
/// does not exist.
///
/// # Errors
///
/// [`Error::UnsupportedFormat`] when the path matches no enabled backend or
/// names a URL in a build without `remote`, plus whatever the chosen reader
/// returns.
pub fn open(path: impl AsRef<Path>) -> Result<Scan> {
    let path = path.as_ref();
    if let Some(url) = path.to_str().filter(|s| looks_like_url(s)) {
        #[cfg(feature = "remote")]
        return open_remote(url);
        #[cfg(not(feature = "remote"))]
        return Err(Error::UnsupportedFormat(format!(
            "{url}: this build has no remote support; enable the `remote` feature to read {} URLs",
            REMOTE_SCHEMES.join(" / ")
        )));
    }
    match detect_local(path)? {
        // Each reader looks for a file of its own first, and says that what it
        // found is no slide of its format. Where nothing is there, that is the
        // error.
        Detected::Path(backend) => open_backend(backend, path).map_err(|e| match path.try_exists() {
            Ok(false) => Error::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("{}: no such file or directory", path.display()),
            )),
            _ => e,
        }),
        Detected::Opened(backend, source, parsed) => open_source(backend, source, parsed, path),
        #[cfg(feature = "dicom")]
        Detected::DicomFolder(files) => Ok(petunia_dicom::Scan::open_listed(path, files)?.to_scan()),
    }
}


/// Credentials, resilience and caching for a remote open.
///
/// `Default` is the ambient behaviour. Credentials come from the environment,
/// public S3 and GCS buckets fall back to anonymous, and there is no retry and
/// no chunk cache.
///
/// ```no_run
/// use petunia::OpenOptions;
/// let mut opts = OpenOptions::resilient();
/// opts.remote.s3.endpoint = Some("http://localhost:9000".into());
/// let slide = petunia::open_remote_with("s3://bucket/a.svs", &opts)?;
/// # Ok::<(), petunia_core::Error>(())
/// ```
///
/// A minor version may add a field, so end a literal with
/// `..Default::default()`.
#[cfg(feature = "remote")]
#[derive(Debug, Clone, Default)]
pub struct OpenOptions {
    /// Credentials, endpoint overrides, retry and timeouts.
    pub remote: petunia_remote::options::RemoteOptions,
    /// Chunk caching for the zarr family.
    ///
    /// Vendor readers ignore it and cache decoded tiles through
    /// [`petunia_core::TileCache`] instead; the two are complementary layers.
    #[cfg(feature = "ome-zarr")]
    pub chunk_cache: petunia_ome_zarr::ChunkCacheOptions,
}

#[cfg(feature = "remote")]
impl OpenOptions {
    /// Retry with jittered backoff plus per-request timeouts.
    ///
    /// Worth it for anything long-running, because a slide read issues
    /// thousands of requests and even a 0.1% transient failure rate is then a
    /// near certainty.
    pub fn resilient() -> Self {
        OpenOptions {
            remote: petunia_remote::options::RemoteOptions::resilient(),
            #[cfg(feature = "ome-zarr")]
            chunk_cache: Default::default(),
        }
    }
}

/// Open a remote slide by URL, behind the `remote` feature.
///
/// Accepts `http(s)://`, `s3://`, `gs://`, `azure://`, `webdav(s)://` and
/// `file://`. Directory-backed OME-Zarr stores go through the zarr layer's own
/// keyed-range store; every other format is a single object read through
/// [`petunia_remote::HttpRangeSource`], so the reader is the same code that
/// reads a local mapping handed a different [`Source`]. That includes `.ozx`,
/// whose central directory is fetched once at open.
///
/// Multi-file formats and DICOM folders are not available remotely, because
/// they resolve sibling files by path and the single-object `Source` contract
/// cannot express that. They report [`Error::UnsupportedFormat`] rather than
/// half-opening.
///
/// Requests retry and time out as [`OpenOptions::resilient`] sets them, since
/// a slide read issues thousands and a server that sheds a burst answers some
/// with an error it would not give a moment later. [`open_remote_with`] and
/// [`OpenOptions::default`] open without either.
///
/// # Errors
///
/// [`Error::UnsupportedFormat`] for an unroutable URL or a multi-file format,
/// plus any transport or reader error.
#[cfg(feature = "remote")]
pub fn open_remote(url: &str) -> Result<Scan> {
    open_remote_with(url, &OpenOptions::resilient())
}


/// [`open_remote`] with explicit credentials, resilience, and caching.
///
/// # Errors
///
/// As [`open_remote`].
#[cfg(feature = "remote")]
pub fn open_remote_with(url: &str, opts: &OpenOptions) -> Result<Scan> {
    let backend = detect_remote_backend(url)?;
    if backend == Backend::OmeZarr {
        return open_ome_zarr_remote(url, opts);
    }
    let source: Arc<dyn Source> =
        Arc::new(petunia_remote::HttpRangeSource::open_with(url, &opts.remote)?);
    // `.tif` / `.tiff` says nothing about the dialect, so sniff the opened
    // source the same way `route_tiff` sniffs a local path - otherwise a
    // Philips slide would quietly be read by the generic TIFF reader. An
    // OME-TIFF told that way comes with its directories, and one told by its
    // name without.
    let (backend, parsed) = if backend == Backend::Tiff {
        route_tiff_source(&source)
    } else {
        (backend, None)
    };
    let source = match open_tiff_family(backend, source, parsed, None) {
        Ok(scan) => return scan,
        Err(source) => source,
    };
    match backend {
        #[cfg(feature = "svs")]
        Backend::Svs => Ok(petunia_svs::Scan::from_source(source)?.to_scan()),
        #[cfg(feature = "ndpi")]
        Backend::Ndpi => Ok(petunia_ndpi::Scan::from_source(source)?.to_scan()),
        #[cfg(feature = "ome-tiff")]
        Backend::OmeTiff => Ok(petunia_ome_tiff::Scan::from_source(source)?.to_scan()),
        #[cfg(feature = "czi")]
        Backend::Czi => Ok(petunia_czi::Scan::from_source(source)?.to_scan()),
        // ZVI is one self-contained compound file with no sidecars, so the
        // reader is unchanged over a ranged source.
        #[cfg(feature = "zvi")]
        Backend::Zvi => Ok(petunia_zvi::Scan::from_source(source)?.to_scan()),
        // KFBio is one self-contained file - header, tiles and index all in
        // it - so the reader is unchanged over a ranged source.
        #[cfg(feature = "kfbio")]
        Backend::Kfbio => Ok(petunia_kfbio::Scan::from_source(source)?.to_scan()),
        // One self-contained file with its header at the front, so a ranged
        // source reads it unchanged.
        #[cfg(feature = "isyntax")]
        Backend::Isyntax => Ok(petunia_isyntax::Scan::from_source(source)?.to_scan()),
        // A plain image is one self-contained file.
        #[cfg(feature = "jpeg")]
        Backend::Jpeg => Ok(petunia_raster::Scan::from_source(source)?.to_scan()),
        #[cfg(feature = "png")]
        Backend::Png => Ok(petunia_raster::Scan::from_source(source)?.to_scan()),
        #[cfg(feature = "scn")]
        Backend::Scn => Ok(petunia_scn::Scan::from_source(
            source,
            std::path::Path::new(url),
        )?
        .to_scan()),
        Backend::Trestle | Backend::Dicom | Backend::Vms | Backend::Mrxs | Backend::Vsi => {
            Err(Error::UnsupportedFormat(format!(
                "{} slides cannot be opened remotely: the format resolves sibling \
                 files by path, which a single-object URL cannot express",
                backend.feature_name()
            )))
        }
        // What is left reads one object, by a reader this build has not got.
        other => {
            drop(source);
            disabled(other.feature_name())
        }
    }
}

/// [`open_remote_with`], and the segmentation masks of an OME-Zarr store for
/// [`ConvertOptions::labels`](crate::convert::ConvertOptions::labels), which a
/// [`Scan`] cannot carry. A slide of another format has none.
///
/// # Errors
///
/// As [`open_remote`].
#[cfg(all(feature = "remote", feature = "ome-zarr-write"))]
pub fn open_remote_labelled(url: &str, opts: &OpenOptions) -> Result<(Scan, Vec<crate::convert::LabelSpec>)> {
    if detect_remote_backend(url)? == Backend::OmeZarr {
        let store = ome_zarr_store(url, opts)?;
        return Ok((store.to_scan(), store.label_specs()));
    }
    Ok((open_remote_with(url, opts)?, Vec::new()))
}

/// The zarr family reads remotely through its own keyed-range store rather than
/// a [`Source`], so it is dispatched separately.
///
/// `remote` composes with any backend set, so `ome-zarr` may legitimately be
/// off here.
#[cfg(all(feature = "remote", feature = "ome-zarr"))]
fn open_ome_zarr_remote(url: &str, opts: &OpenOptions) -> Result<Scan> {
    Ok(ome_zarr_store(url, opts)?.to_scan())
}
#[cfg(all(feature = "remote", feature = "ome-zarr"))]
fn ome_zarr_store(url: &str, opts: &OpenOptions) -> Result<petunia_ome_zarr::Scan> {
    Ok(petunia_ome_zarr::Scan::open_remote_with(url, &opts.remote)?.with_chunk_cache(opts.chunk_cache))
}
#[cfg(all(feature = "remote", not(feature = "ome-zarr")))]
fn open_ome_zarr_remote(_: &str, _: &OpenOptions) -> Result<Scan> {
    disabled("ome-zarr")
}

/// Backend for a URL, from its final path segment alone. Nothing is probed,
/// since detecting by magic bytes would cost a request before the reader opens.
#[cfg(feature = "remote")]
fn detect_remote_backend(url: &str) -> Result<Backend> {
    let path = url.split(['?', '#']).next().unwrap_or(url);
    let name = path.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    let lower = name.to_ascii_lowercase();
    if is_ome_tiff_name(&lower) {
        return Ok(Backend::OmeTiff);
    }
    if lower.ends_with(".ozx") || lower.ends_with(".ome.zarr") || lower.ends_with(".zarr") {
        // `.ozx` is a single zip object rather than a key-addressed directory,
        // but both are the zarr family and `Scan::open_remote_with` picks the
        // store from the same extension - so they share one backend here.
        return Ok(Backend::OmeZarr);
    }
    match lower.rsplit('.').next() {
        Some("svs") => Ok(Backend::Svs),
        Some("ndpi") => Ok(Backend::Ndpi),
        Some("scn") => Ok(Backend::Scn),
        Some("bif") => Ok(Backend::Ventana),
        Some("qptiff") => Ok(Backend::Qptiff),
        Some("czi") => Ok(Backend::Czi),
        Some("zvi") => Ok(Backend::Zvi),
        Some("vsi") => Ok(Backend::Vsi),
        Some("kfb") | Some("kfbf") => Ok(Backend::Kfbio),
        Some("isyntax") | Some("i2syntax") => Ok(Backend::Isyntax),
        Some("dcm") => Ok(Backend::Dicom),
        Some("vms") => Ok(Backend::Vms),
        Some("mrxs") => Ok(Backend::Mrxs),
        Some("tif") | Some("tiff") => Ok(Backend::Tiff),
        Some("jpg") | Some("jpeg") | Some("jpe") | Some("jfif") => Ok(Backend::Jpeg),
        Some("png") => Ok(Backend::Png),
        _ => Err(Error::UnsupportedFormat(format!(
            "cannot tell the format of {:?} from its name; \
             remote opens dispatch on the URL's extension",
            petunia_remote::operator::shown(url)
        ))),
    }
}

fn detect_backend(path: &Path) -> Result<Backend> {
    match backend_by_name(path) {
        ByName::Known(backend) => Ok(backend),
        ByName::Tiff => Ok(route_tiff(path)),
        ByName::Unknown => sniff_magic(path),
    }
}

/// What a path's name says about its backend.
enum ByName {
    Known(Backend),
    /// `.tif` or `.tiff`, whose dialect only the file's tags tell.
    Tiff,
    /// Nothing; the bytes decide.
    Unknown,
}

/// What [`open`] learns about a local path before choosing a reader.
enum Detected {
    /// The name decided the backend, and its reader opens the path itself.
    Path(Backend),
    /// The file's bytes decided, and the file is opened once for both the
    /// deciding and the reader.
    Opened(Backend, Arc<dyn Source>, Option<ParsedTiff>),
    /// A folder of DICOM instances, listed once for both the deciding and the
    /// reader.
    #[cfg(feature = "dicom")]
    DicomFolder(Vec<std::path::PathBuf>),
}

/// [`detect_backend`] for [`open`]. Where the name does not settle the
/// backend, the file is opened once and the TIFF dialect sniffs and the reader
/// share that source, rather than each opening the path again. A `.tif` was
/// opened seven times, and opening a file costs more than parsing its tags.
fn detect_local(path: &Path) -> Result<Detected> {
    let tiff = match backend_by_name(path) {
        ByName::Known(backend) => return Ok(Detected::Path(backend)),
        ByName::Tiff => true,
        ByName::Unknown if path.is_dir() => {
            #[cfg(feature = "dicom")]
            if !is_zarr_dir(path)
                && let Ok(files) = petunia_dicom::dcm_files(path)
                && !files.is_empty()
            {
                return Ok(Detected::DicomFolder(files));
            }
            return Ok(Detected::Path(sniff_magic(path)?));
        }
        ByName::Unknown => false,
    };
    // A file that cannot be opened takes the path-based route, so the error it
    // reports is the one it always has.
    let Ok(source) = petunia_core::source::open_file(path) else {
        return Ok(Detected::Path(detect_backend(path)?));
    };
    let (backend, parsed) = if tiff { route_tiff_source(&source) } else { sniff_source(path, &source)? };
    Ok(Detected::Opened(backend, source, parsed))
}

/// [`sniff_magic`] over an opened file.
fn sniff_source(path: &Path, source: &Arc<dyn Source>) -> Result<(Backend, Option<ParsedTiff>)> {
    if let Some(tiff) = sniffed_tiff(source) {
        return Ok(tiff);
    }
    sniff_other(path, source).map(|backend| (backend, None))
}

/// The dialect of `source` and its directories, when its first bytes are a
/// TIFF's.
fn sniffed_tiff(source: &Arc<dyn Source>) -> Option<(Backend, Option<ParsedTiff>)> {
    let head = source.range(0, source.len().min(4) as usize).ok()?;
    let magic = |order: fn([u8; 2]) -> u16| matches!(order([head[2], head[3]]), 42 | 43);
    let tiff = head.len() == 4 && ((&head[..2] == b"II" && magic(u16::from_le_bytes)) || (&head[..2] == b"MM" && magic(u16::from_be_bytes)));
    tiff.then(|| route_tiff_source(source))
}

/// [`sniff_magic`] over an opened file that is not a TIFF.
fn sniff_other(path: &Path, source: &Arc<dyn Source>) -> Result<Backend> {
    let head = source.range(0, source.len().min(256) as usize)?;
    if head.len() < 4 {
        return Err(Error::InvalidFormat(format!(
            "file {path:?} too short to sniff magic"
        )));
    }
    let mut bytes = [0u8; 8];
    let n = head.len().min(8);
    bytes[..n].copy_from_slice(&head[..n]);

    if std::str::from_utf8(&head).is_ok_and(|text| text.contains("[Virtual Microscope Specimen]")) {
        return Ok(Backend::Vms);
    }
    if n >= 8 && &bytes == b"ZISRAWFI" {
        return Ok(Backend::Czi);
    }
    if n >= 8 && bytes == [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1] {
        #[cfg(feature = "zvi")]
        if petunia_zvi::is_zvi_source(source) {
            return Ok(Backend::Zvi);
        }
        return Err(Error::UnsupportedFormat(format!(
            "{path:?} is an OLE2 compound file but not a Zeiss ZVI \
             (no /Image storage)"
        )));
    }
    #[cfg(feature = "isyntax")]
    if petunia_isyntax::has_isyntax_shape(&bytes) {
        return Ok(Backend::Isyntax);
    }
    #[cfg(feature = "kfbio")]
    if petunia_kfbio::header::has_kfb_shape(&bytes) {
        return Ok(Backend::Kfbio);
    }
    if let Some(backend) = raster_by_signature(&bytes[..n]) {
        return Ok(backend);
    }
    Err(Error::UnsupportedFormat(format!(
        "no recognised header in {path:?}"
    )))
}

/// Open `backend` over `source` when it is one of the readers that take a
/// TIFF's directories as [`route_tiff_source`] walked them, handing them
/// `parsed` so the file is not walked again. `path` is where a local file is.
/// `Err` gives the source back for any other backend, and for an OME-TIFF whose
/// name alone says so, which has no `parsed`.
fn open_tiff_family(
    backend: Backend,
    source: Arc<dyn Source>,
    parsed: Option<ParsedTiff>,
    path: Option<&Path>,
) -> std::result::Result<Result<Scan>, Arc<dyn Source>> {
    // Unused in a build with none of these readers.
    #[allow(unused_macros)]
    macro_rules! open {
        ($reader:ident) => {
            Ok(match parsed {
                Some((reader, ifds)) => $reader::Scan::from_parsed(source, reader, ifds),
                None => $reader::Scan::from_source(source),
            }
            .map(|scan| scan.to_scan()))
        };
    }
    match backend {
        #[cfg(feature = "philips")]
        Backend::Philips => open!(petunia_philips),
        #[cfg(feature = "huron")]
        Backend::Huron => open!(petunia_huron),
        #[cfg(feature = "ventana")]
        Backend::Ventana => open!(petunia_ventana),
        #[cfg(feature = "qptiff")]
        Backend::Qptiff => open!(petunia_qptiff),
        #[cfg(feature = "ome-tiff")]
        Backend::OmeTiff => match parsed {
            Some(parsed) => Ok(open_ome_by_content(source, parsed, path)),
            None => Err(source),
        },
        #[cfg(all(feature = "tiff", not(feature = "ome-tiff")))]
        Backend::Tiff if parsed.as_ref().is_some_and(|(reader, ifds)| petunia_tiff::ome::is_ome_tiff(reader, ifds)) => {
            let note = "The file holds OME metadata, and this build reads it as a plain TIFF without that metadata; \
                        the `ome-tiff` Cargo feature adds the reader for it";
            open!(petunia_tiff).map(|opened| opened.map(|scan| with_note_first(scan, Note::material(note))))
        }
        #[cfg(feature = "tiff")]
        Backend::Tiff => open!(petunia_tiff),
        _ => {
            let _ = (parsed, path);
            Err(source)
        }
    }
}

/// Open the TIFF over `source` that its content, and not its name, makes an
/// OME-TIFF. `path` is where a local file is, whose folder holds the other
/// files of a set.
///
/// The generic reader takes a file whose OME metadata cannot be read or is that
/// of other pages, as it takes a file without any, and a note says so first. Its
/// error is the one returned when it fails too, since that is what keeps the
/// pixels from being read, whatever becomes of the metadata.
///
/// # Errors
///
/// [`Error::Io`] when the file itself cannot be read, which says nothing about
/// its metadata, and the generic reader's errors.
#[cfg(feature = "ome-tiff")]
fn open_ome_by_content(source: Arc<dyn Source>, (reader, ifds): ParsedTiff, path: Option<&Path>) -> Result<Scan> {
    let why = match petunia_ome_tiff::Scan::from_parsed(Arc::clone(&source), reader, ifds, path) {
        Ok(scan) => match scan.mismatch() {
            None => return Ok(scan.to_scan()),
            Some(why) => format!("does not fit its pages ({why})"),
        },
        Err(e) if is_failed_read(&e) => {
            // A set's other files are read too, and one that cannot be is no
            // reason to refuse this one. Without the folder, this one is all
            // there is to read.
            if path.is_none() || petunia_ome_tiff::Scan::from_source(Arc::clone(&source)).is_err_and(|e| is_failed_read(&e)) {
                return Err(e);
            }
            format!("could not be read ({e})")
        }
        Err(e) => format!("could not be read ({e})"),
    };
    #[cfg(feature = "tiff")]
    {
        let scan = petunia_tiff::Scan::from_source(source)?.to_scan();
        Ok(with_note_first(scan, Note::material(format!("The file holds OME metadata that {why}; reading it as a plain TIFF without that metadata"))))
    }
    #[cfg(not(feature = "tiff"))]
    Err(Error::InvalidFormat(format!(
        "the file holds OME metadata that {why}, and reading it as a plain TIFF requires the `tiff` Cargo feature, which this build left out"
    )))
}

/// Whether `e` is a failure to read the file, where a range past its end is
/// damage in the file.
#[cfg(feature = "ome-tiff")]
fn is_failed_read(e: &Error) -> bool {
    matches!(e, Error::Io(io) if io.kind() != std::io::ErrorKind::UnexpectedEof)
}

/// `scan` with `note` ahead of its own notes.
#[cfg(feature = "tiff")]
fn with_note_first(scan: Scan, note: Note) -> Scan {
    let notes = std::iter::once(note).chain(scan.notes().iter().cloned()).collect();
    scan.with_notes(notes)
}

/// Open `backend` over `source`, `path` opened, where its reader reads one
/// file through positioned reads; any other reader opens `path` itself.
fn open_source(backend: Backend, source: Arc<dyn Source>, parsed: Option<ParsedTiff>, path: &Path) -> Result<Scan> {
    let source = match open_tiff_family(backend, source, parsed, Some(path)) {
        Ok(scan) => return scan,
        Err(source) => source,
    };
    match backend {
        #[cfg(feature = "svs")]
        Backend::Svs => Ok(petunia_svs::Scan::from_source(source)?.at_path(path).to_scan()),
        #[cfg(feature = "ndpi")]
        Backend::Ndpi => Ok(petunia_ndpi::Scan::from_source(source)?.to_scan()),
        // The raster reader decodes a whole file at a time, and maps it.
        _ => {
            drop(source);
            open_backend(backend, path)
        }
    }
}

/// Whether `name`, in lower case, is an OME-TIFF's. The last three extensions
/// mark a BigTIFF.
fn is_ome_tiff_name(name: &str) -> bool {
    [".ome.tif", ".ome.tiff", ".ome.tf2", ".ome.tf8", ".ome.btf"].iter().any(|ext| name.ends_with(ext))
}

/// The backend `path`'s name decides, if it decides one.
fn backend_by_name(path: &Path) -> ByName {
    let name_lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    if let Some(n) = &name_lower {
        if is_ome_tiff_name(n) || n.ends_with(".companion.ome") || n.ends_with(".ome.xml") {
            return ByName::Known(Backend::OmeTiff);
        }
        if n.ends_with(".ome.zarr") {
            return ByName::Known(Backend::OmeZarr);
        }
    }

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("svs") => return ByName::Known(Backend::Svs),
        Some("ndpi") => return ByName::Known(Backend::Ndpi),
        Some("vms") => return ByName::Known(Backend::Vms),
        Some("scn") => return ByName::Known(Backend::Scn),
        Some("mrxs") => return ByName::Known(Backend::Mrxs),
        Some("bif") => return ByName::Known(Backend::Ventana),
        Some("qptiff") => return ByName::Known(Backend::Qptiff),
        Some("czi") => return ByName::Known(Backend::Czi),
        Some("zvi") => return ByName::Known(Backend::Zvi),
        Some("vsi") => return ByName::Known(Backend::Vsi),
        // `.kfbf` is KFBio's other spelling; both share one container.
        Some("kfb") | Some("kfbf") => return ByName::Known(Backend::Kfbio),
        // `.i2syntax` names a v2 file, but v2 also ships as plain `.isyntax`.
        // The header names the version, not the suffix, so both extensions
        // route to one reader that branches inside.
        Some("isyntax") | Some("i2syntax") => return ByName::Known(Backend::Isyntax),
        // A `.dcm` file opens the slide it belongs to, and a folder named
        // `*.dcm` opens as a folder.
        Some("dcm") => return ByName::Known(Backend::Dicom),
        Some("ozx") => return ByName::Known(Backend::OmeZarr),
        // A bare `.zarr` is a single Zarr v3 array with no OME group. It holds
        // its pixel size and magnification in `attributes.petunia` on the array,
        // since there is no `multiscales` block to carry them.
        Some("zarr") => return ByName::Known(Backend::OmeZarr),
        // Composite `.ome.tiff` and `.ome.tif` are matched by name above. A
        // plain `.tif` is content-sniffed to separate the vendor dialects from
        // the generic tiled-TIFF reader.
        Some("tif") | Some("tiff") => return ByName::Tiff,
        _ => {}
    }

    ByName::Unknown
}

/// Whether folder `path` carries OME-Zarr metadata.
fn is_zarr_dir(path: &Path) -> bool {
    path.join(".zattrs").exists() || path.join("zarr.json").exists()
}

fn sniff_magic(path: &Path) -> Result<Backend> {
    if path.is_dir() {
        if is_zarr_dir(path) {
            return Ok(Backend::OmeZarr);
        }
        if dir_has_dcm(path) {
            return Ok(Backend::Dicom);
        }
        return Err(Error::UnsupportedFormat(format!(
            "directory {path:?} has no OME-Zarr metadata (`.zattrs` / `zarr.json`) \
             and no `.dcm` files (DICOM WSI)"
        )));
    }

    let mut bytes = [0u8; 8];
    let n = read_head(path, &mut bytes)?;
    if n < 4 {
        return Err(Error::InvalidFormat(format!(
            "file {path:?} too short to sniff magic"
        )));
    }

    if let Ok(head) = read_head_owned(path, 256)
        && let Ok(text) = std::str::from_utf8(&head)
            && text.contains("[Virtual Microscope Specimen]") {
                return Ok(Backend::Vms);
            }

    // Zeiss CZI is a segmented container whose first segment id is `ZISRAWFILE`.
    if n >= 8 && &bytes[..8] == b"ZISRAWFI" {
        return Ok(Backend::Czi);
    }

    // OLE2 Compound File Binary. The magic is shared with legacy office
    // documents, so `is_zvi` looks inside for the `/Image` storage before
    // claiming the file.
    if n >= 8 && bytes[..8] == [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1] {
        #[cfg(feature = "zvi")]
        if petunia_zvi::is_zvi(path) {
            return Ok(Backend::Zvi);
        }
        return Err(Error::UnsupportedFormat(format!(
            "{path:?} is an OLE2 compound file but not a Zeiss ZVI \
             (no /Image storage)"
        )));
    }

    // iSyntax has no binary magic - it opens with its XML header - so the
    // sniff is the root element itself. Checked before the TIFF fallthrough
    // because a `.isyntax` renamed without an extension has no other route.
    #[cfg(feature = "isyntax")]
    if petunia_isyntax::has_isyntax_shape(&bytes) {
        return Ok(Backend::Isyntax);
    }

    // KFBio frames every structure in `<u16 kind|0xF1> 0xEEEE` markers and puts
    // its `KFB` magic behind the first one, so the magic is at offset 4 rather
    // than 0 and a plain prefix check would miss it.
    #[cfg(feature = "kfbio")]
    if petunia_kfbio::header::has_kfb_shape(&bytes) {
        return Ok(Backend::Kfbio);
    }

    if let Some(backend) = raster_by_signature(&bytes[..n]) {
        return Ok(backend);
    }

    // A bare TIFF magic, classic (42) or BigTIFF (43) in either byte order,
    // with no format-specific extension falls through to the generic tiled
    // reader. The vendor formats matched by extension above never reach here.
    if &bytes[..2] == b"II" && matches!(u16::from_le_bytes([bytes[2], bytes[3]]), 42 | 43) {
        return Ok(route_tiff(path));
    }
    if &bytes[..2] == b"MM" && matches!(u16::from_be_bytes([bytes[2], bytes[3]]), 42 | 43) {
        return Ok(route_tiff(path));
    }

    Err(Error::UnsupportedFormat(format!(
        "no recognised header in {path:?}"
    )))
}

/// A failure to open or read `path`, as the i/o error it is, with the path
/// in its message. A mistyped path is then a missing file to the caller, where
/// calling it a malformed slide would send them to the wrong place.
fn io_at(path: &Path, e: std::io::Error) -> Error {
    Error::Io(std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

fn read_head(path: &Path, buf: &mut [u8]) -> Result<usize> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| io_at(path, e))?;
    f.read(buf).map_err(|e| io_at(path, e))
}

fn read_head_owned(path: &Path, n: usize) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| io_at(path, e))?;
    let mut buf = vec![0u8; n];
    let read = f.read(&mut buf).map_err(|e| io_at(path, e))?;
    buf.truncate(read);
    Ok(buf)
}

fn open_backend(backend: Backend, path: &Path) -> Result<Scan> {
    match backend {
        Backend::Svs => open_svs(path),
        Backend::Ndpi => open_ndpi(path),
        Backend::OmeTiff => open_ome_tiff(path),
        Backend::Tiff => open_tiff(path),
        Backend::Philips => open_philips(path),
        Backend::Trestle => open_trestle(path),
        Backend::Huron => open_huron(path),
        Backend::Ventana => open_ventana(path),
        Backend::Qptiff => open_qptiff(path),
        Backend::Czi => open_czi(path),
        Backend::OmeZarr => open_ome_zarr(path),
        Backend::Dicom => open_dicom(path),
        Backend::Vms => open_vms(path),
        Backend::Scn => open_scn(path),
        Backend::Mrxs => open_mrxs(path),
        Backend::Zvi => open_zvi(path),
        Backend::Vsi => open_vsi(path),
        Backend::Kfbio => open_kfbio(path),
        Backend::Isyntax => open_isyntax(path),
        Backend::Jpeg => open_jpeg(path),
        Backend::Png => open_png(path),
    }
}

/// A plain JPEG or PNG, from its signature.
///
/// A local image is always told by its bytes, never its extension, so one
/// saved under the other's name still opens.
fn raster_by_signature(head: &[u8]) -> Option<Backend> {
    if head.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some(Backend::Jpeg)
    } else if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(Backend::Png)
    } else {
        None
    }
}

fn dir_has_dcm(path: &Path) -> bool {
    let entries = match std::fs::read_dir(path) {
        Ok(e) => e,
        Err(_) => return false,
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && let Some(name) = p.file_name().and_then(|n| n.to_str())
                && name.to_ascii_lowercase().ends_with(".dcm") {
                    return true;
                }
    }
    false
}

// ---------- per-backend openers (feature-gated stubs) ----------

#[cfg(feature = "svs")]
fn open_svs(path: &Path) -> Result<Scan> {
    Ok(petunia_svs::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "svs"))]
fn open_svs(_: &Path) -> Result<Scan> {
    disabled("svs")
}

#[cfg(feature = "ndpi")]
fn open_ndpi(path: &Path) -> Result<Scan> {
    Ok(petunia_ndpi::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "ndpi"))]
fn open_ndpi(_: &Path) -> Result<Scan> {
    disabled("ndpi")
}

#[cfg(feature = "ome-tiff")]
fn open_ome_tiff(path: &Path) -> Result<Scan> {
    Ok(petunia_ome_tiff::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "ome-tiff"))]
fn open_ome_tiff(_: &Path) -> Result<Scan> {
    disabled("ome-tiff")
}

#[cfg(feature = "tiff")]
fn open_tiff(path: &Path) -> Result<Scan> {
    Ok(petunia_tiff::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "tiff"))]
fn open_tiff(_: &Path) -> Result<Scan> {
    disabled("tiff")
}

#[cfg(feature = "philips")]
fn open_philips(path: &Path) -> Result<Scan> {
    Ok(petunia_philips::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "philips"))]
fn open_philips(_: &Path) -> Result<Scan> {
    disabled("philips")
}

#[cfg(feature = "trestle")]
fn open_trestle(path: &Path) -> Result<Scan> {
    Ok(petunia_trestle::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "trestle"))]
fn open_trestle(_: &Path) -> Result<Scan> {
    disabled("trestle")
}

#[cfg(feature = "czi")]
fn open_czi(path: &Path) -> Result<Scan> {
    Ok(petunia_czi::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "czi"))]
fn open_czi(_: &Path) -> Result<Scan> {
    disabled("czi")
}

/// [`route_tiff`] over an already-open [`Source`], for a remote slide, where
/// there is no local file to sniff, and for a local one [`open`] has mapped.
fn route_tiff_source(source: &Arc<dyn Source>) -> (Backend, Option<ParsedTiff>) {
    // The dialects are told apart by tags of the first directory. The file's
    // directories are walked once here, for every sniffer and for the reader
    // that then opens it, where each asking on its own would walk them again.
    let parsed = petunia_core::tiff::TiffReader::from_source(Arc::clone(source)).ok();
    (route_parsed_tiff(source, parsed.as_ref()), parsed)
}

/// The directories of a TIFF, as [`petunia_core::tiff::TiffReader::from_source`]
/// walked them.
type ParsedTiff = (petunia_core::tiff::TiffReader, Vec<petunia_core::tiff::Ifd>);

/// The dialect of the TIFF over `source`, whose directories are `parsed`
/// when they could be read.
fn route_parsed_tiff(source: &Arc<dyn Source>, parsed: Option<&ParsedTiff>) -> Backend {
    if let Some((reader, ifds)) = parsed {
        let _ = (reader, ifds);
        #[cfg(feature = "philips")]
        if petunia_philips::is_philips_tiff(reader, ifds) {
            return Backend::Philips;
        }
        #[cfg(feature = "trestle")]
        if petunia_trestle::is_trestle_tiff(reader, ifds) {
            return Backend::Trestle;
        }
        #[cfg(feature = "huron")]
        if petunia_huron::is_huron_tiff(reader, ifds) {
            return Backend::Huron;
        }
        // Ventana mostly writes `.bif` and Akoya `.qptiff`, which are matched by
        // extension above, but both write `.tif` too.
        #[cfg(feature = "ventana")]
        if petunia_ventana::is_ventana_tiff(reader, ifds) {
            return Backend::Ventana;
        }
        #[cfg(feature = "qptiff")]
        if petunia_qptiff::is_qptiff_tiff(reader, ifds) {
            return Backend::Qptiff;
        }
    }
    // A `.vsi` really is a classic TIFF, so one reaching here by magic alone
    // would otherwise open as a handful of tiny previews with no slide. Route
    // it even though the reader then refuses a ranged source: reporting that
    // VSI cannot be opened remotely is true, and five thumbnails are not.
    #[cfg(feature = "vsi")]
    if petunia_vsi::is_vsi_source(source) {
        return Backend::Vsi;
    }
    let _ = source;
    // Any program may write OME-XML, so a vendor's own format comes before it.
    #[cfg(feature = "ome-tiff")]
    if parsed.is_some_and(|(reader, ifds)| petunia_ome_tiff::is_ome_tiff(reader, ifds)) {
        return Backend::OmeTiff;
    }
    Backend::Tiff
}

/// [`route_tiff_source`] over the file at `path`.
///
/// An unreadable or missing path is a `Tiff`, so [`Backend::detect`] on a bare
/// path still resolves.
fn route_tiff(path: &Path) -> Backend {
    petunia_core::source::open_file(path).map_or(Backend::Tiff, |source| route_tiff_source(&source).0)
}

#[cfg(feature = "ome-zarr")]
fn open_ome_zarr(path: &Path) -> Result<Scan> {
    Ok(petunia_ome_zarr::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "ome-zarr"))]
fn open_ome_zarr(_: &Path) -> Result<Scan> {
    disabled("ome-zarr")
}

#[cfg(feature = "dicom")]
fn open_dicom(path: &Path) -> Result<Scan> {
    Ok(petunia_dicom::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "dicom"))]
fn open_dicom(_: &Path) -> Result<Scan> {
    disabled("dicom")
}

#[cfg(feature = "vms")]
fn open_vms(path: &Path) -> Result<Scan> {
    Ok(petunia_vms::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "vms"))]
fn open_vms(_: &Path) -> Result<Scan> {
    disabled("vms")
}

#[cfg(feature = "scn")]
fn open_scn(path: &Path) -> Result<Scan> {
    Ok(petunia_scn::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "scn"))]
fn open_scn(_: &Path) -> Result<Scan> {
    disabled("scn")
}

#[cfg(feature = "mrxs")]
fn open_mrxs(path: &Path) -> Result<Scan> {
    Ok(petunia_mrxs::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "mrxs"))]
fn open_mrxs(_: &Path) -> Result<Scan> {
    disabled("mrxs")
}

#[cfg(feature = "huron")]
fn open_huron(path: &Path) -> Result<Scan> {
    Ok(petunia_huron::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "huron"))]
fn open_huron(_: &Path) -> Result<Scan> {
    disabled("huron")
}

#[cfg(feature = "ventana")]
fn open_ventana(path: &Path) -> Result<Scan> {
    Ok(petunia_ventana::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "ventana"))]
fn open_ventana(_: &Path) -> Result<Scan> {
    disabled("ventana")
}

#[cfg(feature = "qptiff")]
fn open_qptiff(path: &Path) -> Result<Scan> {
    Ok(petunia_qptiff::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "qptiff"))]
fn open_qptiff(_: &Path) -> Result<Scan> {
    disabled("qptiff")
}

#[cfg(feature = "zvi")]
fn open_zvi(path: &Path) -> Result<Scan> {
    Ok(petunia_zvi::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "zvi"))]
fn open_zvi(_: &Path) -> Result<Scan> {
    disabled("zvi")
}

#[cfg(feature = "vsi")]
fn open_vsi(path: &Path) -> Result<Scan> {
    Ok(petunia_vsi::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "vsi"))]
fn open_vsi(_: &Path) -> Result<Scan> {
    disabled("vsi")
}

#[cfg(feature = "kfbio")]
fn open_kfbio(path: &Path) -> Result<Scan> {
    Ok(petunia_kfbio::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "kfbio"))]
fn open_kfbio(_: &Path) -> Result<Scan> {
    disabled("kfbio")
}

#[cfg(feature = "isyntax")]
fn open_isyntax(path: &Path) -> Result<Scan> {
    Ok(petunia_isyntax::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "isyntax"))]
fn open_isyntax(_: &Path) -> Result<Scan> {
    disabled("isyntax")
}

#[cfg(feature = "jpeg")]
fn open_jpeg(path: &Path) -> Result<Scan> {
    Ok(petunia_raster::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "jpeg"))]
fn open_jpeg(_: &Path) -> Result<Scan> {
    disabled("jpeg")
}

#[cfg(feature = "png")]
fn open_png(path: &Path) -> Result<Scan> {
    Ok(petunia_raster::Scan::open(path)?.to_scan())
}
#[cfg(not(feature = "png"))]
fn open_png(_: &Path) -> Result<Scan> {
    disabled("png")
}

#[allow(dead_code)]
fn disabled(feature: &str) -> Result<Scan> {
    Err(Error::UnsupportedFormat(format!(
        "petunia: backend for this file requires the `{feature}` Cargo feature, which \
         this build left out (add it to petunia's `features`, or drop `default-features = false`)"
    )))
}

#[cfg(all(test, feature = "tiff"))]
mod tiff_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A URL is told from a path before the filesystem is asked, so a build
    /// that cannot read one says so, where a path of that name would report a
    /// missing file.
    #[cfg(not(feature = "remote"))]
    #[test]
    fn a_url_is_refused_by_name_without_remote() {
        let Err(Error::UnsupportedFormat(msg)) = open("https://example.org/slide.svs") else {
            panic!("a URL opened, or failed as a path would");
        };
        assert!(msg.contains("`remote` feature") && msg.contains("https"), "{msg}");
    }

    #[test]
    fn a_scheme_in_capitals_is_a_url() {
        for scheme in REMOTE_SCHEMES {
            for url in [format!("{scheme}://host/a.svs"), format!("{}://host/a.svs", scheme.to_uppercase())] {
                assert!(looks_like_url(&url), "{url}");
            }
        }
        assert!(looks_like_url("Https://host/a.svs"));
        assert!(!looks_like_url("HTTPS://") && !looks_like_url("C://slides/a.svs"));
    }

    /// A URL is refused because the format is of several files or because this
    /// build has no reader for it, and the error says which.
    #[cfg(all(feature = "remote", unix))]
    #[test]
    fn a_remote_open_says_what_is_in_the_way() {
        let refused = |scheme: &str, name: &str| {
            let file = std::env::temp_dir().join(format!("petunia-remote-{}-{name}", std::process::id()));
            std::fs::write(&file, [0; 4096]).unwrap();
            let opened = open_remote(&format!("{scheme}://{}", file.display()));
            std::fs::remove_file(&file).unwrap();
            match opened {
                Err(Error::UnsupportedFormat(why)) => why,
                Err(other) => panic!("{name}: {other}"),
                Ok(_) => panic!("{name} opened"),
            }
        };
        assert!(refused("file", "slide.mrxs").contains("sibling files"));
        #[cfg(not(feature = "czi"))]
        assert!(refused("file", "slide.czi").contains("requires the `czi` Cargo feature"));
        #[cfg(not(feature = "isyntax"))]
        assert!(refused("FILE", "slide.isyntax").contains("requires the `isyntax` Cargo feature"));
    }

    /// A URL whose name tells no format is named in the error without the
    /// password or the signature it carries.
    #[cfg(feature = "remote")]
    #[test]
    fn a_url_of_no_known_format_is_named_without_its_secrets() {
        for url in ["https://ada:hunter2@example.org/slides/a.bin", "https://example.org/slides/a.bin?sig=hunter2"] {
            let Err(Error::UnsupportedFormat(why)) = detect_remote_backend(url) else {
                panic!("{url} named a format");
            };
            assert!(why.contains("example.org/slides/a.bin") && !why.contains("hunter2"), "{why}");
        }
    }

    /// A path with no extension a reader claims is sniffed, and one that
    /// does not exist fails as a missing file, not as a malformed slide.
    #[test]
    fn a_missing_file_is_an_io_error() {
        for name in ["bin", "svs", "mrxs", "dcm", "vms", "ome.zarr", "zarr", "ozx", "czi", "isyntax", "ndpi", "scn", "png"] {
            let path = format!("no/such/slide.{name}");
            match open(&path) {
                Err(Error::Io(e)) => {
                    assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "{name}: {e}");
                    assert_eq!(e.to_string().matches(&path).count(), 1, "{e}");
                }
                Err(other) => panic!("a missing {name} reported as {other:?}"),
                Ok(_) => panic!("a missing {name} opened"),
            }
        }
    }

    /// The same of a `file` URL, whose open leaves no folder behind.
    #[cfg(all(feature = "remote", feature = "svs", feature = "ome-zarr", unix))]
    #[test]
    fn a_missing_file_url_is_an_io_error_and_makes_nothing() {
        let folder = std::env::temp_dir().join(format!("petunia-missing-url-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir(&folder).unwrap();
        for name in ["a.svs", "a.ome.zarr", "a.ozx", "deep/a.svs", "deep/a.ome.zarr", "deep/a.ozx"] {
            let url = format!("file://{}/{name}", folder.display());
            match open(&url) {
                Err(Error::Io(e)) => {
                    assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "{name}: {e}");
                    assert!(e.to_string().contains(name), "{e}");
                }
                Err(other) => panic!("a missing {name} reported as {other:?}"),
                Ok(_) => panic!("a missing {name} opened"),
            }
            assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 0, "opening {name} made a folder");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_path_that_is_no_url_is_read_from_the_filesystem() {
        // An unknown scheme and a drive letter are paths, and neither exists.
        for path in ["ftp://example.org/slide.svs", r"C:\slides\missing.svs"] {
            assert!(!matches!(open(path), Err(Error::UnsupportedFormat(m)) if m.contains("remote")), "{path}");
        }
    }
}
