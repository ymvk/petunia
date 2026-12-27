// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Which page of which file holds each plane of an image.
//!
//! OME-XML says it with `<TiffData>` elements. Most files store their planes in
//! dimension order, one image after another, and their elements say no more
//! than that. Others store them in another order, leave out planes that were
//! never acquired, or are one file of a set, whose elements each name the file
//! their planes are in, a sibling of the one opened. This module reads those
//! elements into a [`PlaneMap`] per image, and [`FileSet`] opens the siblings
//! when their planes are first read.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use petunia_core::{DimensionOrder, Error, Result, Source};
use petunia_tiff::pyramid::is_reduced_resolution;
use petunia_tiff::InnerLevel;

use crate::ome_xml::{OmeImage, OmeMetadata, TiffData};
use crate::tiff::{tags, Ifd, TiffReader};

/// A plane's timepoint, focal plane and channel plane. A channel plane is a
/// page's worth of channels, so an RGB image has one.
pub(crate) type PlaneAt = [u32; 3];

/// A page of one of a set's files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PageAt {
    pub file: u32,
    /// The page's number, as `IFD` counts it.
    pub page: u32,
}

/// The file the scan was opened on, among a set's files.
pub(crate) const HERE: u32 = 0;

/// The files of a set kept open at a time. A set can hold a file per plane, and
/// a process may not open that many.
const OPEN_FILES: usize = 32;

/// The least bytes a page takes in a file, a directory of the four entries that
/// every page needs. It bounds the pages an element can claim of a file.
const LEAST_PAGE: u64 = 54;

/// One file, with its pages.
pub(crate) struct TiffFile {
    source: Arc<dyn Source>,
    pub reader: TiffReader,
    pub ifds: Vec<Ifd>,
    /// The reduced copies that follow each full-size page in the file.
    reduced: HashMap<usize, Vec<usize>>,
    /// The full-size pages, when page numbers count only those.
    numbered: Option<Vec<usize>>,
    /// The levels of the pages read so far, by page number.
    levels: Mutex<HashMap<u32, Arc<Vec<InnerLevel>>>>,
}

impl TiffFile {
    pub(crate) fn new(source: Arc<dyn Source>) -> Result<TiffFile> {
        let (reader, ifds) = TiffReader::from_source(Arc::clone(&source))?;
        let mut reduced: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut last = None;
        for (i, ifd) in ifds.iter().enumerate() {
            if !is_reduced_resolution(&reader, ifd) {
                last = Some(i);
            } else if let Some(full) = last {
                reduced.entry(full).or_default().push(i);
            }
        }
        Ok(TiffFile { source, reader, ifds, reduced, numbered: None, levels: Mutex::default() })
    }

    /// The first page's `ImageDescription`, empty when it has none.
    pub(crate) fn description(&self) -> Result<String> {
        let entry = self.ifds.first().and_then(|ifd| ifd.get(tags::IMAGE_DESCRIPTION));
        Ok(entry.map(|e| self.reader.entry_ascii(e)).transpose()?.unwrap_or_default())
    }

    /// The full-size pages, in file order.
    pub(crate) fn full_pages(&self) -> Vec<usize> {
        (0..self.ifds.len()).filter(|&i| !is_reduced_resolution(&self.reader, &self.ifds[i])).collect()
    }

    /// Take page numbers as the metadata counts them, from the numbers `asked`
    /// of this file.
    ///
    /// A number counts every directory of the file. A file that keeps reduced
    /// copies among its pages can count only the full-size ones, which shows
    /// when a number lands on a copy.
    fn number(&mut self, asked: &[u32]) {
        let on_copy = |&page: &u32| self.ifds.get(page as usize).is_some_and(|ifd| is_reduced_resolution(&self.reader, ifd));
        if !self.reduced.is_empty() && asked.iter().any(on_copy) {
            self.numbered = Some(self.full_pages());
        }
    }

    /// The directory of page number `page`.
    pub(crate) fn directory(&self, page: u32) -> Option<usize> {
        match &self.numbered {
            Some(full) => full.get(page as usize).copied(),
            None => ((page as usize) < self.ifds.len()).then_some(page as usize),
        }
    }

    /// The samples a pixel of page number `page` has, or `None` past the last
    /// page.
    fn samples(&self, page: u32) -> Result<Option<u32>> {
        let Some(i) = self.directory(page) else { return Ok(None) };
        let entry = self.ifds[i].get(tags::SAMPLES_PER_PIXEL);
        Ok(Some(entry.map(|e| self.reader.entry_scalar_u32(e)).transpose()?.unwrap_or(1).max(1)))
    }

    fn pages(&self) -> u32 {
        self.numbered.as_ref().map_or(self.ifds.len(), Vec::len) as u32
    }

    /// The decoders of every resolution of the page at directory `i`, the
    /// largest first. They are the page, its SubIFDs, and the reduced copies
    /// after it.
    pub(crate) fn pyramid(&self, i: usize) -> Result<Vec<InnerLevel>> {
        let top = &self.ifds[i];
        // A palette page reads as the samples it stores. Its colour map is a
        // channel's display table, not what was measured.
        let decoder = |ifd: &Ifd| InnerLevel::from_ifd_unmapped(Arc::clone(&self.source), &self.reader, ifd);
        let mut levels = vec![decoder(top)?];
        if let Some(e) = top.get(tags::SUB_IFDS) {
            // An offset of 0 is a slot a writer left unfilled, not an IFD at
            // the head of the file.
            for offset in self.reader.entry_u64(e)?.into_iter().filter(|&offset| offset != 0) {
                levels.push(decoder(&self.reader.read_ifd(offset)?.0)?);
            }
        }
        for &copy in self.reduced.get(&i).into_iter().flatten() {
            levels.push(decoder(&self.ifds[copy])?);
        }
        levels.sort_by_key(|l| std::cmp::Reverse(l.info.width));
        Ok(levels)
    }

    /// [`TiffFile::pyramid`] of page number `page`, kept for the next read.
    pub(crate) fn levels(&self, page: u32) -> Result<Arc<Vec<InnerLevel>>> {
        let kept = || self.levels.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(levels) = kept().get(&page) {
            return Ok(Arc::clone(levels));
        }
        let i = self
            .directory(page)
            .ok_or_else(|| Error::InvalidFormat(format!("page {page} is past the {} the file holds", self.pages())))?;
        let levels = Arc::new(self.pyramid(i)?);
        kept().insert(page, Arc::clone(&levels));
        Ok(levels)
    }
}

/// A file a set's metadata names.
struct Named {
    /// As the metadata spells it, or its identifier when it has no name.
    name: String,
    /// `None` for the file opened, and for one that is not there.
    path: Option<PathBuf>,
    bytes: u64,
    /// The page numbers the metadata gives for it.
    asked: Vec<u32>,
}

/// The files that hold an image's planes, the one opened and its siblings.
pub(crate) struct FileSet {
    here: Option<Arc<TiffFile>>,
    /// The first is the file opened ([`HERE`]).
    files: Vec<Named>,
    /// The siblings open now, the last used last.
    open: Mutex<Vec<(u32, Arc<TiffFile>)>>,
}

impl FileSet {
    /// The set's file `k`, opened if it is not.
    ///
    /// # Errors
    ///
    /// When the file is not there or is no TIFF, with its name.
    pub(crate) fn file(&self, k: u32) -> Result<Arc<TiffFile>> {
        if k == HERE
            && let Some(here) = &self.here
        {
            return Ok(Arc::clone(here));
        }
        let open = || self.open.lock().unwrap_or_else(PoisonError::into_inner);
        {
            let mut open = open();
            if let Some(at) = open.iter().position(|(file, _)| *file == k) {
                let used = open.remove(at);
                let file = Arc::clone(&used.1);
                open.push(used);
                return Ok(file);
            }
        }
        // Opened outside the lock, so that threads after different files do
        // not wait for each other.
        let named = &self.files[k as usize];
        let path = named.path.as_deref().ok_or_else(|| Error::InvalidFormat(format!("the OME-TIFF set's file {} is not there", named.name)))?;
        let mut file = petunia_core::source::open_file(path).and_then(TiffFile::new).map_err(|e| within(&named.name, e))?;
        file.number(&named.asked);
        let file = Arc::new(file);
        let mut open = open();
        if open.len() >= OPEN_FILES {
            open.remove(0);
        }
        open.push((k, Arc::clone(&file)));
        Ok(file)
    }

    /// The levels of page `at`.
    pub(crate) fn levels(&self, at: PageAt) -> Result<Arc<Vec<InnerLevel>>> {
        self.file(at.file)?.levels(at.page).map_err(|e| if at.file == HERE { e } else { within(&self.files[at.file as usize].name, e) })
    }

    fn is_there(&self, k: u32) -> bool {
        if k == HERE { self.here.is_some() } else { self.files[k as usize].path.is_some() }
    }

    /// The most pages file `k` can hold.
    fn most_pages(&self, k: u32) -> u32 {
        match &self.here {
            Some(here) if k == HERE => here.pages(),
            _ => u32::try_from(self.files[k as usize].bytes / LEAST_PAGE).unwrap_or(u32::MAX),
        }
    }

    /// The names of the files that are not there.
    fn absent(&self) -> Vec<&str> {
        self.files.iter().skip(1).filter(|f| f.path.is_none()).map(|f| f.name.as_str()).collect()
    }
}

/// `e` as an error in the file `name`.
fn within(name: &str, e: Error) -> Error {
    match e {
        Error::Io(io) => Error::Io(std::io::Error::new(io.kind(), format!("{name}: {io}"))),
        e => Error::InvalidFormat(format!("{name}: {e}")),
    }
}

/// The file called `name` in `dir`, when it is there.
///
/// Metadata written on another computer can hold a path of that computer, so a
/// name that is not a plain relative path is looked for by its last part. Only
/// `dir` and folders within it are looked in.
pub(crate) fn sibling(dir: &Path, name: &str) -> Option<PathBuf> {
    let plain = |p: &Path| p.components().next().is_some() && p.components().all(|c| matches!(c, Component::Normal(_)));
    let last = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let last = Some(last).filter(|last| *last != name);
    [Some(name), last].into_iter().flatten().map(Path::new).filter(|p| plain(p)).map(|p| dir.join(p)).find(|p| p.is_file())
}

/// Where the metadata came from, which is the file its elements mean when they
/// name none.
pub(crate) enum Home {
    /// The file opened.
    Here,
    /// Another OME-TIFF of the set, and its identifier.
    Sibling { path: PathBuf, uuid: Option<String> },
    /// A file that holds metadata alone.
    MetadataOnly,
}

/// The planes one image has and the pages that hold them.
#[derive(Debug, PartialEq)]
pub(crate) struct PlaneMap {
    /// The timepoints, focal planes and channel planes.
    pub sizes: PlaneAt,
    /// Sorted by plane.
    pub pages: Vec<(PlaneAt, PageAt)>,
    /// The timepoints, focal planes and channel planes the image has, of those
    /// its metadata declares.
    pub kept: [Vec<u32>; 3],
    /// What the metadata declares for `sizes`.
    pub declared: PlaneAt,
    /// A page that is there, whose size and samples every other one shares.
    pub model: PageAt,
}

impl PlaneMap {
    /// The page of plane `at`.
    pub(crate) fn page(&self, at: PlaneAt) -> Option<PageAt> {
        self.pages.binary_search_by_key(&at, |(plane, _)| *plane).ok().map(|i| self.pages[i].1)
    }

    /// The map of `pages`, without the timepoints, focal planes and channel
    /// planes that no page holds.
    fn compact(pages: BTreeMap<PlaneAt, PageAt>, declared: PlaneAt, model: PageAt) -> PlaneMap {
        let mut kept = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
        for at in pages.keys() {
            for (kept, &i) in kept.iter_mut().zip(at) {
                kept.insert(i);
            }
        }
        let kept = kept.map(|axis| axis.into_iter().collect::<Vec<u32>>());
        let place = |axis: usize, i: u32| kept[axis].partition_point(|&k| k < i) as u32;
        let pages = pages.into_iter().map(|([t, z, c], page)| ([place(0, t), place(1, z), place(2, c)], page)).collect();
        PlaneMap { sizes: [0, 1, 2].map(|axis| kept[axis].len() as u32), pages, kept, declared, model }
    }

    /// What this map leaves out of what the metadata declares, in words.
    pub(crate) fn left_out(&self) -> Option<String> {
        let parts: Vec<String> = ["timepoints", "focal planes", "channel planes"]
            .into_iter()
            .enumerate()
            .filter(|&(axis, _)| self.sizes[axis] != self.declared[axis])
            .map(|(axis, what)| format!("{} of {} {what}", self.sizes[axis], self.declared[axis]))
            .collect();
        (!parts.is_empty()).then(|| parts.join(", "))
    }
}

/// The axes of a plane from the one that runs fastest, as places in a
/// [`PlaneAt`].
fn fastest_first(order: DimensionOrder) -> [usize; 3] {
    const T: usize = 0;
    const Z: usize = 1;
    const C: usize = 2;
    match order {
        DimensionOrder::XYZCT => [Z, C, T],
        DimensionOrder::XYZTC => [Z, T, C],
        DimensionOrder::XYCZT => [C, Z, T],
        DimensionOrder::XYCTZ => [C, T, Z],
        DimensionOrder::XYTZC => [T, Z, C],
        DimensionOrder::XYTCZ => [T, C, Z],
    }
}

/// The planes from `at` on, in `order`.
fn planes_from(at: PlaneAt, sizes: PlaneAt, order: DimensionOrder) -> impl Iterator<Item = PlaneAt> {
    let axes = fastest_first(order);
    let inside = at.iter().zip(&sizes).all(|(i, n)| i < n);
    std::iter::successors(inside.then_some(at), move |at| {
        let mut at = *at;
        for axis in axes {
            at[axis] += 1;
            if at[axis] < sizes[axis] {
                return Some(at);
            }
            at[axis] = 0;
        }
        None
    })
}

/// Where the planes of `entries` are, for an image of `sizes`, each entry with
/// the file it means. `most_pages` is the most pages a file can hold.
///
/// An entry that gives no `PlaneCount` holds planes up to the first that
/// another entry names. The standard gives it one plane where it names a page,
/// and writers that leave the count out mean either.
fn map_planes(
    entries: &[(&TiffData, u32)],
    sizes: PlaneAt,
    samples: u32,
    order: DimensionOrder,
    most_pages: impl Fn(u32) -> u32,
) -> BTreeMap<PlaneAt, PageAt> {
    // Some writers count planes from one, and channels in samples.
    let mut firsts: Vec<PlaneAt> = entries.iter().map(|(e, _)| e.first).collect();
    let c = |firsts: &[PlaneAt]| firsts.iter().map(|at| at[2]).max().unwrap_or(0);
    if samples > 1 && c(&firsts) >= sizes[2] && firsts.iter().all(|at| at[2] % samples == 0) {
        firsts.iter_mut().for_each(|at| at[2] /= samples);
    }
    for axis in 0..3 {
        let (low, high) = (firsts.iter().map(|at| at[axis]).min(), firsts.iter().map(|at| at[axis]).max());
        if low >= Some(1) && high == Some(sizes[axis]) {
            firsts.iter_mut().for_each(|at| at[axis] -= 1);
        }
    }

    let mut named: BTreeMap<PlaneAt, PageAt> = BTreeMap::new();
    for ((entry, file), &first) in entries.iter().zip(&firsts) {
        let start = entry.ifd.unwrap_or(0);
        let count = entry.plane_count.unwrap_or(1).min(most_pages(*file).saturating_sub(start));
        for (plane, page) in planes_from(first, sizes, order).zip(start..start + count) {
            named.insert(plane, PageAt { file: *file, page });
        }
    }
    let mut filled = named.clone();
    for ((entry, file), &first) in entries.iter().zip(&firsts).filter(|((e, _), _)| e.plane_count.is_none()) {
        let start = entry.ifd.unwrap_or(0);
        for (plane, page) in planes_from(first, sizes, order).zip(start..most_pages(*file)).skip(1) {
            if named.contains_key(&plane) {
                break;
            }
            filled.insert(plane, PageAt { file: *file, page });
        }
    }
    filled
}

/// The files the images' elements name, and which of them each element means.
struct Naming<'a> {
    dir: Option<&'a Path>,
    files: Vec<Named>,
    /// The file an identifier or a name stands for.
    known: HashMap<String, u32>,
    /// The identifiers that more than one file goes by, which tell nothing.
    shared: HashSet<String>,
    /// The file an element that names none means.
    home: Option<u32>,
}

/// An identifier as it is compared, whose case and prefix writers differ on.
fn identifier(uuid: &str) -> String {
    let uuid = uuid.trim().to_ascii_lowercase();
    format!("uuid {}", uuid.strip_prefix("urn:uuid:").unwrap_or(&uuid))
}

impl<'a> Naming<'a> {
    fn add(&mut self, name: String, path: Option<PathBuf>) -> u32 {
        let bytes = path.as_deref().and_then(|p| p.metadata().ok()).map_or(0, |m| m.len());
        self.files.push(Named { name, path, bytes, asked: Vec::new() });
        self.files.len() as u32 - 1
    }

    /// The file `entry` means, or `None` when it names none and the metadata
    /// is in no TIFF.
    fn file_of(&mut self, entry: &TiffData) -> Option<u32> {
        let uuid = entry.uuid.as_deref().map(identifier).filter(|id| !self.shared.contains(id));
        if let Some(&file) = uuid.as_ref().and_then(|id| self.known.get(id)) {
            return Some(file);
        }
        let file = match (&entry.file, &entry.uuid) {
            (None, None) => return self.home,
            (Some(name), _) => match self.known.get(name) {
                Some(&file) => file,
                None => {
                    let path = self.dir.and_then(|dir| sibling(dir, name));
                    let file = self.add(name.clone(), path);
                    self.known.insert(name.clone(), file);
                    file
                }
            },
            (None, Some(uuid)) => self.add(uuid.clone(), None),
        };
        if let Some(id) = uuid {
            self.known.insert(id, file);
        }
        Some(file)
    }
}

/// How the planes of a scan's images are stored.
pub(crate) enum Layout {
    /// Page after page in the file opened, in dimension order.
    InOrder(Option<String>),
    /// As a map says for each image, `None` where none of its planes is there.
    Mapped { set: Arc<FileSet>, maps: Vec<Option<PlaneMap>>, absent: Vec<String> },
}

/// How the images of `ome` are stored, whose metadata is at `home`.
///
/// `here` is the TIFF opened, `own_uuid` its identifier and `path` where it is,
/// when it is a local file. `in_order` gives, for each image, the pages that
/// reading in dimension order would take, and its sizes.
///
/// # Errors
///
/// When none of the files of an image opens.
pub(crate) fn layout(
    ome: &OmeMetadata,
    home: Home,
    here: Option<TiffFile>,
    own_uuid: Option<&str>,
    path: Option<&Path>,
    in_order: impl Fn(&TiffFile) -> Vec<(PlaneAt, Vec<usize>)>,
) -> Result<(Option<Arc<TiffFile>>, Layout)> {
    let ours = matches!(home, Home::Here);
    let entries: Vec<&[TiffData]> = ome.images.iter().map(|im| im.pixels.tiff_data.as_slice()).collect();
    if ours && entries.iter().all(|e| e.is_empty()) {
        return Ok((here.map(Arc::new), Layout::InOrder(None)));
    }

    // Which file each element means.
    let mut goes_by: HashMap<String, HashSet<&str>> = HashMap::new();
    let mut last = None;
    for entry in entries.iter().copied().flatten() {
        // A file's elements mostly follow each other.
        if last.replace((&entry.uuid, &entry.file)) == Some((&entry.uuid, &entry.file)) {
            continue;
        }
        if let (Some(uuid), Some(name)) = (&entry.uuid, &entry.file) {
            goes_by.entry(identifier(uuid)).or_default().insert(name);
        }
    }
    let own_name = path.and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned());
    let mut naming = Naming {
        dir: path.and_then(Path::parent),
        files: Vec::new(),
        known: HashMap::new(),
        shared: goes_by.into_iter().filter(|(_, names)| names.len() > 1).map(|(id, _)| id).collect(),
        home: ours.then_some(HERE),
    };
    naming.add(own_name.clone().unwrap_or_default(), None);
    if here.is_some() {
        naming.known.extend(own_name.map(|name| (name, HERE)));
        naming.known.extend(own_uuid.map(|uuid| (identifier(uuid), HERE)));
    }
    if let Home::Sibling { path, uuid } = home {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let file = naming.add(name.clone(), Some(path));
        naming.known.insert(name, file);
        naming.known.extend(uuid.map(|uuid| (identifier(&uuid), file)));
        naming.home = Some(file);
    }
    let mut last: Option<(&TiffData, Option<u32>)> = None;
    let mut meant: Vec<Vec<(&TiffData, u32)>> = Vec::with_capacity(entries.len());
    for image in &entries {
        let mut files = Vec::with_capacity(image.len());
        for entry in *image {
            let file = match last {
                Some((e, file)) if (&e.uuid, &e.file) == (&entry.uuid, &entry.file) => file,
                _ => naming.file_of(entry),
            };
            last = Some((entry, file));
            files.extend(file.map(|file| (entry, file)));
        }
        meant.push(files);
    }

    // One file that is not there, in metadata of our own, is this one under
    // the name it had when it was written.
    let used: HashSet<u32> = meant.iter().flatten().map(|(_, file)| *file).collect();
    let used: Vec<u32> = used.into_iter().collect();
    if let [only] = used[..]
        && only != HERE
        && ours
        && here.is_some()
        && naming.files[only as usize].path.is_none()
    {
        meant.iter_mut().flatten().for_each(|(_, file)| *file = HERE);
        naming.files.truncate(1);
    }
    for (entry, file) in meant.iter().flatten() {
        naming.files[*file as usize].asked.push(entry.ifd.unwrap_or(0));
    }

    let here = here.map(|mut file| {
        file.number(&naming.files[HERE as usize].asked);
        Arc::new(file)
    });
    let set = FileSet { here: here.clone(), files: naming.files, open: Mutex::default() };
    let mut maps: Vec<Option<PlaneMap>> = Vec::with_capacity(meant.len());
    for (image, entries) in ome.images.iter().zip(&meant) {
        maps.push(map_image(image, entries, &set)?);
    }

    // Metadata that says no more than the order of the pages does.
    if let Some(file) = here.as_deref().filter(|_| ours && meant.iter().flatten().all(|(_, file)| *file == HERE)) {
        let says = |(e, _): &(&TiffData, u32)| e.ifd.is_some() || e.first != [0; 3];
        if !meant.iter().flatten().any(says) {
            return Ok((here, Layout::InOrder(None)));
        }
        let same = in_order(file).into_iter().zip(&maps).zip(&ome.images).all(|(((sizes, chain), map), image)| {
            if image.pixels.tiff_data.is_empty() {
                return true;
            }
            let order = crate::scan::parse_dim_order(&image.pixels.dimension_order);
            let pages = planes_from([0; 3], sizes, order).zip(&chain).map(|(plane, &i)| (plane, i));
            let pages: BTreeMap<PlaneAt, usize> = pages.collect();
            map.as_ref().is_some_and(|map| {
                map.sizes == sizes && map.pages.iter().map(|&(plane, at)| (plane, file.directory(at.page))).eq(pages.into_iter().map(|(plane, i)| (plane, Some(i))))
            })
        });
        if same {
            return Ok((here, Layout::InOrder(None)));
        }
        let mut claimed = HashSet::new();
        if maps.iter().flatten().any(|map| {
            let pages: HashSet<PageAt> = map.pages.iter().map(|(_, page)| *page).collect();
            pages.into_iter().any(|page| !claimed.insert(page))
        }) {
            let why = "The metadata gives one page to several images, which cannot be; reading the pages in the order they are stored";
            return Ok((here, Layout::InOrder(Some(why.to_owned()))));
        }
    }
    let absent = set.absent().into_iter().map(str::to_owned).collect();
    Ok((here, Layout::Mapped { set: Arc::new(set), maps, absent }))
}

/// The map of `image`, whose elements and the files they mean are `entries`,
/// or `None` when none of its planes is there.
fn map_image(image: &OmeImage, entries: &[(&TiffData, u32)], set: &FileSet) -> Result<Option<PlaneMap>> {
    let there: Vec<(&TiffData, u32)> = entries.iter().copied().filter(|(_, file)| set.is_there(*file)).collect();
    // The samples a page holds say how many channels a plane has. The file
    // opened is asked first, so that no sibling is opened that is not needed.
    // One that does not open is passed over here, and is an error when it is
    // read.
    let mut failed: BTreeMap<u32, Error> = BTreeMap::new();
    let mut model = None;
    let (ours, others): (Vec<_>, Vec<_>) = there.iter().partition(|(_, file)| *file == HERE);
    for &(entry, file) in ours.into_iter().chain(others) {
        let page = PageAt { file, page: entry.ifd.unwrap_or(0) };
        if failed.contains_key(&file) {
            continue;
        }
        match set.file(file).and_then(|file| file.samples(page.page)) {
            Ok(Some(samples)) => {
                model = Some((page, samples));
                break;
            }
            Ok(None) => {}
            Err(e) => {
                failed.insert(file, e);
            }
        }
    }
    let Some((model, samples)) = model else {
        return failed.into_values().next().map_or(Ok(None), Err);
    };
    let pixels = &image.pixels;
    let size_c = pixels.size_c.max(1);
    let planes_c = if size_c.is_multiple_of(samples) { size_c / samples } else { (pixels.channels.len() as u32).max(1) };
    let sizes = [pixels.size_t.max(1), pixels.size_z.max(1), planes_c];
    let order = crate::scan::parse_dim_order(&pixels.dimension_order);
    let pages = map_planes(&there, sizes, samples, order, |file| set.most_pages(file));
    Ok((!pages.is_empty()).then(|| PlaneMap::compact(pages, sizes, model)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(ifd: Option<u32>, first: PlaneAt, plane_count: Option<u32>) -> TiffData {
        TiffData { ifd, first, plane_count, uuid: None, file: None }
    }

    /// The map of `entries`, each in the file given with it, as `(plane, file,
    /// page)`.
    fn map(entries: &[(TiffData, u32)], sizes: PlaneAt, samples: u32, order: DimensionOrder) -> Vec<(PlaneAt, u32, u32)> {
        let entries: Vec<_> = entries.iter().map(|(e, file)| (e, *file)).collect();
        map_planes(&entries, sizes, samples, order, |_| 12).into_iter().map(|(at, page)| (at, page.file, page.page)).collect()
    }

    #[test]
    fn planes_run_in_the_order_the_image_names() {
        for (order, second, third) in [
            (DimensionOrder::XYZCT, [0, 1, 0], [0, 0, 1]),
            (DimensionOrder::XYZTC, [0, 1, 0], [1, 0, 0]),
            (DimensionOrder::XYCZT, [0, 0, 1], [0, 1, 0]),
            (DimensionOrder::XYCTZ, [0, 0, 1], [1, 0, 0]),
            (DimensionOrder::XYTZC, [1, 0, 0], [0, 1, 0]),
            (DimensionOrder::XYTCZ, [1, 0, 0], [0, 0, 1]),
        ] {
            let planes: Vec<PlaneAt> = planes_from([0; 3], [2, 2, 2], order).collect();
            assert_eq!((planes.len(), planes[1], planes[2]), (8, second, third), "{order}");
            assert_eq!(planes.iter().collect::<BTreeSet<_>>().len(), 8, "{order}");
        }
        assert_eq!(planes_from([0, 2, 0], [2, 2, 2], DimensionOrder::XYZCT).count(), 0);
    }

    #[test]
    fn an_entry_without_a_count_holds_planes_up_to_the_next_one_named() {
        let sizes = [1, 3, 2];
        let order = DimensionOrder::XYZCT;
        // A file a channel, neither with a count.
        let got = map(&[(entry(None, [0; 3], None), 0), (entry(None, [0, 0, 1], None), 1)], sizes, 1, order);
        assert_eq!(got.len(), 6);
        assert!(got.iter().all(|&([_, z, c], file, page)| (file, page) == (c, z)), "{got:?}");
        // A plane an entry, with no counts.
        let one = |z, c, page| (entry(Some(page), [0, z, c], None), 0);
        let got = map(&[one(0, 0, 5), one(1, 0, 4), one(2, 0, 3), one(0, 1, 2), one(1, 1, 1), one(2, 1, 0)], sizes, 1, order);
        assert_eq!(got.iter().map(|p| p.2).collect::<Vec<_>>(), [5, 2, 4, 1, 3, 0]);
        // One count holds its planes, and nothing after them.
        assert_eq!(map(&[(entry(Some(1), [0; 3], Some(2)), 0)], sizes, 1, order), [([0, 0, 0], 0, 1), ([0, 1, 0], 0, 2)]);
        assert_eq!(map(&[(entry(Some(1), [0; 3], Some(0)), 0)], sizes, 1, order), []);
    }

    #[test]
    fn planes_counted_from_one_and_channels_counted_in_samples_are_taken_as_meant() {
        let order = DimensionOrder::XYZCT;
        let one = |z, c, page| (entry(Some(page), [0, z, c], Some(1)), 0);
        let from_one = map(&[one(1, 0, 0), one(2, 0, 1), one(3, 0, 2)], [1, 3, 1], 1, order);
        assert_eq!(from_one, [([0, 0, 0], 0, 0), ([0, 1, 0], 0, 1), ([0, 2, 0], 0, 2)]);
        let in_samples = map(&[one(0, 0, 0), one(0, 3, 1)], [1, 1, 2], 3, order);
        assert_eq!(in_samples, [([0, 0, 0], 0, 0), ([0, 0, 1], 0, 1)]);
        // A plane past the end is no plane.
        assert_eq!(map(&[one(0, 0, 0), one(9, 0, 1)], [1, 3, 1], 1, order).len(), 1);
    }

    /// Sizes and counts that no file could fill take no more than the pages
    /// there are.
    #[test]
    fn a_claim_of_more_planes_than_pages_is_cut_to_the_pages() {
        let all = [u32::MAX; 3];
        for count in [None, Some(u32::MAX)] {
            for ifd in [Some(0), Some(7), Some(12), Some(u32::MAX)] {
                let got = map(&[(entry(ifd, [0; 3], count), 0)], all, 1, DimensionOrder::XYCZT);
                assert_eq!(got.len() as u32, 12u32.saturating_sub(ifd.unwrap()), "{count:?} from {ifd:?}");
            }
        }
        let past = map(&[(entry(Some(0), [0; 3], Some(1)), 0), (entry(None, all, None), 0)], all, 1, DimensionOrder::XYCZT);
        assert_eq!(past, [([0; 3], 0, 0)]);
    }

    #[test]
    fn what_no_page_holds_is_left_out_and_said() {
        let page = |page| PageAt { file: 0, page };
        let pages = BTreeMap::from([([0, 0, 1], page(3)), ([0, 0, 4], page(1)), ([2, 0, 1], page(2))]);
        let map = PlaneMap::compact(pages, [5, 1, 6], page(1));
        assert_eq!((map.sizes, &map.kept[2][..]), ([2, 1, 2], &[1u32, 4][..]));
        assert_eq!((map.page([0, 0, 1]), map.page([1, 0, 0]), map.page([1, 0, 1])), (Some(page(1)), Some(page(2)), None));
        assert_eq!(map.left_out().unwrap(), "2 of 5 timepoints, 2 of 6 channel planes");
        let whole = PlaneMap::compact(BTreeMap::from([([0; 3], page(0))]), [1; 3], page(0));
        assert_eq!(whole.left_out(), None);
    }

    #[test]
    fn a_sibling_is_looked_for_in_its_folder_alone() {
        let dir = std::env::temp_dir().join(format!("petunia-ome-sibling-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("set/more")).unwrap();
        for file in ["outside.tif", "set/a b.tif", "set/more/c.tif"] {
            std::fs::write(dir.join(file), b"x").unwrap();
        }
        let set = dir.join("set");
        let found = |name: &str| sibling(&set, name).map(|p| p.strip_prefix(&dir).unwrap().to_path_buf());
        assert_eq!(found("a b.tif").as_deref(), Some(Path::new("set/a b.tif")));
        assert_eq!(found("more/c.tif").as_deref(), Some(Path::new("set/more/c.tif")));
        for elsewhere in ["C:\\scans\\a b.tif", "/data/scans/a b.tif", "../set/a b.tif"] {
            assert_eq!(found(elsewhere).as_deref(), Some(Path::new("set/a b.tif")), "{elsewhere}");
        }
        for none in ["../outside.tif", "outside.tif", "more", "", ".", "..", "/"] {
            assert_eq!(found(none), None, "{none:?}");
        }
        assert_eq!(sibling(&set, dir.join("outside.tif").to_str().unwrap()), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
