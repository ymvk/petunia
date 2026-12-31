// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! What a person or a program has drawn over a scan's images.
//!
//! [`Scan::annotations`](crate::Scan::annotations) reads them. Coordinates are
//! level 0 pixels of the image they are drawn over, x then y, with `(0, 0)`
//! the top left corner of the first pixel, so a shape's
//! [`bounds`](Annotation::bounds) make a [`Region`](crate::Region).
//!
//! An [`AnnotationGroup`] keeps the points of all its shapes in one column, so
//! one that outlines a million nuclei costs little more than their coordinates.
//! Writers do not carry annotations into their output.

use std::collections::BTreeMap;

use crate::Note;

/// What an annotation is, which says how its points are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Shape {
    /// One point.
    Point,
    /// An open line through its points.
    Polyline,
    /// The area inside its points. The last joins the first, which is not
    /// repeated.
    Polygon,
    /// The area inside four corners, which follow one another around it.
    Rectangle,
    /// The area inside an ellipse. Its four points are the ends of a diameter,
    /// then the ends of the conjugate one, and the two are the axes unless a
    /// transform has skewed it.
    Ellipse,
}

impl Shape {
    /// The shape's name in lower case, such as `polygon`.
    pub fn name(self) -> &'static str {
        match self {
            Shape::Point => "point",
            Shape::Polyline => "polyline",
            Shape::Polygon => "polygon",
            Shape::Rectangle => "rectangle",
            Shape::Ellipse => "ellipse",
        }
    }
}

/// Everything drawn over a scan, and what of it could not be read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Annotations {
    pub groups: Vec<AnnotationGroup>,
    /// What the reader left out or could not place.
    pub notes: Vec<Note>,
}

/// What an annotation says of itself beyond its shape. Each field is empty
/// where the file states nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Detail {
    /// The identifier the file gives it, which several shapes may share.
    pub id: Option<Box<str>>,
    pub label: Option<Box<str>>,
    /// Its own colour as RGBA, where it has one apart from its group's.
    pub color: Option<[u8; 4]>,
    /// The timepoint, focal plane and channel it is drawn on. One that is
    /// `None` stands for all of them.
    pub t: Option<u32>,
    pub z: Option<u32>,
    pub c: Option<u32>,
    /// Whether it is a hole, an area left out of the others of its group.
    pub excluded: bool,
}

/// A number measured of the annotations of a group, such as their area.
#[derive(Debug, Clone, PartialEq)]
pub struct Measurement {
    pub name: String,
    pub unit: Option<String>,
    /// One for each annotation, `NaN` where the file has none for it.
    pub values: Vec<f32>,
}

/// The points of a group, of the type its file stores them as.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Coordinates<'a> {
    F32(&'a [[f32; 2]]),
    F64(&'a [[f64; 2]]),
}

#[derive(Debug, Clone, PartialEq)]
enum Points {
    F32(Vec<[f32; 2]>),
    F64(Vec<[f64; 2]>),
}

/// Annotations drawn together, such as a layer of a drawing program or the
/// output of one model.
#[derive(Debug, Clone, PartialEq)]
pub struct AnnotationGroup {
    pub name: Option<String>,
    /// The index in [`Scan::images`](crate::Scan::images) of the image they are
    /// drawn over, or `None` where the file does not say which that is. The
    /// coordinates are then as stored.
    pub image: Option<usize>,
    /// The colour they are drawn in, as RGBA.
    pub color: Option<[u8; 4]>,
    /// What else the file states of the group.
    pub properties: BTreeMap<String, String>,
    pub measurements: Vec<Measurement>,
    shapes: Vec<Shape>,
    /// Where the points of each shape start, and where those of the last end.
    offsets: Vec<u64>,
    points: Points,
    /// Empty where no annotation has any, and otherwise one for each.
    details: Vec<Detail>,
}

impl Default for AnnotationGroup {
    fn default() -> Self {
        AnnotationGroup {
            name: None,
            image: None,
            color: None,
            properties: BTreeMap::new(),
            measurements: Vec::new(),
            shapes: Vec::new(),
            offsets: vec![0],
            points: Points::F64(Vec::new()),
            details: Vec::new(),
        }
    }
}

impl AnnotationGroup {
    /// A group of one kind of shape whose points are already in a column.
    ///
    /// The points of shape `i` are `points[offsets[i]..offsets[i + 1]]`. `None`
    /// when `offsets` does not start at 0, end at the number of points and
    /// never step back, when a shape has no points or not the number `shape`
    /// takes, or when a coordinate is not finite. These are the shapes
    /// [`AnnotationGroup::push`] takes one at a time.
    pub fn from_f32(shape: Shape, points: Vec<[f32; 2]>, offsets: Vec<u64>) -> Option<Self> {
        let finite = points.iter().all(|p| p[0].is_finite() && p[1].is_finite());
        (finite && are_offsets(shape, &offsets, points.len()))
            .then(|| AnnotationGroup { shapes: vec![shape; offsets.len() - 1], offsets, points: Points::F32(points), ..Self::default() })
    }

    /// [`AnnotationGroup::from_f32`] for coordinates of eight bytes.
    pub fn from_f64(shape: Shape, points: Vec<[f64; 2]>, offsets: Vec<u64>) -> Option<Self> {
        let finite = points.iter().all(|p| p[0].is_finite() && p[1].is_finite());
        (finite && are_offsets(shape, &offsets, points.len()))
            .then(|| AnnotationGroup { shapes: vec![shape; offsets.len() - 1], offsets, points: Points::F64(points), ..Self::default() })
    }

    /// Add an annotation, or return `false` and add nothing when it has no
    /// points, or not the number `shape` takes, or a coordinate is not finite.
    pub fn push(&mut self, shape: Shape, points: &[[f64; 2]], detail: Detail) -> bool {
        if !shape.takes(points.len() as u64) || points.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
            return false;
        }
        if let Points::F32(held) = &self.points {
            self.points = Points::F64(held.iter().map(|p| p.map(f64::from)).collect());
        }
        let Points::F64(held) = &mut self.points else { return false };
        held.extend_from_slice(points);
        self.offsets.push(held.len() as u64);
        if !self.details.is_empty() || detail != Detail::default() {
            self.details.resize(self.shapes.len(), Detail::default());
            self.details.push(detail);
        }
        self.shapes.push(shape);
        true
    }

    /// Give back the memory set aside for annotations that did not come.
    pub fn shrink_to_fit(&mut self) {
        self.shapes.shrink_to_fit();
        self.offsets.shrink_to_fit();
        self.details.shrink_to_fit();
        match &mut self.points {
            Points::F32(p) => p.shrink_to_fit(),
            Points::F64(p) => p.shrink_to_fit(),
        }
    }

    /// The number of annotations.
    pub fn len(&self) -> usize {
        self.shapes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }

    pub fn get(&self, index: usize) -> Option<Annotation<'_>> {
        (index < self.len()).then_some(Annotation { group: self, index })
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = Annotation<'_>> {
        (0..self.len()).map(|index| Annotation { group: self, index })
    }

    /// The shape of each annotation.
    pub fn shapes(&self) -> &[Shape] {
        &self.shapes
    }

    /// The points of every annotation, one after another.
    pub fn coordinates(&self) -> Coordinates<'_> {
        match &self.points {
            Points::F32(p) => Coordinates::F32(p),
            Points::F64(p) => Coordinates::F64(p),
        }
    }

    /// Where each annotation's points start in
    /// [`coordinates`](Self::coordinates), and then where the last one's end.
    pub fn offsets(&self) -> &[u64] {
        &self.offsets
    }

    /// Move every point to where `place` puts it.
    ///
    /// For a reader whose file counts from another origin or in another unit.
    /// When any point would come out as not finite, in the type the group
    /// keeps its points in, none is moved. A shape with only some of its
    /// points moved would be neither the one read nor the one meant. `place`
    /// is called twice for each point, so it must give the same answer both
    /// times.
    ///
    /// Returns whether the points were moved. A group that was not is still
    /// where its file counts from, which is not where a caller that placed it
    /// would look for it.
    #[must_use = "a group whose points were not moved is still where its file counts from"]
    pub fn place(&mut self, place: impl Fn([f64; 2]) -> [f64; 2]) -> bool {
        let single = |p: &[f32; 2]| place(p.map(f64::from)).map(|v| v as f32);
        match &mut self.points {
            Points::F32(points) => {
                let moves = points.iter().all(|p| single(p).iter().all(|v| v.is_finite()));
                if moves {
                    points.iter_mut().for_each(|p| *p = single(p));
                }
                moves
            }
            Points::F64(points) => {
                let moves = points.iter().all(|p| place(*p).iter().all(|v| v.is_finite()));
                if moves {
                    points.iter_mut().for_each(|p| *p = place(*p));
                }
                moves
            }
        }
    }
}

impl Shape {
    /// Whether one such shape is made of `points` points.
    fn takes(self, points: u64) -> bool {
        match self {
            Shape::Point => points == 1,
            Shape::Polyline | Shape::Polygon => points > 0,
            Shape::Rectangle | Shape::Ellipse => points == 4,
        }
    }
}

/// Whether `offsets` cut `points` points into runs that are each a `shape`.
fn are_offsets(shape: Shape, offsets: &[u64], points: usize) -> bool {
    offsets.first() == Some(&0)
        && offsets.last() == Some(&(points as u64))
        && offsets.windows(2).all(|run| run[1] >= run[0] && shape.takes(run[1] - run[0]))
}

/// One annotation of an [`AnnotationGroup`].
#[derive(Debug, Clone, Copy)]
pub struct Annotation<'a> {
    group: &'a AnnotationGroup,
    index: usize,
}

impl<'a> Annotation<'a> {
    pub fn shape(&self) -> Shape {
        self.group.shapes[self.index]
    }

    /// Its points, which [`Shape`] says how to read.
    pub fn points(&self) -> impl ExactSizeIterator<Item = [f64; 2]> + use<'a> {
        let group = self.group;
        let (from, to) = (group.offsets[self.index] as usize, group.offsets[self.index + 1] as usize);
        (from..to).map(move |i| match &group.points {
            Points::F32(p) => p[i].map(f64::from),
            Points::F64(p) => p[i],
        })
    }

    /// What the file states of it, or `None` when that is nothing.
    pub fn detail(&self) -> Option<&'a Detail> {
        self.group.details.get(self.index)
    }

    pub fn label(&self) -> Option<&'a str> {
        self.detail()?.label.as_deref()
    }

    /// Its colour as RGBA, its own or its group's.
    pub fn color(&self) -> Option<[u8; 4]> {
        self.detail().and_then(|d| d.color).or(self.group.color)
    }

    /// Whether it is a hole, an area left out of the others of its group.
    pub fn is_excluded(&self) -> bool {
        self.detail().is_some_and(|d| d.excluded)
    }

    /// The least box around it, as `[x0, y0, x1, y1]`, or `None` when it has no
    /// points.
    pub fn bounds(&self) -> Option<[f64; 4]> {
        let mut points = self.points();
        if self.shape() == Shape::Ellipse && points.len() == 4 {
            // An ellipse reaches past the ends of diameters that are not level
            // and upright: half its width is the root of the sum of the
            // squares of theirs.
            let p: Vec<[f64; 2]> = points.collect();
            let mid = |k: usize| (p[0][k] + p[1][k] + p[2][k] + p[3][k]) / 4.0;
            let half = |k: usize| ((p[1][k] - p[0][k]) / 2.0).hypot((p[3][k] - p[2][k]) / 2.0);
            return Some([mid(0) - half(0), mid(1) - half(1), mid(0) + half(0), mid(1) + half(1)]);
        }
        let [x, y] = points.next()?;
        Some(points.fold([x, y, x, y], |b, [x, y]| [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annotations_read_back_as_they_were_pushed() {
        let mut group = AnnotationGroup { color: Some([1, 2, 3, 255]), ..Default::default() };
        assert!(group.push(Shape::Point, &[[1.5, 2.5]], Detail::default()));
        let named = Detail { label: Some("tumour".into()), color: Some([9, 8, 7, 6]), ..Default::default() };
        assert!(group.push(Shape::Polygon, &[[0.0, 0.0], [4.0, 0.0], [4.0, 3.0]], named.clone()));
        assert!(group.push(Shape::Polyline, &[[5.0, 5.0], [6.0, 9.0]], Detail { excluded: true, ..Default::default() }));
        assert_eq!(group.len(), 3);
        assert_eq!(group.offsets(), [0, 1, 4, 6]);
        let all: Vec<_> = group.iter().collect();
        assert_eq!(all.iter().map(|a| a.shape()).collect::<Vec<_>>(), [Shape::Point, Shape::Polygon, Shape::Polyline]);
        assert_eq!(all[1].points().collect::<Vec<_>>(), [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0]]);
        assert_eq!((all[0].label(), all[1].label()), (None, Some("tumour")));
        assert_eq!((all[0].color(), all[1].color()), (Some([1, 2, 3, 255]), Some([9, 8, 7, 6])));
        assert_eq!(all.iter().map(|a| a.is_excluded()).collect::<Vec<_>>(), [false, false, true]);
        assert_eq!(all[1].bounds(), Some([0.0, 0.0, 4.0, 3.0]));
        assert_eq!(all[1].detail(), Some(&named));
        assert!(group.get(3).is_none());
    }

    #[test]
    fn what_is_no_shape_is_not_added() {
        let mut group = AnnotationGroup::default();
        for (shape, points) in [
            (Shape::Polygon, vec![]),
            (Shape::Point, vec![[0.0, 0.0]; 2]),
            (Shape::Ellipse, vec![[0.0, 0.0]; 2]),
            (Shape::Rectangle, vec![[0.0, 0.0]; 5]),
            (Shape::Polyline, vec![[0.0, f64::NAN]]),
            (Shape::Polyline, vec![[f64::INFINITY, 0.0]]),
        ] {
            assert!(!group.push(shape, &points, Detail::default()), "{shape:?} {points:?}");
        }
        assert!(group.is_empty());
        assert_eq!(group.offsets(), [0]);
    }

    #[test]
    fn a_column_is_taken_only_with_offsets_that_cut_it() {
        let points = vec![[0.0f32, 1.0], [2.0, 3.0], [4.0, 5.0]];
        let group = AnnotationGroup::from_f32(Shape::Polyline, points.clone(), vec![0, 2, 3]).unwrap();
        assert_eq!(group.get(1).unwrap().points().collect::<Vec<_>>(), [[4.0, 5.0]]);
        assert_eq!(group.coordinates(), Coordinates::F32(&points));
        for bad in [vec![], vec![0], vec![0, 2], vec![1, 3], vec![0, 3, 2, 3], vec![0, 4]] {
            assert!(AnnotationGroup::from_f32(Shape::Polyline, points.clone(), bad.clone()).is_none(), "{bad:?}");
        }
        assert!(AnnotationGroup::from_f64(Shape::Point, vec![[f64::NAN, 0.0]], vec![0, 1]).is_none());
        assert_eq!(AnnotationGroup::from_f64(Shape::Point, vec![], vec![0]).unwrap().len(), 0);
    }

    /// A column holds what [`AnnotationGroup::push`] would take one by one.
    #[test]
    fn a_column_is_taken_only_with_the_points_its_shape_takes() {
        let column = |shape, points: usize, offsets: &[u64]| {
            let single = AnnotationGroup::from_f32(shape, vec![[1.0, 2.0]; points], offsets.to_vec());
            let double = AnnotationGroup::from_f64(shape, vec![[1.0, 2.0]; points], offsets.to_vec());
            assert_eq!(single.is_some(), double.is_some(), "{shape:?} {offsets:?}");
            single.map(|group| group.len())
        };
        for (shape, points, offsets, shapes) in [
            (Shape::Point, 3, &[0, 1, 2, 3][..], Some(3)),
            (Shape::Point, 3, &[0, 2, 3], None),
            (Shape::Point, 1, &[0, 0, 1], None),
            (Shape::Rectangle, 8, &[0, 4, 8], Some(2)),
            (Shape::Rectangle, 8, &[0, 3, 8], None),
            (Shape::Rectangle, 3, &[0, 3], None),
            (Shape::Ellipse, 4, &[0, 4], Some(1)),
            (Shape::Ellipse, 5, &[0, 5], None),
            (Shape::Polygon, 5, &[0, 1, 5], Some(2)),
            (Shape::Polygon, 5, &[0, 0, 5], None),
            (Shape::Polyline, 2, &[0, 2, 2], None),
            (Shape::Polyline, 0, &[0, 0], None),
            (Shape::Polyline, 0, &[0], Some(0)),
        ] {
            assert_eq!(column(shape, points, offsets), shapes, "{shape:?} with {points} points cut at {offsets:?}");
        }
    }

    /// The box of a skewed ellipse is the one around the points it passes.
    #[test]
    fn an_ellipse_is_bounded_by_its_outline() {
        let (centre, u, v) = ([100.0, 50.0], [30.0, 10.0], [-5.0, 20.0]);
        let ends = [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]].map(|[a, b]: [f64; 2]| [0, 1].map(|k| centre[k] + a * u[k] + b * v[k]));
        let mut group = AnnotationGroup::default();
        assert!(group.push(Shape::Ellipse, &ends, Detail::default()));
        let mut around = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for step in 0..3600 {
            let (sin, cos) = (f64::from(step) / 3600.0 * std::f64::consts::TAU).sin_cos();
            for k in 0..2 {
                let at = centre[k] + cos * u[k] + sin * v[k];
                around[k] = around[k].min(at);
                around[k + 2] = around[k + 2].max(at);
            }
        }
        let bounds = group.get(0).unwrap().bounds().unwrap();
        for k in 0..4 {
            assert!((bounds[k] - around[k]).abs() < 1e-3, "{bounds:?} {around:?}");
        }
    }

    #[test]
    fn placing_moves_every_point() {
        let mut group = AnnotationGroup::from_f32(Shape::Point, vec![[1.0, 2.0], [3.0, 4.0]], vec![0, 1, 2]).unwrap();
        assert!(group.place(|[x, y]| [x * 2.0 + 1.0, y - 1.0]));
        assert_eq!(group.coordinates(), Coordinates::F32(&[[3.0, 1.0], [7.0, 3.0]]));
        assert!(!group.place(|_| [f64::NAN, 0.0]));
        assert_eq!(group.coordinates(), Coordinates::F32(&[[3.0, 1.0], [7.0, 3.0]]));
    }

    /// A shape with some of its points moved and the rest left is neither
    /// the shape that was read nor the one that was meant.
    #[test]
    fn placing_moves_every_point_or_none() {
        let corners = [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]];
        let far = |[x, y]: [f64; 2]| if x > 0.0 { [f64::INFINITY, y] } else { [x + 10.0, y + 10.0] };
        let mut double = AnnotationGroup::default();
        assert!(double.push(Shape::Rectangle, &corners, Detail::default()));
        assert!(!double.place(far));
        assert_eq!(double.coordinates(), Coordinates::F64(&corners));
        // A number too large for the type the group keeps is not finite in it.
        let mut single = AnnotationGroup::from_f32(Shape::Polyline, vec![[1.0, 1.0], [2.0, 2.0]], vec![0, 2]).unwrap();
        assert!(!single.place(|[x, y]| [x * 2.0, if y > 1.0 { 1e300 } else { y }]));
        assert_eq!(single.coordinates(), Coordinates::F32(&[[1.0, 1.0], [2.0, 2.0]]));
        assert!(single.place(|[x, y]| [x * 2.0, y + 1.0]));
        assert_eq!(single.coordinates(), Coordinates::F32(&[[2.0, 2.0], [4.0, 3.0]]));
    }
}
