// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Converters between `petunia_core::Array` and numpy arrays.
//!
//! The `Vec<u8>` backing an image is handed straight to numpy without copying,
//! since `PyArray::from_owned_array` moves the buffer into a numpy-owned heap
//! allocation tracked by numpy's GC. A wider sample type is a view of those
//! bytes in its dtype, since the samples are already native-endian.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyArrayDescr, PyArrayDescrMethods, PyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use petunia_core::{Array, ChannelStorage, SampleType};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

/// Materialise an interleaved 2-D [`Array`] as a Python numpy array.
///
/// The shape is `(H, W)` for single-channel and `(H, W, C)` for multi-channel,
/// which is the HWC view Python callers expect from an ordinary region read.
///
/// The 8-bit path hands numpy the `Vec<u8>` that came out of the decoder
/// without copying it, because [`Array::into_vec`] moves. This is the hottest
/// read path in the library, so anything added between the read and here that
/// copies the buffer is a regression rather than a detail.
pub fn array_to_numpy<'py>(py: Python<'py>, arr: Array) -> PyResult<Bound<'py, PyAny>> {
    let [t, z, h, w, c] = arr.shape();
    if arr.layout() != ChannelStorage::Interleaved || t != 1 || z != 1 {
        return Err(crate::PetuniaError::new_err(format!(
            "expected an interleaved 2-D array, got {:?} [T={t}, Z={z}]",
            arr.layout()
        )));
    }
    let shape: Vec<usize> =
        if c == 1 { vec![h as usize, w as usize] } else { vec![h as usize, w as usize, c as usize] };
    let st = arr.sample_type();
    bytes_to_pyarray_dyn(py, arr.into_vec(), st, shape)
}

/// Materialise a 2-D [`Array`] in the layout it holds, which is `(H, W, C)`
/// interleaved and `(C, H, W)` planar, or `(H, W)` for one channel either way.
pub fn array_to_numpy_as_held<'py>(py: Python<'py>, arr: Array) -> PyResult<Bound<'py, PyAny>> {
    if arr.layout() == ChannelStorage::Interleaved {
        return array_to_numpy(py, arr);
    }
    let [t, z, h, w, c] = arr.shape();
    if t != 1 || z != 1 {
        return Err(crate::PetuniaError::new_err(format!("expected a 2-D array, got [T={t}, Z={z}]")));
    }
    let shape: Vec<usize> =
        if c == 1 { vec![h as usize, w as usize] } else { vec![c as usize, h as usize, w as usize] };
    let st = arr.sample_type();
    bytes_to_pyarray_dyn(py, arr.into_vec(), st, shape)
}

/// Native-endian sample bytes as a typed N-D numpy array of `shape`.
///
/// `shape`'s product must equal the sample count in `data`. numpy adopts the
/// bytes and views them in the sample type, which copies nothing. Only a
/// buffer that does not start on the sample type's alignment, which the
/// allocator never hands out, is converted instead.
pub(crate) fn bytes_to_pyarray_dyn<'py>(
    py: Python<'py>,
    data: Vec<u8>,
    sample_type: SampleType,
    shape: Vec<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    if sample_type == SampleType::U8 {
        return into_pyarray_dyn::<u8>(py, data, shape);
    }
    let aligned = (data.as_ptr() as usize).is_multiple_of(sample_type.bytes());
    if aligned {
        let n = data.len();
        let typed = into_pyarray_dyn::<u8>(py, data, vec![n])?.call_method1("view", (dtype_of(py, sample_type),))?;
        return typed.call_method1("reshape", (PyTuple::new(py, shape)?,));
    }
    match sample_type {
        SampleType::U8 => into_pyarray_dyn::<u8>(py, data, shape),
        SampleType::I8 => {
            into_pyarray_dyn::<i8>(py, data.into_iter().map(|b| b as i8).collect(), shape)
        }
        SampleType::U16 => into_pyarray_dyn::<u16>(
            py,
            data.as_chunks::<2>().0.iter().map(|c| u16::from_ne_bytes(*c)).collect(),
            shape,
        ),
        SampleType::I16 => into_pyarray_dyn::<i16>(
            py,
            data.as_chunks::<2>().0.iter().map(|c| i16::from_ne_bytes(*c)).collect(),
            shape,
        ),
        SampleType::U32 => into_pyarray_dyn::<u32>(
            py,
            data.as_chunks::<4>().0.iter().map(|c| u32::from_ne_bytes(*c)).collect(),
            shape,
        ),
        SampleType::I32 => into_pyarray_dyn::<i32>(
            py,
            data.as_chunks::<4>().0.iter().map(|c| i32::from_ne_bytes(*c)).collect(),
            shape,
        ),
        SampleType::F32 => into_pyarray_dyn::<f32>(
            py,
            data.as_chunks::<4>().0.iter().map(|c| f32::from_ne_bytes(*c)).collect(),
            shape,
        ),
        SampleType::F64 => into_pyarray_dyn::<f64>(
            py,
            data.as_chunks::<8>().0.iter().map(|c| f64::from_ne_bytes(*c)).collect(),
            shape,
        ),
    }
}

/// Materialise an HWC `Array` for numpy basic indexing (`level[...]`).
///
/// The level is viewed as an `[H, W]` (single-channel) or `[H, W, C]`
/// (multi-channel) array. Each axis whose index was a plain int is dropped
/// (numpy convention); because int-indexed axes are read as a size-1 range,
/// dropping them only removes a `1` from the shape and leaves the contiguous
/// HWC buffer untouched.
pub fn array_to_numpy_indexed<'py>(
    py: Python<'py>,
    arr: Array,
    has_channel_axis: bool,
    drop_y: bool,
    drop_x: bool,
    drop_c: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let [_, _, h, w, c] = arr.shape();
    let dims = [h as usize, w as usize, c as usize];
    let drop = [drop_y, drop_x, drop_c];
    let n_axes = if has_channel_axis { 3 } else { 2 };
    let shape: Vec<usize> = (0..n_axes).filter(|&i| !drop[i]).map(|i| dims[i]).collect();
    let st = arr.sample_type();
    bytes_to_pyarray_dyn(py, arr.into_vec(), st, shape)
}


// Nothing uses these 8-bit aliases. They are kept because they document the
// 2-D and 3-D shapes the Python side can rely on.
#[allow(dead_code)]
pub type NpU8Rgb<'py> = Bound<'py, PyArray3<u8>>;
#[allow(dead_code)]
pub type NpU8Gray<'py> = Bound<'py, PyArray2<u8>>;

/// Materialise an [`Array`] as a 5-D numpy array in `(T, C, Z, Y, X)` order.
///
/// One sample per cell with channels on the `C` axis, which matches NGFF
/// storage order and what NGFF writers produce by default.
/// Brightfield RGB therefore comes back with `C == 3`; use `read_rgb` /
/// `read_cyx` for an HWC channels-interleaved 2-D image instead.
///
/// The array is transposed to planar first when it is not already, because the
/// axis order this returns *is* planar memory order. `to_layout` short-circuits
/// when `C == 1`, so the common fluorescence case does not copy.
pub fn array_to_numpy_nd<'py>(py: Python<'py>, arr: Array) -> PyResult<Bound<'py, PyAny>> {
    let arr = arr.to_layout(ChannelStorage::Planar);
    let [t, z, y, x, c] = arr.shape();
    let shape: Vec<usize> =
        vec![t as usize, c as usize, z as usize, y as usize, x as usize];
    let st = arr.sample_type();
    bytes_to_pyarray_dyn(py, arr.into_vec(), st, shape)
}


/// The numpy dtype of `st`.
pub(crate) fn dtype_of(py: Python<'_>, st: SampleType) -> Bound<'_, PyArrayDescr> {
    match st {
        SampleType::U8 => numpy::dtype::<u8>(py),
        SampleType::I8 => numpy::dtype::<i8>(py),
        SampleType::U16 => numpy::dtype::<u16>(py),
        SampleType::I16 => numpy::dtype::<i16>(py),
        SampleType::U32 => numpy::dtype::<u32>(py),
        SampleType::I32 => numpy::dtype::<i32>(py),
        SampleType::F32 => numpy::dtype::<f32>(py),
        SampleType::F64 => numpy::dtype::<f64>(py),
    }
}

/// `out` as a `uint8` array over the same memory, once it is a C-contiguous
/// array of `shape` in `st`'s native dtype.
///
/// # Errors
///
/// `TypeError` when `out` is not a numpy array, and `ValueError` when its
/// dtype, shape or memory order differs.
pub(crate) fn out_bytes<'py>(
    py: Python<'py>,
    out: &Bound<'py, PyAny>,
    st: SampleType,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    let arr = out.cast::<PyUntypedArray>().map_err(|_| PyTypeError::new_err("out: expected a numpy.ndarray"))?;
    let want = dtype_of(py, st);
    if !arr.dtype().is_equiv_to(&want) {
        return Err(PyValueError::new_err(format!("out: dtype {} is not the read's {want}", arr.dtype())));
    }
    if arr.shape() != shape {
        return Err(PyValueError::new_err(format!("out: shape {:?} is not the read's {shape:?}", arr.shape())));
    }
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err("out: the array is not C-contiguous"));
    }
    Ok(out.call_method1("view", (numpy::dtype::<u8>(py),))?.cast_into::<PyArrayDyn<u8>>()?)
}

fn into_pyarray_dyn<'py, T>(
    py: Python<'py>,
    data: Vec<T>,
    shape: Vec<usize>,
) -> PyResult<Bound<'py, PyAny>>
where
    T: numpy::Element + Copy,
{
    let arr = ArrayD::<T>::from_shape_vec(IxDyn(&shape), data)
        .map_err(|e| crate::PetuniaError::new_err(format!("shape error: {e}")))?;
    Ok(arr.into_pyarray(py).into_any())
}

/// A numpy dtype petunia can round-trip, naming which [`SampleType`] it is and
/// how samples serialise to the native-endian bytes an [`Array`] stores.
trait NativeSample: numpy::Element + Copy {
    const SAMPLE_TYPE: SampleType;
    fn to_bytes(samples: &[Self]) -> Vec<u8>;
}

macro_rules! native_sample {
    ($t:ty, $st:expr) => {
        impl NativeSample for $t {
            const SAMPLE_TYPE: SampleType = $st;
            fn to_bytes(samples: &[Self]) -> Vec<u8> {
                // Into chunks of a known size this is one copy of memory.
                // Pushed onto a vector it took thirty times as long.
                let mut out = vec![0u8; size_of_val(samples)];
                for (to, s) in out.as_chunks_mut().0.iter_mut().zip(samples) {
                    *to = s.to_ne_bytes();
                }
                out
            }
        }
    };
}

native_sample!(u8, SampleType::U8);
native_sample!(i8, SampleType::I8);
native_sample!(u16, SampleType::U16);
native_sample!(i16, SampleType::I16);
native_sample!(u32, SampleType::U32);
native_sample!(i32, SampleType::I32);
native_sample!(f32, SampleType::F32);
native_sample!(f64, SampleType::F64);

/// Try to reinterpret `array` as an interleaved 2-D [`Array`] of samples `T`.
///
/// Returns `Ok(None)` when the array's dtype is some other `T` (so the caller
/// can try the next one) and an error when the dtype matched but the shape or
/// layout did not.
fn try_image_as<T: NativeSample>(array: &Bound<'_, PyAny>, stack: bool) -> PyResult<Option<Array>> {
    let Ok(view) = array.extract::<numpy::PyReadonlyArrayDyn<'_, T>>() else {
        return Ok(None);
    };
    let shape = view.shape().to_vec();
    // `(T, C, Z, Y, X)` is the planar layout of an `[T, Z, Y, X, C]` array,
    // so its bytes need no reordering.
    let (dims, layout) = match shape.len() {
        2 => ([1, 1, shape[0], shape[1], 1usize], ChannelStorage::Interleaved),
        3 => ([1, 1, shape[0], shape[1], shape[2]], ChannelStorage::Interleaved),
        5 if stack => ([shape[0], shape[2], shape[3], shape[4], shape[1]], ChannelStorage::Planar),
        n => {
            return Err(crate::PetuniaError::new_err(if stack {
                format!("expected an (H, W), (H, W, C) or (T, C, Z, Y, X) array, got {n} dimensions")
            } else {
                format!("expected an (H, W) or (H, W, C) array, got {n} dimensions")
            }));
        }
    };
    // An axis is a 32-bit number. A longer one is refused here, before its
    // samples are copied: cut down to 32 bits it would name another shape.
    let mut sides = [0u32; 5];
    for (side, &n) in sides.iter_mut().zip(&dims) {
        *side = u32::try_from(n).map_err(|_| {
            crate::PetuniaError::new_err(format!("an axis of {n} is longer than petunia reads, in an array shaped {shape:?}"))
        })?;
    }
    // `as_slice` also takes an array in Fortran order, such as a transposed
    // one, and gives its samples column by column.
    let samples = view.as_slice().ok().filter(|_| view.is_c_contiguous()).ok_or_else(|| {
        crate::PetuniaError::new_err("expected a C-contiguous array (use numpy.ascontiguousarray)")
    })?;
    Array::from_raw(T::to_bytes(samples), sides, layout, T::SAMPLE_TYPE)
    .map(Some)
    .map_err(|e| crate::PetuniaError::new_err(e.to_string()))
}

/// Reinterpret a C-contiguous `(H, W)` / `(H, W, C)` numpy array as an
/// [`Array`], preserving dtype.
///
/// The inverse of [`array_to_numpy`], and what lets the free
/// `petunia.resize(...)` take an array a caller already holds.
pub(crate) fn numpy_to_image(array: &Bound<'_, PyAny>) -> PyResult<Array> {
    numpy_to_array(array, false)
}

/// [`numpy_to_image`], also taking a `(T, C, Z, Y, X)` stack.
pub(crate) fn numpy_to_stack(array: &Bound<'_, PyAny>) -> PyResult<Array> {
    numpy_to_array(array, true)
}

fn numpy_to_array(array: &Bound<'_, PyAny>, stack: bool) -> PyResult<Array> {
    // Ordered widest-first is unnecessary - numpy's dtype match is exact, so at
    // most one arm returns `Some`.
    for probe in [
        try_image_as::<u8>,
        try_image_as::<i8>,
        try_image_as::<u16>,
        try_image_as::<i16>,
        try_image_as::<u32>,
        try_image_as::<i32>,
        try_image_as::<f32>,
        try_image_as::<f64>,
    ] {
        if let Some(img) = probe(array, stack)? {
            return Ok(img);
        }
    }
    Err(crate::PetuniaError::new_err(
        "expected a numpy array of dtype uint8 / int8 / uint16 / int16 / \
         uint32 / int32 / float32 / float64",
    ))
}
