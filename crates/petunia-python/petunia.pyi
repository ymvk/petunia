# Whole slide digital image readers, writers, and tools with petunia
#
# Copyright (C) 2026 ymvk
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
# Type stubs for the petunia histology image reader.

import os
from typing import Any, Iterator, Literal, Optional, Union

import numpy as np

__version__: str

# Every failure is a PetuniaError; the subclass names the Rust `Error` variant
# it came from, so callers branch on the type instead of the message text.
class PetuniaError(RuntimeError): ...
class IoError(PetuniaError): ...
class OutOfBoundsError(PetuniaError): ...
class InvalidFormatError(PetuniaError): ...
class UnsupportedFormatError(PetuniaError): ...
class MissingFieldError(PetuniaError): ...
class DecodeError(PetuniaError): ...
class ParseError(PetuniaError): ...
class AxisOutOfRangeError(PetuniaError): ...
class AxisUnreadableError(PetuniaError): ...
class InvalidOperationError(PetuniaError): ...

# Raised through `warnings` for what an open or a conversion did instead of
# failing, such as images a `.zarr` cannot hold. Notes that change nothing about
# the result are raised only when PETUNIA_VERBOSE is set.
class PetuniaWarning(UserWarning): ...

# One index of an axis, a slice of it with step 1, or None for the whole axis.
# The methods that take it say whether an int keeps its axis or drops it.
Index = Union[int, slice, None]
# A resampling filter, as a `Filter` or its lowercase name, such as "box".
FilterArg = Union["Filter", str]
# A (t, z) plane, as {"t": t, "z": z} or (t, z), or None for t = 0, z = 0.
PlaneArg = Union[dict, tuple, None]
# A tile's position and size, as (col, row, x, y, width, height).
Coords = tuple[int, int, int, int, int, int]

class Filter:
    """A resampling kernel."""
    Nearest: "Filter"
    Box: "Filter"
    Bilinear: "Filter"
    Bicubic: "Filter"
    Lanczos3: "Filter"

class Metadata:
    """A slide's metadata, read like a dict of strings with typed accessors."""
    def __getitem__(self, key: str) -> str: ...
    def __contains__(self, key: str) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def get(self, key: str, default: Optional[str] = None) -> Optional[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[str]: ...
    def items(self) -> list[tuple[str, str]]: ...
    def to_dict(self) -> dict[str, str]: ...
    @property
    def mpp_x(self) -> Optional[float]: ...
    @property
    def mpp_y(self) -> Optional[float]: ...
    @property
    def mpp_z(self) -> Optional[float]: ...
    @property
    def mpp(self) -> Optional[float]: ...
    @property
    def objective_power(self) -> Optional[float]: ...
    @property
    def vendor(self) -> Optional[str]: ...
    @property
    def source_vendor(self) -> Optional[str]: ...
    @property
    def comment(self) -> Optional[str]: ...
    def is_asserted(self, key: str) -> bool: ...
    def asserted_keys(self) -> list[str]: ...

class Resolution:
    """A physical target resolved to a pyramid level and a residual rescale."""
    @property
    def level(self) -> int: ...
    @property
    def level_dimensions(self) -> tuple[int, int]: ...
    @property
    def level_downsample(self) -> float: ...
    @property
    def dimensions(self) -> tuple[int, int]: ...
    @property
    def scale(self) -> tuple[float, float]: ...
    @property
    def downsample(self) -> tuple[float, float]: ...
    @property
    def mpp(self) -> Optional[tuple[float, float]]: ...
    @property
    def magnification(self) -> Optional[float]: ...
    @property
    def is_exact(self) -> bool: ...
    @property
    def is_upsample(self) -> bool: ...
    def to_base(self, x: float, y: float) -> tuple[float, float]: ...
    def from_base(self, x: float, y: float) -> tuple[float, float]: ...

class TileItem:
    """One decoded tile and its position."""
    col: int
    row: int
    x: int
    y: int
    width: int
    height: int
    slide_x: int
    slide_y: int
    @property
    def image(self) -> np.ndarray: ...
    @property
    def plane(self) -> dict: ...          # {'t': int, 'z': int}
    @property
    def c(self) -> tuple[int, int]: ...   # half-open channel range (c0, c1)
    def as_tuple(self) -> tuple[int, int, int, int, np.ndarray]: ...

class TileIterator:
    """A walk over a level's tiles, yielding one `TileItem` per step."""
    def __iter__(self) -> "TileIterator": ...
    def __next__(self) -> TileItem: ...
    def __length_hint__(self) -> int: ...
    @property
    def tile_grid(self) -> tuple[int, int]: ...
    @property
    def dimensions(self) -> tuple[int, int]: ...

class ParTileIterator:
    """A walk over a level's tiles that decodes on several threads."""
    def __iter__(self) -> "ParTileIterator": ...
    def __next__(self) -> TileItem: ...
    def batched(self, n: int) -> "BatchedParIterator": ...
    def to_numpy_stack(self) -> tuple[np.ndarray, list[Coords]]: ...

class BatchedParIterator:
    """Stacked batches of tiles decoded on several threads."""
    def __iter__(self) -> "BatchedParIterator": ...
    def __next__(self) -> tuple[np.ndarray, list[Coords]]: ...

class SrgbTransform:
    """A colour transform from a slide's device RGB to sRGB."""
    @staticmethod
    def from_icc(profile: bytes) -> Optional["SrgbTransform"]: ...
    def apply(self, array: np.ndarray) -> None: ...

class Level:
    """One pyramid level of an image, read like a numpy array."""
    @property
    def index(self) -> int: ...
    @property
    def dimensions(self) -> tuple[int, int]: ...
    @property
    def shape(self) -> Union[tuple[int, int], tuple[int, int, int]]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def dtype(self) -> np.dtype[Any]: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def tile_dimensions(self) -> tuple[int, int]: ...
    @property
    def tile_grid(self) -> tuple[int, int]: ...
    @property
    def tile_count(self) -> int: ...
    @property
    def downsample(self) -> float: ...
    @property
    def pixel_format(self) -> str: ...
    @property
    def sample_type(self) -> str: ...
    @property
    def n_channels(self) -> int: ...
    @property
    def channel_storage(self) -> str: ...   # "interleaved" | "planar"
    @property
    def photometric(self) -> str: ...       # "grayscale" | "rgb" | "rgba" | "multichannel"
    @property
    def axes(self) -> dict: ...
    def __getitem__(self, key: Any) -> np.ndarray: ...
    def read_plane(
        self,
        plane: PlaneArg,
        c: Index,
        y: Index,
        x: Index,
        *,
        threads: Optional[int] = None,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray: ...
    def read_cyx(
        self, c: Index, y: Index, x: Index, *, threads: Optional[int] = None, out: Optional[np.ndarray] = None
    ) -> np.ndarray: ...
    def read_rgb(
        self, y: Index, x: Index, *, threads: Optional[int] = None, out: Optional[np.ndarray] = None
    ) -> np.ndarray: ...
    def read(
        self,
        t: Index = None,
        c: Index = None,
        z: Index = None,
        y: Index = None,
        x: Index = None,
        *,
        threads: Optional[int] = None,
        out: Optional[np.ndarray] = None,
    ) -> np.ndarray: ...
    def read_reduced(self, shift: int) -> Optional[np.ndarray]: ...
    def prefetch(
        self, tiles: list[tuple[int, int]], *, plane: PlaneArg = None, c: Index = None
    ) -> None: ...
    def resize(self, size: tuple[int, int], filter: FilterArg) -> np.ndarray: ...
    def tiles(
        self,
        tile_size: tuple[int, int],
        *,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> TileIterator: ...
    def native_tiles(
        self,
        *,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> TileIterator: ...
    def tiles_scaled(
        self,
        tile_size: tuple[int, int],
        size: tuple[int, int],
        filter: FilterArg,
        *,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> TileIterator: ...
    def tiles_at(
        self,
        res: Resolution,
        tile_size: tuple[int, int],
        filter: FilterArg,
        *,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> TileIterator: ...
    def read_region_at(
        self,
        res: Resolution,
        filter: FilterArg,
        y: Index,
        x: Index,
        *,
        plane: PlaneArg = None,
        c: Index = None,
        threads: Optional[int] = None,
    ) -> np.ndarray: ...
    def par_tiles_scaled(
        self,
        tile_size: tuple[int, int],
        size: tuple[int, int],
        filter: FilterArg,
        *,
        threads: Optional[int] = None,
        queue: Optional[int] = None,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> ParTileIterator: ...
    def par_tiles(
        self,
        tile_size: tuple[int, int],
        *,
        threads: Optional[int] = None,
        queue: Optional[int] = None,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> ParTileIterator: ...
    def par_native_tiles(
        self,
        *,
        threads: Optional[int] = None,
        queue: Optional[int] = None,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> ParTileIterator: ...
    def par_tiles_at(
        self,
        res: Resolution,
        tile_size: tuple[int, int],
        filter: FilterArg,
        *,
        threads: Optional[int] = None,
        queue: Optional[int] = None,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> ParTileIterator: ...

class Scan:
    """An opened slide, and the image in it that reads address."""
    def __init__(self, path: Union[str, os.PathLike[str]], image: Optional[int] = None) -> None: ...
    @staticmethod
    def open_remote(
        url: str,
        image: Optional[int] = None,
        *,
        resilient: bool = True,
        anonymous: bool = False,
        s3_endpoint: Optional[str] = None,
        s3_region: Optional[str] = None,
        chunk_cache: Optional[int] = None,
    ) -> Scan: ...
    def release(self) -> None: ...
    def __enter__(self) -> "Scan": ...
    def __exit__(self, *exc: Any) -> bool: ...
    def with_tile_cache(self, budget_bytes: int) -> "Scan": ...
    @property
    def cache_stats(self) -> Optional[dict]: ...
    @property
    def notes(self) -> list[dict]: ...
    @property
    def image_count(self) -> int: ...
    @property
    def image_index(self) -> int: ...
    @property
    def level_count(self) -> int: ...
    def __len__(self) -> int: ...
    def level_dimensions(self, idx: int) -> tuple[int, int]: ...
    def level(self, idx: int) -> Level: ...
    def __getitem__(self, idx: int) -> Level: ...
    @property
    def images(self) -> list[dict]: ...
    @property
    def default_image(self) -> int: ...
    @property
    def axes(self) -> dict: ...
    @property
    def default_plane(self) -> dict: ...
    @property
    def metadata(self) -> Metadata: ...
    @property
    def channel_info(self) -> list[dict]: ...
    @property
    def associated_images(self) -> list[dict]: ...
    def icc_profile(self) -> Optional[bytes]: ...
    def srgb_transform(self) -> Optional[SrgbTransform]: ...
    def decode_associated(self, name: str) -> np.ndarray: ...
    def thumbnail(self, max_edge: int) -> np.ndarray: ...
    def best_level_for_downsample(self, target: float) -> Optional[int]: ...
    def resolve(
        self,
        mpp: Optional[float] = None,
        mpp_xy: Optional[tuple[float, float]] = None,
        magnification: Optional[float] = None,
        downsample: Optional[float] = None,
        allow_upsample: bool = False,
    ) -> Resolution: ...
    def with_image(self, index: int) -> "Scan": ...
    def tiles_at(
        self,
        res: Resolution,
        tile_size: tuple[int, int],
        filter: FilterArg,
        *,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> TileIterator: ...
    def par_tiles_at(
        self,
        res: Resolution,
        tile_size: tuple[int, int],
        filter: FilterArg,
        *,
        threads: Optional[int] = None,
        queue: Optional[int] = None,
        plane: PlaneArg = None,
        c: Index = None,
        layout: Optional[Literal["interleaved", "planar", "stored"]] = None,
    ) -> ParTileIterator: ...
    def read_region_at(
        self,
        res: Resolution,
        filter: FilterArg,
        y: Index,
        x: Index,
        *,
        plane: PlaneArg = None,
        c: Index = None,
        threads: Optional[int] = None,
    ) -> np.ndarray: ...
    def with_mpp(self, x: float, y: float) -> "Scan": ...
    def with_objective_power(self, power: float) -> "Scan": ...
    def with_property(self, key: str, value: str, asserted: bool = True) -> "Scan": ...

def detect_backend(path: Union[str, os.PathLike[str]]) -> str: ...
def resize(array: np.ndarray, size: tuple[int, int], filter: FilterArg) -> np.ndarray: ...
def apply_window(
    array: np.ndarray, window: Union[dict, tuple[float, float]], dtype: str = "uint8"
) -> np.ndarray: ...
def normalize(array: np.ndarray, dtype: str = "uint8") -> np.ndarray: ...
def convert_sample_type(array: np.ndarray, dtype: str) -> np.ndarray: ...
def to_u8(array: np.ndarray) -> np.ndarray: ...
def write(
    array: np.ndarray,
    path: Union[str, os.PathLike[str]],
    mpp: Union[float, tuple[float, float], None] = None,
    mpp_z: Optional[float] = None,
    channel_names: Optional[list[str]] = None,
    quality: int = 90,
) -> None: ...
def convert(
    slide: Scan,
    path: Union[str, os.PathLike[str]],
    format: Optional[str] = None,
    metadata: str = "standard",
    codec: str = "blosc",
    levels: Union[int, str, None] = None,
    images: str = "all",
    chunk: Union[tuple[int, int], str, None] = None,
    shard: Union[tuple[int, int], str, None] = None,
    checksum: bool = False,
    clevel: Optional[int] = None,
    blosc_compressor: str = "zstd",
    blosc_shuffle: str = "bit",
    labels: Optional[dict[str, Scan]] = None,
    ngff_version: str = "0.5",
) -> None: ...
