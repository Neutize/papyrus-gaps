"""Local XYZ annotations and ZYX intensity arrays. Never read the rasterized labels."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tifffile

from .nml import MAX_BYTES, Scene, read_nml

DATA_SHA256 = "28aaad88aa31c37c9bf5412cd9c451db6035af34103ca7435fb7662bb9cf1fd1"
WIDTHS = (24, 48, 80)


@dataclass(frozen=True)
class Cube:
    name: str
    scene: Scene
    image: np.ndarray


def validate_archive(path: Path) -> None:
    """Pin both scrolls, all training images and annotations before evaluation."""
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(
            f"Wrong fiber-skeletons archive. Expected {DATA_SHA256}, got {digest}"
        )


def check_shape(shape, scene: Scene):
    if tuple(shape) != tuple(scene.size[::-1]):
        raise ValueError(
            f"Expected a cropped ZYX intensity TIFF or array with shape {tuple(map(int, scene.size[::-1]))}, got {shape}"
        )


def tiff(source, scene: Scene):
    with tifffile.TiffFile(source) as f:
        layer = f.series[0]
        check_shape(layer.shape, scene)
        if layer.dtype.kind not in "uif" or layer.dtype.itemsize > 4:
            raise ValueError("Use a single numeric channel up to 32 bits")
        return layer.asarray(maxworkers=1)


def load_image(path: Path, scene: Scene, *, global_zarr=False) -> np.ndarray:
    """Accept a cropped TIFF, local Zarr array crop or full-resolution global Zarr array."""
    if path.is_dir():
        import zarr

        arr = zarr.open_array(str(path), mode="r")
        if (
            arr.ndim != 3
            or np.dtype(arr.dtype).kind not in "uif"
            or np.dtype(arr.dtype).itemsize > 4
        ):
            raise ValueError(
                "Point at a single 3D numeric Zarr array, at most 32 bits, in ZYX order"
            )
        if global_zarr:
            start = scene.origin[::-1]
            end = start + scene.size[::-1]
            if (start < 0).any() or (end > arr.shape).any():
                raise ValueError("Selected box extends beyond the volume")
            return np.asarray(
                arr[
                    tuple(
                        slice(int(i), int(j)) for i, j in zip(start, end, strict=True)
                    )
                ]
            )
        check_shape(arr.shape, scene)
        return np.asarray(arr[:])
    if global_zarr:
        raise ValueError("Use --global-zarr only with a local Zarr array")
    return tiff(path, scene)


def _one(zf, ending, limit):
    hits = [x for x in zf.infolist() if x.filename.endswith(ending)]
    if len(hits) != 1 or hits[0].file_size > limit:
        raise ValueError(f"Expected one bounded member ending in {ending}")
    return zf.read(hits[0])


def cubes(path: Path, scroll: str, *, only: str | None = None):
    """Load one image per cube. The tag stores XYZ offsets in Z,Y,X order."""
    if scroll not in ("s1a", "s5"):
        raise ValueError("Expected s1a or s5")
    validate_archive(path)
    with ZipFile(path) as f:
        names = sorted(
            n
            for n in f.namelist()
            if "/nml/fibers_" + scroll + "_" in n and n.endswith(".nml")
        )
        if len(names) != {"s1a": 5, "s5": 6}[scroll]:
            raise ValueError("Unexpected number of annotation files")
        for name in names:
            tag = Path(name).stem.removeprefix("fibers_")
            if only is not None and tag != only:
                continue
            match = re.fullmatch(r"(s1a|s5)_(\d+)z_(\d+)y_(\d+)x_(\d+)_v\d+", tag)
            if match is None:
                raise ValueError("Unexpected NML name")
            prefix, z, y, x, length = match.groups()
            scene = read_nml(_one(f, name, MAX_BYTES))
            if tuple(scene.origin) != (int(x), int(y), int(z)) or not np.all(
                scene.size == int(length)
            ):
                raise ValueError("NML box differs from image coordinates")
            if not np.isclose(scene.pitch, 7.91) or scene.unit != "micrometer":
                raise ValueError("Unexpected voxel scale")
            file = "_".join((prefix.rstrip("a"), z, y, x, length, "0000.tif"))
            raw = tiff(BytesIO(_one(f, "/imagesTr/" + file, 2**29)), scene)
            yield Cube(tag, scene, raw)


def normalize(image: np.ndarray) -> np.ndarray:
    """Fixed per-volume windowing with a bounded temporary allocation."""
    image = np.asarray(image)
    if (
        image.ndim != 3
        or image.size > 512**3
        or image.dtype.kind not in "uif"
        or not image.size
    ):
        raise ValueError("Expected one numeric 3D image up to 512 cubed voxels")
    if image.dtype.kind == "f" and not np.isfinite(image).all():
        raise ValueError("Non-finite intensities")
    sample = image.ravel()[:: 127 if image.size > 12700 else 1]
    lo, hi = np.percentile(sample, [5, 95])
    if hi <= lo:
        raise ValueError("Insufficient CT contrast for ranking")
    adjusted = image.astype(np.float32)
    adjusted -= np.float32(lo)
    adjusted *= np.float32(120.0 / max(float(hi - lo), 1.0e-10))
    adjusted += 60.0
    return np.clip(adjusted, 0, 255, out=adjusted)
