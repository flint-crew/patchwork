"""Weights of the inputs, and how they are applied to the images"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from astropy.stats import mad_std

from patchwork.convolve import read_convolved
from patchwork.io import (
    read_block,
    read_image_info,
    read_plane,
    read_rows,
    readable_location,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from patchwork.convolve import InputConvolution
    from patchwork.io import BeamShape, Slices

NoiseMode = Literal["mad", "std", "local_mad"]
"""How the noise of an image is measured: the median absolute deviation (MAD) of its pixels, their standard deviation, or the median of the variances of boxes of it, each from its MAD"""


LOCAL_BOX = 256
"""The smallest side in pixels of the boxes ``local_mad`` measures noise in"""
BOX_BEAMS = 16
"""Beam widths across a ``local_mad`` box, enough that noise correlated over a beam is not measured low in it: at 8 widths it measured 2% low"""


def local_box(
    beam: BeamShape | None,
    pixel_scale_matrix: NDArray[np.float64],
    box: int = 0,
) -> int:
    """The side in pixels of the boxes ``local_mad`` measures the noise of an image in: ``box`` if given, else ``BOX_BEAMS`` widths of the beam's major axis, and at least ``LOCAL_BOX``."""
    if box:
        return box
    if beam is None or not beam.is_usable():
        return LOCAL_BOX
    pixel_arcsec = math.sqrt(abs(np.linalg.det(pixel_scale_matrix))) * 3600
    # Rounded first, so a whole number of pixels is not taken up by round-off
    return max(
        LOCAL_BOX, math.ceil(round(BOX_BEAMS * beam.bmaj_arcsec / pixel_arcsec, 6))
    )


def box_variances(
    data: NDArray[np.floating], box: tuple[int, int]
) -> NDArray[np.float64]:
    """The variance of each box of (rows, columns) ``box`` tiling a (y, x) array, from the median absolute deviation of its finite pixels.

    Boxes less than half finite are left out, as are the rows and columns past
    the last whole box. An array smaller than a box is one box.
    """
    rows, cols = (
        max(1, min(size, length)) for size, length in zip(box, data.shape, strict=True)
    )
    n_rows, n_cols = data.shape[0] // rows, data.shape[1] // cols
    blocks = (
        np.asarray(data[: n_rows * rows, : n_cols * cols], dtype=np.float64)
        .reshape(n_rows, rows, n_cols, cols)
        .swapaxes(1, 2)
        .reshape(n_rows * n_cols, rows * cols)
    )
    usable = 2 * np.sum(np.isfinite(blocks), axis=1) >= rows * cols
    if not np.any(usable):
        return np.empty(0)
    return np.asarray(mad_std(blocks[usable], axis=1, ignore_nan=True) ** 2)


def local_noise_weight(data: NDArray[np.floating], box: tuple[int, int]) -> float:
    """The inverse variance of an image from the median of the variances of the boxes of it (``box_variances``), or 0 if it has none.

    Emission that is smooth across a box adds little to the spread of its
    pixels about their median, so the boxes on it are outnumbered and the
    median holds to the noise, as one MAD over the whole image does not.
    """
    return _inverse(box_variances(data, box))


def _inverse(variances: NDArray[np.float64]) -> float:
    """The inverse of the median variance, or 0 if there are none or it is not positive."""
    if variances.size == 0:
        return 0.0
    variance = float(np.median(variances))
    return 1.0 / variance if np.isfinite(variance) and variance > 0 else 0.0


def image_noise_weight(
    data: NDArray[np.floating],
    mode: NoiseMode = "mad",
    stride: int = 8,
    box: int = LOCAL_BOX,
) -> float:
    """The inverse variance of an image from the finite pixels of every ``stride``'th row, or 0 if it has none.

    With ``local_mad``, from boxes of ``box`` pixels of the image, which are
    ``box / stride`` of the rows taken.
    """
    if mode == "local_mad":
        return local_noise_weight(
            np.asarray(data)[::stride], (math.ceil(box / stride), box)
        )
    values = np.ravel(data[::stride])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0

    rms = float(mad_std(values) if mode == "mad" else np.std(values))
    return 1.0 / rms**2 if np.isfinite(rms) and rms > 0 else 0.0


def measure_image_weight(
    path: str | Path,
    mode: NoiseMode | Literal["none"] = "mad",
    stride: int = 8,
    box: int = 0,
) -> float:
    """The inverse variance weight of an image file from every ``stride``'th row, or 1 when ``mode`` is ``none``. ``local_mad`` measures boxes of ``box`` pixels, as ``local_box`` sizes them."""
    if mode == "none":
        return 1.0
    rows = read_plane(path, (slice(None, None, stride), slice(None)))
    if mode == "local_mad":
        info = read_image_info(path)
        side = local_box(info.beam, info.wcs.pixel_scale_matrix, box)
        return local_noise_weight(rows, (math.ceil(side / stride), side))
    return image_noise_weight(data=rows, mode=mode, stride=1)


def combined_weight(weights: list[float]) -> float:
    """The weight of images that are combined with one weight, such as Q and U: the inverse of their mean variance."""
    if any(weight <= 0 for weight in weights):
        return 0.0
    return len(weights) / sum(1 / weight for weight in weights)


def combined_weights(weights: list[NDArray[np.floating]]) -> NDArray[np.float64]:
    """Combine weights element by element as ``combined_weight`` does, giving 0 wherever any is not positive."""
    stacked = np.asarray(weights, dtype=np.float64)
    usable = np.all(stacked > 0, axis=0)
    with np.errstate(divide="ignore"):
        variance = np.sum(1 / np.where(stacked > 0, stacked, 1.0), axis=0)
    return np.where(usable, len(weights) / variance, 0.0)


NOISE_READ_BYTES = 64 * 2**20
"""The most bytes of an image read at once to measure its noise"""


def _every_row(path: str | Path, channel: int, stride: int) -> NDArray[np.float64]:
    """Every ``stride``'th row of one channel of an image or cube, from the first, as (y, x).

    Plain float32 data are read whole, in runs of whole rows of up to
    ``NOISE_READ_BYTES``, and the rows taken from them, as on a file system
    such as Lustre a read of a few MB takes little longer than one of a single
    row. Other data are read through astropy.
    """
    location = readable_location(path)
    if location is None:
        block = read_block(
            path,
            region=(slice(None, None, stride), slice(None)),
            channels=slice(channel, channel + 1),
        )
        return np.asarray(block[0], dtype=np.float64)
    n_rows, n_columns = location.shape[-2:]
    # A whole number of strides, so each run starts on a row that is kept
    at_once = max(stride, NOISE_READ_BYTES // (4 * n_columns) // stride * stride)
    return np.concatenate(
        [
            np.asarray(
                read_rows(
                    location,
                    slice(first, min(first + at_once, n_rows)),
                    channel,
                    step=stride,
                ),
                dtype=np.float64,
            )
            for first in range(0, n_rows, at_once)
        ]
    )


def measure_weights(
    paths: Sequence[str | Path],
    mode: NoiseMode | Literal["none"] = "mad",
    stride: int = 8,
    channels: slice | None = None,
    threads: int = 1,
    box: int = 0,
) -> list[tuple[float, ...]]:
    """The inverse variance weight of each channel of each of several images or cubes, from every ``stride``'th row, or 1 when ``mode`` is ``none``.

    Only the channels in ``channels`` are measured (by default every channel),
    and every other channel is given no weight. Each channel of each image is
    read and measured on its own, ``threads`` at once, so many single-channel
    images are measured as quickly as the channels of one cube.

    Args:
        paths (Sequence[str | Path]): The images or cubes
        mode (NoiseMode | Literal["none"], optional): How the noise is measured (``NoiseMode``), or not at all. Defaults to "mad".
        stride (int, optional): Measure every ``stride``'th row. Defaults to 8.
        channels (slice | None, optional): The channels to measure. Defaults to None, every channel.
        threads (int, optional): The channels measured at once. Defaults to 1.
        box (int, optional): The side in pixels of the boxes ``local_mad`` measures, or 0 to size them by each channel's beam (``local_box``). Defaults to 0.

    Returns:
        list[tuple[float, ...]]: The weight of each channel of each image, in the order of ``paths``
    """
    infos = [read_image_info(path) for path in paths]
    counts = [info.n_channels for info in infos]
    if mode == "none":
        return [(1.0,) * count for count in counts]
    planes = [
        (index, channel)
        for index, count in enumerate(counts)
        for channel in range(*(channels or slice(None)).indices(count)[:2])
    ]

    def measure(plane: tuple[int, int]) -> float:
        index, channel = plane
        rows = _every_row(paths[index], channel, stride)
        if mode == "local_mad":
            info = infos[index]
            beam = info.channel_beams[channel] if info.channel_beams else info.beam
            side = local_box(beam, info.wcs.pixel_scale_matrix, box)
            return local_noise_weight(rows, (math.ceil(side / stride), side))
        return image_noise_weight(rows, mode=mode, stride=1)

    if threads > 1 and len(planes) > 1:
        with ThreadPoolExecutor(min(threads, len(planes))) as pool:
            measured = list(pool.map(measure, planes))
    else:
        measured = [measure(plane) for plane in planes]
    weights = [[0.0] * count for count in counts]
    for (index, channel), weight in zip(planes, measured, strict=True):
        weights[index][channel] = weight
    return [tuple(values) for values in weights]


def measure_channel_weights(
    path: str | Path,
    mode: Literal["mad", "std", "none"] = "mad",
    stride: int = 8,
    channel_chunk: int = 16,  # noqa: ARG001
    channels: slice | None = None,
    threads: int = 1,
) -> tuple[float, ...]:
    """The inverse variance weight of each channel of a cube, from every ``stride``'th row, or 1 when ``mode`` is ``none``.

    Only the channels in ``channels`` are measured (by default every channel),
    and every other channel is given no weight. The channels are measured as
    ``measure_weights`` does, ``threads`` at once. ``channel_chunk`` is no
    longer used, as each channel is read on its own, and is kept so that
    calls giving it still work.
    """
    return measure_weights(
        [path], mode=mode, stride=stride, channels=channels, threads=threads
    )[0]


NOISE_GRID = 4
"""The windows along each axis of an image convolved on the fly that its noise is measured on"""
NOISE_WINDOW = 512
"""The side in pixels of each window of an image convolved on the fly that its noise is measured on"""


def noise_windows(
    shape: tuple[int, int], size: int | None = None, grid: int | None = None
) -> list[Slices]:
    """The (y, x) windows of an image convolved to measure its noise: ``grid`` along each axis of ``size`` pixels square, spread evenly over it.

    An axis too short for ``grid`` windows has as many as fit, and one shorter
    than a window has one spanning it.

    Args:
        shape (tuple[int, int]): The (ny, nx) shape of the image
        size (int | None, optional): The side of each window. Defaults to None, ``NOISE_WINDOW``.
        grid (int | None, optional): The windows along each axis. Defaults to None, ``NOISE_GRID``.

    Returns:
        list[Slices]: The windows
    """
    size = size or NOISE_WINDOW
    grid = grid or NOISE_GRID

    def spans(length: int) -> list[slice]:
        width = min(size, length)
        count = max(1, min(grid, length // width))
        starts = [
            min(
                max(round((index + 0.5) * length / count - width / 2), 0),
                length - width,
            )
            for index in range(count)
        ]
        return [slice(start, start + width) for start in starts]

    return [(rows, cols) for rows in spans(shape[0]) for cols in spans(shape[1])]


class ConvolvedNoise(NamedTuple):
    """The weights of an image convolved on the fly, measured on convolved windows of it"""

    weights: tuple[float, ...]
    """The inverse variance weight of each channel as convolved, 0 where it is blank or not measured"""
    rises: tuple[float, ...]
    """The variance of each channel as convolved over its variance as it is, on the same pixels, NaN where either is not measured"""


def measure_convolved_weights(
    paths: Sequence[str | Path],
    convolutions: Sequence[InputConvolution],
    mode: NoiseMode = "mad",
    channels: slice | None = None,
    threads: int = 1,
    window: int | None = None,
    grid: int | None = None,
    box: int = 0,
) -> list[ConvolvedNoise]:
    """The inverse variance weight of each channel of images convolved on the fly, measured on convolved windows of them, as their tiles convolve them.

    The noise of an image after it is convolved depends on how its noise is
    correlated, which its beam does not describe: in an interferometric image
    that is set by the weighting of the visibilities, and by whatever was done
    to the image since. So it is measured, on the pixels of a few windows
    (``noise_windows``) convolved by ``read_convolved``, as the file pass
    measures it on the convolved image. The same pixels before they are
    convolved give how far convolving raised the variance. With ``local_mad``
    each window is split into boxes, as large as ``local_box`` makes them for
    the beam convolved to, and a window is at least two boxes wide.

    The windows are convolved with scipy, whatever the input's backend, each in
    the thread that measures it: convolve-rs gains its speed from a pool of
    threads that the tiles size for themselves, which ``threads`` measuring at
    once would only queue for. Their images agree to rounding, and the noise
    measured on them to about 1e-4.

    Args:
        paths (Sequence[str | Path]): The images or cubes
        convolutions (Sequence[InputConvolution]): How each is convolved
        mode (NoiseMode, optional): How the noise is measured. Defaults to "mad".
        channels (slice | None, optional): The channels to measure, every other one given no weight. Defaults to None, every channel.
        threads (int, optional): The channels measured at once. Defaults to 1.
        window (int | None, optional): The side of each window. Defaults to None, ``NOISE_WINDOW``.
        grid (int | None, optional): The windows along each axis. Defaults to None, ``NOISE_GRID``.
        box (int, optional): The side in pixels of the boxes ``local_mad`` measures, or 0 to size them by the beam each channel is convolved to. Defaults to 0.

    Returns:
        list[ConvolvedNoise]: The weight of each channel of each image, and how far convolving raised its variance, in the order of ``paths``
    """
    counts = [len(convolution.targets) for convolution in convolutions]
    planes = [
        (index, channel)
        for index, count in enumerate(counts)
        for channel in range(*(channels or slice(None)).indices(count)[:2])
    ]
    # Why scipy, not convolve-rs: convolve-rs's pool of threads is sized for the
    # tiles, and these threads, measuring at once, would queue for it
    convolutions = [
        convolution._replace(backend="scipy") for convolution in convolutions
    ]

    def measure(plane: tuple[int, int]) -> tuple[float, float]:
        index, channel = plane
        convolution = convolutions[index]
        side = (
            local_box(convolution.targets[channel], convolution.pixel_scale_matrix, box)
            if mode == "local_mad"
            else 0
        )
        size = max(window or NOISE_WINDOW, 2 * side)
        after: list[NDArray[np.floating]] = []
        before: list[NDArray[np.floating]] = []
        for rows, cols in noise_windows(convolution.shape, size, grid):
            unconvolved = np.empty(
                (1, rows.stop - rows.start, cols.stop - cols.start), dtype=np.float32
            )
            convolved = read_convolved(
                paths[index],
                (rows, cols),
                slice(channel, channel + 1),
                convolution,
                unconvolved=unconvolved,
            )
            if mode == "local_mad":
                after.append(box_variances(convolved[0], (side, side)))
                before.append(box_variances(unconvolved[0], (side, side)))
            else:
                after.append(np.ravel(convolved))
                before.append(np.ravel(unconvolved))
        if mode == "local_mad":
            weight = _inverse(np.concatenate(after))
            native = _inverse(np.concatenate(before))
        else:
            weight = image_noise_weight(np.concatenate(after), mode=mode, stride=1)
            native = image_noise_weight(np.concatenate(before), mode=mode, stride=1)
        rise = native / weight if weight > 0 and native > 0 else np.nan
        return weight, rise

    if threads > 1 and len(planes) > 1:
        with ThreadPoolExecutor(min(threads, len(planes))) as pool:
            measured = list(pool.map(measure, planes))
    else:
        measured = [measure(plane) for plane in planes]
    weights = [[0.0] * count for count in counts]
    rises = [[np.nan] * count for count in counts]
    for (index, channel), (weight, rise) in zip(planes, measured, strict=True):
        weights[index][channel] = weight
        rises[index][channel] = rise
    return [
        ConvolvedNoise(tuple(values), tuple(rise))
        for values, rise in zip(weights, rises, strict=True)
    ]


def read_weights_log(path: str | Path) -> tuple[float, ...]:
    """The weight of each channel from a linmos weights log, a ``#Channel Weight`` header then a line per channel.

    Raises:
        ValueError: Raised if the log has no channels, or skips any
    """
    rows = [
        line.split()
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    channels = {int(row[0]): float(row[1]) for row in rows}
    if not channels or sorted(channels) != list(range(len(channels))):
        msg = f"{path} should hold a weight for each channel from 0, but holds channels {sorted(channels)}"
        raise ValueError(msg)
    return tuple(channels[channel] for channel in range(len(channels)))


def weight_from_map(
    values: NDArray[np.floating],
    map_type: Literal["weight", "variance", "rms"] = "weight",
) -> NDArray[np.float64]:
    """Convert a weight, variance or rms map to weights, which are 0 wherever the map is unusable."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if map_type == "weight":
            weights = np.asarray(values, dtype=np.float64)
        elif map_type == "variance":
            weights = 1.0 / np.asarray(values, dtype=np.float64)
        else:
            weights = 1.0 / np.asarray(values, dtype=np.float64) ** 2
    return np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)


def weighting(
    primary_beam: NDArray[np.floating] | None,
    weight: float | NDArray[np.floating],
    weight_type: Literal["primary_beam", "weight_image", "combined"] = "combined",
    weight_state: Literal["corrected", "inherent", "weighted"] = "inherent",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The factor that weights an input's images, and the weight the input adds to the mosaic.

    An input adds ``image * factor`` to the sum of weighted images and ``weight``
    to the sum of weights, and the mosaic is their ratio. With an ``inherent``
    image (one still carrying its primary beam ``pb``) and ``combined`` weights
    ``w`` this is ``sum(w pb I) / sum(w pb^2)``. Images that share a weight share
    both, so they are found once for all of them.

    Args:
        primary_beam (NDArray[np.floating] | None): Primary beam response at each pixel, or None for a flat response
        weight (float | NDArray[np.floating]): Weight of the input, or of each of its pixels
        weight_type (Literal["primary_beam", "weight_image", "combined"], optional): Where the weights come from. Defaults to "combined".
        weight_state (Literal["corrected", "inherent", "weighted"], optional): Whether the images are corrected for the primary beam, still carry it, or are already weighted. Defaults to "inherent".

    Returns:
        tuple[NDArray[np.float64], NDArray[np.float64]]: The factor and the weight, which broadcast against the images
    """
    weights = np.asarray(weight, dtype=np.float64)
    if weight_type == "weight_image":
        if weight_state == "corrected":
            return weights, weights
        if weight_state == "inherent":
            return np.sqrt(np.clip(weights, 0, None)), weights
        return np.ones_like(weights), weights

    scale = weights if weight_type == "combined" else np.ones_like(weights)
    if primary_beam is None:
        return scale, scale
    pb = np.asarray(primary_beam, dtype=np.float64)
    factor = scale if weight_state == "weighted" else scale * pb
    if weight_state == "corrected":
        factor = factor * pb
    return factor, scale * pb**2
