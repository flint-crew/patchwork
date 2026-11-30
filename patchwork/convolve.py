"""Convolution of images to a common restoring beam.

The convolution is done in the Fourier domain by the ratio of the transforms of
the target and current beams, as the racs-tools ``robust`` mode does, so no
kernel image is ever formed. Images in Jy/beam are rescaled by the ratio of the
beam areas.
"""

from __future__ import annotations

import importlib
import os
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_args

import numpy as np
import scipy.fft
from astropy.io import fits
from capn_crunch import add_options_to_parser, create_options_from_parser
from radio_beam import Beams
from radio_beam.utils import BeamError

from patchwork.io import (
    NO_BEAM,
    BeamShape,
    ImageInfo,
    celestial_wcs,
    check_output_fits,
    create_output_fits,
    read_block,
    read_image_info,
    read_window,
    suffixed_name,
    write_block,
)
from patchwork.logging import logger, setup_logging
from patchwork.options import ConvolveOptions

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from types import ModuleType

    from numpy.typing import NDArray

    from patchwork.io import Slices

ConvolveBackend = Literal["scipy", "rust"]

RINGING = 1e-5
"""A kernel whose transform is above this at the highest frequencies rings: under about 1.5 pixels of sigma along some axis, its transform is cut off at the Nyquist frequency while still large, so its tails fall slowly, as about one over the distance. Beyond its reach it then shifts pixels near any sharp edge, such as the edge of the image or of its NaNs"""
NAN_FRACTION = 0.5
"""A convolved pixel with more than this share of its kernel on missing data is blanked"""
MISSING_ROUND_OFF = 1e-8
"""Shares of a kernel below this are taken as none, as the kernel is cut at the same level by its reach"""


class NoUsableBeamError(ValueError):
    """None of the beams a common beam is wanted for is usable."""


def convolve_rs() -> ModuleType:
    """The convolve-rs module, or an error that says how to install it."""
    try:
        return importlib.import_module("convolve_rs")
    except ImportError as error:
        msg = "The rust backend needs convolve-rs, which is installed with `pip install askap-patchwork[rust]`"
        raise ImportError(msg) from error


def check_backend(backend: str, threads: int | None = None) -> None:
    """Check that a convolution backend is known, and for ``rust`` that convolve-rs is installed.

    convolve-rs convolves on one pool of threads in each process, made at its
    first convolution there. ``threads`` sets the size of that pool, through
    ``RAYON_NUM_THREADS``, unless that is set already: by the user, or by the
    first call that gave ``threads``.

    Args:
        backend (str): The backend, ``scipy`` or ``rust``
        threads (int | None, optional): The threads convolve-rs convolves with in this process. Defaults to None, as many as it can see CPUs, unless set already.

    Raises:
        ValueError: Raised if the backend is not known
    """
    if backend not in get_args(ConvolveBackend):
        msg = f"Unknown convolution backend {backend!r}, which must be one of {', '.join(get_args(ConvolveBackend))}"
        raise ValueError(msg)
    if backend == "rust":
        if threads is not None:
            os.environ.setdefault("RAYON_NUM_THREADS", str(threads))
        convolve_rs()


def _rust_beam(cr: ModuleType, beam: BeamShape) -> Any:
    """A convolve-rs beam, which needs its major axis to be the larger, as a ``BeamShape``'s need not be."""
    if beam.bmin_arcsec > beam.bmaj_arcsec:
        beam = BeamShape(beam.bmin_arcsec, beam.bmaj_arcsec, beam.bpa_deg + 90)
    return cr.Beam.from_arcsec(*beam)


def beam_covariance(beam: BeamShape) -> NDArray[np.float64]:
    """The covariance in degrees squared of a beam, along (east, north)."""
    pa = np.radians(beam.bpa_deg)
    major = np.array([np.sin(pa), np.cos(pa)])
    minor = np.array([np.cos(pa), -np.sin(pa)])
    fwhm_to_sigma = 1 / np.sqrt(8 * np.log(2))
    sigma_major = beam.bmaj_arcsec / 3600 * fwhm_to_sigma
    sigma_minor = beam.bmin_arcsec / 3600 * fwhm_to_sigma
    return np.asarray(
        sigma_major**2 * np.outer(major, major)
        + sigma_minor**2 * np.outer(minor, minor)
    )


def beam_from_covariance(covariance: NDArray[np.float64]) -> BeamShape:
    """The beam with a covariance in degrees squared along (east, north), as ``beam_covariance`` gives."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    sigma_to_fwhm = np.sqrt(8 * np.log(2)) * 3600
    east, north = eigenvectors[:, 1]
    return BeamShape(
        bmaj_arcsec=float(np.sqrt(eigenvalues[1]) * sigma_to_fwhm),
        bmin_arcsec=float(np.sqrt(max(eigenvalues[0], 0.0)) * sigma_to_fwhm),
        bpa_deg=float(np.degrees(np.arctan2(east, north))),
    )


def _round_up(value: float, decimals: int) -> float:
    """Round up to a number of decimal places."""
    return float(np.ceil(value * 10**decimals) / 10**decimals)


def common_beam(
    beams: list[BeamShape | None],
    cutoff_arcsec: float | None = None,
    circularise: bool = False,
    tolerance: float = 1e-4,
    nsamps: int = 200,
    epsilon: float = 5e-4,
    name: str | None = None,
    backend: ConvolveBackend = "scipy",
) -> BeamShape:
    """The smallest beam that encloses every usable beam, rounded up as racs-tools does.

    Missing, zero and NaN beams, and beams whose major axis is larger than the
    cutoff, are left out. The axes are rounded up to 0.1 arcsec and the position
    angle up to 0.01 degrees.

    Args:
        beams (list[BeamShape | None]): The beams to enclose
        cutoff_arcsec (float | None, optional): Leave out beams with a major axis larger than this. Defaults to None.
        circularise (bool, optional): Make the common beam circular. Defaults to False.
        tolerance (float, optional): Tolerance of the common beam search. Defaults to 1e-4.
        nsamps (int, optional): Number of samples of the common beam search. Defaults to 200.
        epsilon (float, optional): Epsilon of the common beam search. Defaults to 5e-4.
        name (str | None, optional): What the beams are of, such as a channel, for the log. Defaults to None.
        backend (ConvolveBackend, optional): Find the beam with radio_beam (scipy) or with convolve-rs (rust). Defaults to "scipy".

    Raises:
        NoUsableBeamError: Raised when no beam is usable
        BeamError: Raised when the search fails, even at a tenth of the tolerance

    Returns:
        BeamShape: The common beam
    """
    check_backend(backend)
    usable = [
        beam
        for beam in beams
        if beam is not None
        and beam.is_usable()
        and (cutoff_arcsec is None or beam.bmaj_arcsec <= cutoff_arcsec)
    ]
    if not usable:
        msg = f"None of the {len(beams)} beams is usable"
        raise NoUsableBeamError(msg)

    if backend == "rust":
        found_shape = _rust_common_beam(usable, tolerance, nsamps, epsilon)
    else:
        radio_beams = Beams(beams=[beam.to_radio_beam() for beam in usable])
        try:
            found = radio_beams.common_beam(
                tolerance=tolerance, nsamps=nsamps, epsilon=epsilon
            )
        except BeamError:
            logger.warning(
                f"Retrying the common beam search with {tolerance=:.1g} / 10"
            )
            found = radio_beams.common_beam(
                tolerance=tolerance * 0.1, nsamps=nsamps, epsilon=epsilon
            )
        found_shape = BeamShape.from_radio_beam(found)
    bmaj = _round_up(found_shape.bmaj_arcsec, decimals=1)
    shape = BeamShape(
        bmaj_arcsec=bmaj,
        bmin_arcsec=bmaj
        if circularise
        else _round_up(found_shape.bmin_arcsec, decimals=1),
        bpa_deg=0.0 if circularise else _round_up(found_shape.bpa_deg, decimals=2),
    )
    n_missing = sum(beam is None or not beam.is_usable() for beam in beams)
    n_large = len(beams) - len(usable) - n_missing
    left_out = ([f"{n_missing} with no beam"] if n_missing else []) + (
        [f'{n_large} larger than {cutoff_arcsec:g}"'] if n_large else []
    )
    logger.info(
        f"Common beam{f' of {name}' if name else ''} is {shape}, "
        f"from {len(usable)} of {len(beams)} beams"
        + (f" ({', '.join(left_out)})" if left_out else "")
    )
    return shape


def _rust_common_beam(
    beams: list[BeamShape], tolerance: float, nsamps: int, epsilon: float
) -> BeamShape:
    """The unrounded common beam convolve-rs finds, retried as radio_beam's is, and failing as it does."""
    cr = convolve_rs()
    rust_beams = [_rust_beam(cr, beam) for beam in beams]
    try:
        found = cr.common_beam(rust_beams, tolerance, nsamps, epsilon)
    except ValueError:
        logger.warning(f"Retrying the common beam search with {tolerance=:.1g} / 10")
        try:
            found = cr.common_beam(rust_beams, tolerance * 0.1, nsamps, epsilon)
        except ValueError as error:
            raise BeamError(str(error)) from error
    return BeamShape(found.major_arcsec, found.minor_arcsec, found.pa_deg)


def area_ratio(old_beam: BeamShape, new_beam: BeamShape) -> float:
    """The ratio of the solid angles of two beams, new over old, by which an image in Jy/beam is scaled when it is convolved from one to the other."""
    return (new_beam.bmaj_arcsec * new_beam.bmin_arcsec) / (
        old_beam.bmaj_arcsec * old_beam.bmin_arcsec
    )


class ConvolutionKernel(NamedTuple):
    """The Gaussian that convolves an image from one beam to another, in the image's pixels"""

    difference: NDArray[np.float64]
    """The covariance of the kernel in pixels, along (x, y)"""
    eigenvalues: NDArray[np.float64]
    """The eigenvalues of ``difference``, in pixels squared"""
    clipped: bool
    """Whether the new beam fell a hair inside the old one along some axis, so the kernel was clipped to nothing there"""
    reach: int
    """The pixels beyond which the kernel holds under 1e-8 of its weight: 6.1 of its sigma"""
    area_ratio: float
    """The ratio of the beams' solid angles, by which the image is scaled to stay in Jy/beam"""
    rings: bool
    """Whether the kernel's transform is above ``RINGING`` at the highest frequencies, so that it rings beyond its reach"""


def convolution_kernel(
    old_beam: BeamShape,
    new_beam: BeamShape,
    pixel_scale_matrix: NDArray[np.float64],
) -> ConvolutionKernel | None:
    """The kernel that convolves an image on a grid from one beam to another, or None where the beams are the same.

    The kernel is the difference of the beam covariances, in pixels. radio_beam's
    deconvolve is not used, as it fails when a common beam falls a hair inside an
    input, which rounding its position angle up can do, and its kernels ignore
    pixels that are not aligned with the sky.

    Args:
        old_beam (BeamShape): The beam of the image
        new_beam (BeamShape): The beam to convolve to
        pixel_scale_matrix (NDArray[np.float64]): Degrees (east, north) per (x, y) pixel, e.g. ``WCS.pixel_scale_matrix``

    Raises:
        ValueError: Raised if the new beam does not enclose the old beam

    Returns:
        ConvolutionKernel | None: The kernel, or None if the beams are the same
    """
    if np.allclose(old_beam, new_beam, rtol=1e-9, atol=0):
        return None
    to_pixels = np.linalg.inv(pixel_scale_matrix)
    difference = (
        to_pixels
        @ (beam_covariance(new_beam) - beam_covariance(old_beam))
        @ to_pixels.T
    )
    eigenvalues, eigenvectors = np.linalg.eigh(difference)
    old_size = np.max(
        np.linalg.eigvalsh(to_pixels @ beam_covariance(old_beam) @ to_pixels.T)
    )
    if np.min(eigenvalues) < -1e-3 * old_size:
        msg = f"Cannot convolve {old_beam} to {new_beam}, which does not enclose it"
        raise ValueError(msg)
    clipped = bool(np.min(eigenvalues) < 0)
    eigenvalues = np.clip(eigenvalues, 0, None)
    difference = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
    # The transform along the Nyquist row and column of a small grid
    taper = _taper(difference, (64, 64), np.float64)
    highest = max(np.max(taper[32]), np.max(taper[:, -1]))
    return ConvolutionKernel(
        difference=difference,
        eigenvalues=eigenvalues,
        clipped=clipped,
        reach=int(np.ceil(6.1 * np.sqrt(np.max(eigenvalues)))) + 1,
        area_ratio=area_ratio(old_beam, new_beam),
        rings=bool(highest >= RINGING),
    )


def convolve_to_beam(
    image: NDArray[np.floating],
    old_beam: BeamShape,
    new_beam: BeamShape,
    pixel_scale_matrix: NDArray[np.float64],
    cutoff_arcsec: float | None = None,
    backend: ConvolveBackend = "scipy",
    keep: Slices | None = None,
    cut: tuple[bool, bool, bool, bool] | None = None,
    image_shape: tuple[int, int] | None = None,
    fade: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """Convolve an image in Jy/beam from its restoring beam to a larger one.

    The sky beyond the image's edges and under its NaN or infinite pixels is
    missing. Each pixel is divided by the share of its kernel that fell on data,
    and blanked if more than half fell on missing data. The image's own missing
    pixels stay blank.

    With ``keep``, only that region of the result is wanted and returned, as
    when the image is a window of a larger one, cut out with a margin around
    the region. The share of missing data is then found only where it reaches
    the region, so a region with no missing data within the kernel's reach
    costs one transform each way.

    A kernel that rings carries the share of missing data far beyond its
    reach. So a whole image is given a border of missing data (``_border``),
    and a window near the image's edges or NaNs, whose ``cut`` says which of
    its sides cut through the sky and ``image_shape`` how large the image is,
    is set as the whole image would have the kernel meet it
    (``_window_layout``). Its ``fade`` then counts as that much missing data,
    so that it divides out where it reaches. convolve-rs takes every side of
    what it is given as missing, so such a window is convolved with scipy.

    Args:
        image (NDArray[np.floating]): The (y, x) image
        old_beam (BeamShape): The restoring beam of the image
        new_beam (BeamShape): The beam to convolve to
        pixel_scale_matrix (NDArray[np.float64]): Degrees (east, north) per (x, y) pixel, e.g. ``WCS.pixel_scale_matrix``
        cutoff_arcsec (float | None, optional): Blank the whole image if its beam major axis is larger than this. Defaults to None.
        backend (ConvolveBackend, optional): Convolve with scipy or with convolve-rs (rust). Defaults to "scipy".
        keep (Slices | None, optional): The (y, x) region of the result to return. Defaults to None, all of it.
        cut (tuple[bool, bool, bool, bool] | None, optional): Whether each side of a window, (top, bottom, left, right), cuts through the sky rather than being an edge of the image. Defaults to None, every side an edge.
        image_shape (tuple[int, int] | None, optional): The (ny, nx) shape of the whole image a window is cut from. Defaults to None, the shape of ``image``.
        fade (NDArray[np.floating] | None, optional): What a window is multiplied by before it is convolved, falling to nothing at the sides that cut through the sky. Defaults to None, nothing.

    Raises:
        ValueError: Raised if the new beam does not enclose the old beam

    Returns:
        NDArray[np.floating]: The convolved image, or its ``keep`` region, in the precision of the input
    """
    check_backend(backend)
    region = (slice(None), slice(None)) if keep is None else keep
    if cutoff_arcsec is not None and old_beam.bmaj_arcsec > cutoff_arcsec:
        logger.warning(
            f'Blanking an image whose beam, {old_beam}, is larger than {cutoff_arcsec:g}"'
        )
        return np.full_like(image[region], np.nan)
    kernel = convolution_kernel(old_beam, new_beam, pixel_scale_matrix)
    if kernel is None:
        return image[region].copy()

    difference = kernel.difference
    real_dtype: type[np.floating] = (
        np.float32 if image.dtype.itemsize <= 4 else np.float64
    )
    if fade is not None:
        image = image * fade
    # A whole image whose kernel rings is given a border of missing data, the
    # same for either backend (``_border``)
    border = _border(kernel) if keep is None else 0
    if border:
        image = np.pad(image, border, constant_values=np.nan)
        region = (slice(border, -border), slice(border, -border))
    finite = np.isfinite(image)
    has_missing = not np.all(finite)
    # A window near the image's edges or NaNs, with a kernel that rings, is set
    # as the whole image would have the kernel meet it (``_window_layout``)
    layout = (
        _window_layout(image.shape, cut, image_shape or image.shape, kernel)
        if keep is not None
        and cut is not None
        and kernel.rings
        and (has_missing or not all(cut))
        else None
    )

    # Why scipy, not convolve-rs, for such a window: its fade must count as
    # partly missing data in the share, and convolve-rs knows only NaNs as
    # missing, so it would take the window's cut edges as sharply missing. A
    # weight map in convolve-rs's smooth would let it take these too
    if backend == "rust" and layout is None:
        # The kernel clipped above is passed as the beam it gives the image
        target = (
            beam_from_covariance(
                beam_covariance(old_beam)
                + pixel_scale_matrix @ difference @ pixel_scale_matrix.T
            )
            if kernel.clipped
            else new_beam
        )
        data = np.asarray(image, dtype=real_dtype)
        if has_missing:
            # convolve-rs takes NaNs as missing, but not infinities
            data = np.where(finite, data, np.nan).astype(real_dtype, copy=False)
        cr = convolve_rs()
        convolved = cr.smooth(
            data,
            _rust_beam(cr, old_beam),
            _rust_beam(cr, target),
            pixel_scale_matrix=np.asarray(pixel_scale_matrix).tolist(),
            # Jy/beam scales by the areas of the beams passed, so a clipped
            # target is scaled here, by the area of the beam asked for
            bunit="K" if kernel.clipped else "Jy/beam",
            nan_fraction=NAN_FRACTION,
        )
        if kernel.clipped:
            convolved *= kernel.area_ratio
    else:
        ny, nx = image.shape
        # Zeros out to where the kernel holds under 1e-8 of its weight, 6.1 of
        # its sigma, make the circular transforms a linear convolution
        reach = kernel.reach
        padded = (
            scipy.fft.next_fast_len(ny + reach, real=True),
            scipy.fft.next_fast_len(nx + reach, real=True),
        )
        # Images can be large, so each plane-sized array is made once and worked
        # on in place
        shares: Iterable[tuple[Slices, NDArray[np.floating] | None]]
        if layout is not None:
            taper = _taper(difference, layout.shape, real_dtype)
            # Away from the image's edges a window's own edges are faded, and
            # its data are convolved as any window's are
            convolved = (
                _tapered(
                    image, _taper(difference, padded, real_dtype), padded, where=finite
                )
                if all(cut or ())
                else _window_convolved(np.where(finite, image, 0), layout, taper)
            )
            # What is faded counts as that much missing, so that the fade, which
            # dims the data, is divided out again where it reaches
            present = finite if fade is None else finite * fade
            shares = [
                (
                    (slice(None), slice(None)),
                    _window_convolved(
                        1 - present, layout, taper, beyond=layout.missing
                    ),
                )
            ]
        else:
            taper = _taper(difference, padded, real_dtype)
            convolved = _tapered(image, taper, padded, where=finite)
            shares = _missing_shares(
                finite, has_missing, difference, reach, taper, padded, keep=keep
            )
        convolved *= kernel.area_ratio
        for block, missing in shares:
            part = convolved[block]
            if missing is None:
                part[...] = np.nan
                continue
            blank = missing > NAN_FRACTION
            # A kernel under a pixel wide rings, so the share can dip below zero
            divide = ~blank & (np.abs(missing) > MISSING_ROUND_OFF)
            np.divide(part, 1 - missing, out=part, where=divide)
            part[blank] = np.nan

    if has_missing:
        convolved[~finite] = np.nan
        # A window of an image is one of many, so it is not logged
        if keep is None:
            logger.info(
                f"Blanked {np.mean(np.isnan(convolved[region])):.1%} of the convolved image"
            )
    return np.asarray(convolved[region], dtype=image.dtype)


def _taper(
    difference: NDArray[np.float64],
    shape: tuple[int, int],
    real_dtype: type[np.floating],
) -> NDArray[np.floating]:
    """The transform of a Gaussian kernel of unit gain, from its covariance in pixels, on the ``rfft2`` grid of an array of ``shape``.

    The Nyquist bin of an even axis holds +1/2 and -1/2 cycles per pixel at
    once, so its cross term is the average of the cross terms at both, a cosh.
    Where both axes are even, the corner bin holds all four, and its average is
    the same cosh, so it too takes it once.
    """
    fy = scipy.fft.fftfreq(shape[0]).astype(real_dtype)[:, None]
    fx = scipy.fft.rfftfreq(shape[1]).astype(real_dtype)[None, :]
    exponent: NDArray[np.floating] = (-4 * np.pi**2 * float(difference[0, 1]) * fy) * fx
    row = shape[0] // 2 if shape[0] % 2 == 0 else None
    crosses = [] if row is None else [exponent[row, :]]
    if shape[1] % 2 == 0:
        column = exponent[:, -1]
        crosses += [column] if row is None else [column[:row], column[row + 1 :]]
    for cross in crosses:
        cross[...] = np.logaddexp(cross, -cross) - np.log(2)
    exponent -= 2 * np.pi**2 * float(difference[0, 0]) * fx**2
    exponent -= 2 * np.pi**2 * float(difference[1, 1]) * fy**2
    np.exp(exponent, out=exponent)
    return exponent


def _tapered(
    plane: NDArray[np.generic],
    taper: NDArray[np.floating],
    shape: tuple[int, int],
    fill: float = 0.0,
    where: NDArray[np.bool_] | bool = True,
) -> NDArray[np.floating]:
    """``plane`` in the corner of an array of ``shape`` filled with ``fill`` (and zero where not ``where``), multiplied by ``taper`` in the Fourier domain, and cropped back to the shape of ``plane``."""
    ny, nx = plane.shape
    padded_plane = np.full(shape, fill, dtype=taper.dtype)
    padded_plane[:ny, :nx] = 0
    np.copyto(padded_plane[:ny, :nx], plane, where=where)
    spectrum = scipy.fft.rfft2(padded_plane, overwrite_x=True)
    del padded_plane
    spectrum *= taper
    return np.asarray(scipy.fft.irfft2(spectrum, s=shape, overwrite_x=True)[:ny, :nx])


def _missing_shares(
    finite: NDArray[np.bool_],
    has_missing: bool,
    difference: NDArray[np.float64],
    reach: int,
    taper: NDArray[np.floating],
    padded: tuple[int, int],
    tiled: bool | None = None,
    keep: Slices | None = None,
) -> Iterator[tuple[tuple[slice, slice], NDArray[np.floating] | None]]:
    """The share of each pixel's kernel that falls on missing data, in the blocks of an image that have any.

    Missing data is the sky beyond the image, and its pixels that are not
    finite. As in convolve-rs, only the parts of the image within the kernel's
    reach of it are convolved, in square tiles with a halo of that reach. The
    share is none away from the blocks given. The whole image is convolved
    instead where the tiles would not be much smaller than it, or where the
    kernel is so narrow that its transform is above 1e-5 at the highest
    frequencies: such a kernel rings beyond its reach, differently in a tile's
    transform than in the image's own, by more than that.

    Args:
        finite (NDArray[np.bool]): Where the image has data
        has_missing (bool): Whether any pixel of the image is not finite
        difference (NDArray[np.float64]): The covariance of the kernel in pixels
        reach (int): The pixels beyond which the kernel's weight is negligible
        taper (NDArray[np.floating]): The kernel's transform for the whole image, padded to ``padded``
        padded (tuple[int, int]): The shape the whole image is padded to
        tiled (bool | None, optional): Whether to tile the image. Defaults to None, tiling where the tiles are much smaller than the image and the kernel is not too narrow.
        keep (Slices | None, optional): The (y, x) region whose shares are wanted, the others being left out where the image is tiled. Defaults to None, the whole image.

    Yields:
        tuple[tuple[slice, slice], NDArray[np.floating] | None]: A block of the image, and the share of each of its pixels, or None where it is all missing data
    """
    ny, nx = finite.shape
    kept_rows = range(*(slice(None) if keep is None else keep[0]).indices(ny))
    kept_cols = range(*(slice(None) if keep is None else keep[1]).indices(nx))
    if keep is not None:
        # The region has missing data within the kernel's reach only if, grown by
        # that reach, it goes beyond the image or holds pixels that are not finite
        top, bottom = kept_rows.start - reach, kept_rows.stop + reach
        left, right = kept_cols.start - reach, kept_cols.stop + reach
        on_image = top >= 0 and left >= 0 and bottom <= ny and right <= nx
        if on_image and (not has_missing or finite[top:bottom, left:right].all()):
            return
    size = scipy.fft.next_fast_len(max(6 * reach, 128), real=True)
    if tiled is None:
        highest = max(np.max(taper[padded[0] // 2]), np.max(taper[:, -1]))
        tiled = 8 * size <= 2 * min(ny, nx) and highest < RINGING
    if not tiled:
        yield (slice(None), slice(None)), _tapered(~finite, taper, padded, fill=1.0)
        return

    inner = size - 2 * reach
    tile_taper = _taper(difference, (size, size), taper.dtype.type)
    for r0 in range(0, ny, inner):
        if r0 + inner <= kept_rows.start or r0 >= kept_rows.stop:
            continue
        for c0 in range(0, nx, inner):
            if c0 + inner <= kept_cols.start or c0 >= kept_cols.stop:
                continue
            # The tile's halo, and the part of it on the image
            ra, ca = r0 - reach, c0 - reach
            rows = slice(max(ra, 0), min(ra + size, ny))
            cols = slice(max(ca, 0), min(ca + size, nx))
            on_image = finite[rows, cols]
            if on_image.shape == (size, size) and (not has_missing or on_image.all()):
                continue
            block = (slice(r0, min(r0 + inner, ny)), slice(c0, min(c0 + inner, nx)))
            if has_missing and not on_image.any():
                yield block, None
                continue
            mask = np.ones((size, size), dtype=taper.dtype)
            mask[
                rows.start - ra : rows.stop - ra, cols.start - ca : cols.stop - ca
            ] = ~on_image
            share = _tapered(mask, tile_taper, (size, size))[
                reach : reach + block[0].stop - r0, reach : reach + block[1].stop - c0
            ]
            if np.any(np.abs(share) > MISSING_ROUND_OFF):
                yield block, share


def _border(kernel: ConvolutionKernel) -> int:
    """The border of missing data a whole image is given, beyond the kernel's reach of padding: none, or ``CONVOLUTION_MARGIN`` for a kernel that rings.

    Such a kernel carries the share of missing data far beyond its reach, and
    with only its reach of padding the image's far side, wrapped round by the
    transform, would sit just beyond each edge. With the border, an image's
    result near its edges moved by under 1e-5 of its peak with more padding,
    against 1e-3 without, unless the kernel's tails also have a cross term,
    when it moves by about 1e-4 whatever the padding. Both backends are given
    the same border, so they pad alike.
    """
    return CONVOLUTION_MARGIN if kernel.rings else 0


class _WindowLayout(NamedTuple):
    """Where a window sits in the array it is transformed in, so that a kernel that rings meets around it what it would meet in the whole image"""

    shape: tuple[int, int]
    """The shape of the array"""
    start: tuple[int, int]
    """The (row, column) of the window's first pixel in it"""
    missing: NDArray[np.bool_]
    """Where the array beyond the window holds missing data"""


def _window_layout(
    shape: tuple[int, int],
    cut: tuple[bool, bool, bool, bool],
    image_shape: tuple[int, int],
    kernel: ConvolutionKernel,
) -> _WindowLayout:
    """The array a window is transformed in, for a kernel that rings, and where it holds missing data: everything beyond the window.

    Along an axis whose sides are both the image's edges (``cut``, as (top,
    bottom, left, right), says which are not), the window spans the image, and
    is laid out just as the whole image is (``_border``). Along any other, it
    is set in a margin, ``CONVOLUTION_MARGIN`` or the kernel's reach wide, so
    that nothing of the window wraps round near it. Beyond a side that cuts
    through the sky the window has been faded to nothing, and the fade counts
    as missing data in the share, so the two meet smoothly. Missing data are
    zero and are counted as missing, so how far they go matters little, as it
    matters little to the whole image.
    """
    extend = max(kernel.reach, CONVOLUTION_MARGIN)
    border = _border(kernel)

    def axis(
        length: int, cut_before: bool, cut_after: bool, whole: int
    ) -> tuple[int, int, NDArray[np.bool_]]:
        if not cut_before and not cut_after:
            padded = scipy.fft.next_fast_len(
                whole + 2 * border + kernel.reach, real=True
            )
            first = border
        else:
            padded = scipy.fft.next_fast_len(length + 2 * extend, real=True)
            first = (padded - length) // 2
        coords = np.arange(padded) - first
        return padded, first, (coords < 0) | (coords >= length)

    rows, top, beyond_rows = axis(shape[0], cut[0], cut[1], image_shape[0])
    cols, left, beyond_cols = axis(shape[1], cut[2], cut[3], image_shape[1])
    return _WindowLayout(
        (rows, cols), (top, left), beyond_rows[:, None] | beyond_cols[None, :]
    )


def _window_convolved(
    plane: NDArray[np.generic],
    layout: _WindowLayout,
    taper: NDArray[np.floating],
    beyond: NDArray[np.bool_] | None = None,
) -> NDArray[np.floating]:
    """A window ``plane`` convolved with a kernel's ``taper`` in the array ``layout`` sets it in, which holds zero beyond the window, or 1 where ``beyond`` is true."""
    (top, left), (ny, nx) = layout.start, plane.shape
    array = (
        np.zeros(layout.shape, dtype=taper.dtype)
        if beyond is None
        else beyond.astype(taper.dtype)
    )
    array[top : top + ny, left : left + nx] = plane
    spectrum = scipy.fft.rfft2(array, overwrite_x=True)
    del array
    spectrum *= taper
    return np.asarray(
        scipy.fft.irfft2(spectrum, s=layout.shape, overwrite_x=True)[
            top : top + ny, left : left + nx
        ]
    )


def convolved_name(path: str | Path, suffix: str = "conv") -> Path:
    """The name of a convolved image: ``suffix`` inserted before a final ``.fits``, or added with ``.fits`` after any other name, so it never names the image itself."""
    return suffixed_name(path, suffix)


def convolve_fits(
    path: str | Path,
    beam: BeamShape,
    output_path: str | Path | None = None,
    suffix: str = "conv",
    cutoff_arcsec: float | None = None,
    overwrite: bool = False,
    backend: ConvolveBackend = "scipy",
) -> Path:
    """Convolve a FITS image to a beam, writing a float32 image with the new beam in its header.

    An image blanked by the cutoff is given a zero beam, as racs-tools does.

    Args:
        path (str | Path): The image to convolve
        beam (BeamShape): The beam to convolve to
        output_path (str | Path | None, optional): Where to write the convolved image. Defaults to None, the image name with ``suffix``.
        suffix (str, optional): Suffix of the default output name. Defaults to "conv".
        cutoff_arcsec (float | None, optional): Blank the image if its beam major axis is larger than this. Defaults to None.
        overwrite (bool, optional): Replace an existing output. Defaults to False.
        backend (ConvolveBackend, optional): Convolve with scipy or with convolve-rs (rust). Defaults to "scipy".

    Raises:
        ValueError: Raised if the image has no usable restoring beam

    Returns:
        Path: The convolved image
    """
    path = Path(path)
    output_path = (
        convolved_name(path, suffix) if output_path is None else Path(output_path)
    )
    check_output_fits(output_path, overwrite=overwrite, input_fits=[path])

    with fits.open(path, memmap=True) as hdul:
        header = hdul[0].header.copy()
        data = np.array(hdul[0].data, dtype=np.float32)

    old_beam = BeamShape.from_header(header)
    if old_beam is None or not old_beam.is_usable():
        msg = f"{path} has no usable restoring beam"
        raise ValueError(msg)

    plane = data.reshape(data.shape[-2:])
    convolved = convolve_to_beam(
        image=plane,
        old_beam=old_beam,
        new_beam=beam,
        pixel_scale_matrix=celestial_wcs(header).pixel_scale_matrix,
        cutoff_arcsec=cutoff_arcsec,
        backend=backend,
    )
    blanked = cutoff_arcsec is not None and old_beam.bmaj_arcsec > cutoff_arcsec
    (BeamShape(0.0, 0.0, 0.0) if blanked else beam).to_header(header)
    header["HISTORY"] = f"Convolved from {old_beam} to {beam}"

    fits.writeto(
        output_path, convolved.reshape(data.shape), header=header, overwrite=True
    )
    logger.info(f"Written {output_path}")
    return output_path


def convolve_images(
    images: list[Path],
    options: ConvolveOptions = ConvolveOptions(),  # noqa: B008
    overwrite: bool = False,
) -> tuple[BeamShape, list[Path]]:
    """Convolve images to a target beam, or to their common beam, one after another.

    Args:
        images (list[Path]): The images to convolve
        options (ConvolveOptions, optional): How the images are convolved. Defaults to ConvolveOptions().
        overwrite (bool, optional): Replace existing outputs. Defaults to False.

    Returns:
        tuple[BeamShape, list[Path]]: The beam convolved to, and the convolved images
    """
    check_backend(options.convolve_backend)
    # Images matched by a pattern can include ones convolved before, so no output may be any input
    for image in images:
        check_output_fits(
            convolved_name(image, options.suffix),
            overwrite=overwrite,
            input_fits=images,
        )
    beam = target_beam(images, options)
    outputs = [
        convolve_fits(
            image,
            beam=beam,
            suffix=options.suffix,
            cutoff_arcsec=options.beam_cutoff_arcsec,
            overwrite=overwrite,
            backend=options.convolve_backend,
        )
        for image in images
    ]
    return beam, outputs


def target_beam(images: list[Path], options: ConvolveOptions) -> BeamShape:
    """The beam images are convolved to: the target beam if given, otherwise their common beam."""
    if options.target_beam is not None:
        return BeamShape(*options.target_beam)
    return common_beam(
        beams=[BeamShape.from_header(fits.getheader(image)) for image in images],
        cutoff_arcsec=options.beam_cutoff_arcsec,
        circularise=options.circularise,
        tolerance=options.tolerance,
        nsamps=options.nsamps,
        epsilon=options.epsilon,
        backend=options.convolve_backend,
    )


def channel_target_beams(
    infos: list[ImageInfo],
    mode: str,
    options: ConvolveOptions,
    channels: slice,
) -> tuple[BeamShape, ...]:
    """The beam each channel is convolved to, or ``NO_BEAM`` for a channel left blank.

    Channels outside ``channels`` are left blank.

    Args:
        infos (list[ImageInfo]): Every cube
        mode (str): ``natural``, a common beam for each channel, or ``total``, one beam for every channel
        options (ConvolveOptions): How the common beam is found
        channels (slice): The channels that are convolved

    Returns:
        tuple[BeamShape, ...]: The beam of each channel
    """
    n_channels = infos[0].n_channels
    selected = range(*channels.indices(n_channels))
    if options.target_beam is not None:
        target = BeamShape(*options.target_beam)
        return tuple(
            target if channel in selected else NO_BEAM for channel in range(n_channels)
        )

    def common(beams: list[BeamShape | None], name: str | None) -> BeamShape:
        try:
            return common_beam(
                beams,
                cutoff_arcsec=options.beam_cutoff_arcsec,
                circularise=options.circularise,
                tolerance=options.tolerance,
                nsamps=options.nsamps,
                epsilon=options.epsilon,
                name=name,
                backend=options.convolve_backend,
            )
        except NoUsableBeamError as error:
            logger.info(f"Leaving {name or 'the images'} blank: {error}")
            return NO_BEAM

    def channel_name(channel: int) -> str | None:
        if n_channels == 1:
            return None
        frequencies = infos[0].frequencies_hz
        if channel < len(frequencies):
            return f"channel {channel} ({frequencies[channel] / 1e6:.3f} MHz)"
        return f"channel {channel}"

    if mode == "total":
        total = common(
            [info.channel_beams[channel] for info in infos for channel in selected],
            None if n_channels == 1 else f"channels {selected[0]} to {selected[-1]}",
        )
        return tuple(
            total if channel in selected else NO_BEAM for channel in range(n_channels)
        )
    return tuple(
        common([info.channel_beams[channel] for info in infos], channel_name(channel))
        if channel in selected
        else NO_BEAM
        for channel in range(n_channels)
    )


def convolved_channel_beams(
    old_beams: tuple[BeamShape | None, ...],
    targets: tuple[BeamShape, ...],
    cutoff_arcsec: float | None = None,
    channels: slice | None = None,
) -> tuple[BeamShape, ...]:
    """The beam of each channel of an image once it is convolved: its target, or ``NO_BEAM`` where the channel is left blank.

    A channel is left blank where its target is ``NO_BEAM``, where its own beam
    is unknown, not usable or larger than the cutoff, or where it is outside
    ``channels``.

    Args:
        old_beams (tuple[BeamShape | None, ...]): The beam of each channel of the image, where None is unknown
        targets (tuple[BeamShape, ...]): The beam each channel is convolved to
        cutoff_arcsec (float | None, optional): Leave blank the channels whose beam major axis is larger than this. Defaults to None.
        channels (slice | None, optional): The channels that are convolved. Defaults to None, every channel.

    Returns:
        tuple[BeamShape, ...]: The beam of each channel once convolved
    """
    selected = range(*(channels or slice(None)).indices(len(targets)))
    return tuple(
        new
        if channel in selected
        and old is not None
        and old.is_usable()
        and new.is_usable()
        and (cutoff_arcsec is None or old.bmaj_arcsec <= cutoff_arcsec)
        else NO_BEAM
        for channel, (old, new) in enumerate(zip(old_beams, targets, strict=True))
    )


def convolve_cube(
    path: str | Path,
    beams: tuple[BeamShape, ...],
    output_path: str | Path,
    cutoff_arcsec: float | None = None,
    overwrite: bool = False,
    channels: slice | None = None,
    threads: int = 1,
    backend: ConvolveBackend = "scipy",
) -> Path:
    """Convolve some channels of a cube to their beams, a channel at a time in each of ``threads`` threads.

    A channel whose target beam is ``NO_BEAM``, or whose own beam is not usable
    or is larger than the cutoff, is blanked and given no beam. Channels outside
    ``channels`` are given no beam and are not written at all, so they cost no
    time, and read as zeros.

    Each thread holds about three planes of the padded image at once (its
    padded plane, its spectrum and its result), so 16 threads on 10000² planes
    hold some 20 GB.

    Args:
        path (str | Path): The cube to convolve
        beams (tuple[BeamShape, ...]): The beam to convolve each channel to
        output_path (str | Path): Where to write the convolved cube
        cutoff_arcsec (float | None, optional): Blank channels whose beam major axis is larger than this. Defaults to None.
        overwrite (bool, optional): Replace an existing output. Defaults to False.
        channels (slice | None, optional): The channels to convolve. Defaults to None, every channel.
        threads (int, optional): Threads that each convolve a channel at a time. With ``rust``, also the size of convolve-rs's pool of threads in this process, which the channels share, unless that is set already (see ``check_backend``). Defaults to 1.
        backend (ConvolveBackend, optional): Convolve with scipy or with convolve-rs (rust). Defaults to "scipy".

    Returns:
        Path: The convolved cube
    """
    check_backend(backend, threads)
    info = read_image_info(path)
    output_path = Path(output_path)
    check_output_fits(output_path, overwrite=overwrite, input_fits=[path])
    selected = range(*(channels or slice(None)).indices(info.n_channels))

    new_beams = convolved_channel_beams(
        info.channel_beams, beams, cutoff_arcsec, channels
    )
    for channel in selected:
        if not new_beams[channel].is_usable():
            logger.debug(f"Leaving channel {channel} of {path} blank")

    header = info.header.copy()
    header["HISTORY"] = "Convolved to a common beam by patchwork"
    create_output_fits(output_path, header, new_beams)
    pixel_scale_matrix = celestial_wcs(info.header).pixel_scale_matrix
    with fits.open(output_path, mode="update", memmap=True) as hdul:
        hdu = hdul[0]
        hdu.data  # noqa: B018  # Map the data once, before any thread writes to it

        def convolve_channel(channel: int) -> None:
            old, new = info.channel_beams[channel], new_beams[channel]
            channel_slice = slice(channel, channel + 1)
            if not new.is_usable() or old is None:
                write_block(
                    hdu,
                    (slice(None), slice(None)),
                    np.full((1, *info.shape), np.nan),
                    channel_slice,
                )
                return
            plane = read_block(path, channels=channel_slice, dtype=np.float32)[0]
            convolved = convolve_to_beam(
                plane, old, new, pixel_scale_matrix, backend=backend
            )
            write_block(hdu, (slice(None), slice(None)), convolved[None], channel_slice)

        if threads > 1 and len(selected) > 1:
            # The FFTs and the copies release the GIL, and each channel is its own
            # part of the file
            with ThreadPoolExecutor(min(threads, len(selected))) as pool:
                list(pool.map(convolve_channel, selected))
        else:
            for channel in selected:
                convolve_channel(channel)
    logger.info(f"Written {output_path}")
    return output_path


CONVOLUTION_MARGIN = 64
"""The fewest pixels read around a window that is convolved on the fly with a kernel that rings (see ``RINGING``).

The window's own edges cut through the sky, and such a kernel's slowly falling
tails carry the cut into the window. The window is therefore faded to nothing
over the outer half of its margin beyond the kernel's reach of the region kept
(see ``read_convolved``), so that it ends smoothly, and the share of the kernel
on missing data is found as it falls in the whole image (``_window_layout``).
The whole image is given the same margin of missing data beyond its edges
(``_border``).

Such a kernel's transform is still large at the highest frequencies the pixels
hold, so a convolution with it depends a little on the size of the transform,
and its tails reach a little beyond any margin. On ASKAP-like images (beams of 5
or 6 pixels, 500 sources, 25 NaN patches and a blank edge), the worst
difference from the whole image over windows covering it was 8e-6 to 1.5e-4 of
the brightest source, depending on the kernel, with blanking the same, while
the whole image itself moved by 1e-6 to 8e-5 with a border 300 pixels wider.
With a margin of 128 pixels the windows were 2e-6 to 9e-5 off. Cut sharply,
without the fade, windows were up to 25 times further off.

A kernel rings where it is under about 3.5 pixels wide (1.5 pixels of sigma)
along some axis, as when the beam convolved to is only a little wider than the
input's. In ``natural`` mode the common beam only just encloses beams that are
much alike, so nearly every input's kernel rings: 35 of 36 ASKAP-like beams of
15" by 12", at 2.5" pixels, and all 36 beams of a RACS field convolved to 0.2"
above their common beam. The margin is then 27% more work for tiles of 1024
pixels, and 125% for zarr chunks of 256. A target well above the beams, such as
30" by 20" for beams of 25" by 11", gives kernels that do not ring, and that
agree with the whole image to float32 round-off with their reach alone.
"""


class InputConvolution(NamedTuple):
    """How the images of an input are convolved to their target beams as its tiles read them, by ``read_convolved``"""

    shape: tuple[int, int]
    """The (ny, nx) shape of the images"""
    pixel_scale_matrix: NDArray[np.float64]
    """Degrees (east, north) per (x, y) pixel of the images"""
    targets: tuple[BeamShape, ...]
    """The beam each channel is convolved to"""
    old_beams: dict[Path, tuple[BeamShape, ...]]
    """The beam of each channel of each image, or ``NO_BEAM`` where the channel is left blank"""
    margins: tuple[int, ...]
    """The pixels read around a window for each channel, 0 where no image changes"""
    reaches: tuple[int, ...]
    """The longest reach of a kernel of each channel, 0 where no image changes, within which of the region kept a window is not faded"""
    backend: ConvolveBackend = "scipy"
    """Convolve with scipy, or with convolve-rs"""


class ImageConvolution(NamedTuple):
    """How each channel of an image is convolved on the fly, as ``image_convolution`` plans it"""

    old_beams: tuple[BeamShape, ...]
    """The beam of each channel, or ``NO_BEAM`` where it is left blank"""
    margins: tuple[int, ...]
    """The pixels read around a window for each channel, 0 where it does not change"""
    reaches: tuple[int, ...]
    """The reach of the kernel of each channel, 0 where it does not change"""


def image_convolution(
    info: ImageInfo,
    targets: tuple[BeamShape, ...],
    cutoff_arcsec: float | None = None,
    channels: slice | None = None,
) -> ImageConvolution:
    """How each channel of an image is convolved on the fly: from its beam, or left blank (``NO_BEAM``), and the margin read around a window for it.

    The channels are left blank as ``convolve_cube`` leaves them, and the kernel
    of each of the others is found, so a target that does not enclose a beam is
    found before any tile is made.

    Args:
        info (ImageInfo): The image
        targets (tuple[BeamShape, ...]): The beam each channel is convolved to
        cutoff_arcsec (float | None, optional): Leave blank the channels whose beam major axis is larger than this. Defaults to None.
        channels (slice | None, optional): The channels that are convolved. Defaults to None, every channel.

    Raises:
        ValueError: Raised if a target does not enclose the beam of its channel

    Returns:
        ImageConvolution: The beam, margin and kernel reach of each channel
    """
    convolved = convolved_channel_beams(
        info.channel_beams, targets, cutoff_arcsec, channels
    )
    kernels: dict[tuple[BeamShape, BeamShape], ConvolutionKernel | None] = {}
    old_beams: list[BeamShape] = []
    margins: list[int] = []
    reaches: list[int] = []
    for channel, (old, new) in enumerate(
        zip(info.channel_beams, convolved, strict=True)
    ):
        if old is None or not new.is_usable():
            old_beams.append(NO_BEAM)
            margins.append(0)
            reaches.append(0)
            continue
        if (old, new) not in kernels:
            try:
                kernels[old, new] = convolution_kernel(
                    old, new, info.wcs.pixel_scale_matrix
                )
            except ValueError as error:
                msg = f"{info.path}, channel {channel}: {error}"
                raise ValueError(msg) from error
        kernel = kernels[old, new]
        old_beams.append(old)
        reaches.append(0 if kernel is None else kernel.reach)
        if kernel is None:
            margins.append(0)
        elif kernel.rings:
            margins.append(max(kernel.reach, CONVOLUTION_MARGIN))
        else:
            margins.append(kernel.reach)
    return ImageConvolution(tuple(old_beams), tuple(margins), tuple(reaches))


def input_convolution(
    info: ImageInfo,
    planned: dict[Path, ImageConvolution],
    targets: tuple[BeamShape, ...],
    backend: ConvolveBackend = "scipy",
    channels: slice | None = None,
) -> InputConvolution | None:
    """How the images of an input are convolved on the fly, or None where none of them changes or is left blank in ``channels``.

    Args:
        info (ImageInfo): The first image of the input, whose grid its images share
        planned (dict[Path, ImageConvolution]): ``image_convolution`` of each image of the input, by its path
        targets (tuple[BeamShape, ...]): The beam each channel is convolved to
        backend (ConvolveBackend, optional): Convolve with scipy or with convolve-rs (rust). Defaults to "scipy".
        channels (slice | None, optional): The channels that are mosaicked, the others never being read. Defaults to None, every channel.

    Returns:
        InputConvolution | None: How the images are convolved, or None if no channel of any of them changes or is left blank
    """
    margins = tuple(
        max(channel)
        for channel in zip(*(image.margins for image in planned.values()), strict=True)
    )
    reaches = tuple(
        max(channel)
        for channel in zip(*(image.reaches for image in planned.values()), strict=True)
    )
    mosaicked = range(*(channels or slice(None)).indices(len(targets)))
    blank = any(
        not image.old_beams[channel].is_usable()
        for image in planned.values()
        for channel in mosaicked
    )
    if not any(margins) and not blank:
        return None
    return InputConvolution(
        shape=info.shape,
        pixel_scale_matrix=info.wcs.pixel_scale_matrix,
        targets=targets,
        old_beams={path: image.old_beams for path, image in planned.items()},
        margins=margins,
        reaches=reaches,
        backend=backend,
    )


def read_convolved(
    path: str | Path,
    region: Slices,
    channels: slice,
    convolution: InputConvolution,
    out: NDArray[np.floating] | None = None,
    unconvolved: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """Read a region of some channels of an image convolved to their target beams, as reading the cube ``convolve_cube`` writes would.

    The region is read with the margin of its channels around it, as far as the
    image goes, and each channel is convolved and cut back to the region. The
    region is then far enough from every side of what is read, but the image's
    own edges, that the kernel does not reach beyond it.

    Those sides cut through the sky, and a kernel that rings carries a sharp
    cut far into the region. So over the outer half of the margin beyond the
    kernel's reach of the region, what is read is faded smoothly to nothing at
    those sides, and has little left at the highest frequencies for the
    kernel's tails to carry. The inner half is left as it is, so that a sharp
    edge of missing data there reaches the region as it does in the whole
    image. Near the image's edges and NaNs, the share of each pixel's kernel
    that falls on missing data is found as in the whole image, with the fade
    counted as missing data (``convolve_to_beam``).

    Args:
        path (str | Path): The image, one of those ``convolution`` describes
        region (Slices): The (y, x) region to read
        channels (slice): The channels to read
        convolution (InputConvolution): How the images of the input are convolved
        out (NDArray[np.floating] | None, optional): The (channel, y, x) array the region is read into. Defaults to None, a new float32 one.
        unconvolved (NDArray[np.floating] | None, optional): A (channel, y, x) array the region is also copied into as it was read, before it is convolved. Defaults to None, no copy.

    Returns:
        NDArray[np.floating]: ``out``, NaN in the channels left blank
    """
    old_beams = convolution.old_beams[Path(path)]
    channel_range = range(*channels.indices(len(convolution.targets)))
    rows, cols = region
    if out is None:
        out = np.empty(
            (len(channel_range), rows.stop - rows.start, cols.stop - cols.start),
            dtype=np.float32,
        )
    margin = max((convolution.margins[channel] for channel in channel_range), default=0)
    ny, nx = convolution.shape
    grown = (
        slice(max(rows.start - margin, 0), min(rows.stop + margin, ny)),
        slice(max(cols.start - margin, 0), min(cols.stop + margin, nx)),
    )
    keep = (
        slice(rows.start - grown[0].start, rows.stop - grown[0].start),
        slice(cols.start - grown[1].start, cols.stop - grown[1].start),
    )
    block = read_window(
        path,
        grown,
        slice(channel_range.start, channel_range.stop),
        out=np.empty(
            (
                len(channel_range),
                grown[0].stop - grown[0].start,
                grown[1].stop - grown[1].start,
            ),
            dtype=np.float32,
        ),
    )
    if unconvolved is not None:
        unconvolved[...] = block[:, keep[0], keep[1]]
    # The sides of what is read that are not the image's own edges
    cut = (
        grown[0].start > 0,
        grown[0].stop < ny,
        grown[1].start > 0,
        grown[1].stop < nx,
    )
    fades: dict[int, NDArray[np.float32]] = {}
    for index, channel in enumerate(channel_range):
        old = old_beams[channel]
        if not old.is_usable():
            out[index] = np.nan
            continue
        reach = convolution.reaches[channel]
        # The outer half of the margin beyond the reach: a sharp edge of missing
        # data in the inner half is then carried in as the whole image carries it
        width = (margin - reach) // 2
        if width > 0 and any(cut) and width not in fades:
            fades[width] = np.outer(
                _fade(block.shape[1], width, cut[0], cut[1]),
                _fade(block.shape[2], width, cut[2], cut[3]),
            )
        out[index] = convolve_to_beam(
            block[index],
            old,
            convolution.targets[channel],
            convolution.pixel_scale_matrix,
            backend=convolution.backend,
            keep=keep,
            cut=cut,
            image_shape=convolution.shape,
            fade=fades.get(width) if width > 0 and any(cut) else None,
        )
    return out


def _fade(length: int, width: int, start: bool, stop: bool) -> NDArray[np.float32]:
    """Weights along one axis of a window: 1, but falling smoothly towards 0 over ``width`` pixels at each end that cuts through the sky."""
    weights = np.ones(length, dtype=np.float32)
    ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(width) + 0.5) / width)).astype(
        np.float32
    )
    if start:
        weights[:width] *= ramp
    if stop:
        weights[length - width :] *= ramp[::-1]
    return weights


def get_parser(parser: ArgumentParser | None = None) -> ArgumentParser:
    """The parser of the ``convolve`` command."""
    if parser is None:
        parser = ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="The images to convolve")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output files"
    )
    return add_options_to_parser(parser=parser, options_class=ConvolveOptions)


def cli(args: Namespace | None = None) -> None:
    """Run the ``convolve`` command."""
    setup_logging()
    args = get_parser().parse_args() if args is None else args
    convolve_images(
        images=args.images,
        options=create_options_from_parser(
            parser_namespace=args, options_class=ConvolveOptions
        ),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    cli()
