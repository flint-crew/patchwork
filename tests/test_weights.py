from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
from astropy.io import fits
from scipy.fft import fftfreq, irfft2, rfft2, rfftfreq

import patchwork.weights
from patchwork.convolve import (
    _taper,
    area_ratio,
    beam_covariance,
    convolve_to_beam,
    image_convolution,
    input_convolution,
)
from patchwork.io import BeamShape, read_image_info, readable_location
from patchwork.weights import (
    box_variances,
    image_noise_weight,
    local_box,
    measure_convolved_weights,
    measure_image_weight,
    measure_weights,
    noise_windows,
    weight_from_map,
    weighting,
)

from .conftest import image_header, strided_weights

if TYPE_CHECKING:
    from pathlib import Path

    from .conftest import ImageFactory


@pytest.mark.parametrize("mode", ["mad", "std"])
def test_noise_weight(mode: str) -> None:
    data = np.random.default_rng(0).normal(0, 0.1, (200, 200))
    data[:10] = np.nan
    assert np.isclose(image_noise_weight(data, mode=mode, stride=3), 100, rtol=0.05)  # type: ignore[arg-type]


def test_noise_weight_of_empty_image() -> None:
    assert image_noise_weight(np.full((5, 5), np.nan)) == 0
    assert image_noise_weight(np.zeros((5, 5))) == 0


def test_measure_image_weight(make_image: ImageFactory) -> None:
    path = make_image("noisy.fits", 150.0, -30.0, noise=0.5)
    assert measure_image_weight(path, mode="none") == 1
    assert np.isclose(measure_image_weight(path, mode="mad", stride=1), 4, rtol=0.1)


def test_weight_from_map() -> None:
    values = np.array([4.0, 0.0, -1.0, np.nan])
    assert np.allclose(weight_from_map(values, "weight"), [4, 0, 0, 0])
    assert np.allclose(weight_from_map(values, "variance"), [0.25, 0, 0, 0])
    assert np.allclose(weight_from_map(values, "rms"), [1 / 16, 0, 1, 0])


@pytest.mark.parametrize(
    ("weight_type", "weight_state", "value", "weight"),
    [
        ("primary_beam", "corrected", 2 * 0.25, 0.25),
        ("primary_beam", "inherent", 2 * 0.5, 0.25),
        ("primary_beam", "weighted", 2, 0.25),
        ("combined", "corrected", 2 * 3 * 0.25, 3 * 0.25),
        ("combined", "inherent", 2 * 3 * 0.5, 3 * 0.25),
        ("combined", "weighted", 2 * 3, 3 * 0.25),
        ("weight_image", "corrected", 2 * 3, 3),
        ("weight_image", "inherent", 2 * np.sqrt(3), 3),
        ("weight_image", "weighted", 2, 3),
    ],
)
def test_weighting(
    weight_type: str, weight_state: str, value: float, weight: float
) -> None:
    """An image of 2 with a primary beam of 0.5 and a weight of 3 is weighted as linmos does."""
    image, pb = np.full(3, 2.0), np.full(3, 0.5)
    factor, got_weight = weighting(pb, 3.0, weight_type, weight_state)  # type: ignore[arg-type]
    assert np.allclose(image * factor, value)
    assert np.allclose(np.broadcast_to(got_weight, image.shape), weight)


def test_weighting_without_a_primary_beam() -> None:
    factor, weight = weighting(None, np.full(2, 3.0), "combined", "inherent")
    assert np.allclose(factor, 3)
    assert np.allclose(weight, 3)
    factor, weight = weighting(None, 3.0, "primary_beam", "corrected")
    assert np.allclose(factor, 1)
    assert np.allclose(weight, 1)


@pytest.mark.parametrize("mode", ["mad", "std"])
@pytest.mark.parametrize("stride", [3, 8])
# A plane in one read, a run of one stride at a time, and runs that end part way through the plane
@pytest.mark.parametrize("read_bytes", [64 * 2**20, 4 * 200, 4 * 200 * 20])
def test_measure_weights_as_rows_read_alone(
    make_image: ImageFactory,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["mad", "std"],
    stride: int,
    read_bytes: int,
) -> None:
    """Reading whole planes and keeping every ``stride``'th row gives the weights that reading those rows alone does."""
    monkeypatch.setattr(patchwork.weights, "NOISE_READ_BYTES", read_bytes)
    paths = [
        make_image(
            f"image{index}.fits", 150.0, -30.0, noise=0.1 * (index + 1), seed=index
        )
        for index in range(3)
    ]
    with fits.open(paths[1], mode="update") as hdul:
        hdul[0].data[0, 0, 40:60] = np.nan
    expected = [strided_weights(path, mode, stride) for path in paths]
    for threads in (1, 4):
        assert (
            measure_weights(paths, mode=mode, stride=stride, threads=threads)
            == expected
        )
    assert measure_weights(paths, mode="none") == [(1.0,)] * 3


def test_measure_weights_of_data_astropy_reads(
    make_image: ImageFactory, tmp_path: Path
) -> None:
    """Data that cannot be read straight from the file, such as float64, are measured through astropy, to the same weights."""
    path = make_image("image.fits", 150.0, -30.0, noise=0.1)
    with fits.open(path) as hdul:
        double = tmp_path / "double.fits"
        fits.writeto(double, hdul[0].data.astype(np.float64), hdul[0].header)
    assert readable_location(double) is None
    assert measure_weights([double]) == measure_weights([path])


def test_noise_windows() -> None:
    """A grid of windows spread evenly over an image, as many along an axis as fit, or one spanning an axis shorter than a window."""
    windows = noise_windows((7192, 7192))
    assert len(windows) == 16
    starts = sorted({rows.start for rows, _ in windows})
    assert starts == [643, 2441, 4239, 6037]
    assert {rows.stop - rows.start for rows, _ in windows} == {512}
    # Four windows of 512 tile an axis of 2048
    assert sorted({cols.start for _, cols in noise_windows((2048, 2048))}) == [
        0,
        512,
        1024,
        1536,
    ]
    assert noise_windows((300, 1100)) == [
        (slice(0, 300), slice(19, 531)),
        (slice(0, 300), slice(569, 1081)),
    ]
    assert len(noise_windows((4000, 4000), size=256, grid=6)) == 36


def test_local_box() -> None:
    """16 widths of the beam, at least 256 pixels, unless given."""
    pixel_scale = np.diag([-2 / 3600, 2 / 3600])
    assert local_box(BeamShape(30, 20, 0), pixel_scale) == 256
    assert local_box(BeamShape(60, 20, 0), pixel_scale) == 480
    assert local_box(None, pixel_scale) == 256
    assert local_box(BeamShape(60, 20, 0), pixel_scale, box=100) == 100


def test_box_variances() -> None:
    """A box at least half blank is left out, and an array smaller than a box is one box."""
    data = np.random.default_rng(0).normal(0, 2, (64, 96))
    data[:32, :32] = np.nan
    variances = box_variances(data, (32, 32))
    assert len(variances) == 5
    assert np.median(variances) == pytest.approx(4, rel=0.15)
    assert len(box_variances(data, (100, 100))) == 1


def interferometric_noise(
    shape: tuple[int, int], extent: tuple[float, float], seed: int
) -> np.ndarray:
    """Noise as an interferometer makes it: independent noise on uniformly weighted visibilities filling an elliptical disk of the uv plane, of ``extent`` (x, y) cycles per pixel, made into an image.

    It is correlated as the Fourier transform of the squared weights, here the
    dirty beam of the disk, and not as a Gaussian beam convolved with itself.
    """
    fy = fftfreq(shape[0])[:, None]
    fx = rfftfreq(shape[1])[None, :]
    inside = (fx / extent[0]) ** 2 + (fy / extent[1]) ** 2 <= 1
    rng = np.random.default_rng(seed)
    spectrum = rng.normal(size=inside.shape) + 1j * rng.normal(size=inside.shape)
    return np.asarray(irfft2(spectrum * inside, s=shape))


@pytest.mark.parametrize("correlated", ["like the beam", "like an interferometer"])
def test_convolved_noise_is_measured_on_windows(
    tmp_path: Path, correlated: str
) -> None:
    """The noise on the fly is that of the image as convolved, which only noise correlated like the beam has rise by the ratio of the beams' areas.

    Four windows of 512 pixels along each axis tile an image of 2048, so they
    hold every pixel the whole convolved image does.
    """
    size = 2048
    header = image_header(150.0, -30.0, size=size, cdelt=2 / 3600)
    # About the main lobe of the dirty beam of the disk below
    old, new = BeamShape(14.7, 10.3, 0), BeamShape(30, 30, 0)
    old.to_header(header)
    if correlated == "like the beam":
        to_pixels = np.linalg.inv(np.diag([-2 / 3600, 2 / 3600]))
        taper = _taper(
            to_pixels @ beam_covariance(old) @ to_pixels.T, (size, size), np.float64
        )
        white = np.random.default_rng(3).normal(size=(size, size))
        noise = irfft2(rfft2(white) * taper, s=(size, size))
    else:
        noise = interferometric_noise((size, size), (0.1, 0.07), seed=3)
    noise = (noise / np.std(noise)).astype(np.float32)
    path = tmp_path / "a.fits"
    fits.writeto(path, noise[None, None], header)
    info = read_image_info(path)
    convolution = input_convolution(
        info, {path: image_convolution(info, (new,))}, (new,)
    )
    assert convolution is not None

    [measured] = measure_convolved_weights([path], [convolution])
    whole = convolve_to_beam(noise, old, new, info.wcs.pixel_scale_matrix)
    assert measured.weights[0] == pytest.approx(
        image_noise_weight(whole, stride=1), rel=1e-4
    )
    assert measured.rises[0] == pytest.approx(
        image_noise_weight(noise, stride=1) / measured.weights[0], rel=1e-6
    )
    if correlated == "like the beam":
        assert measured.rises[0] == pytest.approx(area_ratio(old, new), rel=0.03)
    else:
        assert measured.rises[0] < 0.8 * area_ratio(old, new)


def emission_band(shape: tuple[int, int], amplitude: float) -> np.ndarray:
    """Smooth emission like the Galactic plane: a band across an image, a sixth of it high, its brightness varying along it on scales of hundreds of pixels."""
    y = np.arange(shape[0])[:, None]
    x = np.arange(shape[1])[None, :]
    along = 1 + 0.5 * np.sin(2 * np.pi * x / 450 + 1) * np.cos(2 * np.pi * x / 850)
    across = np.exp(-0.5 * ((y - shape[0] / 4) / (shape[0] / 20)) ** 2)
    return np.asarray(amplitude * across * along)


def test_local_mad_holds_to_the_noise_under_smooth_emission(tmp_path: Path) -> None:
    """A band of smooth emission across an image raises the MAD of its pixels, but little of the median of the MADs of boxes of it, as it is or convolved on the fly."""
    size = 2048
    header = image_header(150.0, -30.0, size=size, cdelt=2 / 3600)
    old, new = BeamShape(14.7, 10.3, 0), BeamShape(30, 30, 0)
    old.to_header(header)
    noise = interferometric_noise((size, size), (0.1, 0.07), seed=4)
    noise /= np.std(noise)
    path = tmp_path / "band.fits"
    image = (noise + emission_band((size, size), 3.0)).astype(np.float32)
    fits.writeto(path, image[None, None], header)
    truth = image_noise_weight(noise, stride=1)

    [[mad]] = measure_weights([path], mode="mad")
    [[local]] = measure_weights([path], mode="local_mad")
    assert mad < 0.8 * truth
    assert local == pytest.approx(truth, rel=0.1)
    assert measure_image_weight(path, mode="local_mad") == pytest.approx(local)

    info = read_image_info(path)
    convolution = input_convolution(
        info, {path: image_convolution(info, (new,))}, (new,)
    )
    assert convolution is not None
    convolved_truth = image_noise_weight(
        convolve_to_beam(
            noise.astype(np.float32), old, new, info.wcs.pixel_scale_matrix
        ),
        stride=1,
    )
    [on_the_fly] = measure_convolved_weights([path], [convolution], mode="mad")
    [on_the_fly_local] = measure_convolved_weights(
        [path], [convolution], mode="local_mad"
    )
    assert on_the_fly.weights[0] < 0.8 * convolved_truth
    assert on_the_fly_local.weights[0] == pytest.approx(convolved_truth, rel=0.1)


def test_local_mad_is_the_mad_without_emission(tmp_path: Path) -> None:
    """On noise alone the two agree."""
    header = image_header(150.0, -30.0, size=2048, cdelt=2 / 3600)
    BeamShape(14.7, 10.3, 0).to_header(header)
    noise = interferometric_noise((2048, 2048), (0.1, 0.07), seed=6)
    path = tmp_path / "noise.fits"
    fits.writeto(path, (noise / np.std(noise)).astype(np.float32)[None, None], header)
    [[mad]] = measure_weights([path], mode="mad")
    [[local]] = measure_weights([path], mode="local_mad")
    assert local == pytest.approx(mad, rel=0.03)


def test_noise_windows_are_convolved_with_scipy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measuring threads convolve their own windows with scipy, rather than queueing for convolve-rs's pool, whatever the input's backend."""
    header = image_header(150.0, -30.0, size=600, cdelt=2 / 3600)
    old, new = BeamShape(14.7, 10.3, 0), BeamShape(30, 30, 0)
    old.to_header(header)
    noise = interferometric_noise((600, 600), (0.1, 0.07), seed=8)
    path = tmp_path / "a.fits"
    fits.writeto(path, (noise / np.std(noise)).astype(np.float32)[None, None], header)
    info = read_image_info(path)
    planned = {path: image_convolution(info, (new,))}
    scipy = input_convolution(info, planned, (new,), "scipy")
    rust = input_convolution(info, planned, (new,), "rust")
    assert scipy is not None
    assert rust is not None

    def no_convolve_rs() -> None:
        msg = "convolve-rs was asked to convolve a noise window"
        raise AssertionError(msg)

    monkeypatch.setattr("patchwork.convolve.convolve_rs", no_convolve_rs)
    [from_rust] = measure_convolved_weights([path], [rust], threads=4)
    [from_scipy] = measure_convolved_weights([path], [scipy], threads=4)
    assert from_rust == from_scipy
