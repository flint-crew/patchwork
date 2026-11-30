from __future__ import annotations

import importlib.util
import os
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from radio_beam import Beams
from radio_beam.utils import BeamError
from scipy.fft import next_fast_len

from patchwork.convolve import (
    CONVOLUTION_MARGIN,
    ImageConvolution,
    _missing_shares,
    _taper,
    area_ratio,
    beam_covariance,
    beam_from_covariance,
    check_backend,
    cli,
    common_beam,
    convolution_kernel,
    convolve_cube,
    convolve_fits,
    convolve_images,
    convolve_to_beam,
    convolved_channel_beams,
    convolved_name,
    get_parser,
    image_convolution,
    input_convolution,
    read_convolved,
)
from patchwork.io import NO_BEAM, BeamShape, celestial_wcs, read_image_info
from patchwork.mosaic import mosaic
from patchwork.options import ConvolveOptions, RunOptions

from .conftest import image_header

if TYPE_CHECKING:
    from pathlib import Path

    from patchwork.convolve import ConvolveBackend

BACKENDS: tuple[ConvolveBackend, ...] = ("scipy", "rust")
RETRIED_BEAMS: list[BeamShape | None] = [BeamShape(12, 8, 30), BeamShape(10, 10, 0)]
has_convolve_rs = importlib.util.find_spec("convolve_rs") is not None
needs_convolve_rs = pytest.mark.skipif(not has_convolve_rs, reason="needs convolve-rs")


def sky_wcs(cdelt1_sign: int = -1, rotation_deg: float = 0.0) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    wcs.wcs.crval = [150.0, -30.0]
    wcs.wcs.cdelt = [cdelt1_sign * 2 / 3600, 2 / 3600]
    wcs.wcs.crpix = [129, 129]
    angle = np.radians(rotation_deg)
    wcs.wcs.pc = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    wcs.wcs.set()
    return wcs


def point_sources(wcs: WCS, shape: tuple[int, int], beam: BeamShape) -> np.ndarray:
    """Point sources in Jy/beam drawn with a beam, from its orientation on the sky."""
    y, x = np.mgrid[: shape[0], : shape[1]]
    ra, dec = wcs.pixel_to_world_values(x, y)
    inverse = np.linalg.inv(beam_covariance(beam))
    image = np.zeros(shape)
    for source_ra, source_dec, flux in ((150.0, -30.0, 1.0), (150.02, -29.98, 0.5)):
        east = (ra - source_ra) * np.cos(np.radians(source_dec))
        north = dec - source_dec
        quadratic = (
            inverse[0, 0] * east**2
            + 2 * inverse[0, 1] * east * north
            + inverse[1, 1] * north**2
        )
        image += flux * np.exp(-0.5 * quadratic)
    return image


@pytest.mark.parametrize(
    ("cdelt1_sign", "rotation_deg"), [(-1, 0.0), (1, 0.0), (-1, 25.0)]
)
def test_convolve_matches_drawn_beam(
    cdelt1_sign: int, rotation_deg: float, backend: ConvolveBackend
) -> None:
    wcs = sky_wcs(cdelt1_sign, rotation_deg)
    old, new = BeamShape(12, 8, 30), BeamShape(25, 15, -50)
    image = point_sources(wcs, (256, 256), old).astype(np.float32)
    convolved = convolve_to_beam(
        image, old, new, wcs.pixel_scale_matrix, backend=backend
    )
    assert convolved.dtype == np.float32
    # Corners, with most of their kernel beyond the image, are blanked
    finite = np.isfinite(convolved)
    assert np.isnan(convolved[0, 0])
    assert np.all(finite[64:192, 64:192])
    expected = point_sources(wcs, (256, 256), new)
    assert np.max(np.abs(convolved[finite] - expected[finite])) < 1e-4


def test_convolve_identity_and_cutoff() -> None:
    """Both backends share these steps, which come before either convolves."""
    wcs = sky_wcs()
    beam = BeamShape(12, 8, 30)
    image = point_sources(wcs, (64, 64), beam)
    assert np.array_equal(
        convolve_to_beam(image, beam, beam, wcs.pixel_scale_matrix), image
    )
    assert np.all(
        np.isnan(
            convolve_to_beam(
                image,
                beam,
                BeamShape(20, 20, 0),
                wcs.pixel_scale_matrix,
                cutoff_arcsec=10,
            )
        )
    )
    with pytest.raises(ValueError, match="does not enclose"):
        convolve_to_beam(image, BeamShape(20, 20, 0), beam, wcs.pixel_scale_matrix)


def test_convolve_keeps_missing_pixels_blank(backend: ConvolveBackend) -> None:
    """An input's own NaN and infinite pixels stay blank, even where most of their kernel falls on data."""
    wcs = sky_wcs()
    image = point_sources(wcs, (128, 128), BeamShape(12, 8, 30))
    image[64, 64] = np.nan
    image[20, 30] = np.inf
    image[60:100, 100:102] = np.nan
    convolved = convolve_to_beam(
        image,
        BeamShape(12, 8, 30),
        BeamShape(30, 30, 0),
        wcs.pixel_scale_matrix,
        backend=backend,
    )
    assert np.array_equal(
        np.isnan(convolved[10:118, 10:118]), ~np.isfinite(image[10:118, 10:118])
    )


def test_convolve_blanks_around_nans(backend: ConvolveBackend) -> None:
    wcs = sky_wcs()
    image = point_sources(wcs, (128, 128), BeamShape(12, 8, 30))
    image[:, :20] = np.nan
    convolved = convolve_to_beam(
        image,
        BeamShape(12, 8, 30),
        BeamShape(30, 30, 0),
        wcs.pixel_scale_matrix,
        backend=backend,
    )
    assert np.all(np.isnan(convolved[:, :20]))
    assert np.all(np.isfinite(convolved[:, 40:100]))


def test_common_beam(backend: ConvolveBackend) -> None:
    beams = [
        BeamShape(12, 8, 30),
        BeamShape(10, 10, 0),
        BeamShape(15, 6, -60),
        None,
        BeamShape(0, 0, 0),
        BeamShape(90, 90, 0),
    ]
    found = common_beam(beams, cutoff_arcsec=60, backend=backend)
    assert found.bmaj_arcsec < 20
    for beam in beams[:3]:
        assert beam is not None
        difference = beam_covariance(found) - beam_covariance(beam)
        assert np.min(np.linalg.eigvalsh(difference)) > -1e-12
    assert np.isclose(found.bmaj_arcsec * 10, round(found.bmaj_arcsec * 10))

    circular = common_beam(beams, cutoff_arcsec=60, circularise=True, backend=backend)
    assert circular.bmin_arcsec == circular.bmaj_arcsec
    with pytest.raises(ValueError, match="usable"):
        common_beam([None, BeamShape(0, 0, 0)], backend=backend)


def test_common_beam_retries_with_a_finer_tolerance(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A search that fails is retried once, at a tenth of the tolerance."""
    tolerances: list[float] = []
    found = Beams.common_beam

    def first_fails(self: Beams, tolerance: float, **kwargs: Any) -> Any:
        tolerances.append(tolerance)
        if len(tolerances) == 1:
            raise BeamError
        return found(self, tolerance=tolerance, **kwargs)

    monkeypatch.setattr(Beams, "common_beam", first_fails)
    assert common_beam(RETRIED_BEAMS, tolerance=1e-4).bmaj_arcsec >= 12
    assert tolerances == pytest.approx([1e-4, 1e-5])
    assert "Retrying the common beam search" in caplog.text


@needs_convolve_rs
def test_rust_common_beam_retries_with_a_finer_tolerance(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """convolve-rs is retried the same way."""
    cr = pytest.importorskip("convolve_rs")
    tolerances: list[float] = []
    found = cr.common_beam

    def first_fails(beams: list[Any], tolerance: float, *args: Any) -> Any:
        tolerances.append(tolerance)
        if len(tolerances) == 1:
            raise ValueError
        return found(beams, tolerance, *args)

    monkeypatch.setattr(cr, "common_beam", first_fails)
    beam = common_beam(RETRIED_BEAMS, tolerance=1e-4, backend="rust")
    assert beam.bmaj_arcsec >= 12
    assert tolerances == pytest.approx([1e-4, 1e-5])
    assert "Retrying the common beam search" in caplog.text


def test_common_beam_search_that_fails_again_stops(
    monkeypatch: pytest.MonkeyPatch, backend: ConvolveBackend
) -> None:
    """A search that fails twice raises BeamError on both backends, rather than a ValueError, which would leave its channel blank."""

    def fails(*_: Any, **__: Any) -> Any:
        raise BeamError if backend == "scipy" else ValueError

    if backend == "scipy":
        monkeypatch.setattr(Beams, "common_beam", fails)
    else:
        monkeypatch.setattr(pytest.importorskip("convolve_rs"), "common_beam", fails)
    with pytest.raises(BeamError):
        common_beam(RETRIED_BEAMS, backend=backend)


def test_common_beam_says_what_it_left_out(caplog: pytest.LogCaptureFixture) -> None:
    assert str(BeamShape(11.5, 7.8, -19.24)) == '11.5" x 7.8", PA -19.24 deg'
    beams = [BeamShape(12, 8, 30), None, BeamShape(0, 0, 0), BeamShape(90, 90, 0)]
    found = common_beam(beams, cutoff_arcsec=60, name="channel 3")
    assert (
        f'Common beam of channel 3 is {found}, from 1 of 4 beams (2 with no beam, 1 larger than 60")'
        in caplog.text
    )


def write_beam_image(path: Path, beam: BeamShape) -> Path:
    header = image_header(150.0, -30.0, size=128, cdelt=2 / 3600)
    beam.to_header(header)
    image = point_sources(celestial_wcs(header), (128, 128), beam)
    fits.writeto(path, image[None, None].astype(np.float32), header)
    return path


def test_convolve_fits(tmp_path: Path, backend: ConvolveBackend) -> None:
    path = write_beam_image(tmp_path / "a.beam00.fits", BeamShape(12, 8, 30))
    new = BeamShape(25, 15, -50)
    output = convolve_fits(path, new, backend=backend)
    assert output == convolved_name(path) == tmp_path / "a.beam00.conv.fits"
    header = fits.getheader(output)
    assert BeamShape.from_header(header) == pytest.approx(new)
    assert fits.getdata(output).shape == (1, 1, 128, 128)

    blanked = convolve_fits(
        path,
        new,
        output_path=tmp_path / "blank.fits",
        cutoff_arcsec=10,
        backend=backend,
    )
    assert BeamShape.from_header(fits.getheader(blanked)) == (0, 0, 0)
    assert np.all(np.isnan(fits.getdata(blanked)))


def test_convolve_images_and_cli(tmp_path: Path, backend: ConvolveBackend) -> None:
    images = [
        write_beam_image(tmp_path / "a.fits", BeamShape(12, 8, 30)),
        write_beam_image(tmp_path / "b.fits", BeamShape(10, 10, 0)),
    ]
    beam, outputs = convolve_images(images, ConvolveOptions(convolve_backend=backend))
    assert all(
        BeamShape.from_header(fits.getheader(output)) == pytest.approx(beam)
        for output in outputs
    )

    _, targeted = convolve_images(
        images,
        ConvolveOptions(
            target_beam=(30, 30, 0), suffix="big", convolve_backend=backend
        ),
    )
    assert targeted[0].name == "a.big.fits"

    cli(get_parser().parse_args([*map(str, images), "--overwrite", "--circularise"]))
    assert BeamShape.from_header(fits.getheader(outputs[0])).bpa_deg == 0  # type: ignore[union-attr]


def test_convolution_does_not_wrap_around(backend: ConvolveBackend) -> None:
    """Flux spread off one edge does not come back on the opposite edge, even for an image whose size needs no padding to transform quickly."""
    pixel_scale = np.diag([-2 / 3600, 2 / 3600])
    old, new = BeamShape(10, 10, 0), BeamShape(60, 60, 0)
    image = np.zeros((256, 256), dtype=np.float32)
    image[128, 0] = 1.0
    convolved = convolve_to_beam(image, old, new, pixel_scale, backend=backend)
    # The same source well inside a wider image, where nothing can wrap
    wide = np.zeros((256, 768), dtype=np.float32)
    wide[128, 256] = 1.0
    expected = convolve_to_beam(wide, old, new, pixel_scale, backend=backend)[
        :, 256:512
    ]
    # Away from the edges, where the kernel lies wholly on the image
    assert np.allclose(convolved[80:176, 80:176], expected[80:176, 80:176], atol=1e-5)
    assert abs(convolved[128, -1]) < 1e-5


@pytest.mark.parametrize("shape", [(100, 120), (700, 760)])
@pytest.mark.parametrize(
    "new", [BeamShape(40, 30, 20), BeamShape(20, 18, 30), BeamShape(10.5, 10.3, 0)]
)
def test_flat_image_stays_flat(
    new: BeamShape,
    shape: tuple[int, int],
    backend: ConvolveBackend,
) -> None:
    """Pixels near the edges and NaNs are divided by the share of their kernel on
    data, so a flat image stays flat, even for a kernel under a pixel wide, and
    where the share is found in tiles (the 20" beam on the larger image)."""
    pixel_scale = np.diag([-2 / 3600, 2 / 3600])
    old = BeamShape(10, 10, 0)
    image = np.ones(shape, dtype=np.float32)
    image[30:50, 40:70] = np.nan
    convolved = convolve_to_beam(image, old, new, pixel_scale, backend=backend)
    area_ratio = (new.bmaj_arcsec * new.bmin_arcsec) / (
        old.bmaj_arcsec * old.bmin_arcsec
    )
    finite = np.isfinite(convolved)
    assert np.all(np.isnan(convolved[35:45, 50:60]))
    assert np.mean(finite) > 0.7
    assert np.allclose(convolved[finite], area_ratio, rtol=1e-5)


def test_convolved_name_never_names_the_image() -> None:
    assert convolved_name("a.beam00.fits").name == "a.beam00.conv.fits"
    assert convolved_name("a.beam00.FITS").name == "a.beam00.conv.FITS"
    assert convolved_name("a.beam00.fit").name == "a.beam00.fit.conv.fits"
    assert (
        convolved_name("cutouts.fits_v2.beam00.fits", "smooth").name
        == "cutouts.fits_v2.beam00.smooth.fits"
    )


def test_convolve_refuses_to_write_over_an_input(tmp_path: Path) -> None:
    """Images matched by a pattern can include ones convolved before, which are never written over."""
    convolve_images([write_beam_image(tmp_path / "a.fits", BeamShape(12, 8, 30))])
    again = sorted(tmp_path.glob("*.fits"))
    assert [path.name for path in again] == ["a.conv.fits", "a.fits"]
    with pytest.raises(FileExistsError, match="also an input"):
        convolve_images(again, overwrite=True)


@needs_convolve_rs
@pytest.mark.parametrize("shape", [(200, 230), (600, 650)])
@pytest.mark.parametrize(
    ("cdelt1_sign", "rotation_deg"), [(-1, 0.0), (1, 0.0), (-1, 25.0)]
)
def test_rust_matches_scipy(
    cdelt1_sign: int, rotation_deg: float, shape: tuple[int, int]
) -> None:
    """The two backends give the same image and NaN mask, edges included, on
    any grid and with or without tiles, and the same common beam to within its
    rounding."""
    wcs = sky_wcs(cdelt1_sign, rotation_deg)
    old, new = BeamShape(12, 8, 30), BeamShape(25, 15, -50)
    image = point_sources(wcs, shape, old).astype(np.float32)
    image += np.random.default_rng(0).normal(0, 1e-3, image.shape).astype(np.float32)
    image[40:90, 20:70] = np.nan
    image[150, 180] = np.nan
    scipy, rust = (
        convolve_to_beam(image, old, new, wcs.pixel_scale_matrix, backend=b)
        for b in BACKENDS
    )
    assert np.array_equal(np.isnan(scipy), np.isnan(rust))
    finite = np.isfinite(scipy)
    assert np.max(np.abs(scipy[finite] - rust[finite])) < 1e-5

    beams: list[BeamShape | None] = [
        BeamShape(12, 8, 30),
        BeamShape(10, 10, 0),
        BeamShape(15, 6, -60),
    ]
    scipy_beam, rust_beam = (common_beam(beams, backend=b) for b in BACKENDS)
    assert rust_beam.bmaj_arcsec == pytest.approx(scipy_beam.bmaj_arcsec, abs=0.11)
    assert rust_beam.bmin_arcsec == pytest.approx(scipy_beam.bmin_arcsec, abs=0.11)
    pa_difference = (rust_beam.bpa_deg - scipy_beam.bpa_deg + 90) % 180 - 90
    assert abs(pa_difference) < 0.5


@needs_convolve_rs
def test_rust_uses_the_clipped_kernel() -> None:
    """A target a hair inside the old beam, as a rounded common beam can be,
    is convolved with the same clipped kernel by both backends."""
    wcs = sky_wcs()
    old = BeamShape(12, 8, 30)
    new = BeamShape(12, 8 - 1e-4, 30)
    image = point_sources(wcs, (64, 64), old)
    scipy, rust = (
        convolve_to_beam(image, old, new, wcs.pixel_scale_matrix, backend=b)
        for b in BACKENDS
    )
    assert np.allclose(scipy, rust, atol=1e-6)


def test_beam_from_covariance_round_trips() -> None:
    for beam in (BeamShape(12, 8, 30), BeamShape(20, 5, -75), BeamShape(9, 9, 0)):
        again = beam_from_covariance(beam_covariance(beam))
        assert again.bmaj_arcsec == pytest.approx(beam.bmaj_arcsec)
        assert again.bmin_arcsec == pytest.approx(beam.bmin_arcsec)
        if beam.bmaj_arcsec != beam.bmin_arcsec:
            assert (again.bpa_deg - beam.bpa_deg + 90) % 180 - 90 == pytest.approx(0)


def test_rust_backend_says_how_to_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing convolve-rs is found before anything is read or written."""
    monkeypatch.setitem(sys.modules, "convolve_rs", None)
    wcs = sky_wcs()
    image = np.zeros((32, 32))
    with pytest.raises(ImportError, match=r"askap-patchwork\[rust\]"):
        convolve_to_beam(
            image,
            BeamShape(10, 10, 0),
            BeamShape(20, 20, 0),
            wcs.pixel_scale_matrix,
            backend="rust",
        )
    path = write_beam_image(tmp_path / "a.fits", BeamShape(12, 8, 30))
    with pytest.raises(ImportError, match="convolve-rs"):
        convolve_cube(
            path, (BeamShape(30, 30, 0),), tmp_path / "a.conv.fits", backend="rust"
        )
    with pytest.raises(ImportError, match="convolve-rs"):
        convolve_images([path], ConvolveOptions(convolve_backend="rust"))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.fits"]
    # Before the headers are read, so an image that is not there is not noticed
    with pytest.raises(ImportError, match="convolve-rs"):
        mosaic(
            [tmp_path / "missing.fits"],
            tmp_path / "field",
            run_options=RunOptions(convolve="natural"),
            convolve_options=ConvolveOptions(convolve_backend="rust"),
        )


def test_unknown_backend_is_refused() -> None:
    wcs = sky_wcs()
    with pytest.raises(ValueError, match="Unknown convolution backend 'Rust'"):
        convolve_to_beam(
            np.zeros((32, 32)),
            BeamShape(10, 10, 0),
            BeamShape(20, 20, 0),
            wcs.pixel_scale_matrix,
            backend="Rust",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="Unknown convolution backend"):
        common_beam(RETRIED_BEAMS, backend="convolve-rs")  # type: ignore[arg-type]


@needs_convolve_rs
def test_check_backend_sizes_the_rust_threads() -> None:
    """The first size given is kept, as convolve-rs makes its threads once in a process."""
    check_backend("scipy", 3)
    assert "RAYON_NUM_THREADS" not in os.environ
    check_backend("rust", 3)
    assert os.environ["RAYON_NUM_THREADS"] == "3"
    check_backend("rust", 5)
    assert os.environ["RAYON_NUM_THREADS"] == "3"


@needs_convolve_rs
def test_rust_takes_beams_with_their_axes_swapped() -> None:
    """A beam whose minor axis is the larger, which convolve-rs refuses, is the same beam with its axes swapped and turned 90 degrees."""
    wcs = sky_wcs()
    old, new = BeamShape(8, 12, -60), BeamShape(25, 30, 40)
    image = point_sources(wcs, (128, 128), BeamShape(12, 8, 30)).astype(np.float32)
    scipy, rust = (
        convolve_to_beam(image, old, new, wcs.pixel_scale_matrix, backend=b)
        for b in BACKENDS
    )
    assert np.array_equal(np.isnan(scipy), np.isnan(rust))
    finite = np.isfinite(scipy)
    assert np.max(np.abs(scipy[finite] - rust[finite])) < 1e-5
    found = common_beam([old, BeamShape(10, 10, 0)], backend="rust")
    assert found.bmaj_arcsec >= 12


@needs_convolve_rs
def test_rust_matches_scipy_for_a_kernel_under_a_pixel() -> None:
    """A kernel under a pixel wide, with a cross term, reaches the Nyquist bins of the transforms, where both backends take the same cosh."""
    pixel_scale = np.diag([-2 / 3600, 2 / 3600])
    old, new = BeamShape(10, 10, 0), BeamShape(10.8, 10.2, 45)
    image = np.random.default_rng(1).normal(size=(64, 64)).astype(np.float32)
    scipy, rust = (
        convolve_to_beam(image, old, new, pixel_scale, backend=b) for b in BACKENDS
    )
    finite = np.isfinite(scipy)
    assert np.array_equal(finite, np.isfinite(rust))
    assert np.max(np.abs(scipy[finite] - rust[finite])) < 1e-5


@pytest.mark.parametrize("shape", [(64, 64), (64, 63), (63, 64)])
def test_taper_takes_the_nyquist_cross_term_once(shape: tuple[int, int]) -> None:
    """The Nyquist bins of even axes take the cosh of the cross term, and the corner bin of two takes it once."""
    difference = np.array([[0.30, 0.18], [0.18, 0.25]])
    taper = _taper(difference, shape, np.float64)
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    cross = 4 * np.pi**2 * difference[0, 1] * fy * fx
    nyquist = np.zeros(taper.shape, dtype=bool)
    if shape[0] % 2 == 0:
        nyquist[shape[0] // 2, :] = True
    if shape[1] % 2 == 0:
        nyquist[:, -1] = True
    expected = np.exp(
        -2 * np.pi**2 * (difference[0, 0] * fx**2 + difference[1, 1] * fy**2)
    ) * np.where(nyquist, np.cosh(cross), np.exp(-cross))
    np.testing.assert_allclose(taper, expected, rtol=1e-12)


def test_tiled_missing_shares_match_the_whole_image() -> None:
    """The share of each kernel on missing data is the same found in tiles as over the whole image, and tiles that are all missing are blank."""
    difference = np.array([[6.0, 1.5], [1.5, 4.0]])
    reach = int(np.ceil(6.1 * np.sqrt(np.max(np.linalg.eigvalsh(difference))))) + 1
    finite = np.ones((700, 650), dtype=bool)
    finite[300:340, 200:260] = False
    finite[500, 100] = False
    finite[:200, 400:] = False
    padded = (
        next_fast_len(700 + reach, real=True),
        next_fast_len(650 + reach, real=True),
    )
    taper = _taper(difference, padded, np.float64)
    shares = []
    all_missing = 0
    for tiled in (False, True):
        share = np.zeros(finite.shape)
        for block, values in _missing_shares(
            finite, True, difference, reach, taper, padded, tiled=tiled
        ):
            all_missing += values is None
            share[block] = 1.0 if values is None else values
        shares.append(share)
    assert all_missing > 0
    np.testing.assert_allclose(shares[1], shares[0], atol=1e-7)


def test_convolution_kernel() -> None:
    """The kernel of two beams, none for the same beam, and a refusal of a beam that does not enclose the other."""
    pixel_scale = np.diag([-2 / 3600, 2 / 3600])
    old, new = BeamShape(12, 8, 30), BeamShape(25, 15, -50)
    kernel = convolution_kernel(old, new, pixel_scale)
    assert kernel is not None
    assert (
        kernel.area_ratio == pytest.approx((25 * 15) / (12 * 8)) == area_ratio(old, new)
    )
    assert kernel.reach == int(np.ceil(6.1 * np.sqrt(np.max(kernel.eigenvalues)))) + 1
    assert not kernel.clipped
    assert convolution_kernel(old, old, pixel_scale) is None
    with pytest.raises(ValueError, match="does not enclose"):
        convolution_kernel(new, old, pixel_scale)


def test_convolved_channel_beams() -> None:
    """Channels are left blank as convolve_cube leaves them."""
    old = (
        BeamShape(10, 10, 0),
        None,
        BeamShape(70, 70, 0),
        BeamShape(12, 10, 0),
        NO_BEAM,
    )
    targets = (BeamShape(20, 20, 0),) * 4 + (BeamShape(20, 20, 0),)
    convolved = convolved_channel_beams(
        old, targets, cutoff_arcsec=60, channels=slice(0, 4)
    )
    assert [beam.is_usable() for beam in convolved] == [True, False, False, True, False]


@pytest.mark.parametrize(
    "region",
    [
        (slice(40, 80), slice(50, 90)),
        (slice(0, 30), slice(50, 90)),
        (slice(90, 128), slice(100, 128)),
        (slice(0, 128), slice(0, 128)),
    ],
    ids=["interior", "edge", "corner", "whole"],
)
@pytest.mark.parametrize("nans", ["none", "near", "beyond"])
def test_keep_is_the_whole_image_cut_down(
    region: tuple[slice, slice], nans: str, backend: ConvolveBackend
) -> None:
    """Convolving an image and keeping a region of it gives that region of the whole result, edges and NaNs nearby included."""
    wcs = sky_wcs()
    old, new = BeamShape(12, 8, 30), BeamShape(30, 25, -20)
    image = point_sources(wcs, (128, 128), old).astype(np.float32)
    image += np.random.default_rng(0).normal(0, 1e-3, image.shape).astype(np.float32)
    rows, cols = region
    if nans == "near":
        # Next to the region, within the kernel's reach
        image[max(rows.start - 6, 0) : rows.start + 2, cols.start : cols.start + 9] = (
            np.nan
        )
    elif nans == "beyond":
        image[5:12, 5:12] = np.nan
    whole = convolve_to_beam(image, old, new, wcs.pixel_scale_matrix, backend=backend)
    kept = convolve_to_beam(
        image, old, new, wcs.pixel_scale_matrix, backend=backend, keep=region
    )
    assert np.array_equal(np.isnan(kept), np.isnan(whole[region]))
    assert np.allclose(kept, whole[region], rtol=1e-6, atol=1e-7, equal_nan=True)


@pytest.mark.parametrize(
    "region",
    [
        (slice(40, 80), slice(50, 90)),
        (slice(0, 30), slice(50, 90)),
        (slice(90, 128), slice(100, 128)),
    ],
    ids=["interior", "edge", "corner"],
)
@pytest.mark.parametrize("rotation_deg", [0.0, 25.0])
def test_read_convolved_is_a_window_of_the_convolved_image(
    tmp_path: Path,
    region: tuple[slice, slice],
    rotation_deg: float,
    backend: ConvolveBackend,
) -> None:
    """A window read convolved is that window of the image convolved whole, on any grid, near its edges and NaNs."""
    old, new = BeamShape(12, 8, 30), BeamShape(30, 25, -20)
    wcs = sky_wcs(rotation_deg=rotation_deg)
    header = wcs.to_header()
    header["NAXIS"], header["NAXIS1"], header["NAXIS2"] = 2, 128, 128
    old.to_header(header)
    image = point_sources(wcs, (128, 128), old).astype(np.float32)
    image[60:66, 30:40] = np.nan
    path = tmp_path / "a.fits"
    fits.writeto(path, image, header)
    info = read_image_info(path)

    planned = {path: image_convolution(info, (new,))}
    convolution = input_convolution(info, planned, (new,), backend)
    assert convolution is not None
    got = read_convolved(path, region, slice(0, 1), convolution)
    whole = convolve_to_beam(
        image, old, new, info.wcs.pixel_scale_matrix, backend=backend
    )
    assert got.shape == (
        1,
        region[0].stop - region[0].start,
        region[1].stop - region[1].start,
    )
    assert np.array_equal(np.isnan(got[0]), np.isnan(whole[region]))
    assert np.allclose(got[0], whole[region], rtol=1e-5, atol=1e-6, equal_nan=True)


def test_read_convolved_blanks_and_copies(tmp_path: Path) -> None:
    """A channel left blank reads as NaN, and one already at its target as it is; an input that changes nowhere needs no convolution."""
    path = write_beam_image(tmp_path / "a.fits", BeamShape(12, 8, 30))
    info = read_image_info(path)
    same = (BeamShape(12, 8, 30),)
    assert input_convolution(info, {path: image_convolution(info, same)}, same) is None
    blank = (NO_BEAM,)
    convolution = input_convolution(info, {path: image_convolution(info, blank)}, blank)
    assert convolution is not None
    assert np.all(
        np.isnan(
            read_convolved(
                path, (slice(10, 20), slice(10, 20)), slice(0, 1), convolution
            )
        )
    )
    with pytest.raises(ValueError, match=r"a\.fits, channel 0: .*does not enclose"):
        image_convolution(info, (BeamShape(10, 8, 30),))


def test_channels_not_mosaicked_do_not_make_an_input_convolve(tmp_path: Path) -> None:
    """A channel outside those mosaicked is left blank but never read, so an input whose mosaicked channels need nothing is not convolved."""
    path = write_beam_image(tmp_path / "a.fits", BeamShape(12, 8, 30))
    info = read_image_info(path)
    beam = BeamShape(12, 8, 30)
    planned = {path: ImageConvolution((beam, NO_BEAM), (0, 0), (0, 0))}
    assert input_convolution(info, planned, (beam, beam), channels=slice(0, 1)) is None
    assert input_convolution(info, planned, (beam, beam)) is not None


def test_read_convolved_copies_the_region_as_it_was_read(tmp_path: Path) -> None:
    """The region before it is convolved, which the noise is compared with."""
    path = write_beam_image(tmp_path / "a.fits", BeamShape(12, 8, 30))
    info = read_image_info(path)
    targets = (BeamShape(25, 15, -50),)
    convolution = input_convolution(
        info, {path: image_convolution(info, targets)}, targets
    )
    assert convolution is not None
    region = (slice(30, 70), slice(0, 50))
    unconvolved = np.empty((1, 40, 50), dtype=np.float32)
    convolved = read_convolved(
        path, region, slice(0, 1), convolution, unconvolved=unconvolved
    )
    assert np.array_equal(unconvolved[0], fits.getdata(path)[0, 0][region])
    assert not np.allclose(convolved, unconvolved)


def test_margin_is_wider_for_a_kernel_that_rings(tmp_path: Path) -> None:
    """A window is read with the kernel's reach, or with a wider margin where the kernel is under about 1.5 pixels of sigma along some axis, and rings."""
    path = write_beam_image(tmp_path / "a.fits", BeamShape(12, 8, 30))
    info = read_image_info(path)
    pixel_scale = info.wcs.pixel_scale_matrix
    wide, narrow = BeamShape(30, 25, -20), BeamShape(12.1, 8.1, 30)
    wide_kernel = convolution_kernel(BeamShape(12, 8, 30), wide, pixel_scale)
    narrow_kernel = convolution_kernel(BeamShape(12, 8, 30), narrow, pixel_scale)
    assert wide_kernel is not None
    assert narrow_kernel is not None
    assert not wide_kernel.rings
    assert narrow_kernel.rings
    assert image_convolution(info, (wide,))[1] == (wide_kernel.reach,)
    assert image_convolution(info, (narrow,))[1] == (CONVOLUTION_MARGIN,)


def test_window_is_faded_where_it_cuts_through_a_source(tmp_path: Path) -> None:
    """A source cut by the edge of what is read does not ring into the region, for a kernel that rings.

    Cut sharply, the source would leave about 1e-4 of its peak in the region.
    """
    old, new = BeamShape(15.5, 12.5, 60), BeamShape(15.7, 13.6, 52.05)
    size = 400
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    wcs.wcs.crval = [150.0, -30.0]
    wcs.wcs.cdelt = [-2.5 / 3600, 2.5 / 3600]
    wcs.wcs.crpix = [201, 201]
    wcs.wcs.set()
    kernel = convolution_kernel(old, new, wcs.pixel_scale_matrix)
    assert kernel is not None
    assert kernel.rings

    to_pixels = np.linalg.inv(wcs.pixel_scale_matrix)
    inverse = np.linalg.inv(to_pixels @ beam_covariance(old) @ to_pixels.T)
    y, x = np.mgrid[:size, :size]

    def source(y0: float, x0: float, flux: float) -> np.ndarray:
        offset = np.stack([x - x0, y - y0])
        return np.asarray(
            flux
            * np.exp(-0.5 * np.einsum("i...,ij,j...->...", offset, inverse, offset))
        )

    region = (slice(180, 260), slice(160, 240))
    # Sources on the top and left edges of what is read, and one in the region
    image = (
        source(180 - CONVOLUTION_MARGIN, 200, 1.0)
        + source(220, 160 - CONVOLUTION_MARGIN, 0.7)
        + source(220, 200, 0.5)
    ).astype(np.float32)
    header = wcs.to_header()
    header["NAXIS"], header["NAXIS1"], header["NAXIS2"] = 2, size, size
    old.to_header(header)
    path = tmp_path / "a.fits"
    fits.writeto(path, image, header)
    info = read_image_info(path)

    convolution = input_convolution(
        info, {path: image_convolution(info, (new,))}, (new,)
    )
    assert convolution is not None
    assert convolution.margins == (CONVOLUTION_MARGIN,)
    assert convolution.reaches == (kernel.reach,)
    got = read_convolved(path, region, slice(0, 1), convolution)[0]
    whole = convolve_to_beam(image, old, new, info.wcs.pixel_scale_matrix)
    assert np.max(np.abs(got - whole[region])) < 2e-6


def test_ringing_windows_blank_and_agree_with_the_whole_image_near_missing_data(
    tmp_path: Path, backend: ConvolveBackend
) -> None:
    """A kernel that rings carries the share of its kernel on missing data far from the image's edges and NaNs. Windows there blank as the whole image does, and agree with it to within how far the whole image moves when it is padded further.

    The kernel has no cross term, so that bound is small. With the cut sides of
    a window taken as missing, the share was 1e-3 off near them.
    """
    old, new = BeamShape(15, 12, 0), BeamShape(15.2, 12.2, 0)
    size = 400
    header = image_header(150.0, -30.0, size=size, cdelt=2.5 / 3600)
    old.to_header(header)
    wcs = celestial_wcs(header)
    kernel = convolution_kernel(old, new, wcs.pixel_scale_matrix)
    assert kernel is not None
    assert kernel.rings
    rng = np.random.default_rng(5)
    to_pixels = np.linalg.inv(wcs.pixel_scale_matrix)
    inverse = np.linalg.inv(to_pixels @ beam_covariance(old) @ to_pixels.T)
    y, x = np.mgrid[:size, :size]
    image = rng.normal(0, 1e-3, (size, size))
    for y0, x0 in rng.uniform(0, size, (80, 2)):
        offset = np.stack([x - x0, y - y0])
        image += rng.uniform(0.01, 1) * np.exp(
            -0.5 * np.einsum("i...,ij,j...->...", offset, inverse, offset)
        )
    image = image.astype(np.float32)
    # A patch inside, and a blank border along one edge, as a convolved image has
    image[150:190, 220:260] = np.nan
    image[:, 395:] = np.nan
    path = tmp_path / "a.fits"
    fits.writeto(path, image[None, None], header)
    info = read_image_info(path)
    convolution = input_convolution(
        info, {path: image_convolution(info, (new,))}, (new,), backend
    )
    assert convolution is not None
    whole = convolve_to_beam(image, old, new, wcs.pixel_scale_matrix, backend=backend)
    peak = np.nanmax(np.abs(whole))
    regions = [
        (slice(0, 50), slice(170, 230)),  # on the top edge
        (slice(5, 60), slice(330, 400)),  # by the blank border, near the corner
        (slice(350, 400), slice(0, 50)),  # a corner
        (slice(140, 200), slice(260, 320)),  # beside the patch
        (slice(160, 230), slice(200, 280)),  # around the patch
        (slice(120, 160), slice(60, 120)),  # inside
    ]
    for region in regions:
        got = read_convolved(path, region, slice(0, 1), convolution)[0]
        expected = whole[region]
        assert np.array_equal(np.isnan(got), np.isnan(expected)), region
        both = np.isfinite(got)
        assert np.max(np.abs(got[both] - expected[both])) < 2e-5 * peak, region
