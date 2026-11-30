"""Convolving the inputs on the fly, as the tiles read them, against convolving them into files first."""

from __future__ import annotations

import importlib.util
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from patchwork.convolve import area_ratio
from patchwork.io import BeamShape
from patchwork.logging import logger
from patchwork.mosaic import mosaic
from patchwork.options import (
    ConvolveOptions,
    MosaicOptions,
    PolarisationOptions,
    ResampleOptions,
    RunOptions,
    WeightOptions,
)
from patchwork.plan import group_inputs
from patchwork.weights import measure_weights

from .test_cube import (
    BEAM_CENTRES,
    FREQUENCIES,
    add_leakage,
    cube_options_for_test,
    write_beam_cubes,
    write_leaky_holography_cube,
)
from .test_fused import assert_same_mosaic, holography_options, read

if TYPE_CHECKING:
    from pathlib import Path

    from patchwork.convolve import ConvolveBackend
    from patchwork.plan import MosaicNames

has_numba = importlib.util.find_spec("numba") is not None
needs_numba = pytest.mark.skipif(not has_numba, reason="numba is not installed")
needs_convolve_rs = pytest.mark.skipif(
    importlib.util.find_spec("convolve_rs") is None, reason="needs convolve-rs"
)
TARGET = ConvolveOptions(target_beam=(90, 90, 0))
"""A target well wider than a pixel of the images ``make_image`` makes"""
TILE_BACKENDS = [
    "numpy",
    pytest.param("numba", marks=needs_numba),
    pytest.param("fused", marks=needs_numba),
]


def both_ways(
    images: list[Path],
    tmp_path: Path,
    options: MosaicOptions,
    run_options: RunOptions,
    convolve_options: ConvolveOptions,
    **kwargs: object,
) -> tuple[MosaicNames, MosaicNames]:
    """The mosaic made on the fly, and the one made from convolved files, which leave nothing behind."""
    on_the_fly = mosaic(
        images,
        tmp_path / "fly",
        options,
        run_options.with_options(convolve_on_the_fly=True),  # type: ignore[arg-type]
        convolve_options,
        **kwargs,  # type: ignore[arg-type]
    )
    assert not list(tmp_path.rglob("*.conv*.fits"))
    from_files = mosaic(
        images,
        tmp_path / "files",
        options,
        run_options,
        convolve_options,
        **kwargs,  # type: ignore[arg-type]
    )
    assert not list(tmp_path.rglob("*.conv*.fits"))
    return on_the_fly, from_files


@pytest.mark.parametrize("tile_backend", TILE_BACKENDS)
def test_images_match_the_convolved_files(
    noisy_images: list[Path],
    tmp_path: Path,
    tile_backend: str,
    backend: ConvolveBackend,
) -> None:
    """Images with a patch of blank pixels, convolved to a beam well wider than a pixel."""
    options = MosaicOptions(
        resample=ResampleOptions(backend=tile_backend, tile_size=64),  # type: ignore[arg-type]
        weight=WeightOptions(image_weight="none"),
    )
    got, expected = both_ways(
        noisy_images,
        tmp_path,
        options,
        RunOptions(convolve="total"),
        ConvolveOptions(target_beam=(90, 90, 0), convolve_backend=backend),
    )
    assert_same_mosaic(got, expected)
    assert np.isfinite(read(got.images[0])).any()


def assert_close(got: MosaicNames, expected: MosaicNames, tolerance: float) -> None:
    """Two mosaics agree to ``tolerance`` of their largest value, with the same pixels blank."""
    paths = zip(
        (*got.images, *got.weights, *got.noises),
        (*expected.images, *expected.weights, *expected.noises),
        strict=True,
    )
    for got_path, expected_path in paths:
        got_data, expected_data = read(got_path), read(expected_path)
        both = np.isfinite(got_data) & np.isfinite(expected_data)
        differ = int(np.sum(np.isfinite(got_data) != np.isfinite(expected_data)))
        scale = np.nanmax(np.abs(expected_data))
        worst = float(np.max(np.abs(got_data[both] - expected_data[both])) / scale)
        assert differ == 0, got_path.name
        assert worst < tolerance, f"{got_path.name}: {worst:.2g}"


def coarse_cubes(tmp_path: Path) -> list[Path]:
    """Two beams of I, Q and U cubes, whose beams differ from channel to channel and cube to cube.

    The first has a channel whose beam is above a cutoff of 60", and Q beams of
    its own; the second has a blank channel.
    """
    first = write_beam_cubes(
        tmp_path,
        "beam00",
        BEAM_CENTRES[0],
        size=100,
        beams=(
            *(BeamShape(40 + 5 * channel, 36, 0) for channel in range(4)),
            BeamShape(100, 100, 0),
        ),
        stokes_beams={
            "q": (
                *(BeamShape(42 + 5 * channel, 38, 10) for channel in range(4)),
                BeamShape(100, 100, 0),
            )
        },
    )
    second = write_beam_cubes(
        tmp_path, "beam01", BEAM_CENTRES[1], size=100, blank_channel=2
    )
    return [*first.values(), *second.values()]


@pytest.mark.parametrize("mode", ["natural", "total"])
@pytest.mark.parametrize("tile_backend", TILE_BACKENDS)
def test_cubes_match_the_convolved_files(
    tmp_path: Path, tile_backend: str, mode: str, backend: ConvolveBackend
) -> None:
    """Cubes whose beams differ by channel and by cube, with a blank channel and one above the cutoff."""
    options = cube_options_for_test(
        resample=ResampleOptions(backend=tile_backend, tile_size=32, tile_threads=3)  # type: ignore[arg-type]
    )
    got, expected = both_ways(
        coarse_cubes(tmp_path),
        tmp_path,
        options,
        RunOptions(convolve=mode),  # type: ignore[arg-type]
        ConvolveOptions(beam_cutoff_arcsec=60, convolve_backend=backend),
    )
    assert_close(got, expected, 1e-5)


def test_some_channels(tmp_path: Path) -> None:
    """Channels outside those mosaicked, and tasks of two channels."""
    got, expected = both_ways(
        coarse_cubes(tmp_path),
        tmp_path,
        cube_options_for_test(),
        RunOptions(convolve="natural", channels=(1, 3), channel_chunk=2),
        ConvolveOptions(beam_cutoff_arcsec=60),
    )
    assert_close(got, expected, 1e-5)


@pytest.mark.parametrize(
    ("output_format", "fits_writer"), [("fits", "workers"), ("zarr", "driver")]
)
def test_writers(
    tmp_path: Path,
    output_format: str,
    fits_writer: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The workers' strips of rows, which warn that they convolve much they throw away, and zarr chunks."""
    got, expected = both_ways(
        coarse_cubes(tmp_path),
        tmp_path,
        cube_options_for_test(resample=ResampleOptions(tile_size=16)),
        RunOptions(
            convolve="natural",
            channel_chunk=2,
            output_format=output_format,  # type: ignore[arg-type]
            fits_writer=fits_writer,  # type: ignore[arg-type]
        ),
        ConvolveOptions(beam_cutoff_arcsec=60),
    )
    assert_close(got, expected, 1e-5)
    assert ("Each strip of" in caplog.text) == (fits_writer == "workers")


@pytest.mark.parametrize("tile_backend", TILE_BACKENDS)
@pytest.mark.parametrize("separate_stokes_i", [False, True])
def test_leakage_is_removed_with_convolved_stokes_i(
    tmp_path: Path, tile_backend: str, separate_stokes_i: bool
) -> None:
    """The Stokes I whose leakage is removed is convolved too, whether it is mosaicked or only read."""
    holography = write_leaky_holography_cube(tmp_path / "holo.fits")
    beams = [
        write_beam_cubes(
            tmp_path,
            f"leaky.beam{index:02d}",
            centre,
            size=100,
            beams=tuple(
                BeamShape(40 + 5 * channel + index, 36, 0)
                for channel in range(len(FREQUENCIES))
            ),
        )
        for index, centre in enumerate(BEAM_CENTRES[:2])
    ]
    for index, beam in enumerate(beams):
        add_leakage(beam, index, 0.4, 0.03 - 0.02j)
    options = holography_options(
        holography,
        polarisation=PolarisationOptions(input_frame="crval", remove_leakage=True),
        resample=ResampleOptions(backend=tile_backend, tile_threads=3),  # type: ignore[arg-type]
    )
    kwargs: dict[str, Any] = {}
    images = [path for beam in beams for path in beam.values()]
    if separate_stokes_i:
        images = [path for beam in beams for key, path in beam.items() if key != "i"]
        kwargs["stokes_i_images"] = [beam["i"] for beam in beams]
    got, expected = both_ways(
        images,
        tmp_path,
        options,
        RunOptions(convolve="natural"),
        ConvolveOptions(),
        **kwargs,
    )
    assert_close(got, expected, 1e-5)


def test_in_processes(noisy_images: list[Path], tmp_path: Path) -> None:
    """The plan sent to each process tells it how to convolve its inputs."""
    got, expected = both_ways(
        noisy_images,
        tmp_path,
        MosaicOptions(weight=WeightOptions(image_weight="none")),
        RunOptions(convolve="total"),
        TARGET,
        processes=True,
        max_workers=2,
    )
    assert_same_mosaic(got, expected)


@pytest.mark.parametrize("mode", ["mad", "local_mad"])
def test_noise_is_measured_as_the_convolved_files_measure_it(
    noisy_images: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    backend: ConvolveBackend,
    mode: str,
) -> None:
    """Each image's weight on the fly is that of its noise as convolved, as the file pass measures it on the convolved file.

    These images are small enough to be one window, and the files are measured
    on every row, so both measure the same pixels. Their noise is white, so the
    ratio of the beams' areas would be far off.
    """
    given: list[list[tuple[float, ...]]] = []

    def recorded(infos: Any, weights: Any, *args: Any) -> Any:
        given.append([weight.values for weight in weights])
        return group_inputs(infos, weights, *args)

    monkeypatch.setattr("patchwork.mosaic.group_inputs", recorded)
    with caplog.at_level(logging.INFO, logger=logger.name):
        both_ways(
            noisy_images,
            tmp_path,
            MosaicOptions(weight=WeightOptions(image_weight=mode, weight_stride=1)),  # type: ignore[arg-type]
            RunOptions(convolve="total"),
            ConvolveOptions(target_beam=(90, 90, 0), convolve_backend=backend),
        )
    # Each mosaic first groups its images with placeholder weights, to check them
    on_the_fly, from_files = given[1::2]
    # The noise windows are convolved with scipy whatever the backend, and the
    # backends' images differ by about 2e-7 of their peak: 2e-4 of the noise
    # of these images, whose sources are 1000 times it
    assert on_the_fly == [pytest.approx(values, rel=3e-4) for values in from_files]
    ratio = area_ratio(BeamShape(36, 36, 0), BeamShape(90, 90, 0))
    native = measure_weights(noisy_images, mode="mad", stride=1)
    for scaled, measured in zip(native, from_files, strict=True):
        assert abs(scaled[0] / ratio / measured[0] - 1) > 0.5
    rises = [
        record.message
        for record in caplog.records
        if "raised the variance of its noise" in record.message
    ]
    assert len(rises) == len(noisy_images)


def test_errors_come_before_any_work(noisy_images: list[Path], tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="never writes"):
        mosaic(
            noisy_images,
            tmp_path / "bad",
            run_options=RunOptions(
                convolve="total", convolve_on_the_fly=True, keep_convolved=True
            ),
            convolve_options=TARGET,
        )
    with pytest.raises(ValueError, match=r"a\.fits, channel 0: .* does not enclose"):
        mosaic(
            noisy_images,
            tmp_path / "bad",
            run_options=RunOptions(convolve="total", convolve_on_the_fly=True),
            convolve_options=ConvolveOptions(target_beam=(20, 20, 0)),
        )
    assert not list(tmp_path.glob("bad*"))


def test_nothing_to_keep_without_convolving(
    noisy_images: list[Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """keep_convolved with convolve_on_the_fly is refused only where there is something convolved not to keep."""
    with caplog.at_level(logging.WARNING, logger=logger.name):
        mosaic(
            noisy_images,
            tmp_path / "plain",
            MosaicOptions(weight=WeightOptions(image_weight="none")),
            RunOptions(convolve="none", convolve_on_the_fly=True, keep_convolved=True),
        )
    assert "convolve_on_the_fly does nothing" in caplog.text


def _rayon_threads_at_first_convolution(images: list[Path], output: Path) -> str | None:
    """``RAYON_NUM_THREADS`` when convolve-rs first convolves in a fresh process, which is when it builds its pool of threads from it, in an on-the-fly mosaic."""
    from patchwork import convolve  # noqa: PLC0415

    real = convolve.convolve_rs()
    seen: list[str | None] = []

    class Recording:
        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

        def smooth(self, *args: Any, **kwargs: Any) -> Any:
            if not seen:
                seen.append(os.environ.get("RAYON_NUM_THREADS"))
            return real.smooth(*args, **kwargs)

    convolve.convolve_rs = Recording  # type: ignore[assignment]
    mosaic(
        images,
        output,
        MosaicOptions(
            resample=ResampleOptions(backend="fused", tile_threads=4),
            weight=WeightOptions(image_weight="none"),
        ),
        RunOptions(convolve="total", convolve_on_the_fly=True),
        TARGET.model_copy(update={"convolve_backend": "rust"}),
    )
    return seen[0] if seen else None


@needs_convolve_rs
@needs_numba
def test_rust_threads_are_the_readers(noisy_images: list[Path], tmp_path: Path) -> None:
    """convolve-rs is given the threads that read the inputs, half of the fused backend's when it convolves.

    Its pool is built when it first convolves in a process, from
    ``RAYON_NUM_THREADS``, so that is read in a fresh process, as it first
    convolves there.
    """
    got, expected = both_ways(
        noisy_images,
        tmp_path,
        MosaicOptions(
            resample=ResampleOptions(backend="fused", tile_threads=4),
            weight=WeightOptions(image_weight="none"),
        ),
        RunOptions(convolve="total"),
        TARGET.model_copy(update={"convolve_backend": "rust"}),
    )
    assert_same_mosaic(got, expected)
    with ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        threads = pool.submit(
            _rayon_threads_at_first_convolution, noisy_images, tmp_path / "fresh"
        ).result()
    assert threads == "2"
