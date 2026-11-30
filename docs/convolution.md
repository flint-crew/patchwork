# Convolution to a common beam

Images made with different restoring beams can be convolved to one beam before
they are mosaicked, so that every source in the mosaic has the same shape
(`patchwork.convolve`).

## The common beam

`patchwork.convolve.common_beam` finds the smallest beam that encloses every
input beam with `radio_beam.Beams.common_beam`, retrying with a smaller
tolerance if the search fails, as racs-tools does. Missing, zero and NaN beams
are left out, as are beams whose major axis is larger than `beam_cutoff_arcsec`.
The axes are rounded up to 0.1 arcsec and the position angle up to 0.01 degrees.
`circularise` makes the beam circular, and `target_beam` gives a beam to
convolve to instead.

## The convolution

`patchwork.convolve.convolve_to_beam` is a port of the racs-tools `robust`
convolution. The image is transformed, multiplied by the ratio of the Fourier
transforms of the new and old beams, and transformed back, so no kernel image is
made. As both beams are Gaussian their ratio is

```
exp(-2 π² kᵀ (C_new - C_old) k)
```

where `C` is the covariance of a beam and `k` the spatial frequency. The
covariances are converted to pixels with the pixel scale matrix of the image, so
any pixel orientation, including a rotated grid, is handled. The convolved image
is multiplied by the ratio of the beam areas, keeping it in Jy/beam.

The new beam must enclose the old one. A new beam that is smaller than the old
one by no more than rounding error, as a common beam can be, is accepted; a
larger shortfall is an error.

The sky beyond the image's edges, and under its NaN or infinite pixels, is
missing, and both are treated the same way:

- The image is padded with zeros out to where the kernel holds under 1e-8 of its
  weight (6.1 standard deviations), rounded up to a size the FFT handles
  efficiently. So the convolution is linear: flux spread past one edge does not
  wrap around onto the opposite edge. A kernel that rings (see convolving on the
  fly, below) reaches further, so the image is first given a border of 64
  missing pixels on every side, with either backend.
- A mask of the missing pixels, padding included, is convolved the same way,
  giving the share of each pixel's kernel that fell on missing data. Each pixel
  is divided by the share that fell on data, so a flat image stays flat up to
  its edges and its NaNs. The share is found only near missing data, in small
  tiles, unless the kernel is under about 1.5 pixels wide, so an image with no
  NaNs costs little more than its own transforms.
- A pixel with more than half of its kernel on missing data is blanked. This
  includes the corners of every image, which have about three quarters of their
  kernel beyond it.
- The image's own NaN and infinite pixels stay blank, however little of their
  kernel is missing.

This is how convolve-rs 3 and racs-tools 5 convolve, except that they fill
isolated missing pixels from their neighbours.

With `--convolve-backend rust` (`ConvolveOptions.convolve_backend`), the
convolution and the common beam are found with
[convolve-rs](https://github.com/AlecThomson/convolve-rs) instead, which is
several times faster on large images. It is installed with
`pip install askap-patchwork[rust]`. The default is `scipy`. The two give the
same images to within rounding, but the common beams they find can differ by a
step of the rounding below.

convolve-rs convolves each image with several threads, from one pool in each
process. patchwork sizes that pool from `tile_threads`, times the tasks that run
at once in the process (patchwork's own threads, or a dask worker's), when it
first convolves there. Set `RAYON_NUM_THREADS` to size it yourself.

An image whose beam is larger than `beam_cutoff_arcsec` is blanked and given a
zero beam, as racs-tools does.

Each convolved image is written next to its input, with `.conv` (or `--suffix`)
inserted before a final `.fits`, or added with `.fits` to any other name. An
output is never written over an input, even with `--overwrite`: images matched
by a pattern such as `beam*.fits` after an earlier run include its convolved
images, and convolving those again is refused before any work is done.

```bash
patchwork convolve beam*.fits
patchwork convolve beam*.fits --target-beam 30 30 0 --suffix 30arcsec
```

To convolve and mosaic in one step, give `--convolve natural` (or `total`) to
`patchwork mosaic`, or to `patchwork-pipeline` on a dask cluster. The convolved
inputs are removed once the mosaic is made, unless `--keep-convolved`.

```bash
patchwork mosaic beam*.fits --convolve natural --output-base field
```

## Convolving on the fly

By default every input is first convolved into a file beside it, which the tiles
then read. These files are as large as the inputs: for a full cube mosaic,
terabytes written and read back. With `--convolve-on-the-fly`
(`RunOptions.convolve_on_the_fly`) nothing is written. Each tile reads the
window of each input it needs, with a margin around it, convolves each channel
of that, and keeps the window.

```bash
patchwork mosaic beam*.fits --convolve natural --convolve-on-the-fly --output-base field
```

- **The margin** is the kernel's reach (6.1 of its sigma). A pixel of the window
  is then far enough from every side of what was read, but the image's own
  edges, that its kernel does not reach beyond. So the window is as the
  convolved file would have it, to float32 round-off.
- **A kernel that rings** is read with a margin of 64 pixels instead. A kernel
  under about 1.5 pixels of sigma along some axis is cut off at the highest
  frequency the pixels hold while it is still large there, so its tails fall
  slowly, as about one over the distance. A kernel this narrow is one whose beam
  convolved to is only a little wider than the input's. In `natural` mode the
  common beam only just encloses beams that are much alike, so nearly every
  input's kernel rings: 35 of 36 ASKAP-like beams of 15" by 12" at 2.5" pixels,
  and all 36 beams of a RACS field convolved to 0.2" above their common beam. A
  target well above the beams, such as 30" by 20" for beams of 25" by 11",
  avoids it. The edges of a window cut through the sky, and those tails would
  carry a sharp cut into the window. So over the outer half of the margin beyond
  the kernel's reach of the pixels kept, the window is faded smoothly to nothing
  at each edge that cuts through the sky, which leaves the tails almost nothing
  to carry. The inner half is left as it is, so that a sharp edge of NaNs there
  reaches the pixels kept as it does in the whole image.

  The same tails carry the share of a pixel's kernel that falls on missing data
  far from the image's edges and NaNs. So near them a window is set as the whole
  image would have the kernel meet it: an axis it spans is padded as the whole
  image is, and the fade counts as that much missing data, so that it divides
  out where it reaches. Blanking then matches the convolved file. convolve-rs
  takes every edge of what it is given as missing, so such a window is convolved
  with scipy.

  Such a kernel is still large at the highest frequency the pixels hold, so a
  convolution with it depends a little on the size of its transform, and its
  tails reach a little beyond any margin. On ASKAP-like images with 500 sources,
  25 NaN patches and a blank edge, the worst difference from the convolved file
  over windows covering the image was 8e-6 to 1.5e-4 of the brightest source,
  depending on the kernel, with blanking the same, while the whole image itself
  moved by 1e-6 to 8e-5 with a border 300 pixels wider. A margin of 128 pixels
  brought the windows to 2e-6 to 9e-5. Cut sharply, without the fade, windows
  were up to 25 times further off.

- **Blanking** follows the same rules as the convolved files: the channels left
  blank (above `--beam-cutoff-arcsec`, with no beam, or outside `--channels`),
  and the pixels blanked near the edges and NaNs. A target that does not enclose
  an input's beam is refused before any work.
- **The backend** is the one `--convolve-backend` chooses. Away from the image's
  edges and NaNs, a window costs scipy one FFT each way: the share of missing
  data is found only where it reaches the window. convolve-rs also corrects the
  window's own edges, which are then thrown away. On one thread convolve-rs
  takes about twice as long as scipy for a tile-sized window, and gains its
  speed from its own threads, which are sized to the tile's reading threads (see
  [performance](performance.md)).
- **The noise** of each input is measured on a grid of 4 by 4 windows of 512
  pixels square (`noise_grid`, `noise_window`), spread evenly over it and
  convolved as the tiles convolve them
  (`patchwork.weights.measure_convolved_weights`), with the statistic
  `image_weight` chooses. With `local_mad` each window is split into boxes sized
  for the beam convolved to, and is at least two boxes wide (see
  [mosaicking](mosaicking.md)). Of an image of 7000² pixels, about a tenth is
  convolved twice. The windows are convolved with scipy whatever the backend,
  each in the thread that measures it, as convolve-rs gains its speed from a
  pool of threads sized for the tiles. Their images agree to rounding, and the
  noise measured on them to about 1e-4.

  The noise cannot be found from the beams alone. Noise that is white noise
  convolved with an image's beam rises in variance by the ratio of the beams'
  areas, `(bmaj x bmin)_target / (bmaj x bmin)_input`, when the image is
  convolved. Interferometric noise is not made that way: it is correlated as the
  Fourier transform of the squared weights of the visibilities, about as the
  dirty beam is and often less far, with negative sidelobes, and not as the
  restoring beam convolved with itself. Convolving an image to a common beam
  afterwards makes its noise correlated like that beam only where the kernel is
  wide. On ASKAP images already convolved to one common beam, the ratio of the
  areas overstated the rise in variance by about a factor of two, by a different
  amount for each beam, so it would have weighted the beams wrongly relative to
  each other too.

  The log gives, for each input, how far convolving raised the variance of its
  noise, measured on the same pixels before and after, beside how far it raised
  the area of the beam. Weights from `--weights` logs or images are used as
  given, as they are when the inputs are convolved into files.

Convolving into files stays the default. It gives the convolved inputs to look
at (`--keep-convolved`), and measures the noise of each convolved input on every
`weight_stride`th row of the whole of it, against which the windows can be
checked.
