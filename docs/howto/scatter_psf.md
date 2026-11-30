# Add a heavy-tailed scatter halo

By default a cell's image is its planted shape blurred by **one Gaussian**
(diffraction, defocus and scatter added in quadrature). Real 1-photon footprints have
a long tail that a single Gaussian cannot make: multiply-scattered light is
re-collected from a broad neighbourhood, so a Miniscope V4 CA1 cell sits on a roughly
1 % plateau out to ~50 px. The opt-in **scatter halo** adds that tail:

```
PSF = (1 − f) · Gaussian(σ_core) + f · Gaussian(σ_halo)
```

```python
from minisim import Tissue, presets

region = presets.ca1().model_copy(
    update={"tissue": Tissue(scatter_halo_fraction=0.45, scatter_halo_blur_per_um=0.37)}
)
spec = presets.build_spec(presets.miniscope_v4(), region)
```

Both fields live on {py:class}`~minisim.Tissue`:

- `scatter_halo_fraction` (`f`, default `0.0` = off). With `0` every output, spec hash
  and cache key is bit-identical to a build without the feature.
- `scatter_halo_blur_per_um` (default `0.37`, µm of σ per µm of depth). The wing is the
  core image further broadened by diffuse scatter, so
  `σ_halo = hypot(σ_core, scatter_halo_blur_per_um · z)`. It scales linearly with depth
  like the core's `scatter_blur_per_um`, but several times faster: diffuse photons
  random-walk on the *transport* length, not the ballistic MFP. It is ignored while
  `f = 0`.

## Energy accounting

The halo is **redistributed from the core**, not added on top. Both Gaussians are
sum-normalized, so a cell's footprint integral is `gain · Σ planted` for every `f`;
`attenuation(z)` already describes the light the objective *collects*, which includes
the recollected diffuse light. The price is a lower core: the peak-brightness scalar
(`optical_brightness`, a diagnostic) becomes
`attenuation · collection · [(1−f)·σ₀²/σ_core² + f·σ₀²/σ_halo²]`, i.e. it falls by
about `1 − f`. `detectable` uses the whole realized footprint, halo included
({py:func}`~minisim.matched_filter_snr`), so the wing lowers it less than it lowers
the peak. `in_focus` stays the geometric depth-of-field test. Light past the
canvas edge is lost for the halo exactly as for the core.

## Ground truth

`GroundTruth.observed_halo_sigma_px` and `observed_halo_fraction` (per cell, `None`
when `f = 0`) join `observed_sigma_px` / `observed_gain`, so
`GroundTruth.A_observed` reproduces the full footprint. Observed footprints are still
regenerated on demand; the halo kernel is truncated at 4σ and applied as two small
matrix products, so rendering costs about 1.1× the single-Gaussian path
(256 px, 300 frames) and memory is unchanged. Streaming
({py:func}`~minisim.simulate_video`, {py:func}`~minisim.write_miniscope_daq`) matches
{py:func}`~minisim.simulate` exactly.

## Choosing `f`

Part of a measured tail may be co-activation rather than optics, so `f` is uncertain
(between 0 and ~0.45 for the V4 CA1 data we calibrated against). For a V4 + CA1 cell at
the preset depth (150 µm, 1.655 µm/px) the radial profile relative to peak is:

| radius (px) | 5 | 10 | 15 | 20 | 30 | 40 |
|---|---|---|---|---|---|---|
| real V4 CA1 | 0.54 | 0.14 | 0.02 | 0.003 | 0.012 | 0.010 |
| `f=0.45`, rate 0.37 (σ_halo ≈ 34 px) | 0.571 | 0.122 | 0.022 | 0.014 | 0.011 | 0.008 |
| `f=0.30`, rate 0.29 | 0.570 | 0.120 | 0.019 | 0.010 | 0.007 | 0.004 |
| `f=0.15`, rate 0.27 | 0.567 | 0.114 | 0.013 | 0.005 | 0.003 | 0.002 |
| no halo (default) | 0.564 | 0.109 | 0.007 | 0.0001 | 0 | 0 |

A Gaussian wing is monotonic, so it cannot reproduce the dip at 20 px followed by a
rise to the plateau; that feature is more likely co-activation or segmentation.

## An exponential wing

A Gaussian wing has a flat top: the light near the cell barely falls before the wing's
shoulder. On real Miniscope V3 data the light that co-varies with a cell falls about
linearly from its centre out to ~20 µm, with no soma shoulder; even with 97 % of the
light in a Gaussian wing the soma still stands as a step on it. Set
`scatter_halo_profile="exponential"` to make the wing the core image convolved with a
2-D `exp(−r/λ)`, a cusped kernel with a long tail:

```
PSF = (1 − f) · Gaussian(σ_core) + f · Gaussian(σ_core) ⊛ E_λ,   E_λ(r) ∝ exp(−r/λ)
λ = scatter_halo_blur_per_um · z
```

```python
tissue = Tissue(
    scatter_halo_fraction=1.0,
    scatter_halo_blur_per_um=0.078,   # λ ≈ 14 µm at 180 µm depth
    scatter_halo_profile="exponential",
)
```

- `scatter_halo_profile` is `"gaussian"` (default, the two-Gaussian PSF above) or
  `"exponential"`. Left at its default it is not serialized, so every existing spec
  hash, cache key and output is unchanged.
- With `"exponential"`, `scatter_halo_blur_per_um` is the decay length per µm of depth,
  not a σ; values that fit real data are several times smaller than the Gaussian
  default (`0.37`). A point source's wing puts `1 − (1 + R/λ)·e^{−R/λ}` of its light
  within radius `R`.
- Energy is accounted exactly as for the Gaussian wing: the kernel is cut at 8 λ
  (which holds < 0.3 % of its light) and renormalized, so the footprint integral stays
  `gain · Σ planted`; `optical_brightness` uses the closed-form peak of
  `Gaussian(σ_core) ⊛ E_λ`. At the surface (`z = 0`) the wing is the core.
- Ground truth stores `GroundTruth.observed_halo_length_px` (λ per cell, px) in place of
  `observed_halo_sigma_px`, so `A_observed` reproduces the footprint;
  `degrade_footprint(..., halo_fraction=f, halo_length_px=λ)` renders one footprint.
  The kernel is not separable and is applied by FFT convolution per cell; streaming
  matches `simulate()` exactly.

How much of the light around a real cell is its own scattered light, and how much is
co-active neuropil, cannot be told from the movie alone. The
{doc}`local neuropil <local_neuropil>` step models the second part, so the two can be
calibrated together; that page also shows a V3 calibration that uses both.
