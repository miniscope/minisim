# Add local neuropil

The {py:class}`~minisim.Neuropil` step is a handful of smooth fields (default σ 40 µm,
often set much wider) with time courses shared across the field: the background under
every cell rises and falls together, so a pipeline sees the same local zero level
everywhere. Real neuropil varies from one neighbourhood to the next. The opt-in
{py:class}`~minisim.LocalNeuropil` step adds that local part, on top of (or instead of)
`Neuropil`:

```python
from minisim import LocalNeuropil

spec = Spec(acquisition=acq, seed=1, steps=[
    PlaceNeurons(), CellActivity(), CellOptics(), Composite(), Neuropil(),
    LocalNeuropil(spatial_sigma_um=30.0, amplitude=0.3, process_ratio=1.0),
])
```

It has two legs, summed:

- **Drift**: an independent, positive, mean-1 slow fluctuation (lognormal OU on
  `temporal_tau_s`) at each point, with mean level `amplitude` (the units of
  `Neuropil.amplitude`). Two pixels `d` apart have time courses correlated as
  `exp(−d²/(2σ²))`, `σ = spatial_sigma_um`. It fades with the population-average
  bleaching, like `Neuropil`.
- **Processes**: each cell's neurites glow with its own emitted calcium (trace ×
  bleaching). The light is `process_ratio` × the cell's collected somatic light (its
  footprint integral), spread as a 2-D Gaussian of σ around the cell, widened in
  quadrature by the cell's core PSF. It is co-active with the cell but is **not** part
  of its footprint: `A_observed` stays somatic, so a pipeline that absorbs this light
  into a footprint is measurably wrong. `process_ratio=0` turns this leg off.

Absent from a spec (the default), nothing changes: no spec hash, cache key, output or
ground-truth field moves.

## Ground truth

The field is stored compactly: `GroundTruth.local_neuropil_nodes` holds node values
`(frame, gy, gx)` on an even grid with spacing `s = σ/√2` px at FOV pixel coordinates
`local_neuropil_node_y` / `local_neuropil_node_x` (the grid reaches 6 s past the FOV).
Pixels are `B_y · nodes[t] · B_xᵀ` with Gaussian basis functions of σ = `s`;
{py:meth}`GroundTruth.local_neuropil(start, stop) <minisim.GroundTruth.local_neuropil>`
renders frames (brain frame, before vessels and the illumination fields, like
`neuropil_spatial`), and `local_neuropil(mean=True)` the time average. A 480 × 752 px,
3,000-frame recording at σ = 30 µm stores about 10 MB of nodes. The field's mean enters
the shot noise of {py:func}`~minisim.matched_filter_snr`, so it lowers `detectable`
like any other background. Streaming matches `simulate()` exactly.

## Calibrating against real Miniscope V3 data

On the Minian demo recording (Miniscope V3, 1 µm per px), the event-triggered raw
light around a cell falls almost linearly, about 3 % of peak per px from 2 to 18 px,
with 11 % of the light within 45 px lying within 8 px and 35 % within 16 px. A single
Gaussian wing cannot make that profile without a flat top. Starting from the
`ca1_miniscope_v3_optics` spec, these trial sims (150 s, static, seed 5) were measured
with the same event-triggered estimator (ground-truth cell centres):

| sim | r = 4 | 8 | 12 | 16 | 20 | slope 2-18 px | light < 8 / < 16 px | cells probed | peak-SNR proxy |
|---|---|---|---|---|---|---|---|---|---|
| real V3 demo | 0.90 | 0.78 | 0.65 | 0.49 | 0.38 | 0.026-0.037 | 0.11 / 0.35 | 83 | |
| no wing (`msv3_static`) | 0.91 | 0.48 | 0.14 | 0.04 | 0.02 | 0.005-0.122 | 0.53 / 0.90 | 202 | 2.77 |
| exponential wing, f = 0.9, rate 0.06; `LocalNeuropil(spatial_sigma_um=16, amplitude=0.3, process_ratio=3)` | 0.95 | 0.81 | 0.65 | 0.51 | 0.37 | 0.019-0.047 | 0.13 / 0.43 | 111 | 0.95 |
| same, f = 0.85, `process_ratio=2` | 0.95 | 0.78 | 0.60 | 0.46 | 0.33 | 0.021-0.057 | 0.15 / 0.46 | 109 | 1.07 |
| same, f = 0.9, rate 0.067, σ = 20 µm | 0.95 | 0.83 | 0.69 | 0.56 | 0.46 | 0.016-0.044 | 0.10 / 0.34 | 88 | 0.88 |
| exponential wing only, f = 1.0, rate 0.078 (λ ≈ 14 µm) | (0.69) | (0.60) | (0.57) | (0.50) | (0.45) | | 0.08 / 0.29 | 36 | 0.36 |

Profiles are fractions of the peak; the peak-SNR proxy is CaLab's `sim_stats.py` (median
over detectable cells), at `photons_per_unit` 1800 except the wing-only row (3000). With
all the light in the wing, a cell's peak falls about 8x, so few cells clear the probe's
event threshold and that row is noisy; its ground-truth footprints alone already follow
the target (0.96, 0.80, 0.63, 0.48, 0.36 at r = 4-20 px).

The probe cannot tell a cell's own scattered light from co-active neuropil, so the
split between `scatter_halo_fraction` and `process_ratio` is a modelling choice. Both
have a price: a wing moves light out of the core (the peak drops), and process light
adds background (more shot noise). Raise `Sensor.photons_per_unit` to bring the peak
SNR back where the sensor's bit depth allows.
