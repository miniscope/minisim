"""The exponential scatter wing: ``(1-f)·G(σ_core) + f·G(σ_core) ⊛ exp(−r/λ)``.

The default profile (``Tissue.scatter_halo_profile = "gaussian"``) must change nothing;
with ``"exponential"`` the observed footprint must follow the analytic wing, conserve
the footprint integral, scale with depth, keep the peak-brightness scalar consistent
with the rendered peak, and stream bit-for-bit like the Gaussian halo.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from minisim import (
    Acquisition,
    CellActivity,
    CellOptics,
    Composite,
    ImageSensor,
    Optics,
    PlaceNeurons,
    Sensor,
    Spec,
    Tissue,
    simulate,
)
from minisim.footprint import _EXP_TRUNCATE, Footprint, degrade_footprint
from minisim.video import _iter_count_frames


def _delta(n: int, y: int, x: int) -> Footprint:
    d = np.zeros((n, n))
    d[y, x] = 1.0
    return Footprint.from_dense(d)


def _radial(img: np.ndarray, c: int, rmax: int) -> np.ndarray:
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    r = np.hypot(yy - c, xx - c)
    return np.array([img[(r >= k) & (r < k + 1)].mean() for k in range(rmax)])


EXP = Tissue(
    scatter_halo_fraction=0.6,
    scatter_halo_blur_per_um=0.1,
    scatter_halo_profile="exponential",
)


# --- spec: the default profile is invisible ----------------------------------------


def test_default_profile_is_not_serialized():
    assert "scatter_halo_profile" not in Tissue().model_dump()
    assert "scatter_halo_profile" not in Tissue(scatter_halo_fraction=0.3).model_dump()
    assert (
        Tissue(scatter_halo_fraction=0.3).model_dump_json()
        == Tissue(
            scatter_halo_fraction=0.3, scatter_halo_profile="gaussian"
        ).model_dump_json()
    )


def test_exponential_profile_changes_cache_key_and_round_trips():
    gauss = _spec(Tissue(scatter_halo_fraction=0.6, scatter_halo_blur_per_um=0.1))
    exp = _spec(EXP)
    assert exp.model_dump()["acquisition"]["tissue"]["scatter_halo_profile"] == (
        "exponential"
    )
    assert exp.cache_key() != gauss.cache_key()
    assert Spec.model_validate_json(exp.model_dump_json()) == exp


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError):
        Tissue(scatter_halo_profile="lorentzian")  # type: ignore[arg-type]


# --- degrade_footprint -------------------------------------------------------------


def test_exponential_wing_matches_analytic_profile_and_conserves_integral():
    n, c = 301, 150
    lam, f, gain = 12.0, 0.8, 1.7
    fp = degrade_footprint(
        _delta(n, c, c), 0.3, gain, halo_fraction=f, halo_length_px=lam
    )
    assert float(fp.patch.astype(float).sum()) == pytest.approx(gain, rel=1e-5)
    out = fp.to_dense(dtype=float)
    # Far from the (sub-pixel) core the image is the wing alone: f·gain·E_λ.
    k = np.arange(-c, c + 1)
    r = np.hypot(k[:, None], k[None, :])
    e = np.where(r <= _EXP_TRUNCATE * lam, np.exp(-r / lam), 0.0)
    e /= e.sum()
    ring = (r >= 3) & (r <= 5 * lam)
    np.testing.assert_allclose(out[ring], f * gain * e[ring], rtol=1e-4, atol=1e-12)
    # exponential decay: the log-profile is a straight line of slope -1/λ
    prof = _radial(out, c, 60)
    slope = np.polyfit(np.arange(10, 60) + 0.5, np.log(prof[10:60]), 1)[0]
    assert slope == pytest.approx(-1.0 / lam, rel=0.03)
    # truncated at 8λ, nothing beyond
    assert out[r > _EXP_TRUNCATE * lam + 1].max() < 1e-9 * out.max()


def test_exponential_wing_of_a_soma_has_no_flat_top():
    """The reason the profile exists: a soma's light falls about linearly outside it."""
    n, c = 241, 120
    yy, xx = np.mgrid[:n, :n]
    disk = (np.hypot(yy - c, xx - c) <= 8.0).astype(float)
    fp = Footprint.from_dense(disk)
    exp = degrade_footprint(fp, 2.0, 1.0, halo_fraction=1.0, halo_length_px=14.0)
    gau = degrade_footprint(fp, 2.0, 1.0, 15.0, 0.97)
    pe = _radial(exp.to_dense(dtype=float), c, 30)
    pg = _radial(gau.to_dense(dtype=float), c, 30)
    pe, pg = pe / pe[:3].mean(), pg / pg[:3].mean()
    assert pe[4] < pg[4]  # the cusp: lower at r = 4 than the flat-topped Gaussian
    slopes = -np.diff(pe)[2:18]
    assert slopes.min() > 0.015 and slopes.max() < 0.05  # about linear from 2 to 18 px


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_zero_length_wing_is_the_core(fraction):
    rng = np.random.default_rng(1)
    planted = np.zeros((60, 60))
    planted[20:30, 25:33] = rng.random((10, 8))
    fp = Footprint.from_dense(planted)
    base = degrade_footprint(fp, 2.5, 0.9)
    out = degrade_footprint(fp, 2.5, 0.9, halo_fraction=fraction, halo_length_px=0.0)
    assert out.offset == base.offset
    np.testing.assert_allclose(out.patch, base.patch, rtol=1e-6)


def test_zero_fraction_ignores_the_length():
    fp = _delta(80, 40, 40)
    base = degrade_footprint(fp, 2.0, 1.0)
    out = degrade_footprint(fp, 2.0, 1.0, halo_fraction=0.0, halo_length_px=9.0)
    np.testing.assert_array_equal(out.patch, base.patch)
    assert out.offset == base.offset


def test_exponential_wing_is_non_negative_and_loses_light_at_the_edge():
    fp = degrade_footprint(
        _delta(120, 2, 60), 1.5, 1.0, halo_fraction=0.7, halo_length_px=10.0
    )
    assert fp.patch.min() >= 0.0
    assert fp.offset[0] == 0 and fp.patch.sum() < 0.8  # light past the edge is lost
    # the kept part is exactly the full-canvas convolution cropped
    big = degrade_footprint(
        _delta(400, 142, 200), 1.5, 1.0, halo_fraction=0.7, halo_length_px=10.0
    ).to_dense(dtype=float)
    np.testing.assert_allclose(
        fp.to_dense(dtype=float), big[140:260, 140:260], atol=1e-7
    )


# --- optics accounting -------------------------------------------------------------


def _acq(tissue: Tissue) -> Acquisition:
    return Acquisition(
        optics=Optics(magnification=8.0),
        image_sensor=ImageSensor(n_px_height=64, n_px_width=64, pixel_pitch_um=8.0),
        tissue=tissue,
    )


def test_halo_optics_returns_depth_scaled_decay_length():
    acq = _acq(EXP)
    for z in (0.0, 50.0, 150.0):
        length_px, f = acq.halo_optics(z, 100.0)
        assert f == 0.6
        assert length_px == pytest.approx(0.1 * z / acq.pixel_size_um)


def test_exponential_brightness_equals_rendered_point_source_peak():
    z, focal = 120.0, 80.0
    acq = _acq(EXP)
    sigma_px, brightness = acq.cell_optics(z, focal)
    length_px, f = acq.halo_optics(z, focal)
    gain = acq.tissue.attenuation(z) * acq.optics.collection_efficiency
    peak = degrade_footprint(
        _delta(301, 150, 150), sigma_px, gain, halo_fraction=f, halo_length_px=length_px
    ).patch.max()
    sigma0_px = (
        math.hypot(acq.optics.diffraction_sigma_um, acq.tissue.scatter_sigma_um(z))
        / acq.pixel_size_um
    )
    assert brightness == pytest.approx(peak * 2 * np.pi * sigma0_px**2, rel=1e-2)


def test_exponential_brightness_at_the_surface_is_the_core():
    a0 = _acq(Tissue())
    a1 = _acq(EXP)
    assert a1.cell_optics(0.0, 0.0)[1] == pytest.approx(a0.cell_optics(0.0, 0.0)[1])


# --- pipeline: recording, ground truth, streaming ----------------------------------


def _spec(tissue: Tissue, n_px=48, seed=3, sensor=True) -> Spec:
    acq = Acquisition(
        fps=20.0,
        duration_s=1.5,
        focal_depth_in_tissue_um="auto",
        optics=Optics(magnification=8.0),
        image_sensor=ImageSensor(
            n_px_height=n_px, n_px_width=n_px, pixel_pitch_um=8.0, bit_depth=8
        ),
        tissue=tissue,
    )
    steps = [
        PlaceNeurons(
            density_per_mm3=40000.0, soma_radius_um=5.0, depth_range_um=(0.0, 60.0)
        ),
        CellActivity(active_rate_hz=5.0, tau_decay_s=0.4),
        CellOptics(),
        Composite(),
    ]
    if sensor:
        steps.append(Sensor(photons_per_unit=120.0))
    return Spec(acquisition=acq, seed=seed, steps=steps)


def test_exponential_truth_is_stored_and_a_observed_matches_movie():
    rec = simulate(_spec(EXP, sensor=False))
    gt = rec.ground_truth
    assert gt.observed_halo_sigma_px is None
    assert np.all(gt.observed_halo_fraction == 0.6)
    depth_px = gt.centers_um[:, 0] * 0.1 / 1.0  # pixel size is 1 µm
    np.testing.assert_allclose(gt.observed_halo_length_px, depth_px)
    movie = np.tensordot(gt.C, gt.A_observed, axes=([0], [0]))
    np.testing.assert_allclose(rec.observed, movie, rtol=2e-4, atol=1e-4 * movie.max())
    gauss = simulate(_spec(Tissue(scatter_halo_fraction=0.6), sensor=False))
    assert gauss.ground_truth.observed_halo_length_px is None
    assert not np.allclose(gt.A_observed, gauss.ground_truth.A_observed)


def test_exponential_truth_survives_save_load_and_subset(tmp_path):
    from minisim import load_ground_truth, save_ground_truth

    rec = simulate(_spec(EXP))
    save_ground_truth(rec.ground_truth, rec.spec, tmp_path / "gt.zarr")
    gt, _ = load_ground_truth(tmp_path / "gt.zarr")
    np.testing.assert_array_equal(
        gt.observed_halo_length_px, rec.ground_truth.observed_halo_length_px
    )
    assert gt.observed_halo_sigma_px is None
    np.testing.assert_allclose(gt.A_observed, rec.ground_truth.A_observed)
    sub = rec.ground_truth.detectable_subset()
    assert len(sub.observed_halo_length_px) == int(rec.ground_truth.detectable.sum())


def test_streamed_matches_simulate_with_exponential_wing(tmp_path):
    from minisim import load_ground_truth, write_miniscope_daq

    spec = _spec(EXP)
    ref = simulate(spec)
    streamed = np.stack([f for _, f in _iter_count_frames(spec, 8)])
    np.testing.assert_array_equal(streamed, ref.observed)
    out = write_miniscope_daq(spec, tmp_path / "s", progress=False)
    gt, _ = load_ground_truth(out.ground_truth_dir / "ground_truth.zarr")
    for name in ("observed_halo_length_px", "observed_halo_fraction", "detectable"):
        np.testing.assert_array_equal(
            getattr(gt, name), getattr(ref.ground_truth, name)
        )
    np.testing.assert_allclose(gt.A_observed, ref.ground_truth.A_observed)


def test_gaussian_halo_reference_unchanged():
    """The Gaussian path is untouched: same result as the closed-form two-Gaussian PSF."""
    fp = _delta(120, 60, 60)
    out = degrade_footprint(fp, 3.0, 1.0, 20.0, 0.4).to_dense(dtype=float)
    d = fp.to_dense(dtype=float)
    ref = 0.6 * gaussian_filter(d, 3.0, mode="constant") + 0.4 * gaussian_filter(
        d, 20.0, mode="constant"
    )
    np.testing.assert_allclose(out, ref, atol=2e-6)
