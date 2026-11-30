"""The local neuropil: independent local drift plus each cell's own process light.

Absent from a spec it changes nothing. Present, its drift leg's pixel time courses
must decorrelate with distance as ``exp(−d²/(2σ²))``, its process leg must carry each
cell's light with the cell's own time course without touching the footprints, and the
streamed render and ground truth must equal ``simulate()`` bit for bit.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from minisim import (
    Acquisition,
    CellActivity,
    CellOptics,
    Composite,
    ImageSensor,
    LocalNeuropil,
    Optics,
    PlaceNeurons,
    Sensor,
    Spec,
    Tissue,
    simulate,
)
from minisim.steps.tissue import local_neuropil_basis, render_local_neuropil
from minisim.video import _iter_count_frames


def _acq(n_px=64, duration_s=2.0, fps=20.0) -> Acquisition:
    return Acquisition(
        fps=fps,
        duration_s=duration_s,
        focal_depth_in_tissue_um="auto",
        optics=Optics(magnification=8.0),
        image_sensor=ImageSensor(
            n_px_height=n_px, n_px_width=n_px, pixel_pitch_um=8.0, bit_depth=8
        ),
        tissue=Tissue(),
    )


def _spec(local: LocalNeuropil | None, sensor=True, seed=4, **acq_kw) -> Spec:
    steps = [
        PlaceNeurons(
            density_per_mm3=30000.0, soma_radius_um=5.0, depth_range_um=(20.0, 60.0)
        ),
        CellActivity(active_rate_hz=5.0, tau_decay_s=0.4),
        CellOptics(),
        Composite(),
    ]
    if local is not None:
        steps.append(local)
    if sensor:
        steps.append(Sensor(photons_per_unit=120.0))
    return Spec(acquisition=_acq(**acq_kw), seed=seed, steps=steps)


# --- spec ----------------------------------------------------------------------------


def test_local_neuropil_round_trips_and_changes_the_cache_key():
    spec = _spec(LocalNeuropil(spatial_sigma_um=25.0, process_ratio=2.0))
    assert Spec.model_validate_json(spec.model_dump_json()) == spec
    assert spec.cache_key() != _spec(None).cache_key()
    kinds = [s.kind for s in spec.steps]
    assert kinds.index("local_neuropil") == kinds.index("composite") + 1


def test_absent_step_leaves_no_truth():
    gt = simulate(_spec(None)).ground_truth
    assert gt.local_neuropil_nodes is None
    assert gt.local_neuropil_node_y is None
    with pytest.raises(ValueError):
        gt.local_neuropil()


# --- the basis -----------------------------------------------------------------------


def test_basis_is_a_partition_of_unity_with_node_integral_s_squared():
    s = 7.0
    nodes = np.arange(-6 * s, 100 + 6 * s, s)
    b = local_neuropil_basis(100, nodes, s)
    np.testing.assert_allclose(b.sum(axis=1), 1.0, atol=1e-7)
    # one node of value v integrates to v·s² on a canvas large enough to hold it
    single = np.zeros((1, len(nodes), len(nodes)))
    k = len(nodes) // 2
    single[0, k, k] = 1.0
    big = render_local_neuropil(single, nodes, nodes, (100, 100))
    assert big.sum() == pytest.approx(s * s, rel=1e-6)


# --- the drift leg ---------------------------------------------------------------------


def test_drift_correlation_length_follows_spatial_sigma():
    """Pixel time-course correlation at distance d is exp(−d²/(2σ²)), σ in px."""
    sigma_um = 12.0  # 12 px (pixel size 1 µm)
    local = LocalNeuropil(
        spatial_sigma_um=sigma_um, amplitude=1.0, temporal_tau_s=0.05, process_ratio=0.0
    )
    rec = simulate(_spec(local, sensor=False, n_px=96, duration_s=60.0, fps=20.0))
    field = rec.ground_truth.local_neuropil()  # (frame, 96, 96)
    x = field - field.mean(axis=0)
    x /= x.std(axis=0)
    ds = np.array([4, 8, 12, 16, 24])
    corr = []
    for d in ds:
        a = x[:, 20:76, 20 : 76 - d].reshape(len(x), -1)
        b = x[:, 20:76, 20 + d : 76].reshape(len(x), -1)
        corr.append(float((a * b).mean()))
    expected = np.exp(-(ds**2) / (2 * sigma_um**2))
    np.testing.assert_allclose(corr, expected, atol=0.04)


def test_drift_mean_level_is_the_amplitude():
    local = LocalNeuropil(amplitude=0.8, temporal_tau_s=0.1, process_ratio=0.0)
    rec = simulate(_spec(local, sensor=False, duration_s=20.0))
    # A movie with no cells' light: the field is the whole movie beyond the cells.
    mean = rec.ground_truth.local_neuropil(mean=True)[0]
    assert float(mean.mean()) == pytest.approx(0.8, rel=0.05)
    assert float(mean.min()) > 0.0


# --- the process leg -------------------------------------------------------------------


def test_process_light_is_each_cells_trace_and_not_in_its_footprint():
    local = LocalNeuropil(amplitude=0.0, process_ratio=1.5, spatial_sigma_um=15.0)
    rec = simulate(_spec(local, sensor=False))
    gt = rec.ground_truth
    flat = simulate(_spec(None, sensor=False)).ground_truth
    np.testing.assert_array_equal(
        gt.A_observed, flat.A_observed
    )  # footprints untouched
    field = gt.local_neuropil()
    # The process field is Σ_i ratio · e_i · C_i(t) · K_i: with all cells inside the FOV
    # the frame integral is ratio × the cells' collected light, frame by frame (light
    # spread past the FOV edge is lost, so compare on an interior-only bound).
    cells_light = np.tensordot(gt.C, gt.A_observed.sum(axis=(1, 2)), axes=([0], [0]))
    frame_sum = field.sum(axis=(1, 2))
    ratio = frame_sum / (1.5 * cells_light)
    assert 0.5 < ratio.min() <= ratio.max() <= 1.0 + 1e-6
    # it follows the cells' time course: correlation with the summed traces ~ 1
    assert np.corrcoef(frame_sum, cells_light)[0, 1] > 0.99


def test_process_light_is_a_gaussian_of_sigma_around_the_cell():
    acq = _acq(n_px=96, duration_s=0.5)
    spec = Spec(
        acquisition=acq,
        seed=1,
        steps=[
            PlaceNeurons(
                positions_um=[(30.0, 0.0, 0.0)], soma_radius_um=4.0, density_per_mm3=1.0
            ),
            CellActivity(active_rate_hz=10.0),
            CellOptics(),
            Composite(),
            LocalNeuropil(amplitude=0.0, process_ratio=1.0, spatial_sigma_um=10.0),
        ],
    )
    rec = simulate(spec)
    gt = rec.ground_truth
    t = int(np.argmax(gt.C[0]))
    img = gt.local_neuropil(t, t + 1)[0]
    core = float(gt.observed_sigma_px[0])
    sigma = math.hypot(10.0, core)
    cy, cx = np.unravel_index(np.argmax(img), img.shape)
    prof = img[cy, cx - 20 : cx + 21]
    d = np.arange(-20, 21)
    expected = prof.max() * np.exp(-(d**2) / (2 * sigma**2))
    np.testing.assert_allclose(prof, expected, rtol=0.05, atol=1e-3 * prof.max())


# --- ground truth, noise floor, streaming ----------------------------------------------


LOCAL = LocalNeuropil(spatial_sigma_um=20.0, amplitude=0.3, process_ratio=1.0)


def test_local_neuropil_raises_the_noise_floor():
    from minisim.recording import detection_noise_fields

    with_np = simulate(_spec(LOCAL))
    without = simulate(_spec(None))
    _, mean_with = detection_noise_fields(with_np.ground_truth, with_np.spec)
    _, mean_without = detection_noise_fields(without.ground_truth, without.spec)
    assert float(mean_with.mean()) > float(mean_without.mean())


def test_truth_survives_save_load_and_subset(tmp_path):
    from minisim import load_ground_truth, save_ground_truth

    rec = simulate(_spec(LOCAL))
    save_ground_truth(rec.ground_truth, rec.spec, tmp_path / "gt.zarr")
    gt, _ = load_ground_truth(tmp_path / "gt.zarr")
    for name in (
        "local_neuropil_nodes",
        "local_neuropil_node_y",
        "local_neuropil_node_x",
    ):
        np.testing.assert_array_equal(
            getattr(gt, name), getattr(rec.ground_truth, name)
        )
    sub = rec.ground_truth.detectable_subset()
    np.testing.assert_array_equal(
        sub.local_neuropil_nodes, rec.ground_truth.local_neuropil_nodes
    )


def test_streamed_matches_simulate_with_local_neuropil(tmp_path):
    from minisim import load_ground_truth, write_miniscope_daq

    spec = _spec(LOCAL)
    ref = simulate(spec)
    streamed = np.stack([f for _, f in _iter_count_frames(spec, 7)])
    np.testing.assert_array_equal(streamed, ref.observed)
    out = write_miniscope_daq(spec, tmp_path / "s", progress=False)
    gt, _ = load_ground_truth(out.ground_truth_dir / "ground_truth.zarr")
    for name in ("local_neuropil_nodes", "local_neuropil_node_x", "detectable"):
        np.testing.assert_array_equal(
            getattr(gt, name), getattr(ref.ground_truth, name)
        )
