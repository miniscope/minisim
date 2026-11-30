"""Specs that use neither the exponential wing nor the local neuropil are unchanged.

The pins below were computed with minisim 1.1.0 (before ``Tissue.scatter_halo_profile``
and the ``local_neuropil`` step existed) for a spec that exercises optics, bleaching,
the Gaussian halo, the global neuropil, motion and the sensor. The spec hash and the
digitized movie must stay byte-identical, and no new ground-truth field may appear.

The digitized movie of this spec is not bit-identical across platforms (macOS differs
from Linux and Windows, which agree), so the movie hash is pinned per platform. The
macOS pins were computed with 1.1.0; the Linux/Windows pins were recorded by CI.
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np
import pytest

from minisim import (
    Acquisition,
    Bleaching,
    BrainMotion,
    CellActivity,
    CellOptics,
    Composite,
    ImageSensor,
    Neuropil,
    Optics,
    PlaceNeurons,
    Sensor,
    Spec,
    Tissue,
    simulate,
)

# cache_key per halo setting (portable), from minisim 1.1.0.
_KEYS = {False: "51082238cb4b5c7f", True: "283aecd9c3695b0a"}
# sha256 of observed per halo setting: (macOS, Linux/Windows).
_MOVIE_SHA = {
    False: (
        "c19d89fe2cef77041de838b758b29e9793c0f59971bb26a49159c8684b234ab5",
        "a98a7795f96b9880d709ca2b4db6dd3617c75f60de21375e9b67b30efd0b6e19",
    ),
    True: (
        "3f542eed04bf70956072e24840e3dde3de85e52374d26a7d10aa37b8495bfc84",
        "0639d54857aea214584cb3363ff2fc6b9f88266a3b175239d712172224a5264e",
    ),
}


def _spec(halo: bool) -> Spec:
    tissue = (
        Tissue(scatter_halo_fraction=0.3, scatter_halo_blur_per_um=0.2)
        if halo
        else Tissue()
    )
    acq = Acquisition(
        fps=20.0,
        duration_s=1.5,
        focal_depth_in_tissue_um="auto",
        optics=Optics(magnification=8.0),
        image_sensor=ImageSensor(
            n_px_height=48, n_px_width=48, pixel_pitch_um=8.0, bit_depth=8
        ),
        tissue=tissue,
    )
    return Spec(
        acquisition=acq,
        seed=11,
        steps=[
            PlaceNeurons(
                density_per_mm3=40000.0, soma_radius_um=5.0, depth_range_um=(0.0, 80.0)
            ),
            CellActivity(active_rate_hz=5.0, tau_decay_s=0.4),
            Bleaching(),
            CellOptics(),
            Composite(),
            Neuropil(spatial_sigma_um=30.0, amplitude=0.4),
            BrainMotion(max_shift_um=4.0, motion_amplitude_um=2.0),
            Sensor(photons_per_unit=120.0),
        ],
    )


@pytest.mark.parametrize("halo", [False, True])
def test_spec_without_new_options_is_byte_identical_to_1_1_0(halo):
    spec = _spec(halo)
    assert spec.cache_key() == _KEYS[halo]
    mac, other = _MOVIE_SHA[halo]
    observed_sha = mac if sys.platform == "darwin" else other
    tissue = spec.model_dump()["acquisition"]["tissue"]
    assert "scatter_halo_profile" not in tissue
    rec = simulate(spec)
    sha = hashlib.sha256(np.ascontiguousarray(rec.observed).tobytes()).hexdigest()
    assert sha == observed_sha
    gt = rec.ground_truth
    assert gt.observed_halo_length_px is None
    assert gt.local_neuropil_nodes is None
    assert gt.local_neuropil_node_y is None
    assert gt.local_neuropil_node_x is None
