"""Physically-driven synthetic 1-photon miniscope data: generator + teaching tool.

Minisim builds a recording forward from its physical components (biology ->
optics -> motion -> sensor), the inverse of an analysis pipeline like minian.
Each recording ships with the exact ground truth that generated it, so it is
suitable for benchmarking pipelines, testing analysis code, and teaching the
anatomy of miniscope data.

The top-level surface is the typed :class:`Spec` plus :func:`simulate` (and the
cached :func:`simulate_cached`), the recovery :mod:`~minisim.metrics`, and the
:func:`sweep` helper for parameter studies.
"""

from minisim.cache import cache_dir, cache_path, simulate_cached
from minisim.daq import DaqFolder, daq_timestamps_ms, write_miniscope_daq
from minisim.metrics import (
    ActivityScore,
    Match,
    activity_similarity,
    field_pearson,
    footprint_mask,
    footprint_roi_trace,
    global_shift_from_trajectories,
    hungarian_match,
    patch_shift_rmse,
    shift_rmse,
    trace_pearson,
)
from minisim.perf import PerfTracker
from minisim.presets import Region, Scope, build_spec
from minisim.recording import (
    DETECT_SNR_THRESHOLD,
    GroundTruth,
    Recording,
    RecordingFormatWarning,
    detection_snr,
    finalize,
    load_ground_truth,
    matched_filter_snr,
    peak_snr,
    sample_field_at,
    save_ground_truth,
)
from minisim.simulate import simulate
from minisim.spec import (
    Acquisition,
    AnyStep,
    Bleaching,
    BrainMotion,
    CellActivity,
    CellOptics,
    Composite,
    IlluminationProfile,
    ImageSensor,
    Leakage,
    LocalNeuropil,
    NeuronPopulation,
    Neuropil,
    Optics,
    Output,
    PlaceNeurons,
    Sensor,
    SensorDefects,
    Spec,
    SpecWarning,
    Tissue,
    Vasculature,
    VesselLayer,
    Vignette,
)
from minisim.sweep import SweptSpec, sweep
from minisim.video import simulate_video

__all__ = [
    "DETECT_SNR_THRESHOLD",
    "Acquisition",
    "ActivityScore",
    "AnyStep",
    "Bleaching",
    "BrainMotion",
    "CellActivity",
    "CellOptics",
    "Composite",
    "DaqFolder",
    "GroundTruth",
    "IlluminationProfile",
    "ImageSensor",
    "Leakage",
    "LocalNeuropil",
    "Match",
    "NeuronPopulation",
    "Neuropil",
    "Optics",
    "Output",
    "PerfTracker",
    "PlaceNeurons",
    "Recording",
    "RecordingFormatWarning",
    "Region",
    "Scope",
    "Sensor",
    "SensorDefects",
    "Spec",
    "SpecWarning",
    "SweptSpec",
    "Tissue",
    "Vasculature",
    "VesselLayer",
    "Vignette",
    "activity_similarity",
    "build_spec",
    "cache_dir",
    "cache_path",
    "daq_timestamps_ms",
    "detection_snr",
    "field_pearson",
    "finalize",
    "footprint_mask",
    "footprint_roi_trace",
    "global_shift_from_trajectories",
    "hungarian_match",
    "load_ground_truth",
    "matched_filter_snr",
    "patch_shift_rmse",
    "peak_snr",
    "sample_field_at",
    "save_ground_truth",
    "shift_rmse",
    "simulate",
    "simulate_cached",
    "simulate_video",
    "sweep",
    "trace_pearson",
    "write_miniscope_daq",
]
