"""Standalone R14 forward renderer. The input is a 200 Hz mechanical score."""

from __future__ import annotations

import argparse
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy import signal
import soundfile as sf

ENGINE = Path(__file__).resolve().parent / "engine"
R14_SCORE = ENGINE.parent / "scores" / "R14.npz"
ACOUSTIC_HZ, SAMPLE_HZ, CONTROL_HZ = 192_000, 48_000, 200
STRIDE = ACOUSTIC_HZ // CONTROL_HZ
FIELDS = [
    "tension_target_hz", "lung_pa", "adduction", "active_fraction",
    *(f"area_{i:02d}_cm2" for i in range(32)),
    "length_cm", "velum_cm2", "sublingual_cm2", "cheek_cm2", "vallecula_cm2",
    "glottal_conductance", "relative_width_1", "relative_width_2", "relative_width_3",
    "travel_ms_1", "travel_ms_2", "travel_ms_3",
    *(f"eddy_{i:02d}" for i in range(24)), "softness", "thin_edge",
]
# Frame statistics, in the order written by synth_layered in engine/sing.cpp.
TRACE = [
    "flow_m3_s", "flow_ms", "glottis_m2", "lower_contact", "upper_contact",
    "transglottal_load_pa2", "feedback_pa2", "oral_flow_ms", "nasal_flow_ms", "tension",
]
EXTRA = [
    "net_flow_m3_s", "respiratory_flow_m3_s", "abduction", "glottis_ms",
    "raw_flow_m3_s", "raw_flow_ms", "mean_load_pa", "coherent_load_w",
    "coherent_supply_w", "respiratory_supply_w", "tract_loss", "inspiration",
    "fold_power_w", "internal_w", "unilateral_mass_kg", "cover_mass_kg",
    "edge_thickness_m", "edge_fraction", "left_lower_speed_ms", "left_upper_speed_ms",
    "left_body_speed_ms", "skin_flow_ms",
]
LEDGER = [
    "eddy_in_w", "eddy_to_tract_w", "eddy_heat_w", "eddy_end_j", "eddy_mean_gain",
    "eddy_min_gain", "eddy_limited_fraction", "clearance_flow_m3_s", "eligible_jet_w",
    "fold_jet_w", "breath_jet_w", "clearance_feed_m3_s", "clearance_return_m3_s",
    "clearance_end_m3",
]


@lru_cache(maxsize=2)
def library(calibration=False):
    """Build a pristine renderer or an instrumented copy with a separate jet seed."""
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / ("r14.dylib" if sys.platform == "darwin" else "r14.so")
        sources = [ENGINE / "sing.cpp"]
        if calibration:
            # The calibration pass varies jet noise, keeping tissue noise paired.
            # Patch only a disposable copy. Refuse to guess if the C++ ABI changes.
            text = sources[0].read_text().split('extern "C" int synth(int')[0]
            for key, value in [
                ("const double *edge) {", "const double *edge,uint64_t jet_seed) {"),
                ("Random rng{seed};", "Random rng{jet_seed};"),
            ]:
                if text.count(key) != 1:
                    raise ValueError("Check the R14 calibration hook against sing.cpp")
                text = text.replace(key, value)
            sources = [Path(folder) / "pilot.cpp", ENGINE.parent / "optimizer/radiation.cpp"]
            sources[0].write_text(text)
        subprocess.run([
            os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-ffp-contract=off",
            "-DVOX_REMAP=1", "-fPIC", "-shared", "-Wall", "-Wextra",
            "-I", str(ENGINE), *map(str, sources), "-o", str(target),
        ], check=True)
        dll = ct.CDLL(str(target))
    matrix = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    dll.synth_layered.argtypes = [
        ct.c_int, matrix, ct.c_int, ct.c_double, ct.c_uint64, ct.c_double,
        *([ct.c_void_p] * 6),
    ] + ([ct.c_uint64] if calibration else [])
    dll.synth_layered.restype = ct.c_int
    dll.set_ledger.argtypes = [ct.c_void_p]
    dll.set_ledger.restype = ct.c_int
    if (dll.dimensions(), dll.port_fields(), dll.set_ledger(None)) != (
        len(FIELDS) - 1, len(EXTRA), len(LEDGER)
    ):
        raise RuntimeError("C++ and Python field counts disagree")
    return dll


def read_score(path):
    """Read only the five numeric/Unicode arrays of a score. Never load pickles."""
    with np.load(path, allow_pickle=False) as score:
        if score["fields"].tolist() != FIELDS:
            raise ValueError("Expected the 74 R14 fields in their original order")
        x = score["controls"]
        if x.ndim != 2 or x.shape[1] != len(FIELDS) or x.dtype.kind != "f":
            raise ValueError("Expected a floating point [frames, 74] control matrix")
        if not 0 < len(x) <= np.iinfo(np.int32).max // STRIDE or not np.isfinite(x).all():
            raise ValueError("Invalid frame count or nonfinite controls")
        n, seed, feedback = (score[k].item() for k in ("samples", "seed", "feedback"))
    if type(n) is not int or not 0 < n <= len(x) * (SAMPLE_HZ // CONTROL_HZ):
        raise ValueError("samples must fit inside the control grid")
    if type(seed) is not int or not 0 < seed < 2**64:
        raise ValueError("seed must be a nonzero uint64")
    if type(feedback) not in (int, float) or not 0 <= feedback <= 0.25:
        raise ValueError("feedback must be in [0, 0.25]")
    return x.astype(np.float64), n, seed, feedback


def write_score(path, x, samples, seed, feedback):
    if Path(path).resolve() == R14_SCORE:
        raise ValueError("Choose a new output path for the score")
    np.savez_compressed(
        path, controls=x.astype("<f4"), samples=np.int64(samples),
        fields=np.asarray(FIELDS), seed=np.uint64(seed), feedback=np.float64(feedback),
    )


def simulate(path, *, telemetry=False):
    """Return unnormalized pressure at 48 kHz and optional 5 ms statistics."""
    return solve(*read_score(path), telemetry=telemetry)


def solve(x, samples, seed, feedback, *, telemetry=False, jet_seed=None):
    if (x.ndim != 2 or x.shape[1] != len(FIELDS)
            or not 0 < len(x) <= np.iinfo(np.int32).max // STRIDE
            or not 0 < samples <= len(x) * (SAMPLE_HZ // CONTROL_HZ)
            or not 0 < seed < 2**64 or not 0 <= feedback <= 0.25
            or (jet_seed is not None and not 0 < jet_seed < 2**64)):
        raise ValueError("Invalid score or simulation parameters")
    dll = library(jet_seed is not None)
    # The legacy ABI accepts a 73-column matrix and a separate edge thickness.
    body = np.require(x[:, :-1], dtype=np.float64, requirements=["C", "A"])
    edge = np.require(x[:, -1], dtype=np.float64, requirements=["C", "A"])
    pressure = np.empty(len(x) * STRIDE, dtype=np.float32)
    groups = (TRACE, EXTRA, LEDGER)
    stats = [np.zeros((len(x), len(keys))) for keys in groups] if telemetry else []
    if telemetry:
        stats[2][:, 4:6] = 1.0
        dll.set_ledger(stats[2].ctypes.data)
    try:
        result = dll.synth_layered(
            len(x), body, 0, feedback, seed, 0.07, None, pressure.ctypes.data, None,
            stats[0].ctypes.data if telemetry else None,
            stats[1].ctypes.data if telemetry else None,
            edge.ctypes.data,
            *([] if jet_seed is None else [jet_seed]),
        )
    finally:
        dll.set_ledger(None)
    if result < 0:
        raise ValueError(f"Physical control outside model bounds (code {result})")
    if result:
        raise FloatingPointError(f"Unstable solver at frame {result - 1}")
    fir = signal.firwin(145, 15_600, fs=ACOUSTIC_HZ, window=("kaiser", 10.0)).astype("f")
    y = signal.resample_poly(pressure, 1, 4, window=fir)
    dc = signal.butter(2, 65, btype="highpass", fs=SAMPLE_HZ, output="sos")
    y = signal.sosfilt(dc, y)[:samples]
    if not np.isfinite(y).all() or any(not np.isfinite(a).all() for a in stats):
        raise FloatingPointError("Nonfinite simulation result")
    data = {name: values for keys, block in zip(groups, stats)
            for name, values in zip(keys, block.T)}
    return y, data


def render(score, output, trace=None, room=None):
    """Write peak-normalized mono PCM. Store physical statistics separately."""
    dest = Path(output)
    paths = [Path(p).resolve() for p in (score, dest, trace, room) if p is not None]
    if len(set(paths)) != len(paths) or dest.suffix.lower() != ".wav":
        raise ValueError("Use distinct paths and a .wav output")
    if trace is not None and Path(trace).suffix != ".npz":
        raise ValueError("Use .npz for the trace")
    if trace is not None and Path(trace).resolve() == R14_SCORE:
        raise ValueError("Choose a new output path for telemetry")
    if room is not None and Path(room).suffix.lower() != ".wav":
        raise ValueError("Use .wav for the room output")
    y, data = simulate(score, telemetry=trace is not None)
    peak = float(np.max(np.abs(y)))
    gain = 0.84 / peak if peak else 1.0
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest, y * gain, SAMPLE_HZ, subtype="PCM_24")
    if trace is not None:
        Path(trace).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(trace, **data)
    if room is not None:
        from room import with_reflections
        Path(room).parent.mkdir(parents=True, exist_ok=True)
        # The R14 room pass starts with the quantized dry master.
        sf.write(room, with_reflections(sf.read(dest)[0]), SAMPLE_HZ, subtype="PCM_24")
    print(f"{dest}: {len(y)} samples, {SAMPLE_HZ} Hz, peak {peak:.6g} Pa, gain {gain:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trace", type=Path, help="Optional 200 Hz telemetry (.npz)")
    parser.add_argument("--room", type=Path, help="Optional directional room WAV")
    args = parser.parse_args()
    render(args.score, args.output, args.trace, args.room)
