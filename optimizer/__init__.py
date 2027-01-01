"""Selected R14 control refinement for an existing, aligned performance."""
from hashlib import sha256
from math import gcd

import numpy as np
from scipy import signal
import soundfile as sf

from r14 import SAMPLE_HZ, CONTROL_HZ, solve
from room import echo
from . import fit, priors

HP = signal.butter(3, 82, fs=SAMPLE_HZ, btype="highpass", output="sos")

# Lead exclusions for this take only. No notes, words or reference samples.
LEAD_GAPS = (
    (40.414, 40.589), (101.275, 101.780), (169.397, 169.721),
    (174.977, 175.432), (181.285, np.inf),
)


def highpass(y):
    return signal.sosfilt(HP, y)


def load_reference(path, samples):
    y, rate = sf.read(path, dtype="float32")
    if y.ndim == 2:
        y = y.mean(axis=1)
    if rate != SAMPLE_HZ:
        g = gcd(rate, SAMPLE_HZ)
        y = signal.resample_poly(y, SAMPLE_HZ // g, rate // g, window=("kaiser", 9.0))
    if abs(len(y) - samples) > 1:
        raise ValueError("Align the reference to the prior before optimizing")
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError("Invalid or silent reference")
    return np.pad(y[:samples], (0, max(0, samples - len(y))))


def frame_arrays(source, keys, n):
    with np.load(source, allow_pickle=False) as data:
        result = {key: data[key] for key in keys}
    for k, v in result.items():
        if v.shape != (n,) or not np.isfinite(v).all():
            raise ValueError(f"Invalid {k} array (expected {n} finite values)")
    return result


def measurements(c, reference_power, features, song):
    if features is None:
        # Approximation for a new experiment. The historical take supplied
        # independent estimates of voicing, RMS and sibilance instead.
        total = reference_power.sum(axis=1)
        high = reference_power[:, fit.EDGES[:-1] >= 4900].sum(axis=1)
        m = dict(t=np.arange(len(c)) / CONTROL_HZ, rms=np.sqrt(total),
                 f0=np.where(c[:, 3] > 0.001, c[:, 0], 0.0),
                 sibilant=high / (total + 1e-12))
    else:
        m = frame_arrays(features, ("t", "rms", "f0", "sibilant"), len(c))
        if not np.allclose(m["t"], np.arange(len(c)) / CONTROL_HZ, atol=1e-6, rtol=0):
            raise ValueError("Measurement clock must start at 0 with 5 ms steps")
    m["lead"] = np.ones(len(c), dtype=bool)
    if song:
        for start, stop in LEAD_GAPS:
            m["lead"][(m["t"] >= start) & (m["t"] < stop)] = False
    return m


def pilot_stats(c, n, seed, feedback, reference_power):
    """Paired mechanical noise, independent turbulent seeds and a zero-jet control."""
    def replay(x, jet_seed):
        y = solve(x, n, seed, feedback, jet_seed=jet_seed)[0]
        dry = highpass(y / fit.LEVEL)
        reflected = echo(dry)
        return np.stack([fit.spectrum(w, len(x)) for w in (dry, dry + reflected, reflected)])

    quiet = c.copy()
    quiet[:, 48:72] = 0
    return dict(control_id=sha256(np.ascontiguousarray(c).tobytes()).hexdigest(),
                reference=reference_power, edges=fit.EDGES, seeds=fit.PILOTS,
                quiet=replay(quiet, seed), pilot=np.stack([replay(c, k) for k in fit.PILOTS]))


def calibrate(prior, reference, *, song=False, trace=None, features=None, evidence=None):
    c, n, seed, fb = prior
    if not (len(c) - 1) * 240 < n <= len(c) * 240 or reference.shape != (n,):
        raise ValueError("Require one 5 ms control row per hop of aligned audio")
    if song and (len(c), n) != (38_741, 9_297_641):
        raise ValueError("The R14 lead exclusions only apply to the original take")
    if seed in fit.PILOTS:
        raise ValueError("Use a different performance seed from the four trial seeds")
    if trace is None:
        _, telemetry = solve(*prior, telemetry=True)
    else:
        telemetry = frame_arrays(trace, ("raw_flow_m3_s", "respiratory_flow_m3_s"), len(c))
    warm = priors.initialize(c, telemetry, evidence)
    power = fit.spectrum(highpass(reference), len(warm))
    m = measurements(warm, power, features, song)
    stats = pilot_stats(warm, n, seed, fb, power)
    result = fit.optimize(warm, m, stats).astype("<f4")
    changed = np.flatnonzero(np.any(result != c.astype("<f4"), axis=0))
    if set(changed) - {3, *range(48, 72)} or not np.array_equal(result[:, 3] > 0, c[:, 3] > 0):
        raise RuntimeError("Unexpected change in gesture or voicing")
    return result
