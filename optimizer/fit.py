"""Broad-band control fitting for the R14 take. Only columns 3 and 48:72 may move."""
import ctypes as ct
from hashlib import sha256

import numpy as np
from scipy import fft, ndimage as ndi, signal

from r14 import library
from .priors import ramp

LEVEL = 0.165
FINE = np.arange(100.0, 15551.0, 75.0)
HZ = (FINE[1:] + FINE[:-1]) * 0.5
PILOTS = (73321417, 419941153, 630550049, 1657347737)
EDGES = np.array(
    [
        80.0,
        220.0,
        360.0,
        520.0,
        760.0,
        1040.0,
        1400.0,
        1760.0,
        2200.0,
        2720.0,
        3300.0,
        4100.0,
        4900.0,
        5800.0,
        6850.0,
        8000.0,
        9250.0,
        10700.0,
        12500.0,
        14900.0,
    ]
)
WINDOW = np.hanning(961)[:-1]
WINDOW *= np.sqrt(2.0 / (1920 * np.dot(WINDOW, WINDOW)))
BINS = np.rint(EDGES / 25.0).astype(int)


def spectrum(y, n):
    out = np.empty((n, len(EDGES) - 1))
    y = np.pad(y, (480, 721))
    frames = np.lib.stride_tricks.sliding_window_view(y, len(WINDOW))[::240]
    for i in range(0, n, 320):
        j = min(i + 320, n)
        P = abs(fft.rfft(frames[i:j] * WINDOW, n=1920, axis=1)) ** 2
        out[i:j] = np.add.reduceat(P, BINS, axis=1)[:, :-1]
    return out


TARGETS = (
    (220, 760),
    (760, 1400),
    (1400, 2200),
    (2200, 3300),
    (3300, 4900),
    (4900, 6850),
    (6850, 9250),
    (9250, 10700),
    (10700, 12500),
    (12500, 14900),
    (220, 1760),
    (1760, 4100),
    (3300, 12500),
    (6850, 14900),
    (220, 14900),
)
B = (EDGES[1:] + EDGES[:-1]) * 0.5
POOL = np.array([(B >= lo) & (B < hi) for lo, hi in TARGETS], float)
STATIC = np.array([(HZ >= lo) & (HZ < hi) for lo, hi in TARGETS], float)


def db(x):
    return 10 * np.log10(np.maximum(x, 1.0e-20))


def smooth(z, sigma):
    return ndi.gaussian_filter1d(z, sigma, axis=0, mode="nearest")


def jet_response(x, edges, steps):
    if x.shape != (len(x), 44) or not np.isfinite(x).all():
        raise ValueError("Invalid log geometry")
    powers = np.empty((len(x), len(edges)-1, 24), dtype=float)
    call = library(True).jet_response
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    call.argtypes = [ct.c_int]*3 + [ptr]*3
    call.restype = None
    call(len(x), len(edges)-1, steps, edges, np.ascontiguousarray(x, dtype=float), powers)
    return powers


def radiation(c):
    """Band by emitter expected power under independent unit variance forces."""
    a = jet_response(np.log(np.maximum(c[:, 4:48], 1e-24)), FINE, 3)
    # Same audio anti-alias FIR as the forward model. Include the pressure
    # roll-off at the respiratory port. Flutter is close to zero mean.
    w = signal.firwin(145, 15600.0, fs=192000.0, window=("kaiser", 10.0))
    _, resp = signal.freqz(w, worN=HZ, fs=192000.0)
    a *= abs(resp)[None, :, None] ** 2
    drive = np.where(c[:, 1] < 0.0, -c[:, 1] / 122.0, c[:, 1] / 158.0)
    gain = np.minimum(1.0, drive)[:, None] * (c[:, 48:72] / LEVEL)
    a *= gain[:, None, :] ** 2
    return a


def support(c, m):
    mask = m["lead"].astype(float).copy()
    mask *= ramp(db(m["rms"] ** 2), -71.0, -51.0)
    mask *= ramp(abs(c[:, 1]), 20.0, 115.0)
    return smooth(mask, 0.7)


def apply(c, d, amount=1.0):
    if not (0 <= amount <= 1.35 and d.shape == (len(c), 24) and np.isfinite(d).all()):
        raise ValueError("Invalid eddy strengths")
    if amount == 0.0:
        return c.copy()
    x = c.copy()
    x[:, 48:72] = np.minimum(
        np.maximum(0.002, c[:, 48:72]), c[:, 48:72] * 10.0 ** (amount * d / 20.0)
    )
    return x


def read_pilots(c, data):
    h = sha256(np.ascontiguousarray(c).tobytes()).hexdigest()
    if (
        h != np.asarray(data["control_id"]).item()
        or not np.array_equal(data["edges"], EDGES)
        or tuple(data["seeds"]) != PILOTS
    ):
        raise ValueError("Pilot run and score disagree")
    R = data["reference"] @ POOL.T
    P = data["pilot"] @ POOL.T
    Q = data["quiet"] @ POOL.T
    if (
        R.shape != (len(c), len(TARGETS))
        or P.shape != (len(PILOTS), 3, *R.shape)
        or Q.shape != (3, *R.shape)
    ):
        raise ValueError("Unexpected pilot shape")
    return R, P, Q


def targets(c, m, data):
    measured, pilots, quiet = read_pilots(c, data)
    # Reference flux is calibrated to the original physical pressure
    # convention. The fixed directional mic adds a small reflection field.
    ref = smooth(measured, 1.60)
    p = pilots.mean(axis=0)
    dry = smooth(p[0], 1.58)
    mic = smooth(p[1], 1.60)
    clean = smooth(quiet[0], 1.58)
    level = smooth(m["rms"] ** 2, 10.0)[:, None]
    floor = level * 1.35e-5 + 1.25e-10
    # A locally high, very short jet still counts if the neighbourhood
    # contains a loud vowel. Do not chase audibility below the pressure floor.
    first = db(ref + floor) - db(mic + floor)
    second = db(ref + floor) - db(dry + floor)
    edge = 1.0 - smooth(((c[:, 3] > 0.001) & (m["f0"] > 0)).astype(float), 2.0)
    breath = smooth((c[:, 1] < 0.0).astype(float), 2.0)
    hiss = smooth(ramp(m["sibilant"], 0.025, 0.22), 1.6)
    friction = np.maximum(np.maximum(edge, breath), hiss)[:, None]
    source_fraction = np.clip((dry - clean) / (dry + floor), 0.0, 1.0)
    # A little quiet-path mismatch is possible because pressure feedback
    # affects the oscillator. Intervene only in controllable bands.
    mix = 0.27 + 0.16 * (1.0 - friction)
    delta = (1.0 - mix) * first + mix * second
    # A match achieved by adding white air under a pitched room tail
    # would be misleading. Restrict low-frequency recovery on open stops.
    caps = np.array(
        [0.55, 1.3, 2.6, 2.6, 1.95, 2.0, 2.0, 1.8, 0.84, 0.60, 1.2, 2.0, 1.7, 1.5, 1.4]
    )
    caps = caps * (0.32 + 0.68 * friction)
    caps[:, :4] += breath[:, None] * np.array([0.20, 0.55, 0.95, 0.85])
    # Statistical variance of the predicted band. Match expectation, with
    # little leverage for a target dominated by a single arbitrary seed.
    spread = db(pilots[:, 0] + floor).std(axis=0)
    risk = smooth(spread, 1.55)
    importance = 1.0 / np.sqrt(1.0 + (risk / 2.9) ** 2)
    audible = ramp(db(np.maximum(ref, dry) + floor) - db(floor), 0.25, 12.0)
    strong = 1.0 - ramp(db(ref + floor) - db(dry + floor), 2.5, 14.0)
    # Retain natural interharmonic brightness during sustained phonation.
    alpha = 0.55 + 0.44 * friction
    delta = np.minimum(delta.clip(-11.0, 5.0), caps)
    delta *= np.where(delta < 0.0, np.maximum(alpha, ramp(-delta, 2.0, 6.0)), alpha)
    delta[:, 8:10] -= 0.28 * breath[:, None]
    delta[:, :2] -= 0.12 * friction
    weights = np.array(
        [
            0.42,
            0.56,
            0.91,
            1.0,
            1.0,
            0.93,
            1.0,
            0.90,
            0.93,
            0.64,
            0.56,
            0.94,
            1.35,
            1.05,
            0.80,
        ]
    )
    w = weights * importance * audible
    w *= 0.32 + 0.68 * np.maximum(friction, ramp(source_fraction, 0.05, 0.5))
    # Even where coherent excess alone dominates, do not spend extra on jets.
    w *= np.where(delta > 0.0, 1.0 - 0.55 * strong * (1.0 - friction), 1.0)
    return delta, w, source_fraction, friction


def broad_solve(A, d, w, Jf, friction):
    # The empirical turbulent proportion sets the scale at which a static
    # force derivative can affect the moving, pressure-coupled solution.
    N = len(A)
    b = smooth(STATIC @ A, 1.45)
    raw = b.sum(axis=2)
    share = b / (raw[:, :, None] + 1.0e-19)
    part = Jf * np.clip(raw / (raw + 1.0e-11), 0.0, 1.0)
    freeze = 1.0 - part
    fraction = share * part[:, :, None]
    movable = np.clip(d, -9.0, 3.5)
    importance = w * (0.45 + 0.55 * ramp(part, 0.04, 0.30))
    gain = np.zeros((N, 24))
    ix = np.arange(24)
    for _ in range(4):
        jet = fraction * 10.0 ** (gain[:, None, :] / 10.0)
        p = jet.sum(axis=2) + freeze
        err = importance * (movable - db(p))
        J = jet * (importance / p)[:, :, None]
        M = J.transpose(0, 2, 1) @ J
        M[:, ix, ix] += 0.115
        rhs = np.einsum("nbj,nb->nj", J, err) - gain * 0.068
        step = np.linalg.solve(M, rhs[..., None])[..., 0]
        gain += step.clip(-4.0, 3.0) * 0.91
        cap = 2.0 + 3.3 * friction
        gain = np.clip(gain, -12.0, cap)
    return gain


def feedback(c, m, stats, *, block=420):
    available = support(c, m)
    d, w, part, fric = targets(c, m, stats)
    gain = np.zeros((len(c), 24))
    for i in range(0, len(c), block):
        j = min(i + block, len(c))
        if not np.any(available[i:j] > 0.01):
            continue
        k = max(0, i - 8)
        sl = slice(k, min(j + 8, len(c)))
        solution = broad_solve(radiation(c[sl]), d[sl], w[sl], part[sl], fric[sl])
        gain[i:j] = solution[i - k : j - k]
    # Limit step changes to time scales resolved by the observations.
    gain = smooth(gain, 1.34) * available[:, None]
    # Coherent recruitment in weak transitions has a separate derivative.
    # Do not assign a missing fundamental to noisy flow or create phonation.
    R, P, Q = read_pilots(c, stats)
    D = smooth(P[:, 0, :, -1].mean(axis=0), 1.10)
    Y = smooth(P[:, 1, :, -1].mean(axis=0), 1.32)
    G = smooth(R[:, -1], 1.12)
    floor = smooth(G, 8.0) * 6.0e-4 + 2.0e-9
    d1 = db(G + floor) - db(D + floor)
    d2 = db(G + floor) - db(Y + floor)
    same = 1.0 - ramp(abs(d1 - d2), 0.35, 3.8)
    drive = 0.56 * d1 + 0.44 * d2
    J = smooth(Q[0, :, -1], 1.2) / (D + floor)
    stable = ramp(c[:, 3], 1.0e-4, 0.027) * ramp(J, 0.24, 0.74) * available
    register = 1.0 - ramp(c[:, 3], 0.31, 0.56)
    exposure = np.where(drive > 0.0, register, 1.0)
    gain_c = exposure * same * stable * np.clip(drive, -3.0, 3.0)
    # A shorter correction for reliable edges. Only existing oscillators.
    return gain, smooth(gain_c, 0.82)


def candidate(c, gain, recruitment, *, strength=0.88, edge=0.55):
    if not (0 <= strength <= 1.25 and 0 <= edge <= 1.0):
        raise ValueError("Out-of-range strengths")
    out = apply(c, gain, strength)
    out[:, 3] = np.minimum(
        np.maximum(0.7, c[:, 3]), c[:, 3] * 10.0 ** (edge * recruitment / 20.0)
    )
    return out


def optimize(c, measures, stats):
    gain, activity = feedback(c, measures, stats)
    # The selected R14 "broad" candidate, including the glottal boost limit.
    gain[:, :2] = np.minimum(gain[:, :2], 0.18)
    result = candidate(c, gain, activity, strength=0.78, edge=0.45)
    allowed = np.zeros(c.shape[1], dtype=bool)
    allowed[3] = True
    allowed[48:72] = True
    if not np.array_equal(c[:, ~allowed], result[:, ~allowed]):
        raise RuntimeError("Frozen articulation changed")
    if not np.array_equal(c[:, 3] > 0, result[:, 3] > 0):
        raise RuntimeError("Voicing boundaries changed")
    return result
