"""Frozen R14 room and directional near-field microphone, in SI units."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import fft, signal

RATE = 48_000
C = 343.0
SIDES = np.array([6.31, 4.73, 3.07])
MOUTH = np.array([2.12, 1.84, 1.51])
FORWARD = np.array([0.966, 0.26, -0.10])
FORWARD /= np.linalg.norm(FORWARD)
LATERAL = np.cross([0, 0, 1], FORWARD)
LATERAL /= np.linalg.norm(LATERAL)
# Energy absorbed at the two x walls, two y walls, floor and ceiling at DC.
ABSORPTION = np.array([[0.112, 0.145], [0.182, 0.128], [0.105, 0.179]])
HORIZON = 0.90


@dataclass(frozen=True)
class RoomProfile:
    size: float = 1.25
    distance_m: float = 0.235
    damping: float = 0.78
    bass_loss: float = 0.022

    def geometry(self):
        # Fixed mouth height. The horizontal dimensions scale together while
        # the ceiling height changes half as much in relative terms.
        sides = SIDES * np.array([self.size, self.size, 1 + 0.50 * (self.size - 1)])
        mouth = MOUTH * np.array([self.size, self.size, 1.0])
        return sides, mouth


def _axis(
    axis: int,
    mic: np.ndarray,
    maximum_m: float,
    damping: float,
    sides: np.ndarray = SIDES,
    mouth: np.ndarray = MOUTH,
):
    """Unfold one pair of walls, tracking which wall is hit at each bounce."""
    length = sides[axis]
    limit = int(np.ceil(maximum_m / length)) + 1
    cell = np.arange(-limit, limit + 1)
    order = np.abs(cell)
    parity = 1 - 2 * (order % 2)
    pos = cell * length + np.where(parity == 1, mouth[axis], length - mouth[axis])
    hits0, hits1 = (order + (cell < 0)) // 2, (order + (cell > 0)) // 2
    reflect = (1.0 - ABSORPTION[axis]) ** (0.5 * damping)
    gain = reflect[0] ** hits0 * reflect[1] ** hits1
    return mic[axis] - pos, order, parity, gain


def _shelf(corner_hz: float, loss: float) -> np.ndarray:
    """Unit-DC passive shelf, with a lossy high-frequency pressure response."""
    pole = np.exp(-2 * np.pi * corner_hz / RATE)
    return np.array([1 - loss * pole, -(1 - loss) * pole, 0, 1, -pole, 0])


def wall_filter(profile: RoomProfile) -> np.ndarray:
    """Per-reflection pressure attenuation. This does not touch the direct path."""
    sections = [_shelf(1100.0, 0.020 * profile.damping)]
    if profile.bass_loss:
        # Subtract a small passive one-pole lowpass contribution at the
        # boundary. At DC the added pressure multiplier is 1 - bass_loss.
        pole = np.exp(-2 * np.pi * 390.0 / RATE)
        sections.append(
            np.array([1 - profile.bass_loss * (1 - pole), -pole, 0, 1, -pole, 0])
        )
    sections.append(_shelf(4200.0, 0.067 * profile.damping))
    return np.vstack(sections)


def _deposit(bank, order, time_samples, amplitudes):
    # Four-point Lagrange fractional delays avoid quantising reflections to
    # whole samples. The first echo is several milliseconds after the direct path.
    start = np.floor(time_samples).astype(int)
    f = time_samples - start
    weights = (
        -f * (1 - f) * (2 - f) / 6,
        (1 + f) * (1 - f) * (2 - f) / 2,
        (1 + f) * f * (2 - f) / 2,
        -(1 + f) * f * (1 - f) / 6,
    )
    for k, weight in enumerate(weights, -1):
        for channel, amplitude in enumerate(amplitudes):
            np.add.at(bank[channel], (order, start + k), amplitude * weight)


def _convolve_into(x: np.ndarray, h: np.ndarray, out: np.ndarray) -> None:
    """Causal overlap-add with a fixed work area even for a full performance."""
    size = fft.next_fast_len(max(131072, 2 * len(h)), real=True)
    step = size - len(h) + 1
    transfer = fft.rfft(h, size)
    out.fill(0)
    for start in range(0, len(out), step):
        end = min(start + size, len(out))
        block = fft.rfft(x[start : start + step], size)
        out[start:end] += fft.irfft(block * transfer, size)[: end - start]


UP = np.cross(FORWARD, LATERAL)
UP /= np.linalg.norm(UP)


def coefficients(beta, tilt, dist):
    """Return the far and low-frequency limits and the transition rate.

    A virtual microphone aligned with the direct ray rotated toward +z by
    tilt degrees.  Ratio of (1-beta)+beta*mu*(1+c/(r*s)) to the same
    response evaluated for the actual direct arrival at distance dist.
    The direct term includes the physically implied on-axis normalization.
    """
    if not (0 < beta <= 1 and abs(tilt) < 80 and dist > 0):
        raise ValueError("Invalid first-order microphone")
    u, v = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
    normal = 1.0 - beta + beta * u
    far = np.array([1.0 - beta, beta * u, beta * v]) / normal
    low = np.array([1.0, v / u])
    omega = beta * u * C / (dist * normal)
    return far, low, float(omega)


def project(moment, settings, beta=0.38, tilt=0.0, *, spherical=True):
    if moment.ndim != 2 or moment.shape[0] != 5:
        raise ValueError("Expected five directional moments")
    far, low, omega = coefficients(beta, tilt, settings.distance_m)
    h = np.einsum("i,ij->j", far, moment[:3])
    if spherical:
        difference = np.einsum("i,ij->j", low, moment[3:]) - h
        # Bilinear transform of omega / (s + omega), evaluated on the
        # path response before the dry waveform is ever introduced.
        a = omega / (2 * RATE + omega)
        h += signal.lfilter([a, a], [1.0, 2 * a - 1], difference)
    h[-1920:] *= np.linspace(1.0, 0.0, 1920)
    return h


def moments(settings):
    """Five moments of the same reflections as src.room, before time taper.

    For each delay and reflection order sum contributions multiplied by
    1, forward cosine, up cosine, and the latter two times r0/r.
    """
    sides, mouth = settings.geometry()
    r0 = settings.distance_m
    mic = mouth + r0 * FORWARD
    radius = C * HORIZON + r0
    length = round(RATE * HORIZON) + 4
    order_max = int(np.ceil(radius * np.linalg.norm(1.0 / sides))) + 3
    bank = np.zeros((10, order_max + 1, length), dtype=np.float32)
    x, y, z = (
        _axis(i, mic, radius, settings.damping, sides, mouth) for i in range(3)
    )
    dy, dz = y[0][:, None], z[0][None, :]
    init = dy**2 + dz**2
    y_order = y[1][:, None] + z[1][None, :]
    y_gain = y[3][:, None] * z[3][None, :]
    forward = dy * FORWARD[1] + dz * FORWARD[2]
    vertical = dy * UP[1] + dz * UP[2]
    source = dy * y[2][:, None] * FORWARD[1] + dz * z[2][None, :] * FORWARD[2]
    count = 0
    max_order = 0
    first = np.inf
    for dx, ox, parity, gain in zip(*x, strict=True):
        d2 = dx**2 + init
        ok = (d2 < radius**2) & ((y_order + ox) > 0)
        if not ok.any():
            continue
        r = np.sqrt(d2[ok])
        order = y_order[ok] + ox
        arrival = (r - r0) / C
        face = (dx * FORWARD[0] * parity + source[ok]) / r
        a = (dx * FORWARD[0] + forward[ok]) / r
        b = (dx * UP[0] + vertical[ok]) / r
        near = r0 / r
        radiation = near * gain * y_gain[ok]
        beam = radiation * (0.64 + 0.36 * face)
        angles = [1.0, a, b, a * near, b * near]
        amplitudes = [g * k for g in (radiation, beam) for k in angles]
        _deposit(bank, order, arrival * RATE, amplitudes)
        count += len(r)
        max_order = max(max_order, int(order.max()))
        first = min(first, float(arrival.min()))
    # Exactly the same per-bounce wall filter as the reference solver.
    coat = wall_filter(settings)
    response = np.zeros((10, length))
    for n in range(max_order, 0, -1):
        response = signal.sosfilt(coat, response + bank[:, n])
    del bank
    omni, focused = response[:5], response[5:]
    pole = np.exp(-2 * np.pi * 1650.0 / RATE)
    h = focused + signal.lfilter([1 - pole], [1, -pole], omni - focused, axis=1)
    h = signal.sosfilt(signal.butter(2, 70, fs=RATE, btype="highpass", output="sos"), h)
    return h, {
        "paths": count,
        "max_reflection_order": max_order,
        "first_reflection_ms": first * 1000,
        "mouth_distance_m": r0,
        "mic_xyz_m": mic.tolist(),
    }


@lru_cache(maxsize=1)
def impulse():
    profile = RoomProfile()
    m, info = moments(profile)
    return project(m, profile, beta=0.75, tilt=0.0), info["first_reflection_ms"]


def echo(x):
    y = np.empty_like(x)
    _convolve_into(x, impulse()[0], y)
    return y


def with_reflections(x):
    y = echo(x)
    y[: int(impulse()[1] * RATE / 1000) - 1] = 0
    y += x
    peak = np.max(np.abs(y))
    return y * min(1.0, 0.98 / peak) if peak > 0 else y
