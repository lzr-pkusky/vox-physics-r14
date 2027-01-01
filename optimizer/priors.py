"""R14 projections for flow, weak releases and inward air. No waveforms are stored."""
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d

VERSION = 1

def ramp(x, a, b):
    y = np.clip((x - a) / (b - a), 0, 1)
    return y * y * (3.0 - 2.0 * y)


def unit_variance():
    # Average squared magnitude for a unit-variance input. Filter coefficients
    # match the four flow sites in the physical model, before pressure supply.
    fs = 192000.0
    z = np.exp(-2j * np.pi * np.arange(96000) / fs)

    def lp(f):
        a = 1.0 - np.exp(-2 * np.pi * f / fs)
        return a / (1.0 - (1.0 - a) * z)

    specs = [
        (60.0, 350.0, 4),
        (240.0, 950.0, 3),
        (600.0, 2750.0, 3),
        (1400.0, 6200.0, 3),
    ]
    return np.array(
        [np.mean(abs((1.0 - lp(f)) * lp(h) ** n) ** 2) for f, h, n in specs]
    )


def conditional(c, trace, max_share=0.12, *, time_sigma=0.82):
    if not 0.0 < max_share < 1.0:
        raise ValueError("Invalid aspiration fraction")
    raw = trace["raw_flow_m3_s"]
    respiratory = trace["respiratory_flow_m3_s"]
    through = gaussian_filter1d(np.maximum(raw, 0.0) + np.abs(respiratory), time_sigma)
    target = (through + 2.0e-6) * max_share
    var = c[:, 48:52] ** 2 * unit_variance()
    relative = var.sum(1) / (target**2)
    # Smooth norm projection. Leave ordinary weak noise unchanged. The
    # inverse works on variances and does not read the eddy stream itself.
    log = -0.25 * np.log1p(relative**2)
    log = gaussian_filter1d(log, 0.72) * ramp(c[:, 1], 30.0, 164.0)
    out = c.copy()
    out[:, 48:52] *= np.exp(log)[:, None]
    return out


def _smooth(x, sigma):
    return ndi.gaussian_filter1d(x, sigma, mode="nearest")


def _clusters(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _validate(c, e, scope):
    if (
        c.ndim != 2
        or c.shape[1] != 74
        or not len(c)
        or not np.issubdtype(c.dtype, np.floating)
        or not np.isfinite(c).all()
    ):
        raise ValueError("Expected finite floating-point controls with 74 columns")
    if str(e["scope"]) != scope or int(e["version"]) != VERSION:
        raise ValueError("Incompatible support evidence")
    for key in (
        "eligible",
        "live",
        "trusted",
        "deficit",
        "strength",
        "prior",
        "f",
        "wet_gap",
    ):
        if np.shape(e[key]) != (len(c),) or not np.isfinite(e[key]).all():
            raise ValueError(f"Missing or invalid {key}")
    if np.any((e["strength"] < 0) | (e["strength"] > 1)) or np.any(
        (e["deficit"] < 0) | (e["deficit"] > 5)
    ):
        raise ValueError("Invalid evidence range")


def refine(controls, evidence, *, audit=None):
    """Refine a 200 Hz control matrix using time-aligned aggregate evidence.

    The prior is the frozen score. If an earlier pass increased recruitment
    at an event, its contribution counts against the same upper bound.
    """
    e = evidence
    c = np.asarray(controls)
    _validate(c, e, "full")
    result = c.copy()
    # Keep every inactive frame, breath, held segment, labelled exclusion and
    # laryngeal switch fixed. Avoid lifting a changed register or new pitch.
    close = np.abs(1200 * np.log2(np.maximum(c[:, 0], 1) / np.maximum(e["f"], 1))) < 85
    active = (
        e["eligible"].astype(bool)
        & close
        & (c[:, 1] > 420.0)
        & (c[:, 3] > 0.001)
        & (c[:, 3] < 0.27)
    )
    trusted = active & e["trusted"].astype(bool)
    nearby = ndi.uniform_filter1d(trusted.astype(float), 5, mode="constant") > 0.32
    weight = np.where(trusted & nearby, e["strength"], 0.0)
    ratio = _smooth(weight * e["deficit"], 0.95) / np.maximum(
        0.55, _smooth(weight, 0.95)
    )
    grow = active & e["live"].astype(bool) & ndi.maximum_filter1d(trusted, 3)
    boost = np.minimum(4.0, 0.84 * np.where(grow, ratio, 0.0))
    # A closed mouth without a nasal vent tolerates less coherent flow.
    sealed = ramp(0.13 - c[:, 35], 0.0, 0.08) * (1 - ramp(c[:, 37], 0.03, 0.16))
    boost *= 1.0 - 0.5 * sealed
    # When the direct and reflected waves already fill the measured band,
    # leave headroom for constructive interference generated on a new take.
    boost *= 0.25 + 0.75 * ramp(e["wet_gap"], -0.45, 1.25)
    db = np.where(active, _smooth(boost, 0.78), 0.0)
    nominal = np.minimum(0.27, e["prior"] * 10.0 ** (db / 20.0))
    # Keep relative growth within the same bound if a prior pass changed the slit.
    target = np.maximum(c[:, 3], np.minimum(nominal, c[:, 3] * 10.0 ** (db / 20.0)))
    used = 20 * np.log10(np.maximum(target, 1.0e-6) / np.maximum(c[:, 3], 1.0e-6))
    included = active & (used > 0.15)
    # Reject isolated frame peaks and imperceptibly small interventions.
    for a, b in _clusters(included):
        if (
            (used[a:b] > 0.5).sum() < 2
            or used[a:b].max() < 0.65
            or trusted[a:b].sum() < 2
            or np.median(e["wet_gap"][a:b]) < 0.35
        ):
            included[a:b] = False
            continue
        if audit is not None:
            audit.append(
                {
                    "start_s": int(a) * 0.005,
                    "stop_s": int(b) * 0.005,
                    "max_recruitment_db": float(used[a:b].max()),
                    "frames": int(b - a),
                }
            )
    result[included, 3] = target[included]
    return result


def project(c, *, factor=0.91, t=None, exclude=()):
    """Return new controls. Optional gaps are protected by 120 ms per side."""
    if c.shape != (len(c), 74) or not 0.85 <= factor <= 1.0:
        raise ValueError("Expected a 74-column layered score and mild reduction")
    out = c.copy()
    x = np.clip(-c[:, 1] / 136.0, 0.0, 1.0)
    opening = x * x * (3.0 - 2.0 * x)
    opening[c[:, 3] > 1.0e-5] = 0.0
    if t is not None and np.shape(t) != (len(c),):
        raise ValueError("Expected a time for every control")
    for left, right in exclude:
        if t is None:
            raise ValueError("Need absolute control times when excluding windows")
        opening[(t >= left - 0.12) & (t <= right + 0.12)] = 0.0
    out[:, 62:69] *= 1.0 - (1.0 - factor) * opening[:, None]
    return out

def initialize(c, trace, evidence=None):
    x = conditional(c, trace)
    if evidence is not None:
        x = refine(x, evidence)
    return project(x, factor=0.91).astype("f").astype(float)
