"""A synthetic breath followed by an a–i–u gesture at one tension setting."""

from pathlib import Path

import numpy as np

from r14 import CONTROL_HZ, FIELDS, SAMPLE_HZ, render, write_score

# Hand-drawn cross sections in cm², from larynx to lips. These are illustrative
# tract shapes, independent of recordings, fitted performances and MRI meshes.
AREAS = {
    "a": [0.62, 0.94, 1.5, 0.85, 0.47, 0.80, 1.60, 3.75, 5.80, 6.55, 5.20, 4.60],
    "i": [0.65, 1.15, 2.5, 4.30, 5.68, 5.10, 3.45, 1.05, 0.32, 0.24, 1.20, 2.50],
    "u": [0.61, 1.10, 2.3, 3.65, 2.85, 1.32, 0.60, 0.81, 2.50, 3.80, 1.75, 0.26],
}


def ramp(t, start, end):
    a = np.clip((t - start) / (end - start), 0, 1)
    return a * a * (3 - 2 * a)


def controls():
    t = np.arange(3 * CONTROL_HZ) / CONTROL_HZ
    x = np.zeros((len(t), len(FIELDS)), dtype=np.float32)
    inhale = ramp(t, 0.05, 0.14) - ramp(t, 0.25, 0.38)
    voiced = ramp(t, 0.49, 0.60) - ramp(t, 2.70, 2.86)
    x[:, 0] = 220                            # tension calibration, Hz
    x[:, 1] = 820 * voiced - 115 * inhale    # driving pressure, Pa
    x[:, 2] = 0.58                           # adduction
    x[:, 3] = 0.75 * voiced                  # coherent fraction

    def shape(name):
        nodes = AREAS[name]
        return np.interp(np.linspace(0, 1, 32), np.linspace(0, 1, len(nodes)), nodes)

    ai = ramp(t, 1.08, 1.32)[:, None]
    iu = ramp(t, 1.86, 2.10)[:, None]
    x[:, 4:36] = (1 - ai) * shape("a") + (ai - iu) * shape("i") + iu * shape("u")
    x[:, 36:42] = [15.6, 0.012, 0.10, 0.06, 0.18, 0.09]
    x[:, 42:48] = [0.40, 0.23, 0.10, 0.064, 0.077, 0.082]
    # Four low-level stochastic jets at the glottis. The energy budget is nonlinear.
    x[:, 48:52] = inhale[:, None] * [14e-6, 12e-6, 4e-6, 1e-6]
    x[:, 72:74] = [0.18, 0.12]
    return x


def save(path, x):
    write_score(path, x, len(x) * (SAMPLE_HZ // CONTROL_HZ), 1401, 0.032)


if __name__ == "__main__":
    out = Path("out")
    out.mkdir(exist_ok=True)
    save(out / "vowels.npz", controls())
    render(out / "vowels.npz", out / "vowels.wav", out / "trace.npz")
