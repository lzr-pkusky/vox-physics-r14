"""Refine an aligned 74-column prior using the R14 broad-band optimizer."""

import argparse
from pathlib import Path
import numpy as np

from . import calibrate, fit, load_reference
from r14 import read_score, write_score, solve


def example():
    """Perturb a synthetic gesture, keeping the audio target independent of the pilot seeds."""
    from demo import controls
    x = controls().astype(float)
    params = (len(x) * 240, 1401, 0.032)
    target = solve(x, *params)[0] / fit.LEVEL
    x[:, 3] *= 1.18
    x[:, 48:52] *= 1.65
    return (x.astype("f").astype(float), *params), target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Use only generated vowels")
    source.add_argument("--prior", type=Path, help="Starting control score")
    parser.add_argument("--reference", type=Path, help="Aligned isolated voice WAV")
    parser.add_argument("--song", action="store_true", help="Enable original take's lead masks")
    parser.add_argument("--trace", type=Path, help="Earlier flow telemetry, if available")
    parser.add_argument("--features", type=Path, help="Measured t, rms, f0, sibilant arrays")
    parser.add_argument("--support", type=Path, help="Optional weak-release evidence")
    parser.add_argument("--output", type=Path, default=Path("out/refined.npz"))
    a = parser.parse_args()
    inputs = [p for p in (a.prior, a.reference, a.trace, a.features, a.support) if p]
    if a.output.suffix != ".npz" or a.output.resolve() in [p.resolve() for p in inputs]:
        parser.error("Write to a separate .npz path")
    if a.output.resolve() == (Path(__file__).resolve().parents[1] / "scores/R14.npz"):
        parser.error("The packaged score is read-only")
    if a.demo:
        if inputs or a.song:
            parser.error("The demo runs without external inputs or song masks")
        prior, reference = example()
    else:
        if not a.reference:
            parser.error("--prior requires --reference")
        prior = read_score(a.prior)
        reference = load_reference(a.reference, prior[1])
    evidence = None
    if a.support:
        with np.load(a.support, allow_pickle=False) as data:
            evidence = dict(data)
    refined = calibrate(prior, reference, song=a.song, trace=a.trace,
                        features=a.features, evidence=evidence)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_score(a.output, refined, *prior[1:])
    changed = np.flatnonzero(np.any(refined != prior[0].astype("f"), axis=0))
    print(f"{a.output}: {len(refined)} frames, changed columns {changed.tolist()}")
    if a.demo:
        for name, score in [("initial", prior[0]), ("refined", refined)]:
            audio = solve(score, *prior[1:])[0] / fit.LEVEL
            region = slice(28800, 129600)  # 0.60–2.70 s
            error = 20 * np.log10(np.linalg.norm(audio[region]) / np.linalg.norm(reference[region]))
            print(f"{name} voiced RMS relative to target: {error:+.3f} dB")


if __name__ == "__main__":
    main()
