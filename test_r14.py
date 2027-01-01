"""Offline checks. Only the synthetic vowels are rendered."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

import demo
import optimizer
from optimizer import priors
import r14
import room


class R14Tests(unittest.TestCase):
    def test_distributed_score(self):
        path = r14.R14_SCORE
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),
                         "23942872ee0fd084ce95c3f54e7c88cfccbd5ca242ac916ce034e4cee8fd3551")
        x, n, _, _ = r14.read_score(path)
        self.assertEqual(x.shape, (38741, 74))
        self.assertEqual(n, 9297641)
        with self.assertRaises(ValueError):
            r14.render(path, "dry.wav", trace=path)

    def test_demo_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            score = Path(directory) / "example.npz"
            wav = score.with_suffix(".wav")
            demo.save(score, demo.controls())
            prior = r14.read_score(score)
            y, trace = r14.simulate(score, telemetry=True)
            self.assertEqual(len(y), 144000)
            self.assertEqual(len(trace), 46)
            self.assertTrue(all(v.shape == (600,) for v in trace.values()))
            self.assertLess(trace["respiratory_flow_m3_s"][30:50].mean(), 0)
            self.assertGreater(trace["net_flow_m3_s"][140:190].mean(), 0)
            paired = r14.solve(*prior, jet_seed=prior[2])[0]
            np.testing.assert_allclose(y, paired, rtol=1e-6, atol=1e-10)
            r14.render(score, wav)
            self.assertEqual(sf.info(wav).subtype, "PCM_24")
            dry, rate = sf.read(wav)
            self.assertEqual(rate, 48000)
            np.testing.assert_allclose(dry, y * (0.84 / np.max(np.abs(y))), atol=2**-23)

    def test_reject_invalid_geometry(self):
        x = demo.controls()[:2].copy()
        x[0, 4] = 0.0
        with self.assertRaises(ValueError):
            r14.solve(x, 480, 321, 0.032)

    def test_release_and_breath_gates(self):
        c = demo.controls()[:20].astype(float)
        c[:, 1] = 700
        c[:, 3] = 0.12
        c[0, 3] = 0
        c[1, 1] = -90
        ones = np.ones(len(c))
        e = dict(version=1, scope="full", eligible=ones, live=ones, trusted=ones,
                 strength=ones, deficit=ones * 2, wet_gap=ones * 2,
                 prior=c[:, 3], f=c[:, 0])
        updated = priors.refine(c, e)
        np.testing.assert_array_equal(c[:2], updated[:2])
        self.assertTrue(np.all(updated[4:, 3] > c[4:, 3]))
        self.assertEqual(np.flatnonzero((c != updated).any(0)).tolist(), [3])

    def test_room_and_short_fit(self):
        pulse = np.zeros(4800)
        pulse[0] = 0.1
        wet = room.with_reflections(pulse)
        np.testing.assert_array_equal(wet[:380], pulse[:380])
        self.assertGreater(np.max(abs(wet[380:])), 0.0)
        x = demo.controls()[:180].astype(float)
        prior = (x, len(x) * 240, 1401, 0.032)
        reference = r14.solve(*prior)[0] / optimizer.fit.LEVEL
        with self.assertRaises(ValueError):
            optimizer.calibrate(prior, reference, song=True)
        x[:, 3] *= 1.18
        result = optimizer.calibrate(prior, reference)
        changed = set(np.flatnonzero((result != x.astype("f")).any(0)))
        self.assertTrue(changed and changed <= {3, *range(48, 72)})
        np.testing.assert_array_equal(result[:, 3] > 0, x[:, 3] > 0)


if __name__ == "__main__":
    unittest.main()
