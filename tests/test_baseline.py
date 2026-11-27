import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from bline import Ext2XS, HOP, RATE, enhance
from bline.__main__ import main


class BaselineTests(unittest.TestCase):
    def test_partial_hop_and_silence(self):
        signal = np.zeros((4, 2 * HOP + 13))
        np.testing.assert_array_equal(enhance(signal), np.zeros(signal.shape[1]))
        self.assertEqual(enhance(signal[:, :0]).size, 0)

    def test_future_suffix_does_not_change_hop_prefix(self):
        rng = np.random.default_rng(27)
        pcm = rng.normal(0, .035, (4, 12, HOP))
        changed = pcm.copy()
        changed[:, 8:] *= -2

        def run(samples):
            stream = Ext2XS()
            return np.stack([stream.process_hop(t, h) for t, h in enumerate(samples.transpose(1, 0, 2))])

        np.testing.assert_array_equal(run(pcm)[:8], run(changed)[:8])

    def test_dropout_channel_is_excluded(self):
        rng = np.random.default_rng(31)
        hop = rng.normal(0, .05, (4, HOP))
        stream = Ext2XS()
        for t in range(3):
            stream.process_hop(t, hop)
        hop[1] = 0
        for t in range(3, 6):
            stream.process_hop(t, hop)
        self.assertFalse(stream.active[1])
        np.testing.assert_array_equal(stream.field[:, 1], 0.)

    def test_cli_mono_keeps_sample_count(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "in.wav"
            destination = Path(folder) / "out.wav"
            with wave.open(str(source), "wb") as stream:
                stream.setparams((4, 2, RATE, 0, "NONE", "not compressed"))
                stream.writeframes(np.zeros((HOP + 9, 4), dtype="<i2").tobytes())
            main([str(source), str(destination)])
            with wave.open(str(destination), "rb") as stream:
                self.assertEqual((stream.getnchannels(), stream.getframerate(), stream.getnframes()),
                                 (1, RATE, HOP + 9))


if __name__ == "__main__":
    unittest.main()
