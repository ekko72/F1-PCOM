"""Run the baseline on synchronous four-channel 16 kHz, 16-bit PCM WAV."""

import argparse
from pathlib import Path
import wave

import numpy as np

from . import RATE, enhance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        with wave.open(str(args.input), "rb") as stream:
            if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (4, RATE, 2):
                parser.error("input must be four-channel 16 kHz, 16-bit PCM WAV")
            source = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        pcm = source.reshape(-1, 4).T.astype(np.float64) / 32768.0
        result = enhance(pcm)
        samples = np.clip(np.rint(result * 32768.0), -32768, 32767).astype("<i2")
        with args.output.open("xb") as destination, wave.open(destination, "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            stream.writeframes(samples.tobytes())
    except (OSError, ValueError, wave.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
