"""Generate short complex IQ recordings entirely in software."""

import argparse
import json
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48_000
DURATION = 3
SIGNAL_HZ = 3_000
INTERFERENCE_HZ = 9_000


def tone(frequency, time):
    return np.exp(2j * np.pi * frequency * time)


def write_capture(directory, name, samples, seed, interference=None):
    iq_path = directory / f"{name}.iq"
    iq_path.write_bytes(samples.astype("<c8").tobytes())
    metadata = {
        "format": "cf32_le",
        "sample_rate_hz": SAMPLE_RATE,
        "sample_count": len(samples),
        "source": "synthetic",
        "seed": seed,
        "signal_hz": SIGNAL_HZ,
        "injected_interference": interference,
    }
    iq_path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("captures"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)

    time = np.arange(SAMPLE_RATE * DURATION) / SAMPLE_RATE
    carrier = 0.5 * tone(SIGNAL_HZ, time)
    rng = np.random.default_rng(args.seed)
    for name in ("normal", "interference"):
        # Draw separate noise for each recording.
        noise = 0.03 * (rng.normal(size=time.size) + 1j * rng.normal(size=time.size))
        samples = carrier + noise
        truth = None
        if name == "interference":
            active = (time >= 1) & (time < 2)
            samples[active] += 0.2 * tone(INTERFERENCE_HZ, time[active])
            truth = {"start_s": 1, "end_s": 2, "frequency_hz": INTERFERENCE_HZ}
        write_capture(args.out, name, samples, args.seed, truth)
    print(f"Wrote two IQ recordings and metadata to {args.out}")


if __name__ == "__main__":
    main()
