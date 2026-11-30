"""Fit feature thresholds from recordings you have identified as normal."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from analyze_iq import analyze, load_capture
from detector import capture_settings, fit_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True, help="new model JSON file")
    parser.add_argument("--band-hz", type=float, default=9000)
    args = parser.parse_args()
    if not math.isfinite(args.band_hz):
        parser.error("--band-hz must be finite")
    if args.out.exists():
        parser.error("--out already exists. Choose a new model name")
    powers, fractions, sources = [], [], []
    settings = None
    try:
        for path in args.captures:
            samples, sample_rate = load_capture(path)
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if metadata.get("injected_interference") is not None:
                raise ValueError("normal training input is labeled as containing an anomaly")
            current = capture_settings(metadata, sample_rate)
            if settings is not None and settings != current:
                raise ValueError("normal recordings must share sample rate, source, tuning, gains, and processing")
            settings = current
            _, power, fraction, _, _ = analyze(samples, sample_rate, args.band_hz)
            powers.extend(power)
            fractions.extend(fraction)
            sources.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        model = fit_model(powers, fractions, settings["sample_rate_hz"], args.band_hz, [])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    model["training_files"] = sources
    model["capture_settings"] = settings
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(f"Fitted {len(powers)} normal windows from {len(sources)} recordings. Saved {args.out}")


if __name__ == "__main__":
    main()
