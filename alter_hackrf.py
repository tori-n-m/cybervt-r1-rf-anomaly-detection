"""Create labeled, file-only alterations of an existing HackRF IQ recording."""

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_iq import IQ_DTYPE, load_capture


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def alter(samples, rate, scenario, start, stop, tone_hz, shift_hz, ratio, phase):
    """Modify [start, stop) only; return a distinct complex64 array."""
    changed = samples.copy()
    indices = np.arange(stop - start, dtype=np.float64)
    segment = samples[start:stop]
    if scenario == "tone_interference":
        rms = float(np.sqrt(np.mean(np.abs(segment.astype(np.complex128)) ** 2)))
        if rms == 0:
            raise ValueError("tone injection needs a nonzero source segment")
        changed[start:stop] += ratio * rms * np.exp(1j * (2 * np.pi * tone_hz * indices / rate + phase))
    elif scenario == "frequency_shift":
        changed[start:stop] *= np.exp(1j * 2 * np.pi * shift_hz * indices / rate)
    elif scenario == "dropout":
        changed[start:stop] = 0
    else:
        raise ValueError("unknown alteration")
    return changed.astype(IQ_DTYPE)


def window_labels(count, rate, start, stop):
    width = round(0.1 * rate)
    for left in range(0, count, width):
        right = min(left + width, count)
        overlap = max(0, min(right, stop) - max(left, start))
        yield {"start_sample": left, "stop_sample_exclusive": right,
               "start_seconds": left / rate, "altered_fraction": overlap / (right - left),
               "label": "altered" if overlap else "unchanged"}


def compare_plot(original, changed, rate, start, stop, scenario, target):
    width = round(0.1 * rate)
    count = len(original) // width
    times = np.arange(count) * width / rate
    power_a, power_b = [np.mean(np.abs(x[:count*width].reshape(count, width).astype(np.complex128)) ** 2, axis=1)
                        for x in (original, changed)]
    # Compare the same event region in the two files, with a fixed FFT size.
    nfft = min(16384, stop - start)
    taper = np.hanning(nfft)
    freq = np.fft.fftshift(np.fft.fftfreq(nfft, d=1 / rate)) / 1000
    spectra = [np.abs(np.fft.fftshift(np.fft.fft(x[start:start+nfft] * taper))) ** 2
               for x in (original, changed)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    for values, name, color in ((power_a, "Original recording", "#267b7b"),
                                (power_b, "Altered copy", "#861f41")):
        axes[0].plot(times + 0.05, 10 * np.log10(np.maximum(values, 1e-20)), label=name, color=color)
    axes[0].axvspan(start / rate, stop / rate, color="#d8aa55", alpha=0.2, label="Alteration interval")
    axes[0].set(xlabel="Time (s)", ylabel="Mean power (dB, arbitrary reference)")
    axes[0].legend(fontsize=8)
    for values, name, color in zip(spectra, ("Original recording", "Altered copy"), ("#267b7b", "#861f41")):
        axes[1].plot(freq, 10 * np.log10(np.maximum(values, 1e-20)), label=name, color=color, alpha=0.8)
    axes[1].set(xlabel="Offset from recorded center frequency (kHz)", ylabel="FFT power (dB, arbitrary reference)")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"HackRF recording + synthetic {scenario.replace('_', ' ')}")
    fig.savefig(target, dpi=150)
    plt.close(fig)


def build(source, out, start_seconds=1.0, duration_seconds=1.0, tone_hz=80000.0,
          shift_hz=20000.0, ratio=0.75, seed=42):
    source, out = Path(source), Path(out)
    if out.exists():
        raise ValueError("output directory already exists; choose a new directory")
    values = (start_seconds, duration_seconds, tone_hz, shift_hz, ratio)
    if not all(math.isfinite(v) for v in values) or start_seconds < 0 or duration_seconds <= 0 or ratio <= 0:
        raise ValueError("use finite parameters, nonnegative start, positive duration and tone ratio")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    samples, rate = load_capture(source)
    metadata = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata.get("source") != "HackRF One receive-only":
        raise ValueError("input must be an original HackRF One receive-only recording")
    if not (0 < abs(tone_hz) < rate / 2 and 0 < abs(shift_hz) < rate / 2):
        raise ValueError("nonzero tone and shift offsets must lie strictly inside Nyquist")
    start, stop = round(start_seconds * rate), round((start_seconds + duration_seconds) * rate)
    if round(0.1 * rate) < 4 or stop > len(samples) or stop - start < 32 or len(samples) < round(0.1 * rate):
        raise ValueError("alteration must span at least 32 samples and fit inside a usable recording")
    parent_hash = sha256(source)
    parent_metadata_hash = sha256(source.with_suffix(".json"))
    phase = float(np.random.default_rng(seed).uniform(-np.pi, np.pi))
    provenance = {"path": source.as_posix(), "iq_sha256": parent_hash,
                  "metadata_sha256": parent_metadata_hash, "sample_rate_hz": rate,
                  "sample_count": len(samples), "center_frequency_hz": metadata.get("center_frequency_hz")}
    manifest = {"schema_version": 1, "purpose": "controlled file-only signal anomalies",
                "claim": "Synthetic alterations of recorded FM; malicious intent and detector performance unverified.",
                "source": provenance, "seed": seed, "variants": []}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hackrf-alter-", dir=out.parent) as scratch:
        staging = Path(scratch) / "finished"
        staging.mkdir()
        for scenario in ("tone_interference", "frequency_shift", "dropout"):
            changed = alter(samples, rate, scenario, start, stop, tone_hz, shift_hz, ratio, phase)
            if not np.isfinite(changed).all():
                raise ValueError("alteration produced non-finite samples")
            if not np.array_equal(changed[:start], samples[:start]) or not np.array_equal(changed[stop:], samples[stop:]):
                raise AssertionError("samples outside the event changed")
            params = {"start_sample": start, "stop_sample_exclusive": stop,
                      "start_seconds": start / rate, "stop_seconds": stop / rate}
            if scenario == "tone_interference":
                params.update(offset_hz=tone_hz, amplitude_to_event_rms=ratio, phase_rad=phase)
            elif scenario == "frequency_shift":
                params.update(offset_hz=shift_hz, spectral_wrap="Discrete-time frequency translation wraps at Nyquist; no filtering applied.")
            else:
                params["replacement"] = "complex zero"
            iq_path = staging / f"{scenario}.iq"
            changed.tofile(iq_path)
            sidecar = dict(metadata)
            sidecar.update(source="HackRF recording with synthetic alteration", parent=provenance,
                           scenario=scenario, alteration=params, raw_file=None, capture_log=None,
                           processing=metadata.get("processing", "") + "; file-only synthetic alteration",
                           rail_fraction=None, rail_fraction_note="Original ADC rail fraction does not describe altered samples.")
            iq_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8", newline="\n")
            labels = list(window_labels(len(samples), rate, start, stop))
            with (staging / f"{scenario}-labels.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(labels[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(labels)
            compare_plot(samples, changed, rate, start, stop, scenario, staging / f"{scenario}.png")
            # Reload the serialized output through the normal receiver-file reader.
            loaded, loaded_rate = load_capture(iq_path)
            if loaded_rate != rate or not np.array_equal(loaded, changed):
                raise AssertionError("saved IQ round-trip failed")
            manifest["variants"].append({"scenario": scenario, "iq_file": iq_path.name,
                "iq_sha256": sha256(iq_path), "metadata_sha256": sha256(iq_path.with_suffix(".json")),
                "parameters": params, "changed_sample_count": int(np.count_nonzero(changed != samples)),
                "altered_windows": sum(row["label"] == "altered" for row in labels), "total_windows": len(labels),
                "outside_event_identical": True, "round_trip_verified": True})
        if sha256(source) != parent_hash or sha256(source.with_suffix(".json")) != parent_metadata_hash:
            raise AssertionError("original recording changed during preparation")
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.rename(staging, out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-seconds", type=float, default=1)
    parser.add_argument("--duration-seconds", type=float, default=1)
    parser.add_argument("--tone-hz", type=float, default=80000)
    parser.add_argument("--shift-hz", type=float, default=20000)
    parser.add_argument("--tone-ratio", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        manifest = build(args.source, args.out, args.start_seconds, args.duration_seconds,
                         args.tone_hz, args.shift_hz, args.tone_ratio, args.seed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Created {len(manifest['variants'])} labeled copies in {args.out}; original unchanged.")


if __name__ == "__main__":
    main()
