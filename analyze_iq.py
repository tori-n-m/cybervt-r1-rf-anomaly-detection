"""Validate a short IQ file, plot it, and flag energy near a chosen frequency."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

IQ_DTYPE = np.dtype("<c8")  # Interleaved little-endian float32 I and Q.
WINDOW_SECONDS = 0.1
BAND_HALF_WIDTH_HZ = 150


def load_capture(path):
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("format") != "cf32_le":
        raise ValueError("metadata must describe the cf32_le sample format")
    sample_rate = metadata.get("sample_rate_hz")
    sample_count = metadata.get("sample_count")
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate_hz must be a positive integer")
    if type(sample_count) is not int or sample_count <= 0:
        raise ValueError("sample_count must be a positive integer")
    if path.stat().st_size != sample_count * IQ_DTYPE.itemsize:
        raise ValueError("IQ byte length does not match sample_count and format")
    samples = np.fromfile(path, dtype=IQ_DTYPE)
    if len(samples) != sample_count or not np.isfinite(samples).all():
        raise ValueError("IQ data is incomplete or contains non-finite values")
    return samples, sample_rate


def spectral_windows(samples, sample_rate):
    """Shared time and spectral features for all detectors."""
    window_size = round(WINDOW_SECONDS * sample_rate)
    if window_size < 4 or len(samples) < window_size:
        raise ValueError("capture must contain at least one usable 0.1 s window")

    window_count = len(samples) // window_size
    windows = samples[:window_count * window_size].reshape(window_count, window_size)
    frequency = np.fft.fftshift(np.fft.fftfreq(window_size, d=1 / sample_rate))
    # Taper each window to reduce spectral leakage caused by abrupt boundaries.
    fft = np.fft.fftshift(np.fft.fft(windows * np.hanning(window_size), axis=1), axes=1)
    power = np.abs(fft) ** 2
    mean_power = np.mean(np.abs(windows.astype(np.complex128)) ** 2, axis=1)
    start_times = np.arange(window_count) * window_size / sample_rate
    return start_times, mean_power, frequency, power


def analyze(samples, sample_rate, band_center_hz):
    if abs(band_center_hz) + BAND_HALF_WIDTH_HZ >= sample_rate / 2:
        raise ValueError("the detection band must be inside the sampled frequency range")
    times, mean_power, frequency, power = spectral_windows(samples, sample_rate)
    in_band = np.abs(frequency - band_center_hz) <= BAND_HALF_WIDTH_HZ
    total = power.sum(axis=1)
    band_fraction = np.divide(
        power[:, in_band].sum(axis=1), total, out=np.zeros_like(total), where=total > 0
    )
    return times, mean_power, band_fraction, frequency, power.mean(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="IQ file with a same-name JSON sidecar")
    parser.add_argument("--out", required=True, type=Path, help="report directory")
    parser.add_argument("--band-hz", type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--model", type=Path, help="JSON detector fitted by evaluate_detector.py")
    args = parser.parse_args()
    model = None
    if args.model:
        if args.band_hz is not None or args.threshold is not None:
            parser.error("--model supplies its own band and thresholds")
        from detector import load_model
        try:
            model = load_model(args.model)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        args.band_hz = model["band_hz"]
        args.threshold = model["maximum_band_fraction"]
    else:
        args.band_hz = 9_000 if args.band_hz is None else args.band_hz
        args.threshold = 0.02 if args.threshold is None else args.threshold
    if (not math.isfinite(args.band_hz) or not 0 <= args.threshold <= 1
            or (model is None and args.threshold == 0)):
        parser.error("use a finite band center and a threshold in (0, 1]")

    try:
        samples, sample_rate = load_capture(args.capture)
        if model and sample_rate != model["sample_rate_hz"]:
            raise ValueError("capture sample rate does not match the fitted model")
        if model and "capture_settings" in model:
            from detector import capture_settings
            metadata = json.loads(args.capture.with_suffix(".json").read_text(encoding="utf-8"))
            if capture_settings(metadata, sample_rate) != model["capture_settings"]:
                raise ValueError("capture tuning, gains, or processing do not match the fitted model")
        times, mean_power, scores, frequency, average_power = analyze(
            samples, sample_rate, args.band_hz
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    alerts = scores >= args.threshold
    reasons = np.where(alerts, "extra_band_power", "")
    if model:
        from detector import predict
        alerts, reasons = predict(model, mean_power, scores)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "windows.csv").open("w", newline="", encoding="utf-8") as report:
        writer = csv.writer(report)
        writer.writerow(["start_s", "mean_power", "band_power_fraction", "alert", "reason"])
        writer.writerows(zip(times, mean_power, scores, alerts.astype(int), reasons))

    fig, (waveform, spectrum, detector) = plt.subplots(3, 1, figsize=(8, 8))
    count = min(len(samples), max(1, round(sample_rate * 0.002)))
    waveform.plot(np.arange(count) * 1_000 / sample_rate, samples[:count].real)
    waveform.set(xlabel="Time (ms)", ylabel="I amplitude", title="First 2 ms of capture")
    spectrum.plot(frequency / 1_000, 10 * np.log10(np.maximum(average_power, 1e-20)))
    spectrum.set(xlabel="Frequency offset (kHz)", ylabel="FFT power (dB, uncalibrated)",
                 title="Average spectrum")
    detector.step(times, scores, where="post", label="Power fraction")
    detector.axhline(args.threshold, color="tab:red", linestyle="--", label="Threshold")
    detector.scatter(times[alerts], scores[alerts], color="tab:orange", label="Flagged window")
    detector.set(xlabel="Window start (s)", ylabel="Fraction of total power",
                 title=f"Detector band: {args.band_hz:g} Hz ± {BAND_HALF_WIDTH_HZ} Hz")
    detector.legend()
    fig.tight_layout()
    fig.savefig(args.out / "analysis.png", dpi=140)
    plt.close(fig)

    print(f"{alerts.sum()} of {len(alerts)} windows flagged. Reports: {args.out}")


if __name__ == "__main__":
    main()
