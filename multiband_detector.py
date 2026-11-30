"""Train or apply a normal-signal detector covering 24 frequency bands."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_iq import WINDOW_SECONDS, load_capture, spectral_windows
from detector import capture_settings

BAND_COUNT = 24


def extract_features(samples, sample_rate):
    times, powers, frequencies, spectrum = spectral_windows(samples, sample_rate)
    if len(frequencies) < BAND_COUNT:
        raise ValueError("sample rate is too small to form 24 spectral bands")
    edges = np.linspace(-sample_rate / 2, sample_rate / 2, BAND_COUNT + 1)
    total = spectrum.sum(axis=1)
    fractions = np.column_stack([
        np.divide(
            spectrum[:, (frequencies >= low) & (frequencies < high)].sum(axis=1),
            total, out=np.zeros_like(total), where=total > 0
        )
        for low, high in zip(edges[:-1], edges[1:])
    ])
    return times, powers, np.log10(np.maximum(fractions, 1e-12))


def fit_model(powers, features, sample_rate):
    features = np.asarray(features)
    median = np.median(features, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(features - median), axis=0), 0.05)
    scores = np.max((features - median) / scale, axis=1)
    return {
        "kind": "multiband", "version": 1, "sample_rate_hz": sample_rate,
        "window_seconds": WINDOW_SECONDS, "band_count": BAND_COUNT,
        "median_log_fraction": median.tolist(), "scale_log_fraction": scale.tolist(),
        "score_threshold": float(np.quantile(scores, 0.995)),
        "minimum_power": float(np.quantile(powers, 0.005)),
        "training_windows": len(powers),
    }


def load_model(path):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(model, dict) or model.get("kind") != "multiband"
            or model.get("version") != 1 or model.get("band_count") != BAND_COUNT
            or model.get("window_seconds") != WINDOW_SECONDS):
        raise ValueError("unsupported multiband model settings")
    if type(model.get("sample_rate_hz")) is not int or model["sample_rate_hz"] <= 0:
        raise ValueError("model sample_rate_hz must be a positive integer")
    for key in ("median_log_fraction", "scale_log_fraction"):
        values = np.asarray(model.get(key), dtype=float)
        if values.shape != (BAND_COUNT,) or not np.isfinite(values).all():
            raise ValueError(f"model {key} must contain 24 finite values")
    if np.any(np.asarray(model["scale_log_fraction"]) <= 0):
        raise ValueError("model band scales must be positive")
    for key in ("score_threshold", "minimum_power"):
        value = model.get(key)
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError(f"model {key} must be finite")
    if model["minimum_power"] < 0:
        raise ValueError("model minimum power must be nonnegative")
    return model


def predict(model, powers, features):
    standardized = (features - model["median_log_fraction"]) / model["scale_log_fraction"]
    strongest = np.argmax(standardized, axis=1)
    scores = np.max(standardized, axis=1)
    low = powers < model["minimum_power"]
    extra = scores > model["score_threshold"]
    reasons = np.full(len(powers), "", dtype=object)
    reasons[low] = "low_power"
    reasons[extra] = "extra_spectral_power"
    reasons[low & extra] = "low_power+extra_spectral_power"
    return low | extra, reasons, scores, strongest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit from reviewed normal recordings")
    train.add_argument("captures", type=Path, nargs="+")
    train.add_argument("--out", type=Path, required=True, help="new model JSON")
    score = commands.add_parser("score", help="score a recording with a saved model")
    score.add_argument("capture", type=Path)
    score.add_argument("--model", type=Path, required=True)
    score.add_argument("--out", type=Path, required=True, help="new report directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists. Choose a new output name")
    try:
        if args.command == "train":
            powers, features, sources = [], [], []
            settings = None
            for path in args.captures:
                samples, rate = load_capture(path)
                metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                if metadata.get("injected_interference") is not None:
                    raise ValueError("normal training input is labeled as containing an anomaly")
                current = capture_settings(metadata, rate)
                if settings is not None and current != settings:
                    raise ValueError("normal recordings must share receiver and processing settings")
                settings = current
                _, power, feature = extract_features(samples, rate)
                powers.extend(power)
                features.extend(feature)
                sources.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            model = fit_model(powers, features, settings["sample_rate_hz"])
            model["capture_settings"] = settings
            model["training_files"] = sources
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
            print(f"Saved multiband model to {args.out}")
        else:
            score_capture(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def score_capture(args):
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = load_model(args.model)
    samples, rate = load_capture(args.capture)
    if rate != model["sample_rate_hz"]:
        raise ValueError("capture sample rate does not match model")
    metadata = json.loads(args.capture.with_suffix(".json").read_text(encoding="utf-8"))
    if "capture_settings" in model and capture_settings(metadata, rate) != model["capture_settings"]:
        raise ValueError("capture receiver or processing settings do not match model")
    times, powers, features = extract_features(samples, rate)
    alerts, reasons, scores, strongest = predict(model, powers, features)
    edges = np.linspace(-rate / 2, rate / 2, BAND_COUNT + 1)
    args.out.mkdir(parents=True)
    with (args.out / "windows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["start_s", "mean_power", "spectral_score", "alert", "reason",
                         "strongest_band_low_hz", "strongest_band_high_hz"])
        writer.writerows(zip(times, powers, scores, alerts.astype(int), reasons,
                             edges[strongest], edges[strongest + 1]))
    fig, axes = plt.subplots(3, 1, figsize=(9, 8))
    axes[0].step(times, powers, where="post")
    axes[0].axhline(model["minimum_power"], color="tab:red", linestyle="--")
    axes[0].set(ylabel="Mean power", title="Signal power and learned lower limit")
    axes[1].step(times, scores, where="post")
    axes[1].axhline(model["score_threshold"], color="tab:red", linestyle="--")
    axes[1].scatter(times[alerts], scores[alerts], color="tab:orange")
    axes[1].set(ylabel="Spectral deviation", title="Largest positive deviation across 24 bands")
    image = axes[2].imshow(
        features.T, origin="lower", aspect="auto",
        extent=[0, len(times) * WINDOW_SECONDS, -rate / 2000, rate / 2000]
    )
    axes[2].set(xlabel="Time (s)", ylabel="Frequency offset (kHz)")
    fig.colorbar(image, ax=axes[2], label="Log10 band power fraction")
    fig.tight_layout()
    fig.savefig(args.out / "analysis.png", dpi=140)
    plt.close(fig)
    print(f"{alerts.sum()} of {len(alerts)} windows flagged. Reports: {args.out}")


if __name__ == "__main__":
    main()
