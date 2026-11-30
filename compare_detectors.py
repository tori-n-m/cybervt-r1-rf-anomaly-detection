"""Compare narrow-band and multiband detectors on an existing synthetic experiment."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_iq import analyze, load_capture
from detector import load_model as load_narrow_model, predict as predict_narrow
from evaluate_detector import metrics
from multiband_detector import BAND_COUNT, extract_features, fit_model, load_model, predict


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new comparison directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists. Choose a new directory")
    try:
        compare(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def compare(args):
    source = json.loads((args.experiment / "summary.json").read_text(encoding="utf-8"))
    narrow = load_narrow_model(args.experiment / "model.json")
    training = sorted((args.experiment / "train").glob("*.iq"))
    testing = sorted((args.experiment / "test").glob("*.iq"))
    if len(training) != source["training_runs"] or len(testing) != source["test_runs"]:
        raise ValueError("experiment recording count differs from its summary")
    training_hashes = {digest(path) for path in training}
    testing_hashes = {digest(path) for path in testing}
    if training_hashes & testing_hashes:
        raise ValueError("training and test recordings overlap")
    powers, features, training_seeds = [], [], []
    for path in training:
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if metadata.get("injected_interference") is not None:
            raise ValueError("training recordings must be labeled normal")
        training_seeds.append(metadata["seed"])
        samples, rate = load_capture(path)
        if rate != narrow["sample_rate_hz"]:
            raise ValueError("training sample rate differs from baseline model")
        _, power, feature = extract_features(samples, rate)
        powers.extend(power)
        features.extend(feature)
    if sorted(training_seeds) != sorted(narrow["training_seeds"]):
        raise ValueError("training seeds differ from baseline model")
    model = fit_model(powers, features, narrow["sample_rate_hz"])
    model["training_files"] = [{"file": path.name, "sha256": digest(path)} for path in training]
    # Use the same saved model path that the scoring CLI reads.
    args.out.mkdir(parents=True)
    model_path = args.out / "multiband-model.json"
    model_path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    model = load_model(model_path)

    rows = []
    for path in testing:
        label = path.stem.rsplit("-", 1)[0]
        if label not in source["scenarios"]:
            raise ValueError(f"unrecognized test scenario in {path.name}")
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if metadata["seed"] not in source["test_seeds"]:
            raise ValueError("test seed differs from experiment summary")
        samples, rate = load_capture(path)
        if rate != model["sample_rate_hz"]:
            raise ValueError("test sample rate differs from model")
        times, power, fractions, _, _ = analyze(samples, rate, narrow["band_hz"])
        narrow_alert, _ = predict_narrow(narrow, power, fractions)
        _, multi_power, feature = extract_features(samples, rate)
        multi_alert, reasons, scores, strongest = predict(model, multi_power, feature)
        event = metadata["injected_interference"]
        truth = np.zeros(len(times), dtype=bool)
        if event is not None:
            truth = (times >= event["start_s"]) & (times < event["end_s"])
        edges = np.linspace(-rate / 2, rate / 2, BAND_COUNT + 1)
        for time, actual, baseline_alert, alert, reason, score, band in zip(
                times, truth, narrow_alert, multi_alert, reasons, scores, strongest):
            rows.append([path.name, label, float(time), int(actual), int(baseline_alert),
                         int(alert), reason, float(score), float(edges[band]), float(edges[band + 1])])
    with (args.out / "windows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["capture", "scenario", "start_s", "actual_anomaly", "narrow_alert",
                         "multiband_alert", "multiband_reason", "spectral_score",
                         "strongest_band_low_hz", "strongest_band_high_hz"])
        writer.writerows(rows)
    truth = np.array([row[3] for row in rows], bool)
    overall, scenarios = {}, {}
    for method, column in (("narrow", 4), ("multiband", 5)):
        predicted = np.array([row[column] for row in rows], bool)
        overall[method] = metrics(truth, predicted)
        scenarios[method] = {}
        for label in source["scenarios"]:
            mask = np.array([row[1] == label for row in rows])
            scenarios[method][label] = metrics(truth[mask], predicted[mask])
    if overall["narrow"] != source["overall"]:
        raise ValueError("baseline results changed. Check the source experiment and labels")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    summary = {
        "data": source["data"], "training_runs": len(training), "test_runs": len(testing),
        "source_experiment_commit": source["git_commit_at_run"],
        "comparison_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
        "training_test_hashes_disjoint": True,
        "test_files": [{"file": path.name, "sha256": digest(path)} for path in testing],
        "multiband_model": model, "overall": overall, "scenarios": scenarios,
        "limitations": [
            "Synthetic tones and noise require validation with representative industrial RF.",
            "The 24 bands cover only the recorded bandwidth.",
            "Weak interference can remain within normal signal variation.",
        ],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    labels = [label for label in source["scenarios"] if label != "normal"]
    positions = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for offset, method in ((-0.18, "narrow"), (0.18, "multiband")):
        axes[0].bar(positions + offset,
                    [scenarios[method][label]["recall"] for label in labels],
                    width=0.36, label=method)
    axes[0].set_xticks(positions, [label.replace("_", " ") for label in labels], rotation=25)
    axes[0].set(ylabel="Fraction of anomaly windows detected", title="Recall on the same test recordings",
                ylim=(0, 1.05))
    axes[0].legend()
    rates = [overall[method]["false_positive_rate"] for method in ("narrow", "multiband")]
    axes[1].bar(["narrow", "multiband"], rates)
    axes[1].set(ylabel="False positive rate", title="False alerts on normal windows",
                ylim=(0, max(0.002, max(rates) * 1.3)))
    fig.suptitle("Frequency coverage comparison · synthetic IQ")
    fig.tight_layout()
    fig.savefig(args.out / "comparison.png", dpi=150)
    plt.close(fig)
    print(json.dumps(overall, indent=2))
    print(f"Saved comparison to {args.out}")


if __name__ == "__main__":
    main()
