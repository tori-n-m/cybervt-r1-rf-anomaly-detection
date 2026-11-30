"""Fit a normal-only baseline and evaluate it on independent synthetic IQ runs."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_iq import analyze, load_capture
from detector import fit_model, load_model, predict
from generate_iq import SAMPLE_RATE, generate_samples, write_capture

SCENARIOS = (
    ("normal", "normal", 0.0, 9000),
    ("weak_interference", "interference", 0.005, 9000),
    ("strong_interference", "interference", 0.1, 9000),
    ("dropout", "dropout", 0.0, 9000),
    ("outside_band", "interference", 0.1, 9500),
)


def features(directory, name, seed, scenario, amplitude=0.2, frequency=9000):
    samples = generate_samples(seed, scenario, amplitude, frequency)
    truth = None
    if scenario != "normal":
        truth = {"start_s": 1, "end_s": 2, "scenario": scenario, "frequency_hz": frequency}
    write_capture(directory, name, samples, seed, truth)
    samples, rate = load_capture(directory / f"{name}.iq")
    times, powers, fractions, _, _ = analyze(samples, rate, 9000)
    return times, powers, fractions


def metrics(truth, predicted):
    tp = int(np.sum(truth & predicted))
    fp = int(np.sum(~truth & predicted))
    fn = int(np.sum(truth & ~predicted))
    tn = int(np.sum(~truth & ~predicted))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/baseline-experiment"))
    args = parser.parse_args()
    # Each experiment owns a new directory so previous evidence stays intact.
    if args.out.exists():
        parser.error("--out already exists. Choose a new directory")
    args.out.mkdir(parents=True)
    train_dir = args.out / "train"
    test_dir = args.out / "test"
    train_dir.mkdir()
    test_dir.mkdir()

    training_seeds = list(range(1000, 1020))
    train_power, train_fraction = [], []
    for seed in training_seeds:
        _, powers, fractions = features(train_dir, f"normal-{seed}", seed, "normal")
        train_power.extend(powers)
        train_fraction.extend(fractions)
    model = fit_model(train_power, train_fraction, SAMPLE_RATE, 9000, training_seeds)
    model_path = args.out / "model.json"
    model_path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    model = load_model(model_path)

    rows, by_scenario = [], {}
    all_truth, all_predictions = [], []
    for index, (label, scenario, amplitude, frequency) in enumerate(SCENARIOS):
        scenario_truth, scenario_predictions, latencies = [], [], []
        missed_events = 0
        for run in range(10):
            seed = 2000 + 20 * index + run
            times, powers, fractions = features(
                test_dir, f"{label}-{seed}", seed, scenario, amplitude, frequency
            )
            prediction, reasons = predict(model, powers, fractions)
            truth = (times >= 1) & (times < 2) & (scenario != "normal")
            scenario_truth.extend(truth)
            scenario_predictions.extend(prediction)
            # Include one window of acquisition time before a result is available.
            detections = times[truth & prediction]
            if scenario != "normal":
                if len(detections):
                    latencies.append(float(detections[0] + model["window_seconds"] - 1))
                else:
                    missed_events += 1
            for time, power, fraction, actual, alert, reason in zip(
                    times, powers, fractions, truth, prediction, reasons):
                rows.append([label, seed, float(time), float(power), float(fraction),
                             int(actual), int(alert), reason])
        scenario_truth = np.asarray(scenario_truth, dtype=bool)
        scenario_predictions = np.asarray(scenario_predictions, dtype=bool)
        result = metrics(scenario_truth, scenario_predictions)
        result["runs"] = 10
        result["missed_events"] = missed_events
        result["mean_detection_latency_s"] = float(np.mean(latencies)) if latencies else None
        by_scenario[label] = result
        all_truth.extend(scenario_truth)
        all_predictions.extend(scenario_predictions)

    with (args.out / "windows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario", "seed", "start_s", "mean_power", "band_power_fraction",
                         "actual_anomaly", "alert", "reason"])
        writer.writerows(rows)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    summary = {
        "data": "synthetic tones with varied signal amplitude and noise",
        "software": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
        "git_commit_at_run": commit.stdout.strip() if commit.returncode == 0 else None,
        "training_runs": 20, "test_runs": 50, "training_seed_range": [1000, 1019],
        "test_seeds": [2000 + 20 * index + run for index in range(5) for run in range(10)],
        "model": model,
        "overall": metrics(np.asarray(all_truth, dtype=bool), np.asarray(all_predictions, dtype=bool)),
        "scenarios": by_scenario,
        "latency_definition": "first detected event window end minus event onset, excludes compute time",
        "limitations": [
            "Simulation results require validation with representative industrial radio signals.",
            "The narrow detector band is deliberately tested against an event outside that band.",
            "Quantiles are empirical training limits; held-out false alert rates can differ.",
        ],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    labels = list(by_scenario)
    anomaly_labels = [label for label in labels if label != "normal"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(anomaly_labels, [by_scenario[label]["recall"] for label in anomaly_labels])
    axes[0].set(title="Recall by scenario", ylabel="Fraction of anomaly windows detected", ylim=(0, 1.05))
    axes[1].bar(labels, [by_scenario[label]["false_positive_rate"] or 0 for label in labels])
    max_false_rate = max(by_scenario[label]["false_positive_rate"] or 0 for label in labels)
    axes[1].set(title="False alerts on normal windows", ylabel="False positive rate",
                ylim=(0, max(0.01, 1.2 * max_false_rate)))
    for axis in axes:
        axis.tick_params(axis="x", rotation=30)
    fig.suptitle("Normal-only threshold baseline · synthetic IQ")
    fig.tight_layout()
    fig.savefig(args.out / "evaluation.png", dpi=150)
    plt.close(fig)
    print(json.dumps(summary["overall"], indent=2))
    print(f"Saved model, recordings, window scores, and evaluation to {args.out}")


if __name__ == "__main__":
    main()
