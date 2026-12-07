"""Train normal-only RFML models and evaluate controlled changes to held-out IQ."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_detector import metrics
from radioml_data import file_hash, load_data, save_data
from rfml_features import FEATURE_NAMES, extract_features
from rfml_model import fit_models, load_model, score_iq

SCENARIOS = ("normal", "tone_interference", "partial_dropout")


def iq_hashes(iq):
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in iq]


def split_examples(data, seed):
    rng = np.random.default_rng(seed)
    hashes = iq_hashes(data["iq"])
    _, unique = np.unique(hashes, return_index=True)
    unique = np.sort(unique)
    partitions = {"train": [], "validation": [], "test": []}
    cells = sorted(set(zip(data["modulation"].tolist(), data["snr_db"].tolist())))
    for modulation, snr in cells:
        selected = unique[(data["modulation"][unique] == modulation) & (data["snr_db"][unique] == snr)]
        if len(selected) < 20:
            raise ValueError(f"{modulation}/{snr} needs at least 20 distinct examples")
        selected = rng.permutation(selected)
        train_end = int(len(selected) * 0.6)
        validation_end = int(len(selected) * 0.8)
        for name, indices in zip(partitions, np.split(selected, [train_end, validation_end])):
            partitions[name].extend(indices.tolist())
    return {name: np.asarray(indices, dtype=int) for name, indices in partitions.items()}, len(hashes) - len(unique)


def make_test_cases(iq, seed, interference_ratio, dropout_fraction):
    rng = np.random.default_rng(seed)
    count, length = iq.shape
    rms = np.sqrt(np.mean(np.abs(iq) ** 2, axis=1))
    frequency = rng.uniform(0.15, 0.35, size=count)
    phase = rng.uniform(0, 2 * np.pi, size=count)
    tone = interference_ratio * rms[:, None] * np.exp(
        1j * (2 * np.pi * frequency[:, None] * np.arange(length) + phase[:, None])
    )
    interference = (iq + tone).astype(np.complex64)
    dropout = iq.copy()
    width = max(1, round(length * dropout_fraction))
    starts = rng.integers(0, length - width + 1, size=count)
    for index, start in enumerate(starts):
        dropout[index, start:start + width] = 0
    parameters = {
        "tone_interference": {"amplitude_to_original_rms": interference_ratio,
                              "frequency_cycles_per_sample": frequency.tolist(), "phase_rad": phase.tolist()},
        "partial_dropout": {"zeroed_samples": width, "start_samples": starts.tolist()},
    }
    return {"normal": iq.copy(), "tone_interference": interference, "partial_dropout": dropout}, parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new experiment directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--interference-ratio", type=float, default=0.75)
    parser.add_argument("--dropout-fraction", type=float, default=0.25)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out exists. Choose a new directory to preserve previous evidence")
    if (args.seed < 0 or not 0 < args.target_fpr < 1
            or not np.isfinite(args.interference_ratio) or args.interference_ratio <= 0
            or not 0 < args.dropout_fraction < 1):
        parser.error("invalid seed, false-alarm target, interference ratio, or dropout fraction")
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def run(args):
    data = load_data(args.data)
    if len(set(data["parent_ids"].tolist())) != len(data["iq"]):
        raise ValueError("training input must contain one unaltered example per parent ID")
    splits, duplicates_removed = split_examples(data, args.seed)
    print(f"Intake: {len(data['iq'])} examples, {data['iq'].shape[1]} IQ samples each")
    print(f"Source: {data['provenance']['source_kind']}")
    print("Split:", {name: len(indices) for name, indices in splits.items()})
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    hashes = iq_hashes(data["iq"])
    partition_hashes = {name: {hashes[index] for index in indices} for name, indices in splits.items()}
    if any(partition_hashes[a] & partition_hashes[b]
           for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("identical IQ examples leaked across partitions")
    model = fit_models(data["iq"][train], data["iq"][validation], args.seed, args.target_fpr)
    print("Fitted normal training data; calibrated thresholds on normal validation data only.")
    model.update({
        "source_provenance": data["provenance"],
        "training_ids": data["parent_ids"][train].tolist(),
        "validation_ids": data["parent_ids"][validation].tolist(),
        "training_validation_hashes": sorted(partition_hashes["train"] | partition_hashes["validation"]),
    })
    cases, injection_parameters = make_test_cases(
        data["iq"][test], args.seed + 1, args.interference_ratio, args.dropout_fraction
    )
    args.out.mkdir(parents=True)
    joblib.dump(model, args.out / "model.joblib")
    model = load_model(args.out / "model.joblib")
    with (args.out / "splits.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "partition", "modulation", "snr_db", "iq_sha256"])
        for name, indices in splits.items():
            writer.writerows((data["ids"][index], name, data["modulation"][index],
                              int(data["snr_db"][index]), hashes[index]) for index in indices)
    all_features = extract_features(data["iq"])
    with (args.out / "intake_features.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "modulation", "snr_db"] + FEATURE_NAMES)
        writer.writerows([data["ids"][index], data["modulation"][index],
                          int(data["snr_db"][index]), *all_features[index]]
                         for index in np.concatenate(list(splits.values())))

    rows, by_method = [], {}
    collected = {name: {"truth": [], "predicted": [], "scenarios": {}}
                 for name in model["thresholds"]}
    for scenario, iq in cases.items():
        scores, alerts = score_iq(model, iq)
        truth = np.full(len(test), scenario != "normal", dtype=bool)
        for method in collected:
            collected[method]["truth"].extend(truth)
            collected[method]["predicted"].extend(alerts[method])
            collected[method]["scenarios"][scenario] = metrics(truth, alerts[method])
        for index, source_index in enumerate(test):
            rows.append([
                data["ids"][source_index], data["modulation"][source_index],
                int(data["snr_db"][source_index]), scenario, int(truth[index]),
                float(scores["isolation_forest"][index]), int(alerts["isolation_forest"][index]),
                float(scores["statistical_baseline"][index]), int(alerts["statistical_baseline"][index]),
            ])
    with (args.out / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["parent_id", "modulation", "snr_db", "scenario", "actual_anomaly",
                         "isolation_forest_score", "isolation_forest_alert",
                         "baseline_score", "baseline_alert"])
        writer.writerows(rows)
    for method, values in collected.items():
        by_method[method] = {
            "overall": metrics(np.asarray(values["truth"], bool), np.asarray(values["predicted"], bool)),
            "scenarios": values["scenarios"],
        }
        alert_column = 6 if method == "isolation_forest" else 8
        for grouping, column in (("by_modulation", 1), ("by_snr_db", 2)):
            by_method[method][grouping] = {}
            for label in sorted({row[column] for row in rows}):
                group = [row for row in rows if row[column] == label]
                by_method[method][grouping][str(label)] = metrics(
                    np.array([row[4] for row in group], bool),
                    np.array([row[alert_column] for row in group], bool),
                )
    with (args.out / "injections.json").open("w", encoding="utf-8") as stream:
        json.dump({"parent_ids": data["ids"][test].tolist(), "parameters": injection_parameters}, stream, indent=2)

    # A small held-out input makes the saved-model scoring demonstration quick.
    demo_iq = np.concatenate([iq[:3] for iq in cases.values()])
    demo_parents = np.tile(data["parent_ids"][test[:3]], len(cases))
    demo_ids = [f"{parent}|{scenario}" for scenario in cases for parent in data["ids"][test[:3]]]
    save_data(args.out / "demo-input.npz", demo_iq, demo_ids,
              np.tile(data["modulation"][test[:3]], len(cases)),
              np.tile(data["snr_db"][test[:3]], len(cases)),
              {"source_kind": data["provenance"]["source_kind"],
               "purpose": "three held-out parents, each clean and with two controlled alterations"},
              parent_ids=demo_parents)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    summary = {
        "source": data["provenance"], "prepared_file_sha256": file_hash(args.data),
        "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "sklearn": sklearn.__version__},
        "selected_modulations": sorted(set(data["modulation"].tolist())),
        "selected_snr_db": sorted(set(data["snr_db"].tolist())),
        "window_samples": data["iq"].shape[1], "split_counts": {name: len(indices) for name, indices in splits.items()},
        "duplicates_removed": duplicates_removed, "split_iq_hashes_disjoint": True,
        "features": FEATURE_NAMES, "seed": args.seed,
        "estimator_parameters": model["forest"].get_params(),
        "feature_preprocessing": "Original power retained; per-example DC subtraction and Hann taper for FFT; eight spectral bands; no RMS normalization.",
        "threshold_source": "normal validation examples only",
        "target_validation_false_alarm_rate": args.target_fpr, "thresholds": model["thresholds"],
        "injection_settings": {"tone_amplitude_to_rms": args.interference_ratio,
                               "dropout_fraction": args.dropout_fraction},
        "results": by_method,
        "limitations": [
            "Controlled alterations measure deviation detection; attack intent is unverified.",
            "The original dataset has no capture-session grouping here; only IDs and exact IQ duplicates are separated.",
            "Clean and altered test variants share parents, so they are paired observations.",
            "HackRF FM recordings require a matching baseline and a separate evaluation.",
            "Test prevalence is artificial: two altered copies for each clean parent; precision depends on prevalence.",
        ],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_results(args.out, summary, cases)
    print(f"Source: {data['provenance']['source_kind']}")
    print(json.dumps({name: value["overall"] for name, value in by_method.items()}, indent=2))
    print(f"Saved model, splits, features, scores, plots, and demo input to {args.out}")


def plot_results(out, summary, cases):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    methods = list(summary["results"])
    positions = np.arange(2)
    for offset, method in ((-0.18, methods[0]), (0.18, methods[1])):
        values = summary["results"][method]
        axes[0].bar(positions + offset, [
            values["scenarios"][name]["recall"] for name in SCENARIOS[1:]
        ], width=0.36, label=method.replace("_", " "))
    axes[0].set_xticks(positions, ["Added tone", "Partial dropout"])
    axes[0].set(ylabel="Fraction detected", ylim=(0, 1.05), title="Recall on controlled alterations")
    axes[0].legend(fontsize=8)
    false_alarm_rates = [
        summary["results"][name]["overall"]["false_positive_rate"] for name in methods
    ]
    axes[1].bar(["Isolation Forest", "Statistical"], false_alarm_rates)
    axes[1].set(ylabel="Fraction of clean test examples flagged",
                title="Held-out normal alert rate", ylim=(0, max(0.1, 1.3 * max(false_alarm_rates))))
    fig.suptitle(summary["source"]["source_kind"])
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(10, 8))
    for row, (scenario, iq) in enumerate(cases.items()):
        sample = iq[0]
        axes[row, 0].plot(np.abs(sample))
        axes[row, 0].set(title=scenario.replace("_", " "), ylabel="IQ magnitude", xlabel="Sample index")
        frequency = np.fft.fftshift(np.fft.fftfreq(len(sample)))
        power = np.abs(np.fft.fftshift(np.fft.fft((sample - sample.mean()) * np.hanning(len(sample))))) ** 2
        axes[row, 1].plot(frequency, 10 * np.log10(np.maximum(power, 1e-20)))
        axes[row, 1].set(xlabel="Frequency (cycles/sample)", ylabel="FFT power (uncalibrated dB)")
    fig.suptitle("One held-out parent and its controlled alterations")
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
