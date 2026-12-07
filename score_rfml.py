"""Load a saved RFML model, score new prepared IQ, and sort examples for review."""

import argparse
import csv
import json
from pathlib import Path

from radioml_data import load_data
from rfml_model import load_model, score_iq
from run_rfml import iq_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="prepared .npz, such as demo-input.npz")
    parser.add_argument("--model", required=True, type=Path, help="trusted locally generated model.joblib")
    parser.add_argument("--out", required=True, type=Path, help="new scoring directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out exists. Choose a new directory")
    try:
        data = load_data(args.input)
        model = load_model(args.model)
        fitting_ids = set(model.get("training_ids", []) + model.get("validation_ids", []))
        if fitting_ids.intersection(data["parent_ids"].tolist()):
            raise ValueError("input includes examples used for training or threshold calibration")
        if set(model.get("training_validation_hashes", [])) & set(iq_hashes(data["iq"])):
            raise ValueError("input contains IQ identical to fitting data")
        scores, alerts = score_iq(model, data["iq"])
        args.out.mkdir(parents=True)
        groups = {}
        for name in alerts:
            groups[name] = {
                "review": data["ids"][alerts[name]].tolist(),
                "baseline_like": data["ids"][~alerts[name]].tolist(),
            }
        with (args.out / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "parent_id", "modulation", "snr_db",
                             "isolation_forest_score", "isolation_forest_alert",
                             "baseline_score", "baseline_alert"])
            for index, identifier in enumerate(data["ids"]):
                writer.writerow([
                    identifier, data["parent_ids"][index], data["modulation"][index],
                    int(data["snr_db"][index]), float(scores["isolation_forest"][index]),
                    int(alerts["isolation_forest"][index]),
                    float(scores["statistical_baseline"][index]),
                    int(alerts["statistical_baseline"][index]),
                ])
        (args.out / "sorted_ids.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Loaded {len(data['iq'])} IQ examples from {data['provenance']['source_kind']}")
    for name, flags in alerts.items():
        print(f"{name}: {int(flags.sum())} for review, {int((~flags).sum())} baseline-like")
    print(f"Saved scores and sorted example IDs to {args.out}")


if __name__ == "__main__":
    main()
