"""Fit normal-only RFML models and apply their saved validation thresholds."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from rfml_features import FEATURE_NAMES, extract_features


def fit_models(train_iq, validation_iq, seed, target_false_alarm_rate):
    train = extract_features(train_iq)
    validation = extract_features(validation_iq)
    forest = IsolationForest(n_estimators=200, max_samples=min(256, len(train)),
                             contamination="auto", random_state=seed, n_jobs=1)
    forest.fit(train)
    median = np.median(train, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(train - median), axis=0), 1e-3)
    model = {
        "version": 1, "feature_names": FEATURE_NAMES, "window_samples": train_iq.shape[1],
        "forest": forest, "baseline_median": median, "baseline_scale": scale,
        "seed": seed, "target_validation_false_alarm_rate": target_false_alarm_rate,
    }
    validation_scores = score_features(model, validation)
    model["thresholds"] = {
        name: float(np.quantile(scores, 1 - target_false_alarm_rate, method="higher"))
        for name, scores in validation_scores.items()
    }
    return model


def score_features(model, features):
    return {
        "isolation_forest": -model["forest"].score_samples(features),
        "statistical_baseline": np.max(
            np.abs((features - model["baseline_median"]) / model["baseline_scale"]), axis=1
        ),
    }


def score_iq(model, iq):
    features = extract_features(iq)
    if iq.shape[1] != model["window_samples"]:
        raise ValueError("IQ example length differs from the model's training window")
    scores = score_features(model, features)
    alerts = {name: values > model["thresholds"][name] for name, values in scores.items()}
    return scores, alerts


def load_model(path):
    # Load only model files created by this repository in your trusted local environment.
    model = joblib.load(Path(path))
    if (not isinstance(model, dict) or model.get("version") != 1
            or model.get("feature_names") != FEATURE_NAMES
            or not isinstance(model.get("forest"), IsolationForest)):
        raise ValueError("model has incompatible RFML features or version")
    if type(model.get("window_samples")) is not int or model["window_samples"] < 32:
        raise ValueError("model has an invalid IQ window length")
    for key in ("baseline_median", "baseline_scale"):
        values = np.asarray(model.get(key), dtype=float)
        if values.shape != (len(FEATURE_NAMES),) or not np.isfinite(values).all():
            raise ValueError(f"invalid model {key}")
    if np.any(model["baseline_scale"] <= 0):
        raise ValueError("model baseline scales must be positive")
    for name in ("isolation_forest", "statistical_baseline"):
        if not np.isfinite(model.get("thresholds", {}).get(name, np.nan)):
            raise ValueError("model thresholds must be finite")
    return model
