"""Fit and apply simple feature thresholds using normal IQ recordings."""

import json
from pathlib import Path

import numpy as np

from analyze_iq import BAND_HALF_WIDTH_HZ, WINDOW_SECONDS


def capture_settings(metadata, sample_rate):
    settings = {key: metadata.get(key) for key in (
        "source", "center_frequency_hz", "rx_lna_gain_db", "rx_vga_gain_db",
        "rf_amplifier", "antenna_power", "processing"
    )}
    settings["sample_rate_hz"] = sample_rate
    return settings


def fit_model(powers, band_fractions, sample_rate, band_hz, training_seeds):
    return {
        "version": 1,
        "sample_rate_hz": sample_rate,
        "band_hz": band_hz,
        "window_seconds": WINDOW_SECONDS,
        "band_half_width_hz": BAND_HALF_WIDTH_HZ,
        "minimum_power": float(np.quantile(powers, 0.005)),
        "maximum_band_fraction": float(np.quantile(band_fractions, 0.995)),
        "training_seeds": list(training_seeds),
        "training_windows": len(powers),
    }


def load_model(path):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("version") != 1:
        raise ValueError("unsupported detector model version")
    if (model.get("window_seconds") != WINDOW_SECONDS
            or model.get("band_half_width_hz") != BAND_HALF_WIDTH_HZ):
        raise ValueError("model feature settings do not match this analyzer")
    if type(model.get("sample_rate_hz")) is not int or model["sample_rate_hz"] <= 0:
        raise ValueError("model sample_rate_hz must be a positive integer")
    for key in ("band_hz", "minimum_power", "maximum_band_fraction"):
        value = model.get(key)
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError(f"model {key} must be finite")
    if model["minimum_power"] < 0 or not 0 <= model["maximum_band_fraction"] <= 1:
        raise ValueError("model thresholds are outside the supported range")
    if abs(model["band_hz"]) + BAND_HALF_WIDTH_HZ >= model["sample_rate_hz"] / 2:
        raise ValueError("model detection band is outside the sampled range")
    return model


def predict(model, powers, band_fractions):
    low = powers < model["minimum_power"]
    extra = band_fractions > model["maximum_band_fraction"]
    reasons = np.full(len(powers), "", dtype=object)
    reasons[low] = "low_power"
    reasons[extra] = "extra_band_power"
    reasons[low & extra] = "low_power+extra_band_power"
    return low | extra, reasons
