"""Features for short complex IQ examples, without inventing a sample rate."""

import numpy as np

FEATURE_NAMES = [
    "log_mean_power", "envelope_cv", "peak_to_mean_power", "near_zero_fraction",
    "envelope_kurtosis", "dc_power_fraction", "spectral_entropy", "spectral_peak_fraction",
    "phase_step_coherence",
] + [f"spectral_band_{index}" for index in range(8)]


def validate_iq(iq):
    iq = np.asarray(iq)
    if iq.ndim != 2 or iq.shape[0] == 0 or iq.shape[1] < 32:
        raise ValueError("IQ must have shape (examples, samples), with at least 32 samples")
    if not np.iscomplexobj(iq) or not np.isfinite(iq).all():
        raise ValueError("IQ must contain finite complex values")
    return iq.astype(np.complex64)


def extract_features(iq):
    iq = validate_iq(iq).astype(np.complex128)
    amplitude = np.abs(iq)
    power = amplitude ** 2
    mean_power = power.mean(axis=1)
    mean_amplitude = amplitude.mean(axis=1)
    centered_amplitude = amplitude - mean_amplitude[:, None]
    variance = np.mean(centered_amplitude ** 2, axis=1)
    centered_iq = iq - iq.mean(axis=1, keepdims=True)
    spectrum = np.abs(np.fft.fftshift(
        np.fft.fft(centered_iq * np.hanning(iq.shape[1]), axis=1), axes=1
    )) ** 2
    total = spectrum.sum(axis=1)
    fractions = spectrum / np.maximum(total[:, None], 1e-20)
    entropy = -np.sum(fractions * np.log(np.maximum(fractions, 1e-20)), axis=1)
    phase_steps = iq[:, 1:] * iq[:, :-1].conj()
    coherence = np.abs(phase_steps.mean(axis=1)) / np.maximum(
        np.mean(np.abs(phase_steps), axis=1), 1e-20
    )
    features = [
        np.log10(np.maximum(mean_power, 1e-20)),
        amplitude.std(axis=1) / np.maximum(mean_amplitude, 1e-20),
        power.max(axis=1) / np.maximum(mean_power, 1e-20),
        np.mean(power <= mean_power[:, None] * 1e-4, axis=1),
        np.mean(centered_amplitude ** 4, axis=1) / np.maximum(variance ** 2, 1e-20),
        np.abs(iq.mean(axis=1)) ** 2 / np.maximum(mean_power, 1e-20),
        entropy / np.log(iq.shape[1]), fractions.max(axis=1), coherence,
    ]
    features.extend(part.sum(axis=1) for part in np.array_split(fractions, 8, axis=1))
    result = np.column_stack(features)
    if not np.isfinite(result).all():
        raise ValueError("feature extraction produced non-finite values")
    return result
