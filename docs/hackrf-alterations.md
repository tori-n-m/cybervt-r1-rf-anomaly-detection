# Controlled anomalies from HackRF recordings

`alter_hackrf.py` creates altered copies of a real receive-only HackRF recording. It never opens or transmits through the radio. The originals remain unchanged. These are **synthetic signal anomalies applied to recorded FM**, with no claim of malicious intent or industrial attack realism.

## Reproduce the committed examples

Install the repository requirements and retrieve the Git LFS recordings (`git lfs pull`). From an activated Radioconda prompt at the repository root:

```bat
python alter_hackrf.py captures/fm-baseline-20261130T192642Z/test/run-01.iq --out results/hackrf-alterations-reproduced
```

The committed examples are in `captures/derived-hackrf-anomalies/`. Their parent is the three-second, 250 ksample/s complex-float recording at 90.7 MHz, with LNA/VGA gains 24/24. The source file's JSON records its full acquisition and conversion settings. Each variant preserves the original length and sample rate. Default events affect samples 250000 through 499999, corresponding to **[1.0, 2.0) seconds**.

| File | Controlled change within the interval |
| --- | --- |
| `tone_interference.iq` | Add a complex tone at +80 kHz from the recorded center, amplitude 0.75 times the original interval RMS, seeded phase. |
| `frequency_shift.iq` | Translate the recorded complex waveform by +20 kHz through complex multiplication. |
| `dropout.iq` | Replace the interval with complex zeros. |

The baseband tone offset corresponds to 90.78 MHz in this recording. The frequency shift changes digital sample content, while the receiver's recorded tuning stays at 90.7 MHz. Discrete-time translation wraps spectral content at Nyquist; this script does not filter before shifting. Abrupt event boundaries also introduce transient spectral energy. A dropout represents missing/corrupted samples and can arise from collection problems as well as signal loss.

## Inspect the outputs

Each IQ file has a compatible JSON sidecar, a comparison PNG, and a `*-labels.csv` file. The label file records 0.1-second windows, exact sample bounds, and the fraction overlapping the alteration. `unchanged` means unchanged relative to the parent recording, not independently verified normal RF behavior. `altered` means a synthetic event overlaps the window.

`manifest.json` records the source IQ and metadata hashes, event parameters, output hashes, unchanged samples outside each event, and serialization checks. Input sample count, format and finite values must pass the standard capture loader. Output folders must be new, and outputs publish only after all variants and checks complete. The script rejects already-derived inputs so alterations cannot accidentally stack.

Replay an example using the existing GNU Radio viewer:

```bat
python replay_gnuradio.py captures/derived-hackrf-anomalies/tone_interference.iq
```

Compare it with the original replay and show the saved PNGs. Plots use arbitrary digital power references, not calibrated dBm. They show mean power through the whole recording and matched spectra from the beginning of the alteration interval. A power-preserving frequency shift can be visible in the spectrum without changing the mean-power trace.

## Model evaluation remains separate

These examples are useful for a reproducible intake/alteration demonstration. The script **does not measure detection performance**. Do not score them with a RadioML BPSK/QPSK model and interpret the output as FM attack detection.

For a matching FM evaluation, split independent original recordings into training, validation and test groups **before** windowing or alteration. Fit normal features only on training captures, choose thresholds only with validation captures, and generate altered copies only from held-out test captures. Keep every original and all its altered variants in the same partition. Different files from one session do not establish cross-session generalization. The committed run-01 examples belong to the test side and must never become training data.

Collect or reserve additional baseline sessions before claiming robust field performance. Compare Isolation Forest with the statistical baseline and report clean-window alert rates plus event detection by scenario. Test weaker tones, different shifts, shorter dropouts and unchanged controls after fixing the evaluation procedure. Report artificial test prevalence and paired observations.

## Checks

```bat
python -m unittest discover -s tests -v
```

The alteration tests verify tone frequency/amplitude, frequency translation, magnitude preservation, dropout samples, partial-window labels, deterministic output, input preservation, file round trips and invalid-parameter rejection. Fixture tests do not stand in for real capture evaluation.
