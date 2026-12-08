# HackRF recording with controlled synthetic anomalies

Three altered copies of `../fm-baseline-20261130T192642Z/test/run-01.iq`. The original remains unchanged and is the unchanged comparison. Retrieve IQ files with `git lfs pull`.

Each file contains three seconds of recorded 90.7 MHz FM, sampled at 250 ksample/s. Only **[1, 2) seconds** has a synthetic alteration:

- `tone_interference.iq`: added +80 kHz tone at 0.75 times original interval RMS.
- `frequency_shift.iq`: +20 kHz digital frequency translation.
- `dropout.iq`: complex zeros throughout the event interval.

JSON sidecars preserve acquisition settings and explicitly identify the derived source. CSV files label event overlap per 0.1-second window. PNGs compare original and altered power and spectra. `manifest.json` contains provenance, hashes, parameters and verification results. The older `captures/catalog.json` is a December 7 archive snapshot; this folder uses its own manifest.

These are controlled file alterations, not captured attacks. Detector accuracy and industrial applicability remain unmeasured. Keep this recording and every derived version out of training data when using them as test examples.

See [the workflow and reproducibility instructions](../../docs/hackrf-alterations.md).
