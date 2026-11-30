# Compare frequency coverage

The multiband detector divides the recorded spectrum into 24 equal bands. At 48 kS/s, each band is 2 kHz wide. It learns the normal log power fraction in each band using its median and median absolute deviation, then scores the largest positive deviation. The alert threshold is the 99.5th percentile of those scores on normal training data. A separate low-power limit detects dropouts.

Run the original experiment once if you have no saved experiment directory. Then compare both methods on its exact recordings:

```bat
python evaluate_detector.py --out results/coverage-source
python compare_detectors.py --experiment results/coverage-source --out results/coverage-comparison
python multiband_detector.py score results/coverage-source/test/outside_band-2080.iq --model results/coverage-comparison/multiband-model.json --out results/shifted-event
```

Open `comparison.png` for the side-by-side results. The scored recording's `analysis.png` shows total power, the spectral deviation score, and a waterfall of band power over time. Its CSV records alert reasons and the frequency range of the strongest deviation, measured relative to the tuned center.

The comparison reuses all 20 training and 50 test recordings from the original experiment. It verifies that their IQ file hashes do not overlap and checks that replaying the narrow-band detector reproduces the original aggregate metrics. Both detectors learn their limits from the same normal training recordings. The benchmark has informed this design change, so reserve new seeds or captures for a final evaluation.

## Train on reviewed normal recordings

```bat
python multiband_detector.py train captures/normal-a.iq captures/normal-b.iq --out results/my-multiband-model.json
python multiband_detector.py score captures/new-run.iq --model results/my-multiband-model.json --out results/my-multiband-run
```

The training command checks receiver and processing settings across recordings and saves those settings with hashes of the input IQ files. Scoring checks compatibility against the saved model. Use a new output name for every run. The 24 bands cover the bandwidth saved in the recording, which can be narrower than the hardware's original capture.

## Comparison on November 30 2026

| Measurement | Narrow band baseline | Multiband detector |
| --- | --- | --- |
| Strong interference windows detected | 100 of 100 | 100 of 100 |
| Dropout windows detected | 100 of 100 | 100 of 100 |
| Shifted interference windows detected | 0 of 100 | 100 of 100 |
| Weak interference windows detected | 15 of 100 | 0 of 100 |
| False alerts on 1,100 normal windows | 1 | 12 |
| Overall recall | 53.75% | 75.00% |
| Precision | 99.54% | 96.15% |
| F1 | 0.698 | 0.843 |

Wider coverage catches the shifted tone, while larger bands dilute the weak tone and introduce more false alerts. Keep both methods as comparisons. Representative industrial signals are still needed to measure performance for R1's intended use case.

The [saved comparison record](../experiments/multiband-2026-11-30.json) includes source commits, versions, file hashes, learned parameters, and metrics. Generated IQ data and detailed scores stay in the local results directories.
