# Hardware baseline on November 30 2026

Ten three-second receive-only recordings were collected around 90.7 MHz with the ANT500 attached and extended. LNA and VGA gains were each 24 dB. The hardware captured at 8 MS/s, followed by filtering and downsampling to 250 kS/s. Earlier 98.7 MHz recordings had a weaker spectral profile and were retained locally for troubleshooting.

Five recordings supplied 150 training windows. Both models were fitted before collecting five further recordings containing another 150 windows. All raw files have the requested byte length and all converted files contain 750,000 IQ samples. Training and test IQ hashes are disjoint. The largest observed fraction of raw I/Q values at the numeric limits was 0.0000000625.

| Detector | Flagged test windows | Test alert rate |
| --- | --- | --- |
| Narrow band | 36 of 150 | 24.00% |
| Multiband | 107 of 150 | 71.33% |

Mean signal power increased across the test recordings. Receiver settings stayed the same in metadata, while antenna position and environmental conditions were not instrumented. These are alerts on presumed-normal broadcast-band recordings. There are no independent anomaly labels, so precision, recall, and confirmed false-positive rates cannot be established from this session.

The next evaluation should investigate the effect of normal signal variation and use additional representative normal recordings for training. Preserve these test results when comparing later changes.

## Local files

The selected dataset is under `captures/fm-baseline-20261130T192642Z/`, split into `train/` and `test/`. Raw signed-int8 files, converted complex-float IQ files, metadata, and capture logs are retained. Models, window scores, capture summaries, and a comparison plot are under `results/fm-baseline-20261130T192642Z/`.

For example, replay and score the first test recording from an activated Radioconda prompt:

```bat
python replay_gnuradio.py captures/fm-baseline-20261130T192642Z/test/run-01.iq
python analyze_iq.py captures/fm-baseline-20261130T192642Z/test/run-01.iq --model results/fm-baseline-20261130T192642Z/narrow-model.json --out results/replayed-hardware-test
python multiband_detector.py score captures/fm-baseline-20261130T192642Z/test/run-01.iq --model results/fm-baseline-20261130T192642Z/multiband-model.json --out results/replayed-multiband-test
```

The [saved experiment summary](../experiments/hardware-baseline-2026-11-30.json) records the source commit, settings, capture timestamps, hashes, and alert counts. Raw and converted recordings are archived through [Git LFS](../captures/README.md).
