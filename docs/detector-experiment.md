# Train and evaluate the threshold detector

Open the repository's `start_r1.cmd` launcher. Run the following command in its prompt with a new output directory:

```bat
python evaluate_detector.py --out results/my-baseline
python analyze_iq.py results/my-baseline/test/dropout-2060.iq --model results/my-baseline/model.json --out results/my-dropout-report
```

The experiment creates 20 normal training recordings and 50 independent test recordings. Normal runs vary in signal amplitude and noise level. Test cases include normal signals, weak and strong interference, a one-second signal power drop, and interference outside the frequency band being watched. All events occur from 1 to 2 seconds. Training and testing use disjoint seed ranges, with complete recordings kept in one split.

The detector measures mean signal power and the fraction of spectral power within 150 Hz of +9 kHz in each 0.1-second window. It fits the lower 0.5th percentile of normal power and the upper 99.5th percentile of normal band power. A low-power window or an unusually high band-power fraction produces an alert. This baseline lets the team measure which features work before comparing ML methods.

Open `evaluation.png` for the scenario comparison. `summary.json` contains counts, precision, recall, F1, false-positive rate, and event detection latency. `windows.csv` records each feature, expected label, alert, and reason. Latency measures how long the detector must observe the signal before its first event alert, excluding computation time. A null metric means its denominator has no examples, such as recall on all-normal data.

The experiment saves the model as JSON. The analyzer accepts it with `--model`. Existing commands with `--threshold` still work. A saved model carries the frequency band and thresholds, so the analyzer rejects conflicting command-line settings and incompatible sample rates.

## Train from your own normal recordings

Use recordings that you have reviewed as representative of normal operation. Keep receiver settings consistent. For example, after collecting several captures using the hardware workflow:

```bat
python train_detector.py captures/normal-a.iq captures/normal-b.iq --band-hz 9000 --out results/normal-model.json
python analyze_iq.py captures/new-run.iq --model results/normal-model.json --out results/new-run
```

The training script checks the sample rate, source, center frequency, gains, amplifier settings, and preprocessing across the supplied recordings. The saved model includes those settings and hashes of the training IQ files. Analysis also checks recorded settings against that model. Keep training recordings separate from the recordings used to measure detection performance.

A narrow frequency band can miss interference elsewhere in the spectrum. A power threshold can also react to receiver gain or propagation changes. The synthetic experiment measures those chosen features on generated signals. Industrial RF performance needs representative waveforms and labels agreed with the mentor.
