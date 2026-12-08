# RFML training and evaluation

This workflow implements the meeting decision to fit an anomaly detector on normal IQ examples and evaluate controlled alterations of separate examples. It includes an Isolation Forest, a statistical feature baseline, a normal validation set, and saved-model scoring.

## Data status

The file selected in Chrome is the 2018.01A HDF5 archive. Use the [2018 preparation workflow](radioml2018.md) for that release. The 2016.10A commands below remain available for the smaller legacy dataset.

RadioML 2016.10A is the intended first external dataset. DeepSig's official download currently requires contact information and email confirmation. Download it through the [DeepSig dataset page](https://www.deepsig.ai/datasets/). Store the official archive locally under `datasets/` or use its path in Downloads. The data itself stays outside Git.

The implementation has been validated with a numeric format fixture and a clearly labeled generated BPSK/QPSK demonstration. The generated demonstration uses rectangular symbols, Gaussian noise, gain variation, phase, and frequency offsets. Its metrics describe that simplified generator. The RadioML evaluation is pending access to the official archive.

DeepSig identifies its public datasets as historical educational data with known issues. It lists CC BY-NC-SA 4.0 terms and requests attribution. Record the source and limitations in the presentation.

## Setup

Open `start_r1.cmd` and install the Python dependencies:

```bat
python -m pip install -r requirements.txt
```

GNU Radio and HackRF tools are supplied by Radioconda for the separate receiver-intake demonstration. The RFML experiment runs on saved files with the radio unplugged.

## Run with the official archive

The adapter supports the official RadioML 2016.10A `.tar.bz2` archive or extracted `.dat` file. It reads selected arrays of shape examples × 2 × 128 and converts I and Q to complex samples.

```bat
python radioml_data.py --source datasets/RML2016.10a.tar.bz2 --out datasets/radioml-selected.npz
python run_rfml.py --data datasets/radioml-selected.npz --out results/radioml-final
python score_rfml.py --input results/radioml-final/demo-input.npz --model results/radioml-final/model.joblib --out results/radioml-replay
```

The default scope is BPSK and QPSK at SNR labels 10, 12, 14, 16, and 18 dB, taking up to 200 examples per cell. That gives up to 2,000 examples. Confirm this choice with Percival. Override `--modulations`, `--snrs`, and `--limit-per-cell` on the preparation command to change the scope before evaluation.

Here, clean means an unaltered example from the selected normal scope, including its existing noise and channel effects.

The converter uses a restricted loader for the legacy NumPy pickle format and reads the archive member without extracting paths. Unexpected formats produce a clear error. The original file hash and dataset provenance are saved in the prepared data.

## Run the generated workflow demonstration now

```bat
python radioml_data.py --generated-demo --out datasets/generated-demo.npz
python run_rfml.py --data datasets/generated-demo.npz --out results/generated-ml
python score_rfml.py --input results/generated-ml/demo-input.npz --model results/generated-ml/model.joblib --out results/generated-replay
```

Use new output names for later experiments. The generated data defaults to seed 2026. The model and partition defaults use seed 42, with seed 43 for controlled alterations.

## What the code does

1. Validate the IQ matrix, source metadata, example IDs, and labels.
2. Remove exact duplicate IQ examples. Within each modulation/SNR cell, split unaltered parents into 60% training, 20% validation, and 20% testing.
3. Compute the same 17 features for all partitions.
4. Fit a 200-tree Isolation Forest on normal training features. Fit the statistical baseline's feature medians and scales on those same features.
5. Choose each model's score threshold using only normal validation examples. The default target validation alert rate is 5%.
6. Keep the clean test examples and make two altered copies of each parent. One has an added tone with amplitude 0.75 times the parent's RMS, at a random normalized frequency from 0.15 to 0.35 cycles per sample. The other has 25% of its samples zeroed at a random location.
7. Score all test variants using the frozen models and thresholds, then calculate counts, precision, recall, F1, and normal false-positive rate.

The 17 features include log mean power, envelope variation and kurtosis, peak-to-mean power, a near-zero fraction, DC fraction, spectral entropy, spectral peak fraction, phase-step coherence, and eight spectral-band power fractions. Spectral processing subtracts the example's mean and uses a Hann taper. Power features retain the original amplitude. Modulation and SNR labels organize partitions and reports and do not enter the model feature vector.

RadioML's sampling rate is unspecified in this adapter. Plots use sample index and cycles per sample. The pipeline does not assign an invented frequency in Hz.

## Outputs and checks

- `model.joblib` stores both fitted models and validation thresholds. Load models created in your trusted project environment.
- `splits.csv` records parent IDs, partition membership, source labels, and IQ hashes.
- `intake_features.csv` shows the intake-to-feature-table stage.
- `injections.json` records alteration settings for every test parent.
- `scores.csv` contains expected labels, scores, and flags for the full evaluation.
- `summary.json` records provenance, software versions, thresholds, parameters, metrics, and limitations.
- `evaluation.png` and `examples.png` provide presentation graphics.
- `demo-input.npz` contains three held-out parents in clean and altered forms.
- Saved-model scoring writes another CSV plus `sorted_ids.json`, grouping IDs into `review` and `baseline_like`.

`score_rfml.py` rejects parent IDs or exact IQ examples used for fitting or validation. Exact duplicate removal does not establish capture-session independence, because the legacy dataset lacks session grouping here. Clean and altered test variants are paired observations. The artificial test set has two altered examples for each clean example, so precision depends on this chosen prevalence.

A detector flag identifies a departure from the defined baseline. Determining the cause requires signal and protocol context. Industrial SCADA validation remains future work.

Run regression checks:

```bat
python -m unittest discover -s tests -v
```
