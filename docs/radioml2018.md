# RadioML 2018 dataset preparation

The DeepSig download is `2018.01.OSC.0001_1024x2M.h5.tar.gz`, an approximately 18 GB archive. The loader for this release is `radioml_2018.py`. The [December 8 experiment](../experiments/radioml2018-2026-12-08.json) completed preparation, training, evaluation, and saved-model replay using the official archive and the provisional class indices 0 and 1.

Use the [DeepSig dataset page](https://www.deepsig.ai/datasets/) to request a new download link if authorization expires. Keep the completed archive under the ignored `datasets/` directory or pass its local path to the loader.

## Prepare a subset

Open `start_r1.cmd` and install current dependencies:

```bat
python -m pip install -r requirements.txt
```

Once the archive has completed, use its actual finished path. This example uses the first two numeric class columns as a provisional selection:

```bat
python radioml_2018.py --source datasets/2018.01.OSC.0001_1024x2M.h5.tar.gz --class-indices 0 1 --out datasets/radioml2018-selected.npz
python run_rfml.py --data datasets/radioml2018-selected.npz --out results/radioml2018-final
python score_rfml.py --input results/radioml2018-final/demo-input.npz --model results/radioml2018-final/model.joblib --out results/radioml2018-replay
```

Replace the numeric classes with the two classes agreed by the team. The adapter names examples `class_00`, `class_01`, and so on, corresponding to zero-based columns of `Y`. Identify their modulation names using the provider's class metadata before labeling presentation results. The adapter preserves numeric identities while that mapping is pending.

Default SNR labels are 10, 12, 14, 16, and 18 dB, with up to 200 examples per class/SNR cell. Use `--snrs`, `--limit-per-cell`, and `--seed` to specify a different subset before evaluation. Each selected example retains all 1,024 complex samples.

## Storage and processing

For a `.tar.gz` input, the script streams the regular HDF5 member into `datasets/radioml2018-cache/`. It uses a fixed hash-based output name and avoids extracting archive-supplied paths. Keep enough disk space for both the original archive and its uncompressed HDF5 member.

The loader requires one regular HDF5 member and verifies the gzip checksum before marking the extraction complete. The cache record stores the archive hash and extracted byte count for reuse. An interrupted extraction can be retried with the same cache directory. Existing cache entries created before checksum verification are rebuilt on first use. You can also pass a completed `.h5` or `.hdf5` file directly to skip extraction. A `.crdownload` file is rejected.

The HDF5 reader expects `X` with shape examples × 1024 × 2, `Y` with one-hot class labels, and `Z` with SNR labels. It scans labels in blocks, reproducibly selects row indices, and loads only the selected IQ rows into memory. The full HDF5 dataset stays on disk.

## Model compatibility

The existing normal training, validation calibration, controlled alterations, scoring, and reporting functions accept the prepared 1,024-sample examples. Train a new model on these examples. The earlier generated demonstration used 128-sample examples, and its saved model requires that original length.

The 2018 workflow preserves the same train/validation/test procedure and explicit data provenance. Sampling frequency remains unspecified in the adapter, so spectral plots use cycles per sample. Official-dataset results and generated-data results must be identified by source.

## December 8 results

The subset contained 2,000 clips. There were 200 clips per class/SNR cell across the two classes and five SNR levels. Both detectors flagged all 400 tone injections. The Isolation Forest flagged 394 of 400 partial dropouts and 20 of 400 clean clips. The statistical baseline flagged all 400 partial dropouts and 17 of 400 clean clips. All nine replay scores and flags matched their rows in the held-out evaluation.

The run uses the numeric class labels `class_00` and `class_01`. Confirm the modulation mapping with the provider's class metadata before assigning modulation names to these results.
