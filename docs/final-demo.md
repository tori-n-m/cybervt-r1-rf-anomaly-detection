# Five minute presentation and demo

This runbook follows the meeting decisions supplied on December 7. The goal is to show the RF data intake, processing, and anomaly-scoring workflow and explain the semester's progress.

## Presentation sequence

| Time | Slide or demonstration | What to explain |
| --- | --- | --- |
| 0:00–0:15 | Title | Introduce CyberVT R1 and the research topic. |
| 0:15–0:40 | Research objective | Detect departures from normal RF behavior, with industrial links as the intended application. |
| 0:40–1:05 | Testbed and data paths | Distinguish the HackRF FM recording demo from the RadioML model evaluation. |
| 1:05–1:40 | Baseline and model | Explain normal-only fitting, separate validation, held-out testing, and the statistical comparison. |
| 1:40–2:15 | Evaluation | Present reproduced RadioML results and false alarms at low SNR. |
| 2:15–4:15 | Demo | Replay original and altered HackRF files, then score held-out RadioML examples and show review IDs. |
| 4:15–5:00 | Limits and continuation | Explain the FM-specific and industrial evaluations still needed. |

Reserve 5–10 minutes for Q&A if that format is confirmed.

## Current evidence status

Receiver capture/replay and three labeled HackRF alterations are complete. The RadioML 2018 experiment uses OOK and 4ASK, 10–18 dB SNR, and 1,024 samples per clip. The prepared subset, supporting records and plots are published. Independent retraining on Tori's machine reproduced the metrics, splits, alteration settings, all 1,200 evaluation flags, and all nine replay flags. Score differences were at most 3.5e-13. The full original archive extraction was not independently repeated.

The final presentation reports the RadioML experiment, with these settings fixed before scoring test examples:

| Measure | Isolation Forest | Statistical feature baseline |
| --- | --- | --- |
| Normal training examples | 1,200 | Same 1,200 |
| Normal validation examples | 400 | Same 400 |
| Clean test examples | 400 | Same 400 |
| Altered test examples | 800 | Same 800 |
| Alterations detected | 794 of 800 | 800 of 800 |
| Normal test examples flagged | 20 of 400 | 17 of 400 |
| Recall | 99.25% | 100.00% |
| Clean false alarm rate | 5.00% | 4.25% |
| Precision | 97.54% | 97.92% |
| F1 | 0.984 | 0.989 |

Isolation Forest found 400/400 tones and 394/400 dropouts. All its clean false alarms occurred at 10 dB SNR: 20/80 clean clips (25%). The statistical comparison uses the same 17 features and normal validation procedure. The artificial test prevalence and paired altered copies limit how precision should be interpreted.

The [RadioML experiment record](../experiments/radioml2018-2026-12-08.json) contains provenance, class-mapping references, versions, settings and subgroup metrics. Its [supporting artifacts](../experiments/radioml2018-2026-12-08/) include scores, splits, injection settings, plots and replay output. The earlier generated experiment remains development history and must not be confused with these results.

## Demo commands

Use an activated Radioconda prompt at repository root. On a fresh checkout retrieve the LFS recordings with `git lfs pull`. The 2,000-clip prepared subset is already tracked. If the local model directory does not exist, train it before presenting:

```bat
python run_rfml.py --data datasets/radioml2018-selected.npz --out results/radioml2018-independent-rerun
```

For the live terminal portion:

```bat
python score_rfml.py --input results/radioml2018-independent-rerun/demo-input.npz --model results/radioml2018-independent-rerun/model.joblib --out results/presentation-radioml-replay-01
```

Show the new `scores.csv` and `sorted_ids.json`: each model sends six altered examples for review and three clean examples to baseline-like. Use a new output directory for every rehearsal. On Tori's machine the trained model and demo input already exist in `results/radioml2018-independent-rerun/`, and the verified replay is in `results/radioml2018-independent-replay/`. The demonstration does not need an attached radio. Saved backup scores are also committed under the experiment's `replay/` folder.

For the receiver portion, use the previously saved capture. From the repository's activated Radioconda prompt:

```bat
python replay_gnuradio.py captures/fm-baseline-20261130T192642Z/test/run-01.iq
python replay_gnuradio.py captures/derived-hackrf-anomalies/tone_interference.iq
```

Run the two replay commands separately, closing the first viewer before the second. Explain 90.7 MHz center frequency, 250 ksample/s converted IQ and gains 24/24. The tone alters only seconds [1,2) at +80 kHz and 0.75 times original interval RMS. The chart on the demo slide compares measured 0.1-second mean power. Frequency-shift and dropout examples are also available; see [HackRF alteration instructions](hackrf-alterations.md). Use the saved chart as backup if opening viewers takes too long.

The HackRF examples demonstrate intake, controlled modification, labels and replay. They have **not** been used to establish FM model detection performance. RadioML model metrics apply to the separate OOK/4ASK experiment. Evaluating FM needs a matching normal baseline and independent recording partitions.

## Questions to settle with Percival

1. Does the completed RadioML 2018 OOK/4ASK evaluation at 10–18 dB satisfy this semester's dataset scope?
2. Are an added tone and a partial dropout appropriate controlled anomaly scenarios?
3. Should the final model also evaluate HackRF captures, and which waveform should match the dataset?
4. Does the saved GNU Radio replay flowgraph satisfy the required SDR demonstration, or is a new live capture required?
5. Confirm the final presentation date, deliverables, and continuation/hardware-return expectations.

## Rehearsal and handoff

Assign a presenter for the research/data choices, the model/evaluation, and the receiver/demo. Tori should coordinate transitions and timing. Another teammate should reproduce the commands using only the README. Save a short backup recording or screenshots of the scoring result.

Prepare a handoff listing the exact dataset release, selected classes and SNRs, model and dependency versions, commands, local data locations, known failure cases, and open research decisions. Confirm Gray and Gavin's roles if continuation is approved. Arrange the HackRF return with the club when the work concludes.

## Q and A notes

**What does a flag mean?** A feature pattern departed from the normal baseline enough to cross a validation-calibrated score threshold.

**What was learned from real captures?** With fixed recorded receiver settings, signal power varied and the earlier statistical detectors raised many alerts. Normal variation needs a representative baseline.

**Why keep the statistical comparison?** It measures whether the ML method improves on a simpler method under the same features, partitions, and evaluation conditions.

**What remains unvalidated?** FM-specific model performance, industrial waveforms, specific attack attribution and capture-session generalization. Reproducing this subset experiment does not establish those capabilities.
