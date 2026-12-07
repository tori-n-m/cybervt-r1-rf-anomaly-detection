# Five minute presentation and demo

This runbook follows the meeting decisions supplied on December 7. The goal is to show the RF data intake, processing, and anomaly-scoring workflow and explain the semester's progress.

## Presentation sequence

| Time | Slide or demonstration | What to explain |
| --- | --- | --- |
| 0:00–0:35 | Research objective | R1 studies deviations in RF behavior, with industrial links as the intended application. |
| 0:35–1:10 | Testbed and data paths | Show HackRF → IQ file and metadata → processing. Then show the prepared dataset → feature table → model path. |
| 1:10–1:50 | Baseline and model | Define normal signal types and conditions, explain the clean training/validation/test split, and describe Isolation Forest and the statistical comparison. |
| 1:50–2:35 | Evaluation | Show the selected dataset's actual results and one successful and one missed example. State the source family explicitly. |
| 2:35–4:20 | Demo | Load saved IQ or replay the receiver capture, open the feature table, score the held-out demo input, and show the review/baseline-like groups. |
| 4:20–5:00 | Limits and continuation | Explain normal variation, the dataset scope, pending industrial validation, and handoff needs. |

Reserve 5–10 minutes for Q&A if that format is confirmed.

## Current evidence status

The receiver capture, replay, and earlier statistical experiments are completed and documented. The new Isolation Forest workflow is implemented and exercised on generated BPSK/QPSK examples. The official RadioML run remains pending the DeepSig download and email confirmation. Until that run is complete, label its slide as a generated workflow demonstration.

The generated demonstration is a development result, with these settings fixed before scoring the test examples:

| Measure | Isolation Forest | Statistical feature baseline |
| --- | --- | --- |
| Normal training examples | 1,200 | Same 1,200 |
| Normal validation examples | 400 | Same 400 |
| Clean test examples | 400 | Same 400 |
| Altered test examples | 800 | Same 800 |
| Alterations detected | 499 of 800 | 800 of 800 |
| Normal test examples flagged | 11 of 400 | 17 of 400 |
| Recall | 62.375% | 100.00% |
| Precision | 97.84% | 97.92% |
| F1 | 0.762 | 0.989 |

These numbers describe the simplified generated signals. Carry out the official RadioML evaluation and report its own outcomes when data access is available. The statistical comparison uses the same 17 features and normal validation procedure as the Isolation Forest.

The [generated experiment record](../experiments/generated-rfml-2026-12-07.json) contains the source commit, versions, partitions, parameters, and metrics by modulation and SNR.

## Demo commands

Prepare and train the dataset using [the RFML workflow](rfml-workflow.md). For the live terminal portion, score the saved held-out demo input:

```bat
python score_rfml.py --input results/generated-ml/demo-input.npz --model results/generated-ml/model.joblib --out results/presentation-replay
```

Open `intake_features.csv`, `scores.csv`, and the new `sorted_ids.json` to show how examples move through the pipeline. Use a new output directory for every rehearsal. The demonstration does not need an attached radio.

On Tori's current machine, the verified generated experiment is already saved under `results/rfml-generated-final-20261207/`. Its saved-model replay is under `results/rfml-generated-final-replay-20261207/`.

For the receiver portion, use the previously saved capture. From the repository's activated Radioconda prompt:

```bat
python replay_gnuradio.py captures/fm-baseline-20261130T192642Z/test/run-01.iq
```

Explain the saved sample rate, center frequency, and gains. A short new receive-only capture can be included if the radio is connected and the setup has been rehearsed. Keep the ML dataset evaluation and FM capture results identified by source. The recorded FM signal requires a matching normal baseline for an ML assessment.

## Questions to settle with Percival

1. Is RadioML 2016.10A with BPSK/QPSK at 10–18 dB an acceptable starting scope?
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

**What remains unvalidated?** Performance on an industrial waveform, specific attack attribution, capture-session generalization, and the official RadioML results while access is pending.
